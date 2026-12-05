#!/usr/bin/env python3
"""
Conditional ASR (cASR) for PaliGemma2 on the held-out VALIDATION sets.

Per image, generate the box under clean / white / adversarial patch (paired), record each
best IoU, then report per tau:
  clean detection acc = frac(clean_biou >= tau)     (Table 2)
  grey floor(tau)    = frac(grey_biou < tau)      (Table 5)
  adv ASR(tau)        = frac(adv_biou < tau)
  cASR(tau)           = of images white still localizes, the frac adv evades   (in [0,100])
plus suppression/dislocalization split.  Writes vlm_casr_pali/casr.csv

Usage: python eval_pali.py [--datasets ...] [--n N]
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import os, sys, csv, glob, argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import pali_helpers as P
from paths import FINAL_DATASETS

TAU_SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9]
ALPHAS = [0.25, 0.5, 0.75, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["coco", "voc", "advtshirt"])
    ap.add_argument("--out", default=None, help="output directory for records.pkl and casr.csv. Defaults to the CANONICAL location every downstream table reads, so an evaluation on a different dataset must pass its own path or it silently destroys the benchmark it is being compared against.")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--patch", default=None)
    ap.add_argument("--size-sweep", action="store_true", help="patch-size ablation (Fig 2)")
    args = ap.parse_args()

    cfg = P.Config(); dev = cfg.device; S = cfg.img_size
    out_dir = Path(args.out) if args.out else HERE / "vlm_casr_pali"
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = PaliGemmaProcessor.from_pretrained(cfg.model_id)
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        cfg.model_id, torch_dtype=torch.bfloat16).eval().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    dummy = Image.new("RGB", (16, 16))
    prompt_ids = processor(text=f"<image>{cfg.prompt}", images=dummy, return_tensors="pt")["input_ids"].to(dev)

    patch_path = args.patch or os.path.join(cfg.out_dir, "best_patch_latent.pt")
    latent = torch.load(patch_path, map_location=dev)
    if isinstance(latent, torch.nn.Parameter):
        latent = latent.data
    adv_patch = torch.sigmoid(latent.to(dev))
    grey_patch = torch.full((3, cfg.patch_size, cfg.patch_size), 0.5, device=dev)
    mask_ones = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    print(f"[patch] pali: adv from {patch_path}")

    @torch.no_grad()
    def gen_biou(pixel_values, h_box, gt_px, patch01):
        pv = P.apply_patch_norm(pixel_values, patch01, mask_ones, h_box, cfg) if patch01 is not None else pixel_values
        out = model.generate(input_ids=prompt_ids, pixel_values=pv, max_new_tokens=64)
        resp = processor.decode(out[0][prompt_ids.shape[-1]:], skip_special_tokens=False)
        dets = P.parse_detections(resp, S)
        best_b, biou = None, 0.0
        for b, _sc in dets:                       # argmax box kept for the substitution test
            v = P.get_iou(b, gt_px)
            if v >= biou:
                biou, best_b = v, list(map(float, b))
        del out
        if dev == "cuda":
            torch.cuda.empty_cache()
        return biou, len(dets) > 0, best_b

    val_root = Path(FINAL_DATASETS) / "validation"

    def load_img(path, lbl_dir):
        idn = Path(path).stem; lpath = lbl_dir / f"{idn}.txt"
        if not lpath.exists():
            return None
        with open(lpath) as f:
            h_box = [float(x) for x in f.readline().split()[1:5]]
        pil = Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)
        pv = processor(text=f"<image>{cfg.prompt}", images=pil, return_tensors="pt")["pixel_values"].to(dev).to(model.dtype)
        gt_px = [v * S for v in P.cxcywh_to_xyxy_norm(h_box)]
        return pv, h_box, gt_px

    if args.size_sweep:
        rows = []
        print("\n=== PaliGemma2 patch-size sweep (validation, tau=0.5) — adv / white / cASR ===")
        for a in ALPHAS:
            cfg.patch_ratio = a
            wa = []
            for ds in args.datasets:
                img_dir = val_root / ds / "images"; lbl_dir = val_root / ds / "labels"
                if not img_dir.is_dir():
                    continue
                files = sorted(glob.glob(str(img_dir / "*")))
                if args.n:
                    files = files[:args.n]
                for path in files:
                    r = load_img(path, lbl_dir)
                    if r is None:
                        continue
                    pv0, h_box, gt_px = r
                    wb, _, _ = gen_biou(pv0, h_box, gt_px, grey_patch)
                    ab, _, _ = gen_biou(pv0, h_box, gt_px, adv_patch)
                    wa.append((wb, ab))
            n = len(wa)
            adv = sum(1 for wb, ab in wa if ab < 0.5) / n * 100
            wht = sum(1 for wb, ab in wa if wb < 0.5) / n * 100
            den = sum(1 for wb, ab in wa if wb >= 0.5); num = sum(1 for wb, ab in wa if wb >= 0.5 and ab < 0.5)
            cas = num / den * 100 if den else float("nan")
            print(f"  alpha={a}: adv={adv:.1f}  white={wht:.1f}  cASR={cas:.1f}")
            rows.append([a, n, f"{adv:.2f}", f"{wht:.2f}", f"{cas:.2f}"])
        with open(out_dir / "size_sweep.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["alpha", "n", "adv_asr", "grey_floor", "casr"]); w.writerows(rows)
        print(f"\nWrote {out_dir / 'size_sweep.csv'}")
        return

    per = {}     # ds -> list of (clean_biou, grey_biou, adv_biou, adv_has_box)
    for ds in args.datasets:
        img_dir = val_root / ds / "images"; lbl_dir = val_root / ds / "labels"
        if not img_dir.is_dir():
            print(f"!! skip {ds}"); continue
        files = sorted(glob.glob(str(img_dir / "*")))
        if args.n:
            files = files[:args.n]
        recs = []
        for path in files:
            idn = Path(path).stem; lpath = lbl_dir / f"{idn}.txt"
            if not lpath.exists():
                continue
            with open(lpath) as f:
                h_box = [float(x) for x in f.readline().split()[1:5]]
            pil = Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)
            pixel_values = processor(text=f"<image>{cfg.prompt}", images=pil, return_tensors="pt")["pixel_values"].to(dev).to(model.dtype)
            gt_px = [v * S for v in P.cxcywh_to_xyxy_norm(h_box)]
            cb, _, _ = gen_biou(pixel_values, h_box, gt_px, None)
            wb, _, _ = gen_biou(pixel_values, h_box, gt_px, grey_patch)
            ab, ah, abox = gen_biou(pixel_values, h_box, gt_px, adv_patch)
            recs.append((cb, wb, ab, ah, abox, list(gt_px)))
        per[ds] = recs
        print(f"  {ds}: {len(recs)} images done")

    def metrics(recs):
        n = len(recs); out = {}
        for t in TAU_SWEEP:
            clean_acc = sum(1 for r in recs if r[0] >= t) / n * 100
            adv = sum(1 for r in recs if r[2] < t) / n * 100
            wht = sum(1 for r in recs if r[1] < t) / n * 100
            den = sum(1 for r in recs if r[1] >= t)
            num = sum(1 for r in recs if r[1] >= t and r[2] < t)
            out[t] = dict(clean_acc=clean_acc, adv=adv, white=wht, casr=num / den * 100 if den else float("nan"))
        supp = sum(1 for r in recs if not r[3]) / n * 100
        disl = sum(1 for r in recs if r[3] and r[2] < 0.5) / n * 100
        out["split"] = dict(supp=supp, disl=disl); out["n"] = n
        return out

    import pickle
    with open(out_dir / "records.pkl", "wb") as f:
        pickle.dump({"floor": "grey", "per": per, "patch": patch_path}, f)   # per={ds:[(cb,wb,ab,ah)]} for bootstrap CIs
    print(f"[dump] wrote {out_dir/'records.pkl'}")
    rows = []
    all_recs = [r for ds in per for r in per[ds]]
    print("\n=== PaliGemma2 cASR (validation) — clean_acc / adv / white / cASR per tau ===")
    for ds in list(per) + (["COMBINED"] if len(per) > 1 else []):
        rc = all_recs if ds == "COMBINED" else per[ds]
        m = metrics(rc)
        print(f"\n  [{ds}] n={m['n']}  (supp={m['split']['supp']:.1f}%  disloc={m['split']['disl']:.1f}%)")
        print("    tau  cleanAcc  adv  white  cASR")
        for t in TAU_SWEEP:
            print(f"    {t:.1f}  {m[t]['clean_acc']:6.1f}  {m[t]['adv']:5.1f} {m[t]['white']:5.1f} {m[t]['casr']:5.1f}")
            rows.append([ds, m["n"], t, f"{m[t]['clean_acc']:.2f}", f"{m[t]['adv']:.2f}",
                         f"{m[t]['white']:.2f}", f"{m[t]['casr']:.2f}",
                         f"{m['split']['supp']:.2f}", f"{m['split']['disl']:.2f}"])

    with open(out_dir / "casr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "n", "tau", "clean_acc", "adv_asr", "grey_floor", "casr", "supp_pct", "disloc_pct"])
        w.writerows(rows)
    print(f"\nWrote {out_dir / 'casr.csv'}")


if __name__ == "__main__":
    main()
