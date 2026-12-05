#!/usr/bin/env python3
"""
Conditional ASR (cASR) for InternVL3 on the held-out VALIDATION sets — all paper tables.

Per image: best-IoU of the generated box under clean / white / adversarial patch (paired), then per tau:
  clean acc (Table 2), grey floor (Table 5), adv ASR, cASR, and the suppression/malformed/dislocalization
  split (Table 10). Writes vlm_casr_internvl/casr.csv (+ size_sweep.csv with --size-sweep, Fig 4).

Single-tile (crop_to_patches=False); batched greedy generation == per-image (equal-length prompts).
Usage: python eval_internvl.py [--patch <latent.pt>] [--size-sweep] [--datasets coco voc advtshirt]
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
from transformers import AutoProcessor, AutoModelForImageTextToText

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import internvl as IV
from paths import FINAL_DATASETS, PATCHES

TAU_SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9]
ALPHAS = [0.25, 0.5, 0.75, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["coco", "voc", "advtshirt"])
    ap.add_argument("--out", default=None, help="output directory for records.pkl and casr.csv. Defaults to the CANONICAL location every downstream table reads, so an evaluation on a different dataset must pass its own path or it silently destroys the benchmark it is being compared against.")
    ap.add_argument("--patch", default=None)
    ap.add_argument("--size-sweep", action="store_true")
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()

    cfg = IV.Config(); dev = cfg.device; S = cfg.img_size
    out_dir = Path(args.out) if args.out else HERE / "vlm_casr_internvl"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(cfg.model_id)
    model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, dtype=torch.bfloat16).eval().to(dev)
    for p in model.parameters(): p.requires_grad_(False)
    tok = proc.tokenizer
    mean = torch.tensor(proc.image_processor.image_mean, device=dev).view(3, 1, 1)
    std  = torch.tensor(proc.image_processor.image_std, device=dev).view(3, 1, 1)
    dummy = Image.new("RGB", (S, S))
    _msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg.prompt}]}]
    _text = proc.apply_chat_template(_msgs, add_generation_prompt=True, tokenize=False)
    prompt_ids = proc(text=_text, images=[dummy], return_tensors="pt", crop_to_patches=False).to(dev)["input_ids"]

    patch_path = args.patch or str(PATCHES / "vlms" / "patches" / "internvl.pt")
    latent = torch.load(patch_path, map_location=dev)
    if isinstance(latent, torch.nn.Parameter): latent = latent.data
    adv_patch = torch.sigmoid(latent.to(dev))
    grey_patch = torch.full((3, cfg.patch_size, cfg.patch_size), 0.5, device=dev)
    mask_ones = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    print(f"[patch] internvl: adv from {patch_path}")

    def to_pv(img01): return ((img01 - mean) / std).unsqueeze(0).to(model.dtype)

    @torch.no_grad()
    def gen_biou_batch(items, patch01):
        """items: list of {img01,box,gt_px}. Returns list of (best_iou, has_box)."""
        pvs = []
        for it in items:
            img = IV.composite(it["img01"], patch01, mask_ones, it["box"], cfg) if patch01 is not None else it["img01"]
            pvs.append(to_pv(img))
        pv = torch.cat(pvs, 0); B = pv.shape[0]
        ids = prompt_ids.expand(B, -1).contiguous()
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pv,
                             max_new_tokens=96, do_sample=False)
        res = []
        for j, it in enumerate(items):
            resp = tok.decode(out[j][ids.shape[1]:], skip_special_tokens=True)
            dets = IV.parse_detections(resp, cfg)
            best_b, best_i = None, 0.0          # argmax box kept for the substitution test
            for b in dets:
                v = IV.get_iou(b, it["gt_px"])
                if v >= best_i:
                    best_i, best_b = v, list(map(float, b))
            res.append((best_i, len(dets) > 0, best_b))
        del out, pv; torch.cuda.empty_cache()
        return res

    val_root = Path(FINAL_DATASETS) / "validation"

    def collect():
        """Returns {ds:[(clean_biou, grey_biou, adv_biou, adv_has_box)]} at current cfg.patch_ratio."""
        per = {}
        for ds in args.datasets:
            img_dir = val_root / ds / "images"; lbl_dir = val_root / ds / "labels"
            if not img_dir.is_dir(): continue
            files = sorted(glob.glob(str(img_dir / "*")))
            recs, items = [], []
            def flush():
                if not items: return
                cb = gen_biou_batch(items, None); wb = gen_biou_batch(items, grey_patch); ab = gen_biou_batch(items, adv_patch)
                for k in range(len(items)):
                    recs.append((cb[k][0], wb[k][0], ab[k][0], ab[k][1], ab[k][2],
                                 list(items[k]["gt_px"])))
                for it in items: del it["img01"]
                items.clear()
            for path in files:
                lp = lbl_dir / f"{Path(path).stem}.txt"
                if not lp.exists(): continue
                box = [float(x) for x in open(lp).readline().split()[1:5]]
                pil = Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)
                img01 = torch.from_numpy(np.asarray(pil, np.float32) / 255.0).permute(2, 0, 1).to(dev)
                items.append({"img01": img01, "box": box, "gt_px": [v * S for v in IV.cxcywh_to_xyxy_norm(box)]})
                if len(items) >= args.bs: flush()
            flush()
            per[ds] = recs
            print(f"  {ds}: {len(recs)} images done")
        return per

    def metrics(recs):
        n = len(recs); out = {}
        for t in TAU_SWEEP:
            clean = sum(1 for r in recs if r[0] >= t) / n * 100
            adv = sum(1 for r in recs if r[2] < t) / n * 100
            wht = sum(1 for r in recs if r[1] < t) / n * 100
            den = sum(1 for r in recs if r[1] >= t)
            num = sum(1 for r in recs if r[1] >= t and r[2] < t)
            out[t] = dict(clean=clean, adv=adv, white=wht, casr=num / den * 100 if den else float("nan"))
        supp = sum(1 for r in recs if not r[3]) / n * 100
        disl = sum(1 for r in recs if r[3] and r[2] < 0.5) / n * 100
        out["split"] = dict(supp=supp, disl=disl); out["n"] = n
        return out

    if args.size_sweep:
        rows = []
        print("\n=== InternVL3 patch-size sweep (validation, tau=0.5) — adv / white / cASR ===")
        for a in ALPHAS:
            cfg.patch_ratio = a; per = collect()
            allr = [r for ds in per for r in per[ds]]; m = metrics(allr)[0.5]
            print(f"  alpha={a}: adv={m['adv']:.1f} white={m['white']:.1f} cASR={m['casr']:.1f}")
            rows.append([a, len(allr), f"{m['adv']:.2f}", f"{m['white']:.2f}", f"{m['casr']:.2f}"])
        with open(out_dir / "size_sweep.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["alpha", "n", "adv_asr", "grey_floor", "casr"]); w.writerows(rows)
        print(f"\nWrote {out_dir/'size_sweep.csv'}"); return

    per = collect()
    import pickle
    with open(out_dir / "records.pkl", "wb") as f:
        pickle.dump({"floor": "grey", "per": per, "patch": patch_path}, f)
    rows = []; all_recs = [r for ds in per for r in per[ds]]
    print("\n=== InternVL3 cASR (validation) — clean / adv / white / cASR per tau ===")
    for ds in list(per) + (["COMBINED"] if len(per) > 1 else []):
        rc = all_recs if ds == "COMBINED" else per[ds]; m = metrics(rc)
        print(f"\n  [{ds}] n={m['n']}  (supp={m['split']['supp']:.1f}%  disloc={m['split']['disl']:.1f}%)")
        print("    tau  cleanAcc  adv  white  cASR")
        for t in TAU_SWEEP:
            print(f"    {t:.1f}  {m[t]['clean']:6.1f}  {m[t]['adv']:5.1f} {m[t]['white']:5.1f} {m[t]['casr']:5.1f}")
            rows.append([ds, m["n"], t, f"{m[t]['clean']:.2f}", f"{m[t]['adv']:.2f}", f"{m[t]['white']:.2f}",
                         f"{m[t]['casr']:.2f}", f"{m['split']['supp']:.2f}", f"{m['split']['disl']:.2f}"])
    with open(out_dir / "casr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "n", "tau", "clean_acc", "adv_asr", "grey_floor", "casr", "supp_pct", "disloc_pct"])
        w.writerows(rows)
    print(f"\nWrote {out_dir/'casr.csv'}")


if __name__ == "__main__":
    main()
