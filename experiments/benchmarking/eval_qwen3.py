#!/usr/bin/env python3
"""
Conditional ASR (cASR) for a VLM on the held-out VALIDATION sets.

For every image we generate the box under BOTH the grey patch and the adversarial
patch (so outcomes are paired by construction), record each best IoU, then compute:

  raw adv ASR(tau) = frac(adv_biou < tau)
  grey floor(tau) = frac(grey_biou < tau)
  cASR(tau)        = of images the GREY patch still localizes (grey_biou >= tau),
                     the fraction the ADV patch evades (adv_biou < tau).   in [0,100]

Reports per dataset + combined, at every tau, and the suppression/dislocalization split.
Writes vlm_casr_<model>/casr.csv

Usage:
  python eval_qwen3.py --model qwen3     # Qwen3-VL  (qwen3)
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import os
import sys
import csv
import glob
import argparse
import importlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from paths import FINAL_DATASETS

TAU_SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9]
ALPHAS = [0.25, 0.5, 0.75, 1.0]             # patch-size sweep (Fig 2 analog)
MOD = {"qwen3": "qwen3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MOD), default="qwen3")
    ap.add_argument("--datasets", nargs="+", default=["coco", "voc", "advtshirt"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--patch", default=None)
    ap.add_argument("--size-sweep", action="store_true", help="patch-size ablation (Fig 2) instead of IoU sweep")
    ap.add_argument("--eval-bs", type=int, default=8, help="generation batch size (1 = per-image, canonical)")
    ap.add_argument("--out", default=None, help="output directory for records.pkl and casr.csv. Defaults to the CANONICAL location every downstream table reads, so an evaluation on a different dataset must pass its own path or it silently destroys the benchmark it is being compared against.")
    args = ap.parse_args()

    Q = importlib.import_module(MOD[args.model])
    cfg = Q.Config(); dev = cfg.device
    out_dir = Path(args.out) if args.out else HERE / f"vlm_casr_{args.model}"
    out_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(cfg.model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        cfg.model_id, torch_dtype=torch.bfloat16).eval().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    ip = processor.image_processor
    PS = getattr(ip, "patch_size", 14); MS = getattr(ip, "merge_size", 2); TPS = getattr(ip, "temporal_patch_size", 2)
    mean = torch.tensor(ip.image_mean, device=dev); std = torch.tensor(ip.image_std, device=dev)
    S = cfg.img_size
    gen_cfg = dict(max_new_tokens=128, do_sample=False)

    def build_prompt_inputs(pil):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": pil}, {"type": "text", "text": cfg.prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return processor(text=[text], images=[pil], return_tensors="pt").to(dev)

    # patches
    patch_path = args.patch or os.path.join(cfg.out_dir, "best_patch_latent.pt")
    latent = torch.load(patch_path, map_location=dev)
    if isinstance(latent, torch.nn.Parameter):
        latent = latent.data
    adv_patch = torch.sigmoid(latent.to(dev))
    grey_patch = torch.full((3, cfg.patch_size, cfg.patch_size), 0.5, device=dev)
# mid-grey occlusion control: identical geometry to the adversarial patch, so the
# difference isolates the optimised pattern from mere coverage.
    mask_ones = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    print(f"[patch] {args.model}: adv from {patch_path}")

    EVAL_BS = args.eval_bs

    def gen_biou_batch(items, patch01):
        """items: list of {img01,h_box,gt_px,gi}. ONE batched generate (all prompts equal length,
        so input_ids stack with no padding -> outputs identical to per-image greedy decoding)."""
        pvs, grids, idl = [], [], []
        for it in items:
            img = Q.composite(it["img01"], patch01, mask_ones, it["h_box"], cfg)
            pvs.append(Q.qwen_patchify(img, mean, std, PS, MS, TPS)[0].to(model.dtype))
            grids.append(it["gi"]["image_grid_thw"]); idl.append(it["gi"]["input_ids"])
        pv = torch.cat(pvs, 0); grid = torch.cat(grids, 0); ids = torch.cat(idl, 0)
        with torch.no_grad():
            out = model.generate(pixel_values=pv, input_ids=ids,
                                 attention_mask=torch.ones_like(ids), image_grid_thw=grid, **gen_cfg)
        res = []
        for j, it in enumerate(items):
            resp = processor.tokenizer.decode(out[j][ids.shape[1]:], skip_special_tokens=True)
            dets = Q.parse_detections(resp, cfg)
            # keep the ARGMAX box, not just its score: the three-way plane needs to know whether the
            # surviving box landed on the patch footprint (substitution) or elsewhere (displacement)
            best_b, best_i = None, 0.0
            for b in dets:
                v = Q.get_iou(b, it["gt_px"])
                if v >= best_i:
                    best_i, best_b = v, list(map(float, b))
            res.append((best_i, len(dets) > 0, best_b))
        del out, pv
        if dev == "cuda":
            torch.cuda.empty_cache()
        return res

    val_root = Path(FINAL_DATASETS) / "validation"

    def collect_recs():
        """Generate grey+adv per image at the CURRENT cfg.patch_ratio. Returns {ds:[(wb,ab,ahas)]}."""
        per = {}
        for ds in args.datasets:
            img_dir = val_root / ds / "images"; lbl_dir = val_root / ds / "labels"
            if not img_dir.is_dir():
                print(f"!! skip {ds}"); continue
            files = sorted(glob.glob(str(img_dir / "*")))
            if args.n:
                files = files[:args.n]
            recs, items = [], []

            def flush():
                if not items:
                    return
                wb = gen_biou_batch(items, grey_patch)
                ab = gen_biou_batch(items, adv_patch)
                for k in range(len(items)):
                    recs.append((wb[k][0], ab[k][0], ab[k][1], ab[k][2], list(items[k]["gt_px"])))
                    # (grey_biou, adv_biou, adv_has_box, adv_box, gt_px)
                for it in items:
                    del it["img01"]
                items.clear()

            for path in files:
                idn = Path(path).stem; lpath = lbl_dir / f"{idn}.txt"
                if not lpath.exists():
                    continue
                with open(lpath) as f:
                    h_box = [float(x) for x in f.readline().split()[1:5]]
                pil = Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)
                img01 = torch.from_numpy(np.asarray(pil, np.float32) / 255.0).permute(2, 0, 1).to(dev)
                gt_px = [v * S for v in Q.cxcywh_to_xyxy_norm(h_box)]
                items.append({"img01": img01, "h_box": h_box, "gt_px": gt_px, "gi": build_prompt_inputs(pil)})
                if len(items) >= EVAL_BS:
                    flush()
            flush()
            per[ds] = recs
            print(f"  {ds}: {len(recs)} images done")
        return per

    def metrics(recs):
        n = len(recs)
        out = {}
        for t in TAU_SWEEP:
            adv_asr = sum(1 for r in recs if r[1] < t) / n * 100
            wht     = sum(1 for r in recs if r[0] < t) / n * 100
            den = sum(1 for r in recs if r[0] >= t)            # white-detected (survivors)
            num = sum(1 for r in recs if r[0] >= t and r[1] < t)  # adv evades them
            cas = num / den * 100 if den else float("nan")
            out[t] = dict(adv=adv_asr, white=wht, casr=cas, n=n, den=den)
        # suppression/dislocalization at tau=0.5 on adv
        supp = sum(1 for r in recs if not r[2]) / n * 100
        disl = sum(1 for r in recs if r[2] and r[1] < 0.5) / n * 100
        out["split"] = dict(supp=supp, disl=disl)
        return out

    if args.size_sweep:
        # Fig 2 analog: re-place the trained patch at each alpha; report raw/white/cASR at tau=0.5
        rows = []
        print(f"\n=== {args.model} patch-size sweep (validation, tau=0.5) — adv / white / cASR ===")
        for a in ALPHAS:
            cfg.patch_ratio = a
            print(f"  -- alpha={a} --")
            per = collect_recs()
            allr = [r for ds in per for r in per[ds]]
            m = metrics(allr)[0.5]
            print(f"  alpha={a}: adv={m['adv']:.1f}  white={m['white']:.1f}  cASR={m['casr']:.1f}")
            rows.append([a, m["n"], f"{m['adv']:.2f}", f"{m['white']:.2f}", f"{m['casr']:.2f}"])
        with open(out_dir / "size_sweep.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["alpha", "n", "adv_asr", "grey_floor", "casr"]); w.writerows(rows)
        print(f"\nWrote {out_dir / 'size_sweep.csv'}")
        return

    per = collect_recs()
    import pickle
    with open(out_dir / "records.pkl", "wb") as f:
        pickle.dump({"floor": "grey", "per": per, "patch": patch_path}, f)   # per={ds:[(wb,ab,ah)]} for bootstrap CIs
    print(f"[dump] wrote {out_dir/'records.pkl'}")
    rows = []
    print(f"\n=== {args.model} cASR (validation) — adv ASR / grey floor / cASR per tau ===")
    all_recs = [r for ds in per for r in per[ds]]
    for ds in list(per) + (["COMBINED"] if len(per) > 1 else []):
        rc = all_recs if ds == "COMBINED" else per[ds]
        m = metrics(rc)
        print(f"\n  [{ds}] n={len(rc)}  (supp={m['split']['supp']:.1f}%  disloc={m['split']['disl']:.1f}%)")
        print("    tau   adv   white  cASR")
        for t in TAU_SWEEP:
            print(f"    {t:.1f}  {m[t]['adv']:5.1f} {m[t]['white']:5.1f} {m[t]['casr']:5.1f}")
            rows.append([ds, len(rc), t, f"{m[t]['adv']:.2f}", f"{m[t]['white']:.2f}", f"{m[t]['casr']:.2f}",
                         f"{m['split']['supp']:.2f}", f"{m['split']['disl']:.2f}"])

    with open(out_dir / "casr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "n", "tau", "adv_asr", "grey_floor", "casr", "supp_pct", "disloc_pct"])
        w.writerows(rows)
    print(f"\nWrote {out_dir / 'casr.csv'}")


if __name__ == "__main__":
    main()
