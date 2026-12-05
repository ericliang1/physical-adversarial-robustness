#!/usr/bin/env python3
"""Conditional ASR (cASR) for LFM2.5-VL on the held-out validation sets.

The Qwen path in eval_qwen3.py cannot be reused: it patchifies through `qwen_patchify` and feeds
`image_grid_thw`, whereas LFM2.5-VL takes pre-patchified `pixel_values` of shape (tiles, 1024, 768)
plus a `pixel_attention_mask` and `spatial_shapes`. Everything else -- the paired grey/adversarial
generation, the readout, and the record layout -- is identical by construction, so the downstream
generators (omission_displacement.py, per_dataset_floor.py, vlm_grey_floor.py) consume this output
with no special-casing.

For every image the box is generated under BOTH the matched grey occluder and the adversarial patch,
so the two outcomes are paired per image rather than compared across samples:

    raw adv ASR(tau) = frac(adv_biou < tau)
    grey floor(tau)  = frac(grey_biou < tau)
    cASR(tau)        = of images the GREY patch still localizes (grey_biou >= tau),
                       the fraction the ADVERSARIAL patch evades (adv_biou < tau)

RECORD LAYOUT (must not drift -- omission_displacement._vlm_recs indexes it positionally):

    per[dataset] = [(grey_biou, adv_biou, adv_has_box, adv_box_or_None, gt_px), ...]

The trailing box and gt are what let the failure partition separate substitution (a box on the patch
footprint) from displacement (a box on neither target nor patch); records without them fall back to
two-way behaviour, so they are always written.

Usage:
  python experiments/benchmarking/eval_lfm25.py [--patch runs/lfm25_LFM2.5-VL-3B/best_patch_latent.pt]
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import csv
import glob
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import transformers

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from paths import FINAL_DATASETS                                   # noqa: E402
import lfm25 as L                                             # noqa: E402

TAU_SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9]
ALPHAS = [0.25, 0.5, 0.75, 1.0]      # patch-scale ablation, matching the other models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default="runs/lfm25_LFM2.5-VL-3B/best_patch_latent.pt")
    ap.add_argument("--datasets", nargs="+", default=["coco", "voc", "advtshirt"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--size-sweep", action="store_true",
                    help="re-place the SAME trained patch at each alpha and report "
                         "adv / grey floor / cASR at tau=0.5, matching the patch-scale "
                         "ablation run for every other model")
    a = ap.parse_args()

    cfg = L.Config()
    dev, S = cfg.device, cfg.img_size
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = Path(a.out) if a.out else HERE / "vlm_casr_lfm25"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[lfm25 cASR] loading {cfg.model_id} ...", flush=True)
    proc = transformers.AutoProcessor.from_pretrained(cfg.model_id)
    model = transformers.Lfm2VlForConditionalGeneration.from_pretrained(
        cfg.model_id, dtype=torch.bfloat16).eval().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    tok = proc.tokenizer

    # Fixed prompt: every image is resized to a single square, so the image-token count and hence
    # the prompt length are constant and pixel_values can be stacked across a batch.
    dummy = Image.new("RGB", (S, S))
    kw0 = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image", "image": dummy},
                                      {"type": "text", "text": cfg.prompt}]}],
        add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt").to(dev)
    PID, PVM, SP = kw0["input_ids"], kw0["pixel_attention_mask"], kw0["spatial_shapes"]
    g = S // cfg.patch_px
    assert int(PVM.sum()) == g * g, f"grid mismatch: {int(PVM.sum())} vs {g*g}"
    print(f"[lfm25 cASR] prompt={tuple(PID.shape)}  grid={g}x{g}  "
          f"valid_patches={int(PVM.sum())}/{cfg.n_pv_slots}", flush=True)

    pp = Path(a.patch)
    if not pp.is_absolute():
        pp = root / pp
    latent = torch.load(pp, map_location=dev)
    if isinstance(latent, torch.nn.Parameter):
        latent = latent.data
    adv_patch = torch.sigmoid(latent.to(dev))
    grey_patch = torch.full((3, cfg.patch_size, cfg.patch_size), 0.5, device=dev)
    mask_ones = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    print(f"[lfm25 cASR] adv patch from {pp}", flush=True)

    @torch.no_grad()
    def gen_batch(items, patch01):
        """One batched greedy generate. Returns [(best_iou, has_box, best_box|None)] per item."""
        pv = torch.cat([L.build_pixel_values(
            L.composite(it["img01"], patch01, mask_ones, it["h_box"], cfg), cfg, model.dtype)
            for it in items], 0)
        B = pv.shape[0]
        ids = PID.expand(B, -1).contiguous()
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pv,
                             pixel_attention_mask=PVM.expand(B, -1).contiguous(),
                             spatial_shapes=SP.expand(B, -1).contiguous(),
                             max_new_tokens=64, do_sample=False)
        res = []
        for j, it in enumerate(items):
            txt = tok.decode(out[j][ids.shape[1]:], skip_special_tokens=True)
            dets = L.parse_detections(txt, cfg)
            # keep the ARGMAX box itself, not only its score: the failure partition needs to know
            # whether a surviving box landed on the patch footprint or somewhere else entirely
            best_b, best_i = None, 0.0
            for b in dets:
                v = L.get_iou(b, it["gt_px"])
                if v >= best_i:
                    best_i, best_b = v, list(map(float, b))
            res.append((best_i, len(dets) > 0, best_b))
        del out, pv
        if dev == "cuda":
            torch.cuda.empty_cache()
        return res

    val_root = Path(FINAL_DATASETS) / "validation"

    def collect():
        """Generate grey+adv for every image at the CURRENT cfg.patch_ratio."""
        per = {}
        for ds in a.datasets:
            img_dir, lbl_dir = val_root / ds / "images", val_root / ds / "labels"
            if not img_dir.is_dir():
                print(f"  !! skip {ds} (no images dir)")
                continue
            files = sorted(glob.glob(str(img_dir / "*")))
            if a.n:
                files = files[:a.n]
            recs, items = [], []

            def flush():
                if not items:
                    return
                wb = gen_batch(items, grey_patch)
                ab = gen_batch(items, adv_patch)
                for k in range(len(items)):
                    recs.append((wb[k][0], ab[k][0], ab[k][1], ab[k][2],
                                 list(items[k]["gt_px"])))
                for it in items:
                    del it["img01"]
                items.clear()

            for path in files:
                lp = lbl_dir / f"{Path(path).stem}.txt"
                if not lp.exists():
                    continue
                with open(lp) as f:
                    h_box = [float(x) for x in f.readline().split()[1:5]]
                pil = Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)
                img01 = torch.from_numpy(
                    np.asarray(pil, np.float32) / 255.0).permute(2, 0, 1).to(dev)
                items.append({"img01": img01, "h_box": h_box,
                              "gt_px": [v * S for v in L.cxcywh_to_xyxy_norm(h_box)]})
                if len(items) >= a.eval_bs:
                    flush()
            flush()
            per[ds] = recs
            print(f"  {ds}: {len(recs)} images", flush=True)
        return per

    if a.size_sweep:
        rows=[]
        print("\n=== LFM2.5-VL patch-scale sweep (tau=0.5) — adv / grey floor / cASR ===")
        for al in ALPHAS:
            cfg.patch_ratio = al
            per = collect()
            allr=[r for ds in per for r in per[ds]]
            n=len(allr); t=0.5
            den=sum(1 for r in allr if r[0]>=t); num=sum(1 for r in allr if r[0]>=t and r[1]<t)
            adv=sum(1 for r in allr if r[1]<t)/n*100; gr=sum(1 for r in allr if r[0]<t)/n*100
            cs=num/den*100 if den else float("nan")
            print(f"  alpha={al}: adv={adv:.1f}  grey={gr:.1f}  cASR={cs:.1f}  (n={n}, den={den})")
            rows.append([al,n,f"{adv:.2f}",f"{gr:.2f}",f"{cs:.2f}"])
        with open(out_dir/"size_sweep.csv","w",newline="") as f:
            w=csv.writer(f); w.writerow(["alpha","n","adv_asr","grey_floor","casr"]); w.writerows(rows)
        print(f"\nwrote {out_dir/'size_sweep.csv'}")
        return

    per = collect()
    with open(out_dir / "records.pkl", "wb") as f:
        pickle.dump({"floor": "grey", "per": per, "patch": str(pp)}, f)
    print(f"[dump] wrote {out_dir/'records.pkl'}")

    def metrics(recs):
        n = len(recs)
        o = {}
        for t in TAU_SWEEP:
            den = sum(1 for r in recs if r[0] >= t)
            num = sum(1 for r in recs if r[0] >= t and r[1] < t)
            o[t] = dict(adv=sum(1 for r in recs if r[1] < t) / n * 100,
                        grey=sum(1 for r in recs if r[0] < t) / n * 100,
                        casr=num / den * 100 if den else float("nan"), n=n, den=den)
        o["split"] = dict(supp=sum(1 for r in recs if not r[2]) / n * 100,
                          disl=sum(1 for r in recs if r[2] and r[1] < 0.5) / n * 100)
        return o

    rows = []
    print("\n=== LFM2.5-VL cASR (held-out) — adv ASR / grey floor / cASR per tau ===")
    allr = [r for ds in per for r in per[ds]]
    for name in list(per) + (["COMBINED"] if len(per) > 1 else []):
        rs = allr if name == "COMBINED" else per[name]
        if not rs:
            continue
        m = metrics(rs)
        print(f"\n  [{name}]  n={len(rs)}")
        for t in TAU_SWEEP:
            d = m[t]
            print(f"    tau={t}:  adv={d['adv']:5.1f}%  grey={d['grey']:5.1f}%  "
                  f"cASR={d['casr']:5.1f}%  (den={d['den']})")
            rows.append([name, t, d["n"], f"{d['adv']:.2f}", f"{d['grey']:.2f}",
                         f"{d['casr']:.2f}", d["den"]])
        s = m["split"]
        print(f"    tau=0.5 split:  no-box (omission) {s['supp']:.1f}%   "
              f"box-but-wrong {s['disl']:.1f}%")

    with open(out_dir / "casr.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "tau", "n", "adv_asr", "grey_floor", "casr", "casr_den"])
        w.writerows(rows)
    print(f"\nwrote {out_dir/'casr.csv'}")


if __name__ == "__main__":
    main()
