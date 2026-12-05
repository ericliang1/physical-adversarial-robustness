#!/usr/bin/env python3
"""Clean localization accuracy for ALL eleven models, through one code path.

Table 1 currently has clean accuracy for the six detectors (from eval_detectors.py) and for
MiniCPM-V-4.6 (from eval_mcpm46.py), and nothing for the other four VLMs. Worse, the two numbers
that exist come from different scripts, so a reader cannot tell whether a difference between families
reflects the models or the measurement.

This computes it once, for everything, with the SAME rule the attacked conditions use:

    correct  <=>  the model's own box overlaps the ground-truth person box at IoU >= tau

No patch, no occlusion — just the unattacked image. That makes clean accuracy the denominator every
conditional rate in the paper is conditioned on, measured the same way for a YOLO head and a language
decoder.

Datasets: COCO + VOC. AdvTshirt is excluded because its subjects already wear adversarial patches, so
it has no clean condition — the same reason it is excluded from CA.

Usage:
  python experiments/benchmarking/clean_accuracy.py                       all models
  python experiments/benchmarking/clean_accuracy.py --models pali qwen3   subset
  python experiments/benchmarking/clean_accuracy.py --n 50                quick check
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import csv
import importlib
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "vlms"))
sys.path.insert(0, str(ROOT / "tools" / "detectors"))
from paths import FINAL_DATASETS, RECORDS                          # noqa: E402

TAU = 0.5
MIN_CONF = 0.05      # detector proposal floor; gamma (the reporting gate) is applied in _detected
DATASETS = ["coco", "voc"]   # default; --datasets overrides (e.g. a domain-shift split)
OUT = ROOT / "results/tables/clean_accuracy.csv"

DET = {  # key: (module, Trainer class, weights, paper name, model-id)
    "yolo11":    ("yolo11",    "Yolo11Trainer",        "yolo11s.pt",         "YOLO11s", None),
    "yolo26":    ("yolo26",      "Yolo26Trainer",        "yolo26s.pt",         "YOLO26s", None),
    "rtdetr":    ("rtdetr",      "RTDetrUnifiedTrainer", None,                 "RT-DETRv2", None),
    "yoloworld": ("yoloworld", "YoloWorldTrainer",     "yolov8s-worldv2.pt", "YOLO-World", None),
    "gdino_t":   ("gdino_t",      "GDinoUnifiedTrainer",  None, "MM-GDINO-T", "IDEA-Research/grounding-dino-tiny"),
    "gdino_b":   ("gdino_b",  "GDinoUnifiedTrainer",  None, "GDINO-Base", "IDEA-Research/grounding-dino-base"),
}
VLM = {"pali": "PaliGemma2", "internvl": "InternVL3", "qwen3": "Qwen3-VL",
       "mcpm46": "MiniCPM-V-4.6", "lfm25": "LFM2.5-VL-3B"}


def clean_vlm(key, n_max):
    """Fraction of images where the VLM's own box clears IoU >= TAU, per dataset."""
    import vlm_wrappers as MPatch
    B = MPatch.build(key)
    out = {}
    for ds in DATASETS:
        items = MPatch.load_items(Path(FINAL_DATASETS) / "validation", [ds])
        if n_max:
            items = items[:n_max]
        ok = tot = 0
        for path, lp in items:
            from PIL import Image
            box = [float(x) for x in open(lp).readline().split()[1:5]]
            pil = Image.open(path).convert("RGB")
            kw = B["fkw"](pil, box, None)                      # None = no patch: the clean condition
            txt = B["gen_text"](kw)
            ok += int(MPatch.score_box(txt, box, B, TAU))       # shared readout, handles pali's <loc>
            tot += 1
            torch.cuda.empty_cache()
        out[ds] = (ok, tot)
        print(f"    {ds:10s} {ok}/{tot} = {100*ok/max(tot,1):5.1f}%", flush=True)
    del B
    torch.cuda.empty_cache()
    return out


def clean_det(key, n_max, device):
    """Same rule for a detector: its own box at IoU >= TAU, at the model's reporting threshold."""
    import eval_detectors as ED
    mod_name, cls, weights, paper, mid = DET[key]
    mod = importlib.import_module(mod_name)
    cfg = mod.Config()
    if weights:
        cfg.weights = weights
    if mid:
        cfg.model_id = mid
    cfg.device = device
    trainer = getattr(mod, cls)(cfg)
    spec = ED.MODELS[key]
    gamma = ED.REP_THRESH[spec["category"]]
    from torch.utils.data import DataLoader
    val_root = Path(FINAL_DATASETS) / "validation"
    out = {}
    for ds in DATASETS:
        ds_dir = val_root / ds
        if not (ds_dir / "images").is_dir():
            print(f"    {ds:10s} (not found at {ds_dir})", flush=True)
            continue
        # Same ValDataset/DataLoader eval_detectors uses, so the clean condition here is byte-for-
        # byte the one the attacked conditions are conditioned on — not a re-implementation.
        dset = ED.ValDataset(ds_dir)
        if n_max:                       # --n applies to BOTH families or it silently lies
            dset = torch.utils.data.Subset(dset, range(min(n_max, len(dset))))
        loader = DataLoader(dset, batch_size=8, shuffle=False)
        recs = ED.collect(trainer, spec["family"], loader, "clean", device, MIN_CONF)
        ok = sum(1 for r in recs if ED._detected(r, gamma, TAU))
        out[ds] = (ok, len(recs))
        print(f"    {ds:10s} {ok}/{len(recs)} = {100*ok/max(len(recs),1):5.1f}%", flush=True)
    del trainer
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(DET) + list(VLM))
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="evaluate on these splits instead of coco+voc; a held-out "
                         "domain-shift split must NOT be pooled into the combined "
                         "column, so it is written under its own dataset name")
    ap.add_argument("--n", type=int, default=0, help="cap images per dataset (0 = all)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    global DATASETS
    if a.datasets: DATASETS = a.datasets

    rows = []
    for key in a.models:
        name = DET[key][3] if key in DET else VLM.get(key, key)
        fam = "detector" if key in DET else "VLM"
        print(f"\n[{name}] ({fam})", flush=True)
        try:
            res = clean_det(key, a.n, a.device) if key in DET else clean_vlm(key, a.n)
        except Exception as e:
            print(f"    FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        tot_ok = sum(v[0] for v in res.values())
        tot_n = sum(v[1] for v in res.values())
        for ds, (ok, n) in res.items():
            rows.append([name, fam, ds, ok, n, f"{100*ok/max(n,1):.1f}"])
        # A held-out domain-shift split must not acquire a "combined" row: that label means the
        # in-distribution pool (COCO+VOC) everywhere else in the results, and a second row under the
        # same name would silently overwrite it.
        if tot_n and not a.datasets:
            rows.append([name, fam, "combined", tot_ok, tot_n, f"{100*tot_ok/tot_n:.1f}"])
            print(f"    {'COMBINED':10s} {tot_ok}/{tot_n} = {100*tot_ok/tot_n:5.1f}%", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    HDR = ["model", "family", "dataset", "correct", "n", "accuracy_pct"]
    merged = {}
    if OUT.exists():                      # keep rows for models this invocation did not run
        with open(OUT) as f:
            for r in csv.DictReader(f):
                merged[(r["model"], r["dataset"])] = [r[h] for h in HDR]
    for r in rows:
        merged[(r[0], r[2])] = r
    order = {n: i for i, n in enumerate([DET[k][3] for k in DET] + list(VLM.values()))}
    out = sorted(merged.values(), key=lambda r: (order.get(r[0], 99),
                                                 {"coco": 0, "voc": 1}.get(r[2], 2)))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HDR)
        w.writerows(out)
    # count the FILE, not this invocation: printing len(rows) after a partial re-run reads as
    # "the other models were dropped" when they were merged in fine.
    print(f"\nwrote {OUT}  ({len(out)} rows / {len({r[0] for r in out})} models total, "
          f"{len(rows)} written this run, tau={TAU}, datasets={'+'.join(DATASETS)})")


if __name__ == "__main__":
    main()
