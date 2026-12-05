#!/usr/bin/env python3
"""
Build per-dataset VALIDATION sets from the held-out 20% of every dataset.

filterdataset.py filters each dataset to exactly-1-person images (default
--method gt, model-agnostic) ONCE, then makes a reproducible 80/20 split:
    final_datasets/<name>/train/   -> 80%, combined into unified_train/ (used in training)
    final_datasets/<name>/test/    -> 20%, held out and NEVER seen during training

Because filtering happens before the split, train and test are filtered
identically; the test/ split is the clean held-out 20%.

This script gathers those test/ splits into one validation/ folder with a clean
subfolder per dataset (coco, voc, advtshirt, ...), each mirroring the detector
dataset layout:

    final_datasets/validation/
        coco/{images,labels,adv_labels}
        voc/{images,labels,adv_labels}
        advtshirt/{images,labels,adv_labels}

Filenames keep their originals (no prefixing) since each dataset is isolated in
its own subfolder, so you can evaluate and report ASR per dataset.

Run:  python make_validation_sets.py
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import shutil
from pathlib import Path

from paths import FINAL_DATASETS

SPLIT    = "test"                 # the held-out 20% written by filterdataset.py
OUT_NAME = "validation"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SUBDIRS  = ("images", "labels", "adv_labels")


def main():
    root = Path(FINAL_DATASETS)
    out  = root / OUT_NAME

    # Discover datasets: any subdir (not a unified_*/validation set) with a test/ split.
    datasets = sorted(
        d.name for d in root.iterdir()
        if d.is_dir() and d.name != OUT_NAME and not d.name.startswith("unified")
        and (d / SPLIT / "images").is_dir()
    )
    if not datasets:
        raise SystemExit(f"No <dataset>/{SPLIT}/images found under {root}")

    # Fresh output so re-runs are idempotent.
    if out.exists():
        shutil.rmtree(out)

    total = 0
    for name in datasets:
        src = root / name / SPLIT
        dst = out / name
        imgs = sorted(p for p in (src / "images").iterdir()
                      if p.suffix.lower() in IMG_EXTS)
        for sub in SUBDIRS:
            (dst / sub).mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy2(img, dst / "images" / img.name)
            for sub in ("labels", "adv_labels"):     # adv_labels may be absent for some datasets
                lab = src / sub / f"{img.stem}.txt"
                if lab.exists():
                    shutil.copy2(lab, dst / sub / lab.name)
        print(f"  {name}: {len(imgs)} val images -> {dst}")
        total += len(imgs)

    print(f"\nValidation sets for {len(datasets)} datasets, {total} images total -> {out}")


if __name__ == "__main__":
    main()
