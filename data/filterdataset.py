#!/usr/bin/env python3
"""
Build single-person datasets, an 80/20 split per dataset, and one unified
training set combining the train splits of all datasets.

Source resolution per dataset (auto-detected):
  - If <dataset>/<subset>/images exists  (e.g. coco_one_person/val/images),
    that subset is used as the source.  --subset controls which (default: val).
  - Else if <dataset>/images exists       (e.g. AdvT-shirt/1_person/images),
    the flat layout is used.

So COCO/VOC (train/ + val/) are filtered+split from their val/ subset, and
AdvTshirt (flat images/labels/adv_labels) is filtered+split as-is.

Person counting:
  --method gt    (DEFAULT, RECOMMENDED) count persons from GT YOLO-format labels
                 (lines whose class id == --person-class). Model-agnostic / fair.
  --method yolo  run YOLOv8 at --conf and count person detections (biases toward YOLO).

Output:
  <out>/<name>/train/{images,labels[,adv_labels]}    (80%, kept separate per dataset)
  <out>/<name>/test/{images,labels[,adv_labels]}      (20% held-out)
  <out>/<name>/{train.txt,test.txt}                   (reproducible split manifests)
  <out>/unified_train/{images,labels[,adv_labels]}    (all datasets' 80% TRAIN combined,
                                                       filenames prefixed by dataset)
  <out>/unified_train/sources.txt

Originals are never modified unless --delete-originals is set.
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))

import argparse
import random
import shutil
from pathlib import Path

from paths import COCO_ONE, VOC_ONE, ADVTSHIRT_1P, FINAL_DATASETS

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
LABEL_SUBDIRS = ("labels", "adv_labels")

DEFAULT_DATASETS = [str(COCO_ONE), str(VOC_ONE), str(ADVTSHIRT_1P)]
DEFAULT_OUT = str(FINAL_DATASETS)


def clean_name(path: str) -> str:
    p = Path(path)
    base = p.name.lower()
    if base in ("1_person", "one_person"):       # AdvT-shirt/1_person -> advtshirt
        base = p.parent.name.lower()
    base = base.replace("_one_person", "").replace("-", "").replace(" ", "")
    return base


def resolve_source(dataset_dir: Path, subset: str) -> Path:
    """Return the dir containing images/ + labels/ for this dataset."""
    if (dataset_dir / subset / "images").is_dir():
        return dataset_dir / subset          # train/val-structured (COCO, VOC)
    if (dataset_dir / "images").is_dir():
        return dataset_dir                   # flat (AdvTshirt)
    raise FileNotFoundError(
        f"No images/ found in {dataset_dir}/{subset}/ or {dataset_dir}/")


# ----------------------------- person counting ----------------------------- #
def count_persons_gt(label_path: Path, person_class: int) -> int:
    if not label_path.exists():
        return -1
    n = 0
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if parts and int(float(parts[0])) == person_class:
                n += 1
    return n


def count_persons_yolo(model, image_path: Path, conf: float) -> int:
    res = model.predict(source=str(image_path), conf=conf, classes=[0], verbose=False)
    return len(res[0].boxes)


# ----------------------------- filtering ------------------------------------ #
def find_label(src: Path, stem: str, subdir: str):
    p = src / subdir / f"{stem}.txt"
    return p if p.exists() else None


def filter_source(src: Path, method: str, person_class: int, conf: float, model):
    images = sorted(p for p in (src / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    kept, skipped_no_gt = [], 0
    for img in images:
        if method == "gt":
            n = count_persons_gt(src / "labels" / f"{img.stem}.txt", person_class)
            if n == -1:
                skipped_no_gt += 1
                continue
        else:
            n = count_persons_yolo(model, img, conf)
        if n == 1:
            kept.append(img)
    print(f"  {len(kept)}/{len(images)} kept (exactly 1 person)"
          + (f"; {skipped_no_gt} skipped (missing GT label)" if skipped_no_gt else ""))
    return kept


# ----------------------------- copy + split --------------------------------- #
def copy_one(img: Path, src: Path, dst_split: Path, prefix=None):
    img_name = img.name if prefix is None else f"{prefix}__{img.name}"
    (dst_split / "images").mkdir(parents=True, exist_ok=True)
    shutil.copy2(img, dst_split / "images" / img_name)
    for sub in LABEL_SUBDIRS:
        lab = find_label(src, img.stem, sub)
        if lab is not None:
            lab_name = lab.name if prefix is None else f"{prefix}__{lab.name}"
            (dst_split / sub).mkdir(parents=True, exist_ok=True)
            shutil.copy2(lab, dst_split / sub / lab_name)


def write_manifest(path: Path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ln in lines:
            f.write(f"{ln}\n")


def build(src, name, out_root, kept, train_frac, seed, split, unified_dir):
    rng = random.Random(seed)
    kept = list(kept)
    rng.shuffle(kept)
    out = out_root / name

    if split:
        n_train = int(round(len(kept) * train_frac))
        groups = {"train": kept[:n_train], "test": kept[n_train:]}
    else:
        groups = {"all": kept}

    unified_added = []
    for split_name, imgs in groups.items():
        dst = out / split_name
        for img in imgs:
            copy_one(img, src, dst)
        write_manifest(out / f"{split_name}.txt", (i.name for i in imgs))
        print(f"    -> {name}/{split_name}: {len(imgs)} images")
        if split_name == "train" and unified_dir is not None:
            for img in imgs:
                copy_one(img, src, unified_dir, prefix=name)
                unified_added.append(f"{name}__{img.name}")
    return unified_added


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--subset", default="val",
                    help="Subset to use for train/val-structured datasets (default: val).")
    ap.add_argument("--method", choices=["gt", "yolo"], default="gt")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--person-class", type=int, default=0)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--no-unified", action="store_true")
    ap.add_argument("--delete-originals", action="store_true")
    args = ap.parse_args()

    model = None
    if args.method == "yolo":
        from ultralytics import YOLO
        model = YOLO(args.weights)
        print(f"Loaded {args.weights}; counting person detections at conf={args.conf}")
    else:
        print("Counting persons from ground-truth labels (model-agnostic).")

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    unified_dir = None if (args.no_unified or args.no_split) else out_root / "unified_train"

    all_unified = []
    for d in args.datasets:
        dataset_dir = Path(d)
        name = clean_name(d)
        src = resolve_source(dataset_dir, args.subset)
        print(f"\n[{name}]  source: {src}")
        kept = filter_source(src, args.method, args.person_class, args.conf, model)
        added = build(src, name, out_root, kept, args.train_frac, args.seed,
                      split=not args.no_split, unified_dir=unified_dir)
        all_unified.extend(added)

        if args.delete_originals:
            kept_names = {img.name for img in kept}
            for img in (src / "images").iterdir():
                if img.suffix.lower() in IMG_EXTS and img.name not in kept_names:
                    img.unlink()
            print("    deleted multi-person originals (--delete-originals)")

    if unified_dir is not None:
        write_manifest(unified_dir / "sources.txt", all_unified)
        print(f"\nUnified training set: {len(all_unified)} images -> {unified_dir}")
    print(f"\nDone. Per-dataset filtered sets and unified_train/ in: {out_root}")


if __name__ == "__main__":
    main()