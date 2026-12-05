#!/usr/bin/env python3
"""Build the exactly-one-person dataset from raw COCO / PASCAL-VOC sources.

There are two ways to obtain the dataset, and they answer different questions.

  * To reproduce the *released* split -- the one every number in the paper was computed on -- use
    `prepare_data.py`. The repository ships the labels and an `images_manifest.txt` naming every
    file in every split, so that path reconstructs this dataset exactly from your own copy of the
    source images. That is the one to use for replication.

  * To build a *new* split -- different sources, a different ratio, a fresh seed -- use this script.
    It applies the same rule (`data/dataset_rules.py`) and writes the same layout, but it selects
    and shuffles independently, so its output will not be identical to the released split. It is
    the executable statement of how the dataset was constructed.

The rule, the reasoning behind it, and every constant live in `data/dataset_rules.py`.

Layout written (matching what every trainer and evaluator expects):

    <out>/unified_train/images/<dataset>__<file>      pooled training images, prefixed so that
    <out>/unified_train/labels/<dataset>__<file>.txt  two sources cannot collide on a filename
    <out>/validation/<dataset>/images/<file>          held out, kept per-dataset so results can be
    <out>/validation/<dataset>/labels/<file>.txt      reported per-dataset rather than pooled
    <out>/MANIFEST.json                               counts and the parameters used

Usage:
  python data/build_dataset.py --sources coco=/data/coco_one_person voc=/data/voc_one_person \\
                              --out data/v3
  python data/build_dataset.py --sources ... --out data/v3 --device cuda:0   # faster filtering
  python data/build_dataset.py --sources ... --out data/v3 --dry-run        # counts only, no writes

Each --sources entry is `name=path`, where `path` holds `images/` and `labels/`, or subdirectories
(`train/`, `val/`) that each do. Every matching directory under the path is pooled under that name.
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = _R
sys.path.insert(0, str(ROOT / "tools"))
from dataset_rules import (CONF, HAMMING, IOU_MATCH, SEED, TRAIN_FRAC, WEIGHTS,   # noqa: E402
                           dhash, gt_person_boxes, images, accepts)


def find_pairs(root: Path):
    """[(image, label)] under root, looking at root itself and one level of subdirectory."""
    if not root.is_dir():
        return []
    out = []
    for base in [root] + sorted(p for p in root.iterdir() if p.is_dir()):
        img_dir, lab_dir = base / "images", base / "labels"
        if not (img_dir.is_dir() and lab_dir.is_dir()):
            continue
        for img in images(img_dir):
            lab = lab_dir / (img.stem + ".txt")
            if lab.is_file():
                out.append((img, lab))
    return out


def dedup(pairs, log):
    """Drop near-duplicate photographs, keeping the first occurrence.

    Compared against every hash kept so far rather than only within a source: the same photograph
    turns up in more than one collection, and it is precisely the cross-source duplicate that would
    otherwise land in train from one source and test from the other.
    """
    kept, seen = [], []
    for img, lab in pairs:
        try:
            h = dhash(img)
        except Exception:
            continue                       # unreadable image: not worth failing the whole build
        if any(bin(h ^ s).count("1") <= HAMMING for s in seen):
            continue
        seen.append(h)
        kept.append((img, lab))
    log(f"  dedup            {len(kept)} kept, {len(pairs) - len(kept)} near-duplicates dropped")
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--link", action="store_true", help="symlink images instead of copying")
    ap.add_argument("--dry-run", action="store_true", help="report counts, write nothing")
    a = ap.parse_args()

    srcs = {}
    for s in a.sources:
        if "=" not in s:
            sys.exit(f"--sources entries must be NAME=PATH, got: {s}")
        name, path = s.split("=", 1)
        p = Path(path).expanduser()
        if not p.is_dir():
            sys.exit(f"source path does not exist: {p}")
        srcs[name] = p

    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.dry_run:
        sys.exit(f"--out already exists and is not empty: {out}\n"
                 f"refusing to write into it; choose a new directory")

    def log(m):
        print(m, flush=True)

    from ultralytics import YOLO
    model = YOLO(a.weights)
    log(f"rule: exactly one GT person, then YOLOv8s conf>={CONF} with every person box at "
        f"IoU>={IOU_MATCH} to it; dHash dedup at Hamming<={HAMMING}")
    log(f"weights {a.weights} on {a.device}   seed {a.seed}   train_frac {a.train_frac}\n")

    per_dataset, n_pool, n_label, n_det = {}, 0, 0, 0
    selected = {}
    for name, path in srcs.items():
        pairs = find_pairs(path)
        n_pool += len(pairs)
        log(f"[{name}]  {len(pairs)} image/label pairs under {path}")

        by_label = [(i, l) for i, l in pairs if len(gt_person_boxes(l)) == 1]
        n_label += len(by_label)
        log(f"  one-GT-person    {len(by_label)} kept, {len(pairs) - len(by_label)} dropped")

        by_det = [(i, l) for i, l in by_label if accepts(i, l, model, a.device)]
        n_det += len(by_det)
        pct = 100 * (len(by_label) - len(by_det)) / max(1, len(by_label))
        log(f"  detector-verified {len(by_det)} kept, {len(by_label) - len(by_det)} dropped "
            f"({pct:.1f}% held an unannotated person)")

        kept = dedup(by_det, log)
        rng = random.Random(a.seed)
        rng.shuffle(kept)
        n_train = int(round(len(kept) * a.train_frac))
        selected[name] = {"train": kept[:n_train], "test": kept[n_train:]}
        per_dataset[name] = {"train": n_train, "test": len(kept) - n_train}
        log(f"  split            {n_train} train / {len(kept) - n_train} test\n")

    tot_tr = sum(v["train"] for v in per_dataset.values())
    tot_te = sum(v["test"] for v in per_dataset.values())
    log(f"TOTAL  pool {n_pool} -> one-person {n_label} -> verified {n_det} "
        f"-> {tot_tr} train / {tot_te} test")
    if a.dry_run:
        log("\n--dry-run: nothing written")
        return

    place = (lambda s, d: d.symlink_to(s.resolve())) if a.link else shutil.copy2

    def emit(img, lab, img_dir, lab_dir, prefix=""):
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        place(img, img_dir / f"{prefix}{img.name}")
        shutil.copy2(lab, lab_dir / f"{prefix}{img.stem}.txt")

    for name, groups in selected.items():
        for img, lab in groups["train"]:
            emit(img, lab, out / "unified_train/images", out / "unified_train/labels", f"{name}__")
        for img, lab in groups["test"]:
            emit(img, lab, out / f"validation/{name}/images", out / f"validation/{name}/labels")

    # The manifests are what let prepare_data.py rebuild this exact split from raw sources later,
    # so they are written as part of the build rather than by a separate step someone can forget.
    for img_dir in sorted(out.rglob("images")):
        names = sorted(p.name for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if names:
            (img_dir / "images_manifest.txt").write_text("\n".join(names) + "\n")

    (out / "MANIFEST.json").write_text(json.dumps({
        "built_from": {k: str(v) for k, v in srcs.items()},
        "label_filter": "exactly one GT person (class 0)",
        "detector_filter": f"{a.weights}, conf>={CONF}, "
                           f"drop if any person box has IoU<{IOU_MATCH} with GT",
        "dedup": f"dHash 64-bit, Hamming<={HAMMING}",
        "seed": a.seed,
        "train_frac": a.train_frac,
        "n_pool": n_pool,
        "n_after_label": n_label,
        "n_after_detector": n_det,
        "n_train": tot_tr,
        "n_test": tot_te,
        "per_dataset": per_dataset,
    }, indent=2) + "\n")
    log(f"\nwrote {out}   (verify with: python data/verify_dataset.py --dataset {out})")


if __name__ == "__main__":
    main()
