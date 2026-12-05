#!/usr/bin/env python3
"""The dataset rule, defined once.

`build_dataset.py` applies these constants and `verify_dataset.py` tests against them. Keeping the
rule in one module is not tidiness -- it is what makes the verification meaningful. If the builder
carried its own copy of "conf 0.25, IoU 0.5" and the verifier carried another, the two could drift
apart and the verifier would happily certify a dataset built under a different rule than the one the
paper describes. Importing the same constants means a change to the rule is a change to both.

The rule: an image is kept when it contains exactly one person, established twice over.

  1. Its ground-truth annotation has exactly one person instance.
  2. Running YOLOv8s at confidence >= 0.25, every detected person box matches that annotation
     (IoU >= 0.5). A second detection of the SAME person is therefore fine; a second person is not.

Step 2 is the one that matters, and it is not redundant with step 1. Labels miss people: VOC marks
small, truncated and occluded people `difficult`, and roughly 30% of the label-filtered pool holds a
person no label mentions. Those images would inflate *displacement* specifically -- the model moves
its box onto a real person the annotation never listed -- which is the quantity the failure-grammar
result rests on. Verifying with an independent detector is what removes them.

Near-duplicates are then dropped by 64-bit dHash within Hamming distance 6, because the same
photograph appears in more than one source collection under different filenames, and a duplicate
straddling the train/test split would let a patch be evaluated on an image it trained on.
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
from pathlib import Path

# --- the rule ---
PERSON_CLASS = 0
CONF = 0.25          # YOLOv8s confidence floor for the verification pass
IOU_MATCH = 0.5      # a detection "matches" the annotated person at this IoU or better
HAMMING = 6          # 64-bit dHash distance under which two images are the same photograph
TRAIN_FRAC = 0.7
SEED = 0
WEIGHTS = "yolov8s.pt"

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def orig_name(n: str) -> str:
    """unified_train/ prefixes each file with '<dataset>__'; strip it to compare with sources."""
    return n.split("__", 1)[1] if "__" in n else n


def images(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS) if d.is_dir() else []


def gt_person_boxes(label_path: Path, person_class: int = PERSON_CLASS):
    """YOLO-format label file -> [(cx, cy, w, h)] for the person class, all normalised."""
    if not Path(label_path).is_file():
        return []
    out = []
    for line in Path(label_path).read_text().strip().split("\n"):
        if not line.strip():
            continue
        f = line.split()
        if int(float(f[0])) == person_class:
            out.append(tuple(float(x) for x in f[1:5]))
    return out


def to_xyxy(cx, cy, w, h, W, H):
    return ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)


def iou_xyxy(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def dhash(path, size: int = 8) -> int:
    """64-bit difference hash. Stable under rescaling and mild recompression."""
    from PIL import Image
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.LANCZOS)
        px = list(g.getdata())
    bits = 0
    for r in range(size):
        row = px[r * (size + 1):(r + 1) * (size + 1)]
        for c in range(size):
            bits = (bits << 1) | int(row[c] < row[c + 1])
    return bits


def accepts(image_path, label_path, model, device="cpu") -> bool:
    """True if this image passes the detector-verification step of the rule."""
    from PIL import Image
    gt = gt_person_boxes(label_path)
    if len(gt) != 1:
        return False
    with Image.open(image_path) as im:
        W, H = im.size
    g = to_xyxy(*gt[0], W, H)
    r = model.predict(str(image_path), conf=CONF, classes=[PERSON_CLASS],
                      verbose=False, device=device)[0]
    return all(iou_xyxy(tuple(float(v) for v in b), g) >= IOU_MATCH
               for b in r.boxes.xyxy.cpu().numpy())
