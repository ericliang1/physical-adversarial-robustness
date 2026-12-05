"""Deterministic displaced-target box construction for the cross-objective localization validation.

Given a ground-truth person box, produce an attacker-chosen target box b~ that is (a) a *different* location
than GT (IoU(b~, gt) <= 0.2) and (b) NOT a fixed image corner (the shift is GT-relative, so b~ varies per
image — this avoids teaching a universal coordinate prior / a repeated output string).

Procedure (deterministic, no RNG):
  - keep the GT box size; generate four translated candidates (left/right/up/down) shifted by 0.75*w or
    0.75*h from the GT center;
  - translate each candidate minimally to stay fully inside the image (preserve size);
  - pick the candidate with the smallest IoU to GT, tie-broken by the largest center distance;
  - require IoU(b~, gt) <= 0.2; if unreachable (person fills the frame) shrink the target box to 75% and
    retry, recording that the fallback was used.

Shift magnitudes always use the ORIGINAL GT size; only the target box *size* shrinks in the fallback, so a
smaller box pushed 0.75*w away from a frame-filling person can still reach IoU <= 0.2.

Used by BOTH the localization trainers and eval_localization.py so the same per-image b~ is regenerated
everywhere. Coordinates are pixel xyxy in a square S x S image.
"""
from __future__ import annotations
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))

MAX_IOU = 0.2
SHIFT = 0.75
SHRINK = 0.75
MAX_SHRINK_STEPS = 6


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def _place(ncx, ncy, w, h, S):
    """Box of size (w,h) centered at (ncx,ncy), translated minimally to fit fully inside [0,S]^2."""
    w, h = min(w, float(S)), min(h, float(S))
    x1 = min(max(ncx - w / 2.0, 0.0), S - w)
    y1 = min(max(ncy - h / 2.0, 0.0), S - h)
    return [x1, y1, x1 + w, y1 + h]


def make_shifted_target(gt_xyxy_px, S):
    """Return (target_xyxy_px, fallback_used). gt_xyxy_px is [x1,y1,x2,y2] in pixels; S is image side."""
    x1, y1, x2, y2 = [float(v) for v in gt_xyxy_px]
    ow, oh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    tw, th = ow, oh
    fallback = False
    for step in range(MAX_SHRINK_STEPS):
        centers = [(cx - SHIFT * ow, cy), (cx + SHIFT * ow, cy),
                   (cx, cy - SHIFT * oh), (cx, cy + SHIFT * oh)]
        cand = [_place(ncx, ncy, tw, th, S) for (ncx, ncy) in centers]
        # rank by (IoU asc, center-distance desc); deterministic
        def key(b):
            bcx, bcy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            dist = ((bcx - cx) ** 2 + (bcy - cy) ** 2) ** 0.5
            return (round(_iou(b, gt_xyxy_px), 6), -round(dist, 4))
        best = min(cand, key=key)
        if _iou(best, gt_xyxy_px) <= MAX_IOU:
            return best, fallback
        tw, th = tw * SHRINK, th * SHRINK
        fallback = True
    return best, True  # give up after shrinking; return the lowest-IoU box found


if __name__ == "__main__":
    # self-test: every produced target must satisfy IoU<=0.2 (or be a logged fallback), and vary with GT
    import itertools
    S = 640
    cases = []
    for w, h in [(80, 200), (300, 400), (600, 620), (120, 120), (500, 200)]:
        for cx, cy in itertools.product([120, 320, 520], [120, 320, 520]):
            gt = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            gt = [min(max(v, 0), S) for v in gt]
            tb, fb = make_shifted_target(gt, S)
            iou = _iou(tb, gt)
            inside = tb[0] >= -1e-6 and tb[1] >= -1e-6 and tb[2] <= S + 1e-6 and tb[3] <= S + 1e-6
            cases.append((iou, fb, inside))
            assert inside, f"target out of frame: {tb} for gt {gt}"
            assert iou <= MAX_IOU + 1e-9 or fb, f"IoU {iou:.3f} > {MAX_IOU} without fallback (gt {gt})"
    n = len(cases); nfb = sum(c[1] for c in cases); maxiou = max(c[0] for c in cases)
    print(f"self-test PASS: {n} cases, max IoU {maxiou:.3f}, fallback used {nfb}/{n} "
          f"({100*nfb/n:.0f}%), all in-frame")
