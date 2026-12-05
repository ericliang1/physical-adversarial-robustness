#!/usr/bin/env python3
"""The paper's dataset-examples figure (Fig. 6): four rows (COCO, PASCAL VOC, AdvT-Shirt, Waymo), five images each at their
original aspect ratio, the annotated person box in green. Needs the datasets under data/ (see the README).
    python tools/plot/fig_dataset_examples.py  ->  results/figures/dataset_examples.{pdf,png}
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = _R; OUT = ROOT / "results/figures"
ROWS = [("COCO", ["data/coco/test/images/000000004395.jpg", "data/coco/test/images/000000151051.jpg",
                  "data/coco/test/images/000000289229.jpg", "data/coco/test/images/000000473406.jpg",
                  "data/coco/test/images/000000581062.jpg"]),
        ("PASCAL VOC", ["data/voc/test/images/2007_000302.jpg", "data/voc/test/images/2007_006276.jpg",
                        "data/voc/test/images/2012_2008_003483.jpg", "data/voc/test/images/2012_2010_000929.jpg",
                        "data/voc/test/images/2012_2011_003019.jpg"]),
        ("AdvT-Shirt", ["data/advtshirt/test/images/0012.jpg", "data/advtshirt/test/images/0256.jpg",
                        "data/advtshirt/test/images/0563.jpg", "data/advtshirt/test/images/0909.jpg",
                        "data/advtshirt/test/images/1125.jpg"]),
        ("Waymo", ["data/waymo_train/images/waymo_00560.jpg", "data/waymo_train/images/waymo_00810.jpg",
                   "data/waymo_train/images/waymo_01059.jpg", "data/waymo_train/images/waymo_01309.jpg",
                   "data/waymo_train/images/waymo_01559.jpg"])]
BOX_C = "#22c55e"; NCOL = 5
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42})

fig, axes = plt.subplots(len(ROWS), NCOL, figsize=(NCOL * 2.15, len(ROWS) * 2.3))
fig.subplots_adjust(left=0.055, right=0.995, top=0.995, bottom=0.005, wspace=0.03, hspace=0.10)
for r, (name, files) in enumerate(ROWS):
    for c, rel in enumerate(files):
        f = ROOT / rel; ax = axes[r, c]
        im = Image.open(f).convert("RGB"); W, H = im.size
        xc, yc, w, h = [float(v) for v in Path(str(f).replace("/images/", "/labels/")).with_suffix(".txt").read_text().split()[1:5]]
        ax.imshow(im); ax.add_patch(Rectangle(((xc - w / 2) * W, (yc - h / 2) * H), w * W, h * H, fill=False, ec=BOX_C, lw=2.0))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
fig.canvas.draw()                                                # row names at one fixed x, centred on each row
for r, (name, _) in enumerate(ROWS):
    p = axes[r, 0].get_position()
    fig.text(0.018, (p.y0 + p.y1) / 2, name, rotation=90, ha="left", va="center", fontsize=12, color="#111111")
for ext in ("pdf", "png"): fig.savefig(OUT / f"dataset_examples.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote", OUT / "dataset_examples.{pdf,png}")
