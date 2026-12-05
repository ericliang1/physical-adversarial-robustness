#!/usr/bin/env python3
"""The paper's patch figure (Fig. 3): the eleven trained patches in models/<family>/patches, six detector patches on top,
five VLM patches centred below, the model's name above each.
    python tools/plot/fig_patches_grid.py  ->  results/figures/patches_grid.{pdf,png}
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = _R; FIG = ROOT / "results/figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_io import load_p01

V1 = ROOT / "patches"; DET = ROOT / "models/detectors/patches"; VLM = ROOT / "models/vlms/patches"
ROWS = [[("YOLO11s", DET / "yolo11.pt"), ("YOLO26s", DET / "yolo26.pt"), ("RT-DETRv2", DET / "rtdetr.pt"),
         ("YOLO-World", DET / "yoloworld.pt"), ("GDINO-Tiny", DET / "gdino_t.pt"), ("GDINO-Base", DET / "gdino_b.pt")],
        [("MiniCPM-V 4.6", VLM / "mcpm46.pt"), ("InternVL3-2B", VLM / "internvl.pt"), ("Qwen3-VL-2B", VLM / "qwen3.pt"),
         ("PaliGemma 2-3B", VLM / "pali.pt"), ("LFM2.5-VL-3B", VLM / "lfm25.pt")]]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42})

S, GAP, TOP, ROWGAP = 1.0, 0.09, 0.14, 0.12                      # tile side, gap between tiles, room for a name, extra gap between rows (tile units)
n = max(len(r) for r in ROWS); W = n * S + (n - 1) * GAP; H = len(ROWS) * (S + TOP) + (len(ROWS) - 1) * ROWGAP
fig = plt.figure(figsize=(7.0, 7.0 * H / W), facecolor="white")
for r, row in enumerate(ROWS):
    x0 = (W - (len(row) * S + (len(row) - 1) * GAP)) / 2           # each row centred
    y0 = H - (r + 1) * (S + TOP) - r * ROWGAP
    for i, (name, path) in enumerate(row):
        x = x0 + i * (S + GAP)
        ax = fig.add_axes([x / W, y0 / H, S / W, S / H])
        ax.imshow(load_p01(path, "cpu").float().clamp(0, 1).permute(1, 2, 0).numpy()); ax.axis("off")
        fig.text((x + S / 2) / W, (y0 + S + 0.025) / H, name, ha="center", va="bottom", fontsize=8, color="black")
for ext in ("pdf", "png"): fig.savefig(FIG / f"patches_grid.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
print("wrote", FIG / "patches_grid.{pdf,png}")
