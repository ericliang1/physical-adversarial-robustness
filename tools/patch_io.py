"""Load a patch as a [3,H,W] image in [0,1]. Adversarial patches are stored as latents (sigmoid -> [0,1])."""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import torch
from torch import nn


def load_p01(path, dev="cpu"):
    x = torch.load(path, map_location=dev)
    if isinstance(x, dict) and "p01" in x: return x["p01"].float()
    if isinstance(x, nn.Parameter): x = x.data
    x = torch.sigmoid(x.float()); return x[0] if x.dim() == 4 else x
