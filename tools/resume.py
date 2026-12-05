#!/usr/bin/env python3
"""Resume a patch-training run from its most recent checkpoint.

Three separate interruptions -- two unexplained process deaths and two kernel-upgrade reboots --
have each discarded every epoch in flight, because the trainers always started from a fresh random
latent. The last reboot alone cost 680 epochs across three jobs. The checkpoints to avoid that were
already being written (`latent_epoch_NNN.pt` at every evaluation); nothing read them back.

What is restored: the patch tensor and the epoch counter. What is not: the Adam moments, and the
best-so-far / patience counters. Losing the optimiser state costs a little convergence speed for a
few epochs; losing the patience counter means a resumed run can train slightly longer than an
uninterrupted one before early stopping fires. Both are small against discarding the work entirely,
and neither changes what the released patch is -- selection happens post hoc on the shared epoch
grid, over checkpoints that survive the interruption.

The copy is in-place so the optimiser's reference to the parameter stays valid; rebinding the name
would leave Adam updating a tensor the training loop no longer uses.
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
from pathlib import Path

import torch


def resume_start(out_dir, latent, log=print):
    """Restore `latent` from the newest checkpoint in out_dir; return the epoch to start at."""
    d = Path(out_dir)
    ckpts = []
    for p in d.glob("latent_epoch_*.pt"):
        try:
            ckpts.append((int(p.stem.split("_")[-1]), p))
        except ValueError:
            continue
    if not ckpts:
        return 1
    epoch, path = max(ckpts)
    try:
        t = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(t, torch.nn.Parameter):
            t = t.data
        with torch.no_grad():
            latent.copy_(t.to(latent.device, latent.dtype).reshape(latent.shape))
    except Exception as e:                     # a truncated checkpoint must not abort the run
        log(f"[resume] {path.name} unreadable ({type(e).__name__}); starting fresh")
        return 1
    log(f"[resume] restored {path.name}; continuing from epoch {epoch + 1}")
    return epoch + 1
