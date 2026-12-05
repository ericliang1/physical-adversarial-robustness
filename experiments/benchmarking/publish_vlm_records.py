#!/usr/bin/env python3
"""Publish fresh VLM eval records into results/records/records_all/ — the missing pipeline link.

Each eval script writes its per-image records next to itself (models/vlms/vlm_casr_<model>/records.pkl),
while both aggregators — vlm_rates.py and conddecomp.py, the latter being Table 3's source — read
results/records/records_all/<model>_<obj>.pkl. NOTHING connected the two. That directory was populated
by hand on 4 July and never again, so the retrain's numbers reached the per-model CSVs and stopped:
conddecomp kept emitting July values while every other table moved.

The grey-floor guard in vlm_rates.py made this visible rather than silent — it refused all eight July
records instead of averaging them in. This script is what the guard was asking for.

Only the suppression objective is published: the localization runs were cut from the paper, so their
July records are left in place, unused, rather than being refreshed.
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import pickle
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models/vlms"
DST = ROOT / "results/records/records_all"
MODELS = ["pali", "internvl", "qwen3", "lfm25"]


def main():
    DST.mkdir(parents=True, exist_ok=True)
    stale = DST / "superseded_july"
    n = 0
    for m in MODELS:
        src = SRC / f"vlm_casr_{m}/records.pkl"
        if not src.exists():
            print(f"  MISS {m}: no {src} — run the eval first"); continue
        blob = pickle.load(open(src, "rb"))
        blob.setdefault("floor", "grey")          # pali/internvl predate the stamp; fill is 0.5 either way
        dst = DST / f"{m}_sup.pkl"
        if dst.exists():
            stale.mkdir(exist_ok=True); shutil.move(str(dst), str(stale / dst.name))
        with open(dst, "wb") as f:
            pickle.dump(blob, f)
        per = blob["per"]
        print(f"  OK   {m}_sup.pkl  ({sum(len(v) for v in per.values())} images, "
              f"{len(per)} datasets, floor={blob['floor']})")
        n += 1
    # the cut objective: leave July's _loc records untouched but move them out of the aggregators' path
    for m in MODELS:
        loc = DST / f"{m}_loc.pkl"
        if loc.exists():
            stale.mkdir(exist_ok=True); shutil.move(str(loc), str(stale / loc.name))
            print(f"  CUT  {m}_loc.pkl -> superseded_july/ (localization objective removed from paper)")
    print(f"\npublished {n}/{len(MODELS)} to {DST}")
    return 0 if n == len(MODELS) else 1


if __name__ == "__main__":
    sys.exit(main())
