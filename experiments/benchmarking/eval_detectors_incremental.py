#!/usr/bin/env python3
"""Evaluate detector patches one model at a time, then merge into the canonical record.

`eval_detectors.py` rewrites `records_detectors.pkl` with only the models it was handed -- its
own docstring warns this "silently destroys the benchmark it is being compared against". That is
why the batch has to wait for all six detectors, which wastes every hour between the first patch
finishing and the last.

The way out is the `--records-name` flag the warning points at: give each model its own record
file, then merge. A merge is safe where an overwrite is not, because nothing is discarded -- the
per-model shards remain on disk and the canonical file is only written once every model is present.

Usage:
  python experiments/benchmarking/eval_detectors_incremental.py --dataset data/v2 --models yolo11 yolo26 rtdetr
  python experiments/benchmarking/eval_detectors_incremental.py --dataset data/v2 --merge      # once all six exist
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import os
import pickle
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = _R
sys.path.insert(0, str(ROOT / "tools"))
from paths import RECORDS                                                     # noqa: E402

ALL = ["yolo11", "yolo26", "rtdetr", "yoloworld", "gdino_t", "gdino_b"]
EVAL = str(ROOT / "experiments/benchmarking/eval_detectors.py")
# (suffix, datasets, canonical record the shards merge into)
SPLITS = [("", ["coco", "voc"], "records_detectors.pkl"),
          ("_waymo", ["waymo_train"], "records_detectors_waymo.pkl")]


def shard(key, suffix):
    return f"records_det_{key}{suffix}.pkl"


def free_mb():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        return int(q.stdout.strip().split("\n")[0])
    except Exception:
        return 0


def merge(suffix, canonical, log):
    """Combine per-model shards, but only when every model is present.

    Writing a partial canonical file would recreate exactly the failure this script exists to
    avoid, so a missing shard aborts the merge rather than producing a smaller benchmark.
    """
    shards = {k: RECORDS / shard(k, suffix) for k in ALL}
    missing = [k for k, p in shards.items() if not p.is_file()]
    if missing:
        log(f"  merge{suffix or ' (in-dist)'}: waiting on {', '.join(missing)}")
        return False
    results, size_records, categories = {}, {}, {}
    meta = None
    for k, p in shards.items():
        b = pickle.load(open(p, "rb"))
        results.update(b["results"])
        size_records.update(b.get("size_records", {}))
        categories.update(b["categories"])
        meta = meta or {q: b[q] for q in ("REP_THRESH", "THRESH", "TAU_MAIN")}
    out = RECORDS / canonical
    with open(out, "wb") as fh:
        pickle.dump(dict(results=results, size_records=size_records,
                         categories=categories, **meta), fh)
    log(f"  merged {len(ALL)} shards -> {out.name}  ({len(results)} model-dataset pairs)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--reserve-mb", type=int, default=12000)
    a = ap.parse_args()

    root = (ROOT / a.dataset).resolve()
    logf = open(ROOT / "logs/eval_detectors_incremental.log", "a")

    def log(m):
        line = f"[{datetime.now():%m-%d %H:%M:%S}] {m}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    env = dict(os.environ, FINAL_DATASETS=str(root), PYTHONUNBUFFERED="1")

    for key in a.models:
        for suffix, dss, _ in SPLITS:
            out = RECORDS / shard(key, suffix)
            if out.is_file():
                log(f"  skip {key}{suffix} (shard exists)")
                continue
            while free_mb() < a.reserve_mb:          # never crowd training off the card
                log(f"  hold {key}{suffix}: {free_mb()} MB free < {a.reserve_mb} MB")
                time.sleep(60)
            cmd = [sys.executable, EVAL, "--models", key, "--datasets", *dss,
                   "--dump-records", "--records-name", shard(key, suffix),
                   "--out", str(ROOT / f"models/detectors/evaluation_results_{key}{suffix}")]
            log(f"  START {key}{suffix or ' (in-dist)'}")
            t0 = time.time()
            with open(ROOT / f"logs/evaldet_{key}{suffix}.log", "w") as fh:
                rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                    cwd=str(ROOT), env=env).returncode
            log(f"  {'OK  ' if rc == 0 else f'FAIL({rc})'} {key}{suffix}  "
                f"{(time.time()-t0)/60:.1f} min")

    for suffix, _, canonical in SPLITS:
        merge(suffix, canonical, log)


if __name__ == "__main__":
    main()
