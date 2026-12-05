#!/usr/bin/env python3
"""Train every released patch, several jobs at a time, unattended.

Eleven jobs -- six detectors, five grounding VLMs -- one DIRECT-suppression patch each. The
cross-entropy / localisation variants are not run: they are not part of the released roster.

Why parallel at all. `run_all_patches.py` serialises every job on the assumption that a training
run saturates the GPU. That holds for Grounding DINO and the 3B VLMs; it does not hold for the
YOLO family, which is small enough to leave most of a modern accelerator idle. Jobs are therefore
grouped and each group gets its own concurrency, rather than one global setting that is either
wasteful for the small models or an OOM risk for the large ones.

Unattended by construction:
  * a job that crashes is recorded and the others continue -- one failure never stops the run
  * every job's stdout/stderr is teed to its own log, so a post-mortem needs no rerun
  * --resume skips jobs that already finished, so an interrupted run continues where it stopped
  * the dataset is selected once, by environment, and stamped into every log header

Usage:
  python experiments/adversarial_optimization/train_all_patches.py --dataset data/v2                 # the full run
  python experiments/adversarial_optimization/train_all_patches.py --dataset data/v2 --smoke         # 1 epoch each, ~30 min
  python experiments/adversarial_optimization/train_all_patches.py --dataset data/v2 --resume        # continue after a stop
  python experiments/adversarial_optimization/train_all_patches.py --dataset data/v2 --only vlms
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = _R
DET, VLM = ROOT / "models/detectors", ROOT / "models/vlms"

# (key, script, group, extra args). Group drives concurrency; see GROUP_CONC.
JOBS = [
    ("yolo11",    DET / "yolo11.py",     "detectors", []),
    ("yolo26",    DET / "yolo26.py",       "detectors", []),
    ("rtdetr",    DET / "rtdetr.py",       "detectors", []),
    ("yoloworld", DET / "yoloworld.py",  "detectors", []),
    ("gdino_t",   DET / "gdino_t.py",       "detectors", []),
    ("gdino_b",   DET / "gdino_b.py",   "detectors", []),
    ("pali",      VLM / "pali.py", "vlms",      []),
    ("internvl",  VLM / "internvl.py",   "vlms",      []),
    ("qwen3",     VLM / "qwen3.py",      "vlms",      []),
    # mcpm46 takes its schedule on the command line; every other trainer reads EPOCHS from the
    # environment. Passed explicitly so all eleven run the same 500/100 schedule.
    ("mcpm46",    VLM / "mcpm46.py",     "vlms",      ["--epochs", "500", "--objective", "sup"]),
    ("lfm25",     VLM / "lfm25.py",      "vlms",      []),
]

# Two ceilings, because concurrency alone is a guess. GROUP_CONC bounds how many jobs may run at
# once; GROUP_MEM_MB is the expected peak of one job of that kind, and a job only launches once
# current usage plus that estimate still fits under --cap-mb. Grounding DINO genuinely needs 36 GB
# and a VLM training step is far heavier than the 8 GB its inference uses, so a fixed job count
# cannot bound the total on its own -- the memory gate is what actually holds the ceiling.
GROUP_CONC   = {"detectors": 3, "vlms": 2}
GROUP_MEM_MB = {"detectors": 37000, "vlms": 34000}


# Physical index of the card this process is managing. The memory gate must read THIS card: with
# --gpu 1 the children get CUDA_VISIBLE_DEVICES=1 and see it as their device 0, but nvidia-smi still
# numbers it 1, so a gate that always queried index 0 would throttle against an unrelated GPU.
GPU_INDEX = 0


def gpu_used_mb():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                            "-i", str(GPU_INDEX)],
                           capture_output=True, text=True, timeout=20)
        return int(q.stdout.strip().split("\n")[0])
    except Exception:
        return 0


def wait_for_room(group, cap_mb, log, poll=45):
    """Block until this job's expected peak fits under the cap."""
    need = GROUP_MEM_MB[group]
    while gpu_used_mb() + need > cap_mb:
        log(f"  hold {group}: {gpu_used_mb()} + {need} MB would exceed cap {cap_mb} MB")
        time.sleep(poll)


DONE_MARKERS = ("Done.", "CONVERGED", "Best direct-suppression ASR", "best ASR")


def finished(logdir: Path, key: str) -> bool:
    """True if this job already completed, for --resume.

    A `<key>.done` marker written on a zero exit is the authority: the detector trainers print no
    completion line at all -- they simply stop after the last epoch -- so scanning the log text
    would silently re-run finished work. The text markers remain as a fallback for logs written
    before markers existed.
    """
    if (logdir / f"{key}.done").is_file():
        return True
    log = logdir / f"{key}.log"
    if not log.is_file():
        return False
    return any(m in log.read_text(errors="replace")[-4000:] for m in DONE_MARKERS)


def run_job(key, script, extra, env, logdir, smoke, results, lock, group, cap_mb):
    log = logdir / f"{key}.log"
    cmd = [sys.executable, str(script), *extra]
    if smoke and key == "mcpm46":                 # its schedule is argv, not env
        cmd = [sys.executable, str(script), "--epochs", "1", "--objective", "sup"]
    def _log(m):
        with lock:
            print(f"[{datetime.now():%H:%M:%S}]{m}", flush=True)
    wait_for_room(group, cap_mb, _log)
    t0 = time.time()
    _log(f" START  {key}")
    with open(log, "w") as fh:
        fh.write(f"# {key}\n# cmd: {' '.join(cmd)}\n"
                 f"# FINAL_DATASETS={env['FINAL_DATASETS']}\n"
                 f"# EPOCHS={env['EPOCHS']} PATIENCE={env['PATIENCE']} LR={env['LR']}\n"
                 f"# started {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                            cwd=str(ROOT), env=env).returncode
    dt = time.time() - t0
    if rc == 0:
        (logdir / f"{key}.done").write_text(f"{dt/60:.1f} min\n")
    with lock:
        results[key] = (rc, dt)
        state = "OK  " if rc == 0 else f"FAIL({rc})"
        print(f"[{datetime.now():%H:%M:%S}] {state} {key}  {dt/60:.1f} min  -> {log}", flush=True)


def run_group(jobs, conc, env, logdir, smoke, results, lock, group, cap_mb):
    q = queue.Queue()
    for j in jobs:
        q.put(j)

    def worker():
        while True:
            try:
                key, script, _, extra = q.get_nowait()
            except queue.Empty:
                return
            try:
                run_job(key, script, extra, env, logdir, smoke, results, lock, group, cap_mb)
            except Exception as e:                 # a launcher-side failure must not kill the run
                with lock:
                    results[key] = (-1, 0.0)
                    print(f"  launcher error on {key}: {e}", flush=True)
            finally:
                q.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(conc, len(jobs)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None,
                    help="dataset root holding unified_train/ and validation/ (e.g. data/v2)")
    ap.add_argument("--only", choices=["detectors", "vlms"], default=None)
    ap.add_argument("--models", nargs="+", metavar="KEY", default=None,
                    help="train only these jobs (see --list). Splitting the roster across machines "
                         "needs nothing else: each job owns a separate output directory, so two "
                         "hosts training disjoint --models sets never write to the same file.")
    ap.add_argument("--exclude", nargs="+", metavar="KEY", default=[],
                    help="train everything except these jobs -- the other half of a split")
    ap.add_argument("--gpu", type=int, default=None, metavar="N",
                    help="physical GPU index to train on; sets CUDA_VISIBLE_DEVICES for every child "
                         "and points the memory gate at that card")
    ap.add_argument("--list", action="store_true", help="print the job keys and exit")
    ap.add_argument("--smoke", action="store_true", help="1 epoch per job, to prove the run starts")
    ap.add_argument("--resume", action="store_true", help="skip jobs whose log shows completion")
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--logdir", default=None)
    ap.add_argument("--cap-mb", type=int, default=68000,
                    help="a job waits until its expected peak fits under this total")
    a = ap.parse_args()

    if a.list:
        for group in ("detectors", "vlms"):
            print(f"{group}: " + " ".join(k for k, _, g, _ in JOBS if g == group))
        return

    unknown = set(a.models or []) | set(a.exclude)
    unknown -= {j[0] for j in JOBS}
    if unknown:
        sys.exit(f"unknown job key(s): {', '.join(sorted(unknown))}\n"
                 f"run with --list to see the valid keys")

    global GPU_INDEX
    if a.gpu is not None:
        GPU_INDEX = a.gpu

    if not a.dataset:
        sys.exit("--dataset is required (e.g. --dataset data/v2); use --list to see job keys")
    root = (ROOT / a.dataset).resolve() if not Path(a.dataset).is_absolute() else Path(a.dataset)
    for sub in ("unified_train/images", "unified_train/labels", "validation"):
        if not (root / sub).exists():
            sys.exit(f"dataset root missing {sub}: {root}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logdir = Path(a.logdir) if a.logdir else ROOT / f"logs/patches_{'smoke' if a.smoke else 'full'}_{stamp}"
    logdir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update(FINAL_DATASETS=str(root),
               EPOCHS=str(1 if a.smoke else a.epochs),
               PATIENCE=str(1 if a.smoke else a.patience),
               LR=str(a.lr),
               # Pinned here so a bare launch on any machine keeps the shared selection grid.
               # The trainers' own fallbacks are not all grid-safe: mcpm46 falls back to 20, and
               # 50 is not a multiple of 20, so its run would land only 5 of the 10 grid points.
               # Any cadence set explicitly in the environment still wins.
               EVAL_EVERY=os.environ.get("EVAL_EVERY", "25"),
               PYTHONUNBUFFERED="1")
    if a.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)

    jobs = [j for j in JOBS if a.only is None or j[2] == a.only]
    if a.models:
        jobs = [j for j in jobs if j[0] in set(a.models)]
    if a.exclude:
        jobs = [j for j in jobs if j[0] not in set(a.exclude)]
    if not jobs:
        sys.exit("no jobs selected -- check --only/--models/--exclude against --list")
    if a.resume:
        prev = sorted(d for d in ROOT.glob("logs/patches_full_*") if d.is_dir())
        before = len(jobs)
        done = {j[0] for j in jobs for d in prev if finished(d, j[0])}
        jobs = [j for j in jobs if j[0] not in done]
        print(f"[resume] {before - len(jobs)} of {before} already finished"
              + (f": {', '.join(sorted(done))}" if done else ""))

    n_train = len(list((root / "unified_train/images").iterdir()))
    print(f"dataset : {root}  ({n_train} training images)")
    print(f"gpu     : physical index {GPU_INDEX}"
          + (f" (CUDA_VISIBLE_DEVICES={a.gpu})" if a.gpu is not None else " (default)")
          + f", cap {a.cap_mb} MB")
    print(f"schedule: EPOCHS={env['EPOCHS']} PATIENCE={env['PATIENCE']} LR={env['LR']}")
    print(f"logs    : {logdir}")
    print(f"jobs    : {len(jobs)} -> " + ", ".join(j[0] for j in jobs) + "\n")

    results, lock, t0 = {}, threading.Lock(), time.time()
    for group in ("detectors", "vlms"):
        g = [j for j in jobs if j[2] == group]
        if not g:
            continue
        print(f"--- {group}: {len(g)} jobs, {GROUP_CONC[group]} at a time ---", flush=True)
        run_group(g, GROUP_CONC[group], env, logdir, a.smoke, results, lock, group, a.cap_mb)

    print(f"\n{'job':12s} {'status':10s} {'minutes':>9s}")
    fails = []
    for key, _, _, _ in jobs:
        rc, dt = results.get(key, (None, 0.0))
        status = "not run" if rc is None else ("OK" if rc == 0 else f"FAIL rc={rc}")
        if rc != 0:
            fails.append(key)
        print(f"{key:12s} {status:10s} {dt/60:9.1f}")
    print(f"\ntotal wall clock: {(time.time()-t0)/60:.1f} min")
    (logdir / "SUMMARY.txt").write_text(
        "\n".join(f"{k}\trc={results.get(k,(None,0))[0]}\t{results.get(k,(None,0))[1]/60:.1f}min"
                  for k, _, _, _ in jobs) + "\n")
    if fails:
        print(f"FAILED: {', '.join(fails)}  (see {logdir})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
