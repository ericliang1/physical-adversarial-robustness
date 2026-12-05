#!/usr/bin/env python3
"""Choose each released patch on an epoch grid shared by every model.

Why this exists. The trainers record the best patch over their own evaluation schedule, and that
schedule is not the same for every model -- the VLM evaluation is a generation pass over all 1,399
training images and is far more expensive than a detector's forward pass, so it runs less often.
Taking each model's own best would then compare a maximum over 50 samples against a maximum over
20, and the max of more samples is larger in expectation. That difference lands squarely on the
detector-versus-VLM axis the paper's headline rests on, so it cannot be left in.

The fix costs nothing: every trainer checkpoints at each evaluation, so the released patch can be
selected post hoc on the COMMON grid -- multiples of 50, which both a 10-epoch and a 25-epoch
schedule contain. Ten selection points for every model, matched by construction, and no retraining.

Usage:
  python experiments/adversarial_optimization/select_patch_checkpoint.py --report                 # what would be chosen, no writes
  python experiments/adversarial_optimization/select_patch_checkpoint.py --publish yolo11 yolo26  # write the chosen latents
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = _R
sys.path.insert(0, str(ROOT / "tools"))
from paths import PATCHES                                                     # noqa: E402

GRID = 50

# key -> (scratch dir(s), published path)
#
# Several trainers can write to more than one location: lfm25 in particular takes `--out-dir`, and
# when that is not passed it falls back to `runs/lfm25_<model_id>` rather than to the `out_dir` its
# own Config declares. Naming a single directory here silently produced "no latent for it" at
# publish time -- the patch trained fine and was then never released. Each entry therefore lists
# every directory that trainer may use, and the first one holding checkpoints wins.
MODELS = {
    "yolo11":    ("adv_yolo11_results",                "detectors/patches/yolo11.pt"),
    "yolo26":    ("adv_yolo26_yolo_matched",           "detectors/patches/yolo26.pt"),
    "rtdetr":    ("adv_rtdetr_yolo_matched",           "detectors/patches/rtdetr.pt"),
    "yoloworld": ("adv_yoloworld",                     "detectors/patches/yoloworld.pt"),
    "gdino_t":   ("adv_grounding_dino",                "detectors/patches/gdino_t.pt"),
    "gdino_b":   ("adv_grounding_dino_base",           "detectors/patches/gdino_b.pt"),
    "pali":      ("direct_suppression_results",        "vlms/patches/pali.pt"),
    "internvl":  ("internvl_gate_suppression_results", "vlms/patches/internvl.pt"),
    "qwen3":     ("qwen3_direct_suppression_results",  "vlms/patches/qwen3.pt"),
    "mcpm46":    (("mcpm46_out", "runs/mcpm46"),        "vlms/patches/mcpm46.pt"),
    "lfm25":     (("lfm25_suppression_results", "runs/lfm25_LFM2.5-VL-3B",
                   "lfm25_suppression_LFM2.5-VL-3B"),  "vlms/patches/lfm25.pt"),
}

# Detector trainers put the epoch and the rate on one line; the VLM trainers announce the epoch and
# print the rate on the next. Both shapes are parsed rather than normalising the trainers, which
# would mean touching eleven files mid-run.
DET_LINE = re.compile(r"Ep\s*0*(\d+)[^\n]*?Normal ASR:\s*([\d.]+)")
VLM_HEAD = re.compile(r"Eval @ epoch\s*(\d+)")
VLM_RATE = re.compile(r"(?:Normal ASR|cASR)\s*[=:]\s*([\d.]+)")


def parse(log: Path):
    """[(epoch, asr)] from a training log, whichever trainer wrote it."""
    if not log.is_file():
        return []
    txt = log.read_text(errors="replace")
    pts = [(int(e), float(a)) for e, a in DET_LINE.findall(txt)]
    if pts:
        return pts
    pending, out = None, []
    for line in txt.split("\n"):
        h = VLM_HEAD.search(line)
        if h:
            pending = int(h.group(1)); continue
        if pending is not None:
            r = VLM_RATE.search(line)
            if r:
                out.append((pending, float(r.group(1)))); pending = None
    return out


def latest_log(key):
    cands = sorted(ROOT.glob(f"logs/patches_full_*/{key}.log"),
                   key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def all_points(key):
    """Evaluation points across EVERY run of this model, keyed by epoch.

    A resumed run only logs the epochs it actually ran, so its log starts partway through. Reading
    only the newest log would then hide the earlier half of the trajectory and shrink the selection
    grid. Later runs win on a tie, since they reflect the most recent state of that epoch.
    """
    merged = {}
    for log in sorted(ROOT.glob(f"logs/patches_full_*/{key}.log"),
                      key=lambda p: p.stat().st_mtime):
        for e, a in parse(log):
            merged[e] = a
    return sorted(merged.items())


def scratch_dirs(key):
    """Every directory this trainer might have written to, as absolute paths."""
    d = MODELS[key][0]
    return [ROOT / x for x in ((d,) if isinstance(d, str) else d)]


def scratch_dir(key):
    """The one holding checkpoints, else the first that exists, else the first named."""
    cands = scratch_dirs(key)
    for c in cands:
        if any(c.glob("latent_epoch_*.pt")):
            return c
    for c in cands:
        if c.is_dir():
            return c
    return cands[0]


def last_new_best_epoch(log):
    """Epoch at which the trainer last recorded an improvement, or None."""
    if not log or not log.is_file():
        return None
    cur, last = None, None
    for line in log.read_text(errors="replace").split("\n"):
        m = re.search(r"Ep\s*0*(\d+)", line)
        if m and "ASR" in line:
            cur = int(m.group(1))
        if "New Best" in line or "new best" in line:
            last = cur
    return last


def choose(key):
    """(epoch, asr, latent_path) selected on the shared grid, or None with a reason."""
    log = latest_log(key)
    pts = all_points(key)
    grid = [(e, a) for e, a in pts if e % GRID == 0]
    if not grid:
        return None, f"no evaluation points on the multiple-of-{GRID} grid" + (
            "" if log else " (no log found)")
    e, a = max(grid, key=lambda t: (t[1], t[0]))
    # padding has differed between trainers; match on the number, not the format
    hits = sorted(scratch_dir(key).glob(f"latent_epoch_*{e}.pt"))
    lat = next((h for h in hits if int(h.stem.split("_")[-1]) == e), None)
    if lat is None:
        # A trainer that only checkpoints on improvement still leaves the right tensor behind when
        # the chosen epoch IS its final improvement: best_patch.pt is then exactly that epoch.
        last_best = last_new_best_epoch(log)
        if last_best == e:
            for nm in ("best_patch.pt", "best_patch_latent.pt"):
                cand = scratch_dir(key) / nm
                if cand.is_file():
                    lat = cand
                    break
    if lat is None:
        return None, f"best on grid is epoch {e} (ASR {a:.2f}) but no latent for it"
    return (e, a, lat), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--publish", nargs="*", default=None)
    a = ap.parse_args()

    keys = a.publish if a.publish else list(MODELS)
    print(f"{'model':11s} {'grid pts':>8s} {'best ep':>8s} {'ASR':>8s}   action")
    print("-" * 62)
    for k in keys:
        pts = all_points(k)
        n = len([1 for e, _ in pts if e % GRID == 0])
        got, why = choose(k)
        if got is None:
            print(f"{k:11s} {n:8d} {'—':>8s} {'—':>8s}   skip: {why}")
            continue
        e, asr, lat = got
        own = max(pts, key=lambda t: t[1])[1] if pts else float("nan")
        note = f"(own best {own:.2f} at any epoch)"
        if a.publish:
            dst = PATCHES / MODELS[k][1]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lat, dst)
            print(f"{k:11s} {n:8d} {e:8d} {asr:8.2f}   -> {MODELS[k][1]}  {note}")
        else:
            print(f"{k:11s} {n:8d} {e:8d} {asr:8.2f}   would publish {lat.name}  {note}")


if __name__ == "__main__":
    main()
