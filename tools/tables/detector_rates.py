#!/usr/bin/env python3
"""
cASR point estimates for the detector tables (2, 3) and figures (3 IoU sweep, 4 size sweep), from
records_detectors.pkl (dumped by eval_detectors.py --dump-records).

NO confidence intervals. Benchmark ASR measures how effective one attack was on one model -- an
effectiveness measurement, reported as a point estimate throughout the adversarial-patch literature.
The paper's ONE interval type (BCa paired bootstrap, tools/bootstrap.py::paired_ci) is reserved for
comparative quantities: dCA, the probe, and the controls.
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import pickle, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
import sys as _sys; _sys.path.insert(0, str(HERE.parent))
from paths import RECORDS
PKL = RECORDS / "records_detectors.pkl"
IOU_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]


def get_iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def detected(rec, g, tau):
    return any(s > g and get_iou(box, rec["gt"]) > tau for box, s in rec["preds"])


def casr_pair(white, patch, g, tau):
    den = num = 0
    for w, p in zip(white, patch):
        if detected(w, g, tau):
            den += 1
            if not detected(p, g, tau):
                num += 1
    return num / den * 100.0 if den else np.nan


def casr(groups, g, tau):
    """groups: list of (grey_list, patch_list) per dataset. Combined cASR point estimate."""
    return casr_pair([w for gw, _ in groups for w in gw],
                     [p for _, gp in groups for p in gp], g, tau)


def f(p):
    return f"{p:.1f}" if not np.isnan(p) else "n/a"


def main():
    d = pickle.load(open(PKL, "rb"))
    results, size_records = d["results"], d["size_records"]
    REP, TAU, cats = d["REP_THRESH"], d["TAU_MAIN"], d["categories"]
    models = sorted({mk for (mk, _ds) in results})
    dss = sorted({ds for (_mk, ds) in results})
    rows = []
    print("Detector cASR — point estimates (benchmark rates carry no interval)\n")
    for mk in models:
        g = REP[cats[mk]]
        print(f"### {mk}  (gamma={g}, tau={TAU})")
        # per-dataset + combined cASR @ main threshold
        groups_all = []
        for ds in dss:
            if (mk, ds) not in results:
                continue
            r = results[(mk, ds)]
            grp = [(r["grey_box"], r["patch"])]
            groups_all.append((r["grey_box"], r["patch"]))
            t = casr(grp, g, TAU)
            print(f"  {ds:<10} cASR={f(t)}")
            rows.append([mk, ds, "casr_main", f"{t:.2f}"])
        tc = casr(groups_all, g, TAU)
        print(f"  {'COMBINED':<10} cASR={f(tc)}")
        rows.append([mk, "COMBINED", "casr_main", f"{tc:.2f}"])
        # Fig 3: IoU sweep on combined
        iou_str = []
        for tau in IOU_GRID:
            t = casr(groups_all, g, tau)
            iou_str.append(f(t))
            rows.append([mk, "COMBINED", f"iou_{tau}", f"{t:.2f}"])
        print(f"  IoU sweep: " + " | ".join(iou_str))
        # Fig 4: size sweep on combined
        if mk in size_records:
            sz_str = []
            for a in sorted(size_records[mk]):
                sr = size_records[mk][a]
                t = casr([(sr["white"], sr["patch"])], g, TAU)
                sz_str.append(f"a={a}:{f(t)}")
                rows.append([mk, "COMBINED", f"size_{a}", f"{t:.2f}"])
            print(f"  size sweep: " + " | ".join(sz_str))
        print()
    with open(HERE / "detector_rates.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "scope", "metric", "point"])
        w.writerows(rows)
    print(f"Wrote {HERE/'detector_rates.csv'}")


if __name__ == "__main__":
    main()
