#!/usr/bin/env python3
"""
VLM behavioural rates (Tables 1-3) from the regenerated per-image records — POINT ESTIMATES ONLY.

NO confidence intervals. Benchmark ASR measures how effective one attack was on one model -- an
effectiveness measurement, reported as a point estimate throughout the adversarial-patch literature.
The paper's ONE interval type (BCa paired bootstrap, tools/bootstrap.py::paired_ci) is reserved for
comparative quantities: dCA, the probe, and the controls.

Records: records_all/<model>_<obj>.pkl -> {"per": {ds: [rec]}}, rec = (wb,ab,ah) [qwen] or (cb,wb,ab,ah) [pali/internvl].
Metrics @tau (over the grey-DETECTED subset, matching cASR's denominator):
  cASR = frac(wb>=tau AND ab<tau) ; TrueSupp = frac(wb>=tau AND not ah) ; Disloc = frac(wb>=tau AND ah AND ab<tau)
  grey_floor = frac(gb<tau) over ALL images (occlusion baseline, mid-grey).
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import pickle, glob, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
import sys as _sys; _sys.path.insert(0, str(HERE.parent))
from paths import RECORDS
R = RECORDS / "records_all"
TAU = 0.5
DATASETS = ["coco", "voc", "advtshirt"]


def unpack(rec):
    """(grey_iou, adv_iou, adv_has_box) from a record of any arity.

    Layouts in the wild: qwen (grey, adv, has[, box, gt]); pali/internvl (clean, grey, adv, has[,
    box, gt]). Branching on the exact length broke the moment the predicted box was added, so key off
    whether a leading CLEAN field is present and ignore anything after `has`.
    """
    has_clean = len(rec) in (4, 6)
    o = 1 if has_clean else 0
    return float(rec[o]), float(rec[o + 1]), bool(rec[o + 2])


def metrics_on(arr):
    """arr: np.array of shape (n,3) = [wb, ab, ah]. Returns dict of the 4 metrics (or nan)."""
    wb, ab, ah = arr[:, 0], arr[:, 1], arr[:, 2].astype(bool)
    det = wb >= TAU
    den = det.sum()
    grey_floor = (wb < TAU).mean() * 100 if len(arr) else np.nan
    if den == 0:
        return dict(casr=np.nan, supp=np.nan, disloc=np.nan, grey=grey_floor)
    casr = ((det) & (ab < TAU)).sum() / den * 100
    supp = ((det) & (~ah)).sum() / den * 100
    disl = ((det) & (ah) & (ab < TAU)).sum() / den * 100
    return dict(casr=casr, supp=supp, disloc=disl, grey=grey_floor)


def to_arr(recs):
    return np.array([list(unpack(r)) for r in recs], dtype=float) if recs else np.empty((0, 3))


def rates(per, dss):
    """{metric: point} over the union of datasets in dss."""
    arrs = [to_arr(per[ds]) for ds in dss if ds in per and len(per[ds])]
    return metrics_on(np.vstack(arrs)) if arrs else None


def fmt(p):
    return f"{p:.1f}" if not np.isnan(p) else "n/a"


def main():
    files = sorted(glob.glob(str(R / "*.pkl")))
    rows = []
    print(f"VLM behavioural rates — point estimates (benchmark rates carry no interval); tau={TAU}\n")
    for f in files:
        name = Path(f).stem
        _rec = pickle.load(open(f, "rb"))
        floor = _rec.get("floor")
        if floor != "grey":
            # The record was produced against a WHITE occlusion patch, but this script now labels
            # its output "grey". Reporting it would mislabel the control. Re-run eval_qwen3.py.
            print(f"  SKIP {name}: record floor={floor or 'white (unstamped, pre-2026-08-03)'} "
                  f"— re-run eval_qwen3.py to regenerate against the grey floor", file=_sys.stderr)
            continue
        per = _rec["per"]
        cells = {"COMBINED": rates(per, DATASETS)}
        for ds in DATASETS:
            cells[ds] = rates(per, [ds])
        for scope, c in cells.items():
            if c is None:
                continue
            print(f"{name:<14} {scope:<9} cASR={fmt(c['casr']):<20} supp={fmt(c['supp']):<20} "
                  f"disloc={fmt(c['disloc']):<18} grey={fmt(c['grey'])}")
            for metric in ("casr", "supp", "disloc", "grey"):
                rows.append([name, scope, metric, f"{c[metric]:.2f}"])
        print()
    with open(HERE / "vlm_rates.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model_obj", "scope", "metric", "point"])
        w.writerows(rows)
    print(f"Wrote {HERE/'vlm_rates.csv'}")


if __name__ == "__main__":
    main()
