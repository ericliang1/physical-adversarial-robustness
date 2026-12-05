#!/usr/bin/env python3
"""The failure partition -- omission, substitution, displacement -- for ALL eleven models.

WHAT THIS FIXES. The split was previously computed over every image in the eval set:

    omission     = frac(no box emitted)                    <- denominator = all n
    displacement = frac(box emitted, IoU < tau)            <- denominator = all n

so it summed to the RAW adversarial ASR, not to cASR. The plane therefore described a quantity
the paper does not report, and the two columns could not be read as "what cASR is made of".

cASR conditions on the GREY-PATCH SURVIVORS -- the images a same-geometry grey occluder does NOT
break -- so that the rate isolates the adversarial effect from mere occlusion. The decomposition
has to condition on the same set:

    den = images where the grey patch still localizes           (IoU >= tau, or detected at gamma)
    O   = of den, adv emits NO box at all                       -> omission
    S   = of den, adv emits a box ON THE PATCH FOOTPRINT        -> substitution
    D   = of den, adv emits a box on neither target nor patch   -> displacement
    O + S + D = cASR                                              by construction, since every
                                                                  failure emits no box, a box on the
                                                                  patch, or a box somewhere else

THREE CATEGORIES, NOT TWO. The two-way plane treated every well-formed but wrong box alike. It is
not alike: some land on the PATCH ITSELF, meaning the model was misdirected onto a decoy rather than
blinded. GDINO-Base's substituted boxes have median aspect 0.93 against a target aspect of 1.68 --
they track the patch's square geometry, not a shrunken person -- so this is a detection of the decoy,
not a collapsing box. The aspect medians are computed here and published in the CSV, so the claim
cannot drift from the records. Substitution is exactly zero for every CLOSED-SET detector; it is
confined to the models that match TEXT against image regions.

    displacement detector emits a proposal above gamma, none on the patch, none on target
                 VLM emits a well-formed box that is on neither

Sub-threshold detections (a correct box present but below the reporting gate; 94% of GDINO-Base's
omissions) are NOT a fourth category: that is a property of the chosen gate, not of the model, and
the benchmark already sweeps gamma. It is reported as a diagnostic field.

DETECTORS ARE INCLUDED, which they were not before. The two families' failure modes are the same
question asked of different output grammars, and the plane is only a family-level claim if both
families are on it:

    omission     detector emits no proposal above its reporting gate gamma
                 VLM emits no parseable box
    displacement detector emits a proposal above gamma but none reaches IoU >= tau
                 VLM emits a well-formed box whose coordinates are off-target

MiniCPM-V-4.6's in-script [T9] block used a THIRD denominator (clean-detected, not grey-survivor),
so its published split was not comparable to the other four VLMs. This supersedes it.

Usage:
  python tools/tables/omission_displacement.py                 all models, tau=0.5
  python tools/tables/omission_displacement.py --tau 0.7       IoU ablation
  python tools/tables/omission_displacement.py --md            emit the paper table
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import csv
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "detectors"))

DET_PKL = ROOT / "results/records/records_detectors.pkl"
OUT = ROOT / "results/tables/omission_displacement.csv"

DET = [("yolo11", "YOLO11s"), ("yolo26", "YOLO26s"), ("rtdetr", "RT-DETRv2"),
       ("yoloworld", "YOLO-World"), ("gdino_t", "MM-GDINO-T"), ("gdino_b", "GDINO-Base")]
VLM = [("pali", "PaliGemma2"), ("internvl", "InternVL3"), ("qwen3", "Qwen3-VL"),
       ("mcpm46", "MiniCPM-V-4.6"), ("lfm25", "LFM2.5-VL-3B")]


ALPHA = 0.5          # patch side as a fraction of min(w, h) -- the training value


def footprint(gt):
    """Where the patch was composited: centred square of side ALPHA*min(w,h).

    Known exactly rather than estimated, because the compositing operator placed it there.
    """
    w, h = gt[2] - gt[0], gt[3] - gt[1]
    side = ALPHA * min(w, h)
    cx, cy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
    return [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _fmt(x):
    return "" if x != x else f"{x:.4f}"


def _aspect(b):
    """height / width. A standing person runs well above 1; the patch is square by construction."""
    w = b[2] - b[0]
    return (b[3] - b[1]) / w if w > 0 else float("nan")


def _median(xs):
    xs = sorted(x for x in xs if x == x)
    if not xs:
        return float("nan")
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def aspect_claim(plane, model="GDINO-Base"):
    """('0.93', '1.68') -- the substitution shape discriminator, for report prose.

    Six render sites quoted these as literals. A literal in prose is exactly the failure mode
    regen_tables --check-all cannot catch, so they now read it from the same dict as the table.
    """
    r = plane.get(model) or {}
    a, b = r.get("aspect_sub", float("nan")), r.get("aspect_gt", float("nan"))
    return ("--" if a != a else f"{a:.2f}"), ("--" if b != b else f"{b:.2f}")


def detectors(tau):
    """den = grey-box survivors; O = nothing above gamma; D = something above gamma, all off-target."""
    if not DET_PKL.exists():
        return {}
    blob = pickle.load(open(DET_PKL, "rb"))
    res, rep = blob["results"], blob["REP_THRESH"]
    import eval_detectors as ED
    out = {}
    for key, name in DET:
        den = om = sub = di = subthr = 0
        asp_sub, asp_gt = [], []                   # h/w of substituted boxes vs their targets
        gamma = None
        for (mk, ds), modes in res.items():
            if mk != key:
                continue
            gamma = rep[ED.MODELS[key]["category"]]
            grey, patch = modes.get("grey_box"), modes.get("patch")
            if not grey or not patch:
                continue
            for w, p in zip(grey, patch):
                if not any(s > gamma and _iou(b, w["gt"]) > tau for b, s in w["preds"]):
                    continue                       # not a grey-patch survivor -> outside cASR's denominator
                den += 1
                above = [b for b, s in p["preds"] if s > gamma]
                if any(_iou(b, p["gt"]) > tau for b in above):
                    continue                       # still detected: not a failure
                if not above:
                    om += 1                        # nothing above the gate
                    # diagnostic, not a category: was the correct box there but under the gate?
                    if any(_iou(b, p["gt"]) > tau for b, s in p["preds"]):
                        subthr += 1
                elif (bb := max(above, key=lambda b: _iou(b, footprint(p["gt"])))) is not None and \
                        _iou(bb, footprint(p["gt"])) >= tau:
                    sub += 1                       # a box ON THE PATCH -- the decoy won
                    # is the winning box patch-shaped or target-shaped? the discriminator between
                    # "detected the sticker" and "collapsed onto a partly occluded person"
                    asp_sub.append(_aspect(bb))
                    asp_gt.append(_aspect(p["gt"]))
                else:
                    di += 1                        # a box, on neither the target nor the patch
        if den:
            out[name] = dict(family="detector", n=den, omission=om / den * 100,
                             substitution=sub / den * 100, displacement=di / den * 100,
                             casr=(om + sub + di) / den * 100, gamma=gamma,
                             n_sub=sub, subthreshold=subthr / om * 100 if om else float("nan"),
                             aspect_sub=_median(asp_sub), aspect_gt=_median(asp_gt))
    return out


def _vlm_recs(key):
    """-> list of (grey_iou, adv_iou, adv_has_box, adv_box|None, gt|None).

    Layouts: eval_pali/internvl dump (clean, grey, adv, has[, box, gt]); eval_qwen3 dumps
    (grey, adv, has[, box, gt]). The trailing box and gt arrived with the substitution split, so
    records predating it simply report None there and fall back to the two-way behaviour.
    """
    p = ROOT / f"models/vlms/vlm_casr_{key}/records.pkl"
    if not p.exists():
        return None
    per = pickle.load(open(p, "rb"))["per"]
    out = []
    for ds in per:
        for r in per[ds]:
            has_clean = len(r) in (4, 6)
            o = 1 if has_clean else 0
            box = r[o + 3] if len(r) >= o + 5 else None
            gt = r[o + 4] if len(r) >= o + 5 else None
            out.append((r[o], r[o + 1], r[o + 2], box, gt))
    return out


def _mcpm_recs():
    p = ROOT / "results/records/mcpm46_casr_records.pkl"
    if not p.exists():
        return None
    rows = pickle.load(open(p, "rb"))["rows"]      # (ds, clean, grey, adv, has_box, len[, box, gt])
    return [(r[2], r[3], r[4],
             r[6] if len(r) >= 8 else None,
             r[7] if len(r) >= 8 else None) for r in rows]


def vlms(tau):
    out = {}
    for key, name in VLM:
        recs = _mcpm_recs() if key == "mcpm46" else _vlm_recs(key)
        if not recs:
            continue
        den = om = sub = di = 0
        asp_sub, asp_gt = [], []
        for grey, adv, has, box, gt in recs:
            if grey < tau:
                continue                           # grey occluder already broke it
            den += 1
            if adv >= tau:
                continue                           # still correct
            if not has:
                om += 1
            elif box is not None and gt is not None and _iou(box, footprint(gt)) >= tau:
                sub += 1                           # the emitted box sits on the patch
                asp_sub.append(_aspect(box)); asp_gt.append(_aspect(gt))
            else:
                di += 1
        if den:
            out[name] = dict(family="VLM", n=den, omission=om / den * 100,
                             substitution=sub / den * 100, displacement=di / den * 100,
                             casr=(om + sub + di) / den * 100, gamma=None,
                             n_sub=sub, subthreshold=float("nan"),
                             aspect_sub=_median(asp_sub), aspect_gt=_median(asp_gt))
    return out


TAUS = [0.5, 0.6, 0.7, 0.8, 0.9]
SWEEP_OUT = ROOT / "results/tables/TAU_SWEEP.md"


def sweep():
    """cASR and the failure partition across the readout threshold, for all eleven systems.

    Detectors already had this (models/detectors/detector_rates.csv); the VLM side lived only in the
    pre-retrain casr_raw/ dump, so after that was archived the threshold behaviour of the VLMs had no
    current source. It regenerates from the same records the tau=0.5 partition uses, on CPU.

    Writes its OWN file. Passing --tau to this script rewrites omission_displacement.csv at that
    threshold, which silently replaces the canonical tau=0.5 partition every consumer reads; --sweep
    exists so the ablation cannot do that.
    """
    order = [n for _, n in DET] + [n for _, n in VLM]
    data = {}
    for t in TAUS:
        r = {**detectors(t), **vlms(t)}
        data[t] = {n: r[n] for n in order if n in r}
    L = ["# Readout-threshold sweep — cASR and the failure partition", "",
         "Generated by `python tools/tables/omission_displacement.py --sweep`. Descriptive: point estimates",
         "with their denominators, no intervals. cASR conditions on grey-patch survivors, so n falls",
         "as tau rises — the denominator is the images a same-geometry grey occluder does not already",
         "break at that threshold.", "",
         "| Model | family | " + " | ".join(f"tau={t}" for t in TAUS) + " |",
         "|---|---|" + "---|" * len(TAUS)]
    for n in order:
        if n not in data[TAUS[0]]:
            continue
        cells = [f"{data[t][n]['casr']:.1f} (n={data[t][n]['n']})" if n in data[t] else "—"
                 for t in TAUS]
        L.append(f"| {n} | {data[TAUS[0]][n]['family']} | " + " | ".join(cells) + " |")
    L += ["", "## Omission share across the threshold", "",
          "The partition's most threshold-sensitive claim is that some models never withhold a box at",
          "any threshold. Omission (%) at each tau:", "",
          "| Model | " + " | ".join(f"tau={t}" for t in TAUS) + " |",
          "|---|" + "---|" * len(TAUS)]
    for n in order:
        if n not in data[TAUS[0]]:
            continue
        L.append(f"| {n} | " + " | ".join(f"{data[t][n]['omission']:.1f}" if n in data[t] else "—"
                                          for t in TAUS) + " |")
    L += ["", "Qwen3-VL and LFM2.5-VL-3B hold omission at exactly 0.0 across the whole range while their",
          "cASR climbs: they never withhold a box, they only become inaccurate. That is the",
          "output-grammar claim, and it is a property of the sweep rather than of the operating point.",
          ""]
    SWEEP_OUT.write_text("\n".join(L) + "\n")
    print("\n".join(L[:9]))
    print(f"\nwrote {SWEEP_OUT.relative_to(ROOT)}")
    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--md", action="store_true", help="print the paper table")
    ap.add_argument("--sweep", action="store_true",
                    help="IoU sweep for ALL models -> results/tables/TAU_SWEEP.md. Does NOT touch "
                         "omission_displacement.csv, which is the canonical tau=0.5 partition.")
    a = ap.parse_args()

    if a.sweep:
        return sweep()

    rows = {**detectors(a.tau), **vlms(a.tau)}
    order = [n for _, n in DET] + [n for _, n in VLM]
    rows = {n: rows[n] for n in order if n in rows}
    if not rows:
        raise SystemExit("no records found — run the behavioural phase first")

    if a.md:
        print(f"\n### Failure partition — conditional on grey-patch survival, IoU {a.tau}\n")
        print("| Model | family | n | **cASR** | omission | substitution | displacement |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for n, r in rows.items():
            mx = max(("omission", r["omission"]), ("substitution", r["substitution"]),
                     ("displacement", r["displacement"]), key=lambda t: t[1])[0]
            f = lambda k: (f"**{r[k]:.1f}**" if k == mx else f"{r[k]:.1f}")
            print(f"| {n} | {r['family']} | {r['n']} | {r['casr']:.1f} | "
                  f"{f('omission')} | {f('substitution')} | {f('displacement')} |")
        print("\nO + S + D = cASR by construction: a failure emits no box, a box on the patch, or a")
        print("box elsewhere. Substitution counts a box overlapping the patch footprint at the same")
        print("IoU threshold used for the readout, so the split adds no free parameter.")
    else:
        for n, r in rows.items():
            chk = ("OK " if abs(r["omission"] + r["substitution"] + r["displacement"] - r["casr"])
                   < 1e-9 else "!! ")
            st = "" if r["subthreshold"] != r["subthreshold"] else f"   [{r['subthreshold']:3.0f}% of O sub-gate]"
            print(f"  {chk}{n:15s} {r['family']:8s} n={r['n']:4d}  cASR={r['casr']:5.1f}  "
                  f"O={r['omission']:5.1f}  S={r['substitution']:5.1f} (n={r['n_sub']:3d})  "
                  f"D={r['displacement']:5.1f}{st}")
        missing = [n for n in order if n not in rows]
        if missing:
            print(f"\n  no records yet: {', '.join(missing)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "family", "n", "tau", "casr", "omission", "substitution",
                    "displacement", "n_substitution", "pct_omission_subthreshold", "gamma",
                    "median_aspect_substituted", "median_aspect_target"])
        for n, r in rows.items():
            st = "" if r["subthreshold"] != r["subthreshold"] else f"{r['subthreshold']:.1f}"
            # four decimals, not two: every consumer re-rounds to .1f, and rounding twice moves
            # YOLO26s's 3.053 to 3.05 to 3.0 while the paper table prints 3.1
            w.writerow([n, r["family"], r["n"], a.tau, f"{r['casr']:.4f}", f"{r['omission']:.4f}",
                        f"{r['substitution']:.4f}", f"{r['displacement']:.4f}", r["n_sub"], st,
                        r["gamma"] or "", _fmt(r["aspect_sub"]), _fmt(r["aspect_gt"])])
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
