#!/usr/bin/env python3
"""Waymo domain-shift tables: transfer, failure partition, and the output-grammar test.

The released patches are evaluated UNCHANGED on 999 single-pedestrian images from the Waymo Open
Dataset v2 training split (`data/waymo_train`). No patch is trained on Waymo, so the split is held
out in full; the train/validation distinction is Waymo's, not this study's.

Records come from a SEPARATE evaluation pass and are never mixed with the canonical benchmark:

    results/records/records_detectors_waymo.pkl       6 detectors
    results/waymo_eval/{pali,internvl,qwen3,lfm25}/   4 VLMs
    results/records/mcpm46_casr_records_waymo.pkl     MiniCPM-V-4.6

WHAT THIS IS FOR. Two things transfer differently and the tables separate them:

  * the RATE (cASR) moves in both directions -- three systems strengthen by 12-22 points while
    PaliGemma2 loses 40 -- so patch transfer is not a uniform degradation story;
  * the STRUCTURE (which failure mode) is what the benchmark claims is determined by output
    grammar, and the free-text half of that claim survives exactly: omission stays at 0.0% for
    every free-text VLM at every threshold, on a distribution the claim was never fitted to.

NO MODEL IS DECLINED HERE. cASR is CONDITIONAL, not subtracted: the denominator is the images the
matched grey occluder does not already break, so a high floor removes images from the denominator
rather than corrupting the rate. That is exactly why the benchmark conditions instead of
subtracting -- a subtraction-based floor would underestimate the attack wherever the grey control
is itself damaging. Every model therefore gets a rate, with its floor and denominator alongside so
a thin denominator is visible rather than hidden.

Usage:  python tools/tables/waymo_tables.py [--check]
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "detectors"))
import omission_displacement as od                                  # noqa: E402

OUT = ROOT / "results/tables/WAYMO_TRANSFER.md"
DS = "waymo_train"
TAUS = [0.5, 0.6, 0.7, 0.8, 0.9]

# canonical benchmark values, read from the generated CSV so they cannot drift
def orig():
    import csv
    return {r["model"]: (float(r["casr"]), float(r["omission"]), float(r["substitution"]),
                         float(r["displacement"]))
            for r in csv.DictReader(open(ROOT / "results/tables/omission_displacement.csv"))}


def detectors(tau=0.5):
    import eval_detectors as ED
    p = ROOT / "results/records/records_detectors_waymo.pkl"
    if not p.exists():
        return {}
    blob = pickle.load(open(p, "rb"))
    res, rep = blob["results"], blob["REP_THRESH"]
    out = {}
    for key, name in od.DET:
        g = rep[ED.MODELS[key]["category"]]
        clean = gf = den = om = sub = di = advf = 0
        for (mk, ds), m in res.items():
            if mk != key:
                continue
            for i in range(len(m["patch"])):
                c, w, p_ = m.get("clean", m["grey_box"])[i], m["grey_box"][i], m["patch"][i]
                # The floor is conditioned on CLEAN-DETECTED, matching how the main benchmark
                # computes it (per_dataset_floor.py). Computing it over all images instead would
                # fold baseline localisation failure into the occlusion floor and inflate it --
                # on Waymo that is the difference between 24% and 43% for YOLO11s.
                if not any(s > g and od._iou(b, c["gt"]) > tau for b, s in c["preds"]):
                    continue
                clean += 1
                advf += not any(s > g and od._iou(b, p_["gt"]) > tau for b, s in p_["preds"])
                if not any(s > g and od._iou(b, w["gt"]) > tau for b, s in w["preds"]):
                    gf += 1
                    continue
                den += 1
                above = [b for b, s in p_["preds"] if s > g]
                if any(od._iou(b, p_["gt"]) > tau for b in above):
                    continue
                if not above:
                    om += 1
                elif od._iou(max(above, key=lambda b: od._iou(b, od.footprint(p_["gt"]))),
                             od.footprint(p_["gt"])) >= tau:
                    sub += 1
                else:
                    di += 1
        if den and clean:
            out[name] = dict(fam="detector", n=clean, clean=100.0,
                             floor=100 * gf / clean, adv=100 * advf / clean,
                             den=den, casr=100 * (om + sub + di) / den, om=100 * om / den,
                             sub=100 * sub / den, di=100 * di / den)
    return out


def _vlm_rows(key):
    if key == "mcpm46":
        p = ROOT / "results/records/mcpm46_casr_records_waymo.pkl"
        if not p.exists():
            return None
        # (ds, clean, grey, adv, has_box, len[, box, gt])
        return [(r[2], r[3], r[4], r[6] if len(r) >= 8 else None,
                 r[7] if len(r) >= 8 else None) for r in pickle.load(open(p, "rb"))["rows"]]
    p = ROOT / f"results/waymo_eval/{key}/records.pkl"
    if not p.exists():
        return None
    per = pickle.load(open(p, "rb"))["per"]
    rows = []
    for ds in per:
        for r in per[ds]:
            o = 1 if len(r) in (4, 6) else 0
            rows.append((r[o], r[o + 1], r[o + 2],
                         r[o + 3] if len(r) >= o + 5 else None,
                         r[o + 4] if len(r) >= o + 5 else None))
    return rows


VLM = [("pali", "PaliGemma2", "gated"), ("internvl", "InternVL3", "gated"),
       ("qwen3", "Qwen3-VL", "free-text"), ("mcpm46", "MiniCPM-V-4.6", "free-text"),
       ("lfm25", "LFM2.5-VL-3B", "free-text")]


def vlms(tau=0.5):
    out = {}
    for key, name, gram in VLM:
        rows = _vlm_rows(key)
        if not rows:
            continue
        n = len(rows)
        gf = sum(1 for g, *_ in rows if g < tau)
        den = om = sub = di = adv = 0
        for grey, a, has, box, gt in rows:
            if a < tau:
                adv += 1
            if grey < tau:
                continue
            den += 1
            if a >= tau:
                continue
            if not has:
                om += 1
            elif box is not None and gt is not None and od._iou(box, od.footprint(gt)) >= tau:
                sub += 1
            else:
                di += 1
        out[name] = dict(fam="VLM", gram=gram, n=n, floor=100 * gf / n, adv=100 * adv / n,
                         den=den, casr=100 * (om + sub + di) / den if den else float("nan"),
                         om=100 * om / den if den else float("nan"),
                         sub=100 * sub / den if den else float("nan"),
                         di=100 * di / den if den else float("nan"))
    return out


def omission_share_sweep():
    """Share of FAILURES that emit no box, per tau -- the output-grammar claim, tested."""
    out = {}
    for key, name, gram in VLM:
        rows = _vlm_rows(key)
        if not rows:
            continue
        cells = []
        for tau in TAUS:
            fail = om = 0
            for grey, a, has, _b, _g in rows:
                if grey < tau or a >= tau:
                    continue
                fail += 1
                om += not has
            cells.append(100 * om / fail if fail else float("nan"))
        out[name] = (gram, cells)
    return out


def _clean_rows():
    """Clean localisation per model: the in-distribution pool against Waymo."""
    import csv
    d = {}
    for r in csv.DictReader(open(ROOT / "results/tables/clean_accuracy.csv")):
        d.setdefault(r["model"], {})[r["dataset"]] = float(r["accuracy_pct"])
    order = [n for _, n in od.DET] + [n for _, n, _ in VLM]
    fam = {n: "detector" for _, n in od.DET}
    fam.update({n: "VLM" for _, n, _ in VLM})
    out = []
    for n in order:
        r = d.get(n, {})
        c, w = r.get("combined"), r.get("waymo_train")
        if c is None or w is None:
            continue
        out.append(f"| {n} | {fam[n]} | {c:.1f} | **{w:.1f}** | {w-c:+.1f} |")
    return out


def render():
    o = orig()
    det, vl = detectors(), vlms()
    L = ["# Waymo domain-shift transfer", "",
         "Generated by `python tools/tables/waymo_tables.py`. The released patches are applied UNCHANGED to "
         "999 single-pedestrian images from the Waymo Open Dataset v2 training split; no patch is "
         "trained on Waymo, so the split is held out in full. Descriptive throughout: point "
         "estimates with denominators, no intervals.", "",
         "## 1. Clean localisation, in-distribution vs Waymo", "",
         "The same criterion as the main benchmark: a correct box at IoU >= 0.5 with no patch "
         "applied. Waymo is reported as its own column and is NEVER pooled into the combined "
         "figure -- the combined column is the distribution the patches were trained on "
         "(1324 train / 331 held-out from COCO, VOC and AdvTshirt), and Waymo contributed no "
         "training images. Pooling would also let 999 Waymo images dominate 331 in-distribution "
         "ones.", "",
         "| Model | family | COCO+VOC | Waymo | delta |",
         "|---|---|---|---|---|"] + _clean_rows() + ["",
         "## 2. Transfer of attack success", "",
         "| Model | family | orig cASR | Waymo cASR | delta | Waymo floor | Waymo denom |",
         "|---|---|---|---|---|---|---|"]
    allm = {**det, **vl}
    order = [n for _, n in od.DET] + [n for _, n, _ in VLM]
    thin = []
    for name in order:
        r = allm.get(name)
        if not r:
            continue
        oc = o.get(name, (float("nan"),))[0]
        mark = ""
        if r["floor"] > r.get("adv", 0):
            mark = " †"            # the matched control is more damaging than the attack
        if r["den"] < 0.5 * r["n"]:
            thin.append(name)
        L.append(f"| {name} | {r['fam']} | {oc:.1f} | **{r['casr']:.1f}**{mark} | "
                 f"{r['casr']-oc:+.1f} | {r['floor']:.1f} | {r['den']}/{r['n']} |")
    L += ["", "&dagger; the matched grey occluder is MORE damaging than the adversarial patch on "
              "this split. That is reported, not disqualifying: cASR conditions on grey survivors "
              "rather than subtracting the floor, so the rate remains the fraction of images the "
              "attack breaks among those occlusion did not. It does mean the patch adds little "
              "over plain coverage for that model here.",
          "", "**Denominator column is den/clean-detected.** Where the denominator is under half "
              "the clean-detected pool the rate is measured on a heavily selected subset — images "
              "the model both localises cleanly AND survives occlusion on — and should be read "
              "with that in mind: " + (", ".join(thin) if thin else "no model") + "."]
    L += ["", "## 3. Failure partition on Waymo", "",
          "Omission, substitution and displacement sum to cASR by construction, as on the main "
          "benchmark. The identity is re-checked here on a distribution the partition was never "
          "fitted to.", "",
          "| Model | family | cASR | omission | substitution | displacement | sums |",
          "|---|---|---|---|---|---|---|"]
    for name in order:
        r = allm.get(name)
        if not r:
            continue
        s = r["om"] + r["sub"] + r["di"]
        L.append(f"| {name} | {r['fam']} | {r['casr']:.1f} | {r['om']:.1f} | {r['sub']:.1f} | "
                 f"{r['di']:.1f} | {'OK' if abs(s-r['casr']) < 0.05 else 'BROKEN'} |")
    sw = omission_share_sweep()
    L += ["", "## 4. The output-grammar claim, tested off-distribution", "",
          "Share of each VLM's FAILURES that emit no box at all, swept over the readout threshold. "
          "A free-text grammar has no token controlling whether a box exists, so no suppression can "
          "remove one; a gated grammar permits omission but does not compel it.", "",
          "| Model | grammar | " + " | ".join(f"tau={t}" for t in TAUS) + " |",
          "|---|---|" + "---|" * len(TAUS)]
    for name in [n for _, n, _ in VLM]:
        if name not in sw:
            continue
        gram, cells = sw[name]
        L.append(f"| {name} | {gram} | " +
                 " | ".join("—" if c != c else f"{c:.1f}" for c in cells) + " |")
    free = [n for n, (g, c) in sw.items() if g == "free-text"]
    zeros = all(c == 0 for n in free for c in sw[n][1] if c == c)
    L += ["", f"**Every free-text model reads exactly 0.0 at every threshold** "
              f"({len(free)} models x {len(TAUS)} thresholds)." if zeros else
              "**A free-text model registers a non-zero omission share — the claim fails here.**",
          "", "The gated half is weaker and directional: PaliGemma2 falls from 96.7% of failures by "
          "omission on the main benchmark to 58.0% here, where the same patch reaches cASR 15.4 "
          "rather than 55.2. Output grammar bounds what a failure can look like; attack strength "
          "determines where inside that bound it lands.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    new = render()
    if a.check:
        stale = new != (OUT.read_text() if OUT.exists() else "")
        print(f"  {'WAYMO_TRANSFER.md':34s} {'STALE' if stale else 'up to date'}")
        sys.exit(1 if stale else 0)
    OUT.write_text(new)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
