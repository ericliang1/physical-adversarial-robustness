#!/usr/bin/env python3
"""Stream a single-pedestrian Waymo split: download one shard, extract, delete, repeat.

WHY STREAM. A camera_image shard is ~350 MB and the validation set has 202 of them -- ~70 GB to hold
at once for a split that ends up under 30 MB. This driver keeps exactly ONE shard on disk: fetch,
extract, delete, move on. Peak disk is a single shard regardless of how many segments are swept.

WHY A PER-SEGMENT CAP. A 20-second segment is ~200 frames of the same handful of people. Even after
de-duplicating to one image per TRACKED pedestrian (key.camera_object_id), a rich segment can supply
200 of them and dominate the split. Capping per segment and sweeping many segments buys scene
diversity -- different streets, lighting, weather, camera -- which is the point of a domain-shift
split. With --per-segment 4 over 141 usable segments the ceiling is ~560.

THE SIZE GATE IS DERIVED, NOT PICKED. `--min-side` defaults to the threshold at which a crop is never
upsampled:

    crop window  = context * max(box_w, box_h)          source pixels
    resized to   = --size                                pixels
    no upsampling  <=>  context * max(w,h) >= size  <=>  max(w,h) >= size / context

    on the SHORT side, using the measured median pedestrian aspect (0.464 over 74,187 Waymo boxes):
        min_side = 0.464 * (448 / 2.5) = 83.2  ~=  80 px

Below that the crop is interpolated up -- at the ungated median it is a 66x66 window blown up 6.8x --
so the attack would be measured against synthetic detail rather than real image content. Anything
that survives the gate carries native or better source resolution.

Usage:
  python data/fetch_waymo_split.py --n 500 --per-segment 4
  python data/fetch_waymo_split.py --n 500 --keep-raw          # do not delete shards after use
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GCLOUD = Path.home() / "google-cloud-sdk/bin/gcloud"
BUCKET_ROOT = "gs://waymo_open_dataset_v_2_0_0"


def sh(*args, timeout=1800):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "training"],
                    help="which Waymo release split to draw from. Both are held-out for THIS "
                         "study -- no patch is ever trained on Waymo -- so the distinction is "
                         "Waymo's, not ours; it is recorded per image in the manifest so the "
                         "provenance stays visible. training has 798 segments against 202.")
    ap.add_argument("--raw", default="data/waymo_raw")
    ap.add_argument("--out", default="data/waymo")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--per-segment", type=int, default=4)
    ap.add_argument("--min-side", type=int, default=0)
    ap.add_argument("--context", type=float, default=2.5)
    ap.add_argument("--size", type=int, default=0,
                    help="output side in px, or 0 to store the crop at its NATIVE window size. "
                         "0 is the default and matches how COCO/VOC/AdvTshirt are stored: raw "
                         "pixels on disk, resized once at load time. It matters because the two "
                         "families load at different sizes -- detectors 640, VLMs 448 -- so a "
                         "pre-resized 448 file would force detectors to upscale from already "
                         "downsampled data while they read the other splits from source.")
    ap.add_argument("--dup-dist", type=int, default=6,
                    help="max Hamming distance between 64-bit dHashes for two crops to count as "
                         "the same image (0 disables the check)")
    ap.add_argument("--exclude-time-of-day", nargs="*", default=["Night"],
                    help="segment time_of_day values to skip entirely (from the v2 stats "
                         "component). Night is excluded by default: its crops are dark and noisy, "
                         "so low clean detection there confounds lighting with detectability "
                         "rather than isolating either. Pass with no values to keep everything.")
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--order", default="segment_order.json",
                    help="JSON list of segment names giving the sweep order, richest-first by "
                         "unique-pedestrian count. Persisted in the data directory rather than a "
                         "temp path so a replication visits segments in the same order and lands "
                         "on the same split; if absent the script falls back to alphabetical, "
                         "which is still valid but yields a different (equally correct) selection.")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(ROOT / "tools"))
    from make_waymo_split import find_col, KEYS, PEDESTRIAN
    # A CYCLIST box (type 4) is a PERSON on a bicycle. It is not type 2, so a pedestrian-only
    # exclusivity test lets a second human into the crop and quietly breaks the single-target
    # assumption every readout in this project rests on. The TARGET must still be a pedestrian;
    # the EXCLUSION set is every human-bearing box type.
    HUMAN_TYPES = (2, 4)

    raw = ROOT / a.raw / a.split
    BUCKET = f"{BUCKET_ROOT}/{a.split}"
    box_dir, img_dir = raw / "camera_box", raw / "camera_image"
    out = ROOT / a.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    order_p = Path(a.order) if Path(a.order).is_absolute() else raw / a.order
    segs = json.load(open(order_p)) if order_p.exists() else \
        sorted(f.stem for f in box_dir.glob("*.parquet"))
    print(f"{len(segs)} candidate segments | target {a.n} | cap {a.per_segment}/segment "
          f"| min-side {a.min_side}px (no-upsampling threshold)\n", flush=True)

    def dhash(im, n=8):
        """64-bit difference hash. Catches the SAME person re-seen: a track id is per-camera, so
        one physical pedestrian crossing two cameras yields two ids and two near-identical crops
        that per-object de-duplication cannot see."""
        g = np.asarray(im.convert("L").resize((n + 1, n), Image.BILINEAR), dtype=np.int16)
        bits = (g[:, 1:] > g[:, :-1]).flatten()
        return int("".join("1" if b else "0" for b in bits), 2)

    def too_similar(h, seen, maxdist=6):
        return any(bin(h ^ o).count("1") <= maxdist for o in seen)

    # Resume: hash whatever is already in the output directory so a top-up pass (higher
    # --per-segment) cannot re-add an image the first pass already accepted. Without this the
    # dedup memory resets per run and the split silently gains duplicates.
    existing = sorted((out / "images").glob("*.jpg"))
    hashes = [dhash(Image.open(f)) for f in existing]
    # Per-segment scene conditions, joined so the split can be sliced by lighting without a second
    # pass. time_of_day is the one axis with real spread (Waymo validation is 99.5% sunny), and it
    # is the axis a deployment-relevant robustness claim most needs: a patch that works at noon and
    # not at night is a different result from one that works everywhere.
    stats = {}
    sf = raw / "segment_stats.csv"
    if sf.exists():
        import csv as _csv
        for r in _csv.DictReader(open(sf)):
            stats[r["segment"]] = (r["time_of_day"], r["location"], r["weather"])
    # Guard against schema drift: an output directory written by an older column set would end up
    # with rows of two different widths, which no CSV reader will parse. Rewrite the header and
    # backfill instead of appending a mismatched row.
    COLS = ("stem,segment,src_min_side,src_max_side,upscale,"
            "time_of_day,location,weather,waymo_split")
    mf = out / "manifest.csv"
    if mf.exists():
        old = mf.read_text().splitlines()
        if old and old[0] != COLS:
            want = len(COLS.split(","))
            fixed = [COLS] + [ln + "," * (want - len(ln.split(","))) for ln in old[1:] if ln.strip()]
            mf.write_text("\n".join(fixed) + "\n")
            print(f"  manifest: migrated {len(fixed)-1} row(s) to the current schema", flush=True)
    new_manifest = not mf.exists()
    man = open(mf, "a")
    if new_manifest:
        man.write(COLS + "\n")
    kept = len(existing)
    if kept:
        print(f"  resuming: {kept} existing image(s) hashed for de-duplication\n", flush=True)
    rej = dict(small=0, multi=0, edge=0, decode=0, dup=0)
    t0 = time.time()
    skipped_tod = 0
    for si, seg in enumerate(segs, 1):
        if kept >= a.n:
            break
        if a.exclude_time_of_day and stats.get(seg, ("", "", ""))[0] in a.exclude_time_of_day:
            skipped_tod += 1
            continue
        fb = box_dir / f"{seg}.parquet"
        if not fb.exists():
            continue
        box = pq.read_table(fb).to_pandas()
        c_type = find_col(box.columns, "]", "type")
        c_cx, c_cy = find_col(box.columns, "center.x"), find_col(box.columns, "center.y")
        c_sx, c_sy = find_col(box.columns, "size.x"), find_col(box.columns, "size.y")
        c_oid = find_col(box.columns, "object_id", required=False)
        keys = [k for k in KEYS if k in box.columns]

        peds = box[box[c_type] == PEDESTRIAN]
        if not len(peds) or c_oid is None:
            continue
        sized = peds.assign(_ms=peds[[c_sx, c_sy]].min(axis=1))
        sized = sized[sized._ms >= a.min_side]
        if not len(sized):
            continue
        # one row per tracked pedestrian: the frame where that track's box is largest
        best = sized.sort_values("_ms", ascending=False).groupby(c_oid, sort=False).head(1)
        best = best.head(a.per_segment * 3)          # headroom for downstream rejections
        want = set(map(tuple, best[keys].itertuples(index=False, name=None)))

        fi = img_dir / f"{seg}.parquet"
        fetched = False
        if not fi.exists():
            img_dir.mkdir(parents=True, exist_ok=True)
            r = sh(str(GCLOUD), "storage", "cp", f"{BUCKET}/camera_image/{seg}.parquet",
                   str(img_dir) + "/")
            if r.returncode != 0 or not fi.exists():
                print(f"  [{si:3d}/{len(segs)}] {seg[:30]:32s} FETCH FAILED", flush=True)
                continue
            fetched = True

        try:
            img = pq.read_table(fi).to_pandas()
            c_img = find_col(img.columns, "]", "image")
            by_frame = {k: g for k, g in peds.groupby(keys, sort=False)}
            humans = box[box[c_type].isin(HUMAN_TYPES)]
            humans_by_frame = {k: g for k, g in humans.groupby(keys, sort=False)}
            empty = humans.iloc[0:0]
            took = 0
            for _, row in img.iterrows():
                if kept >= a.n or took >= a.per_segment:
                    break
                k = tuple(row[c] for c in keys)
                if k not in want:
                    continue
                g = by_frame.get(k)
                if g is None or not len(g):
                    continue
                g = g.assign(_a=g[c_sx] * g[c_sy]).sort_values("_a", ascending=False)
                tgt = g.iloc[0]
                w, h = float(tgt[c_sx]), float(tgt[c_sy])
                if min(w, h) < a.min_side:
                    rej["small"] += 1
                    continue
                try:
                    im = Image.open(__import__("io").BytesIO(row[c_img])).convert("RGB")
                except Exception:
                    rej["decode"] += 1
                    continue
                W, H = im.size
                cx, cy = float(tgt[c_cx]), float(tgt[c_cy])
                side = a.context * max(w, h)
                if side > min(W, H):
                    rej["edge"] += 1
                    continue
                x0 = min(max(cx - side / 2, 0), W - side)
                y0 = min(max(cy - side / 2, 0), H - side)
                x1, y1 = x0 + side, y0 + side
                clash = False
                for _, o in humans_by_frame.get(k, empty).iterrows():
                    if float(o[c_cx]) == cx and float(o[c_cy]) == cy:
                        continue                        # the target itself
                    ox0 = float(o[c_cx]) - float(o[c_sx]) / 2
                    oy0 = float(o[c_cy]) - float(o[c_sy]) / 2
                    if (ox0 + float(o[c_sx]) > x0 and ox0 < x1
                            and oy0 + float(o[c_sy]) > y0 and oy0 < y1):
                        clash = True                    # a SECOND human in the crop
                        break
                if clash:
                    rej["multi"] += 1
                    continue
                # integer geometry: int() on each edge independently lets width and height differ
                # by one pixel, which makes the load-time resize very slightly anisotropic. Take one
                # integer side and derive both edges from it so every crop is exactly square.
                iside = int(side)
                ix0, iy0 = int(x0), int(y0)
                crop = im.crop((ix0, iy0, ix0 + iside, iy0 + iside))
                if a.size:
                    crop = crop.resize((a.size, a.size), Image.BICUBIC)
                hsh = dhash(crop)
                if too_similar(hsh, hashes, a.dup_dist):
                    rej["dup"] += 1
                    continue
                # clamp to the crop: a target near the frame edge shifts the window, so its box can
                # poke a little outside. The label must describe the VISIBLE extent, since a model
                # can only predict inside the image and an unclipped ground truth would penalise a
                # correct prediction at IoU.
                bx0 = max((cx - w / 2 - ix0) / iside, 0.0)
                by0 = max((cy - h / 2 - iy0) / iside, 0.0)
                bx1 = min((cx + w / 2 - ix0) / iside, 1.0)
                by1 = min((cy + h / 2 - iy0) / iside, 1.0)
                nx, ny = (bx0 + bx1) / 2, (by0 + by1) / 2
                nw, nh = bx1 - bx0, by1 - by0
                if not (0 < nx < 1 and 0 < ny < 1 and 0 < nw <= 1 and 0 < nh <= 1):
                    continue
                stem = f"waymo_{kept:05d}"   # kept is a running index, so resume never collides
                crop.save(out / "images" / f"{stem}.jpg", quality=95)
                (out / "labels" / f"{stem}.txt").write_text(
                    f"0 {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}\n")
                # source geometry, so the size gate can be evaluated AFTER the fact against
                # clean detection rather than assumed before it
                tod, loc, wea = stats.get(seg, ("", "", ""))
                man.write(f"{stem},{seg},{min(w,h):.1f},{max(w,h):.1f},"
                          f"{(a.size or 448)/(a.context*max(w,h)):.3f},{tod},{loc},{wea},"
                          f"{a.split}\n"); man.flush()
                hashes.append(hsh)
                kept += 1
                took += 1
            del img
        finally:
            if fetched and not a.keep_raw:
                fi.unlink(missing_ok=True)          # one shard on disk at a time

        el = time.time() - t0
        print(f"  [{si:3d}/{len(segs)}] {seg[:30]:32s} +{took}  total {kept}/{a.n}  "
              f"({el/60:.1f} min)", flush=True)

    print(f"\nwrote {kept} images to {out.relative_to(ROOT)}")
    if skipped_tod:
        print(f"  skipped {skipped_tod} segment(s) by time_of_day "
              f"{a.exclude_time_of_day}")
    print(f"  rejected: {rej['small']} under min-side, {rej['multi']} second human in window, "
          f"{rej['edge']} window did not fit, {rej['dup']} near-duplicate crop, "
          f"{rej['decode']} undecodable")
    print(f"  raw kept on disk: {sum(f.stat().st_size for f in img_dir.glob('*.parquet'))/1e9:.1f} GB"
          if img_dir.exists() else "")


if __name__ == "__main__":
    main()
