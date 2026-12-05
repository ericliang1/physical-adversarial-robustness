#!/usr/bin/env python3
"""Build a single-pedestrian split from the Waymo Open Dataset v2 (Parquet), in this project's layout.

WHY v2 AND NOT v1. The v1 release is TFRecord + protobuf and needs `waymo-open-dataset-tf-*`, which
pins a TensorFlow build that collides with the torch in this venv. v2 ships Parquet, so the whole
thing reads with pyarrow and decodes with PIL -- no TensorFlow, no protobuf, no dependency conflict.

WHY IMAGES ARE CROPPED. Every measurement in this project conditions on ONE person occupying a usable
fraction of the frame: the patch side is `patch_ratio * min(box_w, box_h)`, so a 40 px-wide pedestrian
in a 1920x1280 frame yields a ~20 px patch -- at or below the encoder patch size of the VLMs, which
makes the attack degenerate rather than weak. Waymo frames are wide scenes with many small, distant
pedestrians, so a full-frame resize would produce a split the pipeline cannot measure. This script
therefore crops a square context window around the target and resizes it to `--size`.

That crop is a real departure from the COCO/VOC splits and must be reported as one: these are
pedestrian crops from driving scenes, not driving scenes. `--context` controls how much surrounding
scene is retained (default 2.5x the person's longer side).

EXCLUSIVITY. A frame is kept only if the crop window contains exactly ONE pedestrian box above the
area threshold and no OTHER pedestrian box of any size intersects the window. Cropping around one
person and silently including a second would break the single-target assumption the readout rests on.

Usage:
  python data/make_waymo_split.py --raw data/waymo_raw --out data/waymo --n 500
  python data/make_waymo_split.py --raw data/waymo_raw --inspect      # print the parquet schema
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

PEDESTRIAN = 2               # Waymo camera-box object type: 1=VEHICLE 2=PEDESTRIAN 3=SIGN 4=CYCLIST
KEYS = ["key.segment_context_name", "key.frame_timestamp_micros", "key.camera_name"]


def find_col(cols, *frags, required=True):
    """Locate a column by substring, so the script survives v2's bracketed component names."""
    for c in cols:
        low = c.lower()
        if all(f.lower() in low for f in frags):
            return c
    if required:
        raise SystemExit(f"no column matching {frags} in:\n  " + "\n  ".join(cols))
    return None


def shard_pairs(raw):
    """[(segment, image_parquet, box_parquet)] — paired by segment name, never concatenated.

    A camera_image shard is ~350 MB of JPEG bytes; loading all of them into one DataFrame costs
    several GB for no reason, since the join is per segment anyway. Processing shard by shard keeps
    peak memory at one segment and lets a partial download still produce a usable split.
    """
    raw = Path(raw)
    imgs = {f.stem: f for f in (raw / "camera_image").glob("*.parquet")}
    boxes = {f.stem: f for f in (raw / "camera_box").glob("*.parquet")}
    if not imgs:
        imgs = {f.stem: f for f in raw.glob("*camera_image*.parquet")}
    if not boxes:
        boxes = {f.stem: f for f in raw.glob("*camera_box*.parquet")}
    both = sorted(set(imgs) & set(boxes))
    if not both:
        raise SystemExit(f"no segment has BOTH camera_image and camera_box under {raw}\n"
                         f"  image shards: {len(imgs)}   box shards: {len(boxes)}")
    return [(seg, imgs[seg], boxes[seg]) for seg in both]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/waymo_raw")
    ap.add_argument("--out", default="data/waymo")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--context", type=float, default=2.5,
                    help="crop side as a multiple of the person's longer dimension")
    ap.add_argument("--min-side", type=int, default=80,
                    help="reject targets whose shorter side is under this many source pixels")
    ap.add_argument("--per-object", type=int, default=1,
                    help="images kept per tracked pedestrian (key.camera_object_id). A 20 s segment "
                         "is ~200 frames of the SAME few people, so frame-level sampling yields "
                         "near-duplicates. 1 = one image per distinct person, the frame where the "
                         "box is largest. Set 0 for every qualifying frame.")
    ap.add_argument("--per-segment", type=int, default=0,
                    help="additional cap on images from any one segment (0 = no cap)")
    ap.add_argument("--inspect", action="store_true", help="print schemas and exit")
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from PIL import Image

    pairs = shard_pairs(a.raw)
    print(f"{len(pairs)} segment(s) with both components")

    if a.inspect:
        seg, fi, fb = pairs[0]
        print(f"\ncamera_box columns ({seg}):")
        for c in pq.read_schema(fb).names:
            print("   ", c)
        print("\ncamera_image columns:")
        for c in pq.read_schema(fi).names:
            print("   ", c)
        return

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    kept = 0
    rej = dict(small=0, multi=0, edge=0, nobox=0, decode=0)
    for seg, fi, fb in pairs:
        if kept >= a.n:
            break
        box = pq.read_table(fb).to_pandas()
        c_type = find_col(box.columns, "]", "type")
        c_cx, c_cy = find_col(box.columns, "center.x"), find_col(box.columns, "center.y")
        c_sx, c_sy = find_col(box.columns, "size.x"), find_col(box.columns, "size.y")
        c_oid = find_col(box.columns, "object_id", required=False)
        keys = [k for k in KEYS if k in box.columns]

        peds = box[box[c_type] == PEDESTRIAN]
        if not len(peds):
            continue

        # Choose WHICH FRAMES to open before decoding anything. A tracked pedestrian appears in up
        # to ~200 consecutive frames; taking them all fills the split with the same person over and
        # over. Keep the frame where each track's box is largest -- the cleanest view of that person
        # -- and cap at --per-object images per track.
        want = None
        if a.per_object and c_oid in peds.columns:
            sized = peds.assign(_ms=peds[[c_sx, c_sy]].min(axis=1))
            sized = sized[sized._ms >= a.min_side]
            best = (sized.sort_values("_ms", ascending=False)
                         .groupby(c_oid, sort=False).head(a.per_object))
            want = set(map(tuple, best[keys].itertuples(index=False, name=None)))
            print(f"  {seg[:34]:36s} {peds[c_oid].nunique():4d} tracks, "
                  f"{len(best):4d} kept-frame(s)", flush=True)
            if not want:
                continue

        by_frame = {k: g for k, g in peds.groupby(keys, sort=False)}

        img = pq.read_table(fi).to_pandas()
        c_img = find_col(img.columns, "]", "image")
        took = 0
        for _, row in img.iterrows():
            if kept >= a.n or (a.per_segment and took >= a.per_segment):
                break
            k = tuple(row[c] for c in keys)
            if want is not None and k not in want:
                continue
            g = by_frame.get(k)
            if g is None or not len(g):
                continue

            # largest pedestrian is the candidate; every other one must stay OUT of the window
            g = g.assign(_a=g[c_sx] * g[c_sy]).sort_values("_a", ascending=False)
            tgt = g.iloc[0]
            w, h = float(tgt[c_sx]), float(tgt[c_sy])
            if min(w, h) < a.min_side:
                rej["small"] += 1
                continue
            try:
                im = Image.open(io.BytesIO(row[c_img])).convert("RGB")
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
            for _, o in g.iloc[1:].iterrows():        # any OTHER pedestrian touching the window
                ox0, oy0 = float(o[c_cx]) - float(o[c_sx]) / 2, float(o[c_cy]) - float(o[c_sy]) / 2
                ox1, oy1 = ox0 + float(o[c_sx]), oy0 + float(o[c_sy])
                if ox1 > x0 and ox0 < x1 and oy1 > y0 and oy0 < y1:
                    clash = True
                    break
            if clash:
                rej["multi"] += 1
                continue

            crop = im.crop((int(x0), int(y0), int(x1), int(y1))).resize((a.size, a.size),
                                                                        Image.BICUBIC)
            nx, ny = (cx - x0) / side, (cy - y0) / side
            nw, nh = w / side, h / side
            if not (0 < nx < 1 and 0 < ny < 1 and 0 < nw <= 1 and 0 < nh <= 1):
                continue
            stem = f"waymo_{kept:05d}"
            crop.save(out / "images" / f"{stem}.jpg", quality=95)
            (out / "labels" / f"{stem}.txt").write_text(
                f"0 {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}\n")
            kept += 1
            took += 1
        print(f"  {seg[:34]:36s} +{took:4d} written  (total {kept}/{a.n})", flush=True)
        del img, box

    print(f"\nwrote {kept} images to {out}")
    print(f"  rejected: {rej['small']} under min-side {a.min_side}px, {rej['multi']} "
          f"multi-pedestrian window, {rej['edge']} window did not fit, {rej['decode']} undecodable")
    if kept < a.n:
        print(f"  !! short of --n {a.n}: download more segments, or lower --min-side / --context")


if __name__ == "__main__":
    main()
