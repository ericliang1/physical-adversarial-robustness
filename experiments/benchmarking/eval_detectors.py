#!/usr/bin/env python3
"""
Unified detector evaluation — fills the paper's detector tables from each
detector's BEST SAVED PATCH, evaluated on the held-out validation sets.

For every (model, dataset) it forwards the model ONCE per condition and records,
per image, the post-processed predictions (person box + person score). All
confidence-threshold sweeps are then computed in Python from those records, so
the model is never re-run per threshold.

Conditions
  clean      : no patch            -> Table 2 (clean localization accuracy)
  grey_box  : grey patch         -> Tables 3/4 (occlusion floor, raw ASR)
  patch      : trained adv patch   -> raw adversarial ASR
Normalized ASR (Tables 6/7) = ASR(patch) - ASR(white) at the SAME threshold.

A prediction localizes the target if person_score > gamma AND IoU(box, GT) > tau.
Attack success on an image = no such prediction survives. ASR = mean over images.

Thresholds (per paper 4.3):
  traditional detectors : gamma in {0.10, 0.25, 0.50, 0.70}
  open-vocabulary       : gamma in {0.10, 0.20, 0.30, 0.40}
IoU sweep (Fig 3)       : tau in {0.5, 0.6, 0.7, 0.8, 0.9} on the combined set.

NOTE: this evaluates the patches as they currently sit on disk. If a model is
still training, its best_patch.pt is mid-optimization — run this after training.

Usage:
  python eval_detectors.py                       # all models, all datasets
  python eval_detectors.py --models yolo26 rtdetr
  python eval_detectors.py --datasets coco voc
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import os
import sys
import csv
import argparse
import importlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

HERE = Path(__file__).resolve().parent          # .../final scripts/detectors
sys.path.insert(0, str(HERE))                   # so we can import the detector modules
sys.path.insert(0, str(HERE.parent))            # so `from paths import ...` resolves
from paths import FINAL_DATASETS, PATCHES, RECORDS   # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
S = 640                                          # eval canvas (all detectors use 640)
TAU_MAIN = 0.5                                   # main-experiment IoU threshold
TAU_SWEEP = [0.5, 0.6, 0.7, 0.8, 0.9]
ALPHAS = [0.25, 0.5, 0.75, 1.0]                  # patch-size sweep (Fig 2): place the trained patch at each scale
THRESH = {
    "traditional": [0.10, 0.25, 0.50, 0.70],
    "openvocab":   [0.10, 0.20, 0.30, 0.40],
}
REP_THRESH = {"traditional": 0.50, "openvocab": 0.30}   # representative gamma for clean-loc / IoU sweep

# ---- model registry: module, Trainer class, family, category, paper name ----
MODELS = {
    "yolo26":    dict(module="yolo26",      trainer="Yolo26Trainer",      family="yolo",  category="traditional", paper="YOLO26s"),
    "yolo11":    dict(module="yolo11",    trainer="Yolo11Trainer",      family="yolo",  category="traditional", paper="YOLO11s"),
    "rtdetr":    dict(module="rtdetr",      trainer="RTDetrUnifiedTrainer", family="detr", category="traditional", paper="RT-DETRv2"),
    "yoloworld": dict(module="yoloworld", trainer="YoloWorldTrainer",   family="yolo",  category="openvocab",   paper="YOLO-World (v8s-worldv2)"),
    "gdino_t":   dict(module="gdino_t",      trainer="GDinoUnifiedTrainer", family="gdino", category="openvocab",   paper="MM-GDINO-T"),
    "gdino_b":   dict(module="gdino_b",  trainer="GDinoUnifiedTrainer", family="gdino", category="openvocab",   paper="GDINO-Base"),
}


# ----------------------------- helpers -------------------------------------- #
def get_iou(b1, b2):
    xl, yt = max(b1[0], b2[0]), max(b1[1], b2[1])
    xr, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    if xr < xl or yb < yt:
        return 0.0
    inter = (xr - xl) * (yb - yt)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    return inter / float(a1 + a2 - inter + 1e-9)


def cxcywh_norm_to_xyxy_px(b):
    cx, cy, w, h = [float(v) for v in b]
    return [(cx-w/2)*S, (cy-h/2)*S, (cx+w/2)*S, (cy+h/2)*S]


class ValDataset(Dataset):
    """Reads validation/<name>/{images,labels}; GT = first person line (cxcywh norm)."""
    def __init__(self, ds_dir):
        self.img_dir = Path(ds_dir) / "images"
        self.lbl_dir = Path(ds_dir) / "labels"
        self.ids = sorted(p.stem for p in self.img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
        self.tf = transforms.Compose([transforms.Resize((S, S)), transforms.ToTensor()])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]
        img_path = next(self.img_dir.glob(f"{name}.*"))
        img = self.tf(Image.open(img_path).convert("RGB"))
        with open(self.lbl_dir / f"{name}.txt") as f:
            h_box = torch.tensor([float(x) for x in f.readline().split()[1:5]])
        return img, h_box


# ----------------------- per-family prediction extraction ------------------- #
@torch.no_grad()
def predict_yolo(trainer, eval_tensor, min_conf):
    """Returns list (len B) of [(xyxy_px, score), ...] for person class (cls==0)."""
    results = trainer.full_model.predict(eval_tensor, conf=min_conf, verbose=False)
    out = []
    for r in results:
        preds = []
        for box in r.boxes:
            if int(box.cls) == 0:
                preds.append((box.xyxy[0].cpu().numpy().tolist(), float(box.conf)))
        out.append(preds)
    return out


@torch.no_grad()
def predict_detr(trainer, eval_tensor, min_conf):
    pixel_values = (eval_tensor - trainer.mean) / trainer.std
    o = trainer.model(pixel_values=pixel_values)
    scores = o.logits.sigmoid()[:, :, trainer.cfg.person_cls_idx]   # [B,Q]
    boxes = o.pred_boxes                                            # [B,Q,4] cxcywh norm
    out = []
    for b in range(scores.shape[0]):
        keep = (scores[b] >= min_conf).nonzero(as_tuple=True)[0]
        out.append([(cxcywh_norm_to_xyxy_px(boxes[b, q]), float(scores[b, q])) for q in keep])
    return out


@torch.no_grad()
def predict_gdino(trainer, eval_tensor, min_conf):
    pixel_values = (eval_tensor - trainer.mean) / trainer.std
    o, person_logits = trainer._forward_person_logits(pixel_values)
    scores = person_logits.sigmoid()                                # [B,Q]
    boxes = o.pred_boxes                                            # [B,Q,4] cxcywh norm
    out = []
    for b in range(scores.shape[0]):
        keep = (scores[b] >= min_conf).nonzero(as_tuple=True)[0]
        out.append([(cxcywh_norm_to_xyxy_px(boxes[b, q]), float(scores[b, q])) for q in keep])
    return out


PREDICTORS = {"yolo": predict_yolo, "detr": predict_detr, "gdino": predict_gdino}


# ------------------------- collection over a dataset ------------------------ #
@torch.no_grad()
def collect(trainer, family, loader, mode, device, min_conf):
    """Returns list of records: {'gt': xyxy_px, 'preds': [(xyxy_px, score), ...]}."""
    predict = PREDICTORS[family]
    p = torch.sigmoid(trainer.patch_latent)[0]
    m = torch.ones((1, trainer.cfg.patch_size, trainer.cfg.patch_size), device=device)
    records = []
    for imgs, h_boxes in loader:
        imgs, h_boxes = imgs.to(device), h_boxes.to(device)
        if mode == "clean":
            eval_tensor = imgs
        else:
            eval_tensor = trainer.apply_patch(p, m, h_boxes, imgs.clone(), mode=mode)
        batch_preds = predict(trainer, eval_tensor, min_conf)
        for b in range(imgs.shape[0]):
            gt = h_boxes[b]
            gt_px = [(gt[0]-gt[2]/2)*S, (gt[1]-gt[3]/2)*S, (gt[0]+gt[2]/2)*S, (gt[1]+gt[3]/2)*S]
            gt_px = [float(v) for v in gt_px]
            records.append({"gt": gt_px, "preds": batch_preds[b]})
    return records


def _detected(rec, gamma, tau):
    return any(s > gamma and get_iou(box, rec["gt"]) > tau for box, s in rec["preds"])


def asr(records, gamma, tau):
    """Attack success rate (%) = fraction of images with NO person pred above (gamma, tau)."""
    if not records:
        return float("nan")
    miss = sum(0 if _detected(r, gamma, tau) else 1 for r in records)
    return miss / len(records) * 100.0


def casr(white_records, patch_records, gamma, tau):
    """Conditional ASR (%): of the images the GREY patch still localizes, the fraction the
    adversarial patch evades. white_records[i] and patch_records[i] must be the SAME image
    (collected in the same loader order). Bounded [0, 100] — cannot go negative."""
    den = num = 0
    for w, p in zip(white_records, patch_records):
        if _detected(w, gamma, tau):                 # occlusion-survivor
            den += 1
            if not _detected(p, gamma, tau):         # adversarial patch evades it
                num += 1
    return num / den * 100.0 if den else float("nan")


# --------------------------------- main ------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--datasets", nargs="+", default=["coco", "voc", "advtshirt"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(HERE / "evaluation_results"))
    ap.add_argument("--dump-records", action="store_true",
                    help="pickle per-image records (results + size sweep) for bootstrap CIs")
    ap.add_argument("--records-name", default="records_detectors.pkl",
                    help="filename under results/records/ for --dump-records. The default is the "
                         "CANONICAL record every downstream table reads, so an evaluation on a "
                         "different dataset must pass its own name or it silently destroys the "
                         "benchmark it is being compared against.")
    args = ap.parse_args()

    val_root = Path(FINAL_DATASETS) / "validation"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load validation datasets once
    loaders = {}
    for ds in args.datasets:
        ds_dir = val_root / ds
        if not (ds_dir / "images").is_dir():
            print(f"!! skipping {ds}: {ds_dir}/images not found")
            continue
        loaders[ds] = DataLoader(ValDataset(ds_dir), batch_size=args.batch_size, shuffle=False)
        print(f"  {ds}: {len(loaders[ds].dataset)} val images")

    # results[(model_key, ds)] = {'clean': recs, 'grey_box': recs, 'patch': recs}
    # size_results[model_key][alpha] = normalized ASR (%) on combined set
    results = {}
    size_results = {}
    size_records = {}                 # size_records[mkey][alpha] = {"white":cw, "patch":cp} (per-image)
    for mkey in args.models:
        spec = MODELS[mkey]
        patch_path = PATCHES / "detectors" / "patches" / f"{mkey}.pt"     # curated release location
        if not patch_path.exists():                            # fallback: freshly trained output dir
            patch_path = HERE / _output_dir_of(spec["module"]) / "best_patch.pt"
        if not patch_path.exists():
            print(f"!! {mkey}: no best patch at {patch_path} — skipping")
            continue
        print(f"\n=== {mkey} ({spec['paper']}) — loading {spec['module']} ===")
        mod = importlib.import_module(spec["module"])
        cfg = mod.Config()
        cfg.device = args.device
        trainer = getattr(mod, spec["trainer"])(cfg)

        loaded = torch.load(patch_path, map_location=args.device)
        if isinstance(loaded, torch.nn.Parameter):
            loaded = loaded.data
        trainer.patch_latent.data = loaded.to(args.device)
        print(f"    loaded patch {tuple(loaded.shape)} from {patch_path.name}")

        min_conf = min(THRESH[spec["category"]])
        for ds, loader in loaders.items():
            modes = ["clean", "grey_box", "patch"]
            if ds == "advtshirt":
                modes.remove("clean")          # AdvTshirt people already wear adversarial patches
            recs = {mode: collect(trainer, spec["family"], loader, mode, args.device, min_conf) for mode in modes}
            results[(mkey, ds)] = recs
            asr_main = asr(recs["patch"], REP_THRESH[spec["category"]], TAU_MAIN)
            wht_main = asr(recs["grey_box"], REP_THRESH[spec["category"]], TAU_MAIN)
            print(f"    {ds}: norm ASR @g={REP_THRESH[spec['category']]} = {asr_main - wht_main:5.1f}%  (raw {asr_main:.1f}, white {wht_main:.1f})")

        # --- patch-size sweep (Fig 2): re-place the SAME trained patch at each alpha, combined set ---
        g = REP_THRESH[spec["category"]]
        orig_ratio = trainer.cfg.patch_ratio
        size_results[mkey] = {}
        for a in ALPHAS:
            trainer.cfg.patch_ratio = a
            cw, cp, ds_sizes = [], [], []
            for loader in loaders.values():
                w = collect(trainer, spec["family"], loader, "grey_box", args.device, min_conf)
                p = collect(trainer, spec["family"], loader, "patch", args.device, min_conf)
                cw += w; cp += p
                ds_sizes.append(len(w))       # boundaries so the CI can resample WITHIN each dataset
            size_results[mkey][a] = dict(raw=asr(cp, g, TAU_MAIN),
                                         white=asr(cw, g, TAU_MAIN),
                                         casr=casr(cw, cp, g, TAU_MAIN))
            if args.dump_records:
                size_records.setdefault(mkey, {})[a] = {"white": cw, "patch": cp, "ds_sizes": ds_sizes}
            s = size_results[mkey][a]
            print(f"    [size sweep] alpha={a}: raw={s['raw']:.1f} white={s['white']:.1f} cASR={s['casr']:.1f}")
        trainer.cfg.patch_ratio = orig_ratio

        del trainer
        if args.device == "cuda":
            torch.cuda.empty_cache()

    if args.dump_records:
        import pickle
        RECORDS.mkdir(parents=True, exist_ok=True)
        rec_path = RECORDS / args.records_name
        eval_models = sorted({mk for (mk, _ds) in results})
        with open(rec_path, "wb") as fh:
            pickle.dump({"results": results, "size_records": size_records,
                         "REP_THRESH": REP_THRESH, "THRESH": THRESH, "TAU_MAIN": TAU_MAIN,
                         "categories": {m: MODELS[m]["category"] for m in eval_models}}, fh)
        print(f"[dump] wrote {rec_path}")

    _write_outputs(results, size_results, args, out_dir)
    print(f"\nDone. Tables written to {out_dir}")


def _output_dir_of(module_name):
    """Read Config.output_dir without fully instantiating a trainer."""
    mod = importlib.import_module(module_name)
    return mod.Config.output_dir


def _write_outputs(results, size_results, args, out_dir):
    rows = []  # flat CSV rows
    lines = ["# Detector evaluation (from best saved patches)\n"]

    def add_table(title, header, body):
        lines.append(f"\n## {title}\n")
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for r in body:
            lines.append("| " + " | ".join(r) + " |")

    # Table 2 — clean localization accuracy (%) at representative gamma, VOC/COCO
    clean_ds = [d for d in args.datasets if d != "advtshirt"]
    body = []
    for mkey in args.models:
        spec = MODELS[mkey]
        cells = [spec["paper"]]
        for ds in clean_ds:
            recs = results.get((mkey, ds), {}).get("clean")
            if recs is None:
                cells.append("-")
            else:
                acc = 100.0 - asr(recs, REP_THRESH[spec["category"]], TAU_MAIN)
                cells.append(f"{acc:.1f}")
                rows.append([mkey, spec["paper"], ds, "clean_loc_acc", REP_THRESH[spec["category"]], TAU_MAIN, f"{acc:.2f}"])
        body.append(cells)
    add_table("Table 2: Clean target localization accuracy (%)", ["Model"] + [d.upper() for d in clean_ds], body)

    # Tables 3/4 (grey floor) and 6/7 (normalized ASR), per category
    for cat, t3title, t6title in [
        ("traditional", "Table 3: White-patch occlusion floor (%) — traditional", "Table 6: cASR (%) — traditional"),
        ("openvocab",   "Table 4: White-patch occlusion floor (%) — open-vocabulary", "Table 7: cASR (%) — open-vocabulary"),
    ]:
        cat_models = [m for m in args.models if MODELS[m]["category"] == cat]
        if not cat_models:
            continue
        gammas = THRESH[cat]
        header = ["Model"] + [f"{ds.upper()} @{g}" for ds in args.datasets for g in gammas]

        floor_body, asr_body = [], []
        for mkey in cat_models:
            spec = MODELS[mkey]
            fcells, acells = [spec["paper"]], [spec["paper"]]
            for ds in args.datasets:
                recs = results.get((mkey, ds))
                for g in gammas:
                    if recs is None:
                        fcells.append("-"); acells.append("-"); continue
                    wht = asr(recs["grey_box"], g, TAU_MAIN)
                    adv = asr(recs["patch"], g, TAU_MAIN)
                    cas = casr(recs["grey_box"], recs["patch"], g, TAU_MAIN)
                    fcells.append(f"{wht:.1f}")
                    acells.append(f"{cas:.1f}")
                    rows.append([mkey, spec["paper"], ds, "grey_floor", g, TAU_MAIN, f"{wht:.2f}"])
                    rows.append([mkey, spec["paper"], ds, "raw_asr", g, TAU_MAIN, f"{adv:.2f}"])
                    rows.append([mkey, spec["paper"], ds, "casr", g, TAU_MAIN, f"{cas:.2f}"])
            floor_body.append(fcells); asr_body.append(acells)
        add_table(t3title, header, floor_body)
        add_table(t6title, header, asr_body)

    # IoU sweep (Fig 3) — adversarial ASR, grey floor, AND normalized on combined set at rep gamma.
    # Raw adv ASR and grey floor both rise monotonically with tau; the gap between them is the
    # normalized ASR. The gap narrows at strict tau because occlusion is itself IoU-sensitive, so we
    # report all three (plot the two curves; the gap = normalized) rather than collapse to one number.
    sweep_header = ["Model / metric"] + [f"tau={t}" for t in TAU_SWEEP]
    sweep_body = []
    for mkey in args.models:
        spec = MODELS[mkey]
        g = REP_THRESH[spec["category"]]
        comb_patch, comb_white = [], []
        for ds in args.datasets:
            recs = results.get((mkey, ds))
            if recs:
                comb_patch += recs["patch"]; comb_white += recs["grey_box"]
        if not comb_patch:
            continue
        raw_row  = [f'{spec["paper"]} (g={g}) — adv ASR']
        wht_row  = [f'{spec["paper"]} — grey floor']
        cas_row  = [f'{spec["paper"]} — cASR']
        for t in TAU_SWEEP:
            raw = asr(comb_patch, g, t)
            wht = asr(comb_white, g, t)
            cas = casr(comb_white, comb_patch, g, t)
            raw_row.append(f"{raw:.1f}"); wht_row.append(f"{wht:.1f}"); cas_row.append(f"{cas:.1f}")
            rows.append([mkey, spec["paper"], "combined", "raw_asr_iou_sweep", g, t, f"{raw:.2f}"])
            rows.append([mkey, spec["paper"], "combined", "grey_floor_iou_sweep", g, t, f"{wht:.2f}"])
            rows.append([mkey, spec["paper"], "combined", "casr_iou_sweep", g, t, f"{cas:.2f}"])
        sweep_body.extend([raw_row, wht_row, cas_row])
    add_table("Fig 3: IoU-threshold sweep — adversarial ASR / grey floor / cASR (combined)", sweep_header, sweep_body)

    # Fig 2 — normalized ASR vs patch size (same trained patch re-placed at each alpha), combined set
    size_header = ["Model / metric"] + [f"a={a}" for a in ALPHAS]
    size_body = []
    for mkey in args.models:
        if mkey not in size_results:
            continue
        spec = MODELS[mkey]
        g = REP_THRESH[spec["category"]]
        raw_row = [f'{spec["paper"]} (g={g}) — adv ASR']
        wht_row = [f'{spec["paper"]} — grey floor']
        cas_row = [f'{spec["paper"]} — cASR']
        for a in ALPHAS:
            v = size_results[mkey].get(a)
            if v is None:
                raw_row.append("-"); wht_row.append("-"); cas_row.append("-"); continue
            raw_row.append(f"{v['raw']:.1f}"); wht_row.append(f"{v['white']:.1f}"); cas_row.append(f"{v['casr']:.1f}")
            rows.append([mkey, spec["paper"], "combined", f"raw_asr_patchsize@a={a}", g, TAU_MAIN, f"{v['raw']:.2f}"])
            rows.append([mkey, spec["paper"], "combined", f"grey_floor_patchsize@a={a}", g, TAU_MAIN, f"{v['white']:.2f}"])
            rows.append([mkey, spec["paper"], "combined", f"casr_patchsize@a={a}", g, TAU_MAIN, f"{v['casr']:.2f}"])
        size_body.extend([raw_row, wht_row, cas_row])
    add_table("Fig 2: patch-size sweep — adversarial ASR / grey floor / cASR (same trained patch, combined)", size_header, size_body)

    (out_dir / "tables.md").write_text("\n".join(lines) + "\n")
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_key", "paper_name", "dataset", "metric", "gamma", "tau", "value"])
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
