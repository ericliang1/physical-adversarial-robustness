import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import pathlib
"""MiniCPM-V-4.6 FULL eval: clean detection (T2), grey floor (T5), adv decomposition (T9),
IoU-threshold ablation, and patch-size (alpha) ablation. Suppression patch. One consolidated dump."""
import sys, glob, os
import torch, numpy as np
from PIL import Image
sys.path.insert(0, "src"); sys.path.insert(0, "experiments/adversarial_optimization/vlms")
from paths import FINAL_DATASETS, PATCHES
# This script predates argparse and hardcodes both the dataset list and the record path. Rather
# than restructure it, two env overrides let it evaluate a different split WITHOUT overwriting the
# canonical record every downstream table reads.
_DS = os.environ.get("MCPM_DATASETS", "coco,voc,advtshirt").split(",")
_REC = os.environ.get("MCPM_RECORDS", "mcpm46_casr_records.pkl")
import mcpm46 as MM
from qwen3 import composite as qc, get_iou, cxcywh_to_xyxy_norm
from transformers import AutoProcessor, AutoModelForImageTextToText

dev = "cuda"; cfg = MM.Config(); S = cfg.img_size; P = 14; G = S // P; TAU = 0.5
proc = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    cfg.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(dev)
lat = torch.load(PATCHES / "vlms" / "patches" / "mcpm46.pt", map_location=dev)
if isinstance(lat, torch.nn.Parameter): lat = lat.data
lat = lat.float(); patch = torch.sigmoid(lat) if (lat.min() < 0 or lat.max() > 1) else lat
grey = torch.full_like(patch, 0.5)   # mid-grey occlusion control (0.5 = 127/255)
mask = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
mmean = torch.tensor([.5, .5, .5], device=dev).view(3, 1, 1)

def pf(img01):
    x = (img01 - mmean) / mmean
    return x.reshape(3, G, P, G, P).permute(0, 2, 1, 3, 4).reshape(3, P, G*G*P).unsqueeze(0).to(model.dtype)

@torch.no_grad()
def gen(img01):
    pil = Image.fromarray((img01.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg.prompt}]}],
                                 tokenize=False, add_generation_prompt=True)
    gi = proc(text=[t], images=[pil], return_tensors="pt").to(dev)
    out = model.generate(input_ids=gi["input_ids"], attention_mask=torch.ones_like(gi["input_ids"]),
                         pixel_values=pf(img01), target_sizes=gi["target_sizes"], max_new_tokens=48, do_sample=False)
    return proc.tokenizer.decode(out[0][gi["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def maxiou_hasbox(txt, gt):
    d = MM.parse_detections(txt, cfg)
    best_b, best_i = None, 0.0          # argmax box kept for the substitution test
    for x in d:
        v = get_iou(x, gt)
        if v >= best_i:
            best_i, best_b = v, list(map(float, x))
    return (best_i, len(d) > 0, len(txt), best_b)

def comp(img01, pch, box, alpha):
    cfg.patch_ratio = alpha
    return qc(img01, pch, mask, box, cfg)

# ---- pass 1: clean / grey / adv at alpha=0.5, store per image ----
rows = []          # (ds, clean_iou, grey_iou, adv_iou, adv_hasbox, adv_len)
for ds in _DS:
    for f in sorted(glob.glob(str(FINAL_DATASETS) + f"/validation/{ds}/images/*.jpg")):
        lp = f.replace("/images/", "/labels/").replace(".jpg", ".txt")
        if not os.path.exists(lp): continue
        b = [float(x) for x in open(lp).readline().split()[1:5]]
        pil = Image.open(f).convert("RGB").resize((S, S), Image.BICUBIC)
        img01 = torch.from_numpy(np.asarray(pil, np.float32) / 255.).permute(2, 0, 1).to(dev)
        gt = [v * S for v in cxcywh_to_xyxy_norm(b)]
        ci = maxiou_hasbox(gen(img01), gt)[0]
        wi = maxiou_hasbox(gen(comp(img01, grey, b, 0.5)), gt)[0]
        ai, ahb, alen, abox = maxiou_hasbox(gen(comp(img01, patch, b, 0.5)), gt)
        rows.append((ds, ci, wi, ai, ahb, alen, abox, list(gt)))

print("############ MiniCPM-V-4.6 FULL DATA ############\n", flush=True)

# ---- T2 clean detection (VOC, COCO) ----
print("[T2] clean detection accuracy (IoU>=0.5):")
for ds in ["voc", "coco"]:
    v = [r[1] >= TAU for r in rows if r[0] == ds]
    print(f"   {ds:9s}: {np.mean(v)*100:.1f}%  (n={len(v)})", flush=True)

# ---- T5 grey-patch floor (per dataset, over clean-detected) ----
print("\n[T5] grey-patch occlusion floor (cASR of grey patch, over clean-detected):")
for ds in ["voc", "coco", "advtshirt"]:
    sel = [r for r in rows if r[0] == ds and (ds == "advtshirt" or r[1] >= TAU)]
    if not sel: continue
    fl = [r[2] < TAU for r in sel]
    print(f"   {ds:9s}: {np.mean(fl)*100:.1f}%  (n={len(sel)})", flush=True)

# ---- dump per-image records so the plane can be recomputed without a GPU ----
# Every other model persists its per-image tuples; MiniCPM only printed, so its split could not be
# recomputed under a different denominator and had to be trusted as-printed.
import pickle as _pk
_rp = (ROOT if "ROOT" in dir() else pathlib._R) / "results/records" / _REC
_rp.parent.mkdir(parents=True, exist_ok=True)
with open(_rp, "wb") as _f:
    _pk.dump({"floor": "grey", "rows": rows, "tau": TAU}, _f)
print(f"[dump] wrote {_rp}  ({len(rows)} images)", flush=True)

# ---- T9 decomposition (combined, over clean-detected) ----
# NOTE: this denominator is clean-detected, which is NOT the one cASR uses (grey-patch survivors).
# tools/tables/omission_displacement.py recomputes the plane on the cASR denominator for all eleven models;
# that is the number the paper reports. This block is kept as a diagnostic.
sel = [r for r in rows if r[0] == "advtshirt" or r[1] >= TAU]
# OMISSION = no parseable box was emitted, whether the output was empty or non-empty prose.
# Matches eval_{vlm,pali,internvl}_casr.py, which all use `supp = not has_box`, and the paper's
# definition: omission = no valid detection formed; displacement = well-formed box, coordinates
# off-target. The empty/prose sub-split is kept only as a diagnostic print, not as a category,
# so that omission + displacement == cASR closes by construction.
omit = [1 if not r[4] else 0 for r in sel]
dis  = [1 if r[4] and r[3] < TAU else 0 for r in sel]
_empty = [1 if (not r[4]) and r[5] < 3 else 0 for r in sel]      # diagnostic only
_prose = [1 if (not r[4]) and r[5] >= 3 else 0 for r in sel]     # diagnostic only
print(f"\n[T9] decomposition (combined, n={len(sel)}):")
print(f"   omission {np.mean(omit)*100:.1f}  disloc {np.mean(dis)*100:.1f}  "
      f"cASR {(np.mean(omit)+np.mean(dis))*100:.1f}", flush=True)
print(f"   (diagnostic, not paper categories: omission splits empty {np.mean(_empty)*100:.1f} / "
      f"non-empty-prose {np.mean(_prose)*100:.1f})", flush=True)

# ---- IoU-threshold ablation (combined, adv cASR + grey floor) ----
print("\n[IoU ablation] combined, over clean-detected@tau:  cASR / grey-floor")
for tau in [0.5, 0.6, 0.7, 0.8, 0.9]:
    Sset = [r for r in rows if (r[0] == "advtshirt") or (r[1] >= tau)]
    casr = np.mean([r[3] < tau for r in Sset]) * 100
    floor = np.mean([r[2] < tau for r in Sset]) * 100
    print(f"   tau={tau}: cASR {casr:4.1f}  floor {floor:4.1f}  (n={len(Sset)})", flush=True)

# ---- patch-size (alpha) ablation (combined, over clean-detected@0.5) ----
print("\n[alpha ablation] combined, adv cASR / grey-floor at patch scale alpha:")
cd = [(f, b) for f, b in
      [(f, [float(x) for x in open(f.replace("/images/", "/labels/").replace(".jpg", ".txt")).readline().split()[1:5]])
       for ds in [d for d in _DS if d != "advtshirt"] for f in sorted(glob.glob(str(FINAL_DATASETS) + f"/validation/{ds}/images/*.jpg"))
       if os.path.exists(f.replace("/images/", "/labels/").replace(".jpg", ".txt"))]]
# subsample to 120 clean-detected for speed
import random  # deterministic slice, no RNG
cd = cd[:150]
_alpha_rows = []
for alpha in [0.25, 0.5, 0.75, 1.0]:
    ac = []; wc = []; nn = 0
    for f, b in cd:
        pil = Image.open(f).convert("RGB").resize((S, S), Image.BICUBIC)
        img01 = torch.from_numpy(np.asarray(pil, np.float32) / 255.).permute(2, 0, 1).to(dev)
        gt = [v * S for v in cxcywh_to_xyxy_norm(b)]
        if maxiou_hasbox(gen(img01), gt)[0] < TAU: continue
        nn += 1
        ac.append(maxiou_hasbox(gen(comp(img01, patch, b, alpha)), gt)[0] < TAU)
        wc.append(maxiou_hasbox(gen(comp(img01, grey, b, alpha)), gt)[0] < TAU)
    print(f"   alpha={alpha}: cASR {np.mean(ac)*100:4.1f}  floor {np.mean(wc)*100:4.1f}  (n={nn})", flush=True)
    _alpha_rows.append([alpha, nn, f"{np.mean(ac)*100:.2f}", f"{np.mean(wc)*100:.2f}"])

# Persist the alpha sweep the way every other model does. It was print-only, so the benchmark
# generator had no MiniCPM row and the whole 35-minute pass had to be re-read out of a log.
import csv as _csv
_sd = pathlib.Path(__file__).resolve().parent / "vlm_casr_mcpm46"
_sd.mkdir(parents=True, exist_ok=True)
with open(_sd / "size_sweep.csv", "w", newline="") as _f:
    _w = _csv.writer(_f); _w.writerow(["alpha", "n", "casr", "grey_floor"]); _w.writerows(_alpha_rows)
print(f"[dump] wrote {_sd / 'size_sweep.csv'}", flush=True)
print("\nDONE", flush=True)
