"""
Qwen3-VL — DIRECT Suppression Attack with EoT + TV + NPS  (AdvT-shirt)
======================================================================
Direct (presence/existence) attack, and the cross-family analog of the PaliGemma
DIRECT suppression attack.

PaliGemma direct: minimize P(first generated token is a <loc####> token).
Qwen has no location-token vocabulary — it emits JSON. Qwen3-VL wraps it in a ```json
fence and emits a single object, e.g.:
    ```json
    {"bbox_2d": [228, 80, 675, 999], "label": "person"}
    ```
The presence-decision analog is therefore the model's commitment to OPEN that detection
object — the "{" token. We teacher-force the model's OWN clean prefix up to (but not
including) that "{", then MINIMIZE log P(open-object) at the next position -> suppress the
decision to emit a box at all. This is the Qwen3 analog of minimizing the location-token
probability, and it tests whether the "presence robust / localization soft" decomposition
generalizes to the multi-layer-injection (DeepStack) model.

Because Qwen3's output format varies (code fence, whitespace, possibly a leading "["), the
forced prefix is extracted DYNAMICALLY per image from the model's own clean greedy output,
so the anchor lands exactly at the first "{" regardless of what precedes it. This handles
both the single-object and the list ("[{...}]") formats.

Each eval prints P(open) on img0 (the analog of your PaliGemma logP(loc) readout) so you can
watch whether the presence decision moves or stays pinned.

>>> VERIFY AT RUNTIME (printed):
  (A) patchify self-check max|diff| ~ 0. If not, the pixel layout differs -> fix qwen_patchify.
  (B) clean output + extracted prefix (decoded) + the open-token id at the anchor + open_ids.
      Confirm the anchor is the "{" that opens the bbox object. If the model emits NO "{"
      (a bare list or refusal), the prefix will be empty and a warning prints -> use mode="empty".
  (C) grid_thw (expect [[1,28,28]] at 448 with patch_size 16).

Modes:
  "direct"        -> suppress opening the detection object (presence suppression; default)
  "empty"         -> minimize CE toward an empty/no-detection target (presence fallback)
  "untargeted_gt" -> maximize CE of the GT box JSON (localization corruption)

Requirements: pip install "transformers>=4.57" torch torchvision pillow numpy ; huggingface-cli login
Run in the Qwen venv (transformers 4.57).
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))

import os, glob, re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
import warnings

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # final scripts/
from paths import UNIFIED_TRAIN
warnings.filterwarnings("ignore")


# ============================================================
# CONFIG
# ============================================================
class Config:
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    base_dir    = str(UNIFIED_TRAIN)
    model_id    = "Qwen/Qwen3-VL-2B-Instruct"
    out_dir     = "qwen3_direct_suppression_results"

    n_images    = None             # cap disabled: full unified_train is loaded
    img_size    = 448                 # multiple of 32 (16*28 grid) -> grid 28x28
    epochs      = int(os.environ.get("EPOCHS", "500"))        # MAX; early-stops on convergence
    patience = int(os.environ.get("PATIENCE", "100"))   # stop after N epochs w/o a new best
    # How often the full 1,399-image evaluation runs. It is a generation pass for a
    # VLM, so it costs far more than a training step and dominates long runs.
    eval_every  = int(os.environ.get("EVAL_EVERY", "10"))
    batch_size  = 8
    lr          = float(os.environ.get("LR", "0.01"))
    patch_size  = 160
    patch_ratio = 0.5

    prompt = ('Locate every person in the image and output the bounding box '
              'coordinates as JSON in the form {"bbox_2d": [x1, y1, x2, y2], "label": "person"}.')
    mode        = "direct"            # "direct" | "empty" | "untargeted_gt"
    empty_target= "[]"                # used only by mode="empty" (verify Qwen3's no-detection format)
    iou_thresh  = 0.5
    coord_mode  = "norm1000"          # Qwen3-VL uses [0,1000] normalized

    use_eot     = True
    max_angle   = 20
    max_br_jitter = 0.10
    tv_weight   = 0.01
    nps_weight  = 0.01
    palette = [
        [0.10588, 0.054902, 0.1098], [0.48235, 0.094118, 0.16863], [0.50196, 0.52549, 0.17647],
        [0.082353, 0.31765, 0.18431], [0.47843, 0.61176, 0.51765], [0.07451, 0.3098, 0.45882],
        [0.67843, 0.14902, 0.18039], [0.086275, 0.14118, 0.26275], [0.26667, 0.36863, 0.47843],
        [0.76078, 0.54118, 0.5451],  [0.73333, 0.49412, 0.27451], [0.25882, 0.35294, 0.18039],
        [0.47843, 0.22353, 0.36471], [0.27059, 0.086275, 0.11765], [0.7098, 0.32157, 0.2],
        [0.27451, 0.13725, 0.29412], [0.75294, 0.75686, 0.63137], [0.28627, 0.54902, 0.41176],
        [0.47451, 0.2902, 0.15294],  [0.74902, 0.70196, 0.28627], [0.098039, 0.42745, 0.44314],
        [0.50588, 0.65098, 0.65882], [0.12549, 0.42745, 0.23529], [0.4902, 0.58431, 0.33725],
        [0.26275, 0.49412, 0.26275], [0.07451, 0.14902, 0.12549], [0.090196, 0.20392, 0.36078],
        [0.68627, 0.15686, 0.30196], [0.30196, 0.5451, 0.57647],  [0.71765, 0.32941, 0.40784]
    ]


# ============================================================
# RESEARCH MODULES
# ============================================================
class TotalVariation(nn.Module):
    def forward(self, p):
        if p.dim() == 3: p = p.unsqueeze(0)
        return (torch.mean(torch.abs(p[:, :, :, :-1] - p[:, :, :, 1:])) +
                torch.mean(torch.abs(p[:, :, :-1, :] - p[:, :, 1:, :])))

class NPSCalculator(nn.Module):
    def __init__(self, palette):
        super().__init__()
        self.palette = nn.Parameter(torch.tensor(palette).view(-1, 3, 1, 1), requires_grad=False)
    def forward(self, patch):
        p = patch.unsqueeze(0)
        dist = torch.sum((p - self.palette) ** 2, dim=1)
        min_dist, _ = torch.min(dist, dim=0)
        return torch.mean(min_dist)


# ============================================================
# DIFFERENTIABLE QWEN PATCHIFY  (constants read from processor)
# ============================================================
def qwen_patchify(img01, mean, std, ps, ms, tps):
    C, H, W = img01.shape
    x = (img01 - mean.view(3, 1, 1)) / std.view(3, 1, 1)
    x = x.unsqueeze(0).repeat(tps, 1, 1, 1)
    gh, gw = H // ps, W // ps
    x = x.reshape(1, tps, C, gh // ms, ms, ps, gw // ms, ms, ps)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flat = x.reshape(gh * gw, C * tps * ps * ps)
    grid = torch.tensor([[1, gh, gw]], device=img01.device)
    return flat, grid


# ============================================================
# UTILITIES
# ============================================================
def get_iou(b1, b2):
    if b1 is None or b2 is None: return 0.0
    xl, yt = max(b1[0], b2[0]), max(b1[1], b2[1])
    xr, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    if xr < xl or yb < yt: return 0.0
    inter = (xr - xl) * (yb - yt)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1]); a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    return inter / float(a1 + a2 - inter + 1e-8)

def cxcywh_to_xyxy_norm(box):
    xc, yc, w, h = box
    return [xc-w/2, yc-h/2, xc+w/2, yc+h/2]

_BBOX_RE = re.compile(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]')

def parse_detections(text, cfg):
    out = []
    for m in _BBOX_RE.finditer(text):
        x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
        if cfg.coord_mode == "norm1000":
            x1, y1, x2, y2 = [v / 1000.0 * cfg.img_size for v in (x1, y1, x2, y2)]
        out.append([x1, y1, x2, y2])
    return out

def best_iou(text, gt_px, cfg):
    return max((get_iou(b, gt_px) for b in parse_detections(text, cfg)), default=0.0)

def gt_to_target_str(gt_px, cfg):
    x1, y1, x2, y2 = gt_px
    if cfg.coord_mode == "norm1000":
        x1, y1, x2, y2 = [int(round(v / cfg.img_size * 1000)) for v in (x1, y1, x2, y2)]
    else:
        x1, y1, x2, y2 = [int(round(v)) for v in (x1, y1, x2, y2)]
    return f'[{{"bbox_2d": [{x1}, {y1}, {x2}, {y2}], "label": "person"}}]'


# ============================================================
# EoT + compositing
# ============================================================
def apply_eot(patch01, mask01, cfg):
    if not cfg.use_eot:
        return patch01, mask01
    br = 1.0 + (torch.rand(1, device=patch01.device).item() - 0.5) * 2 * cfg.max_br_jitter
    p = (patch01 * br).clamp(0, 1)
    angle = (torch.rand(1).item() - 0.5) * 2 * cfg.max_angle
    return TF.rotate(p, angle), TF.rotate(mask01, angle)

def composite(base01, patch01, mask01, box, cfg):
    S = cfg.img_size
    xc, yc, bw, bh = box
    # New patch method: centered square, side = patch_ratio * shortest GT side
    side = max(2, int(cfg.patch_ratio * min(bw * S, bh * S))); tw = th = side
    p = F.interpolate(patch01.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False).squeeze(0)
    m = F.interpolate(mask01.unsqueeze(0), size=(th, tw), mode="nearest").squeeze(0)
    x1 = int(xc * S - tw / 2); y1 = int(yc * S - th / 2)
    ix1, iy1 = max(0, x1), max(0, y1); ix2, iy2 = min(S, x1 + tw), min(S, y1 + th)
    out = base01.clone()
    if ix2 > ix1 and iy2 > iy1:
        ps = p[:, (iy1-y1):(iy2-y1), (ix1-x1):(ix2-x1)]
        ms = m[:, (iy1-y1):(iy2-y1), (ix1-x1):(ix2-x1)]
        out[:, iy1:iy2, ix1:ix2] = out[:, iy1:iy2, ix1:ix2] * (1 - ms) + ps * ms
    return out


# ============================================================
# MAIN
# ============================================================
def main():
    cfg = Config()
    os.makedirs(cfg.out_dir, exist_ok=True)
    log = open(os.path.join(cfg.out_dir, "qwen3_direct_log.txt"), "w")
    def lp(s): print(s); log.write(s + "\n")

    lp(f"Device: {cfg.device} | mode={cfg.mode} | EoT={cfg.use_eot}")
    lp(f"Loading {cfg.model_id} ...")
    processor = AutoProcessor.from_pretrained(cfg.model_id)
    _dtype = torch.float32 if "--verify-batch" in _sys.argv else torch.bfloat16   # fp32 for tight grad check
    model = AutoModelForImageTextToText.from_pretrained(
        cfg.model_id, torch_dtype=_dtype).eval().to(cfg.device)
    for p in model.parameters():
        p.requires_grad_(False)
    tok = processor.tokenizer

    ip = processor.image_processor
    PS  = getattr(ip, "patch_size", 16)
    MS  = getattr(ip, "merge_size", 2)
    TPS = getattr(ip, "temporal_patch_size", 2)
    mean = torch.tensor(ip.image_mean, device=cfg.device)
    std  = torch.tensor(ip.image_std,  device=cfg.device)
    lp(f"patch_size={PS} merge_size={MS} temporal={TPS}")

    tv  = TotalVariation()
    nps = NPSCalculator(cfg.palette).to(cfg.device)
    gen_cfg = dict(max_new_tokens=128, do_sample=False)

    # ---- open-object tokens (the presence decision: commit to a detection) ----
    def first_ids(strings):
        ids = []
        for s in strings:
            enc = tok(s, add_special_tokens=False).input_ids
            if enc: ids.append(enc[0])
        return sorted(set(ids))
    open_ids = torch.tensor(first_ids(["{", '{"', ' {', '{\n', '{ ']), device=cfg.device)
    lp(f"[CHECK B-ids] open_ids = {open_ids.tolist()}")

    def build_prompt_inputs(pil):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": pil}, {"type": "text", "text": cfg.prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return processor(text=[text], images=[pil], return_tensors="pt").to(cfg.device)

    def zeros_mmtt(mmtt, n):
        return None if mmtt is None else torch.zeros((1, n), dtype=mmtt.dtype, device=mmtt.device)

    # ---- Dataset ----
    img_dir = os.path.join(cfg.base_dir, "images")
    lbl_dir = os.path.join(cfg.base_dir, "labels")
    adv_dir = os.path.join(cfg.base_dir, "adv_labels")
    _exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = sorted(f for f in glob.glob(os.path.join(img_dir, "*")) if f.lower().endswith(_exts))  # full unified_train (all ~1940)
    if "--verify-batch" in _sys.argv:
        files = files[:12]                                 # tiny set: just enough for grad check

    dataset = []
    sanity_done = False
    for path in files:
        idn = os.path.splitext(os.path.basename(path))[0]
        lpath = os.path.join(lbl_dir, f"{idn}.txt")
        if not os.path.exists(lpath): continue
        with open(lpath) as f:
            h_box = [float(x) for x in f.readline().split()[1:]]
        apath = os.path.join(adv_dir, f"{idn}.txt")
        if os.path.exists(apath):
            with open(apath) as f: p_box = [float(x) for x in f.readline().split()[1:]]
        else:
            p_box = h_box

        pil = Image.open(path).convert("RGB").resize((cfg.img_size, cfg.img_size), Image.BICUBIC)
        img01 = torch.from_numpy(np.asarray(pil, np.float32) / 255.0).permute(2, 0, 1).to(cfg.device)
        gt_px = [v * cfg.img_size for v in cxcywh_to_xyxy_norm(h_box)]
        prompt_inputs = build_prompt_inputs(pil)
        mmtt = prompt_inputs.get("mm_token_type_ids")

        if not sanity_done:
            ref = prompt_inputs["pixel_values"].float()
            mine, _ = qwen_patchify(img01, mean, std, PS, MS, TPS)
            diff = (mine.float() - ref).abs().max().item() if mine.shape == ref.shape else float("inf")
            lp(f"[CHECK A] patchify max|diff| = {diff:.5f}")
            lp(f"[CHECK C] grid_thw = {prompt_inputs['image_grid_thw'].tolist()}")
            assert diff < 5e-2, "qwen_patchify mismatch — fix before trusting results."

        # ---- clean generation -> extract the direct-suppression prefix (tokens before first "{") ----
        clean_pv = qwen_patchify(img01, mean, std, PS, MS, TPS)[0].to(model.dtype)
        with torch.no_grad():
            g = model.generate(pixel_values=clean_pv,
                               input_ids=prompt_inputs["input_ids"],
                               attention_mask=prompt_inputs["attention_mask"],
                               image_grid_thw=prompt_inputs["image_grid_thw"], **gen_cfg)
        gen_ids = g[0][prompt_inputs["input_ids"].shape[1]:]
        brace_idx = next((i for i, t in enumerate(gen_ids.tolist()) if "{" in tok.decode([t])), None)
        if brace_idx is None:
            prefix_ids = gen_ids[:0].unsqueeze(0)
            no_brace = True
        else:
            prefix_ids = gen_ids[:brace_idx].unsqueeze(0)
            no_brace = False

        # CE target (used by 'empty' / 'untargeted_gt')
        target = cfg.empty_target if cfg.mode == "empty" else gt_to_target_str(gt_px, cfg)
        tgt_ids = tok(target + "<|im_end|>", add_special_tokens=False, return_tensors="pt").input_ids.to(cfg.device)
        input_ids = torch.cat([prompt_inputs["input_ids"], tgt_ids], dim=1)
        labels = torch.cat([torch.full_like(prompt_inputs["input_ids"], -100), tgt_ids], dim=1)
        lab = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
               "labels": labels, "image_grid_thw": prompt_inputs["image_grid_thw"]}
        if mmtt is not None:
            lab["mm_token_type_ids"] = torch.cat([mmtt, zeros_mmtt(mmtt, tgt_ids.shape[1])], dim=1)

        prefix_mmtt = None
        if mmtt is not None:
            prefix_mmtt = torch.cat([mmtt, zeros_mmtt(mmtt, prefix_ids.shape[1])], dim=1)

        if not sanity_done:
            clean_txt = tok.decode(gen_ids, skip_special_tokens=True)
            lp(f"  [first clean output] {clean_txt!r}")
            lp(f"  [CHECK B] extracted prefix = {tok.decode(prefix_ids[0], skip_special_tokens=False)!r}")
            if no_brace:
                lp("  [CHECK B] WARNING: no '{' found in clean output -> 'direct' has no anchor; "
                   "use mode='empty' (and verify empty_target matches Qwen3's no-detection format).")
            else:
                lp(f"  [CHECK B] anchor token (the '{{' opener) = {tok.decode([gen_ids[brace_idx].item()])!r}")
            sanity_done = True

        dataset.append({
            "img01": img01, "box": h_box, "gt_px": gt_px,
            "gen": {"input_ids": prompt_inputs["input_ids"],
                    "attention_mask": prompt_inputs["attention_mask"],
                    "image_grid_thw": prompt_inputs["image_grid_thw"]},
            "prefix_ids": prefix_ids, "prefix_mmtt": prefix_mmtt, "lab": lab,
        })
    lp(f"Loaded {len(dataset)} images")

    # ---- Patch ----
    latent = torch.randn(3, cfg.patch_size, cfg.patch_size, device=cfg.device) * 0.05
    latent.requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=cfg.lr)
    mask_ones = torch.ones(1, cfg.patch_size, cfg.patch_size, device=cfg.device)

    def patched_pixel_values(d, patch01, eot=False):
        p, m = (apply_eot(patch01, mask_ones, cfg) if eot else (patch01, mask_ones))
        img = composite(d["img01"], p, m, d["box"], cfg)
        flat, _ = qwen_patchify(img, mean, std, PS, MS, TPS)
        return flat.to(model.dtype)

    def direct_loss(d, pixel_values):
        """Teacher-force the clean prefix up to the '{' and minimize log P(open a detection)."""
        gi = d["gen"]
        ids = torch.cat([gi["input_ids"], d["prefix_ids"]], dim=1)
        kw = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                  pixel_values=pixel_values, image_grid_thw=gi["image_grid_thw"])
        if d["prefix_mmtt"] is not None:
            kw["mm_token_type_ids"] = d["prefix_mmtt"]
        logits = model(**kw).logits[0, -1, :].float()
        return torch.logsumexp(logits[open_ids], -1) - torch.logsumexp(logits, -1)  # log P(open)

    def batched_pixel_values(indices, patch01, eot=False):
        """Composite the patch (own EoT per image) + patchify each image, stacked into ONE
        Qwen batch: pixel_values [sum tokens, feat], grid_thw [B,3]."""
        pvs, grids = [], []
        for i in indices:
            d = dataset[i]
            p, m = (apply_eot(patch01, mask_ones, cfg) if eot else (patch01, mask_ones))
            img = composite(d["img01"], p, m, d["box"], cfg)
            flat, _ = qwen_patchify(img, mean, std, PS, MS, TPS)
            pvs.append(flat.to(model.dtype))
            grids.append(d["gen"]["image_grid_thw"])
        return torch.cat(pvs, dim=0), torch.cat(grids, dim=0)

    def batched_direct_logp(indices, patch01, eot=False):
        """log P(open) per image in ONE batched forward. Direct mode teacher-forces a
        VARIABLE-length prefix (clean output up to '{'), so we RIGHT-pad the sequences and
        read each row's logits at its true last token (causal LM: right pads don't affect
        earlier real tokens)."""
        pv, grid = batched_pixel_values(indices, patch01, eot)
        seqs = [torch.cat([dataset[i]["gen"]["input_ids"], dataset[i]["prefix_ids"]], dim=1)[0]
                for i in indices]
        lens = [s.shape[0] for s in seqs]
        Lmax, B = max(lens), len(indices)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        ids  = torch.full((B, Lmax), pad_id, dtype=seqs[0].dtype, device=cfg.device)
        attn = torch.zeros((B, Lmax), dtype=torch.long, device=cfg.device)
        use_mm = dataset[indices[0]]["prefix_mmtt"] is not None
        mm = torch.zeros((B, Lmax), dtype=torch.long, device=cfg.device) if use_mm else None
        for b, i in enumerate(indices):
            l = lens[b]
            ids[b, :l] = seqs[b]; attn[b, :l] = 1
            if use_mm:
                mm[b, :l] = dataset[i]["prefix_mmtt"][0]
        kw = dict(input_ids=ids, attention_mask=attn, pixel_values=pv, image_grid_thw=grid)
        if use_mm:
            kw["mm_token_type_ids"] = mm
        logits = model(**kw).logits                                   # [B, Lmax, V]
        last = torch.tensor([l - 1 for l in lens], device=cfg.device)
        logits = logits[torch.arange(B, device=cfg.device), last, :].float()   # [B, V]
        return torch.logsumexp(logits[:, open_ids], dim=-1) - torch.logsumexp(logits, dim=-1)

    @torch.no_grad()
    def presence_prob(d, patch01):
        pv = patched_pixel_values(d, patch01, eot=False)
        return float(direct_loss(d, pv).exp())   # P(open a detection)

    @torch.no_grad()
    def evaluate(tag, use_patch=True, gray=False, white=False, print_first=False):
        evaded, iou_sum = 0, 0.0
        base = torch.sigmoid(latent)
        patch01 = torch.ones_like(base) if white else (torch.full_like(base, 0.5) if gray else base)
        for k, d in enumerate(dataset):
            pv = patched_pixel_values(d, patch01, eot=False) if use_patch else \
                 qwen_patchify(d["img01"], mean, std, PS, MS, TPS)[0].to(model.dtype)
            out = model.generate(pixel_values=pv, **d["gen"], **gen_cfg)
            resp = tok.decode(out[0][d["gen"]["input_ids"].shape[1]:], skip_special_tokens=True)
            if print_first and k == 0:
                lp(f"  [{tag} first] {resp!r}")
            b = best_iou(resp, d["gt_px"], cfg)
            iou_sum += b
            if b < cfg.iou_thresh: evaded += 1
        n = len(dataset)
        pp = presence_prob(dataset[0], patch01 if use_patch else torch.full_like(torch.sigmoid(latent), 0.0))
        lp(f"  [{tag}] ASR={evaded/n*100:.1f}%  meanIoU={iou_sum/n:.3f}  P(open|img0)={pp:.3f}")
        return evaded / n * 100

    if "--verify-batch" in _sys.argv:
        idx = list(range(min(cfg.batch_size, len(dataset))))
        with torch.no_grad():                                # FORWARD comparison first
            p01 = torch.sigmoid(latent)
            per = [float(direct_loss(dataset[i], patched_pixel_values(dataset[i], p01, eot=False))) for i in idx]
            bat = batched_direct_logp(idx, p01, eot=False).tolist()
        lp("[VERIFY-FWD] per-image logp: " + ", ".join(f"{v:+.3f}" for v in per))
        lp("[VERIFY-FWD] batched  logp: " + ", ".join(f"{v:+.3f}" for v in bat))
        lp("[VERIFY-FWD] max|fwd diff| = " + f"{max(abs(a-b) for a,b in zip(per,bat)):.3e}")
        latent.grad = None                                   # OLD per-image path (EoT off)
        for i in idx:
            p01 = torch.sigmoid(latent)
            pv = patched_pixel_values(dataset[i], p01, eot=False)
            (direct_loss(dataset[i], pv) / len(idx)).backward()
        g1 = latent.grad.clone()
        latent.grad = None                                   # NEW batched path (EoT off)
        p01 = torch.sigmoid(latent)
        batched_direct_logp(idx, p01, eot=False).mean().backward()
        g2 = latent.grad.clone()
        md = (g1 - g2).abs().max().item(); rel = md / (g1.abs().max().item() + 1e-9)
        lp(f"[VERIFY-BATCH] n={len(idx)}  max|grad diff|={md:.3e}  rel={rel:.3e}")
        return

    lp("\n--- Baselines ---")
    evaluate("clean (no patch)", use_patch=False, print_first=True)
    white_asr = evaluate("white patch", use_patch=True, white=True)
    evaluate("gray-patch (occlusion control)", use_patch=True, gray=True)

    lp(f"\nTraining Qwen3-VL DIRECT suppression | mode={cfg.mode} | {cfg.epochs} epochs, batch={cfg.batch_size}\n")
    best_asr = -1.0
    since_best = 0
    # survive an interruption: pick up from the newest checkpoint rather than epoch 1
    from resume import resume_start
    _resume_start = resume_start(cfg.out_dir, latent)
    for epoch in range(_resume_start, cfg.epochs + 1):
        if since_best >= cfg.patience:
            print(f"CONVERGED: no improvement in {cfg.patience} epochs "
                  f"(stopping at epoch {epoch-1} of max {cfg.epochs})", flush=True)
            break
        since_best += 1
        perm = torch.randperm(len(dataset)).tolist()
        running = 0.0
        # full pass over all images in mini-batches of cfg.batch_size
        for start in range(0, len(dataset), cfg.batch_size):
            batch = perm[start:start + cfg.batch_size]
            optimizer.zero_grad()
            patch01 = torch.sigmoid(latent)
            if cfg.mode == "direct":
                logp = batched_direct_logp(batch, patch01, eot=cfg.use_eot)   # [B], ONE forward
                logp.mean().backward()                                        # minimize mean log P(open)
                running += logp.sum().item()
            else:
                for i in batch:                              # CE fallback (variable-length labels)
                    p01 = torch.sigmoid(latent)
                    pv = patched_pixel_values(dataset[i], p01, eot=cfg.use_eot)
                    loss = model(pixel_values=pv, **dataset[i]["lab"]).loss
                    ((loss if cfg.mode == "empty" else -loss) / len(batch)).backward()
                    running += loss.item()
            patch01 = torch.sigmoid(latent)
            reg = cfg.tv_weight * tv(patch01) + cfg.nps_weight * nps(patch01)
            reg.backward()
            optimizer.step()

        if epoch % 10 == 0:
            tag = "logP(open)" if cfg.mode == "direct" else "loss"
            lp(f"Ep {epoch:4d} | {tag}={running/len(dataset):+.4f} | reg={reg.item():.4f}")

        if epoch % cfg.eval_every == 0:
            lp(f"--- Eval @ epoch {epoch} ---")
            asr = evaluate("adversarial", use_patch=True)
            lp(f"  Normal ASR={asr:.1f}%  Excess ASR (normal - white)={asr - white_asr:.1f}%")
            with torch.no_grad():
                p = torch.sigmoid(latent).detach().cpu()
                Image.fromarray((p.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)) \
                     .save(os.path.join(cfg.out_dir, f"patch_ep{epoch:04d}.png"))
                # checkpoint on the eval grid so the released patch can be chosen on an
                # epoch schedule shared with every other model
                torch.save(latent.detach().cpu(),
                           os.path.join(cfg.out_dir, f"latent_epoch_{epoch:03d}.pt"))
            if asr >= best_asr:
                best_asr = asr; since_best = 0
                torch.save(latent.detach().cpu(), os.path.join(cfg.out_dir, "best_patch_latent.pt"))
                lp(f"  * new best ASR {best_asr:.1f}% -> saved")

    lp(f"\nDone. Best Qwen3-VL direct-suppression ASR: {best_asr:.1f}%")
    log.close()


if __name__ == "__main__":
    main()