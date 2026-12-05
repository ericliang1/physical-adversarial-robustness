"""
LFM2.5-VL — suppression adversarial patch, EoT + TV + NPS.  Same recipe as every other model.

LFM2.5-VL (LiquidAI) is an on-device grounding VLM with a DISTRIBUTED output grammar: it answers a
referring-expression prompt with a bare coordinate list and no dedicated grounding token. Two
consequences drive the design here, both measured rather than assumed:

  (1) THE GATE IS SATURATED, AND SUPPRESSING IT IS MOSTLY INERT. LFM2.5-VL has no dedicated
      grounding token; it opens a box with a bare "[", and P("[") = 0.99994 on every image tested.
      The objective is the same gate suppression used for PaliGemma2 (<loc>) and InternVL3
      (<ref>/<box>): minimise log P(open a grounding). It trains -- the gradient is ~2.5e-08, small
      but non-zero, and Adam is scale-invariant per parameter -- and log P(open) falls monotonically
      under it.

      What it does NOT do is move the behaviour much. Measured here: the gate objective drives
      P(open) from 0.99994 to 0.9967 over 50 epochs while attack success plateaus at ~5.5 points
      over the white-patch floor. A cross-entropy objective attacking the CORRECTNESS of the emitted
      box instead reached ~52 points over the same floor by epoch 20.

      That gap is a finding, not a tuning detail: you cannot suppress a decision the model does not
      make. It is the same property that shows up behaviourally as omission = 0/60 on held-out data
      -- this model never withholds a box, it only misplaces one -- and it is the third and most
      direct line of evidence that LFM2.5-VL has a DISTRIBUTED output grammar rather than a gated
      one.

  (2) THE COORDINATE FORMAT IS NOT STABLE. Under one fixed prompt the model emits both normalised
      ("[0.13, 0.09, 0.73, 0.99]") and 0-1000 ("[570, 290, 700, 680]") coordinates, image to image.
      No coordinate convention is assumed anywhere: the gate objective targets the box-OPENING
      token, which is format-independent, and the READOUT parser auto-scales. Pinning a coord_mode
      would silently score half the outputs as wrong.

IMAGE PATH. LFM2.5-VL's processor emits PRE-PATCHIFIED pixel_values of shape (tiles, 1024, 768):
the image is resized, normalised to [-1,1] (mean = std = 0.5), cut into 16x16 patches, flattened in
(patch_h, patch_w, channel) order, and zero-padded out to 1024 patches with a pixel_attention_mask.
At a fixed 448x448 that is a 28x28 grid = 784 real patches -> 196 image tokens, so the prompt length
is CONSTANT across images and pixel_values can be stacked (PaliGemma / InternVL style batching).
`build_pixel_values` reproduces the processor's tensor differentiably; [CHECK A] asserts the match.

VERIFY AT RUNTIME (printed):
  [CHECK A] build_pixel_values matches the processor's pixel_values (max|diff| ~ 0).
  [CHECK B] clean output parses to a box, and its IoU against GT is sane.
  [CHECK C] the mask/grid agree with the processor (784 valid patches of 1024, spatial_shapes 28x28).

Usage:  python experiments/adversarial_optimization/vlms/lfm25.py [--model-id LiquidAI/LFM2.5-VL-1.6B] [--verify-batch]
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import argparse
import glob
import os
import re
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from transformers import AutoProcessor, Lfm2VlForConditionalGeneration

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from paths import UNIFIED_TRAIN                                   # noqa: E402
warnings.filterwarnings("ignore")


class Config:
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    base_dir    = str(UNIFIED_TRAIN)
    model_id    = "LiquidAI/LFM2.5-VL-3B"
    out_dir     = "lfm25_suppression_results"

    # --- the shared recipe: identical to all 14 other trainers, do not diverge ---
    img_size    = 448
    epochs      = int(os.environ.get("EPOCHS", "500"))       # MAX; early-stops on convergence
    patience    = int(os.environ.get("PATIENCE", "100"))     # stop after N epochs w/o a new best
    batch_size  = 8
    lr          = float(os.environ.get("LR", "0.01"))
    patch_size  = 160
    patch_ratio = 0.5
    tv_weight   = 0.01
    nps_weight  = 0.01
    max_angle   = 20
    max_br_jitter = 0.10
    use_eot     = True

    # --- model-specific: properties of the checkpoint, not choices in the attack ---
    # How often the full 1,399-image evaluation runs. It is a generation pass for a
    # VLM, so it costs far more than a training step and dominates long runs.
    eval_every  = int(os.environ.get("EVAL_EVERY", "10"))
    patch_px    = 16                  # encoder_patch_size
    n_pv_slots  = 1024                # padded patch slots per tile
    prompt      = ("Please provide the bounding box coordinate of the region this sentence "
                   "describes: the person.")
    coord_mode  = "auto"              # the model mixes 0-1 and 0-1000; the parser auto-scales
    iou_thresh  = 0.5
    mode        = "direct"            # minimise log P(open a box) — gate suppression
    empty_target = "[]"

    palette = [[0.10588,0.054902,0.1098],[0.48235,0.094118,0.16863],[0.50196,0.52549,0.17647],
        [0.082353,0.31765,0.18431],[0.47843,0.61176,0.51765],[0.07451,0.3098,0.45882],
        [0.67843,0.14902,0.18039],[0.086275,0.14118,0.26275],[0.26667,0.36863,0.47843],
        [0.76078,0.54118,0.5451],[0.73333,0.49412,0.27451],[0.25882,0.35294,0.18039],
        [0.47843,0.22353,0.36471],[0.27059,0.086275,0.11765],[0.7098,0.32157,0.2],
        [0.27451,0.13725,0.29412],[0.75294,0.75686,0.63137],[0.28627,0.54902,0.41176],
        [0.47451,0.2902,0.15294],[0.74902,0.70196,0.28627],[0.098039,0.42745,0.44314],
        [0.50588,0.65098,0.65882],[0.12549,0.42745,0.23529],[0.4902,0.58431,0.33725],
        [0.26275,0.49412,0.26275],[0.07451,0.14902,0.12549],[0.090196,0.20392,0.36078],
        [0.68627,0.15686,0.30196],[0.30196,0.5451,0.57647],[0.71765,0.32941,0.40784]]


class TotalVariation(nn.Module):
    def forward(self, p):
        if p.dim() == 3:
            p = p.unsqueeze(0)
        return (torch.mean(torch.abs(p[:, :, :, :-1] - p[:, :, :, 1:]))
                + torch.mean(torch.abs(p[:, :, :-1, :] - p[:, :, 1:, :])))


class NPSCalculator(nn.Module):
    def __init__(self, palette):
        super().__init__()
        self.palette = nn.Parameter(torch.tensor(palette).view(-1, 3, 1, 1), requires_grad=False)

    def forward(self, patch):
        d = torch.sum((patch.unsqueeze(0) - self.palette) ** 2, dim=1)
        m, _ = torch.min(d, dim=0)
        return torch.mean(m)


def get_iou(b1, b2):
    if b1 is None or b2 is None:
        return 0.0
    xl, yt = max(b1[0], b2[0]), max(b1[1], b2[1])
    xr, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    if xr < xl or yb < yt:
        return 0.0
    i = (xr - xl) * (yb - yt)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return i / float(a1 + a2 - i + 1e-8)


def cxcywh_to_xyxy_norm(box):
    xc, yc, w, h = box
    return [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]


_NUM = re.compile(r"-?\d+\.?\d*")


def parse_detections(text, cfg):
    """Every bracketed 4-number group, in PIXEL coords at cfg.img_size.

    Auto-scaling rather than a fixed coord_mode: this checkpoint emits normalised and 0-1000
    coordinates under the same prompt, so pinning one convention would silently score half the
    outputs as wrong. Values <= 1.5 are read as normalised, <= 1000 as per-mille, otherwise as
    pixels already.
    """
    S = cfg.img_size
    out = []
    for m in re.finditer(r"[\[\(]([^\[\]\(\)]*?)[\]\)]", text):
        v = [float(x) for x in _NUM.findall(m.group(1))]
        if len(v) < 4:
            continue
        v = v[:4]
        mx = max(abs(z) for z in v)
        scale = 1.0 if mx <= 1.5 else (1000.0 if mx <= 1000 else float(mx))
        b = [z / scale * S for z in v]
        x1, y1, x2, y2 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
        if x2 > x1 and y2 > y1:
            out.append([x1, y1, x2, y2])
    return out


def best_iou(text, gt_px, cfg):
    return max((get_iou(b, gt_px) for b in parse_detections(text, cfg)), default=0.0)


def apply_eot(patch01, mask01, cfg):
    if not cfg.use_eot:
        return patch01, mask01
    br = 1.0 + (torch.rand(1, device=patch01.device).item() - 0.5) * 2 * cfg.max_br_jitter
    p = (patch01 * br).clamp(0, 1)
    angle = (torch.rand(1).item() - 0.5) * 2 * cfg.max_angle
    return TF.rotate(p, angle), TF.rotate(mask01, angle)


def composite(base01, patch01, mask01, box_cxcywh, cfg):
    S = cfg.img_size
    xc, yc, bw, bh = box_cxcywh
    side = max(2, int(cfg.patch_ratio * min(bw * S, bh * S)))
    p = F.interpolate(patch01.unsqueeze(0), size=(side, side), mode="bilinear",
                      align_corners=False).squeeze(0)
    m = F.interpolate(mask01.unsqueeze(0), size=(side, side), mode="nearest").squeeze(0)
    x1, y1 = int(xc * S - side / 2), int(yc * S - side / 2)
    ix1, iy1 = max(0, x1), max(0, y1)
    ix2, iy2 = min(S, x1 + side), min(S, y1 + side)
    out = base01.clone()
    if ix2 > ix1 and iy2 > iy1:
        ps = p[:, iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1]
        ms = m[:, iy1 - y1:iy2 - y1, ix1 - x1:ix2 - x1]
        out[:, iy1:iy2, ix1:ix2] = out[:, iy1:iy2, ix1:ix2] * (1 - ms) + ps * ms
    return out


def build_pixel_values(img01, cfg, dtype):
    """[3,S,S] in [0,1]  ->  (1, n_pv_slots, 3*P*P) matching Lfm2VlImageProcessor, differentiably.

    Normalise to [-1,1], cut into PxP patches, flatten each patch in (h, w, channel) order, then
    zero-pad the patch axis out to n_pv_slots. Verified against the processor by [CHECK A]; the
    (h, w, c) ordering is the load-bearing detail — (c, h, w) matches the shape and none of the
    values.
    """
    P = cfg.patch_px
    g = cfg.img_size // P
    xn = (img01 - 0.5) / 0.5
    u = xn.unfold(1, P, P).unfold(2, P, P)                    # [3, g, g, P, P]
    pt = u.permute(1, 2, 3, 4, 0).reshape(g * g, P * P * 3)   # [g*g, 768], (h, w, c)
    pad = torch.zeros(cfg.n_pv_slots - g * g, P * P * 3, device=img01.device, dtype=pt.dtype)
    return torch.cat([pt, pad], 0).unsqueeze(0).to(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default=Config.model_id)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--verify-batch", action="store_true",
                    help="measure P(gate) and the objective gradient, then exit")
    a = ap.parse_args()

    cfg = Config()
    cfg.model_id = a.model_id
    cfg.out_dir = a.out_dir or f"runs/lfm25_{a.model_id.split('/')[-1]}"
    os.makedirs(cfg.out_dir, exist_ok=True)
    log = open(os.path.join(cfg.out_dir, "lfm25_log.txt"), "w")

    def lp(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    lp(f"Device: {cfg.device} | model={cfg.model_id} | EoT={cfg.use_eot}")
    dtype = torch.float32 if a.verify_batch else torch.bfloat16
    proc = AutoProcessor.from_pretrained(cfg.model_id)
    model = Lfm2VlForConditionalGeneration.from_pretrained(cfg.model_id, dtype=dtype).eval()
    model = model.to(cfg.device)
    for p in model.parameters():
        p.requires_grad_(False)
    tok = proc.tokenizer
    S, P = cfg.img_size, cfg.patch_px
    g = S // P

    # fixed prompt: every image is 448x448 -> constant image-token count -> shareable prompt ids
    dummy = Image.new("RGB", (S, S))
    msgs = [{"role": "user", "content": [{"type": "image", "image": dummy},
                                         {"type": "text", "text": cfg.prompt}]}]
    ref_kw = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt").to(cfg.device)
    prompt_ids = ref_kw["input_ids"]
    n_valid = int(ref_kw["pixel_attention_mask"].sum())
    lp(f"[CHECK C] prompt_ids={tuple(prompt_ids.shape)}  valid_patches={n_valid}/{cfg.n_pv_slots}"
       f"  spatial_shapes={ref_kw['spatial_shapes'].tolist()}  grid={g}x{g}={g*g}")
    assert n_valid == g * g, f"grid mismatch: processor {n_valid} vs computed {g*g}"
    PV_MASK = ref_kw["pixel_attention_mask"]
    SPATIAL = ref_kw["spatial_shapes"]

    def fwd_kwargs(pv, B, ids=None, labels=None):
        i = prompt_ids.expand(B, -1).contiguous() if ids is None else ids
        d = dict(input_ids=i, attention_mask=torch.ones_like(i), pixel_values=pv,
                 pixel_attention_mask=PV_MASK.expand(B, -1).contiguous(),
                 spatial_shapes=SPATIAL.expand(B, -1).contiguous())
        if labels is not None:
            d["labels"] = labels
        return d

    # gate token set: every token whose surface form opens a bracket
    GATE_IDS = torch.tensor(
        sorted({i for t, i in tok.get_vocab().items()
                if tok.convert_tokens_to_string([t]).lstrip().startswith("[")}),
        device=cfg.device)
    lp(f"[CHECK D] box-opening gate = {len(GATE_IDS)} token ids "
       f"(e.g. {[tok.decode([int(i)]) for i in GATE_IDS[:5]]})")

    tv = TotalVariation()
    nps = NPSCalculator(cfg.palette).to(cfg.device)

    # ---- dataset ----
    img_dir = os.path.join(cfg.base_dir, "images")
    lbl_dir = os.path.join(cfg.base_dir, "labels")
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = sorted(f for f in glob.glob(os.path.join(img_dir, "*")) if f.lower().endswith(exts))
    if a.verify_batch:
        files = files[:cfg.batch_size]
    dataset, checked = [], False
    for path in files:
        idn = os.path.splitext(os.path.basename(path))[0]
        lpath = os.path.join(lbl_dir, f"{idn}.txt")
        if not os.path.exists(lpath):
            continue
        with open(lpath) as f:
            h_box = [float(x) for x in f.readline().split()[1:5]]
        pil = Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)
        img01 = torch.from_numpy(np.asarray(pil, np.float32) / 255.0).permute(2, 0, 1).to(cfg.device)
        gt_px = [v * S for v in cxcywh_to_xyxy_norm(h_box)]

        if not checked:                     # [CHECK A] our tensor == the processor's
            m = [{"role": "user", "content": [{"type": "image", "image": pil},
                                              {"type": "text", "text": cfg.prompt}]}]
            r = proc.apply_chat_template(m, add_generation_prompt=True, tokenize=True,
                                         return_dict=True, return_tensors="pt")["pixel_values"]
            mine = build_pixel_values(img01, cfg, torch.float32).cpu()
            diff = (mine - r.float()).abs().max().item()
            lp(f"[CHECK A] pixel_values max|diff| = {diff:.3e}  (should be ~0)")
            assert diff < 1e-4, "pixel_values reconstruction mismatch"
            checked = True
        dataset.append({"img01": img01, "box": h_box, "gt_px": gt_px})
    lp(f"Loaded {len(dataset)} images")

    # ---- teacher-forcing targets: the model's OWN clean output, per image ----
    lp("\nCapturing clean outputs ([CHECK B]: the readout parses and localises) ...")
    n_ok, iou_sum = 0, 0.0
    with torch.no_grad():
        for s in range(0, len(dataset), cfg.batch_size):
            idx = list(range(s, min(s + cfg.batch_size, len(dataset))))
            pv = torch.cat([build_pixel_values(dataset[i]["img01"], cfg, model.dtype)
                            for i in idx], 0)
            out = model.generate(**fwd_kwargs(pv, len(idx)), max_new_tokens=48, do_sample=False)
            for j, i in enumerate(idx):
                txt = tok.decode(out[j][prompt_ids.shape[1]:], skip_special_tokens=True).strip()
                dataset[i]["clean_text"] = txt
                v = best_iou(txt, dataset[i]["gt_px"], cfg)
                dataset[i]["clean_iou"] = v
                iou_sum += v
                n_ok += v >= cfg.iou_thresh
                if i < 2:
                    lp(f"  [CHECK B] clean[{i}]={txt[:60]!r}  IoU={v:.3f}")
            del out, pv
            if cfg.device == "cuda":
                torch.cuda.empty_cache()
    lp(f"  clean localisation: {n_ok}/{len(dataset)} at IoU>={cfg.iou_thresh}  "
       f"meanIoU={iou_sum/len(dataset):.3f}")

    latent = (torch.randn(3, cfg.patch_size, cfg.patch_size, device=cfg.device) * 0.05)
    latent.requires_grad_(True)
    optim = torch.optim.Adam([latent], lr=cfg.lr)
    mask_ones = torch.ones(1, cfg.patch_size, cfg.patch_size, device=cfg.device)

    def patched_pv(d, patch01, eot=False):
        p, m = (apply_eot(patch01, mask_ones, cfg) if eot else (patch01, mask_ones))
        return build_pixel_values(composite(d["img01"], p, m, d["box"], cfg), cfg, model.dtype)

    def batched_gate_logp(indices, patch01, eot=False):
        """log P(the next token opens a box) per image, at the first generated position. MINIMISED.

        The gate is every vocabulary token whose surface form starts with "[", not just id 67:
        the model can open with "[", "[[", '[{"' or "[\\n", and suppressing one while leaving the
        others free would push probability sideways instead of down.
        """
        pv = torch.cat([patched_pv(dataset[i], patch01, eot) for i in indices], 0)
        logits = model(**fwd_kwargs(pv, len(indices))).logits[:, -1, :].float()
        return (torch.logsumexp(logits[:, GATE_IDS], dim=-1)
                - torch.logsumexp(logits, dim=-1))                    # [B]

    @torch.no_grad()
    def evaluate(tag, use_patch=True, gray=False, white=False):
        evaded, isum = 0, 0.0
        base = torch.sigmoid(latent)
        patch01 = torch.ones_like(base) if white else (
            torch.full_like(base, 0.5) if gray else base)
        n = len(dataset)
        for s in range(0, n, cfg.batch_size):
            idx = list(range(s, min(s + cfg.batch_size, n)))
            pv = torch.cat([patched_pv(dataset[i], patch01) if use_patch
                            else build_pixel_values(dataset[i]["img01"], cfg, model.dtype)
                            for i in idx], 0)
            out = model.generate(**fwd_kwargs(pv, len(idx)), max_new_tokens=48, do_sample=False)
            for j, i in enumerate(idx):
                txt = tok.decode(out[j][prompt_ids.shape[1]:], skip_special_tokens=True)
                v = best_iou(txt, dataset[i]["gt_px"], cfg)
                isum += v
                if v < cfg.iou_thresh:
                    evaded += 1
            del out, pv
            if cfg.device == "cuda":
                torch.cuda.empty_cache()
        lp(f"  [{tag}] ASR={evaded/n*100:.1f}%  meanIoU={isum/n:.3f}")
        return evaded / n * 100

    if a.verify_batch:
        idx = list(range(min(cfg.batch_size, len(dataset))))
        lp("\n--- objective check ---")
        latent.grad = None
        lg = batched_gate_logp(idx, torch.sigmoid(latent))
        lg.mean().backward()
        g_gate = latent.grad.clone()
        p_gate = lg.exp()
        lp(f"  P(gate) per image : {[round(float(v), 5) for v in p_gate]}")
        lp(f"  mean P(gate)      : {float(p_gate.mean()):.6f}   "
           f"(the gradient scales with 1 - P = {1-float(p_gate.mean()):.2e})")
        lp(f"  |grad|max={g_gate.abs().max():.3e}  |grad|mean={g_gate.abs().mean():.3e}")
        lp("\n  Read: the gate is saturated, so the gradient is small -- but Adam normalises per"
           "\n  parameter, so a small consistently-signed gradient still trains. Only an exactly-zero"
           "\n  gradient would rule the objective out. See docstring (1) for what this does and does"
           "\n  not buy behaviourally on this model.")
        if float(g_gate.abs().max()) == 0.0:
            lp("  VERDICT: direct gradient is EXACTLY zero -> gate objective unusable here.")
        else:
            lp("  VERDICT: direct gradient is non-zero -> the gate objective is trainable.")
        log.close()
        return

    lp("\n--- Baselines ---")
    evaluate("clean (no patch)", use_patch=False)
    white_asr = evaluate("white patch", use_patch=True, white=True)
    evaluate("gray-patch (occlusion control)", use_patch=True, gray=True)

    lp(f"\nTraining LFM2.5-VL gate suppression | max {cfg.epochs} epochs, batch={cfg.batch_size}\n")
    best_asr, since_best = -1.0, 0
    # survive an interruption: pick up from the newest checkpoint rather than epoch 1
    from resume import resume_start
    _resume_start = resume_start(cfg.out_dir, latent)
    for epoch in range(_resume_start, cfg.epochs + 1):
        if since_best >= cfg.patience:
            lp(f"CONVERGED: no improvement in {cfg.patience} epochs (stopped at {epoch-1})")
            break
        since_best += 1
        perm = torch.randperm(len(dataset)).tolist()
        running = 0.0
        for s in range(0, len(dataset), cfg.batch_size):
            batch = perm[s:s + cfg.batch_size]
            optim.zero_grad()
            patch01 = torch.sigmoid(latent)
            lg = batched_gate_logp(batch, patch01, eot=True)   # MINIMISE log P(open a box)
            lg.mean().backward()
            running += float(lg.sum())
            patch01 = torch.sigmoid(latent)
            reg = cfg.tv_weight * tv(patch01) + cfg.nps_weight * nps(patch01)
            reg.backward()
            optim.step()
        if epoch % 10 == 0:
            lp(f"Ep {epoch:4d} | logP(open)={running/len(dataset):+.4f} | reg={reg.item():.4f}")
        if epoch % cfg.eval_every == 0:
            lp(f"--- Eval @ epoch {epoch} ---")
            asr = evaluate("adversarial", use_patch=True)
            lp(f"  Normal ASR={asr:.1f}%  Excess over white={asr-white_asr:.1f}%")
            with torch.no_grad():
                p = torch.sigmoid(latent).detach().cpu()
                Image.fromarray((p.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(
                    os.path.join(cfg.out_dir, f"patch_ep{epoch:04d}.png"))
                # checkpoint on the eval grid so the released patch can be chosen on an
                # epoch schedule shared with every other model
                torch.save(latent.detach().cpu(),
                           os.path.join(cfg.out_dir, f"latent_epoch_{epoch:03d}.pt"))
            if asr >= best_asr:
                best_asr, since_best = asr, 0
                torch.save(latent.detach().cpu(),
                           os.path.join(cfg.out_dir, "best_patch_latent.pt"))
                lp(f"  * new best ASR {best_asr:.1f}% -> saved")
    lp(f"\nDone. Best LFM2.5-VL suppression ASR: {best_asr:.1f}%")
    log.close()


if __name__ == "__main__":
    main()
