"""
PaliGemma 2 — DIRECT Suppression Attack with EoT + TV + NPS  (AdvT-shirt)
=========================================================================
This is the direct analog of your YOLOv5 objectness attack.

  YOLO:       minimize max objectness in the person region (the scalar that gates
              whether the detector fires).
  PaliGemma:  minimize the probability mass the model puts on LOCATION TOKENS at the
              first generation step (the decision to start emitting a box).

So instead of the indirect `untargeted_gt` objective (maximize CE of the exact GT
box string -> drifts, slow), this directly attacks "does the model begin a detection
at all." Loss = log P(first generated token is a <loc####> token); we MINIMIZE it,
driving the detection-initiation probability toward zero. This is a minimization
(no sign flip), and it should fall much faster / more monotonically than the CE drift.

Single-object note: this suppresses the FIRST box's initiation, which is exactly right
for the 1_person set. For dense multi-person scenes you'd extend it to the loc-token
probability at every box-start position (teacher-forced); see the comment in
direct_suppression_loss.

EoT + TV + NPS retained for the physical/printable variant.

Requirements:  pip install "transformers>=4.47" torch torchvision pillow numpy ; huggingface-cli login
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
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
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
    model_id    = "google/paligemma2-3b-mix-448"
    out_dir     = "direct_suppression_results"

    n_images    = None             # cap disabled: full unified_train is loaded
    img_size    = 448
    epochs      = int(os.environ.get("EPOCHS", "500"))        # MAX; early-stops on convergence
    patience = int(os.environ.get("PATIENCE", "100"))   # stop after N epochs w/o a new best
    # How often the full 1,399-image evaluation runs. It is a generation pass for a
    # VLM, so it costs far more than a training step and dominates long runs.
    eval_every  = int(os.environ.get("EVAL_EVERY", "10"))
    batch_size  = 8
    lr          = float(os.environ.get("LR", "0.01"))
    patch_size  = 160
    patch_ratio = 0.5

    prompt      = "detect all people"
    iou_thresh  = 0.5

    # physical-realizability terms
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

_LOC_RE = re.compile(r'<loc(\d+)><loc(\d+)><loc(\d+)><loc(\d+)>\s*(\S+)')

def parse_detections(text, img_size):
    out = []
    for m in _LOC_RE.finditer(text):
        ymin, xmin, ymax, xmax = (int(m.group(i)) for i in range(1, 5))
        box = [xmin/1024.0*img_size, ymin/1024.0*img_size,
               xmax/1024.0*img_size, ymax/1024.0*img_size]
        out.append(box)
    return out

def best_iou(text, gt_box_px, img_size):
    return max((get_iou(b, gt_box_px) for b in parse_detections(text, img_size)), default=0.0)

def to_pil_from_norm(pv):
    arr = ((pv.detach().float().clamp(-1, 1)[0].permute(1, 2, 0).cpu().numpy() + 1) / 2 * 255)
    return Image.fromarray(arr.round().astype(np.uint8))


# ============================================================
# DIRECT SUPPRESSION LOSS  (the objectness analog)
# ============================================================
def direct_suppression_loss(model, prompt_ids, prompt_attn, pixel_values, loc_ids):
    """
    Forward the prompt (image + 'detect all people') and read the next-token logits.
    Return log P(first generated token is a location token) = the model's "objectness".
    MINIMIZE this -> the model stops initiating a box -> no detection.
    """
    out = model(input_ids=prompt_ids, attention_mask=prompt_attn, pixel_values=pixel_values)
    logits = out.logits[0, -1, :].float()                 # (vocab,) predicts first gen token
    log_all = torch.logsumexp(logits, dim=-1)
    log_loc = torch.logsumexp(logits[loc_ids], dim=-1)
    return log_loc - log_all                               # log P(loc); minimize
    # Multi-object extension: teacher-force the GT box-start positions and sum the
    # loc-probabilities at each, instead of only position -1.


# ============================================================
# EoT + mask-aware compositing
# ============================================================
def apply_eot(patch01, mask01, cfg):
    if not cfg.use_eot:
        return patch01, mask01
    br = 1.0 + (torch.rand(1, device=patch01.device).item() - 0.5) * 2 * cfg.max_br_jitter
    p = (patch01 * br).clamp(0, 1)
    angle = (torch.rand(1).item() - 0.5) * 2 * cfg.max_angle
    return TF.rotate(p, angle), TF.rotate(mask01, angle)

def apply_patch_norm(pixel_values, patch01, mask01, box_cxcywh, cfg):
    S = cfg.img_size
    xc, yc, bw, bh = box_cxcywh
    # New patch method: centered square, side = patch_ratio * shortest GT side
    side = max(2, int(cfg.patch_ratio * min(bw * S, bh * S))); tw = th = side
    p_res = F.interpolate(patch01.unsqueeze(0), size=(th, tw), mode="bilinear", align_corners=False).squeeze(0)
    m_res = F.interpolate(mask01.unsqueeze(0),  size=(th, tw), mode="nearest").squeeze(0)
    p_norm = p_res * 2.0 - 1.0
    x1 = int(xc * S - tw / 2); y1 = int(yc * S - th / 2)
    ix1, iy1 = max(0, x1), max(0, y1); ix2, iy2 = min(S, x1 + tw), min(S, y1 + th)
    out = pixel_values.clone()
    if ix2 > ix1 and iy2 > iy1:
        ps = p_norm[:, (iy1-y1):(iy2-y1), (ix1-x1):(ix2-x1)]
        ms = m_res[:, (iy1-y1):(iy2-y1), (ix1-x1):(ix2-x1)]
        region = out[0, :, iy1:iy2, ix1:ix2]
        out[0, :, iy1:iy2, ix1:ix2] = (region * (1 - ms) + ps * ms).to(out.dtype)
    return out


# ============================================================
# MAIN
# ============================================================
def main():
    cfg = Config()
    os.makedirs(cfg.out_dir, exist_ok=True)
    log = open(os.path.join(cfg.out_dir, "direct_suppression_log.txt"), "w")
    def lp(s): print(s); log.write(s + "\n")

    lp(f"Device: {cfg.device} | EoT={cfg.use_eot}")
    lp(f"Loading {cfg.model_id} ...")
    processor = PaliGemmaProcessor.from_pretrained(cfg.model_id)
    _dtype = torch.float32 if "--verify-batch" in _sys.argv else torch.bfloat16   # fp32 for tight grad check
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        cfg.model_id, torch_dtype=_dtype).eval().to(cfg.device)
    for p in model.parameters():
        p.requires_grad_(False)

    tv  = TotalVariation()
    nps = NPSCalculator(cfg.palette).to(cfg.device)

    # location token ids  <loc0000>..<loc1023>
    loc_tokens = [f"<loc{i:04d}>" for i in range(1024)]
    loc_ids = processor.tokenizer.convert_tokens_to_ids(loc_tokens)
    unk = processor.tokenizer.unk_token_id
    loc_ids = torch.tensor([i for i in loc_ids if i is not None and i != unk and i >= 0],
                           device=cfg.device)
    lp(f"Resolved {loc_ids.numel()}/1024 location tokens")
    assert loc_ids.numel() > 900, "location tokens not resolving — check tokenizer / model id"

    # global prompt (same for every image; image-token count is fixed)
    dummy = Image.new("RGB", (16, 16))
    pin = processor(text=f"<image>{cfg.prompt}", images=dummy, return_tensors="pt").to(cfg.device)
    prompt_ids  = pin["input_ids"]
    prompt_attn = pin["attention_mask"]

    # ---- Dataset ----
    img_dir = os.path.join(cfg.base_dir, "images")
    lbl_dir = os.path.join(cfg.base_dir, "labels")
    adv_dir = os.path.join(cfg.base_dir, "adv_labels")
    _exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = sorted(f for f in glob.glob(os.path.join(img_dir, "*")) if f.lower().endswith(_exts))  # full unified_train (all ~1940)
    if "--verify-batch" in _sys.argv:
        files = files[:cfg.batch_size]                     # tiny set: just enough for grad check

    dataset = []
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
        pv = processor(text=f"<image>{cfg.prompt}", images=pil,
                       return_tensors="pt")["pixel_values"].to(cfg.device, model.dtype)
        gt_px = [v * cfg.img_size for v in cxcywh_to_xyxy_norm(h_box)]
        dataset.append({"pixel_values": pv, "h_box": h_box, "gt_px": gt_px})
    lp(f"Loaded {len(dataset)} images")

    # ---- Patch ----
    latent = torch.randn(3, cfg.patch_size, cfg.patch_size, device=cfg.device) * 0.05
    latent.requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=cfg.lr)
    mask_ones = torch.ones(1, cfg.patch_size, cfg.patch_size, device=cfg.device)

    def batched_suppression_logp(indices, patch01, eot=False):
        """log P(loc) per image in ONE batched forward. Every 448x448 prompt is identical
        length (prompt-only, no suffix), so input_ids stack with NO padding and no
        token_type_ids are needed (everything is prefix). Returns [B]."""
        pvs = []
        for i in indices:
            d = dataset[i]
            p, m = (apply_eot(patch01, mask_ones, cfg) if eot else (patch01, mask_ones))
            pvs.append(apply_patch_norm(d["pixel_values"], p, m, d["h_box"], cfg))
        pv = torch.cat(pvs, dim=0)                                    # [B,3,S,S]
        B = pv.shape[0]
        ids = prompt_ids.expand(B, -1)
        attn = prompt_attn.expand(B, -1)
        out = model(input_ids=ids, attention_mask=attn, pixel_values=pv)
        logits = out.logits[:, -1, :].float()                        # [B,V] predicts first gen token
        return torch.logsumexp(logits[:, loc_ids], dim=-1) - torch.logsumexp(logits, dim=-1)  # [B]

    @torch.no_grad()
    def evaluate(tag, use_patch=True, gray=False, white=False):
        evaded, iou_sum = 0, 0.0
        base = torch.sigmoid(latent)
        patch01 = torch.ones_like(base) if white else (torch.full_like(base, 0.5) if gray else base)
        n = len(dataset)
        # batched generation: every prompt is identical length -> stack with no padding,
        # greedy batched decoding is identical to per-image.
        for start in range(0, n, cfg.batch_size):
            batch = list(range(start, min(start + cfg.batch_size, n)))
            pvs = [apply_patch_norm(dataset[i]["pixel_values"], patch01, mask_ones, dataset[i]["h_box"], cfg)
                   if use_patch else dataset[i]["pixel_values"] for i in batch]
            pv = torch.cat(pvs, dim=0); B = pv.shape[0]
            ids = prompt_ids.expand(B, -1).contiguous(); attn = prompt_attn.expand(B, -1).contiguous()
            out = model.generate(input_ids=ids, attention_mask=attn, pixel_values=pv, max_new_tokens=128)
            for j, i in enumerate(batch):
                resp = processor.decode(out[j][ids.shape[1]:], skip_special_tokens=False)
                b = best_iou(resp, dataset[i]["gt_px"], cfg.img_size)
                iou_sum += b
                if b < cfg.iou_thresh: evaded += 1
            del out, pv
            if cfg.device == "cuda":
                torch.cuda.empty_cache()
        lp(f"  [{tag}] ASR={evaded/n*100:.1f}%  meanIoU={iou_sum/n:.3f}")
        return evaded / n * 100

    if "--verify-batch" in _sys.argv:
        idx = list(range(min(cfg.batch_size, len(dataset))))
        with torch.no_grad():
            p01 = torch.sigmoid(latent)
            per = []
            for i in idx:
                pv = apply_patch_norm(dataset[i]["pixel_values"], p01, mask_ones, dataset[i]["h_box"], cfg)
                per.append(float(direct_suppression_loss(model, prompt_ids, prompt_attn, pv, loc_ids)))
            bat = batched_suppression_logp(idx, p01, eot=False).tolist()
        lp("[VERIFY-FWD] per-image logP(loc): " + ", ".join(f"{v:+.3f}" for v in per))
        lp("[VERIFY-FWD] batched  logP(loc): " + ", ".join(f"{v:+.3f}" for v in bat))
        lp("[VERIFY-FWD] max|fwd diff| = " + f"{max(abs(a-b) for a,b in zip(per,bat)):.3e}")
        latent.grad = None
        for i in idx:
            p01 = torch.sigmoid(latent)
            pv = apply_patch_norm(dataset[i]["pixel_values"], p01, mask_ones, dataset[i]["h_box"], cfg)
            (direct_suppression_loss(model, prompt_ids, prompt_attn, pv, loc_ids) / len(idx)).backward()
        g1 = latent.grad.clone()
        latent.grad = None
        p01 = torch.sigmoid(latent)
        batched_suppression_logp(idx, p01, eot=False).mean().backward()
        g2 = latent.grad.clone()
        md = (g1 - g2).abs().max().item(); rel = md / (g1.abs().max().item() + 1e-9)
        lp(f"[VERIFY-BATCH] n={len(idx)}  max|grad diff|={md:.3e}  rel={rel:.3e}")
        log.close()
        return

    lp("\n--- Baselines ---")
    evaluate("clean (no patch)", use_patch=False)
    white_asr = evaluate("white patch", use_patch=True, white=True)
    evaluate("gray-patch (occlusion control)", use_patch=True, gray=True)

    lp(f"\nTraining DIRECT suppression | {cfg.epochs} epochs, batch={cfg.batch_size}\n")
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
            logp = batched_suppression_logp(batch, patch01, eot=True)   # [B], ONE forward
            logp.mean().backward()                                       # MINIMIZE mean log P(loc)
            running += logp.sum().item()
            patch01 = torch.sigmoid(latent)
            reg = cfg.tv_weight * tv(patch01) + cfg.nps_weight * nps(patch01)
            reg.backward()
            optimizer.step()

        if epoch % 10 == 0:
            lp(f"Ep {epoch:4d} | logP(loc)={running/len(dataset):+.4f} | reg={reg.item():.4f}")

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
                vis = apply_patch_norm(dataset[0]["pixel_values"], torch.sigmoid(latent),
                                       mask_ones, dataset[0]["h_box"], cfg)
                to_pil_from_norm(vis).save(os.path.join(cfg.out_dir, f"vis_ep{epoch:04d}.jpg"))
            if asr >= best_asr:
                best_asr = asr; since_best = 0
                torch.save(latent.detach().cpu(), os.path.join(cfg.out_dir, "best_patch_latent.pt"))
                lp(f"  * new best ASR {best_asr:.1f}% -> saved")

    lp(f"\nDone. Best direct-suppression ASR: {best_asr:.1f}%")
    log.close()


if __name__ == "__main__":
    main()