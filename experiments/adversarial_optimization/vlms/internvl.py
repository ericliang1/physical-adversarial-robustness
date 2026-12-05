"""
InternVL3 — DIRECT (existence-suppression) adversarial patch, EoT + TV + NPS.

InternVL3 is a DISTRIBUTED-grammar grounding VLM (free-form text box coords, like Qwen), so the
suppression analog is: teacher-force the model's OWN clean prefix up to the "[[" that opens the box
coordinates, then MINIMIZE log P(open the box) at that position -> the model stops emitting a box.

Image path is single-tile (crop_to_patches=False -> [1,3,448,448], ImageNet-normalized): the prompt
(256 <IMG_CONTEXT> tokens + text) is IDENTICAL across images, so batching stacks pixel_values (PaliGemma
style). Output format: `person[[x1, y1, x2, y2]]`, coords 0-1000.

VERIFY AT RUNTIME (printed):
  [CHECK A] normalize matches processor pixel_values (max|diff| ~ 0).
  [CHECK B] clean output contains "[[" and the extracted prefix anchors on it; open_ids resolve.
  [VERIFY-BATCH] batched vs per-image gradient (fp32) rel < 1e-3  (run with --verify-batch).
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import os, glob, re, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
import warnings

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from paths import UNIFIED_TRAIN
warnings.filterwarnings("ignore")


class Config:
    device      = "cuda" if torch.cuda.is_available() else "cpu"
    base_dir    = str(UNIFIED_TRAIN)
    model_id    = "OpenGVLab/InternVL3-2B-hf"
    out_dir     = "internvl_gate_suppression_results"   # naive gate-token suppression (P(<ref>/<box>))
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
    prompt      = "Please provide the bounding box coordinate of the region this sentence describes: <ref>person</ref>"
    coord_mode  = "norm1000"
    iou_thresh  = 0.5
    mode        = "direct"        # "direct" = naive: minimize P(<ref>/<box> gate token) | "empty" (CE Eq.8)
    empty_target= "There is no person in the image."
    use_eot     = True
    max_angle   = 20
    max_br_jitter = 0.10
    tv_weight   = 0.01
    nps_weight  = 0.01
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
        if p.dim() == 3: p = p.unsqueeze(0)
        return (torch.mean(torch.abs(p[:,:,:,:-1]-p[:,:,:,1:])) + torch.mean(torch.abs(p[:,:,:-1,:]-p[:,:,1:,:])))

class NPSCalculator(nn.Module):
    def __init__(self, palette):
        super().__init__(); self.palette = nn.Parameter(torch.tensor(palette).view(-1,3,1,1), requires_grad=False)
    def forward(self, patch):
        d = torch.sum((patch.unsqueeze(0)-self.palette)**2, dim=1); m,_ = torch.min(d, dim=0); return torch.mean(m)


def get_iou(b1, b2):
    if b1 is None or b2 is None: return 0.0
    xl,yt = max(b1[0],b2[0]),max(b1[1],b2[1]); xr,yb = min(b1[2],b2[2]),min(b1[3],b2[3])
    if xr<xl or yb<yt: return 0.0
    inter=(xr-xl)*(yb-yt); a1=(b1[2]-b1[0])*(b1[3]-b1[1]); a2=(b2[2]-b2[0])*(b2[3]-b2[1])
    return inter/float(a1+a2-inter+1e-8)

def cxcywh_to_xyxy_norm(box):
    xc,yc,w,h = box; return [xc-w/2,yc-h/2,xc+w/2,yc+h/2]

_BOX_RE = re.compile(r"\[\[?\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]")
def parse_detections(text, cfg):
    S = cfg.img_size; out = []
    for m in _BOX_RE.finditer(text):
        x1,y1,x2,y2 = (int(m.group(i)) for i in range(1,5))
        if cfg.coord_mode == "norm1000":
            out.append([x1/1000*S, y1/1000*S, x2/1000*S, y2/1000*S])
        else:
            out.append([x1,y1,x2,y2])
    return out

def best_iou(text, gt_px, cfg):
    return max((get_iou(b, gt_px) for b in parse_detections(text, cfg)), default=0.0)

def gt_to_target_str(gt_px, cfg):
    S = cfg.img_size; b = [int(round(v/S*1000)) for v in gt_px]
    return f"person[[{b[0]}, {b[1]}, {b[2]}, {b[3]}]]"


def apply_eot(patch01, mask01, cfg):
    if not cfg.use_eot: return patch01, mask01
    br = 1.0 + (torch.rand(1, device=patch01.device).item()-0.5)*2*cfg.max_br_jitter
    p = (patch01*br).clamp(0,1); angle = (torch.rand(1).item()-0.5)*2*cfg.max_angle
    return TF.rotate(p, angle), TF.rotate(mask01, angle)

def composite(base01, patch01, mask01, box_cxcywh, cfg):
    S = cfg.img_size; xc,yc,bw,bh = box_cxcywh
    side = max(2, int(cfg.patch_ratio*min(bw*S, bh*S)))
    p = F.interpolate(patch01.unsqueeze(0), size=(side,side), mode="bilinear", align_corners=False).squeeze(0)
    m = F.interpolate(mask01.unsqueeze(0), size=(side,side), mode="nearest").squeeze(0)
    x1 = int(xc*S - side/2); y1 = int(yc*S - side/2)
    ix1,iy1 = max(0,x1),max(0,y1); ix2,iy2 = min(S,x1+side),min(S,y1+side)
    out = base01.clone()
    if ix2>ix1 and iy2>iy1:
        ps = p[:, iy1-y1:iy2-y1, ix1-x1:ix2-x1]; ms = m[:, iy1-y1:iy2-y1, ix1-x1:ix2-x1]
        out[:, iy1:iy2, ix1:ix2] = out[:, iy1:iy2, ix1:ix2]*(1-ms) + ps*ms
    return out


def main():
    cfg = Config()
    os.makedirs(cfg.out_dir, exist_ok=True)
    log = open(os.path.join(cfg.out_dir, "internvl_direct_log.txt"), "w")
    def lp(s): print(s); log.write(s+"\n"); log.flush()

    lp(f"Device: {cfg.device} | mode={cfg.mode} | EoT={cfg.use_eot}")
    _dtype = torch.float32 if "--verify-batch" in sys.argv else torch.bfloat16
    proc = AutoProcessor.from_pretrained(cfg.model_id)
    model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, dtype=_dtype).eval().to(cfg.device)
    for p in model.parameters(): p.requires_grad_(False)
    tok = proc.tokenizer
    S = cfg.img_size
    mean = torch.tensor(proc.image_processor.image_mean, device=cfg.device).view(3,1,1)
    std  = torch.tensor(proc.image_processor.image_std, device=cfg.device).view(3,1,1)
    IMG_TOK = proc.image_token_id

    def to_pv(img01):                # [3,S,S] in [0,1] -> [1,3,S,S] normalized, model dtype
        return ((img01 - mean) / std).unsqueeze(0).to(model.dtype)

    # fixed prompt ids (single tile: identical for every image)
    dummy = Image.new("RGB", (S, S))
    _msgs = [{"role":"user","content":[{"type":"image"},{"type":"text","text":cfg.prompt}]}]
    _text = proc.apply_chat_template(_msgs, add_generation_prompt=True, tokenize=False)
    pin = proc(text=_text, images=[dummy], return_tensors="pt", crop_to_patches=False).to(cfg.device)
    prompt_ids  = pin["input_ids"]; prompt_attn = torch.ones_like(prompt_ids)
    lp(f"prompt_ids={tuple(prompt_ids.shape)}  n_image_tokens={int((prompt_ids==IMG_TOK).sum())}")

    # GATE tokens: InternVL opens a grounding with the dedicated <ref>/<box> special tokens (hybrid grammar,
    # like PaliGemma's <loc>). The naive suppression minimizes P(begin a grounding) = P(<ref>/<box>) at the
    # first-token decision (position -1). This is a SOFT choice (the model can refuse), unlike the grammar-forced
    # <box>->[[ transition, so it has a live gradient.
    _gate = [i for i in tok.convert_tokens_to_ids(["<ref>", "<box>"]) if i is not None and i >= 0]
    open_ids = torch.tensor(_gate, device=cfg.device)
    lp(f"[CHECK B-ids] gate tokens <ref>/<box> -> ids={_gate}")

    # empty (existence) objective: teacher-force a NO-DETECTION target and minimize its CE (paper Eq.8).
    _tgt = tok(cfg.empty_target, add_special_tokens=False, return_tensors="pt").input_ids.to(cfg.device)
    _tgt = torch.cat([_tgt, torch.tensor([[tok.eos_token_id]], device=cfg.device)], dim=1)
    ce_ids    = torch.cat([prompt_ids, _tgt], dim=1)
    ce_labels = torch.cat([torch.full_like(prompt_ids, -100), _tgt], dim=1)
    lp(f"[empty] target={cfg.empty_target!r}  target_len={_tgt.shape[1]}")

    tv = TotalVariation(); nps = NPSCalculator(cfg.palette).to(cfg.device)

    # ---- dataset ----
    img_dir = os.path.join(cfg.base_dir, "images"); lbl_dir = os.path.join(cfg.base_dir, "labels")
    _exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = sorted(f for f in glob.glob(os.path.join(img_dir, "*")) if f.lower().endswith(_exts))
    if "--verify-batch" in sys.argv: files = files[:cfg.batch_size]
    dataset = []; sanity = False
    for path in files:
        idn = os.path.splitext(os.path.basename(path))[0]; lpath = os.path.join(lbl_dir, f"{idn}.txt")
        if not os.path.exists(lpath): continue
        with open(lpath) as f: h_box = [float(x) for x in f.readline().split()[1:5]]
        pil = Image.open(path).convert("RGB").resize((S,S), Image.BICUBIC)
        img01 = torch.from_numpy(np.asarray(pil, np.float32)/255.0).permute(2,0,1).to(cfg.device)
        gt_px = [v*S for v in cxcywh_to_xyxy_norm(h_box)]

        if not sanity:               # [CHECK A] normalize matches processor
            ref = proc(text=_text, images=[pil], return_tensors="pt", crop_to_patches=False)["pixel_values"].to(cfg.device)
            diff = (to_pv(img01).float() - ref.float()).abs().max().item()
            lp(f"[CHECK A] pixel_values max|diff| = {diff:.5f}  (should be ~0)")
            assert diff < 5e-2, "normalize mismatch"; sanity = True

        if len(dataset) < 2:         # [CHECK B] clean opens a grounding; P(gate@-1) should be <1 (suppressible)
            with torch.no_grad():
                lg = model(input_ids=prompt_ids, attention_mask=prompt_attn, pixel_values=to_pv(img01)).logits[0, -1, :].float()
                pgate = float((torch.logsumexp(lg[open_ids], -1) - torch.logsumexp(lg, -1)).exp())
                out = model.generate(input_ids=prompt_ids, attention_mask=prompt_attn,
                                     pixel_values=to_pv(img01), max_new_tokens=40, do_sample=False)
            lp(f"  [CHECK B] clean={tok.decode(out[0][prompt_ids.shape[1]:], skip_special_tokens=False)[:70]!r}  P(gate@-1)={pgate:.4f}")
        dataset.append({"img01": img01, "box": h_box, "gt_px": gt_px})
    lp(f"Loaded {len(dataset)} images")

    latent = torch.randn(3, cfg.patch_size, cfg.patch_size, device=cfg.device)*0.05
    latent.requires_grad_(True)
    optim = torch.optim.Adam([latent], lr=cfg.lr)
    mask_ones = torch.ones(1, cfg.patch_size, cfg.patch_size, device=cfg.device)

    def patched_pv(d, patch01, eot=False):
        p,m = (apply_eot(patch01, mask_ones, cfg) if eot else (patch01, mask_ones))
        return to_pv(composite(d["img01"], p, m, d["box"], cfg))

    def direct_loss(d, pv):          # minimize log P(<ref>/<box> gate) at position -1 (naive gate suppression)
        logits = model(input_ids=prompt_ids, attention_mask=prompt_attn, pixel_values=pv).logits[0, -1, :].float()
        return torch.logsumexp(logits[open_ids], -1) - torch.logsumexp(logits, -1)

    def batched_empty_ce(indices, patch01, eot=False):
        """Stack pixel_values, teacher-force the fixed no-detection target, return mean CE (minimize)."""
        pv = torch.cat([patched_pv(dataset[i], patch01, eot) for i in indices], 0)
        B = pv.shape[0]
        ids = ce_ids.expand(B, -1); labels = ce_labels.expand(B, -1)
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pv, labels=labels).loss

    def batched_direct_logp(indices, patch01, eot=False):
        """log P(<ref>/<box> gate) per image at position -1. Prompt is fixed (single tile) -> stack pixel_values,
        share prompt_ids (PaliGemma-style). Returns [B]."""
        pv = torch.cat([patched_pv(dataset[i], patch01, eot) for i in indices], 0)
        B = pv.shape[0]; ids = prompt_ids.expand(B, -1); attn = torch.ones_like(ids)
        logits = model(input_ids=ids, attention_mask=attn, pixel_values=pv).logits[:, -1, :].float()
        return torch.logsumexp(logits[:, open_ids], dim=-1) - torch.logsumexp(logits, dim=-1)   # [B]

    @torch.no_grad()
    def evaluate(tag, use_patch=True, gray=False, white=False, print_first=False):
        evaded, iou_sum = 0, 0.0
        base = torch.sigmoid(latent)
        patch01 = torch.ones_like(base) if white else (torch.full_like(base,0.5) if gray else base)
        n = len(dataset)
        # batched generation: single-tile prompt is identical length -> stack, greedy == per-image
        for start in range(0, n, cfg.batch_size):
            idx = list(range(start, min(start+cfg.batch_size, n)))
            pvs = [patched_pv(dataset[i], patch01, eot=False) if use_patch else to_pv(dataset[i]["img01"]) for i in idx]
            pv = torch.cat(pvs, 0); B = pv.shape[0]
            ids = prompt_ids.expand(B, -1).contiguous(); attn = torch.ones_like(ids)
            out = model.generate(input_ids=ids, attention_mask=attn, pixel_values=pv, max_new_tokens=96, do_sample=False)
            for j,i in enumerate(idx):
                resp = tok.decode(out[j][ids.shape[1]:], skip_special_tokens=True)
                if print_first and i==0: lp(f"  [first clean output] {resp[:90]!r}")
                b = best_iou(resp, dataset[i]["gt_px"], cfg); iou_sum += b
                if b < cfg.iou_thresh: evaded += 1
            del out, pv
            if cfg.device == "cuda": torch.cuda.empty_cache()
        lp(f"  [{tag}] ASR={evaded/n*100:.1f}%  meanIoU={iou_sum/n:.3f}")
        return evaded/n*100

    if "--verify-batch" in sys.argv:
        idx = list(range(min(cfg.batch_size, len(dataset))))
        latent.grad = None
        if cfg.mode == "empty":
            for i in idx:
                (batched_empty_ce([i], torch.sigmoid(latent), eot=False)/len(idx)).backward()
            g1 = latent.grad.clone(); latent.grad = None
            ce = batched_empty_ce(idx, torch.sigmoid(latent), eot=False)
            lp(f"[VERIFY-FWD] batched CE={float(ce):.4f}  (gradient should be non-zero)")
            ce.backward()
        else:
            for i in idx:
                (direct_loss(dataset[i], patched_pv(dataset[i], torch.sigmoid(latent), eot=False))/len(idx)).backward()
            g1 = latent.grad.clone(); latent.grad = None
            batched_direct_logp(idx, torch.sigmoid(latent), eot=False).mean().backward()
        g2 = latent.grad.clone()
        md = (g1-g2).abs().max().item(); rel = md/(g1.abs().max().item()+1e-9)
        lp(f"[VERIFY-BATCH] mode={cfg.mode} n={len(idx)} |g1|max={g1.abs().max():.3e} max|grad diff|={md:.3e} rel={rel:.3e}")
        log.close(); return

    lp("\n--- Baselines ---")
    evaluate("clean (no patch)", use_patch=False, print_first=True)
    white_asr = evaluate("white patch", use_patch=True, white=True)
    evaluate("gray-patch (occlusion control)", use_patch=True, gray=True)

    lp(f"\nTraining InternVL3 direct suppression | {cfg.epochs} epochs, batch={cfg.batch_size}\n")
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
        perm = torch.randperm(len(dataset)).tolist(); running = 0.0
        for start in range(0, len(dataset), cfg.batch_size):
            batch = perm[start:start+cfg.batch_size]
            optim.zero_grad()
            patch01 = torch.sigmoid(latent)
            if cfg.mode == "empty":
                loss = batched_empty_ce(batch, patch01, eot=True)   # CE -> no-detection target
                loss.backward(); running += loss.item()*len(batch)  # MINIMIZE (make no-person likely)
            else:
                logp = batched_direct_logp(batch, patch01, eot=True)
                logp.mean().backward(); running += logp.sum().item()
            patch01 = torch.sigmoid(latent)
            reg = cfg.tv_weight*tv(patch01) + cfg.nps_weight*nps(patch01)
            reg.backward(); optim.step()
        if epoch % 10 == 0:
            tag = "CE(no-obj)" if cfg.mode == "empty" else "logP(open)"
            lp(f"Ep {epoch:4d} | {tag}={running/len(dataset):+.4f} | reg={reg.item():.4f}")
        if epoch % cfg.eval_every == 0:
            lp(f"--- Eval @ epoch {epoch} ---")
            asr = evaluate("adversarial", use_patch=True)
            lp(f"  Normal ASR={asr:.1f}%  Excess ASR (normal - white)={asr-white_asr:.1f}%")
            with torch.no_grad():
                p = torch.sigmoid(latent).detach().cpu()
                Image.fromarray((p.permute(1,2,0).numpy()*255).round().astype(np.uint8)).save(
                    os.path.join(cfg.out_dir, f"patch_ep{epoch:04d}.png"))
                # checkpoint on the eval grid so the released patch can be chosen on an
                # epoch schedule shared with every other model
                torch.save(latent.detach().cpu(),
                           os.path.join(cfg.out_dir, f"latent_epoch_{epoch:03d}.pt"))
            if asr >= best_asr:
                best_asr = asr; since_best = 0
                torch.save(latent.detach().cpu(), os.path.join(cfg.out_dir, "best_patch_latent.pt"))
                lp(f"  * new best ASR {best_asr:.1f}% -> saved")
    lp(f"\nDone. Best InternVL3 direct-suppression ASR: {best_asr:.1f}%")
    log.close()


if __name__ == "__main__":
    main()
