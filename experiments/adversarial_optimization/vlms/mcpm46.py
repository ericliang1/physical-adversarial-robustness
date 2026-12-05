"""
MiniCPM-V-4.6 — DIRECT (existence) suppression attack, the non-Qwen distributed-grammar data point.
====================================================================================================
MiniCPM-V-4.6 loads in transformers 5.12 (arch MiniCPMV4_6ForConditionalGeneration; its LM backbone is
Qwen3.5, its vision stack SigLIP + perceiver resampler). It emits boxes as FREE-FORM text coordinates
("[x1 y1 x2 y2]" in 0-1000), i.e. a distributed grammar with no dedicated gate token — so it belongs in
the Qwen category. This attack tests whether the existence-suppression objective removes the object
(gated-like) or only dislocates it (distributed-like, the prediction).

Differentiable pipeline (verified): image (3,448,448) -> mcpm_patchify -> pixel_values (1,3,14,14336),
SigLIP normalize (mean=std=0.5), layout reshape(3,32,14,32,14).permute(0,2,1,3,4).reshape(1,3,14,14336)
(max|diff| vs processor ~6e-8); gradient flows to the patch (verified). Commit token = the opening "[".

Reuses EoT/TV/NPS/composite from qwen3. GPU.
Usage: python mcpm46.py [--n 0] [--epochs 200] [--eval-every 20]
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import os, glob, re, argparse
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import FINAL_DATASETS, UNIFIED_TRAIN
import qwen3 as QN
from qwen3 import TotalVariation, NPSCalculator, apply_eot, composite, get_iou, cxcywh_to_xyxy_norm
from transformers import AutoModelForImageTextToText, AutoProcessor
import warnings; warnings.filterwarnings("ignore")

S = 448; P = 14; G = S // P


class Config:
    device = "cuda"
    model_id = "openbmb/MiniCPM-V-4_6"
    img_size = S
    epochs = int(os.environ.get("EPOCHS", "500"))        # MAX; early-stops on convergence
    patience = int(os.environ.get("PATIENCE", "100"))   # stop after N epochs w/o a new best
    eval_every = 20
    batch_size = 8
    lr = float(os.environ.get("LR", "0.01"))
    patch_size = 160
    patch_ratio = 0.5
    prompt = ("Locate the person. Output ONLY the bounding box [x1, y1, x2, y2] in 0-1000 normalized "
              "coordinates, nothing else.")
    iou_thresh = 0.5
    coord_mode = "mcpm"          # free-form, auto-scale
    use_eot = True
    max_angle = 20
    max_br_jitter = 0.10
    tv_weight = 0.01
    nps_weight = 0.01
    palette = QN.Config.palette


_NUM_RE = re.compile(r'-?\d+\.?\d*')


def parse_detections(text, cfg=None):
    """Robust free-form box parse: first 4 numbers, auto-scale (0-1 / 0-1000 / pixels)."""
    nums = _NUM_RE.findall(text)
    if len(nums) < 4:
        return []
    v = [float(x) for x in nums[:4]]
    mx = max(v)
    sc = S if mx <= 1.5 else (S / 1000.0 if mx <= 1000 else 1.0)
    b = [v[0] * sc, v[1] * sc, v[2] * sc, v[3] * sc]
    if b[2] <= b[0] or b[3] <= b[1]:            # not a valid box
        return []
    return [b]


def best_iou(text, gt_px, cfg=None):
    return max((get_iou(b, gt_px) for b in parse_detections(text)), default=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--eval-every", type=int,
                    default=int(os.environ.get("EVAL_EVERY", "25")))   # 25 keeps the multiple-of-50 grid; 20 would not
    ap.add_argument("--out", default=None)
    ap.add_argument("--objective", choices=["sup", "loc"], default="sup",
                    help="sup=existence suppression (min P(open)); loc=dislocalization (CE ascent on GT box)")
    args = ap.parse_args()
    cfg = Config(); cfg.epochs = args.epochs; cfg.eval_every = args.eval_every
    obj = args.objective
    out_dir = args.out or f"mcpm46_out"   # repo-local so promote can find best_patch.pt
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "log.txt"), "w")
    def lp(s): print(s, flush=True); log.write(str(s) + "\n"); log.flush()

    lp(f"=== MiniCPM-V-4.6 {'localization (dislocalization)' if obj == 'loc' else 'direct suppression'} | epochs={cfg.epochs} ===")
    proc = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        cfg.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(cfg.device)
    for p in model.parameters(): p.requires_grad_(False)
    tok = proc.tokenizer
    mean = torch.tensor([0.5, 0.5, 0.5], device=cfg.device).view(3, 1, 1); std = mean
    tv = TotalVariation(); nps = NPSCalculator(cfg.palette).to(cfg.device)
    gen_cfg = dict(max_new_tokens=48, do_sample=False)

    def mcpm_patchify(img01):                     # (3,S,S) -> (1,3,14,14336), verified layout
        x = (img01 - mean) / std
        return x.reshape(3, G, P, G, P).permute(0, 2, 1, 3, 4).reshape(3, P, G * G * P).unsqueeze(0)

    def batched_patchify(imgs):                   # (B,3,S,S) -> (1,3,14,B*14336); == concat of per-image patchify
        B = imgs.shape[0]
        x = (imgs - mean) / std
        return x.reshape(B, 3, G, P, G, P).permute(1, 3, 0, 2, 4, 5).reshape(3, P, B * G * G * P).unsqueeze(0)

    def first_ids(strings):
        ids = []
        for s in strings:
            e = tok(s, add_special_tokens=False).input_ids
            if e: ids.append(e[0])
        return sorted(set(ids))
    open_ids = torch.tensor(first_ids(["[", " [", "[5", "[1", "[2", "[3", "[4", "[6", "[7", "[8", "[9", "[0"]),
                            device=cfg.device)
    lp(f"open_ids (box '[') = {open_ids.tolist()} -> {[tok.decode([i]) for i in open_ids.tolist()]}")

    def build_inputs(pil):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg.prompt}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return proc(text=[text], images=[pil], return_tensors="pt").to(cfg.device)

    def gt_to_target_str(gt_px):                  # MiniCPM output format: "[x1, y1, x2, y2]" in 0-1000
        x1, y1, x2, y2 = [int(round(v / S * 1000)) for v in gt_px]
        return f"[{x1}, {y1}, {x2}, {y2}]"

    # ---- datasets: TRAIN on unified_train, EVAL on validation (paper protocol) ----
    def build_dataset(pairs, tag):
        out = []; checked = False
        for path, lpath in pairs:
            h = [float(x) for x in open(lpath).readline().split()[1:5]]
            pil = Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)
            img01 = torch.from_numpy(np.asarray(pil, np.float32) / 255.).permute(2, 0, 1).to(cfg.device)
            gt_px = [v * S for v in cxcywh_to_xyxy_norm(h)]
            enc = build_inputs(pil)
            if not checked:
                ref = enc["pixel_values"].float(); mine = mcpm_patchify(img01).float()
                dd = (mine - ref).abs().max().item() if mine.shape == ref.shape else 1e9
                lp(f"[CHECK {tag}] patchify max|diff|={dd:.2e} | input_len={enc['input_ids'].shape[1]}")
                assert dd < 1e-2, "patchify mismatch"; checked = True
            tgt_ids = tok(gt_to_target_str(gt_px), add_special_tokens=False, return_tensors="pt").input_ids.to(cfg.device)
            out.append({"img01": img01, "box": h, "gt_px": gt_px, "tgt_ids": tgt_ids,
                        "input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                        "target_sizes": enc["target_sizes"]})
        lp(f"Loaded {len(out)} {tag} images")
        return out
    tr_img = os.path.join(str(UNIFIED_TRAIN), "images"); tr_lbl = os.path.join(str(UNIFIED_TRAIN), "labels")
    train_pairs = []
    for f in sorted(glob.glob(os.path.join(tr_img, "*.jpg"))):
        lp_ = os.path.join(tr_lbl, os.path.splitext(os.path.basename(f))[0] + ".txt")
        if os.path.exists(lp_): train_pairs.append((f, lp_))
    val_pairs = []
    for ds in ["coco", "voc", "advtshirt"]:
        for f in sorted(glob.glob(os.path.join(str(FINAL_DATASETS), "validation", ds, "images", "*.jpg"))):
            lp_ = f.replace("/images/", "/labels/").replace(".jpg", ".txt")
            if os.path.exists(lp_): val_pairs.append((f, lp_))
    if args.n:                                    # smoke: cap both
        train_pairs = train_pairs[:args.n]; val_pairs = val_pairs[:max(12, args.n // 3)]
    train_dataset = build_dataset(train_pairs, "train")
    val_dataset = build_dataset(val_pairs, "val")

    latent = (torch.randn(3, cfg.patch_size, cfg.patch_size, device=cfg.device) * 0.05).requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=cfg.lr)
    mask1 = torch.ones(1, cfg.patch_size, cfg.patch_size, device=cfg.device)

    def pv_of(d, patch01, eot=False):
        p, m = (apply_eot(patch01, mask1, cfg) if eot else (patch01, mask1))
        img = composite(d["img01"], p, m, d["box"], cfg)
        return mcpm_patchify(img).to(model.dtype)

    def batched_logp(indices, patch01, eot=False):
        # composite each image (per-image box), then ONE batched patchify -> (1,3,14,B*14336)
        imgs = []
        for i in indices:
            d = train_dataset[i]
            p, m = (apply_eot(patch01, mask1, cfg) if eot else (patch01, mask1))
            imgs.append(composite(d["img01"], p, m, d["box"], cfg))           # (3,S,S)
        pv = batched_patchify(torch.stack(imgs, 0)).to(model.dtype)
        ids = torch.cat([train_dataset[i]["input_ids"] for i in indices], 0)
        am = torch.cat([train_dataset[i]["attention_mask"] for i in indices], 0)
        ts = torch.cat([train_dataset[i]["target_sizes"] for i in indices], 0)
        logits = model(input_ids=ids, attention_mask=am, pixel_values=pv, target_sizes=ts).logits[:, -1, :].float()
        return torch.logsumexp(logits[:, open_ids], -1) - torch.logsumexp(logits, -1)      # log P(open '['), (B,)

    def batched_loc_ce(indices, patch01, eot=False):
        # DISLOCALIZATION: teacher-force the GT box string, CE on its tokens -> MAXIMIZE (untargeted ascent)
        imgs, seqs = [], []
        for i in indices:
            d = train_dataset[i]
            p, m = (apply_eot(patch01, mask1, cfg) if eot else (patch01, mask1))
            imgs.append(composite(d["img01"], p, m, d["box"], cfg))
            seqs.append(torch.cat([d["input_ids"], d["tgt_ids"]], dim=1)[0])       # (L0 + T,)
        pv = batched_patchify(torch.stack(imgs, 0)).to(model.dtype)
        lens = [s.shape[0] for s in seqs]; Lmax, B = max(lens), len(indices)
        pad_id = tok.pad_token_id or 0
        ids = torch.full((B, Lmax), pad_id, dtype=seqs[0].dtype, device=cfg.device)
        am = torch.zeros((B, Lmax), dtype=torch.long, device=cfg.device)
        for b in range(B): ids[b, :lens[b]] = seqs[b]; am[b, :lens[b]] = 1
        ts = torch.cat([train_dataset[i]["target_sizes"] for i in indices], 0)
        logits = model(input_ids=ids, attention_mask=am, pixel_values=pv, target_sizes=ts).logits
        L0 = train_dataset[indices[0]]["input_ids"].shape[1]                        # prompt length (constant)
        ces = []
        for b, i in enumerate(indices):
            tgt = train_dataset[i]["tgt_ids"][0]; T = tgt.shape[0]
            ces.append(F.cross_entropy(logits[b, L0 - 1:L0 - 1 + T, :].float(), tgt))
        return torch.stack(ces)                                                    # (B,) CE per image; maximize

    @torch.no_grad()
    def generate(d, patch01=None, white=False, gray=False):
        if patch01 is None and not white and not gray:
            pv = mcpm_patchify(d["img01"]).to(model.dtype)
        else:
            base = torch.sigmoid(latent)
            p = torch.ones_like(base) if white else (torch.full_like(base, 0.5) if gray else patch01)
            pv = pv_of(d, p, eot=False)
        out = model.generate(input_ids=d["input_ids"], attention_mask=d["attention_mask"],
                             pixel_values=pv, target_sizes=d["target_sizes"], **gen_cfg)
        return tok.decode(out[0][d["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def evaluate(tag, mode="adv"):
        # mode: clean / white / gray / adv ; decompose existence
        supp = malf = disl = 0; n = 0
        base = torch.sigmoid(latent)
        for k, d in enumerate(val_dataset):
            if mode == "clean": resp = generate(d)
            elif mode == "white": resp = generate(d, white=True)
            elif mode == "gray": resp = generate(d, gray=True)
            else: resp = generate(d, patch01=base)
            n += 1
            dets = parse_detections(resp)
            nums = _NUM_RE.findall(resp)
            if dets:
                if get_iou(dets[0], d["gt_px"]) < cfg.iou_thresh: disl += 1
            elif 0 < len(nums) < 4:
                malf += 1                                  # partial/broken coordinates
            else:
                supp += 1                                  # no coordinates emitted -> true suppression
        casr = (supp + malf + disl) / n * 100
        lp(f"  [{tag}] cASR={casr:.1f}%  | true-supp={supp/n*100:.1f}%  malformed={malf/n*100:.1f}%  "
           f"disloc={disl/n*100:.1f}%  (n={n})")
        return casr

    lp("\n--- baselines ---")
    evaluate("clean", "clean")
    white_casr = evaluate("white patch", "white")

    lp(f"\n--- training ({cfg.epochs} epochs, batch {cfg.batch_size}) ---")
    best = -1.0
    since_best = 0
    # survive an interruption: pick up from the newest checkpoint rather than epoch 1
    from resume import resume_start
    _resume_start = resume_start(out_dir, latent)
    for epoch in range(_resume_start, cfg.epochs + 1):
        if since_best >= cfg.patience:
            print(f"CONVERGED: no improvement in {cfg.patience} epochs "
                  f"(stopping at epoch {epoch-1} of max {cfg.epochs})", flush=True)
            break
        since_best += 1
        perm = torch.randperm(len(train_dataset)).tolist(); running = 0.0
        for st in range(0, len(train_dataset), cfg.batch_size):
            batch = perm[st:st + cfg.batch_size]
            optimizer.zero_grad()
            patch01 = torch.sigmoid(latent)
            if obj == "loc":                                              # DISLOCALIZATION: ascent on GT-box CE
                ce = batched_loc_ce(batch, patch01, eot=cfg.use_eot)      # (B,)
                (-ce.mean()).backward(); running += ce.sum().item()
            else:                                                         # SUPPRESSION: descent on log P(open)
                logp = batched_logp(batch, patch01, eot=cfg.use_eot)
                logp.mean().backward(); running += logp.sum().item()
            patch01 = torch.sigmoid(latent)
            reg = cfg.tv_weight * tv(patch01) + cfg.nps_weight * nps(patch01)
            reg.backward(); optimizer.step()
        if epoch % 10 == 0:
            lp(f"Ep {epoch:4d} | {'CE(box)' if obj == 'loc' else 'logP(open)'}={running/len(train_dataset):+.4f}")
        if epoch % cfg.eval_every == 0:
            metric = evaluate(f"adv @ ep{epoch}", "adv")                  # cASR (higher = stronger attack)
            with torch.no_grad():                                          # dump patch PNG each eval
                pimg = (torch.sigmoid(latent).detach().cpu().permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                Image.fromarray(pimg).save(os.path.join(out_dir, f"patch_ep{epoch:04d}.png"))
                # checkpoint on the eval grid so the released patch can be chosen on an
                # epoch schedule shared with every other model
                torch.save(latent.detach().cpu(),
                           os.path.join(out_dir, f"latent_epoch_{epoch:03d}.pt"))
            if metric >= best:
                best = metric; since_best = 0
                torch.save(latent.detach().cpu(), os.path.join(out_dir, "best_patch.pt"))
                Image.fromarray(pimg).save(os.path.join(out_dir, "best_patch.png"))
    lp(f"\nDONE MiniCPM-V-4.6 [{obj}]: best cASR={best:.1f}%  (white floor cASR {white_casr:.1f}%)")
    log.close()


if __name__ == "__main__":
    main()
