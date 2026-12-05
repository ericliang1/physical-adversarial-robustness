#!/usr/bin/env python3
"""
Causal activation patching of the DECISION token (existence gate) — the causal counterpart to the
correlational probe, which has been archived (archive/probe_era/).

For each VLM we take, per validation image (person present), the decision-token (last prompt position)
residual at every decoder layer under CLEAN and ADVERSARIAL (suppression-patch) inputs, then intervene:

  INDUCTION  (clean image, patch in the ADV residual): does existence get SUPPRESSED?  -> gated: yes; distributed: ~no
  RESTORATION(adv image,  patch in the CLEAN residual): does existence get RESTORED?    -> gated: yes
  CONTROL    (patch a non-decision position): should be ~0 (specificity).

existence := a valid person box is emitted (len(parse_detections(text)) > 0).
Collection uses forward HOOKS (raw per-layer residual) so the stored vector exactly matches the patch
site; the patch hook overwrites output[:, pos, :] only on the PREFILL pass (seq>1), then greedy-generate.

Writes results/records/patch_<model>.npz (per-image booleans per layer) + results/tables/causal_patching.csv.
Usage: python vlm_wrappers.py --model internvl|qwen3|pali|mcpm46|lfm25 [--n-sweep 60] [--phase all|sweep|final]
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import os, sys, csv, argparse
import glob
from pathlib import Path
import numpy as np
import re
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from paths import PATCHES, RECORDS, FINAL_DATASETS


# ---------------------------------------------------------------------------------
# Dataset loader, lifted verbatim from the archived mech_probe.py so the causal path has
# no dependency on probe code. Behaviour is unchanged.
# ---------------------------------------------------------------------------------
def load_items(root, datasets, n=0, exclude_adv=False):
    items = []
    for ds in datasets:
        img_dir = Path(root) / ds / "images"; lbl_dir = Path(root) / ds / "labels"
        if not img_dir.is_dir():
            # unified_train is flat; exclude_adv skips AdvTshirt-derived images (those with an
            # adv_labels entry) so the CLEAN probe training set has no already-patched people.
            img_dir = Path(root) / "images"; lbl_dir = Path(root) / "labels"; adv_dir = Path(root) / "adv_labels"
            for path in sorted(glob.glob(str(img_dir / "*"))):
                idn = Path(path).stem; lp = lbl_dir / f"{idn}.txt"
                if not lp.exists():
                    continue
                if exclude_adv and (adv_dir / f"{idn}.txt").exists():
                    continue
                items.append((path, str(lp)))
            break
        for path in sorted(glob.glob(str(img_dir / "*"))):
            idn = Path(path).stem; lp = lbl_dir / f"{idn}.txt"
            if lp.exists():
                items.append((path, str(lp)))
    if n:
        items = items[:n]
    return items
S = 448


# --------------------------------------------------------------- generic layer finder + hooks
def find_layers(model):
    n = None
    try:
        n = model.config.get_text_config().num_hidden_layers
    except Exception:
        for attr in ("text_config", "llm_config", "language_config"):
            c = getattr(model.config, attr, None)
            if c is not None and hasattr(c, "num_hidden_layers"):
                n = c.num_hidden_layers; break
    if n is not None:
        for m in model.modules():
            if isinstance(m, nn.ModuleList) and len(m) == n:
                return m, n
    # fallback (custom archs, e.g. MiniCPM): longest decoder-like ModuleList
    cands = [m for m in model.modules() if isinstance(m, nn.ModuleList) and len(m) >= 12]
    if cands:
        ml = max(cands, key=len)
        return ml, len(ml)
    raise RuntimeError("decoder ModuleList not found")


def collect_residuals(model, layers, kwargs, positions):
    """One forward with recording hooks -> tensor [N_layers, len(positions), hidden] of raw residuals.
    `positions` is a list of sequence indices (e.g. [-1, ctrl])."""
    store = [None] * len(layers)
    handles = []
    for i, lyr in enumerate(layers):
        def mk(i):
            def hook(mod, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                store[i] = torch.stack([t[:, p, :] for p in positions], 1).detach().clone()  # [1,P,hid]
            return hook
        handles.append(lyr.register_forward_hook(mk(i)))
    with torch.no_grad():
        model(**kwargs)
    for h in handles:
        h.remove()
    return torch.cat(store, 0).float().cpu()          # [N_layers, P, hidden]


class patch_hook:
    """Context manager: overwrite layer L's residual at `pos` with `vec` on the PREFILL pass only."""
    def __init__(self, layer, pos, vec):
        self.layer, self.pos, self.vec, self.h = layer, pos, vec, None

    def __enter__(self):
        def hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if t.shape[1] > 1:                        # prefill only (not per-token generation)
                t = t.clone()
                t[:, self.pos, :] = self.vec.to(t.dtype).to(t.device)
            return (t,) + out[1:] if isinstance(out, tuple) else t
        self.h = self.layer.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


class multi_patch_hook:
    """Overwrite a SET of positions at layer L with given vectors, on the PREFILL pass only."""
    def __init__(self, layer, pos_list, vecs):
        self.layer, self.pos = layer, list(pos_list)
        self.vecs = vecs                                  # tensor [len(pos_list), hidden]
        self.h = None

    def __enter__(self):
        def hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if t.shape[1] > 1 and self.pos:               # prefill only
                t = t.clone()
                idx = torch.tensor(self.pos, device=t.device)
                t[:, idx, :] = self.vecs.to(t.dtype).to(t.device)
            return (t,) + out[1:] if isinstance(out, tuple) else t
        self.h = self.layer.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


def collect_at_layer(model, layer, kwargs, positions):
    """One forward; return residual [len(positions), hidden] at a single layer's output for `positions`."""
    store = {}
    def hook(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        store["v"] = torch.stack([t[0, p, :] for p in positions], 0).detach().clone()
    h = layer.register_forward_hook(hook)
    with torch.no_grad():
        model(**kwargs)
    h.remove()
    return store["v"].float()                             # [P, hidden]


# --------------------------------------------------------------- per-model builders
def build(key):
    dev = "cuda"
    import transformers
    from transformers import AutoProcessor, AutoModelForImageTextToText
    if key == "qwen3":
        import qwen3 as Q
        cfg = Q.Config(); proc = AutoProcessor.from_pretrained(cfg.model_id)
        model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16).eval().to(dev)
        ip = proc.image_processor
        PS = getattr(ip, "patch_size", 16); MS = getattr(ip, "merge_size", 2); TPS = getattr(ip, "temporal_patch_size", 2)
        mean = torch.tensor(ip.image_mean, device=dev); std = torch.tensor(ip.image_std, device=dev)
        mask1 = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)

        def fkw(pil, box, patch01):
            p448 = pil.resize((S, S), Image.BICUBIC)
            img01 = torch.from_numpy(np.asarray(p448, np.float32) / 255.).permute(2, 0, 1).to(dev)
            msg = [{"role": "user", "content": [{"type": "image", "image": p448}, {"type": "text", "text": cfg.prompt}]}]
            text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            gi = proc(text=[text], images=[p448], return_tensors="pt").to(dev)
            src = img01 if patch01 is None else Q.composite(img01, patch01, mask1, box, cfg)
            pv, _ = Q.qwen_patchify(src, mean, std, PS, MS, TPS)
            kw = dict(input_ids=gi["input_ids"], attention_mask=torch.ones_like(gi["input_ids"]),
                      pixel_values=pv.to(model.dtype), image_grid_thw=gi["image_grid_thw"])
            if gi.get("mm_token_type_ids") is not None:
                kw["mm_token_type_ids"] = gi["mm_token_type_ids"]
            return kw
        parse = lambda t: len(Q.parse_detections(t, cfg)) > 0
        biou = lambda t, gt: max((Q.get_iou(b, gt) for b in Q.parse_detections(t, cfg)), default=0.0)
        gtpx = lambda box: [v * S for v in Q.cxcywh_to_xyxy_norm(box)]
        gate_ids = None
    elif key == "internvl":
        import internvl as IV
        cfg = IV.Config(); proc = AutoProcessor.from_pretrained(cfg.model_id)
        model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, dtype=torch.bfloat16).eval().to(dev)
        mean = torch.tensor(proc.image_processor.image_mean, device=dev).view(3, 1, 1)
        std = torch.tensor(proc.image_processor.image_std, device=dev).view(3, 1, 1)
        mask1 = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
        dummy = Image.new("RGB", (S, S))
        _t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg.prompt}]}],
                                      add_generation_prompt=True, tokenize=False)
        pin = proc(text=_t, images=[dummy], return_tensors="pt", crop_to_patches=False).to(dev)
        pids = pin["input_ids"]

        def fkw(pil, box, patch01):
            img01 = torch.from_numpy(np.asarray(pil.resize((S, S), Image.BICUBIC), np.float32) / 255.).permute(2, 0, 1).to(dev)
            if patch01 is not None:
                img01 = IV.composite(img01, patch01, mask1, box, cfg)
            pv = ((img01 - mean) / std).unsqueeze(0).to(model.dtype)
            return dict(input_ids=pids, attention_mask=torch.ones_like(pids), pixel_values=pv)
        parse = lambda t: len(IV.parse_detections(t, cfg)) > 0
        biou = lambda t, gt: max((IV.get_iou(b, gt) for b in IV.parse_detections(t, cfg)), default=0.0)
        gtpx = lambda box: [v * S for v in IV.cxcywh_to_xyxy_norm(box)]
        gate_ids = [i for i in proc.tokenizer.convert_tokens_to_ids(["<ref>", "<box>"]) if i is not None and i >= 0]
    elif key == "pali":
        import pali_helpers as P
        from transformers import PaliGemmaProcessor, PaliGemmaForConditionalGeneration
        cfg = P.Config(); proc = PaliGemmaProcessor.from_pretrained(cfg.model_id)
        model = PaliGemmaForConditionalGeneration.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16).eval().to(dev)
        mask1 = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)

        def fkw(pil, box, patch01):
            p448 = pil.resize((S, S), Image.BICUBIC)
            enc = proc(text=f"<image>{cfg.prompt}", images=p448, return_tensors="pt")
            pv = enc["pixel_values"].to(dev).to(model.dtype)
            if patch01 is not None:
                pv = P.apply_patch_norm(pv, patch01, mask1, box, cfg)
            return dict(input_ids=enc["input_ids"].to(dev), attention_mask=torch.ones_like(enc["input_ids"]).to(dev),
                        pixel_values=pv)
        parse = lambda t: ("<loc" in t) and ("person" in t.lower() or "<loc" in t)   # existence = loc tokens emitted
        biou = gtpx = None                       # loc-restoration targets the distributed models
        gate_ids = None
    elif key == "mcpm46":
        import mcpm46 as MM
        from qwen3 import composite as _mc, get_iou as _giou, cxcywh_to_xyxy_norm as _cxc
        cfg = MM.Config(); P_ = 14; G_ = S // P_
        proc = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            cfg.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(dev)
        mask1 = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
        mmean = torch.tensor([.5, .5, .5], device=dev).view(3, 1, 1)
        def _pf(img01):
            x = (img01 - mmean) / mmean
            return x.reshape(3, G_, P_, G_, P_).permute(0, 2, 1, 3, 4).reshape(3, P_, G_*G_*P_).unsqueeze(0).to(model.dtype)
        def fkw(pil, box, patch01):
            p448 = pil.resize((S, S), Image.BICUBIC)
            img01 = torch.from_numpy(np.asarray(p448, np.float32) / 255.).permute(2, 0, 1).to(dev)
            if patch01 is not None:
                img01 = _mc(img01, patch01, mask1, box, cfg)
            t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg.prompt}]}],
                                         tokenize=False, add_generation_prompt=True)
            gi = proc(text=[t], images=[p448], return_tensors="pt").to(dev)
            return dict(input_ids=gi["input_ids"], attention_mask=torch.ones_like(gi["input_ids"]),
                        pixel_values=_pf(img01), target_sizes=gi["target_sizes"])
        parse = lambda t: len(MM.parse_detections(t, cfg)) > 0
        biou = lambda t, gt: max((_giou(b, gt) for b in MM.parse_detections(t, cfg)), default=0.0)
        gtpx = lambda box: [v * S for v in _cxc(box)]
        gate_ids = None
    elif key == "lfm25":
        # LFM2.5-VL takes PRE-PATCHIFIED pixel_values (tiles, 1024, 768) plus a pixel_attention_mask
        # and spatial_shapes, rather than a [B,3,H,W] tensor. build_pixel_values reproduces the
        # processor's layout exactly (verified in lfm25 [CHECK A], max|diff| ~ 6e-08); the
        # intra-patch element order is (patch_h, patch_w, channel), which is the load-bearing detail.
        import lfm25 as LF
        cfg = LF.Config()
        proc = AutoProcessor.from_pretrained(cfg.model_id)
        model = transformers.Lfm2VlForConditionalGeneration.from_pretrained(
            cfg.model_id, dtype=torch.bfloat16).eval().to(dev)
        mask1 = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
        _dummy = Image.new("RGB", (S, S))
        _kw0 = proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": _dummy},
                                          {"type": "text", "text": cfg.prompt}]}],
            add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt").to(dev)
        _PVM, _SP = _kw0["pixel_attention_mask"], _kw0["spatial_shapes"]

        def fkw(pil, box, patch01):
            p448 = pil.resize((S, S), Image.BICUBIC)
            img01 = torch.from_numpy(np.asarray(p448, np.float32) / 255.).permute(2, 0, 1).to(dev)
            if patch01 is not None:
                img01 = LF.composite(img01, patch01, mask1, box, cfg)
            ids = _kw0["input_ids"]
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                        pixel_values=LF.build_pixel_values(img01, cfg, model.dtype),
                        pixel_attention_mask=_PVM, spatial_shapes=_SP)

        parse = lambda t: len(LF.parse_detections(t, cfg)) > 0
        biou = lambda t, gt: max((LF.get_iou(b, gt) for b in LF.parse_detections(t, cfg)),
                                 default=0.0)
        gtpx = lambda box: [v * S for v in LF.cxcywh_to_xyxy_norm(box)]
        gate_ids = None
    else:
        raise ValueError(key)

    for p in model.parameters():
        p.requires_grad_(False)
    layers, N = find_layers(model)
    tok = proc.tokenizer
    img_tok = (getattr(model.config, "image_token_id", None) or
               getattr(model.config, "image_token_index", None) or
               getattr(proc, "image_token_id", None))
    # MiniCPM prefixes a prose preamble ("Of course, I will locate the person...") before the box, so a
    # 32-token budget truncates it mid-coordinate and the box fails to parse -> spurious "erasure".
    # Its canonical eval (mcpm46.py:101) uses 48; match that. Gated VLMs emit short box tokens.
    maxnew = 48 if key in ("qwen3", "mcpm46", "lfm25") else 32

    @torch.no_grad()
    def gen_exist(kwargs, layer=None, vec=None, pos=-1):
        ctx = patch_hook(layers[layer], pos, vec) if layer is not None else None
        if ctx: ctx.__enter__()
        out = model.generate(**kwargs, max_new_tokens=maxnew, do_sample=False)
        if ctx: ctx.__exit__()
        text = tok.decode(out[0][kwargs["input_ids"].shape[1]:], skip_special_tokens=False)
        return parse(text)

    @torch.no_grad()
    def gen_text(kwargs, layer=None, vec=None, pos=-1):
        ctx = patch_hook(layers[layer], pos, vec) if layer is not None else None
        if ctx: ctx.__enter__()
        out = model.generate(**kwargs, max_new_tokens=maxnew, do_sample=False)
        if ctx: ctx.__exit__()
        return tok.decode(out[0][kwargs["input_ids"].shape[1]:], skip_special_tokens=False)

    @torch.no_grad()
    def gen_exist_multi(kwargs, layer, pos_list, vecs):
        if pos_list:
            with multi_patch_hook(layers[layer], pos_list, vecs):
                out = model.generate(**kwargs, max_new_tokens=maxnew, do_sample=False)
        else:
            out = model.generate(**kwargs, max_new_tokens=maxnew, do_sample=False)
        return parse(tok.decode(out[0][kwargs["input_ids"].shape[1]:], skip_special_tokens=False))

    return dict(model=model, layers=layers, N=N, fkw=fkw, parse=parse, gen_exist=gen_exist,
                gen_exist_multi=gen_exist_multi, gen_text=gen_text, collect_at=collect_at_layer,
                biou=biou, gtpx=gtpx,
                gate_ids=gate_ids, cfg=cfg, tok=tok, key=key, dev=dev, img_tok=img_tok)


def score_box(text, box, B, tau=0.5):
    """Is the generated text a correct box for `box` (cxcywh norm)?  1.0 / 0.0.

    THE ONE READOUT. Every conditional rate in the project is this predicate: the model's own box at
    IoU >= tau against the same ground truth, for a YOLO head and a language decoder alike.

    PaliGemma2 needs its own branch and it is easy to miss: build() sets biou = gtpx = None for it,
    because it emits a dedicated <locNNNN> vocabulary (1024 bins, order ymin/xmin/ymax/xmax) rather
    than coordinate text. Calling B["biou"] on it silently returns 0 for every image — clean accuracy
    reads 0% and looks like a broken model rather than a broken scorer.
    """
    if box is None:
        return 0.0
    if B["key"] == "pali":
        locs = re.findall(r"<loc(\d{4})>", text)
        if len(locs) < 4:
            return 0.0
        ymin, xmin, ymax, xmax = [int(v) / 1024.0 for v in locs[:4]]
        xc, yc, w, h = box
        return 1.0 if _iou_xyxy([xmin, ymin, xmax, ymax],
                                [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]) >= tau else 0.0
    return 1.0 if (B["biou"] and B["biou"](text, B["gtpx"](box)) >= tau) else 0.0


def _iou_xyxy(p, q):
    ix = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    iy = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = ix * iy
    ua = (p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - inter
    return inter / ua if ua > 0 else 0.0


# --------------------------------------------------------------- experiment
def load_present(B, n_max, datasets=("coco", "voc")):
    # COCO+VOC only (290 images), matching the detector side (causal_avail.py: `for ds in ["coco","voc"]`)
    # and exp1_score.py. AdvTshirt is a distribution-shifted subset and is excluded from every CA /
    # probe population so the cross-family comparison runs on one common pool. It is still reported
    # per-dataset in the behavioral tables (paper Table 2).
    """Validation images that B's model localizes CLEAN (existence baseline). AdvTshirt is excluded for
    the mechanistic runs (its 'clean' images already carry adversarial patches)."""
    items = load_items(Path(FINAL_DATASETS) / "validation", list(datasets))
    return items[:n_max] if n_max else items



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["internvl", "qwen3", "pali", "mcpm46", "lfm25"])
    ap.add_argument("--n-sweep", type=int, default=60)
    ap.add_argument("--n-final", type=int, default=0)      # 0 = all
    ap.add_argument("--phase", default="all", choices=["all", "sweep", "final", "smoke"])
    ap.add_argument("--layers", type=int, nargs="+", default=None,
                    help="restrict the sweep to these layers (e.g. peak layer for the final full-image run)")
    ap.add_argument("--control", action="store_true",
                    help="also run induction patching at a CONTROL (image-token) position -> specificity check")
    ap.add_argument("--datasets", nargs="+", default=["coco", "voc", "advtshirt"])
    args = ap.parse_args()

    B = build(args.model)
    patch01 = torch.sigmoid(torch.load(PATCHES / "vlms" / "patches" / f"{args.model}.pt", map_location=B["dev"]))
    if isinstance(patch01, torch.nn.Parameter):
        patch01 = patch01.data
    N = B["N"]
    print(f"[{args.model}] loaded; {N} layers")

    items = load_present(B, args.n_sweep if args.phase in ("sweep", "smoke") else args.n_final, args.datasets)
    if args.phase == "smoke":
        items = items[:6]

    # per image: clean existence, adv existence, and residual stacks at [decision(-1), control(image tok)]
    def ctrl_position(ids):
        idx = (ids[0] == B["img_tok"]).nonzero(as_tuple=True)[0] if B["img_tok"] is not None else None
        return int(idx[len(idx) // 2]) if idx is not None and len(idx) else 1   # middle image token, else pos 1
    recs = []
    for path, lp in items:
        box = [float(x) for x in open(lp).readline().split()[1:5]]
        pil = Image.open(path).convert("RGB")
        kc = B["fkw"](pil, box, None)
        ka = B["fkw"](pil, box, patch01)
        cpos = ctrl_position(kc["input_ids"])
        ex_c = B["gen_exist"](kc)
        ex_a = B["gen_exist"](ka)
        hc = collect_residuals(B["model"], B["layers"], kc, [-1, cpos])   # [N,2,hid] (0=decision,1=control)
        ha = collect_residuals(B["model"], B["layers"], ka, [-1, cpos])
        recs.append(dict(box=box, kc=kc, ka=ka, ex_c=ex_c, ex_a=ex_a, hc=hc, ha=ha, cpos=cpos))
        torch.cuda.empty_cache()
    clean_rate = np.mean([r["ex_c"] for r in recs]) * 100
    adv_rate = np.mean([r["ex_a"] for r in recs]) * 100
    print(f"  clean existence={clean_rate:.1f}%  adv existence={adv_rate:.1f}%  (n={len(recs)})")

    # layer sweep: induction (clean+ha) over clean-present; restoration (adv+hc) over adv-suppressed
    layers_to_do = args.layers if args.layers is not None else list(range(N))
    induction = np.full((N, len(recs)), np.nan)
    restoration = np.full((N, len(recs)), np.nan)
    control = np.full((N, len(recs)), np.nan)       # induction patching at the CONTROL position (specificity)
    for L in layers_to_do:
        for i, r in enumerate(recs):
            if r["ex_c"]:                                   # induction defined on clean-present
                induction[L, i] = 0.0 if B["gen_exist"](r["kc"], L, r["ha"][L, 0], -1) else 1.0    # 1 = suppressed
                if args.control:                            # patch the control (image-token) position instead
                    control[L, i] = 0.0 if B["gen_exist"](r["kc"], L, r["ha"][L, 1], r["cpos"]) else 1.0
            if not r["ex_a"]:                               # restoration defined on adv-suppressed
                restoration[L, i] = 1.0 if B["gen_exist"](r["ka"], L, r["hc"][L, 0], -1) else 0.0  # 1 = restored
        with np.errstate(invalid="ignore"):
            ind = np.nanmean(induction[L]) * 100
            res = np.nanmean(restoration[L]) * 100
            ctl = np.nanmean(control[L]) * 100
        cstr = f"  control={ctl:5.1f}%" if args.control else ""
        print(f"  layer {L:2d}: induction={ind:5.1f}%  restoration={res:5.1f}%{cstr}", flush=True)

    RECORDS.mkdir(parents=True, exist_ok=True)
    suffix = "_ctrl" if args.control else ""      # control run is layer-restricted; keep it separate
    np.savez(RECORDS / f"patch_{args.model}{suffix}.npz",
             induction=induction, restoration=restoration, control=control,
             ex_c=np.array([r["ex_c"] for r in recs]), ex_a=np.array([r["ex_a"] for r in recs]))
    with np.errstate(invalid="ignore"):
        ind_by_L = np.nanmean(induction, 1) * 100
        res_by_L = np.nanmean(restoration, 1) * 100
    allnan = lambda a: np.all(np.isnan(a))
    peak_ind = -1 if allnan(ind_by_L) else int(np.nanargmax(ind_by_L))
    peak_res = -1 if allnan(res_by_L) else int(np.nanargmax(res_by_L))
    pi = "n/a" if peak_ind < 0 else f"L={peak_ind} ({ind_by_L[peak_ind]:.1f}%)"
    pr = "n/a" if peak_res < 0 else f"L={peak_res} ({res_by_L[peak_res]:.1f}%)"
    print(f"\n[{args.model}] peak induction {pi}  peak restoration {pr}")
    with open(RECORDS / f"patch_{args.model}{suffix}_summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["layer", "induction_pct", "restoration_pct"])
        for L in range(N):
            w.writerow([L, f"{ind_by_L[L]:.2f}", f"{res_by_L[L]:.2f}"])
    print(f"wrote {RECORDS/f'patch_{args.model}{suffix}.npz'} + summary.csv")


if __name__ == "__main__":
    main()
