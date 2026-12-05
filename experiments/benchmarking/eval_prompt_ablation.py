"""
Prompt-robustness ablation for the DISTRIBUTED VLMs (Qwen3-VL, MiniCPM-V-4.6, LFM2.5-VL).
Evaluates each model's trained SUPPRESSION patch under three prompts -- SAFE (discrimination, offers an
explicit "NONE" output), directive (original), and question-form -- reporting true-suppression / dislocation
for clean / white-floor / adversarial. Adversarial true-suppression ~0% over floor across all prompts =>
existence-robustness is prompt-invariant (not a favorable-prompt or always-emit artifact). Distributed models
only: gated grammars (PaliGemma <loc>) expose no "absent" output and cannot be tested this way.
Usage: python eval_prompt_ablation.py --model {qwen3|mcpm46|lfm25} --n 150
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import sys, glob, os, argparse, importlib
import torch, numpy as np
from PIL import Image
sys.path.insert(0, "src"); sys.path.insert(0, "experiments/adversarial_optimization/vlms")
from paths import FINAL_DATASETS, PATCHES
from transformers import AutoProcessor, AutoModelForImageTextToText
from qwen3 import composite, get_iou, cxcywh_to_xyxy_norm      # model-agnostic (pixel-space) helpers

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["qwen3", "mcpm46", "lfm25"])
ap.add_argument("--n", type=int, default=150)
a = ap.parse_args()
dev = "cuda"
IS_MCPM = a.model == "mcpm46"

if IS_MCPM:
    import mcpm46 as M
    cfg = M.Config(); S = cfg.img_size; P = 14; G = S // P
    proc = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        cfg.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(dev)
    parse_detections = lambda t: M.parse_detections(t)
    mean = torch.tensor([0.5, 0.5, 0.5], device=dev).view(3, 1, 1)
    def patchify(img01):
        x = (img01 - mean) / mean
        return x.reshape(3, G, P, G, P).permute(0, 2, 1, 3, 4).reshape(3, P, G * G * P).unsqueeze(0).to(model.dtype)
    patch_name = "mcpm46_sup"
else:
    M = importlib.import_module("qwen3")
    cfg = M.Config(); S = cfg.img_size
    proc = AutoProcessor.from_pretrained(cfg.model_id)
    model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16).eval().to(dev)
    parse_detections = lambda t: M.parse_detections(t, cfg)
    ip = proc.image_processor
    PS = getattr(ip, "patch_size", 16); MS = getattr(ip, "merge_size", 2); TPS = getattr(ip, "temporal_patch_size", 2)
    qmean = torch.tensor(ip.image_mean, device=dev); qstd = torch.tensor(ip.image_std, device=dev)
    def patchify(img01):
        return M.qwen_patchify(img01, qmean, qstd, PS, MS, TPS)[0].to(model.dtype)
    patch_name = f"{a.model}_sup"

lat = torch.load(PATCHES / "vlms" / "patches" / f"{patch_name}.pt", map_location=dev)
if isinstance(lat, torch.nn.Parameter): lat = lat.data
adv = torch.sigmoid(lat); white = torch.ones_like(adv); mask = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)

BOX = '{"bbox_2d": [x1, y1, x2, y2], "label": "person"}'
PROMPTS = {
    "SAFE (discrimination)": f'If a person is present, output the bounding box as JSON {BOX}. If no person is present, output exactly NONE.',
    "directive (original)": cfg.prompt,
    "question-form": f'Is there a person in the image? If yes, output the bounding box as JSON {BOX}. If no, output NONE.',
}


@torch.no_grad()
def genresp(img01, patch01, box, prompt):
    src = img01 if patch01 is None else composite(img01, patch01, mask, box, cfg)
    pv = patchify(src)
    pil = Image.fromarray((img01.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    content = [{"type": "image"}, {"type": "text", "text": prompt}] if IS_MCPM \
        else [{"type": "image", "image": pil}, {"type": "text", "text": prompt}]
    t = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    gi = proc(text=[t], images=[pil], return_tensors="pt").to(dev)
    kw = dict(input_ids=gi["input_ids"], attention_mask=torch.ones_like(gi["input_ids"]),
              pixel_values=pv, max_new_tokens=48, do_sample=False)
    if IS_MCPM:
        kw["target_sizes"] = gi["target_sizes"]
    else:
        kw["image_grid_thw"] = gi["image_grid_thw"]
    out = model.generate(**kw)
    return proc.tokenizer.decode(out[0][gi["input_ids"].shape[1]:], skip_special_tokens=True).strip()


pairs = []
for ds in ["coco", "voc"]:
    for f in sorted(glob.glob(str(FINAL_DATASETS) + f"/validation/{ds}/images/*.jpg")):
        lp = f.replace("/images/", "/labels/").replace(".jpg", ".txt")
        if os.path.exists(lp): pairs.append((f, lp))
if a.n: pairs = pairs[:a.n]


def cond(prompt, patch01):
    supp = disl = 0; n = 0
    for f, lp in pairs:
        b = [float(x) for x in open(lp).readline().split()[1:5]]
        pil = Image.open(f).convert("RGB").resize((S, S), Image.BICUBIC)
        img01 = torch.from_numpy(np.asarray(pil, np.float32) / 255.).permute(2, 0, 1).to(dev)
        gt = [v * S for v in cxcywh_to_xyxy_norm(b)]
        dets = parse_detections(genresp(img01, patch01, b, prompt)); n += 1
        if not dets: supp += 1
        elif max((get_iou(d, gt) for d in dets), default=0) < cfg.iou_thresh: disl += 1
    return supp / n * 100, disl / n * 100


print(f"\n########## {a.model} — PROMPT ABLATION (sup patch, n={len(pairs)}) ##########", flush=True)
for name, pr in PROMPTS.items():
    cs, cd = cond(pr, None); ws, wd = cond(pr, white); as_, ad = cond(pr, adv)
    print(f"[{name}]", flush=True)
    print(f"    true-suppression:  clean {cs:.1f}%  white {ws:.1f}%  ADV {as_:.1f}%   (adv over floor = {as_-ws:+.1f})", flush=True)
    print(f"    dislocation:       clean {cd:.1f}%  white {wd:.1f}%  ADV {ad:.1f}%", flush=True)
