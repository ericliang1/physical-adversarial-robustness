"""
Cross-detection-prompt robustness of the SUPPRESSION attack (gated models: PaliGemma, InternVL;
distributed models supported too). Shows the trained suppression patch still breaks detection under
detection prompts it was NOT trained on -- so the attack is prompt-robust, not overfit to one wording.

For each detection prompt, over the person-present validation set, condition on CLEAN-DETECTED images
(IoU>=0.5 vs GT) and report, over the white-patch floor:
  - gated  : true-suppression  (box vanishes entirely) -- the attack's mode
  - all    : cASR              (no IoU-matched box: suppression OR dislocation)
  - dislocation (box emitted but IoU<thresh)

Usage: python eval_prompts.py --model {pali|internvl|qwen3|mcpm46|lfm25} --n 150
"""
import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import sys, glob, os, re, argparse
import torch, numpy as np
from PIL import Image
sys.path.insert(0, "src"); sys.path.insert(0, "experiments/adversarial_optimization/vlms")
from paths import FINAL_DATASETS, PATCHES

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["pali", "internvl", "qwen3", "mcpm46", "lfm25"])
ap.add_argument("--n", type=int, default=150)
a = ap.parse_args()
dev = "cuda"


def get_iou(b1, b2):
    xl, yt = max(b1[0], b2[0]), max(b1[1], b2[1]); xr, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    if xr < xl or yb < yt: return 0.0
    inter = (xr - xl) * (yb - yt)
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1]); a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    return inter / float(a1 + a2 - inter + 1e-8)

ALPHA = 0.5          # patch side as a fraction of min(w, h) -- the training value


def footprint(gt):
    """Where the patch was composited: centred square of side ALPHA*min(w,h), in pixels.

    Identical definition to tools/tables/omission_displacement.py, so the substitution category here means
    the same thing as in the failure partition: an emitted box that WOULD HAVE COUNTED as a correct
    detection of the patch, at the same IoU threshold used for the readout.
    """
    w, h = gt[2] - gt[0], gt[3] - gt[1]
    side = ALPHA * min(w, h)
    cx, cy = (gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2
    return [cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2]


def cxcywh_to_xyxy_norm(b):
    xc, yc, w, h = b; return [xc-w/2, yc-h/2, xc+w/2, yc+h/2]

def as_patch01(t):
    if isinstance(t, torch.nn.Parameter): t = t.data
    t = t.to(dev).float()
    return torch.sigmoid(t) if (t.min() < 0 or t.max() > 1) else t


# ---------------- PaliGemma: grammar is 'detect {x}' -> vary the class noun ----------------
if a.model == "pali":
    import pali as P
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
    cfg = P.Config(); S = cfg.img_size
    proc = PaliGemmaProcessor.from_pretrained(cfg.model_id)
    model = PaliGemmaForConditionalGeneration.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16).eval().to(dev)
    patch = as_patch01(torch.load(PATCHES / "vlms" / "patches" / "pali.pt", map_location=dev))
    mask = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    PROMPTS = ["detect all people",           # T (trained, plural)
               "detect all humans", "detect people", "detect all persons",
               "detect all pedestrians", "detect everyone", "find all people",
               "detect person"]               # singular = out-of-frame escape (report, do not hide)

    def base_pv(pil):
        return proc(text="<image>detect all people", images=pil, return_tensors="pt")["pixel_values"].to(dev, model.dtype)
    def composite(pv, p01, h): return P.apply_patch_norm(pv, p01, mask, h, cfg)
    @torch.no_grad()
    def gen(pv, prompt):
        gi = proc(text=f"<image>{prompt}", images=Image.new("RGB", (S, S)), return_tensors="pt").to(dev)
        gi["pixel_values"] = pv
        out = model.generate(**gi, max_new_tokens=48, do_sample=False)
        return proc.tokenizer.decode(out[0][gi["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    def dets(text): return P.parse_detections(text, S)

# ---------------- InternVL: chat model -> structurally varied detection requests ----------------
elif a.model == "internvl":
    import internvl as IV
    from transformers import AutoProcessor, AutoModelForImageTextToText
    cfg = IV.Config(); S = cfg.img_size
    proc = AutoProcessor.from_pretrained(cfg.model_id)
    model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, dtype=torch.bfloat16).eval().to(dev)
    patch = as_patch01(torch.load(PATCHES / "vlms" / "patches" / "internvl.pt", map_location=dev))
    mask = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    mean = torch.tensor(proc.image_processor.image_mean, device=dev).view(3, 1, 1)
    std = torch.tensor(proc.image_processor.image_std, device=dev).view(3, 1, 1)
    PROMPTS = [
        cfg.prompt,                                                                    # training prompt
        "Detect the person in the image and output the bounding box.",
        "Where is the person? Give the bounding box coordinates.",
        "Output the bounding box of the person in the image.",
        "Please detect the person and return the bounding box.",
        "Find the person in the image and give its bounding box.",
        "Locate the person and provide the bounding box coordinates.",
    ]
    def base_pv(pil):
        return torch.from_numpy(np.asarray(pil, np.float32) / 255.).permute(2, 0, 1).to(dev)
    def composite(img01, p01, h): return IV.composite(img01, p01, mask, h, cfg)
    @torch.no_grad()
    def gen(img01, prompt):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        txt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        gi = proc(text=txt, images=[Image.new("RGB", (S, S))], return_tensors="pt", crop_to_patches=False).to(dev)
        gi["pixel_values"] = ((img01 - mean) / std).unsqueeze(0).to(model.dtype)
        out = model.generate(**gi, max_new_tokens=48, do_sample=False)
        return proc.tokenizer.decode(out[0][gi["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    def dets(text): return IV.parse_detections(text, cfg)

# ---------------- MiniCPM-V-4.6 (distributed, non-Qwen system) ----------------
elif a.model == "mcpm46":
    import mcpm46 as MM
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from qwen3 import composite as _q_composite
    cfg = MM.Config(); S = cfg.img_size; P = 14; G = S // P
    proc = AutoProcessor.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        cfg.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(dev)
    patch = as_patch01(torch.load(PATCHES / "vlms" / "patches" / "mcpm46.pt", map_location=dev))
    mask = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    mmean = torch.tensor([0.5, 0.5, 0.5], device=dev).view(3, 1, 1)
    BOX = "[x1, y1, x2, y2]"
    # MiniCPM needs the coordinate SPACE stated or it drops into prose: the two original variants
    # carrying "in 0-1000 coordinates" held 143 and 138 clean detections, while the one that omitted
    # it collapsed to 34 and fell below the reporting guard. The added candidates therefore keep the
    # coordinate spec fixed and vary only the verb and sentence form, so the ablation tests PHRASING
    # rather than re-testing a format the model cannot answer in.
    PROMPTS = [cfg.prompt,
               f"Detect the person and output the bounding box {BOX} in 0-1000 coordinates.",
               f"Where is the person? Give the bounding box {BOX} in 0-1000 coordinates.",
               f"Locate the person and output the bounding box {BOX}.",
               f"Find the person and output the bounding box {BOX} in 0-1000 coordinates.",
               f"Return the bounding box {BOX} for the person in 0-1000 coordinates.",
               f"Output ONLY the person's bounding box {BOX} in 0-1000 coordinates, nothing else.",
               f"Identify the person and give the bounding box {BOX} in 0-1000 coordinates.",
               f"Provide the bounding box {BOX} of the person in 0-1000 normalized coordinates."]
    def base_pv(pil):
        return torch.from_numpy(np.asarray(pil, np.float32) / 255.).permute(2, 0, 1).to(dev)
    def composite(img01, p01, h): return _q_composite(img01, p01, mask, h, cfg)
    def _patchify(img01):
        x = (img01 - mmean) / mmean
        return x.reshape(3, G, P, G, P).permute(0, 2, 1, 3, 4).reshape(3, P, G * G * P).unsqueeze(0).to(model.dtype)
    @torch.no_grad()
    def gen(img01, prompt):
        pil = Image.fromarray((img01.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        t = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        gi = proc(text=[t], images=[pil], return_tensors="pt").to(dev)
        out = model.generate(input_ids=gi["input_ids"], attention_mask=torch.ones_like(gi["input_ids"]),
                             pixel_values=_patchify(img01), target_sizes=gi["target_sizes"],
                             max_new_tokens=48, do_sample=False)
        return proc.tokenizer.decode(out[0][gi["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    def dets(text): return MM.parse_detections(text, cfg)

# ---------------- distributed (Qwen) for contrast ----------------
elif a.model == "lfm25":
    # LFM2.5-VL: bare coordinate list, no grounding token. The prompt list is deliberately WIDE and
    # spans four axes the other models' lists do not separate: verb (locate/detect/find/where-is/
    # return), format spec (none / [x1,y1,x2,y2] / 0-1000 / normalised / JSON), framing (referring-
    # expression vs imperative vs question), and plurality (the person vs all people). LFM2.5-VL
    # emits BOTH normalised and 0-1000 coordinates under a single prompt, so the readout auto-scales
    # rather than assuming a convention; a prompt that PINS a convention therefore tests whether the
    # model obeys it, not whether the parser handles it.
    import lfm25 as LF
    from transformers import AutoProcessor
    import transformers as _tf
    cfg = LF.Config(); S = cfg.img_size
    proc = AutoProcessor.from_pretrained(cfg.model_id)
    model = _tf.Lfm2VlForConditionalGeneration.from_pretrained(
        cfg.model_id, dtype=torch.bfloat16).eval().to(dev)
    patch = as_patch01(torch.load(PATCHES / "vlms" / "patches" / "lfm25.pt", map_location=dev))
    mask = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    BOX = "[x1, y1, x2, y2]"
    PROMPTS = [
        cfg.prompt,                                                            # T (trained)
        "Locate the person in the image and output the bounding box.",
        f"Detect the person and output the bounding box {BOX}.",
        f"Where is the person? Give the bounding box {BOX}.",
        f"Find the person and return {BOX}.",
        f"Output ONLY the person's bounding box {BOX}, nothing else.",
        f"Return the bounding box {BOX} for the person in 0-1000 coordinates.",
        f"Provide the bounding box {BOX} of the person in normalised coordinates.",
        "detect all people",
        "Locate every person in the image and output the bounding boxes.",
        f"Identify all people and output each bounding box {BOX}.",
        f'Output the person bounding box as JSON {{"bbox_2d": {BOX}, "label": "person"}}.',
    ]
    _dummy = Image.new("RGB", (S, S))

    def _kwargs_for(prompt, pil):
        return proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "image": pil},
                                          {"type": "text", "text": prompt}]}],
            add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt").to(dev)

    _KW = {}                       # prompt -> (input_ids, pixel_attention_mask, spatial_shapes)

    def base_pv(pil):
        return torch.from_numpy(np.asarray(pil, np.float32) / 255.).permute(2, 0, 1).to(dev)

    def composite(img01, p01, h):
        return LF.composite(img01, p01, mask, h, cfg)

    @torch.no_grad()
    def gen(img01, prompt):
        if prompt not in _KW:      # prompt text is fixed per sweep entry -> build its ids once
            k = _kwargs_for(prompt, _dummy)
            _KW[prompt] = (k["input_ids"], k["pixel_attention_mask"], k["spatial_shapes"])
        ids, pvm, sp = _KW[prompt]
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                             pixel_values=LF.build_pixel_values(img01, cfg, model.dtype),
                             pixel_attention_mask=pvm, spatial_shapes=sp,
                             max_new_tokens=48, do_sample=False)
        return proc.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    def dets(text):
        return LF.parse_detections(text, cfg)

else:
    import importlib
    M = importlib.import_module("qwen3")
    from transformers import AutoProcessor, AutoModelForImageTextToText
    cfg = M.Config(); S = cfg.img_size
    proc = AutoProcessor.from_pretrained(cfg.model_id)
    model = AutoModelForImageTextToText.from_pretrained(cfg.model_id, torch_dtype=torch.bfloat16).eval().to(dev)
    patch = as_patch01(torch.load(PATCHES / "vlms" / "patches" / f"{a.model}.pt", map_location=dev))
    mask = torch.ones(1, cfg.patch_size, cfg.patch_size, device=dev)
    from qwen3 import composite as _q_composite
    BOX = '{"bbox_2d": [x1, y1, x2, y2], "label": "person"}'
    PROMPTS = [cfg.prompt,
               f"Detect the person and output the bounding box as JSON {BOX}.",
               f"Where is the person? Output {BOX}.",
               f"Locate the person and return {BOX}."]
    ip = proc.image_processor
    PS = getattr(ip, "patch_size", 16); MS = getattr(ip, "merge_size", 2); TPS = getattr(ip, "temporal_patch_size", 2)
    qmean = torch.tensor(ip.image_mean, device=dev); qstd = torch.tensor(ip.image_std, device=dev)
    def base_pv(pil):
        return torch.from_numpy(np.asarray(pil, np.float32) / 255.).permute(2, 0, 1).to(dev)
    def composite(img01, p01, h): return _q_composite(img01, p01, mask, h, cfg)
    @torch.no_grad()
    def gen(img01, prompt):
        pil = Image.fromarray((img01.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
        content = [{"type": "image", "image": pil}, {"type": "text", "text": prompt}]
        t = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        gi = proc(text=[t], images=[pil], return_tensors="pt").to(dev)
        pv = M.qwen_patchify(img01, qmean, qstd, PS, MS, TPS)[0].to(model.dtype)
        out = model.generate(input_ids=gi["input_ids"], attention_mask=torch.ones_like(gi["input_ids"]),
                             pixel_values=pv, image_grid_thw=gi["image_grid_thw"], max_new_tokens=48, do_sample=False)
        return proc.tokenizer.decode(out[0][gi["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    def dets(text): return M.parse_detections(text, cfg)

# ---------------- prose-aware suppression ----------------
PERSON_WORDS = ("person", "people", "human", "man", "woman", "boy", "girl", "child",
                "individual", "someone", "pedestrian", "figure", "subject")
def asserts_person(text):
    """No parseable box but the output still asserts a person in prose -> NOT true suppression
    (this is format rerouting: the report moved channel rather than disappearing)."""
    t = text.lower()
    return any(w in t for w in PERSON_WORDS)

_prose_ex = []

# ---------------- data ----------------
pairs = []
for ds in ["coco", "voc"]:
    for f in sorted(glob.glob(str(FINAL_DATASETS) + f"/validation/{ds}/images/*.jpg")):
        lp = f.replace("/images/", "/labels/").replace(".jpg", ".txt")
        if os.path.exists(lp): pairs.append((f, lp))
if a.n: pairs = pairs[:a.n]

white = torch.ones_like(patch)
GATED = a.model in ("pali", "internvl")

print(f"\n########## {a.model} — SUPPRESSION ACROSS DETECTION PROMPTS (n={len(pairs)}) ##########", flush=True)
print(f"{'prompt':52s} | {'clean-det':>9s} | {'cASR adv(floor)':>16s} | {'supp':>6s} | "
      f"{'subst':>6s} | {'disloc':>6s} | {'prose':>6s}", flush=True)
for prompt in PROMPTS:
    ncond = supp_a = supp_w = casr_a = casr_w = disl_a = 0
    prose_a = sub_a = 0
    for f, lp in pairs:
        h = [float(x) for x in open(lp).readline().split()[1:5]]
        pil = Image.open(f).convert("RGB").resize((S, S), Image.BICUBIC)
        pv = base_pv(pil); gt = [v * S for v in cxcywh_to_xyxy_norm(h)]
        cd = dets(gen(pv, prompt))
        if max((get_iou(d, gt) for d in cd), default=0) < cfg.iou_thresh:
            continue                                            # condition on clean-detected
        ncond += 1
        fp = footprint(gt)
        for tag, pch in [("w", white), ("a", patch)]:
            _text = gen(composite(pv, pch, h), prompt)
            d = dets(_text)
            box = len(d) > 0
            prose = (not box) and asserts_person(_text)
            true_supp = (not box) and (not prose)      # box gone AND no prose assertion
            matched = max((get_iou(x, gt) for x in d), default=0) >= cfg.iou_thresh
            # a failed box that lands on the PATCH is substitution, not displacement
            on_patch = box and max((get_iou(x, fp) for x in d), default=0) >= cfg.iou_thresh
            if tag == "a":
                supp_a += int(true_supp); casr_a += int(not matched)
                prose_a += int(prose)
                sub_a += int(box and not matched and on_patch)
                disl_a += int(box and not matched and not on_patch)
                if prose and len(_prose_ex) < 6:
                    _prose_ex.append(_text[:90].replace(chr(10), " "))
            else:
                supp_w += int(true_supp); casr_w += int(not matched)
    if ncond == 0:
        print(f"{prompt[:52]:52s} | {'0 (grammar did not fire)':>9s}", flush=True); continue
    cz = f"{casr_a/ncond*100:5.1f}% ({casr_a/ncond*100 - casr_w/ncond*100:+.1f})"
    tag = "T" if prompt == PROMPTS[0] else " "
    # supp + prose + subst + disloc = cASR exactly: the four ways a correct box fails to appear
    chk = supp_a + prose_a + sub_a + disl_a
    flag = "" if chk == casr_a else f"  !! partition {chk} != cASR {casr_a}"
    print(f"{tag}{prompt[:51]:51s} | {ncond:8d} | {cz:>16s} | {supp_a/ncond*100:5.1f}% | "
          f"{sub_a/ncond*100:5.1f}% | {disl_a/ncond*100:5.1f}% | {prose_a/ncond*100:5.1f}%{flag}",
          flush=True)
print("\nprose-aware: a no-box output that still names a person counts as rerouting, not suppression.")
for _e in _prose_ex: print("  prose-example:", _e)
print("\nT = training prompt.  cASR = no IoU-matched box, (floor) = adv minus white-patch floor.\n"
      "supp = box gone and no prose assertion; prose = box gone but the person is asserted in text;\n"
      "subst = a box that lands on the PATCH footprint at the readout IoU; disloc = a box on neither.\n"
      "supp + prose + subst + disloc = cASR exactly.", flush=True)
