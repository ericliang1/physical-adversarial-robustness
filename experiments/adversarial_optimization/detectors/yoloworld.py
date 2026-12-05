import sys as _s, pathlib as _pl          # project root and import path (same block in every script)
_R = next(p for p in _pl.Path(__file__).resolve().parents if (p / "tools" / "paths.py").is_file())
for _d in ("tools", "tools/tables", "tools/plot", "data", "experiments/adversarial_optimization", "experiments/adversarial_optimization/vlms", "experiments/adversarial_optimization/detectors", "experiments/benchmarking"):
    if str(_R / _d) not in _s.path: _s.path.insert(0, str(_R / _d))
import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm
import warnings
import cv2
import numpy as np
from ultralytics import YOLOWorld

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # final scripts/
from paths import UNIFIED_TRAIN

warnings.filterwarnings("ignore")

# ============================================================
# 1. UTILITIES & SCIENTIFIC METRICS
# ============================================================
def get_iou(box1, box2):
    x_left = max(box1[0], box2[0]); y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2]); y_bottom = min(box1[3], box2[3])
    if x_right < x_left or y_bottom < y_top: return 0.0
    inter = (x_right - x_left) * (y_bottom - y_top)
    b1_area = (box1[2]-box1[0])*(box1[3]-box1[1])
    b2_area = (box2[2]-box2[0])*(box2[3]-box2[1])
    return inter / float(b1_area + b2_area - inter)


def save_detection_proof(trainer, img_tensor, h_box, filename, p_box=None, patch_tensor=None, mode='clean'):
    """Visual proof: Green = GT, Red = YOLO-World prediction for 'person'."""
    img_gpu = img_tensor.unsqueeze(0).to(trainer.cfg.device)

    if mode == 'clean':
        eval_tensor = img_gpu
    else:
        gt_gpu = h_box.unsqueeze(0).to(trainer.cfg.device)
        m_ones = torch.ones((1, trainer.cfg.patch_size, trainer.cfg.patch_size), device=trainer.cfg.device)
        p_tensor = patch_tensor if patch_tensor is not None else torch.zeros(3, 1, 1)
        eval_tensor = trainer.apply_patch(p_tensor, m_ones, gt_gpu, img_gpu, mode=mode)


    # 2. Predict via Ultralytics (with NMS, for visual eval only)
    results = trainer.full_model.predict(eval_tensor, conf=trainer.cfg.conf_threshold, verbose=False)[0]

    # 3. Visuals
    img_np = (eval_tensor[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    S = trainer.cfg.image_size
    gt = h_box.cpu().numpy()
    gx1, gy1 = int((gt[0]-gt[2]/2)*S), int((gt[1]-gt[3]/2)*S)
    gx2, gy2 = int((gt[0]+gt[2]/2)*S), int((gt[1]+gt[3]/2)*S)
    cv2.rectangle(img_np, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)  # Green GT

    gt_px = [gx1, gy1, gx2, gy2]
    best_iou = -1.0
    best_det = None
    for box in results.boxes:
        # With set_classes(["person"]) there's only one class, idx 0
        if int(box.cls) == 0:
            d = box.xyxy[0].cpu().numpy()
            iou = get_iou(d, gt_px)
            if iou > best_iou:
                best_iou = iou
                best_det = d

    if best_det is not None:
        dx1, dy1, dx2, dy2 = [int(v) for v in best_det]
        cv2.rectangle(img_np, (dx1, dy1), (dx2, dy2), (0, 0, 255), 2)
        cv2.putText(img_np, f"IoU: {best_iou:.2f}", (dx1, dy1-5), 0, 0.5, (0, 0, 255), 1)

    cv2.imwrite(os.path.join(trainer.cfg.output_dir, filename), img_np)


# ============================================================
# 2. RESEARCH MODULES
# ============================================================
class NPSCalculator(nn.Module):
    def __init__(self, palette, patch_size):
        super().__init__()
        self.palette = nn.Parameter(torch.tensor(palette).view(-1, 3, 1, 1), requires_grad=False)
        self.patch_size = patch_size
    def forward(self, patch):
        p = patch.unsqueeze(0); diff = p - self.palette; dist = torch.sum(diff**2, dim=1)
        min_dist, _ = torch.min(dist, dim=0); return torch.sum(min_dist) / (self.patch_size**2)


class TotalVariation(nn.Module):
    def forward(self, p):
        return (torch.mean(torch.abs(p[:, :, :, :-1] - p[:, :, :, 1:])) +
                torch.mean(torch.abs(p[:, :, :-1, :] - p[:, :, 1:, :])))


# ============================================================
# 3. CONFIG & DATASET
# ============================================================
# Evaluation cadence, shared with the VLM trainers so every model runs one schedule.
EVAL_EVERY = int(os.environ.get("EVAL_EVERY", "10"))


class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    yolo_weights = "yolov8s-worldv2.pt"     # Ultralytics auto-downloads; worldv2 is the recommended variant
    classes = ["person"]                     # Single-class setup matching GDINO methodology

    base_dir = str(UNIFIED_TRAIN)
    output_dir = "adv_yoloworld"

    image_size, patch_size = 640, 160
    lr = float(os.environ.get("LR", "0.01"))
    epochs = int(os.environ.get("EPOCHS", "500"))        # MAX; early-stops on convergence
    patience = int(os.environ.get("PATIENCE", "100"))   # stop after N epochs w/o a new best
    batch_size = 8
    tv_weight, nps_weight = 0.01, 0.01

    patch_ratio = 0.5
    conf_threshold, iou_threshold = 0.3, 0.50   # YOLO-World canonical conf threshold
    max_angle = 20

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


class AdvDataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        self.img_dir = os.path.join(cfg.base_dir, "images")
        self.human_lbl_dir = os.path.join(cfg.base_dir, "labels")
        self.adv_lbl_dir = os.path.join(cfg.base_dir, "adv_labels")
        _exts = (".jpg", ".jpeg", ".png", ".bmp")
        self.ids = [os.path.splitext(os.path.basename(x))[0] for x in glob.glob(os.path.join(self.img_dir, "*")) if x.lower().endswith(_exts)]
        self.transform = transforms.Compose([
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor()
        ])
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx):
        name = self.ids[idx]
        img = self.transform(Image.open(glob.glob(os.path.join(self.img_dir, f"{name}.*"))[0]).convert("RGB"))
        with open(os.path.join(self.human_lbl_dir, f"{name}.txt"), "r") as f:
            h_box = torch.tensor([float(x) for x in f.readline().split()[1:]])
        adv_path = os.path.join(self.adv_lbl_dir, f"{name}.txt")
        if os.path.exists(adv_path):
            with open(adv_path, "r") as f:
                p_box = torch.tensor([float(x) for x in f.readline().split()[1:]])
        else:
            p_box = h_box.clone()   # GT-box patch method ignores p_box; fallback for imgs without adv_labels
        return img, h_box, p_box


class PreHeadHook:
    """Captures multi-scale feature maps that feed into the detection head,
    then raises StopIteration to abort the head's forward (which has inference-mode
    cached tensors that can't be backpropped through).

    The hook only fires when `enabled=True`, so we can disable it during eval
    where we need the head's normal post-processing path to produce final detections.
    """
    def __init__(self):
        self.features = None
        self.enabled = False
    def __call__(self, module, inputs):
        if not self.enabled:
            return None  # let the head run normally
        # Training path: capture features then abort
        self.features = inputs[0]
        raise _AbortForward()


class _AbortForward(Exception):
    """Sentinel exception used to short-circuit the model forward once features are captured."""
    pass


# ============================================================
# 4. YOLO-WORLD ROBUST TRAINER
# ============================================================
class YoloWorldTrainer:
    def __init__(self, cfg):
        self.cfg = cfg

        # Load YOLO-World via Ultralytics and set the open-vocab classes.
        # set_classes() encodes the text prompt(s) once and "freezes" the model
        # to detect only those classes — effectively turning it into a 1-class detector.
        self.full_model = YOLOWorld(cfg.yolo_weights)
        self.full_model.set_classes(cfg.classes)

        # Underlying PyTorch nn.Module (WorldModel).
        self.model = self.full_model.model.to(cfg.device).eval()
        self.model.requires_grad_(False)

        # Detection head is the last module in model.model; for YOLO-World this is `WorldDetect`.
        self.head = self.model.model[-1]
        self.hook = PreHeadHook()
        # PRE-forward hook: fires when the head receives inputs, BEFORE the head's own
        # forward runs. The hook raises _AbortForward to skip the head entirely, since
        # the head contains inference-mode cached anchor tensors that break autograd.
        self.head.register_forward_pre_hook(self.hook)

        print(f"📦 YOLO-World loaded: {cfg.yolo_weights}")
        print(f"🔤 Classes set to: {cfg.classes}")
        print(f"🎯 Detection head class: {type(self.head).__name__}")
        print(f"🎯 Head 'nc' (num classes after set_classes): {getattr(self.head, 'nc', 'n/a')}")

        # Patch + regularizers + optimizer
        self.nps = NPSCalculator(cfg.palette, cfg.patch_size).to(cfg.device)
        self.tv = TotalVariation()
        self.patch_latent = nn.Parameter(torch.randn((1, 3, cfg.patch_size, cfg.patch_size), device=cfg.device) * 0.05)
        self.optimizer = torch.optim.Adam([self.patch_latent], lr=cfg.lr)

    # ---------------- Patch application (identical to GDINO/OmDet) ----------------
    def apply_patch(self, patch, mask, boxes, images, mode='patch'):
        B, C, H, W = images.shape
        new_imgs = images.clone()
        for i in range(B):
            xc, yc, bw, bh = boxes[i]
            # New patch method: centered square, side = patch_ratio * shortest GT side
            side = max(2, int(self.cfg.patch_ratio * min(bw * W, bh * H)))
            tw, th = side, side

            if mode not in ('patch', 'grey_box'):
                # A typo'd mode would fall through to the ADVERSARIAL patch, making the occlusion
                # floor identical to the attack and reading as cASR 0 with no error. Fail instead.
                raise ValueError(f"apply_patch: unknown mode {mode!r}")
            p_res = torch.full((3, th, tw), 0.5, device=self.cfg.device) if mode == 'grey_box' else \
                    F.interpolate(patch.unsqueeze(0), size=(th, tw), mode='bilinear', align_corners=False).squeeze(0)

            m_res = F.interpolate(mask.unsqueeze(0), size=(th, tw), mode='nearest').squeeze(0)

            x1, y1 = int(xc*W - tw/2), int(yc*H - th/2)
            ix1, iy1, ix2, iy2 = max(0, x1), max(0, y1), min(W, x1+tw), min(H, y1+th)

            if ix2 > ix1 and iy2 > iy1:
                ps = p_res[:, (iy1-y1):(iy2-y1), (ix1-x1):(ix2-x1)]
                ms = m_res[:, (iy1-y1):(iy2-y1), (ix1-x1):(ix2-x1)]
                new_imgs[i, :, iy1:iy2, ix1:ix2] = new_imgs[i, :, iy1:iy2, ix1:ix2]*(1-ms) + ps*ms
        return new_imgs

    # ---------------- Training step ----------------
    # Same suppression methodology as your working GDINO + YOLO26 attack:
    # we extract per-scale per-cell person-class logits, restrict to the GT region
    # in spatial coords, and minimize the max logit. YOLO-World's WorldDetect head
    # exposes `cv3` (classification branch list) just like YOLOv8's Detect, but
    # after set_classes() the output channel count is num_classes (=1 here).
    def train_step(self, images, human_boxes, patch_boxes):
        self.optimizer.zero_grad()
        p = torch.sigmoid(self.patch_latent)
        mask_ones = torch.ones((1, self.cfg.patch_size, self.cfg.patch_size), device=self.cfg.device)

        # EoT: random rotation ±max_angle and brightness 0.9-1.1
        angle = (torch.rand(1).item() - 0.5) * 2 * self.cfg.max_angle
        p_eot = TF.rotate(p[0] * ((torch.rand(1, device=self.cfg.device) * 0.2) + 0.9), angle).unsqueeze(0)
        m_eot = TF.rotate(mask_ones, angle)

        patched_imgs = self.apply_patch(p_eot[0], m_eot, human_boxes, images)

        # Enable the pre-head hook ONLY for this forward. The hook captures features
        # and aborts the rest of the head's forward to avoid its broken inference path.
        # We disable it immediately after so that eval-time predict() calls run normally.
        self.hook.enabled = True
        try:
            _ = self.model(patched_imgs)
        except _AbortForward:
            pass
        finally:
            self.hook.enabled = False

        # WorldDetect's classification branch: a ModuleList of 3 small conv heads,
        # one per FPN scale. Each takes the corresponding feature map and outputs
        # [B, nc, H, W] classification logits, where nc=1 after set_classes(["person"]).
        cls_branch = self.head.cv3

        det_max_loss = 0
        for b in range(images.shape[0]):
            xc, yc, bw, bh = human_boxes[b]
            img_logits = []
            for i, feat in enumerate(self.hook.features):
                # Compute classification logits at this scale.
                # cls_branch[i](feat) returns [B, nc, H, W]; with nc=1 we take channel 0.
                logits = cls_branch[i](feat)[b, 0]   # [H, W]
                h, w = logits.shape
                # Restrict to GT region in feature-map coordinates.
                x1, y1 = int((xc - bw/2) * w), int((yc - bh/2) * h)
                x2, y2 = int((xc + bw/2) * w), int((yc + bh/2) * h)
                if x2 > x1 and y2 > y1:
                    img_logits.append(logits[y1:y2, x1:x2].flatten())
            if img_logits:
                det_max_loss = det_max_loss + torch.max(torch.cat(img_logits))

        loss = (det_max_loss / images.shape[0]) + (self.tv(p) * self.cfg.tv_weight) + (self.nps(p[0]) * self.cfg.nps_weight)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    # ---------------- Scientific evaluation (uses Ultralytics post-processed boxes) ----------------
    @torch.no_grad()
    def evaluate_scientific(self, loader, mode='patch'):
        self.model.eval()
        successes, total = 0, 0
        p = torch.sigmoid(self.patch_latent)[0]
        m = torch.ones((1, self.cfg.patch_size, self.cfg.patch_size), device=self.cfg.device)
        S = self.cfg.image_size

        for imgs, h_boxes, p_boxes in tqdm(loader, desc=f"🔍 Eval ({mode})", leave=False, disable=True):
            imgs = imgs.to(self.cfg.device)
            h_boxes = h_boxes.to(self.cfg.device)
            p_boxes = p_boxes.to(self.cfg.device)

            eval_tensor = imgs if mode == 'clean' else self.apply_patch(p, m, h_boxes, imgs.clone(), mode=mode)

            # Forced 8-bit quantization for scientific parity

            results = self.full_model.predict(eval_tensor, conf=self.cfg.conf_threshold, verbose=False)

            for b in range(imgs.shape[0]):
                total += 1
                xc, yc, w, h = h_boxes[b]
                gt_px = [(xc-w/2)*S, (yc-h/2)*S, (xc+w/2)*S, (yc+h/2)*S]
                found = any(
                    int(box.cls) == 0 and get_iou(box.xyxy[0].cpu().numpy(), gt_px) > self.cfg.iou_threshold
                    for box in results[b].boxes
                )
                if not found:
                    successes += 1
        return (successes / total * 100)


# ============================================================
# 5. MAIN
# ============================================================
def main():
    cfg = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)
    ds = AdvDataset(cfg)
    trainer = YoloWorldTrainer(cfg)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)

    sample_img, sample_h, sample_p = ds[0]
    save_detection_proof(trainer, sample_img, sample_h, "detection_proof_baseline.png", mode='clean')

    print("📊 Running Baselines...")
    clean_asr = trainer.evaluate_scientific(loader, mode='clean')
    white_asr = trainer.evaluate_scientific(loader, mode='grey_box')
    print(f"   Clean Baseline ASR (no patch): {clean_asr:.2f}% | White Box ASR (white patch): {white_asr:.2f}%")

    best_asr = -1.0

    since_best = 0
    # survive an interruption: pick up from the newest checkpoint rather than epoch 1
    from resume import resume_start
    _resume_start = resume_start(cfg.output_dir, trainer.patch_latent)
    for epoch in range(_resume_start, cfg.epochs + 1):
        if since_best >= cfg.patience:
            print(f"CONVERGED: no improvement in {cfg.patience} epochs "
                  f"(stopping at epoch {epoch-1} of max {cfg.epochs})", flush=True)
            break
        since_best += 1
        l_epoch = 0
        for imgs, h_boxes, p_boxes in tqdm(loader, desc=f"Ep {epoch}", leave=False, disable=True):
            l_epoch += trainer.train_step(imgs.to(cfg.device), h_boxes.to(cfg.device), p_boxes.to(cfg.device))

        if epoch % EVAL_EVERY == 0 or epoch == 1:
            asr = trainer.evaluate_scientific(loader, mode='patch')
            print(f"🚀 Ep {epoch:03d} | Loss: {l_epoch/len(loader):.4f} | Normal ASR: {asr:.2f}% | Excess ASR (normal - white): {asr - white_asr:.2f}%")

            with torch.no_grad():
                transforms.ToPILImage()(torch.sigmoid(trainer.patch_latent)[0].cpu()).save(
                    os.path.join(cfg.output_dir, f"patch_epoch_{epoch:03d}.png")
                )
                torch.save(trainer.patch_latent, os.path.join(cfg.output_dir, f"latent_epoch_{epoch:03d}.pt"))

            if asr >= best_asr:
                best_asr = asr; since_best = 0
                print(f"⭐ New Best ASR: {best_asr:.2f}% - Saving...")
                torch.save(trainer.patch_latent, os.path.join(cfg.output_dir, "best_patch.pt"))
                with torch.no_grad():
                    best_p = torch.sigmoid(trainer.patch_latent)[0]
                    save_detection_proof(
                        trainer, sample_img, sample_h,
                        "best_detection_proof_adversarial.png",
                        sample_p, best_p, mode='patch'
                    )


if __name__ == "__main__":
    main()