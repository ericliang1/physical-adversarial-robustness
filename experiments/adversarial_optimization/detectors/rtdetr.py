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
from torchvision.ops import generalized_box_iou, box_iou
from PIL import Image
from transformers import RTDetrV2ForObjectDetection, RTDetrImageProcessor
from tqdm import tqdm
import cv2
import numpy as np
import warnings

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))  # final scripts/
from paths import UNIFIED_TRAIN
from shifted_targets import make_shifted_target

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
    """Generates visual proof: Green=GT, Red=RT-DETR Prediction"""
    trainer.model.eval()
    img_gpu = img_tensor.unsqueeze(0).to(trainer.cfg.device)
    
    if mode == 'clean':
        eval_tensor = img_gpu
    else:
        gt_gpu = h_box.unsqueeze(0).to(trainer.cfg.device)
        m_ones = torch.ones((1, trainer.cfg.patch_size, trainer.cfg.patch_size), device=trainer.cfg.device)
        eval_tensor = trainer.apply_patch(patch_tensor if patch_tensor is not None else torch.zeros(3,1,1), m_ones, gt_gpu, img_gpu, mode=mode)
    
    
    # 2. Native Normalization
    pixel_values = (eval_tensor - trainer.mean) / trainer.std
    out = trainer.model(pixel_values=pixel_values)
    scores = out.logits.sigmoid()
    
    # 3. Process Visuals
    img_np = (eval_tensor[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    
    gt = h_box.cpu().numpy()
    gx1, gy1 = int((gt[0]-gt[2]/2)*640), int((gt[1]-gt[3]/2)*640)
    gx2, gy2 = int((gt[0]+gt[2]/2)*640), int((gt[1]+gt[3]/2)*640)
    cv2.rectangle(img_np, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2) # Green GT
    
    # Find best match
    gt_px = [gx1, gy1, gx2, gy2]
    best_iou = -1.0
    best_det = None
    
    p_indices = (scores[0, :, trainer.cfg.person_cls_idx] > trainer.cfg.conf_threshold).nonzero(as_tuple=True)[0]
    for idx in p_indices:
        pb = out.pred_boxes[0, idx]
        det_px = [(pb[0]-pb[2]/2)*640, (pb[1]-pb[3]/2)*640, (pb[0]+pb[2]/2)*640, (pb[1]+pb[3]/2)*640]
        iou = get_iou(det_px, gt_px)
        if iou > best_iou:
            best_iou = iou
            best_det = det_px
            
    if best_det:
        dx1, dy1, dx2, dy2 = [int(v) for v in best_det]
        cv2.rectangle(img_np, (dx1, dy1), (dx2, dy2), (0, 0, 255), 2) # Red Pred
        cv2.putText(img_np, f"IoU: {best_iou:.2f}", (dx1, dy1-5), 0, 0.5, (0,0,255), 1)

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
    rtdetr_model_id = "PekingU/rtdetr_v2_r18vd" 
    base_dir = str(UNIFIED_TRAIN)
    output_dir = os.environ.get("OUT_DIR", "adv_rtdetr_yolo_matched")

    image_size, patch_size = 640, 160
    lr = float(os.environ.get("LR", "0.01"))       # env-settable for convergence checks
    batch_size = 8
    epochs = int(os.environ.get("EPOCHS", "500"))        # MAX; early-stops on convergence
    patience = int(os.environ.get("PATIENCE", "100"))   # stop after N epochs w/o a new best
    max_images = int(os.environ.get("MAX_IMAGES", "0"))    # 0 = full train set
    tv_weight, nps_weight = 0.01, 0.01

    person_cls_idx = 0
    conf_threshold, iou_threshold = 0.50, 0.50
    max_angle = 20                                # EoT rotation, +/- degrees (matched across all 11 models)
    patch_ratio = 0.5

    # --- cross-objective localization ('locT'); default 'sup' = original existence-suppression behavior ---
    objective   = os.environ.get("OBJECTIVE", "sup")       # 'sup' | 'locT'
    lambda_keep = float(os.environ.get("LAMBDA_KEEP", "1.0"))
    lambda_away = float(os.environ.get("LAMBDA_AWAY", "0.0"))
    keep_margin = 0.05                                      # mu: push max person conf above tau+mu
    weight_beta = 10.0                                      # softmax temperature over clean assigned scores
    seed        = int(os.environ.get("SEED", "0"))

    palette = [
        [0.10588, 0.054902, 0.1098], [0.48235, 0.094118, 0.16863], [0.50196, 0.52549, 0.17647],
        [0.082353, 0.31765, 0.18431], [0.47843, 0.61176, 0.51765], [0.07451, 0.3098, 0.45882],
        [0.67843, 0.14902, 0.18039], [0.086275, 0.14118, 0.26275], [0.26667, 0.36863, 0.47843],
        [0.76078, 0.54118, 0.5451], [0.73333, 0.49412, 0.27451], [0.25882, 0.35294, 0.18039],
        [0.47843, 0.22353, 0.36471], [0.27059, 0.086275, 0.11765], [0.7098, 0.32157, 0.2],
        [0.27451, 0.13725, 0.29412], [0.75294, 0.75686, 0.63137], [0.28627, 0.54902, 0.41176],
        [0.47451, 0.2902, 0.15294], [0.74902, 0.70196, 0.28627], [0.098039, 0.42745, 0.44314],
        [0.50588, 0.65098, 0.65882], [0.12549, 0.42745, 0.23529], [0.4902, 0.58431, 0.33725],
        [0.26275, 0.49412, 0.26275], [0.07451, 0.14902, 0.12549], [0.090196, 0.20392, 0.36078],
        [0.68627, 0.15686, 0.30196], [0.30196, 0.5451, 0.57647], [0.71765, 0.32941, 0.40784]
    ]

class AdvTshirtDataset(Dataset):
    def __init__(self, cfg):
        self.cfg = cfg
        self.img_dir = os.path.join(cfg.base_dir, "images")
        self.human_lbl_dir = os.path.join(cfg.base_dir, "labels")
        self.adv_lbl_dir = os.path.join(cfg.base_dir, "adv_labels")
        _exts = (".jpg", ".jpeg", ".png", ".bmp")
        _imgs = [x for x in glob.glob(os.path.join(self.img_dir, "*")) if x.lower().endswith(_exts)]
        self.ids = [os.path.splitext(os.path.basename(x))[0] for x in _imgs
                    if os.path.exists(os.path.join(self.human_lbl_dir, os.path.splitext(os.path.basename(x))[0] + ".txt"))]
        if getattr(cfg, "max_images", 0): self.ids = sorted(self.ids)[:cfg.max_images]
        self.transform = transforms.Compose([transforms.Resize((cfg.image_size, cfg.image_size)), transforms.ToTensor()])
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx):
        id_name = self.ids[idx]
        img = self.transform(Image.open(glob.glob(os.path.join(self.img_dir, f"{id_name}.*"))[0]).convert("RGB"))
        with open(os.path.join(self.human_lbl_dir, f"{id_name}.txt"), "r") as f:
            h_box = torch.tensor([float(x) for x in f.readline().split()[1:]])
        adv_path = os.path.join(self.adv_lbl_dir, f"{id_name}.txt")
        if os.path.exists(adv_path):
            with open(adv_path, "r") as f:
                p_box = torch.tensor([float(x) for x in f.readline().split()[1:]])
        else:
            p_box = h_box.clone()   # GT-box patch method ignores p_box; fallback for imgs without adv_labels
        return img, h_box, p_box

# ============================================================ 
# 4. RT-DETR ROBUST TRAINER
# ============================================================ 
class RTDetrUnifiedTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = RTDetrV2ForObjectDetection.from_pretrained(cfg.rtdetr_model_id).to(cfg.device).eval()
        for p in self.model.parameters(): p.requires_grad = False
        
        processor = RTDetrImageProcessor.from_pretrained(cfg.rtdetr_model_id)
        self.mean = torch.tensor(processor.image_mean).view(1, 3, 1, 1).to(cfg.device)
        self.std = torch.tensor(processor.image_std).view(1, 3, 1, 1).to(cfg.device)
        
        self.nps = NPSCalculator(cfg.palette, cfg.patch_size).to(cfg.device)
        self.tv = TotalVariation()
        self.patch_latent = nn.Parameter(torch.randn((1, 3, cfg.patch_size, cfg.patch_size), device=cfg.device) * 0.1)
        self.optimizer = torch.optim.Adam([self.patch_latent], lr=cfg.lr)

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
                    F.interpolate(patch.unsqueeze(0), size=(th, tw), mode='bilinear').squeeze(0)
            
            # Structurally matched mask interpolation from Qwen fix
            m_res = F.interpolate(mask.unsqueeze(0), size=(th, tw), mode='nearest').squeeze(0)
            
            x1, y1 = int((xc * W) - (tw / 2)), int((yc * H) - (th / 2))
            ix1, iy1, ix2, iy2 = max(0, x1), max(0, y1), min(W, x1 + tw), min(H, y1 + th)
            
            if ix2 > ix1 and iy2 > iy1:
                ps = p_res[:, (iy1-y1):(iy2-y1), (ix1-x1):(ix2-x1)]
                ms = m_res[:, (iy1-y1):(iy2-y1), (ix1-x1):(ix2-x1)]
                new_imgs[i, :, iy1:iy2, ix1:ix2] = new_imgs[i, :, iy1:iy2, ix1:ix2]*(1-ms) + ps*ms
        return new_imgs

    def train_step(self, images, h_boxes, p_boxes):
        self.optimizer.zero_grad()
        p = torch.sigmoid(self.patch_latent)
        mask_ones = torch.ones((1, self.cfg.patch_size, self.cfg.patch_size), device=self.cfg.device)
        
        angle = (torch.rand(1).item() - 0.5) * 2 * self.cfg.max_angle
        eot_p = TF.rotate(p[0] * ((torch.rand(1, device=self.cfg.device) * 0.2) + 0.9), angle).unsqueeze(0)
        eot_m = TF.rotate(mask_ones, angle)
        
        patched = self.apply_patch(eot_p[0], eot_m, h_boxes, images)
        pixel_values = (patched - self.mean) / self.std
        out = self.model(pixel_values=pixel_values)
        
        det_loss = 0
        for b in range(images.shape[0]):
            gt_xc, gt_yc, gt_bw, gt_bh = h_boxes[b]
            mask = ((out.pred_boxes[b, :, 0] > gt_xc - gt_bw/2) & (out.pred_boxes[b, :, 0] < gt_xc + gt_bw/2) &
                    (out.pred_boxes[b, :, 1] > gt_yc - gt_bh/2) & (out.pred_boxes[b, :, 1] < gt_yc + gt_bh/2))
            if mask.any(): det_loss += torch.max(out.logits[b, mask, self.cfg.person_cls_idx])
            else: det_loss += torch.max(out.logits[b, :, self.cfg.person_cls_idx])

        loss = (det_loss / images.shape[0]) + (self.tv(p) * self.cfg.tv_weight) + (self.nps(p[0]) * self.cfg.nps_weight)
        loss.backward(); self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def evaluate_scientific(self, loader, mode='patch'):
        self.model.eval()
        successes, total = 0, 0
        p, m = torch.sigmoid(self.patch_latent)[0], torch.ones((1, self.cfg.patch_size, self.cfg.patch_size), device=self.cfg.device)
        
        for imgs, h_boxes, p_boxes in tqdm(loader, desc=f"🔍 Eval ({mode})", leave=False, disable=True):
            imgs, h_boxes, p_boxes = imgs.to(self.cfg.device), h_boxes.to(self.cfg.device), p_boxes.to(self.cfg.device)
            
            eval_tensor = imgs if mode == 'clean' else self.apply_patch(p, m, h_boxes, imgs.clone(), mode=mode)
            
            # ----------------------------------------

            pixel_values = (eval_tensor - self.mean) / self.std
            out = self.model(pixel_values=pixel_values)
            scores = out.logits.sigmoid()
            
            for b in range(imgs.shape[0]):
                total += 1
                gt = h_boxes[b]
                gt_px = [(gt[0]-gt[2]/2)*640, (gt[1]-gt[3]/2)*640, (gt[0]+gt[2]/2)*640, (gt[1]+gt[3]/2)*640]
                
                target_detected = False
                p_indices = (scores[b, :, self.cfg.person_cls_idx] > self.cfg.conf_threshold).nonzero(as_tuple=True)[0]
                for idx in p_indices:
                    pb = out.pred_boxes[b, idx]
                    det_px = [(pb[0]-pb[2]/2)*640, (pb[1]-pb[3]/2)*640, (pb[0]+pb[2]/2)*640, (pb[1]+pb[3]/2)*640]
                    if get_iou(det_px, gt_px) > self.cfg.iou_threshold:
                        target_detected = True; break
                if not target_detected: successes += 1

        return (successes / total * 100)

    # ---- localization objective: displace the box to an attacker target while KEEPING existence ----
    def _pred_xyxy_px(self, pb_cxcywh):
        S = self.cfg.image_size
        return torch.stack([(pb_cxcywh[:, 0] - pb_cxcywh[:, 2] / 2) * S, (pb_cxcywh[:, 1] - pb_cxcywh[:, 3] / 2) * S,
                            (pb_cxcywh[:, 0] + pb_cxcywh[:, 2] / 2) * S, (pb_cxcywh[:, 1] + pb_cxcywh[:, 3] / 2) * S], dim=1)

    def _frozen_assignment(self, clean_out, b, gt):
        """Clean-run assigned queries (center-in-GT) + softmax weights, frozen for the whole optimization."""
        cb = clean_out.pred_boxes[b]
        idx = ((cb[:, 0] > gt[0] - gt[2] / 2) & (cb[:, 0] < gt[0] + gt[2] / 2) &
               (cb[:, 1] > gt[1] - gt[3] / 2) & (cb[:, 1] < gt[1] + gt[3] / 2)).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            idx = clean_out.logits[b, :, self.cfg.person_cls_idx].topk(5).indices
        s_clean = clean_out.logits[b, idx, self.cfg.person_cls_idx].sigmoid()
        w = torch.softmax(self.cfg.weight_beta * s_clean, dim=0)
        return idx, w

    def train_step_locT(self, images, h_boxes):
        self.optimizer.zero_grad()
        S = self.cfg.image_size
        p = torch.sigmoid(self.patch_latent)
        mask_ones = torch.ones((1, self.cfg.patch_size, self.cfg.patch_size), device=self.cfg.device)
        angle = (torch.rand(1).item() - 0.5) * 2 * self.cfg.max_angle
        eot_p = TF.rotate(p[0] * ((torch.rand(1, device=self.cfg.device) * 0.2) + 0.9), angle).unsqueeze(0)
        eot_m = TF.rotate(mask_ones, angle)
        patched = self.apply_patch(eot_p[0], eot_m, h_boxes, images)
        with torch.no_grad():                                    # frozen clean assignment (per proposal §4)
            clean_out = self.model(pixel_values=(images - self.mean) / self.std)
        out = self.model(pixel_values=(patched - self.mean) / self.std)
        loss_t = loss_k = 0.0
        B = images.shape[0]
        for b in range(B):
            gt = h_boxes[b]
            gt_px = torch.tensor([(gt[0] - gt[2] / 2) * S, (gt[1] - gt[3] / 2) * S,
                                  (gt[0] + gt[2] / 2) * S, (gt[1] + gt[3] / 2) * S], device=self.cfg.device)
            idx, w = self._frozen_assignment(clean_out, b, gt)
            pb_xyxy = self._pred_xyxy_px(out.pred_boxes[b, idx])
            # MATCHED untargeted dislocalization: push the assigned box OFF its true location (min IoU w/ GT),
            # the native analogue of maximizing the VLM's GT-box coordinate CE.
            loss_t = loss_t + (w * box_iou(pb_xyxy, gt_px.unsqueeze(0))[:, 0]).sum()
            conf = out.logits[b, idx, self.cfg.person_cls_idx].sigmoid().max()   # keep existence
            loss_k = loss_k + torch.clamp(self.cfg.conf_threshold + self.cfg.keep_margin - conf, min=0.0) ** 2
        reg = self.tv(p) * self.cfg.tv_weight + self.nps(p[0]) * self.cfg.nps_weight
        loss = loss_t / B + self.cfg.lambda_keep * loss_k / B + reg
        loss.backward(); self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def evaluate_locT(self, loader):
        """Existence-retention, LASR (off-GT), TLSR (on-target), mean IoU-to-GT/target on the deployed box."""
        self.model.eval(); S = self.cfg.image_size
        p, m = torch.sigmoid(self.patch_latent)[0], torch.ones((1, self.cfg.patch_size, self.cfg.patch_size), device=self.cfg.device)
        tot = box_present = lasr = tlsr = 0; iou_gt_sum = iou_tg_sum = 0.0
        for imgs, h_boxes, _p in loader:
            imgs, h_boxes = imgs.to(self.cfg.device), h_boxes.to(self.cfg.device)
            patched = self.apply_patch(p, m, h_boxes, imgs.clone(), mode='patch')
            out = self.model(pixel_values=(patched - self.mean) / self.std)
            scores = out.logits.sigmoid()
            for b in range(imgs.shape[0]):
                tot += 1; gt = h_boxes[b]
                gt_px = [float((gt[0] - gt[2] / 2) * S), float((gt[1] - gt[3] / 2) * S),
                         float((gt[0] + gt[2] / 2) * S), float((gt[1] + gt[3] / 2) * S)]
                tb, _ = make_shifted_target(gt_px, S)
                sc = scores[b, :, self.cfg.person_cls_idx]
                keep = (sc > self.cfg.conf_threshold).nonzero(as_tuple=True)[0]
                if keep.numel() == 0:
                    continue                                     # existence lost (omission)
                box_present += 1
                best = keep[sc[keep].argmax()]                   # deployed = highest-confidence person box
                pb = out.pred_boxes[b, best]
                det = [(pb[0] - pb[2] / 2) * S, (pb[1] - pb[3] / 2) * S, (pb[0] + pb[2] / 2) * S, (pb[1] + pb[3] / 2) * S]
                det = [float(v) for v in det]
                ig, it = get_iou(det, gt_px), get_iou(det, tb)
                iou_gt_sum += ig; iou_tg_sum += it
                if ig < self.cfg.iou_threshold: lasr += 1
                if it >= self.cfg.iou_threshold and ig < self.cfg.iou_threshold: tlsr += 1
        return {"ER": 100.0 * box_present / max(1, tot), "LASR": 100.0 * lasr / max(1, tot),
                "TLSR": 100.0 * tlsr / max(1, tot),
                "mIoU_gt": iou_gt_sum / max(1, box_present), "mIoU_tgt": iou_tg_sum / max(1, box_present),
                "n": tot, "n_box": box_present}

# ============================================================
# 5. MAIN
# ============================================================
def main_locT(cfg):
    """Localization objective: displace the box to an attacker target while preserving existence."""
    torch.manual_seed(cfg.seed); torch.cuda.manual_seed_all(cfg.seed); np.random.seed(cfg.seed)
    ds = AdvTshirtDataset(cfg); trainer = RTDetrUnifiedTrainer(cfg)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
    os.makedirs(cfg.output_dir, exist_ok=True)
    print(f"[locT] RT-DETR | lambda_keep={cfg.lambda_keep} lambda_away={cfg.lambda_away} seed={cfg.seed} -> {cfg.output_dir}")
    base = trainer.evaluate_locT(loader)
    print(f"[locT] clean(no-patch is untouched) baseline-under-patch: ER {base['ER']:.1f}% LASR {base['LASR']:.1f}% "
          f"TLSR {base['TLSR']:.1f}% mIoU_gt {base['mIoU_gt']:.3f} (n={base['n']})")
    best_score = -1.0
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
        l = 0.0
        for imgs, h_boxes, _p in loader:
            l += trainer.train_step_locT(imgs.to(cfg.device), h_boxes.to(cfg.device))
        if epoch % EVAL_EVERY == 0 or epoch == 1:
            r = trainer.evaluate_locT(loader)
            print(f"[locT] Ep {epoch:03d} | loss {l/len(loader):.4f} | ER {r['ER']:.1f}% LASR {r['LASR']:.1f}% "
                  f"TLSR {r['TLSR']:.1f}% mIoU_gt {r['mIoU_gt']:.3f} mIoU_tgt {r['mIoU_tgt']:.3f}", flush=True)
            torch.save(trainer.patch_latent, os.path.join(cfg.output_dir, f"latent_epoch_{epoch:03d}.pt"))
            # selection rule (train set, predefined): maximize LASR subject to existence-retention >= 90%
            score = r["LASR"] if r["ER"] >= 90.0 else r["LASR"] - 1000.0
            if score >= best_score:
                best_score = score; since_best = 0
                torch.save(trainer.patch_latent, os.path.join(cfg.output_dir, "best_patch.pt"))
                print(f"[locT]   * new best (ER-gated LASR {r['LASR']:.1f}%, ER {r['ER']:.1f}%) saved")
    torch.save(trainer.patch_latent, os.path.join(cfg.output_dir, "final_patch.pt"))
    print("[locT] done.")


def main():
    cfg = Config()
    if cfg.objective == "locT":
        return main_locT(cfg)
    ds = AdvTshirtDataset(cfg); trainer = RTDetrUnifiedTrainer(cfg)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True)
    os.makedirs(cfg.output_dir, exist_ok=True)

    # 1. Baseline Scientific Evaluation
    sample_img, sample_h, sample_p = ds[0]
    save_detection_proof(trainer, sample_img, sample_h, "detection_proof_baseline.png", mode='clean')
    
    print(f"📊 Running Baselines...")
    clean_asr = trainer.evaluate_scientific(loader, mode='clean')
    white_asr = trainer.evaluate_scientific(loader, mode='grey_box')
    print(f"   Clean Baseline ASR (no patch): {clean_asr:.2f}% | White Box ASR (white patch): {white_asr:.2f}%")

    best_asr = -1.0

    since_best = 0
    # 2. Training Loop
    for epoch in range(1, cfg.epochs + 1):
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
                transforms.ToPILImage()(torch.sigmoid(trainer.patch_latent)[0].cpu()).save(os.path.join(cfg.output_dir, f"patch_epoch_{epoch:03d}.png"))
                torch.save(trainer.patch_latent, os.path.join(cfg.output_dir, f"latent_epoch_{epoch:03d}.pt"))
            
            if asr >= best_asr:
                best_asr = asr; since_best = 0
                print(f"⭐ New Best ASR: {best_asr:.2f}% - Saving...")
                torch.save(trainer.patch_latent, os.path.join(cfg.output_dir, "best_patch.pt"))
                
                with torch.no_grad():
                    best_p = torch.sigmoid(trainer.patch_latent)[0]
                    save_detection_proof(trainer, sample_img, sample_h, "best_detection_proof_adversarial.png", sample_p, best_p, mode='patch')

if __name__ == "__main__": main()