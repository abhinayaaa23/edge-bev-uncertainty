import os
import glob
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from model import UNetMCDropout

TOP, SCALE = 0.65, 2
CLASSES = ["floor", "white_marking", "yellow_marking", "crossing", "arrow"]
NUM_CLASSES = len(CLASSES)

def strip(img):
    band = img[int(img.shape[0] * TOP):]
    return cv2.resize(band, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)

class FloorStripDataset(Dataset):
    def __init__(self, data_root, split="train", split_csv="split_tilt_v3.csv"):
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.samples = []

        if split_csv and os.path.exists(split_csv):
            df = pd.read_csv(split_csv)
            col = "file" if "file" in df.columns else "filename"
            fnames = df[df["split"] == split][col].tolist()
            for f in fnames:
                # Check both flat (data/images/f) and split-subfolder (data/images/split/f)
                img_p = os.path.join(data_root, "images", split, f)
                if not os.path.exists(img_p):
                    img_p = os.path.join(data_root, "images", f)

                mask_p = os.path.join(data_root, "masks", split, f)
                if not os.path.exists(mask_p):
                    mask_p = os.path.join(data_root, "masks", f)

                if os.path.exists(img_p) and os.path.exists(mask_p):
                    self.samples.append((img_p, mask_p))
        else:
            img_paths = sorted(glob.glob(os.path.join(data_root, "images", split, "*.png")))
            for img_p in img_paths:
                mask_p = os.path.join(data_root, "masks", split, os.path.basename(img_p))
                if os.path.exists(mask_p):
                    self.samples.append((img_p, mask_p))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_p, mask_p = self.samples[idx]

        img = cv2.cvtColor(cv2.imread(img_p), cv2.COLOR_BGR2RGB)
        img = strip(img)
        img = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1))

        mask = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
        if mask.shape != (336, 1280):
            mask = cv2.resize(mask, (1280, 336), interpolation=cv2.INTER_NEAREST)

        return img_tensor, torch.from_numpy(mask.astype(np.int64)), os.path.basename(img_p)

def evaluate_metrics(preds, targets, tol=3):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    strict_ious = []
    tolerant_f1s = []

    for cls in range(NUM_CLASSES):
        pred_mask = (preds == cls).astype(np.uint8)
        gt_mask = (targets == cls).astype(np.uint8)

        inter = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()
        strict_ious.append(inter / union if union > 0 else np.nan)

        if cls > 0:
            tp_p, fp_p, tp_g, fn_g = 0, 0, 0, 0
            for p_i, g_i in zip(pred_mask, gt_mask):
                g_dil = cv2.dilate(g_i, kernel)
                p_dil = cv2.dilate(p_i, kernel)
                tp_p += np.logical_and(p_i, g_dil).sum()
                fp_p += np.logical_and(p_i, 1 - g_dil).sum()
                tp_g += np.logical_and(g_i, p_dil).sum()
                fn_g += np.logical_and(g_i, 1 - p_dil).sum()

            prec = tp_p / (tp_p + fp_p + 1e-8)
            rec = tp_g / (tp_g + fn_g + 1e-8)
            tolerant_f1s.append(2 * prec * rec / (prec + rec + 1e-8))

    return strict_ious, float(np.mean(tolerant_f1s))

def train(data_root="data", split_csv="split_tilt_v3.csv", max_steps=400, tol=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = FloorStripDataset(data_root, split="train", split_csv=split_csv)
    val_ds = FloorStripDataset(data_root, split="val", split_csv=split_csv)
    print(f"Loaded {len(train_ds)} train samples and {len(val_ds)} val samples.")

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    model = UNetMCDropout(encoder_name="resnet18", num_classes=NUM_CLASSES, dropout_p=0.2).to(device)
    dice_loss = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
    weights = torch.tensor([0.5, 4.0, 2.0, 1.5, 3.0], device=device)
    ce_loss = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    step = 0
    best_tol_f1 = -1.0

    while step < max_steps:
        model.train()
        for imgs, masks, _ in train_loader:
            if step >= max_steps:
                break
            imgs, masks = imgs.to(device), masks.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = 0.5 * dice_loss(logits, masks) + 0.5 * ce_loss(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1

            if step % 50 == 0 or step == max_steps:
                model.eval()
                all_preds, all_targets = [], []
                with torch.no_grad():
                    for v_imgs, v_masks, _ in val_loader:
                        v_logits = model(v_imgs.to(device))
                        all_preds.append(v_logits.argmax(dim=1).cpu().numpy())
                        all_targets.append(v_masks.numpy())

                preds_np = np.concatenate(all_preds, axis=0)
                targets_np = np.concatenate(all_targets, axis=0)
                ious, tol_f1 = evaluate_metrics(preds_np, targets_np, tol=tol)
                print(f"Step {step:03d} | Tol-F1: {tol_f1:.4f} | IoUs: {[round(x, 3) for x in ious]}")

                if tol_f1 > best_tol_f1:
                    best_tol_f1 = tol_f1
                    torch.save(model.state_dict(), "best_unet_resnet18.pth")
                model.train()

if __name__ == "__main__":
    train()
