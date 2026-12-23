import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model import UNetMCDropout
from train_unet import FloorStripDataset, NUM_CLASSES

def compute_ece(probs, targets, n_bins=15):
    """Computes Expected Calibration Error (ECE) across all pixels."""
    confidences, predictions = torch.max(probs, dim=1)
    accuracies = predictions.eq(targets)

    confidences = confidences.flatten()
    accuracies = accuracies.flatten().float()

    bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    ece = torch.zeros(1, device=probs.device)

    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece.item()

def fit_temperature(model, val_loader, device):
    """Finds optimal temperature T > 0 on the validation set to minimize NLL."""
    model.eval()
    logits_list, targets_list = [], []
    with torch.no_grad():
        for imgs, masks, _ in val_loader:
            logits = model(imgs.to(device))
            # Subsample pixels to keep L-BFGS fast and low-memory on RTX 4050
            logits_flat = logits.permute(0, 2, 3, 1).reshape(-1, NUM_CLASSES)[::16]
            masks_flat = masks.to(device).reshape(-1)[::16]
            logits_list.append(logits_flat)
            targets_list.append(masks_flat)

    val_logits = torch.cat(logits_list, dim=0)
    val_targets = torch.cat(targets_list, dim=0)

    temperature = nn.Parameter(torch.ones(1, device=device))
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    nll_criterion = nn.CrossEntropyLoss()

    def eval_step():
        optimizer.zero_grad()
        loss = nll_criterion(val_logits / temperature.clamp(min=1e-3), val_targets)
        loss.backward()
        return loss

    optimizer.step(eval_step)
    return temperature.clamp(min=1e-3).item()

def evaluate_uncertainty(data_root="data", split_csv="split_tilt_v3.csv", ckpt_path="best_unet_resnet18.pth", mc_passes=15):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_ds = FloorStripDataset(data_root, split="val", split_csv=split_csv)
    test_ds = FloorStripDataset(data_root, split="test", split_csv=split_csv)

    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = UNetMCDropout(encoder_name="resnet18", num_classes=NUM_CLASSES, dropout_p=0.2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    # 1. Fit Temperature Scaling on validation set
    opt_T = fit_temperature(model, val_loader, device)
    print(f"Optimal Temperature T (fitted on val): {opt_T:.4f}")

    os.makedirs("uncertainty_outputs", exist_ok=True)
    ece_uncal, ece_temp, ece_mc = [], [], []

    for imgs, masks, fnames in test_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        fname = fnames[0]

        # --- Deterministic Pass (MSP, Predictive Entropy, Temperature Scaling) ---
        model.eval()
        with torch.no_grad():
            logits = model(imgs)
            probs = F.softmax(logits, dim=1)
            probs_temp = F.softmax(logits / opt_T, dim=1)

            # Method 1: Max Softmax uncertainty (1 - max_prob)
            u_msp = 1.0 - probs.max(dim=1).values

            # Method 2: Predictive Entropy
            u_entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)

            # Method 3: Temperature-Scaled Entropy
            u_temp_entropy = -(probs_temp * torch.log(probs_temp + 1e-8)).sum(dim=1)

            ece_uncal.append(compute_ece(probs, masks))
            ece_temp.append(compute_ece(probs_temp, masks))

        # --- Method 4: MC Dropout (N stochastic passes) ---
        model.enable_mc_dropout()
        mc_probs_list = []
        with torch.no_grad():
            for _ in range(mc_passes):
                mc_logits = model(imgs)
                mc_probs_list.append(F.softmax(mc_logits, dim=1))

        mc_probs = torch.stack(mc_probs_list, dim=0)        # [N, B, C, H, W]
        mean_mc_probs = mc_probs.mean(dim=0)                # [B, C, H, W]

        # Total predictive uncertainty & Epistemic uncertainty (Mutual Information)
        u_mc_total = -(mean_mc_probs * torch.log(mean_mc_probs + 1e-8)).sum(dim=1)
        expected_entropy = -(mc_probs * torch.log(mc_probs + 1e-8)).sum(dim=2).mean(dim=0)
        u_mc_epistemic = u_mc_total - expected_entropy

        ece_mc.append(compute_ece(mean_mc_probs, masks))

        # Save pixel-wise uncertainty maps for paper figures & downstream metrics
        np.savez_compressed(
            os.path.join("uncertainty_outputs", fname.replace(".png", ".npz")),
            u_msp=u_msp[0].cpu().numpy(),
            u_entropy=u_entropy[0].cpu().numpy(),
            u_temp_entropy=u_temp_entropy[0].cpu().numpy(),
            u_mc_total=u_mc_total[0].cpu().numpy(),
            u_mc_epistemic=u_mc_epistemic[0].cpu().numpy(),
            pred=mean_mc_probs.argmax(dim=1)[0].cpu().numpy(),
            target=masks[0].cpu().numpy(),
        )

    print(f"Test ECE (Uncalibrated / MSP & Entropy): {np.mean(ece_uncal):.4f}")
    print(f"Test ECE (Temperature Scaled):           {np.mean(ece_temp):.4f}")
    print(f"Test ECE (MC Dropout, N={mc_passes}):            {np.mean(ece_mc):.4f}")

if __name__ == "__main__":
    evaluate_uncertainty()
