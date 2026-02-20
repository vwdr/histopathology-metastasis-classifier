from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm



def run_train_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
) -> float:
    model.train()
    running_loss = 0.0

    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def collect_logits_targets(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits = []
    all_targets = []

    for images, targets in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        all_logits.append(logits.detach().cpu())
        all_targets.append(targets.squeeze(1).cpu())

    logits_np = torch.cat(all_logits).numpy()
    targets_np = torch.cat(all_targets).numpy()
    return logits_np, targets_np



def evaluate_auc_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    probs = 1.0 / (1.0 + np.exp(-logits))
    return float(roc_auc_score(targets, probs))



def epoch_summary(epoch: int, train_loss: float, val_auc: float) -> Dict[str, float]:
    return {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_roc_auc": val_auc,
    }
