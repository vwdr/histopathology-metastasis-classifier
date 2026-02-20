from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve

from src.calibration import TemperatureScaler, apply_temperature
from src.data import make_pcam_loaders
from src.metrics import compute_classification_summary, reliability_bins
from src.models import backbone_default_image_size, create_model
from src.training import collect_logits_targets, evaluate_auc_from_logits, run_train_epoch



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train histopathology metastasis classifier on PCam.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs/run")
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["resnet50", "vit_b_16"])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--specificity-target", type=float, default=0.95)
    parser.add_argument("--abstain-confidence", type=float, default=0.20)
    parser.add_argument("--train-fraction", type=float, default=0.20, help="Use <1.0 for fast demo runs")
    parser.add_argument("--val-fraction", type=float, default=1.0)
    parser.add_argument("--test-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()



def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))



def save_reliability_plot(output_dir: Path, raw_bins: Dict[str, np.ndarray], cal_bins: Dict[str, np.ndarray]) -> None:
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    plt.plot(raw_bins["confidence"], raw_bins["accuracy"], marker="o", label="Raw")
    plt.plot(cal_bins["confidence"], cal_bins["accuracy"], marker="o", label="Temperature-scaled")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title("Reliability Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "reliability_curve.png", dpi=200)
    plt.close()



def save_roc_plot(output_dir: Path, y_true: np.ndarray, raw_probs: np.ndarray, cal_probs: np.ndarray) -> None:
    fpr_raw, tpr_raw, _ = roc_curve(y_true, raw_probs)
    fpr_cal, tpr_cal, _ = roc_curve(y_true, cal_probs)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr_raw, tpr_raw, label="Raw")
    plt.plot(fpr_cal, tpr_cal, label="Temperature-scaled")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=200)
    plt.close()



def save_confusion_matrix_plot(output_dir: Path, y_true: np.ndarray, probs: np.ndarray, threshold: float) -> None:
    preds = (probs >= threshold).astype(np.int32)
    cm = confusion_matrix(y_true.astype(np.int32), preds, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["non-metastatic", "metastatic"])
    disp.plot(cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix @ threshold={threshold:.3f}")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close()



def evaluate_abstain(y_true: np.ndarray, probs: np.ndarray, threshold: float, min_confidence: float) -> Dict[str, float]:
    confidence = np.abs(probs - 0.5) * 2.0
    abstain_mask = confidence < min_confidence
    cover_mask = ~abstain_mask

    preds = (probs >= threshold).astype(np.int32)
    y_true_int = y_true.astype(np.int32)

    coverage = float(cover_mask.mean())
    if cover_mask.any():
        selective_acc = float((preds[cover_mask] == y_true_int[cover_mask]).mean())
    else:
        selective_acc = 0.0

    return {
        "min_confidence": float(min_confidence),
        "coverage": coverage,
        "abstain_rate": float(abstain_mask.mean()),
        "accuracy_on_covered": selective_acc,
    }



def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_size = args.image_size or backbone_default_image_size(args.backbone)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    loaders = make_pcam_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=image_size,
        download=not args.no_download,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )

    model = create_model(backbone=args.backbone, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_auc = -np.inf
    best_ckpt_path = output_dir / "best_model.pt"

    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_train_epoch(model, loaders.train, optimizer, criterion, device)
        val_logits, val_targets = collect_logits_targets(model, loaders.val, device)
        val_auc = evaluate_auc_from_logits(val_logits, val_targets)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_roc_auc": val_auc})
        print(f"epoch={epoch} train_loss={train_loss:.4f} val_roc_auc={val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": args.backbone,
                    "image_size": image_size,
                    "val_roc_auc": val_auc,
                },
                best_ckpt_path,
            )

    checkpoint = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    val_logits_np, val_targets_np = collect_logits_targets(model, loaders.val, device)
    test_logits_np, test_targets_np = collect_logits_targets(model, loaders.test, device)

    temp_model = TemperatureScaler().to(device)
    learned_temperature = temp_model.fit(
        logits=torch.from_numpy(val_logits_np).to(device),
        targets=torch.from_numpy(val_targets_np).to(device),
    )

    raw_probs = sigmoid_np(test_logits_np)
    cal_logits = apply_temperature(torch.from_numpy(test_logits_np), learned_temperature).numpy()
    cal_probs = sigmoid_np(cal_logits)

    raw_summary = compute_classification_summary(
        y_true=test_targets_np,
        y_prob=raw_probs,
        threshold=0.5,
        specificity_target=args.specificity_target,
    )
    cal_summary = compute_classification_summary(
        y_true=test_targets_np,
        y_prob=cal_probs,
        threshold=0.5,
        specificity_target=args.specificity_target,
    )

    abstain_metrics = evaluate_abstain(
        y_true=test_targets_np,
        probs=cal_probs,
        threshold=0.5,
        min_confidence=args.abstain_confidence,
    )

    raw_bins = reliability_bins(test_targets_np, raw_probs)
    cal_bins = reliability_bins(test_targets_np, cal_probs)

    save_reliability_plot(output_dir, raw_bins, cal_bins)
    save_roc_plot(output_dir, test_targets_np, raw_probs, cal_probs)
    save_confusion_matrix_plot(output_dir, test_targets_np, cal_probs, threshold=0.5)

    reliability_df = pd.DataFrame(
        {
            "bin_center": raw_bins["bin_center"],
            "raw_accuracy": raw_bins["accuracy"],
            "raw_confidence": raw_bins["confidence"],
            "raw_count": raw_bins["count"],
            "cal_accuracy": cal_bins["accuracy"],
            "cal_confidence": cal_bins["confidence"],
            "cal_count": cal_bins["count"],
        }
    )
    reliability_df.to_csv(output_dir / "reliability_curve.csv", index=False)

    cm_df = pd.DataFrame(cal_summary.confusion_matrix, index=["true_0", "true_1"], columns=["pred_0", "pred_1"])
    cm_df.to_csv(output_dir / "confusion_matrix.csv")

    metrics_payload = {
        "config": {
            "backbone": args.backbone,
            "image_size": image_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "specificity_target": args.specificity_target,
            "abstain_confidence": args.abstain_confidence,
            "train_fraction": args.train_fraction,
            "val_fraction": args.val_fraction,
            "test_fraction": args.test_fraction,
        },
        "temperature": learned_temperature,
        "raw": {
            "roc_auc": raw_summary.roc_auc,
            "sensitivity_at_specificity": raw_summary.sensitivity_at_specificity,
            "specificity_target": raw_summary.specificity_target,
            "threshold_for_specificity": raw_summary.threshold_for_specificity,
            "ece": raw_summary.ece,
            "confusion_matrix": raw_summary.confusion_matrix.tolist(),
        },
        "calibrated": {
            "roc_auc": cal_summary.roc_auc,
            "sensitivity_at_specificity": cal_summary.sensitivity_at_specificity,
            "specificity_target": cal_summary.specificity_target,
            "threshold_for_specificity": cal_summary.threshold_for_specificity,
            "ece": cal_summary.ece,
            "confusion_matrix": cal_summary.confusion_matrix.tolist(),
        },
        "abstain": abstain_metrics,
        "history": history,
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    deploy_ckpt = {
        "model_state_dict": model.state_dict(),
        "backbone": args.backbone,
        "image_size": image_size,
        "temperature": learned_temperature,
        "metrics": metrics_payload,
    }
    torch.save(deploy_ckpt, output_dir / "model_for_app.pt")

    print(json.dumps({
        "best_val_roc_auc": best_val_auc,
        "test_roc_auc_raw": raw_summary.roc_auc,
        "test_roc_auc_calibrated": cal_summary.roc_auc,
        "test_ece_raw": raw_summary.ece,
        "test_ece_calibrated": cal_summary.ece,
        "abstain": abstain_metrics,
        "artifact_dir": str(output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
