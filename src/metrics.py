from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


@dataclass
class EvaluationSummary:
    roc_auc: float
    sensitivity_at_specificity: float
    specificity_target: float
    threshold_for_specificity: float
    ece: float
    confusion_matrix: np.ndarray



def sensitivity_at_fixed_specificity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    specificity_target: float = 0.95,
) -> Tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1.0 - fpr

    valid = np.where(specificity >= specificity_target)[0]
    if len(valid) == 0:
        idx = int(np.argmax(specificity))
    else:
        idx = valid[np.argmax(tpr[valid])]

    return float(tpr[idx]), float(thresholds[idx])



def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    y_true = y_true.astype(np.float32)
    y_prob = y_prob.astype(np.float32)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lower, upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (y_prob > lower) & (y_prob <= upper)
        if not np.any(in_bin):
            continue
        bin_acc = y_true[in_bin].mean()
        bin_conf = y_prob[in_bin].mean()
        ece += np.abs(bin_acc - bin_conf) * in_bin.mean()

    return float(ece)



def reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> Dict[str, np.ndarray]:
    y_true = y_true.astype(np.float32)
    y_prob = y_prob.astype(np.float32)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2.0

    acc_values = []
    conf_values = []
    counts = []
    for lower, upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (y_prob > lower) & (y_prob <= upper)
        count = int(in_bin.sum())
        counts.append(count)
        if count == 0:
            acc_values.append(np.nan)
            conf_values.append(np.nan)
        else:
            acc_values.append(float(y_true[in_bin].mean()))
            conf_values.append(float(y_prob[in_bin].mean()))

    return {
        "bin_center": centers,
        "accuracy": np.array(acc_values, dtype=np.float32),
        "confidence": np.array(conf_values, dtype=np.float32),
        "count": np.array(counts, dtype=np.int64),
    }



def compute_classification_summary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    specificity_target: float = 0.95,
) -> EvaluationSummary:
    roc_auc = float(roc_auc_score(y_true, y_prob))
    sens, threshold_at_spec = sensitivity_at_fixed_specificity(
        y_true=y_true,
        y_prob=y_prob,
        specificity_target=specificity_target,
    )
    ece = expected_calibration_error(y_true=y_true, y_prob=y_prob)

    preds = (y_prob >= threshold).astype(np.int32)
    cm = confusion_matrix(y_true.astype(np.int32), preds, labels=[0, 1])

    return EvaluationSummary(
        roc_auc=roc_auc,
        sensitivity_at_specificity=sens,
        specificity_target=specificity_target,
        threshold_for_specificity=threshold_at_spec,
        ece=ece,
        confusion_matrix=cm,
    )
