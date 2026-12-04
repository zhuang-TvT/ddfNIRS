from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(labels, predictions, probabilities, num_classes: int) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if num_classes == 2:
        tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        try:
            auc = float(roc_auc_score(labels, probabilities[:, 1]))
        except ValueError:
            auc = 0.0
        return {
            "accuracy": float(accuracy_score(labels, predictions)),
            "f1": float(f1),
            "precision": float(precision),
            "recall": float(recall),
            "sensitivity": float(recall),
            "specificity": float(specificity),
            "balanced_accuracy": float(0.5 * (recall + specificity)),
            "auc": auc,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        }

    output = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_precision": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=list(range(num_classes))
        ).tolist(),
        "per_class_f1": f1_score(
            labels,
            predictions,
            labels=list(range(num_classes)),
            average=None,
            zero_division=0,
        ).tolist(),
    }
    try:
        output["macro_auc_ovr"] = float(
            roc_auc_score(
                labels,
                probabilities,
                labels=list(range(num_classes)),
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        output["macro_auc_ovr"] = 0.0
    return output
