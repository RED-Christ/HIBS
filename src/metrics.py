from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)


def compute_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute classification metrics for anomaly detection.

    labels:
        Ground-truth labels, where 1 = anomaly and 0 = normal.

    probs:
        Predicted anomaly probabilities.

    threshold:
        Decision threshold used to convert probabilities into binary predictions.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)

    preds = (probs >= threshold).astype(int)

    # AUC/AP require at least two classes.
    if len(np.unique(labels)) > 1:
        auc = roc_auc_score(labels, probs)
        ap = average_precision_score(labels, probs)
    else:
        auc = 0.0
        ap = 0.0

    metrics = {
        "auc": float(auc),
        "ap": float(ap),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "acc": float(accuracy_score(labels, preds)),
    }

    return metrics


def find_best_f1_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    min_threshold: float = 0.05,
    max_threshold: float = 0.95,
    num_thresholds: int = 181,
) -> Tuple[float, float]:
    """
    Find the threshold that maximizes F1 on validation data.

    Important:
        This should be used only on validation data, never on test data.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)

    thresholds = np.linspace(min_threshold, max_threshold, num_thresholds)

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in thresholds:
        preds = (probs >= threshold).astype(int)
        f1 = f1_score(labels, preds, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(threshold)

    return best_threshold, float(best_f1)


def precision_recall_at_k(
    labels: np.ndarray,
    probs: np.ndarray,
    k: int,
) -> Dict[str, float]:
    """
    Compute Precision@K and Recall@K.

    Useful for anomaly detection when only the top-ranked anomalies are inspected.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)

    if k <= 0:
        raise ValueError("k must be greater than 0.")

    k = min(k, len(labels))

    ranked_indices = np.argsort(-probs)
    top_k = ranked_indices[:k]

    hits = labels[top_k].sum()
    total_pos = labels.sum()

    precision_at_k = hits / k
    recall_at_k = hits / total_pos if total_pos > 0 else 0.0

    return {
        f"precision@{k}": float(precision_at_k),
        f"recall@{k}": float(recall_at_k),
    }


def format_metrics(metrics: Dict[str, float], prefix: str = "") -> str:
    """
    Convert metric dictionary into a readable string.
    """
    ordered_keys = [
        "loss",
        "auc",
        "ap",
        "f1",
        "precision",
        "recall",
        "acc",
    ]

    parts = []

    for key in ordered_keys:
        if key in metrics:
            label = key.upper() if key != "loss" else "Loss"
            parts.append(f"{label}={metrics[key]:.4f}")

    if prefix:
        return f"{prefix}: " + ", ".join(parts)

    return ", ".join(parts)