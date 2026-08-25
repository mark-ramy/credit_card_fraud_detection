"""Evaluation: classification report, PR-AUC, and decision-threshold tuning.

For a dataset with heavy class imbalance (~0.17% fraud), the classifier's
default 0.5 decision threshold is rarely the right operating point. This
module scans the precision-recall curve to select a threshold that matches a
stated objective (F1, F2, or a minimum-recall constraint) instead.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    auc,
    fbeta_score,
)


def make_classification_report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, digits=4)


def pr_auc_score(y_true, y_scores) -> float:
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    return auc(recall, precision)


def find_best_threshold(
    y_true,
    y_scores,
    optimize_for: str = "f1",
    min_recall: float = 0.80,
) -> tuple[float, dict]:
    """Scan candidate thresholds from the PR curve and pick the one that
    maximizes the chosen objective.

    optimize_for:
      - "f1": maximize F1
      - "f2": maximize F2 (weights recall higher — usually what you want for fraud,
              since missing fraud is costlier than a false alarm)
      - "precision_at_recall": maximize precision subject to recall >= min_recall
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    # precision_recall_curve returns len(thresholds) = len(precision) - 1
    precision, recall = precision[:-1], recall[:-1]

    if optimize_for == "precision_at_recall":
        mask = recall >= min_recall
        if not np.any(mask):
            best_idx = int(np.argmax(recall))  # fall back: closest achievable recall
        else:
            candidate_precisions = np.where(mask, precision, -1)
            best_idx = int(np.argmax(candidate_precisions))
    else:
        beta = 1.0 if optimize_for == "f1" else 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            beta_sq = beta ** 2
            f_scores = (1 + beta_sq) * (precision * recall) / (beta_sq * precision + recall)
        f_scores = np.nan_to_num(f_scores)
        best_idx = int(np.argmax(f_scores))

    best_threshold = float(thresholds[best_idx])
    stats = {
        "threshold": best_threshold,
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
    }
    return best_threshold, stats


def evaluate_at_threshold(y_true, y_scores, threshold: float) -> dict:
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": threshold,
        "report": make_classification_report(y_true, y_pred),
        "pr_auc": pr_auc_score(y_true, y_scores),
        "f1": fbeta_score(y_true, y_pred, beta=1.0, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2.0, zero_division=0),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
