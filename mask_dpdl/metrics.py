"""Dependency-free binary metrics and validation-only operating-point selection."""
from __future__ import annotations

import numpy as np


def _as_numpy(values) -> np.ndarray:
    if hasattr(values, "detach"):
        values = values.detach().float().cpu().numpy()
    return np.asarray(values, dtype=np.float64).reshape(-1)


def binary_metrics(scores, targets) -> dict:
    scores, targets = _as_numpy(scores), _as_numpy(targets).astype(np.int64)
    positives = targets == 1
    negatives = ~positives
    result = {
        "count": int(targets.size),
        "positives": int(positives.sum()),
        "negatives": int(negatives.sum()),
        "auroc": None,
        "auprc": None,
        "fpr95": None,
    }
    if not positives.any() or not negatives.any():
        return result
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_targets = targets[order]
    ranks = np.empty(targets.size, dtype=np.float64)
    start = 0
    while start < targets.size:
        end = start + 1
        while end < targets.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[start:end] = (start + end - 1) / 2.0 + 1.0
        start = end
    positive_rank_sum = ranks[sorted_targets == 1].sum()
    n_pos, n_neg = int(positives.sum()), int(negatives.sum())
    result["auroc"] = float(
        (positive_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )

    # High scores are positive. Average-precision step integration handles ties.
    descending = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[descending]
    sorted_targets = targets[descending]
    true_positives = np.cumsum(sorted_targets == 1)
    false_positives = np.cumsum(sorted_targets == 0)
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), targets.size - 1]
    true_positives, false_positives = true_positives[ends], false_positives[ends]
    recall = true_positives / n_pos
    precision = true_positives / np.maximum(true_positives + false_positives, 1)
    previous_recall = np.r_[0.0, recall[:-1]]
    result["auprc"] = float(((recall - previous_recall) * precision).sum())
    true_positive_rate = recall
    false_positive_rate = false_positives / n_neg
    eligible = np.flatnonzero(true_positive_rate >= 0.95)
    result["fpr95"] = float(false_positive_rate[eligible[0]]) if eligible.size else 1.0
    return result


def choose_unknown_threshold(scores, targets, minimum_recall: float = 0.0) -> dict:
    """Maximize validation F1; thresholds are never fitted on target OOD classes."""
    scores, targets = _as_numpy(scores), _as_numpy(targets).astype(np.int64)
    candidates = np.unique(np.r_[0.0, scores, 1.0])
    best = {"threshold": 0.5, "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for threshold in candidates:
        predicted = scores >= threshold
        tp = float((predicted & (targets == 1)).sum())
        fp = float((predicted & (targets == 0)).sum())
        fn = float((~predicted & (targets == 1)).sum())
        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        if recall >= minimum_recall and f1 > best["f1"]:
            best = {"threshold": float(threshold), "f1": f1,
                    "precision": precision, "recall": recall}
    return best


def choose_validity_threshold(scores, targets, retention: float = 0.95) -> float:
    """Keep a fixed fraction of valid defects on development folds."""
    scores, targets = _as_numpy(scores), _as_numpy(targets).astype(np.int64)
    valid_scores = scores[targets == 1]
    if not valid_scores.size:
        return 0.5
    return float(np.quantile(valid_scores, max(0.0, 1.0 - retention)))
