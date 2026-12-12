"""Reproducible hybrid-score utilities with no test-set dependency.

All score inputs must correspond to exactly the same ordered observations.
Scores from anomaly detectors are NOT attack probabilities.
"""
from dataclasses import dataclass
from math import floor

import numpy as np


@dataclass(frozen=True)
class BinaryMetrics:
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int
    recall: float
    precision: float
    false_positive_rate: float
    f1: float


def _finite_1d(values, name: str) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return values


def benign_reference_percentile(scores, benign_reference) -> np.ndarray:
    """Empirical benign CDF; caller must fit reference on development benign only."""
    scores = _finite_1d(scores, "scores")
    reference = _finite_1d(benign_reference, "benign_reference")
    if reference.size == 0:
        raise ValueError("benign_reference must be nonempty")
    return np.searchsorted(np.sort(reference), scores, side="right") / reference.size


def tail_evidence(percentiles, start: float = 0.95) -> np.ndarray:
    percentiles = _finite_1d(percentiles, "percentiles")
    if not 0 <= start < 1 or np.any((percentiles < 0) | (percentiles > 1)):
        raise ValueError("invalid percentile or start")
    return np.clip((percentiles - start) / (1 - start), 0, 1)


def fusion_score(xgb_attack_score, isolation_evidence, autoencoder_evidence,
                 weights=(0.90, 0.05, 0.05)) -> np.ndarray:
    arrays = [_finite_1d(a, n) for a, n in zip(
        (xgb_attack_score, isolation_evidence, autoencoder_evidence),
        ("xgb", "isolation", "autoencoder"))]
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("score array lengths disagree; verify row alignment")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (3,) or not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError("weights must be three nonnegative values summing to 1")
    if any(np.any((a < 0) | (a > 1)) for a in arrays):
        raise ValueError("fusion inputs must be in [0, 1]")
    return np.clip(sum(weight * arr for weight, arr in zip(w, arrays)), 0, 1)


def threshold_for_fpr(benign_scores, target_fpr: float) -> float:
    """Conservative > threshold guarantees <= floor(n*target_fpr) FPs.

    For zero permitted FPs, a threshold at the maximum value accepts none.
    Ties can cause strictly fewer FPs than the allocated budget.
    """
    benign = np.sort(_finite_1d(benign_scores, "benign_scores"))
    if benign.size == 0 or not 0 <= target_fpr < 1:
        raise ValueError("nonempty benign sample and FPR in [0, 1) required")
    allowed = floor(benign.size * target_fpr)
    return float(benign[benign.size - allowed - 1])


def binary_metrics(labels, predictions) -> BinaryMetrics:
    actual = np.asarray(labels)
    predicted = np.asarray(predictions)
    if actual.ndim != 1 or predicted.ndim != 1 or len(actual) != len(predicted):
        raise ValueError("aligned one-dimensional labels and predictions required")
    if not np.isin(actual, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("binary labels must contain only 0 and 1")
    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return BinaryMetrics(tp, tn, fp, fn, recall, precision, fpr, f1)


def risk_index(scores, review_threshold: float, alert_threshold: float) -> np.ndarray:
    """Operational index only, not a calibrated probability of fraud/attack."""
    scores = _finite_1d(scores, "scores")
    if not 0 < review_threshold < alert_threshold < 1:
        raise ValueError("expected 0 < review_threshold < alert_threshold < 1")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must be in [0,1]")
    result = np.empty_like(scores)
    low = scores <= review_threshold
    medium = (scores > review_threshold) & (scores <= alert_threshold)
    high = scores > alert_threshold
    result[low] = 24 * scores[low] / review_threshold
    result[medium] = 25 + 49 * (scores[medium] - review_threshold) / (alert_threshold - review_threshold)
    result[high] = 75 + 25 * (scores[high] - alert_threshold) / (1 - alert_threshold)
    return np.clip(result, 0, 100)
