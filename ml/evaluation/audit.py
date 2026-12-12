"""Data-leakage and reproducibility audit tools for THE GUARD.

Only call with the held-out test partition at the planned final evaluation.
A hash match is evidence of identical stored features, not evidence of identical
original packets. Float32 conversion/provenance must be audited separately.
"""
from dataclasses import dataclass, asdict
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SplitAudit:
    rows: dict[str, int]
    unique_feature_fingerprints: dict[str, int]
    pairwise_duplicate_fingerprints: dict[str, int]
    missing_or_nonfinite: dict[str, int]
    class_counts: dict[str, dict[str, int]]
    feature_count: int
    note: str = (
        "Checks identical stored feature vectors only. Does not prove lack of "
        "capture-session leakage, original-precision collisions, or temporal dependence."
    )

    def to_dict(self):
        return asdict(self)


def audit_splits(splits: Mapping[str, pd.DataFrame], feature_names: Sequence[str],
                 target_col: str = "Label") -> SplitAudit:
    """Check exact feature schema and cross-split fingerprint intersections."""
    if len(splits) < 2 or not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("At least two partitions and unique features required")
    hashes: dict[str, set[int]] = {}
    rows: dict[str, int] = {}
    nonfinite: dict[str, int] = {}
    class_counts: dict[str, dict[str, int]] = {}
    for split_name, dataframe in splits.items():
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("All partitions must be DataFrames")
        missing = set(feature_names) - set(dataframe.columns)
        if missing or target_col not in dataframe.columns:
            raise ValueError(f"{split_name}: missing feature/label columns: {sorted(missing)}")
        X = dataframe[list(feature_names)]
        for col in feature_names:
            if not pd.api.types.is_numeric_dtype(X[col]):
                raise ValueError(f"{split_name}: nonnumeric feature {col}")
        numeric = X.to_numpy(dtype=np.float64)
        nonfinite[split_name] = int((~np.isfinite(numeric)).any(axis=1).sum())
        hashes[split_name] = set(int(i) for i in pd.util.hash_pandas_object(X, index=False).to_numpy())
        rows[split_name] = len(dataframe)
        class_counts[split_name] = {str(key): int(value) for key, value in dataframe[target_col].value_counts().items()}
    names = list(splits)
    overlaps: dict[str, int] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlaps[f"{a}__{b}"] = len(hashes[a] & hashes[b])
    return SplitAudit(rows, {n: len(hashes[n]) for n in names}, overlaps,
                      nonfinite, class_counts, len(feature_names))


def binary_detection_summary(y_true, y_pred, benign_label="BENIGN") -> dict:
    """Binary detection metrics with explicit support; never accuracy alone."""
    actual = np.asarray(y_true).astype(str)
    predicted = np.asarray(y_pred).astype(str)
    if actual.ndim != 1 or predicted.ndim != 1 or len(actual) != len(predicted):
        raise ValueError("Aligned one-dimensional labels required")
    actual_attack = actual != benign_label
    predicted_attack = predicted != benign_label
    tp = int((actual_attack & predicted_attack).sum())
    fn = int((actual_attack & ~predicted_attack).sum())
    fp = int((~actual_attack & predicted_attack).sum())
    tn = int((~actual_attack & ~predicted_attack).sum())
    return {
        "malicious_support": tp + fn,
        "benign_support": tn + fp,
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives": fp,
        "true_negatives": tn,
        "attack_recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (tn + fp) if tn + fp else None,
        "warning": "In-distribution or test performance alone is not proof of zero-day detection",
    }
