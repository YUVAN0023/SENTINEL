"""TreeSHAP contributions from XGBoost in margin/logit space.

These describe the fitted model's output, not real-world causal influence.
The booster predict API is used to avoid a separate SHAP dependency.
"""
from typing import Sequence

import numpy as np


def explain_xgboost(model, features, feature_names: Sequence[str], class_names: Sequence[str], top_k: int = 8):
    """Return top additive feature attributions for the predicted class.

    Requires aligned feature ordering and a fitted multiclass XGBClassifier.
    Each return record contains contributions in raw margin units.
    """
    import xgboost as xgb

    if not 1 <= top_k <= len(feature_names):
        raise ValueError("top_k is outside the feature count")
    if hasattr(features, "columns") and list(features.columns) != list(feature_names):
        raise ValueError("Feature order mismatch")
    X = np.asarray(features, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != len(feature_names) or not np.isfinite(X).all():
        raise ValueError("Expected 2-D finite feature matrix")
    class_names = list(class_names)
    booster = model.get_booster()
    dmatrix = xgb.DMatrix(X, feature_names=list(feature_names))
    contribution = booster.predict(dmatrix, pred_contribs=True, strict_shape=True)
    probabilities = model.predict_proba(X)
    if contribution.ndim != 3 or contribution.shape[-1] != len(feature_names) + 1:
        raise ValueError("Unexpected XGBoost attribution tensor")
    if probabilities.shape != (len(X), len(class_names)):
        raise ValueError("Class probability dimension mismatch")
    if contribution.shape[1] != len(class_names):
        raise ValueError("Attribution class count mismatch; expected multiclass booster")
    prediction_indices = np.argmax(probabilities, axis=1)
    results = []
    for row, target in enumerate(prediction_indices):
        values = contribution[row, target, :-1]
        indices = np.argsort(-np.abs(values))[:top_k]
        results.append({
            "predicted_class": str(class_names[int(target)]),
            "base_margin": float(contribution[row, target, -1]),
            "predicted_class_margin": float(contribution[row, target, :].sum()),
            "contributions": [
                {"feature": str(feature_names[int(j)]), "margin_contribution": float(values[j])}
                for j in indices
            ],
            "interpretation": "TreeSHAP contributions in model margin space; not causal claims or attack probabilities",
        })
    return results
