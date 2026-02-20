"""
Class Imbalance Handler
=======================
Provides SMOTE oversampling and class-weight utilities.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)


def compute_class_weights(labels: np.ndarray) -> dict:
    """
    Compute balanced class weights for use with sklearn / PyTorch loss.
    Returns {class_index: weight}.
    """
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    weight_dict = dict(zip(classes.tolist(), weights.tolist()))
    logger.info("Class weights: %s", weight_dict)
    return weight_dict


def apply_smote(X, y, random_state: int = 42):
    """
    Apply SMOTE to balance classes. Works on dense numpy arrays.
    Returns resampled (X_res, y_res).
    """
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        raise ImportError("Run: pip install imbalanced-learn")

    counts = {int(c): int(np.sum(y == c)) for c in np.unique(y)}
    logger.info("Class distribution before SMOTE: %s", counts)

    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X, y)

    counts_after = {int(c): int(np.sum(y_res == c)) for c in np.unique(y_res)}
    logger.info("Class distribution after SMOTE:  %s", counts_after)
    return X_res, y_res


def analyze_imbalance(labels) -> dict:
    """
    Return a dict with class counts and imbalance ratio.
    """
    series = pd.Series(labels)
    counts = series.value_counts().to_dict()
    minority = min(counts.values())
    majority = max(counts.values())
    ratio = minority / majority if majority else 0
    report = {
        "counts": {str(k): v for k, v in counts.items()},
        "imbalance_ratio": round(ratio, 4),
        "recommendation": "apply SMOTE" if ratio < 0.5 else "class weights sufficient",
    }
    logger.info("Imbalance analysis: %s", report)
    return report
