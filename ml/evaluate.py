"""
Model Evaluation Suite
======================
Generates full evaluation report: ROC curve, confusion matrix,
classification report, feature importance for tree models.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
)

logger = logging.getLogger(__name__)

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

LABEL_NAMES = ["REAL", "FAKE"]


def plot_confusion_matrix(y_true, y_pred, model_name: str, save: bool = True):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    if save:
        path = REPORTS_DIR / f"{model_name}_confusion_matrix.png"
        fig.savefig(path, dpi=150)
        logger.info("CM saved → %s", path)
    plt.close(fig)
    return cm.tolist()


def plot_roc_curve(y_true, y_proba_pos, model_name: str, save: bool = True) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_proba_pos)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#6C63FF", lw=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    if save:
        path = REPORTS_DIR / f"{model_name}_roc.png"
        fig.savefig(path, dpi=150)
        logger.info("ROC curve saved → %s", path)
    plt.close(fig)
    return roc_auc


def full_evaluation_report(
    model_name: str,
    y_true,
    y_pred,
    y_proba=None,
) -> dict:
    """Generate, log, and save full evaluation report."""
    report = classification_report(y_true, y_pred, target_names=LABEL_NAMES, output_dict=True)
    cm = plot_confusion_matrix(y_true, y_pred, model_name)

    result = {
        "model": model_name,
        "classification_report": report,
        "confusion_matrix": cm,
    }

    if y_proba is not None:
        roc_auc = plot_roc_curve(y_true, y_proba[:, 1], model_name)
        result["roc_auc"] = round(roc_auc, 4)

    # Save report
    path = REPORTS_DIR / f"{model_name}_report.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Full evaluation report saved → %s", path)

    return result
