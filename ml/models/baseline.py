"""
Baseline ML Models
==================
Logistic Regression, Random Forest, XGBoost
Each trainer follows a common interface:
  .fit(X_train, y_train) → trained model
  .evaluate(X_test, y_test) → metrics dict
  .save(path) / .load(path)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from ml.pipeline.features import build_tfidf_vectorizer

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Shared metrics helper
# ---------------------------------------------------------------------------
def _compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    report = classification_report(y_true, y_pred, output_dict=True)
    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted"), 4),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = round(roc_auc_score(y_true, y_proba[:, 1]), 4)
        except Exception:
            pass
    return metrics


# ---------------------------------------------------------------------------
# Base Trainer
# ---------------------------------------------------------------------------
class BaseTrainer:
    name: str = "base"
    pipeline: Pipeline = None

    def fit(self, X_train, y_train):
        logger.info("[%s] Training …", self.name)
        self.pipeline.fit(X_train, y_train)
        logger.info("[%s] Training complete.", self.name)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def evaluate(self, X_test, y_test) -> dict:
        y_pred = self.predict(X_test)
        y_proba = None
        if hasattr(self.pipeline, "predict_proba"):
            y_proba = self.predict_proba(X_test)
        metrics = _compute_metrics(y_test, y_pred, y_proba)
        logger.info("[%s] Accuracy=%.4f  F1-macro=%.4f  ROC-AUC=%s",
                    self.name, metrics["accuracy"], metrics["f1_macro"],
                    metrics.get("roc_auc", "n/a"))
        return metrics

    def save(self, path: str = None):
        path = path or str(ARTIFACTS_DIR / f"{self.name}.pkl")
        joblib.dump(self.pipeline, path)
        logger.info("[%s] Model saved → %s", self.name, path)
        return path

    @classmethod
    def load(cls, path: str):
        inst = cls.__new__(cls)
        inst.pipeline = joblib.load(path)
        return inst


# ---------------------------------------------------------------------------
# Logistic Regression Trainer
# ---------------------------------------------------------------------------
class LogisticRegressionTrainer(BaseTrainer):
    name = "logistic_regression"

    def __init__(self, C: float = 1.0, max_iter: int = 1000, class_weight="balanced"):
        self.pipeline = Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        C=C,
                        max_iter=max_iter,
                        class_weight=class_weight,
                        solver="saga",
                        n_jobs=-1,
                    ),
                ),
            ]
        )


# ---------------------------------------------------------------------------
# Random Forest Trainer
# ---------------------------------------------------------------------------
class RandomForestTrainer(BaseTrainer):
    name = "random_forest"

    def __init__(self, n_estimators: int = 200, class_weight="balanced", n_jobs: int = -1):
        self.pipeline = Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        class_weight=class_weight,
                        n_jobs=n_jobs,
                        random_state=42,
                    ),
                ),
            ]
        )


# ---------------------------------------------------------------------------
# XGBoost Trainer
# ---------------------------------------------------------------------------
class XGBoostTrainer(BaseTrainer):
    name = "xgboost"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        use_label_encoder: bool = False,
    ):
        self.pipeline = Pipeline(
            [
                ("tfidf", build_tfidf_vectorizer()),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        learning_rate=learning_rate,
                        use_label_encoder=use_label_encoder,
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=42,
                        tree_method="hist",
                    ),
                ),
            ]
        )


# ---------------------------------------------------------------------------
# Registry helper
# ---------------------------------------------------------------------------
TRAINER_REGISTRY: dict[str, type[BaseTrainer]] = {
    "logistic_regression": LogisticRegressionTrainer,
    "random_forest": RandomForestTrainer,
    "xgboost": XGBoostTrainer,
}


def get_trainer(name: str) -> BaseTrainer:
    if name not in TRAINER_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Choose from {list(TRAINER_REGISTRY)}")
    return TRAINER_REGISTRY[name]()


def save_metrics(metrics: dict, model_name: str):
    out_path = ARTIFACTS_DIR / f"{model_name}_metrics.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved → %s", out_path)
