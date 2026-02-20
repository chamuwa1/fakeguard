"""
Explainability Module
======================
Provides SHAP, LIME, and BERT attention explanations.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SHAP Explainer (Tree models: RF, XGBoost)
# ---------------------------------------------------------------------------
class SHAPExplainer:
    """
    Uses TreeExplainer for Random Forest / XGBoost pipelines.
    Extracts top-k most influential feature names.
    """

    def __init__(self, pipeline, top_k: int = 10):
        try:
            import shap
        except ImportError:
            raise ImportError("Run: pip install shap")

        self.pipeline = pipeline
        self.top_k = top_k
        self._shap = shap

        # Extract vectorizer and classifier from sklearn Pipeline
        self.vectorizer = pipeline.named_steps.get("tfidf")
        self.clf = pipeline.named_steps.get("clf")

        if self.vectorizer is None or self.clf is None:
            raise ValueError(
                "Pipeline must have steps named 'tfidf' and 'clf'"
            )

        self.explainer = self._shap.TreeExplainer(self.clf)
        self.feature_names = self.vectorizer.get_feature_names_out()

    def explain(self, text: str) -> dict:
        """Return top influencing words for a single text."""
        X = self.vectorizer.transform([text])
        X_dense = X.toarray()

        shap_values = self.explainer.shap_values(X_dense)

        # shap_values is a list [class0, class1] for binary
        if isinstance(shap_values, list):
            # Take FAKE class (index 1)
            sv = shap_values[1][0]
        else:
            sv = shap_values[0]

        # Get top k indices by absolute magnitude
        top_idx = np.argsort(np.abs(sv))[::-1][: self.top_k]
        top_words = [
            {"word": self.feature_names[i], "shap_value": round(float(sv[i]), 4)}
            for i in top_idx
            if X_dense[0, i] > 0  # only words that appear in text
        ]

        return {
            "method": "SHAP",
            "top_influencing_words": top_words[:5],
        }


# ---------------------------------------------------------------------------
# LIME Explainer (Model-agnostic)
# ---------------------------------------------------------------------------
class LIMEExplainer:
    """
    Uses LimeTextExplainer — works with any model that exposes predict_proba.
    """

    def __init__(self, pipeline, class_names=None, top_k: int = 10):
        try:
            from lime.lime_text import LimeTextExplainer
        except ImportError:
            raise ImportError("Run: pip install lime")

        self.pipeline = pipeline
        self.top_k = top_k
        self.class_names = class_names or ["REAL", "FAKE"]
        self._LimeTextExplainer = LimeTextExplainer

        self.explainer = LimeTextExplainer(class_names=self.class_names)

    def explain(self, text: str) -> dict:
        """Explain a single prediction using LIME."""
        exp = self.explainer.explain_instance(
            text,
            self.pipeline.predict_proba,
            num_features=self.top_k,
            top_labels=2,
        )

        # Extract explanations for FAKE class (index 1)
        lime_list = exp.as_list(label=1)
        top_words = [
            {"word": word, "weight": round(float(weight), 4)}
            for word, weight in lime_list[:5]
        ]

        return {
            "method": "LIME",
            "top_influencing_words": top_words,
        }


# ---------------------------------------------------------------------------
# BERT Attention Explainer
# ---------------------------------------------------------------------------
class AttentionExplainer:
    """
    Extracts CLS attention weights from a fine-tuned BERT model.
    """

    def __init__(self, bert_classifier, top_k: int = 10):
        self.bert = bert_classifier
        self.top_k = top_k

    def explain(self, text: str) -> dict:
        result = self.bert.predict_with_attention(text)
        token_attn = result.pop("token_attention", [])

        # Filter special tokens and sort by attention weight
        filtered = [
            (tok, w)
            for tok, w in token_attn
            if tok not in {"[CLS]", "[SEP]", "[PAD]"}
            and not tok.startswith("##")
        ]
        top = sorted(filtered, key=lambda x: x[1], reverse=True)[: self.top_k]
        top_words = [
            {"word": tok, "attention_weight": round(float(w), 4)} for tok, w in top[:5]
        ]

        result["method"] = "BERT Attention"
        result["top_influencing_words"] = top_words
        return result


# ---------------------------------------------------------------------------
# Unified Explanation Formatter
# ---------------------------------------------------------------------------
LABEL_MAP = {0: "REAL", 1: "FAKE"}


def format_explanation(
    label: int,
    confidence: float,
    probabilities: dict,
    top_words: list[dict],
    method: str = "LIME",
) -> dict:
    """Return the standardized explanation dict sent by the API."""
    return {
        "prediction": LABEL_MAP.get(label, str(label)),
        "confidence": round(confidence * 100, 1),
        "probabilities": {k: round(v * 100, 1) for k, v in probabilities.items()},
        "top_influencing_words": [w.get("word", w.get("word")) for w in top_words],
        "explanation_detail": top_words,
        "method": method,
    }
