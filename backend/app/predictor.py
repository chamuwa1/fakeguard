from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ML_DIR = Path(__file__).resolve().parent.parent.parent / "ml"

sys.path.insert(0, str(ML_DIR.parent))

MODEL_VERSION = "2.0.0"
_PIPELINE = None
_EXPLAINER = None


def _train_fresh():
    logger.warning("No model artifact found. Training a fresh model...")

    from ml.data.generate_sample import generate_sample_dataset
    from ml.pipeline.clean import clean_dataframe
    from ml.models.baseline import LogisticRegressionTrainer

    df = generate_sample_dataset(n_per_class=500)
    df_clean = clean_dataframe(df, lemmatize_text=False)
    texts = df_clean["cleaned_text"].tolist()
    labels = df_clean["label"].tolist()

    trainer = LogisticRegressionTrainer()
    trainer.fit(texts, labels)
    save_path = MODELS_DIR / "logistic_regression.pkl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(str(save_path))
    logger.info("Fresh model saved → %s", save_path)
    return trainer.pipeline


def load_model():
    global _PIPELINE, _EXPLAINER

    import joblib

    candidates = [
        MODELS_DIR / "xgboost.pkl",
        MODELS_DIR / "random_forest.pkl",
        MODELS_DIR / "logistic_regression.pkl",
    ]

    for path in candidates:
        if path.exists():
            logger.info("Loading model: %s", path)
            _PIPELINE = joblib.load(path)
            break
    else:
        _PIPELINE = _train_fresh()

    try:
        from ml.explain import LIMEExplainer
        _EXPLAINER = LIMEExplainer(_PIPELINE)
        logger.info("LIME explainer ready.")
    except Exception as e:
        logger.warning("LIME explainer unavailable: %s", e)
        _EXPLAINER = None


def predict(headline: str, article_body: str) -> dict:
    logger.info("Web search fact-check for: %s", headline[:80])
    from app.web_search import search_and_verify
    web_result = search_and_verify(headline)
    logger.info(
        "Web verdict: %s (conf=%.2f) — %s",
        web_result["web_verdict"],
        web_result["web_confidence"],
        web_result["summary"][:80],
    )

    web_verdict  = web_result["web_verdict"]
    web_conf_pct = round(web_result["web_confidence"] * 100, 1)

    if web_verdict == "LIKELY_FAKE":
        prediction = "FAKE"
        confidence = web_conf_pct
        fake_pct   = web_conf_pct
        real_pct   = round(100.0 - fake_pct, 1)
        method     = f"Web search — FAKE signal ({confidence:.1f}%)"
    elif web_verdict == "LIKELY_REAL":
        prediction = "REAL"
        confidence = web_conf_pct
        real_pct   = web_conf_pct
        fake_pct   = round(100.0 - real_pct, 1)
        method     = f"Web search — REAL signal ({confidence:.1f}%)"
    else:
        prediction = "UNVERIFIED"
        confidence = 50.0
        fake_pct   = 50.0
        real_pct   = 50.0
        method     = "Web search inconclusive"

    probabilities = {"REAL": real_pct, "FAKE": fake_pct}

    top_words   = []
    expl_method = "Web Search"
    if _PIPELINE is not None:
        try:
            combined = f"{headline} {article_body}"
            from ml.pipeline.clean import clean_text
            cleaned = clean_text(combined, lemmatize_text=False)
            if _EXPLAINER is not None:
                exp         = _EXPLAINER.explain(cleaned)
                top_words   = exp.get("top_influencing_words", [])
                expl_method = exp.get("method", expl_method)
        except Exception as e:
            logger.warning("Explanation failed: %s", e)

    return {
        "prediction":            prediction,
        "confidence":            confidence,
        "probabilities":         probabilities,
        "top_influencing_words": [w.get("word", str(w)) for w in top_words],
        "explanation_detail":    top_words,
        "explanation_method":    expl_method,
        "blend_method":          method,
        "model_version":         MODEL_VERSION,
        "web_evidence": {
            "web_verdict":    web_result["web_verdict"],
            "web_confidence": web_conf_pct,
            "summary":        web_result["summary"],
            "sources":        web_result["sources"],
        },
    }


def is_model_loaded() -> bool:
    return _PIPELINE is not None


def get_version() -> str:
    return MODEL_VERSION
