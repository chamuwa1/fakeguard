"""
Training Pipeline Orchestrator
================================
Runs the full ML training pipeline:
  1. Load/generate dataset
  2. Clean text
  3. Analyze class balance
  4. Train all baseline models
  5. Evaluate and compare
  6. Save best model artifact
  7. (Optional) Fine-tune BERT
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.pipeline.clean import clean_dataframe
from ml.pipeline.balance import analyze_imbalance, compute_class_weights
from ml.models.baseline import (
    LogisticRegressionTrainer,
    RandomForestTrainer,
    XGBoostTrainer,
    save_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------
def load_dataset(data_path: str | None, smoke: bool = False) -> pd.DataFrame:
    if data_path and Path(data_path).exists():
        logger.info("Loading dataset from %s", data_path)
        df = pd.read_csv(data_path)
    else:
        logger.info("No dataset path given. Generating synthetic sample dataset …")
        from ml.data.generate_sample import generate_sample_dataset
        n = 50 if smoke else 500
        df = generate_sample_dataset(n_per_class=n)

    logger.info("Dataset shape: %s", df.shape)
    return df


# ---------------------------------------------------------------------------
# Stratified K-Fold Evaluation
# ---------------------------------------------------------------------------
def cross_validate(trainer_cls, texts, labels, k: int = 5) -> dict:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    fold_metrics = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        X_tr = [texts[i] for i in train_idx]
        y_tr = [labels[i] for i in train_idx]
        X_val = [texts[i] for i in val_idx]
        y_val = [labels[i] for i in val_idx]

        trainer = trainer_cls()
        trainer.fit(X_tr, y_tr)
        m = trainer.evaluate(X_val, y_val)
        fold_metrics.append(m)
        logger.info(
            "  Fold %d — acc=%.4f  f1=%.4f",
            fold_idx + 1,
            m["accuracy"],
            m["f1_macro"],
        )

    avg_acc = np.mean([m["accuracy"] for m in fold_metrics])
    avg_f1 = np.mean([m["f1_macro"] for m in fold_metrics])
    return {"avg_accuracy": round(float(avg_acc), 4), "avg_f1_macro": round(float(avg_f1), 4)}


# ---------------------------------------------------------------------------
# Full training pipeline
# ---------------------------------------------------------------------------
def run(data_path: str = None, smoke: bool = False, train_bert: bool = False):
    logger.info("=" * 60)
    logger.info("FAKE NEWS DETECTION — TRAINING PIPELINE")
    logger.info("=" * 60)

    # 1. Load
    df = load_dataset(data_path, smoke=smoke)

    # 2. Validate columns
    needed = {"headline", "body", "label"}
    missing = needed - set(df.columns)
    if missing:
        # Try to adapt common column names
        col_map = {}
        for col in df.columns:
            if col.lower() in {"text", "content", "article", "news"}:
                col_map[col] = "body"
            if col.lower() in {"title", "head", "headline"}:
                col_map[col] = "headline"
            if col.lower() in {"label", "fake", "class", "target"}:
                col_map[col] = "label"
        df = df.rename(columns=col_map)
        if "body" not in df.columns:
            df["body"] = ""
        if "headline" not in df.columns:
            df["headline"] = ""

    # 3. Clean
    logger.info("Step 1/5 — Cleaning text …")
    df_clean = clean_dataframe(df, lemmatize_text=not smoke)

    texts = df_clean["cleaned_text"].tolist()
    labels = df_clean["label"].tolist()

    # 4. Balance analysis
    logger.info("Step 2/5 — Analyzing class balance …")
    balance_report = analyze_imbalance(labels)
    logger.info("Balance report: %s", balance_report)

    # 5. Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )
    logger.info(
        "Split — train=%d  test=%d", len(X_train), len(X_test)
    )

    # 6. Train baseline models
    logger.info("Step 3/5 — Training baseline models …")
    comparison = {}
    trainers_cfg = [
        ("Logistic Regression", LogisticRegressionTrainer),
        ("Random Forest", RandomForestTrainer),
        ("XGBoost", XGBoostTrainer),
    ]

    for name, cls in trainers_cfg:
        logger.info("\n--- %s ---", name)
        trainer = cls()
        trainer.fit(X_train, y_train)
        metrics = trainer.evaluate(X_test, y_test)
        save_metrics(metrics, trainer.name)
        trainer.save()
        comparison[name] = {
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "roc_auc": metrics.get("roc_auc", "n/a"),
        }

    # 7. K-Fold on best baseline (LR, fast & reliable)
    if not smoke:
        logger.info("\nStep 4/5 — Stratified K-Fold (Logistic Regression) …")
        kfold_result = cross_validate(LogisticRegressionTrainer, texts, labels, k=5)
        comparison["LR_kfold"] = kfold_result

    # 8. BERT (optional)
    if train_bert:
        logger.info("\nStep 5/5 — Fine-tuning BERT …")
        from ml.models.bert_model import BERTClassifier
        epochs = 1 if smoke else 3
        bert = BERTClassifier(epochs=epochs, batch_size=8)
        bert.fit(X_train, y_train, X_test, y_test)
        bert_metrics = bert.evaluate(X_test, y_test)
        comparison["BERT"] = bert_metrics
        save_metrics(bert_metrics, "bert")
    else:
        logger.info("Step 5/5 — Skipping BERT (use --bert flag to enable)")

    # 9. Summary
    logger.info("\n" + "=" * 60)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("=" * 60)
    for model, m in comparison.items():
        logger.info(
            "%-25s  acc=%-8s  f1=%-8s  auc=%s",
            model,
            m.get("accuracy", m.get("avg_accuracy", "n/a")),
            m.get("f1_macro", m.get("avg_f1_macro", "n/a")),
            m.get("roc_auc", "n/a"),
        )

    summary_path = ARTIFACTS_DIR / "comparison_report.json"
    with open(summary_path, "w") as f:
        json.dump(comparison, f, indent=2)
    logger.info("\nComparison report saved → %s", summary_path)

    return comparison


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fake News Detection — Training")
    parser.add_argument("--data", type=str, help="Path to CSV dataset (headline, body, label)")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test with tiny data")
    parser.add_argument("--bert", action="store_true", help="Also fine-tune BERT model")
    args = parser.parse_args()

    results = run(data_path=args.data, smoke=args.smoke, train_bert=args.bert)
