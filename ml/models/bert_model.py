"""
BERT Fine-tuning for Fake News Classification
==============================================
Fine-tunes bert-base-uncased (or any HF model) as a binary classifier.
Supports saving/loading for inference via the backend.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class NewsDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 256):
        self.encodings = tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


# ---------------------------------------------------------------------------
# BERT Classifier Trainer
# ---------------------------------------------------------------------------
class BERTClassifier:
    """
    Fine-tunes a HuggingFace sequence classification model.
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        num_labels: int = 2,
        max_length: int = 256,
        learning_rate: float = 2e-5,
        epochs: int = 3,
        batch_size: int = 16,
        warmup_ratio: float = 0.1,
        class_weights: Optional[list] = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.warmup_ratio = warmup_ratio
        self.class_weights = class_weights
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Initializing BERT model '%s' on device '%s'", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels
        ).to(self.device)

    # ------------------------------------------------------------------
    def _make_loader(self, texts, labels, shuffle: bool = True) -> DataLoader:
        dataset = NewsDataset(texts, labels, self.tokenizer, self.max_length)
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=0)

    # ------------------------------------------------------------------
    def fit(self, texts_train: list[str], labels_train: list[int],
            texts_val: Optional[list[str]] = None, labels_val: Optional[list[int]] = None):

        train_loader = self._make_loader(texts_train, labels_train, shuffle=True)
        total_steps = len(train_loader) * self.epochs
        warmup_steps = int(total_steps * self.warmup_ratio)

        optimizer = AdamW(self.model.parameters(), lr=self.lr, correct_bias=False)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        if self.class_weights:
            weights = torch.tensor(self.class_weights, dtype=torch.float).to(self.device)
            loss_fn = nn.CrossEntropyLoss(weight=weights)
        else:
            loss_fn = nn.CrossEntropyLoss()

        best_f1 = 0.0
        for epoch in range(self.epochs):
            self.model.train()
            total_loss = 0.0
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            logger.info("Epoch %d/%d — loss=%.4f", epoch + 1, self.epochs, avg_loss)

            if texts_val is not None:
                metrics = self.evaluate(texts_val, labels_val)
                logger.info("  Val → acc=%.4f  f1=%.4f  roc_auc=%.4f",
                            metrics["accuracy"], metrics["f1_macro"], metrics.get("roc_auc", 0))
                if metrics["f1_macro"] > best_f1:
                    best_f1 = metrics["f1_macro"]
                    self.save(str(ARTIFACTS_DIR / "bert_best"))
                    logger.info("  ✅ New best model saved (f1=%.4f)", best_f1)

        return self

    # ------------------------------------------------------------------
    def predict(self, texts: list[str]) -> np.ndarray:
        proba = self.predict_proba(texts)
        return np.argmax(proba, axis=1)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        self.model.eval()
        loader = self._make_loader(texts, [0] * len(texts), shuffle=False)
        all_probs = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                all_probs.append(probs)
        return np.vstack(all_probs)

    def predict_with_attention(self, text: str) -> dict:
        """Return prediction + attention weights for explainability."""
        self.model.eval()
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            out = self.model(**enc, output_attentions=True)
        probs = torch.softmax(out.logits, dim=-1).cpu().numpy()[0]
        # Average over last layer, all heads
        attn = out.attentions[-1].mean(dim=1)[0].cpu().numpy()  # (seq, seq)
        cls_attn = attn[0]  # attention from CLS to all tokens

        tokens = self.tokenizer.convert_ids_to_tokens(enc["input_ids"][0].cpu())
        token_attn = list(zip(tokens, cls_attn.tolist()))

        return {
            "label": int(np.argmax(probs)),
            "confidence": float(np.max(probs)),
            "probabilities": {"REAL": float(probs[0]), "FAKE": float(probs[1])},
            "token_attention": token_attn,
        }

    # ------------------------------------------------------------------
    def evaluate(self, texts: list[str], labels: list[int]) -> dict:
        proba = self.predict_proba(texts)
        y_pred = np.argmax(proba, axis=1)
        metrics = {
            "accuracy": round(accuracy_score(labels, y_pred), 4),
            "f1_macro": round(f1_score(labels, y_pred, average="macro"), 4),
            "f1_weighted": round(f1_score(labels, y_pred, average="weighted"), 4),
        }
        try:
            metrics["roc_auc"] = round(roc_auc_score(labels, proba[:, 1]), 4)
        except Exception:
            pass
        return metrics

    # ------------------------------------------------------------------
    def save(self, path: str):
        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(save_dir))
        self.tokenizer.save_pretrained(str(save_dir))
        logger.info("BERT model saved → %s", save_dir)

    @classmethod
    def load(cls, path: str) -> BERTClassifier:
        instance = cls.__new__(cls)
        instance.device = "cuda" if torch.cuda.is_available() else "cpu"
        instance.max_length = 256
        instance.batch_size = 16
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        instance.tokenizer = AutoTokenizer.from_pretrained(path)
        instance.model = AutoModelForSequenceClassification.from_pretrained(path).to(
            instance.device
        )
        instance.model.eval()
        logger.info("BERT model loaded from %s on %s", path, instance.device)
        return instance
