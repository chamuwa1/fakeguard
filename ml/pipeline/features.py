"""
Feature Engineering Pipeline
=============================
Implements:
  - TF-IDF vectorization (1-3 n-grams)
  - Word2Vec / GloVe embedding average pooling
  - BERT / RoBERTa tokenizer integration
"""

import logging
import numpy as np
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# TF-IDF Vectorizer
# ---------------------------------------------------------------------------
def build_tfidf_vectorizer(
    ngram_range: tuple = (1, 3),
    max_features: int = 100_000,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Create and return a configured TF-IDF vectorizer."""
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        strip_accents="unicode",
        analyzer="word",
        min_df=2,
    )


def fit_tfidf(texts, save_path: str = None) -> tuple:
    """
    Fit TF-IDF on texts.
    Returns (vectorizer, X_sparse).
    """
    vec = build_tfidf_vectorizer()
    X = vec.fit_transform(texts)
    logger.info("TF-IDF fitted: vocab size=%d, matrix=%s", len(vec.vocabulary_), X.shape)
    if save_path:
        joblib.dump(vec, save_path)
        logger.info("Saved TF-IDF vectorizer → %s", save_path)
    return vec, X


def load_tfidf(path: str) -> TfidfVectorizer:
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Word2Vec / GloVe Embeddings
# ---------------------------------------------------------------------------
class EmbeddingAverager:
    """
    Averages word embeddings for a document.
    Supports any word→vector mapping (Word2Vec / GloVe).
    """

    def __init__(self, word_vectors: dict, dim: int = 300):
        self.word_vectors = word_vectors
        self.dim = dim

    def transform(self, texts):
        result = []
        for text in texts:
            tokens = text.split()
            vecs = [
                self.word_vectors[t]
                for t in tokens
                if t in self.word_vectors
            ]
            if vecs:
                result.append(np.mean(vecs, axis=0))
            else:
                result.append(np.zeros(self.dim))
        return np.array(result)

    @classmethod
    def load_glove(cls, glove_path: str, dim: int = 300):
        """Load GloVe text file into a word→vector dict."""
        logger.info("Loading GloVe from %s …", glove_path)
        wv = {}
        with open(glove_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                word = parts[0]
                vec = np.array(parts[1:], dtype=np.float32)
                wv[word] = vec
        logger.info("Loaded %d GloVe vectors (dim=%d)", len(wv), dim)
        return cls(wv, dim)

    @classmethod
    def load_word2vec(cls, w2v_path: str):
        """Load Word2Vec binary/text via gensim."""
        try:
            from gensim.models import KeyedVectors
            wv_model = KeyedVectors.load_word2vec_format(w2v_path, binary=True)
            wv = {word: wv_model[word] for word in wv_model.key_to_index}
            dim = wv_model.vector_size
            logger.info("Loaded Word2Vec: %d vectors, dim=%d", len(wv), dim)
            return cls(wv, dim)
        except ImportError:
            raise ImportError("Run: pip install gensim")


# ---------------------------------------------------------------------------
# BERT / Transformer Tokenizer
# ---------------------------------------------------------------------------
class BERTFeatureExtractor:
    """
    Wraps HuggingFace tokenizer + model to extract CLS embeddings.
    Used for feature extraction (no fine-tuning).
    """

    def __init__(self, model_name: str = "bert-base-uncased", max_length: int = 512):
        from transformers import AutoTokenizer, AutoModel
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.max_length = max_length
        logger.info("BERT extractor ready on %s", self.device)

    @staticmethod
    def _batch(lst, size):
        for i in range(0, len(lst), size):
            yield lst[i : i + size]

    def transform(self, texts, batch_size: int = 16) -> np.ndarray:
        import torch

        all_embeddings = []
        for batch in self._batch(texts, batch_size):
            enc = self.tokenizer(
                batch,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = self.model(**enc)
            # CLS token embedding
            cls_emb = out.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_emb)
        return np.vstack(all_embeddings)


# ---------------------------------------------------------------------------
# Convenience: build sklearn Pipeline for TF-IDF + scaler
# ---------------------------------------------------------------------------
def build_tfidf_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", build_tfidf_vectorizer()),
            # TF-IDF output is already normalized but scaling helps LR
            # Note: TF-IDF → sparse; do not use StandardScaler on sparse directly
            # Models that need dense features should use with_mean=False
        ]
    )
