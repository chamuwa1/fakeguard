"""
Data Cleaning Pipeline
======================
Handles: HTML stripping, URL removal, special-char normalization,
         stop-word removal, lemmatization, deduplication.
"""

import re
import hashlib
import logging
import argparse
import pandas as pd
import nltk

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Bootstrap NLP resources (run once)
# ---------------------------------------------------------------------------
def _bootstrap_nlp():
    for resource in ["stopwords", "punkt", "wordnet", "omw-1.4"]:
        nltk.download(resource, quiet=True)

_bootstrap_nlp()

try:
    from nltk.corpus import stopwords
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    STOPWORDS = set()

# NLTK lemmatizer (no external model needed)
try:
    from nltk.stem import WordNetLemmatizer
    _LEMMATIZER = WordNetLemmatizer()
except Exception:
    _LEMMATIZER = None


# ---------------------------------------------------------------------------
# Individual cleaning helpers
# ---------------------------------------------------------------------------
def remove_html(text: str) -> str:
    """Strip HTML tags from text."""
    return re.sub(r"<[^>]+>", " ", text)


def remove_urls(text: str) -> str:
    """Remove http/https URLs."""
    return re.sub(r"https?://\S+|www\.\S+", " ", text)


def remove_special_chars(text: str) -> str:
    """Keep only alphanumeric and basic punctuation."""
    text = re.sub(r"[^a-zA-Z0-9\s.,!?']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def to_lowercase(text: str) -> str:
    return text.lower()


def remove_stopwords(text: str) -> str:
    tokens = text.split()
    return " ".join(t for t in tokens if t not in STOPWORDS)


def lemmatize(text: str) -> str:
    if _LEMMATIZER is None:
        return text
    tokens = text.split()
    return " ".join(_LEMMATIZER.lemmatize(t) for t in tokens)


# ---------------------------------------------------------------------------
# Full cleaning pipeline
# ---------------------------------------------------------------------------
def clean_text(text: str, lemmatize_text: bool = True) -> str:
    """Apply full cleaning pipeline to a single text string."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = remove_html(text)
    text = remove_urls(text)
    text = remove_special_chars(text)
    text = to_lowercase(text)
    text = remove_stopwords(text)
    if lemmatize_text:
        text = lemmatize(text)
    return text.strip()


def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def clean_dataframe(
    df: pd.DataFrame,
    headline_col: str = "headline",
    body_col: str = "body",
    label_col: str = "label",
    lemmatize_text: bool = True,
) -> pd.DataFrame:
    """
    Clean a DataFrame with headline + body columns.
    Returns deduplicated DataFrame with cleaned_text column.
    """
    logger.info("Starting cleaning pipeline on %d rows", len(df))

    # Combine headline + body into a single text for modelling
    df = df.copy()
    df["combined_text"] = (
        df[headline_col].fillna("") + " " + df[body_col].fillna("")
    )

    logger.info("Cleaning combined text …")
    df["cleaned_text"] = df["combined_text"].apply(
        lambda t: clean_text(t, lemmatize_text=lemmatize_text)
    )

    # Drop empty texts
    before = len(df)
    df = df[df["cleaned_text"].str.len() > 10].copy()
    logger.info("Dropped %d empty/short texts", before - len(df))

    # Deduplication by MD5 of cleaned text
    df["_hash"] = df["cleaned_text"].apply(_md5)
    before = len(df)
    df = df.drop_duplicates(subset="_hash").drop(columns="_hash")
    logger.info("Removed %d duplicate rows", before - len(df))

    # Keep only necessary columns
    df = df[[headline_col, body_col, "cleaned_text", label_col]].reset_index(drop=True)
    logger.info("Cleaning complete. Final shape: %s", df.shape)
    return df


# ---------------------------------------------------------------------------
# Smoke test + CLI
# ---------------------------------------------------------------------------
def _smoke_test():
    sample = pd.DataFrame(
        {
            "headline": [
                "SHOCKING TRUTH: Government cover-up revealed!",
                "Scientists discover new species in Amazon",
                "SHOCKING TRUTH: Government cover-up revealed!",  # duplicate
                "<h1>Click here</h1> to see the truth at https://spam.com",
            ],
            "body": [
                "Conspiracy theories abound about the <b>deep state</b>.",
                "A team of biologists found a new frog species.",
                "Conspiracy theories abound about the <b>deep state</b>.",
                "Visit https://example.com for more info!!!  @#$%",
            ],
            "label": [1, 0, 1, 1],
        }
    )
    cleaned = clean_dataframe(sample)
    print("\n=== Smoke Test Output ===")
    print(cleaned.to_string(index=False))
    print(f"\nRows before: 4  |  After dedup & clean: {len(cleaned)}")
    assert len(cleaned) == 3, "Deduplication failed"
    assert cleaned["cleaned_text"].str.contains("http").sum() == 0, "URL not removed"
    print("✅ All smoke tests passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data cleaning pipeline")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test")
    parser.add_argument("--input", type=str, help="Input CSV file")
    parser.add_argument("--output", type=str, help="Output CSV file")
    args = parser.parse_args()

    if args.smoke:
        _smoke_test()
    elif args.input and args.output:
        df = pd.read_csv(args.input)
        cleaned = clean_dataframe(df)
        cleaned.to_csv(args.output, index=False)
        logger.info("Saved cleaned data → %s", args.output)
    else:
        parser.print_help()
