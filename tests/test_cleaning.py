"""
Unit tests for data cleaning pipeline
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import pytest
from ml.pipeline.clean import (
    remove_html,
    remove_urls,
    remove_special_chars,
    clean_text,
    clean_dataframe,
)


def test_remove_html():
    assert remove_html("<h1>Hello</h1> World") == " Hello  World"
    assert remove_html("No HTML here") == "No HTML here"


def test_remove_urls():
    text = "Visit https://fake-news.com for the truth"
    assert "http" not in remove_urls(text)
    assert "www" not in remove_urls("Check www.example.com now")


def test_remove_special_chars():
    text = "Hello!!! @#$% World??? 123"
    cleaned = remove_special_chars(text)
    assert "@" not in cleaned
    assert "$" not in cleaned


def test_clean_text_removes_html_and_urls():
    text = "<b>SHOCKING</b> truth at https://conspiracy.site"
    cleaned = clean_text(text, lemmatize_text=False)
    assert "<b>" not in cleaned
    assert "http" not in cleaned


def test_clean_text_empty():
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_clean_dataframe_deduplication():
    df = pd.DataFrame({
        "headline": ["Fake news exposed", "Fake news exposed", "Scientists find cure"],
        "body": ["The government is lying.", "The government is lying.", "New study shows results."],
        "label": [1, 1, 0],
    })
    cleaned = clean_dataframe(df, lemmatize_text=False)
    assert len(cleaned) == 2, f"Expected 2 rows after dedup, got {len(cleaned)}"


def test_clean_dataframe_columns():
    df = pd.DataFrame({
        "headline": ["Breaking: disaster strikes"],
        "body": ["Full details at http://example.com"],
        "label": [1],
    })
    cleaned = clean_dataframe(df, lemmatize_text=False)
    assert "cleaned_text" in cleaned.columns
    assert "headline" in cleaned.columns
    assert "label" in cleaned.columns


def test_no_urls_in_cleaned_df():
    df = pd.DataFrame({
        "headline": ["Check this out"],
        "body": ["Visit https://spam.com and www.fake.org for truth"],
        "label": [1],
    })
    cleaned = clean_dataframe(df, lemmatize_text=False)
    if len(cleaned) > 0:
        assert "http" not in cleaned["cleaned_text"].iloc[0]
