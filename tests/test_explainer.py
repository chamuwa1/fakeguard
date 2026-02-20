"""
Explainability unit tests
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import numpy as np
from unittest.mock import MagicMock, patch


def test_format_explanation():
    from ml.explain import format_explanation

    result = format_explanation(
        label=1,
        confidence=0.92,
        probabilities={"REAL": 0.08, "FAKE": 0.92},
        top_words=[{"word": "conspiracy", "weight": 0.45}],
        method="LIME",
    )
    assert result["prediction"] == "FAKE"
    assert result["confidence"] == 92.0
    assert "conspiracy" in result["top_influencing_words"]
    assert result["method"] == "LIME"


def test_format_explanation_real():
    from ml.explain import format_explanation

    result = format_explanation(
        label=0,
        confidence=0.87,
        probabilities={"REAL": 0.87, "FAKE": 0.13},
        top_words=[{"word": "study", "weight": 0.3}],
        method="SHAP",
    )
    assert result["prediction"] == "REAL"
    assert result["probabilities"]["REAL"] == 87.0


def test_lime_explainer_structure():
    """Test that LIMEExplainer returns correct structure (mocked pipeline)."""
    from ml.explain import LIMEExplainer

    # Mock pipeline
    mock_pipeline = MagicMock()
    mock_pipeline.predict_proba.return_value = np.array([[0.2, 0.8]])

    # Mock lime
    mock_exp = MagicMock()
    mock_exp.as_list.return_value = [("conspiracy", 0.45), ("shocking", 0.32)]

    with patch("lime.lime_text.LimeTextExplainer") as mock_lime_cls:
        mock_lime_inst = MagicMock()
        mock_lime_inst.explain_instance.return_value = mock_exp
        mock_lime_cls.return_value = mock_lime_inst

        explainer = LIMEExplainer(mock_pipeline)
        result = explainer.explain("This is a conspiracy theory article")

    assert result["method"] == "LIME"
    assert isinstance(result["top_influencing_words"], list)
    assert len(result["top_influencing_words"]) > 0
    assert "word" in result["top_influencing_words"][0]
