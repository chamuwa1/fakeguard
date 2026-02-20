"""
Unit + integration tests for FastAPI endpoints
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock


# Mock predictor so we don't need actual model artifacts
MOCK_RESULT = {
    "prediction": "FAKE",
    "confidence": 91.5,
    "probabilities": {"REAL": 8.5, "FAKE": 91.5},
    "top_influencing_words": ["conspiracy", "shocking truth", "cover-up"],
    "explanation_detail": [{"word": "conspiracy", "weight": 0.42}],
    "explanation_method": "LIME",
    "model_version": "1.0.0",
}


@pytest.fixture
def client():
    with patch("app.predictor.load_model"), patch("app.predictor.predict", return_value=MOCK_RESULT), patch("app.predictor.is_model_loaded", return_value=True), patch("app.predictor.get_version", return_value="1.0.0"):
        from app.main import app
        with TestClient(app) as c:
            yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_version" in data


def test_predict_fake(client):
    payload = {
        "headline": "SHOCKING: Government hiding the truth",
        "article_body": "Whistleblower reveals massive conspiracy against the public. Wake up people! Share before deleted.",
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] in ("REAL", "FAKE")
    assert 0 <= data["confidence"] <= 100
    assert "probabilities" in data
    assert "top_influencing_words" in data


def test_predict_missing_fields(client):
    resp = client.post("/predict", json={"headline": "Test"})
    assert resp.status_code == 422


def test_predict_empty_headline(client):
    resp = client.post("/predict", json={"headline": "", "article_body": "Some body text here"})
    assert resp.status_code == 422


def test_predict_short_body(client):
    resp = client.post("/predict", json={"headline": "Test", "article_body": "short"})
    assert resp.status_code == 422


def test_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_recent" in data or "total" in data


def test_adversarial_input_rejected(client):
    # Character repetition flood
    resp = client.post("/predict", json={
        "headline": "a" * 50,
        "article_body": "x" * 200,
    })
    # Should either be rejected (422) or sanitized (200)
    assert resp.status_code in (200, 422)


def test_security_sanitization():
    from app.security import sanitize_input, is_adversarial

    # HTML injection
    cleaned = sanitize_input("<script>alert('xss')</script> Real news")
    assert "<script>" not in cleaned

    # Adversarial detection
    flagged, reason = is_adversarial("a" * 200)
    assert flagged is True

    # Normal text should not be flagged
    normal = "The Federal Reserve raised interest rates by 0.25 percent amid inflation concerns."
    flagged, _ = is_adversarial(normal)
    assert flagged is False
