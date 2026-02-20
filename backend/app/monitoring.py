"""
Monitoring Module
==================
- Prometheus metrics (request counter, latency histogram, error counter)
- FP/FN structured logging
- Model drift snapshot
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

FP_FN_LOG = LOG_DIR / "fp_fn_log.jsonl"

# In-memory rolling window for drift detection
_recent_predictions: deque = deque(maxlen=1000)


# ---------------------------------------------------------------------------
# Prometheus metrics (optional, graceful fallback if not installed)
# ---------------------------------------------------------------------------
try:
    from prometheus_client import Counter, Histogram, Gauge

    REQUEST_COUNTER = Counter(
        "fakenews_requests_total", "Total prediction requests", ["prediction"]
    )
    LATENCY_HISTOGRAM = Histogram(
        "fakenews_request_latency_seconds", "Request latency in seconds"
    )
    ERROR_COUNTER = Counter("fakenews_errors_total", "Total errors")
    DRIFT_GAUGE = Gauge("fakenews_fake_ratio", "Rolling ratio of FAKE predictions (last 1000)")
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logger.debug("prometheus_client not installed — metrics will be no-ops")


def record_prediction(label: str, latency_s: float):
    """Record a successful prediction."""
    _recent_predictions.append(label)

    if PROMETHEUS_AVAILABLE:
        REQUEST_COUNTER.labels(prediction=label).inc()
        LATENCY_HISTOGRAM.observe(latency_s)

        # Update drift gauge
        total = len(_recent_predictions)
        fake_count = sum(1 for p in _recent_predictions if p == "FAKE")
        DRIFT_GAUGE.set(fake_count / total if total else 0)


def record_error():
    if PROMETHEUS_AVAILABLE:
        ERROR_COUNTER.inc()


# ---------------------------------------------------------------------------
# FP / FN logging (triggered when user provides feedback)
# ---------------------------------------------------------------------------
def log_fp_fn(
    headline: str,
    article_body: str,
    predicted: str,
    actual: str,
    confidence: float,
):
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "headline": headline[:200],
        "predicted": predicted,
        "actual": actual,
        "confidence": confidence,
        "type": "FP" if predicted == "FAKE" and actual == "REAL" else "FN",
    }
    with open(FP_FN_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    logger.info("FP/FN logged: %s", entry)


# ---------------------------------------------------------------------------
# Drift detection snapshot
# ---------------------------------------------------------------------------
def get_drift_snapshot() -> dict:
    total = len(_recent_predictions)
    if total == 0:
        return {"total": 0, "fake_ratio": None, "alert": False}

    fake_count = sum(1 for p in _recent_predictions if p == "FAKE")
    fake_ratio = fake_count / total
    alert = fake_ratio > 0.8 or fake_ratio < 0.05

    return {
        "total_recent": total,
        "fake_ratio": round(fake_ratio, 4),
        "fake_count": fake_count,
        "real_count": total - fake_count,
        "alert": alert,
        "alert_message": "Drift detected: abnormal prediction distribution" if alert else "",
    }
