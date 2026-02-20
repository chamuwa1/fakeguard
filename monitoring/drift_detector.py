"""
Drift Detector
==============
Compares current model prediction distribution against a
reference baseline and raises alerts if drift is detected.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from collections import Counter
from datetime import datetime

logger = logging.getLogger(__name__)

SNAPSHOTS_DIR = Path(__file__).resolve().parent / "snapshots"
SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def save_snapshot(predictions: list[str], label: str = "baseline"):
    """Save a distribution snapshot for future comparison."""
    counts = Counter(predictions)
    total = len(predictions)
    snapshot = {
        "label": label,
        "timestamp": datetime.utcnow().isoformat(),
        "total": total,
        "distribution": {k: round(v / total, 4) for k, v in counts.items()},
    }
    path = SNAPSHOTS_DIR / f"{label}.json"
    with open(path, "w") as f:
        json.dump(snapshot, f, indent=2)
    logger.info("Snapshot saved → %s", path)
    return snapshot


def load_snapshot(label: str = "baseline") -> dict | None:
    path = SNAPSHOTS_DIR / f"{label}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def compare_distributions(current: list[str], baseline_label: str = "baseline") -> dict:
    """
    Compare current prediction distribution to saved baseline.
    Uses Population Stability Index (PSI) heuristic.
    """
    baseline = load_snapshot(baseline_label)
    if baseline is None:
        return {"status": "no_baseline", "alert": False}

    current_counts = Counter(current)
    total = len(current)
    current_dist = {k: round(v / total, 4) for k, v in current_counts.items()}

    baseline_dist = baseline.get("distribution", {})
    all_labels = set(list(current_dist) + list(baseline_dist))

    psi_total = 0.0
    for label in all_labels:
        p_curr = current_dist.get(label, 1e-4)
        p_base = baseline_dist.get(label, 1e-4)
        psi_total += (p_curr - p_base) * (p_curr / p_base) if p_base > 0 else 0

    alert = psi_total > 0.2  # PSI > 0.2 indicates significant drift

    result = {
        "status": "drift_detected" if alert else "stable",
        "psi": round(psi_total, 4),
        "alert": alert,
        "current_distribution": current_dist,
        "baseline_distribution": baseline_dist,
        "interpretation": (
            "Significant concept drift — consider retraining"
            if psi_total > 0.2
            else "Slight drift — monitor closely"
            if psi_total > 0.1
            else "Distribution stable"
        ),
    }

    if alert:
        logger.warning("DRIFT ALERT: PSI=%.4f  %s", psi_total, result["interpretation"])

    return result
