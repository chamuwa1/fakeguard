"""
Security Middleware & Utilities
================================
- Input sanitization (HTML injection, script injection)
- Adversarial/gibberish text detection
- Rate limiting configuration
"""

from __future__ import annotations

import re
import logging
import html

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sanitization
# ---------------------------------------------------------------------------
DANGEROUS_PATTERNS = [
    re.compile(r"<\s*script[^>]*>", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
    re.compile(r"on\w+\s*=", re.IGNORECASE),        # onclick=, onerror=, etc.
    re.compile(r"SELECT\s+\*|DROP\s+TABLE|INSERT\s+INTO", re.IGNORECASE),
]


def sanitize_input(text: str) -> str:
    """Remove dangerous patterns and HTML-encode the text."""
    text = html.escape(text)
    for pat in DANGEROUS_PATTERNS:
        text = pat.sub("", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Adversarial text detection
# ---------------------------------------------------------------------------
GIBBERISH_PATTERN = re.compile(r"[^a-zA-Z0-9\s.,!?'\"\-:]")


def is_adversarial(text: str, max_special_ratio: float = 0.4) -> tuple[bool, str]:
    """
    Heuristic checks for adversarial / garbage input.
    Returns (is_adversarial: bool, reason: str).
    """
    if not text or len(text.strip()) < 10:
        return True, "Text too short"

    # Excessive special chars
    special_chars = len(GIBBERISH_PATTERN.findall(text))
    ratio = special_chars / max(len(text), 1)
    if ratio > max_special_ratio:
        return True, f"High special-character ratio: {ratio:.2f}"

    # Repeated single character flooding
    if re.search(r"(.)\1{30,}", text):
        return True, "Character repetition flood detected"

    # Excessive all-caps (shouting)
    words = text.split()
    if len(words) > 5:
        caps_ratio = sum(1 for w in words if w.isupper()) / len(words)
        if caps_ratio > 0.9:
            return True, "Excessive all-caps input"

    return False, ""


# ---------------------------------------------------------------------------
# Rate Limiter setup (used in main.py)
# ---------------------------------------------------------------------------
def get_limiter():
    """Return configured slowapi Limiter."""
    from slowapi import Limiter
    from slowapi.util import get_remote_address

    return Limiter(key_func=get_remote_address, default_limits=["100/minute"])
