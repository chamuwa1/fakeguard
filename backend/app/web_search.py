from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

SEARCH_TIMEOUT = 20

CREDIBLE_DOMAINS = {
    "reuters.com", "apnews.com", "afp.com",
    "bbc.com", "bbc.co.uk", "npr.org", "pbs.org", "cbsnews.com",
    "nbcnews.com", "abcnews.go.com", "cnn.com", "msnbc.com",
    "foxnews.com", "sky.com", "abc.net.au", "irishtimes.com",
    "nytimes.com", "washingtonpost.com", "theguardian.com",
    "wsj.com", "usatoday.com", "politico.com", "thehill.com",
    "bloomberg.com", "ft.com", "economist.com", "time.com",
    "newsweek.com", "forbes.com", "businessinsider.com",
    "techcrunch.com", "theverge.com", "wired.com", "arstechnica.com",
    "engadget.com", "zdnet.com", "cnet.com", "pcmag.com",
    "9to5mac.com", "9to5google.com", "gsmarena.com",
    "androidauthority.com", "phonearena.com", "notebookcheck.net",
    "snopes.com", "factcheck.org", "politifact.com",
    "fullfact.org", "checkyourfact.com", "leadstories.com",
    "truthorfiction.com", "hoax-slayer.net",
    "who.int", "cdc.gov", "nih.gov", "gov.uk",
    "nature.com", "science.org", "pubmed.ncbi.nlm.nih.gov",
    "indiatoday.in", "ndtv.com", "hindustantimes.com", "thehindu.com",
    "timesofindia.com", "indianexpress.com",
    "lg.com", "samsung.com", "apple.com", "microsoft.com",
}

FAKE_NEWS_DOMAINS = {
    "beforeitsnews.com", "naturalnews.com", "worldnewsdailyreport.com",
    "theonion.com", "babylonbee.com", "newspunch.com",
    "yournewswire.com", "infowars.com", "globalresearch.ca",
    "thedailymash.co.uk", "waterfordwhispersnews.com",
    "empirenews.net", "huzlers.com", "nationalreport.net",
    "civictribune.com", "abcnews.com.co",
}

FACT_CHECK_DOMAINS = {
    "snopes.com", "factcheck.org", "politifact.com",
    "fullfact.org", "checkyourfact.com", "leadstories.com",
    "truthorfiction.com",
}

DEBUNK_KEYWORDS = [
    "false", "fake", "misleading", "debunk", "hoax",
    "fabricated", "no evidence", "wrong", "misinformation",
    "not true", "satire", "fiction",
]

NON_ENGLISH_TLDS = {
    ".fr", ".de", ".es", ".it", ".pt", ".ru", ".cn", ".jp",
    ".pl", ".nl", ".ar", ".br", ".mx", ".tr", ".ua", ".ro",
    ".cz", ".sk", ".bg", ".hu", ".gr", ".fi", ".se", ".no",
    ".kr", ".vn", ".th", ".id", ".ph", ".tw",
}


def _extract_domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return re.sub(r"^www\.", "", host)
    except Exception:
        return ""


def _is_english_domain(domain: str) -> bool:
    return not any(domain.endswith(tld) for tld in NON_ENGLISH_TLDS)


def _is_english(text: str) -> bool:
    if not text:
        return True
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return True
    return sum(1 for c in alpha if ord(c) < 128) / len(alpha) >= 0.80


def _fetch_news(query: str, max_results: int = 15) -> list[dict]:
    from duckduckgo_search import DDGS
    try:
        with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
            raw = ddgs.news(query, region="us-en", safesearch="off", max_results=max_results)
        items = [
            {"url": r.get("url", ""), "title": r.get("title", ""), "body": r.get("body", "")}
            for r in (raw or [])
        ]
        logger.info("news() returned %d results for: %.60s", len(items), query)
        return items
    except Exception as e:
        logger.warning("news() failed: %s", str(e)[:120])
        return []


def _fetch_text_html(query: str, max_results: int = 10) -> list[dict]:
    from duckduckgo_search import DDGS
    try:
        with DDGS(timeout=SEARCH_TIMEOUT) as ddgs:
            raw = ddgs.text(query, region="us-en", backend="html", max_results=max_results)
        items = [
            {"url": r.get("href", ""), "title": r.get("title", ""), "body": r.get("body", "")}
            for r in (raw or [])
        ]
        logger.info("text(html) returned %d results for: %.60s", len(items), query)
        return items
    except Exception as e:
        logger.warning("text(html) failed: %s", str(e)[:80])
        return []


def _merge_dedupe(*lists: list[dict]) -> list[dict]:
    seen, merged = set(), []
    for lst in lists:
        for r in lst:
            url = r.get("url", "")
            if url and url not in seen:
                seen.add(url)
                merged.append(r)
    return merged


def search_and_verify(headline: str) -> dict:
    query = headline.strip()
    if not query:
        return _uncertain("Empty query.")

    news_raw = _fetch_news(query)
    text_raw = _fetch_text_html(query)
    raw      = _merge_dedupe(news_raw, text_raw)

    logger.info("Merged %d results (news=%d, text=%d) for: %.60s",
                len(raw), len(news_raw), len(text_raw), query)

    if not raw:
        return _uncertain("No search results found — could not verify this claim.")

    results = []
    for r in raw:
        domain = _extract_domain(r["url"])
        if not _is_english_domain(domain):
            continue
        if not _is_english(r["title"]) and not _is_english(r["body"]):
            continue
        results.append({**r, "domain": domain})

    if not results:
        return _uncertain("No English-language results found — could not verify this claim.")

    sources         = []
    credible_hits   = 0
    fake_hits       = 0
    fact_check_hits = 0

    for r in results:
        domain        = r["domain"]
        is_credible   = domain in CREDIBLE_DOMAINS
        is_fake_site  = domain in FAKE_NEWS_DOMAINS
        is_fact_check = domain in FACT_CHECK_DOMAINS

        if is_credible:   credible_hits   += 1
        if is_fake_site:  fake_hits       += 1
        if is_fact_check: fact_check_hits += 1

        sources.append({
            "title":           r["title"][:120],
            "url":             r["url"],
            "domain":          domain,
            "snippet":         r["body"][:220] if r["body"] else "",
            "credible":        is_credible,
            "fact_check_site": is_fact_check,
            "known_fake_site": is_fake_site,
        })

    total = len(results)

    if fake_hits > 0:
        score = min(0.60 + fake_hits * 0.08, 0.92)
        return {
            "web_verdict":    "LIKELY_FAKE",
            "web_confidence": score,
            "web_fake_score": score,
            "sources":        sources,
            "summary": f"Found on {fake_hits} known misinformation/satire site(s). {credible_hits}/{total} credible sources found.",
        }

    if fact_check_hits > 0:
        debunk_signals = sum(
            1 for s in sources
            if s["fact_check_site"] and any(
                kw in (s["title"] + " " + s["snippet"]).lower()
                for kw in DEBUNK_KEYWORDS
            )
        )
        if debunk_signals > 0:
            score = min(0.72 + debunk_signals * 0.05, 0.88)
            return {
                "web_verdict":    "LIKELY_FAKE",
                "web_confidence": score,
                "web_fake_score": score,
                "sources":        sources,
                "summary": f"{fact_check_hits} fact-checking site(s) appear to debunk this claim.",
            }
        return {
            "web_verdict":    "UNCERTAIN",
            "web_confidence": 0.52,
            "web_fake_score": 0.52,
            "sources":        sources,
            "summary": f"{fact_check_hits} fact-checker(s) mention this topic — no clear debunk language detected.",
        }

    if credible_hits >= 3:
        score = min(0.55 + credible_hits * 0.07, 0.95)
        return {
            "web_verdict":    "LIKELY_REAL",
            "web_confidence": score,
            "web_fake_score": 1.0 - score,
            "sources":        sources,
            "summary": f"Corroborated by {credible_hits} credible source(s) out of {total} results.",
        }

    if credible_hits >= 1:
        score = 0.58 + credible_hits * 0.05
        return {
            "web_verdict":    "LIKELY_REAL",
            "web_confidence": score,
            "web_fake_score": 1.0 - score,
            "sources":        sources,
            "summary": f"Found {credible_hits} credible source(s) out of {total}. Moderate corroboration.",
        }

    return {
        "web_verdict":    "UNCERTAIN",
        "web_confidence": 0.50,
        "web_fake_score": 0.50,
        "sources":        sources,
        "summary": f"{total} result(s) found but none from established credible outlets — no independent verification possible.",
    }


def _uncertain(reason: str, *, fake_score: float = 0.50) -> dict:
    return {
        "web_verdict":    "UNCERTAIN",
        "web_confidence": fake_score,
        "web_fake_score": fake_score,
        "sources":        [],
        "summary":        reason,
    }
