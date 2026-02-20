# FakeGuard — Web-Search Powered Fake News Detector

A full-stack fake news detection system that uses **live web search** to fact-check news headlines in real time. Enter a headline and the system searches the web, checks credibility of sources, and returns a verdict: **REAL**, **FAKE**, or **UNVERIFIED**.

---

## ✨ Features

- 🌐 **Web-search based verdict** — powered by DuckDuckGo news index
- 🔍 **Source credibility scoring** — checks against 50+ credible outlets (Reuters, BBC, AP, NYT...)
- 🚨 **Fact-checker integration** — detects debunking from Snopes, FactCheck.org, PolitiFact
- ❓ **Honest uncertainty** — returns UNVERIFIED when there's no clear evidence either way
- 📊 **LIME explainability** — word-level influence scores shown in UI
- 🛡️ **Rate limiting + input sanitization** — production-ready security
- ⚡ **Headline-only mode** — article body is optional

---

## 🏗️ Architecture

```
React UI (Vite, port 5173)
        │
        ▼
FastAPI Backend (port 8000)
        │
        ├── Web Search (DuckDuckGo news + text)
        ├── Source Classifier (credible / fake / fact-check domains)
        ├── ML Pipeline (TF-IDF + LR/XGBoost) — for LIME explanations only
        └── Monitoring (request counters + drift detection)
```

---

## 🚀 Quick Start

### Backend

```bash
cd backend
pip install -r requirements.txt
pip install -r ../ml/requirements.txt

# Train the ML model (used for LIME explanations)
cd ..
python ml/train.py

# Copy model artifact
cp ml/artifacts/*.pkl backend/models/

# Start the API
cd backend
uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev        # → http://localhost:5173
```

---

## 📡 API Reference

### `POST /predict`

**Request**
```json
{
  "headline": "NASA discovers water on Mars",
  "article_body": ""
}
```

**Response**
```json
{
  "prediction": "REAL",
  "confidence": 63.0,
  "probabilities": { "REAL": 63.0, "FAKE": 37.0 },
  "web_evidence": {
    "web_verdict": "LIKELY_REAL",
    "web_confidence": 63.0,
    "summary": "Found 1 credible source out of 7 results.",
    "sources": [...]
  },
  "top_influencing_words": ["nasa", "water", "mars"],
  "blend_method": "Web search — REAL signal (63.0%)",
  "model_version": "2.0.0"
}
```

### `GET /health` — Liveness probe  
### `GET /metrics` — Drift snapshot + prediction counters  
### `POST /feedback` — Report incorrect predictions  

---

## 📁 Project Structure

```
fake-news-detector/
├── backend/
│   ├── app/
│   │   ├── main.py          # FastAPI app + routes
│   │   ├── schemas.py       # Pydantic request/response models
│   │   ├── predictor.py     # Web search → verdict pipeline
│   │   ├── web_search.py    # DuckDuckGo search + source scoring
│   │   ├── security.py      # Input sanitization + adversarial detection
│   │   └── monitoring.py    # Metrics & drift detection
│   ├── models/              # Saved .pkl model artifacts
│   └── requirements.txt
├── ml/
│   ├── pipeline/
│   │   ├── clean.py         # Text cleaning
│   │   ├── features.py      # TF-IDF feature engineering
│   │   └── balance.py       # Class balancing
│   ├── models/
│   │   └── baseline.py      # Logistic Regression / RF / XGBoost
│   ├── data/
│   │   └── generate_sample.py
│   ├── train.py             # Training script
│   ├── evaluate.py          # Evaluation suite
│   └── explain.py           # LIME explainer
├── frontend/                # React + Vite UI
│   └── src/
│       ├── App.jsx
│       └── components/
│           ├── Header.jsx
│           ├── InputForm.jsx
│           └── ResultCard.jsx
└── docker-compose.yml
```

---

## 🔒 Security

- Rate limiting: 100 requests/minute per IP
- Input sanitization: HTML escaping + injection detection
- Adversarial text detection: special-char ratio + repetition flood guards
- Max input: 500 chars headline, 10,000 chars body

---

## 📊 Verdict Logic

| Web Search Result | Verdict | Confidence |
|---|---|---|
| Found on credible outlets (BBC, Reuters, AP…) | **REAL** | Based on source count |
| Found on known fake/satire sites | **FAKE** | Based on hit count |
| Fact-checker explicitly debunks it | **FAKE** | Higher with stronger language |
| No credible coverage found | **UNVERIFIED** | 50% — honest uncertainty |
