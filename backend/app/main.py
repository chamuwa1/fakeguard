from __future__ import annotations

import logging
import time

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.schemas import PredictRequest, PredictResponse, HealthResponse
from app.security import sanitize_input, is_adversarial
from app.monitoring import record_prediction, record_error, get_drift_snapshot, log_fp_fn
import app.predictor as predictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("fakenews.api")

limiter = Limiter(key_func=get_remote_address, default_limits=["100/minute"])

app = FastAPI(
    title="FakeGuard API",
    description="Web-search-powered fake news detection API.",
    version="2.0.0",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    log.info("Loading model...")
    predictor.load_model()
    log.info("Model ready. Version: %s", predictor.get_version())


@app.on_event("shutdown")
async def shutdown_event():
    log.info("Shutting down")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=predictor.is_model_loaded(),
        model_version=predictor.get_version(),
    )


@app.get("/metrics", tags=["System"])
async def metrics():
    return get_drift_snapshot()


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
@limiter.limit("100/minute")
async def predict(request: Request, body: PredictRequest):
    t0 = time.time()

    headline     = sanitize_input(body.headline)
    article_body = sanitize_input(body.article_body)

    combined = f"{headline} {article_body}"
    flagged, reason = is_adversarial(combined)
    if flagged:
        log.warning("Adversarial input rejected: %s", reason)
        raise HTTPException(status_code=422, detail=f"Input rejected: {reason}")

    try:
        result = predictor.predict(headline, article_body)
    except Exception as e:
        record_error()
        log.error("Prediction error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction failed. Please try again.")

    latency = time.time() - t0
    record_prediction(result["prediction"], latency)
    log.info("Prediction: %s  confidence=%.1f%%  latency=%.1fms",
             result["prediction"], result["confidence"], latency * 1000)

    return PredictResponse(**result)


@app.post("/feedback", tags=["Monitoring"])
async def feedback(
    headline: str,
    article_body: str,
    predicted: str,
    actual: str,
    confidence: float,
):
    if predicted not in {"REAL", "FAKE"} or actual not in {"REAL", "FAKE"}:
        raise HTTPException(status_code=422, detail="Labels must be REAL or FAKE")
    log_fp_fn(headline, article_body, predicted, actual, confidence)
    return {
        "status": "feedback recorded",
        "type": "FP" if predicted == "FAKE" and actual == "REAL" else "FN",
    }
