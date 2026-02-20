from pydantic import BaseModel, Field, validator
from typing import List, Dict, Optional


class PredictRequest(BaseModel):
    headline: str = Field(..., min_length=3, max_length=500)
    article_body: Optional[str] = Field(default="", max_length=10_000)

    @validator("headline")
    def strip_headline(cls, v):
        return v.strip()

    @validator("article_body", pre=True, always=True)
    def strip_body(cls, v):
        return "" if v is None else v.strip()


class WordInfluence(BaseModel):
    word: str
    weight: Optional[float] = None
    shap_value: Optional[float] = None
    attention_weight: Optional[float] = None


class WebSource(BaseModel):
    title: str
    url: str
    domain: str
    snippet: Optional[str] = ""
    credible: bool
    fact_check_site: bool
    known_fake_site: bool


class WebEvidence(BaseModel):
    web_verdict: str
    web_confidence: float
    summary: str
    sources: List[WebSource]


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: Dict[str, float]
    top_influencing_words: List[str]
    explanation_detail: List[Dict]
    explanation_method: str
    blend_method: Optional[str] = None
    model_version: str
    web_evidence: Optional[WebEvidence] = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
