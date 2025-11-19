
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Dict, Any

from ibm_watson import NaturalLanguageUnderstandingV1
from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
from ibm_watson.natural_language_understanding_v1 import (
    Features,
    EmotionOptions,
)

@dataclass
class EmptyTextError(ValueError):
    """Raised when text is empty."""


def build_nlu_client():
    apikey = os.getenv("NLU_APIKEY")
    url = os.getenv("NLU_URL")
    if not apikey or not url:
        raise RuntimeError("NLU_APIKEY and NLU_URL must be set.")
    authenticator = IAMAuthenticator(apikey)
    client = NaturalLanguageUnderstandingV1(
        version="2023-10-01",
        authenticator=authenticator,
    )
    client.set_service_url(url)
    return client


def _normalize_scores(raw_scores: Dict[str, float]) -> Dict[str, float]:
    keys = ["anger", "disgust", "fear", "joy", "sadness"]
    return {k: float(raw_scores.get(k, 0.0)) for k in keys}


def emotion_predictor(text: str) -> Dict[str, Any]:
    if text is None or text.strip() == "":
        raise EmptyTextError("Input text cannot be empty.")
    client = build_nlu_client()
    response = client.analyze(
        text=text,
        features=Features(emotion=EmotionOptions(document=True)),
    ).get_result()

    raw_scores = response.get("emotion", {}).get("document", {}).get("emotion", {})
    scores = _normalize_scores(raw_scores)
    top = max(scores, key=scores.get) if scores else None
    return {"emotion": top, "scores": scores}
