"""A local cough-vs-other-vocal-sounds review backed by frozen HeAR embeddings."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from cough_type_model import FEATURE_SIZE, SAMPLE_RATE, embed_segments, focus_cough


MODEL_PATH = Path(__file__).resolve().parent / "models" / "cough-event-v2.json"


@lru_cache(maxsize=1)
def _load_weights():
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    mean, scale, weights = (np.asarray(model[name]) for name in ("mean", "scale", "weights"))
    if any(array.shape != (FEATURE_SIZE,) or not np.isfinite(array).all() for array in (mean, scale, weights)):
        raise RuntimeError("Invalid cough event model weights.")
    if np.any(scale <= 0) or not np.isfinite(model["bias"]) or not 0 < model["threshold"] <= 1:
        raise RuntimeError("Invalid cough event model settings.")
    return mean, scale, weights, model["bias"], model["threshold"]


def review_cough_event(audio, context):
    start = round(context["start_s"] * SAMPLE_RATE)
    end = round(context["end_s"] * SAMPLE_RATE)
    segment = focus_cough(audio[start:end])
    mean, scale, weights, bias, threshold = _load_weights()
    embedding = embed_segments([segment])[0]
    logit = float(np.dot((embedding - mean) / scale, weights) + bias)
    score = float(1 / (1 + np.exp(-np.clip(logit, -80, 80))))
    return {"score": score, "threshold": threshold, "supported": score >= threshold}
