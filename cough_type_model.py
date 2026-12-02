"""Wet- and dry-sounding cough classification from frozen HeAR embeddings."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16000
SEGMENT_LENGTH = 2 * SAMPLE_RATE
FEATURE_SIZE = 512
MODEL_PATH = Path(__file__).resolve().parent / "models" / "cough-type.json"
HEAR_ID = "google/hear-pytorch"
HEAR_REVISION = "f791cd42437c3e268c8ac84707e3508900f65f1a"


def focus_cough(audio):
    """Choose two seconds around the strongest 32 ms frame."""
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Expected a finite mono recording.")
    if len(audio) <= SEGMENT_LENGTH:
        left = (SEGMENT_LENGTH - len(audio)) // 2
        return np.pad(audio, (left, SEGMENT_LENGTH - len(audio) - left))
    frame, hop = 512, 256
    frames = np.lib.stride_tricks.sliding_window_view(audio, frame)[::hop]
    center = int(np.argmax(np.mean(frames ** 2, axis=1))) * hop + frame // 2
    start = max(0, min(center - SEGMENT_LENGTH // 2, len(audio) - SEGMENT_LENGTH))
    return audio[start:start + SEGMENT_LENGTH]


@lru_cache(maxsize=1)
def _encoder():
    import torch
    from hear.python.data_processing.audio_utils import preprocess_audio
    from transformers import AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(
        HEAR_ID, revision=HEAR_REVISION, local_files_only=True,
    ).to(device).eval()
    return torch, device, model, preprocess_audio


def embed_segments(segments):
    torch, device, model, preprocess_audio = _encoder()
    audio = torch.as_tensor(np.stack(segments), dtype=torch.float32)
    with torch.inference_mode():
        output = model(preprocess_audio(audio).to(device), return_dict=True)
        embedding = output.pooler_output.float().cpu().numpy()
    if embedding.shape != (len(segments), FEATURE_SIZE) or not np.isfinite(embedding).all():
        raise RuntimeError("HeAR produced invalid embeddings.")
    return embedding


@lru_cache(maxsize=1)
def _type_model():
    config = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    mean, scale, weights = (np.asarray(config[key]) for key in ("mean", "scale", "weights"))
    if any(values.shape != (FEATURE_SIZE,) or not np.isfinite(values).all() for values in (mean, scale, weights)):
        raise RuntimeError("Invalid cough-type classifier weights.")
    if np.any(scale <= 0) or not np.isfinite(config["bias"]):
        raise RuntimeError("Invalid cough-type classifier normalization.")
    dry_cutoff, wet_cutoff = config["dry_cutoff"], config["wet_cutoff"]
    if not 0 <= dry_cutoff < 0.5 < wet_cutoff <= 1:
        raise RuntimeError("Invalid cough-type classifier cutoffs.")
    return mean, scale, weights, config["bias"], dry_cutoff, wet_cutoff


def classify_cough_type(audio):
    mean, scale, weights, bias, dry_cutoff, wet_cutoff = _type_model()
    embedding = embed_segments([focus_cough(audio)])[0]
    logit = float(np.dot((embedding - mean) / scale, weights) + bias)
    score = 1 / (1 + np.exp(-np.clip(logit, -80, 80)))
    if score <= dry_cutoff:
        return "dry"
    if score >= wet_cutoff:
        return "wet"
    if score < 0.45:
        return "leans_dry"
    if score > 0.55:
        return "leans_wet"
    return "unclear"
