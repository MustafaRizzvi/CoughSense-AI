import argparse
import json
from threading import Lock

import numpy as np


MODEL_ID = "MIT/ast-finetuned-audioset-12-12-0.447"
SAMPLE_RATE = 16_000
MIN_SECONDS = 3
MAX_SECONDS = 5
WINDOW_SECONDS = 1.5
HOP_SECONDS = 0.5
BATCH_SIZE = 2

# Starting thresholds for the acoustic prototype. Use unrounded scores.
STRONG_COUGH = 0.50
SUPPORTING_COUGH = 0.20
POSSIBLE_COUGH = 0.10
POSSIBLE_THROAT_CLEARING = 0.40
THROAT_MARGIN = 0.15
SPEECH_MARGIN = 0.10

_model_lock = Lock()
_backend = None


def _load_backend():
    global _backend
    with _model_lock:
        if _backend is None:
            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)
            if extractor.sampling_rate != SAMPLE_RATE:
                raise RuntimeError("Unexpected AST sample rate.")
            model = AutoModelForAudioClassification.from_pretrained(
                MODEL_ID, use_safetensors=True
            ).to(device).eval()
            labels = {int(index): label for index, label in model.config.id2label.items()}
            ids = {label.casefold(): index for index, label in labels.items()}
            cough_id = ids["cough"]
            throat_id = ids["throat clearing"]
            speech_ids = [
                index for index, label in labels.items()
                if "speech" in label.casefold()
                or label.casefold() in {"conversation", "narration, monologue", "whispering"}
            ]
            if not speech_ids:
                raise RuntimeError("AST speech labels are missing.")
            _backend = torch, device, extractor, model, labels, cough_id, throat_id, speech_ids
    return _backend


def window_starts(sample_count, window_seconds=WINDOW_SECONDS):
    size = round(window_seconds * SAMPLE_RATE)
    hop = round(HOP_SECONDS * SAMPLE_RATE)
    last_start = max(0, sample_count - size)
    starts = list(range(0, last_start + 1, hop))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def score_recording(audio):
    """Score a finite mono float waveform at 16 kHz, including its final samples."""
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected a finite mono waveform.")
    if not MIN_SECONDS * SAMPLE_RATE <= len(audio) <= MAX_SECONDS * SAMPLE_RATE:
        raise ValueError("AST input must be 3–5 seconds.")

    torch, device, extractor, model, labels, cough_id, throat_id, speech_ids = _load_backend()
    size = round(WINDOW_SECONDS * SAMPLE_RATE)
    bounds = [(start, start + size) for start in window_starts(len(audio))]
    bounds.append((0, len(audio)))
    scores = []
    for offset in range(0, len(bounds), BATCH_SIZE):
        batch = bounds[offset:offset + BATCH_SIZE]
        inputs = extractor(
            [audio[start:end] for start, end in batch],
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logits = model(**{key: value.to(device) for key, value in inputs.items()}).logits
            batch_scores = logits.float().sigmoid().cpu().numpy()
        if not np.isfinite(batch_scores).all():
            raise RuntimeError("AST returned invalid scores.")
        scores.extend(batch_scores)

    summaries = [
        {
            "start_s": start / SAMPLE_RATE,
            "end_s": end / SAMPLE_RATE,
            "cough": float(row[cough_id]),
            "throat_clearing": float(row[throat_id]),
            "speech": float(row[speech_ids].max()),
        }
        for (start, end), row in zip(bounds, scores, strict=True)
    ]
    windows, whole = summaries[:-1], summaries[-1]
    # Keep the earlier detector's summary keys for callers. They describe
    # the full recording, while the per-window scores drive acceptance.
    ranked = np.argsort(scores[-1])[-5:][::-1]
    return {
        "status": "analysed",
        "cough_score": whole["cough"],
        "throat_clearing_score": whole["throat_clearing"],
        "speech_score": whole["speech"],
        "top_sounds": [{"sound": labels[int(i)], "score": float(scores[-1][i])} for i in ranked],
        "windows": windows,
        "whole_recording": whole,
    }


def classify_evidence(evidence):
    windows = evidence["windows"]
    for index, row in enumerate(windows):
        cough = row["cough"]
        if (
            cough >= STRONG_COUGH
            and cough >= row["throat_clearing"] + THROAT_MARGIN
            and cough >= row["speech"] + SPEECH_MARGIN
        ):
            neighbors = windows[max(0, index - 1):index] + windows[index + 1:index + 2]
            if any(
                neighbor["cough"] >= SUPPORTING_COUGH
                and neighbor["cough"] > max(neighbor["speech"], neighbor["throat_clearing"])
                for neighbor in neighbors
            ):
                return "ACCEPTED", "Cough evidence is strong in overlapping windows."

    all_scores = [*windows, evidence["whole_recording"]]
    if any(row["throat_clearing"] >= POSSIBLE_THROAT_CLEARING for row in all_scores):
        return "UNCERTAIN", "AST could not reliably distinguish a cough from throat clearing."
    if any(row["cough"] >= POSSIBLE_COUGH for row in all_scores):
        return "UNCERTAIN", "Some cough evidence was present, but it did not meet the acceptance checks."
    return "REJECTED", "No convincing cough evidence was detected."


def detect_cough(file_path):
    """Run the detector directly for score inspection."""
    import librosa

    audio, _ = librosa.load(file_path, sr=SAMPLE_RATE, mono=True, duration=MAX_SECONDS + 1)
    if not MIN_SECONDS * SAMPLE_RATE <= len(audio) <= MAX_SECONDS * SAMPLE_RATE:
        return {"status": "rejected", "reason": "Recording must be 3–5 seconds."}
    return score_recording(audio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect raw AST scores for a WAV recording.")
    parser.add_argument("audio", nargs="?", default="sample_cough.wav")
    args = parser.parse_args()
    print(json.dumps(detect_cough(args.audio), indent=2))
