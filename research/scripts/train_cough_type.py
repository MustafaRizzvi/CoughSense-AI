"""Train the lightweight CoughSense classifier using a WAV/label manifest."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cough_type_model import SAMPLE_RATE, embed_segments, focus_cough


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON rows with file and label (wet or dry).")
    parser.add_argument("--model-output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))
    segments, labels = [], []
    for row in rows:
        audio, rate = sf.read(args.manifest.parent / row["file"], dtype="float32")
        if rate != SAMPLE_RATE or audio.ndim != 1:
            raise ValueError("Training files must be mono WAV at 16 kHz.")
        if len(audio) >= SAMPLE_RATE // 4 and np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.005:
            segments.append(focus_cough(audio))
            labels.append({"dry": 0, "wet": 1}[row["label"]])

    embeddings = []
    for first in range(0, len(segments), 8):
        embeddings.append(embed_segments(segments[first:first + 8]))
        if (first // 8) % 5 == 0:
            print(f"Embedded {min(first + 8, len(segments))}/{len(segments)}", flush=True)
    inputs = np.vstack(embeddings)
    labels = np.asarray(labels)

    train_val, test = train_test_split(
        np.arange(len(labels)), test_size=0.2, stratify=labels, random_state=42,
    )
    train, validation = train_test_split(
        train_val, test_size=0.25, stratify=labels[train_val], random_state=42,
    )
    fits = []
    for strength in (0.0001, 0.001, 0.01, 0.1):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=2000))
        model.fit(inputs[train], labels[train])
        accuracy = balanced_accuracy_score(labels[validation], model.predict(inputs[validation]))
        fits.append((accuracy, model, strength))
    validation_accuracy, model, strength = max(fits, key=lambda entry: entry[0])

    validation_scores = model.predict_proba(inputs[validation])[:, 1]
    cutoffs = (0.35, 0.65)
    for margin in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        dry = validation_scores <= 0.5 - margin
        wet = validation_scores >= 0.5 + margin
        if dry.sum() >= 5 and wet.sum() >= 5:
            if np.mean(labels[validation][dry] == 0) >= 0.65 and np.mean(labels[validation][wet] == 1) >= 0.65:
                cutoffs = (0.5 - margin, 0.5 + margin)
                break

    test_scores = model.predict_proba(inputs[test])[:, 1]
    answered = (test_scores <= cutoffs[0]) | (test_scores >= cutoffs[1])
    predictions = model.predict(inputs[test])
    scaler, classifier = model.steps[0][1], model.steps[1][1]
    config = {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": classifier.coef_[0].tolist(),
        "bias": float(classifier.intercept_[0]),
        "dry_cutoff": cutoffs[0],
        "wet_cutoff": cutoffs[1],
        "evaluation": {
            "model_C": strength,
            "dry_recordings": int((labels == 0).sum()),
            "wet_recordings": int((labels == 1).sum()),
            "train_recordings": len(train),
            "validation_recordings": len(validation),
            "held_out_recordings": len(test),
            "validation_balanced_accuracy": float(validation_accuracy),
            "held_out_balanced_accuracy": float(balanced_accuracy_score(labels[test], predictions)),
            "held_out_confusion_dry_wet": confusion_matrix(labels[test], predictions, labels=[0, 1]).tolist(),
            "held_out_answered": int(answered.sum()),
            "held_out_answered_correct": int((predictions[answered] == labels[test][answered]).sum()),
        },
    }
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.model_output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config["evaluation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
