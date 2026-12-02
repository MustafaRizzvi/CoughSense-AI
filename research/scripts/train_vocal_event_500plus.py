"""Train an offline candidate on 550 additional cough recordings."""

from collections import defaultdict
import io
import json
from pathlib import Path
import os
import sys

import librosa
import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root.parent / "outputs"), str(root / "vocal-data-deps")]
import pyarrow.parquet as pq
from cough_type_model import SAMPLE_RATE, embed_segments, focus_cough


def replay(audio):
    room = sosfilt(butter(2, [360, 3800], btype="bandpass", fs=SAMPLE_RATE, output="sos"), audio).astype(np.float32)
    for delay, scale in ((149, 0.31), (529, 0.18)):
        room[delay:] += scale * audio[:-delay]
    return room * 0.65


def groups_in(path):
    groups = defaultdict(dict)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=80, columns=["audio", "spk_id", "answer"]):
        for row in batch.to_pylist():
            groups[row["spk_id"]].setdefault(row["answer"].casefold(), row["audio"]["bytes"])
    return {key: clips for key, clips in groups.items() if {"cough", "throat clearing"} <= clips.keys()}


def segments_for(groups, speakers, augment=False):
    segments, labels = [], []
    for i, speaker in enumerate(speakers):
        sounds = groups[speaker]
        other = sorted(sounds.keys() - {"cough", "throat clearing"})
        choices = ["cough", "throat clearing"]
        if other and i % 2 == 0:
            choices.append(other[i % len(other)])
        for sound in choices:
            audio, rate = sf.read(io.BytesIO(sounds[sound]), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if rate != SAMPLE_RATE:
                audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
            segment = focus_cough(audio)
            segments.append(segment)
            labels.append(int(sound == "cough"))
            if augment and i % 4 == 0:
                segments.append(replay(segment))
                labels.append(labels[-1])
    return segments, np.asarray(labels)


def embeddings(segments, name):
    pieces = []
    for start in range(0, len(segments), 12):
        pieces.append(embed_segments(segments[start:start + 12]))
        if start % 120 == 0:
            print(name, min(start + 12, len(segments)), "/", len(segments), flush=True)
    return np.vstack(pieces)


rng = np.random.default_rng(197)
older = groups_in(root / "vocalsound-val.parquet")
newer = groups_in(root / "vocalsound-test.parquet")
new_group = rng.permutation(sorted(newer.keys() - older.keys()))
old_group = rng.permutation(sorted(older))
v2_train_speakers = np.concatenate([old_group[:135], new_group[115:250]])
val_speakers = new_group[75:115]
test_speakers = new_group[:75]
unused_speakers = rng.permutation(np.concatenate([old_group[135:], new_group[250:]]))
extra_train_speakers = unused_speakers[:460]
fresh_test_speakers = unused_speakers[460:]
train_speakers = np.concatenate([v2_train_speakers, extra_train_speakers])
assert len(set(train_speakers) & (set(val_speakers) | set(test_speakers))) == 0
assert len(set(val_speakers) & set(test_speakers)) == 0 and len(train_speakers) == 730
assert len(fresh_test_speakers) == 27 and not set(train_speakers) & set(fresh_test_speakers)
pool = older | newer
print("Training, calibration, held-out speakers:", len(train_speakers), len(val_speakers), len(test_speakers), flush=True)
train_clips, train_labels = segments_for(pool, train_speakers, augment=True)
validation_clips, validation_labels = segments_for(pool, val_speakers)
test_clips, test_labels = segments_for(pool, test_speakers)
fresh_test_clips, fresh_test_labels = segments_for(pool, fresh_test_speakers)

coughvid = root / "coughvid-types"
manifest = json.loads((coughvid / "manifest.json").read_text(encoding="utf-8"))
# Recover the original COUGHVID split independently of the extra-speaker shuffle.
v2_rng = np.random.default_rng(197)
v2_rng.permutation(sorted(newer.keys() - older.keys()))
v2_rng.permutation(sorted(older))
coughvid_clips = []
order = v2_rng.permutation(len(manifest))
assert len(manifest) == 246 and len({row["file"] for row in manifest}) == len(manifest)
for index in order:
    audio, rate = sf.read(coughvid / manifest[index]["file"], dtype="float32")
    assert rate == SAMPLE_RATE
    coughvid_clips.append(focus_cough(audio))
coughvid_train = coughvid_clips[30:240]
train_clips += coughvid_train
train_labels = np.append(train_labels, np.ones(len(coughvid_train), dtype=int))
additional = len(extra_train_speakers) + len(coughvid_train) - 120
assert additional == 550
print(f"Fitting with {additional} additional source coughs (no augmented copies counted).", flush=True)

train_x = embeddings(train_clips, "Training")
validation_x = embeddings(validation_clips, "Calibration")
test_x = embeddings(test_clips, "Held-out speakers")
replay_x = embeddings([replay(clip) for clip in test_clips], "Held-out replay simulation")
coughvid_x = embeddings(coughvid_clips[:30], "Held-out COUGHVID recordings")
fresh_test_x = embeddings(fresh_test_clips, "Additional held-out VocalSound speakers")
fresh_coughvid_x = embeddings(coughvid_clips[240:], "Additional held-out COUGHVID recordings")


def candidate(strength):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=strength, class_weight="balanced", max_iter=1500))
    model.fit(train_x, train_labels)
    scores = model.predict_proba(validation_x)[:, 1]
    cutoff = max(0.56, float(np.sort(scores[validation_labels == 0])[-3]) + 1e-7)
    recall = float(np.mean(scores[validation_labels == 1] >= cutoff))
    return recall, roc_auc_score(validation_labels, scores), cutoff, model


_, _, cutoff, model = max((candidate(c) for c in (0.001, 0.01, 0.1, 1)), key=lambda item: item[:2])
scaler, classifier = [step for _, step in model.steps]
baseline_model = Path(os.environ["PYTHONPATH"]) / "models" / "cough-event-v2.json"
baseline = json.loads(baseline_model.read_text(encoding="utf-8"))


def baseline_predict(features):
    normalized = (features - np.asarray(baseline["mean"])) / np.asarray(baseline["scale"])
    logits = normalized @ np.asarray(baseline["weights"]) + baseline["bias"]
    return 1 / (1 + np.exp(-np.clip(logits, -80, 80))) >= baseline["threshold"]


def compare(features, labels):
    prediction = model.predict_proba(features)[:, 1] >= cutoff
    return {
        "installed_v2": confusion_matrix(labels, baseline_predict(features), labels=[0, 1]).tolist(),
        "offline_500plus": confusion_matrix(labels, prediction, labels=[0, 1]).tolist(),
    }


artifact = {
    "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
    "weights": classifier.coef_[0].tolist(), "bias": float(classifier.intercept_[0]),
    "threshold": cutoff,
    "evaluation": {
        "vocal_train_speakers": len(train_speakers), "vocal_validation_speakers": len(val_speakers),
        "vocal_held_out_speakers": len(test_speakers), "coughvid_train_recordings": len(coughvid_train),
        "additional_unique_source_coughs": additional,
        "additional_vocalsound_coughs": len(extra_train_speakers),
        "additional_coughvid_coughs": len(coughvid_train) - 120,
        "additional_held_out_vocalsound_speakers": len(fresh_test_speakers),
        "coughvid_held_out_recordings": 30,
        "coughvid_held_out_detected": int(np.sum(model.predict_proba(coughvid_x)[:, 1] >= cutoff)),
        "held_out_cough_vs_non_cough": compare(test_x, test_labels),
        "simulated_replay_cough_vs_non_cough": compare(replay_x, test_labels),
        "additional_held_out_vocal_cough_vs_non_cough": compare(fresh_test_x, fresh_test_labels),
        "held_out_coughvid": compare(coughvid_x, np.ones(30, dtype=int)),
        "additional_held_out_coughvid": compare(fresh_coughvid_x, np.ones(len(fresh_coughvid_x), dtype=int)),
    },
}
(root.parent / "outputs" / "CoughSense-detector-500plus.json").write_text(json.dumps(artifact, indent=2), encoding="utf-8")
print(json.dumps(artifact["evaluation"]), "threshold", cutoff, flush=True)
