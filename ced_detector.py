"""Pretrained CED-Tiny and YAMNet review for ambiguous AST results."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from cough_detector import SAMPLE_RATE, SPEECH_MARGIN, THROAT_MARGIN, window_starts


MODEL_ID = "mispeech/ced-tiny"
MODEL_REVISION = "ace276d29dd0bb3f3517b0fa8cf300738c409019"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "ced-tiny.onnx"
YAMNET_ID = "audiomagic/yamnet-onnx"
YAMNET_REVISION = "f25b741c2f0bdc6d7e6db24b5fddda23347dbafd"
YAMNET_PATH = MODEL_PATH.with_name("yamnet.onnx")
COUGH_ID = 47
THROAT_CLEARING_ID = 48
SPEECH_IDS = [0, 1, 2, 3, 4, 5, 7, 15, 70]
FOCUSED_COUGH = 0.60
CONTEXT_COUGH = 0.50
YAMNET_COUGH = 0.95
YAMNET_SPEECH_IDS = [0, 1, 2, 3, 4, 5, 12, 65]


@lru_cache(maxsize=2)
def _load_session(model, repo, filename, revision):
    import onnxruntime as ort

    if not model.is_file():
        from huggingface_hub import hf_hub_download

        model = hf_hub_download(repo, filename, revision=revision)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def _score_windows(session, audio, bounds):
    batch = np.stack([audio[start:end] for start, end in bounds])
    # This export includes waveform preprocessing and sigmoid.
    scores = session.run(["logits"], {"waveform": batch})[0]
    if scores.shape != (len(bounds), 527) or not np.all((scores >= 0) & (scores <= 1)):
        raise RuntimeError("Unexpected CED output.")
    return [
        {
            "start_s": start / SAMPLE_RATE,
            "end_s": end / SAMPLE_RATE,
            "cough": float(row[COUGH_ID]),
            "throat_clearing": float(row[THROAT_CLEARING_ID]),
            "speech": float(row[SPEECH_IDS].max()),
        }
        for (start, end), row in zip(bounds, scores, strict=True)
    ]


def _supports_cough(row, minimum):
    cough = row["cough"]
    return (
        cough >= minimum
        and cough >= row["throat_clearing"] + THROAT_MARGIN
        and cough >= row["speech"] + SPEECH_MARGIN
    )


def _yamnet_frames(audio):
    session = _load_session(YAMNET_PATH, YAMNET_ID, "yamnet.onnx", YAMNET_REVISION)
    scores = session.run(["output_0"], {"waveform": audio})[0]
    if scores.ndim != 2 or scores.shape[1] != 521 or not np.all((scores >= 0) & (scores <= 1)):
        raise RuntimeError("Unexpected YAMNet output.")
    frames = []
    # A YAMNet patch consumes 975 ms of waveform and advances by 480 ms.
    for index, row in enumerate(scores):
        start = index * 0.48
        frames.append({
            "start_s": start,
            "end_s": min(start + 0.975, len(audio) / SAMPLE_RATE),
            "cough": float(row[42]),
            "throat_clearing": float(row[43]),
            "speech": float(row[YAMNET_SPEECH_IDS].max()),
        })
    return frames


def strongest_yamnet_cough(audio, context):
    """Get YAMNet's strongest cough frame within the proposed CED event."""
    candidates = (
        frame for frame in _yamnet_frames(audio)
        if context["start_s"] <= (frame["start_s"] + frame["end_s"]) / 2 < context["end_s"]
    )
    return max(candidates, key=lambda frame: frame["cough"], default=None)



def centered_cough_events(audio, minimum_ced_cough):
    """Look for a separate cough when the strongest event resembles throat clearing."""
    rows = _yamnet_frames(audio)
    strongest = max(rows, key=lambda row: row["cough"])
    if (
        strongest["cough"] < CONTEXT_COUGH
        or strongest["cough"] >= 2 * strongest["throat_clearing"]
    ):
        return
    frames = [((row["start_s"] + row["end_s"]) / 2, row) for row in rows]
    bounds = {}
    for start in window_starts(len(audio), 2):
        start_s = start / SAMPLE_RATE
        midpoint, frame = max(
            ((mid, row) for mid, row in frames if start_s <= mid < start_s + 2),
            key=lambda item: item[1]["cough"],
            default=(0, None),
        )
        if (
            frame is not None
            and abs(midpoint - (start_s + 1)) <= 0.25
            and (frame["end_s"] <= strongest["start_s"] or frame["start_s"] >= strongest["end_s"])
            and _supports_cough(frame, CONTEXT_COUGH)
            and frame["cough"] >= 2 * frame["throat_clearing"]
        ):
            bounds[(start, start + 2 * SAMPLE_RATE)] = frame
    if not bounds:
        return
    session = _load_session(MODEL_PATH, MODEL_ID, "model.onnx", MODEL_REVISION)
    for context, frame in zip(_score_windows(session, audio, bounds), bounds.values(), strict=True):
        if _supports_cough(context, minimum_ced_cough):
            yield context, frame


def review_cough(audio):
    """Require both classifiers to support the same acoustic event."""
    session = _load_session(MODEL_PATH, MODEL_ID, "model.onnx", MODEL_REVISION)
    focused_size = round(1.5 * SAMPLE_RATE)
    context_size = 2 * SAMPLE_RATE
    contexts = [(start, start + context_size) for start in window_starts(len(audio), 2)]
    focused = [(start, start + focused_size) for start, _ in contexts]
    last_start, last_end = contexts[-1]
    contexts.append((last_start, last_end))
    focused.append((last_end - focused_size, last_end))

    pairs = list(zip(
        _score_windows(session, audio, focused),
        _score_windows(session, audio, contexts),
        strict=True,
    ))
    possible = [
        (short, long) for short, long in pairs
        if _supports_cough(short, FOCUSED_COUGH) and _supports_cough(long, CONTEXT_COUGH)
    ]
    review_pairs = sorted(possible or pairs, key=lambda pair: pair[0]["cough"], reverse=True)
    short, long = review_pairs[0]
    result = {"supported": False, "focused": short, "context": long, "yamnet": None}
    if not possible:
        return result

    frames = _yamnet_frames(audio)
    for short, long in review_pairs:
        matching = [
            row for row in frames
            if short["start_s"] <= (row["start_s"] + row["end_s"]) / 2 <= short["end_s"]
        ]
        if result["yamnet"] is None:
            result["yamnet"] = max(matching, key=lambda row: row["cough"], default=None)
        for row in matching:
            if _supports_cough(row, YAMNET_COUGH) and row["throat_clearing"] <= row["cough"] / 2:
                return {"supported": True, "focused": short, "context": long, "yamnet": row}
    return result
