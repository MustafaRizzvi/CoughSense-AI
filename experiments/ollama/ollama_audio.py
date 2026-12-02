"""Three local Qwen tests for cough presence."""

import base64
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import librosa
import librosa.display
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image


MODEL = "qwen3.5:4b-q4_K_M"
RATE = 16_000
HOP = 160
MODES = ("Spectrogram image", "Numerical sound features", "Labeled feature neighbors")
INDEX = Path(__file__).with_name("reference_index.npz")
DECISIONS = {"cough": "ACCEPTED", "no_cough": "REJECTED"}
SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": list(DECISIONS)},
        "evidence": {"type": "string", "enum": ["clear", "ambiguous"]},
    },
    "required": ["decision", "evidence"],
    "additionalProperties": False,
}
INSTRUCTION = (
    "Pick the closest acoustic class, cough or no_cough, and separately rate the evidence. "
    "Throat clearing, speech, sneezes, and steady background noise belong to no_cough. "
    "An abrupt broadband burst followed by a decaying tail can support cough, even at low volume. "
    "A persistent frequency band without distinct bursts supports steady noise. "
    "Loudness alone is uninformative. Use ambiguous when competing classes are similarly plausible. "
    "Return a JSON object with decision and evidence."
)
HTTP = build_opener(ProxyHandler({}))


def sound_features(audio):
    """Measure the same two-second region of reference and trial recordings."""
    target = RATE * 2
    if len(audio) < target:
        shortage = target - len(audio)
        audio = np.pad(audio, (shortage // 2, shortage - shortage // 2))
    elif len(audio) > target:
        peak = int(np.argmax(librosa.feature.rms(y=audio, frame_length=512, hop_length=HOP)[0])) * HOP
        start = min(max(peak - RATE, 0), len(audio) - target)
        audio = audio[start:start + target]

    magnitude = np.abs(librosa.stft(audio, n_fft=512, hop_length=HOP))
    energy = librosa.feature.rms(y=audio, frame_length=512, hop_length=HOP)[0]
    peak = float(energy.max())
    baseline = float(np.percentile(energy, 20))
    active = energy >= max(0.16 * peak, 1.8 * baseline, 1e-7)
    peak_index = int(energy.argmax())
    active[peak_index] = True
    edges = np.flatnonzero(np.diff(active.astype(int), prepend=0, append=0))
    longest = max(edges[1::2] - edges[::2])
    frequencies = librosa.fft_frequencies(sr=RATE, n_fft=512)
    power = magnitude[:, active] ** 2
    total = max(float(power.sum()), 1e-12)
    centroid = librosa.feature.spectral_centroid(S=magnitude, sr=RATE)[0]
    flatness = librosa.feature.spectral_flatness(S=magnitude)[0]
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=512, hop_length=HOP)[0]
    flux = np.maximum(np.diff(magnitude, axis=1), 0).sum(axis=0)
    features = {
        "active_fraction": float(active.mean()),
        "active_runs_30ms_or_longer": float(np.count_nonzero(edges[1::2] - edges[::2] >= 3)),
        "longest_active_ms": float(longest * 10),
        "peak_to_median_db": float(20 * np.log10((peak + 1e-7) / (float(np.median(energy)) + 1e-7))),
        "centroid_hz": float(np.median(centroid[active])),
        "spectral_flatness": float(np.median(flatness[active])),
        "zero_crossing_rate": float(np.median(zcr[active])),
        "power_below_500_hz": float(power[frequencies < 500].sum() / total),
        "power_above_2500_hz": float(power[frequencies >= 2500].sum() / total),
        "relative_onset_flux": float(np.percentile(flux, 95) / max(float(magnitude.sum(axis=0).max()), 1e-9)),
    }
    mel = librosa.feature.melspectrogram(S=magnitude**2, sr=RATE, n_fft=512, n_mels=40)
    cepstrum = librosa.feature.mfcc(S=librosa.power_to_db(mel, ref=np.max), n_mfcc=13)[1:, active]
    for i, values in enumerate(cepstrum, start=1):
        features[f"mfcc_{i}_median"] = float(np.median(values))
        features[f"mfcc_{i}_spread"] = float(np.percentile(values, 75) - np.percentile(values, 25))
    return features


def reference_neighbors(features):
    if not INDEX.is_file():
        raise ValueError("The labeled feature index is missing. Extract the trial folder again.")
    with np.load(INDEX, allow_pickle=False) as reference:
        names = list(reference["names"])
        if names != list(features):
            raise ValueError("The labeled feature index needs to be rebuilt.")
        samples = reference["vectors"]
        labels = reference["labels"]
        speakers = reference["speakers"]
    scale = np.maximum(samples.std(axis=0), 1e-6)
    distances = np.linalg.norm((samples - list(features.values())) / scale, axis=1)
    seen = set()
    matches = []
    for index in np.argsort(distances):
        speaker = speakers[index]
        if speaker in seen:
            continue
        seen.add(speaker)
        matches.append({"label": str(labels[index]), "distance": round(float(distances[index]), 2)})
        if len(matches) == 7:
            break
    return matches


def spectrogram(audio):
    mel = librosa.feature.melspectrogram(y=audio, sr=RATE, n_fft=512, hop_length=HOP, n_mels=64)
    db = librosa.power_to_db(mel, ref=np.max, top_db=75)
    fig = Figure(figsize=(7, 3), layout="constrained")
    axis = fig.subplots()
    chart = librosa.display.specshow(db, sr=RATE, hop_length=HOP, x_axis="time", y_axis="mel",
                                    ax=axis, cmap="magma", vmin=-75, vmax=0)
    fig.colorbar(chart, ax=axis, label="Relative dB")
    stream = BytesIO()
    FigureCanvasAgg(fig).print_png(stream)
    return stream.getvalue()


def call_ollama(contents, picture=None):
    message = {"role": "user", "content": contents}
    if picture is not None:
        message["images"] = [base64.b64encode(picture).decode("ascii")]
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": INSTRUCTION}, message],
        "format": SCHEMA,
        "stream": False,
        "think": False,
        "options": {"num_ctx": 4096, "num_predict": 96, "temperature": 0, "seed": 42},
    }
    request = Request("http://127.0.0.1:11434/api/chat", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with HTTP.open(request, timeout=120) as response:
            body = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            raise ValueError(f"Ollama could not find {MODEL}. Run: ollama pull {MODEL}") from None
        raise ValueError(f"Local Ollama returned HTTP {error.code}.") from None
    except (URLError, TimeoutError):
        raise ValueError("Local Ollama was unavailable or timed out. Open Ollama and try again.") from None
    try:
        result = json.loads(body["message"]["content"])
        decision, evidence = result["decision"], result["evidence"]
        status = DECISIONS[decision]
        if evidence == "ambiguous":
            status = "UNCERTAIN"
        elif evidence != "clear":
            raise ValueError("Unsupported evidence label.")
        return status, decision, evidence
    except (KeyError, TypeError, ValueError):
        raise ValueError("Ollama did not return a valid acoustic decision.") from None


def analyze(path, mode):
    started = perf_counter()
    picture = None
    if not path:
        return "Record or upload a clip.", None, ""
    if mode not in MODES:
        raise ValueError("Choose a trial method.")
    try:
        native, rate = librosa.load(path, sr=None, mono=False, duration=5.25)
    except (OSError, RuntimeError, ValueError):
        return "REJECTED — Could not decode the recording.", None, "Ollama was not called."
    if not native.size or not np.isfinite(native).all():
        return "REJECTED — Invalid audio.", None, "Ollama was not called."
    duration = native.shape[-1] / rate
    if not 3 <= duration <= 5:
        return "REJECTED — Record 3–5 seconds.", None, "Ollama was not called."
    channels = np.atleast_2d(native)
    near_limit = np.abs(channels) >= 0.995
    clipped = max(near_limit.mean(axis=1)) > 0.001
    run_limit = max(2, int(np.ceil(0.0005 * rate)))
    for channel in near_limit:
        edges = np.flatnonzero(np.diff(channel, prepend=False, append=False))
        clipped = clipped or np.any(edges[1::2] - edges[::2] >= run_limit)
    if clipped:
        return "REJECTED — Microphone clipping.", None, "Ollama was not called."
    mono = librosa.to_mono(native)
    rms = float(np.sqrt(np.mean(mono ** 2)))
    energy = librosa.feature.rms(y=mono, frame_length=512, hop_length=256)[0]
    if rms <= 0.0025 and float(energy.max()) <= 0.006:
        return "REJECTED — Silent or near-silent recording.", None, "Ollama was not called."
    audio = librosa.resample(mono, orig_sr=rate, target_sr=RATE) if rate != RATE else mono

    details = f"{MODEL}\n{mode}\n"
    if mode == MODES[0]:
        picture = spectrogram(audio)
        prompt = "Use the image of the whole recording to classify the sound."
    else:
        features = sound_features(audio)
        summary = json.dumps({key: round(value, 4) for key, value in features.items() if not key.startswith("mfcc_")})
        details += "\nMeasured features\n" + json.dumps(json.loads(summary), indent=2)
        prompt = "Classify the sound using these measured features from a two-second region: " + summary
        if mode == MODES[2]:
            neighbors = json.dumps(reference_neighbors(features), indent=2)
            details += "\n\nNearest labeled reference clips\n" + neighbors
            prompt += (
                "\nHere are labeled examples ordered by normalized feature distance. A smaller distance "
                "means a closer match. Repeated close matches from different speakers are evidence. "
                "Use ambiguous when the examples do not provide a consistent match.\n"
                + neighbors
            )
    try:
        result, preferred, evidence = call_ollama(prompt, picture)
        details = f"Qwen's closest class: {preferred}\nEvidence: {evidence}\n" + details
    except ValueError as error:
        result = f"UNAVAILABLE — {error}"
    image = Image.open(BytesIO(picture)).copy() if picture else None
    return result, image, f"Elapsed: {perf_counter() - started:.1f} s\n" + details
