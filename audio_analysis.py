import argparse
from io import BytesIO
import json
import logging

import librosa
import librosa.display
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from PIL import Image

from ced_detector import centered_cough_events, review_cough, strongest_yamnet_cough
from cough_detector import MAX_SECONDS, MIN_SECONDS, SAMPLE_RATE, classify_evidence, score_recording


logger = logging.getLogger(__name__)
CLIP_LEVEL = 0.995
CLIP_FRACTION = 0.001
SILENCE_RMS = 0.0025
SILENCE_FRAME_RMS = 0.006
ENERGY_HOP = 256
SUPPORTING_CED_COUGH = 0.15


def _finish(result, status, reason):
    result.update(
        status=status,
        accepted=status == "ACCEPTED",
        reason=reason,
        problems=[] if status == "ACCEPTED" else [reason],
    )
    return result


def _clipping(channels, sample_rate):
    near_limit = np.abs(channels) >= CLIP_LEVEL
    max_fraction = float(near_limit.mean(axis=1).max())
    if max_fraction > CLIP_FRACTION:
        return max_fraction, True

    run_limit = max(2, int(np.ceil(0.0005 * sample_rate)))
    for channel in near_limit:
        edges = np.flatnonzero(np.diff(channel, prepend=False, append=False))
        if np.any(edges[1::2] - edges[::2] >= run_limit):
            return max_fraction, True
    return max_fraction, False


def _loudest_stretch(energy, duration, region=None):
    """Measure the stretch around the peak whose frame energy stays above half of that peak."""
    frame_seconds = ENERGY_HOP / SAMPLE_RATE
    start, end = (region["start_s"], region["end_s"]) if region else (0, duration)
    first = max(0, int(np.ceil(start / frame_seconds)))
    stop = min(len(energy), int(np.ceil(end / frame_seconds)))
    frames = energy[first:stop]
    peak_index = int(np.argmax(frames))
    limit = frames[peak_index] / 2
    left = peak_index
    right = peak_index + 1
    while left > 0 and frames[left - 1] >= limit:
        left -= 1
    while right < len(frames) and frames[right] >= limit:
        right += 1
    return {
        "peak_s": round((first + peak_index) * frame_seconds, 3),
        "duration_s": round(min(end, (first + right) * frame_seconds) - (first + left) * frame_seconds, 3),
    }


def _spectrogram(audio, sample_rate, destination):
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sample_rate, n_mels=128, n_fft=1024, hop_length=256
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    figure = Figure(figsize=(10, 4), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axes = figure.subplots()
    plot = librosa.display.specshow(
        log_mel, sr=sample_rate, hop_length=256, x_axis="time", y_axis="mel", ax=axes
    )
    figure.colorbar(plot, ax=axes, format="%+2.0f dB")
    axes.set_title("CoughSense - Log-Mel Spectrogram")
    if destination is not None:
        canvas.print_png(destination)
        return str(destination)
    with BytesIO() as buffer:
        canvas.print_png(buffer)
        buffer.seek(0)
        with Image.open(buffer) as image:
            return image.convert("RGB")


def analyze_audio(file_path, *, spectrogram_path="spectrogram.png", make_spectrogram=True, include_cough_type=False):
    """Apply the audio guardrails, then return the decision and diagnostics."""
    result = {"spectrogram": None, "evidence": None}
    try:
        native, native_rate = librosa.load(
            file_path, sr=None, mono=False, duration=MAX_SECONDS + 1
        )
    except Exception:
        logger.info("Could not decode recording", exc_info=True)
        return _finish(result, "REJECTED", "Could not read the recording. Try a WAV file.")

    if native.size == 0:
        return _finish(result, "REJECTED", "Recording is empty.")
    if not np.isfinite(native).all():
        return _finish(result, "REJECTED", "Recording contains invalid audio samples.")

    duration = native.shape[-1] / native_rate
    if duration >= MAX_SECONDS + 1:
        return _finish(result, "REJECTED", "Recording must be 3–5 seconds.")
    result["duration"] = round(duration, 2)
    if not MIN_SECONDS <= duration <= MAX_SECONDS:
        return _finish(result, "REJECTED", "Recording must be 3–5 seconds.")

    # Check each original channel before averaging or resampling can hide clipping.
    clipping_ratio, clipped = _clipping(np.atleast_2d(native), native_rate)
    audio = librosa.to_mono(native)
    if native_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=native_rate, target_sr=SAMPLE_RATE)

    rms = float(np.sqrt(np.mean(audio ** 2)))
    energy = librosa.feature.rms(y=audio, frame_length=512, hop_length=ENERGY_HOP)[0]
    noise_floor, active_level = np.percentile(energy, [20, 95])
    contrast_db = 20 * np.log10((active_level + 1e-8) / (noise_floor + 1e-8))
    flux = librosa.onset.onset_strength(y=audio, sr=SAMPLE_RATE, hop_length=256)
    flux_peak = float(np.percentile(flux, 95))
    active_fraction = float(np.mean(energy > max(noise_floor * 3, 0.015)))

    # Keep the earlier measurements available for comparison with past tests.
    result.update(
        sample_rate=SAMPLE_RATE,
        rms=round(rms, 4),
        contrast_db=round(float(contrast_db), 2),
        clipping_ratio=round(clipping_ratio, 5),
        spectral_flux=round(flux_peak, 3),
        cough_candidate=bool(
            active_level > 0.02 and contrast_db >= 8 and flux_peak > 0.5
            and 0.02 <= active_fraction <= 0.85
        ),
    )
    if make_spectrogram:
        try:
            result["spectrogram"] = _spectrogram(audio, SAMPLE_RATE, spectrogram_path)
        except Exception:
            logger.exception("Could not render spectrogram")
            result["plot_error"] = "The spectrogram could not be generated."

    if clipped:
        return _finish(result, "REJECTED", "Microphone clipping detected. Record again at a lower input level.")
    if rms <= SILENCE_RMS and float(energy.max()) <= SILENCE_FRAME_RMS:
        return _finish(result, "REJECTED", "Recording is silent or near-silent.")

    try:
        evidence = score_recording(audio)
        status, reason = classify_evidence(evidence)
    except Exception:
        logger.exception("AST audio analysis failed")
        return _finish(result, "UNCERTAIN", "Cough analysis is unavailable. Check the app terminal and try again.")
    result["evidence"] = evidence
    region = None
    if status == "UNCERTAIN":
        try:
            review = review_cough(audio)
            result["second_opinion"] = review
            if review["supported"]:
                status = "ACCEPTED"
                reason = "CED and YAMNet detected cough evidence in the same event."
                region = review["context"]
        except Exception:
            logger.exception("Secondary cough review failed")
            result["review_error"] = "The secondary cough check is unavailable."
    review = result.get("second_opinion")
    if status == "UNCERTAIN" and review:
        context = review["context"]
        if any(
            row["cough"] >= SUPPORTING_CED_COUGH
            and row["cough"] > max(row["throat_clearing"], row["speech"])
            for row in (review["focused"], context)
        ):
            try:
                from cough_event_model import review_cough_event

                event = review_cough_event(audio, context)
                result["cough_event_review"] = event
                if event["supported"]:
                    frame = strongest_yamnet_cough(audio, context)
                    event["yamnet"] = frame
                    if (
                        frame is not None and frame["cough"] >= SUPPORTING_CED_COUGH
                        and frame["cough"] >= 2 * frame["throat_clearing"]
                        and frame["cough"] > frame["speech"]
                    ):
                        status = "ACCEPTED"
                        reason = "The cough detector, CED and YAMNet found support for the same sound."
                        region = context
            except Exception:
                logger.exception("Cough event review failed")
                result["event_review_error"] = "The vocal-sound check is unavailable."
    if status == "UNCERTAIN" and review:
        try:
            from cough_event_model import review_cough_event

            for context, frame in centered_cough_events(audio, SUPPORTING_CED_COUGH):
                event = review_cough_event(audio, context)
                if event["supported"]:
                    result["cough_event_review"] = {**event, "context": context, "yamnet": frame}
                    status = "ACCEPTED"
                    reason = "The cough detector, CED and YAMNet agreed on a separate sound in the recording."
                    region = context
                    break
        except Exception:
            logger.exception("Centered cough event review failed")
            result["event_review_error"] = "The vocal-sound check is unavailable."
    if status == "ACCEPTED":
        result["loudest_stretch"] = _loudest_stretch(energy, duration, region)
        if include_cough_type:
            try:
                from cough_type_model import classify_cough_type

                candidate = audio if region is None else audio[
                    round(region["start_s"] * SAMPLE_RATE):round(region["end_s"] * SAMPLE_RATE)
                ]
                result["cough_type"] = classify_cough_type(candidate)
            except Exception:
                logger.exception("Cough-type inference failed")
                result["cough_type"] = "unavailable"
    return _finish(result, status, reason)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CoughSense audio guardrails on one or more files.")
    parser.add_argument("audio", nargs="*", default=["sample_cough.wav"])
    parser.add_argument("--no-plot", action="store_true", help="Skip writing spectrogram.png.")
    args = parser.parse_args()
    for file_path in args.audio:
        result = analyze_audio(file_path, make_spectrogram=not args.no_plot)
        print(json.dumps({"file": file_path, **result}, indent=2))
