"""Build labeled acoustic feature vectors from a VocalSound parquet file."""

import argparse
from io import BytesIO

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from ollama_audio import INDEX, RATE, sound_features


def build(filename):
    groups = {}
    source = pq.ParquetFile(filename)
    for batch in source.iter_batches(batch_size=100, columns=["audio", "spk_id", "answer"]):
        for row in batch.to_pylist():
            recordings = groups.setdefault(row["spk_id"], {})
            recordings.setdefault(row["answer"].casefold(), row["audio"]["bytes"])
    eligible = sorted(key for key, rows in groups.items() if {"cough", "throat clearing"} <= rows.keys())
    participants = np.random.default_rng(51).choice(eligible, min(100, len(eligible)), replace=False)
    vectors, labels, speakers = [], [], []
    for speaker in participants:
        for label, wav in sorted(groups[speaker].items()):
            audio, rate = sf.read(BytesIO(wav), dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            if rate != RATE:
                audio = librosa.resample(audio, orig_sr=rate, target_sr=RATE)
            features = sound_features(audio)
            vectors.append(list(features.values()))
            labels.append(label)
            speakers.append(speaker)
    if not vectors:
        raise ValueError("No usable labeled reference examples.")
    np.savez_compressed(INDEX, vectors=np.asarray(vectors, dtype=np.float32), labels=labels,
                        speakers=speakers, names=list(features))
    print(f"{len(vectors)} labeled references across {len(participants)} speakers")
    for label in sorted(set(labels)):
        print(f"{label}: {labels.count(label)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parquet", help="VocalSound parquet with audio, spk_id and answer")
    build(parser.parse_args().parquet)
