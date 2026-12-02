from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace
import struct
import subprocess
from threading import local
from time import sleep
from zipfile import ZipFile
import zlib

import requests

import tbscreen_subset

root = Path(__file__).parent
dataset = root / "coughvid-types"
dataset.mkdir(exist_ok=True)
url = "https://zenodo.org/records/4048312/files/public_dataset.zip"
tbscreen_subset.URL = url
workers = local()
rng = Random(730)
MAX_PER_CLASS = 130


def decode_member(entry, block):
    if block[:4] != b"PK\x03\x04":
        raise ValueError("Invalid local ZIP header.")
    filename_size, padding_size = struct.unpack_from("<HH", block, 26)
    begin = 30 + filename_size + padding_size
    compressed = block[begin:begin + entry.compress_size]
    raw = zlib.decompress(compressed, -15) if entry.compress_type == 8 else compressed
    if len(raw) != entry.file_size or zlib.crc32(raw) != entry.CRC:
        raise ValueError("COUGHVID member failed integrity check.")
    return raw


def fetch(entry):
    start = entry.header_offset
    end = start + entry.compress_size + len(entry.filename.encode()) + 2047
    if not hasattr(workers, "session"):
        workers.session = requests.Session()
    for attempt in range(3):
        try:
            with workers.session.get(url, headers={"Range": f"bytes={start}-{end}"},
                                     stream=True, timeout=35) as response:
                response.raise_for_status()
                if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                    raise IOError("Invalid partial file response.")
                block = response.content
            return decode_member(entry, block)
        except (requests.RequestException, OSError, ValueError):
            if attempt == 2:
                raise
            sleep(1 + attempt)


def prepare(item):
    uuid, label, entry = item
    path = dataset / f"{uuid}.wav"
    if not path.is_file():
        with (root / "coughvid-public.zip").open("rb") as source:
            source.seek(entry.header_offset)
            raw = decode_member(entry, source.read(entry.compress_size + 4096))
        decoded = subprocess.run(
            [ffmpeg, "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000",
             "-f", "wav", "pipe:1"],
            input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
        path.write_bytes(decoded.stdout)
    return {"file": path.name, "label": label, "archive_crc": entry.CRC}


import sys
sys.path.insert(0, str(root / "cough-type-deps"))
import imageio_ffmpeg
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

index = dataset / "index.json"
if not index.is_file():
    with ZipFile(tbscreen_subset.RemoteZip()) as archive:
        metadata = next(entry for entry in archive.infolist() if entry.filename.endswith("metadata_compiled.csv"))
        raw_metadata = fetch(metadata)
        rows = list(csv.DictReader(io.StringIO(raw_metadata.decode("utf-8-sig"))))
        print("Metadata loaded.", flush=True)
        entries = {Path(item.filename).stem: item for item in archive.infolist()
                   if Path(item.filename).suffix.lower() in {".ogg", ".webm", ".wav", ".mp3"}}
        eligible = []
        for row in rows:
            label_candidates = [row.get(f"cough_type_{i}", "").strip().lower() for i in range(1, 5)]
            labels = {label for label in label_candidates if label in {"wet", "dry"}}
            if len(labels) != 1 or row["uuid"] not in entries:
                continue
            if float(row.get("cough_detected") or 0) < 0.75:
                continue
            label, = labels
            item = entries[row["uuid"]]
            values = {key: getattr(item, key) for key in (
                "filename", "header_offset", "compress_size", "file_size", "compress_type", "CRC",
            )}
            eligible.append((row["uuid"], label, values))
        index.write_text(json.dumps(eligible), encoding="utf-8")

eligible = json.loads(index.read_text(encoding="utf-8"))
print("Eligible recordings", Counter(item[1] for item in eligible), flush=True)
if "--index-only" in sys.argv:
    raise SystemExit(0)
local_size = (root / "coughvid-public.zip").stat().st_size
classes = defaultdict(list)
for uuid, label, item in eligible:
    if item["header_offset"] + item["compress_size"] + 4096 < local_size:
        classes[label].append((uuid, label, SimpleNamespace(**item)))
print("Eligible recordings in the local archive bytes", {label: len(items) for label, items in classes.items()}, flush=True)
per_class = min(len(classes["dry"]), len(classes["wet"]), MAX_PER_CLASS)
selected = [item for label in ("dry", "wet") for item in rng.sample(classes[label], per_class)]
if per_class < 35:
    raise RuntimeError("Need a larger archive slice for both classes.")
print("Decoding", len(selected), "labeled recordings.", flush=True)
manifest = []
seen_crcs = set()
with ThreadPoolExecutor(max_workers=10) as pool:
    for index, row in enumerate(pool.map(prepare, selected), start=1):
        if row["archive_crc"] not in seen_crcs:
            manifest.append(row)
            seen_crcs.add(row["archive_crc"])
        if index % 30 == 0:
            print("Prepared", index, flush=True)

(dataset / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("Final dataset", Counter(row["label"] for row in manifest), flush=True)
