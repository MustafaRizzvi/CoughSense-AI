"""Prepare the pretrained checkpoints used by CoughSense AI."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import hf_hub_download, snapshot_download


MODELS = Path(__file__).resolve().parent / "models"
ONNX_FILES = {
    "ced-tiny.onnx": (
        "mispeech/ced-tiny", "model.onnx", "ace276d29dd0bb3f3517b0fa8cf300738c409019",
        "3890f227660be71886ff48633d11a731993e0206db8a486781412c28a0873435",
    ),
    "yamnet.onnx": (
        "audiomagic/yamnet-onnx", "yamnet.onnx", "f25b741c2f0bdc6d7e6db24b5fddda23347dbafd",
        "d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e",
    ),
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def install_onnx():
    MODELS.mkdir(exist_ok=True)
    for destination, (repo, filename, revision, expected) in ONNX_FILES.items():
        target = MODELS / destination
        if not target.is_file() or digest(target) != expected:
            cached = Path(hf_hub_download(repo_id=repo, filename=filename, revision=revision))
            if digest(cached) != expected:
                raise RuntimeError(f"Unexpected checksum for {repo}/{filename}.")
            with tempfile.TemporaryDirectory(dir=MODELS) as folder:
                staged = Path(folder) / destination
                shutil.copyfile(cached, staged)
                staged.replace(target)
        print(f"Verified {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-only", action="store_true", help="Prepare CED and YAMNet only.")
    args = parser.parse_args()
    install_onnx()
    if not args.onnx_only:
        snapshot_download(repo_id="MIT/ast-finetuned-audioset-12-12-0.447",
                          allow_patterns=["*.json", "model.safetensors"])
        snapshot_download(repo_id="google/hear-pytorch",
                          revision="f791cd42437c3e268c8ac84707e3508900f65f1a")
        print("Prepared the AST and HeAR checkpoints.")
