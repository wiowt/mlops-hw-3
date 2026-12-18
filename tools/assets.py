import hashlib
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "models"
E5 = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78/"
QWEN = "https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/"
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13435/"
ASSETS = {
    "e5.onnx": (
        E5 + "onnx/model_quantized.onnx",
        "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    ),
    "tokenizer.json": (
        E5 + "tokenizer.json",
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
    "qwen.gguf": (
        QWEN + "Qwen3.5-4B-Q4_K_M.gguf",
        "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
    ),
    "cpu.tar.gz": (
        RELEASE + "llama-b13435-bin-ubuntu-x64.tar.gz",
        "019514439e3397a7c83686c3529132bfe75787e6fd9893214a1416b84763f045",
    ),
    "gpu.tar.gz": (
        RELEASE + "llama-b13435-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "1d675766960981da835b23a5ef0031a2d86992b3782572a0123f34157f18ac52",
    ),
    "cuda.tar.gz": (
        RELEASE + "cudart-llama-b13435-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "9c1068ed3402dffdea1e91656ca65b4f4d7be9360702275b5cba1a6337479eea",
    ),
}


def valid(path, checksum):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == checksum


def fetch(name):
    target = BASE / name
    url, checksum = ASSETS[name]
    if valid(target, checksum):
        return target
    print("Downloading", name, flush=True)
    part = target.with_suffix(".partial")
    for attempt in range(4):
        try:
            with (
                urllib.request.urlopen(url, timeout=90) as response,
                part.open("wb") as stream,
            ):
                shutil.copyfileobj(response, stream, 1024 * 1024)
            if not valid(part, checksum):
                raise OSError("SHA256 mismatch: " + name)
            part.replace(target)
            return target
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def prepare(profile):
    BASE.mkdir(exist_ok=True)
    fetch("e5.onnx")
    fetch("tokenizer.json")
    if profile == "test":
        return
    fetch("qwen.gguf")
    for name in ["gpu", "cuda"] if profile == "gpu" else ["cpu"]:
        archive_name = name + ".tar.gz"
        archive_path = fetch(archive_name)
        destination = BASE / profile
        marker = destination / ("." + name + ".sha256")
        checksum = ASSETS[archive_name][1]
        if (
            marker.is_file()
            and marker.read_text() == checksum
            and next(destination.rglob("llama-server"), None)
        ):
            continue
        with tempfile.TemporaryDirectory(dir=BASE) as folder:
            with tarfile.open(archive_path) as archive:
                archive.extractall(folder, filter="data")
            for path in Path(folder).rglob("*"):
                target = destination / path.relative_to(folder)
                if path.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(target)
        marker.write_text(checksum)


if __name__ == "__main__":
    prepare(sys.argv[1])
