"""Download immutable model revisions and verify every artifact before use."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

BGE = "https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/"
QWEN = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/"
FILES = {
    "dev.json": (
        "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
        "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8",
    ),
    "tokenizer.json": (
        BGE + "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    "model.onnx": (
        BGE + "onnx/model.onnx",
        "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
    ),
    "model.gguf": (
        QWEN + "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
    ),
}


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(directory: Path, retrieval_only: bool) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in FILES.items():
        if name == "model.gguf" and retrieval_only:
            continue
        dest = directory / name
        if not dest.exists() or digest(dest) != expected:
            tmp = dest.with_name(f".{name}.partial")
            try:
                with urlopen(url, timeout=120) as src, tmp.open("wb") as out:
                    while block := src.read(1024 * 1024):
                        out.write(block)
                if digest(tmp) != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
                tmp.replace(dest)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and verify public dataset and models.")
    parser.add_argument("--dir", type=Path, default=Path("data"))
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    download(args.dir, args.retrieval_only)
