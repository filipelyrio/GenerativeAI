"""Exact vector search and lexical retrieval over the same passage IDs."""

import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np
import onnxruntime as ort
from rank_bm25 import BM25Okapi
from tokenizers import Tokenizer

from .corpus import Passage


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def fuse(*rankings: Sequence[int], constant: int = 60) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] += 1 / (constant + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


class Encoder:
    def __init__(self, data_dir: Path = Path("data"), threads: int = 2) -> None:
        self.tokenizer = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=512)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(data_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        rows = []
        for offset in range(0, len(texts), 16):
            tokens = self.tokenizer.encode_batch(texts[offset : offset + 16])
            feed = {
                name: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
                for name, attr in [
                    ("input_ids", "ids"),
                    ("attention_mask", "attention_mask"),
                    ("token_type_ids", "type_ids"),
                ]
            }
            rows.append(self.session.run(None, feed)[0][:, 0, :].copy())
        vectors = np.ascontiguousarray(np.vstack(rows), dtype=np.float32)
        faiss.normalize_L2(vectors)
        return vectors


class Retriever:
    def __init__(self, chunks: list[Passage], encoder: Encoder) -> None:
        self.chunks = chunks
        self.encoder = encoder
        if not chunks:
            self.bm25: BM25Okapi | None = None
            self.index: faiss.IndexFlatIP | None = None
            return
        self.bm25 = BM25Okapi([words(p.text) for p in chunks])
        vectors = encoder.encode([p.text for p in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def rank(self, question: str, method: str) -> list[int]:
        if method not in {"bm25", "dense", "hybrid"}:
            raise ValueError(method)
        if not self.chunks or self.bm25 is None or self.index is None:
            return []
        limit = min(50, len(self.chunks))
        sparse: list[int] = []
        if method != "dense":
            scores = self.bm25.get_scores(words(question))
            sparse = [int(i) for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]
            if method == "bm25":
                return sparse
        vector = self.encoder.encode(
            ["Represent this sentence for searching relevant passages: " + question]
        )
        dense = [int(i) for i in self.index.search(vector, limit)[1][0].tolist() if i >= 0]
        return dense if method == "dense" else fuse(sparse, dense)
