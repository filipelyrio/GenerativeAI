"""Sample source paragraphs before sampling their answerable questions."""

import json
import math
import random
import tomllib
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer


@dataclass(frozen=True)
class Settings:
    seed: int
    paragraphs: int
    queries: int
    generation_queries: int
    chunk_size: int
    overlap: int
    top_k: int
    cost_usd_per_hour: float

    def __post_init__(self) -> None:
        if not 0 <= self.overlap < self.chunk_size <= 500:
            raise ValueError("Require 0 <= overlap < chunk_size <= 500")
        if (
            not 1 <= self.top_k <= 10
            or not math.isfinite(self.cost_usd_per_hour)
            or self.cost_usd_per_hour < 0
        ):
            raise ValueError("Invalid retrieval depth or hourly cost")
        if (
            not 0 <= self.generation_queries <= self.queries
            or min(self.queries, self.paragraphs) < 1
        ):
            raise ValueError("Invalid sample counts")


def settings(path: str | Path = "configs/pilot.toml") -> Settings:
    return Settings(**tomllib.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Passage:
    source: str
    title: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Question:
    uid: str
    text: str
    source: str
    answers: list[str]
    impossible: bool


def split(source: str, title: str, text: str, tokenizer: Tokenizer, cfg: Settings) -> list[Passage]:
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    chunks = []
    for i in range(0, len(offsets), cfg.chunk_size - cfg.overlap):
        stop = min(i + cfg.chunk_size, len(offsets))
        start, end = offsets[i][0], offsets[stop - 1][1]
        chunks.append(Passage(source, title, start, end, text[start:end]))
        if stop == len(offsets):
            break
    return chunks


def load(
    cfg: Settings, data_dir: Path = Path("data")
) -> tuple[list[Passage], list[Question], list[Question]]:
    articles = json.loads((data_dir / "dev.json").read_bytes())["data"]
    pool = [
        (f"{i}.{j}", a["title"], p)
        for i, a in enumerate(articles)
        for j, p in enumerate(a["paragraphs"])
    ]
    if cfg.paragraphs > len(pool):
        raise ValueError(f"Requested {cfg.paragraphs} paragraphs, only {len(pool)} available")
    rng = random.Random(cfg.seed)
    tokenizer = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    chunks, positive, negative = [], [], []
    for source, title, p in rng.sample(pool, cfg.paragraphs):
        chunks.extend(split(source, title, p["context"], tokenizer, cfg))
        for q in p["qas"]:
            item = Question(
                q["id"],
                q["question"],
                source,
                [a["text"] for a in q["answers"]],
                q["is_impossible"],
            )
            (negative if item.impossible else positive).append(item)
    if cfg.queries > len(positive):
        raise ValueError(f"Requested {cfg.queries} answerable queries, only {len(positive)} found")
    if cfg.generation_queries > len(negative):
        raise ValueError(
            f"Requested {cfg.generation_queries} impossible queries, only {len(negative)} found"
        )
    return chunks, rng.sample(positive, cfg.queries), rng.sample(negative, cfg.generation_queries)
