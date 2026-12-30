"""Answer overlap and source recovery with explicit denominators."""

import re
import string
from collections import Counter
from statistics import mean

from .corpus import Passage


def normalize(text: str) -> list[str]:
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def overlap(prediction: str, answers: list[str]) -> tuple[int, float]:
    pred = normalize(prediction)
    exact, score = 0, 0.0
    for gold in answers or [""]:
        ref = normalize(gold)
        exact = max(exact, int(ref == pred))
        matches = sum((Counter(ref) & Counter(pred)).values())
        score = max(score, 2 * matches / (len(ref) + len(pred)) if ref or pred else 1.0)
    return exact, score


def source_rank(chunks: list[Passage], ranked: list[int], source: str) -> int | None:
    return next((pos for pos, i in enumerate(ranked[:10], 1) if chunks[i].source == source), None)


def retrieval_metrics(ranks: list[int | None]) -> dict[str, float]:
    if not ranks:
        return {"recall@5": 0.0, "recall@10": 0.0, "mrr@10": 0.0}
    return {
        "recall@5": mean(int(bool(r and r <= 5)) for r in ranks),
        "recall@10": mean(int(r is not None) for r in ranks),
        "mrr@10": mean(1 / r if r else 0 for r in ranks),
    }


def abstention(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "coverage": None, "precision": None, "recall": None, "f1": None}
    tp = sum(r["impossible"] and not r["answer"] for r in rows)
    predicted = sum(not r["answer"] for r in rows)
    actual = sum(r["impossible"] for r in rows)
    return {
        "n": len(rows),
        "coverage": 1 - predicted / len(rows),
        "precision": tp / predicted if predicted else None,
        "recall": tp / actual if actual else None,
        "f1": 2 * tp / (predicted + actual) if predicted + actual else None,
    }
