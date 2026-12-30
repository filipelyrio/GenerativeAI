"""Recompute retrieval using source offsets and paired paragraph-level resampling."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rag_system.corpus import Passage, load, settings
from rag_system.metrics import retrieval_metrics
from rag_system.retrieval import Encoder, Retriever


def contains(chunk: Passage, source: str, answers: list[dict]) -> bool:
    return chunk.source == source and any(
        chunk.start <= a["answer_start"] and a["answer_start"] + len(a["text"]) <= chunk.end
        for a in answers
    )


def run(config: str = "configs/pilot.toml", output: Path = Path("runs/spans.json")) -> None:
    cfg = settings(config)
    chunks, questions, _ = load(cfg)
    articles = json.loads(Path("data/dev.json").read_bytes())["data"]
    annotations = {
        q["id"]: q["answers"] for a in articles for p in a["paragraphs"] for q in p["qas"]
    }
    retriever = Retriever(chunks, Encoder())
    ranks: dict[str, dict[str, int | None]] = {}
    groups: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        ranks[q.uid] = {}
        groups[q.source].append(q.uid)
        for method in ("bm25", "dense", "hybrid"):
            ranking = retriever.rank(q.text, method)
            rank = next(
                (
                    k
                    for k, i in enumerate(ranking[:10], 1)
                    if contains(chunks[i], q.source, annotations[q.uid])
                ),
                None,
            )
            ranks[q.uid][method] = rank
    metrics = {}
    for method in ("bm25", "dense", "hybrid"):
        values = [r[method] for r in ranks.values()]
        metrics[method] = {
            **retrieval_metrics(values),
            "recall@1": sum(v == 1 for v in values) / len(values) if values else 0.0,
            "recall@3": sum(bool(v and v <= 3) for v in values) / len(values) if values else 0.0,
        }
    # Preserve question clusters when a paragraph contributes several questions.
    ci: list[float] | None = None
    if groups:
        rng = np.random.default_rng(cfg.seed)
        totals = []
        for ids in groups.values():
            delta = 0.0
            for uid in ids:
                row = ranks[uid]
                delta += (1 / row["hybrid"] if row["hybrid"] else 0) - (
                    1 / row["bm25"] if row["bm25"] else 0
                )
            totals.append((delta, len(ids)))
        draws = np.array(totals)[rng.integers(len(groups), size=(5000, len(groups)))].sum(axis=1)
        ci = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist()
    report = {
        "metrics": metrics,
        "paragraph_clusters": len(groups),
        "hybrid_minus_bm25_mrr95": ci,
        "ranks": ranks,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(metrics, ci)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.toml")
    parser.add_argument("--output", type=Path, default=Path("runs/spans.json"))
    args = parser.parse_args()
    run(args.config, args.output)
