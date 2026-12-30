"""Paired evaluation. Published traces contain IDs and measurements, not source text."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .corpus import Question, load, settings
from .metrics import abstention, overlap, retrieval_metrics, source_rank
from .pipeline import MODES, LocalModel, Response, Router, Verifier
from .retrieval import Encoder, Retriever


def timing(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50_ms": None, "p95_ms": None}
    return {f"p{p}_ms": float(np.percentile(values, p)) for p in (50, 95)}


def score(q: Question, response: Response, ms: float) -> dict:
    citation = response.citation
    em, f1 = overlap(response.answer, q.answers)
    return {
        "id": q.uid,
        "answer": response.answer,
        "impossible": q.impossible,
        "em": em,
        "f1": f1,
        "cited": citation.source if citation else None,
        "source": q.source,
        "start": citation.start if citation else None,
        "end": citation.end if citation else None,
        "correct_source": bool(citation and citation.source == q.source),
        "span_supported": Verifier.supported(response.answer, citation),
        "tokens": response.tokens,
        "trace": response.trace,
        "diagnostics": response.diagnostics,
        "ms": ms,
    }


def summarize(rows: list[dict], rate: float) -> dict:
    if not rows:
        return {
            "n": 0,
            "answered": 0,
            "cited": 0,
            "em": None,
            "token_f1": None,
            "citation_source_accuracy": None,
            "span_support": None,
            "tokens": None,
            "usd_per_query": None,
            **timing([]),
        }
    answered = [r for r in rows if r["answer"]]
    cited = [r for r in answered if r["cited"]]
    times = [r["ms"] for r in rows]
    return dict(
        n=len(rows),
        answered=len(answered),
        cited=len(cited),
        em=mean(r["em"] for r in rows),
        token_f1=mean(r["f1"] for r in rows),
        citation_source_accuracy=mean(r["correct_source"] for r in cited) if cited else None,
        span_support=mean(r["span_supported"] for r in answered) if answered else None,
        tokens=mean(r["tokens"] for r in rows),
        usd_per_query=rate * mean(times) / 3600000 if rate else None,
        **timing(times),
    )


def run(
    config: str,
    output: Path,
    retrieval_only: bool,
    *,
    align_uncited: bool = False,
    allow_leading_citation: bool = False,
) -> None:
    cfg = settings(config)
    chunks, questions, negatives = load(cfg)
    retriever = Retriever(chunks, Encoder())
    output.mkdir(exist_ok=True, parents=True)
    stats = {
        "config": asdict(cfg),
        "options": {
            "align_uncited": align_uncited,
            "allow_leading_citation": allow_leading_citation,
        },
        "chunks": len(chunks),
        "retrieval": {},
        "generation": {},
    }

    def save() -> None:
        (output / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    ranks = {q.uid: {} for q in questions}
    for method in MODES[1:4]:
        times = []
        for q in questions:
            start = perf_counter()
            ids = retriever.rank(q.text, method)
            times.append((perf_counter() - start) * 1000)
            ranks[q.uid][method] = source_rank(chunks, ids, q.source)
        stats["retrieval"][method] = {
            **retrieval_metrics([r[method] for r in ranks.values()]),
            **timing(times),
        }
    (output / "ranks.json").write_text(json.dumps(ranks, indent=2) + "\n", encoding="utf-8")
    print(stats["retrieval"], flush=True)
    save()
    if retrieval_only or not cfg.generation_queries:
        return
    model = LocalModel(cfg.seed)
    try:
        router = Router(retriever, model, cfg)
        samples = questions[: cfg.generation_queries]
        with (output / "answers.jsonl").open("w", encoding="utf-8") as log:
            for mode in (*MODES, "bounded"):
                rows = []
                for q in samples + negatives if mode == "bounded" else samples:
                    bounded = (
                        [p for p in chunks if p.source == q.source] if mode == "bounded" else None
                    )
                    start = perf_counter()
                    response = router.ask(
                        q.text,
                        "full" if mode == "bounded" else mode,
                        bounded,
                        align=align_uncited,
                        allow_leading_citation=allow_leading_citation,
                    )
                    row = score(q, response, (perf_counter() - start) * 1000)
                    rows.append(row)
                    print(json.dumps({"mode": mode, **row}), file=log, flush=True)
                if mode == "bounded":
                    stats["bounded_abstention"] = abstention(rows)
                else:
                    stats["generation"][mode] = summarize(rows, cfg.cost_usd_per_hour)
                print(mode, "complete", flush=True)
                save()
    finally:
        model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.toml")
    parser.add_argument("--output", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument(
        "--align-uncited",
        action="store_true",
        help="Opt-in: attach an unlabelled answer when a single source paragraph matches.",
    )
    parser.add_argument(
        "--allow-leading-citation",
        action="store_true",
        help="Opt-in: accept leading [n] labels in addition to trailing [n] labels.",
    )
    args = parser.parse_args()
    run(
        args.config,
        args.output,
        args.retrieval_only,
        align_uncited=args.align_uncited,
        allow_leading_citation=args.allow_leading_citation,
    )
