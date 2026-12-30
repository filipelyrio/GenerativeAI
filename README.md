# Can a citation check catch a wrong answer?

[![Test retrieval and QA](https://github.com/filipelyrio/GenerativeAI/actions/workflows/ci.yml/badge.svg)](https://github.com/filipelyrio/GenerativeAI/actions/workflows/ci.yml)

**Study / Research Exploration** · Local question answering on SQuAD 2.0

This experiment separates three failure points. Did search find the annotated paragraph? Did the retrieved window include the answer? Did the generator use that evidence correctly?

[Experimental protocol](reports/protocol.md) · [Data and licences](DATA_LICENSE.md) · [Evaluation code](src/rag_system/evaluate.py)

## Run locally

Use Linux x86-64 with AVX2, Python 3.12, GCC/G++, Make and uv (tested with 0.13.9). Allow several GB of disk space. The first build compiles llama.cpp and downloads approximately 1.25 GB of public assets with SHA-256 verification. No API credentials are required.

```sh
make setup
make evaluate
make serve
```

Open [the local API docs](http://127.0.0.1:8000/docs). The first request must wait for startup indexing. Use `GET /health` for readiness. Run `make test` for offline checks or `make retrieval` after dependency installation for the retrieval-only evaluation. Edit [pilot.toml](configs/pilot.toml) to change sampling, window size, overlap, evidence count or hourly compute rate.

## How one request works

```mermaid
flowchart TD
    Q[Question] --> R[Router]
    R --> B[BM25]
    R --> D[BGE and FAISS]
    B --> F[Reciprocal rank fusion]
    D --> F
    F --> G[Qwen 1.5B]
    G --> V{Cited span present?}
    V -->|Yes| A[Answer and source offsets]
    V -->|First rejection| T[Fresh dense passages]
    T --> G
    V -->|No retries left| U[Abstain]
```

The router, retriever and verifier are deterministic agents with distinct responsibilities. They share one local language model for generation. The verifier checks the proposed citation index and answer text. It cannot establish semantic entailment.

A citation contains the article title, paragraph ID, character offsets and text. For source `i.j`, inspect `data[i].paragraphs[j].context[start:end]` in the development JSON. The first number indexes articles. Offsets are zero-based and the end is exclusive.

## Reproduce the analysis

- `runs/pilot/summary.json` records metrics and the exact configuration. `ranks.json` contains individual ranks and `answers.jsonl` contains local predictions.
- Run `.venv/bin/python scripts/span_audit.py` for a stricter retrieval audit using annotated answer offsets, with paired resampling by paragraph.
- Run `.venv/bin/python scripts/review.py` once per completed evaluation for a local citation review worksheet. Keep raw excerpts out of version control.

## Container

After downloading the assets, build the image and mount the local data directory read-only. The image runs as an unprivileged user. Ensure the public model files are readable by that user.

```sh
docker build -t evidence-qa .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/data:/app/data:ro" evidence-qa
```

The service serializes access to the model. It has no authentication or rate limits and is intended for local evaluation only.

### Inspect a citation

```sh
curl -s http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"What are the two bodies that make up the European Union\u0027s legislature?","align_uncited":true}'
```

By default, a missing or malformed citation fails the check. The optional `align_uncited` setting was added **after** inspecting pilot errors. When the model omits the label altogether, it can attach a literal answer to a single matching source paragraph. It never replaces an explicit label. The trace records `unique_span_alignment` for inferred attribution. This option is off in all six comparisons. Run `.venv/bin/python scripts/smoke.py` to inspect one selected case with local weights.

## Retrieval results

The pilot samples 100 answerable questions from 160 development paragraphs (276 chunks, seed 42). The first three columns require the retrieved window to contain an annotated answer at its original offsets.

| Search | Span recall@1 | Span recall@3 | Span MRR@10 | Paragraph recall@5 | Paragraph MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 88% | 97% | 0.929 | 100% | 0.941 |
| BGE | 85% | 99% | 0.921 | 100% | 0.943 |
| Hybrid | 88% | 100% | 0.938 | 100% | 0.953 |

The hybrid method recovered three more annotated spans than BM25 at rank three. The paired difference in span MRR@10 was +0.0097 (95% paragraph bootstrap interval −0.0202 to +0.0402). The interval includes zero. This pilot does not establish a reliable ranking advantage.

[Paragraph ranks](reports/ranks.json) · [Answer-window audit](reports/spans.json)
