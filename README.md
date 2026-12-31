# Can a citation check catch a wrong answer?

[![Test retrieval and QA](https://github.com/filipelyrio/GenerativeAI/actions/workflows/ci.yml/badge.svg)](https://github.com/filipelyrio/GenerativeAI/actions/workflows/ci.yml)

**Study / Research Exploration** · Local question answering on SQuAD 2.0

This experiment separates three failure points. Did search find the annotated paragraph? Did the retrieved window include the answer? Did the generator use that evidence correctly?

[Experimental protocol](reports/protocol.md) · [Data and licences](DATA_LICENSE.md) · [Evaluation code](src/rag_system/evaluate.py) · [Study notebook](notebooks/01_rag_architecture_and_verification_walkthrough.ipynb)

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

By default, a missing or malformed citation fails the check. The optional `align_uncited` setting was added **after** inspecting pilot errors. When the model omits the label altogether, it can attach a literal answer to a single matching source paragraph. It never replaces an explicit label. The trace records `unique_span_alignment` for inferred attribution. An additional opt-in `allow_leading_citation` flag accepts leading `[n]` labels (such as `[1] Paris`) without altering the default strict parser. Both options are off by default (and off in all six reported pilot comparisons) and can also be tested explicitly via `rag_system.evaluate --align-uncited --allow-leading-citation`. Rejected attempts record structured causes in `diagnostics` (`abstained`, `missing_citation`, `leading_citation`, `invalid_citation_index`, `malformed_citation`, `unsupported_span`, or `no_evidence`). Run `.venv/bin/python scripts/smoke.py` to inspect one selected case with local weights.

## Retrieval results

The pilot samples 100 answerable questions from 160 development paragraphs (276 chunks, seed 42). The first three columns require the retrieved window to contain an annotated answer at its original offsets.

| Search | Span recall@1 | Span recall@3 | Span MRR@10 | Paragraph recall@5 | Paragraph MRR@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 88% | 97% | 0.929 | 100% | 0.941 |
| BGE | 85% | 99% | 0.921 | 100% | 0.943 |
| Hybrid | 88% | 100% | 0.938 | 100% | 0.953 |

The hybrid method recovered three more annotated spans than BM25 at rank three. The paired difference in span MRR@10 was +0.0097 (95% paragraph bootstrap interval −0.0202 to +0.0402). The interval includes zero. This pilot does not establish a reliable ranking advantage.

[Paragraph ranks](reports/ranks.json) · [Answer-window audit](reports/spans.json)

## Generation and verification

Each condition used the same six answerable questions. F1 and exact match include abstentions. The sample is too small to compare models reliably.

| Condition | Answered | Exact match | Token F1 | Mean tokens | p50 (s) | p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Closed book | 1/6 | 0.000 | 0.037 | 46.0 | 2.7 | 27.3 |
| BM25 | 2/6 | 0.167 | 0.181 | 396.5 | 33.4 | 40.7 |
| Dense | 1/6 | 0.000 | 0.013 | 392.7 | 12.0 | 15.9 |
| Hybrid | 3/6 | 0.167 | 0.306 | 392.2 | 18.2 | 36.6 |
| Hybrid + verifier | 0/6 | 0.000 | 0.000 | 392.2 | 13.6 | 21.1 |
| Verifier + routed retry | 0/6 | 0.000 | 0.000 | 811.5 | 18.6 | 34.9 |

**The strict pipeline rejected every answer.** The hybrid generator returned three nonempty answers. One matched the reference exactly but lacked a citation. Two placed the citation before the answer. The parser expected a trailing label. With zero valid labels, automated citation accuracy is undefined. A dense retry more than doubled mean token usage without recovering an accepted answer.

Measurements used a shared AMD EPYC 9V74 environment with a two-CPU quota, 8 GiB RAM and no GPU. Concurrent builds and validation tasks affected wall time. These p95 values describe only six observations. A compute price was unavailable, so cost is null in the [run summary](reports/summary.json). To estimate USD per request, set `cost_usd_per_hour` to the applicable hourly rate. For example, at a hypothetical $1 per hour, 18 seconds of compute costs $0.005.

### Context-bounded abstention

With the annotated paragraph supplied directly, the verifier abstained on all 12 questions, including all six answerable ones. Abstention precision was 0.50, recall was 1.00 and F1 was 0.667. **Answer coverage was zero.** The system failed to distinguish answerable from unanswerable inputs in this check.

## Limitations & Failure Analysis

The small candidate pool makes retrieval unusually easy. Exact copying can reject a correct paraphrase or accept irrelevant text. [The error audit](reports/failure_analysis.md) examines the three hybrid responses individually, distinguishes lexical support from semantic faithfulness and records a selected repair. No independent human review has been conducted. This project uses public data and independent study tools.
