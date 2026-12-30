# Evaluation-driven retrieval for question answering

**Study / Research Exploration · Design stage**

Does checking a generated answer against its sources improve citation accuracy enough to justify the extra latency? This repository documents a planned experiment. Implementation and measurements are pending.

## Data and scope

Use [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar, Jia and Liang under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Preserve paragraph IDs when splitting text into passages. Document changes and retain attribution and share-alike terms for adapted data.

A question marked unanswerable in one paragraph may have an answer elsewhere. Evaluate abstention against the supplied paragraph separately from retrieval over the full collection.

## Experimental plan

| Comparison | What it tests |
| --- | --- |
| Generator alone vs. BM25 retrieval | Whether lexical search improves answer quality |
| BM25 vs. dense vs. reciprocal rank fusion | Whether the two rankings recover complementary evidence |
| Hybrid retrieval with and without verification | Whether checking claims improves citation accuracy |
| Verification with and without routing | Whether a bounded retry recovers enough answers to justify its cost |

Keep the generator and decoding settings fixed. Tune on a training subset split by article and reserve the development set for final evaluation. Report recall@5, MRR@10, token F1, citation accuracy, abstention coverage, p95 latency and estimated cost per query. Audit a sample of claims manually, including rejected answers.

**Results** — [TBD after running eval]

## Planned layout

- `src/rag_system/` — ingestion, retrieval, agent coordination and API
- `configs/` — reproducible experiment settings
- `tests/` — ranking, citation and abstention checks
- `reports/` — measurements and failure analysis

The [GCP infrastructure study](https://github.com/filipelyrio/cloud-engineer-portfolio) is a separate reference for future deployment work.
