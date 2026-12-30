# Pilot protocol

## Sampling and controls

Use the SQuAD 2.0 development file as a small diagnostic corpus. With Python 3.12 and seed 42, sample 160 paragraphs uniformly without replacement, then sample 100 answerable questions from those paragraphs. The generation pilot uses the first six questions in that randomized order. A separate context-bounded check adds six randomly sampled impossible questions. No fitting or hyperparameter selection is performed on these questions.

Paragraph IDs are zero-based article and paragraph positions in the pinned JSON file. Passage boundaries are half-open character offsets into the original context. Split into 128 BGE WordPiece tokens with 24 tokens of overlap. The generator uses a different tokenizer. Passage labels and metadata are excluded from ranking.

## Retrieval

- BM25Okapi uses case-folded word tokens and keeps up to 50 positive scores.
- BGE uses the retrieval query prefix, normalized CLS vectors and exact FAISS inner-product search.
- Reciprocal rank fusion sums 1/(60 + rank) across the two lists. Ties use the ascending passage index.

Recall@k is the fraction of queries for which a chunk of the annotated paragraph occurs at rank k or earlier. MRR@10 averages the reciprocal of the first such rank, with zero for misses. A paragraph hit may exclude the actual answer span. Other valid sources may lack annotations. Ranks are measured on chunks without collapsing duplicate paragraphs.

## Answer generation

Qwen2.5-1.5B-Instruct Q4_K_M uses greedy decoding and up to 32 generated tokens. Each retrieval condition provides up to three passages. Closed-book prompting asks for an answer from memory. All retrieval conditions share the same extraction prompt. The verifier requires a valid passage index and a case-insensitive occurrence of the answer with word boundaries, allowing a final period. The full router can make one extra generation attempt over fresh dense results after a rejection. Its total evidence budget can therefore double.

Exact match and token F1 take the best match over the annotated answers after lowercasing, stripping ASCII punctuation and removing English articles. Empty answers count toward the answerable denominator. Citation source accuracy uses only valid citations and checks the annotated paragraph ID. Span support uses all nonempty answers, counting missing evidence as unsupported. The latter is mechanically enforced for accepted verified answers.

For the bounded task, skip retrieval and provide up to three chunks from the annotated paragraph only. Count abstention as a positive prediction. Measure precision, recall, F1 and coverage separately. This protocol does not assume an impossible question is unanswerable elsewhere.

## Audit and resource accounting

Run `.venv/bin/python scripts/review.py` after evaluation to create a local worksheet. For each citation, assess whether the cited passage supports the answer **to this question**, including qualifiers, dates and units. Mark 1 for support, 0 for contradiction or missing evidence, and document ambiguity separately. Report support among reviewed citations and the number reviewed. Keep the worksheet local. A second reviewer should assess disagreements before any formal study.

Latency covers retrieval and all attempted generations for one request. Loading and indexing are excluded. Timings are sequential wall-clock observations, including scheduling delays. The configurable compute estimate multiplies elapsed hours by a user-supplied USD hourly rate. A zero rate yields null. It excludes idle capacity, storage and network charges.

## Answer-window sensitivity check

After seeing ceiling effects for paragraph recall, we added a stricter post hoc diagnostic. A hit requires the correct paragraph and an entire annotated character range within the retrieved window. This is stricter than a text match elsewhere in the paragraph. The same 100 questions contribute to both methods. For the paired MRR difference, resample the 79 question-bearing paragraphs with replacement 5,000 times, retaining all sampled questions in each cluster and weighting queries equally. The reported interval uses the 2.5th and 97.5th percentiles. It conditions on this particular corpus and cannot capture variation across corpora or model revisions.
