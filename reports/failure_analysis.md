# Failure analysis

## A paragraph hit can conceal a missing answer

For question `5725ca4389a1e219009abeb6`, BM25 first found the annotated paragraph at position three. The first complete annotated span came at position four, outside the generator's three windows. Fusion placed that span second. [Paragraph ranks](ranks.json) and [span ranks](spans.json) make this distinction inspectable.

## The verifier rejects useful content

The hybrid pilot returned three nonempty responses out of six answerable questions. I inspected each response against its annotated paragraph. The audit below is a single AI-assisted reading of the source, not a blinded human assessment. In each case the first hybrid window contained an annotated answer. Treat these observations as a diagnosis of the output format.

| Question ID | Evidence assessment | Why the strict pipeline rejected it |
| --- | --- | --- |
| 5725b7f389a1e219009abd60 | The source explicitly names both legislative bodies. The answer matches a reference exactly. | The model omitted the passage number. |
| 57096f37200fba1400367fe9 | The source explicitly denies control over picture quality. The answer paraphrases that statement. | A leading reference falls outside the required trailing format. The paraphrase also fails exact-span verification. |
| 56e1aba0e3433e1400423098 | The source describes manipulation of symbols on tape. The model includes the requested fact inside a longer definition. | The reference precedes the response. Extra words also depress token F1. |

All three responses are consistent with the annotated paragraph in this limited review. Two leading references point to the correct paragraph (2/2), while none of the three satisfy the requested citation format. These post hoc counts use different criteria from the automated score. They do not estimate general faithfulness. A strict parser with no accepted citations has undefined citation accuracy.

## Reproduced repair

The opt-in alignment check resolved the first question to `European_Union_law`, source `9.0`, character interval [0, 674). The real-model smoke test recorded one attempt, 457 total tokens and the trace `hybrid → unique_span_alignment`. It returned the two legislative bodies with their supporting passage. This was a selected example used during development. No benchmark scores include the repair.

## Next experiments

1. Separate missing labels, malformed labels, paraphrases and contradictory claims in the trace before applying the verifier. A second retrieval is wasteful when only formatting failed.
2. Compare a constrained answer schema with a parser accepting both leading and trailing labels. Freeze the policy before testing on fresh articles.
3. Measure answer coverage at matched error rates. Add independent reviewers for evidence support and report disagreements. Repeat latency tests without concurrent builds, using warm-up requests and randomized condition order.
