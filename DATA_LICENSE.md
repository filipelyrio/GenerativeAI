# Data and model provenance

The repository contains code, aggregate measurements and question identifiers. The downloader verifies SHA-256 digests and places third-party files in the ignored data directory.

- [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/), Rajpurkar, Jia and Liang (2018), [Know What You Don't Know](https://aclanthology.org/P18-2124/). The dataset includes Wikipedia passages and is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The pipeline samples paragraphs, creates overlapping token windows and preserves source offsets. Retain attribution, indicate changes and apply the same licence when distributing adaptations. The API returns original excerpts from this dataset.
- [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), Beijing Academy of Artificial Intelligence, MIT. The ONNX model and tokenizer are used for retrieval.
- [Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), Qwen Team, Apache 2.0. Local inference uses the Q4_K_M quantization.

See [the manifest](scripts/download.py) for exact model revisions. Weights, indexes and raw answers are excluded from Git.
