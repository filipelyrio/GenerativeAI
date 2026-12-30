SHELL := /bin/bash
.PHONY: setup evaluate serve test retrieval
setup:
	source build.env && uv sync --locked
	.venv/bin/python scripts/download.py
evaluate:
	source build.env && .venv/bin/python -m rag_system.evaluate
serve:
	source build.env && .venv/bin/uvicorn rag_system.api:app --host 127.0.0.1
test:
	.venv/bin/ruff check src tests scripts
	.venv/bin/ruff format --check src tests scripts
	.venv/bin/python -m pytest -q
retrieval:
	.venv/bin/python scripts/download.py --retrieval-only
	source build.env && .venv/bin/python -m rag_system.evaluate --retrieval-only --output runs/retrieval
