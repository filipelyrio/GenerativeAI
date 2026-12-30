"""Local, single-worker QA service."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from .corpus import load, settings
from .pipeline import LocalModel, Router
from .retrieval import Encoder, Retriever


class Query(BaseModel):
    align_uncited: bool = False
    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def valid(cls, value: str) -> str:
        if not value.strip() or "<|" in value:
            raise ValueError("Provide a plain-text question")
        return value.strip()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    cfg = settings()
    chunks, _, _ = load(cfg)
    app.state.router = Router(Retriever(chunks, Encoder()), LocalModel(cfg.seed), cfg)
    yield


app = FastAPI(title="Evidence QA", lifespan=lifespan)
lock = Lock()


@app.get("/health")
def health() -> dict:
    return {"ready": hasattr(app.state, "router")}


@app.post("/ask")
def ask(query: Query) -> dict:
    with lock:
        try:
            result = app.state.router.ask(query.question, align=query.align_uncited)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    return {**asdict(result), "abstained": not result.answer}
