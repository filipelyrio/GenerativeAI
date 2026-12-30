"""Local, single-worker QA service."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from threading import Lock

from fastapi import FastAPI, HTTPException
from fastapi import Response as FastAPIResponse
from pydantic import BaseModel, Field, field_validator

from .corpus import load, settings
from .pipeline import LocalModel, Router
from .retrieval import Encoder, Retriever


class Query(BaseModel):
    align_uncited: bool = False
    allow_leading_citation: bool = False
    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def valid(cls, value: str) -> str:
        if not value.strip() or "<|" in value:
            raise ValueError("Provide a plain-text question")
        return value.strip()


class HealthResponse(BaseModel):
    ready: bool


class PassageResponse(BaseModel):
    source: str
    title: str
    start: int
    end: int
    text: str


class AskResponse(BaseModel):
    answer: str
    citation: PassageResponse | None
    attempts: int
    tokens: int
    trace: list[str]
    diagnostics: list[str] = Field(default_factory=list)
    abstained: bool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    cfg = settings()
    chunks, _, _ = load(cfg)
    model = LocalModel(cfg.seed)
    app.state.router = Router(Retriever(chunks, Encoder()), model, cfg)
    try:
        yield
    finally:
        model.close()


app = FastAPI(title="Evidence QA", lifespan=lifespan)
lock = Lock()


@app.get("/health", response_model=HealthResponse)
def health(response: FastAPIResponse) -> HealthResponse:
    ready = hasattr(app.state, "router")
    if not ready:
        response.status_code = 503
    return HealthResponse(ready=ready)


@app.post("/ask", response_model=AskResponse)
def ask(query: Query) -> dict:
    router = getattr(app.state, "router", None)
    if router is None:
        raise HTTPException(503, "Service is still initializing")
    with lock:
        try:
            result = router.ask(
                query.question,
                align=query.align_uncited,
                allow_leading_citation=query.allow_leading_citation,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    return {**asdict(result), "abstained": not result.answer}
