from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from rag_system.api import app
from rag_system.corpus import Passage, settings, split
from rag_system.metrics import abstention, overlap, retrieval_metrics, source_rank
from rag_system.pipeline import Response, Router, Verifier, parse
from rag_system.retrieval import fuse

CFG = settings()
ONE = Passage("1", "Test", 0, 12, "City of Rome")
TWO = Passage("2", "Test", 0, 13, "City of Paris")


def test_chunks_preserve_offsets_and_overlap():
    t = Tokenizer(WordLevel({"?": 0}, unk_token="?"))
    t.pre_tokenizer = Whitespace()
    chunks = split(
        "x", "Example", "one two three four five", t, replace(CFG, chunk_size=3, overlap=1)
    )
    assert [(c.start, c.end, c.text) for c in chunks] == [
        (0, 13, "one two three"),
        (8, 23, "three four five"),
    ]


def test_invalid_overlap():
    with pytest.raises(ValueError):
        replace(CFG, overlap=CFG.chunk_size)


def test_rrf():
    assert fuse([0, 1], [2, 1]) == [1, 0, 2]
    assert fuse([], []) == []


def test_ranks():
    assert source_rank([ONE, TWO], [1, 0], "1") == 2
    assert source_rank([ONE], [], "1") is None
    assert retrieval_metrics([1, None]) == {"recall@5": 0.5, "recall@10": 0.5, "mrr@10": 0.5}


@pytest.mark.parametrize("text", ["Paris [0]", "Paris [2]", "Paris", "UNKNOWN", "[1]"])
def test_invalid_citations(text):
    assert not Verifier.supported(*parse(text, [ONE]))


def test_verifier():
    assert Verifier.supported(*parse("Rome [1]", [ONE]))
    assert not Verifier.supported("Rom", ONE)
    assert not Verifier.supported("Paris", ONE)


class FakeSearch:
    chunks = (ONE, TWO)

    def rank(self, question, method):
        return [0, 1]


class FakeModel:
    def generate(self, question, evidence):
        return "Paris [1]", 7


def test_retry_uses_fresh_passage():
    router = Router(FakeSearch(), FakeModel(), replace(CFG, top_k=1))
    assert router.ask("Where?", "verified").answer == ""
    assert router.ask("Where?", "hybrid").citation == ONE
    reply = router.ask("Where?")
    assert reply.citation == TWO and reply.tokens == 14 and reply.attempts == 2
    assert not router.ask("Where?", bounded=[ONE]).answer


def test_no_evidence_abstains():
    search = SimpleNamespace(rank=lambda q, m: [], chunks=[])
    assert not Router(search, FakeModel(), CFG).ask("Where?").answer


def test_qa_metrics():
    assert overlap("The City!", ["city", "Rome"]) == (1, 1.0)
    assert overlap("two words", ["two"]) == (0, pytest.approx(2 / 3))
    assert (
        abstention([{"impossible": True, "answer": ""}, {"impossible": False, "answer": "x"}])["f1"]
        == 1
    )


def test_api(monkeypatch):
    router = SimpleNamespace(ask=lambda q: Response("Rome", ONE, 1, 7, ["hybrid"]))
    monkeypatch.setattr(app.state, "router", router, raising=False)
    client = TestClient(app)
    assert client.get("/health").json()["ready"]
    assert client.post("/ask", json={"question": "Where?"}).json()["citation"]["source"] == "1"
    assert client.post("/ask", json={"question": "  "}).status_code == 422
