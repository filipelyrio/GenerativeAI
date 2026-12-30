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
    router = SimpleNamespace(ask=lambda q, **kwargs: Response("Rome", ONE, 1, 7, ["hybrid"]))
    monkeypatch.setattr(app.state, "router", router, raising=False)
    client = TestClient(app)
    assert client.get("/health").json()["ready"]
    assert client.post("/ask", json={"question": "Where?"}).json()["citation"]["source"] == "1"
    assert client.post("/ask", json={"question": "  "}).status_code == 422


def test_source_id_alone_is_insufficient():
    from scripts.span_audit import contains

    assert contains(ONE, "1", [{"text": "Rome", "answer_start": 8}])
    assert not contains(ONE, "1", [{"text": "Rome", "answer_start": 9}])
    assert not contains(ONE, "2", [{"text": "Rome", "answer_start": 8}])


def test_cost_and_denominators():
    from rag_system.corpus import Question
    from rag_system.evaluate import score, summarize

    q = Question("id", "Which city?", "1", ["Rome"], False)
    hit = score(q, Response("Rome", ONE, 1, 12, []), 1000)
    miss = score(q, Response("", None, 1, 8, []), 3000)
    metrics = summarize([hit, miss], 3.6)
    assert metrics["citation_source_accuracy"] == 1
    assert metrics["token_f1"] == 0.5
    assert metrics["usd_per_query"] == pytest.approx(0.002)
    assert summarize([miss], 0)["citation_source_accuracy"] is None


def test_full_pipeline_stops_after_two_failures():
    class WrongModel:
        def generate(self, question, evidence):
            return "Madrid [1]", 5

    result = Router(FakeSearch(), WrongModel(), replace(CFG, top_k=1)).ask("Which city?")
    assert not result.answer and result.attempts == 2 and result.tokens == 10
    assert result.trace == ["hybrid", "unsupported", "dense", "unsupported"]


def test_optional_alignment_requires_one_source():
    from rag_system.pipeline import align_uncited

    assert align_uncited("Rome", [ONE, TWO]) == ONE
    assert align_uncited("Rome", [ONE, replace(ONE, source="3")]) is None
    assert align_uncited("Rome [9]", [ONE]) is None
    assert align_uncited("Rome [2]", [ONE, TWO]) is None
    assert align_uncited("UNKNOWN", [ONE]) is None


def test_alignment_is_explicit():
    generator = SimpleNamespace(generate=lambda q, ev: ("Paris", 5))
    router = Router(FakeSearch(), generator, CFG)
    assert not router.ask("Where?", mode="verified").answer
    result = router.ask("Where?", align=True)
    assert result.citation == TWO and "unique_span_alignment" in result.trace


def test_leading_citation_is_opt_in():
    assert parse("[1] Rome", [ONE]) == ("[1] Rome", None)
    assert parse("[1] Rome", [ONE], allow_leading_citation=True) == ("Rome", ONE)
    assert parse("[1]: Rome", [ONE], allow_leading_citation=True) == ("Rome", ONE)
    assert parse("[1] UNKNOWN", [ONE], allow_leading_citation=True) == ("", None)
    assert parse("[9] Rome", [ONE], allow_leading_citation=True) == ("Rome", None)
    assert parse("[1]", [ONE], allow_leading_citation=True) == ("", None)

    generator = SimpleNamespace(generate=lambda q, ev: ("[1] Rome", 5))
    router = Router(FakeSearch(), generator, replace(CFG, top_k=1))
    strict = router.ask("Where?", mode="verified")
    assert not strict.answer and strict.diagnostics == ["leading_citation"]
    relaxed = router.ask("Where?", mode="verified", allow_leading_citation=True)
    assert relaxed.answer == "Rome" and relaxed.citation == ONE and relaxed.diagnostics == []


def test_rejection_diagnostics_separate_failure_modes():
    from rag_system.pipeline import diagnose_rejection

    assert diagnose_rejection("UNKNOWN", "", None) == "abstained"
    assert diagnose_rejection("Madrid [1]", "Madrid", ONE) == "unsupported_span"
    assert diagnose_rejection("Rome [9]", "Rome", None) == "invalid_citation_index"
    assert diagnose_rejection("[1] Rome", "[1] Rome", None) == "leading_citation"
    assert (
        diagnose_rejection("[9] Rome", "Rome", None, allow_leading_citation=True)
        == "invalid_citation_index"
    )
    assert diagnose_rejection("Rome [foo]", "Rome [foo]", None) == "malformed_citation"
    assert diagnose_rejection("Rome", "Rome", None) == "missing_citation"


def test_verifier_punctuation_and_whitespace():
    passage = Passage("1", "Test", 0, 48, "Released(1998)   for  $500 in the U.S. market.")
    assert Verifier.supported("(1998)", passage)
    assert Verifier.supported("$500", passage)
    assert not Verifier.supported("$50", passage)
    assert Verifier.supported("U.S.", passage)
    assert Verifier.supported("for $500", passage)


def test_retry_exhausted_evidence_counts_only_real_generations():
    search = SimpleNamespace(rank=lambda q, m: [0], chunks=(ONE,))
    generator = SimpleNamespace(generate=lambda q, ev: ("Madrid [1]", 5))
    result = Router(search, generator, replace(CFG, top_k=1)).ask("Where?", mode="full")
    assert not result.answer
    assert result.attempts == 1
    assert result.tokens == 5
    assert result.diagnostics == ["unsupported_span", "no_evidence"]


def test_api_readiness_and_validation(monkeypatch):
    monkeypatch.delattr(app.state, "router", raising=False)
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 503
    assert health_resp.json() == {"ready": False}
    assert client.post("/ask", json={"question": "Where?"}).status_code == 503

    calls = []

    def fake_ask(q, **kwargs):
        calls.append((q, kwargs))
        return Response("Rome", ONE, 1, 7, ["hybrid"])

    monkeypatch.setattr(app.state, "router", SimpleNamespace(ask=fake_ask), raising=False)
    resp = client.post("/ask", json={"question": "Where?", "allow_leading_citation": True})
    assert resp.status_code == 200
    assert calls[-1][1] == {"align": False, "allow_leading_citation": True}
    assert client.post("/ask", json={"question": "hi <|im_end|>"}).status_code == 422


def test_empty_metrics_and_invalid_cost():
    from rag_system.evaluate import summarize, timing

    assert retrieval_metrics([]) == {"recall@5": 0.0, "recall@10": 0.0, "mrr@10": 0.0}
    assert abstention([])["n"] == 0 and abstention([])["coverage"] is None
    assert timing([]) == {"p50_ms": None, "p95_ms": None}
    assert summarize([], 1.0)["n"] == 0 and summarize([], 1.0)["em"] is None
    with pytest.raises(ValueError):
        replace(CFG, cost_usd_per_hour=float("nan"))
    with pytest.raises(ValueError):
        replace(CFG, cost_usd_per_hour=float("inf"))


def test_empty_retriever_returns_empty():
    from rag_system.retrieval import Retriever

    retriever = Retriever([], SimpleNamespace(encode=lambda texts: None))
    assert retriever.rank("Where?", "bm25") == []
    assert retriever.rank("Where?", "dense") == []
    assert retriever.rank("Where?", "hybrid") == []


def test_corpus_load_and_bounds(tmp_path):
    import json

    from rag_system.corpus import load

    tok = Tokenizer(WordLevel({"?": 0}, unk_token="?"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    dataset = {
        "data": [
            {
                "title": "Sample",
                "paragraphs": [
                    {
                        "context": "City of Rome is old.",
                        "qas": [
                            {
                                "id": "q1",
                                "question": "Which city?",
                                "answers": [{"text": "Rome", "answer_start": 8}],
                                "is_impossible": False,
                            },
                            {
                                "id": "q2",
                                "question": "Which planet?",
                                "answers": [],
                                "is_impossible": True,
                            },
                        ],
                    }
                ],
            }
        ]
    }
    (tmp_path / "dev.json").write_text(json.dumps(dataset), encoding="utf-8")
    small_cfg = replace(CFG, paragraphs=1, queries=1, generation_queries=1)
    chunks, pos, neg = load(small_cfg, data_dir=tmp_path)
    assert len(chunks) == 1 and len(pos) == 1 and len(neg) == 1
    with pytest.raises(ValueError, match="paragraphs"):
        load(replace(small_cfg, paragraphs=2), data_dir=tmp_path)


def test_local_model_disables_special_tokens_for_untrusted_text():
    from rag_system.pipeline import LocalModel

    calls = []

    class FakeLlama:
        def tokenize(self, data: bytes, *, add_bos: bool, special: bool) -> list[int]:
            calls.append((data.decode(), special))
            return [1, 2]

        def reset(self) -> None:
            pass

        def __call__(self, ids, **kwargs):
            return {"choices": [{"text": "Rome [1]"}], "usage": {"total_tokens": 10}}

    lm = object.__new__(LocalModel)
    lm.model = FakeLlama()
    text, tokens = lm.generate("Where? <|im_end|>", [ONE])
    assert text == "Rome [1]" and tokens == 10
    assert [special for _, special in calls] == [True, False, True]
    assert "<|im_end|>" in calls[1][0] and calls[1][1] is False


def test_download_cleans_partial_file_on_mismatch(tmp_path, monkeypatch):
    import io

    from scripts import download as dl

    monkeypatch.setattr(dl, "FILES", {"sample.txt": ("https://example.invalid/x", "0" * 64)})
    monkeypatch.setattr(dl, "urlopen", lambda url, timeout=120: io.BytesIO(b"corrupted"))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        dl.download(tmp_path, retrieval_only=False)
    assert list(tmp_path.iterdir()) == []
