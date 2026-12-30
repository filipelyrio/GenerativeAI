"""Three cooperating components with an explicit, bounded control loop."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .corpus import Passage, Settings
from .retrieval import Retriever

MODES = ("closed", "bm25", "dense", "hybrid", "verified", "full")
TRAILING_CITE = re.compile(r"\[(\d{1,3})\]\.?\s*$")
LEADING_CITE = re.compile(r"^\s*\[(\d{1,3})\](?:\s*[:\-–—]\s*|\s+)")


class Generator(Protocol):
    def generate(self, question: str, evidence: list[Passage]) -> tuple[str, int]: ...


class LocalModel:
    def __init__(
        self, seed: int, model_path: str | Path = "data/model.gguf", n_threads: int = 2
    ) -> None:
        from llama_cpp import Llama

        self.model = Llama(
            model_path=str(model_path),
            n_ctx=4096,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            seed=seed,
            verbose=False,
        )

    def close(self) -> None:
        close_fn = getattr(self.model, "close", None)
        if callable(close_fn):
            close_fn()

    def generate(self, question: str, evidence: list[Passage]) -> tuple[str, int]:
        context = "\n".join(f"[{i}] {p.text}" for i, p in enumerate(evidence, 1))
        task = (
            "Copy the shortest exact answer span from the passages and append its number "
            "in brackets, for example: Paris [1]. If unsupported output UNKNOWN."
            if evidence
            else "Answer from memory with a short phrase. If unsure output UNKNOWN."
        )
        prefix = f"<|im_start|>system\n{task} No explanation.<|im_end|>\n<|im_start|>user\n"
        user_body = f"{context}\nQuestion: {question}" if context else f"Question: {question}"
        suffix = "<|im_end|>\n<|im_start|>assistant\n"
        # Tokenize untrusted passage and question text without special-token parsing so
        # ChatML control sequences cannot be injected through corpus or query text.
        ids = (
            self.model.tokenize(prefix.encode(), add_bos=False, special=True)
            + self.model.tokenize(user_body.encode(), add_bos=False, special=False)
            + self.model.tokenize(suffix.encode(), add_bos=False, special=True)
        )
        if len(ids) > 4064:
            raise ValueError("Prompt exceeds context window. Reduce top_k or chunk_size.")
        self.model.reset()
        result = self.model(ids, max_tokens=32, temperature=0, stop=["<|im_end|>", "\n"])
        return result["choices"][0]["text"].strip(), result["usage"]["total_tokens"]


def parse(
    raw: str, evidence: list[Passage], *, allow_leading_citation: bool = False
) -> tuple[str, Passage | None]:
    match = TRAILING_CITE.search(raw)
    if match:
        index = int(match[1]) - 1
        answer = raw[: match.start()].strip().strip('"')
    elif allow_leading_citation and (lead := LEADING_CITE.match(raw)):
        index = int(lead[1]) - 1
        answer = raw[lead.end() :].strip().strip('"')
    else:
        index = -1
        answer = raw.strip().strip('"')
    if not answer or answer.upper().startswith("UNKNOWN"):
        return "", None
    return answer, evidence[index] if 0 <= index < len(evidence) else None


def diagnose_rejection(
    raw: str, answer: str, citation: Passage | None, *, allow_leading_citation: bool = False
) -> str:
    """Classify why a candidate response did not pass lexical verification."""
    if not answer:
        return "abstained"
    if citation is not None:
        return "unsupported_span"
    if TRAILING_CITE.search(raw):
        return "invalid_citation_index"
    if LEADING_CITE.match(raw):
        return "invalid_citation_index" if allow_leading_citation else "leading_citation"
    if "[" in raw or "]" in raw:
        return "malformed_citation"
    return "missing_citation"


class Verifier:
    @staticmethod
    def supported(answer: str, citation: Passage | None) -> bool:
        """Lexical guard only. A copied phrase can still answer the wrong question."""
        if not citation or not answer:
            return False
        span = answer.rstrip(".").strip()
        if not span:
            return False
        body = r"\s+".join(re.escape(part) for part in span.split())
        left = r"(?<!\w)" if re.match(r"\w", span[0]) else ""
        right = r"(?!\w)" if re.match(r"\w", span[-1]) else ""
        return bool(re.search(left + body + right, citation.text, re.IGNORECASE))


def align_uncited(raw: str, evidence: list[Passage]) -> Passage | None:
    """Resolve an unlabelled answer only when a single source contains the span."""
    if "[" in raw or "]" in raw:
        return None
    answer, _ = parse(raw, evidence)
    matches = [p for p in evidence if Verifier.supported(answer, p)]
    return matches[0] if len({p.source for p in matches}) == 1 else None


@dataclass
class Response:
    answer: str
    citation: Passage | None
    attempts: int
    tokens: int
    trace: list[str]
    diagnostics: list[str] = field(default_factory=list)


class Router:
    def __init__(self, retriever: Retriever, generator: Generator, cfg: Settings) -> None:
        self.retriever = retriever
        self.generator = generator
        self.cfg = cfg

    def ask(
        self,
        question: str,
        mode: str = "full",
        bounded: list[Passage] | None = None,
        *,
        align: bool = False,
        allow_leading_citation: bool = False,
    ) -> Response:
        if mode not in MODES:
            raise ValueError(mode)
        method = "hybrid" if mode in ("full", "verified") else mode
        trace: list[str] = []
        diagnostics: list[str] = []
        tokens = 0
        attempts = 0
        seen: set[int] = set()
        for _ in range(2 if mode == "full" else 1):
            if bounded is not None:
                evidence = bounded[: self.cfg.top_k]
                trace.append("given_context")
            elif method == "closed":
                evidence = []
                trace.append("closed")
            else:
                ranked = self.retriever.rank(question, method)
                selection = [i for i in ranked if i not in seen][: self.cfg.top_k]
                seen.update(selection)
                evidence = [self.retriever.chunks[i] for i in selection]
                trace.append(method)
            if method != "closed" and not evidence:
                diagnostics.append("no_evidence")
                break
            attempts += 1
            raw, usage = self.generator.generate(question, evidence)
            tokens += usage
            answer, cite = parse(raw, evidence, allow_leading_citation=allow_leading_citation)
            if align and answer and cite is None:
                cite = align_uncited(raw, evidence)
                if cite:
                    trace.append("unique_span_alignment")
            if mode not in ("verified", "full") or Verifier.supported(answer, cite):
                return Response(answer, cite, attempts, tokens, trace, diagnostics)
            trace.append("unsupported")
            diagnostics.append(
                diagnose_rejection(raw, answer, cite, allow_leading_citation=allow_leading_citation)
            )
            if bounded is not None:
                break
            method = "dense"
        return Response("", None, attempts, tokens, trace, diagnostics)
