"""Three cooperating components with an explicit, bounded control loop."""

import re
from dataclasses import dataclass
from typing import Protocol

from .corpus import Passage, Settings
from .retrieval import Retriever

MODES = ("closed", "bm25", "dense", "hybrid", "verified", "full")


class Generator(Protocol):
    def generate(self, question: str, evidence: list[Passage]) -> tuple[str, int]: ...


class LocalModel:
    def __init__(self, seed: int) -> None:
        from llama_cpp import Llama

        self.model = Llama(
            model_path="data/model.gguf",
            n_ctx=4096,
            n_threads=2,
            n_threads_batch=2,
            seed=seed,
            verbose=False,
        )

    def generate(self, question: str, evidence: list[Passage]) -> tuple[str, int]:
        context = "\n".join(f"[{i}] {p.text}" for i, p in enumerate(evidence, 1))
        task = (
            "Copy the shortest exact answer span from the passages and append its number "
            "in brackets, for example: Paris [1]. If unsupported output UNKNOWN."
            if evidence
            else "Answer from memory with a short phrase. If unsure output UNKNOWN."
        )
        prompt = (
            f"<|im_start|>system\n{task} No explanation.<|im_end|>\n"
            f"<|im_start|>user\n{context}\nQuestion: {question}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        ids = self.model.tokenize(prompt.encode(), add_bos=False, special=True)
        if len(ids) > 4064:
            raise ValueError("Prompt exceeds context window. Reduce top_k or chunk_size.")
        self.model.reset()
        result = self.model(ids, max_tokens=32, temperature=0, stop=["<|im_end|>", "\n"])
        return result["choices"][0]["text"].strip(), result["usage"]["total_tokens"]


def parse(raw: str, evidence: list[Passage]) -> tuple[str, Passage | None]:
    match = re.search(r"\[(\d{1,3})\]\.?\s*$", raw)
    index = int(match[1]) - 1 if match else -1
    answer = (raw[: match.start()] if match else raw).strip().strip('"')
    if not answer or answer.upper().startswith("UNKNOWN"):
        return "", None
    return answer, evidence[index] if 0 <= index < len(evidence) else None


class Verifier:
    @staticmethod
    def supported(answer: str, citation: Passage | None) -> bool:
        """Lexical guard only. A copied phrase can still answer the wrong question."""
        if not citation or not answer:
            return False
        span = answer.rstrip(".").strip()
        return bool(
            span
            and re.search(r"(?<!\w)" + re.escape(span) + r"(?!\w)", citation.text, re.IGNORECASE)
        )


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
    ) -> Response:
        if mode not in MODES:
            raise ValueError(mode)
        method = "hybrid" if mode in ("full", "verified") else mode
        trace = []
        tokens = 0
        seen: set[int] = set()
        for attempt in range(1, 3 if mode == "full" else 2):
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
                break
            raw, usage = self.generator.generate(question, evidence)
            tokens += usage
            answer, cite = parse(raw, evidence)
            if align and answer and cite is None:
                cite = align_uncited(raw, evidence)
                if cite:
                    trace.append("unique_span_alignment")
            if mode not in ("verified", "full") or Verifier.supported(answer, cite):
                return Response(answer, cite, attempt, tokens, trace)
            trace.append("unsupported")
            if bounded is not None:
                break
            method = "dense"
        return Response("", None, attempt, tokens, trace)
