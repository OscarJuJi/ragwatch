"""Build a stratified, filtered synthetic retrieval suite from pinned chunks."""

from __future__ import annotations

import logging
import random
import re
import string
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ragwatch.corpus.chunk import Chunk
from ragwatch.generation.providers.base import Completed, GenerationLimits, ProviderError
from ragwatch.generation.providers.ollama import OllamaProvider
from ragwatch.index.embed import Embedder

log = logging.getLogger(__name__)

_WORDS = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)?")
_WEIGHTS = {"article": 0.70, "annex": 0.15, "recital": 0.15}
_REFERENCE_ANNEXES = {"AI Act Annex I", "AI Act Annex X"}
# An article, annex or recital number, e.g. "Article 5", "Art. 5(1)", "Annex III", "recital 47".
_REFERENCE = re.compile(
    r"\b(?:art(?:icle)?s?\.?|annex(?:es)?|recitals?)\s*(?:\d|[ivx]+\b)", re.IGNORECASE
)


class SynthesisError(RuntimeError):
    """A writer reply was unusable, or the suite could not be filled from the candidates."""


class QuestionWriter(Protocol):
    """Both methods raise SynthesisError for an incomplete or failed model reply."""

    def generate(self, chunk: Chunk) -> str: ...

    def verify(self, chunk: Chunk, question: str) -> bool: ...


@dataclass(frozen=True)
class SynthesisResult:
    rows: list[dict]
    attempts: dict[str, int]
    rejections: dict[str, int]


def _words(text: str) -> list[str]:
    return _WORDS.findall(text.casefold())


def lexical_check(question: str, passage: str) -> str | None:
    """Return a rejection reason for malformed output, a reference number, copying or overlap."""
    words = _words(question)
    if not 8 <= len(words) <= 40 or not question.rstrip().endswith("?"):
        return "format"
    if _REFERENCE.search(question):
        return "reference"  # the generation prompt forbids article, annex and recital numbers
    source = _words(passage)
    fivegrams = {tuple(source[i : i + 5]) for i in range(len(source) - 4)}
    if any(tuple(words[i : i + 5]) in fivegrams for i in range(len(words) - 4)):
        return "copied_fivegram"
    union = set(words) | set(source)
    if len(set(words) & set(source)) / len(union) >= 0.4:
        return "word_jaccard"
    return None


def _quotas(count: int) -> dict[str, int]:
    if count <= 0:
        raise ValueError("count must be positive")
    quotas = {kind: int(count * share) for kind, share in _WEIGHTS.items()}
    remainder = count - sum(quotas.values())
    order = sorted(_WEIGHTS, key=lambda kind: count * _WEIGHTS[kind] - quotas[kind], reverse=True)
    for kind in order[:remainder]:
        quotas[kind] += 1
    return quotas


class OllamaQuestionWriter:
    """Generate and independently verify a question with two Ollama prompts."""

    def __init__(self, base_url: str, model: str, *, keep_alive: str = "30m"):
        self.provider = OllamaProvider(base_url, model, temperature=0.0, keep_alive=keep_alive)

    def _ask(self, system: str, user: str, max_tokens: int) -> str:
        result = None
        limits = GenerationLimits(max_tokens, 60.0, 120.0)
        try:
            for event in self.provider.stream(system, user, limits):
                if isinstance(event, Completed):
                    result = event.result
        except ProviderError as exc:
            raise SynthesisError(f"question generation failed: {exc}") from exc
        if result is None or result.finish_reason != "stop" or result.prompt_truncated:
            raise SynthesisError("question generation ended without a complete response")
        return result.text.strip()

    def generate(self, chunk: Chunk, avoid: Sequence[str] = ()) -> str:
        """`avoid` lists questions already written for this chunk; the new one must ask about
        another point. At temperature 0, a chunk revisited with the same list would get the
        same question again."""
        system = (
            "Write exactly one realistic English compliance question whose answer is in the "
            "provided EU legal excerpt. Do not quote five consecutive words from it. "
            "Do not mention article, annex or recital numbers. Output only the question."
        )
        user = f"Reference: {chunk.ref}\nExcerpt:\n{chunk.text}"
        if avoid:
            listed = "\n".join(f"- {question}" for question in avoid)
            user += (
                "\n\nAsk about a different point of the excerpt than each of these questions:\n"
                f"{listed}"
            )
        return self._ask(system, user, 128).strip(' "“”')

    def verify(self, chunk: Chunk, question: str) -> bool:
        system = (
            "Check whether the provided excerpt alone gives a direct answer to the question. "
            "A mere mention of the topic or title of another regulation is insufficient. "
            "If the question asks whether an activity is legally permitted, a passage that only "
            "classifies or describes the activity is insufficient. "
            "Use no outside knowledge. Reply with only YES or NO."
        )
        user = f"Excerpt:\n{chunk.text}\n\nQuestion: {question}"
        # Accept "YES" in any case, with surrounding whitespace or trailing punctuation.
        verdict = self._ask(system, user, 16).rstrip(string.punctuation + string.whitespace)
        return verdict.casefold() == "yes"


def synthesize(
    chunks: Sequence[Chunk],
    writer: QuestionWriter,
    embedder: Embedder,
    *,
    count: int = 100,
    seed: int = 20260930,
    max_attempts_per_item: int = 8,
) -> SynthesisResult:
    """Select one-provision chunks and apply answerability and diversity filters."""
    quotas = _quotas(count)
    if max_attempts_per_item <= 0:
        raise ValueError("max_attempts_per_item must be positive")
    rng = random.Random(seed)
    rows: list[dict] = []
    accepted: Counter[str] = Counter()
    accepted_vectors: list[np.ndarray] = []
    attempts: Counter[str] = Counter()
    rejections: Counter[str] = Counter()
    for kind, quota in quotas.items():
        candidates = sorted(
            (
                chunk
                for chunk in chunks
                if chunk.kind == kind
                and len(chunk.provisions) == 1
                and chunk.article not in _REFERENCE_ANNEXES
            ),
            key=lambda chunk: chunk.id,
        )
        rng.shuffle(candidates)
        for chunk in candidates[: max(quota * max_attempts_per_item, quota)]:
            if attempts[kind] >= quota * max_attempts_per_item or accepted[kind] >= quota:
                break
            attempts[kind] += 1
            try:
                question = writer.generate(chunk).strip()
                reason = lexical_check(question, chunk.text)
                if reason is None and not writer.verify(chunk, question):
                    reason = "unanswerable"
            except SynthesisError as exc:
                log.warning("skipping %s after a failed reply: %s", chunk.id, exc)
                reason = "failed_reply"
            if reason is not None:
                rejections[reason] += 1
                continue
            vector = embedder.embed_query(question)
            if any(float(np.dot(vector, previous)) >= 0.92 for previous in accepted_vectors):
                rejections["semantic_duplicate"] += 1
                continue
            accepted_vectors.append(vector)
            accepted[kind] += 1
            rows.append(
                {
                    "id": f"synthetic-{len(rows) + 1:03d}",
                    "question": question,
                    "relevant_provisions": [chunk.provisions[0]],
                    "should_refuse": False,
                    "source_chunk_id": chunk.id,
                }
            )
        actual = accepted[kind]
        if actual != quota:
            raise SynthesisError(
                f"{kind}: generated {actual}/{quota} questions after {attempts[kind]} attempts; "
                f"rejections={dict(rejections)}"
            )
    return SynthesisResult(rows, dict(attempts), dict(rejections))
