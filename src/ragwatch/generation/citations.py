"""Citation markers, deterministic answer checks and the extractive fallback."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ragwatch.corpus.chunk import Chunk

REFUSAL = "Not covered by the provided provisions."
_MARKER = re.compile(r"\[(\d{1,2})\]")
_NON_LETTERS = re.compile(r"[^a-z ]+")


@dataclass(frozen=True)
class Citation:
    n: int
    ref: str
    chunk_id: str
    url: str


@dataclass(frozen=True)
class AnswerChecks:
    citation_valid: bool  # every marker points at a provided block
    has_citation: bool
    refusal: bool
    invalid_markers: tuple[int, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "citation_valid": self.citation_valid,
            "has_citation": self.has_citation,
            "refusal": self.refusal,
            "invalid_markers": list(self.invalid_markers),
        }


def cited_markers(answer: str) -> list[int]:
    return list(dict.fromkeys(int(m) for m in _MARKER.findall(answer)))


def is_refusal(answer: str) -> bool:
    normalized = " ".join(_NON_LETTERS.sub(" ", answer.lower()).split())
    return normalized.startswith("not covered by the provided provisions")


def check_answer(answer: str, n_blocks: int) -> AnswerChecks:
    markers = cited_markers(answer)
    invalid = tuple(m for m in markers if not 1 <= m <= n_blocks)
    return AnswerChecks(
        citation_valid=not invalid,
        has_citation=bool(markers),
        refusal=is_refusal(answer),
        invalid_markers=invalid,
    )


def map_citations(answer: str, chunks: Sequence[Chunk]) -> list[Citation]:
    return [
        Citation(marker, chunks[marker - 1].ref, chunks[marker - 1].id, chunks[marker - 1].url)
        for marker in cited_markers(answer)
        if 1 <= marker <= len(chunks)
    ]


def extractive_answer(chunks: Sequence[Chunk], max_blocks: int = 3, max_chars: int = 400) -> str:
    """Fallback when no generated answer is usable: quote the top passages with citations."""
    lines = ["No generated answer is available. The most relevant provisions are:"]
    for i, chunk in enumerate(chunks[:max_blocks], start=1):
        text = " ".join(chunk.text.split())
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " …"
        lines.append(f"[{i}] {chunk.ref}: {text}")
    return "\n".join(lines)
