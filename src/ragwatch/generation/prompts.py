"""Versioned prompt templates and context assembly."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ragwatch.corpus.chunk import Chunk

SYSTEM_MARKER = "<!-- system -->"
USER_MARKER = "<!-- user -->"
_PLACEHOLDER = re.compile(r"\{(context|question)\}")


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: str  # "answer/v1@<first 8 hex of the file's sha256>"
    system: str
    user: str

    def render(self, *, question: str, context: str) -> tuple[str, str]:
        values = {"context": context, "question": question}
        return self.system, _PLACEHOLDER.sub(lambda m: values[m.group(1)], self.user)


def load_prompt(prompts_dir: Path, name: str = "answer", version: str = "v1") -> PromptTemplate:
    raw = (prompts_dir / name / f"{version}.md").read_text(encoding="utf-8")
    if SYSTEM_MARKER not in raw or USER_MARKER not in raw:
        raise ValueError(f"{name}/{version}.md needs {SYSTEM_MARKER} and {USER_MARKER} sections")
    system = raw.split(SYSTEM_MARKER, 1)[1].split(USER_MARKER, 1)[0].strip()
    user = raw.split(USER_MARKER, 1)[1].strip()
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return PromptTemplate(name, f"{name}/{version}@{digest}", system, user)


def format_context_block(number: int, ref: str, breadcrumb: str, text: str) -> str:
    return f"[{number}] {ref} — {breadcrumb}\n{text}"


def build_context(chunks: Sequence[Chunk]) -> str:
    return "\n\n".join(
        format_context_block(i, chunk.ref, chunk.breadcrumb, chunk.text)
        for i, chunk in enumerate(chunks, start=1)
    )


def fit_context(chunks: Sequence[Chunk], budget_tokens: int) -> tuple[list[Chunk], int]:
    """Keep the highest-ranked chunks that fit the budget (always at least one)."""
    kept: list[Chunk] = []
    used = 0
    for chunk in chunks:
        if kept and used + chunk.n_tokens > budget_tokens:
            break
        kept.append(chunk)
        used += chunk.n_tokens
    return kept, len(chunks) - len(kept)
