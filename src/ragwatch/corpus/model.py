"""Provision tree produced by the Official Journal parser."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Block:
    """A run of text inside a paragraph: plain text, or one lettered or numbered point."""

    label: str | None  # label as printed, e.g. "(a)" or "1."; None for plain text
    key: str | None  # normalised point key, e.g. "a" or "1"
    text: str


@dataclass(frozen=True)
class Paragraph:
    number: str | None  # article paragraph number or annex point key; None when unnumbered
    label: str | None  # printed label of an annex point ("1."); None for article paragraphs
    anchor: str | None  # element id usable as a URL fragment, e.g. "005.001"
    heading: str | None  # annex group heading in effect, if any
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class Provision:
    act: str  # short act name, e.g. "AI Act"
    celex: str
    kind: str  # "article" | "recital" | "annex"
    number: str  # "5", "12", "III"
    title: str
    anchor: str  # element id, e.g. "art_5"
    breadcrumb: tuple[str, ...]  # enclosing chapter and section headings
    paragraphs: tuple[Paragraph, ...]

    @property
    def key(self) -> str:
        """Article-level reference, used as evaluation ground truth."""
        if self.kind == "article":
            return f"{self.act} Art. {self.number}"
        if self.kind == "recital":
            return f"{self.act} Recital {self.number}"
        return f"{self.act} Annex {self.number}"

    @property
    def heading(self) -> str:
        if self.kind == "article":
            return f"Article {self.number}" + (f" — {self.title}" if self.title else "")
        if self.kind == "recital":
            return f"Recital {self.number}"
        return f"Annex {self.number}" + (f" — {self.title}" if self.title else "")

    @property
    def is_definitions(self) -> bool:
        return self.kind == "article" and self.title.lower() == "definitions"
