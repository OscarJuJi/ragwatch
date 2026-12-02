"""The legal acts in the corpus and links to their EUR-Lex pages."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Act:
    slug: str
    celex: str
    short: str
    title: str


ACTS: tuple[Act, ...] = (
    Act(
        "ai_act", "32024R1689", "AI Act", "Regulation (EU) 2024/1689 (Artificial Intelligence Act)"
    ),
    Act(
        "gdpr",
        "32016R0679",
        "GDPR",
        "Regulation (EU) 2016/679 (General Data Protection Regulation)",
    ),
)
ACTS_BY_SLUG: dict[str, Act] = {act.slug: act for act in ACTS}


def eurlex_url(celex: str, anchor: str | None = None) -> str:
    base = f"https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:{celex}"
    return f"{base}#{anchor}" if anchor else base
