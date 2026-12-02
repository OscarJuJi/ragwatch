"""Tokenisation for BM25: lowercase words plus canonical legal-reference tokens."""

from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further
    had has have having he her here hers herself him himself his how i if in into is it its itself
    just me more most my myself no nor now of off on once only or other our ours ourselves out over
    own same she should so some such than that the their theirs them themselves then there these
    they this those through to too under until up very was we were what when where which while who
    whom why will with would you your yours yourself yourselves
    """.split()
)

_WORD = re.compile(r"[a-z0-9]+")
_ARTICLE_REF = re.compile(r"\b(?:articles?|art)\.?\s*(\d+)((?:\s*\(\s*[0-9a-z]{1,4}\s*\))*)")
_PART = re.compile(r"\(\s*([0-9a-z]{1,4})\s*\)")
_RECITAL_REF = re.compile(r"\brecitals?\s*\(?(\d+)\)?")
_ANNEX_REF = re.compile(r"\bannex\s+([ivxlc]+)\b")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower().replace("’", "'").replace("‘", "'")


def reference_tokens(normalized: str) -> list[str]:
    """Canonical tokens for legal references: 'art. 5(1)(f)' -> ref_art_5, ref_art_5_1, ..."""
    tokens: list[str] = []
    for match in _ARTICLE_REF.finditer(normalized):
        token = f"ref_art_{match.group(1)}"
        tokens.append(token)
        for part in _PART.findall(match.group(2)):
            token = f"{token}_{part}"
            tokens.append(token)
    tokens.extend(f"ref_rct_{number}" for number in _RECITAL_REF.findall(normalized))
    tokens.extend(f"ref_anx_{number}" for number in _ANNEX_REF.findall(normalized))
    return tokens


def tokenize(text: str) -> list[str]:
    normalized = normalize(text)
    words = [
        word
        for word in _WORD.findall(normalized)
        if word not in STOPWORDS and (len(word) > 1 or word.isdigit())
    ]
    return words + reference_tokens(normalized)
