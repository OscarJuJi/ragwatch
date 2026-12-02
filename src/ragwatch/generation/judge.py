"""Extract factual claims, verify them against evidence, and score answer quality."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragwatch.corpus.chunk import Chunk
from ragwatch.generation.prompts import PromptTemplate, format_context_block, load_prompt
from ragwatch.generation.providers.base import GenerationResult
from ragwatch.index.tokenize import tokenize

JUDGE_EXTRACT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "claims": {"type": "array", "items": {"type": "string"}},
        "relevance": {"type": "number"},
    },
    "required": ["claims", "relevance"],
}
_VERDICT_FIELDS = {
    "claim": {"type": "integer"},
    "block": {"type": "integer"},
    "supported": {"type": "boolean"},
}
JUDGE_VERIFY_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": _VERDICT_FIELDS,
                "required": list(_VERDICT_FIELDS),
            },
        },
    },
    "required": ["verdicts"],
}

_PLACEHOLDER = re.compile(r"\{(context|question|answer|claims)\}")
_PROMPT_TAG = re.compile(r"</?(?:blocks|question|answer|claims)>", re.IGNORECASE)
_JSON_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)\n\s*```", re.IGNORECASE | re.DOTALL)
_INVALID_CLAIM = re.compile(r"[\x00\ud800-\udfff]")
_CITATION = re.compile(r"\[\d+\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(]*[A-ZÁÉÍÓÚÑ¿¡])|\n+")
_MIN_COVERAGE = 0.5

Generate = Callable[[str, str, dict[str, object]], GenerationResult]


class JudgeReplyError(Exception):
    """A model reply could not be scored. The reason is safe to log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class JudgeScore:
    faithfulness: float | None
    relevance: float
    n_claims: int
    n_supported: int
    unsupported_claims: list[dict[str, str | int]]
    raw: dict[str, object]


def _render(template: PromptTemplate, **values: str) -> tuple[str, str]:
    def replace(match: re.Match[str]) -> str:
        return _PROMPT_TAG.sub(lambda tag: f"&lt;{tag[0][1:-1]}&gt;", values[match[1]])

    return template.system, _PLACEHOLDER.sub(replace, template.user)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate reply field")
    return result


def _reply(result: GenerationResult) -> dict[str, Any]:
    if result.prompt_truncated:
        raise JudgeReplyError("prompt_truncated")
    if result.finish_reason != "stop":
        raise JudgeReplyError("finish_reason")
    text = result.text.strip()
    fenced = _JSON_FENCE.fullmatch(text)
    try:
        reply = json.loads(fenced[1] if fenced else text, object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        raise JudgeReplyError("invalid_reply") from None
    if not isinstance(reply, dict):
        raise JudgeReplyError("invalid_reply")
    return reply


def _extraction(reply: dict[str, Any]) -> tuple[list[str], float]:
    if reply.keys() != {"claims", "relevance"}:
        raise JudgeReplyError("invalid_reply")
    claims, relevance = reply["claims"], reply["relevance"]
    if not isinstance(claims, list) or any(
        not isinstance(claim, str) or not claim.strip() or _INVALID_CLAIM.search(claim)
        for claim in claims
    ):
        raise JudgeReplyError("invalid_reply")
    if type(relevance) not in (int, float) or not 0 <= relevance <= 1:
        raise JudgeReplyError("invalid_reply")
    return claims, round(relevance * 2) / 2


def _unsupported(
    reply: dict[str, Any], claims: Sequence[str], blocks: Sequence[int]
) -> list[dict[str, str | int]]:
    verdicts = reply.get("verdicts")
    if (
        reply.keys() != {"verdicts"}
        or not isinstance(verdicts, list)
        or len(verdicts) != len(claims)
    ):
        raise JudgeReplyError("invalid_reply")
    unsupported = []
    for number, (claim, verdict) in enumerate(zip(claims, verdicts, strict=True), 1):
        if not isinstance(verdict, dict) or verdict.keys() != _VERDICT_FIELDS.keys():
            raise JudgeReplyError("invalid_reply")
        claim_number, block, supported = verdict["claim"], verdict["block"], verdict["supported"]
        if (
            type(claim_number) is not int
            or claim_number != number
            or type(block) is not int
            or type(supported) is not bool
        ):
            raise JudgeReplyError("invalid_reply")
        if not supported or block not in blocks:
            unsupported.append({"claim": claim, "block": block})
    return unsupported


def _words(text: str) -> set[str]:
    return set(tokenize(_CITATION.sub(" ", text)))


def _uncovered_sentences(answer: str, claims: Sequence[str]) -> list[str]:
    covered_words = {word for claim in claims for word in _words(claim)}
    uncovered = []
    for sentence in _SENTENCE_END.split(answer):
        words = _words(sentence)
        if words and len(words & covered_words) / len(words) < _MIN_COVERAGE:
            uncovered.append(sentence.strip())
    return uncovered


class FaithfulnessJudge:
    def __init__(self, prompts_dir: Path) -> None:
        self._extract = load_prompt(prompts_dir, name="judge", version="extract-v2")
        self._verify = load_prompt(prompts_dir, name="judge", version="verify-v2")
        self.version = f"{self._extract.version}+{self._verify.version}"

    def score(
        self,
        *,
        question: str,
        answer: str,
        chunks: Sequence[Chunk],
        citation_numbers: Sequence[int],
        generate: Generate,
    ) -> JudgeScore:
        """Score a request using its replayed chunks and validated citation numbers."""
        blocks = (
            sorted(set(citation_numbers)) if citation_numbers else list(range(1, len(chunks) + 1))
        )
        evidence = {}
        for number in blocks:
            chunk = chunks[number - 1]
            evidence[number] = format_context_block(number, chunk.ref, chunk.breadcrumb, chunk.text)
        return self.score_evidence(
            question=question,
            answer=answer,
            evidence=evidence,
            evidence_mode="cited" if citation_numbers else "all_kept",
            generate=generate,
        )

    def score_evidence(
        self,
        *,
        question: str,
        answer: str,
        evidence: Mapping[int, str],
        generate: Generate,
        evidence_mode: str = "cited",
    ) -> JudgeScore:
        """Score an answer against already-numbered blocks, preserving gaps in the citations."""
        system, user = _render(self._extract, question=question, answer=answer)
        extract = _reply(generate(system, user, JUDGE_EXTRACT_SCHEMA))
        claims, relevance = _extraction(extract)
        blocks = sorted(evidence)
        verify = None
        unsupported: list[dict[str, str | int]] = []
        if claims:
            context = "\n\n".join(evidence[number] for number in blocks)
            numbered = "\n".join(
                f"{number}. {' '.join(claim.split())}" for number, claim in enumerate(claims, 1)
            )
            system, user = _render(self._verify, context=context, claims=numbered)
            verify = _reply(generate(system, user, JUDGE_VERIFY_SCHEMA))
            unsupported = _unsupported(verify, claims, blocks)
        uncovered = _uncovered_sentences(answer, claims)
        unsupported.extend({"claim": sentence, "block": 0} for sentence in uncovered)
        n_claims = len(claims) + len(uncovered)
        n_supported = n_claims - len(unsupported)
        return JudgeScore(
            faithfulness=n_supported / n_claims if n_claims else None,
            relevance=relevance,
            n_claims=n_claims,
            n_supported=n_supported,
            unsupported_claims=unsupported,
            raw={
                "evidence": evidence_mode,
                "blocks": blocks,
                "extract": extract,
                "verify": verify,
                "uncovered_sentences": uncovered,
            },
        )
