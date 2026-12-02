"""Request and response bodies of the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ragwatch.config import ProviderName
from ragwatch.pipeline import AskResult


def _reject_nul(value: str | None) -> str | None:
    """Postgres text cannot hold NUL, so a stored string with one is invalid input (422)."""
    if value is not None and "\x00" in value:
        raise ValueError("must not contain NUL characters")
    return value


class AskBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=2000)
    provider: ProviderName | None = None
    stream: bool = False

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = " ".join(_reject_nul(value).split())
        if len(value) < 3:
            raise ValueError("question is too short")
        return value


class FeedbackBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=8, max_length=64)
    rating: Literal["up", "down"]
    reason: str | None = Field(default=None, max_length=500)

    @field_validator("request_id", "reason")
    @classmethod
    def reject_nul(cls, value: str | None) -> str | None:
        return _reject_nul(value)


class CitationOut(BaseModel):
    n: int
    ref: str
    chunk_id: str
    url: str


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int


class AskResponse(BaseModel):
    request_id: str
    trace_id: str | None  # the answer's trace, when its span is exported; null otherwise
    answer: str
    generated: bool
    citations: list[CitationOut]
    degraded: list[str]
    provider: str | None
    model: str | None
    usage: UsageOut
    cost_usd: float
    latency_ms: float
    ttft_ms: float | None
    checks: dict[str, Any]
    prompt_version: str
    index_version: str
    release: str
    variant: str
    timings_ms: dict[str, float]


def to_response(result: AskResult) -> AskResponse:
    return AskResponse(
        request_id=result.request_id,
        trace_id=result.trace_id,
        answer=result.answer,
        generated=result.generated,
        citations=[
            CitationOut(n=c.n, ref=c.ref, chunk_id=c.chunk_id, url=c.url) for c in result.citations
        ],
        degraded=list(result.degraded),
        provider=result.provider,
        model=result.model,
        usage=UsageOut(
            input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens
        ),
        cost_usd=result.cost_usd,
        latency_ms=round(result.latency_ms, 1),
        ttft_ms=round(result.ttft_ms, 1) if result.ttft_ms is not None else None,
        checks=result.checks.as_dict(),
        prompt_version=result.prompt_version,
        index_version=result.index_version,
        release=result.release,
        variant=result.variant,
        timings_ms={
            name: round(seconds * 1000, 1) for name, seconds in result.stage_seconds.items()
        },
    )
