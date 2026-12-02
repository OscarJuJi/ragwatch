"""Provider interface shared by every generator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class GenerationResult:
    provider: str
    model: str
    text: str
    usage: Usage
    finish_reason: str  # "stop", "length", "content_filter", ...
    ttft_s: float | None  # from the provider call to its first visible answer token
    duration_s: float
    prompt_truncated: bool = False


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class Completed:
    result: GenerationResult


StreamEvent = TextDelta | Completed


@dataclass(frozen=True)
class GenerationLimits:
    max_tokens: int
    ttft_s: float
    total_s: float


class ProviderError(Exception):
    """A generation attempt failed.

    error_type is one of: rate_limit, timeout, unavailable, server, auth, bad_request.
    status_code is the HTTP status the provider answered with, if that was the failure.
    """

    def __init__(
        self,
        error_type: str,
        message: str,
        *,
        retry_after_s: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(f"{error_type}: {message}")
        self.error_type = error_type
        self.retry_after_s = retry_after_s
        self.status_code = status_code


def classify_status(status_code: int) -> str:
    if status_code == 429:
        return "rate_limit"
    if status_code in (401, 403):
        return "auth"
    if status_code in (502, 503, 504):
        return "unavailable"
    if status_code >= 500:
        return "server"
    return "bad_request"


class Provider(ABC):
    name: str
    model: str
    temperature: float | None = None  # the sampling temperature it requests, if it sets one
    base_url: str | None = None  # the server it calls, if any

    @abstractmethod
    def stream(self, system: str, user: str, limits: GenerationLimits) -> Iterator[StreamEvent]:
        """Yield TextDelta events, then exactly one Completed. Raise ProviderError on failure."""

    def warm_up(self) -> None:  # noqa: B027 - optional hook with a no-op default
        """Load the model before the first request, if the provider supports it."""
