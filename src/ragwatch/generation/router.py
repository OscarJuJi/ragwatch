"""Route generation to the preferred provider and fail over when it breaks."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from opentelemetry import trace

from ragwatch.generation.limits import CircuitBreaker, QuotaGuard, RateLimitTimeout, TokenBucket
from ragwatch.generation.pricing import Price
from ragwatch.generation.providers.base import (
    Completed,
    GenerationLimits,
    GenerationResult,
    Provider,
    ProviderError,
    TextDelta,
)
from ragwatch.observability.tracing import (
    describe_attempt,
    describe_cancelled_attempt,
    describe_failed_attempt,
    ending,
    error_log_fields,
    error_text,
    note_skipped_attempt,
    record_content,
    start_attempt,
)

log = logging.getLogger(__name__)


@dataclass
class ProviderSlot:
    provider: Provider
    breaker: CircuitBreaker
    price: Price
    limiter: TokenBucket | None = None
    quota: QuotaGuard | None = None


@dataclass(frozen=True)
class Attempt:
    provider: str
    model: str
    outcome: str  # "ok" | "error" | "skipped"
    error_type: str | None = None
    waited_s: float = 0.0


@dataclass(frozen=True)
class Reset:
    """Discard the text streamed so far: a provider failed mid-answer and another takes over."""

    reason: str


@dataclass(frozen=True)
class RoutedResult:
    result: GenerationResult
    cost_usd: float
    attempts: tuple[Attempt, ...]
    failovers: int


RouterEvent = TextDelta | Reset | RoutedResult


class AllProvidersFailed(Exception):
    def __init__(self, attempts: tuple[Attempt, ...]) -> None:
        summary = ", ".join(f"{a.provider}:{a.error_type or a.outcome}" for a in attempts)
        super().__init__(f"no provider produced an answer ({summary})")
        self.attempts = attempts


class ProviderRouter:
    def __init__(
        self,
        slots: dict[str, ProviderSlot],
        primary: str,
        *,
        failover: bool = True,
        limiter_timeout_s: float = 5.0,
        max_retry_after_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
        tracer: trace.Tracer | None = None,
        capture_content: bool = False,
    ) -> None:
        if primary not in slots:
            raise ValueError(f"primary provider {primary!r} is not configured")
        self.slots = slots
        self.primary = primary
        self.failover = failover
        self._limiter_timeout_s = limiter_timeout_s
        self._max_retry_after_s = max_retry_after_s
        self._sleep = sleep
        # Each provider call is a CLIENT span under the span current at each step (the
        # pipeline's generate span); a provider skipped without a call is an event on it.
        # capture_content adds each call's prompt and completion, and error messages.
        self._tracer = tracer if tracer is not None else trace.NoOpTracer()
        self._capture_content = capture_content

    def order(self, preferred: str | None = None) -> list[str]:
        first = preferred if preferred in self.slots else self.primary
        rest = [name for name in self.slots if name != first]
        return [first, *rest] if self.failover else [first]

    def available(self) -> list[str]:
        """The providers the next request could use. A circuit past its cooldown counts: that
        request gets the half-open probe (effective_state), even if none has come since."""
        return [
            name
            for name, slot in self.slots.items()
            if slot.breaker.effective_state != CircuitBreaker.OPEN
            and (slot.quota is None or slot.quota.has_capacity())
        ]

    def generate(
        self, system: str, user: str, limits: GenerationLimits, preferred: str | None = None
    ) -> Iterator[RouterEvent]:
        attempts: list[Attempt] = []
        partial = False  # a failed provider already streamed text the client must discard
        for name in self.order(preferred):
            slot = self.slots[name]
            model = slot.provider.model
            if slot.quota is not None and not slot.quota.has_capacity():
                self._skip(attempts, name, model, "quota")
                continue
            if not slot.breaker.allow():
                self._skip(attempts, name, model, "circuit_open")
                continue
            waited = 0.0
            if slot.limiter is not None:
                try:
                    waited = slot.limiter.acquire(self._limiter_timeout_s)
                except RateLimitTimeout:
                    slot.breaker.release()
                    self._skip(attempts, name, model, "rate_limit")
                    continue
            for try_number in range(2):
                if slot.quota is not None:
                    slot.quota.record_request()
                emitted = False
                completed: Completed | None = None
                attempt = start_attempt(
                    self._tracer, slot.provider, limits.max_tokens, try_number + 1
                )
                with ending(attempt):  # also when the client goes away mid-stream
                    try:
                        for event in slot.provider.stream(system, user, limits):
                            if isinstance(event, TextDelta):
                                if partial and not emitted:
                                    yield Reset("failover")
                                    partial = False
                                emitted = True
                                yield event
                            elif isinstance(event, Completed):
                                completed = event
                                break
                        if completed is None:
                            raise ProviderError("server", "stream ended without a completion")
                    except GeneratorExit:  # the client went away mid-stream
                        describe_cancelled_attempt(attempt)
                        raise
                    except ProviderError as exc:
                        error, unexpected = exc, None
                    except Exception as exc:
                        # A provider bug (e.g. an unexpected payload shape) must still fail
                        # over. Only Exception: GeneratorExit from a client disconnect must
                        # propagate.
                        error = ProviderError("server", f"unexpected provider failure: {exc!r}")
                        unexpected = exc
                    else:
                        # The provider finished cleanly: from here on nothing may fail it over.
                        cost = self._record_success(name, slot, completed.result)
                        attempts.append(Attempt(name, model, "ok", None, waited))
                        failovers = len({a.provider for a in attempts if a.provider != name})
                        describe_attempt(attempt, completed.result)
                        if self._capture_content:
                            reply = completed.result
                            record_content(attempt, system, user, reply.text, reply.finish_reason)
                        attempt.end()  # before the result goes on: the call is over
                        yield RoutedResult(completed.result, cost, tuple(attempts), failovers)
                        return
                    # Reached only through an except clause: the else branch returns.
                    slot.breaker.record_failure()
                    attempts.append(Attempt(name, model, "error", error.error_type, waited))
                    describe_failed_attempt(
                        attempt,
                        unexpected or error,
                        error.error_type,
                        capture_content=self._capture_content,
                    )
                    if self._capture_content:
                        record_content(attempt, system, user, None, None)
                # Error bodies can quote the prompt: the full text only with content capture.
                capture = self._capture_content
                log.warning(
                    "provider %s failed: %s",
                    name,
                    error_text(error, capture_content=capture),
                    **error_log_fields(unexpected, capture_content=capture),
                )
                partial = partial or emitted
                retry_after = error.retry_after_s if error.retry_after_s is not None else 1.0
                retry = (
                    error.error_type == "rate_limit"
                    and try_number == 0
                    and not emitted
                    and retry_after <= self._max_retry_after_s
                )
                if retry and slot.breaker.allow():
                    self._sleep(retry_after)
                    continue
                break
        raise AllProvidersFailed(tuple(attempts))

    @staticmethod
    def _skip(attempts: list[Attempt], name: str, model: str, reason: str) -> None:
        """Record a provider refused before any call: an attempt, and an event on the span."""
        attempts.append(Attempt(name, model, "skipped", reason))
        note_skipped_attempt(trace.get_current_span(), name, model, reason)

    @staticmethod
    def _record_success(name: str, slot: ProviderSlot, result: GenerationResult) -> float:
        """Close the slot's breaker and charge the answer; returns its cost.

        The answer is already complete, so a bookkeeping bug is logged and never fails
        it over, counts against the provider's breaker, or reaches the caller. The
        breaker goes first, so a pricing bug cannot leave a half-open probe in flight.
        """
        cost = 0.0
        try:
            slot.breaker.record_success()
            cost = slot.price.cost(result.usage)
            if slot.quota is not None:
                slot.quota.add_cost(cost)
        except Exception:
            log.exception("could not record the answer of provider %s", name)
        return cost
