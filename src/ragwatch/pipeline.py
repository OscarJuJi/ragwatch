"""One question in, one cited answer out: retrieval, prompt, generation, checks, logging."""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from opentelemetry import trace

from ragwatch.faults import NO_FAULTS, StageFaults
from ragwatch.generation.citations import (
    REFUSAL,
    AnswerChecks,
    Citation,
    check_answer,
    extractive_answer,
    map_citations,
)
from ragwatch.generation.prompts import PromptTemplate, build_context, fit_context
from ragwatch.generation.providers.base import (
    GenerationLimits,
    GenerationResult,
    TextDelta,
    Usage,
)
from ragwatch.generation.router import (
    AllProvidersFailed,
    Attempt,
    ProviderRouter,
    Reset,
    RoutedResult,
)
from ragwatch.observability.tracing import (
    in_context,
    note_degradation,
    note_reset,
    record_error,
    stage_span,
    summarise_generation,
)
from ragwatch.retrieval.config import RetrievalConfig
from ragwatch.retrieval.hybrid import HybridRetriever, RetrievalResult

_FALLBACK_FINISH_REASONS = frozenset({"length", "content_filter"})


@dataclass(frozen=True)
class RetrievedItem:
    chunk_id: str
    ref: str
    rank: int
    fused_score: float
    rerank_score: float | None
    bm25_rank: int | None
    dense_rank: int | None
    in_context: bool | None = None


@dataclass(frozen=True)
class AskResult:
    request_id: str
    question: str
    answer: str
    generated: bool
    citations: tuple[Citation, ...]
    checks: AnswerChecks
    degraded: tuple[str, ...]
    provider: str | None
    model: str | None
    usage: Usage
    cost_usd: float
    latency_ms: float
    ttft_ms: float | None  # from request start to the first streamed answer token
    prompt_version: str
    index_version: str
    release: str
    variant: str
    retrieved: tuple[RetrievedItem, ...]
    attempts: tuple[Attempt, ...]
    stage_seconds: dict[str, float]
    query_embedding: np.ndarray | None = field(default=None, repr=False, compare=False)
    # The provider result the answer came from, kept even when its text was replaced by the
    # extractive fallback (a length or content_filter finish); None if no provider completed.
    generation: GenerationResult | None = None
    top_scores: dict[str, float] = field(default_factory=dict)  # per retriever, see retrieval
    context_tokens: int = 0  # tokens of the context blocks sent to the model
    # The trace id of the span the answer ran under, when that span records (so it is exported);
    # None otherwise. Stored with the request row and returned to the caller.
    trace_id: str | None = None


@dataclass(frozen=True)
class Started:
    request_id: str


@dataclass(frozen=True)
class Finished:
    result: AskResult


PipelineEvent = Started | TextDelta | Reset | Finished


class RequestSink(Protocol):
    def submit(self, result: AskResult) -> None: ...


def _retrieved_items(retrieval: RetrievalResult, context_blocks: int) -> list[RetrievedItem]:
    return [
        RetrievedItem(
            c.chunk.id,
            c.chunk.ref,
            rank,
            c.fused_score,
            c.rerank_score,
            c.bm25_rank,
            c.dense_rank,
            in_context=rank <= context_blocks,
        )
        for rank, c in enumerate(retrieval.candidates, start=1)
    ]


def _recorded_trace_id() -> str | None:
    """The trace id of the current span, if it records. An unrecorded span's trace is in no
    backend, so nothing may point at it (the rule X-Trace-ID follows too)."""
    span = trace.get_current_span()
    if not span.is_recording():
        return None
    return trace.format_trace_id(span.get_span_context().trace_id)


class RagPipeline:
    """Answer a question, with one span per stage under the span current at each step.

    `capture_content` records error messages in those spans (the router records prompts and
    completions on its own spans). `faults` are a drill's injected delays (ragwatch.faults): the
    pipeline applies generate's, at the start of its span, and the retriever, given the same
    faults, those of its five stages.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        router: ProviderRouter,
        prompt: PromptTemplate,
        config: RetrievalConfig,
        request_log: RequestSink | None = None,
        *,
        release: str = "dev",
        variant: str = "stable",
        tracer: trace.Tracer | None = None,
        capture_content: bool = False,
        faults: StageFaults | None = None,
    ) -> None:
        self._retriever = retriever
        self.router = router
        self._prompt = prompt
        self._config = config
        self._request_log = request_log
        self._release = release
        self._variant = variant
        self._tracer = tracer if tracer is not None else trace.NoOpTracer()
        self._capture_content = capture_content
        self._faults = faults if faults is not None else NO_FAULTS

    def run(
        self, question: str, provider: str | None = None, request_id: str | None = None
    ) -> Iterator[PipelineEvent]:
        request_id = request_id or uuid.uuid4().hex
        started = time.perf_counter()
        yield Started(request_id)

        retrieval = self._retriever.retrieve(question)
        degraded = list(retrieval.degraded)
        capture = self._capture_content
        with stage_span(self._tracer, "build_prompt", capture_content=capture) as span:
            chunks, trimmed = fit_context(
                [candidate.chunk for candidate in retrieval.candidates],
                self._config.context_token_budget,
            )
            if trimmed:
                self._degrade(span, degraded, "context_trimmed")
            if chunks:
                context = build_context(chunks)
                system, user = self._prompt.render(question=question, context=context)
            else:
                self._degrade(span, degraded, "no_context")
            span.set_attributes(
                {
                    "ragwatch.prompt_version": self._prompt.version,
                    "ragwatch.context_blocks": len(chunks),
                    "ragwatch.context_tokens": sum(chunk.n_tokens for chunk in chunks),
                }
            )
        stages = dict(retrieval.stage_seconds)
        routed: RoutedResult | None = None
        attempts: tuple[Attempt, ...] = ()
        first_token_at: float | None = None

        if not chunks:
            answer, generated = REFUSAL, False
        else:
            limits = GenerationLimits(
                self._config.max_tokens,
                self._config.timeouts.ttft_s,
                self._config.timeouts.total_s,
            )
            generation_started = time.perf_counter()
            # The generate span lives across the yields of the stream: it is never made
            # current here, but attached to each step of the router, so that the provider
            # calls become its children (decision I5).
            # No gen_ai.* here: the provider calls under it carry those, usage included.
            span = self._tracer.start_span(
                "generate", attributes={"ragwatch.generation.max_tokens": limits.max_tokens}
            )
            events = in_context(
                self.router.generate(system, user, limits, preferred=provider),
                trace.set_span_in_context(span),
            )
            try:
                self._faults.delay("generate", span)
                try:
                    for event in events:
                        if isinstance(event, TextDelta):
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            yield event
                        elif isinstance(event, Reset):
                            note_reset(span, event.reason)
                            yield event
                        elif isinstance(event, RoutedResult):
                            routed, attempts = event, event.attempts
                except AllProvidersFailed as failure:
                    attempts = failure.attempts
                    self._degrade(span, degraded, "generation_failed")
                    record_error(span, failure, "generation_failed", capture_content=capture)
                stages["generate"] = time.perf_counter() - generation_started
                usable = (
                    routed is not None
                    and routed.result.finish_reason not in _FALLBACK_FINISH_REASONS
                )
                calls = sum(1 for attempt in attempts if attempt.outcome != "skipped")
                summarise_generation(span, routed.result if routed else None, calls)
                if usable:
                    answer, generated = routed.result.text.strip(), True
                else:
                    if routed is not None:
                        self._degrade(span, degraded, f"finish_{routed.result.finish_reason}")
                    answer, generated = extractive_answer(chunks), False
                    self._degrade(span, degraded, "extractive_fallback")
            except Exception as exc:
                record_error(span, exc, capture_content=capture)
                raise
            finally:
                events.close()  # ends an attempt left open by a client that went away
                span.end()

        with stage_span(self._tracer, "check_answer", capture_content=capture) as span:
            citations = tuple(map_citations(answer, chunks))
            checks = check_answer(answer, len(chunks))
            span.set_attributes(
                {
                    "ragwatch.check.citation_valid": checks.citation_valid,
                    "ragwatch.check.has_citation": checks.has_citation,
                    "ragwatch.check.refusal": checks.refusal,
                }
            )
        result = AskResult(
            request_id=request_id,
            question=question,
            answer=answer,
            generated=generated,
            citations=citations,
            checks=checks,
            degraded=tuple(degraded),
            provider=routed.result.provider if routed else None,
            model=routed.result.model if routed else None,
            usage=routed.result.usage if routed else Usage(),
            cost_usd=routed.cost_usd if routed else 0.0,
            latency_ms=(time.perf_counter() - started) * 1000,
            ttft_ms=(first_token_at - started) * 1000 if generated and first_token_at else None,
            prompt_version=self._prompt.version,
            index_version=retrieval.index_version,
            release=self._release,
            variant=self._variant,
            retrieved=tuple(_retrieved_items(retrieval, len(chunks))),
            attempts=attempts,
            stage_seconds=stages,
            query_embedding=retrieval.query_embedding,
            generation=routed.result if routed else None,
            top_scores=dict(retrieval.top_scores),
            context_tokens=sum(chunk.n_tokens for chunk in chunks),
            trace_id=_recorded_trace_id(),
        )
        if self._request_log is not None:
            with stage_span(self._tracer, "log_request", capture_content=capture):
                self._request_log.submit(result)
        yield Finished(result)

    @staticmethod
    def _degrade(span: trace.Span, degraded: list[str], reason: str) -> None:
        """Record a degradation in the result, and as an event on the stage's span."""
        degraded.append(reason)
        note_degradation(span, reason)

    def ask(
        self, question: str, provider: str | None = None, request_id: str | None = None
    ) -> AskResult:
        for event in self.run(question, provider, request_id):
            if isinstance(event, Finished):
                return event.result
        raise RuntimeError("the pipeline ended without a result")
