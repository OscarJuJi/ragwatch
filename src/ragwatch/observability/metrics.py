"""Prometheus metrics of the API (design §7.1), with trace exemplars on latency histograms.

Each Metrics object owns its CollectorRegistry, so tests and services never share series.
Label values are bounded: route templates, never raw paths, and enumerations that map
anything unexpected to "other"; no question text, request ids or user data.

Recording never raises. A metrics bug is logged and swallowed at the recording boundary,
the public methods of Metrics, so that it cannot fail the request being recorded.
"""

from __future__ import annotations

import functools
import logging
import math
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any

from opentelemetry import trace
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
)
from prometheus_client.exposition import choose_encoder

from ragwatch.generation.limits import CircuitBreaker

if TYPE_CHECKING:
    from ragwatch.generation.router import Attempt, ProviderRouter, ProviderSlot
    from ragwatch.pipeline import AskResult
    from ragwatch.retrieval.config import RetrievalConfig

log = logging.getLogger(__name__)

# Process-wide: no *_created series. Prometheus ignores them by default, and they made up
# about a tenth of the exposition.
disable_created_metrics()

OTHER = "other"
UNMATCHED_ROUTE = "unmatched"  # no route handled the request: a 404, or a slash redirect

# The methods the HTTP semantic conventions know; any other is "other" (metrics), "_OTHER" (spans).
HTTP_METHODS = frozenset(
    {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"}
)
STAGES = frozenset({"embed_query", "dense_search", "bm25_search", "fuse", "rerank", "generate"})
RETRIEVERS = frozenset({"bm25", "dense", "rerank"})
DEGRADATION_REASONS = (
    "dense_skipped",
    "rerank_skipped",
    "rerank_unavailable",
    "context_trimmed",
    "no_context",
    "generation_failed",
    "finish_length",
    "finish_content_filter",
    "extractive_fallback",
)
ANSWER_CHECKS = ("citation_valid", "has_citation", "refusal")
ATTEMPT_OUTCOMES = ("ok", "error", "skipped")
# Why the router refused an attempt before calling the provider: a rate-limiter timeout, an
# open circuit, an exhausted daily quota.
SKIP_REASONS = ("rate_limit", "circuit_open", "quota")
# ProviderError types, then the finish reasons whose answers are replaced by the fallback.
ERROR_TYPES = (
    "rate_limit",
    "timeout",
    "unavailable",
    "server",
    "auth",
    "bad_request",
    "content_filter",
    "length",
)
UNUSABLE_FINISHES = frozenset({"length", "content_filter"})
DEPENDENCIES = frozenset({"postgres", "ollama", "omniroute", "nim"})
FEEDBACK_RATINGS = ("up", "down")
TOKEN_DIRECTIONS = ("input", "output")
# The /v1/ask availability SLI (design §7.5) reads increase() of these series, and increase()
# counts a series' first observation only if the series already existed: so each status the API
# answers /v1/ask with starts at 0, and a lone 5xx after a restart still counts.
SLI_ROUTE, SLI_METHOD = "/v1/ask", "POST"
SLI_STATUSES = ("200", "401", "422", "500", "502", "503", "504")
CIRCUIT_STATES = {CircuitBreaker.CLOSED: 0, CircuitBreaker.HALF_OPEN: 1, CircuitBreaker.OPEN: 2}

# Histogram buckets, one layout per metric:
# - Request and stage latency in seconds: from sub-millisecond stages (fusion, BM25) to the
#   90 s total generation timeout. 1 s and 2 s are the dense and embed/rerank timeouts, 12 s
#   the end-to-end p95 target (§7.5), so the SLI reads an exact bucket.
LATENCY_BUCKETS = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
    1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90,
)  # fmt: skip
# - Time to first token: up to the 15 s TTFT timeout, finest around the 3 s p95 target.
TTFT_BUCKETS = (0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10, 15)
# - One whole generation: up to the 90 s total timeout (qwen3:8b answers take a few seconds).
GENERATION_BUCKETS = (0.25, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 45, 60, 90)
# - Top retrieval scores, two scales in one family. In [0, 1]: cosine similarity (top scores
#   around 0.3 to 0.8) and the cross-encoder's relevance probability, sigmoid(logit), which
#   crowds near 0 and 1 (MiniLM logits span about -11 to 11), hence 0.95 to 0.999. Above 1:
#   BM25, unbounded and in the tens for this corpus. No bucket is negative: with one, the
#   histogram drops its _sum (a sum that can fall is no counter), and an OpenMetrics parser
#   rejects a _count without it.
SCORE_BUCKETS = (
    0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999,
    1, 2.5, 5, 7.5, 10, 15, 20, 30, 40, 60,
)  # fmt: skip
# - Context tokens: up to 6 chunks of at most about 450 tokens, within a 4,500-token budget.
CONTEXT_TOKEN_BUCKETS = (0, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 6000)
# - Output tokens per second while streaming: tens for qwen3:8b on an 8 GB GPU, up to a few
#   hundred for hosted models.
TOKENS_PER_SECOND_BUCKETS = (1, 2.5, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300)
# - Rate-limiter waits: zero when a token is free, at most the router's 5 s limiter timeout.
RATELIMIT_WAIT_BUCKETS = (0, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 4, 5)


def bounded(value: str | None, allowed: Iterable[str]) -> str:
    return value if value is not None and value in allowed else OTHER


def _sigmoid(x: float) -> float:
    return 0.5 * (1.0 + math.tanh(x / 2.0))  # = 1 / (1 + e^-x), without overflow


def guarded(method: Callable[..., None]) -> Callable[..., None]:
    """Log and swallow any exception of a recording method: metrics never fail a request."""

    @functools.wraps(method)
    def wrapper(self: Metrics, *args: Any, **kwargs: Any) -> None:
        try:
            method(self, *args, **kwargs)
        except Exception:
            log.exception("could not record %s", method.__name__)

    return wrapper


def trace_exemplar() -> dict[str, str] | None:
    """The trace id of the active span, for a latency observation to link to its trace.

    None without a span, or with one that is not sampled: its trace is never exported, so
    the exemplar would point at nothing.
    """
    context = trace.get_current_span().get_span_context()
    if not context.is_valid or not context.trace_flags.sampled:
        return None
    return {"trace_id": trace.format_trace_id(context.trace_id)}


def route_template(scope: Mapping[str, Any]) -> str:
    """The path template of the route that handled a request (e.g. /v1/ask), never its raw path.

    FastAPI writes the matched route into the scope only for its API routes. A plain route,
    such as the /docs, /redoc and /openapi.json pages, leaves just its endpoint, so the route
    is found by that endpoint among the router's routes.
    """
    route = scope.get("route")
    endpoint = scope.get("endpoint")
    if route is None and endpoint is not None:
        routes = getattr(scope.get("router"), "routes", ())
        route = next((r for r in routes if getattr(r, "endpoint", None) is endpoint), None)
    path = getattr(route, "path", None)
    return path if isinstance(path, str) and path else UNMATCHED_ROUTE


def reranker_label(config: RetrievalConfig, reranker: object | None) -> str:
    """The reranker as served: model, weight variant and input length, e.g. minilm-int8-256.

    "none" when no reranker is configured or the configured one could not be loaded.
    """
    if reranker is None or config.reranker == "none":
        return "none"
    return f"{config.reranker}-{config.rerank_variant}-{config.rerank_max_length}"


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        r = self.registry
        http = ["route", "method", "status"]
        llm = ["provider", "model"]
        self.http_requests = Counter(
            "http_requests", "HTTP requests by route template, method and status.", http, registry=r
        )
        self.http_request_duration = Histogram(
            "http_request_duration_seconds",
            "HTTP request duration to the last byte of the response.",
            http,
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.request_ttft = Histogram(
            "rag_request_time_to_first_token_seconds",
            "From pipeline entry to the first token of the generated answer.",
            ["provider"],
            buckets=(*TTFT_BUCKETS, 20, 30, 45, 60, 90),
            registry=r,
        )
        self.stage_duration = Histogram(
            "rag_stage_duration_seconds",
            "Duration of each stage of an answered question.",
            ["stage"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.retrieval_top_score = Histogram(
            "rag_retrieval_top_score",
            "Best score of each retriever's ranking: BM25, cosine similarity, and the "
            "cross-encoder's sigmoid(logit).",
            ["retriever"],
            buckets=SCORE_BUCKETS,
            registry=r,
        )
        self.context_tokens = Histogram(
            "rag_context_tokens",
            "Tokens of the context blocks sent to the model.",
            buckets=CONTEXT_TOKEN_BUCKETS,
            registry=r,
        )
        self.degraded = Counter(
            "rag_degraded", "Degradations of answered questions, by reason.", ["reason"], registry=r
        )
        self.answer_checks = Counter(
            "rag_answer_checks",
            "Deterministic answer checks, by check and result (true or false).",
            ["check", "result"],
            registry=r,
        )
        self.llm_requests = Counter(
            "llm_requests",
            "Generation attempts by status: ok and error reached the provider, skipped were "
            "refused locally (open circuit, exhausted quota, rate-limiter timeout).",
            [*llm, "status"],
            registry=r,
        )
        self.llm_skipped = Counter(
            "llm_skipped",
            "Attempts the router refused before calling the provider, by reason: rate_limit "
            "(rate-limiter timeout), circuit_open, quota.",
            ["provider", "reason"],
            registry=r,
        )
        self.llm_errors = Counter(
            "llm_errors",
            "Failed generation attempts, and answers cut by length or content_filter, by type.",
            [*llm, "error_type"],
            registry=r,
        )
        self.llm_ttft = Histogram(
            "llm_time_to_first_token_seconds",
            "From the call to the answering provider to its first visible answer token.",
            llm,
            buckets=TTFT_BUCKETS,
            registry=r,
        )
        self.llm_generation_duration = Histogram(
            "llm_generation_duration_seconds",
            "Duration of the answering provider's generation.",
            llm,
            buckets=GENERATION_BUCKETS,
            registry=r,
        )
        self.llm_tokens = Counter(
            "llm_tokens",
            "Tokens of answers, by direction (input, output).",
            [*llm, "direction"],
            registry=r,
        )
        self.llm_output_tokens_per_second = Histogram(
            "llm_output_tokens_per_second",
            "Output tokens per second after the first token.",
            llm,
            buckets=TOKENS_PER_SECOND_BUCKETS,
            registry=r,
        )
        self.llm_cost = Counter("llm_cost_usd", "Cost of answers in USD.", llm, registry=r)
        self.llm_failover = Counter(
            "llm_failover",
            "Times the router moved on from this provider to the next one.",
            ["provider"],
            registry=r,
        )
        self.llm_circuit_state = Gauge(
            "llm_circuit_state",
            "Circuit breaker state the next request meets: 0 closed, 1 half-open (an open "
            "circuit past its cooldown included), 2 open.",
            ["provider"],
            registry=r,
        )
        self.llm_quota_remaining = Gauge(
            "llm_quota_remaining",
            "Requests left under the provider's daily cap.",
            ["provider"],
            registry=r,
        )
        self.llm_quota_remaining_cost_usd = Gauge(
            "llm_quota_remaining_cost_usd",
            "USD remaining under a provider's configured daily cost cap.",
            ["provider"],
            registry=r,
        )
        self.llm_ratelimit_wait = Histogram(
            "llm_ratelimit_wait_seconds",
            "Wait for a client-side rate-limiter token, once per provider and request.",
            ["provider"],
            buckets=RATELIMIT_WAIT_BUCKETS,
            registry=r,
        )
        self.llm_prompt_truncated = Counter(
            "llm_prompt_truncated",
            "Answers whose prompt the provider very likely truncated to fit its context window.",
            llm,
            registry=r,
        )
        self.dependency_up = Gauge(
            "rag_dependency_up",
            "Whether the background probe last reached the dependency (1) or not (0).",
            ["dependency"],
            registry=r,
        )
        self.feedback = Counter(
            "rag_feedback",
            "User feedback by rating and variant.",
            ["rating", "variant"],
            registry=r,
        )
        self.build_info = Gauge(
            "rag_build_info",
            "Always 1: the release, variant, index, prompt and reranker being served.",
            ["release", "variant", "index_version", "prompt_version", "reranker"],
            registry=r,
        )
        self._lock = threading.Lock()
        self._refreshers: list[Callable[[], None]] = []
        self._rate_limited: frozenset[str] = frozenset()
        self._build_labels: dict[str, str] | None = None
        # Known label sets start at zero, so the first increment shows up in rate() and alerts.
        for reason in DEGRADATION_REASONS:
            self.degraded.labels(reason)
        for check in ANSWER_CHECKS:
            for result in ("true", "false"):
                self.answer_checks.labels(check, result)
        for status in SLI_STATUSES:
            self.http_requests.labels(SLI_ROUTE, SLI_METHOD, status)
            self.http_request_duration.labels(SLI_ROUTE, SLI_METHOD, status)
        # Histograms too: a quantile over rate(..._bucket) misses a series' first observation.
        for stage in sorted(STAGES):
            self.stage_duration.labels(stage)
        for retriever in sorted(RETRIEVERS):
            self.retrieval_top_score.labels(retriever)

    # Wiring

    @guarded
    def watch_router(self, router: ProviderRouter) -> None:
        """Read circuit states and quotas at every scrape; start the provider counters at 0."""
        self._rate_limited = frozenset(
            name for name, slot in router.slots.items() if slot.limiter is not None
        )
        self._refreshers.append(functools.partial(self._read_router, router))
        for name, slot in router.slots.items():
            model = slot.provider.model
            self.request_ttft.labels(name)
            self.llm_failover.labels(name)
            self.llm_prompt_truncated.labels(name, model)
            for reason in SKIP_REASONS:
                self.llm_skipped.labels(name, reason)
            for status in ATTEMPT_OUTCOMES:
                self.llm_requests.labels(name, model, status)
            for error_type in ERROR_TYPES:
                self.llm_errors.labels(name, model, error_type)
            for direction in TOKEN_DIRECTIONS:
                self.llm_tokens.labels(name, model, direction)
            self.llm_cost.labels(name, model)
            for histogram in (
                self.llm_ttft,
                self.llm_generation_duration,
                self.llm_output_tokens_per_second,
            ):
                histogram.labels(name, model)
            if slot.limiter is not None:  # only a rate-limited slot ever waits for a token
                self.llm_ratelimit_wait.labels(name)

    @guarded
    def set_build_info(
        self,
        *,
        release: str,
        variant: str,
        prompt_version: str,
        reranker: str,
        index_version: Callable[[], str],
    ) -> None:
        """Describe the build; the index version is read at every scrape (blue/green)."""
        static = {
            "release": release,
            "variant": variant,
            "prompt_version": prompt_version,
            "reranker": reranker,
        }
        self._refreshers.append(functools.partial(self._read_build_info, static, index_version))
        for rating in FEEDBACK_RATINGS:
            self.feedback.labels(rating, variant)

    # Recording

    @guarded
    def observe_http(self, route: str, method: str, status: int, seconds: float) -> None:
        labels = (route, method if method in HTTP_METHODS else OTHER, str(status))
        self.http_requests.labels(*labels).inc()
        self.http_request_duration.labels(*labels).observe(seconds, trace_exemplar())

    @guarded
    def record_ask(self, result: AskResult) -> None:
        exemplar = trace_exemplar()
        if result.ttft_ms is not None:
            self.request_ttft.labels(result.provider or OTHER).observe(
                result.ttft_ms / 1000, exemplar
            )
        for stage, seconds in result.stage_seconds.items():
            self.stage_duration.labels(bounded(stage, STAGES)).observe(seconds, exemplar)
        for retriever, score in result.top_scores.items():
            if retriever == "rerank":
                score = _sigmoid(score)  # the cross-encoder's logit as a relevance probability
            self.retrieval_top_score.labels(bounded(retriever, RETRIEVERS)).observe(score)
        self.context_tokens.observe(result.context_tokens)
        for reason in result.degraded:
            self.degraded.labels(bounded(reason, DEGRADATION_REASONS)).inc()
        for check in ANSWER_CHECKS:
            passed = "true" if getattr(result.checks, check) else "false"
            self.answer_checks.labels(check, passed).inc()
        self._record_attempts(result.attempts)
        self._record_generation(result, exemplar)

    @guarded
    def record_feedback(self, rating: str, variant: str) -> None:
        self.feedback.labels(bounded(rating, FEEDBACK_RATINGS), variant).inc()

    @guarded
    def set_dependency(self, name: str, up: bool) -> None:
        self.dependency_up.labels(bounded(name, DEPENDENCIES)).set(1 if up else 0)

    # Exposition

    def render(self, accept: str | None) -> tuple[bytes, str]:
        """The exposition and its content type: OpenMetrics, with exemplars, when the Accept
        header asks for it (Prometheus does), else the classic text format."""
        with self._lock:
            for refresh in self._refreshers:
                refresh()
        encoder, content_type = choose_encoder(accept or "")
        return encoder(self.registry), content_type

    # Internals

    def _record_attempts(self, attempts: Iterable[Attempt]) -> None:
        attempts = tuple(attempts)
        waited: set[str] = set()
        for attempt in attempts:
            provider, model = attempt.provider, attempt.model
            self.llm_requests.labels(
                provider, model, bounded(attempt.outcome, ATTEMPT_OUTCOMES)
            ).inc()
            if attempt.outcome == "error":
                error_type = bounded(attempt.error_type, ERROR_TYPES)
                self.llm_errors.labels(provider, model, error_type).inc()
            elif attempt.outcome == "skipped":
                reason = bounded(attempt.error_type, SKIP_REASONS)
                self.llm_skipped.labels(provider, reason).inc()
            # The limiter is passed once per provider, before its first try; a retry after a
            # 429 carries that same wait, so it is observed once.
            limited = provider in self._rate_limited and provider not in waited
            if limited and attempt.outcome != "skipped":
                waited.add(provider)
                self.llm_ratelimit_wait.labels(provider).observe(attempt.waited_s)
        visited = list(dict.fromkeys(attempt.provider for attempt in attempts))
        for provider in visited[:-1]:
            self.llm_failover.labels(provider).inc()

    def _record_generation(self, result: AskResult, exemplar: dict[str, str] | None) -> None:
        generation = result.generation
        if generation is None:
            return
        labels = (generation.provider, generation.model)
        if generation.ttft_s is not None:
            self.llm_ttft.labels(*labels).observe(generation.ttft_s, exemplar)
        self.llm_generation_duration.labels(*labels).observe(generation.duration_s, exemplar)
        usage = generation.usage
        self.llm_tokens.labels(*labels, "input").inc(usage.input_tokens)
        self.llm_tokens.labels(*labels, "output").inc(usage.output_tokens)
        self.llm_cost.labels(*labels).inc(result.cost_usd)
        if generation.ttft_s is not None and usage.output_tokens > 1:
            # Tokens after the first over the time after it: the prompt's prefill stays out.
            streaming_s = generation.duration_s - generation.ttft_s
            if streaming_s > 0:
                rate = (usage.output_tokens - 1) / streaming_s
                self.llm_output_tokens_per_second.labels(*labels).observe(rate)
        if generation.prompt_truncated:
            self.llm_prompt_truncated.labels(*labels).inc()
        if generation.finish_reason in UNUSABLE_FINISHES:
            self.llm_errors.labels(*labels, generation.finish_reason).inc()

    def _read_router(self, router: ProviderRouter) -> None:
        for name, slot in router.slots.items():
            self._read_slot(name, slot)

    @guarded
    def _read_slot(self, name: str, slot: ProviderSlot) -> None:
        # Not breaker.state: an open circuit past its cooldown that no request has reached
        # would read open for ever (and page) while the next request would get its probe.
        state = CIRCUIT_STATES.get(slot.breaker.effective_state)
        if state is not None:
            self.llm_circuit_state.labels(name).set(state)
        if slot.quota is not None:
            remaining = slot.quota.remaining_requests
            if remaining is not None:
                self.llm_quota_remaining.labels(name).set(remaining)
            remaining_cost = slot.quota.remaining_cost_usd
            if remaining_cost is not None:
                self.llm_quota_remaining_cost_usd.labels(name).set(remaining_cost)

    @guarded
    def _read_build_info(self, static: dict[str, str], index_version: Callable[[], str]) -> None:
        labels = {**static, "index_version": index_version()}
        if labels != self._build_labels:
            self.build_info.clear()  # the previous index version's series goes away
            self.build_info.labels(**labels).set(1)
            self._build_labels = labels


class HttpMetricsMiddleware:
    """Count and time every HTTP request by route template, method and status.

    Plain ASGI rather than an @app.middleware function: a streamed response is timed to its
    last byte, where BaseHTTPMiddleware's call_next returns at the first.
    """

    def __init__(self, app: Any, metrics: Callable[[], Metrics | None]) -> None:
        self.app = app
        self._metrics = metrics

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = 500  # an exception that escapes the app is answered with a 500 further out

        async def send_noting_status(message: dict) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_noting_status)
        finally:
            metrics = self._metrics()
            if metrics is not None:
                # The router writes the matched route into this same scope dict.
                metrics.observe_http(
                    route_template(scope),
                    scope.get("method", ""),
                    status,
                    time.perf_counter() - started,
                )
