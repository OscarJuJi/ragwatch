"""Traces of the API (design §7.2): the SDK setup, the request span and the I5 context helpers.

Export is off unless Settings.otel_endpoint is set. Then a TracerProvider and a LoggerProvider
batch spans and log records to its OTLP/HTTP paths, /v1/traces and /v1/logs. Without it there
is no SDK provider at all: the tracer is a no-op one and no log handler exists. No provider
is ever installed globally; each belongs to the Telemetry object its Services own, so every
app, and every test, has its own.

Every request served is recorded (SAMPLER), whatever an incoming traceparent says, except
/metrics, /healthz and /readyz, which are not traced at all (their HTTP metrics stay).

Span tree of one /v1/ask: the SERVER span "POST /v1/ask", the "pipeline" span, then one span
per stage of design §4 (embed_query, dense_search, bm25_search, fuse, rerank, build_prompt,
generate, check_answer, log_request), and under generate one CLIENT span per provider call,
"chat <model>", which alone carries the GenAI attributes (gen_ai.*). Degradations are span
events; failures set the span's status to ERROR with the exception recorded. Without content
capture, a recorded error keeps its type, HTTP status and cause's type, not its message: an
error message can quote a provider's response or the question.

Telemetry never breaks a request. The OpenTelemetry API does not raise by contract; the
attribute building here, which reads results, logs and swallows its own failures.
"""

from __future__ import annotations

import contextvars
import functools
import json
import logging
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import urlsplit

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ALWAYS_ON, ParentBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from ragwatch import __version__
from ragwatch.observability.logs import otel_log_handler
from ragwatch.observability.metrics import HTTP_METHODS, UNMATCHED_ROUTE, route_template

if TYPE_CHECKING:
    from opentelemetry.sdk._logs import LoggerProvider

    from ragwatch.config import Settings
    from ragwatch.generation.providers.base import GenerationResult, Provider

log = logging.getLogger(__name__)

SERVICE_NAME = "ragwatch-api"
TRACER_NAME = "ragwatch"
# Each OTLP export request gives up after this long (the SDK retries within it).
EXPORT_TIMEOUT_S = 5.0
# At shutdown, what is still unsent gets this long; compose's stop_grace_period counts it.
SHUTDOWN_TIMEOUT_S = 2.0
# Every request served is recorded: a root span, and also the child of a caller's span that
# the caller did not sample (-00), so a client cannot switch our tracing off. A sampled
# caller's span is followed as usual, and a local unsampled parent (only a wrapper's) keeps
# its children unsampled.
SAMPLER = ParentBased(root=ALWAYS_ON, remote_parent_not_sampled=ALWAYS_ON)
# Scraped or probed every few seconds: a trace each would be about 11,500 a day of noise.
UNTRACED_PATHS = frozenset({"/metrics", "/healthz", "/readyz"})

# The stage spans of one /v1/ask (design §4), in the order a request runs them.
STAGE_SPANS = (
    "embed_query",
    "dense_search",
    "bm25_search",
    "fuse",
    "rerank",
    "build_prompt",
    "generate",
    "check_answer",
    "log_request",
)

DEGRADED_EVENT = "ragwatch.degraded"
SKIPPED_EVENT = "ragwatch.attempt.skipped"
RESET_EVENT = "ragwatch.stream.reset"
DISCONNECTED_EVENT = "ragwatch.client.disconnected"
CONTENT_EVENT = "gen_ai.client.inference.operation.details"

T = TypeVar("T")

_PROPAGATOR = TraceContextTextMapPropagator()  # W3C traceparent / tracestate
_NO_OP_TRACER = trace.NoOpTracer()
_DEFAULT_PORTS = {"http": 80, "https": 443}


class Telemetry:
    """The tracer and the OTLP log handler of one service, and the SDK providers behind them.

    Without providers (export off) the tracer records nothing and there is no log handler.
    `capture_content` allows prompts, completions, questions and error messages in spans and
    logs.
    """

    def __init__(
        self,
        tracer_provider: TracerProvider | None = None,
        logger_provider: LoggerProvider | None = None,
        *,
        capture_content: bool = False,
    ) -> None:
        self.tracer_provider = tracer_provider
        self.logger_provider = logger_provider
        self.capture_content = capture_content
        self.tracer: trace.Tracer = (
            tracer_provider.get_tracer(TRACER_NAME, __version__)
            if tracer_provider is not None
            else _NO_OP_TRACER
        )
        self.log_handler: logging.Handler | None = (
            otel_log_handler(logger_provider) if logger_provider is not None else None
        )
        self._shut_down = False

    def shutdown(self, timeout_s: float = SHUTDOWN_TIMEOUT_S) -> None:
        """Detach the log handler, then flush and shut down both providers within timeout_s.

        What is still unsent after that is dropped: a collector that does not answer must not
        hold the service's shutdown, so the flush runs in a daemon thread that is abandoned.
        """
        if self._shut_down:
            return
        self._shut_down = True
        if self.log_handler is not None:
            logging.getLogger().removeHandler(self.log_handler)
        providers = [p for p in (self.tracer_provider, self.logger_provider) if p is not None]
        if not providers:
            return

        def shut_down() -> None:
            for provider in providers:
                try:
                    provider.shutdown()
                except Exception:
                    log.exception("could not shut down the %s", type(provider).__name__)

        worker = threading.Thread(target=shut_down, name="telemetry-shutdown", daemon=True)
        worker.start()
        worker.join(timeout_s)
        if worker.is_alive():
            log.warning(
                "telemetry did not flush within %.1f s; unsent spans and logs are dropped",
                timeout_s,
            )


def build_telemetry(
    settings: Settings,
    *,
    span_exporter: Callable[..., Any] | None = None,
    log_exporter: Callable[..., Any] | None = None,
    service_name: str = SERVICE_NAME,
) -> Telemetry:
    """A service's telemetry: OTLP/HTTP export of spans and logs when an endpoint is set.

    The exporters are made by calling `span_exporter` and `log_exporter` (the OTLP/HTTP ones by
    default) with `endpoint` and `timeout`. The resource's service.name (the API's unless
    `service_name` says otherwise), release and variant are what Loki indexes.
    """
    endpoint = (settings.otel_endpoint or "").rstrip("/")
    if not endpoint:
        return Telemetry(capture_content=settings.otel_capture_content)
    # The SDK's logs modules are experimental and may move: only an export imports them.
    from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
    from opentelemetry.sdk._logs import LoggerProvider
    from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": __version__,
            "release": settings.release,
            "variant": settings.variant,
            "deployment.environment.name": settings.environment,
            "deployment.environment": settings.environment,  # its deprecated name
        }
    )
    # Services own the providers and shut them down; no atexit hook of the SDK's own.
    tracer_provider = TracerProvider(resource=resource, sampler=SAMPLER, shutdown_on_exit=False)
    make_span_exporter = span_exporter or OTLPSpanExporter
    tracer_provider.add_span_processor(
        BatchSpanProcessor(
            make_span_exporter(endpoint=f"{endpoint}/v1/traces", timeout=EXPORT_TIMEOUT_S)
        )
    )
    logger_provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
    make_log_exporter = log_exporter or OTLPLogExporter
    logger_provider.add_log_record_processor(
        BatchLogRecordProcessor(
            make_log_exporter(endpoint=f"{endpoint}/v1/logs", timeout=EXPORT_TIMEOUT_S)
        )
    )
    return Telemetry(
        tracer_provider, logger_provider, capture_content=settings.otel_capture_content
    )


# I5: explicit context propagation


def in_context(events: Iterable[T], context: Context) -> Iterator[T]:
    """Iterate `events` with `context` attached during every step, the last one and a close
    included, and detached again before the step returns.

    Starlette iterates a streamed response's sync generator in its threadpool, one next() per
    hop, each in a fresh copy of the request's context: a span the generator makes current in
    one step is gone in the next, and detaching it there fails. So the context is captured
    once, at request start, and every step runs in it here; nothing leaks into the worker.
    """
    iterator = iter(events)
    try:
        while True:
            token = otel_context.attach(context)
            try:
                event = next(iterator)
            except StopIteration:
                return
            finally:
                otel_context.detach(token)
            yield event
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:  # a no-op once the events have run out
            token = otel_context.attach(context)
            try:
                close()
            finally:
                otel_context.detach(token)


def spanned(events: Iterable[T], span: Span, *, capture_content: bool = False) -> Iterator[T]:
    """Pass `events` on, then end `span` with them: when they run out, fail (an error on the
    span) or are closed before the end (a client that went away: a disconnect event)."""
    try:
        yield from events
    except GeneratorExit:
        note_disconnect(span)
        raise
    except Exception as exc:
        record_error(span, exc, capture_content=capture_content)
        raise
    finally:
        span.end()


def in_span(
    tracer: trace.Tracer,
    name: str,
    events: Callable[[Span], Iterable[T]],
    *,
    parent: Context,
    attributes: Mapping[str, Any] | None = None,
    capture_content: bool = False,
) -> Iterator[T]:
    """Iterate `events(span)` with `span` current at every step (in_context), ended with them.

    The span starts with the first step, as a child of `parent` (the context captured at
    request start): a stream whose body never starts leaves no span open.
    """
    span = tracer.start_span(name, context=parent, attributes=attributes)
    yield from in_context(
        spanned(events(span), span, capture_content=capture_content),
        trace.set_span_in_context(span, parent),
    )


def bind_context(fn: Callable[..., T]) -> Callable[..., T]:
    """`fn` bound to the calling thread's current context (active span, request id), for a
    thread pool, whose workers do not inherit it. Run each bound callable once at a time:
    one context cannot be entered twice at once."""
    return functools.partial(contextvars.copy_context().run, fn)


@contextmanager
def ending(span: Span) -> Iterator[Span]:
    """End `span` on the way out, unless it was ended already."""
    try:
        yield span
    finally:
        if span.is_recording():
            span.end()


# Attributes and events. Building them never raises into a request.


def _never_raises(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except Exception:
            log.exception("could not record telemetry (%s)", fn.__name__)
            return None

    return wrapper


def _attributes(build: Callable[..., Mapping[str, Any]], *args: Any) -> dict[str, Any]:
    try:
        return dict(build(*args))
    except Exception:
        log.exception("could not record telemetry (%s)", build.__name__)
        return {}


def genai_request_attributes(
    provider: str, model: str, temperature: float | None, max_tokens: int
) -> dict[str, Any]:
    """GenAI semantic conventions of a chat request to `provider`."""
    attributes: dict[str, Any] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": provider,
        "gen_ai.request.model": model,
        "gen_ai.request.max_tokens": max_tokens,
    }
    if temperature is not None:
        attributes["gen_ai.request.temperature"] = temperature
    return attributes


def genai_response_attributes(result: GenerationResult) -> dict[str, Any]:
    """GenAI semantic conventions of a completed generation, with its time to first token."""
    attributes: dict[str, Any] = {
        "gen_ai.response.model": result.model,
        "gen_ai.usage.input_tokens": result.usage.input_tokens,
        "gen_ai.usage.output_tokens": result.usage.output_tokens,
        "gen_ai.response.finish_reasons": (result.finish_reason,),
    }
    if result.ttft_s is not None:
        attributes["gen_ai.response.time_to_first_chunk"] = result.ttft_s
    return attributes


def server_attributes(base_url: str | None) -> dict[str, Any]:
    """server.address and server.port of the URL a provider calls; nothing without one."""
    if not base_url:
        return {}
    url = urlsplit(base_url)
    if not url.hostname:
        return {}
    attributes: dict[str, Any] = {"server.address": url.hostname}
    port = url.port or _DEFAULT_PORTS.get(url.scheme)
    if port is not None:
        attributes["server.port"] = port
    return attributes


def retrieval_attributes(retriever: str, k: int, index_version: str) -> dict[str, Any]:
    return {
        "ragwatch.retriever": retriever,
        "ragwatch.k": k,
        "ragwatch.index_version": index_version,
    }


@contextmanager
def stage_span(
    tracer: trace.Tracer,
    name: str,
    attributes: Mapping[str, Any] | None = None,
    *,
    capture_content: bool = False,
) -> Iterator[Span]:
    """A current span for one stage. An exception that escapes it is recorded by record_error,
    not by the SDK, which would put the exception's message in the span."""
    with tracer.start_as_current_span(
        name, attributes=attributes, record_exception=False, set_status_on_exception=False
    ) as span:
        try:
            yield span
        except Exception as exc:
            record_error(span, exc, capture_content=capture_content)
            raise


def retrieval_span(
    tracer: trace.Tracer,
    name: str,
    retriever: str,
    k: int,
    index_version: str,
    *,
    capture_content: bool = False,
) -> Any:
    """A stage span for a retrieval stage, with its retriever, k and index version."""
    attributes = _attributes(retrieval_attributes, retriever, k, index_version)
    return stage_span(tracer, name, attributes, capture_content=capture_content)


def start_attempt(
    tracer: trace.Tracer, provider: Provider, max_tokens: int, try_number: int
) -> Span:
    """The CLIENT span of one call to `provider`, a child of the current (generate) span."""
    attributes = {
        **_attributes(
            genai_request_attributes,
            provider.name,
            provider.model,
            provider.temperature,
            max_tokens,
        ),
        **_attributes(server_attributes, provider.base_url),
        "ragwatch.attempt.try": try_number,
    }
    return tracer.start_span(f"chat {provider.model}", kind=SpanKind.CLIENT, attributes=attributes)


def _exception_type(exc: BaseException) -> str:
    """The exception's type as the SDK names it: module.qualname, or the builtin's name."""
    module, name = type(exc).__module__, type(exc).__qualname__
    return f"{module}.{name}" if module and module != "builtins" else name


def error_summary(exc: BaseException) -> str:
    """What an error is, without what it says: its error type, HTTP status and cause's type."""
    parts = []
    error_type = getattr(exc, "error_type", None)
    if isinstance(error_type, str) and error_type:
        parts.append(error_type)
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        parts.append(f"HTTP {status_code}")
    if exc.__cause__ is not None:
        parts.append(f"caused by {type(exc.__cause__).__name__}")
    return ", ".join(parts)


def error_text(exc: BaseException, *, capture_content: bool = False) -> str:
    """What a log line says about `exc`: its type and message with content capture, otherwise
    error_summary(exc), or its type alone. Spans follow the same rule (record_error)."""
    if capture_content:
        return f"{type(exc).__name__}: {exc}"
    return error_summary(exc) or type(exc).__name__


def safe_stacktrace(exc: BaseException) -> str:
    """The traceback of `exc` with its last line reduced to the type and error_summary(exc).
    The frames show where it failed; their source lines are code, not data."""
    summary = error_summary(exc)
    last_line = f"{_exception_type(exc)}: {summary}" if summary else _exception_type(exc)
    frames = "".join(traceback.format_tb(exc.__traceback__))
    return f"Traceback (most recent call last):\n{frames}{last_line}"


def error_log_fields(
    exc: BaseException | None,
    *,
    capture_content: bool = False,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Keyword arguments for a log call about `exc`, under the rule of error_text.

    With content capture: logging's own traceback (exc_info). Otherwise the exception.type
    and exception.stacktrace (safe_stacktrace) fields, which the OTLP handler exports under
    those semantic-convention names.
    """
    fields = dict(extra or {})
    kwargs: dict[str, Any] = {}
    if exc is not None and capture_content:
        kwargs["exc_info"] = exc
    elif exc is not None:
        fields["exception.type"] = _exception_type(exc)
        fields["exception.stacktrace"] = safe_stacktrace(exc)
    if fields:
        kwargs["extra"] = fields
    return kwargs


@_never_raises
def record_error(
    span: Span,
    exc: BaseException,
    error_type: str | None = None,
    *,
    capture_content: bool = False,
) -> None:
    """Mark `span` failed by `exc`: status ERROR, the exception event, and error.type.

    The exception's message and the last line of its stack trace are recorded only with
    content capture; otherwise they are replaced by error_summary(exc).
    """
    if capture_content:
        span.record_exception(exc)
        description = f"{type(exc).__name__}: {exc}"
    else:
        summary = error_summary(exc)
        span.add_event(
            "exception",
            {
                "exception.type": _exception_type(exc),
                "exception.message": summary,
                "exception.stacktrace": safe_stacktrace(exc),
            },
        )
        description = f"{type(exc).__name__}: {summary}" if summary else type(exc).__name__
    span.set_status(Status(StatusCode.ERROR, description))
    span.set_attribute("error.type", error_type or type(exc).__qualname__)


@_never_raises
def note_degradation(span: Span, reason: str) -> None:
    span.add_event(DEGRADED_EVENT, {"ragwatch.degradation.reason": reason})


@_never_raises
def note_disconnect(span: Span) -> None:
    """The consumer stopped before the end: the client went away mid-stream."""
    span.add_event(DISCONNECTED_EVENT)


@_never_raises
def note_skipped_attempt(span: Span, provider: str, model: str, reason: str) -> None:
    """A provider the router refused before calling it (open circuit, quota, rate limit)."""
    span.add_event(
        SKIPPED_EVENT,
        {
            "ragwatch.attempt.provider": provider,
            "ragwatch.attempt.model": model,
            "ragwatch.attempt.outcome": "skipped",
            "error.type": reason,
        },
    )


@_never_raises
def note_reset(span: Span, reason: str) -> None:
    """The client was told to discard the streamed text: another provider takes over."""
    span.add_event(RESET_EVENT, {"ragwatch.reset.reason": reason})


@_never_raises
def describe_attempt(span: Span, result: GenerationResult) -> None:
    span.set_attributes({**genai_response_attributes(result), "ragwatch.attempt.outcome": "ok"})


@_never_raises
def describe_failed_attempt(
    span: Span, exc: BaseException, error_type: str, *, capture_content: bool = False
) -> None:
    record_error(span, exc, error_type, capture_content=capture_content)
    span.set_attribute("ragwatch.attempt.outcome", "error")


@_never_raises
def describe_cancelled_attempt(span: Span) -> None:
    """A call abandoned mid-stream, because the client went away."""
    span.set_attribute("ragwatch.attempt.outcome", "cancelled")


@_never_raises
def summarise_generation(span: Span, result: GenerationResult | None, calls: int) -> None:
    """The generate span's own summary of the answer, as ragwatch.generation.* attributes.

    The GenAI attributes, usage included, stay on the CLIENT spans of the provider calls, so
    a backend that sums gen_ai.usage.* over a trace counts each call once.
    """
    attributes: dict[str, Any] = {"ragwatch.generation.attempts": calls}
    if result is not None:
        attributes.update(
            {
                "ragwatch.generation.provider": result.provider,
                "ragwatch.generation.model": result.model,
                "ragwatch.generation.finish_reason": result.finish_reason,
                "ragwatch.generation.input_tokens": result.usage.input_tokens,
                "ragwatch.generation.output_tokens": result.usage.output_tokens,
            }
        )
    span.set_attributes(attributes)


@_never_raises
def record_content(
    span: Span, system: str, user: str, answer: str | None, finish_reason: str | None
) -> None:
    """Prompt and completion as a GenAI event; only called when content capture is on."""
    attributes = {
        "gen_ai.operation.name": "chat",
        "gen_ai.system_instructions": json.dumps(
            [{"type": "text", "content": system}], ensure_ascii=False
        ),
        "gen_ai.input.messages": json.dumps(
            [{"role": "user", "parts": [{"type": "text", "content": user}]}], ensure_ascii=False
        ),
    }
    if answer is not None:
        attributes["gen_ai.output.messages"] = json.dumps(
            [
                {
                    "role": "assistant",
                    "parts": [{"type": "text", "content": answer}],
                    "finish_reason": finish_reason,
                }
            ],
            ensure_ascii=False,
        )
    span.add_event(CONTENT_EVENT, attributes)


# The request span


def _method(scope: Mapping[str, Any]) -> str:
    method = scope.get("method", "")
    return method if method in HTTP_METHODS else "_OTHER"


def _span_name(method: str, route: str | None = None) -> str:
    """`METHOD /route`, or just `METHOD`; an unknown method is HTTP (HTTP conventions)."""
    name = "HTTP" if method == "_OTHER" else method
    return f"{name} {route}" if route else name


def _with_header(message: dict, name: bytes, value: str) -> dict:
    return {**message, "headers": [*message.get("headers", ()), (name, value.encode("latin-1"))]}


class RequestTracingMiddleware:
    """A SERVER span around every HTTP request, continuing an incoming W3C traceparent.

    Plain ASGI, added after HttpMetricsMiddleware so that it wraps it: the span is current
    while the request duration is observed, and the latency exemplar carries its trace id.
    The span is named `METHOD /route-template` once the router has matched the route. A
    recorded span's trace id goes back in X-Trace-ID (and into the request state, for the 500
    handler). Requests to `untraced_paths` pass through without a span.
    `on_complete(scope, status, seconds)` runs at the end with the span still current.
    """

    def __init__(
        self,
        app: Any,
        telemetry: Callable[[], Telemetry | None],
        on_complete: Callable[[Mapping[str, Any], int, float], None] | None = None,
        untraced_paths: frozenset[str] = UNTRACED_PATHS,
    ) -> None:
        self.app = app
        self._telemetry = telemetry
        self._on_complete = on_complete
        self._untraced_paths = untraced_paths

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http" or scope.get("path") in self._untraced_paths:
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        telemetry = self._current_telemetry()
        capture_content = telemetry.capture_content if telemetry is not None else False
        span, trace_id = self._start(scope, telemetry)
        status = 500  # an exception that escapes the app is answered with a 500 further out
        failed = False

        async def send_with_trace_id(message: dict) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                if trace_id is not None:
                    message = _with_header(message, b"x-trace-id", trace_id)
            await send(message)

        with trace.use_span(span, record_exception=False, set_status_on_exception=False):
            try:
                await self.app(scope, receive, send_with_trace_id)
            except Exception as exc:
                failed = True
                record_error(span, exc, capture_content=capture_content)
                # Logged here, with the span current, so the traceback carries its trace id.
                request_id = scope.get("state", {}).get("request_id")
                log.error(
                    "request failed: %s %s",
                    scope.get("method", ""),
                    scope.get("path", ""),
                    **error_log_fields(
                        exc,
                        capture_content=capture_content,
                        extra={"request_id": request_id} if request_id else None,
                    ),
                )
                raise
            finally:
                self._finish(span, scope, status, failed, time.perf_counter() - started)

    def _current_telemetry(self) -> Telemetry | None:
        try:
            return self._telemetry()
        except Exception:
            log.exception("could not read the telemetry")
            return None

    def _start(self, scope: dict, telemetry: Telemetry | None) -> tuple[Span, str | None]:
        try:
            tracer = telemetry.tracer if telemetry is not None else _NO_OP_TRACER
            headers = {
                name.decode("latin-1"): value.decode("latin-1")
                for name, value in scope.get("headers", ())
            }
            method = _method(scope)
            attributes = {
                "http.request.method": method,
                "url.path": scope.get("path", ""),
                "url.scheme": scope.get("scheme", "http"),
            }
            if method == "_OTHER":
                attributes["http.request.method_original"] = scope.get("method", "")
            # The caller's traceparent, if any, else whatever is current (nothing, at the edge
            # of the app; a span of whoever wraps it, otherwise).
            parent = _PROPAGATOR.extract(headers, context=otel_context.get_current())
            span = tracer.start_span(
                _span_name(method), context=parent, kind=SpanKind.SERVER, attributes=attributes
            )
            if not span.is_recording():  # nothing is exported, so no trace to point at
                return span, None
            trace_id = trace.format_trace_id(span.get_span_context().trace_id)
            scope.setdefault("state", {})["trace_id"] = trace_id
            return span, trace_id
        except Exception:
            log.exception("could not start the request span")
            return trace.INVALID_SPAN, None

    def _finish(self, span: Span, scope: dict, status: int, failed: bool, seconds: float) -> None:
        try:
            route = route_template(scope)
            if route != UNMATCHED_ROUTE:
                span.update_name(_span_name(_method(scope), route))
                span.set_attribute("http.route", route)
            span.set_attribute("http.response.status_code", status)
            request_id = scope.get("state", {}).get("request_id")
            if request_id:
                span.set_attribute("ragwatch.request_id", request_id)
            if status >= 500 and not failed:  # a 4xx is the client's error, not the server's
                span.set_status(Status(StatusCode.ERROR))
                span.set_attribute("error.type", str(status))
        except Exception:
            log.exception("could not describe the request span")
        if self._on_complete is not None:
            try:
                self._on_complete(scope, status, seconds)
            except Exception:
                log.exception("could not log the request")
        span.end()
