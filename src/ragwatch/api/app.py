"""HTTP API: ask, feedback, health checks, metrics and a minimal UI."""

from __future__ import annotations

import json
import logging
import re
import secrets
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from opentelemetry import context as otel_context
from opentelemetry import trace

from ragwatch import __version__
from ragwatch.api.schemas import AskBody, AskResponse, FeedbackBody, to_response
from ragwatch.config import Settings
from ragwatch.generation.providers.base import TextDelta
from ragwatch.generation.router import Reset
from ragwatch.index.holder import NoActiveIndex
from ragwatch.observability.logs import REQUEST_ID, configure_logging
from ragwatch.observability.metrics import HttpMetricsMiddleware, route_template
from ragwatch.observability.tracing import RequestTracingMiddleware, build_telemetry, in_span
from ragwatch.pipeline import AskResult, Finished, PipelineEvent, Started
from ragwatch.services import Services, build_services

log = logging.getLogger(__name__)
access_log = logging.getLogger("ragwatch.access")

STATIC_DIR = Path(__file__).parent / "static"
_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _sse(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _recorded(
    events: Iterator[PipelineEvent], record: Callable[[AskResult], None]
) -> Iterator[PipelineEvent]:
    """Pass the events on, recording the result before the final event leaves.

    Closed early (a client gone mid-stream), it closes the events at once, so that their
    spans end before the span around them.
    """
    try:
        for event in events:
            if isinstance(event, Finished):
                record(event.result)  # never raises
            yield event
    finally:
        close = getattr(events, "close", None)
        if close is not None:  # a no-op once the events have run out
            close()


def _describe_answer(
    span: trace.Span, state: Any, result: AskResult, capture_content: bool
) -> None:
    """The answer's outcome on the pipeline span, and in the fields of its access record."""
    try:
        degraded = list(result.degraded)
        span.set_attributes(
            {
                "ragwatch.degraded": degraded,
                "ragwatch.generated": result.generated,
                "ragwatch.prompt_version": result.prompt_version,
                "ragwatch.index_version": result.index_version,
            }
        )
        fields = {
            "provider": result.provider or "none",
            "degraded": degraded,
            "index_version": result.index_version,
        }
        if capture_content:
            fields["question"] = result.question
        state.access_fields = fields
    except Exception:
        log.exception("could not describe the answer")


def _log_access(scope: Mapping[str, Any], status: int, seconds: float) -> None:
    """One access record per /v1/ask request, logged inside its server span."""
    route = route_template(scope)
    if route != "/v1/ask":
        return
    state = scope.get("state", {})
    method = scope.get("method", "")
    latency_ms = round(seconds * 1000, 1)
    fields = {"route": route, "method": method, "status": status, "latency_ms": latency_ms}
    if state.get("request_id"):
        fields["request_id"] = state["request_id"]
    access_log.info(
        "%s %s %d in %.1f ms",
        method,
        route,
        status,
        latency_ms,
        extra={**fields, **state.get("access_fields", {})},
    )


def _event_stream(events: Iterator[PipelineEvent]) -> Iterator[str]:
    try:
        for event in events:
            if isinstance(event, Started):
                yield _sse("meta", {"request_id": event.request_id})
            elif isinstance(event, TextDelta):
                yield _sse("delta", {"text": event.text})
            elif isinstance(event, Reset):
                yield _sse("reset", {"reason": event.reason})
            elif isinstance(event, Finished):
                yield _sse("final", to_response(event.result).model_dump(mode="json"))
    except NoActiveIndex as exc:
        yield _sse("error", {"detail": str(exc)})
    except Exception:
        log.exception("streaming request failed")
        yield _sse("error", {"detail": "internal error"})


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    settings = settings or (services.settings if services is not None else Settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is not None:
            app.state.services = services
            yield
            return
        # The API process: its own telemetry, and logs as JSON lines (and OTLP, with export on).
        telemetry = build_telemetry(settings)
        restore_logging = configure_logging(
            release=settings.release, variant=settings.variant, handler=telemetry.log_handler
        )
        try:
            app.state.services = build_services(settings, telemetry=telemetry)
        except BaseException:
            telemetry.shutdown()
            restore_logging()
            raise
        try:
            yield
        finally:
            app.state.services.close()  # the telemetry last
            restore_logging()

    app = FastAPI(title="RAGWatch", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_id_header(request: Request, call_next):
        supplied = request.headers.get("x-request-id", "")
        request.state.request_id = supplied if _REQUEST_ID.match(supplied) else uuid.uuid4().hex
        token = REQUEST_ID.set(request.state.request_id)  # for every log record of the request
        try:
            response = await call_next(request)
        finally:
            REQUEST_ID.reset(token)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    def current_services() -> Services | None:
        return getattr(app.state, "services", None)

    # Added after request_id_header, so it wraps it: it times and counts every request.
    app.add_middleware(
        HttpMetricsMiddleware, metrics=lambda: getattr(current_services(), "metrics", None)
    )
    # Added last, so it wraps the metrics too: their latency exemplars get its trace id.
    app.add_middleware(
        RequestTracingMiddleware,
        telemetry=lambda: getattr(current_services(), "telemetry", None),
        on_complete=_log_access,
    )

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception) -> JSONResponse:
        # Runs in the outermost middleware, after request_id_header was skipped by the
        # exception, so the headers are set here. The server still logs the traceback.
        request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex
        headers = {"X-Request-ID": request_id}
        trace_id = getattr(request.state, "trace_id", None)
        if trace_id:
            headers["X-Trace-ID"] = trace_id
        return JSONResponse({"detail": "internal error"}, status_code=500, headers=headers)

    def services_of(request: Request) -> Services:
        return request.app.state.services

    def require_api_key(request: Request, authorization: str | None = Header(default=None)) -> None:
        keys = services_of(request).settings.api_key_set
        if not keys:
            return
        token = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
        # Compare bytes: compare_digest raises TypeError on non-ASCII str, which would be a 500.
        supplied = token.encode("utf-8")
        if not any(secrets.compare_digest(supplied, key.encode("utf-8")) for key in keys):
            raise HTTPException(
                status_code=401,
                detail="invalid or missing API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.post("/v1/ask", response_model=AskResponse, dependencies=[Depends(require_api_key)])
    def ask(body: AskBody, request: Request):
        current = services_of(request)
        telemetry = current.telemetry
        request_id = request.state.request_id
        run = current.pipeline.run(body.question, provider=body.provider, request_id=request_id)

        def recorded(span: trace.Span) -> Iterator[PipelineEvent]:
            def record(result: AskResult) -> None:
                current.metrics.record_ask(result)  # never raises
                _describe_answer(span, request.state, result, telemetry.capture_content)

            return _recorded(run, record)

        # The context is captured here, inside the server span. The pipeline span starts with
        # the first step under it, and is current for every step: the stream's steps run one
        # per threadpool hop, so the context is attached to each of them explicitly (decision
        # I5), the last one, which records, included.
        events = in_span(
            telemetry.tracer,
            "pipeline",
            recorded,
            parent=otel_context.get_current(),
            attributes={"ragwatch.request_id": request_id, "ragwatch.stream": body.stream},
            capture_content=telemetry.capture_content,
        )
        if body.stream:
            return StreamingResponse(
                _event_stream(events),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        result = None
        try:
            for event in events:  # to the end, so that the pipeline span ends here
                if isinstance(event, Finished):
                    result = event.result
        except NoActiveIndex as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if result is None:
            raise HTTPException(status_code=500, detail="the pipeline ended without a result")
        return to_response(result)

    @app.post("/v1/feedback", status_code=204, dependencies=[Depends(require_api_key)])
    def feedback(body: FeedbackBody, request: Request) -> Response:
        current = services_of(request)
        try:
            variant = current.request_log.add_feedback(body.request_id, body.rating, body.reason)
        except psycopg.OperationalError as exc:  # also psycopg_pool.PoolTimeout
            # Only "unreachable" is a 503; other database errors are 500s, not retry hints.
            log.warning("feedback store unavailable: %r", exc)
            raise HTTPException(status_code=503, detail="feedback store unavailable") from exc
        if variant is None:
            raise HTTPException(status_code=404, detail="unknown request_id")
        # The variant that answered the rated request, which need not be this instance's.
        current.metrics.record_feedback(body.rating, variant)
        return Response(status_code=204)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request) -> JSONResponse:
        current = services_of(request)
        checks = {
            "database": current.db_ready(),
            "index": current.index_ready(),
            "providers": current.router.available(),
            "warm": current.warm_ready(),
        }
        ready = (
            checks["database"] and checks["index"] and bool(checks["providers"]) and checks["warm"]
        )
        status = "ready" if ready else "not_ready"
        body: dict[str, Any] = {"status": status, **checks}
        if current.faults.active:  # an injected fault is never silent
            body["faults"] = current.faults.describe()
        return JSONResponse(body, status_code=200 if ready else 503)

    @app.get("/metrics", include_in_schema=False)
    def metrics(request: Request) -> Response:
        """Prometheus exposition; OpenMetrics with exemplars when the scraper asks for it."""
        body, content_type = services_of(request).metrics.render(request.headers.get("accept"))
        return Response(body, media_type=content_type)

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    return app
