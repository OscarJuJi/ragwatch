"""Logs of the API process (design §7.3): JSON lines on stdout and, with export on, OTLP to Loki.

Every line carries the trace and span ids of the span active where the record was made, the
request id of the HTTP request being served (from the REQUEST_ID contextvar, which the request
middleware sets) and the service's release and variant. Exported records carry the trace and
span ids in the OTLP record itself, and the request id and any extra fields as attributes:
Loki keeps them as structured metadata (its labels are the resource's service.name, release
and variant).
"""

from __future__ import annotations

import functools
import json
import logging
import sys
import warnings
from collections.abc import Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, TextIO

from opentelemetry import trace

if TYPE_CHECKING:
    from opentelemetry.sdk._logs import LoggerProvider

# The X-Request-ID of the request being served; None outside a request.
REQUEST_ID: ContextVar[str | None] = ContextVar("ragwatch_request_id", default=None)

# Kept at WARNING: per-request INFO lines of HTTP clients (an Ollama call each, the OTLP
# exporter's own posts), the database driver, the OpenTelemetry SDK, and uvicorn's access
# log, which would add a line per Prometheus scrape and healthcheck; /v1/ask has its own
# access record (ragwatch.access).
QUIET_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "requests",
    "psycopg",
    "opentelemetry",
    "uvicorn.access",
)
# Configured by uvicorn with plain-text handlers of their own; they propagate to ours instead.
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")

# What every LogRecord has; anything else on a record came in through `extra`.
_RECORD_ATTRIBUTES = frozenset(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {
    "message",
    "asctime",
    "taskName",
}


class RequestIdFilter(logging.Filter):
    """Put the request id of the request being served on each record, unless it has one."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "request_id", None) is None:
            request_id = REQUEST_ID.get()
            if request_id is not None:
                record.request_id = request_id
        return True


class DropColorMessage(logging.Filter):
    """Remove uvicorn's `color_message` field: a copy of the message with terminal colour codes."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.__dict__.pop("color_message", None)
        return True


class ExcludeLoggers(logging.Filter):
    """Drop the records of a logger tree: the OpenTelemetry SDK's own, from the OTLP handler,
    where an export failure would otherwise feed itself."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name

    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name == self._name or record.name.startswith(f"{self._name}."))


class JsonFormatter(logging.Formatter):
    """One JSON object per record: ts, level, logger, message, trace_id, span_id, request_id,
    release and variant, then the record's extra fields and any exception."""

    def __init__(self, *, release: str, variant: str) -> None:
        super().__init__()
        self._service = {"release": release, "variant": variant}

    def format(self, record: logging.LogRecord) -> str:
        # Handlers run in the thread that logs, so the active span is the record's own.
        context = trace.get_current_span().get_span_context()
        valid = context.is_valid
        line: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": trace.format_trace_id(context.trace_id) if valid else None,
            "span_id": trace.format_span_id(context.span_id) if valid else None,
            "request_id": getattr(record, "request_id", None) or REQUEST_ID.get(),
            **self._service,
        }
        for name, value in vars(record).items():
            if name not in _RECORD_ATTRIBUTES and name not in line:
                line[name] = value
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            line["stack"] = self.formatStack(record.stack_info)
        return json.dumps(line, ensure_ascii=False, default=str)


@functools.cache
def _safe_logging_handler() -> type[logging.Handler]:
    """The SDK's LoggingHandler, made never to raise into the code that logs.

    Imported here, on first use: the SDK's logs modules are experimental and may move, and
    only an export needs them, so the API and the CLI run without them when export is off.
    """
    from opentelemetry.sdk._logs import LoggingHandler

    class SafeLoggingHandler(LoggingHandler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                super().emit(record)
            except Exception:  # an exporter or processor bug: the request goes on
                self.handleError(record)

    return SafeLoggingHandler


def otel_log_handler(logger_provider: LoggerProvider) -> logging.Handler:
    """A handler that turns records into OTLP log records on `logger_provider`.

    The SDK's LoggingHandler sets each record's trace and span ids from the active span, and
    its extra fields as attributes; the request id is added as one. A failure while emitting
    goes to logging's handleError instead of the caller. The SDK marks this handler deprecated
    in favour of the opentelemetry-instrumentation-logging package, which is not a
    dependency, so its notice is silenced here, where the handler is made.
    """
    handler_class = _safe_logging_handler()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="`LoggingHandler` in `opentelemetry-sdk` is deprecated",
            category=DeprecationWarning,
        )
        handler = handler_class(logger_provider=logger_provider)
    handler.addFilter(RequestIdFilter())
    handler.addFilter(DropColorMessage())
    handler.addFilter(ExcludeLoggers("opentelemetry"))
    return handler


def configure_logging(
    *,
    release: str,
    variant: str,
    handler: logging.Handler | None = None,
    stream: TextIO | None = None,
) -> Callable[[], None]:
    """Log INFO and up as JSON lines on stdout (or `stream`), and through `handler` (OTLP).

    Libraries stay at WARNING (QUIET_LOGGERS), and uvicorn's loggers lose their plain-text
    handlers and propagate to these instead. Returns the function that undoes all of it.
    """
    root = logging.getLogger()
    json_handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    json_handler.setFormatter(JsonFormatter(release=release, variant=variant))
    json_handler.addFilter(RequestIdFilter())
    json_handler.addFilter(DropColorMessage())
    added = [json_handler] if handler is None else [json_handler, handler]
    levels = {name: logging.getLogger(name).level for name in ("", *QUIET_LOGGERS)}
    uvicorn = {
        name: (list(logging.getLogger(name).handlers), logging.getLogger(name).propagate)
        for name in UVICORN_LOGGERS
    }

    root.setLevel(logging.INFO)
    for added_handler in added:
        root.addHandler(added_handler)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in UVICORN_LOGGERS:
        logger = logging.getLogger(name)
        for own in list(logger.handlers):
            logger.removeHandler(own)
        logger.propagate = True

    def restore() -> None:
        for added_handler in added:
            root.removeHandler(added_handler)
        for name, level in levels.items():
            logging.getLogger(name).setLevel(level)
        for name, (handlers, propagate) in uvicorn.items():
            logger = logging.getLogger(name)
            for own in handlers:
                logger.addHandler(own)
            logger.propagate = propagate

    return restore
