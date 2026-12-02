import io
import json
import logging
import os
import subprocess
import sys
import textwrap
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk._logs import LoggerProvider, LogRecordProcessor
from opentelemetry.sdk.trace import TracerProvider

from ragwatch.api import app as app_module
from ragwatch.config import Settings
from ragwatch.generation.limits import CircuitBreaker
from ragwatch.generation.pricing import Price
from ragwatch.generation.providers.base import ProviderError
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.generation.router import ProviderRouter, ProviderSlot
from ragwatch.index.embed import EmbeddingError, HashingEmbedder
from ragwatch.observability.logs import (
    QUIET_LOGGERS,
    REQUEST_ID,
    JsonFormatter,
    configure_logging,
    otel_log_handler,
)
from ragwatch.retrieval.config import RetrievalConfig
from ragwatch.retrieval.hybrid import HybridRetriever
from ragwatch.services import Services
from tests.support.api import make_client
from tests.support.pipeline import InMemoryRequestLog, make_pipeline, make_router
from tests.support.retrieval import build_sample_index
from tests.support.telemetry import in_memory_telemetry, ollama, traced_client

QUESTION = "Is emotion recognition in the workplace prohibited?"
LINE_FIELDS = {
    "ts",
    "level",
    "logger",
    "message",
    "trace_id",
    "span_id",
    "request_id",
    "release",
    "variant",
}


def json_logger(name, stream, handler=None):
    """A logger of its own, writing JSON lines to `stream` (and to `handler`), not propagating."""
    logger = logging.getLogger(name)
    logger.handlers.clear()
    json_handler = logging.StreamHandler(stream)
    json_handler.setFormatter(JsonFormatter(release="abc1234", variant="canary"))
    logger.addHandler(json_handler)
    if handler is not None:
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def lines(stream):
    return [json.loads(line) for line in stream.getvalue().splitlines()]


@pytest.fixture
def isolated_logging():
    """Undo whatever a test does to the root and library loggers."""
    root = logging.getLogger()
    names = ("", *QUIET_LOGGERS, "uvicorn", "uvicorn.error")
    saved = {
        name: (logging.getLogger(name).level, list(logging.getLogger(name).handlers))
        for name in names
    }
    propagate = {name: logging.getLogger(name).propagate for name in names[1:]}
    yield root
    for name, (level, handlers) in saved.items():
        logger = logging.getLogger(name)
        logger.setLevel(level)
        logger.handlers[:] = handlers
    for name, value in propagate.items():
        logging.getLogger(name).propagate = value


# The JSON lines


def test_a_record_is_one_json_line_with_trace_span_and_request_ids():
    stream = io.StringIO()
    logger = json_logger("tests.logs.json", stream)
    tracer = TracerProvider(shutdown_on_exit=False).get_tracer("tests")
    token = REQUEST_ID.set("req-logs-0001")
    try:
        with tracer.start_as_current_span("work") as span:
            logger.info("answered %s", "fast", extra={"route": "/v1/ask", "status": 200})
    finally:
        REQUEST_ID.reset(token)
    (line,) = lines(stream)
    assert LINE_FIELDS <= set(line)
    context = span.get_span_context()
    assert line["trace_id"] == format(context.trace_id, "032x")
    assert line["span_id"] == format(context.span_id, "016x")
    assert line["request_id"] == "req-logs-0001"
    assert (line["level"], line["logger"], line["message"]) == (
        "INFO",
        "tests.logs.json",
        "answered fast",
    )
    assert (line["release"], line["variant"]) == ("abc1234", "canary")
    assert (line["route"], line["status"]) == ("/v1/ask", 200)  # extra fields are kept
    assert datetime.fromisoformat(line["ts"]).utcoffset().total_seconds() == 0


def test_outside_a_request_and_a_span_the_ids_are_null():
    stream = io.StringIO()
    json_logger("tests.logs.outside", stream).warning("starting")
    (line,) = lines(stream)
    assert line["trace_id"] is None and line["span_id"] is None and line["request_id"] is None
    assert line["level"] == "WARNING"


def test_an_exception_is_kept_in_its_line():
    stream = io.StringIO()
    logger = json_logger("tests.logs.exception", stream)
    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("failed")
    (line,) = lines(stream)
    assert line["message"] == "failed" and "ValueError: boom" in line["exception"]


# Export through OpenTelemetry


def test_exported_records_carry_the_span_context_and_the_request_id():
    otel = in_memory_telemetry()
    logger = json_logger("tests.logs.otel", io.StringIO(), otel.telemetry.log_handler)
    token = REQUEST_ID.set("req-logs-0002")
    try:
        with otel.telemetry.tracer.start_as_current_span("work") as span:
            logger.info("answered", extra={"route": "/v1/ask"})
    finally:
        REQUEST_ID.reset(token)
    (exported,) = otel.logs.get_finished_logs()
    record = exported.log_record
    assert record.body == "answered" and record.severity_text == "INFO"
    assert record.trace_id == span.get_span_context().trace_id
    assert record.span_id == span.get_span_context().span_id
    assert record.attributes["request_id"] == "req-logs-0002"
    assert record.attributes["route"] == "/v1/ask"
    # Loki makes trace_id and span_id structured metadata from the record itself; the same
    # names as attributes would clash with them.
    assert "trace_id" not in record.attributes and "span_id" not in record.attributes
    assert exported.resource.attributes["service.name"] == "ragwatch-api"


def test_the_sdk_own_records_are_not_exported():
    otel = in_memory_telemetry()
    logger = json_logger("opentelemetry.sdk.tests", io.StringIO(), otel.telemetry.log_handler)
    logger.warning("export failed")  # would feed itself through a failing exporter
    assert otel.logs.get_finished_logs() == ()


# Logging configuration of the API process


def test_configure_logging_writes_json_lines_quiets_libraries_and_is_undone(isolated_logging):
    root = isolated_logging
    otel = in_memory_telemetry()
    stream = io.StringIO()
    before = list(root.handlers)
    restore = configure_logging(
        release="abc1234", variant="canary", handler=otel.telemetry.log_handler, stream=stream
    )
    try:
        assert otel.telemetry.log_handler in root.handlers and root.level == logging.INFO
        logging.getLogger("ragwatch.tests").info("kept")
        logging.getLogger("httpx").info("HTTP Request: POST http://127.0.0.1:11434/api/chat")
        logging.getLogger("httpx").warning("loud enough")
        assert all(logging.getLogger(name).level == logging.WARNING for name in QUIET_LOGGERS)
        assert {"httpx", "httpcore", "opentelemetry", "uvicorn.access"} <= set(QUIET_LOGGERS)
    finally:
        restore()
    messages = [line["message"] for line in lines(stream)]
    assert messages == ["kept", "loud enough"]
    assert [r.log_record.body for r in otel.logs.get_finished_logs()] == messages
    assert root.handlers == before
    assert logging.getLogger("httpx").level == logging.NOTSET


def test_uvicorn_logs_become_json_lines_too(isolated_logging):
    uvicorn = logging.getLogger("uvicorn")
    plain = logging.StreamHandler(io.StringIO())
    uvicorn.handlers[:] = [plain]  # as uvicorn's own logging config leaves it
    uvicorn.propagate = False
    stream = io.StringIO()
    restore = configure_logging(release="dev", variant="stable", stream=stream)
    try:
        logging.getLogger("uvicorn.error").info("Application startup complete.")
    finally:
        restore()
    (line,) = lines(stream)
    assert line["logger"] == "uvicorn.error" and line["message"] == "Application startup complete."
    assert uvicorn.handlers == [plain] and uvicorn.propagate is False


def test_uvicorn_colour_codes_stay_out_of_lines_and_exports(isolated_logging):
    otel = in_memory_telemetry()
    stream = io.StringIO()
    restore = configure_logging(
        release="dev", variant="stable", handler=otel.telemetry.log_handler, stream=stream
    )
    try:
        logging.getLogger("uvicorn.error").info(
            "Uvicorn running on %s",
            "http://0.0.0.0:8000",
            extra={"color_message": "Uvicorn running on \x1b[1m%s\x1b[0m"},
        )
    finally:
        restore()
    (line,) = lines(stream)
    assert line["message"] == "Uvicorn running on http://0.0.0.0:8000"
    assert "color_message" not in line
    (exported,) = otel.logs.get_finished_logs()
    assert "color_message" not in exported.log_record.attributes


# The access record of /v1/ask


def access_lines(stream):
    return [line for line in lines(stream) if line["logger"] == "ragwatch.access"]


@pytest.mark.parametrize("stream_answer", [False, True])
def test_one_access_record_per_ask_with_its_outcome_and_ids(isolated_logging, stream_answer):
    otel = traced_client()
    stream = io.StringIO()
    restore = configure_logging(
        release="test", variant="stable", handler=otel.telemetry.log_handler, stream=stream
    )
    try:
        with otel.client:
            response = otel.client.post(
                "/v1/ask",
                json={"question": QUESTION, "stream": stream_answer},
                headers={"X-Request-ID": "req-access-0001"},
            )
            assert otel.client.get("/healthz").status_code == 200  # no access record
    finally:
        restore()
    assert response.status_code == 200
    (line,) = access_lines(stream)
    assert line["level"] == "INFO"
    assert (line["route"], line["method"], line["status"]) == ("/v1/ask", "POST", 200)
    assert line["latency_ms"] > 0
    assert (line["provider"], line["degraded"], line["index_version"]) == ("ollama", [], "v-test")
    (server,) = [s for s in otel.spans.get_finished_spans() if s.name == "POST /v1/ask"]
    assert line["trace_id"] == response.headers["x-trace-id"]
    assert line["span_id"] == format(server.context.span_id, "016x")
    assert line["request_id"] == "req-access-0001"
    assert "question" not in line and QUESTION not in stream.getvalue()
    (exported,) = [r for r in otel.logs.get_finished_logs() if r.log_record.attributes.get("route")]
    assert exported.log_record.trace_id == server.context.trace_id
    assert exported.log_record.span_id == server.context.span_id
    assert exported.log_record.attributes["request_id"] == "req-access-0001"
    assert exported.log_record.attributes["provider"] == "ollama"


def test_the_access_record_has_the_question_only_when_capture_is_on(isolated_logging):
    otel = traced_client(capture_content=True)
    stream = io.StringIO()
    restore = configure_logging(release="test", variant="stable", stream=stream)
    try:
        with otel.client:
            assert otel.client.post("/v1/ask", json={"question": QUESTION}).status_code == 200
    finally:
        restore()
    (line,) = access_lines(stream)
    assert line["question"] == QUESTION


class ExplodingPipeline:
    def __init__(self, router):
        self.router = router

    def run(self, question, provider=None, request_id=None):
        raise RuntimeError(f"unexpected failure for {question}")


def test_a_failed_ask_still_has_an_access_record(isolated_logging):
    otel = in_memory_telemetry()
    client, _ = make_client(
        pipeline=ExplodingPipeline(make_router(ollama())),
        telemetry=otel.telemetry,
        raise_server_exceptions=False,
    )
    stream = io.StringIO()
    restore = configure_logging(release="test", variant="stable", stream=stream)
    try:
        with client:
            assert client.post("/v1/ask", json={"question": QUESTION}).status_code == 500
    finally:
        restore()
    (line,) = access_lines(stream)
    assert (line["route"], line["status"]) == ("/v1/ask", 500)
    assert "provider" not in line  # no answer, so nothing to say about one


def test_the_api_process_configures_logging_for_its_lifetime(monkeypatch, isolated_logging):
    root = isolated_logging
    telemetries = []

    def fake_build_services(settings, *, telemetry=None, **options):
        telemetries.append(telemetry)
        pipeline = make_pipeline(ollama())
        return Services(
            settings=settings,
            pipeline=pipeline,
            router=pipeline.router,
            request_log=InMemoryRequestLog(),
            db_ready=lambda: True,
            index_ready=lambda: True,
            telemetry=telemetry,
        )

    monkeypatch.setattr(app_module, "build_services", fake_build_services)
    before = list(root.handlers)
    with TestClient(app_module.create_app(Settings(_env_file=None))) as client:
        added = [handler for handler in root.handlers if handler not in before]
        assert len(added) == 1 and isinstance(added[0].formatter, JsonFormatter)
        assert root.level == logging.INFO
        assert client.get("/healthz").status_code == 200
    assert root.handlers == before  # undone at shutdown
    (telemetry,) = telemetries
    assert telemetry.log_handler is None  # no endpoint, so no export


# Round 2


class FailingProcessor(LogRecordProcessor):
    def on_emit(self, log_record):
        raise RuntimeError("exporter bug")

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


def test_a_failing_export_never_raises_into_the_code_that_logs(monkeypatch):
    provider = LoggerProvider(shutdown_on_exit=False)
    provider.add_log_record_processor(FailingProcessor())
    handler = otel_log_handler(provider)
    handled = []
    monkeypatch.setattr(handler, "handleError", handled.append)
    logger = json_logger("tests.logs.failing", io.StringIO(), handler)
    logger.warning("still answered")  # raises nothing
    assert [record.getMessage() for record in handled] == ["still answered"]


def test_without_export_the_api_and_cli_need_no_sdk_logs_module():
    """The SDK's logs modules are experimental and may move: only an export may need them."""
    code = textwrap.dedent(
        """
        import sys
        for name in (
            "opentelemetry.sdk._logs",
            "opentelemetry.exporter.otlp.proto.http._log_exporter",
        ):
            sys.modules[name] = None  # importing it now raises ImportError
        import ragwatch.cli
        from ragwatch.api.app import create_app
        from ragwatch.config import Settings
        from ragwatch.observability.tracing import build_telemetry

        telemetry = build_telemetry(Settings(_env_file=None))
        assert telemetry.log_handler is None and create_app is not None
        print("imported")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ)
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imported"


@pytest.mark.parametrize("capture_content", [False, True])
def test_an_unhandled_error_is_logged_with_its_trace_and_request_ids(
    isolated_logging, capture_content
):
    otel = in_memory_telemetry(capture_content=capture_content)
    client, _ = make_client(
        pipeline=ExplodingPipeline(make_router(ollama())),
        telemetry=otel.telemetry,
        raise_server_exceptions=False,
    )
    stream = io.StringIO()
    restore = configure_logging(release="test", variant="stable", stream=stream)
    try:
        with client:
            response = client.post(
                "/v1/ask", json={"question": QUESTION}, headers={"X-Request-ID": "req-error-0001"}
            )
    finally:
        restore()
    assert response.status_code == 500
    (line,) = [line for line in lines(stream) if line["level"] == "ERROR"]
    assert line["trace_id"] == response.headers["x-trace-id"]
    assert line["request_id"] == "req-error-0001"
    if capture_content:
        assert f"RuntimeError: unexpected failure for {QUESTION}" in line["exception"]
        return
    # The frames, where it failed, but not what the exception says.
    assert QUESTION not in json.dumps(line)
    assert line["exception.type"] == "RuntimeError"
    stack = line["exception.stacktrace"]
    assert stack.startswith("Traceback") and stack.endswith("\nRuntimeError")


class RequestIdAfterTheApp:
    """Outermost middleware: the request id as left in its context once the app is done."""

    def __init__(self, app, seen):
        self.app = app
        self.seen = seen

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)
        if scope["type"] == "http":
            self.seen.append(REQUEST_ID.get())


def test_the_request_id_is_reset_after_each_request():
    seen = []
    client, _ = make_client()
    client.app.add_middleware(RequestIdAfterTheApp, seen=seen)
    with client:
        response = client.post(
            "/v1/ask", json={"question": QUESTION}, headers={"X-Request-ID": "req-reset-0001"}
        )
    assert response.headers["x-request-id"] == "req-reset-0001"
    assert seen == [None]


# Round 2b: provider, embedder and retrieval errors in log lines


class EchoingEmbedder(HashingEmbedder):
    def embed_query(self, question):
        raise EmbeddingError(
            f'embedding request failed: HTTP 400: {{"error": "cannot embed {question}"}}',
            status_code=400,
        )


class EchoingProvider(FakeProvider):
    """A provider bug: its error repeats the prompt it was given."""

    def stream(self, system, user, limits):
        raise RuntimeError(f"cannot parse the reply to {user}")
        yield  # a generator, like every provider


def echoing_router(capture_content):
    def build(tracer):
        slots = {
            "ollama": ProviderSlot(
                FakeProvider(
                    "ollama",
                    errors=[
                        ProviderError(
                            "bad_request",
                            f'HTTP 400: {{"error": "prompt rejected: {QUESTION}"}}',
                            status_code=400,
                        )
                    ],
                ),
                CircuitBreaker(),
                Price(),
            ),
            "nim": ProviderSlot(
                EchoingProvider("nim", model="nemotron"), CircuitBreaker(), Price()
            ),
        }
        return ProviderRouter(
            slots,
            primary="ollama",
            sleep=lambda seconds: None,
            tracer=tracer,
            capture_content=capture_content,
        )

    return build


@pytest.mark.parametrize("capture_content", [False, True])
def test_provider_and_embedder_errors_reach_the_logs_as_a_summary_only(
    isolated_logging, capture_content
):
    """An error body that echoes the prompt stays out of every line and exported attribute,
    unless content capture is on."""
    otel = traced_client(
        capture_content=capture_content,
        embedder=EchoingEmbedder(),
        router=echoing_router(capture_content),
    )
    stream = io.StringIO()
    restore = configure_logging(
        release="test", variant="stable", handler=otel.telemetry.log_handler, stream=stream
    )
    try:
        with otel.client:
            response = otel.client.post("/v1/ask", json={"question": QUESTION})
    finally:
        restore()
    assert response.status_code == 200  # answered from the context: generation_failed
    warnings = {line["message"]: line for line in lines(stream) if line["level"] == "WARNING"}
    exported = [
        (r.log_record.body, dict(r.log_record.attributes))
        for r in otel.logs.get_finished_logs()
        if r.log_record.severity_text == "WARN"
    ]
    assert len(warnings) == 3 and len(exported) == 3
    if capture_content:
        text = json.dumps(list(warnings)) + json.dumps(exported, default=str)
        assert f"prompt rejected: {QUESTION}" in text
        assert f"cannot embed {QUESTION}" in text
        assert "cannot parse the reply to" in text and QUESTION in text
        return
    assert sorted(warnings) == [
        "provider nim failed: server",
        "provider ollama failed: bad_request, HTTP 400",
        "query embedding failed: HTTP 400",
    ]
    assert QUESTION not in stream.getvalue()
    assert QUESTION not in json.dumps(exported, default=str)
    bug = warnings["provider nim failed: server"]
    assert bug["exception.type"] == "RuntimeError"  # where the provider bug was, not its text
    assert "in stream" in bug["exception.stacktrace"]


class FailingDense:
    def dense_search(self, version, query, k, timeout_ms=1000):
        raise RuntimeError("canceling statement: SECRET-ROW")


class FailingReranker:
    name = "failing"

    def score(self, query, passages):
        raise RuntimeError(f"cannot score {query}")


@pytest.mark.parametrize("capture_content", [False, True])
def test_retrieval_errors_reach_the_logs_as_a_summary_only(caplog, capture_content):
    embedder = HashingEmbedder()
    _, index = build_sample_index(embedder)
    retriever = HybridRetriever(
        lambda: index,
        FailingDense(),
        embedder,
        RetrievalConfig(reranker="minilm"),
        FailingReranker(),
        capture_content=capture_content,
    )
    with caplog.at_level(logging.WARNING, logger="ragwatch.retrieval.hybrid"):
        result = retriever.retrieve(QUESTION)
    assert result.degraded == ["dense_skipped", "rerank_skipped"]
    messages = [record.getMessage() for record in caplog.records]
    if capture_content:
        assert any("SECRET-ROW" in m for m in messages)
        assert any(QUESTION in m for m in messages)
        return
    assert messages == ["dense search failed: RuntimeError", "reranking skipped: RuntimeError"]
