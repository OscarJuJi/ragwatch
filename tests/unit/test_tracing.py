import asyncio
import contextvars
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry import _logs as otel_logs
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from prometheus_client.openmetrics.parser import text_string_to_metric_families

from ragwatch import __version__
from ragwatch.config import Settings
from ragwatch.generation.limits import CircuitBreaker
from ragwatch.generation.pricing import Price
from ragwatch.generation.providers.base import ProviderError
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.generation.router import ProviderRouter, ProviderSlot
from ragwatch.index.embed import EmbeddingError, HashingEmbedder
from ragwatch.index.holder import NoActiveIndex
from ragwatch.observability import tracing
from ragwatch.observability.logs import REQUEST_ID
from ragwatch.observability.metrics import HTTP_METHODS, Metrics
from ragwatch.observability.tracing import (
    Telemetry,
    bind_context,
    build_telemetry,
    in_context,
    in_span,
    spanned,
    stage_span,
)
from ragwatch.pipeline import RagPipeline
from ragwatch.request_log import RequestLog
from ragwatch.retrieval.config import RetrievalConfig
from ragwatch.retrieval.hybrid import HybridRetriever
from tests.support.api import make_client
from tests.support.pipeline import TEST_PROMPT, make_pipeline, make_router
from tests.support.retrieval import FailingEmbedder, KeywordReranker
from tests.support.stores import InMemoryIndexStore
from tests.support.telemetry import ANSWER, in_memory_telemetry, ollama
from tests.support.telemetry import traced_client as traced

QUESTION = "Is emotion recognition in the workplace prohibited?"
OPENMETRICS = "application/openmetrics-text; version=1.0.0"
# Every stage of design §4, in the order a request runs them.
STAGES = (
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
TRACEPARENT_TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
TRACEPARENT = f"00-{TRACEPARENT_TRACE_ID}-b7ad6b7169203331-01"


def local_tracer():
    return TracerProvider(shutdown_on_exit=False).get_tracer("tests")


def ask(otel, stream=False, headers=None):
    with otel.client:
        response = otel.client.post(
            "/v1/ask", json={"question": QUESTION, "stream": stream}, headers=headers or {}
        )
    assert response.status_code == 200
    assert ("event: final" in response.text) if stream else response.json()["answer"] == ANSWER
    return response


def finished(otel):
    return otel.spans.get_finished_spans()


def one(otel, name):
    (span,) = [s for s in finished(otel) if s.name == name]
    return span


def attempts(otel):
    return sorted(
        (s for s in finished(otel) if s.name.startswith("chat ")), key=lambda s: s.start_time
    )


def hex_trace_id(span):
    return format(span.context.trace_id, "032x")


def everything_recorded(otel):
    """The names, status descriptions, attribute values and events of every finished span."""
    parts = []
    for span in finished(otel):
        parts.append(span.name)
        parts.append(span.status.description or "")
        parts.extend(str(value) for value in span.attributes.values())
        for event in span.events:
            parts.append(event.name)
            parts.extend(str(value) for value in event.attributes.values())
    return "\n".join(parts)


def exemplars(metrics):
    body, _ = metrics.render(OPENMETRICS)
    found = {}
    for family in text_string_to_metric_families(body.decode("utf-8")):
        for sample in family.samples:
            if sample.exemplar is not None:
                found.setdefault(family.name, []).append(sample.exemplar.labels)
    return found


# I5: the context helper


def test_in_context_attaches_the_captured_context_to_every_step_and_detaches_it():
    tracer = local_tracer()
    seen = []

    def events():
        for n in range(3):
            seen.append(trace.get_current_span())
            yield n
        seen.append(trace.get_current_span())  # the final step, after the last event

    with tracer.start_as_current_span("pipeline") as span:
        context = otel_context.get_current()
    wrapped = in_context(events(), context)
    items, left_behind = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        # As Starlette iterates a streamed response: one next() per hop, each in a fresh copy
        # of the request's context, in a worker thread.
        while True:
            step = contextvars.copy_context()
            item = pool.submit(step.run, next, wrapped, None).result()
            left_behind.append(step.run(trace.get_current_span))
            if item is None:
                break
            items.append(item)
    assert items == [0, 1, 2]
    assert seen == [span] * 4
    assert left_behind == [trace.INVALID_SPAN] * 4  # detached before each step returned


def test_in_context_closes_the_generator_in_the_captured_context():
    seen = []

    def events():
        try:
            yield 1
            yield 2
        finally:
            seen.append(trace.get_current_span())

    with local_tracer().start_as_current_span("pipeline") as span:
        context = otel_context.get_current()
    wrapped = in_context(events(), context)
    assert contextvars.copy_context().run(next, wrapped) == 1
    contextvars.copy_context().run(wrapped.close)  # the client went away mid-stream
    assert seen == [span]


def test_in_context_passes_errors_on_and_still_detaches():
    def events():
        yield 1
        raise ValueError("boom")

    with local_tracer().start_as_current_span("pipeline"):
        context = otel_context.get_current()
    wrapped = in_context(events(), context)
    step = contextvars.copy_context()
    assert step.run(next, wrapped) == 1
    with pytest.raises(ValueError, match="boom"):
        step.run(next, wrapped)
    assert step.run(trace.get_current_span) is trace.INVALID_SPAN


def test_bind_context_carries_the_active_span_into_a_pool_thread():
    with (
        local_tracer().start_as_current_span("rerank") as span,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        assert pool.submit(trace.get_current_span).result() is trace.INVALID_SPAN
        assert pool.submit(bind_context(trace.get_current_span)).result() is span


# The span tree


@pytest.mark.parametrize("stream", [False, True])
def test_an_ask_is_one_trace_with_every_stage_under_the_pipeline_span(stream):
    otel = traced()
    response = ask(otel, stream)
    spans = finished(otel)
    assert len(spans) == 12  # server, pipeline, 9 stages, 1 provider call
    assert len({span.context.trace_id for span in spans}) == 1
    server = one(otel, "POST /v1/ask")
    assert server.kind is SpanKind.SERVER and server.parent is None
    pipeline = one(otel, "pipeline")
    assert pipeline.parent.span_id == server.context.span_id
    for stage in STAGES:
        assert one(otel, stage).parent.span_id == pipeline.context.span_id, stage
    (attempt,) = attempts(otel)
    assert attempt.name == "chat qwen3:8b" and attempt.kind is SpanKind.CLIENT
    assert attempt.parent.span_id == one(otel, "generate").context.span_id
    assert response.headers["x-trace-id"] == hex_trace_id(server)
    # Every span ended, children before their parents.
    assert pipeline.end_time <= server.end_time
    assert all(one(otel, stage).end_time <= pipeline.end_time for stage in STAGES)
    assert not [e for e in pipeline.events if e.name == "ragwatch.client.disconnected"]


def test_the_stage_spans_are_named_in_one_place_in_the_order_a_request_runs_them():
    """`ragwatch smoke` expects these in every trace."""
    assert tracing.STAGE_SPANS == STAGES


def test_the_rerank_worker_thread_runs_under_the_rerank_span():
    class SpyReranker(KeywordReranker):
        def __init__(self):
            self.seen = []

        def score(self, query, passages):
            self.seen.append((threading.current_thread(), trace.get_current_span()))
            return super().score(query, passages)

    spy = SpyReranker()
    otel = traced(reranker=spy)
    ask(otel)
    ((thread, span),) = spy.seen
    assert thread is not threading.main_thread() and thread.name.startswith("rerank")
    assert span.get_span_context().span_id == one(otel, "rerank").context.span_id


def test_retrieval_spans_record_retriever_k_top_score_and_index_version():
    otel = traced()
    ask(otel)
    (result,) = otel.log.results
    for name, retriever, k in (
        ("bm25_search", "bm25", 50),
        ("dense_search", "dense", 50),
        ("rerank", "rerank", 6),
    ):
        attributes = one(otel, name).attributes
        assert attributes["ragwatch.retriever"] == retriever, name
        assert attributes["ragwatch.k"] == k, name
        assert attributes["ragwatch.index_version"] == "v-test", name
        assert attributes["ragwatch.top_score"] == pytest.approx(result.top_scores[retriever])


def test_the_server_span_follows_the_http_conventions():
    otel = traced()
    response = ask(otel, headers={"X-Request-ID": "req-trace-0001"})
    attributes = one(otel, "POST /v1/ask").attributes
    assert attributes["http.request.method"] == "POST"
    assert attributes["http.route"] == "/v1/ask"
    assert attributes["http.response.status_code"] == 200
    assert attributes["url.path"] == "/v1/ask" and attributes["url.scheme"] == "http"
    assert attributes["ragwatch.request_id"] == "req-trace-0001"
    assert response.headers["x-request-id"] == "req-trace-0001"


def test_an_unmatched_path_is_named_by_its_method_only():
    otel = traced()
    with otel.client:
        response = otel.client.get("/v1/requests/abc123")
    assert response.status_code == 404
    (server,) = finished(otel)
    assert server.name == "GET" and "http.route" not in server.attributes
    assert server.attributes["http.response.status_code"] == 404
    assert server.status.status_code is StatusCode.UNSET  # a 4xx is the client's error
    assert response.headers["x-trace-id"] == hex_trace_id(server)


def test_an_incoming_traceparent_is_continued():
    otel = traced()
    response = ask(otel, headers={"traceparent": TRACEPARENT})
    server = one(otel, "POST /v1/ask")
    assert hex_trace_id(server) == TRACEPARENT_TRACE_ID == response.headers["x-trace-id"]
    assert server.parent.span_id == 0xB7AD6B7169203331 and server.parent.is_remote
    assert {hex_trace_id(span) for span in finished(otel)} == {TRACEPARENT_TRACE_ID}


# Generation


def test_the_provider_call_follows_the_genai_conventions():
    otel = traced()
    ask(otel)
    (attempt,) = attempts(otel)
    attributes = attempt.attributes
    assert attributes["gen_ai.operation.name"] == "chat"
    assert attributes["gen_ai.provider.name"] == "ollama"
    assert attributes["gen_ai.request.model"] == "qwen3:8b"
    assert attributes["gen_ai.response.model"] == "qwen3:8b"
    assert attributes["gen_ai.request.temperature"] == 0.1
    assert attributes["gen_ai.request.max_tokens"] == 700
    assert attributes["gen_ai.usage.input_tokens"] == 120
    assert attributes["gen_ai.usage.output_tokens"] == len(ANSWER.split(" "))
    assert attributes["gen_ai.response.finish_reasons"] == ("stop",)
    assert attributes["gen_ai.response.time_to_first_chunk"] == 0.0
    assert (attributes["server.address"], attributes["server.port"]) == ("127.0.0.1", 11434)
    assert attributes["ragwatch.attempt.outcome"] == "ok"


def test_the_generate_span_summarises_without_genai_attributes():
    """Usage sits on the CLIENT span only, so a GenAI backend that sums it counts it once."""
    otel = traced()
    ask(otel)
    generate = one(otel, "generate")
    assert not [name for name in generate.attributes if name.startswith("gen_ai.")]
    assert not [n for e in generate.events for n in e.attributes if n.startswith("gen_ai.")]
    assert {
        name: generate.attributes[name]
        for name in (
            "ragwatch.generation.provider",
            "ragwatch.generation.model",
            "ragwatch.generation.finish_reason",
            "ragwatch.generation.attempts",
            "ragwatch.generation.input_tokens",
            "ragwatch.generation.output_tokens",
            "ragwatch.generation.max_tokens",
        )
    } == {
        "ragwatch.generation.provider": "ollama",
        "ragwatch.generation.model": "qwen3:8b",
        "ragwatch.generation.finish_reason": "stop",
        "ragwatch.generation.attempts": 1,
        "ragwatch.generation.input_tokens": 120,
        "ragwatch.generation.output_tokens": len(ANSWER.split(" ")),
        "ragwatch.generation.max_tokens": 700,
    }


def failover_router(tracer):
    """ollama is down; nim answers."""
    slots = {
        "ollama": ProviderSlot(
            ollama(errors=[ProviderError("unavailable", "down")]), CircuitBreaker(), Price()
        ),
        "nim": ProviderSlot(
            FakeProvider("nim", model="nemotron", reply=ANSWER), CircuitBreaker(), Price()
        ),
    }
    return ProviderRouter(slots, primary="ollama", sleep=lambda seconds: None, tracer=tracer)


@pytest.mark.parametrize("stream", [False, True])
def test_every_provider_attempt_is_a_child_span_so_a_failover_shows(stream):
    otel = traced(router=failover_router)
    ask(otel, stream)
    generate = one(otel, "generate")
    failed, answered = attempts(otel)
    assert (failed.name, answered.name) == ("chat qwen3:8b", "chat nemotron")
    assert {failed.parent.span_id, answered.parent.span_id} == {generate.context.span_id}
    assert failed.status.status_code is StatusCode.ERROR
    assert failed.attributes["ragwatch.attempt.outcome"] == "error"
    assert failed.attributes["error.type"] == "unavailable"
    (exception,) = [e for e in failed.events if e.name == "exception"]
    assert exception.attributes["exception.type"] == f"{ProviderError.__module__}.ProviderError"
    assert answered.status.status_code is StatusCode.UNSET
    assert answered.attributes["ragwatch.attempt.outcome"] == "ok"
    assert generate.attributes["ragwatch.generation.provider"] == "nim"
    assert generate.attributes["ragwatch.generation.model"] == "nemotron"
    assert generate.attributes["ragwatch.generation.attempts"] == 2


def test_a_skipped_provider_is_an_event_with_its_reason():
    def open_circuit_router(tracer):
        router = failover_router(tracer)
        breaker = CircuitBreaker(failure_threshold=1)
        breaker.record_failure()
        router.slots["ollama"].breaker = breaker
        return router

    otel = traced(router=open_circuit_router)
    ask(otel)
    (skipped,) = [e for e in one(otel, "generate").events if e.name == "ragwatch.attempt.skipped"]
    assert dict(skipped.attributes) == {
        "ragwatch.attempt.provider": "ollama",
        "ragwatch.attempt.model": "qwen3:8b",
        "ragwatch.attempt.outcome": "skipped",
        "error.type": "circuit_open",
    }
    assert [s.name for s in attempts(otel)] == ["chat nemotron"]


def test_a_mid_stream_failover_is_an_event_on_the_generate_span():
    def mid_stream_router(tracer):
        router = failover_router(tracer)
        router.slots["ollama"].provider.fail_after_deltas = 2
        return router

    otel = traced(router=mid_stream_router)
    ask(otel, stream=True)
    (reset,) = [e for e in one(otel, "generate").events if e.name == "ragwatch.stream.reset"]
    assert dict(reset.attributes) == {"ragwatch.reset.reason": "failover"}


# Content capture


@pytest.mark.parametrize("stream", [False, True])
def test_no_prompt_or_completion_content_is_recorded_by_default(stream):
    otel = traced()
    ask(otel, stream)
    recorded = everything_recorded(otel)
    for text in (QUESTION, ANSWER, TEST_PROMPT.system, "emotion recognition systems"):
        assert text not in recorded
    assert not any(e.name.startswith("gen_ai.") for s in finished(otel) for e in s.events)


def test_content_is_recorded_as_a_genai_event_when_capture_is_on():
    otel = traced(capture_content=True)
    ask(otel)
    assert not one(otel, "generate").events
    ((attempt,),) = [attempts(otel)]
    (details,) = attempt.events
    assert details.name == "gen_ai.client.inference.operation.details"
    system = json.loads(details.attributes["gen_ai.system_instructions"])
    assert system == [{"type": "text", "content": TEST_PROMPT.system}]
    ((message,),) = [json.loads(details.attributes["gen_ai.input.messages"])]
    assert message["role"] == "user" and QUESTION in message["parts"][0]["content"]
    ((output,),) = [json.loads(details.attributes["gen_ai.output.messages"])]
    assert output == {
        "role": "assistant",
        "parts": [{"type": "text", "content": ANSWER}],
        "finish_reason": "stop",
    }


# Degradations and errors


def test_degradations_are_span_events_and_a_failed_stage_is_an_error():
    otel = traced(embedder=FailingEmbedder())
    ask(otel)
    embed = one(otel, "embed_query")
    assert embed.status.status_code is StatusCode.ERROR
    assert embed.attributes["error.type"] == "EmbeddingError"
    assert [e.name for e in embed.events] == ["exception", "ragwatch.degraded"]
    assert dict(embed.events[1].attributes) == {"ragwatch.degradation.reason": "dense_skipped"}
    assert not [s for s in finished(otel) if s.name == "dense_search"]
    pipeline = one(otel, "pipeline")
    assert pipeline.attributes["ragwatch.degraded"] == ("dense_skipped",)
    assert pipeline.status.status_code is StatusCode.UNSET  # the request was still answered


def test_an_unusable_finish_marks_the_generate_span():
    otel = traced(ollama(finish_reason="length"))
    with otel.client:
        assert otel.client.post("/v1/ask", json={"question": QUESTION}).status_code == 200
    reasons = [
        e.attributes["ragwatch.degradation.reason"]
        for e in one(otel, "generate").events
        if e.name == "ragwatch.degraded"
    ]
    assert reasons == ["finish_length", "extractive_fallback"]


def test_all_providers_failing_is_an_error_on_the_generate_span():
    otel = traced(ollama(errors=[ProviderError("timeout", "slow")]))
    with otel.client:
        assert otel.client.post("/v1/ask", json={"question": QUESTION}).status_code == 200
    generate = one(otel, "generate")
    assert generate.status.status_code is StatusCode.ERROR
    assert generate.attributes["error.type"] == "generation_failed"
    reasons = [e.attributes.get("ragwatch.degradation.reason") for e in generate.events]
    assert "generation_failed" in reasons and "extractive_fallback" in reasons


@pytest.mark.parametrize("stream", [False, True])
def test_a_missing_index_is_an_error_on_the_pipeline_span(stream):
    def no_index():
        raise NoActiveIndex("no active index version")

    otel = in_memory_telemetry()
    tracer = otel.telemetry.tracer
    config = RetrievalConfig(reranker="none")
    retriever = HybridRetriever(
        no_index, InMemoryIndexStore(), HashingEmbedder(), config, tracer=tracer
    )
    router = make_router(ollama(), tracer=tracer)
    pipeline = RagPipeline(retriever, router, TEST_PROMPT, config, tracer=tracer)
    client, _ = make_client(pipeline=pipeline, telemetry=otel.telemetry)
    with client:
        response = client.post("/v1/ask", json={"question": QUESTION, "stream": stream})
    pipeline_span = one(otel, "pipeline")
    assert pipeline_span.status.status_code is StatusCode.ERROR
    assert [e.attributes["exception.type"] for e in pipeline_span.events] == [
        "ragwatch.index.holder.NoActiveIndex"
    ]
    server = one(otel, "POST /v1/ask")
    if stream:  # the SSE headers went out before the error: a 200 with an error event
        assert response.status_code == 200 and "event: error" in response.text
    else:
        assert response.status_code == 503
        assert server.status.status_code is StatusCode.ERROR
        assert server.attributes["http.response.status_code"] == 503
        assert server.attributes["error.type"] == "503"  # no exception reached the span


class ExplodingPipeline:
    def __init__(self, router):
        self.router = router

    def run(self, question, provider=None, request_id=None):
        raise RuntimeError(f"unexpected failure for {question}")


def test_an_unhandled_error_keeps_the_trace_id_and_is_recorded_on_the_server_span():
    otel = in_memory_telemetry()
    pipeline = ExplodingPipeline(make_router(ollama()))
    client, _ = make_client(
        pipeline=pipeline, telemetry=otel.telemetry, raise_server_exceptions=False
    )
    with client:
        response = client.post("/v1/ask", json={"question": QUESTION})
    assert response.status_code == 500 and response.json() == {"detail": "internal error"}
    server = one(otel, "POST /v1/ask")
    assert response.headers["x-trace-id"] == hex_trace_id(server)
    assert server.status.status_code is StatusCode.ERROR
    assert server.attributes["http.response.status_code"] == 500
    assert [e.attributes["exception.type"] for e in server.events] == ["RuntimeError"]
    assert server.attributes["error.type"] == "RuntimeError"
    assert not [s for s in finished(otel) if s.name == "pipeline"]  # it never started
    assert QUESTION not in everything_recorded(otel)  # the message stays out, frames remain


def test_a_telemetry_failure_never_fails_the_request(monkeypatch):
    def explode(*args, **kwargs):
        raise RuntimeError("telemetry bug")

    for name in ("genai_request_attributes", "retrieval_attributes"):
        monkeypatch.setattr(tracing, name, explode)
    for stream in (False, True):
        otel = traced(router=failover_router)
        ask(otel, stream)
        assert one(otel, "POST /v1/ask").attributes["http.response.status_code"] == 200


# Exemplars


@pytest.mark.parametrize("stream", [False, True])
def test_latency_exemplars_carry_the_trace_id_of_the_request(stream):
    metrics = Metrics()
    otel = traced(metrics=metrics)
    response = ask(otel, stream)
    trace_id = response.headers["x-trace-id"]
    assert trace_id == hex_trace_id(one(otel, "POST /v1/ask"))
    found = exemplars(metrics)
    assert found["http_request_duration_seconds"] == [{"trace_id": trace_id}]
    stage_exemplars = found["rag_stage_duration_seconds"]
    assert len(stage_exemplars) >= 6 and all(e == {"trace_id": trace_id} for e in stage_exemplars)
    assert found["llm_generation_duration_seconds"] == [{"trace_id": trace_id}]


# The SDK setup


def recording_exporter(created, kind, exporter):
    def factory(**options):
        created.append((kind, options))
        return exporter

    return factory


def test_without_an_endpoint_nothing_is_recorded_or_exported():
    created = []
    telemetry = build_telemetry(
        Settings(_env_file=None),
        span_exporter=recording_exporter(created, "spans", InMemorySpanExporter()),
        log_exporter=recording_exporter(created, "logs", InMemoryLogRecordExporter()),
    )
    assert created == []
    assert telemetry.tracer_provider is None and telemetry.logger_provider is None
    assert telemetry.log_handler is None and isinstance(telemetry.tracer, trace.NoOpTracer)
    metrics = Metrics()
    pipeline = make_pipeline(ollama(), tracer=telemetry.tracer)
    client, _ = make_client(pipeline=pipeline, telemetry=telemetry, metrics=metrics)
    with client:
        response = client.post("/v1/ask", json={"question": QUESTION})
    assert response.status_code == 200 and "x-trace-id" not in response.headers
    assert exemplars(metrics) == {}
    telemetry.shutdown()


def test_with_an_endpoint_spans_and_logs_are_batched_to_its_otlp_paths():
    created = []
    spans, logs = InMemorySpanExporter(), InMemoryLogRecordExporter()
    settings = Settings(
        _env_file=None,
        otel_endpoint="http://otel-collector:4318/",
        release="abc1234",
        variant="canary",
        environment="test",
    )
    telemetry = build_telemetry(
        settings,
        span_exporter=recording_exporter(created, "spans", spans),
        log_exporter=recording_exporter(created, "logs", logs),
    )
    assert [(kind, options["endpoint"]) for kind, options in created] == [
        ("spans", "http://otel-collector:4318/v1/traces"),
        ("logs", "http://otel-collector:4318/v1/logs"),
    ]
    expected = {
        "service.name": "ragwatch-api",
        "service.version": __version__,
        "release": "abc1234",
        "variant": "canary",
        "deployment.environment": "test",
        "deployment.environment.name": "test",
    }
    for provider in (telemetry.tracer_provider, telemetry.logger_provider):
        attributes = dict(provider.resource.attributes)
        assert {name: attributes.get(name) for name in expected} == expected
    logger = logging.getLogger("tests.tracing.batched")
    logger.addHandler(telemetry.log_handler)
    logger.propagate = False
    try:
        with telemetry.tracer.start_as_current_span("work"):
            logger.warning("inside the work span")
        assert spans.get_finished_spans() == () and logs.get_finished_logs() == ()  # batched
    finally:
        logger.removeHandler(telemetry.log_handler)
        logger.propagate = True
        telemetry.shutdown()
    (span,) = spans.get_finished_spans()  # flushed by the shutdown
    (record,) = logs.get_finished_logs()
    assert record.log_record.trace_id == span.context.trace_id


class BlockingExporter(InMemorySpanExporter):
    """An exporter stuck on an unreachable collector until released."""

    def __init__(self):
        super().__init__()
        self.release = threading.Event()

    def export(self, spans):
        self.release.wait(10)
        return SpanExportResult.FAILURE


def test_shutdown_is_bounded_when_the_collector_does_not_answer(caplog):
    exporter = BlockingExporter()
    settings = Settings(_env_file=None, otel_endpoint="http://127.0.0.1:9")
    telemetry = build_telemetry(
        settings,
        span_exporter=lambda **options: exporter,
        log_exporter=lambda **options: InMemoryLogRecordExporter(),
    )
    with telemetry.tracer.start_as_current_span("work"):
        pass
    started = time.perf_counter()
    try:
        with caplog.at_level(logging.WARNING, logger="ragwatch.observability.tracing"):
            telemetry.shutdown(timeout_s=0.2)
        assert time.perf_counter() - started < 1.5
        assert "did not flush within 0.2 s" in caplog.text
    finally:
        exporter.release.set()


def test_shutdown_detaches_the_log_handler_and_runs_once():
    otel = in_memory_telemetry()
    root = logging.getLogger()
    root.addHandler(otel.telemetry.log_handler)
    try:
        otel.telemetry.shutdown()
        assert otel.telemetry.log_handler not in root.handlers
        otel.telemetry.shutdown()  # a second call is a no-op
    finally:
        root.removeHandler(otel.telemetry.log_handler)


def test_a_disabled_telemetry_has_nothing_to_shut_down():
    telemetry = Telemetry()
    assert isinstance(telemetry.tracer, trace.NoOpTracer) and telemetry.log_handler is None
    telemetry.shutdown()


def test_no_global_provider_is_installed():
    """Providers belong to a Telemetry object (built per app, per test), never to the process."""
    otel = traced()
    ask(otel)
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)
    assert not isinstance(otel_logs.get_logger_provider(), LoggerProvider)


# Round 2: sampling and the trace id header

UNSAMPLED_TRACEPARENT = f"00-{TRACEPARENT_TRACE_ID}-b7ad6b7169203331-00"


def exporting_client(settings):
    """A client over build_telemetry's real wiring (sampler, batching), exporting in memory."""
    spans = InMemorySpanExporter()
    telemetry = build_telemetry(
        settings,
        span_exporter=lambda **options: spans,
        log_exporter=lambda **options: InMemoryLogRecordExporter(),
    )
    pipeline = make_pipeline(ollama(), tracer=telemetry.tracer)
    client, _ = make_client(pipeline=pipeline, telemetry=telemetry)
    return client, telemetry, spans


def test_a_request_is_traced_even_when_the_caller_did_not_sample_it():
    """Every request served is recorded: a caller's -00 flag cannot switch our tracing off."""
    settings = Settings(_env_file=None, otel_endpoint="http://otel-collector:4318")
    client, telemetry, spans = exporting_client(settings)
    with client:
        response = client.post(
            "/v1/ask", json={"question": QUESTION}, headers={"traceparent": UNSAMPLED_TRACEPARENT}
        )
    telemetry.shutdown()  # flushes the batch
    server = [s for s in spans.get_finished_spans() if s.name == "POST /v1/ask"][0]
    assert server.context.trace_flags.sampled
    assert hex_trace_id(server) == TRACEPARENT_TRACE_ID == response.headers["x-trace-id"]
    assert server.parent.span_id == 0xB7AD6B7169203331
    assert len(spans.get_finished_spans()) == 10  # the whole tree: no reranker, no request log


@pytest.mark.parametrize("traceparent", [TRACEPARENT, UNSAMPLED_TRACEPARENT, None])
def test_without_export_no_trace_id_is_returned(traceparent):
    """Nothing is recorded, so there is no trace to point at, whatever the caller sent."""
    client, telemetry, _ = exporting_client(Settings(_env_file=None))
    headers = {"traceparent": traceparent} if traceparent else {}
    with client:
        response = client.post("/v1/ask", json={"question": QUESTION}, headers=headers)
    assert response.status_code == 200 and "x-trace-id" not in response.headers


def test_an_unrecorded_span_gets_no_trace_id_header_even_on_a_500():
    pipeline = ExplodingPipeline(make_router(ollama()))
    client, _ = make_client(pipeline=pipeline, raise_server_exceptions=False)
    with client:
        response = client.post(
            "/v1/ask", json={"question": QUESTION}, headers={"traceparent": TRACEPARENT}
        )
    assert response.status_code == 500 and "x-trace-id" not in response.headers


@pytest.mark.parametrize("path", ["/metrics", "/healthz", "/readyz"])
def test_health_and_metrics_routes_are_counted_but_not_traced(path):
    metrics = Metrics()
    otel = traced(metrics=metrics)
    with otel.client:
        response = otel.client.get(path)
    assert response.status_code == 200 and "x-trace-id" not in response.headers
    assert finished(otel) == ()
    labels = {"route": path, "method": "GET", "status": "200"}
    assert metrics.registry.get_sample_value("http_requests_total", labels) == 1


# Round 2: HTTP conventions


def test_an_unknown_method_names_the_span_http():
    otel = traced()
    with otel.client:
        assert otel.client.request("PROPFIND", "/v1/ask").status_code == 405
    (server,) = finished(otel)
    assert server.name == "HTTP /v1/ask"  # the method part of METHOD /route
    assert server.attributes["http.request.method"] == "_OTHER"
    assert server.attributes["http.request.method_original"] == "PROPFIND"


def test_trace_and_connect_are_known_methods():
    assert {"TRACE", "CONNECT"} <= HTTP_METHODS
    otel = traced()
    with otel.client:
        otel.client.request("TRACE", "/v1/ask")
    (server,) = finished(otel)
    assert server.name.startswith("TRACE") and server.attributes["http.request.method"] == "TRACE"


# Round 2: no content through exception text


class LeakyEmbedder(HashingEmbedder):
    def embed_query(self, question):
        raise EmbeddingError(
            f"embedding request failed: HTTP 500: echo of {question}", status_code=500
        )


@pytest.mark.parametrize("capture_content", [False, True])
def test_error_text_is_recorded_only_when_content_capture_is_on(capture_content):
    def leaky_router(tracer):
        slots = {
            "ollama": ProviderSlot(
                ollama(
                    errors=[
                        ProviderError(
                            "unavailable", "HTTP 503: SECRET-BODY prompt echo", status_code=503
                        )
                    ]
                ),
                CircuitBreaker(),
                Price(),
            ),
            "nim": ProviderSlot(
                FakeProvider("nim", model="nemotron", reply=ANSWER), CircuitBreaker(), Price()
            ),
        }
        return ProviderRouter(
            slots,
            primary="ollama",
            sleep=lambda seconds: None,
            tracer=tracer,
            capture_content=capture_content,
        )

    otel = traced(capture_content=capture_content, embedder=LeakyEmbedder(), router=leaky_router)
    ask(otel)
    failed = attempts(otel)[0]
    (exception,) = [e for e in failed.events if e.name == "exception"]
    embed = one(otel, "embed_query")
    (embed_exception,) = [e for e in embed.events if e.name == "exception"]
    if capture_content:
        assert "SECRET-BODY" in exception.attributes["exception.message"]
        assert QUESTION in embed_exception.attributes["exception.message"]
        return
    recorded = everything_recorded(otel)
    assert "SECRET-BODY" not in recorded and QUESTION not in recorded
    assert exception.attributes["exception.message"] == "unavailable, HTTP 503"
    assert failed.status.description == "ProviderError: unavailable, HTTP 503"
    assert exception.attributes["exception.type"] == f"{ProviderError.__module__}.ProviderError"
    assert "in stream" in exception.attributes["exception.stacktrace"]  # where it failed
    assert embed_exception.attributes["exception.message"] == "HTTP 500"


# Round 2: a client that goes away mid-stream


async def drive_disconnect(app, after_chunks):
    """Stream an ask through the ASGI app and disconnect after `after_chunks` body chunks."""
    body = json.dumps({"question": QUESTION, "stream": True}).encode()
    disconnect = asyncio.Event()
    sent = False
    chunks = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body"):
            chunks.append(message["body"])
            if len(chunks) >= after_chunks:
                disconnect.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/ask",
        "raw_path": b"/v1/ask",
        "query_string": b"",
        "root_path": "",
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 5555),
        "headers": [(b"content-type", b"application/json"), (b"host", b"127.0.0.1")],
        "state": {},
    }
    await app(scope, receive, send)
    return chunks


def test_a_client_that_disconnects_mid_stream_ends_every_span_and_says_so():
    provider = ollama()
    provider.reply = " ".join(["word"] * 400) + " [1]."  # still streaming at the disconnect
    otel = traced(provider)
    with otel.client:  # the lifespan wires the services
        chunks = asyncio.run(drive_disconnect(otel.client.app, after_chunks=5))
    assert 5 <= len(chunks) < 400
    ended = [span.name for span in finished(otel)]  # in the order the spans ended
    assert {"POST /v1/ask", "pipeline", "generate", "chat qwen3:8b"} <= set(ended)
    assert "check_answer" not in ended and "log_request" not in ended
    # Children end before their parents: the attempt is closed before generate ends.
    assert ended.index("chat qwen3:8b") < ended.index("generate") < ended.index("pipeline")
    (attempt,) = attempts(otel)
    assert attempt.attributes["ragwatch.attempt.outcome"] == "cancelled"
    pipeline = one(otel, "pipeline")
    assert [e.name for e in pipeline.events] == ["ragwatch.client.disconnected"]
    assert pipeline.status.status_code is StatusCode.UNSET


class RecordingProcessor(SpanProcessor):
    def __init__(self):
        self.started, self.ended = [], []

    def on_start(self, span, parent_context=None):
        self.started.append(span.name)

    def on_end(self, span):
        self.ended.append(span.name)


def test_in_span_starts_its_span_with_the_first_step_only():
    """A streamed answer whose body never starts leaves no span open."""
    processor = RecordingProcessor()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(processor)
    tracer = provider.get_tracer("tests")
    seen = []

    def events(span):
        seen.append(span)
        yield trace.get_current_span()
        yield trace.get_current_span()

    never = in_span(tracer, "pipeline", events, parent=Context())
    never.close()
    assert processor.started == [] and seen == []
    with local_tracer().start_as_current_span("server") as server:
        parent = otel_context.get_current()
    steps = list(in_span(tracer, "pipeline", events, parent=parent))
    (span,) = seen
    assert steps == [span, span]  # current at every step
    assert span.parent.span_id == server.get_span_context().span_id
    assert processor.started == ["pipeline"] and processor.ended == ["pipeline"]


def test_spanned_marks_a_closed_stream_as_a_disconnect():
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    span = provider.get_tracer("tests").start_span("pipeline")
    events = spanned(iter([1, 2, 3]), span)
    assert next(events) == 1
    events.close()
    (ended,) = exporter.get_finished_spans()
    assert [e.name for e in ended.events] == ["ragwatch.client.disconnected"]


# Round 2: request log writes and unhandled errors


def test_a_request_log_write_runs_in_the_context_of_its_request():
    seen = []
    request_log = RequestLog(object())
    request_log.write = lambda result: seen.append((trace.get_current_span(), REQUEST_ID.get()))
    token = REQUEST_ID.set("req-write-0001")
    try:
        with local_tracer().start_as_current_span("log_request") as span:
            request_log.submit(object())
    finally:
        REQUEST_ID.reset(token)
    request_log.close()
    assert seen == [(span, "req-write-0001")]


@pytest.mark.parametrize("capture_content", [False, True])
def test_a_stage_span_records_an_escaping_error_with_its_message_only_on_capture(
    capture_content,
):
    exporter = InMemorySpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("tests")
    with (
        pytest.raises(ValueError),
        stage_span(tracer, "build_prompt", capture_content=capture_content),
    ):
        raise ValueError(f"cannot render: {QUESTION}")
    (span,) = exporter.get_finished_spans()
    assert span.status.status_code is StatusCode.ERROR
    assert span.attributes["error.type"] == "ValueError"
    (exception,) = span.events
    recorded = " ".join(
        [span.status.description or "", *(str(v) for v in exception.attributes.values())]
    )
    assert (QUESTION in recorded) is capture_content
