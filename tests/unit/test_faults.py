"""Fault injection (design §12): added latency per stage, from RAGWATCH_FAULT_STAGE_DELAY_MS."""

import logging
import time

import pytest

from ragwatch.config import Settings
from ragwatch.faults import (
    DELAY_ATTRIBUTE,
    DELAY_EVENT,
    DELAYABLE_STAGES,
    MAX_DELAY_MS,
    SETTING,
    StageFaults,
    faults_from_settings,
    parse_stage_delays,
)
from ragwatch.observability import metrics as metrics_module
from ragwatch.observability.metrics import Metrics
from ragwatch.retrieval.config import RetrievalConfig
from tests.support.api import make_client
from tests.support.pipeline import InMemoryRequestLog, make_pipeline
from tests.support.retrieval import KeywordReranker
from tests.support.telemetry import ANSWER, in_memory_telemetry, ollama, traced_client

QUESTION = "Is emotion recognition in the workplace prohibited?"
DELAY_MS = 50
# Spans without a timer: rag_stage_duration_seconds does not time them, so no delay goes there.
UNTIMED_STAGES = ("build_prompt", "check_answer", "log_request")


def faulty_pipeline(faults, otel=None):
    """A pipeline that runs all nine stages (dense search, reranking, a request log)."""
    otel = otel or in_memory_telemetry()
    pipeline = make_pipeline(
        ollama(),
        request_log=InMemoryRequestLog(),
        config=RetrievalConfig(reranker="minilm"),
        reranker=KeywordReranker(),
        tracer=otel.telemetry.tracer,
        faults=faults,
    )
    return pipeline, otel


def span_named(otel, name):
    (span,) = [s for s in otel.spans.get_finished_spans() if s.name == name]
    return span


def fault_events(otel):
    return [
        (span.name, event)
        for span in otel.spans.get_finished_spans()
        for event in span.events
        if event.name == DELAY_EVENT
    ]


# Parsing and validation


def test_the_delayable_stages_are_those_the_stage_histogram_times():
    assert DELAYABLE_STAGES == (
        "embed_query",
        "dense_search",
        "bm25_search",
        "fuse",
        "rerank",
        "generate",
    )
    assert set(DELAYABLE_STAGES) == set(metrics_module.STAGES)
    assert MAX_DELAY_MS == 30000
    assert SETTING == "RAGWATCH_FAULT_STAGE_DELAY_MS"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("fuse=2500", {"fuse": 2500}),
        ("fuse=2500,rerank=500", {"fuse": 2500, "rerank": 500}),
        (" fuse = 2500 , rerank=1 ", {"fuse": 2500, "rerank": 1}),
        ("generate=30000", {"generate": 30000}),  # the upper bound is allowed
        (
            "embed_query=1,dense_search=2,bm25_search=3",
            {"embed_query": 1, "dense_search": 2, "bm25_search": 3},
        ),
        ("fuse=0", {}),  # no delay is no fault
        ("fuse=0,rerank=10", {"rerank": 10}),
        ("", {}),
        ("   ", {}),
        (None, {}),
    ],
)
def test_parses_a_delay_in_milliseconds_per_stage(value, expected):
    assert parse_stage_delays(value) == expected


@pytest.mark.parametrize(
    ("value", "named"),
    [
        ("fusion=100", "'fusion'"),  # an unknown stage
        ("fuse=100,buildprompt=5", "'buildprompt'"),
        ("Fuse=100", "'Fuse'"),  # stage names are exact
        ("fuse=abc", "'fuse'"),
        ("fuse=2.5", "'fuse'"),  # whole milliseconds only
        ("fuse=-1", "'fuse'"),
        ("fuse=+5", "'fuse'"),
        ("fuse=30001", "'fuse'"),  # above the bound
        ("fuse=", "'fuse'"),
        ("fuse=1,fuse=2", "'fuse'"),  # the same stage twice
        ("fuse", "'fuse'"),  # no delay at all
        ("=10", "'=10'"),  # no stage
        ("fuse=10,", "empty entry"),
        ("fuse=10,,rerank=5", "empty entry"),
        ("fuse=10,check_answer=500", "'check_answer'"),  # a span without a timer
    ],
)
def test_a_malformed_value_is_a_value_error_that_names_the_key(value, named):
    with pytest.raises(ValueError) as error:
        parse_stage_delays(value)
    assert named in str(error.value)
    assert SETTING in str(error.value)


@pytest.mark.parametrize("stage", UNTIMED_STAGES)
def test_a_stage_without_a_timer_is_rejected_with_the_reason(stage):
    """A delay there would be a gap in the stage panels that no stage accounts for."""
    with pytest.raises(ValueError) as error:
        parse_stage_delays(f"{stage}=500")
    message = str(error.value)
    assert f"'{stage}'" in message
    assert "rag_stage_duration_seconds" in message and "not timed" in message


def test_the_setting_is_read_at_startup_and_a_malformed_one_fails_there(monkeypatch):
    assert Settings(_env_file=None).fault_stage_delay_ms == ""
    assert not faults_from_settings(Settings(_env_file=None)).active
    monkeypatch.setenv(SETTING, "fuse=2500,rerank=500")
    faults = faults_from_settings(Settings(_env_file=None))
    assert faults.stage_delay_ms == {"fuse": 2500, "rerank": 500}
    monkeypatch.setenv(SETTING, "fuse=2500,rerannk=500")
    with pytest.raises(ValueError, match="'rerannk'"):
        Settings(_env_file=None)
    monkeypatch.setenv(SETTING, "build_prompt=2500")
    with pytest.raises(ValueError, match="'build_prompt'"):
        Settings(_env_file=None)


def test_an_active_fault_is_logged_as_a_warning_at_startup(monkeypatch, caplog):
    monkeypatch.setenv(SETTING, "fuse=2500,rerank=500")
    with caplog.at_level(logging.INFO):
        faults_from_settings(Settings(_env_file=None))
    (record,) = [r for r in caplog.records if r.name == "ragwatch.faults"]
    assert record.levelno == logging.WARNING
    message = record.getMessage()
    assert SETTING in message
    assert "fuse=2500 ms" in message and "rerank=500 ms" in message


def test_no_fault_and_no_warning_when_the_setting_is_unset(caplog):
    with caplog.at_level(logging.INFO):
        faults = faults_from_settings(Settings(_env_file=None))
    assert not faults.active and faults.stage_delay_ms == {}
    assert [r for r in caplog.records if r.name == "ragwatch.faults"] == []


# The delay: inside the stage's span and timer, with an event


@pytest.mark.parametrize("stage", DELAYABLE_STAGES)
def test_the_delay_runs_inside_the_named_stage_span_and_timer_with_an_event(stage):
    pipeline, otel = faulty_pipeline(StageFaults({stage: DELAY_MS}))
    result = pipeline.ask(QUESTION)
    assert result.answer == ANSWER and result.degraded == ()  # added latency only
    span = span_named(otel, stage)
    assert (span.end_time - span.start_time) / 1e6 >= DELAY_MS
    ((name, event),) = fault_events(otel)
    assert name == stage
    assert dict(event.attributes) == {DELAY_ATTRIBUTE: DELAY_MS}
    assert span.start_time <= event.timestamp <= span.end_time
    assert result.stage_seconds[stage] >= DELAY_MS / 1000
    others = {name: s for name, s in result.stage_seconds.items() if name != stage}
    assert all(seconds < DELAY_MS / 1000 for seconds in others.values()), others


def test_several_stages_are_delayed_in_one_request():
    faults = StageFaults({"fuse": DELAY_MS, "rerank": DELAY_MS})
    pipeline, otel = faulty_pipeline(faults)
    result = pipeline.ask(QUESTION)
    assert sorted(name for name, _ in fault_events(otel)) == ["fuse", "rerank"]
    assert result.latency_ms >= 2 * DELAY_MS


def test_the_pipeline_delays_no_untimed_stage_even_if_one_is_named():
    """Only the parser rejects them; a StageFaults built directly still slows nothing there."""
    pipeline, otel = faulty_pipeline(StageFaults(dict.fromkeys(UNTIMED_STAGES, DELAY_MS)))
    started = time.perf_counter()
    pipeline.ask(QUESTION)
    assert fault_events(otel) == []
    assert time.perf_counter() - started < DELAY_MS / 1000


def test_the_delay_shows_in_the_stage_histogram_and_the_http_latency():
    metrics = Metrics()
    otel = traced_client(metrics=metrics, faults=StageFaults({"fuse": DELAY_MS}))
    with otel.client:
        response = otel.client.post("/v1/ask", json={"question": QUESTION})
    assert response.status_code == 200
    assert response.json()["timings_ms"]["fuse"] >= DELAY_MS
    fuse_sum = metrics.registry.get_sample_value(
        "rag_stage_duration_seconds_sum", {"stage": "fuse"}
    )
    assert fuse_sum >= DELAY_MS / 1000
    http_sum = metrics.registry.get_sample_value(
        "http_request_duration_seconds_sum",
        {"route": "/v1/ask", "method": "POST", "status": "200"},
    )
    assert http_sum >= DELAY_MS / 1000
    assert [name for name, _ in fault_events(otel)] == ["fuse"]


def test_a_streamed_answer_is_delayed_too():
    otel = traced_client(faults=StageFaults({"generate": DELAY_MS}))
    with otel.client:
        response = otel.client.post("/v1/ask", json={"question": QUESTION, "stream": True})
    assert response.status_code == 200 and "event: final" in response.text
    assert span_named(otel, "generate").events[0].name == DELAY_EVENT


# Never silent: /readyz


def test_readiness_lists_an_active_fault():
    faults = StageFaults({"fuse": 2500, "rerank": 500})
    client, _ = make_client(faults=faults)
    with client:
        response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["faults"] == {"stage_delay_ms": {"fuse": 2500, "rerank": 500}}


# No effect when unset


def test_without_faults_readiness_and_the_trace_are_unchanged():
    client, _ = make_client()
    with client:
        body = client.get("/readyz").json()
    assert set(body) == {"status", "database", "index", "providers", "warm"}
    pipeline, otel = faulty_pipeline(None)
    pipeline.ask(QUESTION)
    assert fault_events(otel) == []
    assert not StageFaults().active


def test_a_stage_that_is_not_named_is_not_delayed():
    pipeline, otel = faulty_pipeline(StageFaults({"generate": DELAY_MS}))
    result = pipeline.ask(QUESTION)
    assert [name for name, _ in fault_events(otel)] == ["generate"]
    others = [s for name, s in result.stage_seconds.items() if name != "generate"]
    assert all(seconds < DELAY_MS / 1000 for seconds in others)
