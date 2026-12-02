"""The write path for the worker (design §5, §6, §9): what a request row records, which answers
are sampled for the judge, and the trace id an answer returns."""

import dataclasses
import json
import random
import threading
from contextlib import contextmanager

import pytest
from opentelemetry import trace
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

from ragwatch.generation.providers.base import ProviderError
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.observability import smoke
from ragwatch.request_log import JudgeSampler, RequestLog
from ragwatch.synthetic import REQUEST_ID_PREFIX, is_synthetic
from tests.support.api import make_client
from tests.support.pipeline import make_pipeline
from tests.support.retrieval import FailingEmbedder
from tests.support.telemetry import in_memory_telemetry, traced_client

QUESTION = "Is emotion recognition in the workplace prohibited?"
ANSWER = "Yes, it is prohibited [1]."
TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
SMOKE_ID = "smoke-0123456789abcdef0123456789abcdef"


def answered(reply=ANSWER, *, request_id="req-rows-00001", embedder=None, **provider_options):
    provider = FakeProvider("ollama", reply=reply, **provider_options)
    pipeline = make_pipeline(provider, embedder=embedder)
    return pipeline.ask(QUESTION, request_id=request_id)


GENERATED = answered()
ELIGIBILITY = {
    "synthetic": answered(request_id=SMOKE_ID),
    "extractive (cut by length)": answered(finish_reason="length"),
    "extractive (every provider failed)": answered(
        errors=[ProviderError("unavailable", "connection refused")]
    ),
    "refusal": answered("Not covered by the provided provisions."),
}


# Synthetic traffic


def test_smoke_requests_are_synthetic_by_their_request_id_prefix():
    assert REQUEST_ID_PREFIX == "smoke-"
    assert is_synthetic(SMOKE_ID) and is_synthetic("smoke-1")
    assert not is_synthetic("req-0001") and not is_synthetic("my-smoke-0001")


def test_the_smoke_names_its_requests_with_the_one_synthetic_prefix():
    assert smoke.REQUEST_ID_PREFIX is REQUEST_ID_PREFIX  # defined once, in ragwatch.synthetic


# Judge sampling


def test_the_answers_used_here_are_what_their_names_say():
    assert GENERATED.generated and not GENERATED.checks.refusal
    assert not ELIGIBILITY["extractive (cut by length)"].generated
    assert "extractive_fallback" in ELIGIBILITY["extractive (every provider failed)"].degraded
    refusal = ELIGIBILITY["refusal"]
    assert refusal.generated and refusal.checks.refusal


def test_about_the_sample_rate_of_eligible_answers_is_marked_pending():
    sampler = JudgeSampler(0.2, random.Random(20261012).random)
    statuses = [sampler.judge_status(GENERATED) for _ in range(10_000)]
    assert set(statuses) == {"pending", None}
    assert statuses.count("pending") / len(statuses) == pytest.approx(0.2, abs=0.016)  # 4 sigma


@pytest.mark.parametrize(
    ("draw", "status"), [(0.0, "pending"), (0.1999, "pending"), (0.2, None), (0.97, None)]
)
def test_an_answer_is_sampled_when_its_draw_is_below_the_rate(draw, status):
    assert JudgeSampler(0.2, lambda: draw).judge_status(GENERATED) == status


def test_rate_zero_samples_nothing_and_rate_one_everything():
    draws = random.Random(7).random
    assert {JudgeSampler(0.0, draws).judge_status(GENERATED) for _ in range(200)} == {None}
    assert {JudgeSampler(1.0, draws).judge_status(GENERATED) for _ in range(200)} == {"pending"}


@pytest.mark.parametrize("kind", list(ELIGIBILITY))
def test_synthetic_extractive_and_refused_answers_are_never_sampled(kind):
    sampler = JudgeSampler(1.0, lambda: 0.0)  # an eligible answer would always be sampled
    assert sampler.judge_status(ELIGIBILITY[kind]) is None
    assert sampler.judge_status(GENERATED) == "pending"


@pytest.mark.parametrize("rate", [-0.1, 1.5])
def test_a_rate_outside_zero_to_one_is_refused(rate):
    with pytest.raises(ValueError):
        JudgeSampler(rate)


# The request row


class RecordingConnection:
    def __init__(self, statements):
        self._statements = statements

    @contextmanager
    def transaction(self):
        yield

    def execute(self, query, params=None):
        self._statements.append((" ".join(query.split()), params))


class RecordingPool:
    """Records every statement; `rows` are the INSERTed request rows as {column: value}."""

    def __init__(self):
        self.statements = []

    @contextmanager
    def connection(self, timeout=None):
        yield RecordingConnection(self.statements)

    @property
    def rows(self):
        rows = []
        for sql, params in self.statements:
            if sql.startswith("INSERT INTO requests"):
                names = sql[sql.index("(") + 1 : sql.index(")")].split(",")
                rows.append(dict(zip((n.strip() for n in names), params, strict=True)))
        return rows


def written(*results, judge_sampler=None):
    pool = RecordingPool()
    log = RequestLog(pool, judge_sampler=judge_sampler)
    try:
        for result in results:
            log.write(result)
    finally:
        log.close()
    return pool.rows


def test_a_row_records_the_trace_id_dense_top_score_synthetic_flag_and_judge_sample():
    traced = dataclasses.replace(GENERATED, trace_id=TRACE_ID)
    (row,) = written(traced, judge_sampler=JudgeSampler(1.0))
    assert row["id"] == GENERATED.request_id and row["trace_id"] == TRACE_ID
    assert row["dense_top_score"] == GENERATED.top_scores["dense"]
    assert row["synthetic"] is False and row["judge_status"] == "pending"


def test_a_smoke_row_is_synthetic_and_never_pending():
    (row,) = written(ELIGIBILITY["synthetic"], judge_sampler=JudgeSampler(1.0))
    assert row["synthetic"] is True and row["judge_status"] is None and row["trace_id"] is None


def test_without_a_sampler_no_row_is_pending():
    (row,) = written(GENERATED)
    assert row["judge_status"] is None


def test_a_row_whose_dense_search_was_skipped_has_no_dense_top_score():
    skipped = answered(embedder=FailingEmbedder())
    assert "dense_skipped" in skipped.degraded
    (row,) = written(skipped)
    assert row["dense_top_score"] is None and row["query_embedding"] is None


def test_the_sample_is_drawn_by_the_writer_off_the_request_path():
    drawn_in = []

    def draw():
        drawn_in.append(threading.current_thread().name)
        return 0.0

    pool = RecordingPool()
    log = RequestLog(pool, judge_sampler=JudgeSampler(1.0, draw))
    try:
        log.submit(GENERATED)  # what the pipeline calls: it returns at once
    finally:
        log.close()
    assert len(drawn_in) == 1 and drawn_in[0].startswith("request-log")
    assert pool.rows[0]["judge_status"] == "pending"


# The trace id of an answer


def test_an_answer_carries_the_trace_id_of_the_recording_span_it_ran_under():
    otel = in_memory_telemetry()
    tracer = otel.telemetry.tracer
    pipeline = make_pipeline(FakeProvider("ollama", reply=ANSWER), tracer=tracer)
    with tracer.start_as_current_span("pipeline") as span:
        result = pipeline.ask(QUESTION)
    assert result.trace_id == trace.format_trace_id(span.get_span_context().trace_id)


def test_an_untraced_answer_has_no_trace_id():
    assert GENERATED.trace_id is None
    # A valid span context that records nothing, as an incoming traceparent with export off.
    remote = SpanContext(int(TRACE_ID, 16), 0x1234, is_remote=True, trace_flags=TraceFlags(1))
    with trace.use_span(NonRecordingSpan(remote)):
        result = make_pipeline(FakeProvider("ollama", reply=ANSWER)).ask(QUESTION)
    assert result.trace_id is None


def sse_final(raw):
    blocks = [block for block in raw.split("\n\n") if block]
    name, data = blocks[-1].split("\n")
    assert name == "event: final"
    return json.loads(data.removeprefix("data: "))


def test_a_traced_answer_returns_its_trace_id_in_the_body_and_its_request_row():
    otel = traced_client()
    with otel.client as client:
        response = client.post("/v1/ask", json={"question": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert body["trace_id"] == response.headers["x-trace-id"]
    assert {s.context.trace_id for s in otel.spans.get_finished_spans()} == {
        int(body["trace_id"], 16)
    }
    assert otel.log.results[0].trace_id == body["trace_id"]


def test_a_traced_stream_returns_its_trace_id_in_the_final_event():
    otel = traced_client()
    with (
        otel.client as client,
        client.stream("POST", "/v1/ask", json={"question": QUESTION, "stream": True}) as response,
    ):
        raw = "".join(response.iter_text())
    final = sse_final(raw)
    assert final["trace_id"] == response.headers["x-trace-id"]
    assert otel.log.results[0].trace_id == final["trace_id"]


def test_an_untraced_answer_returns_a_null_trace_id_in_the_body_and_the_final_event():
    client, _ = make_client()
    with client:
        body = client.post("/v1/ask", json={"question": QUESTION}).json()
        with client.stream(
            "POST", "/v1/ask", json={"question": QUESTION, "stream": True}
        ) as response:
            final = sse_final("".join(response.iter_text()))
    assert "trace_id" in body and body["trace_id"] is None
    assert "trace_id" in final and final["trace_id"] is None
