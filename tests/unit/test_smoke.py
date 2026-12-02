"""`ragwatch smoke`: the end-to-end check of the running stack, against mocked HTTP only."""

import json
import logging
import re
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from ragwatch import cli
from ragwatch.commands import smoke as smoke_command
from ragwatch.observability import smoke

TRACE_A = "7d32b861d45a5a14542a1456dd991dbd"
TRACE_B = "a45c5fc2f0d6d9774eb1f857c59b2d8a"
STAGE_TIMINGS = {
    "embed_query": 40.0,
    "dense_search": 11.4,
    "bm25_search": 0.5,
    "fuse": 0.1,
    "rerank": 410.0,
    "generate": 4200.0,
}
# What the real stack answers exemplar queries for: anything else finds nothing.
EXEMPLAR_SELECTORS = {
    'http_request_duration_seconds_bucket{route="/v1/ask"}': "http_request_duration_seconds_bucket",
    "rag_stage_duration_seconds_bucket": "rag_stage_duration_seconds_bucket",
}
SMOKE_REQUEST_ID = re.compile(r"^smoke-[0-9a-f]{32}$")
ENDPOINTS = smoke.Endpoints(
    api="http://api.test",
    prometheus="http://prometheus.test",
    tempo="http://tempo.test",
    grafana="http://grafana.test",
)


class FakeClock:
    """Monotonic and wall time that only move when the code under test sleeps."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def wall(self):
        return 1_800_000_000.0 + self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def otlp_trace(names):
    spans = [{"name": name, "spanId": f"{n:016x}"} for n, name in enumerate(names)]
    return {
        "trace": {
            "resourceSpans": [
                {
                    "resource": {"attributes": []},
                    "scopeSpans": [{"scope": {"name": "ragwatch"}, "spans": spans}],
                }
            ]
        }
    }


def full_trace(model="qwen3:8b", timings=STAGE_TIMINGS):
    return [
        "POST /v1/ask",
        "pipeline",
        *timings,
        "build_prompt",
        "check_answer",
        "log_request",
        f"chat {model}",
    ]


class FakeStack:
    """The API, Prometheus, Tempo and Grafana (with Loki behind its proxy), as one handler."""

    def __init__(self, clock, trace_ids=(TRACE_A, TRACE_B)):
        self.clock = clock
        self.trace_ids = list(trace_ids)
        self.asks = []  # (time, body, headers)
        self.feedback = []
        self.requests = []
        self.degraded = []
        self.timings = dict(STAGE_TIMINGS)
        self.model = "qwen3:8b"
        self.exemplar_ids = set(trace_ids)
        self.exemplars_after = 0  # how many exemplar queries come back empty first
        self.exemplar_queries = 0
        self.traces = {trace_id: full_trace() for trace_id in trace_ids}
        self.log_lines = dict.fromkeys(trace_ids, 2)
        self.target_health = "up"
        self.datasource_status = {"prometheus": "OK", "tempo": "OK", "loki": "OK"}
        self.dashboards = {uid: 5 for uid in smoke.DASHBOARDS}
        self.feedback_404s = 0
        self.feedback_status = 204
        self.stream_events = None  # replaces the streamed events, e.g. with an error event

    def transport(self):
        return httpx.MockTransport(self.handle)

    def handle(self, request):
        self.requests.append(request)
        url = urlsplit(str(request.url))
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        host, path = url.netloc, url.path
        if host == "api.test" and path == "/v1/ask":
            return self.ask(request)
        if host == "api.test" and path == "/v1/feedback":
            self.feedback_calls = getattr(self, "feedback_calls", 0) + 1
            if self.feedback_404s:
                self.feedback_404s -= 1
                return httpx.Response(404, json={"detail": "unknown request_id"})
            if self.feedback_status != 204:
                return httpx.Response(self.feedback_status, json={"detail": "unavailable"})
            self.feedback.append(json.loads(request.content))
            return httpx.Response(204)
        if host == "prometheus.test" and path == "/api/v1/targets":
            targets = [
                {"labels": {"job": "loki"}, "health": "up"},
                {"labels": {"job": "api", "instance": "api:8000"}, "health": self.target_health},
            ]
            return httpx.Response(
                200, json={"status": "success", "data": {"activeTargets": targets}}
            )
        if host == "prometheus.test" and path == "/api/v1/query_exemplars":
            return self.exemplars(query)
        if host == "tempo.test" and path.startswith("/api/v2/traces/"):
            trace_id = path.rsplit("/", 1)[-1]
            names = self.traces.get(trace_id)
            if names is None:
                return httpx.Response(200, json={"trace": {}, "metrics": {}})
            return httpx.Response(200, json=otlp_trace(names))
        if host == "grafana.test":
            return self.grafana(path, query)
        return httpx.Response(404, json={"error": f"unexpected {request.method} {request.url}"})

    def ask(self, request):
        body = json.loads(request.content)
        self.asks.append((self.clock.now, body, dict(request.headers)))
        trace_id = self.trace_ids[len(self.asks) - 1]
        self.clock.now += 5.0  # an answer takes a few seconds
        # As the API does: a valid X-Request-ID becomes the request id.
        request_id = request.headers.get("x-request-id") or f"req-{len(self.asks):04d}"
        final = {
            "request_id": request_id,
            "answer": "Yes [1].",
            "degraded": list(self.degraded),
            "provider": "ollama",
            "model": self.model,
            "timings_ms": dict(self.timings),
        }
        headers = {"x-trace-id": trace_id, "x-request-id": request_id}
        if not body.get("stream"):
            return httpx.Response(200, json=final, headers=headers)
        events = [
            ("meta", {"request_id": request_id}),
            ("delta", {"text": "Yes "}),
            ("delta", {"text": "[1]."}),
            ("final", final),
        ]
        if self.stream_events is not None:
            events = self.stream_events
        text = "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)
        headers["content-type"] = "text/event-stream"
        return httpx.Response(200, text=text, headers=headers)

    def exemplars(self, query):
        self.exemplar_queries += 1
        assert float(query["start"]) < float(query["end"])
        if self.exemplar_queries <= self.exemplars_after:
            return httpx.Response(200, json={"status": "success", "data": []})
        name = EXEMPLAR_SELECTORS.get(query["query"])
        if name is None:  # a selector the API's histograms do not match
            return httpx.Response(200, json={"status": "success", "data": []})
        series = [
            {
                "seriesLabels": {"__name__": name, "le": "8.0"},
                "exemplars": [
                    {"labels": {"trace_id": trace_id}, "value": "5.2", "timestamp": 1.8e9}
                    for trace_id in sorted(self.exemplar_ids)
                ],
            }
        ]
        return httpx.Response(200, json={"status": "success", "data": series})

    def grafana(self, path, query):
        loki = "/api/datasources/proxy/uid/loki/loki/api/v1/query_range"
        if path == loki:
            trace_id = query["query"].split('trace_id="')[1].rstrip('"')
            assert query["query"] == f'{{service_name="ragwatch-api"}} | trace_id="{trace_id}"'
            lines = self.log_lines.get(trace_id, 0)
            streams = [{"stream": {}, "values": [[str(n), "POST /v1/ask"] for n in range(lines)]}]
            result = streams if lines else []
            data = {"resultType": "streams", "result": result}
            return httpx.Response(200, json={"status": "success", "data": data})
        if path.startswith("/api/datasources/uid/") and path.endswith("/health"):
            uid = path.split("/")[4]
            status = self.datasource_status.get(uid, "ERROR")
            return httpx.Response(200 if status == "OK" else 400, json={"status": status})
        if path.startswith("/api/dashboards/uid/"):
            uid = path.rsplit("/", 1)[-1]
            if uid not in self.dashboards:
                return httpx.Response(404, json={"message": "Dashboard not found"})
            panels = [{"id": n, "type": "timeseries"} for n in range(self.dashboards[uid])]
            dashboard = {"uid": uid, "title": uid.title(), "panels": panels}
            return httpx.Response(200, json={"dashboard": dashboard, "meta": {}})
        return httpx.Response(404, json={"message": "not found"})


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def stack(clock):
    return FakeStack(clock)


def run(stack, clock, capsys, **options):
    settings = {"endpoints": ENDPOINTS, **options}
    with httpx.Client(transport=stack.transport()) as client:
        code = smoke.run_smoke(
            smoke.SmokeOptions(**settings),
            client,
            sleep=clock.sleep,
            clock=clock.monotonic,
            wall_clock=clock.wall,
        )
    out = capsys.readouterr().out
    return code, out


def row(out, name):
    """The result and detail of the table row named `name`."""
    for line in out.splitlines():
        if line.startswith(name + " ") and ("PASS" in line or "FAIL" in line):
            rest = line[len(name) :].split(None, 1)
            return rest[0], rest[1] if len(rest) > 1 else ""
    raise AssertionError(f"no row {name!r} in:\n{out}")


# The happy path


def test_everything_reachable_passes_with_a_table_and_exit_0(stack, clock, capsys):
    code, out = run(stack, clock, capsys)
    assert code == 0
    assert out.strip().splitlines()[-1].startswith("smoke passed")
    assert row(out, "ask 1 (streamed)")[0] == "PASS" and TRACE_A in row(out, "ask 1 (streamed)")[1]
    assert row(out, "ask 2")[0] == "PASS"
    assert row(out, "feedback")[0] == "PASS"
    assert row(out, "prometheus: api target") == ("PASS", "up")
    for histogram in ("http_request_duration_seconds", "rag_stage_duration_seconds"):
        assert row(out, f"prometheus: exemplars {histogram}") == ("PASS", "2/2 trace ids")
    for trace_id in (TRACE_A, TRACE_B):
        assert row(out, f"tempo: trace {trace_id}")[0] == "PASS"
        assert row(out, f"loki: logs of {trace_id}") == ("PASS", "2 lines")
    for uid in ("prometheus", "tempo", "loki"):
        assert row(out, f"grafana: datasource {uid}") == ("PASS", "OK")
    for uid in ("ragwatch-service", "ragwatch-pipeline", "ragwatch-llm", "ragwatch-quality"):
        assert row(out, f"grafana: dashboard {uid}")[0] == "PASS"
    assert "FAIL" not in out


def test_two_asks_by_default_one_streamed_spaced_for_exemplars_then_one_feedback(
    stack, clock, capsys
):
    run(stack, clock, capsys)
    (first_at, first, first_headers), (second_at, second, second_headers) = stack.asks
    assert first["stream"] is True and second["stream"] is False
    assert first["question"] == second["question"] == smoke.DEFAULT_QUESTION
    # 16 s from the end of one answer to the start of the next: past a 15 s scrape interval.
    assert second_at - (first_at + 5.0) >= 16.0
    # Probes are told apart from real traffic: smoke- request ids, and the feedback's reason.
    ids = [first_headers["x-request-id"], second_headers["x-request-id"]]
    assert all(SMOKE_REQUEST_ID.match(i) for i in ids) and ids[0] != ids[1]
    assert stack.feedback == [{"request_id": ids[0], "rating": "up", "reason": "ragwatch smoke"}]


def test_no_feedback_sends_none(stack, clock, capsys):
    code, out = run(stack, clock, capsys, feedback=False)
    assert code == 0
    assert stack.feedback == [] and getattr(stack, "feedback_calls", 0) == 0
    assert not [line for line in out.splitlines() if line.startswith("feedback ")]


def test_the_asks_alternate_streamed_and_not(clock, capsys):
    stack = FakeStack(clock, trace_ids=(TRACE_A, TRACE_B, "c" * 32))
    code, _ = run(stack, clock, capsys, asks=3, spacing_s=20.0)
    assert code == 0
    assert [body["stream"] for _, body, _ in stack.asks] == [True, False, True]
    starts = [at for at, _, _ in stack.asks]
    assert all(b - (a + 5.0) >= 20.0 for a, b in zip(starts, starts[1:], strict=False))


def test_an_api_key_is_sent_as_a_bearer_token(stack, clock, capsys):
    run(stack, clock, capsys, api_key="secret-key")
    api_requests = [r for r in stack.requests if r.url.host == "api.test"]
    assert api_requests and all(
        r.headers["authorization"] == "Bearer secret-key" for r in api_requests
    )
    others = [r for r in stack.requests if r.url.host != "api.test"]
    assert all("authorization" not in r.headers for r in others)


def test_a_skipped_stage_is_not_expected_in_the_trace(stack, clock, capsys):
    """The answer's timings say which timed stages ran: a dense_skipped ask has no dense span."""
    stack.degraded = ["dense_skipped"]
    stack.timings.pop("dense_search")
    stack.traces = {t: full_trace(timings=stack.timings) for t in stack.trace_ids}
    code, out = run(stack, clock, capsys)
    assert code == 0
    assert "dense_skipped" in row(out, "ask 2")[1]


def test_signals_that_arrive_late_are_waited_for(stack, clock, capsys):
    stack.exemplars_after = 3  # the first scrapes have not happened yet
    stack.feedback_404s = 1  # the request row is written asynchronously
    code, out = run(stack, clock, capsys)
    assert code == 0
    assert row(out, "feedback")[0] == "PASS"
    assert stack.exemplar_queries > 3


# Failures: each one is a FAIL row and exit 1, within the wait


def test_a_missing_exemplar_fails_within_the_wait(stack, clock, capsys):
    stack.exemplar_ids = {TRACE_A}
    started = clock.now
    code, out = run(stack, clock, capsys, wait_s=30.0)
    assert code == 1
    result, detail = row(out, "prometheus: exemplars http_request_duration_seconds")
    assert result == "FAIL" and TRACE_B in detail and "1/2" in detail
    assert out.strip().splitlines()[-1].startswith("smoke FAILED")
    # Bounded: the asks (2 x 5 s plus 16 s between them), then at most the wait and one poll.
    assert clock.now - started <= 26.0 + 30.0 + smoke.POLL_INTERVAL_S


def test_the_feedback_and_the_checks_share_one_wait(stack, clock, capsys):
    stack.feedback_404s = 1000  # never accepted
    stack.exemplar_ids = {TRACE_A}  # never complete
    started = clock.now
    code, out = run(stack, clock, capsys, wait_s=30.0)
    assert code == 1
    rated = stack.asks[0][2]["x-request-id"]
    assert row(out, "feedback") == ("FAIL", f"404 for request {rated} after 30 s")
    assert row(out, "prometheus: exemplars http_request_duration_seconds")[0] == "FAIL"
    assert clock.now - started <= 26.0 + 30.0 + smoke.POLL_INTERVAL_S


def test_a_feedback_refused_otherwise_than_404_fails_at_once(stack, clock, capsys):
    stack.feedback_status = 503
    code, out = run(stack, clock, capsys, wait_s=30.0)
    assert code == 1
    rated = stack.asks[0][2]["x-request-id"]
    assert row(out, "feedback") == ("FAIL", f"503 for request {rated}")
    assert stack.feedback_calls == 1  # not retried


def test_a_streamed_error_event_fails_the_ask(stack, clock, capsys):
    stack.stream_events = [("meta", {"request_id": "x"}), ("error", {"detail": "internal error"})]
    code, out = run(stack, clock, capsys, wait_s=4.0)
    assert code == 1
    assert row(out, "ask 1 (streamed)") == ("FAIL", "stream error: internal error")
    assert row(out, "ask 2")[0] == "PASS"


def test_a_stream_without_a_final_event_fails_the_ask(stack, clock, capsys):
    stack.stream_events = [("meta", {"request_id": "x"}), ("delta", {"text": "Yes"})]
    code, out = run(stack, clock, capsys, wait_s=4.0)
    assert code == 1
    assert row(out, "ask 1 (streamed)") == ("FAIL", "the stream ended without an answer")


def test_a_trace_without_an_expected_span_fails_and_names_it(stack, clock, capsys):
    stack.traces[TRACE_B] = [n for n in full_trace() if n != "rerank"]
    code, out = run(stack, clock, capsys, wait_s=10.0)
    assert code == 1
    result, detail = row(out, f"tempo: trace {TRACE_B}")
    assert result == "FAIL" and "rerank" in detail
    assert row(out, f"tempo: trace {TRACE_A}")[0] == "PASS"


def test_a_trace_without_the_answering_model_call_fails(stack, clock, capsys):
    stack.traces[TRACE_A] = full_trace(model="other-model")
    code, out = run(stack, clock, capsys, wait_s=10.0)
    assert code == 1
    assert "chat qwen3:8b" in row(out, f"tempo: trace {TRACE_A}")[1]


def test_a_trace_that_tempo_does_not_have_fails(stack, clock, capsys):
    del stack.traces[TRACE_A]
    code, out = run(stack, clock, capsys, wait_s=10.0)
    assert code == 1
    result, detail = row(out, f"tempo: trace {TRACE_A}")
    assert result == "FAIL" and "not found" in detail


def test_a_trace_without_logs_fails(stack, clock, capsys):
    stack.log_lines[TRACE_B] = 0
    code, out = run(stack, clock, capsys, wait_s=10.0)
    assert code == 1
    assert row(out, f"loki: logs of {TRACE_B}") == ("FAIL", "no log lines after 10 s")


def test_a_down_target_an_unhealthy_datasource_and_a_missing_dashboard_fail(stack, clock, capsys):
    stack.target_health = "down"
    stack.datasource_status["tempo"] = "ERROR"
    del stack.dashboards["ragwatch-llm"]
    code, out = run(stack, clock, capsys, wait_s=10.0)
    assert code == 1
    assert row(out, "prometheus: api target")[0] == "FAIL"
    assert row(out, "grafana: datasource tempo")[0] == "FAIL"
    assert row(out, "grafana: datasource loki")[0] == "PASS"
    result, detail = row(out, "grafana: dashboard ragwatch-llm")
    assert result == "FAIL" and "404" in detail


def test_an_unreachable_api_fails_every_ask_without_a_traceback(clock, capsys):
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(refuse)) as client:
        code = smoke.run_smoke(
            smoke.SmokeOptions(ENDPOINTS, wait_s=4.0),
            client,
            sleep=clock.sleep,
            clock=clock.monotonic,
            wall_clock=clock.wall,
        )
    out = capsys.readouterr().out
    assert code == 1
    result, detail = row(out, "ask 1 (streamed)")
    assert result == "FAIL" and "ConnectError" in detail
    assert row(out, "feedback")[0] == "FAIL"
    assert row(out, "grafana: dashboard ragwatch-service")[0] == "FAIL"


def test_an_answer_without_a_trace_id_fails(stack, clock, capsys):
    """Export off: the API answers, but no trace exists to check."""
    original = stack.ask

    def without_trace_id(request):
        response = original(request)
        del response.headers["x-trace-id"]
        return response

    stack.ask = without_trace_id
    code, out = run(stack, clock, capsys, wait_s=4.0)
    assert code == 1
    result, detail = row(out, "ask 1 (streamed)")
    assert result == "FAIL" and "X-Trace-ID" in detail


def test_a_failed_answer_fails_its_row(stack, clock, capsys):
    original = stack.ask

    def unavailable(request):
        original(request)
        return httpx.Response(503, json={"detail": "no active index"})

    stack.ask = unavailable
    code, out = run(stack, clock, capsys, wait_s=4.0)
    assert code == 1
    assert row(out, "ask 2") == ("FAIL", "HTTP 503")


# The command


def test_the_command_defaults_are_the_compose_ports_on_127_0_0_1():
    args = cli.build_parser().parse_args(["smoke"])
    assert args.api_url == "http://127.0.0.1:8100"
    assert args.prometheus_url == "http://127.0.0.1:9090"
    assert args.tempo_url == "http://127.0.0.1:3200"
    assert args.grafana_url == "http://127.0.0.1:3000"
    assert (args.asks, args.spacing, args.wait) == (2, 16.0, 90.0)
    assert args.api_key is None
    assert args.feedback is True
    assert cli.build_parser().parse_args(["smoke", "--no-feedback"]).feedback is False


@pytest.mark.parametrize(
    "argv",
    [
        ["smoke", "--asks", "0"],
        ["smoke", "--asks", "11"],
        ["smoke", "--asks", "two"],
        ["smoke", "--spacing", "-1"],
        ["smoke", "--wait", "0"],
        ["smoke", "--wait", "inf"],
        ["smoke", "--wait", "nan"],
        ["smoke", "--spacing", "inf"],
        ["smoke", "--spacing", "nan"],
        ["smoke", "--api-url", "127.0.0.1:8100"],  # no scheme
        ["smoke", "--grafana-url", "ftp://127.0.0.1:3000"],
        ["smoke", "--question", "  "],
        ["smoke", "--unknown"],
    ],
)
def test_invalid_arguments_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2


def test_the_command_runs_the_smoke_and_returns_its_exit_code(stack, clock, capsys, monkeypatch):
    monkeypatch.setattr(
        smoke_command, "client_factory", lambda **kw: httpx.Client(transport=stack.transport())
    )
    monkeypatch.setattr(smoke_command, "sleep", clock.sleep)
    monkeypatch.setattr(smoke_command, "clock", clock.monotonic)
    argv = [
        "smoke",
        "--api-url",
        "http://api.test",
        "--prometheus-url",
        "http://prometheus.test/",
        "--tempo-url",
        "http://tempo.test",
        "--grafana-url",
        "http://grafana.test",
        "--spacing",
        "0",
    ]
    assert cli.main(argv) == 0
    assert "smoke passed" in capsys.readouterr().out
    stack.asks.clear()
    assert cli.main([*argv, "--no-feedback"]) == 0
    assert len(stack.feedback) == 1  # the first run's only
    stack.asks.clear()
    stack.log_lines[TRACE_A] = 0
    stack.asks.clear()
    assert cli.main([*argv, "--wait", "1"]) == 1


@pytest.fixture
def http_log_levels():
    """The command quiets the HTTP client's loggers; put them back for the other tests."""
    loggers = [logging.getLogger(name) for name in ("httpx", "httpcore")]
    levels = [logger.level for logger in loggers]
    yield
    for logger, level in zip(loggers, levels, strict=True):
        logger.setLevel(level)


def test_the_command_keeps_the_http_client_s_request_lines_out_of_stderr(
    stack, clock, monkeypatch, caplog, http_log_levels
):
    monkeypatch.setattr(
        smoke_command, "client_factory", lambda **kw: httpx.Client(transport=stack.transport())
    )
    monkeypatch.setattr(smoke_command, "sleep", clock.sleep)
    monkeypatch.setattr(smoke_command, "clock", clock.monotonic)
    argv = ["smoke", "--api-url", "http://api.test", "--prometheus-url", "http://prometheus.test"]
    argv += ["--tempo-url", "http://tempo.test", "--grafana-url", "http://grafana.test"]
    with caplog.at_level(logging.INFO):
        assert cli.main(argv) == 0
    assert [r for r in caplog.records if r.name.startswith(("httpx", "httpcore"))] == []
