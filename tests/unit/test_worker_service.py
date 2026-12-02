"""The worker service (design §3): its metrics, HTTP endpoints, jobs and `ragwatch worker`."""

import io
import json
import logging
import signal
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client.openmetrics.parser import text_string_to_metric_families

from ragwatch import cli
from ragwatch.commands import worker as worker_command
from ragwatch.config import Settings
from ragwatch.observability.tracing import Telemetry, build_telemetry
from ragwatch.worker import service
from ragwatch.worker.drift_job import DriftJob
from ragwatch.worker.http import WorkerHttpServer
from ragwatch.worker.metrics import WorkerMetrics
from ragwatch.worker.retention import RetentionJob, RetentionPolicy

OPENMETRICS = "application/openmetrics-text; version=1.0.0; charset=utf-8"
JOBS = service.JOB_NAMES
TABLES = ("requests", "feedback", "judge_results", "drift_reports")


def families(metrics):
    body, _ = metrics.render(OPENMETRICS)
    return {family.name: family for family in text_string_to_metric_families(body.decode())}


def values(family, sample_name, label):
    return {s.labels.get(label): s.value for s in family.samples if s.name == sample_name}


def sample(metrics, name, labels=None):
    return metrics.registry.get_sample_value(name, labels or {})


# Metrics


def test_every_worker_series_is_exposed_and_starts_at_zero():
    found = families(WorkerMetrics(JOBS))
    runs = {
        (s.labels["job"], s.labels["outcome"]): s.value
        for s in found["worker_job_runs"].samples
        if s.name == "worker_job_runs_total"
    }
    assert runs == {(job, outcome): 0 for job in JOBS for outcome in ("success", "failure")}
    durations = values(
        found["worker_job_duration_seconds"], "worker_job_duration_seconds_count", "job"
    )
    assert durations == dict.fromkeys(JOBS, 0)
    last_success = found["worker_job_last_success_timestamp_seconds"]
    assert values(last_success, last_success.name, "job") == dict.fromkeys(JOBS, 0)
    assert next(iter(found["worker_start_timestamp_seconds"].samples)).value > 0
    assert values(found["rag_judge_backlog"], "rag_judge_backlog", "") == {None: 0}
    dropped = values(found["rag_judge_dropped"], "rag_judge_dropped_total", "reason")
    assert dropped == {"backlog_full": 0}
    purged = values(found["rag_retention_purged_rows"], "rag_retention_purged_rows_total", "table")
    assert purged == dict.fromkeys(TABLES, 0)


def test_labels_stay_bounded_and_recording_never_raises(caplog):
    metrics = WorkerMetrics(["judge"])
    metrics.record_job("surprise", "weird", 0.5, 1.0)
    metrics.record_purged("users", 3)
    metrics.record_judge_dropped("no reason", 2)
    metrics.record_purged("requests", "many")  # a bug in a caller: logged, not raised
    assert sample(metrics, "worker_job_runs_total", {"job": "other", "outcome": "other"}) == 1
    assert sample(metrics, "rag_retention_purged_rows_total", {"table": "other"}) == 3
    assert sample(metrics, "rag_judge_dropped_total", {"reason": "other"}) == 2
    assert "could not record record_purged" in caplog.text


def test_the_judge_backlog_and_drops_are_recorded():
    metrics = WorkerMetrics(JOBS)
    metrics.set_judge_backlog(12)
    metrics.record_judge_dropped("backlog_full", 3)
    assert sample(metrics, "rag_judge_backlog") == 12
    assert sample(metrics, "rag_judge_dropped_total", {"reason": "backlog_full"}) == 3


# HTTP endpoints


@pytest.fixture
def server():
    state = SimpleNamespace(ready=True)
    metrics = WorkerMetrics(JOBS)

    def ready():
        if isinstance(state.ready, Exception):
            raise state.ready
        return state.ready

    http = WorkerHttpServer("127.0.0.1", 0, render_metrics=metrics.render, ready=ready)
    http.start()
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{http.port}", timeout=5.0) as client:
            yield SimpleNamespace(client=client, state=state, metrics=metrics)
    finally:
        http.stop()


def test_healthz_says_the_process_is_up(server):
    response = server.client.get("/healthz")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_readyz_follows_the_database(server):
    ready = server.client.get("/readyz")
    assert ready.status_code == 200 and ready.json() == {"status": "ready", "database": True}
    for down in (False, RuntimeError("connection refused")):
        server.state.ready = down
        response = server.client.get("/readyz")
        assert response.status_code == 503
        assert response.json() == {"status": "not_ready", "database": False}


def test_metrics_are_openmetrics_when_the_scraper_asks(server):
    server.metrics.set_judge_backlog(4)
    scraped = server.client.get("/metrics", headers={"Accept": OPENMETRICS})
    assert scraped.status_code == 200
    assert scraped.headers["content-type"].startswith("application/openmetrics-text")
    assert scraped.text.endswith("# EOF\n") and "rag_judge_backlog 4.0" in scraped.text
    classic = server.client.get("/metrics")
    assert classic.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert "# EOF" not in classic.text


def test_other_paths_are_not_found(server):
    for path in ("/", "/v1/ask", "/metricsx"):
        assert server.client.get(path).status_code == 404


def test_stopping_the_server_is_prompt_and_frees_its_port():
    metrics = WorkerMetrics(JOBS)
    http = WorkerHttpServer("127.0.0.1", 0, render_metrics=metrics.render, ready=lambda: True)
    http.start()
    port = http.port
    started = time.monotonic()
    http.stop()
    assert time.monotonic() - started < 2.0
    with pytest.raises(httpx.TransportError):
        httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1.0)


# Jobs


def test_worker_reports_judge_and_drift_measurements():
    metrics = WorkerMetrics(JOBS)
    labels = {"metric": "relevance", "provider": "ollama", "variant": "stable"}
    metrics.record_judge_result("scored")
    metrics.record_judge_score("ollama", "stable", None, 1.0)
    scores = {"js_topic": 0.3, "ood_rate": 0.1, "lang_es_share": 0.2}
    metrics.set_drift_report(scores, dict.fromkeys(scores, 0.15), 30, 1234.0)
    metrics.record_drift_pass("too_few")

    assert sample(metrics, "rag_judge_results_total", {"outcome": "scored"}) == 1
    assert sample(metrics, "rag_judge_score_count", labels) == 1
    assert sample(metrics, "rag_judge_score_count", {**labels, "metric": "faithfulness"}) == 0
    assert sample(metrics, "rag_drift_score", {"method": "js_topic"}) == 0.3
    assert sample(metrics, "rag_drift_threshold", {"method": "lang_es_share"}) == 0.15
    assert sample(metrics, "rag_drift_report_timestamp_seconds") == 1234.0
    assert sample(metrics, "rag_drift_window_size") == 30
    assert sample(metrics, "rag_drift_passes_total", {"outcome": "too_few"}) == 1


def test_the_retention_job_purges_by_its_policy_and_counts_the_rows(caplog):
    metrics = WorkerMetrics(JOBS)
    calls = []

    def purge(pool, now, policy):
        calls.append((pool, now, policy))
        return {"requests": 2, "feedback": 1, "judge_results": 0, "drift_reports": 3}

    policy = RetentionPolicy(request_days=30, drift_report_days=90)
    job = RetentionJob("the pool", metrics, policy, wall_clock=lambda: 1_760_270_400.0, purge=purge)
    with caplog.at_level(logging.INFO, logger="ragwatch.worker.retention"):
        job()
        job()
    now = datetime.fromtimestamp(1_760_270_400.0, UTC)
    assert calls == [("the pool", now, policy)] * 2
    purged = {t: sample(metrics, "rag_retention_purged_rows_total", {"table": t}) for t in TABLES}
    assert purged == {"requests": 4, "feedback": 2, "judge_results": 0, "drift_reports": 6}
    assert "purged 2 requests" in caplog.text


# Wiring


class FakePool:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


@pytest.fixture
def offline(monkeypatch):
    """build_worker without Postgres: the schema and pool calls are recorded."""
    calls = []
    pool = FakePool()
    monkeypatch.setattr(service, "ensure_schema", lambda url: calls.append(("schema", url)))

    def open_pool(url, **options):
        calls.append(("pool", url))
        return pool

    monkeypatch.setattr(service, "open_pool", open_pool)
    return SimpleNamespace(calls=calls, pool=pool)


def test_the_worker_runs_judge_drift_and_retention_on_their_intervals(offline):
    settings = Settings(
        _env_file=None, database_url="postgresql://db/x", retention_days=7, drift_retention_days=60
    )
    worker = service.build_worker(settings, host="127.0.0.1", port=0)
    try:
        jobs = {job.name: job for job in worker.scheduler.jobs}
        assert [(job.name, job.interval_s) for job in worker.scheduler.jobs] == [
            ("judge", 30.0),
            ("drift", 300.0),
            ("retention", 86400.0),
        ]
        # A job missing from JOB_NAMES would be counted as "other" without a word.
        assert tuple(job.name for job in worker.scheduler.jobs) == service.JOB_NAMES
        assert isinstance(jobs["drift"].run, DriftJob)
        assert jobs["retention"].run.policy == RetentionPolicy(7, 60)
        assert offline.calls == [("schema", "postgresql://db/x"), ("pool", "postgresql://db/x")]
        assert set(families(worker.metrics)) >= {"worker_job_runs", "rag_judge_backlog"}
    finally:
        worker.close()
    assert offline.pool.closed


def test_run_worker_exports_as_ragwatch_worker_and_logs_json_lines_only(monkeypatch, capsys):
    built = []

    def recording_build_telemetry(settings, **options):
        built.append(options)
        return Telemetry()

    class FakeWorker:
        closed = False

        def run(self, stop):
            logging.getLogger("ragwatch.worker.test").warning("the worker is running")

        def close(self):
            FakeWorker.closed = True

    monkeypatch.setattr(service, "build_telemetry", recording_build_telemetry)
    monkeypatch.setattr(service, "build_worker", lambda settings, **options: FakeWorker())
    plain = io.StringIO()  # the CLI's plain-text handler (logging.basicConfig in cli.main)
    cli_handler = logging.StreamHandler(plain)
    root = logging.getLogger()
    root.addHandler(cli_handler)
    try:
        stop = threading.Event()
        code = service.run_worker(Settings(_env_file=None), host="127.0.0.1", port=0, stop=stop)
        assert cli_handler in root.handlers  # given back once the worker is done
    finally:
        root.removeHandler(cli_handler)
    assert code == 0 and FakeWorker.closed
    assert built == [{"service_name": "ragwatch-worker"}]
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line]
    assert [line["message"] for line in lines].count("the worker is running") == 1
    assert plain.getvalue() == ""  # and not a second time, as plain text


def test_the_worker_exports_traces_and_logs_under_its_own_service_name():
    settings = Settings(_env_file=None, otel_endpoint="http://otel-collector:4318")
    telemetry = build_telemetry(
        settings,
        service_name="ragwatch-worker",
        span_exporter=lambda **options: InMemorySpanExporter(),
        log_exporter=lambda **options: InMemoryLogRecordExporter(),
    )
    try:
        for provider in (telemetry.tracer_provider, telemetry.logger_provider):
            assert provider.resource.attributes["service.name"] == "ragwatch-worker"
    finally:
        telemetry.shutdown()


# The command


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_sigterm_and_sigint_ask_the_worker_to_stop(signum):
    stop = threading.Event()
    before = signal.getsignal(signum)
    restore = service.install_stop_handlers(stop)
    try:
        signal.raise_signal(signum)
        assert stop.wait(1.0)
    finally:
        restore()
    assert signal.getsignal(signum) is before


def test_ragwatch_worker_runs_the_worker_until_asked_to_stop(monkeypatch):
    seen = {}

    def run_worker(settings, *, host, port, stop):
        seen.update(host=host, port=port, stopped=stop.is_set())
        signal.raise_signal(signal.SIGTERM)  # docker stop
        seen["stopped_by_sigterm"] = stop.wait(1.0)
        return 0

    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(worker_command, "run_worker", run_worker)
    assert cli.main(["worker", "--port", "8123"]) == 0
    assert seen == {"host": "127.0.0.1", "port": 8123, "stopped": False, "stopped_by_sigterm": True}
    assert signal.getsignal(signal.SIGTERM) is before


def test_the_worker_command_listens_on_its_container_port_by_default():
    args = cli.build_parser().parse_args(["worker"])
    assert (args.host, args.port) == ("127.0.0.1", 8001)
    args = cli.build_parser().parse_args(["worker", "--host", "0.0.0.0"])
    assert args.host == "0.0.0.0"
