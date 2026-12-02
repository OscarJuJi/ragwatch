"""The worker's scheduler: named periodic jobs on an injectable clock (design §3, §9)."""

import logging
import threading
import time

import pytest
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from prometheus_client.openmetrics.parser import text_string_to_metric_families

from ragwatch.worker.metrics import WorkerMetrics
from ragwatch.worker.scheduler import MAX_SLEEP_S, Job, Scheduler
from tests.support.telemetry import in_memory_telemetry

OPENMETRICS = "application/openmetrics-text; version=1.0.0; charset=utf-8"


class FakeClock:
    """Seconds that pass only when the loop sleeps, or when a job says it took time."""

    def __init__(self, now=0.0):
        self.now = now
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def run_until(scheduler, clock, end):
    """Run the scheduler's loop on the fake clock until it reaches `end`, then stop it."""
    stop = threading.Event()

    def sleep(seconds):
        clock.sleep(seconds)
        if clock.now >= end:
            stop.set()

    scheduler.run(stop, sleep=sleep)


def sample(metrics, name, labels=None):
    return metrics.registry.get_sample_value(name, labels or {})


def recorder(runs, name, clock):
    return lambda: runs.append((name, clock.now))


def test_each_job_runs_at_once_then_every_interval_in_job_order():
    clock = FakeClock()
    runs = []
    jobs = [
        Job("fast", 10.0, recorder(runs, "fast", clock)),
        Job("slow", 25.0, recorder(runs, "slow", clock)),
    ]
    run_until(Scheduler(jobs, WorkerMetrics(["fast", "slow"]), clock=clock), clock, 60.0)
    assert runs == [
        ("fast", 0.0),
        ("slow", 0.0),
        ("fast", 10.0),
        ("fast", 20.0),
        ("slow", 25.0),
        ("fast", 30.0),
        ("fast", 40.0),
        ("fast", 50.0),
        ("slow", 50.0),
    ]
    # It sleeps until the next job is due, in slices short enough to notice a stop request.
    assert max(clock.sleeps) == MAX_SLEEP_S and min(clock.sleeps) > 0


def test_a_late_wake_up_keeps_the_job_on_its_schedule():
    clock = FakeClock()
    runs = []
    scheduler = Scheduler(
        [Job("job", 10.0, recorder(runs, "job", clock))], WorkerMetrics(["job"]), clock=clock
    )
    assert scheduler.run_due() == ["job"]
    clock.now = 13.5  # woken late
    assert scheduler.run_due() == ["job"]
    assert scheduler.seconds_until_due() == 6.5  # next at 20, not at 23.5
    clock.now = 19.9
    assert scheduler.run_due() == []


def test_a_job_that_overruns_its_interval_skips_the_runs_it_missed():
    clock = FakeClock()
    starts = []

    def slow():
        starts.append(clock.now)
        clock.now += 25.0  # two and a half intervals

    run_until(Scheduler([Job("slow", 10.0, slow)], WorkerMetrics(["slow"]), clock=clock), clock, 70)
    assert starts == [0.0, 30.0, 60.0]  # never back to back to catch up at 10 and 20


def test_a_failing_job_is_logged_and_counted_and_the_loop_goes_on(caplog):
    clock = FakeClock()
    runs = []

    def broken():
        runs.append("broken")
        raise RuntimeError("cannot reach the database at secret-host")

    jobs = [Job("broken", 10.0, broken), Job("healthy", 10.0, lambda: runs.append("healthy"))]
    metrics = WorkerMetrics(["broken", "healthy"])
    with caplog.at_level(logging.INFO, logger="ragwatch.worker.scheduler"):
        run_until(Scheduler(jobs, metrics, clock=clock), clock, 25.0)
    assert runs == ["broken", "healthy"] * 3  # at 0, 10 and 20
    runs_total = "worker_job_runs_total"
    assert sample(metrics, runs_total, {"job": "broken", "outcome": "failure"}) == 3
    assert sample(metrics, runs_total, {"job": "broken", "outcome": "success"}) == 0
    assert sample(metrics, runs_total, {"job": "healthy", "outcome": "success"}) == 3
    last_success = "worker_job_last_success_timestamp_seconds"
    assert sample(metrics, last_success, {"job": "broken"}) == 0  # never succeeded
    failures = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(failures) == 3 and all("job broken failed" in r.getMessage() for r in failures)
    # Like every log line of the services: the error's type and frames, not its message.
    assert failures[0].__dict__["exception.type"] == "RuntimeError"
    assert "secret-host" not in caplog.text


def test_a_run_records_its_duration_and_the_time_it_succeeded():
    clock, wall = FakeClock(100.0), FakeClock(1_760_270_400.0)

    def job():
        clock.now += 2.5

    metrics = WorkerMetrics(["job"])
    Scheduler([Job("job", 60.0, job)], metrics, clock=clock, wall_clock=wall).run_due()
    assert sample(metrics, "worker_job_duration_seconds_count", {"job": "job"}) == 1
    assert sample(metrics, "worker_job_duration_seconds_sum", {"job": "job"}) == 2.5
    assert sample(metrics, "worker_job_last_success_timestamp_seconds", {"job": "job"}) == (
        1_760_270_400.0
    )


def test_each_run_is_one_span_whose_trace_the_duration_exemplar_points_to():
    otel = in_memory_telemetry()

    def broken():
        raise ValueError("bad row")

    metrics = WorkerMetrics(["fine", "broken"])
    jobs = [Job("fine", 10.0, lambda: None), Job("broken", 10.0, broken)]
    Scheduler(jobs, metrics, tracer=otel.telemetry.tracer).run_due()
    spans = {span.name: span for span in otel.spans.get_finished_spans()}
    assert set(spans) == {"job fine", "job broken"}
    fine, failed = spans["job fine"], spans["job broken"]
    assert fine.parent is None and failed.parent is None  # each run is a trace of its own
    assert fine.context.trace_id != failed.context.trace_id
    assert dict(fine.attributes) == {"ragwatch.job.name": "fine", "ragwatch.job.outcome": "success"}
    assert fine.status.status_code is StatusCode.UNSET
    assert failed.attributes["ragwatch.job.outcome"] == "failure"
    assert failed.attributes["error.type"] == "ValueError"
    assert failed.status.status_code is StatusCode.ERROR
    body, _ = metrics.render(OPENMETRICS)
    exemplars = {
        s.labels["job"]: s.exemplar.labels["trace_id"]
        for family in text_string_to_metric_families(body.decode())
        if family.name == "worker_job_duration_seconds"
        for s in family.samples
        if s.exemplar is not None
    }
    assert exemplars == {
        "fine": trace.format_trace_id(fine.context.trace_id),
        "broken": trace.format_trace_id(failed.context.trace_id),
    }


def test_a_stop_requested_during_a_run_starts_no_further_job():
    stop = threading.Event()
    runs = []

    def first():
        runs.append("first")
        stop.set()  # SIGTERM arrives while this job runs

    jobs = [Job("first", 10.0, first), Job("second", 10.0, lambda: runs.append("second"))]
    Scheduler(jobs, WorkerMetrics(["first", "second"]), clock=FakeClock()).run(
        stop, sleep=lambda seconds: None
    )
    assert runs == ["first"]


def test_the_loop_stops_promptly_when_asked_while_it_waits():
    ran = threading.Event()
    stop = threading.Event()
    scheduler = Scheduler([Job("hourly", 3600.0, ran.set)], WorkerMetrics(["hourly"]))
    loop = threading.Thread(target=scheduler.run, args=(stop,))
    loop.start()
    try:
        assert ran.wait(2.0)  # at once, then nothing for an hour
        asked = time.monotonic()
        stop.set()
        loop.join(2.0)
    finally:
        stop.set()
    assert not loop.is_alive() and time.monotonic() - asked < 1.0


def test_job_names_are_unique_and_intervals_positive():
    metrics = WorkerMetrics(["same", "zero"])
    with pytest.raises(ValueError, match="same"):
        Scheduler([Job("same", 1.0, lambda: None), Job("same", 2.0, lambda: None)], metrics)
    with pytest.raises(ValueError, match="zero"):
        Scheduler([Job("zero", 0.0, lambda: None)], metrics)
