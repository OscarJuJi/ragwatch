"""The worker's run and its shutdown: the order of the steps, and what happens when one fails."""

import logging
import threading

import pytest

from ragwatch.config import Settings
from ragwatch.worker import service
from ragwatch.worker.metrics import WorkerMetrics
from ragwatch.worker.scheduler import Job

PORT = 4321
STARTED = (
    f"log: worker started: endpoints on port {PORT}, jobs judge every 30 s, retention every 86400 s"
)
# What Worker.run does, step by step, and what run_worker does around it.
RUN = ["http.start", STARTED, "scheduler.run", "log: worker stopping", "http.stop"]
SET_UP = ["detach_handlers", "configure_logging", "build_worker"]
CLOSE = ["http.stop", "pool.close", "log: worker stopped"]
TEAR_DOWN = ["telemetry.shutdown", "restore_logging", "restore_handlers"]


class FakeHttp:
    port = PORT

    def __init__(self, events):
        self._events = events

    def start(self):
        self._events.append("http.start")

    def stop(self):
        self._events.append("http.stop")


class FakeScheduler:
    jobs = (Job("judge", 30.0, lambda: None), Job("retention", 86400.0, lambda: None))

    def __init__(self, events, error=None):
        self._events = events
        self._error = error
        self.stopped_by = None

    def run(self, stop):
        self._events.append("scheduler.run")
        self.stopped_by = stop
        if self._error is not None:
            raise self._error


class FakePool:
    def __init__(self, events):
        self._events = events

    def close(self):
        self._events.append("pool.close")


class Lines(logging.Handler):
    def __init__(self, events):
        super().__init__()
        self._events = events

    def emit(self, record):
        self._events.append(f"log: {record.getMessage()}")


@pytest.fixture
def events():
    """The calls of the fakes and the lines that the worker logs, in the order they happen."""
    recorded = []
    handler = Lines(recorded)
    level = service.log.level
    service.log.addHandler(handler)
    service.log.setLevel(logging.INFO)
    try:
        yield recorded
    finally:
        service.log.removeHandler(handler)
        service.log.setLevel(level)


def make_worker(events, scheduler_error=None):
    scheduler = FakeScheduler(events, scheduler_error)
    metrics = WorkerMetrics(service.JOB_NAMES)
    return service.Worker(scheduler, metrics, FakeHttp(events), FakePool(events)), scheduler


@pytest.fixture
def chain(monkeypatch, events):
    """run_worker with the steps around the worker recorded in `events`; the worker comes from
    `chain.run(build_worker)`."""

    class FakeTelemetry:
        log_handler = None

        def shutdown(self):
            events.append("telemetry.shutdown")

    def detach_plain_handlers():
        events.append("detach_handlers")
        return lambda: events.append("restore_handlers")

    def configure_logging(**options):
        events.append("configure_logging")
        return lambda: events.append("restore_logging")

    monkeypatch.setattr(service, "build_telemetry", lambda settings, **options: FakeTelemetry())
    monkeypatch.setattr(service, "_detach_plain_handlers", detach_plain_handlers)
    monkeypatch.setattr(service, "configure_logging", configure_logging)

    def run(build_worker):
        def recording_build_worker(settings, **options):
            events.append("build_worker")
            return build_worker()

        monkeypatch.setattr(service, "build_worker", recording_build_worker)
        stop = threading.Event()
        code = service.run_worker(Settings(_env_file=None), host="127.0.0.1", port=0, stop=stop)
        return code, stop

    return run


# Worker.run and Worker.close


def test_run_starts_the_server_then_the_scheduler_and_stops_the_server_last(events):
    worker, scheduler = make_worker(events)
    stop = threading.Event()
    worker.run(stop)
    assert events == RUN
    assert scheduler.stopped_by is stop


def test_run_stops_the_server_and_lets_the_error_through_when_the_scheduler_raises(events):
    error = RuntimeError("a job took the scheduler down")
    worker, _ = make_worker(events, scheduler_error=error)
    with pytest.raises(RuntimeError) as raised:
        worker.run(threading.Event())
    assert raised.value is error
    assert events == RUN


def test_close_stops_the_server_before_it_closes_the_pool(events):
    worker, _ = make_worker(events)
    worker.close()
    assert events == ["http.stop", "pool.close"]


# run_worker


def test_run_worker_closes_the_worker_then_logs_then_shuts_down_then_restores_the_logging(
    chain, events
):
    worker, scheduler = make_worker(events)
    code, stop = chain(lambda: worker)
    assert code == 0
    assert scheduler.stopped_by is stop
    assert events == SET_UP + RUN + CLOSE + TEAR_DOWN


def test_run_worker_cleans_up_without_a_worker_when_building_it_fails(chain, events):
    error = RuntimeError("the database never came up")

    def fails():
        raise error

    with pytest.raises(RuntimeError) as raised:
        chain(fails)
    assert raised.value is error  # not an error about a worker that does not exist
    assert events == SET_UP + TEAR_DOWN  # no worker.close(), no "worker stopped"


def test_run_worker_closes_the_worker_and_cleans_up_when_the_scheduler_raises(chain, events):
    error = RuntimeError("a job took the scheduler down")
    worker, _ = make_worker(events, scheduler_error=error)
    with pytest.raises(RuntimeError) as raised:
        chain(lambda: worker)
    assert raised.value is error
    assert events == SET_UP + RUN + CLOSE + TEAR_DOWN
