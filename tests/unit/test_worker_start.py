"""The worker's start-up: it waits for a database that is still starting, within a bound."""

import logging
import threading

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from ragwatch.config import Settings
from ragwatch.observability.tracing import Telemetry
from ragwatch.worker import service

URL = "postgresql://db/x"
# A connection error names the host and the user; none of it may reach a log line.
SENTINEL = "sentinel-9b2e41"
STARTING_UP = f"connection to server at db.internal, user {SENTINEL}: "
STARTING_UP += "the database system is starting up"


class FakePool:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class Database:
    """ensure_schema and open_pool as the worker reaches them, failing as scripted.

    `schema_errors` and `pool_errors` hold what each call raises, in order; a call past the end
    of its list succeeds. `events` records every call and every wait, in order.
    """

    def __init__(self, monkeypatch, schema_errors=(), pool_errors=()):
        self.events = []
        self.pool = FakePool()
        self._schema_errors = list(schema_errors)
        self._pool_errors = list(pool_errors)
        monkeypatch.setattr(service, "ensure_schema", self.ensure_schema)
        monkeypatch.setattr(service, "open_pool", self.open_pool)

    def ensure_schema(self, url):
        self.events.append(("schema", url))
        if self._schema_errors:
            raise self._schema_errors.pop(0)

    def open_pool(self, url, **options):
        self.events.append(("pool", url))
        if self._pool_errors:
            raise self._pool_errors.pop(0)
        return self.pool

    def wait(self, delay):
        self.events.append(("wait", delay))
        return False  # not asked to stop

    @property
    def delays(self):
        return [value for kind, value in self.events if kind == "wait"]

    @property
    def schema_calls(self):
        return [event for event in self.events if event[0] == "schema"]


def build(database, wait=None):
    settings = Settings(_env_file=None, database_url=URL)
    return service.build_worker(settings, host="127.0.0.1", port=0, wait=wait or database.wait)


def starting_up():
    return psycopg.OperationalError(STARTING_UP)


def start_warnings(caplog):
    return [
        record
        for record in caplog.records
        if record.name == service.log.name and record.levelno == logging.WARNING
    ]


def test_the_retry_schedule_is_six_attempts_and_twenty_five_seconds_of_waiting():
    assert service.START_ATTEMPTS == 6
    assert service.START_RETRY_DELAYS_S == (1.0, 2.0, 4.0, 8.0, 10.0)
    assert sum(service.START_RETRY_DELAYS_S) == 25.0


def test_a_first_attempt_that_succeeds_waits_for_nothing(monkeypatch, caplog):
    database = Database(monkeypatch)
    with caplog.at_level(logging.WARNING):
        build(database).close()
    assert database.events == [("schema", URL), ("pool", URL)]
    assert caplog.records == []


def test_a_database_that_is_starting_up_is_waited_for(monkeypatch, caplog):
    database = Database(monkeypatch, schema_errors=[starting_up(), starting_up()])
    with caplog.at_level(logging.WARNING):
        build(database).close()
    assert database.events == [
        ("schema", URL),
        ("wait", 1.0),
        ("schema", URL),
        ("wait", 2.0),
        ("schema", URL),  # the third attempt: the schema, then the pool
        ("pool", URL),
    ]
    warnings = start_warnings(caplog)
    assert len(warnings) == 2
    for number, record in enumerate(warnings, start=1):
        text = record.getMessage()
        assert "OperationalError" in text  # the type
        assert f"attempt {number} of {service.START_ATTEMPTS}" in text  # the attempt
        assert f"{service.START_RETRY_DELAYS_S[number - 1]:g} s" in text  # the delay
        assert record.exc_info is None  # a traceback would print the message
    assert SENTINEL not in caplog.text and "db.internal" not in caplog.text


def test_the_schema_and_the_pool_are_retried_as_a_unit(monkeypatch):
    """A pool that cannot open after the schema succeeded starts the pair over."""
    database = Database(monkeypatch, pool_errors=[PoolTimeout("no connection")])
    build(database).close()
    assert database.events == [
        ("schema", URL),
        ("pool", URL),
        ("wait", 1.0),
        ("schema", URL),
        ("pool", URL),
    ]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(psycopg.ProgrammingError("syntax error"), id="ProgrammingError"),
        pytest.param(psycopg.errors.InsufficientPrivilege("denied"), id="InsufficientPrivilege"),
        pytest.param(RuntimeError("boom"), id="RuntimeError"),
    ],
)
@pytest.mark.parametrize("failing", ["schema", "pool"])
def test_any_other_error_propagates_at_once(monkeypatch, failing, error):
    database = Database(monkeypatch, **{f"{failing}_errors": [error]})
    with pytest.raises(type(error)) as raised:
        build(database)
    assert raised.value is error
    assert database.delays == []  # no wait
    assert len(database.schema_calls) == 1  # no second attempt


def test_when_every_attempt_fails_the_last_error_propagates(monkeypatch, caplog):
    errors = [psycopg.OperationalError(f"attempt {n}") for n in range(service.START_ATTEMPTS)]
    database = Database(monkeypatch, schema_errors=errors)
    with caplog.at_level(logging.WARNING), pytest.raises(psycopg.OperationalError) as raised:
        build(database)
    assert raised.value is errors[-1]
    assert len(database.schema_calls) == service.START_ATTEMPTS
    assert database.delays == [1.0, 2.0, 4.0, 8.0, 10.0]
    assert sum(database.delays) <= 25.0
    assert ("pool", URL) not in database.events
    # One WARNING for each failed attempt, the last one saying that it gives up.
    warnings = start_warnings(caplog)
    assert len(warnings) == service.START_ATTEMPTS
    assert "giving up" in warnings[-1].getMessage()
    assert all("OperationalError" in r.getMessage() for r in warnings)


def test_a_stop_request_ends_the_retrying_and_re_raises_the_error(monkeypatch):
    first = starting_up()
    database = Database(monkeypatch, schema_errors=[first, starting_up()])

    def stopped(delay):
        database.events.append(("wait", delay))
        return True  # Event.wait returns True when the event is set

    with pytest.raises(psycopg.OperationalError) as raised:
        build(database, wait=stopped)
    assert raised.value is first
    assert database.events == [("schema", URL), ("wait", 1.0)]  # no second attempt


def test_the_pool_is_closed_when_the_wiring_after_it_fails(monkeypatch):
    database = Database(monkeypatch)

    def failing_policy(*args):
        raise RuntimeError("bad retention settings")

    monkeypatch.setattr(service, "RetentionPolicy", failing_policy)
    with pytest.raises(RuntimeError, match="bad retention settings"):
        build(database)
    assert database.pool.closed
    assert database.delays == []


def test_run_worker_waits_on_the_stop_event(monkeypatch):
    """The wait of the retry is the stop event's: a SIGTERM ends it at once."""
    received = {}

    class FakeWorker:
        def run(self, stop):
            pass

        def close(self):
            pass

    def build_worker(settings, **options):
        received.update(options)
        return FakeWorker()

    monkeypatch.setattr(service, "build_telemetry", lambda settings, **options: Telemetry())
    monkeypatch.setattr(service, "build_worker", build_worker)
    stop = threading.Event()
    assert service.run_worker(Settings(_env_file=None), host="127.0.0.1", port=0, stop=stop) == 0
    assert received["wait"] == stop.wait
