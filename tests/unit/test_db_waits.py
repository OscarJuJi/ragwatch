"""Database waits are bounded by the stage timeouts; the request log drops instead of queueing."""

import dataclasses
import logging
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest
from psycopg.errors import QueryCanceled
from psycopg_pool import PoolTimeout

import ragwatch.request_log as request_log_module
from ragwatch import db
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.index.embed import HashingEmbedder
from ragwatch.index.store import IndexStore
from ragwatch.request_log import RequestLog
from ragwatch.retrieval.config import RetrievalConfig
from ragwatch.retrieval.hybrid import HybridRetriever
from tests.support.pipeline import make_pipeline
from tests.support.retrieval import build_sample_index

RESULT = make_pipeline(FakeProvider("ollama")).ask(
    "Is emotion recognition in the workplace prohibited?", request_id="req-waits-0001"
)
LAST = dataclasses.replace(RESULT, request_id="req-waits-0002")
VECTOR = np.zeros(1024, dtype=np.float32)


class FakeCursor:
    rowcount = 1

    def fetchall(self):
        return []

    def fetchone(self):
        return ("stable",)


class FakeConnection:
    """Records its statements as (sql, params), with BEGIN and COMMIT around a transaction."""

    def __init__(self):
        self.statements = []

    @contextmanager
    def transaction(self):
        self.statements.append(("BEGIN", None))
        yield
        self.statements.append(("COMMIT", None))

    def execute(self, query, params=None):
        self.statements.append((" ".join(query.split()), params))
        return FakeCursor()


class RecordingPool:
    """Stands in for psycopg_pool.ConnectionPool: records connection timeouts and statements."""

    def __init__(self):
        self.timeouts = []
        self.connections = []  # every FakeConnection handed out, in order
        self._entered = threading.Condition()

    @property
    def inserted(self):
        """The parameters of every INSERT, in order; a request row starts with its id."""
        return [
            params
            for connection in self.connections
            for sql, params in connection.statements
            if sql.startswith("INSERT")
        ]

    def wait_for_connections(self, count, timeout=5.0):
        """Wait until `count` writes are running, i.e. none of them is still queued."""
        with self._entered:
            return self._entered.wait_for(lambda: len(self.timeouts) >= count, timeout)

    def _enter(self, timeout):
        with self._entered:
            self.timeouts.append(timeout)
            self._entered.notify_all()
            return len(self.timeouts)

    def _new_connection(self):
        connection = FakeConnection()
        self.connections.append(connection)
        return connection

    @contextmanager
    def connection(self, timeout=None):
        self._enter(timeout)
        yield self._new_connection()


class GatedPool(RecordingPool):
    """Holds every connection until `gate` opens; the second connection then fails."""

    def __init__(self):
        super().__init__()
        self.gate = threading.Event()

    @contextmanager
    def connection(self, timeout=None):
        number = self._enter(timeout)
        self.gate.wait(5.0)
        if number == 2:
            raise RuntimeError("database is down")
        yield self._new_connection()


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class SlowPool(RecordingPool):
    """Handing out a connection takes `wait_s` seconds of a fake clock."""

    def __init__(self, clock, wait_s):
        super().__init__()
        self._clock = clock
        self._wait_s = wait_s

    @contextmanager
    def connection(self, timeout=None):
        self._enter(timeout)
        self._clock.now += self._wait_s
        yield self._new_connection()


class DownPool(RecordingPool):
    """Postgres is down: every wait for a connection lasts its whole timeout, then fails."""

    def connection(self, timeout=None):
        self._enter(timeout)
        time.sleep(timeout)
        raise PoolTimeout(f"couldn't get a connection after {timeout:.2f} sec")


def wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.001)
    return True


def test_open_pool_bounds_the_wait_for_a_connection(monkeypatch):
    created = []

    class FakeConnectionPool:
        def __init__(self, conninfo, **kwargs):
            created.append(kwargs)

        def wait(self, timeout):
            pass

        def close(self):
            pass

    monkeypatch.setattr(db, "ConnectionPool", FakeConnectionPool)
    db.open_pool("postgresql://example")
    db.open_pool("postgresql://example", timeout=0.5)
    assert [kwargs["timeout"] for kwargs in created] == [5.0, 0.5]


@pytest.mark.parametrize("error", [PoolTimeout("couldn't open the pool"), KeyboardInterrupt()])
def test_open_pool_closes_a_pool_that_did_not_come_up(monkeypatch, error):
    """A pool whose wait fails keeps its background threads until it is closed."""
    pools = []

    class FakeConnectionPool:
        def __init__(self, conninfo, **kwargs):
            self.closed = False
            pools.append(self)

        def wait(self, timeout):
            raise error

        def close(self):
            self.closed = True

    monkeypatch.setattr(db, "ConnectionPool", FakeConnectionPool)
    with pytest.raises(type(error)) as raised:
        db.open_pool("postgresql://example")
    assert raised.value is error  # the error of the wait, not another
    (pool,) = pools
    assert pool.closed


@pytest.mark.parametrize("lock_timeout_s", [0, 0.0, -1.0, float("nan")])
def test_ensure_schema_refuses_a_lock_timeout_that_would_switch_the_timeout_off(
    monkeypatch, lock_timeout_s
):
    """lock_timeout = 0 means no timeout in PostgreSQL: a start would wait for ever."""

    def connect(*args, **kwargs):
        raise AssertionError("it must refuse before connecting")

    monkeypatch.setattr(db.psycopg, "connect", connect)
    with pytest.raises(ValueError, match="lock_timeout_s must be positive"):
        db.ensure_schema("postgresql://example", lock_timeout_s=lock_timeout_s)


def test_dense_search_waits_for_a_connection_no_longer_than_its_timeout():
    pool = RecordingPool()
    store = IndexStore(pool)
    store.dense_search("v1", VECTOR, 5, 1000)
    with pytest.raises(QueryCanceled):  # a zero budget is spent before the query can run
        store.dense_search("v1", VECTOR, 5, 0)
    assert pool.timeouts == [1.0, 0.1]


@pytest.mark.parametrize(("wait_s", "statement_timeout_ms"), [(0.0, 1000), (0.3, 700), (0.9995, 1)])
def test_the_query_gets_only_the_budget_left_after_the_wait_for_a_connection(
    wait_s, statement_timeout_ms
):
    clock = FakeClock()
    pool = SlowPool(clock, wait_s)
    IndexStore(pool, clock=clock).dense_search("v1", VECTOR, 5, timeout_ms=1000)
    (connection,) = pool.connections
    assert connection.statements[:2] == [
        ("BEGIN", None),
        (f"SET LOCAL statement_timeout = {statement_timeout_ms}", None),  # at least 1 ms
    ]


@pytest.mark.parametrize("wait_s", [1.0, 2.5])
def test_a_budget_spent_waiting_for_a_connection_fails_without_querying(wait_s):
    clock = FakeClock()
    pool = SlowPool(clock, wait_s)
    store = IndexStore(pool, clock=clock)
    with pytest.raises(QueryCanceled):  # what a dense query past its statement timeout raises
        store.dense_search("v1", VECTOR, 5, timeout_ms=1000)
    (connection,) = pool.connections
    assert connection.statements == []

    embedder = HashingEmbedder()
    _, index = build_sample_index(embedder)
    retriever = HybridRetriever(lambda: index, store, embedder, RetrievalConfig(reranker="none"))
    result = retriever.retrieve("emotion recognition in the workplace")
    assert result.degraded == ["dense_skipped"] and result.candidates  # BM25 still answers


def test_request_log_waits_at_most_two_seconds_for_a_connection():
    pool = RecordingPool()
    log = RequestLog(pool)
    try:
        log.write(RESULT)
        assert log.add_feedback(RESULT.request_id, "up", None)
    finally:
        log.close()
    assert pool.timeouts == [2.0, 2.0]


@pytest.mark.parametrize("operation", ["write", "add_feedback"])
def test_request_log_statements_time_out_like_the_wait_for_their_connection(operation):
    """A database that hands out a connection and then stalls cannot hold a write forever."""
    pool = RecordingPool()
    log = RequestLog(pool)
    try:
        if operation == "write":
            log.write(RESULT)
        else:
            assert log.add_feedback(RESULT.request_id, "up", None)
    finally:
        log.close()
    (connection,) = pool.connections
    sql = [statement for statement, _ in connection.statements]
    assert sql[:2] == ["BEGIN", "SET LOCAL statement_timeout = 2000"]  # 2 s, like the wait
    assert sql[2].startswith("INSERT INTO") and sql[3:] == ["COMMIT"]


def test_a_submit_after_close_is_a_counted_drop(caplog):
    pool = RecordingPool()
    log = RequestLog(pool)
    log.close()
    log.submit(RESULT)  # e.g. from a handler that outlived the server's graceful shutdown
    assert log.dropped == 1 and log.pending == 0
    assert pool.timeouts == []  # nothing reached the executor
    assert any(r.levelno == logging.WARNING and "closed" in r.getMessage() for r in caplog.records)


def test_a_full_request_log_drops_new_writes_and_counts_them(caplog):
    pool = GatedPool()
    log = RequestLog(pool, workers=2, max_pending=2)
    try:
        for _ in range(3):
            log.submit(RESULT)
        assert log.dropped == 1 and log.pending == 2
        assert pool.wait_for_connections(2)  # both running: close() has nothing to cancel
    finally:
        pool.gate.set()
        log.close()
    assert log.pending == 0  # released by the successful write and by the failed one
    assert log.dropped == 1
    assert any(r.levelno == logging.WARNING and "dropped" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("earlier_writes", [0, 1])
def test_close_writes_a_row_submitted_just_before_it(earlier_writes):
    """`ragwatch ask` submits its one row and closes at once: the row must still land.

    With an idle worker (any earlier write), close() used to win the race for the
    queued row and cancel it.
    """
    pool = RecordingPool()
    log = RequestLog(pool, workers=1)
    for _ in range(earlier_writes):
        log.submit(RESULT)
    assert wait_until(lambda: log.pending == 0)
    log.submit(LAST)
    log.close()
    assert log.dropped == 0 and log.pending == 0
    assert pool.inserted[-1][0] == LAST.request_id


def test_close_gives_up_on_an_unreachable_database_at_its_deadline(monkeypatch, caplog):
    monkeypatch.setattr(request_log_module, "_CONNECTION_TIMEOUT_S", 0.3)
    pool = DownPool()
    log = RequestLog(pool, workers=1, max_pending=10)
    for _ in range(5):
        log.submit(RESULT)  # draining them all would take 5 x 0.3 s
    assert pool.wait_for_connections(1)
    started = time.monotonic()
    log.close(timeout_s=0.45)
    elapsed = time.monotonic() - started
    assert elapsed < 0.45 + 0.3 + 0.25  # the deadline plus the one running write
    never_ran = 5 - len(pool.timeouts)
    assert log.pending == 0 and never_ran >= 2
    assert log.dropped == never_ran  # every write that never started was dropped
    closing = [r for r in caplog.records if "queued writes" in r.getMessage()]
    assert len(closing) == 1 and closing[0].levelno == logging.WARNING


def test_close_cancels_the_queue_cleanly_and_lets_the_running_write_finish(caplog):
    pool = GatedPool()
    log = RequestLog(pool, workers=1, max_pending=10)
    for _ in range(3):
        log.submit(RESULT)
    assert pool.wait_for_connections(1)  # one write holds the only worker; two are queued
    closer = threading.Thread(target=log.close, kwargs={"timeout_s": 0.1})
    closer.start()
    try:
        assert wait_until(lambda: log.dropped == 2)  # the deadline passed with two still queued
        log.submit(RESULT)  # a straggler while close() waits for the running write
    finally:
        pool.gate.set()  # only now can the running write finish
    closer.join(5.0)
    assert not closer.is_alive()
    assert log.dropped == 3 and log.pending == 0
    assert pool.timeouts == [2.0]  # the queued writes never asked for a connection
    assert not any(r.levelno >= logging.ERROR for r in caplog.records)
    # The summary counts the cancelled queue, not the straggler.
    assert any("dropped 2 queued writes" in r.getMessage() for r in caplog.records)


def test_drop_warnings_are_logged_at_most_once_per_hundred_drops(caplog):
    log = RequestLog(RecordingPool(), max_pending=0)
    try:
        for _ in range(250):
            log.submit(RESULT)
    finally:
        log.close()
    assert log.dropped == 250
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 3
