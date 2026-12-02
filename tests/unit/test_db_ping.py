"""db.ping: the one bounded database check behind the worker's /readyz and the api's probe."""

import logging
from contextlib import contextmanager

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from ragwatch import db
from ragwatch.index.store import IndexStore
from ragwatch.worker import service

# A connection error names the host and the user; none of it may reach a log line.
SENTINEL = "sentinel-5c1d7e"
MESSAGE = f"connection to server at db.internal, user {SENTINEL}: refused"


class StubConnection:
    def __init__(self, error):
        self.statements = []
        self._error = error

    def execute(self, query):
        self.statements.append(query)
        if self._error is not None:
            raise self._error


class StubPool:
    """Stands in for psycopg_pool.ConnectionPool. It records the timeout of every connection
    asked for. `connect_error` is raised on entering the connection, as the pool raises
    PoolTimeout; `query_error` is raised by the connection's first statement."""

    def __init__(self, *, connect_error=None, query_error=None):
        self.timeouts = []
        self.connections = []
        self._connect_error = connect_error
        self._query_error = query_error

    @contextmanager
    def connection(self, timeout=None):
        self.timeouts.append(timeout)
        if self._connect_error is not None:
            raise self._connect_error
        connection = StubConnection(self._query_error)
        self.connections.append(connection)
        yield connection


# The three ways to ask, each with the timeout it has to pass on.
CALLERS = {
    "db.ping": (lambda pool: db.ping(pool, 0.25), 0.25),
    "database_ready": (service.database_ready, service.READY_TIMEOUT_S),
    "IndexStore.ping": (lambda pool: IndexStore(pool).ping(), 2.0),
}
FAILURES = [
    pytest.param({"connect_error": PoolTimeout(MESSAGE)}, id="no connection in time"),
    pytest.param({"connect_error": psycopg.OperationalError(MESSAGE)}, id="connection refused"),
    pytest.param({"query_error": psycopg.errors.QueryCanceled(MESSAGE)}, id="query cancelled"),
    pytest.param({"connect_error": RuntimeError(MESSAGE)}, id="unexpected error"),
]


@pytest.mark.parametrize("caller", CALLERS)
def test_a_database_that_answers_is_ready_and_nothing_is_logged(caller, caplog):
    ask, timeout = CALLERS[caller]
    pool = StubPool()
    with caplog.at_level(logging.WARNING):
        assert ask(pool) is True
    assert pool.timeouts == [timeout]  # the wait for the connection is the one the caller set
    (connection,) = pool.connections
    assert connection.statements == ["SELECT 1"]
    assert caplog.records == []


@pytest.mark.parametrize("caller", CALLERS)
@pytest.mark.parametrize("failure", FAILURES)
def test_a_database_that_fails_is_not_ready_and_the_log_names_only_the_error_type(
    caller, failure, caplog
):
    ask, timeout = CALLERS[caller]
    pool = StubPool(**failure)
    (error,) = failure.values()
    with caplog.at_level(logging.WARNING):
        assert ask(pool) is False  # False whatever went wrong; it never raises
    assert pool.timeouts == [timeout]
    (record,) = caplog.records  # one line for one failed check
    assert record.name == "ragwatch.db" and record.levelno == logging.WARNING
    assert type(error).__name__ in record.getMessage()
    assert record.exc_info is None  # a traceback would print the message
    assert SENTINEL not in caplog.text and "db.internal" not in caplog.text
