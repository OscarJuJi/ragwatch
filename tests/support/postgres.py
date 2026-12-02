"""Helpers for the Postgres tests in which one connection has to wait for another."""

import threading
import time
from contextlib import contextmanager

import psycopg


class Attempt:
    """A call made on a thread of its own, so that one that waits for a lock for ever fails the
    test at its deadline (`finish`) instead of hanging it. Afterwards `result` is what it
    returned, `error` what it raised and `elapsed` how long it took, in seconds."""

    def __init__(self, call, *args, **kwargs):
        self.result = None
        self.error = None
        self.elapsed = None
        self._thread = threading.Thread(
            target=self._run, args=(call, args, kwargs), name="attempt", daemon=True
        )
        self._thread.start()

    def _run(self, call, args, kwargs):
        started = time.monotonic()
        try:
            self.result = call(*args, **kwargs)
        except BaseException as exc:  # for the test to look at, not lost with the thread
            self.error = exc
        finally:
            self.elapsed = time.monotonic() - started

    def finish(self, timeout_s=10.0):
        """Wait for the call to end, whichever way, and return self."""
        self._thread.join(timeout_s)
        assert not self._thread.is_alive(), f"the call did not return within {timeout_s} s"
        return self


def blocked_by(monitor, pid):
    """Backends waiting for a lock that backend `pid` holds."""
    query = "SELECT pid FROM pg_stat_activity WHERE %s = ANY(pg_blocking_pids(pid))"
    return [row[0] for row in monitor.execute(query, (pid,)).fetchall()]


def wait_for(condition, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while not (result := condition()):
        assert time.monotonic() < deadline, "timed out waiting for the other transaction"
        time.sleep(0.01)
    return result


@contextmanager
def holding(url, table, mode):
    """Another connection, in an open transaction, that holds a `mode` lock on `table` (of the
    schema first on the search path of `url`) until the block ends, however it ends."""
    with psycopg.connect(url) as conn:  # leaving the block rolls back or commits: the lock goes
        schema = conn.execute("SELECT current_schema()").fetchone()[0]
        conn.execute(f'LOCK TABLE "{schema}"."{table}" IN {mode} MODE')
        yield conn
