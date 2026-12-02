"""Schema management and a connection pool with pgvector adapters."""

from __future__ import annotations

import logging
from importlib import resources

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from ragwatch.synthetic import REQUEST_ID_PREFIX

log = logging.getLogger(__name__)

# The advisory lock that ensure_schema runs under, the same key in every process.
SCHEMA_LOCK_KEY = int.from_bytes(b"ragwatch", "big")
# The longest ensure_schema waits for any one lock: the advisory lock, then each table's.
SCHEMA_LOCK_TIMEOUT_S = 5.0


def schema_sql() -> str:
    return resources.files("ragwatch").joinpath("schema.sql").read_text(encoding="utf-8")


def ensure_schema(conninfo: str, *, lock_timeout_s: float = SCHEMA_LOCK_TIMEOUT_S) -> None:
    """Create the extension, tables and indexes if they do not exist, and upgrade a database
    created by an earlier schema in place.

    It runs in one transaction under an advisory lock. The api and the worker start together
    and both call it; without the lock, two concurrent CREATE ... IF NOT EXISTS (or ADD
    CONSTRAINT) of the same object can both pass the check and one of them fails.

    No wait for a lock lasts more than `lock_timeout_s`, the one for the advisory lock included:
    a start that cannot get a lock raises psycopg.errors.LockNotAvailable (an OperationalError)
    and the transaction rolls back, leaving the database as it was. The timeout applies to every
    statement of the transaction.

    Once the schema is complete, a start takes no lock that would hold up a reader or a writer
    of the tables: the statements of schema.sql that lock a table even when they change nothing
    (ADD COLUMN IF NOT EXISTS, ALTER COLUMN ... DROP NOT NULL, CREATE INDEX IF NOT EXISTS) run
    only when the catalogue shows that something is missing. The last statement sets the
    synthetic flag of the rows whose id has the probes' prefix; it takes a lock that blocks
    neither reads nor writes.
    """
    if not lock_timeout_s > 0:  # 0 would switch the timeout off in PostgreSQL
        raise ValueError(f"lock_timeout_s must be positive, not {lock_timeout_s}")
    with psycopg.connect(conninfo) as conn:  # committed on leaving the block
        # set_config, not SET LOCAL: it takes the value as a parameter. Milliseconds, as text.
        conn.execute(
            "SELECT set_config('lock_timeout', %s, true)",
            (f"{max(1, round(lock_timeout_s * 1000))}ms",),
        )
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (SCHEMA_LOCK_KEY,))
        conn.execute(schema_sql())
        # A request written before the synthetic column existed has the flag off, though its
        # id is a probe's. The prefix is the rule, so the next start sets the flag.
        conn.execute(
            "UPDATE requests SET synthetic = true WHERE NOT synthetic AND starts_with(id, %s)",
            (REQUEST_ID_PREFIX,),
        )


def ping(pool: ConnectionPool, timeout: float) -> bool:
    """Whether the database answers a query within `timeout` seconds of waiting for a
    connection. It never raises: a failure is False and one WARNING that names the error's type
    and nothing else, since the message of a connection error carries the host and the user."""
    try:
        with pool.connection(timeout=timeout) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception as exc:
        log.warning("the database check failed: %s", type(exc).__name__)
        return False


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)
    conn.commit()  # register_vector runs a lookup query; the pool needs an idle connection


def open_pool(
    conninfo: str, *, min_size: int = 1, max_size: int = 10, timeout: float = 5.0
) -> ConnectionPool:
    """`timeout` bounds every wait for a connection that does not pass its own.

    A pool that does not come up in 10 s raises psycopg_pool.PoolTimeout (an OperationalError)
    and is closed first: it would otherwise keep its background threads, retrying to connect.
    """
    pool = ConnectionPool(
        conninfo,
        min_size=min_size,
        max_size=max_size,
        configure=_configure,
        open=True,
        timeout=timeout,
    )
    try:
        pool.wait(timeout=10.0)
    except BaseException:
        pool.close()
        raise
    return pool
