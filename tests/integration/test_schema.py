"""The M5 schema: on a new database, and on one created before M5, upgraded in place."""

import threading
import time

import psycopg
import pytest
from psycopg.errors import CheckViolation

from ragwatch.db import SCHEMA_LOCK_KEY, ensure_schema
from tests.support.postgres import Attempt, blocked_by, wait_for
from tests.support.requests import insert_request
from tests.support.schema import M4_SCHEMA

pytestmark = pytest.mark.postgres

JUDGE_STATUSES = ("pending", "claimed", "done", "failed", "dropped")

# The requests columns of M5, as information_schema describes them: type, nullable, default.
M5_REQUEST_COLUMNS = {
    "trace_id": ("text", True, None),
    "judge_status": ("text", True, None),
    "judge_claimed_at": ("timestamp with time zone", True, None),
    "judge_attempts": ("integer", True, "0"),
    "synthetic": ("boolean", False, "false"),
    "dense_top_score": ("real", True, None),
}
JUDGE_RESULT_COLUMNS = {
    "request_id": "text",
    "ts": "timestamp with time zone",
    "judge_provider": "text",
    "judge_model": "text",
    "prompt_version": "text",
    "faithfulness": "real",
    "relevance": "real",
    "n_claims": "integer",
    "n_supported": "integer",
    "unsupported_claims": "jsonb",
    "raw": "jsonb",
    "duration_ms": "real",
}
DRIFT_REPORT_COLUMNS = {
    "id": "bigint",
    "ts": "timestamp with time zone",
    "window_n": "integer",
    "js_topic": "double precision",
    "ood_rate": "double precision",
    "lang_es_share": "double precision",
    "thresholds": "jsonb",
    "alerting": "jsonb",
    "reference_version": "text",
}


def columns(conn, table):
    rows = conn.execute(
        "SELECT column_name, data_type, is_nullable, column_default"
        " FROM information_schema.columns"
        " WHERE table_schema = current_schema() AND table_name = %s",
        (table,),
    ).fetchall()
    return {name: (kind, nullable == "YES", default) for name, kind, nullable, default in rows}


def indexes(conn, table):
    rows = conn.execute(
        "SELECT indexname, indexdef FROM pg_indexes"
        " WHERE schemaname = current_schema() AND tablename = %s",
        (table,),
    ).fetchall()
    return dict(rows)


def on_delete(conn, table):
    """The ON DELETE action of each foreign key from `table` to requests ('c' is CASCADE)."""
    rows = conn.execute(
        "SELECT confdeltype FROM pg_constraint"
        " WHERE contype = 'f' AND conrelid = %s::regclass AND confrelid = 'requests'::regclass",
        (table,),
    ).fetchall()
    return [row[0] for row in rows]


def insert_m4_request(conn, request_id):
    """A request row as M4 wrote it: no M5 column, judge_status left to its default."""
    conn.execute(
        "INSERT INTO requests (id, question, retrieved, answer, citations, checks, generated,"
        " latency_ms, variant, release, prompt_version, index_version)"
        " VALUES (%s, 'q', '[]', 'a', '[]', '{}', true, 1.0, 'stable', 'dev', 'answer/v1', 'v1')",
        (request_id,),
    )


def assert_m5_schema(conn):
    requests = columns(conn, "requests")
    assert {name: requests.get(name) for name in M5_REQUEST_COLUMNS} == M5_REQUEST_COLUMNS
    judge_results = {name: kind for name, (kind, _, _) in columns(conn, "judge_results").items()}
    drift_reports = {name: kind for name, (kind, _, _) in columns(conn, "drift_reports").items()}
    assert judge_results == JUDGE_RESULT_COLUMNS and drift_reports == DRIFT_REPORT_COLUMNS
    request_indexes = indexes(conn, "requests")
    assert "requests_ts" in request_indexes
    pending = request_indexes["requests_judge_pending"]
    assert "(ts)" in pending and "WHERE (judge_status = 'pending'::text)" in pending
    # A purged request takes its feedback and its judge result with it.
    assert on_delete(conn, "feedback") == ["c"] and on_delete(conn, "judge_results") == ["c"]


def test_a_new_database_gets_the_m5_schema(pg_url):
    ensure_schema(pg_url)
    with psycopg.connect(pg_url) as conn:
        assert_m5_schema(conn)


def test_a_database_created_before_m5_is_upgraded_in_place(pg_url):
    with psycopg.connect(pg_url, autocommit=True) as conn:
        conn.execute(M4_SCHEMA)
        insert_m4_request(conn, "req-m4-00001")
        conn.execute("INSERT INTO feedback (request_id, rating) VALUES ('req-m4-00001', 'up')")
        assert columns(conn, "requests")["judge_status"] == ("text", False, "'none'::text")
    ensure_schema(pg_url)
    ensure_schema(pg_url)  # and again: an upgraded database is left as it is
    with psycopg.connect(pg_url) as conn:
        assert_m5_schema(conn)
        row = conn.execute(
            "SELECT trace_id, judge_status, judge_claimed_at, judge_attempts, synthetic,"
            " dense_top_score FROM requests WHERE id = 'req-m4-00001'"
        ).fetchone()
        feedback = conn.execute("SELECT count(*) FROM feedback").fetchone()[0]
    # The old 'none' is now NULL: a request the judge never sees.
    assert row == (None, None, None, 0, False, None)
    assert feedback == 1


def synthetic_ids(conn):
    rows = conn.execute("SELECT id FROM requests WHERE synthetic ORDER BY id").fetchall()
    return [row[0] for row in rows]


def row_versions(conn):
    """Each request id with the transaction that last wrote it: a rewritten row changes it."""
    return conn.execute("SELECT id, xmin::text FROM requests ORDER BY id").fetchall()


def test_a_legacy_smoke_row_becomes_synthetic_when_the_database_is_upgraded(pg_url):
    ids = ("smoke-0001", "req-0001", "xsmoke-0001", "req-smoke-0001")
    with psycopg.connect(pg_url, autocommit=True) as conn:
        conn.execute(M4_SCHEMA)
        for request_id in ids:
            insert_m4_request(conn, request_id)
    ensure_schema(pg_url)
    with psycopg.connect(pg_url) as conn:
        assert synthetic_ids(conn) == ["smoke-0001"]  # the prefix, at the start of the id only
        written = row_versions(conn)
    ensure_schema(pg_url)
    with psycopg.connect(pg_url) as conn:
        assert synthetic_ids(conn) == ["smoke-0001"]
        assert row_versions(conn) == written  # a second start rewrites no row
        assert conn.execute("SELECT count(*) FROM requests").fetchone()[0] == len(ids)


def test_a_smoke_row_written_with_the_flag_off_is_corrected_by_the_next_start(pg_url):
    ensure_schema(pg_url)
    with psycopg.connect(pg_url, autocommit=True) as conn:
        insert_request(conn, "smoke-late-0001")  # from an api that does not set the flag yet
        insert_request(conn, "req-late-0001")
        assert synthetic_ids(conn) == []
    ensure_schema(pg_url)
    with psycopg.connect(pg_url) as conn:
        assert synthetic_ids(conn) == ["smoke-late-0001"]


def test_judge_status_is_null_or_a_judge_queue_state(pg_url):
    ensure_schema(pg_url)
    with psycopg.connect(pg_url, autocommit=True) as conn:
        insert_request(conn, "req-status-null", judge_status=None)
        for status in JUDGE_STATUSES:
            insert_request(conn, f"req-status-{status}", judge_status=status)
        for status in ("none", "Pending", "judged"):
            with pytest.raises(CheckViolation):
                insert_request(conn, f"req-status-{status}x", judge_status=status)
        stored = conn.execute("SELECT count(*) FROM requests").fetchone()[0]
    assert stored == 1 + len(JUDGE_STATUSES)


def test_the_check_holds_on_an_upgraded_database_too(pg_url):
    with psycopg.connect(pg_url, autocommit=True) as conn:
        conn.execute(M4_SCHEMA)
    ensure_schema(pg_url)
    with psycopg.connect(pg_url, autocommit=True) as conn:
        insert_m4_request(conn, "req-upgraded-01")  # an M4 api still running: no default now
        insert_request(conn, "req-upgraded-02", judge_status="pending")
        with pytest.raises(CheckViolation):
            insert_request(conn, "req-upgraded-03", judge_status="none")
        rows = conn.execute("SELECT id, judge_status FROM requests ORDER BY id").fetchall()
    assert rows == [("req-upgraded-01", None), ("req-upgraded-02", "pending")]


def advisory_waiters(conn, key=SCHEMA_LOCK_KEY):
    """Backends waiting for the advisory lock `key`, as pg_locks shows a bigint key: its high 32
    bits in classid, its low 32 bits in objid, and objsubid 1."""
    return conn.execute(
        "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted"
        " AND classid = %s AND objid = %s AND objsubid = 1",
        (key >> 32, key & 0xFFFFFFFF),
    ).fetchone()[0]


def test_only_the_waiters_for_the_schema_lock_are_counted(pg_url):
    other = SCHEMA_LOCK_KEY + 1

    def wait_for_other():
        with psycopg.connect(pg_url) as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (other,))

    with (
        psycopg.connect(pg_url, autocommit=True) as holder,
        psycopg.connect(pg_url, autocommit=True) as monitor,
    ):
        holder.execute("SELECT pg_advisory_lock(%s)", (other,))
        try:
            waiter = Attempt(wait_for_other)
            wait_for(lambda: blocked_by(monitor, holder.info.backend_pid))
            counted = (advisory_waiters(monitor), advisory_waiters(monitor, other))
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", (other,))
        waiter.finish()
    assert waiter.error is None
    assert counted == (0, 1)  # one backend waits, for a lock that is not the schema's


def test_concurrent_schema_runs_take_turns(pg_url):
    """The api and the worker start together and both run ensure_schema: they take turns under
    one advisory lock, so that neither races the other's CREATE ... IF NOT EXISTS."""
    errors = []

    def run():
        try:
            ensure_schema(pg_url, lock_timeout_s=30)  # it waits for the lock as long as it takes
        except Exception as exc:  # reported below, not lost in the thread
            errors.append(exc)

    runner = threading.Thread(target=run)
    with psycopg.connect(pg_url, autocommit=True) as holder:
        holder.execute("SELECT pg_advisory_lock(%s)", (SCHEMA_LOCK_KEY,))
        try:
            runner.start()
            deadline = time.monotonic() + 5.0
            while (
                advisory_waiters(holder) == 0 and runner.is_alive() and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            waited = advisory_waiters(holder) == 1
            created = holder.execute(
                "SELECT to_regclass(current_schema() || '.requests')"
            ).fetchone()[0]
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", (SCHEMA_LOCK_KEY,))
    runner.join(10.0)
    assert waited and created is None  # it waited for the lock before touching anything
    assert not runner.is_alive() and errors == []
    with psycopg.connect(pg_url) as conn:
        assert_m5_schema(conn)
