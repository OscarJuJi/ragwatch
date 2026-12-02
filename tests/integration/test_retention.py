"""Retention and the judge backlog against Postgres (design §6, data minimisation; §9)."""

from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg.errors import ForeignKeyViolation
from psycopg.types.json import Jsonb

from ragwatch.worker.judge_queue import JudgeQueue
from ragwatch.worker.retention import RetentionPolicy, purge
from tests.support.postgres import Attempt, blocked_by, wait_for
from tests.support.requests import insert_request

pytestmark = pytest.mark.postgres

NOW = datetime(2026, 10, 12, 12, 0, tzinfo=UTC)
POLICY = RetentionPolicy(request_days=30, drift_report_days=90)


def insert_feedback(conn, request_id):
    conn.execute("INSERT INTO feedback (request_id, rating) VALUES (%s, 'up')", (request_id,))


def insert_judge_result(conn, request_id):
    conn.execute(
        "INSERT INTO judge_results (request_id, judge_provider, judge_model, prompt_version,"
        " faithfulness, relevance, n_claims, n_supported, unsupported_claims, raw, duration_ms)"
        " VALUES (%s, 'ollama', 'qwen3:8b', 'judge/v1', 1.0, 1.0, 2, 2, %s, %s, 900.0)",
        (request_id, Jsonb([]), Jsonb({})),
    )


def insert_drift_report(conn, ts):
    conn.execute(
        "INSERT INTO drift_reports (ts, window_n, js_topic, ood_rate, lang_es_share)"
        " VALUES (%s, 100, 0.05, 0.02, 0.0)",
        (ts,),
    )


def ids(conn, query):
    return sorted(row[0] for row in conn.execute(query).fetchall())


def test_old_requests_go_with_their_feedback_and_judge_results_and_recent_ones_stay(pool):
    cutoff = NOW - timedelta(days=30)
    with pool.connection() as conn:
        insert_request(conn, "req-old-00001", NOW - timedelta(days=31))
        insert_request(conn, "req-old-00002", NOW - timedelta(days=200))
        insert_request(conn, "req-cutoff-01", cutoff)  # exactly 30 days old: not older
        insert_request(conn, "req-recent-01", NOW - timedelta(days=1))
        for request_id in ("req-old-00001", "req-old-00001", "req-recent-01"):
            insert_feedback(conn, request_id)
        for request_id in ("req-old-00002", "req-recent-01"):
            insert_judge_result(conn, request_id)
        insert_drift_report(conn, NOW - timedelta(days=91))
        insert_drift_report(conn, NOW - timedelta(days=89))

    purged = purge(pool, NOW, POLICY)

    assert purged == {"requests": 2, "feedback": 2, "judge_results": 1, "drift_reports": 1}
    with pool.connection() as conn:
        assert ids(conn, "SELECT id FROM requests") == ["req-cutoff-01", "req-recent-01"]
        # The purge deleted requests only; the foreign keys cascaded to their dependent rows.
        assert ids(conn, "SELECT request_id FROM feedback") == ["req-recent-01"]
        assert ids(conn, "SELECT request_id FROM judge_results") == ["req-recent-01"]
        kept = conn.execute("SELECT ts FROM drift_reports").fetchall()
    assert kept == [(NOW - timedelta(days=89),)]
    nothing = {"requests": 0, "feedback": 0, "judge_results": 0, "drift_reports": 0}
    assert purge(pool, NOW, POLICY) == nothing  # a second run finds nothing more


def test_the_retention_periods_are_the_policy_s(pool):
    with pool.connection() as conn:
        insert_request(conn, "req-week-0001", NOW - timedelta(days=8))
        insert_request(conn, "req-week-0002", NOW - timedelta(days=6))
        insert_drift_report(conn, NOW - timedelta(days=15))
    purged = purge(pool, NOW, RetentionPolicy(request_days=7, drift_report_days=14))
    assert purged["requests"] == 1 and purged["drift_reports"] == 1
    with pool.connection() as conn:
        assert ids(conn, "SELECT id FROM requests") == ["req-week-0002"]


def test_the_judge_backlog_is_the_number_of_pending_requests(pool):
    statuses = [None, "pending", "pending", "claimed", "done", "failed", "dropped"]
    with pool.connection() as conn:
        for number, status in enumerate(statuses):
            insert_request(conn, f"req-backlog-{number:02d}", NOW, judge_status=status)
    assert JudgeQueue(pool).pending_count() == 2


def insert_feedback_and_commit(url, request_id):
    """A client's feedback for a request: its own connection, committed when the insert returns."""
    with psycopg.connect(url) as conn:
        insert_feedback(conn, request_id)


def test_feedback_committed_while_the_purge_waits_is_counted_and_removed(pool, pg_url):
    with pool.connection() as conn:
        insert_request(conn, "req-race-0001", NOW - timedelta(days=31))
    with (
        psycopg.connect(pg_url) as client,
        psycopg.connect(pg_url, autocommit=True) as monitor,
    ):
        insert_feedback(client, "req-race-0001")  # uncommitted: the client's transaction is open
        purge_call = Attempt(purge, pool, NOW, POLICY)
        wait_for(lambda: blocked_by(monitor, client.info.backend_pid))  # the purge waits for it
        assert purge_call.elapsed is None  # and it has not returned yet
        client.commit()
    purge_call.finish()
    assert purge_call.error is None
    # The feedback that committed during the purge is counted, and it goes with its request.
    assert purge_call.result == {
        "requests": 1,
        "feedback": 1,
        "judge_results": 0,
        "drift_reports": 0,
    }
    with pool.connection() as conn:
        assert ids(conn, "SELECT id FROM requests") == []
        assert ids(conn, "SELECT request_id FROM feedback") == []


def test_a_feedback_insert_for_a_request_being_purged_is_refused(pool, pg_url):
    with pool.connection() as conn:
        insert_request(conn, "req-gone-0001", NOW - timedelta(days=31))
    with (
        psycopg.connect(pg_url) as purger,
        psycopg.connect(pg_url, autocommit=True) as monitor,
    ):
        # The purge's delete, by hand and uncommitted: the request is locked until the commit.
        purger.execute("DELETE FROM requests WHERE id = 'req-gone-0001'")
        late = Attempt(insert_feedback_and_commit, pg_url, "req-gone-0001")
        wait_for(lambda: blocked_by(monitor, purger.info.backend_pid))  # the insert waits for it
        assert late.elapsed is None
        purger.commit()
    late.finish()
    assert isinstance(late.error, ForeignKeyViolation)  # the request is gone when the insert runs
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM feedback").fetchone()[0] == 0
