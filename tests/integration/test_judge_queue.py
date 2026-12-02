from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg.errors import QueryCanceled

from ragwatch.worker.judge_queue import JudgeQueue
from ragwatch.worker.retention import RetentionPolicy, purge
from tests.support.postgres import Attempt, blocked_by, holding, wait_for
from tests.support.requests import insert_request

pytestmark = pytest.mark.postgres


def _status(pool, request_id):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT judge_status, judge_attempts FROM requests WHERE id = %s", (request_id,)
        ).fetchone()


def _complete(queue, claim):
    return queue.complete(
        claim,
        judge_model="test-model",
        judge_prompt_version="judge/v1@sample",
        faithfulness=None,
        relevance=1.0,
        n_claims=0,
        n_supported=0,
        unsupported_claims=[],
        raw={"evidence": "all_kept"},
        duration_ms=42.0,
    )


def test_claim_skips_a_locked_request_and_excludes_rows_handled_this_pass(pool, pg_url):
    now = datetime.now(UTC)
    with pool.connection() as conn:
        insert_request(conn, "older", now - timedelta(seconds=3), judge_status="pending")
        insert_request(conn, "newer", now, judge_status="pending")

    first_worker = JudgeQueue(pool)
    second_worker = JudgeQueue(pool)
    with psycopg.connect(pg_url) as first_transaction:
        first_transaction.execute("SELECT id FROM requests WHERE id = 'older' FOR NO KEY UPDATE")
        newer = second_worker.claim([])
        assert newer is not None and newer.id == "newer"
        assert first_worker.claim([]) is None  # older is locked, newer has a committed claim

    assert second_worker.fail(newer, max_attempts=3) == "retry"
    older = first_worker.claim({newer.id})
    assert older is not None and older.id == "older"
    assert first_worker.claim({newer.id}) is None


def test_cap_drops_only_oldest_eligible_requests_without_filling_past_locked_rows(pool, pg_url):
    with pool.connection() as conn:
        for request_id in ("a", "b", "c", "d", "probe"):
            insert_request(conn, request_id, judge_status="pending")
        conn.execute("UPDATE requests SET synthetic = true WHERE id = 'probe'")

    queue = JudgeQueue(pool)
    assert queue.pending_count() == 4
    with psycopg.connect(pg_url) as other:
        other.execute("SELECT id FROM requests WHERE id = 'a' FOR NO KEY UPDATE")
        assert queue.drop_surplus(2) == 1
        assert _status(pool, "b") == ("dropped", 0)
        assert _status(pool, "c") == ("pending", 0)
    assert queue.drop_surplus(2) == 1
    assert _status(pool, "a") == ("dropped", 0)
    assert _status(pool, "probe") == ("pending", 0)
    assert queue.pending_count() == 2


def test_reclaim_counts_legacy_timestamps_and_fences_out_the_previous_claim(pool):
    with pool.connection() as conn:
        insert_request(conn, "recover", judge_status="pending")
        insert_request(conn, "exhausted", judge_status="claimed")
        conn.execute("UPDATE requests SET judge_attempts = NULL WHERE id = 'recover'")
        conn.execute("UPDATE requests SET judge_attempts = 2 WHERE id = 'exhausted'")

    queue = JudgeQueue(pool)
    expired = queue.claim([])
    assert expired is not None and expired.judge_attempts == 1
    with pool.connection() as conn:
        conn.execute("UPDATE requests SET judge_claimed_at = now() - interval '6 minutes'")
        conn.execute("UPDATE requests SET judge_claimed_at = NULL WHERE id = 'exhausted'")

    assert queue.reclaim_stale(stale_claim_s=300, max_attempts=2) == 2
    assert _status(pool, "exhausted") == ("failed", 2)
    current = queue.claim([])
    assert current is not None and current.judge_attempts == 2
    assert _complete(queue, expired) == "superseded"
    assert queue.fail(expired, max_attempts=2) == "superseded"
    assert queue.release(expired) == "superseded"
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM judge_results").fetchone() == (0,)
    assert queue.fail(current, max_attempts=2) == "failed"


def test_release_refunds_attempt_but_the_next_claim_has_a_distinct_identity(pool):
    with pool.connection() as conn:
        insert_request(conn, "sample", judge_status="pending")

    queue = JudgeQueue(pool)
    first = queue.claim([])
    assert first is not None
    assert queue.release(first) == "released"
    assert _status(pool, "sample") == ("pending", 0)
    current = queue.claim([])
    assert current is not None and current.judge_attempts == first.judge_attempts
    assert current.judge_claimed_at > first.judge_claimed_at
    assert _complete(queue, first) == "superseded"
    assert queue.fail(current, max_attempts=3, permanent=True) == "failed"
    assert _status(pool, "sample") == ("failed", 1)


def test_complete_writes_a_single_result_and_retention_cascades(pool):
    now = datetime.now(UTC)
    with pool.connection() as conn:
        insert_request(conn, "old", now - timedelta(days=31), judge_status="pending")

    queue = JudgeQueue(pool)
    claim = queue.claim([])
    assert claim is not None
    assert _complete(queue, claim) == "scored"
    assert _complete(queue, claim) == "superseded"
    assert _status(pool, "old") == ("done", 1)
    with pool.connection() as conn:
        assert conn.execute(
            "SELECT judge_provider, judge_model, prompt_version, faithfulness, relevance,"
            " n_claims, n_supported, unsupported_claims, raw, duration_ms FROM judge_results"
        ).fetchall() == [
            (
                "ollama",
                "test-model",
                "judge/v1@sample",
                None,
                1.0,
                0,
                0,
                [],
                {"evidence": "all_kept"},
                42.0,
            )
        ]

    assert (
        purge(pool, now, RetentionPolicy(request_days=30, drift_report_days=90))["judge_results"]
        == 1
    )
    assert _complete(queue, claim) == "gone"


def test_complete_finds_a_request_gone_when_a_concurrent_delete_commits(pool, pg_url):
    with pool.connection() as conn:
        insert_request(conn, "old", judge_status="pending")
    queue = JudgeQueue(pool)
    claim = queue.claim([])
    assert claim is not None

    with (
        psycopg.connect(pg_url) as deleting,
        psycopg.connect(pg_url, autocommit=True) as monitor,
    ):
        deleting.execute("DELETE FROM requests WHERE id = 'old'")
        completion = Attempt(_complete, queue, claim)
        wait_for(lambda: blocked_by(monitor, deleting.info.backend_pid))
        deleting.commit()

    completion.finish()
    assert completion.error is None
    assert completion.result == "gone"


def test_queue_queries_enforce_the_statement_timeout(pool, pg_url):
    queue = JudgeQueue(pool, timeout_ms=100)
    with holding(pg_url, "requests", "ACCESS EXCLUSIVE"), pytest.raises(QueryCanceled):
        queue.pending_count()
    assert queue.pending_count() == 0
