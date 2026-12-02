import dataclasses
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psycopg
import pytest
from psycopg.errors import QueryCanceled

import ragwatch.request_log as request_log_module
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.index.embed import HashingEmbedder
from ragwatch.request_log import JudgeSampler, RequestLog
from tests.support.pipeline import make_pipeline
from tests.support.retrieval import FailingEmbedder

pytestmark = pytest.mark.postgres

QUESTION = "Is emotion recognition in the workplace prohibited?"
TRACE_ID = "0af7651916cd43dd8448eb211c80319c"


def stored(pool, request_id):
    with pool.connection() as conn:
        return conn.execute(
            "SELECT trace_id, dense_top_score, synthetic, judge_status, lang, query_embedding"
            " FROM requests WHERE id = %s",
            (request_id,),
        ).fetchone()


def test_a_request_row_holds_what_the_worker_needs(pool):
    """trace_id, the best dense similarity, the synthetic flag, the judge's sample, and the
    query vector the dense search used; lang stays NULL for the drift job."""
    embedder = HashingEmbedder()
    pipeline = make_pipeline(FakeProvider("ollama"), embedder=embedder)
    real = dataclasses.replace(
        pipeline.ask(QUESTION, request_id="req-m5-row-01"), trace_id=TRACE_ID
    )
    probe = pipeline.ask(QUESTION, request_id="smoke-0123456789abcdef")
    skipped = make_pipeline(FakeProvider("ollama"), embedder=FailingEmbedder()).ask(
        QUESTION, request_id="req-m5-row-02"
    )
    log = RequestLog(pool, judge_sampler=JudgeSampler(1.0))  # every eligible answer sampled
    try:
        for result in (real, probe, skipped):
            log.write(result)
    finally:
        log.close()

    trace_id, dense_top_score, synthetic, judge_status, lang, vector = stored(pool, real.request_id)
    assert (trace_id, synthetic, judge_status, lang) == (TRACE_ID, False, "pending", None)
    assert dense_top_score == pytest.approx(real.top_scores["dense"], rel=1e-6)  # REAL
    assert np.allclose(vector.to_numpy(), embedder.embed_query(QUESTION), atol=1e-6)
    # A smoke probe is synthetic, so never sampled; an untraced request has no trace id.
    assert stored(pool, probe.request_id)[:4] == (None, pytest.approx(dense_top_score), True, None)
    # Dense search skipped: no query vector and no dense score.
    assert "dense_skipped" in skipped.degraded
    _, dense_top_score, _, _, _, vector = stored(pool, skipped.request_id)
    assert (dense_top_score, vector) == (None, None)


def test_requests_and_feedback_round_trip(pool):
    pipeline = make_pipeline(FakeProvider("ollama"))
    result = pipeline.ask(
        "Is emotion recognition in the workplace prohibited?", request_id="req-roundtrip-1"
    )
    log = RequestLog(pool)
    try:
        log.write(result)
        # The rated request's variant, for the feedback metric; None for an unknown request.
        assert log.add_feedback("req-roundtrip-1", "up", "clear answer") == "stable"
        assert log.add_feedback("req-unknown-00", "down", None) is None
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT provider, generated, citations, degraded, query_embedding IS NOT NULL,"
                " prompt_version FROM requests WHERE id = %s",
                ("req-roundtrip-1",),
            ).fetchone()
    finally:
        log.close()
    assert row[0] == "ollama" and row[1] is True
    assert row[2][0]["ref"] == "AI Act Art. 5(1)" and row[3] == [] and row[4] is True
    assert row[5] == "answer/test@00000000"


def test_a_stalled_insert_fails_at_the_statement_timeout(pool, pg_url, monkeypatch):
    """A database that hands out a connection and then stalls (here: a table lock held by
    another session) cannot hold a write, and with it RequestLog.close(), indefinitely."""
    monkeypatch.setattr(request_log_module, "_STATEMENT_TIMEOUT_MS", 100)
    result = make_pipeline(FakeProvider("ollama")).ask(
        "Is emotion recognition in the workplace prohibited?", request_id="req-stalled-01"
    )
    log = RequestLog(pool)
    writer = ThreadPoolExecutor(max_workers=1)
    try:
        with psycopg.connect(pg_url) as blocker:
            blocker.execute("LOCK TABLE requests IN ACCESS EXCLUSIVE MODE")
            future = writer.submit(log.write, result)
            try:
                error = future.exception(timeout=2.0)  # TimeoutError: the INSERT still waits
            finally:
                blocker.rollback()  # releases the lock, so a waiting INSERT can finish
    finally:
        writer.shutdown(wait=True)
        log.close()
    assert isinstance(error, QueryCanceled)
