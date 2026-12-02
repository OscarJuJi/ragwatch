"""The drift job's window query, statement deadline and stored report on Postgres."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from psycopg.errors import QueryCanceled

from ragwatch.drift.reference import DriftReference
from ragwatch.index.embed import EMBEDDING_DIM
from ragwatch.index.store import IndexStore
from ragwatch.worker import drift_job
from tests.support.postgres import Attempt, holding
from tests.support.requests import insert_request

pytestmark = pytest.mark.postgres

EARLIEST = datetime(2026, 10, 12, tzinfo=UTC)
EMBED_MODEL = "test-embedding"
CENTROIDS = np.eye(2, EMBEDDING_DIM, dtype=np.float32)


def create_index(store, version):
    store.create_version(
        version,
        manifest_sha="manifest",
        chunker_config={},
        embed_model=EMBED_MODEL,
        chunks=[],
        embeddings=np.empty((0, EMBEDDING_DIM)),
    )


def insert_window_request(
    conn, number, *, version="v1", synthetic=False, embedding=CENTROIDS[0], score=0.7
):
    request_id = f"req-{number:03d}"
    insert_request(conn, request_id, ts=EARLIEST + timedelta(seconds=number))
    conn.execute(
        "UPDATE requests SET index_version=%s, question=%s, query_embedding=%s,"
        " dense_top_score=%s, synthetic=%s WHERE id=%s",
        (version, f"What is rule {number}?", embedding, score, synthetic, request_id),
    )


def build_job(pool, store, *, loader=None):
    reference = DriftReference(
        centroids=CENTROIDS,
        histogram=np.array([50.0, 50.0]),
        p5=0.5,
        smoothing=0.5,
        thresholds={
            100: {
                "js_topic": {"value": 0.0},
                "ood_rate": {"value": 0.5},
                "lang_es_share": {"value": 0.01},
            }
        },
    )
    outcomes = []
    reports = []
    metrics = SimpleNamespace(
        record_drift_pass=outcomes.append, set_drift_report=lambda *args: reports.append(args)
    )
    job = drift_job.DriftJob(
        pool=pool,
        store=store,
        metrics=metrics,
        drift_dir=Path("unused"),
        window_size=100,
        min_window=30,
        provenance=lambda model: "digest",
        loader=loader or (lambda path, **versions: reference),
        wall_clock=lambda: 12.0,
    )
    return job, reference, outcomes, reports


def test_latest_usable_rows_of_active_index_are_scored_and_report_round_trips(pool, monkeypatch):
    store = IndexStore(pool)
    create_index(store, "v1")
    create_index(store, "v2")
    store.activate("v1")
    with pool.connection() as conn:
        for number in range(103):
            insert_window_request(conn, number, score=0.2 if number >= 100 else 0.8)
        insert_window_request(conn, 103, version="v2")
        insert_window_request(conn, 104, synthetic=True)
        insert_window_request(conn, 105, embedding=None)
        insert_window_request(conn, 106, score=None)
        insert_window_request(conn, 107, score=float("nan"))
        insert_window_request(conn, 108, score=float("inf"))
    job, reference, outcomes, reports = build_job(pool, store)
    seen_questions = []
    score_window = drift_job.window_stats

    def capture_window(embeddings, similarities, questions, *, reference):
        seen_questions.extend(questions)
        return score_window(embeddings, similarities, questions, reference=reference)

    monkeypatch.setattr(drift_job, "window_stats", capture_window)

    job()

    assert outcomes == ["scored"]
    assert seen_questions == [f"What is rule {number}?" for number in range(102, 2, -1)]
    [(scores, limits, window_size, timestamp)] = reports
    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT window_n, js_topic, ood_rate, lang_es_share, thresholds, alerting,"
            " reference_version FROM drift_reports"
        ).fetchall()
    assert rows == [
        (100, scores["js_topic"], 0.03, 0.0, limits, ["js_topic"], reference.reference_version)
    ]
    assert limits == {"js_topic": 0.0, "ood_rate": 0.5, "lang_es_share": 0.01}
    assert (window_size, timestamp) == (100, 12.0)


@pytest.mark.parametrize("table", ["index_versions", "requests"])
def test_database_reads_time_out_when_the_table_is_locked(pool, pg_url, table):
    store = IndexStore(pool)
    create_index(store, "v1")
    store.activate("v1")
    job, _, outcomes, reports = build_job(pool, store)

    with holding(pg_url, table, "ACCESS EXCLUSIVE"):
        attempt = Attempt(job).finish(timeout_s=6.0)

    assert isinstance(attempt.error, QueryCanceled)
    assert not outcomes
    assert not reports


def test_no_report_is_written_if_the_index_changes_during_scoring(pool, monkeypatch):
    store = IndexStore(pool)
    create_index(store, "v1")
    create_index(store, "v2")
    store.activate("v1")
    with pool.connection() as conn:
        for number in range(100):
            insert_window_request(conn, number)
    job, _, outcomes, reports = build_job(pool, store)
    score_window = drift_job.window_stats

    def switch_index(*args, **kwargs):
        store.activate("v2")
        return score_window(*args, **kwargs)

    monkeypatch.setattr(drift_job, "window_stats", switch_index)

    job()

    assert outcomes == ["no_context"]
    assert not reports
    with pool.connection() as conn:
        assert conn.execute("SELECT count(*) FROM drift_reports").fetchone() == (0,)
