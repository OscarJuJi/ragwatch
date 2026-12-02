import numpy as np
import psycopg
import pytest

from ragwatch.db import ensure_schema, open_pool

pytestmark = pytest.mark.postgres


def test_schema_is_idempotent(pg_url):
    ensure_schema(pg_url)
    ensure_schema(pg_url)
    with psycopg.connect(pg_url) as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()"
        ).fetchall()
    assert {"index_versions", "chunks", "requests", "feedback"} <= {row[0] for row in rows}


def test_pool_round_trips_vectors_and_supports_iterative_scans(pg_url):
    ensure_schema(pg_url)
    pool = open_pool(pg_url, max_size=2)
    try:
        with pool.connection() as conn:
            conn.execute("SET hnsw.iterative_scan = strict_order")
            value = conn.execute("SELECT %s::vector", (np.array([1.0, 2.0, 3.0]),)).fetchone()[0]
        # pgvector>=0.4 returns its own Vector wrapper instead of a raw ndarray
        # (numpy became an optional dependency upstream); convert before comparing.
        assert np.allclose(value.to_numpy(), [1.0, 2.0, 3.0])
    finally:
        pool.close()
