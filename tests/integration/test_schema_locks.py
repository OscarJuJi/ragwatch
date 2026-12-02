"""ensure_schema gives up on a lock it cannot get, and queues behind no reader or writer.

The blockers are other connections that hold a table lock in an open transaction. The start
under test runs on a thread with a lock timeout of 0.3 s (tests.support.postgres.Attempt), so
that a start which waits fails its test within seconds instead of hanging it.
"""

import psycopg
import pytest
from psycopg.errors import LockNotAvailable

from ragwatch.db import SCHEMA_LOCK_KEY, ensure_schema
from tests.support.postgres import Attempt, holding
from tests.support.schema import catalogue, create_m4_database, run_in_schema

pytestmark = pytest.mark.postgres

LOCK_TIMEOUT_S = 0.3


def has_table(url, table):
    with psycopg.connect(url, autocommit=True) as conn:
        found = conn.execute(
            "SELECT to_regclass(current_schema() || '.' || %s)", (table,)
        ).fetchone()[0]
    return found is not None


def test_a_start_that_cannot_get_the_advisory_lock_gives_up_at_its_timeout(pg_url):
    with psycopg.connect(pg_url, autocommit=True) as holder:
        holder.execute("SELECT pg_advisory_lock(%s)", (SCHEMA_LOCK_KEY,))
        try:
            attempt = Attempt(ensure_schema, pg_url, lock_timeout_s=LOCK_TIMEOUT_S).finish()
        finally:
            holder.execute("SELECT pg_advisory_unlock(%s)", (SCHEMA_LOCK_KEY,))
    assert isinstance(attempt.error, LockNotAvailable)
    assert isinstance(attempt.error, psycopg.OperationalError)  # which is what a caller retries on
    assert 0.2 <= attempt.elapsed < 3.0
    assert not has_table(pg_url, "requests")  # it waited before touching anything
    ensure_schema(pg_url)  # the holder let go: the next start goes through
    assert has_table(pg_url, "requests")


@pytest.mark.parametrize(
    ("table", "mode"),
    [
        pytest.param("requests", "ACCESS SHARE", id="a reader of requests"),
        pytest.param("requests", "ROW EXCLUSIVE", id="a writer of requests"),
        pytest.param("index_versions", "ROW EXCLUSIVE", id="a writer of index_versions"),
        pytest.param("chunks", "ROW EXCLUSIVE", id="a writer of chunks"),
        pytest.param("feedback", "ROW EXCLUSIVE", id="a writer of feedback"),
    ],
)
def test_a_start_on_a_complete_schema_queues_behind_no_reader_or_writer(pg_url, table, mode):
    ensure_schema(pg_url)
    with holding(pg_url, table, mode):
        attempt = Attempt(ensure_schema, pg_url, lock_timeout_s=LOCK_TIMEOUT_S).finish()
    assert attempt.error is None  # a start that had to wait would have failed after 0.3 s


def test_a_start_that_cannot_get_a_table_lock_fails_and_leaves_the_database_as_it_was(
    new_schema,
):
    old, fresh = new_schema(), new_schema()
    create_m4_database(old.url)
    ensure_schema(fresh.url)
    before = catalogue(old.url)
    with holding(old.url, "requests", "ACCESS SHARE"):  # a reader: ADD COLUMN has to wait for it
        attempt = Attempt(ensure_schema, old.url, lock_timeout_s=LOCK_TIMEOUT_S).finish()
    assert isinstance(attempt.error, LockNotAvailable)
    assert attempt.elapsed < 3.0
    assert catalogue(old.url) == before  # rolled back: columns, indexes and constraints as before
    ensure_schema(old.url)  # without the reader, the upgrade goes through
    assert catalogue(old.url) == catalogue(fresh.url)


def test_a_new_database_and_an_upgraded_one_end_with_the_same_schema(new_schema):
    fresh, upgraded = new_schema(), new_schema()
    ensure_schema(fresh.url)
    create_m4_database(upgraded.url)
    ensure_schema(upgraded.url)
    assert catalogue(upgraded.url) == catalogue(fresh.url)
    assert set(catalogue(fresh.url)) == {
        "index_versions",
        "chunks",
        "requests",
        "feedback",
        "judge_results",
        "drift_reports",
    }


GUARDED_INDEXES = (
    ("index_versions", "index_versions_single_active"),
    ("chunks", "chunks_embedding_hnsw"),
    ("requests", "requests_ts"),
    ("requests", "requests_judge_pending"),
    ("feedback", "feedback_request_id"),
)
GUARDED_COLUMNS = ("judge_claimed_at", "judge_attempts", "synthetic", "dense_top_score")


@pytest.mark.parametrize(("table", "index"), GUARDED_INDEXES, ids=[i for _, i in GUARDED_INDEXES])
def test_a_missing_index_is_created_again(new_schema, table, index):
    schema = new_schema()
    ensure_schema(schema.url)
    complete = catalogue(schema.url)
    run_in_schema(schema.url, f"DROP INDEX {{schema}}.{index}")
    assert index not in catalogue(schema.url)[table]["indexes"]
    ensure_schema(schema.url)
    assert catalogue(schema.url) == complete


@pytest.mark.parametrize(
    "dropped",
    [*[(column,) for column in GUARDED_COLUMNS], GUARDED_COLUMNS],
    ids=[*GUARDED_COLUMNS, "all four"],
)
def test_a_missing_request_column_is_added_again(new_schema, dropped):
    schema = new_schema()
    ensure_schema(schema.url)
    complete = catalogue(schema.url)
    drops = ", ".join(f"DROP COLUMN {column}" for column in dropped)
    run_in_schema(schema.url, f"ALTER TABLE {{schema}}.requests {drops}")
    assert set(dropped).isdisjoint(catalogue(schema.url)["requests"]["columns"])
    ensure_schema(schema.url)
    assert catalogue(schema.url) == complete


def test_the_guards_look_at_the_current_schema_only(new_schema):
    first = new_schema()
    ensure_schema(first.url)
    # The second schema has the first behind it on its search path, as a database where
    # another application's tables are visible would.
    second = new_schema(on_path=[first.name])
    ensure_schema(second.url)
    found = catalogue(second.url)
    # Its own five indexes, by name: an index of the same name on its search path (the first
    # schema's, and public's on a database that already runs the application) is not its own.
    for table, index in GUARDED_INDEXES:
        assert index in found[table]["indexes"], index
    assert found == catalogue(first.url)
