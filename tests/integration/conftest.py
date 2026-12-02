import os
import uuid
from typing import NamedTuple

import psycopg
import pytest

BASE_URL = os.environ.get(
    "RAGWATCH_TEST_DATABASE_URL", "postgresql://ragwatch:ragwatch@127.0.0.1:55432/ragwatch"
)


class Schema(NamedTuple):
    name: str
    url: str  # a connection URL whose search_path starts with the schema


@pytest.fixture
def new_schema():
    """A factory of throwaway schemas, all dropped when the test ends, whatever its outcome.

    `new_schema(on_path=...)` names schemas to put on the search_path after the new one, before
    `public`.
    """
    created = []

    def create(on_path=()):
        name = f"test_{uuid.uuid4().hex[:10]}"
        with psycopg.connect(BASE_URL, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(f'CREATE SCHEMA "{name}"')
        created.append(name)
        search_path = "%2C".join([name, *on_path, "public"])
        return Schema(name, f"{BASE_URL}?options=-csearch_path%3D{search_path}")

    yield create
    with psycopg.connect(BASE_URL, autocommit=True) as conn:
        for name in created:
            conn.execute(f'DROP SCHEMA "{name}" CASCADE')


@pytest.fixture
def pg_url(new_schema):
    """A connection URL whose search_path points at a throwaway schema."""
    return new_schema().url


@pytest.fixture
def pool(pg_url):
    from ragwatch.db import ensure_schema, open_pool

    ensure_schema(pg_url)
    connection_pool = open_pool(pg_url, max_size=4)
    yield connection_pool
    connection_pool.close()
