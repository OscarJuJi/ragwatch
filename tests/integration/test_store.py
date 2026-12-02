from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psycopg
import pytest

from ragwatch.index.store import IndexStore
from tests.support.chunks import make_chunk
from tests.support.postgres import blocked_by, wait_for

pytestmark = pytest.mark.postgres


def unit_vectors(n, dim=1024):
    matrix = np.zeros((n, dim), dtype=np.float32)
    for i in range(n):
        matrix[i, i] = 1.0
    return matrix


def chunks(prefix):
    return [
        make_chunk(
            f"{prefix}{i}",
            f"AI Act Art. {i + 1}",
            f"text {prefix}{i}",
            ref_tokens=(f"ref_art_{i + 1}",),
            position=i,
        )
        for i in range(3)
    ]


def create(store, version, prefix):
    store.create_version(
        version,
        manifest_sha="m",
        chunker_config={"max_tokens": 450},
        embed_model="test-embedder",
        chunks=chunks(prefix),
        embeddings=unit_vectors(3),
    )


def test_create_activate_load_and_search(pool):
    store = IndexStore(pool)
    create(store, "v1", "c")
    assert store.ping() and store.has_version("v1") and store.active_version() is None
    store.activate("v1")
    active = store.active_version()
    assert (active.version, active.n_chunks, active.embed_model) == ("v1", 3, "test-embedder")
    assert active.chunker_config == {"max_tokens": 450}
    assert store.load_chunks("v1") == chunks("c")
    hits = store.dense_search("v1", unit_vectors(3)[1], k=2)
    assert len(hits) == 2
    assert hits[0][0] == "c1" and hits[0][1] == pytest.approx(1.0)


def test_search_is_scoped_to_one_version(pool):
    store = IndexStore(pool)
    create(store, "v1", "c")
    create(store, "v2", "d")
    hits = store.dense_search("v2", unit_vectors(3)[0], k=3)
    assert [chunk_id for chunk_id, _ in hits][0] == "d0"
    assert len(hits) == 3 and all(chunk_id.startswith("d") for chunk_id, _ in hits)


def test_activation_keeps_a_single_active_version(pool):
    store = IndexStore(pool)
    create(store, "v1", "c")
    create(store, "v2", "d")
    store.activate("v1")
    store.activate("v2")
    assert [v.version for v in store.list_versions() if v.is_active] == ["v2"]
    with pytest.raises(KeyError):
        store.activate("missing")


def test_delete_version_removes_its_chunks(pool):
    store = IndexStore(pool)
    create(store, "v1", "c")
    store.delete_version("v1")
    assert not store.has_version("v1")
    assert store.load_chunks("v1") == []


def test_guarded_delete_preserves_active_version(pool):
    store = IndexStore(pool)
    create(store, "v1", "c")
    create(store, "v2", "d")
    store.activate("v1")
    assert store.delete_inactive_version("v1") is False
    assert store.active_version().version == "v1"
    assert store.load_chunks("v1") == chunks("c")
    assert store.delete_inactive_version("v2") is True
    assert not store.has_version("v2")


def test_activate_waits_for_a_pending_delete_and_keeps_the_active_version(pool, pg_url):
    store = IndexStore(pool)
    create(store, "v1", "c")
    create(store, "v2", "d")
    store.activate("v1")
    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        psycopg.connect(pg_url) as deleter,
        psycopg.connect(pg_url, autocommit=True) as monitor,
    ):
        deleter.execute("DELETE FROM index_versions WHERE version = 'v2'")
        activation = executor.submit(store.activate, "v2")
        wait_for(lambda: blocked_by(monitor, deleter.info.backend_pid))
        deleter.commit()
        with pytest.raises(KeyError):
            activation.result(timeout=5)
    assert store.active_version().version == "v1"


def test_guarded_delete_waits_for_activation_and_keeps_the_activated_version(pool, pg_url):
    store = IndexStore(pool)
    create(store, "v1", "c")
    create(store, "v2", "d")
    store.activate("v1")
    with (
        ThreadPoolExecutor(max_workers=2) as executor,
        psycopg.connect(pg_url) as blocker,
        psycopg.connect(pg_url, autocommit=True) as monitor,
    ):
        # Holding v1 stalls activate("v2") at its first UPDATE, after it has locked v2.
        blocker.execute("SELECT 1 FROM index_versions WHERE version = 'v1' FOR UPDATE")
        activation = executor.submit(store.activate, "v2")
        (activating_pid,) = wait_for(lambda: blocked_by(monitor, blocker.info.backend_pid))
        deletion = executor.submit(store.delete_inactive_version, "v2")
        wait_for(lambda: deletion.done() or blocked_by(monitor, activating_pid))
        blocker.rollback()
        activation.result(timeout=5)
        assert deletion.result(timeout=5) is False
    assert store.active_version().version == "v2"
    assert store.load_chunks("v2") == chunks("d")
