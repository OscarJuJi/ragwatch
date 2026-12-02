import pytest

from ragwatch.index.embed import HashingEmbedder
from ragwatch.index.holder import IndexHolder, IndexMismatch, NoActiveIndex
from tests.support.retrieval import SAMPLE_CHUNKS
from tests.support.stores import InMemoryIndexStore


def add_version(store, version, chunks=SAMPLE_CHUNKS, embed_model="hashing-1024"):
    vectors = HashingEmbedder().embed_documents([c.embedding_text() for c in chunks])
    store.create_version(
        version,
        manifest_sha="m",
        chunker_config={},
        embed_model=embed_model,
        chunks=chunks,
        embeddings=vectors,
    )


def holder_for(store):
    return IndexHolder(store, embed_model="hashing-1024", k1=1.2, b=0.75)


def test_without_an_active_index_the_holder_is_not_ready():
    store = InMemoryIndexStore()
    add_version(store, "v1")
    holder = holder_for(store)
    assert holder.refresh() is None and not holder.ready()
    with pytest.raises(NoActiveIndex):
        holder.current()


def test_refresh_loads_once_and_swaps_on_activation():
    store = InMemoryIndexStore()
    add_version(store, "v1")
    store.activate("v1")
    holder = holder_for(store)
    first = holder.refresh()
    assert holder.ready() and holder.current() is first and len(first.chunks) == 4
    assert holder.refresh() is first
    add_version(store, "v2", chunks=SAMPLE_CHUNKS[:2])
    store.activate("v2")
    assert holder.refresh().version.version == "v2" and len(holder.current().chunks) == 2


def test_an_index_embedded_with_another_model_is_refused():
    store = InMemoryIndexStore()
    add_version(store, "v1", embed_model="qwen3-embedding:0.6b")
    store.activate("v1")
    holder = holder_for(store)
    with pytest.raises(IndexMismatch):
        holder.refresh()
    assert not holder.ready()
