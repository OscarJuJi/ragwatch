import time
import urllib.error
from dataclasses import replace
from pathlib import Path

import pytest

import ragwatch.cli as cli
import ragwatch.commands.index as index_command
import ragwatch.observability.push as push
from ragwatch.config import Settings
from ragwatch.corpus.acts import Act
from ragwatch.corpus.chunk import ChunkerConfig
from ragwatch.corpus.manifest import Manifest, ManifestEntry, sha256_bytes, write_manifest
from ragwatch.index.build import (
    BuildResult,
    IndexBuildError,
    build_index,
    compute_index_version,
)
from ragwatch.index.embed import EmbeddingError, HashingEmbedder
from ragwatch.index.loaded import bm25_tokens, load_index
from tests.support.chunks import make_chunk
from tests.support.pushgateway import RecordingGateway
from tests.support.stores import InMemoryIndexStore

FIXTURE = Path(__file__).parents[1] / "fixtures" / "mini_act.xhtml"
MINI = Act("mini", "00000X0000", "Mini", "Test act")


def mini_corpus(directory: Path) -> Path:
    data = FIXTURE.read_bytes()
    (directory / "mini.xhtml").write_bytes(data)
    entry = ManifestEntry(
        "mini",
        MINI.celex,
        "mini.xhtml",
        sha256_bytes(data),
        len(data),
        "src",
        "resolved",
        "2026-09-27T00:00:00+00:00",
    )
    write_manifest(directory, Manifest((entry,)))
    return directory


def test_build_is_versioned_and_idempotent(tmp_path):
    corpus, store, embedder = mini_corpus(tmp_path), InMemoryIndexStore(), HashingEmbedder()
    first = build_index(store, embedder, corpus, acts={"mini": MINI})
    assert first.created and first.n_chunks == 7 and len(first.version) == 12
    again = build_index(store, embedder, corpus, acts={"mini": MINI})
    assert (again.version, again.created) == (first.version, False)
    other = build_index(store, embedder, corpus, ChunkerConfig(max_tokens=300), acts={"mini": MINI})
    assert other.version != first.version
    forced = build_index(store, embedder, corpus, acts={"mini": MINI}, force=True)
    assert (forced.version, forced.created) == (first.version, True)


class BrokenDenseStore(InMemoryIndexStore):
    """A store whose dense search never returns anything, so no chunk is ever retrieved by its
    own embedding: it forces the build's retrieval smoke check to fail."""

    def dense_search(self, version, query, k, timeout_ms=1000):
        return []


def test_build_rolls_back_the_version_when_the_smoke_check_fails(tmp_path):
    corpus, store, embedder = mini_corpus(tmp_path), BrokenDenseStore(), HashingEmbedder()
    with pytest.raises(IndexBuildError, match="smoke check failed"):
        build_index(store, embedder, corpus, acts={"mini": MINI})
    assert store.versions == {}
    assert store.chunks == {}
    assert store.vectors == {}


class ActivatingBrokenDenseStore(BrokenDenseStore):
    """An operator activates the version while its smoke check runs, and the check fails."""

    def dense_search(self, version, query, k, timeout_ms=1000):
        self.activate(version)
        return super().dense_search(version, query, k, timeout_ms)


def test_a_failed_smoke_check_keeps_a_version_activated_meanwhile(tmp_path):
    corpus, store = mini_corpus(tmp_path), ActivatingBrokenDenseStore()
    with pytest.raises(
        IndexBuildError, match="smoke check failed.*not deleted because it is active"
    ):
        build_index(store, HashingEmbedder(), corpus, acts={"mini": MINI})
    (version,) = store.versions
    assert store.active_version().version == version
    assert len(store.load_chunks(version)) == 7


CHUNKS = [
    make_chunk("c1", "AI Act Art. 1(1)", "This Regulation lays down rules."),
    make_chunk("c2", "AI Act Art. 2(1)", "This Regulation applies to providers."),
]


def test_index_version_changes_with_every_input():
    base = compute_index_version("sha", ChunkerConfig(), "model-a", CHUNKS)
    assert base == compute_index_version("sha", ChunkerConfig(), "model-a", list(CHUNKS))
    assert base != compute_index_version("sha2", ChunkerConfig(), "model-a", CHUNKS)
    assert base != compute_index_version("sha", ChunkerConfig(min_tokens=20), "model-a", CHUNKS)
    assert base != compute_index_version("sha", ChunkerConfig(), "model-b", CHUNKS)
    assert base != compute_index_version("sha", ChunkerConfig(), "model-a", CHUNKS[::-1])


@pytest.mark.parametrize(
    "change",
    [
        {"text": "This Regulation lays down harmonised rules."},
        {"ref": "AI Act Art. 1(2)"},
        {"id": "c9"},
        {"provisions": ("AI Act Art. 1(2)",)},
        {"ref_tokens": ("ref_art_1", "ref_art_1_2")},
        {"breadcrumb": "AI Act › Chapter I — General provisions › Article 1"},
        {"url": "https://eur-lex.example/c1#001.002"},
    ],
)
def test_index_version_changes_with_the_chunk_output(change):
    """A parser or chunker change must yield a new version with the same corpus and config."""
    edited = [replace(CHUNKS[0], **change), CHUNKS[1]]
    base = compute_index_version("sha", ChunkerConfig(), "model-a", CHUNKS)
    assert compute_index_version("sha", ChunkerConfig(), "model-a", edited) != base


class RecordingStore(InMemoryIndexStore):
    """Logs deletions and creations into a list shared with a RecordingEmbedder."""

    def __init__(self, events):
        super().__init__()
        self.events = events

    def delete_inactive_version(self, version):
        self.events.append("delete")
        return super().delete_inactive_version(version)

    def create_version(self, version, **kwargs):
        self.events.append("create")
        super().create_version(version, **kwargs)


class RecordingEmbedder(HashingEmbedder):
    def __init__(self, events):
        self.events = events

    def embed_documents(self, texts):
        self.events.append("embed")
        return super().embed_documents(texts)


class DownEmbedder(HashingEmbedder):
    """Same model name as HashingEmbedder, so it targets the same index version."""

    def embed_documents(self, texts):
        raise EmbeddingError("embedding service unavailable")


def test_force_refuses_to_rebuild_the_active_version(tmp_path):
    events = []
    store, embedder = RecordingStore(events), RecordingEmbedder(events)
    corpus = mini_corpus(tmp_path)
    first = build_index(store, embedder, corpus, acts={"mini": MINI})
    store.activate(first.version)
    events.clear()
    with pytest.raises(IndexBuildError, match="activate another version first"):
        build_index(store, embedder, corpus, acts={"mini": MINI}, force=True)
    assert events == []
    assert store.active_version().version == first.version
    assert len(store.load_chunks(first.version)) == 7


def test_force_rebuilds_an_inactive_version_after_embedding_it(tmp_path):
    events = []
    store, embedder = RecordingStore(events), RecordingEmbedder(events)
    corpus = mini_corpus(tmp_path)
    first = build_index(store, embedder, corpus, acts={"mini": MINI})
    events.clear()
    forced = build_index(store, embedder, corpus, acts={"mini": MINI}, force=True)
    assert (forced.version, forced.created) == (first.version, True)
    assert events == ["embed", "delete", "create"]
    assert len(store.load_chunks(first.version)) == 7


def test_force_preserves_version_activated_during_embedding(tmp_path):
    corpus, store = mini_corpus(tmp_path), InMemoryIndexStore()
    first = build_index(store, HashingEmbedder(), corpus, acts={"mini": MINI})
    original = store.load_chunks(first.version)

    class ActivatingEmbedder(HashingEmbedder):
        def embed_documents(self, texts):
            store.activate(first.version)
            return super().embed_documents(texts)

    with pytest.raises(IndexBuildError, match="not rebuilt because it is active"):
        build_index(store, ActivatingEmbedder(), corpus, acts={"mini": MINI}, force=True)
    assert store.active_version().version == first.version
    assert store.load_chunks(first.version) == original


def test_force_reports_a_version_removed_during_embedding(tmp_path):
    corpus, store = mini_corpus(tmp_path), InMemoryIndexStore()
    first = build_index(store, HashingEmbedder(), corpus, acts={"mini": MINI})

    class RemovingEmbedder(HashingEmbedder):
        """Another process deletes the version while this build embeds it."""

        def embed_documents(self, texts):
            store.delete_version(first.version)
            return super().embed_documents(texts)

    with pytest.raises(IndexBuildError, match="not rebuilt because it no longer exists"):
        build_index(store, RemovingEmbedder(), corpus, acts={"mini": MINI}, force=True)
    assert not store.has_version(first.version)


def test_a_failed_embedding_keeps_the_version_being_forced(tmp_path):
    corpus, store = mini_corpus(tmp_path), InMemoryIndexStore()
    first = build_index(store, HashingEmbedder(), corpus, acts={"mini": MINI})
    rows = store.load_chunks(first.version)
    with pytest.raises(EmbeddingError):
        build_index(store, DownEmbedder(), corpus, acts={"mini": MINI}, force=True)
    assert store.load_chunks(first.version) == rows


def test_index_build_reports_build_errors_in_one_line(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise IndexBuildError("index 0123456789ab is active; activate another version first")

    def with_store(action):
        return action(Settings(_env_file=None, embedder="hashing"), InMemoryIndexStore())

    monkeypatch.setattr(index_command, "build_index", refuse)
    monkeypatch.setattr(index_command, "_with_store", with_store)
    assert cli.main(["index", "build", "--force"]) == 1
    assert capsys.readouterr().err == (
        "error: index 0123456789ab is active; activate another version first\n"
    )


GATEWAY = "http://127.0.0.1:9091"


class ActivationLog(InMemoryIndexStore):
    def __init__(self):
        super().__init__()
        self.activated = []

    def activate(self, version):
        self.activated.append(version)


def _build_with(monkeypatch, build, url=GATEWAY):
    """`index build` over an in-memory store, with this build_index and Pushgateway URL."""
    settings = Settings(_env_file=None, embedder="hashing", pushgateway_url=url)
    store = ActivationLog()
    monkeypatch.setattr(index_command, "build_index", build)
    monkeypatch.setattr(index_command, "_with_store", lambda action: action(settings, store))
    return store


def test_index_build_pushes_its_duration_chunks_outcome_and_version(monkeypatch, pushgateway):
    def existing(*args, **kwargs):
        return BuildResult("cd8703cabd64", 1379, created=False, seconds=0.25)

    _build_with(monkeypatch, existing)
    assert cli.main(["index", "build"]) == 0  # finds the version already built
    (request,) = pushgateway.requests
    assert request.url == f"{GATEWAY}/metrics/job/ragwatch-index"
    assert request.method == "PUT"
    samples = request.samples()
    stamp = samples.pop(("index_build_last_timestamp_seconds", ()))
    assert time.time() - 60 < stamp <= time.time()
    assert samples.pop(("index_build_last_success_timestamp_seconds", ())) == stamp
    assert samples == {
        ("index_build_duration_seconds", ()): 0.25,
        ("index_build_chunks", ()): 1379.0,
        ("index_build_success", ()): 1.0,
        ("index_build_info", (("index_version", "cd8703cabd64"),)): 1.0,
    }


@pytest.mark.parametrize(
    "error", [IndexBuildError("index v is active"), EmbeddingError("embedding service down")]
)
def test_a_failed_index_build_pushes_success_0(monkeypatch, pushgateway, capsys, error):
    def failing(*args, **kwargs):
        raise error

    _build_with(monkeypatch, failing)
    if isinstance(error, IndexBuildError):
        assert cli.main(["index", "build", "--force"]) == 1
        assert capsys.readouterr().err == "error: index v is active\n"
    else:
        with pytest.raises(EmbeddingError):  # an unexpected failure still raises, as before
            cli.main(["index", "build"])
    (request,) = pushgateway.requests
    assert request.method == "POST"  # adds to the group: the last success's series stay
    samples = request.samples()
    assert samples[("index_build_success", ())] == 0.0
    assert {name for name, _ in samples} == {
        "index_build_duration_seconds",
        "index_build_success",
        "index_build_last_timestamp_seconds",
    }


def test_an_index_build_push_failure_only_warns(monkeypatch, capsys):
    gateway = RecordingGateway(error=urllib.error.URLError("connection refused"))
    monkeypatch.setattr(push, "HANDLER", gateway)
    store = _build_with(monkeypatch, lambda *args, **kwargs: BuildResult("v1", 3, True, 1.0))
    assert cli.main(["index", "build", "--activate"]) == 0
    assert store.activated == ["v1"]  # the build goes on to activate the version
    captured = capsys.readouterr()
    assert captured.out == "index v1 built: 3 chunks, 1.0 s\nactive index: v1\n"
    (warning,) = captured.err.splitlines()
    assert warning.startswith(f"warning: metrics not pushed to the Pushgateway at {GATEWAY}")


def test_index_build_pushes_nothing_without_a_pushgateway_url(monkeypatch, pushgateway):
    _build_with(monkeypatch, lambda *args, **kwargs: BuildResult("v1", 3, True, 1.0), url=None)
    assert cli.main(["index", "build"]) == 0
    assert pushgateway.attempts == 0


def test_loaded_index_supports_reference_queries(tmp_path):
    store = InMemoryIndexStore()
    result = build_index(store, HashingEmbedder(), mini_corpus(tmp_path), acts={"mini": MINI})
    store.activate(result.version)
    index = load_index(store, store.active_version())
    assert len(index.chunks) == 7
    top_id, _ = index.bm25.search(["ref_art_2_2"], k=1)[0]
    assert index.chunks[top_id].ref == "Mini Art. 2(2)"
    definitions = next(c for c in index.chunks.values() if c.ref == "Mini Art. 2(1)")
    assert "ref_art_2_1" in bm25_tokens(definitions)
