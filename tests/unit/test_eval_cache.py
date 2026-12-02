import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import ragwatch.commands.eval as eval_command
import ragwatch.services as services
from ragwatch.cli import main
from ragwatch.config import Settings
from ragwatch.corpus.chunk import ChunkerConfig
from ragwatch.evaluation.cache import (
    PRIMING_QUERY,
    CachedEmbedder,
    EmbeddingsCache,
    query_sha256,
)
from ragwatch.evaluation.dataset import load_golden
from ragwatch.index.build import chunk_fingerprint, compute_index_version, load_corpus_chunks
from ragwatch.index.embed import EmbeddingError, HashingEmbedder, format_query
from tests.support.retrieval import FailingEmbedder, KeywordReranker

ROOT = Path(__file__).parents[2]
ROWS = {
    "curated": [
        {
            "id": "curated-001",
            "question": "Which AI practices are prohibited?",
            "relevant_provisions": ["AI Act Art. 5(1)"],
            "should_refuse": False,
        },
        {
            "id": "curated-002",
            "question": "Which measures keep the processing of personal data secure?",
            "relevant_provisions": ["GDPR Art. 32(1)"],
            "should_refuse": False,
        },
    ],
    "out_of_scope": [
        {
            "id": "out-001",
            "question": "How do I bake sourdough bread?",
            "relevant_provisions": [],
            "should_refuse": True,
        }
    ],
    "synthetic": [
        {
            "id": "synthetic-001",
            "question": "When must a controller notify a personal data breach?",
            "relevant_provisions": ["GDPR Art. 33(1)"],
            "should_refuse": False,
        }
    ],
}


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class RecordingEmbedder(HashingEmbedder):
    """Records its calls and reports a fixed Ollama provenance."""

    def __init__(self, digest="digest-a"):
        self.queries = []
        self.document_calls = 0
        self.digest = digest

    def embed_query(self, question):
        self.queries.append(question)
        return super().embed_query(question)

    def embed_documents(self, texts):
        self.document_calls += 1
        return super().embed_documents(texts)

    def provenance(self):
        return {"ollama_version": "0.32.1", "model_digest": self.digest}


class OfflineEmbedder(HashingEmbedder):
    """The configured embedder in a cached run: any call would reach the embedding service."""

    def __init__(self, model="hashing-1024"):
        self.model = model

    def embed_query(self, question):
        raise AssertionError("the embedding service was called")

    def embed_documents(self, texts):
        raise AssertionError("the embedding service was called")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    golden = tmp_path / "golden"
    golden.mkdir()
    for suite, rows in ROWS.items():
        _write(golden / f"{suite}.jsonl", rows)
    settings = Settings(
        _env_file=None,
        embedder="hashing",
        corpus_dir=ROOT / "data" / "corpus",
        retrieval_config=ROOT / "config" / "retrieval.yaml",
    )
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    monkeypatch.setattr(
        services, "build_reranker", lambda name, cache_dir, **options: KeywordReranker()
    )
    monkeypatch.chdir(tmp_path)
    return golden


def _build_cache(golden, output, monkeypatch, embedder=None):
    embedder = embedder or RecordingEmbedder()
    monkeypatch.setattr(eval_command, "make_embedder", lambda *args, **kwargs: embedder)
    command = ["eval", "cache-embeddings", "--golden-dir", str(golden), "--output", str(output)]
    assert main(command) == 0
    return embedder


def _offline(monkeypatch, model="hashing-1024"):
    monkeypatch.setattr(
        eval_command, "make_embedder", lambda *args, **kwargs: OfflineEmbedder(model)
    )


def test_cache_embeddings_writes_chunk_and_question_vectors_with_a_manifest(
    workspace, tmp_path, monkeypatch, capsys
):
    cache = tmp_path / "cache"
    embedder = _build_cache(workspace, cache, monkeypatch)
    raw = (cache / "manifest.json").read_bytes()
    assert b"\r\n" not in raw
    manifest = json.loads(raw)
    corpus, chunks = load_corpus_chunks(ROOT / "data" / "corpus", ChunkerConfig())
    golden = load_golden(workspace)
    version = compute_index_version(corpus.sha(), ChunkerConfig(), "hashing-1024", chunks)
    assert manifest["index_version"] == version
    assert manifest["chunk_fingerprint"] == chunk_fingerprint(chunks)
    assert (manifest["embedding_model"], manifest["dtype"]) == ("hashing-1024", "float32")
    assert manifest["suites"] == {suite: load_golden(workspace, [suite]).version for suite in ROWS}
    assert manifest["questions"] == [
        {
            "suite": item.suite,
            "id": item.id,
            "text_sha256": hashlib.sha256(format_query(item.question).encode()).hexdigest(),
        }
        for item in golden.questions
    ]
    assert [item["id"] for item in manifest["questions"]] == [
        "curated-001",
        "curated-002",
        "out-001",
        "synthetic-001",
    ]
    for name, rows in (("chunks.npy", len(chunks)), ("questions.npy", 4)):
        data = (cache / name).read_bytes()
        assert manifest["files"][name] == {
            "shape": [rows, 1024],
            "sha256": hashlib.sha256(data).hexdigest(),
            "ollama_version": "0.32.1",
            "model_digest": "digest-a",
        }
        assert np.load(cache / name).dtype == np.float32
    # Online runs read the same chunk vectors from the local cache.
    local = tmp_path / ".cache" / "eval" / f"{version}.npy"
    assert local.read_bytes() == (cache / "chunks.npy").read_bytes()
    hashing = HashingEmbedder()
    expected_chunks = hashing.embed_documents([chunk.embedding_text() for chunk in chunks])
    assert np.array_equal(np.load(cache / "chunks.npy"), expected_chunks)
    expected_questions = np.vstack(
        [hashing.embed_query(item.question) for item in golden.questions]
    )
    assert np.array_equal(np.load(cache / "questions.npy"), expected_questions)
    # One priming query, then each question once, in evaluation order: the vector of an
    # Ollama query depends on the request before it (see evaluation/cache.py).
    assert embedder.queries == [PRIMING_QUERY, *[item.question for item in golden.questions]]
    assert f"embeddings cache written to {cache}" in capsys.readouterr().out


def test_a_refresh_reuses_chunk_vectors_only_from_the_same_model_digest(
    workspace, tmp_path, monkeypatch
):
    cache = tmp_path / "cache"
    assert _build_cache(workspace, cache, monkeypatch).document_calls == 1  # nothing to reuse
    committed = (cache / "chunks.npy").read_bytes()
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    local = tmp_path / ".cache" / "eval" / f"{manifest['index_version']}.npy"
    np.save(local, np.ones((1379, 1024), dtype=np.float32))  # an online run's other vectors
    # The same model digest: the committed chunk vectors are kept, and the local cache follows.
    assert _build_cache(workspace, cache, monkeypatch).document_calls == 0
    assert (cache / "chunks.npy").read_bytes() == committed == local.read_bytes()
    # Another digest: the chunks are embedded again, never mixed with older vectors.
    updated = RecordingEmbedder(digest="digest-b")
    assert _build_cache(workspace, cache, monkeypatch, updated).document_calls == 1
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    assert {entry["model_digest"] for entry in manifest["files"].values()} == {"digest-b"}
    # A manifest without a recorded digest gives no proof either.
    for entry in manifest["files"].values():
        del entry["model_digest"]
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    again = RecordingEmbedder(digest="digest-b")
    assert _build_cache(workspace, cache, monkeypatch, again).document_calls == 1


def test_cache_embeddings_fails_when_the_model_changes_during_the_refresh(
    workspace, tmp_path, monkeypatch, capsys
):
    class Updating(RecordingEmbedder):
        checks = 0

        def provenance(self):
            self.checks += 1
            digest = "digest-a" if self.checks == 1 else "digest-b"
            return {"ollama_version": "0.32.1", "model_digest": digest}

    monkeypatch.setattr(eval_command, "make_embedder", lambda *args, **kwargs: Updating())
    cache = tmp_path / "cache"
    command = ["eval", "cache-embeddings", "--golden-dir", str(workspace), "--output", str(cache)]
    assert main(command) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert "changed during the refresh" in error
    assert not (cache / "manifest.json").exists()


def test_cache_embeddings_reports_an_embedding_failure_in_one_line(
    workspace, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(eval_command, "make_embedder", lambda *args, **kwargs: FailingEmbedder())
    cache = tmp_path / "cache"
    command = ["eval", "cache-embeddings", "--golden-dir", str(workspace), "--output", str(cache)]
    assert main(command) == 1
    error = capsys.readouterr().err
    assert error == "error: embedding service unavailable\n"
    assert not (cache / "manifest.json").exists()


@pytest.mark.parametrize("retriever", ["dense", "hybrid-minilm"])
def test_cached_run_equals_the_online_run_without_calling_the_embedder(
    workspace, tmp_path, monkeypatch, retriever
):
    cache = tmp_path / "cache"
    _build_cache(workspace, cache, monkeypatch)
    command = ["eval", "run", "--retriever", retriever, "--golden-dir", str(workspace)]
    command += ["--suite", "curated", "--suite", "synthetic"]
    online, cached = tmp_path / "online.json", tmp_path / "cached.json"
    assert main([*command, "--output", str(online)]) == 0
    _offline(monkeypatch)
    assert main([*command, "--embeddings-cache", str(cache), "--output", str(cached)]) == 0
    expected = json.loads(online.read_text(encoding="utf-8"))
    report = json.loads(cached.read_text(encoding="utf-8"))
    for key in ("summary", "suite_summary", "index_version", "dataset_version"):
        assert report[key] == expected[key], key
    # The parameters differ only in the recorded source of the vectors.
    parameters, online_parameters = dict(report["parameters"]), dict(expected["parameters"])
    assert online_parameters.pop("embeddings") == "online"
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    assert parameters.pop("embeddings") == {
        "cache": cache.as_posix(),
        "chunks.npy": manifest["files"]["chunks.npy"]["sha256"],
        "questions.npy": manifest["files"]["questions.npy"]["sha256"],
    }
    assert parameters == online_parameters
    assert len(report["questions"]) == 3
    for row, online_row in zip(report["questions"], expected["questions"], strict=True):
        for key in ("id", "top_chunk_ids", "top_scores", "scores"):
            assert row[key] == online_row[key], (row["id"], key)


def _break_cache(kind, golden, cache, monkeypatch):
    path = cache / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if kind == "model":
        _offline(monkeypatch, model="qwen3-embedding:0.6b")
    elif kind == "index-version":
        manifest["index_version"] = "0123456789ab"
    elif kind == "chunk-fingerprint":
        manifest["chunk_fingerprint"] = "0" * 64
    elif kind == "dtype":
        manifest["dtype"] = "float16"
    elif kind == "shape":
        manifest["files"]["questions.npy"]["shape"] = [3, 1024]
    elif kind == "manifest-fields":
        del manifest["files"]
    elif kind == "question-text":
        changed = dict(ROWS["curated"][1], question="Which security measures apply to processing?")
        _write(golden / "curated.jsonl", [ROWS["curated"][0], changed])
    elif kind == "new-question":
        added = dict(ROWS["curated"][0], id="curated-003", question="Is social scoring banned?")
        _write(golden / "curated.jsonl", [*ROWS["curated"], added])
    elif kind == "file-sha256":
        data = bytearray((cache / "chunks.npy").read_bytes())
        data[-1] ^= 1
        (cache / "chunks.npy").write_bytes(bytes(data))
    elif kind == "missing-file":
        (cache / "questions.npy").unlink()
    elif kind == "missing-manifest":
        path.unlink()
        return
    elif kind == "malformed-manifest":
        path.write_text("{", encoding="utf-8")
        return
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("model", "model"),
        ("index-version", "index version"),
        ("chunk-fingerprint", "chunk fingerprint"),
        ("dtype", "float32"),
        ("shape", "questions.npy"),
        ("manifest-fields", "manifest.json"),
        ("question-text", "curated-002"),
        ("new-question", "curated-003"),
        ("file-sha256", "chunks.npy"),
        ("missing-file", "questions.npy"),
        ("missing-manifest", "manifest.json"),
        ("malformed-manifest", "manifest.json"),
    ],
)
def test_cached_run_exits_2_naming_the_refresh_command_on_any_mismatch(
    workspace, tmp_path, monkeypatch, capsys, kind, message
):
    cache = tmp_path / "cache"
    _build_cache(workspace, cache, monkeypatch)
    _offline(monkeypatch)
    _break_cache(kind, workspace, cache, monkeypatch)
    capsys.readouterr()
    output = tmp_path / "run.json"
    command = ["eval", "run", "--retriever", "dense", "--golden-dir", str(workspace)]
    command += ["--suite", "curated", "--suite", "synthetic", "--embeddings-cache", str(cache)]
    assert main([*command, "--output", str(output)]) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert message in error
    assert f"ragwatch eval cache-embeddings --output {cache.as_posix()}" in error
    assert not output.exists()


def test_changing_one_question_invalidates_only_its_vector(
    workspace, tmp_path, monkeypatch, capsys
):
    cache = tmp_path / "cache"
    _build_cache(workspace, cache, monkeypatch)
    _offline(monkeypatch)
    changed = dict(ROWS["curated"][1], question="Which security measures apply to processing?")
    _write(workspace / "curated.jsonl", [ROWS["curated"][0], changed])
    capsys.readouterr()
    command = ["eval", "run", "--retriever", "dense", "--golden-dir", str(workspace)]
    command += ["--embeddings-cache", str(cache)]
    assert main([*command, "--suite", "curated"]) == 2
    error = capsys.readouterr().err
    assert "curated-002" in error and "curated-001" not in error
    output = tmp_path / "run.json"
    assert main([*command, "--suite", "synthetic", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["n_questions"] == 1
    # BM25 uses no vectors, even when a cache is given.
    command[command.index("dense")] = "bm25"
    assert main([*command, "--suite", "synthetic", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["parameters"]["embeddings"] == "none"


def test_cached_embedder_serves_cached_questions_only():
    vector = np.full(1024, 1 / 32, dtype=np.float32)
    cache = EmbeddingsCache(
        directory=Path("eval/cache"),
        model="qwen3-embedding:0.6b",
        chunks=np.zeros((1, 1024), dtype=np.float32),
        queries={query_sha256("Is social scoring banned?"): vector},
    )
    embedder = CachedEmbedder(cache)
    assert embedder.model == "qwen3-embedding:0.6b"
    assert np.array_equal(embedder.embed_query("Is social scoring banned?"), vector)
    with pytest.raises(EmbeddingError, match="no cached vector"):
        embedder.embed_query("Is emotion recognition banned?")
    with pytest.raises(EmbeddingError, match="cache-embeddings --output eval/cache"):
        embedder.embed_documents(["a passage"])
