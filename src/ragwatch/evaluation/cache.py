"""Offline embeddings for evaluation: chunk and question vectors with a validating manifest.

`eval cache-embeddings` writes them once with the embedding service; `eval run
--embeddings-cache` then scores dense retrieval from the files alone, as in CI, which has no
Ollama. The manifest pins the index version, the chunk fingerprint and the model, holds the
SHA-256 of each file with the Ollama build and model digest that produced it, and the
SHA-256 of each question's embedded text, so that a changed question invalidates exactly its
own vector.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NoReturn, Protocol

import numpy as np

from ragwatch.evaluation.dataset import GoldenQuestion, GoldenSet
from ragwatch.index.embed import EMBEDDING_DIM, Embedder, EmbeddingError, format_query

MANIFEST_FILE = "manifest.json"
CHUNKS_FILE = "chunks.npy"
QUESTIONS_FILE = "questions.npy"
DTYPE = "float32"
# Ollama reuses the cached prompt prefix of the previous request, and a query vector differs
# slightly with how much of the prefix was reused: the same question gives one vector after a
# question with another first word and a different one after a question with the same first
# word. The questions are therefore embedded one at a time in evaluation order, as `eval run`
# embeds them, after one fixed query, as a run that follows any other question would be.
PRIMING_QUERY = "warm-up"


class EmbeddingsCacheError(ValueError):
    """The cache is missing, damaged, or does not match the corpus, model or questions."""


class SourceEmbedder(Embedder, Protocol):
    def provenance(self) -> dict[str, str | None]: ...


def query_sha256(question: str) -> str:
    """SHA-256 of the exact text embedded for a question, instruction included."""
    return hashlib.sha256(format_query(question).encode("utf-8")).hexdigest()


def refresh_command(directory: Path) -> str:
    return f"ragwatch eval cache-embeddings --output {directory.as_posix()}"


@dataclass(frozen=True)
class EmbeddingsCache:
    directory: Path
    model: str
    chunks: np.ndarray  # one row per corpus chunk, in corpus order
    queries: dict[str, np.ndarray]  # query_sha256 -> vector
    sha256: dict[str, str] = field(default_factory=dict)  # file name -> SHA-256

    def source(self) -> dict[str, str]:
        """What a run records about its vectors: this directory and the SHA-256 of each file."""
        return {"cache": self.directory.as_posix(), **self.sha256}


class CachedEmbedder:
    """An embedder that serves cached question vectors and never calls the service."""

    def __init__(self, cache: EmbeddingsCache) -> None:
        self.model = cache.model
        self._cache = cache

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        raise EmbeddingError(
            f"the embeddings cache holds only its chunk vectors; refresh it with: "
            f"{refresh_command(self._cache.directory)}"
        )

    def embed_query(self, question: str) -> np.ndarray:
        vector = self._cache.queries.get(query_sha256(question))
        if vector is None:
            raise EmbeddingError(
                f"no cached vector for this question; refresh the cache with: "
                f"{refresh_command(self._cache.directory)}"
            )
        return vector


def _save(path: Path, matrix: np.ndarray) -> str:
    partial = path.with_name(path.name + ".part")
    with partial.open("wb") as file:
        np.save(file, matrix, allow_pickle=False)
    partial.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reusable_chunk_vectors(
    directory: Path,
    *,
    index_version: str,
    chunk_fingerprint: str,
    model: str,
    n_chunks: int,
    provenance: dict[str, str | None],
) -> tuple[np.ndarray, dict[str, str | None]] | None:
    """The committed chunk vectors and their provenance, if the manifest shows that this model
    digest embedded these chunks; None without that proof, so that a refresh never pairs
    chunk vectors of one model digest with question vectors of another."""
    try:
        manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
        entry = manifest["files"][CHUNKS_FILE]
        same = (
            manifest["index_version"] == index_version
            and manifest["chunk_fingerprint"] == chunk_fingerprint
            and manifest["embedding_model"] == model
            and "model_digest" in entry
            and entry["model_digest"] == provenance["model_digest"]
        )
        if not same:
            return None
        data = (directory / CHUNKS_FILE).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            return None
        matrix = np.load(directory / CHUNKS_FILE, allow_pickle=False)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if matrix.dtype != np.float32 or matrix.shape != (n_chunks, EMBEDDING_DIM):
        return None
    return matrix, {
        "ollama_version": entry.get("ollama_version"),
        "model_digest": entry["model_digest"],
    }


def write_embeddings_cache(
    directory: Path,
    *,
    chunk_vectors: np.ndarray,
    chunk_provenance: dict[str, str | None],
    golden: GoldenSet,
    suite_versions: dict[str, str],
    index_version: str,
    chunk_fingerprint: str,
    embedder: SourceEmbedder,
    provenance: dict[str, str | None],
) -> dict:
    """Embed every golden question and write both matrices, then the manifest.

    `provenance` is the embedder's Ollama build and model digest when the refresh began; the
    refresh fails if they changed before the questions were embedded.
    """
    chunks = np.asarray(chunk_vectors, dtype=np.float32)
    embedder.embed_query(PRIMING_QUERY)
    questions = np.vstack(
        [
            np.asarray(embedder.embed_query(item.question), dtype=np.float32)
            for item in golden.questions
        ]
    )
    if embedder.provenance() != provenance:
        raise EmbeddingError(
            "the Ollama build or the embedding model changed during the refresh; run it again"
        )
    for name, matrix in ((CHUNKS_FILE, chunks), (QUESTIONS_FILE, questions)):
        if matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_DIM or not np.isfinite(matrix).all():
            raise EmbeddingError(f"invalid {name} vectors: shape {matrix.shape}")
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        name: {"shape": list(matrix.shape), "sha256": _save(directory / name, matrix), **source}
        for name, matrix, source in (
            (CHUNKS_FILE, chunks, chunk_provenance),
            (QUESTIONS_FILE, questions, provenance),
        )
    }
    manifest = {
        "index_version": index_version,
        "chunk_fingerprint": chunk_fingerprint,
        "embedding_model": embedder.model,
        "dtype": DTYPE,
        "files": files,
        "suites": suite_versions,
        "questions": [
            {"suite": item.suite, "id": item.id, "text_sha256": query_sha256(item.question)}
            for item in golden.questions
        ],
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    partial = directory / (MANIFEST_FILE + ".part")
    partial.write_text(text, encoding="utf-8", newline="\n")
    partial.replace(directory / MANIFEST_FILE)
    return manifest


def _load_matrix(
    directory: Path, name: str, entry: object, rows: int, fail: Callable[[str], NoReturn]
) -> np.ndarray:
    path = directory / name
    if not isinstance(entry, dict):
        fail(f"{MANIFEST_FILE} has no entry for {name}")
    if not path.is_file():
        fail(f"{name} is missing")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
        fail(f"{name} does not match its sha256 in {MANIFEST_FILE}")
    matrix = np.load(path, allow_pickle=False)
    expected = (rows, EMBEDDING_DIM)
    if matrix.dtype != np.float32 or tuple(matrix.shape) != expected:
        fail(f"{name} holds {matrix.dtype} {matrix.shape}, expected {DTYPE} {expected}")
    if entry.get("shape") != list(expected):
        fail(f"{name} shape {entry.get('shape')} in {MANIFEST_FILE} is not {list(expected)}")
    return matrix


def load_embeddings_cache(
    directory: Path,
    *,
    index_version: str,
    chunk_fingerprint: str,
    model: str,
    n_chunks: int,
    questions: Sequence[GoldenQuestion],
) -> EmbeddingsCache:
    """Load the cache for these chunks, model and questions; any mismatch raises
    EmbeddingsCacheError naming the problem and the refresh command."""

    def fail(problem: str) -> NoReturn:
        raise EmbeddingsCacheError(
            f"embeddings cache {directory.as_posix()}: {problem}; refresh it with: "
            f"{refresh_command(directory)}"
        )

    path = directory / MANIFEST_FILE
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        fail(f"{MANIFEST_FILE} is missing")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        fail(f"{MANIFEST_FILE} is unreadable: {exc}")
    fields = ("index_version", "chunk_fingerprint", "embedding_model", "dtype", "files")
    if not isinstance(manifest, dict) or any(key not in manifest for key in fields):
        fail(f"{MANIFEST_FILE} lacks one of {', '.join(fields)}")
    entries = manifest.get("questions")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        fail(f"{MANIFEST_FILE} has no list of questions")
    if manifest["embedding_model"] != model:
        fail(f"built for model {manifest['embedding_model']!r}, not {model!r}")
    if manifest["index_version"] != index_version:
        fail(f"built for index version {manifest['index_version']!r}, not {index_version!r}")
    if manifest["chunk_fingerprint"] != chunk_fingerprint:
        fail("the chunk fingerprint differs from the corpus chunks")
    if manifest["dtype"] != DTYPE:
        fail(f"stores {manifest['dtype']!r} vectors, not {DTYPE}")
    files = manifest["files"] if isinstance(manifest["files"], dict) else {}
    chunks = _load_matrix(directory, CHUNKS_FILE, files.get(CHUNKS_FILE), n_chunks, fail)
    vectors = _load_matrix(directory, QUESTIONS_FILE, files.get(QUESTIONS_FILE), len(entries), fail)
    sha256 = {name: files[name]["sha256"] for name in (CHUNKS_FILE, QUESTIONS_FILE)}
    rows = {entry.get("id"): (row, entry.get("text_sha256")) for row, entry in enumerate(entries)}
    queries = {}
    for item in questions:
        if item.id not in rows:
            fail(f"no vector for question {item.id}")
        row, text_sha256 = rows[item.id]
        if text_sha256 != query_sha256(item.question):
            fail(f"question {item.id} changed since the cache was built")
        queries[text_sha256] = vectors[row]
    return EmbeddingsCache(directory, model, chunks, queries, sha256)
