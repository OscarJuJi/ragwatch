"""Build versioned indexes from the pinned corpus."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ragwatch.corpus.acts import ACTS_BY_SLUG, Act
from ragwatch.corpus.chunk import Chunk, ChunkerConfig, chunk_provisions
from ragwatch.corpus.manifest import Manifest, load_manifest, verify_manifest
from ragwatch.corpus.parse import parse_act
from ragwatch.index.embed import Embedder
from ragwatch.index.store import IndexVersion

log = logging.getLogger(__name__)


class IndexBuildError(RuntimeError):
    """A build was refused, or a freshly built index failed its retrieval smoke check."""


class BuildTarget(Protocol):
    def has_version(self, version: str) -> bool: ...

    def active_version(self) -> IndexVersion | None: ...

    def delete_inactive_version(self, version: str) -> bool: ...

    def create_version(
        self,
        version: str,
        *,
        manifest_sha: str,
        chunker_config: dict,
        embed_model: str,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
    ) -> None: ...

    def dense_search(
        self, version: str, query: np.ndarray, k: int, timeout_ms: int = 1000
    ) -> list[tuple[str, float]]: ...


@dataclass(frozen=True)
class BuildResult:
    version: str
    n_chunks: int
    created: bool
    seconds: float


def load_corpus_chunks(
    corpus_dir: Path, config: ChunkerConfig, acts: Mapping[str, Act] = ACTS_BY_SLUG
) -> tuple[Manifest, list[Chunk]]:
    manifest = load_manifest(corpus_dir)
    verify_manifest(corpus_dir, manifest)
    chunks: list[Chunk] = []
    for entry in manifest.entries:
        act = acts[entry.slug]
        provisions = parse_act((corpus_dir / entry.file).read_bytes(), act.short, act.celex)
        chunks.extend(chunk_provisions(provisions, act.slug, config, start=len(chunks)))
    return manifest, chunks


def chunk_fingerprint(chunks: Sequence[Chunk]) -> str:
    """SHA-256 of every field of every chunk, in order."""
    records = json.dumps([asdict(chunk) for chunk in chunks], sort_keys=True)
    return hashlib.sha256(records.encode("utf-8")).hexdigest()


def compute_index_version(
    manifest_sha: str, config: ChunkerConfig, embed_model: str, chunks: Sequence[Chunk]
) -> str:
    """Hash the inputs and the chunk output, so a parser or chunker change is a new version."""
    payload = json.dumps(
        {
            "manifest": manifest_sha,
            "chunker": config.as_dict(),
            "embed_model": embed_model,
            "chunks": chunk_fingerprint(chunks),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def build_index(
    store: BuildTarget,
    embedder: Embedder,
    corpus_dir: Path,
    config: ChunkerConfig = ChunkerConfig(),
    *,
    acts: Mapping[str, Act] = ACTS_BY_SLUG,
    force: bool = False,
) -> BuildResult:
    started = time.perf_counter()
    manifest, chunks = load_corpus_chunks(corpus_dir, config, acts)
    version = compute_index_version(manifest.sha(), config, embedder.model, chunks)
    exists = store.has_version(version)
    if exists:
        if not force:
            return BuildResult(version, len(chunks), False, time.perf_counter() - started)
        active = store.active_version()
        if active is not None and active.version == version:
            raise IndexBuildError(_not_deleted(store, version, "rebuilt"))
    log.info("embedding %d chunks with %s", len(chunks), embedder.model)
    embeddings = embedder.embed_documents([chunk.embedding_text() for chunk in chunks])
    if exists:
        # Activation may have happened while embedding. The store checks and deletes
        # in one transaction so the newly active version cannot be removed.
        if not store.delete_inactive_version(version):
            raise IndexBuildError(_not_deleted(store, version, "rebuilt"))
    store.create_version(
        version,
        manifest_sha=manifest.sha(),
        chunker_config=config.as_dict(),
        embed_model=embedder.model,
        chunks=chunks,
        embeddings=embeddings,
    )
    _smoke_check(store, version, chunks, embeddings)
    return BuildResult(version, len(chunks), True, time.perf_counter() - started)


def _not_deleted(store: BuildTarget, version: str, action: str) -> str:
    """Why a version was left alone: it is active, or another process removed it."""
    if store.has_version(version):
        reason = "it is active; activate another version first"
    else:
        reason = "it no longer exists; another process removed it"
    return f"index {version} was not {action} because {reason}"


def _smoke_check(
    store: BuildTarget,
    version: str,
    chunks: Sequence[Chunk],
    embeddings: np.ndarray,
    samples: int = 5,
) -> None:
    """Every sampled chunk must be retrieved by its own embedding."""
    rng = np.random.default_rng(0)
    for index in rng.choice(len(chunks), size=min(samples, len(chunks)), replace=False):
        hits = [chunk_id for chunk_id, _ in store.dense_search(version, embeddings[index], k=3)]
        if chunks[index].id not in hits:
            failure = (
                f"smoke check failed: {chunks[index].id} is not retrieved by its own embedding"
            )
            # The version may have been activated since it was created: never delete it then.
            if not store.delete_inactive_version(version):
                failure += f"; {_not_deleted(store, version, 'deleted')}"
            raise IndexBuildError(failure)
