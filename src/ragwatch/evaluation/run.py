"""Run retrieval ablations over pinned chunks, without depending on Postgres."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from ragwatch.corpus.chunk import Chunk
from ragwatch.evaluation.dataset import DatasetError, GoldenSet, validate_labels
from ragwatch.evaluation.metrics import CUTOFFS, RetrievalScores, average_scores, score_ranking
from ragwatch.index.bm25 import BM25Index
from ragwatch.index.embed import EMBEDDING_DIM, Embedder
from ragwatch.index.loaded import LoadedIndex, bm25_tokens
from ragwatch.index.store import IndexVersion
from ragwatch.retrieval.config import RetrievalConfig, config_sha256
from ragwatch.retrieval.hybrid import HybridRetriever
from ragwatch.retrieval.rerank import Reranker

Search = Callable[[str], tuple[list[Chunk], list[float], dict[str, float]]]
Ablation = Literal["bm25", "dense", "hybrid", "hybrid-minilm"]
# Per ablation: the candidate score each question row reports, and the scale it is on.
_SCORES = {
    "bm25": ("bm25_score", "bm25"),
    "dense": ("dense_score", "cosine"),
    "hybrid": ("fused_score", "rrf"),
    "hybrid-minilm": ("rerank_score", "cross_encoder"),
}


class DegradedRetrievalError(RuntimeError):
    """Retrieval degraded during an evaluation, so the run is not scored."""


def _latency_summary(seconds: Sequence[float], limit_s: float) -> dict | None:
    if not seconds:
        return None
    p50, p95 = np.percentile(seconds, [50, 95])
    return {
        "p50": float(p50),
        "p95": float(p95),
        "max": max(seconds),
        "over_serving_timeout": sum(value > limit_s for value in seconds),
    }


def _report(
    golden: GoldenSet, chunks: Sequence[Chunk], name: str, search: Search, parameters: dict
) -> dict:
    article_by_provision = validate_labels(golden, chunks)
    question_rows: list[dict] = []
    scored = []
    by_suite: dict[str, list[RetrievalScores]] = {}
    latencies: list[float] = []
    rerank_latencies: list[float] = []
    for item in golden.questions:
        try:
            ranked, top_scores, stages = search(item.question)
        except DegradedRetrievalError as exc:
            raise DegradedRetrievalError(f"{name} retrieval degraded on {item.id}: {exc}") from None
        rerank_seconds = stages.get("rerank")
        result = None
        if not item.should_refuse:
            gold = set(item.relevant_provisions)
            result = score_ranking(gold, ranked, article_by_provision, chunks)
            scored.append(result)
            by_suite.setdefault(item.suite, []).append(result)
            latencies.append(sum(stages.values()) * 1000)
            if rerank_seconds is not None:
                rerank_latencies.append(rerank_seconds)
        question_rows.append(
            {
                "id": item.id,
                "suite": item.suite,
                "question": item.question,
                "gold_provisions": list(item.relevant_provisions),
                "top_chunk_ids": [chunk.id for chunk in ranked],
                "top_refs": [chunk.ref for chunk in ranked],
                "top_scores": top_scores,
                "stage_seconds": stages,
                "rerank_seconds": rerank_seconds,
                "scores": result.as_dict() if result else None,
            }
        )
    if not scored:
        raise DatasetError("retrieval evaluation requires at least one in-scope question")
    return {
        "retriever": name,
        "score_kind": _SCORES[name][1],
        "index_version": parameters["index_version"],
        "dataset_version": golden.version,
        "config_sha256": parameters["config_sha256"],
        "parameters": parameters,
        "n_total": len(golden.questions),
        "n_questions": len(scored),
        # Latency summaries cover the scored questions; rows record every question.
        "mean_retrieval_ms": sum(latencies) / len(latencies),
        "rerank_latency_s": _latency_summary(
            rerank_latencies, parameters["serving_rerank_timeout_s"]
        ),
        "summary": average_scores(scored).as_dict(),
        # The same macro averages per suite; a suite without scored questions has none.
        "suite_summary": {
            suite: average_scores(results).as_dict() for suite, results in by_suite.items()
        },
        "questions": question_rows,
    }


def _validate_embeddings(matrix: np.ndarray, n_chunks: int) -> np.ndarray:
    vectors = np.asarray(matrix, dtype=np.float32)
    if vectors.shape != (n_chunks, EMBEDDING_DIM) or not np.isfinite(vectors).all():
        raise ValueError(f"invalid embedding matrix shape or values: {vectors.shape}")
    return vectors


def _cache_path(cache_dir: Path, index_version: str) -> Path:
    if not index_version or Path(index_version).name != index_version:
        raise ValueError("index_version must be a file-safe name")
    return cache_dir / f"{index_version}.npy"


def embed_chunks(chunks: Sequence[Chunk], embedder: Embedder) -> np.ndarray:
    return _validate_embeddings(
        embedder.embed_documents([chunk.embedding_text() for chunk in chunks]), len(chunks)
    )


def store_embeddings(matrix: np.ndarray, cache_dir: Path, index_version: str) -> None:
    """Write the document vectors of this index version to the local cache."""
    path = _cache_path(cache_dir, index_version)
    cache_dir.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".npy.part")
    with partial.open("wb") as file:
        np.save(file, matrix, allow_pickle=False)
    partial.replace(path)


def cached_embeddings(
    chunks: Sequence[Chunk], embedder: Embedder, cache_dir: Path, index_version: str
) -> np.ndarray:
    """Reuse document vectors only for the exact corpus, chunk output and model version."""
    path = _cache_path(cache_dir, index_version)
    if path.exists():
        try:
            return _validate_embeddings(np.load(path, allow_pickle=False), len(chunks))
        except (OSError, ValueError):
            pass  # a truncated or incompatible cache is regenerated
    matrix = embed_chunks(chunks, embedder)
    store_embeddings(matrix, cache_dir, index_version)
    return matrix


class _ExactDense:
    """Exact cosine search for offline comparison over the small pinned corpus."""

    def __init__(self, chunks: Sequence[Chunk], embeddings: np.ndarray, version: str):
        self._chunks = chunks
        self._vectors = _validate_embeddings(embeddings, len(chunks))
        self._version = version

    def dense_search(
        self, version: str, query: np.ndarray, k: int, timeout_ms: int = 1000
    ) -> list[tuple[str, float]]:
        if version != self._version:
            raise ValueError(f"wrong index version {version!r}")
        scores = self._vectors @ np.asarray(query, dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self._chunks[i].id, float(scores[i])) for i in order]


def in_memory_retriever(
    chunks: Sequence[Chunk],
    *,
    index_version: str,
    config: RetrievalConfig,
    embeddings: np.ndarray | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    executor: ThreadPoolExecutor | None = None,
) -> HybridRetriever:
    """The serving HybridRetriever over pinned chunks, without Postgres: BM25 built from the
    chunks, and exact cosine search over `embeddings` (unless only BM25 is used)."""
    by_id = {chunk.id: chunk for chunk in chunks}
    if len(by_id) != len(chunks):
        raise ValueError("chunk ids must be unique")
    bm25 = BM25Index.build(
        [(chunk.id, bm25_tokens(chunk)) for chunk in chunks],
        k1=config.bm25_k1,
        b=config.bm25_b,
    )
    model = embedder.model if embedder is not None else ""
    version = IndexVersion(index_version, datetime.now(UTC), "", {}, model, len(chunks), True)
    loaded = LoadedIndex(version, by_id, bm25)
    # BM25 mode never embeds the query or calls dense search.
    dense = _ExactDense(chunks, embeddings, index_version) if embeddings is not None else None
    return HybridRetriever(
        lambda: loaded, dense, embedder, config, reranker=reranker, executor=executor
    )


def run_in_memory(
    golden: GoldenSet,
    chunks: Sequence[Chunk],
    *,
    index_version: str,
    config: RetrievalConfig,
    mode: Ablation,
    config_path: Path | None = None,
    embeddings: np.ndarray | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    rerank_timeout_s: float | None = None,
    embeddings_source: str | dict = "online",
) -> dict:
    """Evaluate one retriever through the serving HybridRetriever over pinned chunks.

    `config` is the retrieval configuration; `config_path`, the file it was loaded from, is
    only recorded. BM25 needs no embedder; dense search is exact cosine over `embeddings`. A
    run keeps the top max(CUTOFFS) chunks, and the reranker reranks within
    `rerank_timeout_s` (default: the config's serving timeout). The report records the
    effective parameters next to the serving rerank timeout; the reranker's variant, maximum
    input length and batch size come from the reranker when it exposes them, else from
    `config`. `embeddings_source` names where the vectors came from (`online`, or an
    embeddings cache with the SHA-256 of its files); a BM25 run records `none`.
    """
    if mode not in _SCORES:
        raise ValueError(f"unknown retrieval ablation {mode!r}")
    if mode != "bm25" and (embeddings is None or embedder is None):
        raise ValueError(f"{mode} requires document embeddings and an embedder")
    if mode == "hybrid-minilm" and reranker is None:
        raise ValueError("hybrid-minilm requires a reranker")
    reranked = mode == "hybrid-minilm"
    timeouts = config.timeouts
    if rerank_timeout_s is not None:
        timeouts = replace(timeouts, rerank_s=rerank_timeout_s)
    eval_config = replace(
        config,
        context_k=max(CUTOFFS),
        reranker=reranker.name if reranked and reranker else config.reranker,
        timeouts=timeouts,
    )
    parameters = {
        "index_version": index_version,
        "n_chunks": len(chunks),
        "dataset_version": golden.version,
        "suites": list(golden.suites),
        "retrieval_config": config_path.as_posix() if config_path is not None else None,
        "bm25_k1": eval_config.bm25_k1,
        "bm25_b": eval_config.bm25_b,
        "bm25_top_k": eval_config.bm25_top_k,
        "dense_top_k": eval_config.dense_top_k,
        "rrf_k": eval_config.rrf_k,
        "pool_size": eval_config.pool_size,
        "context_k": eval_config.context_k,
        "reranker": eval_config.reranker if reranked else "none",
        "rerank_variant": (
            getattr(reranker, "variant", eval_config.rerank_variant) if reranked else None
        ),
        "rerank_max_length": (
            getattr(reranker, "max_length", eval_config.rerank_max_length) if reranked else None
        ),
        "rerank_batch_size": (
            getattr(reranker, "batch_size", eval_config.rerank_batch_size) if reranked else None
        ),
        "rerank_timeout_s": eval_config.timeouts.rerank_s if reranked else None,
        "serving_rerank_timeout_s": config.timeouts.rerank_s,
        # Of `config` as given; the evaluation overrides (context k, reranker and rerank
        # timeout) are recorded above.
        "config_sha256": config_sha256(config),
        "embeddings": "none" if mode == "bm25" else embeddings_source,
    }
    score_field = _SCORES[mode][0]
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="eval-rerank") as executor:
        retriever = in_memory_retriever(
            chunks,
            index_version=index_version,
            config=eval_config,
            embeddings=embeddings,
            embedder=embedder,
            reranker=reranker,
            executor=executor,
        )

        def search(question: str) -> tuple[list[Chunk], list[float], dict[str, float]]:
            result = retriever.retrieve(
                question, mode="hybrid" if reranked else mode, rerank=reranked
            )
            if result.degraded:
                raise DegradedRetrievalError(", ".join(result.degraded))
            return (
                [item.chunk for item in result.candidates],
                [getattr(item, score_field) for item in result.candidates],
                result.stage_seconds,
            )

        return _report(golden, chunks, mode, search, parameters)
