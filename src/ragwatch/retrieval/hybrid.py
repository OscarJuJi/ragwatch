"""Hybrid retrieval: BM25 and dense search fused with RRF, then an optional cross-encoder."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
from opentelemetry import trace

from ragwatch.corpus.chunk import Chunk
from ragwatch.faults import NO_FAULTS, StageFaults
from ragwatch.index.embed import Embedder, EmbeddingError
from ragwatch.index.loaded import LoadedIndex
from ragwatch.index.tokenize import tokenize
from ragwatch.observability.tracing import (
    bind_context,
    error_text,
    note_degradation,
    record_error,
    retrieval_span,
    stage_span,
)
from ragwatch.retrieval.config import RetrievalConfig
from ragwatch.retrieval.fusion import reciprocal_rank_fusion
from ragwatch.retrieval.rerank import Reranker

log = logging.getLogger(__name__)

Mode = Literal["hybrid", "bm25", "dense"]


class DenseSearcher(Protocol):
    def dense_search(
        self, version: str, query: np.ndarray, k: int, timeout_ms: int = 1000
    ) -> list[tuple[str, float]]: ...


@dataclass
class Candidate:
    chunk: Chunk
    fused_score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    dense_score: float | None = None
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    candidates: list[Candidate]  # final context order, at most context_k
    pool: list[Candidate]  # fused pool before reranking
    degraded: list[str]
    stage_seconds: dict[str, float]
    query_embedding: np.ndarray | None
    index_version: str
    # The best score of each retriever that ran ("bm25", "dense", "rerank"), taken from its
    # full ranking: the chunk behind it may not survive fusion or the context cut.
    top_scores: dict[str, float] = field(default_factory=dict)


def _best(hits: list[tuple[str, float]]) -> float:
    return max(score for _, score in hits)


class HybridRetriever:
    def __init__(
        self,
        index_provider: Callable[[], LoadedIndex],
        dense: DenseSearcher,
        embedder: Embedder,
        config: RetrievalConfig,
        reranker: Reranker | None = None,
        executor: ThreadPoolExecutor | None = None,
        *,
        tracer: trace.Tracer | None = None,
        capture_content: bool = False,
        faults: StageFaults | None = None,
    ) -> None:
        self._index_provider = index_provider
        self._dense = dense
        self._embedder = embedder
        self._config = config
        self._reranker = reranker
        self._executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix="rerank")
        # One span per stage (embed_query, dense_search, bm25_search, fuse, rerank), children
        # of the span current when retrieve() is called; capture_content lets their errors
        # keep their messages.
        self._tracer = tracer if tracer is not None else trace.NoOpTracer()
        self._capture = capture_content
        # Delays injected for a drill, each at the start of its stage's span (ragwatch.faults).
        self._faults = faults if faults is not None else NO_FAULTS

    def retrieve(
        self, question: str, *, mode: Mode = "hybrid", rerank: bool = True
    ) -> RetrievalResult:
        index = self._index_provider()
        version = index.version.version
        stages: dict[str, float] = {}
        degraded: list[str] = []
        top_scores: dict[str, float] = {}
        query_vector: np.ndarray | None = None
        dense_hits: list[tuple[str, float]] = []
        bm25_hits: list[tuple[str, float]] = []

        if mode in ("hybrid", "dense"):
            started = time.perf_counter()
            with stage_span(self._tracer, "embed_query", capture_content=self._capture) as span:
                self._faults.delay("embed_query", span)
                try:
                    query_vector = self._embedder.embed_query(question)
                except EmbeddingError as exc:
                    log.warning("query embedding failed: %s", self._error_text(exc))
                    degraded.append("dense_skipped")
                    record_error(span, exc, capture_content=self._capture)
                    note_degradation(span, "dense_skipped")
            stages["embed_query"] = time.perf_counter() - started
            if query_vector is not None:
                started = time.perf_counter()
                k = self._config.dense_top_k
                dense_span = retrieval_span(
                    self._tracer, "dense_search", "dense", k, version, capture_content=self._capture
                )
                with dense_span as span:
                    self._faults.delay("dense_search", span)
                    try:
                        dense_hits = self._dense.dense_search(
                            version,
                            query_vector,
                            k,
                            timeout_ms=int(self._config.timeouts.dense_s * 1000),
                        )
                    except Exception as exc:
                        log.warning("dense search failed: %s", self._error_text(exc))
                        degraded.append("dense_skipped")
                        record_error(span, exc, capture_content=self._capture)
                        note_degradation(span, "dense_skipped")
                    if dense_hits:
                        span.set_attribute("ragwatch.top_score", _best(dense_hits))
                stages["dense_search"] = time.perf_counter() - started

        if mode in ("hybrid", "bm25"):
            started = time.perf_counter()
            k = self._config.bm25_top_k
            bm25_span = retrieval_span(
                self._tracer, "bm25_search", "bm25", k, version, capture_content=self._capture
            )
            with bm25_span as span:
                self._faults.delay("bm25_search", span)
                bm25_hits = index.bm25.search(tokenize(question), k)
                if bm25_hits:
                    span.set_attribute("ragwatch.top_score", _best(bm25_hits))
            stages["bm25_search"] = time.perf_counter() - started

        for retriever, hits in (("bm25", bm25_hits), ("dense", dense_hits)):
            if hits:
                top_scores[retriever] = _best(hits)

        started = time.perf_counter()
        with stage_span(
            self._tracer,
            "fuse",
            {"ragwatch.k": self._config.pool_size},
            capture_content=self._capture,
        ) as span:
            self._faults.delay("fuse", span)
            pool = self._fuse(index, bm25_hits, dense_hits)
        stages["fuse"] = time.perf_counter() - started

        final = pool
        if rerank and pool and self._config.reranker != "none":
            if self._reranker is None:
                degraded.append("rerank_unavailable")
                note_degradation(trace.get_current_span(), "rerank_unavailable")
            else:
                started = time.perf_counter()
                k = self._config.context_k
                rerank_span = retrieval_span(
                    self._tracer, "rerank", "rerank", k, version, capture_content=self._capture
                )
                with rerank_span as span:
                    self._faults.delay("rerank", span)
                    final = self._rerank(question, pool, degraded, top_scores, span)
                stages["rerank"] = time.perf_counter() - started

        return RetrievalResult(
            candidates=final[: self._config.context_k],
            pool=pool,
            degraded=degraded,
            stage_seconds=stages,
            query_embedding=query_vector,
            index_version=version,
            top_scores=top_scores,
        )

    def _error_text(self, exc: BaseException) -> str:
        """An error for a log line: its full text only with content capture (error_text)."""
        return error_text(exc, capture_content=self._capture)

    def _fuse(
        self,
        index: LoadedIndex,
        bm25_hits: list[tuple[str, float]],
        dense_hits: list[tuple[str, float]],
    ) -> list[Candidate]:
        """The fused pool: RRF over the rankings that ran, cut to the pool size."""
        bm25_by_id = {cid: (rank, score) for rank, (cid, score) in enumerate(bm25_hits, start=1)}
        dense_by_id = {cid: (rank, score) for rank, (cid, score) in enumerate(dense_hits, start=1)}
        rankings = [r for r in ([c for c, _ in bm25_hits], [c for c, _ in dense_hits]) if r]
        pool: list[Candidate] = []
        fused = reciprocal_rank_fusion(rankings, k=self._config.rrf_k)
        for chunk_id, score in fused[: self._config.pool_size]:
            chunk = index.chunks.get(chunk_id)
            if chunk is None:
                continue
            bm25, dense = bm25_by_id.get(chunk_id), dense_by_id.get(chunk_id)
            pool.append(
                Candidate(
                    chunk=chunk,
                    fused_score=score,
                    bm25_rank=bm25[0] if bm25 else None,
                    dense_rank=dense[0] if dense else None,
                    bm25_score=bm25[1] if bm25 else None,
                    dense_score=dense[1] if dense else None,
                )
            )
        return pool

    def _rerank(
        self,
        question: str,
        pool: list[Candidate],
        degraded: list[str],
        top_scores: dict[str, float],
        span: trace.Span,
    ) -> list[Candidate]:
        """The pool in cross-encoder order; the pool as fused if reranking fails."""
        passages = [candidate.chunk.embedding_text() for candidate in pool]
        try:
            # A pool thread does not inherit this one's context: bind it, so that the
            # scoring runs under the rerank span.
            score = bind_context(self._reranker.score)
            future = self._executor.submit(score, question, passages)
            try:
                scores = future.result(timeout=self._config.timeouts.rerank_s)
            except TimeoutError:
                # A rerank still queued behind a busy worker then never runs; one
                # already running cannot be interrupted and finishes in the background.
                future.cancel()
                raise
            for candidate, value in zip(pool, scores, strict=True):
                candidate.rerank_score = float(value)
            top_scores["rerank"] = max(c.rerank_score for c in pool)
            span.set_attribute("ragwatch.top_score", top_scores["rerank"])
            return sorted(pool, key=lambda c: c.rerank_score or 0.0, reverse=True)
        except Exception as exc:
            log.warning("reranking skipped: %s", self._error_text(exc))
            degraded.append("rerank_skipped")
            record_error(span, exc, capture_content=self._capture)
            note_degradation(span, "rerank_skipped")
            return pool
