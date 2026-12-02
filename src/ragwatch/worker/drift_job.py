"""Score recent requests against the calibrated drift reference."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
from opentelemetry import trace
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from ragwatch.drift.reference import (
    CALIBRATE_COMMAND,
    STATISTICS,
    DriftReference,
    DriftReferenceError,
    load_reference,
    threshold_for,
)
from ragwatch.drift.window import window_stats
from ragwatch.index.embed import EmbeddingError
from ragwatch.index.store import IndexStore
from ragwatch.worker.metrics import WorkerMetrics

log = logging.getLogger(__name__)

_TIMEOUT_MS = 2000
_TIMEOUT_S = _TIMEOUT_MS / 1000
_SET_TIMEOUT = f"SET LOCAL statement_timeout = {_TIMEOUT_MS}"
_SELECT_WINDOW = """
SELECT question, query_embedding, dense_top_score
FROM requests
WHERE index_version = %s AND NOT synthetic
  AND query_embedding IS NOT NULL AND dense_top_score IS NOT NULL
  AND dense_top_score > '-Infinity'::real AND dense_top_score < 'Infinity'::real
ORDER BY ts DESC, id DESC
LIMIT %s
"""

# Lock the current index long enough to write the report. If it changed while reading or
# scoring the window, there is no row to lock and the insert has no effect.
_INSERT_REPORT = """
INSERT INTO drift_reports (
    window_n, js_topic, ood_rate, lang_es_share, thresholds, alerting, reference_version
)
SELECT %s, %s, %s, %s, %s, %s, %s
FROM index_versions WHERE version = %s AND is_active FOR SHARE
"""


class _ReferenceLoader(Protocol):
    def __call__(
        self,
        directory: Path,
        *,
        index_version: str,
        embed_model: str,
        embed_model_digest: str | None,
    ) -> DriftReference: ...


class DriftJob:
    """Score a bounded window from one index and publish only committed reports.

    Resolve provenance on each pass because the same model tag can point to a new digest.
    Provenance raises EmbeddingError if the model cannot be identified and can return None
    for hashing.
    """

    def __init__(
        self,
        *,
        pool: ConnectionPool,
        metrics: WorkerMetrics,
        store: IndexStore,
        drift_dir: Path,
        window_size: int,
        min_window: int,
        provenance: Callable[[str], str | None],
        loader: _ReferenceLoader = load_reference,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._pool = pool
        self._metrics = metrics
        self._store = store
        self._directory = drift_dir
        self._window_size = window_size
        self._min_window = min_window
        self._provenance = provenance
        self._loader = loader
        self._wall_clock = wall_clock
        self._reference: DriftReference | None = None
        self._reference_key: tuple[str, str, str | None] | None = None

    def __call__(self) -> None:
        active = self._store.active_version(timeout_ms=_TIMEOUT_MS)
        if active is None:
            self._record_outcome("no_context")
            return
        model = active.embed_model
        try:
            digest = self._provenance(model)
        except EmbeddingError as error:
            self._record_outcome("no_context", error_type=type(error).__name__)
            return
        try:
            reference = self._load_reference(active.version, model, digest)
        except DriftReferenceError as error:
            kind = type(error).__name__
            log.warning(
                "drift reference unavailable (%s); rebuild with %s", kind, CALIBRATE_COMMAND
            )
            self._record_outcome("reference_unusable", error_type=kind)
            return

        with self._pool.connection(timeout=_TIMEOUT_S) as conn, conn.transaction():
            conn.execute(_SET_TIMEOUT)
            rows = conn.execute(_SELECT_WINDOW, (active.version, self._window_size)).fetchall()
        n = len(rows)
        if n < self._min_window:
            self._record_outcome("too_few", n=n)
            return

        texts, vectors, best_sims = zip(*rows, strict=True)
        # Older pgvector adapters return NumPy arrays directly.
        embeddings = np.stack(
            [vector if isinstance(vector, np.ndarray) else vector.to_numpy() for vector in vectors]
        )
        stats = window_stats(embeddings, np.asarray(best_sims), texts, reference=reference)
        scores = {method: stats[method] for method in STATISTICS}
        thresholds = {
            method: threshold_for(reference.thresholds, n, method) for method in STATISTICS
        }
        alerting = [method for method in STATISTICS if scores[method] > thresholds[method]]
        with self._pool.connection(timeout=_TIMEOUT_S) as conn, conn.transaction():
            report = (
                n,
                scores["js_topic"],
                scores["ood_rate"],
                scores["lang_es_share"],
                Jsonb(thresholds),
                Jsonb(alerting),
                reference.reference_version,
                active.version,
            )
            conn.execute(_SET_TIMEOUT)
            saved = conn.execute(_INSERT_REPORT, report).rowcount == 1
        if not saved:
            self._record_outcome("no_context", n=n)
            return
        self._metrics.set_drift_report(scores, thresholds, n, self._wall_clock())
        self._record_outcome("scored", n=n)

    def _load_reference(self, version: str, model: str, digest: str | None) -> DriftReference:
        key = (version, model, digest)
        if self._reference is None or key != self._reference_key:
            self._reference = self._loader(
                self._directory, index_version=version, embed_model=model, embed_model_digest=digest
            )
            self._reference_key = key
        return self._reference

    def _record_outcome(
        self, outcome: str, *, n: int | None = None, error_type: str | None = None
    ) -> None:
        self._metrics.record_drift_pass(outcome)
        span = trace.get_current_span()
        span.set_attribute("ragwatch.drift.outcome", outcome)
        if n is not None:
            span.set_attribute("ragwatch.drift.window_size", n)
        if error_type is not None:
            span.set_attribute("ragwatch.drift.error_type", error_type)
        log.info("drift pass %s (window_size=%s, error_type=%s)", outcome, n, error_type)
