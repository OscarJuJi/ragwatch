"""Postgres/pgvector persistence for index versions and chunks."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from psycopg import Connection
from psycopg.errors import QueryCanceled
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from ragwatch import db
from ragwatch.corpus.chunk import Chunk

_CHUNK_COLUMNS = (
    "id, act, kind, ref, article, provisions, ref_tokens, breadcrumb, text, n_tokens, url, position"
)
_VERSION_COLUMNS = (
    "version, created_at, manifest_sha, chunker_config, embed_model, n_chunks, is_active"
)


@dataclass(frozen=True)
class IndexVersion:
    version: str
    created_at: datetime
    manifest_sha: str
    chunker_config: dict
    embed_model: str
    n_chunks: int
    is_active: bool


class IndexStore:
    def __init__(
        self, pool: ConnectionPool, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._pool = pool
        self._clock = clock

    def ping(self) -> bool:
        return db.ping(self._pool, 2.0)

    def has_version(self, version: str) -> bool:
        with self._pool.connection() as conn:
            query = "SELECT 1 FROM index_versions WHERE version = %s"
            return conn.execute(query, (version,)).fetchone() is not None

    def create_version(
        self,
        version: str,
        *,
        manifest_sha: str,
        chunker_config: dict,
        embed_model: str,
        chunks: Sequence[Chunk],
        embeddings: np.ndarray,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings differ in length")
        rows = [
            (
                version,
                c.id,
                c.act,
                c.kind,
                c.ref,
                c.article,
                list(c.provisions),
                list(c.ref_tokens),
                c.breadcrumb,
                c.text,
                c.n_tokens,
                c.url,
                c.position,
                np.asarray(embeddings[i], dtype=np.float32),
            )
            for i, c in enumerate(chunks)
        ]
        placeholders = ", ".join(["%s"] * 14)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO index_versions (version, manifest_sha, chunker_config, embed_model,"
                " n_chunks) VALUES (%s, %s, %s, %s, %s)",
                (version, manifest_sha, Jsonb(chunker_config), embed_model, len(chunks)),
            )
            with conn.cursor() as cursor:
                cursor.executemany(
                    f"INSERT INTO chunks (index_version, {_CHUNK_COLUMNS}, embedding)"
                    f" VALUES ({placeholders})",
                    rows,
                )

    def delete_version(self, version: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM index_versions WHERE version = %s", (version,))

    def delete_inactive_version(self, version: str) -> bool:
        with self._pool.connection() as conn:
            return bool(
                conn.execute(
                    "DELETE FROM index_versions WHERE version = %s AND NOT is_active "
                    "RETURNING version",
                    (version,),
                ).fetchone()
            )

    def activate(self, version: str) -> None:
        with self._pool.connection() as conn, conn.transaction():
            if not conn.execute(
                "SELECT 1 FROM index_versions WHERE version = %s FOR UPDATE", (version,)
            ).fetchone():
                raise KeyError(f"unknown index version {version!r}")
            conn.execute("UPDATE index_versions SET is_active = FALSE WHERE is_active")
            conn.execute(
                "UPDATE index_versions SET is_active = TRUE WHERE version = %s", (version,)
            )

    def list_versions(self) -> list[IndexVersion]:
        with self._pool.connection() as conn:
            rows = conn.execute(
                f"SELECT {_VERSION_COLUMNS} FROM index_versions ORDER BY created_at DESC"
            ).fetchall()
        return [IndexVersion(*row) for row in rows]

    @contextmanager
    def _read_connection(self, timeout_ms: int | None) -> Iterator[Connection]:
        wait_s = timeout_ms / 1000 if timeout_ms is not None else None
        with self._pool.connection(timeout=wait_s) as conn:
            if timeout_ms is not None:
                conn.execute(f"SET LOCAL statement_timeout = {max(1, int(timeout_ms))}")
            yield conn

    def active_version(self, *, timeout_ms: int | None = None) -> IndexVersion | None:
        with self._read_connection(timeout_ms) as conn:
            row = conn.execute(
                f"SELECT {_VERSION_COLUMNS} FROM index_versions WHERE is_active"
            ).fetchone()
        return IndexVersion(*row) if row else None

    def load_chunks(self, version: str, *, timeout_ms: int | None = None) -> list[Chunk]:
        with self._read_connection(timeout_ms) as conn:
            rows = conn.execute(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE index_version = %s ORDER BY position",
                (version,),
            ).fetchall()
        return [
            Chunk(
                id=r[0],
                act=r[1],
                kind=r[2],
                ref=r[3],
                article=r[4],
                provisions=tuple(r[5]),
                ref_tokens=tuple(r[6]),
                breadcrumb=r[7],
                text=r[8],
                n_tokens=r[9],
                url=r[10],
                position=r[11],
            )
            for r in rows
        ]

    def dense_search(
        self, version: str, query: np.ndarray, k: int, timeout_ms: int = 1000
    ) -> list[tuple[str, float]]:
        """Cosine similarity search restricted to one index version.

        The wait for a connection and the query share the timeout_ms budget: with
        Postgres down or the pool saturated, retrieval must degrade to BM25 in time
        instead of stalling in the pool.
        """
        vector = np.asarray(query, dtype=np.float32)
        wait_s = max(0.1, timeout_ms / 1000)
        started = self._clock()
        with self._pool.connection(timeout=wait_s) as conn:
            remaining_ms = timeout_ms - (self._clock() - started) * 1000
            if remaining_ms <= 0:
                # What a query that outlives its statement timeout raises.
                raise QueryCanceled(
                    f"the {timeout_ms} ms dense search budget ran out waiting for a connection"
                )
            with conn.transaction():
                conn.execute(f"SET LOCAL statement_timeout = {max(1, int(remaining_ms))}")
                conn.execute("SET LOCAL hnsw.ef_search = 100")
                # Keep scanning the HNSW graph until LIMIT rows pass the version filter.
                conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
                rows = conn.execute(
                    "SELECT id, 1 - (embedding <=> %s) AS score FROM chunks"
                    " WHERE index_version = %s ORDER BY embedding <=> %s LIMIT %s",
                    (vector, version, vector, k),
                ).fetchall()
        return [(row[0], float(row[1])) for row in rows]
