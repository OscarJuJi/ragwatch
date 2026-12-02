"""Postgres state transitions for sampled requests and their judge results."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from psycopg import Connection
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

LostClaim = Literal["gone", "superseded"]
_CLAIM_OWNER = (
    "id = %s AND judge_status = 'claimed' AND judge_claimed_at = %s AND judge_attempts = %s"
)


@dataclass(frozen=True)
class JudgeClaim:
    id: str
    question: str
    answer: str
    citations: object
    retrieved: object
    index_version: str
    provider: str | None
    variant: str
    judge_attempts: int
    judge_claimed_at: datetime


class JudgeQueue:
    def __init__(self, pool: ConnectionPool, *, timeout_ms: int = 2000) -> None:
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("timeout_ms must be a positive integer")
        self._pool = pool
        self._timeout_ms = timeout_ms

    @contextmanager
    def _transaction(self) -> Iterator[Connection]:
        with self._pool.connection(timeout=self._timeout_ms / 1000) as conn, conn.transaction():
            conn.execute(f"SET LOCAL statement_timeout = {self._timeout_ms}")
            yield conn

    def reclaim_stale(self, *, stale_claim_s: float, max_attempts: int) -> int:
        with self._transaction() as conn:
            return conn.execute(
                """
                WITH stale AS (
                    SELECT id FROM requests
                    WHERE judge_status = 'claimed'
                      AND (judge_claimed_at IS NULL OR judge_claimed_at < now() - %s)
                    FOR NO KEY UPDATE SKIP LOCKED
                )
                UPDATE requests AS request
                SET judge_status = CASE WHEN COALESCE(judge_attempts, 0) >= %s
                                        THEN 'failed' ELSE 'pending' END
                FROM stale
                WHERE request.id = stale.id
                """,
                (timedelta(seconds=stale_claim_s), max_attempts),
            ).rowcount

    def drop_surplus(self, cap: int) -> int:
        # Rank the entire pending queue before taking row locks. Concurrent passes then skip
        # locked candidates without dropping other rows to make up the difference.
        with self._transaction() as conn:
            return conn.execute(
                """
                WITH surplus AS MATERIALIZED (
                    SELECT id FROM requests
                    WHERE judge_status = 'pending' AND NOT synthetic
                    ORDER BY ts DESC, id DESC
                    OFFSET %s
                ), victims AS (
                    SELECT request.id FROM requests AS request JOIN surplus USING (id)
                    WHERE request.judge_status = 'pending' AND NOT request.synthetic
                    FOR NO KEY UPDATE OF request SKIP LOCKED
                )
                UPDATE requests AS request SET judge_status = 'dropped'
                FROM victims WHERE request.id = victims.id
                """,
                (cap,),
            ).rowcount

    def pending_count(self) -> int:
        with self._transaction() as conn:
            return conn.execute(
                "SELECT count(*) FROM requests WHERE judge_status = 'pending' AND NOT synthetic"
            ).fetchone()[0]

    def claim(self, excluded_ids: Collection[str]) -> JudgeClaim | None:
        # Keep the last timestamp even after returning a claim to pending. Its next timestamp
        # must be newer, including when an attempt is refunded or the wall clock jumps back.
        with self._transaction() as conn:
            row = conn.execute(
                """
                WITH candidate AS (
                    SELECT id FROM requests
                    WHERE judge_status = 'pending' AND NOT synthetic AND id <> ALL(%s::text[])
                    ORDER BY ts, id
                    LIMIT 1 FOR NO KEY UPDATE SKIP LOCKED
                )
                UPDATE requests AS request
                SET judge_status = 'claimed',
                    judge_claimed_at = GREATEST(
                        clock_timestamp(), judge_claimed_at + interval '1 microsecond'
                    ),
                    judge_attempts = COALESCE(judge_attempts, 0) + 1
                FROM candidate WHERE request.id = candidate.id
                RETURNING request.id, question, answer, citations, retrieved, index_version,
                          provider, variant, judge_attempts, judge_claimed_at
                """,
                (list(excluded_ids),),
            ).fetchone()
        return JudgeClaim(*row) if row is not None else None

    def release(self, claim: JudgeClaim) -> Literal["released"] | LostClaim:
        lost = self._finish(claim, "pending", max(claim.judge_attempts - 1, 0))
        return lost or "released"

    def fail(
        self, claim: JudgeClaim, *, max_attempts: int, permanent: bool = False
    ) -> Literal["retry", "failed"] | LostClaim:
        exhausted = permanent or claim.judge_attempts >= max_attempts
        lost = self._finish(claim, "failed" if exhausted else "pending", claim.judge_attempts)
        if lost is not None:
            return lost
        return "failed" if exhausted else "retry"

    def _finish(self, claim: JudgeClaim, status: str, attempts: int) -> LostClaim | None:
        with self._transaction() as conn:
            changed = conn.execute(
                f"UPDATE requests SET judge_status = %s, judge_attempts = %s WHERE {_CLAIM_OWNER}",
                (status, attempts, claim.id, claim.judge_claimed_at, claim.judge_attempts),
            ).rowcount
            return None if changed else self._lost(conn, claim.id)

    def complete(
        self,
        claim: JudgeClaim,
        *,
        judge_model: str,
        judge_prompt_version: str,
        faithfulness: float | None,
        relevance: float,
        n_claims: int,
        n_supported: int,
        unsupported_claims: Sequence[dict[str, object]],
        raw: dict[str, object],
        duration_ms: float | None = None,
    ) -> Literal["scored"] | LostClaim:
        # The fenced update locks the parent before the result is inserted. If retention won
        # the lock, the update returns no parent and the insert has nothing to do.
        with self._transaction() as conn:
            changed, saved = conn.execute(
                f"""
                WITH completed AS (
                    UPDATE requests SET judge_status = 'done'
                    WHERE {_CLAIM_OWNER} RETURNING id
                ), inserted AS (
                    INSERT INTO judge_results (
                        request_id, judge_provider, judge_model, prompt_version, faithfulness,
                        relevance, n_claims, n_supported, unsupported_claims, raw, duration_ms
                    )
                    SELECT id, 'ollama', %s, %s, %s, %s, %s, %s, %s, %s, %s FROM completed
                    ON CONFLICT (request_id) DO NOTHING
                    RETURNING request_id
                )
                SELECT EXISTS (SELECT FROM completed), EXISTS (SELECT FROM inserted)
                """,
                (
                    claim.id,
                    claim.judge_claimed_at,
                    claim.judge_attempts,
                    judge_model,
                    judge_prompt_version,
                    faithfulness,
                    relevance,
                    n_claims,
                    n_supported,
                    Jsonb(unsupported_claims),
                    Jsonb(raw),
                    duration_ms,
                ),
            ).fetchone()
            if saved:
                return "scored"
            return "superseded" if changed else self._lost(conn, claim.id)

    @staticmethod
    def _lost(conn: Connection, request_id: str) -> LostClaim:
        # A new statement sees a concurrent purge that completed while the UPDATE waited.
        exists = conn.execute("SELECT 1 FROM requests WHERE id = %s", (request_id,)).fetchone()
        return "gone" if exists is None else "superseded"
