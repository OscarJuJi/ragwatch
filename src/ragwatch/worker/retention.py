"""The retention purge (design §6, data minimisation).

Requests older than the policy go, with their feedback and judge results: those reference the
request with ON DELETE CASCADE (schema.sql), so the purge deletes requests only. Drift reports
have their own, longer clock. The purge runs in one transaction. It locks the expiring requests
first (FOR UPDATE), then counts the feedback and judge results that reference them, then deletes.
The lock waits for the feedback inserts still open on those requests and holds back the ones that
start later (a foreign key check takes a FOR KEY SHARE lock on the request), so the rows counted
as cascaded are the rows removed. A feedback insert held back that way fails with a foreign key
violation once the purge commits.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from psycopg_pool import ConnectionPool

from ragwatch.worker.metrics import WorkerMetrics

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetentionPolicy:
    request_days: int
    drift_report_days: int


Purge = Callable[[ConnectionPool, datetime, RetentionPolicy], dict[str, int]]


def purge(pool: ConnectionPool, now: datetime, policy: RetentionPolicy) -> dict[str, int]:
    """Delete what is older than `policy` at `now`, and return the rows deleted by table.

    A row exactly at the cutoff stays: only strictly older rows go.
    """
    request_cutoff = now - timedelta(days=policy.request_days)
    drift_cutoff = now - timedelta(days=policy.drift_report_days)
    with pool.connection() as conn, conn.transaction():
        # A locking clause cannot sit next to a bare aggregate, hence the subselect.
        conn.execute(
            "SELECT count(*) FROM (SELECT 1 FROM requests WHERE ts < %s FOR UPDATE) AS expiring",
            (request_cutoff,),
        )
        feedback = conn.execute(
            "SELECT count(*) FROM feedback JOIN requests ON requests.id = feedback.request_id"
            " WHERE requests.ts < %s",
            (request_cutoff,),
        ).fetchone()
        judge_results = conn.execute(
            "SELECT count(*) FROM judge_results JOIN requests"
            " ON requests.id = judge_results.request_id WHERE requests.ts < %s",
            (request_cutoff,),
        ).fetchone()
        requests = conn.execute("DELETE FROM requests WHERE ts < %s", (request_cutoff,))
        drift_reports = conn.execute("DELETE FROM drift_reports WHERE ts < %s", (drift_cutoff,))
        counts = {
            "requests": requests.rowcount,
            "feedback": int(feedback[0]) if feedback is not None else 0,
            "judge_results": int(judge_results[0]) if judge_results is not None else 0,
            "drift_reports": drift_reports.rowcount,
        }
    return counts


class RetentionJob:
    """The daily job: purge by `policy` at the wall-clock time, count the rows in the metrics
    and log what went."""

    def __init__(
        self,
        pool: ConnectionPool,
        metrics: WorkerMetrics,
        policy: RetentionPolicy,
        *,
        wall_clock: Callable[[], float] = time.time,
        purge: Purge = purge,
    ) -> None:
        self._pool = pool
        self._metrics = metrics
        self.policy = policy
        self._wall_clock = wall_clock
        self._purge = purge

    def __call__(self) -> None:
        now = datetime.fromtimestamp(self._wall_clock(), UTC)
        purged = self._purge(self._pool, now, self.policy)
        for table, rows in purged.items():
            self._metrics.record_purged(table, rows)
        log.info(
            "retention purged %d requests, %d feedback, %d judge results and %d drift reports",
            purged["requests"],
            purged["feedback"],
            purged["judge_results"],
            purged["drift_reports"],
        )
