"""Prometheus metrics of the worker (design §7.1, §9), in a registry of their own.

Like the API's, they are bounded in their labels (a job's name and outcome, a table, a drop
reason; anything unexpected is "other"). Counters start at zero so the first increment shows
in rate() and alerts. Recording errors are logged without interrupting the jobs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import get_args

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.exposition import choose_encoder

from ragwatch.config import ProviderName

# Importing the API's metrics module also turns off the *_created series, process-wide.
from ragwatch.observability.metrics import bounded, guarded, trace_exemplar

JOB_OUTCOMES = ("success", "failure")
PURGED_TABLES = ("requests", "feedback", "judge_results", "drift_reports")
JUDGE_DROP_REASONS = ("backlog_full",)  # the judge drops the oldest samples past its cap (§9)
JUDGE_OUTCOMES = (
    "scored",
    "retry",
    "failed",
    "gone",
    "released",
    "superseded",
    "context_missing",
    "context_mismatch",
    "stale",
)
JUDGE_PROVIDERS = (*get_args(ProviderName), "other")
JUDGE_VARIANTS = ("stable", "canary", "other")
JUDGE_SCORE_BUCKETS = (0.0, 0.25, 0.5, 0.65, 0.8, 0.9, 1.0)
DRIFT_METHODS = ("js_topic", "ood_rate", "lang_es_share")
DRIFT_OUTCOMES = ("scored", "too_few", "no_context", "reference_unusable")

# Job runs, in seconds: from a query of a few milliseconds to a judge pass of minutes.
JOB_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600)


class WorkerMetrics:
    def __init__(self, jobs: Iterable[str], registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        r = self.registry
        self._jobs = tuple(jobs)
        self.job_runs = Counter(
            "worker_job_runs",
            "Runs of each job, by outcome (success or failure).",
            ["job", "outcome"],
            registry=r,
        )
        self.job_duration = Histogram(
            "worker_job_duration_seconds",
            "Duration of each job run, the failed ones included.",
            ["job"],
            buckets=JOB_BUCKETS,
            registry=r,
        )
        self.job_last_success = Gauge(
            "worker_job_last_success_timestamp_seconds",
            "Unix time of the job's last successful run; 0 until it has succeeded.",
            ["job"],
            registry=r,
        )
        self.worker_start = Gauge(
            "worker_start_timestamp_seconds",
            "Unix time when the worker initialized its metrics.",
            registry=r,
        )
        self.worker_start.set_to_current_time()
        self.judge_backlog = Gauge(
            "rag_judge_backlog",
            "Requests sampled for the judge that it has not claimed yet (judge_status pending).",
            registry=r,
        )
        self.judge_dropped = Counter(
            "rag_judge_dropped",
            "Sampled requests the judge dropped without judging them, by reason.",
            ["reason"],
            registry=r,
        )
        self.judge_results = Counter(
            "rag_judge_results", "Judge queue outcomes, including retries.", ["outcome"], registry=r
        )
        self.judge_score = Histogram(
            "rag_judge_score",
            "Scores by metric and the original answer's provider and release variant.",
            ["metric", "provider", "variant"],
            buckets=JUDGE_SCORE_BUCKETS,
            registry=r,
        )
        self.drift_score = Gauge(
            "rag_drift_score", "Score from the last reported window.", ["method"], registry=r
        )
        self.drift_threshold = Gauge(
            "rag_drift_threshold",
            "Threshold for the last reported window size.",
            ["method"],
            registry=r,
        )
        self.drift_passes = Counter(
            "rag_drift_passes", "Drift job passes by outcome.", ["outcome"], registry=r
        )
        self.drift_window_size = Gauge(
            "rag_drift_window_size", "Requests in the last reported window.", registry=r
        )
        self.drift_report_timestamp = Gauge(
            "rag_drift_report_timestamp_seconds",
            "Unix time of the last persisted drift report, or zero before the first.",
            registry=r,
        )
        self.retention_purged = Counter(
            "rag_retention_purged_rows",
            "Rows the retention purge deleted, by table.",
            ["table"],
            registry=r,
        )
        for job in self._jobs:
            for outcome in JOB_OUTCOMES:
                self.job_runs.labels(job, outcome)
            self.job_duration.labels(job)  # a histogram too: its first observation counts
            self.job_last_success.labels(job)
        for reason in JUDGE_DROP_REASONS:
            self.judge_dropped.labels(reason)
        for outcome in JUDGE_OUTCOMES:
            self.judge_results.labels(outcome)
        for name in ("faithfulness", "relevance"):
            for provider in JUDGE_PROVIDERS:
                for variant in JUDGE_VARIANTS:
                    self.judge_score.labels(name, provider, variant)
        for method in DRIFT_METHODS:
            self.drift_score.labels(method)
            self.drift_threshold.labels(method)
        for outcome in DRIFT_OUTCOMES:
            self.drift_passes.labels(outcome)
        for table in PURGED_TABLES:
            self.retention_purged.labels(table)

    # Recording

    @guarded
    def record_job(self, job: str, outcome: str, seconds: float, wall_ts: float) -> None:
        """One finished run, at the wall-clock time `wall_ts`. The scheduler calls it inside the
        run's span, so that the duration's exemplar is the trace of the run."""
        job = bounded(job, self._jobs)
        outcome = bounded(outcome, JOB_OUTCOMES)
        self.job_runs.labels(job, outcome).inc()
        self.job_duration.labels(job).observe(seconds, trace_exemplar())
        if outcome == "success":
            self.job_last_success.labels(job).set(wall_ts)

    @guarded
    def record_purged(self, table: str, rows: int) -> None:
        self.retention_purged.labels(bounded(table, PURGED_TABLES)).inc(rows)

    @guarded
    def record_judge_dropped(self, reason: str, count: int = 1) -> None:
        self.judge_dropped.labels(bounded(reason, JUDGE_DROP_REASONS)).inc(count)

    @guarded
    def set_judge_backlog(self, pending: int) -> None:
        self.judge_backlog.set(pending)

    @guarded
    def record_judge_result(self, outcome: str, count: int = 1) -> None:
        self.judge_results.labels(bounded(outcome, JUDGE_OUTCOMES)).inc(count)

    @guarded
    def record_judge_score(
        self,
        provider: str | None,
        variant: str | None,
        faithfulness: float | None,
        relevance: float,
    ) -> None:
        provider = bounded(provider, JUDGE_PROVIDERS)
        variant = bounded(variant, JUDGE_VARIANTS)
        for name, value in (("faithfulness", faithfulness), ("relevance", relevance)):
            if value is not None:
                self.judge_score.labels(name, provider, variant).observe(value, trace_exemplar())

    @guarded
    def record_drift_pass(self, outcome: str) -> None:
        self.drift_passes.labels(bounded(outcome, DRIFT_OUTCOMES)).inc()

    @guarded
    def set_drift_report(
        self,
        scores: Mapping[str, float],
        thresholds: Mapping[str, float],
        window_n: int,
        wall_ts: float,
    ) -> None:
        for method in DRIFT_METHODS:
            self.drift_score.labels(method).set(scores[method])
            self.drift_threshold.labels(method).set(thresholds[method])
        self.drift_window_size.set(window_n)
        self.drift_report_timestamp.set(wall_ts)

    # Exposition

    def render(self, accept: str | None) -> tuple[bytes, str]:
        """The exposition and its content type: OpenMetrics, with exemplars, when the Accept
        header asks for it (Prometheus does), else the classic text format."""
        encoder, content_type = choose_encoder(accept or "")
        return encoder(self.registry), content_type
