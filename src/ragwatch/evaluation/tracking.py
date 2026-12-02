"""Log evaluation reports to MLflow: one run per retriever for retrieval, one per answer run."""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import time
from collections.abc import Callable
from typing import TextIO

from ragwatch.tracking.mlflow import MlflowClient, MlflowRun, TrackingError

EXPERIMENT = "ragwatch-retrieval"
ANSWERS_EXPERIMENT = "ragwatch-answers"
_COMMIT = re.compile(r"[0-9a-f]{40}")


def git_commit() -> str | None:
    """The checked-out commit, read without writing anything; None outside a repository or
    before the first commit."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and _COMMIT.fullmatch(commit) else None


def run_tags(release: str, commit: str | None) -> dict[str, str]:
    """`release` names the build; the commit uses MLflow's standard source tag."""
    tags = {"release": release}
    if commit is not None:
        tags["mlflow.source.git.commit"] = commit
    return tags


def _flatten(values: dict, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in values.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def report_params(report: dict, embedding_model: str) -> dict[str, str]:
    """The report parameters, flattened with dotted keys, plus the retriever and the model.

    Strings are logged as they are and every other value as JSON (null, true, 1.2, a list).
    """
    params = {
        key: value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        for key, value in _flatten(report["parameters"]).items()
    }
    params["retriever"] = report["retriever"]
    params["embedding_model"] = embedding_model
    return params


def _scores(scope: str, summary: dict) -> dict[str, float]:
    metrics = {}
    for level, scores in summary.items():
        for cutoff, value in scores["recall_at"].items():
            metrics[f"{scope}.{level}.recall_at_{cutoff}"] = value
        metrics[f"{scope}.{level}.mrr_at_10"] = scores["mrr_at_10"]
        metrics[f"{scope}.{level}.ndcg_at_10"] = scores["ndcg_at_10"]
    return metrics


def report_metrics(report: dict) -> dict[str, float]:
    """Every summary metric, combined and per suite (e.g. `combined.article.recall_at_5`,
    `curated.provision.mrr_at_10`), the mean retrieval time and the rerank latency."""
    metrics = _scores("combined", report["summary"])
    for suite, summary in report["suite_summary"].items():
        metrics.update(_scores(suite, summary))
    metrics["mean_retrieval_ms"] = report["mean_retrieval_ms"]
    for key, value in (report.get("rerank_latency_s") or {}).items():
        metrics[f"rerank_latency_s.{key}"] = value
    return metrics


def answer_report_metrics(report: dict) -> dict[str, float]:
    """Every number in an answer report's summaries, named by scope (a suite, `in_scope` or
    `total`) and dotted path, e.g. `curated.citation_precision.provision` or
    `total.latency_ms.p95`. Undefined values (null) are left out."""
    summary = report["summary"]
    scopes = [*summary["suites"].items(), ("in_scope", summary["in_scope"])]
    metrics = {}
    for scope, values in [*scopes, ("total", summary["total"])]:
        for key, value in _flatten(values or {}).items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                metrics[f"{scope}.{key}"] = value
    return metrics


def log_report(
    client: MlflowClient,
    run: MlflowRun,
    report: dict,
    *,
    embedding_model: str,
    end_ms: int,
    metrics: Callable[[dict], dict[str, float]] = report_metrics,
) -> None:
    """Log one report into its run and mark it FINISHED: params, the `metrics` of the report,
    the report JSON and a per-question JSONL. On any failure the run is marked FAILED, as far as
    the server allows, and the error is raised."""
    params, values = report_params(report, embedding_model), metrics(report)
    report_json = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    questions = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in report["questions"]
    )
    try:
        client.log_batch(run.run_id, params=params, metrics=values, timestamp_ms=end_ms)
        client.log_artifact(run, "report.json", report_json.encode("utf-8"))
        client.log_artifact(run, "questions.jsonl", questions.encode("utf-8"))
        client.terminate_run(run.run_id, "FINISHED", end_time_ms=end_ms)
    except TrackingError:
        with contextlib.suppress(TrackingError):
            client.terminate_run(run.run_id, "FAILED", end_time_ms=end_ms)
        raise


def _now_ms() -> int:
    return int(time.time() * 1000)


class EvaluationRuns:
    """The MLflow runs of one evaluation command: one per retriever for `eval run`, the answer
    run of `eval answers` (experiment `ANSWERS_EXPERIMENT`, metrics `answer_report_metrics`).

    Each run is created just before its evaluation, and logged once the report is written. A
    tracking failure stops further tracking but not the evaluation; `log` then raises it, so
    that the report is never lost. An evaluation failure marks every open run FAILED.
    """

    def __init__(
        self,
        client: MlflowClient,
        *,
        release: str,
        embedding_model: str,
        experiment: str = EXPERIMENT,
        metrics: Callable[[dict], dict[str, float]] = report_metrics,
    ) -> None:
        self.client = client
        self._release = release
        self._embedding_model = embedding_model
        self._experiment_name = experiment
        self._metrics = metrics
        self._experiment: str | None = None
        self._tags: dict[str, str] = {}
        self._runs: list[MlflowRun] = []  # created, in evaluation order
        self._names: list[str] = []  # the name of each created run
        self._closed = 0  # runs at the front of _runs that are FINISHED or FAILED
        self._ends: list[int] = []  # end of each evaluation, in ms since the epoch
        self.error: TrackingError | None = None

    def start(self, name: str) -> None:
        """Create the run of the next evaluation (a retriever, or an answer run's provider);
        after a tracking failure, none is created."""
        if self.error is not None:
            return
        try:
            if self._experiment is None:
                self._experiment = self.client.get_or_create_experiment(self._experiment_name)
                self._tags = run_tags(self._release, git_commit())
            run = self.client.create_run(
                self._experiment, run_name=name, start_time_ms=_now_ms(), tags=self._tags
            )
        except TrackingError as exc:
            self.error = exc
            return
        self._runs.append(run)
        self._names.append(name)

    def evaluated(self) -> None:
        """Record that the last started evaluation finished."""
        self._ends.append(_now_ms())

    def abandon(self) -> None:
        """Mark every run not yet FINISHED or FAILED as FAILED, as far as the server allows."""
        for run in self._runs[self._closed :]:
            with contextlib.suppress(TrackingError):
                self.client.terminate_run(run.run_id, "FAILED", end_time_ms=_now_ms())
        self._closed = len(self._runs)

    def log(self, reports: list[dict], stream: TextIO) -> None:
        """Log each report into its run, record the run in the report and print its id.

        On a failure the runs not yet logged are marked FAILED, and the error names the runs
        logged so far, which the reports already record.
        """
        logged: list[str] = []
        try:
            if self.error is not None:
                raise self.error
            runs = zip(reports, self._runs, self._names, self._ends, strict=True)
            for report, run, name, end_ms in runs:
                log_report(
                    self.client,
                    run,
                    report,
                    embedding_model=self._embedding_model,
                    end_ms=end_ms,
                    metrics=self._metrics,
                )
                self._closed += 1
                url = self.client.run_url(run)
                report["mlflow"] = {"run_id": run.run_id, "url": url}
                logged.append(f"{name} {run.run_id}")
                print(f"mlflow run {name}: {run.run_id} {url}", file=stream)
        except TrackingError as exc:
            if self.error is None:
                self._closed += 1  # log_report has marked the run that failed FAILED
            self.abandon()
            raise TrackingError(
                f"MLflow tracking failed after the report was written: {exc}; "
                f"runs logged: {', '.join(logged) or 'none'}"
            ) from exc
