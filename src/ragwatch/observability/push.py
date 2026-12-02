"""Results of the batch commands, pushed to the Prometheus Pushgateway (design §7.1).

`ragwatch index build`, `eval run` and `eval answers` each push one group per run, so that their
latest results sit next to the API's metrics in Prometheus and Grafana. Each group is built in
its own CollectorRegistry and sent with a PUT, which replaces the whole group: a group always
holds one run, never a mix of two. The one exception is a failed index build, sent with a POST,
which replaces only the metrics it carries: the last successful build's chunks, version and
time stay in the group next to the failure.

Labels are bounded: suite, retriever, provider and granularity names, and one set of versions
per group; never question text or question ids.

A push never fails its command. The command's own output (a report, an index) already exists
when the push starts, so a failure, building the payload included, prints one warning line.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TextIO

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway, pushadd_to_gateway
from prometheus_client.exposition import default_handler

INDEX_JOB = "ragwatch-index"
EVAL_JOB = "ragwatch-eval"
ANSWERS_JOB = "ragwatch-answers"
TIMEOUT_S = 5.0  # a local Pushgateway answers in milliseconds; a hung one must not stall the CLI

# The handler that sends a push over HTTP; a module attribute, so that tests can record instead.
HANDLER: Callable = default_handler

INDEX_METRICS = {
    "index_build_duration_seconds": "Duration of the last index build.",
    "index_build_chunks": "Chunks of the index the last successful build produced or found.",
    "index_build_success": "Whether the last index build succeeded (1) or failed (0).",
    "index_build_last_timestamp_seconds": "When the last index build finished, in Unix time.",
    "index_build_last_success_timestamp_seconds": (
        "When the last successful index build finished, in Unix time."
    ),
    "index_build_info": "Always 1: the index version of the last successful build.",
}
# Retrieval scores of the latest `eval run` of each retriever: name -> (summary key, cutoff).
RETRIEVAL_SCORES = {
    "eval_recall_at_5": ("recall_at", "5"),
    "eval_recall_at_10": ("recall_at", "10"),
    "eval_mrr_at_10": ("mrr_at_10", None),
    "eval_ndcg_at_10": ("ndcg_at_10", None),
}
EVAL_METRICS = {
    "eval_recall_at_5": "Recall@5 of the latest evaluation run, per suite and granularity.",
    "eval_recall_at_10": "Recall@10 of the latest evaluation run, per suite and granularity.",
    "eval_mrr_at_10": "MRR@10 of the latest evaluation run, per suite and granularity.",
    "eval_ndcg_at_10": "nDCG@10 of the latest evaluation run, per suite and granularity.",
    "eval_run_last_timestamp_seconds": "When the latest evaluation run finished, in Unix time.",
    "eval_run_info": "Always 1: the dataset and index versions and MLflow run of the latest run.",
}
ANSWERS_METRICS = {
    "eval_answers_citation_precision": "Citation precision of the latest answer run.",
    "eval_answers_citation_recall": "Citation recall of the latest answer run.",
    "eval_answers_citation_validity": "Share of answers whose markers all cite provided context.",
    "eval_answers_refusal_accuracy": "Share of out-of-scope questions refused.",
    "eval_answers_false_refusal_rate": "Share of in-scope questions refused.",
    "eval_answers_latency_p95_seconds": "p95 latency from question to answer.",
    "eval_answers_last_timestamp_seconds": "When the latest answer run finished, in Unix time.",
    "eval_answers_info": "Always 1: the model, retriever, index and dataset of the latest run.",
}
# Every metric a batch command pushes; the dashboards may use these names.
PUSHED_METRICS = frozenset({*INDEX_METRICS, *EVAL_METRICS, *ANSWERS_METRICS})
GRANULARITIES = ("provision", "article")


@dataclass(frozen=True)
class Push:
    """One Pushgateway group: the job, its grouping key, and its metrics. With `replace` (a PUT)
    they replace the whole group; without (a POST), only the metrics of the same names."""

    job: str
    grouping_key: Mapping[str, str]
    registry: CollectorRegistry = field(repr=False)
    replace: bool = True

    def describe(self) -> str:
        return " ".join([self.job, *(f"{key}={value}" for key, value in self.grouping_key.items())])


def _gauge(registry: CollectorRegistry, metrics: Mapping[str, str], name: str, labels=()) -> Gauge:
    return Gauge(name, metrics[name], list(labels), registry=registry)


def index_build_push(
    *,
    success: bool,
    seconds: float,
    now: float,
    version: str | None = None,
    n_chunks: int | None = None,
) -> Push:
    """The outcome of one `index build`.

    A success replaces the group. A failure knows neither its chunks nor its version, and is
    added to the group instead (a POST): its duration, outcome and time replace the last ones,
    while the last success's chunks, version and time stay.
    """
    registry = CollectorRegistry()
    _gauge(registry, INDEX_METRICS, "index_build_duration_seconds").set(seconds)
    _gauge(registry, INDEX_METRICS, "index_build_success").set(1 if success else 0)
    _gauge(registry, INDEX_METRICS, "index_build_last_timestamp_seconds").set(now)
    if success:
        _gauge(registry, INDEX_METRICS, "index_build_last_success_timestamp_seconds").set(now)
        if n_chunks is not None:
            _gauge(registry, INDEX_METRICS, "index_build_chunks").set(n_chunks)
        if version is not None:
            info = _gauge(registry, INDEX_METRICS, "index_build_info", ["index_version"])
            info.labels(version).set(1)
    return Push(INDEX_JOB, {}, registry, replace=success)


def eval_run_pushes(reports: Iterable[dict], *, now: float) -> list[Push]:
    """One group per retriever of an `eval run`, so that each retriever keeps its latest run."""
    return [_retrieval_push(report, now) for report in reports]


def _retrieval_push(report: dict, now: float) -> Push:
    retriever = report["retriever"]
    registry = CollectorRegistry()
    labels = ("suite", "retriever", "granularity")
    for name, (key, cutoff) in RETRIEVAL_SCORES.items():
        gauge = _gauge(registry, EVAL_METRICS, name, labels)
        for suite, summary in report["suite_summary"].items():
            for granularity in GRANULARITIES:
                value = summary[granularity][key]
                gauge.labels(suite, retriever, granularity).set(value[cutoff] if cutoff else value)
    stamp = _gauge(registry, EVAL_METRICS, "eval_run_last_timestamp_seconds", ["retriever"])
    stamp.labels(retriever).set(now)
    versions = {
        "retriever": retriever,
        "dataset_version": report["dataset_version"],
        "index_version": report["index_version"],
    }
    run_id = (report.get("mlflow") or {}).get("run_id")
    if run_id:  # only when the run was logged to MLflow
        versions["mlflow_run_id"] = run_id
    info = _gauge(registry, EVAL_METRICS, "eval_run_info", versions)
    info.labels(**versions).set(1)
    return Push(EVAL_JOB, {"retriever": retriever}, registry)


def answers_push(report: dict, *, now: float) -> Push:
    """The per-suite scores of one `eval answers` run, grouped by provider, so that the latest
    run of each provider is kept. Undefined values (None) have no sample."""
    provider = report["provider"]
    registry = CollectorRegistry()

    def gauge(name: str, *labels: str) -> Gauge:
        return _gauge(registry, ANSWERS_METRICS, name, ["suite", "provider", *labels])

    precision = gauge("eval_answers_citation_precision", "granularity")
    recall = gauge("eval_answers_citation_recall", "granularity")
    shares = {
        key: gauge(f"eval_answers_{key}")
        for key in ("citation_validity", "refusal_accuracy", "false_refusal_rate")
    }
    latency = gauge("eval_answers_latency_p95_seconds")
    for suite, summary in report["summary"]["suites"].items():
        for granularity in GRANULARITIES:
            for metric, key in ((precision, "citation_precision"), (recall, "citation_recall")):
                value = (summary[key] or {}).get(granularity)
                if value is not None:
                    metric.labels(suite, provider, granularity).set(value)
        for key, metric in shares.items():
            if summary[key] is not None:
                metric.labels(suite, provider).set(summary[key])
        if summary["latency_ms"] is not None:
            latency.labels(suite, provider).set(summary["latency_ms"]["p95"] / 1000)
    stamp = _gauge(registry, ANSWERS_METRICS, "eval_answers_last_timestamp_seconds", ["provider"])
    stamp.labels(provider).set(now)
    run = {
        "provider": provider,
        "model": report["model"],
        "retriever": report["retriever"],
        "index_version": report["index_version"],
        "dataset_version": report["dataset_version"],
    }
    info = _gauge(registry, ANSWERS_METRICS, "eval_answers_info", run)
    info.labels(**run).set(1)
    return Push(ANSWERS_JOB, {"provider": provider}, registry)


def push_metrics(
    url: str | None,
    build: Callable[[], Iterable[Push]],
    *,
    handler: Callable | None = None,
    stream: TextIO | None = None,
) -> None:
    """Push the groups that `build` describes to the Pushgateway at `url`, in order.

    Nothing is built or pushed without a URL. Never raises: a payload that cannot be built, or a
    push that fails, prints one warning line, and the groups after a failed one are not tried
    (the gateway is most likely down).
    """
    if not url:
        return
    stream = stream if stream is not None else sys.stderr
    gateway = url.rstrip("/")
    try:
        pushes = list(build())
    except Exception as exc:
        _warn(stream, gateway, None, exc)
        return
    for index, push in enumerate(pushes):
        send = push_to_gateway if push.replace else pushadd_to_gateway  # PUT or POST
        try:
            send(
                gateway,
                job=push.job,
                registry=push.registry,
                grouping_key=dict(push.grouping_key),
                timeout=TIMEOUT_S,
                handler=handler if handler is not None else HANDLER,
            )
        except Exception as exc:
            groups = push.describe()
            if remaining := len(pushes) - index - 1:
                groups += f" and {remaining} more group{'s' if remaining > 1 else ''}"
            _warn(stream, gateway, groups, exc)
            return


def _warn(stream: TextIO, url: str, groups: str | None, exc: Exception) -> None:
    where = f" ({groups})" if groups else ""
    message = " ".join(f"{type(exc).__name__}: {exc}".split())
    print(f"warning: metrics not pushed to the Pushgateway at {url}{where}: {message}", file=stream)
