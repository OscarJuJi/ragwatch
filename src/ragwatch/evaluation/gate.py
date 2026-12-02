"""Compare retrieval runs against an approved baseline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


class GateError(ValueError):
    """Two retrieval reports cannot be compared safely."""


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: dict[str, float]  # absolute drops beyond the allowed threshold
    deltas: dict[str, float]  # current minus baseline
    config_changes: tuple[str, ...] = ()  # fields that differ from the baseline, as allowed

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "failures": self.failures,
            "deltas": self.deltas,
            "config_changes": list(self.config_changes),
        }


def _differs(current: dict, baseline: dict, key: str, label: str, *, allowed: bool = False) -> bool:
    """Whether the field differs; a missing field, or a difference not allowed, is an error."""
    value, expected = current.get(key), baseline.get(key)
    if not value or not expected:
        raise GateError(f"{label} is missing")
    if value != expected and not allowed:
        raise GateError(
            f"{label} differs from baseline: run {value!r:.80}, baseline {expected!r:.80}"
        )
    return value != expected


def _score(report: dict, path: tuple[str, ...]) -> float:
    try:
        value: Any = report
        for key in path:
            value = value[key]
        if isinstance(value, bool):
            raise TypeError("a boolean is not a score")
        score = float(value)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:  # Overflow: huge integer
        raise GateError(f"missing or invalid score at {'.'.join(path)}") from exc
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise GateError(f"score at {'.'.join(path)} must be between 0 and 1")
    return score


def compare_retrieval(
    current: dict,
    baseline: dict,
    *,
    max_recall_drop: float = 0.02,
    max_mrr_drop: float = 0.02,
    allow_config_change: bool = False,
    allow_retriever_change: bool = False,
) -> GateResult:
    """Fail only when article Recall@5 or MRR@10 falls beyond its allowed drop.

    Both reports must come from the same dataset and index versions. The retriever and the
    retrieval config hash must match too, unless `allow_retriever_change` or
    `allow_config_change` admits that one intentional change, which is then reviewed through
    the baseline pull request.
    """
    if not isinstance(current, dict) or not isinstance(baseline, dict):
        raise GateError("retrieval reports must be JSON objects")
    _differs(current, baseline, "dataset_version", "dataset version")
    _differs(current, baseline, "index_version", "index version")
    overrides = (
        ("retriever", "retriever", allow_retriever_change),
        ("config_sha256", "config hash", allow_config_change),
    )
    config_changes = tuple(
        key
        for key, label, allowed in overrides
        if _differs(current, baseline, key, label, allowed=allowed)
    )
    question_count = current.get("n_questions")
    baseline_count = baseline.get("n_questions")
    if type(question_count) is not int or question_count <= 0:
        raise GateError("current question count must be a positive integer")
    if type(baseline_count) is not int or baseline_count <= 0:
        raise GateError("baseline question count must be a positive integer")
    if question_count != baseline_count:
        raise GateError("question count differs from baseline")
    if max_recall_drop < 0 or max_mrr_drop < 0:
        raise GateError("allowed drops must be nonnegative")
    metrics = {
        "article_recall_at_5": (("summary", "article", "recall_at", "5"), max_recall_drop),
        "article_mrr_at_10": (("summary", "article", "mrr_at_10"), max_mrr_drop),
    }
    deltas: dict[str, float] = {}
    failures: dict[str, float] = {}
    for name, (path, allowed) in metrics.items():
        delta = _score(current, path) - _score(baseline, path)
        deltas[name] = delta
        if -delta > allowed + 1e-12:
            failures[name] = -delta
    return GateResult(not failures, failures, deltas, config_changes)


# What the gate compares, plus the MLflow run that produced the scores.
BASELINE_FIELDS = (
    "retriever",
    "dataset_version",
    "index_version",
    "config_sha256",
    "n_questions",
    "summary",
)


def baseline_from_report(report: dict) -> dict:
    """The approved-baseline view of a single-retriever report that was logged to MLflow."""
    if not isinstance(report, dict) or "runs" in report:
        raise GateError("a baseline comes from a single-retriever report, not an ablation report")
    mlflow = report.get("mlflow")
    if not isinstance(mlflow, dict) or not mlflow.get("run_id") or not mlflow.get("url"):
        raise GateError("the report has no MLflow run; rerun `eval run` with --mlflow-url")
    baseline = {key: report.get(key) for key in BASELINE_FIELDS}
    baseline["mlflow"] = {"run_id": mlflow["run_id"], "url": mlflow["url"]}
    compare_retrieval(baseline, baseline)  # the gate must accept it
    return baseline
