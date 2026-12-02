"""Render retrieval reports as a markdown ablation table, and answer reports as answer tables."""

from __future__ import annotations

from collections.abc import Callable, Iterable

COLUMNS = (
    "Retriever",
    "Curated article R@5",
    "Curated article MRR@10",
    "Synthetic article R@5",
    "Synthetic article MRR@10",
    "Combined provision R@5",
    "Rerank p95 (s)",
    "MLflow run",
)
MISSING = "—"


def _runs(reports: Iterable[dict]) -> list[dict]:
    """The single-retriever reports, taking each run of an ablation report in order."""
    runs = []
    for report in reports:
        if not isinstance(report, dict):
            raise ValueError("a run report must be a JSON object")
        runs.extend(report["runs"] if "runs" in report else [report])
    return runs


def _label(run: dict) -> str:
    parameters = run["parameters"]
    if parameters.get("reranker", "none") == "none":
        return run["retriever"]
    return (
        f"{run['retriever']} ({parameters['rerank_variant']}, max_length "
        f"{parameters['rerank_max_length']}, pool {parameters['pool_size']})"
    )


def _suite_cells(run: dict, suite: str) -> list[str]:
    summary = run.get("suite_summary", {}).get(suite)
    if summary is None:
        if suite in run["parameters"]["suites"]:
            raise ValueError(f"malformed run report: suite {suite} was run but has no summary")
        return [MISSING, MISSING]  # the run did not include this suite
    article = summary["article"]
    return [f"{article['recall_at']['5']:.4f}", f"{article['mrr_at_10']:.4f}"]


def _row(run: dict) -> list[str]:
    latency = run.get("rerank_latency_s")
    mlflow = run.get("mlflow")
    return [
        _label(run),
        *_suite_cells(run, "curated"),
        *_suite_cells(run, "synthetic"),
        f"{run['summary']['provision']['recall_at']['5']:.4f}",
        f"{latency['p95']:.3f}" if latency else MISSING,
        f"`{mlflow['run_id']}`" if mlflow else MISSING,
    ]


def _rate(value: float | None) -> str:
    return MISSING if value is None else f"{value:.3f}"


def _count(value: int | None) -> str:
    return MISSING if value is None else str(value)


def _seconds(latency_ms: dict | None) -> str:
    if latency_ms is None:
        return MISSING
    return " / ".join(f"{latency_ms[key] / 1000:.2f}" for key in ("p50", "p95", "max"))


def _tokens(summary: dict) -> str:
    prompt, completion = summary["prompt_tokens_mean"], summary["completion_tokens_mean"]
    return MISSING if prompt is None else f"{prompt:.0f} / {completion:.0f}"


def _degradations(counts: dict[str, int]) -> str:
    return ", ".join(f"{reason} {count}" for reason, count in counts.items()) or "none"


# One row per answer metric; each cell renders one scope's summary.
ANSWER_ROWS: tuple[tuple[str, Callable[[dict], str]], ...] = (
    ("Questions", lambda s: str(s["n_questions"])),
    ("Citation precision, provision", lambda s: _rate(s["citation_precision"]["provision"])),
    ("Citation precision, article", lambda s: _rate(s["citation_precision"]["article"])),
    ("Citation recall, provision", lambda s: _rate(s["citation_recall"]["provision"])),
    ("Citation recall, article", lambda s: _rate(s["citation_recall"]["article"])),
    ("Answers citing nothing (no precision)", lambda s: _count(s["n_precision_undefined"])),
    ("Uncited share (non-refusals)", lambda s: _rate(s["uncited_share"])),
    ("Citation validity", lambda s: _rate(s["citation_validity"])),
    ("Refusal accuracy", lambda s: _rate(s["refusal_accuracy"])),
    ("False-refusal rate", lambda s: _rate(s["false_refusal_rate"])),
    ("Not generated", lambda s: str(s["not_generated"])),
    ("Extractive fallbacks (not scored)", lambda s: str(s["n_extractive_fallback"])),
    ("Degradations", lambda s: _degradations(s["degraded"])),
    ("Latency p50 / p95 / max (s)", lambda s: _seconds(s["latency_ms"])),
    ("TTFT p50 / p95 / max (s)", lambda s: _seconds(s["ttft_ms"])),
    ("Prompt / completion tokens (mean)", _tokens),
    ("Cost per answer (USD)", lambda s: f"{s['cost_usd_per_answer']:.4f}"),
)


def _answer_provenance(report: dict) -> str:
    parameters = report["parameters"]
    settings = [
        f"{name} {parameters[name]}"
        for name in ("temperature", "max_tokens", "num_ctx")
        if parameters[name] is not None
    ]
    questions = f"{report['n_questions']} questions"
    if parameters["limit"] is not None:
        questions += f", the first {parameters['limit']} of each suite"
    embeddings = parameters["embeddings"]
    parts = [
        f"Generator `{report['model']}` through {report['provider']} ({', '.join(settings)}), "
        f"prompt `{report['prompt_version']}`",
        f"retriever {report['retriever']} (`{parameters['retrieval_config']}`, config_sha256 "
        f"`{report['config_sha256']}`)",
        f"suites {', '.join(parameters['suites'])} ({questions})",
        f"dataset version `{report['dataset_version']}`",
        f"index version `{report['index_version']}`",
        "online embeddings"
        if embeddings == "online"
        else f"embeddings from `{embeddings['cache']}`",
    ]
    if report.get("mlflow"):
        parts.append(f"MLflow run `{report['mlflow']['run_id']}`")
    return "; ".join(parts) + "."


def render_answer_table(report: dict) -> str:
    """One answer report (`eval answers`) as a table with a column per suite, for the in-scope
    questions and for all questions, then a provenance line."""
    try:
        summary = report["summary"]
        scopes = list(summary["suites"].items())
        if summary["in_scope"] is not None:
            scopes.append(("in-scope", summary["in_scope"]))
        scopes.append(("all", summary["total"]))
        rows = [[label, *(cell(values) for _, values in scopes)] for label, cell in ANSWER_ROWS]
        provenance = _answer_provenance(report)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed answer report: {exc!r}") from exc
    lines = [
        "| " + " | ".join(["Metric", *(name for name, _ in scopes)]) + " |",
        "|---|" + "---:|" * len(scopes),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    return "\n".join(lines) + "\n\n" + provenance + "\n"


def render_table(reports: Iterable[dict]) -> str:
    """The table and a provenance line; every run must share the dataset and index versions.

    Answer reports render as answer tables instead, one per report; they cannot be mixed with
    retrieval reports.
    """
    reports = list(reports)
    answers = [isinstance(report, dict) and "provider" in report for report in reports]
    if any(answers):
        if not all(answers):
            raise ValueError("retrieval and answer reports cannot share a table")
        return "\n".join(render_answer_table(report) for report in reports)
    runs = _runs(reports)
    if not runs:
        raise ValueError("no runs to tabulate")
    try:
        versions = {(run["dataset_version"], run["index_version"]) for run in runs}
        if len(versions) != 1:
            raise ValueError("the runs come from different dataset or index versions")
        rows = [_row(run) for run in runs]
        first = runs[0]
        suites = ", ".join(first["parameters"]["suites"])
        provenance = (
            f"Suites {suites} ({first['n_questions']} questions); dataset version "
            f"`{first['dataset_version']}`; index version `{first['index_version']}`."
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"malformed run report: {exc!r}") from exc
    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|---|" + "---:|" * (len(COLUMNS) - 2) + "---|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]
    return "\n".join(lines) + "\n\n" + provenance + "\n"
