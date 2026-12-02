"""Batch results pushed to the Prometheus Pushgateway: payloads, grouping keys and failures,
through a recording handler, without network."""

import io
import urllib.error

from ragwatch.observability.push import (
    ANSWERS_JOB,
    EVAL_JOB,
    INDEX_JOB,
    PUSHED_METRICS,
    TIMEOUT_S,
    answers_push,
    eval_run_pushes,
    index_build_push,
    push_metrics,
)
from tests.support.pushgateway import RecordingGateway

GATEWAY = "http://127.0.0.1:9091"
NOW = 1_760_000_000.0
QUESTION = "Which AI practices are prohibited?"


def _scores(recall_5, recall_10, mrr, ndcg):
    recall = {"1": 0.1, "3": 0.2, "5": recall_5, "10": recall_10}
    return {"recall_at": recall, "mrr_at_10": mrr, "ndcg_at_10": ndcg}


def retrieval_report(retriever, *, mlflow_run_id=None):
    report = {
        "retriever": retriever,
        "index_version": "cd8703cabd64",
        "dataset_version": "a" * 64,
        "summary": {
            "provision": _scores(0.5, 0.6, 0.4, 0.45),
            "article": _scores(0.7, 0.8, 0.6, 0.65),
        },
        "suite_summary": {
            "curated": {
                "provision": _scores(0.51, 0.61, 0.41, 0.46),
                "article": _scores(0.71, 0.81, 0.61, 0.66),
            },
            "synthetic": {
                "provision": _scores(0.52, 0.62, 0.42, 0.47),
                "article": _scores(0.72, 0.82, 0.62, 0.67),
            },
        },
        "questions": [{"id": "curated-001", "suite": "curated", "question": QUESTION}],
    }
    if mlflow_run_id is not None:
        report["mlflow"] = {"run_id": mlflow_run_id, "url": f"http://127.0.0.1:5500/#/{retriever}"}
    return report


def _answer_summary(**values):
    summary = {
        "citation_precision": {"provision": None, "article": None},
        "citation_recall": {"provision": None, "article": None},
        "citation_validity": None,
        "refusal_accuracy": None,
        "false_refusal_rate": None,
        "latency_ms": None,
    }
    summary.update(values)
    return summary


def answer_report(provider="ollama"):
    curated = _answer_summary(
        citation_precision={"provision": 0.5, "article": 0.75},
        citation_recall={"provision": 0.25, "article": 1.0},
        citation_validity=1.0,
        false_refusal_rate=0.125,
        latency_ms={"p50": 4000.0, "p95": 6500.0, "max": 7000.0},
    )
    out_of_scope = _answer_summary(
        citation_validity=1.0,
        refusal_accuracy=0.9,
        false_refusal_rate=None,
        latency_ms={"p50": 1000.0, "p95": 1500.0, "max": 2000.0},
    )
    return {
        "retriever": "hybrid-minilm",
        "provider": provider,
        "model": "qwen3:8b",
        "index_version": "cd8703cabd64",
        "dataset_version": "b" * 64,
        "summary": {
            "suites": {"curated": curated, "out_of_scope": out_of_scope},
            "in_scope": curated,
            "total": curated,
        },
        "questions": [{"id": "out-001", "question": "How do I bake sourdough bread?"}],
    }


def _push(build):
    gateway, stream = RecordingGateway(), io.StringIO()
    push_metrics(GATEWAY, build, handler=gateway, stream=stream)
    assert stream.getvalue() == ""  # no warning
    return gateway


def test_an_index_build_pushes_its_duration_chunks_outcome_and_version():
    (request,) = _push(
        lambda: [
            index_build_push(
                success=True, seconds=12.5, now=NOW, version="cd8703cabd64", n_chunks=1379
            )
        ]
    ).requests
    assert request.url == f"{GATEWAY}/metrics/job/{INDEX_JOB}"
    assert (request.method, request.timeout) == ("PUT", TIMEOUT_S)  # PUT replaces the group
    assert request.samples() == {
        ("index_build_duration_seconds", ()): 12.5,
        ("index_build_chunks", ()): 1379.0,
        ("index_build_success", ()): 1.0,
        ("index_build_last_timestamp_seconds", ()): NOW,
        ("index_build_last_success_timestamp_seconds", ()): NOW,
        ("index_build_info", (("index_version", "cd8703cabd64"),)): 1.0,
    }


def test_a_failed_index_build_adds_its_outcome_and_keeps_the_last_success():
    (request,) = _push(lambda: [index_build_push(success=False, seconds=3.0, now=NOW)]).requests
    assert request.url == f"{GATEWAY}/metrics/job/{INDEX_JOB}"
    # POST replaces only the metrics it carries, so the last successful build's chunks, version
    # and time stay in the group.
    assert request.method == "POST"
    assert request.samples() == {
        ("index_build_duration_seconds", ()): 3.0,
        ("index_build_success", ()): 0.0,
        ("index_build_last_timestamp_seconds", ()): NOW,
    }


def test_eval_run_pushes_one_group_per_retriever_so_each_keeps_its_latest_run():
    reports = [retrieval_report("bm25"), retrieval_report("hybrid-minilm", mlflow_run_id="r1")]
    gateway = _push(lambda: eval_run_pushes(reports, now=NOW))
    pushed = gateway.by_url()
    assert list(pushed) == [
        f"{GATEWAY}/metrics/job/{EVAL_JOB}/retriever/bm25",
        f"{GATEWAY}/metrics/job/{EVAL_JOB}/retriever/hybrid-minilm",
    ]
    assert {request.method for request in gateway.requests} == {"PUT"}
    samples = pushed[f"{GATEWAY}/metrics/job/{EVAL_JOB}/retriever/bm25"].samples()
    expected = {}
    for suite, offset in (("curated", 0.01), ("synthetic", 0.02)):
        for granularity, base in (("provision", 0.0), ("article", 0.2)):
            labels = (("granularity", granularity), ("retriever", "bm25"), ("suite", suite))
            expected[("eval_recall_at_5", labels)] = 0.5 + base + offset
            expected[("eval_recall_at_10", labels)] = 0.6 + base + offset
            expected[("eval_mrr_at_10", labels)] = 0.4 + base + offset
            expected[("eval_ndcg_at_10", labels)] = 0.45 + base + offset
    expected[("eval_run_last_timestamp_seconds", (("retriever", "bm25"),))] = NOW
    info = (("dataset_version", "a" * 64), ("index_version", "cd8703cabd64"), ("retriever", "bm25"))
    expected[("eval_run_info", info)] = 1.0  # no MLflow run: no run id label
    assert samples.keys() == expected.keys()
    for key, value in expected.items():
        assert samples[key] == round(value, 10), key
    tracked = pushed[f"{GATEWAY}/metrics/job/{EVAL_JOB}/retriever/hybrid-minilm"].samples()
    (info,) = [labels for name, labels in tracked if name == "eval_run_info"]
    assert dict(info) == {
        "dataset_version": "a" * 64,
        "index_version": "cd8703cabd64",
        "mlflow_run_id": "r1",
        "retriever": "hybrid-minilm",
    }


def test_eval_answers_pushes_its_scores_per_suite_and_provider():
    gateway = _push(lambda: [answers_push(answer_report("nim"), now=NOW)])
    (request,) = gateway.requests
    assert request.url == f"{GATEWAY}/metrics/job/{ANSWERS_JOB}/provider/nim"
    assert request.method == "PUT"

    def labels(suite, granularity=None):
        values = {"provider": "nim", "suite": suite}
        if granularity is not None:
            values["granularity"] = granularity
        return tuple(sorted(values.items()))

    # Undefined values (None) have no sample: out_of_scope has no precision or false refusals.
    assert request.samples() == {
        ("eval_answers_citation_precision", labels("curated", "provision")): 0.5,
        ("eval_answers_citation_precision", labels("curated", "article")): 0.75,
        ("eval_answers_citation_recall", labels("curated", "provision")): 0.25,
        ("eval_answers_citation_recall", labels("curated", "article")): 1.0,
        ("eval_answers_citation_validity", labels("curated")): 1.0,
        ("eval_answers_citation_validity", labels("out_of_scope")): 1.0,
        ("eval_answers_refusal_accuracy", labels("out_of_scope")): 0.9,
        ("eval_answers_false_refusal_rate", labels("curated")): 0.125,
        ("eval_answers_latency_p95_seconds", labels("curated")): 6.5,
        ("eval_answers_latency_p95_seconds", labels("out_of_scope")): 1.5,
        ("eval_answers_last_timestamp_seconds", (("provider", "nim"),)): NOW,
        (
            "eval_answers_info",
            (
                ("dataset_version", "b" * 64),
                ("index_version", "cd8703cabd64"),
                ("model", "qwen3:8b"),
                ("provider", "nim"),
                ("retriever", "hybrid-minilm"),
            ),
        ): 1.0,
    }


def test_pushed_labels_are_bounded_with_no_question_text_or_ids():
    gateway = _push(
        lambda: [
            index_build_push(success=True, seconds=1.0, now=NOW, version="v1", n_chunks=3),
            *eval_run_pushes([retrieval_report("hybrid", mlflow_run_id="r9")], now=NOW),
            answers_push(answer_report(), now=NOW),
        ]
    )
    allowed = {
        "suite",
        "retriever",
        "granularity",
        "provider",
        "model",
        "index_version",
        "dataset_version",
        "mlflow_run_id",
    }
    for request in gateway.requests:
        text = request.data.decode("utf-8")
        for forbidden in (QUESTION, "curated-001", "out-001", "sourdough"):
            assert forbidden not in text
        for _, labels in request.samples():
            assert {name for name, _ in labels} <= allowed


def test_every_pushed_metric_is_declared_and_every_declared_metric_is_pushed():
    gateway = _push(
        lambda: [
            index_build_push(success=True, seconds=1.0, now=NOW, version="v1", n_chunks=3),
            *eval_run_pushes([retrieval_report("bm25", mlflow_run_id="r1")], now=NOW),
            answers_push(answer_report(), now=NOW),
        ]
    )
    pushed = set().union(*(request.names() for request in gateway.requests))
    assert pushed == PUSHED_METRICS  # the dashboards may use exactly these names


def test_a_push_failure_prints_one_warning_line_and_skips_the_remaining_groups():
    error = urllib.error.URLError("[WinError 10061] No connection could be made")
    gateway, stream = RecordingGateway(error=error), io.StringIO()
    reports = [retrieval_report(name) for name in ("bm25", "dense", "hybrid")]
    push_metrics(GATEWAY, lambda: eval_run_pushes(reports, now=NOW), handler=gateway, stream=stream)
    assert gateway.attempts == 1  # the gateway is down: the other two groups are not tried
    (line,) = stream.getvalue().splitlines()
    assert line.startswith(f"warning: metrics not pushed to the Pushgateway at {GATEWAY} ")
    assert "ragwatch-eval retriever=bm25 and 2 more groups" in line
    assert line.endswith("URLError: <urlopen error [WinError 10061] No connection could be made>")


def test_a_payload_that_cannot_be_built_only_warns_too():
    def broken():
        raise KeyError("suite_summary")

    gateway, stream = RecordingGateway(), io.StringIO()
    push_metrics(GATEWAY, broken, handler=gateway, stream=stream)  # does not raise
    assert gateway.attempts == 0
    (line,) = stream.getvalue().splitlines()
    assert line == (
        f"warning: metrics not pushed to the Pushgateway at {GATEWAY}: KeyError: 'suite_summary'"
    )


def test_nothing_is_pushed_or_built_without_a_url():
    def never():
        raise AssertionError("the payload is not built without a URL")

    for url in (None, ""):
        gateway, stream = RecordingGateway(), io.StringIO()
        push_metrics(url, never, handler=gateway, stream=stream)
        assert (gateway.attempts, stream.getvalue()) == (0, "")


def test_a_url_without_a_scheme_or_with_a_trailing_slash_reaches_the_same_group():
    for url in ("127.0.0.1:9091", "http://127.0.0.1:9091/"):
        gateway, stream = RecordingGateway(), io.StringIO()
        push_metrics(
            url,
            lambda: [index_build_push(success=False, seconds=1.0, now=NOW)],
            handler=gateway,
            stream=stream,
        )
        assert [request.url for request in gateway.requests] == [
            f"{GATEWAY}/metrics/job/{INDEX_JOB}"
        ]
