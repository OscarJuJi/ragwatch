import json
import subprocess
import sys
import tempfile
import time
import urllib.error
from pathlib import Path

import httpx
import pytest

import ragwatch.commands.eval as eval_command
import ragwatch.evaluation.tracking as tracking
import ragwatch.observability.push as push
import ragwatch.services as services
from ragwatch.cli import main
from ragwatch.config import Settings
from ragwatch.evaluation.tracking import git_commit, report_metrics, report_params, run_tags
from ragwatch.tracking.mlflow import MlflowClient
from tests.support.mlflow import FakeMlflow
from tests.support.pushgateway import RecordingGateway
from tests.support.retrieval import FailingEmbedder, KeywordReranker
from tests.support.streams import BrokenStdout

ROOT = Path(__file__).parents[2]
URL = "http://127.0.0.1:5500"
GATEWAY = "http://127.0.0.1:9091"
ROWS = {
    "curated": {
        "id": "curated-001",
        "question": "Which AI practices are prohibited?",
        "relevant_provisions": ["AI Act Art. 5(1)"],
        "should_refuse": False,
    },
    "synthetic": {
        "id": "synthetic-001",
        "question": "Which measures keep the processing of personal data secure?",
        "relevant_provisions": ["GDPR Art. 32(1)"],
        "should_refuse": False,
    },
}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    golden = tmp_path / "golden"
    golden.mkdir()
    for suite, row in ROWS.items():
        (golden / f"{suite}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        embedder="hashing",
        corpus_dir=ROOT / "data" / "corpus",
        retrieval_config=ROOT / "config" / "retrieval.yaml",
        release="test-release",
    )
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    monkeypatch.setattr(
        services, "build_reranker", lambda name, cache_dir, **options: KeywordReranker()
    )
    monkeypatch.setattr(tracking, "git_commit", lambda: "f" * 40)
    monkeypatch.chdir(tmp_path)
    return golden


def _serve(monkeypatch, server):
    urls = []

    def client(url):
        urls.append(url)
        return MlflowClient(url, client=httpx.Client(transport=httpx.MockTransport(server)))

    monkeypatch.setattr(eval_command, "MlflowClient", client)
    return urls


def _command(golden, *extra):
    suites = ["--suite", "curated", "--suite", "synthetic"]
    return ["eval", "run", "--golden-dir", str(golden), *suites, *extra]


def test_eval_run_logs_one_mlflow_run_per_retriever(workspace, monkeypatch, tmp_path, capsys):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    output = tmp_path / "all.json"
    command = _command(workspace, "--retriever", "all", "--mlflow-url", URL)
    assert main([*command, "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert server.experiments == {"ragwatch-retrieval": "1"}
    runs = list(server.runs.values())
    retrievers = ["bm25", "dense", "hybrid", "hybrid-minilm"]
    assert [run["info"]["run_name"] for run in runs] == retrievers
    out = capsys.readouterr().out
    for local, run in zip(report["runs"], runs, strict=True):
        info = run["info"]
        assert info["status"] == "FINISHED"
        assert info["end_time"] >= info["start_time"]
        assert run["tags"] == {"release": "test-release", "mlflow.source.git.commit": "f" * 40}
        parameters = local["parameters"]
        params = run["params"]
        assert params["retriever"] == local["retriever"]
        assert params["embedding_model"] == "hashing-1024"
        assert params["config_sha256"] == local["config_sha256"] == parameters["config_sha256"]
        assert params["index_version"] == local["index_version"]
        assert params["dataset_version"] == local["dataset_version"]
        assert (params["n_chunks"], params["suites"]) == ("1379", '["curated", "synthetic"]')
        assert params["pool_size"] == str(parameters["pool_size"])
        # Which vectors the run used: none for BM25, online for the dense paths here.
        expected = "none" if local["retriever"] == "bm25" else "online"
        assert params["embeddings"] == parameters["embeddings"] == expected
        metrics = run["metrics"]
        summary, suites = local["summary"], local["suite_summary"]
        assert metrics["combined.article.recall_at_5"] == summary["article"]["recall_at"]["5"]
        assert metrics["combined.provision.ndcg_at_10"] == summary["provision"]["ndcg_at_10"]
        assert metrics["curated.provision.mrr_at_10"] == suites["curated"]["provision"]["mrr_at_10"]
        assert (
            metrics["synthetic.article.recall_at_1"]
            == suites["synthetic"]["article"]["recall_at"]["1"]
        )
        assert metrics["mean_retrieval_ms"] == local["mean_retrieval_ms"]
        reranked = local["retriever"] == "hybrid-minilm"
        assert ("rerank_latency_s.p95" in metrics) is reranked
        if reranked:
            assert metrics["rerank_latency_s.p95"] == local["rerank_latency_s"]["p95"]
        artifact = json.loads(run["artifacts"]["report.json"])
        assert artifact == {key: value for key, value in local.items() if key != "mlflow"}
        lines = run["artifacts"]["questions.jsonl"].decode("utf-8").splitlines()
        assert [json.loads(line)["id"] for line in lines] == ["curated-001", "synthetic-001"]
        run_id = info["run_id"]
        url = f"{URL}/#/experiments/1/runs/{run_id}"
        assert local["mlflow"] == {"run_id": run_id, "url": url}  # rewritten after logging
        assert f"mlflow run {local['retriever']}: {run_id} {url}" in out


def test_eval_run_keeps_the_report_when_logging_fails(workspace, monkeypatch, tmp_path, capsys):
    server = FakeMlflow(fail=lambda request: request.url.path.endswith("/runs/log-batch"))
    _serve(monkeypatch, server)
    output = tmp_path / "bm25.json"
    assert main([*_command(workspace, "--mlflow-url", URL), "--output", str(output)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert "log-batch" in error and "report" in error
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["retriever"] == "bm25" and "mlflow" not in report
    (run,) = server.runs.values()
    assert run["info"]["status"] == "FAILED"


def _error_line(stderr):
    """The one `error:` line; a run with hybrid-minilm also prints its rerank-timeout note."""
    errors = [line for line in stderr.splitlines() if line.startswith("error: ")]
    assert len(errors) == 1 and stderr.endswith(errors[0] + "\n"), stderr
    return errors[0]


def _status_of(server, name):
    (run,) = [run for run in server.runs.values() if run["info"]["run_name"] == name]
    return run["info"]["status"]


def test_a_failure_while_logging_keeps_the_runs_logged_so_far(
    workspace, monkeypatch, tmp_path, capsys
):
    def third_log_batch(request):
        return (
            request.url.path.endswith("/runs/log-batch")
            and json.loads(request.content)["run_id"] == "run3"
        )

    server = FakeMlflow(fail=third_log_batch)
    _serve(monkeypatch, server)
    output = tmp_path / "all.json"
    command = _command(workspace, "--retriever", "all", "--mlflow-url", URL)
    assert main([*command, "--output", str(output)]) == 1
    error = _error_line(capsys.readouterr().err)
    report = json.loads(output.read_text(encoding="utf-8"))
    logged = {run["retriever"]: run.get("mlflow") for run in report["runs"]}
    # The report is rewritten with the runs logged before the failure, and the error names them.
    assert logged["bm25"]["run_id"] == "run1" and logged["dense"]["run_id"] == "run2"
    assert logged["hybrid"] is None and logged["hybrid-minilm"] is None
    assert "bm25 run1" in error and "dense run2" in error and "log-batch" in error
    statuses = [run["info"]["status"] for run in server.runs.values()]
    assert statuses == ["FINISHED", "FINISHED", "FAILED", "FAILED"]


@pytest.mark.parametrize(
    "failing",
    [
        pytest.param(lambda r: r.method == "PUT", id="artifact-upload"),
        pytest.param(
            lambda r: (
                r.url.path.endswith("/runs/update")
                and json.loads(r.content)["status"] == "FINISHED"
            ),
            id="final-update",
        ),
    ],
)
def test_a_failed_upload_or_final_update_marks_the_run_failed(
    workspace, monkeypatch, tmp_path, capsys, failing
):
    server = FakeMlflow(fail=failing)
    _serve(monkeypatch, server)
    output = tmp_path / "bm25.json"
    assert main([*_command(workspace, "--mlflow-url", URL), "--output", str(output)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "runs logged: none" in error, error
    assert _status_of(server, "bm25") == "FAILED"
    assert "mlflow" not in json.loads(output.read_text(encoding="utf-8"))


def test_an_evaluation_failure_marks_the_open_mlflow_runs_failed(
    workspace, monkeypatch, tmp_path, capsys
):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    monkeypatch.setattr(eval_command, "make_embedder", lambda *args, **kwargs: FailingEmbedder())
    output = tmp_path / "all.json"
    command = _command(workspace, "--retriever", "all", "--mlflow-url", URL)
    assert main([*command, "--output", str(output)]) == 1
    error = _error_line(capsys.readouterr().err)
    assert error == "error: dense retrieval degraded on curated-001: dense_skipped"
    # Each run is created before its retriever is evaluated; the failed command leaves none
    # running, and the retrievers after the failure have no run.
    assert [run["info"]["run_name"] for run in server.runs.values()] == ["bm25", "dense"]
    assert {run["info"]["status"] for run in server.runs.values()} == {"FAILED"}
    assert not output.exists()


def test_an_invalid_golden_label_marks_its_mlflow_run_failed(workspace, monkeypatch, capsys):
    row = {**ROWS["curated"], "relevant_provisions": ["AI Act Art. 999(1)"]}
    (workspace / "curated.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    server = FakeMlflow()
    _serve(monkeypatch, server)
    assert main(_command(workspace, "--mlflow-url", URL)) == 2
    assert "unknown provision" in capsys.readouterr().err
    assert _status_of(server, "bm25") == "FAILED"


def test_a_tracking_failure_before_logging_still_writes_the_report(
    workspace, monkeypatch, tmp_path, capsys
):
    def dense_run(request):
        return (
            request.url.path.endswith("/runs/create")
            and json.loads(request.content)["run_name"] == "dense"
        )

    server = FakeMlflow(fail=dense_run)
    _serve(monkeypatch, server)
    output = tmp_path / "all.json"
    command = _command(workspace, "--retriever", "all", "--mlflow-url", URL)
    assert main([*command, "--output", str(output)]) == 1
    assert "runs/create" in _error_line(capsys.readouterr().err)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [run["retriever"] for run in report["runs"]] == [
        "bm25",
        "dense",
        "hybrid",
        "hybrid-minilm",
    ]
    assert all("mlflow" not in run for run in report["runs"])
    assert [run["info"]["run_name"] for run in server.runs.values()] == ["bm25"]
    assert _status_of(server, "bm25") == "FAILED"


def test_eval_run_keeps_the_report_when_the_server_is_unreachable(
    workspace, monkeypatch, tmp_path, capsys
):
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    _serve(monkeypatch, refuse)
    output = tmp_path / "bm25.json"
    assert main([*_command(workspace, "--mlflow-url", URL), "--output", str(output)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert "ConnectError" in error
    assert json.loads(output.read_text(encoding="utf-8"))["retriever"] == "bm25"


def test_eval_run_without_a_tracking_url_makes_no_tracking_calls(workspace, monkeypatch, tmp_path):
    def no_client(url):
        raise AssertionError("tracking was attempted")

    monkeypatch.setattr(eval_command, "MlflowClient", no_client)
    output = tmp_path / "bm25.json"
    assert main([*_command(workspace), "--output", str(output)]) == 0
    assert "mlflow" not in json.loads(output.read_text(encoding="utf-8"))


def test_eval_run_reads_the_tracking_url_from_the_settings(workspace, monkeypatch, tmp_path):
    server = FakeMlflow()
    urls = _serve(monkeypatch, server)
    settings = eval_command.Settings().model_copy(update={"mlflow_url": URL})
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    assert main([*_command(workspace), "--output", str(tmp_path / "a.json")]) == 0
    assert urls == [URL] and len(server.runs) == 1
    other = "http://127.0.0.1:5501"
    command = _command(workspace, "--mlflow-url", other, "--output", str(tmp_path / "b.json"))
    assert main(command) == 0
    assert urls == [URL, other]  # the option wins over RAGWATCH_MLFLOW_URL


@pytest.mark.parametrize("switch", [["--no-mlflow"], ["--mlflow-url", ""]])
def test_tracking_can_be_turned_off_despite_the_settings(workspace, monkeypatch, tmp_path, switch):
    def no_client(url):
        raise AssertionError("tracking was attempted")

    monkeypatch.setattr(eval_command, "MlflowClient", no_client)
    settings = eval_command.Settings().model_copy(update={"mlflow_url": URL})
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    output = tmp_path / "bm25.json"
    assert main([*_command(workspace, *switch), "--output", str(output)]) == 0
    assert "mlflow" not in json.loads(output.read_text(encoding="utf-8"))


def test_no_mlflow_and_a_tracking_url_are_exclusive(workspace, capsys):
    with pytest.raises(SystemExit) as raised:
        main(_command(workspace, "--no-mlflow", "--mlflow-url", URL))
    assert raised.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_eval_run_rejects_an_invalid_tracking_url_before_evaluating(
    workspace, monkeypatch, tmp_path, capsys
):
    output = tmp_path / "bm25.json"
    command = _command(workspace, "--mlflow-url", "127.0.0.1:5500", "--output", str(output))
    assert main(command) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert not output.exists()


def test_eval_run_checks_the_output_before_evaluating(workspace, monkeypatch, tmp_path, capsys):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    output = tmp_path / "a-directory"
    output.mkdir()
    assert main([*_command(workspace, "--mlflow-url", URL), "--output", str(output)]) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert server.runs == {}  # no run was created, so none is left RUNNING


def test_eval_run_saves_the_report_aside_when_it_cannot_be_written(
    workspace, monkeypatch, tmp_path, capsys
):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", BrokenStdout())
        assert main(_command(workspace, "--mlflow-url", URL)) == 1  # the report goes to stdout
    error = capsys.readouterr().err
    assert error.startswith("error: could not write the report: ") and error.count("\n") == 1
    saved = Path(error.rsplit("it was saved to ", 1)[1].strip())
    assert json.loads(saved.read_text(encoding="utf-8"))["retriever"] == "bm25"
    (run,) = server.runs.values()
    assert run["info"]["status"] == "FAILED"  # not left RUNNING


def test_eval_run_prints_run_ids_on_stderr_when_the_report_goes_to_stdout(
    workspace, monkeypatch, capsys
):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    assert main(_command(workspace, "--mlflow-url", URL)) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["retriever"] == "bm25"  # stdout holds only the report
    (run_id,) = server.runs
    assert f"mlflow run bm25: {run_id} {URL}/#/experiments/1/runs/{run_id}" in captured.err


def _push_to(monkeypatch, url=GATEWAY):
    settings = eval_command.Settings().model_copy(update={"pushgateway_url": url})
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)


def _run_info(samples):
    (info,) = [dict(labels) for name, labels in samples if name == "eval_run_info"]
    return info


def test_eval_run_pushes_each_retrievers_results_with_its_mlflow_run(
    workspace, monkeypatch, tmp_path, pushgateway
):
    _serve(monkeypatch, FakeMlflow())
    _push_to(monkeypatch)
    output = tmp_path / "all.json"
    command = _command(workspace, "--retriever", "all", "--mlflow-url", URL)
    assert main([*command, "--output", str(output)]) == 0
    runs = json.loads(output.read_text(encoding="utf-8"))["runs"]
    # One group per retriever, pushed once, after the MLflow runs are logged: each names its run.
    assert [request.url for request in pushgateway.requests] == [
        f"{GATEWAY}/metrics/job/ragwatch-eval/retriever/{run['retriever']}" for run in runs
    ]
    pushed = pushgateway.by_url()
    for run in runs:
        samples = pushed[f"{GATEWAY}/metrics/job/ragwatch-eval/retriever/{run['retriever']}"]
        samples = samples.samples()
        for suite in ("curated", "synthetic"):
            for granularity in ("provision", "article"):
                scores = run["suite_summary"][suite][granularity]
                labels = (
                    ("granularity", granularity),
                    ("retriever", run["retriever"]),
                    ("suite", suite),
                )
                assert samples[("eval_recall_at_5", labels)] == scores["recall_at"]["5"]
                assert samples[("eval_recall_at_10", labels)] == scores["recall_at"]["10"]
                assert samples[("eval_mrr_at_10", labels)] == scores["mrr_at_10"]
                assert samples[("eval_ndcg_at_10", labels)] == scores["ndcg_at_10"]
        assert _run_info(samples) == {
            "retriever": run["retriever"],
            "dataset_version": run["dataset_version"],
            "index_version": run["index_version"],
            "mlflow_run_id": run["mlflow"]["run_id"],
        }
        stamp = samples[("eval_run_last_timestamp_seconds", (("retriever", run["retriever"]),))]
        assert time.time() - 60 < stamp <= time.time()


def test_a_push_failure_only_warns_and_keeps_the_report_and_the_exit_code(
    workspace, monkeypatch, tmp_path, capsys
):
    gateway = RecordingGateway(error=urllib.error.URLError("connection refused"))
    monkeypatch.setattr(push, "HANDLER", gateway)
    _push_to(monkeypatch)
    output = tmp_path / "bm25.json"
    assert main([*_command(workspace), "--output", str(output)]) == 0
    assert gateway.attempts == 1
    assert json.loads(output.read_text(encoding="utf-8"))["retriever"] == "bm25"
    (warning,) = capsys.readouterr().err.splitlines()
    assert warning.startswith(f"warning: metrics not pushed to the Pushgateway at {GATEWAY}")
    assert "connection refused" in warning


def test_results_are_pushed_even_when_mlflow_tracking_fails(
    workspace, monkeypatch, tmp_path, capsys, pushgateway
):
    server = FakeMlflow(fail=lambda request: request.url.path.endswith("/runs/log-batch"))
    _serve(monkeypatch, server)
    _push_to(monkeypatch)
    output = tmp_path / "bm25.json"
    assert main([*_command(workspace, "--mlflow-url", URL), "--output", str(output)]) == 1
    assert "log-batch" in capsys.readouterr().err  # the tracking failure still fails the run
    (request,) = pushgateway.requests
    assert request.url == f"{GATEWAY}/metrics/job/ragwatch-eval/retriever/bm25"
    assert "mlflow_run_id" not in _run_info(request.samples())  # the run was not logged


def test_eval_run_pushes_nothing_without_a_pushgateway_url(workspace, tmp_path, pushgateway):
    assert main([*_command(workspace), "--output", str(tmp_path / "bm25.json")]) == 0
    assert pushgateway.attempts == 0


def test_a_report_that_cannot_be_written_is_not_pushed(
    workspace, monkeypatch, tmp_path, capsys, pushgateway
):
    _push_to(monkeypatch)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))  # where the report is saved aside
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", BrokenStdout())
        assert main(_command(workspace)) == 1  # the report goes to stdout
    assert capsys.readouterr().err.startswith("error: could not write the report: ")
    assert pushgateway.attempts == 0


def test_report_params_flatten_and_encode_the_report_parameters():
    report = {
        "retriever": "hybrid",
        "parameters": {
            "suites": ["curated", "synthetic"],
            "rerank_variant": None,
            "rrf_k": 60,
            "bm25_k1": 1.2,
            "retrieval_config": "config/retrieval.yaml",
            "nested": {"inner": True},
        },
    }
    assert report_params(report, "qwen3-embedding:0.6b") == {
        "suites": '["curated", "synthetic"]',
        "rerank_variant": "null",
        "rrf_k": "60",
        "bm25_k1": "1.2",
        "retrieval_config": "config/retrieval.yaml",
        "nested.inner": "true",
        "retriever": "hybrid",
        "embedding_model": "qwen3-embedding:0.6b",
    }


def test_report_metrics_name_every_summary_metric_per_suite_and_combined():
    scores = {
        "recall_at": {"1": 0.1, "3": 0.3, "5": 0.5, "10": 1.0},
        "mrr_at_10": 0.25,
        "ndcg_at_10": 0.4,
    }
    summary = {"provision": scores, "article": scores}
    report = {
        "summary": summary,
        "suite_summary": {"curated": summary},
        "mean_retrieval_ms": 12.5,
        "rerank_latency_s": {"p50": 0.4, "p95": 0.5, "max": 0.7, "over_serving_timeout": 0},
    }
    metrics = report_metrics(report)
    names = [
        f"{scope}.{level}.{name}"
        for scope in ("combined", "curated")
        for level in ("provision", "article")
        for name in (
            "recall_at_1",
            "recall_at_3",
            "recall_at_5",
            "recall_at_10",
            "mrr_at_10",
            "ndcg_at_10",
        )
    ]
    latency = [f"rerank_latency_s.{key}" for key in ("p50", "p95", "max", "over_serving_timeout")]
    assert sorted(metrics) == sorted([*names, "mean_retrieval_ms", *latency])
    assert metrics["curated.article.recall_at_10"] == 1.0
    assert metrics["rerank_latency_s.over_serving_timeout"] == 0
    assert "rerank_latency_s.p95" not in report_metrics({**report, "rerank_latency_s": None})


def test_run_tags_carry_the_release_and_the_commit_when_known():
    assert run_tags("dev", "a" * 40) == {"release": "dev", "mlflow.source.git.commit": "a" * 40}
    assert run_tags("dev", None) == {"release": "dev"}


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (subprocess.CompletedProcess([], 0, stdout="a" * 40 + "\n"), "a" * 40),
        (subprocess.CompletedProcess([], 128, stdout=""), None),  # no commit yet
        (subprocess.CompletedProcess([], 0, stdout="not a sha\n"), None),
        (FileNotFoundError("git"), None),  # git is not installed
    ],
)
def test_git_commit_reads_head_without_writing(monkeypatch, outcome, expected):
    calls = []

    def run(command, **options):
        calls.append(command)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(tracking.subprocess, "run", run)
    assert git_commit() == expected
    assert calls == [["git", "rev-parse", "--verify", "HEAD"]]
