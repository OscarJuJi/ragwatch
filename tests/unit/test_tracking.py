import json

import httpx
import pytest

from ragwatch.tracking.mlflow import (
    MAX_BATCH_BYTES,
    MAX_ENTITIES_PER_BATCH,
    MAX_METRICS_PER_BATCH,
    MAX_PARAMS_PER_BATCH,
    MlflowClient,
    MlflowRun,
    TrackingError,
)

BASE = "http://127.0.0.1:5500"
RUN = MlflowRun("abc123", "7", "mlflow-artifacts:/7/abc123/artifacts")


def _client(handler):
    requests = []

    def record(request):
        requests.append(request)
        return handler(request)

    transport = httpx.MockTransport(record)
    return MlflowClient(BASE, client=httpx.Client(transport=transport)), requests


def _ok(request):
    return httpx.Response(200, json={})


def _body(request):
    assert request.headers["content-type"] == "application/json"
    return json.loads(request.content)


def test_get_or_create_experiment_creates_a_missing_experiment():
    def handler(request):
        if request.url.path.endswith("/get-by-name"):
            return httpx.Response(
                404,
                json={
                    "error_code": "RESOURCE_DOES_NOT_EXIST",
                    "message": "Could not find experiment with name 'ragwatch-retrieval'",
                },
            )
        return httpx.Response(200, json={"experiment_id": "7"})

    client, requests = _client(handler)
    assert client.get_or_create_experiment("ragwatch-retrieval") == "7"
    lookup, create = requests
    assert (lookup.method, lookup.url.path) == ("GET", "/api/2.0/mlflow/experiments/get-by-name")
    assert lookup.url.params["experiment_name"] == "ragwatch-retrieval"
    assert (create.method, create.url.path) == ("POST", "/api/2.0/mlflow/experiments/create")
    assert _body(create) == {"name": "ragwatch-retrieval"}


def test_get_or_create_experiment_reuses_an_existing_experiment():
    experiment = {"experiment_id": "3", "name": "ragwatch-retrieval", "lifecycle_stage": "active"}
    client, requests = _client(lambda request: httpx.Response(200, json={"experiment": experiment}))
    assert client.get_or_create_experiment("ragwatch-retrieval") == "3"
    assert len(requests) == 1


def test_get_or_create_experiment_creates_nothing_after_other_errors():
    client, requests = _client(
        lambda request: httpx.Response(
            500, json={"error_code": "INTERNAL_ERROR", "message": "database is locked"}
        )
    )
    with pytest.raises(TrackingError, match="database is locked"):
        client.get_or_create_experiment("ragwatch-retrieval")
    assert len(requests) == 1


def test_create_run_sends_the_start_time_name_and_tags():
    info = {
        "run_id": "abc123",
        "experiment_id": "7",
        "artifact_uri": "mlflow-artifacts:/7/abc123/artifacts",
        "status": "RUNNING",
    }
    client, requests = _client(
        lambda request: httpx.Response(200, json={"run": {"info": info, "data": {}}})
    )
    tags = {"release": "dev", "mlflow.source.git.commit": "f" * 40}
    run = client.create_run(
        "7", run_name="hybrid-minilm", start_time_ms=1_791_273_478_713, tags=tags
    )
    assert run == RUN
    (request,) = requests
    assert (request.method, request.url.path) == ("POST", "/api/2.0/mlflow/runs/create")
    assert _body(request) == {
        "experiment_id": "7",
        "run_name": "hybrid-minilm",
        "start_time": 1_791_273_478_713,
        "tags": [
            {"key": "release", "value": "dev"},
            {"key": "mlflow.source.git.commit", "value": "f" * 40},
        ],
    }


def test_create_run_rejects_an_incomplete_response_and_long_tags():
    client, _ = _client(lambda request: httpx.Response(200, json={"run": {"info": {}}}))
    with pytest.raises(TrackingError, match="run_id"):
        client.create_run("7", run_name="bm25", start_time_ms=1, tags={})
    client, requests = _client(_ok)
    with pytest.raises(TrackingError, match="8000"):
        client.create_run("7", run_name="bm25", start_time_ms=1, tags={"note": "x" * 8001})
    assert requests == []


def test_log_batch_respects_the_count_limits_and_keeps_the_order():
    params = {f"param_{i:03d}": f"value {i}" for i in range(250)}
    metrics = {f"metric_{i:04d}": i / 10 for i in range(2500)}
    client, requests = _client(_ok)
    client.log_batch("abc123", params=params, metrics=metrics, timestamp_ms=123)
    bodies = [_body(request) for request in requests]
    for request, body in zip(requests, bodies, strict=True):
        assert (request.method, request.url.path) == ("POST", "/api/2.0/mlflow/runs/log-batch")
        assert body["run_id"] == "abc123"
        assert len(body["params"]) <= MAX_PARAMS_PER_BATCH
        assert len(body["metrics"]) <= MAX_METRICS_PER_BATCH
        assert len(body["params"]) + len(body["metrics"]) <= MAX_ENTITIES_PER_BATCH
        assert len(request.content) <= MAX_BATCH_BYTES
    # 100 + 100 params, 50 params with 950 metrics (1000 entities), then 1000 and 550 metrics.
    assert [(len(b["params"]), len(b["metrics"])) for b in bodies] == [
        (100, 0),
        (100, 0),
        (50, 950),
        (0, 1000),
        (0, 550),
    ]
    assert [item for b in bodies for item in b["params"]] == [
        {"key": key, "value": value} for key, value in params.items()
    ]
    assert [item for b in bodies for item in b["metrics"]] == [
        {"key": key, "value": value, "timestamp": 123, "step": 0} for key, value in metrics.items()
    ]


def test_log_batch_splits_requests_that_would_exceed_one_megabyte():
    # 100 params fit the count limit, but each value takes 12,000 bytes as UTF-8 JSON.
    params = {f"param_{i:03d}": "é" * 6000 for i in range(100)}
    client, requests = _client(_ok)
    client.log_batch("abc123", params=params, metrics={}, timestamp_ms=1)
    assert len(requests) == 2
    assert all(len(request.content) <= MAX_BATCH_BYTES for request in requests)
    logged = [item["key"] for request in requests for item in _body(request)["params"]]
    assert logged == list(params)


def test_log_batch_accepts_values_at_the_limits():
    client, requests = _client(_ok)
    client.log_batch(
        "abc123", params={"k" * 250: "x" * 6000}, metrics={"m" * 250: 0.5}, timestamp_ms=1
    )
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("params", "metrics", "message"),
    [
        ({"k" * 251: "v"}, {}, "key"),
        ({"": "v"}, {}, "key"),
        ({"long": "x" * 6001}, {}, "6000"),  # the server would truncate it silently
        ({"count": 5}, {}, "string"),
        ({}, {"flag": True}, "number"),  # the server would store it as 1.0
        ({}, {"text": "0.5"}, "number"),
        ({}, {"nan": float("nan")}, "finite"),
        ({}, {"inf": float("inf")}, "finite"),
        ({}, {"m" * 251: 1.0}, "key"),
    ],
)
def test_log_batch_rejects_values_beyond_the_limits_before_sending(params, metrics, message):
    client, requests = _client(_ok)
    with pytest.raises(TrackingError, match=message):
        client.log_batch("abc123", params=params, metrics=metrics, timestamp_ms=1)
    assert requests == []


def test_log_artifact_uploads_the_bytes_through_the_artifact_proxy():
    client, requests = _client(lambda request: httpx.Response(200))  # the server sends no body
    client.log_artifact(RUN, "report.json", b'{"retriever": "bm25"}\n')
    (request,) = requests
    assert request.method == "PUT"
    assert request.url.path == "/api/2.0/mlflow-artifacts/artifacts/7/abc123/artifacts/report.json"
    assert request.content == b'{"retriever": "bm25"}\n'


def test_log_artifact_requires_a_proxied_artifact_store():
    client, requests = _client(_ok)
    local = MlflowRun("abc123", "7", "file:///mlruns/7/abc123/artifacts")
    with pytest.raises(TrackingError, match="--serve-artifacts"):
        client.log_artifact(local, "report.json", b"{}")
    assert requests == []


def test_terminate_run_sends_the_final_status_and_end_time():
    client, requests = _client(lambda request: httpx.Response(200, json={"run_info": {}}))
    client.terminate_run("abc123", "FINISHED", end_time_ms=20)
    client.terminate_run("abc123", "FAILED", end_time_ms=30)
    assert [(r.method, r.url.path) for r in requests] == [
        ("POST", "/api/2.0/mlflow/runs/update"),
        ("POST", "/api/2.0/mlflow/runs/update"),
    ]
    assert [_body(r) for r in requests] == [
        {"run_id": "abc123", "status": "FINISHED", "end_time": 20},
        {"run_id": "abc123", "status": "FAILED", "end_time": 30},
    ]
    with pytest.raises(ValueError, match="FINISHED or FAILED"):
        client.terminate_run("abc123", "DONE", end_time_ms=40)  # the server would ignore it
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (
            httpx.Response(
                400,
                json={
                    "error_code": "INVALID_PARAMETER_VALUE",
                    "message": "Changing param values is not allowed.",
                },
            ),
            "HTTP 400: INVALID_PARAMETER_VALUE: Changing param values is not allowed.",
        ),
        (
            httpx.Response(
                403, text="Invalid Host header - possible DNS rebinding attack detected"
            ),
            "HTTP 403: Invalid Host header",
        ),
        (httpx.Response(200, text="<html>not json</html>"), "invalid JSON"),
        (httpx.Response(200, json=["not", "an", "object"]), "list"),
    ],
)
def test_server_errors_raise_a_tracking_error_naming_the_request(response, message):
    client, _ = _client(lambda request: response)
    with pytest.raises(TrackingError, match=message) as raised:
        client.terminate_run("abc123", "FINISHED", end_time_ms=1)
    assert "POST /api/2.0/mlflow/runs/update" in str(raised.value)


def test_an_unreachable_server_raises_a_tracking_error():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    client, _ = _client(refuse)
    with pytest.raises(TrackingError, match="ConnectError"):
        client.get_or_create_experiment("ragwatch-retrieval")


def test_error_codes_are_kept_for_callers():
    client, _ = _client(
        lambda request: httpx.Response(
            404, json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "Run not found"}
        )
    )
    with pytest.raises(TrackingError) as raised:
        client.terminate_run("abc123", "FINISHED", end_time_ms=1)
    assert raised.value.error_code == "RESOURCE_DOES_NOT_EXIST"


@pytest.mark.parametrize("url", ["127.0.0.1:5500", "ftp://127.0.0.1:5500", "http://", ""])
def test_client_requires_an_http_url(url):
    with pytest.raises(ValueError, match="http"):
        MlflowClient(url)


def test_run_url_links_to_the_run_page_of_the_ui():
    client = MlflowClient("http://127.0.0.1:5500/")
    assert client.run_url(RUN) == "http://127.0.0.1:5500/#/experiments/7/runs/abc123"
