import json

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from ragwatch.generation.providers.fake import FakeProvider
from tests.support.api import make_client
from tests.support.pipeline import InMemoryRequestLog, make_pipeline, make_router

QUESTION = "Is emotion recognition in the workplace prohibited?"


def test_ask_returns_a_cited_answer_and_echoes_the_request_id():
    client, log = make_client()
    with client:
        response = client.post(
            "/v1/ask", json={"question": QUESTION}, headers={"X-Request-ID": "req-api-0001"}
        )
    assert response.status_code == 200
    body = response.json()
    assert response.headers["x-request-id"] == "req-api-0001" == body["request_id"]
    assert body["answer"] == "Yes, it is prohibited [1]." and body["generated"] is True
    assert body["citations"][0]["ref"] == "AI Act Art. 5(1)"
    assert body["provider"] == "ollama" and body["degraded"] == []
    assert "generate" in body["timings_ms"]
    assert log.results[0].request_id == "req-api-0001"


@pytest.mark.parametrize("supplied", ["bad id!", "req-api\x000001"])
def test_malformed_request_ids_are_replaced(supplied):
    client, log = make_client()
    with client:
        response = client.post(
            "/v1/ask", json={"question": QUESTION}, headers={"X-Request-ID": supplied}
        )
    replaced = response.headers["x-request-id"]
    assert len(replaced) == 32 and log.results[0].request_id == replaced  # never stored


def test_streaming_emits_meta_deltas_and_final():
    client, _ = make_client()
    with (
        client,
        client.stream("POST", "/v1/ask", json={"question": QUESTION, "stream": True}) as response,
    ):
        assert response.headers["content-type"].startswith("text/event-stream")
        raw = "".join(response.iter_text())
    blocks = [block for block in raw.split("\n\n") if block]
    names = [block.split("\n")[0].removeprefix("event: ") for block in blocks]
    assert names[0] == "meta" and names[-1] == "final" and "delta" in names
    final = json.loads(blocks[-1].split("\n")[1].removeprefix("data: "))
    assert final["answer"] == "Yes, it is prohibited [1]."


@pytest.mark.parametrize("provider", ["omniroute", "nim"])
def test_explicit_remote_provider_is_used(provider):
    pipeline = make_pipeline(
        FakeProvider("ollama"), FakeProvider(provider, reply="Yes, it is prohibited [1].")
    )
    client, _ = make_client(pipeline=pipeline)
    with client:
        response = client.post("/v1/ask", json={"question": QUESTION, "provider": provider})
    assert response.status_code == 200
    assert response.json()["provider"] == provider


def test_validation_errors():
    client, _ = make_client()
    with client:
        assert client.post("/v1/ask", json={"question": "  a "}).status_code == 422
        assert (
            client.post("/v1/ask", json={"question": QUESTION, "provider": "openai"}).status_code
            == 422
        )
        assert client.post("/v1/ask", json={"question": QUESTION, "extra": 1}).status_code == 422


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/ask", {"question": "Is emotion\u0000 recognition prohibited?"}),
        ("/v1/feedback", {"request_id": "req-api-0001", "rating": "up", "reason": "\u0000"}),
        ("/v1/feedback", {"request_id": "req-api\u00000001", "rating": "down"}),
    ],
    ids=["question", "reason", "request_id"],
)
def test_nul_characters_are_rejected_before_they_reach_postgres(path, body):
    """Postgres text cannot hold NUL: such input is a client error (422), not a 500 or 503."""
    client, log = make_client()
    with client:
        known = client.post(
            "/v1/ask", json={"question": QUESTION}, headers={"X-Request-ID": "req-api-0001"}
        )
        assert known.status_code == 200
        response = client.post(path, json=body)
    assert response.status_code == 422
    assert len(log.results) == 1 and log.feedback == []  # nothing was stored


def test_api_keys_are_enforced_when_configured():
    client, _ = make_client(api_keys="secret-key")
    with client:
        assert client.post("/v1/ask", json={"question": QUESTION}).status_code == 401
        authorized = client.post(
            "/v1/ask", json={"question": QUESTION}, headers={"Authorization": "Bearer secret-key"}
        )
        assert authorized.status_code == 200
        assert client.get("/healthz").status_code == 200


def test_a_non_ascii_bearer_token_is_rejected_not_an_error():
    client, _ = make_client(api_keys="secret-key")
    with client:
        response = client.post(
            "/v1/ask",
            json={"question": QUESTION},
            headers={"Authorization": "Bearer clé-secrète".encode()},
        )
    assert response.status_code == 401


class ExplodingPipeline:
    """A pipeline with a bug: every request raises an exception the API does not expect."""

    def __init__(self, router):
        self.router = router

    def run(self, question, provider=None, request_id=None):
        raise RuntimeError("unexpected failure")


def test_unhandled_errors_return_a_generic_500_that_keeps_the_request_id():
    pipeline = ExplodingPipeline(make_router(FakeProvider("ollama")))
    client, _ = make_client(pipeline=pipeline, raise_server_exceptions=False)
    with client:
        response = client.post(
            "/v1/ask", json={"question": QUESTION}, headers={"X-Request-ID": "req-api-0500"}
        )
    assert response.status_code == 500
    assert response.json() == {"detail": "internal error"}
    assert response.headers["x-request-id"] == "req-api-0500"


def test_feedback_for_known_and_unknown_requests():
    client, log = make_client()
    with client:
        request_id = client.post("/v1/ask", json={"question": QUESTION}).json()["request_id"]
        assert (
            client.post("/v1/feedback", json={"request_id": request_id, "rating": "up"}).status_code
            == 204
        )
        unknown = client.post("/v1/feedback", json={"request_id": "unknown-0001", "rating": "down"})
        assert unknown.status_code == 404
    assert log.feedback == [(request_id, "up", None)]


class FailingFeedbackStore(InMemoryRequestLog):
    """A request log whose add_feedback raises `error`."""

    def __init__(self, error):
        super().__init__()
        self.error = error

    def add_feedback(self, request_id, rating, reason):
        raise self.error


@pytest.mark.parametrize(
    "error",
    [
        psycopg.OperationalError("server closed the connection unexpectedly"),
        PoolTimeout("couldn't get a connection after 2.00 sec"),
    ],
)
def test_feedback_is_503_while_its_store_is_unavailable(error):
    store = FailingFeedbackStore(error)
    client, _ = make_client(request_log=store, raise_server_exceptions=False)
    with client:
        response = client.post(
            "/v1/feedback",
            json={"request_id": "req-api-0001", "rating": "up"},
            headers={"X-Request-ID": "req-api-0503"},
        )
    assert response.status_code == 503
    assert response.json() == {"detail": "feedback store unavailable"}
    assert response.headers["x-request-id"] == "req-api-0503"


def test_a_feedback_data_error_is_a_500_that_keeps_the_request_id():
    """Only an unreachable store is 503: other database errors must not invite retries."""
    error = psycopg.DataError("PostgreSQL text fields cannot contain NUL (0x00) bytes")
    client, _ = make_client(request_log=FailingFeedbackStore(error), raise_server_exceptions=False)
    with client:
        response = client.post(
            "/v1/feedback",
            json={"request_id": "req-api-0001", "rating": "up"},
            headers={"X-Request-ID": "req-api-0500"},
        )
    assert response.status_code == 500
    assert response.json() == {"detail": "internal error"}
    assert response.headers["x-request-id"] == "req-api-0500"


def test_readiness_reflects_dependencies():
    client, _ = make_client()
    with client:
        ready = client.get("/readyz")
    assert ready.status_code == 200 and ready.json()["providers"] == ["ollama"]
    client, _ = make_client(index_ready=False)
    with client:
        assert client.get("/readyz").status_code == 503


def test_readiness_requires_warm_up_to_have_finished():
    client, _ = make_client(warm_ready=False)
    with client:
        response = client.get("/readyz")
    assert response.status_code == 503 and response.json()["warm"] is False
