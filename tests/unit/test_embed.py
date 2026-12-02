import json

import httpx
import numpy as np
import pytest

from ragwatch.index.embed import (
    EMBEDDING_DIM,
    QUERY_INSTRUCTION,
    EmbeddingError,
    HashingEmbedder,
    OllamaEmbedder,
    make_embedder,
)


def fake_ollama(seen, dim=EMBEDDING_DIM, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        vectors = [[float(i + 1)] + [0.0] * (dim - 1) for i in range(len(body["input"]))]
        return httpx.Response(status, json={"model": body["model"], "embeddings": vectors})

    return handler


def embedder_with(handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaEmbedder("http://ollama:11434/", "qwen3-embedding:0.6b", client=client, **kwargs)


def test_documents_are_batched_and_normalized():
    seen = []
    matrix = embedder_with(fake_ollama(seen), batch_size=2).embed_documents(["a", "b", "c"])
    assert matrix.shape == (3, EMBEDDING_DIM)
    assert [len(body["input"]) for body in seen] == [2, 1]
    assert seen[0]["keep_alive"] == "30m"
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0)


def test_queries_use_the_instruction_format():
    seen = []
    embedder_with(fake_ollama(seen)).embed_query("Is X allowed?")
    assert seen[0]["input"] == [f"Instruct: {QUERY_INSTRUCTION}\nQuery:Is X allowed?"]


def test_http_error_raises_embedding_error():
    with pytest.raises(EmbeddingError, match="HTTP 500"):
        embedder_with(fake_ollama([], status=500)).embed_query("q")


def test_transport_error_raises_embedding_error():
    def refused(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(EmbeddingError, match="request failed"):
        embedder_with(refused).embed_query("q")


def test_wrong_dimension_raises_embedding_error():
    with pytest.raises(EmbeddingError, match="unexpected embedding shape"):
        embedder_with(fake_ollama([], dim=3)).embed_query("q")


def test_non_json_body_raises_embedding_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    with pytest.raises(EmbeddingError, match="unexpected embedding payload"):
        embedder_with(handler).embed_query("q")


def test_ragged_embeddings_raises_embedding_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "m", "embeddings": [[1.0, 2.0], [1.0]]})

    with pytest.raises(EmbeddingError, match="unexpected embedding payload"):
        embedder_with(handler).embed_query("q")


def test_non_object_json_body_raises_embedding_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[1, 2, 3])

    with pytest.raises(EmbeddingError, match="unexpected embedding payload"):
        embedder_with(handler).embed_query("q")


def test_non_list_embeddings_value_raises_embedding_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "m", "embeddings": {"a": 1}})

    with pytest.raises(EmbeddingError, match="unexpected embedding payload"):
        embedder_with(handler).embed_query("q")


def test_hashing_embedder_is_deterministic_and_topical():
    texts = ["emotion recognition in the workplace", "right to data portability"]
    docs = HashingEmbedder().embed_documents(texts)
    assert np.array_equal(docs, HashingEmbedder().embed_documents(texts))
    query = HashingEmbedder().embed_query("emotion recognition at work")
    assert query @ docs[0] > query @ docs[1]


def _ollama_server(version=200, tags=200, models=None):
    listed = [
        {"name": "qwen3:8b", "model": "qwen3:8b", "digest": "500a1f067a9f"},
        {"name": "qwen3-embedding:0.6b", "model": "qwen3-embedding:0.6b", "digest": "ac6da0dfba84"},
    ]
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path == "/api/version":
            return httpx.Response(version, json={"version": "0.32.1"})
        if request.url.path == "/api/tags":
            return httpx.Response(tags, json={"models": listed if models is None else models})
        return httpx.Response(404)

    return handler, seen


def test_ollama_provenance_names_the_server_version_and_the_model_digest():
    handler, seen = _ollama_server()
    assert embedder_with(handler).provenance() == {
        "ollama_version": "0.32.1",
        "model_digest": "ac6da0dfba84",
    }
    assert seen == [("GET", "/api/version"), ("GET", "/api/tags")]


@pytest.mark.parametrize(
    ("server", "message"),
    [
        ({"version": 500}, "HTTP 500"),
        ({"tags": 503}, "HTTP 503"),
        ({"models": [{"name": "qwen3:8b", "digest": "500a1f067a9f"}]}, "not pulled"),
        ({"models": "nothing"}, "unexpected"),
    ],
)
def test_ollama_provenance_fails_clearly(server, message):
    handler, _ = _ollama_server(**server)
    with pytest.raises(EmbeddingError, match=message):
        embedder_with(handler).provenance()


def test_hashing_embedder_has_no_ollama_provenance():
    assert HashingEmbedder().provenance() == {"ollama_version": None, "model_digest": None}


def test_make_embedder():
    assert isinstance(make_embedder("hashing", ollama_url="", model=""), HashingEmbedder)
    with pytest.raises(ValueError):
        make_embedder("openai", ollama_url="", model="")


@pytest.mark.ollama
def test_live_ollama_embeddings():
    embedder = OllamaEmbedder(
        "http://127.0.0.1:11434", "qwen3-embedding:0.6b", query_timeout_s=60.0
    )
    docs = embedder.embed_documents(
        [
            "AI systems that infer emotions of a natural person in the workplace are prohibited.",
            "The data subject has the right to receive their personal data in a portable format.",
        ]
    )
    query = embedder.embed_query("Is emotion recognition at work banned?")
    assert docs.shape == (2, EMBEDDING_DIM)
    assert query @ docs[0] > query @ docs[1]
