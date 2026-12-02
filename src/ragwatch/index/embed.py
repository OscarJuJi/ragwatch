"""Embedding clients: Ollama for real use, a hashing embedder for tests and CI."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol

import httpx
import numpy as np

from ragwatch.index.tokenize import tokenize

EMBEDDING_DIM = 1024
QUERY_INSTRUCTION = "Given a question about EU law, retrieve the legal provisions that answer it"


class EmbeddingError(RuntimeError):
    """The embedding service failed or returned an unexpected payload.

    status_code is the HTTP status the service answered with, if that was the failure.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, question: str) -> np.ndarray: ...


def format_query(question: str) -> str:
    """Qwen3-Embedding instruction format for queries; passages are embedded as-is."""
    return f"Instruct: {QUERY_INSTRUCTION}\nQuery:{question}"


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        client: httpx.Client | None = None,
        batch_size: int = 32,
        keep_alive: str = "30m",
        document_timeout_s: float = 120.0,
        query_timeout_s: float = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = client or httpx.Client()
        self._batch_size = batch_size
        self._keep_alive = keep_alive
        self._document_timeout_s = document_timeout_s
        self._query_timeout_s = query_timeout_s

    def _embed(self, inputs: list[str], timeout_s: float) -> np.ndarray:
        payload = {"model": self.model, "input": inputs, "keep_alive": self._keep_alive}
        try:
            response = self._client.post(
                f"{self.base_url}/api/embed", json=payload, timeout=timeout_s
            )
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"embedding request failed: {exc!r}") from exc
        if response.status_code != 200:
            raise EmbeddingError(
                f"embedding request failed: HTTP {response.status_code}: {response.text[:200]}",
                status_code=response.status_code,
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise EmbeddingError(f"unexpected embedding payload: {exc!r}") from exc
        if not isinstance(payload, dict):
            kind = type(payload).__name__
            raise EmbeddingError(
                f"unexpected embedding payload: expected a JSON object, got {kind}"
            )
        try:
            vectors = np.asarray(payload.get("embeddings", []), dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(f"unexpected embedding payload: {exc!r}") from exc
        if vectors.shape != (len(inputs), EMBEDDING_DIM):
            raise EmbeddingError(f"unexpected embedding shape {vectors.shape}")
        return normalize_rows(vectors)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        batches = [
            self._embed(list(texts[i : i + self._batch_size]), self._document_timeout_s)
            for i in range(0, len(texts), self._batch_size)
        ]
        return np.vstack(batches) if batches else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)

    def embed_query(self, question: str) -> np.ndarray:
        return self._embed([format_query(question)], self._query_timeout_s)[0]

    def warm_up(self) -> None:
        """Load the model into memory so the first query does not pay the load time."""
        self._embed([format_query("warm-up")], self._document_timeout_s)

    def _get(self, path: str) -> object:
        try:
            response = self._client.get(f"{self.base_url}{path}", timeout=10.0)
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"Ollama {path} failed: {exc!r}") from exc
        if response.status_code != 200:
            raise EmbeddingError(f"Ollama {path} failed: HTTP {response.status_code}")
        try:
            return response.json()
        except ValueError as exc:
            raise EmbeddingError(f"unexpected Ollama {path} payload: {exc!r}") from exc

    def provenance(self) -> dict[str, str | None]:
        """The Ollama build and the digest of the pulled model, which together fix the vectors."""
        version = self._get("/api/version")
        models = self._get("/api/tags")
        listed = models.get("models") if isinstance(models, dict) else None
        if not isinstance(version, dict) or not isinstance(listed, list):
            raise EmbeddingError("unexpected Ollama /api/version or /api/tags payload")
        for entry in listed:
            if isinstance(entry, dict) and self.model in (entry.get("name"), entry.get("model")):
                return {
                    "ollama_version": version.get("version"),
                    "model_digest": entry.get("digest"),
                }
        raise EmbeddingError(f"{self.model} is not pulled in Ollama at {self.base_url}")


class HashingEmbedder:
    """Deterministic signed feature hashing of BM25 tokens. For tests and CI only."""

    model = "hashing-1024"

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            vector[value % EMBEDDING_DIM] += 1.0 if value >> 63 == 0 else -1.0
        return vector

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        return normalize_rows(np.vstack([self._vector(text) for text in texts]))

    def embed_query(self, question: str) -> np.ndarray:
        return normalize_rows(self._vector(question)[None, :])[0]

    def warm_up(self) -> None:
        return None

    def provenance(self) -> dict[str, str | None]:
        return {"ollama_version": None, "model_digest": None}  # not served by Ollama


def make_embedder(
    kind: str, *, ollama_url: str, model: str, keep_alive: str = "30m", query_timeout_s: float = 2.0
) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "ollama":
        return OllamaEmbedder(
            ollama_url, model, keep_alive=keep_alive, query_timeout_s=query_timeout_s
        )
    raise ValueError(f"unknown embedder {kind!r}")
