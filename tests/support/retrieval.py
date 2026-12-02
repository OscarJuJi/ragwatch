"""A four-provision sample corpus and fakes for retrieval tests."""

import time

import numpy as np

from ragwatch.index.embed import EmbeddingError, HashingEmbedder
from ragwatch.index.loaded import load_index
from ragwatch.index.tokenize import tokenize
from ragwatch.retrieval.config import RetrievalConfig
from ragwatch.retrieval.hybrid import HybridRetriever
from tests.support.chunks import make_chunk
from tests.support.stores import InMemoryIndexStore

SAMPLE_CHUNKS = [
    make_chunk(
        "c1",
        "AI Act Art. 5(1)",
        "AI systems that infer emotions of a natural person in the workplace, known as emotion "
        "recognition systems, are prohibited.",
        ref_tokens=("ref_art_5", "ref_art_5_1"),
        position=0,
    ),
    make_chunk(
        "c2",
        "GDPR Art. 9(1)",
        "Processing of biometric data for the purpose of uniquely identifying a natural person "
        "shall be prohibited.",
        act="GDPR",
        ref_tokens=("ref_art_9", "ref_art_9_1"),
        position=1,
    ),
    make_chunk(
        "c3",
        "GDPR Art. 20(1)",
        "The data subject shall have the right to receive the personal data concerning him or "
        "her in a structured, commonly used and machine-readable format.",
        act="GDPR",
        ref_tokens=("ref_art_20", "ref_art_20_1"),
        position=2,
    ),
    make_chunk(
        "c4",
        "AI Act Art. 50(1)",
        "Providers shall ensure that AI systems intended to interact directly with natural "
        "persons inform them that they are interacting with an AI system.",
        ref_tokens=("ref_art_50", "ref_art_50_1"),
        position=3,
    ),
]


class FailingEmbedder(HashingEmbedder):
    def embed_query(self, question):
        raise EmbeddingError("embedding service unavailable")


class KeywordReranker:
    name = "keyword"

    def score(self, query, passages):
        wanted = set(tokenize(query))
        return np.array([len(wanted & set(tokenize(p))) for p in passages], dtype=np.float32)


class SlowReranker:
    name = "slow"

    def __init__(self, delay_s):
        self.delay_s = delay_s

    def score(self, query, passages):
        time.sleep(self.delay_s)
        return np.zeros(len(passages), dtype=np.float32)


def build_sample_index(embedder=None, chunks=SAMPLE_CHUNKS, version="v-test"):
    embedder = embedder or HashingEmbedder()
    store = InMemoryIndexStore()
    store.create_version(
        version,
        manifest_sha="m",
        chunker_config={},
        embed_model=embedder.model,
        chunks=chunks,
        embeddings=embedder.embed_documents([c.embedding_text() for c in chunks]),
    )
    store.activate(version)
    return store, load_index(store, store.active_version())


def make_retriever(
    *,
    embedder=None,
    reranker=None,
    config=None,
    executor=None,
    tracer=None,
    capture_content=False,
    faults=None,
):
    embedder = embedder or HashingEmbedder()
    store, index = build_sample_index(embedder)
    config = config or RetrievalConfig(reranker="none")
    return HybridRetriever(
        lambda: index,
        store,
        embedder,
        config,
        reranker,
        executor,
        tracer=tracer,
        capture_content=capture_content,
        faults=faults,
    )
