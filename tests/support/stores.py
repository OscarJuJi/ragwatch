"""In-memory stand-in for IndexStore (same methods, numpy instead of pgvector)."""

from dataclasses import replace
from datetime import UTC, datetime

import numpy as np

from ragwatch.index.store import IndexVersion


class InMemoryIndexStore:
    def __init__(self):
        self.versions: dict[str, IndexVersion] = {}
        self.chunks: dict[str, list] = {}
        self.vectors: dict[str, np.ndarray] = {}

    def ping(self):
        return True

    def has_version(self, version):
        return version in self.versions

    def create_version(
        self, version, *, manifest_sha, chunker_config, embed_model, chunks, embeddings
    ):
        self.versions[version] = IndexVersion(
            version,
            datetime.now(UTC),
            manifest_sha,
            dict(chunker_config),
            embed_model,
            len(chunks),
            False,
        )
        self.chunks[version] = list(chunks)
        self.vectors[version] = np.asarray(embeddings, dtype=np.float32)

    def delete_version(self, version):
        for mapping in (self.versions, self.chunks, self.vectors):
            mapping.pop(version, None)

    def delete_inactive_version(self, version):
        item = self.versions.get(version)
        if item is None or item.is_active:
            return False
        self.delete_version(version)
        return True

    def activate(self, version):
        if version not in self.versions:
            raise KeyError(version)
        self.versions = {k: replace(v, is_active=k == version) for k, v in self.versions.items()}

    def active_version(self):
        return next((v for v in self.versions.values() if v.is_active), None)

    def list_versions(self):
        return list(self.versions.values())

    def load_chunks(self, version):
        return list(self.chunks.get(version, []))

    def dense_search(self, version, query, k, timeout_ms=1000):
        scores = self.vectors[version] @ np.asarray(query, dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[version][i].id, float(scores[i])) for i in order]
