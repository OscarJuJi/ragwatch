"""An index version held in memory: chunks by id plus the BM25 matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ragwatch.corpus.chunk import Chunk
from ragwatch.index.bm25 import BM25Index
from ragwatch.index.store import IndexVersion
from ragwatch.index.tokenize import tokenize


class ChunkSource(Protocol):
    def load_chunks(self, version: str) -> list[Chunk]: ...


@dataclass(frozen=True)
class LoadedIndex:
    version: IndexVersion
    chunks: dict[str, Chunk]
    bm25: BM25Index


def bm25_tokens(chunk: Chunk) -> list[str]:
    return tokenize(f"{chunk.breadcrumb}\n{chunk.text}") + list(chunk.ref_tokens)


def load_index(
    store: ChunkSource, version: IndexVersion, *, k1: float = 1.2, b: float = 0.75
) -> LoadedIndex:
    chunks = store.load_chunks(version.version)
    bm25 = BM25Index.build([(chunk.id, bm25_tokens(chunk)) for chunk in chunks], k1=k1, b=b)
    return LoadedIndex(version, {chunk.id: chunk for chunk in chunks}, bm25)
