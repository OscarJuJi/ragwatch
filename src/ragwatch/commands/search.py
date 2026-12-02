"""`ragwatch search QUERY`: inspect retrieval on the active index."""

from __future__ import annotations

import argparse
from dataclasses import replace

from ragwatch.config import Settings
from ragwatch.db import ensure_schema, open_pool
from ragwatch.index.embed import make_embedder
from ragwatch.index.loaded import load_index
from ragwatch.index.store import IndexStore
from ragwatch.retrieval.config import load_retrieval_config
from ragwatch.retrieval.hybrid import HybridRetriever
from ragwatch.services import reranker_from


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("search", help="query the active index without generation")
    parser.add_argument("query")
    parser.add_argument("--k", type=positive_int, default=5)
    parser.add_argument("--mode", choices=["hybrid", "bm25", "dense"], default="hybrid")
    parser.add_argument("--no-rerank", action="store_true")
    parser.set_defaults(handler=_search)


def preview(text: str, width: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"


def _search(args: argparse.Namespace) -> int:
    settings = Settings()
    config = replace(load_retrieval_config(settings.retrieval_config), context_k=args.k)
    ensure_schema(settings.database_url)
    pool = open_pool(settings.database_url, max_size=2)
    try:
        store = IndexStore(pool)
        active = store.active_version()
        if active is None:
            print("no active index; run `ragwatch index build --activate`")
            return 1
        index = load_index(store, active, k1=config.bm25_k1, b=config.bm25_b)
        embedder = make_embedder(
            settings.embedder,
            ollama_url=settings.ollama_url,
            model=settings.embed_model,
            keep_alive=settings.ollama_keep_alive,
            query_timeout_s=60.0,
        )
        reranker = None if args.no_rerank else reranker_from(config, settings)
        retriever = HybridRetriever(lambda: index, store, embedder, config, reranker)
        result = retriever.retrieve(args.query, mode=args.mode, rerank=not args.no_rerank)
    finally:
        pool.close()
    for rank, candidate in enumerate(result.candidates, start=1):
        chunk = candidate.chunk
        score = (
            candidate.rerank_score if candidate.rerank_score is not None else candidate.fused_score
        )
        print(
            f"{rank:>2}. {score:8.4f}  {chunk.ref}  "
            f"(bm25 #{candidate.bm25_rank}, dense #{candidate.dense_rank})"
        )
        print(f"    {chunk.url}\n    {preview(chunk.text)}")
    if result.degraded:
        print(f"degraded: {', '.join(result.degraded)}")
    timings = ", ".join(
        f"{name} {seconds * 1000:.0f} ms" for name, seconds in result.stage_seconds.items()
    )
    print(f"index {result.index_version}; {timings}")
    return 0
