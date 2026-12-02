"""`ragwatch index build|activate|list`."""

from __future__ import annotations

import argparse
import sys
import time

from ragwatch.config import Settings
from ragwatch.db import ensure_schema, open_pool
from ragwatch.index.build import IndexBuildError, build_index
from ragwatch.index.embed import make_embedder
from ragwatch.index.store import IndexStore
from ragwatch.observability.push import index_build_push, push_metrics


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("index", help="build, list and activate index versions")
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build", help="parse, chunk and embed the pinned corpus")
    build.add_argument("--activate", action="store_true", help="activate the version afterwards")
    build.add_argument("--force", action="store_true", help="rebuild an existing version")
    build.set_defaults(handler=_build)
    activate = actions.add_parser("activate", help="make a version the active index")
    activate.add_argument("version")
    activate.set_defaults(handler=_activate)
    listing = actions.add_parser("list", help="list index versions")
    listing.set_defaults(handler=_list)


def _with_store(action):
    settings = Settings()
    ensure_schema(settings.database_url)
    pool = open_pool(settings.database_url, max_size=2)
    try:
        return action(settings, IndexStore(pool))
    finally:
        pool.close()


def _build(args: argparse.Namespace) -> int:
    def action(settings: Settings, store: IndexStore) -> int:
        embedder = make_embedder(
            settings.embedder,
            ollama_url=settings.ollama_url,
            model=settings.embed_model,
            keep_alive=settings.ollama_keep_alive,
        )
        started = time.perf_counter()
        try:
            result = build_index(store, embedder, settings.corpus_dir, force=args.force)
        except Exception as exc:
            seconds = time.perf_counter() - started
            push_metrics(
                settings.pushgateway_url,
                lambda: [index_build_push(success=False, seconds=seconds, now=time.time())],
            )
            if not isinstance(exc, IndexBuildError):
                raise
            print(f"error: {exc}", file=sys.stderr)
            return 1
        state = "built" if result.created else "already exists"
        print(f"index {result.version} {state}: {result.n_chunks} chunks, {result.seconds:.1f} s")
        push_metrics(
            settings.pushgateway_url,
            lambda: [
                index_build_push(
                    success=True,
                    seconds=result.seconds,
                    now=time.time(),
                    version=result.version,
                    n_chunks=result.n_chunks,
                )
            ],
        )
        if args.activate:
            store.activate(result.version)
            print(f"active index: {result.version}")
        return 0

    return _with_store(action)


def _activate(args: argparse.Namespace) -> int:
    def action(settings: Settings, store: IndexStore) -> int:
        store.activate(args.version)
        print(f"active index: {args.version}")
        return 0

    return _with_store(action)


def _list(args: argparse.Namespace) -> int:
    def action(settings: Settings, store: IndexStore) -> int:
        for version in store.list_versions():
            marker = "*" if version.is_active else " "
            created = f"{version.created_at:%Y-%m-%d %H:%M}"
            print(
                f"{marker} {version.version}  {created}  {version.n_chunks:>5} chunks  "
                f"{version.embed_model}"
            )
        return 0

    return _with_store(action)
