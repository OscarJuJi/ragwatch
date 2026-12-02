"""`ragwatch corpus fetch|verify`."""

from __future__ import annotations

import argparse

import httpx

from ragwatch.config import Settings
from ragwatch.corpus.fetch import pin_corpus
from ragwatch.corpus.manifest import load_manifest, verify_manifest


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("corpus", help="fetch and verify the pinned legal texts")
    actions = parser.add_subparsers(dest="action", required=True)
    fetch = actions.add_parser("fetch", help="download the acts from Cellar and pin them")
    fetch.set_defaults(handler=_fetch)
    verify = actions.add_parser("verify", help="check the pinned files against the manifest")
    verify.set_defaults(handler=_verify)


def _fetch(args: argparse.Namespace) -> int:
    settings = Settings()
    with httpx.Client() as client:
        manifest = pin_corpus(settings.corpus_dir, client)
    for entry in manifest.entries:
        print(
            f"{entry.slug}: {entry.bytes} bytes, sha256 {entry.sha256[:12]}, {entry.resolved_url}"
        )
    print(f"manifest sha: {manifest.sha()}")
    return 0


def _verify(args: argparse.Namespace) -> int:
    settings = Settings()
    manifest = load_manifest(settings.corpus_dir)
    verify_manifest(settings.corpus_dir, manifest)
    print(f"ok: {len(manifest.entries)} files match manifest {manifest.sha()[:12]}")
    return 0
