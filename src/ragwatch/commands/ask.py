"""`ragwatch ask QUESTION`: run the full pipeline once from the terminal."""

from __future__ import annotations

import argparse
from typing import get_args

from ragwatch.config import ProviderName, Settings
from ragwatch.services import build_services


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("ask", help="answer one question through the full pipeline")
    parser.add_argument("question")
    parser.add_argument("--provider", choices=get_args(ProviderName), default=None)
    parser.set_defaults(handler=_ask)


def _ask(args: argparse.Namespace) -> int:
    services = build_services(Settings(), warm_up="sync")
    try:
        result = services.pipeline.ask(args.question, provider=args.provider)
    finally:
        services.close()
    print(result.answer)
    for citation in result.citations:
        print(f"  [{citation.n}] {citation.ref}  {citation.url}")
    print(
        f"provider={result.provider} model={result.model} latency={result.latency_ms:.0f} ms "
        f"degraded={list(result.degraded)}"
    )
    return 0
