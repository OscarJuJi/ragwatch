"""Command-line entry point: `ragwatch <command> ...`."""

from __future__ import annotations

import argparse
import logging

from ragwatch.commands import ask, corpus, drift, eval, index, search, smoke, worker

COMMANDS = [corpus, index, search, ask, eval, smoke, drift, worker]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragwatch", description="RAG over the EU AI Act and the GDPR."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for module in COMMANDS:
        module.register(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    return int(args.handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
