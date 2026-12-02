"""`ragwatch worker`: the periodic jobs (judge, drift, retention) with their own HTTP endpoints
for health and metrics. See ragwatch.worker; compose runs it as the `worker` service."""

from __future__ import annotations

import argparse
import threading

from ragwatch.config import Settings
from ragwatch.worker.service import install_stop_handlers, run_worker

DEFAULT_PORT = 8001  # the container's port, which compose publishes on 127.0.0.1


def _port(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError(f"must be from 1 to 65535, not {number}")
    return number


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "worker",
        help="run the periodic jobs (judge, drift, retention) and serve its health and metrics",
        description=(
            "Run the worker: a scheduler of periodic jobs, with its own HTTP server for "
            "/healthz, /readyz and /metrics. It stops, finishing the job in flight, on SIGTERM "
            "or SIGINT. It needs the Postgres of RAGWATCH_DATABASE_URL."
        ),
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="the address of the HTTP endpoints; 0.0.0.0 in a container, where compose "
        "publishes the port on 127.0.0.1 only",
    )
    parser.add_argument("--port", type=_port, default=DEFAULT_PORT, help="the HTTP port")
    parser.set_defaults(handler=_worker)


def _worker(args: argparse.Namespace) -> int:
    stop = threading.Event()
    restore = install_stop_handlers(stop)
    try:
        return run_worker(Settings(), host=args.host, port=args.port, stop=stop)
    finally:
        restore()
