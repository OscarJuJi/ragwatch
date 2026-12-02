"""`ragwatch smoke`: end-to-end check of the running stack (asks, metrics, traces, logs,
dashboards). See ragwatch.observability.smoke; it runs locally, against the compose stack."""

from __future__ import annotations

import argparse
import logging
import math
import time
from urllib.parse import urlsplit

import httpx

from ragwatch.observability.smoke import DEFAULT_QUESTION, Endpoints, SmokeOptions, run_smoke

MAX_ASKS = 10  # the GPU is shared: a smoke is a handful of answers, not a load test

# Seams for tests, which must never reach a real stack (tests/conftest.py).
client_factory = httpx.Client
sleep = time.sleep
clock = time.monotonic


def _url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise argparse.ArgumentTypeError(f"not an http(s) URL: {value!r}")
    return value.rstrip("/")


def _asks(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if not 1 <= number <= MAX_ASKS:
        raise argparse.ArgumentTypeError(f"must be from 1 to {MAX_ASKS}, not {number}")
    return number


def _seconds(minimum: float, inclusive: bool):
    def parse(value: str) -> float:
        try:
            seconds = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number of seconds: {value!r}") from None
        if (
            not math.isfinite(seconds)
            or seconds < minimum
            or (not inclusive and seconds == minimum)
        ):
            bound = f">= {minimum:g}" if inclusive else f"> {minimum:g}"
            raise argparse.ArgumentTypeError(f"must be {bound}, not {value}")
        return seconds

    return parse


def _question(value: str) -> str:
    if len(" ".join(value.split())) < 3:
        raise argparse.ArgumentTypeError("the question must have at least 3 characters")
    return value


def register(subparsers: argparse._SubParsersAction) -> None:
    defaults = Endpoints()
    parser = subparsers.add_parser(
        "smoke",
        help="end-to-end check of the running stack: asks, then metrics, traces, logs, dashboards",
        description=(
            "Ask questions through the API, rate one answer, then check that their exemplars, "
            "traces and logs reached Prometheus, Tempo and Loki, and that Grafana's datasources "
            "and dashboards work. Exit 0 if every check passes, 1 if any fails, 2 on invalid "
            "arguments. Needs the compose stack and Ollama: it runs locally, not in CI."
        ),
    )
    parser.add_argument("--api-url", type=_url, default=defaults.api)
    parser.add_argument("--prometheus-url", type=_url, default=defaults.prometheus)
    parser.add_argument("--tempo-url", type=_url, default=defaults.tempo)
    parser.add_argument(
        "--grafana-url", type=_url, default=defaults.grafana, help="Loki is queried through it"
    )
    parser.add_argument(
        "--asks",
        type=_asks,
        default=2,
        help=f"questions to ask, the first streamed, then alternating (1 to {MAX_ASKS})",
    )
    parser.add_argument(
        "--spacing",
        type=_seconds(0.0, inclusive=True),
        default=16.0,
        help="seconds from one answer to the next ask; past the 15 s scrape interval, so "
        "that every answer keeps its exemplar",
    )
    parser.add_argument(
        "--wait",
        type=_seconds(0.0, inclusive=False),
        default=90.0,
        help="seconds the checks wait, together, for the signals to arrive",
    )
    parser.add_argument("--question", type=_question, default=DEFAULT_QUESTION)
    parser.add_argument(
        "--api-key", default=None, help="bearer key, when the API sets RAGWATCH_API_KEYS"
    )
    parser.add_argument(
        "--no-feedback",
        dest="feedback",
        action="store_false",
        help='do not rate the first answer (by default a thumbs-up with reason "ragwatch smoke", '
        "stored and counted like any other feedback)",
    )
    parser.set_defaults(handler=_smoke)


def _smoke(args: argparse.Namespace) -> int:
    options = SmokeOptions(
        Endpoints(args.api_url, args.prometheus_url, args.tempo_url, args.grafana_url),
        asks=args.asks,
        spacing_s=args.spacing,
        wait_s=args.wait,
        question=args.question,
        api_key=args.api_key,
        feedback=args.feedback,
    )
    # The table is the output: the HTTP client's per-request INFO lines would bury it.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    with client_factory() as client:
        return run_smoke(options, client, sleep=sleep, clock=clock)
