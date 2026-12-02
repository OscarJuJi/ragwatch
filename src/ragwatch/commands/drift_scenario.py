"""Send a controlled shift in query traffic and check the worker's persisted report."""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
import uuid
from ipaddress import ip_address

import httpx
import psycopg
from psycopg.rows import dict_row
from pydantic import ValidationError

from ragwatch.config import Settings
from ragwatch.drift.reference import (
    STATISTICS,
    DriftReferenceError,
    load_reference,
    read_reference_record,
)

SPANISH = (
    "¿Qué obligaciones tiene un proveedor de un sistema de IA de alto riesgo?",
    "¿Cuándo se considera que un sistema de IA es de alto riesgo?",
    "¿Quién supervisa los modelos de IA de propósito general?",
    "¿Cuáles son las prácticas de IA prohibidas en la Unión Europea?",
    "¿Qué derechos tiene una persona interesada según el RGPD?",
    "¿Cuándo debe una empresa notificar una violación de datos personales?",
    "¿Qué debe hacer un importador antes de comercializar un sistema de IA?",
    "¿Cuándo debe un responsable realizar una evaluación de impacto?",
    "¿Cómo deben documentarse los datos de entrenamiento de un modelo de IA?",
    "¿Qué información se debe dar a las personas afectadas por un sistema de IA?",
    "¿Cuándo se puede revocar el consentimiento para tratar los datos personales?",
    "¿Qué medidas debe tomar un proveedor para que la supervisión humana sea eficaz?",
    "¿Cuál es el papel de las autoridades nacionales en la ley de inteligencia artificial?",
    "¿Qué datos debe publicar un proveedor de modelos de IA de propósito general?",
    "¿Quién puede presentar una reclamación a la autoridad de protección de datos?",
    "¿Qué requisitos tienen los sistemas de IA que interactúan con personas?",
    "¿Cómo puede una persona solicitar la rectificación de sus datos?",
    "¿Qué obligaciones tiene un encargado que trata datos en nombre de un responsable?",
    "¿Dónde se registra un sistema de IA de alto riesgo antes de ponerlo en servicio?",
    "¿Cuándo puede un empleador usar un sistema de IA para detectar emociones?",
)

OUT_OF_DOMAIN = (
    "How do I make sourdough bread with a crisp crust?",
    "What is the best way to prune a pear tree in winter?",
    "Why do the leaves of an orchid turn yellow?",
    "How do I remove a watercolor stain from a wool sweater?",
    "Which chord progression should I practice on acoustic guitar?",
    "How do I make a paper crane without scissors?",
    "What temperature should I use to roast whole carrots?",
    "How do I choose a yarn for knitting warm socks?",
    "What kind of soil do blueberry bushes grow best in?",
    "How is a lunar eclipse different from a solar eclipse?",
    "How can I keep homemade meringues crisp overnight?",
    "What is a good hiking route around Lake Atitlan?",
    "How do I change a flat tire on a bicycle?",
    "How can I tell when a mango is ripe?",
    "What are the dimensions of a standard chessboard square?",
    "Why do some migrating birds fly in a V formation?",
    "How can I sharpen a kitchen knife with a whetstone?",
    "What type of gravel should I use in a freshwater aquarium?",
    "How can I improve the rise of my cinnamon rolls?",
    "Which flowering plants attract the most butterflies?",
)

DEMO_REQUEST_PREFIX = "drift-demo-"
EXPECTED_SIGNALS = frozenset({"ood_rate", "lang_es_share"})
POLL_SECONDS = 2.0
REQUEST_TIMEOUT_SECONDS = 120.0

_ACTIVE = "SELECT version, embed_model FROM index_versions WHERE is_active"
_WINDOW = """
SELECT count(*) FILTER (WHERE id = ANY(%s)) AS matching, clock_timestamp() AS read_at
FROM (
    SELECT id FROM requests
    WHERE index_version = %s AND NOT synthetic
      AND query_embedding IS NOT NULL AND dense_top_score IS NOT NULL
      AND dense_top_score > '-Infinity'::real AND dense_top_score < 'Infinity'::real
    ORDER BY ts DESC, id DESC
    LIMIT %s
) AS recent
"""
_REPORT = """
SELECT id, window_n, js_topic, ood_rate, lang_es_share, thresholds, alerting
FROM drift_reports
WHERE ts >= %s AND reference_version = %s
  AND EXISTS (SELECT 1 FROM index_versions WHERE version = %s AND embed_model = %s AND is_active)
ORDER BY ts DESC, id DESC
LIMIT 1
"""


class ScenarioError(RuntimeError):
    """A scenario did not produce a verifiable report."""


def _local_url(value: str) -> str:
    try:
        url = httpx.URL(value)
        local = url.host == "localhost" or ip_address(url.host).is_loopback
    except (httpx.InvalidURL, ValueError):
        local = False
    if (
        not local
        or url.scheme not in {"http", "https"}
        or url.userinfo
        or url.path != "/"
        or url.query
        or url.fragment
    ):
        raise argparse.ArgumentTypeError("must be a loopback HTTP(S) origin")
    return str(url).rstrip("/")


def _count(value: str) -> int:
    count = int(value)
    if not 30 <= count <= 100:
        raise argparse.ArgumentTypeError("must be between 30 and 100")
    return count


def _spacing(value: str) -> float:
    seconds = float(value)
    if not 0 <= seconds <= 60:
        raise argparse.ArgumentTypeError("must be between 0 and 60 seconds")
    return seconds


def _wait(value: str) -> float:
    seconds = float(value)
    if not 0 < seconds <= 900:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 900 seconds")
    return seconds


def register(actions: argparse._SubParsersAction) -> None:
    parser = actions.add_parser(
        "scenario", help="send Spanish and out-of-domain queries and verify a drift report"
    )
    parser.add_argument("--api-url", type=_local_url, default="http://127.0.0.1:8100")
    parser.add_argument(
        "--api-key-env", metavar="NAME", help="environment variable with the bearer key"
    )
    parser.add_argument(
        "--count", type=_count, help="number of asks (default 40 or the configured minimum)"
    )
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--spacing", type=_spacing, default=1.0, help="seconds between requests")
    parser.add_argument(
        "--wait", type=_wait, default=350.0, help="seconds to wait for the worker after sending"
    )
    parser.set_defaults(handler=_scenario)


def questions(count: int, seed: int) -> list[str]:
    """Shuffle the traffic within each group and alternate the two groups."""
    rng = random.Random(seed)
    spanish, unrelated = list(SPANISH), list(OUT_OF_DOMAIN)
    rng.shuffle(spanish)
    rng.shuffle(unrelated)
    return [(spanish if i % 2 == 0 else unrelated)[(i // 2) % len(spanish)] for i in range(count)]


def _active_index(conn) -> tuple[str, str]:
    row = conn.execute(_ACTIVE).fetchone()
    if row is None:
        raise ScenarioError("the database has no active index")
    return row["version"], row["embed_model"]


def _reference_version(settings: Settings, version: str, model: str) -> str:
    record = read_reference_record(settings.drift_dir)
    versions = record.get("versions")
    digest = versions.get("embed_model_digest") if isinstance(versions, dict) else None
    return load_reference(
        settings.drift_dir, index_version=version, embed_model=model, embed_model_digest=digest
    ).reference_version


def _ready(client: httpx.Client) -> None:
    response = client.get("/readyz", timeout=5.0)
    try:
        body = response.json()
    except ValueError:
        response.raise_for_status()
        raise
    providers = body.get("providers") if isinstance(body, dict) else None
    has_ollama = isinstance(providers, list) and "ollama" in providers
    if response.status_code == 503 and isinstance(body, dict):
        unavailable = [check for check in ("database", "index", "warm") if body.get(check) is False]
        if not has_ollama:
            unavailable.append("Ollama")
        if unavailable:
            raise ScenarioError(f"API is not ready ({', '.join(unavailable)})")
    response.raise_for_status()
    if not has_ollama:
        raise ScenarioError("Ollama is unavailable in API readiness")


def _send(client: httpx.Client, args: argparse.Namespace, count: int, version: str) -> list[str]:
    request_ids = []
    run = uuid.uuid4().hex
    for number, question in enumerate(questions(count, args.seed), start=1):
        request_id = f"{DEMO_REQUEST_PREFIX}{run}-{number:03d}"
        response = client.post(
            "/v1/ask",
            json={"question": question, "provider": "ollama"},
            headers={"X-Request-ID": request_id},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or body.get("request_id") != request_id:
            raise ScenarioError(f"ask {number} did not preserve the request ID")
        if body.get("index_version") != version:
            raise ScenarioError(f"ask {number} used a different index version")
        if body.get("provider") not in (None, "ollama"):
            raise ScenarioError(f"ask {number} failed over from Ollama")
        request_ids.append(request_id)
        print(f"Accepted {number}/{count} requests", file=sys.stderr, flush=True)
        if number < count and args.spacing:
            time.sleep(args.spacing)
    return request_ids


def _wait_for_report(conn, settings, index, ref_version, request_ids, wait_s):
    deadline = time.monotonic() + wait_s
    read_at = None
    matching = 0
    while True:
        if _active_index(conn) != index:
            raise ScenarioError("the active index changed during the scenario")
        window = conn.execute(_WINDOW, (request_ids, index[0], settings.drift_window)).fetchone()
        matching = window["matching"]
        if matching < settings.drift_min_window:
            read_at = None
        else:
            if read_at is None:
                # Take the cutoff from Postgres only after asynchronous request writes arrived.
                read_at = window["read_at"]
            report = conn.execute(_REPORT, (read_at, ref_version, *index)).fetchone()
            if report is not None and matching <= report["window_n"] <= settings.drift_window:
                return report, matching
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(POLL_SECONDS, remaining))
    raise ScenarioError(
        f"no fresh report within {wait_s:g} s; {matching} scenario requests in the active window "
        f"(need {settings.drift_min_window})"
    )


def _print_report(report: dict, *, matching: int, version: str, ref_version: str) -> int:
    print(
        f"Drift report {report['id']}: index={version}, reference={ref_version}, "
        f"window={report['window_n']}, recent scenario requests={matching}"
    )
    exceeded = set()
    for method in STATISTICS:
        score, threshold = report[method], report["thresholds"][method]
        if not (math.isfinite(score) and math.isfinite(threshold)):
            raise ScenarioError("the worker stored a non-finite drift score or threshold")
        if score > threshold:
            exceeded.add(method)
        print(f"{method}: {score:.6f} (threshold {threshold:.6f})")
    alerting = set(report["alerting"])
    if alerting != exceeded:
        raise ScenarioError("the worker's alert flags do not match its scores and thresholds")
    print(f"Thresholds exceeded: {', '.join(sorted(alerting)) or 'none'}")
    missing = EXPECTED_SIGNALS - alerting
    if missing:
        raise ScenarioError(f"scenario did not exceed thresholds for {', '.join(sorted(missing))}")
    return 0


def _scenario(args: argparse.Namespace) -> int:
    try:
        settings = Settings()
        count = args.count or max(40, settings.drift_min_window)
        if count < settings.drift_min_window:
            raise ScenarioError(
                f"--count must reach the configured minimum ({settings.drift_min_window})"
            )
        key = os.environ.get(args.api_key_env) if args.api_key_env else None
        if args.api_key_env and not key:
            raise ScenarioError("the nominated bearer-key environment variable is empty")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        with (
            psycopg.connect(
                settings.database_url, connect_timeout=5, autocommit=True, row_factory=dict_row
            ) as conn,
            httpx.Client(base_url=args.api_url, headers=headers, trust_env=False) as client,
        ):
            conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
            conn.execute("SET statement_timeout = 2000")
            index = _active_index(conn)
            ref_version = _reference_version(settings, *index)
            _ready(client)
            request_ids = _send(client, args, count, index[0])
            print("Waiting for a fresh drift report", file=sys.stderr, flush=True)
            report, matching = _wait_for_report(
                conn, settings, index, ref_version, request_ids, args.wait
            )
            return _print_report(
                report, matching=matching, version=index[0], ref_version=ref_version
            )
    except ScenarioError as exc:
        detail = str(exc)
    except httpx.HTTPStatusError as exc:
        detail = f"{exc.request.url.path} returned HTTP {exc.response.status_code}"
    except httpx.HTTPError as exc:
        detail = f"API request failed ({type(exc).__name__})"
    except psycopg.Error as exc:
        detail = f"database read failed ({type(exc).__name__})"
    except DriftReferenceError:
        detail = "the local drift reference does not match the active index or could not be read"
    except ValidationError:
        detail = "invalid RAGWatch settings"
    except (KeyError, TypeError, ValueError):
        detail = "unreadable API response or drift report"
    print(f"error: {detail}", file=sys.stderr)
    return 1
