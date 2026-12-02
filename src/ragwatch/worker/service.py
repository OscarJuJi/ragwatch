"""The worker process (design §3, §9): its wiring, its run and its stop signals.

`ragwatch worker` builds the worker (schema, connection pool, jobs, HTTP server), runs its
scheduler until SIGTERM or SIGINT. The job in flight finishes before the HTTP server, database
pool, model client and telemetry are closed. Compose's worker grace period covers an admitted
judge attempt, which can make two individually timed model calls.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable

import httpx
import psycopg
from psycopg_pool import ConnectionPool

from ragwatch.config import Settings
from ragwatch.db import ensure_schema, open_pool, ping
from ragwatch.generation.judge import JUDGE_EXTRACT_SCHEMA, JUDGE_VERIFY_SCHEMA, FaithfulnessJudge
from ragwatch.generation.limits import CircuitBreaker
from ragwatch.generation.pricing import Price
from ragwatch.generation.providers.base import GenerationLimits, GenerationResult
from ragwatch.generation.providers.ollama import OllamaProvider
from ragwatch.generation.router import ProviderRouter, ProviderSlot, RoutedResult
from ragwatch.index.embed import EmbeddingError, HashingEmbedder, OllamaEmbedder
from ragwatch.index.store import IndexStore
from ragwatch.observability.logs import configure_logging
from ragwatch.observability.tracing import Telemetry, build_telemetry
from ragwatch.retrieval.config import load_retrieval_config
from ragwatch.worker.drift_job import DriftJob
from ragwatch.worker.http import WorkerHttpServer
from ragwatch.worker.jobs import JudgeJob
from ragwatch.worker.judge_queue import JudgeQueue
from ragwatch.worker.metrics import WorkerMetrics
from ragwatch.worker.retention import RetentionJob, RetentionPolicy
from ragwatch.worker.scheduler import Job, Scheduler

log = logging.getLogger(__name__)

SERVICE_NAME = "ragwatch-worker"
JOB_NAMES = ("judge", "drift", "retention")
JUDGE_INTERVAL_S = 30.0
JUDGE_MAX_TOKENS = 600
DRIFT_INTERVAL_S = 300.0  # design §9: drift is computed every 5 minutes
RETENTION_INTERVAL_S = 86400.0  # daily
# The jobs run one after another and the readiness check has a thread of its own.
POOL_MAX_SIZE = 3
READY_TIMEOUT_S = 2.0
# The database may still be starting when the worker does (compose starts the services together).
# The schema and the pool are retried as a unit: 6 attempts, waiting 1, 2, 4, 8 and 10 s between
# them, 25 s of waiting in all. An attempt can run longer than its waits: each lock of the schema
# waits at most 5 s and the pool at most 10 s.
START_ATTEMPTS = 6
START_RETRY_DELAYS_S = (1.0, 2.0, 4.0, 8.0, 10.0)
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT)


def database_ready(pool: ConnectionPool) -> bool:
    """Whether the database answers, within READY_TIMEOUT_S: the worker's readiness."""
    return ping(pool, READY_TIMEOUT_S)


class Worker:
    """A built worker: the scheduler of its jobs, its metrics, its HTTP server and its pool."""

    def __init__(
        self,
        scheduler: Scheduler,
        metrics: WorkerMetrics,
        http: WorkerHttpServer,
        pool: ConnectionPool,
        model_client: httpx.Client | None = None,
    ) -> None:
        self.scheduler = scheduler
        self.metrics = metrics
        self.http = http
        self.pool = pool
        self._model_client = model_client

    def run(self, stop: threading.Event) -> None:
        """Serve the HTTP endpoints and run the jobs until `stop` is set."""
        self.http.start()
        jobs = ", ".join(f"{job.name} every {job.interval_s:g} s" for job in self.scheduler.jobs)
        log.info("worker started: endpoints on port %d, jobs %s", self.http.port, jobs)
        try:
            self.scheduler.run(stop)
        finally:
            log.info("worker stopping")
            self.http.stop()

    def close(self) -> None:
        self.http.stop()
        self.pool.close()
        if self._model_client is not None:
            self._model_client.close()


def _open_database(settings: Settings, wait: Callable[[float], object]) -> ConnectionPool:
    """The schema, then the pool, retried as a unit while the database starts up. Only an
    OperationalError is retried (a refused connection, a database that is starting, a lock or a
    pool timeout); any other error propagates at once. A truthy return from `wait` is a stop
    request: the retrying ends and the error of the last attempt propagates."""
    attempt = 1
    while True:
        try:
            ensure_schema(settings.database_url)
            return open_pool(settings.database_url, max_size=POOL_MAX_SIZE)
        except psycopg.OperationalError as exc:
            if attempt == START_ATTEMPTS:
                log.warning(
                    "the database is not ready: attempt %d of %d failed with %s, giving up",
                    attempt,
                    START_ATTEMPTS,
                    type(exc).__name__,
                )
                raise
            delay = START_RETRY_DELAYS_S[attempt - 1]
            log.warning(
                "the database is not ready: attempt %d of %d failed with %s, retrying in %g s",
                attempt,
                START_ATTEMPTS,
                type(exc).__name__,
                delay,
            )
            if wait(delay):  # Event.wait returns True once the stop is requested
                raise
            attempt += 1


def build_judge_generator(
    settings: Settings, client: httpx.Client, telemetry: Telemetry
) -> Callable[[str, str, dict[str, object]], GenerationResult]:
    """Build the same local, schema-bound calls for the worker and judge evaluation."""
    breaker = CircuitBreaker()
    limits = GenerationLimits(
        JUDGE_MAX_TOKENS, settings.judge_call_timeout_s, settings.judge_call_timeout_s
    )
    stages = []
    for schema in (JUDGE_EXTRACT_SCHEMA, JUDGE_VERIFY_SCHEMA):
        provider = OllamaProvider(
            settings.ollama_url,
            settings.judge_model,
            num_ctx=settings.ollama_num_ctx,
            keep_alive=settings.ollama_keep_alive,
            client=client,
            response_schema=schema,
        )
        router = ProviderRouter(
            {"ollama": ProviderSlot(provider, breaker, Price())},
            primary="ollama",
            failover=False,
            max_retry_after_s=0.0,
            tracer=telemetry.tracer,
            capture_content=telemetry.capture_content,
        )
        stages.append((schema, router))

    def generate(system: str, user: str, schema: dict[str, object]) -> GenerationResult:
        router = next(router for expected, router in stages if schema == expected)
        for event in router.generate(system, user, limits):
            if isinstance(event, RoutedResult):
                return event.result
        raise RuntimeError("judge router completed without a result")

    return generate


def _embedding_digest(settings: Settings, client: httpx.Client, model: str) -> str | None:
    if model == HashingEmbedder.model:
        return None
    embedder = OllamaEmbedder(settings.ollama_url, model, client=client)
    digest = embedder.provenance()["model_digest"]
    if not isinstance(digest, str) or not digest:
        raise EmbeddingError("the active embedding model has no Ollama digest")
    return digest


def build_worker(
    settings: Settings,
    *,
    host: str,
    port: int,
    telemetry: Telemetry | None = None,
    wait: Callable[[float], object] = time.sleep,
) -> Worker:
    """Create the schema if needed, open the pool and wire the jobs. `telemetry` traces the job
    runs; without it nothing is traced. The HTTP server binds `host:port` here (port 0 takes a
    free one) and serves once the worker runs. `wait` sleeps between the attempts of the start-up
    (START_RETRY_DELAYS_S); a truthy return from it stops the retrying."""
    telemetry = telemetry if telemetry is not None else Telemetry()
    pool = _open_database(settings, wait)
    client = None
    try:
        client = httpx.Client()
        metrics = WorkerMetrics(JOB_NAMES)
        policy = RetentionPolicy(settings.retention_days, settings.drift_retention_days)
        store = IndexStore(pool)
        retrieval = load_retrieval_config(settings.retrieval_config)
        judge = JudgeJob(
            queue=JudgeQueue(pool),
            metrics=metrics,
            store=store,
            judge=FaithfulnessJudge(settings.prompts_dir),
            generate=build_judge_generator(settings, client, telemetry),
            settings=settings,
            context_token_budget=retrieval.context_token_budget,
        )
        drift = DriftJob(
            pool=pool,
            metrics=metrics,
            store=store,
            drift_dir=settings.drift_dir,
            window_size=settings.drift_window,
            min_window=settings.drift_min_window,
            provenance=lambda model: _embedding_digest(settings, client, model),
        )
        jobs = [
            Job("judge", JUDGE_INTERVAL_S, judge),
            Job("drift", DRIFT_INTERVAL_S, drift),
            Job("retention", RETENTION_INTERVAL_S, RetentionJob(pool, metrics, policy)),
        ]
        scheduler = Scheduler(
            jobs,
            metrics,
            tracer=telemetry.tracer,
            capture_content=telemetry.capture_content,
        )
        http = WorkerHttpServer(
            host, port, render_metrics=metrics.render, ready=lambda: database_ready(pool)
        )
    except BaseException:
        pool.close()
        if client is not None:
            client.close()
        raise
    return Worker(scheduler, metrics, http, pool, client)


def _detach_plain_handlers() -> Callable[[], None]:
    """Take the plain-text stream handlers off the root logger; the returned function puts them
    back.

    `ragwatch <command>` starts with logging.basicConfig, whose one stderr handler prints
    "time level name: message". The worker logs JSON lines of its own (configure_logging), and
    with both every line would print twice.
    """
    root = logging.getLogger()
    plain = [handler for handler in root.handlers if type(handler) is logging.StreamHandler]
    for handler in plain:
        root.removeHandler(handler)

    def restore() -> None:
        for handler in plain:
            root.addHandler(handler)

    return restore


def run_worker(settings: Settings, *, host: str, port: int, stop: threading.Event) -> int:
    """Run the worker until `stop` is set; its exit code. Spans and logs go to the collector as
    the service ragwatch-worker (when export is on), and logs to stdout as JSON lines."""
    telemetry = build_telemetry(settings, service_name=SERVICE_NAME)
    restore_handlers = _detach_plain_handlers()
    restore_logging = configure_logging(
        release=settings.release, variant=settings.variant, handler=telemetry.log_handler
    )
    worker = None
    try:
        worker = build_worker(settings, host=host, port=port, telemetry=telemetry, wait=stop.wait)
        worker.run(stop)
    finally:
        if worker is not None:
            worker.close()
            log.info("worker stopped")
        telemetry.shutdown()
        restore_logging()
        restore_handlers()
    return 0


def install_stop_handlers(stop: threading.Event) -> Callable[[], None]:
    """Make SIGTERM (docker stop) and SIGINT (Ctrl+C) set `stop` instead of ending the process
    at once. Only the main thread can. Returns the function that puts the old handlers back."""

    def request_stop(signum: int, frame: object) -> None:
        stop.set()

    previous = {signum: signal.getsignal(signum) for signum in STOP_SIGNALS}
    for signum in STOP_SIGNALS:
        signal.signal(signum, request_stop)

    def restore() -> None:
        for signum, handler in previous.items():
            signal.signal(signum, handler if handler is not None else signal.SIG_DFL)

    return restore
