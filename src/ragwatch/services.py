"""Wire the application from Settings: database, index, retriever, providers and pipeline."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx
from opentelemetry import trace

from ragwatch.config import Settings
from ragwatch.db import ensure_schema, open_pool
from ragwatch.faults import StageFaults, faults_from_settings
from ragwatch.generation.limits import CircuitBreaker, QuotaGuard, TokenBucket
from ragwatch.generation.pricing import Price, load_pricing, price_for
from ragwatch.generation.prompts import load_prompt
from ragwatch.generation.providers.base import Provider
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.generation.providers.nim import NimProvider
from ragwatch.generation.providers.ollama import OllamaProvider
from ragwatch.generation.providers.openai_compatible import OmniRouteProvider
from ragwatch.generation.router import ProviderRouter, ProviderSlot
from ragwatch.index.embed import Embedder, make_embedder
from ragwatch.index.holder import IndexHolder, NoActiveIndex
from ragwatch.index.store import IndexStore
from ragwatch.observability.metrics import Metrics, reranker_label
from ragwatch.observability.probe import DependencyProbe, http_ok
from ragwatch.observability.tracing import Telemetry
from ragwatch.pipeline import AskResult, RagPipeline
from ragwatch.request_log import JudgeSampler, RequestLog
from ragwatch.retrieval.config import RetrievalConfig, load_retrieval_config
from ragwatch.retrieval.hybrid import HybridRetriever
from ragwatch.retrieval.rerank import Reranker, build_reranker
from ragwatch.warmup import ModelKeeper, WarmTarget

log = logging.getLogger(__name__)


class RequestLogLike(Protocol):
    def submit(self, result: AskResult) -> None: ...

    def add_feedback(self, request_id: str, rating: str, reason: str | None) -> str | None:
        """The rated request's variant, or None for an unknown request."""


def _always_true() -> bool:
    return True


@dataclass
class Services:
    settings: Settings
    pipeline: RagPipeline
    router: ProviderRouter
    request_log: RequestLogLike
    db_ready: Callable[[], bool]
    index_ready: Callable[[], bool]
    warm_ready: Callable[[], bool] = _always_true
    metrics: Metrics = field(default_factory=Metrics)
    telemetry: Telemetry = field(default_factory=Telemetry)  # disabled unless given one
    faults: StageFaults = field(default_factory=StageFaults)  # none unless a drill sets them
    closers: list[Callable[[], None]] = field(default_factory=list)

    def close(self) -> None:
        for closer in reversed(self.closers):
            try:
                closer()
            except Exception:
                log.exception("error while closing a service")


def reranker_from(
    config: RetrievalConfig, settings: Settings, name: str | None = None
) -> Reranker | None:
    """The reranker `config` names, or `name`, built with the config's variant, maximum input
    length and batch size from the model cache in `settings`; None for "none"."""
    return build_reranker(
        name or config.reranker,
        settings.model_cache_dir,
        variant=config.rerank_variant,
        max_length=config.rerank_max_length,
        batch_size=config.rerank_batch_size,
    )


def build_router(
    settings: Settings, *, tracer: trace.Tracer | None = None, capture_content: bool = False
) -> ProviderRouter:
    pricing = load_pricing(settings.pricing_config)

    def metered_slot(
        provider: Provider, *, rpm: float, daily_requests: int, daily_cost_usd: float | None
    ) -> ProviderSlot:
        return ProviderSlot(
            provider,
            CircuitBreaker(),
            price_for(pricing, provider.name, provider.model),
            limiter=TokenBucket(rpm, burst=5),
            quota=QuotaGuard(daily_requests, daily_cost_usd),
        )

    def make_slot(name: str) -> ProviderSlot | None:
        if name == "ollama":
            provider = OllamaProvider(
                settings.ollama_url,
                settings.ollama_model,
                num_ctx=settings.ollama_num_ctx,
                keep_alive=settings.ollama_keep_alive,
            )
            price = price_for(pricing, "ollama", settings.ollama_model)
            return ProviderSlot(provider, CircuitBreaker(), price)
        if name == "omniroute":
            if not settings.omniroute_key:
                log.info(
                    "RAGWATCH_OMNIROUTE_API_KEY is not set; the OmniRoute provider is disabled"
                )
                return None
            return metered_slot(
                OmniRouteProvider(
                    settings.omniroute_base_url, settings.omniroute_model, settings.omniroute_key
                ),
                rpm=settings.omniroute_rpm,
                daily_requests=settings.omniroute_daily_requests,
                daily_cost_usd=settings.omniroute_daily_cost_usd,
            )
        if name == "nim":
            if not settings.nim_key:
                log.warning("NVIDIA_API_KEY is not set; the NIM provider is disabled")
                return None
            provider = NimProvider(
                settings.nim_base_url,
                settings.nim_model,
                settings.nim_key,
                chat_template_kwargs=settings.nim_chat_template_kwargs,
            )
            return metered_slot(
                provider,
                rpm=settings.nim_rpm,
                daily_requests=settings.nim_daily_requests,
                daily_cost_usd=settings.nim_daily_cost_usd,
            )
        return ProviderSlot(FakeProvider(), CircuitBreaker(), Price())

    slots: dict[str, ProviderSlot] = {}
    for name in (settings.primary_provider, settings.secondary_provider):
        if name == "none" or name in slots:
            continue
        slot = make_slot(name)
        if slot is not None:
            slots[name] = slot
    if not slots:
        raise RuntimeError("no generation provider is configured")
    primary = settings.primary_provider if settings.primary_provider in slots else next(iter(slots))
    return ProviderRouter(
        slots,
        primary=primary,
        failover=len(slots) > 1,
        tracer=tracer,
        capture_content=capture_content,
    )


def dependency_checks(
    settings: Settings,
    router: ProviderRouter,
    postgres_ping: Callable[[], bool],
    client: httpx.Client,
) -> dict[str, Callable[[], bool]]:
    """What the dependency probe checks: only what this service uses, like _warm_targets.

    Postgres always, Ollama when it embeds or generates, and the models list of each configured
    remote generator. OmniRoute's list can require authentication; NIM's list is public.
    """
    checks: dict[str, Callable[[], bool]] = {"postgres": postgres_ping}
    if settings.embedder == "ollama" or "ollama" in router.slots:
        version = f"{settings.ollama_url.rstrip('/')}/api/version"
        checks["ollama"] = functools.partial(http_ok, client, version)
    if "omniroute" in router.slots:
        models = f"{settings.omniroute_base_url.rstrip('/')}/models"
        checks["omniroute"] = functools.partial(
            http_ok, client, models, headers={"Authorization": f"Bearer {settings.omniroute_key}"}
        )
    if "nim" in router.slots:
        models = f"{settings.nim_base_url.rstrip('/')}/models"
        checks["nim"] = functools.partial(http_ok, client, models)
    return checks


def _start_dependency_probe(
    settings: Settings,
    router: ProviderRouter,
    postgres_ping: Callable[[], bool],
    metrics: Metrics,
) -> list[Callable[[], None]]:
    """Start the probe; returns its closers, which run in reverse: probe, then client."""
    client = httpx.Client()
    checks = dependency_checks(settings, router, postgres_ping, client)
    probe = DependencyProbe(checks, metrics.set_dependency)
    probe.start()
    return [client.close, probe.stop]


def _active_index_version(holder: IndexHolder) -> str:
    try:
        return holder.current().version.version
    except NoActiveIndex:
        return "none"


def _warm_targets(
    settings: Settings, embedder: Embedder, router: ProviderRouter
) -> list[WarmTarget]:
    """The models that must stay resident in Ollama: only what is actually Ollama-backed."""
    targets = []
    if settings.embedder == "ollama":
        targets.append(WarmTarget("embedder", settings.embed_model, embedder.warm_up))
    if "ollama" in router.slots:
        provider = router.slots["ollama"].provider
        targets.append(WarmTarget("ollama", settings.ollama_model, provider.warm_up))
    return targets


def build_services(
    settings: Settings,
    *,
    warm_up: Literal["background", "sync", "off"] = "background",
    telemetry: Telemetry | None = None,
) -> Services:
    """Wire the services. `telemetry` traces them (the API's, from build_telemetry); without
    it nothing is traced. The services own it from here: closing them shuts it down, last."""
    if warm_up not in ("background", "sync", "off"):
        raise ValueError(f"unknown warm_up mode {warm_up!r}")
    telemetry = telemetry if telemetry is not None else Telemetry()
    tracer = telemetry.tracer
    faults = faults_from_settings(settings)  # a drill's injected delays, logged at WARNING
    config = load_retrieval_config(settings.retrieval_config)
    ensure_schema(settings.database_url)
    pool = open_pool(settings.database_url)
    store = IndexStore(pool)
    embedder = make_embedder(
        settings.embedder,
        ollama_url=settings.ollama_url,
        model=settings.embed_model,
        keep_alive=settings.ollama_keep_alive,
        query_timeout_s=config.timeouts.embed_s,
    )
    holder = IndexHolder(
        store,
        embed_model=embedder.model,
        k1=config.bm25_k1,
        b=config.bm25_b,
        poll_seconds=settings.index_poll_seconds,
    )
    try:
        holder.refresh()
    except Exception:
        log.exception("could not load the active index")
    holder.start()
    try:
        reranker = reranker_from(config, settings)
    except Exception:
        log.exception("reranker %r is unavailable; answering without reranking", config.reranker)
        reranker = None
    capture = telemetry.capture_content
    router = build_router(settings, tracer=tracer, capture_content=capture)
    request_log = RequestLog(pool, judge_sampler=JudgeSampler(settings.judge_sample_rate))
    retriever = HybridRetriever(
        holder.current,
        store,
        embedder,
        config,
        reranker,
        tracer=tracer,
        capture_content=capture,
        faults=faults,
    )
    prompt = load_prompt(settings.prompts_dir)
    pipeline = RagPipeline(
        retriever,
        router,
        prompt,
        config,
        request_log,
        release=settings.release,
        variant=settings.variant,
        tracer=tracer,
        capture_content=capture,
        faults=faults,
    )
    metrics = Metrics()
    metrics.watch_router(router)
    metrics.set_build_info(
        release=settings.release,
        variant=settings.variant,
        prompt_version=prompt.version,
        reranker=reranker_label(config, reranker),
        index_version=functools.partial(_active_index_version, holder),
    )
    # Closed in reverse: the telemetry last, so that it still flushes what the others log.
    closers = [telemetry.shutdown, pool.close, request_log.close, holder.stop]
    warm_ready: Callable[[], bool] = _always_true
    if warm_up != "off":
        keeper = ModelKeeper(
            settings.ollama_url,
            _warm_targets(settings, embedder, router),
            interval_s=settings.warm_check_seconds,
        )
        warm_ready = keeper.ready
        if warm_up == "sync":
            # Run in the calling thread: `ragwatch ask` must not issue its request until
            # both models are loaded. On a GPU with little spare memory, a request that
            # races the model loads misses the embed/TTFT budgets (dense_skipped,
            # generation_failed).
            keeper.check_once()
            keeper.stop()  # no thread to join: only closes its HTTP client; ready() is kept
        else:  # "background": keep the models resident for the life of the service
            keeper.start()
            closers.append(keeper.stop)
    if warm_up == "background":
        # Only a long-running service probes its dependencies: the CLI's "sync" services
        # answer one question and close.
        closers.extend(_start_dependency_probe(settings, router, store.ping, metrics))

    return Services(
        settings=settings,
        pipeline=pipeline,
        router=router,
        request_log=request_log,
        db_ready=store.ping,
        index_ready=holder.ready,
        warm_ready=warm_ready,
        metrics=metrics,
        telemetry=telemetry,
        faults=faults,
        closers=closers,
    )
