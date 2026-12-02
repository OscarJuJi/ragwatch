import logging
import os
import threading
from pathlib import Path

import httpx
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client.openmetrics.parser import text_string_to_metric_families

from ragwatch import services as services_module
from ragwatch.config import Settings
from ragwatch.generation.providers.base import Usage
from ragwatch.index.embed import HashingEmbedder
from ragwatch.observability.tracing import Telemetry
from ragwatch.retrieval.config import RetrievalConfig
from ragwatch.services import build_router, reranker_from
from tests.support.retrieval import build_sample_index
from tests.support.stores import InMemoryIndexStore


def test_without_an_omniroute_key_the_default_router_only_uses_ollama(monkeypatch):
    monkeypatch.delenv("RAGWATCH_OMNIROUTE_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    router = build_router(Settings(_env_file=None))
    assert list(router.slots) == ["ollama"] and router.primary == "ollama" and not router.failover


def test_omniroute_is_the_default_secondary_with_quota_and_model_pricing(tmp_path):
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text("omniroute/ragwatch-backup: {input: 0.50, output: 2.00}\n", encoding="utf-8")
    router = build_router(
        Settings(
            _env_file=None,
            pricing_config=pricing,
            omniroute_api_key="gateway-test",
            omniroute_model="ragwatch-backup",
            omniroute_daily_requests=10,
            omniroute_daily_cost_usd=1.0,
        )
    )
    assert list(router.slots) == ["ollama", "omniroute"] and router.failover
    slot = router.slots["omniroute"]
    assert slot.provider.name == "omniroute" and slot.provider.model == "ragwatch-backup"
    assert slot.limiter is not None
    assert slot.quota.remaining_requests == 10 and slot.quota.remaining_cost_usd == 1.0
    assert slot.price.cost(Usage(1_000_000, 1_000_000)) == 2.5


def test_with_a_nim_key_nim_is_limited_and_used_for_failover(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    router = build_router(Settings(_env_file=None, secondary_provider="nim"))
    assert list(router.slots) == ["ollama", "nim"] and router.failover
    nim = router.slots["nim"]
    assert nim.limiter is not None and nim.quota.remaining_requests == 2000
    assert nim.provider.chat_template_kwargs == {"enable_thinking": False}


def test_fake_provider_for_ci(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    router = build_router(
        Settings(_env_file=None, primary_provider="fake", secondary_provider="none")
    )
    assert list(router.slots) == ["fake"]


class NullPool:
    def close(self):
        pass


@pytest.fixture
def probes(monkeypatch):
    """Record the dependency probes build_services creates instead of running them."""
    created = []

    class RecordingProbe:
        def __init__(self, checks, report, *, interval_s=15.0):
            self.checks = dict(checks)
            self.report = report
            self.interval_s = interval_s
            self.calls = []
            # The HTTP client the checks share, and whether it was already closed at stop().
            clients = [a for c in self.checks.values() for a in getattr(c, "args", ())]
            self.http_clients = list(
                {id(c): c for c in clients if isinstance(c, httpx.Client)}.values()
            )
            self.clients_closed_at_stop = None
            created.append(self)

        def start(self):
            self.calls.append("start")

        def stop(self):
            self.calls.append("stop")
            self.clients_closed_at_stop = [client.is_closed for client in self.http_clients]

    monkeypatch.setattr(services_module, "DependencyProbe", RecordingProbe)
    return created


@pytest.fixture
def offline(monkeypatch, tmp_path, probes):
    """Run build_services without Postgres or Ollama, recording the model keepers it creates."""
    for name in list(os.environ):
        if name.startswith("RAGWATCH_") or name == "NVIDIA_API_KEY":
            monkeypatch.delenv(name, raising=False)
    keepers = []

    class RecordingKeeper:
        def __init__(self, ollama_url, targets, *, interval_s=15.0, client=None):
            self.ollama_url = ollama_url
            self.targets = list(targets)
            self.interval_s = interval_s
            self.calls = []
            self.check_threads = []
            keepers.append(self)

        def check_once(self):
            self.calls.append("check_once")
            self.check_threads.append(threading.current_thread())
            return False

        def ready(self):
            return False

        def start(self):
            self.calls.append("start")

        def stop(self):
            self.calls.append("stop")

    monkeypatch.setattr(services_module, "ensure_schema", lambda conninfo: None)
    monkeypatch.setattr(services_module, "open_pool", lambda conninfo, **kwargs: NullPool())
    monkeypatch.setattr(services_module, "IndexStore", lambda pool: InMemoryIndexStore())
    monkeypatch.setattr(services_module, "ModelKeeper", RecordingKeeper)
    retrieval = tmp_path / "retrieval.yaml"
    retrieval.write_text("rerank: {model: none}\n", encoding="utf-8")

    def build(warm_up, telemetry=None, **overrides):
        settings = Settings(_env_file=None, retrieval_config=retrieval, **overrides)
        return services_module.build_services(settings, warm_up=warm_up, telemetry=telemetry)

    return build, keepers


def test_background_warm_up_starts_a_keeper_that_drives_readiness(offline):
    build, keepers = offline
    services = build("background", warm_check_seconds=7.5)
    try:
        (keeper,) = keepers
        assert keeper.calls == ["start"]
        assert (keeper.ollama_url, keeper.interval_s) == ("http://127.0.0.1:11434", 7.5)
        assert keeper.targets[1].warm_up == services.router.slots["ollama"].provider.warm_up
        assert services.warm_ready() is False  # the keeper's verdict, not a one-shot flag
    finally:
        services.close()
    assert keeper.calls == ["start", "stop"]


def test_sync_warm_up_checks_once_in_the_calling_thread(offline):
    build, keepers = offline
    services = build("sync")
    (keeper,) = keepers
    assert keeper.calls == ["check_once", "stop"]  # no thread to join: stop() frees its client
    services.close()
    assert keeper.calls == ["check_once", "stop"]
    assert keeper.check_threads == [threading.current_thread()]
    assert services.warm_ready() is False


def test_without_warm_up_there_is_no_keeper_and_readiness_ignores_models(offline):
    build, keepers = offline
    services = build("off")
    services.close()
    assert keepers == [] and services.warm_ready() is True


@pytest.mark.parametrize(("overrides", "rate"), [({}, 0.2), ({"judge_sample_rate": 0.35}, 0.35)])
def test_the_request_log_samples_answers_for_the_judge_at_the_configured_rate(
    offline, overrides, rate
):
    build, _ = offline
    services = build("off", **overrides)
    services.close()
    assert services.request_log.judge_sampler.rate == rate


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, [("embedder", "qwen3-embedding:0.6b"), ("ollama", "qwen3:8b")]),
        ({"embedder": "hashing"}, [("ollama", "qwen3:8b")]),
        (
            {"primary_provider": "fake", "secondary_provider": "none"},
            [("embedder", "qwen3-embedding:0.6b")],
        ),
        ({"embedder": "hashing", "primary_provider": "fake", "secondary_provider": "none"}, []),
    ],
)
def test_the_keeper_watches_only_ollama_backed_models(offline, overrides, expected):
    build, keepers = offline
    build("sync", **overrides).close()
    (keeper,) = keepers
    assert [(target.label, target.model) for target in keeper.targets] == expected


def test_the_reranker_is_built_with_the_configured_variant_and_input_shape(
    offline, tmp_path, monkeypatch
):
    build, _ = offline
    (tmp_path / "retrieval.yaml").write_text(
        "rerank: {model: minilm, variant: int8, max_length: 256, batch_size: 20}\n",
        encoding="utf-8",
    )
    calls = []
    monkeypatch.setattr(
        services_module,
        "build_reranker",
        lambda name, cache_dir, **options: calls.append((name, cache_dir, options)),
    )
    build("off").close()
    assert calls == [
        (
            "minilm",
            Settings(_env_file=None).model_cache_dir,
            {"variant": "int8", "max_length": 256, "batch_size": 20},
        )
    ]


def test_reranker_from_builds_the_configured_reranker_or_another_one_with_its_settings(
    monkeypatch,
):
    calls = []

    def recording_build(name, cache_dir, **options):
        calls.append((name, cache_dir, options))
        return f"reranker {name}"

    monkeypatch.setattr(services_module, "build_reranker", recording_build)
    config = RetrievalConfig(
        reranker="none", rerank_variant="fp32", rerank_max_length=128, rerank_batch_size=5
    )
    settings = Settings(_env_file=None, model_cache_dir=Path("models"))
    assert reranker_from(config, settings) == "reranker none"
    # The MiniLM ablation of `eval run` reranks even when the config names no reranker.
    assert reranker_from(config, settings, name="minilm") == "reranker minilm"
    options = {"variant": "fp32", "max_length": 128, "batch_size": 5}
    assert calls == [("none", Path("models"), options), ("minilm", Path("models"), options)]


def test_a_background_service_probes_its_dependencies_until_it_is_closed(offline, probes):
    build, _ = offline
    services = build("background")
    try:
        (probe,) = probes
        assert probe.calls == ["start"] and probe.interval_s == 15.0
        assert set(probe.checks) == {"postgres", "ollama"}  # no NIM key in this environment
        probe.report("ollama", False)  # into the service's own metrics
        up = services.metrics.registry.get_sample_value(
            "rag_dependency_up", {"dependency": "ollama"}
        )
        assert up == 0
    finally:
        services.close()
    assert probe.calls == ["start", "stop"]


@pytest.mark.parametrize("warm_up", ["sync", "off"])
def test_one_shot_services_do_not_probe(offline, probes, warm_up):
    build, _ = offline
    build(warm_up).close()
    assert probes == []


def test_service_metrics_describe_the_build_and_read_the_router(offline):
    build, _ = offline
    services = build("off", release="abc1234", variant="canary")
    try:
        body, _ = services.metrics.render("application/openmetrics-text; version=1.0.0")
    finally:
        services.close()
    families = {f.name: f for f in text_string_to_metric_families(body.decode("utf-8"))}
    (info,) = families["rag_build_info"].samples
    prompt_version = info.labels.pop("prompt_version")
    assert prompt_version.startswith("answer/v1@")
    assert info.labels == {
        "release": "abc1234",
        "variant": "canary",
        "index_version": "none",  # no active index in the empty store
        "reranker": "none",
    }
    states = {s.labels["provider"]: s.value for s in families["llm_circuit_state"].samples}
    assert states == {"ollama": 0.0}


def test_the_probe_stops_before_its_http_client_closes(offline, probes):
    build, _ = offline
    services = build("background")
    (probe,) = probes
    (client,) = probe.http_clients
    assert not client.is_closed
    services.close()
    assert probe.clients_closed_at_stop == [False] and client.is_closed


class RecordingSpanExporter(InMemorySpanExporter):
    def __init__(self):
        super().__init__()
        self.shut_down = False

    def shutdown(self):
        self.shut_down = True
        super().shutdown()


def test_the_services_trace_with_their_telemetry_and_flush_it_on_close(offline, monkeypatch):
    build, _ = offline
    store, _ = build_sample_index(HashingEmbedder())
    monkeypatch.setattr(services_module, "IndexStore", lambda pool: store)
    exporter = RecordingSpanExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(BatchSpanProcessor(exporter))  # nothing exported before a flush
    telemetry = Telemetry(provider)
    services = build(
        "off", telemetry, embedder="hashing", primary_provider="fake", secondary_provider="none"
    )
    try:
        assert services.telemetry is telemetry
        services.pipeline.ask("Is emotion recognition in the workplace prohibited?")
        assert exporter.get_finished_spans() == ()
    finally:
        services.close()
    names = {span.name for span in exporter.get_finished_spans()}
    assert {"embed_query", "bm25_search", "generate", "chat fake-1", "check_answer"} <= names
    assert exporter.shut_down


def test_without_telemetry_the_services_record_nothing(offline):
    build, _ = offline
    services = build("off")
    try:
        assert services.telemetry.tracer_provider is None
        assert services.telemetry.log_handler is None
    finally:
        services.close()


def test_the_services_inject_the_configured_stage_delay_and_warn_about_it(
    offline, monkeypatch, caplog
):
    build, _ = offline
    store, _ = build_sample_index(HashingEmbedder())
    monkeypatch.setattr(services_module, "IndexStore", lambda pool: store)
    with caplog.at_level(logging.INFO):
        services = build(
            "off",
            embedder="hashing",
            primary_provider="fake",
            secondary_provider="none",
            fault_stage_delay_ms="fuse=50",
        )
    try:
        assert services.faults.stage_delay_ms == {"fuse": 50}
        result = services.pipeline.ask("Is emotion recognition in the workplace prohibited?")
        assert result.stage_seconds["fuse"] >= 0.05
    finally:
        services.close()
    warnings = [r for r in caplog.records if r.name == "ragwatch.faults"]
    assert [r.levelno for r in warnings] == [logging.WARNING]


def test_without_the_setting_the_services_inject_nothing(offline):
    build, _ = offline
    services = build("off")
    try:
        assert not services.faults.active
    finally:
        services.close()
