import logging
import time
from dataclasses import replace
from types import SimpleNamespace

import psycopg
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF
from prometheus_client.openmetrics.parser import text_string_to_metric_families

from ragwatch.generation.limits import CircuitBreaker, QuotaGuard, TokenBucket
from ragwatch.generation.pricing import Price
from ragwatch.generation.providers.base import ProviderError, Usage
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.generation.router import Attempt, ProviderRouter, ProviderSlot
from ragwatch.observability.metrics import UNMATCHED_ROUTE, Metrics, reranker_label, route_template
from ragwatch.retrieval.config import RetrievalConfig
from tests.support.api import make_client
from tests.support.pipeline import TEST_PROMPT, InMemoryRequestLog, make_pipeline

QUESTION = "Is emotion recognition in the workplace prohibited?"
# What Prometheus 3 sends with its default scrape protocols.
PROMETHEUS_ACCEPT = (
    "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,"
    "application/openmetrics-text;version=0.0.1;q=0.5,"
    "text/plain;version=1.0.0;escaping=allow-utf-8;q=0.4,"
    "text/plain;version=0.0.4;q=0.3,*/*;q=0.2"
)
PIPELINE_LABELS = {"provider", "model"}
# OpenMetrics family name -> (type, label names of its samples, "le" aside).
FAMILIES = {
    "http_requests": ("counter", {"route", "method", "status"}),
    "http_request_duration_seconds": ("histogram", {"route", "method", "status"}),
    "rag_request_time_to_first_token_seconds": ("histogram", {"provider"}),
    "rag_stage_duration_seconds": ("histogram", {"stage"}),
    "rag_retrieval_top_score": ("histogram", {"retriever"}),
    "rag_context_tokens": ("histogram", set()),
    "rag_degraded": ("counter", {"reason"}),
    "rag_answer_checks": ("counter", {"check", "result"}),
    "llm_requests": ("counter", {"provider", "model", "status"}),
    "llm_errors": ("counter", {"provider", "model", "error_type"}),
    "llm_time_to_first_token_seconds": ("histogram", PIPELINE_LABELS),
    "llm_generation_duration_seconds": ("histogram", PIPELINE_LABELS),
    "llm_tokens": ("counter", {"provider", "model", "direction"}),
    "llm_output_tokens_per_second": ("histogram", PIPELINE_LABELS),
    "llm_cost_usd": ("counter", PIPELINE_LABELS),
    "llm_failover": ("counter", {"provider"}),
    "llm_skipped": ("counter", {"provider", "reason"}),
    "llm_circuit_state": ("gauge", {"provider"}),
    "llm_quota_remaining": ("gauge", {"provider"}),
    "llm_quota_remaining_cost_usd": ("gauge", {"provider"}),
    "llm_ratelimit_wait_seconds": ("histogram", {"provider"}),
    "llm_prompt_truncated": ("counter", PIPELINE_LABELS),
    "rag_dependency_up": ("gauge", {"dependency"}),
    "rag_feedback": ("counter", {"rating", "variant"}),
    "rag_build_info": (
        "gauge",
        {"release", "variant", "index_version", "prompt_version", "reranker"},
    ),
}
LATENCY_FAMILIES = {
    "rag_request_time_to_first_token_seconds",
    "rag_stage_duration_seconds",
    "llm_time_to_first_token_seconds",
    "llm_generation_duration_seconds",
}


def down():
    return ProviderError("unavailable", "down")


def failover_router():
    """ollama fails; nim, behind a rate limiter and a daily quota, answers."""
    ollama = FakeProvider("ollama", model="qwen3:8b", errors=[down()])
    nim = FakeProvider("nim", model="nemotron", reply="Yes, it is prohibited [1].")
    slots = {
        "ollama": ProviderSlot(ollama, CircuitBreaker(), Price()),
        "nim": ProviderSlot(
            nim,
            CircuitBreaker(),
            Price(input_per_mtok=1.0, output_per_mtok=2.0),
            limiter=TokenBucket(25, burst=5),
            quota=QuotaGuard(2000, daily_cost_usd=2),
        ),
    }
    return ProviderRouter(slots, primary="ollama", sleep=lambda seconds: None)


def instrument(metrics, router, index_version=lambda: "v-test"):
    metrics.watch_router(router)
    metrics.set_build_info(
        release="test",
        variant="stable",
        prompt_version=TEST_PROMPT.version,
        reranker="none",
        index_version=index_version,
    )
    return metrics


def instrumented_client(metrics=None, **options):
    log = InMemoryRequestLog()
    pipeline = make_pipeline(request_log=log, router=failover_router())
    metrics = instrument(metrics or Metrics(), pipeline.router)
    client, _ = make_client(pipeline=pipeline, request_log=log, metrics=metrics, **options)
    return client, metrics


def scrape(metrics, accept=PROMETHEUS_ACCEPT):
    body, content_type = metrics.render(accept)
    return body.decode("utf-8"), content_type


def families_of(text):
    return {family.name: family for family in text_string_to_metric_families(text)}


def value(metrics, name, **labels):
    return metrics.registry.get_sample_value(name, labels)


def answered(*providers, **options):
    providers = providers or (FakeProvider("ollama", model="qwen3:8b", reply="Prohibited [1]."),)
    return make_pipeline(*providers, **options).ask(QUESTION)


@pytest.fixture
def tracer():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return SimpleNamespace(tracer=provider.get_tracer("tests"), exporter=exporter)


def exemplars(text):
    """{family name: [exemplar label dicts]} of an OpenMetrics exposition."""
    found = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.exemplar is not None:
                found.setdefault(family.name, []).append(sample.exemplar.labels)
    return found


# The exposition


def test_the_exposition_after_a_request_has_every_family_with_its_labels():
    client, metrics = instrumented_client()
    metrics.set_dependency("postgres", True)
    with client:
        ask = client.post("/v1/ask", json={"question": QUESTION})
        rated = client.post(
            "/v1/feedback", json={"request_id": ask.json()["request_id"], "rating": "up"}
        )
        response = client.get("/metrics", headers={"Accept": PROMETHEUS_ACCEPT})
    assert ask.status_code == 200 and ask.json()["provider"] == "nim"
    assert rated.status_code == 204 and response.status_code == 200
    families = families_of(response.text)
    assert set(FAMILIES) <= set(families)
    for name, (kind, labels) in FAMILIES.items():
        assert families[name].type == kind, name
        assert families[name].samples, name
        for sample in families[name].samples:
            assert set(sample.labels) - {"le"} == labels, (name, sample)


def test_a_failed_over_request_is_recorded_from_its_result_and_attempts():
    client, metrics = instrumented_client()
    with client:
        body = client.post("/v1/ask", json={"question": QUESTION}).json()
        client.post("/v1/feedback", json={"request_id": body["request_id"], "rating": "down"})
    llm = {"provider": "nim", "model": "nemotron"}
    assert value(metrics, "http_requests_total", route="/v1/ask", method="POST", status="200") == 1
    assert value(metrics, "llm_requests_total", provider="ollama", model="qwen3:8b", status="error")
    assert value(metrics, "llm_requests_total", **llm, status="ok") == 1
    errors = value(
        metrics, "llm_errors_total", provider="ollama", model="qwen3:8b", error_type="unavailable"
    )
    assert errors == 1
    assert value(metrics, "llm_failover_total", provider="ollama") == 1
    assert value(metrics, "llm_failover_total", provider="nim") == 0
    usage = body["usage"]
    assert value(metrics, "llm_tokens_total", **llm, direction="input") == usage["input_tokens"]
    assert value(metrics, "llm_tokens_total", **llm, direction="output") == usage["output_tokens"]
    assert body["cost_usd"] > 0
    assert value(metrics, "llm_cost_usd_total", **llm) == pytest.approx(body["cost_usd"])
    assert value(metrics, "llm_ratelimit_wait_seconds_count", provider="nim") == 1
    assert value(metrics, "llm_ratelimit_wait_seconds_count", provider="ollama") is None
    assert value(metrics, "rag_feedback_total", rating="down", variant="stable") == 1
    assert value(metrics, "rag_answer_checks_total", check="citation_valid", result="true") == 1
    assert value(metrics, "rag_answer_checks_total", check="refusal", result="false") == 1


def test_values_come_from_the_ask_result():
    metrics = Metrics()
    result = answered()
    metrics.record_ask(result)
    for stage, seconds in result.stage_seconds.items():
        assert value(metrics, "rag_stage_duration_seconds_count", stage=stage) == 1
        assert value(metrics, "rag_stage_duration_seconds_sum", stage=stage) == seconds
    for retriever, score in result.top_scores.items():
        assert value(metrics, "rag_retrieval_top_score_sum", retriever=retriever) == score
    assert value(metrics, "rag_context_tokens_sum") == result.context_tokens > 0
    generation = result.generation
    llm = {"provider": "ollama", "model": "qwen3:8b"}
    assert value(metrics, "llm_time_to_first_token_seconds_sum", **llm) == generation.ttft_s
    assert value(metrics, "rag_request_time_to_first_token_seconds_sum", provider="ollama") == (
        result.ttft_ms / 1000
    )
    duration = value(metrics, "llm_generation_duration_seconds_sum", **llm)
    assert duration == generation.duration_s
    assert value(metrics, "llm_output_tokens_per_second_count", **llm) == 1
    assert value(metrics, "rag_answer_checks_total", check="has_citation", result="true") == 1


def test_the_cross_encoder_top_score_is_recorded_as_a_relevance_probability():
    metrics = Metrics()
    metrics.record_ask(replace(answered(), top_scores={"rerank": 0.0, "bm25": 12.5}))
    assert value(metrics, "rag_retrieval_top_score_sum", retriever="rerank") == 0.5
    assert value(metrics, "rag_retrieval_top_score_sum", retriever="bm25") == 12.5
    metrics.record_ask(replace(answered(), top_scores={"rerank": -800.0}))  # no overflow
    assert value(metrics, "rag_retrieval_top_score_sum", retriever="rerank") == 0.5
    assert value(metrics, "rag_retrieval_top_score_bucket", retriever="rerank", le="0.05") == 1


def test_tokens_per_second_cover_the_tokens_after_the_first_one():
    metrics = Metrics()
    result = answered()
    usage = Usage(input_tokens=900, output_tokens=41)
    generation = replace(result.generation, ttft_s=1.0, duration_s=3.0, usage=usage)
    metrics.record_ask(replace(result, generation=generation))
    rate = value(metrics, "llm_output_tokens_per_second_sum", provider="ollama", model="qwen3:8b")
    assert rate == 20.0  # 40 tokens in the 2 s after the first one


def test_a_truncated_prompt_and_an_unusable_finish_are_counted():
    metrics = Metrics()
    result = answered(FakeProvider("ollama", model="qwen3:8b", finish_reason="length"))
    truncated = replace(result.generation, prompt_truncated=True)
    metrics.record_ask(replace(result, generation=truncated))
    llm = {"provider": "ollama", "model": "qwen3:8b"}
    assert value(metrics, "llm_prompt_truncated_total", **llm) == 1
    assert value(metrics, "llm_errors_total", **llm, error_type="length") == 1
    assert value(metrics, "rag_degraded_total", reason="finish_length") == 1
    assert value(metrics, "rag_degraded_total", reason="extractive_fallback") == 1


def test_a_rate_limit_wait_is_observed_once_per_provider_even_with_a_retry():
    metrics = Metrics()
    instrument(metrics, failover_router())
    attempts = (
        Attempt("ollama", "qwen3:8b", "skipped", "circuit_open"),
        Attempt("nim", "nemotron", "error", "rate_limit", 0.4),
        Attempt("nim", "nemotron", "ok", None, 0.4),
    )
    metrics.record_ask(replace(answered(), attempts=attempts))
    assert value(metrics, "llm_ratelimit_wait_seconds_count", provider="nim") == 1
    assert value(metrics, "llm_ratelimit_wait_seconds_sum", provider="nim") == 0.4
    errors = value(
        metrics, "llm_errors_total", provider="nim", model="nemotron", error_type="rate_limit"
    )
    assert errors == 1
    skipped = value(
        metrics, "llm_requests_total", provider="ollama", model="qwen3:8b", status="skipped"
    )
    assert skipped == 1
    assert value(metrics, "llm_failover_total", provider="ollama") == 1
    assert value(metrics, "llm_failover_total", provider="nim") == 0  # a retry is no failover


def test_counters_that_alerts_watch_start_at_zero():
    metrics = instrument(Metrics(), failover_router())
    assert value(metrics, "llm_prompt_truncated_total", provider="nim", model="nemotron") == 0
    assert value(metrics, "llm_failover_total", provider="ollama") == 0
    assert (
        value(
            metrics, "llm_errors_total", provider="nim", model="nemotron", error_type="rate_limit"
        )
        == 0
    )
    for reason in ("dense_skipped", "generation_failed", "extractive_fallback"):
        assert value(metrics, "rag_degraded_total", reason=reason) == 0


def test_the_ask_sli_series_and_the_token_and_cost_counters_start_at_zero():
    """increase() counts a series' first observation only if the series already existed, so a
    lone 503 after a restart would leave the availability SLI at 100 % without these."""
    metrics = instrument(Metrics(), failover_router())
    samples = {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in families_of(scrape(metrics)[0]).values()
        for sample in family.samples
    }
    for status in ("200", "422", "500", "502", "503", "504"):
        labels = (("method", "POST"), ("route", "/v1/ask"), ("status", status))
        assert samples[("http_requests_total", labels)] == 0, status
        assert samples[("http_request_duration_seconds_count", labels)] == 0, status
        inf = tuple(sorted((*labels, ("le", "+Inf"))))
        assert samples[("http_request_duration_seconds_bucket", inf)] == 0, status
    for provider, model in (("ollama", "qwen3:8b"), ("nim", "nemotron")):
        for direction in ("input", "output"):
            labels = (("direction", direction), ("model", model), ("provider", provider))
            assert samples[("llm_tokens_total", labels)] == 0, (provider, direction)
        assert samples[("llm_cost_usd_total", (("model", model), ("provider", provider)))] == 0


def test_the_latency_and_score_histograms_start_at_zero_for_known_label_values():
    """The same gap for histograms: a quantile over rate(..._bucket[$__rate_interval]) never
    sees a series' first observation, so each known stage, retriever and slot starts at 0."""
    metrics = instrument(Metrics(), failover_router())
    samples = {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in families_of(scrape(metrics)[0]).values()
        for sample in family.samples
    }
    stages = ("embed_query", "dense_search", "bm25_search", "fuse", "rerank", "generate")
    for stage in stages:
        assert samples[("rag_stage_duration_seconds_count", (("stage", stage),))] == 0, stage
    for retriever in ("bm25", "dense", "rerank"):
        labels = (("retriever", retriever),)
        assert samples[("rag_retrieval_top_score_count", labels)] == 0, retriever
    for provider, model in (("ollama", "qwen3:8b"), ("nim", "nemotron")):
        labels = (("model", model), ("provider", provider))
        for family in (
            "llm_time_to_first_token_seconds",
            "llm_generation_duration_seconds",
            "llm_output_tokens_per_second",
        ):
            assert samples[(f"{family}_count", labels)] == 0, (family, provider)
    # Only a slot behind a rate limiter ever waits for a token.
    assert samples[("llm_ratelimit_wait_seconds_count", (("provider", "nim"),))] == 0
    assert ("llm_ratelimit_wait_seconds_count", (("provider", "ollama"),)) not in samples
    names = {name for name, _ in samples if name.startswith("rag_stage_duration_seconds")}
    assert {labels for name, labels in samples if name == "rag_stage_duration_seconds_count"} == {
        (("stage", stage),) for stage in stages
    }  # known stages only, no "other"
    assert names == {f"rag_stage_duration_seconds{s}" for s in ("_bucket", "_count", "_sum")}


# Gauges read at scrape time


def test_circuit_state_and_quota_are_read_from_the_breakers_and_quota_guards():
    clock = [0.0]
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=30.0, clock=lambda: clock[0])
    quota = QuotaGuard(3, daily_cost_usd=1)
    slots = {
        "ollama": ProviderSlot(FakeProvider("ollama"), breaker, Price()),
        "nim": ProviderSlot(FakeProvider("nim"), CircuitBreaker(), Price(), quota=quota),
    }
    metrics = instrument(Metrics(), ProviderRouter(slots, primary="ollama"))
    quota.record_request()
    quota.add_cost(0.25)
    scrape(metrics)
    assert value(metrics, "llm_circuit_state", provider="ollama") == 0
    assert value(metrics, "llm_quota_remaining", provider="nim") == 2
    assert value(metrics, "llm_quota_remaining", provider="ollama") is None  # no quota
    assert value(metrics, "llm_quota_remaining_cost_usd", provider="nim") == 0.75
    assert value(metrics, "llm_quota_remaining_cost_usd", provider="ollama") is None
    breaker.record_failure()
    scrape(metrics)
    assert value(metrics, "llm_circuit_state", provider="ollama") == 2  # open
    clock[0] = 31.0
    assert breaker.allow()  # the half-open probe
    scrape(metrics)
    assert value(metrics, "llm_circuit_state", provider="ollama") == 1


def test_the_circuit_gauge_reads_half_open_once_the_cooldown_expires_without_a_request():
    """The secondary's circuit opened during an outage; the primary now serves every request,
    so none reaches the secondary's breaker. Its gauge must not stay open (no false page)."""
    clock = [0.0]
    nim_breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=30.0, clock=lambda: clock[0])
    slots = {
        "ollama": ProviderSlot(
            FakeProvider("ollama", reply="Prohibited [1]."), CircuitBreaker(), Price()
        ),
        "nim": ProviderSlot(FakeProvider("nim"), nim_breaker, Price()),
    }
    router = ProviderRouter(slots, primary="ollama", sleep=lambda seconds: None)
    metrics = instrument(Metrics(), router)
    nim_breaker.record_failure()
    scrape(metrics)
    assert value(metrics, "llm_circuit_state", provider="nim") == 2
    clock[0] = 31.0  # no allow() after this
    pipeline = make_pipeline(router=router)
    assert {pipeline.ask(QUESTION).provider for _ in range(3)} == {"ollama"}
    scrape(metrics)
    assert value(metrics, "llm_circuit_state", provider="nim") == 1
    assert nim_breaker.state == CircuitBreaker.OPEN  # reading the gauge granted no probe


def test_local_refusals_are_counted_by_reason():
    metrics = instrument(Metrics(), failover_router())
    for reason in ("rate_limit", "circuit_open", "quota"):
        assert value(metrics, "llm_skipped_total", provider="nim", reason=reason) == 0
    attempts = (
        Attempt("ollama", "qwen3:8b", "skipped", "circuit_open"),
        Attempt("nim", "nemotron", "skipped", "rate_limit"),
    )
    metrics.record_ask(replace(answered(), attempts=attempts))
    metrics.record_ask(
        replace(answered(), attempts=(Attempt("nim", "nemotron", "skipped", "quota"),))
    )
    metrics.record_ask(
        replace(answered(), attempts=(Attempt("nim", "nemotron", "skipped", "new reason"),))
    )
    assert value(metrics, "llm_skipped_total", provider="ollama", reason="circuit_open") == 1
    assert value(metrics, "llm_skipped_total", provider="nim", reason="rate_limit") == 1
    assert value(metrics, "llm_skipped_total", provider="nim", reason="quota") == 1
    assert value(metrics, "llm_skipped_total", provider="nim", reason="other") == 1
    errors = value(
        metrics, "llm_errors_total", provider="nim", model="nemotron", error_type="rate_limit"
    )
    assert errors == 0  # a local refusal is not an upstream 429


def test_the_exposition_has_no_created_series():
    metrics = instrument(Metrics(), failover_router())
    metrics.record_ask(answered())
    metrics.observe_http("/v1/ask", "POST", 200, 0.5)
    for accept in (PROMETHEUS_ACCEPT, "text/plain"):
        assert "_created" not in scrape(metrics, accept)[0]


def test_build_info_follows_the_active_index_version():
    versions = iter(["v1", "v2"])
    metrics = instrument(Metrics(), failover_router(), index_version=lambda: next(versions))
    first = families_of(scrape(metrics)[0])["rag_build_info"].samples
    second = families_of(scrape(metrics)[0])["rag_build_info"].samples
    assert [s.labels["index_version"] for s in first] == ["v1"]
    assert [(s.labels["index_version"], s.value) for s in second] == [("v2", 1.0)]
    assert second[0].labels == {
        "release": "test",
        "variant": "stable",
        "index_version": "v2",
        "prompt_version": TEST_PROMPT.version,
        "reranker": "none",
    }


def test_the_reranker_label_names_model_variant_and_max_length():
    served = object()
    assert reranker_label(RetrievalConfig(), served) == "minilm-int8-256"
    assert reranker_label(
        RetrievalConfig(rerank_variant="fp32", rerank_max_length=512), served
    ) == ("minilm-fp32-512")
    assert reranker_label(RetrievalConfig(), None) == "none"  # configured but unavailable
    assert reranker_label(RetrievalConfig(reranker="none"), None) == "none"


def test_dependency_gauge():
    metrics = Metrics()
    metrics.set_dependency("ollama", False)
    metrics.set_dependency("postgres", True)
    metrics.set_dependency("omniroute", True)
    assert value(metrics, "rag_dependency_up", dependency="ollama") == 0
    assert value(metrics, "rag_dependency_up", dependency="postgres") == 1
    assert value(metrics, "rag_dependency_up", dependency="omniroute") == 1


# Label bounds


def test_an_unknown_route_maps_to_a_fixed_template():
    client, metrics = instrumented_client()
    with client:
        assert client.get("/v1/requests/9f2c4e7a1b3d").status_code == 404
        text = client.get("/metrics").text
    assert value(metrics, "http_requests_total", route=UNMATCHED_ROUTE, method="GET", status="404")
    assert "9f2c4e7a1b3d" not in text and "/v1/requests" not in text


class SlowProvider(FakeProvider):
    """Spends `delay_s` before its first token, after the SSE headers have gone out."""

    def __init__(self, delay_s, **options):
        super().__init__("ollama", **options)
        self.delay_s = delay_s

    def stream(self, system, user, limits):
        time.sleep(self.delay_s)
        yield from super().stream(system, user, limits)


def test_a_streamed_answer_is_timed_to_its_last_byte():
    metrics = Metrics()
    pipeline = make_pipeline(SlowProvider(0.2))
    client, _ = make_client(pipeline=pipeline, metrics=metrics)
    with client:
        response = client.post("/v1/ask", json={"question": QUESTION, "stream": True})
    assert response.status_code == 200 and "event: final" in response.text
    labels = {"route": "/v1/ask", "method": "POST", "status": "200"}
    assert value(metrics, "http_request_duration_seconds_sum", **labels) >= 0.2


class ExplodingPipeline:
    def __init__(self, router):
        self.router = router

    def run(self, question, provider=None, request_id=None):
        raise RuntimeError("unexpected failure")


def test_an_unhandled_error_is_counted_as_a_500():
    metrics = Metrics()
    pipeline = ExplodingPipeline(make_pipeline(FakeProvider("ollama")).router)
    client, _ = make_client(pipeline=pipeline, metrics=metrics, raise_server_exceptions=False)
    with client:
        assert client.post("/v1/ask", json={"question": QUESTION}).status_code == 500
    assert value(metrics, "http_requests_total", route="/v1/ask", method="POST", status="500")


@pytest.mark.parametrize("path", ["/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"])
def test_the_framework_routes_are_labelled_by_their_path(path):
    client, metrics = instrumented_client()
    with client:
        assert client.get(path).status_code == 200
    assert value(metrics, "http_requests_total", route=path, method="GET", status="200") == 1
    assert (
        value(metrics, "http_requests_total", route=UNMATCHED_ROUTE, method="GET", status="200")
        is None
    )


def test_a_streamed_failover_is_recorded_once():
    client, metrics = instrumented_client()
    with client:
        response = client.post("/v1/ask", json={"question": QUESTION, "stream": True})
    assert response.status_code == 200 and "event: final" in response.text
    assert value(metrics, "rag_stage_duration_seconds_count", stage="generate") == 1
    assert value(metrics, "llm_failover_total", provider="ollama") == 1
    assert value(metrics, "llm_requests_total", provider="nim", model="nemotron", status="ok") == 1


def feedback_total(metrics):
    return sum(
        sample.value
        for family in metrics.registry.collect()
        if family.name == "rag_feedback"
        for sample in family.samples
        if sample.name == "rag_feedback_total"
    )


class UnreachableFeedbackStore(InMemoryRequestLog):
    def add_feedback(self, request_id, rating, reason):
        raise psycopg.OperationalError("server closed the connection unexpectedly")


@pytest.mark.parametrize("store", ["unknown request", "store unavailable"])
def test_rejected_feedback_is_not_counted(store):
    log = UnreachableFeedbackStore() if store == "store unavailable" else InMemoryRequestLog()
    pipeline = make_pipeline(request_log=log, router=failover_router())
    metrics = instrument(Metrics(), pipeline.router)
    client, _ = make_client(
        pipeline=pipeline, request_log=log, metrics=metrics, raise_server_exceptions=False
    )
    with client:
        response = client.post(
            "/v1/feedback", json={"request_id": "req-unknown-01", "rating": "up"}
        )
    assert response.status_code == (503 if store == "store unavailable" else 404)
    assert feedback_total(metrics) == 0


def test_feedback_is_counted_under_the_variant_of_the_rated_request():
    """A canary's answer rated through a stable instance still counts for the canary."""
    client, metrics = instrumented_client()
    with client:
        services = client.app.state.services
        answered_by_canary = replace(answered(), request_id="req-canary-01", variant="canary")
        services.request_log.results.append(answered_by_canary)
        rated = client.post("/v1/feedback", json={"request_id": "req-canary-01", "rating": "up"})
    assert rated.status_code == 204 and services.settings.variant == "stable"
    assert value(metrics, "rag_feedback_total", rating="up", variant="canary") == 1
    assert value(metrics, "rag_feedback_total", rating="up", variant="stable") == 0


def test_routes_are_labelled_by_their_template_never_the_raw_path():
    templated = SimpleNamespace(path="/v1/requests/{request_id}")
    assert route_template({"route": templated, "path": "/v1/requests/abc"}) == templated.path
    assert route_template({"path": "/anything"}) == UNMATCHED_ROUTE


def test_unknown_methods_and_enumerations_fall_back_to_other():
    client, metrics = instrumented_client()
    with client:
        assert client.request("PROPFIND", "/healthz").status_code == 405
    assert value(metrics, "http_requests_total", route="/healthz", method="other", status="405")
    result = replace(
        answered(),
        degraded=("reason with question text",),
        stage_seconds={"new stage": 0.1},
        top_scores={"bm25": 3.0, "new retriever": 0.5},
        attempts=(Attempt("ollama", "qwen3:8b", "error", "something new"),),
    )
    metrics.record_ask(result)
    assert value(metrics, "rag_degraded_total", reason="other") == 1
    assert value(metrics, "rag_stage_duration_seconds_count", stage="other") == 1
    assert value(metrics, "rag_retrieval_top_score_count", retriever="other") == 1
    assert value(
        metrics, "llm_errors_total", provider="ollama", model="qwen3:8b", error_type="other"
    )


def test_no_question_text_or_request_id_reaches_a_label():
    client, metrics = instrumented_client()
    with client:
        client.post("/v1/ask", json={"question": QUESTION}, headers={"X-Request-ID": "req-lbl-01"})
        text = client.get("/metrics", headers={"Accept": PROMETHEUS_ACCEPT}).text
    assert "req-lbl-01" not in text and "emotion" not in text.lower()


# Content negotiation


@pytest.mark.parametrize(
    "accept",
    [
        PROMETHEUS_ACCEPT,
        "application/openmetrics-text; version=1.0.0",
        "application/openmetrics-text",
    ],
)
def test_openmetrics_is_served_when_the_client_asks_for_it(accept):
    client, _ = instrumented_client()
    with client:
        response = client.get("/metrics", headers={"Accept": accept})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/openmetrics-text; version=1.0.0"
    )
    assert response.text.endswith("# EOF\n")


@pytest.mark.parametrize("accept", [None, "*/*", "text/plain", "text/plain;version=0.0.4"])
def test_the_classic_text_format_is_the_fallback(accept):
    client, _ = instrumented_client()
    headers = {} if accept is None else {"Accept": accept}
    with client:
        response = client.get("/metrics", headers=headers)
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; version=0.0.4; charset=utf-8"
    assert "# EOF" not in response.text and "# TYPE http_requests_total counter" in response.text


# Exemplars


def test_latency_histograms_carry_the_trace_id_of_the_active_span(tracer):
    metrics = Metrics()
    result = answered()
    with tracer.tracer.start_as_current_span("ask") as span:
        metrics.record_ask(result)
    trace_id = format(span.get_span_context().trace_id, "032x")
    (exported,) = tracer.exporter.get_finished_spans()
    assert format(exported.context.trace_id, "032x") == trace_id
    found = exemplars(scrape(metrics)[0])
    assert set(found) == LATENCY_FAMILIES  # scores, tokens and rates carry none
    assert all(labels == {"trace_id": trace_id} for group in found.values() for labels in group)


def test_no_exemplar_without_an_active_or_sampled_span():
    metrics = Metrics()
    metrics.record_ask(answered())
    unsampled = TracerProvider(sampler=ALWAYS_OFF).get_tracer("tests")
    with unsampled.start_as_current_span("ask"):
        metrics.record_ask(answered())
    assert exemplars(scrape(metrics)[0]) == {}


def test_the_classic_text_format_carries_no_exemplars(tracer):
    metrics = Metrics()
    with tracer.tracer.start_as_current_span("ask"):
        metrics.record_ask(answered())
    assert "trace_id" in scrape(metrics)[0]
    assert "trace_id" not in scrape(metrics, accept="text/plain")[0]


class SpanAround:
    """ASGI middleware that runs each HTTP request inside a span, as request tracing will."""

    def __init__(self, app, tracer):
        self.app = app
        self.tracer = tracer

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with self.tracer.start_as_current_span(f"{scope['method']} {scope['path']}"):
            await self.app(scope, receive, send)


def test_http_durations_carry_the_trace_id_of_the_request_span(tracer):
    client, metrics = instrumented_client()
    client.app.add_middleware(SpanAround, tracer=tracer.tracer)
    with client:
        assert client.post("/v1/ask", json={"question": QUESTION}).status_code == 200
    (request_span,) = [s for s in tracer.exporter.get_finished_spans() if s.name == "POST /v1/ask"]
    trace_id = format(request_span.context.trace_id, "032x")
    found = exemplars(scrape(metrics)[0])
    assert found["http_request_duration_seconds"] == [{"trace_id": trace_id}]
    assert {"trace_id": trace_id} in found["rag_stage_duration_seconds"]


# Recording never breaks a request


def explode(*args, **kwargs):
    raise RuntimeError("metrics bug")


def test_a_recording_failure_is_logged_and_swallowed(monkeypatch, caplog):
    metrics = Metrics()
    for metric in (metrics.stage_duration, metrics.http_requests, metrics.feedback):
        monkeypatch.setattr(metric, "labels", explode)
    monkeypatch.setattr(metrics.dependency_up, "labels", explode)
    with caplog.at_level(logging.ERROR, logger="ragwatch.observability.metrics"):
        metrics.record_ask(answered())
        metrics.observe_http("/v1/ask", "POST", 200, 0.1)
        metrics.record_feedback("up", "stable")
        metrics.set_dependency("postgres", True)
    failures = [r for r in caplog.records if r.getMessage().startswith("could not record")]
    assert len(failures) == 4 and all(str(r.exc_info[1]) == "metrics bug" for r in failures)


@pytest.mark.parametrize("stream", [False, True])
def test_requests_succeed_while_every_recording_fails(monkeypatch, stream):
    metrics = Metrics()
    for metric in (
        metrics.http_requests,
        metrics.llm_requests,
        metrics.stage_duration,
        metrics.feedback,
    ):
        monkeypatch.setattr(metric, "labels", explode)
    client, _ = instrumented_client(metrics=metrics)
    with client:
        ask = client.post("/v1/ask", json={"question": QUESTION, "stream": stream})
        assert ask.status_code == 200 and "Yes, it is prohibited [1]." in ask.text
        request_id = ask.headers["x-request-id"]
        feedback = client.post("/v1/feedback", json={"request_id": request_id, "rating": "up"})
        assert feedback.status_code == 204
        assert client.get("/metrics").status_code == 200


class BrokenBreaker:
    @property
    def state(self):
        raise RuntimeError("metrics bug")

    effective_state = state


def test_a_failing_scrape_time_reading_leaves_the_rest_of_the_exposition(monkeypatch):
    router = failover_router()
    metrics = instrument(Metrics(), router, index_version=explode)
    monkeypatch.setattr(router.slots["ollama"], "breaker", BrokenBreaker())
    metrics.record_ask(answered())
    families = families_of(scrape(metrics)[0])
    assert families["rag_stage_duration_seconds"].samples
    assert "rag_build_info" in families  # described, without a sample
    assert value(metrics, "llm_circuit_state", provider="ollama") is None
    assert (
        value(metrics, "llm_circuit_state", provider="nim") == 0
    )  # one slot does not hide another
