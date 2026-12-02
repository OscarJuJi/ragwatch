"""OpenTelemetry for tests: SDK providers built per test with in-memory exporters, never global."""

from types import SimpleNamespace

from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.observability.tracing import SAMPLER, Telemetry
from ragwatch.retrieval.config import RetrievalConfig
from tests.support.api import make_client
from tests.support.pipeline import InMemoryRequestLog, make_pipeline
from tests.support.retrieval import KeywordReranker

ANSWER = "Yes, it is prohibited [1]."


def in_memory_telemetry(*, capture_content=False):
    """A Telemetry whose spans and log records stay in memory, exported as each one ends.

    It samples as the API does (tracing.SAMPLER).
    """
    resource = Resource.create({"service.name": "ragwatch-api"})
    spans = InMemorySpanExporter()
    tracer_provider = TracerProvider(resource=resource, sampler=SAMPLER, shutdown_on_exit=False)
    tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
    logs = InMemoryLogRecordExporter()
    logger_provider = LoggerProvider(resource=resource, shutdown_on_exit=False)
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(logs))
    telemetry = Telemetry(tracer_provider, logger_provider, capture_content=capture_content)
    return SimpleNamespace(telemetry=telemetry, spans=spans, logs=logs)


def ollama(**options):
    """The scripted primary provider, with a sampling temperature and URL like the real one."""
    provider = FakeProvider("ollama", model="qwen3:8b", reply=ANSWER, **options)
    provider.temperature = 0.1
    provider.base_url = "http://127.0.0.1:11434"
    return provider


def traced_client(
    *providers,
    capture_content=False,
    embedder=None,
    reranker=None,
    router=None,
    metrics=None,
    raise_server_exceptions=True,
    faults=None,
):
    """A client whose app and pipeline share one in-memory Telemetry; the pipeline reranks.

    `router`, if given, builds the router from the tracer; `faults`, if given, go to both the
    pipeline and the services. Returns the in-memory telemetry with the client and the request
    log added.
    """
    otel = in_memory_telemetry(capture_content=capture_content)
    tracer = otel.telemetry.tracer
    log = InMemoryRequestLog()
    pipeline = make_pipeline(
        *(providers or (ollama(),)),
        request_log=log,
        config=RetrievalConfig(reranker="minilm"),
        embedder=embedder,
        reranker=reranker or KeywordReranker(),
        router=router(tracer) if router is not None else None,
        tracer=tracer,
        capture_content=capture_content,
        faults=faults,
    )
    otel.client, otel.log = make_client(
        pipeline=pipeline,
        request_log=log,
        metrics=metrics,
        telemetry=otel.telemetry,
        raise_server_exceptions=raise_server_exceptions,
        faults=faults,
    )
    return otel
