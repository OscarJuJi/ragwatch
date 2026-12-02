"""A TestClient over the real app, wired to fakes."""

from fastapi.testclient import TestClient

from ragwatch.api.app import create_app
from ragwatch.config import Settings
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.services import Services
from tests.support.pipeline import InMemoryRequestLog, make_pipeline


def make_client(
    api_keys="",
    db_ready=True,
    index_ready=True,
    warm_ready=True,
    pipeline=None,
    raise_server_exceptions=True,
    request_log=None,
    metrics=None,
    telemetry=None,
    faults=None,
):
    settings = Settings(_env_file=None, api_keys=api_keys)
    log = request_log or InMemoryRequestLog()
    pipeline = pipeline or make_pipeline(
        FakeProvider("ollama", reply="Yes, it is prohibited [1]."), request_log=log
    )
    optional = {"metrics": metrics, "telemetry": telemetry, "faults": faults}
    services = Services(
        settings=settings,
        pipeline=pipeline,
        router=pipeline.router,
        request_log=log,
        db_ready=lambda: db_ready,
        index_ready=lambda: index_ready,
        warm_ready=lambda: warm_ready,
        **{name: value for name, value in optional.items() if value is not None},
    )
    app = create_app(settings, services)
    return TestClient(app, raise_server_exceptions=raise_server_exceptions), log
