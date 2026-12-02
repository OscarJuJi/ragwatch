import pytest

from tests.support.pushgateway import RecordingGateway


@pytest.fixture(autouse=True)
def no_tracking_server(monkeypatch):
    """No test logs to a real MLflow server, whatever the shell environment sets."""
    monkeypatch.delenv("RAGWATCH_MLFLOW_URL", raising=False)


@pytest.fixture(autouse=True)
def no_telemetry_export(monkeypatch):
    """No test exports to a real collector or captures content because the shell says so."""
    for name in ("RAGWATCH_OTEL_ENDPOINT", "RAGWATCH_OTEL_CAPTURE_CONTENT", "OTEL_CAPTURE_CONTENT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def no_injected_faults(monkeypatch):
    """No test is slowed down, or fails at startup, because the shell injects a fault."""
    monkeypatch.delenv("RAGWATCH_FAULT_STAGE_DELAY_MS", raising=False)


@pytest.fixture(autouse=True)
def no_pushgateway(monkeypatch):
    """No test pushes to a real Pushgateway: the URL is unset, and a push that reaches for the
    network fails the test. pytest.fail raises a BaseException, which the push's own error
    handling (a warning) does not swallow."""
    import ragwatch.observability.push as push

    monkeypatch.delenv("RAGWATCH_PUSHGATEWAY_URL", raising=False)

    def unreachable(url, method, timeout, headers, data):
        pytest.fail(f"a test tried to reach a real Pushgateway: {method} {url}")

    monkeypatch.setattr(push, "HANDLER", unreachable)


@pytest.fixture(autouse=True)
def no_live_stack(monkeypatch):
    """No test runs `ragwatch smoke` against a real stack: its HTTP client fails the test."""
    from ragwatch.commands import smoke

    def unreachable(**kwargs):
        pytest.fail("a test tried to run the smoke against a real stack")

    monkeypatch.setattr(smoke, "client_factory", unreachable)


@pytest.fixture
def pushgateway(monkeypatch):
    """A recording Pushgateway in place of the network: every push lands in its `requests`."""
    import ragwatch.observability.push as push

    gateway = RecordingGateway()
    monkeypatch.setattr(push, "HANDLER", gateway)
    return gateway
