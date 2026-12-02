import logging
import threading
import time

import httpx
import pytest

from ragwatch.config import Settings
from ragwatch.observability.probe import DependencyProbe, http_ok
from ragwatch.services import build_router, dependency_checks


class Reports:
    """Collects (dependency, up) reports and lets a test wait for a number of them."""

    def __init__(self):
        self.items = []
        self._changed = threading.Condition()

    def __call__(self, name, up):
        with self._changed:
            self.items.append((name, up))
            self._changed.notify_all()

    def wait_for(self, count, timeout_s=5.0):
        with self._changed:
            return self._changed.wait_for(lambda: len(self.items) >= count, timeout_s)


def probe_threads():
    return [t for t in threading.enumerate() if t.name == "dependency-probe"]


def test_start_checks_at_once_and_stop_does_not_wait_out_the_interval():
    reports = Reports()
    probe = DependencyProbe(
        {"postgres": lambda: True, "ollama": lambda: False}, reports, interval_s=3600.0
    )
    probe.start()
    try:
        assert reports.wait_for(2)  # checked right away, not after the interval
    finally:
        probe.stop()
    assert probe_threads() == []
    assert reports.items == [("postgres", True), ("ollama", False)]


def test_the_probe_repeats_every_interval_until_stopped():
    reports = Reports()
    probe = DependencyProbe({"postgres": lambda: True}, reports, interval_s=0.01)
    probe.start()
    try:
        assert reports.wait_for(3)
    finally:
        probe.stop()
    rounds = len(reports.items)
    assert probe_threads() == []  # joined: no round can follow
    assert len(reports.items) == rounds


def test_a_second_start_does_not_start_a_second_thread():
    reports = Reports()
    probe = DependencyProbe({"postgres": lambda: True}, reports, interval_s=3600.0)
    probe.start()
    probe.start()
    try:
        assert reports.wait_for(1)
        assert len(probe_threads()) == 1
    finally:
        probe.stop()


def test_a_failing_check_is_down_and_logged_once_until_it_recovers(caplog):
    outcomes = [RuntimeError("connection refused"), RuntimeError("connection refused"), True]

    def flaky():
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    reports = Reports()
    probe = DependencyProbe({"ollama": flaky, "postgres": lambda: True}, reports)
    with caplog.at_level(logging.INFO, logger="ragwatch.observability.probe"):
        assert probe.check_once() == {"ollama": False, "postgres": True}
        assert probe.check_once() == {"ollama": False, "postgres": True}
        assert probe.check_once() == {"ollama": True, "postgres": True}
    messages = [r.getMessage() for r in caplog.records]
    assert len([m for m in messages if "ollama is down" in m]) == 1
    assert "connection refused" in messages[0]
    assert len([m for m in messages if "ollama is up again" in m]) == 1


def test_a_failing_report_does_not_stop_the_round(caplog):
    def report(name, up):
        raise RuntimeError("metrics bug")

    probe = DependencyProbe({"postgres": lambda: True, "ollama": lambda: True}, report)
    with caplog.at_level(logging.ERROR, logger="ragwatch.observability.probe"):
        assert probe.check_once() == {"postgres": True, "ollama": True}
    assert "metrics bug" in caplog.text


def test_a_hung_check_is_down_at_its_deadline_and_does_not_hold_the_others(caplog):
    release = threading.Event()
    calls = []

    def hung():
        calls.append(1)
        release.wait(10)
        return True

    probe = DependencyProbe({"postgres": hung, "ollama": lambda: True}, Reports(), deadline_s=0.05)
    try:
        with caplog.at_level(logging.WARNING, logger="ragwatch.observability.probe"):
            started = time.monotonic()
            assert probe.check_once() == {"postgres": False, "ollama": True}
            # Still hung a round later: down again, without a second call piling up behind it.
            assert probe.check_once() == {"postgres": False, "ollama": True}
            elapsed = time.monotonic() - started
        assert calls == [1] and elapsed < 2.0
        assert "dependency postgres is down: no answer within 0.05 s" in caplog.text
    finally:
        release.set()


def test_stop_does_not_wait_for_a_hung_check():
    release, entered = threading.Event(), threading.Event()

    def hung():
        entered.set()
        release.wait(10)
        return True

    reports = Reports()
    probe = DependencyProbe({"postgres": hung}, reports, interval_s=3600.0, deadline_s=60.0)
    probe.start()
    try:
        assert entered.wait(5)
        started = time.monotonic()
        probe.stop()
        assert time.monotonic() - started < 1.0
        assert probe_threads() == [] and reports.items == []  # nothing reported once stopping
    finally:
        release.set()


def recording_client(status=200):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, json={"version": "0.32.1"})

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


@pytest.mark.parametrize(("status", "up"), [(200, True), (404, False), (503, False)])
def test_an_http_check_is_up_only_on_200(status, up):
    client, seen = recording_client(status)
    assert http_ok(client, "http://127.0.0.1:11434/api/version") is up
    assert [(r.method, str(r.url)) for r in seen] == [("GET", "http://127.0.0.1:11434/api/version")]


def test_an_unreachable_dependency_is_down():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(refuse))
    probe = DependencyProbe({"ollama": lambda: http_ok(client, "http://127.0.0.1:1/")}, Reports())
    assert probe.check_once() == {"ollama": False}


@pytest.fixture
def no_remote_keys(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("RAGWATCH_NIM_API_KEY", raising=False)
    monkeypatch.delenv("RAGWATCH_OMNIROUTE_API_KEY", raising=False)


def checks_for(settings, client, ping=lambda: True):
    return dependency_checks(settings, build_router(settings), ping, client)


def test_the_default_router_does_not_probe_an_unconfigured_omniroute(no_remote_keys):
    client, seen = recording_client()
    checks = checks_for(Settings(_env_file=None), client)
    assert set(checks) == {"postgres", "ollama"}
    assert checks["ollama"]() is True
    assert [str(r.url) for r in seen] == ["http://127.0.0.1:11434/api/version"]


def test_the_nim_probe_lists_models_and_never_generates(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-secret")
    client, seen = recording_client()
    pings = []
    checks = checks_for(
        Settings(_env_file=None, secondary_provider="nim"),
        client,
        ping=lambda: pings.append(1) or True,
    )
    assert set(checks) == {"postgres", "ollama", "nim"}
    assert checks["postgres"]() is True and pings == [1]
    assert checks["nim"]() is True
    (request,) = seen
    assert (request.method, str(request.url)) == (
        "GET",
        "https://integrate.api.nvidia.com/v1/models",
    )
    # The models list is public: the key, and with it the account's rate limit, stays out of it.
    assert "authorization" not in request.headers


def test_omniroute_probe_authenticates_its_models_request():
    client, seen = recording_client()
    settings = Settings(
        _env_file=None,
        omniroute_base_url="http://gateway:20128/v1/",
        omniroute_api_key="gateway-test",
    )
    checks = checks_for(settings, client)
    assert set(checks) == {"postgres", "ollama", "omniroute"}
    assert checks["omniroute"]() is True
    (request,) = seen
    assert (request.method, str(request.url), request.headers["authorization"]) == (
        "GET",
        "http://gateway:20128/v1/models",
        "Bearer gateway-test",
    )
    checks["ollama"]()
    assert "authorization" not in seen[1].headers


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"embedder": "hashing"}, {"postgres", "ollama"}),  # Ollama still generates
        ({"primary_provider": "fake", "secondary_provider": "none"}, {"postgres", "ollama"}),
        (
            {"embedder": "hashing", "primary_provider": "fake", "secondary_provider": "none"},
            {"postgres"},
        ),
    ],
)
def test_ollama_is_probed_only_when_it_embeds_or_generates(no_remote_keys, overrides, expected):
    client, _ = recording_client()
    assert set(checks_for(Settings(_env_file=None, **overrides), client)) == expected


def test_nim_is_probed_only_when_the_router_uses_it(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-secret")
    client, _ = recording_client()
    unused = Settings(_env_file=None, secondary_provider="none")  # a key, but no NIM slot
    assert set(checks_for(unused, client)) == {"postgres", "ollama"}
    assert "nim" in checks_for(Settings(_env_file=None, secondary_provider="nim"), client)
