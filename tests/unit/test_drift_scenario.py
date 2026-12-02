"""Drive a reproducible drift scenario through HTTP and check a fresh worker report."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from ragwatch.cli import build_parser, main
from ragwatch.commands import drift_scenario as scenario
from ragwatch.config import Settings
from ragwatch.drift.language import is_spanish
from ragwatch.synthetic import is_synthetic

INDEX = ("drift-index", "ollama-embedder")
REFERENCE = "drift-reference"
READ_TIME = datetime(2026, 11, 30, tzinfo=UTC)
REPORT = {
    "id": 12,
    "window_n": 40,
    "js_topic": 0.06,
    "ood_rate": 0.5,
    "lang_es_share": 0.4,
    "thresholds": {"js_topic": 0.1, "ood_rate": 0.15, "lang_es_share": 0.02},
    "alerting": ["ood_rate", "lang_es_share"],
}


class Database:
    def __init__(self):
        self.connection_settings = None
        self.queries = []
        self.report_params = []
        self.recent_params = []
        self.active = {"version": INDEX[0], "embed_model": INDEX[1]}
        self.windows = iter((29, 30, 30))
        self.reports = iter((None, REPORT))

    def connect(self, database_url, **kwargs):
        self.connection_settings = kwargs
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def execute(self, query, params=()):
        self.queries.append(query)
        if query.lstrip().startswith("SELECT version"):
            row = self.active
        elif query.lstrip().startswith("SELECT count"):
            self.recent_params.append(params)
            read_at = READ_TIME + timedelta(seconds=len(self.recent_params))
            row = {"matching": next(self.windows, 30), "read_at": read_at}
        elif query.lstrip().startswith("SELECT id, window_n"):
            self.report_params.append(params)
            row = next(self.reports, None)
        else:
            assert query.startswith("SET ")
            return None
        return SimpleNamespace(fetchone=lambda: row)


@pytest.fixture
def harness(monkeypatch):
    handles = SimpleNamespace(
        db=Database(),
        sleeps=[],
        asks=[],
        provider="ollama",
        readiness=None,
        active_version=INDEX[0],
    )

    def send(request):
        if request.url.path == "/readyz":
            if handles.readiness is not None:
                return httpx.Response(503, json=handles.readiness)
            return httpx.Response(200, json={"providers": [handles.provider]})
        assert request.url.path == "/v1/ask" and request.method == "POST"
        handles.asks.append(request)
        return httpx.Response(
            200,
            json={
                "request_id": request.headers["X-Request-ID"],
                "index_version": handles.active_version,
                "provider": handles.provider,
            },
        )

    client_class = httpx.Client
    monkeypatch.setattr(
        scenario.httpx,
        "Client",
        lambda **kwargs: client_class(**kwargs, transport=httpx.MockTransport(send)),
    )
    monkeypatch.setattr(scenario.psycopg, "connect", handles.db.connect)
    monkeypatch.setattr(
        scenario,
        "Settings",
        lambda: Settings(_env_file=None, drift_window=100, drift_min_window=30),
    )

    def reference(settings, version, model):
        assert (version, model) == INDEX
        return REFERENCE

    class Clock:
        def monotonic(self):
            return sum(handles.sleeps)

        def sleep(self, seconds):
            handles.sleeps.append(seconds)

    monkeypatch.setattr(scenario, "_reference_version", reference)
    monkeypatch.setattr(scenario, "time", Clock())
    return handles


@pytest.mark.parametrize(
    "args",
    [
        ("--count", "29"),
        ("--count", "101"),
        ("--spacing", "nan"),
        ("--wait", "0"),
        ("--wait", "901"),
        ("--api-url", "https://example.com"),
        ("--api-url", "http://127.0.0.1:8100/other"),
        ("--api-url", "http://user:key@127.0.0.1:8100"),
    ],
)
def test_cli_rejects_unbounded_or_nonlocal_settings(args):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["drift", "scenario", *args])
    assert exc.value.code == 2


def test_question_mix_is_reproducible_balanced_and_changes_with_seed():
    first = scenario.questions(40, 14)
    assert first == scenario.questions(40, 14)
    assert first != scenario.questions(40, 15)
    assert len(set(first)) == 40
    assert [is_spanish(question) for question in first] == [True, False] * 20


def test_scenario_sends_only_ordinary_asks_and_waits_for_fresh_report(harness, monkeypatch, capsys):
    monkeypatch.setenv("TEST_SCENARIO_KEY", "test-bearer")

    result = main(
        [
            "drift",
            "scenario",
            "--count",
            "30",
            "--spacing",
            "0.25",
            "--wait",
            "10",
            "--seed",
            "14",
            "--api-key-env",
            "TEST_SCENARIO_KEY",
        ]
    )

    out = capsys.readouterr()
    assert result == 0
    assert "Drift report 12: index=drift-index, reference=drift-reference, window=40" in out.out
    assert "Thresholds exceeded: lang_es_share, ood_rate" in out.out
    assert "test-bearer" not in out.out + out.err
    assert len(harness.asks) == 30
    ids = [request.headers["X-Request-ID"] for request in harness.asks]
    assert len(set(ids)) == 30
    assert all(
        request_id.startswith("drift-demo-") and not is_synthetic(request_id) for request_id in ids
    )
    assert all(
        request.headers.get("Authorization") == "Bearer test-bearer" for request in harness.asks
    )
    assert [json.loads(request.content) for request in harness.asks] == [
        {"question": question, "provider": "ollama"} for question in scenario.questions(30, 14)
    ]
    assert harness.db.queries[:2] == [
        "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
        "SET statement_timeout = 2000",
    ]
    assert harness.db.recent_params == [(ids, INDEX[0], 100)] * 3
    assert harness.db.report_params == [(READ_TIME + timedelta(seconds=2), REFERENCE, *INDEX)] * 2
    assert harness.sleeps == [0.25] * 29 + [2.0, 2.0]


@pytest.mark.parametrize("state", ["unavailable", "missing_ollama", "old_index"])
def test_scenario_stops_after_preflight_or_on_an_index_mismatch(harness, state, capsys):
    if state == "unavailable":
        harness.readiness = {"database": True, "index": False, "warm": False, "providers": []}
        expected_error = "API is not ready (index, warm, Ollama)"
    elif state == "missing_ollama":
        harness.provider = "nim"
        expected_error = "Ollama is unavailable in API readiness"
    else:
        harness.active_version = "old-index"
        expected_error = "ask 1 used a different index version"

    assert main(["drift", "scenario", "--count", "30", "--spacing", "0"]) == 1

    assert len(harness.asks) == (1 if state == "old_index" else 0)
    assert expected_error in capsys.readouterr().err


def test_scenario_bounds_wait_when_report_never_arrives(harness, capsys):
    harness.db.reports = iter(())

    assert main(["drift", "scenario", "--count", "30", "--spacing", "0", "--wait", "3"]) == 1

    assert harness.sleeps == [2.0, 1.0]
    assert "no fresh report within 3 s" in capsys.readouterr().err


def test_scenario_fails_when_fresh_report_has_no_ood_alert(harness, capsys):
    harness.db.reports = iter(({**REPORT, "ood_rate": 0.05, "alerting": ["lang_es_share"]},))

    assert main(["drift", "scenario", "--count", "30", "--spacing", "0"]) == 1

    assert "scenario did not exceed thresholds for ood_rate" in capsys.readouterr().err
