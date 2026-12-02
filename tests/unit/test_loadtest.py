import argparse
from types import SimpleNamespace

import pytest

from loadtest import run


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:8100",
        "http://example.org:8100",
        "http://localhost:8100",
        "http://127.0.0.1",
        "http://127.0.0.1:0",
        "http://127.0.0.1:70000",
        "http://user@127.0.0.1:8100",
        "http://127.0.0.1:8100/v1/ask",
        "http://127.0.0.1:8100?variant=canary",
    ],
)
def test_target_rejects_non_loopback_or_non_origin_urls(url):
    with pytest.raises(argparse.ArgumentTypeError, match="loopback HTTP origin"):
        run.target_url(url)


def test_target_accepts_only_explicit_loopback_ports():
    assert run.target_url("http://127.0.0.1:8100/") == "http://127.0.0.1:8100"
    assert run.target_url("http://[::1]:8102") == "http://[::1]:8102"


def test_profiles_bound_concurrency_and_keep_requested_duration():
    assert run.phases_for("steady", 45) == (run.Phase("steady", 45, 1),)
    assert run.phases_for("spike", 47) == (
        run.Phase("before", 15, 1),
        run.Phase("spike", 15, 3),
        run.Phase("after", 17, 1),
    )
    assert run.phases_for("failover", 31) == (
        run.Phase("before", 15, 1),
        run.Phase("during", 16, 1),
    )
    assert run.PACING_S == 6


def response(status, payload):
    return SimpleNamespace(status_code=status, json=lambda: payload)


@pytest.mark.parametrize("backup", ["omniroute", "nim"])
def test_failover_detects_the_backup_and_baseline_rejects_it(backup):
    baseline = response(200, {"providers": ["ollama"]})
    dual = response(200, {"providers": ["ollama", backup]})
    assert run.check_ready(baseline, "steady") is None
    assert run.check_ready(dual, "failover") == backup
    with pytest.raises(ValueError, match="spike requires ready providers ollama"):
        run.check_ready(dual, "spike")
    with pytest.raises(ValueError, match="failover requires ready providers ollama and omniroute"):
        run.check_ready(baseline, "failover")


def test_calculates_p95_and_5xx_with_the_http_response_denominator():
    samples = [run.Sample("steady", 200, ms, answer("ollama")) for ms in range(1, 20)]
    samples += [run.Sample("steady", 503, 20), run.Sample("steady", 0, 1000)]

    report = run.summarize(samples)

    assert report["attempts"] == 21 and report["http_responses"] == 20
    assert report["p95_ms"] == 19.0 and report["transport_errors"] == 1
    assert report["5xx_count"] == 1 and report["5xx_rate"] == 0.05
    assert report["status_counts"] == {200: 19, 503: 1}
    assert report["generated_by_provider"] == {"ollama": 19}


def answer(provider, *, generated=True, degraded=()):
    return {
        "generated": generated,
        "provider": provider,
        "request_id": "smoke-load-abc-1",
        "trace_id": "a trace",
        "variant": "canary",
        "degraded": list(degraded),
    }


def test_separates_generated_fallback_and_invalid_reply_metadata():
    generated = answer("omniroute", degraded=("dense_skipped",))
    fallback = answer("ollama", generated=False, degraded=("extractive_fallback",))
    assert (
        run.parse_answer(response(200, generated), generated["request_id"], "canary") == generated
    )
    assert run.parse_answer(response(200, generated), generated["request_id"], "stable") is None
    assert run.parse_answer(response(200, generated), "wrong-id", "canary") is None

    report = run.summarize(
        [
            run.Sample("during", 200, 10, generated),
            run.Sample("during", 200, 20, fallback),
            run.Sample("during", 200, 30),
        ]
    )

    assert report["generated_by_provider"] == {"omniroute": 1}
    assert report["degradations"] == {"dense_skipped": 1, "extractive_fallback": 1}
    assert report["invalid_success_responses"] == 1
    assert report["responses_by_variant"] == {"canary": 2}


def test_cli_uses_only_the_supported_route_header(monkeypatch, tmp_path):
    def fake_run(args, headers):
        assert args.target == "http://127.0.0.1:8102"
        assert headers == {"Authorization": "Bearer local-key", "X-Ragwatch-Route": "canary"}
        return {"total": run.summarize([run.Sample("during", 200, 10, answer("omniroute"))])}

    monkeypatch.setattr(run, "run", fake_run)
    monkeypatch.setenv("LOCAL_TEST_KEY", "local-key")
    output = tmp_path / "run.json"
    result = run.main(
        [
            "failover",
            "--target",
            "http://127.0.0.1:8102",
            "--variant",
            "canary",
            "--api-key-env",
            "LOCAL_TEST_KEY",
            "--output",
            str(output),
        ]
    )
    assert result == 0
    assert "local-key" not in output.read_text(encoding="utf-8")
