import os

import pytest
from pydantic import ValidationError

from ragwatch.config import Settings


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in list(os.environ):
        if name.startswith("RAGWATCH_") or name in ("NVIDIA_API_KEY", "OTEL_CAPTURE_CONTENT"):
            monkeypatch.delenv(name, raising=False)


def test_defaults():
    settings = Settings(_env_file=None)
    assert settings.primary_provider == "ollama"
    assert settings.secondary_provider == "omniroute"
    assert settings.omniroute_base_url == "http://127.0.0.1:20128/v1"
    assert settings.omniroute_model == "auto"
    assert settings.omniroute_rpm == 25.0
    assert settings.omniroute_daily_requests == 2000
    assert settings.omniroute_key == ""
    assert settings.ollama_num_ctx == 6144
    assert settings.nim_model == "nvidia/nemotron-3-super-120b-a12b"
    assert settings.nim_chat_template_kwargs == {"enable_thinking": False}
    assert settings.nim_rpm == 25.0
    assert settings.nim_daily_requests == 2000
    assert settings.index_poll_seconds == 30.0
    assert settings.warm_check_seconds == 15.0
    assert settings.nim_key == ""
    assert settings.api_key_set == frozenset()
    assert settings.mlflow_url is None  # evaluation runs are not tracked by default


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("RAGWATCH_PRIMARY_PROVIDER", "nim")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("RAGWATCH_API_KEYS", "alpha, beta,")
    monkeypatch.setenv("RAGWATCH_NIM_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": true}')
    monkeypatch.setenv("RAGWATCH_MLFLOW_URL", "http://127.0.0.1:5500")
    settings = Settings(_env_file=None)
    assert settings.primary_provider == "nim"
    assert settings.nim_key == "nvapi-test"
    assert settings.api_key_set == {"alpha", "beta"}
    assert settings.nim_chat_template_kwargs == {"enable_thinking": True}
    assert settings.mlflow_url == "http://127.0.0.1:5500"


def test_empty_values_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    monkeypatch.setenv("RAGWATCH_PRIMARY_PROVIDER", "")
    settings = Settings(_env_file=None)
    assert settings.nim_key == ""
    assert settings.primary_provider == "ollama"


def test_omniroute_environment_settings(monkeypatch):
    monkeypatch.setenv("RAGWATCH_OMNIROUTE_API_KEY", "gateway-test")
    monkeypatch.setenv("RAGWATCH_OMNIROUTE_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv("RAGWATCH_OMNIROUTE_MODEL", "ragwatch-backup")
    monkeypatch.setenv("RAGWATCH_OMNIROUTE_RPM", "12.5")
    monkeypatch.setenv("RAGWATCH_OMNIROUTE_DAILY_REQUESTS", "0")
    monkeypatch.setenv("RAGWATCH_OMNIROUTE_DAILY_COST_USD", "1.25")
    settings = Settings(_env_file=None)
    assert settings.omniroute_key == "gateway-test"
    assert "gateway-test" not in repr(settings)
    assert settings.omniroute_base_url == "https://gateway.example/v1"
    assert settings.omniroute_model == "ragwatch-backup"
    assert settings.omniroute_rpm == 12.5
    assert settings.omniroute_daily_requests == 0
    assert settings.omniroute_daily_cost_usd == 1.25


def test_release_image_revision_takes_precedence_over_compose_label(monkeypatch):
    monkeypatch.setenv("RAGWATCH_RELEASE", "dev-canary")
    monkeypatch.setenv("RAGWATCH_IMAGE_RELEASE", "")
    assert Settings(_env_file=None).release == "dev-canary"

    monkeypatch.setenv("RAGWATCH_IMAGE_RELEASE", "abc123")
    assert Settings(_env_file=None).release == "abc123"
    assert Settings(_env_file=None, release="test-release").release == "test-release"


def test_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("RAGWATCH_PRIMARY_PROVIDER", "openai")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


@pytest.mark.parametrize("name", ["warm_check_seconds", "index_poll_seconds"])
@pytest.mark.parametrize("value", [0, -1.5])
def test_polling_intervals_must_be_positive(name, value):
    """A zero or negative interval would turn the keeper or the index poller into a busy loop."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})


def test_telemetry_export_and_content_capture_are_off_by_default():
    settings = Settings(_env_file=None)
    assert settings.otel_endpoint is None
    assert settings.otel_capture_content is False
    assert settings.environment == "local"


def test_telemetry_settings_from_the_environment(monkeypatch):
    monkeypatch.setenv("RAGWATCH_OTEL_ENDPOINT", "http://127.0.0.1:4318")
    monkeypatch.setenv("OTEL_CAPTURE_CONTENT", "true")
    monkeypatch.setenv("RAGWATCH_ENVIRONMENT", "staging")
    settings = Settings(_env_file=None)
    assert settings.otel_endpoint == "http://127.0.0.1:4318"
    assert settings.otel_capture_content is True
    assert settings.environment == "staging"


def test_an_empty_endpoint_turns_the_export_off(monkeypatch):
    monkeypatch.setenv("RAGWATCH_OTEL_ENDPOINT", "")
    assert Settings(_env_file=None).otel_endpoint is None


def test_the_pushgateway_url_is_unset_by_default_and_read_from_the_environment(monkeypatch):
    assert Settings(_env_file=None).pushgateway_url is None  # no push
    monkeypatch.setenv("RAGWATCH_PUSHGATEWAY_URL", "http://127.0.0.1:9091")
    assert Settings(_env_file=None).pushgateway_url == "http://127.0.0.1:9091"
    monkeypatch.setenv("RAGWATCH_PUSHGATEWAY_URL", "")
    assert Settings(_env_file=None).pushgateway_url is None


def test_judge_sampling_and_retention_defaults_and_environment(monkeypatch):
    settings = Settings(_env_file=None)
    assert settings.judge_sample_rate == 0.2
    assert (settings.retention_days, settings.drift_retention_days) == (30, 90)
    monkeypatch.setenv("RAGWATCH_JUDGE_SAMPLE_RATE", "0.5")
    monkeypatch.setenv("RAGWATCH_RETENTION_DAYS", "7")
    monkeypatch.setenv("RAGWATCH_DRIFT_RETENTION_DAYS", "120")
    settings = Settings(_env_file=None)
    assert settings.judge_sample_rate == 0.5
    assert (settings.retention_days, settings.drift_retention_days) == (7, 120)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("judge_sample_rate", -0.1),
        ("judge_sample_rate", 1.01),
        ("retention_days", 0),
        ("drift_retention_days", 0),
    ],
)
def test_judge_sampling_and_retention_settings_are_validated(name, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})
