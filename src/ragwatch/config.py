"""Runtime settings, read from RAGWATCH_* environment variables and an optional .env file."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ragwatch.faults import parse_stage_delays

ProviderName = Literal["ollama", "omniroute", "nim", "fake"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAGWATCH_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    database_url: str = "postgresql://ragwatch:ragwatch@127.0.0.1:55432/ragwatch"

    corpus_dir: Path = Path("data/corpus")
    prompts_dir: Path = Path("prompts")
    retrieval_config: Path = Path("config/retrieval.yaml")
    pricing_config: Path = Path("config/pricing.yaml")
    model_cache_dir: Path = Path(".cache/models")

    embedder: Literal["ollama", "hashing"] = "ollama"
    ollama_url: str = "http://127.0.0.1:11434"
    embed_model: str = "qwen3-embedding:0.6b"
    ollama_model: str = "qwen3:8b"
    # 6144 leaves room on an 8 GB GPU for qwen3:8b next to the embedding model.
    ollama_num_ctx: int = 6144
    ollama_keep_alive: str = "30m"

    omniroute_base_url: str = "http://127.0.0.1:20128/v1"
    omniroute_api_key: SecretStr | None = None
    omniroute_model: str = Field("auto", min_length=1)
    omniroute_rpm: float = Field(25.0, gt=0, allow_inf_nan=False)
    omniroute_daily_requests: int = Field(2000, ge=0)
    omniroute_daily_cost_usd: float | None = Field(None, ge=0, allow_inf_nan=False)

    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nim_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("RAGWATCH_NIM_API_KEY", "NVIDIA_API_KEY")
    )
    nim_model: str = "nvidia/nemotron-3-super-120b-a12b"
    nim_chat_template_kwargs: dict[str, Any] = Field(
        default_factory=lambda: {"enable_thinking": False}
    )
    nim_rpm: float = 25.0
    nim_daily_requests: int = 2000
    nim_daily_cost_usd: float | None = None

    primary_provider: ProviderName = "ollama"
    secondary_provider: ProviderName | Literal["none"] = "omniroute"

    api_keys: str = ""  # comma-separated static bearer keys; empty disables authentication
    # MLflow tracking server for `ragwatch eval run`; unset means no tracking.
    mlflow_url: str | None = None
    # Pushgateway that `index build`, `eval run` and `eval answers` push their results to, as
    # the host reaches it (http://127.0.0.1:9091 for the compose service); unset means no push.
    pushgateway_url: str | None = None
    release: str = Field(
        "dev",
        validation_alias=AliasChoices("RAGWATCH_IMAGE_RELEASE", "RAGWATCH_RELEASE", "release"),
    )
    variant: str = "stable"
    environment: str = "local"  # the deployment.environment of traces and logs
    # OTLP/HTTP endpoint for the API's traces and logs ({endpoint}/v1/traces, /v1/logs);
    # unset or empty means no export, so tests and the CLI stay quiet.
    otel_endpoint: str | None = None
    # Record prompt and completion content in spans, and the question in the access log.
    otel_capture_content: bool = Field(
        default=False,
        validation_alias=AliasChoices("RAGWATCH_OTEL_CAPTURE_CONTENT", "OTEL_CAPTURE_CONTENT"),
    )
    # Polling intervals: zero or less would make the poller a busy loop.
    index_poll_seconds: float = Field(30.0, gt=0)
    warm_check_seconds: float = Field(15.0, gt=0)  # interval of the model keeper's /api/ps checks
    # Fault injection for drills (ragwatch.faults): added latency per stage, "stage=ms,...".
    # Empty means none; a malformed value fails here, at startup.
    fault_stage_delay_ms: str = ""
    # The share of eligible answers (real traffic, generated, not a refusal) that the worker's
    # judge scores, drawn when the request row is written (design §9).
    judge_sample_rate: float = Field(0.2, ge=0, le=1)
    judge_model: str = Field("qwen3:8b", min_length=1)
    judge_backlog_cap: int = Field(500, gt=0)
    judge_max_attempts: int = Field(3, gt=0)
    judge_stale_claim_s: float = Field(300.0, gt=0, allow_inf_nan=False)
    judge_call_timeout_s: float = Field(15.0, gt=0, allow_inf_nan=False)
    judge_pass_budget_s: float = Field(5.0, gt=0, allow_inf_nan=False)
    # The calibrated reference has thresholds only for windows of 30 to 100 requests.
    drift_dir: Path = Path("eval/drift")
    drift_window: int = Field(100, ge=30, le=100)
    drift_min_window: int = Field(30, ge=30, le=100)
    # The worker's retention (design §6): request rows, with their feedback and judge results,
    # are deleted after retention_days; drift reports after drift_retention_days.
    retention_days: int = Field(30, gt=0)
    drift_retention_days: int = Field(90, gt=0)

    @field_validator("fault_stage_delay_ms")
    @classmethod
    def _check_stage_delays(cls, value: str) -> str:
        parse_stage_delays(value)  # raises a ValueError that names the offending entry
        return value

    @field_validator("judge_model", mode="before")
    @classmethod
    def _strip_judge_model(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_drift_window(self) -> Settings:
        if self.drift_min_window > self.drift_window:
            raise ValueError("drift_min_window cannot exceed drift_window")
        return self

    @property
    def api_key_set(self) -> frozenset[str]:
        return frozenset(key.strip() for key in self.api_keys.split(",") if key.strip())

    @property
    def nim_key(self) -> str:
        return self.nim_api_key.get_secret_value() if self.nim_api_key else ""

    @property
    def omniroute_key(self) -> str:
        return self.omniroute_api_key.get_secret_value() if self.omniroute_api_key else ""
