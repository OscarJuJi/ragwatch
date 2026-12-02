"""Compose and Prometheus wiring for the worker and optional canary."""

from pathlib import Path

import yaml

from ragwatch.config import Settings
from ragwatch.worker.metrics import WorkerMetrics

ROOT = Path(__file__).parents[2]
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
PROMETHEUS = yaml.safe_load(
    (ROOT / "deploy" / "prometheus" / "prometheus.yml").read_text(encoding="utf-8")
)


def test_every_published_port_binds_to_127_0_0_1():
    for name, service in COMPOSE["services"].items():
        for port in service.get("ports", ()):
            assert port.startswith("127.0.0.1:"), (name, port)


def test_the_worker_runs_the_api_image_as_ragwatch_worker():
    worker, api = COMPOSE["services"]["worker"], COMPOSE["services"]["api"]
    assert worker["build"] == api["build"] == "."
    assert worker["command"][:2] == ["ragwatch", "worker"]
    assert worker["command"][2:] == ["--host", "0.0.0.0", "--port", "8001"]
    assert worker["ports"] == ["127.0.0.1:${RAGWATCH_WORKER_PORT:-8101}:8001"]
    assert worker["depends_on"] == {"postgres": {"condition": "service_healthy"}}
    assert worker["restart"] == "unless-stopped" and worker["mem_limit"]
    defaults = Settings.model_fields
    grace_seconds = float(worker["stop_grace_period"].removesuffix("s"))
    # An admitted attempt can make two calls, each with one extra read timeout after its deadline.
    minimum_grace = (
        defaults["judge_pass_budget_s"].default + 4 * defaults["judge_call_timeout_s"].default + 12
    )
    assert grace_seconds >= minimum_grace
    assert worker["env_file"] == api["env_file"]


def test_the_worker_gets_the_database_ollama_and_its_own_otel_endpoint():
    environment = COMPOSE["services"]["worker"]["environment"]
    api = COMPOSE["services"]["api"]["environment"]
    for name in ("RAGWATCH_DATABASE_URL", "RAGWATCH_OLLAMA_URL", "RAGWATCH_OLLAMA_KEEP_ALIVE"):
        assert environment[name] == api[name]
    # A compose-only name, like the api's, so that a host-side RAGWATCH_OTEL_ENDPOINT in .env
    # cannot leak into the container.
    assert (
        environment["RAGWATCH_OTEL_ENDPOINT"]
        == "${WORKER_OTEL_ENDPOINT-http://otel-collector:4318}"
    )


def test_the_worker_healthcheck_asks_its_own_healthz():
    test = COMPOSE["services"]["worker"]["healthcheck"]["test"]
    assert "http://127.0.0.1:8001/healthz" in " ".join(test)


def test_prometheus_scrapes_the_worker_in_openmetrics():
    jobs = {job["job_name"]: job for job in PROMETHEUS["scrape_configs"]}
    worker = jobs["worker"]
    assert worker["static_configs"] == [{"targets": ["worker:8001"]}]
    assert worker["scrape_protocols"][0] == "OpenMetricsText1.0.0"
    assert worker["scrape_protocols"] == jobs["api"]["scrape_protocols"]


def test_prometheus_keeps_the_job_label_of_the_workers_own_series():
    """The worker_job_* series name the job of each run in a label called `job`, which is also
    what Prometheus calls the label it puts on every target. Unless the scrape honors the
    scraped labels, Prometheus renames this one to exported_job, and every query on
    {job="judge"} (a dashboard, an alert) matches nothing."""
    exposition = WorkerMetrics(("judge", "drift", "retention")).render(None)[0].decode()
    assert 'job="judge"' in exposition
    jobs = {job["job_name"]: job for job in PROMETHEUS["scrape_configs"]}
    assert jobs["worker"]["honor_labels"] is True


def test_canary_is_opt_in_and_reuses_the_stable_api_dependencies():
    services = COMPOSE["services"]
    stable, canary = services["api"], services["api-canary"]
    assert canary["profiles"] == services["nginx"]["profiles"] == ["canary"]
    assert "profiles" not in stable
    assert canary["ports"] == []
    assert canary["build"] == stable["build"]
    assert canary["env_file"] == stable["env_file"]
    assert canary["volumes"] == stable["volumes"]
    for key in (
        "RAGWATCH_DATABASE_URL",
        "RAGWATCH_OLLAMA_URL",
        "RAGWATCH_OMNIROUTE_BASE_URL",
        "RAGWATCH_OTEL_ENDPOINT",
    ):
        assert canary["environment"][key] == stable["environment"][key]
    assert "host.docker.internal:20128/v1" in stable["environment"]["RAGWATCH_OMNIROUTE_BASE_URL"]


def test_failover_overlay_routes_only_the_canary_to_the_authenticated_fixture():
    path = ROOT / "loadtest" / "failover.compose.yaml"
    services = yaml.safe_load(path.read_text(encoding="utf-8"))["services"]
    assert "api" not in services
    canary = services["api-canary"]["environment"]
    gateway = services["drill-omniroute"]
    assert canary["RAGWATCH_SECONDARY_PROVIDER"] == "omniroute"
    assert canary["RAGWATCH_OMNIROUTE_BASE_URL"] == "http://drill-omniroute:8080/v1"
    assert canary["RAGWATCH_OMNIROUTE_MODEL"] == gateway["environment"]["FIXTURE_MODEL"]
    assert gateway["environment"]["FIXTURE_REQUIRE_MODEL_AUTH"] == "1"
    assert gateway["profiles"] == ["canary"] and "ports" not in gateway


def test_candidate_release_and_fault_are_independent_of_stable():
    stable = COMPOSE["services"]["api"]["environment"]
    candidate = COMPOSE["services"]["api-canary"]["environment"]
    assert stable["RAGWATCH_RELEASE"] == "${RAGWATCH_RELEASE:-dev}"
    assert candidate["RAGWATCH_RELEASE"] == "${RAGWATCH_CANARY_RELEASE:-dev-canary}"
    assert candidate["RAGWATCH_VARIANT"] == "canary"
    assert stable["RAGWATCH_FAULT_STAGE_DELAY_MS"] == "${RAGWATCH_FAULT_STAGE_DELAY_MS:-}"
    assert candidate["RAGWATCH_FAULT_STAGE_DELAY_MS"] == (
        "${RAGWATCH_CANARY_FAULT_STAGE_DELAY_MS:-}"
    )


def test_the_same_candidate_image_can_be_promoted_to_stable_and_worker():
    services = COMPOSE["services"]
    assert services["api-canary"]["image"] == "${RAGWATCH_CANARY_IMAGE:-}"
    assert services["api"]["image"] == services["worker"]["image"] == "${RAGWATCH_STABLE_IMAGE:-}"


def test_canary_scrape_discovers_only_running_targets_and_preserves_label_semantics():
    jobs = {job["job_name"]: job for job in PROMETHEUS["scrape_configs"]}
    canary = jobs["api-canary"]
    assert "static_configs" not in canary
    assert canary["dns_sd_configs"] == [
        {"names": ["api-canary"], "type": "A", "port": 8000, "refresh_interval": "15s"}
    ]
    assert canary["scrape_protocols"] == jobs["api"]["scrape_protocols"]
    assert {rule["target_label"] for rule in canary["relabel_configs"]} == {"instance"}


def test_nginx_can_start_without_a_candidate_and_resets_to_stable_on_restart():
    services = COMPOSE["services"]
    nginx = services["nginx"]
    assert "http://127.0.0.1:8000/readyz" in " ".join(services["api-canary"]["healthcheck"]["test"])
    assert nginx["depends_on"] == {"api": {"condition": "service_healthy"}}
    assert "./deploy/nginx:/etc/nginx/conf.d:ro" in nginx["volumes"]
    assert nginx["tmpfs"] == ["/etc/nginx/routing"]
