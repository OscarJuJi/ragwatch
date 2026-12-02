"""A small MLflow tracking client over the REST API, without the MLflow SDK.

Endpoints, payloads and limits follow the pinned server (ghcr.io/mlflow/mlflow:v3.16.1): its
REST API reference, `mlflow/utils/validation.py`, and requests to a live server. That server
truncates long param values silently, stores a boolean metric as 1.0 and ignores an unknown
run status, so this client checks values itself before sending them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import quote, urlparse

import httpx

API = "/api/2.0/mlflow"
ARTIFACTS_API = "/api/2.0/mlflow-artifacts/artifacts"
# Limits of one log-batch request.
MAX_PARAMS_PER_BATCH = 100
MAX_METRICS_PER_BATCH = 1000
MAX_ENTITIES_PER_BATCH = 1000
MAX_BATCH_BYTES = 1_000_000
# Limits of every key and value.
MAX_KEY_LENGTH = 250
MAX_PARAM_VALUE_LENGTH = 6000
MAX_TAG_VALUE_LENGTH = 8000
RUN_STATUSES = ("FINISHED", "FAILED")


class TrackingError(RuntimeError):
    """The server was unreachable or refused a request, or a value exceeds MLflow's limits."""

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code  # MLflow's error code, e.g. RESOURCE_DOES_NOT_EXIST


@dataclass(frozen=True)
class MlflowRun:
    run_id: str
    experiment_id: str
    artifact_uri: str


def _encode(payload: object) -> bytes:
    """The exact request body, so that its size can be checked before sending."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8")


def _check_key(key: object, kind: str) -> str:
    if not isinstance(key, str) or not 0 < len(key) <= MAX_KEY_LENGTH:
        raise TrackingError(f"{kind} key must be 1 to {MAX_KEY_LENGTH} characters: {key!r:.80}")
    return key


def _check_text(key: str, value: object, kind: str, limit: int) -> str:
    if not isinstance(value, str):
        raise TrackingError(f"{kind} {key!r} must be a string, got {type(value).__name__}")
    if len(value) > limit:
        raise TrackingError(f"{kind} {key!r} exceeds {limit} characters ({len(value)})")
    return value


def _check_metric(key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TrackingError(f"metric {key!r} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise TrackingError(f"metric {key!r} must be finite, got {value!r}")
    return float(value)


def _field(payload: Mapping, *path: str) -> str:
    value: object = payload
    for key in path:
        value = value.get(key) if isinstance(value, Mapping) else None
    if not isinstance(value, str) or not value:
        raise TrackingError(f"unexpected MLflow response: no {'.'.join(path)}")
    return value


def _describe(response: httpx.Response) -> tuple[str | None, str]:
    """MLflow's error code and message, or the start of a non-JSON body."""
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and isinstance(body.get("message"), str):
        code = body.get("error_code") if isinstance(body.get("error_code"), str) else None
        message = body["message"][:300]
        return code, f"{code}: {message}" if code else message
    return None, response.text[:200] or response.reason_phrase


class MlflowClient:
    def __init__(
        self, base_url: str, *, client: httpx.Client | None = None, timeout_s: float = 30.0
    ) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"MLflow URL must be http(s)://host[:port], got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client()
        self._timeout_s = timeout_s

    def _call(
        self,
        method: str,
        path: str,
        *,
        payload: object = None,
        params: Mapping[str, str] | None = None,
        content: bytes | None = None,
    ) -> dict:
        headers = {}
        if payload is not None:
            content = _encode(payload)
            headers["Content-Type"] = "application/json"  # required by the server
        try:
            response = self._client.request(
                method,
                self.base_url + path,
                params=params,
                content=content,
                headers=headers,
                timeout=self._timeout_s,
            )
        except httpx.HTTPError as exc:
            raise TrackingError(f"MLflow {method} {path} failed: {exc!r}") from exc
        if response.status_code != 200:
            code, detail = _describe(response)
            raise TrackingError(
                f"MLflow {method} {path} failed: HTTP {response.status_code}: {detail}",
                error_code=code,
            )
        if not response.content:  # an artifact upload answers with an empty body
            return {}
        try:
            body = response.json()
        except ValueError as exc:
            raise TrackingError(f"MLflow {method} {path} returned invalid JSON") from exc
        if not isinstance(body, dict):
            kind = type(body).__name__
            raise TrackingError(f"MLflow {method} {path} returned a {kind}, not an object")
        return body

    def get_or_create_experiment(self, name: str) -> str:
        """Return the id of the experiment with this name, creating it if it does not exist."""
        try:
            body = self._call(
                "GET", f"{API}/experiments/get-by-name", params={"experiment_name": name}
            )
        except TrackingError as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                raise
            body = self._call("POST", f"{API}/experiments/create", payload={"name": name})
            return _field(body, "experiment_id")
        return _field(body, "experiment", "experiment_id")

    def create_run(
        self, experiment_id: str, *, run_name: str, start_time_ms: int, tags: Mapping[str, str]
    ) -> MlflowRun:
        tag_list = [
            {
                "key": _check_key(key, "tag"),
                "value": _check_text(key, value, "tag", MAX_TAG_VALUE_LENGTH),
            }
            for key, value in tags.items()
        ]
        body = self._call(
            "POST",
            f"{API}/runs/create",
            payload={
                "experiment_id": experiment_id,
                "run_name": run_name,
                "start_time": start_time_ms,
                "tags": tag_list,
            },
        )
        return MlflowRun(
            _field(body, "run", "info", "run_id"),
            _field(body, "run", "info", "experiment_id"),
            _field(body, "run", "info", "artifact_uri"),
        )

    def log_batch(
        self,
        run_id: str,
        *,
        params: Mapping[str, str],
        metrics: Mapping[str, float],
        timestamp_ms: int,
        step: int = 0,
    ) -> None:
        """Log params and metrics in as few requests as the batch limits allow, in order."""
        entities = [
            (
                "params",
                {
                    "key": _check_key(key, "param"),
                    "value": _check_text(key, value, "param", MAX_PARAM_VALUE_LENGTH),
                },
            )
            for key, value in params.items()
        ]
        entities += [
            (
                "metrics",
                {
                    "key": _check_key(key, "metric"),
                    "value": _check_metric(key, value),
                    "timestamp": timestamp_ms,
                    "step": step,
                },
            )
            for key, value in metrics.items()
        ]
        limits = {"params": MAX_PARAMS_PER_BATCH, "metrics": MAX_METRICS_PER_BATCH}

        def empty() -> dict:
            return {"run_id": run_id, "params": [], "metrics": []}

        batches = [empty()]
        size = len(_encode(empty()))
        for kind, entity in entities:
            extra = len(_encode(entity)) + 1  # the entity and its separating comma
            batch = batches[-1]
            full = len(batch["params"]) + len(batch["metrics"]) == MAX_ENTITIES_PER_BATCH
            if len(batch[kind]) == limits[kind] or full or size + extra > MAX_BATCH_BYTES:
                batches.append(empty())
                size = len(_encode(empty()))
            batches[-1][kind].append(entity)
            size += extra
        for batch in batches:
            if batch["params"] or batch["metrics"]:
                self._call("POST", f"{API}/runs/log-batch", payload=batch)

    def log_artifact(self, run: MlflowRun, path: str, content: bytes) -> None:
        """Upload one file under the run's artifact root through the server's artifact proxy."""
        location = urlparse(run.artifact_uri)
        if location.scheme != "mlflow-artifacts":
            raise TrackingError(
                f"the run's artifact location {run.artifact_uri} is not proxied by the server; "
                "start it with --serve-artifacts"
            )
        target = quote(f"{location.path.strip('/')}/{path}")
        self._call("PUT", f"{ARTIFACTS_API}/{target}", content=content)

    def terminate_run(self, run_id: str, status: str, *, end_time_ms: int) -> None:
        if status not in RUN_STATUSES:
            raise ValueError(f"run status must be FINISHED or FAILED, got {status!r}")
        self._call(
            "POST",
            f"{API}/runs/update",
            payload={"run_id": run_id, "status": status, "end_time": end_time_ms},
        )

    def run_url(self, run: MlflowRun) -> str:
        """The run's page in the MLflow UI."""
        return f"{self.base_url}/#/experiments/{run.experiment_id}/runs/{run.run_id}"
