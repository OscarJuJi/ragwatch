"""End-to-end smoke check of the running stack (`ragwatch smoke`): one request's signals, end
to end.

It asks a few questions through the API, the first streamed and then alternating, and rates
the first answer (unless told not to). Then it checks, with bounded retries, that the signals
of those requests arrived where Grafana reads them:

- Prometheus: the api target is up, and the exemplars of the two latency histograms that
  every answer observes (http_request_duration_seconds for /v1/ask, and
  rag_stage_duration_seconds) hold every trace id;
- Tempo: each trace exists, with the server span, pipeline, the stage spans and the
  `chat <model>` call of the answering model;
- Loki, through Grafana's datasource proxy: the traces-to-logs query of each trace returns at
  least one line;
- Grafana: the provisioned datasources are healthy and the four dashboards load.

The asks are spaced (16 s by default) from the end of one answer to the start of the next: the
API's Prometheus client library exposes only the latest exemplar of each histogram bucket, and
Prometheus scrapes every 15 s, so of two answers in one bucket within a scrape interval only the
later one's exemplar would be stored.

Its requests are real traffic, so they say what they are: each ask carries an X-Request-ID of
`smoke-<uuid hex>`, which becomes its request id, and the feedback has the reason
"ragwatch smoke".

It needs the whole compose stack and Ollama, so it runs locally, not in CI.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, TextIO

import httpx

from ragwatch.observability.tracing import STAGE_SPANS
from ragwatch.synthetic import REQUEST_ID_PREFIX

DEFAULT_QUESTION = "Is emotion recognition in the workplace prohibited under the AI Act?"
SERVER_SPAN = "POST /v1/ask"
PIPELINE_SPAN = "pipeline"
# Spans of the stages that are not timed, so not in an answer's timings: they always run.
UNTIMED_STAGES = ("build_prompt", "check_answer", "log_request")
# The latency histograms every answer observes, with its trace id as the exemplar.
LATENCY_HISTOGRAMS = (
    ("http_request_duration_seconds", 'http_request_duration_seconds_bucket{route="/v1/ask"}'),
    ("rag_stage_duration_seconds", "rag_stage_duration_seconds_bucket"),
)
API_JOB = "api"  # the Prometheus scrape job of the API (deploy/prometheus/prometheus.yml)
LOGS_SELECTOR = '{service_name="ragwatch-api"}'
DATASOURCES = ("prometheus", "tempo", "loki")  # uids in deploy/grafana/provisioning/
DASHBOARDS = ("ragwatch-service", "ragwatch-pipeline", "ragwatch-llm", "ragwatch-quality")
POLL_INTERVAL_S = 2.0
FEEDBACK_REASON = "ragwatch smoke"
# Time ranges reach this far back from the start, for clocks that disagree a little.
RANGE_MARGIN_S = 300.0


@dataclass(frozen=True)
class Endpoints:
    """Where the stack listens; the defaults are the compose ports of .env.example."""

    api: str = "http://127.0.0.1:8100"
    prometheus: str = "http://127.0.0.1:9090"
    tempo: str = "http://127.0.0.1:3200"
    grafana: str = "http://127.0.0.1:3000"


@dataclass(frozen=True)
class SmokeOptions:
    endpoints: Endpoints = field(default_factory=Endpoints)
    asks: int = 2
    spacing_s: float = 16.0  # from the end of one answer to the start of the next
    wait_s: float = 90.0  # how long the checks, together, wait for the signals to arrive
    question: str = DEFAULT_QUESTION
    api_key: str | None = None
    feedback: bool = True  # rate the first answer (a real feedback row, marked as the smoke's)
    ask_timeout_s: float = 120.0  # an answer may take the 90 s generation timeout
    request_timeout_s: float = 10.0  # every other request


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Answer:
    """What one ask returned: enough to know which spans its trace must hold."""

    stream: bool
    trace_id: str | None = None
    request_id: str | None = None
    model: str | None = None
    degraded: tuple[str, ...] = ()
    timed_stages: tuple[str, ...] = ()
    seconds: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.trace_id is not None


def _error_detail(exc: BaseException) -> str:
    message = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _sse_events(text: str) -> Iterable[tuple[str, Any]]:
    for block in text.replace("\r\n", "\n").split("\n\n"):
        name, data = "message", []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if data:
            yield name, json.loads("\n".join(data))


class _GiveUp(Exception):
    """A check failed in a way that waiting cannot fix: it is not retried."""


class Smoke:
    """One run: the asks, the feedback and the checks, recorded in order as Check rows."""

    def __init__(
        self,
        options: SmokeOptions,
        client: httpx.Client,
        *,
        sleep: Callable[[float], None],
        clock: Callable[[], float],
        wall_clock: Callable[[], float],
        progress: TextIO,
    ) -> None:
        self.options = options
        self.client = client
        self.sleep = sleep
        self.clock = clock
        self.wall_clock = wall_clock
        self.progress = progress
        self.checks: list[Check] = []
        self.started_wall = wall_clock()

    # Requests

    def _api_headers(self) -> dict[str, str]:
        key = self.options.api_key
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        response = self.client.get(url, params=params, timeout=self.options.request_timeout_s)
        response.raise_for_status()
        return response.json()

    def _say(self, message: str) -> None:
        print(message, file=self.progress, flush=True)

    # Polling: every check retries until it passes or the shared deadline passes

    def _poll(self, name: str, attempt: Callable[[], tuple[bool, str]], deadline: float) -> None:
        while True:
            try:
                ok, detail = attempt()
            except _GiveUp as exc:
                self.checks.append(Check(name, False, str(exc)))
                return
            except httpx.HTTPStatusError as exc:
                ok, detail = False, f"HTTP {exc.response.status_code}"
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                ok, detail = False, _error_detail(exc)
            if ok or self.clock() >= deadline:
                break
            self.sleep(min(POLL_INTERVAL_S, max(0.0, deadline - self.clock())))
        if not ok:
            detail = f"{detail} after {self.options.wait_s:g} s"
        self.checks.append(Check(name, ok, detail))

    # The asks and the feedback

    def ask(self, number: int, stream: bool) -> Answer:
        name = f"ask {number} (streamed)" if stream else f"ask {number}"
        self._say(f"{name}: {self.options.question!r}")
        started = self.clock()
        try:
            answer = self._ask(stream, started)
        except httpx.HTTPError as exc:
            answer = Answer(stream, error=_error_detail(exc))
        except (ValueError, KeyError, TypeError) as exc:
            answer = Answer(stream, error=f"unreadable answer: {_error_detail(exc)}")
        if answer.ok:
            degraded = ", ".join(answer.degraded) or "none"
            detail = f"200 in {answer.seconds:.1f} s, trace {answer.trace_id}, degraded {degraded}"
        else:
            detail = answer.error or "no X-Trace-ID (is the API's trace export on?)"
        self.checks.append(Check(name, answer.ok, detail))
        return answer

    def _ask(self, stream: bool, started: float) -> Answer:
        response = self.client.post(
            f"{self.options.endpoints.api}/v1/ask",
            json={"question": self.options.question, "stream": stream},
            headers={
                **self._api_headers(),
                "X-Request-ID": f"{REQUEST_ID_PREFIX}{uuid.uuid4().hex}",
            },
            timeout=self.options.ask_timeout_s,
        )
        seconds = self.clock() - started
        if response.status_code != 200:
            return Answer(stream, seconds=seconds, error=f"HTTP {response.status_code}")
        if stream:
            events = dict(_sse_events(response.text))
            if "error" in events:
                error = events["error"]
                detail = error.get("detail", error) if isinstance(error, dict) else error
                return Answer(stream, seconds=seconds, error=f"stream error: {detail}")
            if "final" not in events:
                return Answer(stream, seconds=seconds, error="the stream ended without an answer")
            body = events["final"]
        else:
            body = response.json()
        trace_id = response.headers.get("x-trace-id")
        return Answer(
            stream,
            trace_id=trace_id,
            request_id=body["request_id"],
            model=body.get("model"),
            degraded=tuple(body.get("degraded") or ()),
            timed_stages=tuple(body.get("timings_ms") or ()),
            seconds=seconds,
            error=None if trace_id else "no X-Trace-ID (is the API's trace export on?)",
        )

    def feedback(self, answers: list[Answer], deadline: float) -> None:
        rated = next((a for a in answers if a.request_id), None)
        if rated is None:
            self.checks.append(Check("feedback", False, "no answer to rate"))
            return

        def attempt() -> tuple[bool, str]:
            response = self.client.post(
                f"{self.options.endpoints.api}/v1/feedback",
                json={"request_id": rated.request_id, "rating": "up", "reason": FEEDBACK_REASON},
                headers=self._api_headers(),
                timeout=self.options.request_timeout_s,
            )
            detail = f"{response.status_code} for request {rated.request_id}"
            # Only a 404 is retried: the request row is not written yet (the API writes it
            # asynchronously). Any other refusal will not change by waiting.
            if response.status_code not in (204, 404):
                raise _GiveUp(detail)
            return response.status_code == 204, detail

        self._poll("feedback", attempt, deadline)

    # The checks

    def _range_ns(self) -> tuple[str, str]:
        start = int((self.started_wall - RANGE_MARGIN_S) * 1e9)
        end = int((self.wall_clock() + 60) * 1e9)
        return str(start), str(end)

    def check_target(self, deadline: float) -> None:
        def attempt() -> tuple[bool, str]:
            data = self._get_json(f"{self.options.endpoints.prometheus}/api/v1/targets")
            targets = [
                t for t in data["data"]["activeTargets"] if t["labels"].get("job") == API_JOB
            ]
            if not targets:
                return False, f"no target of job {API_JOB!r}"
            health = sorted({t["health"] for t in targets})
            return health == ["up"], "/".join(health)

        self._poll(f"prometheus: {API_JOB} target", attempt, deadline)

    def check_exemplars(self, trace_ids: list[str], deadline: float) -> None:
        for name, selector in LATENCY_HISTOGRAMS:

            def attempt(selector: str = selector) -> tuple[bool, str]:
                data = self._get_json(
                    f"{self.options.endpoints.prometheus}/api/v1/query_exemplars",
                    {
                        "query": selector,
                        "start": f"{self.started_wall - RANGE_MARGIN_S:.3f}",
                        "end": f"{self.wall_clock() + 60:.3f}",
                    },
                )
                found = {
                    exemplar["labels"].get("trace_id")
                    for series in data["data"]
                    for exemplar in series["exemplars"]
                }
                missing = [t for t in trace_ids if t not in found]
                detail = f"{len(trace_ids) - len(missing)}/{len(trace_ids)} trace ids"
                if missing:
                    detail += f"; missing {', '.join(missing)}"
                return not missing, detail

            self._poll(f"prometheus: exemplars {name}", attempt, deadline)

    @staticmethod
    def expected_spans(answer: Answer) -> list[str]:
        """The spans the answer's trace must hold: the timed stages its timings list (a
        skipped dense search or reranking has none), the untimed ones, and its model call."""
        names = [SERVER_SPAN, PIPELINE_SPAN]
        names += [s for s in STAGE_SPANS if s in answer.timed_stages or s in UNTIMED_STAGES]
        if answer.model:
            names.append(f"chat {answer.model}")
        return names

    def check_trace(self, answer: Answer, deadline: float) -> None:
        expected = self.expected_spans(answer)

        def attempt() -> tuple[bool, str]:
            data = self._get_json(f"{self.options.endpoints.tempo}/api/v2/traces/{answer.trace_id}")
            spans = [
                span["name"]
                for resource in (data.get("trace") or {}).get("resourceSpans", ())
                for scope in resource.get("scopeSpans", ())
                for span in scope.get("spans", ())
            ]
            if not spans:
                return False, "not found"
            missing = [name for name in expected if name not in spans]
            if missing:
                return False, f"{len(spans)} spans; missing {', '.join(missing)}"
            return True, f"{len(spans)} spans, {len(expected)} expected names present"

        self._poll(f"tempo: trace {answer.trace_id}", attempt, deadline)

    def check_logs(self, trace_id: str, deadline: float) -> None:
        url = (
            f"{self.options.endpoints.grafana}/api/datasources/proxy/uid/loki"
            "/loki/api/v1/query_range"
        )

        def attempt() -> tuple[bool, str]:
            start, end = self._range_ns()
            data = self._get_json(
                url,
                {
                    "query": f'{LOGS_SELECTOR} | trace_id="{trace_id}"',
                    "start": start,
                    "end": end,
                    "limit": 100,
                    "direction": "backward",
                },
            )
            lines = sum(len(stream["values"]) for stream in data["data"]["result"])
            if not lines:
                return False, "no log lines"
            return True, f"{lines} line{'s' if lines != 1 else ''}"

        self._poll(f"loki: logs of {trace_id}", attempt, deadline)

    def check_datasource(self, uid: str, deadline: float) -> None:
        def attempt() -> tuple[bool, str]:
            response = self.client.get(
                f"{self.options.endpoints.grafana}/api/datasources/uid/{uid}/health",
                timeout=self.options.request_timeout_s,
            )
            status = response.json().get("status", f"HTTP {response.status_code}")
            return response.status_code == 200 and status == "OK", str(status)

        self._poll(f"grafana: datasource {uid}", attempt, deadline)

    def check_dashboard(self, uid: str, deadline: float) -> None:
        def attempt() -> tuple[bool, str]:
            dashboard = self._get_json(
                f"{self.options.endpoints.grafana}/api/dashboards/uid/{uid}"
            )["dashboard"]
            panels = len(dashboard.get("panels") or ())
            ok = dashboard.get("uid") == uid and panels > 0
            return ok, f"{dashboard.get('title')!r}, {panels} panels"

        self._poll(f"grafana: dashboard {uid}", attempt, deadline)

    # The run

    def run(self) -> list[Check]:
        answers: list[Answer] = []
        for number in range(1, self.options.asks + 1):
            if number > 1 and self.options.spacing_s > 0:
                self._say(f"waiting {self.options.spacing_s:g} s (one scrape per answer)")
                self.sleep(self.options.spacing_s)
            answers.append(self.ask(number, stream=number % 2 == 1))
        # One deadline for the feedback and every check: the run ends within the wait.
        self._say(f"checking the signals (up to {self.options.wait_s:g} s)")
        deadline = self.clock() + self.options.wait_s
        if self.options.feedback:
            self.feedback(answers, deadline)
        traced = [a for a in answers if a.ok]
        self.check_target(deadline)
        if traced:
            self.check_exemplars([a.trace_id for a in traced], deadline)
        for answer in traced:
            self.check_trace(answer, deadline)
        for answer in traced:
            self.check_logs(answer.trace_id, deadline)
        for uid in DATASOURCES:
            self.check_datasource(uid, deadline)
        for uid in DASHBOARDS:
            self.check_dashboard(uid, deadline)
        return self.checks


def render_table(checks: list[Check]) -> str:
    width = max(len("check"), *(len(c.name) for c in checks))
    lines = [f"{'check':<{width}}  result  detail"]
    lines += [f"{c.name:<{width}}  {'PASS' if c.ok else 'FAIL':<6}  {c.detail}" for c in checks]
    failed = sum(1 for c in checks if not c.ok)
    if failed:
        lines.append(f"smoke FAILED: {failed} of {len(checks)} checks failed")
    else:
        lines.append(f"smoke passed: {len(checks)}/{len(checks)} checks")
    return "\n".join(lines)


def run_smoke(
    options: SmokeOptions,
    client: httpx.Client,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    wall_clock: Callable[[], float] = time.time,
    out: TextIO | None = None,
    progress: TextIO | None = None,
) -> int:
    """Run the smoke and print its table to `out`: 0 if every check passed, else 1."""
    smoke = Smoke(
        options,
        client,
        sleep=sleep,
        clock=clock,
        wall_clock=wall_clock,
        progress=progress or sys.stderr,
    )
    checks = smoke.run()
    print(render_table(checks), file=out or sys.stdout, flush=True)
    return 0 if all(c.ok for c in checks) else 1
