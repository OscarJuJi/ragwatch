# RAGWatch

Question answering over the EU AI Act (Regulation (EU) 2024/1689) and the GDPR
(Regulation (EU) 2016/679). The local API supports hybrid retrieval with MiniLM
cross-encoder reranking (int8, on CPU), Ollama generation, and optional OmniRoute
failover. Offline retrieval evaluation is tracked in MLflow and gated in CI, and answer
evaluation (citations, refusals, latency and cost) is tracked in MLflow. Every request is
observable in Grafana: metrics with trace exemplars, traces and logs
([Observability (M4)](#observability-m4)). A [worker](#worker-m5) scores sampled answers
for faithfulness and relevance and measures query drift against a calibrated reference.

> **Not legal advice.** Answers are informational and cite the provisions they rely on.
> Only the texts published in the Official Journal of the European Union are authentic.

Design: [docs/design.md](docs/design.md).

## Run it

Requirements: Docker Desktop, and Ollama running on the host with `qwen3:8b` and
`qwen3-embedding:0.6b`. An OmniRoute key enables the backup generator and failover.

```bash
cp .env.example .env                  # optionally configure OmniRoute
docker compose up -d --wait postgres
python -m venv .venv && .venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/ragwatch corpus verify
.venv/Scripts/ragwatch index build --activate
docker compose up -d --wait api
```

On first start the `api` container downloads the pinned MiniLM reranker files (about
24 MB) into its `models` volume.

Experiment tracking is optional: `docker compose up -d --wait mlflow` starts MLflow on
http://127.0.0.1:5500 (see [Tracking with MLflow](#tracking-with-mlflow)).

Open http://127.0.0.1:8100, or call the API:

```bash
curl -s -X POST http://127.0.0.1:8100/v1/ask -H "Content-Type: application/json" \
  -d '{"question": "Is emotion recognition in the workplace prohibited?"}'
```

### Enable OmniRoute failover

Connect an upstream provider in OmniRoute and create a key for RAGWatch. Save it as
`RAGWATCH_OMNIROUTE_API_KEY` in the ignored `.env` file. Set
`RAGWATCH_SECONDARY_PROVIDER=omniroute` if updating an older `.env`. Use
`RAGWATCH_OMNIROUTE_MODEL` to select a model ID or combo from the gateway's `/v1/models`.
The default `auto` lets OmniRoute choose from the available models.
[OmniRoute setup](https://github.com/cheaper-inference/OmniRoute#quick-start)

Compose reaches a gateway on the Docker host at `http://host.docker.internal:20128/v1`.
The CLI uses `http://127.0.0.1:20128/v1` by default. Set `RAGWATCH_OMNIROUTE_BASE_URL`
for another endpoint reachable by the client. After updating `.env`, recreate the API
with `docker compose up -d --wait api` and check that `/readyz` lists `omniroute`.
Without an OmniRoute key the API uses Ollama. Existing deployments can still select
`nim` with their NIM configuration.

RAGWatch computes cost from streamed token counts and `config/pricing.yaml`. For a
paid model, add its price under `omniroute/<model ID>`. With an alias that can route
to different prices, use OmniRoute's own spend controls for the upstream budget.

## Development

```bash
.venv/Scripts/python -m pytest                 # unit tests
.venv/Scripts/python -m pytest -m postgres     # needs the compose Postgres
.venv/Scripts/python -m pytest -m ollama       # needs Ollama
.venv/Scripts/python -m ruff check . && .venv/Scripts/python -m ruff format --check .
```

## Observability (M4)

The API exports Prometheus metrics with trace exemplars, one OpenTelemetry trace per request
(Tempo) and JSON logs (Loki), all correlated by trace id, and Grafana provisions four
dashboards over them. **[docs/demo-m4.md](docs/demo-m4.md)** walks through the milestone's exit
criterion on the live stack: an injected latency spike, seen on the p95 panels, followed from
an exemplar to its trace in Tempo and from the trace to its logs in Loki, with panel images.
`ragwatch smoke` ([End-to-end smoke](#end-to-end-smoke)) checks that chain in one command.

The observability services in `compose.yaml` read their configuration from `deploy/` and
start independently of the API:

```bash
docker compose up -d --wait otel-collector tempo loki prometheus pushgateway postgres-exporter grafana
```

| Service | Image | On the host | Role |
|---|---|---|---|
| `grafana` | `grafana/grafana:13.2.3` | http://127.0.0.1:3000 | dashboards and Explore over Prometheus, Tempo and Loki |
| `prometheus` | `prom/prometheus:v3.15.0` | http://127.0.0.1:9090 | scrapes the API and the [worker](#worker-m5) (OpenMetrics, with exemplars), the collector, `postgres-exporter`, `pushgateway`, Tempo, Loki and itself |
| `tempo` | `grafana/tempo:3.1.0` | http://127.0.0.1:3200 | trace storage |
| `loki` | `grafana/loki:3.7.8` | http://127.0.0.1:3100 | log storage |
| `otel-collector` | `otel/opentelemetry-collector-contrib:0.162.0` | OTLP gRPC `127.0.0.1:4317`, OTLP HTTP http://127.0.0.1:4318 | receives OTLP traces and logs, sends traces to Tempo and logs to Loki |
| `pushgateway` | `prom/pushgateway:v1.11.4` | http://127.0.0.1:9091 | metrics pushed by batch jobs |
| `postgres-exporter` | `quay.io/prometheuscommunity/postgres-exporter:v0.20.1` | http://127.0.0.1:9187/metrics | Postgres metrics |
| `renderer` (profile `render`) | `grafana/grafana-image-renderer:v5.12.5` | none (Grafana calls it on the compose network) | renders dashboard panels to PNG for Grafana's `/render` API |

Every port binds to 127.0.0.1, and each has a `RAGWATCH_*_PORT` variable in `.env.example`.

**Panel images.** The `renderer` (headless Chromium) is opt-in, under the `render` profile, so
the stack above runs without it. Start it with `docker compose up -d renderer` before
rendering, and stop it afterwards with `docker compose stop renderer`. Grafana and the renderer
share the token `GRAFANA_RENDERER_TOKEN`, a local default when unset; Grafana refuses to start
with the renderer's built-in default. Set a random value for any non-local deployment. A panel
renders to PNG with
`/render/d-solo/<dashboard uid>/<slug>?panelId=<id>&from=…&to=…&width=…&height=…`, e.g.
http://127.0.0.1:3000/render/d-solo/ragwatch-service/service?orgId=1&panelId=5&from=now-1h&to=now&width=1200&height=500.

The `api` service sends OTLP traces and logs to `http://otel-collector:4318` by default.
`API_OTEL_ENDPOINT`, a name only compose reads, replaces that address inside the container, so
it must be reachable from there, not `127.0.0.1`; set but empty, it turns the export off.
`RAGWATCH_OTEL_ENDPOINT` is the setting itself: for an API run on the host, e.g.
`http://127.0.0.1:4318`. Unset, nothing is exported, and in `.env` it never reaches the
container. Prompts, completions and questions are recorded only with `OTEL_CAPTURE_CONTENT=true`.

- **Traces.** One trace per request: the server span `POST /v1/ask`, a `pipeline` span, and one
  span per stage (`embed_query`, `dense_search`, `bm25_search`, `fuse`, `rerank`,
  `build_prompt`, `generate`, `check_answer`, `log_request`). Under `generate`, each provider
  call is a `chat <model>` span with the GenAI attributes (`gen_ai.*`), so a failover shows as
  two of them; usage is counted there only, and `generate` carries a `ragwatch.generation.*`
  summary. Degradations are span events, and a client that goes away mid-stream is a
  `ragwatch.client.disconnected` event. Error messages are recorded only with content capture.
- **Sampling and propagation.** Every request served is traced: a caller's W3C `traceparent` is
  honoured as the parent, which is fine for an API on 127.0.0.1, but its sampled flag cannot
  switch tracing off. With export on, responses carry the trace id in `X-Trace-ID`. `/metrics`,
  `/healthz` and `/readyz` are not traced (their HTTP metrics remain).
- **Logs.** The API writes JSON lines to stdout (`ts`, `level`, `logger`, `message`,
  `trace_id`, `span_id`, `request_id`, `release`, `variant`) and, with export on, the same
  records to Loki. Each `/v1/ask` adds one `ragwatch.access` record with its route, status,
  latency, provider, degradations and index version. HTTP clients, the database driver, the
  OpenTelemetry SDK and uvicorn's access log stay at WARNING.

- **Grafana**
  - Anonymous visitors are Editors. Grafana gives Viewers no Explore permission, and without it
    every correlation link below is hidden. The port is 127.0.0.1-only, and the provisioned
    datasources and dashboards are read-only. Grafana 13.2 applies this role but logs it as
    deprecated; should a later version admit anonymous Viewers only, sign in to use the links.
  - The `admin` password is `GRAFANA_ADMIN_PASSWORD` from `.env`. Set it before the first start:
    it is applied only when the `grafana` volume is created, and while it is empty the account
    is `admin`/`admin`, whose change-password prompt can be skipped. For an existing volume, run
    `docker compose exec grafana grafana cli admin reset-admin-password <password>`. Like the
    rest of `.env`, the variable also reaches the `api` container through `env_file`.
  - The datasources and the dashboards provider (folder RAGWatch, JSON files in
    `deploy/grafana/dashboards/`) are provisioned from `deploy/grafana/provisioning/`.
- **Correlation.** A Prometheus exemplar's `trace_id` opens its trace in Tempo; a span's logs
  link queries Loki with `{service_name="…"} | trace_id="…"`; a log line's `trace_id` field
  opens its trace.
- **Log labels.** Loki indexes only the OTLP resource attributes `service.name`, `release` and
  `variant`, as the labels `service_name`, `release` and `variant`. Everything else, including
  `trace_id`, `span_id` and `request_id`, is structured metadata, filtered with
  `| trace_id="…"`.
- **Retention.** Prometheus keeps 30 days, which covers the 28-day SLO window, up to 2 GB.
  Tempo and Loki keep 14 days. The Pushgateway persists its metrics in its volume.
- Tempo's metrics generator is off: the API's own histograms carry the request metrics.
- **Health.** Every service has a Docker healthcheck except `otel-collector` and `loki`, whose
  images have no shell or HTTP client; Prometheus's `up{job="loki"}` and
  `up{job="otel-collector"}` report them instead.
- **Memory.** The collector, Tempo and Loki are limited to 512 MiB each. The collector's
  `memory_limiter`, first in both pipelines, refuses data above 192 MiB of heap.
- **Postgres metrics.** `postgres-exporter` connects as the `ragwatch` superuser by default.
  To use a `pg_monitor` role instead, create it once. The image's initialisation scripts do not
  run on an existing volume, so this is done with psql:

  ```bash
  docker compose exec postgres psql -U ragwatch -d ragwatch \
    -c "CREATE ROLE ragwatch_monitor LOGIN PASSWORD '<password>'" \
    -c "GRANT pg_monitor TO ragwatch_monitor"
  ```

  Then set `POSTGRES_EXPORTER_USER=ragwatch_monitor` and `POSTGRES_EXPORTER_PASSWORD` in `.env`,
  and run `docker compose up -d postgres-exporter`.
- **Datadog.** Comments in `deploy/otel-collector/config.yaml` show how to add the collector's
  `datadog` exporter; this path is neither enabled nor verified.

### Dashboards

Grafana provisions four dashboards from `deploy/grafana/dashboards/` into the RAGWatch folder.
They are read-only in the UI; edit the JSON and Grafana reloads it within 30 s.

| Dashboard | URL | What it shows |
|---|---|---|
| Service & SLOs | http://127.0.0.1:3000/d/ragwatch-service | Request rate and 5xx ratio, ask latency with exemplars, availability, 28-day error budget, burn rates and request-level p95 time to first token. Also shows dependency health, scrape targets and API logs. |
| RAG pipeline | http://127.0.0.1:3000/d/ragwatch-pipeline | Mean latency of each stage, stacked, and p95 per stage with exemplars; heatmaps of the top BM25, dense and rerank scores (one cell per question per minute); context tokens against the 4,500-token budget; degradations by reason; the served release, variant, index, prompt and reranker (`rag_build_info`); the last `index build` and the last successful one. |
| LLM providers & cost | http://127.0.0.1:3000/d/ragwatch-llm | Per provider and model: attempts by status, errors by type, TTFT p95 against the 3 s target and generation duration, both with exemplars; output tokens per second and tokens by direction; failovers, circuit state, skipped attempts by reason and rate-limiter waits; daily quota left against the 2,000 cap; cost. No GPU panel: `nvidia_gpu_exporter` is not deployed. |
| Quality & drift | http://127.0.0.1:3000/d/ragwatch-quality | Citation validity (target 98 %), refusals, feedback and offline results from Pushgateway. Shows judge scores by provider and variant, queue outcomes and backlog, and drift scores against calibrated thresholds with window size and report age. |

- Datasources are referenced by their provisioned uids (`prometheus`, `tempo`, `loki`). The
  `provider` and `model` (LLM) and `stage` (pipeline) variables default to All.
- A latency panel's exemplar dot opens its trace in Tempo. The API's client library keeps only
  the latest exemplar of each histogram bucket, and Prometheus scrapes every 15 s: of two
  requests in the same bucket within one scrape interval, only the later one has a dot.
- The API creates the `/v1/ask` series of statuses 200, 422, 500, 502, 503 and 504, and each
  provider's token and cost counters, at 0 when it starts. `increase()` counts a series' first
  observation only if the series already existed, so without them a lone 503 after a restart
  would leave availability at 100 %.
- Counts "over the range" are rounded: `increase()` extrapolates to the range's edges.
- `tests/unit/test_dashboards.py` checks every dashboard: stable uids, the schema version,
  datasource uids, histogram quantiles over bucket rates (never inside an aggregation), the
  rate windows, that counters and histogram series are read only through `rate`/`increase` and
  gauges never are, and that every metric and label name in the PromQL exists in the API's
  registry, among the pushed metrics below, or on `up` (`pg_*` names are accepted as they are).

### Batch metrics (Pushgateway)

With `RAGWATCH_PUSHGATEWAY_URL` set, the batch commands push their latest results to the
Pushgateway, which Prometheus scrapes with `honor_labels`. Set it (to `http://127.0.0.1:9091`
from the host, as commented in `.env.example`) once the observability stack is up: with the
stack down, every batch command waits for the refused connection (about 2 s on Windows) and
prints a warning. Unset or empty, nothing is pushed.

| Command | Job | Grouping key | Metrics |
|---|---|---|---|
| `ragwatch index build` | `ragwatch-index` | — | `index_build_duration_seconds`, `index_build_success` (1 or 0) and `index_build_last_timestamp_seconds` of the last build; `index_build_chunks`, `index_build_last_success_timestamp_seconds` and `index_build_info{index_version}` of the last successful one |
| `ragwatch eval run` | `ragwatch-eval` | `retriever` | `eval_recall_at_5`, `eval_recall_at_10`, `eval_mrr_at_10`, `eval_ndcg_at_10` by `suite`, `retriever` and `granularity`; `eval_run_last_timestamp_seconds`; `eval_run_info{dataset_version, index_version, mlflow_run_id}` |
| `ragwatch eval answers` | `ragwatch-answers` | `provider` | `eval_answers_citation_precision`, `eval_answers_citation_recall` by `suite`, `provider` and `granularity`; `eval_answers_citation_validity`, `eval_answers_refusal_accuracy`, `eval_answers_false_refusal_rate`, `eval_answers_latency_p95_seconds` by `suite` and `provider`; `eval_answers_last_timestamp_seconds`; `eval_answers_info{provider, model, retriever, index_version, dataset_version}` |

- Each push replaces its whole group (a PUT). Grouping by retriever and by provider keeps the
  latest run of each, so `eval run --retriever all` pushes four groups and a later
  `--retriever bm25` replaces BM25's only (with the suites of that run). Undefined values, such
  as the refusal accuracy of an in-scope suite, have no sample.
- A failed `index build` is the exception: it is added to the group (a POST), which replaces
  only its duration, outcome and time, so the last successful build's chunks, version and time
  stay next to it.
- Labels hold suite, retriever, provider, model and granularity names and one set of versions
  per group, never question text or question ids. `mlflow_run_id` is there only when the run was
  logged to MLflow.
- **A push never fails a command.** The report (or the index) is already written when the push
  starts; it is the result, and the push is a copy for the dashboards. A failure prints one
  `warning: metrics not pushed to the Pushgateway at …` line, the exit code stays as it was,
  and the groups after the failed one are not tried. `eval` commands push after logging to
  MLflow, so that each pushed run names its MLflow run, and they push even when tracking fails.
  A failed `index build` pushes `index_build_success 0`; the push happens before `--activate`.
- The Pushgateway keeps its groups in its volume. To drop one, e.g. BM25's:
  `curl -X DELETE http://127.0.0.1:9091/metrics/job/ragwatch-eval/retriever/bm25`.

### End-to-end smoke

`ragwatch smoke` checks, against the running stack, that a request's signals reach every
backend and that Grafana can show them:

```bash
.venv/Scripts/ragwatch smoke
```

1. It asks the API two questions (`--asks N`, at most 10), the first streamed and the next not,
   16 s apart (`--spacing`), and rates the first answer through `/v1/feedback`. The spacing is
   measured from one answer to the next ask. The API's Prometheus client library exposes only
   the latest exemplar of each histogram bucket, and Prometheus scrapes every 15 s: of two
   answers in one bucket within a scrape interval, only the later one's exemplar is stored.
2. Within `--wait` seconds in all from the last answer (default 90), retrying every 2 s, the
   feedback must be accepted (a 404 at first is the request row not written yet), and it checks:
   - **Prometheus**: the `api` target is up, and the exemplars of
     `http_request_duration_seconds` (route `/v1/ask`) and `rag_stage_duration_seconds` hold
     every answer's trace id (from `X-Trace-ID`);
   - **Tempo**: each trace has `POST /v1/ask`, `pipeline`, every stage the answer ran (its
     `timings_ms`, so a `dense_skipped` answer is not expected to have `dense_search`), the
     untimed `build_prompt`, `check_answer` and `log_request`, and `chat <model>`;
   - **Loki**, through Grafana's datasource proxy: the traces-to-logs query
     `{service_name="ragwatch-api"} | trace_id="<id>"` returns at least one line per trace;
   - **Grafana**: the `prometheus`, `tempo` and `loki` datasources pass their health checks, and
     the four dashboards load.
3. It prints one row per check and a summary. The exit code is 0 when every check passes, 1
   when any fails, and 2 on invalid arguments.

The endpoints default to the compose ports on 127.0.0.1 (`--api-url`, `--prometheus-url`,
`--tempo-url`, `--grafana-url`); `--api-key` sends a bearer key when `RAGWATCH_API_KEYS` is set.

**Side effect: the smoke writes real rows.**
- Its answers are logged like any other request. Each carries an `X-Request-ID` of
  `smoke-<uuid hex>`, which becomes its request id, so the request rows read `smoke-…`.
- Its thumbs-up is stored with the reason `ragwatch smoke`. It also counts in
  `rag_feedback_total`, and so in the thumbs-up share of the Quality dashboard, which cannot
  tell probes apart.
- Filter on the `smoke-` prefix or that reason when analysing feedback, or pass `--no-feedback`
  to rate nothing (the feedback check is then skipped).
The smoke needs the whole stack and Ollama with both models, so it runs locally and not in CI;
its unit tests mock every HTTP call. A passing run (abridged):

```
check                                                result  detail
ask 1 (streamed)                                     PASS    200 in 6.2 s, trace 53b5fbe0357007feb0e8f7cd8bdde31d, degraded dense_skipped
ask 2                                                PASS    200 in 5.2 s, trace b3db3a57fe895e5516b9d696218970a9, degraded none
feedback                                             PASS    204 for request 07c6f613a7f246e8b2453889df5c90dd
prometheus: api target                               PASS    up
prometheus: exemplars http_request_duration_seconds  PASS    2/2 trace ids
prometheus: exemplars rag_stage_duration_seconds     PASS    2/2 trace ids
tempo: trace 53b5fbe0357007feb0e8f7cd8bdde31d        PASS    11 spans, 11 expected names present
...
grafana: dashboard ragwatch-quality                  PASS    'RAGWatch / Quality & drift', 23 panels
smoke passed: 17/17 checks
```

### Fault injection (drills only)

> **Warning.** This is a drill tool for incident exercises and demos. Never set it in normal
> use: every request it touches is slower on purpose.

`RAGWATCH_FAULT_STAGE_DELAY_MS` adds latency to named stages of the query path, in whole
milliseconds from 0 to 30,000: `fuse=8000`, or `fuse=2500,rerank=500`.
- The delayable stages are the six that `rag_stage_duration_seconds` times: `embed_query`,
  `dense_search`, `bm25_search`, `fuse`, `rerank` and `generate`.
- `build_prompt`, `check_answer` and `log_request` are spans without a timer, and they are
  refused: a delay there would be a gap in the stage panels that no stage accounts for.
- A zero delay is none.

- It is read at startup. A malformed value stops the API with a `ValueError` that names the
  entry. Malformed means an unknown, untimed or repeated stage, a delay that is not a whole
  number in range, or an entry that is not `stage=ms`.
- The delay is a sleep at the start of the stage, inside its span and timer. It shows:
  - in the trace, where the stage span gets a `ragwatch.fault.delay` event with
    `ragwatch.fault.delay_ms`;
  - in `rag_stage_duration_seconds`;
  - in the HTTP latency.
- It runs before the stage's own work, so it never trips the stage's timeout and causes no
  degradation.
- It is never silent: the API logs it at WARNING on startup (`fault injection is active: …`), and
  `/readyz` lists it, as in `"faults": {"stage_delay_ms": {"fuse": 8000}}`.

Compose passes it from the shell (or `.env`) to the `api` container. Start a drill, and end it,
by recreating the API alone:

```bash
RAGWATCH_FAULT_STAGE_DELAY_MS=fuse=8000 docker compose up -d --no-deps --wait api
docker compose up -d --no-deps --wait api      # without the variable: the fault is gone
curl -s http://127.0.0.1:8100/readyz           # no "faults" key
```

## SLOs and alerting (M6)

Prometheus records availability, error-budget use, burn rates and request latency for
`POST /v1/ask`. The request TTFT series includes retrieval and measures to the first
generated token. The provider TTFT series starts with the call to that provider.

```bash
docker compose up -d --wait prometheus alertmanager mailpit
docker compose exec prometheus promtool check config /etc/prometheus/prometheus.yml
docker compose exec prometheus sh -c 'promtool test rules /etc/prometheus/tests/*.yml'
docker compose exec alertmanager amtool check-config /etc/alertmanager/alertmanager.yml
```

View firing alerts in [Prometheus](http://127.0.0.1:9090/alerts) or
[Alertmanager](http://127.0.0.1:9093). Page and ticket notifications are delivered to the
local [Mailpit inbox](http://127.0.0.1:8026). Each alert points to its [runbook](docs/runbooks/).
Drift alerts require a fresh report and track out-of-domain and Spanish query shares.
The faithfulness alert starts disabled. [Judge agreement](docs/demo-m5.md#review-the-judge)

## Worker (M5)

The `worker` compose service runs `ragwatch worker`: the api's image with a scheduler of
periodic jobs in place of the HTTP API.

```bash
docker compose up -d --wait worker          # with postgres; it creates the schema if needed
curl -s http://127.0.0.1:8101/readyz        # {"status":"ready","database":true}
```

| Job | Every | Does |
|---|---|---|
| `judge` | 30 s | Replays the answer's legal context, extracts claims with Ollama, verifies their support, and saves the scores. |
| `drift` | 5 min | Scores the latest 30–100 eligible requests for the active index against the shipped reference and saves a report. |
| `retention` | 24 h | Deletes requests older than `RAGWATCH_RETENTION_DAYS` (30) with their feedback and judge results, and drift reports older than `RAGWATCH_DRIFT_RETENTION_DAYS` (90). |

- Every job runs once at start. They run one after another, so a slow job delays the others
  instead of overlapping them; a job that overruns its interval skips the runs it missed.
- A job that raises is logged and counted as a `failure`, and the loop goes on.
- `SIGTERM` (`docker stop`) and `SIGINT` stop the loop within a second. A job in flight
  finishes first.
- The worker serves `/healthz` (the process is up), `/readyz` (Postgres answers) and
  `/metrics` (OpenMetrics when the scraper asks for it) on container port 8001, published on
  `127.0.0.1:${RAGWATCH_WORKER_PORT:-8101}`. Prometheus scrapes it as the job `worker`, with
  `honor_labels`: the `job` label of its own series (`judge`, `drift`, `retention`) would
  otherwise be renamed `exported_job`, because Prometheus labels every target `job` too.
- The judge uses a 5 s budget for starting attempts and a 15 s timeout per model call by
  default. An attempt that has started can finish both calls. Stale claims can be recovered
  by the next worker. `/healthz` answers independently of the jobs.
- At start the worker retries the schema and the connection pool for up to 25 s while Postgres
  starts, then exits, and compose restarts it.
- Prometheus reads `deploy/prometheus/prometheus.yml` when it starts, and `compose.yaml`
  enables no reload, so a stack that was already running needs `docker compose restart
  prometheus` once to scrape the new job.
- It exports its spans (one trace per job run) and logs as the service `ragwatch-worker`, to
  the collector at `WORKER_OTEL_ENDPOINT` (the otel-collector by default), the way the api
  does.

| Metric | Labels | Meaning |
|---|---|---|
| `worker_job_runs_total` | `job`, `outcome` (`success`, `failure`) | Runs of each job. |
| `worker_job_duration_seconds` | `job` | Duration of each run; each carries the `trace_id` exemplar of its span, but only with trace export on and in an OpenMetrics scrape (an unsampled span has none, and Prometheus keeps exemplars from OpenMetrics only). |
| `worker_job_last_success_timestamp_seconds` | `job` | Unix time of the last success, 0 until the first. |
| `worker_start_timestamp_seconds` | | Unix time when the worker initialized its metrics. |
| `rag_judge_backlog` | | Requests sampled for the judge and not claimed yet. |
| `rag_judge_dropped_total` | `reason` (`backlog_full`) | Sampled requests dropped without being judged. |
| `rag_judge_results_total` | `outcome` | Outcomes of claims, retries, writes and recoveries. |
| `rag_judge_score` | `metric`, `provider`, `variant` | Histogram of faithfulness and relevance scores, by the original answer's provider and variant. |
| `rag_drift_score`, `rag_drift_threshold` | `method` | Latest score and its calibrated threshold for the measured window. |
| `rag_drift_passes_total` | `outcome` | Passes scored, skipped for insufficient data or missing context, or blocked by an unusable reference. |
| `rag_drift_window_size`, `rag_drift_report_timestamp_seconds` | | Size and Unix time of the last scored window. |
| `rag_retention_purged_rows_total` | `table` | Rows the purge deleted: `requests`, `feedback`, `judge_results`, `drift_reports`. |

Counters start at 0, so that a first failure or purge shows in `rate()`. Drift gauges
retain the last scored window. Pair the scores with the report timestamp to check freshness.
`js_topic` measures a change in topic mix against the reference and is informational until
calibrated on live traffic.

[The M5 demo](docs/demo-m5.md) sends a controlled language and topic shift through the API,
checks the persisted drift report, and shows how to review the judge against the source text.

### What the API records for the worker

Each request row also stores:
- `trace_id`: the trace of the request, when it was traced. The same id is in the `trace_id`
  field of the `/v1/ask` response (null when untraced) and in the `final` event of a stream.
- `dense_top_score`: the best dense similarity, which the drift job's out-of-domain rate
  reads. It is NULL when dense search was skipped.
- `synthetic`: true for the probes of `ragwatch smoke`, whose request ids start with `smoke-`.
  The prefix is a convention the api trusts: a client that sends its own `X-Request-ID`
  starting with `smoke-` (the api accepts 8 to 64 safe characters) opts its request out of the
  judge sample and the drift window. Compose publishes the api on 127.0.0.1 only; if it is ever
  exposed, ignore client-supplied ids with that prefix.
- `judge_status`: NULL for unsampled answers. The queue tracks `pending`, `claimed`,
  `done`, `failed` and `dropped` for sampled answers. A share
  `RAGWATCH_JUDGE_SAMPLE_RATE` (0.2) of the generated, non-refusal answers of real traffic is
  sampled when the row is written, off the request path. Synthetic requests, extractive
  fallbacks and refusals never are.

`ensure_schema` upgrades a database created by an earlier schema in place, under an advisory
lock, because the api and the worker both call it at start. Once the schema is complete, a
start takes no lock that would hold up a reader or a writer, and it waits at most 5 s for any
lock: a start that cannot get one fails, and compose restarts it.

## Load tests and release (M7–M8)

The workstation run reached 5.62 s p95 with one Locust user and 12.24 s p95
during a three-user spike, with zero HTTP 5xx across the 28 responses.
The incident drills cover provider failure, canary rollback and query drift.
[Load results and incident reports](docs/load-tests.md)

The optional Nginx proxy listens on port 8102. It enables the 90/10 split after
the candidate passes its readiness check and the operator activates split mode.
In the local check, 117 of 1200 probes selected the canary. The same endpoint
served stable after rollback. The tag workflow runs CI before publishing to
GHCR. [Release procedure](docs/release.md) · [Architecture decisions](docs/adr/)

## Retrieval evaluation

The checked-in golden set has 40 curated questions, 100 filtered synthetic questions
(70 article, 15 annex, 15 recital), and 10 out-of-scope questions. Retrieval scores exclude
the out-of-scope questions, which [answer evaluation](#answer-evaluation) uses to measure
refusals. Dense, hybrid and MiniLM runs
need Ollama unless they read the committed embeddings cache
([Offline embeddings](#offline-embeddings)).

```bash
.venv/Scripts/ragwatch eval run --retriever bm25 --output .cache/eval/bm25.json
.venv/Scripts/ragwatch eval run --retriever all --output .cache/eval/ablations.json
.venv/Scripts/ragwatch eval run --suite curated --suite synthetic --retriever hybrid \
  --output .cache/eval/hybrid.json
.venv/Scripts/ragwatch eval synth --count 100 --output .cache/eval/synthetic-draft.jsonl
.venv/Scripts/ragwatch eval gate --run .cache/eval/current.json --baseline eval/baseline.json
```

`eval run` scores only the `curated` suite unless `--suite` is given; the CI gate uses
`curated` and `synthetic`. Every retriever, BM25 included, runs through the serving
`HybridRetriever` with the settings in the file given with `--retrieval-config` (default:
`RAGWATCH_RETRIEVAL_CONFIG`, else `config/retrieval.yaml`), but keeps the top 10 chunks
(serving keeps 6) so that Recall@10 is defined. Each report records its parameters: the
config file, index version and chunk count, dataset version and suites, BM25 k1 and b,
top-k sizes, RRF k, pool size, context k, reranker with its variant, maximum input length
and batch size, and the evaluation and serving rerank timeouts. MiniLM reports also give
every question's rerank latency, with the p50, p95, maximum and number of questions above
the serving timeout.

What the numbers mean:

- Dense search is exact cosine over cached document embeddings in memory. Production
  pgvector search is also exact in practice: at this corpus size Postgres plans a sequential
  scan rather than using the HNSW index.
- `eval run` gives MiniLM a 20 s rerank timeout (`--rerank-timeout-s`) and the query
  embedding 60 s, where serving allows 2 s for each. A MiniLM run therefore shows its ranking
  quality without serving timeouts; the command prints a note when the rerank timeouts differ.
- Latencies in these reports are not serving latency: they exclude the database round trip,
  API overhead and the container's CPU limits.
- Article level is lenient: any chunk of a gold article counts, including a sibling
  paragraph that does not answer the question. Articles have paragraph-level keys only
  (e.g. `AI Act Art. 5(1)`), so point-level citation is not measured.
- nDCG@10 gives the chunk at rank r a gain equal to the number of gold labels (provision or
  article keys) it covers that no higher-ranked chunk covered, discounted by log2(r + 1).
  The ideal DCG is the best value that any ordering of corpus chunks reaches under the same
  rule, so a perfect ranking scores 1.0 even when one chunk holds several gold provisions.
  This is alpha-nDCG with alpha = 1 (Clarke et al., 2008); with at most one gold label per
  chunk it equals binary nDCG, which has a closed form. A row may hold at most 12 labels.
- Each synthetic question was generated with one label, its source provision; the label
  audit of 2026-10-01 added companion labels to 27 rows, and a later review to one more
  (see `eval/golden/CHANGELOG.md`).
  The questions were written and checked for answerability by `qwen3:8b`, from the same
  model family as the `qwen3-embedding` retriever. Twenty were checked by hand against their
  source excerpts.
  Generation rejects questions that name an article, annex or recital number. The committed
  file also contains manual edits, recorded in `eval/golden/CHANGELOG.md`, so `eval synth`
  reproduces the generation step (up to model nondeterminism), not the committed file.
- The dataset version is the SHA-256 over the selected suites in name order: for each, its
  name and a NUL byte, then every row as
  `json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))` plus `\n`, in
  file order. Line endings, a byte-order mark, key order and JSON escapes do not change it;
  any field value, row order or suite selection does.

### Offline embeddings

`eval/cache` holds every vector that dense retrieval needs, so that evaluation runs without
Ollama and CI reproduces local runs:

- `chunks.npy` (1,379 × 1024 float32, 5.6 MB): the corpus chunk vectors. A refresh also
  writes them to `.cache/eval/`, where online evaluation reads them;
- `questions.npy` (150 × 1024 float32, 0.6 MB): the questions of every golden suite;
- `manifest.json`: the index version, chunk fingerprint, embedding model, dtype and shapes;
  each file's SHA-256, with the Ollama version and model digest that produced it; the
  dataset version of each suite; and the SHA-256 of each question's embedded text
  (instruction included).

```bash
.venv/Scripts/ragwatch eval cache-embeddings --output eval/cache    # refresh; needs Ollama
.venv/Scripts/ragwatch eval run --retriever dense --suite curated --suite synthetic \
  --embeddings-cache eval/cache --output .cache/eval/dense.json
```

With `--embeddings-cache`, `eval run` never calls the embedding service. The report and the
MLflow run record `embeddings`: the cache path and the SHA-256 of both files, `online` without
a cache, or `none` for BM25. The run exits 2 with one `error:` line naming the refresh command
when the index version, the model, a file's SHA-256 or a question's text no longer matches; a
changed question invalidates only its own vector. Refresh the cache in the same change as the
corpus, chunker, model or golden questions. Cached runs skip query embedding, so their
retrieval times are lower than online.

A refresh embeds every question again. It keeps the committed chunk vectors only when the
manifest shows that the current model digest produced them; otherwise it embeds the chunks
again, because Ollama does not reproduce document vectors bit for bit even with the same build.
It fails if the Ollama build or the model changes while it runs.

Ollama reuses the cached prompt prefix of its previous request, and a vector differs slightly
with how much of the prefix was reused (cosine about 0.9997 here): a question gets one vector
after a question with another first word and another after a question with the same first
word. `cache-embeddings` therefore embeds the questions one at a time in evaluation order,
after the same `warm-up` query that the API sends to load the model. An online run reproduces
the cached vectors exactly only when all of these hold:

- the Ollama build and model digest are those in the manifest;
- `.cache/eval/` holds the chunk vectors of the last refresh;
- the run's first question comes right after that `warm-up` query;
- no other client uses the embedding model during the run;
- the question order is unchanged.

Otherwise some query vectors differ slightly, and so can a ranking.

### Tracking with MLflow

```bash
docker compose up -d --wait mlflow           # UI and REST API on http://127.0.0.1:5500
.venv/Scripts/ragwatch eval run --retriever all --suite curated --suite synthetic \
  --embeddings-cache eval/cache --mlflow-url http://127.0.0.1:5500 \
  --output .cache/eval/ablations.json
```

The `mlflow` service runs the pinned `ghcr.io/mlflow/mlflow:v3.16.1` image with a SQLite
store and proxied artifacts, both in the `mlflow` volume; `RAGWATCH_MLFLOW_PORT` changes the
host port, and no other service depends on it. RAGWatch talks to it through a small REST
client (`src/ragwatch/tracking/mlflow.py`); the MLflow package is not a dependency.
`--mlflow-url` defaults to `RAGWATCH_MLFLOW_URL`, which is also read from `.env`; an unset or
empty URL means no tracking, and `--no-mlflow` turns tracking off whatever the setting. It logs
one run per retriever to the experiment `ragwatch-retrieval`:

- params: the report parameters, the retriever and the embedding model. The report parameters
  cover:
  - the config file and `config_sha256`, the SHA-256 of the settings that shape the gated
    rankings (`bm25.k1`, `bm25.b`, `bm25.top_k`, `dense.top_k`, `fusion.rrf_k`,
    `fusion.pool_size`, `rerank.model`, `rerank.variant`, `rerank.max_length` and
    `rerank.batch_size`);
  - the index version and chunk count, and the dataset version and suites;
  - the BM25, fusion and reranker settings, and the timeouts;
  - `embeddings`;
- metrics: every summary metric, combined and per suite (`combined.article.recall_at_5`,
  `curated.provision.mrr_at_10`, ...), `mean_retrieval_ms` and the rerank latency
  (`rerank_latency_s.p95`, ...);
- artifacts: the run's report (`report.json`) and its question rows (`questions.jsonl`);
- tags: `release` and, once the checkout has a commit, `mlflow.source.git.commit`.

Each retriever's run is created just before the retriever is evaluated, and is logged once
the report is written. The report then gains each run's MLflow id and URL, which `eval run`
also prints. An evaluation that fails marks its open runs FAILED. If tracking fails, the
evaluation still completes and its report is written. The runs not yet logged are then marked
FAILED, and the report keeps the ids of the runs logged before the failure. The command exits
1 with one `error:` line that names those runs. `--output` is checked before anything is
evaluated (exit 2). If the report still cannot be written afterwards, for example to a closed
pipe, the open runs are marked FAILED and the report is saved to a temporary file, which the
`error:` line names (exit 1).

### Baseline and CI gate

`eval gate` compares a single-retriever report with `eval/baseline.json`. Both must have the
same dataset version, index version, retriever and `config_sha256`; otherwise the comparison
is invalid and the gate exits 2, naming the field. To measure an intentional change against
the approved baseline, `--allow-config-change` admits a different `config_sha256` and
`--allow-retriever-change` a different retriever. The verdict lists the admitted fields under
`config_changes`. Generation settings and timeouts are not part of the hash, so changing them
needs no override. The gate exits 1 when article Recall@5 drops by more than 2.0 percentage
points or MRR@10 by more than 0.02, and 2 on malformed input.

The `eval-gate` job in `.github/workflows/ci.yml` runs the serving retriever (hybrid with
MiniLM) on `curated` and `synthetic` from `eval/cache`, without Ollama, Postgres or Docker,
and gates it against the baseline. It then runs BM25 from the cache and requires the gate to
exit 1 with `--allow-retriever-change`, which shows on every run that the gate catches a
weaker retriever. The reranker files are cached between runs: the path comes from the
settings, and the key from the pinned revision and variant file. The job has not run on
GitHub yet; its commands were run locally, with the same exit codes.

To update the baseline, open a pull request that edits `eval/baseline.json` and links the
MLflow run recorded in it:

```bash
.venv/Scripts/ragwatch eval run --retriever hybrid-minilm --suite curated --suite synthetic \
  --embeddings-cache eval/cache --mlflow-url http://127.0.0.1:5500 \
  --output .cache/eval/baseline-run.json
.venv/Scripts/ragwatch eval baseline --run .cache/eval/baseline-run.json
.venv/Scripts/ragwatch eval gate --run .cache/eval/baseline-run.json --baseline eval/baseline.json
```

`eval baseline` keeps what the gate compares (the summary, dataset and index versions, config
hash, retriever and question count) plus the MLflow run id and URL. It refuses a report that
was not logged to MLflow.

### Results

`ragwatch eval table REPORT.json...` rendered this table from the report of the
`--retriever all` run shown under [Tracking with MLflow](#tracking-with-mlflow) and the
report of the reference run in the last row:

| Retriever | Curated article R@5 | Curated article MRR@10 | Synthetic article R@5 | Synthetic article MRR@10 | Combined provision R@5 | Rerank p95 (s) | MLflow run |
|---|---:|---:|---:|---:|---:|---:|---|
| bm25 | 0.8750 | 0.7688 | 0.8917 | 0.7519 | 0.8168 | — | `4eca774d7feb424c814e95ef66881d37` |
| dense | 0.9000 | 0.8942 | 0.9163 | 0.8699 | 0.8750 | — | `1060425f1b6443fb988afd53a817413c` |
| hybrid | 0.9250 | 0.8682 | 0.9367 | 0.8702 | 0.8858 | — | `85315fb6162045348ea5f98052a59593` |
| hybrid-minilm (int8, max_length 256, pool 20) | 0.8625 | 0.7111 | 0.9617 | 0.8859 | 0.8954 | 0.505 | `523b9febf65c46499e68610df5649d17` |
| hybrid-minilm (fp32, max_length 512, pool 30) | 0.8750 | 0.7433 | 0.9517 | 0.8896 | 0.8906 | 1.951 | `49723b75924142e8a4a678bed223361d` |

Suites curated, synthetic (140 questions); dataset version `a55a0b631e4715281d53ccf3d5c7e6edb0f4e9389614add2fd192d730a29f391`; index version `cd8703cabd64`.

These runs are from 2026-10-06 and used `eval/cache`, whose chunk vectors were embedded again
that day with Ollama 0.32.1; they are logged to the local MLflow server.

- The fourth row is the serving retriever.
- The last row is the previous MiniLM setting, run for reference with
  `--retrieval-config config/ablations/minilm-fp32-512-pool30.yaml`.
- The design's `hybrid + bge-m3` ablation was not run, because of its CPU latency.

Rerank p95 is the latency on the evaluation host (Ryzen 5 5600X, with other applications
running), not serving latency.

## Answer evaluation

`eval answers` asks golden questions through the serving pipeline and scores the answers:

```bash
.venv/Scripts/ragwatch eval answers --suite curated --suite synthetic --suite out_of_scope \
  --provider ollama --embeddings-cache eval/cache --mlflow-url http://127.0.0.1:5500 \
  --output .cache/eval/answers-ollama.json
.venv/Scripts/ragwatch eval table .cache/eval/answers-ollama.json
```

- Retrieval is the in-memory hybrid retriever of `eval run`, with the serving settings as they
  are (`--retrieval-config`, default `config/retrieval.yaml`): MiniLM reranking with its 2 s
  timeout, and the top 6 chunks as the context. Without `--embeddings-cache`, a query embedding
  may take up to 60 s, against 2 s in serving, so that a slow embedding cannot degrade an answer
  to `dense_skipped`; this is a deliberate evaluation choice.
- Generation goes through `RagPipeline`, the serving router and `prompts/answer/v1.md`, with one
  provider and no RAGWatch failover. Choose `--provider ollama`, `omniroute`, or legacy `nim`.
  The command defaults to `RAGWATCH_PRIMARY_PROVIDER`. An unconfigured remote provider or `fake`
  exits 2. Pin an OmniRoute model ID for a reproducible evaluation.
- No request row is written to Postgres.
- The questions are asked one at a time. The provider is warmed up first: its model is loaded,
  then one token is generated with the system prompt, because on Ollama the first prompt batch
  after a load ran about 25 times slower than the next ones, in one measurement on the
  evaluation host.
- Ollama keeps a model resident for the `keep_alive` of the last request that used it
  (`RAGWATCH_OLLAMA_KEEP_ALIVE`: 30 minutes for the CLI, 24 hours in the `api` container). While
  the API is running, run the evaluation with `RAGWATCH_OLLAMA_KEEP_ALIVE=24h`, so that it does
  not shorten the API's model residency on the shared Ollama. The report records the value as
  `ollama_keep_alive`.
- `--suite` defaults to `curated` and `out_of_scope`; `--limit N` keeps the first N questions of
  each suite, for smoke runs. `--embeddings-cache` and `--mlflow-url`/`--no-mlflow` work as for
  `eval run`.
- Invalid input exits 2; `--output` is invalid input too, checked before anything is
  generated. A provider that cannot be warmed up, a failed reranker download, a report that
  cannot be written after the answers, and a tracking failure exit 1. Each prints one `error:`
  line. A generation that fails during the run does not stop it: the pipeline serves its
  extractive fallback, which is counted, and a `warning:` line gives the number of such answers.

The metrics are computed per question, then macro-averaged per suite, over the in-scope
questions and over all questions:

- **Citation precision**: among the distinct chunks an answer cites, the share that carry a gold
  provision (provision level) or belong to a gold provision's article (article level). An answer
  that cites nothing has no precision; it is left out of the mean and counted.
- **Citation recall**: the share of gold provisions, or of their articles, carried by a cited
  chunk. A merged chunk carries each of its provisions, and a repeated marker cites its block once.
- **Citation validity**: answers whose markers all point at provided blocks. **Uncited share**:
  the substantive in-scope answers, those that do not refuse, that cite no block, since a
  substantive answer should cite (design §9). The count of answers without precision includes
  refusals as well.
- **Refusal accuracy**: out-of-scope answers refused. **False-refusal rate**: in-scope answers
  refused.
- Answers served by the extractive fallback are counted separately and left out of the metrics
  above, because their citations are not the model's.
- Generation outcomes: the answers generated, those not generated (the extractive fallback,
  and the refusal the pipeline gives without asking the provider when retrieval finds no
  context, `no_context`), and each degradation; latency and time to first token, from the
  question to the answer (p50, p95, maximum); mean prompt and completion tokens; and cost per
  answer.

The worker measures faithfulness on sampled answers. The offline citation precision metric
counts only the labelled gold provisions. A cited recital or neighbouring paragraph that
supports the answer without a label still counts as imprecise, so precision is a lower bound.

Each run logs one MLflow run, named after the provider, to the experiment `ragwatch-answers`:

- params: the report parameters, which are the provider, model, temperature, max_tokens,
  num_ctx and `ollama_keep_alive`; the prompt version; the retrieval config file,
  `config_sha256`, context k and context token budget; the index and dataset versions and
  suites; `embeddings`; and the limit;
- metrics: every number of the summaries, named by scope (`curated.citation_precision.provision`,
  `out_of_scope.refusal_accuracy`, `in_scope.false_refusal_rate`, `total.latency_ms.p95`, ...);
- artifacts: the report and its question rows, as for `eval run`.

The run is created before the warm-up and fails as `eval run` runs do: an error marks it FAILED,
a report that cannot be written is saved aside, and a tracking failure keeps the report written.

### Answer quality (qwen3:8b)

`ragwatch eval table REPORT.json` rendered this table from the report of the run above:

| Metric | curated | out_of_scope | synthetic | in-scope | all |
|---|---:|---:|---:|---:|---:|
| Questions | 40 | 10 | 100 | 140 | 150 |
| Citation precision, provision | 0.547 | — | 0.507 | 0.518 | 0.518 |
| Citation precision, article | 0.712 | — | 0.620 | 0.646 | 0.646 |
| Citation recall, provision | 0.833 | — | 0.920 | 0.895 | 0.895 |
| Citation recall, article | 0.900 | — | 0.942 | 0.930 | 0.930 |
| Answers citing nothing (no precision) | 0 | — | 0 | 0 | 0 |
| Uncited share (non-refusals) | 0.000 | — | 0.000 | 0.000 | 0.000 |
| Citation validity | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Refusal accuracy | — | 1.000 | — | — | 1.000 |
| False-refusal rate | 0.000 | — | 0.000 | 0.000 | 0.000 |
| Not generated | 0 | 0 | 0 | 0 | 0 |
| Extractive fallbacks (not scored) | 0 | 0 | 0 | 0 | 0 |
| Degradations | none | none | none | none | none |
| Latency p50 / p95 / max (s) | 2.97 / 4.49 / 10.07 | 1.23 / 5.96 / 9.72 | 2.91 / 4.20 / 5.21 | 2.94 / 4.32 / 10.07 | 2.90 / 4.35 / 10.07 |
| TTFT p50 / p95 / max (s) | 1.18 / 1.51 / 8.21 | 1.12 / 5.86 / 9.61 | 1.10 / 1.27 / 3.45 | 1.12 / 1.35 / 8.21 | 1.12 / 1.42 / 9.61 |
| Prompt / completion tokens (mean) | 1380 / 128 | 1247 / 8 | 1264 / 128 | 1297 / 128 | 1294 / 120 |
| Cost per answer (USD) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

Generator `qwen3:8b` through ollama (temperature 0.1, max_tokens 700, num_ctx 6144), prompt `answer/v1@34ac3f97`; retriever hybrid-minilm (`config/retrieval.yaml`, config_sha256 `7d9493cd3521be09f0d6257fc397165dd3f4a6374d5e1c509f85e46f0ceb02eb`); suites curated, out_of_scope, synthetic (150 questions); dataset version `c0c6387e612a055ce47fc698bafcfe202bd6f6218c8623d94e7bc95d10d971e8`; index version `cd8703cabd64`; embeddings from `eval/cache`; MLflow run `683898e6b4a24a718216f2c993818e3f`.

The run started on 2026-10-07 at 01:49 UTC (2026-10-06, 19:49 local time) and took 7.5 minutes
for the 150 questions, with `RAGWATCH_OLLAMA_KEEP_ALIVE=24h`. It used Ollama 0.32.1 on the
evaluation host's RTX 3070 (8 GB), which the desktop shares; the latency is the pipeline's on that
host, not serving latency. The table was rendered again from the run's saved answers after
`failed_generations` was renamed `not_generated`; the MLflow run keeps the earlier name.

- For 36 of the 40 curated and 98 of the 100 synthetic questions a gold provision was in the
  context, and each of those answers cited one: citation recall follows retrieval.
- Of the citations that carry no gold provision, 45% are recitals and 27% are other parts of a
  gold article or annex, which the gold labels leave out; the rest are other articles and
  annexes.
- Five answers waited more than 2.5 s for the first token: their prompt was processed at 120 to
  400 tokens per second instead of the usual 2,900, while generation speed stayed normal. Other
  programs using the GPU are the likely cause; these answers set the maxima.
- An OmniRoute run requires a configured gateway key and model.

## Sources

EU legal texts © European Union, https://eur-lex.europa.eu/, 1998–2026. Reuse is
authorised under Commission Decision 2011/833/EU. The texts are retrieved from the
Publications Office Cellar repository and pinned in `data/corpus/`.
