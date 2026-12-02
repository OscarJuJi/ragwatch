# M4 demo: from a latency spike to its trace and its logs

The exit criterion of milestone M4 ([design §15](design.md#15-milestones)) is *"from a latency
spike: metric → trace → logs in Grafana"*. This walkthrough injects a latency spike into the
running stack, sees it on the p95 panels, follows an exemplar on those panels to the request's
trace in Tempo, and follows the trace to the request's logs in Loki. Every number and id below
comes from one run on 2026-10-12 (times in UTC), on the local compose stack with `qwen3:8b` on
Ollama.

![/v1/ask latency p50 / p95 / p99 (Service & SLOs dashboard): baseline, spike, baseline again](demo-m4-ask-latency.png)

## The setup

- **The fault.** `RAGWATCH_FAULT_STAGE_DELAY_MS=fuse=8000` adds 8 s to the `fuse` stage of every
  request (README, *Fault injection*). The delay is a sleep at the start of the stage, inside
  its span and its timer. The stage span records it as a `ragwatch.fault.delay` event, and the
  service logs it at WARNING on startup and lists it in `/readyz`.
- **Why `fuse`.**
  - It has no timeout of its own, so the spike is pure latency. There is no degradation and no
    fallback to blur the picture, and all three slow answers came back with `degraded: []`.
  - It is one of the six stages that `rag_stage_duration_seconds` times, the only ones the
    setting accepts. `build_prompt`, the other stage without a timeout, is a span without a
    timer, so the setting refuses it: its delay would show on no stage panel.
  - It sits between retrieval and generation, so the model sees the same context and gives the
    same kind of answer.
- **Why 8 s.** Answers take about 5 s here, so 8 s more puts every answer above the 12 s p95
  target line of the latency panel.
- **The traffic.** Seven `/v1/ask` requests in total:
  - 2 before the fault, from `ragwatch smoke`;
  - 3 with the fault, spaced 20 s apart;
  - 2 after the fault, from `ragwatch smoke` again.

  Answers are kept more than one 15 s scrape apart. The API's Prometheus client library
  exposes only the latest exemplar of each histogram bucket, so of two answers in one bucket
  within a scrape interval only the later one's exemplar would be stored.

## 1. Baseline, then the fault

The api was rebuilt and recreated without a fault at 14:45, and `ragwatch smoke` passed at
14:47–14:48 (17/17 checks). Its two answers took 8.8 s and 5.1 s. The first one's query
embedding, the first after an idle spell, timed out (`dense_skipped`). This is a known effect
of the shared, nearly full GPU, and unrelated to the fault: every smoke run's first answer
showed it.

The api alone was then recreated with the fault (14:48:29, ready at 14:48:37):

```bash
RAGWATCH_FAULT_STAGE_DELAY_MS=fuse=8000 docker compose up -d --no-deps --wait api
curl -s http://127.0.0.1:8100/readyz
```

```json
{"status":"ready","database":true,"index":true,"providers":["ollama"],"warm":true,"faults":{"stage_delay_ms":{"fuse":8000}}}
```

The startup warning, as the container logged it and as Loki stored it
(`{service_name="ragwatch-api"} |= "fault injection is active"`):

```json
{"ts": "2026-10-12T14:48:32.634+00:00", "level": "WARNING", "logger": "ragwatch.faults", "message": "fault injection is active: RAGWATCH_FAULT_STAGE_DELAY_MS adds fuse=8000 ms; a drill tool, never for production", "trace_id": null, "span_id": null, "request_id": null, "release": "dev", "variant": "stable"}
```

Three questions went to the API with the fault active, the second one streamed:

| Request id | Started | Wall time | `fuse` | Degraded | Trace id |
|---|---|---|---|---|---|
| `demo-m4-fault-1` | 14:49:17 | 12.98 s | 8000.5 ms | none | `7b82ea69710e9eb089360e7f14dc9e47` |
| `demo-m4-fault-2` (stream) | 14:49:50 | 14.05 s | 8000.4 ms | none | `5054895275ebe2d7171848a1a70e730a` |
| `demo-m4-fault-3` | 14:50:24 | 15.71 s | 8000.4 ms | none | `3ef733d0972139ab93d74a3c72592d37` |

`fuse` takes 0.2 ms without the fault.

## 2. The spike in the metric

The panels' own queries, run through Grafana's `/api/ds/query`:

- the `/v1/ask` p95 of the *Service & SLOs* dashboard (panel 5, query B);
- the stage p95 of the *RAG pipeline* dashboard (panel 3), with the `stage` variable at All.

Grafana resolved `$__rate_interval` to `1m0s` at a 15 s step.

```bash
curl -s -X POST http://127.0.0.1:3000/api/ds/query -H 'Content-Type: application/json' -d '{
  "from": "1791816240000", "to": "1791817020000",
  "queries": [{
    "refId": "B", "datasource": {"type": "prometheus", "uid": "prometheus"},
    "expr": "histogram_quantile(0.95, sum by (le) (rate(http_request_duration_seconds_bucket{route=\"/v1/ask\"}[$__rate_interval])))",
    "range": true, "instant": false, "exemplar": true, "intervalMs": 15000, "maxDataPoints": 400
  }]}'
# the stage panel: "histogram_quantile(0.95, sum by (le, stage) (rate(rag_stage_duration_seconds_bucket{stage=~\".*\"}[$__rate_interval])))"
```

| Query | Before (14:47:45–14:48:30) | Fault (14:49:45–14:51:15) | After (14:55:00–14:55:45) |
|---|---|---|---|
| `/v1/ask` p95 | 11.8 → 11.1 s | **19.6 s** | 7.85 s |
| stage p95, `fuse` | < 1 ms (0.00095 s) | **11.8 s** | < 1 ms (0.00095 s) |
| stage p95, `generate` (for comparison) | 7.85 → 7.34 s | 2.95 → 7.85 s | 4.9 → 4.56 s |

**Reading the quantiles.**
- `histogram_quantile` interpolates inside the bucket that holds the 95th percentile, and with a
  handful of answers it lands near that bucket's upper bound.
- 8.0005 s of `fuse` falls in the (8, 12] bucket, so the stage p95 reads 11.8 s. The 12.9–15.7 s
  answers fall in (12, 20], so the request p95 reads 19.6 s.
- The "before" request p95 reads 11.8 s because the 8.8 s `dense_skipped` answer is in (8, 12].
- The exemplars carry the exact observations.

**The exemplars** returned with those series (abridged; value in seconds):

| Time | Histogram (bucket) | Value | Trace id |
|---|---|---|---|
| 14:47:32 | `http_request_duration_seconds` (le 12) | 8.770 | `1e2c09e3ddd022203c35e0ef3a72a3cd` |
| 14:47:54 | `http_request_duration_seconds` (le 8) | 5.092 | `5e38f784eed53dbf53521d1d72fd476d` |
| 14:49:30 | `http_request_duration_seconds` (le 20) | 12.935 | `7b82ea69710e9eb089360e7f14dc9e47` |
| 14:49:30 | `rag_stage_duration_seconds{stage="fuse"}` (le 12) | 8.001 | `7b82ea69710e9eb089360e7f14dc9e47` |
| 14:50:04 | `http_request_duration_seconds` (le 20) | 14.052 | `5054895275ebe2d7171848a1a70e730a` |
| 14:50:04 | `rag_stage_duration_seconds{stage="fuse"}` (le 12) | 8.000 | `5054895275ebe2d7171848a1a70e730a` |
| 14:50:40 | `http_request_duration_seconds` (le 20) | 15.696 | `3ef733d0972139ab93d74a3c72592d37` |
| 14:50:40 | `rag_stage_duration_seconds{stage="fuse"}` (le 12) | 8.000 | `3ef733d0972139ab93d74a3c72592d37` |
| 14:54:44 | `http_request_duration_seconds` (le 8) | 6.207 | `53b5fbe0357007feb0e8f7cd8bdde31d` |
| 14:55:06 | `http_request_duration_seconds` (le 8) | 5.182 | `b3db3a57fe895e5516b9d696218970a9` |

The `fuse` exemplars of the four answers without the fault read 0.18–0.28 ms.

An abridged frame of the stage query (`stage=~"fuse"`) from `/api/ds/query`:

```json
{"results": {"A": {"frames": [
  {"schema": {"name": "exemplar", "meta": {"executedQueryString": "Expr: histogram_quantile(0.95, sum by (le, stage) (rate(rag_stage_duration_seconds_bucket{stage=~\"fuse\"}[1m0s])))\nStep: 15s"},
              "fields": [{"name": "Time"}, {"name": "Value"}, {"name": "le"}, {"name": "stage"}, {"name": "trace_id"}, "..."]},
   "data": {"values": [[1791816452939, "…", 1791816570383, 1791816604440, 1791816640151, "…"],
                       [0.000219, "…", 8.000513, 8.000359, 8.000442, "…"],
                       "…",
                       ["…", "7b82ea69710e9eb089360e7f14dc9e47", "5054895275ebe2d7171848a1a70e730a", "3ef733d0972139ab93d74a3c72592d37", "…"]]}},
  {"schema": {"fields": [{"name": "Time"}, {"name": "Value", "labels": {"stage": "fuse"}}]},
   "data": {"values": [["…", 1791816585000, "…"], ["…", 11.8, "…"]]}}
]}}}
```

![Stage latency p95 (RAG pipeline dashboard): fuse jumps to the (8, 12] bucket](demo-m4-stage-p95.png)

![Mean latency of each stage, stacked (RAG pipeline dashboard): the 8 s fuse band](demo-m4-stage-mean.png)

## 3. From the metric to the trace

On the p95 panels, the exemplar above the 12 s line at 14:49:30 carries trace
`7b82ea69710e9eb089360e7f14dc9e47` (request `demo-m4-fault-1`). Tempo returns its 12 spans:

```bash
curl -s http://127.0.0.1:3200/api/v2/traces/7b82ea69710e9eb089360e7f14dc9e47
```

| Span | Kind | Start (offset) | Duration |
|---|---|---|---|
| `POST /v1/ask` | server | +0.0 ms | 12934.4 ms |
| `pipeline` | internal | +2.0 ms | 12930.6 ms |
| `embed_query` | internal | +2.0 ms | 1891.1 ms |
| `dense_search` | internal | +1893.3 ms | 10.9 ms |
| `bm25_search` | internal | +1904.4 ms | 0.6 ms |
| **`fuse`** | internal | +1905.0 ms | **8000.4 ms**, event `ragwatch.fault.delay` |
| `rerank` | internal | +9905.6 ms | 471.9 ms |
| `build_prompt` | internal | +10377.7 ms | 0.1 ms |
| `generate` | internal | +10377.8 ms | 2553.7 ms |
| `chat qwen3:8b` | client | +10377.9 ms | 2553.5 ms |
| `check_answer` | internal | +12931.6 ms | 0.1 ms |
| `log_request` | internal | +12931.9 ms | 0.5 ms |

The slow span, as Tempo returned it (OTLP JSON; its event is 0.02 ms after the span starts):

```json
{
  "traceId": "e4LqaXEOnrCJNg5/FNyeRw==",
  "spanId": "wcTfh/3mjh0=",
  "parentSpanId": "7AMYGr/rTPY=",
  "name": "fuse",
  "kind": "SPAN_KIND_INTERNAL",
  "startTimeUnixNano": "1791816559356382078",
  "endTimeUnixNano": "1791816567356806090",
  "attributes": [{"key": "ragwatch.k", "value": {"intValue": "20"}}],
  "events": [{
    "timeUnixNano": "1791816559356404350",
    "name": "ragwatch.fault.delay",
    "attributes": [{"key": "ragwatch.fault.delay_ms", "value": {"intValue": "8000"}}]
  }],
  "status": {}
}
```

The trace shows where the 12.9 s went:
- 8.0 s in `fuse`, which explains the spike;
- 2.6 s generating;
- 1.9 s embedding the query.

## 4. From the trace to the logs

Tempo's traces-to-logs link (provisioned in `deploy/grafana/provisioning/datasources/`) queries
Loki for the service's stream and the trace id, which Loki keeps as structured metadata. The same
query through Grafana's datasource proxy:

```bash
curl -s -G http://127.0.0.1:3000/api/datasources/proxy/uid/loki/loki/api/v1/query_range \
  --data-urlencode 'query={service_name="ragwatch-api"} | trace_id="7b82ea69710e9eb089360e7f14dc9e47"' \
  --data-urlencode 'start=1791814800000000000' --data-urlencode 'end=1791816600000000000' \
  --data-urlencode 'limit=100'
```

It returns that request's access record (abridged; the stream fields are its structured
metadata):

```json
{"status": "success", "data": {"resultType": "streams", "result": [{
  "stream": {"service_name": "ragwatch-api", "scope_name": "ragwatch.access", "severity_text": "INFO",
             "request_id": "demo-m4-fault-1", "trace_id": "7b82ea69710e9eb089360e7f14dc9e47",
             "span_id": "e6f7a008704abeb0", "route": "/v1/ask", "status": "200",
             "latency_ms": "12935.6", "provider": "ollama", "degraded": "[]",
             "index_version": "cd8703cabd64", "release": "dev", "variant": "stable"},
  "values": [["1791816570385498624", "POST /v1/ask 200 in 12935.6 ms"]]}]}}
```

The same query through `/api/ds/query` with the Loki datasource, which the Explore view runs,
returns the same line, `POST /v1/ask 200 in 12935.6 ms`. The request logged nothing else: it
had no warning and no error. The log line's `trace_id` field links back to the trace (the
derived field "View trace").

## 5. The fault removed

The api alone was recreated without the variable (14:53:55, ready at 14:54:02):

```bash
docker compose up -d --no-deps --wait api
curl -s http://127.0.0.1:8100/readyz
```

```json
{"status":"ready","database":true,"index":true,"providers":["ollama"],"warm":true}
```

No `faults` key, and no "fault injection" line in the new container's log. `ragwatch smoke` then
passed again (17/17, 14:54:35–14:55:14):
- its answers took 6.2 s (`dense_skipped` again, the first embedding after an idle spell) and
  5.2 s;
- `fuse` read 0.25 and 0.28 ms;
- on the panels, the `/v1/ask` p95 was back below the 12 s target, at 7.85 s, and the
  `fuse` p95 was back under 1 ms (0.00095 s).

## How to reproduce

With the stack up (README, *Run it* and *Observability (M4)*):

```bash
.venv/Scripts/ragwatch smoke                                    # baseline, 2 answers
RAGWATCH_FAULT_STAGE_DELAY_MS=fuse=8000 docker compose up -d --no-deps --wait api
curl -s http://127.0.0.1:8100/readyz                            # lists the fault
for q in "Is emotion recognition in the workplace prohibited under the AI Act?" \
         "When must a controller notify a personal data breach to the supervisory authority?" \
         "What transparency obligations apply to AI systems that interact with natural persons?"; do
  curl -s -D - -o /dev/null -X POST http://127.0.0.1:8100/v1/ask \
    -H "Content-Type: application/json" -d "{\"question\": \"$q\"}" | grep -i x-trace-id
  sleep 20                                                      # one scrape per answer
done
docker compose up -d --no-deps --wait api                       # the fault is gone
.venv/Scripts/ragwatch smoke                                    # back to baseline
```

Then, in Grafana (http://127.0.0.1:3000, anonymous Editor):

1. Open **Service & SLOs** (`/d/ragwatch-service`) over the last 15 minutes. The panel
   **/v1/ask latency p50 / p95 / p99** shows the p95 above the red 12 s line while the fault was
   on.
2. Hover an exemplar (a diamond) above the line and choose **Query with Tempo** (the exemplar's
   `trace_id` link). The trace opens in Explore.
3. In the trace, the `fuse` span takes 8.0 s. Its events show `ragwatch.fault.delay` with
   `ragwatch.fault.delay_ms = 8000`.
4. On that span, choose **Logs for this span**. Loki runs
   `{service_name="ragwatch-api"} | trace_id="<id>"` and shows the request's access record.
   Its `trace_id` field ("View trace") leads back.
5. The same path starts from **RAG pipeline** (`/d/ragwatch-pipeline`) → **Stage latency p95**:
   the `fuse` exemplars at 8.0 s.

This click path was not exercised in a browser for this write-up (none was available). Each
step's query was run through Grafana's and the backends' HTTP APIs, as above. The links are
the ones the datasources provision: `exemplarTraceIdDestinations`, `tracesToLogsV2` and the Loki
`derivedFields`.

The panel images were rendered by the `renderer` service through Grafana's render API, e.g.:

```
http://127.0.0.1:3000/render/d-solo/ragwatch-service/service?orgId=1&panelId=5&from=1791816240000&to=1791817020000&width=1200&height=500&tz=UTC
http://127.0.0.1:3000/render/d-solo/ragwatch-pipeline/pipeline?orgId=1&panelId=3&from=1791816240000&to=1791817020000&width=1200&height=500&tz=UTC&var-stage=$__all
http://127.0.0.1:3000/render/d-solo/ragwatch-pipeline/pipeline?orgId=1&panelId=2&from=1791816240000&to=1791817020000&width=1200&height=500&tz=UTC&var-stage=$__all
```
