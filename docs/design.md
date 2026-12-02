# RAGWatch — Design Document

| | |
|---|---|
| **Status** | Approved 2026-09-27. OmniRoute is the current backup generator. |
| **Owner** | Oscar Juárez |
| **Scope** | Retrieval-augmented question answering over the EU AI Act and the GDPR, operated as a production service with end-to-end MLOps: evaluation gates, observability, SLO-based alerting, quality and drift monitoring, and controlled releases. |

## 1. Goals and non-goals

### Goals

1. Answer questions about the **EU AI Act** and the **GDPR** with verifiable citations to the exact provision (`AI Act Art. 5(1)(f)`, `GDPR Art. 9(2)(a)`).
2. Measure retrieval and answer quality **offline** (golden set, ablations, CI gate) and **online** (deterministic checks, sampled LLM-as-judge, user feedback).
3. Make every request observable end to end: metrics, traces and logs correlated by `trace_id`, with per-stage latency, token usage and cost.
4. Alert on user-facing SLOs **and** on ML-specific failure modes: quality regressions, query drift, provider errors, rate limits and quota.
5. Serve answers from a local Ollama model (`qwen3:8b`) with failover to a model or combo configured in OmniRoute. Apply a rate limit, daily request quota and an optional cost budget.
6. Run the whole system locally with `docker compose up`, reproducibly, from pinned sources.

### Non-goals

- Public internet deployment, multi-tenancy, user accounts. (An optional static API key is the only auth.)
- Kubernetes. The README documents what would change at scale.
- Legal advice. The UI and README state that answers are informational and cite the authentic text.
- Fine-tuning models. All models are pretrained; the engineering is in retrieval, evaluation and operations.
- Real user traffic. Load is synthetic (Locust) and the README says so.

## 2. Corpus

| Act | CELEX | Articles | Recitals | Annexes | Text size |
|---|---|---|---|---|---|
| AI Act — Regulation (EU) 2024/1689 | `32024R1689` | 113 | 180 | 13 | 582 k chars / 90 k words |
| GDPR — Regulation (EU) 2016/679 | `32016R0679` | 99 | 173 | — | 351 k chars / 55 k words |

**Acquisition.** The EUR-Lex website answers scripted requests with a bot challenge (HTTP 202, empty body; verified 2026-09-27). The same acts are served by the Publications Office **Cellar** repository through content negotiation:

```
GET http://publications.europa.eu/resource/celex/{CELEX}
Accept: application/xhtml+xml
Accept-Language: eng
```

The XHTML files are **pinned in the repository** (`data/corpus/`) with a manifest recording CELEX number, resolved Cellar manifestation URI, SHA-256, size and retrieval date. Index builds read only pinned files, so CI and every rebuild see identical input. Reuse of EU legal texts is authorised with acknowledgement of the source (Commission Decision 2011/833/EU); the README carries the attribution and the notice that only the Official Journal version is authentic.

**Parsing.** Both acts use the same Official Journal XHTML: `oj-ti-art` / `oj-sti-art` for article number and title, and element ids `cpt_*` (chapters), `art_*` (articles), `rct_*` (recitals), `anx_*` (annexes). One parser handles both and emits a tree: act → chapter/section → article → paragraph → point.

**Chunking.**

- Unit = numbered paragraph with its points; an article without numbered paragraphs is one unit. A unit longer than 450 tokens is split at point boundaries; units under 40 tokens merge with the next sibling in the same article.
- Definition articles (AI Act Art. 3, GDPR Art. 4) are chunked one definition per chunk.
- Recitals are one chunk each. Annexes are chunked by section and point. When an annex's points sit under two or more group headings, its keys name the group, and small units merge only within their group:

  | Group heading | Group-level key | Point key |
  |---|---|---|
  | `Section C — …` or `Section 1 — …` | `AI Act Annex VIII, Section C` | `AI Act Annex VIII, Section C(1)` |
  | `7. …` | `AI Act Annex X(7)` | `AI Act Annex X(7)(a)` |
  | `3. …` with decimal points `3.1.` | `AI Act Annex VII(3)` | `AI Act Annex VII(3.1)`, sub-point `AI Act Annex VII(3.2)(a)` |
  | any other heading, numbered by its order *n* | `{annex}(n)` | `{annex}(n)(point)` |
- Each chunk stores `ref` (canonical citation, e.g. `AI Act Art. 6(2)`), `kind` (`article` | `recital` | `annex`), a breadcrumb prefix embedded with the text (`AI Act › Chapter III › Article 6 — Classification rules for high-risk AI systems › (2)`), and a deep link to EUR-Lex.
- Expected size: 1,200–1,800 chunks.

## 3. Architecture

```mermaid
flowchart LR
  UI[Web UI / Locust] --> API[api · FastAPI]
  API --> PG[(Postgres + pgvector)]
  API --> OL[Ollama on host GPU<br/>qwen3-embedding · qwen3:8b]
  API --> GW[OmniRoute gateway<br/>configured model or combo]
  W[worker · judge + drift] --> PG
  W --> OL
  IDX[indexer / eval CLI] --> PG
  IDX --> PGW[Pushgateway]
  IDX --> MLF[MLflow]
  API -- OTLP --> COL[OTel Collector]
  W -- OTLP --> COL
  COL --> TEMPO[Tempo · traces]
  COL --> LOKI[Loki · logs]
  PROM[Prometheus] -- scrape --> API
  PROM -- scrape --> W
  PROM -- scrape --> COL
  PROM -- scrape --> PGX[postgres-exporter]
  PROM -- scrape --> PGW
  PROM --> AM[Alertmanager] --> MP[Mailpit · local SMTP]
  GRAF[Grafana] --> PROM
  GRAF --> TEMPO
  GRAF --> LOKI
```

| Service | Responsibility |
|---|---|
| `api` | Stateless FastAPI app: retrieval, reranking, generation, deterministic answer checks, `/metrics`, static UI. One Uvicorn worker per container; scale by containers. |
| `worker` | Sampled LLM-as-judge, drift detection, retention purge. Exposes its own `/metrics`. |
| `postgres` | Postgres 17 with pgvector. Holds chunks, vectors, index versions, request log, feedback, judge queue and results, and drift reports. |
| `mlflow` | MLflow tracking server for offline evaluation runs, with a SQLite store and proxied artifacts in the `mlflow` volume; no other service depends on it. |
| Ollama (host) | Runs natively on Windows with the RTX 3070; containers reach it at `host.docker.internal:11434`. Serves embeddings for every request and generation when the local provider is selected. |
| OmniRoute | Optional OpenAI-compatible gateway for backup generation. Compose reaches a host instance at `host.docker.internal:20128/v1`. RAGWatch uses a gateway key for inference and the model-list probe. |
| `otel-collector` | Receives OTLP traces and logs; exports traces to Tempo and logs to Loki. A Datadog exporter can be added here without touching application code. |
| `prometheus`, `alertmanager`, `pushgateway` | Metrics, recording and alert rules, alert routing; Pushgateway receives metrics from batch jobs (index builds, eval runs). |
| `grafana` | Datasources, dashboards and trace/log correlation provisioned from files. |
| `renderer` | Grafana's image renderer (headless Chromium): dashboard panels to PNG through Grafana's `/render` API, for documentation. Reached only by Grafana, with a shared token. |
| `loki`, `tempo` | Log and trace storage. |
| `mlflow` | Experiment tracking for offline evaluation and ablations. |
| `mailpit` | Local SMTP sink with a web inbox, so fired alerts are visible without external accounts. |

**Why pgvector instead of a dedicated vector database.** At 1–2 k chunks, one Postgres instance holds vectors *and* the operational tables (request log, feedback, judge queue); a dedicated vector DB would add a service without a measurable benefit at this scale. The HNSW index is still created — exact search would be as fast at this size, but HNSW is the pattern that scales. Recorded as an ADR.

All published ports bind to `127.0.0.1`.

## 4. Query path

```
POST /v1/ask
  ├─ embed_query      qwen3-embedding:0.6b, instruction-prefixed query      timeout 2 s
  ├─ bm25_search      in-process BM25, top 50                                timeout 0.5 s
  ├─ dense_search     pgvector cosine, top 50                                timeout 1 s
  ├─ fuse             reciprocal rank fusion (k = 60), candidate pool 20
  ├─ rerank           ONNX cross-encoder (MiniLM-L6, int8, max_length 256) over the pool, keep top 6  timeout 2 s
  ├─ build_prompt     versioned template, numbered context blocks [1]..[6]
  ├─ generate         provider router → Ollama | OmniRoute, streamed          TTFT 15 s, total 90 s
  ├─ check_answer     citation validity, coverage, refusal detection
  └─ log_request      request row (async) + enqueue for judge if sampled
```

The pool size and the reranker are fixed by the M3 ablation (§4.1); the other values above are still starting points for the ablations in §8.

### 4.1 Retrieval

- **BM25, implemented from scratch** on a `scipy.sparse` term-document matrix built at startup from the active index version (under a second for this corpus). Tokenisation lowercases, NFKC-normalises and removes English stopwords, and is **reference-aware**: `Article 5(1)(f)`, `Art. 5(1)(f)` and the chunk's canonical reference produce the same tokens, so exact legal references match. `k1` and `b` are tuned on the golden set.
- **Dense retrieval**: `qwen3-embedding:0.6b` (1024-d, L2-normalised). Queries use the model's instruction format (`Instruct: … \nQuery: …`); passages are embedded without an instruction.
- **Fusion**: reciprocal rank fusion, implemented from scratch.
- **Reranking**: cross-encoder run with ONNX Runtime and `tokenizers` inside the `api` container (CPU). Candidates: `ms-marco-MiniLM-L6-v2` (fast, English-only) and `bge-reranker-v2-m3` (multilingual, slower). *No reranker* is a legitimate outcome — the LegalBench-RAG paper reports that a general-purpose reranker hurt retrieval on legal text — so the choice is made by measured quality and latency, not by default. Decided in M3: MiniLM's int8 export with 256-token inputs over a pool of 20, in batches of 16; on the eval host its rerank p95 is 0.50 s against 1.98 s for fp32, and against no reranking combined article R@5 is equal and MRR@10 0.028 lower (n.s.), with curated MRR@10 0.14 lower (95% CI excludes 0). int8 scores depend on batch composition, so the pool size and batch size change only together, with a re-measure.

### 4.2 Index versioning

`index_version = sha256(corpus manifest, chunker config, embedding model, chunk fingerprint)[:12]`, where the chunk fingerprint is a sha256 over every field of every chunk, in order, so any change in parsing or chunking output is a new version. `ragwatch index build` writes a complete new version next to the active one, runs a retrieval smoke check, and `ragwatch index activate <version>` switches a single pointer row in one transaction (blue/green). The `api` polls the pointer every 30 s, and `rag_build_info` carries the active `index_version` (§7.1). Old versions remain for rollback until pruned.

### 4.3 Generation

- **Prompt templates** are versioned files (`prompts/answer/v1.md`); `prompt_version` = file name + short content hash, attached to every metric, span and request row.
- **Citation protocol**: context blocks are numbered `[1]..[n]`; the model must cite with those markers and must answer "not covered by the provided provisions" when the context is insufficient. Markers are mapped back to chunk ids and EUR-Lex links in the response.
- **Providers** implement one interface (`stream(prompt) → text deltas + usage`) over plain `httpx`, without vendor SDKs, so both share timeouts, error classification and instrumentation. `provider` and `model` are labels on every metric and span.

| Provider | Model | Settings | Price |
|---|---|---|---|
| Ollama (default) | `qwen3:8b` | native `/api/chat`; `think: false`, low temperature, **`num_ctx` set explicitly** | 0 |
| OmniRoute (backup) | `auto` or a configured model ID or combo | OpenAI-compatible `/v1/chat/completions` with a bearer key, streaming usage and capped `max_tokens` | Depends on the upstream model |

Prices live in `config/pricing.yaml` under provider and configured model ID. RAGWatch uses the streamed token counts and the configured price. OmniRoute can route an alias across models with different prices, so use gateway spend controls for that budget. Explicit `nim` settings still work for existing deployments.

- **Silent truncation guard.** Ollama truncates prompts that exceed its context window without raising an error. `num_ctx` is set explicitly, and every response's `prompt_eval_count` is compared with the context limit and with the prompt's token count; a truncated prompt increments `llm_prompt_truncated_total`.
- **TTFT** is measured to the first *visible answer* token, not to the first stream event: reasoning models can stream reasoning tokens (`reasoning_content`) before the answer.
- **Finish reasons** are checked before the text is used: `length` (cut off by `max_tokens`) and `content_filter` are counted and served through the extractive fallback (§10).
- **Rate limiting.** OmniRoute calls pass through a client-side token bucket in each API process (default 25 requests/min). An upstream 429 is retried once, honouring `Retry-After`. The worker runs the judge through Ollama.
- **Cost** per request = input tokens × input price + output tokens × output price, recorded on the request row and in `llm_cost_usd_total`.

## 5. API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/ask` | `{question, provider?, stream?}` → answer, citations `[{n, ref, chunk_id, url}]`, `degraded[]`, provider, model, usage, cost, `trace_id`. `stream=true` returns Server-Sent Events. |
| `POST` | `/v1/feedback` | `{request_id, rating: up \| down, reason?}` |
| `GET` | `/healthz` | Liveness (process up). |
| `GET` | `/readyz` | Readiness: Postgres reachable, active index loaded, at least one provider available, and the Ollama models resident (a keep-warm loop checks `/api/ps` every 15 s and reloads a model after idle expiry or eviction; a cold model cannot load inside the request timeouts). An injected fault (§12) is listed in the body. |
| `GET` | `/metrics` | Prometheus exposition (OpenMetrics, with exemplars). |
| `GET` | `/` | Minimal UI: ask, streamed answer with linked citations, provider selector, 👍/👎, link to the request's trace in Grafana. |

Every response carries `X-Request-ID`; a traced one (§7.2) also carries `X-Trace-ID`. An optional `API_KEYS` setting enables a static bearer key.

## 6. Data model (Postgres)

| Table | Key columns |
|---|---|
| `index_versions` | `version`, `created_at`, `manifest_sha`, `chunker_config`, `embed_model`, `n_chunks`, `is_active` |
| `chunks` | `id`, `index_version`, `act`, `ref`, `kind`, `breadcrumb`, `text`, `n_tokens`, `url`, `embedding vector(1024)` (HNSW, cosine) |
| `requests` | `id`, `ts`, `question`, `lang`, `query_embedding`, `retrieved`, `answer`, `citations`, `checks`, `provider`, `model`, `latency_ms`, `ttft_ms`, `tokens_in/out`, `cost_usd`, `degraded`, `variant`, `release`, `prompt_version`, `index_version`, `trace_id`, `dense_top_score`, `synthetic`, `judge_status`, `judge_claimed_at`, `judge_attempts` |
| `feedback` | `request_id`, `ts`, `rating`, `reason` |
| `judge_results` | `request_id`, `ts`, `judge_provider`, `judge_model`, `prompt_version`, `faithfulness`, `relevance`, `n_claims`, `n_supported`, `unsupported_claims`, `raw`, `duration_ms` |
| `drift_reports` | `id`, `ts`, `window_n`, `js_topic`, `ood_rate`, `lang_es_share`, `thresholds`, `alerting`, `reference_version` |

Notes on `requests`:
- Each item in `retrieved` stores the chunk ID, reference, rank and retrieval scores.
  `in_context` records whether the generator received the chunk. For older requests without
  this flag, the judge replays the context using the configured token budget and verifies the
  stored citations against the replayed blocks.
- `lang` stays NULL at write time: the drift job classifies the question.
- `query_embedding` is the vector the dense search used, NULL when it was skipped; `dense_top_score` is the best cosine similarity of that search, NULL under the same condition.
- `synthetic` marks the probes of `ragwatch smoke` (request ids starting with `smoke-`), so that drift and the judge leave them out. The prefix is a trusted convention: a client that sends its own `X-Request-ID` starting with `smoke-` (the api accepts 8 to 64 characters from `A-Za-z0-9_-`) opts its request out of the judge sample and the drift window. Compose publishes the api on 127.0.0.1 only; if it is ever exposed, it must ignore client-supplied ids with that prefix.
- `judge_status` is NULL for a request the judge never sees (not sampled, synthetic, an extractive fallback or a refusal). Otherwise it is the request's state in the judge queue, one of `pending | claimed | done | failed | dropped` (a CHECK constraint). The API samples `pending` at write time (§9), and the partial index on `(ts) WHERE judge_status = 'pending'` serves the worker's claim.
- `requests(ts)` is indexed for the drift windows and the purge.

**Data minimisation.** No user identifiers are stored. Request rows are purged after 30 days by the worker (`RAGWATCH_RETENTION_DAYS`), and drift reports after 90 (`RAGWATCH_DRIFT_RETENTION_DAYS`). `feedback` and `judge_results` reference their request with `ON DELETE CASCADE`, so the purge deletes requests only and their dependent rows go with them; the purge counts them first, for `rag_retention_purged_rows_total`.

## 7. Observability

### 7.1 Metrics

Label values are bounded: no question text, request ids or user data in labels.

| Metric | Type | Labels |
|---|---|---|
| `http_requests_total`, `http_request_duration_seconds` | counter, histogram | `route`, `method`, `status` |
| `rag_request_time_to_first_token_seconds` | histogram | `provider`, from pipeline entry to the first token of the generated answer |
| `rag_stage_duration_seconds` | histogram | `stage` |
| `rag_retrieval_top_score` | histogram | `retriever` (`bm25`, `dense`, `rerank`) |
| `rag_context_tokens` | histogram | — |
| `rag_degraded_total` | counter | `reason` |
| `rag_answer_checks_total` | counter | `check`, `result` (citation_valid, has_citation, refusal) |
| `llm_requests_total`, `llm_errors_total` | counter | `provider`, `model`, `status` / `error_type` (rate_limit, timeout, unavailable, server, content_filter, length) |
| `llm_time_to_first_token_seconds`, `llm_generation_duration_seconds` | histogram | `provider`, `model` |
| `llm_tokens_total` | counter | `provider`, `model`, `direction` |
| `llm_output_tokens_per_second` | histogram | `provider`, `model` |
| `llm_cost_usd_total` | counter | `provider`, `model` |
| `llm_failover_total`, `llm_circuit_state`, `llm_quota_remaining`, `llm_quota_remaining_cost_usd` | counter and gauges | `provider`, with USD remaining reported for configured cost caps |
| `llm_skipped_total` | counter | `provider`, `reason` (`rate_limit`, `circuit_open`, `quota`): attempts the router refused before calling the provider |
| `llm_ratelimit_wait_seconds` | histogram | `provider` |
| `llm_prompt_truncated_total` | counter | `provider`, `model` |
| `rag_dependency_up` | gauge | `dependency` (`postgres`, `ollama`, `omniroute` or legacy `nim`), from a 15 s background probe |
| `rag_feedback_total` | counter | `rating`, `variant` |
| `rag_judge_score` | histogram | `metric`, `provider`, `variant` |
| `rag_judge_results_total` | counter | `outcome` (including scored, retries and stale claims) |
| `worker_job_runs_total`, `worker_job_duration_seconds`, `worker_job_last_success_timestamp_seconds` | counter, histogram, gauge | `job` (`judge`, `drift`, `retention`); the counter also has `outcome` (`success`, `failure`). Served by the worker's own `/metrics`, scraped with `honor_labels` so that `job` is not renamed `exported_job` |
| `worker_start_timestamp_seconds` | gauge | —, the worker's startup time used before a job first succeeds |
| `rag_judge_backlog` | gauge | — (requests with `judge_status = 'pending'`, set by the worker) |
| `rag_judge_dropped_total` | counter | `reason` (`backlog_full`) |
| `rag_retention_purged_rows_total` | counter | `table` (`requests`, `feedback`, `judge_results`, `drift_reports`) |
| `rag_drift_score`, `rag_drift_threshold` | gauge | `method` (`js_topic`, `ood_rate`, `lang_es_share`) |
| `rag_drift_passes_total` | counter | `outcome` (`scored`, `too_few`, `no_context`, `reference_unusable`) |
| `rag_drift_window_size`, `rag_drift_report_timestamp_seconds` | gauge | — (the last scored window's size and timestamp) |
| `rag_build_info` | gauge (= 1) | `release`, `variant`, `index_version`, `prompt_version`, `reranker` |

Batch jobs push `index_build_*` and `eval_*` (e.g. `eval_recall_at_5{suite,retriever}`) to the Pushgateway, so the latest offline results sit next to the online SLIs. Optionally, `nvidia_gpu_exporter` runs on the Windows host and adds GPU utilisation and memory.

### 7.2 Traces

- One trace per request, with one span per stage in §4.
- Each provider call is a CLIENT span that follows the OpenTelemetry GenAI semantic conventions (`gen_ai.*`): provider, server, request and response model, input and output token usage, finish reasons. The `generate` span above them carries a `ragwatch.generation.*` summary instead, so usage is counted once.
- Retrieval spans record `retriever`, `k`, top score and `index_version`.
- Prompt and completion content is **not** captured unless `OTEL_CAPTURE_CONTENT=true`.
- Latency histograms carry exemplars with the `trace_id`, so a point on a latency panel opens the exact trace.
- The request span continues an incoming W3C `traceparent`; every request served is sampled, whatever the caller's flag says. When export is on, a traced response returns its trace id in `X-Trace-ID`. `/metrics`, `/healthz` and `/readyz` are not traced. Each provider call is a child span of `generate`, so a failover shows in the trace.
- A streamed answer's generator runs one step per threadpool hop, so the request's context is captured once and attached to every step explicitly (decision I5); the thread pool of the reranker gets it the same way.

### 7.3 Logs

JSON lines through the OpenTelemetry logs pipeline to Loki (native OTLP ingestion), always with `trace_id`, `span_id`, `request_id`, `release` and `variant`. Grafana links traces → logs and logs → traces. Each `/v1/ask` adds one access record (route, status, latency, provider, degradations, index version); it holds the question only with `OTEL_CAPTURE_CONTENT=true`.

### 7.4 Dashboards (provisioned from `deploy/grafana/dashboards/`)

1. **Service & SLOs** — request rate, errors, latency percentiles, error-budget remaining and burn rate, dependency health.
2. **RAG pipeline** — stacked per-stage latency, retrieval score distributions, context size, degradations, active index/prompt versions.
3. **LLM providers & cost** — per provider/model: requests, TTFT, tokens/s, errors by type, failovers, circuit state, rate-limiter waits, quota use vs daily cap, cost, GPU (optional).
4. **Quality & drift** — citation validity, refusal rate, judge scores, feedback ratio, drift scores against thresholds, latest offline eval results.

### 7.5 SLOs and alerts

Initial targets, revisited after the baseline load test in M7:

| SLI | Target |
|---|---|
| Availability of `/v1/ask` (non-5xx), 28-day window | 99.5 % |
| End-to-end latency | p95 < 12 s |
| Time to first token | p95 < 3 s |
| Judge faithfulness, rolling 1 h, ≥ 20 samples | mean ≥ 0.80 |
| Citation validity | ≥ 98 % |

| Alert | Condition (summary) | Severity |
|---|---|---|
| `RagAvailabilityFastBurn` | burn rate > 14.4 over 1 h **and** 5 m | page |
| `RagAvailabilitySlowBurn` | burn rate > 6 over 6 h **and** 30 m | ticket |
| `RagLatencyP95High` | p95 above target for 10 m | ticket |
| `LlmTtftHigh` | TTFT p95 above target for 10 m, per provider | ticket |
| `LlmProviderErrors` | error ratio > 10 % for 5 m, per provider | page |
| `LlmCircuitOpen` | circuit open for 2 m | page |
| `LlmRateLimited` | upstream 429 ratio > 5 % for 10 m | ticket |
| `LlmQuotaBurn` | daily request cap (or cost budget, on paid endpoints) projected to run out before the end of the UTC day | ticket |
| `LlmPromptTruncation` | any truncation in 15 m | ticket |
| `RagFaithfulnessDegraded` | rolling judge mean < 0.80 with ≥ 20 samples and the quality gate enabled | ticket |
| `RagCitationValidityLow` | validity < 98 % over 30 m | ticket |
| `RagQueryDrift` | out-of-domain or Spanish share above its calibrated threshold for 15 m, with reports less than 10 m old | ticket |
| `DependencyDown` | `up == 0` for a scraped service, or `rag_dependency_up == 0` for 2 m | page |
| `RagWorkerJobStale` | time since the last success or startup exceeds 3 m for judge, 15 m for drift or 26 h for retention | ticket |

Burn-rate windows follow the multi-window, multi-burn-rate method from the Google SRE Workbook. SLIs are recording rules. Every alert has a `runbook_url` pointing to `docs/runbooks/<alert>.md` and a unit test in `deploy/prometheus/tests/` run with `promtool test rules`. Alertmanager routes page and ticket notifications to local Mailpit. The faithfulness gate defaults to disabled. The current validation has one human-confirmed review and 29 independently reviewed agent labels. The judge passed all four generated answers that this reference rated below 0.8. [Validation](demo-m5.md#review-the-judge)

**Datadog.** Traces and logs reach Datadog by adding the collector's `datadog` exporter; the Datadog Agent can scrape the same OpenMetrics endpoints. This path is documented but not verified (no account).

## 8. Offline evaluation

### 8.1 Golden set (`eval/golden/*.jsonl`, versioned by content hash)

| Suite | Size | Construction | Ground truth |
|---|---|---|---|
| `synthetic` | ~100 | LLM writes a question from a sampled chunk (stratified: 70 % articles, 15 % annexes, 15 % recitals). Kept only if (a) a second prompt confirms the chunk answers it, (b) no 5-gram is copied from the chunk and word Jaccard < 0.4, (c) cosine < 0.92 to every kept question. 20 % spot-checked by hand. | source provision + its article |
| `curated` | ~40 | Realistic compliance questions, including AI Act × GDPR interplay (e.g. special-category data for bias detection: AI Act Art. 10(5) with GDPR Art. 9). Drafted with references, reviewed by hand. | set of relevant provisions |
| `out_of_scope` | ~10 | Questions the corpus cannot answer (other jurisdictions, unrelated topics). | must be declined |
| `es` (optional) | ~20 | Spanish translations of curated items. | as `curated` |

Headline numbers are reported on `curated`; `synthetic` is larger and stable, which makes it the regression gate. A known limitation of `synthetic`: a question may also be answerable by an unlabelled provision (a recital paraphrasing an article), so its recall understates quality.

### 8.2 Metrics (implemented from scratch)

- **Retrieval**, at provision and article granularity: Recall@k (k = 1, 3, 5, 10), MRR@10, nDCG@10. A chunk's nDCG gain is the number of gold labels it covers for the first time, and the ideal DCG is that of the best achievable ordering of corpus chunks, so a perfect ranking scores 1 even when one chunk holds several gold provisions.
- **Answers**:
  - Citation precision (cited provisions that are relevant or judged supporting) and citation recall (relevant provisions cited).
  - Citation validity: markers that point to provided context.
  - Faithfulness (judge, share of supported claims).
  - Refusal accuracy on `out_of_scope` and false-refusal rate on in-scope questions.
  - Latency and cost per answer.

### 8.3 Ablations and tracking

Retrieval metrics are computed for all five retrievers (`bm25`, `dense`, `hybrid`, `hybrid + MiniLM`, `hybrid + bge-m3`), which needs no generation. The `hybrid + bge-m3` ablation has not been run because of its CPU latency. Answer evaluation uses the selected retriever and one generator per run. Use a fixed model ID for an OmniRoute evaluation. Retrieval runs start from `ragwatch eval run` and answer runs from `ragwatch eval answers` (experiment `ragwatch-answers`). Each can log parameters, metrics and per-question JSONL to MLflow. MLflow runs as a Compose service and RAGWatch logs to its REST API over `httpx`. The chosen production configuration and the results table in the README come from these runs.

### 8.4 CI gate

On every pull request, retrieval metrics for the production retriever are computed on `synthetic` + `curated` and compared with `eval/baseline.json`. CI computes them from a committed embeddings cache (`eval/cache`), so the job needs no Ollama, Postgres or GPU. The job fails if article-level Recall@5 drops by more than 2.0 percentage points or MRR@10 by more than 0.02. The baseline changes only through a pull request that edits `baseline.json` and links the MLflow run. Generation evaluation is run manually because it needs the local GPU or free-tier API quota.

## 9. Quality and drift monitoring (online)

- **Deterministic checks, 100 % of requests**: every citation marker maps to a provided block; at least one citation per substantive answer; refusal detection. Results go to metrics and the request row.
- **LLM-as-judge, sampled** (default 20 %): the worker claims pending rows with `FOR NO KEY UPDATE SKIP LOCKED` and writes scores only while it owns the claim. The local Ollama judge (`qwen3:8b` by default) extracts claims and relevance in one call and verifies the claims against the cited blocks in another. A lexical coverage check counts factual sentences omitted by extraction as unsupported. The check can also flag headings or other claimless sentences. Using the same model as the generator can bias the results. The worker scores samples sequentially and counts oldest samples dropped when the queue exceeds its cap. Validate against ~30 hand-labelled answers before using judge scores in alerts.
- **Drift detection, implemented from scratch**, computed every 5 minutes over the last 100 non-synthetic requests with query embeddings and dense scores for the active index (minimum 30). The *reference distribution* is the embeddings of the golden-set questions plus an extended pool of ~1,000 synthetic questions produced by the same pipeline as §8.1 without the manual spot-check. The report is saved only while its reference still matches the active index.
  - *Topic mix*: k-means (k chosen by silhouette) fitted on reference query embeddings; Jensen–Shannon divergence between the window's cluster histogram and the reference histogram.
  - *Out-of-domain rate*: share of queries whose best chunk similarity is below the 5th percentile of in-domain reference queries.
  - *Language mix*: share of Spanish queries from a stopword-ratio classifier.
  - Thresholds come from bootstrapped reference windows and are interpolated to the measured window size. On source-group-held-out windows, mean exceedances across sizes 30–100 were 1.20–2.44 % for topic mix and 0.34–0.51 % for out-of-domain rate. Topic mix is informational until baselined on live traffic. Use the report timestamp to distinguish an old measurement from a recent quiet window.
- **Feedback**: thumbs up/down with optional reason, joined to the request row for analysis.

## 10. Resilience

| Failure | Behaviour | Signal |
|---|---|---|
| Reranker error or timeout | keep fused order | `rag_degraded_total{reason="rerank_skipped"}` |
| Embeddings unavailable | BM25-only retrieval | `reason="dense_skipped"` |
| Primary provider fails (error, timeout, open circuit) | fail over to the secondary provider if enabled and within quota | `llm_failover_total` |
| Gateway rate limit (HTTP 429) | one retry honouring `Retry-After`, then failover if another provider is available | `llm_errors_total{error_type="rate_limit"}`, `LlmRateLimited` |
| Both providers fail, `length` cut-off, or `content_filter` | **extractive answer**: top passages with citations, flagged as not generated | `reason="extractive_fallback"` |
| Gateway daily request cap reached | gateway skipped until the next UTC day | `llm_quota_remaining`, `LlmQuotaBurn` |
| Postgres down | `/readyz` fails; answers continue from the in-memory index with BM25 only and are not logged | `reason="dense_skipped"`, `DependencyDown` |

- **Circuit breaker, per provider**: opens after 5 consecutive failures, half-opens after 30 s with a single probe.
- **SDK retries**: kept low so failover is fast; retries are visible as spans.
- **Quota**: the OmniRoute daily request cap defaults to 2,000. Cost budgets (USD per day) apply to endpoints with a non-zero price in `config/pricing.yaml`.

## 11. Releases

- **Build metadata**: `rag_build_info` and span resource attributes carry `release` (git SHA), `variant`, `index_version`, `prompt_version`, `reranker`.
- **CI** (`.github/workflows/ci.yml`):
  1. `ruff` + unit tests.
  2. Configuration validation: `promtool check config/rules`, `promtool test rules`, `amtool check-config`, `otelcol-contrib validate`, `docker compose config`.
  3. Retrieval gate (§8.4): from the committed embeddings cache (`eval/cache`), with no pgvector or Ollama service containers; the reranker model cache is kept between runs.
  4. End-to-end smoke (`ragwatch smoke`): it needs the full compose stack and Ollama, so it runs locally, not in CI. It asks two questions (one streamed) and sends one feedback, then asserts through the HTTP APIs that Prometheus holds their exemplars, Tempo their traces with every stage span, Loki (through Grafana) their logs, and that Grafana's datasources and dashboards work.
- **Image publishing**: `.github/workflows/release.yml` pushes the image to GHCR on version tags.
- **Canary** (compose profile `canary`):
  - Nginx splits traffic 90/10 between `api` and `api-canary` (`split_clients`); the canary runs a candidate configuration (new prompt version or reranker).
  - The *Canary analysis* dashboard compares both variants on errors, latency, citation validity, judge scores, feedback and cost.
  - Promotion follows a written checklist. Rollback switches Nginx to persistent stable-only routing before the candidate stops. [Release procedure](release.md)

## 12. Load tests and incident drills

- **Drift scenario**: `ragwatch drift scenario` sends a seeded mix of Spanish legal queries
  and unrelated English queries through the local API. The command checks the active index
  and reads a fresh worker report from PostgreSQL. The demo passes when both
  `lang_es_share` and `ood_rate` exceed their window thresholds. The Grafana dashboard
  shows those scores alongside timestamp and window size. [M5 demo](demo-m5.md)
- **Locust scenarios** (`loadtest/`):
  - `steady`: a question mix drawn from the golden set.
  - `spike`.
  - `failover`: primary provider connection cut mid-run. Run it with the local OmniRoute-compatible fixture or a configured backup. Steady and spike runs require Ollama alone. [Load tests and incidents](load-tests.md)
- **Fault injection**, through settings read at startup: added latency per stage (`RAGWATCH_FAULT_STAGE_DELAY_MS`, since M4: a sleep inside the stage's span and timer, for the six stages that `rag_stage_duration_seconds` times; logged at WARNING on startup and listed by `/readyz`), reranker failure, forced provider errors.
- **Drills**, each written up in `docs/incidents/` as a blameless postmortem with timeline, alert, trace, root cause and fix:
  1. Ollama stops, dense retrieval degrades to BM25 and generation fails over to the backup until its quota runs out. [Original NIM drill](incidents/01-ollama-failover.md)
  2. Reranker latency regression shipped to the canary → caught by canary analysis → rolled back.
  3. Spanish-language traffic shift → drift alert → quality impact measured.

## 13. Testing

| Layer | Content |
|---|---|
| Unit | parser, chunker, reference-aware tokenizer, BM25 (hand-computed example), RRF, metrics (known values), k-means, JS divergence and threshold calibration, language classifier, citation mapping and checks, circuit breaker, token-bucket rate limiter, quota guard, cost calculation |
| Contract | Ollama and OpenAI-compatible providers against mocked HTTP responses, including 429 with `Retry-After`, `length` and `content_filter` finish reasons, and prompt truncation. API routes with fake providers. |
| Integration (markers) | `postgres`, `ollama`; `nim` is opt-in because it needs an API key and uses free-tier quota |
| Observability as code | alert rule unit tests, configuration validation, metric-name contract test on `/metrics`, span-name test with an in-memory exporter |
| End to end | `ragwatch smoke` against the local compose stack (§11) |

## 14. Repository layout

```
ragwatch/
├── compose.yaml · Dockerfile · pyproject.toml · .env.example
├── config/                  pricing.yaml, retrieval.yaml, ablations/
├── data/corpus/             pinned XHTML + manifest.json
├── prompts/                 answer/, judge/, synth/
├── eval/                    golden/*.jsonl, cache/ (offline embeddings), baseline.json
├── src/ragwatch/
│   ├── corpus/              fetch, parse, chunk, manifest
│   ├── index/               bm25, embed, store, build
│   ├── retrieval/           fusion, rerank, hybrid
│   ├── generation/          prompts, citations, pricing, limits, router, providers/
│   ├── api/                 app, routes, schemas, static/
│   ├── observability/       metrics, tracing, logging
│   ├── monitoring/          worker, judge, drift, kmeans, langid
│   ├── evaluation/          dataset, synth, metrics, run, gate, cache, tracking, table
│   ├── tracking/            mlflow (REST client)
│   └── cli.py
├── deploy/                  otel-collector/, prometheus/{rules,tests}/, alertmanager/, grafana/, loki/, tempo/, nginx/
├── loadtest/
├── docs/                    design.md, adr/, runbooks/, incidents/
└── tests/                   unit/, contract/, integration/, e2e/
```

## 15. Milestones

Each milestone ends in a state that can be demonstrated on its own.

| | Milestone | Exit criterion |
|---|---|---|
| M0 | Skeleton: repo, tooling, config, Postgres in compose, CI running lint and tests | tests green locally and in CI |
| M1 | Corpus and index: fetch and pin, parse, chunk, BM25, embeddings, pgvector, versioned build and activation | `ragwatch search "..."` returns cited chunks from the active index |
| M2 | RAG API and UI: hybrid retrieval, reranker, both providers with streaming, failover, circuit breaker, budget, degradation | question answered in the UI with each provider; with Ollama stopped, the answer arrives via failover or the extractive fallback |
| M3 | Evaluation: golden set, metrics, ablations in MLflow, baseline, CI gate | ablation table produced; the gate fails on a deliberately broken retriever |
| M4 | Observability: metrics, traces, logs, collector, Prometheus/Tempo/Loki/Grafana, four dashboards, exemplars, e2e smoke | from a latency spike: metric → trace → logs in Grafana |
| M5 | Quality and drift: worker, judge compared with labeled evidence, drift detection, feedback | the `drift` scenario pushes a drift score above its threshold |
| M6 | SLOs and alerting: recording rules, burn-rate alerts, rule tests, Alertmanager → Mailpit, runbooks | every alert has a passing unit test and a runbook |
| M7 | Load tests and drills | three postmortems with screenshots in `docs/incidents/` |
| M8 | Release: canary routing and analysis dashboard, GHCR workflow, README with results, ADRs | README complete; canary comparison captured |

## 16. Risks and mitigations

| Risk | Mitigation |
|---|---|
| EUR-Lex blocks scripted downloads | Cellar content negotiation (verified); sources pinned in the repository |
| Docker images on a nearly full `C:` drive (~5 GB for this stack, 22 GB free) | move the Docker Desktop disk image to `E:` before M4 |
| A single GPU serialises inference; the judge competes with serving | judge sampling, concurrency 1 and capped backlog; interference measured in M7 |
| Gateway model availability, quota and prices depend on the upstream | Ollama as primary, plus a client-side rate limiter and daily cap on the backup. Pin a model ID for repeatable evaluation. |
| Synthetic questions favour the generating model's phrasing | curated suite for headline numbers; lexical-overlap filter; judge validated against hand labels |
| Ollama silently truncates long prompts | explicit `num_ctx`, truncation metric and alert |
| Ollama reuses the prompt prefix cached from the previous request, so the same question can get a slightly different query vector (cosine about 0.9997) and rank slightly differently in serving | offline evaluation and CI read fixed vectors from `eval/cache`; follow-up: measure the effect on serving and find a way to embed queries without prefix reuse |
| Scope | milestones are independently demonstrable; M0–M6 already form a complete story |

## 17. Decisions deferred to measurement

- Reranker and candidate pool: decided in M3: MiniLM int8, 256-token inputs, pool 20, chosen for latency within the 2 s budget; quality against no reranking did not improve, so revisit with recital handling or another reranker.
- Top-k sizes and BM25 parameters: M3 ablations.
- Judge model: agreement with hand labels in M5.
- SLO targets: baseline load test in M7.
