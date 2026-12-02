# 02 · Canary reranker latency regression

The December 1, 2026 drill introduced an 8 s reranker delay in the candidate.
Both variants served the same questions using Ollama and index
`cd8703cabd64`. Grafana separated stable and candidate latency by scrape job.

## Impact and evidence

| Measurement | Stable | Canary |
|---|---:|---:|
| Median request latency, three matched questions | 3.89 s | 10.83 s |
| Median reranker stage | 463 ms | 8518 ms |
| Responses with valid citation markers | 3 of 3 | 3 of 3 |

All six paired calls returned HTTP 200. The proxy delivered SSE `meta`,
`delta` and `final` events in a separate stable request. In 1200 unforced
health requests, the proxy selected stable 1083 times and canary 117 times
(9.75%). The raw canary trace is available in Tempo.
[Canary trace](http://127.0.0.1:3200/api/traces/eaaf9bc3c75aa757834cc01bc17c81eb)

![Grafana p95 comparison for stable and the delayed canary](02-canary-reranker.png)

## Timeline and recovery

| Time in Guatemala | Event |
|---|---|
| 21:37:23 | Both routes were ready. The candidate reported `rerank=8000`. |
| 21:37:27–21:38:08 | Three paired requests measured the change. |
| 21:38:18 | Grafana captured p95 by variant after the Prometheus scrape. |
| 21:40:49 | Nginx reloaded into stable-only mode. |
| 21:40:52 | A request on port 8102 with a forced canary header received a stable answer after the candidate stopped. |

The delay was confined to the candidate's reranker stage. The comparison
identified the regression and the candidate was rolled back. The post-rollback
request confirmed that stable served through the same proxy endpoint.
[Rollback trace](http://127.0.0.1:3200/api/traces/659eec126bd200a9565c1b541128aa84) · [Release procedure](../release.md)
