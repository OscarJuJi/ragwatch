# RagLatencyP95High

**Ticket.** The five-minute p95 for `/v1/ask` exceeds 12 seconds for ten minutes. This measures the full HTTP response, including completion of a streamed answer.

## Diagnose

1. Check the recorded p95 and open an exemplar from the detailed latency panel. Compare the trace's embedding, dense search, reranking and generation spans against the corresponding stage series. [Service & SLOs](http://127.0.0.1:3000/d/ragwatch-service) · [RAG pipeline](http://127.0.0.1:3000/d/ragwatch-pipeline)

   ```promql
   histogram_quantile(0.95, sum by (le, stage) (rate(rag_stage_duration_seconds{job="api"}[5m])))
   ```

2. Check resource pressure and whether a latency drill left a fault active. `/readyz` lists configured stage delays under `faults`.

   ```powershell
   docker compose stats --no-stream api
   curl.exe -sS http://127.0.0.1:8100/readyz
   ```

## Recover

Remove an unintended stage delay, restore the slow dependency, or revert the retrieval or generation change implicated by the trace. After applying the change, check that `rag:ask_latency_p95_seconds:rate5m` falls below 12 during ordinary traffic. [LlmTtftHigh](LlmTtftHigh.md)
