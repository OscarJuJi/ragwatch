# LlmTtftHigh

**Ticket.** A provider's five-minute TTFT p95 exceeds three seconds for ten minutes. This timer measures from the answering provider call to its first visible answer token.

## Diagnose

1. Find the provider and model in the LLM dashboard. Compare the provider-call p95 with the global request TTFT recording `rag:ask_ttft_p95_seconds:rate5m`. The request timer starts at pipeline entry and can include retrieval, queueing and earlier provider attempts. [LLM providers & cost](http://127.0.0.1:3000/d/ragwatch-llm) · [Service & SLOs](http://127.0.0.1:3000/d/ragwatch-service)

   ```promql
   histogram_quantile(0.95, sum by (le, provider) (rate(llm_time_to_first_token_seconds_bucket{job="api"}[5m])))
   ```

2. For Ollama, check model residency and warm-up in API readiness. Inspect the trace for a cold load, a large context, or a retry before the first visible token.

   ```powershell
   curl.exe -sS http://127.0.0.1:11434/api/ps
   curl.exe -sS http://127.0.0.1:8100/readyz
   ```

## Recover

Restore the expected model or release GPU capacity if the model keeps evicting. For a retrieval or failover delay, correct the stage or provider identified in the trace. Confirm p95 returns below three seconds for the affected provider. [RagLatencyP95High](RagLatencyP95High.md) · [LlmProviderErrors](LlmProviderErrors.md)
