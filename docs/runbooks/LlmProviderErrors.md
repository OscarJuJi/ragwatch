# LlmProviderErrors

**Page.** More than 10% of a provider's generation attempts fail over a five-minute window for five minutes. The attempt ratio counts calls that reached the provider.

## Diagnose

1. Identify the provider and its dominant error type. Use the LLM dashboard to compare error timing with failovers, open circuits and changes in observed model. [LLM providers & cost](http://127.0.0.1:3000/d/ragwatch-llm)

   ```promql
   sum by (provider, model, error_type) (increase(llm_errors_total{job="api"}[5m]))
   ```

2. Check recent API logs and readiness. For Ollama, query its local version endpoint. For OmniRoute, verify the configured base URL, model ID and gateway key. Use the authenticated `/v1/models` endpoint to check which models the key can access. Rate-limit errors use their own runbook. [LlmRateLimited](LlmRateLimited.md)

   ```powershell
   docker compose logs --since 10m --tail 150 api
   curl.exe -sS http://127.0.0.1:8100/readyz
   curl.exe -sS http://127.0.0.1:11434/api/version
   ```

## Recover

Restore the endpoint or revert the model or generation change that triggered the failures. Check whether healthy failover preserved answers, then confirm successful attempts for the affected provider and that its error ratio drops below 10%.
