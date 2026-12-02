# LlmQuotaBurn

**Ticket.** Recent use projects that a provider's request or cost budget will be exhausted before the next UTC midnight, or the budget is already exhausted. The projection uses the last hour's usage for each API instance.

## Diagnose

1. Check remaining requests and current traffic on the affected instance. Inspect remaining cost if the provider has a daily cost cap. The default OmniRoute request cap is 2,000 per UTC day. [LLM providers & cost](http://127.0.0.1:3000/d/ragwatch-llm)

   ```promql
   llm_quota_remaining{job="api"}
   ```

   ```promql
   llm_quota_remaining_cost_usd{job="api"}
   ```

2. Check whether an Ollama failure shifted load to the backup and whether retries increased usage. Compare `RAGWATCH_OMNIROUTE_DAILY_REQUESTS` and `RAGWATCH_OMNIROUTE_DAILY_COST_USD` with the model's pricing entry and the gateway's upstream limits. Use the corresponding `RAGWATCH_NIM_*` settings for a legacy NIM deployment. [LlmCircuitOpen](LlmCircuitOpen.md) · [Pricing configuration](../../config/pricing.yaml)

## Recover

Restore the primary provider, reduce optional remote traffic, or let the configured daily budget reset at midnight UTC. Confirm the projected use fits the remainder and `llm_skipped_total{reason="quota"}` stops increasing. The app's gauges reflect its own process-local quota guard.
