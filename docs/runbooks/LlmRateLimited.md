# LlmRateLimited

**Ticket.** Upstream HTTP 429 responses exceed 5% of a provider's attempts over five minutes for ten minutes. Client-side limiter timeouts appear in `llm_skipped_total{reason="rate_limit"}`.

## Diagnose

1. Compare upstream rejections by provider with actual attempts and locally skipped attempts. Inspect the rate-limiter waits and failovers over the same interval. [LLM providers & cost](http://127.0.0.1:3000/d/ragwatch-llm)

   ```promql
   sum by (provider) (rate(llm_errors_total{job="api",error_type="rate_limit"}[5m]))
   ```

   ```promql
   sum by (provider) (rate(llm_requests_total{job="api",status=~"ok|error"}[5m]))
   ```

2. Compare `RAGWATCH_OMNIROUTE_RPM` and the request mix with traffic from other clients sharing the gateway and upstream account. Use `RAGWATCH_NIM_RPM` for a legacy NIM deployment. Each provider retry is a separate attempt.

## Recover

Pace requests or send eligible traffic to the healthy local model. Align the client cap with the allotted upstream share, then verify the upstream 429 ratio stays under 5% and locally skipped requests do not rise. [LlmQuotaBurn](LlmQuotaBurn.md)
