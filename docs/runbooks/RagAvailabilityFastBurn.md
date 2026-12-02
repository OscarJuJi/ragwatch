# RagAvailabilityFastBurn

**Page.** `/v1/ask` 5xx responses consume more than 14.4 times the 99.5% availability budget in both the one-hour and five-minute windows. This rate corresponds to more than 7.2% 5xx responses.

## Diagnose

1. Open the Service & SLOs dashboard and confirm both burn-rate series rose. In Prometheus, group recent failures by API instance and status. [Service & SLOs](http://127.0.0.1:3000/d/ragwatch-service)

   ```promql
   sum by (instance, status) (increase(http_requests_total{job="api",route="/v1/ask",method="POST",status=~"5.."}[5m]))
   ```

2. Check API health, readiness and recent errors. Readiness reports database, index, provider and model warm-up status. Use the request ID or trace ID from the access log to locate the failing request.

   ```powershell
   curl.exe -sS http://127.0.0.1:8100/healthz
   curl.exe -sS http://127.0.0.1:8100/readyz
   docker compose logs --since 10m --tail 150 api
   ```

## Recover

Restore the failed dependency or revert the build or configuration that introduced the 5xx responses. Recreate the API if a restored setting takes effect only at startup. Confirm ordinary asks succeed and watch `rag:ask_error_budget_burn:rate5m` drop while the one-hour series catches up. [DependencyDown](DependencyDown.md) · [RagAvailabilitySlowBurn](RagAvailabilitySlowBurn.md)
