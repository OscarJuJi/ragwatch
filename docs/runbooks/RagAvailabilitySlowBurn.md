# RagAvailabilitySlowBurn

**Ticket.** `/v1/ask` 5xx responses consume more than six times the 99.5% availability budget across both the six-hour and 30-minute windows. This rate corresponds to more than 3% 5xx responses.

## Diagnose

1. Compare the 30-minute and six-hour burn rates with the 28-day budget. Check whether the errors recur on a particular instance or started with a release. [Service & SLOs](http://127.0.0.1:3000/d/ragwatch-service)

   ```promql
   sum by (instance, status) (increase(http_requests_total{job="api",route="/v1/ask",method="POST",status=~"5.."}[30m]))
   ```

2. Query `rag_build_info{job="api"}` and compare release, index and prompt versions against the first cluster of errors. Inspect the corresponding API logs and traces. If both fast-burn windows are also above their threshold, use the page runbook. [RagAvailabilityFastBurn](RagAvailabilityFastBurn.md)

## Recover

Correct the recurring cause or revert the implicated change. Check ordinary asks and the 30-minute burn rate after recovery. The six-hour series and 28-day budget retain earlier failures until they age out.
