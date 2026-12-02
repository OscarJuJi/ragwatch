# RagQueryDrift

**Ticket.** `ood_rate` or `lang_es_share` stays above its calibrated threshold for 15 minutes while the latest report stays fresh. Topic divergence (`js_topic`) is informational until baselined on live traffic. [Quality & drift](http://127.0.0.1:3000/d/ragwatch-quality)

## Diagnose

1. Compare the reported score and threshold, window size and report age. The rule requires a positive timestamp less than ten minutes old. The worker normally scores every five minutes with at least 30 eligible requests on the active index.

   ```promql
   time() - rag_drift_report_timestamp_seconds{job="worker"}
   ```

   ```promql
   sum by (outcome) (increase(rag_drift_passes_total{job="worker"}[30m]))
   ```

2. Check whether the local drift scenario or another deliberate traffic change explains the shift. `ood_rate` measures how often best dense similarity falls below the reference cutoff. `lang_es_share` measures questions with Spanish stopword patterns. Inspect recent worker logs for `no_context` or `reference_unusable` if reports stop arriving. [M5 drift scenario](../demo-m5.md)

   ```powershell
   docker compose logs --since 20m --tail 150 worker
   ```

## Recover

End a completed test replay or address the change in request mix. If the active index or embedding model changed, verify the worker reference matches and rebuild it through the documented calibration flow when needed. Confirm the worker continues producing fresh reports and the signal falls below threshold. [Drift design](../design.md#9-quality-and-drift-monitoring-online) · [RagWorkerJobStale](RagWorkerJobStale.md)
