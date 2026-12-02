# RagWorkerJobStale

**Ticket.** The worker is reachable, but a periodic job has gone without a successful run for more than three minutes for `judge`, 15 minutes for `drift`, or 26 hours for `retention`. Before the first success, the clock starts when the worker starts.

## Diagnose

1. Identify the stale job and compare its success timestamp with recent runs. The scheduler runs jobs sequentially. A blocked job can delay the others, so the earliest failing or unfinished job matters.

   ```promql
   worker_job_last_success_timestamp_seconds
   ```

   ```promql
   sum by (job, outcome) (increase(worker_job_runs_total[30m]))
   ```

2. Check readiness, worker logs and job traces. For `judge`, check Ollama connectivity, failed results and backlog. For `drift`, check report outcomes and reference compatibility. For `retention`, check for PostgreSQL lock waits around the delete. A drift pass that successfully found too few usable rows can advance its job timestamp while its report timestamp stays old. [Quality & drift](http://127.0.0.1:3000/d/ragwatch-quality)

   ```powershell
   curl.exe -sS http://127.0.0.1:8101/readyz
   docker compose logs --since 30m --tail 200 worker
   ```

## Recover

Restore the dependency, clear the blocking operation through its owner, or correct the worker configuration. If the worker remains blocked after the cause is removed, restart the worker and check that each job succeeds. Verify its success timestamp advances and `up{job="worker"}` stays at 1. [RagQueryDrift](RagQueryDrift.md) · [DependencyDown](DependencyDown.md)
