# DependencyDown

**Page.** Prometheus cannot scrape a target, or the API probe cannot reach a dependency, for at least two minutes. Use the alert labels to identify the failing check.

## Diagnose

1. Inspect Prometheus targets and the API probe separately. A scrape can be healthy while the service reports a failing dependency. [Prometheus targets](http://127.0.0.1:9090/targets) · [Service & SLOs](http://127.0.0.1:3000/d/ragwatch-service)

   ```promql
   up == 0
   ```

   ```promql
   rag_dependency_up{job="api"} == 0
   ```

2. Check the affected Compose service and API readiness. Ollama runs on the host. Test its local API if the `ollama` probe fails. A PostgreSQL outage can leave the API serving degraded BM25 results while readiness is down.

   ```powershell
   docker compose ps
   curl.exe -sS http://127.0.0.1:8100/readyz
   curl.exe -sS http://127.0.0.1:11434/api/version
   ```

## Recover

Restore the named target or dependency. If a Compose service was stopped, start that service after its underlying issue is resolved. Confirm its `up` or `rag_dependency_up` series returns to 1 and API readiness recovers when the dependency affects serving. [RagAvailabilityFastBurn](RagAvailabilityFastBurn.md)
