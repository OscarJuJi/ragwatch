# 0002 · Opt-in canary with a stable rollback route

The Compose stack keeps a stable API on its existing port and adds an opt-in
Nginx proxy for testing a candidate. The proxy starts in stable-only mode.
Enabling the 90/10 split requires a successful candidate readiness check. The
proxy keeps SSE unbuffered. Stable and candidate share the active index while
their release metadata and Prometheus scrape jobs identify the serving variant.

Rollback switches the proxy to stable-only mode, including requests that
explicitly ask for the candidate. The proxy reloads before the candidate stops
and defaults to stable after a restart. This keeps the proxy endpoint available
during rollback.

Platform-level metrics use the scrape job. Feedback and judge metrics use the
persisted variant of the original answer so either upstream can receive later
feedback. The tag workflow publishes only after the shared CI checks pass.
[Release procedure](../release.md)
