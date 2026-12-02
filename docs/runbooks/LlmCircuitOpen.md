# LlmCircuitOpen

**Page.** A provider's circuit remains open for two minutes. State 2 is open, 1 is half-open, and 0 is closed. The API can continue via the configured secondary provider or extractive fallback.

## Diagnose

1. Check the affected provider's circuit and locally skipped attempts. Correlate the first open sample with the provider errors and latest release. [LLM providers & cost](http://127.0.0.1:3000/d/ragwatch-llm) · [LlmProviderErrors](LlmProviderErrors.md)

   ```promql
   llm_circuit_state{job="api"}
   ```

   ```promql
   sum by (provider) (increase(llm_skipped_total{job="api",reason="circuit_open"}[5m]))
   ```

2. Check the provider endpoint and API `/readyz`. A provider in half-open can admit one probe after the 30-second cooldown. Failed probes reopen its circuit.

## Recover

Restore the provider and let an ordinary request exercise the next half-open probe. Confirm state 0 and successful provider attempts. Use the failover and fallback metrics to confirm how requests were served during the incident.
