# RagFaithfulnessDegraded

**Ticket when enabled.** The mean faithfulness of scored answers falls below 0.80 over one hour with at least 20 numeric faithfulness samples. The gate `rag:faithfulness_alert_enabled` defaults to 0. The first human review agreed with the judge at the 0.80 cutoff on 10 of 15 generated cases, so the rule stays disabled while validation continues. [M5 judge review](../demo-m5.md)

## Diagnose

1. Confirm the gate and sample count in Prometheus. Each numeric faithfulness score contributes to the count. A scored answer without a numeric faithfulness value has no weight in the mean. [Quality & drift](http://127.0.0.1:3000/d/ragwatch-quality)

   ```promql
   rag:faithfulness_alert_enabled
   ```

   ```promql
   rag:faithfulness_mean:ratio1h
   ```

   ```promql
   sum by (provider, variant) (increase(rag_judge_score_count{job="worker",metric="faithfulness"}[1h]))
   ```

2. Review a small authorized sample of answers against their cited provisions, including qualifiers and article scope. Compare the affected provider and variant with the retrieval release and prompt version. Check worker retries and drops if the sample count also fell.

## Recover

Correct the generation, retrieval or judge regression identified by review. Repeat blind human validation before enabling or re-enabling the recording gate in `deploy/prometheus/rules/quality-gates.yml`. When enabled, confirm new scores meet the target with at least 20 numeric samples. [RagCitationValidityLow](RagCitationValidityLow.md) · [RagWorkerJobStale](RagWorkerJobStale.md)
