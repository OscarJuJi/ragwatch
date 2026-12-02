# Spanish-language and out-of-domain query shift

On December 1, 2026, a local drill replayed 20 Spanish legal questions and 20 unrelated English questions. Both aggregate drift signals crossed their calibrated thresholds. Prometheus fired a `RagQueryDrift` ticket for each method, and Mailpit received them in one message. At the end of the observation, both tickets were still firing while the worker continued to score the same request window. All times below are in America/Guatemala (UTC−06:00).

![Grafana panel 19 shows Spanish and out-of-domain query shares above their dashed thresholds after the replay](03-query-drift.png)

Grafana rendered the Quality & drift panel from 19:48 to 21:32:30. The plot begins with the first scored window, and the gap around 20:45 coincides with the worker restart. [Quality & drift dashboard](http://127.0.0.1:3000/d/ragwatch-quality)

## Timeline

| Local time | Observation |
|---|---|
| 19:51:52–19:53:16 | Postgres recorded 15 English legal queries before the replay. Thirteen qualified for the drift window. |
| 19:53:59–19:57:37 | Postgres recorded all 40 replay requests. Thirty-nine qualified for the window. |
| 19:55:24 | Worker report 1 had 30 requests. Both monitored scores reached 30.00%. The out-of-domain threshold was 16.67% and the Spanish threshold was 3.33%. |
| 20:00:24 | Report 2 measured the complete eligible window of 52 requests against reference `20c5b2a1300f` on index `cd8703cabd64`. |
| 20:42:26 | Prometheus loaded its configuration. Both alert instances appeared as pending in the 20:43:00 sample. |
| 20:45:19–20:45:32 | The worker restarted and wrote report 11 with the same scores. Prometheus started a new 15-minute hold for both methods at 20:45:32. |
| 21:00:45–21:00:47 | The first firing samples appeared at 21:00:45 in the 15-second Prometheus history. Mailpit received `[FIRING:2] RagQueryDrift ticket (worker:8001 worker)` at 21:00:47. |
| 21:30:21–21:32:43 | Report 20 still measured the same 52 requests. Both tickets remained firing. By 21:32:43, no additional active-index request had qualified for the window since the replay ended. |

| Signal in reports 2 and 20 | Score | Threshold |
|---|---:|---:|
| Out-of-domain share | 46.15% (24 of 52) | 13.79% |
| Spanish share | 38.46% (20 of 52) | 1.93% |
| Topic divergence | 0.039871 | 0.040779 |

## Answer outcomes

| Cohort | Requests | Eligible | Refusals | With citations | Valid among cited |
|---|---:|---:|---:|---:|---:|
| English legal baseline | 15 | 13 | 0 | 15 | 15 of 15 |
| Spanish legal replay | 20 | 20 | 0 | 19 | 19 of 19 |
| Unrelated English replay | 20 | 19 | 20 | 0 | — |

The unrelated English questions were all refused. One used the no-context path after dense retrieval was skipped. All 20 Spanish legal answers were generated, and one had no citation. Validity checks only verify that citation markers map to supplied blocks. These counts measure citation presence, marker validity and refusal behavior. [Citation checks](../../src/ragwatch/generation/citations.py)

The 19 eligible unrelated English questions all fell below the reference similarity cutoff. Five Spanish legal questions also fell below it. All 13 eligible baseline questions stayed above it. The two signals reflect the deliberate change in query language and subject mix. Topic divergence is displayed separately as an informational measure. [M5 replay](../demo-m5.md)

## Recovery and follow-up

The traffic generator stopped at the end of the replay. The worker scores up to the last 100 eligible requests for the active index, with a minimum of 30. Membership depends on request order. With no new eligible requests, each five-minute pass scored the same 52 rows and renewed the report timestamp. The rule requires a report less than ten minutes old, so it can continue firing after the traffic source stops.

Recovery was pending at 21:32. To verify it when ordinary traffic resumes, check that new requests replace the replay rows and that fresh reports for both signals remain below threshold. Use the request window and the report age together when investigating a flat score. [Drift runbook](../runbooks/RagQueryDrift.md)

## Evidence

- Postgres request and drift-report aggregates. The replay cohort uses `drift-demo-` IDs. The Spanish half starts with the inverted question mark, selected with `question LIKE chr(191) || '%'`. The query used a read-only transaction.
- Worker trace `d29659469fb071add5f6a6b0359cd124` corresponds to report 11. Its `job drift` span has outcome `scored`, window size 52 and job outcome `success`. [Trace via Grafana](http://127.0.0.1:3000/api/datasources/proxy/uid/tempo/api/v2/traces/d29659469fb071add5f6a6b0359cd124)
- Prometheus state history from `ALERTS{alertname="RagQueryDrift"}` at 15-second resolution, worker startup and report logs, and the grouped Mailpit ticket. [Prometheus alerts](http://127.0.0.1:9090/alerts) · [Mailpit](http://127.0.0.1:8026/)
