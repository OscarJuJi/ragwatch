# M5 answer quality and query drift

## See a query shift

Start the API, worker, Prometheus and Grafana with a calibrated index active. Verify that
`/readyz` lists Ollama as the only available generator for this run. Keep the embedding
model and index matched to the reference in `eval/drift`.

```bash
docker compose up -d --build --wait api worker prometheus grafana
.venv/Scripts/python -m ragwatch.cli drift scenario --count 40 --spacing 0 --wait 365
```

The scenario alternates 20 Spanish legal questions with 20 unrelated English questions.
The `drift-demo-` request IDs identify the test traffic in the request log and let the rows
enter the monitored window. If the local API requires a bearer key, pass the name of an
environment variable containing it with `--api-key-env`. The command waits for the
asynchronous writes and a later worker report. Both the out-of-domain rate and the Spanish
share must cross their calibrated thresholds for the command to succeed.

Panel 19 shows the shift and its thresholds. Panel 20 shows topic divergence as
an informational measurement. Panels 21–23 show freshness, window size and the outcomes of
recent worker passes. Judge scores and queue activity appear in panels 15–17. [Quality & drift dashboard](http://127.0.0.1:3000/d/ragwatch-quality/)

On December 1, 2026, the API accepted all 40 requests on index `cd8703cabd64`.
Worker report 2 used reference `20c5b2a1300f` and 52 eligible requests, including
39 scenario requests.

| Signal | Score | Threshold |
|---|---:|---:|
| Out-of-domain share | 46.15% | 13.79% |
| Spanish share | 38.46% | 1.93% |
| Topic divergence | 0.039871 | 0.040779 |

## Review the judge

The case set contains 15 Ollama answers to curated legal questions and 15 constructed
challenges. Each case includes the numbered EU AI Act or GDPR blocks the judge sees.
The review page starts with draft labels. Read the answer against its blocks, split
independent factual claims, preserve qualifications and mark whether the text supports
each claim. Rate how well the answer addresses the question. Confirm each case and export
`judge-labels.json`. Predictions are kept out of the review page.

```bash
.venv/Scripts/python eval/judge/validate.py render eval/judge/m5-cases.jsonl --output judge-review.html
.venv/Scripts/python eval/judge/predict.py eval/judge/m5-cases.jsonl --output judge-predictions.jsonl
.venv/Scripts/python eval/judge/validate.py score eval/judge/m5-cases.jsonl judge-labels.json judge-predictions.jsonl --output judge-agreement.json
```

The scorer checks that the review belongs to the same case set. It reports coverage,
absolute score error and agreement for faithfulness at the 0.8 gate, as well as agreement
on the three relevance levels. Inspect the generated and challenge cohorts separately.
The reference preserves one human-confirmed review and uses two independent evidence
reviews for the other 29 cases. Both reviewers agreed on all 30 classifications at the
0.8 faithfulness gate and on 26 relevance labels. Evidence adjudication resolved seven cases
with differences in claim grouping, scope or relevance.
[Reference labels](../eval/judge/m5-reference.json)

The local `qwen3:8b` judge returned scores for all 30 cases. It agreed at the 0.8
faithfulness gate in 24 cases (80%). Agreement was 10 of 15 on generated answers and 14 of
15 on constructed challenges. It passed all four generated answers that the reference
placed below the gate. The automatic faithfulness alert is disabled by default.
[Agreement report](../eval/judge/m5-agreement.json)

```bash
.venv/Scripts/python eval/judge/validate.py score eval/judge/m5-cases.jsonl eval/judge/m5-reference.json eval/judge/m5-predictions.jsonl
```
