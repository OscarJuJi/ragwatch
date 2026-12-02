# Workstation load tests

The local API used Ollama `qwen3:8b`, the active index `cd8703cabd64` and the
CPU int8 MiniLM reranker. Locust selected questions from the golden set, paced
each user at six seconds and used synthetic request IDs so the runs stayed out
of judge sampling and drift windows. The latency below is client-side
end-to-end time for an HTTP response.

| Scenario phase | Active interval | Users | Responses | p95 | HTTP 5xx |
|---|---:|---:|---:|---:|---:|
| Steady | 60 s | 1 | 11 | 5.62 s | 0 |
| Before spike | 25 s | 1 | 5 | 5.02 s | 0 |
| Spike | 25 s | 3 | 8 | 12.24 s | 0 |
| After spike | 25 s | 1 | 4 | 9.48 s | 0 |
| Full spike run | 75 s | 1 → 3 → 1 | 17 | 12.24 s | 0 |

All 28 responses were HTTP 200, with zero transport or response-format errors.
The three-user phase crossed the provisional 12 s p95 target. Its eight
responses give a nearest-rank p95 equal to the highest observation.

## Reproduce on Windows

```powershell
.venv/Scripts/python.exe -m pip install --target .cache/loadtest/deps -r loadtest/requirements.txt
$env:PYTHONPATH = (Resolve-Path '.cache/loadtest/deps').Path
.venv/Scripts/python.exe -m loadtest.run steady --target http://127.0.0.1:8100 --duration 60 --output .cache/loadtest/steady.json
.venv/Scripts/python.exe -m loadtest.run spike --target http://127.0.0.1:8100 --duration 75 --output .cache/loadtest/spike.json
```

The scenarios expect the stable API to use only Ollama. An authenticated
local API can read its bearer from an environment variable named with
`--api-key-env`. The runner writes provider and variant counts, phase results
and example trace IDs to JSON.

## Reproduce the isolated outage

Use both Compose files to start the canary with a local Ollama forwarder and an
OmniRoute-compatible fixture. The fixture authenticates `/v1/models` and chat,
returns HTTP 429 on the first generation attempt, then streams text and token
usage. The drill needs no real gateway key.

```bash
docker compose --profile canary up -d --wait nginx
docker compose --profile canary exec -T nginx sh /etc/nginx/conf.d/set-mode.sh stable
docker compose --profile canary -f compose.yaml -f loadtest/failover.compose.yaml up -d --no-deps drill-ollama drill-omniroute
docker compose --profile canary -f compose.yaml -f loadtest/failover.compose.yaml up -d --no-deps --build --wait api-canary
docker compose --profile canary exec -T nginx sh /etc/nginx/conf.d/set-mode.sh split
.venv/Scripts/python -m loadtest.run failover --target http://127.0.0.1:8102 --variant canary --duration 75 --output .cache/loadtest/failover.json
```

At the printed cue, stop the candidate's Ollama forwarder from another shell.

```bash
docker compose --profile canary -f compose.yaml -f loadtest/failover.compose.yaml stop drill-ollama
```

Check for `failover_observed: true` and answers from `omniroute` during the outage.
The fixture logs the 429 and subsequent successes. Check the provider's token
and quota metrics in the LLM dashboard.

After the run, switch the proxy back to stable and remove the test containers.

```bash
docker compose --profile canary exec -T nginx sh /etc/nginx/conf.d/set-mode.sh stable
docker compose --profile canary -f compose.yaml -f loadtest/failover.compose.yaml stop api-canary drill-ollama drill-omniroute
docker compose --profile canary -f compose.yaml -f loadtest/failover.compose.yaml rm -f api-canary drill-ollama drill-omniroute
```

## Incident evidence

- [Ollama outage and fallback](incidents/01-ollama-failover.md)
- [Canary reranker regression](incidents/02-canary-reranker.md)
- [Query drift detection](incidents/03-query-drift.md)
