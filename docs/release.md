# Local canary and release

## Start a candidate

The stable API remains on port 8100. The opt-in Nginx endpoint on port 8102
starts in stable-only mode. The APIs share the database and index.

```bash
docker compose --profile canary up -d --wait nginx
docker compose --profile canary exec -T nginx sh /etc/nginx/conf.d/set-mode.sh stable
RAGWATCH_CANARY_RELEASE=candidate-001 docker compose --profile canary up -d --no-deps --build --wait api-canary
docker compose --profile canary exec -T nginx sh /etc/nginx/conf.d/set-mode.sh split
curl -fsS -H 'X-Ragwatch-Route: canary' http://127.0.0.1:8102/readyz
```

The candidate health check and the `split` command both require `/readyz` to
succeed. Split mode sends 90% of unforced requests to stable and 10% to canary.
Use the forced-route header on the loopback proxy for paired checks. The response
header `X-Ragwatch-Variant` identifies the selected upstream. Switch to stable
mode before replacing the candidate. A proxy restart also restores stable mode.

Set `RAGWATCH_CANARY_RETRIEVAL_CONFIG` to a candidate retrieval configuration in
the image. Set `RAGWATCH_CANARY_FAULT_STAGE_DELAY_MS` for an incident drill. The
stable API keeps its own release, retrieval and fault settings.
[Canary dashboard](http://127.0.0.1:3000/d/ragwatch-canary)

## Promotion checks

1. Check the candidate build identity in `rag_build_info` and confirm that the
   expected index and prompt versions are active.
2. Pass CI, including the retrieval regression gate. Send the same queries to
   both variants and verify cited answers, `/readyz` and the final SSE event.
3. Compare p95 latency, 5xx responses and citation validity in Grafana. Review
   the per-variant request counts before interpreting rates. Judge and feedback
   panels use the variant of the original answer.
4. Promote the verified build and configuration to stable. Check readiness
   and a cited answer through the stable route before retiring the candidate.

## Deploy and promote a published image

Start the proxy and switch it to stable mode as shown above. Copy the digest
reference from the release workflow summary. Set `RAGWATCH_CANARY_IMAGE` to that
reference and pull it before starting the candidate. Authenticate to GHCR first
if the package is private.

```bash
export RAGWATCH_CANARY_IMAGE='ghcr.io/oscarjuji/ragwatch@sha256:DIGEST'
docker pull "$RAGWATCH_CANARY_IMAGE"
docker compose --profile canary up -d --no-deps --no-build --pull never --wait api-canary
docker compose --profile canary exec -T nginx sh /etc/nginx/conf.d/set-mode.sh split
```

After the promotion checks pass, deploy the same digest to both the stable API
and the worker. Record the previous stable image reference and retrieval
configuration before replacing them. If the candidate used a custom retrieval
config, set `RAGWATCH_RETRIEVAL_CONFIG` to the verified path before recreating
stable.

```bash
docker compose --profile canary exec -T nginx sh /etc/nginx/conf.d/set-mode.sh stable
export RAGWATCH_STABLE_IMAGE="$RAGWATCH_CANARY_IMAGE"
docker compose up -d --no-deps --no-build --pull never --wait api worker
curl --retry 12 --retry-delay 2 --retry-connrefused -fsS http://127.0.0.1:8102/readyz
curl --retry 12 --retry-delay 2 --retry-connrefused -fsS http://127.0.0.1:8101/readyz
```

Keep `RAGWATCH_STABLE_IMAGE` in the deployment environment for future Compose
runs. Verify the same commit SHA in `rag_build_info` and a cited stable response.
For source builds, leave both image variables unset.

## Roll back

```bash
docker compose --profile canary exec -T nginx sh /etc/nginx/conf.d/set-mode.sh stable
curl -fsS -D - -H 'X-Ragwatch-Route: canary' http://127.0.0.1:8102/readyz
docker compose --profile canary stop api-canary
```

The probe should report `X-Ragwatch-Variant: stable`. Let in-flight candidate
streams finish before stopping it. Stable-only routing persists across proxy
restarts. The proxy stays on port 8102.

To roll back after promotion, restore the previous stable image reference and
retrieval config in `RAGWATCH_STABLE_IMAGE` and `RAGWATCH_RETRIEVAL_CONFIG`.
Pull the recorded digest if needed, then rerun the `api worker` deployment
and both readiness probes above. Check the restored revision and a cited
answer through the stable route.

## Publish an image

GitHub Actions runs CI for pushes to `main` and for pull requests. A version tag
such as `v0.1.0` runs the release workflow. After CI passes, the workflow builds
the image with the checked-out revision, runs the image CLI smoke check and
publishes the exact tag to GHCR. It verifies the digest in the registry and
writes the deployable reference to the Actions summary. The image has OCI
source, revision and version labels and reports the same revision at runtime.
[GitHub Actions](https://github.com/OscarJuJi/ragwatch/actions) · [Release workflow](../.github/workflows/release.yml)

## Local verification

On December 1, 2026, 117 of 1200 unforced probes selected the canary (9.75%).
The delayed candidate took 10.83 s median against 3.89 s on stable for three
matched questions. The rollback probe received a stable answer on port 8102
after the candidate stopped. A local versioned image passed the offline CLI
smoke. On December 2, the same image ID ran on the candidate, stable API and
worker without rebuilding. Stable exposed the baked release in `rag_build_info`.
Both services passed readiness after restoring their previous images, and the
final smoke test through port 8102 passed all 17 checks.
[Canary incident](incidents/02-canary-reranker.md)
