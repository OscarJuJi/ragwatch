"""The GHCR workflow publishes version tags only after the repository's CI checks."""

from pathlib import Path

import yaml

WORKFLOWS = Path(__file__).parents[2] / ".github" / "workflows"


def _workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_ghcr_publication_is_tag_triggered_and_gated_on_ci():
    release = _workflow("release.yml")
    ci = _workflow("ci.yml")
    assert release["on"] == {"push": {"tags": ["v*"]}}
    assert "workflow_call" in ci.get("on", ci.get(True, {}))
    jobs = release["jobs"]
    assert jobs["validate"] == {"uses": "./.github/workflows/ci.yml", "needs": "version"}
    assert jobs["publish"]["needs"] == "validate"
    assert "if" not in jobs["publish"]
    assert release["permissions"] == {"contents": "read"}
    assert jobs["publish"]["permissions"] == {"contents": "read", "packages": "write"}


def test_the_same_checked_image_is_tagged_and_published():
    jobs = _workflow("release.yml")["jobs"]
    checkout, build, push = jobs["publish"]["steps"]
    assert checkout["with"]["persist-credentials"] is False
    script = build["run"]
    assert "ghcr.io/${GITHUB_REPOSITORY,,}:${GITHUB_REF_NAME}" in script
    assert "revision=$(git rev-parse HEAD)" in script
    assert "RAGWATCH_RELEASE=${revision}" in script
    assert "org.opencontainers.image.revision=${revision}" in script
    assert "org.opencontainers.image.version=${GITHUB_REF_NAME}" in script
    assert '--network none --entrypoint ragwatch "$image" --help' in script
    assert 'test "$runtime_release" = "$revision"' in script
    assert push["env"] == {
        "GHCR_TOKEN": "${{ secrets.GITHUB_TOKEN }}",
        "IMAGE": "${{ steps.build.outputs.image }}",
    }
    assert "--password-stdin" in push["run"]
    assert 'docker push "$IMAGE"' in push["run"]
    assert 'docker buildx imagetools inspect "$reference"' in push["run"]
