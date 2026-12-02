"""Download the acts from the Publications Office Cellar repository and pin them.

EUR-Lex answers scripted requests with a bot challenge; Cellar serves the same Official
Journal manifestations through content negotiation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import httpx

from ragwatch.corpus.acts import ACTS, Act
from ragwatch.corpus.manifest import Manifest, ManifestEntry, sha256_bytes, write_manifest

CELLAR_URL = "http://publications.europa.eu/resource/celex/{celex}"
_HEADERS = {"Accept": "application/xhtml+xml", "Accept-Language": "eng"}


class FetchError(RuntimeError):
    """Cellar did not return the expected XHTML manifestation."""


def fetch_act(client: httpx.Client, act: Act) -> tuple[bytes, str, str]:
    """Return (content, source URL, resolved manifestation URL) for one act."""
    source = CELLAR_URL.format(celex=act.celex)
    response = client.get(source, headers=_HEADERS, follow_redirects=True, timeout=120.0)
    if response.status_code != 200:
        raise FetchError(f"{act.celex}: HTTP {response.status_code} from {response.url}")
    content_type = response.headers.get("content-type", "")
    if "application/xhtml+xml" not in content_type:
        raise FetchError(f"{act.celex}: unexpected content type {content_type!r}")
    return response.content, source, str(response.url)


def pin_corpus(
    corpus_dir: Path,
    client: httpx.Client,
    acts: Sequence[Act] = ACTS,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Manifest:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    entries: list[ManifestEntry] = []
    for act in acts:
        content, source, resolved = fetch_act(client, act)
        file_name = f"{act.slug}.xhtml"
        (corpus_dir / file_name).write_bytes(content)
        entries.append(
            ManifestEntry(
                slug=act.slug,
                celex=act.celex,
                file=file_name,
                sha256=sha256_bytes(content),
                bytes=len(content),
                source_url=source,
                resolved_url=resolved,
                retrieved_at=now().isoformat(timespec="seconds"),
            )
        )
    manifest = Manifest(tuple(entries))
    write_manifest(corpus_dir, manifest)
    return manifest
