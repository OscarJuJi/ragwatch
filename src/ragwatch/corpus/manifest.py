"""Manifest of pinned corpus files: what was fetched, from where, and its SHA-256."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

MANIFEST_NAME = "manifest.json"


class CorpusIntegrityError(RuntimeError):
    """A pinned file is missing or does not match the manifest."""


@dataclass(frozen=True)
class ManifestEntry:
    slug: str
    celex: str
    file: str
    sha256: str
    bytes: int
    source_url: str
    resolved_url: str
    retrieved_at: str


@dataclass(frozen=True)
class Manifest:
    entries: tuple[ManifestEntry, ...]

    def sha(self) -> str:
        """Content fingerprint: depends on the file hashes only, not on retrieval dates."""
        pairs = sorted((entry.slug, entry.sha256) for entry in self.entries)
        return hashlib.sha256(json.dumps(pairs).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_manifest(corpus_dir: Path, manifest: Manifest) -> None:
    payload = {"entries": [asdict(entry) for entry in manifest.entries]}
    text = json.dumps(payload, indent=2) + "\n"
    (corpus_dir / MANIFEST_NAME).write_text(text, encoding="utf-8", newline="\n")


def load_manifest(corpus_dir: Path) -> Manifest:
    path = corpus_dir / MANIFEST_NAME
    if not path.exists():
        raise CorpusIntegrityError(f"{path} not found; run `ragwatch corpus fetch`")
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        return Manifest(tuple(ManifestEntry(**entry) for entry in payload["entries"]))
    except (KeyError, TypeError) as exc:  # no "entries", or an entry with missing or extra fields
        raise CorpusIntegrityError(f"{path} is malformed: {exc!r}") from exc


def verify_manifest(corpus_dir: Path, manifest: Manifest) -> None:
    for entry in manifest.entries:
        path = corpus_dir / entry.file
        if not path.exists():
            raise CorpusIntegrityError(f"{path} is missing")
        actual = sha256_bytes(path.read_bytes())
        if actual != entry.sha256:
            raise CorpusIntegrityError(
                f"{path}: sha256 {actual[:12]} does not match the manifest ({entry.sha256[:12]})"
            )
