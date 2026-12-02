"""Load content-versioned golden questions and check their corpus labels."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ragwatch.corpus.chunk import Chunk


class DatasetError(ValueError):
    """A golden question or its ground truth is invalid."""


# Relevant provisions per row. The exact ideal-DCG search in metrics is exponential in this
# number; the largest row today has 5.
MAX_LABELS = 12


@dataclass(frozen=True)
class GoldenQuestion:
    id: str
    suite: str
    question: str
    relevant_provisions: tuple[str, ...]
    should_refuse: bool
    source_chunk_id: str | None = None


@dataclass(frozen=True)
class GoldenSet:
    version: str
    questions: tuple[GoldenQuestion, ...]
    suites: tuple[str, ...]  # the selected suite names, in hashing order


def _parse_question(row: object, suite: str, location: str) -> GoldenQuestion:
    if not isinstance(row, dict):
        raise DatasetError(f"{location}: expected a JSON object")
    allowed = {"id", "question", "relevant_provisions", "should_refuse", "source_chunk_id"}
    unexpected = set(row) - allowed
    if unexpected:
        raise DatasetError(f"{location}: unexpected fields: {sorted(unexpected)}")
    ident, question = row.get("id"), row.get("question")
    provisions, should_refuse = row.get("relevant_provisions"), row.get("should_refuse")
    source = row.get("source_chunk_id")
    if not isinstance(ident, str) or not ident.strip():
        raise DatasetError(f"{location}: id must be a nonempty string")
    if not isinstance(question, str) or not question.strip():
        raise DatasetError(f"{location}: question must be a nonempty string")
    if (
        not isinstance(provisions, list)
        or any(not isinstance(key, str) or not key.strip() for key in provisions)
        or len(set(provisions)) != len(provisions)
    ):
        raise DatasetError(f"{location}: relevant_provisions must be unique nonempty strings")
    if len(provisions) > MAX_LABELS:
        raise DatasetError(f"{location}: at most {MAX_LABELS} relevant provisions per row")
    if type(should_refuse) is not bool:
        raise DatasetError(f"{location}: should_refuse must be a boolean")
    if suite == "out_of_scope":
        if not should_refuse or provisions:
            raise DatasetError(f"{location}: refusal rows require no relevant provisions")
    elif should_refuse or not provisions:
        raise DatasetError(f"{location}: in-scope rows require relevant provisions")
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise DatasetError(f"{location}: source_chunk_id must be a nonempty string")
    return GoldenQuestion(ident, suite, question, tuple(provisions), should_refuse, source)


def _canonical(row: object) -> bytes:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def load_golden(directory: Path, suites: Iterable[str] | None = None) -> GoldenSet:
    """Read selected JSONL suites, versioned by their canonical content.

    The version is the SHA-256 of, for each selected suite in file-name order, the suite name
    and a NUL byte, then every row as `_canonical(row)` plus a newline, in file order. Line
    endings, a byte-order mark, blank lines, key order, spacing and JSON escapes therefore
    leave it unchanged; any field value, row order or suite selection changes it.
    """
    requested = set(suites) if suites is not None else None
    if requested is not None and (not requested or any(not s or "/" in s for s in requested)):
        raise DatasetError("suite names must be nonempty file stems")
    files = sorted(
        path for path in directory.glob("*.jsonl") if requested is None or path.stem in requested
    )
    found = {path.stem for path in files}
    if requested and (missing := requested - found):
        raise DatasetError(f"missing suites: {sorted(missing)}")
    if not files:
        raise DatasetError(f"no golden JSONL files in {directory}")
    digest = hashlib.sha256()
    questions: list[GoldenQuestion] = []
    seen: set[str] = set()
    for path in files:
        digest.update(path.stem.encode("utf-8") + b"\0")
        # Split on "\n" only: splitlines() would also break rows at U+2028, U+2029 or NEL,
        # which json.dumps(..., ensure_ascii=False) leaves unescaped inside strings. A
        # trailing "\r" is JSON whitespace.
        try:
            lines = path.read_bytes().decode("utf-8-sig").split("\n")
        except UnicodeDecodeError as exc:
            raise DatasetError(f"{path}: not UTF-8: {exc.reason}") from exc
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            location = f"{path}:{number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{location}: invalid JSON: {exc.msg}") from exc
            item = _parse_question(row, path.stem, location)
            if item.id in seen:
                raise DatasetError(f"{location}: duplicate id {item.id!r}")
            seen.add(item.id)
            questions.append(item)
            digest.update(_canonical(row) + b"\n")
    if not questions:
        raise DatasetError("golden set has no questions")
    return GoldenSet(digest.hexdigest(), tuple(questions), tuple(path.stem for path in files))


def validate_labels(dataset: GoldenSet, chunks: Iterable[Chunk]) -> dict[str, str]:
    """Map each provision to its parent article, rejecting unknown or conflicting labels."""
    articles: dict[str, str] = {}
    chunk_provisions: dict[str, set[str]] = {}
    for chunk in chunks:
        chunk_provisions[chunk.id] = set(chunk.provisions)
        for key in chunk.provisions:
            if key in articles and articles[key] != chunk.article:
                raise DatasetError(f"provision {key!r} maps to multiple articles")
            articles[key] = chunk.article
    for item in dataset.questions:
        for key in item.relevant_provisions:
            if key not in articles:
                raise DatasetError(f"{item.id}: unknown provision {key!r}")
        if item.source_chunk_id is not None:
            source = chunk_provisions.get(item.source_chunk_id)
            if source is None:
                raise DatasetError(f"{item.id}: unknown source chunk {item.source_chunk_id!r}")
            if not source.intersection(item.relevant_provisions):
                raise DatasetError(f"{item.id}: source chunk has no relevant provision")
    return articles
