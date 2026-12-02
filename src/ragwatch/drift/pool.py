"""Resumable generation of the synthetic reference pool for drift detection (design §9).

The drift reference is the golden questions plus ~1,000 synthetic questions written by the
§8.1 pipeline without its manual spot-check: `OllamaQuestionWriter` writes a question from a
chunk and a second prompt checks that the chunk answers it; `lexical_check` rejects malformed
output, article/annex/recital numbers, copied 5-grams and word Jaccard >= 0.4; and a question
is kept only if its cosine to every kept question is below 0.92. One filter is new: the same
0.92 cosine against every golden question (`golden_duplicate`).

The corpus is too small for 1,000 questions at one per chunk, so two choices differ from the
golden suite:
- Every chunk is a candidate except Annexes I and X, which mostly list other laws. This
  includes chunks with several provisions, which are labelled with all of them. The golden
  suite takes one-provision chunks only, for exact labels, but drift uses the questions, not
  their labels.
- A chunk is visited up to `max_visits` times, each round over a stratum's chunks in a fresh
  seeded order. A visit lists every question already written for the chunk, kept or rejected
  (and its golden synthetic question), and asks about another point. The writer runs at
  temperature 0, so the list is what makes a revisit differ, and the run stays deterministic.

Strata: each batch has the 70/15/15 article/annex/recital quotas of §8.1. The annex and recital
quotas are filled first. A stratum that runs out of visits passes its shortfall to the article
stratum, which has by far the most chunks, and a batch whose article quota cannot be filled
fails without writing anything. The pool of the saved reference is therefore 72 / 13 / 15 per
cent, not 70 / 15 / 15: 720 article, 130 annex and 150 recital questions. The annex stratum
has 69 candidate chunks and all 69 reached the 8-visit cap, so batches 9 and 10 fell short by
5 and 15 annex questions (20 in all, `totals.shortfall` of `reference_pool_stats.json`), which
went to the article stratum by design. The 130 annex questions come from 55 chunks.

Resumability: a batch is committed by rewriting three files, each through a temporary file and
`os.replace`, so a reader sees either the old or the new file. The attempts log (every attempt,
with its rejection reason) is written first, then the statistics, then the pool, which is the
commit point. On restart, the complete batches of the pool are kept and the log and statistics
entries of later batches are dropped. Generation resumes with the next batch from the same
stream positions and questions to avoid, so an interrupted run produces the same pool as an
uninterrupted one, up to model nondeterminism. Kept questions are embedded again on restart,
and Ollama vectors depend slightly on the previous request (cosine about 0.9997), which can
only matter for a pair within 1e-3 of the 0.92 limit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

from ragwatch.corpus.chunk import Chunk
from ragwatch.evaluation.dataset import GoldenQuestion
from ragwatch.evaluation.synth import _REFERENCE_ANNEXES, SynthesisError, _quotas, lexical_check
from ragwatch.index.embed import Embedder

log = logging.getLogger(__name__)

POOL_FILE = "reference_pool.jsonl"
ATTEMPTS_FILE = "reference_pool_attempts.jsonl"
STATS_FILE = "reference_pool_stats.json"
DEFAULT_SEED = 20261012  # the golden synthetic suite was generated with seed 20260930
DUPLICATE_COSINE = 0.92  # §8.1: a kept question has cosine below this to every other one
STRATA = ("article", "annex", "recital")
_FILL_ORDER = ("annex", "recital", "article")  # the scarce strata first
_ID = "pool-{:04d}"
_ROW_FIELDS = {"id", "question", "relevant_provisions", "should_refuse", "source_chunk_id"}
_ATTEMPT_FIELDS = {"batch", "kind", "visit", "chunk_id", "question", "reason", "id", "seconds"}
_RESUME_FIELDS = ("seed", "batch_size", "max_visits")
MAX_FAILED_REPLIES = 5  # in a row: the model is unreachable, not the chunks at fault


class PoolError(RuntimeError):
    """The pool cannot be generated or resumed: inconsistent files, other settings, or an
    article stratum without enough candidates."""


class PoolWriter(Protocol):
    """Both methods raise SynthesisError for an incomplete or failed model reply."""

    def generate(self, chunk: Chunk, avoid: Sequence[str] = ()) -> str: ...

    def verify(self, chunk: Chunk, question: str) -> bool: ...


@dataclass(frozen=True)
class PoolConfig:
    count: int = 1000
    batch_size: int = 100
    seed: int = DEFAULT_SEED
    max_visits: int = 8

    def __post_init__(self) -> None:
        for name in ("count", "batch_size", "max_visits"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class PoolResult:
    rows: list[dict]  # every pool question, in id order
    batches: list[dict]  # the statistics of every committed batch
    generated_batches: int  # batches generated by this call


@dataclass(frozen=True)
class FinishedPool:
    """A pool that holds every question it was asked for."""

    rows: list[dict]  # in id order
    sha256: str  # of the pool file, byte for byte: the version of the pool
    seed: int
    count: int
    provenance: dict  # the models that wrote and embedded it


@dataclass
class _State:
    rows: list[dict]
    attempts: list[dict]
    batches: list[dict]


def atomic_write_text(path: Path, text: str) -> None:
    """Replace `path` with `text` (UTF-8, LF) in one step: a reader sees the old or the new
    content, never part of it."""
    partial = path.with_name(path.name + ".part")
    with partial.open("w", encoding="utf-8", newline="\n") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


def _jsonl(rows: Sequence[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PoolError(f"{path}:{number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise PoolError(f"{path}:{number}: expected a JSON object")
        rows.append(row)
    return rows


def load_pool_rows(path: Path) -> list[dict]:
    """The pool's question rows in file order; a missing file is an empty pool."""
    if not path.exists():
        return []
    rows = _read_jsonl(path)
    for number, row in enumerate(rows, start=1):
        if set(row) != _ROW_FIELDS or not isinstance(row["question"], str):
            raise PoolError(f"{path}: row {number} is not a pool question")
    return rows


def load_finished_pool(directory: Path) -> FinishedPool:
    """The pool in `directory`, if it holds all the questions its statistics ask for.

    A reference built from a pool that stopped between batches would be valid but short, and
    its thresholds would differ from those of the pool the run was meant to produce. A missing,
    short or inconsistent pool raises PoolError, naming the command that finishes it.
    """
    pool_path = directory / POOL_FILE
    stats_path = directory / STATS_FILE
    rows = load_pool_rows(pool_path)
    if not rows:
        raise PoolError(f"{pool_path} is missing or empty; generate it with: ragwatch drift pool")
    stats = _read_stats(stats_path)
    if stats is None:
        raise PoolError(f"{stats_path} is missing, so {pool_path} cannot be checked")
    count, seed = stats["config"].get("count"), stats["config"].get("seed")
    if not isinstance(count, int) or not isinstance(seed, int):
        raise PoolError(f"{stats_path}: the count and the seed must be integers")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise PoolError(f"{pool_path} repeats an id")
    if ids != [_ID.format(i) for i in range(1, len(rows) + 1)]:
        raise PoolError(f"{pool_path}: ids must run from {_ID.format(1)} onwards, in order")
    if len(rows) != count:
        raise PoolError(
            f"{pool_path} holds {len(rows)} of the {count} questions it was started for; "
            "finish it with: ragwatch drift pool"
        )
    return FinishedPool(
        rows=rows,
        sha256=hashlib.sha256(pool_path.read_bytes()).hexdigest(),
        seed=seed,
        count=count,
        provenance=dict(stats.get("provenance") or {}),
    )


def pool_candidates(chunks: Sequence[Chunk]) -> dict[str, list[Chunk]]:
    """The chunks a pool question can come from, per stratum in id order: every chunk except
    Annexes I and X, which mostly list other laws (as for the golden suite)."""
    return {
        kind: sorted(
            (c for c in chunks if c.kind == kind and c.article not in _REFERENCE_ANNEXES),
            key=lambda chunk: chunk.id,
        )
        for kind in STRATA
    }


class _Stream:
    """The visits of one stratum: up to `max_visits` rounds over its chunks, each round in a
    fresh order drawn from the seed."""

    def __init__(self, chunks: Sequence[Chunk], kind: str, seed: int, max_visits: int):
        self._chunks = list(chunks)
        self._kind = kind
        self._seed = seed
        self._max_visits = max_visits
        self._orders: dict[int, list[Chunk]] = {}
        self.position = 0

    def _order(self, visit: int) -> list[Chunk]:
        if visit not in self._orders:
            order = list(self._chunks)
            random.Random(f"{self._seed}:{self._kind}:{visit}").shuffle(order)
            self._orders[visit] = order
        return self._orders[visit]

    def next(self) -> tuple[Chunk, int] | None:
        """The next chunk and its visit number, or None when every chunk had all its visits."""
        if not self._chunks:
            return None
        visit, index = divmod(self.position, len(self._chunks))
        if visit >= self._max_visits:
            return None
        self.position += 1
        return self._order(visit)[index], visit


class _Vectors:
    """Unit vectors of kept questions, for the duplicate filters."""

    def __init__(self, vectors: Sequence[np.ndarray] = ()):
        self._matrix = (
            np.vstack([np.asarray(v, dtype=np.float32) for v in vectors]) if vectors else None
        )

    def max_cosine(self, vector: np.ndarray) -> float:
        if self._matrix is None:
            return -1.0
        return float(np.max(self._matrix @ vector))

    def extend(self, vectors: Sequence[np.ndarray]) -> None:
        if vectors:
            new = np.vstack([np.asarray(v, dtype=np.float32) for v in vectors])
            self._matrix = new if self._matrix is None else np.vstack([self._matrix, new])


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _ordered(counts: Counter[str]) -> dict[str, int]:
    return {kind: counts[kind] for kind in STRATA}


def _read_stats(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        stats = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PoolError(f"{path}: invalid JSON: {exc.msg}") from exc
    if (
        not isinstance(stats, dict)
        or not isinstance(stats.get("config"), dict)
        or not isinstance(stats.get("batches"), list)
    ):
        raise PoolError(f"{path}: not pool statistics")
    return stats


def _check_settings(stats: dict, config: PoolConfig, provenance: dict, pool_path: Path) -> None:
    """A pool resumes only with the seed, batch size, visits and models it was started with;
    the count may change."""
    before = {name: stats["config"].get(name) for name in _RESUME_FIELDS}
    now = {name: getattr(config, name) for name in _RESUME_FIELDS}
    recorded = stats.get("provenance") or {}
    for name in sorted(set(recorded) | set(provenance)):
        before[name], now[name] = recorded.get(name), provenance.get(name)
    for name, value in before.items():
        if value != now[name]:
            raise PoolError(
                f"{pool_path} was generated with {name}={value!r}, not {now[name]!r}; resume "
                "it with the same settings, or write a new pool to another directory"
            )


def _load_state(directory: Path, config: PoolConfig, provenance: dict) -> _State:
    """The committed batches; the entries of a commit that did not reach the pool are dropped."""
    pool_path = directory / POOL_FILE
    rows = load_pool_rows(pool_path)
    if [row["id"] for row in rows] != [_ID.format(i) for i in range(1, len(rows) + 1)]:
        raise PoolError(f"{pool_path}: ids must run from {_ID.format(1)} onwards, in order")
    if not rows:
        return _State([], [], [])  # leftovers of an interrupted first commit are overwritten
    stats = _read_stats(directory / STATS_FILE)
    if stats is None:
        raise PoolError(f"{directory / STATS_FILE} is missing, so {pool_path} cannot be resumed")
    _check_settings(stats, config, provenance, pool_path)
    if len(rows) > config.count:
        raise PoolError(
            f"{pool_path} already holds {len(rows)} questions, more than {config.count}"
        )
    batches: list[dict] = []
    covered = 0
    for entry in stats["batches"]:
        try:
            start, end = (int(ident.removeprefix("pool-")) for ident in entry["ids"])
            number = entry["batch"]
        except (KeyError, TypeError, ValueError) as exc:
            raise PoolError(f"{directory / STATS_FILE}: malformed batch entry") from exc
        if number != len(batches) + 1 or start != covered + 1:
            raise PoolError(f"{directory / STATS_FILE}: batches out of order at batch {number}")
        if end > len(rows):
            break  # written to the log and statistics, but the commit did not reach the pool
        batches.append(entry)
        covered = end
    if covered != len(rows):
        raise PoolError(
            f"{pool_path} ends with an incomplete batch: it holds {len(rows)} questions, but "
            f"its committed batches cover {covered}"
        )
    attempts_path = directory / ATTEMPTS_FILE
    if not attempts_path.exists():
        raise PoolError(
            f"{attempts_path} is missing, so {pool_path} cannot be resumed deterministically"
        )
    attempts = []
    for attempt in _read_jsonl(attempts_path):
        if (
            set(attempt) != _ATTEMPT_FIELDS
            or attempt["kind"] not in STRATA
            or not isinstance(attempt["batch"], int)
        ):
            raise PoolError(f"{attempts_path}: malformed attempt {attempt!r}")
        if attempt["batch"] <= len(batches):
            attempts.append(attempt)
    accepted = [(a["id"], a["question"], a["chunk_id"]) for a in attempts if a["reason"] is None]
    if accepted != [(r["id"], r["question"], r["source_chunk_id"]) for r in rows]:
        raise PoolError(f"{attempts_path} does not match {pool_path}")
    return _State(rows, attempts, batches)


def _totals(batches: Sequence[dict]) -> dict:
    totals: dict[str, Counter[str]] = {
        key: Counter() for key in ("attempts", "accepted", "rejections", "shortfall")
    }
    for entry in batches:
        for key, counts in totals.items():
            counts.update(entry.get(key, {}))
    return {
        "questions": sum(entry["questions"] for entry in batches),
        "attempts": _ordered(totals["attempts"]),
        "accepted": _ordered(totals["accepted"]),
        "rejections": dict(totals["rejections"].most_common()),
        "shortfall": dict(totals["shortfall"]),
        "seconds": round(sum(entry["seconds"] for entry in batches), 1),
        "paused_seconds": round(sum(entry["paused_seconds"] for entry in batches), 1),
    }


def _commit(
    directory: Path,
    state: _State,
    rows: list[dict],
    attempts: list[dict],
    entry: dict,
    config: PoolConfig,
    provenance: dict,
) -> None:
    all_rows, all_attempts = state.rows + rows, state.attempts + attempts
    batches = [*state.batches, entry]
    stats = {
        "config": asdict(config),
        "provenance": provenance,
        "batches": batches,
        "totals": _totals(batches),
    }
    atomic_write_text(directory / ATTEMPTS_FILE, _jsonl(all_attempts))
    atomic_write_text(
        directory / STATS_FILE, json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    atomic_write_text(directory / POOL_FILE, _jsonl(all_rows))  # the commit point
    state.rows, state.attempts, state.batches = all_rows, all_attempts, batches


def _run_batch(
    batch: int,
    ids: Sequence[str],
    streams: dict[str, _Stream],
    writer: PoolWriter,
    embedder: Embedder,
    written: dict[str, list[str]],
    golden_vectors: _Vectors,
    kept: _Vectors,
    clock: Callable[[], float],
) -> tuple[list[dict], list[dict], list[np.ndarray], dict]:
    """Fill one batch; nothing outside it changes until the caller commits it."""
    quotas = _quotas(len(ids))
    rows: list[dict] = []
    attempts: list[dict] = []
    vectors: list[np.ndarray] = []
    batch_kept = _Vectors()
    written_now: dict[str, list[str]] = {}
    tried: Counter[str] = Counter()
    accepted: Counter[str] = Counter()
    rejections: Counter[str] = Counter()
    shortfall: dict[str, int] = {}
    carry = 0
    failed_in_a_row = 0
    for kind in _FILL_ORDER:
        wanted = quotas[kind] + (carry if kind == "article" else 0)
        while accepted[kind] < wanted:
            item = streams[kind].next()
            if item is None:
                break
            chunk, visit = item
            started = clock()
            avoid = written.get(chunk.id, []) + written_now.get(chunk.id, [])
            question: str | None = None
            vector = None
            try:
                question = writer.generate(chunk, avoid).strip()
                reason = lexical_check(question, chunk.text)
                if reason is None and not writer.verify(chunk, question):
                    reason = "unanswerable"
            except SynthesisError as exc:
                log.warning("skipping %s after a failed reply: %s", chunk.id, exc)
                reason = "failed_reply"
                failed_in_a_row += 1
                if failed_in_a_row >= MAX_FAILED_REPLIES:
                    raise PoolError(
                        f"batch {batch}: {failed_in_a_row} replies in a row failed (last: "
                        f"{exc}); stopped before spending more chunk visits. Nothing of this "
                        "batch was written: rerun the command to resume"
                    ) from exc
            else:
                failed_in_a_row = 0
            if question:
                written_now.setdefault(chunk.id, []).append(question)
            if reason is None:
                vector = np.asarray(embedder.embed_query(question), dtype=np.float32)
                if golden_vectors.max_cosine(vector) >= DUPLICATE_COSINE:
                    reason = "golden_duplicate"
                elif max(kept.max_cosine(vector), batch_kept.max_cosine(vector)) >= (
                    DUPLICATE_COSINE
                ):
                    reason = "semantic_duplicate"
            tried[kind] += 1
            ident = None
            if reason is None:
                ident = ids[len(rows)]
                rows.append(
                    {
                        "id": ident,
                        "question": question,
                        "relevant_provisions": list(dict.fromkeys(chunk.provisions)),
                        "should_refuse": False,
                        "source_chunk_id": chunk.id,
                    }
                )
                vectors.append(vector)
                batch_kept.extend([vector])
                accepted[kind] += 1
            else:
                rejections[reason] += 1
            attempts.append(
                {
                    "batch": batch,
                    "kind": kind,
                    "visit": visit,
                    "chunk_id": chunk.id,
                    "question": question or None,
                    "reason": reason,
                    "id": ident,
                    "seconds": round(clock() - started, 3),
                }
            )
        if accepted[kind] < wanted:
            if kind == "article":
                raise PoolError(
                    f"batch {batch}: the article stratum ran out of candidates with "
                    f"{accepted[kind]}/{wanted} questions; every chunk had its visits"
                )
            shortfall[kind] = wanted - accepted[kind]
            carry += wanted - accepted[kind]
    summary = {
        "questions": len(rows),
        "attempts": _ordered(tried),
        "accepted": _ordered(accepted),
        "rejections": dict(rejections.most_common()),
        "shortfall": shortfall,
    }
    return rows, attempts, vectors, summary


def generate_pool(
    directory: Path,
    chunks: Sequence[Chunk],
    golden: Sequence[GoldenQuestion],
    writer: PoolWriter,
    embedder: Embedder,
    config: PoolConfig,
    *,
    provenance: dict[str, str | None] | None = None,
    before_batch: Callable[[int], float] | None = None,
    on_batch: Callable[[dict], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> PoolResult:
    """Generate the pool in `directory`, resuming after its last committed batch.

    `golden` holds every golden question: each is a duplicate to avoid, and a synthetic one is
    also a question to avoid for its source chunk. `provenance` (the models) must match the
    pool being resumed. `before_batch(batch)` runs before each batch and returns the seconds
    it waited, recorded as `paused_seconds`; `on_batch(entry)` receives each committed batch's
    statistics.
    """
    directory.mkdir(parents=True, exist_ok=True)
    provenance = dict(provenance or {})
    state = _load_state(directory, config, provenance)
    candidates = pool_candidates(chunks)
    streams = {
        kind: _Stream(candidates[kind], kind, config.seed, config.max_visits) for kind in STRATA
    }
    for attempt in state.attempts:  # replay the committed visits to restore the positions
        item = streams[attempt["kind"]].next()
        if item is None or (item[0].id, item[1]) != (attempt["chunk_id"], attempt["visit"]):
            raise PoolError(
                f"{directory / ATTEMPTS_FILE} does not follow the candidate order of this "
                f"corpus and seed {config.seed}"
            )
    if len(state.rows) >= config.count:
        return PoolResult(state.rows, state.batches, 0)
    written: dict[str, list[str]] = {}
    for item in golden:
        if item.source_chunk_id is not None:
            written.setdefault(item.source_chunk_id, []).append(item.question)
    for attempt in state.attempts:
        if attempt["question"]:
            written.setdefault(attempt["chunk_id"], []).append(attempt["question"])
    golden_vectors = _Vectors([embedder.embed_query(item.question) for item in golden])
    kept = _Vectors([embedder.embed_query(row["question"]) for row in state.rows])
    generated = 0
    while len(state.rows) < config.count:
        batch = len(state.batches) + 1
        first = len(state.rows) + 1
        last = min(first + config.batch_size - 1, config.count)
        ids = [_ID.format(i) for i in range(first, last + 1)]
        paused = before_batch(batch) if before_batch is not None else 0.0
        started = clock()
        rows, attempts, vectors, summary = _run_batch(
            batch, ids, streams, writer, embedder, written, golden_vectors, kept, clock
        )
        entry = {
            "batch": batch,
            "ids": [ids[0], ids[-1]],
            **summary,
            "seconds": round(clock() - started, 1),
            "paused_seconds": round(paused, 1),
            "finished_at": _now(),
        }
        _commit(directory, state, rows, attempts, entry, config, provenance)
        kept.extend(vectors)
        for attempt in attempts:
            if attempt["question"]:
                written.setdefault(attempt["chunk_id"], []).append(attempt["question"])
        generated += 1
        if on_batch is not None:
            on_batch(entry)
    return PoolResult(state.rows, state.batches, generated)


_ASKS = re.compile(r'^http_requests_total\{[^}]*route="/v1/ask"[^}]*\}\s+(\S+)', re.MULTILINE)


def _http_get(url: str) -> str:
    response = httpx.get(url, timeout=5.0)
    response.raise_for_status()
    return response.text


class ServingActivity:
    """How many `/v1/ask` requests the api has served, read from its Prometheus metrics."""

    def __init__(self, api_url: str, *, fetch: Callable[[str], str] | None = None):
        self.url = api_url.rstrip("/") + "/metrics"
        self._fetch = fetch or _http_get

    def asks(self) -> float | None:
        """The `/v1/ask` request count over every status, or None if the api is unreachable."""
        try:
            text = self._fetch(self.url)
        except (OSError, httpx.HTTPError):
            return None
        return sum(float(value) for value in _ASKS.findall(text))


def wait_for_quiet_api(
    read: Callable[[], float | None],
    *,
    quiet_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> Callable[[int], float]:
    """A `before_batch` hook that yields the GPU to serving.

    If the api served questions since the previous batch, it waits until `quiet_s` seconds pass
    without a new one, and returns the seconds it waited. An unreachable api (`read` returns
    None) is not serving.
    """
    last: list[float | None] = [None]

    def before_batch(batch: int) -> float:
        current = read()
        paused = 0.0
        if current is not None and last[0] is not None and current != last[0]:
            log.info("the api is serving; pausing before batch %d", batch)
            while True:
                sleep(quiet_s)
                paused += quiet_s
                newer = read()
                if newer is None or newer == current:
                    break
                current = newer
        last[0] = current
        return paused

    return before_batch
