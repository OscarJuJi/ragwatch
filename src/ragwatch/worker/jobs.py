"""Process sampled requests for the faithfulness judge."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from ragwatch.config import Settings
from ragwatch.corpus.chunk import Chunk
from ragwatch.generation.judge import FaithfulnessJudge, JudgeReplyError
from ragwatch.generation.prompts import fit_context
from ragwatch.generation.providers.base import GenerationResult
from ragwatch.generation.router import AllProvidersFailed
from ragwatch.index.store import IndexStore
from ragwatch.worker.judge_queue import JudgeClaim, JudgeQueue
from ragwatch.worker.metrics import WorkerMetrics

log = logging.getLogger(__name__)
_LOAD_TIMEOUT_MS = 2000
_CACHED_VERSIONS = 2


class ContextError(Exception):
    """A persisted request cannot be replayed against its stored index."""


def replay_context(
    claim: JudgeClaim, chunks_by_id: dict[str, Chunk], budget_tokens: int
) -> tuple[list[Chunk], list[int]]:
    """Recover the answer's prompt blocks in their original order and verify its citations."""
    if not isinstance(claim.retrieved, list) or not claim.retrieved:
        raise ContextError("context_missing")
    ranked = []
    for item in claim.retrieved:
        if not isinstance(item, dict):
            raise ContextError("context_missing")
        chunk_id, rank = item.get("chunk_id"), item.get("rank")
        if not isinstance(chunk_id, str) or type(rank) is not int:
            raise ContextError("context_missing")
        ranked.append((rank, chunk_id, item.get("in_context")))
    ranked.sort(key=lambda item: item[0])
    legacy = all(mark is None for _, _, mark in ranked)
    if not legacy and any(type(mark) is not bool for _, _, mark in ranked):
        raise ContextError("context_mismatch")
    try:
        chunks = [chunks_by_id[chunk_id] for _, chunk_id, mark in ranked if legacy or mark]
    except KeyError:
        raise ContextError("context_missing") from None
    if legacy:
        chunks, _ = fit_context(chunks, budget_tokens)
    if not chunks:
        raise ContextError("context_missing")

    citations = claim.citations if claim.citations is not None else []
    if not isinstance(citations, list):
        raise ContextError("context_mismatch")
    numbers = []
    for citation in citations:
        if not isinstance(citation, dict):
            raise ContextError("context_mismatch")
        number = citation.get("n")
        if (
            type(number) is not int
            or not 1 <= number <= len(chunks)
            or chunks[number - 1].id != citation.get("chunk_id")
        ):
            raise ContextError("context_mismatch")
        numbers.append(number)
    return chunks, list(dict.fromkeys(numbers))


def _unavailable(error: AllProvidersFailed) -> bool:
    return bool(error.attempts) and all(
        attempt.outcome == "skipped" or attempt.error_type == "unavailable"
        for attempt in error.attempts
    )


class JudgeJob:
    """Claim a row, replay its evidence, score it and write the result under the same lease."""

    def __init__(
        self,
        *,
        queue: JudgeQueue,
        metrics: WorkerMetrics,
        store: IndexStore,
        judge: FaithfulnessJudge,
        generate: Callable[[str, str, dict[str, object]], GenerationResult],
        settings: Settings,
        context_token_budget: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._queue = queue
        self._metrics = metrics
        self._store = store
        self._judge = judge
        self._generate = generate
        self._settings = settings
        self._context_token_budget = context_token_budget
        self._clock = clock
        self._chunk_cache: dict[str, dict[str, Chunk]] = {}

    def __call__(self) -> None:
        settings = self._settings
        deadline = self._clock() + settings.judge_pass_budget_s
        stale = self._queue.reclaim_stale(
            stale_claim_s=settings.judge_stale_claim_s, max_attempts=settings.judge_max_attempts
        )
        if stale:
            self._metrics.record_judge_result("stale", stale)
        dropped = self._queue.drop_surplus(settings.judge_backlog_cap)
        if dropped:
            self._metrics.record_judge_dropped("backlog_full", dropped)
        handled: set[str] = set()
        while self._clock() < deadline:
            claim = self._queue.claim(handled)
            if claim is None:
                break
            handled.add(claim.id)
            if not self._process(claim, deadline):
                break
        self._metrics.set_judge_backlog(self._queue.pending_count())

    def _chunks(self, version: str | None) -> dict[str, Chunk]:
        if not version:
            raise ContextError("context_missing")
        if version in self._chunk_cache:
            return self._chunk_cache[version]
        rows = self._store.load_chunks(version, timeout_ms=_LOAD_TIMEOUT_MS)
        if not rows:
            raise ContextError("context_missing")
        if len(self._chunk_cache) == _CACHED_VERSIONS:
            del self._chunk_cache[next(iter(self._chunk_cache))]
        mapping = {chunk.id: chunk for chunk in rows}
        self._chunk_cache[version] = mapping
        return mapping

    def _fail(self, claim: JudgeClaim, reason: str, *, permanent: bool) -> None:
        outcome = self._queue.fail(
            claim, max_attempts=self._settings.judge_max_attempts, permanent=permanent
        )
        if outcome == "failed" and reason in ("context_missing", "context_mismatch"):
            outcome = reason
        self._metrics.record_judge_result(outcome)
        log.info("judge sample %s (%s)", outcome, reason)

    def _release(self, claim: JudgeClaim) -> None:
        outcome = self._queue.release(claim)
        self._metrics.record_judge_result(outcome)

    def _process(self, claim: JudgeClaim, deadline: float) -> bool:
        try:
            chunks, numbers = replay_context(
                claim, self._chunks(claim.index_version), self._context_token_budget
            )
        except ContextError as exc:
            self._fail(claim, str(exc), permanent=True)
            return True

        # Admit a complete scoring attempt at once. Stopping between extraction and
        # verification would make a slow extraction prevent the queue from progressing.
        reason = None
        for _ in range(2):
            started = self._clock()
            if started >= deadline:
                if reason is None:
                    self._release(claim)
                    return False
                break
            try:
                score = self._judge.score(
                    question=claim.question,
                    answer=claim.answer,
                    chunks=chunks,
                    citation_numbers=numbers,
                    generate=self._generate,
                )
            except AllProvidersFailed as exc:
                if _unavailable(exc):
                    if reason is None:
                        self._release(claim)
                    else:
                        self._fail(claim, reason, permanent=False)
                    return False
                reason = "provider_error"
            except JudgeReplyError as exc:
                reason = exc.reason
                if reason == "prompt_truncated":
                    self._fail(claim, reason, permanent=True)
                    return True
            else:
                duration_ms = (self._clock() - started) * 1000
                outcome = self._queue.complete(
                    claim,
                    judge_model=self._settings.judge_model,
                    judge_prompt_version=self._judge.version,
                    faithfulness=score.faithfulness,
                    relevance=score.relevance,
                    n_claims=score.n_claims,
                    n_supported=score.n_supported,
                    unsupported_claims=score.unsupported_claims,
                    raw=score.raw,
                    duration_ms=duration_ms,
                )
                self._metrics.record_judge_result(outcome)
                if outcome == "scored":
                    self._metrics.record_judge_score(
                        claim.provider, claim.variant, score.faithfulness, score.relevance
                    )
                return True
        self._fail(claim, reason or "invalid_reply", permanent=False)
        return True
