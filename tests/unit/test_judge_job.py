import json
import logging
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ragwatch.config import Settings
from ragwatch.generation.judge import JUDGE_EXTRACT_SCHEMA, JUDGE_VERIFY_SCHEMA, FaithfulnessJudge
from ragwatch.generation.providers.base import GenerationResult, Usage
from ragwatch.generation.router import AllProvidersFailed, Attempt
from ragwatch.index.store import IndexStore
from ragwatch.worker.jobs import ContextError, JudgeJob, replay_context
from ragwatch.worker.judge_queue import JudgeClaim, JudgeQueue
from ragwatch.worker.metrics import WorkerMetrics
from tests.support.chunks import make_chunk

PROMPTS = Path(__file__).parents[2] / "prompts"
FIRST = make_chunk("first", "AI Act Art. 5", "Social scoring is prohibited.")
SECOND = make_chunk("second", "GDPR Art. 30", "Controllers maintain records.")
TAIL = make_chunk("tail", "AI Act Art. 6", "High-risk systems meet further requirements.")
CLAIM = JudgeClaim(
    id="sampled-request",
    question="Private question sentinel. What must controllers do?",
    answer="Controllers maintain records [2].",
    citations=[{"n": 2, "chunk_id": SECOND.id}],
    retrieved=[
        {"rank": 3, "chunk_id": TAIL.id},
        {"rank": 2, "chunk_id": SECOND.id},
        {"rank": 1, "chunk_id": FIRST.id},
    ],
    index_version="saved-index",
    provider="nim",
    variant="canary",
    judge_attempts=1,
    judge_claimed_at=datetime(2026, 11, 4, tzinfo=UTC),
)
EXTRACTION = {"claims": ["Controllers maintain records."], "relevance": 1}
VERIFICATION = {"verdicts": [{"claim": 1, "block": 2, "supported": True}]}


def result(reply, *, prompt_truncated=False):
    return GenerationResult(
        provider="ollama",
        model="qwen3:8b",
        text=json.dumps(reply),
        usage=Usage(),
        finish_reason="stop",
        ttft_s=None,
        duration_s=1.0,
        prompt_truncated=prompt_truncated,
    )


def unavailable(outcome="error", error_type="unavailable"):
    return AllProvidersFailed((Attempt("ollama", "qwen3:8b", outcome, error_type),))


@pytest.fixture
def worker():
    clock = SimpleNamespace(now=0.0)
    queue = Mock(spec=JudgeQueue)
    queue.reclaim_stale.return_value = 0
    queue.drop_surplus.return_value = 0
    queue.claim.side_effect = [CLAIM, None]
    queue.release.return_value = "released"
    queue.pending_count.return_value = 0
    queue.complete.return_value = "scored"
    metrics = WorkerMetrics(("judge",))
    store = Mock(spec=IndexStore)
    store.load_chunks.return_value = [FIRST, SECOND, TAIL]
    generate = Mock()
    judge = FaithfulnessJudge(PROMPTS)
    job = JudgeJob(
        queue=queue,
        metrics=metrics,
        store=store,
        judge=judge,
        generate=generate,
        settings=Settings(_env_file=None, judge_pass_budget_s=5.0, judge_max_attempts=3),
        context_token_budget=FIRST.n_tokens + SECOND.n_tokens,
        clock=lambda: clock.now,
    )
    return SimpleNamespace(
        queue=queue,
        metrics=metrics,
        store=store,
        clock=clock,
        generate=generate,
        judge=judge,
        job=job,
    )


def metric(worker, name, **labels):
    return worker.metrics.registry.get_sample_value(name, labels)


def test_job_finishes_an_admitted_score_after_the_pass_budget_elapses(worker):
    def generate(system, user, schema):
        if schema == JUDGE_EXTRACT_SCHEMA:
            worker.clock.now = 6.0
            return result(EXTRACTION)
        assert schema == JUDGE_VERIFY_SCHEMA
        assert "[2] GDPR Art. 30" in user
        assert "[1]" not in user and "[3]" not in user
        worker.clock.now = 8.0
        return result(VERIFICATION)

    worker.generate.side_effect = generate
    worker.queue.reclaim_stale.return_value = 2
    worker.queue.drop_surplus.return_value = 1

    worker.job()

    assert worker.queue.claim.call_count == 1
    assert worker.generate.call_count == 2
    worker.store.load_chunks.assert_called_once_with("saved-index", timeout_ms=2000)
    (written_claim,) = worker.queue.complete.call_args.args
    written = worker.queue.complete.call_args.kwargs
    assert written_claim == CLAIM
    assert written["judge_prompt_version"] == worker.judge.version
    assert written["faithfulness"] == written["relevance"] == 1.0
    assert written["n_claims"] == written["n_supported"] == 1
    assert written["duration_ms"] == 8000.0
    assert metric(worker, "rag_judge_results_total", outcome="scored") == 1
    assert metric(worker, "rag_judge_results_total", outcome="stale") == 2
    assert metric(worker, "rag_judge_dropped_total", reason="backlog_full") == 1
    assert (
        metric(
            worker, "rag_judge_score_count", metric="faithfulness", provider="nim", variant="canary"
        )
        == 1
    )


def test_job_releases_the_claim_if_replay_uses_the_pass_budget(worker):
    def load_chunks(*args, **kwargs):
        worker.clock.now = 5.0
        return [FIRST, SECOND, TAIL]

    worker.store.load_chunks.side_effect = load_chunks
    worker.queue.pending_count.return_value = 1

    worker.job()

    worker.generate.assert_not_called()
    worker.queue.release.assert_called_once_with(CLAIM)
    worker.queue.fail.assert_not_called()
    assert worker.queue.claim.call_count == 1
    assert metric(worker, "rag_judge_results_total", outcome="released") == 1
    assert metric(worker, "rag_judge_backlog") == 1


@pytest.mark.parametrize("failure", [unavailable(), unavailable("skipped", "circuit_open")])
def test_job_refunds_an_unavailable_provider_and_ends_the_pass(worker, failure):
    worker.generate.side_effect = failure
    worker.queue.pending_count.return_value = 2

    worker.job()

    assert worker.generate.call_count == worker.queue.claim.call_count == 1
    worker.queue.release.assert_called_once_with(CLAIM)
    worker.queue.fail.assert_not_called()
    assert metric(worker, "rag_judge_results_total", outcome="released") == 1
    assert metric(worker, "rag_judge_backlog") == 2


def test_job_keeps_spent_attempt_when_retry_finds_the_provider_unavailable(worker):
    worker.generate.side_effect = [result({"bad-reply": True}), unavailable()]
    worker.queue.fail.return_value = "retry"

    worker.job()

    assert worker.generate.call_count == 2
    assert worker.queue.claim.call_count == 1
    worker.queue.release.assert_not_called()
    worker.queue.fail.assert_called_once_with(CLAIM, max_attempts=3, permanent=False)
    assert metric(worker, "rag_judge_results_total", outcome="retry") == 1


def test_job_fails_if_a_stored_citation_points_at_a_trimmed_chunk(worker):
    claim = replace(CLAIM, citations=[{"n": 3, "chunk_id": TAIL.id}])
    worker.queue.claim.side_effect = [claim, None]
    worker.queue.fail.return_value = "failed"

    worker.job()

    worker.generate.assert_not_called()
    worker.queue.fail.assert_called_once_with(claim, max_attempts=3, permanent=True)
    assert metric(worker, "rag_judge_results_total", outcome="context_mismatch") == 1
    assert metric(worker, "rag_judge_results_total", outcome="failed") == 0


def test_job_verifies_uncited_answers_against_only_the_original_context(worker):
    claim = replace(
        CLAIM,
        answer="Social scoring is prohibited.",
        citations=[],
        retrieved=[dict(item, in_context=item["rank"] == 1) for item in CLAIM.retrieved],
    )
    worker.queue.claim.side_effect = [claim, None]
    worker.generate.side_effect = [
        result({"claims": [claim.answer], "relevance": 1}),
        result({"verdicts": [{"claim": 1, "block": 1, "supported": True}]}),
    ]

    worker.job()

    assert worker.generate.call_count == 2
    verify_prompt = worker.generate.call_args.args[1]
    assert "[1] AI Act Art. 5" in verify_prompt
    assert "[2]" not in verify_prompt and "[3]" not in verify_prompt
    assert worker.queue.complete.call_args.kwargs["raw"]["blocks"] == [1]


def test_replay_keeps_original_blocks_after_the_context_budget_shrinks():
    claim = replace(
        CLAIM, retrieved=[dict(item, in_context=item["rank"] <= 2) for item in CLAIM.retrieved]
    )

    chunks, citations = replay_context(claim, {FIRST.id: FIRST, SECOND.id: SECOND}, budget_tokens=1)

    assert chunks == [FIRST, SECOND]
    assert citations == [2]


def test_replay_rejects_mixed_context_markers():
    claim = replace(
        CLAIM, retrieved=[dict(CLAIM.retrieved[0], in_context=False), *CLAIM.retrieved[1:]]
    )

    with pytest.raises(ContextError, match="context_mismatch"):
        replay_context(claim, {FIRST.id: FIRST, SECOND.id: SECOND, TAIL.id: TAIL}, budget_tokens=1)


def test_job_retries_a_bad_reply_within_the_budget_and_marks_an_exhausted_claim_failed(
    worker, caplog
):
    claim = replace(CLAIM, judge_attempts=3)
    worker.queue.claim.side_effect = [claim, None]
    worker.queue.fail.return_value = "failed"
    worker.generate.return_value = result({"sentinel": "Private reply sentinel."})

    with caplog.at_level(logging.INFO, logger="ragwatch.worker.jobs"):
        worker.job()

    assert worker.generate.call_count == 2
    worker.queue.fail.assert_called_once_with(claim, max_attempts=3, permanent=False)
    worker.queue.complete.assert_not_called()
    assert metric(worker, "rag_judge_results_total", outcome="failed") == 1
    assert "invalid_reply" in caplog.text
    assert "sentinel" not in caplog.text and CLAIM.answer not in caplog.text


def test_job_fails_without_retry_when_verification_was_truncated(worker):
    worker.queue.fail.return_value = "failed"
    worker.generate.side_effect = [result(EXTRACTION), result(VERIFICATION, prompt_truncated=True)]

    worker.job()

    assert worker.generate.call_count == 2
    worker.queue.fail.assert_called_once_with(CLAIM, max_attempts=3, permanent=True)
    worker.queue.complete.assert_not_called()


def test_job_skips_histogram_update_when_retention_removes_the_claim(worker):
    worker.generate.side_effect = [result(EXTRACTION), result(VERIFICATION)]
    worker.queue.complete.return_value = "gone"

    worker.job()

    assert metric(worker, "rag_judge_results_total", outcome="gone") == 1
    assert (
        metric(
            worker, "rag_judge_score_count", metric="faithfulness", provider="nim", variant="canary"
        )
        == 0
    )
