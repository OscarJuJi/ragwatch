from ragwatch.generation.citations import REFUSAL
from ragwatch.generation.providers.base import ProviderError, TextDelta
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.generation.router import Reset
from ragwatch.pipeline import Finished, Started
from ragwatch.retrieval.config import RetrievalConfig
from tests.support.pipeline import InMemoryRequestLog, make_pipeline
from tests.support.retrieval import SAMPLE_CHUNKS, FailingEmbedder

QUESTION = "Is emotion recognition in the workplace prohibited?"


def down():
    return ProviderError("unavailable", "down")


def test_answers_with_citations_and_logs_the_request():
    log = InMemoryRequestLog()
    pipeline = make_pipeline(
        FakeProvider("ollama", reply="Yes, it is prohibited [1]."), request_log=log
    )
    events = list(pipeline.run(QUESTION, request_id="req-00000001"))
    assert isinstance(events[0], Started) and events[0].request_id == "req-00000001"
    assert (
        "".join(e.text for e in events if isinstance(e, TextDelta)) == "Yes, it is prohibited [1]."
    )
    assert isinstance(events[-1], Finished)
    result = events[-1].result
    assert result.generated and result.provider == "ollama" and result.degraded == ()
    assert [c.ref for c in result.citations] == ["AI Act Art. 5(1)"]
    assert result.checks.citation_valid and not result.checks.refusal
    assert (result.retrieved[0].chunk_id, result.retrieved[0].rank) == ("c1", 1)
    assert result.ttft_ms is not None and result.latency_ms >= result.ttft_ms
    assert (result.prompt_version, result.index_version) == ("answer/test@00000000", "v-test")
    assert (result.release, result.variant) == ("test", "stable")
    assert {"embed_query", "bm25_search", "fuse", "generate"} <= set(result.stage_seconds)
    assert log.results == [result]


def test_fails_over_to_the_secondary_provider():
    pipeline = make_pipeline(
        FakeProvider("ollama", errors=[down()]), FakeProvider("nim", reply="Prohibited [1].")
    )
    result = pipeline.ask(QUESTION)
    assert result.provider == "nim" and result.generated and result.answer == "Prohibited [1]."
    assert [(a.provider, a.outcome) for a in result.attempts] == [
        ("ollama", "error"),
        ("nim", "ok"),
    ]


def test_extractive_fallback_when_every_provider_fails():
    pipeline = make_pipeline(
        FakeProvider("ollama", errors=[down()]), FakeProvider("nim", errors=[down()])
    )
    result = pipeline.ask(QUESTION)
    assert not result.generated and result.provider is None and result.ttft_ms is None
    assert result.degraded == ("generation_failed", "extractive_fallback")
    assert result.answer.startswith("No generated answer is available.")
    assert result.citations[0].ref == "AI Act Art. 5(1)" and result.checks.citation_valid


def test_an_unexpected_provider_exception_falls_back_to_the_extractive_answer():
    log = InMemoryRequestLog()
    broken = FakeProvider("ollama", errors=[RuntimeError("unexpected payload shape")])
    result = make_pipeline(broken, request_log=log).ask(QUESTION)
    assert not result.generated and result.provider is None
    assert result.degraded == ("generation_failed", "extractive_fallback")
    assert [(a.provider, a.outcome, a.error_type) for a in result.attempts] == [
        ("ollama", "error", "server")
    ]
    assert log.results == [result]


def test_a_length_cutoff_is_replaced_by_the_extractive_answer():
    result = make_pipeline(FakeProvider("ollama", finish_reason="length")).ask(QUESTION)
    assert result.degraded == ("finish_length", "extractive_fallback")
    assert result.provider == "ollama" and not result.generated


def test_mid_stream_failover_is_signalled_with_a_reset():
    primary = FakeProvider(
        "ollama", errors=[ProviderError("timeout", "stalled")], fail_after_deltas=1
    )
    events = list(make_pipeline(primary, FakeProvider("nim", reply="Second [1].")).run(QUESTION))
    assert any(isinstance(e, Reset) for e in events)
    assert events[-1].result.answer == "Second [1]."


def test_degraded_retrieval_is_reported():
    result = make_pipeline(FakeProvider("ollama"), embedder=FailingEmbedder()).ask(QUESTION)
    assert result.degraded == ("dense_skipped",) and result.query_embedding is None


def test_no_candidates_means_a_refusal_without_calling_a_provider():
    provider = FakeProvider("ollama")
    result = make_pipeline(provider, embedder=FailingEmbedder()).ask("zzz qqq")
    assert result.answer == REFUSAL and result.checks.refusal
    assert result.degraded == ("dense_skipped", "no_context") and provider.calls == 0


def test_context_is_trimmed_to_the_token_budget():
    config = RetrievalConfig(reranker="none", context_token_budget=1)
    result = make_pipeline(FakeProvider("ollama"), config=config).ask(QUESTION)
    assert "context_trimmed" in result.degraded
    assert result.checks.citation_valid  # only block [1] was sent, and the reply cites [1]


def _sent_tokens(result):
    """Tokens of the context blocks the result's citations can point at."""
    by_id = {chunk.id: chunk for chunk in SAMPLE_CHUNKS}
    return sum(by_id[item.chunk_id].n_tokens for item in result.retrieved)


def test_the_result_carries_the_answering_generation_context_size_and_top_scores():
    pipeline = make_pipeline(
        FakeProvider("ollama", errors=[down()]), FakeProvider("nim", reply="Prohibited [1].")
    )
    result = pipeline.ask(QUESTION)
    assert (result.generation.provider, result.generation.text) == ("nim", "Prohibited [1].")
    assert result.generation.usage == result.usage
    assert result.context_tokens == _sent_tokens(result) > 0
    assert set(result.top_scores) == {"bm25", "dense"}


def test_a_trimmed_context_counts_only_the_blocks_that_were_sent():
    config = RetrievalConfig(reranker="none", context_token_budget=1)
    log = InMemoryRequestLog()
    result = make_pipeline(FakeProvider("ollama"), config=config, request_log=log).ask(QUESTION)
    first = next(chunk for chunk in SAMPLE_CHUNKS if chunk.id == result.retrieved[0].chunk_id)
    assert result.context_tokens == first.n_tokens < _sent_tokens(result)
    assert log.results[0].retrieved[0].in_context is True
    assert all(item.in_context is False for item in log.results[0].retrieved[1:])


def test_an_unusable_finish_keeps_its_generation_and_a_failure_has_none():
    cut = make_pipeline(FakeProvider("ollama", finish_reason="length")).ask(QUESTION)
    assert cut.generation.finish_reason == "length" and not cut.generated
    failed = make_pipeline(FakeProvider("ollama", errors=[down()])).ask(QUESTION)
    assert failed.generation is None
    refused = make_pipeline(FakeProvider("ollama"), embedder=FailingEmbedder()).ask("zzz qqq")
    assert refused.generation is None and refused.context_tokens == 0
