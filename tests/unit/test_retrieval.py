import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from pathlib import Path

import pytest
import yaml

from ragwatch.index.embed import HashingEmbedder
from ragwatch.index.tokenize import tokenize
from ragwatch.retrieval.config import (
    RetrievalConfig,
    Timeouts,
    config_sha256,
    load_retrieval_config,
)
from ragwatch.retrieval.fusion import reciprocal_rank_fusion
from ragwatch.retrieval.hybrid import HybridRetriever
from tests.support.retrieval import (
    FailingEmbedder,
    KeywordReranker,
    SlowReranker,
    build_sample_index,
    make_retriever,
)

CONFIG = Path(__file__).parents[2] / "config" / "retrieval.yaml"


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert [doc for doc, _ in fused] == ["b", "c", "a", "d"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_config_file_matches_the_code_defaults():
    assert load_retrieval_config(CONFIG) == RetrievalConfig()


def test_code_defaults_are_the_measured_minilm_int8_reranker():
    config = RetrievalConfig()
    assert (
        config.reranker,
        config.rerank_variant,
        config.rerank_max_length,
        config.rerank_batch_size,
        config.pool_size,
    ) == ("minilm", "int8", 256, 16, 20)


def write_config(directory, data):
    path = directory / "retrieval.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("bm25", "top_k"),
        ("dense", "top_k"),
        ("fusion", "rrf_k"),
        ("fusion", "pool_size"),
        ("rerank", "context_k"),
        ("rerank", "max_length"),
        ("rerank", "batch_size"),
        ("generation", "max_tokens"),
        ("generation", "context_token_budget"),
    ],
)
@pytest.mark.parametrize("value", [0, -3, 2.5, "10", True])
def test_config_rejects_counts_that_are_not_positive_integers(tmp_path, section, key, value):
    path = write_config(tmp_path, {section: {key: value}})
    with pytest.raises(ValueError, match=rf"{section}\.{key} must be a positive integer"):
        load_retrieval_config(path)


@pytest.mark.parametrize("key", ["embed", "dense", "rerank", "ttft", "total"])
@pytest.mark.parametrize("value", [0, -1.5, "2", False])
def test_config_rejects_timeouts_that_are_not_positive(tmp_path, key, value):
    path = write_config(tmp_path, {"timeouts_s": {key: value}})
    with pytest.raises(ValueError, match=rf"timeouts_s\.{key} must be a positive number"):
        load_retrieval_config(path)


def test_config_accepts_positive_values(tmp_path):
    path = write_config(tmp_path, {"fusion": {"pool_size": 10}, "timeouts_s": {"rerank": 1}})
    config = load_retrieval_config(path)
    assert (config.pool_size, config.timeouts.rerank_s) == (10, 1.0)


def test_config_reads_the_reranker_variant_and_input_shape(tmp_path):
    defaults = load_retrieval_config(write_config(tmp_path, {"rerank": {"model": "minilm"}}))
    assert (
        defaults.rerank_variant,
        defaults.rerank_max_length,
        defaults.rerank_batch_size,
    ) == ("int8", 256, 16)
    path = write_config(
        tmp_path,
        {"rerank": {"model": "minilm", "variant": "fp32", "max_length": 512, "batch_size": 30}},
    )
    config = load_retrieval_config(path)
    assert (config.rerank_variant, config.rerank_max_length, config.rerank_batch_size) == (
        "fp32",
        512,
        30,
    )


@pytest.mark.parametrize("value", [1, 3, 513, 1024])
def test_config_bounds_the_reranker_max_length(tmp_path, value):
    path = write_config(tmp_path, {"rerank": {"max_length": value}})
    with pytest.raises(ValueError, match=r"rerank\.max_length must be between 4 and 512"):
        load_retrieval_config(path)


@pytest.mark.parametrize("value", [4, 512])
def test_config_accepts_the_reranker_max_length_bounds(tmp_path, value):
    path = write_config(tmp_path, {"rerank": {"max_length": value}})
    assert load_retrieval_config(path).rerank_max_length == value


# Fields that shape the gated rankings, each with another value.
RANKING_FIELDS = {
    "bm25_k1": 1.5,
    "bm25_b": 0.5,
    "bm25_top_k": 40,
    "dense_top_k": 40,
    "rrf_k": 50,
    "pool_size": 30,
    "reranker": "none",
    "rerank_variant": "fp32",
    "rerank_max_length": 512,
    "rerank_batch_size": 8,
}


def test_config_hash_counts_only_the_fields_that_shape_the_gated_rankings(tmp_path):
    base = config_sha256(RetrievalConfig())
    assert len(base) == 64 and set(base) <= set("0123456789abcdef")
    for name, value in RANKING_FIELDS.items():
        assert config_sha256(replace(RetrievalConfig(), **{name: value})) != base, name
    # Generation settings, timeouts and context_k (evaluation keeps 10) do not count.
    others = {
        "context_k": 4,
        "max_tokens": 100,
        "context_token_budget": 1000,
        "timeouts": Timeouts(embed_s=9, dense_s=9, rerank_s=9, ttft_s=9, total_s=900),
    }
    assert config_sha256(replace(RetrievalConfig(), **others)) == base
    # Every field is classified, so a new one has to be placed deliberately.
    assert set(RANKING_FIELDS) | set(others) == {field.name for field in fields(RetrievalConfig)}
    # Comments, section order, spacing and values left at their defaults change nothing.
    sparse = tmp_path / "sparse.yaml"
    sparse.write_text(
        "# the defaults, partly written out\n"
        "rerank: {model: minilm}\n"
        "bm25:\n  b: 0.75\n  k1: 1.2\n",
        encoding="utf-8",
    )
    assert config_sha256(load_retrieval_config(sparse)) == base
    assert config_sha256(load_retrieval_config(CONFIG)) == base


def test_the_v0_ablation_config_is_fp32_minilm_512_pool30_and_otherwise_serving():
    v0 = load_retrieval_config(CONFIG.parent / "ablations" / "minilm-fp32-512-pool30.yaml")
    assert (v0.reranker, v0.rerank_variant, v0.rerank_max_length, v0.pool_size) == (
        "minilm",
        "fp32",
        512,
        30,
    )
    serving = load_retrieval_config(CONFIG)
    assert replace(v0, rerank_variant="int8", rerank_max_length=256, pool_size=20) == serving


@pytest.mark.parametrize("value", ["int4", "INT8", "", 8, True, None])
def test_config_rejects_an_unknown_reranker_variant(tmp_path, value):
    path = write_config(tmp_path, {"rerank": {"variant": value}})
    with pytest.raises(ValueError, match=r"rerank\.variant must be one of fp32, int8"):
        load_retrieval_config(path)


def test_hybrid_ranks_the_matching_provision_first():
    result = make_retriever().retrieve("Is emotion recognition in the workplace prohibited?")
    assert result.candidates[0].chunk.id == "c1"
    assert result.degraded == []
    assert {"embed_query", "dense_search", "bm25_search", "fuse"} <= set(result.stage_seconds)
    assert result.index_version == "v-test"
    assert result.query_embedding is not None


def test_reference_tokens_find_the_exact_article():
    result = make_retriever().retrieve("What does GDPR Article 20(1) say?")
    assert result.candidates[0].chunk.id == "c3"
    assert result.candidates[0].bm25_rank == 1


def test_embedding_failure_degrades_to_bm25_only():
    result = make_retriever(embedder=FailingEmbedder()).retrieve("emotion recognition workplace")
    assert result.degraded == ["dense_skipped"]
    assert result.query_embedding is None
    assert result.candidates[0].chunk.id == "c1"


def test_reranker_reorders_the_pool_and_limits_the_context():
    retriever = make_retriever(reranker=KeywordReranker(), config=RetrievalConfig(context_k=2))
    result = retriever.retrieve("data portability machine-readable format")
    assert len(result.candidates) == 2
    assert result.candidates[0].chunk.id == "c3"
    assert result.candidates[0].rerank_score >= result.candidates[1].rerank_score
    assert "rerank" in result.stage_seconds


def test_slow_reranker_is_skipped_after_its_timeout():
    config = RetrievalConfig(timeouts=Timeouts(rerank_s=0.05))
    result = make_retriever(reranker=SlowReranker(0.5), config=config).retrieve("emotion")
    assert "rerank_skipped" in result.degraded
    assert result.candidates[0].rerank_score is None


class CountingReranker(KeywordReranker):
    def __init__(self):
        self.calls = 0

    def score(self, query, passages):
        self.calls += 1
        return super().score(query, passages)


def test_a_timed_out_rerank_still_waiting_for_a_worker_never_runs():
    reranker = CountingReranker()
    executor = ThreadPoolExecutor(max_workers=1)
    busy, release = threading.Event(), threading.Event()

    def occupy_the_only_worker():
        busy.set()
        release.wait(5.0)

    executor.submit(occupy_the_only_worker)
    assert busy.wait(5.0)
    config = RetrievalConfig(timeouts=Timeouts(rerank_s=0.05))
    retriever = make_retriever(reranker=reranker, config=config, executor=executor)
    try:
        result = retriever.retrieve("emotion recognition")  # its rerank waits in the queue
    finally:
        release.set()
        executor.shutdown(wait=True)
    assert "rerank_skipped" in result.degraded
    assert reranker.calls == 0  # cancelled while queued, so the worker skipped it


def test_missing_reranker_is_reported_only_when_one_is_configured():
    configured = make_retriever(config=RetrievalConfig(reranker="minilm")).retrieve("emotion")
    assert "rerank_unavailable" in configured.degraded
    disabled = make_retriever(config=RetrievalConfig(reranker="none")).retrieve("emotion")
    assert disabled.degraded == []


def test_bm25_mode_does_not_embed_the_query():
    result = make_retriever().retrieve("biometric data", mode="bm25")
    assert result.query_embedding is None
    assert "embed_query" not in result.stage_seconds
    assert result.candidates[0].chunk.id == "c2"


def test_each_retriever_reports_the_best_score_of_its_own_ranking():
    """Top scores come from the full rankings, not from the chunks that survive fusion."""
    embedder = HashingEmbedder()
    store, index = build_sample_index(embedder)
    config = RetrievalConfig(reranker="minilm", pool_size=1, context_k=1)
    retriever = HybridRetriever(lambda: index, store, embedder, config, KeywordReranker())
    question = "emotion recognition in the workplace"
    result = retriever.retrieve(question)
    bm25 = index.bm25.search(tokenize(question), config.bm25_top_k)
    dense = store.dense_search("v-test", embedder.embed_query(question), config.dense_top_k)
    assert result.top_scores == {
        "bm25": max(score for _, score in bm25),
        "dense": max(score for _, score in dense),
        "rerank": max(candidate.rerank_score for candidate in result.pool),
    }


def test_top_scores_cover_only_the_retrievers_that_ran():
    assert set(make_retriever().retrieve("biometric data", mode="bm25").top_scores) == {"bm25"}
    degraded = make_retriever(embedder=FailingEmbedder()).retrieve("biometric data")
    assert set(degraded.top_scores) == {"bm25"}
    unranked = make_retriever(reranker=KeywordReranker(), config=RetrievalConfig()).retrieve(
        "biometric data", rerank=False
    )
    assert set(unranked.top_scores) == {"bm25", "dense"}
