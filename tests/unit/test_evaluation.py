import json
import math
import shlex
from collections import Counter
from dataclasses import replace
from itertools import count
from pathlib import Path

import numpy as np
import pytest
import yaml

import ragwatch.commands.eval as eval_command
import ragwatch.services as services
from ragwatch.cli import build_parser, main
from ragwatch.config import Settings
from ragwatch.corpus.chunk import ChunkerConfig
from ragwatch.evaluation.cache import load_embeddings_cache
from ragwatch.evaluation.dataset import DatasetError, load_golden, validate_labels
from ragwatch.evaluation.gate import GateError, compare_retrieval
from ragwatch.evaluation.metrics import average_scores, score_ranking
from ragwatch.evaluation.run import cached_embeddings, run_in_memory
from ragwatch.evaluation.synth import (
    OllamaQuestionWriter,
    SynthesisError,
    SynthesisResult,
    _quotas,
    lexical_check,
    synthesize,
)
from ragwatch.generation.providers.base import Completed, GenerationResult, ProviderError, Usage
from ragwatch.index.bm25 import BM25Index
from ragwatch.index.build import chunk_fingerprint, compute_index_version, load_corpus_chunks
from ragwatch.index.embed import HashingEmbedder
from ragwatch.index.loaded import bm25_tokens
from ragwatch.index.tokenize import tokenize
from ragwatch.retrieval.config import (
    RetrievalConfig,
    Timeouts,
    config_sha256,
    load_retrieval_config,
)
from tests.support.chunks import make_chunk
from tests.support.retrieval import (
    SAMPLE_CHUNKS,
    FailingEmbedder,
    KeywordReranker,
    SlowReranker,
    make_retriever,
)


def _chunk(ident, article, provisions, text):
    return replace(make_chunk(ident, article, text), article=article, provisions=provisions)


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_golden_loader_is_content_versioned_and_rejects_bad_labels(tmp_path):
    path = tmp_path / "curated.jsonl"
    row = {
        "id": "curated-001",
        "question": "Which rule applies?",
        "relevant_provisions": ["AI Act Art. 5(1)"],
        "should_refuse": False,
    }
    _write(path, [row])
    first = load_golden(tmp_path)
    assert len(first.questions) == 1
    assert first.questions[0].suite == "curated"
    assert len(first.version) == 64
    assert load_golden(tmp_path).version == first.version
    chunks = [_chunk("c1", "AI Act Art. 5", ("AI Act Art. 5(1)",), "Relevant text")]
    assert validate_labels(first, chunks) == {"AI Act Art. 5(1)": "AI Act Art. 5"}

    row["question"] = "Which rule applies to providers?"
    _write(path, [row])
    assert load_golden(tmp_path).version != first.version
    row["relevant_provisions"] = ["AI Act Art. 99(1)"]
    _write(path, [row])
    with pytest.raises(DatasetError, match="unknown provision"):
        validate_labels(load_golden(tmp_path), chunks)


def _golden_rows():
    return [
        {
            "id": "curated-001",
            "question": "Qu\u2019est-ce qu\u2019un syst\u00e8me d\u2019IA \u00e0 haut risque?",
            "relevant_provisions": ["AI Act Art. 6(1)", "AI Act Art. 6(2)"],
            "should_refuse": False,
        },
        {
            "id": "curated-002",
            "question": "Which rule covers personal data security?",
            "relevant_provisions": ["GDPR Art. 32(1)"],
            "should_refuse": False,
        },
    ]


def test_dataset_version_ignores_line_endings_and_byte_encoding(tmp_path):
    rows = _golden_rows()
    lf = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    # ASCII escapes, reversed key order, other separators, CRLF and a byte-order mark.
    escaped = b"".join(
        json.dumps(dict(reversed(row.items())), separators=(" , ", " : ")).encode("ascii") + b"\r\n"
        for row in rows
    )

    def version(name, data):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "curated.jsonl").write_bytes(data)
        golden = load_golden(directory)
        assert [item.question for item in golden.questions] == [row["question"] for row in rows]
        return golden.version

    expected = version("lf", lf)
    assert version("crlf", lf.replace(b"\n", b"\r\n")) == expected
    assert version("no-final-newline", lf.rstrip(b"\n")) == expected
    assert version("blank-lines", lf.replace(b"\n", b"\n\n")) == expected
    assert version("bom-escaped-reordered", b"\xef\xbb\xbf" + escaped) == expected


def test_dataset_version_changes_with_any_field_row_order_or_suite(tmp_path):
    directories = count()

    def version(rows, suite="curated"):
        directory = tmp_path / str(next(directories))
        directory.mkdir()
        _write(directory / f"{suite}.jsonl", rows)
        return load_golden(directory).version

    first, second = _golden_rows()
    base = version([first, second])
    assert version([first, second]) == base
    variants = [
        [dict(first, id="curated-009"), second],
        [dict(first, question="Which AI systems are high-risk?"), second],
        [dict(first, relevant_provisions=["AI Act Art. 6(1)"]), second],
        [dict(first, relevant_provisions=["AI Act Art. 6(2)", "AI Act Art. 6(1)"]), second],
        [dict(first, source_chunk_id="ai_act:art_6:0:0"), second],
        [second, first],
    ]
    versions = [version(rows) for rows in variants]
    assert len({base, *versions}) == len(variants) + 1
    assert version([first, second], suite="synthetic") != base


def test_golden_loader_splits_rows_on_newlines_only(tmp_path):
    question = "Which rule applies?\u2028Paragraph two\u2029and a NEL\x85here?"
    row = {
        "id": "curated-001",
        "question": question,
        "relevant_provisions": ["GDPR Art. 5(1)"],
        "should_refuse": False,
    }
    data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    (tmp_path / "curated.jsonl").write_bytes(data)
    assert [item.question for item in load_golden(tmp_path).questions] == [question]


def test_golden_loader_rejects_duplicate_ids_and_bad_refusal_rows(tmp_path):
    row = {
        "id": "duplicate",
        "question": "Can the corpus answer this?",
        "relevant_provisions": ["GDPR Art. 5(1)"],
        "should_refuse": False,
    }
    _write(tmp_path / "curated.jsonl", [row, row])
    with pytest.raises(DatasetError, match="duplicate id"):
        load_golden(tmp_path)
    _write(tmp_path / "curated.jsonl", [dict(row, should_refuse=True)])
    with pytest.raises(DatasetError, match="in-scope"):
        load_golden(tmp_path)


def test_golden_source_chunk_must_contain_a_relevant_provision(tmp_path):
    _write(
        tmp_path / "synthetic.jsonl",
        [
            {
                "id": "synthetic-001",
                "question": "Which security rule applies?",
                "relevant_provisions": ["GDPR Art. 32(1)"],
                "should_refuse": False,
                "source_chunk_id": "wrong",
            }
        ],
    )
    chunks = [
        _chunk("right", "GDPR Art. 32", ("GDPR Art. 32(1)",), "security rule"),
        _chunk("wrong", "GDPR Art. 5", ("GDPR Art. 5(1)",), "data quality"),
    ]
    with pytest.raises(DatasetError, match="no relevant provision"):
        validate_labels(load_golden(tmp_path), chunks)


def test_retrieval_scores_count_unique_relevant_provisions_and_articles():
    chunks = [
        _chunk("c0", "AI Act Art. 7", ("AI Act Art. 7(1)",), "Irrelevant"),
        _chunk("c1", "AI Act Art. 5", ("AI Act Art. 5(1)",), "First relevant"),
        _chunk("c2", "AI Act Art. 5", ("AI Act Art. 5(1)",), "Duplicate split"),
        _chunk("c3", "GDPR Art. 9", ("GDPR Art. 9(2)",), "Second relevant"),
    ]
    labels = validate_labels_for_test(chunks)
    result = score_ranking({"AI Act Art. 5(1)", "GDPR Art. 9(2)"}, chunks, labels, chunks)
    assert result.provision.recall_at == {1: 0.0, 3: 0.5, 5: 1.0, 10: 1.0}
    assert result.article.recall_at == result.provision.recall_at
    assert result.provision.mrr_at_10 == 0.5
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(5)
    expected_idcg = 1 + 1 / math.log2(3)
    assert result.provision.ndcg_at_10 == pytest.approx(expected_dcg / expected_idcg)
    assert result.article.ndcg_at_10 == pytest.approx(result.provision.ndcg_at_10)


def test_ndcg_gain_counts_newly_covered_labels_against_the_best_corpus_ranking():
    both = _chunk("both", "A", ("A(1)", "A(2)"), "Both paragraphs")
    first = _chunk("first", "A", ("A(1)",), "First paragraph")
    second = _chunk("second", "A", ("A(2)",), "Second paragraph")
    other = _chunk("other", "B", ("B(1)",), "Another article")
    corpus = [both, first, second, other]
    labels = validate_labels_for_test(corpus)
    pair, triple = {"A(1)", "A(2)"}, {"A(1)", "A(2)", "B(1)"}

    def ndcg(gold, ranking, chunks=corpus):
        return score_ranking(gold, ranking, labels, chunks).provision.ndcg_at_10

    perfect = score_ranking(pair, [both], labels, corpus)
    assert perfect.provision.recall_at[1] == 1.0
    assert perfect.provision.ndcg_at_10 == pytest.approx(1.0)
    assert perfect.article.ndcg_at_10 == pytest.approx(1.0)
    assert ndcg(pair, [both, first, second]) == pytest.approx(1.0)  # repeats earn nothing
    two_singles = (1 + 1 / math.log2(3)) / 2  # the ideal ranking covers both labels at rank 1
    assert ndcg(pair, [first, second]) == pytest.approx(two_singles)
    assert ndcg(pair, [first, both]) == pytest.approx(two_singles)
    assert ndcg(pair, [other, both]) == pytest.approx(2 / math.log2(3) / 2)
    assert ndcg(triple, [other, both]) == pytest.approx(
        (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    )
    # Without a chunk that holds both labels, consecutive single-label chunks are ideal.
    assert ndcg(pair, [first, second], [first, second, other]) == pytest.approx(1.0)
    # A ranked chunk that the corpus argument lacks still bounds the ideal.
    assert ndcg(pair, [both], [first, second]) == pytest.approx(1.0)
    assert ndcg(pair, []) == 0.0
    many = [_chunk(f"c{i}", f"X{i}", (f"X{i}(1)",), "text") for i in range(12)]
    gold = {chunk.provisions[0] for chunk in many}
    scores = score_ranking(gold, many[:10], validate_labels_for_test(many), many)
    assert scores.provision.ndcg_at_10 == pytest.approx(1.0)


def test_ideal_dcg_uses_the_closed_form_unless_a_chunk_holds_several_gold_labels(monkeypatch):
    from ragwatch.evaluation import metrics

    for n in range(1, 13):  # both paths agree whenever every chunk holds one gold label
        searched = metrics._searched_ideal_dcg({1 << i for i in range(n)}, n)
        assert searched == pytest.approx(metrics._binary_ideal_dcg(n))
    gold = {f"L{i}" for i in range(12)}
    singles = [(label,) for label in sorted(gold)]

    def no_search(masks, n_labels):
        raise AssertionError("the exact search ran")

    monkeypatch.setattr(metrics, "_searched_ideal_dcg", no_search)
    expected = sum(1 / math.log2(rank + 1) for rank in range(1, 11))
    assert metrics._ideal_dcg(gold, [*singles, ("L0", "other")]) == pytest.approx(expected)
    with pytest.raises(AssertionError, match="exact search"):
        metrics._ideal_dcg(gold, [*singles, ("L0", "L1")])


def test_golden_loader_caps_labels_per_row(tmp_path):
    labels = [f"GDPR Art. 5({i})" for i in range(1, 14)]
    row = {"id": "wide", "question": "Which rules apply?", "should_refuse": False}
    _write(tmp_path / "curated.jsonl", [{**row, "relevant_provisions": labels[:12]}])
    assert len(load_golden(tmp_path).questions[0].relevant_provisions) == 12
    _write(tmp_path / "curated.jsonl", [{**row, "relevant_provisions": labels}])
    with pytest.raises(DatasetError, match="at most 12"):
        load_golden(tmp_path)


def validate_labels_for_test(chunks):
    return {key: chunk.article for chunk in chunks for key in chunk.provisions}


def test_average_scores_is_macro_average_and_rejects_empty_input():
    corpus = [
        _chunk(f"c{i}", "GDPR Art. 5", (f"GDPR Art. 5({i})",), "Principles") for i in range(1, 5)
    ] + [_chunk("c6", "GDPR Art. 6", ("GDPR Art. 6(1)",), "Lawfulness")]
    labels = validate_labels_for_test(corpus)
    wide = score_ranking({f"GDPR Art. 5({i})" for i in range(1, 5)}, corpus[:1], labels, corpus)
    narrow = score_ranking({"GDPR Art. 6(1)"}, corpus[4:], labels, corpus)
    assert (wide.provision.recall_at[1], narrow.provision.recall_at[1]) == (0.25, 1.0)
    # Macro: (0.25 + 1.0) / 2. A micro average over labels would give 2 / 5 = 0.4.
    assert average_scores([wide, narrow]).provision.recall_at[1] == 0.625
    miss = score_ranking({"GDPR Art. 6(1)"}, [], labels, corpus)
    assert average_scores([narrow, miss]).article.mrr_at_10 == 0.5
    with pytest.raises(ValueError, match="at least one"):
        average_scores([])


def test_bm25_runner_scores_a_small_corpus(tmp_path):
    _write(
        tmp_path / "curated.jsonl",
        [
            {
                "id": "one",
                "question": "Which rule covers personal data security?",
                "relevant_provisions": ["GDPR Art. 32(1)"],
                "should_refuse": False,
            }
        ],
    )
    golden = load_golden(tmp_path)
    chunks = [
        _chunk("gdpr", "GDPR Art. 32", ("GDPR Art. 32(1)",), "personal data security"),
        _chunk("ai", "AI Act Art. 5", ("AI Act Art. 5(1)",), "emotion recognition"),
    ]
    run = run_in_memory(golden, chunks, index_version="test", config=RetrievalConfig(), mode="bm25")
    assert run["retriever"] == "bm25"
    assert run["score_kind"] == "bm25"
    assert run["index_version"] == "test"
    assert run["summary"]["provision"]["recall_at"]["5"] == 1.0
    assert run["questions"][0]["top_chunk_ids"][0] == "gdpr"


def test_bm25_ablation_runs_through_the_serving_retriever(tmp_path):
    _write(
        tmp_path / "curated.jsonl",
        [
            {
                "id": "emotion",
                "question": "Is emotion recognition in the workplace prohibited?",
                "relevant_provisions": ["AI Act Art. 5(1)"],
                "should_refuse": False,
            },
            {
                "id": "persons",
                "question": "Which rules protect a natural person interacting with AI systems?",
                "relevant_provisions": ["AI Act Art. 50(1)"],
                "should_refuse": False,
            },
        ],
    )
    golden = load_golden(tmp_path)
    index = BM25Index.build([(chunk.id, bm25_tokens(chunk)) for chunk in SAMPLE_CHUNKS])
    default = run_in_memory(
        golden,
        SAMPLE_CHUNKS,
        index_version="test",
        config=RetrievalConfig(reranker="none"),
        mode="bm25",
    )
    assert default["score_kind"] == "bm25"
    for row in default["questions"]:
        # The same ranking and scores as a plain BM25 top 10, produced by the serving stages.
        ranking = list(zip(row["top_chunk_ids"], row["top_scores"], strict=True))
        assert ranking == index.search(tokenize(row["question"]), 10)
        assert set(row["stage_seconds"]) == {"bm25_search", "fuse"}
    assert max(len(row["top_chunk_ids"]) for row in default["questions"]) > 2

    small_pool = RetrievalConfig(reranker="none", pool_size=2)
    serving = make_retriever(config=small_pool)
    report = run_in_memory(
        golden, SAMPLE_CHUNKS, index_version="test", config=small_pool, mode="bm25"
    )
    for row in report["questions"]:
        result = serving.retrieve(row["question"], mode="bm25")
        assert row["top_chunk_ids"] == [item.chunk.id for item in result.candidates]
        assert row["top_scores"] == [item.bm25_score for item in result.candidates]
        assert len(row["top_chunk_ids"]) <= 2


def test_eval_command_runs_against_the_pinned_corpus_without_services(
    tmp_path, monkeypatch, capsys
):
    # Without .env, so that a RAGWATCH_MLFLOW_URL set there cannot send this run to MLflow.
    monkeypatch.setattr(eval_command, "Settings", lambda: Settings(_env_file=None))
    golden = tmp_path / "golden"
    golden.mkdir()
    _write(
        golden / "curated.jsonl",
        [
            {
                "id": "article-5",
                "question": "Which AI practices are prohibited under Article 5?",
                "relevant_provisions": ["AI Act Art. 5(1)"],
                "should_refuse": False,
            }
        ],
    )
    output = tmp_path / "run.json"
    assert main(["eval", "run", "--golden-dir", str(golden), "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["retriever"] == "bm25"
    assert report["n_questions"] == 1
    assert len(report["index_version"]) == 12
    assert report["parameters"]["suites"] == ["curated"]
    assert report["parameters"]["rerank_timeout_s"] is None  # the CLI default of 20 s is unused
    assert report["summary"]["article"]["recall_at"]["10"] == 1.0
    assert "evaluation written to" in capsys.readouterr().out


def test_shipped_golden_labels_resolve_in_pinned_corpus():
    root = Path(__file__).parents[2]
    golden = load_golden(root / "eval" / "golden")
    assert len(golden.questions) == 150
    assert sum(item.should_refuse for item in golden.questions) == 10
    _, chunks = load_corpus_chunks(root / "data" / "corpus", ChunkerConfig())
    validate_labels(golden, chunks)
    by_id = {chunk.id: chunk for chunk in chunks}
    assert Counter(
        by_id[item.source_chunk_id].kind for item in golden.questions if item.suite == "synthetic"
    ) == {"article": 70, "annex": 15, "recital": 15}


def test_out_of_scope_rows_do_not_enter_retrieval_average(tmp_path):
    _write(
        tmp_path / "curated.jsonl",
        [
            {
                "id": "in",
                "question": "Which rule covers personal data?",
                "relevant_provisions": ["GDPR Art. 5(1)"],
                "should_refuse": False,
            }
        ],
    )
    _write(
        tmp_path / "out_of_scope.jsonl",
        [
            {
                "id": "out",
                "question": "How do I bake bread?",
                "relevant_provisions": [],
                "should_refuse": True,
            }
        ],
    )
    golden = load_golden(tmp_path)
    chunks = [_chunk("c1", "GDPR Art. 5", ("GDPR Art. 5(1)",), "personal data rule")]
    report = run_in_memory(
        golden, chunks, index_version="test", config=RetrievalConfig(), mode="bm25"
    )
    assert report["n_total"] == 2
    assert report["n_questions"] == 1
    assert report["questions"][1]["scores"] is None


def test_dense_and_hybrid_ablation_use_real_ranking_code(tmp_path):
    _write(
        tmp_path / "curated.jsonl",
        [
            {
                "id": "one",
                "question": "Which rule covers personal data security?",
                "relevant_provisions": ["GDPR Art. 32(1)"],
                "should_refuse": False,
            }
        ],
    )
    golden = load_golden(tmp_path)
    chunks = [
        _chunk("gdpr", "GDPR Art. 32", ("GDPR Art. 32(1)",), "personal data security"),
        _chunk("ai", "AI Act Art. 5", ("AI Act Art. 5(1)",), "emotion recognition"),
    ]
    embedder = HashingEmbedder()
    vectors = embedder.embed_documents([chunk.embedding_text() for chunk in chunks])
    for mode in ("dense", "hybrid"):
        report = run_in_memory(
            golden,
            chunks,
            index_version="test",
            embeddings=vectors,
            embedder=embedder,
            config=RetrievalConfig(reranker="none"),
            mode=mode,
        )
        assert report["retriever"] == mode
        assert report["score_kind"] == ("cosine" if mode == "dense" else "rrf")
        assert report["summary"]["article"]["recall_at"]["5"] == 1.0
        assert report["questions"][0]["top_chunk_ids"][0] == "gdpr"
        if mode == "dense":
            assert report["questions"][0]["top_scores"][0] == pytest.approx(
                float(np.dot(vectors[0], embedder.embed_query(golden.questions[0].question)))
            )
        else:
            question = report["questions"][0]
            assert {"bm25_search", "dense_search"} <= set(question["stage_seconds"])
            # Rank 1 in both the BM25 and the dense list: 1/61 + 1/61 with RRF k = 60.
            assert question["top_scores"][0] == pytest.approx(2 / 61)


def test_reports_record_parameters_and_rerank_latency(tmp_path):
    _write(
        tmp_path / "curated.jsonl",
        [
            {
                "id": "one",
                "question": "Which rule covers personal data security?",
                "relevant_provisions": ["GDPR Art. 32(1)"],
                "should_refuse": False,
            }
        ],
    )
    _write(
        tmp_path / "out_of_scope.jsonl",
        [
            {
                "id": "out",
                "question": "How do I bake bread?",
                "relevant_provisions": [],
                "should_refuse": True,
            }
        ],
    )
    golden = load_golden(tmp_path)
    chunks = [
        _chunk("gdpr", "GDPR Art. 32", ("GDPR Art. 32(1)",), "personal data security"),
        _chunk("ai", "AI Act Art. 5", ("AI Act Art. 5(1)",), "emotion recognition"),
    ]
    embedder = HashingEmbedder()
    config = RetrievalConfig(
        bm25_k1=1.5,
        bm25_b=0.5,
        bm25_top_k=40,
        dense_top_k=45,
        rrf_k=50,
        pool_size=20,
        reranker="none",
        context_k=6,
        rerank_variant="int8",
        rerank_max_length=256,
        rerank_batch_size=8,
        timeouts=Timeouts(rerank_s=0.01),
    )
    common = {
        "index_version": "test",
        "config": config,
        "embeddings": embedder.embed_documents([chunk.embedding_text() for chunk in chunks]),
        "embedder": embedder,
    }
    report = run_in_memory(
        golden,
        chunks,
        mode="hybrid-minilm",
        reranker=SlowReranker(0.02),
        rerank_timeout_s=20.0,
        **common,
    )
    assert report["parameters"] == {
        "index_version": "test",
        "n_chunks": 2,
        "dataset_version": golden.version,
        "suites": ["curated", "out_of_scope"],
        "retrieval_config": None,  # the config did not come from a file
        "bm25_k1": 1.5,
        "bm25_b": 0.5,
        "bm25_top_k": 40,
        "dense_top_k": 45,
        "rrf_k": 50,
        "pool_size": 20,
        "context_k": 10,
        "reranker": "slow",
        "rerank_variant": "int8",
        "rerank_max_length": 256,
        "rerank_batch_size": 8,
        "rerank_timeout_s": 20.0,
        "serving_rerank_timeout_s": 0.01,
        "config_sha256": config_sha256(config),  # of the config as given, before eval overrides
        "embeddings": "online",  # the vectors given to run_in_memory, not a cache
    }
    assert report["config_sha256"] == config_sha256(config)
    scored, refused = report["questions"]
    assert scored["rerank_seconds"] >= 0.02
    assert refused["rerank_seconds"] >= 0.02
    # Like mean_retrieval_ms, the summary covers the scored questions.
    seconds = scored["rerank_seconds"]
    assert report["rerank_latency_s"] == pytest.approx(
        {"p50": seconds, "p95": seconds, "max": seconds, "over_serving_timeout": 1}
    )

    class ConfiguredReranker(SlowReranker):
        variant, max_length, batch_size = "fp32", 128, 4

    configured = run_in_memory(
        golden,
        chunks,
        mode="hybrid-minilm",
        reranker=ConfiguredReranker(0.0),
        rerank_timeout_s=20.0,
        **common,
    )
    # A reranker that exposes its settings is recorded as built, not as configured.
    assert (
        configured["parameters"]["rerank_variant"],
        configured["parameters"]["rerank_max_length"],
        configured["parameters"]["rerank_batch_size"],
    ) == ("fp32", 128, 4)
    hybrid = run_in_memory(golden, chunks, mode="hybrid", **common)
    assert hybrid["parameters"]["reranker"] == "none"
    for key in ("rerank_variant", "rerank_max_length", "rerank_batch_size"):
        assert hybrid["parameters"][key] is None  # no rerank, so no reranker settings apply
    assert hybrid["parameters"]["rerank_timeout_s"] is None  # no rerank, so no timeout applies
    assert hybrid["parameters"]["serving_rerank_timeout_s"] == 0.01
    assert hybrid["questions"][0]["rerank_seconds"] is None
    assert hybrid["rerank_latency_s"] is None
    cached = {"cache": "eval/cache", "chunks.npy": "1" * 64, "questions.npy": "2" * 64}
    assert (
        run_in_memory(golden, chunks, mode="hybrid", embeddings_source=cached, **common)[
            "parameters"
        ]["embeddings"]
        == cached
    )
    bm25 = run_in_memory(golden, chunks, mode="bm25", embeddings_source=cached, **common)
    assert bm25["parameters"]["embeddings"] == "none"  # BM25 uses no vectors


def test_reports_summarize_each_scored_suite(tmp_path):
    def row(ident, question, provision):
        return {
            "id": ident,
            "question": question,
            "relevant_provisions": [provision],
            "should_refuse": False,
        }

    _write(
        tmp_path / "curated.jsonl",
        [
            row("c1", "Which rule covers personal data security?", "GDPR Art. 32(1)"),
            row("c2", "Is emotion recognition at work allowed?", "GDPR Art. 32(1)"),
        ],
    )
    _write(
        tmp_path / "synthetic.jsonl",
        [row("s1", "Is emotion recognition prohibited?", "AI Act Art. 5(1)")],
    )
    _write(
        tmp_path / "out_of_scope.jsonl",
        [
            {
                "id": "out",
                "question": "How do I bake bread?",
                "relevant_provisions": [],
                "should_refuse": True,
            }
        ],
    )
    chunks = [
        _chunk("gdpr", "GDPR Art. 32", ("GDPR Art. 32(1)",), "personal data security"),
        _chunk("ai", "AI Act Art. 5", ("AI Act Art. 5(1)",), "emotion recognition prohibited"),
    ]
    report = run_in_memory(
        load_golden(tmp_path), chunks, index_version="test", config=RetrievalConfig(), mode="bm25"
    )
    # Out-of-scope rows are not scored, so that suite has no summary.
    assert sorted(report["suite_summary"]) == ["curated", "synthetic"]

    def mean(rows, level, name):
        return sum(scores[level][name] for scores in rows) / len(rows)

    by_suite = {"curated": [], "synthetic": []}
    for question in report["questions"]:
        if question["scores"] is not None:
            by_suite[question["suite"]].append(question["scores"])
    assert report["suite_summary"]["curated"] != report["suite_summary"]["synthetic"]
    for suite, rows in by_suite.items():
        summary = report["suite_summary"][suite]
        for level in ("provision", "article"):
            assert summary[level]["mrr_at_10"] == pytest.approx(mean(rows, level, "mrr_at_10"))
            assert summary[level]["ndcg_at_10"] == pytest.approx(mean(rows, level, "ndcg_at_10"))
            assert summary[level]["recall_at"]["5"] == pytest.approx(
                sum(scores[level]["recall_at"]["5"] for scores in rows) / len(rows)
            )
    combined = by_suite["curated"] + by_suite["synthetic"]
    assert report["summary"]["article"]["mrr_at_10"] == pytest.approx(
        mean(combined, "article", "mrr_at_10")
    )


def test_degraded_retrieval_aborts_an_evaluation_run(tmp_path):
    _write(
        tmp_path / "curated.jsonl",
        [
            {
                "id": "one",
                "question": "Which rule covers personal data security?",
                "relevant_provisions": ["GDPR Art. 32(1)"],
                "should_refuse": False,
            }
        ],
    )
    golden = load_golden(tmp_path)
    chunks = [
        _chunk("gdpr", "GDPR Art. 32", ("GDPR Art. 32(1)",), "personal data security"),
        _chunk("ai", "AI Act Art. 5", ("AI Act Art. 5(1)",), "emotion recognition"),
    ]
    vectors = HashingEmbedder().embed_documents([chunk.embedding_text() for chunk in chunks])
    with pytest.raises(RuntimeError, match="dense_skipped"):
        run_in_memory(
            golden,
            chunks,
            index_version="test",
            embeddings=vectors,
            embedder=FailingEmbedder(),
            config=RetrievalConfig(reranker="none"),
            mode="dense",
        )
    with pytest.raises(RuntimeError, match="rerank_skipped"):
        run_in_memory(
            golden,
            chunks,
            index_version="test",
            embeddings=vectors,
            embedder=HashingEmbedder(),
            config=RetrievalConfig(reranker="none", timeouts=Timeouts(rerank_s=0.01)),
            mode="hybrid-minilm",
            reranker=SlowReranker(0.2),
        )


class _CountingEmbedder(HashingEmbedder):
    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return super().embed_documents(texts)


def test_embedding_cache_is_keyed_by_index_version(tmp_path):
    chunks = [_chunk("one", "GDPR Art. 32", ("GDPR Art. 32(1)",), "personal data")]
    embedder = _CountingEmbedder()
    first = cached_embeddings(chunks, embedder, tmp_path, "version-one")
    second = cached_embeddings(chunks, embedder, tmp_path, "version-one")
    assert embedder.calls == 1
    assert (first == second).all()
    cached_embeddings(chunks, embedder, tmp_path, "version-two")
    assert embedder.calls == 2


def test_embedding_cache_regenerates_a_corrupt_or_mismatched_file(tmp_path):
    chunks = [
        _chunk("one", "GDPR Art. 32", ("GDPR Art. 32(1)",), "personal data"),
        _chunk("two", "GDPR Art. 33", ("GDPR Art. 33(1)",), "breach notification"),
    ]
    embedder = _CountingEmbedder()
    path = tmp_path / "version-one.npy"
    path.write_bytes(b"not a numpy file")
    matrix = cached_embeddings(chunks, embedder, tmp_path, "version-one")
    assert matrix.shape == (2, 1024)
    assert np.array_equal(np.load(path), matrix)
    np.save(path, np.zeros((1, 1024), dtype=np.float32))  # vectors of another chunk list
    assert np.array_equal(cached_embeddings(chunks, embedder, tmp_path, "version-one"), matrix)
    assert np.array_equal(np.load(path), matrix)
    assert embedder.calls == 2


def test_minilm_ablation_uses_the_reranker_even_if_serving_config_disables_it(tmp_path):
    _write(
        tmp_path / "curated.jsonl",
        [
            {
                "id": "one",
                "question": "personal data security",
                "relevant_provisions": ["GDPR Art. 32(1)"],
                "should_refuse": False,
            }
        ],
    )
    chunks = [
        _chunk("gdpr", "GDPR Art. 32", ("GDPR Art. 32(1)",), "personal data security"),
        _chunk("ai", "AI Act Art. 5", ("AI Act Art. 5(1)",), "emotion recognition"),
    ]

    class ReverseReranker:
        name = "minilm"

        def score(self, query, passages):
            return np.arange(len(passages), dtype=np.float32)

    embedder = HashingEmbedder()
    vectors = embedder.embed_documents([chunk.embedding_text() for chunk in chunks])
    report = run_in_memory(
        load_golden(tmp_path),
        chunks,
        index_version="test",
        embeddings=vectors,
        embedder=embedder,
        config=RetrievalConfig(reranker="none"),
        mode="hybrid-minilm",
        reranker=ReverseReranker(),
    )
    assert report["questions"][0]["top_chunk_ids"][0] == "ai"
    assert report["score_kind"] == "cross_encoder"


def test_eval_cli_dense_runs_without_postgres_or_ollama(tmp_path, monkeypatch):
    root = Path(__file__).parents[2]
    golden = tmp_path / "golden"
    golden.mkdir()
    _write(
        golden / "curated.jsonl",
        [
            {
                "id": "one",
                "question": "Which AI practices are prohibited?",
                "relevant_provisions": ["AI Act Art. 5(1)"],
                "should_refuse": False,
            }
        ],
    )
    settings = Settings(
        _env_file=None,
        embedder="hashing",
        corpus_dir=root / "data" / "corpus",
        retrieval_config=root / "config" / "retrieval.yaml",
    )
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "dense.json"
    assert (
        main(
            [
                "eval",
                "run",
                "--retriever",
                "dense",
                "--golden-dir",
                str(golden),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["retriever"] == "dense"
    assert report["n_questions"] == 1
    assert list((tmp_path / ".cache" / "eval").glob("*.npy"))


def test_eval_run_notes_a_rerank_timeout_that_differs_from_serving(tmp_path, monkeypatch, capsys):
    root = Path(__file__).parents[2]
    golden = tmp_path / "golden"
    golden.mkdir()
    _write(
        golden / "curated.jsonl",
        [
            {
                "id": "one",
                "question": "Which AI practices are prohibited?",
                "relevant_provisions": ["AI Act Art. 5(1)"],
                "should_refuse": False,
            }
        ],
    )
    settings = Settings(
        _env_file=None,
        embedder="hashing",
        corpus_dir=root / "data" / "corpus",
        retrieval_config=root / "config" / "retrieval.yaml",
    )
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    monkeypatch.setattr(
        services, "build_reranker", lambda name, cache_dir, **options: KeywordReranker()
    )
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "minilm.json"
    command = [
        "eval",
        "run",
        "--retriever",
        "hybrid-minilm",
        "--golden-dir",
        str(golden),
        "--output",
        str(output),
    ]
    assert main(command) == 0
    assert "20 s evaluation rerank timeout; serving uses 2 s" in capsys.readouterr().err
    parameters = json.loads(output.read_text(encoding="utf-8"))["parameters"]
    assert (parameters["rerank_timeout_s"], parameters["serving_rerank_timeout_s"]) == (20.0, 2.0)
    assert main([*command, "--rerank-timeout-s", "2"]) == 0
    assert "rerank timeout" not in capsys.readouterr().err


def test_eval_run_uses_and_records_an_alternative_retrieval_config(tmp_path, monkeypatch):
    root = Path(__file__).parents[2]
    golden = tmp_path / "golden"
    golden.mkdir()
    _write(golden / "curated.jsonl", [_EVAL_ROW])
    serving = root / "config" / "retrieval.yaml"
    settings = Settings(
        _env_file=None,
        embedder="hashing",
        corpus_dir=root / "data" / "corpus",
        retrieval_config=serving,
    )
    alternative = tmp_path / "variant.yaml"
    alternative.write_text(
        "fusion: {rrf_k: 60, pool_size: 12}\n"
        "rerank: {model: none, variant: fp32, max_length: 128, batch_size: 5}\n"
        "timeouts_s: {rerank: 1.5}\n",
        encoding="utf-8",
    )
    built = []
    pool_sizes = []

    class RecordingReranker(KeywordReranker):
        def score(self, query, passages):
            pool_sizes.append(len(passages))
            return super().score(query, passages)

    def recording_build(name, cache_dir, **options):
        built.append((name, options))
        return RecordingReranker()

    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    monkeypatch.setattr(services, "build_reranker", recording_build)
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "run.json"
    command = ["eval", "run", "--retriever", "hybrid-minilm", "--golden-dir", str(golden)]
    command += ["--output", str(output)]
    assert main([*command, "--retrieval-config", str(alternative)]) == 0
    parameters = json.loads(output.read_text(encoding="utf-8"))["parameters"]
    assert parameters["retrieval_config"] == alternative.as_posix()
    assert (parameters["pool_size"], parameters["serving_rerank_timeout_s"]) == (12, 1.5)
    assert (
        parameters["rerank_variant"],
        parameters["rerank_max_length"],
        parameters["rerank_batch_size"],
    ) == ("fp32", 128, 5)
    assert built == [("minilm", {"variant": "fp32", "max_length": 128, "batch_size": 5})]
    assert pool_sizes == [12]
    assert main(command) == 0  # without the option, the serving config applies
    parameters = json.loads(output.read_text(encoding="utf-8"))["parameters"]
    assert parameters["retrieval_config"] == serving.as_posix()
    assert (parameters["pool_size"], parameters["serving_rerank_timeout_s"]) == (20, 2.0)
    assert built[1] == ("minilm", {"variant": "int8", "max_length": 256, "batch_size": 16})
    assert pool_sizes == [12, 20]


_EVAL_ROW = {
    "id": "one",
    "question": "Which AI practices are prohibited?",
    "relevant_provisions": ["AI Act Art. 5(1)"],
    "should_refuse": False,
}


_INVALID_ROWS = {
    "invalid-json": b'{"id": "one", ',
    "not-utf8": b"\xff\xfe{}\n",
    "unknown-label": (
        json.dumps({**_EVAL_ROW, "relevant_provisions": ["AI Act Art. 999(1)"]}) + "\n"
    ).encode(),
    "deep-golden-row": b"[" * 100_000 + b"]" * 100_000 + b"\n",
}
_INVALID_CONFIGS = {
    "bad-config-value": b"bm25: {top_k: 0}\n",
    "broken-yaml": b"bm25: [\n",
    "rerank-without-value": b"rerank:\n",
    "empty-k1": b"bm25:\n  k1:\n",
    "scalar-section": b"bm25: 5\n",
    "list-config": b"- bm25\n",
    "list-k1": b"bm25: {k1: [1]}\n",
}
_INVALID_MANIFESTS = {
    "empty-manifest": b"{}\n",
    "manifest-entry-fields": b'{"entries": [{"slug": "ai_act"}]}\n',
}


@pytest.mark.parametrize(
    "kind",
    [
        *_INVALID_ROWS,
        "missing-suite",
        *_INVALID_CONFIGS,
        "missing-corpus",
        *_INVALID_MANIFESTS,
        "unwritable-output",
    ],
)
def test_eval_run_reports_invalid_input_in_one_line(tmp_path, monkeypatch, capsys, kind):
    root = Path(__file__).parents[2]
    golden = tmp_path / "golden"
    golden.mkdir()
    row = _INVALID_ROWS.get(kind, (json.dumps(_EVAL_ROW) + "\n").encode())
    (golden / "curated.jsonl").write_bytes(row)
    config = tmp_path / "retrieval.yaml"
    serving = (root / "config" / "retrieval.yaml").read_bytes()
    config.write_bytes(_INVALID_CONFIGS.get(kind, serving))
    corpus = root / "data" / "corpus"
    if kind == "missing-corpus":
        corpus = tmp_path / "no-corpus"
    elif kind in _INVALID_MANIFESTS:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "manifest.json").write_bytes(_INVALID_MANIFESTS[kind])
    settings = Settings(
        _env_file=None, embedder="hashing", corpus_dir=corpus, retrieval_config=config
    )
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    monkeypatch.chdir(tmp_path)
    output = tmp_path if kind == "unwritable-output" else tmp_path / "run.json"
    command = ["eval", "run", "--golden-dir", str(golden), "--output", str(output)]
    if kind == "missing-suite":
        command += ["--suite", "nope"]
    assert main(command) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert not (tmp_path / "run.json").exists()


def test_eval_run_reports_degraded_retrieval_in_one_line(tmp_path, monkeypatch, capsys):
    root = Path(__file__).parents[2]
    golden = tmp_path / "golden"
    golden.mkdir()
    _write(golden / "curated.jsonl", [_EVAL_ROW])
    settings = Settings(
        _env_file=None,
        embedder="hashing",
        corpus_dir=root / "data" / "corpus",
        retrieval_config=root / "config" / "retrieval.yaml",
    )
    monkeypatch.setattr(eval_command, "Settings", lambda: settings)
    monkeypatch.setattr(eval_command, "make_embedder", lambda *args, **kwargs: FailingEmbedder())
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "run.json"
    command = ["eval", "run", "--retriever", "dense", "--golden-dir", str(golden)]
    assert main([*command, "--output", str(output)]) == 1
    assert capsys.readouterr().err == "error: dense retrieval degraded on one: dense_skipped\n"
    assert not output.exists()


def test_retrieval_gate_rejects_a_broken_retriever_and_requires_same_dataset():
    def report(recall, mrr, dataset="abc"):
        return {
            "retriever": "hybrid",
            "dataset_version": dataset,
            "index_version": "cd8703cabd64",
            "config_sha256": "c" * 64,
            "n_questions": 40,
            "summary": {"article": {"recall_at": {"5": recall}, "mrr_at_10": mrr}},
        }

    baseline = report(0.9, 0.8)
    assert compare_retrieval(report(0.88, 0.78), baseline).passed
    broken = compare_retrieval(report(0.7, 0.7), baseline)
    assert not broken.passed
    assert set(broken.failures) == {"article_recall_at_5", "article_mrr_at_10"}
    with pytest.raises(GateError, match="dataset version"):
        compare_retrieval(report(0.9, 0.8, dataset="new"), baseline)
    with pytest.raises(GateError, match="question count"):
        compare_retrieval({**report(0.9, 0.8), "n_questions": 39}, baseline)


def test_eval_gate_command_fails_on_a_deliberately_broken_retriever(tmp_path, capsys):
    baseline = {
        "retriever": "hybrid",
        "dataset_version": "abc",
        "index_version": "cd8703cabd64",
        "config_sha256": "c" * 64,
        "n_questions": 40,
        "summary": {"article": {"recall_at": {"5": 0.90}, "mrr_at_10": 0.80}},
    }
    broken = {
        **baseline,
        "summary": {"article": {"recall_at": {"5": 0.50}, "mrr_at_10": 0.50}},
    }
    baseline_path, run_path = tmp_path / "baseline.json", tmp_path / "run.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    run_path.write_text(json.dumps(broken), encoding="utf-8")
    assert main(["eval", "gate", "--run", str(run_path), "--baseline", str(baseline_path)]) == 1
    assert json.loads(capsys.readouterr().out)["passed"] is False


def _gate_report(recall=0.9, mrr=0.8, **fields):
    return {
        "retriever": "hybrid",
        "dataset_version": "abc",
        "index_version": "cd8703cabd64",
        "config_sha256": "c" * 64,
        "n_questions": 40,
        "summary": {"article": {"recall_at": {"5": recall}, "mrr_at_10": mrr}},
        **fields,
    }


def test_retrieval_gate_requires_the_same_index_and_retrieval_config():
    baseline = _gate_report()
    with pytest.raises(GateError, match="index version differs from baseline"):
        compare_retrieval(_gate_report(index_version="0123456789ab"), baseline)
    with pytest.raises(GateError, match="config hash differs from baseline"):
        compare_retrieval(_gate_report(config_sha256="d" * 64), baseline)
    for key, label in (("index_version", "index version"), ("config_sha256", "config hash")):
        missing = {name: value for name, value in baseline.items() if name != key}
        for current, approved in ((missing, baseline), (baseline, missing)):
            with pytest.raises(GateError, match=f"{label} is missing"):
                compare_retrieval(current, approved, allow_config_change=True)


def test_each_override_admits_only_its_own_change():
    baseline = _gate_report()
    other_config = _gate_report(config_sha256="d" * 64)
    other_retriever = _gate_report(0.7, 0.7, retriever="bm25")
    result = compare_retrieval(other_config, baseline, allow_config_change=True)
    assert result.passed and result.config_changes == ("config_sha256",)
    result = compare_retrieval(other_retriever, baseline, allow_retriever_change=True)
    assert not result.passed and result.config_changes == ("retriever",)
    with pytest.raises(GateError, match="retriever differs"):
        compare_retrieval(other_retriever, baseline, allow_config_change=True)
    with pytest.raises(GateError, match="config hash differs"):
        compare_retrieval(other_config, baseline, allow_retriever_change=True)
    both = _gate_report(retriever="bm25", config_sha256="d" * 64)
    flags = {"allow_config_change": True, "allow_retriever_change": True}
    assert compare_retrieval(both, baseline, **flags).config_changes == (
        "retriever",
        "config_sha256",
    )
    assert compare_retrieval(baseline, baseline, **flags).config_changes == ()
    # The data and the index must still match.
    for fields in ({"dataset_version": "new"}, {"index_version": "0123456789ab"}):
        with pytest.raises(GateError, match="differs from baseline"):
            compare_retrieval(_gate_report(**fields), baseline, **flags)


def test_eval_gate_command_allows_a_reviewed_config_change(tmp_path, capsys):
    baseline_path, run_path = tmp_path / "baseline.json", tmp_path / "run.json"
    baseline_path.write_text(json.dumps(_gate_report()), encoding="utf-8")
    run_path.write_text(json.dumps(_gate_report(config_sha256="d" * 64)), encoding="utf-8")
    command = ["eval", "gate", "--run", str(run_path), "--baseline", str(baseline_path)]
    assert main(command) == 2
    assert "config hash differs from baseline" in capsys.readouterr().err
    assert main([*command, "--allow-retriever-change"]) == 2  # not the change it admits
    capsys.readouterr()
    assert main([*command, "--allow-config-change"]) == 0
    captured = capsys.readouterr()
    verdict = json.loads(captured.out)
    assert verdict["passed"] is True and verdict["config_changes"] == ["config_sha256"]
    assert captured.err == "note: compared despite a different config_sha256, as allowed\n"
    # A weaker retriever, admitted as such, is a regression: the CI self-test relies on it.
    run_path.write_text(json.dumps(_gate_report(0.5, 0.5, retriever="bm25")), encoding="utf-8")
    assert main([*command, "--allow-config-change"]) == 2
    assert main([*command, "--allow-retriever-change"]) == 1
    assert json.loads(capsys.readouterr().out)["config_changes"] == ["retriever"]


def _tracked_report(**fields):
    return {
        **_gate_report(),
        "parameters": {"pool_size": 20},
        "questions": [{"id": "curated-001"}],
        "mlflow": {"run_id": "abc123", "url": "http://127.0.0.1:5500/#/experiments/1/runs/abc123"},
        **fields,
    }


def test_eval_baseline_keeps_the_gate_fields_and_the_mlflow_link(tmp_path, capsys):
    run_path, baseline_path = tmp_path / "run.json", tmp_path / "eval" / "baseline.json"
    run_path.write_text(json.dumps(_tracked_report()), encoding="utf-8")
    command = ["eval", "baseline", "--run", str(run_path), "--output", str(baseline_path)]
    assert main(command) == 0
    data = baseline_path.read_bytes()
    assert b"\r\n" not in data
    assert json.loads(data) == {
        "retriever": "hybrid",
        "dataset_version": "abc",
        "index_version": "cd8703cabd64",
        "config_sha256": "c" * 64,
        "n_questions": 40,
        "summary": _gate_report()["summary"],
        "mlflow": {"run_id": "abc123", "url": "http://127.0.0.1:5500/#/experiments/1/runs/abc123"},
    }
    assert "MLflow run abc123" in capsys.readouterr().out
    assert main(["eval", "gate", "--run", str(run_path), "--baseline", str(baseline_path)]) == 0


@pytest.mark.parametrize(
    "report",
    [
        _gate_report(),  # never logged to MLflow
        _tracked_report(mlflow={"run_id": "abc123"}),
        {"runs": [_tracked_report()]},  # an ablation report holds several retrievers
        _tracked_report(summary={}),  # the gate could not use it
        _tracked_report(config_sha256=None),
        [],
    ],
)
def test_eval_baseline_requires_a_tracked_single_retriever_report(tmp_path, capsys, report):
    run_path, baseline_path = tmp_path / "run.json", tmp_path / "baseline.json"
    run_path.write_text(json.dumps(report), encoding="utf-8")
    command = ["eval", "baseline", "--run", str(run_path), "--output", str(baseline_path)]
    assert main(command) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert not baseline_path.exists()


def _suite_scores(article_r5, article_mrr, provision_r5):
    return {
        "article": {"recall_at": {"5": article_r5}, "mrr_at_10": article_mrr},
        "provision": {"recall_at": {"5": provision_r5}, "mrr_at_10": 0.5},
    }


def _table_run(retriever, parameters, combined, suites, latency=None, run_id=None):
    run = {
        "retriever": retriever,
        "dataset_version": "a" * 64,
        "index_version": "cd8703cabd64",
        "n_questions": 140,
        "parameters": {"suites": ["curated", "synthetic"], "reranker": "none", **parameters},
        "summary": combined,
        "suite_summary": suites,
        "rerank_latency_s": latency,
    }
    if run_id is not None:
        run["mlflow"] = {"run_id": run_id, "url": f"http://127.0.0.1:5500/#/x/{run_id}"}
    return run


def test_eval_table_renders_the_ablation_table(tmp_path, capsys):
    bm25 = _table_run(
        "bm25",
        {},
        _suite_scores(0.88691, 0.75682, 0.81683),
        {
            "curated": _suite_scores(0.87501, 0.76878, 0.79581),
            "synthetic": _suite_scores(0.89172, 0.75192, 0.82521),
        },
        run_id="0f1e2d",
    )
    minilm = _table_run(
        "hybrid-minilm",
        {
            "reranker": "minilm",
            "rerank_variant": "int8",
            "rerank_max_length": 256,
            "pool_size": 20,
            "suites": ["curated"],
        },
        _suite_scores(0.93334, 0.84072, 0.89543),
        {"curated": _suite_scores(0.86252, 0.72781, 0.80832)},
        latency={"p50": 0.402, "p95": 0.49912, "max": 0.707, "over_serving_timeout": 0},
    )
    ablations, single = tmp_path / "ablations.json", tmp_path / "minilm.json"
    ablations.write_text(json.dumps({"runs": [bm25]}), encoding="utf-8")
    single.write_text(json.dumps(minilm), encoding="utf-8")
    assert main(["eval", "table", str(ablations), str(single)]) == 0
    assert capsys.readouterr().out == (
        "| Retriever | Curated article R@5 | Curated article MRR@10 | Synthetic article R@5 "
        "| Synthetic article MRR@10 | Combined provision R@5 | Rerank p95 (s) | MLflow run |\n"
        "|---|---:|---:|---:|---:|---:|---:|---|\n"
        "| bm25 | 0.8750 | 0.7688 | 0.8917 | 0.7519 | 0.8168 | — | `0f1e2d` |\n"
        "| hybrid-minilm (int8, max_length 256, pool 20) | 0.8625 | 0.7278 | — | — | 0.8954 "
        "| 0.499 | — |\n"
        "\n"
        f"Suites curated, synthetic (140 questions); dataset version `{'a' * 64}`; "
        "index version `cd8703cabd64`.\n"
    )


@pytest.mark.parametrize(
    "field",
    [
        {"dataset_version": "b" * 64},
        {"index_version": "0123456789ab"},
        {"summary": {}},
        {"suite_summary": {"curated": _suite_scores(0.9, 0.8, 0.85)}},  # synthetic was run
    ],
)
def test_eval_table_rejects_runs_it_cannot_compare(tmp_path, capsys, field):
    scores = _suite_scores(0.9, 0.8, 0.85)
    run = _table_run("bm25", {}, scores, {"curated": scores, "synthetic": scores})
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    first.write_text(json.dumps(run), encoding="utf-8")
    second.write_text(json.dumps({**run, **field}), encoding="utf-8")
    assert main(["eval", "table", str(first), str(second)]) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error


def test_eval_cli_wires_tracking_cache_baseline_and_table_commands():
    parser = build_parser()
    run = parser.parse_args(
        ["eval", "run", "--mlflow-url", "http://127.0.0.1:5500", "--embeddings-cache", "eval/cache"]
    )
    assert (run.handler, run.mlflow_url, run.embeddings_cache) == (
        eval_command._run,
        "http://127.0.0.1:5500",
        Path("eval/cache"),
    )
    defaults = parser.parse_args(["eval", "run"])
    assert (defaults.mlflow_url, defaults.no_mlflow, defaults.embeddings_cache) == (
        None,
        False,
        None,
    )
    assert parser.parse_args(["eval", "run", "--no-mlflow"]).no_mlflow is True
    cache = parser.parse_args(["eval", "cache-embeddings"])
    assert (cache.handler, cache.golden_dir, cache.output) == (
        eval_command._cache_embeddings,
        Path("eval/golden"),
        Path("eval/cache"),
    )
    gate = ["eval", "gate", "--run", "run.json", "--baseline", "eval/baseline.json"]
    for flag in ("allow_config_change", "allow_retriever_change"):
        assert getattr(parser.parse_args(gate), flag) is False
        option = "--" + flag.replace("_", "-")
        assert getattr(parser.parse_args([*gate, option]), flag) is True
    baseline = parser.parse_args(["eval", "baseline", "--run", "run.json"])
    assert (baseline.handler, baseline.run, baseline.output) == (
        eval_command._baseline,
        Path("run.json"),
        Path("eval/baseline.json"),
    )
    table = parser.parse_args(["eval", "table", "a.json", "b.json"])
    assert (table.handler, table.runs) == (eval_command._table, [Path("a.json"), Path("b.json")])


def test_eval_gate_command_passes_an_unchanged_run(tmp_path, capsys):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(_gate_report()), encoding="utf-8")
    assert main(["eval", "gate", "--run", str(path), "--baseline", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "passed": True,
        "failures": {},
        "deltas": {"article_recall_at_5": 0.0, "article_mrr_at_10": 0.0},
        "config_changes": [],
    }


def test_eval_gate_command_reports_incompatible_input(tmp_path, capsys):
    baseline_path, run_path = tmp_path / "baseline.json", tmp_path / "run.json"
    baseline_path.write_text("{}", encoding="utf-8")
    run_path.write_text("[]", encoding="utf-8")
    assert main(["eval", "gate", "--run", str(run_path), "--baseline", str(baseline_path)]) == 2
    assert "must be JSON objects" in capsys.readouterr().err


_MALFORMED_GATE_INPUTS = {
    "missing-file": None,
    "not-utf8": b"\xff\xfe\x00{",
    "invalid-json": b'{"retriever": ',
    "huge-integer": b'{"n_questions": ' + b"7" * 5000 + b"}",
    "deep-nesting": b"[" * 100_000 + b"]" * 100_000,
    "not-an-object": b"[]",
    "missing-score": json.dumps(_gate_report(summary={})).encode(),
    "text-score": json.dumps(_gate_report(recall="high")).encode(),
    "boolean-score": json.dumps(_gate_report(recall=True)).encode(),
    "float-overflow": json.dumps(_gate_report(recall=10**400)).encode(),
    "score-above-1": json.dumps(_gate_report(recall=1.5)).encode(),
    "nan-score": json.dumps(_gate_report(mrr=float("nan"))).encode(),
    "zero-questions": json.dumps(_gate_report(n_questions=0)).encode(),
    "other-question-count": json.dumps(_gate_report(n_questions=39)).encode(),
    "other-retriever": json.dumps(_gate_report(retriever="bm25")).encode(),
    "other-dataset-version": json.dumps(_gate_report(dataset_version="new")).encode(),
    "other-index-version": json.dumps(_gate_report(index_version="0123456789ab")).encode(),
    "missing-index-version": json.dumps(_gate_report(index_version=None)).encode(),
    "other-config-hash": json.dumps(_gate_report(config_sha256="d" * 64)).encode(),
    "missing-config-hash": json.dumps(_gate_report(config_sha256="")).encode(),
}


@pytest.mark.parametrize("side", ["run", "baseline"])
@pytest.mark.parametrize("kind", list(_MALFORMED_GATE_INPUTS))
def test_eval_gate_command_exits_2_for_each_kind_of_malformed_input(tmp_path, capsys, kind, side):
    paths = {"run": tmp_path / "run.json", "baseline": tmp_path / "baseline.json"}
    for name, path in paths.items():
        content = _MALFORMED_GATE_INPUTS[kind] if name == side else json.dumps(_gate_report())
        if isinstance(content, str):
            content = content.encode()
        if content is not None:
            path.write_bytes(content)
    command = ["eval", "gate", "--run", str(paths["run"]), "--baseline", str(paths["baseline"])]
    assert main(command) == 2
    assert capsys.readouterr().err.startswith("evaluation gate: ")


def test_synthetic_quotas_and_lexical_filters():
    assert _quotas(100) == {"article": 70, "annex": 15, "recital": 15}
    passage = "A provider must keep a detailed record of the data used in the assessment."
    assert (
        lexical_check("Must a provider keep a detailed record of data used?", passage)
        == "copied_fivegram"
    )
    assert (
        lexical_check("Could an auditor request evidence about model training provenance?", passage)
        is None
    )
    assert lexical_check("Too short?", passage) == "format"
    # Word Jaccard: 4 shared words of 10 is exactly the 0.4 limit; 4 of 11 passes.
    question = "Should providers record incidents when auditors inspect deployed systems?"
    assert lexical_check(question, "providers record incidents systems promptly") == "word_jaccard"
    assert lexical_check(question, "providers record incidents systems promptly annually") is None


def test_lexical_check_rejects_reference_numbers():
    passage = "A provider must keep a detailed record of the data used in the assessment."
    for question in [
        "Which obligations does Article 9 impose on deployers of high-risk systems?",
        "What exactly does Art. 5(1) forbid for emotion recognition at work?",
        "Must high-risk AI systems listed in Annex III be registered before deployment?",
        "How does recital 47 describe the legitimate interests of controllers?",
        "Which duties do Articles 13 and 14 impose on high-risk system providers?",
    ]:
        assert lexical_check(question, passage) == "reference", question
    assert (
        lexical_check(
            "Which annex lists the high-risk use cases that deployers must assess?", passage
        )
        is None
    )


def _synthesis_chunks(kinds):
    return [
        replace(
            _chunk(
                f"source-{i}",
                f"AI Act Art. {i}",
                (f"AI Act Art. {i}(1)",),
                "A provider must document material risks and relevant controls.",
            ),
            kind=kind,
        )
        for i, kind in enumerate(kinds, 1)
    ]


class _Writer:
    def generate(self, chunk):
        ident = chunk.id.replace("-", "")
        return f"How should {ident} address privacy safety fairness oversight duties in practice?"

    def verify(self, chunk, question):
        return True


class _OneHotEmbedder:
    """Embeds each question as a new basis vector; calls listed in `repeat` reuse the last one."""

    def __init__(self, repeat=()):
        self.calls = 0
        self.repeat = set(repeat)

    def embed_query(self, question):
        self.calls += 1
        vector = np.zeros(1024, dtype=np.float32)
        vector[self.calls - 1 if self.calls in self.repeat else self.calls] = 1
        return vector


def test_synthetic_generation_is_stratified_and_source_labels_validate(tmp_path):
    chunks = _synthesis_chunks(["article", "article", "article", "annex", "recital"])
    result = synthesize(chunks, _Writer(), _OneHotEmbedder(), count=5, seed=3)
    assert len(result.rows) == 5
    assert result.attempts == {"article": 3, "annex": 1, "recital": 1}
    _write(tmp_path / "synthetic.jsonl", result.rows)
    validate_labels(load_golden(tmp_path), chunks)

    class RejectingWriter(_Writer):
        def verify(self, chunk, question):
            return False

    with pytest.raises(SynthesisError, match="generated 0/3"):
        synthesize(chunks, RejectingWriter(), _OneHotEmbedder(), count=5)


def test_synthesis_rejects_semantic_duplicates():
    chunks = _synthesis_chunks(["article"] * 4 + ["annex", "recital"])
    result = synthesize(chunks, _Writer(), _OneHotEmbedder(repeat={2}), count=5, seed=3)
    assert len(result.rows) == 5
    assert result.rejections == {"semantic_duplicate": 1}
    assert result.attempts == {"article": 4, "annex": 1, "recital": 1}


def test_synthesis_is_reproducible_per_seed():
    chunks = _synthesis_chunks(["article"] * 8 + ["annex"] * 2 + ["recital"] * 2)

    def rows(seed):
        return synthesize(chunks, _Writer(), _OneHotEmbedder(), count=5, seed=seed).rows

    assert rows(3) == rows(3)
    sources = [row["source_chunk_id"] for row in rows(3)]
    assert [row["source_chunk_id"] for row in rows(4)] != sources


def test_synthesis_skips_and_counts_failed_replies(caplog):
    chunks = _synthesis_chunks(["article"] * 5 + ["annex", "recital"])

    class FlakyWriter(_Writer):
        def __init__(self):
            self.generated = 0
            self.verified = 0

        def generate(self, chunk):
            self.generated += 1
            if self.generated == 1:
                raise SynthesisError("question generation ended without a complete response")
            return super().generate(chunk)

        def verify(self, chunk, question):
            self.verified += 1
            if self.verified == 1:
                raise SynthesisError("question generation failed: timeout")
            return True

    result = synthesize(chunks, FlakyWriter(), _OneHotEmbedder(), count=5, seed=3)
    assert len(result.rows) == 5
    assert result.rejections == {"failed_reply": 2}
    assert result.attempts == {"article": 5, "annex": 1, "recital": 1}
    assert "without a complete response" in caplog.text


class _StubProvider:
    def __init__(self, text="", finish_reason="stop", error=None):
        self.text = text
        self.finish_reason = finish_reason
        self.error = error

    def stream(self, system, user, limits):
        if self.error is not None:
            raise self.error
        result = GenerationResult(
            "ollama", "qwen3:8b", self.text, Usage(), self.finish_reason, None, 0
        )
        yield Completed(result)


def test_ollama_question_writer_accepts_verdict_variants_and_flags_failed_replies():
    writer = OllamaQuestionWriter("http://127.0.0.1:11434", "qwen3:8b")
    chunk = _chunk("c1", "GDPR Art. 32", ("GDPR Art. 32(1)",), "security of processing")
    for reply, answerable in [
        ("YES", True),
        ("yes", True),
        (" Yes. ", True),
        ("YES!\n", True),
        ("NO", False),
        ("No.", False),
        ("Yes, partly.", False),
        ("Unclear", False),
    ]:
        writer.provider = _StubProvider(reply)
        assert writer.verify(chunk, "Which measures keep processing secure?") is answerable, reply
    writer.provider = _StubProvider("Which measures", finish_reason="length")
    with pytest.raises(SynthesisError, match="complete response"):
        writer.generate(chunk)
    writer.provider = _StubProvider(error=ProviderError("timeout", "no first token"))
    with pytest.raises(SynthesisError, match="timeout"):
        writer.generate(chunk)


class _RecordingProvider:
    def __init__(self, text):
        self.text = text
        self.prompts = []

    def stream(self, system, user, limits):
        self.prompts.append((system, user))
        yield Completed(GenerationResult("ollama", "qwen3:8b", self.text, Usage(), "stop", None, 0))


def test_question_writer_lists_earlier_questions_and_takes_a_keep_alive():
    writer = OllamaQuestionWriter("http://127.0.0.1:11434", "qwen3:8b", keep_alive="24h")
    assert writer.provider.keep_alive == "24h"
    assert OllamaQuestionWriter("http://127.0.0.1:11434", "qwen3:8b").provider.keep_alive == "30m"
    chunk = _chunk("c1", "GDPR Art. 32", ("GDPR Art. 32(1)",), "security of processing")
    writer.provider = _RecordingProvider("Which measures keep processing secure?")
    assert writer.generate(chunk) == "Which measures keep processing secure?"
    assert writer.generate(chunk, avoid=["First?", "Second?"]) == (
        "Which measures keep processing secure?"
    )
    plain, revisit = writer.provider.prompts
    assert plain[1] == "Reference: GDPR Art. 32\nExcerpt:\nsecurity of processing"
    assert revisit[0] == plain[0]
    assert revisit[1] == (
        plain[1] + "\n\nAsk about a different point of the excerpt than each of these "
        "questions:\n- First?\n- Second?"
    )


def test_eval_synth_refuses_to_overwrite_and_writes_lf_rows(tmp_path, monkeypatch, capsys):
    chunks = [_chunk("gdpr:art_32:0:0", "GDPR Art. 32", ("GDPR Art. 32(1)",), "security")]
    rows = [
        {
            "id": "synthetic-001",
            "question": "Which measures keep processing secure?",
            "relevant_provisions": ["GDPR Art. 32(1)"],
            "should_refuse": False,
            "source_chunk_id": "gdpr:art_32:0:0",
        }
    ]
    monkeypatch.setattr(
        eval_command, "Settings", lambda: Settings(_env_file=None, embedder="hashing")
    )
    monkeypatch.setattr(
        eval_command, "load_corpus_chunks", lambda directory, config: (None, chunks)
    )
    monkeypatch.setattr(eval_command, "OllamaQuestionWriter", lambda url, model: None)
    monkeypatch.setattr(
        eval_command,
        "synthesize",
        lambda chunks, writer, embedder, *, count, seed: SynthesisResult(
            rows, {"article": 2}, {"failed_reply": 1}
        ),
    )
    output = tmp_path / "synthetic.jsonl"
    output.write_bytes(b"existing\n")
    assert main(["eval", "synth", "--output", str(output)]) == 2
    assert "pass --overwrite" in capsys.readouterr().err
    assert output.read_bytes() == b"existing\n"
    assert main(["eval", "synth", "--output", str(output), "--overwrite"]) == 0
    assert output.read_bytes() == (json.dumps(rows[0]) + "\n").encode("utf-8")
    assert "rejections={'failed_reply': 1}" in capsys.readouterr().out


def test_committed_baseline_cache_and_golden_set_agree():
    """CI gates against eval/baseline.json from eval/cache: both must fit the shipped data."""
    root = Path(__file__).parents[2]
    baseline = json.loads((root / "eval" / "baseline.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "eval" / "cache" / "manifest.json").read_text(encoding="utf-8"))
    golden_dir = root / "eval" / "golden"
    gated = load_golden(golden_dir, suites=["curated", "synthetic"])
    assert baseline["dataset_version"] == gated.version
    assert baseline["n_questions"] == sum(not item.should_refuse for item in gated.questions)
    assert manifest["suites"] == {
        suite: load_golden(golden_dir, suites=[suite]).version
        for suite in load_golden(golden_dir).suites
    }
    serving = load_retrieval_config(root / "config" / "retrieval.yaml")
    assert baseline["config_sha256"] == config_sha256(serving)
    assert baseline["retriever"] == "hybrid-minilm" and serving.reranker == "minilm"
    corpus, chunks = load_corpus_chunks(root / "data" / "corpus", ChunkerConfig())
    model = manifest["embedding_model"]
    assert model == Settings(_env_file=None).embed_model
    version = compute_index_version(corpus.sha(), ChunkerConfig(), model, chunks)
    assert baseline["index_version"] == manifest["index_version"] == version
    # Every question of every suite has its current vector; any mismatch raises.
    load_embeddings_cache(
        root / "eval" / "cache",
        index_version=version,
        chunk_fingerprint=chunk_fingerprint(chunks),
        model=model,
        n_chunks=len(chunks),
        questions=load_golden(golden_dir).questions,
    )
    assert baseline["mlflow"]["url"].endswith(baseline["mlflow"]["run_id"])


_SHELL_OPERATORS = {"||", "&&", "|", ";", ">", ">>"}


def _ci_commands():
    """Every `ragwatch ...` command in the CI workflow, with line continuations joined."""
    root = Path(__file__).parents[2]
    workflow = yaml.safe_load(
        (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )
    commands = []
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            script = step.get("run", "").replace("\\\n", " ")
            for line in script.splitlines():
                if line.split(maxsplit=1)[:1] != ["ragwatch"]:
                    continue
                words = shlex.split(line, comments=True)
                operators = [i for i, word in enumerate(words) if word in _SHELL_OPERATORS]
                commands.append(words[: operators[0]] if operators else words)
    return commands


def test_every_ragwatch_command_in_ci_parses():
    parser = build_parser()
    commands = _ci_commands()
    assert len(commands) == 4  # the gated run, its gate, the BM25 run and its gate
    for words in commands:
        assert callable(parser.parse_args(words[1:]).handler), words
    gates = [words for words in commands if words[1:3] == ["eval", "gate"]]
    assert [("--allow-retriever-change" in words) for words in gates] == [False, True]
