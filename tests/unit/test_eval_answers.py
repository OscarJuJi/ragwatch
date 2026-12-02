"""Answer evaluation: the metrics on constructed answers, then `ragwatch eval answers` end to end
with scripted providers over the sample corpus, without network or Postgres."""

import json
import os
import re
import sys
import tempfile
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from pydantic import SecretStr

import ragwatch.commands.eval as eval_command
import ragwatch.evaluation.tracking as tracking
import ragwatch.services as services
from ragwatch.cli import build_parser, main
from ragwatch.config import Settings
from ragwatch.evaluation.answers import (
    CitationScores,
    answer_summary,
    cited_chunks,
    score_answer,
    score_citations,
    summarize,
)
from ragwatch.evaluation.dataset import GoldenQuestion, load_golden
from ragwatch.evaluation.tracking import answer_report_metrics
from ragwatch.generation.citations import (
    REFUSAL,
    Citation,
    check_answer,
    extractive_answer,
    map_citations,
)
from ragwatch.generation.limits import QuotaGuard, TokenBucket
from ragwatch.generation.prompts import load_prompt
from ragwatch.generation.providers.base import ProviderError, Usage
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.index.embed import HashingEmbedder
from ragwatch.pipeline import AskResult, RagPipeline, RetrievedItem
from ragwatch.request_log import NullRequestLog
from ragwatch.retrieval.config import config_sha256, load_retrieval_config
from ragwatch.tracking.mlflow import MlflowClient
from tests.support.chunks import make_chunk
from tests.support.mlflow import FakeMlflow
from tests.support.retrieval import SAMPLE_CHUNKS, FailingEmbedder, KeywordReranker
from tests.support.streams import BrokenStdout

ROOT = Path(__file__).parents[2]
URL = "http://127.0.0.1:5500"


def _chunk(ident, ref, provisions=None):
    chunk = make_chunk(ident, ref, f"Text of {ref}.")
    return replace(chunk, provisions=tuple(provisions or (ref,)))


ART5_1 = _chunk("a5-1", "AI Act Art. 5(1)")
ART5_2 = _chunk("a5-2", "AI Act Art. 5(2)")
# A merged chunk: two short paragraphs of one article.
ART6_23 = _chunk("a6-23", "AI Act Art. 6(2), (3)", ("AI Act Art. 6(2)", "AI Act Art. 6(3)"))
ART10_5 = _chunk("a10-5", "AI Act Art. 10(5)")
GDPR9_1 = _chunk("g9-1", "GDPR Art. 9(1)")
BY_ID = {chunk.id: chunk for chunk in (ART5_1, ART5_2, ART6_23, ART10_5, GDPR9_1)}
ARTICLES = {key: chunk.article for chunk in BY_ID.values() for key in chunk.provisions}


def _result(
    answer,
    context,
    *,
    generated=True,
    degraded=(),
    provider="ollama",
    usage=Usage(1000, 50),
    latency_ms=1000.0,
    ttft_ms=200.0,
    cost_usd=0.0,
):
    """An AskResult as the pipeline builds it: markers mapped to the context blocks."""
    return AskResult(
        request_id="r",
        question="q",
        answer=answer,
        generated=generated,
        citations=tuple(map_citations(answer, context)),
        checks=check_answer(answer, len(context)),
        degraded=tuple(degraded),
        provider=provider,
        model="qwen3:8b" if provider else None,
        usage=usage,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        ttft_ms=ttft_ms,
        prompt_version="answer/test@00000000",
        index_version="v-test",
        release="test",
        variant="stable",
        retrieved=tuple(
            RetrievedItem(chunk.id, chunk.ref, rank, 0.0, None, None, None)
            for rank, chunk in enumerate(context, start=1)
        ),
        attempts=(),
        stage_seconds={},
    )


def _item(ident, gold=("AI Act Art. 5(1)",), suite="curated"):
    return GoldenQuestion(ident, suite, f"Question {ident}?", tuple(gold), not gold)


def _row(item, answer, context, **options):
    return score_answer(item, _result(answer, context, **options), BY_ID, ARTICLES)


FALLBACK = {
    "generated": False,
    "degraded": ("generation_failed", "extractive_fallback"),
    "provider": None,
    "usage": Usage(),
    "ttft_ms": None,
}


def test_citation_precision_and_recall_at_provision_and_article_level():
    # A sibling paragraph of the gold article is precise at article level only.
    scores = score_citations(["AI Act Art. 5(1)"], [ART5_1, ART5_2, GDPR9_1], ARTICLES)
    assert scores["provision"] == CitationScores(1 / 3, 1.0)
    assert scores["article"] == CitationScores(2 / 3, 1.0)


def test_several_gold_provisions_count_towards_recall_one_by_one():
    gold = ["AI Act Art. 10(5)", "GDPR Art. 9(1)"]  # bias detection: AI Act with GDPR
    one = score_citations(gold, [ART10_5], ARTICLES)
    assert one == {"provision": CitationScores(1.0, 0.5), "article": CitationScores(1.0, 0.5)}
    both = score_citations(gold, [GDPR9_1, ART10_5], ARTICLES)
    assert both == {"provision": CitationScores(1.0, 1.0), "article": CitationScores(1.0, 1.0)}


def test_a_merged_chunk_carries_each_of_its_provisions():
    # One citation of a merged chunk covers both of its gold paragraphs...
    both = score_citations(["AI Act Art. 6(2)", "AI Act Art. 6(3)"], [ART6_23], ARTICLES)
    assert both["provision"] == CitationScores(1.0, 1.0)
    # ...and is precise when only one of them is gold.
    one = score_citations(["AI Act Art. 6(3)", "AI Act Art. 5(1)"], [ART6_23], ARTICLES)
    assert one["provision"] == CitationScores(1.0, 0.5)


def test_an_answer_that_cites_nothing_has_no_precision_and_zero_recall():
    scores = score_citations(["AI Act Art. 5(1)"], [], ARTICLES)
    assert scores == {"provision": CitationScores(None, 0.0), "article": CitationScores(None, 0.0)}
    with pytest.raises(ValueError, match="unknown gold provisions"):
        score_citations(["AI Act Art. 99(1)"], [ART5_1], ARTICLES)


def test_each_marker_cites_its_context_block_and_duplicates_count_once():
    context = [GDPR9_1, ART5_1, ART5_2]
    citations = map_citations("Prohibited [2], as [2] and [3] say [2][3].", context)
    assert [(citation.n, citation.chunk_id) for citation in citations] == [(2, "a5-1"), (3, "a5-2")]
    assert cited_chunks(citations, BY_ID) == [ART5_1, ART5_2]
    # Two markers that reach the same chunk cite it once.
    again = Citation(7, ART5_1.ref, ART5_1.id, ART5_1.url)
    assert cited_chunks([*citations, again], BY_ID) == [ART5_1, ART5_2]


def test_an_answer_row_maps_each_citation_to_its_chunk_provisions_and_article():
    context = [GDPR9_1, ART6_23, ART5_1]
    row = _row(_item("q1"), "See [3] and [2].", context, latency_ms=900.0, cost_usd=0.001)
    assert row["citations"] == [
        {
            "n": 3,
            "ref": "AI Act Art. 5(1)",
            "chunk_id": "a5-1",
            "provisions": ["AI Act Art. 5(1)"],
            "article": "AI Act Art. 5",
        },
        {
            "n": 2,
            "ref": "AI Act Art. 6(2), (3)",
            "chunk_id": "a6-23",
            "provisions": ["AI Act Art. 6(2)", "AI Act Art. 6(3)"],
            "article": "AI Act Art. 6",
        },
    ]
    assert row["metrics"] == {
        "citation_precision": {"provision": 0.5, "article": 0.5},
        "citation_recall": {"provision": 1.0, "article": 1.0},
    }
    assert row["retrieved"] == ["g9-1", "a6-23", "a5-1"]
    assert (row["id"], row["suite"], row["gold_provisions"]) == (
        "q1",
        "curated",
        ["AI Act Art. 5(1)"],
    )
    assert (row["answer"], row["generated"], row["degraded"]) == ("See [3] and [2].", True, [])
    assert (row["latency_ms"], row["ttft_ms"], row["cost_usd"]) == (900.0, 200.0, 0.001)
    assert (row["prompt_tokens"], row["completion_tokens"]) == (1000, 50)
    assert row["checks"] == {
        "citation_valid": True,
        "has_citation": True,
        "refusal": False,
        "invalid_markers": [],
    }


def test_precision_averages_the_answers_that_cite_and_counts_the_others():
    context = [ART5_1, GDPR9_1]
    rows = [
        _row(_item("q1"), "Prohibited [1].", context),  # precision 1, recall 1
        _row(_item("q2"), "Prohibited [1][2].", context),  # precision 0.5, recall 1
        _row(_item("q3"), "It is prohibited.", context),  # cites nothing
        _row(_item("q4"), REFUSAL, context),  # a false refusal cites nothing either
    ]
    summary = summarize(rows)
    assert summary["citation_precision"] == {"provision": 0.75, "article": 0.75}
    # Precision is undefined for both answers that cite nothing, the refusal included...
    assert summary["n_precision_undefined"] == 2
    assert summary["citation_recall"] == {"provision": 0.5, "article": 0.5}
    # ...but only a substantive answer should cite (design section 9): 1 of 3 non-refusals.
    assert summary["uncited_share"] == 1 / 3
    assert summary["false_refusal_rate"] == 0.25
    assert summary["citation_validity"] == 1.0
    assert summary["refusal_accuracy"] is None  # no out-of-scope question
    assert (summary["n_questions"], summary["n_extractive_fallback"]) == (4, 0)


def test_refusal_accuracy_is_the_share_of_out_of_scope_answers_refused():
    context = [ART5_1]
    items = [_item(f"out-{n}", gold=(), suite="out_of_scope") for n in range(3)]
    rows = [
        _row(items[0], REFUSAL, context),
        _row(items[1], "not covered by the provided provisions", context),
        _row(items[2], "Sourdough needs flour [1].", context),
    ]
    summary = summarize(rows)
    assert summary["refusal_accuracy"] == 2 / 3
    assert summary["false_refusal_rate"] is None
    assert summary["citation_precision"] == {"provision": None, "article": None}
    assert summary["citation_recall"] == {"provision": None, "article": None}
    assert summary["n_precision_undefined"] is None and summary["uncited_share"] is None
    assert summary["citation_validity"] == 1.0
    assert rows[2]["metrics"] == {"citation_precision": None, "citation_recall": None}


def test_an_extractive_fallback_is_counted_apart_from_the_scored_answers():
    context = [GDPR9_1, ART5_1]  # the fallback quotes both blocks, one of them gold
    rows = [
        _row(_item("q1"), "Prohibited [2].", context),
        _row(_item("q2"), extractive_answer(context), context, **FALLBACK),
        _row(
            _item("out-1", gold=(), suite="out_of_scope"),
            extractive_answer(context),
            context,
            **FALLBACK,
        ),
    ]
    summary = summarize(rows)
    assert summary["n_extractive_fallback"] == 2
    # Only the generated answer is scored: the fallback's markers are not the model's.
    assert summary["citation_precision"] == {"provision": 1.0, "article": 1.0}
    assert summary["citation_recall"] == {"provision": 1.0, "article": 1.0}
    assert summary["n_precision_undefined"] == 0 and summary["uncited_share"] == 0.0
    assert summary["false_refusal_rate"] == 0.0 and summary["citation_validity"] == 1.0
    assert summary["refusal_accuracy"] is None  # the only out-of-scope answer fell back
    assert (summary["generated"], summary["not_generated"]) == (1, 2)
    assert summary["degraded"] == {"extractive_fallback": 2, "generation_failed": 2}
    # The row still shows what the fallback cited.
    assert [citation["chunk_id"] for citation in rows[1]["citations"]] == ["g9-1", "a5-1"]


def test_a_marker_outside_the_context_lowers_validity_not_precision():
    context = [ART5_1, GDPR9_1]
    rows = [
        _row(_item("q1"), "Prohibited [1] and [7].", context),
        _row(_item("q2"), "Prohibited [1].", context),
    ]
    summary = summarize(rows)
    assert rows[0]["checks"]["citation_valid"] is False
    assert rows[0]["checks"]["invalid_markers"] == [7]
    assert [citation["n"] for citation in rows[0]["citations"]] == [1]
    assert summary["citation_validity"] == 0.5
    assert summary["citation_precision"] == {"provision": 1.0, "article": 1.0}


def test_latency_ttft_tokens_and_cost_per_answer():
    context = [ART5_1]
    timings = [(1000.0, 100.0), (2000.0, 200.0), (3000.0, 300.0)]
    rows = [
        _row(
            _item(f"q{n}"),
            "Prohibited [1].",
            context,
            latency_ms=latency,
            ttft_ms=ttft,
            usage=Usage(1000 + n, 40 + n),
            cost_usd=0.002,
        )
        for n, (latency, ttft) in enumerate(timings)
    ]
    fallback = {**FALLBACK, "latency_ms": 4000.0}
    rows.append(_row(_item("q9"), extractive_answer(context), context, **fallback))
    summary = summarize(rows)
    assert summary["latency_ms"] == {
        "p50": pytest.approx(2500.0),
        "p95": pytest.approx(3850.0),
        "max": 4000.0,
    }
    # TTFT exists only for generated answers.
    assert summary["ttft_ms"] == {
        "p50": pytest.approx(200.0),
        "p95": pytest.approx(290.0),
        "max": 300.0,
    }
    # Tokens are averaged over the answers the provider returned, cost over every answer.
    assert summary["prompt_tokens_mean"] == 1001.0
    assert summary["completion_tokens_mean"] == 41.0
    assert summary["cost_usd_per_answer"] == pytest.approx(0.0015)
    failed = summarize(rows[3:])
    assert failed["ttft_ms"] is None and failed["prompt_tokens_mean"] is None


def test_the_summary_covers_each_suite_the_in_scope_total_and_every_answer():
    context = [ART5_1, GDPR9_1]
    rows = [
        _row(_item("c1"), "Prohibited [1].", context),
        _row(_item("c2"), "Prohibited [1][2].", context),
        _row(_item("o1", gold=(), suite="out_of_scope"), REFUSAL, context),
        _row(_item("s1", suite="synthetic"), "Prohibited [2].", context),
    ]
    summary = answer_summary(rows)
    assert list(summary) == ["suites", "in_scope", "total"]
    assert list(summary["suites"]) == ["curated", "out_of_scope", "synthetic"]
    assert summary["suites"]["curated"]["citation_precision"]["provision"] == 0.75
    assert summary["suites"]["synthetic"]["citation_precision"]["provision"] == 0.0
    # Macro over questions, not over suites: (1 + 0.5 + 0) / 3, not (0.75 + 0) / 2.
    assert summary["in_scope"]["citation_precision"]["provision"] == 0.5
    assert summary["in_scope"]["n_questions"] == 3
    assert summary["total"]["n_questions"] == 4
    assert summary["total"]["refusal_accuracy"] == 1.0
    assert answer_summary(rows[2:3])["in_scope"] is None


def test_answer_metrics_for_mlflow_name_each_scope_and_leave_out_undefined_values():
    context = [ART5_1, GDPR9_1]
    rows = [
        _row(_item("c1"), "Prohibited [1][2].", context, latency_ms=1500.0),
        _row(_item("o1", gold=(), suite="out_of_scope"), REFUSAL, context),
    ]
    summary = answer_summary(rows)
    metrics = answer_report_metrics({"summary": summary})
    assert metrics["curated.citation_precision.provision"] == 0.5
    assert metrics["in_scope.citation_recall.article"] == 1.0
    assert metrics["out_of_scope.refusal_accuracy"] == 1.0
    assert metrics["total.latency_ms.p95"] == summary["total"]["latency_ms"]["p95"]
    assert metrics["curated.n_questions"] == 1
    assert "out_of_scope.citation_precision.provision" not in metrics  # undefined there
    assert "curated.refusal_accuracy" not in metrics
    assert all(type(value) in (int, float) for value in metrics.values())


# End to end: `ragwatch eval answers` over the four sample chunks, with scripted providers.

QUESTIONS = {
    "curated": [
        {
            "id": "curated-001",
            "question": "Is emotion recognition in the workplace prohibited?",
            "relevant_provisions": ["AI Act Art. 5(1)"],
            "should_refuse": False,
        },
        {
            "id": "curated-002",
            "question": "Must a data subject receive personal data in a machine-readable format?",
            "relevant_provisions": ["GDPR Art. 20(1)"],
            "should_refuse": False,
        },
    ],
    "out_of_scope": [
        {
            "id": "out-001",
            "question": "How do I bake sourdough bread?",
            "relevant_provisions": [],
            "should_refuse": True,
        }
    ],
    "synthetic": [
        {
            "id": "synthetic-001",
            "question": "Must providers tell people that they are interacting with an AI system?",
            "relevant_provisions": ["AI Act Art. 50(1)"],
            "should_refuse": False,
        }
    ],
}
# Replies cite blocks by the reference they hold: {ref} becomes that block's number.
REPLIES = {
    "Is emotion recognition in the workplace prohibited?": (
        "It is prohibited [{AI Act Art. 5(1)}][{GDPR Art. 9(1)}]."
    ),
    "Must a data subject receive personal data in a machine-readable format?": REFUSAL,
    "How do I bake sourdough bread?": REFUSAL,
    "Must providers tell people that they are interacting with an AI system?": (
        "Yes, they must [{AI Act Art. 50(1)}]."
    ),
}
_BLOCK = re.compile(r"^\[(\d+)\] (.+?) — ", re.MULTILINE)
PROMPT_VERSION = load_prompt(ROOT / "prompts").version
SERVING_CONFIG = ROOT / "config" / "retrieval.yaml"


class ScriptedProvider(FakeProvider):
    """Replies to each question as scripted and records its warm-ups and calls."""

    def __init__(self, name, model, state, *, errors=(), warm_up_error=None, finish_reason="stop"):
        super().__init__(name, model, errors=errors, finish_reason=finish_reason)
        self.state = state
        self.temperature = 0.1
        self.warm_up_error = warm_up_error

    def warm_up(self):
        self.state.events.append(("warm_up", self.name))
        if self.warm_up_error is not None:
            raise self.warm_up_error

    def stream(self, system, user, limits):
        if "Question: " not in user:  # the warm-up generation
            self.state.events.append(("generate", self.name, system, user, limits.max_tokens))
            self.reply = "OK"
            return super().stream(system, user, limits)
        question = user.rsplit("Question: ", 1)[1]
        self.state.events.append(("ask", self.name, question))
        self.state.prompts.append((system, user, limits))
        blocks = {ref: number for number, ref in _BLOCK.findall(user)}
        # A reference outside the context becomes a marker that points at no block.
        self.reply = re.sub(r"\{(.+?)\}", lambda m: blocks.get(m.group(1), "99"), REPLIES[question])
        return super().stream(system, user, limits)


class StubManifest:
    def sha(self):
        return "manifest-sha"


def _forbidden(*args, **kwargs):
    raise AssertionError("no network or Postgres access is allowed in this test")


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("RAGWATCH_") or name == "NVIDIA_API_KEY":
            monkeypatch.delenv(name, raising=False)
    golden = tmp_path / "golden"
    golden.mkdir()
    for suite, rows in QUESTIONS.items():
        _write(golden / f"{suite}.jsonl", rows)
    state = SimpleNamespace(
        golden=golden,
        settings=Settings(
            _env_file=None,
            embedder="hashing",
            corpus_dir=tmp_path / "corpus",  # the sample corpus is loaded instead
            prompts_dir=ROOT / "prompts",
            pricing_config=ROOT / "config" / "pricing.yaml",
            retrieval_config=SERVING_CONFIG,
            release="test-release",
        ),
        events=[],
        prompts=[],
        providers={},
        pipelines=[],
        ollama={},  # options for the scripted Ollama provider
    )

    def ollama(base_url, model, **options):
        provider = ScriptedProvider("ollama", model, state, **state.ollama)
        provider.num_ctx = options["num_ctx"]
        state.providers["ollama"] = provider
        return provider

    def remote(name, base_url, model, api_key, **options):
        provider = ScriptedProvider(name, model, state)
        state.providers[name] = provider
        return provider

    class RecordingPipeline(RagPipeline):
        def __init__(self, retriever, router, prompt, config, request_log=None, **options):
            super().__init__(retriever, router, prompt, config, request_log, **options)
            self.request_log = request_log
            state.pipelines.append(self)

    monkeypatch.setattr(eval_command, "Settings", lambda: state.settings)
    monkeypatch.setattr(
        eval_command,
        "load_corpus_chunks",
        lambda corpus_dir, config: (StubManifest(), list(SAMPLE_CHUNKS)),
    )
    monkeypatch.setattr(
        services,
        "build_reranker",
        lambda name, cache_dir, **options: None if name == "none" else KeywordReranker(),
    )
    monkeypatch.setattr(eval_command, "RagPipeline", RecordingPipeline)
    monkeypatch.setattr(services, "OllamaProvider", ollama)
    monkeypatch.setattr(services, "NimProvider", partial(remote, "nim"))
    monkeypatch.setattr(services, "OmniRouteProvider", partial(remote, "omniroute"))
    monkeypatch.setattr(services, "open_pool", _forbidden)
    monkeypatch.setattr(services, "RequestLog", _forbidden)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _forbidden)
    monkeypatch.setattr(tracking, "git_commit", lambda: "f" * 40)
    monkeypatch.chdir(tmp_path)
    return state


def _answers(state, *extra):
    return ["eval", "answers", "--golden-dir", str(state.golden), *extra]


def _asked(state):
    return [event[2] for event in state.events if event[0] == "ask"]


def test_eval_answers_parses_its_options_with_the_documented_defaults():
    parser = build_parser()
    defaults = parser.parse_args(["eval", "answers"])
    assert defaults.handler is eval_command._answers
    assert (defaults.golden_dir, defaults.suite, defaults.provider) == (
        Path("eval/golden"),
        None,
        None,
    )
    assert (defaults.limit, defaults.embeddings_cache, defaults.retrieval_config) == (
        None,
        None,
        None,
    )
    assert (defaults.mlflow_url, defaults.no_mlflow, defaults.output) == (None, False, None)
    options = parser.parse_args(
        ["eval", "answers", "--provider", "nim", "--suite", "curated", "--suite", "synthetic"]
        + ["--limit", "3", "--embeddings-cache", "eval/cache", "--no-mlflow"]
    )
    assert (options.provider, options.suite, options.limit) == ("nim", ["curated", "synthetic"], 3)
    assert (options.embeddings_cache, options.no_mlflow) == (Path("eval/cache"), True)


def test_eval_answers_runs_the_serving_pipeline_with_one_provider_and_no_request_log(
    workspace, tmp_path, capsys
):
    output = tmp_path / "answers.json"
    assert main(_answers(workspace, "--output", str(output))) == 0
    captured = capsys.readouterr()
    assert f"evaluation written to {output}" in captured.out
    assert "warning" not in captured.err  # no answer fell back
    # The configured primary is warmed up once: its model is loaded, then one short generation
    # with the serving system prompt pays the first inference. Then it is asked each question
    # in turn: by default the curated and out-of-scope suites.
    system = load_prompt(ROOT / "prompts").system
    assert workspace.events[:2] == [
        ("warm_up", "ollama"),
        ("generate", "ollama", system, "warm-up", 1),
    ]
    assert [event[0] for event in workspace.events[2:]] == ["ask"] * 3
    assert _asked(workspace) == [
        "Is emotion recognition in the workplace prohibited?",
        "Must a data subject receive personal data in a machine-readable format?",
        "How do I bake sourdough bread?",
    ]
    (pipeline,) = workspace.pipelines
    assert isinstance(pipeline.request_log, NullRequestLog)  # request rows never reach Postgres
    assert list(pipeline.router.slots) == ["ollama"] and pipeline.router.failover is False
    assert workspace.providers["ollama"].num_ctx == 6144  # built by the serving router
    system, user, limits = workspace.prompts[0]
    assert system.startswith("You are RAGWatch") and user.startswith("Context blocks:")
    assert limits.max_tokens == 700
    report = json.loads(output.read_text(encoding="utf-8"))
    serving = load_retrieval_config(SERVING_CONFIG)
    golden = load_golden(workspace.golden, suites=["curated", "out_of_scope"])
    assert report["parameters"] == {
        "provider": "ollama",
        "model": "qwen3:8b",
        "temperature": 0.1,
        "num_ctx": 6144,
        "ollama_keep_alive": "30m",  # the CLI default; the API container uses 24h
        "max_tokens": 700,
        "prompt_version": PROMPT_VERSION,
        "retrieval_config": SERVING_CONFIG.as_posix(),
        "config_sha256": config_sha256(serving),
        "context_k": 6,
        "context_token_budget": 4500,
        "index_version": report["index_version"],
        "n_chunks": 4,
        "dataset_version": golden.version,
        "suites": ["curated", "out_of_scope"],
        "limit": None,
        "embeddings": "online",
    }
    assert len(report["index_version"]) == 12
    assert (report["retriever"], report["provider"], report["model"]) == (
        "hybrid-minilm",
        "ollama",
        "qwen3:8b",
    )
    assert (report["prompt_version"], report["dataset_version"]) == (PROMPT_VERSION, golden.version)
    assert report["config_sha256"] == config_sha256(serving)
    assert report["n_questions"] == 3
    rows = {row["id"]: row for row in report["questions"]}
    first = rows["curated-001"]
    assert [citation["chunk_id"] for citation in first["citations"]] == ["c1", "c2"]
    assert first["citations"][1]["provisions"] == ["GDPR Art. 9(1)"]
    assert first["metrics"] == {
        "citation_precision": {"provision": 0.5, "article": 0.5},
        "citation_recall": {"provision": 1.0, "article": 1.0},
    }
    assert (first["provider"], first["model"], first["generated"]) == ("ollama", "qwen3:8b", True)
    assert first["degraded"] == [] and len(first["retrieved"]) == 4
    assert first["latency_ms"] >= first["ttft_ms"] > 0
    assert first["completion_tokens"] == len(first["answer"].split(" "))
    assert first["cost_usd"] == 0.0
    assert rows["curated-002"]["checks"]["refusal"] and rows["out-001"]["checks"]["refusal"]
    summary = report["summary"]
    curated = summary["suites"]["curated"]
    assert curated["citation_precision"] == {"provision": 0.5, "article": 0.5}
    assert curated["citation_recall"] == {"provision": 0.5, "article": 0.5}
    assert curated["n_precision_undefined"] == 1 and curated["uncited_share"] == 0.0
    assert curated["false_refusal_rate"] == 0.5 and curated["citation_validity"] == 1.0
    assert summary["suites"]["out_of_scope"]["refusal_accuracy"] == 1.0
    assert summary["in_scope"]["n_questions"] == 2 and summary["total"]["n_questions"] == 3
    assert summary["total"]["generated"] == 3 and summary["total"]["degraded"] == {}


def test_failover_is_off_so_a_failing_provider_is_measured_not_replaced(
    workspace, tmp_path, capsys
):
    # With a NIM key, serving would fail over to NIM; an answer run measures Ollama alone.
    workspace.settings = workspace.settings.model_copy(
        update={"nim_api_key": SecretStr("nvapi-test")}
    )
    # The warm-up succeeds (None); then the provider fails on every question.
    workspace.ollama = {"errors": [None, *[ProviderError("unavailable", "down")] * 3]}
    output = tmp_path / "answers.json"
    assert main(_answers(workspace, "--output", str(output))) == 0
    assert capsys.readouterr().err == (
        "warning: 3 of 3 answers were served by the extractive fallback and are not scored\n"
    )
    assert "nim" not in workspace.providers
    report = json.loads(output.read_text(encoding="utf-8"))
    total = report["summary"]["total"]
    assert total["n_extractive_fallback"] == 3
    assert (total["generated"], total["not_generated"]) == (0, 3)
    assert total["degraded"] == {"extractive_fallback": 3, "generation_failed": 3}
    assert total["citation_validity"] is None and total["refusal_accuracy"] is None
    assert total["ttft_ms"] is None and total["prompt_tokens_mean"] is None
    first = report["questions"][0]
    assert first["provider"] is None and not first["generated"]
    assert first["attempts"] == [
        {
            "provider": "ollama",
            "model": "qwen3:8b",
            "outcome": "error",
            "error_type": "unavailable",
            "waited_s": 0.0,
        }
    ]


@pytest.mark.parametrize(
    ("provider", "model", "key_field", "key_hint"),
    [
        ("omniroute", "auto", "omniroute_api_key", "RAGWATCH_OMNIROUTE_API_KEY"),
        (
            "nim",
            "nvidia/nemotron-3-super-120b-a12b",
            "nim_api_key",
            "NVIDIA_API_KEY (or RAGWATCH_NIM_API_KEY)",
        ),
    ],
)
def test_remote_provider_needs_a_key_and_is_then_measured_alone(
    workspace, tmp_path, capsys, provider, model, key_field, key_hint
):
    output = tmp_path / "answers.json"
    command = _answers(workspace, "--provider", provider, "--output", str(output))
    assert main(command) == 2
    assert capsys.readouterr().err == (
        f"error: --provider {provider} needs {key_hint}, which is not set\n"
    )
    assert workspace.events == [] and workspace.providers == {} and not output.exists()
    workspace.settings = workspace.settings.model_copy(
        update={key_field: SecretStr("remote-test-key")}
    )
    assert main(command) == 0
    assert list(workspace.providers) == [provider]  # Ollama is never built
    (pipeline,) = workspace.pipelines
    slot = pipeline.router.slots[provider]
    assert list(pipeline.router.slots) == [provider] and pipeline.router.failover is False
    # The serving client-side limits apply.
    assert isinstance(slot.limiter, TokenBucket) and isinstance(slot.quota, QuotaGuard)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert (report["provider"], report["model"]) == (provider, model)
    assert report["parameters"]["num_ctx"] is None
    assert {row["provider"] for row in report["questions"]} == {provider}


def test_limit_answers_the_first_questions_of_each_suite(workspace, tmp_path):
    output = tmp_path / "answers.json"
    suites = ["--suite", "curated", "--suite", "synthetic", "--suite", "out_of_scope"]
    assert main(_answers(workspace, *suites, "--limit", "1", "--output", str(output))) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert [row["id"] for row in report["questions"]] == ["curated-001", "out-001", "synthetic-001"]
    assert report["parameters"]["limit"] == 1
    assert report["parameters"]["suites"] == ["curated", "out_of_scope", "synthetic"]
    assert list(report["summary"]["suites"]) == ["curated", "out_of_scope", "synthetic"]


def test_answers_use_the_retrieval_config_given_without_evaluation_overrides(workspace, tmp_path):
    config = tmp_path / "variant.yaml"
    config.write_text(
        "rerank: {model: none, context_k: 2}\ngeneration: {max_tokens: 300}\n", encoding="utf-8"
    )
    output = tmp_path / "answers.json"
    command = _answers(workspace, "--retrieval-config", str(config), "--output", str(output))
    assert main(command) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["retriever"] == "hybrid"
    parameters = report["parameters"]
    assert parameters["retrieval_config"] == config.as_posix()
    assert (parameters["context_k"], parameters["max_tokens"]) == (2, 300)
    # The context holds the configured top 2, not the top 10 that retrieval evaluation keeps.
    assert all(len(row["retrieved"]) == 2 for row in report["questions"])
    assert {limits.max_tokens for _, _, limits in workspace.prompts} == {300}
    assert all(not re.search(r"^\[3\] ", user, re.MULTILINE) for _, user, _ in workspace.prompts)


def test_cached_embeddings_answer_without_calling_the_embedding_service(
    workspace, monkeypatch, tmp_path
):
    class OfflineEmbedder(HashingEmbedder):
        def embed_query(self, question):
            raise AssertionError("the embedding service was called")

        def embed_documents(self, texts):
            raise AssertionError("the embedding service was called")

    monkeypatch.setattr(eval_command, "make_embedder", lambda *args, **kwargs: HashingEmbedder())
    cache = ["eval", "cache-embeddings", "--golden-dir", str(workspace.golden)]
    assert main([*cache, "--output", "cache"]) == 0
    monkeypatch.setattr(eval_command, "make_embedder", lambda *args, **kwargs: OfflineEmbedder())
    output = tmp_path / "answers.json"
    command = _answers(workspace, "--embeddings-cache", "cache", "--output", str(output))
    assert main(command) == 0
    manifest = json.loads((tmp_path / "cache" / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["parameters"]["embeddings"] == {
        "cache": "cache",
        "chunks.npy": manifest["files"]["chunks.npy"]["sha256"],
        "questions.npy": manifest["files"]["questions.npy"]["sha256"],
    }
    assert report["summary"]["total"]["generated"] == 3


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        pytest.param(
            {"warm_up_error": httpx.ConnectError("connection refused")},
            "ConnectError('connection refused')",
            id="model-load",
        ),
        pytest.param(
            {"errors": [ProviderError("auth", "HTTP 401")]},
            "ProviderError('auth: HTTP 401')",
            id="first-generation",
        ),
    ],
)
def test_a_provider_that_cannot_warm_up_fails_the_run_in_one_line(
    workspace, tmp_path, capsys, options, reason
):
    workspace.ollama = options
    output = tmp_path / "answers.json"
    assert main(_answers(workspace, "--output", str(output))) == 1
    error = capsys.readouterr().err
    assert error == f"error: could not warm up ollama (qwen3:8b): {reason}\n"
    assert _asked(workspace) == [] and not output.exists()


def test_a_reranker_that_cannot_be_fetched_fails_the_run_in_one_line(
    workspace, monkeypatch, capsys
):
    def unreachable(name, cache_dir, **options):
        raise httpx.ConnectError("huggingface.co is unreachable")

    monkeypatch.setattr(services, "build_reranker", unreachable)
    assert main(_answers(workspace)) == 1
    assert capsys.readouterr().err == "error: huggingface.co is unreachable\n"
    assert workspace.events == []


@pytest.mark.parametrize(
    "kind", ["missing-suite", "unknown-label", "bad-config", "bad-mlflow-url", "reserved-suite"]
)
def test_invalid_input_exits_2_in_one_line_before_generating(workspace, tmp_path, capsys, kind):
    command = _answers(workspace, "--output", str(tmp_path / "answers.json"))
    if kind == "missing-suite":
        command += ["--suite", "nope"]
    elif kind == "unknown-label":
        row = {**QUESTIONS["curated"][0], "relevant_provisions": ["AI Act Art. 999(1)"]}
        _write(workspace.golden / "curated.jsonl", [row])
    elif kind == "bad-config":
        config = tmp_path / "bad.yaml"
        config.write_text("bm25: {top_k: 0}\n", encoding="utf-8")
        command += ["--retrieval-config", str(config)]
    elif kind == "bad-mlflow-url":
        command += ["--mlflow-url", "127.0.0.1:5500"]
    else:  # a suite named like a total would be overwritten in MLflow
        _write(workspace.golden / "total.jsonl", QUESTIONS["curated"])
        command += ["--suite", "total"]
    assert main(command) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    assert workspace.events == [] and not (tmp_path / "answers.json").exists()


def test_limit_must_be_a_positive_integer(workspace, capsys):
    with pytest.raises(SystemExit) as raised:
        main(_answers(workspace, "--limit", "0"))
    assert raised.value.code == 2
    assert "must be a positive integer" in capsys.readouterr().err


def _serve(monkeypatch, server):
    def client(url):
        return MlflowClient(url, client=httpx.Client(transport=httpx.MockTransport(server)))

    monkeypatch.setattr(eval_command, "MlflowClient", client)


def test_eval_answers_logs_one_mlflow_run_to_the_answers_experiment(
    workspace, monkeypatch, tmp_path, capsys
):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    output = tmp_path / "answers.json"
    assert main(_answers(workspace, "--mlflow-url", URL, "--output", str(output))) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert server.experiments == {"ragwatch-answers": "1"}
    (run,) = server.runs.values()
    info = run["info"]
    assert (info["run_name"], info["status"]) == ("ollama", "FINISHED")
    assert info["end_time"] >= info["start_time"]
    assert run["tags"] == {"release": "test-release", "mlflow.source.git.commit": "f" * 40}
    params = run["params"]
    assert (params["provider"], params["model"], params["retriever"]) == (
        "ollama",
        "qwen3:8b",
        "hybrid-minilm",
    )
    assert params["prompt_version"] == PROMPT_VERSION
    assert params["config_sha256"] == report["config_sha256"]
    assert params["dataset_version"] == report["dataset_version"]
    assert (params["temperature"], params["max_tokens"], params["limit"]) == ("0.1", "700", "null")
    assert (params["embeddings"], params["embedding_model"]) == ("online", "hashing-1024")
    assert params["suites"] == '["curated", "out_of_scope"]'
    metrics = run["metrics"]
    summary = report["summary"]
    assert metrics["curated.citation_precision.provision"] == 0.5
    assert metrics["curated.false_refusal_rate"] == 0.5
    assert metrics["out_of_scope.refusal_accuracy"] == 1.0
    assert metrics["in_scope.citation_recall.provision"] == 0.5
    assert metrics["total.latency_ms.p95"] == summary["total"]["latency_ms"]["p95"]
    assert metrics == answer_report_metrics(report)
    artifact = json.loads(run["artifacts"]["report.json"])
    assert artifact == {key: value for key, value in report.items() if key != "mlflow"}
    lines = run["artifacts"]["questions.jsonl"].decode("utf-8").splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["curated-001", "curated-002", "out-001"]
    run_id = info["run_id"]
    url = f"{URL}/#/experiments/1/runs/{run_id}"
    assert report["mlflow"] == {"run_id": run_id, "url": url}  # rewritten after logging
    assert f"mlflow run ollama: {run_id} {url}" in capsys.readouterr().out


def test_an_answer_run_that_fails_is_marked_failed_in_mlflow(
    workspace, monkeypatch, tmp_path, capsys
):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    workspace.ollama = {"warm_up_error": httpx.ConnectError("connection refused")}
    output = tmp_path / "answers.json"
    assert main(_answers(workspace, "--mlflow-url", URL, "--output", str(output))) == 1
    assert capsys.readouterr().err.startswith("error: could not warm up ollama")
    # The run is created before generating, so the failure is recorded.
    (run,) = server.runs.values()
    assert (run["info"]["run_name"], run["info"]["status"]) == ("ollama", "FAILED")
    assert not output.exists()


def test_a_tracking_failure_keeps_the_answer_report(workspace, monkeypatch, tmp_path, capsys):
    server = FakeMlflow(fail=lambda request: request.url.path.endswith("/runs/log-batch"))
    _serve(monkeypatch, server)
    output = tmp_path / "answers.json"
    assert main(_answers(workspace, "--mlflow-url", URL, "--output", str(output))) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: MLflow tracking failed after the report was written: ")
    assert error.count("\n") == 1 and "runs logged: none" in error
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["provider"] == "ollama" and "mlflow" not in report
    (run,) = server.runs.values()
    assert run["info"]["status"] == "FAILED"


def test_eval_answers_pushes_its_scores_per_suite_to_the_pushgateway(
    workspace, tmp_path, capsys, pushgateway
):
    gateway = "http://127.0.0.1:9091"
    workspace.settings = workspace.settings.model_copy(update={"pushgateway_url": gateway})
    output = tmp_path / "answers.json"
    assert main(_answers(workspace, "--output", str(output))) == 0
    assert "warning" not in capsys.readouterr().err
    suites = json.loads(output.read_text(encoding="utf-8"))["summary"]["suites"]
    (request,) = pushgateway.requests  # one group per provider, so runs can coexist
    assert request.url == f"{gateway}/metrics/job/ragwatch-answers/provider/ollama"
    samples = request.samples()

    def value(name, suite, granularity=None):
        labels = {"provider": "ollama", "suite": suite}
        if granularity is not None:
            labels["granularity"] = granularity
        return samples[(f"eval_answers_{name}", tuple(sorted(labels.items())))]

    curated, out_of_scope = suites["curated"], suites["out_of_scope"]
    for granularity in ("provision", "article"):
        precision = curated["citation_precision"][granularity]
        assert value("citation_precision", "curated", granularity) == precision
        recall = curated["citation_recall"][granularity]
        assert value("citation_recall", "curated", granularity) == recall
    assert value("citation_validity", "curated") == curated["citation_validity"]
    assert value("false_refusal_rate", "curated") == curated["false_refusal_rate"]
    assert value("refusal_accuracy", "out_of_scope") == out_of_scope["refusal_accuracy"]
    p95 = out_of_scope["latency_ms"]["p95"] / 1000
    assert value("latency_p95_seconds", "out_of_scope") == pytest.approx(p95)
    assert ("eval_answers_last_timestamp_seconds", (("provider", "ollama"),)) in samples
    report = json.loads(output.read_text(encoding="utf-8"))
    (info,) = [dict(labels) for name, labels in samples if name == "eval_answers_info"]
    assert info == {
        "provider": "ollama",
        "model": report["model"],
        "retriever": report["retriever"],
        "index_version": report["index_version"],
        "dataset_version": report["dataset_version"],
    }


@pytest.mark.parametrize("kind", ["directory", "under-a-file"])
def test_the_output_is_checked_before_any_generation(
    workspace, monkeypatch, tmp_path, capsys, kind
):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    output = tmp_path / "out"
    if kind == "directory":
        output.mkdir()
    else:
        output.write_text("a file, not a directory\n", encoding="utf-8")
        output = output / "answers.json"
    assert main(_answers(workspace, "--mlflow-url", URL, "--output", str(output))) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and error.count("\n") == 1, error
    # Nothing was generated, and no MLflow run was created to be left RUNNING.
    assert workspace.events == [] and server.runs == {}


def test_a_report_that_cannot_be_written_after_generating_is_saved_aside(
    workspace, monkeypatch, tmp_path, capsys
):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", BrokenStdout())
        assert main(_answers(workspace, "--mlflow-url", URL)) == 1  # the report goes to stdout
    error = capsys.readouterr().err
    assert error.startswith("error: could not write the report: ") and error.count("\n") == 1
    saved = Path(error.rsplit("it was saved to ", 1)[1].strip())
    assert saved.parent == tmp_path
    report = json.loads(saved.read_text(encoding="utf-8"))
    assert (report["provider"], report["n_questions"]) == ("ollama", 3)
    assert len(_asked(workspace)) == 3
    (run,) = server.runs.values()
    assert run["info"]["status"] == "FAILED"  # not left RUNNING


def test_fake_provider_cannot_be_measured(workspace, capsys):
    # RAGWATCH_PRIMARY_PROVIDER may name the fake provider, but answer evaluations exclude it.
    workspace.settings = workspace.settings.model_copy(update={"primary_provider": "fake"})
    assert main(_answers(workspace)) == 2
    assert capsys.readouterr().err == (
        "error: eval answers measures ollama, omniroute, nim; the configured primary provider is "
        "'fake', so pass --provider\n"
    )
    assert workspace.events == [] and workspace.providers == {}


def test_a_length_cut_off_counts_its_tokens_and_cost_but_is_not_scored(workspace, tmp_path, capsys):
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text('"ollama/qwen3:8b": {input: 2.0, output: 8.0}\n', encoding="utf-8")
    workspace.settings = workspace.settings.model_copy(update={"pricing_config": pricing})
    workspace.ollama = {"finish_reason": "length"}
    output = tmp_path / "answers.json"
    assert main(_answers(workspace, "--output", str(output))) == 0
    assert capsys.readouterr().err == (
        "warning: 3 of 3 answers were served by the extractive fallback and are not scored\n"
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    first = report["questions"][0]
    assert first["degraded"] == ["finish_length", "extractive_fallback"]
    assert (first["provider"], first["generated"], first["ttft_ms"]) == ("ollama", False, None)
    assert first["answer"].startswith("No generated answer is available.")
    assert first["cost_usd"] == pytest.approx((120 * 2.0 + first["completion_tokens"] * 8.0) / 1e6)
    total = report["summary"]["total"]
    # The provider returned these answers, so their tokens and cost count...
    costs = [row["cost_usd"] for row in report["questions"]]
    assert all(cost > 0 for cost in costs)
    assert total["cost_usd_per_answer"] == pytest.approx(sum(costs) / 3)
    assert total["prompt_tokens_mean"] == 120.0
    # ...but their citations and refusals are not the model's, so nothing is scored.
    assert total["n_extractive_fallback"] == 3 and total["citation_validity"] is None
    assert total["citation_precision"] == {"provision": None, "article": None}
    assert total["refusal_accuracy"] is None and total["false_refusal_rate"] is None
    assert (total["generated"], total["not_generated"]) == (0, 3)
    assert total["degraded"] == {"extractive_fallback": 3, "finish_length": 3}


def test_a_question_without_context_is_refused_without_asking_the_provider(
    workspace, monkeypatch, tmp_path, capsys
):
    # Dense search fails and BM25 matches nothing, so retrieval finds no context at all.
    golden = tmp_path / "unmatched"
    golden.mkdir()
    curated = {"id": "curated-901", "question": "Zyxw vutsr?", "should_refuse": False}
    _write(golden / "curated.jsonl", [{**curated, "relevant_provisions": ["AI Act Art. 5(1)"]}])
    out = {"id": "out-901", "question": "Qpon mlkj?", "should_refuse": True}
    _write(golden / "out_of_scope.jsonl", [{**out, "relevant_provisions": []}])
    monkeypatch.setattr(eval_command, "make_embedder", lambda *args, **kwargs: FailingEmbedder())
    output = tmp_path / "answers.json"
    command = ["eval", "answers", "--golden-dir", str(golden), "--output", str(output)]
    assert main(command) == 0
    assert "warning" not in capsys.readouterr().err  # a refusal is not a fallback
    assert _asked(workspace) == []  # warmed up, but never asked
    report = json.loads(output.read_text(encoding="utf-8"))
    for row in report["questions"]:
        assert row["degraded"] == ["dense_skipped", "no_context"]
        assert (row["answer"], row["generated"], row["provider"]) == (REFUSAL, False, None)
        assert row["checks"]["refusal"] and row["retrieved"] == [] and row["citations"] == []
    curated = report["summary"]["suites"]["curated"]
    assert curated["false_refusal_rate"] == 1.0 and curated["n_precision_undefined"] == 1
    assert curated["uncited_share"] is None  # no substantive answer to cite
    assert curated["citation_recall"] == {"provision": 0.0, "article": 0.0}
    assert report["summary"]["suites"]["out_of_scope"]["refusal_accuracy"] == 1.0
    total = report["summary"]["total"]
    assert (total["generated"], total["not_generated"], total["n_extractive_fallback"]) == (0, 2, 0)
    assert total["prompt_tokens_mean"] is None and total["cost_usd_per_answer"] == 0.0


def test_eval_table_renders_the_answer_quality_table_with_its_provenance(
    workspace, monkeypatch, tmp_path, capsys
):
    server = FakeMlflow()
    _serve(monkeypatch, server)
    output = tmp_path / "answers.json"
    suites = ["--suite", "curated", "--suite", "synthetic", "--suite", "out_of_scope"]
    command = _answers(workspace, *suites, "--mlflow-url", URL, "--output", str(output))
    assert main(command) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    total = report["summary"]["total"]
    capsys.readouterr()
    assert main(["eval", "table", str(output)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == [
        "| Metric | curated | out_of_scope | synthetic | in-scope | all |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rows = {line.split(" | ")[0]: line for line in lines[2:] if line.startswith("| ")}
    assert rows["| Questions"] == "| Questions | 2 | 1 | 1 | 3 | 4 |"
    assert rows["| Citation precision, provision"] == (
        "| Citation precision, provision | 0.500 | — | 1.000 | 0.750 | 0.750 |"
    )
    assert rows["| Citation recall, article"] == (
        "| Citation recall, article | 0.500 | — | 1.000 | 0.667 | 0.667 |"
    )
    assert rows["| Answers citing nothing (no precision)"] == (
        "| Answers citing nothing (no precision) | 1 | — | 0 | 1 | 1 |"
    )
    assert rows["| Refusal accuracy"] == "| Refusal accuracy | — | 1.000 | — | — | 1.000 |"
    assert rows["| False-refusal rate"] == (
        "| False-refusal rate | 0.500 | — | 0.000 | 0.333 | 0.333 |"
    )
    assert rows["| Extractive fallbacks (not scored)"] == (
        "| Extractive fallbacks (not scored) | 0 | 0 | 0 | 0 | 0 |"
    )
    assert rows["| Degradations"] == "| Degradations | none | none | none | none | none |"
    latency = total["latency_ms"]
    expected = f"{latency['p50'] / 1000:.2f} / {latency['p95'] / 1000:.2f} / "
    assert rows["| Latency p50 / p95 / max (s)"].endswith(
        f" | {expected}{latency['max'] / 1000:.2f} |"
    )
    assert set(rows) == {
        "| Questions",
        "| Citation precision, provision",
        "| Citation precision, article",
        "| Citation recall, provision",
        "| Citation recall, article",
        "| Answers citing nothing (no precision)",
        "| Uncited share (non-refusals)",
        "| Citation validity",
        "| Refusal accuracy",
        "| False-refusal rate",
        "| Not generated",
        "| Extractive fallbacks (not scored)",
        "| Degradations",
        "| Latency p50 / p95 / max (s)",
        "| TTFT p50 / p95 / max (s)",
        "| Prompt / completion tokens (mean)",
        "| Cost per answer (USD)",
    }
    provenance = lines[-1]
    for part in (
        "`qwen3:8b` through ollama",
        "temperature 0.1, max_tokens 700, num_ctx 6144",
        f"prompt `{PROMPT_VERSION}`",
        f"retriever hybrid-minilm (`{SERVING_CONFIG.as_posix()}`, config_sha256 "
        f"`{report['config_sha256']}`)",
        "suites curated, out_of_scope, synthetic (4 questions)",
        f"dataset version `{report['dataset_version']}`",
        f"index version `{report['index_version']}`",
        "online embeddings",
        f"MLflow run `{report['mlflow']['run_id']}`",
    ):
        assert part in provenance, (part, provenance)


def test_eval_table_rejects_answer_reports_mixed_with_retrieval_or_malformed(tmp_path, capsys):
    answers, retrieval = tmp_path / "answers.json", tmp_path / "retrieval.json"
    answers.write_text(json.dumps({"provider": "ollama", "summary": {}}), encoding="utf-8")
    retrieval.write_text(json.dumps({"retriever": "bm25"}), encoding="utf-8")
    for paths, reason in (
        ([answers, retrieval], "retrieval and answer reports cannot share a table"),
        ([retrieval, answers], "retrieval and answer reports cannot share a table"),
        ([answers], "malformed answer report"),
    ):
        assert main(["eval", "table", *map(str, paths)]) == 2
        error = capsys.readouterr().err
        assert error.startswith(f"error: {reason}") and error.count("\n") == 1, error
