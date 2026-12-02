"""Answer evaluation: citation precision, recall and validity, refusals, latency and cost.

Each golden question is answered by the serving pipeline (`RagPipeline.ask`), and its answer is
scored here, from scratch:

- Citation mapping: a marker [n] cites the n-th context block, that block's chunk, and the
  chunk's provisions and article. The pipeline maps the markers (`AskResult.citations`); a marker
  that points at no provided block cites nothing.
- Citation precision: among the distinct cited chunks, the share that carry at least one gold
  provision (provision level) or whose article holds a gold provision (article level). It is
  undefined when the answer cites no block: such answers, refusals included, are left out of the
  precision mean and counted instead.
- Citation recall: the share of gold provisions (gold articles) carried by at least one cited
  chunk; 0 when the answer cites nothing.
- Citation validity: every marker points at a provided block (`checks.citation_valid`).
- Uncited share: the share of substantive in-scope answers, those that do not refuse, that cite
  no block; a substantive answer should cite (design section 9), a refusal has nothing to cite.
- Refusals (`checks.refusal`): refusal accuracy is the share of out-of-scope answers refused, the
  false-refusal rate the share of in-scope answers refused.

Edge cases:
- Several gold provisions: recall counts each one cited; a chunk that carries any of them is
  precise.
- A merged chunk with several provisions carries each of them, so one citation can cover several
  gold provisions, and it is precise if any of its provisions is gold.
- Duplicate markers ([1] ... [1]), or two markers that reach the same chunk, cite it once.
- An extractive fallback replaces an answer the provider did not deliver with the top blocks,
  each with a marker of its own. Those citations, and the absent refusal, are not the model's:
  fallback answers are counted on their own and left out of every citation and refusal metric.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import httpx
import numpy as np

from ragwatch.corpus.chunk import Chunk
from ragwatch.evaluation.dataset import GoldenQuestion
from ragwatch.generation.citations import Citation
from ragwatch.generation.providers.base import GenerationLimits, Provider, ProviderError
from ragwatch.pipeline import AskResult

log = logging.getLogger(__name__)

LEVELS = ("provision", "article")
# The summary scopes that follow the per-suite summaries; MLflow metric names start with a scope.
TOTAL_SCOPES = ("in_scope", "total")
_FALLBACK = "extractive_fallback"
# One token, with time for a model that is still loading.
_WARM_UP_LIMITS = GenerationLimits(max_tokens=1, ttft_s=120.0, total_s=120.0)


class AnswerEvaluationError(RuntimeError):
    """The evaluation could not run: the provider could not be warmed up."""


@dataclass(frozen=True)
class CitationScores:
    precision: float | None  # None when the answer cites no block
    recall: float


def cited_chunks(citations: Iterable[Citation], chunks_by_id: Mapping[str, Chunk]) -> list[Chunk]:
    """The distinct chunks an answer cites, in the order of their first marker."""
    return [chunks_by_id[chunk_id] for chunk_id in dict.fromkeys(c.chunk_id for c in citations)]


def _label_scores(gold: set[str], cited: Sequence[set[str]]) -> CitationScores:
    if not cited:
        return CitationScores(None, 0.0)
    precise = sum(1 for labels in cited if labels & gold)
    return CitationScores(precise / len(cited), len(gold & set().union(*cited)) / len(gold))


def score_citations(
    gold_provisions: Iterable[str], cited: Sequence[Chunk], articles: Mapping[str, str]
) -> dict[str, CitationScores]:
    """Citation precision and recall of the distinct `cited` chunks, at provision level (the
    chunks' provisions against the gold provisions) and at article level (the chunks' articles
    against the articles of the gold provisions)."""
    gold = set(gold_provisions)
    if not gold:
        raise ValueError("citation scores require at least one gold provision")
    unknown = gold - articles.keys()
    if unknown:
        raise ValueError(f"unknown gold provisions: {sorted(unknown)}")
    return {
        "provision": _label_scores(gold, [set(chunk.provisions) for chunk in cited]),
        "article": _label_scores({articles[key] for key in gold}, [{c.article} for c in cited]),
    }


def score_answer(
    item: GoldenQuestion,
    result: AskResult,
    chunks_by_id: Mapping[str, Chunk],
    articles: Mapping[str, str],
) -> dict:
    """One question's row: the answer, its citations with their chunks' provisions and article,
    its metrics (null for an out-of-scope question), and the pipeline's checks, degradations,
    latency, tokens and cost."""
    scores = (
        None
        if item.should_refuse
        else score_citations(
            item.relevant_provisions, cited_chunks(result.citations, chunks_by_id), articles
        )
    )
    return {
        "id": item.id,
        "suite": item.suite,
        "question": item.question,
        "should_refuse": item.should_refuse,
        "gold_provisions": list(item.relevant_provisions),
        "answer": result.answer,
        "generated": result.generated,
        "citations": [
            {
                "n": citation.n,
                "ref": citation.ref,
                "chunk_id": citation.chunk_id,
                "provisions": list(chunks_by_id[citation.chunk_id].provisions),
                "article": chunks_by_id[citation.chunk_id].article,
            }
            for citation in result.citations
        ],
        # The retrieved chunks in block order; with context_trimmed the prompt kept a prefix.
        "retrieved": [entry.chunk_id for entry in result.retrieved],
        "checks": result.checks.as_dict(),
        "metrics": {
            "citation_precision": (
                None if scores is None else {level: scores[level].precision for level in LEVELS}
            ),
            "citation_recall": (
                None if scores is None else {level: scores[level].recall for level in LEVELS}
            ),
        },
        "degraded": list(result.degraded),
        "provider": result.provider,
        "model": result.model,
        "attempts": [asdict(attempt) for attempt in result.attempts],
        "latency_ms": result.latency_ms,
        "ttft_ms": result.ttft_ms,
        "prompt_tokens": result.usage.input_tokens,
        "completion_tokens": result.usage.output_tokens,
        "cost_usd": result.cost_usd,
        "stage_seconds": result.stage_seconds,
    }


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _share(flags: Sequence[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _percentiles(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    p50, p95 = np.percentile(values, [50, 95])
    return {"p50": float(p50), "p95": float(p95), "max": float(max(values))}


def summarize(rows: Sequence[dict]) -> dict:
    """Macro averages over these rows, each question with equal weight; a metric without rows to
    average is None.

    Rows served by the extractive fallback count only in `n_extractive_fallback`, the generation
    outcomes, latency and cost. `n_precision_undefined` counts the scored in-scope answers that
    cite nothing, refusals included, which the precision mean leaves out. `uncited_share` is the
    share of the scored in-scope answers that do not refuse and cite nothing. The outcomes are
    `generated` (answers the provider generated), `not_generated` (all other answers: the
    extractive fallback, and the refusal the pipeline gives without asking the provider when
    retrieval finds no context, `no_context`) and `degraded`, the count of each degradation
    reason. Latency is the pipeline's, from the question to the answer; TTFT exists for
    generated answers only. Token means cover the answers the provider returned, a cut-off one
    included; the cost per answer covers every answer.
    """
    if not rows:
        raise ValueError("a summary requires at least one answer")
    scored = [row for row in rows if _FALLBACK not in row["degraded"]]
    in_scope = [row for row in scored if not row["should_refuse"]]
    out_of_scope = [row for row in scored if row["should_refuse"]]
    citing = [row for row in in_scope if row["citations"]]
    substantive = [row for row in in_scope if not row["checks"]["refusal"]]
    returned = [row for row in rows if row["provider"] is not None]
    return {
        "n_questions": len(rows),
        "n_extractive_fallback": len(rows) - len(scored),
        "citation_precision": {
            level: _mean([row["metrics"]["citation_precision"][level] for row in citing])
            for level in LEVELS
        },
        "citation_recall": {
            level: _mean([row["metrics"]["citation_recall"][level] for row in in_scope])
            for level in LEVELS
        },
        "n_precision_undefined": len(in_scope) - len(citing) if in_scope else None,
        "uncited_share": _share([not row["citations"] for row in substantive]),
        "citation_validity": _share([row["checks"]["citation_valid"] for row in scored]),
        "refusal_accuracy": _share([row["checks"]["refusal"] for row in out_of_scope]),
        "false_refusal_rate": _share([row["checks"]["refusal"] for row in in_scope]),
        "generated": sum(1 for row in rows if row["generated"]),
        "not_generated": sum(1 for row in rows if not row["generated"]),
        "degraded": dict(sorted(Counter(r for row in rows for r in row["degraded"]).items())),
        "latency_ms": _percentiles([row["latency_ms"] for row in rows]),
        "ttft_ms": _percentiles([row["ttft_ms"] for row in rows if row["ttft_ms"] is not None]),
        "prompt_tokens_mean": _mean([row["prompt_tokens"] for row in returned]),
        "completion_tokens_mean": _mean([row["completion_tokens"] for row in returned]),
        "cost_usd_per_answer": _mean([row["cost_usd"] for row in rows]),
    }


def answer_summary(rows: Sequence[dict]) -> dict:
    """The summary of each suite, in row order, of the in-scope questions together (None
    without any) and of every question."""
    suites = dict.fromkeys(row["suite"] for row in rows)
    in_scope = [row for row in rows if not row["should_refuse"]]
    return {
        "suites": {
            suite: summarize([row for row in rows if row["suite"] == suite]) for suite in suites
        },
        "in_scope": summarize(in_scope) if in_scope else None,
        "total": summarize(rows),
    }


def check_suite_names(suites: Iterable[str]) -> None:
    """Refuse a suite named like a total scope, whose MLflow metrics the total would overwrite."""
    reserved = sorted(set(suites).intersection(TOTAL_SCOPES))
    if reserved:
        raise ValueError(f"suite names {reserved} are reserved for the answer summary totals")


def limit_questions(questions: Sequence[GoldenQuestion], limit: int | None) -> list[GoldenQuestion]:
    """The first `limit` questions of each suite, in order; all of them without a limit."""
    taken: Counter[str] = Counter()
    kept = []
    for item in questions:
        if limit is None or taken[item.suite] < limit:
            kept.append(item)
            taken[item.suite] += 1
    return kept


def warm_up(provider: Provider, system: str) -> None:
    """Load the provider's model, then generate one token with the answer prompt's system text,
    so that the first question pays neither the load nor the first inference.

    A load alone is not enough: on Ollama the first prompt batch after a load ran about 25
    times slower than the next ones in one measurement on the eval host (106 against about
    2,800 tokens per second), which put about 5 s into the first answer.
    """
    try:
        provider.warm_up()
        for _ in provider.stream(system, "warm-up", _WARM_UP_LIMITS):
            pass
    except (httpx.HTTPError, ProviderError) as exc:
        raise AnswerEvaluationError(
            f"could not warm up {provider.name} ({provider.model}): {exc!r}"
        ) from exc


def evaluate_answers(
    questions: Sequence[GoldenQuestion],
    ask: Callable[[str], AskResult],
    chunks: Sequence[Chunk],
    articles: Mapping[str, str],
) -> list[dict]:
    """Ask the questions one at a time, in order, and score each answer."""
    by_id = {chunk.id: chunk for chunk in chunks}
    rows = []
    for number, item in enumerate(questions, start=1):
        result = ask(item.question)
        rows.append(score_answer(item, result, by_id, articles))
        log.info(
            "answered %s (%d/%d) in %.1f s%s",
            item.id,
            number,
            len(questions),
            result.latency_ms / 1000,
            f", degraded: {', '.join(result.degraded)}" if result.degraded else "",
        )
    return rows


def answer_report(rows: Sequence[dict], parameters: dict, *, retriever: str) -> dict:
    """The report of one answer run: its parameters, the summaries and the question rows."""
    return {
        "retriever": retriever,
        "provider": parameters["provider"],
        "model": parameters["model"],
        "prompt_version": parameters["prompt_version"],
        "index_version": parameters["index_version"],
        "dataset_version": parameters["dataset_version"],
        "config_sha256": parameters["config_sha256"],
        "parameters": parameters,
        "n_questions": len(rows),
        "summary": answer_summary(rows),
        "questions": list(rows),
    }
