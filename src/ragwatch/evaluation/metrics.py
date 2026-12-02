"""Macro retrieval metrics at provision and article granularity."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache

from ragwatch.corpus.chunk import Chunk

CUTOFFS = (1, 3, 5, 10)


@dataclass(frozen=True)
class RankingScores:
    recall_at: dict[int, float]
    mrr_at_10: float
    ndcg_at_10: float

    def as_dict(self) -> dict:
        return {
            "recall_at": {str(k): v for k, v in self.recall_at.items()},
            "mrr_at_10": self.mrr_at_10,
            "ndcg_at_10": self.ndcg_at_10,
        }


@dataclass(frozen=True)
class RetrievalScores:
    provision: RankingScores
    article: RankingScores

    def as_dict(self) -> dict:
        return {"provision": self.provision.as_dict(), "article": self.article.as_dict()}


def _binary_ideal_dcg(n_labels: int) -> float:
    """Ideal DCG@10 when no chunk holds two gold labels: one new label at each rank."""
    return sum(1.0 / math.log2(rank + 1) for rank in range(1, min(n_labels, max(CUTOFFS)) + 1))


def _searched_ideal_dcg(masks: set[int], n_labels: int) -> float:
    """Best DCG@10 over orderings of chunks that cover these gold-label bitmasks.

    The exact search is exponential in the number of gold labels; the golden-set loader
    caps labels per row (dataset.MAX_LABELS).
    """
    complete = (1 << n_labels) - 1

    @cache
    def best(rank: int, covered: int) -> float:
        if rank > max(CUTOFFS) or covered == complete:
            return 0.0
        return max(
            (mask & ~covered).bit_count() / math.log2(rank + 1) + best(rank + 1, covered | mask)
            for mask in masks
            if mask & ~covered
        )

    return best(1, 0)


def _ideal_dcg(gold: set[str], label_sets: Iterable[Iterable[str]]) -> float:
    """Best DCG@10 over any ordering of chunks with these label sets.

    One single-label chunk per gold label is always available, so an unreachable label still
    counts against the ranking. When no chunk holds more than one gold label, the ideal has
    a closed form; otherwise it comes from an exact search.
    """
    bits = {label: 1 << index for index, label in enumerate(sorted(gold))}
    masks = set(bits.values())
    masks.update(sum(bits[label] for label in gold.intersection(labels)) for labels in label_sets)
    masks.discard(0)
    if all(mask.bit_count() == 1 for mask in masks):
        return _binary_ideal_dcg(len(bits))
    return _searched_ideal_dcg(masks, len(bits))


def _score_labels(
    gold: set[str], ranked_labels: Sequence[set[str]], corpus_labels: Iterable[Iterable[str]]
) -> RankingScores:
    if not gold:
        raise ValueError("retrieval scores require at least one relevant label")
    found: set[str] = set()
    recall: dict[int, float] = {}
    reciprocal_rank = 0.0
    dcg = 0.0
    for rank in range(1, max(CUTOFFS) + 1):
        current = ranked_labels[rank - 1] & gold if rank <= len(ranked_labels) else set()
        novel = current - found
        if novel:
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank
            dcg += len(novel) / math.log2(rank + 1)  # repeated labels earn nothing
            found.update(novel)
        if rank in CUTOFFS:
            recall[rank] = len(found) / len(gold)
    ideal = _ideal_dcg(gold, [*corpus_labels, *ranked_labels])
    return RankingScores(recall, reciprocal_rank, dcg / ideal)


def score_ranking(
    gold_provisions: set[str],
    ranked_chunks: Sequence[Chunk],
    articles: Mapping[str, str],
    corpus: Iterable[Chunk],
) -> RetrievalScores:
    """Score one ranking at provision and article level.

    nDCG@10 gives the chunk at rank r the gain g_r = the number of gold labels (provision
    keys, or article keys) it covers that no higher-ranked chunk covered, so
    DCG@10 = sum of g_r / log2(r + 1). The ideal DCG is the best DCG@10 that any ordering of
    `corpus` chunks reaches under the same rule, so a perfect ranking scores 1.0 even when
    one chunk holds several gold provisions. This is alpha-nDCG with alpha = 1 (Clarke et
    al., 2008); when no chunk holds more than one gold label it equals binary nDCG.
    """
    unknown = gold_provisions - articles.keys()
    if unknown:
        raise ValueError(f"unknown gold provisions: {sorted(unknown)}")
    gold_articles = {articles[key] for key in gold_provisions}
    corpus = list(corpus)
    return RetrievalScores(
        _score_labels(
            gold_provisions,
            [set(chunk.provisions) for chunk in ranked_chunks],
            [chunk.provisions for chunk in corpus],
        ),
        _score_labels(
            gold_articles,
            [{chunk.article} for chunk in ranked_chunks],
            [(chunk.article,) for chunk in corpus],
        ),
    )


def average_scores(scores: Sequence[RetrievalScores]) -> RetrievalScores:
    """Macro average: each question has equal weight, regardless of label count."""
    if not scores:
        raise ValueError("at least one retrieval score is required")

    def mean(granularity: str) -> RankingScores:
        values = [getattr(score, granularity) for score in scores]
        n = len(values)
        return RankingScores(
            {k: sum(v.recall_at[k] for v in values) / n for k in CUTOFFS},
            sum(v.mrr_at_10 for v in values) / n,
            sum(v.ndcg_at_10 for v in values) / n,
        )

    return RetrievalScores(mean("provision"), mean("article"))
