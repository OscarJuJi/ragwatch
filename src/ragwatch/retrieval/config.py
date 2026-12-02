"""Retrieval and generation parameters, versioned in config/retrieval.yaml."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

# Precision of the cross-encoder weights; each reranker maps a variant to one model file.
RERANK_VARIANTS = ("fp32", "int8")
# Tokens per (question, passage) pair: below 4 the special tokens leave no room for content,
# and 512 is the positional limit of MiniLM, the only cross-encoder.
RERANK_MAX_LENGTH = (4, 512)


@dataclass(frozen=True)
class Timeouts:
    embed_s: float = 2.0
    dense_s: float = 1.0
    rerank_s: float = 2.0
    ttft_s: float = 15.0
    total_s: float = 90.0


@dataclass(frozen=True)
class RetrievalConfig:
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    bm25_top_k: int = 50
    dense_top_k: int = 50
    rrf_k: int = 60
    pool_size: int = 20
    reranker: str = "minilm"
    context_k: int = 6
    rerank_variant: str = "int8"
    rerank_max_length: int = 256
    rerank_batch_size: int = 16
    max_tokens: int = 700
    context_token_budget: int = 4500
    timeouts: Timeouts = field(default_factory=Timeouts)


# The fields that shape the rankings the evaluation gate scores: bm25.k1, .b and .top_k;
# dense.top_k; fusion.rrf_k and .pool_size; rerank.model, .variant, .max_length and .batch_size.
# Generation settings, timeouts and rerank.context_k (evaluation keeps the top 10) do not count.
RANKING_FIELDS = (
    "bm25_k1",
    "bm25_b",
    "bm25_top_k",
    "dense_top_k",
    "rrf_k",
    "pool_size",
    "reranker",
    "rerank_variant",
    "rerank_max_length",
    "rerank_batch_size",
)


def config_sha256(config: RetrievalConfig) -> str:
    """SHA-256 of the effective RANKING_FIELDS as canonical JSON.

    Values are taken after defaults are filled in, so comments, key order, spacing and values
    written out at their defaults leave it unchanged.
    """
    values = {name: value for name, value in asdict(config).items() if name in RANKING_FIELDS}
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _bounded_int(value: object, name: str, bounds: tuple[int, int]) -> int:
    number = _positive_int(value, name)
    low, high = bounds
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")
    return number


def _positive_seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"{name} must be a positive number of seconds, got {value!r}")
    return float(value)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string, got {value!r}")
    return value


def _choice(value: object, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, got {value!r}")
    return value


def _section(data: dict, name: str) -> dict:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping, got {value!r}")
    return value


def load_retrieval_config(path: Path) -> RetrievalConfig:
    """Read the config file; a malformed section or value raises ValueError naming its key."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must hold a mapping of sections, got {type(data).__name__}")
    bm25, dense = _section(data, "bm25"), _section(data, "dense")
    fusion, rerank = _section(data, "fusion"), _section(data, "rerank")
    generation, timeouts = _section(data, "generation"), _section(data, "timeouts_s")
    defaults = RetrievalConfig()
    return RetrievalConfig(
        bm25_k1=_number(bm25.get("k1", defaults.bm25_k1), "bm25.k1"),
        bm25_b=_number(bm25.get("b", defaults.bm25_b), "bm25.b"),
        bm25_top_k=_positive_int(bm25.get("top_k", defaults.bm25_top_k), "bm25.top_k"),
        dense_top_k=_positive_int(dense.get("top_k", defaults.dense_top_k), "dense.top_k"),
        rrf_k=_positive_int(fusion.get("rrf_k", defaults.rrf_k), "fusion.rrf_k"),
        pool_size=_positive_int(fusion.get("pool_size", defaults.pool_size), "fusion.pool_size"),
        reranker=_text(rerank.get("model", defaults.reranker), "rerank.model"),
        context_k=_positive_int(rerank.get("context_k", defaults.context_k), "rerank.context_k"),
        rerank_variant=_choice(
            rerank.get("variant", defaults.rerank_variant), "rerank.variant", RERANK_VARIANTS
        ),
        rerank_max_length=_bounded_int(
            rerank.get("max_length", defaults.rerank_max_length),
            "rerank.max_length",
            RERANK_MAX_LENGTH,
        ),
        rerank_batch_size=_positive_int(
            rerank.get("batch_size", defaults.rerank_batch_size), "rerank.batch_size"
        ),
        max_tokens=_positive_int(
            generation.get("max_tokens", defaults.max_tokens), "generation.max_tokens"
        ),
        context_token_budget=_positive_int(
            generation.get("context_token_budget", defaults.context_token_budget),
            "generation.context_token_budget",
        ),
        timeouts=Timeouts(
            embed_s=_positive_seconds(
                timeouts.get("embed", defaults.timeouts.embed_s), "timeouts_s.embed"
            ),
            dense_s=_positive_seconds(
                timeouts.get("dense", defaults.timeouts.dense_s), "timeouts_s.dense"
            ),
            rerank_s=_positive_seconds(
                timeouts.get("rerank", defaults.timeouts.rerank_s), "timeouts_s.rerank"
            ),
            ttft_s=_positive_seconds(
                timeouts.get("ttft", defaults.timeouts.ttft_s), "timeouts_s.ttft"
            ),
            total_s=_positive_seconds(
                timeouts.get("total", defaults.timeouts.total_s), "timeouts_s.total"
            ),
        ),
    )
