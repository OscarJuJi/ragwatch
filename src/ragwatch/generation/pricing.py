"""Per-model token prices. Zero for local inference and the NIM free tier."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

from ragwatch.generation.providers.base import Usage

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Price:
    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0

    def cost(self, usage: Usage) -> float:
        return (
            usage.input_tokens * self.input_per_mtok + usage.output_tokens * self.output_per_mtok
        ) / 1_000_000


def load_pricing(path: Path) -> dict[str, Price]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        str(key): Price(float(value.get("input", 0.0)), float(value.get("output", 0.0)))
        for key, value in data.items()
    }


def price_for(pricing: dict[str, Price], provider: str, model: str) -> Price:
    key = f"{provider}/{model}"
    if key not in pricing:
        log.warning("no price configured for %s; counting it as free", key)
        return Price()
    return pricing[key]
