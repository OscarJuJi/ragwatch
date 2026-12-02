"""Scripted provider for tests and CI smoke runs."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence

from ragwatch.generation.providers.base import (
    Completed,
    GenerationLimits,
    GenerationResult,
    Provider,
    ProviderError,
    StreamEvent,
    TextDelta,
    Usage,
)


class FakeProvider(Provider):
    def __init__(
        self,
        name: str = "fake",
        model: str = "fake-1",
        reply: str = "The provision prohibits it [1].",
        *,
        finish_reason: str = "stop",
        errors: Sequence[ProviderError | None] = (),
        fail_after_deltas: int | None = None,
        input_tokens: int = 120,
    ) -> None:
        self.name = name
        self.model = model
        self.reply = reply
        self.finish_reason = finish_reason
        self._errors = list(errors)
        self.fail_after_deltas = fail_after_deltas
        self.input_tokens = input_tokens
        self.calls = 0

    def stream(self, system: str, user: str, limits: GenerationLimits) -> Iterator[StreamEvent]:
        self.calls += 1
        error = self._errors.pop(0) if self._errors else None
        started = time.perf_counter()
        words = self.reply.split(" ")
        emitted: list[str] = []
        for index, word in enumerate(words):
            if error is not None and (
                self.fail_after_deltas is None or index >= self.fail_after_deltas
            ):
                raise error
            text = word if index == 0 else f" {word}"
            emitted.append(text)
            yield TextDelta(text)
        if error is not None:
            raise error
        yield Completed(
            GenerationResult(
                provider=self.name,
                model=self.model,
                text="".join(emitted),
                usage=Usage(self.input_tokens, len(words)),
                finish_reason=self.finish_reason,
                ttft_s=0.0,
                duration_s=time.perf_counter() - started,
            )
        )
