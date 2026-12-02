"""Fault injection for incident drills (design §12): added latency per stage.

RAGWATCH_FAULT_STAGE_DELAY_MS names stages of the query path (design §4) and a delay for each,
in whole milliseconds from 0 to MAX_DELAY_MS: "fuse=2500" or "fuse=2500,rerank=500". Only the six
stages that rag_stage_duration_seconds times can be delayed (DELAYABLE_STAGES): build_prompt,
check_answer and log_request are spans without a timer, and a delay there would be a gap in the
stage panels that no stage accounts for. It is read at startup, and a malformed value fails
there with a ValueError that names the offending entry. Unset, empty or all zero, nothing is
injected.

The delay is a sleep at the start of the named stage, inside its span and its timer, so it
shows in the trace (the stage span gets a ragwatch.fault.delay event with the delay), in the
stage histogram and in the HTTP latency. It runs before the stage's own work, outside the call
that the stage's timeout guards (embed 2 s, dense 1 s, rerank 2 s, TTFT and total for
generation): it adds latency and causes no degradation.

An active fault is never silent: the service logs it at WARNING on startup and /readyz lists
it. This is a drill tool; never set it in production.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from ragwatch.config import Settings

log = logging.getLogger(__name__)

SETTING = "RAGWATCH_FAULT_STAGE_DELAY_MS"
# The stages that rag_stage_duration_seconds times (metrics.STAGES), in the order a request runs
# them: a delay shows in their spans, their timings and that histogram.
DELAYABLE_STAGES = ("embed_query", "dense_search", "bm25_search", "fuse", "rerank", "generate")
# The other stage spans of design §4, which have no timer.
UNTIMED_STAGES = ("build_prompt", "check_answer", "log_request")
MAX_DELAY_MS = 30_000
DELAY_EVENT = "ragwatch.fault.delay"
DELAY_ATTRIBUTE = "ragwatch.fault.delay_ms"


def parse_stage_delays(value: str | None) -> dict[str, int]:
    """The delay in milliseconds of each stage that `value` names; a zero delay is left out.

    Raises ValueError, naming the offending entry, for an empty entry, one that is not
    stage=milliseconds, an unknown, untimed or repeated stage, and a delay that is not a whole
    number from 0 to MAX_DELAY_MS.
    """
    delays: dict[str, int] = {}
    if value is None or not value.strip():
        return delays
    seen: set[str] = set()
    for entry in value.split(","):
        if not entry.strip():
            raise ValueError(f"{SETTING}: empty entry in {value!r}")
        stage, sep, raw = (part.strip() for part in entry.partition("="))
        if not sep or not stage:
            raise ValueError(
                f"{SETTING}: entry {entry.strip()!r} is not stage=milliseconds (e.g. fuse=2500)"
            )
        if stage in UNTIMED_STAGES:
            raise ValueError(
                f"{SETTING}: stage {stage!r} cannot be delayed: it is not timed by "
                "rag_stage_duration_seconds, so the delay would show in no stage panel; the "
                f"delayable stages are {', '.join(DELAYABLE_STAGES)}"
            )
        if stage not in DELAYABLE_STAGES:
            raise ValueError(
                f"{SETTING}: unknown stage {stage!r}; the delayable stages are "
                f"{', '.join(DELAYABLE_STAGES)}"
            )
        if stage in seen:
            raise ValueError(f"{SETTING}: stage {stage!r} is given twice")
        seen.add(stage)
        if not (raw.isascii() and raw.isdigit()) or int(raw) > MAX_DELAY_MS:
            raise ValueError(
                f"{SETTING}: the delay of {stage!r} must be a whole number of milliseconds "
                f"from 0 to {MAX_DELAY_MS}, not {raw!r}"
            )
        if int(raw) > 0:
            delays[stage] = int(raw)
    return delays


@dataclass(frozen=True)
class StageFaults:
    """The delays injected into the stages of the query path; none by default."""

    stage_delay_ms: Mapping[str, int] = field(default_factory=dict)

    @classmethod
    def from_setting(cls, value: str | None) -> StageFaults:
        return cls(parse_stage_delays(value))

    @property
    def active(self) -> bool:
        return any(ms > 0 for ms in self.stage_delay_ms.values())

    def describe(self) -> dict[str, Any]:
        """The active faults, as /readyz lists them."""
        return {"stage_delay_ms": dict(self.stage_delay_ms)}

    def summary(self) -> str:
        return ", ".join(f"{stage}={ms} ms" for stage, ms in self.stage_delay_ms.items())

    def delay(self, stage: str, span: Span) -> None:
        """Sleep for the delay of `stage`, if any, noting it on the stage's span first."""
        ms = self.stage_delay_ms.get(stage, 0)
        if ms <= 0:
            return
        span.add_event(DELAY_EVENT, {DELAY_ATTRIBUTE: ms})  # the OTel API never raises
        time.sleep(ms / 1000)


NO_FAULTS = StageFaults()


def faults_from_settings(settings: Settings) -> StageFaults:
    """The faults that `settings` inject, logged at WARNING when there are any."""
    faults = StageFaults.from_setting(settings.fault_stage_delay_ms)
    if faults.active:
        log.warning(
            "fault injection is active: %s adds %s; a drill tool, never for production",
            SETTING,
            faults.summary(),
        )
    return faults
