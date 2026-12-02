"""The worker's scheduler: named periodic jobs on an injectable clock (design §3, §9).

One thread runs the jobs one after another, so no two jobs overlap: a slow job delays the
others instead of piling up. Every job runs once at start, then every `interval_s` from its
schedule. A late wake-up does not shift the schedule, and a run that overruns its interval
skips the runs it missed instead of catching up with them back to back.

A job that raises is logged and counted, and the loop goes on. Each run is one span, a trace
of its own, and its duration is observed inside it, so the histogram's exemplar points to it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from opentelemetry import trace

from ragwatch.observability.tracing import error_log_fields, error_text, record_error
from ragwatch.worker.metrics import WorkerMetrics

log = logging.getLogger(__name__)

# The longest wait between two looks at the stop request and the clock. Event.wait returns at
# once when the event is set, so this only bounds how late a clock that jumped is noticed.
MAX_SLEEP_S = 1.0


@dataclass(frozen=True)
class Job:
    """`run` is called without arguments; whatever it returns is ignored, what it raises is
    the run's failure."""

    name: str
    interval_s: float
    run: Callable[[], object]

    def __post_init__(self) -> None:
        if not self.interval_s > 0:
            raise ValueError(
                f"the interval of job {self.name!r} must be positive, not {self.interval_s}"
            )


@dataclass
class _Schedule:
    job: Job
    next_due: float  # on the scheduler's clock

    def advance(self, now: float) -> None:
        """Move to the first scheduled time after `now`: from the scheduled time that was just
        served, not from `now`, so that the jobs keep their rhythm."""
        past = max(0.0, (now - self.next_due) // self.job.interval_s)  # whole intervals gone by
        self.next_due += (past + 1) * self.job.interval_s


class Scheduler:
    def __init__(
        self,
        jobs: Iterable[Job],
        metrics: WorkerMetrics,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        tracer: trace.Tracer | None = None,
        capture_content: bool = False,
    ) -> None:
        self.jobs = tuple(jobs)
        names: set[str] = set()
        for job in self.jobs:
            if job.name in names:
                raise ValueError(f"the job name {job.name!r} is used twice")
            names.add(job.name)
        self._metrics = metrics
        self._clock = clock
        self._wall_clock = wall_clock  # the time of a success, which Prometheus compares to now
        self._tracer = tracer if tracer is not None else trace.NoOpTracer()
        self._capture_content = capture_content
        start = clock()
        self._schedules = [_Schedule(job, start) for job in self.jobs]

    def seconds_until_due(self) -> float:
        now = self._clock()
        soonest = min((s.next_due for s in self._schedules), default=now + MAX_SLEEP_S)
        return max(0.0, soonest - now)

    def run_due(self, stop: threading.Event | None = None) -> list[str]:
        """Run the jobs that are due, in order, and return their names. With `stop`, none
        starts once it is set."""
        ran = []
        for schedule in self._schedules:
            if stop is not None and stop.is_set():
                break
            if self._clock() >= schedule.next_due:
                self._run(schedule)
                ran.append(schedule.job.name)
        return ran

    def run(self, stop: threading.Event, sleep: Callable[[float], object] | None = None) -> None:
        """Run the jobs until `stop` is set. A job in flight finishes first; none starts after.
        `sleep` replaces the wait on `stop`, for tests with a fake clock."""
        wait = sleep if sleep is not None else stop.wait
        while not stop.is_set():
            self.run_due(stop)
            if stop.is_set():
                break
            wait(min(self.seconds_until_due(), MAX_SLEEP_S))

    def _run(self, schedule: _Schedule) -> None:
        job = schedule.job
        capture = self._capture_content
        # record_error, not the SDK, marks a failure: it leaves the error's message out.
        with self._tracer.start_as_current_span(
            f"job {job.name}",
            attributes={"ragwatch.job.name": job.name},
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            started = self._clock()
            outcome = "success"
            try:
                job.run()
            except Exception as exc:
                outcome = "failure"
                record_error(span, exc, capture_content=capture)
                log.error(
                    "job %s failed: %s",
                    job.name,
                    error_text(exc, capture_content=capture),
                    **error_log_fields(exc, capture_content=capture),
                )
            finished = self._clock()
            span.set_attribute("ragwatch.job.outcome", outcome)
            self._metrics.record_job(job.name, outcome, finished - started, self._wall_clock())
        schedule.advance(finished)
