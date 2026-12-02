"""Background probe of the API's dependencies, reported as rag_dependency_up.

Every interval (15 s) the checks run, each in its own daemon thread under a deadline: a
check that returns False, raises or has not answered by the deadline means down, and one
hung check holds neither the others nor the probe. Only changes of state are logged, so a
dependency that stays down logs once.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)

_JOIN_TIMEOUT_S = 2.0  # the thread is a daemon: one still busy after this ends with the process
_HTTP_TIMEOUT_S = 2.0
# Above the checks' own 2 s timeouts, so that those report their own errors; a SELECT 1 on a
# hung server, which has none, ends here.
_DEADLINE_S = 3.0


def http_ok(
    client: httpx.Client,
    url: str,
    *,
    timeout_s: float = _HTTP_TIMEOUT_S,
    headers: Mapping[str, str] | None = None,
) -> bool:
    """True when GET url answers 200. Transport errors propagate, for the probe to log."""
    return client.get(url, timeout=timeout_s, headers=headers).status_code == 200


@dataclass
class _Run:
    """One check running in its daemon thread; written under the probe's condition."""

    finished: bool = False
    up: bool = False
    error: Exception | None = None


class DependencyProbe:
    def __init__(
        self,
        checks: Mapping[str, Callable[[], bool]],
        report: Callable[[str, bool], None],
        *,
        interval_s: float = 15.0,
        deadline_s: float = _DEADLINE_S,
    ) -> None:
        self._checks = dict(checks)
        self._report = report
        self._interval_s = interval_s
        self._deadline_s = deadline_s
        self._stop = threading.Event()
        self._changed = threading.Condition()  # a check finished, or stop() was called
        self._thread: threading.Thread | None = None
        self._runs: dict[str, _Run] = {}  # the latest run of each check
        self._last: dict[str, bool] = {}

    def check_once(self) -> dict[str, bool]:
        """Run every check, wait for each up to the deadline, and report it. Never raises.

        A check still running from an earlier round is not started again: it is down until
        it returns. Once stop() has been requested, nothing more is started or reported.
        """
        started: dict[str, _Run | None] = {}
        for name, check in self._checks.items():
            if self._stop.is_set():
                return {}
            previous = self._runs.get(name)
            with self._changed:
                hung = previous is not None and not previous.finished
            started[name] = None if hung else self._start(name, check)
        deadline = time.monotonic() + self._deadline_s
        results: dict[str, bool] = {}
        for name, run in started.items():
            if run is None:
                up, reason = False, ": its previous check has not returned yet"
            else:
                finished = self._wait(run, deadline)
                if self._stop.is_set():
                    break
                if not finished:
                    up, reason = False, f": no answer within {self._deadline_s:g} s"
                elif run.error is not None:
                    up, reason = False, f": {run.error!r}"
                else:
                    up, reason = run.up, ""
            self._log_change(name, up, reason)
            try:
                self._report(name, up)
            except Exception:
                log.exception("could not report the state of dependency %s", name)
            results[name] = up
        return results

    def _start(self, name: str, check: Callable[[], bool]) -> _Run:
        run = self._runs[name] = _Run()

        def target() -> None:
            up, error = False, None
            try:
                up = bool(check())
            except Exception as exc:
                error = exc
            with self._changed:
                run.up, run.error, run.finished = up, error, True
                self._changed.notify_all()

        threading.Thread(target=target, name=f"dependency-check-{name}", daemon=True).start()
        return run

    def _wait(self, run: _Run, deadline: float) -> bool:
        """Whether the run finished by the deadline; returns early once stop() is called."""
        with self._changed:
            self._changed.wait_for(
                lambda: run.finished or self._stop.is_set(),
                timeout=max(0.0, deadline - time.monotonic()),
            )
            return run.finished

    def _log_change(self, name: str, up: bool, reason: str) -> None:
        previous = self._last.get(name)
        self._last[name] = up
        if not up and previous is not False:
            log.warning("dependency %s is down%s", name, reason)
        elif up and previous is False:
            log.info("dependency %s is up again", name)

    def start(self) -> None:
        """Check at once, then every interval_s seconds, in a daemon thread (only one)."""
        if self._thread is not None and self._thread.is_alive():
            return

        def run() -> None:
            self.check_once()
            while not self._stop.wait(self._interval_s):
                self.check_once()

        self._thread = threading.Thread(target=run, name="dependency-probe", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread without waiting for a check under way; that one ends on its own."""
        self._stop.set()
        with self._changed:
            self._changed.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=_JOIN_TIMEOUT_S)
            if self._thread.is_alive():
                log.warning(
                    "dependency probe still busy after %g s; leaving it to end with the process",
                    _JOIN_TIMEOUT_S,
                )
