"""Client-side guards: token-bucket rate limiting, circuit breaking and daily quotas."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from datetime import UTC, date, datetime


class RateLimitTimeout(Exception):
    """Waiting for a token would exceed the caller's deadline."""


class TokenBucket:
    def __init__(
        self,
        rate_per_minute: float,
        *,
        burst: int = 5,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be positive")
        self._rate = rate_per_minute / 60.0
        self._capacity = float(burst)
        self._tokens = float(burst)
        self._clock = clock
        self._sleep = sleep
        self._updated = clock()
        self._lock = threading.Lock()

    def acquire(self, timeout_s: float) -> float:
        """Take one token, sleeping when needed. Returns the seconds waited."""
        with self._lock:
            now = self._clock()
            self._tokens = min(self._capacity, self._tokens + (now - self._updated) * self._rate)
            self._updated = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return 0.0
            wait = (1.0 - self._tokens) / self._rate
            if wait > timeout_s:
                raise RateLimitTimeout(f"next token in {wait:.1f} s exceeds {timeout_s:.1f} s")
            self._tokens -= 1.0  # reserve the token; later callers queue behind it
        self._sleep(wait)
        return wait


class CircuitBreaker:
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(
        self,
        failure_threshold: int = 5,
        reset_timeout_s: float = 30.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._threshold = failure_threshold
        self._reset_timeout_s = reset_timeout_s
        self._clock = clock
        self._state = self.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False
        self._probe_started_at = 0.0
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def effective_state(self) -> str:
        """The state the next request would meet, read without changing anything.

        OPEN only moves to HALF_OPEN when allow() is called, so a breaker that no request
        reaches (a secondary provider while the primary serves) would read OPEN forever.
        Past its cooldown it reads HALF_OPEN here, as the next allow() would make it, and
        no probe is granted.
        """
        with self._lock:
            if (
                self._state == self.OPEN
                and self._clock() - self._opened_at >= self._reset_timeout_s
            ):
                return self.HALF_OPEN
            return self._state

    def allow(self) -> bool:
        with self._lock:
            if self._state == self.CLOSED:
                return True
            if self._state == self.OPEN:
                if self._clock() - self._opened_at < self._reset_timeout_s:
                    return False
                self._state = self.HALF_OPEN
                self._probe_in_flight = False
            if self._probe_in_flight:
                # A granted probe that never reported an outcome (the caller was
                # cancelled, e.g. an SSE client disconnect closing the generator
                # with GeneratorExit) would otherwise wedge the breaker in
                # HALF_OPEN forever. Treat one older than reset_timeout_s as
                # abandoned and grant a fresh probe.
                if self._clock() - self._probe_started_at < self._reset_timeout_s:
                    return False
            self._probe_in_flight = True
            self._probe_started_at = self._clock()
            return True

    def record_success(self) -> None:
        with self._lock:
            if self._state == self.OPEN:
                # A straggling request that started before the breaker tripped;
                # it does not get to close the breaker or reset the cooldown.
                return
            self._state = self.CLOSED
            self._failures = 0
            self._probe_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            self._probe_in_flight = False
            if self._state == self.HALF_OPEN:
                self._state = self.OPEN
                self._opened_at = self._clock()
                return
            self._failures += 1
            if self._failures >= self._threshold:
                self._state = self.OPEN
                self._opened_at = self._clock()

    def release(self) -> None:
        """Give back a granted HALF_OPEN probe without recording success or failure.

        For a caller that was granted the probe by `allow()` but decided not to use
        it after all (e.g. a downstream check failed first), so the probe is not
        wasted waiting out the abandoned-probe fallback in `allow`. A no-op in
        CLOSED or OPEN, where there is no in-flight probe to give back.
        """
        with self._lock:
            if self._state != self.HALF_OPEN:
                return
            self._probe_in_flight = False
            self._probe_started_at = 0.0


class QuotaGuard:
    """Daily request and cost caps that reset at the UTC day boundary."""

    def __init__(
        self,
        daily_requests: int | None = None,
        daily_cost_usd: float | None = None,
        *,
        today: Callable[[], date] = lambda: datetime.now(UTC).date(),
    ) -> None:
        self._daily_requests = daily_requests
        self._daily_cost_usd = daily_cost_usd
        self._today = today
        self._day = today()
        self._requests = 0
        self._cost = 0.0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        current = self._today()
        if current != self._day:
            self._day, self._requests, self._cost = current, 0, 0.0

    def has_capacity(self) -> bool:
        with self._lock:
            self._roll()
            if self._daily_requests is not None and self._requests >= self._daily_requests:
                return False
            return self._daily_cost_usd is None or self._cost < self._daily_cost_usd

    def record_request(self) -> None:
        with self._lock:
            self._roll()
            self._requests += 1

    def add_cost(self, usd: float) -> None:
        with self._lock:
            self._roll()
            self._cost += usd

    @property
    def remaining_requests(self) -> int | None:
        with self._lock:
            self._roll()
            if self._daily_requests is None:
                return None
            return max(0, self._daily_requests - self._requests)

    @property
    def remaining_cost_usd(self) -> float | None:
        with self._lock:
            self._roll()
            if self._daily_cost_usd is None:
                return None
            return max(0.0, self._daily_cost_usd - self._cost)
