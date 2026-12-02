from datetime import date
from pathlib import Path

import pytest

from ragwatch.generation.limits import CircuitBreaker, QuotaGuard, RateLimitTimeout, TokenBucket
from ragwatch.generation.pricing import Price, load_pricing, price_for
from ragwatch.generation.providers.base import Usage


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_token_bucket_allows_a_burst_then_paces():
    clock, sleeps = FakeClock(), []
    bucket = TokenBucket(60, burst=2, clock=clock, sleep=sleeps.append)  # one token per second
    assert bucket.acquire(5) == 0.0 and bucket.acquire(5) == 0.0
    assert bucket.acquire(5) == pytest.approx(1.0) and sleeps == [pytest.approx(1.0)]
    with pytest.raises(RateLimitTimeout):
        bucket.acquire(0.5)  # the next token is 2 s away
    clock.advance(10)
    assert bucket.acquire(5) == 0.0


def test_circuit_breaker_opens_half_opens_and_closes():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, reset_timeout_s=30, clock=clock)
    breaker.record_failure()
    assert breaker.allow() and breaker.state == "closed"
    breaker.record_failure()
    assert breaker.state == "open" and not breaker.allow()
    clock.advance(30)
    assert breaker.allow() and breaker.state == "half_open"
    assert not breaker.allow()  # a single probe at a time
    breaker.record_failure()
    assert breaker.state == "open" and not breaker.allow()
    clock.advance(30)
    assert breaker.allow()
    breaker.record_success()
    assert breaker.state == "closed" and breaker.allow()


def test_success_resets_the_consecutive_failure_count():
    breaker = CircuitBreaker(failure_threshold=2, clock=FakeClock())
    breaker.record_failure()
    breaker.record_success()
    breaker.record_failure()
    assert breaker.state == "closed"


def test_an_abandoned_half_open_probe_expires_and_is_replaced():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=30, clock=clock)
    breaker.record_failure()
    assert breaker.state == "open"
    clock.advance(30)
    assert breaker.allow() and breaker.state == "half_open"
    # The caller never reports an outcome (e.g. an SSE client disconnect closes
    # the generator with GeneratorExit before record_success/record_failure runs).
    assert not breaker.allow()
    clock.advance(30)
    assert breaker.allow()


def test_release_cancels_an_unused_half_open_probe():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=30, clock=clock)
    breaker.record_failure()
    clock.advance(30)
    assert breaker.allow() and breaker.state == "half_open"
    breaker.release()
    assert breaker.allow() and breaker.state == "half_open"


def test_record_success_while_open_does_not_close_or_reset_the_cooldown():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, reset_timeout_s=30, clock=clock)
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state == "open"
    breaker.record_success()  # a straggling request that started before the trip
    assert breaker.state == "open" and not breaker.allow()
    clock.advance(30)
    assert breaker.allow()


def test_quota_guard_counts_requests_and_cost_per_utc_day():
    day = [date(2026, 9, 27)]
    guard = QuotaGuard(daily_requests=2, daily_cost_usd=1.0, today=lambda: day[0])
    guard.record_request()
    guard.record_request()
    assert not guard.has_capacity() and guard.remaining_requests == 0
    day[0] = date(2026, 9, 28)
    assert guard.has_capacity() and guard.remaining_requests == 2
    guard.add_cost(0.6)
    assert guard.remaining_cost_usd == pytest.approx(0.4)
    guard.add_cost(0.5)
    assert not guard.has_capacity() and guard.remaining_cost_usd == 0
    day[0] = date(2026, 9, 29)
    assert guard.remaining_cost_usd == 1.0


def test_unlimited_quota():
    guard = QuotaGuard()
    guard.record_request()
    assert guard.has_capacity() and guard.remaining_requests is None
    assert guard.remaining_cost_usd is None


def test_prices_and_costs(tmp_path):
    path = tmp_path / "pricing.yaml"
    path.write_text('"nim/paid-model": {input: 2.0, output: 10.0}\n', encoding="utf-8")
    pricing = load_pricing(path)
    assert price_for(pricing, "nim", "paid-model").cost(Usage(1_000_000, 100_000)) == pytest.approx(
        3.0
    )
    assert price_for(pricing, "ollama", "unknown") == Price()


def test_repository_defaults_are_free():
    pricing = load_pricing(Path(__file__).parents[2] / "config" / "pricing.yaml")
    assert price_for(pricing, "ollama", "qwen3:8b") == Price()
    assert price_for(pricing, "nim", "nvidia/nemotron-3-super-120b-a12b") == Price()


def test_effective_state_reads_an_expired_open_circuit_as_half_open_without_granting_a_probe():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=30, clock=clock)
    assert breaker.effective_state == "closed"
    breaker.record_failure()
    clock.advance(29)
    assert breaker.effective_state == "open"
    clock.advance(1)  # the cooldown is over: the next request would get the probe
    assert breaker.effective_state == "half_open" and breaker.state == "open"  # nothing granted
    assert breaker.allow() and not breaker.allow()  # still exactly one probe
    assert breaker.effective_state == breaker.state == "half_open"
