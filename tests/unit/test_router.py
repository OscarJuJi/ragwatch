import logging

import pytest

from ragwatch.generation.limits import CircuitBreaker, QuotaGuard, TokenBucket
from ragwatch.generation.pricing import Price
from ragwatch.generation.providers.base import GenerationLimits, ProviderError, TextDelta
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.generation.router import (
    AllProvidersFailed,
    ProviderRouter,
    ProviderSlot,
    Reset,
    RoutedResult,
)

LIMITS = GenerationLimits(max_tokens=100, ttft_s=5.0, total_s=10.0)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_router(*providers, failover=True, sleeps=None):
    slots = {
        p.name: ProviderSlot(p, CircuitBreaker(failure_threshold=2), Price()) for p in providers
    }
    sleep = sleeps.append if sleeps is not None else (lambda seconds: None)
    return ProviderRouter(slots, primary=providers[0].name, failover=failover, sleep=sleep)


def run(router, preferred=None):
    events = list(router.generate("sys", "user", LIMITS, preferred=preferred))
    return events, "".join(e.text for e in events if isinstance(e, TextDelta))


def down():
    return ProviderError("unavailable", "down")


def test_the_primary_answers():
    events, _ = run(make_router(FakeProvider("ollama"), FakeProvider("nim")))
    routed = events[-1]
    assert isinstance(routed, RoutedResult)
    assert routed.result.provider == "ollama" and routed.failovers == 0
    assert [a.outcome for a in routed.attempts] == ["ok"]


def test_fails_over_before_any_text_without_a_reset():
    router = make_router(
        FakeProvider("ollama", errors=[down()]), FakeProvider("nim", reply="Backup [1].")
    )
    events, text = run(router)
    assert events[-1].result.provider == "nim" and events[-1].failovers == 1
    assert text == "Backup [1]." and not any(isinstance(e, Reset) for e in events)
    assert [(a.provider, a.outcome, a.error_type) for a in events[-1].attempts] == [
        ("ollama", "error", "unavailable"),
        ("nim", "ok", None),
    ]


def test_a_mid_stream_failure_emits_a_reset():
    primary = FakeProvider(
        "ollama", errors=[ProviderError("timeout", "stalled")], fail_after_deltas=2
    )
    events, _ = run(make_router(primary, FakeProvider("nim", reply="Second [1].")))
    assert [type(e).__name__ for e in events] == [
        "TextDelta",
        "TextDelta",
        "Reset",
        "TextDelta",
        "TextDelta",
        "RoutedResult",
    ]
    assert events[-1].result.text == "Second [1]."


def test_rate_limit_is_retried_once_after_retry_after():
    sleeps = []
    nim = FakeProvider("nim", errors=[ProviderError("rate_limit", "slow down", retry_after_s=0.5)])
    events, _ = run(make_router(nim, FakeProvider("ollama"), sleeps=sleeps))
    assert sleeps == [0.5] and nim.calls == 2
    assert events[-1].result.provider == "nim" and events[-1].failovers == 0


def test_a_long_retry_after_fails_over_instead_of_waiting():
    sleeps = []
    nim = FakeProvider("nim", errors=[ProviderError("rate_limit", "slow down", retry_after_s=60)])
    events, _ = run(make_router(nim, FakeProvider("ollama"), sleeps=sleeps))
    assert sleeps == [] and events[-1].result.provider == "ollama"


def test_an_open_circuit_skips_the_provider():
    primary = FakeProvider("ollama", errors=[down(), down()])
    router = make_router(primary, FakeProvider("nim"))
    run(router)
    run(router)  # the second consecutive failure opens the breaker (threshold 2)
    events, _ = run(router)
    assert primary.calls == 2
    assert events[-1].attempts[0].error_type == "circuit_open"
    assert router.available() == ["nim"]


def test_an_open_circuit_skips_before_touching_the_limiter():
    sleeps = []
    limiter = TokenBucket(60, burst=1, sleep=sleeps.append)  # one token per second
    limiter.acquire(5)  # spend the only token so the bucket is saturated
    breaker = CircuitBreaker(failure_threshold=2)
    breaker.record_failure()
    breaker.record_failure()  # two consecutive failures trip the breaker open
    nim = FakeProvider("nim")
    slots = {
        "nim": ProviderSlot(nim, breaker, Price(), limiter=limiter),
        "ollama": ProviderSlot(FakeProvider("ollama"), CircuitBreaker(), Price()),
    }
    router = ProviderRouter(slots, primary="nim")
    events, _ = run(router)
    assert nim.calls == 0 and sleeps == []
    assert events[-1].attempts[0].error_type == "circuit_open"
    assert events[-1].result.provider == "ollama"


def test_a_limiter_timeout_releases_the_half_open_probe_for_a_fresh_one():
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=30, clock=clock)
    breaker.record_failure()  # a single failure opens the breaker (threshold 1)
    clock.advance(30)  # the cooldown elapses: the next allow() grants a HALF_OPEN probe
    limiter = TokenBucket(1, burst=1, sleep=lambda seconds: None)  # one request per minute
    limiter.acquire(5)  # spend the only token so the very next acquire times out
    nim = FakeProvider("nim")
    slots = {
        "nim": ProviderSlot(nim, breaker, Price(), limiter=limiter),
        "ollama": ProviderSlot(FakeProvider("ollama"), CircuitBreaker(), Price()),
    }
    router = ProviderRouter(slots, primary="nim", limiter_timeout_s=1.0)

    events, _ = run(router)
    assert nim.calls == 0 and breaker.state == "half_open"
    assert events[-1].attempts[0].error_type == "rate_limit"
    assert events[-1].result.provider == "ollama"

    # No time has passed since: if the router had left the first probe marked
    # in-flight instead of releasing it, this allow() would find it still
    # outstanding and deny it (circuit_open) rather than granting a fresh one.
    events, _ = run(router)
    assert nim.calls == 0 and breaker.state == "half_open"
    assert events[-1].attempts[0].error_type == "rate_limit"
    assert events[-1].result.provider == "ollama"


def test_an_exhausted_quota_skips_the_provider():
    nim = FakeProvider("nim")
    slots = {
        "nim": ProviderSlot(nim, CircuitBreaker(), Price(), quota=QuotaGuard(daily_requests=0)),
        "ollama": ProviderSlot(FakeProvider("ollama"), CircuitBreaker(), Price()),
    }
    events, _ = run(ProviderRouter(slots, primary="nim"))
    assert nim.calls == 0 and events[-1].attempts[0].error_type == "quota"
    assert events[-1].result.provider == "ollama"


def test_a_saturated_rate_limiter_skips_the_provider():
    limiter = TokenBucket(1, burst=1, sleep=lambda seconds: None)  # one request per minute
    slots = {
        "nim": ProviderSlot(FakeProvider("nim"), CircuitBreaker(), Price(), limiter=limiter),
        "ollama": ProviderSlot(FakeProvider("ollama"), CircuitBreaker(), Price()),
    }
    router = ProviderRouter(slots, primary="nim", limiter_timeout_s=1.0)
    assert run(router)[0][-1].result.provider == "nim"
    events, _ = run(router)
    assert events[-1].attempts[0].error_type == "rate_limit"
    assert events[-1].result.provider == "ollama"


def test_an_unexpected_exception_fails_over_and_counts_as_a_failure():
    broken = FakeProvider("ollama", errors=[RuntimeError("unexpected payload shape")])
    slots = {
        "ollama": ProviderSlot(broken, CircuitBreaker(failure_threshold=1), Price()),
        "nim": ProviderSlot(FakeProvider("nim", reply="Backup [1]."), CircuitBreaker(), Price()),
    }
    events, text = run(ProviderRouter(slots, primary="ollama"))
    assert events[-1].result.provider == "nim" and text == "Backup [1]."
    assert [(a.provider, a.outcome, a.error_type) for a in events[-1].attempts] == [
        ("ollama", "error", "server"),
        ("nim", "ok", None),
    ]
    assert slots["ollama"].breaker.state == CircuitBreaker.OPEN  # threshold 1: one failure


def test_an_unexpected_exception_mid_stream_emits_a_reset():
    primary = FakeProvider("ollama", errors=[RuntimeError("bad chunk")], fail_after_deltas=1)
    events, _ = run(make_router(primary, FakeProvider("nim", reply="Second [1].")))
    assert [type(e).__name__ for e in events] == [
        "TextDelta",
        "Reset",
        "TextDelta",
        "TextDelta",
        "RoutedResult",
    ]


class BrokenPrice(Price):
    def cost(self, usage):
        raise RuntimeError("pricing bookkeeping bug")


class BrokenQuota(QuotaGuard):
    def add_cost(self, usd):
        raise RuntimeError("quota bookkeeping bug")


@pytest.mark.parametrize("broken", ["price", "quota"])
def test_a_bookkeeping_error_after_a_complete_answer_neither_fails_over_nor_counts(broken, caplog):
    first = FakeProvider("ollama", reply="First [1].")
    second = FakeProvider("nim", reply="Second [1].")
    breaker = CircuitBreaker(failure_threshold=1)  # one recorded failure would open it
    slots = {
        "ollama": ProviderSlot(
            first,
            breaker,
            BrokenPrice() if broken == "price" else Price(),
            quota=BrokenQuota() if broken == "quota" else None,
        ),
        "nim": ProviderSlot(second, CircuitBreaker(), Price()),
    }
    events, text = run(ProviderRouter(slots, primary="ollama"))
    assert text == "First [1]." and not any(isinstance(e, Reset) for e in events)
    assert events[-1].result.provider == "ollama" and second.calls == 0
    assert [(a.provider, a.outcome) for a in events[-1].attempts] == [("ollama", "ok")]
    assert breaker.state == CircuitBreaker.CLOSED
    (error,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert "bookkeeping bug" in str(error.exc_info[1])


def test_a_client_disconnect_is_not_treated_as_a_provider_failure():
    breaker = CircuitBreaker(failure_threshold=1)
    slots = {"ollama": ProviderSlot(FakeProvider("ollama"), breaker, Price())}
    stream = ProviderRouter(slots, primary="ollama").generate("sys", "user", LIMITS)
    assert isinstance(next(stream), TextDelta)
    stream.close()  # GeneratorExit must propagate, not fail over or count as a failure
    assert breaker.state == CircuitBreaker.CLOSED


def test_all_providers_failing_raises_with_the_attempts():
    router = make_router(
        FakeProvider("ollama", errors=[down()]), FakeProvider("nim", errors=[down()])
    )
    with pytest.raises(AllProvidersFailed) as info:
        run(router)
    assert [a.provider for a in info.value.attempts] == ["ollama", "nim"]


def test_preferred_provider_and_disabled_failover():
    router = make_router(FakeProvider("ollama"), FakeProvider("nim"))
    assert run(router, preferred="nim")[0][-1].result.provider == "nim"
    assert router.order("unknown") == ["ollama", "nim"]
    assert make_router(FakeProvider("ollama"), FakeProvider("nim"), failover=False).order() == [
        "ollama"
    ]


def test_cost_uses_the_slot_price():
    provider = FakeProvider("nim", input_tokens=1_000_000)  # the default reply has 5 words
    slots = {"nim": ProviderSlot(provider, CircuitBreaker(), Price(2.0, 10.0))}
    events, _ = run(ProviderRouter(slots, primary="nim"))
    assert events[-1].cost_usd == pytest.approx(2.0 + 5 * 10.0 / 1_000_000)


def test_a_provider_whose_cooldown_expired_is_available_again():
    """Past the cooldown the next request gets the half-open probe, so readiness counts the
    provider, while no request has come yet to move the breaker out of OPEN."""
    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=30, clock=clock)
    slots = {
        "ollama": ProviderSlot(FakeProvider("ollama"), breaker, Price()),
        "nim": ProviderSlot(FakeProvider("nim"), CircuitBreaker(), Price()),
    }
    router = ProviderRouter(slots, primary="ollama")
    breaker.record_failure()
    assert router.available() == ["nim"]
    clock.advance(30)
    assert router.available() == ["ollama", "nim"]
    assert breaker.state == CircuitBreaker.OPEN  # available() granted no probe
    events, _ = run(router)
    assert events[-1].result.provider == "ollama" and breaker.state == CircuitBreaker.CLOSED
