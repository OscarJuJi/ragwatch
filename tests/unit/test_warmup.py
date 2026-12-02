import logging
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

import ragwatch.warmup as warmup_module
from ragwatch.warmup import ModelKeeper, WarmTarget

URL = "http://ollama:11434"
EMBED, LLM = "qwen3-embedding:0.6b", "qwen3:8b"


def ps(*models):
    """An /api/ps body; the first model lists only its `name`, the others only their `model`."""
    entries = [{"name" if i == 0 else "model": model} for i, model in enumerate(models)]
    return httpx.Response(200, json={"models": entries})


class FakeOllama:
    """Answers /api/ps with a scripted sequence of resident sets (the last one repeats)."""

    def __init__(self, *resident_sets):
        self._sets = list(resident_sets)
        self.requests: list[httpx.Request] = []
        self._changed = threading.Condition()

    def handler(self, request: httpx.Request) -> httpx.Response:
        with self._changed:
            self.requests.append(request)
            self._changed.notify_all()
        resident = self._sets.pop(0) if len(self._sets) > 1 else self._sets[0]
        return ps(*resident)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def wait_for_requests(self, count: int, timeout: float = 5.0) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: len(self.requests) >= count, timeout)


class Warmer:
    """A warm_up callable that counts its calls, can fail, and samples the keeper's readiness."""

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls = 0
        self.keeper: ModelKeeper | None = None
        self.ready_during: list[bool] = []

    def __call__(self) -> None:
        self.calls += 1
        if self.keeper is not None:
            self.ready_during.append(self.keeper.ready())
        if self.error is not None:
            raise self.error


def keeper_for(ollama, embed=None, llm=None, **kwargs):
    targets = [WarmTarget("embedder", EMBED, embed or Warmer())]
    if llm is not None:
        targets.append(WarmTarget("ollama", LLM, llm))
    return ModelKeeper(URL, targets, client=ollama.client(), **kwargs)


def own_clients(monkeypatch, ollama):
    """A keeper given no client creates its own; make those talk to `ollama` and record them."""
    created = []

    def make_client():
        created.append(ollama.client())
        return created[-1]

    monkeypatch.setattr(warmup_module, "httpx", SimpleNamespace(Client=make_client))
    return created


def test_resident_targets_are_ready_without_a_warm_up():
    ollama = FakeOllama([EMBED, LLM])
    embed, llm = Warmer(), Warmer()
    keeper = keeper_for(ollama, embed, llm)
    assert not keeper.ready()  # nothing has been checked yet
    assert keeper.check_once() is True and keeper.ready()
    assert embed.calls == llm.calls == 0
    (request,) = ollama.requests
    assert (request.method, str(request.url)) == ("GET", f"{URL}/api/ps")
    assert request.extensions["timeout"]["read"] == 2.0


def test_a_missing_model_is_warmed_up_and_ready_returns_once_it_is_resident():
    ollama = FakeOllama([EMBED, LLM], [LLM], [EMBED, LLM])
    embed, llm = Warmer(), Warmer()
    keeper = keeper_for(ollama, embed, llm)
    embed.keeper = keeper
    assert keeper.check_once()  # both resident
    assert keeper.check_once()  # the embedder left memory: warmed up, then seen again
    assert embed.calls == 1 and llm.calls == 0
    assert embed.ready_during == [False]  # not ready while the model was reloading
    assert keeper.ready() and len(ollama.requests) == 3


@pytest.mark.parametrize(
    ("configured", "reported", "resident"),
    [
        ("qwen3", "qwen3:latest", True),  # Ollama reports an untagged name with :latest
        ("qwen3:latest", "qwen3", True),
        ("127.0.0.1:5000/library/qwen3", "127.0.0.1:5000/library/qwen3:latest", True),
        ("qwen3:8b", "qwen3:8b", True),  # tagged names still match exactly
        ("qwen3:8b", "qwen3:latest", False),
        ("qwen3", "qwen3:8b", False),
    ],
)
def test_an_untagged_model_name_means_its_latest_tag(configured, reported, resident):
    ollama = FakeOllama([reported])
    warmer = Warmer()
    keeper = ModelKeeper(URL, [WarmTarget("ollama", configured, warmer)], client=ollama.client())
    assert keeper.check_once() is resident
    assert warmer.calls == (0 if resident else 1)


def test_a_failing_warm_up_is_logged_and_leaves_the_keeper_not_ready(caplog):
    ollama = FakeOllama([LLM])
    embed = Warmer(RuntimeError("model load failed"))
    keeper = keeper_for(ollama, embed, Warmer())
    assert keeper.check_once() is False and not keeper.ready()
    assert embed.calls == 1 and len(ollama.requests) == 2
    assert any(
        r.levelno == logging.WARNING and "model load failed" in r.getMessage()
        for r in caplog.records
    )


def test_an_unreachable_ollama_means_not_ready_without_raising(caplog):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    embed = Warmer()
    keeper = ModelKeeper(
        URL,
        [WarmTarget("embedder", EMBED, embed)],
        client=httpx.Client(transport=httpx.MockTransport(refuse)),
    )
    assert keeper.check_once() is False and not keeper.ready()
    assert embed.calls == 0
    assert any(r.levelno == logging.WARNING for r in caplog.records)


def test_a_closed_client_means_not_ready_without_raising(caplog):
    ollama = FakeOllama([EMBED])
    client = ollama.client()
    keeper = ModelKeeper(URL, [WarmTarget("embedder", EMBED, Warmer())], client=client)
    client.close()  # httpx raises RuntimeError, not an httpx.HTTPError
    assert keeper.check_once() is False and not keeper.ready()
    assert any(r.levelno == logging.WARNING and "closed" in r.getMessage() for r in caplog.records)


def test_without_targets_the_keeper_is_ready_and_never_calls_ollama():
    ollama = FakeOllama([])
    keeper = ModelKeeper(URL, [], client=ollama.client())
    assert keeper.ready() and keeper.check_once() is True
    assert ollama.requests == []


def test_start_checks_at_once_and_stop_does_not_wait_out_the_interval():
    ollama = FakeOllama([EMBED])
    keeper = keeper_for(ollama, interval_s=60.0)
    keeper.start()
    try:
        assert ollama.wait_for_requests(1)  # checked right away, not after the interval
    finally:
        keeper.stop()
    assert not any(t.name == "model-keeper" for t in threading.enumerate())
    assert keeper.ready() and len(ollama.requests) == 1


def test_the_thread_rechecks_every_interval_until_stopped():
    ollama = FakeOllama([EMBED])
    keeper = keeper_for(ollama, interval_s=0.01)
    keeper.start()
    try:
        assert ollama.wait_for_requests(3)
    finally:
        keeper.stop()
    checks = len(ollama.requests)
    time.sleep(0.05)  # five intervals
    assert len(ollama.requests) == checks


def test_a_second_start_does_not_start_a_second_thread():
    ollama = FakeOllama([EMBED])
    keeper = keeper_for(ollama, interval_s=60.0)
    keeper.start()
    keeper.start()
    try:
        assert ollama.wait_for_requests(1)
        assert len([t for t in threading.enumerate() if t.name == "model-keeper"]) == 1
    finally:
        keeper.stop()


def test_a_stop_during_a_warm_up_skips_the_remaining_warm_ups(monkeypatch, caplog):
    """Shutdown while an evicted model reloads: that load cannot be interrupted, so stop()
    gives up on the join and leaves the client to the thread, which starts nothing else."""
    monkeypatch.setattr(warmup_module, "_JOIN_TIMEOUT_S", 0.05)
    ollama = FakeOllama([])  # both models were evicted
    created = own_clients(monkeypatch, ollama)
    loading, loaded = threading.Event(), threading.Event()
    keeper_threads = []

    def slow_embedder_load():
        keeper_threads.append(threading.current_thread())
        loading.set()
        loaded.wait(5.0)

    llm = Warmer()
    keeper = ModelKeeper(
        URL, [WarmTarget("embedder", EMBED, slow_embedder_load), WarmTarget("ollama", LLM, llm)]
    )
    keeper.start()
    assert loading.wait(5.0)
    keeper.stop()  # returns after the join timeout: the embedder is still loading
    (client,) = created
    assert not client.is_closed  # the thread may still need it
    loaded.set()
    (thread,) = keeper_threads
    thread.join(5.0)
    assert not thread.is_alive()
    assert llm.calls == 0  # the second warm-up never started
    assert len(ollama.requests) == 1  # nor did the /api/ps call that follows the warm-ups
    assert not keeper.ready()
    assert any(r.levelno == logging.WARNING and "still" in r.getMessage() for r in caplog.records)


def test_stop_closes_the_client_the_keeper_created_but_not_an_injected_one(monkeypatch):
    ollama = FakeOllama([EMBED])
    created = own_clients(monkeypatch, ollama)
    started = ModelKeeper(URL, [WarmTarget("embedder", EMBED, Warmer())], interval_s=60.0)
    started.start()
    assert ollama.wait_for_requests(1)
    started.stop()  # the thread has ended, so nothing uses the client any more
    synced = ModelKeeper(URL, [WarmTarget("embedder", EMBED, Warmer())])
    assert synced.check_once()
    synced.stop()  # never started, as in services' sync mode: only closes the client
    assert [client.is_closed for client in created] == [True, True]
    assert started.ready() and synced.ready()  # warm_ready still reads the cached verdict

    injected = ollama.client()
    borrower = ModelKeeper(URL, [WarmTarget("embedder", EMBED, Warmer())], client=injected)
    assert borrower.check_once()
    borrower.stop()
    assert not injected.is_closed  # owned by the caller
