"""Keep the Ollama-backed models resident and report whether they are.

Ollama unloads a model when its keep_alive expires or when another client needs
the GPU. A cold embedder cannot load inside the 2 s query-embedding budget, so
every query would silently degrade to BM25 only. The keeper polls /api/ps,
reloads any model that has left memory, and drives /readyz with what it sees.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)

_JOIN_TIMEOUT_S = 2.0  # the thread is a daemon: one still busy after this ends with the process


def _with_tag(name: str) -> str:
    """Ollama's full name: an untagged model means its ":latest" tag.

    Only the last path segment can carry the tag; a registry host may have a port.
    """
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


@dataclass(frozen=True)
class WarmTarget:
    label: str
    model: str
    warm_up: Callable[[], None]


class ModelKeeper:
    def __init__(
        self,
        ollama_url: str,
        targets: Sequence[WarmTarget],
        *,
        interval_s: float = 15.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._ollama_url = ollama_url.rstrip("/")
        self._targets = tuple(targets)
        self._interval_s = interval_s
        self._owns_client = client is None  # stop() closes only a client created here
        self._client = client if client is not None else httpx.Client()
        self._lock = threading.Lock()
        self._ready = not self._targets
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def ready(self) -> bool:
        with self._lock:
            return self._ready

    def _set_ready(self, value: bool) -> bool:
        with self._lock:
            self._ready = value
        return value

    def _resident_models(self) -> set[str] | None:
        """The models Ollama holds in memory, or None if Ollama could not be asked."""
        try:
            response = self._client.get(f"{self._ollama_url}/api/ps", timeout=2.0)
            response.raise_for_status()
            entries = response.json()["models"] or []
            return {
                _with_tag(name)
                for entry in entries
                for name in (entry.get("name"), entry.get("model"))
                if name
            }
        except Exception as exc:
            log.warning("could not list the models resident in Ollama: %r", exc)
            return None

    def check_once(self) -> bool:
        """Reload every target that is not resident; ready means all of them are.

        Never raises: a failed /api/ps call or warm-up means not ready. Once stop()
        has been requested, the remaining warm-ups are skipped.
        """
        if not self._targets:
            return self._set_ready(True)
        resident = self._resident_models()
        if resident is None:
            return self._set_ready(False)
        missing = [target for target in self._targets if _with_tag(target.model) not in resident]
        if not missing:
            return self._set_ready(True)
        self._set_ready(False)
        for target in missing:
            if self._stop.is_set():
                return False  # shutting down: do not start loading another model
            log.info("%s model %s is not resident; reloading it", target.label, target.model)
            try:
                target.warm_up()
            except Exception as exc:
                log.warning("warm-up of %s (%s) failed: %r", target.label, target.model, exc)
        resident = self._resident_models()
        if resident is None:
            return self._set_ready(False)
        return self._set_ready(all(_with_tag(t.model) in resident for t in self._targets))

    def start(self) -> None:
        """Check at once, then every interval_s seconds, in a daemon thread (only one)."""
        if self._thread is not None and self._thread.is_alive():
            return

        def run() -> None:
            self.check_once()
            while not self._stop.wait(self._interval_s):
                self.check_once()

        self._thread = threading.Thread(target=run, name="model-keeper", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the thread, then close the HTTP client if this keeper created it.

        A warm-up already under way cannot be interrupted. If the thread outlives the
        join, the client stays open for it: the thread is a daemon and the process is
        exiting. The last readiness verdict is kept.
        """
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_JOIN_TIMEOUT_S)
            if self._thread.is_alive():
                log.warning(
                    "model keeper still busy after %g s; leaving it to end with the process",
                    _JOIN_TIMEOUT_S,
                )
                return
        if self._owns_client:
            self._client.close()
