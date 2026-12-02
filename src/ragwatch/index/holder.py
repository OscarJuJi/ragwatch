"""Keep the active index version in memory and follow blue/green activations."""

from __future__ import annotations

import logging
import threading

from ragwatch.index.loaded import LoadedIndex, load_index
from ragwatch.index.store import IndexStore

log = logging.getLogger(__name__)


class NoActiveIndex(RuntimeError):
    """No index version is active yet."""


class IndexMismatch(RuntimeError):
    """The active index was embedded with a different model than the one serving queries."""


class IndexHolder:
    def __init__(
        self,
        store: IndexStore,
        *,
        embed_model: str,
        k1: float,
        b: float,
        poll_seconds: float = 30.0,
    ) -> None:
        self._store = store
        self._embed_model = embed_model
        self._k1 = k1
        self._b = b
        self._poll_seconds = poll_seconds
        self._current: LoadedIndex | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def refresh(self) -> LoadedIndex | None:
        active = self._store.active_version()
        with self._lock:
            current = self._current
        if active is None or (current is not None and current.version.version == active.version):
            return current
        if active.embed_model != self._embed_model:
            raise IndexMismatch(
                f"active index {active.version} was embedded with {active.embed_model!r}, "
                f"but queries are embedded with {self._embed_model!r}"
            )
        loaded = load_index(self._store, active, k1=self._k1, b=self._b)
        with self._lock:
            self._current = loaded
        log.info("serving index %s (%d chunks)", active.version, len(loaded.chunks))
        return loaded

    def current(self) -> LoadedIndex:
        with self._lock:
            current = self._current
        if current is None:
            raise NoActiveIndex("no active index; run `ragwatch index build --activate`")
        return current

    def ready(self) -> bool:
        with self._lock:
            return self._current is not None

    def start(self) -> None:
        def poll() -> None:
            while not self._stop.wait(self._poll_seconds):
                try:
                    self.refresh()
                except Exception:
                    log.exception("index refresh failed")

        self._thread = threading.Thread(target=poll, name="index-holder", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            # A daemon thread: one still refreshing after this ends with the process.
            self._thread.join(timeout=2.0)
