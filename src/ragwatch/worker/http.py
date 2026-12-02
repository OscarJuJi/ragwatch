"""The worker's HTTP endpoints (design §3, §7.1): /healthz, /readyz and /metrics.

They are served on a thread of their own, so a slow job never makes the worker look dead to its
healthcheck or to Prometheus. Anything else is a 404. /readyz asks the database, as the API's
readiness check does; /metrics is OpenMetrics when the scraper asks for it (Prometheus does),
else the classic text format.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

log = logging.getLogger(__name__)

# How often the serving loop looks for a shutdown request: the longest stop() waits.
POLL_INTERVAL_S = 0.1
# The Server header: the stdlib's default names the Python version, which is not for outsiders.
SERVER_NAME = "ragwatch-worker"

RenderMetrics = Callable[[str | None], tuple[bytes, str]]
Ready = Callable[[], bool]


def _handler_class(render_metrics: RenderMetrics, ready: Ready) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = SERVER_NAME
        sys_version = ""

        def do_GET(self) -> None:
            route = self.path.partition("?")[0]
            if route == "/healthz":
                self._json(200, {"status": "ok"})
            elif route == "/readyz":
                database = self._database_ready()
                status = "ready" if database else "not_ready"
                self._json(200 if database else 503, {"status": status, "database": database})
            elif route == "/metrics":
                self._metrics()
            else:
                self._json(404, {"detail": "not found"})

        def _database_ready(self) -> bool:
            try:
                return bool(ready())
            except Exception as exc:
                log.warning("the readiness check raised %s", type(exc).__name__)
                return False

        def _metrics(self) -> None:
            try:
                body, content_type = render_metrics(self.headers.get("Accept"))
            except Exception:
                log.exception("could not render the metrics")
                self._send(500, b"", "text/plain; charset=utf-8")
                return
            self._send(200, body, content_type)

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            # Probed and scraped every few seconds: a line each would bury the service's own.
            log.debug(format, *args)

    return Handler


class WorkerHttpServer:
    """Binds `host:port` when built (port 0 takes a free one; `port` says which) and serves from
    `start()` until `stop()`."""

    def __init__(
        self, host: str, port: int, *, render_metrics: RenderMetrics, ready: Ready
    ) -> None:
        self._server = ThreadingHTTPServer((host, port), _handler_class(render_metrics, ready))
        self._thread: threading.Thread | None = None
        self._closed = False

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    def start(self) -> None:
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": POLL_INTERVAL_S},
                name="worker-http",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop serving within POLL_INTERVAL_S and release the port. Safe to call again, and
        without start()."""
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join()
        self._server.server_close()
