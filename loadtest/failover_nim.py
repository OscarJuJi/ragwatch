"""OpenAI-compatible outage fixture. Restart it to reset the first-request 429."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count
from os import environ

ANSWER = "The GDPR gives people the right to withdraw consent at any time [1]."
AUTHORIZATION = "Bearer fixture-local"
MODEL = environ.get("FIXTURE_MODEL", "fixture-nim")
REQUIRE_MODEL_AUTH = environ.get("FIXTURE_REQUIRE_MODEL_AUTH") == "1"
MODELS = json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode()
STREAM_EVENTS = (
    {"choices": [{"index": 0, "delta": {"content": ANSWER}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 14, "total_tokens": 24}},
)
STREAM = (
    "".join(f"data: {json.dumps(event)}\n\n" for event in STREAM_EVENTS) + "data: [DONE]\n\n"
).encode()


class Handler(BaseHTTPRequestHandler):
    attempts = count(1)

    def log_message(self, _format: str, *_args: object) -> None:
        # The fixture only logs completion attempt numbers and response statuses.
        pass

    def reply(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/json",
        *,
        retry: bool = False,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if retry:
                self.send_header("Retry-After", "1")
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError:
            return  # The drill can cancel a request while its response is in flight.

    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.reply(404, b'{"error":"not found"}')
        elif REQUIRE_MODEL_AUTH and self.headers.get("Authorization") != AUTHORIZATION:
            self.reply(401, b'{"error":"invalid fixture credential"}')
        else:
            self.reply(200, MODELS)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.reply(404, b'{"error":"not found"}')
            return
        if self.headers.get("Authorization") != AUTHORIZATION:
            self.reply(401, b'{"error":"invalid fixture credential"}')
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 0 < length <= 1_048_576:
            self.reply(400, b'{"error":"invalid request length"}')
            return
        payload = self.rfile.read(length)
        if len(payload) != length:
            self.reply(400, b'{"error":"invalid request length"}')
            return
        try:
            body = json.loads(payload)
        except ValueError:
            body = None
        if (
            not isinstance(body, dict)
            or body.get("model") != MODEL
            or body.get("stream") is not True
            or body.get("stream_options") != {"include_usage": True}
        ):
            self.reply(400, b'{"error":"expected fixture model and streaming usage"}')
            return

        attempt = next(self.attempts)
        if attempt == 1:
            print(f"attempt={attempt} status=429", flush=True)
            self.reply(429, b'{"error":{"message":"fixture rate limited"}}', retry=True)
        else:
            print(f"attempt={attempt} status=200", flush=True)
            self.reply(200, STREAM, "text/event-stream")


if __name__ == "__main__":
    with ThreadingHTTPServer(("0.0.0.0", 8080), Handler) as server:
        server.serve_forever()
