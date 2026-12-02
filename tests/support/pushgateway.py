"""A handler for prometheus_client's push functions that records each push instead of sending it."""

from __future__ import annotations

from dataclasses import dataclass

from prometheus_client.parser import text_string_to_metric_families

Labels = tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PushRequest:
    url: str
    method: str
    timeout: float | None
    headers: list[tuple[str, str]]
    data: bytes

    def samples(self) -> dict[tuple[str, Labels], float]:
        """Every sample of the payload, keyed by its name and its labels in name order."""
        return {
            (sample.name, tuple(sorted(sample.labels.items()))): sample.value
            for family in text_string_to_metric_families(self.data.decode("utf-8"))
            for sample in family.samples
        }

    def names(self) -> set[str]:
        return {name for name, _ in self.samples()}


class RecordingGateway:
    """Records the pushes it is handed; with `error`, every push raises it instead."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.attempts = 0
        self.requests: list[PushRequest] = []

    def __call__(self, url, method, timeout, headers, data):
        def send() -> None:
            self.attempts += 1
            if self.error is not None:
                raise self.error
            self.requests.append(PushRequest(url, method, timeout, list(headers), data))

        return send

    def by_url(self) -> dict[str, PushRequest]:
        return {request.url: request for request in self.requests}
