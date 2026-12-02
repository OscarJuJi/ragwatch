"""Streaming generation through an OpenAI-compatible chat completions endpoint."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ragwatch.generation.providers.base import (
    Completed,
    GenerationLimits,
    GenerationResult,
    Provider,
    ProviderError,
    StreamEvent,
    TextDelta,
    Usage,
    classify_status,
)


def parse_retry_after(value: str | None) -> float | None:
    """Retry-After is either delta-seconds or an HTTP date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


class OpenAICompatibleProvider(Provider):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        *,
        temperature: float = 0.2,
        extra_request_fields: dict[str, Any] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.temperature = temperature
        self._extra_request_fields = extra_request_fields or {}
        self._client = client or httpx.Client()

    def stream(self, system: str, user: str, limits: GenerationLimits) -> Iterator[StreamEvent]:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": limits.max_tokens,
            "temperature": self.temperature,
            **self._extra_request_fields,
        }
        headers = {"Authorization": f"Bearer {self._api_key}", "Accept": "text/event-stream"}
        started = time.perf_counter()
        first_token: float | None = None
        parts: list[str] = []
        usage = Usage()
        finish_reason: str | None = None
        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=body,
                headers=headers,
                timeout=httpx.Timeout(limits.ttft_s, connect=5.0),
            ) as response:
                if response.status_code != 200:
                    detail = response.read().decode("utf-8", "replace")[:300]
                    raise ProviderError(
                        classify_status(response.status_code),
                        f"HTTP {response.status_code}: {detail}",
                        retry_after_s=parse_retry_after(response.headers.get("retry-after")),
                        status_code=response.status_code,
                    )
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:") :].strip()
                    if payload == "[DONE]":
                        break
                    data = json.loads(payload)
                    if data.get("usage"):
                        usage = Usage(
                            int(data["usage"].get("prompt_tokens") or 0),
                            int(data["usage"].get("completion_tokens") or 0),
                        )
                    for choice in data.get("choices") or []:
                        # reasoning_content, if any, is not part of the answer and is not streamed
                        content = (choice.get("delta") or {}).get("content") or ""
                        if content:
                            if first_token is None:
                                first_token = time.perf_counter() - started
                            parts.append(content)
                            yield TextDelta(content)
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                    if time.perf_counter() - started > limits.total_s:
                        raise ProviderError(
                            "timeout", f"generation exceeded {limits.total_s:.0f} s"
                        )
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout", repr(exc)) from exc
        except httpx.TransportError as exc:
            raise ProviderError("unavailable", repr(exc)) from exc
        except json.JSONDecodeError as exc:
            raise ProviderError("server", f"invalid stream line: {exc}") from exc
        if finish_reason is None:
            raise ProviderError("server", "stream ended without a finish reason")
        yield Completed(
            GenerationResult(
                provider=self.name,
                model=self.model,
                text="".join(parts),
                usage=usage,
                finish_reason=finish_reason,
                ttft_s=first_token,
                duration_s=time.perf_counter() - started,
            )
        )


class OmniRouteProvider(OpenAICompatibleProvider):
    name = "omniroute"
