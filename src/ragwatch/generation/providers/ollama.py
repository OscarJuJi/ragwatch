"""Local generation through Ollama's native chat API."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator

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


class OllamaProvider(Provider):
    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        num_ctx: int = 6144,
        temperature: float = 0.1,
        keep_alive: str = "30m",
        client: httpx.Client | None = None,
        response_schema: dict[str, object] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.keep_alive = keep_alive
        self._client = client or httpx.Client()
        self.response_schema = response_schema

    def stream(self, system: str, user: str, limits: GenerationLimits) -> Iterator[StreamEvent]:
        body: dict[str, object] = {
            "model": self.model,
            "stream": True,
            "think": False,
            "keep_alive": self.keep_alive,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
                "num_predict": limits.max_tokens,
            },
        }
        if self.response_schema is not None:
            body["format"] = self.response_schema
        started = time.perf_counter()
        first_token: float | None = None
        parts: list[str] = []
        final: dict | None = None
        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=body,
                timeout=httpx.Timeout(limits.ttft_s, connect=5.0),
            ) as response:
                if response.status_code != 200:
                    detail = response.read().decode("utf-8", "replace")[:300]
                    raise ProviderError(
                        classify_status(response.status_code),
                        f"HTTP {response.status_code}: {detail}",
                        status_code=response.status_code,
                    )
                for line in response.iter_lines():
                    if time.perf_counter() - started > limits.total_s:
                        raise ProviderError(
                            "timeout", f"generation exceeded {limits.total_s:.0f} s"
                        )
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise ProviderError("server", str(data["error"]))
                    content = (data.get("message") or {}).get("content") or ""
                    if content:
                        if first_token is None:
                            first_token = time.perf_counter() - started
                        parts.append(content)
                        yield TextDelta(content)
                    if data.get("done"):
                        final = data
                        break
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout", repr(exc)) from exc
        except httpx.TransportError as exc:
            raise ProviderError("unavailable", repr(exc)) from exc
        except json.JSONDecodeError as exc:
            raise ProviderError("server", f"invalid stream line: {exc}") from exc
        if final is None:
            raise ProviderError("server", "stream ended without a final message")
        prompt_tokens = int(final.get("prompt_eval_count") or 0)
        yield Completed(
            GenerationResult(
                provider=self.name,
                model=self.model,
                text="".join(parts),
                usage=Usage(prompt_tokens, int(final.get("eval_count") or 0)),
                finish_reason=str(final.get("done_reason") or "stop"),
                ttft_s=first_token,
                duration_s=time.perf_counter() - started,
                # Ollama truncates silently; a prompt that fills the window was very likely cut.
                prompt_truncated=prompt_tokens + limits.max_tokens >= self.num_ctx,
            )
        )

    def warm_up(self) -> None:
        # Preload with the same options stream() will use: num_ctx changes the
        # KV cache size, so a mismatched context here makes Ollama reload the
        # model on the first real stream() call, defeating the warm-up.
        payload = {
            "model": self.model,
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
        }
        self._client.post(
            f"{self.base_url}/api/generate", json=payload, timeout=120.0
        ).raise_for_status()
