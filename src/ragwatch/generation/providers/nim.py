"""NVIDIA NIM's chat completions adapter."""

from __future__ import annotations

from typing import Any

import httpx

from ragwatch.generation.providers.openai_compatible import OpenAICompatibleProvider
from ragwatch.generation.providers.openai_compatible import parse_retry_after as parse_retry_after


class NimProvider(OpenAICompatibleProvider):
    name = "nim"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        *,
        temperature: float = 0.2,
        chat_template_kwargs: dict[str, Any] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.chat_template_kwargs = chat_template_kwargs or {}
        options = {"chat_template_kwargs": self.chat_template_kwargs}
        super().__init__(
            base_url,
            model,
            api_key,
            temperature=temperature,
            extra_request_fields=options if self.chat_template_kwargs else None,
            client=client,
        )
