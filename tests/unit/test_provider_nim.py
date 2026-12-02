import json
import os
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from ragwatch.generation.providers.base import GenerationLimits, ProviderError, TextDelta
from ragwatch.generation.providers.nim import NimProvider, parse_retry_after

LIMITS = GenerationLimits(max_tokens=700, ttft_s=15.0, total_s=90.0)


def sse(*payloads):
    lines = [f"data: {p if isinstance(p, str) else json.dumps(p)}\n\n" for p in payloads]
    return "".join(lines).encode()


def provider_with(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return NimProvider(
        "https://integrate.api.nvidia.com/v1/",
        "nvidia/nemotron-3-super-120b-a12b",
        "nvapi-test",
        chat_template_kwargs={"enable_thinking": False},
        client=client,
    )


def test_streams_content_ignores_reasoning_and_reads_usage():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            (request.url.path, request.headers["authorization"], json.loads(request.content))
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse(
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
                {"choices": [{"index": 0, "delta": {"reasoning_content": "thinking..."}}]},
                {"choices": [{"index": 0, "delta": {"content": "Yes, it is prohibited [1]."}}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 700, "completion_tokens": 8, "total_tokens": 708},
                },
                "[DONE]",
            ),
        )

    events = list(provider_with(handler).stream("sys", "user", LIMITS))
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Yes, it is prohibited [1]."]
    result = events[-1].result
    assert (result.provider, result.text, result.finish_reason) == (
        "nim",
        "Yes, it is prohibited [1].",
        "stop",
    )
    assert (result.usage.input_tokens, result.usage.output_tokens) == (700, 8)
    path, authorization, body = seen[0]
    assert path == "/v1/chat/completions" and authorization == "Bearer nvapi-test"
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert body["max_tokens"] == 700 and body["chat_template_kwargs"] == {"enable_thinking": False}


def test_length_finish_reason_is_reported_not_raised():
    def handler(request):
        return httpx.Response(
            200,
            content=sse(
                {"choices": [{"delta": {"content": "partial"}, "finish_reason": "length"}]},
                "[DONE]",
            ),
        )

    assert (
        list(provider_with(handler).stream("s", "u", LIMITS))[-1].result.finish_reason == "length"
    )


def test_rate_limit_carries_retry_after():
    def handler(request):
        return httpx.Response(
            429, headers={"retry-after": "3"}, json={"detail": "Too Many Requests"}
        )

    with pytest.raises(ProviderError) as info:
        list(provider_with(handler).stream("s", "u", LIMITS))
    assert info.value.error_type == "rate_limit" and info.value.retry_after_s == 3.0


@pytest.mark.parametrize(
    ("status", "error_type"), [(401, "auth"), (503, "unavailable"), (500, "server")]
)
def test_http_errors_are_classified(status, error_type):
    with pytest.raises(ProviderError) as info:
        list(provider_with(lambda r: httpx.Response(status, json={})).stream("s", "u", LIMITS))
    assert info.value.error_type == error_type


def test_stream_without_finish_reason_is_an_error():
    def handler(request):
        return httpx.Response(200, content=sse({"choices": [{"delta": {"content": "x"}}]}))

    with pytest.raises(ProviderError, match="finish reason"):
        list(provider_with(handler).stream("s", "u", LIMITS))


def test_parse_retry_after():
    assert parse_retry_after(None) is None
    assert parse_retry_after("2.5") == 2.5
    future = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    assert 25 <= parse_retry_after(future) <= 31
    assert parse_retry_after("soon") is None


@pytest.mark.nim
def test_live_nim_answers():
    key = os.environ.get("NVIDIA_API_KEY", "")
    if not key:
        pytest.skip("NVIDIA_API_KEY is not set")
    provider = NimProvider(
        "https://integrate.api.nvidia.com/v1",
        "nvidia/nemotron-3-super-120b-a12b",
        key,
        chat_template_kwargs={"enable_thinking": False},
    )
    result = list(provider.stream("Reply with one word.", "Say ok.", LIMITS))[-1].result
    assert result.text.strip() and result.finish_reason == "stop"
    assert result.usage.input_tokens > 0 and result.ttft_s is not None
