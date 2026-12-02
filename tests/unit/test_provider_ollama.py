import json

import httpx
import pytest

from ragwatch.generation.providers import ollama
from ragwatch.generation.providers.base import (
    Completed,
    GenerationLimits,
    ProviderError,
    TextDelta,
    classify_status,
)
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.generation.providers.ollama import OllamaProvider

LIMITS = GenerationLimits(max_tokens=700, ttft_s=15.0, total_s=90.0)


def ndjson(*objects):
    return "\n".join(json.dumps(o) for o in objects).encode() + b"\n"


def provider_with(handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OllamaProvider("http://ollama:11434", "qwen3:8b", client=client, **kwargs)


def test_streams_deltas_then_a_completed_result():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=ndjson(
                {"message": {"role": "assistant", "content": "Emotion"}, "done": False},
                {"message": {"role": "assistant", "content": " recognition [1]."}, "done": False},
                {
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 812,
                    "eval_count": 9,
                },
            ),
        )

    events = list(provider_with(handler).stream("sys", "user", LIMITS))
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Emotion", " recognition [1]."]
    result = events[-1].result
    assert isinstance(events[-1], Completed)
    assert (result.provider, result.model, result.text) == (
        "ollama",
        "qwen3:8b",
        "Emotion recognition [1].",
    )
    assert (result.usage.input_tokens, result.usage.output_tokens) == (812, 9)
    assert (
        result.finish_reason == "stop" and result.ttft_s is not None and not result.prompt_truncated
    )
    body = seen[0]
    assert "format" not in body
    assert body["think"] is False and body["stream"] is True
    assert body["options"] == {"num_ctx": 6144, "temperature": 0.1, "num_predict": 700}
    assert body["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "user"},
    ]


def test_schema_is_sent_only_for_structured_generation():
    schema = {"type": "object", "properties": {"claims": {"type": "array"}}}

    def handler(request):
        assert json.loads(request.content)["format"] == schema
        return httpx.Response(200, content=ndjson({"done": True}))

    assert isinstance(
        list(provider_with(handler, response_schema=schema).stream("s", "u", LIMITS))[-1],
        Completed,
    )


@pytest.mark.parametrize("body", [ndjson({"done": True}), b"\n"])
def test_rejects_lines_after_total_deadline_even_if_they_are_final_or_blank(monkeypatch, body):
    readings = iter([0.0, LIMITS.total_s + 1])
    monkeypatch.setattr(ollama, "time", type("Clock", (), {"perf_counter": lambda: next(readings)}))

    with pytest.raises(ProviderError, match="generation exceeded") as info:
        list(
            provider_with(lambda request: httpx.Response(200, content=body)).stream(
                "s", "u", LIMITS
            )
        )
    assert info.value.error_type == "timeout"


def test_a_saturated_context_is_reported_as_truncated():
    def handler(request):
        return httpx.Response(
            200,
            content=ndjson(
                {
                    "message": {"content": "x"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 5500,
                    "eval_count": 1,
                }
            ),
        )

    result = list(provider_with(handler).stream("s", "u", LIMITS))[-1].result
    assert result.prompt_truncated  # 5500 prompt tokens + 700 reserved >= num_ctx 6144


@pytest.mark.parametrize(
    ("handler", "error_type"),
    [
        (lambda r: httpx.Response(404, json={"error": "model not found"}), "bad_request"),
        (lambda r: httpx.Response(503), "unavailable"),
        (lambda r: httpx.Response(200, content=ndjson({"error": "out of memory"})), "server"),
        (
            lambda r: httpx.Response(
                200, content=ndjson({"message": {"content": "x"}, "done": False})
            ),
            "server",
        ),
    ],
)
def test_failures_raise_typed_provider_errors(handler, error_type):
    with pytest.raises(ProviderError) as info:
        list(provider_with(handler).stream("s", "u", LIMITS))
    assert info.value.error_type == error_type


def test_transport_failures_are_classified():
    def refused(request):
        raise httpx.ConnectError("refused", request=request)

    def slow(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ProviderError) as refused_info:
        list(provider_with(refused).stream("s", "u", LIMITS))
    with pytest.raises(ProviderError) as slow_info:
        list(provider_with(slow).stream("s", "u", LIMITS))
    assert (refused_info.value.error_type, slow_info.value.error_type) == ("unavailable", "timeout")


def test_classify_status():
    assert [classify_status(c) for c in (429, 401, 403, 502, 503, 504, 500, 400)] == [
        "rate_limit",
        "auth",
        "auth",
        "unavailable",
        "unavailable",
        "unavailable",
        "server",
        "bad_request",
    ]


def test_warm_up_posts_options_matching_stream():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"done": True})

    provider_with(handler).warm_up()
    body = seen[0]
    assert body["model"] == "qwen3:8b"
    assert body["keep_alive"] == "30m"
    # Must match the options stream() sends (minus num_predict, which does not
    # affect model load), or Ollama reloads the model on the first real request.
    assert body["options"] == {"num_ctx": 6144, "temperature": 0.1}


def test_fake_provider_scripts_errors_per_call():
    fake = FakeProvider(errors=[ProviderError("unavailable", "down"), None])
    with pytest.raises(ProviderError):
        list(fake.stream("s", "u", LIMITS))
    events = list(fake.stream("s", "u", LIMITS))
    assert events[-1].result.text == "The provision prohibits it [1]."
    assert fake.calls == 2


def test_fake_provider_can_fail_mid_stream():
    fake = FakeProvider(errors=[ProviderError("timeout", "stalled")], fail_after_deltas=2)
    stream = fake.stream("s", "u", LIMITS)
    assert [next(stream).text, next(stream).text] == ["The", " provision"]
    with pytest.raises(ProviderError):
        next(stream)
