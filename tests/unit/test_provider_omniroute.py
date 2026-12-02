import json

import httpx

from ragwatch.generation.providers.base import Completed, GenerationLimits, TextDelta, Usage
from ragwatch.generation.providers.openai_compatible import OmniRouteProvider


def test_omniroute_streams_openai_deltas_and_usage_with_its_own_identity():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://gateway:20128/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer gateway-test"
        assert json.loads(request.content) == {
            "model": "ragwatch-backup",
            "messages": [
                {"role": "system", "content": "System message"},
                {"role": "user", "content": "User question"},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 60,
            "temperature": 0.2,
        }
        chunks = [
            {"choices": [{"delta": {"content": "Answer [1]."}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 19, "completion_tokens": 4}},
        ]
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text=body + "data: [DONE]\n\n",
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        provider = OmniRouteProvider(
            "http://gateway:20128/v1/", "ragwatch-backup", "gateway-test", client=client
        )
        delta, final = provider.stream(
            "System message", "User question", GenerationLimits(max_tokens=60, ttft_s=1, total_s=5)
        )
    assert delta == TextDelta("Answer [1].")
    assert isinstance(final, Completed)
    result = final.result
    assert (result.provider, result.model, result.finish_reason) == (
        "omniroute",
        "ragwatch-backup",
        "stop",
    )
    assert result.text == "Answer [1]." and result.usage == Usage(19, 4)
