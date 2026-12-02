"""`ragwatch ask` must warm the models up synchronously before asking.

A background warm-up races a cold CLI invocation's own request against the model
load on an 8 GB GPU (see services.py); the `ask` command avoids that by asking
`build_services` for `warm_up="sync"`.
"""

from __future__ import annotations

import pytest

import ragwatch.cli as cli
import ragwatch.commands.ask as ask_command
from ragwatch.generation.providers.fake import FakeProvider
from ragwatch.services import Services
from tests.support.pipeline import InMemoryRequestLog, make_pipeline


@pytest.mark.parametrize(
    "arguments, provider", [([], "ollama"), (["--provider", "omniroute"], "omniroute")]
)
def test_ask_calls_build_services_with_synchronous_warm_up(
    monkeypatch, capsys, arguments, provider
):
    calls: list[dict] = []

    def fake_build_services(settings, **kwargs):
        calls.append(kwargs)
        log = InMemoryRequestLog()
        pipeline = make_pipeline(
            FakeProvider("ollama", reply="Yes, it is prohibited [1]."),
            FakeProvider("omniroute", reply="Yes, it is prohibited [1]."),
            request_log=log,
        )
        return Services(
            settings=settings,
            pipeline=pipeline,
            router=pipeline.router,
            request_log=log,
            db_ready=lambda: True,
            index_ready=lambda: True,
        )

    monkeypatch.setattr(ask_command, "build_services", fake_build_services)

    exit_code = cli.main(["ask", "question text here", *arguments])

    assert exit_code == 0
    assert calls == [{"warm_up": "sync"}]
    output = capsys.readouterr().out
    assert "Yes, it is prohibited [1]." in output
    assert f"provider={provider}" in output
