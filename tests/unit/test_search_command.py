import pytest

import ragwatch.cli as cli
import ragwatch.commands.search as search_command
import ragwatch.services as services
from ragwatch.config import Settings
from tests.support.retrieval import KeywordReranker, build_sample_index


def test_search_k_accepts_a_positive_integer():
    assert cli.build_parser().parse_args(["search", "question", "--k", "3"]).k == 3


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_search_k_must_be_positive(value, capsys):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(["search", "question", "--k", value])
    assert error.value.code == 2
    assert "argument --k: must be a positive integer" in capsys.readouterr().err


class NullPool:
    def close(self):
        pass


def test_search_builds_the_reranker_from_the_retrieval_config(tmp_path, monkeypatch, capsys):
    config = tmp_path / "retrieval.yaml"
    config.write_text(
        "rerank: {model: minilm, variant: int8, max_length: 256, batch_size: 20}\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, embedder="hashing", retrieval_config=config)
    store, _ = build_sample_index()
    calls = []

    def recording_build(name, cache_dir, **options):
        calls.append((name, cache_dir, options))
        return KeywordReranker()

    monkeypatch.setattr(search_command, "Settings", lambda: settings)
    monkeypatch.setattr(search_command, "ensure_schema", lambda conninfo: None)
    monkeypatch.setattr(search_command, "open_pool", lambda conninfo, **kwargs: NullPool())
    monkeypatch.setattr(search_command, "IndexStore", lambda pool: store)
    monkeypatch.setattr(services, "build_reranker", recording_build)
    assert cli.main(["search", "emotion recognition in the workplace"]) == 0
    assert calls == [
        (
            "minilm",
            settings.model_cache_dir,
            {"variant": "int8", "max_length": 256, "batch_size": 20},
        )
    ]
    assert "degraded" not in capsys.readouterr().out
