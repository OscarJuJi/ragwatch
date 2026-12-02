from pathlib import Path

import httpx
import numpy as np
import pytest

from ragwatch.retrieval import rerank
from ragwatch.retrieval.config import RERANK_VARIANTS
from ragwatch.retrieval.rerank import ModelSpec, build_reranker, ensure_model, model_dir

TINY = ModelSpec(
    name="tiny", repo="org/tiny", revision="abc123", files=("onnx/model.onnx", "tokenizer.json")
)


def test_ensure_model_downloads_each_file_once(tmp_path):
    calls = []

    def hub(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(200, content=b"bytes:" + request.url.path.encode())

    with httpx.Client(transport=httpx.MockTransport(hub)) as client:
        target = ensure_model(TINY, tmp_path, client=client)
        again = ensure_model(TINY, tmp_path, client=client)
    assert target == again == tmp_path / "org--tiny" / "abc123"
    assert calls == [
        "/org/tiny/resolve/abc123/onnx/model.onnx",
        "/org/tiny/resolve/abc123/tokenizer.json",
    ]
    assert (
        target / "onnx" / "model.onnx"
    ).read_bytes() == b"bytes:/org/tiny/resolve/abc123/onnx/model.onnx"
    assert not list(target.rglob("*.part"))


def test_model_dir_is_where_ensure_model_keeps_the_pinned_revision(tmp_path):
    assert model_dir(TINY, tmp_path) == tmp_path / "org--tiny" / "abc123"
    # CI caches this directory, so it derives the path from the same helper.
    assert model_dir(rerank.MINILM, Path(".cache/models")).as_posix() == (
        ".cache/models/cross-encoder--ms-marco-MiniLM-L6-v2/233902d25c440f23af6f7d6e94d2946bac0bee0a"
    )


def test_failed_download_leaves_no_file(tmp_path):
    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(broken)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        ensure_model(TINY, tmp_path, client=client)
    assert not list(tmp_path.rglob("model.onnx"))


def test_build_reranker_names():
    assert build_reranker("none", Path("unused")) is None
    with pytest.raises(ValueError):
        build_reranker("colbert", Path("unused"))


@pytest.fixture
def offline_hub(monkeypatch):
    """Fail any model download, so a test proves that only cached files were used."""
    real_client = httpx.Client

    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected download of {request.url}")

    monkeypatch.setattr(httpx, "Client", lambda: real_client(transport=httpx.MockTransport(refuse)))


@pytest.fixture
def recorded_encoders(monkeypatch):
    loaded = []

    class RecordingCrossEncoder:
        def __init__(self, directory, **options):
            loaded.append((directory, options))
            self.name = options["name"]

    monkeypatch.setattr(rerank, "OnnxCrossEncoder", RecordingCrossEncoder)
    return loaded


def fake_cache(cache_dir, *files):
    model_dir = cache_dir / "cross-encoder--ms-marco-MiniLM-L6-v2" / rerank.MINILM.revision
    for name in files:
        (model_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (model_dir / name).write_bytes(b"fake")
    return model_dir


@pytest.mark.parametrize(
    ("variant", "model_file"),
    [("fp32", "onnx/model.onnx"), ("int8", "onnx/model_quint8_avx2.onnx")],
)
def test_build_reranker_loads_the_cached_file_of_each_variant(
    tmp_path, offline_hub, recorded_encoders, variant, model_file
):
    # The cache holds only this variant's files: picking another file would download.
    model_dir = fake_cache(tmp_path, model_file, "tokenizer.json")
    reranker = build_reranker("minilm", tmp_path, variant=variant, max_length=256, batch_size=20)
    assert reranker.name == "minilm"
    assert recorded_encoders == [
        (
            model_dir,
            {
                "name": "minilm",
                "variant": variant,
                "model_file": model_file,
                "max_length": 256,
                "batch_size": 20,
            },
        )
    ]


def test_build_reranker_rejects_an_unknown_variant(tmp_path, offline_hub):
    with pytest.raises(ValueError, match="unknown reranker variant 'int4'"):
        build_reranker("minilm", tmp_path, variant="int4")
    assert not list(tmp_path.iterdir())  # rejected before any download


def test_build_reranker_rejects_a_max_length_beyond_the_model_positions(
    tmp_path, offline_hub, recorded_encoders
):
    assert rerank.MINILM.max_positions == 512
    with pytest.raises(ValueError, match="max_length 513 exceeds the 512 positions of minilm"):
        build_reranker("minilm", tmp_path, max_length=513)
    assert not list(tmp_path.iterdir())  # rejected before any download
    fake_cache(tmp_path, "onnx/model.onnx", "tokenizer.json")
    build_reranker("minilm", tmp_path, max_length=512)
    assert recorded_encoders[0][1]["max_length"] == 512


def test_every_config_variant_has_a_minilm_file():
    assert set(RERANK_VARIANTS) == set(rerank.MINILM_FILES)
    assert rerank.MINILM.files == (rerank.MINILM_FILES["fp32"], "tokenizer.json")


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids
        self.attention_mask = [1] * len(ids)
        self.type_ids = [0] * len(ids)


@pytest.fixture
def fake_onnx(monkeypatch):
    """Replace the tokenizer and the ONNX session; passage "p<i>" encodes to [i] and scores i."""
    import onnxruntime
    import tokenizers

    record = {"batches": []}

    class FakeTokenizer:
        @classmethod
        def from_file(cls, path):
            record["tokenizer"] = path
            return cls()

        def enable_truncation(self, max_length):
            record["max_length"] = max_length

        def enable_padding(self):
            pass

        def encode_batch(self, pairs):
            return [FakeEncoding([int(passage[1:])]) for _, passage in pairs]

    class Input:
        def __init__(self, name):
            self.name = name

    class FakeSession:
        def __init__(self, path, sess_options, providers):
            record["model"] = path

        def get_inputs(self):
            return [Input("input_ids"), Input("attention_mask")]

        def run(self, output_names, feeds):
            record["batches"].append(len(feeds["input_ids"]))
            return [feeds["input_ids"].astype(np.float32)]  # one logit per pair

    monkeypatch.setattr(tokenizers, "Tokenizer", FakeTokenizer)
    monkeypatch.setattr(onnxruntime, "InferenceSession", FakeSession)
    return record


def test_cross_encoder_opens_the_chosen_onnx_file_and_exposes_its_settings(tmp_path, fake_onnx):
    encoder = rerank.OnnxCrossEncoder(
        tmp_path,
        variant="int8",
        model_file="onnx/model_quint8_avx2.onnx",
        max_length=256,
        batch_size=20,
    )
    assert fake_onnx["tokenizer"] == str(tmp_path / "tokenizer.json")
    assert fake_onnx["model"] == str(tmp_path / "onnx" / "model_quint8_avx2.onnx")
    assert fake_onnx["max_length"] == 256
    assert (encoder.variant, encoder.max_length, encoder.batch_size) == ("int8", 256, 20)


def test_cross_encoder_scores_in_batches_of_batch_size_in_order(tmp_path, fake_onnx):
    encoder = rerank.OnnxCrossEncoder(tmp_path, batch_size=16)
    scores = encoder.score("question", [f"p{i}" for i in range(20)])
    assert fake_onnx["batches"] == [16, 4]
    assert scores.dtype == np.float32
    assert scores.tolist() == list(range(20))


@pytest.mark.models
@pytest.mark.parametrize("variant", ["fp32", "int8"])
def test_minilm_prefers_the_relevant_passage(variant):
    reranker = build_reranker("minilm", Path(".cache/models"), variant=variant)
    scores = reranker.score(
        "Is emotion recognition in the workplace prohibited?",
        [
            "AI systems that infer emotions of natural persons in the workplace are prohibited.",
            "The data subject has the right to data portability.",
        ],
    )
    assert scores.shape == (2,)
    assert scores[0] > scores[1]
