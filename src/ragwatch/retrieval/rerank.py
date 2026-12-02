"""Cross-encoder rerankers run with ONNX Runtime on CPU."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str
    files: tuple[str, ...]
    max_positions: int = 512  # longest (query, passage) input the model accepts, in tokens


# ONNX file per weight variant, all published at the pinned revision: int8 is the publisher's
# quantized export for AVX2 CPUs.
MINILM_FILES = {"fp32": "onnx/model.onnx", "int8": "onnx/model_quint8_avx2.onnx"}
MINILM = ModelSpec(
    name="minilm",
    repo="cross-encoder/ms-marco-MiniLM-L6-v2",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    files=(MINILM_FILES["fp32"], "tokenizer.json"),
)


def model_dir(spec: ModelSpec, cache_dir: Path) -> Path:
    """The directory of the pinned revision in the model cache."""
    return cache_dir / spec.repo.replace("/", "--") / spec.revision


def ensure_model(spec: ModelSpec, cache_dir: Path, client: httpx.Client | None = None) -> Path:
    """Download the pinned model revision into the cache once; return its directory."""
    target = model_dir(spec, cache_dir)
    owned = client is None
    client = client or httpx.Client()
    try:
        for file_name in spec.files:
            path = target / file_name
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{file_name}"
            try:
                with client.stream("GET", url, follow_redirects=True, timeout=300.0) as response:
                    response.raise_for_status()
                    with partial.open("wb") as handle:
                        for block in response.iter_bytes():
                            handle.write(block)
            except BaseException:
                partial.unlink(missing_ok=True)
                raise
            partial.replace(path)
    finally:
        if owned:
            client.close()
    return target


class OnnxCrossEncoder:
    def __init__(
        self,
        model_dir: Path,
        *,
        name: str = "minilm",
        variant: str = "fp32",
        model_file: str = "onnx/model.onnx",
        max_length: int = 512,
        batch_size: int = 16,
    ) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.name = name
        # Exposed so that evaluation reports record the settings the reranker was built with.
        self.variant = variant
        self.max_length = max_length
        self.batch_size = batch_size
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self._session = ort.InferenceSession(
            str(model_dir / model_file),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {node.name for node in self._session.get_inputs()}

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        scores: list[np.ndarray] = []
        for start in range(0, len(passages), self.batch_size):
            batch = list(passages[start : start + self.batch_size])
            encodings = self._tokenizer.encode_batch([(query, passage) for passage in batch])
            feeds = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
            }
            outputs = self._session.run(
                None, {k: v for k, v in feeds.items() if k in self._input_names}
            )
            scores.append(np.asarray(outputs[0], dtype=np.float32).reshape(len(batch), -1)[:, 0])
        return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)


def build_reranker(
    name: str,
    cache_dir: Path,
    *,
    variant: str = "fp32",
    max_length: int = 512,
    batch_size: int = 16,
) -> Reranker | None:
    if name == "none":
        return None
    if name == MINILM.name:
        if variant not in MINILM_FILES:
            raise ValueError(f"unknown reranker variant {variant!r}")
        if max_length > MINILM.max_positions:
            raise ValueError(
                f"max_length {max_length} exceeds the {MINILM.max_positions} positions of "
                f"{MINILM.name}"
            )
        model_file = MINILM_FILES[variant]
        spec = replace(MINILM, files=(model_file, "tokenizer.json"))
        return OnnxCrossEncoder(
            ensure_model(spec, cache_dir),
            name=MINILM.name,
            variant=variant,
            model_file=model_file,
            max_length=max_length,
            batch_size=batch_size,
        )
    raise ValueError(f"unknown reranker {name!r}")
