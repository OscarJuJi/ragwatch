"""Fakes for the drift reference pool and its calibration: a question writer, embedders, pool
chunks, a finished pool and the chunk-vector cache."""

import json

import numpy as np

from ragwatch.corpus.chunk import ChunkerConfig
from ragwatch.drift.pool import POOL_FILE, STATS_FILE
from ragwatch.evaluation.cache import write_embeddings_cache
from ragwatch.evaluation.dataset import GoldenQuestion, GoldenSet
from ragwatch.evaluation.synth import SynthesisError
from ragwatch.index.build import chunk_fingerprint, compute_index_version
from ragwatch.index.embed import HashingEmbedder
from tests.support.chunks import make_chunk

PASSAGE = "Providers keep documentation of material risks."


def pool_chunks(articles=12, annexes=3, recitals=3):
    kinds = ["article"] * articles + ["annex"] * annexes + ["recital"] * recitals
    return [
        make_chunk(f"p{i}", f"AI Act Art. {i}(1)", PASSAGE, kind=kind)
        for i, kind in enumerate(kinds, 1)
    ]


def pool_question(chunk_id, point):
    return f"How should deployers handle oversight duty {point} described for source {chunk_id}?"


class FakeWriter:
    """A distinct question per chunk and number of questions to avoid; records every call."""

    def __init__(self, overrides=None, interrupt_at=None, fail_at=()):
        self.overrides = overrides or {}
        self.interrupt_at = interrupt_at
        self.fail_at = set(fail_at)
        self.calls = []

    def generate(self, chunk, avoid=()):
        self.calls.append((chunk.id, tuple(avoid)))
        if len(self.calls) == self.interrupt_at:
            raise KeyboardInterrupt
        if len(self.calls) in self.fail_at:
            raise SynthesisError("question generation ended without a complete response")
        return self.overrides.get((chunk.id, len(avoid)), pool_question(chunk.id, len(avoid)))

    def verify(self, chunk, question):
        return True


class TextEmbedder:
    """One basis vector per distinct text: equal texts are duplicates, others orthogonal."""

    model = "text-basis"

    def __init__(self):
        self.index = {}

    def embed_query(self, question):
        vector = np.zeros(1024, dtype=np.float32)
        vector[self.index.setdefault(question, len(self.index))] = 1.0
        return vector


class RecordingEmbedder(HashingEmbedder):
    """The hashing embedder with the provenance of an Ollama one. It records every query. Its
    model digest becomes `digest-b` once `change_digest_after` queries have been embedded."""

    def __init__(self, change_digest_after=None, digest="digest-a"):
        self.queries = []
        self.digest = digest
        self.change_digest_after = change_digest_after

    def embed_query(self, question):
        self.queries.append(question)
        if len(self.queries) == self.change_digest_after:
            self.digest = "digest-b"
        return super().embed_query(question)

    def provenance(self):
        return {"ollama_version": "0.0.0", "model_digest": self.digest}


_SUBJECTS = ["providers", "deployers", "importers", "distributors", "authorities", "controllers"]
_DUTIES = ["transparency", "documentation", "oversight", "logging", "registration", "notification"]
_OBJECTS = ["models", "systems", "datasets", "incidents", "contracts", "transfers", "profiles"]


def calibration_question(number):
    """A distinct English question for each number below 252, with its own hashing vector."""
    duty = _DUTIES[number % 6]
    subject = _SUBJECTS[number // 6 % 6]
    return f"What {duty} applies to {subject} of {_OBJECTS[number // 36 % 7]}?"


def write_pool(directory, count, *, seed=7):
    """A finished pool directory: `count` rows and the statistics of the run that wrote them.
    The rows come from 40 source chunks in turn, so 200 rows make 40 groups of 5."""
    rows = [
        {
            "id": f"pool-{number:04d}",
            "question": calibration_question(number),
            "relevant_provisions": ["AI Act Art. 1(1)"],
            "should_refuse": False,
            "source_chunk_id": f"p{number % 40}",
        }
        for number in range(1, count + 1)
    ]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (directory / POOL_FILE).write_text(text, encoding="utf-8", newline="\n")
    config = {"count": count, "batch_size": 100, "seed": seed, "max_visits": 8}
    stats = json.dumps({"config": config, "batches": []})
    (directory / STATS_FILE).write_text(stats, encoding="utf-8", newline="\n")
    return rows


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")


def write_golden(directory, *, curated=3, synthetic=3, out_of_scope=2):
    """A golden directory with the suites that `drift calibrate` reads. The in-scope questions
    take the numbers of `calibration_question` after 200, the ones `write_pool(directory, 200)`
    uses, so that no question appears twice in the reference. A synthetic question names its own
    source chunk (`s1`, `s2`, ...); a curated one has none."""
    directory.mkdir(parents=True, exist_ok=True)
    number = 201
    for suite, count in (("curated", curated), ("synthetic", synthetic)):
        rows = []
        for index in range(1, count + 1):
            row = {
                "id": f"{suite}-{index:03d}",
                "question": calibration_question(number),
                "relevant_provisions": ["AI Act Art. 1(1)"],
                "should_refuse": False,
            }
            if suite == "synthetic":
                row["source_chunk_id"] = f"s{index}"
            rows.append(row)
            number += 1
        _write_jsonl(directory / f"{suite}.jsonl", rows)
    rows = [
        {
            "id": f"out_of_scope-{index:03d}",
            "question": f"Which tomato soup recipe suits a winter dinner, variant {index}?",
            "relevant_provisions": [],
            "should_refuse": True,
        }
        for index in range(1, out_of_scope + 1)
    ]
    _write_jsonl(directory / "out_of_scope.jsonl", rows)


def calibration_chunks(count=30):
    """Chunks whose passages share vocabulary with `calibration_question`, so that the best chunk
    similarity of a question varies from question to question."""
    return [
        make_chunk(
            f"c{i}",
            f"AI Act Art. {i + 1}(1)",
            f"{_SUBJECTS[i % 6]} shall ensure {_DUTIES[i // 6 % 6]} of {_OBJECTS[i % 7]}",
        )
        for i in range(count)
    ]


MANIFEST_SHA = "manifest-sha"


class FakeManifest:
    """The corpus manifest as far as `drift calibrate` reads it: its hash."""

    def sha(self):
        return MANIFEST_SHA


def write_chunk_cache(directory, chunks):
    """The evaluation cache of `chunks`, written by the real cache writer with a
    `RecordingEmbedder`, so that its manifest proves that model digest `digest-a` embedded them.
    Returns the index version, computed the way `drift calibrate` computes it."""
    embedder = RecordingEmbedder()
    version = compute_index_version(MANIFEST_SHA, ChunkerConfig(), embedder.model, chunks)
    question = GoldenQuestion(
        "curated-001", "curated", "Which duties apply?", ("AI Act Art. 1(1)",), False
    )
    write_embeddings_cache(
        directory,
        chunk_vectors=embedder.embed_documents([chunk.text for chunk in chunks]),
        chunk_provenance=embedder.provenance(),
        golden=GoldenSet("v1", (question,), ("curated",)),
        suite_versions={"curated": "v1"},
        index_version=version,
        chunk_fingerprint=chunk_fingerprint(chunks),
        embedder=embedder,
        provenance=embedder.provenance(),
    )
    return version
