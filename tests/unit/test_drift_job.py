"""Scoring each drift window and reporting only committed measurements."""

import json
import logging
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from opentelemetry.sdk.trace import TracerProvider

from ragwatch.drift.reference import (
    STATISTICS,
    DriftReference,
    DriftReferenceError,
    load_reference,
    load_reference_embeddings,
    threshold_for,
)
from ragwatch.drift.window import window_stats
from ragwatch.index.embed import EmbeddingError
from ragwatch.worker.drift_job import DriftJob

DIRECTORY = Path("test-reference")
NOW = 123.0
ENGLISH_QUESTION = "What are the obligations of a provider?"


class Vector:
    def __init__(self, values):
        self._values = values

    def to_numpy(self):
        return np.asarray(self._values)


class Pool:
    def __init__(self, rows):
        self.rows = rows
        self.reports = []
        self.queries = []
        self.can_insert = True
        self.fail_commit = False

    @contextmanager
    def connection(self, *, timeout):
        assert timeout == 2.0
        yield self

    @contextmanager
    def transaction(self):
        self._report = None
        yield
        if self.fail_commit:
            raise RuntimeError("commit failed")
        if self._report is not None:
            self.reports.append(self._report)

    def execute(self, sql, params=()):
        self.queries.append((sql, params))
        if sql.startswith("\nSELECT"):
            return SimpleNamespace(fetchall=lambda: self.rows)
        if sql.startswith("\nINSERT"):
            if self.can_insert:
                self._report = params
            return SimpleNamespace(rowcount=int(self.can_insert))
        assert sql == "SET LOCAL statement_timeout = 2000"


class Metrics:
    def __init__(self, pool):
        self.pool = pool
        self.outcomes = []
        self.last_report = None

    def record_drift_pass(self, outcome):
        self.outcomes.append(outcome)

    def set_drift_report(self, scores, thresholds, n, wall_ts):
        assert self.pool.reports
        self.last_report = (scores, thresholds, n, wall_ts)


def reference():
    return DriftReference(
        centroids=np.eye(2),
        histogram=np.array([50.0, 50.0]),
        p5=0.5,
        smoothing=0.5,
        thresholds={
            n: {
                "js_topic": {"value": 0.1},
                "ood_rate": {"value": 0.5 if n == 30 else 0.1},
                "lang_es_share": {"value": 1 / n},
            }
            for n in (30, 50, 75, 100)
        },
    )


def make_rows(count, *, bad_sims=0):
    return [
        (ENGLISH_QUESTION, Vector([i % 2, (i + 1) % 2]), 0.4 if i < bad_sims else 0.7)
        for i in range(count)
    ]


def fake_loader(directory, **versions):
    return reference()


def build(rows, *, provenance=lambda model: "a-digest", loader=fake_loader, drift_dir=DIRECTORY):
    pool = Pool(rows)
    metrics = Metrics(pool)
    context = SimpleNamespace(active=SimpleNamespace(version="v1", embed_model="test-embedding"))

    def active_version(*, timeout_ms):
        assert timeout_ms == 2000
        return context.active

    job = DriftJob(
        pool=pool,
        metrics=metrics,
        store=SimpleNamespace(active_version=active_version),
        drift_dir=drift_dir,
        window_size=100,
        min_window=30,
        provenance=provenance,
        loader=loader,
        wall_clock=lambda: NOW,
    )
    return job, pool, metrics, context


@pytest.mark.parametrize(
    ("n", "bad_sims", "alerts"), [(30, 15, []), (62, 20, ["ood_rate"]), (100, 0, [])]
)
def test_window_matches_reference_statistics_and_alerts(n, bad_sims, alerts):
    rows = make_rows(n, bad_sims=bad_sims)
    job, pool, metrics, _ = build(rows)

    job()

    texts, vectors, sims = zip(*rows, strict=True)
    ref = reference()
    expected = window_stats(np.asarray([v.to_numpy() for v in vectors]), sims, texts, reference=ref)
    scores = {method: expected[method] for method in STATISTICS}
    thresholds = {method: threshold_for(ref.thresholds, n, method) for method in STATISTICS}
    assert metrics.outcomes == ["scored"]
    assert metrics.last_report == (scores, thresholds, n, NOW)
    assert pool.queries[1][1] == ("v1", 100)
    [(window_n, js_topic, ood_rate, lang_es_share, limits, alerting, version, active)] = (
        pool.reports
    )
    assert (window_n, js_topic, ood_rate, lang_es_share) == (n, *scores.values())
    assert limits.obj == thresholds
    assert alerting.obj == alerts
    assert version == ref.reference_version
    assert active == "v1"


def test_too_small_or_changed_index_keeps_last_measurement():
    job, pool, metrics, _ = build(make_rows(30))
    job()
    previous = metrics.last_report

    pool.rows = make_rows(29)
    job()
    pool.rows = make_rows(30)
    pool.can_insert = False
    job()

    assert metrics.outcomes == ["scored", "too_few", "no_context"]
    assert metrics.last_report == previous
    assert len(pool.reports) == 1


def test_commit_failure_leaves_measurements_unpublished():
    job, pool, metrics, _ = build(make_rows(30))
    pool.fail_commit = True

    with pytest.raises(RuntimeError, match="commit failed"):
        job()

    assert not pool.reports
    assert not metrics.outcomes
    assert metrics.last_report is None


def test_legacy_vector_adapter_returns_numpy_arrays():
    rows = [(text, vector.to_numpy(), sim) for text, vector, sim in make_rows(30)]
    job, pool, metrics, _ = build(rows)

    job()

    assert len(pool.reports) == 1
    assert metrics.outcomes == ["scored"]


def test_loader_failure_is_retried_and_logged_without_question(caplog):
    calls = []

    def loader(path, **versions):
        calls.append((path, versions))
        if len(calls) == 1:
            raise DriftReferenceError(f"bad reference: {ENGLISH_QUESTION}\ninternal details")
        return reference()

    job, pool, metrics, _ = build(make_rows(30), loader=loader)
    with caplog.at_level(logging.WARNING):
        job()
    assert not pool.queries
    assert not pool.reports
    assert metrics.last_report is None
    assert metrics.outcomes == ["reference_unusable"]
    assert len(caplog.records) == 1
    assert "DriftReferenceError" in caplog.text
    assert "ragwatch drift calibrate" in caplog.text
    assert "bad reference" not in caplog.text
    assert "internal details" not in caplog.text
    assert ENGLISH_QUESTION not in caplog.text

    job()

    assert metrics.outcomes == ["reference_unusable", "scored"]
    metadata = {
        "index_version": "v1",
        "embed_model": "test-embedding",
        "embed_model_digest": "a-digest",
    }
    assert calls == [(DIRECTORY, metadata)] * 2


def test_context_failure_can_recover_and_reference_tracks_index_and_digest(caplog):
    digests = []
    references = []
    digest = "first-digest"

    def provenance(model):
        digests.append(model)
        if len(digests) == 1:
            raise EmbeddingError(ENGLISH_QUESTION)
        return digest

    def loader(path, **versions):
        references.append(versions)
        return reference()

    job, pool, metrics, context = build(make_rows(30), provenance=provenance, loader=loader)
    active = context.active
    context.active = None
    job()
    context.active = active
    with caplog.at_level(logging.INFO):
        job()
    assert metrics.outcomes == ["no_context", "no_context"]
    assert not pool.queries
    assert ENGLISH_QUESTION not in caplog.text

    job()
    job()
    digest = "changed-digest"
    job()
    context.active.version = "v2"
    job()
    context.active = SimpleNamespace(version="v3", embed_model="new-embedding")
    job()

    assert digests == ["test-embedding"] * 5 + ["new-embedding"]
    assert [r["index_version"] for r in references] == ["v1", "v1", "v2", "v3"]
    assert [r["embed_model_digest"] for r in references] == ["first-digest"] + [
        "changed-digest"
    ] * 3
    assert metrics.outcomes[2:] == ["scored"] * 5


def test_span_records_only_outcome_count_and_error_type():
    def provenance(model):
        raise EmbeddingError(ENGLISH_QUESTION)

    job, _, _, _ = build([], provenance=provenance)
    tracer = TracerProvider().get_tracer(__name__)
    with tracer.start_as_current_span("drift") as span:
        job()

    assert dict(span.attributes) == {
        "ragwatch.drift.outcome": "no_context",
        "ragwatch.drift.error_type": "EmbeddingError",
    }


# These measurements belong to reference version 20c5b2a1300f.
@pytest.mark.parametrize(
    ("curated", "n", "expected_js", "expected_ood", "js_limit"),
    [
        (False, 100, 0.011657821143, 0.05, 0.021354627856),
        (True, 100, 0.152987619740, 0.03, 0.021354627856),
        (True, 30, 0.117156302056, 1 / 30, 0.066991354483),
    ],
)
def test_saved_reference_windows(curated, n, expected_js, expected_ood, js_limit):
    artifacts = Path(__file__).parents[2] / "eval" / "drift"
    if not (artifacts / "reference_manifest.json").is_file():
        pytest.skip("saved drift calibration artifacts are absent")
    embeddings, similarities, manifest = load_reference_embeddings(artifacts)
    versions = json.loads((artifacts / "reference.json").read_text(encoding="utf-8"))["versions"]
    rng = np.random.default_rng(20261104)
    if curated:
        chosen = [i for i, row in enumerate(manifest["questions"]) if row["suite"] == "curated"]
        indices = (
            rng.choice(chosen, size=n, replace=False) if n <= len(chosen) else np.resize(chosen, n)
        )
    else:
        indices = rng.choice(len(embeddings), size=n, replace=False)
    rows = [(ENGLISH_QUESTION, Vector(embeddings[i]), similarities[i]) for i in indices]
    job, pool, metrics, context = build(
        rows,
        loader=load_reference,
        provenance=lambda model: versions["embed_model_digest"],
        drift_dir=artifacts,
    )
    context.active = SimpleNamespace(
        version=versions["index_version"], embed_model=versions["embed_model"]
    )

    job()

    assert metrics.outcomes == ["scored"]
    [(window_n, js_topic, ood_rate, lang_es_share, limits, alerting, version, _)] = pool.reports
    assert window_n == n
    assert version == "20c5b2a1300f"
    assert lang_es_share == 0.0
    assert alerting.obj == (["js_topic"] if curated else [])
    assert js_topic == pytest.approx(expected_js, abs=1e-9)
    assert ood_rate == pytest.approx(expected_ood, abs=1e-9)
    assert limits.obj == pytest.approx(
        {"js_topic": js_limit, "ood_rate": 0.11 if n == 100 else 1 / 6, "lang_es_share": 1 / n},
        abs=1e-9,
    )
