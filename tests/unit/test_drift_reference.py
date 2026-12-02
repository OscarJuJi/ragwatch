"""The drift reference artifact: round trip, version and integrity checks, interpolation.

No network.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from ragwatch.drift.reference import (
    CALIBRATED_SIZES,
    EMBEDDING_DIM,
    REFERENCE_FILE,
    STATISTICS,
    DriftReference,
    DriftReferenceError,
    load_reference,
    load_reference_embeddings,
    save_reference,
    threshold_for,
)

VERSIONS = {
    "index_version": "cd8703cabd64",
    "chunk_fingerprint": "f" * 64,
    "embed_model": "qwen3-embedding:0.6b",
    "embed_model_digest": "ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d",
    "ollama_version": "0.32.1",
    "pool_sha256": "e" * 64,
}


def _unit(matrix):
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def _thresholds(sizes=CALIBRATED_SIZES):
    return {
        n: {
            stat: {
                "value": 0.01 * n + index,
                "se": 0.0,
                "ci95": [0.0, 1.0],
                "null_exceedance": 0.01,
                "floor": 0.0,
            }
            for index, stat in enumerate(STATISTICS)
        }
        for n in sizes
    }


def _reference(k=3, thresholds=None):
    rng = np.random.default_rng(0)
    return DriftReference(
        centroids=_unit(rng.normal(size=(k, EMBEDDING_DIM))),
        histogram=np.array([40.0, 30.0, 30.0][:k]),
        p5=0.55,
        smoothing=0.5,
        thresholds=thresholds if thresholds is not None else _thresholds(),
        versions=dict(VERSIONS),
        seeds={"pool": 20261012, "kmeans": 1, "bootstrap": 2},
        created_at="2026-10-27T18:00:00+00:00",
        k_curve=[{"k": k, "silhouette": 0.1, "inertia": 1.0}],
        silhouette=0.1,
    )


def _save(directory, reference=None, *, n=20):
    rng = np.random.default_rng(1)
    reference = reference if reference is not None else _reference()
    embeddings = _unit(rng.normal(size=(n, EMBEDDING_DIM))).astype(np.float32)
    best_sims = rng.random(n).astype(np.float32)
    manifest = {
        "embed_model": VERSIONS["embed_model"],
        "embed_model_digest": VERSIONS["embed_model_digest"],
        "ollama_version": VERSIONS["ollama_version"],
        "pool_sha256": VERSIONS["pool_sha256"],
        "index_version": VERSIONS["index_version"],
        "questions": [
            {"id": f"q{i}", "suite": "curated", "text_sha256": "0" * 64} for i in range(n)
        ],
    }
    save_reference(
        directory,
        reference,
        embeddings=embeddings,
        best_sims=best_sims,
        manifest=manifest,
        checks={"split_half": {"30": {"js_topic": 0.01}}},
    )
    return reference


def _load(directory, **overrides):
    expected = {
        "index_version": VERSIONS["index_version"],
        "embed_model": VERSIONS["embed_model"],
        "embed_model_digest": VERSIONS["embed_model_digest"],
    }
    expected.update(overrides)
    return load_reference(directory, **expected)


def test_saved_reference_loads_with_its_versions_and_thresholds(tmp_path):
    saved = _save(tmp_path)
    loaded = _load(tmp_path)
    assert np.array_equal(loaded.centroids, saved.centroids)
    assert np.array_equal(loaded.histogram, saved.histogram)
    assert loaded.p5 == saved.p5 and loaded.smoothing == saved.smoothing
    assert loaded.thresholds == saved.thresholds
    assert loaded.versions == VERSIONS
    assert loaded.created_at == saved.created_at and loaded.seeds == saved.seeds
    assert loaded.k == 3
    on_disk = json.loads((tmp_path / "reference.json").read_text(encoding="utf-8"))
    assert on_disk["thresholds"]["30"]["js_topic"]["value"] == pytest.approx(0.3)


def test_the_calibration_parameters_are_stored_but_are_not_part_of_the_version(tmp_path):
    # The version names what decides an alert; how the thresholds were obtained is recorded
    # beside it, so that a calibration can be repeated, and does not change it.
    parameters = {"windows": 2000, "repeats": 200, "k_min": 4, "k_max": 20, "nested": True}
    plain = _reference()
    documented = replace(plain, parameters=parameters)
    assert documented.reference_version == plain.reference_version
    _save(tmp_path, documented)
    assert _load(tmp_path).parameters == parameters
    on_disk = json.loads((tmp_path / "reference.json").read_text(encoding="utf-8"))
    assert on_disk["parameters"] == parameters
    assert _load(tmp_path).reference_version == on_disk["reference_version"]


def test_a_different_index_version_fails_clearly(tmp_path):
    _save(tmp_path)
    with pytest.raises(DriftReferenceError, match="index version") as caught:
        _load(tmp_path, index_version="0123456789ab")
    assert "0123456789ab" in str(caught.value) and "ragwatch drift calibrate" in str(caught.value)


def test_a_different_embedding_model_or_digest_fails_clearly(tmp_path):
    _save(tmp_path)
    with pytest.raises(DriftReferenceError, match="embedding model"):
        _load(tmp_path, embed_model="other-embedder")
    with pytest.raises(DriftReferenceError, match="digest"):
        _load(tmp_path, embed_model_digest="0" * 64)


def test_a_changed_centroid_file_is_refused(tmp_path):
    _save(tmp_path)
    path = tmp_path / "reference_centroids.npy"
    matrix = np.load(path)
    np.save(path, matrix + 1e-3)
    with pytest.raises(DriftReferenceError, match="sha256"):
        _load(tmp_path)


def test_a_reference_missing_a_calibrated_size_is_refused(tmp_path):
    _save(tmp_path, _reference(thresholds=_thresholds(sizes=(30, 50, 75))))
    with pytest.raises(DriftReferenceError, match="100"):
        _load(tmp_path)


def test_the_saved_embeddings_are_checked_against_their_manifest(tmp_path):
    _save(tmp_path, n=12)
    embeddings, best_sims, manifest = load_reference_embeddings(tmp_path)
    assert embeddings.shape == (12, EMBEDDING_DIM) and best_sims.shape == (12,)
    assert manifest["pool_sha256"] == VERSIONS["pool_sha256"]
    np.save(tmp_path / "reference_embeddings.npy", embeddings * 0.5)
    with pytest.raises(DriftReferenceError, match="sha256"):
        load_reference_embeddings(tmp_path)


def test_thresholds_are_exact_at_calibrated_sizes_and_interpolated_between_them():
    thresholds = _thresholds(sizes=(30, 50))
    assert threshold_for(thresholds, 30, "js_topic") == pytest.approx(0.3)
    assert threshold_for(thresholds, 50, "ood_rate") == pytest.approx(1.5)  # 0.01 * 50 + 1
    # Divergence thresholds are interpolated in 1 / n, proportion thresholds in 1 / sqrt(n).
    low, high = 0.3, 0.5
    fraction = (1 / 40 - 1 / 30) / (1 / 50 - 1 / 30)
    assert threshold_for(thresholds, 40, "js_topic") == pytest.approx(low + fraction * (high - low))
    fraction = (40**-0.5 - 30**-0.5) / (50**-0.5 - 30**-0.5)
    expected = thresholds[30]["ood_rate"]["value"] + fraction * (
        thresholds[50]["ood_rate"]["value"] - thresholds[30]["ood_rate"]["value"]
    )
    assert threshold_for(thresholds, 40, "ood_rate") == pytest.approx(expected)


def test_thresholds_outside_the_calibrated_sizes_are_refused():
    thresholds = _thresholds(sizes=(30, 50))
    with pytest.raises(ValueError, match="30 to 50"):
        threshold_for(thresholds, 29, "js_topic")
    with pytest.raises(ValueError, match="30 to 50"):
        threshold_for(thresholds, 60, "lang_es_share")


def _edit_document(directory, edit):
    """Apply `edit` to the saved reference.json and write it back. Python writes NaN and
    Infinity as bare tokens, the form a damaged file holds them in."""
    path = directory / REFERENCE_FILE
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _refused(directory, problem):
    """The loader refuses the saved reference with a DriftReferenceError that names `problem`
    and the command which rebuilds the reference. Only the text after the directory is
    searched: a test directory is named after its test."""
    with pytest.raises(DriftReferenceError) as caught:
        _load(directory)
    message = str(caught.value).removeprefix(f"drift reference {directory.as_posix()}: ")
    assert problem in message, message
    assert message.endswith("; rebuild it with: ragwatch drift calibrate"), message


NON_FINITE = [float("nan"), float("inf"), float("-inf")]
NON_FINITE_IDS = ["NaN", "Infinity", "-Infinity"]


@pytest.mark.parametrize("bad", NON_FINITE, ids=NON_FINITE_IDS)
def test_a_non_finite_threshold_value_is_refused_with_the_rebuild_hint(tmp_path, bad):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d["thresholds"]["30"]["js_topic"].update(value=bad))
    _refused(tmp_path, "finite value")


@pytest.mark.parametrize("field", ["se", "null_exceedance", "floor"])
@pytest.mark.parametrize("bad", NON_FINITE, ids=NON_FINITE_IDS)
def test_a_non_finite_threshold_field_is_refused(tmp_path, field, bad):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d["thresholds"]["50"]["ood_rate"].update({field: bad}))
    _refused(tmp_path, f"finite {field}")


@pytest.mark.parametrize("field", ["value", "se", "null_exceedance", "floor"])
@pytest.mark.parametrize("bad", ["0.5", True, None], ids=["string", "bool", "null"])
def test_a_threshold_field_that_is_not_a_number_is_refused(tmp_path, field, bad):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d["thresholds"]["75"]["js_topic"].update({field: bad}))
    _refused(tmp_path, f"finite {field}")


@pytest.mark.parametrize(
    "interval",
    [
        [float("nan"), 1.0],
        [0.0, float("inf")],
        [0.0],
        [0.0, 1.0, 2.0],
        "0.0,1.0",
        None,
        [True, 1.0],
    ],
    ids=["nan", "infinity", "one-entry", "three-entries", "string", "null", "bool"],
)
def test_a_threshold_interval_must_be_two_finite_numbers(tmp_path, interval):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d["thresholds"]["75"]["js_topic"].update(ci95=interval))
    _refused(tmp_path, "finite ci95")


@pytest.mark.parametrize("key", ["value", "se", "null_exceedance", "floor", "ci95"])
def test_a_threshold_entry_without_one_of_its_keys_is_refused(tmp_path, key):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d["thresholds"]["75"]["lang_es_share"].pop(key))
    _refused(tmp_path, f"finite {key}")


@pytest.mark.parametrize(
    "bad", [float("nan"), "x", None, -1.0, True], ids=["NaN", "string", "null", "negative", "bool"]
)
def test_a_histogram_count_must_be_a_finite_non_negative_number(tmp_path, bad):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d.update(histogram=[40.0, bad, 30.0]))
    _refused(tmp_path, "finite counts of zero or more")


def test_an_all_zero_histogram_is_refused(tmp_path):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d.update(histogram=[0.0, 0.0, 0.0]))
    _refused(tmp_path, "holds no questions")


@pytest.mark.parametrize("bad", [0.0, -0.5])
def test_a_smoothing_that_is_not_positive_is_refused(tmp_path, bad):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d.update(smoothing=bad))
    _refused(tmp_path, "smoothing")


def test_a_version_that_cannot_be_hashed_is_refused_with_the_rebuild_hint(tmp_path):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d["versions"].update(ollama_version=float("nan")))
    _refused(tmp_path, "cannot be hashed")


def test_an_integer_too_large_for_a_float_is_refused_wherever_a_number_is_read(tmp_path):
    # A 400-digit integer is valid JSON. Converting it raises OverflowError, which is neither a
    # ValueError nor a TypeError.
    huge = 10**400
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d["thresholds"]["30"]["js_topic"].update(value=huge))
    _refused(tmp_path, "finite value")
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d.update(histogram=[40.0, huge, 30.0]))
    _refused(tmp_path, "finite counts of zero or more")
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d.update(smoothing=huge))
    _refused(tmp_path, "numeric smoothing")
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d.update(p5=huge))
    _refused(tmp_path, "numeric p5")


def test_a_non_finite_p5_is_refused(tmp_path):
    _save(tmp_path)
    _edit_document(tmp_path, lambda d: d.update(p5=float("nan")))
    _refused(tmp_path, "numeric p5")


def test_a_truncated_reference_json_is_refused(tmp_path):
    _save(tmp_path)
    path = tmp_path / REFERENCE_FILE
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: len(text) // 2], encoding="utf-8")
    _refused(tmp_path, "unreadable")
