"""`ragwatch drift pool|calibrate|recheck`: arguments, wiring and exit codes, without a network."""

import json
import logging
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

import ragwatch.commands.drift as drift_command
from ragwatch.cli import build_parser, main
from ragwatch.config import Settings
from ragwatch.drift.pool import POOL_FILE, STATS_FILE, load_finished_pool
from ragwatch.drift.reference import (
    BEST_SIMS_FILE,
    CENTROIDS_FILE,
    EMBEDDINGS_FILE,
    MANIFEST_FILE,
    REFERENCE_FILE,
    load_reference,
    load_reference_embeddings,
)
from ragwatch.evaluation.cache import PRIMING_QUERY
from ragwatch.evaluation.dataset import load_golden
from ragwatch.index.build import chunk_fingerprint
from tests.support.drift import (
    FakeManifest,
    FakeWriter,
    RecordingEmbedder,
    TextEmbedder,
    calibration_chunks,
    calibration_question,
    pool_chunks,
    write_chunk_cache,
    write_golden,
    write_pool,
)


def _golden_dir(tmp_path):
    directory = tmp_path / "golden"
    directory.mkdir()
    row = {
        "id": "curated-001",
        "question": "Which duties apply to providers of general-purpose models?",
        "relevant_provisions": ["AI Act Art. 1(1)"],
        "should_refuse": False,
    }
    (directory / "curated.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return directory


@pytest.fixture(autouse=True)
def http_log_levels():
    """The commands quiet the HTTP client's loggers, as smoke does: start each test from the
    default and put the levels back for the other tests."""
    loggers = [logging.getLogger(name) for name in ("httpx", "httpcore")]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.NOTSET)
    yield
    for logger, level in zip(loggers, levels, strict=True):
        logger.setLevel(level)


def _http_levels():
    return [logging.getLogger(name).level for name in ("httpx", "httpcore")]


@pytest.fixture
def offline_pool(monkeypatch):
    """The pool command with fakes in place of Ollama and the api; records what it built."""
    built = {"writers": [], "activity": []}
    monkeypatch.setattr(
        drift_command, "Settings", lambda: Settings(_env_file=None, ollama_keep_alive="24h")
    )
    monkeypatch.setattr(
        drift_command, "load_corpus_chunks", lambda directory, config: (None, pool_chunks())
    )

    def writer(url, model, *, keep_alive):
        built["writers"].append((url, model, keep_alive))
        return FakeWriter()

    class Activity:
        def __init__(self, url):
            built["activity"].append(url)

        def asks(self):
            return None

    monkeypatch.setattr(drift_command, "OllamaQuestionWriter", writer)
    monkeypatch.setattr(drift_command, "make_embedder", lambda kind, **kwargs: TextEmbedder())
    monkeypatch.setattr(drift_command, "ServingActivity", Activity)
    return built


def test_drift_pool_defaults():
    args = build_parser().parse_args(["drift", "pool"])
    assert (args.count, args.batch_size, args.seed, args.max_visits) == (1000, 100, 20261012, 8)
    assert args.output_dir == Path("eval/drift") and args.golden_dir == Path("eval/golden")
    assert args.api_url == "http://127.0.0.1:8100" and args.quiet_seconds == 60.0
    for bad in (["--count", "0"], ["--quiet-seconds", "-1"], ["--max-visits", "x"]):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["drift", "pool", *bad])


def test_drift_pool_generates_resumes_and_reports(tmp_path, offline_pool, capsys):
    out = tmp_path / "drift"
    command = [
        "drift",
        "pool",
        "--count",
        "20",
        "--batch-size",
        "10",
        "--seed",
        "5",
        "--golden-dir",
        str(_golden_dir(tmp_path)),
        "--output-dir",
        str(out),
    ]
    assert main(command) == 0
    assert _http_levels() == [logging.WARNING] * 2  # no INFO line per Ollama request
    printed = capsys.readouterr().out
    assert "batch 1: pool-0001..pool-0010" in printed and "batch 2: pool-0011..pool-0020" in printed
    assert "reference pool" in printed and "20 questions" in printed
    # The writer keeps the models resident as long as serving does.
    assert offline_pool["writers"] == [("http://127.0.0.1:11434", "qwen3:8b", "24h")]
    assert offline_pool["activity"] == ["http://127.0.0.1:8100"]
    assert len((out / POOL_FILE).read_text(encoding="utf-8").splitlines()) == 20
    stats = json.loads((out / STATS_FILE).read_text(encoding="utf-8"))
    assert stats["provenance"] == {"writer_model": "qwen3:8b", "embedding_model": "text-basis"}
    assert main([*command, "--api-url", ""]) == 0  # complete: nothing to generate
    assert "0 batches generated now" in capsys.readouterr().out
    assert offline_pool["activity"] == ["http://127.0.0.1:8100"]  # no api check when disabled


def test_drift_pool_exit_codes(tmp_path, offline_pool, capsys):
    golden = str(_golden_dir(tmp_path))
    base = ["drift", "pool", "--count", "10", "--batch-size", "10", "--golden-dir", golden]
    out = ["--output-dir", str(tmp_path / "drift")]
    assert main([*base, *out, "--seed", "5"]) == 0
    capsys.readouterr()
    assert main([*base, *out, "--seed", "6", "--count", "20"]) == 1  # another seed: not resumable
    assert capsys.readouterr().err.startswith("error: ")
    missing = ["--golden-dir", str(tmp_path / "missing")]
    assert main([*base, *out, *missing]) == 2  # invalid input
    assert capsys.readouterr().err.startswith("error: ")


def _offline_world(root, patch):
    """The calibrate command over 30 chunks, a finished pool of 200 questions, 3 curated, 3
    synthetic and 2 out-of-scope golden questions, and the chunk-vector cache of those chunks,
    all under `root`. A fake embedder stands in for Ollama, put in place with the MonkeyPatch
    `patch`; set `digest` or `change_digest_after` before the command runs to change what it
    reports."""
    chunks = calibration_chunks()
    pool, golden, cache = root / "drift", root / "golden", root / "cache"
    pool.mkdir()
    write_pool(pool, 200)
    write_golden(golden)
    state = SimpleNamespace(
        pool=pool,
        golden=golden,
        cache=cache,
        output=root / "reference",
        index_version=write_chunk_cache(cache, chunks),
        digest="digest-a",
        change_digest_after=None,
        embedders=[],
        built=[],
    )

    def make(kind, **kwargs):
        embedder = RecordingEmbedder(state.change_digest_after, state.digest)
        state.embedders.append(embedder)
        state.built.append((kind, kwargs))
        return embedder

    patch.setattr(
        drift_command, "Settings", lambda: Settings(_env_file=None, ollama_keep_alive="24h")
    )
    patch.setattr(
        drift_command, "load_corpus_chunks", lambda directory, config: (FakeManifest(), chunks)
    )
    patch.setattr(drift_command, "make_embedder", make)
    return state


@pytest.fixture
def offline_calibration(tmp_path, monkeypatch):
    """The offline world of `_offline_world`, under `tmp_path`, for one test to calibrate."""
    return _offline_world(tmp_path, monkeypatch)


def _calibrate(state, *extra):
    """The arguments of a small calibration: k from 3 to 6 and 20 resamples; the other settings
    are the defaults, five splits of the held-out check among them. A flag in `extra` overrides
    the same flag here, as the last one wins."""
    return [
        "drift",
        "calibrate",
        "--golden-dir",
        str(state.golden),
        "--cache-dir",
        str(state.cache),
        "--pool-dir",
        str(state.pool),
        "--output-dir",
        str(state.output),
        "--k-min",
        "3",
        "--k-max",
        "6",
        "--repeats",
        "20",
        *extra,
    ]


def test_drift_calibrate_defaults():
    args = build_parser().parse_args(["drift", "calibrate"])
    assert (args.windows, args.repeats, args.splits) == (2000, 200, 5)
    assert (args.k_min, args.k_max, args.seed) == (4, 20, 20261027)
    assert args.golden_dir == Path("eval/golden") and args.cache_dir == Path("eval/cache")
    assert args.pool_dir == Path("eval/drift") and args.output_dir == Path("eval/drift")
    for bad in (["--windows", "0"], ["--repeats", "x"], ["--k-min", "-1"], ["--splits", "0"]):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["drift", "calibrate", *bad])


def test_drift_calibrate_writes_a_reference_the_worker_can_load(offline_calibration, capsys):
    state = offline_calibration
    assert main(_calibrate(state)) == 0
    assert _http_levels() == [logging.WARNING] * 2  # no INFO line per Ollama request
    printed = capsys.readouterr().out
    assert "206 questions (200 pool, 3 curated, 3 synthetic)" in printed
    assert "window of 100" in printed and "silhouette" in printed and "p5" in printed
    assert "held-out windows above the threshold (5 splits, 10 fit/held runs" in printed
    assert "about 1 % expected" not in printed
    for name in (REFERENCE_FILE, CENTROIDS_FILE, EMBEDDINGS_FILE, BEST_SIMS_FILE, MANIFEST_FILE):
        assert (state.output / name).is_file(), name
    reference = load_reference(
        state.output,
        index_version=state.index_version,
        embed_model="hashing-1024",
        embed_model_digest="digest-a",
    )
    assert reference.reference_version in printed
    versions = reference.versions
    assert versions["pool_sha256"] == load_finished_pool(state.pool).sha256
    assert versions["golden_curated"] == load_golden(state.golden, suites=["curated"]).version
    assert versions["golden_synthetic"] == load_golden(state.golden, suites=["synthetic"]).version
    assert versions["chunk_fingerprint"] == chunk_fingerprint(calibration_chunks())
    assert versions["ollama_version"] == "0.0.0"
    assert (reference.parameters["repeats"], reference.parameters["splits"]) == (20, 5)
    assert (reference.parameters["k_min"], reference.parameters["k_max"]) == (3, 6)
    assert reference.created_at.endswith("Z")
    # The vectors and the questions they belong to: the pool, then the curated and the
    # synthetic suites; the out-of-scope questions are not part of the reference.
    vectors, sims, manifest = load_reference_embeddings(state.output)
    ids = [entry["id"] for entry in manifest["questions"]]
    expected = [f"pool-{number:04d}" for number in range(1, 201)]
    expected += [f"curated-{number:03d}" for number in range(1, 4)]
    expected += [f"synthetic-{number:03d}" for number in range(1, 4)]
    assert ids == expected and vectors.shape[0] == sims.shape[0] == 206
    assert manifest["pool_sha256"] == versions["pool_sha256"]
    # One embedder, built as the serving one is, and asked the priming query before the questions
    # in that order.
    serving = {
        "ollama_url": "http://127.0.0.1:11434",
        "model": "qwen3-embedding:0.6b",
        "keep_alive": "24h",
        "query_timeout_s": 60.0,
    }
    assert state.built == [("ollama", serving)]
    questions = [calibration_question(number) for number in range(1, 207)]
    assert state.embedders[0].queries == [PRIMING_QUERY, *questions]
    # Calibrating again from the same inputs and seed gives the same reference.
    centroids = (state.output / CENTROIDS_FILE).read_bytes()
    assert main(_calibrate(state)) == 0
    again = load_reference(
        state.output,
        index_version=state.index_version,
        embed_model="hashing-1024",
        embed_model_digest="digest-a",
    )
    assert again.reference_version == reference.reference_version
    assert (state.output / CENTROIDS_FILE).read_bytes() == centroids


@pytest.mark.parametrize("problem", ["missing", "unfinished"])
def test_drift_calibrate_refuses_a_pool_that_is_missing_or_unfinished(
    offline_calibration, capsys, problem
):
    state = offline_calibration
    if problem == "missing":
        (state.pool / POOL_FILE).unlink()
    else:  # the run was started for 300 questions and holds 200
        stats = json.loads((state.pool / STATS_FILE).read_text(encoding="utf-8"))
        stats["config"]["count"] = 300
        (state.pool / STATS_FILE).write_text(json.dumps(stats), encoding="utf-8")
    assert main(_calibrate(state)) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "ragwatch drift pool" in error
    assert state.built == [] and not state.output.exists()  # refused before any model was asked


@pytest.mark.parametrize("problem", ["another model digest", "no cache"])
def test_drift_calibrate_refuses_chunk_vectors_it_cannot_tie_to_the_model(
    offline_calibration, capsys, problem
):
    state = offline_calibration
    if problem == "no cache":
        shutil.rmtree(state.cache)
    else:  # the model was pulled again after the cache was written
        state.digest = "digest-b"
    assert main(_calibrate(state)) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ")
    assert f"ragwatch eval cache-embeddings --output {state.cache.as_posix()}" in error
    assert state.embedders[0].queries == []  # no question was embedded against the wrong chunks
    assert not state.output.exists()


def test_drift_calibrate_refuses_a_model_that_changes_while_it_embeds(offline_calibration, capsys):
    state = offline_calibration
    state.change_digest_after = 10  # the digest changes on the 9th question
    assert main(_calibrate(state)) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ")
    assert "changed while the reference questions were embedded" in error
    assert not state.output.exists()


def test_drift_calibrate_needs_two_windows_of_questions_before_it_embeds_any(
    offline_calibration, capsys
):
    state = offline_calibration
    write_pool(state.pool, 150)  # 150 + 6 golden questions: fewer than the 200 a split needs
    assert main(_calibrate(state)) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "at least 200" in error
    assert state.built == [] and not state.output.exists()


def test_drift_calibrate_exit_codes_for_invalid_input(offline_calibration, capsys):
    state = offline_calibration
    refused = {
        "2000": ["--windows", "1999"],
        "repeats": ["--repeats", "1"],
        "k_max": ["--k-min", "9", "--k-max", "8"],
        "splits": ["--splits", "4"],
        "curated": ["--golden-dir", str(state.golden.parent / "missing")],
    }
    for word, extra in refused.items():
        assert main(_calibrate(state, *extra)) == 2, word
        error = capsys.readouterr().err
        assert error.startswith("error: ") and word in error, (word, error)
        assert state.built == [] and not state.output.exists()  # nothing was loaded or written


def _canonical(document):
    """A reference record as `drift recheck` writes it: indented, sorted, LF, one final newline."""
    return json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _read_record(directory):
    return json.loads((directory / REFERENCE_FILE).read_bytes().decode("utf-8"))


def _differing(before, after):
    """The keys at which two JSON objects differ, sorted."""
    return sorted(key for key in set(before) | set(after) if before.get(key) != after.get(key))


def _recheck(state, *extra):
    """The arguments of a recheck of the reference in `state.output`, with the pool and the golden
    directory it was calibrated from. A flag in `extra` overrides the same flag here."""
    return [
        "drift",
        "recheck",
        "--output-dir",
        str(state.output),
        "--pool-dir",
        str(state.pool),
        "--golden-dir",
        str(state.golden),
        *extra,
    ]


@pytest.fixture(scope="module")
def calibrated_world(tmp_path_factory):
    """One calibration of the offline world, shared by the recheck tests, which each work on a
    copy of it so that none of them changes what the others read. The calibration quiets the HTTP
    client's loggers, and the function-scoped `http_log_levels` cannot wrap a module-scoped
    fixture, so the levels are put back here."""
    loggers = [logging.getLogger(name) for name in ("httpx", "httpcore")]
    levels = [logger.level for logger in loggers]
    try:
        with pytest.MonkeyPatch.context() as patch:
            state = _offline_world(tmp_path_factory.mktemp("calibrated"), patch)
            assert main(_calibrate(state)) == 0
    finally:
        for logger, level in zip(loggers, levels, strict=True):
            logger.setLevel(level)
    return state


@pytest.fixture
def copied(calibrated_world, tmp_path):
    """A copy of the calibrated reference, with its pool and golden directories, for one test."""
    state = SimpleNamespace(
        pool=tmp_path / "drift", golden=tmp_path / "golden", output=tmp_path / "reference"
    )
    for name in ("pool", "golden", "output"):
        shutil.copytree(getattr(calibrated_world, name), getattr(state, name))
    return state


def test_drift_recheck_reproduces_the_checks_of_the_calibration(calibrated_world, copied, capsys):
    fresh = _read_record(calibrated_world.output)
    capsys.readouterr()
    assert main(_recheck(copied)) == 0
    printed = capsys.readouterr().out
    rechecked = _read_record(copied.output)
    assert rechecked["checks"] == fresh["checks"]
    assert rechecked["reference_version"] == fresh["reference_version"]
    assert fresh["reference_version"] in printed
    assert "held-out windows above the threshold (5 splits, 10 fit/held runs" in printed


def test_drift_recheck_rewrites_only_the_checks_and_the_split_count(
    calibrated_world, copied, capsys
):
    fresh = _read_record(calibrated_world.output)
    path = copied.output / REFERENCE_FILE
    stale = _read_record(copied.output)
    stale["checks"] = {"split_half": {"method": "earlier", "splits": 1, "windows": 2000}}
    stale["parameters"]["splits"] = 3
    path.write_text(_canonical(stale), encoding="utf-8")
    before = _read_record(copied.output)
    assert main(_recheck(copied)) == 0
    text = path.read_bytes().decode("utf-8")
    after = json.loads(text)
    assert text == _canonical(after)
    assert _differing(before, after) == ["checks", "parameters"]
    assert _differing(before["parameters"], after["parameters"]) == ["splits"]
    assert after["checks"] == fresh["checks"]
    assert after["parameters"]["splits"] == 5


def test_drift_recheck_writes_canonical_text_and_a_second_run_changes_no_byte(copied, capsys):
    path = copied.output / REFERENCE_FILE
    assert main(_recheck(copied)) == 0
    first = path.read_bytes()
    assert first.decode("utf-8") == _canonical(json.loads(first.decode("utf-8")))
    assert main(_recheck(copied)) == 0
    assert path.read_bytes() == first


def test_drift_recheck_refuses_a_damaged_record_and_leaves_it_untouched(copied, capsys):
    path = copied.output / REFERENCE_FILE
    document = _read_record(copied.output)
    document["thresholds"]["30"]["js_topic"]["value"] = float("nan")
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")  # NaN is written as NaN
    before = path.read_bytes()
    assert main(_recheck(copied)) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "ragwatch drift calibrate" in error
    assert path.read_bytes() == before


def test_drift_recheck_refuses_a_pool_with_another_hash_and_leaves_the_record_untouched(
    copied, capsys
):
    path = copied.output / REFERENCE_FILE
    pool_file = copied.pool / POOL_FILE
    pool_file.write_bytes(pool_file.read_bytes().replace(b"What", b"Which", 1))
    before = path.read_bytes()
    assert main(_recheck(copied)) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "pool_sha256" in error
    assert path.read_bytes() == before


def test_drift_recheck_refuses_a_record_that_lacks_a_parameter(copied, capsys):
    path = copied.output / REFERENCE_FILE
    document = _read_record(copied.output)
    del document["parameters"]["k_min"]
    path.write_text(_canonical(document), encoding="utf-8")
    before = path.read_bytes()
    assert main(_recheck(copied)) == 2
    error = capsys.readouterr().err
    # A DriftReferenceError names the record and the field; a bare KeyError would not.
    assert error.startswith("error: ") and "drift reference" in error and "k_min" in error
    assert path.read_bytes() == before


def test_drift_recheck_refuses_fewer_than_five_splits(copied, capsys):
    path = copied.output / REFERENCE_FILE
    before = path.read_bytes()
    assert main(_recheck(copied, "--splits", "4")) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "splits" in error
    assert path.read_bytes() == before


def test_drift_recheck_refuses_golden_questions_that_changed(copied, capsys):
    path = copied.output / REFERENCE_FILE
    curated = copied.golden / "curated.jsonl"
    curated.write_bytes(curated.read_bytes().replace(b"What", b"Which", 1))
    before = path.read_bytes()
    assert main(_recheck(copied)) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "curated" in error
    assert path.read_bytes() == before


def test_drift_recheck_refuses_a_question_whose_text_differs_from_its_manifest(copied, capsys):
    path = copied.output / REFERENCE_FILE
    manifest_path = copied.output / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_bytes().decode("utf-8"))
    manifest["questions"][0]["text_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    before = path.read_bytes()
    assert main(_recheck(copied)) == 2
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "pool-0001" in error
    assert path.read_bytes() == before


def test_drift_recheck_builds_neither_the_embedder_nor_the_settings_nor_the_corpus(
    copied, monkeypatch, capsys
):
    def refuse(*args, **kwargs):
        raise AssertionError("drift recheck must not build an embedder, Settings or the corpus")

    for name in ("make_embedder", "OllamaQuestionWriter", "Settings", "load_corpus_chunks"):
        monkeypatch.setattr(drift_command, name, refuse)
    assert main(_recheck(copied)) == 0
