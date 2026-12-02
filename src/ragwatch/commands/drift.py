"""`ragwatch drift pool|calibrate|recheck`: the synthetic reference pool, the calibrated drift
reference and the held-out check of a saved reference (design §9)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from ragwatch.commands import drift_scenario
from ragwatch.config import Settings
from ragwatch.corpus.chunk import ChunkerConfig
from ragwatch.corpus.manifest import CorpusIntegrityError
from ragwatch.drift.calibrate import (
    MIN_SPLITS,
    REFERENCE_GOLDEN_SUITES,
    CalibratedReference,
    CalibrationSettings,
    ReferenceQuestion,
    build_reference,
    embed_questions,
    reference_inputs,
    reference_questions,
    require_enough_questions,
    require_groups,
    split_check,
)
from ragwatch.drift.pool import (
    DEFAULT_SEED,
    PoolConfig,
    PoolError,
    ServingActivity,
    atomic_write_text,
    generate_pool,
    load_finished_pool,
    wait_for_quiet_api,
)
from ragwatch.drift.reference import (
    CALIBRATE_COMMAND,
    CALIBRATED_SIZES,
    MANIFEST_FILE,
    REFERENCE_FILE,
    STATISTICS,
    DriftReferenceError,
    dump_reference_document,
    load_reference,
    load_reference_embeddings,
    read_reference_record,
    save_reference,
)
from ragwatch.evaluation.cache import (
    EmbeddingsCacheError,
    query_sha256,
    refresh_command,
    reusable_chunk_vectors,
)
from ragwatch.evaluation.dataset import load_golden
from ragwatch.evaluation.synth import OllamaQuestionWriter
from ragwatch.index.build import chunk_fingerprint, compute_index_version, load_corpus_chunks
from ragwatch.index.embed import EmbeddingError, make_embedder

DEFAULT_API_URL = "http://127.0.0.1:8100"  # the compose api on the host
SPLITS_HELP = f"group-wise random halves of the held-out check, at least {MIN_SPLITS}"
# A step that an earlier command had to finish (the pool, the chunk-vector cache) or an
# embedding service that failed exits 1. Invalid input exits 2: ValueError covers DatasetError
# and settings validation, OSError a missing or unwritable file.
_FAILURES = (PoolError, EmbeddingError, EmbeddingsCacheError)
_INVALID_INPUT = (CorpusIntegrityError, OSError, ValueError)


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive number of seconds") from exc
    if not 0 < seconds < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return seconds


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("drift", help="calibrate and exercise query drift detection")
    actions = parser.add_subparsers(dest="action", required=True)
    pool = actions.add_parser(
        "pool",
        help="generate the synthetic reference pool, resuming after its last complete batch",
    )
    pool.add_argument("--count", type=_positive_int, default=1000)
    pool.add_argument("--batch-size", type=_positive_int, default=100)
    pool.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="the golden synthetic suite used 20260930"
    )
    pool.add_argument(
        "--max-visits", type=_positive_int, default=8, help="visits of each chunk at most"
    )
    pool.add_argument("--golden-dir", type=Path, default=Path("eval/golden"))
    pool.add_argument("--output-dir", type=Path, default=Path("eval/drift"))
    pool.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help="pause between batches while this api serves questions; empty disables the check",
    )
    pool.add_argument(
        "--quiet-seconds",
        type=_positive_seconds,
        default=60.0,
        help="a pause lasts until the api served no question for this long",
    )
    pool.set_defaults(handler=_pool)
    defaults = CalibrationSettings()
    calibrate = actions.add_parser(
        "calibrate",
        help="embed the reference questions and calibrate the drift thresholds "
        "(needs the pool and the chunk-vector cache)",
    )
    calibrate.add_argument(
        "--windows",
        type=_positive_int,
        default=defaults.windows,
        help="bootstrap windows per window size; at least %(default)s",
    )
    calibrate.add_argument(
        "--repeats",
        type=_positive_int,
        default=defaults.repeats,
        help="resamples of the null that give the uncertainty of each threshold",
    )
    calibrate.add_argument(
        "--splits", type=_positive_int, default=defaults.splits, help=SPLITS_HELP
    )
    calibrate.add_argument("--k-min", type=_positive_int, default=defaults.k_min)
    calibrate.add_argument("--k-max", type=_positive_int, default=defaults.k_max)
    calibrate.add_argument("--seed", type=int, default=defaults.seed)
    calibrate.add_argument("--golden-dir", type=Path, default=Path("eval/golden"))
    calibrate.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("eval/cache"),
        help="the chunk vectors of the active index, from: ragwatch eval cache-embeddings",
    )
    calibrate.add_argument(
        "--pool-dir", type=Path, default=Path("eval/drift"), help="the finished reference pool"
    )
    calibrate.add_argument("--output-dir", type=Path, default=Path("eval/drift"))
    calibrate.set_defaults(handler=_calibrate)
    recheck = actions.add_parser(
        "recheck",
        help="run the held-out check again on a saved reference, from its files alone (no Ollama); "
        "rewrites only checks and parameters.splits of reference.json",
    )
    recheck.add_argument("--splits", type=_positive_int, default=defaults.splits, help=SPLITS_HELP)
    recheck.add_argument(
        "--pool-dir",
        type=Path,
        default=Path("eval/drift"),
        help="the finished reference pool the reference was calibrated from",
    )
    recheck.add_argument(
        "--golden-dir",
        type=Path,
        default=Path("eval/golden"),
        help="the golden suites the reference was calibrated from",
    )
    recheck.add_argument(
        "--output-dir", type=Path, default=Path("eval/drift"), help="the saved reference"
    )
    recheck.set_defaults(handler=_recheck)

    drift_scenario.register(actions)


def _one_error_line(action: Callable[[argparse.Namespace], int], args: argparse.Namespace) -> int:
    """Run `action`: a failure of a step it depends on exits 1 and invalid input exits 2, each
    with one `error:` line."""
    try:
        return action(args)
    except _FAILURES as exc:
        code, message = 1, str(exc)
    except _INVALID_INPUT as exc:
        code, message = 2, str(exc)
    print(f"error: {' '.join(message.split())}", file=sys.stderr)
    return code


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{key} {value}" for key, value in counts.items()) or "none"


def _pool(args: argparse.Namespace) -> int:
    return _one_error_line(_generate_pool, args)


def _generate_pool(args: argparse.Namespace) -> int:
    settings = Settings()
    for name in ("httpx", "httpcore"):  # one INFO line per Ollama request otherwise
        logging.getLogger(name).setLevel(logging.WARNING)
    _, chunks = load_corpus_chunks(settings.corpus_dir, ChunkerConfig())
    golden = load_golden(args.golden_dir)  # every suite: each question is a duplicate to avoid
    config = PoolConfig(
        count=args.count, batch_size=args.batch_size, seed=args.seed, max_visits=args.max_visits
    )
    # The serving keep_alive, so that generation never shortens how long the models stay loaded.
    writer = OllamaQuestionWriter(
        settings.ollama_url, settings.ollama_model, keep_alive=settings.ollama_keep_alive
    )
    embedder = make_embedder(
        settings.embedder,
        ollama_url=settings.ollama_url,
        model=settings.embed_model,
        keep_alive=settings.ollama_keep_alive,
        query_timeout_s=60.0,
    )
    before_batch = None
    if args.api_url:
        activity = ServingActivity(args.api_url)
        before_batch = wait_for_quiet_api(activity.asks, quiet_s=args.quiet_seconds)

    def report(entry: dict) -> None:
        first, last = entry["ids"]
        print(
            f"batch {entry['batch']}: {first}..{last}, {entry['questions']} questions from "
            f"{sum(entry['attempts'].values())} attempts ({_counts(entry['attempts'])}) in "
            f"{entry['seconds']:.0f} s, paused {entry['paused_seconds']:.0f} s; rejections: "
            f"{_counts(entry['rejections'])}; shortfall: {_counts(entry['shortfall'])}",
            flush=True,
        )

    started = time.perf_counter()
    result = generate_pool(
        args.output_dir,
        chunks,
        golden.questions,
        writer,
        embedder,
        config,
        provenance={"writer_model": settings.ollama_model, "embedding_model": embedder.model},
        before_batch=before_batch,
        on_batch=report,
    )
    totals: dict[str, dict[str, int]] = {"attempts": {}, "rejections": {}}
    for entry in result.batches:
        for key, counts in totals.items():
            for name, value in entry[key].items():
                counts[name] = counts.get(name, 0) + value
    print(
        f"reference pool in {args.output_dir.as_posix()}: {len(result.rows)} questions, "
        f"{result.generated_batches} batches generated now in "
        f"{time.perf_counter() - started:.0f} s; all batches: attempts "
        f"{_counts(totals['attempts'])}; rejections {_counts(totals['rejections'])}"
    )
    return 0


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _calibrate(args: argparse.Namespace) -> int:
    return _one_error_line(_calibrate_reference, args)


def _calibrate_reference(args: argparse.Namespace) -> int:
    """Embed the reference questions with the serving embedder, calibrate, and write the
    reference. Everything that can be refused without a model is checked before the embedder is
    built: the settings, the pool, the golden suites, the number of questions and their source
    groups."""
    settings = Settings()
    for name in ("httpx", "httpcore"):  # one INFO line per Ollama request otherwise
        logging.getLogger(name).setLevel(logging.WARNING)
    calibration = CalibrationSettings(
        windows=args.windows,
        repeats=args.repeats,
        seed=args.seed,
        k_min=args.k_min,
        k_max=args.k_max,
        splits=args.splits,
    )
    pool = load_finished_pool(args.pool_dir)
    golden = {
        suite: load_golden(args.golden_dir, suites=[suite]) for suite in REFERENCE_GOLDEN_SUITES
    }
    questions = reference_questions(pool.rows, golden)
    require_enough_questions(len(questions))
    require_groups(questions)
    config = ChunkerConfig()
    manifest, chunks = load_corpus_chunks(settings.corpus_dir, config)
    embedder = make_embedder(
        settings.embedder,
        ollama_url=settings.ollama_url,
        model=settings.embed_model,
        keep_alive=settings.ollama_keep_alive,
        query_timeout_s=60.0,
    )
    index_version = compute_index_version(manifest.sha(), config, embedder.model, chunks)
    fingerprint = chunk_fingerprint(chunks)
    provenance = embedder.provenance()
    reused = reusable_chunk_vectors(
        args.cache_dir,
        index_version=index_version,
        chunk_fingerprint=fingerprint,
        model=embedder.model,
        n_chunks=len(chunks),
        provenance=provenance,
    )
    if reused is None:  # no proof that this model digest embedded the chunks
        raise EmbeddingsCacheError(
            f"{args.cache_dir.as_posix()} holds no chunk vectors of index {index_version} embedded "
            f"by {embedder.model} {provenance['model_digest']}, so the questions cannot be "
            f"compared with them; refresh it with: {refresh_command(args.cache_dir)}"
        )
    chunk_vectors, _ = reused
    started = time.perf_counter()
    vectors = embed_questions(embedder, questions, provenance=provenance)
    embedded_in = time.perf_counter() - started
    versions = {
        "index_version": index_version,
        "chunk_fingerprint": fingerprint,
        "embed_model": embedder.model,
        "embed_model_digest": provenance["model_digest"],
        "ollama_version": provenance["ollama_version"],
        "pool_sha256": pool.sha256,
        **{f"golden_{suite}": golden[suite].version for suite in REFERENCE_GOLDEN_SUITES},
    }
    started = time.perf_counter()
    result = build_reference(
        questions, vectors, chunk_vectors, calibration, versions=versions, created_at=_utc_now()
    )
    save_reference(
        args.output_dir,
        result.reference,
        embeddings=result.embeddings,
        best_sims=result.best_sims,
        manifest=result.manifest,
        checks=result.checks,
    )
    _report_calibration(
        args.output_dir, questions, result, embedded_in, time.perf_counter() - started
    )
    return 0


def _report_calibration(
    directory: Path,
    questions: list[ReferenceQuestion],
    result: CalibratedReference,
    embedded_in: float,
    calibrated_in: float,
) -> None:
    """The k curve, the 5th percentile, every threshold with its standard error and the rates of
    the held-out check, one line each."""
    reference = result.reference
    suites = (("reference_pool", "pool"), ("curated", "curated"), ("synthetic", "synthetic"))
    mix = ", ".join(
        f"{sum(item.suite == suite for item in questions)} {label}" for suite, label in suites
    )
    print(
        f"drift reference {reference.reference_version} written to {directory.as_posix()}: "
        f"{len(questions)} questions ({mix}), embedded in {embedded_in:.0f} s, calibrated in "
        f"{calibrated_in:.0f} s"
    )
    versions = reference.versions
    print(
        f"index {versions['index_version']}, model {versions['embed_model']} "
        f"{versions['embed_model_digest']}, Ollama {versions['ollama_version']}, "
        f"pool {str(versions['pool_sha256'])[:12]}"
    )
    curve = ", ".join(f"{entry['k']} {entry['silhouette']:.3f}" for entry in reference.k_curve)
    print(f"k {reference.k}, silhouette {reference.silhouette:.3f}; silhouette by k: {curve}")
    print(
        f"p5 of the best chunk similarity {reference.p5:.4f}; "
        f"questions per cluster {[int(count) for count in reference.histogram]}"
    )
    for n in sorted(reference.thresholds):
        entries = reference.thresholds[n]
        print(
            f"window of {n}: "
            + ", ".join(
                f"{name} > {entries[name]['value']:.4f} (se {entries[name]['se']:.4f})"
                for name in STATISTICS
            )
        )
    _report_held_out(result.checks["split_half"])


def _report_held_out(held_out: Mapping) -> None:
    """The alert rates of the held-out check: the mean and the maximum over its runs, one line
    for each window size."""
    print(
        f"held-out windows above the threshold ({held_out['splits']} splits, {held_out['runs']} "
        f"fit/held runs, {held_out['windows']} windows per run and size; mean and max over the "
        "runs):"
    )
    for n in sorted(held_out["rates"], key=int):
        rates = held_out["rates"][n]
        shares = [
            f"{name} mean {100 * rates[name]['mean']:.2f} % max {100 * rates[name]['max']:.2f} %"
            for name in STATISTICS
        ]
        print(f"window of {n}: " + ", ".join(shares))


def _recheck(args: argparse.Namespace) -> int:
    return _one_error_line(_recheck_reference, args)


def _refusal(directory: Path, problem: str) -> DriftReferenceError:
    """A refusal in the form `load_reference` uses: it names the reference and the command that
    rebuilds it."""
    return DriftReferenceError(
        f"drift reference {directory.as_posix()}: {problem}; rebuild it with: {CALIBRATE_COMMAND}"
    )


def _whole_number(directory: Path, record: Mapping, section: str, name: str) -> int:
    """`record[section][name]`, which must be an integer."""
    values = record.get(section)
    value = values.get(name) if isinstance(values, dict) else None
    if not isinstance(value, int) or isinstance(value, bool):
        raise _refusal(directory, f"{REFERENCE_FILE} has no integer {section}.{name}")
    return value


def _recheck_reference(args: argparse.Namespace) -> int:
    """Run the held-out check again on a saved reference and rewrite `checks` and
    `parameters.splits` of its `reference.json`, nothing else, so `reference_version` stays.

    It works from the saved files alone: the record, the query vectors and best chunk
    similarities, the pool and the golden suites. It builds no embedder and reads neither the
    settings nor the corpus. The record is checked against itself (`load_reference` with the
    versions it stores), not against the live index, and the pool and the golden suites must be
    the ones it was calibrated from. Every check of the inputs comes before the one write, which
    replaces `reference.json`; after it the file is loaded again and its `reference_version`
    must be the one it had.
    """
    directory = args.output_dir
    CalibrationSettings(splits=args.splits)  # too few splits are refused before a file is read
    started = time.perf_counter()
    record = read_reference_record(directory)
    versions = record.get("versions")
    if not isinstance(versions, dict):
        raise _refusal(directory, f"{REFERENCE_FILE} has no versions")
    reference = load_reference(
        directory,
        index_version=versions.get("index_version"),
        embed_model=versions.get("embed_model"),
        embed_model_digest=versions.get("embed_model_digest"),
    )
    embeddings, best_sims, manifest = load_reference_embeddings(directory)
    pool = load_finished_pool(args.pool_dir)
    for holder, recorded in (
        (REFERENCE_FILE, versions.get("pool_sha256")),
        (MANIFEST_FILE, manifest.get("pool_sha256")),
    ):
        if pool.sha256 != recorded:
            raise _refusal(
                directory,
                f"the pool in {args.pool_dir.as_posix()} has pool_sha256 {pool.sha256[:12]}, not "
                f"the {str(recorded)[:12]} that {holder} records",
            )
    golden = {}
    for suite in REFERENCE_GOLDEN_SUITES:
        golden[suite] = load_golden(args.golden_dir, suites=[suite])
        recorded = versions.get(f"golden_{suite}")
        if golden[suite].version != recorded:
            raise _refusal(
                directory,
                f"the {suite} golden questions in {args.golden_dir.as_posix()} are version "
                f"{golden[suite].version[:12]}, not the {str(recorded)[:12]} (golden_{suite}) "
                "that the reference was calibrated from",
            )
    questions = reference_questions(pool.rows, golden)
    listed = manifest["questions"]
    if len(questions) != len(listed):
        raise _refusal(
            directory,
            f"the pool and the golden suites give {len(questions)} questions, "
            f"{MANIFEST_FILE} lists {len(listed)}",
        )
    for number, (item, entry) in enumerate(zip(questions, listed, strict=True)):
        if not isinstance(entry, dict) or (entry.get("id"), entry.get("suite")) != (
            item.id,
            item.suite,
        ):
            raise _refusal(
                directory,
                f"question {number} is {item.id} ({item.suite}) in the pool and the golden "
                f"suites, not what {MANIFEST_FILE} lists",
            )
        if entry.get("text_sha256") != query_sha256(item.question):
            raise _refusal(
                directory,
                f"the text of question {item.id} is not the one that was embedded "
                f"({MANIFEST_FILE} holds another text_sha256)",
            )
    require_enough_questions(len(questions))
    points, stored, spanish, groups = reference_inputs(questions, embeddings, best_sims)
    parameters = record.get("parameters")
    if not isinstance(parameters, dict):
        raise _refusal(directory, f"{REFERENCE_FILE} has no parameters")
    if parameters.get("sizes") != list(CALIBRATED_SIZES):
        raise _refusal(
            directory,
            f"parameters.sizes is {parameters.get('sizes')!r}, not the calibrated sizes "
            f"{list(CALIBRATED_SIZES)}",
        )
    checks = {
        "split_half": split_check(
            points,
            stored,
            spanish,
            groups,
            k_min=_whole_number(directory, record, "parameters", "k_min"),
            k_max=_whole_number(directory, record, "parameters", "k_max"),
            seed=_whole_number(directory, record, "seeds", "split_check"),
            sizes=CALIBRATED_SIZES,
            windows=_whole_number(directory, record, "parameters", "windows"),
            splits=args.splits,
            smoothing=reference.smoothing,
        )
    }
    record["checks"] = checks
    parameters["splits"] = args.splits
    atomic_write_text(directory / REFERENCE_FILE, dump_reference_document(record))
    reloaded = load_reference(
        directory,
        index_version=versions.get("index_version"),
        embed_model=versions.get("embed_model"),
        embed_model_digest=versions.get("embed_model_digest"),
    )
    if reloaded.reference_version != reference.reference_version:
        raise _refusal(
            directory,
            f"reference_version is {reloaded.reference_version} after the rewrite, it was "
            f"{reference.reference_version}",
        )
    print(
        f"drift reference {reloaded.reference_version} rechecked in {directory.as_posix()}: "
        f"{len(questions)} questions, held-out check rewritten in "
        f"{time.perf_counter() - started:.0f} s"
    )
    _report_held_out(checks["split_half"])
    return 0
