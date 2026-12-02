"""`ragwatch eval`: retrieval and answer evaluation on the pinned corpus, with MLflow tracking,
offline embeddings, the baseline gate and the results tables."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import yaml

from ragwatch.config import Settings
from ragwatch.corpus.chunk import Chunk, ChunkerConfig
from ragwatch.corpus.manifest import CorpusIntegrityError
from ragwatch.evaluation.answers import (
    AnswerEvaluationError,
    answer_report,
    check_suite_names,
    evaluate_answers,
    limit_questions,
    warm_up,
)
from ragwatch.evaluation.cache import (
    CachedEmbedder,
    load_embeddings_cache,
    reusable_chunk_vectors,
    write_embeddings_cache,
)
from ragwatch.evaluation.dataset import GoldenQuestion, load_golden, validate_labels
from ragwatch.evaluation.gate import baseline_from_report, compare_retrieval
from ragwatch.evaluation.run import (
    DegradedRetrievalError,
    cached_embeddings,
    embed_chunks,
    in_memory_retriever,
    run_in_memory,
    store_embeddings,
)
from ragwatch.evaluation.synth import OllamaQuestionWriter, synthesize
from ragwatch.evaluation.table import render_table
from ragwatch.evaluation.tracking import (
    ANSWERS_EXPERIMENT,
    EvaluationRuns,
    answer_report_metrics,
)
from ragwatch.generation.prompts import load_prompt
from ragwatch.index.build import chunk_fingerprint, compute_index_version, load_corpus_chunks
from ragwatch.index.embed import Embedder, EmbeddingError, make_embedder
from ragwatch.observability.push import answers_push, eval_run_pushes, push_metrics
from ragwatch.pipeline import RagPipeline
from ragwatch.request_log import NullRequestLog
from ragwatch.retrieval.config import config_sha256, load_retrieval_config
from ragwatch.services import build_router, reranker_from
from ragwatch.tracking.mlflow import MlflowClient, TrackingError

# The providers an answer run can measure; the fake provider is for tests and CI smoke runs.
ANSWER_PROVIDERS = ("ollama", "omniroute", "nim")


def positive_seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive number of seconds") from exc
    if not 0 < seconds < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return seconds


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("eval", help="evaluate retrieval against golden questions")
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="run local retrieval ablations")
    run.add_argument("--golden-dir", type=Path, default=Path("eval/golden"))
    run.add_argument("--suite", action="append", help="suite name; repeat to combine suites")
    run.add_argument(
        "--retriever",
        choices=["bm25", "dense", "hybrid", "hybrid-minilm", "all"],
        default="bm25",
    )
    run.add_argument(
        "--retrieval-config",
        type=Path,
        help="retrieval config file (default: RAGWATCH_RETRIEVAL_CONFIG, else "
        "config/retrieval.yaml)",
    )
    run.add_argument(
        "--rerank-timeout-s",
        type=positive_seconds,
        default=20.0,
        help="hybrid-minilm rerank timeout (default 20; serving uses timeouts_s.rerank)",
    )
    run.add_argument(
        "--embeddings-cache",
        type=Path,
        help="score from this offline embeddings cache (written by cache-embeddings) without "
        "calling the embedding service",
    )
    tracking = run.add_mutually_exclusive_group()
    tracking.add_argument(
        "--mlflow-url",
        help="log one MLflow run per retriever to this tracking server (default: "
        "RAGWATCH_MLFLOW_URL; unset or empty means no tracking)",
    )
    tracking.add_argument(
        "--no-mlflow", action="store_true", help="do not track, whatever RAGWATCH_MLFLOW_URL says"
    )
    run.add_argument("--output", type=Path, help="write the JSON report to this path")
    run.set_defaults(handler=_run)
    answers = actions.add_parser(
        "answers",
        help="answer golden questions through the serving pipeline and score citations, "
        "refusals, latency and cost",
    )
    answers.add_argument("--golden-dir", type=Path, default=Path("eval/golden"))
    answers.add_argument(
        "--suite",
        action="append",
        help="suite name; repeat to combine suites (default: curated and out_of_scope)",
    )
    answers.add_argument(
        "--provider",
        choices=ANSWER_PROVIDERS,
        help="the one provider to measure, without failover (default: "
        "RAGWATCH_PRIMARY_PROVIDER). OmniRoute needs RAGWATCH_OMNIROUTE_API_KEY. "
        "NIM needs NVIDIA_API_KEY or RAGWATCH_NIM_API_KEY.",
    )
    answers.add_argument(
        "--retrieval-config",
        type=Path,
        help="retrieval and generation config file (default: RAGWATCH_RETRIEVAL_CONFIG, else "
        "config/retrieval.yaml)",
    )
    answers.add_argument(
        "--embeddings-cache",
        type=Path,
        help="retrieve with the vectors of this offline embeddings cache (written by "
        "cache-embeddings) without calling the embedding service",
    )
    answer_tracking = answers.add_mutually_exclusive_group()
    answer_tracking.add_argument(
        "--mlflow-url",
        help="log the run to this tracking server (default: RAGWATCH_MLFLOW_URL; unset or "
        "empty means no tracking)",
    )
    answer_tracking.add_argument(
        "--no-mlflow", action="store_true", help="do not track, whatever RAGWATCH_MLFLOW_URL says"
    )
    answers.add_argument("--output", type=Path, help="write the JSON report to this path")
    answers.add_argument(
        "--limit",
        type=positive_int,
        help="answer only the first N questions of each suite (smoke runs)",
    )
    answers.set_defaults(handler=_answers)
    gate = actions.add_parser("gate", help="compare a retrieval run with an approved baseline")
    gate.add_argument("--run", type=Path, required=True)
    gate.add_argument("--baseline", type=Path, required=True)
    gate.add_argument(
        "--allow-config-change",
        action="store_true",
        help="compare across a different config_sha256: an intentional change, reviewed in the "
        "pull request that updates the baseline",
    )
    gate.add_argument(
        "--allow-retriever-change",
        action="store_true",
        help="compare across a different retriever, as the CI self-test does",
    )
    gate.set_defaults(handler=_gate)
    cache = actions.add_parser(
        "cache-embeddings", help="write chunk and question embeddings for offline evaluation"
    )
    cache.add_argument("--golden-dir", type=Path, default=Path("eval/golden"))
    cache.add_argument("--output", type=Path, default=Path("eval/cache"))
    cache.set_defaults(handler=_cache_embeddings)
    baseline = actions.add_parser(
        "baseline", help="write the approved baseline from a retrieval run logged to MLflow"
    )
    baseline.add_argument("--run", type=Path, required=True)
    baseline.add_argument("--output", type=Path, default=Path("eval/baseline.json"))
    baseline.set_defaults(handler=_baseline)
    table = actions.add_parser("table", help="render retrieval reports as a markdown table")
    table.add_argument("runs", nargs="+", type=Path, metavar="RUN.json")
    table.set_defaults(handler=_table)
    synth = actions.add_parser("synth", help="generate a filtered synthetic golden suite")
    synth.add_argument("--count", type=positive_int, default=100)
    synth.add_argument("--seed", type=int, default=20260930)
    synth.add_argument("--output", type=Path, default=Path("eval/golden/synthetic.jsonl"))
    synth.add_argument("--overwrite", action="store_true")
    synth.set_defaults(handler=_synth)


def _gate(args: argparse.Namespace) -> int:
    try:
        current = json.loads(args.run.read_text(encoding="utf-8"))
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        result = compare_retrieval(
            current,
            baseline,
            allow_config_change=args.allow_config_change,
            allow_retriever_change=args.allow_retriever_change,
        )
    # Malformed input exits 2, never the regression code 1. ValueError covers invalid JSON,
    # UTF-8 errors, integers over Python's digit limit and GateError; RecursionError covers
    # deeply nested JSON.
    except (OSError, RecursionError, ValueError) as exc:
        print(f"evaluation gate: {exc}", file=sys.stderr)
        return 2
    if result.config_changes:
        changes = " and ".join(result.config_changes)
        print(f"note: compared despite a different {changes}, as allowed", file=sys.stderr)
    print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    return 0 if result.passed else 1


def _synth(args: argparse.Namespace) -> int:
    if args.output.exists() and not args.overwrite:
        print(f"synthetic suite already exists: {args.output}; pass --overwrite", file=sys.stderr)
        return 2
    settings = Settings()
    _, chunks = load_corpus_chunks(settings.corpus_dir, ChunkerConfig())
    embedder = _embedder(settings)
    result = synthesize(
        chunks,
        OllamaQuestionWriter(settings.ollama_url, settings.ollama_model),
        embedder,
        count=args.count,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result.rows)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        check_path = Path(temporary) / "synthetic.jsonl"
        check_path.write_text(content, encoding="utf-8", newline="\n")
        validate_labels(load_golden(check_path.parent), chunks)
    partial = args.output.with_suffix(args.output.suffix + ".tmp")
    partial.write_text(content, encoding="utf-8", newline="\n")  # LF on every platform
    partial.replace(args.output)
    print(
        f"synthetic suite written to {args.output}: {len(result.rows)} questions, "
        f"attempts={result.attempts}, rejections={result.rejections}"
    )
    return 0


# Invalid input. ValueError covers DatasetError (golden set and labels), EmbeddingsCacheError,
# GateError, retrieval config values, an invalid MLflow URL and settings validation; OSError
# covers missing inputs and an unwritable output; RecursionError covers deeply nested JSON.
_INVALID_INPUT = (CorpusIntegrityError, OSError, RecursionError, ValueError, yaml.YAMLError)


def _one_error_line(
    action: Callable[[argparse.Namespace], int],
    args: argparse.Namespace,
    failures: tuple[type[Exception], ...] = (),
) -> int:
    """Run `action`: `failures` exit 1 and invalid input exits 2, each with one `error:` line."""
    try:
        return action(args)
    except failures as exc:
        code, message = 1, str(exc)
    except _INVALID_INPUT as exc:
        code, message = 2, str(exc)
    print(f"error: {' '.join(message.split())}", file=sys.stderr)
    return code


def _run(args: argparse.Namespace) -> int:
    """Invalid input exits 2; degraded retrieval, a report that cannot be written after the
    evaluation and a tracking failure exit 1."""
    return _one_error_line(_evaluate, args, (DegradedRetrievalError, ReportError, TrackingError))


def _embedder(settings: Settings) -> Embedder:
    """The configured embedder, with the 60 s query timeout of offline evaluation."""
    return make_embedder(
        settings.embedder,
        ollama_url=settings.ollama_url,
        model=settings.embed_model,
        keep_alive=settings.ollama_keep_alive,
        query_timeout_s=60.0,
    )


def _tracking_url(args: argparse.Namespace, settings: Settings) -> str | None:
    """The tracking server, if any: --no-mlflow or an empty URL turns tracking off."""
    if args.no_mlflow:
        return None
    url = args.mlflow_url if args.mlflow_url is not None else settings.mlflow_url
    return url or None


def _check_output(path: Path | None) -> None:
    """Make sure, before anything is evaluated, that the report can be written to `path`.

    Its directory is created. A directory, or a file that cannot be opened for writing, raises
    OSError (invalid input). A file that did not exist is removed again.
    """
    if path is None:
        return
    if path.is_dir():
        raise IsADirectoryError(f"--output {path} is a directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    with path.open("ab"):
        pass
    if not existed:
        path.unlink()


def _vectors(
    cache_dir: Path | None,
    embedder: Embedder | None,
    chunks: Sequence[Chunk],
    index_version: str,
    questions: Sequence[GoldenQuestion],
) -> tuple[Embedder | None, np.ndarray | None, str | dict]:
    """The query embedder, the chunk vectors and their provenance (`embeddings` in reports).

    From an embeddings cache, its vectors only: the configured embedder names the model and is
    never called. Otherwise the configured embedder, with the chunk vectors of `.cache/eval`;
    without an embedder (BM25 only), no vectors.
    """
    if cache_dir is not None:
        cache = load_embeddings_cache(
            cache_dir,
            index_version=index_version,
            chunk_fingerprint=chunk_fingerprint(chunks),
            model=embedder.model,
            n_chunks=len(chunks),
            questions=questions,
        )
        return CachedEmbedder(cache), cache.chunks, cache.source()
    if embedder is None:
        return None, None, "online"
    vectors = cached_embeddings(chunks, embedder, Path(".cache/eval"), index_version)
    return embedder, vectors, "online"


def _evaluate(args: argparse.Namespace) -> int:
    settings = Settings()
    _check_output(args.output)
    config = ChunkerConfig()
    manifest, chunks = load_corpus_chunks(settings.corpus_dir, config)
    golden = load_golden(args.golden_dir, suites=args.suite or ["curated"])
    config_path = args.retrieval_config or settings.retrieval_config
    retrieval = load_retrieval_config(config_path)
    tracking_url = _tracking_url(args, settings)
    tracker = MlflowClient(tracking_url) if tracking_url else None  # checks the URL first
    modes = (
        ["bm25", "dense", "hybrid", "hybrid-minilm"]
        if args.retriever == "all"
        else [args.retriever]
    )
    embedder = (
        _embedder(settings)
        if args.embeddings_cache is not None or any(mode != "bm25" for mode in modes)
        else None
    )
    model = embedder.model if embedder is not None else settings.embed_model
    version = compute_index_version(manifest.sha(), config, model, chunks)
    embedder, vectors, source = _vectors(
        args.embeddings_cache, embedder, chunks, version, golden.questions
    )
    reranker = None
    if "hybrid-minilm" in modes:
        # MiniLM even when the config names no reranker: the ablation measures it.
        reranker = reranker_from(retrieval, settings, name="minilm")
        serving_s = retrieval.timeouts.rerank_s
        if args.rerank_timeout_s != serving_s:
            print(
                f"note: hybrid-minilm uses a {args.rerank_timeout_s:g} s evaluation rerank "
                f"timeout; serving uses {serving_s:g} s (see rerank_latency_s in the report)",
                file=sys.stderr,
            )
    runs = (
        EvaluationRuns(tracker, release=settings.release, embedding_model=model)
        if tracker is not None
        else None
    )
    reports = []
    for mode in modes:
        if runs is not None:
            runs.start(mode)  # before the evaluation, so that a failure is recorded too
        try:
            reports.append(
                run_in_memory(
                    golden,
                    chunks,
                    index_version=version,
                    config=retrieval,
                    config_path=config_path,
                    mode=mode,
                    embeddings=vectors,
                    embedder=embedder,
                    reranker=reranker,
                    rerank_timeout_s=args.rerank_timeout_s,
                    embeddings_source=source,
                )
            )
        except BaseException:
            if runs is not None:
                runs.abandon()
            raise
        if runs is not None:
            runs.evaluated()
    report = (
        reports[0]
        if len(reports) == 1
        else {
            "index_version": version,
            "dataset_version": golden.version,
            "runs": reports,
            "ablation_summary": [
                {
                    "retriever": run["retriever"],
                    "article_recall_at_5": run["summary"]["article"]["recall_at"]["5"],
                    "provision_recall_at_5": run["summary"]["provision"]["recall_at"]["5"],
                    "article_mrr_at_10": run["summary"]["article"]["mrr_at_10"],
                    "mean_retrieval_ms": run["mean_retrieval_ms"],
                }
                for run in reports
            ],
        }
    )

    def push() -> None:
        push_metrics(settings.pushgateway_url, lambda: eval_run_pushes(reports, now=time.time()))

    return _publish(args, report, reports, runs, push)


class ReportError(RuntimeError):
    """The report of a finished evaluation could not be written where it was asked for."""


def _save_aside(report: dict) -> str:
    """Save the report to a temporary file and say where, or that this failed too."""
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", prefix="ragwatch-report-", suffix=".json", delete=False
        ) as file:
            file.write(_dumps(report))
    except OSError as exc:
        return f"it could not be saved elsewhere either: {exc}"
    return f"it was saved to {file.name}"


def _publish(
    args: argparse.Namespace,
    report: dict,
    reports: list[dict],
    runs: EvaluationRuns | None,
    push: Callable[[], None],
) -> int:
    """Write `report` to --output or stdout, log `reports` (the reports it holds, one per run)
    to MLflow, if tracked, then `push` the results to the Pushgateway.

    The report is written before any tracking, so that a tracking failure cannot lose it. If it
    cannot be written (--output was checked before the evaluation, but a disk can fill and a
    pipe can close), the open runs are marked FAILED, the report is saved to a temporary file,
    and ReportError names that file; nothing is pushed.

    The push comes after tracking, so that each pushed run names its MLflow run, and happens
    even when tracking fails: the results stand without their run. It only warns on failure.
    """
    try:
        if args.output:
            args.output.write_text(_dumps(report), encoding="utf-8")
            print(f"evaluation written to {args.output}")
        else:
            print(_dumps(report), end="")
        sys.stdout.flush()  # a closed pipe fails here rather than at exit
    except OSError as exc:
        if runs is not None:
            runs.abandon()
        raise ReportError(f"could not write the report: {exc}; {_save_aside(report)}") from exc
    try:
        if runs is not None:
            try:
                runs.log(reports, stream=sys.stdout if args.output else sys.stderr)
            finally:
                if args.output:  # with the runs logged so far, even when logging failed
                    args.output.write_text(_dumps(report), encoding="utf-8")
    finally:
        push()
    return 0


def _answers(args: argparse.Namespace) -> int:
    """Invalid input exits 2. A provider that cannot be warmed up, an embedding failure before
    the first answer, a reranker download that fails (httpx), a report that cannot be written
    after generating and a tracking failure exit 1."""
    return _one_error_line(
        _evaluate_answers,
        args,
        (AnswerEvaluationError, EmbeddingError, httpx.HTTPError, ReportError, TrackingError),
    )


def _evaluate_answers(args: argparse.Namespace) -> int:
    settings = Settings()
    _check_output(args.output)
    provider = args.provider or settings.primary_provider
    if provider not in ANSWER_PROVIDERS:  # the configured primary may be the fake provider
        raise ValueError(
            f"eval answers measures {', '.join(ANSWER_PROVIDERS)}; "
            "the configured primary provider is "
            f"{provider!r}, so pass --provider"
        )
    if provider == "omniroute" and not settings.omniroute_key:
        raise ValueError("--provider omniroute needs RAGWATCH_OMNIROUTE_API_KEY, which is not set")
    if provider == "nim" and not settings.nim_key:
        raise ValueError(
            "--provider nim needs NVIDIA_API_KEY (or RAGWATCH_NIM_API_KEY), which is not set"
        )
    chunker = ChunkerConfig()
    manifest, chunks = load_corpus_chunks(settings.corpus_dir, chunker)
    golden = load_golden(args.golden_dir, suites=args.suite or ["curated", "out_of_scope"])
    check_suite_names(golden.suites)
    articles = validate_labels(golden, chunks)
    questions = limit_questions(golden.questions, args.limit)
    config_path = args.retrieval_config or settings.retrieval_config
    config = load_retrieval_config(config_path)
    tracking_url = _tracking_url(args, settings)
    tracker = MlflowClient(tracking_url) if tracking_url else None  # checks the URL first
    embedder = _embedder(settings)
    model = embedder.model
    version = compute_index_version(manifest.sha(), chunker, model, chunks)
    embedder, vectors, source = _vectors(
        args.embeddings_cache, embedder, chunks, version, questions
    )
    # The serving retrieval settings as they are: the context is the configured top context_k.
    reranker = reranker_from(config, settings)
    # The serving router with this provider alone: one slot, so it never fails over.
    only = {"primary_provider": provider, "secondary_provider": "none"}
    router = build_router(settings.model_copy(update=only))
    generator = router.slots[provider].provider
    prompt = load_prompt(settings.prompts_dir)
    parameters = {
        "provider": provider,
        "model": generator.model,
        "temperature": getattr(generator, "temperature", None),
        "num_ctx": getattr(generator, "num_ctx", None),
        "ollama_keep_alive": settings.ollama_keep_alive,
        "max_tokens": config.max_tokens,
        "prompt_version": prompt.version,
        "retrieval_config": config_path.as_posix(),
        "config_sha256": config_sha256(config),
        # Not in config_sha256, which covers the ranking settings only, but they shape the prompt.
        "context_k": config.context_k,
        "context_token_budget": config.context_token_budget,
        "index_version": version,
        "n_chunks": len(chunks),
        "dataset_version": golden.version,
        "suites": list(golden.suites),
        "limit": args.limit,
        "embeddings": source,
    }
    runs = (
        EvaluationRuns(
            tracker,
            release=settings.release,
            embedding_model=model,
            experiment=ANSWERS_EXPERIMENT,
            metrics=answer_report_metrics,
        )
        if tracker is not None
        else None
    )
    if runs is not None:
        runs.start(provider)  # before generating, so that a failure is recorded too
    try:
        # Two rerank workers, as the serving retriever has by default.
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="rerank") as executor:
            retriever = in_memory_retriever(
                chunks,
                index_version=version,
                config=config,
                embeddings=vectors,
                embedder=embedder,
                reranker=reranker,
                executor=executor,
            )
            pipeline = RagPipeline(
                retriever,
                router,
                prompt,
                config,
                NullRequestLog(),  # an evaluation writes no request rows
                release=settings.release,
                variant=settings.variant,
            )
            warm_up(generator, prompt.system)
            rows = evaluate_answers(questions, pipeline.ask, chunks, articles)
    except BaseException:
        if runs is not None:
            runs.abandon()
        raise
    if runs is not None:
        runs.evaluated()
    retriever_name = "hybrid" if config.reranker == "none" else f"hybrid-{config.reranker}"
    report = answer_report(rows, parameters, retriever=retriever_name)
    fallbacks = report["summary"]["total"]["n_extractive_fallback"]
    if fallbacks:
        print(
            f"warning: {fallbacks} of {len(rows)} answers were served by the extractive "
            "fallback and are not scored",
            file=sys.stderr,
        )

    def push() -> None:
        push_metrics(settings.pushgateway_url, lambda: [answers_push(report, now=time.time())])

    return _publish(args, report, [report], runs, push)


def _dumps(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _cache_embeddings(args: argparse.Namespace) -> int:
    """An embedding failure exits 1 and invalid input exits 2, each with one `error:` line."""
    return _one_error_line(_write_cache, args, (EmbeddingError,))


def _write_cache(args: argparse.Namespace) -> int:
    settings = Settings()
    config = ChunkerConfig()
    manifest, chunks = load_corpus_chunks(settings.corpus_dir, config)
    golden = load_golden(args.golden_dir)  # every suite
    suite_versions = {
        suite: load_golden(args.golden_dir, suites=[suite]).version for suite in golden.suites
    }
    embedder = _embedder(settings)
    version = compute_index_version(manifest.sha(), config, embedder.model, chunks)
    fingerprint = chunk_fingerprint(chunks)
    provenance = embedder.provenance()
    reused = reusable_chunk_vectors(
        args.output,
        index_version=version,
        chunk_fingerprint=fingerprint,
        model=embedder.model,
        n_chunks=len(chunks),
        provenance=provenance,
    )
    if reused is None:  # no proof that earlier chunk vectors came from this model digest
        vectors, chunk_provenance = embed_chunks(chunks, embedder), provenance
    else:
        vectors, chunk_provenance = reused
    store_embeddings(vectors, Path(".cache/eval"), version)  # online runs read the same vectors
    cache = write_embeddings_cache(
        args.output,
        chunk_vectors=vectors,
        chunk_provenance=chunk_provenance,
        golden=golden,
        suite_versions=suite_versions,
        index_version=version,
        chunk_fingerprint=fingerprint,
        embedder=embedder,
        provenance=provenance,
    )
    print(
        f"embeddings cache written to {args.output}: {len(chunks)} chunk vectors "
        f"({'reused' if reused else 'embedded'}) and {len(cache['questions'])} question vectors, "
        f"index {version}, model {embedder.model} {provenance['model_digest']}"
    )
    return 0


def _baseline(args: argparse.Namespace) -> int:
    return _one_error_line(_write_baseline, args)


def _write_baseline(args: argparse.Namespace) -> int:
    baseline = baseline_from_report(json.loads(args.run.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(baseline, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    args.output.write_text(text, encoding="utf-8", newline="\n")  # LF on every platform
    print(f"baseline written to {args.output} from MLflow run {baseline['mlflow']['run_id']}")
    return 0


def _table(args: argparse.Namespace) -> int:
    return _one_error_line(_print_table, args)


def _print_table(args: argparse.Namespace) -> int:
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.runs]
    print(render_table(reports), end="")
    return 0
