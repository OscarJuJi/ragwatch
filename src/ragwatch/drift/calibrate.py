"""Bootstrap thresholds for the drift statistics, a check of their false-alarm rate on held-out
windows, and the calibration of the reference that `ragwatch drift calibrate` writes (design §9).

A threshold is the 99th percentile of the statistic over bootstrapped reference windows: n
queries drawn with replacement from the reference set and scored against the reference
(`window_summary`, the function the worker uses). It is a percentile of that null, not a
measured false-alarm rate on live traffic. The rates of windows that the calibration did not
see are the ones `split_check` records in `checks`: at reference 20c5b2a1300f the mean over its
runs is 1.2 to 2.4 % for `js_topic` and 0.3 to 0.5 % for `ood_rate` (the `reference` module
docstring gives them by window size, with the maxima).

What the uncertainty covers. `se` and `ci95` are bootstrap statistics of the 99th percentile
over the windows drawn: the resampled null gives the standard error and the 2.5th and 97.5th
percentiles of the estimate. They measure how well B windows pin the percentile down, not the
distance between this reference set and the traffic it stands for. `split_check` measures that:
it calibrates on one half of the reference, split by source group, and alerts on windows of the
other half.

`build_reference` assembles the reference: the best chunk similarity of each question (whose
5th percentile is the out-of-domain limit), k chosen by silhouette, the histogram over the
clusters, the thresholds of every calibrated window size and the split-half check.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ragwatch.drift import cluster
from ragwatch.drift.language import is_spanish
from ragwatch.drift.reference import CALIBRATED_SIZES, STATISTICS, DriftReference
from ragwatch.drift.window import best_chunk_similarity, window_summary
from ragwatch.evaluation.cache import PRIMING_QUERY, SourceEmbedder, query_sha256
from ragwatch.evaluation.dataset import GoldenSet
from ragwatch.index.embed import EMBEDDING_DIM, EmbeddingError

THRESHOLD_PERCENTILE = 99.0  # of the bootstrap null; not a promised rate on live windows
INTERVAL = (2.5, 97.5)  # percentiles of the resampled estimates: the 95 % interval
P5_PERCENTILE = 5.0  # the out-of-domain limit: the 5th percentile of the best chunk similarity
MIN_WINDOWS = 2000  # the fewest bootstrap windows a calibration may use
MIN_SPLITS = 5  # the fewest random splits of the held-out check
DEFAULT_SEED = 20261027
REFERENCE_SUITES = ("reference_pool", "curated", "synthetic")
# The golden suites that belong to the reference. The out-of-scope questions test the refusals.
REFERENCE_GOLDEN_SUITES = ("curated", "synthetic")
METHOD = (
    "k chosen by silhouette in k_min..k_max inside each fit half; halves are random partitions of "
    "the source groups; thresholds calibrated on the fit half with 2 bootstrap repeats; windows of "
    "the other half scored against them; mean and max over the runs"
)
REQUIRED_VERSIONS = (
    "index_version",
    "chunk_fingerprint",
    "embed_model",
    "embed_model_digest",
    "ollama_version",
    "pool_sha256",
    "golden_curated",
    "golden_synthetic",
)


@dataclass(frozen=True)
class CalibrationSettings:
    """How the reference is calibrated. The defaults are 2,000 bootstrap windows, 200 resamples
    for the uncertainty, k from 4 to 20 and five group-wise random splits of the held-out check.
    Fewer windows than `MIN_WINDOWS`, or fewer splits than `MIN_SPLITS`, are refused."""

    windows: int = MIN_WINDOWS
    repeats: int = 200
    seed: int = DEFAULT_SEED
    k_min: int = 4
    k_max: int = 20
    splits: int = MIN_SPLITS
    smoothing: float = cluster.DEFAULT_SMOOTHING

    def __post_init__(self) -> None:
        if self.windows < MIN_WINDOWS:
            raise ValueError(f"windows must be at least {MIN_WINDOWS}, got {self.windows}")
        if self.repeats < 2:
            raise ValueError(f"repeats must be at least 2, got {self.repeats}")
        if self.k_min < 2:
            raise ValueError(f"k_min must be at least 2, got {self.k_min}")
        if self.k_max < self.k_min:
            raise ValueError(f"k_max must be at least k_min ({self.k_min}), got {self.k_max}")
        if self.splits < MIN_SPLITS:
            raise ValueError(f"splits must be at least {MIN_SPLITS}, got {self.splits}")
        if not self.smoothing > 0:
            raise ValueError(f"smoothing must be positive, got {self.smoothing}")


@dataclass(frozen=True)
class ReferenceQuestion:
    """One question of the reference: its id, the suite it comes from, its text, and the source
    group it was written from. A question without a group is refused by `build_reference`."""

    id: str
    suite: str
    question: str
    group: str | None = None


@dataclass(frozen=True, eq=False)
class CalibratedReference:
    """What `build_reference` returns: the reference, the query vectors and best chunk
    similarities it was built from (saved beside it), the manifest that pins them, and the
    checks that were run."""

    reference: DriftReference
    embeddings: np.ndarray  # (n, 1024) float32: the query vector of each reference question
    best_sims: np.ndarray  # (n,) float32: the best chunk similarity of each question
    manifest: dict
    checks: dict


def threshold_from_null(
    values: np.ndarray, *, rng: np.random.Generator, repeats: int, floor: float = 0.0
) -> dict:
    """The 99th percentile (linear interpolation) of the null `values`, never below `floor`,
    with its bootstrap standard error and 95 % interval over `repeats` resamples of the null,
    and the share of the null strictly above the threshold, which alerts on `stat > value`.

    A floor is for a statistic whose null is degenerate: the share of Spanish queries in an
    English reference is 0 in every window, so its percentile is 0 and says nothing. The floor
    is recorded in the result.
    """
    null = np.asarray(values, dtype=np.float64)
    if null.ndim != 1 or null.size == 0 or not np.isfinite(null).all():
        raise ValueError("the null distribution must be a nonempty 1-D array of finite values")
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    value = max(float(np.percentile(null, THRESHOLD_PERCENTILE)), floor)
    estimates = np.array(
        [
            max(float(np.percentile(rng.choice(null, size=null.size), THRESHOLD_PERCENTILE)), floor)
            for _ in range(repeats)
        ]
    )
    low, high = np.percentile(estimates, INTERVAL)
    # Identical resamples (a floor, or a null that is constant) have no spread; the standard
    # deviation of identical floats would still return rounding noise of 1e-18.
    spread = 0.0 if np.all(estimates == estimates[0]) else float(estimates.std(ddof=1))
    return {
        "value": value,
        "se": spread,
        "ci95": [float(low), float(high)],
        "null_exceedance": float(np.mean(null > value)),
        "floor": float(floor),
    }


def _same_length(points: np.ndarray, sims: np.ndarray, spanish: np.ndarray) -> None:
    if not len(points) == len(sims) == len(spanish):
        raise ValueError("points, sims and spanish must have the same length")
    if len(points) == 0:
        raise ValueError("the reference set is empty")


def calibrate_thresholds(
    points: np.ndarray,
    sims: np.ndarray,
    spanish: np.ndarray,
    *,
    centroids: np.ndarray,
    p5: float,
    smoothing: float,
    sizes: tuple[int, ...],
    windows: int,
    repeats: int,
    seed: int,
    resample_reference: bool = True,
) -> dict[int, dict[str, dict]]:
    """`thresholds[n][statistic]` for each window size n: `windows` bootstrap windows of n
    reference queries each (drawn with replacement) give the null of every statistic, and
    `threshold_from_null` its threshold, with `repeats` resamples for the uncertainty.

    `points` are the reference query vectors, `sims` their best chunk similarities and `spanish`
    their language flags. The draws of a size depend only on `seed` and that size.

    By default each bootstrap window is scored against a reference of its own: the reference
    questions resampled with replacement, with the histogram and 5th percentile of that
    resample. A live window is compared with a reference that is itself a sample of the traffic,
    so its statistic carries the noise of both; scoring the bootstrap window against the exact
    histogram it was drawn from leaves out the reference's part and sets the threshold too low.
    The effect grows with the window size over the reference size. Measured on windows of 100
    drawn from the reference and scored against a resampled one, over ten seeds of the threshold
    fit (2,000 windows each): with 1,140 reference queries the plain bootstrap threshold is
    exceeded by 1.5 % of the windows (0.9 to 1.9 % from seed to seed) and the nested one by
    1.1 % (0.8 to 1.7 %); with a reference of 200 queries the plain threshold is exceeded by
    5.5 % and the nested one by 1.1 % (0.8 to 1.3 %). A single fit therefore varies by a
    fraction of a percentage point around the mean. `resample_reference=False` gives the plain
    bootstrap.

    The share of Spanish queries has a floor of one query, 1/n: an English reference has no
    Spanish query, so the percentile of its null is 0 and every Spanish question would alert.
    With the strict comparison, a window alerts from two Spanish queries.
    """
    points = np.asarray(points, dtype=np.float64)
    sims = np.asarray(sims, dtype=np.float64)
    spanish = np.asarray(spanish, dtype=bool)
    _same_length(points, sims, spanish)
    if windows < 1:
        raise ValueError("windows must be at least 1")
    labels = cluster.assign(centroids, points)
    histogram = cluster.histogram(labels, len(centroids))
    thresholds: dict[int, dict[str, dict]] = {}
    for n in sizes:
        if n < 1:
            raise ValueError(f"window size must be at least 1, got {n}")
        rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
        null = {statistic: np.empty(windows) for statistic in STATISTICS}
        for window in range(windows):
            scored_against, limit = histogram, p5
            if resample_reference:
                again = rng.integers(0, len(labels), size=len(labels))
                scored_against = cluster.histogram(labels[again], len(centroids))
                limit = float(np.percentile(sims[again], P5_PERCENTILE))
            pick = rng.integers(0, len(labels), size=n)
            stats = window_summary(
                labels[pick],
                sims[pick],
                spanish[pick],
                histogram=scored_against,
                p5=limit,
                smoothing=smoothing,
            )
            for statistic in STATISTICS:
                null[statistic][window] = stats[statistic]
        thresholds[n] = {
            statistic: threshold_from_null(
                null[statistic],
                rng=rng,
                repeats=repeats,
                floor=1.0 / n if statistic == "lang_es_share" else 0.0,
            )
            for statistic in STATISTICS
        }
    return thresholds


def _seed(seed: int, *stream: int) -> int:
    """A 32-bit seed for the stream named by `stream`, derived from `seed`, so that each split,
    side and size draws from its own stream."""
    return int(np.random.SeedSequence([seed, *stream]).generate_state(1)[0])


def group_halves(groups: Sequence[str], *, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Divide the questions into two halves made of whole source groups.

    `groups[i]` is the group of question i. The result is two sorted index arrays that together
    hold every question once, with no group in both. The distinct groups are sorted (a set of
    strings iterates in an order that changes from one run of Python to the next), permuted with
    `seed`, and stable-sorted by size, largest first. Each group then goes to the half that holds
    fewer questions so far, to half 0 on a tie. The halves differ in size by at most the largest
    group, and the seed alone decides which groups end up together.
    """
    sizes = Counter(groups)
    keys = sorted(sizes)
    order = np.random.default_rng(seed).permutation(len(keys))
    ranked = sorted((keys[index] for index in order), key=lambda key: -sizes[key])
    held = [0, 0]
    half_of: dict[str, int] = {}
    for key in ranked:
        half = 0 if held[0] <= held[1] else 1
        half_of[key] = half
        held[half] += sizes[key]
    members = np.array([half_of[group] for group in groups], dtype=np.int64)
    return np.flatnonzero(members == 0), np.flatnonzero(members == 1)


def split_check(
    points: np.ndarray,
    sims: np.ndarray,
    spanish: np.ndarray,
    groups: Sequence[str],
    *,
    k_min: int,
    k_max: int,
    seed: int,
    sizes: tuple[int, ...],
    windows: int,
    splits: int,
    smoothing: float = cluster.DEFAULT_SMOOTHING,
) -> dict:
    """The alert rate of each statistic on windows that the calibration did not see.

    Each of `splits` seeded splits divides the reference into two halves of whole source groups
    (`group_halves`), so that questions written from the same chunk are never on both sides. Each
    half in turn is the fit half, and what the calibration decides is decided on it alone: k is
    chosen by silhouette among `k_min..k_max`, then the centroids, the 5th percentile and the
    thresholds are fitted. `windows` windows of n queries are then drawn without replacement from
    the other half and scored against the fit half; a window alerts on a statistic when it is
    above that statistic's threshold. A run is one (split, side) pair, so there are
    `2 * splits` runs, and each gives one rate per size and statistic: its windows that alert,
    over `windows`.

    The result is `{"method", "splits", "runs", "windows", "rates"}` with
    `rates[str(n)][statistic] = {"mean", "max"}` over the runs.

    The check measures the procedure on half the reference with 2 bootstrap repeats per fit, so
    its rates are not the rates of the thresholds stored in the reference, which are fitted on all
    of it with more repeats. A run that fits questions of one kind and holds out another alerts
    on most windows, and the maximum shows it.
    """
    points = np.asarray(points, dtype=np.float64)
    sims = np.asarray(sims, dtype=np.float64)
    spanish = np.asarray(spanish, dtype=bool)
    _same_length(points, sims, spanish)
    if splits < 1:
        raise ValueError(f"splits must be at least 1, got {splits}")
    if len(groups) != len(points):
        raise ValueError(
            f"groups must have one entry per question, got {len(groups)} for {len(points)}"
        )
    largest = max(sizes)
    # Divide first and refuse before any fit: a half that cannot hold a window fails the check.
    divisions = [group_halves(groups, seed=_seed(seed, 0, split)) for split in range(splits)]
    for halves in divisions:
        for side, half in enumerate(halves):
            if len(half) < largest:
                raise ValueError(
                    f"half {side} holds {len(half)} questions, too few for a window of {largest}; "
                    "the source groups leave the halves too uneven"
                )
    runs = 2 * splits
    alerts = {n: {statistic: [] for statistic in STATISTICS} for n in sizes}
    for split, halves in enumerate(divisions):
        for side in (0, 1):
            fit, held = halves[side], halves[1 - side]
            choice = cluster.choose_k(
                points[fit], range(k_min, k_max + 1), seed=_seed(seed, 1, split, side)
            )
            model = choice.model
            k = len(model.centroids)
            p5 = float(np.percentile(sims[fit], P5_PERCENTILE))
            # Only the values are used here, so the uncertainty gets the fewest resamples.
            thresholds = calibrate_thresholds(
                points[fit],
                sims[fit],
                spanish[fit],
                centroids=model.centroids,
                p5=p5,
                smoothing=smoothing,
                sizes=sizes,
                windows=windows,
                repeats=2,
                seed=_seed(seed, 2, split, side),
            )
            histogram = cluster.histogram(cluster.assign(model.centroids, points[fit]), k)
            labels = cluster.assign(model.centroids, points[held])
            held_sims, held_spanish = sims[held], spanish[held]
            for n in sizes:
                rng = np.random.default_rng(np.random.SeedSequence([seed, 3, split, side, n]))
                above = dict.fromkeys(STATISTICS, 0)
                for _ in range(windows):
                    pick = rng.choice(len(held), size=n, replace=False)
                    stats = window_summary(
                        labels[pick],
                        held_sims[pick],
                        held_spanish[pick],
                        histogram=histogram,
                        p5=p5,
                        smoothing=smoothing,
                    )
                    for statistic in STATISTICS:
                        limit = thresholds[n][statistic]["value"]
                        above[statistic] += int(stats[statistic] > limit)
                for statistic in STATISTICS:
                    alerts[n][statistic].append(above[statistic])
    return {
        "method": METHOD,
        "splits": splits,
        "runs": runs,
        "windows": windows,
        "rates": {
            str(n): {
                statistic: {
                    "mean": sum(counts) / (runs * windows),
                    "max": max(counts) / windows,
                }
                for statistic, counts in per_size.items()
            }
            for n, per_size in alerts.items()
        },
    }


def require_enough_questions(count: int) -> None:
    """The held-out check of the largest window needs two halves that each hold it: two windows'
    worth of reference questions at least. Halves of whole groups can still be too uneven, and
    `split_check` refuses those."""
    largest = max(CALIBRATED_SIZES)
    if count < 2 * largest:
        raise ValueError(
            f"the calibration needs at least {2 * largest} reference questions for the split-half "
            f"check of windows of {largest}, got {count}"
        )


def reference_questions(
    pool_rows: Sequence[Mapping], golden: Mapping[str, GoldenSet]
) -> list[ReferenceQuestion]:
    """The questions of the reference, in the order the reference lists them: the rows of the
    finished pool, then the questions of each suite of `REFERENCE_GOLDEN_SUITES`, which `golden`
    maps by name to its `GoldenSet`.

    The group of a question is the source chunk it was written from. A pool row names it in
    `source_chunk_id`; a row without one gets no group, and `build_reference` refuses it. A golden
    question is in the group of its `source_chunk_id`, or in a group of its own when it has none
    (every curated question). Pool rows and synthetic questions name chunks of the same index, so
    they share one set of group names.
    """
    questions = [
        ReferenceQuestion(
            row["id"], "reference_pool", row["question"], row.get("source_chunk_id") or None
        )
        for row in pool_rows
    ]
    for suite in REFERENCE_GOLDEN_SUITES:
        questions += [
            ReferenceQuestion(item.id, item.suite, item.question, item.source_chunk_id or item.id)
            for item in golden[suite].questions
        ]
    return questions


def embed_questions(
    embedder: SourceEmbedder,
    questions: Sequence[ReferenceQuestion],
    *,
    provenance: dict[str, str | None] | None = None,
) -> np.ndarray:
    """The query vectors of `questions`, float32, one row each.

    The embedder first embeds the priming query, then each question alone and in order: Ollama's
    prefix cache makes a vector depend on the request before it, so the order is part of the
    result, as in `write_embeddings_cache`. The Ollama build and the model digest must be the
    same when the last question is done as they were before the first, or as `provenance` says
    when the caller has already taken it (to prove the chunk vectors it reuses).
    """
    if not questions:
        raise ValueError("there are no reference questions to embed")
    before = embedder.provenance() if provenance is None else provenance
    embedder.embed_query(PRIMING_QUERY)
    vectors = np.vstack(
        [np.asarray(embedder.embed_query(item.question), dtype=np.float32) for item in questions]
    )
    if embedder.provenance() != before:
        raise EmbeddingError(
            "the Ollama build or the embedding model changed while the reference questions were "
            "embedded; run it again"
        )
    return vectors


def _vectors(name: str, value: np.ndarray, rows: int | None = None) -> np.ndarray:
    """A finite float32 matrix of embedding vectors, with `rows` rows when that is given."""
    matrix = np.asarray(value, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_DIM or not len(matrix):
        raise ValueError(f"{name} must be a nonempty (n, {EMBEDDING_DIM}) matrix")
    if rows is not None and len(matrix) != rows:
        raise ValueError(f"{name} has {len(matrix)} rows for {rows} reference questions")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be finite")
    return matrix


def require_groups(questions: Sequence[ReferenceQuestion]) -> None:
    """The held-out check divides the questions by source group, so each needs one. A question
    without it is refused, naming up to five of them, before any model is asked about them."""
    lost = [item.id for item in questions if item.group is None]
    if lost:
        shown = ", ".join(lost[:5]) + (f" and {len(lost) - 5} more" if len(lost) > 5 else "")
        raise ValueError(
            f"the reference questions {shown} have no source group, which the held-out check "
            "divides the questions by (a pool row names it in source_chunk_id)"
        )


def reference_inputs(
    questions: Sequence[ReferenceQuestion], embeddings: np.ndarray, sims: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """What the calibration works on, as `(points, stored, spanish, groups)`: the query vectors
    and the best chunk similarities read back as float64, the language flag of each question and
    its source group.

    `build_reference` and `drift recheck` both build them here, so that a recheck scores exactly
    what the calibration scored. `embeddings` and `sims` are float32, as they are stored. A
    question without a group is refused (`require_groups`).
    """
    require_groups(questions)
    points = np.asarray(embeddings, dtype=np.float32).astype(np.float64)
    stored = np.asarray(sims, dtype=np.float32).astype(np.float64)
    spanish = np.array([is_spanish(item.question) for item in questions], dtype=bool)
    return points, stored, spanish, [item.group for item in questions]


def build_reference(
    questions: Sequence[ReferenceQuestion],
    vectors: np.ndarray,
    chunks: np.ndarray,
    settings: CalibrationSettings,
    *,
    versions: Mapping[str, str | None],
    created_at: str,
) -> CalibratedReference:
    """Calibrate the reference from the query vectors of `questions` (one row each) and the chunk
    vectors of the active index.

    Only reference suites are accepted: `out_of_scope` questions test the refusals and must not
    shape the reference. `versions` must hold every key of `REQUIRED_VERSIONS`, because the
    reference records what it was built from and `load_reference` checks it.
    """
    refused = sorted({item.suite for item in questions} - set(REFERENCE_SUITES))
    if refused:
        raise ValueError(
            f"suites {', '.join(refused)} are not reference suites; the reference takes "
            f"{', '.join(REFERENCE_SUITES)} questions only"
        )
    require_enough_questions(len(questions))
    missing = [key for key in REQUIRED_VERSIONS if key not in versions]
    if missing:
        raise ValueError(f"the versions lack {', '.join(missing)}, which the reference records")
    embeddings = _vectors("vectors", vectors, rows=len(questions))
    chunk_vectors = _vectors("chunks", chunks)
    # Every statistic below uses the similarities as they are stored: float32, read back as float64.
    sims = best_chunk_similarity(embeddings, chunk_vectors).astype(np.float32)
    points, stored, spanish, groups = reference_inputs(questions, embeddings, sims)
    p5 = float(np.percentile(stored, P5_PERCENTILE))
    chosen = cluster.choose_k(points, range(settings.k_min, settings.k_max + 1), seed=settings.seed)
    thresholds = calibrate_thresholds(
        points,
        stored,
        spanish,
        centroids=chosen.model.centroids,
        p5=p5,
        smoothing=settings.smoothing,
        sizes=CALIBRATED_SIZES,
        windows=settings.windows,
        repeats=settings.repeats,
        seed=settings.seed,
        resample_reference=True,
    )
    checks = {
        "split_half": split_check(
            points,
            stored,
            spanish,
            groups,
            k_min=settings.k_min,
            k_max=settings.k_max,
            seed=settings.seed,
            sizes=CALIBRATED_SIZES,
            windows=settings.windows,
            splits=settings.splits,
            smoothing=settings.smoothing,
        )
    }
    reference = DriftReference(
        centroids=np.asarray(chosen.model.centroids, dtype=np.float64),
        histogram=cluster.histogram(chosen.model.labels, chosen.k),
        p5=p5,
        smoothing=float(settings.smoothing),
        thresholds=thresholds,
        versions=dict(versions),
        seeds=dict.fromkeys(("clusters", "thresholds", "split_check"), settings.seed),
        created_at=created_at,
        k_curve=chosen.curve,
        silhouette=float(chosen.silhouette),
        parameters={
            "windows": settings.windows,
            "repeats": settings.repeats,
            "k_min": settings.k_min,
            "k_max": settings.k_max,
            "splits": settings.splits,
            "sizes": list(CALIBRATED_SIZES),
            "nested": True,
        },
    )
    manifest = {
        "embed_model": versions["embed_model"],
        "embed_model_digest": versions["embed_model_digest"],
        "ollama_version": versions["ollama_version"],
        "index_version": versions["index_version"],
        "chunk_fingerprint": versions["chunk_fingerprint"],
        "pool_sha256": versions["pool_sha256"],
        "questions": [
            {"id": item.id, "suite": item.suite, "text_sha256": query_sha256(item.question)}
            for item in questions
        ],
    }
    return CalibratedReference(reference, embeddings, sims, manifest, checks)
