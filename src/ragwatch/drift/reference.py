"""The calibrated drift reference: what `ragwatch drift calibrate` writes and the worker loads
(design §9).

Files, all in one directory (`eval/drift` by default):
- `reference.json`: the histogram of the reference over its clusters, the 5th percentile of the
  best chunk similarity, the smoothing, the thresholds of every calibrated window size with
  their bootstrap uncertainty, the versions, seeds and parameters of the calibration, the checks
  that were run, and the SHA-256 of the centroid file. It is written last: a directory that has
  one is complete.
- `reference_centroids.npy`: the k centroids, float64 (k, 1024).
- `reference_embeddings.npy`, `reference_best_sims.npy` and `reference_manifest.json`: the query
  vector of every reference question (float32), the best chunk similarity of each, and the
  manifest that pins them: the embedding model and its digest, the Ollama version, the SHA-256
  of each file, the pool hash and the id and text hash of each question. The calibration can be
  audited, and rerun, from these without Ollama.

`load_reference` refuses a reference built for another index version, embedding model or model
digest, a changed centroid file, one that lacks a calibrated window size, one whose histogram,
thresholds, `p5` or smoothing are missing or not finite numbers in range, and one whose hashed
fields changed after the calibration. Its error names the command that rebuilds it. What is
hashed is what `reference_version` covers: the centroids, histogram, `p5`, smoothing,
thresholds and versions. The other keys (`checks`, `k`, `k_curve`, `silhouette`, `seeds`,
`parameters`, `created_at`, `interpolation`) are loaded as they are, without a check.

The partition. The reference has k = 4 clusters of 298, 120, 482 and 240 questions, with a
silhouette of 0.104. That is the bottom of the 4 to 20 range that the calibration searches,
and the silhouettes are weak (0.047 to 0.104 over that range), so the clusters are coarse
topics. Over k = 2 to 20, `choose_k` picks k = 3 (silhouette 0.1115) over k = 4 (0.1039); the
silhouettes for k = 2, 3, 4 and 5 are 0.101, 0.1115, 0.1039 and 0.0571. Ten fresh k = 4 fits
(seeds 1 to 10) give partitions whose adjusted Rand index against the saved one is 0.867 to
1.000. A recalibration can change the partition, and with it every cluster number below; the
saved centroids are what keep live scoring deterministic.

What the statistics mean on live traffic, measured at reference 20c5b2a1300f. The reference is
1,140 English questions, 96 % of them written by a model (1,100: the 1,000 of the pool and the
100 synthetic golden questions). They form 804 source groups: 764 source chunks (the pool's
720, and 44 more that only the synthetic golden set uses) and the 40 curated questions, each a
group of its own. No live traffic is in it. Until the drift job is re-baselined on live
traffic, an alert means "this window differs from the reference set", not "the traffic
drifted". The rates below are the share of windows of n = 30, 50, 75 and 100 queries, drawn
with replacement from one kind of reference question, whose statistic is above the stored
threshold. They are exact, not sampled: they follow from the cluster mix and the below-p5 share
of that kind of question.
- `js_topic` is the divergence of the window's mix of clusters from the reference's. The 40
  curated questions (they fall in clusters 0 and 2 only) alert at 1.00 at every size, and so do
  the GDPR-only windows. AI-Act-only windows alert at 0.83, 0.99, 1.00 and 1.00; recital-only
  at 0.24, 0.54, 0.84 and 0.94; article-only at 0.02, 0.03, 0.07 and 0.08; annex-only at 0.99,
  1.00, 1.00 and 1.00; the synthetic golden questions at 0.10, 0.20, 0.43 and 0.57. The pool
  alerts at 0.73, 0.80, 1.25 and 1.00 % and the whole reference at 0.65, 0.69, 1.01 and 0.75 %.
  A move of cluster share from cluster 3 to cluster 2 trips the threshold at 19.6, 16.2, 13.3
  and 11.9 points.
- `ood_rate` is the share of queries whose best chunk similarity is below p5 = 0.6371. Below
  p5: pool 5.4 % (54 of 1,000), curated 2.5 % (1 of 40), synthetic golden 2.0 % (2 of 100).
  Windows of annex questions alone alert at 0.13, 0.23, 0.38 and 0.51; every other kind of
  question alerts at 0.02 or less.
- `lang_es_share` is the share of queries that `language.is_spanish` flags. No reference
  question has a Spanish stopword (0 of 1,140), so each stored threshold is its floor
  1/n (at sizes 30, 50, 75 and 100), and the interpolated thresholds between them stay at or
  above 1/n. A window alerts when its share is above the threshold, so at every size from 30 to
  100 one Spanish query never alerts and two always do. The classifier is a stopword count;
  `language.py` states what it can and cannot tell apart.
- Labels come from `cluster.assign` alone. It is the squared Euclidean distance to the saved
  centroids, which are plain means with norms of 0.64 to 0.75, not unit vectors, so it is not
  a cosine argmax. An argmax of the raw dot product disagrees with it on 132 of the 1,140
  reference questions, and an argmax of the cosine against normalised centroids on 5.
- The `js_topic` and `ood_rate` thresholds are 99th percentiles of a nested bootstrap null
  (`calibrate.py`); the `lang_es_share` threshold is its floor. The held-out rates in `checks`
  score windows that the check's own thresholds were not fitted on. They describe the
  procedure (half of the reference, 2 bootstrap repeats, k chosen again in each half), not the
  stored thresholds. With 5 splits (10 runs of 2,000 windows) at n = 30, 50, 75 and 100:
  `js_topic` mean 1.20, 1.90, 1.97 and 2.44 % and max 2.00, 4.55, 6.85 and 10.50 %; `ood_rate`
  mean 0.42, 0.39, 0.34 and 0.51 % and max 1.25, 1.40, 1.35 and 2.55 %; `lang_es_share` 0.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from ragwatch.drift.pool import atomic_write_text
from ragwatch.index.embed import EMBEDDING_DIM

FORMAT = 1
REFERENCE_FILE = "reference.json"
CENTROIDS_FILE = "reference_centroids.npy"
EMBEDDINGS_FILE = "reference_embeddings.npy"
BEST_SIMS_FILE = "reference_best_sims.npy"
MANIFEST_FILE = "reference_manifest.json"
CALIBRATE_COMMAND = "ragwatch drift calibrate"

CALIBRATED_SIZES = (30, 50, 75, 100)  # the minimum window, the maximum, and two between them
STATISTICS = ("js_topic", "ood_rate", "lang_es_share")
# Between two calibrated sizes a threshold is interpolated linearly in this function of the
# window size: a divergence between two histograms shrinks like 1/n, a share like 1/sqrt(n).
# This table is stored in `reference.json` for the reader (`interpolation`) and is not read
# back: `threshold_for` uses the functions in `_SCALE`, so editing the stored value changes
# nothing.
INTERPOLATION = {"js_topic": "1/n", "ood_rate": "1/sqrt(n)", "lang_es_share": "1/sqrt(n)"}
_SCALE: dict[str, Callable[[float], float]] = {
    "js_topic": lambda n: 1.0 / n,
    "ood_rate": lambda n: n**-0.5,
    "lang_es_share": lambda n: n**-0.5,
}
_VERSION_DIGITS = 12


class DriftReferenceError(ValueError):
    """The reference is missing, damaged, or was built for another index or embedding model."""


@dataclass(frozen=True, eq=False)
class DriftReference:
    """Everything the worker needs to score a window.

    `thresholds[n][statistic]` is `{"value", "se", "ci95", "null_exceedance", "floor"}`: the
    alert threshold of a window of n queries (a window alerts when its statistic is above it),
    the standard error and 95 % interval of its estimate, the share of the bootstrap windows
    above it, and the smallest value a threshold can take (1/n for `lang_es_share`, 0 for the
    other two statistics).
    """

    centroids: np.ndarray  # (k, 1024)
    histogram: np.ndarray  # (k,): reference questions per cluster
    p5: float  # 5th percentile of the in-domain best chunk similarity
    smoothing: float  # pseudo-count of `js_divergence`
    thresholds: dict[int, dict[str, dict]] = field(default_factory=dict)
    versions: dict[str, str | None] = field(default_factory=dict)
    seeds: dict[str, int] = field(default_factory=dict)
    created_at: str = ""
    k_curve: list[dict] = field(default_factory=list)  # {"k", "silhouette", "inertia"} per k tried
    silhouette: float | None = None  # of the chosen k
    # How the thresholds were obtained (windows drawn, resamples, the range of k, ...). It is
    # stored so that a calibration can be repeated, and is not part of `reference_version`:
    # the version names what decides an alert.
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.centroids)

    @property
    def reference_version(self) -> str:
        """A short hash of everything that decides an alert: the centroids, the histogram, p5,
        the smoothing, the thresholds and the versions. Drift reports record it.

        Not covered, so loaded silently if edited: `checks`, `k`, `k_curve`, `silhouette`,
        `seeds`, `parameters`, `created_at` and `interpolation`. `ragwatch drift recheck`
        rewrites `checks` and `parameters.splits` for that reason, and the version stays.
        """
        text = json.dumps(_core(self), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_VERSION_DIGITS]


def _floats(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _floats(item) for key, item in value.items()}
    if isinstance(value, np.ndarray | list | tuple):
        return [_floats(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    return float(value)


def _core(reference: DriftReference) -> dict:
    """The decisive part of a reference in the form it is stored, so that the hash computed
    when saving equals the one computed after loading."""
    centroids = np.ascontiguousarray(reference.centroids, dtype=np.float64)
    return {
        "centroids_sha256": hashlib.sha256(centroids.tobytes()).hexdigest(),
        "histogram": _floats(np.asarray(reference.histogram, dtype=np.float64)),
        "p5": float(reference.p5),
        "smoothing": float(reference.smoothing),
        "thresholds": {
            str(n): {statistic: _floats(entry) for statistic, entry in statistics.items()}
            for n, statistics in reference.thresholds.items()
        },
        "versions": dict(reference.versions),
    }


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def _dump(document: Mapping) -> str:
    return json.dumps(_plain(document), indent=2, sort_keys=True, allow_nan=False) + "\n"


def dump_reference_document(document: Mapping) -> str:
    """The text of a `reference.json` record in the form `save_reference` writes: indented, keys
    sorted, LF, one final newline. `drift recheck` rewrites a record with it."""
    return _dump(document)


def _save_matrix(path: Path, matrix: np.ndarray) -> dict:
    """Write `matrix` through a temporary file; the entry holds the SHA-256 of the file."""
    partial = path.with_name(path.name + ".part")
    with partial.open("wb") as file:
        np.save(file, matrix, allow_pickle=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "shape": list(matrix.shape),
        "dtype": str(matrix.dtype),
    }


def save_reference(
    directory: Path,
    reference: DriftReference,
    *,
    embeddings: np.ndarray,
    best_sims: np.ndarray,
    manifest: Mapping,
    checks: Mapping | None = None,
) -> None:
    """Write the reference and its embeddings to `directory`, `reference.json` last.

    `manifest` describes the embeddings: `embed_model`, `embed_model_digest`, `ollama_version`,
    `pool_sha256`, `index_version` and `questions` (one `{"id", "suite", "text_sha256"}` per
    row); the files and their SHA-256 are added. `checks` is stored as it is.
    """
    centroids = np.asarray(reference.centroids, dtype=np.float64)
    vectors = np.asarray(embeddings, dtype=np.float32)
    sims = np.asarray(best_sims, dtype=np.float32)
    questions = manifest.get("questions")
    if centroids.ndim != 2 or centroids.shape[1] != EMBEDDING_DIM or not len(centroids):
        raise DriftReferenceError(f"centroids must have shape (k, {EMBEDDING_DIM})")
    if np.asarray(reference.histogram).shape != (len(centroids),):
        raise DriftReferenceError("the histogram needs one count per centroid")
    if vectors.ndim != 2 or vectors.shape[1] != EMBEDDING_DIM:
        raise DriftReferenceError(f"embeddings must have shape (n, {EMBEDDING_DIM})")
    if sims.shape != (len(vectors),):
        raise DriftReferenceError("best_sims needs one value per embedding")
    if not isinstance(questions, list) or len(questions) != len(vectors):
        raise DriftReferenceError("the manifest needs one question entry per embedding")
    for name, matrix in (("centroids", centroids), ("embeddings", vectors), ("best_sims", sims)):
        if not np.isfinite(matrix).all():
            raise DriftReferenceError(f"{name} must be finite")
    directory.mkdir(parents=True, exist_ok=True)
    centroid_entry = _save_matrix(directory / CENTROIDS_FILE, centroids)
    files = {
        EMBEDDINGS_FILE: _save_matrix(directory / EMBEDDINGS_FILE, vectors),
        BEST_SIMS_FILE: _save_matrix(directory / BEST_SIMS_FILE, sims),
    }
    atomic_write_text(directory / MANIFEST_FILE, _dump({**manifest, "files": files}))
    core = _core(reference)
    document = {
        "format": FORMAT,
        "reference_version": reference.reference_version,
        "created_at": reference.created_at,
        "k": reference.k,
        "silhouette": reference.silhouette,
        "k_curve": reference.k_curve,
        "p5": core["p5"],
        "smoothing": core["smoothing"],
        "histogram": core["histogram"],
        "thresholds": core["thresholds"],
        "interpolation": INTERPOLATION,
        "versions": core["versions"],
        "seeds": dict(reference.seeds),
        "parameters": dict(reference.parameters),
        "files": {CENTROIDS_FILE: centroid_entry},
        "checks": dict(checks or {}),
    }
    atomic_write_text(directory / REFERENCE_FILE, _dump(document))  # the commit point


def _read_json(path: Path, fail: Callable[[str], NoReturn]) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        fail(f"{path.name} is missing")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        fail(f"{path.name} is unreadable: {exc}")
    if not isinstance(document, dict):
        fail(f"{path.name} is not a JSON object")
    return document


def read_reference_record(directory: Path) -> dict:
    """The record in `directory/reference.json` as parsed JSON, before any check of its contents
    (`load_reference` makes those). A missing or unreadable file, or one that is not a JSON
    object, raises DriftReferenceError, which names the command that rebuilds the reference."""

    def fail(problem: str) -> NoReturn:
        raise DriftReferenceError(
            f"drift reference {directory.as_posix()}: {problem}; rebuild it with: "
            f"{CALIBRATE_COMMAND}"
        )

    return _read_json(directory / REFERENCE_FILE, fail)


def _read_matrix(
    directory: Path,
    name: str,
    entry: object,
    *,
    source: str,
    dtype: str,
    fail: Callable[[str], NoReturn],
) -> np.ndarray:
    """The matrix of file `name`, after checking its bytes against the SHA-256 in `entry`."""
    if not isinstance(entry, dict):
        fail(f"{source} has no entry for {name}")
    try:
        data = (directory / name).read_bytes()
    except OSError:
        fail(f"{name} is missing")
    if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
        fail(f"{name} does not match its sha256 in {source}")
    try:
        matrix = np.load(io.BytesIO(data), allow_pickle=False)
    except ValueError as exc:
        fail(f"{name} is unreadable: {exc}")
    if str(matrix.dtype) != dtype or entry.get("shape") != list(matrix.shape):
        fail(f"{name} holds {matrix.dtype} {matrix.shape}, not what {source} records")
    return matrix


def _is_finite_number(value: object) -> bool:
    """A finite int or float, and not a bool. A JSON integer too large for a float is not
    finite here: converting it raises OverflowError, which must not escape the loader."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _number(document: Mapping, key: str, fail: Callable[[str], NoReturn]) -> float:
    value = document.get(key)
    if not _is_finite_number(value):
        fail(f"{REFERENCE_FILE} has no numeric {key}")
    return float(value)


# The numbers of a threshold entry; `ci95` is a pair of numbers and is checked beside them.
_THRESHOLD_NUMBERS = ("value", "se", "null_exceedance", "floor")


def _check_thresholds(thresholds: object, fail: Callable[[str], NoReturn]) -> dict[int, dict]:
    if not isinstance(thresholds, dict):
        fail(f"{REFERENCE_FILE} has no thresholds")
    parsed: dict[int, dict] = {}
    for key, statistics in thresholds.items():
        try:
            parsed[int(key)] = statistics
        except ValueError:
            fail(f"{REFERENCE_FILE} has a threshold for window size {key!r}, not a number")
    for n in CALIBRATED_SIZES:
        if n not in parsed:
            fail(f"{REFERENCE_FILE} has no thresholds for a window of {n} queries")
    for n, statistics in parsed.items():
        for statistic in STATISTICS:
            entry = statistics.get(statistic) if isinstance(statistics, dict) else None
            if not isinstance(entry, dict):
                fail(f"{REFERENCE_FILE} has no {statistic} threshold for a window of {n} queries")
            where = f"the {statistic} threshold of a window of {n} queries"
            for name in _THRESHOLD_NUMBERS:
                if not _is_finite_number(entry.get(name)):
                    fail(f"{REFERENCE_FILE}: {where} has no finite {name}")
            interval = entry.get("ci95")
            if (
                not isinstance(interval, list)
                or len(interval) != 2
                or not all(_is_finite_number(bound) for bound in interval)
            ):
                fail(f"{REFERENCE_FILE}: {where} has no finite ci95 (two numbers)")
    return parsed


def _check_histogram(histogram: object, k: int, fail: Callable[[str], NoReturn]) -> np.ndarray:
    """The reference counts per cluster: `k` finite numbers of zero or more, not all zero."""
    if not isinstance(histogram, list) or len(histogram) != k:
        fail(f"the histogram of {REFERENCE_FILE} does not have one count per centroid")
    if not all(_is_finite_number(count) and count >= 0 for count in histogram):
        fail(f"the histogram of {REFERENCE_FILE} needs finite counts of zero or more")
    counts = np.asarray(histogram, dtype=np.float64)
    total = float(counts.sum())
    if not math.isfinite(total):
        fail(f"the histogram of {REFERENCE_FILE} needs finite counts of zero or more")
    if total <= 0.0:
        fail(f"the histogram of {REFERENCE_FILE} holds no questions")
    return counts


def load_reference(
    directory: Path, *, index_version: str, embed_model: str, embed_model_digest: str | None
) -> DriftReference:
    """Load the reference in `directory` for this index version and embedding model.

    Any mismatch or damage raises DriftReferenceError naming the problem and the command that
    rebuilds the reference.
    """

    def fail(problem: str) -> NoReturn:
        raise DriftReferenceError(
            f"drift reference {directory.as_posix()}: {problem}; rebuild it with: "
            f"{CALIBRATE_COMMAND}"
        )

    document = _read_json(directory / REFERENCE_FILE, fail)
    if document.get("format") != FORMAT:
        fail(f"{REFERENCE_FILE} has format {document.get('format')!r}, not {FORMAT}")
    versions = document.get("versions")
    if not isinstance(versions, dict):
        fail(f"{REFERENCE_FILE} has no versions")
    if versions.get("index_version") != index_version:
        fail(f"built for index version {versions.get('index_version')!r}, not {index_version!r}")
    if versions.get("embed_model") != embed_model:
        fail(f"built for embedding model {versions.get('embed_model')!r}, not {embed_model!r}")
    if versions.get("embed_model_digest") != embed_model_digest:
        fail(
            f"built with embedding model digest {versions.get('embed_model_digest')!r}, "
            f"not {embed_model_digest!r}"
        )
    files = document.get("files")
    entry = files.get(CENTROIDS_FILE) if isinstance(files, dict) else None
    centroids = _read_matrix(
        directory, CENTROIDS_FILE, entry, source=REFERENCE_FILE, dtype="float64", fail=fail
    )
    if centroids.ndim != 2 or centroids.shape[1] != EMBEDDING_DIM or not len(centroids):
        fail(f"{CENTROIDS_FILE} must have shape (k, {EMBEDDING_DIM}), not {centroids.shape}")
    histogram = _check_histogram(document.get("histogram"), len(centroids), fail)
    thresholds = _check_thresholds(document.get("thresholds"), fail)
    p5 = _number(document, "p5", fail)
    smoothing = _number(document, "smoothing", fail)
    if smoothing <= 0.0:
        fail(f"{REFERENCE_FILE} has a smoothing of {smoothing}, which must be above 0")
    seeds = document.get("seeds")
    parameters = document.get("parameters")
    reference = DriftReference(
        centroids=centroids,
        histogram=histogram,
        p5=p5,
        smoothing=smoothing,
        thresholds=thresholds,
        versions=versions,
        seeds=seeds if isinstance(seeds, dict) else {},
        created_at=str(document.get("created_at", "")),
        k_curve=document.get("k_curve") if isinstance(document.get("k_curve"), list) else [],
        silhouette=document.get("silhouette"),
        parameters=parameters if isinstance(parameters, dict) else {},
    )
    try:
        version = reference.reference_version
    except (TypeError, ValueError, OverflowError) as exc:
        fail(f"the contents of {REFERENCE_FILE} cannot be hashed: {exc}")
    if version != document.get("reference_version"):
        fail(f"{REFERENCE_FILE} changed after it was calibrated (reference_version differs)")
    return reference


def load_reference_embeddings(directory: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """The reference questions' query vectors, their best chunk similarities and the manifest,
    each matrix checked against the SHA-256 in `reference_manifest.json`.

    Nothing else in the manifest is checked here: not the text hash of each question, and not
    its embedding model or digest against `reference.json`. `ragwatch drift recheck` checks the
    pool hash and the text hash of every question before it uses the vectors.
    """

    def fail(problem: str) -> NoReturn:
        raise DriftReferenceError(
            f"drift reference embeddings {directory.as_posix()}: {problem}; rebuild them with: "
            f"{CALIBRATE_COMMAND}"
        )

    manifest = _read_json(directory / MANIFEST_FILE, fail)
    files = manifest.get("files")
    questions = manifest.get("questions")
    if not isinstance(files, dict) or not isinstance(questions, list):
        fail(f"{MANIFEST_FILE} lacks its files or questions")
    embeddings = _read_matrix(
        directory,
        EMBEDDINGS_FILE,
        files.get(EMBEDDINGS_FILE),
        source=MANIFEST_FILE,
        dtype="float32",
        fail=fail,
    )
    best_sims = _read_matrix(
        directory,
        BEST_SIMS_FILE,
        files.get(BEST_SIMS_FILE),
        source=MANIFEST_FILE,
        dtype="float32",
        fail=fail,
    )
    rows = len(questions)
    if embeddings.shape != (rows, EMBEDDING_DIM) or best_sims.shape != (rows,):
        fail(f"{MANIFEST_FILE} lists {rows} questions, the matrices hold other shapes")
    return embeddings, best_sims, manifest


def threshold_for(thresholds: Mapping[int, Mapping[str, Mapping]], n: int, statistic: str) -> float:
    """The alert threshold of `statistic` for a window of `n` queries.

    Exact at a calibrated size. Between two calibrated sizes it is interpolated linearly in
    1/n for `js_topic` and in 1/sqrt(n) for the two shares (`INTERPOLATION`). Outside the
    calibrated sizes there is no threshold and ValueError says so.
    """
    if statistic not in _SCALE:
        known = ", ".join(STATISTICS)
        raise ValueError(f"unknown statistic {statistic!r}; expected one of {known}")
    sizes = sorted(thresholds)
    if not sizes:
        raise ValueError("no window size is calibrated")
    if not sizes[0] <= n <= sizes[-1]:
        raise ValueError(
            f"no {statistic} threshold for a window of {n} queries: "
            f"window sizes are calibrated from {sizes[0]} to {sizes[-1]}"
        )
    if n in thresholds:
        return float(thresholds[n][statistic]["value"])
    low = max(size for size in sizes if size < n)
    high = min(size for size in sizes if size > n)
    scale = _SCALE[statistic]
    fraction = (scale(n) - scale(low)) / (scale(high) - scale(low))
    below = float(thresholds[low][statistic]["value"])
    above = float(thresholds[high][statistic]["value"])
    return below + fraction * (above - below)
