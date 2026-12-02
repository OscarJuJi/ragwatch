"""Build a local labeling page and compare confirmed reviews with judge predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

SCHEMA_VERSION = 1
FAITHFULNESS_GATE = 0.8
RELEVANCE = (0.0, 0.5, 1.0)
PROVENANCE_FIELDS = ("model", "prompt_version")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def _string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fraction(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1


def _check_review(row: dict, where: str) -> None:
    relevance = row.get("relevance")
    if not _fraction(relevance) or relevance not in RELEVANCE:
        raise ValueError(f"{where}: relevance must be 0, 0.5 or 1")
    claims = row.get("claims")
    if not isinstance(claims, list) or any(
        not isinstance(item, dict)
        or not _string(item.get("text"))
        or type(item.get("supported")) is not bool
        for item in claims
    ):
        raise ValueError(f"{where}: claims must contain text and a true/false supported flag")


def _by_id(rows: list[dict], where: str) -> dict[str, dict]:
    keyed = {}
    for row in rows:
        identifier = row.get("id")
        if not _string(identifier) or identifier in keyed:
            raise ValueError(f"{where}: each row needs a unique, nonempty id: {identifier!r}")
        keyed[identifier] = row
    return keyed


def load_cases(path: Path) -> dict[str, dict]:
    cases = _by_id(_read_jsonl(path), str(path))
    if not cases:
        raise ValueError(f"{path}: no cases")
    for identifier, row in cases.items():
        where = f"{path} ({identifier})"
        if not _string(row.get("question")) or not isinstance(row.get("answer"), str):
            raise ValueError(f"{where}: each case needs a question and an answer")
        if "cohort" in row and not _string(row["cohort"]):
            raise ValueError(f"{where}: cohort must be nonempty text when supplied")
        blocks = row.get("evidence")
        if not isinstance(blocks, list):
            raise ValueError(f"{where}: evidence must be a list of source blocks")
        numbers = set()
        for block in blocks:
            number = block.get("number") if isinstance(block, dict) else None
            if (
                type(number) is not int
                or number < 1
                or number in numbers
                or not _string(block.get("ref"))
                or not _string(block.get("text"))
            ):
                raise ValueError(f"{where}: evidence needs unique positive numbers, refs and text")
            numbers.add(number)
            if "breadcrumb" in block and not isinstance(block["breadcrumb"], str):
                raise ValueError(f"{where}: a breadcrumb must be text")
        if "draft" in row:
            draft = row["draft"]
            if not isinstance(draft, dict):
                raise ValueError(f"{where}: draft must be an object")
            _check_review(draft, f"{where} draft")
    return cases


def dataset_sha256(cases: dict[str, dict]) -> str:
    canonical = json.dumps(list(cases.values()), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_labels(path: Path, cases: dict[str, dict]) -> tuple[str, dict[str, dict]]:
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(document, dict)
        or type(document.get("schema_version")) is not int
        or document["schema_version"] != SCHEMA_VERSION
    ):
        raise ValueError(f"{path}: unknown review format")
    if document.get("dataset_sha256") != dataset_sha256(cases):
        raise ValueError(f"{path}: reviews were exported for a different set of cases")
    reviewer = document.get("reviewer")
    rows = document.get("labels")
    if (
        not _string(reviewer)
        or not isinstance(rows, list)
        or any(not isinstance(row, dict) for row in rows)
    ):
        raise ValueError(f"{path}: each export needs a reviewer and a list of confirmed labels")
    labels = _by_id(rows, str(path))
    for identifier, label in labels.items():
        if identifier not in cases:
            raise ValueError(f"{path}: unknown reviewed case {identifier!r}")
        _check_review(label, f"{path} ({identifier})")
    return reviewer.strip(), labels


def load_predictions(path: Path, cases: dict[str, dict]) -> dict[str, dict]:
    predictions = _by_id(_read_jsonl(path), str(path))
    for identifier, row in predictions.items():
        where = f"{path} ({identifier})"
        if identifier not in cases:
            raise ValueError(f"{where}: unknown prediction case")
        for key in PROVENANCE_FIELDS:
            if key in row and not _string(row[key]):
                raise ValueError(f"{where}: {key} must be nonempty text when supplied")
        if "error" in row:
            if not _string(row["error"]) or {"faithfulness", "relevance"}.intersection(row):
                raise ValueError(f"{where}: a failed prediction needs an error and no scores")
            continue
        relevance = row.get("relevance")
        if not _fraction(relevance) or relevance not in RELEVANCE:
            raise ValueError(f"{where}: relevance must be 0, 0.5 or 1")
        faithfulness = row.get("faithfulness")
        if "faithfulness" not in row or (faithfulness is not None and not _fraction(faithfulness)):
            raise ValueError(f"{where}: faithfulness must be in [0, 1] or null")
    return predictions


def _render(cases: dict[str, dict]) -> str:
    # Project only review inputs. Extra case metadata (including model scores, if present)
    # cannot reach the reviewer's browser. The separate predictions file is never opened here.
    fields = ("id", "cohort", "question", "answer")
    block_fields = ("number", "ref", "breadcrumb", "text")
    review_cases = []
    for row in cases.values():
        sample = {field: row[field] for field in fields if field in row}
        sample["evidence"] = [
            {field: block[field] for field in block_fields if field in block}
            for block in row["evidence"]
        ]
        if (draft := row.get("draft")) is not None:
            sample["draft"] = {
                "relevance": draft["relevance"],
                "claims": [
                    {"text": claim["text"], "supported": claim["supported"]}
                    for claim in draft["claims"]
                ],
            }
        review_cases.append(sample)
    data = {
        "schema_version": SCHEMA_VERSION,
        "dataset_sha256": dataset_sha256(cases),
        "cases": review_cases,
    }
    payload = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
    return (
        Path(__file__)
        .with_name("review.html")
        .read_text(encoding="utf-8")
        .replace("{{REVIEW_DATA}}", payload, 1)
    )


def _kappa(pairs: list[tuple[float, float]]) -> float | None:
    """Cohen's kappa with squared disagreement, also unweighted kappa for binary pairs."""
    n = len(pairs)
    if not n:
        return None
    reviewed = Counter(a for a, _ in pairs)
    judged = Counter(b for _, b in pairs)
    expected = (
        sum(
            (a - b) ** 2 * a_count * b_count
            for a, a_count in reviewed.items()
            for b, b_count in judged.items()
        )
        / n**2
    )
    if expected == 0:
        return None
    observed = sum((a - b) ** 2 for a, b in pairs) / n
    return 1 - observed / expected


def _agreement(pairs: list[tuple[float, float]]) -> dict:
    n = len(pairs)
    return {
        "n": n,
        "exact_agreement": sum(math.isclose(a, b, rel_tol=0, abs_tol=1e-9) for a, b in pairs) / n
        if n
        else None,
        "mae": sum(abs(a - b) for a, b in pairs) / n if n else None,
        "mean_judge_minus_review": sum(b - a for a, b in pairs) / n if n else None,
    }


def _summarize(rows: list[dict]) -> dict:
    confirmed = [row for row in rows if "review" in row]
    paired = [row for row in confirmed if "prediction" in row]
    faith = [(row["review"]["faithfulness"], row["prediction"]["faithfulness"]) for row in paired]
    numeric_faith = [(a, b) for a, b in faith if a is not None and b is not None]
    gate = [(a >= FAITHFULNESS_GATE, b >= FAITHFULNESS_GATE) for a, b in numeric_faith]
    relevance = [(row["review"]["relevance"], row["prediction"]["relevance"]) for row in paired]
    none_agreement = sum((a is None) == (b is None) for a, b in faith)
    prediction_failures = Counter(
        row["prediction_error"] for row in rows if "prediction_error" in row
    )
    return {
        "cases": len(rows),
        "reviewed": len(confirmed),
        "predicted": sum("prediction" in row for row in rows),
        "prediction_failures": dict(prediction_failures),
        "prediction_missing": sum(
            "prediction" not in row and "prediction_error" not in row for row in rows
        ),
        "paired": len(paired),
        "faithfulness": {
            **_agreement(numeric_faith),
            "no_claims_agreement": none_agreement / len(faith) if faith else None,
            "no_claims_reviewed": sum(a is None for a, _ in faith),
            "no_claims_predicted": sum(b is None for _, b in faith),
            "gate": {
                "threshold": FAITHFULNESS_GATE,
                "n": len(gate),
                "true_positive": sum(a and b for a, b in gate),
                "false_positive": sum(not a and b for a, b in gate),
                "false_negative": sum(a and not b for a, b in gate),
                "true_negative": sum(not a and not b for a, b in gate),
                "exact_agreement": sum(a == b for a, b in gate) / len(gate) if gate else None,
                "cohen_kappa": _kappa(gate),
            },
        },
        "relevance": {**_agreement(relevance), "quadratic_weighted_kappa": _kappa(relevance)},
    }


def compare(cases: dict[str, dict], reviewer: str, labels: dict, predictions: dict) -> dict:
    rows = []
    cohorts = {}
    for identifier, case in cases.items():
        cohort = case.get("cohort", "unspecified")
        row = {"id": identifier, "cohort": cohort}
        if (label := labels.get(identifier)) is not None:
            n_claims = len(label["claims"])
            n_supported = sum(claim["supported"] for claim in label["claims"])
            row["review"] = {
                "faithfulness": n_supported / n_claims if n_claims else None,
                "relevance": label["relevance"],
                "n_claims": n_claims,
                "n_supported": n_supported,
            }
        if (prediction := predictions.get(identifier)) is not None:
            if "error" in prediction:
                row["prediction_error"] = prediction["error"]
            else:
                row["prediction"] = {key: prediction[key] for key in ("faithfulness", "relevance")}
            provenance = {key: prediction[key] for key in PROVENANCE_FIELDS if key in prediction}
            if provenance:
                row["prediction_provenance"] = provenance
        rows.append(row)
        cohorts.setdefault(cohort, []).append(row)
    versions = Counter(
        tuple(row["prediction_provenance"].get(key) for key in PROVENANCE_FIELDS)
        for row in rows
        if "prediction" in row and "prediction_provenance" in row
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_sha256": dataset_sha256(cases),
        "reviewer": reviewer,
        "review_complete": len(labels) == len(cases),
        "prediction_versions": [
            {**dict(zip(PROVENANCE_FIELDS, version, strict=True)), "n": n}
            for version, n in versions.items()
        ],
        "mixed_prediction_versions": len(versions) > 1,
        "summary": _summarize(rows),
        "cohorts": {cohort: _summarize(rows) for cohort, rows in cohorts.items()},
        "cases": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="create a standalone HTML review page")
    render.add_argument("cases", type=Path)
    render.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("score", help="compare exported reviews with judge predictions")
    score.add_argument("cases", type=Path)
    score.add_argument("labels", type=Path)
    score.add_argument("predictions", type=Path)
    score.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        cases = load_cases(args.cases)
        if args.command == "render":
            output = _render(cases)
        else:
            reviewer, labels = load_labels(args.labels, cases)
            predictions = load_predictions(args.predictions, cases)
            output = json.dumps(compare(cases, reviewer, labels, predictions), indent=2) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.write_text(output, encoding="utf-8", newline="\n")
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
