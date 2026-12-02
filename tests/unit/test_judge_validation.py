import json
import re

import pytest

from eval.judge.validate import (
    compare,
    dataset_sha256,
    load_cases,
    load_labels,
    load_predictions,
    main,
)


def _case(identifier, *, cohort="generated", **extra):
    return {
        "id": identifier,
        "question": "What is the rule?",
        "answer": "The limit is thirty days. [1]",
        "evidence": [{"number": 1, "ref": "GDPR Art. 12", "text": "Document text."}],
        "cohort": cohort,
        **extra,
    }


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _label(identifier, supported=None, *, relevance=1):
    return {
        "id": identifier,
        "claims": []
        if supported is None
        else [{"text": "The limit is thirty days", "supported": supported}],
        "relevance": relevance,
    }


def _write_labels(path, cases, rows, **extra):
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_sha256": dataset_sha256(cases),
                "reviewer": "Sample reviewer",
                "labels": rows,
                **extra,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_render_is_offline_safe_and_keeps_predictions_out_of_the_review(tmp_path):
    text = "Public <em>text</em> </script><script>malformed-source</script>"
    case = _case(
        "A",
        answer=text,
        evidence=[
            {
                "number": 2,
                "ref": "Art. 12",
                "breadcrumb": "GDPR / Rights",
                "text": text,
                "judge_score": "nested-private-score",
            }
        ],
        draft={
            "claims": [
                {
                    "text": "draft claim",
                    "supported": True,
                    "hidden": "nested-private-draft-metadata",
                }
            ],
            "relevance": 1,
        },
        model_score="private-model-score",
    )
    source = _write_jsonl(tmp_path / "cases.jsonl", [case])
    page = tmp_path / "review.html"
    assert main(["render", str(source), "--output", str(page)]) == 0
    html = page.read_text(encoding="utf-8")
    assert text not in html
    assert "private-score" not in html
    assert "private-model-score" not in html
    assert "nested-private-draft-metadata" not in html
    assert "default-src 'none'" in html
    [payload] = re.findall(r'id="case-data">(.*?)</script>', html)
    data = json.loads(payload)
    assert data == {
        "schema_version": 1,
        "dataset_sha256": dataset_sha256({"A": case}),
        "cases": [
            {
                "id": "A",
                "cohort": "generated",
                "question": case["question"],
                "answer": text,
                "evidence": [
                    {"number": 2, "ref": "Art. 12", "breadcrumb": "GDPR / Rights", "text": text}
                ],
                "draft": {"claims": [{"text": "draft claim", "supported": True}], "relevance": 1},
            }
        ],
    }


def test_scores_only_confirmed_pairs_and_keeps_failure_and_cohort_denominators(tmp_path):
    source = _write_jsonl(
        tmp_path / "cases.jsonl",
        [
            _case(identifier, cohort=cohort)
            for identifier, cohort in [
                ("A", "generated"),
                ("B", "challenge"),
                ("C", "generated"),
                ("D", "challenge"),
                ("E", "generated"),
            ]
        ],
    )
    cases = load_cases(source)
    labels = _write_labels(
        tmp_path / "reviews.json",
        cases,
        [
            _label("A", True),
            _label("B", False, relevance=0.5),
            _label("C", relevance=0),
            _label("D", False),
        ],
    )
    predictions = _write_jsonl(
        tmp_path / "predictions.jsonl",
        [
            {"id": "A", "faithfulness": 1, "relevance": 1},
            {"id": "B", "faithfulness": 0.8, "relevance": 1},
            {"id": "C", "faithfulness": 1, "relevance": 0},
            {"id": "D", "error": "timeout"},
        ],
    )
    output = tmp_path / "report.json"
    assert main(["score", str(source), str(labels), str(predictions), "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["reviewer"] == "Sample reviewer"
    assert report["review_complete"] is False
    summary = report["summary"]
    assert (summary["cases"], summary["reviewed"], summary["predicted"], summary["paired"]) == (
        5,
        4,
        3,
        3,
    )
    assert summary["prediction_failures"] == {"timeout": 1}
    assert summary["prediction_missing"] == 1
    assert summary["faithfulness"]["n"] == 2
    assert summary["faithfulness"]["mae"] == pytest.approx(0.4)
    assert summary["faithfulness"]["no_claims_agreement"] == pytest.approx(2 / 3)
    assert summary["faithfulness"]["gate"] == {
        "threshold": 0.8,
        "n": 2,
        "true_positive": 1,
        "false_positive": 1,
        "false_negative": 0,
        "true_negative": 0,
        "exact_agreement": 0.5,
        "cohen_kappa": 0,
    }
    assert summary["relevance"]["quadratic_weighted_kappa"] == pytest.approx(0.8)
    assert report["cohorts"]["challenge"]["paired"] == 1
    assert "Document text" not in output.read_text(encoding="utf-8")


def test_empty_human_review_does_not_produce_agreement_or_reuse_draft(tmp_path):
    source = _write_jsonl(tmp_path / "cases.jsonl", [_case("A", draft=_label("A", True))])
    cases = load_cases(source)
    reviewer, labels = load_labels(_write_labels(tmp_path / "labels.json", cases, []), cases)
    predictions = {"A": {"faithfulness": 1, "relevance": 1}}
    report = compare(cases, reviewer, labels, predictions)
    assert report["summary"]["reviewed"] == 0
    assert report["summary"]["faithfulness"]["mae"] is None
    assert report["summary"]["relevance"]["exact_agreement"] is None
    assert report["review_complete"] is False


def test_review_rejects_a_different_dataset_and_duplicate_ids(tmp_path):
    cases = {"A": _case("A")}
    wrong = _write_labels(
        tmp_path / "labels.json", cases, [_label("A", True)], dataset_sha256="wrong"
    )
    with pytest.raises(ValueError, match="different set of cases"):
        load_labels(wrong, cases)
    duplicate = _write_labels(tmp_path / "labels.json", cases, [_label("A", True)] * 2)
    with pytest.raises(ValueError, match="unique"):
        load_labels(duplicate, cases)


@pytest.mark.parametrize("bad_faithfulness", [True, -0.01, 1.01, "1", float("nan")])
def test_prediction_requires_numeric_faithfulness_or_null(tmp_path, bad_faithfulness):
    source = _write_jsonl(
        tmp_path / "predictions.jsonl",
        [
            {"id": "A", "faithfulness": bad_faithfulness, "relevance": 1},
        ],
    )
    with pytest.raises(ValueError, match="faithfulness"):
        load_predictions(source, {"A": _case("A")})
