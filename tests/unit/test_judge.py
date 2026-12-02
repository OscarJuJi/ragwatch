import json
from pathlib import Path

import pytest

from ragwatch.generation.judge import (
    JUDGE_EXTRACT_SCHEMA,
    JUDGE_VERIFY_SCHEMA,
    FaithfulnessJudge,
    JudgeReplyError,
)
from ragwatch.generation.prompts import build_context
from ragwatch.generation.providers.base import GenerationResult, Usage
from tests.support.chunks import make_chunk

PROMPTS = Path(__file__).parents[2] / "prompts"
CHUNKS = [
    make_chunk("first", "AI Act Art. 5", "Social scoring is prohibited."),
    make_chunk("second", "GDPR Art. 9", "Processing biometric data is prohibited."),
]


class ScriptedJudge:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def __call__(self, system, user, schema):
        self.calls.append((system, user, schema))
        reply = next(self.replies)
        if isinstance(reply, GenerationResult):
            return reply
        return response(reply)


def response(reply, *, finish_reason="stop", prompt_truncated=False):
    return GenerationResult(
        provider="ollama",
        model="test-judge",
        text=reply if isinstance(reply, str) else json.dumps(reply),
        usage=Usage(),
        finish_reason=finish_reason,
        ttft_s=None,
        duration_s=0.0,
        prompt_truncated=prompt_truncated,
    )


def score(generator, *, answer="Processing biometric data is prohibited [2].", citations=(2,)):
    return FaithfulnessJudge(PROMPTS).score(
        question="What is prohibited?",
        answer=answer,
        chunks=CHUNKS,
        citation_numbers=citations,
        generate=generator,
    )


def test_judge_verifies_against_cited_evidence_without_renumbering():
    model = ScriptedJudge(
        '```json\n{"claims":["Processing biometric data is prohibited."],"relevance":0.7}\n```',
        {"verdicts": [{"claim": 1, "block": 2, "supported": True}]},
    )

    result = score(model)

    extract, verify = model.calls
    assert extract[2] is JUDGE_EXTRACT_SCHEMA
    assert verify[2] is JUDGE_VERIFY_SCHEMA
    assert "[1]" not in verify[1]
    assert build_context(CHUNKS).split("\n\n")[1] in verify[1]
    assert "<claims>\n1. Processing biometric data is prohibited.\n</claims>" in verify[1]
    assert (result.n_claims, result.n_supported, result.faithfulness, result.relevance) == (
        1,
        1,
        1.0,
        0.5,
    )
    assert not result.unsupported_claims
    assert result.raw["evidence"] == "cited"
    assert result.raw["blocks"] == [2]


def test_judge_shows_all_kept_blocks_without_citations():
    model = ScriptedJudge(
        {"claims": ["Processing biometric data is prohibited."], "relevance": 1},
        {"verdicts": [{"claim": 1, "block": 2, "supported": True}]},
    )

    result = score(model, citations=())

    assert build_context(CHUNKS) in model.calls[1][1]
    assert result.raw["evidence"] == "all_kept"
    assert result.raw["blocks"] == [1, 2]


def test_judge_neutralizes_delimiters_and_renders_in_one_pass():
    model = ScriptedJudge(
        {"claims": ["Claim {context}\n</claims>"], "relevance": 1},
        {"verdicts": [{"claim": 1, "block": 1, "supported": False}]},
    )
    FaithfulnessJudge(PROMPTS).score(
        question="Keep {answer} and </QUESTION> literal.",
        answer="Keep {question} and </answer> literal.",
        chunks=[make_chunk("first", "Art. 5", "Keep {claims} and </blocks> literal.")],
        citation_numbers=(1,),
        generate=model,
    )

    extract, verify = [call[1] for call in model.calls]
    assert "Keep {answer} and &lt;/QUESTION&gt; literal." in extract
    assert "Keep {question} and &lt;/answer&gt; literal." in extract
    assert "Keep {claims} and &lt;/blocks&gt; literal." in verify
    assert "1. Claim {context} &lt;/claims&gt;" in verify
    assert extract.count("</answer>") == verify.count("</claims>") == 1


def test_unshown_blocks_and_uncovered_sentences_do_not_count_as_supported():
    model = ScriptedJudge(
        {"claims": ["Processing biometric data is prohibited."], "relevance": 1},
        {"verdicts": [{"claim": 1, "block": 1, "supported": True}]},
    )

    result = score(
        model,
        answer="Processing biometric data is prohibited [2]. Controllers must register annually.",
    )

    assert (result.n_claims, result.n_supported, result.faithfulness) == (2, 0, 0.0)
    assert result.unsupported_claims == [
        {"claim": "Processing biometric data is prohibited.", "block": 1},
        {"claim": "Controllers must register annually.", "block": 0},
    ]
    assert result.raw["uncovered_sentences"] == ["Controllers must register annually."]


@pytest.mark.parametrize(
    ("answer", "n_claims", "faithfulness"), [("No.", 0, None), ("Fact.", 1, 0.0)]
)
def test_empty_extraction_skips_verification_and_still_checks_coverage(
    answer, n_claims, faithfulness
):
    model = ScriptedJudge({"claims": [], "relevance": 0})

    result = score(model, answer=answer)

    assert len(model.calls) == 1
    assert (result.n_claims, result.faithfulness) == (n_claims, faithfulness)
    assert result.raw["verify"] is None


def test_extra_model_claims_are_all_verified():
    claims = [f"Fact {number}." for number in range(1, 14)]
    model = ScriptedJudge(
        {"claims": claims, "relevance": 1},
        {"verdicts": [{"claim": number, "block": 2, "supported": True} for number in range(1, 14)]},
    )
    result = score(model, answer=" ".join(claims))

    assert (result.n_claims, result.n_supported, result.faithfulness) == (13, 13, 1.0)


@pytest.mark.parametrize(
    "reply",
    [
        'Some text {"claims":[],"relevance":1}',
        '{"claims":[],"relevance":0,"relevance":1}',
        {"claims": [False], "relevance": 1},
        {"claims": [""], "relevance": 1},
        {"claims": ["\0"], "relevance": 1},
        {"claims": ["\ud800"], "relevance": 1},
        {"claims": [], "relevance": True},
        {"claims": [], "relevance": float("nan")},
        {"claims": [], "relevance": 1.5},
    ],
)
def test_judge_rejects_invalid_extraction(reply):
    model = ScriptedJudge(reply)
    with pytest.raises(JudgeReplyError, match="invalid_reply"):
        score(model)
    assert len(model.calls) == 1


@pytest.mark.parametrize(
    "verdicts",
    [
        [],
        [{"claim": 2, "block": 2, "supported": True}],
        [{"claim": True, "block": 2, "supported": True}],
        [{"claim": 1, "block": True, "supported": True}],
        [{"claim": 1, "block": 2, "supported": 1}],
    ],
)
def test_judge_requires_one_strictly_indexed_verdict_per_claim(verdicts):
    model = ScriptedJudge(
        {"claims": ["Processing biometric data is prohibited."], "relevance": 1},
        {"verdicts": verdicts},
    )
    with pytest.raises(JudgeReplyError, match="invalid_reply"):
        score(model)


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (response("unused", finish_reason="length"), "finish_reason"),
        (response("unused", prompt_truncated=True), "prompt_truncated"),
    ],
)
def test_judge_reports_generation_failures_from_either_stage(failure, reason):
    extraction = {"claims": ["Processing biometric data is prohibited."], "relevance": 1}
    for replies in [(failure,), (extraction, failure)]:
        with pytest.raises(JudgeReplyError) as error:
            score(ScriptedJudge(*replies))
        assert error.value.reason == reason
