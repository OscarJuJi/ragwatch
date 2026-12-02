from pathlib import Path

from ragwatch.generation.citations import (
    REFUSAL,
    Citation,
    check_answer,
    cited_markers,
    extractive_answer,
    is_refusal,
    map_citations,
)
from ragwatch.generation.prompts import PromptTemplate, build_context, fit_context, load_prompt
from tests.support.chunks import make_chunk

PROMPTS = Path(__file__).parents[2] / "prompts"
CHUNKS = [
    make_chunk("c1", "AI Act Art. 5(1)", "Emotion recognition in the workplace is prohibited."),
    make_chunk(
        "c2", "GDPR Art. 9(1)", "Processing of biometric data is prohibited. " * 30, act="GDPR"
    ),
]


def test_load_prompt_splits_sections_and_versions_by_content():
    template = load_prompt(PROMPTS)
    assert template.name == "answer"
    assert (
        template.version.startswith("answer/v1@") and len(template.version) == len("answer/v1@") + 8
    )
    assert "numbered context blocks" in template.system
    assert "{context}" in template.user and "{question}" in template.user


def test_render_substitutes_placeholders_in_one_pass():
    template = PromptTemplate(
        "answer", "answer/test", "system text", "C:\n{context}\nQ: {question}"
    )
    system, user = template.render(question="Does {context} leak?", context="[1] block")
    assert system == "system text"
    assert user == "C:\n[1] block\nQ: Does {context} leak?"


def test_build_context_numbers_blocks_from_one():
    context = build_context(CHUNKS)
    assert context.startswith(
        "[1] AI Act Art. 5(1) — AI Act › AI Act Art. 5(1)\nEmotion recognition"
    )
    assert "\n\n[2] GDPR Art. 9(1)" in context


def test_fit_context_keeps_the_top_chunks_within_budget():
    kept, dropped = fit_context(CHUNKS, budget_tokens=50)
    assert [c.id for c in kept] == ["c1"] and dropped == 1
    kept, dropped = fit_context(CHUNKS, budget_tokens=10_000)
    assert len(kept) == 2 and dropped == 0
    kept, _ = fit_context(CHUNKS[1:], budget_tokens=1)
    assert [c.id for c in kept] == ["c2"]  # the best chunk is always kept


def test_cited_markers_are_unique_and_ordered():
    assert cited_markers("See [2] and [1][2]; not [x] or [123].") == [2, 1]


def test_check_answer_flags_invalid_markers():
    valid = check_answer("It is prohibited [1][2].", n_blocks=2)
    assert (valid.citation_valid, valid.has_citation, valid.refusal) == (True, True, False)
    invalid = check_answer("It is prohibited [3].", n_blocks=2)
    assert invalid.citation_valid is False and invalid.invalid_markers == (3,)
    assert invalid.as_dict() == {
        "citation_valid": False,
        "has_citation": True,
        "refusal": False,
        "invalid_markers": [3],
    }


def test_refusal_detection():
    assert is_refusal(REFUSAL)
    assert is_refusal("  not covered by the provided provisions ")
    assert not is_refusal("The provisions do not cover this, but [1] is related.")
    assert check_answer(REFUSAL, n_blocks=3).refusal


def test_map_citations_ignores_out_of_range_markers():
    assert map_citations("Yes [2], also [5].", CHUNKS) == [
        Citation(2, "GDPR Art. 9(1)", "c2", "https://eur-lex.example/c2")
    ]


def test_extractive_answer_cites_the_top_blocks():
    answer = extractive_answer(CHUNKS, max_blocks=2, max_chars=60)
    lines = answer.splitlines()
    assert lines[0] == "No generated answer is available. The most relevant provisions are:"
    assert lines[1] == "[1] AI Act Art. 5(1): Emotion recognition in the workplace is prohibited."
    assert lines[2].startswith("[2] GDPR Art. 9(1): Processing of biometric data") and lines[
        2
    ].endswith("…")
    assert check_answer(answer, n_blocks=2).citation_valid
