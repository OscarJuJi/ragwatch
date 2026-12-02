from pathlib import Path

import pytest

from ragwatch.corpus.model import Block
from ragwatch.corpus.parse import parse_act, point_key

FIXTURE = Path(__file__).parents[1] / "fixtures" / "mini_act.xhtml"


def parse():
    return parse_act(FIXTURE.read_bytes(), "Mini", "00000X0000")


@pytest.fixture(scope="module")
def provisions():
    return {provision.anchor: provision for provision in parse()}


def test_finds_every_provision_in_document_order():
    assert [p.anchor for p in parse()] == ["rct_1", "rct_2", "art_1", "art_2", "art_3", "anx_I"]


def test_numbered_paragraphs_keep_points_and_subparagraphs(provisions):
    article = provisions["art_1"]
    assert article.title == "Subject matter"
    assert article.key == "Mini Art. 1"
    assert article.heading == "Article 1 — Subject matter"
    assert article.breadcrumb == ("Chapter I — General provisions",)
    first, second = article.paragraphs
    assert (first.number, first.anchor) == ("1", "001.001")
    assert first.blocks == (Block(None, None, "1. This Regulation lays down rules."),)
    assert [block.label for block in second.blocks] == [None, "(a)", "(b)", None]
    assert second.blocks[2].text == "prohibitions of certain practices:\n(i) first nested item;"
    assert second.blocks[3].text == (
        "The first subparagraph applies without prejudice to national law."
    )


def test_definitions_article_is_one_unnumbered_paragraph(provisions):
    article = provisions["art_2"]
    assert article.is_definitions
    (paragraph,) = article.paragraphs
    assert paragraph.number is None
    assert [block.key for block in paragraph.blocks] == [None, "1", "2"]


def test_sections_join_the_breadcrumb_and_footnotes_are_dropped(provisions):
    article = provisions["art_3"]
    assert article.breadcrumb == ("Chapter II — Obligations", "Section 1 — Transparency")
    (paragraph,) = article.paragraphs
    assert paragraph.blocks == (
        Block(
            None,
            None,
            "Providers shall take measures to ensure a sufficient level of AI literacy "
            "of their staff.",
        ),
    )


def test_recitals_lose_footnote_markers(provisions):
    assert provisions["rct_1"].key == "Mini Recital 1"
    assert provisions["rct_1"].paragraphs[0].blocks[0].text == (
        "The purpose of this test regulation is to exercise the parser."
    )
    assert provisions["rct_2"].paragraphs[0].blocks[0].text == "Footnote markers must disappear."


def parse_annex(body: str):
    """Parse one annex written as an XHTML snippet."""
    xhtml = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><div id="anx_IX">'
        f'<p class="oj-doc-ti">ANNEX IX</p><p class="oj-doc-ti">Test annex</p>{body}'
        "</div></body></html>"
    )
    (annex,) = parse_act(xhtml.encode("utf-8"), "Mini", "00000X0000")
    return annex


def test_point_rows_with_a_spacer_cell_keep_their_content():
    annex = parse_annex(
        '<table><tbody><tr><td valign="top"/><td><p class="oj-normal">1.</p></td>'
        "<td><span>Directive 2006/42/EC on machinery;</span></td></tr></tbody></table>"
        '<table><tbody><tr><td valign="top"/><td><p class="oj-normal">3.1.</p></td>'
        "<td><span>The application shall include:</span>"
        '<table><tbody><tr><td><p class="oj-normal">(a)</p></td>'
        '<td><p class="oj-normal">the name of the provider;</p></td></tr></tbody></table>'
        '<p class="oj-normal">The decision shall be notified.</p></td></tr></tbody></table>'
    )
    first, second = annex.paragraphs
    assert (first.number, first.label) == ("1", "1.")
    assert first.blocks == (Block("1.", "1", "Directive 2006/42/EC on machinery;"),)
    assert (second.number, second.label) == ("3.1", "3.1.")
    assert second.blocks == (
        Block("3.1.", "3.1", "The application shall include:"),
        Block("(a)", "a", "the name of the provider;"),
        Block(None, None, "The decision shall be notified."),
    )


def test_an_enumeration_spacing_pair_is_one_numbered_point():
    annex = parse_annex(
        '<div class="oj-enumeration-spacing"><p style="display: inline;">1.   </p>'
        '<p style="display: inline;"><span>The procedure is based on points 2 and 3.</span></p>'
        '</div><div class="oj-enumeration-spacing"><p style="display: inline;">2.   </p>'
        '<p style="display: inline;"><span>The provider verifies the system.</span></p></div>'
    )
    assert [(p.number, p.label, p.blocks) for p in annex.paragraphs] == [
        ("1", "1.", (Block("1.", "1", "The procedure is based on points 2 and 3."),)),
        ("2", "2.", (Block("2.", "2", "The provider verifies the system."),)),
    ]


@pytest.mark.parametrize("word", ["None.", "Yes.", "(EU)"])
def test_content_only_row_is_not_mistaken_for_a_label(word):
    annex = parse_annex(f"<table><tr><td/><td><p>{word}</p></td></tr></table>")
    assert annex.paragraphs[0].blocks == (Block(None, None, word),)


def test_consecutive_bare_sections_keep_the_latest_label():
    annex = parse_annex(
        '<p class="oj-ti-grseq-1">Section 1</p>'
        '<p class="oj-ti-grseq-1">Section 2</p>'
        '<p class="oj-ti-grseq-1">Title two</p>'
        "<table><tr><td><p>1.</p></td><td><p>Content.</p></td></tr></table>"
    )
    assert annex.paragraphs[0].heading == "Section 2 — Title two"


def test_tail_after_block_child_is_kept_in_article_and_table_cell():
    xhtml = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><div id="art_108">'
        '<div id="108.001"><table><tr><td><div><p>Amendment</p></div>;</td></tr></table>'
        "<p>Next clause</p>;</div></div></body></html>"
    )
    (article,) = parse_act(xhtml.encode(), "Mini", "00000X0000")
    assert article.paragraphs[0].blocks == (
        Block(None, None, "Amendment;"),
        Block(None, None, "Next clause;"),
    )


def parse_provision(anchor: str, body: str):
    """Parse one article or recital written as an XHTML snippet."""
    xhtml = f'<html xmlns="http://www.w3.org/1999/xhtml"><body><div id="{anchor}">{body}</div>'
    (provision,) = parse_act(f"{xhtml}</body></html>".encode(), "Mini", "00000X0000")
    return provision


@pytest.mark.parametrize(
    ("tail", "text"),
    [
        ("and deployers", "Providers and deployers"),
        (" and deployers", "Providers and deployers"),
        (";", "Providers;"),
        ("\n, ", "Providers,"),
        ("’;", "Providers’;"),
    ],
)
def test_a_tail_is_glued_only_when_it_starts_with_closing_punctuation(tail, text):
    article = parse_provision("art_1", f'<div id="001.001"><p>Providers</p>{tail}</div>')
    assert article.paragraphs[0].blocks == (Block(None, None, text),)


def test_tails_after_skipped_children_are_kept():
    article = parse_provision(
        "art_1",
        '<p class="oj-ti-art">Article 1</p>Lead-in text.'
        '<div id="001.001"><p>1. First paragraph.</p></div>Closing text.',
    )
    first, loose = article.paragraphs
    assert first.blocks == (Block(None, None, "1. First paragraph."),)
    assert loose.blocks == (Block(None, None, "Lead-in text."), Block(None, None, "Closing text."))


def test_recital_table_tail_is_kept():
    recital = parse_provision(
        "rct_1", "<table><tr><td><p>(1)</p></td><td><p>The purpose</p></td></tr></table>, in short."
    )
    assert recital.paragraphs[0].blocks == (Block(None, None, "The purpose, in short."),)


def test_annex_level_tails_are_kept():
    annex = parse_annex(
        '<p class="oj-ti-grseq-1">Section A — Lists</p>Read with Article 6.'
        '<p class="oj-normal">The lists</p>cover the following'
        "<table><tr><td><p>1.</p></td><td><p>Point one</p></td></tr></table>;"
        '<div class="oj-enumeration-spacing"><p>2.</p><p>Point two</p>, last part</div>.'
    )
    assert [(p.number, p.heading, p.blocks) for p in annex.paragraphs] == [
        (None, "Section A — Lists", (Block(None, None, "Read with Article 6."),)),
        (None, "Section A — Lists", (Block(None, None, "The lists cover the following"),)),
        ("1", "Section A — Lists", (Block("1.", "1", "Point one;"),)),
        ("2", "Section A — Lists", (Block("2.", "2", "Point two, last part."),)),
    ]


def test_annex_points_carry_their_group_heading(provisions):
    annex = provisions["anx_I"]
    assert annex.title == "High-risk areas referred to in Article 1(2)"
    intro, point = annex.paragraphs
    assert (intro.number, intro.heading) == (None, "Section A. Biometrics")
    assert (point.number, point.label, point.heading) == ("1", "1.", "Section A. Biometrics")
    assert point.blocks == (
        Block("1.", "1", "Biometrics:"),
        Block("(a)", "a", "remote biometric identification systems."),
    )


@pytest.mark.parametrize(
    ("label", "key"),
    [
        ("(a)", "a"),
        ("1.", "1"),
        ("(12)", "12"),
        ("(iv)", "iv"),
        ("—", None),
        ("3.1.", "3.1"),
        ("4.10.", "4.10"),
        ("1.2.3.", "1.2.3"),
    ],
)
def test_point_key(label, key):
    assert point_key(label) == key
