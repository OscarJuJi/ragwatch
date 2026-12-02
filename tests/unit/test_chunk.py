from pathlib import Path

from ragwatch.corpus.chunk import ChunkerConfig, approx_tokens, chunk_provision, chunk_provisions
from ragwatch.corpus.model import Block, Paragraph, Provision
from ragwatch.corpus.parse import parse_act

FIXTURE = Path(__file__).parents[1] / "fixtures" / "mini_act.xhtml"


def fixture_chunks():
    provisions = parse_act(FIXTURE.read_bytes(), "Mini", "00000X0000")
    return chunk_provisions(provisions, "mini", ChunkerConfig())


def test_fixture_chunks_have_canonical_references():
    assert [chunk.ref for chunk in fixture_chunks()] == [
        "Mini Recital 1",
        "Mini Recital 2",
        "Mini Art. 1(1), (2)",
        "Mini Art. 2(1)",
        "Mini Art. 2(2)",
        "Mini Art. 3",
        "Mini Annex I(1)",
    ]


def test_small_paragraph_merges_with_its_next_sibling():
    merged = next(c for c in fixture_chunks() if c.ref == "Mini Art. 1(1), (2)")
    assert merged.provisions == ("Mini Art. 1(1)", "Mini Art. 1(2)")
    assert merged.article == "Mini Art. 1"
    assert merged.breadcrumb == (
        "Mini › Chapter I — General provisions › Article 1 — Subject matter › (1), (2)"
    )
    assert merged.text.startswith(
        "1. This Regulation lays down rules.\n2. This Regulation lays down:\n(a) harmonised rules;"
    )
    assert merged.url.endswith("CELEX:00000X0000#001.001")
    assert merged.ref_tokens == (
        "ref_art_1",
        "ref_art_1_1",
        "ref_art_1_2",
        "ref_art_1_2_a",
        "ref_art_1_2_b",
    )


def test_definitions_are_one_chunk_each():
    definitions = [c for c in fixture_chunks() if c.article == "Mini Art. 2"]
    assert [c.text for c in definitions] == [
        "(1) ‘AI system’ means a machine-based system;",
        "(2) ‘risk’ means the combination of probability and severity of harm;",
    ]
    assert definitions[0].ref_tokens == ("ref_art_2", "ref_art_2_1")
    assert definitions[0].breadcrumb.endswith("Article 2 — Definitions › (1)")


def test_annex_intro_merges_into_the_first_point():
    annex = next(c for c in fixture_chunks() if c.kind == "annex")
    assert annex.breadcrumb == (
        "Mini › Annex I — High-risk areas referred to in Article 1(2) › "
        "Section A. Biometrics › point 1"
    )
    assert annex.text == (
        "The following systems are covered:\n1. Biometrics:\n"
        "(a) remote biometric identification systems."
    )
    assert annex.ref_tokens == ("ref_anx_i", "ref_anx_i_1", "ref_anx_i_1_a")


def test_ids_positions_and_token_counts():
    chunks = fixture_chunks()
    assert chunks[0].id == "mini:rct_1:0:0"
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.n_tokens == approx_tokens(c.text) for c in chunks)
    assert chunks[0].embedding_text() == f"{chunks[0].breadcrumb}\n{chunks[0].text}"


def long_paragraph() -> Provision:
    points = tuple(Block(f"({x})", x, " ".join(["word"] * 40)) for x in "abcdefghijkl")
    lead = Block(None, None, "1. Member States shall ensure that:")
    paragraph = Paragraph("1", None, "009.001", None, (lead, *points))
    return Provision("Mini", "00000X0000", "article", "9", "Long", "art_9", (), (paragraph,))


def test_long_paragraph_splits_at_point_boundaries_and_repeats_the_lead_in():
    chunks = chunk_provision(long_paragraph(), "mini", ChunkerConfig())
    assert [c.ref for c in chunks] == ["Mini Art. 9(1)(a)-(h)", "Mini Art. 9(1)(i)-(l)"]
    assert all(c.text.startswith("1. Member States shall ensure that:\n") for c in chunks)
    assert all(c.n_tokens <= 450 for c in chunks)
    assert all(c.provisions == ("Mini Art. 9(1)",) for c in chunks)


def test_an_overlong_block_is_split_by_sentences():
    text = " ".join(f"Sentence number {i} states an obligation." for i in range(120))
    paragraph = Paragraph(None, None, None, None, (Block(None, None, text),))
    provision = Provision("Mini", "00000X0000", "article", "10", "Long", "art_10", (), (paragraph,))
    chunks = chunk_provision(provision, "mini", ChunkerConfig())
    assert len(chunks) == 3
    assert all(c.n_tokens <= 450 for c in chunks)
    assert " ".join(c.text for c in chunks).split() == text.split()


SECTION_A = "Section A — Information to be submitted by providers"
SECTION_B = "Section B. Information to be submitted by deployers"


def annex(number: str, *paragraphs: Paragraph) -> Provision:
    anchor = f"anx_{number}"
    return Provision("Mini", "00000X0000", "annex", number, "Registration", anchor, (), paragraphs)


def point(key: str, heading: str | None, words: int = 40, subpoints: str = "") -> Paragraph:
    """An annex point, numbered ("1.", "3.1.") or lettered ("(a)"), with optional sub-points."""
    label = f"{key}." if key[0].isdigit() else f"({key})"
    blocks = [Block(label, key, " ".join(["word"] * words))]
    blocks += [Block(f"({s})", s, " ".join(["item"] * words)) for s in subpoints]
    return Paragraph(key, label, None, heading, tuple(blocks))


def text(heading: str | None, words: int = 40) -> Paragraph:
    """Unnumbered annex text, such as the lead-in of a section."""
    return Paragraph(None, None, None, heading, (Block(None, None, " ".join(["word"] * words)),))


def test_annex_sections_qualify_their_point_keys():
    provision = annex(
        "VIII",
        text(SECTION_A, words=6),
        point("1", SECTION_A),
        point("2", SECTION_A),
        point("1", SECTION_B, subpoints="a"),
        point("2", SECTION_B),
    )
    chunks = chunk_provision(provision, "mini", ChunkerConfig())
    assert [c.ref for c in chunks] == [
        "Mini Annex VIII, Section A(1)",
        "Mini Annex VIII, Section A(2)",
        "Mini Annex VIII, Section B(1)",
        "Mini Annex VIII, Section B(2)",
    ]
    assert [c.provisions for c in chunks] == [
        ("Mini Annex VIII, Section A", "Mini Annex VIII, Section A(1)"),
        ("Mini Annex VIII, Section A(2)",),
        ("Mini Annex VIII, Section B(1)",),
        ("Mini Annex VIII, Section B(2)",),
    ]
    assert [c.ref_tokens for c in chunks] == [
        ("ref_anx_viii", "ref_anx_viii_a", "ref_anx_viii_a_1"),
        ("ref_anx_viii", "ref_anx_viii_a", "ref_anx_viii_a_2"),
        ("ref_anx_viii", "ref_anx_viii_b", "ref_anx_viii_b_1", "ref_anx_viii_b_1_a"),
        ("ref_anx_viii", "ref_anx_viii_b", "ref_anx_viii_b_2"),
    ]
    assert {c.article for c in chunks} == {"Mini Annex VIII"}


def test_numbered_annex_groups_qualify_their_point_keys():
    provision = annex(
        "X",
        point("a", "1. Schengen Information System"),
        point("b", "1. Schengen Information System"),
        text("2. Eurodac"),
        point("a", "3. Interoperability"),
    )
    chunks = chunk_provision(provision, "mini", ChunkerConfig())
    refs = ["Mini Annex X(1)(a)", "Mini Annex X(1)(b)", "Mini Annex X(2)", "Mini Annex X(3)(a)"]
    assert [c.ref for c in chunks] == refs
    assert [c.provisions for c in chunks] == [(ref,) for ref in refs]
    assert [c.ref_tokens for c in chunks] == [
        ("ref_anx_x", "ref_anx_x_1", "ref_anx_x_1_a"),
        ("ref_anx_x", "ref_anx_x_1", "ref_anx_x_1_b"),
        ("ref_anx_x", "ref_anx_x_2"),
        ("ref_anx_x", "ref_anx_x_3", "ref_anx_x_3_a"),
    ]


def test_a_split_section_heading_is_joined_and_keys_its_points():
    rows = (
        '<table><tbody><tr><td><p class="oj-normal">1.</p></td>'
        '<td><p class="oj-normal">{}</p></td></tr></tbody></table>'
    )
    xhtml = (
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><div id="anx_XI">'
        '<p class="oj-doc-ti">ANNEX XI</p><p class="oj-doc-ti">Technical documentation</p>'
        '<p class="oj-ti-grseq-1">Section 1</p>'
        '<p class="oj-ti-grseq-1">Information to be provided by all providers</p>'
        + rows.format("A general description of the model.")
        + '<p class="oj-ti-grseq-1">Section 2</p>'
        '<p class="oj-ti-grseq-1">Additional information for systemic risk</p>'
        + rows.format("A detailed description of the evaluation strategies.")
        + "</div></body></html>"
    )
    (provision,) = parse_act(xhtml.encode("utf-8"), "Mini", "00000X0000")
    assert [p.heading for p in provision.paragraphs] == [
        "Section 1 — Information to be provided by all providers",
        "Section 2 — Additional information for systemic risk",
    ]
    chunks = chunk_provision(provision, "mini", ChunkerConfig())
    assert [c.ref for c in chunks] == ["Mini Annex XI, Section 1(1)", "Mini Annex XI, Section 2(1)"]
    assert [c.ref_tokens for c in chunks] == [
        ("ref_anx_xi", "ref_anx_xi_1", "ref_anx_xi_1_1"),
        ("ref_anx_xi", "ref_anx_xi_2", "ref_anx_xi_2_1"),
    ]
    assert chunks[1].breadcrumb.endswith(
        "› Section 2 — Additional information for systemic risk › point 1"
    )


def test_decimal_points_have_keys_of_their_own():
    quality, control = "3. Quality management system", "4. Control of the documentation"
    provision = annex(
        "VII",
        point("3.1", quality, subpoints="abcdefghijkl"),
        point("3.2", quality, words=5),
        point("3.3", quality),
        point("4.1", control),
    )
    chunks = chunk_provision(provision, "mini", ChunkerConfig())
    assert [c.ref for c in chunks] == [
        "Mini Annex VII(3.1)(a)-(g)",
        "Mini Annex VII(3.1)(h)-(l)",
        "Mini Annex VII(3.2), (3.3)",
        "Mini Annex VII(4.1)",
    ]
    assert [c.provisions for c in chunks] == [
        ("Mini Annex VII(3.1)",),
        ("Mini Annex VII(3.1)",),
        ("Mini Annex VII(3.2)", "Mini Annex VII(3.3)"),
        ("Mini Annex VII(4.1)",),
    ]
    assert [c.ref_tokens for c in chunks] == [
        (
            "ref_anx_vii",
            "ref_anx_vii_3",
            "ref_anx_vii_3_1",
            *(f"ref_anx_vii_3_1_{s}" for s in "abcdefg"),
        ),
        (
            "ref_anx_vii",
            "ref_anx_vii_3",
            "ref_anx_vii_3_1",
            *(f"ref_anx_vii_3_1_{s}" for s in "hijkl"),
        ),
        ("ref_anx_vii", "ref_anx_vii_3", "ref_anx_vii_3_2", "ref_anx_vii_3_3"),
        ("ref_anx_vii", "ref_anx_vii_4", "ref_anx_vii_4_1"),
    ]
    assert chunks[0].breadcrumb.endswith(f"› {quality} › point 3.1")


def test_other_group_headings_are_numbered_by_their_order():
    provision = annex(
        "XI",
        point("1", "Information to be provided by all providers"),
        point("1", "Additional information for models with systemic risk"),
    )
    chunks = chunk_provision(provision, "mini", ChunkerConfig())
    assert [c.ref for c in chunks] == ["Mini Annex XI(1)(1)", "Mini Annex XI(2)(1)"]
    assert [c.ref_tokens for c in chunks] == [
        ("ref_anx_xi", "ref_anx_xi_1", "ref_anx_xi_1_1"),
        ("ref_anx_xi", "ref_anx_xi_2", "ref_anx_xi_2_1"),
    ]


def test_small_annex_points_merge_only_within_their_group():
    provision = annex(
        "VIII",
        point("1", SECTION_A, words=5),
        point("2", SECTION_A, words=5),
        point("1", SECTION_B, words=5),
        point("2", SECTION_B, words=5),
    )
    chunks = chunk_provision(provision, "mini", ChunkerConfig())
    assert [c.ref for c in chunks] == [
        "Mini Annex VIII, Section A(1), (2)",
        "Mini Annex VIII, Section B(1), (2)",
    ]
    assert [c.provisions for c in chunks] == [
        ("Mini Annex VIII, Section A(1)", "Mini Annex VIII, Section A(2)"),
        ("Mini Annex VIII, Section B(1)", "Mini Annex VIII, Section B(2)"),
    ]
    assert chunks[1].breadcrumb.endswith(f"› {SECTION_B} › point 1, point 2")
    assert chunks[1].ref_tokens == (
        "ref_anx_viii",
        "ref_anx_viii_b",
        "ref_anx_viii_b_1",
        "ref_anx_viii_b_2",
    )


def test_a_long_grouped_annex_point_splits_at_its_subpoints():
    provision = annex(
        "VIII", point("1", SECTION_A), point("2", SECTION_B, subpoints="abcdefghijkl")
    )
    chunks = chunk_provision(provision, "mini", ChunkerConfig())
    assert [c.ref for c in chunks] == [
        "Mini Annex VIII, Section A(1)",
        "Mini Annex VIII, Section B(2)(a)-(g)",
        "Mini Annex VIII, Section B(2)(h)-(l)",
    ]
    assert all(c.n_tokens <= 450 for c in chunks)
    assert chunks[2].provisions == ("Mini Annex VIII, Section B(2)",)
    assert chunks[2].ref_tokens == (
        "ref_anx_viii",
        "ref_anx_viii_b",
        "ref_anx_viii_b_2",
        *(f"ref_anx_viii_b_2_{s}" for s in "hijkl"),
    )
