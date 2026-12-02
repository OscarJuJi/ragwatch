import functools
import re
from collections import defaultdict
from pathlib import Path

import pytest
from lxml import etree

from ragwatch.corpus.acts import ACTS_BY_SLUG
from ragwatch.corpus.chunk import ChunkerConfig, chunk_provision, chunk_provisions, render_blocks
from ragwatch.corpus.parse import _strip_notes, parse_act

CORPUS = Path(__file__).parents[2] / "data" / "corpus"
pytestmark = pytest.mark.skipif(
    not (CORPUS / "manifest.json").exists(), reason="run `ragwatch corpus fetch` first"
)


def parse(slug):
    act = ACTS_BY_SLUG[slug]
    return parse_act((CORPUS / f"{slug}.xhtml").read_bytes(), act.short, act.celex)


@functools.cache
def corpus_chunks():
    chunks = []
    for slug in ("ai_act", "gdpr"):
        chunks.extend(chunk_provisions(parse(slug), slug, ChunkerConfig(), start=len(chunks)))
    return tuple(chunks)


@pytest.mark.parametrize(
    ("slug", "articles", "recitals", "annexes", "definitions"),
    [("ai_act", 113, 180, 13, 68), ("gdpr", 99, 173, 0, 26)],
)
def test_structure_counts(slug, articles, recitals, annexes, definitions):
    provisions = parse(slug)
    kinds = [provision.kind for provision in provisions]
    assert (kinds.count("article"), kinds.count("recital"), kinds.count("annex")) == (
        articles,
        recitals,
        annexes,
    )
    assert all(provision.paragraphs for provision in provisions)
    (definition_article,) = [p for p in provisions if p.is_definitions]
    points = [b for par in definition_article.paragraphs for b in par.blocks if b.key]
    assert len(points) == definitions


def test_uppercase_chapter_titles_keep_acronyms():
    article_5 = next(p for p in parse("ai_act") if p.anchor == "art_5")
    assert article_5.breadcrumb == ("Chapter II — Prohibited AI practices",)


def test_real_corpus_chunks():
    chunks = corpus_chunks()
    assert 1200 <= len(chunks) <= 1500
    assert len({c.id for c in chunks}) == len(chunks)
    assert max(c.n_tokens for c in chunks) <= 450
    assert all(c.text.strip() for c in chunks)
    assert {
        "AI Act Art. 5(1)(a)-(c)",
        "GDPR Art. 9(2)(a)-(g)",
        "AI Act Annex III(1)",
        "GDPR Art. 4(11)",
        "AI Act Art. 3(1)",
        "AI Act Annex VIII, Section C(1)",
        "AI Act Annex X(1)(a)",
        "AI Act Annex X(7)(a)",
    } <= {c.ref for c in chunks}
    assert {
        "AI Act Annex III(1)",
        "AI Act Annex VIII, Section C(1)",
        "AI Act Annex X(1)(a)",
        "AI Act Annex X(7)(a)",
        "AI Act Annex XI, Section 1(1)",
        "AI Act Annex VI(2)",
        "AI Act Annex VII(3.1)",
    } <= {key for c in chunks for key in c.provisions}
    merged = next(c for c in chunks if c.ref == "AI Act Art. 6(2), (3)")
    assert "ref_art_6_3_a" in merged.ref_tokens
    assert "ref_art_6_2_a" not in merged.ref_tokens


def annex_chunks_by_group():
    """(group heading or None, text of the group's paragraphs, chunk) per AI Act annex chunk."""
    for provision in parse("ai_act"):
        if provision.kind != "annex":
            continue
        texts = defaultdict(list)
        for paragraph in provision.paragraphs:
            texts[paragraph.heading].append(render_blocks(paragraph.blocks))
        for chunk in chunk_provision(provision, "ai_act", ChunkerConfig()):
            crumbs = chunk.breadcrumb.split(" › ")
            heading = next((h for h in texts if h in crumbs), None)
            yield heading, " ".join(" ".join(texts[heading]).split()), chunk


def test_annex_provision_keys_stay_within_one_group_heading():
    groups_by_key = defaultdict(set)
    for heading, _, chunk in annex_chunks_by_group():
        for key in chunk.provisions:
            groups_by_key[key].add(heading)
    assert {key: groups for key, groups in groups_by_key.items() if len(groups) > 1} == {}


def test_annex_chunks_hold_text_of_their_own_group_only():
    mixed = [
        chunk.id
        for _, group_text, chunk in annex_chunks_by_group()
        if not all(" ".join(line.split()) in group_text for line in chunk.text.split("\n"))
    ]
    assert mixed == []


# A printed point label: "(a)", "(iv)", "‘(1)", "1.", "3.1.", or a dash.
POINT_LABEL = re.compile(r"[‘']?\([0-9a-z]{1,4}\)|\d+(\.\d+)*\.|[—–-]")


def test_every_chunk_has_text_beyond_its_point_labels():
    """A point label must never stand alone: no chunk line is a bare label, and every chunk keeps
    at least five words once labels are dropped. Label-only chunks keep none."""
    bare = [
        c.id
        for c in corpus_chunks()
        if any(POINT_LABEL.fullmatch(line.strip()) for line in c.text.split("\n"))
    ]
    thin = [
        c.id
        for c in corpus_chunks()
        if sum(not POINT_LABEL.fullmatch(word) for word in c.text.split()) < 5
    ]
    assert (bare, thin) == ([], [])


@pytest.mark.parametrize(
    ("key", "phrase"),
    [
        (
            "AI Act Annex I, Section A(1)",
            "1. Directive 2006/42/EC of the European Parliament and of the Council of 17 May 2006 "
            "on machinery, and amending Directive 95/16/EC",
        ),
        ("AI Act Annex VII(3.1)", "3.1. The application of the provider shall include:"),
        (
            "AI Act Annex XI, Section 2(1)",
            "1. A detailed description of the evaluation strategies, including evaluation results",
        ),
        (
            "AI Act Annex VI(2)",
            "2. The provider verifies that the established quality management system is in "
            "compliance with the requirements of Article 17.",
        ),
    ],
)
def test_annex_points_keep_their_text_under_their_key(key, phrase):
    holders = [c for c in corpus_chunks() if phrase in c.text]
    assert holders
    assert all(key in c.provisions for c in holders)


def test_annex_vii_keys_never_span_different_points():
    """Only the split parts of one unit (ids that differ in their last field) may share a key."""
    units_by_key = defaultdict(set)
    for chunk in corpus_chunks():
        if chunk.article == "AI Act Annex VII":
            for key in chunk.provisions:
                units_by_key[key].add(chunk.id.rsplit(":", 1)[0])
    assert {key: units for key, units in units_by_key.items() if len(units) > 1} == {}


def text_containers(element):
    """Normalised text of the outermost p and span elements, except the document titles."""
    for node in element.iter("{*}p", "{*}span"):
        nested = any(etree.QName(a).localname in ("p", "span") for a in node.iterancestors())
        if not nested and "oj-doc-ti" not in (node.get("class") or ""):
            yield " ".join("".join(node.itertext()).split())


def test_no_annex_text_is_lost():
    """Every text container of every annex reaches the chunks' text or breadcrumbs."""
    root = etree.fromstring((CORPUS / "ai_act.xhtml").read_bytes(), etree.XMLParser(huge_tree=True))
    missing = []
    for annex in root.iter("{*}div"):
        anchor = annex.get("id") or ""
        if not anchor.startswith("anx_"):
            continue
        chunks = [c for c in corpus_chunks() if c.id.startswith(f"ai_act:{anchor}:")]
        found = " ".join(" ".join(f"{c.breadcrumb} {c.text}" for c in chunks).split())
        missing += [(anchor, t[:60]) for t in text_containers(annex) if t and t not in found]
    assert missing == []


# "Article 5", its title line and "ANNEX III": the parser keeps titles apart, trimmed (AI Act
# Art. 1 prints "Subject matter`"), and rebuilds the number lines.
TITLE_LINES = {"oj-ti-art", "oj-sti-art", "oj-doc-ti"}


def parsed_text(provision):
    parts = []
    for paragraph in provision.paragraphs:
        parts += [paragraph.heading or "", *(f"{b.label or ''} {b.text}" for b in paragraph.blocks)]
    return " ".join(" ".join(parts).split())


@pytest.mark.parametrize("slug", ["ai_act", "gdpr"])
def test_no_provision_text_is_lost(slug):
    """Every non-blank text or tail node of every provision, footnotes aside, is in the parsed
    provision. Printed labels and the title lines are exempt."""
    parser = etree.XMLParser(huge_tree=True, remove_comments=True)
    root = etree.fromstring((CORPUS / f"{slug}.xhtml").read_bytes(), parser)
    _strip_notes(root)
    parsed = {provision.anchor: provision for provision in parse(slug)}
    missing = []
    for element in root.iter("{*}div"):
        provision = parsed.get(element.get("id"))
        if provision is None:
            continue
        found = parsed_text(provision)
        for node in element.iter("{*}*"):
            in_title = [
                bool(TITLE_LINES & set((n.get("class") or "").split()))
                for n in (node, *node.iterancestors())
            ]
            texts = [] if any(in_title) else [node.text]
            if node is not element and not any(in_title[1:]):
                texts.append(node.tail)
            for text in texts:
                text = " ".join((text or "").split())
                if text and not POINT_LABEL.fullmatch(text) and text not in found:
                    missing.append((provision.anchor, text[:60]))
    assert missing == []


def test_article_108_keeps_punctuation_after_block_children():
    root = etree.fromstring((CORPUS / "ai_act.xhtml").read_bytes(), etree.XMLParser(huge_tree=True))
    article = root.xpath('.//*[@id="art_108"]')[0]
    assert sum(node.tail == ";" for node in article.iter()) == 4
    parsed = next(provision for provision in parse("ai_act") if provision.anchor == "art_108")
    blocks = [block.text for paragraph in parsed.paragraphs for block in paragraph.blocks]
    assert sum(text.endswith("’;") for text in blocks) == 4
