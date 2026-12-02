"""Parse Official Journal XHTML, as served by the Cellar repository, into provisions."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import replace

from lxml import etree

from ragwatch.corpus.model import Block, Paragraph, Provision

NS = {"x": "http://www.w3.org/1999/xhtml"}

_ARTICLE_ID = re.compile(r"^art_(\d+)$")
_RECITAL_ID = re.compile(r"^rct_(\d+)$")
_ANNEX_ID = re.compile(r"^anx_([IVXLC]+)$")
_PARAGRAPH_ID = re.compile(r"^\d{3}\.(\d{3})$")
_CONTAINER_ID = re.compile(r"^cpt_[IVXLC]+(\.sct_\d+)?$")
_POINT_LABEL = re.compile(r"^\(?([0-9]+(?:\.[0-9]+)*|[a-z]{1,2}|[ivxlc]+)[.)]?$")
# A printed label, keyed or not: "(a)", "(iv)", "‘(1)", "1.", "3.1.", or a dash.
_LABEL = re.compile(r"[‘']?(\([0-9a-z]{1,5}\)|[0-9a-z]{1,5}[.)]|\d+(\.\d+)+\.?)|[—–-]")
SECTION_LABEL = re.compile(r"Section ([A-Z]|\d+)\b")
_SKIP_CLASSES = {"oj-ti-art", "oj-sti-art", "eli-title", "oj-note", "oj-doc-ti"}
_CLOSING = ",.;:!?)]}’”"  # a tail starting with one of these ends the text before it
_ACRONYM = re.compile(r"\b(ai|eu|ce|ict)\b", re.IGNORECASE)


def _local(el: etree._Element) -> str:
    return etree.QName(el).localname if isinstance(el.tag, str) else ""


def _classes(el: etree._Element) -> set[str]:
    return set((el.get("class") or "").split())


def clean_text(el: etree._Element) -> str:
    return " ".join("".join(el.itertext()).split())


def point_key(label: str) -> str | None:
    match = _POINT_LABEL.match(label.strip().lower())
    return match.group(1) if match else None


def _drop_keep_tail(el: etree._Element) -> None:
    parent = el.getparent()
    if parent is None:
        return
    if el.tail:
        previous = el.getprevious()
        if previous is not None:
            previous.tail = (previous.tail or "") + el.tail
        else:
            parent.text = (parent.text or "") + el.tail
    parent.remove(el)


def _strip_notes(root: etree._Element) -> None:
    """Remove footnote markers and footnote bodies, keeping the surrounding text."""
    for span in list(root.iter("{*}span")):
        if "oj-note-tag" in _classes(span):
            anchor = span.getparent()
            _drop_keep_tail(anchor if anchor is not None and _local(anchor) == "a" else span)
    for el in list(root.iter("{*}p", "{*}hr")):
        if "oj-note" in _classes(el):
            _drop_keep_tail(el)


def _label_and_content(parts: list[etree._Element]) -> tuple[str, list[etree._Element]]:
    """Split the parts of a point (table cells, or the paragraphs of an enumeration) into its
    printed label, the first non-empty part that looks like one, and the other non-empty parts."""
    filled = [part for part in parts if clean_text(part)]
    label = next((part for part in filled if _LABEL.fullmatch(clean_text(part).lower())), None)
    content = [part for part in filled if part is not label]
    if not content:
        # "None.", "Yes." and "(EU)" look like labels but may be the row's only text.
        return "", filled
    return (clean_text(label) if label is not None else "", content)


def _rows(table: etree._Element) -> Iterator[tuple[str, list[etree._Element]]]:
    """Yield (label, content cells) for the direct rows of an OJ point table.

    Rows may hold spacer cells: annexes print "empty cell, label, content" rows.
    """
    for row in table.xpath("./x:tbody/x:tr | ./x:tr", namespaces=NS):
        yield _label_and_content([cell for cell in row if _local(cell) == "td"])


def _with_tail(text: str, tail: str | None) -> str:
    """Append the text that follows an element: glued on when it starts with closing
    punctuation, after one space otherwise."""
    if not tail or not tail.strip():
        return text
    suffix = " ".join(tail.split())
    if not text:
        return suffix
    return text + suffix if suffix[0] in _CLOSING else f"{text} {suffix}"


def render_cell(cell: etree._Element) -> str:
    """Flatten a table cell into text; nested points keep their printed labels."""
    parts: list[str] = []
    for child in cell:
        name = _local(child)
        if name == "table":
            nested: list[str] = []
            for label, content in _rows(child):
                text = "\n".join(render_cell(part) for part in content)
                nested.append(f"{label} {text}".strip())
            text = "\n".join(nested)
        elif name == "div":
            text = render_cell(child)
        elif name:
            text = clean_text(child)
        else:
            text = ""
        text = _with_tail(text, child.tail)
        if text:
            parts.append(text)
    if not parts:
        text = clean_text(cell)
        if text:
            parts.append(text)
    return "\n".join(parts)


def parse_blocks(
    container: etree._Element, skip: Callable[[etree._Element], bool] | None = None
) -> list[Block]:
    blocks: list[Block] = []
    for child in container:
        name = _local(child)
        skipped = not name or bool(_classes(child) & _SKIP_CLASSES) or bool(skip and skip(child))
        if skipped:
            pass  # only the text that follows it is parsed
        elif name == "table":
            for label, content in _rows(child):
                text = "\n".join(render_cell(part) for part in content)
                if text:
                    blocks.append(Block(label or None, point_key(label) if label else None, text))
        elif name == "div":
            blocks.extend(parse_blocks(child))
        elif name in ("p", "span"):  # a cell's text may sit in a bare span
            text = clean_text(child)
            if text:
                blocks.append(Block(None, None, text))
        if child.tail and child.tail.strip():
            if blocks and not skipped:
                blocks[-1] = replace(blocks[-1], text=_with_tail(blocks[-1].text, child.tail))
            else:  # no block yet, or the block before is not this child's: start a new one
                blocks.append(Block(None, None, _with_tail("", child.tail)))
    return blocks


def _container_heading(container: etree._Element) -> str:
    label = title = ""
    for child in container:
        classes = _classes(child)
        if not label and "oj-ti-section-1" in classes:
            label = clean_text(child)
        elif not title and "eli-title" in classes:
            title = clean_text(child)
    words = label.split()
    if words:
        label = " ".join([words[0].capitalize(), *words[1:]])
    if title.isupper():
        title = _ACRONYM.sub(lambda m: m.group(0).upper(), title.capitalize())
    return f"{label} — {title}" if title else label


def _breadcrumb(el: etree._Element) -> tuple[str, ...]:
    crumbs = [
        _container_heading(ancestor)
        for ancestor in el.iterancestors()
        if _CONTAINER_ID.match(ancestor.get("id") or "")
    ]
    return tuple(reversed(crumbs))


def _article(el: etree._Element, act: str, celex: str) -> Provision:
    anchor = el.get("id") or ""
    number = _ARTICLE_ID.match(anchor).group(1)  # type: ignore[union-attr]
    titles = [clean_text(p) for p in el.iter("{*}p") if "oj-sti-art" in _classes(p)]
    title = titles[0].rstrip("`").strip() if titles else ""

    def is_paragraph(child: etree._Element) -> bool:
        return bool(_PARAGRAPH_ID.match(child.get("id") or ""))

    paragraphs: list[Paragraph] = []
    for child in el:
        match = _PARAGRAPH_ID.match(child.get("id") or "")
        if match:
            number_text = str(int(match.group(1)))
            paragraphs.append(
                Paragraph(number_text, None, child.get("id"), None, tuple(parse_blocks(child)))
            )
    loose = tuple(parse_blocks(el, skip=is_paragraph))
    if loose:
        paragraphs.append(Paragraph(None, None, None, None, loose))
    return Provision(
        act=act,
        celex=celex,
        kind="article",
        number=number,
        title=title,
        anchor=anchor,
        breadcrumb=_breadcrumb(el),
        paragraphs=tuple(p for p in paragraphs if p.blocks),
    )


def _recital(el: etree._Element, act: str, celex: str) -> Provision:
    anchor = el.get("id") or ""
    number = _RECITAL_ID.match(anchor).group(1)  # type: ignore[union-attr]
    texts: list[str] = []
    for table in el.iter("{*}table"):
        texts += [render_cell(part) for _, content in _rows(table) for part in content]
        if texts:
            texts[-1] = _with_tail(texts[-1], table.tail)
    text = "\n".join(t for t in texts if t) or clean_text(el)
    paragraph = Paragraph(None, None, anchor, None, (Block(None, None, text),))
    return Provision(act, celex, "recital", number, "", anchor, (), (paragraph,))


def _annex_children(el: etree._Element) -> Iterator[etree._Element]:
    """Annex content in document order; an enumeration div is one point and stays whole."""
    for child in el:
        classes = _classes(child)
        if _local(child) == "div" and not (classes & (_SKIP_CLASSES | {"oj-enumeration-spacing"})):
            yield from _annex_children(child)
        else:
            yield child


def _annex(el: etree._Element, act: str, celex: str) -> Provision:
    anchor = el.get("id") or ""
    number = _ANNEX_ID.match(anchor).group(1)  # type: ignore[union-attr]
    doc_titles = [clean_text(c) for c in el if _local(c) == "p" and "oj-doc-ti" in _classes(c)]
    title = " ".join(doc_titles[1:])
    paragraphs: list[Paragraph] = []
    heading: str | None = None
    bare_section = False  # the last heading line was only "Section 1": its title line follows
    for child in _annex_children(el):
        name, classes = _local(child), _classes(child)
        points: list[tuple[str, list[Block]]] = []
        if name == "p" and "oj-doc-ti" in classes:
            pass  # the annex number and title lines
        elif name == "p" and any(c.startswith("oj-ti-grseq") for c in classes):
            text = clean_text(child)
            if text:
                is_bare_section = bool(SECTION_LABEL.fullmatch(text))
                heading = f"{heading} — {text}" if bare_section and not is_bare_section else text
                bare_section = is_bare_section
        else:
            bare_section = False
            if name == "p":
                text = clean_text(child)
                points = [("", [Block(None, None, text)])] if text else []
            elif name == "table":
                points = [
                    (label, [block for cell in content for block in parse_blocks(cell)])
                    for label, content in _rows(child)
                ]
            elif name == "div" and "oj-enumeration-spacing" in classes:
                label, content = _label_and_content(list(child))  # a label paragraph, then text
                texts = [_with_tail(clean_text(part), part.tail) for part in content]
                points = [(label, [Block(None, None, text) for text in texts])]
        start = len(paragraphs)
        for label, blocks in points:
            if not blocks:
                continue
            if label and blocks[0].label is None:
                blocks[0] = Block(label, point_key(label), blocks[0].text)
                paragraphs.append(Paragraph(point_key(label), label, None, heading, tuple(blocks)))
            else:
                paragraphs.append(Paragraph(None, None, None, heading, tuple(blocks)))
        if child.tail and child.tail.strip():
            if len(paragraphs) > start:
                *rest, last = paragraphs[-1].blocks
                last = replace(last, text=_with_tail(last.text, child.tail))
                paragraphs[-1] = replace(paragraphs[-1], blocks=(*rest, last))
            else:  # it follows a heading or a skipped line: a paragraph of its own
                block = Block(None, None, _with_tail("", child.tail))
                paragraphs.append(Paragraph(None, None, None, heading, (block,)))
    return Provision(act, celex, "annex", number, title, anchor, (), tuple(paragraphs))


def parse_act(xhtml: bytes, act: str, celex: str) -> list[Provision]:
    parser = etree.XMLParser(
        resolve_entities=False, no_network=True, huge_tree=True, remove_comments=True
    )
    root = etree.fromstring(xhtml, parser)
    _strip_notes(root)
    provisions: list[Provision] = []
    for el in root.iter("{*}div"):
        ident = el.get("id") or ""
        if _RECITAL_ID.match(ident):
            provisions.append(_recital(el, act, celex))
        elif _ARTICLE_ID.match(ident):
            provisions.append(_article(el, act, celex))
        elif _ANNEX_ID.match(ident):
            provisions.append(_annex(el, act, celex))
    return provisions
