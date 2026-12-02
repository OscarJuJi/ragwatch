"""Turn parsed provisions into retrieval chunks with canonical references."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from itertools import groupby

from ragwatch.corpus.acts import eurlex_url
from ragwatch.corpus.model import Block, Provision
from ragwatch.corpus.parse import SECTION_LABEL


@dataclass(frozen=True)
class ChunkerConfig:
    max_tokens: int = 450
    min_tokens: int = 40
    version: str = "v1"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    id: str
    act: str
    kind: str
    ref: str  # display reference, e.g. "AI Act Art. 5(1)(a)-(c)"
    article: str  # article-level key, e.g. "AI Act Art. 5"
    provisions: tuple[str, ...]  # paragraph-level keys covered, e.g. ("AI Act Art. 5(1)",)
    ref_tokens: tuple[str, ...]  # canonical reference tokens for BM25
    breadcrumb: str
    text: str
    n_tokens: int
    url: str
    position: int = 0

    def embedding_text(self) -> str:
        return f"{self.breadcrumb}\n{self.text}"


def approx_tokens(text: str) -> int:
    """Token estimate for English legal text: about 1.3 subword tokens per word."""
    return math.ceil(len(text.split()) * 1.3)


def render_blocks(blocks: Sequence[Block]) -> str:
    return "\n".join(f"{b.label} {b.text}" if b.label else b.text for b in blocks)


@dataclass(frozen=True)
class _Unit:
    keys: tuple[str, ...]  # paragraph-level provision keys covered by the unit
    ref: str
    label: str | None  # breadcrumb tail, e.g. "(1)" or "point 1"
    anchor: str | None
    heading: str | None
    blocks: tuple[Block, ...]
    owners: tuple[str, ...]  # parallel to blocks: the paragraph-level key that owns each block
    base: str  # key the unit's keys extend: the provision key or an annex group key
    group: str | None = None  # annex group in reference tokens, e.g. "c" for Section C

    @property
    def tokens(self) -> int:
        return approx_tokens(render_blocks(self.blocks))


_TRAILING_NUMBER = re.compile(r"^\(([0-9a-z]+(?:\.[0-9]+)*)\)$")
_SENTENCE_END = re.compile(r"(?<=[.;:])\s+")
_NUMBER_GROUP = re.compile(r"(\d+)\.(?!\d)")


def _paragraph_number(unit_key: str, base: str) -> str | None:
    match = _TRAILING_NUMBER.match(unit_key[len(base) :])
    return match.group(1) if match else None


def _annex_groups(provision: Provision) -> dict[str, tuple[str, str]]:
    """(key suffix, token) per group heading of an annex with two or more distinct headings.

    "Section C ..." or "Section 1 ..." is a Section group: suffix ", Section C", token "c".
    "7. ..." is number group 7: suffix "(7)", token "7". Any other heading is numbered by its
    order in the annex.
    """
    headings = list(dict.fromkeys(p.heading for p in provision.paragraphs if p.heading))
    if provision.kind != "annex" or len(headings) < 2:
        return {}
    groups: dict[str, tuple[str, str]] = {}
    for order, heading in enumerate(headings, start=1):
        if section := SECTION_LABEL.match(heading):
            groups[heading] = (f", Section {section.group(1)}", section.group(1).lower())
        else:
            number = _NUMBER_GROUP.match(heading)
            group = number.group(1) if number else str(order)
            groups[heading] = (f"({group})", group)
    return groups


def _units(provision: Provision) -> list[_Unit]:
    base = provision.key
    if provision.kind == "recital":
        blocks = tuple(b for p in provision.paragraphs for b in p.blocks)
        owners = (base,) * len(blocks)
        return [_Unit((base,), base, None, provision.anchor, None, blocks, owners, base)]
    units: list[_Unit] = []
    if provision.is_definitions:
        for paragraph in provision.paragraphs:
            for block in paragraph.blocks:
                if block.key is None:
                    continue  # the "For the purposes of this Regulation" lead-in
                key = f"{base}({block.key})"
                anchor = paragraph.anchor or provision.anchor
                label = f"({block.key})"
                units.append(_Unit((key,), key, label, anchor, None, (block,), (key,), base))
        return units
    groups = _annex_groups(provision)
    for paragraph in provision.paragraphs:
        suffix, group = groups.get(paragraph.heading or "", ("", None))
        unit_base = base + suffix
        if suffix == f"({group})" and (paragraph.number or "").startswith(f"{group}."):
            unit_base = base  # decimal point 3.1 of group 3 names its group: Annex VII(3.1)
        key = f"{unit_base}({paragraph.number})" if paragraph.number else unit_base
        if paragraph.number is None:
            label = None
        elif provision.kind == "article":
            label = f"({paragraph.number})"
        else:
            label = f"point {paragraph.number}"
        anchor = paragraph.anchor or provision.anchor
        owners = (key,) * len(paragraph.blocks)
        units.append(
            _Unit(
                (key,),
                key,
                label,
                anchor,
                paragraph.heading,
                paragraph.blocks,
                owners,
                unit_base,
                group,
            )
        )
    return units


def _combine(a: _Unit, b: _Unit) -> _Unit:
    keys = tuple(dict.fromkeys(a.keys + b.keys))
    numbers = [n for k in keys if (n := _paragraph_number(k, a.base))]
    ref = a.base + ", ".join(f"({n})" for n in numbers)
    label = ", ".join(x for x in (a.label, b.label) if x) or None
    blocks, owners = a.blocks + b.blocks, a.owners + b.owners
    return _Unit(keys, ref, label, a.anchor, a.heading, blocks, owners, a.base, a.group)


def _merge_small(units: list[_Unit], min_tokens: int, max_tokens: int) -> list[_Unit]:
    merged: list[_Unit] = []
    for unit in units:
        previous = merged[-1] if merged else None
        if (
            previous
            and previous.tokens < min_tokens
            and previous.tokens + unit.tokens <= max_tokens
        ):
            merged[-1] = _combine(previous, unit)
        else:
            merged.append(unit)
    if len(merged) > 1 and merged[-1].tokens < min_tokens:
        if merged[-2].tokens + merged[-1].tokens <= max_tokens:
            last = merged.pop()
            merged[-1] = _combine(merged[-1], last)
    return merged


def _pieces(block: Block, limit: int) -> list[Block]:
    """Split one block into pieces of at most `limit` tokens: at sentences, then at words."""
    if approx_tokens(render_blocks([block])) <= limit:
        return [block]
    max_words = max(1, int(limit / 1.3) - 2)
    segments: list[str] = []
    for sentence in _SENTENCE_END.split(block.text):
        words = sentence.split()
        segments.extend(" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words))
    pieces: list[list[str]] = []
    for segment in segments:
        if pieces and len(" ".join([*pieces[-1], segment]).split()) <= max_words:
            pieces[-1].append(segment)
        else:
            pieces.append([segment])
    return [
        Block(block.label if i == 0 else None, block.key, " ".join(words))
        for i, words in enumerate(pieces)
    ]


def _split(unit: _Unit, max_tokens: int) -> list[_Unit]:
    if unit.tokens <= max_tokens:
        return [unit]
    blocks = list(unit.blocks)
    owners = list(unit.owners)
    lead = blocks[0] if blocks[0].label is None and any(b.label for b in blocks[1:]) else None
    if lead is not None and approx_tokens(lead.text) > max_tokens // 3:
        lead = None  # a long lead-in is split like any other block instead of repeated
    if lead is not None:
        lead_owner = owners[0]
        body, body_owners = blocks[1:], owners[1:]
    else:
        lead_owner, body, body_owners = None, blocks, owners
    limit = max_tokens - (approx_tokens(lead.text) if lead else 0)
    groups: list[list[Block]] = []
    group_owners: list[list[str]] = []
    for block, owner in zip(body, body_owners, strict=True):
        for piece in _pieces(block, limit):
            if groups and approx_tokens(render_blocks([*groups[-1], piece])) <= limit:
                groups[-1].append(piece)
                group_owners[-1].append(owner)
            else:
                groups.append([piece])
                group_owners.append([owner])
    own_number = _paragraph_number(unit.keys[0], unit.base) if len(unit.keys) == 1 else None
    parts: list[_Unit] = []
    for group, owns in zip(groups, group_owners, strict=True):
        keys = list(dict.fromkeys(b.key for b in group if b.key and b.key != own_number))
        suffix = ""
        if len(unit.keys) == 1 and keys:
            suffix = f"({keys[0]})" if len(keys) == 1 else f"({keys[0]})-({keys[-1]})"
        blocks_out = ((lead,) if lead else ()) + tuple(group)
        owners_out = ((lead_owner,) if lead else ()) + tuple(owns)
        parts.append(replace(unit, ref=unit.ref + suffix, blocks=blocks_out, owners=owners_out))
    return parts


def _ref_tokens(provision: Provision, unit: _Unit) -> tuple[str, ...]:
    prefix = {"article": "ref_art", "recital": "ref_rct", "annex": "ref_anx"}[provision.kind]
    root = f"{prefix}_{provision.number.lower()}"
    head = f"{root}_{unit.group}" if unit.group else root
    parent = root if unit.base == provision.key else head  # decimal points hang on the root
    tokens = [root, head]
    for key in unit.keys:
        number = _paragraph_number(key, unit.base)
        if number is None:
            continue
        paragraph = parent
        for level in number.split("."):  # "3.1" -> ref_anx_vii_3, ref_anx_vii_3_1
            paragraph = f"{paragraph}_{level}"
            tokens.append(paragraph)
        if not provision.is_definitions:
            tokens.extend(
                f"{paragraph}_{b.key}"
                for b, owner in zip(unit.blocks, unit.owners, strict=True)
                if b.key and b.key != number and owner == key
            )
    return tuple(dict.fromkeys(tokens))


def chunk_provision(
    provision: Provision, act_slug: str, config: ChunkerConfig, start: int = 0
) -> list[Chunk]:
    units = _units(provision)
    if not provision.is_definitions:
        # Small units merge with their siblings only: never across the groups of an annex.
        runs = [list(run) for _, run in groupby(units, key=lambda unit: (unit.group, unit.base))]
        units = [m for run in runs for m in _merge_small(run, config.min_tokens, config.max_tokens)]
    chunks: list[Chunk] = []
    for u, unit in enumerate(units):
        for p, part in enumerate(_split(unit, config.max_tokens)):
            crumbs = [provision.act, *provision.breadcrumb, provision.heading]
            if part.heading:
                crumbs.append(part.heading)
            if part.label:
                crumbs.append(part.label)
            text = render_blocks(part.blocks)
            chunks.append(
                Chunk(
                    id=f"{act_slug}:{provision.anchor}:{u}:{p}",
                    act=provision.act,
                    kind=provision.kind,
                    ref=part.ref,
                    article=provision.key,
                    provisions=part.keys,
                    ref_tokens=_ref_tokens(provision, part),
                    breadcrumb=" › ".join(crumbs),
                    text=text,
                    n_tokens=approx_tokens(text),
                    url=eurlex_url(provision.celex, part.anchor),
                    position=start + len(chunks),
                )
            )
    return chunks


def chunk_provisions(
    provisions: Sequence[Provision], act_slug: str, config: ChunkerConfig, start: int = 0
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for provision in provisions:
        chunks.extend(chunk_provision(provision, act_slug, config, start + len(chunks)))
    return chunks
