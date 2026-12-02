from datetime import UTC, datetime

import httpx
import pytest

from ragwatch.corpus.acts import Act, eurlex_url
from ragwatch.corpus.fetch import FetchError, pin_corpus
from ragwatch.corpus.manifest import (
    CorpusIntegrityError,
    load_manifest,
    sha256_bytes,
    verify_manifest,
)

ACT = Act(slug="mini", celex="00000X0000", short="Mini", title="Test act")
XHTML = b'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body/></html>'


def cellar(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/resource/celex/00000X0000":
        assert request.headers["accept"] == "application/xhtml+xml"
        assert request.headers["accept-language"] == "eng"
        return httpx.Response(
            303, headers={"location": "http://publications.europa.eu/resource/cellar/abc/DOC_1"}
        )
    if request.url.path == "/resource/cellar/abc/DOC_1":
        return httpx.Response(
            200, content=XHTML, headers={"content-type": "application/xhtml+xml;charset=UTF-8"}
        )
    return httpx.Response(404)


def pin(tmp_path, day=27):
    with httpx.Client(transport=httpx.MockTransport(cellar)) as client:
        return pin_corpus(
            tmp_path, client, acts=[ACT], now=lambda: datetime(2026, 9, day, tzinfo=UTC)
        )


def test_pin_corpus_writes_files_and_manifest(tmp_path):
    manifest = pin(tmp_path)
    (entry,) = manifest.entries
    assert (tmp_path / "mini.xhtml").read_bytes() == XHTML
    assert entry.sha256 == sha256_bytes(XHTML)
    assert entry.bytes == len(XHTML)
    assert entry.resolved_url == "http://publications.europa.eu/resource/cellar/abc/DOC_1"
    assert entry.retrieved_at == "2026-09-27T00:00:00+00:00"
    assert load_manifest(tmp_path) == manifest
    verify_manifest(tmp_path, manifest)


def test_manifest_sha_depends_on_content_only(tmp_path):
    first = pin(tmp_path / "a", day=1)
    second = pin(tmp_path / "b", day=2)
    assert first.sha() == second.sha()


def test_verify_detects_tampering(tmp_path):
    manifest = pin(tmp_path)
    (tmp_path / "mini.xhtml").write_bytes(XHTML + b" ")
    with pytest.raises(CorpusIntegrityError):
        verify_manifest(tmp_path, manifest)


def test_missing_manifest_is_reported(tmp_path):
    with pytest.raises(CorpusIntegrityError, match="ragwatch corpus fetch"):
        load_manifest(tmp_path)


def test_rejects_non_xhtml_responses(tmp_path):
    def html_only(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html></html>", headers={"content-type": "text/html"})

    with httpx.Client(transport=httpx.MockTransport(html_only)) as client:
        with pytest.raises(FetchError, match="unexpected content type"):
            pin_corpus(tmp_path, client, acts=[ACT])


def test_eurlex_url():
    assert eurlex_url("32024R1689", "art_5") == (
        "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32024R1689#art_5"
    )


def test_corpus_verify_command(tmp_path, monkeypatch, capsys):
    from ragwatch.cli import main

    pin(tmp_path)
    monkeypatch.setenv("RAGWATCH_CORPUS_DIR", str(tmp_path))
    assert main(["corpus", "verify"]) == 0
    assert "ok: 1 files match manifest" in capsys.readouterr().out
