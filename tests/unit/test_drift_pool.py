"""The resumable reference pool for drift detection: batches, filters, resume and atomicity."""

import hashlib
import json
import os
from collections import Counter

import pytest

import ragwatch.drift.pool as pool_module
from ragwatch.drift.pool import (
    ATTEMPTS_FILE,
    POOL_FILE,
    STATS_FILE,
    PoolConfig,
    PoolError,
    ServingActivity,
    generate_pool,
    load_finished_pool,
    load_pool_rows,
    pool_candidates,
    wait_for_quiet_api,
)
from ragwatch.evaluation.dataset import GoldenQuestion, load_golden
from tests.support.chunks import make_chunk
from tests.support.drift import PASSAGE, FakeWriter, TextEmbedder
from tests.support.drift import pool_chunks as _chunks
from tests.support.drift import pool_question as _question


def _golden(*questions):
    return [
        GoldenQuestion(f"curated-{i:03d}", "curated", text, ("AI Act Art. 1(1)",), False)
        for i, text in enumerate(questions, 1)
    ]


def _run(tmp_path, writer=None, config=None, chunks=None, golden=(), **kwargs):
    return generate_pool(
        tmp_path,
        chunks if chunks is not None else _chunks(),
        list(golden),
        writer if writer is not None else FakeWriter(),
        TextEmbedder(),
        config if config is not None else PoolConfig(count=20, batch_size=10, seed=5),
        **kwargs,
    )


def _attempts(directory):
    lines = (directory / ATTEMPTS_FILE).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _without_timing(attempts):
    return [{key: value for key, value in row.items() if key != "seconds"} for row in attempts]


def test_pool_batches_are_stratified_with_sequential_ids(tmp_path):
    result = _run(tmp_path)
    rows = load_pool_rows(tmp_path / POOL_FILE)
    assert [row["id"] for row in rows] == [f"pool-{i:04d}" for i in range(1, 21)]
    assert rows == result.rows
    by_id = {chunk.id: chunk for chunk in _chunks()}
    for batch in (rows[:10], rows[10:]):
        kinds = Counter(by_id[row["source_chunk_id"]].kind for row in batch)
        assert kinds == {"article": 7, "annex": 2, "recital": 1}
    first = rows[0]
    assert set(first) == {
        "id",
        "question",
        "relevant_provisions",
        "should_refuse",
        "source_chunk_id",
    }
    assert first["should_refuse"] is False
    assert first["relevant_provisions"] == list(by_id[first["source_chunk_id"]].provisions)
    # The pool rows are a valid golden-style suite, which versions them by content.
    assert len(load_golden(tmp_path, suites=["reference_pool"]).questions) == 20
    stats = json.loads((tmp_path / STATS_FILE).read_text(encoding="utf-8"))
    assert stats["config"] == {"count": 20, "batch_size": 10, "seed": 5, "max_visits": 8}
    assert [entry["batch"] for entry in stats["batches"]] == [1, 2]
    assert stats["batches"][0]["accepted"] == {"article": 7, "annex": 2, "recital": 1}
    assert stats["batches"][0]["ids"] == ["pool-0001", "pool-0010"]
    assert sum(stats["totals"]["attempts"].values()) == len(_attempts(tmp_path)) == 20
    for path in (POOL_FILE, ATTEMPTS_FILE, STATS_FILE):
        assert b"\r\n" not in (tmp_path / path).read_bytes()


def test_pool_runs_up_to_the_count_and_a_last_partial_batch(tmp_path):
    result = _run(tmp_path, config=PoolConfig(count=13, batch_size=10, seed=5))
    assert len(result.rows) == 13
    stats = json.loads((tmp_path / STATS_FILE).read_text(encoding="utf-8"))
    assert [entry["ids"] for entry in stats["batches"]] == [
        ["pool-0001", "pool-0010"],
        ["pool-0011", "pool-0013"],
    ]
    # A complete pool is not generated again.
    writer = FakeWriter()
    again = _run(tmp_path, writer=writer, config=PoolConfig(count=13, batch_size=10, seed=5))
    assert again.rows == result.rows and again.generated_batches == 0 and writer.calls == []


def test_pool_resumes_after_an_interrupted_batch_without_duplicates(tmp_path):
    reference = tmp_path / "uninterrupted"
    reference.mkdir()
    expected = _run(reference)
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    with pytest.raises(KeyboardInterrupt):
        _run(interrupted, writer=FakeWriter(interrupt_at=14))  # in the second batch
    rows = load_pool_rows(interrupted / POOL_FILE)
    assert [row["id"] for row in rows] == [f"pool-{i:04d}" for i in range(1, 11)]
    assert {row["batch"] for row in _attempts(interrupted)} == {1}
    stats = json.loads((interrupted / STATS_FILE).read_text(encoding="utf-8"))
    assert [entry["batch"] for entry in stats["batches"]] == [1]
    writer = FakeWriter()
    resumed = _run(interrupted, writer=writer)
    assert resumed.generated_batches == 1
    assert resumed.rows == expected.rows
    assert len({row["id"] for row in resumed.rows}) == 20
    assert len({row["question"] for row in resumed.rows}) == 20
    assert _without_timing(_attempts(interrupted)) == _without_timing(_attempts(reference))
    assert len(writer.calls) == 10  # batch 1 was skipped


def test_pool_commit_leaves_the_pool_unchanged_when_a_write_fails(tmp_path, monkeypatch):
    _run(tmp_path, config=PoolConfig(count=10, batch_size=10, seed=5))
    before = (tmp_path / POOL_FILE).read_bytes()
    real_replace = os.replace

    def failing_replace(source, target):
        if os.fspath(target).endswith(POOL_FILE):
            raise OSError("disk full")
        return real_replace(source, target)

    monkeypatch.setattr(pool_module.os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        _run(tmp_path)  # batch 2 is generated, but its commit fails at the pool file
    assert (tmp_path / POOL_FILE).read_bytes() == before
    monkeypatch.setattr(pool_module.os, "replace", real_replace)
    resumed = _run(tmp_path)
    assert [row["id"] for row in resumed.rows] == [f"pool-{i:04d}" for i in range(1, 21)]
    assert [row["batch"] for row in _attempts(tmp_path)].count(2) == 10
    stats = json.loads((tmp_path / STATS_FILE).read_text(encoding="utf-8"))
    assert [entry["batch"] for entry in stats["batches"]] == [1, 2]


def test_atomic_write_keeps_the_old_file_when_replacing_fails(tmp_path, monkeypatch):
    target = tmp_path / "file.jsonl"
    target.write_text("old\n", encoding="utf-8")

    def failing_replace(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(pool_module.os, "replace", failing_replace)
    with pytest.raises(OSError):
        pool_module.atomic_write_text(target, "new\n")
    assert target.read_text(encoding="utf-8") == "old\n"


def test_pool_rejects_near_duplicates_of_golden_questions(tmp_path):
    golden = _golden(_question("p1", 0), _question("p2", 0), _question("p3", 0))
    # Two batches need 14 article questions, so every article chunk is visited at least once.
    result = _run(tmp_path, golden=golden)
    questions = {row["question"] for row in result.rows}
    assert not questions & {item.question for item in golden}
    reasons = Counter(row["reason"] for row in _attempts(tmp_path))
    assert reasons["golden_duplicate"] == 3


def test_pool_rejects_semantic_duplicates_of_kept_questions(tmp_path):
    same = _question("shared", 0)
    writer = FakeWriter(overrides={(f"p{i}", 0): same for i in range(1, 19)})
    result = _run(tmp_path, writer=writer, config=PoolConfig(count=10, batch_size=10, seed=5))
    assert sum(row["question"] == same for row in result.rows) == 1
    assert Counter(row["reason"] for row in _attempts(tmp_path))["semantic_duplicate"] >= 9
    assert len({row["question"] for row in result.rows}) == 10


def test_pool_revisits_ask_for_a_point_other_than_every_earlier_question(tmp_path):
    chunks = _chunks(articles=4, annexes=1, recitals=1)
    golden = [
        GoldenQuestion(
            "synthetic-001",
            "synthetic",
            "Which golden question?",
            ("AI Act Art. 1(1)",),
            False,
            "p1",
        )
    ]
    writer = FakeWriter(fail_at={1})  # the first reply fails: it leaves nothing to avoid
    config = PoolConfig(count=20, batch_size=10, seed=5, max_visits=4)
    _run(tmp_path, writer=writer, config=config, chunks=chunks, golden=golden)
    attempts = _attempts(tmp_path)
    assert len(writer.calls) == len(attempts)
    # The golden synthetic question of a source chunk is avoided from the first visit on, and
    # every visit avoids all questions written before for the chunk, kept or rejected.
    written = {"p1": ["Which golden question?"]}
    for (chunk_id, avoid), attempt in zip(writer.calls, attempts, strict=True):
        assert attempt["chunk_id"] == chunk_id
        assert list(avoid) == written.get(chunk_id, [])
        if attempt["question"] is not None:
            written.setdefault(chunk_id, []).append(attempt["question"])
    assert max(row["visit"] for row in attempts) == 3
    assert attempts[0]["reason"] == "failed_reply" and attempts[0]["question"] is None
    assert any(avoid and avoid[0] == "Which golden question?" for _, avoid in writer.calls)


def test_pool_passes_a_scarce_stratum_shortfall_to_articles(tmp_path):
    chunks = _chunks(articles=20, annexes=1, recitals=3)
    config = PoolConfig(count=10, batch_size=10, seed=5, max_visits=1)
    result = _run(tmp_path, config=config, chunks=chunks)
    by_id = {chunk.id: chunk for chunk in chunks}
    kinds = Counter(by_id[row["source_chunk_id"]].kind for row in result.rows)
    assert kinds == {"article": 8, "annex": 1, "recital": 1}
    stats = json.loads((tmp_path / STATS_FILE).read_text(encoding="utf-8"))
    assert stats["batches"][0]["shortfall"] == {"annex": 1}


def test_pool_fails_without_writing_when_articles_run_out(tmp_path):
    chunks = _chunks(articles=3, annexes=3, recitals=3)
    config = PoolConfig(count=10, batch_size=10, seed=5, max_visits=1)
    with pytest.raises(PoolError, match="article"):
        _run(tmp_path, config=config, chunks=chunks)
    assert not (tmp_path / POOL_FILE).exists()


def test_pool_refuses_to_resume_with_other_settings(tmp_path):
    _run(tmp_path, config=PoolConfig(count=10, batch_size=10, seed=5))
    with pytest.raises(PoolError, match="seed"):
        _run(tmp_path, config=PoolConfig(count=20, batch_size=10, seed=6))
    with pytest.raises(PoolError, match="batch_size"):
        _run(tmp_path, config=PoolConfig(count=20, batch_size=5, seed=5))
    with pytest.raises(PoolError, match="embedding_model"):
        _run(
            tmp_path,
            config=PoolConfig(count=20, batch_size=10, seed=5),
            provenance={"embedding_model": "other"},
        )


def test_pool_detects_inconsistent_files(tmp_path):
    _run(tmp_path, config=PoolConfig(count=10, batch_size=10, seed=5))
    rows = (tmp_path / POOL_FILE).read_text(encoding="utf-8").splitlines()
    (tmp_path / POOL_FILE).write_text("\n".join(rows[:7]) + "\n", encoding="utf-8")
    with pytest.raises(PoolError, match="incomplete batch"):
        _run(tmp_path)
    (tmp_path / POOL_FILE).write_text("\n".join(rows) + "\n", encoding="utf-8")
    (tmp_path / ATTEMPTS_FILE).unlink()
    with pytest.raises(PoolError, match=ATTEMPTS_FILE):
        _run(tmp_path)


def test_pool_counts_failed_replies_and_records_batch_hooks(tmp_path):
    writer = FakeWriter(fail_at={2, 3})
    seen = []
    result = _run(
        tmp_path,
        writer=writer,
        config=PoolConfig(count=10, batch_size=10, seed=5),
        before_batch=lambda batch: seen.append(batch) or 2.5,
        on_batch=lambda entry: seen.append(entry["batch"]),
    )
    assert len(result.rows) == 10
    stats = json.loads((tmp_path / STATS_FILE).read_text(encoding="utf-8"))
    assert stats["batches"][0]["rejections"] == {"failed_reply": 2}
    assert stats["batches"][0]["paused_seconds"] == 2.5
    assert seen == [1, 1]


def test_pool_stops_when_replies_keep_failing(tmp_path):
    # An Ollama outage must not spend the chunk visits: the batch stops, and writes nothing.
    writer = FakeWriter(fail_at=range(1, 6))
    with pytest.raises(PoolError, match="5 replies in a row"):
        _run(tmp_path, writer=writer, config=PoolConfig(count=10, batch_size=10, seed=5))
    assert len(writer.calls) == 5
    assert not (tmp_path / POOL_FILE).exists()


def test_pool_failed_replies_with_good_ones_between_do_not_stop_it(tmp_path):
    writer = FakeWriter(fail_at={1, 2, 3, 4, 6, 7, 8, 9})  # four, one good reply, four more
    result = _run(tmp_path, writer=writer, config=PoolConfig(count=10, batch_size=10, seed=5))
    assert len(result.rows) == 10
    stats = json.loads((tmp_path / STATS_FILE).read_text(encoding="utf-8"))
    assert stats["batches"][0]["rejections"] == {"failed_reply": 8}


def test_pool_candidates_skip_annexes_listing_other_laws():
    chunks = _chunks(articles=2, annexes=0, recitals=1) + [
        make_chunk("x1", "AI Act Annex I", PASSAGE, kind="annex"),
        make_chunk("x2", "AI Act Annex III(2)", PASSAGE, kind="annex"),
        make_chunk("x3", "AI Act Annex X", PASSAGE, kind="annex"),
    ]
    candidates = pool_candidates(chunks)
    assert [chunk.id for chunk in candidates["annex"]] == ["x2"]
    assert [chunk.id for chunk in candidates["article"]] == ["p1", "p2"]
    assert [chunk.id for chunk in candidates["recital"]] == ["p3"]


METRICS = """# HELP http_requests_total HTTP requests by route template, method and status.
# TYPE http_requests_total counter
http_requests_total{method="POST",route="/v1/ask",status="200"} %s
http_requests_total{method="POST",route="/v1/ask",status="502"} 1.0
http_requests_total{method="GET",route="/healthz",status="200"} 99.0
"""


def test_serving_activity_counts_ask_requests_and_tolerates_a_missing_api():
    activity = ServingActivity("http://127.0.0.1:8100", fetch=lambda url: METRICS % "4.0")
    assert activity.asks() == 5.0

    def unreachable(url):
        raise OSError("connection refused")

    assert ServingActivity("http://127.0.0.1:8100", fetch=unreachable).asks() is None


def test_wait_for_quiet_api_pauses_until_a_quiet_window():
    readings = iter([3.0, 5.0, 6.0, 6.0])
    sleeps = []
    waiter = wait_for_quiet_api(lambda: next(readings), quiet_s=60.0, sleep=sleeps.append)
    assert waiter(1) == 0.0  # the first reading sets the baseline
    assert waiter(2) == 120.0  # asks since then: wait until a window without new asks
    assert sleeps == [60.0, 60.0]
    no_api = wait_for_quiet_api(lambda: None, quiet_s=60.0, sleep=sleeps.append)
    assert no_api(1) == 0.0 and no_api(2) == 0.0


def test_a_finished_pool_loads_with_its_hash_and_seed(tmp_path):
    result = _run(tmp_path)
    pool = load_finished_pool(tmp_path)
    assert pool.rows == result.rows
    assert pool.sha256 == hashlib.sha256((tmp_path / POOL_FILE).read_bytes()).hexdigest()
    assert pool.seed == 5 and pool.count == 20


def test_an_unfinished_or_missing_pool_is_refused_with_the_command_that_finishes_it(tmp_path):
    with pytest.raises(PoolError, match="ragwatch drift pool"):
        load_finished_pool(tmp_path)  # nothing generated yet
    _run(tmp_path)
    lines = (tmp_path / POOL_FILE).read_text(encoding="utf-8").splitlines(keepends=True)
    (tmp_path / POOL_FILE).write_text("".join(lines[:10]), encoding="utf-8", newline="\n")
    with pytest.raises(PoolError, match="10 of the 20") as caught:
        load_finished_pool(tmp_path)
    assert "ragwatch drift pool" in str(caught.value)
    (tmp_path / STATS_FILE).unlink()
    with pytest.raises(PoolError, match=STATS_FILE):
        load_finished_pool(tmp_path)


def test_a_pool_with_a_repeated_id_is_refused(tmp_path):
    _run(tmp_path)
    lines = (tmp_path / POOL_FILE).read_text(encoding="utf-8").splitlines(keepends=True)
    lines[5] = lines[4]
    (tmp_path / POOL_FILE).write_text("".join(lines), encoding="utf-8", newline="\n")
    with pytest.raises(PoolError, match="repeats"):
        load_finished_pool(tmp_path)
