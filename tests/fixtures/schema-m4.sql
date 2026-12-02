-- The schema of M0-M4, before the M5 worker: what an existing database was created with.
-- tests/integration/test_schema.py upgrades a database made from it in place.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS index_versions (
    version        TEXT PRIMARY KEY,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    manifest_sha   TEXT NOT NULL,
    chunker_config JSONB NOT NULL,
    embed_model    TEXT NOT NULL,
    n_chunks       INTEGER NOT NULL,
    is_active      BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE UNIQUE INDEX IF NOT EXISTS index_versions_single_active
    ON index_versions (is_active) WHERE is_active;

CREATE TABLE IF NOT EXISTS chunks (
    index_version TEXT NOT NULL REFERENCES index_versions (version) ON DELETE CASCADE,
    id            TEXT NOT NULL,
    act           TEXT NOT NULL,
    kind          TEXT NOT NULL,
    ref           TEXT NOT NULL,
    article       TEXT NOT NULL,
    provisions    TEXT[] NOT NULL,
    ref_tokens    TEXT[] NOT NULL,
    breadcrumb    TEXT NOT NULL,
    text          TEXT NOT NULL,
    n_tokens      INTEGER NOT NULL,
    url           TEXT NOT NULL,
    position      INTEGER NOT NULL,
    embedding     vector(1024) NOT NULL,
    PRIMARY KEY (index_version, id)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);

CREATE TABLE IF NOT EXISTS requests (
    id              TEXT PRIMARY KEY,
    ts              TIMESTAMPTZ NOT NULL DEFAULT now(),
    question        TEXT NOT NULL,
    lang            TEXT,
    query_embedding vector(1024),
    retrieved       JSONB NOT NULL,
    answer          TEXT NOT NULL,
    citations       JSONB NOT NULL,
    checks          JSONB NOT NULL,
    generated       BOOLEAN NOT NULL,
    provider        TEXT,
    model           TEXT,
    latency_ms      DOUBLE PRECISION NOT NULL,
    ttft_ms         DOUBLE PRECISION,
    tokens_in       INTEGER NOT NULL DEFAULT 0,
    tokens_out      INTEGER NOT NULL DEFAULT 0,
    cost_usd        DOUBLE PRECISION NOT NULL DEFAULT 0,
    degraded        TEXT[] NOT NULL DEFAULT '{}',
    variant         TEXT NOT NULL,
    release         TEXT NOT NULL,
    prompt_version  TEXT NOT NULL,
    index_version   TEXT NOT NULL,
    trace_id        TEXT,
    judge_status    TEXT NOT NULL DEFAULT 'none'
);

CREATE INDEX IF NOT EXISTS requests_ts ON requests (ts);

CREATE TABLE IF NOT EXISTS feedback (
    id         BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL REFERENCES requests (id) ON DELETE CASCADE,
    ts         TIMESTAMPTZ NOT NULL DEFAULT now(),
    rating     TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    reason     TEXT
);
