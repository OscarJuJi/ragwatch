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

-- Each statement below that is a no-op on a complete schema still takes a table lock, so it
-- runs only when the catalogue says there is something to do: ADD COLUMN IF NOT EXISTS and
-- ALTER COLUMN ... DROP NOT NULL / DROP DEFAULT take ACCESS EXCLUSIVE, and CREATE INDEX IF NOT
-- EXISTS takes SHARE (measured on PostgreSQL 17.11), which would queue a start behind every
-- reader and writer of the table, and every one of them behind the start. The index guards
-- name the schema: an unqualified name would find the index of another schema on the search path.
DO $$
BEGIN
    IF to_regclass(quote_ident(current_schema()) || '.index_versions_single_active') IS NULL THEN
        CREATE UNIQUE INDEX IF NOT EXISTS index_versions_single_active
            ON index_versions (is_active) WHERE is_active;
    END IF;
END $$;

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

DO $$
BEGIN
    IF to_regclass(quote_ident(current_schema()) || '.chunks_embedding_hnsw') IS NULL THEN
        CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
    END IF;
END $$;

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
    judge_status    TEXT
);

-- Columns added in M5, for the worker. ADD COLUMN IF NOT EXISTS upgrades a database created
-- before them in place; on a new one, they follow the columns above.
-- - judge_claimed_at, judge_attempts: the judge job's claim on a pending request.
-- - synthetic: a probe (`ragwatch smoke`, request id smoke-...), not real traffic.
-- - dense_top_score: the best cosine similarity of the dense search, which the drift job's
--   out-of-domain rate reads; NULL when dense search was skipped.
-- lang stays NULL at write time: the drift job classifies the question.
DO $$
BEGIN
    IF (SELECT count(*) FROM pg_attribute
        WHERE attrelid = 'requests'::regclass AND NOT attisdropped
          AND attname IN ('judge_claimed_at', 'judge_attempts', 'synthetic', 'dense_top_score')) < 4
    THEN
        ALTER TABLE requests
            ADD COLUMN IF NOT EXISTS judge_claimed_at TIMESTAMPTZ,
            ADD COLUMN IF NOT EXISTS judge_attempts   INTEGER DEFAULT 0,
            ADD COLUMN IF NOT EXISTS synthetic        BOOLEAN NOT NULL DEFAULT false,
            ADD COLUMN IF NOT EXISTS dense_top_score  REAL;
    END IF;
END $$;

-- judge_status is NULL for a request the judge never sees, else its state in the judge queue:
-- sampled at write time (pending), claimed by the worker, then done, failed or dropped.
-- Before M5 it was NOT NULL DEFAULT 'none', which NULL replaces.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_attribute
               WHERE attrelid = 'requests'::regclass AND attname = 'judge_status'
                 AND NOT attisdropped AND (attnotnull OR atthasdef)) THEN
        ALTER TABLE requests ALTER COLUMN judge_status DROP NOT NULL,
                             ALTER COLUMN judge_status DROP DEFAULT;
        UPDATE requests SET judge_status = NULL WHERE judge_status = 'none';
    END IF;
END $$;
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'requests'::regclass AND conname = 'requests_judge_status_check'
    ) THEN
        ALTER TABLE requests ADD CONSTRAINT requests_judge_status_check
            CHECK (judge_status IN ('pending', 'claimed', 'done', 'failed', 'dropped'));
    END IF;
END
$$;

-- Time windows (drift) and the retention purge.
DO $$
BEGIN
    IF to_regclass(quote_ident(current_schema()) || '.requests_ts') IS NULL THEN
        CREATE INDEX IF NOT EXISTS requests_ts ON requests (ts);
    END IF;
END $$;
-- The judge claims the oldest pending requests; this index holds those alone.
DO $$
BEGIN
    IF to_regclass(quote_ident(current_schema()) || '.requests_judge_pending') IS NULL THEN
        CREATE INDEX IF NOT EXISTS requests_judge_pending
            ON requests (ts) WHERE judge_status = 'pending';
    END IF;
END $$;

-- The retention purge deletes requests only: ON DELETE CASCADE removes their feedback and
-- judge results with them.
CREATE TABLE IF NOT EXISTS feedback (
    id         BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL REFERENCES requests (id) ON DELETE CASCADE,
    ts         TIMESTAMPTZ NOT NULL DEFAULT now(),
    rating     TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    reason     TEXT
);

-- Finds a purged request's feedback without a scan of the table.
DO $$
BEGIN
    IF to_regclass(quote_ident(current_schema()) || '.feedback_request_id') IS NULL THEN
        CREATE INDEX IF NOT EXISTS feedback_request_id ON feedback (request_id);
    END IF;
END $$;

-- The judge job's verdict on a sampled request.
CREATE TABLE IF NOT EXISTS judge_results (
    request_id         TEXT PRIMARY KEY REFERENCES requests (id) ON DELETE CASCADE,
    ts                 TIMESTAMPTZ NOT NULL DEFAULT now(),
    judge_provider     TEXT NOT NULL,
    judge_model        TEXT NOT NULL,
    prompt_version     TEXT NOT NULL,
    faithfulness       REAL,
    relevance          REAL,
    n_claims           INTEGER,
    n_supported        INTEGER,
    unsupported_claims JSONB,
    raw                JSONB,
    duration_ms        REAL
);

-- One drift computation over a window of recent requests, written by the drift job; kept for
-- 90 days.
CREATE TABLE IF NOT EXISTS drift_reports (
    id                BIGSERIAL PRIMARY KEY,
    ts                TIMESTAMPTZ NOT NULL DEFAULT now(),
    window_n          INTEGER NOT NULL,
    js_topic          DOUBLE PRECISION,
    ood_rate          DOUBLE PRECISION,
    lang_es_share     DOUBLE PRECISION,
    thresholds        JSONB,
    alerting          JSONB,
    reference_version TEXT
);
