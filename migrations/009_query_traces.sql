-- Migration 009: Query traces for RAG observability, latency breakdown, and admin metrics

CREATE TABLE IF NOT EXISTS query_traces (
    id UUID PRIMARY KEY,
    request_id TEXT,
    tenant_id TEXT NOT NULL CHECK (length(btrim(tenant_id)) > 0),
    user_id BIGINT REFERENCES users(id) ON DELETE SET NULL,
    retrieval_mode TEXT,
    question_text TEXT,
    rewritten_query TEXT,
    cache_hit BOOLEAN NOT NULL DEFAULT false,
    top_vector_score DOUBLE PRECISION,
    retrieved_chunk_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::bigint[],
    invalid_citation_ids BIGINT[] NOT NULL DEFAULT ARRAY[]::bigint[],
    abstained BOOLEAN NOT NULL DEFAULT false,
    abstention_reason TEXT,
    guardrail_action TEXT,
    guardrail_reasons TEXT[] NOT NULL DEFAULT ARRAY[]::text[],
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    llm_provider TEXT,
    llm_model TEXT,
    latencies_ms JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_traces_tenant_created
    ON query_traces (tenant_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_query_traces_created
    ON query_traces (created_at DESC);
