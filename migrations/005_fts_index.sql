-- Migration 005: PostgreSQL Full-Text Search (FTS) column and GIN index on chunks

ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS content_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;

CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv_gin
    ON chunks USING gin (content_tsv);
