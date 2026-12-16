-- Migration 006: Include section_heading (weight A) in chunks.content_tsv alongside content (weight B)

DROP INDEX IF EXISTS idx_chunks_content_tsv_gin;

ALTER TABLE chunks
    DROP COLUMN IF EXISTS content_tsv;

ALTER TABLE chunks
    ADD COLUMN content_tsv tsvector
    GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(section_heading, '')), 'A') ||
        setweight(to_tsvector('english', content), 'B')
    ) STORED;

CREATE INDEX idx_chunks_content_tsv_gin
    ON chunks USING gin (content_tsv);
