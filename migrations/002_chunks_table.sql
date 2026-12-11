-- Migration 002: Chunks table with offset contract, page spans, and tenant integrity

ALTER TABLE documents
    ADD CONSTRAINT uq_documents_id_tenant UNIQUE (id, tenant_id);

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL,
    tenant_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    section_heading TEXT,
    char_start INTEGER NOT NULL,
    char_end INTEGER NOT NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_chunks_doc_index UNIQUE (document_id, chunk_index),
    CONSTRAINT fk_chunks_document_tenant
        FOREIGN KEY (document_id, tenant_id)
        REFERENCES documents (id, tenant_id)
        ON DELETE CASCADE,
    CONSTRAINT chk_chunks_offsets CHECK (char_start >= 0 AND char_end > char_start),
    CONSTRAINT chk_chunks_pages CHECK (
        page_start IS NULL OR (page_start >= 1 AND page_end >= page_start)
    )
);

CREATE INDEX IF NOT EXISTS idx_chunks_tenant_doc
    ON chunks (tenant_id, document_id);
