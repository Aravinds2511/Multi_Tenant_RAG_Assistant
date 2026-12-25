-- Migration 008: Object storage metadata, tenant corpus versioning, and ingestion jobs

ALTER TABLE documents
    ALTER COLUMN content_hash DROP NOT NULL;

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS storage_backend TEXT NOT NULL DEFAULT 'local',
    ADD COLUMN IF NOT EXISTS object_key TEXT,
    ADD COLUMN IF NOT EXISTS file_size_bytes BIGINT,
    ADD COLUMN IF NOT EXISTS content_type TEXT,
    ADD COLUMN IF NOT EXISTS uploaded_by BIGINT REFERENCES users(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS version INTEGER NOT NULL DEFAULT 1;

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS chk_documents_storage_backend;

ALTER TABLE documents
    ADD CONSTRAINT chk_documents_storage_backend
    CHECK (storage_backend IN ('local', 's3'));

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS chk_documents_file_size_bytes;

ALTER TABLE documents
    ADD CONSTRAINT chk_documents_file_size_bytes
    CHECK (file_size_bytes IS NULL OR file_size_bytes >= 0);

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS chk_documents_version;

ALTER TABLE documents
    ADD CONSTRAINT chk_documents_version
    CHECK (version >= 1);

CREATE UNIQUE INDEX IF NOT EXISTS idx_documents_object_key_unique
    ON documents (object_key)
    WHERE object_key IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_documents_tenant_storage
    ON documents (tenant_id, storage_backend);

CREATE TABLE IF NOT EXISTS tenant_state (
    tenant_id TEXT PRIMARY KEY CHECK (length(btrim(tenant_id)) > 0),
    corpus_version BIGINT NOT NULL DEFAULT 1 CHECK (corpus_version >= 1),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    document_id BIGINT NOT NULL,
    requested_by BIGINT REFERENCES users(id) ON DELETE SET NULL,
    job_type TEXT NOT NULL CHECK (job_type IN ('ingest', 'reindex')),
    status TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'done', 'failed', 'retrying')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts >= 1),
    error_message TEXT,
    chunk_count INTEGER,
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT fk_ingestion_jobs_document_tenant
        FOREIGN KEY (document_id, tenant_id)
        REFERENCES documents (id, tenant_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_tenant_created
    ON ingestion_jobs (tenant_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_document_created
    ON ingestion_jobs (document_id, created_at DESC);
