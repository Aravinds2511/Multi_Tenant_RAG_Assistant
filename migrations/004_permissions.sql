-- Migration 004: Document classification and role-based access control columns

ALTER TABLE documents
    ADD COLUMN IF NOT EXISTS classification TEXT NOT NULL DEFAULT 'internal',
    ADD COLUMN IF NOT EXISTS allowed_roles TEXT[] NOT NULL DEFAULT ARRAY['employee']::text[];

ALTER TABLE documents
    DROP CONSTRAINT IF EXISTS chk_documents_classification;

ALTER TABLE documents
    ADD CONSTRAINT chk_documents_classification
    CHECK (classification IN ('public', 'internal', 'confidential', 'restricted'));

CREATE INDEX IF NOT EXISTS idx_documents_tenant_status_class
    ON documents (tenant_id, status, classification);

CREATE INDEX IF NOT EXISTS idx_documents_allowed_roles_gin
    ON documents USING gin (allowed_roles);
