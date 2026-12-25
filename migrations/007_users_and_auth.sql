-- Migration 007: Users table for JWT authentication and server-side RBAC

CREATE TABLE IF NOT EXISTS users (
    id BIGSERIAL PRIMARY KEY,
    email TEXT NOT NULL UNIQUE CHECK (email = lower(email) AND length(btrim(email)) > 0),
    password_hash TEXT NOT NULL,
    tenant_id TEXT NOT NULL CHECK (length(btrim(tenant_id)) > 0),
    roles TEXT[] NOT NULL DEFAULT ARRAY['employee']::text[],
    allowed_classifications TEXT[] NOT NULL DEFAULT ARRAY['public', 'internal']::text[]
        CHECK (
            allowed_classifications <@ ARRAY['public', 'internal', 'confidential', 'restricted']::text[]
        ),
    is_admin BOOLEAN NOT NULL DEFAULT false,
    is_active BOOLEAN NOT NULL DEFAULT true,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_users_tenant_email
    ON users (tenant_id, email);
