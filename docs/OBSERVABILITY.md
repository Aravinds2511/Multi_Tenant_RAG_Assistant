# Observability Guide (Langfuse Cloud + PostgreSQL Traces)

> Setup notes for **Step 1.5**: dual-sink observability combining **PostgreSQL `query_traces`** (tenant-scoped metrics & feedback join) with **Langfuse Cloud (Free Hobby Tier)** (optional visual traces, token/cost dashboards, no-op fallback when unconfigured).

## 1. Langfuse Cloud Setup (Free Hobby Tier)

1. Sign up at [cloud.langfuse.com](https://cloud.langfuse.com) (Hobby tier: free, no credit card, 50k units/mo, 30-day retention).
2. Create a project and generate a **Public Key** (`pk-lf-...`) and **Secret Key** (`sk-lf-...`).
3. Add them to `.env`:
   ```bash
   LANGFUSE_ENABLED=true
   LANGFUSE_PUBLIC_KEY=pk-lf-...
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_HOST=https://cloud.langfuse.com
   OBSERVABILITY_CAPTURE_CONTENT=false
   ```

When `LANGFUSE_ENABLED=false` or keys are unset, the tracer wrapper in `src/rag_assistant/observability/tracing.py` acts as a clean no-op with zero errors—`query_traces` and `/api/v1/admin/*` continue working normally.

## 2. Privacy & Content Capture Policy

- `OBSERVABILITY_CAPTURE_CONTENT=false` (default): raw question and answer text are replaced with `[redacted len=... sha256=...]` before being sent to **Langfuse Cloud**.
- **PostgreSQL `query_traces.question_text`** still stores the tenant-owned raw question so tenant admins can inspect traces and Step 2.4 can link feedback back to evaluation candidates.
- Set `OBSERVABILITY_CAPTURE_CONTENT=true` only for non-sensitive corpora or local demo environments.

## 3. Correlation Across Systems

Every HTTP request carries an `X-Request-ID` header (stored in `request_id_var`), which links:
- Structured JSON application logs
- PostgreSQL `query_traces.request_id`
- Langfuse Cloud trace metadata

## 4. Admin Metrics Endpoints (Tenant-Scoped, `require_admin`)

- `GET /api/v1/admin/metrics?window_hours=24` — total queries, p50/p95 latency, abstention count/rate & breakdown by reason, cache hit rate, error rate, token totals, invalid citation count.
- `GET /api/v1/admin/guardrails?window_hours=24` — counts grouped by `guardrail_action` and `guardrail_reasons`.
- `GET /api/v1/admin/traces?limit=50` — recent query trace records for the calling admin's tenant.
