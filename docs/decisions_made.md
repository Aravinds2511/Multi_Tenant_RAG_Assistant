# RAG Assistant — Architecture and Design Decisions

Evidence-backed answers to the 6 core architecture and evaluation questions from `requirements.md`.

---

## 1. How do you choose chunk size?

- **Trade-off:** Smaller chunks (~200–300 tokens) improve embedding precision for targeted facts but can split definitions/tables across boundaries; larger chunks (~600–800+ tokens) preserve context but dilute vector similarity and consume context budget.
- **Our choice:** We use **structure-aware chunking** (`chunk_strategy="structure"`, `chunk_size=400` tokens, `chunk_overlap=60` tokens) over extracted headings/paragraphs/pages, storing `section_heading`, `page_start`, `page_end`, and `chunking_version`.
- **Evidence:** With `400`-token structure-aware chunks and `BAAI/bge-small-en-v1.5` (384 dims), hybrid retrieval on `eval/dev_set.jsonl` (22 answerable questions) achieved **`Hit@5 = 0.9545`**, **`Recall@5 = 0.8939`**, and **`MRR@5 = 0.8712`**.

---

## 2. Why hybrid search?

- **Complementary failure modes:**
  - *Dense vector search* (`pgvector` HNSW cosine similarity) captures semantic paraphrases (e.g., *"two-way TLS client authentication"*), but can miss exact identifiers, error codes, or standard numbers.
  - *Keyword search* (PostgreSQL `tsvector` + GIN index, with weighted `section_heading`) excels at exact tokens (e.g., `MITRE ATT&CK T1110`, `Argon2id`, `NIST SP 800-63B`), though on `dev_set.jsonl` keyword-only scored **`Hit@5 = 0.2727`** (`p50 = 1.20 ms`).
- **Fusion:** Combining top-`20` candidates from both via **Reciprocal Rank Fusion (RRF, `k=60`)** preserves exact-match recall while maintaining **`Hit@5 = 0.9545`**, **`MRR@5 = 0.8712`**, and **`p50 = 26.26 ms`** (`p95 = 46.60 ms`).
- **Ablation check:** We also tested adding a local `BAAI/bge-reranker-base` cross-encoder and LLM query rewriter (`eval/reports/ablation.md`): neither improved `Hit@5` (`0.9545`) or `MRR@5` (`0.8485` vs `0.8712`) while increasing `p95` latency to `9004 ms` / `22470 ms` on CPU, so both remain disabled by default.

---

## 3. How do you know your RAG works?

We separate **retrieval evaluation** from **answer evaluation** on disjoint `eval/dev_set.jsonl` (28 questions: 22 answerable, 6 unanswerable) and held-out `eval/test_set.jsonl` (18 questions: 14 answerable, 4 unanswerable):
- **Retrieval (`eval-retrieval` on `dev_set.jsonl`):** `Hit@5 = 0.9545`, `Recall@5 = 0.8939`, `MRR@5 = 0.8712`.
- **Answer quality (`eval-answers`):**
  - *Deterministic checks:* `citation_id_valid` (no hallucinated `[chunk:<id>]` IDs), `abstention_accuracy` on unanswerable questions, and `false_abstention_rate` on answerable questions.
  - *LLM-as-judge + human audit:* 1–5 rubric for **Groundedness** and **Citation Support**, audited by hand to catch completeness gaps (like `dev_006` in `eval/reports/failure_analysis.md`) and separate retrieval failures from generation failures.
  - *Held-out `test_set.jsonl` (`answers_test_after.json`, `top_k=8`):* **`abstention_accuracy = 1.0000`** (18/18), **`false_abstention_rate = 0.0000`** (0/14), **`citation_validity_rate = 1.0000`**, **`mean_groundedness = 5.0000`**, **`mean_citation_support = 5.0000`**, **`retrieval_failures = 0`**, **`generation_failures = 0`**.

---

## 4. How do you prevent cross-tenant leakage?

- **Database-level & query-time enforcement:**
  - Every `documents` row stores `tenant_id`, `classification`, and `allowed_roles` (and every `chunks` row stores `tenant_id`, joined to `documents` on `(document_id, tenant_id)`).
  - Both `search_vectors` and `search_keywords` (and therefore `search_hybrid`) apply **mandatory pre-retrieval SQL `WHERE` filters** (`tenant_id = %s`, `classification = ANY(...)`, and `allowed_roles && ...`) **inside the database query before ranking/fusion** — never post-filtering in Python after retrieval.
- **Verification:** Covered by `tests/test_permissions.py` (verifying `tenant_alpha` cannot retrieve `tenant_beta` chunks, and role/classification restrictions block unauthorized documents even on exact keyword/vector matches).

---

## 5. What do you do when retrieval returns nothing useful?

We use **two-layer abstention** plus citation verification in `generate_grounded_answer`:
1. **Layer 1 (Pre-generation similarity gate):** If no chunks are retrieved or the top vector cosine similarity is below `ABSTENTION_THRESHOLD` (`0.55` by default; for hybrid mode, gated on top vector cosine similarity rather than raw RRF score), we immediately return `"I cannot answer this from the approved documents."` without calling the LLM.
2. **Layer 2 (LLM & citation enforcement):** The system prompt instructs the LLM to treat `<evidence>` as untrusted data and abstain if evidence is insufficient. If the LLM still generates an answer without any valid `[chunk:<id>]` citations (`require_citations=True`), we reject the response and return the abstention message.

---

## 6. How would you handle a corpus that changes daily?

- **Incremental, idempotent ingestion (already implemented):** `ingest_directory` computes a `SHA-256` hash per file (`documents.content_hash`) and skips unchanged files (`status = 'skipped'`), while re-chunking/re-embedding modified files transactionally.
- **Production extensions for daily scale:**
  - **Delete / tombstone handling:** Detect files removed from source storage and cascade-delete or soft-delete stale `documents`/`chunks` rows.
  - **Async background workers:** Offload `POST /ingest` to a task queue (e.g., Celery/ARQ/Dramatiq) so large PDF/DOCX batches do not block API requests.
  - **Versioned re-indexing:** Use `chunking_version` and `embedding_version` columns to roll out new chunking/embedding models via blue-green index backfill without downtime.
