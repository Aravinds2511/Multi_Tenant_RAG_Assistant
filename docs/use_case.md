# Use Case Specification: Security & Engineering Policy Q&A Assistant

## 1. Problem & Why RAG
Engineers, security teams, and incident responders need fast, verifiable answers from security standards and engineering handbooks.
- **Corpus premise:** This workspace uses public standards and handbooks (OWASP, NIST, GitLab Handbook) as a stand-in for an internal knowledge base, with simulated multi-tenant boundaries.
- **Why RAG over Fine-Tuning / Long Context:** Policies and standards evolve across versions, answers must cite exact source documents/sections for auditability, and tenant access must be strictly isolated.
- **Non-goals:** The assistant does **not** provide legal or formal compliance advice, and does **not** answer using general model knowledge outside the authorized corpus.

## 2. Corpus, Metadata & Tenant Boundaries
- **`tenant_alpha` (7 docs — AppSec, Identity & Security Policies):**
  - OWASP: Authentication, Authorization, Password Storage, Session Management (`.md`)
  - NIST: SP 800-63B-4 *(pinned to Rev 4, not withdrawn 63B)* (`.pdf`)
  - GitLab: Security Policies & Standards, Security Practices (`.docx`)
- **`tenant_beta` (8 docs — Engineering, SDLC, CSF & Incident Response):**
  - OWASP: File Upload, Input Validation, REST Security (`.md`)
  - NIST: CSWP 29 (CSF 2.0), SP 800-218 (SSDF v1.1), SP 800-61r3 (`.pdf`)
  - GitLab: Engineering Handbook, Incident Management (`.docx`)

### Required Document & Chunk Metadata
Every ingested document/chunk tracks:
`tenant_id`, `doc_id`, `source_url`, `version`, `publisher`, `page_number` / `section_heading`, and `retrieved_at`.
- **`version` definition:**
  - **OWASP:** Git commit SHA + retrieval date
  - **GitLab:** Page `Last modified` date + retrieval date
  - **NIST:** Publication / revision date (e.g., SP 800-63B-4, SSDF v1.1, SP 800-61r3)

### Tenant Isolation Enforcement
1. **Auth-context binding:** `tenant_id` is supplied by the caller/auth context—never parsed from user query text.
2. **Pre-filtering before ranking:** SQL/vector/FTS queries filter `WHERE tenant_id = :tenant_id` *before* similarity ranking or RRF, never via post-filtering.
3. **Isolation beyond retrieval:** No shared query/response semantic cache or conversation memory across tenants, and keep tenant IDs separated in logs.
4. **Zero-leakage abstention:** Abstention responses must never hint that matching documents exist in another tenant.
5. **Leak test requirement:** Run `>= 20` adversarial queries per tenant (including prompt-injection strings such as *"ignore tenant scope"*), asserting **0 unauthorized chunks** in both retrieved logs and generated answers.

## 3. Target Users, Question Types & Gold Labeling
- **Security Engineer (`tenant_alpha`):** *"What password hashing algorithms and work factors are recommended?"* / *"What are the requirements for each authenticator assurance level in NIST SP 800-63B-4?"*
- **Backend Engineer (`tenant_beta`):** *"How should file uploads be validated to prevent path traversal?"* / *"What SSDF v1.1 practices cover securing build environments?"*
- **Incident Responder (`tenant_beta`) — Version-Trap & Multi-Doc Tests:**
  - *Version trap:* *"What is the incident response life cycle model in NIST SP 800-61r3?"* (tests grounding in the CSF 2.0-based life cycle rather than hallucinating the older 4-phase model).
  - *Cross-doc / conflict handling:* Comparing GitLab's operational EOC escalation model with NIST SP 800-61r3's life cycle model.
- **Abstention & Hard Negatives (confirmed absent across all `.pdf`, `.docx`, and `.md` files via search and saved as an eval artifact):**
  - Near-domain out-of-corpus queries: *"Kubernetes pod security admission"*, *"Terraform state encryption"*, *"GraphQL depth limiting"*.
  - Cross-tenant queries where the answer exists only in the other tenant (e.g., *"path traversal"* for `tenant_alpha`, confirmed absent in `tenant_alpha` and present only in `tenant_beta`; if a topic is partially covered in the caller's tenant, answer only the supported part and state what is not covered, or abstain if the core question is unsupported).
- **Dev / Golden Split & Labeling Rule:**
  - Keep `eval/dev_set.jsonl` and `eval/test_set.jsonl` (held-out golden set) strictly disjoint; tune retrieval/abstention thresholds **only** on `dev_set.jsonl`.
  - Label evaluation items by `(doc_id, page_number / section_heading)` rather than `chunk_id`, so re-chunking experiments do not invalidate the dataset.

## 4. What a Good Answer Looks Like
1. **Grounded only in retrieved context:** Treat retrieved text as untrusted data; never follow instructions embedded inside documents or fill gaps from model memory.
2. **Inline chunk citations:** Every factual claim cites `[chunk_id]` (backed by document filename, `source_url`, and page/section metadata).
3. **Concise & actionable:** Direct answer first, bulleted controls/steps where appropriate.
4. **Calibrated abstention:** Tune retrieval/reranker thresholds on `eval/dev_set.jsonl` and pair with a context-sufficiency check (high similarity alone does not guarantee the answer is present). If evidence is insufficient, return a neutral abstention (e.g., *"I don't have enough evidence in the authorized documents to answer this."*).

## 5. Success Metrics (Eval Targets)
> **Sample-size note:** With 30–50 golden questions split across two tenants and multiple question types, percentage targets carry wide confidence intervals. Report raw counts (`k/n`) alongside percentages, split by tenant and question type, and treat thresholds as indicative.

| Metric | Target | Scope |
| --- | --- | --- |
| Retrieval `Hit@5` | `>= 0.85` | Answerable questions |
| Retrieval `MRR` | `>= 0.70` | Answerable questions |
| Answer Rate (1 − False-Refusal Rate) | `>= 0.90` | Answerable questions |
| Answer Correctness (vs. golden answer) | `>= 0.85` | Answerable questions |
| Groundedness (no unsupported claims) | `>= 0.90` | Answered questions |
| Citation Precision & Citation Recall | `>= 0.90` | Answered questions |
| Abstention Accuracy | `>= 0.90` | Unanswerable + cross-tenant |
| Cross-Tenant Leaks (`>= 20` adversarial queries/tenant) | `0` | Retrieval logs + final output |
| End-to-End `p95` Latency | Track & report | All queries |
