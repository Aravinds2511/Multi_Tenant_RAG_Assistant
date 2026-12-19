# Grounded Multi-Tenant RAG Assistant

A permission-aware, grounded Retrieval-Augmented Generation (RAG) assistant built with **PostgreSQL + `pgvector`**, **PostgreSQL Full-Text Search (FTS)**, **FastAPI**, and **Streamlit**. Supports PDF, DOCX, Markdown, and plain text ingestion across isolated tenants with inline `[chunk:<id>]` citations, two-layer abstention, and reproducible retrieval/answer evaluation.

---

## Architecture

```mermaid
flowchart LR
    Docs["corpus/ (PDF, DOCX, MD, TXT)"] --> Ingest["Ingestion Pipeline\n(Extract -> Structure Chunk -> SHA-256 Dedup)"]
    Ingest --> Embed["BAAI/bge-small-en-v1.5\n(384-dim embeddings)"]
    Embed --> PG[("PostgreSQL + pgvector\nHNSW + GIN tsvector\ntenant_id / classification / roles")]

    User["User / CLI / FastAPI / Streamlit"] --> Query["Query + Tenant + Roles"]
    Query --> Vec["Vector Search\n(pre-filtered)"]
    Query --> FTS["Keyword FTS\n(pre-filtered)"]
    PG --> Vec
    PG --> FTS
    Vec --> RRF["Hybrid RRF (k=60)"]
    FTS --> RRF
    RRF --> Gate{"Layer-1 Gate\nsim >= 0.55?"}
    Gate -- No --> Abstain["Abstain:\nI cannot answer this..."]
    Gate -- Yes --> LLM["Grounded LLM\n(<evidence> + [chunk:id])"]
    LLM --> Verify["Citation Validator\n(strip invalid IDs)"]
    Verify --> Out["Answer + Verified Citations"]
```

---

## Setup

### 1. Prerequisites
- Python `>= 3.12` and [`uv`](https://docs.astral.sh/uv/)
- Docker & Docker Compose (for PostgreSQL + `pgvector`)
- An LLM provider: local Ollama (`llama3.1:8b`), OpenRouter, OpenAI-compatible API, or Google Gemini

### 2. Start PostgreSQL (`pgvector`) & Install Dependencies
```bash
docker compose up -d
uv sync
```

### 3. Configure `.env`
Copy `.env.example` to `.env` and set your LLM provider:
```bash
cp .env.example .env
```
Supported `LLM_PROVIDER` values:
- `ollama` (`LLM_MODEL=llama3.1:8b`, `OLLAMA_BASE_URL=http://localhost:11434`)
- `openrouter` (`LLM_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free`, `LLM_API_KEY=...`)
- `openai` (`LLM_MODEL=...`, `LLM_API_KEY=...`, optional `LLM_BASE_URL`)
- `gemini` (`LLM_MODEL=gemini-2.5-flash`, `LLM_API_KEY=...`)

---

## Demo Commands

### Ingest & Ask via CLI
```bash
# Ingest tenant corpora
uv run rag ingest --tenant alpha --path corpus/tenant_alpha
uv run rag ingest --tenant beta --path corpus/tenant_beta

# Hybrid search (with optional --rewrite / --rerank)
uv run rag search --tenant alpha --query "How does two-way TLS validate a user?" --mode hybrid

# Ask a grounded question with citations
uv run rag ask --tenant alpha --question "What are the three main cost parameters of Argon2id?"
```

### FastAPI Service
```bash
uv run uvicorn rag_assistant.api.app:app --reload
```
Endpoints:
- `GET /health` — verifies PostgreSQL connectivity
- `POST /ingest` — ingests a directory for a `tenant_id`
- `POST /ask` — returns `{answer, citations: [{chunk_id, filename, page, snippet, score}], abstained}`

### Streamlit UI
```bash
uv run streamlit run src/rag_assistant/ui.py
```

### Run Tests & Evaluations
```bash
uv run pytest -q
uv run rag eval-retrieval --dataset eval/dev_set.jsonl --out eval/reports/baseline.json
uv run rag eval-ablation --dataset eval/dev_set.jsonl
uv run rag eval-answers --dataset eval/test_set.jsonl --out eval/reports/answers_test_after.json
```

---

## Evaluation Report

### 1. Retrieval Baseline (`eval/dev_set.jsonl`, 22 answerable / 6 unanswerable, `k=5`)
| Mode | Hit@5 | Recall@5 | MRR@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vector | `0.9545` | `0.8939` | `0.8712` | `27.43` | `59.60` |
| Keyword (FTS) | `0.2727` | `0.2727` | `0.2386` | `1.20` | `2.76` |
| **Hybrid (RRF)** | **`0.9545`** | **`0.8939`** | **`0.8712`** | **`26.26`** | **`46.60`** |

### 2. Step 2.9 Ablation (`eval/dev_set.jsonl`, `eval/reports/ablation.md`)
| Variant | Hit@5 | Recall@5 | MRR@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Hybrid Baseline** | **`0.9545`** | `0.8939` | **`0.8712`** | **`31.54`** | **`185.33`** |
| Hybrid + Reranker (`bge-reranker-base`, CPU) | `0.9545` | `0.9091` | `0.8485` | `8509.22` | `9004.49` |
| Hybrid + Rewriter + Reranker | `0.9545` | `0.9091` | `0.8485` | `11182.24` | `22469.62` |

*Decision:* Keep both reranker and query rewriter disabled by default (`USE_RERANKER=false`, `USE_QUERY_REWRITER=false`) because neither improved `Hit@5` or `MRR@5` while adding significant CPU/LLM latency.

### 3. Step 2.10 Answer Evaluation (Dev Before/After vs. Held-Out `test_set.jsonl`)
Evaluated with `nvidia/nemotron-3-ultra-550b-a55b:free` (OpenRouter). After auditing `dev_set.jsonl` (`eval/reports/failure_analysis.md`), we increased QA default `top_k` from `5` to `8` (`candidate_k=30`) to fix multi-chunk truncation (recovering both missing chunks on `dev_020`) and updated `JUDGE_SYSTEM_PROMPT` to check question completeness. On the dev re-run, `dev_018` abstained strictly because two expected chunks (`675`, `678`) remained outside `top_k=8` (`unanswerable` abstention stayed `6/6`).

| Metric | `dev_set.jsonl` (Before, `top_k=5`) | `dev_set.jsonl` (After, `top_k=8`) | `test_set.jsonl` (After, `top_k=8`) |
| --- | ---: | ---: | ---: |
| Total Questions (Answerable / Unanswerable) | `28` (`22` / `6`) | `28` (`22` / `6`) | `18` (`14` / `4`) |
| Abstention Accuracy (overall) | `1.0000` (`28/28`) | `0.9643` (`27/28`) | `1.0000` (`18/18`) |
| Unanswerable Abstention Accuracy | `1.0000` (`6/6`) | `1.0000` (`6/6`) | `1.0000` (`4/4`) |
| False Abstention Rate | `0.0000` (`0/22`) | `0.0455` (`1/22`) | `0.0000` (`0/14`) |
| Citation Validity Rate | `1.0000` | `1.0000` | `1.0000` |
| Answerable Citation Rate | `1.0000` | `0.9545` | `1.0000` |
| Mean Groundedness (1–5) | `5.0000` | `5.0000` (`21` judged) | `5.0000` (pass: `1.0000`) |
| Mean Citation Support (1–5) | `5.0000` | `5.0000` (`21` judged) | `5.0000` (pass: `1.0000`) |
| Retrieval Failures | `1` (`dev_006`) | `1` (`dev_006`) | `0` |
| Generation Failures | `0` | `1` (`dev_018`) | `0` |
| p50 / p95 Latency (ms) | `7450.29` / `16423.85` | `8597.36` / `20829.47` | `9120.96` / `30359.84` |

---

## Known Limits

- **No OCR for scanned PDFs:** `pymupdf` extracts embedded text only; image-only PDFs yield empty text.
- **No automated document deletion/tombstoning:** `ingest_directory` skips unchanged files via `SHA-256` and re-indexes modified files, but files deleted from disk remain in PostgreSQL until removed manually.
- **Single-hop / top-8 context window:** Multi-hop questions spanning 10+ scattered chunks across a large document can still exceed `top_k=8`.
- **CPU reranking latency:** On machines without compatible CUDA drivers, `BAAI/bge-reranker-base` runs on CPU (~8.5–9s per query).
- **LLM-as-judge self-evaluation:** Using the same hosted model for both generation and judging can exhibit leniency; human spot-audits (e.g., catching `dev_006` in `failure_analysis.md`) remain essential.
