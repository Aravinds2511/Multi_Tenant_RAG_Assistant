# Step 2.10 Failure Analysis & Answer Evaluation Report

- **Dataset (Dev):** `eval/dev_set.jsonl` (28 questions: 22 answerable, 6 unanswerable)
- **Model:** `nvidia/nemotron-3-ultra-550b-a55b:free` via OpenRouter (`LLM_PROVIDER=openrouter`)
- **Baseline Report:** `eval/reports/answers_dev_before.json`

---

## 1. Baseline Metrics (`dev_set.jsonl` — Before)

| Metric | Value |
| --- | ---: |
| Abstention Accuracy (overall) | `1.0000` (28/28) |
| Unanswerable Abstention Accuracy | `1.0000` (6/6) |
| False Abstention Rate | `0.0000` (0/22) |
| Citation Validity Rate | `1.0000` |
| Answerable Citation Rate | `1.0000` |
| Mean Groundedness (LLM Judge) | `5.0000` (pass: `1.0000`) |
| Mean Citation Support (LLM Judge) | `5.0000` (pass: `1.0000`) |
| Retrieval Failures | `1` (`dev_006`) |
| Generation Failures | `0` |
| p50 / p95 Latency (ms) | `7450.29` / `16423.85` |

---

## 2. Failure Analysis Table (Dev Audit)

| Question | Failure Type (Retrieval vs Generation) | Root Cause | Fix |
| --- | --- | --- | --- |
| `dev_006`: *What usability and accessibility considerations does NIST SP 800-63B-4 define for biometrics, disabilities, and small form-factor authenticators?* | Retrieval | Expected chunks `[266, 267, 268]` were ranked outside `top_k=5` / `candidate_k=20` (vector ranks 18 and 22; `262` and `249` biometrics overview ranked higher). | Increase QA default `top_k` from `5` to `8` and `candidate_k` from `20` to `30` in `qa.py` / `cli.py`. |
| `dev_006` (Judge Blind Spot) | Evaluation / Judge | LLM judge scored the answer `5/5` even though it only covered biometrics (`262`, `249`) and missed disabilities and small form-factor authenticators. | Update `JUDGE_SYSTEM_PROMPT` in `answer_metrics.py` to require question-completeness coverage (penalizing omitted sub-parts unless explicitly noted). |
| `dev_018`: *What are the three types of authentication controls in the authorization policy?* (`missing: [675, 678]`) | Retrieval (partial recall) | Chunk `675` ranked `#9` in hybrid search and was truncated by `top_k=5`. | Increase QA default `top_k` from `5` to `8` (and `candidate_k` to `30`). |
| `dev_020`: *What are the key elements of the vulnerability management program?* (`missing: [685, 686]`) | Retrieval (partial recall) | Chunks `686` and `685` ranked `#6` and `#8` in hybrid search and were truncated by `top_k=5`. | Increase QA default `top_k` from `5` to `8` (recovering both `#6` and `#8`). |

*(Also fixed a circular import between `rag_assistant.retrieval.query_rewriter` and `rag_assistant.generation.qa` discovered during retrieval diagnostics.)*

---

## 3. Human Audit & Held-Out `test_set.jsonl` Verification

- **Human Audit (`answers_dev_before.json`):** Reviewed the generated answers and confirmed they look good, while noting the `dev_006` retrieval/completeness gap documented above.
- **Held-Out `eval/test_set.jsonl` (`answers_test_after.json`, 18 questions: 14 answerable, 4 unanswerable, `top_k=8`):**

| Metric | `dev_set.jsonl` (Before, `top_k=5`) | `test_set.jsonl` (After, `top_k=8`) |
| --- | ---: | ---: |
| Abstention Accuracy (overall) | `1.0000` (28/28) | `1.0000` (18/18) |
| Unanswerable Abstention Accuracy | `1.0000` (6/6) | `1.0000` (4/4) |
| False Abstention Rate | `0.0000` (0/22) | `0.0000` (0/14) |
| Citation Validity Rate | `1.0000` | `1.0000` |
| Answerable Citation Rate | `1.0000` | `1.0000` |
| Mean Groundedness (LLM Judge) | `5.0000` | `5.0000` (pass: `1.0000`) |
| Mean Citation Support (LLM Judge) | `5.0000` | `5.0000` (pass: `1.0000`) |
| Retrieval Failures | `1` (`dev_006`) | `0` |
| Generation Failures | `0` | `0` |
| p50 / p95 Latency (ms) | `7450.29` / `16423.85` | `9120.96` / `30359.84` |
