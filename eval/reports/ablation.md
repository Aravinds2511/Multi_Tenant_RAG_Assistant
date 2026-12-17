# Step 2.9 Ablation Report: Query Rewriting & Reranking

- **Dataset:** `eval/dev_set.jsonl` (22 answerable, 6 unanswerable)
- **Match Mode:** `chunk_id` | **k:** `5` | **candidate_k:** `20`
- **Generated:** 2026-12-17T05:36:06.900188+00:00

## Comparison

| Variant | Hit@5 | Recall@5 | MRR@5 | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid Baseline | 0.9545 | 0.8939 | 0.8712 | 31.54 | 185.33 |
| Hybrid + Reranker | 0.9545 | 0.9091 | 0.8485 | 8509.22 | 9004.49 |
| Hybrid + Rewriter + Reranker | 0.9545 | 0.9091 | 0.8485 | 11182.24 | 22469.62 |

## Decision

- **Reranker:** Drop / keep optional (no net Hit@5/MRR@5 gain over baseline).
- **Query Rewriter:** Keep disabled by default (adds latency p95 9004.49ms -> 22469.62ms without improving Hit@5/MRR@5).
- **Runtime Note:** `BAAI/bge-reranker-base` and `llama3.1:8b` ran on CPU (PyTorch CUDA driver mismatch), which accounts for the multi-second stage-2 reranking and rewriting latencies.
