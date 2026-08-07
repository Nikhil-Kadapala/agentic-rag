# Retrieval Evidence Results (`firecrawl-v1`)

## Claim status (after API matrix)

| Status | Count |
|--------|-------|
| reproduced | 5 |
| partially_reproduced | 2 |
| not_reproduced | 1 (OKF) |
| deferred | 1 (faithfulness) |

## Key dense / hybrid results (`anchor_12`)

| Chunker | Mode | Rerank | HR@1 | HR@5 | MRR@5 |
|---------|------|--------|------|------|-------|
| header_aware | dense | off | **66.67%** | **91.67%** | **0.7778** |
| header_aware_split | dense | off | 66.67% | 91.67% | 0.7778 |
| header_aware_split | hybrid_rrf | off | 66.67% | 91.67% | 0.7569 |
| header_aware_split | hybrid_score | off | 58.33% | 91.67% | 0.7000 |
| fixed_lines | dense | off | 91.67% | 91.67% | 0.9167 |
| fixed_lines | hybrid_rrf | off | 75.00% | 91.67% | 0.8333 |
| document | dense | off | 91.67% | 100.00% | 0.9583 |
| document | hybrid_rrf | off | 83.33% | 91.67% | 0.8750 |
| header_aware_split | bm25 | flashrank | 66.67% | 91.67% | 0.7917 |
| header_aware_split | hybrid_rrf | flashrank | 58.33% | 91.67% | 0.7111 |

`header_aware` + dense on `anchor_12` matches the TIMELAPSE/TASKS historical numbers exactly (HR@1 66.67%, HR@5 91.67%, MRR@5 0.7778).

Claim `2026-07-03-header-aware-gains` stays **partially_reproduced** because today's `fixed_lines` dense control scores *higher* than header-aware (91.67% HR@1), so the historical "boost vs naive baseline" is not directionally reproduced against the current fixed-window implementation. The absolute header-aware dense metrics are reproduced.

## harness_74 (header_aware_split)

| Mode | Rerank | HR@1 | HR@5 | MRR@5 |
|------|--------|------|------|-------|
| bm25 | off | 58.11% | 79.73% | 0.6691 |
| dense | off | 67.57% | 89.19% | 0.7633 |
| hybrid_rrf | off | 72.97% | 90.54% | 0.7995 |
| hybrid_rrf | flashrank | 66.22% | 91.89% | 0.7649 |

Hybrid RRF without reranker is the strongest full-harness config so far.

See `retrieval_evidence.html` for claim reconciliation.
