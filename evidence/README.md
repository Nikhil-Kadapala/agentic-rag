# Retrieval Evidence Track

Reproducible reconstruction of TASKS.md retrieval claims (06/19–07/24) against the Firecrawl Markdown corpus.

## Quick start

```bash
# 1. Review the strategy
open evidence/STRATEGY.html

# 2. Snapshot the corpus + build the evaluation registry
python -m agentic_rag evidence snapshot
python -m agentic_rag evidence registry

# 3. Run offline BM25/grep matrix (no API key required)
python -m agentic_rag evidence matrix --profile offline --grade report

# 4. (Optional) API-backed dense/hybrid/rerank matrix
export GEMINI_API_KEY=...
python -m agentic_rag evidence matrix --profile api --grade report

# 5. Claim reconciliation report
python -m agentic_rag evidence report
open evidence/reports/retrieval_evidence.html
```

## Layout

| Path | Role |
|------|------|
| `STRATEGY.html` | Human-reviewable strategy |
| `corpus/snapshots/<id>/` | Immutable file hashes for the shared corpus |
| `datasets/` | Reconciled registry, case dumps, named splits |
| `runs/<run_id>/` | Isolated experiment artifacts |
| `reports/` | Claim reconciliation dashboard |

One common corpus snapshot; each experiment writes its own index + results under `runs/`.

## Splits

- `anchor_12` / `report_style` — 12 hand-curated queries from TIMELAPSE/BLOG
- `harness_74` — full retrieval harness (74 cases; not 75)
- `firecrawl_184` — supplemental grounding set

## Chunkers × modes

Chunkers: `fixed_lines`, `header_aware`, `header_aware_split`, `document`  
Modes: `grep`, `bm25`, `dense`, `hybrid_rrf`, `hybrid_score`  
Rerankers: `off`, `flashrank`
