# Graded Retrieval Results (`firecrawl-v1`, `anchor_12`)

Track A = canonical File Hit (old). Track B = Answerable@5 / nDCG@5 (new).

## Dense chunking comparison

| Chunker | File HR@1 | Answerable@5 | nDCG@5 | MAP@5 |
|---------|-----------|--------------|--------|-------|
| document | 91.67% | **100%** | **0.875** | 0.861 |
| fixed_lines | 91.67% | **100%** | 0.784 | 0.750 |
| header_aware | 66.67% | **100%** | 0.758 | 0.724 |
| header_aware_split | 66.67% | **100%** | 0.758 | 0.724 |

Under graded answerability, all four dense chunkers are fully answerable on `anchor_12`.
The old File Hit@1 gap (91.67% vs 66.67%) was mostly **canonical-file preference**, not “no valid evidence.”

### Scrape query example

| System | File Hit@1 | Answerable@5 | grades@5 | top unique files |
|--------|------------|--------------|----------|------------------|
| header_aware dense | miss | **pass** | [2,2,2,2,2] | django, fastapi, flask, spring-boot, rails |
| fixed_lines dense | hit | **pass** | [3,2,2,2] | scrape.md, choosing-extractor, advanced-guide, php |

## Labels

Source of truth: `src/agentic_rag/eval/graded_anchor_12.json`  
Re-score without re-embedding: `python -m agentic_rag evidence rescore`

## Commands

```bash
python -m agentic_rag evidence registry
python -m agentic_rag evidence rescore
python -m agentic_rag evidence report
```
