# Span / Passage Retrieval Results (`firecrawl-v1`, `span_sensitive`)

18 section-sensitive queries with gold line spans. Metrics: **Span Hit@5** (any overlap with gold), **wrong-section** (right file, wrong lines), **mean best IoU**, **Span MRR**.

## Dense chunking A/B (primary)

| Chunker | File hit | Span hit | Wrong-section | Mean IoU | Span MRR | Mean chunk lines |
|---------|----------|----------|---------------|----------|----------|------------------|
| header_aware | 100% | **100%** | **0%** | **0.852** | 0.800 | 14.5 |
| header_aware_split | 100% | **100%** | **0%** | **0.852** | 0.797 | 18.7 |
| fixed_lines | 100% | 94.4% | 5.6% | 0.362 | 0.794 | 91.4 |
| document | 77.8% | 72.2% | 5.6% | 0.056 | 0.491 | 665.1 |

Header-aware dense wins on passage quality: perfect span hit, zero wrong-section, ~2.4× higher mean IoU than fixed windows. File Hit was already saturated for fixed/header dense — the gap only shows up once gold is section-level.

Document-level chunks “hit” spans only because the whole file overlaps; IoU stays near zero (huge union).

### Example: timing/cache options (`span_018`)

| System | Span hit | Best IoU | Top chunk |
|--------|----------|----------|-----------|
| header_aware dense | hit | 1.000 | `advanced-scraping-guide.md` L181–188 (exact section) |
| fixed_lines dense | **miss** (wrong section) | 0.000 | `features/scrape.md` L1121–1220 (nearby cache prose, wrong file section) |

Fixed windows can land in the right *topic neighborhood* (cache) while missing the annotated advanced-guide section. Header chunks map 1:1 to that heading.

IoU is not always higher for header-aware on very large gold sections (e.g. Actions L1007–1135): a 100-line fixed window can cover more of a long section than a tight header chunk — but span *hit* still favors header-aware overall.

## BM25 (control)

| Chunker | Span hit | Wrong-section | Mean IoU | Span MRR |
|---------|----------|---------------|----------|----------|
| header_aware | 83.3% | 5.6% | 0.666 | 0.699 |
| header_aware_split | 83.3% | 11.1% | 0.666 | 0.696 |
| fixed_lines | 66.7% | 5.6% | 0.298 | 0.399 |

Same ordering: section chunks > fixed windows on span IoU / hit.

## Why header-aware is the better default (for section answers)

Users ask for answers, not files. Fixed windows optimize for uniform length; header-aware optimizes for **document structure** — the same structure authors use to organize answers.

### Benefits / edge vs fixed-length

1. **Structural alignment** — Chunks map to headings (`## Caching`, `## PII redaction`). The retrieval unit matches how docs are written and how people skim.
2. **Higher passage fidelity** — Dense mean IoU **0.85 vs 0.36**. When it hits, the returned text is much closer to the gold section, not a partial overlap of a 90-line window.
3. **Fewer wrong-section failures** — Dense wrong-section **0% vs 5.6%**. Fixed can retrieve the right *topic neighborhood* (e.g. “cache”) while missing the annotated section — noise for generation and for users.
4. **Tighter context for the model** — Mean retrieved chunk ~**15 lines** vs ~**91**. Less irrelevant prose in the prompt → cleaner generation and lower token cost per hit.
5. **Same ranking advantage under BM25** — Not only an embedding trick; lexical retrieval also prefers section chunks on this set (span hit 83% vs 67%, IoU 0.67 vs 0.30).
6. **File Hit alone hides the win** — On graded Answerable@k (`anchor_12` dense) both tied at 100%. Header-aware’s advantage only appears when success = **right section**.

### What makes it a better choice

Prefer header-aware when:

- Answers live under markdown headings (API/docs corpora like Firecrawl).
- Downstream steps need a **focused passage** (cite, quote, generate).
- You care about precision of *which* part of a long page was retrieved.

Fixed-length remains reasonable when docs lack headings, sections are tiny/noisy, or you only score file-level discovery.

## Caveats

| Caveat | Detail |
|--------|--------|
| Span hit gap is real but modest | Dense **100% vs 94%** — fixed still often overlaps gold; the larger story is IoU + wrong-section + chunk size. |
| IoU can favor fixed on *huge* gold spans | Long sections (e.g. Actions ~130 lines): a 100-line window can cover more lines than a tight header chunk. Hit rate still favors header overall. |
| Small, biased gold set | **n = 18**, mostly `scrape.md` / advanced guide / errors — settles this corpus design, not all RAG. |
| Depends on heading quality | Flat or poorly headed docs give header-aware little to work with; oversized sections may still need split (`header_aware_split`). |
| File-level metrics can look worse | Coarser chunks can win canonical-file Hit@1 on vague queries (historical trap). Don’t use File Hit alone to pick a chunker. |
| Not the same as “generation is better” | Span eval proves better *retrieval of sections*; faithfulness of generated answers is a separate stage. |

## Labels & commands

- Gold set: `src/agentic_rag/eval/span_sensitive_set.json` (18 cases)
- Profile: `span_dense`

```bash
source src/agentic_rag/.env
python -m agentic_rag evidence matrix --profile span_dense --force
```
