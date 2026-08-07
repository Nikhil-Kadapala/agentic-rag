# The Right Section Beats the Right File

> **~7 min read** · Measured comparison of header-aware vs fixed-length chunking for docs search.
>
> **Illustrated edition:** [`evidence/reports/blog-right-section.html`](./evidence/reports/blog-right-section.html)
> (open in a browser).
>
> Numbers: [`evidence/reports/span_passage.md`](./evidence/reports/span_passage.md). Earlier notes on how I chunk markdown: [Part 1](./BLOG.md).

---

Nobody opens docs asking for a file. They ask for an answer, and that answer usually lives under a heading.

Most retrieval evals still ignore that. They score a **file hit**: did anything from `features/scrape.md` show up in the top results? By that bar, a 100-line window that grazes the right page and a tight section that *is* the answer look the same. Coarser chunks can even “win” on vague questions while handing the model a noisier bag of prose.

On Firecrawl’s docs, header-aware chunking wins — but only if you score the passage, not the filename.

## Setup

I’m building a docs Q&A system over **Firecrawl’s public documentation** (a web-scraping API). The pages are long, technical, and full of real markdown headings — a fair place to test whether chunking should follow those headings or ignore them.

In retrieval-augmented generation (RAG), you split docs into **chunks**, embed or index them, search for the query, then generate an answer from what came back. The chunker decides what “a result” even is.

For the comparison below, I held everything else fixed: same docs snapshot, same embedding model (“dense” = embedding search), no reranker. Only the cut strategy changed. Keyword search (BM25) got a control run with the same ordering.

## A query that should return eight lines

Take: *“What timing and cache scrape options are documented in the advanced scraping guide?”*

A useful system returns the short **Timing and cache** section. An okay-looking system returns *something about caching* from a long scrape page. A file-level metric may call both a hit. Only one is text you’d paste into Slack.

> Success = the passage you’d paste into Slack. Not the whole file. Not a nearby window that shares a topic word.

## Two ways to cut the same docs

**Fixed windows** slide an N-line window across every file. Simple. Ignores structure — and can cut tables mid-row or merge unrelated topics into one embedding.

**Header-aware** treats markdown headings as boundaries. `## PII redaction` becomes a chunk. One topic, one vector, one unit the retriever can rank.

Under embedding search, typical retrieved chunks:

| Chunker | Typical retrieved chunk | Optimizes for |
|---------|-------------------------|----------------|
| header-aware | ~15 lines | Document structure |
| fixed lines | ~91 lines | Uniform length |
| whole document | ~665 lines | File discovery |

## The file-hit trap I fell into

Here’s the trap. On an earlier set of **12 questions**, I only checked whether the #1 result came from the one filename I’d labeled as “correct” — even when other pages also answered the question. By that score, fixed-length windows looked better:

| Chunker | Top result from “official” file | Any useful page in top 5? |
|---------|----------------------------------|---------------------------|
| fixed_lines | 91.7% | 100% |
| header_aware | 66.7% | 100% |

Header-aware wasn’t failing to find answers. It was finding other valid pages (framework quickstarts that also show how to scrape) while my scorecard demanded one preferred filename. Don’t pick a chunker with file hit alone.

## So I scored sections instead

That 12-query story made header-aware look worse on filenames. So I built a **second** eval: **18 questions** where the right answer is a specific section — e.g. the Timing and cache block in the advanced scraping guide — and I marked the exact line ranges. Same docs snapshot, same embedding model, no reranker. Only the cut strategy changed.

I scored each run against three ideas (the Slack-paste bar in metric form):

- **Section hit** — did any top result overlap the labeled lines?
- **Missed the gold span** — returned something related (often nearby cache/scrape prose) that does *not* overlap those lines.
- **Overlap score (IoU)** — from 0 to 1: how much the gold section and the retrieved chunk cover the same lines. Exact match on L181–188 → 1.0.

| Chunker | File hit | Section hit | Missed gold | Mean IoU | Mean lines |
|---------|----------|-------------|-------------|----------|------------|
| header_aware | 100% | **100%** | **0%** | **0.85** | 14.5 |
| fixed_lines | 100% | 94.4% | 5.6% | 0.36 | 91.4 |
| document | 77.8% | 72.2% | 5.6% | 0.06 | 665 |

**n = 18**, hand-picked section-sensitive questions on a few long pages. This is a decision aid for this corpus — not a leaderboard.

File hit for fixed and header was already saturated. The gap is passage quality: header-aware lands on the section; fixed often lands nearby; whole-document chunks “hit” only because the entire file overlaps the span. Keyword search showed the same ordering.

### The miss that sold me

Query: timing and cache options in the advanced guide.

| System | Result |
|--------|--------|
| header-aware | Exact section, `advanced-scraping-guide.md` L181–188, overlap **1.0** |
| fixed lines | Nearby cache prose in `features/scrape.md`, **missed gold**, overlap **0** |

Fixed found the topic neighborhood on another page. Header found the eight lines you’d paste.

## What I’d ship

Docs are written in headings, so chunks should be too. When header-aware hits, the text is about 2.4× closer to the labeled section than a fixed window. On this set it never missed the gold span under embedding search, and it returned ~15 lines instead of ~91.

I’d rather ship a system that returns the eight-line Timing and cache section than one that proudly finds `scrape.md` and dumps ninety lines of nearby prose.

Prefer heading cuts when answers live under markdown headings and you care which part of a long page comes back. Fixed windows still fit heading-poor text or jobs that only need file discovery.

## Limits

- **Section-hit gap is modest** (100% vs 94%). Bigger edges: overlap, missed-gold rate, chunk size.
- **Overlap can favor fixed on huge labeled spans** (e.g. a 100-line window vs a 130-line section).
- **Small set** — enough to pick a chunker for this corpus, not every docs site.
- **Headings have to be good**; oversized sections may need a size-cap split.
- **This is retrieval, not generation.**
- **File hit still flatters coarse chunks** — discovery signal, not the scorecard.

## Takeaway

Chunking decides what “a result” *is*. Fixed windows optimize for length. Header-aware optimizes for the structure authors already declared.

If your users want answers, score sections — not just files.

Finding the right file is easy. Finding the eight lines you’d paste into Slack is the actual job.

### If you want to reproduce

```bash
source src/agentic_rag/.env
python -m agentic_rag evidence matrix --profile span_dense --force
```

Gold spans: `src/agentic_rag/eval/span_sensitive_set.json`.
