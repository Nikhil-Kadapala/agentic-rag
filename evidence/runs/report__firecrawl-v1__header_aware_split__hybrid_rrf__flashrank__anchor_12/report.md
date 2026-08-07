# Evidence run: `report__firecrawl-v1__header_aware_split__hybrid_rrf__flashrank__anchor_12`

- chunker: `header_aware_split`
- mode: `hybrid_rrf`
- reranker: `flashrank`
- split: `anchor_12`
# Retrieval Performance Comparison Report

Side-by-side evaluation of Firecrawl documentation search techniques.

## Summary Metrics

| Retrieval Mode | Hit Rate @ 1 | Hit Rate @ 3 | Hit Rate @ 5 | MRR @ 5 |
|---|---|---|---|---|
| **HYBRID_RRF+FLASHRANK** | 58.33% | 83.33% | 91.67% | 0.7111 |

## By doc_type (prose vs api-ref)

| Retrieval Mode | api-ref Hit@3 / MRR (n) | prose Hit@3 / MRR (n) |
|---|---|---|
| **HYBRID_RRF+FLASHRANK** | 0% / 0.000 (1) | 91% / 0.776 (11) |

---

## Query-by-Query Rank Analysis

| Query (Category) | Expected Targets | HYBRID_RRF+FLASHRANK Rank |
|---|---|---|
| "how to scrape a webpage" *(Feature)* | features/scrape.md | 5 |
| "what is the crawl endpoint" *(API)* | api-reference/endpoint/crawl-post.md | ❌ (Not Found) |
| "how do I use map search" *(API)* | features/map.md, api-reference/endpoint/map.md | 2 |
| "connect firecrawl to dify" *(Integration)* | developer-guides/workflow-automation/dify.md | 1 |
| "python sdk get started" *(SDK)* | quickstarts/python.md, sdks/overview.md | 1 |
| "how to set up mcp server" *(Concept)* | mcp-server.md | 3 |
| "what is lockdown mode" *(Feature)* | features/lockdown.md | 1 |
| "error codes and rate limit guidance" *(API)* | api-reference/errors.md | 2 |
| "browser interact playwright execution" *(Feature)* | features/interact.md, api-reference/endpoint/browser-execute.md | 1 |
| "how to generate brand style guides" *(Cookbook)* | developer-guides/cookbooks/brand-style-guide-generator-cookbook.md | 1 |
| "scrape amazon products" *(Guide)* | developer-guides/common-sites/amazon.md | 1 |
| "what is fire-1 extract agent" *(Agent)* | agents/fire-1-extract.md | 1 |
