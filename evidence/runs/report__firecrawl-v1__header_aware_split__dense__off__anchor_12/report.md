# Evidence run: `report__firecrawl-v1__header_aware_split__dense__off__anchor_12`

- chunker: `header_aware_split`
- mode: `dense`
- reranker: `off`
- split: `anchor_12`
# Retrieval Performance Comparison Report

Side-by-side evaluation of Firecrawl documentation search techniques.

## Summary Metrics

| Retrieval Mode | Hit Rate @ 1 | Hit Rate @ 3 | Hit Rate @ 5 | MRR @ 5 |
|---|---|---|---|---|
| **DENSE** | 66.67% | 91.67% | 91.67% | 0.7778 |

## By doc_type (prose vs api-ref)

| Retrieval Mode | api-ref Hit@3 / MRR (n) | prose Hit@3 / MRR (n) |
|---|---|---|
| **DENSE** | 100% / 0.333 (1) | 91% / 0.818 (11) |

---

## Query-by-Query Rank Analysis

| Query (Category) | Expected Targets | DENSE Rank |
|---|---|---|
| "how to scrape a webpage" *(Feature)* | features/scrape.md | ❌ (Not Found) |
| "what is the crawl endpoint" *(API)* | api-reference/endpoint/crawl-post.md | 3 |
| "how do I use map search" *(API)* | features/map.md, api-reference/endpoint/map.md | 2 |
| "connect firecrawl to dify" *(Integration)* | developer-guides/workflow-automation/dify.md | 1 |
| "python sdk get started" *(SDK)* | quickstarts/python.md, sdks/overview.md | 1 |
| "how to set up mcp server" *(Concept)* | mcp-server.md | 2 |
| "what is lockdown mode" *(Feature)* | features/lockdown.md | 1 |
| "error codes and rate limit guidance" *(API)* | api-reference/errors.md | 1 |
| "browser interact playwright execution" *(Feature)* | features/interact.md, api-reference/endpoint/browser-execute.md | 1 |
| "how to generate brand style guides" *(Cookbook)* | developer-guides/cookbooks/brand-style-guide-generator-cookbook.md | 1 |
| "scrape amazon products" *(Guide)* | developer-guides/common-sites/amazon.md | 1 |
| "what is fire-1 extract agent" *(Agent)* | agents/fire-1-extract.md | 1 |
