# Evidence run: `report__firecrawl-v1__header_aware__bm25__off__harness_74`

- chunker: `header_aware`
- mode: `bm25`
- reranker: `off`
- split: `harness_74`
# Retrieval Performance Comparison Report

Side-by-side evaluation of Firecrawl documentation search techniques.

## Summary Metrics

| Retrieval Mode | Hit Rate @ 1 | Hit Rate @ 3 | Hit Rate @ 5 | MRR @ 5 |
|---|---|---|---|---|
| **BM25** | 59.46% | 74.32% | 77.03% | 0.6698 |

## By doc_type (prose vs api-ref)

| Retrieval Mode | api-ref Hit@3 / MRR (n) | prose Hit@3 / MRR (n) |
|---|---|---|
| **BM25** | 57% / 0.476 (21) | 81% / 0.747 (53) |

---

## Query-by-Query Rank Analysis

| Query (Category) | Expected Targets | BM25 Rank |
|---|---|---|
| "how to scrape a webpage" *(Feature)* | features/scrape.md | 5 |
| "what is the crawl endpoint" *(API)* | api-reference/endpoint/crawl-post.md | ❌ (Not Found) |
| "how do I use map search" *(API)* | features/map.md, api-reference/endpoint/map.md | 3 |
| "connect firecrawl to dify" *(Integration)* | developer-guides/workflow-automation/dify.md | 1 |
| "python sdk get started" *(SDK)* | quickstarts/python.md, sdks/overview.md | 1 |
| "how to set up mcp server" *(Concept)* | mcp-server.md | ❌ (Not Found) |
| "what is lockdown mode" *(Feature)* | features/lockdown.md | 1 |
| "error codes and rate limit guidance" *(API)* | api-reference/errors.md | ❌ (Not Found) |
| "browser interact playwright execution" *(Feature)* | features/interact.md, api-reference/endpoint/browser-execute.md | 2 |
| "how to generate brand style guides" *(Cookbook)* | developer-guides/cookbooks/brand-style-guide-generator-cookbook.md | 1 |
| "scrape amazon products" *(Guide)* | developer-guides/common-sites/amazon.md | 1 |
| "what is fire-1 extract agent" *(Agent)* | agents/fire-1-extract.md | 1 |
| "how to get research paper information by id" *(API)* | api-reference/endpoint/research-paper.md | 1 |
| "how to list my firecrawl monitors" *(API)* | api-reference/endpoint/monitor-list.md | ❌ (Not Found) |
| "how to manually run a monitor" *(API)* | api-reference/endpoint/monitor-run.md | ❌ (Not Found) |
| "how to stop a firecrawl job" *(API)* | api-reference/endpoint/crawl-delete.md | ❌ (Not Found) |
| "how to delete a firecrawl monitor" *(API)* | api-reference/endpoint/monitor-delete.md | 1 |
| "how to list my active crawl jobs" *(API)* | api-reference/endpoint/crawl-active.md | ❌ (Not Found) |
| "find research papers related by intent" *(API)* | api-reference/endpoint/research-related-papers.md | 2 |
| "how to know when batch scrape finishes" *(API)* | api-reference/endpoint/webhook-batch-scrape-completed.md | ❌ (Not Found) |
| "check firecrawl job progress" *(API)* | api-reference/endpoint/crawl-get.md | ❌ (Not Found) |
| "how to retrieve batch scrape job errors" *(API)* | api-reference/endpoint/batch-scrape-get-errors.md | 2 |
| "how to submit search feedback" *(API)* | api-reference/endpoint/search-feedback.md | 1 |
| "check firecrawl batch scrape job status" *(API)* | api-reference/endpoint/batch-scrape-get.md | ❌ (Not Found) |
| "webhook event for page scraped" *(API)* | api-reference/endpoint/webhook-crawl-page.md | 1 |
| "how to parse a local document" *(API)* | features/parse.md, api-reference/endpoint/parse.md | 1 |
| "how to get errors from a crawl job" *(API)* | api-reference/endpoint/crawl-get-errors.md | 2 |
| "automate browser actions on a scraped page" *(API)* | api-reference/endpoint/scrape-execute.md | 2 |
| "how to search github issues with firecrawl api" *(API)* | api-reference/endpoint/research-github-search.md | ❌ (Not Found) |
| "webhook notification for batch scrape job start" *(API)* | api-reference/endpoint/webhook-batch-scrape-started.md | 1 |
| "how to get monitor check details by ID" *(API)* | api-reference/endpoint/monitor-check-get.md | 1 |
| "how to search research papers by author" *(API)* | api-reference/endpoint/research-search-papers.md | 1 |
| "how to add firecrawl to sourcegraph amp" *(SDK)* | quickstarts/amp.md | 1 |
| "firecrawl .net quick start" *(SDK)* | quickstarts/dotnet.md | 3 |
| "add firecrawl web scraping to opencode" *(SDK)* | quickstarts/opencode.md | 1 |
| "how to add firecrawl to antigravity" *(SDK)* | quickstarts/antigravity.md | 1 |
| "Setup Firecrawl on Vercel" *(SDK)* | quickstarts/vercel-marketplace.md | 2 |
| "how to use firecrawl in java" *(SDK)* | quickstarts/java.md | 1 |
| "how to use firecrawl in ruby" *(SDK)* | quickstarts/ruby.md | 2 |
| "build web scraping api fastify firecrawl" *(SDK)* | quickstarts/fastify.md | 1 |
| "how to use firecrawl with nous hermes" *(SDK)* | quickstarts/nous-research.md | 1 |
| "how to use Firecrawl with NestJS" *(SDK)* | quickstarts/nestjs.md | 1 |
| "integrate firecrawl with next.js app router" *(SDK)* | quickstarts/nextjs.md | 1 |
| "firecrawl fastapi integration example" *(SDK)* | quickstarts/fastapi.md | 1 |
| "build web scraping api with express" *(SDK)* | quickstarts/express.md | 1 |
| "how to integrate firecrawl into cursor" *(SDK)* | quickstarts/cursor.md | ❌ (Not Found) |
| "add Firecrawl web scraping to Codex CLI" *(SDK)* | quickstarts/codex-cli.md | 1 |
| "firecrawl customize scrape options and formats" *(Concept)* | advanced-scraping-guide.md | 1 |
| "how to run firecrawl locally" *(Concept)* | contributing/self-host.md | 1 |
| "extract financial data for investment analysis" *(Concept)* | use-cases/investment-finance.md | 1 |
| "extract product details from e-commerce websites" *(Concept)* | use-cases/product-ecommerce.md | 1 |
| "how to monitor competitor websites for changes" *(Concept)* | use-cases/competitive-intelligence.md | 1 |
| "migrate website content to a new platform" *(Concept)* | use-cases/data-migration.md | 1 |
| "how to use webhooks with firecrawl" *(Concept)* | webhooks/overview.md | ❌ (Not Found) |
| "compare firecrawl cloud and self-hosted" *(Concept)* | contributing/open-source-or-cloud.md | ❌ (Not Found) |
| "how to debug firecrawl with an ai agent" *(Feature)* | features/ask.md | 1 |
| "What are Firecrawl's monitoring capabilities?" *(Feature)* | features/monitoring.md | ❌ (Not Found) |
| "how to perform a web search with Firecrawl" *(Feature)* | features/search.md | 1 |
| "firecrawl research index capabilities" *(Feature)* | features/research.md | ❌ (Not Found) |
| "find data across websites automatically" *(Feature)* | features/agent.md | 5 |
| "convert private file to markdown" *(Feature)* | features/parse.md, api-reference/endpoint/parse.md | 1 |
| "Monitor specific URLs for content changes" *(Feature)* | features/monitoring-page.md | 1 |
| "how to recursively crawl a website" *(Feature)* | features/crawl.md | 1 |
| "firecrawl real-world application examples" *(Guide)* | developer-guides/examples.md | 1 |
| "how to add web scraping to claude ai" *(Guide)* | developer-guides/mcp-setup-guides/claude-ai.md | 2 |
| "connect mcp client without api key in url" *(Guide)* | developer-guides/mcp-setup-guides/oauth.md | 1 |
| "how to connect Firecrawl to ChatGPT" *(Guide)* | developer-guides/mcp-setup-guides/chatgpt.md | 1 |
| "how to set up firecrawl in factory ai" *(Guide)* | developer-guides/mcp-setup-guides/factory-ai.md | 1 |
| "how to use firecrawl with llamaindex" *(Guide)* | developer-guides/llm-sdks-and-frameworks/llamaindex.md | 1 |
| "When to use Firecrawl agent vs scrape?" *(Guide)* | developer-guides/usage-guides/choosing-the-data-extractor.md | ❌ (Not Found) |
| "firecrawl zapier automation examples" *(Integration)* | developer-guides/workflow-automation/zapier.md | 1 |
| "how to use firecrawl in n8n" *(Integration)* | developer-guides/workflow-automation/n8n.md | 1 |
| "how to automate Firecrawl with Make" *(Integration)* | developer-guides/workflow-automation/make.md | 2 |
| "build AI assistant web scraping tutorial" *(Cookbook)* | developer-guides/cookbooks/ai-research-assistant-cookbook.md | 1 |
