# Firecrawl Golden Eval Dataset

`firecrawl_golden.jsonl` is a source-grounded golden set for evaluating retrieval and answer grounding over the local `docs/` corpus.

Each line is one JSON object with:

- `query`: user-like prompt to run through the retriever or RAG pipeline.
- `expected_sources`: docs-root-relative Markdown files that should be retrieved or cited.
- `expected_answer_contains`: short facts or labels that a grounded answer should include.
- `category`: coverage slice such as `api_reference`, `feature`, `quickstart`, `workflow_integration`, or `webhook_guide`.
- `difficulty`: `source_coverage` for one generated case per Markdown doc, or `multi_source` for curated comparison/workflow cases.

The dataset includes one generated source-coverage case for every Markdown file under `docs/`, plus curated multi-source cases for common Firecrawl workflows like scrape versus parse, monitoring modes, SDK usage, webhooks, browser interactions, and batch/crawl status handling.

`manifest.json` records corpus counts, excluded non-Markdown docs files, schema notes, and the supplemental Firecrawl web search used as a current-docs sanity check.
