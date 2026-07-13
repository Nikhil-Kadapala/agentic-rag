"""Generate synthetic retrieval eval queries, stratified by category + doc_type.

For each sampled documentation page, Gemini writes ONE realistic search query
that a developer would type when they need that page. Gold target = the page's
path. Output is written to a staging file for leakage-checking and spot-review
before it is merged into golden_set.json.

Why stratify by doc_type: ~30% of the corpus is YAML/OpenAPI api-ref, but the
hand-curated anchor set has only one such query. Those pages are exactly where
lexical (BM25) retrieval fails and dense wins, so the eval must cover them in
proportion or it stays blind to the split.

Usage:
    python scripts/gen_golden_set.py            # generate -> staging file
    python scripts/gen_golden_set.py --dry-run  # print, don't write
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

from google import genai
from google.genai import types

REPO = Path(__file__).resolve().parent.parent
DOCS_ROOT = REPO / "docs" / "firecrawl"
ANCHOR_PATH = REPO / "src" / "agentic_rag" / "eval" / "golden_set.json"
STAGING_PATH = REPO / "src" / "agentic_rag" / "eval" / "golden_set.staging.json"

SEED = 42
MODEL = "gemini-2.5-flash"

# Target synthetic count per (category), drawn from docs NOT already used as
# anchors. Quotas mirror the corpus mix but over-weight api-ref (the hard case).
QUOTAS = {
    "API": 20,       # api-ref YAML endpoints — the lexical-retrieval blind spot
    "SDK": 15,
    "Concept": 8,
    "Feature": 8,
    "Guide": 7,
    "Integration": 3,
    "Cookbook": 1,
    "Agent": 0,       # only 1 Agent doc exists and it is already an anchor
}

_SYSTEM = """\
You generate evaluation queries for a documentation search engine. Given ONE \
documentation page, write ONE realistic search query a developer would type \
when they need THIS specific page.

Rules:
1. Natural phrasing, 3-10 words. A question or keywords, however a real user types.
2. Answerable specifically by THIS page — not a broad topic that dozens of pages cover.
3. Do NOT copy the page title or any heading verbatim. Paraphrase the user's intent.
4. Do NOT include the file name, path, or url of the page.
5. For API-spec pages, ask what a user actually wants to DO (e.g. "start a batch \
scrape job"), never spec jargon like field names, "openapi", or "schema".

Return ONLY compact JSON: {"query": "<the query>", "intent": "<one line: why this page answers it>"}
"""


def classify_doc_type(text: str) -> str:
    lines = text.splitlines()
    if not lines:
        return "prose"
    yamlish = sum(
        1
        for ln in lines
        if re.match(r"^\s*[-\w][\w .-]*:\s*($|['\"\[{>|&*]|\S)", ln) or re.match(r"^\s*- ", ln)
    )
    frac = yamlish / max(len(lines), 1)
    has_openapi = "openapi:" in text.lower() or "OpenAPI" in text
    return "api-ref" if (frac > 0.45 or (has_openapi and frac > 0.30)) else "prose"


def categorize(relpath: str) -> str:
    if relpath.startswith("api-reference/"):
        return "API"
    if relpath.startswith("sdks/") or relpath.startswith("quickstarts/"):
        return "SDK"
    if relpath.startswith("features/"):
        return "Feature"
    if relpath.startswith("agents/"):
        return "Agent"
    if "cookbook" in relpath:
        return "Cookbook"
    if relpath.startswith("developer-guides/workflow-automation") or "integration" in relpath:
        return "Integration"
    if relpath.startswith("developer-guides/"):
        return "Guide"
    return "Concept"


def load_anchor_docs() -> set[str]:
    payload = json.loads(ANCHOR_PATH.read_text())
    used: set[str] = set()
    for case in payload["cases"]:
        used.update(case["expected_sources"])
    return used


def excerpt(text: str, limit: int = 4000) -> str:
    """First `limit` chars, stripped of the leading crawler preamble noise."""
    text = text.replace("> ## Documentation Index", "").strip()
    return text[:limit]


def gen_query(client: genai.Client, relpath: str, text: str) -> dict[str, str] | None:
    prompt = f"Documentation page (path hidden from you deliberately):\n\n{excerpt(text)}"
    try:
        resp = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM,
                temperature=0.4,
                response_mime_type="application/json",
            ),
        )
    except Exception as exc:  # noqa: BLE001 — best-effort per-doc, keep going
        print(f"  ! gen failed for {relpath}: {exc}", file=sys.stderr)
        return None
    raw = (resp.text or "").strip()
    try:
        obj = json.loads(raw)
        return {"query": str(obj["query"]).strip(), "intent": str(obj.get("intent", "")).strip()}
    except (json.JSONDecodeError, KeyError):
        print(f"  ! bad JSON for {relpath}: {raw[:80]}", file=sys.stderr)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="print, do not write staging file")
    args = ap.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Set GEMINI_API_KEY (or GOOGLE_API_KEY) first.", file=sys.stderr)
        return 1
    client = genai.Client(api_key=api_key)

    anchors = load_anchor_docs()
    rng = random.Random(SEED)

    # Bucket eligible docs by category.
    buckets: dict[str, list[tuple[str, str]]] = {}
    for path in sorted(DOCS_ROOT.rglob("*.md")):
        rel = str(path.relative_to(DOCS_ROOT))
        if rel in anchors:
            continue
        text = path.read_text(errors="ignore")
        cat = categorize(rel)
        buckets.setdefault(cat, []).append((rel, text))

    # Stratified sample per quota.
    sampled: list[tuple[str, str, str, str]] = []  # (rel, text, category, doc_type)
    for cat, quota in QUOTAS.items():
        pool = buckets.get(cat, [])
        rng.shuffle(pool)
        for rel, text in pool[:quota]:
            sampled.append((rel, text, cat, classify_doc_type(text)))

    print(f"Sampling {len(sampled)} docs across {len(QUOTAS)} categories...", file=sys.stderr)

    cases: list[dict[str, object]] = []
    for i, (rel, text, cat, dt) in enumerate(sampled, 1):
        print(f"  [{i}/{len(sampled)}] {cat:11} {dt:7} {rel}", file=sys.stderr)
        out = gen_query(client, rel, text)
        if out is None:
            continue
        cases.append(
            {
                "query": out["query"],
                "expected_sources": [rel],
                "category": cat,
                "doc_type": dt,
                "origin": "synthetic",
                "verified": False,
                "_intent": out["intent"],
                "_generated_from": rel,
            }
        )

    payload = {"schema_version": 1, "cases": cases}
    if args.dry_run:
        print(json.dumps(payload, indent=2))
    else:
        STAGING_PATH.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nWrote {len(cases)} synthetic cases -> {STAGING_PATH}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
