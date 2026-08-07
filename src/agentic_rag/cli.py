"""CLI entry points for the agentic-rag pipeline.

Two command layers:

* Stage commands (``index``, ``search``, ``rerank``, ``generate``) — the
  machine-facing surface. Each runs exactly one Stage and prints exactly one
  StageResult JSON envelope on stdout (progress/logs go to stderr), so stages
  compose as a shell pipeline::

      python -m agentic_rag search "How do I scrape a page?" \
          | python -m agentic_rag rerank \
          | python -m agentic_rag generate

  ``--trace-id`` threads one trace through the pipeline. When a stage reads an
  upstream envelope from stdin it inherits the trace id and records the
  upstream span as its ``parent_span_id``. Exit code is 0 for an OK envelope,
  1 for an ERROR envelope.

* Human commands (``ask``, ``eval``) — the interactive surface. A bare query
  (``python -m agentic_rag "How do I scrape a page?"``) still routes to ``ask``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

# Importing agentic_rag.stages registers the stage classes in the default
# StageRegistry, which is the CLI's lookup table for stage names.
import agentic_rag.stages  # noqa: F401
from agentic_rag.config import Settings
from agentic_rag.core.registry import default_registry
from agentic_rag.core.stage import StageResult, StageStatus, TraceContext
from agentic_rag.core.types import RetrievalResult
from agentic_rag.eval.eval_harness import (
    generate_comparison_markdown,
    run_eval_for_mode,
    write_eval_reports,
)
from agentic_rag.generator import make_generator
from agentic_rag.pipeline import Pipeline
from agentic_rag.reranker import make_reranker
from agentic_rag.reranker.base import Reranker
from agentic_rag.retriever.hybrid_retriever import HybridRetriever
from agentic_rag.stages import GenerateInput, IndexInput, RerankInput, SearchInput

_STAGE_COMMANDS = ("index", "search", "rerank", "generate")
_EVIDENCE_COMMANDS = ("snapshot", "registry", "run", "matrix", "report", "rescore")
_COMMANDS = {*_STAGE_COMMANDS, "ask", "eval", "evidence"}

def _api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _find_docs_dir() -> Path:
    """Locate the docs directory, checking common locations."""
    # Check env var first
    env_dir = os.environ.get("AGENTIC_RAG_DOCS_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p

    # Check relative to cwd
    candidates = [
        Path("docs/firecrawl"),
        Path("docs"),
    ]
    for c in candidates:
        if c.is_dir():
            return c

    # Check relative to this file's repo root
    repo_root = Path(__file__).resolve().parent.parent.parent
    for c in candidates:
        full = repo_root / c
        if full.is_dir():
            return full

    raise FileNotFoundError(
        "could not find docs directory; set AGENTIC_RAG_DOCS_DIR or run from repo root"
    )


def _build_retriever(settings: Settings, mode: str) -> HybridRetriever:
    return HybridRetriever(
        index_path=settings.resolved_index_path(),
        model=settings.embedding_model,
        api_key=_api_key(),
        mode=mode,
    )


def _build_reranker(settings: Settings, name: str) -> Reranker | None:
    """Build a Reranker, or None for the no-op identity default.

    Returning None (not an IdentityReranker) keeps the pipeline on its plain
    retrieve → generate path with no over-fetch when reranking is off.
    """
    if name in ("", "identity", "none"):
        return None
    cfg: dict[str, Any] = {}
    if name == "flashrank":
        cfg["model"] = settings.rerank_model
    return make_reranker(name, **cfg)


# ---------------------------------------------------------------------------
# Stage commands: one StageResult JSON envelope on stdout per invocation
# ---------------------------------------------------------------------------


def _emit(result: StageResult[Any], *, pretty: bool) -> int:
    print(result.model_dump_json(indent=2 if pretty else None))
    return 0 if result.status is StageStatus.OK else 1


def _fail(stage_name: str, message: str, trace: TraceContext, *, pretty: bool) -> int:
    return _emit(
        StageResult[Any].fail(stage_name, [message], trace=trace, span_id=str(uuid4())),
        pretty=pretty,
    )


def _read_upstream() -> tuple[RetrievalResult, dict[str, Any] | None]:
    """Parse stdin as a StageResult envelope or a bare RetrievalResult."""
    raw = sys.stdin.read().strip()
    if not raw:
        raise ValueError("expected a RetrievalResult (or StageResult envelope) on stdin")
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("stdin JSON must be an object")
    if "stage" in payload and "status" in payload:
        if payload["status"] != StageStatus.OK.value:
            errors = "; ".join(payload.get("errors", [])) or "no error detail"
            raise ValueError(f"upstream stage {payload['stage']!r} failed: {errors}")
        return RetrievalResult.model_validate(payload["data"]), payload
    return RetrievalResult.model_validate(payload), None


def _resolve_trace(explicit: str | None, upstream: dict[str, Any] | None) -> TraceContext:
    if upstream is not None:
        return TraceContext(
            trace_id=explicit or upstream["trace_id"],
            parent_span_id=upstream["span_id"],
        )
    return TraceContext(trace_id=explicit or str(uuid4()))


def _run_stage_command(args: argparse.Namespace, settings: Settings) -> int:
    command: str = args.command
    pretty: bool = args.pretty
    trace = _resolve_trace(args.trace_id, None)
    registry = default_registry()

    try:
        inp: Any
        if command == "index":
            docs_dir = args.docs_dir or _find_docs_dir()
            stage_obj = registry.create("index", api_key=_api_key())
            inp = IndexInput(
                docs_dir=docs_dir,
                index_path=settings.resolved_index_path(),
                model=settings.embedding_model,
                no_embeddings=args.no_embeddings,
                max_chunk_tokens=settings.max_chunk_tokens,
                chunk_overlap_ratio=settings.chunk_overlap_ratio,
                verbose=not args.quiet,
            )
        elif command == "search":
            stage_obj = registry.create("search", retriever=_build_retriever(settings, args.mode))
            inp = SearchInput(query=args.query, top_k=args.top_k)
        elif command == "rerank":
            retrieval, upstream = _read_upstream()
            trace = _resolve_trace(args.trace_id, upstream)
            stage_obj = registry.create("rerank", reranker=make_reranker(args.reranker))
            inp = RerankInput(retrieval=retrieval, top_k=args.top_k)
        else:  # generate
            retrieval, upstream = _read_upstream()
            trace = _resolve_trace(args.trace_id, upstream)
            generator = make_generator(args.generator, api_key=_api_key(), model=args.model)
            stage_obj = registry.create("generate", generator=generator)
            inp = GenerateInput(retrieval=retrieval)
    except Exception as exc:  # wiring/input problems become ERROR envelopes
        return _fail(command, f"{type(exc).__name__}: {exc}", trace, pretty=pretty)

    try:
        result = asyncio.run(stage_obj.run(inp, trace=trace))
    except Exception as exc:  # undeclared runtime failures still produce an envelope
        return _fail(command, f"{type(exc).__name__}: {exc}", trace, pretty=pretty)
    return _emit(result, pretty=pretty)


# ---------------------------------------------------------------------------
# Human commands: ask (full pipeline) and eval
# ---------------------------------------------------------------------------


def _run_ask(args: argparse.Namespace, settings: Settings) -> int:
    try:
        retriever = _build_retriever(settings, args.mode)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n❌ Error: {exc}\n", file=sys.stderr)
        return 1

    reranker_name = args.reranker if args.reranker is not None else settings.reranker
    retrieve_k = args.retrieve_k if args.retrieve_k is not None else settings.retrieve_k
    reranker = _build_reranker(settings, reranker_name)

    if args.retrieve_only:
        fetch_k = retrieve_k if reranker is not None else args.top_k
        retrieval = retriever.retrieve(args.query, top_k=fetch_k)
        if reranker is not None:
            retrieval = reranker.rerank(args.query, retrieval, top_k=args.top_k)
        print(f"\n📚 Retrieved {len(retrieval.chunks)} chunks for: \"{args.query}\" (mode: {args.mode})\n")
        for i, chunk in enumerate(retrieval.chunks, 1):
            print(f"  [{i}] {chunk.source} (lines {chunk.line_start}-{chunk.line_end}, "
                  f"score={chunk.score:.4f})")
            if args.verbose:
                preview = chunk.text[:200].replace("\n", " ")
                print(f"      {preview}...")
            print()
        return 0

    generator = make_generator("gemini", api_key=_api_key(), model=args.model)
    pipeline = Pipeline(retriever, generator, reranker=reranker)

    result = pipeline.run(args.query, top_k=args.top_k, retrieve_k=retrieve_k)

    # Print answer
    print(f"\n{result.answer}\n")

    # Print sources
    if result.sources:
        print("─" * 50)
        print("📄 Sources:")
        seen = set()
        for src in result.sources:
            f = src["file"]
            if f not in seen:
                print(f"  • {f}")
                seen.add(f)

    # Print metrics if verbose
    if args.verbose:
        print()
        print("─" * 50)
        print("📊 Metrics:")
        for k, v in result.metrics.items():
            print(f"  {k}: {v}")
        print()
        print("📦 Retrieved chunks:")
        for i, chunk in enumerate(result.retrieval.chunks, 1):
            print(f"  [{i}] {chunk.source} (lines {chunk.line_start}-{chunk.line_end}, "
                  f"score={chunk.score:.4f})")
            preview = chunk.text[:150].replace("\n", " ")
            print(f"      {preview}...")
    return 0


def _run_eval(args: argparse.Namespace, settings: Settings) -> int:
    api_key = _api_key()
    modes_to_run = ["bm25", "dense", "hybrid"] if args.mode == "all" else [args.mode]

    if not api_key:
        if args.mode == "all":
            print("⚠️  Warning: GEMINI_API_KEY is not set. Evaluating BM25 only. Set GEMINI_API_KEY to enable Dense and Hybrid evaluations.")
            modes_to_run = ["bm25"]
        elif args.mode in ("dense", "hybrid"):
            print(f"❌ Error: GEMINI_API_KEY is not set. Cannot run evaluation in '{args.mode}' mode.", file=sys.stderr)
            return 1

    reranker_name = args.reranker if args.reranker is not None else settings.reranker
    retrieve_k = args.retrieve_k if args.retrieve_k is not None else settings.retrieve_k
    reranker = _build_reranker(settings, reranker_name)

    suffix = f" + {reranker_name} rerank" if reranker is not None else ""
    print(f"📊 Running retrieval evaluation for modes: {', '.join(modes_to_run)}{suffix}...")
    reports = []
    for m in modes_to_run:
        try:
            retriever = _build_retriever(settings, m)
        except (FileNotFoundError, ValueError) as exc:
            print(f"\n❌ Error: {exc}\n", file=sys.stderr)
            return 1
        # Label reranked runs distinctly so the comparison table separates them.
        label = f"{m}+rerank" if reranker is not None else m
        report = run_eval_for_mode(
            retriever, mode=label, top_k=args.top_k, reranker=reranker, retrieve_k=retrieve_k
        )
        reports.append(report)

    # Write reports
    write_eval_reports(reports, settings.data_dir)

    # Print comparison markdown
    comparison_md = generate_comparison_markdown(reports)
    print("\n" + comparison_md + "\n")
    return 0


# ---------------------------------------------------------------------------
# Evidence track: snapshot / registry / run / matrix / report
# ---------------------------------------------------------------------------


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _run_evidence(args: argparse.Namespace, settings: Settings) -> int:
    from agentic_rag.evidence.corpus import create_snapshot, default_evidence_root
    from agentic_rag.evidence.matrix import ExperimentSpec
    from agentic_rag.evidence.registry import build_registry
    from agentic_rag.evidence.report import generate_claim_report
    from agentic_rag.evidence.runner import run_experiment, run_matrix

    repo_root = _repo_root()
    evidence_root = default_evidence_root(repo_root)
    sub = args.evidence_command

    if sub == "snapshot":
        corpus = Path(args.corpus) if args.corpus else (repo_root / settings.docs_dir)
        manifest = create_snapshot(
            corpus,
            snapshot_id=args.snapshot_id,
            evidence_root=evidence_root,
            repo_root=repo_root,
        )
        print(
            f"Snapshot {manifest.snapshot_id}: {manifest.file_count} files, "
            f"{manifest.total_lines} lines → {evidence_root / 'corpus' / 'snapshots' / manifest.snapshot_id}"
        )
        return 0

    if sub == "registry":
        registry = build_registry(repo_root=repo_root, evidence_root=evidence_root)
        print(
            f"Registry: {registry.case_count} cases across "
            f"{len(registry.datasets)} datasets / {len(registry.splits)} splits"
        )
        for note in registry.notes:
            print(f"  note: {note}")
        return 0

    if sub == "run":
        spec = ExperimentSpec(
            chunker=args.chunker,
            mode=args.mode,
            reranker=args.reranker,
            split=args.split,
        )
        run_dir = run_experiment(
            spec,
            grade=args.grade,
            corpus_dir=Path(args.corpus) if args.corpus else None,
            evidence_root=evidence_root,
            repo_root=repo_root,
            snapshot_id=args.snapshot_id,
            force=args.force,
            verbose=not args.quiet,
        )
        print(f"Run written: {run_dir}")
        return 0

    if sub == "matrix":
        paths = run_matrix(
            args.profile,
            grade=args.grade,
            evidence_root=evidence_root,
            repo_root=repo_root,
            snapshot_id=args.snapshot_id,
            force=args.force,
            verbose=not args.quiet,
        )
        print(f"Matrix complete: {len(paths)} runs")
        for p in paths:
            print(f"  {p.name}")
        return 0

    if sub == "report":
        out = generate_claim_report(evidence_root=evidence_root, repo_root=repo_root)
        print(f"Claim report: {out}")
        return 0

    if sub == "rescore":
        from agentic_rag.evidence.runner import rescore_runs

        paths = rescore_runs(
            evidence_root=evidence_root,
            repo_root=repo_root,
            split=args.split,
            verbose=not args.quiet,
        )
        print(f"Rescored {len(paths)} runs")
        return 0

    print(f"Unknown evidence command: {sub}", file=sys.stderr)
    return 1


# ---------------------------------------------------------------------------
# Parser + entry point
# ---------------------------------------------------------------------------


def _add_stage_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--trace-id",
        default=None,
        help="Trace id to stamp on the envelope (default: inherit from stdin or generate).",
    )
    p.add_argument(
        "--pretty",
        action="store_true",
        help="Indent the JSON envelope for human reading.",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-rag",
        description="Ask questions about Firecrawl docs using Hybrid RAG.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser(
        "index", help="Chunk + embed + persist the search index; emits a StageResult envelope."
    )
    p_index.add_argument(
        "--docs-dir", type=Path, default=None, help="Docs directory (default: auto-detect)."
    )
    p_index.add_argument(
        "--no-embeddings",
        action="store_true",
        help="Build the index with dummy zero embeddings (lexical search only).",
    )
    p_index.add_argument("--quiet", action="store_true", help="Suppress progress logs on stderr.")
    _add_stage_flags(p_index)

    p_search = sub.add_parser(
        "search", help="Retrieve chunks for a query; emits a StageResult envelope."
    )
    p_search.add_argument("query", help="The search query.")
    p_search.add_argument("--top-k", type=int, default=5, help="Chunks to retrieve (default: 5).")
    p_search.add_argument(
        "--mode", choices=["hybrid", "bm25", "dense"], default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    _add_stage_flags(p_search)

    p_rerank = sub.add_parser(
        "rerank",
        help="Re-rank a RetrievalResult read from stdin; emits a StageResult envelope.",
    )
    p_rerank.add_argument("--top-k", type=int, default=5, help="Chunks to keep (default: 5).")
    p_rerank.add_argument(
        "--reranker", default="identity", help="Reranker provider name (default: identity)."
    )
    _add_stage_flags(p_rerank)

    p_generate = sub.add_parser(
        "generate",
        help="Generate an answer from a RetrievalResult read from stdin; emits a StageResult envelope.",
    )
    p_generate.add_argument(
        "--model", default="gemini-2.5-flash", help="LLM model (default: gemini-2.5-flash)."
    )
    p_generate.add_argument(
        "--generator", default="gemini", help="Generator provider name (default: gemini)."
    )
    _add_stage_flags(p_generate)

    p_ask = sub.add_parser(
        "ask", help="Full retrieve → generate pipeline with human-readable output."
    )
    p_ask.add_argument("query", help="The question to ask.")
    p_ask.add_argument("--top-k", type=int, default=5, help="Chunks to retrieve (default: 5).")
    p_ask.add_argument(
        "--mode", choices=["hybrid", "bm25", "dense"], default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    p_ask.add_argument(
        "--model", default="gemini-2.5-flash", help="LLM model (default: gemini-2.5-flash)."
    )
    p_ask.add_argument(
        "--verbose", "-v", action="store_true", help="Show retrieved chunks and metrics."
    )
    p_ask.add_argument(
        "--retrieve-only", action="store_true", help="Only run the retriever, skip generation."
    )
    p_ask.add_argument(
        "--reranker", default=None,
        help="Reranker: 'identity' (off) or 'flashrank' (default: from config, 'identity').",
    )
    p_ask.add_argument(
        "--retrieve-k", type=int, default=None,
        help="Candidates to over-fetch before reranking (default: from config, 20).",
    )

    p_eval = sub.add_parser("eval", help="Run the retrieval evaluation harness.")
    p_eval.add_argument("--top-k", type=int, default=5, help="Chunks to retrieve (default: 5).")
    p_eval.add_argument(
        "--mode", choices=["hybrid", "bm25", "dense", "all"], default="all",
        help="Retrieval mode(s) to evaluate (default: all).",
    )
    p_eval.add_argument(
        "--reranker", default=None,
        help="Reranker: 'identity' (off) or 'flashrank' to measure the rerank delta.",
    )
    p_eval.add_argument(
        "--retrieve-k", type=int, default=None,
        help="Candidates to over-fetch before reranking (default: from config, 20).",
    )

    p_ev = sub.add_parser(
        "evidence",
        help="Retrieval evidence track: snapshots, registry, experiment runs, claim reports.",
    )
    ev = p_ev.add_subparsers(dest="evidence_command", required=True)

    p_snap = ev.add_parser("snapshot", help="Create an immutable corpus snapshot manifest.")
    p_snap.add_argument("--corpus", default=None, help="Corpus directory (default: docs/firecrawl).")
    p_snap.add_argument("--snapshot-id", default=None, help="Optional snapshot id.")

    ev.add_parser("registry", help="Build the reconciled evaluation registry and splits.")

    p_run = ev.add_parser("run", help="Run one chunker/mode/reranker/split combination.")
    p_run.add_argument("--chunker", required=True, help="fixed_lines|header_aware|header_aware_split|document")
    p_run.add_argument(
        "--mode",
        required=True,
        choices=["grep", "bm25", "dense", "hybrid_rrf", "hybrid_score"],
    )
    p_run.add_argument("--reranker", default="off", choices=["off", "flashrank"])
    p_run.add_argument("--split", default="anchor_12", help="Split name from the registry.")
    p_run.add_argument("--grade", default="report", choices=["report", "diag"])
    p_run.add_argument("--corpus", default=None)
    p_run.add_argument("--snapshot-id", default=None)
    p_run.add_argument("--force", action="store_true", help="Overwrite an existing report-grade run.")
    p_run.add_argument("--quiet", action="store_true")

    p_mat = ev.add_parser("matrix", help="Run a named experiment profile.")
    p_mat.add_argument(
        "--profile",
        default="offline",
        choices=["offline", "api", "span_dense", "full"],
    )
    p_mat.add_argument("--grade", default="report", choices=["report", "diag"])
    p_mat.add_argument("--snapshot-id", default=None)
    p_mat.add_argument("--force", action="store_true")
    p_mat.add_argument("--quiet", action="store_true")

    ev.add_parser("report", help="Generate claim reconciliation HTML from run manifests.")

    p_rescore = ev.add_parser(
        "rescore",
        help="Re-apply graded metrics to existing runs without re-retrieving.",
    )
    p_rescore.add_argument(
        "--split",
        default=None,
        help="Only rescore runs for this split (default: all report runs).",
    )
    p_rescore.add_argument("--quiet", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    # Back-compat: `python -m agentic_rag "How do I scrape?"` routes to `ask`.
    if argv and argv[0] not in _COMMANDS and not argv[0].startswith("-"):
        argv = ["ask", *argv]

    args = _build_parser().parse_args(argv)
    settings = Settings()

    if args.command in _STAGE_COMMANDS:
        return _run_stage_command(args, settings)
    if args.command == "eval":
        return _run_eval(args, settings)
    if args.command == "evidence":
        return _run_evidence(args, settings)
    return _run_ask(args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
