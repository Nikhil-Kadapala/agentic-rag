"""Isolated, provenance-rich retrieval experiment runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agentic_rag.config import Settings
from agentic_rag.eval.eval_harness import (
    EvalReport,
    generate_comparison_markdown,
    run_eval_for_mode,
)
from agentic_rag.evidence.chunkers import make_evidence_chunker
from agentic_rag.evidence.corpus import default_evidence_root, load_snapshot
from agentic_rag.evidence.matrix import ExperimentSpec, PROFILES, run_id_for
from agentic_rag.evidence.registry import load_split_cases
from agentic_rag.indexer.build import build_index
from agentic_rag.reranker import make_reranker
from agentic_rag.reranker.base import Reranker
from agentic_rag.retriever.base import Retriever
from agentic_rag.retriever.grep_retriever import GrepRetriever
from agentic_rag.retriever.hybrid_retriever import HybridRetriever


def _git_commit(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _hybrid_mode(mode: str) -> str:
    if mode in ("hybrid_rrf", "hybrid_score"):
        return "hybrid"
    return mode


def _fusion_kwargs(mode: str) -> dict[str, Any]:
    if mode == "hybrid_rrf":
        return {"fusion_method": "rrf", "rrf_k": 60.0}
    if mode == "hybrid_score":
        return {"fusion_method": "score_fusion", "score_fusion_alpha": 0.5}
    return {}


def _needs_embeddings(mode: str) -> bool:
    return mode in ("dense", "hybrid_rrf", "hybrid_score")


def _build_reranker(name: str, settings: Settings) -> Reranker | None:
    if name in ("", "off", "identity", "none"):
        return None
    cfg: dict[str, Any] = {}
    if name == "flashrank":
        cfg["model"] = settings.rerank_model
    return make_reranker(name, **cfg)


def _write_run_report(report: EvalReport, run_dir: Path, spec: ExperimentSpec) -> None:
    md = generate_comparison_markdown([report])
    header = [
        f"# Evidence run: `{run_dir.name}`",
        "",
        f"- chunker: `{spec.chunker}`",
        f"- mode: `{spec.mode}`",
        f"- reranker: `{spec.reranker}`",
        f"- split: `{spec.split}`",
        "",
    ]
    (run_dir / "report.md").write_text("\n".join(header) + md + "\n", encoding="utf-8")


def _build_retriever_for_spec(
    spec: ExperimentSpec,
    *,
    corpus_dir: Path,
    run_dir: Path,
    settings: Settings,
    verbose: bool,
) -> tuple[Retriever, dict[str, Any]]:
    """Index (if needed) and return retriever + index_meta."""
    if spec.mode == "grep":
        return GrepRetriever(corpus_dir), {"indexed": False, "retriever": "grep"}

    index_path = run_dir / "index" / "index.json"
    chunker = make_evidence_chunker(spec.chunker)
    no_embeddings = not _needs_embeddings(spec.mode)
    api_key = _api_key()
    if _needs_embeddings(spec.mode) and not api_key:
        raise RuntimeError(
            f"mode {spec.mode!r} requires GEMINI_API_KEY / GOOGLE_API_KEY"
        )

    if verbose:
        print(f"Indexing {spec.chunker} → {index_path}", file=sys.stderr)
    result = build_index(
        corpus_dir,
        index_path,
        model=settings.embedding_model,
        api_key=api_key,
        no_embeddings=no_embeddings,
        chunker=chunker,
        verbose=verbose,
    )
    index_meta = {
        "indexed": True,
        "index_path": str(index_path),
        "files": result.files,
        "chunks": result.chunks,
        "oversized_chunks": result.oversized_chunks,
        "embedded": result.embedded,
        "index_bytes": result.index_bytes,
    }
    retriever: Retriever = HybridRetriever(
        index_path,
        model=settings.embedding_model,
        api_key=api_key,
        mode=_hybrid_mode(spec.mode),
        **_fusion_kwargs(spec.mode),
    )
    return retriever, index_meta


def _run_span_experiment(
    spec: ExperimentSpec,
    *,
    grade: str,
    corpus_dir: Path,
    evidence_root: Path,  # noqa: ARG001 — kept for call-site symmetry
    repo_root: Path,
    snapshot: Any,
    run_dir: Path,
    top_k: int,
    retrieve_k: int,
    verbose: bool,
) -> Path:
    """Passage-quality eval: Span Hit / IoU / wrong-section (not file Hit)."""
    from agentic_rag.eval.span_eval import load_span_set, run_span_eval_for_mode

    settings = Settings()
    cases, iou_threshold = load_span_set()
    retriever, index_meta = _build_retriever_for_spec(
        spec,
        corpus_dir=corpus_dir,
        run_dir=run_dir,
        settings=settings,
        verbose=verbose,
    )
    reranker = _build_reranker(spec.reranker, settings)
    label = f"{spec.mode}+{spec.reranker}" if reranker is not None else spec.mode
    if verbose:
        print(
            f"Span-eval {label} on span_sensitive ({len(cases)} cases)",
            file=sys.stderr,
        )

    report = run_span_eval_for_mode(
        retriever,
        mode=label,
        top_k=top_k,
        reranker=reranker,
        retrieve_k=retrieve_k if reranker is not None else None,
        dataset=cases,
        iou_hit_threshold=iou_threshold,
    )

    run_id = run_dir.name
    config = {
        "chunker": spec.chunker,
        "mode": spec.mode,
        "reranker": spec.reranker,
        "split": spec.split,
        "top_k": top_k,
        "retrieve_k": retrieve_k if reranker is not None else top_k,
        "embedding_model": settings.embedding_model,
        "grade": grade,
        "corpus_dir": str(corpus_dir),
        "snapshot_id": snapshot.snapshot_id,
        "eval_kind": "span",
        "iou_hit_threshold": iou_threshold,
    }
    (run_dir / "config.resolved.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "index_meta.json").write_text(
        json.dumps(index_meta, indent=2) + "\n", encoding="utf-8"
    )

    per_query_path = run_dir / "results.per_query.jsonl"
    with per_query_path.open("w", encoding="utf-8") as fh:
        for q in report.queries:
            fh.write(json.dumps(asdict(q)) + "\n")

    metrics = {
        "mode": report.mode,
        "n_queries": report.n_queries,
        "eval_kind": "span",
        "file_hit_rate": report.file_hit_rate,
        "span_hit_rate": report.span_hit_rate,
        "wrong_section_rate": report.wrong_section_rate,
        "mean_best_iou": report.mean_best_iou,
        "span_mrr": report.span_mrr,
        "mean_chunk_lines": report.mean_chunk_lines,
        # Keep file-track keys null so claim reports don't misread spans as Hit@k.
        "hit_rate_at_1": None,
        "hit_rate_at_3": None,
        "hit_rate_at_5": None,
        "mrr_at_5": None,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "run_id": run_id,
        "grade": grade,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(repo_root),
        "snapshot_id": snapshot.snapshot_id,
        "config": config,
        "index_meta": index_meta,
        "metrics": metrics,
        "artifacts": {
            "config": "config.resolved.json",
            "per_query": "results.per_query.jsonl",
            "metrics": "metrics.json",
            "report": "report.md",
            "index_meta": "index_meta.json",
        },
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        f"# Span evidence run: `{run_id}`",
        "",
        f"- chunker: `{spec.chunker}`",
        f"- mode: `{spec.mode}`",
        f"- split: `span_sensitive` ({report.n_queries} queries)",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| File hit rate | {report.file_hit_rate:.2%} |",
        f"| Span hit rate | {report.span_hit_rate:.2%} |",
        f"| Wrong-section rate | {report.wrong_section_rate:.2%} |",
        f"| Mean best IoU | {report.mean_best_iou:.4f} |",
        f"| Span MRR | {report.span_mrr:.4f} |",
        f"| Mean chunk lines | {report.mean_chunk_lines:.1f} |",
        "",
    ]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return run_dir


def run_experiment(
    spec: ExperimentSpec,
    *,
    grade: str = "report",
    corpus_dir: Path | None = None,
    evidence_root: Path | None = None,
    repo_root: Path | None = None,
    snapshot_id: str | None = None,
    top_k: int = 5,
    retrieve_k: int = 20,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    """Build index (if needed), evaluate, and write an isolated run directory."""
    repo_root = (repo_root or Path.cwd()).resolve()
    evidence_root = evidence_root or default_evidence_root(repo_root)
    settings = Settings()
    corpus_dir = (corpus_dir or (repo_root / settings.docs_dir)).resolve()

    snapshot = load_snapshot(evidence_root, snapshot_id)
    run_id = run_id_for(spec, grade=grade, snapshot_id=snapshot.snapshot_id)
    run_dir = evidence_root / "runs" / run_id

    if run_dir.exists() and grade == "report" and not force:
        raise FileExistsError(
            f"report-grade run already exists: {run_dir}. "
            "Pass force=True to replace, or use --grade diag."
        )
    run_dir.mkdir(parents=True, exist_ok=True)

    # Span-sensitive split uses a dedicated harness (passage IoU), not file Hit.
    if spec.split == "span_sensitive":
        return _run_span_experiment(
            spec,
            grade=grade,
            corpus_dir=corpus_dir,
            evidence_root=evidence_root,
            repo_root=repo_root,
            snapshot=snapshot,
            run_dir=run_dir,
            top_k=top_k,
            retrieve_k=retrieve_k,
            verbose=verbose,
        )

    cases = load_split_cases(spec.split, evidence_root=evidence_root)
    eval_cases = [c.to_eval_case() for c in cases]

    retriever, index_meta = _build_retriever_for_spec(
        spec,
        corpus_dir=corpus_dir,
        run_dir=run_dir,
        settings=settings,
        verbose=verbose,
    )

    reranker = _build_reranker(spec.reranker, settings)
    label = f"{spec.mode}+{spec.reranker}" if reranker is not None else spec.mode
    if verbose:
        print(
            f"Evaluating {label} on {spec.split} ({len(eval_cases)} cases)",
            file=sys.stderr,
        )

    report = run_eval_for_mode(
        retriever,
        mode=label,
        top_k=top_k,
        reranker=reranker,
        retrieve_k=retrieve_k if reranker is not None else None,
        dataset=eval_cases,
    )

    # Persist artifacts
    config = {
        "chunker": spec.chunker,
        "mode": spec.mode,
        "reranker": spec.reranker,
        "split": spec.split,
        "top_k": top_k,
        "retrieve_k": retrieve_k if reranker is not None else top_k,
        "embedding_model": settings.embedding_model,
        "grade": grade,
        "corpus_dir": str(corpus_dir),
        "snapshot_id": snapshot.snapshot_id,
    }
    (run_dir / "config.resolved.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "index_meta.json").write_text(
        json.dumps(index_meta, indent=2) + "\n", encoding="utf-8"
    )

    per_query_path = run_dir / "results.per_query.jsonl"
    with per_query_path.open("w", encoding="utf-8") as fh:
        for q, registry_case in zip(report.queries, cases, strict=True):
            row = asdict(q)
            row["case_id"] = registry_case.id
            fh.write(json.dumps(row) + "\n")

    metrics = {
        "mode": report.mode,
        "n_queries": len(report.queries),
        "hit_rate_at_1": report.hit_rate_at_1,
        "hit_rate_at_3": report.hit_rate_at_3,
        "hit_rate_at_5": report.hit_rate_at_5,
        "mrr_at_5": report.mrr_at_5,
        "graded_query_count": report.graded_query_count,
        "answerable_at_5": report.answerable_at_5,
        "ndcg_at_5": report.ndcg_at_5,
        "map_at_5": report.map_at_5,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )

    manifest = {
        "run_id": run_id,
        "grade": grade,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(repo_root),
        "snapshot_id": snapshot.snapshot_id,
        "config": config,
        "index_meta": index_meta,
        "metrics": metrics,
        "artifacts": {
            "config": "config.resolved.json",
            "per_query": "results.per_query.jsonl",
            "metrics": "metrics.json",
            "report": "report.md",
            "index_meta": "index_meta.json",
        },
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    _write_run_report(report, run_dir, spec)
    return run_dir


def run_matrix(
    profile: str = "offline",
    *,
    grade: str = "report",
    evidence_root: Path | None = None,
    repo_root: Path | None = None,
    snapshot_id: str | None = None,
    force: bool = False,
    verbose: bool = True,
) -> list[Path]:
    """Run every experiment in a named profile."""
    if profile not in PROFILES:
        raise KeyError(f"Unknown profile: {profile!r} (known: {sorted(PROFILES)})")
    paths: list[Path] = []
    for spec in PROFILES[profile]:
        try:
            paths.append(
                run_experiment(
                    spec,
                    grade=grade,
                    evidence_root=evidence_root,
                    repo_root=repo_root,
                    snapshot_id=snapshot_id,
                    force=force,
                    verbose=verbose,
                )
            )
        except FileExistsError as exc:
            if verbose:
                print(f"skip: {exc}", file=sys.stderr)
            # Still record existing path
            root = evidence_root or default_evidence_root(repo_root)
            snap = load_snapshot(root, snapshot_id)
            paths.append(root / "runs" / run_id_for(spec, grade=grade, snapshot_id=snap.snapshot_id))
        except RuntimeError as exc:
            if verbose:
                print(f"skip (runtime): {exc}", file=sys.stderr)
    return paths


def rescore_runs(
    *,
    evidence_root: Path | None = None,
    repo_root: Path | None = None,
    split: str | None = None,
    verbose: bool = True,
) -> list[Path]:
    """Re-apply graded metrics to existing runs without re-retrieving.

    Reads each run's ``results.per_query.jsonl``, looks up graded labels from
    the registry by ``case_id`` / query, writes updated per-query rows + metrics.
    """
    from agentic_rag.eval.graded_metrics import score_ranking
    from agentic_rag.evidence.registry import load_split_cases

    repo_root = (repo_root or Path.cwd()).resolve()
    evidence_root = evidence_root or default_evidence_root(repo_root)
    runs_dir = evidence_root / "runs"
    if not runs_dir.is_dir():
        return []

    # Build query → graded case lookup from anchor / harness registry dumps
    by_query: dict[str, Any] = {}
    for split_name in ("anchor_12", "harness_74", "report_style"):
        try:
            for case in load_split_cases(split_name, evidence_root=evidence_root):
                by_query[case.query] = case
        except FileNotFoundError:
            continue

    updated: list[Path] = []
    for run_dir in sorted(runs_dir.glob("report__*")):
        per_query = run_dir / "results.per_query.jsonl"
        metrics_path = run_dir / "metrics.json"
        config_path = run_dir / "config.resolved.json"
        if not per_query.exists() or not metrics_path.exists():
            continue
        if split is not None and config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            if cfg.get("split") != split:
                continue

        rows = [
            json.loads(line)
            for line in per_query.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        graded_n = 0
        answerable_sum = 0
        ndcg_sum = 0.0
        map_sum = 0.0
        new_rows: list[dict[str, Any]] = []
        for row in rows:
            case = by_query.get(row["query"])
            if case is None or not case.graded_sources:
                row["has_grades"] = False
                new_rows.append(row)
                continue
            scored = score_ranking(
                row.get("retrieved", []),
                {g.source: g.grade for g in case.graded_sources},
                k=5,
                answerable_threshold=case.answerable_threshold,
            )
            row["has_grades"] = True
            row["intent"] = case.intent
            row["unique_retrieved"] = scored["unique_retrieved"]
            row["grades_at_k"] = scored["grades_at_k"]
            row["answerable_at_5"] = scored["answerable_at_k"]
            row["ndcg_at_5"] = scored["ndcg_at_k"]
            row["map_at_5"] = scored["map_at_k"]
            row["mean_grade_at_5"] = scored["mean_grade_at_k"]
            graded_n += 1
            answerable_sum += int(bool(scored["answerable_at_k"]))
            ndcg_sum += float(scored["ndcg_at_k"])
            map_sum += float(scored["map_at_k"])
            new_rows.append(row)

        with per_query.open("w", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row) + "\n")

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["graded_query_count"] = graded_n
        metrics["answerable_at_5"] = (answerable_sum / graded_n) if graded_n else None
        metrics["ndcg_at_5"] = (ndcg_sum / graded_n) if graded_n else None
        metrics["map_at_5"] = (map_sum / graded_n) if graded_n else None
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["metrics"] = metrics
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )

        if verbose:
            print(
                f"rescored {run_dir.name}: graded={graded_n} "
                f"answerable={metrics['answerable_at_5']} ndcg={metrics['ndcg_at_5']}",
                file=sys.stderr,
            )
        updated.append(run_dir)
    return updated
