"""Canonical evaluation registry reconciling harness_74 and firecrawl_184."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agentic_rag.eval.eval_harness import (
    EvalTestCase,
    GradedSource,
    apply_graded_overlay,
    load_golden_set,
)


class RegistryCase(BaseModel):
    """Unified evaluation case with a stable cross-dataset ID."""

    id: str
    dataset: str
    query: str
    expected_sources: list[str] = Field(default_factory=list)
    category: str = "unknown"
    doc_type: str = "prose"
    origin: str = "unknown"
    verified: bool = False
    split_tags: list[str] = Field(default_factory=list)
    intent: str = "unknown"
    graded_sources: list[GradedSource] = Field(default_factory=list)
    answerable_threshold: int = 2
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_eval_case(self) -> EvalTestCase:
        return EvalTestCase(
            query=self.query,
            expected_sources=list(self.expected_sources),
            category=self.category,
            doc_type=self.doc_type,
            origin=self.origin,
            verified=self.verified,
            intent=self.intent,
            graded_sources=list(self.graded_sources),
            answerable_threshold=self.answerable_threshold,
        )


class DatasetInfo(BaseModel):
    name: str
    case_count: int
    description: str
    source_path: str
    path_root: str  # "firecrawl" means sources relative to docs/firecrawl


class SplitInfo(BaseModel):
    name: str
    case_ids: list[str]
    description: str


class EvalRegistry(BaseModel):
    version: int = 1
    datasets: list[DatasetInfo] = Field(default_factory=list)
    splits: list[SplitInfo] = Field(default_factory=list)
    case_count: int = 0
    notes: list[str] = Field(default_factory=list)


def _normalize_firecrawl_source(path: str) -> str:
    """Map docs/-relative firecrawl paths to docs/firecrawl/-relative paths."""
    p = path.replace("\\", "/")
    if p.startswith("firecrawl/"):
        return p[len("firecrawl/") :]
    return p


def _load_harness_cases(repo_root: Path) -> list[RegistryCase]:
    golden_path = repo_root / "src" / "agentic_rag" / "eval" / "golden_set.json"
    cases = apply_graded_overlay(load_golden_set(golden_path))
    out: list[RegistryCase] = []
    for i, case in enumerate(cases, 1):
        tags = ["harness_74"]
        if case.origin == "anchor":
            tags.append("anchor_12")
            tags.append("report_style")
        out.append(
            RegistryCase(
                id=f"harness_74:{i:04d}",
                dataset="harness_74",
                query=case.query,
                expected_sources=list(case.expected_sources),
                category=case.category,
                doc_type=case.doc_type,
                origin=case.origin,
                verified=case.verified,
                split_tags=tags,
                intent=case.intent,
                graded_sources=list(case.graded_sources),
                answerable_threshold=case.answerable_threshold,
            )
        )
    return out


def _load_firecrawl_cases(repo_root: Path) -> list[RegistryCase]:
    path = repo_root / "evals" / "firecrawl_golden.jsonl"
    out: list[RegistryCase] = []
    if not path.exists():
        return out
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        sources = [_normalize_firecrawl_source(s) for s in raw.get("expected_sources", [])]
        difficulty = raw.get("difficulty", "source_coverage")
        tags = ["firecrawl_184", difficulty]
        out.append(
            RegistryCase(
                id=raw.get("id") or f"firecrawl_184:{i:04d}",
                dataset="firecrawl_184",
                query=raw["query"],
                expected_sources=sources,
                category=raw.get("category", "unknown"),
                doc_type="prose",
                origin="supplemental",
                verified=True,
                split_tags=tags,
                metadata={
                    "difficulty": difficulty,
                    "expected_answer_contains": raw.get("expected_answer_contains", []),
                    "source_url": raw.get("source_url"),
                },
            )
        )
    return out


def build_registry(
    *,
    repo_root: Path | None = None,
    evidence_root: Path | None = None,
) -> EvalRegistry:
    """Build and persist the reconciled evaluation registry + split files."""
    repo_root = (repo_root or Path.cwd()).resolve()
    evidence_root = evidence_root or (repo_root / "evidence")
    datasets_dir = evidence_root / "datasets"
    cases_dir = datasets_dir / "cases"
    splits_dir = datasets_dir / "splits"
    cases_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    harness = _load_harness_cases(repo_root)
    firecrawl = _load_firecrawl_cases(repo_root)
    all_cases = harness + firecrawl

    harness_path = cases_dir / "harness_74.jsonl"
    firecrawl_path = cases_dir / "firecrawl_184.jsonl"
    unified_path = cases_dir / "unified_index.json"

    with harness_path.open("w", encoding="utf-8") as fh:
        for case in harness:
            fh.write(case.model_dump_json() + "\n")
    with firecrawl_path.open("w", encoding="utf-8") as fh:
        for case in firecrawl:
            fh.write(case.model_dump_json() + "\n")

    unified = {
        "version": 1,
        "case_count": len(all_cases),
        "by_id": {c.id: c.model_dump() for c in all_cases},
        "query_overlap": sorted(
            set(c.query for c in harness) & set(c.query for c in firecrawl)
        ),
    }
    unified_path.write_text(json.dumps(unified, indent=2) + "\n", encoding="utf-8")

    splits = [
        SplitInfo(
            name="anchor_12",
            case_ids=[c.id for c in harness if "anchor_12" in c.split_tags],
            description="12 hand-curated anchor queries cited in TIMELAPSE/BLOG reports",
        ),
        SplitInfo(
            name="report_style",
            case_ids=[c.id for c in harness if "report_style" in c.split_tags],
            description="Alias of anchor_12 for historical report reproduction",
        ),
        SplitInfo(
            name="harness_74",
            case_ids=[c.id for c in harness],
            description=(
                "Full retrieval harness (12 anchor + 62 synthetic); "
                "actual set size is 74 not 75"
            ),
        ),
        SplitInfo(
            name="firecrawl_184",
            case_ids=[c.id for c in firecrawl],
            description="Supplemental Firecrawl grounding set (not default harness)",
        ),
    ]

    for split in splits:
        (splits_dir / f"{split.name}.json").write_text(
            json.dumps(split.model_dump(), indent=2) + "\n",
            encoding="utf-8",
        )

    registry = EvalRegistry(
        datasets=[
            DatasetInfo(
                name="harness_74",
                case_count=len(harness),
                description="Primary Hit@K/MRR harness from golden_set.json",
                source_path=str(repo_root / "src/agentic_rag/eval/golden_set.json"),
                path_root="firecrawl",
            ),
            DatasetInfo(
                name="firecrawl_184",
                case_count=len(firecrawl),
                description="Supplemental grounding set from evals/firecrawl_golden.jsonl",
                source_path=str(repo_root / "evals/firecrawl_golden.jsonl"),
                path_root="docs",
            ),
        ],
        splits=splits,
        case_count=len(all_cases),
        notes=[
            "harness_74 has 74 cases; TASKS.md '75 golden examples' is inconsistent with the repo.",
            "Query overlap between harness_74 and firecrawl_184 is expected to be empty.",
            "firecrawl_184 source paths are normalized by stripping a leading 'firecrawl/' prefix.",
            "anchor_12 cases carry graded_sources (Track B) from src/agentic_rag/eval/graded_anchor_12.json.",
        ],
    )
    (datasets_dir / "registry.json").write_text(
        json.dumps(registry.model_dump(), indent=2) + "\n",
        encoding="utf-8",
    )
    return registry


def load_split_cases(
    split_name: str,
    *,
    evidence_root: Path,
) -> list[RegistryCase]:
    """Load Eval-ready registry cases for a named split."""
    unified_path = evidence_root / "datasets" / "cases" / "unified_index.json"
    split_path = evidence_root / "datasets" / "splits" / f"{split_name}.json"
    if not unified_path.exists() or not split_path.exists():
        raise FileNotFoundError(
            f"registry/split missing for {split_name!r}; run `evidence registry` first"
        )
    unified = json.loads(unified_path.read_text(encoding="utf-8"))
    split = json.loads(split_path.read_text(encoding="utf-8"))
    cases: list[RegistryCase] = []
    for case_id in split["case_ids"]:
        raw = unified["by_id"][case_id]
        cases.append(RegistryCase.model_validate(raw))
    return cases
