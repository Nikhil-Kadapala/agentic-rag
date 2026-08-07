"""Claim reconciliation HTML report for retrieval evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_rag.evidence.claims import RETRIEVAL_CLAIMS, Claim, ClaimStatus
from agentic_rag.evidence.corpus import default_evidence_root


def _load_runs(evidence_root: Path) -> list[dict[str, Any]]:
    runs_dir = evidence_root / "runs"
    if not runs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*/run_manifest.json")):
        out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


def _matches(claim: Claim, run: dict[str, Any]) -> bool:
    """Match on chunker/mode/reranker only; split preference is applied later."""
    if not claim.required_chunkers and not claim.required_modes and not claim.required_rerankers:
        return False
    cfg = run.get("config", {})
    if claim.required_chunkers and cfg.get("chunker") not in claim.required_chunkers:
        return False
    if claim.required_modes and cfg.get("mode") not in claim.required_modes:
        return False
    if claim.required_rerankers and cfg.get("reranker") not in claim.required_rerankers:
        return False
    return True


def _classify(claim: Claim, matching: list[dict[str, Any]]) -> ClaimStatus:
    if claim.status_if_missing == "deferred" and not matching:
        return "deferred"
    if not matching:
        return claim.status_if_missing

    if claim.id == "2026-07-10-golden-set-size":
        # Always partial: documented 74 vs claimed 75.
        return "partially_reproduced"

    if claim.id == "2026-07-17-okf":
        return "not_reproduced"

    # Chunking comparison claims need at least two chunkers present.
    if claim.id in {"2026-06-26-chunking-comparison", "2026-07-03-header-aware-gains"}:
        chunkers = {r["config"]["chunker"] for r in matching}
        has_pair = "fixed_lines" in chunkers and (
            "header_aware" in chunkers or "header_aware_split" in chunkers
        )
        if not has_pair:
            return "partially_reproduced"
        if claim.id == "2026-07-03-header-aware-gains":
            # Historical gains were measured on dense/hybrid. Offline BM25-only
            # evidence is setup reproduction; mark partial until dense/hybrid exists
            # and header-aware beats fixed_lines on the preferred split.
            preferred = [
                r
                for r in matching
                if r["config"].get("split") == claim.preferred_split
            ]
            by_chunker = {
                r["config"]["chunker"]: r
                for r in preferred
                if r["config"].get("mode") in {"dense", "hybrid_rrf", "hybrid_score"}
            }
            fixed = by_chunker.get("fixed_lines")
            header = by_chunker.get("header_aware") or by_chunker.get("header_aware_split")
            if fixed and header:
                if header["metrics"]["hit_rate_at_1"] >= fixed["metrics"]["hit_rate_at_1"]:
                    return "reproduced"
                return "partially_reproduced"
            return "partially_reproduced"
        return "reproduced"

    if claim.id == "2026-07-24-no-chunking":
        chunkers = {r["config"]["chunker"] for r in matching}
        if "document" in chunkers and (
            "header_aware" in chunkers or "header_aware_split" in chunkers
        ):
            return "reproduced"
        return "partially_reproduced"

    if claim.id == "2026-07-10-mode-rerank-matrix":
        modes = {r["config"]["mode"] for r in matching}
        rerankers = {r["config"]["reranker"] for r in matching}
        if {"bm25", "dense", "hybrid_rrf"} <= modes and {"off", "flashrank"} <= rerankers:
            return "reproduced"
        if matching:
            return "partially_reproduced"
        return "not_reproduced"

    return "reproduced"


def _status_color(status: ClaimStatus) -> str:
    return {
        "reproduced": "#81c995",
        "partially_reproduced": "#fdd663",
        "not_reproduced": "#f28b82",
        "deferred": "#9aa0a6",
    }[status]


def generate_claim_report(
    *,
    evidence_root: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Write ``evidence/reports/retrieval_evidence.html`` from run manifests."""
    repo_root = (repo_root or Path.cwd()).resolve()
    evidence_root = evidence_root or default_evidence_root(repo_root)
    runs = _load_runs(evidence_root)
    reports_dir = evidence_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    rows: list[str] = []
    summary: dict[ClaimStatus, int] = {
        "reproduced": 0,
        "partially_reproduced": 0,
        "not_reproduced": 0,
        "deferred": 0,
    }
    claim_payload: list[dict[str, Any]] = []

    for claim in RETRIEVAL_CLAIMS:
        matching = [r for r in runs if _matches(claim, r)]
        # For preferred-split filtering, prefer exact split matches when available.
        exact = [r for r in matching if r["config"].get("split") == claim.preferred_split]
        use = exact or matching
        status = _classify(claim, use)
        summary[status] += 1

        metric_bits: list[str] = []
        for run in use[:6]:
            m = run.get("metrics", {})
            metric_bits.append(
                f"<li><code>{run['run_id']}</code> — "
                f"HR@1={m.get('hit_rate_at_1', 0):.2%} "
                f"HR@5={m.get('hit_rate_at_5', 0):.2%} "
                f"MRR@5={m.get('mrr_at_5', 0):.4f}</li>"
            )
        metrics_html = (
            "<ul>" + "".join(metric_bits) + "</ul>" if metric_bits else "<em>No matching runs</em>"
        )
        rows.append(
            "<tr>"
            f"<td>{claim.date}</td>"
            f"<td><code>{claim.id}</code><br/>{claim.summary}</td>"
            f"<td style='color:{_status_color(status)};font-weight:600'>{status}</td>"
            f"<td>{metrics_html}<p class='muted'>{claim.notes}</p></td>"
            "</tr>"
        )
        claim_payload.append(
            {
                "id": claim.id,
                "date": claim.date,
                "summary": claim.summary,
                "status": status,
                "matching_runs": [r["run_id"] for r in use],
                "notes": claim.notes,
            }
        )

    (reports_dir / "claims.json").write_text(
        json.dumps({"claims": claim_payload, "summary": summary, "run_count": len(runs)}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    # Aggregate metrics table across all runs
    run_rows: list[str] = []
    for run in runs:
        cfg = run.get("config", {})
        m = run.get("metrics", {})
        ans = m.get("answerable_at_5")
        ndcg = m.get("ndcg_at_5")
        ans_s = f"{ans:.0%}" if isinstance(ans, float) else "—"
        ndcg_s = f"{ndcg:.3f}" if isinstance(ndcg, float) else "—"
        run_rows.append(
            "<tr>"
            f"<td><code>{run['run_id']}</code></td>"
            f"<td>{cfg.get('chunker')}</td>"
            f"<td>{cfg.get('mode')}</td>"
            f"<td>{cfg.get('reranker')}</td>"
            f"<td>{cfg.get('split')}</td>"
            f"<td>{m.get('hit_rate_at_1', 0):.2%}</td>"
            f"<td>{m.get('hit_rate_at_5', 0):.2%}</td>"
            f"<td>{m.get('mrr_at_5', 0):.4f}</td>"
            f"<td>{ans_s}</td>"
            f"<td>{ndcg_s}</td>"
            "</tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Retrieval Evidence Report</title>
  <style>
    body {{ font: 14px/1.5 system-ui, sans-serif; background:#0f1115; color:#e8eaed; margin:0; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 28px 18px 64px; }}
    h1 {{ font-size: 26px; margin: 0 0 8px; }}
    h2 {{ margin-top: 32px; border-bottom: 1px solid #2a2f3a; padding-bottom: 6px; }}
    .muted {{ color:#9aa0a6; }}
    .cards {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:10px; margin: 16px 0; }}
    .card {{ background:#171a21; border:1px solid #2a2f3a; border-radius:10px; padding:12px; }}
    .stat {{ font-size: 22px; font-weight: 700; }}
    table {{ width:100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border:1px solid #2a2f3a; padding:8px; vertical-align: top; text-align:left; }}
    th {{ background:#1c212b; color:#9aa0a6; }}
    code {{ font-family: ui-monospace, Menlo, monospace; font-size: 12px; }}
    @media (max-width: 800px) {{ .cards {{ grid-template-columns: 1fr 1fr; }} }}
  </style>
</head>
<body>
<main>
  <h1>Retrieval Evidence Report</h1>
  <p class="muted">Claim reconciliation against TASKS.md retrieval work (06/19–07/24). Generation metrics are deferred.</p>
  <div class="cards">
    <div class="card"><div class="muted">Reproduced</div><div class="stat" style="color:#81c995">{summary['reproduced']}</div></div>
    <div class="card"><div class="muted">Partial</div><div class="stat" style="color:#fdd663">{summary['partially_reproduced']}</div></div>
    <div class="card"><div class="muted">Not reproduced</div><div class="stat" style="color:#f28b82">{summary['not_reproduced']}</div></div>
    <div class="card"><div class="muted">Deferred</div><div class="stat" style="color:#9aa0a6">{summary['deferred']}</div></div>
  </div>

  <h2>Claims</h2>
  <table>
    <thead><tr><th>Date</th><th>Claim</th><th>Status</th><th>Evidence</th></tr></thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>

  <h2>All runs ({len(runs)})</h2>
  <table>
    <thead>
      <tr>
        <th>Run</th><th>Chunker</th><th>Mode</th><th>Reranker</th><th>Split</th>
        <th>HR@1</th><th>HR@5</th><th>MRR@5</th>
        <th>Ans@5</th><th>nDCG@5</th>
      </tr>
    </thead>
    <tbody>
      {''.join(run_rows) if run_rows else '<tr><td colspan="10"><em>No runs yet</em></td></tr>'}
    </tbody>
  </table>

  <h2>Limitations</h2>
  <ul>
    <li>OKF / YAML frontmatter / OpenWiki / PDF compiler claims remain unsupported by this repository.</li>
    <li>Dense / hybrid / FlashRank runs require API credentials and are skipped when unavailable.</li>
    <li>Historical percentage claims may differ due to corpus drift; directionality is the reproduction target.</li>
    <li>Golden set size is 74 cases in-repo, not 75 as stated in TASKS.md.</li>
  </ul>
</main>
</body>
</html>
"""
    out = reports_dir / "retrieval_evidence.html"
    out.write_text(html, encoding="utf-8")
    return out
