"""Immutable corpus snapshots for retrieval evidence runs."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class FileFingerprint(BaseModel):
    path: str
    sha256: str
    bytes: int
    lines: int


class SnapshotManifest(BaseModel):
    snapshot_id: str
    corpus_root: str
    created_at: str
    file_count: int
    total_bytes: int
    total_lines: int
    files: list[FileFingerprint] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def default_evidence_root(repo_root: Path | None = None) -> Path:
    root = repo_root or Path.cwd()
    return root / "evidence"


def create_snapshot(
    corpus_dir: Path,
    *,
    snapshot_id: str | None = None,
    evidence_root: Path | None = None,
    repo_root: Path | None = None,
) -> SnapshotManifest:
    """Hash every ``*.md`` under ``corpus_dir`` into an immutable snapshot manifest."""
    corpus_dir = corpus_dir.resolve()
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {corpus_dir}")

    evidence_root = evidence_root or default_evidence_root(repo_root)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    snapshot_id = snapshot_id or f"firecrawl-{stamp}"

    files: list[FileFingerprint] = []
    total_bytes = 0
    total_lines = 0
    for path in sorted(corpus_dir.glob("**/*.md")):
        rel = str(path.relative_to(corpus_dir)).replace("\\", "/")
        digest = _sha256_file(path)
        size = path.stat().st_size
        try:
            text = path.read_text(encoding="utf-8")
            line_count = len(text.splitlines())
        except UnicodeDecodeError:
            line_count = 0
        files.append(FileFingerprint(path=rel, sha256=digest, bytes=size, lines=line_count))
        total_bytes += size
        total_lines += line_count

    manifest = SnapshotManifest(
        snapshot_id=snapshot_id,
        corpus_root=str(corpus_dir),
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        file_count=len(files),
        total_bytes=total_bytes,
        total_lines=total_lines,
        files=files,
    )

    out_dir = evidence_root / "corpus" / "snapshots" / snapshot_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "snapshot_manifest.json"
    out_path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")

    # Convenience pointer for "latest"
    latest = evidence_root / "corpus" / "snapshots" / "LATEST"
    latest.write_text(snapshot_id + "\n", encoding="utf-8")
    return manifest


def load_snapshot(evidence_root: Path, snapshot_id: str | None = None) -> SnapshotManifest:
    if snapshot_id is None:
        latest = evidence_root / "corpus" / "snapshots" / "LATEST"
        if not latest.exists():
            raise FileNotFoundError("no snapshot; run `evidence snapshot` first")
        snapshot_id = latest.read_text(encoding="utf-8").strip()
    path = evidence_root / "corpus" / "snapshots" / snapshot_id / "snapshot_manifest.json"
    return SnapshotManifest.model_validate_json(path.read_text(encoding="utf-8"))


def verify_snapshot(manifest: SnapshotManifest) -> list[str]:
    """Return a list of drift messages; empty means the snapshot still matches disk."""
    root = Path(manifest.corpus_root)
    problems: list[str] = []
    on_disk = {str(p.relative_to(root)).replace("\\", "/"): p for p in root.glob("**/*.md")}
    expected = {f.path: f for f in manifest.files}
    for path, fp in expected.items():
        if path not in on_disk:
            problems.append(f"missing: {path}")
            continue
        digest = _sha256_file(on_disk[path])
        if digest != fp.sha256:
            problems.append(f"hash mismatch: {path}")
    for path in sorted(set(on_disk) - set(expected)):
        problems.append(f"unexpected: {path}")
    return problems
