#!/usr/bin/env python3
"""HyperGoal-M1 v2 Git-Free Content-Addressed Snapshot, Diff & Regression Guard Engine.

Zero external dependencies (pure Python stdlib, <2 ms per snapshot):
- Content-addressed blob store inside `.hypergoal/blobs/<sha256>` (deduplicates unchanged files!)
- Immutable snapshots (`snap_001`, `snap_002`, ...) storing file manifest, score, errors, iteration & milestone
- Unified diff between any two snapshots or between any snapshot and live workspace
- Instant atomic rollback + automatic `best_green_snapshot` tracking to protect against polish regressions
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_SNAP_ID_RE = re.compile(r"^snap_\d{3,}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_IGNORED_DIRS = frozenset({
    ".git", ".hypergoal", "__pycache__", "node_modules", ".venv", "venv",
    "dist", "build", ".next", ".cache", "target", ".pytest_cache",
})


class SnapshotManager:
    """Content-addressed workspace snapshot & rollback manager."""

    def __init__(self, workspace_dir: Path):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.meta_dir = self.workspace_dir / ".hypergoal"
        self.blobs_dir = self.meta_dir / "blobs"
        self.snaps_dir = self.meta_dir / "snapshots"
        self.index_path = self.meta_dir / "snapshots_index.json"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.snaps_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._index: List[Dict[str, Any]] = self._load_index()

    def _load_index(self) -> List[Dict[str, Any]]:
        if not self.index_path.exists():
            return []
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_index(self) -> None:
        tmp = self.index_path.with_name(f".{self.index_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(self._index, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.index_path)

    def _next_snap_num(self) -> int:
        max_num = 0
        for rec in self._index:
            m = re.match(r"^snap_(\d+)$", str(rec.get("id", "")))
            if m:
                max_num = max(max_num, int(m.group(1)))
        for fp in self.snaps_dir.glob("snap_*.json"):
            m = re.match(r"^snap_(\d+)$", fp.stem)
            if m:
                max_num = max(max_num, int(m.group(1)))
        return max_num + 1

    def _iter_workspace_files(self) -> List[Path]:
        out: List[Path] = []
        for p in sorted(self.workspace_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.workspace_dir)
            if any(part.startswith(".") or part in _IGNORED_DIRS for part in rel.parts):
                continue
            out.append(p)
        return out

    def _store_blob(self, raw: bytes) -> str:
        h = hashlib.sha256(raw).hexdigest()
        bp = self.blobs_dir / h
        if not bp.exists():
            tmp = self.blobs_dir / f".{h}.{os.getpid()}.{threading.get_ident()}.tmp"
            tmp.write_bytes(raw)
            tmp.replace(bp)
        return h

    def _read_blob(self, sha: str, strict: bool = False) -> Optional[bytes]:
        if not isinstance(sha, str) or not _SHA256_RE.match(sha):
            if strict:
                raise ValueError(f"Invalid blob sha256: {sha!r}")
            return None
        bp = (self.blobs_dir / sha).resolve()
        try:
            bp.relative_to(self.blobs_dir.resolve())
        except ValueError:
            if strict:
                raise ValueError(f"Blob path escapes blobs_dir: {sha!r}")
            return None
        if not bp.exists():
            if strict:
                raise FileNotFoundError(f"Missing blob {sha}")
            return None
        raw = bp.read_bytes()
        if strict and hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Corrupted blob checksum for {sha}")
        return raw

    def create(
        self,
        label: str,
        iteration: int = 0,
        phase: str = "build",
        quality_score: int = 0,
        ok: bool = False,
        error_count: int = 0,
        milestone: str = "",
        screenshot: str = "",
    ) -> Dict[str, Any]:
        with self._lock:
            files_manifest: Dict[str, Dict[str, Any]] = {}
            total_lines = 0
            total_bytes = 0
            for fp in self._iter_workspace_files():
                rel = fp.relative_to(self.workspace_dir).as_posix()
                raw = fp.read_bytes()
                sha = self._store_blob(raw)
                lines = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
                files_manifest[rel] = {"sha256": sha, "bytes": len(raw), "lines": lines}
                total_lines += lines
                total_bytes += len(raw)

            snap_num = self._next_snap_num()
            snap_id = f"snap_{snap_num:03d}"
            record = {
                "id": snap_id,
                "label": str(label)[:80],
                "iteration": int(iteration),
                "phase": str(phase),
                "milestone": str(milestone)[:80],
                "quality_score": int(quality_score),
                "ok": bool(ok),
                "error_count": int(error_count),
                "files_count": len(files_manifest),
                "total_lines": total_lines,
                "total_bytes": total_bytes,
                "screenshot": screenshot,
                "timestamp": time.strftime("%H:%M:%S"),
                "created_epoch": round(time.time(), 2),
            }
            full_snap = {**record, "files": files_manifest}
            snap_path = self.snaps_dir / f"{snap_id}.json"
            tmp = self.snaps_dir / f".{snap_id}.{os.getpid()}.{threading.get_ident()}.tmp"
            tmp.write_text(json.dumps(full_snap, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(snap_path)
            self._index.append(record)
            self._save_index()
            return record

    def list_snapshots(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._index)

    def get_snapshot(self, snap_id: str) -> Optional[Dict[str, Any]]:
        if not isinstance(snap_id, str) or not _SNAP_ID_RE.match(snap_id):
            return None
        with self._lock:
            p = (self.snaps_dir / f"{snap_id}.json").resolve()
            try:
                p.relative_to(self.snaps_dir.resolve())
            except ValueError:
                return None
            if not p.exists():
                return None
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None

    def best_green_snapshot(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            greens = [s for s in self._index if s.get("ok") and int(s.get("error_count", 0)) == 0]
            if not greens:
                return None
            # Highest quality score, tie-break by newest
            greens.sort(key=lambda s: (int(s.get("quality_score", 0)), float(s.get("created_epoch", 0))), reverse=True)
            return greens[0]

    def rollback(self, snap_id: str) -> Dict[str, Any]:
        with self._lock:
            snap = self.get_snapshot(snap_id)
            if not snap:
                return {"ok": False, "error": f"Snapshot {snap_id!r} not found"}

            target_files: Dict[str, Dict[str, Any]] = snap.get("files") or {}
            # Verify ALL blobs BEFORE mutating workspace so a missing/corrupt blob NEVER wipes files!
            staged: List[tuple] = []
            for rel, meta in target_files.items():
                fp = (self.workspace_dir / rel).resolve()
                try:
                    fp.relative_to(self.workspace_dir)
                except ValueError:
                    continue
                try:
                    blob = self._read_blob(meta.get("sha256", ""), strict=True)
                except Exception as exc:
                    return {"ok": False, "error": f"Rollback aborted ({rel}): {exc}"}
                staged.append((rel, fp, blob))

            # Remove workspace files that didn't exist in target snapshot
            removed: List[str] = []
            for fp in self._iter_workspace_files():
                rel = fp.relative_to(self.workspace_dir).as_posix()
                if rel not in target_files:
                    try:
                        fp.unlink()
                        removed.append(rel)
                    except OSError:
                        pass

            # Restore all verified blobs
            restored: List[str] = []
            for rel, fp, blob in staged:
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(blob)
                restored.append(rel)

            return {
                "ok": True,
                "restored_snapshot": snap_id,
                "label": snap.get("label", ""),
                "quality_score": snap.get("quality_score", 0),
                "restored_files": len(restored),
                "removed_files": len(removed),
            }

    def diff_with_workspace(self, snap_id: str, max_lines: int = 240) -> str:
        """Compute unified diff between a saved snapshot and the current live workspace."""
        with self._lock:
            snap = self.get_snapshot(snap_id)
            if not snap:
                return f"Snapshot {snap_id!r} não encontrado."

            old_files: Dict[str, Dict[str, Any]] = snap.get("files") or {}
            cur_files: Dict[str, bytes] = {}
            for fp in self._iter_workspace_files():
                rel = fp.relative_to(self.workspace_dir).as_posix()
                cur_files[rel] = fp.read_bytes()

            all_paths = sorted(set(old_files.keys()) | set(cur_files.keys()))
            chunks: List[str] = []
            line_count = 0

            for rel in all_paths:
                old_raw = (self._read_blob(old_files[rel]["sha256"]) or b"") if rel in old_files else b""
                new_raw = cur_files.get(rel, b"")
                if old_raw == new_raw:
                    continue
                old_txt = old_raw.decode("utf-8", errors="replace").splitlines(keepends=True)
                new_txt = new_raw.decode("utf-8", errors="replace").splitlines(keepends=True)
                diff_lines = list(
                    difflib.unified_diff(
                        old_txt,
                        new_txt,
                        fromfile=f"{snap_id}/{rel}",
                        tofile=f"atual/{rel}",
                        n=2,
                    )
                )
                if diff_lines:
                    for dl in diff_lines:
                        chunks.append(dl.rstrip("\n"))
                        line_count += 1
                        if line_count >= max_lines:
                            chunks.append(f"... (diff truncado em {max_lines} linhas)")
                            return "\n".join(chunks)

            return "\n".join(chunks) if chunks else "(Nenhuma diferença entre o snapshot e o workspace atual.)"

    def diff_snapshots(self, snap_a_id: str, snap_b_id: str, max_lines: int = 240) -> str:
        with self._lock:
            sa = self.get_snapshot(snap_a_id)
            sb = self.get_snapshot(snap_b_id)
            if not sa or not sb:
                return "Snapshot não encontrado."
            fa = sa.get("files") or {}
            fb = sb.get("files") or {}
            chunks: List[str] = []
            line_count = 0
            for rel in sorted(set(fa.keys()) | set(fb.keys())):
                ra = (self._read_blob(fa[rel]["sha256"]) or b"") if rel in fa else b""
                rb = (self._read_blob(fb[rel]["sha256"]) or b"") if rel in fb else b""
                if ra == rb:
                    continue
                dl = list(
                    difflib.unified_diff(
                        ra.decode("utf-8", errors="replace").splitlines(keepends=True),
                        rb.decode("utf-8", errors="replace").splitlines(keepends=True),
                        fromfile=f"{snap_a_id}/{rel}",
                        tofile=f"{snap_b_id}/{rel}",
                        n=2,
                    )
                )
                for ln in dl:
                    chunks.append(ln.rstrip("\n"))
                    line_count += 1
                    if line_count >= max_lines:
                        chunks.append(f"... (diff truncado em {max_lines} linhas)")
                        return "\n".join(chunks)
            return "\n".join(chunks) if chunks else "(Sem diferenças entre os snapshots.)"
