#!/usr/bin/env python3
"""HyperGoal-M1 v2: Multi-Stage Autonomous Software Engineering Engine + Live Preview Studio.

Preserves HyperNeutrino-M1 Super Engine v2's Metal 4 speed (~98% live KV hits, <1ms Slot 0 / NVMe
system-prefix cache, adaptive 36L NormBridge / 48L MoE-Spec depth scheduling, flat ~0.85 GB RAM)
while unlocking genuine multi-file complex engineering:

  Stage 0 · Domain Intelligence & Repo X-Ray:
      Auto-detects project archetype (web_game, web_3d, creative_sim, web_app, fullstack_py,
      python_app, native_app), loads domain excellence standards & Knowledge Book facts.
  Stage 1 · Phase 0 Master Architect Blueprint (Structured JSON Prefill):
      Designs vision, wow-factor features, Design System, modular file graph, cross-file DOM/ESM/API
      contracts, and ordered Milestones BEFORE writing code.
  Stage 2 · High-Speed Native Tooling + Milestone Sprints:
      3 compact byte-invariant native tools (`write_file`, `edit_file` with fuzzy/line-range multi-edit,
      `workspace` CodeAct) — zero double-escaping failures, Suffix-64 fast edits, compact deterministic
      Repo Map + automatic +-8-line error context injection!
  Stage 3 · Hard Multi-Layer Verification Gate + Runtime Probing:
      Batched JSC/Node JS (classic + ES module) & CSS/HTML/JSON/SVG/Python checks, Cross-File DOM `#id`
      & ES `import`/`export` Contract Auditor, Anti-Stub gate, HTTP API smoke runner, Live Preview Studio
      telemetry + Pure-Stdlib Headless Chrome CDP probe & screenshots, Quantitative Quality Score (0-100).
  Stage 4 · Adversarial Critic + Surgical Polish + Automatic Regression Guard:
      Fresh-context Critic identifies top high-impact upgrades -> targeted Polish Sprint -> content-addressed
      SnapshotManager auto-protects the highest-scoring green build against regressions!
  Stage 5 · Live Post-Completion Steering (`--keep-open`):
      Keeps the warm engine ready so live instructions typed in the Studio immediately build new features!
"""
from __future__ import annotations

import argparse
import ast
import base64
import builtins
import collections
import html as _html
import io
import json
import math
import os
import py_compile
import random
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from hyper_neutrino.goal_analyzer import (
    ARCHETYPES,
    analyze_workspace,
    check_js_syntax,
    detect_archetype,
    extract_error_code_snippets,
    format_repo_map,
    list_project_files,
    run_headless_browser_probe,
)
from hyper_neutrino.goal_snapshots import SnapshotManager
from hyper_neutrino.goal_studio import GoalStudioServer
from hyper_neutrino.hyper_os import (
    close_browser_tabs_or_apps,
    ensure_native_dylib_built,
    get_mac_mem_info,
    list_gui_apps,
    print_mem_card,
    start_caffeinate,
    stop_stale_engine_processes,
)

C_RST = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_RED = "\033[31m"
C_MAGENTA = "\033[35m"

# =============================================================================
# 1. COMPACT, BYTE-INVARIANT NATIVE TOOL SCHEMA (~310 TOK -> SLOT 0 KV CACHE!)
# =============================================================================

GOAL_TOOL_SPEC: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create/overwrite/append a file directly (auto syntax-checks & reloads Preview).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "mode": {"type": "string", "enum": ["overwrite", "append"]},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Surgical file edit via old->new, start_line..end_line, or edits list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "edits": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace",
            "description": "Python CodeAct: read(p,s,e), read_symbol(p,name), grep(pat), rm(p), mv(a,b), verify(), browser_check(), run(cmd), http_test(cmd,checks), snapshot(lbl), rollback(id), save_note(k,v), mark_step(i,st,note), finish(summary).",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
]

# Kept 100% BYTE-IDENTICAL across all build/fix/polish iterations for <1ms Slot 0 / NVMe KV cache hits (~460 tok total with tools!).
GOAL_SYSTEM_PROMPT = """[HYPERGOAL-M1 v2 AUTONOMOUS ENGINEER]
Build complete, modular, polished, zero-bug projects inside the workspace.
RULES:
1. Repo Map in the user prompt is LIVE — NEVER waste Step 1 calling ls()! Immediately call `write_file(path, content)` or `edit_file(...)` to build/fix files!
2. Honor all Blueprint contracts: every `getElementById`/`querySelector('#id')` MUST match an HTML or dynamic `id`; every `<script src>`, `<link href>`, and ES `import` MUST resolve cleanly; ZERO stubs/TODOs/dead buttons!
3. Keep each file focused and substantial (~70-220 lines) with rich UX, visuals, WebAudio/animations/tests as appropriate. Prefer `edit_file` for targeted fixes on existing files.
4. Run `workspace("verify()")` (and `run(...)`/`http_test(...)` for Python/backend/native) before calling `workspace("finish('resumo')")`. Only call `finish()` when ALL planned files exist and verify() passes with 0 errors.
5. Keep chat prose <=2 lines after tools. Never import preloaded workspace globals."""

ARCHITECT_SYSTEM_PROMPT = """Você é o ARQUITETO-CHEFE do HyperGoal-M1 v2. Projete uma arquitetura modular, impressionante e 100% realizável SEM bundler/npm (HTML+CSS+JS puros ordenados ou ES modules, ou Python stdlib).
Retorne EXCLUSIVAMENTE um JSON PLANO válido (sem objetos aninhados em listas!) neste formato exato:
{"project_name":"Nome","archetype":"web_game","vision":"Visão em 1 frase","wow_features":["recurso 1","recurso 2","recurso 3"],"palette":["#070b14","#38bdf8","#f472b6","#34d399"],"files":["index.html","css/style.css","js/audio.js","js/entities.js","js/engine.js"],"dom_ids":["game-canvas","btn-start","btn-pause","btn-mute","score-value"],"exports":["AudioFX","GameEngine"],"milestones":["HTML e CSS cyberpunk responsivo com todos os IDs","Audio WebAudio e entidades/partículas","Motor principal 60fps, chefe, placar localStorage e verificação"]}"""

CRITIC_SYSTEM_PROMPT = """Você é o CRÍTICO ADVERSARIAL do HyperGoal-M1 v2. Analise o Repo Map, Score, Telemetria e amostras de código para propor 3-4 upgrades cirúrgicos de MAIOR IMPACTO (visual, micro-animações, WebAudio/juice, atalhos, responsividade, edge cases) sem quebrar nada.
Retorne EXCLUSIVAMENTE um JSON PLANO válido neste formato exato:
{"verdict":"needs_polish","strengths":["ponto forte 1"],"upgrades":["css/style.css :: Título curto :: Instrução cirúrgica exata via edit_file","js/engine.js :: Título curto :: Instrução cirúrgica exata via edit_file"]}"""


# =============================================================================
# 2. JSON EXTRACTION & SALVAGE HELPERS (BULLETPROOF PARSING!)
# =============================================================================

def _extract_json_object(text: str, list_key: str = "") -> Optional[Dict[str, Any]]:
    s = str(text or "").strip()
    if not s:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    if start == -1:
        return None
    sub = s[start:]
    try:
        obj, _ = json.JSONDecoder().raw_decode(sub)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Balance unclosed braces/brackets in LIFO stack order for truncated outputs
    stack: List[str] = []
    in_str = False
    esc = False
    for ch in sub:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]"):
            if stack and stack[-1] == ch:
                stack.pop()
    if not in_str and stack:
        cand = sub.rstrip(", \n\r\t") + "".join(reversed(stack))
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    end = sub.rfind("}")
    if end > 0:
        try:
            obj = json.loads(sub[: end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    if list_key:
        mk = re.search(rf'"{re.escape(list_key)}"\s*:\s*\[', sub)
        if mk:
            pos = mk.end()
            dec = json.JSONDecoder()
            items = []
            while pos < len(sub):
                while pos < len(sub) and sub[pos] in " \t\r\n,":
                    pos += 1
                if pos >= len(sub) or sub[pos] != "{":
                    break
                try:
                    it, nxt = dec.raw_decode(sub, pos)
                    if isinstance(it, dict):
                        items.append(it)
                    pos = nxt
                except Exception:
                    break
            if items:
                return {list_key: items}
    return None


def _normalize_blueprint(raw: Optional[Dict[str, Any]], goal: str, arch_id: str, existing_files: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Ensure Blueprint always has a valid, complete, actionable structure even if LLM output was partial."""
    bp = dict(raw) if isinstance(raw, dict) else {}
    bp["project_name"] = str(bp.get("project_name") or goal[:48]).strip()[:70]
    bp["archetype"] = str(bp.get("archetype") or arch_id).strip()
    if bp["archetype"] not in ARCHETYPES:
        bp["archetype"] = arch_id
    bp["vision"] = str(bp.get("vision") or goal[:240]).strip()[:320]
    bp["wow_features"] = [str(x).strip()[:140] for x in (bp.get("wow_features") or []) if str(x).strip()][:6]
    if not isinstance(bp.get("design_system"), dict):
        pal = [str(c).strip() for c in (bp.get("palette") or []) if str(c).strip()][:6]
        bp["design_system"] = {
            "style": str(bp.get("style") or "modern dark high-contrast"),
            "palette": pal or ["#070b14", "#38bdf8", "#a855f7", "#34d399"],
        }
    if not isinstance(bp.get("contracts"), dict):
        bp["contracts"] = {
            "dom_ids": [str(x).strip().lstrip("#") for x in (bp.get("dom_ids") or []) if str(x).strip()][:20],
            "exports": [str(x).strip() for x in (bp.get("exports") or []) if str(x).strip()][:14],
            "routes_or_cli": [str(x).strip() for x in (bp.get("routes_or_cli") or []) if str(x).strip()][:10],
        }

    # Normalize files manifest
    norm_files: List[Dict[str, str]] = []
    for f in (bp.get("files") or [])[:12]:
        if isinstance(f, str) and f.strip():
            norm_files.append({"path": f.strip().lstrip("./"), "purpose": ""})
        elif isinstance(f, dict) and str(f.get("path") or "").strip():
            norm_files.append({
                "path": str(f["path"]).strip().lstrip("./"),
                "purpose": str(f.get("purpose") or f.get("role") or "")[:140],
            })
    if not norm_files:
        if existing_files:
            norm_files = [{"path": ef["path"], "purpose": "existing workspace module"} for ef in existing_files[:8]]
        else:
            hints = [h.strip() for h in ARCHETYPES[arch_id]["files_hint"].split(",") if h.strip()]
            norm_files = [{"path": h, "purpose": "core project module"} for h in hints[:5]]
    bp["files"] = norm_files

    # Normalize milestones (and distribute planned files across flat string milestones!)
    norm_ms: List[Dict[str, Any]] = []
    f_paths = [f["path"] for f in norm_files]
    # Accept `next_steps` as fallback for `milestones`
    raw_ms = list(bp.get("milestones") or bp.get("next_steps") or [])[:8]
    for idx, m in enumerate(raw_ms, 1):
        if isinstance(m, str) and m.strip():
            norm_ms.append({"id": idx, "title": m.strip()[:100], "files": [], "dod": "Implementado e verificado sem erros", "status": "in_progress" if idx == 1 else "pending", "note": ""})
        elif isinstance(m, dict) and str(m.get("title") or "").strip():
            m_files = [str(x).strip().lstrip("./") for x in (m.get("files") or []) if str(x).strip()][:8]
            norm_ms.append({
                "id": idx,
                "title": str(m["title"]).strip()[:100],
                "files": m_files,
                "dod": str(m.get("dod") or "")[:160],
                "status": str(m.get("status") or ("in_progress" if idx == 1 else "pending")),
                "note": str(m.get("note") or "")[:100],
            })
    if norm_ms and f_paths and not any(m["files"] for m in norm_ms):
        # Distribute files evenly across milestones in build order (HTML/CSS first, then JS/PY modules!)
        n_m = len(norm_ms)
        chunk = max(1, (len(f_paths) + n_m - 1) // n_m)
        for i_m, m in enumerate(norm_ms):
            m["files"] = f_paths[i_m * chunk : (i_m + 1) * chunk]
    if not norm_ms:
        mid = max(1, len(f_paths) // 2)
        norm_ms = [
            {"id": 1, "title": "Estrutura Base, Design System & Contratos", "files": f_paths[:mid], "dod": "Arquivos iniciais válidos e contratos prontos", "status": "in_progress", "note": ""},
            {"id": 2, "title": "Motor Principal, Interatividade & Recursos", "files": f_paths[mid:], "dod": "Todas as funcionalidades implementadas sem stubs", "status": "pending", "note": ""},
            {"id": 3, "title": "Integração Completa, Verificação & Testes", "files": [], "dod": "verify() 100% PASS e runtime sem erros", "status": "pending", "note": ""},
        ]
    bp["milestones"] = norm_ms
    return bp


# =============================================================================
# 3. WORKSPACE-JAILED TOOLBOX v2 (NATIVE WRITE/EDIT + CODEACT + HTTP/BROWSER TEST)
# =============================================================================

_BLOCKED_SHELL_PATTERNS = (
    r"\bsudo\b",
    r"\brm\s+-[^\s]*r[^\s]*f\s+/",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bshutdown\b",
    r"\breboot\b",
    r"\bkillall\b",
    r"\bosascript\b",
    r"\bcurl\b.*\|\s*(?:ba)?sh",
)


@dataclass
class WorkspaceExecResult:
    ok: bool
    step: int
    ms: float
    tool: str = "workspace"
    out: str = ""
    val: str = ""
    err: Optional[str] = None
    actions: List[str] = field(default_factory=list)

    def to_model_text(self) -> str:
        st = "OK" if self.ok else "ERR"
        lines = [f"[{self.tool}#{self.step} {st} {self.ms:.0f}ms]"]
        if self.actions:
            lines.append("actions: " + "; ".join(self.actions[:10]))
        if self.out:
            lines.append("out: " + self.out)
        if self.val:
            lines.append("val: " + self.val)
        if self.err:
            lines.append("err: " + self.err)
        if len(lines) == 1:
            lines.append("val: (ok)")
        txt = "\n".join(lines)
        return txt if len(txt) <= 2400 else txt[:2390] + "...[trunc]"


class WorkspaceToolbox:
    """Strictly jailed multi-tool engineering environment directly connected to Studio & SnapshotManager."""

    def __init__(
        self,
        workspace_dir: Path,
        studio: Optional[GoalStudioServer] = None,
        snapshots: Optional[SnapshotManager] = None,
        allow_web: bool = False,
        enable_headless: bool = True,
    ):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.studio = studio
        self.snapshots = snapshots or SnapshotManager(self.workspace_dir)
        self.allow_web = allow_web
        self.enable_headless = enable_headless

        self.blueprint: Dict[str, Any] = {}
        self.archetype: str = "web_app"
        self.plan: List[Dict[str, Any]] = []
        self.blackboard: Dict[str, str] = {}
        self.finished: bool = False
        self.finish_summary: str = ""
        self.total_writes: int = 0
        self.total_edits: int = 0
        self.last_analysis: Optional[Dict[str, Any]] = None
        self.last_test_result: Optional[Dict[str, Any]] = None
        self.current_iteration: int = 0
        self.max_iters: int = 14
        self._manifest_warned_once: bool = False

        self._step_actions: List[str] = []
        self._step_counter: int = 0
        self._dirty_files: bool = False

    def _safe_path(self, rel: str) -> Path:
        raw = str(rel or "").strip()
        if not raw:
            raise ValueError("Empty path")
        p = Path(raw)
        cand = p.resolve() if p.is_absolute() else (self.workspace_dir / p).resolve()
        try:
            rel_ok = cand.relative_to(self.workspace_dir)
        except ValueError:
            raise PermissionError(f"Path outside project workspace blocked: {rel!r}")
        if rel_ok.parts and rel_ok.parts[0] == ".hypergoal":
            raise PermissionError("Cannot modify internal .hypergoal metadata directly")
        return cand

    def ls(self, sub: str = ".") -> List[Dict[str, Any]]:
        base = self._safe_path(sub) if sub not in ("", ".") else self.workspace_dir
        if not base.exists():
            return []
        files = list_project_files(self.workspace_dir)
        if base != self.workspace_dir:
            pref = base.relative_to(self.workspace_dir).as_posix() + "/"
            files = [f for f in files if f["path"].startswith(pref)]
        return files

    def repo_map(self) -> str:
        an = self._quick_analyze()
        self._step_actions.append("repo_map()")
        return format_repo_map(an, max_chars=2200)

    def read(self, path: str, start: Any = 1, end: Any = 220, *extra_paths: str) -> str:
        # Gracefully tolerate multi-file calls like read('css/style.css', 'index.html') instead of crashing on int('index.html')!
        if isinstance(start, str) and not start.strip().isdigit():
            paths = [path, start] + [str(x) for x in ([end] if isinstance(end, str) and not end.strip().isdigit() else [])] + [str(p) for p in extra_paths]
            chunks = [self.read(p, 1, 220) for p in paths]
            return "\n\n".join(chunks)
        fp = self._safe_path(path)
        if not fp.exists():
            raise FileNotFoundError(f"File not found: {path}")
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        s = max(1, int(start))
        e = min(len(lines), max(s, int(end)))
        numbered = [f"{i:4d}| {lines[i-1]}" for i in range(s, e + 1)]
        rel = fp.relative_to(self.workspace_dir).as_posix()
        header = f"=== {rel} (L{s}-{e} / {len(lines)}) ==="
        self._step_actions.append(f"read({rel} L{s}-{e})")
        return header + "\n" + "\n".join(numbered)

    def read_symbol(self, path: str, name: str, context: int = 45) -> str:
        """Jump straight to a function/class/id definition in a file without reading the entire file!"""
        fp = self._safe_path(path)
        if not fp.exists():
            raise FileNotFoundError(f"File not found: {path}")
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        pat = re.compile(rf"\b(?:function\*?|class|def|const|let|var|export|id\s*=\s*['\"])\s*{re.escape(name)}\b")
        for idx, ln in enumerate(lines, 1):
            if pat.search(ln) or f'id="{name}"' in ln or f"id='{name}'" in ln:
                return self.read(path, max(1, idx - 3), min(len(lines), idx + context))
        # Fallback plain substring search
        for idx, ln in enumerate(lines, 1):
            if name in ln:
                return self.read(path, max(1, idx - 3), min(len(lines), idx + context))
        return f"Symbol {name!r} not found in {path}"

    def _instant_syntax_check(self, fp: Path, txt: str, rel: str) -> Optional[str]:
        ext = fp.suffix.lower()
        if ext in (".js", ".mjs"):
            return check_js_syntax(txt, rel, filepath=str(fp), is_module=(ext == ".mjs"))
        if ext == ".py":
            try:
                ast.parse(txt, filename=rel)
                py_compile.compile(str(fp), doraise=True)
            except SyntaxError as exc:
                return f"{rel}:L{exc.lineno}: {exc.msg}"
            except py_compile.PyCompileError as exc:
                return str(exc.msg)[:240]
        if ext == ".json":
            try:
                json.loads(txt)
            except json.JSONDecodeError as exc:
                return f"{rel}:L{exc.lineno}: {exc.msg}"
        if ext == ".css":
            from hyper_neutrino.goal_analyzer import analyze_css
            ca = analyze_css(txt, rel)
            if ca["errors"]:
                e = ca["errors"][0]
                return f"{rel}:L{e['line']}: {e['message']}"
        return None

    def write(self, path: str, content: str, mode: str = "overwrite") -> Dict[str, Any]:
        fp = self._safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        txt = str(content)
        if mode == "append" and fp.exists():
            prev = fp.read_text(encoding="utf-8", errors="replace")
            sep = "\n" if (prev and not prev.endswith("\n")) else ""
            txt = prev + sep + txt
        fp.write_text(txt, encoding="utf-8")
        self.total_writes += 1
        self._dirty_files = True
        self.last_test_result = None
        if self.studio is not None:
            self.studio.clear_browser_errors()
        n_lines = txt.count("\n") + (1 if txt and not txt.endswith("\n") else 0)
        rel = fp.relative_to(self.workspace_dir).as_posix()
        self._step_actions.append(f"write({rel}, {n_lines}L)")
        syntax_err = self._instant_syntax_check(fp, txt, rel)
        res: Dict[str, Any] = {"ok": syntax_err is None, "path": rel, "lines": n_lines, "bytes": len(txt.encode("utf-8"))}
        if syntax_err:
            res["syntax_error"] = syntax_err
        return res

    @staticmethod
    def _apply_single_edit(txt: str, old: str = "", new: str = "", start_line: int = 0, end_line: int = 0) -> Tuple[str, str]:
        """Apply exact, whitespace-normalized fuzzy, or 1-based line-range edit."""
        if start_line and start_line >= 1:
            lines = txt.splitlines(keepends=True)
            s = max(1, int(start_line))
            e = int(end_line) if (end_line and end_line >= s) else s
            if s > len(lines) + 1:
                raise ValueError(f"start_line {s} exceeds file length ({len(lines)} lines)")
            rep = str(new)
            if rep and not rep.endswith("\n") and e < len(lines):
                rep += "\n"
            updated = "".join(lines[: s - 1]) + rep + "".join(lines[e:])
            return updated, f"L{s}-{min(e, len(lines))}"

        if not old:
            raise ValueError("Provide either `old` text or `start_line`/`end_line`")
        if old in txt:
            return txt.replace(old, str(new), 1), "exact"

        # Smart whitespace-tolerant fallback (line-trimmed unique match!)
        src_lines = txt.splitlines(keepends=True)
        old_lines = [ln.strip() for ln in old.splitlines()]
        if old_lines:
            n_old = len(old_lines)
            matches: List[int] = []
            for i in range(0, len(src_lines) - n_old + 1):
                if all(src_lines[i + j].strip() == old_lines[j] for j in range(n_old)):
                    matches.append(i)
            if len(matches) == 1:
                idx = matches[0]
                # Preserve leading indent of first matched line if replacement has no indent
                rep = "" if new is None else str(new)
                m_ind = re.match(r"^([ \t]+)", src_lines[idx])
                if m_ind and rep and not rep[0] in (" ", "\t"):
                    ind = m_ind.group(1)
                    rep = "\n".join((ind + ln if ln.strip() else ln) for ln in rep.splitlines()) + ("\n" if rep.endswith("\n") else "")
                if rep and not rep.endswith("\n") and idx + n_old < len(src_lines):
                    rep += "\n"
                updated = "".join(src_lines[:idx]) + rep + "".join(src_lines[idx + n_old :])
                return updated, f"fuzzy@L{idx + 1}"

        raise ValueError("Target snippet not found (use `read(path, start, end)` or `start_line`/`end_line`!)")

    def edit(
        self,
        path: str,
        old: str = "",
        new: str = "",
        start_line: int = 0,
        end_line: int = 0,
        edits: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        fp = self._safe_path(path)
        if not fp.exists():
            raise FileNotFoundError(f"File not found: {path}")
        txt = fp.read_text(encoding="utf-8", errors="replace")
        modes: List[str] = []

        if edits and isinstance(edits, list):
            valid_edits = [it for it in edits if isinstance(it, dict)]
            if not valid_edits:
                raise ValueError("edits must contain at least one edit dictionary")
            # Apply line-range edits bottom-up so earlier line numbers stay exact
            if all(int(it.get("start_line") or 0) > 0 for it in valid_edits):
                valid_edits = sorted(valid_edits, key=lambda it: int(it.get("start_line") or 0), reverse=True)
            for item in valid_edits:
                raw_new = item.get("new") if "new" in item else item.get("replacement", "")
                txt, m = self._apply_single_edit(
                    txt,
                    old=str(item.get("old") or item.get("target") or ""),
                    new="" if raw_new is None else str(raw_new),
                    start_line=int(item.get("start_line") or 0),
                    end_line=int(item.get("end_line") or 0),
                )
                modes.append(m)
        else:
            txt, m = self._apply_single_edit(txt, old=old, new="" if new is None else str(new), start_line=start_line, end_line=end_line)
            modes.append(m)

        fp.write_text(txt, encoding="utf-8")
        self.total_edits += 1
        self._dirty_files = True
        self.last_test_result = None
        if self.studio is not None:
            self.studio.clear_browser_errors()
        rel = fp.relative_to(self.workspace_dir).as_posix()
        n_lines = txt.count("\n") + (1 if txt and not txt.endswith("\n") else 0)
        self._step_actions.append(f"edit({rel}, {','.join(modes)})")
        syntax_err = self._instant_syntax_check(fp, txt, rel)
        res: Dict[str, Any] = {"ok": syntax_err is None, "path": rel, "applied": len(modes), "modes": modes, "lines": n_lines}
        if syntax_err:
            res["syntax_error"] = syntax_err
        return res

    def append(self, path: str, content: str) -> Dict[str, Any]:
        return self.write(path, content, mode="append")

    def rm(self, path: str) -> Dict[str, Any]:
        fp = self._safe_path(path)
        if not fp.exists():
            return {"ok": False, "error": "not found"}
        if fp.is_dir():
            raise ValueError("rm() only removes individual files")
        rel = fp.relative_to(self.workspace_dir).as_posix()
        fp.unlink()
        self._dirty_files = True
        self.last_test_result = None
        self._step_actions.append(f"rm({rel})")
        return {"ok": True, "removed": rel}

    def mv(self, src: str, dst: str) -> Dict[str, Any]:
        fps = self._safe_path(src)
        fpd = self._safe_path(dst)
        if not fps.exists():
            raise FileNotFoundError(f"Source not found: {src}")
        fpd.parent.mkdir(parents=True, exist_ok=True)
        fps.rename(fpd)
        self._dirty_files = True
        self.last_test_result = None
        self._step_actions.append(f"mv({src}->{dst})")
        return {"ok": True, "from": src, "to": dst}

    def mkdir(self, path: str) -> Dict[str, Any]:
        fp = self._safe_path(path)
        fp.mkdir(parents=True, exist_ok=True)
        rel = fp.relative_to(self.workspace_dir).as_posix()
        self._step_actions.append(f"mkdir({rel})")
        return {"ok": True, "dir": rel}

    def grep(self, pattern: str, sub: str = ".") -> List[Dict[str, Any]]:
        rx = re.compile(pattern, re.IGNORECASE)
        hits = []
        for f in self.ls(sub):
            fp = self.workspace_dir / f["path"]
            try:
                for idx, ln in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if rx.search(ln):
                        hits.append({"file": f["path"], "line": idx, "text": ln.strip()[:140]})
                        if len(hits) >= 28:
                            return hits
            except Exception:
                continue
        return hits

    def run(self, cmd: str, timeout: int = 20) -> Dict[str, Any]:
        c = str(cmd or "").strip()
        for pat in _BLOCKED_SHELL_PATTERNS:
            if re.search(pat, c, re.IGNORECASE):
                raise PermissionError(f"Blocked unsafe shell command: {c!r}")
        self._step_actions.append(f"run({c[:55]})")
        try:
            p = subprocess.run(
                c,
                shell=True,
                cwd=str(self.workspace_dir),
                text=True,
                capture_output=True,
                timeout=max(1, min(int(timeout), 45)),
            )
            return {
                "ok": p.returncode == 0,
                "exit_code": p.returncode,
                "stdout": (p.stdout or "").strip()[:1400],
                "stderr": (p.stderr or "").strip()[:900],
            }
        except subprocess.TimeoutExpired:
            return {"ok": False, "exit_code": -1, "stderr": f"Command timed out after {timeout}s"}

    def http_test(self, server_cmd: str, checks: List[Dict[str, Any]], startup_wait: float = 1.2) -> Dict[str, Any]:
        """Spin up a local server on an ephemeral port (via PORT env var), run HTTP checks, and tear it down cleanly!"""
        for pat in _BLOCKED_SHELL_PATTERNS:
            if re.search(pat, server_cmd, re.IGNORECASE):
                raise PermissionError(f"Blocked unsafe server command: {server_cmd!r}")
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        env = os.environ.copy()
        env["PORT"] = str(port)
        cmd_fmt = server_cmd.replace("{port}", str(port)).replace("$PORT", str(port))
        proc = subprocess.Popen(
            cmd_fmt,
            shell=True,
            cwd=str(self.workspace_dir),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        results: List[Dict[str, Any]] = []
        all_ok = True
        try:
            time.sleep(min(3.0, max(0.3, float(startup_wait))))
            for chk in (checks or [])[:10]:
                method = str(chk.get("method") or "GET").upper()
                path = str(chk.get("path") or "/")
                if not path.startswith("/"):
                    path = "/" + path
                url = f"http://127.0.0.1:{port}{path}"
                body_data = chk.get("json")
                raw_body = json.dumps(body_data).encode("utf-8") if body_data is not None else None
                headers = {"Content-Type": "application/json"} if raw_body is not None else {}
                req = urllib.request.Request(url, data=raw_body, headers=headers, method=method)
                expect_status = int(chk.get("expect_status") or 200)
                try:
                    with opener.open(req, timeout=4.0) as resp:
                        st = resp.status
                        txt = resp.read().decode("utf-8", errors="replace")[:400]
                        passed = (st == expect_status)
                        if chk.get("expect_contains") and str(chk["expect_contains"]) not in txt:
                            passed = False
                        results.append({"method": method, "path": path, "status": st, "ok": passed, "body": txt[:140]})
                        if not passed:
                            all_ok = False
                except Exception as exc:
                    all_ok = False
                    results.append({"method": method, "path": path, "ok": False, "error": str(exc)[:180]})
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        self._step_actions.append(f"http_test({'PASS' if all_ok else 'FAIL'}, {len(results)} req)")
        res = {"ok": all_ok, "port": port, "results": results}
        self.last_test_result = res
        return res

    def _quick_analyze(self) -> Dict[str, Any]:
        b_telem = self.studio.get_browser_telemetry() if self.studio else {"errors": [], "stats": {}}
        an = analyze_workspace(
            workspace_dir=self.workspace_dir,
            blueprint=self.blueprint,
            browser_telemetry=b_telem,
            archetype=self.archetype,
            test_results=self.last_test_result,
        )
        self.last_analysis = an
        if self.studio is not None:
            self.studio.update_quality(an)
        return an

    def browser_check(self, capture_screenshot: bool = False) -> Dict[str, Any]:
        """Inspect live browser telemetry from Studio OR run fast Headless Chrome CDP probe."""
        if self.studio is not None:
            live = self.studio.get_browser_telemetry()
            if live.get("fresh") and not capture_screenshot:
                self._step_actions.append(f"browser_check(live, {len(live.get('errors') or [])} err)")
                return {"ok": len(live.get("errors") or []) == 0, "source": "studio_live", **live}
            if self.enable_headless:
                shot_p = (
                    self.workspace_dir / ".hypergoal" / "screenshots" / f"iter_{self.current_iteration:02d}.png"
                    if capture_screenshot else None
                )
                probe = run_headless_browser_probe(f"{self.studio.url}/preview/", screenshot_path=shot_p)
                if probe.get("available"):
                    self.studio.record_preview_telemetry({
                        "errors": probe.get("errors") or [],
                        **(probe.get("stats") or {}),
                    })
                    self._step_actions.append(f"browser_check(headless {probe.get('ms', 0):.0f}ms, {'OK' if probe['ok'] else 'ERR'})")
                    return {"source": "headless_chrome", **probe}
            return {"ok": len(live.get("errors") or []) == 0, "source": "studio_cached", **live}
        return {"ok": True, "source": "none", "errors": [], "stats": {}}

    def run_project_tests(self) -> Optional[Dict[str, Any]]:
        """Auto-discover and run Python unittest suite OR native C/C++/Rust/Swift compile checks if present."""
        files = self.ls()
        paths = [f["path"] for f in files]

        # 1. Python unittest suite
        import shlex as _shlex
        test_files = [p for p in paths if p.endswith(".py") and (Path(p).name.startswith("test_") or "tests" in Path(p).parts)]
        if test_files:
            r = self.run(f"{_shlex.quote(sys.executable)} -m unittest discover -s . -p 'test_*.py' -v", timeout=20)
            summary = (r.get("stderr") or r.get("stdout") or "").splitlines()[-3:]
            res = {"ok": bool(r["ok"]), "kind": "unittest", "test_files": len(test_files), "summary": " | ".join(summary)[:220], "stderr": r.get("stderr", "")[:500]}
            self.last_test_result = res
            return res

        # 2. Native Rust / C / C++ / Swift compile check
        if "Cargo.toml" in paths and shutil.which("cargo"):
            r = self.run("cargo test --quiet", timeout=35)
            res = {"ok": bool(r["ok"]), "kind": "cargo", "summary": (r.get("stdout") or r.get("stderr") or "")[-220:], "stderr": r.get("stderr", "")[:500]}
            self.last_test_result = res
            return res
        if "Makefile" in paths and any(p.endswith((".c", ".cpp", ".cc", ".mm")) for p in paths):
            r = self.run("make", timeout=25)
            res = {"ok": bool(r["ok"]), "kind": "make", "summary": (r.get("stdout") or r.get("stderr") or "")[-220:], "stderr": r.get("stderr", "")[:500]}
            self.last_test_result = res
            return res
        return None

    def verify(self, run_browser: bool = False) -> Dict[str, Any]:
        """Full multi-layer verification: syntax (JS/ESM/CSS/HTML/JSON/SVG/PY), cross-file contracts,
        local assets, tests, browser runtime, and Quantitative Quality Score (0-100)."""
        # Skip static /preview/ browser check for fullstack_py apps (their /api/* calls 404 on static preview!)
        if run_browser and self.archetype != "fullstack_py" and any(f["path"].endswith((".html", ".htm")) for f in self.ls()):
            self.browser_check(capture_screenshot=False)
        self.run_project_tests()
        an = self._quick_analyze()
        compact = {
            "ok": an["ok"],
            "quality_score": an["quality_score"],
            "score_breakdown": an["score_breakdown"],
            "files_count": an["files_count"],
            "total_lines": an["total_lines"],
            "hard_errors": an["hard_errors"][:12],
            "missing_planned_files": an["missing_planned_files"][:8],
            "stub_files": an["stub_files"][:6],
            "stubs": an["stubs"][:6],
            "contract_warnings": an["contract_warnings"][:6],
            "browser_stats": an["browser_stats"],
            "browser_warnings": an["browser_warnings"],
            "test_result": self.last_test_result,
        }
        self._step_actions.append(f"verify({'PASS' if an['ok'] else 'FAIL'} {an['quality_score']}/100)")
        return compact

    def check_web(self, path: str = "index.html") -> Dict[str, Any]:
        return self.verify(run_browser=True)

    def check_python(self) -> Dict[str, Any]:
        return self.verify(run_browser=False)

    def snapshot(self, label: str = "manual") -> Dict[str, Any]:
        an = self._quick_analyze()
        rec = self.snapshots.create(
            label=label,
            iteration=self.current_iteration,
            phase="build",
            quality_score=an["quality_score"],
            ok=an["ok"],
            error_count=len(an["hard_errors"]),
        )
        if self.studio is not None:
            best = self.snapshots.best_green_snapshot()
            self.studio.update_snapshots(self.snapshots.list_snapshots(), best["id"] if best else "")
        self._step_actions.append(f"snapshot({rec['id']})")
        return rec

    def rollback(self, snap_id: str) -> Dict[str, Any]:
        res = self.snapshots.rollback(snap_id)
        if res.get("ok"):
            self._dirty_files = True
            self._quick_analyze()
            if self.studio is not None:
                self.studio.notify_files_changed(reload_preview=True)
                self.studio.push_card("action", f"⏪ Rollback para {snap_id}", f"Restaurados {res['restored_files']} arquivo(s) (Score {res['quality_score']}/100)")
        self._step_actions.append(f"rollback({snap_id})")
        return res

    def diff(self, snap_id: str) -> str:
        self._step_actions.append(f"diff({snap_id})")
        return self.snapshots.diff_with_workspace(snap_id, max_lines=120)

    def save_note(self, key: str, value: str) -> Dict[str, Any]:
        k = str(key or "").strip()[:50]
        v = str(value or "").strip()[:240]
        if k:
            self.blackboard[k] = v
            if self.studio is not None:
                self.studio.update_blueprint(self.blueprint, self.blackboard)
        self._step_actions.append(f"save_note({k})")
        return {"ok": True, "notes_count": len(self.blackboard)}

    def get_notes(self) -> Dict[str, str]:
        return dict(self.blackboard)

    def book_search(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """Instant <2 ms search in HyperScholar verified Knowledge Book (if available)."""
        try:
            from hyper_neutrino.knowledge_book import KnowledgeBook, DEFAULT_BOOK_DIR
            if not (DEFAULT_BOOK_DIR / "book.json").exists():
                return {"found": 0, "facts": []}
            bk = KnowledgeBook()
            hits = bk.search(str(query), top_k=max(1, min(int(top_k), 5)), min_score=0.5, require_precision=False)
            self._step_actions.append(f"book_search({len(hits)} hits)")
            return {
                "found": len(hits),
                "facts": [{"title": f.title, "rule": f.operational_rule[:220], "claim": f.claim[:200]} for _sc, f in hits],
            }
        except Exception as exc:
            return {"found": 0, "error": str(exc)[:120]}

    def web_search(self, query: str, n: int = 3) -> Dict[str, Any]:
        if not self.allow_web:
            return {"ok": False, "note": "Web search disabled (start with --allow-web to enable live docs lookup)"}
        try:
            q = urllib.parse.quote_plus(str(query))
            url = f"https://en.wikipedia.org/w/api.php?action=opensearch&search={q}&limit={min(5, int(n))}&format=json"
            req = urllib.request.Request(url, headers={"User-Agent": "HyperGoal-M1/2.0"})
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            titles = data[1] if len(data) > 1 else []
            descs = data[2] if len(data) > 2 else []
            urls = data[3] if len(data) > 3 else []
            self._step_actions.append(f"web_search({len(titles)})")
            return {"ok": True, "results": [{"title": t, "desc": d[:140], "url": u} for t, d, u in zip(titles, descs, urls)]}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:160]}

    def set_plan(self, steps: List[Any]) -> Dict[str, Any]:
        self.plan = []
        for idx, s in enumerate(steps[:10], 1):
            if isinstance(s, dict):
                self.plan.append({
                    "id": idx,
                    "title": str(s.get("title") or "").strip()[:100],
                    "files": list(s.get("files") or []),
                    "dod": str(s.get("dod") or "")[:140],
                    "status": str(s.get("status") or ("in_progress" if idx == 1 else "pending")),
                    "note": str(s.get("note") or "")[:90],
                })
            else:
                self.plan.append({
                    "id": idx,
                    "title": str(s).strip()[:100],
                    "files": [],
                    "dod": "",
                    "status": "in_progress" if idx == 1 else "pending",
                    "note": "",
                })
        if self.studio is not None:
            self.studio.update_plan(self.plan)
        self._step_actions.append(f"set_plan({len(self.plan)})")
        return {"ok": True, "steps": len(self.plan)}

    def mark_step(self, idx_1based: int, status: str = "done", note: str = "") -> Dict[str, Any]:
        i = int(idx_1based) - 1
        if 0 <= i < len(self.plan):
            if status in ("pending", "in_progress", "done", "failed"):
                self.plan[i]["status"] = status
            if note:
                self.plan[i]["note"] = str(note)[:100]
            if status == "done" and i + 1 < len(self.plan) and self.plan[i + 1]["status"] == "pending":
                self.plan[i + 1]["status"] = "in_progress"
            if self.studio is not None:
                self.studio.update_plan(self.plan)
            self._step_actions.append(f"mark_step({idx_1based}={status})")
            return {"ok": True, "step": self.plan[i]}
        return {"ok": False, "error": f"Step index {idx_1based} out of range (1..{len(self.plan)})"}

    def finish(self, summary: str = "") -> Dict[str, Any]:
        """Hard Multi-Layer Completion Gate: blocks finish() on ANY error, contract mismatch, or unfinished blueprint."""
        files = self.ls()
        if not files:
            return {"ok": False, "blocked": True, "reason": "Workspace is empty — create the project files first!"}

        has_web = any(f["path"].endswith((".html", ".htm")) for f in files)
        chk = self.verify(run_browser=has_web)
        if not chk.get("ok"):
            return {
                "ok": False,
                "blocked": True,
                "reason": "Verification FAILED — fix every hard error before calling finish()!",
                "diagnostics": chk,
            }

        # Enforce Blueprint completeness (smart guard: always block stubs or empty builds;
        # warn once on missing manifest files so intentionally merged modules never trap the loop!)
        near_limit = self.current_iteration >= max(1, self.max_iters - 1)
        if not near_limit:
            missing = chk.get("missing_planned_files") or []
            stubs = chk.get("stub_files") or []
            if stubs:
                return {
                    "ok": False,
                    "blocked": True,
                    "reason": f"Unfinished stub files detected: {stubs}. Implement them completely!",
                    "quality_score": chk["quality_score"],
                }
            if missing and (chk.get("files_count", 0) < 2 or not self._manifest_warned_once):
                self._manifest_warned_once = True
                return {
                    "ok": False,
                    "blocked": True,
                    "reason": (
                        f"Planned blueprint files still missing: {missing}. Create them for full modularity "
                        "(or if intentionally consolidated into existing files, confirm and call finish() again)."
                    ),
                    "quality_score": chk["quality_score"],
                }

        self.finished = True
        self.finish_summary = str(summary or "Projeto construído, verificado e polido!").strip()
        for s in self.plan:
            s["status"] = "done"
        if self.studio is not None:
            self.studio.update_plan(self.plan)
        self._step_actions.append(f"finish(VERIFIED ✅ {chk['quality_score']}/100)")
        return {"ok": True, "finished": True, "quality_score": chk["quality_score"], "verification": chk}

    @staticmethod
    def _resolve_tool_path(args: Dict[str, Any]) -> str:
        """Extract target file path tolerating alias keys (file/filepath/filename) or nested edits[0].path."""
        if not isinstance(args, dict):
            return ""
        for k in ("path", "file", "filepath", "filename", "file_path", "target_file"):
            v = str(args.get(k) or "").strip()
            if v:
                return v
        inner = args.get("args")
        if isinstance(inner, dict):
            for k in ("path", "file", "filepath", "filename", "file_path"):
                v = str(inner.get(k) or "").strip()
                if v:
                    return v
        edits = args.get("edits")
        if isinstance(edits, list):
            for it in edits:
                if isinstance(it, dict):
                    for k in ("path", "file", "filepath", "filename"):
                        v = str(it.get(k) or "").strip()
                        if v:
                            return v
        return ""

    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> WorkspaceExecResult:
        """Unified dispatcher for native `write_file`, `edit_file`, and CodeAct `workspace`."""
        self._step_counter += 1
        self._step_actions = []
        self._dirty_files = False
        t0 = time.perf_counter()
        val: Any = None
        out_txt = ""
        err: Optional[str] = None

        try:
            if isinstance(args, dict) and args.get("_malformed_json"):
                raise ValueError(
                    f"MalformedToolJSON in {tool_name}: JSON was truncated or had invalid escapes. "
                    "Use smaller modular edits/writes and valid JSON escaping."
                )
            if tool_name == "write_file":
                path = self._resolve_tool_path(args)
                content = args.get("content")
                if content is None and isinstance(args.get("args"), dict):
                    content = args["args"].get("content")
                if content is None:
                    raise ValueError("write_file requires 'content'")
                mode = str(args.get("mode") or "overwrite")
                val = self.write(path, str(content), mode=mode)
                if not val.get("ok"):
                    err = val.get("syntax_error")
            elif tool_name == "edit_file":
                path = self._resolve_tool_path(args)
                raw_new = args.get("new") if "new" in args else args.get("replacement", "")
                val = self.edit(
                    path=path,
                    old=str(args.get("old") or args.get("target") or ""),
                    new="" if raw_new is None else str(raw_new),
                    start_line=int(args.get("start_line") or 0),
                    end_line=int(args.get("end_line") or 0),
                    edits=args.get("edits") if isinstance(args.get("edits"), list) else None,
                )
                if not val.get("ok"):
                    err = val.get("syntax_error")
            elif tool_name == "workspace":
                code = str(args.get("code") or args.get("raw") or args.get("command") or "").strip()
                res = self._exec_workspace_python(code)
                res.step = self._step_counter
                return res
            else:
                raise ValueError(f"Unknown tool {tool_name!r}. Valid tools: write_file, edit_file, workspace.")
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"

        if self._dirty_files and self.studio is not None:
            self.studio.notify_files_changed(reload_preview=True)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        val_txt = self._format_val(val)
        return WorkspaceExecResult(
            ok=err is None,
            step=self._step_counter,
            ms=round(dt_ms, 1),
            tool=tool_name,
            out=out_txt,
            val=val_txt,
            err=err,
            actions=list(self._step_actions),
        )

    @staticmethod
    def _format_val(val: Any, cap: int = 1800) -> str:
        if val is None:
            return ""
        if isinstance(val, (dict, list)):
            try:
                s = json.dumps(val, ensure_ascii=False, separators=(",", ":"), default=str)
            except Exception:
                s = repr(val)
        else:
            s = str(val)
        return s if len(s) <= cap else s[:cap] + f"...(+{len(s) - cap}c)"

    @staticmethod
    def _translate_shell_shorthand(code: str) -> str:
        """Auto-translate accidental shell-style 1-liners (e.g. `read js/entities.js`, `ls`) into Python workspace calls."""
        lines = [ln.strip() for ln in code.splitlines() if ln.strip()]
        if not lines or len(lines) > 4:
            return code
        out: List[str] = []
        for ln in lines:
            if ln in ("ls", "ls -la", "ls -l"):
                out.append("ls()")
            elif ln in ("verify", "check"):
                out.append("verify()")
            elif re.match(r"^(?:read|cat)\s+([^\s'\"()]+)$", ln):
                p = re.match(r"^(?:read|cat)\s+([^\s'\"()]+)$", ln).group(1)
                out.append(f"read({p!r})")
            elif re.match(r"^(?:read|cat)\s+([^\s'\"()]+)\s+(\d+)\s+(\d+)$", ln):
                m = re.match(r"^(?:read|cat)\s+([^\s'\"()]+)\s+(\d+)\s+(\d+)$", ln)
                out.append(f"read({m.group(1)!r}, {int(m.group(2))}, {int(m.group(3))})")
            else:
                return code
        return "\n".join(out)

    def _exec_workspace_python(self, code: str) -> WorkspaceExecResult:
        buf = io.StringIO()
        old_out = sys.stdout
        t0 = time.perf_counter()
        val = None
        err = None

        preloaded = {
            "ls": self.ls, "repo_map": self.repo_map, "read": self.read, "read_symbol": self.read_symbol,
            "write": self.write, "write_file": self.write, "edit": self.edit, "edit_file": self.edit,
            "append": self.append, "rm": self.rm, "mv": self.mv, "mkdir": self.mkdir,
            "create_dir": self.mkdir, "makedirs": self.mkdir, "grep": self.grep,
            "run": self.run, "http_test": self.http_test, "verify": self.verify,
            "check_web": self.check_web, "check_python": self.check_python, "browser_check": self.browser_check,
            "snapshot": self.snapshot, "rollback": self.rollback, "diff": self.diff,
            "save_note": self.save_note, "get_notes": self.get_notes,
            "book_search": self.book_search, "web_search": self.web_search,
            "set_plan": self.set_plan, "mark_step": self.mark_step, "finish": self.finish,
        }
        safe_builtins = {
            k: getattr(builtins, k)
            for k in (
                "abs", "all", "any", "bool", "bytes", "bytearray", "chr", "dict", "enumerate", "filter",
                "float", "format", "frozenset", "int", "isinstance", "len", "list", "map", "max", "min",
                "ord", "pow", "print", "range", "repr", "reversed", "round", "set", "sorted", "str",
                "sum", "tuple", "type", "zip", "Exception", "ValueError", "KeyError", "IndexError",
            )
        }
        allowed_mods = {
            "json", "re", "math", "random", "collections", "itertools", "string", "time",
            "base64", "struct", "zlib", "html", "statistics",
        }
        orig_imp = builtins.__import__

        def _safe_imp(name, globals=None, locals=None, fromlist=(), level=0):
            root = name.split(".", 1)[0]
            if root in preloaded:
                raise ImportError(f"'{name}' is ALREADY a preloaded global — call {root}(...) directly!")
            if root not in allowed_mods:
                raise ImportError(f"Module {name!r} not allowed in workspace sandbox")
            return orig_imp(name, globals, locals, fromlist, level)

        safe_builtins["__import__"] = _safe_imp
        env: Dict[str, Any] = {
            "__builtins__": safe_builtins,
            "json": json, "re": re, "math": math, "random": random, "collections": collections,
            "base64": base64, "struct": struct, "zlib": zlib, "html": _html,
            **preloaded,
        }

        try:
            if not code.strip():
                raise ValueError("Empty workspace code. Call Python functions like read('index.html'), verify(), ls().")
            try:
                tree = ast.parse(code, "<workspace>", "exec")
            except SyntaxError:
                translated = self._translate_shell_shorthand(code)
                tree = ast.parse(translated, "<workspace>", "exec")
            sys.stdout = buf
            expr_vals = []
            for node in tree.body:
                if isinstance(node, ast.Import):
                    rem = []
                    for al in node.names:
                        r = al.name.split(".", 1)[0]
                        if r in preloaded:
                            if al.asname:
                                env[al.asname] = preloaded[r]
                        else:
                            rem.append(al)
                    if rem:
                        imp_node = ast.copy_location(ast.Import(names=rem), node)
                        mod_node = ast.fix_missing_locations(ast.Module(body=[imp_node], type_ignores=[]))
                        exec(compile(mod_node, "<workspace>", "exec"), env)
                elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".", 1)[0] in preloaded:
                    r = (node.module or "").split(".", 1)[0]
                    for al in node.names:
                        env[al.asname or al.name] = preloaded.get(al.name, preloaded[r])
                elif isinstance(node, ast.Expr):
                    ev = eval(compile(ast.Expression(body=node.value), "<workspace>", "eval"), env)
                    if ev is not None:
                        expr_vals.append(ev)
                else:
                    exec(compile(ast.Module(body=[node], type_ignores=[]), "<workspace>", "exec"), env)
            if len(expr_vals) == 1:
                val = expr_vals[0]
            elif len(expr_vals) > 1:
                val = expr_vals
        except Exception as exc:
            tb = traceback.format_exc().strip().splitlines()
            tail = " | ".join(tb[-2:]) if len(tb) >= 2 else str(exc)
            err = f"{type(exc).__name__}: {exc} [{tail[:220]}]"
        finally:
            sys.stdout = old_out

        if self._dirty_files and self.studio is not None:
            self.studio.notify_files_changed(reload_preview=True)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Give read() calls higher budget (4200c) so full CSS/HTML files don't truncate mid-file and trigger re-read loops!
        val_cap = 4200 if any(a.startswith("read(") for a in self._step_actions) else 1800
        return WorkspaceExecResult(
            ok=err is None,
            step=self._step_counter,
            ms=round(dt_ms, 1),
            tool="workspace",
            out=buf.getvalue().strip()[:1200],
            val=self._format_val(val, cap=val_cap),
            err=err,
            actions=list(self._step_actions),
        )


# =============================================================================
# 4. PHASE 0 ARCHITECT & PHASE 4 ADVERSARIAL CRITIC (STRUCTURED JSON PREFILL!)
# =============================================================================

def _run_architect_phase(
    engine: Any,
    goal: str,
    arch_id: str,
    existing_files: List[Dict[str, Any]],
    existing_map: str,
    book_hints: str,
    studio: Optional[GoalStudioServer],
    speed_mode: str,
    effort: str,
    allow_eagle3: bool,
    show_thinking: bool,
) -> Tuple[Dict[str, Any], int]:
    """Phase 0: Generate structured Blueprint JSON in a single focused 48L pass with JSON prefill."""
    arch_spec = ARCHETYPES[arch_id]
    existing_block = (
        f"\nARQUIVOS JÁ EXISTENTES NO WORKSPACE ({len(existing_files)}):\n{existing_map}\n"
        if existing_files else "\nWORKSPACE ATUAL: vazio (projeto novo do zero)."
    )
    book_block = f"\nCONHECIMENTO VERIFICADO DO LIVRO DE FATOS:\n{book_hints}\n" if book_hints else ""

    user_prompt = (
        f"OBJETIVO DO USUÁRIO:\n{goal}\n\n"
        f"ARQUÉTIPO DETECTADO: {arch_id} ({arch_spec['label']})\n"
        f"PADRÃO DE EXCELÊNCIA DO ARQUÉTIPO:\n{arch_spec['standards']}\n"
        f"SUGESTÃO DE MODULARIZAÇÃO: {arch_spec['files_hint']}"
        f"{existing_block}{book_block}\n"
        "Retorne o JSON plano contendo obrigatoriamente TODAS as chaves: "
        "`project_name`, `archetype`, `vision`, `wow_features`, `palette`, `files`, `dom_ids`, `exports`, `milestones`."
    )

    msgs = [
        {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    # When effort=="none", encode_messages() ALREADY ends with <|message_model|><|content_text|>!
    # Append ONLY the raw JSON opener `{"project_name":` so we NEVER emit a duplicate opener!
    prefill = '{"project_name":' if effort == "none" else None
    append_txt = prefill

    engine.reset_cache(clear_snapshots=False)
    think_parts: List[str] = []
    text_parts: List[str] = []
    gen_toks = 0
    in_think = False

    for ch in engine.stream_chat(
        messages=msgs,
        max_tokens=360,
        temperature=0.15,
        top_p=0.95,
        rep_penalty=1.04,
        reasoning_effort=effort,
        allow_eagle3=allow_eagle3,
        allow_suffix=True,
        cancel_event=studio.stop_requested if studio else None,
        append_prompt_text=append_txt,
        seed_parser_text=prefill,
        speed_mode=speed_mode,
    ):
        if ch.done:
            if ch.telemetry is not None:
                gen_toks = int(ch.telemetry.last_gen_tokens)
                if studio:
                    studio.update_meta(tok_s=ch.telemetry.last_decode_tok_s, phys_gb=ch.telemetry.phys_footprint_gb)
            break
        if ch.thinking_delta:
            think_parts.append(ch.thinking_delta)
            if studio:
                studio.push_delta("thinking", ch.thinking_delta)
            if show_thinking:
                if not in_think:
                    sys.stdout.write(f"\n{C_DIM}── 🧠 Arquiteto (Fase 0) ──\n")
                    in_think = True
                sys.stdout.write(ch.thinking_delta)
                sys.stdout.flush()
        if ch.text_delta:
            if in_think:
                sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
                in_think = False
            text_parts.append(ch.text_delta)

    if in_think:
        sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")

    raw_json = "".join(text_parts)
    parsed = _extract_json_object(raw_json, list_key="milestones")
    blueprint = _normalize_blueprint(parsed, goal, arch_id, existing_files)
    return blueprint, gen_toks


def _run_critic_phase(
    engine: Any,
    goal: str,
    blueprint: Dict[str, Any],
    analysis: Dict[str, Any],
    workspace_dir: Path,
    polish_round: int,
    studio: Optional[GoalStudioServer],
    speed_mode: str,
    effort: str,
    allow_eagle3: bool,
    show_thinking: bool,
) -> Tuple[Dict[str, Any], int]:
    """Phase 4: Fresh-context Adversarial Critic identifying top 3-5 concrete high-craft upgrades."""
    rmap = format_repo_map(analysis, max_chars=1800)
    # Sample top key lines of main files so Critic critiques REAL code (kept compact!)
    samples: List[str] = []
    for f in (analysis.get("files") or [])[:4]:
        fp = workspace_dir / f["path"]
        try:
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            head = "\n".join(f"{i:3d}| {ln}" for i, ln in enumerate(lines[:38], 1))
            samples.append(f"=== {f['path']} ({len(lines)}L) ===\n{head}")
        except Exception:
            continue
    sample_blob = "\n\n".join(samples)[:2400]

    arch_spec = ARCHETYPES.get(blueprint.get("archetype", "web_app"), ARCHETYPES["web_app"])
    user_prompt = (
        f"OBJETIVO ORIGINAL:\n{goal}\n\n"
        f"RODADA DE POLIMENTO #{polish_round}\n"
        f"PADRÃO DE EXCELÊNCIA ({blueprint.get('archetype')}): {arch_spec['standards']}\n"
        f"WOW FEATURES PLANEJADAS: {json.dumps(blueprint.get('wow_features') or [], ensure_ascii=False)}\n"
        f"SCORE ATUAL: {analysis.get('quality_score')}/100 ({json.dumps(analysis.get('score_breakdown'))})\n"
        f"TELEMETRIA DO NAVEGADOR: {json.dumps(analysis.get('browser_stats') or {}, ensure_ascii=False)}\n"
        f"AVISOS: {json.dumps((analysis.get('contract_warnings') or [])[:5] + (analysis.get('browser_warnings') or []), ensure_ascii=False)}\n\n"
        f"=== REPO MAP ===\n{rmap}\n\n"
        f"=== AMOSTRA DOS ARQUIVOS PRINCIPAIS ===\n{sample_blob}\n\n"
        "Emita agora seu diagnóstico crítico JSON com 3 a 5 upgrades cirúrgicos de alto impacto."
    )

    msgs = [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    # encode_messages(..., effort='none') already ends with <|message_model|><|content_text|>!
    prefill = '{"verdict":' if effort == "none" else None
    append_txt = prefill

    engine.reset_cache(clear_snapshots=False)
    text_parts: List[str] = []
    gen_toks = 0
    in_think = False

    for ch in engine.stream_chat(
        messages=msgs,
        max_tokens=320,
        temperature=0.2,
        top_p=0.95,
        rep_penalty=1.04,
        reasoning_effort=effort,
        allow_eagle3=allow_eagle3,
        allow_suffix=True,
        cancel_event=studio.stop_requested if studio else None,
        append_prompt_text=append_txt,
        seed_parser_text=prefill,
        speed_mode=speed_mode,
    ):
        if ch.done:
            if ch.telemetry is not None:
                gen_toks = int(ch.telemetry.last_gen_tokens)
                if studio:
                    studio.update_meta(tok_s=ch.telemetry.last_decode_tok_s, phys_gb=ch.telemetry.phys_footprint_gb)
            break
        if ch.thinking_delta:
            if studio:
                studio.push_delta("thinking", ch.thinking_delta)
            if show_thinking:
                if not in_think:
                    sys.stdout.write(f"\n{C_DIM}── 🔎 Crítico Adversarial (Polimento #{polish_round}) ──\n")
                    in_think = True
                sys.stdout.write(ch.thinking_delta)
                sys.stdout.flush()
        if ch.text_delta:
            if in_think:
                sys.stdout.write(f"\n── Fim da Crítica ──{C_RST}\n")
                in_think = False
            text_parts.append(ch.text_delta)

    if in_think:
        sys.stdout.write(f"\n── Fim da Crítica ──{C_RST}\n")

    parsed = _extract_json_object("".join(text_parts), list_key="upgrades") or {}
    upgrades: List[Dict[str, Any]] = []
    for idx_u, u in enumerate(parsed.get("upgrades") or [], 1):
        if isinstance(u, dict) and u.get("instruction"):
            upgrades.append(u)
        elif isinstance(u, str) and u.strip():
            parts = [p.strip() for p in u.split("::")]
            if len(parts) >= 3:
                upgrades.append({"priority": idx_u, "file": parts[0], "title": parts[1], "instruction": " ".join(parts[2:])[:200]})
            elif len(parts) == 2:
                upgrades.append({"priority": idx_u, "file": parts[0], "title": f"Upgrade #{idx_u}", "instruction": parts[1][:200]})
            else:
                upgrades.append({"priority": idx_u, "file": "geral", "title": f"Upgrade #{idx_u}", "instruction": u.strip()[:200]})
    if not upgrades:
        upgrades = [
            {"priority": 1, "file": "css/style.css", "title": "Acabamento visual & responsividade", "instruction": "Aprimore contraste, micro-animações, estados hover/focus e layout responsivo."},
            {"priority": 2, "file": "index.html", "title": "Feedback interativo & edge cases", "instruction": "Verifique todos os controles, adicione atalhos de teclado úteis e feedback visual imediato."},
        ]
    return {"verdict": parsed.get("verdict", "needs_polish"), "strengths": parsed.get("strengths") or [], "upgrades": upgrades[:5]}, gen_toks


# =============================================================================
# 5. SINGLE-ITERATION COGNITIVE LOOP (98% LIVE KV CACHE REUSE + MULTI-TOOL!)
# =============================================================================

_VALID_TOOLS = frozenset({"write_file", "edit_file", "workspace"})


def _extract_leaked_tool_call(text: str, step_idx: int) -> Optional[Dict[str, Any]]:
    """Recover a leaked JSON tool call for write_file / edit_file / workspace."""
    s = str(text or "")
    idx = s.find('{"name"')
    if idx == -1:
        idx = s.find('{ "name"')
    if idx == -1:
        return None
    try:
        raw_obj, _ = json.JSONDecoder().raw_decode(s[idx:])
        if isinstance(raw_obj, dict) and raw_obj.get("name") in _VALID_TOOLS:
            name = raw_obj["name"]
            args = raw_obj.get("args") if "args" in raw_obj else raw_obj.get("arguments", {})
            return {
                "id": f"t_fb_{step_idx}",
                "type": "function",
                "function": {"name": name, "arguments": args if isinstance(args, dict) else {}},
            }
    except Exception:
        pass
    return None


def _detect_truncated_write(full_text: str) -> Optional[str]:
    """Detect if a huge write_file tool call was clipped at max_tokens so we can guide recovery cleanly."""
    if '"write_file"' in full_text and '"content"' in full_text:
        m = re.search(r'"path"\s*:\s*"([^"]+)"', full_text)
        return m.group(1) if m else "file"
    return None


def _run_iteration_loop(
    engine: Any,
    messages: List[Dict[str, Any]],
    toolbox: WorkspaceToolbox,
    studio: Optional[GoalStudioServer],
    max_tokens: int,
    max_steps: int,
    temperature: float,
    effort: str,
    allow_eagle3: bool,
    speed_mode: str,
    show_thinking: bool,
    total_tokens_base: int = 0,
) -> Tuple[str, Any, int, List[float]]:
    work_msgs = [dict(m) for m in messages]
    total_gen = 0
    last_telem = None
    final_text_parts: List[str] = []
    decode_speeds: List[float] = []
    _LEAK_PREFIXES = ('{"name":', '{ "name":', '{"name" :')

    for step_idx in range(1, max_steps + 1):
        if studio and studio.stop_requested.is_set():
            break
        remaining = max_tokens - total_gen
        if remaining < 160:
            break

        must_synth = bool(toolbox.finished) or (remaining < 220)
        synth_opener = "<|message_model|><|content_text|>" if must_synth else None
        allow_tools = not must_synth

        step_think: List[str] = []
        step_text: List[str] = []
        step_tcs: List[Dict[str, Any]] = []
        in_think = False
        held: List[str] = []
        emitted_text = False
        tool_stream_buf: List[str] = []
        stream_tool_name = ""
        stream_file_path = ""
        stream_announced = False
        stream_last_emit = 0.0
        stream_t0 = time.perf_counter()
        sys.stdout.write(f"{C_DIM}  ⏳ Passo {step_idx} ({effort}) gerando...{C_RST}\r")
        sys.stdout.flush()

        for ch in engine.stream_chat(
            messages=work_msgs,
            max_tokens=remaining,
            temperature=temperature,
            top_p=0.95,
            rep_penalty=1.02 if temperature > 1e-5 else 1.0,
            reasoning_effort=effort,
            allow_eagle3=allow_eagle3,
            allow_suffix=True,
            cancel_event=studio.stop_requested if studio else None,
            tools=GOAL_TOOL_SPEC,
            append_prompt_text=synth_opener,
            speed_mode=speed_mode,
            emit_tool_deltas=True,
        ):
            if ch.done:
                last_telem = ch.telemetry
                if last_telem is not None:
                    total_gen += int(getattr(last_telem, "last_gen_tokens", 0))
                    if last_telem.last_decode_tok_s > 0:
                        decode_speeds.append(float(last_telem.last_decode_tok_s))
                    hit_pct = 100.0 * last_telem.last_cached_tokens / max(1, last_telem.last_active_prompt_tokens)
                    if studio:
                        studio.update_meta(
                            tok_s=last_telem.last_decode_tok_s,
                            kv_hit_pct=hit_pct,
                            phys_gb=last_telem.phys_footprint_gb,
                            total_tokens=total_tokens_base + total_gen,
                        )
                break
            if ch.thinking_delta:
                step_think.append(ch.thinking_delta)
                if studio:
                    studio.push_delta("thinking", ch.thinking_delta)
                if show_thinking:
                    if not in_think:
                        sys.stdout.write(f"\n{C_DIM}── 🧠 Pensamento (Passo {step_idx} · {effort}) ──\n")
                        in_think = True
                    sys.stdout.write(ch.thinking_delta)
                    sys.stdout.flush()
            if ch.text_delta:
                step_text.append(ch.text_delta)
                if not allow_tools or emitted_text:
                    if in_think:
                        sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
                        in_think = False
                    if studio:
                        studio.push_delta("text", ch.text_delta)
                    sys.stdout.write(ch.text_delta)
                    sys.stdout.flush()
                else:
                    held.append(ch.text_delta)
                    jl = "".join(held).lstrip()
                    possible_leak = (not jl) or any(p.startswith(jl) or jl.startswith(p) for p in _LEAK_PREFIXES)
                    if not possible_leak:
                        emitted_text = True
                        chunk = "".join(held)
                        held.clear()
                        if in_think:
                            sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
                            in_think = False
                        if studio:
                            studio.push_delta("text", chunk)
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
            if ch.tool_delta and allow_tools:
                td = ch.tool_delta
                if td.startswith("\x00TOOL:") and td.endswith("\x00"):
                    stream_tool_name = td[6:-1].strip()
                    tool_stream_buf.clear()
                    stream_file_path = ""
                    stream_announced = False
                    stream_t0 = time.perf_counter()
                else:
                    tool_stream_buf.append(td)
                    now_s = time.perf_counter()
                    if not stream_file_path or (now_s - stream_last_emit) >= 0.35:
                        joined_tb = "".join(tool_stream_buf)
                        if not stream_tool_name:
                            mn = re.search(r'"name"\s*:\s*"([^"]+)"', joined_tb)
                            if mn:
                                stream_tool_name = mn.group(1)
                        if not stream_file_path:
                            mp = re.search(r'"path"\s*:\s*"([^"]+)"', joined_tb)
                            if mp:
                                stream_file_path = mp.group(1)
                        if stream_file_path and stream_tool_name in ("write_file", "edit_file", ""):
                            if in_think:
                                sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
                                in_think = False
                            # Estimate live lines & bytes inside the streamed JSON content/new field!
                            mc = re.search(r'"(?:content|new)"\s*:\s*"', joined_tb)
                            raw_body = joined_tb[mc.end():] if mc else ""
                            est_lines = raw_body.count("\\n") + raw_body.count("\n") + (1 if raw_body else 0)
                            est_bytes = len(raw_body)
                            elapsed = max(0.1, now_s - stream_t0)
                            if not stream_announced:
                                verb = "Editando" if stream_tool_name == "edit_file" else "Criando"
                                sys.stdout.write(f"\n{C_MAGENTA}  ✍️  {verb} arquivo ao vivo: {C_BOLD}{stream_file_path}{C_RST}\n")
                                stream_announced = True
                            sys.stdout.write(
                                f"\r{C_DIM}     ↳ {stream_file_path} · ~{est_lines} linhas · {est_bytes / 1024:.1f} KB ({elapsed:.0f}s)...{C_RST}   "
                            )
                            sys.stdout.flush()
                            if studio:
                                tail_raw = raw_body[-900:].replace("\\n", "\n").replace('\\"', '"').replace("\\t", "  ")
                                studio.update_writing({
                                    "active": True,
                                    "tool": stream_tool_name or "write_file",
                                    "path": stream_file_path,
                                    "lines": est_lines,
                                    "bytes": est_bytes,
                                    "preview": tail_raw,
                                })
                            stream_last_emit = now_s
            if ch.tool_call and allow_tools:
                if stream_announced:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    stream_announced = False
                if studio:
                    studio.update_writing(None)
                step_tcs.append(ch.tool_call)

        if in_think:
            sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
            in_think = False
        if stream_announced:
            sys.stdout.write("\n")
            sys.stdout.flush()
        if studio:
            studio.update_writing(None)

        full_think = "".join(step_think)
        full_text = "".join(step_text)

        if not step_tcs and allow_tools:
            leaked_tc = _extract_leaked_tool_call(full_text, step_idx)
            if leaked_tc is not None:
                step_tcs.append(leaked_tc)
                full_text = ""
                held.clear()

        if held and not step_tcs:
            chunk = "".join(held)
            held.clear()
            trunc_path = _detect_truncated_write(chunk)
            if trunc_path:
                msg_t = f"⚠️ write_file({trunc_path}) excedeu o limite de tokens deste passo — continuando em arquivo modular menor na próxima iteração."
                print(f"\n{C_YELLOW}  {msg_t}{C_RST}")
                if studio:
                    studio.push_card("err", "⚠️ Limite de Tokens no Arquivo", msg_t)
                final_text_parts.append(msg_t)
                break
            if studio:
                studio.push_delta("text", chunk)
            sys.stdout.write(chunk)
            sys.stdout.flush()

        if last_telem is not None:
            hit = 100.0 * last_telem.last_cached_tokens / max(1, last_telem.last_active_prompt_tokens)
            mode_tag = getattr(last_telem, "speed_mode", speed_mode)
            print(
                f"\n{C_DIM}  [Passo {step_idx} · {mode_tag}/{effort} · KV {hit:.0f}% ({last_telem.last_prefill_path}) · "
                f"TTFT {last_telem.last_ttft_ms:.0f}ms · dec {last_telem.last_decode_tok_s:.1f} tok/s "
                f"({last_telem.last_gen_tokens} tok) · Phys {last_telem.phys_footprint_gb:.2f}GB]{C_RST}"
            )

        if not step_tcs or must_synth:
            final_text_parts.append(full_text)
            break

        canon_tcs = []
        exec_items = []
        for idx, tc in enumerate(step_tcs):
            tc_id = tc.get("id") or f"t_{step_idx}_{idx}"
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "workspace")
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except Exception:
                    parsed_args = {"code": raw_args}
            elif isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
            else:
                parsed_args = {"code": str(raw_args)}
            canon_tcs.append({"id": tc_id, "type": "function", "function": {"name": fn_name, "arguments": parsed_args}})
            exec_items.append((tc_id, fn_name, parsed_args))

        asst_turn: Dict[str, Any] = {"role": "assistant", "content": full_text or "", "tool_calls": canon_tcs}
        if full_think:
            asst_turn["reasoning_content"] = full_think
        work_msgs.append(asst_turn)

        for tc_id, fn_name, parsed_args in exec_items:
            if fn_name == "write_file":
                p_lbl = toolbox._resolve_tool_path(parsed_args) or "?"
                c_txt = str(parsed_args.get("content") or "")
                n_ln = c_txt.count("\n") + (1 if c_txt else 0)
                hdr = f"📝 write_file({p_lbl}, {n_ln} linhas)"
                card_body = "\n".join(c_txt.splitlines()[:14]) + (f"\n... (+{max(0, n_ln - 14)} linhas)" if n_ln > 14 else "")
            elif fn_name == "edit_file":
                p_lbl = toolbox._resolve_tool_path(parsed_args) or "?"
                hdr = f"✂️ edit_file({p_lbl})"
                card_body = json.dumps({k: (str(v)[:240] if isinstance(v, str) else v) for k, v in parsed_args.items() if k != "path"}, ensure_ascii=False, indent=2)[:900]
            else:
                code = str(parsed_args.get("code") or parsed_args.get("raw") or "").strip()
                hdr = f"🛠️ workspace(Passo {step_idx})"
                card_body = "\n".join(code.splitlines()[:12])

            print(f"{C_CYAN}{hdr}{C_RST}")
            if studio:
                studio.push_card("action", hdr, card_body[:1200])

            wres = toolbox.execute_tool(fn_name, parsed_args)
            obs = wres.to_model_text()
            col = C_GREEN if wres.ok else C_RED
            print(f"{col}{obs}{C_RST}")
            if studio:
                studio.push_card("ok" if wres.ok else "err", f"{'✅' if wres.ok else '❌'} {fn_name} ({wres.ms:.0f}ms)", obs)

            if toolbox.finished:
                obs += "\n[DONE: Write a brief 2-line summary of what was completed and verified.]"
            work_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": obs})

    return "".join(final_text_parts).strip(), last_telem, total_gen, decode_speeds


# =============================================================================
# 6. HIGH-SIGNAL COMPACT BRIEFING BUILDER & MILESTONE AUTO-TRACKING
# =============================================================================

def _auto_sync_milestones(toolbox: WorkspaceToolbox, analysis: Dict[str, Any]) -> None:
    """Automatically advance milestones whose planned target files are all present, non-stub, and error-free."""
    if not toolbox.plan:
        return
    file_map = {f["path"]: f for f in (analysis.get("files") or [])}
    err_files = {
        str(e.get("file", "")).split(":inline#", 1)[0]
        for bucket in ("js_errors", "css_errors", "py_errors", "json_errors", "svg_errors")
        for e in (analysis.get(bucket) or [])
        if e.get("file")
    }
    changed = False
    for idx, step in enumerate(toolbox.plan):
        if step.get("status") == "done":
            continue
        req_files = [str(x).lstrip("./") for x in (step.get("files") or []) if str(x).strip()]
        if req_files and all(
            rf in file_map and rf not in err_files and file_map[rf]["lines"] >= 8
            for rf in req_files
        ):
            step["status"] = "done"
            step["note"] = step.get("note") or f"{len(req_files)} arq prontos"
            if idx + 1 < len(toolbox.plan) and toolbox.plan[idx + 1]["status"] == "pending":
                toolbox.plan[idx + 1]["status"] = "in_progress"
            changed = True
    if changed and toolbox.studio is not None:
        toolbox.studio.update_plan(toolbox.plan)


def _active_milestone(plan: List[Dict[str, Any]]) -> Tuple[int, Optional[Dict[str, Any]]]:
    for idx, s in enumerate(plan, 1):
        if s.get("status") == "in_progress":
            return idx, s
    for idx, s in enumerate(plan, 1):
        if s.get("status") != "done":
            s["status"] = "in_progress"
            return idx, s
    return len(plan), (plan[-1] if plan else None)


def _build_iteration_briefing(
    goal: str,
    toolbox: WorkspaceToolbox,
    analysis: Dict[str, Any],
    iteration: int,
    max_iters: int,
    history_notes: List[str],
    human_steers: List[str],
    phase: str,
    critic_upgrades: Optional[List[Dict[str, Any]]] = None,
    stall_hint: str = "",
    compact_for_turbo: bool = False,
) -> str:
    """Ultra-dense, high-signal iteration briefing (~450-1000 tokens; compact mode keeps prompt <=1536 tok for 36L Ultra!)."""
    bp = toolbox.blueprint or {}
    rmap = format_repo_map(analysis, max_chars=1100 if compact_for_turbo else 1800)
    ms_idx, cur_ms = _active_milestone(toolbox.plan)

    plan_lines = "\n".join(
        f"  {i}. [{s['status']}] {s['title']}"
        + (f" (arquivos: {', '.join(s['files'])})" if s.get("files") else "")
        + (f" — {s['note']}" if s.get("note") else "")
        for i, s in enumerate(toolbox.plan, 1)
    ) or "  (sem marcos)"

    contracts = bp.get("contracts") or {}
    ds = bp.get("design_system") or {}
    contract_parts: List[str] = []
    if ds.get("palette"):
        contract_parts.append("Paleta: " + ", ".join(str(c) for c in ds["palette"][:6]))
    if contracts.get("dom_ids"):
        contract_parts.append("DOM IDs: " + ", ".join("#" + str(x).lstrip("#") for x in contracts["dom_ids"][:18]))
    if contracts.get("exports"):
        contract_parts.append("Exports: " + ", ".join(str(x) for x in contracts["exports"][:12]))
    if bp.get("wow_features"):
        contract_parts.append("Wow Features: " + " | ".join(bp["wow_features"][:4]))
    contract_block = "\n".join("  " + c for c in contract_parts)

    # Exact diagnostics + +-8 line code snippets around errors so Step 1 fixes them immediately!
    hard_errs = analysis.get("hard_errors") or []
    missing_pf = analysis.get("missing_planned_files") or []
    diag_lines: List[str] = []
    diag_lines.append(
        f"Quality Score: {analysis.get('quality_score', 0)}/100 "
        f"(Corr {analysis['score_breakdown']['correctness']}/40 · Cont {analysis['score_breakdown']['contracts']}/20 · "
        f"Comp {analysis['score_breakdown']['completeness']}/20 · Craft {analysis['score_breakdown']['craftsmanship']}/20)"
    )
    if hard_errs:
        diag_lines.append("ERROS CRÍTICOS (CORRIJA AGORA!):")
        for e in hard_errs[:10]:
            diag_lines.append("  ❌ " + e)
    if missing_pf:
        diag_lines.append("Arquivos planejados ainda ausentes: " + ", ".join(missing_pf[:8]))
    if analysis.get("stub_files"):
        diag_lines.append("Stubs a completar: " + ", ".join(analysis["stub_files"][:5]))
    if analysis.get("browser_warnings"):
        diag_lines.append("Avisos do Preview: " + " | ".join(analysis["browser_warnings"][:4]))

    err_snippets = extract_error_code_snippets(toolbox.workspace_dir, analysis, radius=8, max_snippets=2)
    err_snip_block = f"\n=== TRECHOS EXATOS DOS ERROS ===\n{err_snippets}\n" if err_snippets else ""

    bb_block = ""
    if toolbox.blackboard:
        bb_block = "\n=== BLACKBOARD ===\n" + "\n".join(f"  - {k}: {v}" for k, v in list(toolbox.blackboard.items())[-6:]) + "\n"

    steer_block = ""
    if human_steers:
        steer_block = "\n=== 👤 INSTRUÇÃO AO VIVO DO USUÁRIO (PRIORIDADE ABSOLUTA!) ===\n" + "\n".join(f"  -> {m}" for m in human_steers) + "\n"

    stall_block = f"\n=== ⚠️ ALERTA DE REPETIÇÃO ===\n{stall_hint}\n" if stall_hint else ""

    if phase == "polish" and critic_upgrades:
        up_lines = "\n".join(
            f"  {u.get('priority', i)}. [{u.get('file', 'geral')}] {u.get('title', '')}: {u.get('instruction', '')}"
            for i, u in enumerate(critic_upgrades, 1)
        )
        mission = (
            "=== ✨ FASE DE POLIMENTO CIRÚRGICO (UPGRADES DO CRÍTICO) ===\n"
            f"{up_lines}\n"
            "Aplique estes upgrades usando `edit_file` (ou `write_file` se criar módulo novo), rode `workspace(\"verify()\")` "
            "para confirmar 0 erros e Score alto, e finalize com `workspace(\"finish('resumo das melhorias')\")`!"
        )
    elif hard_errs:
        mission = (
            f"=== 🔧 FASE DE AUTO-CORREÇÃO (ITER #{iteration}/{max_iters}) ===\n"
            "Corrija TODOS os erros críticos acima via `edit_file` (use `start_line`/`end_line` se preciso), "
            "depois execute `workspace(\"verify()\")` para validar!"
        )
    else:
        ms_desc = f"Marco #{ms_idx}: {cur_ms['title']} (DoD: {cur_ms.get('dod', '')})" if cur_ms else "Concluir e verificar projeto"
        target_f = f" Arquivos foco: {', '.join(cur_ms['files'])}." if (cur_ms and cur_ms.get("files")) else ""
        first_target = (cur_ms["files"][0] if (cur_ms and cur_ms.get("files")) else "index.html")
        empty_cue = (
            f" Pasta vazia — NÃO chame ls()/read()/mkdir()! Chame write_file(path={first_target!r}, content=...) IMEDIATAMENTE no Passo 1 (write_file cria subpastas automaticamente)!"
            if analysis["files_count"] == 0 else ""
        )
        mission = (
            f"=== 🚀 MISSÃO ITER #{iteration}/{max_iters} ===\n"
            f"FOCO: {ms_desc}.{target_f}{empty_cue}\n"
            "Escreva os arquivos completos deste marco com `write_file`/`edit_file` (sem placeholders), "
            "valide com `workspace(\"verify()\")`, atualize `mark_step(...)` e chame `finish(...)` só quando TODOS os arquivos estiverem criados e 0 erros!"
        )

    hist_str = "\n".join(f"  - {h}" for h in history_notes[-4:]) if history_notes else "  (início da construção)"

    return (
        f"[HYPERGOAL-M1 v2 · ITER #{iteration}/{max_iters} · {bp.get('project_name', 'Projeto')} ({toolbox.archetype})]\n"
        f"OBJETIVO: {goal}\n"
        f"{steer_block}{stall_block}\n"
        f"=== CONTRATOS & DESIGN SYSTEM ===\n{contract_block}\n\n"
        f"=== MARCOS ===\n{plan_lines}\n\n"
        f"=== REPO MAP ({analysis['files_count']} arq · {analysis['total_lines']}L) ===\n{rmap}\n\n"
        f"=== DIAGNÓSTICO ===\n" + "\n".join(diag_lines) + "\n"
        f"{err_snip_block}{bb_block}\n"
        f"=== HISTÓRICO ===\n{hist_str}\n\n"
        f"{mission}"
    )


# =============================================================================
# 7. FINAL ENGINEERING REPORT GENERATOR
# =============================================================================

def _write_engineering_report(
    ws: Path,
    goal: str,
    toolbox: WorkspaceToolbox,
    analysis: Dict[str, Any],
    dt_s: float,
    total_tokens: int,
    avg_tok_s: float,
    iterations_run: int,
    studio_url: str,
) -> Path:
    bp = toolbox.blueprint or {}
    report_path = ws / ".hypergoal" / "REPORT.md"
    files_md = "\n".join(f"- `{f['path']}` — {f['lines']} linhas ({f['bytes']:,} B)" for f in (analysis.get("files") or []))
    snaps_md = "\n".join(
        f"- `{s['id']}` ({s['label']}): Iter {s['iteration']} · Score **{s['quality_score']}/100** · {'✅ PASS' if s['ok'] else '⚠️ ERR'} · {s['files_count']} arq"
        for s in toolbox.snapshots.list_snapshots()
    )
    bd = analysis.get("score_breakdown") or {}
    md = (
        f"# HyperGoal-M1 v2 · Relatório de Engenharia\n\n"
        f"- **Projeto:** {bp.get('project_name', ws.name)} (`{toolbox.archetype}`)\n"
        f"- **Objetivo:** {goal}\n"
        f"- **Status:** {'✅ VERIFICADO E CONCLUÍDO' if toolbox.finished else '⚠️ ENCERRADO'}\n"
        f"- **Score Final:** **{analysis.get('quality_score', 0)}/100** "
        f"(Corretude {bd.get('correctness', 0)}/40 · Contratos {bd.get('contracts', 0)}/20 · "
        f"Completude {bd.get('completeness', 0)}/20 · Acabamento {bd.get('craftsmanship', 0)}/20)\n"
        f"- **Desempenho da Engine:** {total_tokens:,} tokens totais · média **{avg_tok_s:.1f} tok/s** · {iterations_run} iterações · {dt_s:.1f}s\n"
        f"- **Pasta:** `{ws}`\n\n"
        f"## Resumo Final\n{toolbox.finish_summary or 'Sessão concluída.'}\n\n"
        f"## Arquivos Construídos ({analysis.get('files_count', 0)} arquivos · {analysis.get('total_lines', 0)} linhas)\n{files_md or '(nenhum)'}\n\n"
        f"## Histórico de Checkpoints\n{snaps_md or '(nenhum)'}\n"
    )
    report_path.write_text(md, encoding="utf-8")
    return report_path


# =============================================================================
# 8. MAIN MULTI-STAGE AUTONOMOUS ORCHESTRATOR
# =============================================================================

PRESETS: Dict[str, Dict[str, Any]] = {
    "fast": {"max_iters": 8, "polish_passes": 1, "max_tokens_iter": 3072, "effort": "none", "max_steps_iter": 5},
    "balanced": {"max_iters": 14, "polish_passes": 1, "max_tokens_iter": 4096, "effort": "auto", "max_steps_iter": 6},
    "epic": {"max_iters": 24, "polish_passes": 2, "max_tokens_iter": 5120, "effort": "auto", "max_steps_iter": 7},
}


def _select_iteration_effort(
    base_effort: str,
    turbo: bool,
    phase: str,
    has_errors: bool,
    stall_count: int,
) -> str:
    """Adaptive effort scheduler: preserves 36L Ultra speed on clean sprints & promotes to 48L for deep logic/fixes."""
    if base_effort != "auto":
        if stall_count >= 2 and base_effort in ("none", "minimal"):
            return "low"
        return base_effort
    # Auto mode:
    if stall_count >= 2:
        return "medium"
    if has_errors or stall_count == 1:
        return "low"
    if phase == "polish":
        return "minimal" if turbo else "low"
    # Clean milestone build sprint:
    return "none" if turbo else "minimal"


def run_goal_session(
    goal: str,
    workspace_dir: Path,
    max_iters: int = 14,
    polish_passes: int = 1,
    port: int = 8765,
    open_browser: bool = True,
    speed_mode: str = "ultra",
    effort: str = "auto",
    max_tokens_iter: int = 4096,
    max_steps_iter: int = 6,
    turbo: bool = False,
    allow_web: bool = False,
    enable_headless: bool = True,
    resume: bool = False,
    no_eagle3: bool = False,
    phys_ctx: str = "",
    clean_apps: bool = False,
    show_thinking: bool = True,
    keep_studio_open: bool = False,
    existing_engine: Any = None,
) -> int:
    from hyper_neutrino.engine import HyperNeutrinoM1, parse_ctx_spec

    ws = Path(workspace_dir).expanduser().resolve()
    ws.mkdir(parents=True, exist_ok=True)
    meta_dir = ws / ".hypergoal"
    meta_dir.mkdir(parents=True, exist_ok=True)
    state_path = meta_dir / "state.json"
    bp_path = meta_dir / "blueprint.json"

    studio = GoalStudioServer(workspace_dir=ws, goal=goal, max_iters=max_iters, port=port)
    studio_url = studio.start()
    snapshots = SnapshotManager(ws)
    toolbox = WorkspaceToolbox(
        workspace_dir=ws,
        studio=studio,
        snapshots=snapshots,
        allow_web=allow_web,
        enable_headless=enable_headless,
    )
    toolbox.max_iters = max_iters

    # Wire interactive Studio Diff & Rollback buttons directly to SnapshotManager!
    studio.on_diff = lambda sid: snapshots.diff_with_workspace(sid, max_lines=220)
    studio.on_rollback = lambda sid: toolbox.rollback(sid)

    existing_files = list_project_files(ws)
    arch_id, arch_spec = detect_archetype(goal, existing_files)
    toolbox.archetype = arch_id

    # Optional instant Knowledge Book recall (<3 ms, zero overhead if empty!)
    book_hints = ""
    try:
        from hyper_neutrino.knowledge_book import KnowledgeBook, DEFAULT_BOOK_DIR
        if (DEFAULT_BOOK_DIR / "book.json").exists():
            bk = KnowledgeBook()
            n_hits, card = bk.format_recall_with_count(goal)
            if n_hits > 0 and card:
                book_hints = card[:900]
    except Exception:
        pass

    history_notes: List[str] = []
    loaded_blueprint = False
    if (resume or bp_path.exists()) and state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
            if resume or prev.get("goal") == goal:
                history_notes = list(prev.get("history") or [])[-12:]
                toolbox.blackboard = dict(prev.get("blackboard") or {})
                if bp_path.exists():
                    toolbox.blueprint = json.loads(bp_path.read_text(encoding="utf-8"))
                    toolbox.plan = list(prev.get("plan") or toolbox.blueprint.get("milestones") or [])
                    if prev.get("archetype"):
                        toolbox.archetype = str(prev["archetype"])
                    loaded_blueprint = bool(toolbox.blueprint.get("files"))
                best_s = snapshots.best_green_snapshot()
                studio.update_snapshots(snapshots.list_snapshots(), best_s["id"] if best_s else "")
        except Exception:
            pass

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sig(_sig, _frame):
        studio.stop_requested.set()
        studio.paused.clear()
        studio.steer_event.set()

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    print(
        f"{C_CYAN}{C_BOLD}================================================================================\n"
        f"  ⚡ HYPERGOAL-M1 v2 · AUTONOMOUS SOFTWARE ENGINEERING ENGINE + LIVE STUDIO\n"
        f"  Objetivo  : {goal}\n"
        f"  Arquétipo : {arch_id} ({arch_spec['label']})\n"
        f"  Pasta     : {ws}\n"
        f"  Studio    : {studio_url}  (Preview · Arquitetura · Qualidade · Diff/Rollback)\n"
        f"  Config    : até {max_iters} iters (+{polish_passes} polish) · {speed_mode}/{effort}{' [TURBO 36L]' if turbo else ''} · {max_tokens_iter} tok/iter\n"
        f"================================================================================{C_RST}"
    )

    if open_browser:
        try:
            subprocess.Popen(["open", studio_url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    owns_engine = existing_engine is None
    caff = None
    if owns_engine:
        if clean_apps:
            stop_stale_engine_processes(dry_run=False)
            apps = list_gui_apps(keep_apps={"Google Chrome", "Safari", "Arc", "Brave Browser"}, close_ide=False)
            close_browser_tabs_or_apps(apps, auto=True, force=False, dry_run=False)
            print_mem_card("RAM disponível para HyperGoal-M1 v2:", get_mac_mem_info())
        ensure_native_dylib_built()
        caff = start_caffeinate()
        phys_int = parse_ctx_spec(phys_ctx, default=0) if phys_ctx else 0
        eng = HyperNeutrinoM1(
            max_seq=262144,
            phys_max_seq=phys_int,
            kv_mode="k3v2",
            enable_eagle3=not no_eagle3,
            warm_psos=True,
            quiet=False,
            speed_mode=speed_mode,
        )
    else:
        eng = existing_engine

    total_tokens_generated = 0
    all_decode_speeds: List[float] = []
    polish_remaining = max(0, int(polish_passes))
    polish_round = 0
    iterations_run = 0
    last_err_sig = ""
    stall_count = 0
    pre_polish_best_id = ""
    t0 = time.perf_counter()

    def _persist_state(it_num: int, an: Dict[str, Any]) -> None:
        state_path.write_text(
            json.dumps(
                {
                    "goal": goal,
                    "archetype": toolbox.archetype,
                    "iteration": it_num,
                    "total_tokens": total_tokens_generated,
                    "finished": toolbox.finished,
                    "finish_summary": toolbox.finish_summary,
                    "plan": toolbox.plan,
                    "blackboard": toolbox.blackboard,
                    "files": an.get("files") or [],
                    "quality_score": an.get("quality_score", 0),
                    "score_breakdown": an.get("score_breakdown") or {},
                    "hard_errors": an.get("hard_errors") or [],
                    "history": history_notes[-24:],
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    try:
        # ---------------------------------------------------------------------
        # STAGE 1: PHASE 0 — MASTER ARCHITECT BLUEPRINT
        # ---------------------------------------------------------------------
        init_an = toolbox._quick_analyze()
        if not loaded_blueprint and not studio.stop_requested.is_set():
            studio.update_meta(iteration=0, status="arquitetando", phase="arquitetura")
            studio.push_card("action", "📐 Fase 0 · Master Architect", f"Projetando arquitetura modular e contratos ({arch_spec['label']})...")
            print(f"\n{C_MAGENTA}{C_BOLD}📐 FASE 0 · ARQUITETO-CHEFE — Projetando Blueprint & Contratos...{C_RST}")

            arch_effort = "none" if (effort == "none" or turbo) else ("low" if effort == "auto" else effort)
            bp, bp_toks = _run_architect_phase(
                engine=eng,
                goal=goal,
                arch_id=arch_id,
                existing_files=existing_files,
                existing_map=format_repo_map(init_an, max_chars=1400),
                book_hints=book_hints,
                studio=studio,
                speed_mode=speed_mode,
                effort=arch_effort,
                allow_eagle3=not no_eagle3,
                show_thinking=show_thinking,
            )
            total_tokens_generated += bp_toks
            toolbox.blueprint = bp
            toolbox.archetype = bp.get("archetype", arch_id)
            toolbox.plan = list(bp.get("milestones") or [])
            bp_path.write_text(json.dumps(bp, indent=2, ensure_ascii=False), encoding="utf-8")

            bp_summary = (
                f"Projeto: {bp['project_name']} ({toolbox.archetype})\n"
                f"Visão: {bp['vision']}\n"
                f"Arquivos ({len(bp['files'])}): {', '.join(f['path'] for f in bp['files'])}\n"
                f"Wow Features: {' · '.join(bp.get('wow_features') or [])}"
            )
            print(f"{C_GREEN}{bp_summary}{C_RST}")
            studio.push_card("ok", f"📐 Blueprint Pronto ({bp_toks} tok)", bp_summary)

        studio.update_blueprint(toolbox.blueprint, toolbox.blackboard)
        studio.update_plan(toolbox.plan)
        if existing_files and not snapshots.list_snapshots():
            s0 = snapshots.create("estado_inicial", iteration=0, phase="init", quality_score=init_an["quality_score"], ok=init_an["ok"], error_count=len(init_an["hard_errors"]))
            studio.update_snapshots(snapshots.list_snapshots(), s0["id"] if s0["ok"] else "")

        # ---------------------------------------------------------------------
        # STAGE 2-5: UNLIMITED-TOKEN BUILD, VERIFY, CRITIC POLISH & LIVE STEER
        # ---------------------------------------------------------------------
        def _run_sprints(start_it: int, end_it: int) -> None:
            nonlocal total_tokens_generated, polish_remaining, polish_round, iterations_run
            nonlocal last_err_sig, stall_count, pre_polish_best_id

            critic_upgrades: Optional[List[Dict[str, Any]]] = None
            in_polish = False
            no_edit_streak = 0

            for it in range(start_it, end_it + 1):
                while studio.paused.is_set() and not studio.stop_requested.is_set():
                    time.sleep(0.35)
                if studio.stop_requested.is_set():
                    break

                toolbox.current_iteration = it
                iterations_run = it
                steers = studio.pop_human_steers()

                if toolbox.finished:
                    if steers:
                        toolbox.finished = False
                        in_polish = False
                        critic_upgrades = None
                        toolbox.plan.append({
                            "id": len(toolbox.plan) + 1,
                            "title": f"Ajuste do Usuário: {steers[-1][:65]}",
                            "files": [],
                            "dod": "Ajuste implementado e verificado",
                            "status": "in_progress",
                            "note": "",
                        })
                        studio.update_plan(toolbox.plan)
                    elif polish_remaining > 0:
                        polish_remaining -= 1
                        polish_round += 1
                        toolbox.finished = False
                        in_polish = True

                        # Record best green baseline before polish for Regression Guard!
                        pre_an = toolbox._quick_analyze()
                        if pre_an["ok"]:
                            snap_pre = snapshots.create(
                                f"pre_polish_{polish_round}",
                                iteration=it - 1,
                                phase="green",
                                quality_score=pre_an["quality_score"],
                                ok=True,
                                error_count=0,
                            )
                            best = snapshots.best_green_snapshot()
                            pre_polish_best_id = best["id"] if best else snap_pre["id"]
                            studio.update_snapshots(snapshots.list_snapshots(), pre_polish_best_id)

                        # Run Fresh-Context Adversarial Critic!
                        studio.update_meta(iteration=it, status=f"crítico #{polish_round}", phase="crítico")
                        print(f"\n{C_MAGENTA}{C_BOLD}🔎 FASE CRÍTICO ADVERSARIAL (Polimento #{polish_round})...{C_RST}")
                        crit_eff = "none" if (effort == "none" or turbo) else ("low" if effort == "auto" else effort)
                        crit, crit_toks = _run_critic_phase(
                            engine=eng,
                            goal=goal,
                            blueprint=toolbox.blueprint,
                            analysis=pre_an,
                            workspace_dir=ws,
                            polish_round=polish_round,
                            studio=studio,
                            speed_mode=speed_mode,
                            effort=crit_eff,
                            allow_eagle3=not no_eagle3,
                            show_thinking=show_thinking,
                        )
                        total_tokens_generated += crit_toks
                        critic_upgrades = crit.get("upgrades") or []
                        crit_txt = "\n".join(
                            f"  {u.get('priority', i)}. [{u.get('file', '')}] {u.get('title', '')}: {u.get('instruction', '')}"
                            for i, u in enumerate(critic_upgrades, 1)
                        )
                        print(f"{C_MAGENTA}{crit_txt}{C_RST}")
                        studio.push_card("critic", f"🔎 Crítico · {len(critic_upgrades)} Upgrades de Alto Impacto", crit_txt)
                    else:
                        break

                pre_an = toolbox._quick_analyze()
                _auto_sync_milestones(toolbox, pre_an)
                has_errs = len(pre_an.get("hard_errors") or []) > 0
                phase = "polish" if in_polish else ("fix" if has_errs else "build")

                # Stall / loop detector
                err_sig = "|".join(sorted(pre_an.get("hard_errors") or [])[:5])
                if err_sig and err_sig == last_err_sig:
                    stall_count += 1
                else:
                    stall_count = 0
                last_err_sig = err_sig

                stall_hint = ""
                if stall_count >= 1 and err_sig:
                    stall_hint = (
                        f"O mesmo erro persistiu ({stall_count + 1}x). Leia o trecho exato do erro abaixo com atenção, "
                        "use `edit_file(..., start_line=..., end_line=..., new=...)` para substituição exata por linhas e rode `verify()`!"
                    )
                elif in_polish and no_edit_streak >= 1 and critic_upgrades:
                    # Inline the tail of the first polish target file so the model edits immediately on Step 1 instead of re-reading!
                    target_f = str(critic_upgrades[0].get("file") or "").strip()
                    snip = ""
                    if target_f:
                        try:
                            snip = "\n" + toolbox.read(target_f, 1, 140)[:2200]
                        except Exception:
                            snip = ""
                    stall_hint = (
                        "Você fez 0 edições na última iteração de polimento! NÃO releia arquivos — "
                        "chame `edit_file(path=..., old=..., new=...)` IMEDIATAMENTE no Passo 1 e depois `verify()` + `finish()`."
                        + snip
                    )

                iter_effort = _select_iteration_effort(effort, turbo, phase, has_errs, stall_count)
                phase_lbl = {"polish": f"polindo ✨ #{polish_round}", "fix": "corrigindo 🔧", "build": "construindo 🚀"}[phase]
                studio.update_meta(iteration=it, status=phase_lbl, phase=phase, total_tokens=total_tokens_generated)
                studio.push_card(
                    "action",
                    f"🚀 Iteração #{it}/{end_it} ({phase_lbl} · {iter_effort})",
                    f"Score: {pre_an['quality_score']}/100 · Arquivos: {pre_an['files_count']} ({pre_an['total_lines']}L)",
                )
                print(
                    f"\n{C_CYAN}{C_BOLD}────────────────────────────────────────────────────────────────────────────────\n"
                    f"🚀 ITERAÇÃO #{it}/{end_it}  |  {time.strftime('%H:%M:%S')}  |  Fase: {phase_lbl}  |  "
                    f"Effort: {iter_effort}  |  Score: {pre_an['quality_score']}/100\n"
                    f"────────────────────────────────────────────────────────────────────────────────{C_RST}"
                )

                # Reset active KV while KEEPING Slot 0 & NVMe prefix cache -> <1ms System+Tools restore!
                eng.reset_cache(clear_snapshots=False)
                briefing = _build_iteration_briefing(
                    goal=goal,
                    toolbox=toolbox,
                    analysis=pre_an,
                    iteration=it,
                    max_iters=end_it,
                    history_notes=history_notes,
                    human_steers=steers,
                    phase=phase,
                    critic_upgrades=critic_upgrades if in_polish else None,
                    stall_hint=stall_hint,
                    compact_for_turbo=(iter_effort == "none"),
                )
                msgs = [
                    {"role": "system", "content": GOAL_SYSTEM_PROMPT},
                    {"role": "user", "content": briefing},
                ]

                mods_before = toolbox.total_writes + toolbox.total_edits
                note, _telem, gen_toks, spds = _run_iteration_loop(
                    engine=eng,
                    messages=msgs,
                    toolbox=toolbox,
                    studio=studio,
                    max_tokens=max_tokens_iter,
                    max_steps=max_steps_iter,
                    temperature=0.22 if not has_errs else 0.12,
                    effort=iter_effort,
                    allow_eagle3=not no_eagle3,
                    speed_mode=speed_mode,
                    show_thinking=show_thinking,
                    total_tokens_base=total_tokens_generated,
                )
                delta_mods = (toolbox.total_writes + toolbox.total_edits) - mods_before
                no_edit_streak = 0 if (delta_mods > 0 or toolbox.finished) else (no_edit_streak + 1)
                total_tokens_generated += gen_toks
                all_decode_speeds.extend(spds)

                # Post-iteration live verification, browser probe & auto-checkpointing
                has_web = any(f["path"].endswith((".html", ".htm")) for f in toolbox.ls())
                if has_web:
                    time.sleep(0.55)
                    live_t = studio.get_browser_telemetry()
                    # Run fast Headless Chrome CDP probe + screenshot on milestone/finish/polish if no live tab reported or finishing!
                    if enable_headless and (toolbox.finished or in_polish or not live_t.get("fresh")):
                        toolbox.browser_check(capture_screenshot=(toolbox.finished or in_polish))

                post_an = toolbox._quick_analyze()
                _auto_sync_milestones(toolbox, post_an)

                # Re-open if live/headless browser caught a runtime error!
                if post_an.get("browser_errors") and toolbox.finished:
                    toolbox.finished = False
                    studio.push_card("err", "🐛 Erro ao Vivo no Browser!", "\n".join(post_an["browser_errors"]))
                    print(f"{C_RED}  🐛 Erro ao vivo detectado no Preview — reabrindo para auto-correção!{C_RST}")

                # Automatic Snapshot on green build or major progress!
                best_before = snapshots.best_green_snapshot()
                best_score_before = int(best_before["quality_score"]) if best_before else -1
                if post_an["ok"] and (post_an["quality_score"] >= best_score_before or toolbox.finished or in_polish):
                    shot_name = f"iter_{it:02d}.png" if (meta_dir / "screenshots" / f"iter_{it:02d}.png").exists() else ""
                    lbl = f"polish_{polish_round}_ok" if in_polish else (f"verified_iter_{it}" if toolbox.finished else f"green_iter_{it}")
                    snapshots.create(
                        label=lbl,
                        iteration=it,
                        phase=phase,
                        quality_score=post_an["quality_score"],
                        ok=True,
                        error_count=0,
                        screenshot=shot_name,
                    )
                    best_now = snapshots.best_green_snapshot()
                    studio.update_snapshots(snapshots.list_snapshots(), best_now["id"] if best_now else "")
                elif in_polish and not post_an["ok"] and it == end_it and pre_polish_best_id:
                    # Regression Guard: never end on a broken polish pass!
                    print(f"{C_YELLOW}  🛡️ Regression Guard: restaurando melhor build verde ({pre_polish_best_id})!{C_RST}")
                    toolbox.rollback(pre_polish_best_id)
                    toolbox.finished = True
                    post_an = toolbox._quick_analyze()

                compact_note = (
                    f"Iter #{it} ({phase}, score {post_an['quality_score']}/100): "
                    + (note.replace("\n", " ")[:150] if note else f"writes={toolbox.total_writes}, edits={toolbox.total_edits}")
                )
                history_notes.append(compact_note)
                _persist_state(it, post_an)

                if in_polish and no_edit_streak >= 2 and post_an["ok"]:
                    print(f"{C_YELLOW}  ⏭️ Polimento estagnado ({no_edit_streak} iterações sem edições; build já verificado {post_an['quality_score']}/100) — encerrando polimento.{C_RST}")
                    toolbox.finished = True
                    no_edit_streak = 0

                if toolbox.finished:
                    in_polish = False
                    critic_upgrades = None
                    no_edit_streak = 0
                    if polish_remaining <= 0 and not studio.has_human_steers():
                        break

        _run_sprints(1, max_iters)

        # Final Regression Guard: if max_iters ended broken while a verified green snapshot exists, restore it!
        final_an = toolbox._quick_analyze()
        if not final_an["ok"]:
            best_g = snapshots.best_green_snapshot()
            if best_g and int(best_g.get("quality_score", 0)) >= 50:
                print(f"{C_YELLOW}🛡️ Regression Guard Final: restaurando melhor checkpoint verificado ({best_g['id']} · {best_g['quality_score']}/100)!{C_RST}")
                toolbox.rollback(best_g["id"])
                final_an = toolbox._quick_analyze()
                toolbox.finished = True

        dt_s = time.perf_counter() - t0
        avg_spd = sum(all_decode_speeds) / max(1, len(all_decode_speeds))
        report_p = _write_engineering_report(ws, goal, toolbox, final_an, dt_s, total_tokens_generated, avg_spd, iterations_run, studio_url)

        studio.update_meta(status="concluído" if toolbox.finished else "encerrado", phase="concluído" if toolbox.finished else "finalizado", total_tokens=total_tokens_generated)
        summary_msg = (
            f"Concluído em {dt_s:.1f}s | Score Final: {final_an['quality_score']}/100 | "
            f"{total_tokens_generated:,} tok (~{avg_spd:.1f} tok/s) | "
            f"{final_an['files_count']} arq ({final_an['total_lines']}L) | writes={toolbox.total_writes}, edits={toolbox.total_edits}\n"
            f"Relatório: {report_p}\n"
            f"Resumo: {toolbox.finish_summary or 'Sessão finalizada.'}"
        )
        studio.push_card("ok" if toolbox.finished else "action", "🎓 HyperGoal-M1 v2 Finalizado", summary_msg)
        print(
            f"\n{C_GREEN}{C_BOLD}================================================================================\n"
            f"  🎓 HYPERGOAL-M1 v2 FINALIZADO ({dt_s:.1f}s · {total_tokens_generated:,} tok · ~{avg_spd:.1f} tok/s)\n"
            f"  Score   : {final_an['quality_score']}/100 · {final_an['files_count']} arquivos ({final_an['total_lines']} linhas)\n"
            f"  Pasta   : {ws}\n"
            f"  Preview : {studio_url}\n"
            f"  Report  : {report_p}\n"
            f"================================================================================{C_RST}"
        )

        # STAGE 5: Live Interactive Post-Completion Loop (--keep-open wakes up on Studio steering!)
        if keep_studio_open and not studio.stop_requested.is_set():
            print(f"{C_CYAN}⚡ Studio permanece ativo em {studio_url} — envie novos pedidos na barra inferior ou Ctrl+C para sair.{C_RST}")
            bonus_base = iterations_run
            while not studio.stop_requested.is_set():
                studio.steer_event.wait(timeout=0.5)
                if studio.stop_requested.is_set():
                    break
                if studio.has_human_steers():
                    studio.max_iters = bonus_base + 5
                    toolbox.max_iters = studio.max_iters
                    _run_sprints(bonus_base + 1, bonus_base + 5)
                    bonus_base = iterations_run
                    final_an = toolbox._quick_analyze()
                    studio.update_meta(status="concluído", phase="concluído", total_tokens=total_tokens_generated)
                    studio.push_card("ok", "✅ Ajuste Concluído!", f"Novo Score: {final_an['quality_score']}/100")
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if caff is not None:
            try:
                caff.terminate()
            except Exception:
                pass
        if owns_engine:
            eng.close()
        studio.stop()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="hyper-neutrino-goal",
        description="HyperGoal-M1 v2 · Multi-Stage Autonomous Software Engineering Engine + Live Preview Studio",
    )
    ap.add_argument("goal", help="Objetivo completo do que construir/melhorar")
    ap.add_argument("--dir", default="./goal_project", help="Pasta do projeto (padrão: ./goal_project)")
    ap.add_argument("--preset", default="balanced", choices=["fast", "balanced", "epic"], help="Perfil de engenharia: fast (ultra rápido), balanced (padrão), epic (projetos grandes + 2 polish)")
    ap.add_argument("--max-iters", type=int, default=0, help="Sobrescreve máximo de iterações autônomas")
    ap.add_argument("--polish", type=int, default=-1, help="Sobrescreve passes de Crítico + Polimento")
    ap.add_argument("--port", type=int, default=8765, help="Porta do Live Engineering Studio (padrão: 8765)")
    ap.add_argument("--no-open", action="store_true", help="Não abrir navegador automaticamente")
    ap.add_argument("--keep-open", action="store_true", help="Manter Studio aberto & acordável para ajustes ao vivo após concluir")
    ap.add_argument("--resume", action="store_true", help="Continuar a partir do Blueprint e estado salvo na pasta")
    ap.add_argument("--speed-mode", default="ultra", choices=["ultra", "balanced", "lossless"])
    ap.add_argument("--effort", default="", choices=["", "auto", "none", "minimal", "low", "medium", "high"], help="Esforço de raciocínio (padrão: auto adaptativo)")
    ap.add_argument("--turbo", action="store_true", help="Ativa 36L+NormBridge Ultra em sprints limpos (máximo tok/s!)")
    ap.add_argument("--max-tokens", type=int, default=0, help="Orçamento de tokens por iteração")
    ap.add_argument("--max-steps", type=int, default=0, help="Máximo de passos de ferramenta por iteração KV-quente")
    ap.add_argument("--allow-web", action="store_true", help="Permite busca leve de referência/documentação durante o build")
    ap.add_argument("--no-headless", action="store_true", help="Desativa verificação automática em Chrome Headless (usa apenas Preview Studio)")
    ap.add_argument("--phys-ctx", default="", help="Janela KV física (ex.: 4k ou 8k)")
    ap.add_argument("--no-eagle3", action="store_true", help="Desligar EAGLE-3 para economizar RAM")
    ap.add_argument("--clean-apps", action="store_true", help="Fechar apps pesados (mantendo navegador para o Preview!)")
    ap.add_argument("--hide-thinking", action="store_true", help="Ocultar cadeia de pensamentos no terminal")
    args = ap.parse_args()

    p = PRESETS[args.preset]
    max_iters = args.max_iters if args.max_iters > 0 else p["max_iters"]
    polish = args.polish if args.polish >= 0 else p["polish_passes"]
    max_tokens = args.max_tokens if args.max_tokens > 0 else p["max_tokens_iter"]
    max_steps = args.max_steps if args.max_steps > 0 else p["max_steps_iter"]
    effort = args.effort if args.effort else p["effort"]

    return run_goal_session(
        goal=args.goal,
        workspace_dir=Path(args.dir),
        max_iters=max_iters,
        polish_passes=polish,
        port=args.port,
        open_browser=not args.no_open,
        speed_mode=args.speed_mode,
        effort=effort,
        max_tokens_iter=max_tokens,
        max_steps_iter=max_steps,
        turbo=args.turbo,
        allow_web=args.allow_web,
        enable_headless=not args.no_headless,
        resume=args.resume,
        no_eagle3=args.no_eagle3,
        phys_ctx=args.phys_ctx,
        clean_apps=args.clean_apps,
        show_thinking=not args.hide_thinking,
        keep_studio_open=args.keep_open,
    )


if __name__ == "__main__":
    raise SystemExit(main())
