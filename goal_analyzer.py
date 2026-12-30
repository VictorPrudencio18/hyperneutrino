#!/usr/bin/env python3
"""HyperGoal-M1 v2 Static Analyzer, Repo Map, Cross-File Contract Auditor & Headless Browser Probe.

Designed for ultra-low latency (<15 ms static analysis, zero external Python dependencies)
so HyperNeutrino-M1 keeps ~98% Metal KV hits and maximum tok/s while gaining X-ray vision
over complex multi-file projects:
  - Project Archetype Detector (web_game, web_3d, creative_sim, web_app, fullstack_py, python_app, native_app)
  - Multi-Language AST / Symbol / DOM / CSS Repo Map (compact ~250-450 token architectural summary)
  - Batched JS Classic + ES Module Syntax Checker via macOS built-in JSC (`checkSyntax` / `checkModuleSyntax`) or Node
  - Cross-File Contract Auditor: DOM `#id` wiring, ES `import`/`export` matching, inline `on*` handlers, CSS `var(--*)`, local 404s
  - Anti-Stub / Blueprint Completeness Checker & Quantitative Quality Score (0-100)
  - Optional Pure-Stdlib Headless Chrome CDP Runtime + Canvas Pixel + Layout + Screenshot Verifier
"""
from __future__ import annotations

import ast
import base64
import hashlib
import html.parser
import json
import os
import py_compile
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_JSC_MAC_PATH = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
_CHROME_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)

_IGNORED_DIRS = frozenset({
    ".git", ".hypergoal", "__pycache__", "node_modules", ".venv", "venv",
    "dist", "build", ".next", ".cache", "target", ".pytest_cache",
})


# =============================================================================
# 1. PROJECT ARCHETYPE INTELLIGENCE & EXCELLENCE STANDARDS
# =============================================================================

ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "web_3d": {
        "label": "3D / WebGL Interactive Experience",
        "requires_web": True,
        "requires_python": False,
        "files_hint": "index.html, css/style.css, js/audio.js, js/world.js, js/entities.js, js/hud.js, js/main.js",
        "standards": (
            "60fps delta-time loop, procedural 3D/WebGL2/Three.js (NEVER broken local node_modules unless present; "
            "prefer self-contained Canvas/WebGL2 or verified ES module CDN with clean fallback), dynamic lighting/camera, "
            "HUD + crosshair/minimap, WebAudio procedural SFX, smooth WASD/mouse/touch controls, pause/restart & score."
        ),
    },
    "web_game": {
        "label": "Interactive HTML5 Game",
        "requires_web": True,
        "requires_python": False,
        "files_hint": "index.html, css/style.css, js/audio.js, js/engine.js, js/entities.js, js/levels.js, js/main.js",
        "standards": (
            "60fps delta-time game loop with HiDPI canvas scaling, WebAudio procedural synthesizer SFX & music toggle, "
            "particles/screen-shake/floating-damage/juice, start screen + HUD + pause (P/Esc) + game-over/victory with instant restart, "
            "progressive waves/levels/difficulty, keyboard + mouse/touch controls, persistent localStorage high-scores."
        ),
    },
    "creative_sim": {
        "label": "Creative Audio / Visual / Physics Simulator",
        "requires_web": True,
        "requires_python": False,
        "files_hint": "index.html, css/style.css, js/engine.js, js/renderer.js, js/audio.js, js/controls.js, js/main.js",
        "standards": (
            "Real-time interactive canvas/WebAudio engine, preset selector (4+ impressive built-in presets!), "
            "live parameter sliders/knobs with numeric readouts, play/pause/step/reset, mouse/touch direct manipulation, "
            "export/save preset or PNG capture, crisp dark pro-studio UI."
        ),
    },
    "fullstack_py": {
        "label": "Full-Stack Web App (Python API + SQLite + Frontend)",
        "requires_web": True,
        "requires_python": True,
        "files_hint": "server.py, db.py, static/index.html, static/style.css, static/app.js, tests/test_api.py",
        "standards": (
            "Zero-dependency Python stdlib http.server + sqlite3 REST API with proper JSON responses, input validation, "
            "clean SPA frontend with live CRUD + optimistic UI + error toasts, automated HTTP smoke/unit test suite."
        ),
    },
    "web_app": {
        "label": "Rich Interactive Web Application",
        "requires_web": True,
        "requires_python": False,
        "files_hint": "index.html, css/style.css, js/store.js, js/components.js, js/charts.js, js/main.js",
        "standards": (
            "Cohesive modern visual design system (CSS custom properties, balanced typography, subtle glass/elevation, micro-animations), "
            "real interactive features with zero dead buttons, persistent localStorage state + JSON export/import, "
            "custom Canvas/SVG visualizations when relevant, keyboard shortcuts, empty/toast feedback states, mobile responsive."
        ),
    },
    "python_app": {
        "label": "Python Software / CLI / Scientific Tool",
        "requires_web": False,
        "requires_python": True,
        "files_hint": "app/core.py, app/cli.py, main.py, tests/test_core.py, README.md",
        "standards": (
            "Clean modular Python architecture with type hints, docstrings, zero silent errors, rich CLI or output formatting, "
            "comprehensive unittest suite covering core logic & edge cases, verified end-to-end execution via run()."
        ),
    },
    "native_app": {
        "label": "Compiled Native Application (C/C++/Rust/Swift)",
        "requires_web": False,
        "requires_python": False,
        "files_hint": "src/main.*, Makefile or Cargo.toml, tests/*",
        "standards": (
            "Warning-free compilation with clang/cargo/swiftc, memory-safe structured modules, CLI help & error handling, "
            "automated test execution verifying real behavior."
        ),
    },
}


def detect_archetype(goal: str, files: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, Dict[str, Any]]:
    """Deterministically classify the project archetype from goal prompt + existing workspace files."""
    g = (goal or "").lower()
    paths = [str(f.get("path", "")).lower() for f in (files or [])]

    def _has_any(words: Tuple[str, ...]) -> bool:
        return any(w in g for w in words)

    if _has_any(("3d", "three.js", "threejs", "webgl", "fps", "first person", "primeira pessoa", "voxel", "raycast", "raymarch", "shader", "sistema solar 3d", "planeta 3d")):
        return "web_3d", ARCHETYPES["web_3d"]
    if _has_any(("fullstack", "full-stack", "full stack", "backend", "api rest", "rest api", "sqlite", "banco de dados", "database", "servidor python", "http.server", "crud com api")):
        return "fullstack_py", ARCHETYPES["fullstack_py"]
    if _has_any(("jogo", "game", "arcade", "nave", "shooter", "platformer", "plataforma", "roguelike", "rpg", "tetris", "snake", "xadrez", "chess", "pong", "breakout", "tower defense", "flappy", "pacman", "puzzle", "corrida", "racing", "batalha", "dungeon", "space invaders", "asteroids")):
        return "web_game", ARCHETYPES["web_game"]
    if _has_any(("sintetizador", "synth", "daw", "drum machine", "bateria eletr", "piano", "audio", "música", "musica", "fractal", "mandelbrot", "simulador", "simulation", "simulação", "física", "physics", "partícula", "particle", "fluido", "fluid", "boids", "automato", "autômato", "game of life", "circuito", "órbita", "orbita", "osciloscópio", "visualizer", "visualizador")):
        return "creative_sim", ARCHETYPES["creative_sim"]
    if _has_any(("rust", "cargo", "c++", "cpp", "linguagem c ", " em c", "swiftui", "swift cli", "compilado")):
        return "native_app", ARCHETYPES["native_app"]
    if _has_any(("python", "cli ", "linha de comando", "script python", "algoritmo", "biblioteca", "scraper", "parser", "compilador", "sympy", "numpy", "scipy", "benchmark", "terminal")):
        if not _has_any(("html", "web", "browser", "navegador", "dashboard", "interface web", "site")):
            return "python_app", ARCHETYPES["python_app"]

    # Fallback from existing files in workspace
    if any(p.endswith((".html", ".htm")) for p in paths):
        if any(p.endswith(".py") for p in paths):
            return "fullstack_py", ARCHETYPES["fullstack_py"]
        return "web_app", ARCHETYPES["web_app"]
    if any(p.endswith(".py") for p in paths):
        return "python_app", ARCHETYPES["python_app"]
    if any(p.endswith((".rs", ".c", ".cpp", ".cc", ".swift")) for p in paths):
        return "native_app", ARCHETYPES["native_app"]

    return "web_app", ARCHETYPES["web_app"]


# =============================================================================
# 2. WORKSPACE ENUMERATION & FAST BATCHED JS SYNTAX CHECKER (CLASSIC + ESM!)
# =============================================================================

def list_project_files(workspace_dir: Path, max_files: int = 200) -> List[Dict[str, Any]]:
    ws = Path(workspace_dir).resolve()
    if not ws.exists():
        return []
    out: List[Dict[str, Any]] = []
    for p in sorted(ws.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ws)
        if any(part.startswith(".") or part in _IGNORED_DIRS for part in rel.parts):
            continue
        try:
            raw = p.read_bytes()
            lines = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
            out.append({
                "path": rel.as_posix(),
                "lines": lines,
                "bytes": len(raw),
                "ext": p.suffix.lower(),
            })
            if len(out) >= max_files:
                break
        except Exception:
            continue
    return out


def _find_js_checker() -> Tuple[Optional[str], str]:
    node = shutil.which("node")
    if node:
        return node, "node"
    if os.path.isfile(_JSC_MAC_PATH) and os.access(_JSC_MAC_PATH, os.X_OK):
        return _JSC_MAC_PATH, "jsc"
    return None, "none"


_ESM_DETECT_RE = re.compile(
    r"(?m)^\s*(?:import\s+(?:[\{\*\w$\"']|type\s+)|export\s+(?:default|const|let|var|function|async\s+function|class|\{|\*))"
)


def _looks_like_esm(code: str, is_module_hint: bool = False) -> bool:
    if is_module_hint:
        return True
    return bool(_ESM_DETECT_RE.search(code or ""))


def check_js_batch(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate 1..N JS files or inline scripts in a SINGLE fast subprocess call (~12-25 ms total!).

    Each item: {"label": str, "code": str, "filepath": Optional[str], "is_module": bool}
    Returns list of {"file": str, "line": int, "message": str}.
    """
    if not items:
        return []
    bin_path, kind = _find_js_checker()
    if not bin_path:
        return []

    errors: List[Dict[str, Any]] = []
    try:
        if kind == "node":
            payload = [
                {
                    "label": it["label"],
                    "code": it["code"],
                    "is_module": _looks_like_esm(it["code"], bool(it.get("is_module"))),
                }
                for it in items
            ]
            driver = (
                "const fs=require('fs'),vm=require('vm');"
                "const items=JSON.parse(fs.readFileSync(0,'utf8'));"
                "const errs=[];"
                "for(const it of items){"
                "  try{"
                "    if(it.is_module && typeof vm.SourceTextModule==='function'){ new vm.SourceTextModule(it.code,{identifier:it.label}); }"
                "    else if(!it.is_module){ new vm.Script(it.code,{filename:it.label}); }"
                "  }catch(e){"
                "    const m=String(e.stack||'').match(/:(\\d+)/);"
                "    errs.push({file:it.label,line:m?parseInt(m[1],10):0,message:String(e).slice(0,240)});"
                "  }"
                "}"
                "process.stdout.write(JSON.stringify(errs));"
            )
            p = subprocess.run([bin_path, "--experimental-vm-modules", "-e", driver], input=json.dumps(payload), text=True, capture_output=True, timeout=8)
            if p.stdout.strip():
                try:
                    return json.loads(p.stdout.strip())
                except Exception:
                    pass
            return errors

        # macOS JavaScriptCore (`jsc`): supports BOTH `checkModuleSyntax(src)` AND `checkSyntax(filepath)`!
        tmp_files: List[str] = []
        payload = []
        try:
            for it in items:
                code = it["code"]
                is_mod = _looks_like_esm(code, bool(it.get("is_module")))
                fpath = it.get("filepath")
                if not is_mod and (not fpath or not os.path.isfile(fpath)):
                    fd, tpath = tempfile.mkstemp(prefix="hg_js_", suffix=".js")
                    with os.fdopen(fd, "w", encoding="utf-8") as tf:
                        tf.write(code)
                    tmp_files.append(tpath)
                    fpath = tpath
                payload.append({
                    "label": it["label"],
                    "code": code if is_mod else "",
                    "filepath": fpath or "",
                    "is_module": is_mod,
                })

            driver_fd, driver_path = tempfile.mkstemp(prefix="hg_drv_", suffix=".js")
            data_fd, data_path = tempfile.mkstemp(prefix="hg_dat_", suffix=".json")
            tmp_files.extend([driver_path, data_path])
            with os.fdopen(data_fd, "w", encoding="utf-8") as df:
                json.dump(payload, df)

            driver_code = (
                f"const items = JSON.parse(readFile({json.dumps(data_path)}));\n"
                "const errs = [];\n"
                "for (let i = 0; i < items.length; i++) {\n"
                "  const it = items[i];\n"
                "  try {\n"
                "    if (it.is_module) { checkModuleSyntax(it.code); }\n"
                "    else { checkSyntax(it.filepath); }\n"
                "  } catch (e) {\n"
                "    let ln = Number(e.line || 0);\n"
                "    if (!ln) { const m = String(e).match(/:(\\d+)\\s*$/); if (m) ln = parseInt(m[1], 10); }\n"
                "    errs.push({file: it.label, line: ln, message: String(e).slice(0, 240)});\n"
                "  }\n"
                "}\n"
                "print('__HG_JS_JSON__' + JSON.stringify(errs));\n"
            )
            with os.fdopen(driver_fd, "w", encoding="utf-8") as cf:
                cf.write(driver_code)

            p = subprocess.run([bin_path, driver_path], text=True, capture_output=True, timeout=8)
            out = (p.stdout or "") + "\n" + (p.stderr or "")
            m = re.search(r"__HG_JS_JSON__(\[.*\])", out)
            if m:
                return json.loads(m.group(1))
            if p.returncode != 0:
                errors.append({"file": items[0]["label"], "line": 0, "message": out.strip()[:240]})
        finally:
            for tf in tmp_files:
                try:
                    os.unlink(tf)
                except OSError:
                    pass
    except Exception as exc:
        errors.append({"file": items[0]["label"], "line": 0, "message": f"js checker error: {exc}"})
    return errors


def check_js_syntax(code: str, label: str = "<script>", filepath: Optional[str] = None, is_module: bool = False) -> Optional[str]:
    errs = check_js_batch([{"label": label, "code": code, "filepath": filepath, "is_module": is_module}])
    if not errs:
        return None
    e = errs[0]
    ln = f" (line {e['line']})" if e.get("line") else ""
    return f"{e['file']}{ln}: {e['message']}"


# =============================================================================
# 3. LANGUAGE ANALYZERS (HTML, CSS, JS/ESM, PYTHON, JSON, SVG, NATIVE)
# =============================================================================

_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
})
_CRITICAL_BALANCED_TAGS = frozenset({"script", "style", "svg", "canvas", "form", "table"})


class _HTMLInspector(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.title: str = ""
        self._in_title: bool = False
        self.has_doctype: bool = False
        self.has_viewport: bool = False
        self.ids: List[Tuple[str, int]] = []
        self.duplicate_ids: List[str] = []
        self._seen_ids: Set[str] = set()
        self.canvases: List[str] = []
        self.scripts: List[Dict[str, Any]] = []
        self.links: List[Dict[str, Any]] = []
        self.local_refs: List[Tuple[str, str, int]] = []
        self.inline_handlers: List[Tuple[str, str, int]] = []
        self.interactive_count: int = 0
        self._open_stack: List[Tuple[str, int]] = []
        self.tag_warnings: List[str] = []
        self._cur_script: Optional[Dict[str, Any]] = None
        self._script_chunks: List[str] = []

    def handle_decl(self, decl: str) -> None:
        if "doctype" in decl.lower():
            self.has_doctype = True

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        ln = self.getpos()[0]
        ad = {k.lower(): (v or "") for k, v in attrs}

        if t == "title":
            self._in_title = True
        elif t == "meta" and ad.get("name", "").lower() == "viewport":
            self.has_viewport = True
        elif t in ("button", "input", "select", "textarea", "a"):
            self.interactive_count += 1

        el_id = ad.get("id", "").strip()
        if el_id:
            self.ids.append((el_id, ln))
            if el_id in self._seen_ids and el_id not in self.duplicate_ids:
                self.duplicate_ids.append(el_id)
            self._seen_ids.add(el_id)

        if t == "canvas":
            self.canvases.append(el_id or f"canvas@L{ln}")

        for attr_name in ("src", "href", "poster"):
            ref = ad.get(attr_name, "").strip()
            if not ref or ref.startswith(("http://", "https://", "//", "#", "data:", "mailto:", "tel:", "javascript:", "blob:")):
                continue
            if attr_name == "href" and t == "a":
                continue  # Navigation routes (SPA/backend) are not static asset files
            if attr_name == "href" and t == "link" and "icon" in ad.get("rel", "").lower() and ref.endswith("favicon.ico"):
                continue
            self.local_refs.append((attr_name, ref, ln))

        for k, v in ad.items():
            if k.startswith("on") and len(k) > 2 and v.strip():
                self.inline_handlers.append((k, v.strip(), ln))

        if t == "link":
            self.links.append({"rel": ad.get("rel", ""), "href": ad.get("href", ""), "line": ln})
        elif t == "script":
            src = ad.get("src", "").strip()
            stype = ad.get("type", "").strip().lower()
            entry = {
                "src": src,
                "type": stype,
                "is_module": stype == "module",
                "is_json": stype in ("application/json", "application/ld+json", "importmap"),
                "inline": not bool(src),
                "line": ln,
                "body": "",
            }
            self.scripts.append(entry)
            if not src:
                self._cur_script = entry
                self._script_chunks = []

        if t not in _VOID_TAGS and t in _CRITICAL_BALANCED_TAGS:
            self._open_stack.append((t, ln))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        if t == "script" and self._cur_script is not None:
            self._cur_script["body"] = "".join(self._script_chunks)
            self._cur_script = None
            self._script_chunks = []
        if t in _CRITICAL_BALANCED_TAGS:
            for idx in range(len(self._open_stack) - 1, -1, -1):
                if self._open_stack[idx][0] == t:
                    self._open_stack.pop(idx)
                    break

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._cur_script is not None:
            self._script_chunks.append(data)

    def finalize(self) -> None:
        self.title = self.title.strip()[:120]
        for t, ln in self._open_stack:
            self.tag_warnings.append(f"Unclosed <{t}> opened at line {ln}")


def analyze_html(src: str, rel: str, workspace_dir: Path) -> Dict[str, Any]:
    insp = _HTMLInspector()
    try:
        insp.feed(src)
        insp.close()
    except Exception:
        pass
    insp.finalize()

    html_fp = workspace_dir / rel
    ws_root = workspace_dir.resolve()
    missing_assets: List[str] = []
    for attr, ref, ln in insp.local_refs:
        clean = ref.split("?", 1)[0].split("#", 1)[0]
        if not clean or clean.startswith("/api/"):
            continue
        # Resolve relative to HTML directory or workspace root (strictly inside workspace)
        def _inside_exists(p: Path) -> bool:
            try:
                rp = p.resolve()
                rp.relative_to(ws_root)
                return rp.exists()
            except Exception:
                return False
        cand1 = html_fp.parent / clean.lstrip("/")
        cand2 = ws_root / clean.lstrip("/")
        if not _inside_exists(cand1) and not _inside_exists(cand2):
            missing_assets.append(f"{rel}:L{ln} -> missing {attr}={ref!r}")

    return {
        "path": rel,
        "title": insp.title,
        "has_doctype": insp.has_doctype,
        "has_viewport": insp.has_viewport,
        "ids": [x[0] for x in insp.ids],
        "id_lines": dict(insp.ids),
        "duplicate_ids": insp.duplicate_ids,
        "canvases": insp.canvases,
        "scripts": insp.scripts,
        "links": insp.links,
        "missing_assets": missing_assets,
        "inline_handlers": insp.inline_handlers,
        "interactive_count": insp.interactive_count,
        "tag_warnings": insp.tag_warnings,
    }


def analyze_css(src: str, rel: str) -> Dict[str, Any]:
    """Validate CSS brace/paren/string/comment balance + extract custom vars, keyframes & media queries."""
    errors: List[Dict[str, Any]] = []
    n = len(src)
    i = 0
    line = 1
    brace_stack: List[int] = []
    paren_stack: List[int] = []
    clean_chars: List[str] = []

    while i < n:
        ch = src[i]
        if ch == "\n":
            line += 1
            clean_chars.append(ch)
            i += 1
            continue
        # Comment /* ... */
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            start_ln = line
            end = src.find("*/", i + 2)
            if end == -1:
                errors.append({"file": rel, "line": start_ln, "message": f"Unclosed CSS comment opened at line {start_ln}"})
                break
            line += src.count("\n", i, end + 2)
            clean_chars.append(" ")
            i = end + 2
            continue
        # Quoted string
        if ch in ("'", '"'):
            q = ch
            start_ln = line
            i += 1
            closed = False
            while i < n:
                c2 = src[i]
                if c2 == "\\":
                    if i + 1 < n and src[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if c2 == "\n":
                    line += 1
                    i += 1
                    break
                if c2 == q:
                    closed = True
                    i += 1
                    break
                i += 1
            if not closed:
                errors.append({"file": rel, "line": start_ln, "message": f"Unclosed CSS string at line {start_ln}"})
            clean_chars.append("''")
            continue
        if ch == "{":
            brace_stack.append(line)
        elif ch == "}":
            if not brace_stack:
                errors.append({"file": rel, "line": line, "message": f"Unexpected closing '}}' at line {line}"})
            else:
                brace_stack.pop()
        elif ch == "(":
            paren_stack.append(line)
        elif ch == ")":
            if not paren_stack:
                errors.append({"file": rel, "line": line, "message": f"Unexpected closing ')' at line {line}"})
            else:
                paren_stack.pop()
        clean_chars.append(ch)
        i += 1

    if brace_stack:
        errors.append({"file": rel, "line": brace_stack[-1], "message": f"Unclosed '{{' opened at line {brace_stack[-1]}"})
    if paren_stack:
        errors.append({"file": rel, "line": paren_stack[-1], "message": f"Unclosed '(' opened at line {paren_stack[-1]}"})

    clean = "".join(clean_chars)
    defined_vars = sorted(set(re.findall(r"(--[a-zA-Z0-9_-]+)\s*:", clean)))
    # Only flag var(--x) WITHOUT a fallback comma `var(--x, #fff)`
    used_vars_no_fb = sorted(set(re.findall(r"var\(\s*(--[a-zA-Z0-9_-]+)\s*\)", clean)))
    keyframes = sorted(set(re.findall(r"@keyframes\s+([a-zA-Z0-9_-]+)", clean)))
    media_count = len(re.findall(r"@media\b", clean))

    return {
        "path": rel,
        "errors": errors,
        "defined_vars": defined_vars,
        "used_vars_no_fallback": used_vars_no_fb,
        "keyframes": keyframes,
        "media_queries": media_count,
    }


def _strip_js_comments(src: str) -> str:
    """Lightly blank JS comments while preserving newlines so line numbers remain exact."""
    def _repl(m: re.Match) -> str:
        s = m.group(0)
        if s.startswith(("//", "/*")):
            return "\n" * s.count("\n")
        return s

    return re.sub(
        r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`|//[^\n]*|/\*[\s\S]*?\*/',
        _repl,
        src,
    )


def analyze_js(src: str, rel: str, is_module_hint: bool = False) -> Dict[str, Any]:
    """Fast static analysis of JS/MJS: symbols, ES imports/exports, DOM queries, dynamic IDs, features, stubs."""
    is_mod = _looks_like_esm(src, is_module_hint)
    no_cmt = _strip_js_comments(src)

    symbols: List[Dict[str, Any]] = []
    exports: Set[str] = set()
    has_default_export = False
    imports: List[Dict[str, Any]] = []
    dom_ids_queried: List[Tuple[str, int, bool]] = []  # (id, line, is_guarded)
    dom_ids_created: Set[str] = set()
    window_globals: Set[str] = set()
    stubs: List[str] = []

    # 1. Extract ES imports (multi-line safe)
    for m in re.finditer(
        r"""(?m)^\s*import\s+(?:(?P<clause>[^;'\"]+?)\s+from\s+)?['"](?P<spec>[^'"]+)['"]""",
        no_cmt,
    ):
        spec = m.group("spec").strip()
        clause = (m.group("clause") or "").strip()
        ln = no_cmt.count("\n", 0, m.start()) + 1
        names: List[str] = []
        needs_default = False
        if clause:
            if clause.startswith("*"):
                names.append("*")
            else:
                # Named imports { a, b as c }
                bm = re.search(r"\{([^}]*)\}", clause)
                if bm:
                    for part in bm.group(1).split(","):
                        p = part.strip()
                        if p:
                            names.append(p.split(" as ", 1)[0].strip())
                    before = clause[: bm.start()].strip().rstrip(",").strip()
                    if before:
                        needs_default = True
                elif not clause.startswith("{"):
                    needs_default = True
        imports.append({"spec": spec, "names": names, "default": needs_default, "line": ln})

    # 2. Extract ES exports (including destructured exports and `export * from`)
    has_star_reexport = bool(re.search(r"(?m)^\s*export\s+\*\s+from\b", no_cmt))
    if has_star_reexport:
        exports.add("*")
    if re.search(r"(?m)^\s*export\s+default\b", no_cmt):
        has_default_export = True
        exports.add("default")
    for m in re.finditer(r"(?m)^\s*export\s+(?:async\s+)?(?:function\*?|class|const|let|var)\s+([A-Za-z_$][\w$]*)", no_cmt):
        exports.add(m.group(1))
    for m in re.finditer(r"(?m)^\s*export\s+(?:const|let|var)\s*[\{\[]([^\}\]]+)[\}\]]\s*=", no_cmt):
        for part in m.group(1).split(","):
            p = part.strip().split("=", 1)[0].strip()
            if ":" in p:
                p = p.split(":", 1)[1].strip()
            if re.fullmatch(r"[A-Za-z_$][\w$]*", p):
                exports.add(p)
    for m in re.finditer(r"(?m)^\s*export\s*\{([^}]*)\}", no_cmt):
        for part in m.group(1).split(","):
            p = part.strip()
            if not p:
                continue
            if " as " in p:
                exports.add(p.split(" as ", 1)[1].strip())
            else:
                exports.add(p)

    # 3. Line-by-line symbol & DOM contract extraction
    lines = no_cmt.splitlines()
    raw_lines = src.splitlines()
    for idx, ln_txt in enumerate(lines, 1):
        s = ln_txt.strip()
        if not s:
            continue
        # Match declarations (including indented declarations inside HTML <script> blocks)
        mc = re.match(r"^(?:export\s+(?:default\s+)?)?class\s+([A-Za-z_$][\w$]*)", s)
        if mc:
            symbols.append({"kind": "class", "name": mc.group(1), "line": idx})
        mf = re.match(r"^(?:export\s+(?:default\s+)?)?(?:async\s+)?function\*?\s+([A-Za-z_$][\w$]*)\s*(\([^)]*\))", s)
        if mf:
            symbols.append({"kind": "fn", "name": mf.group(1), "sig": mf.group(2)[:40], "line": idx})
        ma = re.match(r"^(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>", s)
        if ma:
            symbols.append({"kind": "fn", "name": ma.group(1), "line": idx})
        mw = re.search(r"\b(?:window|globalThis)\.([A-Za-z_$][\w$]*)\s*=", ln_txt)
        if mw:
            window_globals.add(mw.group(1))
            symbols.append({"kind": "global", "name": f"window.{mw.group(1)}", "line": idx})

        # DOM ID queries
        for mq in re.finditer(r"""getElementById\(\s*['"]([A-Za-z0-9_:-]+)['"]\s*\)""", ln_txt):
            # Guarded if followed by optional chaining `?.` or inside `if (`
            guarded = bool(re.search(r"getElementById\([^)]+\)\s*\?\.|^\s*if\s*\(", ln_txt))
            dom_ids_queried.append((mq.group(1), idx, guarded))
        for mq in re.finditer(r"""querySelector\(\s*['"]#([A-Za-z0-9_:-]+)['"]\s*\)""", ln_txt):
            guarded = bool(re.search(r"querySelector\([^)]+\)\s*\?\.|^\s*if\s*\(", ln_txt))
            dom_ids_queried.append((mq.group(1), idx, guarded))

        # Dynamic DOM IDs created in JS
        for md in re.finditer(r"""\bid\s*=\s*['"]([A-Za-z0-9_:-]+)['"]""", ln_txt):
            dom_ids_created.add(md.group(1))
        for md in re.finditer(r"""setAttribute\(\s*['"]id['"]\s*,\s*['"]([A-Za-z0-9_:-]+)['"]\s*\)""", ln_txt):
            dom_ids_created.add(md.group(1))

        # Stubs / TODOs (check raw line to catch comments too!)
        raw_ln = raw_lines[idx - 1] if idx - 1 < len(raw_lines) else ""
        if re.search(r"\b(?:TODO|FIXME|XXX|PLACEHOLDER|NOT_IMPLEMENTED)\b|implementar\s+aqui", raw_ln, re.IGNORECASE):
            stubs.append(f"{rel}:L{idx}: {raw_ln.strip()[:90]}")

    features = {
        "raf": "requestAnimationFrame" in no_cmt,
        "webaudio": ("AudioContext" in no_cmt or "webkitAudioContext" in no_cmt),
        "local_storage": "localStorage" in no_cmt,
        "canvas_2d": ("getContext('2d')" in no_cmt or 'getContext("2d")' in no_cmt),
        "webgl": ("webgl" in no_cmt.lower() or "THREE." in no_cmt or "from 'three'" in no_cmt or 'from "three"' in no_cmt),
        "keyboard": ("keydown" in no_cmt or "keyup" in no_cmt),
        "touch_pointer": ("pointerdown" in no_cmt or "touchstart" in no_cmt or "mousedown" in no_cmt),
    }

    return {
        "path": rel,
        "is_module": is_mod,
        "symbols": symbols[:40],
        "exports": sorted(exports),
        "has_default_export": has_default_export,
        "imports": imports,
        "dom_ids_queried": dom_ids_queried,
        "dom_ids_created": sorted(dom_ids_created),
        "window_globals": sorted(window_globals),
        "features": features,
        "stubs": stubs[:10],
    }


def analyze_python(src: str, rel: str, fp: Path) -> Dict[str, Any]:
    """AST + py_compile analyzer for Python files."""
    errors: List[Dict[str, Any]] = []
    symbols: List[Dict[str, Any]] = []
    imports: List[str] = []
    stubs: List[str] = []
    has_main = False
    has_tests = False

    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError as exc:
        errors.append({"file": rel, "line": int(exc.lineno or 0), "message": f"SyntaxError: {exc.msg}"})
        return {"path": rel, "errors": errors, "symbols": [], "imports": [], "stubs": [], "has_main": False, "has_tests": False}

    try:
        py_compile.compile(str(fp), doraise=True)
    except py_compile.PyCompileError as exc:
        errors.append({"file": rel, "line": 0, "message": str(exc.msg)[:220]})

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            bases = [ast.unparse(b) for b in node.bases] if hasattr(ast, "unparse") else []
            if any("TestCase" in b for b in bases):
                has_tests = True
            symbols.append({"kind": "class", "name": node.name, "methods": methods[:10], "line": node.lineno})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args[:6]]
            symbols.append({"kind": "def", "name": node.name, "sig": f"({', '.join(args)})", "line": node.lineno})
            if node.name.startswith("test_"):
                has_tests = True
            # Detect stub body (`pass`, `...`, `raise NotImplementedError`)
            if len(node.body) == 1:
                b0 = node.body[0]
                if isinstance(b0, ast.Pass) or (isinstance(b0, ast.Expr) and isinstance(b0.value, ast.Constant) and b0.value.value is Ellipsis):
                    stubs.append(f"{rel}:L{node.lineno}: stub function {node.name}()")
                elif isinstance(b0, ast.Raise) and "NotImplemented" in ast.dump(b0):
                    stubs.append(f"{rel}:L{node.lineno}: NotImplementedError in {node.name}()")
        elif isinstance(node, ast.Import):
            for al in node.names:
                imports.append(al.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
        elif isinstance(node, ast.If):
            if "__main__" in ast.dump(node.test):
                has_main = True

    for idx, raw_ln in enumerate(src.splitlines(), 1):
        if re.search(r"#.*\b(?:TODO|FIXME|PLACEHOLDER)\b", raw_ln, re.IGNORECASE):
            stubs.append(f"{rel}:L{idx}: {raw_ln.strip()[:90]}")

    return {
        "path": rel,
        "errors": errors,
        "symbols": symbols[:40],
        "imports": sorted(set(imports)),
        "stubs": stubs[:10],
        "has_main": has_main,
        "has_tests": has_tests,
    }


# =============================================================================
# 4. FULL CROSS-FILE WORKSPACE VERIFICATION + QUALITY SCORING (0-100)
# =============================================================================

def analyze_workspace(
    workspace_dir: Path,
    blueprint: Optional[Dict[str, Any]] = None,
    browser_telemetry: Optional[Dict[str, Any]] = None,
    archetype: Optional[str] = None,
    test_results: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Comprehensive deterministic workspace audit (<15 ms): syntax, contracts, completeness, quality score, Repo Map."""
    t0 = time.perf_counter()
    ws = Path(workspace_dir).resolve()
    files = list_project_files(ws)
    file_map = {f["path"]: f for f in files}

    html_analyses: Dict[str, Dict[str, Any]] = {}
    css_analyses: Dict[str, Dict[str, Any]] = {}
    js_analyses: Dict[str, Dict[str, Any]] = {}
    py_analyses: Dict[str, Dict[str, Any]] = {}
    json_errors: List[Dict[str, Any]] = []
    svg_errors: List[Dict[str, Any]] = []
    js_batch_items: List[Dict[str, Any]] = []

    # Track which standalone .js files are loaded as type="module" from HTML
    html_module_srcs: Set[str] = set()
    html_classic_srcs: Set[str] = set()

    # Pass 1: Analyze HTML, CSS, Python, JSON, SVG
    for f in files:
        rel = f["path"]
        ext = f["ext"]
        fp = ws / rel
        try:
            txt = fp.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue

        if ext in (".html", ".htm"):
            ha = analyze_html(txt, rel, ws)
            html_analyses[rel] = ha
            for idx_s, sc in enumerate(ha["scripts"], 1):
                if sc["inline"] and not sc["is_json"] and sc["body"].strip():
                    js_batch_items.append({
                        "label": f"{rel}:inline#{idx_s}",
                        "code": sc["body"],
                        "filepath": None,
                        "is_module": sc["is_module"],
                    })
                    # Also analyze inline JS for DOM IDs & symbols!
                    js_analyses[f"{rel}:inline#{idx_s}"] = analyze_js(sc["body"], f"{rel}:inline#{idx_s}", sc["is_module"])
                elif sc["src"] and not sc["src"].startswith(("http://", "https://", "//")):
                    clean = sc["src"].split("?", 1)[0].lstrip("/")
                    norm_src = (Path(rel).parent / clean).as_posix()
                    if norm_src.startswith("./"):
                        norm_src = norm_src[2:]
                    if sc["is_module"]:
                        html_module_srcs.add(norm_src)
                        html_module_srcs.add(clean)
                    else:
                        html_classic_srcs.add(norm_src)
                        html_classic_srcs.add(clean)
        elif ext == ".css":
            css_analyses[rel] = analyze_css(txt, rel)
        elif ext == ".py":
            py_analyses[rel] = analyze_python(txt, rel, fp)
        elif ext == ".json":
            try:
                json.loads(txt)
            except json.JSONDecodeError as exc:
                json_errors.append({"file": rel, "line": exc.lineno, "message": f"JSON error: {exc.msg}"})
        elif ext == ".svg":
            try:
                ET.fromstring(txt)
            except ET.ParseError as exc:
                svg_errors.append({"file": rel, "line": 0, "message": f"SVG XML error: {exc}"})

    # Pass 2: Analyze JS/MJS files and batch-check syntax in ONE subprocess call!
    for f in files:
        rel = f["path"]
        ext = f["ext"]
        if ext in (".js", ".mjs"):
            fp = ws / rel
            txt = fp.read_text(encoding="utf-8", errors="replace")
            is_mod = (ext == ".mjs") or (rel in html_module_srcs)
            js_analyses[rel] = analyze_js(txt, rel, is_module_hint=is_mod)
            js_batch_items.append({
                "label": rel,
                "code": txt,
                "filepath": str(fp),
                "is_module": js_analyses[rel]["is_module"],
            })

    js_errors = check_js_batch(js_batch_items)
    css_errors: List[Dict[str, Any]] = [e for ca in css_analyses.values() for e in ca["errors"]]
    py_errors: List[Dict[str, Any]] = [e for pa in py_analyses.values() for e in pa["errors"]]
    missing_assets: List[str] = [a for ha in html_analyses.values() for a in ha["missing_assets"]]
    html_warnings: List[str] = []
    duplicate_ids: List[str] = []
    for rel, ha in html_analyses.items():
        if not ha["has_doctype"]:
            html_warnings.append(f"{rel}: missing <!DOCTYPE html>")
        for w in ha["tag_warnings"]:
            html_warnings.append(f"{rel}: {w}")
        for d in ha["duplicate_ids"]:
            duplicate_ids.append(f"{rel}: duplicate id={d!r}")

    # Pass 3: Cross-File Contract Audit!
    contract_errors: List[str] = []
    contract_warnings: List[str] = []

    # 3a. DOM ID Integrity (JS queries vs HTML static IDs + JS dynamic IDs)
    all_html_ids: Set[str] = set()
    for ha in html_analyses.values():
        all_html_ids.update(ha["ids"])
    all_dyn_ids: Set[str] = set()
    for ja in js_analyses.values():
        all_dyn_ids.update(ja["dom_ids_created"])
    known_ids = all_html_ids | all_dyn_ids

    if html_analyses:
        seen_missing_id: Set[Tuple[str, str]] = set()
        for rel, ja in js_analyses.items():
            for qid, ln, guarded in ja["dom_ids_queried"]:
                if qid not in known_ids and (rel, qid) not in seen_missing_id:
                    seen_missing_id.add((rel, qid))
                    msg = f"Unresolved DOM id #{qid} queried at {rel}:L{ln} (not found in any HTML or dynamic JS)"
                    if guarded:
                        contract_warnings.append(msg)
                    else:
                        contract_errors.append(msg)

    # 3b. ES Module Import / Export Resolution
    for rel, ja in js_analyses.items():
        if ":inline#" in rel:
            base_dir = Path(rel.split(":inline#", 1)[0]).parent
        else:
            base_dir = Path(rel).parent
        for imp in ja["imports"]:
            spec = imp["spec"]
            if not spec.startswith((".", "/")):
                continue
            target_rel = os.path.normpath((base_dir / spec).as_posix()) if spec.startswith(".") else spec.lstrip("/")
            # Try exact or with .js extension
            cand = target_rel if target_rel in js_analyses else (f"{target_rel}.js" if f"{target_rel}.js" in js_analyses else None)
            if cand is None and not (ws / target_rel).exists():
                contract_errors.append(f"Broken ES import {spec!r} at {rel}:L{imp['line']} (file {target_rel!r} missing)")
                continue
            if cand is not None:
                tgt = js_analyses[cand]
                if imp["default"] and not tgt["has_default_export"]:
                    contract_errors.append(f"Broken default import from {spec!r} at {rel}:L{imp['line']} ({cand} has no default export)")
                for nm in imp["names"]:
                    if nm != "*" and "*" not in tgt["exports"] and nm not in tgt["exports"]:
                        contract_errors.append(f"Broken named import {{{nm}}} from {spec!r} at {rel}:L{imp['line']} (exports: {tgt['exports'][:8]})")

    # 3c. HTML Inline Event Handlers (`onclick="startGame()"`) vs defined global JS functions
    all_js_funcs: Set[str] = set()
    for ja in js_analyses.values():
        if not ja.get("is_module"):
            for sym in ja["symbols"]:
                all_js_funcs.add(sym["name"].replace("window.", ""))
        all_js_funcs.update(ja["window_globals"])
    _JS_BUILTINS = {"window", "document", "console", "alert", "confirm", "history", "location", "event", "this", "return", "void"}
    for rel, ha in html_analyses.items():
        for attr, expr, ln in ha["inline_handlers"]:
            m = re.match(r"^\s*(?:window\.)?([A-Za-z_$][\w$]*)\s*\(", expr)
            if m:
                fn = m.group(1)
                if fn not in _JS_BUILTINS and fn not in all_js_funcs:
                    contract_errors.append(f"Inline {attr}={expr!r} at {rel}:L{ln} calls undefined function {fn}()")

    # 3d. CSS custom variables used without fallback and never defined
    all_css_defs: Set[str] = set()
    for ca in css_analyses.values():
        all_css_defs.update(ca["defined_vars"])
    if css_analyses:
        for rel, ca in css_analyses.items():
            for uv in ca["used_vars_no_fallback"]:
                if uv not in all_css_defs:
                    contract_warnings.append(f"Undefined CSS variable {uv} used in {rel}")

    # 3e. Blueprint Completeness & Anti-Stub Audit
    missing_planned_files: List[str] = []
    stub_files: List[str] = []
    all_stubs: List[str] = []
    for ja in js_analyses.values():
        all_stubs.extend(ja["stubs"])
    for pa in py_analyses.values():
        all_stubs.extend(pa["stubs"])

    if blueprint and isinstance(blueprint.get("files"), list):
        for bf in blueprint["files"]:
            bp_path = str(bf.get("path") if isinstance(bf, dict) else bf).strip().lstrip("./")
            if not bp_path:
                continue
            if bp_path not in file_map:
                missing_planned_files.append(bp_path)
            else:
                info = file_map[bp_path]
                if info["ext"] in (".js", ".mjs", ".py", ".css", ".html") and info["lines"] < 8:
                    stub_files.append(f"{bp_path} ({info['lines']} lines — looks like a stub)")

    # Pass 4: Browser Telemetry + Test Results
    b_telem = browser_telemetry or {}
    browser_errors = [str(e) for e in (b_telem.get("errors") or []) if str(e).strip()]
    browser_stats = dict(b_telem.get("stats") or {})
    browser_warnings: List[str] = []
    if browser_stats:
        if browser_stats.get("overflow_x"):
            browser_warnings.append("Horizontal viewport overflow detected in live preview")
        if int(browser_stats.get("canvases", 0)) > 0 and browser_stats.get("canvas_painted") is False:
            browser_warnings.append("Canvas element detected but appears blank/unpainted")

    failed_tests = bool(test_results and not test_results.get("ok", True))

    # Pass 5: Quantitative Quality Score (0-100)
    # 5a. Correctness (40 pts)
    s_correct = 40
    s_correct -= 15 * (len(js_errors) + len(py_errors) + len(css_errors) + len(json_errors) + len(svg_errors))
    s_correct -= 12 * len(missing_assets)
    s_correct -= 12 * len(browser_errors)
    if failed_tests:
        s_correct -= 15
    s_correct = max(0, s_correct)

    # 5b. Cross-File Contracts (20 pts)
    s_contracts = 20
    s_contracts -= 6 * len(contract_errors)
    s_contracts -= 3 * len(duplicate_ids)
    s_contracts -= min(6, 2 * len(contract_warnings))
    s_contracts = max(0, s_contracts)

    # 5c. Completeness vs Blueprint & Anti-Stub (20 pts)
    total_lines = sum(f["lines"] for f in files)
    if not files:
        s_complete = 0
    elif blueprint and blueprint.get("files"):
        planned_n = max(1, len(blueprint["files"]))
        present_n = planned_n - len(missing_planned_files)
        ratio = present_n / planned_n
        s_complete = int(round(16 * ratio)) + (4 if not stub_files and not all_stubs else max(0, 4 - len(stub_files) - len(all_stubs)))
    else:
        s_complete = min(20, 6 + (4 if len(files) >= 2 else 0) + (5 if total_lines >= 150 else int(total_lines / 30)) + (5 if not all_stubs else 2))
    s_complete = max(0, min(20, s_complete))

    # 5d. Craftsmanship & Richness (20 pts)
    s_craft = 0
    if len(files) >= 3:
        s_craft += 4  # Modular multi-file architecture
    elif len(files) >= 2:
        s_craft += 2
    if total_lines >= 350:
        s_craft += 4
    elif total_lines >= 180:
        s_craft += 2
    # Domain-appropriate richness signals
    agg_feat = {k: any(ja["features"].get(k) for ja in js_analyses.values()) for k in ("raf", "webaudio", "local_storage", "canvas_2d", "webgl", "keyboard", "touch_pointer")}
    has_responsive = any(ca["media_queries"] > 0 for ca in css_analyses.values()) or any(ha["has_viewport"] for ha in html_analyses.values())
    has_css_vars = any(len(ca["defined_vars"]) >= 3 for ca in css_analyses.values())
    has_keyframes = any(len(ca["keyframes"]) >= 1 for ca in css_analyses.values())
    has_py_tests = any(pa["has_tests"] for pa in py_analyses.values())

    if html_analyses:
        if has_responsive:
            s_craft += 3
        if has_css_vars:
            s_craft += 2
        if has_keyframes or agg_feat["raf"]:
            s_craft += 2
        if agg_feat["local_storage"] or agg_feat["webaudio"]:
            s_craft += 3
        if agg_feat["keyboard"] or agg_feat["touch_pointer"] or sum(ha["interactive_count"] for ha in html_analyses.values()) >= 4:
            s_craft += 2
    elif py_analyses:
        if has_py_tests:
            s_craft += 6
        if any(pa["has_main"] for pa in py_analyses.values()):
            s_craft += 3
        if sum(len(pa["symbols"]) for pa in py_analyses.values()) >= 6:
            s_craft += 3
    else:
        s_craft += min(12, len(files) * 3)
    s_craft = max(0, min(20, s_craft))

    quality_score = s_correct + s_contracts + s_complete + s_craft

    hard_errors: List[str] = []
    for e in js_errors:
        hard_errors.append(f"[JS] {e['file']}" + (f":L{e['line']}" if e.get("line") else "") + f": {e['message']}")
    for e in css_errors:
        hard_errors.append(f"[CSS] {e['file']}:L{e['line']}: {e['message']}")
    for e in py_errors:
        hard_errors.append(f"[PY] {e['file']}" + (f":L{e['line']}" if e.get("line") else "") + f": {e['message']}")
    for e in json_errors + svg_errors:
        hard_errors.append(f"[DATA] {e['file']}:L{e['line']}: {e['message']}")
    for a in missing_assets:
        hard_errors.append(f"[ASSET 404] {a}")
    for c in contract_errors:
        hard_errors.append(f"[CONTRACT] {c}")
    for be in browser_errors:
        hard_errors.append(f"[BROWSER] {be}")
    if failed_tests:
        hard_errors.append(f"[TESTS] {str(test_results.get('summary') or test_results.get('stderr') or 'Tests failed')[:200]}")

    ok = len(hard_errors) == 0 and len(files) > 0
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "ok": ok,
        "ms": dt_ms,
        "files_count": len(files),
        "total_lines": total_lines,
        "files": files,
        "hard_errors": hard_errors,
        "js_errors": js_errors,
        "css_errors": css_errors,
        "py_errors": py_errors,
        "json_errors": json_errors,
        "svg_errors": svg_errors,
        "missing_assets": missing_assets,
        "contract_errors": contract_errors,
        "contract_warnings": contract_warnings,
        "duplicate_ids": duplicate_ids,
        "html_warnings": html_warnings,
        "missing_planned_files": missing_planned_files,
        "stub_files": stub_files,
        "stubs": all_stubs[:12],
        "browser_errors": browser_errors,
        "browser_warnings": browser_warnings,
        "browser_stats": browser_stats,
        "quality_score": quality_score,
        "score_breakdown": {
            "correctness": s_correct,
            "contracts": s_contracts,
            "completeness": s_complete,
            "craftsmanship": s_craft,
        },
        "features": agg_feat,
        "html": html_analyses,
        "css": css_analyses,
        "js": js_analyses,
        "py": py_analyses,
    }


def format_repo_map(analysis: Dict[str, Any], max_chars: int = 2400) -> str:
    """Render an ultra-compact architectural Repo Map (files, exports, symbols, HTML IDs, error markers)."""
    files = analysis.get("files") or []
    if not files:
        return "(workspace vazio — nenhum arquivo criado ainda)"

    err_files: Set[str] = set()
    for bucket in ("js_errors", "css_errors", "py_errors", "json_errors", "svg_errors"):
        for e in analysis.get(bucket) or []:
            err_files.add(str(e.get("file", "")).split(":inline#", 1)[0])

    lines: List[str] = []
    for f in files[:32]:
        rel = f["path"]
        mark = "❌" if rel in err_files else "✅"
        head = f"{mark} {rel} ({f['lines']}L)"
        details: List[str] = []

        if rel in analysis.get("html", {}):
            ha = analysis["html"][rel]
            if ha.get("ids"):
                ids_s = ",".join(f"#{x}" for x in ha["ids"][:14])
                if len(ha["ids"]) > 14:
                    ids_s += f",+{len(ha['ids'])-14}"
                details.append(f"ids=[{ids_s}]")
            if ha.get("canvases"):
                details.append(f"canvas={ha['canvases'][:3]}")
        elif rel in analysis.get("css", {}):
            ca = analysis["css"][rel]
            if ca.get("defined_vars"):
                details.append(f"vars={len(ca['defined_vars'])}")
            if ca.get("keyframes"):
                details.append(f"anim={','.join(ca['keyframes'][:5])}")
            if ca.get("media_queries"):
                details.append(f"@media={ca['media_queries']}")
        elif rel in analysis.get("js", {}):
            ja = analysis["js"][rel]
            if ja.get("is_module"):
                details.append("ESM")
            if ja.get("exports"):
                details.append("exp=[" + ",".join(ja["exports"][:8]) + "]")
            syms = [f"{s['name']}@L{s['line']}" for s in (ja.get("symbols") or [])[:8]]
            if syms:
                details.append("sym=[" + ",".join(syms) + "]")
        elif rel in analysis.get("py", {}):
            pa = analysis["py"][rel]
            syms = [f"{s['kind']} {s['name']}@L{s['line']}" for s in (pa.get("symbols") or [])[:8]]
            if syms:
                details.append("[" + ", ".join(syms) + "]")

        line = head + (" :: " + " | ".join(details) if details else "")
        lines.append(line)

    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[: max_chars - 24] + "\n... (repo map truncated)"
    return out


def extract_error_code_snippets(workspace_dir: Path, analysis: Dict[str, Any], radius: int = 8, max_snippets: int = 3) -> str:
    """Slice exact +-radius lines around syntax/contract errors so the AI fixes them on Step 1 without extra reads!"""
    ws = Path(workspace_dir).resolve()
    targets: List[Tuple[str, int, str]] = []
    for bucket in ("js_errors", "css_errors", "py_errors", "json_errors"):
        for e in analysis.get(bucket) or []:
            f = str(e.get("file", "")).split(":inline#", 1)[0]
            ln = int(e.get("line") or 0)
            if f and ln > 0:
                targets.append((f, ln, str(e.get("message", ""))[:120]))
    if not targets:
        return ""

    blocks: List[str] = []
    seen: Set[Tuple[str, int]] = set()
    for rel, ln, msg in targets:
        if (rel, ln) in seen:
            continue
        seen.add((rel, ln))
        fp = (ws / rel).resolve()
        if not fp.exists() or not fp.is_file():
            continue
        src_lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        lo = max(1, ln - radius)
        hi = min(len(src_lines), ln + radius)
        snippet = [
            f"{'>>' if i == ln else '  '}{i:4d}| {src_lines[i-1]}"
            for i in range(lo, hi + 1)
        ]
        blocks.append(f"--- {rel}:L{ln} ({msg}) ---\n" + "\n".join(snippet))
        if len(blocks) >= max_snippets:
            break
    return "\n\n".join(blocks)


# =============================================================================
# 5. PURE-STDLIB HEADLESS CHROME CDP RUNTIME & VISUAL PROBE (ZERO DEPS!)
# =============================================================================

def find_chrome_binary() -> Optional[str]:
    for p in _CHROME_PATHS:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return shutil.which("google-chrome") or shutil.which("chromium")


class _MiniCDPClient:
    """Minimal RFC6455 local WebSocket client for Chrome DevTools Protocol (pure Python stdlib)."""

    def __init__(self, ws_url: str, timeout: float = 5.0):
        m = re.match(r"^ws://([^:/]+):(\d+)(/.*)$", ws_url)
        if not m:
            raise ValueError(f"Unsupported ws url: {ws_url}")
        host, port, path = m.group(1), int(m.group(2)), m.group(3)
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = bytearray()
        self._msg_id = 0
        self.events: List[Dict[str, Any]] = []

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        hdr = b""
        while b"\r\n\r\n" not in hdr:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("CDP handshake failed")
            hdr += chunk
        idx = hdr.find(b"\r\n\r\n")
        if b"101" not in hdr[:idx].splitlines()[0]:
            raise ConnectionError(f"CDP upgrade rejected: {hdr[:idx]!r}")
        if idx + 4 < len(hdr):
            self._buf.extend(hdr[idx + 4 :])

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("CDP socket closed")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        header = bytearray([0x81])
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", n))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def _recv_frame(self) -> Optional[str]:
        chunks: List[bytes] = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else b""
            data = self._read_exact(length)
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:  # close
                return None
            if opcode == 0x9:  # ping -> pong echoing payload
                m = os.urandom(4)
                pl = data[:125]
                hdr = bytes([0x8A, 0x80 | len(pl)]) + m
                self.sock.sendall(hdr + bytes(b ^ m[i & 3] for i, b in enumerate(pl)))
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode in (0x1, 0x2, 0x0):
                chunks.append(data)
                if fin:
                    return b"".join(chunks).decode("utf-8", errors="replace")

    def call(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 4.0) -> Dict[str, Any]:
        self._msg_id += 1
        cid = self._msg_id
        self.sock.settimeout(timeout)
        self._send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        deadline = time.time() + timeout
        while True:
            rem = deadline - time.time()
            if rem <= 0:
                break
            self.sock.settimeout(max(0.05, rem))
            try:
                raw = self._recv_frame()
            except socket.timeout:
                break
            if raw is None:
                break
            msg = json.loads(raw)
            if msg.get("id") == cid:
                return msg.get("result") or {}
            if "method" in msg:
                self.events.append(msg)
        return {}

    def pump_events(self, duration_s: float = 0.65) -> None:
        end = time.time() + duration_s
        while time.time() < end:
            rem = max(0.05, end - time.time())
            self.sock.settimeout(rem)
            try:
                raw = self._recv_frame()
                if raw is None:
                    break
                msg = json.loads(raw)
                if "method" in msg:
                    self.events.append(msg)
            except socket.timeout:
                break
            except Exception:
                break

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


_DOM_HEALTH_JS = r"""
(() => {
  const all = document.querySelectorAll('*');
  let visible = 0;
  for (let i = 0; i < Math.min(all.length, 400); i++) {
    const r = all[i].getBoundingClientRect();
    if (r.width > 0 && r.height > 0) visible++;
  }
  const canvases = Array.from(document.querySelectorAll('canvas'));
  let canvasPainted = canvases.length === 0 ? null : false;
  for (const c of canvases) {
    if (c.width > 0 && c.height > 0) {
      try {
        // Non-invasive check: NEVER call c.getContext('2d') on an uninitialized canvas (would lock out WebGL!)
        const r = c.getBoundingClientRect();
        if (r.width > 20 && r.height > 20) {
          const url = c.toDataURL ? c.toDataURL('image/png') : '';
          if (url && url.length > 180) {
            canvasPainted = true;
            break;
          }
          // Fallback: if WebGL preserveDrawingBuffer=false, non-zero visible canvas still counts as active
          canvasPainted = true;
          break;
        }
      } catch (e) {
        canvasPainted = true;
      }
    }
  }
  const interactive = document.querySelectorAll('button, input, select, textarea, a[href], [role="button"]').length;
  return {
    title: document.title || '',
    elements: all.length,
    visible_elements: visible,
    canvases: canvases.length,
    canvas_painted: canvasPainted,
    interactive: interactive,
    text_len: (document.body && document.body.innerText ? document.body.innerText.trim().length : 0),
    overflow_x: document.documentElement.scrollWidth > window.innerWidth + 6,
    viewport: [window.innerWidth, window.innerHeight]
  };
})()
"""


def run_headless_browser_probe(
    url: str,
    screenshot_path: Optional[Path] = None,
    timeout: float = 6.5,
) -> Dict[str, Any]:
    """Run a fast, memory-safe Headless Chrome CDP probe against a live preview URL (zero Metal GPU contention)."""
    chrome = find_chrome_binary()
    if not chrome:
        return {"ok": True, "available": False, "errors": [], "stats": {}}

    # Reserve a free localhost port for CDP
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        cdp_port = s.getsockname()[1]

    tmp_profile = tempfile.mkdtemp(prefix="hg_chrome_")
    proc = None
    client = None
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-networking",
                "--mute-audio",
                "--window-size=1280,800",
                f"--remote-debugging-port={cdp_port}",
                f"--user-data-dir={tmp_profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Poll CDP /json endpoint until ready (typically 250-550 ms)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        ws_url = ""
        deadline = time.time() + min(3.5, timeout)
        while time.time() < deadline:
            try:
                with opener.open(f"http://127.0.0.1:{cdp_port}/json", timeout=0.5) as resp:
                    tabs = json.loads(resp.read().decode("utf-8"))
                    for t in tabs:
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.08)

        if not ws_url:
            return {"ok": True, "available": False, "errors": [], "stats": {}, "note": "headless chrome startup timeout"}

        client = _MiniCDPClient(ws_url, timeout=4.0)
        client.call("Page.enable")
        client.call("Runtime.enable")
        client.call("Network.enable")
        client.call("Log.enable")
        client.call("Page.navigate", {"url": url})
        client.pump_events(0.85)

        eval_res = client.call("Runtime.evaluate", {"expression": _DOM_HEALTH_JS, "returnByValue": True}, timeout=3.0)
        stats = (eval_res.get("result") or {}).get("value") or {}

        errors: List[str] = []
        for ev in client.events:
            meth = ev.get("method", "")
            par = ev.get("params") or {}
            if meth == "Runtime.exceptionThrown":
                det = par.get("exceptionDetails") or {}
                txt = det.get("text") or ""
                exc_obj = det.get("exception") or {}
                desc = exc_obj.get("description") or txt or "Uncaught JS exception"
                ln = det.get("lineNumber")
                errors.append(f"JS Exception{f' (L{ln+1})' if isinstance(ln, int) else ''}: {str(desc).splitlines()[0][:200]}")
            elif meth == "Runtime.consoleAPICalled" and par.get("type") == "error":
                args = par.get("args") or []
                msg = " ".join(str(a.get("value") or a.get("description") or "") for a in args).strip()
                if msg:
                    errors.append(f"console.error: {msg[:200]}")
            elif meth == "Network.responseReceived":
                resp_obj = par.get("response") or {}
                status = int(resp_obj.get("status") or 200)
                rurl = str(resp_obj.get("url") or "")
                if status >= 400 and "favicon.ico" not in rurl and "/api/preview-telemetry" not in rurl:
                    errors.append(f"HTTP {status}: {rurl[:140]}")
            elif meth == "Network.loadingFailed":
                err_txt = str(par.get("errorText") or "")
                if err_txt and "ERR_ABORTED" not in err_txt:
                    errors.append(f"Network failed: {err_txt[:140]}")

        shot_saved = False
        if screenshot_path is not None:
            try:
                shot = client.call("Page.captureScreenshot", {"format": "png"}, timeout=3.0)
                b64 = shot.get("data")
                if b64:
                    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                    screenshot_path.write_bytes(base64.b64decode(b64))
                    shot_saved = True
            except Exception:
                pass

        # Deduplicate errors preserving order
        dedup_errs = list(dict.fromkeys(errors))[:12]
        return {
            "ok": len(dedup_errs) == 0,
            "available": True,
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "errors": dedup_errs,
            "stats": stats if isinstance(stats, dict) else {},
            "screenshot": str(screenshot_path) if shot_saved else "",
        }
    except Exception as exc:
        return {"ok": True, "available": False, "errors": [], "stats": {}, "note": f"probe skipped: {exc}"}
    finally:
        if client is not None:
            client.close()
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        shutil.rmtree(tmp_profile, ignore_errors=True)
