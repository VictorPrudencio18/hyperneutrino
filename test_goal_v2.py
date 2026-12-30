#!/usr/bin/env python3
"""Comprehensive Unit & Integration Test Suite for HyperGoal-M1 v2."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
import urllib.request
import zipfile
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from hyper_neutrino.goal_analyzer import (
    analyze_workspace,
    check_js_batch,
    detect_archetype,
    extract_error_code_snippets,
    format_repo_map,
    run_headless_browser_probe,
)
from hyper_neutrino.goal_snapshots import SnapshotManager
from hyper_neutrino.goal_studio import GoalStudioServer
from hyper_neutrino.goal_agent import (
    WorkspaceToolbox,
    _extract_json_object,
    _extract_leaked_tool_call,
    _normalize_blueprint,
    _select_iteration_effort,
)


class TestGoalAnalyzer(unittest.TestCase):
    def test_archetype_detection(self):
        self.assertEqual(detect_archetype("Crie um jogo arcade 2D neon de nave com chefes")[0], "web_game")
        self.assertEqual(detect_archetype("Construa um FPS 3D com WebGL e mira")[0], "web_3d")
        self.assertEqual(detect_archetype("Faça um sintetizador WebAudio polifônico com osciloscópio")[0], "creative_sim")
        self.assertEqual(detect_archetype("App fullstack com backend Python, API REST e SQLite")[0], "fullstack_py")
        self.assertEqual(detect_archetype("Dashboard financeiro interativo em HTML/CSS/JS")[0], "web_app")
        self.assertEqual(detect_archetype("Crie uma biblioteca Python CLI para algoritmos de grafos")[0], "python_app")
        self.assertEqual(detect_archetype("CLI em Rust com cargo para compressão rápida")[0], "native_app")

    def test_js_classic_and_esm_syntax(self):
        errs = check_js_batch([
            {"label": "ok_classic.js", "code": "const x = 1 + 2;\nfunction f(a) { return a * x; }\n", "filepath": None, "is_module": False},
            {"label": "bad_classic.js", "code": "const a = 1;\nconst b = ;\n", "filepath": None, "is_module": False},
            {"label": "ok_esm.mjs", "code": "import { foo } from './bar.js';\nexport const y = foo() + 1;\nexport default class C {}\n", "filepath": None, "is_module": True},
            {"label": "bad_esm.mjs", "code": "export const z = ;\n", "filepath": None, "is_module": True},
        ])
        bad_files = {e["file"]: e for e in errs}
        self.assertNotIn("ok_classic.js", bad_files)
        self.assertNotIn("ok_esm.mjs", bad_files)
        self.assertIn("bad_classic.js", bad_files)
        self.assertIn("bad_esm.mjs", bad_files)
        self.assertEqual(bad_files["bad_classic.js"]["line"], 2)

    def test_cross_file_contracts_and_quality_score(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "index.html").write_text(
                '<!doctype html><html><head><meta name="viewport" content="width=device-width"><link rel="stylesheet" href="style.css"></head>'
                '<body><canvas id="gameCanvas" width="300" height="200"></canvas><button id="startBtn" onclick="missingFn()">Play</button>'
                '<script type="module" src="main.js"></script></body></html>',
                encoding="utf-8",
            )
            (ws / "style.css").write_text(
                ":root { --bg: #070b14; --accent: #38bdf8; --ok: #34d399; }\n"
                "body { background: var(--bg); color: var(--undefined-var); }\n"
                "@keyframes pulse { from{opacity:1} to{opacity:.5} }\n"
                "@media (max-width: 600px) { body { font-size: 14px; } }\n",
                encoding="utf-8",
            )
            (ws / "helper.js").write_text("export function realExport() { return 42; }\n", encoding="utf-8")
            (ws / "main.js").write_text(
                "import { realExport, ghostExport } from './helper.js';\n"
                "const c = document.getElementById('gameCanvas');\n"
                "const g = document.getElementById('ghostElement');\n"
                "const dyn = document.createElement('div'); dyn.id = 'dynCreated';\n"
                "const okDyn = document.getElementById('dynCreated');\n"
                "console.log(realExport(), ghostExport, c, g, okDyn);\n",
                encoding="utf-8",
            )

            an = analyze_workspace(ws)
            self.assertFalse(an["ok"])
            joined = "\n".join(an["contract_errors"])
            self.assertIn("#ghostElement", joined)
            self.assertNotIn("#dynCreated", joined)
            self.assertIn("ghostExport", joined)
            self.assertIn("missingFn", joined)
            self.assertTrue(any("--undefined-var" in w for w in an["contract_warnings"]))

            rmap = format_repo_map(an)
            self.assertIn("index.html", rmap)
            self.assertIn("#gameCanvas", rmap)
            self.assertIn("realExport", rmap)

    def test_error_snippet_extraction(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "broken.py").write_text("x = 1\ny = 2\ndef bad(:\n    pass\n", encoding="utf-8")
            an = analyze_workspace(ws)
            self.assertFalse(an["ok"])
            snip = extract_error_code_snippets(ws, an)
            self.assertIn("broken.py:L3", snip)
            self.assertIn(">>   3| def bad(:", snip)


class TestSnapshotsAndStudio(unittest.TestCase):
    def test_snapshot_diff_rollback_and_best_green(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "a.txt").write_text("hello\nworld\n", encoding="utf-8")
            sm = SnapshotManager(ws)
            s1 = sm.create("v1", iteration=1, quality_score=80, ok=True, error_count=0)
            (ws / "a.txt").write_text("hello\nhypergoal\n", encoding="utf-8")
            (ws / "extra.txt").write_text("temporary\n", encoding="utf-8")
            s2 = sm.create("v2_broken", iteration=2, quality_score=40, ok=False, error_count=2)

            diff = sm.diff_with_workspace(s1["id"])
            self.assertIn("-world", diff)
            self.assertIn("+hypergoal", diff)

            best = sm.best_green_snapshot()
            self.assertEqual(best["id"], s1["id"])

            rb = sm.rollback(s1["id"])
            self.assertTrue(rb["ok"])
            self.assertEqual((ws / "a.txt").read_text(encoding="utf-8"), "hello\nworld\n")
            self.assertFalse((ws / "extra.txt").exists())

    def test_studio_api_export_and_headless_cdp_probe(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            (ws / "index.html").write_text(
                '<!doctype html><html><head><title>Neon Test</title></head><body style="margin:0;background:#111;color:#fff">'
                '<h1>Hello Studio</h1><canvas id="cv" width="200" height="120"></canvas><button id="btn">Go</button>'
                '<script>const ctx=document.getElementById("cv").getContext("2d");ctx.fillStyle="#38bdf8";ctx.fillRect(10,10,120,80);</script>'
                '</body></html>',
                encoding="utf-8",
            )
            import socket as _sock
            with _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM) as _s:
                _s.bind(("127.0.0.1", 0))
                free_port = _s.getsockname()[1]
            studio = GoalStudioServer(ws, goal="Test Goal", max_iters=5, port=free_port)
            url = studio.start()
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                # Check state + zip export
                with opener.open(f"{url}/api/state", timeout=3) as r:
                    st = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(st["goal"], "Test Goal")
                with opener.open(f"{url}/api/export.zip", timeout=3) as r:
                    zdata = r.read()
                    with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
                        names = zf.namelist()
                        self.assertTrue(any(n.endswith("index.html") for n in names))

                # Real Headless Chrome CDP probe + PNG screenshot!
                shot = ws / ".hypergoal" / "screenshots" / "test.png"
                probe = run_headless_browser_probe(f"{url}/preview/", screenshot_path=shot)
                if probe.get("available"):
                    self.assertTrue(probe["ok"], f"Unexpected browser errors: {probe.get('errors')}")
                    self.assertEqual(probe["stats"].get("title"), "Neon Test")
                    self.assertTrue(probe["stats"].get("canvas_painted"), f"Canvas should be painted: {probe['stats']}")
                    self.assertTrue(shot.exists() and shot.stat().st_size > 500)
            finally:
                studio.stop()


class TestToolboxAndHelpers(unittest.TestCase):
    def test_native_write_edit_fuzzy_line_and_http_test(self):
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            tb = WorkspaceToolbox(ws, studio=None, enable_headless=False)

            # Native write_file
            r1 = tb.execute_tool("write_file", {
                "path": "app.py",
                "content": "def greet(name):\n    return f'Hi {name}'\n\nprint(greet('M1'))\n",
            })
            self.assertTrue(r1.ok)

            # Native edit_file with whitespace-normalized fuzzy match
            r2 = tb.execute_tool("edit_file", {
                "path": "app.py",
                "old": "return f'Hi {name}'",
                "new": "    return f'Hello {name}!'",
            })
            self.assertTrue(r2.ok, r2.err)
            self.assertIn("Hello {name}!", (ws / "app.py").read_text(encoding="utf-8"))

            # Line-range batch edit
            r3 = tb.execute_tool("edit_file", {
                "path": "app.py",
                "start_line": 4,
                "end_line": 4,
                "new": "if __name__ == '__main__':\n    print(greet('HyperGoal'))\n",
            })
            self.assertTrue(r3.ok, r3.err)

            # read_symbol + run
            sym_txt = tb.read_symbol("app.py", "greet")
            self.assertIn("def greet", sym_txt)
            run_r = tb.run(f"{sys.executable} app.py")
            self.assertTrue(run_r["ok"])
            self.assertIn("Hello HyperGoal!", run_r["stdout"])

            # Real http_test against a mini Python HTTP server!
            tb.write(
                "mini_srv.py",
                "import os, json\nfrom http.server import HTTPServer, BaseHTTPRequestHandler\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def log_message(self, *a): pass\n"
                "    def do_GET(self):\n"
                "        body = json.dumps({'status':'ok','path':self.path}).encode()\n"
                "        self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(body)\n"
                "HTTPServer(('127.0.0.1', int(os.environ['PORT'])), H).serve_forever()\n",
            )
            ht = tb.http_test(f"{sys.executable} mini_srv.py", [{"method": "GET", "path": "/api/ping", "expect_status": 200, "expect_contains": "ok"}], startup_wait=0.5)
            self.assertTrue(ht["ok"], ht)

            # finish() blocked on syntax error, then passes when fixed!
            tb.write("bad.py", "def broken(:\n  pass\n")
            fin_bad = tb.finish("done")
            self.assertFalse(fin_bad["ok"])
            self.assertTrue(fin_bad.get("blocked"))
            tb.rm("bad.py")
            fin_ok = tb.finish("Tudo pronto")
            self.assertTrue(fin_ok["ok"], fin_ok)

    def test_helpers_and_adaptive_effort(self):
        from hyper_neutrino.engine import NeutrinoStreamParser

        tc = _extract_leaked_tool_call('Here: {"name":"write_file","args":{"path":"a.js","content":"const x=1;"}}', 1)
        self.assertIsNotNone(tc)
        self.assertEqual(tc["function"]["name"], "write_file")

        # Verify live tool_delta streaming emits tool name + path + content deltas in real time!
        p = NeutrinoStreamParser(emit_tool_deltas=True)
        evs = p.feed('<|message_model|>write_file<|content_invoke_tool_json|>{"name":"write_file","args":{"path":"js/entities.js","content":"const a = 1;\\nconst b = 2;"}}<|end_message|>')
        tdeltas = [v for k, v in evs if k == "tool_delta"]
        tcalls = [v for k, v in evs if k == "tool_call"]
        self.assertTrue(any("\x00TOOL:write_file\x00" in d for d in tdeltas))
        self.assertTrue(any("js/entities.js" in d for d in tdeltas))
        self.assertEqual(len(tcalls), 1)

        bp = _normalize_blueprint(_extract_json_object('{"project_name":"Neon"}'), "Crie um jogo", "web_game", [])
        self.assertEqual(bp["project_name"], "Neon")
        self.assertTrue(len(bp["files"]) >= 3)
        self.assertTrue(len(bp["milestones"]) >= 2)

        self.assertEqual(_select_iteration_effort("auto", turbo=True, phase="build", has_errors=False, stall_count=0), "none")
        self.assertEqual(_select_iteration_effort("auto", turbo=False, phase="build", has_errors=False, stall_count=0), "minimal")
        self.assertEqual(_select_iteration_effort("auto", turbo=True, phase="fix", has_errors=True, stall_count=0), "low")
        self.assertEqual(_select_iteration_effort("auto", turbo=True, phase="fix", has_errors=True, stall_count=2), "medium")


if __name__ == "__main__":
    unittest.main(verbosity=2)
