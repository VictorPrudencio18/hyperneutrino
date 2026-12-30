#!/usr/bin/env python3
"""HyperGoal-M1 v2 Live Autonomous Engineering Studio Server.

Zero-dependency multi-threaded HTTP + Server-Sent Events (SSE) Engineering Command Center:
- Left Pane: Live `<iframe>` preview (Desktop / Tablet / Mobile viewport switcher) with
  instant auto-reload on every file write/edit, live Visual/Layout/Canvas/FPS Health Strip,
  expandable Runtime Console drawer, and 1-click `.zip` project export!
- Non-intrusive Preview Telemetry Bridge (injected ONLY into served HTML, never modifies disk!):
  captures `window.onerror`, `unhandledrejection`, `console.error`, `console.warn`,
  broken resources/404 `fetch()`, horizontal overflow, canvas painted-pixel check, and live FPS!
- Right Pane (5 Live Tabs):
  1. Ao Vivo     — Milestone progress, streaming Chain-of-Thought, tool/critic cards
  2. Arquitetura — Live Blueprint (Vision, Design System color swatches, Module Graph, Contracts, Blackboard)
  3. Arquivos    — Workspace file explorer with syntax badges + live code viewer
  4. Qualidade   — Quantitative Quality Score (0-100) breakdown + Contract & Runtime Audit diagnostics
  5. Versões     — Snapshot timeline, colorized Unified Diff viewer, 1-click Rollback & Screenshots
- Bottom Command Bar: Human-in-the-Loop live steering (with quick upgrade chips & post-completion wakeup!).
"""
from __future__ import annotations

import io
import json
import mimetypes
import queue
import socket
import threading
import time
import urllib.parse
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("image/svg+xml", ".svg")

_IGNORED_DIRS = frozenset({
    ".git", ".hypergoal", "__pycache__", "node_modules", ".venv", "venv",
    "dist", "build", ".next", ".cache", "target", ".pytest_cache",
})

# Non-intrusive deep telemetry bridge injected ONLY into live preview HTML responses
_PREVIEW_TELEMETRY_SNIPPET = r"""
<script data-hypergoal-bridge="1">
(function(){
  if (window.__hgBridgeInstalled) return;
  window.__hgBridgeInstalled = true;
  var errs = [];
  var warns = [];
  var measuredFps = 0;

  function checkCanvasPainted() {
    var canvases = document.querySelectorAll("canvas");
    if (!canvases.length) return null;
    for (var i = 0; i < canvases.length; i++) {
      var c = canvases[i];
      if (c.width > 0 && c.height > 0) {
        try {
          var r = c.getBoundingClientRect();
          if (r.width > 20 && r.height > 20) return true;
        } catch (e) { return true; }
      }
    }
    return false;
  }

  function send(extra) {
    try {
      var all = document.querySelectorAll("*");
      var vis = 0;
      for (var i = 0; i < Math.min(all.length, 300); i++) {
        var r = all[i].getBoundingClientRect();
        if (r.width > 0 && r.height > 0) vis++;
      }
      var payload = {
        url: location.pathname,
        title: document.title || "",
        errors: errs.slice(-14),
        warnings: warns.slice(-10),
        elements: all.length,
        visible_elements: vis,
        canvases: document.querySelectorAll("canvas").length,
        canvas_painted: checkCanvasPainted(),
        interactive: document.querySelectorAll("button,input,select,textarea,a[href],[role='button']").length,
        overflow_x: (document.documentElement.scrollWidth > window.innerWidth + 6),
        fps: measuredFps,
        text_len: (document.body && document.body.innerText ? document.body.innerText.trim().length : 0),
        ts: Date.now()
      };
      if (extra) Object.assign(payload, extra);
      fetch("/api/preview-telemetry", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(payload),
        keepalive: true
      }).catch(function(){});
    } catch (e) {}
  }

  window.addEventListener("error", function(ev) {
    if (ev && ev.target && ev.target !== window) {
      var tag = (ev.target.tagName || "RESOURCE").toLowerCase();
      var src = ev.target.src || ev.target.href || "";
      if (src && src.indexOf("favicon.ico") === -1) {
        errs.push("ResourceError <" + tag + ">: failed to load " + src.slice(0, 140));
        send();
      }
      return;
    }
    errs.push("Error: " + (ev.message || "unknown") + (ev.lineno ? " (L" + ev.lineno + ")" : ""));
    send();
  }, true);

  window.addEventListener("unhandledrejection", function(ev) {
    errs.push("UnhandledRejection: " + String(ev.reason || "unknown").slice(0, 200));
    send();
  });

  var origErr = console.error;
  console.error = function() {
    try {
      errs.push("console.error: " + Array.from(arguments).map(String).join(" ").slice(0, 220));
      send();
    } catch (e) {}
    return origErr.apply(console, arguments);
  };
  var origWarn = console.warn;
  console.warn = function() {
    try {
      warns.push(Array.from(arguments).map(String).join(" ").slice(0, 180));
    } catch (e) {}
    return origWarn.apply(console, arguments);
  };

  if (typeof window.fetch === "function") {
    var origFetch = window.fetch;
    window.fetch = function(input, init) {
      var u = typeof input === "string" ? input : (input && input.url ? input.url : "");
      return origFetch.apply(this, arguments).then(function(resp) {
        if (resp && resp.status >= 400 && u.indexOf("/api/preview-telemetry") === -1) {
          errs.push("HTTP " + resp.status + " on fetch(" + u.slice(0, 120) + ")");
          send();
        }
        return resp;
      });
    };
  }

  window.addEventListener("load", function() {
    var frames = 0, t0 = performance.now();
    function tick(now) {
      frames++;
      if (now - t0 >= 550) {
        measuredFps = Math.round((frames * 1000) / Math.max(1, now - t0));
        send();
      } else {
        requestAnimationFrame(tick);
      }
    }
    setTimeout(function(){ send(); requestAnimationFrame(tick); }, 300);
    setTimeout(function(){ send(); }, 1600);
  });
})();
</script>
"""

_PLACEHOLDER_HTML = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>HyperGoal-M1 v2 · Arquitetando projeto...</title>
<style>
  body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
         background: radial-gradient(circle at 20% 20%, #172554, #070b14 70%); color:#e2e8f0;
         font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Inter, sans-serif; }
  .card { max-width:480px; padding:34px; border-radius:20px; background:rgba(15,23,42,.76);
          border:1px solid rgba(56,189,248,.28); box-shadow:0 24px 64px rgba(0,0,0,.5); text-align:center; }
  .ring { width:52px; height:52px; border:3px solid rgba(56,189,248,.18); border-top-color:#38bdf8;
          border-right-color:#a855f7; border-radius:50%; margin:0 auto 20px; animation:s .95s linear infinite; }
  @keyframes s { to { transform:rotate(360deg); } }
  h2 { margin:0 0 10px; font-size:20px; color:#f8fafc; letter-spacing:-.2px; }
  p { margin:0; color:#94a3b8; font-size:14px; line-height:1.55; }
  .badge { display:inline-block; margin-top:16px; padding:4px 12px; border-radius:999px;
           background:rgba(56,189,248,.12); border:1px solid rgba(56,189,248,.3); color:#7dd3fc; font-size:12px; font-weight:600; }
</style>
</head>
<body>
  <div class="card">
    <div class="ring"></div>
    <h2>HyperGoal-M1 v2 · Arquiteto em Ação</h2>
    <p>Projetando a arquitetura modular, contratos de interface e marcos de engenharia. Assim que o primeiro <code>index.html</code> for criado, o preview aparecerá e atualizará aqui ao vivo!</p>
    <div class="badge">⚡ Super Engine v2 · Metal 4</div>
  </div>
</body>
</html>"""

_STUDIO_HTML = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>HyperGoal-M1 v2 · Autonomous Engineering Studio</title>
<style>
  :root {
    --bg:#060912; --panel:#0c1322; --panel2:#111c33; --panel3:#090f1d;
    --border:rgba(148,163,184,.16); --text:#e2e8f0; --dim:#94a3b8;
    --cyan:#38bdf8; --green:#34d399; --amber:#fbbf24; --red:#f87171; --purple:#c084fc; --indigo:#818cf8;
  }
  * { box-sizing:border-box; }
  html,body { margin:0; height:100%; background:var(--bg); color:var(--text);
              font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",Inter,sans-serif; overflow:hidden; }
  .app { display:grid; grid-template-columns: 1.22fr 0.98fr; grid-template-rows: 54px 1fr; height:100vh; }

  header { grid-column:1 / -1; display:flex; align-items:center; justify-content:space-between;
           padding:0 14px; background:linear-gradient(90deg,#0b1222,#0f172a); border-bottom:1px solid var(--border); gap:10px; }
  .brand { display:flex; align-items:center; gap:9px; font-weight:800; font-size:13.5px; letter-spacing:.2px; white-space:nowrap; }
  .dot { width:10px; height:10px; border-radius:50%; background:var(--green); box-shadow:0 0 12px var(--green); animation:pulse 1.8s infinite; }
  .dot.paused { background:var(--amber); box-shadow:0 0 10px var(--amber); animation:none; }
  .dot.done { background:var(--cyan); box-shadow:0 0 10px var(--cyan); animation:none; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.45} }
  .phase-tag { padding:3px 9px; border-radius:6px; font-size:11px; font-weight:700; text-transform:uppercase;
               letter-spacing:.5px; background:rgba(129,140,248,.16); border:1px solid rgba(129,140,248,.38); color:#c7d2fe; }
  .goal-title { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:12.5px; color:#cbd5e1; }
  .metrics { display:flex; align-items:center; gap:7px; font-size:11.5px; color:var(--dim); white-space:nowrap; }
  .pill { padding:4px 9px; border-radius:999px; background:rgba(56,189,248,.11); border:1px solid rgba(56,189,248,.26); color:#bae6fd; font-weight:600; }
  .pill.good { background:rgba(52,211,153,.13); border-color:rgba(52,211,153,.35); color:#a7f3d0; }
  .pill.warn { background:rgba(251,191,36,.13); border-color:rgba(251,191,36,.35); color:#fde68a; }
  .pill.err { background:rgba(248,113,113,.15); border-color:rgba(248,113,113,.38); color:#fecaca; }
  .btn { border:1px solid var(--border); background:var(--panel2); color:var(--text); border-radius:7px;
         padding:5px 9px; font-size:11.5px; cursor:pointer; transition:.15s; font-weight:500; }
  .btn:hover { border-color:var(--cyan); color:#fff; background:#162442; }
  .btn.active { border-color:var(--cyan); background:rgba(56,189,248,.18); color:#e0f2fe; }
  .btn.danger:hover { border-color:var(--red); color:#fecaca; }
  .btn.sm { padding:3px 7px; font-size:11px; }

  /* Left: Live Preview */
  .left { display:flex; flex-direction:column; border-right:1px solid var(--border); min-width:0; min-height:0; }
  .preview-bar { display:flex; align-items:center; gap:6px; padding:7px 10px; background:var(--panel); border-bottom:1px solid var(--border); }
  .url-box { flex:1; background:#060912; border:1px solid var(--border); border-radius:7px; padding:5px 9px;
             color:#cbd5e1; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11.5px; min-width:80px; }
  .health-strip { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:5px 11px;
                  background:var(--panel3); border-bottom:1px solid var(--border); font-size:11px; color:var(--dim); }
  .health-items { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  .hstat { display:inline-flex; align-items:center; gap:4px; }
  .preview-wrap { flex:1; display:flex; align-items:center; justify-content:center; background:#03060c; position:relative; overflow:hidden; }
  iframe#preview { width:100%; height:100%; border:none; background:#fff; transition:width .22s ease, height .22s ease; }
  iframe#preview.tablet { width:768px; max-width:96%; height:95%; border-radius:14px; box-shadow:0 20px 60px rgba(0,0,0,.65); border:2px solid rgba(148,163,184,.25); }
  iframe#preview.mobile { width:390px; height:94%; border-radius:22px; box-shadow:0 20px 60px rgba(0,0,0,.65); border:2px solid rgba(148,163,184,.28); }
  .err-banner { display:none; padding:7px 12px; background:rgba(248,113,113,.14); border-top:1px solid rgba(248,113,113,.35);
                color:#fecaca; font-size:11.5px; font-family:ui-monospace,monospace; max-height:92px; overflow:auto; white-space:pre-wrap; }

  /* Right: Command Center */
  .right { display:flex; flex-direction:column; min-width:0; min-height:0; background:var(--panel); }
  .tabs { display:flex; gap:2px; padding:7px 10px 0; border-bottom:1px solid var(--border); background:var(--panel); overflow-x:auto; }
  .tab { padding:7px 10px; font-size:11.5px; font-weight:600; color:var(--dim); border:none; background:none; cursor:pointer;
         border-bottom:2px solid transparent; white-space:nowrap; }
  .tab:hover { color:#e2e8f0; }
  .tab.active { color:var(--cyan); border-bottom-color:var(--cyan); }
  .pane { flex:1; overflow:auto; padding:11px; display:none; flex-direction:column; gap:10px; min-height:0; }
  .pane.active { display:flex; }

  .card { background:var(--panel2); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .card-hdr { display:flex; justify-content:space-between; align-items:center; font-size:12px; font-weight:700; margin-bottom:7px; color:#f1f5f9; }
  .pbar { height:6px; border-radius:999px; background:rgba(148,163,184,.16); overflow:hidden; margin:5px 0 8px; }
  .pbar > div { height:100%; background:linear-gradient(90deg,var(--cyan),var(--green)); transition:width .3s ease; }

  .step { display:flex; align-items:flex-start; gap:7px; font-size:12px; padding:3px 0; color:#cbd5e1; line-height:1.35; }
  .step.done { color:#86efac; }
  .step.in_progress { color:#38bdf8; font-weight:600; }
  .step.failed { color:#fca5a5; }

  .feed { display:flex; flex-direction:column; gap:7px; }
  .ev { background:var(--panel2); border:1px solid var(--border); border-radius:10px; padding:8px 11px; font-size:12px; line-height:1.45; }
  .ev.think { border-left:3px solid var(--purple); background:rgba(192,132,252,.06); }
  .ev.action { border-left:3px solid var(--cyan); }
  .ev.ok { border-left:3px solid var(--green); }
  .ev.err { border-left:3px solid var(--red); background:rgba(248,113,113,.07); }
  .ev.human { border-left:3px solid var(--amber); background:rgba(251,191,36,.08); }
  .ev.critic { border-left:3px solid var(--indigo); background:rgba(129,140,248,.08); }
  .ev-tag { font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:.4px; margin-bottom:4px; color:var(--dim); display:flex; justify-content:space-between; }
  .ev pre { margin:3px 0 0; white-space:pre-wrap; word-break:break-word; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:11px; color:#e2e8f0; max-height:220px; overflow:auto; }

  .swatches { display:flex; gap:6px; flex-wrap:wrap; margin-top:4px; }
  .swatch { display:inline-flex; align-items:center; gap:5px; padding:3px 7px; border-radius:6px; background:#070c17; border:1px solid var(--border); font-size:11px; font-family:ui-monospace,monospace; }
  .swatch-dot { width:12px; height:12px; border-radius:3px; border:1px solid rgba(255,255,255,.25); }
  .kv-list { display:flex; flex-direction:column; gap:4px; font-size:12px; color:#cbd5e1; }
  .chip-row { display:flex; flex-wrap:wrap; gap:5px; margin-top:4px; }
  .chip { padding:2px 7px; border-radius:999px; font-size:11px; background:rgba(56,189,248,.1); border:1px solid rgba(56,189,248,.22); color:#bae6fd; font-family:ui-monospace,monospace; }

  .file-list { display:flex; flex-direction:column; gap:4px; max-height:210px; overflow:auto; }
  .file-row { display:flex; justify-content:space-between; align-items:center; padding:6px 9px; border-radius:7px; background:var(--panel2);
              border:1px solid var(--border); cursor:pointer; font-family:ui-monospace,monospace; font-size:11.5px; }
  .file-row:hover { border-color:var(--cyan); }
  .code-view { flex:1; background:#050811; border:1px solid var(--border); border-radius:9px; padding:10px;
               font-family:ui-monospace,monospace; font-size:11px; white-space:pre; overflow:auto; color:#cbd5e1; min-height:220px; line-height:1.45; }

  .score-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  .score-item { background:#080e1c; border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .score-item .lbl { display:flex; justify-content:space-between; font-size:11.5px; color:#cbd5e1; margin-bottom:4px; }
  .issue-list { display:flex; flex-direction:column; gap:4px; font-family:ui-monospace,monospace; font-size:11px; }
  .issue { padding:5px 8px; border-radius:6px; background:rgba(248,113,113,.1); border:1px solid rgba(248,113,113,.25); color:#fecaca; }
  .issue.warn { background:rgba(251,191,36,.1); border-color:rgba(251,191,36,.25); color:#fde68a; }
  .issue.ok { background:rgba(52,211,153,.1); border-color:rgba(52,211,153,.28); color:#a7f3d0; }

  .snap-row { display:flex; justify-content:space-between; align-items:center; gap:8px; padding:7px 9px; border-radius:8px;
              background:#080e1c; border:1px solid var(--border); font-size:11.5px; }
  .diff-add { color:#86efac; }
  .diff-del { color:#fca5a5; }
  .diff-hdr { color:#7dd3fc; }
  .shots { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  .shot-card { background:#080e1c; border:1px solid var(--border); border-radius:8px; overflow:hidden; font-size:11px; }
  .shot-card img { width:100%; display:block; border-bottom:1px solid var(--border); }
  .shot-card div { padding:4px 7px; color:var(--dim); }

  .steer-wrap { border-top:1px solid var(--border); background:#080e1b; padding:7px 10px 9px; display:flex; flex-direction:column; gap:6px; }
  .quick-chips { display:flex; gap:5px; overflow-x:auto; }
  .qchip { padding:3px 8px; border-radius:999px; border:1px solid var(--border); background:var(--panel2);
           color:var(--dim); font-size:11px; cursor:pointer; white-space:nowrap; }
  .qchip:hover { border-color:var(--cyan); color:#fff; }
  .steer-bar { display:flex; gap:7px; }
  .steer-bar input { flex:1; background:#050811; border:1px solid var(--border); border-radius:8px; padding:7px 10px;
                     color:#fff; font-size:12.5px; outline:none; }
  .steer-bar input:focus { border-color:var(--cyan); }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <span id="statusDot" class="dot"></span>
      <span>⚡ HyperGoal-M1 v2</span>
      <span id="phaseTag" class="phase-tag">INICIALIZANDO</span>
    </div>
    <div id="goalTitle" class="goal-title">Carregando...</div>
    <div class="metrics">
      <span id="writingPill" class="pill" style="display:none;background:rgba(192,132,252,.18);border-color:rgba(192,132,252,.45);color:#e9d5ff">✍️ ...</span>
      <span id="scorePill" class="pill">Score --/100</span>
      <span id="iterPill" class="pill">Iter 0/0</span>
      <span id="speedPill" class="pill">-- tok/s</span>
      <span id="errPill" class="pill err" style="display:none">0 erros</span>
      <button id="pauseBtn" class="btn" onclick="togglePause()">⏸</button>
      <button class="btn" title="Baixar projeto em .zip" onclick="window.location='/api/export.zip'">📦 .zip</button>
      <button class="btn danger" onclick="sendControl('stop')">⏹</button>
    </div>
  </header>

  <section class="left">
    <div class="preview-bar">
      <input id="previewUrl" class="url-box" value="/preview/" onkeydown="if(event.key==='Enter') reloadPreview()"/>
      <button class="btn sm" onclick="reloadPreview()">🔄</button>
      <button id="vpDesk" class="btn sm active" onclick="setViewport('desktop')">🖥</button>
      <button id="vpTab" class="btn sm" onclick="setViewport('tablet')">📲</button>
      <button id="vpMob" class="btn sm" onclick="setViewport('mobile')">📱</button>
      <button class="btn sm" onclick="window.open(document.getElementById('previewUrl').value,'_blank')">↗</button>
    </div>
    <div class="health-strip">
      <div class="health-items">
        <span id="hDom" class="hstat">DOM: --</span>
        <span id="hCanvas" class="hstat">Canvas: --</span>
        <span id="hFps" class="hstat">FPS: --</span>
        <span id="hLayout" class="hstat">Layout: --</span>
      </div>
      <span id="hTokens" style="font-family:ui-monospace,monospace">0 tok</span>
    </div>
    <div class="preview-wrap">
      <iframe id="preview" src="/preview/"></iframe>
    </div>
    <div id="errBanner" class="err-banner"></div>
  </section>

  <section class="right">
    <div class="tabs">
      <button class="tab active" onclick="switchTab('live', this)">🧠 Ao Vivo</button>
      <button class="tab" onclick="switchTab('arch', this)">📐 Arquitetura</button>
      <button class="tab" onclick="switchTab('files', this)">📁 Arquivos (<span id="fileCount">0</span>)</button>
      <button class="tab" onclick="switchTab('quality', this)">✅ Qualidade</button>
      <button class="tab" onclick="switchTab('versions', this)">🕒 Versões (<span id="snapCount">0</span>)</button>
    </div>

    <!-- TAB 1: LIVE -->
    <div id="pane-live" class="pane active">
      <div class="card">
        <div class="card-hdr"><span>📋 Marcos & Progresso</span><span id="planStat">0/0</span></div>
        <div class="pbar"><div id="planBar" style="width:0%"></div></div>
        <div id="planList"><div class="step">Projetando arquitetura inicial...</div></div>
      </div>
      <div id="feed" class="feed"></div>
    </div>

    <!-- TAB 2: ARCHITECTURE -->
    <div id="pane-arch" class="pane">
      <div id="archContent" class="kv-list"><div class="card">Aguardando Blueprint do Arquiteto (Fase 0)...</div></div>
    </div>

    <!-- TAB 3: FILES -->
    <div id="pane-files" class="pane">
      <div id="writingBanner" class="card" style="display:none;border-color:rgba(192,132,252,.45);background:rgba(192,132,252,.09)">
        <div class="card-hdr" style="margin-bottom:2px"><span id="writingFileLbl">⚡ Criando arquivo...</span><span id="writingStatsLbl" style="color:#e9d5ff">0L</span></div>
      </div>
      <div id="fileList" class="file-list"></div>
      <div id="codeView" class="code-view">Clique em qualquer arquivo acima para inspecionar o código em tempo real.</div>
    </div>

    <!-- TAB 4: QUALITY -->
    <div id="pane-quality" class="pane">
      <div class="card">
        <div class="card-hdr"><span>🏆 Score de Engenharia</span><span id="qTotal">-- / 100</span></div>
        <div class="score-grid">
          <div class="score-item"><div class="lbl"><span>Corretude</span><b id="qCorr">0/40</b></div><div class="pbar"><div id="bCorr" style="width:0%"></div></div></div>
          <div class="score-item"><div class="lbl"><span>Contratos</span><b id="qCont">0/20</b></div><div class="pbar"><div id="bCont" style="width:0%"></div></div></div>
          <div class="score-item"><div class="lbl"><span>Completude</span><b id="qComp">0/20</b></div><div class="pbar"><div id="bComp" style="width:0%"></div></div></div>
          <div class="score-item"><div class="lbl"><span>Acabamento</span><b id="qCraft">0/20</b></div><div class="pbar"><div id="bCraft" style="width:0%"></div></div></div>
        </div>
      </div>
      <div class="card">
        <div class="card-hdr"><span>🔍 Auditoria Estática, Contratos & Runtime</span><span id="qStatus">--</span></div>
        <div id="qIssues" class="issue-list"><div class="issue ok">Aguardando primeira verificação...</div></div>
      </div>
    </div>

    <!-- TAB 5: VERSIONS & DIFF -->
    <div id="pane-versions" class="pane">
      <div class="card">
        <div class="card-hdr"><span>🕒 Checkpoints & Rollback</span><span id="bestSnapLbl">--</span></div>
        <div id="snapList" style="display:flex;flex-direction:column;gap:6px">Nenhum checkpoint ainda.</div>
      </div>
      <div class="card" style="flex:1;display:flex;flex-direction:column;min-height:180px">
        <div class="card-hdr"><span>📝 Diff vs Workspace Atual</span><span id="diffTitle">selecione um snapshot</span></div>
        <div id="diffView" class="code-view" style="min-height:140px">Clique em "Diff" em qualquer checkpoint acima para ver exatamente o que mudou.</div>
      </div>
      <div id="shotsBox" class="card" style="display:none">
        <div class="card-hdr"><span>📸 Evolução Visual (Headless Captures)</span></div>
        <div id="shotsGrid" class="shots"></div>
      </div>
    </div>

    <!-- HUMAN STEERING BAR -->
    <div class="steer-wrap">
      <div class="quick-chips">
        <button class="qchip" onclick="quickSteer('Eleve o visual: mais contraste, micro-animações suaves e polimento de interface.')">✨ +Visual</button>
        <button class="qchip" onclick="quickSteer('Adicione efeitos sonoros procedurais via WebAudio com botão de mudo.')">🔊 +WebAudio</button>
        <button class="qchip" onclick="quickSteer('Adicione atalhos de teclado úteis e melhore a responsividade mobile.')">⌨️ +Atalhos/Mobile</button>
        <button class="qchip" onclick="quickSteer('Verifique todos os botões, estados extremos e corrija qualquer detalhe faltante.')">🧪 +Revisão</button>
      </div>
      <form class="steer-bar" onsubmit="sendSteer(event)">
        <input id="steerInput" placeholder="Enviar ajuste/ideia ao vivo para a IA (funciona durante e após o build!)..."/>
        <button class="btn" type="submit">Enviar ↵</button>
      </form>
    </div>
  </section>
</div>

<script>
let paused = false;
let liveThinkEl = null;
let liveTextEl = null;
let liveWriteEl = null;
let liveWriteTagEl = null;

function esc(s){ return String(s==null?"":s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

function switchTab(name, btn){
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.pane').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('pane-' + name).classList.add('active');
}

function setViewport(mode){
  const f = document.getElementById('preview');
  f.classList.remove('mobile','tablet');
  if(mode === 'mobile') f.classList.add('mobile');
  if(mode === 'tablet') f.classList.add('tablet');
  document.getElementById('vpDesk').classList.toggle('active', mode==='desktop');
  document.getElementById('vpTab').classList.toggle('active', mode==='tablet');
  document.getElementById('vpMob').classList.toggle('active', mode==='mobile');
}

function reloadPreview(){
  const base = document.getElementById('previewUrl').value || '/preview/';
  const sep = base.includes('?') ? '&' : '?';
  document.getElementById('preview').src = base + sep + '_t=' + Date.now();
}

async function sendControl(action){
  await fetch('/api/control', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action})});
}

async function togglePause(){
  paused = !paused;
  await sendControl(paused ? 'pause' : 'resume');
  document.getElementById('pauseBtn').textContent = paused ? '▶' : '⏸';
  document.getElementById('statusDot').className = paused ? 'dot paused' : 'dot';
}

async function sendSteer(ev){
  ev.preventDefault();
  const inp = document.getElementById('steerInput');
  const msg = inp.value.trim();
  if(!msg) return;
  inp.value = '';
  await fetch('/api/steer', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({message:msg})});
}
function quickSteer(msg){
  document.getElementById('steerInput').value = msg;
  document.getElementById('steerInput').focus();
}

function renderPlan(plan){
  const el = document.getElementById('planList');
  if(!plan || !plan.length){
    el.innerHTML = '<div class="step">Projetando arquitetura e marcos do projeto...</div>';
    document.getElementById('planStat').textContent = '0/0';
    document.getElementById('planBar').style.width = '0%';
    return;
  }
  const doneCnt = plan.filter(s => s.status === 'done').length;
  const pct = Math.round((doneCnt / plan.length) * 100);
  document.getElementById('planStat').textContent = `${doneCnt}/${plan.length} (${pct}%)`;
  document.getElementById('planBar').style.width = pct + '%';
  el.innerHTML = plan.map((s, i) => {
    const ic = s.status === 'done' ? '✅' : (s.status === 'in_progress' ? '⚡' : (s.status === 'failed' ? '❌' : '⏳'));
    const note = s.note ? ` <span style="color:#64748b">— ${esc(s.note)}</span>` : '';
    const files = (s.files && s.files.length) ? ` <span style="color:#7dd3fc;font-size:11px">[${esc(s.files.join(', '))}]</span>` : '';
    return `<div class="step ${esc(s.status)}"><span>${ic}</span><span>${i+1}. ${esc(s.title)}${files}${note}</span></div>`;
  }).join('');
}

function renderBlueprint(bp, blackboard){
  const el = document.getElementById('archContent');
  if(!bp || !Object.keys(bp).length){
    el.innerHTML = '<div class="card">Aguardando Blueprint do Arquiteto (Fase 0)...</div>';
    return;
  }
  const ds = bp.design_system || {};
  const palette = Array.isArray(ds.palette) ? ds.palette : (ds.colors || []);
  const swatches = palette.map(c => {
    const hex = String(c).match(/#[0-9a-fA-F]{3,8}/);
    const bg = hex ? hex[0] : '#38bdf8';
    return `<span class="swatch"><span class="swatch-dot" style="background:${esc(bg)}"></span>${esc(c)}</span>`;
  }).join('');
  const wow = (bp.wow_features || []).map(w => `<div class="step">✨ ${esc(w)}</div>`).join('');
  const files = (bp.files || []).map(f => {
    if(typeof f === 'string') return `<div class="step">📄 ${esc(f)}</div>`;
    return `<div class="step">📄 <b>${esc(f.path)}</b> <span style="color:#94a3b8">— ${esc(f.purpose || '')}</span></div>`;
  }).join('');
  const contracts = bp.contracts || {};
  const domIds = (contracts.dom_ids || []).map(id => `<span class="chip">#${esc(id)}</span>`).join('');
  const exportsList = (contracts.exports || []).map(ex => `<span class="chip">${esc(ex)}</span>`).join('');
  const bbEntries = Object.entries(blackboard || {}).map(([k,v]) => `<div class="step">📌 <b>${esc(k)}:</b> ${esc(v)}</div>`).join('');

  el.innerHTML = `
    <div class="card">
      <div class="card-hdr"><span>🎯 ${esc(bp.project_name || 'Projeto')}</span><span class="chip">${esc(bp.archetype || 'auto')}</span></div>
      <div style="font-size:12px;color:#cbd5e1;line-height:1.45">${esc(bp.vision || '')}</div>
      ${wow ? '<div style="margin-top:7px">' + wow + '</div>' : ''}
    </div>
    <div class="card">
      <div class="card-hdr"><span>🎨 Design System</span><span style="color:var(--dim);font-size:11px">${esc(ds.style || '')}</span></div>
      <div class="swatches">${swatches || '<span style="color:var(--dim);font-size:11.5px">Paleta adaptativa</span>'}</div>
      ${ds.typography ? `<div style="margin-top:6px;font-size:11.5px;color:#94a3b8">Tipografia: ${esc(ds.typography)}</div>` : ''}
    </div>
    <div class="card">
      <div class="card-hdr"><span>🗂 Arquitetura de Módulos (${(bp.files||[]).length})</span></div>
      ${files || '<div class="step">Modularização dinâmica</div>'}
    </div>
    <div class="card">
      <div class="card-hdr"><span>🔗 Contratos entre Arquivos</span></div>
      ${domIds ? '<div style="font-size:11px;color:var(--dim);margin-bottom:3px">DOM IDs:</div><div class="chip-row">' + domIds + '</div>' : ''}
      ${exportsList ? '<div style="font-size:11px;color:var(--dim);margin:7px 0 3px">Exports / APIs:</div><div class="chip-row">' + exportsList + '</div>' : ''}
      ${(!domIds && !exportsList) ? '<div style="font-size:11.5px;color:var(--dim)">Verificados automaticamente pelo Contract Auditor.</div>' : ''}
    </div>
    ${bbEntries ? `<div class="card"><div class="card-hdr"><span>🧠 Blackboard de Engenharia</span></div>${bbEntries}</div>` : ''}
  `;
}

function renderFiles(files, errFiles){
  const bad = new Set(errFiles || []);
  document.getElementById('fileCount').textContent = (files || []).length;
  const el = document.getElementById('fileList');
  el.innerHTML = '';
  if(!(files || []).length){
    el.innerHTML = '<div style="color:#64748b;font-size:12px">Nenhum arquivo criado ainda.</div>';
    return;
  }
  (files || []).forEach(f => {
    const ic = bad.has(f.path) ? '❌' : '✅';
    const row = document.createElement('div');
    row.className = 'file-row';
    row.addEventListener('click', () => viewFile(encodeURIComponent(f.path)));
    const s1 = document.createElement('span');
    s1.textContent = `${ic} ${f.path}`;
    const s2 = document.createElement('span');
    s2.style.color = '#64748b';
    s2.textContent = `${f.lines}L · ${f.bytes} B`;
    row.appendChild(s1);
    row.appendChild(s2);
    el.appendChild(row);
  });
}

async function viewFile(encPath){
  const r = await fetch('/api/file?path=' + encPath);
  const d = await r.json();
  document.getElementById('codeView').textContent = d.content || d.error || '';
}

function renderQuality(q){
  if(!q || !Object.keys(q).length) return;
  const sc = Number(q.quality_score || 0);
  const pill = document.getElementById('scorePill');
  pill.textContent = `Score ${sc}/100`;
  pill.className = 'pill ' + (sc >= 85 ? 'good' : (sc >= 60 ? 'warn' : 'err'));
  document.getElementById('qTotal').textContent = `${sc} / 100`;
  const bd = q.score_breakdown || {};
  const setBar = (idVal, idBar, val, max) => {
    document.getElementById(idVal).textContent = `${val}/${max}`;
    document.getElementById(idBar).style.width = Math.round((val / max) * 100) + '%';
  };
  setBar('qCorr','bCorr', bd.correctness||0, 40);
  setBar('qCont','bCont', bd.contracts||0, 20);
  setBar('qComp','bComp', bd.completeness||0, 20);
  setBar('qCraft','bCraft', bd.craftsmanship||0, 20);
  document.getElementById('qStatus').textContent = q.ok ? '✅ PASS' : `❌ ${(q.hard_errors||[]).length} erro(s)`;

  const iss = document.getElementById('qIssues');
  const rows = [];
  (q.hard_errors || []).forEach(e => rows.push(`<div class="issue">❌ ${esc(e)}</div>`));
  (q.missing_planned_files || []).forEach(f => rows.push(`<div class="issue warn">📋 Arquivo planejado faltando: ${esc(f)}</div>`));
  (q.stub_files || []).forEach(f => rows.push(`<div class="issue warn">⚠️ Stub detectado: ${esc(f)}</div>`));
  (q.contract_warnings || []).slice(0, 8).forEach(w => rows.push(`<div class="issue warn">⚠️ ${esc(w)}</div>`));
  (q.browser_warnings || []).forEach(w => rows.push(`<div class="issue warn">🌐 ${esc(w)}</div>`));
  if(!rows.length) rows.push('<div class="issue ok">✅ Zero erros de sintaxe, 100% contratos íntegros e runtime limpo!</div>');
  iss.innerHTML = rows.join('');
}

function renderSnapshots(snaps, bestId, shots){
  document.getElementById('snapCount').textContent = (snaps || []).length;
  document.getElementById('bestSnapLbl').textContent = bestId ? `Melhor verde: ${bestId}` : '--';
  const el = document.getElementById('snapList');
  if(!snaps || !snaps.length){
    el.innerHTML = '<div style="color:var(--dim);font-size:12px">Nenhum checkpoint salvo ainda.</div>';
  } else {
    el.innerHTML = snaps.slice().reverse().map(s => {
      const badge = s.ok ? '✅' : '⚠️';
      const star = s.id === bestId ? ' 🏆' : '';
      return `<div class="snap-row">
        <div><b>${badge} ${esc(s.id)}${star}</b> · ${esc(s.label)}<br/>
        <span style="color:var(--dim);font-size:11px">Iter ${s.iteration} · Score ${s.quality_score}/100 · ${s.files_count} arq (${s.total_lines}L) · ${esc(s.timestamp)}</span></div>
        <div style="display:flex;gap:5px">
          <button class="btn sm" data-diff="${esc(s.id)}" onclick="loadDiff(this.dataset.diff)">Diff</button>
          <button class="btn sm danger" data-rb="${esc(s.id)}" onclick="rollbackTo(this.dataset.rb)">Restaurar</button>
        </div>
      </div>`;
    }).join('');
  }
  const sb = document.getElementById('shotsBox');
  if(shots && shots.length){
    sb.style.display = 'block';
    document.getElementById('shotsGrid').innerHTML = shots.slice(-6).map(sh =>
      `<div class="shot-card"><img src="/api/screenshot?name=${encodeURIComponent(sh)}&t=${Date.now()}" loading="lazy"/><div>${esc(sh)}</div></div>`
    ).join('');
  }
}

async function loadDiff(snapId){
  document.getElementById('diffTitle').textContent = snapId + ' → atual';
  const r = await fetch('/api/diff?snap=' + encodeURIComponent(snapId));
  const d = await r.json();
  const lines = (d.diff || '').split('\n').map(ln => {
    if(ln.startsWith('+') && !ln.startsWith('+++')) return `<span class="diff-add">${esc(ln)}</span>`;
    if(ln.startsWith('-') && !ln.startsWith('---')) return `<span class="diff-del">${esc(ln)}</span>`;
    if(ln.startsWith('@@') || ln.startsWith('---') || ln.startsWith('+++')) return `<span class="diff-hdr">${esc(ln)}</span>`;
    return esc(ln);
  });
  document.getElementById('diffView').innerHTML = lines.join('\n');
}

async function rollbackTo(snapId){
  if(!confirm(`Restaurar workspace inteiro para o checkpoint ${snapId}?`)) return;
  await fetch('/api/rollback', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({snap_id:snapId})});
  reloadPreview();
}

function appendCard(cls, tag, body, timeStr){
  liveThinkEl = null;
  liveTextEl = null;
  liveWriteEl = null;
  liveWriteTagEl = null;
  const feed = document.getElementById('feed');
  const div = document.createElement('div');
  div.className = 'ev ' + cls;
  div.innerHTML = `<div class="ev-tag"><span>${esc(tag)}</span><span>${esc(timeStr||'')}</span></div><pre>${esc(body)}</pre>`;
  feed.appendChild(div);
  while(feed.children.length > 90) feed.removeChild(feed.firstChild);
  const pane = document.getElementById('pane-live');
  pane.scrollTop = pane.scrollHeight;
}

function appendDelta(kind, delta){
  const feed = document.getElementById('feed');
  const isThink = (kind === 'thinking');
  let target = isThink ? liveThinkEl : liveTextEl;
  if(!target){
    const div = document.createElement('div');
    div.className = 'ev ' + (isThink ? 'think' : '');
    div.innerHTML = `<div class="ev-tag"><span>${isThink ? '🧠 Pensando ao vivo' : '💬 Resumo'}</span><span>agora</span></div><pre></pre>`;
    feed.appendChild(div);
    target = div.querySelector('pre');
    if(isThink){ liveThinkEl = target; liveTextEl = null; } else { liveTextEl = target; liveThinkEl = null; }
  }
  target.textContent += delta;
  const pane = document.getElementById('pane-live');
  pane.scrollTop = pane.scrollHeight;
}

function updateWriting(w){
  const pill = document.getElementById('writingPill');
  const ban = document.getElementById('writingBanner');
  if(!w || !w.active){
    pill.style.display = 'none';
    ban.style.display = 'none';
    liveWriteEl = null;
    liveWriteTagEl = null;
    return;
  }
  const fname = w.path || w.tool || 'arquivo';
  const stat = `${w.lines||0}L · ${((w.bytes||0)/1024).toFixed(1)} KB`;
  pill.style.display = 'inline-block';
  pill.textContent = `✍️ ${fname} (${w.lines||0}L)`;
  ban.style.display = 'block';
  document.getElementById('writingFileLbl').textContent = `⚡ ${w.tool === 'edit_file' ? 'Editando' : 'Criando'} agora: ${fname}`;
  document.getElementById('writingStatsLbl').textContent = stat;

  const feed = document.getElementById('feed');
  if(!liveWriteEl){
    liveThinkEl = null;
    liveTextEl = null;
    const div = document.createElement('div');
    div.className = 'ev action';
    div.style.borderLeftColor = 'var(--purple)';
    div.innerHTML = `<div class="ev-tag"><span class="wtag"></span><span>ao vivo</span></div><pre></pre>`;
    feed.appendChild(div);
    liveWriteTagEl = div.querySelector('.wtag');
    liveWriteEl = div.querySelector('pre');
  }
  liveWriteTagEl.textContent = `✍️ ${w.tool === 'edit_file' ? 'Editando' : 'Criando'} ${fname} (${stat})`;
  if(w.preview){
    liveWriteEl.textContent = w.preview;
    liveWriteEl.scrollTop = liveWriteEl.scrollHeight;
  }
  const pane = document.getElementById('pane-live');
  pane.scrollTop = pane.scrollHeight;
}

function updateBrowserHealth(errs, stats){
  const pill = document.getElementById('errPill');
  const ban = document.getElementById('errBanner');
  if(errs && errs.length){
    pill.style.display = 'inline-block';
    pill.textContent = errs.length + ' erro(s) JS';
    ban.style.display = 'block';
    ban.textContent = errs.slice(-5).join('\n');
  } else {
    pill.style.display = 'none';
    ban.style.display = 'none';
  }
  if(stats && Object.keys(stats).length){
    document.getElementById('hDom').textContent = `DOM: ${stats.elements||0} (${stats.interactive||0} ctrl)`;
    const cp = stats.canvas_painted;
    document.getElementById('hCanvas').textContent = stats.canvases ? (`Canvas: ${stats.canvases} ` + (cp === false ? '⚠️ vazio' : '✅')) : 'Canvas: --';
    document.getElementById('hFps').textContent = stats.fps ? `FPS: ${stats.fps}` : 'FPS: --';
    document.getElementById('hLayout').textContent = stats.overflow_x ? 'Layout: ⚠️ overflow-x' : 'Layout: ✅ ok';
  }
}

async function init(){
  const r = await fetch('/api/state');
  const st = await r.json();
  document.getElementById('goalTitle').textContent = st.goal || 'HyperGoal-M1 v2';
  document.getElementById('phaseTag').textContent = (st.phase || st.status || 'ativo').toUpperCase();
  document.getElementById('iterPill').textContent = `Iter ${st.iteration}/${st.max_iters}`;
  document.getElementById('hTokens').textContent = `${(st.total_tokens||0).toLocaleString()} tok`;
  renderPlan(st.plan);
  renderBlueprint(st.blueprint, st.blackboard);
  renderFiles(st.files, st.error_files);
  renderQuality(st.quality);
  renderSnapshots(st.snapshots, st.best_snapshot_id, st.screenshots);
  updateBrowserHealth(st.browser_errors, st.browser_stats);
  (st.events || []).slice(-30).forEach(ev => {
    if(ev.type === 'card') appendCard(ev.cls, ev.tag, ev.body, ev.time);
  });

  const es = new EventSource('/events');
  es.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if(ev.type === 'delta') appendDelta(ev.kind, ev.delta);
    else if(ev.type === 'card') appendCard(ev.cls, ev.tag, ev.body, ev.time);
    else if(ev.type === 'plan') renderPlan(ev.plan);
    else if(ev.type === 'blueprint') renderBlueprint(ev.blueprint, ev.blackboard);
    else if(ev.type === 'files') renderFiles(ev.files, ev.error_files);
    else if(ev.type === 'quality') renderQuality(ev.quality);
    else if(ev.type === 'snapshots') renderSnapshots(ev.snapshots, ev.best_snapshot_id, ev.screenshots);
    else if(ev.type === 'preview_reload') reloadPreview();
    else if(ev.type === 'writing') updateWriting(ev.writing);
    else if(ev.type === 'browser_errors') updateBrowserHealth(ev.errors, ev.stats);
    else if(ev.type === 'meta'){
      document.getElementById('iterPill').textContent = `Iter ${ev.iteration}/${ev.max_iters}`;
      if(ev.phase) document.getElementById('phaseTag').textContent = String(ev.phase).toUpperCase();
      if(ev.tok_s){
        const kv = ev.kv_hit_pct ? ` · KV ${Math.round(ev.kv_hit_pct)}%` : '';
        document.getElementById('speedPill').textContent = `${ev.tok_s.toFixed(1)} tok/s${kv} · ${ev.phys_gb.toFixed(2)}GB`;
      }
      if(ev.total_tokens != null) document.getElementById('hTokens').textContent = `${Number(ev.total_tokens).toLocaleString()} tok`;
      if(ev.status === 'concluído') document.getElementById('statusDot').className = 'dot done';
      else if(ev.status === 'pausado') document.getElementById('statusDot').className = 'dot paused';
      else document.getElementById('statusDot').className = 'dot';
    }
  };
}
init();
</script>
</body>
</html>"""


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that suppresses noisy BrokenPipe / ConnectionReset tracebacks on browser reload."""
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:
        import sys as _sys
        exc = _sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
            return
        if isinstance(exc, OSError) and getattr(exc, "errno", None) in (32, 54, 57, 60, 104):
            return
        super().handle_error(request, client_address)


class GoalStudioServer:
    """Thread-safe Live Autonomous Engineering Studio + SSE broadcaster + Deep Telemetry collector."""

    def __init__(self, workspace_dir: Path, goal: str, max_iters: int, port: int = 8765):
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.goal = goal
        self.max_iters = max_iters
        self.port = self._pick_port(port)
        self.url = f"http://127.0.0.1:{self.port}"

        self._lock = threading.Lock()
        self._subscribers: List[queue.Queue] = []
        self._plan: List[Dict[str, Any]] = []
        self._blueprint: Dict[str, Any] = {}
        self._blackboard: Dict[str, str] = {}
        self._quality: Dict[str, Any] = {}
        self._error_files: List[str] = []
        self._snapshots: List[Dict[str, Any]] = []
        self._best_snapshot_id: str = ""
        self._events: List[Dict[str, Any]] = []

        self._iteration: int = 0
        self._status: str = "inicializando"
        self._phase: str = "arquitetura"
        self._tok_s: float = 0.0
        self._kv_hit_pct: float = 0.0
        self._phys_gb: float = 0.0
        self._total_tokens: int = 0

        self._browser_errors: List[str] = []
        self._browser_warnings: List[str] = []
        self._browser_stats: Dict[str, Any] = {}
        self._browser_last_ts: float = 0.0
        self._writing: Optional[Dict[str, Any]] = None
        self._steer_queue: List[str] = []

        self.paused = threading.Event()
        self.stop_requested = threading.Event()
        self.steer_event = threading.Event()

        # Optional callbacks wired by SnapshotManager / GoalOrchestrator
        self.on_diff: Optional[Callable[[str], str]] = None
        self.on_rollback: Optional[Callable[[str], Dict[str, Any]]] = None

        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def _pick_port(preferred: int) -> int:
        for p in range(preferred, preferred + 50):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(("127.0.0.1", p))
                    return p
                except OSError:
                    continue
        return preferred

    def list_workspace_files(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for p in sorted(self.workspace_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.workspace_dir)
            if any(part.startswith(".") or part in _IGNORED_DIRS for part in rel.parts):
                continue
            try:
                raw = p.read_bytes()
                lines = raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)
                out.append({"path": rel.as_posix(), "bytes": len(raw), "lines": lines})
            except Exception:
                continue
        return out[:200]

    def list_screenshots(self) -> List[str]:
        sdir = self.workspace_dir / ".hypergoal" / "screenshots"
        if not sdir.exists():
            return []
        return [p.name for p in sorted(sdir.glob("*.png"))[-12:]]

    def _broadcast(self, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            for q in list(self._subscribers):
                try:
                    q.put_nowait(data)
                except queue.Full:
                    try:
                        q.get_nowait()  # Drop oldest so SSE client never silently detaches
                        q.put_nowait(data)
                    except Exception:
                        pass

    def push_card(self, cls: str, tag: str, body: str) -> None:
        ev = {"type": "card", "cls": cls, "tag": tag, "body": str(body)[:2400], "time": time.strftime("%H:%M:%S")}
        with self._lock:
            self._events.append(ev)
            self._events = self._events[-140:]
        self._broadcast(ev)

    def push_delta(self, kind: str, delta: str) -> None:
        if delta:
            self._broadcast({"type": "delta", "kind": kind, "delta": delta})

    def update_writing(self, info: Optional[Dict[str, Any]]) -> None:
        with self._lock:
            self._writing = dict(info) if info else None
            snap = dict(self._writing) if self._writing else {"active": False}
        self._broadcast({"type": "writing", "writing": snap})

    def update_plan(self, plan: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._plan = [dict(x) for x in plan]
            snap = list(self._plan)
        self._broadcast({"type": "plan", "plan": snap})

    def update_blueprint(self, blueprint: Dict[str, Any], blackboard: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            self._blueprint = dict(blueprint or {})
            if blackboard is not None:
                self._blackboard = dict(blackboard)
            bp = dict(self._blueprint)
            bb = dict(self._blackboard)
        self._broadcast({"type": "blueprint", "blueprint": bp, "blackboard": bb})

    def update_quality(self, analysis: Dict[str, Any]) -> None:
        err_files = sorted({
            str(e.get("file", "")).split(":inline#", 1)[0]
            for bucket in ("js_errors", "css_errors", "py_errors", "json_errors", "svg_errors")
            for e in (analysis.get(bucket) or [])
            if e.get("file")
        })
        compact = {
            "ok": bool(analysis.get("ok")),
            "quality_score": int(analysis.get("quality_score", 0)),
            "score_breakdown": dict(analysis.get("score_breakdown") or {}),
            "hard_errors": list(analysis.get("hard_errors") or [])[:20],
            "contract_warnings": list(analysis.get("contract_warnings") or [])[:12],
            "missing_planned_files": list(analysis.get("missing_planned_files") or [])[:12],
            "stub_files": list(analysis.get("stub_files") or [])[:10],
            "browser_warnings": list(analysis.get("browser_warnings") or [])[:6],
        }
        with self._lock:
            self._quality = compact
            self._error_files = err_files
        self._broadcast({"type": "quality", "quality": compact})
        self._broadcast({"type": "files", "files": self.list_workspace_files(), "error_files": err_files})

    def update_snapshots(self, snapshots: List[Dict[str, Any]], best_id: str = "") -> None:
        shots = self.list_screenshots()
        with self._lock:
            self._snapshots = list(snapshots)
            self._best_snapshot_id = best_id
            snap_copy = list(self._snapshots)
        self._broadcast({
            "type": "snapshots",
            "snapshots": snap_copy,
            "best_snapshot_id": best_id,
            "screenshots": shots,
        })

    def update_meta(
        self,
        iteration: Optional[int] = None,
        status: Optional[str] = None,
        phase: Optional[str] = None,
        tok_s: Optional[float] = None,
        kv_hit_pct: Optional[float] = None,
        phys_gb: Optional[float] = None,
        total_tokens: Optional[int] = None,
    ) -> None:
        with self._lock:
            if iteration is not None:
                self._iteration = iteration
            if status is not None:
                self._status = status
            if phase is not None:
                self._phase = phase
            if tok_s is not None:
                self._tok_s = tok_s
            if kv_hit_pct is not None:
                self._kv_hit_pct = kv_hit_pct
            if phys_gb is not None:
                self._phys_gb = phys_gb
            if total_tokens is not None:
                self._total_tokens = total_tokens
            payload = {
                "type": "meta",
                "iteration": self._iteration,
                "max_iters": self.max_iters,
                "status": self._status,
                "phase": self._phase,
                "tok_s": self._tok_s,
                "kv_hit_pct": self._kv_hit_pct,
                "phys_gb": self._phys_gb,
                "total_tokens": self._total_tokens,
            }
        self._broadcast(payload)

    def clear_browser_errors(self) -> None:
        with self._lock:
            self._browser_errors.clear()
            self._browser_warnings.clear()
            self._browser_last_ts = 0.0
            stats = dict(self._browser_stats)
        self._broadcast({"type": "browser_errors", "errors": [], "stats": stats})

    def notify_files_changed(self, reload_preview: bool = True) -> None:
        files = self.list_workspace_files()
        with self._lock:
            ef = list(self._error_files)
        self._broadcast({"type": "files", "files": files, "error_files": ef})
        if reload_preview:
            self.clear_browser_errors()
            self._broadcast({"type": "preview_reload"})

    def record_preview_telemetry(self, data: Dict[str, Any]) -> None:
        errs = [str(e)[:260] for e in (data.get("errors") or []) if str(e).strip()]
        warns = [str(w)[:200] for w in (data.get("warnings") or []) if str(w).strip()]
        with self._lock:
            self._browser_errors = list(dict.fromkeys(errs))[-14:]
            self._browser_warnings = list(dict.fromkeys(warns))[-10:]
            self._browser_stats = {
                "title": str(data.get("title") or "")[:120],
                "elements": int(data.get("elements") or 0),
                "visible_elements": int(data.get("visible_elements") or 0),
                "canvases": int(data.get("canvases") or 0),
                "canvas_painted": data.get("canvas_painted"),
                "interactive": int(data.get("interactive") or 0),
                "overflow_x": bool(data.get("overflow_x")),
                "fps": int(data.get("fps") or 0),
                "text_len": int(data.get("text_len") or 0),
            }
            self._browser_last_ts = time.time()
            stats = dict(self._browser_stats)
            errs_copy = list(self._browser_errors)
        self._broadcast({"type": "browser_errors", "errors": errs_copy, "stats": stats})

    def get_browser_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            fresh = (time.time() - self._browser_last_ts) < 25.0 if self._browser_last_ts > 0 else False
            return {
                "fresh": fresh,
                "errors": list(self._browser_errors),
                "warnings": list(self._browser_warnings),
                "stats": dict(self._browser_stats),
            }

    def push_human_steer(self, message: str) -> None:
        msg = str(message or "").strip()
        if not msg:
            return
        with self._lock:
            self._steer_queue.append(msg)
        self.steer_event.set()
        self.push_card("human", "👤 Instrução ao Vivo do Usuário", msg)

    def has_human_steers(self) -> bool:
        with self._lock:
            return len(self._steer_queue) > 0

    def pop_human_steers(self) -> List[str]:
        with self._lock:
            out = list(self._steer_queue)
            self._steer_queue.clear()
            self.steer_event.clear()
            return out

    def build_project_zip_bytes(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(self.workspace_dir.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(self.workspace_dir)
                if any(part.startswith(".") or part in _IGNORED_DIRS for part in rel.parts):
                    continue
                zf.write(p, arcname=f"{self.workspace_dir.name}/{rel.as_posix()}")
        return buf.getvalue()

    def get_state_snapshot(self) -> Dict[str, Any]:
        # Perform disk scans outside self._lock so SSE broadcasts never stall
        shots = self.list_screenshots()
        files = self.list_workspace_files()
        with self._lock:
            return {
                "goal": self.goal,
                "iteration": self._iteration,
                "max_iters": self.max_iters,
                "status": self._status,
                "phase": self._phase,
                "plan": list(self._plan),
                "blueprint": dict(self._blueprint),
                "blackboard": dict(self._blackboard),
                "quality": dict(self._quality),
                "error_files": list(self._error_files),
                "snapshots": list(self._snapshots),
                "best_snapshot_id": self._best_snapshot_id,
                "screenshots": shots,
                "events": list(self._events[-45:]),
                "files": files,
                "browser_errors": list(self._browser_errors),
                "browser_stats": dict(self._browser_stats),
                "tok_s": self._tok_s,
                "kv_hit_pct": self._kv_hit_pct,
                "phys_gb": self._phys_gb,
                "total_tokens": self._total_tokens,
            }

    def start(self) -> str:
        studio = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt, *_args):
                return

            def _send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers: Optional[Dict[str, str]] = None):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _safe_preview_path(self, rel_path: str) -> Optional[Path]:
                clean = urllib.parse.unquote(rel_path).lstrip("/")
                if not clean:
                    # Support either root index.html or static/index.html for fullstack projects
                    if (studio.workspace_dir / "index.html").exists():
                        clean = "index.html"
                    elif (studio.workspace_dir / "static" / "index.html").exists():
                        clean = "static/index.html"
                    else:
                        clean = "index.html"
                cand = (studio.workspace_dir / clean).resolve()
                if not cand.exists() and (studio.workspace_dir / "static" / clean).exists():
                    cand = (studio.workspace_dir / "static" / clean).resolve()
                if cand.is_dir():
                    cand = (cand / "index.html").resolve()
                try:
                    rel_checked = cand.relative_to(studio.workspace_dir)
                except ValueError:
                    return None
                if any(part == ".hypergoal" or part.startswith(".") for part in rel_checked.parts):
                    return None
                return cand

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path
                if path in ("/", "/index.html"):
                    self._send_bytes(_STUDIO_HTML.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/api/state":
                    self._send_bytes(json.dumps(studio.get_state_snapshot(), ensure_ascii=False).encode("utf-8"), "application/json")
                    return
                if path == "/api/file":
                    qs = urllib.parse.parse_qs(parsed.query)
                    rel = (qs.get("path") or [""])[0]
                    fp = self._safe_preview_path(rel)
                    if fp is None or not fp.exists() or not fp.is_file():
                        self._send_bytes(json.dumps({"error": "Arquivo não encontrado"}).encode("utf-8"), "application/json", 404)
                        return
                    txt = fp.read_text(encoding="utf-8", errors="replace")[:120000]
                    self._send_bytes(json.dumps({"path": rel, "content": txt}, ensure_ascii=False).encode("utf-8"), "application/json")
                    return
                if path == "/api/diff":
                    qs = urllib.parse.parse_qs(parsed.query)
                    snap = (qs.get("snap") or [""])[0]
                    diff_txt = studio.on_diff(snap) if (studio.on_diff and snap) else "Diff indisponível."
                    self._send_bytes(json.dumps({"snap": snap, "diff": diff_txt}, ensure_ascii=False).encode("utf-8"), "application/json")
                    return
                if path == "/api/screenshot":
                    qs = urllib.parse.parse_qs(parsed.query)
                    name = Path((qs.get("name") or [""])[0]).name
                    fp = (studio.workspace_dir / ".hypergoal" / "screenshots" / name).resolve()
                    if not name.endswith(".png") or not fp.exists():
                        self._send_bytes(b"Not found", "text/plain", 404)
                        return
                    self._send_bytes(fp.read_bytes(), "image/png")
                    return
                if path == "/api/export.zip":
                    zbytes = studio.build_project_zip_bytes()
                    fname = f"{studio.workspace_dir.name}.zip"
                    self._send_bytes(
                        zbytes,
                        "application/zip",
                        extra_headers={"Content-Disposition": f'attachment; filename="{fname}"'},
                    )
                    return
                if path == "/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    q: queue.Queue = queue.Queue(maxsize=512)
                    with studio._lock:
                        studio._subscribers.append(q)
                    try:
                        while not studio.stop_requested.is_set():
                            try:
                                msg = q.get(timeout=1.0)
                                self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            except queue.Empty:
                                self.wfile.write(b": ping\n\n")
                                self.wfile.flush()
                    except Exception:
                        pass
                    finally:
                        with studio._lock:
                            if q in studio._subscribers:
                                studio._subscribers.remove(q)
                    return
                if path.startswith("/preview"):
                    sub = path[len("/preview"):]
                    fp = self._safe_preview_path(sub)
                    if fp is None or not fp.exists() or not fp.is_file():
                        if sub in ("", "/", "/index.html"):
                            self._send_bytes(_PLACEHOLDER_HTML.encode("utf-8"), "text/html; charset=utf-8")
                            return
                        self._send_bytes(b"Not found", "text/plain", 404)
                        return
                    raw = fp.read_bytes()
                    ctype, _ = mimetypes.guess_type(str(fp))
                    ctype = ctype or "application/octet-stream"
                    if fp.suffix.lower() in (".html", ".htm"):
                        import re as _re
                        html_txt = raw.decode("utf-8", errors="replace")
                        m_head = list(_re.finditer(r"</head>", html_txt, _re.IGNORECASE))
                        if m_head:
                            idx = m_head[-1].start()
                            html_txt = html_txt[:idx] + _PREVIEW_TELEMETRY_SNIPPET + html_txt[idx:]
                        else:
                            html_txt = _PREVIEW_TELEMETRY_SNIPPET + html_txt
                        raw = html_txt.encode("utf-8")
                        ctype = "text/html; charset=utf-8"
                    self._send_bytes(raw, ctype)
                    return
                self._send_bytes(b"Not found", "text/plain", 404)

            def do_POST(self):
                parsed = urllib.parse.urlparse(self.path)
                try:
                    n_len = int(self.headers.get("Content-Length") or 0)
                except (TypeError, ValueError):
                    self._send_bytes(b'{"error":"invalid content-length"}', "application/json", 400)
                    return
                if n_len < 0:
                    self._send_bytes(b'{"error":"invalid content-length"}', "application/json", 400)
                    return
                raw = self.rfile.read(min(n_len, 131072)) if n_len > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8", errors="replace"))
                except Exception:
                    data = {}
                if parsed.path == "/api/steer":
                    studio.push_human_steer(str(data.get("message") or ""))
                    self._send_bytes(b'{"ok":true}', "application/json")
                    return
                if parsed.path == "/api/rollback":
                    sid = str(data.get("snap_id") or "")
                    res = studio.on_rollback(sid) if (studio.on_rollback and sid) else {"ok": False, "error": "indisponível"}
                    self._send_bytes(json.dumps(res, ensure_ascii=False).encode("utf-8"), "application/json")
                    return
                if parsed.path == "/api/control":
                    act = str(data.get("action") or "").lower()
                    if act == "pause":
                        studio.paused.set()
                        studio.update_meta(status="pausado")
                    elif act == "resume":
                        studio.paused.clear()
                        studio.update_meta(status="retomando")
                    elif act == "stop":
                        studio.stop_requested.set()
                        studio.paused.clear()
                        studio.steer_event.set()
                        studio.update_meta(status="parando")
                    self._send_bytes(b'{"ok":true}', "application/json")
                    return
                if parsed.path == "/api/preview-telemetry":
                    studio.record_preview_telemetry(data)
                    self._send_bytes(b'{"ok":true}', "application/json")
                    return
                self._send_bytes(b'{"error":"unknown"}', "application/json", 404)

        self._httpd = _QuietThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.url

    def stop(self) -> None:
        self.stop_requested.set()
        self.steer_event.set()
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
