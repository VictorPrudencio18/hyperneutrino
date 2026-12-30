#!/usr/bin/env python3
"""Live End-to-End Verification: HyperNeutrino-M1 (256K HyperContext) + Real OpenCode Tool Calling + 8K Speed."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyper_neutrino.bench_long_context import build_realistic_haystack
from hyper_neutrino.engine import NeutrinoChatTokenizer, _discover_paths
from hyper_neutrino.opencode_bridge import (
    CACHE_DIR,
    DEFAULT_OPENCODE_CONFIG,
    configure_opencode,
    ensure_server_running,
    find_opencode_bin,
)


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    import re as _re, signal as _signal
    port = 8000
    host = "127.0.0.1"
    orig_cfg = DEFAULT_OPENCODE_CONFIG.read_bytes() if DEFAULT_OPENCODE_CONFIG.exists() else None
    proc = None
    try:
        configure_opencode(host=host, port=port, ctx_tokens=262144, output_tokens=8192)

        print("[1] Booting / verifying HyperNeutrino-M1 server on port 8000 (256K HyperContext)...", flush=True)
        proc, health, log_path = ensure_server_running(
            host=host, port=port, ctx_spec="256k", effort="low", temperature=0.2
        )
        print(
            f"    READY: virtual={health['max_seq']:,} phys={health['phys_max_seq']:,} "
            f"physRAM={health['phys_footprint_gb']:.3f}GB gpu={health['gpu_allocated_gb']:.3f}/{health['gpu_budget_gb']:.3f}GB "
            f"chunked={health['chunked_prefill_ready']}",
            flush=True,
        )

        # [2] Live HTTP 220K 3-Needle Multi-Needle Synthesis (verifies our submodular MMR + query discriminator fix E2E!)
        print("\n[2] Live HTTP /v1/chat/completions: 220,000-Token 3-Needle Synthesis...", flush=True)
        tok = NeutrinoChatTokenizer(_discover_paths()["tokenizer_dir"])
        needles = [
            (0.10, "Configuração de rede: o servidor Alpha-Orion escuta exclusivamente na porta TCP 7419."),
            (0.50, "Configuração de rede: o servidor Beta-Vega escuta exclusivamente na porta TCP 8823."),
            (0.88, "Configuração de rede: o servidor Gamma-Lyra escuta exclusivamente na porta TCP 9157."),
        ]
        hay = build_realistic_haystack(tok, 220_000, needles)
        resp_mn = http_json(
            f"http://{host}:{port}/v1/chat/completions",
            {
                "model": "neutrino-2-fast",
                "messages": [{
                    "role": "user",
                    "content": hay + "\n\nListe as portas TCP exatas de Alpha-Orion, Beta-Vega e Gamma-Lyra.",
                }],
                "max_tokens": 96,
                "temperature": 0.0,
            },
            timeout=180.0,
        )
        ans_mn = (resp_mn["choices"][0]["message"]["content"] or "").strip()
        tm_mn = resp_mn["hyper_telemetry"]
        ok_mn = all(p in ans_mn for p in ("7419", "8823", "9157"))
        print(
            f"    Input={resp_mn['usage']['prompt_tokens']:,} -> Active={resp_mn['usage']['active_prompt_tokens']:,} "
            f"({tm_mn['last_ctx_compression']}x) | prefill={tm_mn['last_prefill_tok_s']:.1f} tok/s | "
            f"decode={tm_mn['last_decode_tok_s']:.2f} tok/s | Phys={tm_mn['phys_footprint_gb']:.3f}GB",
            flush=True,
        )
        print(f"    Answer={ans_mn!r}\n    PASS (3/3)={ok_mn}", flush=True)
        assert ok_mn, f"3-needle E2E failed: {ans_mn!r}"

        # [3] Real Live OpenCode Run (Native Tool Call + Multi-Turn KV Prefix Cache Hit!)
        print("\n[3] Real Live OpenCode Run (`opencode run`) with Native Tool Calling & KV Prefix Cache...", flush=True)
        oc_bin = find_opencode_bin()
        assert oc_bin, "opencode binary not found"
        env = os.environ.copy()
        local_bin = str(Path.home() / ".local" / "bin")
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"

        log_offset = log_path.stat().st_size if log_path.exists() else 0
        t0 = time.perf_counter()
        oc_res = subprocess.run(
            [
                oc_bin,
                "run",
                "--model", "hyper-neutrino/neutrino-2-fast",
                "--dir", str(Path(__file__).resolve().parent),
                "Use the read tool to inspect lines 1 to 25 of engine.py and reply ONLY with the exact integer value of HN_VOCAB_SIZE.",
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=240,
        )
        dt_oc = time.perf_counter() - t0
        oc_out = (oc_res.stdout or "") + "\n" + (oc_res.stderr or "")
        print(f"    OpenCode exit={oc_res.returncode} wall={dt_oc:.1f}s", flush=True)
        print("    OpenCode output:\n" + "\n".join("      " + ln for ln in oc_out.strip().splitlines()[-15:]), flush=True)

        new_logs = ""
        if log_path.exists():
            with log_path.open("r", encoding="utf-8", errors="replace") as f:
                f.seek(log_offset)
                new_logs = f.read()
        turn_lines = [ln for ln in new_logs.splitlines() if "[HyperNeutrino-M1] model=" in ln]
        print("    Server turns during OpenCode session:", flush=True)
        for ln in turn_lines:
            print("      " + ln, flush=True)

        assert oc_res.returncode == 0, f"OpenCode failed: {oc_out}"
        assert "200058" in oc_out, f"OpenCode did not read HN_VOCAB_SIZE=200058: {oc_out}"
        if proc is not None:
            assert any(_re.search(r"tools=[1-9]\d*", ln) for ln in turn_lines), f"Expected real tool call in server logs: {turn_lines}"

        # [4] Short-context (< 16K) exact pass-through + throughput verification
        print("\n[4] Short-Context (<16K) Verbatim Pass-Through & Decode Speed Regression Check...", flush=True)
        resp_8k = http_json(
            f"http://{host}:{port}/v1/chat/completions",
            {
                "model": "neutrino-2-fast",
                "messages": [{
                    "role": "user",
                    "content": "Write a concise Python function implementing binary search on a sorted list with docstring and complexity note.",
                }],
                "max_tokens": 128,
                "temperature": 0.0,
            },
            timeout=120.0,
        )
        tm_8k = resp_8k["hyper_telemetry"]
        print(
            f"    virtual_active={tm_8k['last_virtual_active']} | prefill={tm_8k['last_prefill_tok_s']:.1f} tok/s "
            f"({tm_8k['last_prefill_path']}) | decode={tm_8k['last_decode_tok_s']:.2f} tok/s ({tm_8k['last_gen_tokens']} tok) | "
            f"Phys={tm_8k['phys_footprint_gb']:.3f}GB | GPU={tm_8k['gpu_allocated_gb']:.3f}/{tm_8k['gpu_budget_gb']:.3f}GB",
            flush=True,
        )
        assert tm_8k["last_virtual_active"] is False, "Short prompt should be 100% verbatim pass-through!"
        assert tm_8k["last_decode_tok_s"] >= 10.0, f"Decode too slow: {tm_8k['last_decode_tok_s']}"

        # Final status snapshot
        st = http_json(f"http://{host}:{port}/health")
        print(
            f"\nALL LIVE OPENCODE & 256K CHECKS PASSED! "
            f"(Server running on http://{host}:{port}/v1 | Phys={st['phys_footprint_gb']:.3f}GB | GPU={st['gpu_allocated_gb']:.3f}/{st['gpu_budget_gb']:.3f}GB)",
            flush=True,
        )
        return 0
    finally:
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), _signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
        if orig_cfg is not None:
            try:
                DEFAULT_OPENCODE_CONFIG.write_bytes(orig_cfg)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
