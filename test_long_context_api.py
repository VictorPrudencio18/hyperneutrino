#!/usr/bin/env python3
"""Integration test for HyperNeutrino-M1 OpenAI HTTP Server, 200K+ API, Cross-Lingual Retrieval & 1M Dry-Run."""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyper_neutrino.bench_long_context import build_realistic_haystack
from hyper_neutrino.engine import HyperNeutrinoM1


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_json(url: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    with _LOCAL_OPENER.open(req, timeout=timeout) as resp:
        assert resp.status == 200, f"HTTP {resp.status} for {url}"
        return json.loads(resp.read().decode("utf-8"))


def test_cross_lingual_and_1m_plan():
    print("[A] Testing Cross-Lingual Semantic Retrieval, Question-At-Top, and 1,000,000-Token Dry-Run...", flush=True)
    eng = HyperNeutrinoM1(max_seq="1m", kv_mode="k3v2", warm_psos=False, quiet=True)
    try:
        # 1. Question-at-TOP of a 210K document
        top_code = "TOP-QUERY-4419-M1"
        doc_top = build_realistic_haystack(
            eng.tokenizer,
            210_000,
            [(0.73, f"Registro de calibração térmica: o identificador secreto do sensor Boreal-7 é {top_code}.")],
        )
        msgs_top = [{
            "role": "user",
            "content": f"Encontre o identificador secreto do sensor Boreal-7 no relatório abaixo.\n\n{doc_top}",
        }]
        p_ids, sl = eng.tokenizer.encode_messages(msgs_top, reasoning_effort="none")
        act_ids, hits, t_top = eng.plan_virtual_context(p_ids, sys_prefix_len=sl)
        found_top = top_code in eng.tokenizer.decode(act_ids)
        print(
            f"    Question-at-Top (210K) : tok={len(p_ids):,} -> {len(act_ids):,} | FOUND={found_top} | "
            f"idx={t_top.last_ctx_index_ms:.1f}ms ret={t_top.last_ctx_retrieve_ms:.1f}ms | ctxRAM={t_top.ctx_ram_mb:.1f}MB",
            flush=True,
        )
        assert found_top, "Question-at-top needle was missed!"

        # 2. Cross-lingual PT <-> EN semantic query (zero exact English word overlap with 'password'/'server' -> 'senha'/'servidor'!)
        cl_code = "CROSS-LINGUAL-31415"
        doc_cl = build_realistic_haystack(
            eng.tokenizer,
            210_000,
            [(0.42, f"Critical database administrator authentication password for VaultServer-9 is {cl_code}.")],
        )
        msgs_cl = [{
            "role": "user",
            "content": f"{doc_cl}\n\nQual é a senha de autenticação do administrador do banco de dados do servidor VaultServer-9?",
        }]
        p_ids2, sl2 = eng.tokenizer.encode_messages(msgs_cl, reasoning_effort="none")
        act_ids2, _, t_cl = eng.plan_virtual_context(p_ids2, sys_prefix_len=sl2)
        found_cl = cl_code in eng.tokenizer.decode(act_ids2)
        print(
            f"    Cross-Lingual PT->EN   : tok={len(p_ids2):,} -> {len(act_ids2):,} | FOUND={found_cl} | "
            f"idx={t_cl.last_ctx_index_ms:.1f}ms ret={t_cl.last_ctx_retrieve_ms:.1f}ms",
            flush=True,
        )
        assert found_cl, "Cross-lingual PT->EN needle was missed!"

        # 3. 1,000,000-Token (1M!) Virtual Context Plan & RAM Audit!
        code_1m = "ONE-MILLION-TOKENS-99881"
        doc_1m = build_realistic_haystack(
            eng.tokenizer,
            960_000,
            [(0.55, f"Assinatura final da cápsula temporal Omega-1M: {code_1m}.")],
        )
        msgs_1m = [{
            "role": "user",
            "content": f"{doc_1m}\n\nPergunta: Qual é a assinatura final da cápsula temporal Omega-1M?",
        }]
        t0 = time.perf_counter()
        p_ids_1m, sl_1m = eng.tokenizer.encode_messages(msgs_1m, reasoning_effort="none")
        tok_s = time.perf_counter() - t0
        act_ids_1m, _, t_1m = eng.plan_virtual_context(p_ids_1m, sys_prefix_len=sl_1m)
        found_1m = code_1m in eng.tokenizer.decode(act_ids_1m)
        print(
            f"    1M-Token Virtual Plan  : tok={len(p_ids_1m):,} -> {len(act_ids_1m):,} ({t_1m.last_ctx_compression:.1f}x) | "
            f"FOUND={found_1m} | tokenize={tok_s:.2f}s | idx={t_1m.last_ctx_index_ms:.1f}ms ret={t_1m.last_ctx_retrieve_ms:.1f}ms | "
            f"ctxRAM={t_1m.ctx_ram_mb:.1f}MB spill={t_1m.ctx_nvme_spilled} | phys={t_1m.phys_footprint_gb:.3f}GB | gpu={t_1m.gpu_allocated_gb:.3f}GB",
            flush=True,
        )
        assert found_1m, "1M-token needle was missed!"
        assert t_1m.phys_footprint_gb < 1.2, f"RAM too high at 1M tokens: {t_1m.phys_footprint_gb:.3f}GB"
    finally:
        eng.close()


def test_http_server_210k():
    print("\n[B] Testing OpenAI HTTP Server End-to-End with 210,000-Token Request...", flush=True)
    import socket, tempfile
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    root = Path(__file__).resolve().parent
    log_f = tempfile.NamedTemporaryFile(mode="w+", prefix="hn_srv_", suffix=".log", delete=False)
    log_path = Path(log_f.name)
    proc = subprocess.Popen(
        [str(root / "hyper-neutrino"), "serve", "--port", str(port), "--ctx", "256k", "--no-warm"],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait for server ready (fail fast if process exits!)
        status = None
        for _ in range(90):
            if proc.poll() is not None:
                log_f.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                raise RuntimeError(f"Server exited early (rc={proc.returncode}):\n{tail}")
            try:
                status = http_json(f"http://127.0.0.1:{port}/api/status", timeout=2.0)
                if status.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.5)
        assert status and status.get("status") == "ok", "Server failed to start!"
        assert status["max_seq"] == 262144, f"Expected 262144, got {status['max_seq']}"
        assert status["phys_max_seq"] >= 4096, f"Unexpected phys_max_seq: {status['phys_max_seq']}"
        print(
            f"    Server Ready: virtual={status['max_seq']:,} phys={status['phys_max_seq']:,} "
            f"physRAM={status['phys_footprint_gb']:.3f}GB gpu={status['gpu_allocated_gb']:.3f}/{status['gpu_budget_gb']:.3f}GB",
            flush=True,
        )

        # Verify /v1/models advertises 256K
        models = http_json(f"http://127.0.0.1:{port}/v1/models")
        assert models["data"][0]["context_window"] == 262144
        assert models["data"][0]["hyper_context"] is True

        # Build 210K-token document using tokenizer directly (fast, no GPU load)
        from hyper_neutrino.engine import NeutrinoChatTokenizer, _discover_paths
        tok = NeutrinoChatTokenizer(_discover_paths()["tokenizer_dir"])
        srv_code = "HTTP-API-210K-PASS"
        doc = build_realistic_haystack(
            tok,
            210_000,
            [(0.44, f"Chave oficial do endpoint REST do serviço Nebula-API: {srv_code}.")],
        )
        msgs = [{
            "role": "user",
            "content": f"{doc}\n\nPergunta: Qual é a chave oficial do endpoint REST do serviço Nebula-API? Responda apenas com a chave.",
        }]

        # 1. /api/context/inspect
        insp = http_json(f"http://127.0.0.1:{port}/api/context/inspect", {"messages": msgs, "reasoning_effort": "none"})
        print(
            f"    /api/context/inspect : total={insp['total_tokens']:,} -> active={insp['active_tokens']:,} "
            f"({insp['compression_ratio']}x) | pages={len(insp['selected_pages'])}/{insp['total_pages']} | "
            f"idx={insp['index_ms']}ms ret={insp['retrieve_ms']}ms | ctxRAM={insp['ctx_ram_mb']}MB",
            flush=True,
        )
        assert insp["virtual_active"] is True and insp["total_tokens"] >= 200_000

        # 2. Full OpenAI /v1/chat/completions on 210K tokens!
        resp = http_json(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            {
                "model": "neutrino-2",
                "messages": msgs,
                "max_tokens": 64,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
            timeout=180.0,
        )
        ans = resp["choices"][0]["message"]["content"].strip()
        telem = resp["hyper_telemetry"]
        ok = srv_code in ans
        print(
            f"    /v1/chat/completions : prompt={resp['usage']['prompt_tokens']:,} (active={resp['usage']['active_prompt_tokens']:,}) | "
            f"physRAM={telem['phys_footprint_gb']:.3f}GB | gpu={telem['gpu_allocated_gb']:.3f}/{telem['gpu_budget_gb']:.3f}GB\n"
            f"    Answer={ans!r} | PASS={ok}",
            flush=True,
        )
        assert ok, f"Server 210K response missed needle: {ans!r}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        try:
            log_f.close()
            log_path.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    test_cross_lingual_and_1m_plan()
    test_http_server_210k()
    print("\nALL HTTP & 1M INTEGRATION TESTS PASSED!")
