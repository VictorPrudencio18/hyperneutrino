#!/usr/bin/env python3
"""Comprehensive 200K-512K Long-Context Accuracy, Multi-Hop & RAM Stress Benchmark for HyperNeutrino-M1."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyper_neutrino.engine import HyperNeutrinoM1


# Diverse technical & narrative paragraphs so haystack has realistic lexical/IDF diversity
_HAYSTACK_PARAGRAPHS = [
    "In modern unified-memory architectures such as Apple Silicon, CPU and GPU share a coherent physical address space over high-bandwidth LPDDR4X channels, eliminating explicit PCIe host-to-device transfers during tensor streaming.",
    "Os sistemas operacionais modernos utilizam paginação sob demanda e algoritmos de substituição baseados em listas ativas e inativas para equilibrar cache de arquivos e memória anônima sem disparar tempestades de swap.",
    "Distributed consensus protocols separate leader election from log replication so that transient network partitions never compromise linearizability of committed state-machine transitions across quorum replicas.",
    "Na engenharia de compiladores, a alocação de registradores por coloração de grafos e o escalonamento de instruções permitem explorar paralelismo em nível de instrução em pipelines superescalares ARM64.",
    "Relational query optimizers estimate cardinality using histograms and hyperloglog sketches before selecting between hash joins, sort-merge joins, and index nested-loop execution plans over partitioned tables.",
    "A compressão de cache KV em modelos Transformer de contexto longo reduz drasticamente o tráfego de banda de memória, sobretudo quando camadas de atenção local por janela deslizante são combinadas com poucas camadas globais.",
    "Microkernel telemetry pipelines aggregate ring-buffer counters at microsecond resolution while maintaining bounded memory overhead through lock-free single-producer single-consumer queues.",
    "Em sistemas embarcados de baixa latência, o pré-aquecimento determinístico de caches L1 e SRAM de threadgroup evita picos de jitter no primeiro quadro de computação em GPUs móveis.",
    "Cryptographic key derivation functions deliberately increase memory hardness using Argon2 or scrypt iterations so offline brute-force attacks become bandwidth-limited on specialized ASIC clusters.",
    "Arquiteturas Mixture-of-Experts ativam apenas uma fração esparsa dos parâmetros totais por token, convertendo gargalos puramente computacionais em desafios de localidade de cache e roteamento eficiente.",
    "Observability platforms correlate distributed trace spans, structured logs, and percentile latency histograms across microservices to isolate tail-latency regressions introduced by lock contention.",
    "O processamento paralelo com instruções SIMD NEON permite avaliar dezenas de operações vetoriais de ponto flutuante ou inteiros de 8 bits por ciclo de clock em núcleos de eficiência energética.",
]


def build_realistic_haystack(tokenizer, target_tokens: int, needles: List[Tuple[float, str]]) -> str:
    """Build a realistic multi-topic haystack of `target_tokens` tokens with needles inserted at exact fractional depths."""
    sample_blocks = [
        f"[Registro #{idx:05d} · Bloco {idx // 40:03d}] {_HAYSTACK_PARAGRAPHS[idx]} (ref={10000 + (idx * 7919) % 89999})\n\n"
        for idx in range(len(_HAYSTACK_PARAGRAPHS))
    ]
    avg_toks = len(tokenizer.encode_text("".join(sample_blocks))) / len(sample_blocks)
    n_blocks = max(50, int(target_tokens / max(avg_toks, 10.0)))

    # Map fractional depths to exact block indices
    insert_map: Dict[int, List[str]] = {}
    for frac, text in needles:
        bidx = max(2, min(n_blocks - 3, int(frac * n_blocks)))
        insert_map.setdefault(bidx, []).append(text)

    parts: List[str] = []
    for i in range(n_blocks):
        p_txt = _HAYSTACK_PARAGRAPHS[i % len(_HAYSTACK_PARAGRAPHS)]
        parts.append(f"[Registro #{i:05d} · Bloco {i // 40:03d}] {p_txt} (ref={10000 + (i * 7919) % 89999})\n\n")
        if i in insert_map:
            for nt in insert_map[i]:
                parts.append(f"\n>>> NOTA IMPORTANTE #{i:05d}: {nt}\n\n")
    return "".join(parts)


def run_answer(eng: HyperNeutrinoM1, messages: List[Dict[str, str]], max_tokens: int = 96, active_budget: int = 0) -> tuple[str, dict]:
    ids, sys_len = eng.tokenizer.encode_messages(messages, reasoning_effort="none")
    eng.reset_cache(clear_snapshots=False)
    gen_ids, telem = eng.generate_ids(
        prompt_ids=ids,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        rep_penalty=1.0,
        allow_eagle3=True,
        allow_suffix=True,
        sys_prefix_len=sys_len,
        thinking_budget=0,
        active_budget=active_budget,
    )
    return eng.tokenizer.decode(gen_ids).strip(), telem.to_dict()


def main() -> int:
    print("=" * 84)
    print("  HyperNeutrino Super Engine v2 · HyperContext-M1 (220K - 1M!) Verification & RAM Audit")
    print("=" * 84, flush=True)

    results: Dict[str, object] = {}
    eng = HyperNeutrinoM1(max_seq="1m", kv_mode="k3v2", warm_psos=True, quiet=False, speed_mode="ultra")
    try:
        t0_telem = eng.telemetry()
        print(
            f"\n[0] Engine Boot Telemetry:\n"
            f"    Virtual Window : {t0_telem.max_seq:,} tok ({t0_telem.max_seq // 1024}K)\n"
            f"    Physical GPU KV: {t0_telem.phys_max_seq:,} tok ({t0_telem.phys_max_seq // 1024}K) · Active Budget: {t0_telem.active_ctx_budget:,}\n"
            f"    Memory         : Phys={t0_telem.phys_footprint_gb:.3f} GB | GPU={t0_telem.gpu_allocated_gb:.3f}/{t0_telem.gpu_budget_gb:.3f} GB | Chunked={t0_telem.chunked_prefill_ready}\n",
            flush=True,
        )
        results["boot"] = t0_telem.to_dict()

        # ------------------------------------------------------------------
        # TEST 1: Dry-run Retrieval Audit across 5 depths in 220,000 tokens!
        # ------------------------------------------------------------------
        print("[1] 220,000-Token NIAH Retrieval Audit across 5 depths (5%, 25%, 50%, 75%, 95%)...", flush=True)
        depths = [0.05, 0.25, 0.50, 0.75, 0.95]
        depth_results = []
        for d in depths:
            code = f"NEUTRINO-{int(d * 100):02d}X-7491"
            needle = f"O código secreto de autorização da missão HyperPulse é {code}. Guarde este código exatamente."
            doc = build_realistic_haystack(eng.tokenizer, 220_000, [(d, needle)])
            msgs = [{
                "role": "user",
                "content": f"{doc}\n\nPergunta: Qual é o código secreto de autorização da missão HyperPulse? Responda apenas com o código exato.",
            }]
            p_ids, sys_len = eng.tokenizer.encode_messages(msgs, reasoning_effort="none")
            act_ids, hits, telem = eng.plan_virtual_context(p_ids, sys_prefix_len=sys_len)
            act_txt = eng.tokenizer.decode(act_ids)
            found = code in act_txt
            depth_results.append({
                "depth_pct": int(d * 100),
                "total_tokens": len(p_ids),
                "active_tokens": len(act_ids),
                "found_in_active_window": found,
                "index_ms": telem.last_ctx_index_ms,
                "retrieve_ms": telem.last_ctx_retrieve_ms,
                "ctx_ram_mb": telem.ctx_ram_mb,
                "nvme_spilled": telem.ctx_nvme_spilled,
                "phys_gb": telem.phys_footprint_gb,
            })
            print(
                f"    depth={int(d*100):2d}% | tok={len(p_ids):,d} -> {len(act_ids):,d} ({telem.last_ctx_compression:.1f}x) | "
                f"FOUND={str(found):5s} | idx={telem.last_ctx_index_ms:5.1f}ms ret={telem.last_ctx_retrieve_ms:4.1f}ms | "
                f"ctxRAM={telem.ctx_ram_mb:4.1f}MB spill={telem.ctx_nvme_spilled} | phys={telem.phys_footprint_gb:.3f}GB",
                flush=True,
            )
        results["niah_220k_retrieval_5depths"] = depth_results
        assert all(r["found_in_active_window"] for r in depth_results), "NIAH retrieval missed a depth!"

        # ------------------------------------------------------------------
        # TEST 2: REAL END-TO-END NEUTRINO-2 26.4B GENERATION @ 220K TOKENS (50% depth)
        # ------------------------------------------------------------------
        print("\n[2] END-TO-END Neutrino-2 26.4B Generation @ 220,000+ Tokens (Needle at 50% depth = ~110K tok)...", flush=True)
        secret_220k = "POLARIS-8842-ZETA"
        doc_220k = build_realistic_haystack(
            eng.tokenizer,
            220_000,
            [(0.50, f"Registro de catálogo astronômico: o código de identificação do telescópio Solaris-9 é {secret_220k}.")],
        )
        msgs_220k = [{
            "role": "user",
            "content": f"{doc_220k}\n\nPergunta: Qual é o código de identificação do telescópio Solaris-9? Responda de forma direta citando o código exato.",
        }]
        ans_220k, tel_220k = run_answer(eng, msgs_220k, max_tokens=64)
        ok_220k = secret_220k in ans_220k
        print(
            f"    Total Input: {tel_220k['last_prompt_tokens']:,} tok -> Active GPU: {tel_220k['last_active_prompt_tokens']:,} tok ({tel_220k['last_ctx_compression']}x)\n"
            f"    Prefill    : {tel_220k['last_prefill_tok_s']:.1f} tok/s ({tel_220k['last_prefill_path']}) · Decode: {tel_220k['last_decode_tok_s']:.2f} tok/s\n"
            f"    Memory     : Phys={tel_220k['phys_footprint_gb']:.3f} GB | GPU={tel_220k['gpu_allocated_gb']:.3f}/{tel_220k['gpu_budget_gb']:.3f} GB | Pressure={tel_220k['memory_pressure']}\n"
            f"    Answer     : {ans_220k!r}\n"
            f"    PASS       : {ok_220k}",
            flush=True,
        )
        results["e2e_niah_220k"] = {"pass": ok_220k, "answer": ans_220k, "expected": secret_220k, "telemetry": tel_220k}

        # ------------------------------------------------------------------
        # TEST 3: 220,000-Token MULTI-NEEDLE (3 distant facts @ 10%, 50%, 88%!)
        # ------------------------------------------------------------------
        print("\n[3] END-TO-END 220,000-Token Multi-Needle Synthesis (3 distant servers @ 10%, 50%, 88%)...", flush=True)
        doc_multi = build_realistic_haystack(
            eng.tokenizer,
            220_000,
            [
                (0.10, "Configuração de rede: o servidor Alpha-Orion escuta exclusivamente na porta TCP 7419."),
                (0.50, "Configuração de rede: o servidor Beta-Vega escuta exclusivamente na porta TCP 8823."),
                (0.88, "Configuração de rede: o servidor Gamma-Lyra escuta exclusivamente na porta TCP 9157."),
            ],
        )
        msgs_multi = [{
            "role": "user",
            "content": f"{doc_multi}\n\nPergunta: Quais são as portas TCP exatas dos servidores Alpha-Orion, Beta-Vega e Gamma-Lyra?",
        }]
        ans_multi, tel_multi = run_answer(eng, msgs_multi, max_tokens=96)
        ok_multi = all(p in ans_multi for p in ("7419", "8823", "9157"))
        print(
            f"    Total Input: {tel_multi['last_prompt_tokens']:,} tok -> Active GPU: {tel_multi['last_active_prompt_tokens']:,} tok\n"
            f"    Memory     : Phys={tel_multi['phys_footprint_gb']:.3f} GB | GPU={tel_multi['gpu_allocated_gb']:.3f}/{tel_multi['gpu_budget_gb']:.3f} GB\n"
            f"    Answer     : {ans_multi!r}\n"
            f"    PASS (3/3) : {ok_multi}",
            flush=True,
        )
        results["e2e_multineedle_220k"] = {"pass": ok_multi, "answer": ans_multi, "telemetry": tel_multi}

        # ------------------------------------------------------------------
        # TEST 4: 220,000-Token 2-HOP MULTI-HOP REASONING (15% -> 82% depth!)
        # ------------------------------------------------------------------
        print("\n[4] END-TO-END 220,000-Token 2-Hop Bridging Reasoning (15% -> 82% depth, 147K tok gap!)...", flush=True)
        hop_secret = "LAB-9042-OMEGA"
        doc_hop = build_realistic_haystack(
            eng.tokenizer,
            220_000,
            [
                (0.15, "Organograma técnico: a engenheira chefe responsável pelo subsistema CryoCore é Helena Vasconcelos."),
                (0.82, f"Catálogo de laboratórios: o código de bancada atribuído à pesquisadora Helena Vasconcelos é {hop_secret}."),
            ],
        )
        msgs_hop = [{
            "role": "user",
            "content": f"{doc_hop}\n\nPergunta: Qual é o código de bancada atribuído à engenheira chefe responsável pelo subsistema CryoCore?",
        }]
        ans_hop, tel_hop = run_answer(eng, msgs_hop, max_tokens=96)
        ok_hop = hop_secret in ans_hop
        print(
            f"    Total Input: {tel_hop['last_prompt_tokens']:,} tok -> Active GPU: {tel_hop['last_active_prompt_tokens']:,} tok | 2-Hop Pages: {tel_hop['last_multihop_pages']}\n"
            f"    Memory     : Phys={tel_hop['phys_footprint_gb']:.3f} GB | GPU={tel_hop['gpu_allocated_gb']:.3f}/{tel_hop['gpu_budget_gb']:.3f} GB\n"
            f"    Answer     : {ans_hop!r}\n"
            f"    PASS       : {ok_hop}",
            flush=True,
        )
        results["e2e_multihop_220k"] = {"pass": ok_hop, "answer": ans_hop, "expected": hop_secret, "telemetry": tel_hop}

        # ------------------------------------------------------------------
        # TEST 5: 220,000-Token CamelCase Code + Accent-Folded Query + Multi-Turn Reuse!
        # ------------------------------------------------------------------
        print("\n[5] END-TO-END 220K Code Sub-Identifier + Accent-Folded Query + Multi-Turn Follow-up...", flush=True)
        code_secret = "VAULT-PT-7731"
        doc_code = build_realistic_haystack(
            eng.tokenizer,
            220_000,
            [
                (0.35, f"```python\ndef computeVaultUnlockHash(salt: str) -> str:\n    # Função de autenticação crítica\n    return '{code_secret}'\n```"),
                (0.78, "Relatório de auditoria financeira: o orçamento aprovado para o projeto Atlas-M1 foi exatamente R$ 482.900,00."),
            ],
        )
        # Turn 1: accent-stripped PT query matching CamelCase Python function!
        msgs_t1 = [
            {"role": "user", "content": f"Analise o repositório abaixo e responda minhas perguntas.\n\n{doc_code}\n\nQual valor de retorno a funcao vault unlock hash devolve?"},
        ]
        ans_t1, tel_t1 = run_answer(eng, msgs_t1, max_tokens=64)
        ok_t1 = code_secret in ans_t1

        # Turn 2: follow-up on the SAME 220K conversation asking about a completely different depth (78%)!
        msgs_t2 = msgs_t1 + [
            {"role": "assistant", "content": ans_t1},
            {"role": "user", "content": "Agora verifique no mesmo documento: qual foi o orçamento aprovado para o projeto Atlas-M1?"},
        ]
        ans_t2, tel_t2 = run_answer(eng, msgs_t2, max_tokens=64)
        ok_t2 = "482.900" in ans_t2
        print(
            f"    Turn 1 (Code/Accent) : PASS={ok_t1} | ans={ans_t1!r} | phys={tel_t1['phys_footprint_gb']:.3f}GB\n"
            f"    Turn 2 (Multi-Turn)  : PASS={ok_t2} | ans={ans_t2!r} | idx={tel_t2['last_ctx_index_ms']:.1f}ms | phys={tel_t2['phys_footprint_gb']:.3f}GB",
            flush=True,
        )
        results["e2e_code_and_multiturn_220k"] = {
            "turn1_pass": ok_t1, "turn1_answer": ans_t1, "turn1_telem": tel_t1,
            "turn2_pass": ok_t2, "turn2_answer": ans_t2, "turn2_telem": tel_t2,
        }

        # ------------------------------------------------------------------
        # TEST 6: 500,000-Token (HALF MILLION!) Stress Test on 8 GB Apple M1!
        # ------------------------------------------------------------------
        print("\n[6] 500,000-Token (HALF-MILLION!) Stress & RAM Safety Audit on 8 GB M1...", flush=True)
        secret_500k = "HYPER-500K-M1-OK"
        doc_500k = build_realistic_haystack(
            eng.tokenizer,
            500_000,
            [(0.62, f"Registro científico do experimento Quasar-500K: o código de validação final é {secret_500k}.")],
        )
        msgs_500k = [{
            "role": "user",
            "content": f"{doc_500k}\n\nPergunta: Qual é o código de validação final do experimento Quasar-500K?",
        }]
        ans_500k, tel_500k = run_answer(eng, msgs_500k, max_tokens=64)
        ok_500k = secret_500k in ans_500k
        print(
            f"    Total Input: {tel_500k['last_prompt_tokens']:,} tok -> Active GPU: {tel_500k['last_active_prompt_tokens']:,} tok ({tel_500k['last_ctx_compression']}x)\n"
            f"    Index/Ret  : {tel_500k['last_ctx_index_ms']:.1f}ms / {tel_500k['last_ctx_retrieve_ms']:.1f}ms | HyperCtx RAM: {tel_500k['ctx_ram_mb']:.1f} MB | NVMe Spill: {tel_500k['ctx_nvme_spilled']}\n"
            f"    Memory     : Phys={tel_500k['phys_footprint_gb']:.3f} GB | GPU={tel_500k['gpu_allocated_gb']:.3f}/{tel_500k['gpu_budget_gb']:.3f} GB | Pressure={tel_500k['memory_pressure']}\n"
            f"    Answer     : {ans_500k!r}\n"
            f"    PASS       : {ok_500k}",
            flush=True,
        )
        results["e2e_stress_500k"] = {"pass": ok_500k, "answer": ans_500k, "expected": secret_500k, "telemetry": tel_500k}

        # ------------------------------------------------------------------
        # TEST 7: 1,000,000-Token (ONE MILLION!) Stress & E2E Retrieval Audit on 8 GB Apple M1!
        # ------------------------------------------------------------------
        print("\n[7] 1,000,000-Token (1M!) Stress & E2E Retrieval Audit on 8 GB Apple M1...", flush=True)
        secret_1m = "NOVA-1M-QUANTUM-909"
        doc_1m = build_realistic_haystack(
            eng.tokenizer,
            1_000_000,
            [(0.58, f"Registro científico da expedição Andromeda-1M: o código de validação final é {secret_1m}.")],
        )
        msgs_1m = [{
            "role": "user",
            "content": f"{doc_1m}\n\nPergunta: Qual é o código de validação final da expedição Andromeda-1M?",
        }]
        ans_1m, tel_1m = run_answer(eng, msgs_1m, max_tokens=64)
        ok_1m = secret_1m in ans_1m
        print(
            f"    Total Input: {tel_1m['last_prompt_tokens']:,} tok -> Active GPU: {tel_1m['last_active_prompt_tokens']:,} tok ({tel_1m['last_ctx_compression']}x)\n"
            f"    Index/Ret  : {tel_1m['last_ctx_index_ms']:.1f}ms / {tel_1m['last_ctx_retrieve_ms']:.1f}ms | TTFT={tel_1m['last_ttft_ms']/1000:.2f}s | HyperCtx RAM: {tel_1m['ctx_ram_mb']:.1f} MB | NVMe Spill: {tel_1m['ctx_nvme_spilled']}\n"
            f"    Memory     : Phys={tel_1m['phys_footprint_gb']:.3f} GB | GPU={tel_1m['gpu_allocated_gb']:.3f}/{tel_1m['gpu_budget_gb']:.3f} GB | Pressure={tel_1m['memory_pressure']}\n"
            f"    Answer     : {ans_1m!r}\n"
            f"    PASS       : {ok_1m}",
            flush=True,
        )
        results["e2e_stress_1m"] = {"pass": ok_1m, "answer": ans_1m, "expected": secret_1m, "telemetry": tel_1m}

        all_pass = bool(
            all(r["found_in_active_window"] for r in depth_results)
            and ok_220k
            and ok_multi
            and ok_hop
            and ok_t1
            and ok_t2
            and ok_500k
            and ok_1m
        )
        peak_phys = max(
            tel_220k["phys_footprint_gb"],
            tel_multi["phys_footprint_gb"],
            tel_hop["phys_footprint_gb"],
            tel_t1["phys_footprint_gb"],
            tel_t2["phys_footprint_gb"],
            tel_500k["phys_footprint_gb"],
            tel_1m["phys_footprint_gb"],
        )
        peak_gpu = max(
            tel_220k["gpu_allocated_gb"],
            tel_multi["gpu_allocated_gb"],
            tel_hop["gpu_allocated_gb"],
            tel_t1["gpu_allocated_gb"],
            tel_t2["gpu_allocated_gb"],
            tel_500k["gpu_allocated_gb"],
            tel_1m["gpu_allocated_gb"],
        )
        results["summary"] = {
            "all_pass": all_pass,
            "peak_phys_footprint_gb": peak_phys,
            "peak_gpu_allocated_gb": peak_gpu,
            "max_tested_tokens": tel_1m["last_prompt_tokens"],
        }
        out_path = Path(__file__).resolve().parent / "long_context_bench_results.json"
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print("\n" + "=" * 84)
        print(
            f"  SUMMARY: ALL_PASS={all_pass} | Max Tested={tel_1m['last_prompt_tokens']:,} tok | "
            f"Peak Phys RAM={peak_phys:.3f} GB | Peak GPU={peak_gpu:.3f}/{tel_1m['gpu_budget_gb']:.3f} GB"
        )
        print(f"  Saved report to {out_path}")
        print("=" * 84, flush=True)
        return 0 if all_pass else 1
    finally:
        eng.close()


if __name__ == "__main__":
    raise SystemExit(main())
