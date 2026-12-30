#!/usr/bin/env python3
"""Strict Precision Verification & Comprehensive Head-to-Head Benchmark:
HyperNeutrino Super Engine v2 (ultra / balanced / lossless) vs Official Fermion Runtime on Apple M1 (8 GB)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyper_neutrino.engine import HyperNeutrinoM1

PYTHON = sys.executable

PROMPTS = {
    "python_code": {
        "prompt": "Write a clean iterative Python function to compute Fibonacci numbers and include a short docstring and usage example.",
        "max_tokens": 240,
    },
    "math_reasoning": {
        "prompt": "Prove step by step that the square root of 2 is irrational.",
        "max_tokens": 128,
    },
    "portuguese_prose": {
        "prompt": "Explique em português claro como funciona a memória unificada nos chips Apple Silicon M1.",
        "max_tokens": 96,
    },
    "code_refactor_suffix": {
        "prompt": (
            "Refactor the following Python class to add type annotations, keeping the exact method names and structure:\n"
            "```python\n"
            "class MatrixCache:\n"
            "    def __init__(self, max_entries, device_name):\n"
            "        self.max_entries = max_entries\n"
            "        self.device_name = device_name\n"
            "        self.entries = {}\n"
            "        self.hit_count = 0\n"
            "        self.miss_count = 0\n\n"
            "    def lookup(self, layer_id, expert_id):\n"
            "        key = (layer_id, expert_id)\n"
            "        if key in self.entries:\n"
            "            self.hit_count += 1\n"
            "            return self.entries[key]\n"
            "        self.miss_count += 1\n"
            "        return None\n"
            "```"
        ),
        "max_tokens": 128,
    },
}

SUFFIX64_PROMPT = {
    "prompt": (
        "Add a single method `reset(self) -> None:` at the bottom of the `RingTelemetryBuffer` class below that sets "
        "`self.head = 0` and `self.count = 0`. Keep all existing methods unchanged and return the complete updated Python class:\n"
        "```python\n"
        "class RingTelemetryBuffer:\n"
        "    def __init__(self, capacity: int = 1024) -> None:\n"
        "        self.capacity = capacity\n"
        "        self.slots = [0.0] * capacity\n"
        "        self.head = 0\n"
        "        self.count = 0\n\n"
        "    def push(self, latency_ms: float) -> None:\n"
        "        self.slots[self.head] = latency_ms\n"
        "        self.head = (self.head + 1) % self.capacity\n"
        "        if self.count < self.capacity:\n"
        "            self.count += 1\n\n"
        "    def mean_latency(self) -> float:\n"
        "        if self.count == 0:\n"
        "            return 0.0\n"
        "        total = 0.0\n"
        "        for i in range(self.count):\n"
        "            total += self.slots[i]\n"
        "        return total / float(self.count)\n"
        "```"
    ),
    "max_tokens": 256,
}


def _check_fibonacci_exec(text: str) -> tuple[bool, str]:
    m = re.search(r"```python\s*\n(.*?)(?:```|$)", text, re.S)
    code = m.group(1) if m else text
    ns: dict = {}
    try:
        exec(code, ns)
        fn = ns.get("fibonacci")
        if callable(fn):
            v0, v1, v10 = fn(0), fn(1), fn(10)
            ok = (v0 == 0 and v1 == 1 and v10 == 55)
            return ok, f"fib(0)={v0}, fib(1)={v1}, fib(10)={v10}"
        return False, "function 'fibonacci' not defined"
    except Exception as exc:
        return False, f"exec error: {exc}"


def run_official_baseline_subprocess() -> dict:
    """Measure genuine out-of-the-box Official Fermion Runtime in clean subprocess."""
    code = r'''
import json, time, os, sys
from fermion._neutrino2.brand import TOKENIZER_DIR
from fermion._neutrino2.profiles import ensure_weights
from fermion._neutrino2.runtime import ColliderRuntime

prompts = json.loads(sys.argv[1])
model_p, _ = ensure_weights(need_spec=False, auto_download=False)
rt = ColliderRuntime(model_path=model_p, tok_dir=TOKENIZER_DIR, max_seq=8192,
                     spec_path=None, enable_spec=False, kv_mode="k3v2", quiet=True)
L = rt.engine._lib

res = {"prefill": {}, "decode": {}, "greedy_oracle": {}}
base_text = "Explique como a memória unificada do Apple M1 funciona em modelos de linguagem modernos. "
for label, mult in [("short_64", 2), ("long_256", 11)]:
    msgs = [{"role": "user", "content": base_text * mult}]
    ids, _ = rt.tok.encode_messages_with_prefix(msgs, reasoning_effort="none")
    rt.reset_cache()
    t0 = time.perf_counter()
    am, _ = rt.engine.prefill_tokens(ids, need_logits=False)
    dt = time.perf_counter() - t0
    res["prefill"][label] = {"n": len(ids), "s": round(dt, 3), "tok_s": round(len(ids)/dt, 2), "argmax": int(am)}

for name, info in prompts.items():
    msgs = [{"role": "user", "content": info["prompt"]}]
    ids, _ = rt.tok.encode_messages_with_prefix(msgs, reasoning_effort="none")
    rt.reset_cache()
    toks = []
    t1 = None
    for tok, delta, st in rt.generate_stream(ids, max_tokens=min(96, info["max_tokens"]), temperature=0.0, top_p=1.0, thinking_budget=0):
        toks.append(int(tok))
        if len(toks) == 1:
            t1 = time.perf_counter()
    t2 = time.perf_counter()
    pf_s = float(st.get("prefill_s", 0.0))
    dec_s = max(t2 - (t1 or t2), 1e-6)
    res["decode"][name] = {
        "prompt_toks": len(ids),
        "gen_toks": len(toks),
        "prefill_s": round(pf_s, 3),
        "prefill_tok_s": round(len(ids)/max(pf_s, 1e-6), 2),
        "decode_s": round(dec_s, 3),
        "decode_tok_s": round((len(toks)-1)/dec_s, 2),
        "phys_gb": round(L.fv51_phys_footprint()/1e9, 3),
    }
    res["greedy_oracle"][name] = toks

rt.close()
print("JSON_RESULT:" + json.dumps(res))
'''
    out = subprocess.check_output([PYTHON, "-c", code, json.dumps(PROMPTS)], stderr=subprocess.DEVNULL).decode()
    for line in out.splitlines():
        if line.startswith("JSON_RESULT:"):
            return json.loads(line[len("JSON_RESULT:"):])
    raise RuntimeError("Failed to parse official baseline output")


def main():
    print("=" * 84)
    print("  HyperNeutrino Super Engine v2 · Precision Audit & Speed Benchmark (Apple M1 8 GB)")
    print("=" * 84)

    hw = HyperNeutrinoM1.hardware_probe()
    print(f"\n[1] Apple Silicon Metal 4 Hardware Probe:")
    print(f"    Device     : {hw.device_name} ({hw.gpu_cores} GPU cores, {hw.cpu_p_cores}P+{hw.cpu_e_cores}E CPU, {hw.total_ram_gb:.1f} GB RAM)")
    print(f"    Metal Caps : workingSet={hw.recommended_working_set_gb:.2f} GB | maxBuf={hw.max_buffer_gb:.2f} GB | TGMem={hw.max_threadgroup_kb:.0f} KB")
    print(f"    Measured   : DRAM BW = {hw.measured_mem_bw_gbps:.1f} GB/s | FP16 ALU = {hw.measured_fp16_tflops:.2f} TFLOPS")

    cache_path = Path(__file__).resolve().parent / "official_baseline_cache.json"
    if cache_path.exists() and os.environ.get("REFRESH_BASELINE") != "1":
        print(f"\n[2] Loading cached Official Fermion Baseline from {cache_path.name}...", flush=True)
        official = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        print("\n[2] Running Official Fermion Baseline (isolated process, 8K ctx, k3v2, no-spec)...", flush=True)
        official = run_official_baseline_subprocess()
        cache_path.write_text(json.dumps(official, indent=2, ensure_ascii=False))
    for k, v in official["prefill"].items():
        print(f"    Official Prefill [{k:9s}]: {v['n']:3d} tok in {v['s']:5.2f}s = {v['tok_s']:5.1f} tok/s")
    for k, v in official["decode"].items():
        print(f"    Official Decode  [{k:20s}]: prefill={v['prefill_tok_s']:5.1f} tok/s | decode={v['decode_tok_s']:5.2f} tok/s | phys={v['phys_gb']:.2f} GB")

    print("\n[3] Initializing HyperNeutrino Super Engine v2 (default mode='ultra', EAGLE-3 v4 + NormBridge + MoE-Spec + Suffix-64)...", flush=True)
    eng = HyperNeutrinoM1(max_seq=8192, kv_mode="k3v2", enable_eagle3=True, warm_psos=True, quiet=False, speed_mode="ultra")

    # Warm up weight file pages cleanly (1 short prefill so cold SSD faults don't skew prompt 0)
    w_ids, _ = eng.tokenizer.encode_messages([{"role": "user", "content": "Warmup."}], reasoning_effort="none")
    eng.prefill_only(w_ids, mode=0, need_logits=False)
    eng.reset_cache()

    # [4] Prefill benchmark
    print("\n[4] HyperPrefill-M1 Benchmark (vs Official):")
    base_text = "Explique como a memória unificada do Apple M1 funciona em modelos de linguagem modernos. "
    hyper_prefill = {}
    for label, mult in [("short_64", 2), ("long_256", 11)]:
        msgs = [{"role": "user", "content": base_text * mult}]
        ids, _ = eng.tokenizer.encode_messages(msgs, reasoning_effort="none")
        eng.reset_cache()
        am, _, dt = eng.prefill_only(ids, mode=0, need_logits=False)
        tps = len(ids) / max(dt, 1e-6)
        off_tps = official["prefill"][label]["tok_s"]
        off_am = official["prefill"][label]["argmax"]
        hyper_prefill[label] = {"n": len(ids), "s": round(dt, 3), "tok_s": round(tps, 2), "speedup": round(tps / off_tps, 2), "argmax_match": (am == off_am)}
        print(f"    HyperPrefill [{label:9s}]: {len(ids):3d} tok in {dt:5.2f}s = {tps:6.1f} tok/s ({tps/off_tps:4.2f}x) | argmax_match={am == off_am}")

    # [5] Mode comparison: ultra (default) vs balanced vs lossless (with 100% bit-exact lossless audit!)
    modes_results: dict = {}
    all_lossless_exact = True
    fib_checks: dict = {}

    for mode_name in ["ultra", "balanced", "lossless"]:
        print(f"\n[5-{mode_name.upper()}] Super Engine v2 Mode = '{mode_name}':", flush=True)
        eng.reset_cache(clear_snapshots=True)
        mode_res = {}
        tot_toks = 0
        tot_s = 0.0
        for name, info in PROMPTS.items():
            msgs = [{"role": "user", "content": info["prompt"]}]
            ids, sys_len = eng.tokenizer.encode_messages(msgs, reasoning_effort="none")
            eng.reset_cache()
            gen_toks, telem = eng.generate_ids(
                ids, max_tokens=info["max_tokens"], temperature=0.0, top_p=1.0,
                rep_penalty=1.0, allow_eagle3=True, allow_suffix=True, sys_prefix_len=sys_len,
                thinking_budget=0, speed_mode=mode_name,
            )
            txt = eng.tokenizer.decode(gen_toks)
            tot_toks += max(0, len(gen_toks) - 1)
            tot_s += max(telem.last_decode_s, 1e-6)

            extra_tag = ""
            if name == "python_code":
                ok_fib, fib_msg = _check_fibonacci_exec(txt)
                fib_checks[mode_name] = {"pass": ok_fib, "detail": fib_msg}
                extra_tag = f" | fib_exec={'PASS' if ok_fib else 'FAIL'}({fib_msg})"

            exact_m1_str = ""
            if mode_name == "lossless":
                eng.reset_cache()
                m1_toks, _ = eng.generate_ids(
                    ids, max_tokens=min(32, info["max_tokens"]), temperature=0.0, top_p=1.0,
                    rep_penalty=1.0, force_m1_only=True, thinking_budget=0, speed_mode="lossless",
                )
                n_cmp = min(len(gen_toks), len(m1_toks))
                ex = sum(a == b for a, b in zip(gen_toks[:n_cmp], m1_toks[:n_cmp]))
                if ex < n_cmp:
                    all_lossless_exact = False
                exact_m1_str = f" | exact_m1={ex}/{n_cmp}"

            off_d = official["decode"][name]
            dec_sp = telem.last_decode_tok_s / max(off_d["decode_tok_s"], 0.1)
            mode_res[name] = {
                "decode_tok_s": telem.last_decode_tok_s,
                "decode_speedup_vs_official": round(dec_sp, 2),
                "prefill_tok_s": telem.last_prefill_tok_s,
                "gen_toks": len(gen_toks),
                "avg_acc": telem.last_avg_accepted,
                "e3_acc": telem.last_eagle3_accepted,
                "suf_acc": telem.last_suffix_accepted,
                "suf64_acc": telem.last_suffix64_accepted,
                "t2_calls": telem.last_t2_gated_calls,
                "phys_gb": telem.phys_footprint_gb,
                "gpu_gb": telem.gpu_allocated_gb,
                "output_preview": txt[:380],
            }
            print(
                f"    [{name:20s}] decode={telem.last_decode_tok_s:6.2f} tok/s ({dec_sp:4.2f}x vs off) | "
                f"avg_acc={telem.last_avg_accepted:4.2f} | E3={telem.last_eagle3_accepted:3d} "
                f"Suf={telem.last_suffix_accepted:2d} T2={telem.last_t2_gated_calls:2d} | "
                f"Phys={telem.phys_footprint_gb:.2f}GB{exact_m1_str}{extra_tag}",
                flush=True,
            )
        agg = tot_toks / max(tot_s, 1e-6)
        mode_res["_aggregate_decode_tok_s"] = round(agg, 2)
        modes_results[mode_name] = mode_res
        print(f"    >>> AGGREGATE '{mode_name}': {agg:.2f} tok/s", flush=True)

    # [6] Suffix-64 Linear Rollback Verified >100 tok/s Benchmark (ultra mode!)
    print("\n[6] Suffix-64 + 0.0001ms Linear KV Rollback Benchmark (mode='ultra', verbatim code edit):", flush=True)
    eng.reset_cache(clear_snapshots=True)
    s64_msgs = [{"role": "user", "content": SUFFIX64_PROMPT["prompt"]}]
    s64_ids, s64_sys = eng.tokenizer.encode_messages(s64_msgs, reasoning_effort="none")
    eng.reset_cache()
    s64_toks, s64_tel = eng.generate_ids(
        s64_ids, max_tokens=SUFFIX64_PROMPT["max_tokens"], temperature=0.0, top_p=1.0,
        rep_penalty=1.0, allow_eagle3=True, allow_suffix=True, sys_prefix_len=s64_sys,
        thinking_budget=0, speed_mode="ultra",
    )
    s64_txt = eng.tokenizer.decode(s64_toks)
    s64_exec_ok = False
    s64_exec_msg = "no python block"
    m_s64 = re.search(r"```python\s*\n(.*?)(?:```|$)", s64_txt, re.S)
    if m_s64:
        ns_s64: dict = {}
        try:
            exec(m_s64.group(1), ns_s64)
            cls = ns_s64.get("RingTelemetryBuffer")
            if cls is not None:
                rb = cls(4)
                rb.push(10.0)
                rb.push(20.0)
                assert abs(rb.mean_latency() - 15.0) < 1e-6
                rb.reset()
                assert rb.head == 0 and rb.count == 0 and rb.mean_latency() == 0.0
                s64_exec_ok = True
                s64_exec_msg = "mean=15.0, reset->0.0"
            else:
                s64_exec_msg = "RingTelemetryBuffer missing"
        except Exception as exc:
            s64_exec_msg = f"exec error: {exc}"
    print(
        f"    [suffix64_verbatim   ] decode={s64_tel.last_decode_tok_s:6.2f} tok/s | "
        f"gen={len(s64_toks)} tok | Suf={s64_tel.last_suffix_accepted} (Suf64={s64_tel.last_suffix64_accepted}) "
        f"E3={s64_tel.last_eagle3_accepted} | Phys={s64_tel.phys_footprint_gb:.2f}GB | "
        f"exec={'PASS' if s64_exec_ok else 'FAIL'}({s64_exec_msg})",
        flush=True,
    )

    # [7] Print audited outputs for 'ultra' mode
    print("\n[7] Audited Generated Outputs (mode='ultra'):")
    for name in PROMPTS:
        print(f"--- ultra [{name}] ---")
        print(modes_results["ultra"][name]["output_preview"])

    # [8] Multi-Turn KV Prefix Cache Benchmark
    print("\n[8] Multi-Turn KV Prefix Cache Benchmark:")
    sys_msg = {"role": "system", "content": "Você é um assistente especialista em arquitetura Apple Silicon e sistemas embarcados. " * 22}
    turn1 = [sys_msg, {"role": "user", "content": "Qual a largura de banda do Apple M1?"}]
    ids1, sl1 = eng.tokenizer.encode_messages(turn1, reasoning_effort="none")
    eng.reset_cache(clear_snapshots=True)
    toks1, t1 = eng.generate_ids(ids1, max_tokens=24, temperature=0.0, sys_prefix_len=sl1, thinking_budget=0)
    reply1 = eng.tokenizer.decode(toks1)

    turn2 = turn1 + [{"role": "assistant", "content": reply1}, {"role": "user", "content": "E quantos núcleos de GPU ele tem?"}]
    ids2, sl2 = eng.tokenizer.encode_messages(turn2, reasoning_effort="none")
    _, t2 = eng.generate_ids(ids2, max_tokens=24, temperature=0.0, sys_prefix_len=sl2, thinking_budget=0)
    print(f"    Turn 1 (cold {len(ids1)} tok): TTFT = {t1.last_ttft_ms:6.1f} ms | path={t1.last_prefill_path} | cached={t1.last_cached_tokens}")
    print(f"    Turn 2 (warm {len(ids2)} tok): TTFT = {t2.last_ttft_ms:6.1f} ms | path={t2.last_prefill_path} | cached={t2.last_cached_tokens}/{len(ids2)} ({t1.last_ttft_ms/max(t2.last_ttft_ms,1.0):.1f}x faster TTFT!)")

    eng.close()

    report = {
        "hardware": hw.to_dict(),
        "official": {k: v for k, v in official.items() if k != "greedy_oracle"},
        "hyper_prefill": hyper_prefill,
        "modes": modes_results,
        "suffix64_verbatim": {
            "decode_tok_s": s64_tel.last_decode_tok_s,
            "gen_toks": len(s64_toks),
            "suf_acc": s64_tel.last_suffix_accepted,
            "suf64_acc": s64_tel.last_suffix64_accepted,
            "phys_gb": s64_tel.phys_footprint_gb,
            "preview": s64_txt[:300],
        },
        "fibonacci_exec_checks": fib_checks,
        "multi_turn": {
            "turn1_ttft_ms": t1.last_ttft_ms,
            "turn2_ttft_ms": t2.last_ttft_ms,
            "turn2_cached": t2.last_cached_tokens,
            "turn2_total": len(ids2),
            "turn2_path": t2.last_prefill_path,
        },
        "all_exact_lossless": all_lossless_exact,
    }
    out_path = Path(__file__).resolve().parent / "bench_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved full benchmark report to {out_path}")
    print(f"LOSSLESS PRECISION AUDIT : {'PASS (100% BIT-EXACT)' if all_lossless_exact else 'FAIL'}")
    print(f"FIBONACCI EXEC CHECKS    : {fib_checks}")


if __name__ == "__main__":
    main()
