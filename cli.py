#!/usr/bin/env python3
"""Command-line interface for HyperNeutrino-M1 (200K-1M+ HyperContext-M1 on Apple M1)."""
from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyper_neutrino.engine import HyperNeutrinoM1, parse_ctx_spec
from hyper_neutrino.cog_kernel import PersistentCogKernel, stream_cognitive_chat
from hyper_neutrino.knowledge_book import KnowledgeBook, DEFAULT_BOOK_DIR
from hyper_neutrino.server import run_server
from hyper_neutrino.opencode_bridge import launch_opencode


def _maybe_inject_book_recall(prompt_text: str, raw_query: str, enabled: bool, quiet: bool = False) -> str:
    if not enabled or not (DEFAULT_BOOK_DIR / "book.json").exists():
        return prompt_text
    try:
        book = KnowledgeBook()
        n_hits, card = book.format_recall_with_count(raw_query)
        if n_hits > 0 and card:
            if not quiet:
                sys.stderr.write(f"\033[2m  📚 [Livro de Fatos: {n_hits} fato(s) verificado(s) carregado(s) automaticamente]\033[0m\n")
                sys.stderr.flush()
            return f"{card}\n\n{prompt_text}"
    except Exception:
        pass
    return prompt_text


def cmd_probe(_args) -> int:
    hw = HyperNeutrinoM1.hardware_probe()
    print("HyperNeutrino-M1 Hardware Probe")
    print(f"  Device         : {hw.device_name}")
    print(f"  Compute Cores  : {hw.gpu_cores} GPU cores · {hw.cpu_p_cores}P + {hw.cpu_e_cores}E CPU cores")
    print(f"  Unified RAM    : {hw.total_ram_gb:.2f} GB (Metal working set: {hw.recommended_working_set_gb:.2f} GB)")
    print(f"  Max Buffer     : {hw.max_buffer_gb:.2f} GB · Threadgroup SRAM: {hw.max_threadgroup_kb:.0f} KB")
    print(f"  DRAM Bandwidth : {hw.measured_mem_bw_gbps:.1f} GB/s")
    print(f"  FP16 ALU       : {hw.measured_fp16_tflops:.2f} TFLOPS")
    return 0


def _resolve_e3(args) -> Optional[bool]:
    if getattr(args, "eagle3", False):
        return True
    if getattr(args, "no_eagle3", False):
        return False
    return None


def _resolve_kv_skip(args) -> int:
    v = str(getattr(args, "kv_skip", "auto")).lower()
    if v == "on":
        return 1
    if v == "off":
        return 0
    return -1


def _load_files_text(paths: List[str]) -> str:
    parts: List[str] = []
    for p_str in paths:
        p = Path(p_str).expanduser()
        txt = p.read_text(encoding="utf-8", errors="replace")
        parts.append(f"=== Arquivo: {p.name} ===\n{txt}")
    return "\n\n".join(parts)


def cmd_generate(args) -> int:
    use_e3 = _resolve_e3(args)
    ctx_int = parse_ctx_spec(args.ctx, default=262144)
    phys_int = parse_ctx_spec(args.phys_ctx, default=0) if args.phys_ctx else 0
    # Auto-size physical KV window safely if user requested large --max-tokens (>7680) without --phys-ctx
    if phys_int == 0 and args.max_tokens > 7680:
        phys_int = min(12288, ((args.max_tokens + 2047) // 1024) * 1024)
    active_int = parse_ctx_spec(args.active_ctx, default=0) if args.active_ctx else 0
    use_cog = bool(getattr(args, "cog", False))
    verbose = bool(getattr(args, "verbose", False))
    hide_think = bool(getattr(args, "hide_thinking", False))
    show_think = (not hide_think) and bool(args.show_thinking or verbose or use_cog)
    cog_kernel = PersistentCogKernel() if use_cog else None
    if cog_kernel is not None:
        cog_kernel.warm_async()

    eng = HyperNeutrinoM1(
        max_seq=ctx_int,
        kv_mode=args.kv,
        enable_eagle3=use_e3,
        warm_psos=not args.no_warm,
        quiet=args.quiet,
        phys_max_seq=phys_int,
        active_ctx_budget=active_int,
        kv_blk_skip=_resolve_kv_skip(args),
        enable_virtual_ctx=not args.no_virtual_ctx,
        speed_mode=args.speed_mode,
    )
    try:
        prompt_text = args.prompt
        doc_blob = ""
        if args.file:
            doc_blob = _load_files_text(args.file)
            prompt_text = f"{doc_blob}\n\n{args.prompt}"
            if cog_kernel is not None:
                cog_kernel.set_document(doc_blob)
        prompt_text = _maybe_inject_book_recall(
            prompt_text,
            raw_query=args.prompt,
            enabled=not getattr(args, "no_book", False),
            quiet=args.quiet,
        )
        msgs = [{"role": "user", "content": prompt_text}]
        telem = None
        if cog_kernel is not None:
            k_calls = 0
            k_ms = 0.0
            tot_gen = 0
            in_think_hdr = False
            for ev in stream_cognitive_chat(
                engine=eng,
                messages=msgs,
                kernel=cog_kernel,
                max_tokens=args.max_tokens,
                max_steps=int(getattr(args, "cog_steps", 8)),
                temperature=args.temperature,
                top_p=args.top_p,
                rep_penalty=1.04 if args.temperature > 1e-5 else 1.0,
                reasoning_effort=args.effort,
                allow_eagle3=not args.no_eagle3,
                allow_suffix=not args.no_suffix,
                context_mode=args.context_mode,
                active_budget=active_int,
                speed_mode=args.speed_mode,
            ):
                if ev.kind == "thinking" and show_think:
                    if not in_think_hdr:
                        sys.stderr.write(f"\n\033[2m── 🧠 Pensamento (Passo {ev.step}) ──\n")
                        in_think_hdr = True
                    sys.stderr.write(ev.delta)
                    sys.stderr.flush()
                elif ev.kind == "kernel_call" and not args.quiet:
                    if in_think_hdr:
                        sys.stderr.write("\n── Fim do Pensamento ──\033[0m\n")
                        in_think_hdr = False
                    icon = "🌐" if any(k in ev.code for k in ("web_", "wiki(", "news_", "arxiv_", "pubmed_", "openalex_", "tech_")) else "⚙️"
                    code_lines = ev.code.splitlines()
                    preview = "\n".join("  | " + ln for ln in code_lines[:14])
                    if len(code_lines) > 14:
                        preview += f"\n  | ... (+{len(code_lines) - 14} linhas)"
                    sys.stderr.write(f"\n\033[36m{icon} [HyperCog K#{ev.step}]\033[0m\n{preview}\n")
                    sys.stderr.flush()
                elif ev.kind == "kernel_result" and ev.result is not None and not args.quiet:
                    color = "\033[32m" if ev.result.ok else "\033[31m"
                    sys.stderr.write(f"{color}{ev.result.to_model_text()}\033[0m\n")
                    sys.stderr.flush()
                elif ev.kind == "step_done" and ev.telemetry is not None and not args.quiet:
                    if in_think_hdr:
                        sys.stderr.write("\033[0m\n")
                        in_think_hdr = False
                    t = ev.telemetry
                    hit_pct = (100.0 * t.last_cached_tokens / max(1, t.last_active_prompt_tokens))
                    sys.stderr.write(
                        f"\033[2m  [Passo {ev.step} · KV cache {t.last_cached_tokens}/{t.last_active_prompt_tokens} ({hit_pct:.0f}%) · "
                        f"TTFT {t.last_ttft_ms:.0f}ms · dec {t.last_decode_tok_s:.1f} tok/s ({t.last_gen_tokens} tok, total {ev.total_gen_tokens}) · "
                        f"Phys {t.phys_footprint_gb:.2f}GB]\033[0m\n"
                    )
                    sys.stderr.flush()
                elif ev.kind == "text":
                    if in_think_hdr:
                        sys.stderr.write("\033[0m\n")
                        in_think_hdr = False
                    sys.stdout.write(ev.delta)
                    sys.stdout.flush()
                elif ev.kind == "done":
                    if in_think_hdr:
                        sys.stderr.write("\033[0m\n")
                        in_think_hdr = False
                    telem = ev.telemetry
                    k_calls = ev.kernel_calls
                    k_ms = ev.total_kernel_ms
                    tot_gen = ev.total_gen_tokens
            print()
            if telem and not args.quiet:
                sys.stderr.write(
                    f"\n[HyperNeutrino-M1+Cog] kernel_calls={k_calls} ({k_ms:.1f}ms) | "
                    f"total_gen={tot_gen} tok | last_decode={telem.last_decode_tok_s:.2f} tok/s | "
                    f"Phys={telem.phys_footprint_gb:.2f}GB | GPU={telem.gpu_allocated_gb:.2f}/{telem.gpu_budget_gb:.2f}GB\n"
                )
        else:
            for ch in eng.stream_chat(
                messages=msgs,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                rep_penalty=1.05 if args.temperature > 1e-5 else 1.0,
                reasoning_effort=args.effort,
                allow_eagle3=not args.no_eagle3,
                allow_suffix=not args.no_suffix,
                context_mode=args.context_mode,
                active_budget=active_int,
                speed_mode=args.speed_mode,
            ):
                if ch.done:
                    telem = ch.telemetry
                    break
                if ch.thinking_delta and args.show_thinking:
                    sys.stderr.write(ch.thinking_delta)
                    sys.stderr.flush()
                if ch.text_delta:
                    sys.stdout.write(ch.text_delta)
                    sys.stdout.flush()
            print()
            if telem and not args.quiet:
                vnote = ""
                if telem.last_virtual_active:
                    vnote = (
                        f" | HyperCtx={telem.last_virtual_input_tokens:,}->{telem.last_active_prompt_tokens:,} tok "
                        f"({telem.last_ctx_compression:.1f}x, {telem.last_selected_pages}/{telem.last_total_pages}p, "
                        f"2hop={telem.last_multihop_pages}, {telem.last_ctx_index_ms + telem.last_ctx_retrieve_ms:.0f}ms)"
                    )
                sys.stderr.write(
                    f"\n[HyperNeutrino-M1] prefill={telem.last_prefill_tok_s:.1f} tok/s ({telem.last_prefill_path}, TTFT={telem.last_ttft_ms:.0f}ms) | "
                    f"decode={telem.last_decode_tok_s:.2f} tok/s ({telem.last_gen_tokens} tok){vnote} | "
                    f"Phys={telem.phys_footprint_gb:.2f}GB | GPU={telem.gpu_allocated_gb:.2f}/{telem.gpu_budget_gb:.2f}GB\n"
                )
    finally:
        if cog_kernel is not None:
            cog_kernel.close()
        eng.close()
    return 0


def cmd_chat(args) -> int:
    use_e3 = _resolve_e3(args)
    ctx_int = parse_ctx_spec(args.ctx, default=262144)
    phys_int = parse_ctx_spec(args.phys_ctx, default=0) if args.phys_ctx else 0
    active_int = parse_ctx_spec(args.active_ctx, default=0) if args.active_ctx else 0
    context_mode = args.context_mode

    use_cog = bool(getattr(args, "cog", False))
    cog_kernel = PersistentCogKernel() if use_cog else None
    if cog_kernel is not None:
        cog_kernel.warm_async()

    eng = HyperNeutrinoM1(
        max_seq=ctx_int,
        kv_mode=args.kv,
        enable_eagle3=use_e3,
        warm_psos=not args.no_warm,
        quiet=False,
        phys_max_seq=phys_int,
        active_ctx_budget=active_int,
        kv_blk_skip=_resolve_kv_skip(args),
        enable_virtual_ctx=not args.no_virtual_ctx,
        speed_mode=args.speed_mode,
    )
    history = []
    print(
        f"\nHyperNeutrino-M1 Interactive Chat (Virtual Context: {ctx_int // 1024}K · "
        f"HyperCog: {'ON' if use_cog else 'OFF'} · "
        f"comandos: /load <arquivo>, /cog on|off, /ctx, /active <N>, /mode paged|deep, /reset, /exit)\n"
    )
    try:
        while True:
            try:
                user_in = input("Você > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in:
                continue
            if user_in in ("/exit", "/quit"):
                break
            if user_in == "/reset":
                history.clear()
                eng.reset_cache(clear_snapshots=True)
                if cog_kernel is not None:
                    cog_kernel.reset()
                print("[Chat, KV cache, kernel HyperCog e contexto virtual limpos]\n")
                continue
            if user_in == "/ctx":
                t = eng.telemetry()
                print(
                    f"  Virtual Context : {t.max_seq:,} tok ({t.max_seq // 1024}K) · Physical GPU KV: {t.phys_max_seq:,} tok ({t.phys_max_seq // 1024}K)\n"
                    f"  Active Budget   : {active_int or t.active_ctx_budget:,} tok · Mode: {context_mode} · Block-Skip: {t.kv_blk_skip_active}\n"
                    f"  Memory          : Phys {t.phys_footprint_gb:.2f} GB | GPU {t.gpu_allocated_gb:.2f}/{t.gpu_budget_gb:.2f} GB | HyperCtx {t.ctx_ram_mb:.1f} MB (NVMe spill={t.ctx_nvme_spilled})\n"
                )
                continue
            if user_in.startswith("/load "):
                fp = Path(user_in[6:].strip()).expanduser()
                if not fp.exists():
                    print(f"[Arquivo não encontrado: {fp}]\n")
                    continue
                txt = fp.read_text(encoding="utf-8", errors="replace")
                if cog_kernel is not None:
                    cog_kernel.set_document(txt)
                n_toks = len(eng.tokenizer.encode_text(txt))
                history.append({"role": "user", "content": f"=== Documento anexado: {fp.name} ({n_toks:,} tokens) ===\n{txt}"})
                history.append({"role": "assistant", "content": f"Documento '{fp.name}' ({n_toks:,} tokens) indexado no HyperContext-M1. Pode fazer perguntas sobre qualquer trecho!"})
                print(f"[Anexado '{fp.name}': {n_toks:,} tokens adicionados ao contexto virtual (sem estourar a RAM!)]\n")
                continue
            if user_in.startswith("/active "):
                try:
                    active_int = parse_ctx_spec(user_in[8:].strip(), default=4096)
                    print(f"[Active GPU working budget definido para {active_int:,} tokens]\n")
                except Exception as exc:
                    print(f"[Erro: {exc}]\n")
                continue
            if user_in.startswith("/mode "):
                m = user_in[6:].strip().lower()
                if m in ("paged", "deep"):
                    context_mode = m
                    print(f"[Modo de contexto: {context_mode}]\n")
                else:
                    print("[Use: /mode paged ou /mode deep]\n")
                continue

            if user_in.startswith("/cog"):
                parts = user_in.split()
                if len(parts) > 1 and parts[1].lower() in ("on", "1", "true"):
                    use_cog = True
                    if cog_kernel is None:
                        cog_kernel = PersistentCogKernel()
                        cog_kernel.warm_async()
                    print("  [HyperCog-M1 ativado: coprocessador Python/SymPy/NumPy persistente]\n")
                elif len(parts) > 1 and parts[1].lower() in ("off", "0", "false"):
                    use_cog = False
                    print("  [HyperCog-M1 desativado]\n")
                elif len(parts) > 1 and parts[1].lower() == "reset":
                    if cog_kernel is not None:
                        cog_kernel.reset()
                    print("  [Estado do kernel HyperCog-M1 resetado]\n")
                else:
                    print(f"  [HyperCog-M1: {'ON' if use_cog else 'OFF'}]\n")
                continue

            turn_prompt = _maybe_inject_book_recall(
                user_in,
                raw_query=user_in,
                enabled=not getattr(args, "no_book", False),
                quiet=False,
            )
            history.append({"role": "user", "content": turn_prompt})
            reply = []
            telem = None
            in_think_printed = False
            sys.stdout.write("Neutrino-2 > ")
            sys.stdout.flush()
            if use_cog:
                if cog_kernel is None:
                    cog_kernel = PersistentCogKernel()
                for ev in stream_cognitive_chat(
                    engine=eng,
                    messages=history,
                    kernel=cog_kernel,
                    max_tokens=args.max_tokens,
                    max_steps=int(getattr(args, "cog_steps", 8)),
                    temperature=args.temperature,
                    top_p=args.top_p,
                    rep_penalty=1.04 if args.temperature > 1e-5 else 1.0,
                    reasoning_effort=args.effort,
                    allow_eagle3=not args.no_eagle3,
                    allow_suffix=not args.no_suffix,
                    context_mode=context_mode,
                    active_budget=active_int,
                    speed_mode=args.speed_mode,
                ):
                    if ev.kind == "done":
                        telem = ev.telemetry
                        break
                    if ev.kind == "thinking" and (args.show_thinking or use_cog) and not getattr(args, "hide_thinking", False):
                        if not in_think_printed:
                            sys.stdout.write(f"\033[2m── 🧠 Pensamento (Passo {ev.step}) ──\n")
                            in_think_printed = True
                        sys.stdout.write(ev.delta)
                        sys.stdout.flush()
                    elif ev.kind == "kernel_call":
                        if in_think_printed:
                            sys.stdout.write("\n── Fim do Pensamento ──\033[0m\n")
                            in_think_printed = False
                        icon = "🌐" if any(k in ev.code for k in ("web_", "wiki(", "news_", "arxiv_", "pubmed_", "openalex_", "tech_")) else "⚙️"
                        preview = "\n".join("  | " + ln for ln in ev.code.splitlines()[:12])
                        sys.stdout.write(f"\033[36m{icon} [HyperCog K#{ev.step}]\033[0m\n{preview}\n")
                        sys.stdout.flush()
                    elif ev.kind == "kernel_result" and ev.result is not None:
                        color = "\033[32m" if ev.result.ok else "\033[31m"
                        sys.stdout.write(f"{color}{ev.result.to_model_text()}\033[0m\n")
                        sys.stdout.flush()
                    elif ev.kind == "step_done" and ev.telemetry is not None:
                        t = ev.telemetry
                        hit_pct = (100.0 * t.last_cached_tokens / max(1, t.last_active_prompt_tokens))
                        sys.stdout.write(
                            f"\033[2m  [Passo {ev.step} · KV cache {t.last_cached_tokens}/{t.last_active_prompt_tokens} ({hit_pct:.0f}%) · "
                            f"TTFT {t.last_ttft_ms:.0f}ms · dec {t.last_decode_tok_s:.1f} tok/s ({t.last_gen_tokens} tok) · "
                            f"Phys {t.phys_footprint_gb:.2f}GB]\033[0m\n"
                        )
                        sys.stdout.flush()
                    elif ev.kind == "text":
                        if in_think_printed:
                            sys.stdout.write("\n</thinking>\033[0m\n")
                            in_think_printed = False
                        reply.append(ev.delta)
                        sys.stdout.write(ev.delta)
                        sys.stdout.flush()
            else:
                for ch in eng.stream_chat(
                    messages=history,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    rep_penalty=1.0 if args.temperature <= 1e-5 else 1.05,
                    reasoning_effort=args.effort,
                    allow_eagle3=not args.no_eagle3,
                    allow_suffix=not args.no_suffix,
                    context_mode=context_mode,
                    active_budget=active_int,
                    speed_mode=args.speed_mode,
                ):
                    if ch.done:
                        telem = ch.telemetry
                        break
                    if ch.thinking_delta and args.show_thinking:
                        if not in_think_printed:
                            sys.stdout.write("\033[2m<thinking>\n")
                            in_think_printed = True
                        sys.stdout.write(ch.thinking_delta)
                        sys.stdout.flush()
                    if ch.text_delta:
                        if in_think_printed:
                            sys.stdout.write("\n</thinking>\033[0m\n")
                            in_think_printed = False
                        reply.append(ch.text_delta)
                        sys.stdout.write(ch.text_delta)
                        sys.stdout.flush()
            if in_think_printed:
                sys.stdout.write("\n</thinking>\033[0m")
            print()
            history.append({"role": "assistant", "content": "".join(reply)})
            if telem:
                v_info = (
                    f" · HyperCtx {telem.last_virtual_input_tokens:,}→{telem.last_active_prompt_tokens:,} "
                    f"({telem.last_selected_pages}/{telem.last_total_pages}p, {telem.last_ctx_index_ms + telem.last_ctx_retrieve_ms:.0f}ms)"
                    if telem.last_virtual_active
                    else ""
                )
                print(
                    f"\033[2m  [Prefill {telem.last_prefill_tok_s:.1f} tok/s ({telem.last_prefill_path}) · "
                    f"TTFT {telem.last_ttft_ms:.0f}ms · Decode {telem.last_decode_tok_s:.1f} tok/s{v_info} · "
                    f"Phys {telem.phys_footprint_gb:.2f}GB · GPU {telem.gpu_allocated_gb:.2f}/{telem.gpu_budget_gb:.2f}GB]\033[0m\n"
                )
    finally:
        if cog_kernel is not None:
            cog_kernel.close()
        eng.close()
    return 0


def cmd_serve(args) -> int:
    if args.stop:
        pid_file = Path.home() / ".cache" / "hyper_neutrino" / f"server_{args.port}.pid"
        if pid_file.exists():
            pid = int(pid_file.read_text().strip())
            try:
                os.kill(pid, signal.SIGTERM)
                print(f"Stopped HyperNeutrino-M1 server (PID {pid}) on port {args.port}.")
            except ProcessLookupError:
                print("Server was not running.")
            pid_file.unlink(missing_ok=True)
        else:
            print(f"No HyperNeutrino-M1 server PID file on port {args.port}.")
        return 0

    ctx_int = parse_ctx_spec(args.ctx, default=262144)
    phys_int = parse_ctx_spec(args.phys_ctx, default=0) if args.phys_ctx else 0
    active_int = parse_ctx_spec(args.active_ctx, default=0) if args.active_ctx else 0
    run_server(
        host=args.host,
        port=args.port,
        max_seq=ctx_int,
        kv_mode=args.kv,
        enable_eagle3=_resolve_e3(args),
        default_effort=args.effort,
        default_temp=args.temperature,
        open_browser=args.open,
        phys_max_seq=phys_int,
        active_ctx_budget=active_int,
        kv_blk_skip=_resolve_kv_skip(args),
        enable_virtual_ctx=not args.no_virtual_ctx,
        speed_mode=args.speed_mode,
        enable_cog=bool(getattr(args, "cog", False)),
        warm_psos=not getattr(args, "no_warm", False),
    )
    return 0


def cmd_bench(_args) -> int:
    from hyper_neutrino.verify_and_bench import main as bench_main
    bench_main()
    return 0


def cmd_bench_long(_args) -> int:
    from hyper_neutrino.bench_long_context import main as long_bench_main
    long_bench_main()
    return 0


def cmd_book(args) -> int:
    import subprocess
    book = KnowledgeBook()
    action = getattr(args, "book_action", "stats") or "stats"
    rest = " ".join(getattr(args, "book_args", []) or []).strip()
    if action == "open":
        if not book.md_path.exists():
            book.save()
        subprocess.run(["open", str(book.md_path)], check=False)
        print(f"Abrindo Livro de Fatos: {book.md_path}")
        return 0
    if action == "compact":
        stats = book.compact_book()
        print(
            f"🧹 Livro compactado: -{stats['removed_meta']} meta-fatos de ruído · "
            f"-{stats['merged_dups']} duplicatas fundidas · {stats['remaining_facts']} fatos limpos."
        )
        return 0
    if action == "search":
        if not rest:
            print("Uso: ./hyper-neutrino book search <termo>")
            return 1
        hits = book.search(rest, top_k=6, min_score=0.5, require_precision=False)
        if not hits:
            print(f"Nenhum fato encontrado no Livro para: {rest!r}")
            return 0
        print(f"📚 Livro de Fatos — {len(hits)} resultado(s) para {rest!r}:")
        for sc, f in hits:
            print(f"\n  [{f.id} · {f.topic} · conf={f.confidence:.2f} · score={sc:.2f}] {f.title}")
            if f.operational_rule:
                print(f"    Regra: {f.operational_rule}")
            print(f"    {f.claim}")
            if f.experiment_result:
                print(f"    Exp: {f.experiment_result[:160]}")
            for s in f.sources[:2]:
                print(f"    Fonte: {s.get('title', '')} ({s.get('url', '')})")
        return 0
    # Default: stats + topic breakdown + curriculum progress
    summ = book.topics_summary()
    print("📚 Livro de Fatos Estudados — HyperScholar-M1 v2")
    print(f"  Arquivo Markdown : {book.md_path}")
    print(f"  Banco JSON       : {book.json_path}")
    print(
        f"  Totais           : {len(book.facts)} fatos ({sum(1 for f in book.facts if f.operational_rule)} com regra operacional) · "
        f"{len(book.refuted)} mitos refutados · "
        f"{sum(1 for q in book.open_questions if q.status == 'open')} perguntas abertas · "
        f"{book.meta.get('total_study_cycles', 0)} ciclos · {book.meta.get('total_experiments', 0)} experimentos"
    )
    if summ:
        print("\n  Temas estudados:")
        for t, d in sorted(summ.items()):
            cur = book.get_curriculum(t)
            c_info = f" · pilares {sum(1 for p in cur if p.get('cycles_spent',0)>0)}/{len(cur)}" if cur else ""
            print(f"    • {t}: {d['facts']} fatos ({d['rules']} regras) · {d['experiments']} exp · {d['refuted']} mitos{c_info}")
    else:
        print("\n  (Livro ainda vazio — inicie uma sessão com: ./hyper-neutrino study \"Seu Tema\" --hours 8)")
    return 0


def cmd_opencode(args, extra_args: List[str]) -> int:
    # Strip leading "--" separator if present
    cleaned = extra_args[1:] if (extra_args and extra_args[0] == "--") else extra_args
    return launch_opencode(
        host=args.host,
        port=args.port,
        ctx_spec=args.ctx,
        phys_ctx=args.phys_ctx,
        active_ctx=args.active_ctx,
        kv_mode=args.kv,
        kv_skip=args.kv_skip,
        effort=args.effort,
        temperature=args.temperature,
        enable_eagle3=_resolve_e3(args),
        speed_mode=args.speed_mode,
        enable_cog=args.cog,
        setup_only=args.setup_only,
        start_server=not args.no_start_server,
        stop_on_exit=args.stop_on_exit,
        workdir=args.dir or None,
        extra_args=cleaned,
    )


def main() -> int:
    # If double-clicked in Finder or run with zero arguments, boot HyperNeutrino AI-OS Dedicated Mode directly!
    if len(sys.argv) <= 1:
        from hyper_neutrino.hyper_os import main as ai_os_main
        return ai_os_main()

    p = argparse.ArgumentParser(
        prog="hyper-neutrino",
        description="HyperNeutrino-M1 · Apple M1 Super Engine with 256K-1M HyperContext-M1",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("probe", help="Run Apple M1 Metal 4 hardware bandwidth & ALU probe")
    sub.add_parser("bench", help="Run strict precision verification & head-to-head benchmark")
    sub.add_parser("bench-long", help="Run 200K-512K NIAH, Multi-Needle, Multi-Hop & RAM stress benchmark")
    sub.add_parser("os", help="Launch HyperNeutrino AI-OS Dedicated Focus Mode (clears RAM & boots full engine)")
    sub.add_parser("study", help="Launch HyperScholar-M1 Autonomous Overnight Curious Study Mode (builds verified Knowledge Book)")
    sub.add_parser("goal", help="Launch HyperGoal-M1 v2 Multi-Stage Autonomous Engineering Engine + Live Studio")
    sp_book = sub.add_parser("book", help="Inspect, search, compact, or open the verified Knowledge Book (Livro de Fatos Estudados)")
    sp_book.add_argument("book_action", nargs="?", default="stats", choices=["stats", "search", "open", "compact"], help="Action: stats (default), search <query>, compact, or open")
    sp_book.add_argument("book_args", nargs="*", help="Query terms for `book search`")

    def add_common(sp):
        sp.add_argument("--ctx", default="256k", help="Total context window, e.g. 200k, 256k, 512k, 1m (default: 256k)")
        sp.add_argument("--phys-ctx", default="", help="Physical Metal 4 GPU KV window (default: auto 16k on 8GB M1, 32k on 16GB+)")
        sp.add_argument("--active-ctx", default="", help="Active working prompt budget when paging 200K+ (default: auto 4k on 8GB, 8k on 16GB+)")
        sp.add_argument("--context-mode", default="paged", choices=["paged", "deep"], help="Long-context strategy: paged (HyperContext-M1) or deep (Map-Reduce)")
        sp.add_argument("--kv", default="k3v2", choices=["k3v2", "k4v2", "fp16"], help="KV cache mode (default: k3v2)")
        sp.add_argument("--kv-skip", default="auto", choices=["auto", "on", "off"], help="Fermion-KV Block-Skip (default: auto >4K)")
        sp.add_argument("--no-virtual-ctx", action="store_true", help="Disable HyperContext-M1 virtual paging (strict physical cap)")
        sp.add_argument("--effort", default="low", choices=["none", "minimal", "low", "medium", "high", "xhigh", "max"], help="Reasoning effort")
        sp.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (0 = exact greedy)")
        sp.add_argument("--top-p", type=float, default=0.95, help="Nucleus top-p")
        sp.add_argument("--speed-mode", default="ultra", choices=["ultra", "balanced", "lossless"], help="Super Engine v2 mode: ultra (36L NormBridge, default), balanced (48L+MoE-Spec), lossless (48L exact)")
        sp.add_argument("--cog", "--tools", dest="cog", action="store_true", help="Enable HyperCog-M1 persistent model-native compute/verification kernel (SymPy+NumPy+SciPy+code_verify)")
        sp.add_argument("--cog-steps", type=int, default=8, help="Max HyperCog-M1 Thought<->Kernel steps per turn (default: 8)")
        sp.add_argument("--eagle3", action="store_true", help="Force-enable EAGLE-3 neural drafter (enabled by default in Super Engine v2)")
        sp.add_argument("--no-eagle3", action="store_true", help="Disable EAGLE-3 neural drafter (keep C++ Suffix)")
        sp.add_argument("--no-suffix", action="store_true", help="Disable C++ Suffix Automaton")
        sp.add_argument("--no-book", action="store_true", help="Disable automatic recall from Knowledge Book (Livro de Fatos)")
        sp.add_argument("--no-warm", action="store_true", help="Skip startup Metal PSO pre-warming")

    sp_gen = sub.add_parser("generate", help="One-shot generation (supports 200K+ prompts & --file)")
    add_common(sp_gen)
    sp_gen.add_argument("prompt", help="Prompt text")
    sp_gen.add_argument("--file", action="append", default=[], help="Attach huge text/code file(s) into 200K+ virtual context")
    sp_gen.add_argument("--max-tokens", type=int, default=512)
    sp_gen.add_argument("--show-thinking", action="store_true", help="Stream internal <thinking> tokens live to terminal (ON by default with --cog)")
    sp_gen.add_argument("--hide-thinking", action="store_true", help="Hide internal <thinking> tokens even when --cog is active")
    sp_gen.add_argument("-v", "--verbose", action="store_true", help="Show full live thinking, kernel code, and per-step KV/speed telemetry")
    sp_gen.add_argument("--quiet", action="store_true")

    sp_chat = sub.add_parser("chat", help="Interactive terminal chat with 256K+ HyperContext-M1 & live telemetry")
    add_common(sp_chat)
    sp_chat.add_argument("--max-tokens", type=int, default=2048)
    sp_chat.add_argument("--show-thinking", action="store_true", help="Show internal <thinking> stream (ON by default with --cog)")
    sp_chat.add_argument("--hide-thinking", action="store_true", help="Hide internal <thinking> stream")

    for name, auto_open in [("serve", False), ("studio", True)]:
        sp_srv = sub.add_parser(name, help=f"Start HyperNeutrino-M1 OpenAI API {'& open Studio UI' if auto_open else 'server'}")
        add_common(sp_srv)
        sp_srv.add_argument("--host", default="127.0.0.1")
        sp_srv.add_argument("--port", type=int, default=8000)
        sp_srv.add_argument("--open", action="store_true", default=auto_open)
        sp_srv.add_argument("--no-open", dest="open", action="store_false")
        sp_srv.add_argument("--stop", action="store_true", help="Stop running server")

    sp_oc = sub.add_parser("opencode", help="Configure & launch OpenCode powered by HyperNeutrino-M1 (256K+ context & fast tok/s)")
    add_common(sp_oc)
    sp_oc.set_defaults(temperature=0.4)
    sp_oc.add_argument("--host", default="127.0.0.1")
    sp_oc.add_argument("--port", type=int, default=8000)
    sp_oc.add_argument("--dir", default="", help="Project directory to open in OpenCode")
    sp_oc.add_argument("--setup-only", action="store_true", help="Only write ~/.config/opencode/opencode.json without launching")
    sp_oc.add_argument("--no-start-server", action="store_true", help="Do not auto-start HyperNeutrino-M1 server")
    sp_oc.add_argument("--stop-on-exit", action="store_true", help="Stop auto-started server when OpenCode exits")

    args, extra_args = p.parse_known_args()
    if args.cmd == "os":
        from hyper_neutrino.hyper_os import main as ai_os_main
        sys.argv = [sys.argv[0]] + extra_args
        return ai_os_main()
    if args.cmd == "study":
        from hyper_neutrino.scholar import main as scholar_main
        sys.argv = ["hyper-neutrino-study"] + extra_args
        return scholar_main()
    if args.cmd == "goal":
        from hyper_neutrino.goal_agent import main as goal_main
        sys.argv = ["hyper-neutrino-goal"] + extra_args
        return goal_main()
    if args.cmd == "book":
        return cmd_book(args)
    if args.cmd != "opencode" and extra_args:
        p.error(f"unrecognized arguments: {' '.join(extra_args)}")
    if args.cmd == "probe":
        return cmd_probe(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    if args.cmd == "bench-long":
        return cmd_bench_long(args)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "chat":
        return cmd_chat(args)
    if args.cmd in ("serve", "studio"):
        return cmd_serve(args)
    if args.cmd == "opencode":
        return cmd_opencode(args, extra_args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
