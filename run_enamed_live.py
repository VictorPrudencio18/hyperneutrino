#!/usr/bin/env python3
"""Live Real-Time ENAMED 2026 (INEP) Exam Runner & Official Answer-Key Auditor
powered by HyperNeutrino Super Engine v2 on Apple M1 (8 GB)."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyper_neutrino.engine import HyperNeutrinoM1

DATA_PATH = Path(__file__).resolve().parent / "enamed_2026" / "enamed_2026.json"
DEFAULT_OUT = Path(__file__).resolve().parent / "enamed_2026" / "enamed_2026_results.json"
DEFAULT_LOG = Path(__file__).resolve().parent / "enamed_2026" / "enamed_2026_live.log"

MEDICAL_SYSTEM_PROMPT = (
    "Você é um médico especialista resolvendo a prova oficial do ENAMED 2026 (INEP/MEC) em português.\n"
    "Para cada questão:\n"
    "1. Analise objetivamente o quadro clínico, achados de exame e diretrizes médicas brasileiras (SUS/MS/SBC/SBP/FEBRASGO/ATLS).\n"
    "2. Explique de forma clara e concisa por que a alternativa correta está certa e por que as demais estão incorretas (máximo ~150 palavras).\n"
    "3. Termine SEMPRE a última linha exatamente no formato: Resposta: (X)  — onde X é A, B, C ou D."
)

MEDICAL_TURBO_PROMPT = (
    "Você é um médico especialista resolvendo o ENAMED 2026 (INEP/MEC).\n"
    "NUNCA escreva a letra da resposta na primeira linha.\n"
    "Primeiro, em 2 a 4 frases diretas, identifique o achado-chave do enunciado e a conduta segundo as diretrizes brasileiras (SUS/MS/SBC/SBP/FEBRASGO/ATLS).\n"
    "Somente na ÚLTIMA linha, escreva exatamente: Resposta: (X)"
)


def extract_choice(text: str) -> Optional[str]:
    """Extract chosen alternative letter A/B/C/D from model explanation."""
    if not text:
        return None
    # Priority 1: explicit parenthesized "(X)" or standalone word-bounded letter after Resposta/Alternativa/Gabarito
    patterns = [
        r"(?:Resposta|Alternativa\s+correta|Gabarito)\s*[:\-]\s*\**\s*\(\s*([ABCD])\s*\)\s*\**",
        r"(?:Resposta|Alternativa\s+correta|Gabarito)\s*[:\-]\s*\**\s*\b([ABCD])\b(?![a-zA-ZÀ-ÿ])\s*\**",
        r"(?:correta\s+[ée]\s+(?:a\s+)?(?:alternativa\s+|letra\s+)?)\**\s*(?:\(\s*([ABCD])\s*\)|\b([ABCD])\b(?![a-zA-ZÀ-ÿ]))\s*\**",
        r"\(([ABCD])\)\s*$",
    ]
    for pat in patterns:
        ms = list(re.finditer(pat, text, re.IGNORECASE))
        if ms:
            g = ms[-1].group(1) or (ms[-1].group(2) if ms[-1].lastindex and ms[-1].lastindex >= 2 else None)
            if g:
                return g.upper()
    # Fallback: last standalone (A)/(B)/(C)/(D) in last 180 chars
    tail = text[-180:]
    ms = list(re.finditer(r"\(([ABCD])\)", tail))
    if ms:
        return ms[-1].group(1).upper()
    return None


class TeeWriter:
    def __init__(self, log_path: Optional[Path]):
        self.fp = log_path.open("a", encoding="utf-8") if log_path else None

    def write(self, s: str) -> None:
        sys.stdout.write(s)
        sys.stdout.flush()
        if self.fp:
            self.fp.write(s)
            self.fp.flush()

    def close(self) -> None:
        if self.fp:
            self.fp.close()
            self.fp = None


def main() -> int:
    ap = argparse.ArgumentParser(description="Live ENAMED 2026 Runner on HyperNeutrino Super Engine v2")
    ap.add_argument("--start", type=int, default=1, help="First question number (1..100)")
    ap.add_argument("--end", type=int, default=100, help="Last question number (1..100)")
    ap.add_argument("--speed-mode", default="ultra", choices=["ultra", "balanced", "lossless"])
    ap.add_argument("--effort", default="none", choices=["none", "minimal", "low", "medium", "high"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--turbo", action="store_true", help="Fast 48L direct mode (balanced/none, no EAGLE-3 to save ~320MB RAM on 8GB M1, ~35-40s/Q)")
    ap.add_argument("--no-eagle3", action="store_true", help="Disable EAGLE-3 draft head to save wired GPU RAM on 8GB Macs")
    ap.add_argument("--show-thinking", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Skip questions already saved in results JSON")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    args = ap.parse_args()

    if args.turbo:
        # 48L full medical accuracy without hidden <thinking> tokens + lower RAM footprint
        args.speed_mode = "balanced"
        args.effort = "none"
        args.no_eagle3 = True
        if args.max_tokens > 260:
            args.max_tokens = 220

    use_eagle3 = not args.no_eagle3
    sys_prompt = MEDICAL_TURBO_PROMPT if (args.turbo or args.effort == "none") else MEDICAL_SYSTEM_PROMPT

    questions = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log) if args.log else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    saved: Dict[int, dict] = {}
    if args.resume and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for item in prev.get("items", []):
                saved[int(item["number"])] = item
        except Exception as exc:
            sys.stderr.write(f"[ENAMED] WARNING: failed to parse checkpoint {out_path}: {exc}\n")
    elif log_path:
        log_path.write_text("", encoding="utf-8")

    tee = TeeWriter(log_path)
    eng = None
    items_by_num: Dict[int, dict] = dict(saved)
    t_all0 = time.perf_counter()

    def _compute_scores():
        all_it = [items_by_num[k] for k in sorted(items_by_num.keys())]
        valid_it = [x for x in all_it if not x["anulada"]]
        valid_txt = [x for x in valid_it if not x["possible_image_ref"]]
        nh = sum(1 for x in valid_it if x["correct"])
        nt = len(valid_it)
        p = 100.0 * nh / max(1, nt)
        nth = sum(1 for x in valid_txt if x["correct"])
        ntt = len(valid_txt)
        pt = 100.0 * nth / max(1, ntt)
        return all_it, nh, nt, p, nth, ntt, pt

    try:
        tee.write(
            "================================================================================\n"
            f"  ENAMED 2026 (INEP · Caderno 01) AO VIVO · HyperNeutrino Super Engine v2\n"
            f"  Modo: {args.speed_mode} | Effort: {args.effort} | Turbo: {'ON' if args.turbo else 'OFF'} | Temp: {args.temperature} | Questões: {args.start}..{args.end}\n"
            "================================================================================\n"
        )

        eng = HyperNeutrinoM1(
            max_seq=2048,
            phys_max_seq=2048,
            kv_mode="k3v2",
            enable_eagle3=use_eagle3,
            enable_virtual_ctx=True,
            warm_psos=True,
            quiet=False,
            speed_mode=args.speed_mode,
        )
        target_qs = [q for q in questions if args.start <= q["number"] <= args.end]
        for q in target_qs:
            qnum = q["number"]
            if qnum in items_by_num:
                continue

            img_tag = " [OBS: pode referenciar figura/tabela do PDF]" if q.get("possible_image_ref") else ""
            anul_tag = " [ANULADA OFICIALMENTE PELO INEP]" if q.get("anulada") else ""
            tee.write(
                f"\n────────────────────────────────────────────────────────────────────────────────\n"
                f"QUESTÃO {qnum:03d}/100{img_tag}{anul_tag}\n"
                f"────────────────────────────────────────────────────────────────────────────────\n"
                f"{q['text']}\n\n"
                f"▶ Neutrino-2 ({args.speed_mode}/{args.effort}):\n"
            )

            # Keep system-prompt prefix cached automatically in KV slot 0 (no reset_cache!)
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"QUESTÃO {qnum} (ENAMED 2026):\n\n{q['text']}"},
            ]

            t_q0 = time.perf_counter()
            think_parts: List[str] = []
            text_parts: List[str] = []
            telem = None
            in_think = False

            for ch in eng.stream_chat(
                messages=msgs,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=0.95,
                rep_penalty=1.04 if args.temperature > 1e-5 else 1.0,
                reasoning_effort=args.effort,
                allow_eagle3=use_eagle3,
                allow_suffix=True,
                speed_mode=args.speed_mode,
            ):
                if ch.done:
                    telem = ch.telemetry
                    break
                if ch.thinking_delta:
                    think_parts.append(ch.thinking_delta)
                    if args.show_thinking:
                        if not in_think:
                            tee.write("[pensando] ")
                            in_think = True
                        tee.write(ch.thinking_delta)
                if ch.text_delta:
                    if in_think:
                        tee.write("\n[/pensando]\n")
                        in_think = False
                    text_parts.append(ch.text_delta)
                    tee.write(ch.text_delta)

            if in_think:
                tee.write("\n[/pensando]\n")
            dt_q = time.perf_counter() - t_q0
            full_ans = "".join(text_parts).strip()
            pred = extract_choice(full_ans)
            gab = q["gabarito"]
            is_valid = (not q["anulada"])
            correct = bool(is_valid and pred == gab)

            item = {
                "number": qnum,
                "predicted": pred,
                "gabarito": gab,
                "gabarito_raw": q["gabarito_raw"],
                "anulada": q["anulada"],
                "tri_desconsiderada": q["tri_desconsiderada"],
                "possible_image_ref": q["possible_image_ref"],
                "correct": correct,
                "elapsed_s": round(dt_q, 2),
                "decode_tok_s": round(telem.last_decode_tok_s, 2) if telem else 0.0,
                "prefill_tok_s": round(telem.last_prefill_tok_s, 1) if telem else 0.0,
                "gen_tokens": int(telem.last_gen_tokens) if telem else 0,
                "phys_gb": round(telem.phys_footprint_gb, 2) if telem else 0.0,
                "answer": full_ans,
            }
            items_by_num[qnum] = item

            # Recompute live scoreboard
            all_items, n_hits, n_tot, pct, nt_hits, nt_tot, pct_txt = _compute_scores()

            if q["anulada"]:
                verdict = f"⚠️  ANULADA PELO INEP | Modelo escolheu: ({pred or '?'})"
            elif correct:
                verdict = f"✅ ACERTO! Modelo: ({pred}) == Gabarito INEP: ({q['gabarito_raw']})"
            else:
                verdict = f"❌ ERRO   | Modelo: ({pred or '?'}) != Gabarito INEP: ({q['gabarito_raw']})"

            tee.write(
                f"\n\n  {verdict}\n"
                f"  📊 Placar Geral: {n_hits}/{n_tot} ({pct:.1f}%) | Sem-Imagem: {nt_hits}/{nt_tot} ({pct_txt:.1f}%)\n"
                f"  ⚡ Tempo: {dt_q:.1f}s | Decode: {item['decode_tok_s']:.1f} tok/s ({item['gen_tokens']} tok) | "
                f"Prefill: {item['prefill_tok_s']:.1f} tok/s (cache={telem.last_cached_tokens if telem else 0}) | Phys RAM: {item['phys_gb']:.2f} GB\n"
            )

            # Save incremental checkpoint JSON after every single question
            summary = {
                "exam": "ENAMED 2026 (INEP · Caderno 01)",
                "speed_mode": args.speed_mode,
                "effort": args.effort,
                "temperature": args.temperature,
                "completed_questions": len(all_items),
                "valid_questions": n_tot,
                "correct": n_hits,
                "accuracy_pct": round(pct, 2),
                "text_only_valid": nt_tot,
                "text_only_correct": nt_hits,
                "text_only_accuracy_pct": round(pct_txt, 2),
                "elapsed_total_s": round(time.perf_counter() - t_all0, 1),
                "items": all_items,
            }
            tmp_out = out_path.with_suffix(".json.tmp")
            tmp_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_out.replace(out_path)

        _, n_hits, n_tot, pct, nt_hits, nt_tot, pct_txt = _compute_scores()
        tee.write(
            "\n================================================================================\n"
            f"  FINALIZADO! Placar Geral: {n_hits}/{n_tot} ({pct:.1f}%) | "
            f"Questões Textuais: {nt_hits}/{nt_tot} ({pct_txt:.1f}%)\n"
            f"  Relatório salvo em: {out_path}\n"
            "================================================================================\n"
        )
    finally:
        if eng is not None:
            eng.close()
        tee.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
