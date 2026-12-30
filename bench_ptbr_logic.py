#!/usr/bin/env python3
"""Uncontaminated Held-Out Benchmark: Complex PT-BR Logical, Semantic & Grammatical Reasoning.

Designed strictly as a scientific Pre-Study vs. Post-Study evaluation for HyperScholar:
- 16 brand-new, unseen, formally verifiable questions across 8 orthogonal pillars (2 per pillar).
- Balanced answer key: exactly 4x A, 4x B, 4x C, 4x D (25% random chance).
- Zero leakage: none of these scenarios or items exist in scholar.py or any prompt.
- Deterministic evaluation (temperature=0.0) comparing:
    --mode baseline : Raw Neutrino-2 with NO Knowledge Book (--no-book)
    --mode book     : Neutrino-2 with automatic Knowledge Book recall (from book.json)
    --mode both     : Runs baseline and book back-to-back on the SAME loaded Metal GPU!
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from hyper_neutrino.knowledge_book import KnowledgeBook, DEFAULT_BOOK_DIR


@dataclass
class BenchItem:
    id: str
    pillar: str
    prompt: str
    options: Dict[str, str]
    answer: str
    rationale: str


# 16 strictly held-out, formally verifiable PT-BR complex reasoning items (4x A, 4x B, 4x C, 4x D)
BENCH_ITEMS: List[BenchItem] = [
    # --- PILAR 1: Condicionais Assimétricas ("somente se", "a menos que") ---
    BenchItem(
        id="Q01",
        pillar="1. Condicionais Assimétricas",
        prompt=(
            "Considere verdadeira a proposição: \"Um candidato recebe o certificado SOMENTE SE "
            "concluir o módulo prático e obtiver nota mínima.\"\n"
            "Sabe-se que Helena concluiu o módulo prático e obteve nota mínima, enquanto Rafael recebeu o certificado.\n"
            "Qual conclusão é logicamente garantida?"
        ),
        options={
            "A": "Helena recebeu o certificado e Rafael concluiu o módulo prático.",
            "B": "Rafael concluiu o módulo prático e obteve nota mínima, mas não se pode garantir se Helena recebeu o certificado.",
            "C": "Helena recebeu o certificado, mas não se pode garantir se Rafael obteve nota mínima.",
            "D": "Nem a situação de Helena nem a de Rafael pode ser determinada.",
        },
        answer="B",
        rationale="'P somente se Q' significa P -> Q (condição necessária, não suficiente). Rafael: Modus Ponens -> Q. Helena: Q não implica P.",
    ),
    BenchItem(
        id="Q02",
        pillar="1. Condicionais Assimétricas",
        prompt=(
            "Considere verdadeira a norma: \"O alarme dispara, A MENOS QUE o sensor esteja desligado ou a porta esteja trancada.\"\n"
            "Observa-se que o alarme NÃO disparou e a porta NÃO está trancada.\n"
            "O que se conclui necessariamente?"
        ),
        options={
            "A": "O sensor está desligado.",
            "B": "O sensor está ligado.",
            "C": "A norma foi violada, pois o alarme deveria ter disparado.",
            "D": "Nada se pode concluir sobre o estado do sensor.",
        },
        answer="A",
        rationale="'P a menos que Q' equivale a ~Q -> P (contrapositiva: ~P -> Q). Com ~P, temos (Desligado v Trancada); como ~Trancada, segue Desligado.",
    ),
    # --- PILAR 2: Negação de Quantificadores & Dupla Negação com Exceção ---
    BenchItem(
        id="Q03",
        pillar="2. Negação & De Morgan",
        prompt=(
            "Considere verdadeira a afirmação:\n"
            "\"Nenhum candidato que não entregou a certidão deixou de ser convocado para a entrevista.\"\n"
            "Qual proposição é LOGICAMENTE EQUIVALENTE a essa afirmação?"
        ),
        options={
            "A": "Todo candidato convocado para a entrevista não entregou a certidão.",
            "B": "Nenhum candidato que entregou a certidão foi convocado para a entrevista.",
            "C": "Todo candidato que não entregou a certidão foi convocado para a entrevista.",
            "D": "Algum candidato que não entregou a certidão não foi convocado para a entrevista.",
        },
        answer="C",
        rationale="'Nenhum X deixou de Y' ≡ ∀x (X(x) -> ¬¬Y(x)) ≡ ∀x (X(x) -> Y(x)). Aqui X = 'não entregou certidão', Y = 'foi convocado'.",
    ),
    BenchItem(
        id="Q04",
        pillar="2. Negação & De Morgan",
        prompt=(
            "Qual é a NEGAÇÃO lógica exata do período composto:\n"
            "\"Se todos os fiscais aprovarem o laudo, então a obra inicia amanhã ou o prazo é prorrogado.\"?"
        ),
        options={
            "A": "Se algum fiscal não aprovar o laudo, então a obra não inicia amanhã e o prazo não é prorrogado.",
            "B": "Algum fiscal não aprova o laudo, e a obra não inicia amanhã nem o prazo é prorrogado.",
            "C": "Todos os fiscais aprovam o laudo, e a obra não inicia amanhã ou o prazo não é prorrogado.",
            "D": "Todos os fiscais aprovam o laudo, a obra não inicia amanhã e o prazo não é prorrogado.",
        },
        answer="D",
        rationale="~(P -> (Q v R)) ≡ P ∧ ~(Q v R) ≡ P ∧ ~Q ∧ ~R. Mantém o antecedente (todos aprovam) e nega o consequente por De Morgan.",
    ),
    # --- PILAR 3: Concordância Negativa Encaixada vs. Dupla Negação Analítica ---
    BenchItem(
        id="Q05",
        pillar="3. Dupla Negação PT-BR",
        prompt=(
            "Analise a frase em português brasileiro padrão:\n"
            "\"Ninguém jamais afirmou que não havia nenhum erro no balanço.\"\n"
            "A partir ESTRITAMENTE dessa frase, o que é logicamente garantido?"
        ),
        options={
            "A": "Para toda pessoa x, é falso que x tenha afirmado a inexistência de erros no balanço (mas alguém pode simplesmente não ter se pronunciado).",
            "B": "Todas as pessoas afirmaram explicitamente que havia pelo menos um erro no balanço.",
            "C": "Pelo menos uma pessoa afirmou que havia erros no balanço, pois as quatro negações se cancelam.",
            "D": "Não havia nenhum erro no balanço.",
        },
        answer="A",
        rationale="Duas orações com concordância negativa: Oração 1 ('Ninguém jamais afirmou' = ∀x ¬Afirmou(x, ·)) + Oração 2 ('não havia nenhum erro' = ¬∃e Erro(e)). ¬Afirmou(x, ¬P) NÃO implica Afirmou(x, P)!",
    ),
    BenchItem(
        id="Q06",
        pillar="3. Dupla Negação PT-BR",
        prompt=(
            "Considere a frase: \"O processo não será arquivado sem antes passar pela auditoria, "
            "a menos que o relator indefira o pedido.\"\n"
            "Sabe-se que o relator NÃO indeferiu o pedido e o processo FOI arquivado.\n"
            "O que se conclui necessariamente?"
        ),
        options={
            "A": "O processo não passou pela auditoria.",
            "B": "O relator indeferiu o pedido posteriormente.",
            "C": "O processo passou pela auditoria antes de ser arquivado.",
            "D": "Nada se pode concluir sobre a passagem pela auditoria.",
        },
        answer="C",
        rationale="¬Indefere -> (Arquivado -> PassouAuditoria). Como ¬Indefere e Arquivado, por duplo Modus Ponens segue PassouAuditoria.",
    ),
    # --- PILAR 4: Conjunções Cultas (Conquanto vs Porquanto vs Posto que vs Na medida em que) ---
    BenchItem(
        id="Q07",
        pillar="4. Conjunções Cultas",
        prompt=(
            "Compare os conectores cultos destacados nos dois períodos:\n"
            "(1) \"CONQUANTO o orçamento seja restrito, o projeto avançou.\"\n"
            "(2) \"O projeto avançou PORQUANTO o orçamento foi ampliado.\"\n"
            "Qual alternativa classifica corretamente o valor lógico-semântico de 'conquanto' e 'porquanto' na norma culta?"
        ),
        options={
            "A": "'Conquanto' é temporal ('enquanto') e 'porquanto' é concessivo ('embora').",
            "B": "Ambos são causais ('porque').",
            "C": "'Conquanto' é condicional ('desde que') e 'porquanto' é consecutivo ('de modo que').",
            "D": "'Conquanto' é concessivo ('embora') e 'porquanto' é causal/explicativo ('porque').",
        },
        answer="D",
        rationale="'Conquanto' = concessiva (= 'embora', exige subjuntivo); 'porquanto' = causal/explicativa (= 'porque', 'visto que').",
    ),
    BenchItem(
        id="Q08",
        pillar="4. Conjunções Cultas",
        prompt=(
            "Analise o período culto: \"POSTO QUE a testemunha tenha confirmado o álibi, o promotor não retirou a denúncia, "
            "TAMPOUCO solicitou nova perícia — NA MEDIDA EM QUE considerou suficientes as provas documentais.\"\n"
            "Qual alternativa interpreta corretamente TODOS os três conectores destacados segundo a norma culta?"
        ),
        options={
            "A": "'Posto que' = causa ('porque'); 'tampouco' = concessão ('embora'); 'na medida em que' = proporção ('à proporção que').",
            "B": "'Posto que' = concessão ('embora'); 'tampouco' = adição negativa ('e também não'); 'na medida em que' = causa ('porque / uma vez que').",
            "C": "'Posto que' = condição ('caso'); 'tampouco' = exclusão ('senão'); 'na medida em que' = finalidade ('para que').",
            "D": "'Posto que' = consequência ('logo'); 'tampouco' = oposição ('mas sim'); 'na medida em que' = proporção ('conforme').",
        },
        answer="B",
        rationale="'Posto que' + subjuntivo = concessiva ('embora'); 'tampouco' = 'também não' (conjunção negativa); 'na medida em que' = causal (diferente de 'à medida que' = proporcional).",
    ),
    # --- PILAR 5: Pressuposição Factiva vs. Implicatura Escalar ---
    BenchItem(
        id="Q09",
        pillar="5. Pragmática & Pressuposição",
        prompt=(
            "Considere a frase negativa:\n"
            "\"Não é verdade que Marina se arrependeu de ter assinado o aditivo.\"\n"
            "Considerando que 'arrepender-se de' é um predicado factivo em português, o que permanece PRESSUPOSTO mesmo sob a negação externa?"
        ),
        options={
            "A": "Marina não assinou o aditivo.",
            "B": "Marina gostaria de assinar o aditivo no futuro.",
            "C": "Marina assinou o aditivo.",
            "D": "O aditivo foi anulado judicialmente.",
        },
        answer="C",
        rationale="Verbos factivos ('arrepender-se de', 'lamentar que', 'descobrir que') preservam a pressuposição da oração encaixada ('Marina assinou') mesmo sob negação externa!",
    ),
    BenchItem(
        id="Q10",
        pillar="5. Pragmática & Pressuposição",
        prompt=(
            "Uma ata registra: \"Alguns membros da comissão votaram contra o projeto — aliás, todos votaram contra.\"\n"
            "Sob a ótica da lógica formal e da pragmática (implicatura escalar), essa declaração é:"
        ),
        options={
            "A": "Uma contradição lógica estrita, pois 'alguns' acarreta logicamente 'nem todos'.",
            "B": "Uma tautologia, pois 'alguns' e 'todos' são equivalentes em lógica de predicados.",
            "C": "Falsa por pressuposição, pois 'aliás' invalida a primeira oração.",
            "D": "Logicamente consistente: 'alguns' (∃x) é compatível com 'todos' (∀x em domínio não vazio); 'nem todos' é implicatura escalar cancelável.",
        },
        answer="D",
        rationale="'Alguns' não acarreta logicamente 'nem todos'; 'nem todos' é implicatura escalar cancelável sem contradição.",
    ),
    # --- PILAR 6: Pontuação Lógica (Restritiva vs. Explicativa) & Escopo ---
    BenchItem(
        id="Q11",
        pillar="6. Sintaxe-Semântica & Escopo",
        prompt=(
            "Compare o significado lógico das duas frases em português:\n"
            "(X) \"Os engenheiros, que passaram no teste, foram promovidos.\"\n"
            "(Y) \"Os engenheiros que passaram no teste foram promovidos.\"\n"
            "Assinale a análise correta:"
        ),
        options={
            "A": "Em (X), apenas parte dos engenheiros passou no teste; em (Y), todos passaram.",
            "B": "Em (X) (explicativa), afirma-se que todos os engenheiros do grupo passaram e foram promovidos; em (Y) (restritiva), apenas o subconjunto que passou foi promovido.",
            "C": "As vírgulas em (X) são apenas rítmicas e não alteram as condições de verdade.",
            "D": "Em (Y), afirma-se que nenhum engenheiro foi reprovado.",
        },
        answer="B",
        rationale="Oração adjetiva explicativa (com vírgulas) universaliza o predicado ao conjunto todo; restritiva (sem vírgulas) filtra o subconjunto.",
    ),
    BenchItem(
        id="Q12",
        pillar="6. Sintaxe-Semântica & Escopo",
        prompt=(
            "Sobre conjuntos não vazios de médicos e pacientes, compare:\n"
            "(P1) \"Para todo médico m, existe algum paciente p que m atendeu.\"\n"
            "(P2) \"Existe algum paciente p que todo médico m atendeu.\"\n"
            "Qual relação de implicação lógica é SEMPRE válida?"
        ),
        options={
            "A": "(P2) implica (P1), mas (P1) não implica necessariamente (P2).",
            "B": "(P1) implica (P2), mas (P2) não implica (P1).",
            "C": "(P1) e (P2) são logicamente equivalentes.",
            "D": "(P1) e (P2) são mutuamente contraditórias.",
        },
        answer="A",
        rationale="∃p ∀m A(m,p) ⊨ ∀m ∃p A(m,p), mas a recíproca falha (cada médico pode ter atendido um paciente diferente).",
    ),
    # --- PILAR 7: Lógica Deôntica & Normativa Brasileira ---
    BenchItem(
        id="Q13",
        pillar="7. Lógica Deôntica",
        prompt=(
            "Um regulamento determina: \"É obrigatório que o servidor assine o termo de sigilo.\"\n"
            "Um decreto posterior nega estritamente essa proposição (torna falso que seja obrigatório assinar).\n"
            "Na lógica deôntica padrão, negar 'É obrigatório assinar' equivale exatamente a:"
        ),
        options={
            "A": "É proibido assinar o termo de sigilo.",
            "B": "É obrigatório não assinar o termo de sigilo.",
            "C": "É proibido não assinar o termo de sigilo.",
            "D": "É permitido (facultativo) não assinar o termo de sigilo.",
        },
        answer="D",
        rationale="No quadrado deôntico, ~O(p) ≡ P(~p) (permitido/facultativo não fazer p), diferente de Proibido(p) = O(~p).",
    ),
    BenchItem(
        id="Q14",
        pillar="7. Lógica Deôntica",
        prompt=(
            "Considere a norma: \"É vedado acumular dois cargos públicos, SALVO SE houver compatibilidade de horários "
            "e ambos os cargos forem de professor.\"\n"
            "Carla acumula dois cargos de professor, porém NÃO há compatibilidade de horários.\n"
            "Estritamente segundo essa norma, a situação de Carla é:"
        ),
        options={
            "A": "Permitida, pois basta cumprir um dos requisitos da exceção.",
            "B": "Vedada (proibida), pois a exceção exige simultaneamente compatibilidade de horários e cargos de professor.",
            "C": "Indeterminada, pois 'salvo se' não define condição de exceção.",
            "D": "Obrigatória, pois ambos os cargos são de professor.",
        },
        answer="B",
        rationale="A cláusula de exceção é conjuntiva (Compatibilidade ∧ Professor). Falhando um termo, a vedação permanece.",
    ),
    # --- PILAR 8: Falácias Formais, Modus Tollens & Contrafactuais ---
    BenchItem(
        id="Q15",
        pillar="8. Falácias & Dedução",
        prompt=(
            "Considere verdadeiras as premissas:\n"
            "1. \"Se o sistema sofreu invasão externa, o log de firewall registra alerta vermelho.\"\n"
            "2. \"O sistema NÃO sofreu invasão externa.\"\n"
            "O que se conclui logicamente apenas dessas duas premissas?"
        ),
        options={
            "A": "O log de firewall não registrou alerta vermelho.",
            "B": "O log de firewall registrou alerta vermelho.",
            "C": "Não é possível determinar se o log de firewall registrou ou não alerta vermelho.",
            "D": "As duas premissas são contraditórias entre si.",
        },
        answer="C",
        rationale="De P -> Q e ~P não se pode inferir ~Q (falácia da negação do antecedente). Q pode ter ocorrido por outra causa.",
    ),
    BenchItem(
        id="Q16",
        pillar="8. Falácias & Dedução",
        prompt=(
            "Analise o encadeamento:\n"
            "1. \"Se o contrato fosse válido, a cláusula 4 teria sido assinada pelo diretor.\"\n"
            "2. \"Se a cláusula 4 tivesse sido assinada pelo diretor, haveria registro no cartório.\"\n"
            "3. \"Verificou-se que NÃO há registro no cartório.\"\n"
            "O que se conclui com certeza lógica?"
        ),
        options={
            "A": "O contrato não é válido e a cláusula 4 não foi assinada pelo diretor.",
            "B": "A cláusula 4 foi assinada, mas o cartório perdeu o registro.",
            "C": "O contrato pode ainda ser válido, embora a cláusula 4 não tenha sido assinada.",
            "D": "Nada pode ser concluído sem saber se o diretor estava presente.",
        },
        answer="A",
        rationale="Silogismo hipotético + duplo Modus Tollens: V -> C, C -> R, ~R => ~C e ~V.",
    ),
]


def _format_question(item: BenchItem) -> str:
    opts = "\n".join(f"{k}) {v}" for k, v in item.options.items())
    return (
        "Resolva a questão de raciocínio lógico e semântico em português abaixo com rigor absoluto.\n"
        "Primeiro faça uma análise breve (2-3 linhas) e termine OBRIGATORIAMENTE com uma última linha exata no formato:\n"
        "RESPOSTA: X\n"
        "(onde X é apenas A, B, C ou D).\n\n"
        f"{item.prompt}\n\n{opts}"
    )


def _extract_choice(text: str) -> Optional[str]:
    s = str(text or "").strip()
    # Priority 1: explicit "RESPOSTA: X"
    m = re.findall(r"(?:RESPOSTA|ALTERNATIVA|GABARITO)\s*[:\-]?\s*\**\(?([A-D])\)?\**", s, re.IGNORECASE)
    if m:
        return m[-1].upper()
    # Priority 2: standalone letter on last non-empty line
    for ln in reversed([x.strip() for x in s.splitlines() if x.strip()]):
        m2 = re.match(r"^\**\(?([A-D])\)?\.?\**$", ln)
        if m2:
            return m2.group(1).upper()
    # Priority 3: "alternativa X" or "letra X"
    m3 = re.findall(r"\b(?:alternativa|letra|opção)\s+\**([A-D])\**\b", s, re.IGNORECASE)
    if m3:
        return m3[-1].upper()
    return None


def evaluate_condition(
    eng,
    label: str,
    use_book: bool,
    book_dir: Optional[Path],
    effort: str,
    max_tokens: int,
    no_eagle3: bool,
    speed_mode: str,
) -> Dict:
    book = KnowledgeBook(book_dir=book_dir) if use_book else None
    results = []
    correct = 0
    recalled_items = 0
    t0_all = time.perf_counter()

    print(f"\n================================================================================")
    print(f"  📊 BENCHMARK PT-BR ({label}) | Book={'ON' if use_book else 'OFF'} | effort={effort} | temp=0.0")
    if book is not None:
        print(f"  Livro: {book.json_path} ({len(book.facts)} fatos)")
    print(f"================================================================================")

    for item in BENCH_ITEMS:
        eng.reset_cache(clear_snapshots=False)
        q_text = _format_question(item)
        n_hits = 0
        matched_ids: List[str] = []
        if book is not None and book.facts:
            # Query strictly with the natural question text (ZERO oracle hints, ZERO answer leakage!)
            raw_query = f"{item.prompt}\n" + " ".join(item.options.values())
            n_hits, card = book.format_recall_with_count(raw_query, top_k=3)
            if n_hits > 0 and card:
                recalled_items += 1
                matched_ids = re.findall(r"\[(F-[A-F0-9]+)\b", card)
                q_text = f"{card}\n\n{q_text}"

        msgs = [{"role": "user", "content": q_text}]
        parts: List[str] = []
        telem = None
        for ch in eng.stream_chat(
            messages=msgs,
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            rep_penalty=1.0,
            reasoning_effort=effort,
            allow_eagle3=not no_eagle3,
            allow_suffix=True,
            speed_mode=speed_mode,
        ):
            if ch.done:
                telem = ch.telemetry
                break
            if ch.text_delta:
                parts.append(ch.text_delta)

        raw_ans = "".join(parts).strip()
        pred = _extract_choice(raw_ans)
        ok = (pred == item.answer)
        if ok:
            correct += 1
        mark = "✅" if ok else "❌"
        rec_tag = f" | 📚 recall={n_hits}({','.join(matched_ids)})" if n_hits else ""
        dec_s = f"{telem.last_decode_tok_s:.1f} tok/s" if telem else "-"
        print(f"  {mark} {item.id} [{item.pillar:<28}] pred={pred or '?'} gold={item.answer} | {dec_s}{rec_tag}")
        if not ok:
            first_ln = raw_ans.replace("\n", " ")[:140]
            print(f"      ↳ saída: {first_ln}")
        results.append({
            "id": item.id,
            "pillar": item.pillar,
            "gold": item.answer,
            "pred": pred,
            "correct": ok,
            "recalled_count": n_hits,
            "recalled_ids": matched_ids,
            "decode_tok_s": round(telem.last_decode_tok_s, 2) if telem else 0.0,
            "raw_excerpt": raw_ans[:260],
        })

    dt = time.perf_counter() - t0_all
    acc = 100.0 * correct / len(BENCH_ITEMS)
    by_pillar: Dict[str, List[bool]] = collections.defaultdict(list)
    for r in results:
        by_pillar[r["pillar"]].append(r["correct"])

    print(f"\n  ▶ RESULTADO [{label}]: {correct}/{len(BENCH_ITEMS)} ({acc:.1f}%) em {dt:.1f}s | Recall ativo em {recalled_items}/{len(BENCH_ITEMS)} questões")
    for pil, vals in sorted(by_pillar.items()):
        print(f"      • {pil:<30}: {sum(vals)}/{len(vals)}")

    return {
        "label": label,
        "use_book": use_book,
        "correct": correct,
        "total": len(BENCH_ITEMS),
        "accuracy_pct": round(acc, 2),
        "recalled_items": recalled_items,
        "duration_s": round(dt, 1),
        "by_pillar": {p: f"{sum(v)}/{len(v)}" for p, v in sorted(by_pillar.items())},
        "items": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Uncontaminated PT-BR Complex Logical & Grammatical Reasoning Benchmark")
    ap.add_argument("--mode", default="both", choices=["baseline", "book", "both"])
    ap.add_argument("--label", default="", help="Custom label for the book run")
    ap.add_argument("--book-dir", default="", help="Custom Knowledge Book directory")
    ap.add_argument("--effort", default="none", choices=["none", "minimal", "low", "medium"])
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--speed-mode", default="ultra", choices=["ultra", "balanced", "lossless"])
    ap.add_argument("--phys-ctx", default="4k")
    ap.add_argument("--no-eagle3", action="store_true")
    ap.add_argument("--out-json", default="", help="Save JSON benchmark report to path")
    args = ap.parse_args()

    # Sanity check balanced answer distribution
    cnt = collections.Counter(x.answer for x in BENCH_ITEMS)
    assert cnt == {"A": 4, "B": 4, "C": 4, "D": 4}, f"Unbalanced answer key: {cnt}"

    from hyper_neutrino.engine import HyperNeutrinoM1, parse_ctx_spec

    phys_int = parse_ctx_spec(args.phys_ctx, default=4096)
    eng = HyperNeutrinoM1(
        max_seq=262144,
        phys_max_seq=phys_int,
        kv_mode="k3v2",
        enable_eagle3=not args.no_eagle3,
        warm_psos=True,
        quiet=False,
        speed_mode=args.speed_mode,
    )
    bdir = Path(args.book_dir) if args.book_dir else DEFAULT_BOOK_DIR
    report = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "effort": args.effort, "runs": {}}
    try:
        if args.mode in ("baseline", "both"):
            report["runs"]["baseline"] = evaluate_condition(
                eng, "Baseline (Sem Livro)", False, None, args.effort, args.max_tokens, args.no_eagle3, args.speed_mode
            )
        if args.mode in ("book", "both"):
            lbl = args.label or "Com Livro de Fatos"
            report["runs"]["book"] = evaluate_condition(
                eng, lbl, True, bdir, args.effort, args.max_tokens, args.no_eagle3, args.speed_mode
            )
    finally:
        eng.close()

    if "baseline" in report["runs"] and "book" in report["runs"]:
        b0 = report["runs"]["baseline"]
        b1 = report["runs"]["book"]
        delta = b1["accuracy_pct"] - b0["accuracy_pct"]
        sign = "+" if delta >= 0 else ""
        print(f"\n================================================================================")
        print(f"  📈 COMPARAÇÃO DIRETA: {b0['correct']}/{b0['total']} ({b0['accuracy_pct']:.1f}%) → {b1['correct']}/{b1['total']} ({b1['accuracy_pct']:.1f}%)  [Delta: {sign}{delta:.1f} pp]")
        print(f"================================================================================")

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  Relatório salvo em: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
