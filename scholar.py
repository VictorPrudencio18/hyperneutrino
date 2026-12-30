#!/usr/bin/env python3
"""HyperScholar-M1 v2: Autonomous Overnight Curriculum-Driven Study & Continual Learning Engine.

Key v2 breakthroughs over v1 (engineered directly from 8-hour overnight failure analysis):
  0. Phase 0 Autonomous Curriculum Blueprint:
     Before Cycle #1 on any new topic, designs an 8-pillar orthogonal syllabus covering core
     principles, formal rules, exceptions, mechanisms & edge cases (zero bibliographic drift).
  1. Mandatory Pillar Rotation + Rabbit-Hole Breaker:
     Round-robin advances through least-studied pillars and automatically places over-repeated
     sub-entities on cooldown so overnight sessions NEVER fixate 35 cycles on one dead end.
  2. Operational Knowledge + Real Executable Experiments (`HyperCog-M1 v2`):
     Extracts actionable `operational_rule` + domain `triggers` + verified Python experiments
     from authoritative sources (`wiki`, `web_research`, `web_read`, `openalex_search`, `arxiv_search`).
  3. 4-Layer Anti-Hallucination & Anti-Noise Gate:
     - Fresh-context Skeptical Critic with structural JSON prefill (`{"verified_facts": [`).
     - Programmatic Meta-Absence Blocker (rejects "busca retornou vazio" / "não verificado").
     - Literal URL Grounding (`_url_is_grounded`).
     - Source-Snippet Relevance Grounding (`_source_matches_fact` — blocks unrelated DOIs!).
  4. Overnight 8 GB M1 Endurance:
     `caffeinate`, KV reset between cycles, thermal/RAM governor, atomic checkpoints, `Ctrl+C`-safe.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from hyper_neutrino.knowledge_book import (
    KnowledgeBook,
    DEFAULT_BOOK_DIR,
    _fold,
    _tokenize_terms,
    is_meta_absence_text,
)
from hyper_neutrino.cog_kernel import PersistentCogKernel, stream_cognitive_chat
from hyper_neutrino.hyper_os import (
    get_mac_mem_info,
    list_gui_apps,
    close_browser_tabs_or_apps,
    stop_stale_engine_processes,
    start_caffeinate,
    ensure_native_dylib_built,
    print_mem_card,
)

C_RST = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_RED = "\033[31m"
C_MAGENTA = "\033[35m"

CURIOSITY_LENSES: List[Tuple[str, str]] = [
    ("Regras Formais, Mecanismos & Exceções", "Mapeie as regras centrais, condições necessárias/suficientes e exceções rigorosas deste pilar com exemplos contrastivos."),
    ("Experimentação Computacional & Prova", "Formule testes verificáveis, tabelas-verdade, validadores ou simulações em Python no kernel para provar as regras e casos de borda deste pilar!"),
    ("Armadilhas Clássicas & Erros Frequentes", "Identifique os erros mais comuns, falsos cognatos/regras mal aplicadas e mitos sobre este pilar, confrontando com fontes autoritativas e código."),
    ("Fronteira Científica & Aprofundamento", "Consulte literatura técnica/acadêmica e leia seções aprofundadas com `web_read` para extrair detalhes técnicos que manuais rasos omitem."),
]

CURRICULUM_SYSTEM_PROMPT = """Você é o ARQUITETO CURRICULAR do HyperScholar-M1 v2.
Dado um tema complexo que a IA precisa dominar de verdade (não superficialmente), projete um plano de estudo com EXATAMENTE 8 pilares ORTOGONAIS e COMPLEMENTARES.
REGRAS:
1. Cada pilar deve cobrir uma dimensão prática, formal ou técnica distinta do tema (regras, mecanismos, exceções, casos de borda, provas, aplicações).
2. NUNCA crie pilares sobre "datasets", "corpora de NLP", "tamanho de banco de dados" ou "benchmarks" a menos que o próprio tema seja explicitamente sobre datasets.
3. Retorne EXCLUSIVAMENTE JSON válido neste formato exato:
{"pillars":[{"name":"Nome curto do pilar (<=50c)","focus":"Regras exatas, mecanismos, exceções e casos de borda que a IA deve dominar neste pilar (<=180c)","seed_query":"consulta objetiva inicial em PT ou EN"}]}"""

RESEARCHER_PROMPT_TMPL = """[MODO ESTUDO CURIOSO AUTÔNOMO — HYPERSCHOLAR-M1 v2 · CICLO #{cycle}]
Você é um pesquisador autônomo construindo domínio OPERACIONAL e PROFUNDO sobre:
  TEMA PRINCIPAL: "{topic}"
  PILAR OBRIGATÓRIO DESTE CICLO ({pillar_idx}/{pillar_total}): {pillar_name}
  FOCO DO PILAR: {pillar_focus}
  LENTE DESTE CICLO: {lens_name} — {lens_desc}

FERRAMENTAS JÁ PRÉ-CARREGADAS NO `kernel` (NUNCA faça `import web_search` — chame direto!):
- Pesquisa: `wiki(tema, lang='pt', query='regras excecoes usos')` (lê o ARTIGO INTEIRO e extrai as seções de regras!), `web_research(q, n=3, lang='pt')`, `web_read(url, query='regras excecoes')`, `openalex_search(q, n=4)`, `arxiv_search(q, n=4, recent=True)`, `pubmed_search(q, n=4)`
- Verificação & Código: `verify_logic('P -> Q', '~P | Q')`, `sp`, `np`, `opt`, `stats_check`, `chem_mass`, `unit_conv`, `verify_code`

=== O QUE JÁ ESTÁ NO LIVRO NESTE PILAR ===
{pillar_context}
=== PERGUNTA SUGERIDA ===
{suggested_question}
=== TERMOS SATURADOS (EM COOLDOWN — NÃO REPITA!) ===
{cooldown_terms}

REGRAS DE OURO DESTE CICLO:
1. Foque 100% em DOMINAR AS REGRAS CONCRETAS, CONDIÇÕES OBRIGATÓRIAS/PROIBIDAS, EXCEÇÕES E CASOS DE BORDA do pilar "{pillar_name}"! NUNCA produza platitudes rasas ("o tema tem regras e exceções; consulte o manual") nem perca tempo com história diplomática ou tamanho de datasets.
2. Faça de 1 a 2 chamadas densas ao `kernel`:
   - Chamada 1: chame `wiki('Subtema específico', lang='pt', query='regras casos obrigatoria proibida excecoes')` em 2 conceitos concretos do pilar (combinados na mesma chamada!) para extrair as REGRAS EXATAS das seções internas dos artigos!
   - Chamada 2: execute um **experimento / validador / tabela-verdade / bateria de casos de borda REAL em Python** no `kernel` testando as regras extraídas (NUNCA escreva código Python apenas em texto sem executar!).
3. Ao terminar, entregue um relatório técnico e operacional contendo:
   - **Regras operacionais exatas com condições e exceções concretas** (prontas para resolver questões difíceis inéditas!)
   - **Gatilhos / sinais** onde cada regra se aplica (palavras-chave, construções, prefixos, operadores)
   - **Resultado do experimento executado no kernel**
   - **Armadilhas / erros comuns refutados** e **2 perguntas aprofundadas** sobre regras ainda não cobertas."""

CRITIC_SYSTEM_PROMPT = """Você é o AUDITOR CÉTICO ADVERSARIAL do Livro de Fatos Estudados (HyperScholar-M1 v2).
Confronte CADA descoberta do Pesquisador ESTRITAMENTE contra as EVIDÊNCIAS BRUTAS DO KERNEL abaixo.

REGRAS RÍGIDAS:
1. APROVE em `verified_facts` (1 a 3 entradas mais densas e distintas) SOMENTE conhecimento técnico CONCRETO apoiado em URL LITERAL relevante nas evidências brutas OU experimento Python `[OK]`.
2. PROIBIDO salvar meta-fatos de busca ("busca retornou vazio", "não verificado") OU generalidades vazias ("consulte o manual", "o tema tem regras e exceções") — rejeite-os em `rejected_claims`!
3. NUNCA anexe uma URL cujo conteúdo/título nas evidências brutas não tenha relação direta com o fato!
4. Preencha `operational_rule` com uma REGRA OPERACIONAL CONCRETA, ACIONÁVEL, COM CONDIÇÕES EXATAS, EXCEÇÕES E EXEMPLOS (<=360 chars) extraída das evidências brutas, e `triggers` com 4-7 palavras/expressões/prefixos literais que disparam a regra!
5. Em `refuted_myths`, coloque APENAS erros/mitos reais do domínio (NUNCA notas sobre falta de evidência bruta!).
6. Retorne EXCLUSIVAMENTE JSON válido compacto neste esquema:
{"verified_facts":[{"title":"<=90c","operational_rule":"Regra concreta de decisão + condições proibidas/obrigatórias + exceções + exemplo (<=360c)","claim":"Síntese verificável em 1-2 frases","explanation":"Explicação técnica com detalhes verificados (2-4 frases)","triggers":["gatilho 1","gatilho 2","gatilho 3","gatilho 4"],"evidence_type":"peer_reviewed|multi_source|experiment_verified","confidence":0.90,"sources":[{"title":"Título real","url":"https://url-literal-relevante","date":"2026"}],"experiment_code":"","experiment_result":"","critique":"nota crítica breve","tags":["tag1","tag2"]}],"refuted_myths":[{"claim":"Erro/mito do domínio","why_refuted":"Correção apoiada nas evidências"}],"rejected_claims":[{"claim":"...","reason":"..."}],"next_questions":[{"question":"Pergunta técnica aprofundada","reason":"Lacuna real do domínio","priority":0.85}]}"""


class LiveJournal:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = log_path.open("a", encoding="utf-8")

    def write(self, text: str, ansi_text: Optional[str] = None) -> None:
        sys.stdout.write(ansi_text if ansi_text is not None else text)
        sys.stdout.flush()
        clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
        self.fp.write(clean)
        self.fp.flush()

    def close(self) -> None:
        try:
            self.fp.close()
        except Exception:
            pass


def _extract_urls(text: str) -> Set[str]:
    return set(re.findall(r"https?://[^\s\"'\]\)\},<>]+", str(text or "")))


def _norm_url_for_grounding(u: str) -> str:
    s = str(u or "").strip().rstrip(".,;)>]")
    s = re.sub(r"^https?://(www\.)?", "", s, flags=re.IGNORECASE)
    return s.split("?", 1)[0].rstrip("/")


def _url_is_grounded(url: str, raw_urls: Set[str], raw_blob: str) -> bool:
    u = str(url or "").strip().rstrip(".,;)>]")
    if not u.startswith(("http://", "https://")):
        return False
    if u in raw_urls or u in raw_blob:
        return True
    base = _norm_url_for_grounding(u)
    if not base:
        return False
    for ru in raw_urls:
        rbase = _norm_url_for_grounding(ru)
        if base == rbase or (len(base) >= 18 and (rbase.startswith(base) or base.startswith(rbase))):
            return True
    return False


def _source_matches_fact(url: str, src_title: str, fact_text: str, raw_blob: str) -> bool:
    """Layer-3 grounding: ensure the exact source entry in raw evidence actually relates to the fact (blocks unrelated DOIs!)."""
    f_terms = set(_tokenize_terms(fact_text))
    if not f_terms:
        return True
    base = _norm_url_for_grounding(url)
    low_blob = raw_blob.lower()
    idx = low_blob.find(base.lower())
    if idx < 0 and len(base) > 32:
        # Match by tail (article ID / DOI slug) rather than truncated domain prefix!
        idx = low_blob.find(base.lower()[-32:])
    ctx = ""
    if idx >= 0:
        # Isolate ONLY the enclosing JSON record `{...}` around this URL so neighboring results don't bleed in!
        lb = raw_blob.rfind("{", max(0, idx - 280), idx)
        rb = raw_blob.find("}", idx, min(len(raw_blob), idx + 320))
        lo = lb if lb >= 0 else max(0, idx - 120)
        hi = (rb + 1) if rb >= 0 else min(len(raw_blob), idx + 140)
        ctx = raw_blob[lo:hi]
    s_terms = set(_tokenize_terms(f"{src_title} {url} {ctx}"))
    if not s_terms:
        return True
    return len(f_terms & s_terms) >= 1


def _safe_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        s = str(val).strip().rstrip("%")
        v = float(s)
        if v > 1.0 and str(val).strip().endswith("%"):
            v = v / 100.0
        return v if v == v else default
    except Exception:
        return default


def _safe_str_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [x.strip() for x in val.split(",") if x.strip()]
    if isinstance(val, (list, tuple, set)):
        return [str(x).strip() for x in val if str(x).strip()]
    return []


def _extract_json_object(text: str, fallback_key: str = "verified_facts") -> Optional[Dict[str, Any]]:
    """Robustly extract JSON returned by Critic or Curriculum planner (with truncated-JSON salvage)."""
    s = str(text or "").strip()
    if not s:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    if start == -1:
        return None
    sub = s[start:]
    try:
        obj, _ = json.JSONDecoder().raw_decode(sub)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    end = sub.rfind("}")
    if end > 0:
        try:
            obj = json.loads(sub[: end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Salvage all complete dict items inside fallback_key list
    m_k = re.search(rf'"{re.escape(fallback_key)}"\s*:\s*\[', sub)
    if m_k:
        pos = m_k.end()
        dec = json.JSONDecoder()
        items: List[Dict[str, Any]] = []
        while pos < len(sub):
            while pos < len(sub) and sub[pos] in " \t\r\n,":
                pos += 1
            if pos >= len(sub) or sub[pos] != "{":
                break
            try:
                it, nxt = dec.raw_decode(sub, pos)
                if isinstance(it, dict):
                    items.append(it)
                pos = nxt
            except Exception:
                break
        if items:
            if fallback_key == "verified_facts":
                return {"verified_facts": items, "refuted_myths": [], "rejected_claims": [], "next_questions": []}
            return {fallback_key: items}
    return None


def _extract_queries_from_code(code: str) -> List[str]:
    qs: List[str] = []
    for m in re.finditer(
        r"(?:web_research|web_search|wiki|news_search|arxiv_search|pubmed_search|openalex_search|tech_search)\s*\(\s*['\"]([^'\"]{3,140})['\"]",
        code or "",
    ):
        qs.append(m.group(1).strip())
    return qs


def _compute_cooldown_terms(book: KnowledgeBook, topic: str) -> Set[str]:
    """Rabbit-Hole Breaker: identify over-repeated sub-entities (>= 2 facts) that aren't core topic title words."""
    topic_core = set(_tokenize_terms(topic))
    counts: Dict[str, int] = collections.Counter()
    for f in book.facts:
        if _fold(f.topic) != _fold(topic):
            continue
        for tok in set(_tokenize_terms(f"{f.title} {f.claim}")):
            if len(tok) >= 4 and tok not in topic_core:
                counts[tok] += 1
    return {tok for tok, c in counts.items() if c >= 3}


def _build_pillar_summary(book: KnowledgeBook, topic: str, pillar_name: str) -> str:
    same_pil = [f for f in book.facts if _fold(f.topic) == _fold(topic) and _fold(f.pillar) == _fold(pillar_name)]
    other_cnt = sum(1 for f in book.facts if _fold(f.topic) == _fold(topic) and _fold(f.pillar) != _fold(pillar_name))
    if not same_pil:
        return f"(Pilar ainda virgem — 0 fatos neste pilar; {other_cnt} fatos já salvos em outros pilares do tema.)"
    lines = [f"Já existem {len(same_pil)} fato(s) neste pilar ({other_cnt} em outros pilares):"]
    for f in same_pil[-8:]:
        rule_s = f" | Regra: {f.operational_rule[:120]}" if f.operational_rule else ""
        lines.append(f"- [{f.id}] {f.title}: {f.claim[:120]}{rule_s}")
    return "\n".join(lines)


def _ensure_curriculum_blueprint(
    eng: Any,
    book: KnowledgeBook,
    topic: str,
    journal: LiveJournal,
    no_eagle3: bool,
    speed_mode: str,
) -> List[Dict[str, Any]]:
    """Phase 0: Autonomously generate & persist an 8-pillar orthogonal curriculum blueprint for any new topic."""
    existing = book.get_curriculum(topic)
    if existing and len(existing) >= 4:
        return existing

    journal.write(
        "\n🧭 [Fase 0 · Arquiteto Curricular] Mapeando 8 pilares ortogonais do tema para evitar tocas de coelho...\n",
        f"\n{C_CYAN}{C_BOLD}🧭 [Fase 0 · Arquiteto Curricular] Mapeando 8 pilares ortogonais do tema...{C_RST}\n",
    )
    eng.reset_cache(clear_snapshots=False)
    c_msgs = [
        {"role": "system", "content": CURRICULUM_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"TEMA: {topic}\n\n"
                "Projete 8 pilares ortogonais e abrangentes de regras formais, mecanismos, exceções, "
                "armadilhas e casos de borda que uma IA precisa dominar completamente sobre este tema. "
                "Complete o JSON."
            ),
        },
    ]
    pref = '{"pillars": ['
    parts = [pref]
    for ch in eng.stream_chat(
        messages=c_msgs,
        max_tokens=720,
        temperature=0.15,
        top_p=0.95,
        rep_penalty=1.02,
        reasoning_effort="none",
        allow_eagle3=not no_eagle3,
        allow_suffix=True,
        append_prompt_text=pref,
        speed_mode=speed_mode,
    ):
        if ch.done:
            break
        if ch.text_delta:
            parts.append(ch.text_delta)

    parsed = _extract_json_object("".join(parts), fallback_key="pillars")
    pillars: List[Dict[str, Any]] = []
    if parsed and isinstance(parsed.get("pillars"), list):
        for p in parsed["pillars"][:10]:
            if isinstance(p, dict) and p.get("name"):
                pillars.append({
                    "name": str(p["name"]).strip()[:70],
                    "focus": str(p.get("focus") or "").strip()[:220],
                    "seed_query": str(p.get("seed_query") or p["name"]).strip()[:120],
                    "cycles_spent": 0,
                })

    if len(pillars) < 3:
        # Clean generic domain-agnostic fallback (never topic-hardcoded!)
        pillars = [
            {"name": "Fundamentos e Definições Formais", "focus": f"Princípios básicos, definições exatas e taxonomia de {topic}.", "seed_query": topic, "cycles_spent": 0},
            {"name": "Regras Centrais e Operadores", "focus": f"Principais regras operacionais e mecanismos estruturais de {topic}.", "seed_query": f"{topic} regras principais", "cycles_spent": 0},
            {"name": "Exceções e Casos de Borda", "focus": f"Exceções rigorosas, restrições e casos limítrofes em {topic}.", "seed_query": f"{topic} exceções casos especiais", "cycles_spent": 0},
            {"name": "Armadilhas e Erros Comuns", "focus": f"Confusões frequentes, mitos e contraexemplos em {topic}.", "seed_query": f"{topic} erros comuns armadilhas", "cycles_spent": 0},
            {"name": "Composicionalidade e Casos Complexos", "focus": f"Interação de múltiplas regras simultâneas em problemas difíceis de {topic}.", "seed_query": f"{topic} análise avançada", "cycles_spent": 0},
            {"name": "Síntese e Verificação Formal", "focus": f"Testes computacionais e validação sistemática dos princípios de {topic}.", "seed_query": f"{topic} verificação formal", "cycles_spent": 0},
        ]

    book.set_curriculum(topic, pillars)
    for idx, p in enumerate(pillars, 1):
        journal.write(f"  📌 Pilar {idx}: {p['name']} — {p['focus'][:110]}\n")
    return pillars


def run_study_session(
    topic: str,
    hours: float = 0.0,
    max_cycles: int = 0,
    cooldown_s: float = 3.0,
    speed_mode: str = "ultra",
    effort: str = "low",
    max_tokens_research: int = 1800,
    max_tokens_critic: int = 920,
    no_eagle3: bool = False,
    phys_ctx: str = "",
    clean_apps: bool = False,
    extreme_clean: bool = False,
    book_dir: Optional[Path] = None,
    show_thinking: bool = True,
    existing_engine: Any = None,
    existing_kernel: Optional[PersistentCogKernel] = None,
) -> int:
    from hyper_neutrino.engine import HyperNeutrinoM1, parse_ctx_spec

    book = KnowledgeBook(book_dir=book_dir)
    log_path = book.book_dir / "study_live.log"
    journal = LiveJournal(log_path)

    stop_requested = False
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_sig(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True
        journal.write("\n[HyperScholar-M1 v2] Sinal de parada recebido — finalizando ciclo atual e salvando o Livro com segurança...\n")

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    journal.write(
        "================================================================================\n"
        "  🔬 HYPERSCHOLAR-M1 v2 · CURRICULUM-DRIVEN OVERNIGHT CONTINUAL LEARNING\n"
        f"  Tema: {topic}\n"
        f"  Duração alvo: {f'{hours:.1f}h' if hours > 0 else 'ilimitada (até Ctrl+C)'} | "
        f"Ciclos máx: {max_cycles if max_cycles > 0 else 'ilimitado'} | Modo: {speed_mode}/{effort}\n"
        f"  Livro de Fatos: {book.md_path}\n"
        f"  Diário ao vivo: {log_path}\n"
        "================================================================================\n"
    )

    owns_engine = existing_engine is None
    owns_kernel = existing_kernel is None
    caff = None

    if owns_engine:
        if clean_apps:
            stop_stale_engine_processes(dry_run=False)
            apps = list_gui_apps(keep_apps=set(), close_ide=extreme_clean)
            close_browser_tabs_or_apps(apps, auto=True, force=False, dry_run=False)
            print_mem_card("RAM disponível para estudo overnight:", get_mac_mem_info())
        ensure_native_dylib_built()
        caff = start_caffeinate()
        if caff is not None:
            journal.write("  ✓ Caffeinate ativo (Mac permanece acordado e em performance constante).\n")

    if owns_kernel:
        kernel = PersistentCogKernel(timeout_s=16.0, book_json_path=book.json_path)
        kernel.warm_async()
    else:
        kernel = existing_kernel  # type: ignore[assignment]

    if owns_engine:
        phys_int = parse_ctx_spec(phys_ctx, default=0) if phys_ctx else 0
        eng = HyperNeutrinoM1(
            max_seq=262144,
            phys_max_seq=phys_int,
            kv_mode="k3v2",
            enable_eagle3=not no_eagle3,
            warm_psos=True,
            quiet=False,
            speed_mode=speed_mode,
        )
    else:
        eng = existing_engine

    t_session0 = time.perf_counter()
    deadline = (t_session0 + hours * 3600.0) if hours > 0 else None
    cycles_done = 0
    facts_added = 0
    facts_revised = 0
    claims_rejected = 0
    exps_run = 0

    try:
        # Phase 0: Build or load persistent 8-pillar Curriculum Blueprint!
        pillars = _ensure_curriculum_blueprint(eng, book, topic, journal, no_eagle3, speed_mode)

        while not stop_requested:
            if max_cycles > 0 and cycles_done >= max_cycles:
                break
            if deadline is not None and time.perf_counter() >= deadline:
                journal.write(f"\n[HyperScholar-M1 v2] Tempo programado ({hours:.1f}h) concluído!\n")
                break

            mem_info = get_mac_mem_info()
            if not mem_info.thermal_ok or mem_info.free_pct < 12:
                pause_s = 30.0 if not mem_info.thermal_ok else 15.0
                journal.write(
                    f"\n  [Governador M1] Térmica={'OK' if mem_info.thermal_ok else 'QUENTE'} · "
                    f"RAM livre={mem_info.free_pct}% → pausa de resfriamento de {pause_s:.0f}s...\n"
                )
                time.sleep(pause_s)
                if stop_requested:
                    break

            cycles_done += 1
            cycle_num = int(book.meta.get("total_study_cycles", 0)) + 1

            # Mandatory round-robin pillar rotation: pick the pillar with fewest cycles_spent!
            min_cs = min(int(p.get("cycles_spent", 0)) for p in pillars)
            pil_idx = next(i for i, p in enumerate(pillars) if int(p.get("cycles_spent", 0)) == min_cs)
            cur_pillar = pillars[pil_idx]
            pillar_name = cur_pillar["name"]
            pillar_focus = cur_pillar.get("focus", "")
            lens_name, lens_desc = CURIOSITY_LENSES[(cycle_num - 1) % len(CURIOSITY_LENSES)]

            cooldown_set = _compute_cooldown_terms(book, topic)
            next_oq = book.pop_next_question(topic, pillar=pillar_name, cooldown_terms=cooldown_set)
            if next_oq is not None:
                suggested_q = f"→ {next_oq.question}  (Motivo: {next_oq.reason})"
            else:
                seed_q = cur_pillar.get("seed_query") or pillar_name
                suggested_q = f"→ Domine as regras formais, exceções e casos de borda de '{pillar_name}' (sugestão de busca inicial: {seed_q!r})."

            cd_str = ", ".join(sorted(cooldown_set)[:12]) if cooldown_set else "(nenhum)"

            journal.write(
                f"\n────────────────────────────────────────────────────────────────────────────────\n"
                f"🔬 CICLO #{cycle_num}  |  {time.strftime('%H:%M:%S')}  |  Pilar {pil_idx+1}/{len(pillars)}: {pillar_name}\n"
                f"   Lente: {lens_name}\n"
                f"   Alvo : {suggested_q[:160]}\n"
                f"────────────────────────────────────────────────────────────────────────────────\n",
                f"\n{C_CYAN}{C_BOLD}────────────────────────────────────────────────────────────────────────────────\n"
                f"🔬 CICLO #{cycle_num}  |  {time.strftime('%H:%M:%S')}  |  Pilar {pil_idx+1}/{len(pillars)}: {pillar_name}\n"
                f"   Lente: {lens_name}\n"
                f"   Alvo : {suggested_q[:160]}\n"
                f"────────────────────────────────────────────────────────────────────────────────{C_RST}\n",
            )

            if cycles_done > 1 and (cycles_done % 6 == 1):
                kernel.reset()

            # =================================================================
            # PHASE 1 + 2: CURIOUS RESEARCHER + EXECUTABLE EXPERIMENTS
            # =================================================================
            eng.reset_cache(clear_snapshots=False)
            researcher_prompt = RESEARCHER_PROMPT_TMPL.format(
                cycle=cycle_num,
                topic=topic,
                pillar_idx=pil_idx + 1,
                pillar_total=len(pillars),
                pillar_name=pillar_name,
                pillar_focus=pillar_focus,
                lens_name=lens_name,
                lens_desc=lens_desc,
                pillar_context=_build_pillar_summary(book, topic, pillar_name),
                suggested_question=suggested_q,
                cooldown_terms=cd_str,
            )
            r_msgs = [{"role": "user", "content": researcher_prompt}]
            r_text_parts: List[str] = []
            raw_evidence_ok: List[str] = []
            raw_evidence_err: List[str] = []
            raw_urls: Set[str] = set()
            cycle_queries: List[str] = []
            cycle_had_experiment_ok = False
            cycle_exp_code = ""
            cycle_exp_result = ""
            in_think = False
            t_cyc0 = time.perf_counter()

            for ev in stream_cognitive_chat(
                engine=eng,
                messages=r_msgs,
                kernel=kernel,
                max_tokens=max_tokens_research,
                max_steps=3,
                temperature=0.30,
                top_p=0.95,
                rep_penalty=1.04,
                reasoning_effort=effort,
                allow_eagle3=not no_eagle3,
                allow_suffix=True,
                speed_mode=speed_mode,
            ):
                if ev.kind == "thinking" and show_thinking:
                    if not in_think:
                        journal.write(f"\n── 🧠 Pensamento (Investigador · Passo {ev.step}) ──\n", f"\n{C_DIM}── 🧠 Pensamento (Investigador · Passo {ev.step}) ──\n")
                        in_think = True
                    journal.write(ev.delta, ev.delta)
                elif ev.kind == "kernel_call":
                    if in_think:
                        journal.write("\n── Fim do Pensamento ──\n", f"\n── Fim do Pensamento ──{C_RST}\n")
                        in_think = False
                    cycle_queries.extend(_extract_queries_from_code(ev.code))
                    is_web = any(k in ev.code for k in ("web_", "wiki(", "news_", "arxiv_", "pubmed_", "openalex_", "tech_"))
                    icon = "🌐" if is_web else "🧪"
                    preview = "\n".join("  | " + ln for ln in ev.code.splitlines()[:12])
                    journal.write(f"\n{icon} [HyperCog K#{ev.step}]\n{preview}\n", f"\n{C_CYAN}{icon} [HyperCog K#{ev.step}]{C_RST}\n{preview}\n")
                elif ev.kind == "kernel_result" and ev.result is not None:
                    res_txt = ev.result.to_model_text()
                    col = C_GREEN if ev.result.ok else C_RED
                    journal.write(res_txt + "\n", f"{col}{res_txt}{C_RST}\n")
                    blk = f"--- TOOL K#{ev.step} ({'OK' if ev.result.ok else 'ERR'}) ---\nCODE: {ev.code[:280]}\nRESULT:\n{res_txt[:1400]}"
                    if ev.result.ok:
                        raw_evidence_ok.append(blk)
                        raw_urls |= _extract_urls(res_txt)
                    else:
                        raw_evidence_err.append(blk)
                    has_compute = any(
                        tok in ev.code
                        for tok in ("sp.", "np.", "la.", "opt.", "integrate.", "stats_check", "verify_code", "prove_eq", "check_ineq", "falsify", "min_ex", "max_ex", "taylor", "chem_mass", "unit_conv", "finance", "verify_logic", "def ", "for ", "assert ", "re.", "print(")
                    )
                    is_web_only = any(k in ev.code for k in ("web_", "wiki(", "news_", "arxiv_", "pubmed_", "openalex_", "tech_")) and not any(
                        tok in ev.code for tok in ("verify_logic", "def ", "assert ", "sp.", "np.", "opt.", "stats_check", "re.search", "re.match", "re.fullmatch")
                    )
                    if ev.result.ok and has_compute and not is_web_only and (ev.result.val or ev.result.out):
                        cycle_had_experiment_ok = True
                        exps_run += 1
                        cycle_exp_code = ev.code[:600]
                        cycle_exp_result = (ev.result.val or ev.result.out)[:300]
                elif ev.kind == "step_done" and ev.telemetry is not None:
                    if in_think:
                        journal.write("\n── Fim do Pensamento ──\n", f"\n── Fim do Pensamento ──{C_RST}\n")
                        in_think = False
                    t = ev.telemetry
                    hit = 100.0 * t.last_cached_tokens / max(1, t.last_active_prompt_tokens)
                    journal.write(
                        f"  [Investigador P{ev.step} · KV {hit:.0f}% · TTFT {t.last_ttft_ms:.0f}ms · dec {t.last_decode_tok_s:.1f} tok/s · Phys {t.phys_footprint_gb:.2f}GB]\n",
                        f"{C_DIM}  [Investigador P{ev.step} · KV {hit:.0f}% · TTFT {t.last_ttft_ms:.0f}ms · dec {t.last_decode_tok_s:.1f} tok/s · Phys {t.phys_footprint_gb:.2f}GB]{C_RST}\n",
                    )
                elif ev.kind == "text":
                    if in_think:
                        journal.write("\n── Fim do Pensamento ──\n", f"\n── Fim do Pensamento ──{C_RST}\n")
                        in_think = False
                    r_text_parts.append(ev.delta)
                    journal.write(ev.delta, ev.delta)
                elif ev.kind == "done":
                    if in_think:
                        journal.write("\n── Fim do Pensamento ──\n", f"\n── Fim do Pensamento ──{C_RST}\n")
                        in_think = False

            researcher_report = "".join(r_text_parts).strip()
            # Only treat successful tool outputs as ground-truth evidence (never promote error tracebacks/URLs!)
            raw_evidence_blocks = raw_evidence_ok
            raw_evidence_blob = "\n\n".join(raw_evidence_blocks)[:3400]
            journal.write("\n")

            if stop_requested and not raw_evidence_blocks:
                break

            # =================================================================
            # PHASE 3: FAST SKEPTICAL CRITIC + 4-LAYER PROGRAMMATIC GATE
            # =================================================================
            journal.write(
                "\n⚖️  [Crítico Cético v2] Auditando evidências brutas, regras operacionais e relevância das fontes...\n",
                f"\n{C_MAGENTA}{C_BOLD}⚖️  [Crítico Cético v2] Auditando evidências brutas, regras operacionais e relevância das fontes...{C_RST}\n",
            )
            eng.reset_cache(clear_snapshots=False)
            critic_user = (
                f"TEMA: {topic}\n"
                f"PILAR: {pillar_name}\n\n"
                f"=== EVIDÊNCIAS BRUTAS DO KERNEL (ÚNICA FONTE DE VERDADE!) ===\n"
                f"{raw_evidence_blob if raw_evidence_blob else '(NENHUMA FERRAMENTA EXECUTADA — REJEITE QUALQUER FATO SEM EVIDÊNCIA!)'}\n\n"
                f"=== RELATÓRIO DO PESQUISADOR ===\n"
                f"{researcher_report[:1700]}\n\n"
                "Complete o JSON com 1 a 3 regras operacionais verificadas (SEM meta-fatos de busca vazia!)."
            )
            c_msgs = [
                {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": critic_user},
            ]
            json_prefix = '{"verified_facts": ['
            c_text_parts: List[str] = [json_prefix]
            c_telem = None
            for ch in eng.stream_chat(
                messages=c_msgs,
                max_tokens=max_tokens_critic,
                temperature=0.0,
                top_p=0.95,
                rep_penalty=1.0,
                reasoning_effort="none",
                allow_eagle3=not no_eagle3,
                allow_suffix=True,
                append_prompt_text=json_prefix,
                speed_mode=speed_mode,  # Ultra keeps critic ~3-4x faster while Python gates enforce grounding!
            ):
                if ch.done:
                    c_telem = ch.telemetry
                    break
                if ch.text_delta:
                    c_text_parts.append(ch.text_delta)

            if c_telem is not None:
                journal.write(
                    f"  [Crítico v2 · TTFT {c_telem.last_ttft_ms:.0f}ms · dec {c_telem.last_decode_tok_s:.1f} tok/s ({c_telem.last_gen_tokens} tok)]\n",
                    f"{C_DIM}  [Crítico v2 · TTFT {c_telem.last_ttft_ms:.0f}ms · dec {c_telem.last_decode_tok_s:.1f} tok/s ({c_telem.last_gen_tokens} tok)]{C_RST}\n",
                )

            critic_raw = "".join(c_text_parts).strip()
            audit = _extract_json_object(critic_raw, fallback_key="verified_facts")

            # =================================================================
            # PHASE 4: 4-LAYER PROGRAMMATIC GROUNDING + BOOK CONSOLIDATION
            # =================================================================
            cyc_added = 0
            cyc_rev = 0
            cyc_rej = 0
            cyc_new_q = 0

            if audit is None:
                journal.write(f"  ⚠️  Crítico não retornou JSON estruturado neste ciclo (raw={critic_raw[:240]!r}).\n")
            else:
                for vf in (audit.get("verified_facts") or [])[:3]:
                    if not isinstance(vf, dict):
                        continue
                    title = str(vf.get("title") or "").strip()
                    op_rule = str(vf.get("operational_rule") or "").strip()
                    claim = str(vf.get("claim") or "").strip()
                    expl = str(vf.get("explanation") or "").strip()
                    if len(title) < 5 or len(claim) < 15:
                        cyc_rej += 1
                        continue

                    # Gate Layer 1: Hard Meta-Absence Blocker
                    if is_meta_absence_text(title, claim):
                        cyc_rej += 1
                        journal.write(
                            f"  🚫 [Gate Anti-Meta-Fato] Descartado '{title}' (meta-fato de busca vazia/inexistência).\n",
                            f"  {C_YELLOW}🚫 [Gate Anti-Meta-Fato] Descartado '{title}' (não é conhecimento do domínio).{C_RST}\n",
                        )
                        continue

                    # Gate Layers 2 & 3: Literal URL Grounding + Source-Snippet Relevance!
                    fact_blob = f"{pillar_name} {title} {op_rule} {claim}"
                    grounded_srcs: List[Dict[str, str]] = []
                    for s in (vf.get("sources") or []):
                        if isinstance(s, dict):
                            u = str(s.get("url") or "").strip()
                            t = str(s.get("title") or "").strip()
                            if u and _url_is_grounded(u, raw_urls, raw_evidence_blob):
                                if _source_matches_fact(u, t, fact_blob, raw_evidence_blob):
                                    grounded_srcs.append({"title": t or u, "url": u, "date": str(s.get("date") or "")[:20]})

                    exp_code = str(vf.get("experiment_code") or "").strip()
                    exp_res = str(vf.get("experiment_result") or "").strip()
                    if cycle_had_experiment_ok and not exp_res:
                        # Only attach cycle experiment if it actually shares topical terms with this fact
                        exp_terms = set(_tokenize_terms(f"{cycle_exp_code} {cycle_exp_result}"))
                        fact_terms = set(_tokenize_terms(fact_blob))
                        if exp_terms and fact_terms and len(exp_terms & fact_terms) >= 1:
                            exp_code = cycle_exp_code
                            exp_res = cycle_exp_result

                    # Gate Layer 4: Must have >= 1 relevant grounded URL OR verified Python experiment!
                    if not grounded_srcs and not (cycle_had_experiment_ok and exp_res):
                        cyc_rej += 1
                        journal.write(
                            f"  🚫 [Gate Anti-Alucinação] Rejeitado '{title}' (sem URL relevante nas evidências brutas nem experimento OK).\n",
                            f"  {C_RED}🚫 [Gate Anti-Alucinação] Rejeitado '{title}' (sem fonte relevante nem experimento OK).{C_RST}\n",
                        )
                        continue

                    ev_type = str(vf.get("evidence_type") or "multi_source")
                    if ev_type not in ("peer_reviewed", "multi_source", "experiment_verified"):
                        ev_type = "experiment_verified" if (cycle_had_experiment_ok and not grounded_srcs) else "multi_source"

                    raw_tags = _safe_str_list(vf.get("tags"))
                    raw_trigs = _safe_str_list(vf.get("triggers"))
                    if not raw_trigs:
                        raw_trigs = raw_tags[:5]

                    action, saved_fact = book.add_or_revise_fact(
                        topic=topic,
                        title=title,
                        claim=claim,
                        explanation=expl,
                        evidence_type=ev_type,
                        confidence=_safe_float(vf.get("confidence"), 0.85),
                        sources=grounded_srcs,
                        experiment_code=exp_code if cycle_had_experiment_ok else "",
                        experiment_result=exp_res if cycle_had_experiment_ok else "",
                        critique=str(vf.get("critique") or ""),
                        tags=raw_tags,
                        operational_rule=op_rule,
                        triggers=raw_trigs,
                        pillar=pillar_name,
                    )
                    if action == "added":
                        cyc_added += 1
                        facts_added += 1
                        journal.write(
                            f"  ✅ [LIVRO +{saved_fact.id}] {saved_fact.title} (conf={saved_fact.confidence:.2f}, regra={'SIM' if saved_fact.operational_rule else 'NÃO'}, gatilhos={len(saved_fact.triggers)}, exp={'SIM' if saved_fact.experiment_result else 'NÃO'})\n",
                            f"  {C_GREEN}{C_BOLD}✅ [LIVRO +{saved_fact.id}]{C_RST} {saved_fact.title} {C_DIM}(conf={saved_fact.confidence:.2f}, regra={'SIM' if saved_fact.operational_rule else 'NÃO'}, gatilhos={len(saved_fact.triggers)}, exp={'SIM' if saved_fact.experiment_result else 'NÃO'}){C_RST}\n",
                        )
                    else:
                        cyc_rev += 1
                        facts_revised += 1
                        journal.write(
                            f"  🔄 [REVISADO {saved_fact.id} rev{saved_fact.revision}] {saved_fact.title}\n",
                            f"  {C_CYAN}🔄 [REVISADO {saved_fact.id} rev{saved_fact.revision}] {saved_fact.title}{C_RST}\n",
                        )

                for rm in (audit.get("refuted_myths") or [])[:3]:
                    if isinstance(rm, dict) and rm.get("claim") and rm.get("why_refuted"):
                        if not is_meta_absence_text(str(rm["claim"]), str(rm["why_refuted"])):
                            book.add_refuted(topic, str(rm["claim"]), str(rm["why_refuted"]))
                            journal.write(f"  ❌ [MITO REFUTADO] {str(rm['claim'])[:100]}\n", f"  {C_YELLOW}❌ [MITO REFUTADO] {str(rm['claim'])[:100]}{C_RST}\n")

                for rc_item in (audit.get("rejected_claims") or []):
                    if isinstance(rc_item, dict) and rc_item.get("claim"):
                        cyc_rej += 1
                        journal.write(f"  🗑️  [Crítico rejeitou] {str(rc_item['claim'])[:90]} ({str(rc_item.get('reason',''))[:80]})\n")

                nqs: List[Tuple[str, str, float]] = []
                for nq in (audit.get("next_questions") or [])[:3]:
                    if isinstance(nq, dict) and nq.get("question"):
                        nqs.append((str(nq["question"]), str(nq.get("reason") or ""), _safe_float(nq.get("priority"), 0.8)))
                cyc_new_q = book.push_open_questions(topic, nqs, pillar=pillar_name)

            if next_oq is not None:
                if (cyc_added + cyc_rev) > 0:
                    q_status = "resolved"
                elif int(getattr(next_oq, "attempts", 0)) + 1 < 2:
                    q_status = "open"
                else:
                    q_status = "abandoned"
                book.mark_question(topic, next_oq.question, q_status)

            # Advance pillar cycle counter so next cycle ALWAYS rotates to an uncovered pillar!
            pillars[pil_idx]["cycles_spent"] = int(pillars[pil_idx].get("cycles_spent", 0)) + 1
            book.set_curriculum(topic, pillars)

            claims_rejected += cyc_rej
            book.meta["total_study_cycles"] = cycle_num
            book.meta["total_experiments"] = int(book.meta.get("total_experiments", 0)) + (1 if cycle_had_experiment_ok else 0)
            book.meta["total_rejected_claims"] = int(book.meta.get("total_rejected_claims", 0)) + cyc_rej
            book.record_visited(sorted(raw_urls), cycle_queries)
            book.save()

            dt_cyc = time.perf_counter() - t_cyc0
            m_now = get_mac_mem_info()
            journal.write(
                f"  📚 Ciclo #{cycle_num} concluído em {dt_cyc:.1f}s | +{cyc_added} fatos · {cyc_rev} revisões · "
                f"{cyc_rej} rejeitados · +{cyc_new_q} curiosidades | Total no Livro: {len(book.facts)} fatos | "
                f"Mac RAM livre: {m_now.free_pct}%\n"
            )

            if not stop_requested and cooldown_s > 0:
                if (max_cycles == 0 or cycles_done < max_cycles) and (deadline is None or time.perf_counter() + cooldown_s < deadline):
                    time.sleep(cooldown_s)

        dt_tot = time.perf_counter() - t_session0
        journal.write(
            "\n================================================================================\n"
            f"  🎓 SESSÃO HYPERSCHOLAR-M1 v2 ENCERRADA ({dt_tot / 60.0:.1f} min · {cycles_done} ciclos)\n"
            f"  Novos fatos: +{facts_added} | Revisados: {facts_revised} | Rejeitados: {claims_rejected} | Experimentos: {exps_run}\n"
            f"  Livro atualizado em: {book.md_path}\n"
            "================================================================================\n"
        )
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if caff is not None:
            try:
                caff.terminate()
            except Exception:
                pass
        if owns_kernel:
            kernel.close()
        if owns_engine:
            eng.close()
        journal.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="hyper-neutrino-study",
        description="HyperScholar-M1 v2 · Curriculum-Driven Autonomous Overnight Study Engine",
    )
    ap.add_argument("topic", help="Assunto que a IA vai estudar autonomamente")
    ap.add_argument("--hours", type=float, default=0.0, help="Horas de estudo overnight (ex.: 8.0; 0 = até Ctrl+C)")
    ap.add_argument("--cycles", type=int, default=0, help="Número máximo de ciclos (0 = ilimitado)")
    ap.add_argument("--cooldown", type=float, default=3.0, help="Pausa térmica em segundos entre ciclos (padrão: 3s)")
    ap.add_argument("--speed-mode", default="ultra", choices=["ultra", "balanced", "lossless"])
    ap.add_argument("--effort", default="low", choices=["none", "minimal", "low", "medium", "high"])
    ap.add_argument("--max-tokens", type=int, default=1800, help="Orçamento de tokens do Investigador por ciclo")
    ap.add_argument("--phys-ctx", default="", help="Janela KV física (ex.: 4k ou 8k)")
    ap.add_argument("--no-eagle3", action="store_true", help="Desligar EAGLE-3 para economizar ~320MB RAM")
    ap.add_argument("--clean-apps", action="store_true", help="Fechar apps/abas pesadas do Mac antes de iniciar a noite")
    ap.add_argument("--extreme", action="store_true", help="Usado com --clean-apps para fechar também IDEs")
    ap.add_argument("--hide-thinking", action="store_true", help="Ocultar cadeia de pensamentos ao vivo")
    ap.add_argument("--book-dir", default="", help="Diretório customizado para o Livro de Fatos")
    args = ap.parse_args()

    return run_study_session(
        topic=args.topic,
        hours=args.hours,
        max_cycles=args.cycles,
        cooldown_s=args.cooldown,
        speed_mode=args.speed_mode,
        effort=args.effort,
        max_tokens_research=args.max_tokens,
        no_eagle3=args.no_eagle3,
        phys_ctx=args.phys_ctx,
        clean_apps=args.clean_apps,
        extreme_clean=args.extreme,
        book_dir=Path(args.book_dir) if args.book_dir else None,
        show_thinking=not args.hide_thinking,
    )


if __name__ == "__main__":
    raise SystemExit(main())
