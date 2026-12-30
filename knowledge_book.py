#!/usr/bin/env python3
"""Knowledge Book v2 ("Livro de Fatos Estudados") for HyperNeutrino-M1 & HyperScholar-M1 v2.

Provides persistent, non-parametric continual learning across conversations without fine-tuning:
- Stores ONLY critic-validated facts, operational rules, trigger cues & verified Python experiments.
- Precision Hybrid Retriever (< 1 ms): combines BM25+ (with boilerplate stopword shielding &
  minimum-2-term cross-topic noise guard) + exact multi-word domain trigger cue matching.
- Multi-signal semantic deduplication (Jaccard + Token Containment + Character-3gram Dice) +
  belief revision (`supersedes` changelog) + URL normalization.
- Stores persistent Curriculum Blueprints per topic (8-10 orthogonal pillars) to eliminate
  rabbit-hole fixation during overnight study.
- Provides `compact_book()` to prune meta-absence noise and merge near-duplicates.
- Renders a rich, human-readable Markdown textbook (`LIVRO_DE_FATOS.md` + `topics/<slug>.md`).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DEFAULT_BOOK_DIR = Path(__file__).resolve().parent / "knowledge_book"

_STOPWORDS = frozenset({
    # English function words & meta-query boilerplate
    "the", "of", "and", "to", "in", "is", "it", "for", "on", "with", "as", "at", "by", "this", "that",
    "from", "be", "are", "was", "were", "have", "has", "not", "but", "or", "if", "an", "can", "will",
    "what", "did", "you", "learn", "learned", "about", "explain", "tell", "book", "facts", "question",
    # Portuguese function words & question/exam boilerplate (prevents cross-topic false recall!)
    "de", "da", "do", "dos", "das", "que", "em", "para", "com", "um", "uma", "uns", "umas", "por",
    "os", "as", "na", "no", "nos", "nas", "se", "ao", "aos", "ou", "mais", "como", "mas", "foi",
    "ser", "sao", "esta", "estao", "isso", "isto", "este", "esse", "essa", "sobre", "sem", "ate",
    "entre", "qual", "quais", "quando", "onde", "porque", "muito", "pode", "podem", "tem", "ter",
    "voce", "seu", "sua", "seus", "suas", "meu", "minha", "me", "te", "diga", "fale", "explique",
    "resuma", "conte", "livro", "fatos", "estudados", "aprendeu", "estudou", "sabe", "pela", "pelo",
    "pelas", "pelos", "numa", "num", "nas", "nos", "nao", "sim", "nem", "ainda", "tambem", "apenas",
    "apenas", "somente", "partir", "ambas", "ambos", "todas", "todos", "todo", "toda", "cada", "mesmo",
    "mesma", "outro", "outra", "outros", "outras", "tanto", "quanto", "assim", "entao", "pois", "logo",
    # Exam / prompt structural words that appear across ALL domains
    "questao", "questoes", "alternativa", "alternativas", "assinale", "unica", "correta", "correto",
    "corretamente", "corretas", "corretos", "incorreta", "errada", "verdadeira", "verdadeiras",
    "verdadeiro", "falsa", "falso", "frase", "frases", "texto", "trecho", "abaixo", "acima",
    "seguinte", "seguintes", "considere", "analise", "compare", "resolva", "termine", "resposta",
    "linha", "formato", "exata", "exato", "estritamente", "rigorosamente", "obrigatoriamente",
    "segundo", "norma", "sistema", "casos", "caso", "forma", "sentido", "valor", "relacao",
    "periodo", "enunciado", "enunciados", "afirmacao", "proposicao", "proposicoes", "conclusao",
    "conclui", "garantida", "necessariamente", "apenas", "duas", "dois", "tres", "quatro", "cinco",
    "primeira", "segunda", "terceira", "exemplo", "portugues", "brasileiro", "pt", "br", "lingua",
})

# Meta-absence phrases that must NEVER be kept as domain facts
_META_ABSENCE_PATTERNS = (
    "retornou vazio",
    "retornou []",
    "val: []",
    "nao verificado",
    "nao encontrado",
    "nao encontrada",
    "corpus anotado de conectivos",
    "e inexistente",
    "nao ha dataset",
    "nao existe dataset",
    "nao existe corpus",
    "nao fornece tamanho",
    "nao ha evidencia bruta",
    "busca web",
    "ausencia de resultados",
)


def _fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()


def _tokenize_terms(text: str) -> List[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    folded = _fold(spaced)
    raw = re.findall(r"[a-z0-9]{2,}", folded)
    return [t for t in raw if t not in _STOPWORDS and len(t) >= 2]


def _char_trigrams(text: str) -> Set[str]:
    s = re.sub(r"\s+", " ", _fold(text)).strip()
    if len(s) < 3:
        return {s} if s else set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def _dice_sim(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return (2.0 * len(a & b)) / float(len(a) + len(b))


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", _fold(text)).strip("_")
    return (s[:48] or "geral")


def _norm_url(url: str) -> str:
    u = str(url or "").strip().rstrip(".,;)>]")
    u = re.sub(r"^http://(arxiv\.org|doi\.org|en\.wikipedia\.org|pt\.wikipedia\.org)", r"https://\1", u, flags=re.IGNORECASE)
    return u.rstrip("/")


def is_meta_absence_text(title: str, claim: str) -> bool:
    blob = _fold(f"{title} {claim}")
    return any(pat in blob for pat in _META_ABSENCE_PATTERNS)


@dataclass
class BookFact:
    id: str
    topic: str
    title: str
    claim: str
    explanation: str
    evidence_type: str = "multi_source"  # "multi_source" | "peer_reviewed" | "experiment_verified"
    confidence: float = 0.85
    sources: List[Dict[str, str]] = field(default_factory=list)
    experiment_code: str = ""
    experiment_result: str = ""
    critique: str = ""
    tags: List[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    revision: int = 1
    supersedes: List[str] = field(default_factory=list)
    # v2 operational continual-learning fields (backward-compatible defaults!)
    operational_rule: str = ""
    triggers: List[str] = field(default_factory=list)
    pillar: str = ""

    def searchable_text(self) -> str:
        src_t = " ".join(s.get("title", "") for s in self.sources)
        return (
            f"{self.topic} {self.pillar} {self.title} {self.operational_rule} "
            f"{self.claim} {self.explanation} {' '.join(self.tags)} {' '.join(self.triggers)} {src_t}"
        )

    def to_compact_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "topic": self.topic,
            "pillar": self.pillar,
            "title": self.title,
            "operational_rule": self.operational_rule[:320],
            "claim": self.claim[:260],
            "explanation": self.explanation[:300],
            "triggers": self.triggers[:6],
            "evidence": self.evidence_type,
            "conf": round(self.confidence, 2),
            "sources": [{"title": s.get("title", "")[:70], "url": s.get("url", "")[:110]} for s in self.sources[:3]],
            "exp_ok": bool(self.experiment_result),
            "updated": self.updated_at[:10],
        }


@dataclass
class OpenQuestion:
    topic: str
    question: str
    reason: str = ""
    priority: float = 1.0
    status: str = "open"  # "open" | "investigating" | "resolved" | "abandoned"
    created_at: str = ""
    attempts: int = 0
    pillar: str = ""


@dataclass
class RefutedMyth:
    topic: str
    claim: str
    why_refuted: str
    sources: List[Dict[str, str]] = field(default_factory=list)
    created_at: str = ""


class KnowledgeBook:
    """Persistent, atomic, hybrid BM25+ & trigger-indexed Knowledge Book ("Livro de Fatos Estudados")."""

    def __init__(self, book_dir: Optional[Path] = None):
        self.book_dir = Path(book_dir) if book_dir else DEFAULT_BOOK_DIR
        self.book_dir.mkdir(parents=True, exist_ok=True)
        (self.book_dir / "topics").mkdir(parents=True, exist_ok=True)
        self.json_path = self.book_dir / "book.json"
        self.md_path = self.book_dir / "LIVRO_DE_FATOS.md"
        self.facts: List[BookFact] = []
        self.open_questions: List[OpenQuestion] = []
        self.refuted: List[RefutedMyth] = []
        self.meta: Dict[str, Any] = {
            "version": 2,
            "total_study_cycles": 0,
            "total_experiments": 0,
            "total_rejected_claims": 0,
            "visited_urls": [],
            "visited_queries": [],
            "curricula": {},
            "last_updated": "",
        }
        self._load_error = False
        self._load()

    def _load(self) -> None:
        if not self.json_path.exists():
            return
        try:
            data = json.loads(self.json_path.read_text(encoding="utf-8"))
            self.meta.update(data.get("meta") or {})
            if not isinstance(self.meta.get("curricula"), dict):
                self.meta["curricula"] = {}
            valid_f_keys = set(BookFact.__dataclass_fields__.keys())
            valid_q_keys = set(OpenQuestion.__dataclass_fields__.keys())
            valid_r_keys = set(RefutedMyth.__dataclass_fields__.keys())
            self.facts = []
            for f in (data.get("facts") or []):
                if isinstance(f, dict):
                    try:
                        self.facts.append(BookFact(**{k: v for k, v in f.items() if k in valid_f_keys}))
                    except Exception:
                        continue
            self.open_questions = []
            for q in (data.get("open_questions") or []):
                if isinstance(q, dict):
                    try:
                        self.open_questions.append(OpenQuestion(**{k: v for k, v in q.items() if k in valid_q_keys}))
                    except Exception:
                        continue
            self.refuted = []
            for r in (data.get("refuted") or []):
                if isinstance(r, dict):
                    try:
                        self.refuted.append(RefutedMyth(**{k: v for k, v in r.items() if k in valid_r_keys}))
                    except Exception:
                        continue
        except Exception as exc:
            self._load_error = True
            # Back up unreadable book.json so a subsequent save() NEVER silently destroys hours of study!
            try:
                bak = self.json_path.with_name(f"book.json.corrupt.{int(time.time())}")
                bak.write_bytes(self.json_path.read_bytes())
                import sys as _sys
                _sys.stderr.write(f"[KnowledgeBook] WARNING: failed to load {self.json_path} ({exc}); backed up to {bak}\n")
            except Exception:
                pass

    def save(self) -> None:
        import fcntl
        lock_path = self.book_dir / ".book.lock"
        with open(lock_path, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                self.meta["version"] = 2
                self.meta["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
                payload = {
                    "meta": self.meta,
                    "facts": [asdict(f) for f in self.facts],
                    "open_questions": [asdict(q) for q in self.open_questions],
                    "refuted": [asdict(r) for r in self.refuted],
                }
                tmp = self.json_path.with_name(f".book.{os.getpid()}.{int(time.time()*1e6)}.tmp")
                tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
                tmp.replace(self.json_path)
                self._render_markdown()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _jaccard_overlap(self, text_a: str, text_b: str) -> float:
        sa = set(_tokenize_terms(text_a))
        sb = set(_tokenize_terms(text_b))
        if not sa or not sb:
            return 0.0
        return len(sa & sb) / float(len(sa | sb))

    def _containment_overlap(self, text_a: str, text_b: str) -> Tuple[float, int]:
        sa = set(_tokenize_terms(text_a))
        sb = set(_tokenize_terms(text_b))
        m = min(len(sa), len(sb))
        if m == 0:
            return 0.0, 0
        return len(sa & sb) / float(m), m

    def _is_duplicate_fact(self, cand_title: str, cand_claim: str, existing: BookFact) -> Tuple[bool, float]:
        t_jac = self._jaccard_overlap(cand_title, existing.title)
        t_dice = _dice_sim(_char_trigrams(cand_title), _char_trigrams(existing.title))
        full_a = f"{cand_title} {cand_claim}"
        full_b = f"{existing.title} {existing.claim}"
        f_jac = self._jaccard_overlap(full_a, full_b)
        f_cont, min_sz = self._containment_overlap(full_a, full_b)
        score = max(f_jac, t_jac * 0.90, t_dice * 0.85, (f_cont * 0.82 if min_sz >= 3 else 0.0))
        is_dup = (t_jac >= 0.65) or (t_dice >= 0.72) or (f_jac >= 0.45) or (min_sz >= 3 and f_cont >= 0.68)
        return is_dup, score

    def _clean_sources(self, sources: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
        clean: List[Dict[str, str]] = []
        seen: Set[str] = set()
        for s in (sources or []):
            if not isinstance(s, dict):
                continue
            u = _norm_url(str(s.get("url") or ""))
            t = str(s.get("title") or u or "Fonte").strip()[:120]
            key = u.lower() if u else t.lower()
            if key and key not in seen:
                seen.add(key)
                clean.append({"title": t, "url": u, "date": str(s.get("date") or "")[:24]})
        return clean

    def add_or_revise_fact(
        self,
        topic: str,
        title: str,
        claim: str,
        explanation: str,
        evidence_type: str = "multi_source",
        confidence: float = 0.85,
        sources: Optional[List[Dict[str, str]]] = None,
        experiment_code: str = "",
        experiment_result: str = "",
        critique: str = "",
        tags: Optional[List[str]] = None,
        operational_rule: str = "",
        triggers: Optional[List[str]] = None,
        pillar: str = "",
    ) -> Tuple[str, BookFact]:
        """Insert a critic-validated fact or revise an existing closely matching fact (belief revision)."""
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        clean_sources = self._clean_sources(sources)
        clean_tags = sorted(set(_fold(t).strip() for t in (tags or []) if str(t).strip()))[:10]
        clean_triggers: List[str] = []
        seen_tr: Set[str] = set()
        for tr in (triggers or []):
            ts = " ".join(str(tr or "").strip().split())
            tf = _fold(ts)
            if len(tf) >= 3 and tf not in _STOPWORDS and tf not in seen_tr:
                seen_tr.add(tf)
                clean_triggers.append(ts[:60])
        clean_triggers = clean_triggers[:10]

        best_idx = -1
        best_score = 0.0
        for idx, existing in enumerate(self.facts):
            if _fold(existing.topic) != _fold(topic):
                continue
            is_dup, sc = self._is_duplicate_fact(title, claim, existing)
            if is_dup and sc > best_score:
                best_score = sc
                best_idx = idx

        if best_idx >= 0:
            ex = self.facts[best_idx]
            ex.supersedes.append(f"rev{ex.revision}: {ex.claim[:160]}")
            ex.supersedes = ex.supersedes[-5:]
            ex.title = title.strip()[:140] or ex.title
            ex.claim = claim.strip()
            if len(explanation.strip()) >= len(ex.explanation) * 0.7:
                ex.explanation = explanation.strip()
            if operational_rule.strip() and len(operational_rule.strip()) >= len(ex.operational_rule) * 0.6:
                ex.operational_rule = operational_rule.strip()[:420]
            if pillar.strip() and not ex.pillar:
                ex.pillar = pillar.strip()[:90]
            ex.evidence_type = evidence_type or ex.evidence_type
            ex.confidence = max(ex.confidence, min(0.99, float(confidence)))
            ex.sources = self._clean_sources(ex.sources + clean_sources)
            if experiment_code:
                ex.experiment_code = experiment_code.strip()
            if experiment_result:
                ex.experiment_result = experiment_result.strip()
            if critique:
                ex.critique = critique.strip()
            ex.tags = sorted(set(ex.tags) | set(clean_tags))[:12]
            merged_tr = list(ex.triggers)
            ex_tr_f = {_fold(x) for x in merged_tr}
            for tr in clean_triggers:
                if _fold(tr) not in ex_tr_f:
                    merged_tr.append(tr)
                    ex_tr_f.add(_fold(tr))
            ex.triggers = merged_tr[:12]
            ex.revision += 1
            ex.updated_at = now_s
            self.save()
            return "revised", ex

        fid = "F-" + hashlib.sha1(f"{topic}|{title}|{now_s}|{len(self.facts)}".encode("utf-8")).hexdigest()[:8].upper()
        fact = BookFact(
            id=fid,
            topic=topic.strip(),
            title=title.strip()[:140],
            claim=claim.strip(),
            explanation=explanation.strip(),
            evidence_type=evidence_type,
            confidence=max(0.5, min(0.99, float(confidence))),
            sources=clean_sources,
            experiment_code=experiment_code.strip(),
            experiment_result=experiment_result.strip(),
            critique=critique.strip(),
            tags=clean_tags,
            created_at=now_s,
            updated_at=now_s,
            revision=1,
            operational_rule=operational_rule.strip()[:420],
            triggers=clean_triggers,
            pillar=pillar.strip()[:90],
        )
        self.facts.append(fact)
        self.save()
        return "added", fact

    def compact_book(self, topic: Optional[str] = None) -> Dict[str, int]:
        """Remove meta-absence noise facts and merge near-duplicate entries cleanly."""
        removed_meta = 0
        merged_dups = 0
        kept: List[BookFact] = []
        for f in self.facts:
            if topic and _fold(f.topic) != _fold(topic):
                kept.append(f)
                continue
            if is_meta_absence_text(f.title, f.claim):
                removed_meta += 1
                continue
            merged = False
            for ex in kept:
                if _fold(ex.topic) != _fold(f.topic):
                    continue
                is_dup, _ = self._is_duplicate_fact(f.title, f.claim, ex)
                if is_dup:
                    ex.sources = self._clean_sources(ex.sources + f.sources)
                    if len(f.operational_rule) > len(ex.operational_rule):
                        ex.operational_rule = f.operational_rule
                    if len(f.explanation) > len(ex.explanation):
                        ex.explanation = f.explanation
                    ex.confidence = max(ex.confidence, f.confidence)
                    ex.tags = sorted(set(ex.tags) | set(f.tags))[:12]
                    ex_tr = {_fold(x) for x in ex.triggers}
                    for tr in f.triggers:
                        if _fold(tr) not in ex_tr:
                            ex.triggers.append(tr)
                            ex_tr.add(_fold(tr))
                    ex.triggers = ex.triggers[:12]
                    if f.experiment_result and not ex.experiment_result:
                        ex.experiment_code = f.experiment_code
                        ex.experiment_result = f.experiment_result
                    ex.revision += 1
                    merged_dups += 1
                    merged = True
                    break
            if not merged:
                f.sources = self._clean_sources(f.sources)
                kept.append(f)
        self.facts = kept
        # Also clean meta-absence myths
        self.refuted = [r for r in self.refuted if "evidencias brutas" not in _fold(r.claim)]
        self.save()
        return {"removed_meta": removed_meta, "merged_dups": merged_dups, "remaining_facts": len(self.facts)}

    def remove_topic(self, topic_substr: str) -> int:
        """Delete all facts/questions/refuted/curriculum matching a topic substring (for clean re-study)."""
        needle = _fold(topic_substr)
        before = len(self.facts)
        self.facts = [f for f in self.facts if needle not in _fold(f.topic)]
        self.open_questions = [q for q in self.open_questions if needle not in _fold(q.topic)]
        self.refuted = [r for r in self.refuted if needle not in _fold(r.topic)]
        cur = self.meta.get("curricula") or {}
        for k in list(cur.keys()):
            if needle in _fold(k):
                del cur[k]
        self.meta["curricula"] = cur
        self.save()
        return before - len(self.facts)

    def add_refuted(self, topic: str, claim: str, why_refuted: str, sources: Optional[List[Dict[str, str]]] = None) -> None:
        if "evidencias brutas" in _fold(claim) or "busca web" in _fold(claim):
            return
        for r in self.refuted:
            if _fold(r.topic) == _fold(topic) and self._jaccard_overlap(r.claim, claim) >= 0.55:
                return
        self.refuted.append(
            RefutedMyth(
                topic=topic.strip(),
                claim=claim.strip()[:300],
                why_refuted=why_refuted.strip()[:500],
                sources=self._clean_sources(sources)[:3],
                created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            )
        )
        self.save()

    def push_open_questions(self, topic: str, questions: List[Tuple[str, str, float]], pillar: str = "") -> int:
        added = 0
        now_s = time.strftime("%Y-%m-%d %H:%M:%S")
        for q_text, reason, prio in questions:
            qt = str(q_text or "").strip()
            if len(qt) < 12:
                continue
            # Reject bibliographic/URL-hunt meta-questions that create rabbit holes
            qf = _fold(qt)
            if any(bad in qf for bad in ("qual url", "existe doi", "url literal", "tamanho exato do brwac", "lista de idiomas do")):
                continue
            dup = any(
                _fold(existing.topic) == _fold(topic) and self._jaccard_overlap(existing.question, qt) >= 0.55
                for existing in self.open_questions
            )
            if dup:
                continue
            self.open_questions.append(
                OpenQuestion(
                    topic=topic.strip(),
                    question=qt[:260],
                    reason=str(reason or "")[:180],
                    priority=float(prio),
                    status="open",
                    created_at=now_s,
                    attempts=0,
                    pillar=pillar[:90],
                )
            )
            added += 1
        if added:
            self.save()
        return added

    def pop_next_question(
        self,
        topic: str,
        pillar: str = "",
        cooldown_terms: Optional[Set[str]] = None,
    ) -> Optional[OpenQuestion]:
        cands = [q for q in self.open_questions if _fold(q.topic) == _fold(topic) and q.status == "open" and q.attempts < 2]
        if not cands:
            return None
        cd = cooldown_terms or set()
        pil_terms = set(_tokenize_terms(pillar)) if pillar else set()

        def _q_rank(q: OpenQuestion) -> Tuple[int, float, int]:
            qt = set(_tokenize_terms(q.question))
            cd_hits = len(qt & cd)
            pil_match = 1 if (pillar and (_fold(q.pillar) == _fold(pillar) or len(qt & pil_terms) >= 1)) else 0
            # Strongly prefer pillar-aligned questions with ZERO cooldown terms!
            return (cd_hits, -float(pil_match) * 2.0 - q.priority, q.attempts)

        cands.sort(key=_q_rank)
        best = cands[0]
        # If pillar is specified and the best open question doesn't match pillar or hits cooldown, skip it!
        if pillar:
            bt = set(_tokenize_terms(best.question))
            if (bt & cd) or (best.pillar and _fold(best.pillar) != _fold(pillar) and not (bt & pil_terms)):
                return None
        return best

    def mark_question(self, topic: str, question: str, status: str) -> None:
        for q in self.open_questions:
            if _fold(q.topic) == _fold(topic) and q.question == question:
                q.status = status
                q.attempts += 1
                self.save()
                return

    def record_visited(self, urls: List[str], queries: List[str]) -> None:
        vu = list(self.meta.get("visited_urls") or [])
        vq = list(self.meta.get("visited_queries") or [])
        s_u, s_q = set(vu), set(vq)
        for u in urls:
            nu = _norm_url(u)
            if nu and nu not in s_u:
                vu.append(nu)
                s_u.add(nu)
        for q in queries:
            qn = " ".join(str(q or "").strip().lower().split())
            if qn and qn not in s_q:
                vq.append(qn)
                s_q.add(qn)
        self.meta["visited_urls"] = vu[-400:]
        self.meta["visited_queries"] = vq[-400:]

    def get_curriculum(self, topic: str) -> List[Dict[str, Any]]:
        cur = self.meta.get("curricula") or {}
        for k, v in cur.items():
            if _fold(k) == _fold(topic) and isinstance(v, list):
                return v
        return []

    def set_curriculum(self, topic: str, pillars: List[Dict[str, Any]]) -> None:
        cur = dict(self.meta.get("curricula") or {})
        target_fold = _fold(topic)
        for old_k in [k for k in cur.keys() if _fold(k) == target_fold]:
            cur.pop(old_k, None)
        cur[topic.strip()] = pillars
        self.meta["curricula"] = cur
        self.save()

    def topics_summary(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for f in self.facts:
            d = out.setdefault(f.topic, {"facts": 0, "experiments": 0, "open_questions": 0, "refuted": 0, "rules": 0})
            d["facts"] += 1
            if f.experiment_result:
                d["experiments"] += 1
            if f.operational_rule:
                d["rules"] += 1
        for q in self.open_questions:
            d = out.setdefault(q.topic, {"facts": 0, "experiments": 0, "open_questions": 0, "refuted": 0, "rules": 0})
            if q.status == "open":
                d["open_questions"] += 1
        for r in self.refuted:
            d = out.setdefault(r.topic, {"facts": 0, "experiments": 0, "open_questions": 0, "refuted": 0, "rules": 0})
            d["refuted"] += 1
        return out

    def search(
        self,
        query: str,
        top_k: int = 4,
        topic: Optional[str] = None,
        min_score: float = 1.65,
        require_precision: bool = True,
    ) -> List[Tuple[float, BookFact]]:
        """Precision Hybrid Retriever (< 1 ms): BM25+ + domain trigger phrase matching + cross-topic noise shield."""
        pool = [f for f in self.facts if (not topic or _fold(f.topic) == _fold(topic))]
        if not pool:
            return []
        q_fold = _fold(query)
        q_terms = _tokenize_terms(query)
        if top_k <= 0:
            return []
        if not q_terms and not q_fold.strip():
            return [(f.confidence, f) for f in pool[-int(top_k):]]

        docs = [_tokenize_terms(f.searchable_text()) for f in pool]
        title_sets = [set(_tokenize_terms(f"{f.pillar} {f.title} {f.operational_rule} {' '.join(f.tags)}")) for f in pool]
        n_docs = len(docs)
        df: Dict[str, int] = {}
        for dt in docs:
            for t in set(dt):
                df[t] = df.get(t, 0) + 1
        avg_dl = sum(len(d) for d in docs) / max(1, n_docs)

        k1, b, delta = 1.5, 0.75, 0.20
        idf_floor = 0.65 if n_docs <= 8 else 0.30
        scored: List[Tuple[float, BookFact]] = []
        q_set = set(q_terms)

        for f, dt, t_set in zip(pool, docs, title_sets):
            # 1. Precision domain trigger cue matching (handles multi-word phrases & morphological patterns!)
            trig_hits = 0
            trig_score = 0.0
            for tr in f.triggers:
                tf_raw = _fold(tr).strip()
                if len(tf_raw) < 3 or tf_raw in _STOPWORDS:
                    continue
                # Prefix trigger like "hiper-", "sub-", "co-" matches as word start!
                if tf_raw.endswith("-") and len(tf_raw) >= 3:
                    stem = re.escape(tf_raw[:-1])
                    if re.search(rf"\b{stem}", q_fold):
                        trig_hits += 1
                        trig_score += 2.6
                elif " " in tf_raw or "-" in tf_raw:
                    # Multi-word or hyphenated phrase cue (very high precision!)
                    if re.search(rf"(?<![a-z0-9]){re.escape(tf_raw)}(?![a-z0-9])", q_fold):
                        trig_hits += 1
                        trig_score += 3.4
                else:
                    if re.search(rf"\b{re.escape(tf_raw)}\b", q_fold):
                        trig_hits += 1
                        trig_score += 2.1

            # 2. BM25+ lexical matching over domain terms
            tf = collections.Counter(dt)
            dl = len(dt)
            bm_sc = 0.0
            matched = 0
            title_hits = 0
            for qt in q_set:
                freq = tf.get(qt, 0)
                if freq > 0:
                    matched += 1
                    raw_idf = math.log((n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0)
                    idf = max(raw_idf, idf_floor)
                    bm_sc += idf * (((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(1.0, avg_dl)))) + delta)
                    if qt in t_set:
                        title_hits += 1

            # Cross-topic noise shield: require >= 1 exact trigger cue OR >= 2 distinct domain terms
            # (or 1 exact term when the user query itself is a 1-2 word lookup like `book search CHSH`)
            if require_precision:
                if trig_hits == 0 and matched < (1 if len(q_set) <= 2 else 2):
                    continue
                if trig_hits == 0 and title_hits == 0 and len(q_set) >= 6 and matched < 3:
                    continue

            if matched > 0 or trig_hits > 0:
                cov = matched / max(1, min(len(q_set), 10))
                title_boost = 1.0 + 0.30 * (title_hits / max(1, min(len(q_set), 6)))
                rule_bonus = 1.15 if f.operational_rule else 1.0
                final_sc = (bm_sc * (0.60 + 0.65 * cov) * title_boost + trig_score) * rule_bonus * (0.80 + 0.20 * f.confidence)
                if final_sc >= min_score:
                    scored.append((final_sc, f))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[: max(1, int(top_k))]

    def format_recall_with_count(self, query: str, top_k: int = 3, max_chars: int = 1650) -> Tuple[int, str]:
        """Build a surgical, zero-bloat verified operational memory block (~200-360 tok) + matched count."""
        if not self.facts:
            return 0, ""
        hits = self.search(query, top_k=top_k, min_score=2.15, require_precision=True)
        if not hits:
            return 0, ""
        lines = ["[MEMÓRIA VERIFICADA — LIVRO DE FATOS ESTUDADOS (HyperScholar-M1)]"]
        used = 0
        for _sc, f in hits:
            src_str = "; ".join(
                f"{s['title']} ({s['url']})" if s.get("url") else s.get("title", "")
                for s in f.sources[:1]
            )
            exp_note = f" | Exp: {f.experiment_result[:95]}" if f.experiment_result else ""
            if f.operational_rule:
                body = f"REGRA: {f.operational_rule[:300]} | Síntese: {f.claim[:160]}"
            else:
                body = f"{f.claim[:210]} {f.explanation[:140]}"
            entry = f"- [{f.id} · {f.title} · conf={f.confidence:.2f}] {body}{exp_note}"
            if src_str:
                entry += f" | Fonte: {src_str}"
            if sum(len(x) for x in lines) + len(entry) > max_chars:
                break
            lines.append(entry)
            used += 1
        if used == 0:
            return 0, ""
        return used, "\n".join(lines)

    def format_recall_context(self, query: str, top_k: int = 3, max_chars: int = 1650) -> str:
        _, text = self.format_recall_with_count(query, top_k=top_k, max_chars=max_chars)
        return text

    def _render_markdown(self) -> None:
        """Write clean, human-readable textbook (`LIVRO_DE_FATOS.md` + per-topic files in `topics/`)."""
        by_topic: Dict[str, List[BookFact]] = collections.defaultdict(list)
        for f in self.facts:
            by_topic[f.topic].append(f)

        ref_by_topic: Dict[str, List[RefutedMyth]] = collections.defaultdict(list)
        for r in self.refuted:
            ref_by_topic[r.topic].append(r)

        oq_by_topic: Dict[str, List[OpenQuestion]] = collections.defaultdict(list)
        for q in self.open_questions:
            if q.status == "open":
                oq_by_topic[q.topic].append(q)

        all_topics = sorted(set(by_topic.keys()) | set(ref_by_topic.keys()) | set(oq_by_topic.keys()))

        lines = [
            "# Livro de Fatos Estudados — HyperScholar-M1 v2",
            "",
            f"- **Última atualização:** {self.meta.get('last_updated', '-')}",
            f"- **Fatos verificados:** `{len(self.facts)}` · **Com regra operacional:** `{sum(1 for f in self.facts if f.operational_rule)}` · **Mitos refutados:** `{len(self.refuted)}` · **Perguntas abertas:** `{sum(1 for q in self.open_questions if q.status == 'open')}`",
            f"- **Ciclos de estudo autônomo:** `{self.meta.get('total_study_cycles', 0)}` · **Experimentos executados:** `{self.meta.get('total_experiments', 0)}` · **Alegações rejeitadas pelo Crítico:** `{self.meta.get('total_rejected_claims', 0)}`",
            "",
            "---",
            "",
        ]

        for topic in all_topics:
            t_lines = [f"## {topic}", ""]
            cur = self.get_curriculum(topic)
            if cur:
                t_lines.append("### Mapa Curricular Autônomo (Pilares)")
                t_lines.append("")
                for idx, p in enumerate(cur, 1):
                    cs = int(p.get("cycles_spent", 0))
                    st = "✅" if cs > 0 else "⏳"
                    t_lines.append(f"- {st} **Pilar {idx} — {p.get('name', '?')}** (`{cs}` ciclo(s)) · *{p.get('focus', '')[:120]}*")
                t_lines.append("")

            t_facts = by_topic.get(topic, [])
            if t_facts:
                t_lines.append("### Regras Operacionais & Fatos Validados")
                t_lines.append("")
                for f in t_facts:
                    pil_tag = f" · `{f.pillar}`" if f.pillar else ""
                    badge = f"`{f.id}`{pil_tag} · `{f.evidence_type}` · confiança `{f.confidence:.2f}` · rev `{f.revision}`"
                    t_lines.append(f"#### {f.title}")
                    t_lines.append(f"*{badge} · atualizado em {f.updated_at}*")
                    t_lines.append("")
                    if f.operational_rule:
                        t_lines.append(f"> **Regra operacional:** {f.operational_rule}")
                        t_lines.append("")
                    t_lines.append(f"**Síntese validada:** {f.claim}")
                    t_lines.append("")
                    if f.explanation:
                        t_lines.append(f.explanation)
                        t_lines.append("")
                    if f.triggers:
                        t_lines.append(f"**Gatilhos de ativação:** " + ", ".join(f"`{tr}`" for tr in f.triggers))
                        t_lines.append("")
                    if f.experiment_code or f.experiment_result:
                        t_lines.append("**Experimento computacional verificado (`HyperCog-M1`):**")
                        if f.experiment_code:
                            t_lines.append("```python")
                            t_lines.append(f.experiment_code)
                            t_lines.append("```")
                        if f.experiment_result:
                            t_lines.append(f"> Resultado: `{f.experiment_result}`")
                        t_lines.append("")
                    if f.critique:
                        t_lines.append(f"**Auditoria do Crítico Cético:** {f.critique}")
                        t_lines.append("")
                    if f.sources:
                        t_lines.append("**Fontes citadas:**")
                        for s in f.sources:
                            if s.get("url"):
                                t_lines.append(f"- [{s['title']}]({s['url']})" + (f" ({s['date']})" if s.get("date") else ""))
                            else:
                                t_lines.append(f"- {s['title']}")
                        t_lines.append("")
                    if f.supersedes:
                        t_lines.append(f"*Revisões anteriores substituídas:* {' | '.join(f.supersedes)}")
                        t_lines.append("")

            t_ref = ref_by_topic.get(topic, [])
            if t_ref:
                t_lines.append("### Mitos, Armadilhas & Erros Refutados")
                t_lines.append("")
                for r in t_ref:
                    t_lines.append(f"- ❌ **{r.claim}** — *Por que foi refutado:* {r.why_refuted}")
                t_lines.append("")

            t_oq = oq_by_topic.get(topic, [])
            if t_oq:
                t_lines.append("### Fronteira de Curiosidade (Próximas Perguntas Abertas)")
                t_lines.append("")
                for q in sorted(t_oq, key=lambda x: -x.priority)[:12]:
                    t_lines.append(f"- 🔍 {q.question}" + (f" *({q.reason})*" if q.reason else ""))
                t_lines.append("")

            t_lines.append("---")
            t_lines.append("")
            lines.extend(t_lines)

            chap_name = f"{_slugify(topic)}.md"
            chap_path = self.book_dir / "topics" / chap_name
            chap_tmp = chap_path.with_name(f".{chap_name}.{os.getpid()}.tmp")
            chap_tmp.write_text("\n".join([f"# {topic} — Caderno de Estudo HyperScholar-M1 v2", ""] + t_lines[2:]), encoding="utf-8")
            chap_tmp.replace(chap_path)

        # Prune stale topic markdown files left behind after remove_topic()
        valid_chaps = {f"{_slugify(t)}.md" for t in all_topics}
        for old_md in (self.book_dir / "topics").glob("*.md"):
            if old_md.name not in valid_chaps:
                try:
                    old_md.unlink()
                except OSError:
                    pass

        tmp_md = self.md_path.with_name(f".LIVRO_DE_FATOS.{os.getpid()}.tmp")
        tmp_md.write_text("\n".join(lines), encoding="utf-8")
        tmp_md.replace(self.md_path)
