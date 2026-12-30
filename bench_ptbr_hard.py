#!/usr/bin/env python3
"""Hard Uncontaminated Benchmark (FGV/ITA/OAB-Grade): Complex PT-BR Grammar, Syntax, Semantics & Formal Logic.

Strictly designed to avoid ceiling effects and measure genuine continual learning (Pre-Study vs. Post-Study):
- 20 brand-new, formally verifiable 5-choice questions (A/B/C/D/E, 20% random baseline).
- Balanced answer key: exactly 4x A, 4x B, 4x C, 4x D, 4x E.
- 10 orthogonal pillars of Brazilian Portuguese mastery:
  1. Novo Acordo Ortográfico: Hífen & Acentuação
  2. Concordância Verbal (Impessoais, Partícula SE, Casos Especiais)
  3. Emprego da Crase (Casos Extremos)
  4. Regência Verbal & Pronomes Relativos (cujo, onde, a que, de que)
  5. Colocação Pronominal (Próclise, Mesóclise, Ênclise em Locuções)
  6. Conectores Cultos & Homônimos (senão/se não, porquês, onde/aonde, conquanto/porquanto)
  7. Conjugação Verbal Culta (Subjuntivo de ver/vir/intervir/propor/manter)
  8. Lógica Proposicional & Quantificação Composta
  9. Pragmática Avançada (Verbos Factivos vs. Não-Factivos) & Anáfora (este/aquele + vírgula)
  10. Lógica Deôntica Composta
- ZERO leakage: scholar.py never sees this file or any of its items.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from hyper_neutrino.knowledge_book import KnowledgeBook, DEFAULT_BOOK_DIR


@dataclass
class HardItem:
    id: str
    pillar: str
    prompt: str
    options: Dict[str, str]
    answer: str
    rationale: str


HARD_ITEMS: List[HardItem] = [
    # --- PILAR 1: Novo Acordo Ortográfico (Hífen & Acentuação) ---
    HardItem(
        id="H01",
        pillar="1. Ortografia & Hífen",
        prompt="Assinale a ÚNICA alternativa em que TODAS as quatro palavras estão grafadas 100% corretamente segundo o Acordo Ortográfico vigente em PT-BR:",
        options={
            "A": "microondas, antissocial, autoescola, hiper-realismo",
            "B": "micro-ondas, anti-social, autoescola, hiper-realismo",
            "C": "micro-ondas, antissocial, autoescola, hiper-realismo",
            "D": "micro-ondas, antissocial, auto-escola, hiperrealismo",
            "E": "micro-ondas, antissocial, autoescola, hiperrealismo",
        },
        answer="C",
        rationale="Vogais iguais -> hífen (micro-ondas); vogal+s -> dobra ss (antissocial); vogais diferentes -> junta (autoescola); hiper+r -> hífen (hiper-realismo).",
    ),
    HardItem(
        id="H02",
        pillar="1. Ortografia & Hífen",
        prompt="Segundo as regras do hífen para os prefixos 'co-', 'sub-', 'circum-', 'pan-' e 'mal-', qual alternativa tem TODAS as palavras grafadas corretamente?",
        options={
            "A": "co-autor, sub-região, circum-navegação, mal-humorado",
            "B": "coautor, sub-região, circum-navegação, mal-humorado",
            "C": "coautor, subregião, circum-navegação, mal-humorado",
            "D": "coautor, sub-região, circunnavegação, malhumorado",
            "E": "co-herdeiro, sub-base, panamericano, mal-educado",
        },
        answer="B",
        rationale="'co-' nunca leva hífen (coautor, coerdeiro); 'sub-' antes de b/h/r leva hífen (sub-região); 'circum-' antes de m/n/vogal/h leva hífen (circum-navegação); 'mal-' antes de vogal/h/l leva hífen (mal-humorado).",
    ),
    HardItem(
        id="H03",
        pillar="1. Ortografia & Hífen",
        prompt="Assinale a ÚNICA alternativa em que TODAS as palavras obedecem rigorosamente às regras de acentuação do Acordo Ortográfico vigente:",
        options={
            "A": "herói, assembléia, feiura, pôde",
            "B": "heroi, assembleia, feiura, pôde",
            "C": "herói, assembleia, feiúra, pôde",
            "D": "herói, assembleia, feiura, pôde",
            "E": "herói, assembleia, feiura, pára (verbo parar)",
        },
        answer="D",
        rationale="Oxítonas em ói mantêm acento (herói); paroxítonas em ei/oi perderam (assembleia); i/u após ditongo em paroxítona perdeu (feiura); pôde mantém diferencial; para (verbo) perdeu.",
    ),
    # --- PILAR 2: Concordância Verbal (Impessoais, SE, Especiais) ---
    HardItem(
        id="H04",
        pillar="2. Concordância Verbal",
        prompt="Assinale a ÚNICA frase 100% correta quanto à concordância verbal em locuções e verbos impessoais na norma culta:",
        options={
            "A": "Deve haver muitas falhas no relatório, embora possam existir soluções rápidas.",
            "B": "Devem haver muitas falhas no relatório, embora possam existir soluções rápidas.",
            "C": "Deve haver muitas falhas no relatório, embora possa existir soluções rápidas.",
            "D": "Fazem três anos que houveram reformas importantes naquele setor.",
            "E": "Vão fazer cinco meses que devem existir novos critérios na avaliação.",
        },
        answer="A",
        rationale="'Haver' (= existir) é impessoal e transmite a impessoalidade ao auxiliar ('Deve haver'); 'existir' é pessoal e concorda com o sujeito ('possam existir soluções').",
    ),
    HardItem(
        id="H05",
        pillar="2. Concordância Verbal",
        prompt="Considerando a diferença entre partícula apassivadora (PA) e índice de indeterminação do sujeito (IIS), assinale a ÚNICA alternativa em que AMBAS as orações estão corretas:",
        options={
            "A": "Aluga-se salas comerciais no centro; precisa-se de engenheiros experientes.",
            "B": "Alugam-se salas comerciais no centro; precisam-se de engenheiros experientes.",
            "C": "Tratam-se de questões urgentes; vendem-se apartamentos novos.",
            "D": "Assistem-se a debates técnicos; reformam-se prédios históricos.",
            "E": "Alugam-se salas comerciais no centro; precisa-se de engenheiros experientes.",
        },
        answer="E",
        rationale="VTD + se = PA -> verbo concorda com sujeito paciente ('Alugam-se salas'); VTI + se = IIS -> singular obrigatório ('precisa-se de', 'trata-se de', 'assiste-se a').",
    ),
    HardItem(
        id="H06",
        pillar="2. Concordância Verbal",
        prompt="Assinale a ÚNICA frase que respeita ESTRITAMENTE a norma culta nos casos especiais de concordância verbal:",
        options={
            "A": "Bastam que sejam encaminhados os comprovantes originais até sexta-feira.",
            "B": "Mais de um candidato se cumprimentaram no auditório, mas basta que cheguem os laudos.",
            "C": "Mais de um diretor se agrediu mutuamente durante a assembleia extraordinária.",
            "D": "Tratam-se de erros antigos que não devem haver no novo sistema.",
            "E": "Houveram motivos técnicos que impediram que se obedecessem às normas.",
        },
        answer="B",
        rationale="'Mais de um' com reciprocidade exige plural ('se cumprimentaram'); sujeito oracional exige verbo no singular ('basta [que cheguem os laudos]').",
    ),
    # --- PILAR 3: Emprego da Crase (Casos Extremos) ---
    HardItem(
        id="H07",
        pillar="3. Crase Extrema",
        prompt="Assinale a ÚNICA frase em que TODAS as ocorrências de 'a / à / às' estão 100% corretas segundo a norma culta:",
        options={
            "A": "O curso à distância oferece bolsas a pesquisadoras dedicadas e visita à casa de Machado de Assis.",
            "B": "O curso a distância oferece bolsas à pesquisadoras dedicadas e visita à casa de Machado de Assis.",
            "C": "O curso a distância oferece bolsas a pesquisadoras dedicadas e visita a casa de Machado de Assis.",
            "D": "O curso a distância oferece bolsas a pesquisadoras dedicadas e visita à casa de Machado de Assis.",
            "E": "Após semanas no mar, os marinheiros voltaram à terra e retornaram à casa cansados.",
        },
        answer="D",
        rationale="'a distância' sem especificação -> sem crase; 'a' singular + plural 'pesquisadoras' -> sem crase; 'casa' determinada ('de Machado de Assis') -> crase obrigatória ('à casa'); 'terra' (= chão firme) e 'casa' (própria) sem determinante -> sem crase.",
    ),
    HardItem(
        id="H08",
        pillar="3. Crase Extrema",
        prompt="Assinale a ÚNICA frase em que o emprego (ou ausência) do acento grave de crase está 100% CORRETO:",
        options={
            "A": "A norma à qual fizemos alusão aplica-se àquele contrato, embora não se estenda a esta cláusula.",
            "B": "A norma a qual fizemos alusão aplica-se àquele contrato, embora não se estenda a esta cláusula.",
            "C": "A norma à qual fizemos alusão aplica-se àquele contrato, embora não se estenda à esta cláusula.",
            "D": "O parecer foi encaminhado à quem solicitou revisão, começando à vigorar hoje.",
            "E": "Ficamos frente à frente com o relator à partir das dez horas.",
        },
        answer="A",
        rationale="'alusão a' + 'a qual' = 'à qual'; 'aplicar-se a' + 'aquele' = 'àquele'; antes de 'esta', 'quem', verbo ('vigorar'/'partir') e palavras repetidas ('frente a frente'), crase é proibida.",
    ),
    # --- PILAR 4: Regência Verbal & Pronomes Relativos ---
    HardItem(
        id="H09",
        pillar="4. Regência & Relativos",
        prompt="Assinale a ÚNICA frase que obedece 100% à regência verbal culta:",
        options={
            "A": "A reforma implica em redução de custos, visa ao equilíbrio fiscal e prefere o método técnico à improvisação.",
            "B": "A reforma implica redução de custos, visa ao equilíbrio fiscal e prefere mais o método técnico do que a improvisação.",
            "C": "A reforma implica redução de custos, visa ao equilíbrio fiscal e prefere o método técnico à improvisação.",
            "D": "O comitê assistiu o debate inteiro e perdoou o fornecedor pelo atraso na entrega.",
            "E": "O projeto visa o lucro rápido, mas os analistas não obedeceram o regulamento.",
        },
        answer="C",
        rationale="'implicar' (= acarretar) é VTD (sem 'em'); 'visar' (= objetivar) é VTI ('ao'); 'preferir X a Y' (sem 'mais'/'do que'); 'assistir' (= ver) é VTI ('ao debate'); 'perdoar' a pessoa é VTI ('ao fornecedor'); 'obedecer' é VTI ('ao regulamento').",
    ),
    HardItem(
        id="H10",
        pillar="4. Regência & Relativos",
        prompt="Assinale a ÚNICA frase em que o pronome relativo e sua preposição regida estão 100% corretos segundo a norma culta:",
        options={
            "A": "O decreto a cujas as diretrizes obedecemos trata de uma situação em que todos os prazos mudaram.",
            "B": "O decreto cujas diretrizes obedecemos trata de uma situação onde todos os prazos mudaram.",
            "C": "O projeto que mais precisamos refere-se ao debate que assistimos ontem no plenário.",
            "D": "A época onde ocorreu a crise gerou normas de cujas as regras ninguém discordou.",
            "E": "O decreto a cujas diretrizes obedecemos trata de uma situação em que todos os prazos mudaram.",
        },
        answer="E",
        rationale="'obedecer a' exige 'a cujas' (e 'cujo' proíbe artigo depois!); 'situação'/'época' não são lugares físicos -> 'em que', nunca 'onde'; 'precisar de' -> 'de que'; 'assistir a' -> 'a que'.",
    ),
    # --- PILAR 5: Colocação Pronominal ---
    HardItem(
        id="H11",
        pillar="5. Colocação Pronominal",
        prompt="Assinale a ÚNICA frase que segue 100% as regras de colocação pronominal da norma culta brasileira:",
        options={
            "A": "Em tratando-se de recursos públicos, não lhe entregaremos o parecer sem auditoria, mas enviar-lhe-emos a ata amanhã.",
            "B": "Em se tratando de recursos públicos, não entregar-lhe-emos o parecer sem auditoria, mas enviar-lhe-emos a ata amanhã.",
            "C": "Em se tratando de recursos públicos, não lhe entregaremos o parecer sem auditoria, mas enviaremos-lhe a ata amanhã.",
            "D": "Em se tratando de recursos públicos, não lhe entregaremos o parecer sem auditoria, mas enviar-lhe-emos a ata amanhã.",
            "E": "Me parece que, em se tratando de recursos públicos, tudo resolverá-se com rapidez.",
        },
        answer="D",
        rationale="'Em + gerúndio' exige próclise ('Em se tratando'); palavra negativa ('não') exige próclise e proíbe mesóclise ('não lhe entregaremos'); futuro sem atrator exige mesóclise e proíbe ênclise ('enviar-lhe-emos').",
    ),
    HardItem(
        id="H12",
        pillar="5. Colocação Pronominal",
        prompt="Assinale a ÚNICA frase que VIOLA ESTRITAMENTE as regras de colocação pronominal da norma culta (construção proibida):",
        options={
            "A": "O auditor tinha-se referido ao contrato anterior durante a sessão.",
            "B": "O auditor tinha referido-se ao contrato anterior durante a sessão.",
            "C": "Não se pode negar a validade técnica do laudo apresentado.",
            "D": "Quero entregar-lhe os documentos ainda nesta tarde.",
            "E": "Tudo me parece suficientemente esclarecido no parecer final.",
        },
        answer="B",
        rationale="Ênclise ao particípio ('referido-se') é estritamente proibida na norma culta; as demais construções são todas aceitas.",
    ),
    # --- PILAR 6: Conectores Cultos & Homônimos ---
    HardItem(
        id="H13",
        pillar="6. Conectores & Homônimos",
        prompt="Assinale a ÚNICA frase em que TODOS os conectores destacados estão grafados e empregados com valor semântico rigorosamente correto:",
        options={
            "A": "À medida que a pressão aumenta, o volume diminui; conquanto o teste seja rigoroso, cumpriremos a meta, senão perderemos a certificação.",
            "B": "Na medida em que a pressão aumenta, o volume diminui; conquanto o teste seja rigoroso, cumpriremos a meta, se não perderemos a certificação.",
            "C": "À medida em que a pressão aumenta, o volume diminui; porquanto o teste seja rigoroso, cumpriremos a meta, senão perderemos a certificação.",
            "D": "À medida que a pressão aumenta, o volume diminui; porquanto o teste seja rigoroso, cumpriremos a meta, se não perderemos a certificação.",
            "E": "Na medida que a pressão aumenta, o volume diminui; posto que o teste é rigoroso, perdemos a certificação, senão que cumprimos.",
        },
        answer="A",
        rationale="'À medida que' = proporção (nunca 'à medida em que' nem 'na medida que'); 'conquanto' + subjuntivo = concessão ('porquanto' é causal); 'senão' = do contrário ('se não' = caso não).",
    ),
    HardItem(
        id="H14",
        pillar="6. Conectores & Homônimos",
        prompt="Assinale a ÚNICA frase em que os empregos de 'porquê / por que / porque / por quê' e 'onde / aonde' estão 100% CORRETOS:",
        options={
            "A": "Ignoro o por quê de não sabermos onde ela foi, mas entendo o motivo por que todos se calaram.",
            "B": "Ignoro o porquê de não sabermos onde ela foi, mas entendo o motivo porque todos se calaram.",
            "C": "Ignoro o porquê de não sabermos aonde ela foi, mas entendo o motivo por que todos se calaram.",
            "D": "Ignoro o porque de não sabermos aonde ela mora, mas ninguém explicou o motivo porquê.",
            "E": "Não sei porquê todos saíram sem dizer onde iriam depois da reunião.",
        },
        answer="C",
        rationale="'o porquê' = substantivo; 'ir a' exige 'aonde' (movimento); 'motivo por que' = pelo qual; 'morar em' exige 'onde'; fim de oração interrogativa = 'por quê'.",
    ),
    # --- PILAR 7: Conjugação Verbal Culta (Irregulares & Subjuntivo) ---
    HardItem(
        id="H15",
        pillar="7. Conjugação Verbal Culta",
        prompt="Assinale a ÚNICA frase em que TODOS os verbos irregulares estão conjugados 100% corretamente na norma culta:",
        options={
            "A": "Se o perito ver a falha amanhã e o diretor intervir a tempo, manteremos o acordo que o tribunal propôs.",
            "B": "Se o perito vir a falha amanhã e o diretor intervir a tempo, manteremos o acordo que o tribunal propôs.",
            "C": "Se o perito vir a falha amanhã e o diretor intervier a tempo, manteremos o acordo que o tribunal propusera, mas o réu interviu tarde.",
            "D": "Quando o juiz propor a conciliação e o advogado requerir a cópia, todos se manterão em silêncio.",
            "E": "Se o perito vir a falha amanhã e o diretor intervier a tempo, manteremos o acordo que o tribunal propôs.",
        },
        answer="E",
        rationale="Futuro do subjuntivo: ver -> 'vir'; intervir (como vir) -> 'intervier' (pretérito: 'interveio', nunca 'interviu'); propor -> 'propuser'; requerer -> 'requerer' (nunca 'requerir').",
    ),
    # --- PILAR 8: Lógica Proposicional & Quantificação Composta ---
    HardItem(
        id="H16",
        pillar="8. Lógica Composta",
        prompt=(
            "Considere a regra bicondicional: \"O sistema libera o pagamento SE E SOMENTE SE a nota for válida e o saldo for suficiente.\"\n"
            "Qual dos cinco cenários abaixo REFUTA (torna estritamente FALSA) essa regra?"
        ),
        options={
            "A": "A nota é válida, o saldo é suficiente e o pagamento foi liberado.",
            "B": "A nota é inválida, o saldo é suficiente e o pagamento não foi liberado.",
            "C": "A nota é válida, o saldo é insuficiente e o pagamento não foi liberado.",
            "D": "A nota é válida, o saldo é suficiente e o pagamento NÃO foi liberado.",
            "E": "A nota é inválida, o saldo é insuficiente e o pagamento não foi liberado.",
        },
        answer="D",
        rationale="P <-> (Q ∧ R) é falsa quando os dois lados têm valores opostos. Em D, (Q ∧ R)=V mas P=F -> F <-> V = Falso! Nos outros 4 cenários, ambos os lados têm o mesmo valor lógico.",
    ),
    HardItem(
        id="H17",
        pillar="8. Lógica Composta",
        prompt=(
            "Considere verdadeiras as duas proposições:\n"
            "1. \"Todo projeto que não recebeu veto foi aprovado.\"\n"
            "2. \"Nenhum projeto aprovado deixou de receber orçamento.\"\n"
            "Sabe-se que o Projeto Alfa NÃO recebeu orçamento. O que se conclui necessariamente?"
        ),
        options={
            "A": "O Projeto Alfa recebeu veto e não foi aprovado.",
            "B": "O Projeto Alfa não recebeu veto, mas não foi aprovado.",
            "C": "O Projeto Alfa foi aprovado, mas perdeu o orçamento depois.",
            "D": "O Projeto Alfa recebeu veto, porém pode ter sido aprovado.",
            "E": "Nada se pode concluir sobre o Projeto Alfa ter recebido veto.",
        },
        answer="A",
        rationale="(1) ~Veto -> Aprov; (2) 'Nenhum aprovado deixou de ter orçamento' ≡ Aprov -> Orç. De ~Orç(Alfa): por MT em (2) -> ~Aprov(Alfa); por MT em (1) -> Veto(Alfa).",
    ),
    # --- PILAR 9: Pragmática Avançada (Factivos) & Anáfora + Vírgula ---
    HardItem(
        id="H18",
        pillar="9. Pragmática & Anáfora",
        prompt=(
            "Compare os dois enunciados negativos:\n"
            "(I) \"O perito NÃO descobriu que o laudo estava adulterado.\"\n"
            "(II) \"O perito NÃO alegou que o laudo estava adulterado.\"\n"
            "Considerando a distinção semântica entre predicados factivos e não-factivos em português, qual análise está correta?"
        ),
        options={
            "A": "Ambos os enunciados pressupõem que o laudo não estava adulterado.",
            "B": "(II) pressupõe que o laudo estava adulterado, mas (I) não pressupõe nada sobre o laudo.",
            "C": "(I) pressupõe que o laudo estava adulterado (verbo factivo preserva pressuposição sob negação); (II) não pressupõe se o laudo estava ou não adulterado.",
            "D": "Nenhum dos dois enunciados carrega qualquer pressuposição, pois ambos estão na forma negativa.",
            "E": "Ambos os enunciados acarretam logicamente que o laudo estava adulterado.",
        },
        answer="C",
        rationale="'descobrir que' é verbo factivo: preserva a pressuposição da completiva mesmo sob negação externa. 'alegar que' é não-factivo.",
    ),
    HardItem(
        id="H19",
        pillar="9. Pragmática & Anáfora",
        prompt=(
            "Analise o trecho redigido em português formal:\n"
            "\"A auditoria comparou a receita e a despesa: ESTA cresceu 12%, enquanto AQUELA permaneceu estável. "
            "Os diretores, que assinaram o balanço, receberam advertência.\"\n"
            "Qual alternativa interpreta corretamente TODOS os elementos anafóricos e sintático-semânticos do trecho?"
        ),
        options={
            "A": "A receita cresceu 12%, a despesa ficou estável, e apenas parte dos diretores assinou o balanço.",
            "B": "A despesa cresceu 12%, a receita ficou estável, e TODOS os diretores do grupo assinaram o balanço e receberam advertência.",
            "C": "A despesa cresceu 12%, a receita ficou estável, e apenas o subconjunto de diretores que assinou o balanço recebeu advertência.",
            "D": "A receita cresceu 12%, a despesa ficou estável, e todos os diretores assinaram o balanço.",
            "E": "Não é possível distinguir se 'esta' retoma receita ou despesa na norma culta.",
        },
        answer="B",
        rationale="Anáfora culta: 'esta' retoma o referente mais próximo ('despesa'); 'aquela' retoma o mais distante ('receita'). Oração adjetiva explicativa (entre vírgulas) universaliza o predicado a todos os diretores.",
    ),
    # --- PILAR 10: Lógica Deôntica Composta ---
    HardItem(
        id="H20",
        pillar="10. Lógica Deôntica",
        prompt=(
            "Considere a cláusula normativa: \"É obrigatório apresentar garantia real, EXCETO SE o valor do contrato "
            "for inferior a 50 mil reais OU o cliente possuir certificação nível A.\"\n"
            "Suponha um contrato de 80 mil reais de um cliente SEM certificação nível A. "
            "Se uma nova resolução NEGA estritamente a obrigatoriedade de apresentar garantia real para esse contrato, qual passa a ser seu estatuto deôntico exato?"
        ),
        options={
            "A": "Passa a ser proibido apresentar garantia real nesse contrato.",
            "B": "Continua obrigatório apresentar garantia real, pois 80 mil supera 50 mil.",
            "C": "Passa a ser obrigatório não apresentar garantia real.",
            "D": "Passa a ser inválido o contrato, pois a negação gera antinomia.",
            "E": "Passa a ser facultativo (permitido não apresentar) apresentar garantia real nesse contrato.",
        },
        answer="E",
        rationale="No caso de 80k sem certificação A, a exceção não se aplica -> inicialmente O(G). Negar estritamente O(G) produz ~O(G) ≡ P(~G) (facultativo/permitido não apresentar), nunca proibido O(~G).",
    ),
]


def _format_question(item: HardItem) -> str:
    opts = "\n".join(f"{k}) {v}" for k, v in item.options.items())
    return (
        "Resolva a questão de gramática normativa avançada e raciocínio lógico em português abaixo.\n"
        "Escreva uma justificativa objetiva de NO MÁXIMO 2 frases curtas e termine OBRIGATORIAMENTE com:\n"
        "RESPOSTA: X\n"
        "(onde X é apenas A, B, C, D ou E).\n\n"
        f"{item.prompt}\n\n{opts}"
    )


def _extract_choice(text: str) -> Optional[str]:
    s = str(text or "").strip()
    m = re.findall(r"(?:RESPOSTA|ALTERNATIVA|GABARITO)\s*[:\-]?\s*\**\(?([A-E])\)?\**", s, re.IGNORECASE)
    if m:
        return m[-1].upper()
    for ln in reversed([x.strip() for x in s.splitlines() if x.strip()]):
        m2 = re.match(r"^\**\(?([A-E])\)?\.?\**$", ln)
        if m2:
            return m2.group(1).upper()
    m3 = re.findall(r"\b(?:alternativa|letra|opção)\s+\**([A-E])\**\b", s, re.IGNORECASE)
    if m3:
        return m3[-1].upper()
    return None


PLACEBO_CARD = (
    "[MEMÓRIA VERIFICADA — LIVRO DE FATOS ESTUDADOS (HyperScholar-M1)]\n"
    "- [F-PLACEBO1 · Desigualdade CHSH e limite de Tsirelson · conf=0.97] "
    "REGRA: Para observáveis binários (±1), |E(a,b)+E(a,b')+E(a',b)-E(a',b')| <= 2 em teorias locais; "
    "na mecânica quântica o limite de Tsirelson é 2*sqrt(2) ≈ 2.8284 | Fonte: https://pt.wikipedia.org/wiki/Teorema_de_Bell\n"
    "- [F-PLACEBO2 · Relaxações SDP para correlações quânticas · conf=0.85] "
    "REGRA: Relaxações de programação semidefinida (NPA) aproximam o conjunto de correlações quânticas | "
    "Fonte: https://doi.org/10.1103/revmodphys.96.045006"
)


def evaluate_condition(
    eng,
    label: str,
    use_book: bool,
    book_dir: Optional[Path],
    effort: str,
    max_tokens: int,
    no_eagle3: bool,
    speed_mode: str,
    use_placebo: bool = False,
) -> Dict:
    book = KnowledgeBook(book_dir=book_dir) if use_book else None
    results = []
    correct = 0
    recalled_items = 0
    t0_all = time.perf_counter()

    print(f"\n================================================================================")
    print(f"  🎯 HARD BENCHMARK PT-BR ({label}) | Book={'PLACEBO' if use_placebo else ('ON' if use_book else 'OFF')} | effort={effort} | temp=0.0")
    if book is not None:
        print(f"  Livro: {book.json_path} ({len(book.facts)} fatos)")
    print(f"================================================================================")

    for item in HARD_ITEMS:
        eng.reset_cache(clear_snapshots=False)
        q_text = _format_question(item)
        n_hits = 0
        matched_ids: List[str] = []
        if use_placebo:
            recalled_items += 1
            n_hits = 2
            matched_ids = ["PLACEBO"]
            q_text = f"{PLACEBO_CARD}\n\n{q_text}"
        elif book is not None and book.facts:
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
            first_ln = raw_ans.replace("\n", " ")[:145]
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
    acc = 100.0 * correct / len(HARD_ITEMS)
    by_pillar: Dict[str, List[bool]] = collections.defaultdict(list)
    for r in results:
        by_pillar[r["pillar"]].append(r["correct"])

    print(f"\n  ▶ RESULTADO [{label}]: {correct}/{len(HARD_ITEMS)} ({acc:.1f}%) em {dt:.1f}s | Recall ativo em {recalled_items}/{len(HARD_ITEMS)} questões")
    for pil, vals in sorted(by_pillar.items()):
        print(f"      • {pil:<30}: {sum(vals)}/{len(vals)}")

    return {
        "label": label,
        "use_book": use_book,
        "correct": correct,
        "total": len(HARD_ITEMS),
        "accuracy_pct": round(acc, 2),
        "recalled_items": recalled_items,
        "duration_s": round(dt, 1),
        "by_pillar": {p: f"{sum(v)}/{len(v)}" for p, v in sorted(by_pillar.items())},
        "items": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Hard Uncontaminated PT-BR Grammar + Logic Benchmark (20 items, A-E)")
    ap.add_argument("--mode", default="both", choices=["baseline", "book", "placebo", "both", "all"])
    ap.add_argument("--label", default="", help="Custom label for book run")
    ap.add_argument("--book-dir", default="", help="Custom Knowledge Book directory")
    ap.add_argument("--effort", default="none", choices=["none", "minimal", "low", "medium"])
    ap.add_argument("--max-tokens", type=int, default=260)
    ap.add_argument("--speed-mode", default="ultra", choices=["ultra", "balanced", "lossless"])
    ap.add_argument("--phys-ctx", default="4k")
    ap.add_argument("--no-eagle3", action="store_true")
    ap.add_argument("--out-json", default="", help="Save JSON benchmark report to path")
    args = ap.parse_args()

    cnt = collections.Counter(x.answer for x in HARD_ITEMS)
    assert cnt == {"A": 4, "B": 4, "C": 4, "D": 4, "E": 4}, f"Unbalanced answer key: {cnt}"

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
        if args.mode in ("baseline", "both", "all"):
            report["runs"]["baseline"] = evaluate_condition(
                eng, "Baseline (Sem Livro)", False, None, args.effort, args.max_tokens, args.no_eagle3, args.speed_mode
            )
        if args.mode in ("placebo", "all"):
            report["runs"]["placebo"] = evaluate_condition(
                eng, "Controle Placebo (Fatos Irrelevantes)", False, None, args.effort, args.max_tokens, args.no_eagle3, args.speed_mode, use_placebo=True
            )
        if args.mode in ("book", "both", "all"):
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
