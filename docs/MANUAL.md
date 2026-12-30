# Manual Completo — HyperNeutrino-M1 (Super Engine v2)

Este manual cobre todos os aspectos práticos de instalação, compilação, operação via CLI/API/Studio/OpenCode, uso do coprocessador cognitivo **HyperCog-M1**, gerenciamento de contextos de **256K até 1M de tokens (`HyperContext-M1`)** e otimização para Macs Apple Silicon de **8 GB** e **16 GB+**.

---

## 1. Requisitos de Sistema

### Hardware
- **Obrigatório:** Mac com **Apple Silicon** (`M1`, `M2`, `M3` ou `M4`, arquitetura `arm64`).
- **Memória Unificada Mínima:** **8 GB** (validado exaustivamente em MacBook Air M1 2020, 7 GPU cores, 8 GB RAM, teto Metal `recommendedMaxWorkingSetSize = 5.727 GB`).
- **Recomendado para máxima fluidez multitarefa:** 16 GB+ (permite `phys-ctx` de 32K+, cache KV maior e zero competição com navegador).

### Software
- **macOS 14 (Sonoma)** ou superior com **Xcode Command Line Tools**:
  ```bash
  xcode-select --install
  ```
- **Python 3.10+** (recomendado 3.12 via `uv`).
- **Runtime base Fermion (`fermion-research`)** e os arquivos de peso locais em `~/.fermion/models/` (ou apontados pela variável de ambiente `FERMION_MODEL_DIR`):
  - `neutrino-2-mac.weights` *(obrigatório, ~4,84 GB)*
  - `neutrino-2-draft-mac-v4.weights` *(opcional, ~138 MB, habilita especulação neural EAGLE-3 v4)*

---

## 2. Instalação e Compilação

### 2.1 Dependências Python
Se você já instalou o `fermion-research` com `uv`, o launcher `./hyper-neutrino` detecta automaticamente o ambiente Python em `~/.local/share/uv/tools/fermion-research/bin/python`. Caso esteja usando um ambiente virtual próprio (`.venv`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Para forçar um interpretador Python específico no launcher:
```bash
export HYPER_NEUTRINO_PYTHON=/caminho/para/python
```

### 2.2 Compilando a Biblioteca Nativa (`libhyper_neutrino_m1.dylib`)
```bash
# Padrão (compatível com Apple M1, M2, M3 e M4)
make -C native clean && make -C native -j4

# Otimizado para o chip exato da sua máquina (ex.: M2/M3/M4)
make -C native clean && make -C native ARCH_FLAGS=-mcpu=native -j8
```

A compilação gera `native/build/libhyper_neutrino_m1.dylib` (~256 KB) linkada nativamente com os frameworks do sistema `Metal`, `Foundation` e `Accelerate`, expondo apenas os símbolos `hn_*` (`-fvisibility=hidden -Wl,-exported_symbol,_hn_*`).

### 2.3 Verificando o Hardware (Metal 4 Probe)
```bash
./hyper-neutrino probe
```
Este comando executa dois micro-benchmarks reais na GPU (`bw_copy` de 128 MB em transações `uint4` de 128 bits e `fp16_fma` dual-issue em `half4`) e reporta o nome do chip, núcleos de GPU/CPU, RAM unificada, working set recomendado do Metal, SRAM por threadgroup (32 KB no M1), banda DRAM medida (GB/s) e TFLOPS FP16.

---

## 3. Modos de Velocidade e Guarda de Profundidade

A Super Engine v2 oferece três perfis selecionáveis via `--speed-mode`:

| Modo | Profundidade | Roteamento MoE | Especulação | Quando Usar |
| :--- | :---: | :--- | :--- | :--- |
| **`ultra`** *(padrão)* | **36L + `Bridge36L`** *(auto-promove para 48L quando necessário)* | MoE-Spec `K8B16/B18/B36` | EAGLE-3 Tree-16 + Suffix-64 B16 Audit | Uso geral rápido, código, chat direto (`--effort none`, prompts `≤ 1536` tok). |
| **`balanced`** | **48L completas** | MoE-Spec `K8B16/B18/B36` | EAGLE-3 Tree-16 + Suffix-64 B16 Audit | Provas técnicas/médicas (ex.: ENAMED), raciocínio clínico/jurídico, análises densas sem perda de profundidade. |
| **`lossless`** | **48L 100% bit-exato** | Original 100% exato | EAGLE-3 Tree-16 + Suffix-15 Lossless | Auditorias científicas, reprodutibilidade bit-a-bit contra o runtime oficial do Fermion. |

### Guarda Automática de Profundidade (Context- & Reasoning-Aware Depth Guard)
Em `native/hyper_engine.mm`, mesmo com `--speed-mode ultra`, a engine promove automaticamente a decodificação para **48L completas (`balanced`)** se qualquer uma das condições abaixo for verdadeira:
1. O prompt ativou a paginação virtual `HyperContext-M1` (`virtual_active == true`);
2. O prompt ativo possui mais de `1.536` tokens (`act_len > 1536`);
3. O modo de raciocínio está ligado (`thinking_budget != 0`, isto é, `--effort minimal|low|medium|high`).

Além disso, a fase de **prefill sempre roda em 48L 100% exatas (`Exact-48L-PF`)** para nunca degradar as chaves/valores KV de entidades raras.

> **Nota empírica importante (Provas Médicas / Raciocínio Denso):** em testes reais na prova do ENAMED 2026 com `--effort none`, o truncamento `36L` (`ultra/none`) reduziu a precisão clínica em diretrizes sutis, enquanto `48L` (`balanced/none` ou `--effort low`) preservou a acurácia clínica integral (ex.: `6/6 = 100%` nas questões iniciais em `--effort low`). Para provas e diagnósticos, prefira `--speed-mode balanced` ou `--effort low`.

---

## 4. Referência Completa da CLI (`./hyper-neutrino`)

### Flags Comuns (disponíveis em `generate`, `chat`, `serve`, `studio` e `opencode`)

| Flag | Padrão | Descrição |
| :--- | :--- | :--- |
| `--ctx <TAM>` | `256k` | Janela total de contexto virtual (`8k`, `16k`, `64k`, `128k`, `200k`, `256k`, `512k`, `1m`). |
| `--phys-ctx <TAM>` | `auto` | Capacidade física do KV Cache na GPU (`8k`/`16k` em 8 GB; `32k` em 16 GB+). |
| `--active-ctx <TAM>` | `auto` | Orçamento de janela ativa enviado à GPU quando a paginação virtual ativa (`4k` em 8 GB, `8k` em 16 GB+). |
| `--context-mode` | `paged` | `paged` (HyperContext-M1 seletivo) ou `deep` (Map-Reduce hierárquico sobre o documento inteiro). |
| `--kv` | `k3v2` | Quantização do KV Cache: `k3v2` (~5,84 KB/tok, padrão para 8 GB), `k4v2` (~7,04 KB/tok) ou `fp16` (~32,77 KB/tok). |
| `--kv-skip` | `auto` | Fermion-KV Block-Skip: `auto` (`OFF` bit-exato até 4K tokens, `ON` acima de 4K), `on` ou `off`. |
| `--no-virtual-ctx` | `false` | Desliga paginação virtual e impõe o limite físico da GPU. |
| `--effort` | `low` | Orçamento de pensamento interno (`<thinking>`): `none` (0), `minimal` (512), `low` (2048), `medium` (4096), `high` (12288). |
| `--temperature` | `0.6` | Temperatura de amostragem (`0.0` = greedy argmax exato). |
| `--top-p` | `0.95` | Limiar de amostragem nucleus top-p. |
| `--speed-mode` | `ultra` | `ultra`, `balanced` ou `lossless`. |
| `--cog` / `--tools` | `false` | Ativa o coprocessador autônomo **HyperCog-M1** (`kernel(code)`). |
| `--cog-steps <N>` | `8` | Número máximo de ciclos Pensamento ↔ Kernel por turno. |
| `--eagle3` / `--no-eagle3` | `auto` | Força ligar ou desligar o rascunho neural EAGLE-3 (desligar economiza ~170–320 MB de RAM wired em 8 GB). |
| `--no-suffix` | `false` | Desliga o Autômato de Sufixos C++. |
| `--no-warm` | `false` | Pula o pré-aquecimento dos PSOs Metal no boot. |

### 4.1 `generate` — Geração Direta e Análise de Arquivos
```bash
# Resposta direta rápida
./hyper-neutrino generate --effort none "Explique quicksort em 5 linhas."

# Anexar múltiplos arquivos (até 1M tokens!)
./hyper-neutrino generate --ctx 512k --file contrato.txt --file anexo.txt \
  "Liste todas as cláusulas de rescisão e multas."

# Varredura global Map-Reduce (ideal para resumos de livros inteiros)
./hyper-neutrino generate --ctx 256k --context-mode deep --file relatorio_200k.txt \
  "Crie um sumário executivo cobrindo todas as seções."

# Geração com HyperCog-M1 + telemetria completa (-v)
./hyper-neutrino generate --cog -v --effort high --max-tokens 6000 \
  "Verifique simbolicamente a identidade de Lagrange em R^3 e teste numericamente em 2000 pontos."
```
*Nota automática:* quando `--max-tokens > 7680` e `--phys-ctx` não foi passado, o CLI ajusta automaticamente `--phys-ctx` (até `12k`) para evitar truncamento da janela de saída.

### 4.2 `chat` — Terminal Interativo Multi-Turno
```bash
./hyper-neutrino chat --ctx 256k --effort low --cog
```
Comandos internos durante a sessão:
- `/load <caminho_arquivo>` — indexa um arquivo de até 1M tokens no HyperContext-M1 (e no `doc_grep` do HyperCog se ativo).
- `/cog on` | `/cog off` | `/cog reset` — liga, desliga ou limpa variáveis do kernel cognitivo.
- `/ctx` — exibe telemetria ao vivo de janela virtual, KV físico, RAM física e spill NVMe.
- `/active <N>` — altera o orçamento ativo da GPU em tempo real (ex.: `/active 6k`).
- `/mode paged` | `/mode deep` — alterna entre recuperação cirúrgica e Map-Reduce.
- `/reset` — limpa histórico, snapshots KV e namespace do HyperCog.
- `/exit` ou `/quit` — encerra com liberação limpa da GPU.

### 4.3 `serve` e `studio` — API OpenAI + Interface Web
```bash
# Abre o Web Studio em http://127.0.0.1:8000 automaticamente
./hyper-neutrino studio --ctx 256k --port 8000

# Apenas o servidor headless
./hyper-neutrino serve --host 127.0.0.1 --port 8000 --ctx 256k --cog

# Encerrar o servidor em background
./hyper-neutrino serve --stop --port 8000
```

#### Endpoints HTTP Disponíveis
- `POST /v1/chat/completions` — 100% compatível com o SDK OpenAI (streaming SSE, `tools`, `tool_choice`, `stop`, `stream_options.include_usage`, `reasoning_effort`, `speed_mode`, `use_cog`, `context_mode`).
- `GET /v1/models` — lista os perfis de modelo (`neutrino-2`, `neutrino-2-fast`, `neutrino-2-high`, `neutrino-2-deep`).
- `GET /api/telemetry` — snapshot JSON de RAM, GPU, KV cache, speed mode e métricas da última requisição.
- `POST /api/context/inspect` — dry-run (`hn_plan_virtual_context`) sem executar GPU para inspecionar quais páginas foram selecionadas em um documento de 200K–1M tokens.
- `GET /` — interface Web **Studio** (`studio.html`) com upload de arquivos enormes, alternador de modo/effort/HyperCog e painel de telemetria em tempo real.

Exemplo via `curl`:
```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "neutrino-2",
    "messages": [{"role": "user", "content": "Qual a derivada de x^x?"}],
    "temperature": 0.0,
    "max_tokens": 512
  }'
```

### 4.4 `opencode` — Integração Nativa com OpenCode (Agente de Código)
```bash
# Configura ~/.config/opencode/opencode.json, sobe o servidor e abre o OpenCode
./hyper-neutrino opencode --ctx 256k --dir /caminho/do/projeto

# Modo headless (comando único)
./hyper-neutrino opencode -- run "Analise engine.py e encontre potenciais race conditions"

# Apenas gravar a configuração sem abrir a TUI
./hyper-neutrino opencode --setup-only --ctx 256k
```
Modelos registrados automaticamente no provedor `hyper-neutrino`:
- `hyper-neutrino/neutrino-2` — equilibrado (`effort=low`, 256K, tool calling completo).
- `hyper-neutrino/neutrino-2-fast` — direto (`effort=none`), ideal para chamadas rápidas de ferramentas.
- `hyper-neutrino/neutrino-2-high` — raciocínio profundo (`effort=high`) para refatorações complexas.
- `hyper-neutrino/neutrino-2-deep` — modo Map-Reduce para auditoria de repositórios inteiros.

O cabeçalho de ferramentas (~7,9K–8,5K tokens) é salvo em cache persistente no SSD (`~/.cache/hyper_neutrino/kvsnap/*.fkvsnap`), atingindo **96%–99,7% de hit** entre turnos.

---

## 5. Modo IA Dedicada — `hyper-neutrino-os` e Aplicativo Nativo `HyperNeutrino AI.app`

Para Macs de **8 GB de RAM** onde navegadores e apps em segundo plano competem com o working set de `5,55 GB` da GPU Metal, o projeto inclui um lançador executável dedicado (`hyper-neutrino-os`) e um aplicativo nativo clicável para macOS (`HyperNeutrino AI.app`).

### O que o Modo IA Dedicada faz automaticamente ao ligar
1. **Auditoria de RAM e processos em tempo real:** usa `lsappinfo` + `ps` + `vm_stat` + `memory_pressure` (sem exigir permissões de Automação) para somar o consumo real de cada app e todos os seus processos Helper/Renderer (ex.: todas as abas do Chrome/Safari/Electron).
2. **Fechamento gracioso e reversível:** fecha os apps pesados de usuário (protegendo 100% dos serviços críticos do macOS como `Finder`, `WindowServer`, `Dock`, `Terminal`), grava a lista em `~/.cache/hyper_neutrino/ai_os_closed_apps.json` e permite reabrir tudo depois com `--restore` ou `/restore`.
3. **Trava de energia e compilação:** encerra instâncias duplicadas da engine, ativa `caffeinate -dimsu` (evita sleep/redução de clock), verifica/recompila `libhyper_neutrino_m1.dylib` se necessário e sobe a **Super Engine v2** completa (`HyperContext-M1 256K–1M + HyperCog-M1`) em um console dedicado Zero-RAM (~15 MB).

### Comandos do `hyper-neutrino-os`
```bash
# Modo IA Dedicada interativo (lista apps pesados, pede confirmação e abre o console completo)
./hyper-neutrino-os

# Fecha apps pesados automaticamente sem perguntar (incluindo IDEs com --extreme) e sobe a engine
./hyper-neutrino-os --auto --extreme

# Ligar em modo Web Studio, OpenAI API ou OpenCode após limpar a RAM
./hyper-neutrino-os --auto --mode studio
./hyper-neutrino-os --auto --mode api
./hyper-neutrino-os --auto --mode opencode --dir /caminho/do/projeto

# Diagnóstico de RAM/apps sem fechar nada ou simulação segura
./hyper-neutrino-os --status
./hyper-neutrino-os --dry-run

# Reabrir todos os apps fechados na última sessão
./hyper-neutrino-os --restore
```

Você também pode simplesmente dar **dois cliques em `HyperNeutrino AI.app`** (ou arrastá-lo para o Dock do macOS) para abrir uma janela dedicada do Terminal direto no Modo IA Dedicada.

---

## 6. Usando o Coprocessador Cognitivo HyperCog-M1 (`--cog`)

O **HyperCog-M1 v2** (`cog_kernel.py`) transforma o Neutrino-2 em um agente conectado à internet com pesquisa paralela multi-fonte + verificação científica/matemática executável em **`< 2 ms`** (local) ou **`~0,5–1,3 s`** (web), mantendo o formato de **ferramenta única compacta (`kernel`)** para preservar ~98% do cache KV e **zero queda de `tok/s`**:

### Primitivas Pré-carregadas (Zero Boilerplate)
- **Pesquisa na Internet & Fontes Científicas (Paralelo, SSRF-Safe, Zero API Key):**
  - `web_research(q, n=3, lang='pt', deep=True)` — pesquisa paralela em **Bing Web + Wikipedia + Google News** + leitura e filtragem BM25 das principais páginas em ~`1,2 s` com URLs reais.
  - `web_search(q, n=5, lang='pt')` *(usa Bing RSS ou `BRAVE_API_KEY` se configurada)* e `web_read(url, query=None)` *(leitor limpo com filtro de relevância e proteção SSRF)*.
  - `wiki(topic, lang='pt')` e `news_search(q, n=5, lang='pt')` *(manchetes e datas ao vivo)*.
  - `arxiv_search(q, n=4)`, `pubmed_search(q, n=4)`, `openalex_search(q, n=4)` e `tech_search(q, n=3)` *(GitHub + StackOverflow + Hacker News em paralelo)*.
- **Ferramentas Rápidas de Precisão Local (`< 2 ms`, Zero Rede):**
  - `now()` *(data/hora/fuso exatos)*, `unit_conv(v, u1, u2)` *(SI, temperatura, energia, pressão, dados e unidades médicas `mg/dL ↔ mmol/L`)*, `const(name)` *(constantes físicas CODATA 2022)*.
  - `chem_mass(formula)` *(massa molar IUPAC + composição percentual, ex. `Ca(OH)2`)*, `stats_check(data, test, data2)` *(IC 95%, Welch t-test, correlação, regressão linear, qui-quadrado)*, `finance(op, ...)` *(PMT, FV, PV, NPV, IRR, CAGR, juros compostos)*, `verify_logic(e1, e2)` *(SAT, tautologia e equivalência booleana)* e `fast_search(text, q)`.
- **Módulos e Cálculo Simbólico / Código / Documentos:**
  - `np`, `sp`, `la`, `opt`, `integrate`, `stats` (`scipy.stats`), `mp`, `syms`, `grad`, `hess`, `lap`, `taylor`, `min_ex`, `max_ex`, `prove_eq`, `check_ineq`, `falsify`, `diff_geom`, `solve_ex`, `diff_ex`, `int_ex`, `lim_ex`, `ser_ex`, `verify_code`, `doc_info`, `doc_grep`, `doc_slice`, `memo`, `recall`.

### Segurança do Sandbox & SSRF
- Bloqueia `os`, `subprocess`, `socket`, `pathlib`, `open` e imports fora da whitelist científica (`_ALLOWED_MODULES`).
- As ferramentas web só aceitam `http://`/`https://` públicos e bloqueiam endereços privados/loopback/metadata (`127.0.0.0/8`, `10.0.0.0/8`, `169.254.169.254`, `::1`, `.local`) inclusive em redirecionamentos HTTP, com limite rígido de 256 KB por página.
- Cadeia de pensamentos (`── 🧠 Pensamento ──`) exibida ao vivo por padrão no `hyper-neutrino-os` e quando `--cog` está ativo na CLI (pode ser ocultada com `--hide-thinking` ou `/think off`).

---

## 7. Modo Estudo Curioso Autônomo — HyperScholar-M1 (`./hyper-neutrino-study`)

O **HyperScholar-M1** (`scholar.py` + `knowledge_book.py`) implementa aprendizado contínuo não-paramétrico **overnight** (sem fine-tuning e sem perder velocidade `tok/s`): você informa apenas o tema e vai dormir; a IA decide autonomamente o que investigar, onde buscar, roda experimentos em Python e só salva descobertas auditadas no **Livro de Fatos Estudados** (`knowledge_book/LIVRO_DE_FATOS.md` e `knowledge_book/book.json`).

### Arquitetura Científica em 4 Fases por Ciclo
1. **Fronteira de Curiosidade + 6 Lentes Epistêmicas Rotativas:** a IA lê o resumo atual do Livro, identifica lacunas ou pega a próxima pergunta da fila de curiosidade e alterna entre *Fundamentos*, *Fronteira Científica (2024–2026)*, *Experimentação Computacional*, *Crítica & Mitos*, *Engenharia & Prática* e *Síntese Profunda*.
2. **Investigação Multi-Fonte + Experimentos Executáveis (`HyperCog-M1 v2`):** combina `arxiv_search`, `pubmed_search`, `openalex_search`, `wiki`, `web_research`, `news_search`, `tech_search`, `web_read` e simulações/provas reais em `SymPy`/`NumPy`/`SciPy`.
3. **Gate do Crítico Cético Adversarial (Contexto Limpo · 48L `balanced` · `temp=0`) + Grounding Programático:** um auditor em contexto limpo confronta cada afirmação estritamente contra a saída bruta do kernel; URLs não presentes na evidência bruta são removidas por código e alegações sem fonte real nem experimento `[OK]` são descartadas.
4. **Consolidação & Transferência Automática para Próximas Conversas:** fatos validados entram no `book.json` (com deduplicação e revisão de crenças `supersedes`), atualizam o livro legível `LIVRO_DE_FATOS.md` + capítulos em `knowledge_book/topics/`, e são **injetados automaticamente** (~200–320 tokens via BM25+ em `< 1 ms`) em qualquer conversa futura no `hyper-neutrino-os`, `chat` ou `generate`, além de consultáveis pelo modelo via `book_search(q)` e `book_topics()`.

### Comandos Principais
```bash
# Deixar estudando a noite toda (8 horas) fechando apps pesados do Mac e mantendo caffeinate ativo
./hyper-neutrino-study "Teorema de Bell e Computação Quântica" --hours 8 --clean-apps

# Rodar um número exato de ciclos (ótimo para testes rápidos)
./hyper-neutrino-study "Crispr Prime Editing 2025-2026" --cycles 4

# Consultar, buscar ou abrir seu Livro de Fatos Estudados
./hyper-neutrino book
./hyper-neutrino book search "CHSH"
./hyper-neutrino book open
```
Também funciona direto de dentro do console `HyperNeutrino AI-OS` via `/study "Seu Tema" --hours 8` e `/book` (reutilizando a mesma GPU já aquecida, sem duplicar memória!).

---

## 8. Modo Goal Autônomo Ilimitado + Live Preview Studio — HyperGoal-M1 (`./hyper-neutrino-goal`)

O **HyperGoal-M1** (`goal_agent.py` + `goal_studio.py`) quebra completamente o teto de 16K tokens de uma única resposta, permitindo que a IA **planeje, crie arquivos modulares, edite, teste, corrija erros de sintaxe/runtime e faça polimento iterativo** dentro de uma pasta de projeto — com **Preview em Tempo Real no navegador** (`http://127.0.0.1:8765`):

- **Zero teto de 16K tokens:** cada iteração limpa o cache KV (`Phys ~0,7 GB` constante no M1 8 GB) e carrega o snapshot atualizado da pasta, do plano e dos testes, somando dezenas de milhares de tokens limpos ao longo das iterações.
- **Live Preview Studio em Tela Dividida:** recarrega o app/jogo/site automaticamente via SSE a cada `write()`/`edit()`, mostra o **checklist do plano**, a **cadeia de pensamentos ao vivo**, um **visualizador de código**, e um **chat de ajustes ao vivo** para você guiar a IA enquanto ela constrói!
- **Loop Fechado de Auto-Verificação & Correção:** valida automaticamente sintaxe JS via **JavaScriptCore nativo do macOS (`jsc`)**, compilação Python (`py_compile`), assets locais ausentes (`404`) e **erros reais de runtime capturados do `<iframe>` do navegador** (`window.onerror`/`console.error`), bloqueando `finish()` até tudo estar 100% verde + passe automático de polimento (`--polish 1`).

```bash
# Criar projeto em uma pasta com Live Preview Studio abrindo automaticamente
./hyper-neutrino-goal "Crie um dashboard interativo de finanças pessoais em HTML/CSS/JS com gráficos em Canvas e modo escuro" \
  --dir ./meu_dashboard --max-iters 10 --keep-open

# Ou de dentro do HyperNeutrino AI-OS (reaproveitando a GPU já carregada!)
#   AI-OS > /goal "Crie um jogo arcade neon em Canvas" --dir ./meu_jogo --iters 8
```

---

## 9. Tuning de Memória e Performance (8 GB vs 16 GB+)

### Em Macs de 8 GB de RAM (Ex.: MacBook Air M1)
O arquivo `neutrino-2-mac.weights` tem ~`4,84 GB` e o orçamento seguro do Metal (`recommendedMaxWorkingSetSize`) é `5,727 GB`.
1. **Evite rodar duas instâncias simultâneas:** cada processo aloca ~`5,3–5,55 GB` na GPU.
2. **Feche abas pesadas de navegador (Chrome/Safari/WebKit) durante benchmarks longos:** se `Pages wired down` ultrapassar ~`6,2 GB`, o macOS passa a paginar experts MoE no SSD (derrubando a velocidade de `14–23 tok/s` para `4–6 tok/s`, mesmo sem aquecimento térmico).
3. **Economizando ~320 MB extras de RAM wired:** para workloads longos de texto/provas onde a RAM está apertada, use `--no-eagle3 --phys-ctx 2k` (ou `--phys-ctx 4k`).
4. **Prefira `--kv k3v2`:** economiza `5,6×` memória de KV em relação a `fp16` (`5,84 KB/tok` vs `32,77 KB/tok`).

### Em Macs de 16 GB / 24 GB / 32 GB+
```bash
./hyper-neutrino studio --ctx 1m --phys-ctx 32k --active-ctx 8k --kv k4v2 --speed-mode balanced
```
Com 16 GB+, todos os `4,84 GB` de pesos MoE permanecem 100% residentes na DRAM unificada sem qualquer page-in, permitindo janelas físicas de `32K+` com throughput máximo constante.

---

## 9. Resolução de Problemas (Troubleshooting)

| Sintoma | Causa Provável | Solução |
| :--- | :--- | :--- |
| `Could not locate fermion._neutrino2 native assets` | Runtime base `fermion-research` não encontrado no Python atual. | Instale `fermion-research` ou aponte `HYPER_NEUTRINO_PYTHON` para o ambiente onde `fermion` está instalado. |
| `Neutrino-2 weights not found` | Pesos não estão em `~/.fermion/models/`. | Defina `export FERMION_MODEL_DIR=/caminho/dos/pesos`. |
| `SuperEngine-v2: Bridge36L=OFF` | `native/bridge_36l_v2.bin` ausente. | Garanta que `native/bridge_36l_v2.bin` está presente (o modo `balanced` e `lossless` funcionam normalmente sem ele). |
| Velocidade caiu de `18 tok/s` para `4 tok/s` em Mac 8 GB | Pressão de memória wired + paginação de experts MoE no SSD (verifique `memory_pressure -Q` e `vm_stat`). | Feche abas pesadas do navegador, reduza `--phys-ctx` ou use `--no-eagle3`. |
| Erro de compilação `clang++` no `make -C native` | Command Line Tools desatualizado ou faltando. | Execute `xcode-select --install` e tente novamente `make -C native clean && make -C native -j4`. |
