# Guia de Implementação — Como Construir e Portar a HyperNeutrino-M1 Super Engine v3

Este guia explica **passo a passo** como a engine foi projetada e implementada em baixo nível (C++17, Objective-C++, Metal 4 MSL, ARM64 NEON e Python), detalhando as interfaces exatas, estruturas de dados, shaders de GPU Dual-Gear 48L, protocolo de treinamento da ponte `Bridge36L-v3` e o roteiro completo para portar esta arquitetura para outros modelos MoE ou chips Apple Silicon.

---

## 1. Princípios de Design de Sistemas

A construção da HyperNeutrino-M1 seguiu 5 regras estritas de engenharia de sistemas:

1. **Zero Python no Hot Path de Decodificação:** toda a geração (prefill, cache de prefixo em 3 níveis, autômato de sufixos, árvore EAGLE-3, auditoria B16, amostragem NEON e controle RLS) roda integralmente em C++17 / Objective-C++ dentro de `libhyper_neutrino_m1.dylib`. O Python só é acionado via callback C (`hn_token_cb_t`) quando um token já foi verificado e aceito.
2. **Fronteira C ABI Pura (`native/hyper_m1.h`):** structs POD (`hn_config_t`, `hn_gen_params_t`, `hn_telemetry_t`) e apenas funções `extern "C"` com visibilidade explícita (`HN_API`). Isso permite ligar a biblioteca em Python (`ctypes`), Rust, Swift, Go ou Node.js sem dependências pesadas.
3. **Proteção Absoluta de Memória Unificada (8 GB):** nenhum buffer duplicado de 800 KB de logits no loop quente, `F_NOCACHE` em leituras frias de disco (`pread`), spill automático de arquivos de contexto > 64K para NVMe e margem obrigatória de 192 MiB abaixo de `MTLDevice.recommendedMaxWorkingSetSize`.
4. **Restaurabilidade Limpa (RAII):** toda modificação de PSOs/buffers Metal no runtime subjacente (`SuperMetalV2`) salva os ponteiros originais e usa um guarda RAII (`ScopeReset48L` + `restore_all()`) antes de encerrar ou alternar para prefill exato.
5. **Fallback Seguro por Verificação de ABI:** se a versão do runtime subjacente ou o arquivo `bridge_36l_v2.bin` mudar ou estiver ausente, a engine degrada graciosamente para `48L lossless` sem crash.

---

## 2. Passo a Passo de Implementação dos 7 Subsistemas

### Passo 1 — Fronteira C ABI e Loader Dinâmico (`native/hyper_m1.h`, `native/hyper_engine.mm`)

1. Defina as estruturas C de configuração, geração e telemetria em `native/hyper_m1.h`.
2. Em `native/hyper_engine.mm`, implemente `Fv51Api::load()` usando `dlopen(path, RTLD_NOW | RTLD_LOCAL)` e `dlsym()` para vincular as primitivas de baixo nível do backend Metal:
   - Ciclo de vida e cache: `fv51_create_ex`, `fv51_destroy`, `fv51_reset_cache`, `fv51_get_pos`, `fv51_kv_bytes`, `fv51_set_kv_blk_skip`.
   - Execução GPU: `fv51_step_token`, `fv51_prefill_tokens`, `fv51_verify_tree`, `fv51_commit_tree_path`.
   - Especulação EAGLE-3: `fv51_load_spec`, `fv51_eagle3_draft_tree16`, `fv51_eagle3_begin`, `fv51_eagle3_expand`.
   - Snapshots de KV (RAM + SSD): `fv51_snapshot_save`, `fv51_snapshot_restore`, `fv51_snapshot_save_file`, `fv51_snapshot_load_file`.
3. Configure as variáveis de ambiente Metal 4 **antes** de chamar `fv51_create_ex`:
   - `FV51_M1_CB_MODE=2`, `FV51_MOE_CB_MODE=2`, `FV51_MOE_MPP_VER=12`, `FV51_O_K128=1`, `FV51_E3_FUSED_MLP=0`, `FV51_E3_1TG=0`, `FV51_M1_CONC=1` (combinação ótima comprovada em sweep de 28 configurações no M1).
   - `FV51_GPU_MEM_FRAC=1.0`, `FV51_NO_PRETOUCH=1` (desbloqueia o Metal 4 Chunked Prefill sem pré-alocar/forçar page-fault de 4,84 GB).
   - Em Macs de 8 GB com `phys_max_seq <= 8192` e EAGLE-3 ativo, `FV51_PREFILL_CHUNK=128` usa a mesma alocação GPU (`5,553/5,727 GB`) que `64` entregando `+26,4%` mais velocidade de prefill; carregue o rascunho EAGLE-3 **depois** de inicializar o buffer de chunked prefill (ordem `Prefill-First`).

---

### Passo 2 — Governança de Memória Unificada e Probe Metal (`native/m1_memory_governor.mm`)

1. **Telemetria Real do Kernel Mach (`sample_memory`):**
   - `task_info(mach_task_self(), TASK_VM_INFO, ...)` → `phys_footprint` e `compressed` exatos do processo.
   - `host_statistics64(..., HOST_VM_INFO64, ...)` → calcula memória livre + especulativa + purgável + inativa e fração do compressor para classificar `pressure_level` em `0` (normal), `1` (warn: livre < 7% e compressor > 30%) ou `2` (critical: livre < 3% e compressor > 45%).
   - `MTLCreateSystemDefaultDevice()` → `currentAllocatedSize` e `recommendedMaxWorkingSetSize`.
2. **Surgical `madvise` (`surgical_advise_weights`):**
   - Abra `neutrino-2-mac.weights`, valide o magic `"FV51MAC1"`, leia o cabeçalho JSON (via `NSJSONSerialization`, zero dependências extras).
   - Mapeie temporariamente com `mmap(..., PROT_READ, MAP_SHARED)` e emita `madvise(..., MADV_WILLNEED)` **somente** para entradas contendo `exp_lut`, `exp_cb`, `router`, `norm` ou `scale` (teto rígido de 64 MB).
   - Nunca toque nas seções de payloads MoE (`gu_pay`, `dn_pay`) nem defina `MADV_RANDOM` (para manter o clustered page-in nativo do macOS eficiente).
3. **Probe de Hardware (`run_hardware_probe`):**
   - Compile em runtime dois kernels MSL: `bw_copy` (64 MB leitura + 64 MB escrita em `uint4`, 64 bytes/thread) e `fp16_fma` (8 acumuladores `half4` independentes por thread em loop FMA) para medir GB/s e TFLOPS reais.

---

### Passo 3 — Kernels Metal 4 da Super Engine v2 (`native/super_metal_v2.mm`)

Este é o coração de aceleração da GPU. Ele compila shaders Metal em runtime (`newLibraryWithSource`) especializados para os parâmetros do modelo e injeta hooks verificados por ABI no contexto `FV51Context`:

1. **Verificação Defensiva de ABI:**
   Em `SuperMetalV2::init()`, valide os invariantes estruturais antes de qualquer patch:
   ```cpp
   if (core_start != 6u || core_end != 18u || num_passes != 3u ||
       vocab_size != 200058u || n_t0 != 1024u || n_t1 != 32768u || n_t2 != 65536u)
       return false;
   ```
   Salve todos os ponteiros originais (`orig_tap_pso`, `orig_tap_buf`, `orig_rtr_pso`, etc.) para restauração garantida em `restore_all()` e `set_exact_48l()`.

2. **Shader 1 — `super_norm_bridge_tap` (Ponte 36L→48L com Restauração RMS):**
   - Aloque um `MTLBuffer` compartilhado estendido (`ext_tap`) contendo:
     - `[0 .. 9.437.184)`: buffer circular de histórico de taps (512 posições × 4 slots × 2304 × BF16);
     - `[9.437.184 .. +10.616.832)`: matriz $\mathbf{W}^\top \in \text{FP16}^{2304 \times 2304}$;
     - `[+0 .. +4.608)`: vetor de viés $\mathbf{b} \in \text{FP16}^{2304}$;
     - `[+0 .. +4)`: flag atômica `bridge_flag` (`0` = passthrough 48L, `1` = ativo em 36L).
   - No kernel MSL: carregue $\mathbf{x}$ em `threadgroup float x_sh[2304]` enquanto acumula $\|\mathbf{x}\|_2^2$; multiplique cada linha de $\mathbf{W}^\top$ em `half4` (unrolled 2× por iteração) gerando `y_sh[2304]` e $\|\mathbf{y}\|_2^2$; execute redução em árvore na threadgroup (`stride = 128 .. 1`); aplique `scale = (sqrt(red_x) * kTargetRmsRatio) / sqrt(red_y)`; escreva o resultado em `x_tok` e também no `slot 2` de `tap_hist` em BF16 para manter o EAGLE-3 sincronizado.

3. **Como Treinar e Gerar `native/bridge_36l_v2.bin` do Zero:**
   Para treinar (ou recalibrar) a ponte para um novo modelo Looped-Core:
   ```python
   # Pseudocódigo reproduzível do treino offline de Bridge36L (float64)
   # 1. Rode um corpus diverso (~6.400 tokens: código, matemática, PT/EN, JSON) em 48L
   #    capturando h36 (após passagem 2 do core) e h48 (após passagem 3 do core):
   #    H36: shape [N, 2304], H48: shape [N, 2304] (split 85% treino / 15% validação)
   import numpy as np, struct

   mu36 = H36_tr.mean(axis=0, keepdims=True)
   mu48 = H48_tr.mean(axis=0, keepdims=True)
   X = H36_tr - mu36
   Y = H48_tr - mu48

   # Regressão Ridge fechada (selecione lam por busca em grade no split de validação, ex.: lam = 1e2..1e4)
   d = X.shape[1]
   W = np.linalg.solve(X.T @ X + lam * np.eye(d, dtype=np.float64), X.T @ Y)  # [2304, 2304]
   b = (mu48 - mu36 @ W).ravel()                                               # [2304]

   # Calibração de razão RMS e cosseno fora da amostra
   rms_ratio = float(np.mean(np.linalg.norm(H48_tr, axis=1) / np.maximum(np.linalg.norm(H36_tr, axis=1), 1e-8)))
   pred = H36_val @ W + b
   pred *= (np.linalg.norm(H36_val, axis=1, keepdims=True) * rms_ratio) / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8)
   unseen_cos = float(np.mean(np.sum(pred * H48_val, axis=1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(H48_val, axis=1))))

   # Serialização binária SNB2V001 (header 32 bytes + W^T FP16 + b FP16)
   with open("native/bridge_36l_v2.bin", "wb") as f:
       f.write(struct.pack("<8sIIffII", b"SNB2V001", d, bridge_slot, rms_ratio, unseen_cos, len(H36_tr), 0))
       f.write(W.T.astype(np.float16).tobytes())  # row-major W^T para acesso coalescido em super_norm_bridge_tap
       f.write(b.astype(np.float16).tobytes())
   ```

4. **Shader 2 — `super_router_moespec` (Roteamento MoE-Spec + Empacotamento de Tiles):**
   - Paraleliza a busca top-8 por token entre as threads da threadgroup (`t = tid; t < M; t += tg_sz`).
   - Na thread 0, calcula `tg_exp_mass[128]` e `tg_exp_prot[128]`, seleciona os $B(M)$ melhores experts, renormaliza `topk_w` para soma `8.0`, e classifica cada expert sobrevivente nos 7 buckets de execução (`c1`, `c2`, `c4`, `m8`, `m16`, `m32`, `m64`) escrevendo diretamente o buffer de dispatch indireto `ind_args[0..27]`.

5. **Auditoria Completa 200K B16 (`audit_prefill_batch_argmax`) e Rollback Linear (`rewind_kv_linear`):**
   - Reutiliza os próprios buffers internos de verificação em lote do `FV51Context` (`d00`, `d10`, `e00`–`e28`), gastando **0 MB de VRAM adicional**.
   - Encadeia em um único `MTLCommandBuffer` por bloco de até 16 tokens: `RMSNorm + Hadamard` (`pso_nb`) → encoder concorrente com `T1_16 + T2_16 + T3_16 + T0` → barreira de memória `MTLBarrierScopeBuffers` → redutor nativo de argmax (`pso_red`).
   - Se a sequência especulativa divergir na posição $n_{\text{acc}} < M-1$, `rewind_kv_linear(P + n_acc + 1)` apenas rebobina o ponteiro de posição KV e zera flags transitórios de árvore em `0,0001 ms`.

---

### Passo 4 — Loop Especulativo Nativo + Amostragem NEON (`hyper_engine.mm`, `suffix_engine.cpp`, `m1_scheduler.cpp`, `neon_sampler.cpp`)

A hierarquia de execução em cada iteração do loop `while` em `hn_generate()` segue estritamente a ordem de menor custo por token verificado:

```text
1. [Tier 0A] Suffix-64 LinearRollback (se match_len >= 8, size >= 24, greedy, sem 6-gram loop)
     └─> 1 prefill_tokens(M) + 1 audit_prefill_batch_argmax(M) + O(1) rewind_kv_linear
2. [Tier 0B] Suffix-15 via verify_tree (lossless p/ greedy e sampling, k_suf escolhido pelo M1SpecScheduler)
3. [Tier 1]  EAGLE-3 v4 Tree-16 (se should_try_eagle3(pressure_level) == true)
     └─> fill_tree_priors(RLS) -> eagle3_draft_tree16 -> verify_tree -> NeonSampler::lossless_reject_step -> commit_tree_path
     └─> Atualiza RLS (observe_latency) + Platt + Zero-Waste Sleep Mode (observe_eagle3_outcome)
4. [Tier 2]  Fallback puro M=1 (step_token) + notificação de gatilhos estruturais para acordar o EAGLE-3
```

**Dica crucial de implementação para ARM64 NEON (`neon_sampler.cpp`):**
- Sempre faça unrolling 4×4 (`float32x4_t vmax0..vmax3`) para esconder a latência do pipeline FP do Apple M1 e saturar a largura de banda L2/DRAM.
- Use carimbo inteiro crescente (`seen_stamp_[tid] == cur_stamp_`) em vez de `std::unordered_set` ou `memset(800 KB)` para deduplicar tokens na penalidade de repetição — reduz o tempo do amostrador para dezenas de microssegundos.

---

### Passo 5 — Motor de Contexto Infinito `HyperContext-M1` (`native/hyper_context.cpp`)

Para implementar paginação virtual de 256K–1M tokens consumindo `< 25 MB` de RAM:

1. **Fast-Path Verbatim:** se `prompt_len <= hard_limit`, retorne o vetor intacto em 0 ms.
2. **Tabela de Metadados de Vocabulário (~2 MB em disco/RAM):** gerada uma única vez a partir de `tokenizer.json` em Python (`_build_or_load_vocab_meta` em `engine.py`) contendo 1 byte de flags por token (`VF_PARA_BREAK`, `VF_NEWLINE`, `VF_SENT_END`, `VF_STRUCT`, `VF_CONTENT`, `VF_DIGIT`, `VF_ENTITY`, `VF_STOPWORD`) e os hashes FNV-1a dos radicais normalizados (`NFKD` + split `CamelCase`/`snake_case`).
3. **Janela Deslizante Ancorada por Época (Sessões Multi-Turno/OpenCode):** quando o prompt contém blocos `<|message_system|>` + histórico de múltiplos turnos, fixe o prefixo de sistema (0 ms KV cache em Slot 0) e só deslize o ponto de corte quando o teto físico for atingido, cortando para um low-watermark de `45%` para que os próximos 20–35 turnos tenham **99%+ de cache KV hit**.
4. **Particionamento Semântico (`build_pages`):** crie páginas de ~256 tokens com overlap de 32 tokens, mas sempre ajustando as bordas para o delimitador de maior prioridade (`role_token` > `VF_PARA_BREAK` > `VF_STRUCT` > `VF_NEWLINE` > `VF_SENT_END`).
5. **Indexação Incremental & Spill NVMe (`ensure_indexed`, `spill_cold_archive`):**
   - Calcule uma impressão digital rápida com passo (`hash_u32_slice`): se o prefixo paginável não mudou entre turnos, reutilize o índice em **0 ms**!
   - Se `prompt_len > 65536`, grave o array cru de `uint32_t` em um arquivo temporário `hctx_archive_<pid>.bin` aberto com `F_NOCACHE` e libere o vetor em RAM (`shrink_to_fit()`).
6. **Montagem Cronológica em 4 Zonas:**
   - **Zona 1:** Cabeçalho de sistema + declarações de ferramentas + âncora de abertura (`pin_head_tokens`);
   - **Zona 2:** Mapa estrutural global compacto (top tokens representativos de regiões espaçadas);
   - **Zona 3:** Páginas recuperadas (Fase A Hitting-Set + Fase B MMR + 2-Hop) **reordenadas cronologicamente**, com inserção de marcadores de lacuna (`gap_marker_toks_`) e restauração explícita do token de papel (`role_tok`) quando uma página inicia no meio de uma mensagem;
   - **Zona 4:** Cauda recente verbatim (`recency_tail_tokens`) preservando a pergunta final e o turno atual íntegros.

---

### Passo 6 — Camada Python, API OpenAI e Coprocessador `HyperCog-M1`

- **`engine.py`:**
  - `NeutrinoChatTokenizer`: aplica o `chat_template.jinja` oficial, controla os tokens especiais de `<|content_thinking|>`, `<|content_text|>` e declarações XML de ferramentas.
  - `NeutrinoStreamParser`: máquina de estados streaming que separa em tempo real `thinking_delta`, `text_delta` e `tool_call` (com parser tolerante `parse_tool_payload` para JSONs com chaves sobrando ou truncadas).
  - `stream_chat(..., context_mode="deep")`: implementa Map-Reduce paralelo sobre blocos do documento quando o usuário pede resumos globais exaustivos.
- **`cog_kernel.py` (`PersistentCogKernel` + `stream_cognitive_chat`):**
  - Mantém um subprocesso Python vivo conectado por pipes `stdin`/`stdout` JSON-lines (`_WORKER_SCRIPT`), pré-importando `numpy`, `sympy`, `scipy` e `mpmath` de forma assíncrona enquanto o Metal carrega os pesos.
  - Executa o loop autônomo: modelo gera chamada `kernel(code)` → worker executa em ~2 ms no namespace persistente → retorna resultado compacto `[K#n OK 2.1ms] ...` (com dicas automáticas em caso de erro de sintaxe/SymPy) → re-injeta como mensagem `tool` mantendo ~98–99% de cache KV vivo até a síntese final.
- **`server.py` & `studio.html`:** servidor HTTP multithread stdlib (`_ReuseThreadingHTTPServer` com `allow_reuse_address = True`, zero dependências web externas) compatível com OpenAI/Ollama, usando `threading.Lock` para serializar a GPU Metal, streaming SSE com cancelamento limpo (`cancel_event`) e parsing estrito de chunked encoding limitado a 64 MiB.

---

## 3. Como Portar Esta Arquitetura para Outros Modelos e Hardware

### Portando para Outro Modelo MoE (ex.: DeepSeek-V3/R1, Qwen-MoE, Mixtral)
1. **Substitua `Fv51Api`:** aponte os bindings `dlopen`/`dlsym` para o backend de execução do seu modelo (`llama.cpp` Metal, MLX C++, ou runtime customizado) expondo `prefill_tokens`, `step_token`, `verify_tree` e `commit_tree_path`.
2. **Calibre `M1SpecScheduler`:** meça a curva $T_{\text{ver}}(M)$ para $M \in \{1, 2, 4, 8, 12, 16\}$ no seu chip e atualize os pesos iniciais `w_ratio_[0..3]`, `t1_ema_` e a fórmula `expected_unique_experts(m)` com os seus $(E, K)$ (ex.: $E=64, K=6$ ou $E=8, K=2$).
3. **Adapte `HyperContext-M1`:**
   - Atualize `HN_VOCAB_SIZE` e os IDs dos tokens de papel (`kTokUser`, `kTokModel`, `kTokSys`, `kTokTool`, `kTokEndMsg`).
   - Em `NeutrinoEmbedder`, troque `decode_raw_256()` para ler as 256 primeiras dimensões (ou projeção aleatória fixa) da tabela `embed_tokens` do seu formato de pesos (GGUF / safetensors via `pread` com `F_NOCACHE`).
4. **Ponte de Early-Exit (`Bridge36L`):** se o modelo não for looped, você ainda pode aplicar a mesma regressão Ridge + restauração RMS entre a camada $L_{\text{early}} = \lfloor 0{,}75 L \rfloor$ e a última camada $L$, mantendo a Guarda de Profundidade para ativar todas as camadas em prompts longos ou raciocínio profundo.

### Portando para M2 / M3 / M4 (Pro / Max / Ultra)
- Compile com `make -C native ARCH_FLAGS=-mcpu=native -j8`.
- Em chips com banda de `200–800 GB/s` e `≥ 24 GB` de RAM:
  - Eleve `phys_max_seq` para `32768` ou `65536` e `active_ctx_budget` para `8192–16384`.
  - Aumente o teto `B(M)` em `super_router_moespec` (ex.: `B=24/32/48`), pois a maior banda DRAM tolera mais experts únicos com quase zero latência extra.
  - Em `M1MemoryGovernor::surgical_advise_weights`, amplie o limite de pré-aquecimento se toda a matriz de pesos couber com folga na RAM física.

---

## 4. Checklist de Verificação ao Modificar a Engine

Sempre que alterar código nativo (`native/*.cpp`, `native/*.mm`) ou Python (`engine.py`, `cog_kernel.py`), valide nesta ordem:

```bash
# 1. Compilação limpa sem warnings graves
make -C native clean && make -C native -j4

# 2. Auditoria bit-exata (lossless == oficial) + exec() + velocidade 3 modos
./hyper-neutrino bench

# 3. Auditoria de contexto longo (220K -> 500K -> 1M, 7/7 PASS, Phys RAM <= 1.1 GB)
./hyper-neutrino bench-long

# 4. Teste rápido do coprocessador cognitivo HyperCog-M1
./hyper-neutrino generate --cog -v --effort low --max-tokens 1024 \
  "Calcule a soma exata dos quadrados de 1 a 100 usando kernel e confirme com a formula fechada."
```
