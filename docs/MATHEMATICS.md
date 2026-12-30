# Formulação Matemática Completa — HyperNeutrino-M1 (Super Engine v3)

Este documento formaliza rigorosamente todos os modelos matemáticos, algoritmos probabilísticos, teoremas de invariância e equações de hardware implementados na **HyperNeutrino-M1 Super Engine v3**, **HyperContext-M1** e **HyperCog-M1**. Todas as constantes e expressões correspondem exatamente ao código-fonte C++17 / Objective-C++ / Metal 4 em `native/`.

---

## 1. Arquitetura Looped-Core MoE & Análise Roofline no Apple M1

### 1.1 Topologia do Neutrino-2 (26.4B Parâmetros)
O **Neutrino-2** é um Transformer Mixture-of-Experts (MoE) com **recorrência em camadas (Looped Core)**:

- Dimensão oculta: $d = 2304$.
- Vocabulário particionado em 4 tiers de frequência (`T0`–`T3`):
  $$|V| = N_{T0} + N_{T1} + N_{T2} + N_{T3} = 1\,024 + 32\,768 + 65\,536 + 100\,730 = 200\,058.$$
- Estrutura de camadas (`core_start = 6`, `core_end = 18`, `num_passes` $P \in \{2, 3\}$):
  $$\mathbf{h}_{\text{out}} = \mathcal{F}_{\text{tail}}^{(6)} \circ \underbrace{\left(\mathcal{F}_{\text{core}}^{(12)} \circ \dots \circ \mathcal{F}_{\text{core}}^{(12)}\right)}_{P \text{ iterações}} \circ \mathcal{F}_{\text{head}}^{(6)}(\mathbf{e}_x).$$
  - Profundidade padrão ($P=3$): $L_{\text{eff}} = 6 + 3 \times 12 + 6 = 48\text{ camadas}$.
  - Profundidade acelerada ($P=2$): $L_{\text{eff}} = 6 + 2 \times 12 + 6 = 36\text{ camadas}$ (redução exata de $25\%$ no custo computacional e de largura de banda por token).
- Cada camada MoE possui $E = 128$ experts com roteamento esparsamente ativo top-$K$ ($K = 8$ no modelo original).

### 1.2 Análise Roofline na Memória Unificada do Apple M1 (7 GPU Cores)
Medições diretas via `hn_hardware_probe` (`native/m1_memory_governor.mm`):
- Largura de banda sustentada LPDDR4X: $B_{\text{DRAM}} = 58{,}12\text{ GB/s}$.
- Taxa de pico FP16 ALU medida: $F_{\text{FP16}} = 1{,}38\text{ TFLOPS}$.
- Ponto de inflexão aritmético (ridge point):
  $$I^* = \frac{F_{\text{FP16}}}{B_{\text{DRAM}}} = \frac{1{,}38 \times 10^{12}}{58{,}12 \times 10^{9}} \approx 23{,}74\text{ FLOP/byte}.$$

Em decodificação autorregressiva pura ($M = 1$ token por passo), cada multiplicação matriz-vetor lê $W_{\text{active}}$ bytes de pesos para executar $\approx 2$ FLOPs por parâmetro quantizado (~0,5 bytes em 4-bit), gerando intensidade aritmética $I(1) \approx 4\text{ FLOP/byte} \ll I^*$. Logo, o decode é **estritamente memory-bandwidth bound**:

$$T_{\text{step}}(1) \ge \frac{W_{\text{active}}(1)}{B_{\text{DRAM}}}.$$

Com os kernels Metal 4 em Threadgroup SRAM de 32 KB (`shcb` + `MPP_VER=12` + `O_K128=1` + `PREFILL_CHUNK=128`), o runtime atinge $T_1 \approx 64{,}0\text{ ms}$ em 48L exato e $T_1 \approx 46{,}5\text{ ms}$ em 48L Fast-MoE (`K=4`). Para ultrapassar a barreira física de $B_{\text{DRAM}}$ **preservando 100% da profundidade de 48 camadas**, a Super Engine v3 atua simultaneamente sobre três termos da equação de vazão:

$$\text{TPS}_{\text{efetivo}} = \frac{\mathbb{E}[\tau_{\text{aceitos}}(M)]}{T_{\text{draft}}(M) + \dfrac{W_{\text{active}}(M, P, B)}{B_{\text{DRAM}}}},$$

mantendo $P=3$ (48L completo por padrão para máxima inteligência lógica e máxima aceitação EAGLE-3 v4), trocando em 2 nanossegundos entre **Precision Gear (`K=8` exato / `Root=8 B=18/22`)** e **Turbo-48L Gear (`K=4` / `B=9/11`)** conforme a margem real de certeza do token, e maximizando $\mathbb{E}[\tau_{\text{aceitos}}(M)]$ via **Árvore EAGLE-3 com Branching Adaptativo (`W=1` código / `W=2` PT-BR)** + **Suffix-64 ExactRollback**.

---

## 2. Arquitetura Dual-Gear 48L por Certeza & Ponte 2-Tap Opcional (`Bridge36L-v3`)

### 2.1 Comutação Dual-Gear 48L em 2 Nanossegundos (Sem Corrupção de KV!)
A investigação empírica no Apple M1 mostrou que truncar o modelo para 36L ($P=2$) introduz erro angular residual de ~31° mesmo com ponte multi-domínio e reduz em ~40% a taxa de aceitação do rascunho EAGLE-3 (treinado em ativações 48L). Por isso, a **Super Engine v3** mantém **todas as 48 camadas e todos os 48 caches de atenção KV 100% intactos** em `lossless`, `balanced` e `ultra`, alternando dinamicamente apenas os PSOs do roteador MoE entre passos (`2 ns` por troca de ponteiro):

$$\text{Gear}_t = \begin{cases} \text{Precision (48L Exato } K=8\text{ em }M=1,\; \text{Root}=8, B=18/22\text{)}, & t < 4 \;\lor\; m_{t-1} < \tau_m \;\lor\; (\text{verify} \land c_{\text{draft}} < \tau_c), \\ \text{Turbo-48L (}K=4\text{ em }M=1,\; \text{Root}=4, B=9/11\text{)}, & \text{caso contrário.} \end{cases}$$

Onde $m_{t-1} = \ell_{(1)} - \ell_{(2)}$ é a margem exata de logits do passo anterior (`fv51_last_margin`) e $c_{\text{draft}}$ é a confiança do primeiro passo da árvore EAGLE-3. Como ambas as marchas executam todas as 48 camadas de atenção, **a troca passo-a-passo é 100% compatível com o KV cache**!

### 2.2 Ponte Dinâmica 2-Tap Anderson INT8-2S Opcional (`Bridge36L-v3`, `HN_ULTRA_36L=1`)
Para experimentos de profundidade reduzida ($P=2$, 36L), a v3 substitui a antiga ponte 1-tap FP16 (`6,4K` tokens) por um preditor **2-Tap Anderson** que combina $\mathbf{h}_{29}$ (`slot 1`) e $\mathbf{h}_{17}$ (`slot 0`, já presente em `tap_hist`), treinado em **22.652 tokens multi-domínio** e quantizado em **INT8 Dual-Scale por linha** (`native/bridge_36l_v3.bin`, cabeçalho `SNB3V001`, `10,64 MB` — mesma pegada da v2, com fallback automático para `bridge_36l_v2.bin`):

$$\mathbf{y} = (\mathbf{Q}_{29} \odot \mathbf{s}_{29})\,\mathbf{h}_{29} + (\mathbf{Q}_{17} \odot \mathbf{s}_{17})\,\mathbf{h}_{17} + \mathbf{b}, \qquad \hat{\mathbf{h}}_{41} = \frac{\|\mathbf{h}_{29}\|_2 \cdot \rho_{\text{target}}}{\max(\|\mathbf{y}\|_2, 10^{-4})}\,\mathbf{y}.$$

Em validação estrita fora da amostra (`N_val = 3.051`), o cosseno em PT-BR médico saltou de `0,8147 → 0,8739` (`+0,0592`) e o erro L2 global caiu `-8,3%`. Quando `HN_ULTRA_36L=1` está ativo, a engine também mantém a flag `kv_has_36l_positions` para impedir que um turno posterior em 48L reutilize posições KV gravadas em 36L.

---

## 3. Roteamento MoE-Spec de Eixo Duplo (`super_router_moespec`)

### 3.1 O Gargalo dos Experts Únicos em Verificação em Lote ($M > 1$)
Quando um lote especulativo de $M$ tokens é verificado simultaneamente, cada token $t \in \{1,\dots,M\}$ escolhe $K=8$ experts dentre $E=128$. A união de experts distintos ativados na camada é:

$$\mathcal{U}_M = \bigcup_{t=1}^{M} \{e_{t,0}, \dots, e_{t,K-1}\}, \qquad U(M) = |\mathcal{U}_M|.$$

Sob roteamento correlacionado com expoente sublinear empírico calibrado no Apple M1 (`native/m1_scheduler.cpp`):

$$M_{\text{eff}}(M) = 1 + \rho (M - 1)^{0.72} \quad (\rho = 0{,}50), \qquad \mathbb{E}[U(M)] = 128 \left(1 - \left(\frac{120}{128}\right)^{M_{\text{eff}}(M)}\right).$$

Para $M=1$, $U(1) = 8$. Para $M=16$ (Tree-16), $U(16)$ salta para $\sim 29{,}2$ experts únicos ($3{,}65\times$ mais leituras de pesos MoE na DRAM!).

### 3.2 Seleção Competitiva Root-Protected com Ordenação por Peso Real $s_{t,k}$
O kernel Metal `super_router_moespec` (`native/super_metal_v2.mm`) seleciona primeiro os 8 experts exatos por $b_{t,e} = s_{t,e} + \beta_e$, e então **reordena os 8 vencedores pelo peso sigmoide verdadeiro $s_{t,k}$ decrescente** (impedindo descartar um expert dominante cujo viés $\beta_e$ era negativo).

O token raiz $t=0$ trava incondicionalmente seus $K_{\text{root}}$ melhores experts em $\mathcal{S}$ (`K_root = 8` na Precision Gear; `K_root = K` na Turbo/Cruise Gear), enquanto os tokens especulativos $t \ge 1$ competem pelos slots restantes de $B(M)$ ponderados por decaimento causal $\gamma(t) \in \{1{,}8;\; 1{,}2;\; 0{,}75\}$:

$$\Phi_{\text{v3}}(e) = \sum_{t=1}^{M-1} \gamma(t) \sum_{k=0}^{K-1} \mathbb{I}[e_{t,k}=e]\Big(w_{t,k} + 1{,}1\,(2\,\mathbb{I}[k=0] + \mathbb{I}[k=1])\Big).$$

A renormalização dos pesos sobreviventes aplica teto suave $\text{renorm} \le 1{,}85$ para $t \ge 1$ (e exatamente $1{,}0$ para o token raiz $t=0$). Em `M=1` (`super_router_topK_bkt_m1`), os 8 vencedores também são reordenados por peso real $s_k$ antes da seleção Top-K / Top-P cumulativa.

---

## 4. Decodificação Especulativa Lossless, Rejeição Exata & Controlador RLS

### 4.1 Teorema da Preservação Exata da Distribuição Alvo (`NeonSampler::lossless_reject_step`)
Seja $P(\cdot)$ a distribuição exata do modelo alvo após temperatura $T$, nucleus top-$p$ e penalidade CTRL, e $Q(\cdot)$ a distribuição do modelo rascunho (EAGLE-3 ou massa pontual $Q(x)=\mathbb{I}[x=\hat{x}]$ para o Autômato de Sufixos).

**Algoritmo (`native/neon_sampler.cpp`, linhas 306–374):**
1. Amostre $x \sim Q$ e $u \sim \text{Uniform}[0, 1)$ (via PRNG `Xoshiro256**`).
2. Se $u < \min\!\left(1, \frac{P(x)}{Q(x)}\right)$, **aceite** $x$.
3. Caso contrário (**rejeite**), amostre $y \sim P_{\text{res}}$ onde:
   $$P_{\text{res}}(y) = \frac{\max(0, P(y) - Q(y))}{Z}, \qquad Z = \sum_{z \in V} \max(0, P(z) - Q(z)).$$

**Teorema:** *A distribuição marginal de saída $P_{\text{out}}(y)$ é matematicamente idêntica a $P(y)$ para todo $y \in V$.*

**Prova:**
A probabilidade de rejeição total é:
$$\Pr(\text{rejeição}) = \sum_{x \in V} Q(x)\left(1 - \min\!\left(1, \frac{P(x)}{Q(x)}\right)\right) = \sum_{x \in V} \max(0, Q(x) - P(x)).$$
Como $\sum_{z} P(z) = \sum_{z} Q(z) = 1$:
$$\sum_{z \in V} \big(P(z) - Q(z)\big) = 0 \implies \sum_{z \in V} \max(0, P(z) - Q(z)) = \sum_{z \in V} \max(0, Q(z) - P(z)) = Z.$$
Logo $\Pr(\text{rejeição}) = Z$. Portanto, para qualquer $y \in V$:
$$\begin{aligned}
P_{\text{out}}(y) &= \Pr(\text{aceitar } y) + \Pr(\text{rejeição}) \cdot P_{\text{res}}(y) \\
&= Q(y)\min\!\left(1, \frac{P(y)}{Q(y)}\right) + Z \cdot \frac{\max(0, P(y) - Q(y))}{Z} \\
&= \min(P(y), Q(y)) + \max(0, P(y) - Q(y)) = P(y). \quad \blacksquare
\end{aligned}$$

No caso determinístico ($T \le 10^{-5}$), $P(y) = \mathbb{I}[y = \arg\max_z \ell_z]$, reduzindo o teste exatamente à igualdade $\hat{x} = \arg\max_z \ell_z$ (**100% bit-exato**).

### 4.2 Filtragem Esparsa NEON de 200.058 Logits com Erro $< 1{,}52 \times 10^{-8}$
Em vez de aplicar `exp()` sobre todos os 200.058 tokens, `NeonSampler::compute_target_probs` executa uma varredura vetorizada ARM64 NEON 4×4 (`vmaxq_f32` / `vcgtq_f32`, 16 floats por iteração) para extrair apenas o conjunto candidato:

$$\mathcal{C} = \left\{i \in V : \ell_i > \ell_{\max}^{\text{base}} - 18{,}0 \cdot T\right\}.$$

Para qualquer token descartado $j \notin \mathcal{C}$, sua contribuição relativa ao denominador do softmax é limitada superiormente por:

$$\frac{e^{(\ell_j - \ell_{\max})/T}}{1} < e^{-18} \approx 1{,}523 \times 10^{-8} < \varepsilon_{\text{float32}} \approx 1{,}19 \times 10^{-7}.$$

A penalidade de repetição CTRL ($\gamma > 1$) sobre a janela recente de tamanho $W$ é aplicada em $O(W)$ usando marcação por geração (`seen_stamp_[tid] == cur_stamp_`) sem nunca copiar o vetor de 800 KB de logits:

$$\tilde{\ell}_i = \begin{cases} \ell_i / \gamma, & \text{se } \ell_i > 0, \\ \ell_i \cdot \gamma, & \text{se } \ell_i \le 0. \end{cases}$$

### 4.3 Suffix-64 com Auditoria Completa 200K B16 e Rollback Linear $O(1)$
Quando o Autômato de Sufixos 3-Tier (`native/suffix_engine.cpp`, lookup `< 15 µs`, 0 MB GPU) encontra uma correspondência contínua de comprimento $L_{\text{match}} \ge 8$ propondo $k \in [24, 63]$ tokens sem ciclo 6-gram, a engine executa:
1. Registra a posição KV atual $P_0 = \text{kv\_pos}$.
2. Injeta o bloco linear $[x_0, \hat{x}_1, \dots, \hat{x}_k]$ ($M = k+1 \le 64$) via `prefill_tokens` (aproveitando os kernels Metal de alta eficiência aritmética).
3. Executa `audit_prefill_batch_argmax` sobre `pf_hid` em blocos de até 16 tokens usando os kernels nativos completos `T0+T1+T2+T3` (todos os 200.058 tokens), obtendo $a_j = \arg\max_v P(v \mid x_{\le P_0 + j})$.
4. Encontra o maior prefixo contínuo aceito:
   $$n_{\text{acc}} = \max\left\{r \in \{0, \dots, k\} : \forall j < r,\; a_j = \hat{x}_{j+1}\right\}.$$
5. **Teorema de Rollback Linear Causal $O(1)$:** Como a atenção é estritamente causal, as entradas KV gravadas nas posições $P_0, \dots, P_0 + n_{\text{acc}}$ dependem exclusivamente dos tokens aceitos $[x_0, \hat{x}_1, \dots, \hat{x}_{n_{\text{acc}}}]$ e são **bit-a-bit idênticas** às de uma decodificação sequencial. As posições rejeitadas $> P_0 + n_{\text{acc}}$ são descartadas em $0{,}0001\text{ ms}$ simplesmente restaurando o ponteiro $\text{kv\_pos} \leftarrow P_0 + n_{\text{acc}} + 1$ (`rewind_kv_linear`), emitindo ainda o token bônus $a_{n_{\text{acc}}}$.

A confiança das continuações no Autômato de Sufixos usa votação ponderada por recência sobre até 24 ocorrências ordenadas cronologicamente ($r = 0, \dots, m-1$):

$$w_r = 1 + 0{,}18\,r, \qquad c_{\text{vote}} = \frac{\max_v \sum_{r:\,t_r = v} w_r}{\sum_{r=0}^{m-1} w_r}.$$

### 4.4 Controlador RLS Invariante a Temperatura & Calibração de Platt (`M1SpecScheduler`)
Para modelar a razão de latência $R(M, L) = T_{\text{ver}}(M, L) / T_1$ de forma imune a variações térmicas (já que $T_1$ absorve o fator global de clock da GPU via EMA), define-se o vetor de 4 características:

$$\mathbf{x}(M, L) = \begin{bmatrix} \max(0, \hat{U}(M) - 8) \\ M - 1 \\ L / 1024 \\ \mathbb{I}[M > 4] \end{bmatrix}, \qquad \hat{R}(M, L) = \max\!\left(1{,}08,\; 1 + \mathbf{w}^\top \mathbf{x}(M, L)\right).$$

O termo $\mathbb{I}[M > 4]$ modela explicitamente o **joelho de hardware** do kernel Metal 4 MPP `m8` no Apple M1 ($w_3^{(0)} = -0{,}280$). A cada observação real $(y_t = T_{\text{ver}}/T_1 - 1)$, atualiza-se $\mathbf{w}$ por **Mínimos Quadrados Recursivos (RLS)** com fator de esquecimento $\lambda = 0{,}96$:

$$\mathbf{K}_t = \frac{\mathbf{P}_{t-1}\mathbf{x}_t}{\lambda + \mathbf{x}_t^\top \mathbf{P}_{t-1}\mathbf{x}_t}, \qquad \mathbf{w}_t = \text{clip}\!\left(\mathbf{w}_{t-1} + \mathbf{K}_t(y_t - \mathbf{w}_{t-1}^\top \mathbf{x}_t)\right), \qquad \mathbf{P}_t = \frac{1}{\lambda}\left(\mathbf{P}_{t-1} - \mathbf{K}_t (\mathbf{P}_{t-1}\mathbf{x}_t)^\top\right).$$

As probabilidades de aceitação por profundidade $d \in \{0,\dots,15\}$ passam por **calibração logística de Platt online** ($\eta = 0{,}04$, regularização $L_2 = 0{,}05$):

$$\hat{p}_d = \sigma\!\left(a_d \ln\frac{p_d}{1 - p_d} + b_d\right), \qquad a_d \leftarrow a_d - \eta\big((\hat{p}_d - y_d)\,\text{logit}(p_d) + 0{,}05(a_d - 1)\big), \qquad b_d \leftarrow b_d - \eta\big(\hat{p}_d - y_d + 0{,}05\,b_d\big).$$

O comprimento ótimo $K^*$ de especulação maximiza a vazão esperada (tokens emitidos por segundo):

$$\mathbb{E}[\text{tokens}(k)] = 1 + \sum_{j=1}^{k} \prod_{i=1}^{j} \hat{p}_{i-1}, \qquad K^* = \arg\max_{1 \le k \le K_{\max}} \frac{1000 \cdot \mathbb{E}[\text{tokens}(k)]}{\hat{T}_{\text{ver}}(k+1, L) + T_{\text{draft}}}.$$

Se o ganho efetivo wall-vs-wall do EAGLE-3 sobre o baseline $M=1$ cair abaixo de $0{,}94$ por 2 passos consecutivos (ou EMA $< 0{,}72$ com baixa margem), o controlador entra em **Zero-Waste Sleep Mode** (`0 ms` de overhead), acordando após 2–8 tokens ou imediatamente diante de tokens estruturais. A matriz de covariância $\mathbf{P}_t$ mantém sua diagonal limitada ($\le 0{,}25$) e simetrizada, e o rastreamento térmico de $T_1$ é limitado a $\pm 12\%$ por atualização para evitar deriva.

---

## 5. HyperContext-M1: Matemática do Contexto Virtual de 256K até 1M Tokens

### 5.1 Decodificação Neural SRHT 256D Zero-GPU e Eliminação do Efeito Cone
Os embeddings de entrada do Neutrino-2 em `neutrino-2-mac.weights` já são armazenados em espaço rotacionado de Hadamard (SRHT — *Subsampled Randomized Hadamard Transform*), onde a energia semântica é distribuída isotropicamente entre as 2304 coordenadas. Pela propriedade de Johnson–Lindenstrauss do SRHT, truncar para as **primeiras $m = 256$ coordenadas** preserva produtos internos com baixa variância, custando $9\times$ menos I/O e memória!

O `NeutrinoEmbedder` (`native/hyper_context.cpp`) lê sob demanda via `pread()` com `F_NOCACHE` (sem poluir o cache de páginas do macOS) os 4 tiers de quantização:
- **Tier 0 (`Q4`):** tabela Lloyd-Max simétrica de 16 níveis (`kQ4Lut[16]`) com escalas FP16 `s0, s1` por bloco de 128 dims.
- **Tier 1 (`Q3`):** tabela Lloyd-Max de 8 níveis (`kQ3Lut[8]`).
- **Tail (4D Lattice Codebook):** reconstrução exata inline de 4 coordenadas a partir do estado 16-bit $s$ e da LUT `vocab_lut_i8[1024][4]` (`4 KB` no cache L1):
  $$x_1 = ((s \oplus (s \gg 8)) \cdot \text{0x88b5}) \bmod 2^{16}, \qquad x_2 = ((x_1 \oplus (x_1 \gg 7)) \cdot \text{0xdb2d}) \bmod 2^{16},$$
  $$\text{idx} = ((x_2 \gg 9) \oplus x_2) \mathbin{\&} \text{0x3FF}, \qquad \text{rot} = (x_2 \gg 14) \mathbin{\&} 3, \qquad v_c = (-1)^{\text{bit}_{10+c}(x_2)} \cdot \frac{\alpha}{36} \cdot \text{LUT}[\text{idx}][(\text{rot}+c)\bmod 4].$$

Cada página $p$ agrega os top-16 tokens não-numéricos de maior peso $w_t = \text{IDF}(t)\cdot(1 + 0{,}5\ln \text{tf}_{p,t})$, normaliza $\mathbf{u}_p = \mathbf{e}_p / \|\mathbf{e}_p\|_2$, computa a média do corpus $\bar{\mathbf{u}} = \frac{1}{N}\sum_{p=1}^N \mathbf{u}_p$ para **remover o efeito cone anisotrópico dos embeddings de LLMs**, centraliza $\tilde{\mathbf{u}}_p = \mathbf{u}_p - \bar{\mathbf{u}}$, e quantiza em `int8[256]` com escala uniforme $K = 480{,}0$:

$$\mathbf{q}_p = \text{clip}_{[-127, 127]}\!\left(\text{round}\!\left(480 \cdot \frac{\tilde{\mathbf{u}}_p}{\|\tilde{\mathbf{u}}_p\|_2}\right)\right).$$

Como os vetores rotacionados de Hadamard têm desvio-padrão $\approx 1/\sqrt{256} = 0{,}0625$, o produto $480 \times 0{,}0625 = 30$ usa eficientemente a faixa dinâmica de `int8` sem saturação severa, permitindo calcular a similaridade cosseno exata em **ARM64 NEON (`vmull_s8` + `vpadalq_s16`)** em apenas **256 bytes/página**:

$$\cos(\tilde{\mathbf{u}}_q, \tilde{\mathbf{u}}_p) \approx \frac{\langle \mathbf{q}_q, \mathbf{q}_p \rangle_{\text{NEON}}}{480^2}.$$

### 5.2 Fusão Híbrida de 4 Sinais
Dada uma query $Q = \{(t_i, w_i)\}$ extraída automaticamente (com detecção baseada em raridade IDF para distinguir *Question-at-Top* vs *Question-at-Bottom*) e $N$ páginas semânticas com comprimento médio $\bar{L}$:

1. **Sinal 1 — BM25+ Exato de Token BPE** ($k_1 = 1{,}5,\; b = 0{,}75,\; \delta = 0{,}35$):
   $$\text{IDF}(t) = \ln\!\left(\frac{N - \text{df}(t) + 0{,}5}{\text{df}(t) + 0{,}5} + 1\right), \qquad S_{\text{tok}}(p) = \sum_{t \in Q} w_t\,\text{IDF}(t)\left(\frac{\text{tf}_{p,t}(k_1 + 1)}{\text{tf}_{p,t} + k_1(1 - b + b \cdot L_p/\bar{L})} + \delta\right).$$
2. **Sinal 2 — BM25+ de Radicais Normalizados ($S_{\text{stem}}(p)$):** idêntico ao Sinal 1, porém indexado sobre hashes FNV-1a 32-bit de radicais após `NFKD` accent-folding, lowercase e quebra de identificadores `CamelCase` / `snake_case`.
3. **Sinal 3 — Proximidade e Bigramas Invariantes a Stem:**
   $$\text{cov}(p) = \frac{\sum_{k \in Q \cap p} w_k\,\text{IDF}(k)}{\sum_{k \in Q} w_k\,\text{IDF}(k)}, \qquad S_{\text{prox}}(p) = 1{,}8\,\text{cov}(p)^2 \sum_{k \in Q \cap p} w_k\,\text{IDF}(k) + 1{,}6\min(\text{pares}_{\Delta \le 20}, 14) + 2{,}8\min(\text{bigramas}, 8).$$
4. **Sinal 4 — Cosseno Neural NEON 256D:** $S_{\text{sem}}(p) = \max\!\left(0, \frac{\langle \mathbf{q}_q, \mathbf{q}_p \rangle}{480^2}\right)$.

Normalizando cada sinal pelo seu máximo no documento ($\hat{S}_k(p) = S_k(p) / \max_{p'} S_k(p')$), o score final híbrido é:

$$R_1(p) = 0{,}25\,\hat{S}_{\text{tok}}(p) + 0{,}43\,\hat{S}_{\text{stem}}(p) + 0{,}32\,\hat{S}_{\text{prox}}(p) + \omega_{\text{sem}}\,\hat{S}_{\text{sem}}(p) + 0{,}04\max(S_{\text{tok}}(p), S_{\text{stem}}(p)) + 0{,}03\,S_{\text{prox}}(p),$$

onde $\omega_{\text{sem}} = 0{,}24$ quando existem correspondências lexicais e $\omega_{\text{sem}} = 1{,}00$ em consultas puramente semânticas ou cross-linguais (PT↔EN) sem overlap lexical!

### 5.3 Fase A (Hitting-Set Submodular), Fase B (MMR) e Ponte 2-Hop
Para garantir **100% de recall em consultas multi-agulha** mesmo em 1 milhão de tokens:
- **Fase A (Hitting-Set de Entidades Ultra-Raras):** toda chave de query com $1 \le \text{df}(k) \le \max(8, \lfloor N/40 \rfloor)$ tem suas 2 melhores páginas garantidas no pool de candidatos. Um passe guloso cobre todas essas chaves maximizando:
  $$V_{\text{hit}}(p) = \left(\sum_{b \in \mathcal{U}_{\text{rare}}(p) \setminus \mathcal{C}} w_b\right)\cdot\big(1 + 0{,}25\,R_1(p)\big).$$
- **Fase B (MMR com Boost Submodular de Novidade):** para o orçamento restante de páginas primárias, se a página $p$ cobre entidades raras ainda descobertas ($\Delta W(p) > 0$), recebe boost sem penalidade de similaridade; caso contrário, sofre amortecimento MMR quando $\max_{s \in \mathcal{S}} \cos(p, s) > 0{,}85$:
  $$\text{MMR}(p) = \begin{cases} R_1(p)\left(1 + 1{,}65\,\dfrac{\Delta W(p)}{W_{\text{total}}}\right), & \Delta W(p) > 0, \\[8pt] R_1(p)\left(1 - 0{,}35 \max_{s\in\mathcal{S}} \cos(p, s)\right), & \Delta W(p) = 0 \land \max_{s\in\mathcal{S}} \cos(p, s) > 0{,}85. \end{cases}$$
- **Expansão Multi-Hop (2-Hop):** das 6 melhores páginas semente, extraem-se até 14 tokens ponte que **não** estão na query original, têm $2 \le \text{df}(t) \le \max(4, \lfloor N/20 \rfloor)$ e ocorrem em pelo menos uma página não-adjacente ($|p - p_{\text{seed}}| \ge 2$, eliminando falsos auto-bridges do overlap de 32 tokens). Uma segunda rodada de `score_pages_hybrid` preenche até $25\%$ do orçamento de evidência com as páginas ponte.

---

## 6. Orçamento de Memória Unificada & Quantização de KV Cache (`k3v2`)

### 6.1 Pegada de Memória por Token no KV Cache
Em `native/hyper_engine.mm`, o custo medido por token armazenado no KV Cache das camadas de atenção é:

| Modo KV | Bytes / Token | Capacidade para 16.384 tokens | Compressão vs FP16 |
| :--- | :---: | :---: | :---: |
| `fp16` | `32.768 B` (`32,0 KB`) | `536,9 MB` | `1,00×` |
| `k4v2` | `7.040 B` (`6,88 KB`) | `115,3 MB` | `4,65×` |
| **`k3v2`** | **`5.840 B` (`5,70 KB`)** | **`95,7 MB`** *(+ overhead de blocos)* | **`5,61×`** |

### 6.2 Restrição Formal de Working Set em 8 GB
Seja $G_{\text{budget}} = \text{recommendedMaxWorkingSetSize}$ (`5,727 GB` no M1 8 GB) e $G_{\text{alloc}}$ o volume atualmente alocado no Metal. Antes de salvar qualquer snapshot de KV (Slot 0 sistema ou Slot 1 turno), a engine impõe a inequação de segurança:

$$G_{\text{alloc}} + \Delta G_{\text{snap}} + H_{\min} \le G_{\text{budget}}, \qquad H_{\min} = \begin{cases} 192\text{ MiB}, & \text{RAM}_{\text{total}} \le 10\text{ GB}, \\ 96\text{ MiB}, & \text{RAM}_{\text{total}} > 10\text{ GB}. \end{cases}$$

Combinado ao **`surgical_madvise`** (que emite `MADV_WILLNEED` apenas para `< 64 MB` de metadados quentes — codebooks, roteadores, norms e escalas — mantendo os `~4,84 GB` de payloads MoE sob demanda sem `MADV_RANDOM`), o `phys_footprint` cai de `5,30 GB` no runtime oficial para **`0,70–1,01 GB`** mesmo operando em **1.000.072 tokens**.
