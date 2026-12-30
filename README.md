# ⚡ HyperNeutrino-M1 · Super Engine v3

**Native C++17 / Objective-C++ / Metal 4 / ARM64 NEON inference & agent stack for running [Neutrino-2 (26.4B MoE Looped Reasoning)](https://huggingface.co/FermionResearch/Neutrino-2) locally on a fanless 8 GB Apple Silicon Mac.**

> **Powered by Neutrino-2, Fermion Research.**

<p align="center">
  <img src="media_kit/04_benchmark_overview_m1_8gb.png" alt="HyperNeutrino Super Engine v3 — Apple M1 8 GB Benchmarks" width="100%"/>
</p>

---

## Highlights (Measured on Fanless 2020 MacBook Air M1 · 8 GB RAM · 7-Core GPU)

- **Certainty-Coupled Dual-Gear 48L MoE (`ultra`):** Keeps all **48 layers** active and shifts per-step between **Exact-K8 Precision Gear** on low-margin reasoning decisions and **Sparse-K4 Turbo Gear** on high-certainty continuations — hitting **26.8–30.0 tok/s** on Python coding (up to **34.0 tok/s** with Suffix-64) while preserving **14/16 (87.5%)** on hard formal logic (vs. **15/16** lossless at 16.9 tok/s, and **0/4** in 36-layer early-exit ablation).
- **70.6 tok/s Exact-48L Prefill (`+26.4%` vs C64 · `8.38×` vs Tree-16):** `PREFILL_CHUNK=128` + `FV51_O_K128=1` inside the exact same **5.55 / 5.73 GB** Metal working-set footprint.
- **Sub-Second Multi-Turn KV Cache on 8 GB Macs (`0.28–1.6s` TTFT · `96–99.7%` hit):** Mutual-exclusion **NVMe Slot 0 ↔ RAM Slot 1** swap with `max_seq`-versioned `.fkvsnap` files keeps GPU strictly under **5.66 / 5.73 GB** (down from 24–93s cold prefills).
- **Zero-Overhead On-Demand Greedy Loop Breaker:** Detects exact (`P=4..72`) and near-exact repeating tail cycles at `0 ms` normal overhead (preserving full GPU-argmax speed) and breaks deterministic `temperature=0` loops cleanly using Precision-K8 + temporary logit suppression.
- **HyperContext-M1 (256K → 1M Virtual Paged Context in `≤ 1.01 GB` Phys RAM):** Native C++17 4-signal hybrid retrieval (BM25+, accent/case-folded stems, bigram proximity, 256D NEON SRHT embeddings via `F_NOCACHE pread`) + Submodular Hitting-Set + MMR + 2-Hop expansion + NVMe cold spill.
- **Lazy HyperCog-M1 Coprocessor & Dedicated AI-OS Console (`./hyper-neutrino-os`):** On-demand Python + live web/academic research + SymPy/NumPy/SciPy kernel (`~78 ms` lazy boot, saving ~280 MB RAM vs eager import), `/fast` instant mode, autonomous software builder **`/goal` (HyperGoal-M1 v2 + Live Studio)**, and autonomous researcher **`/study` (HyperScholar-M1)**.

---

## Live 1.0× Real-Time Demo & Captures

All media below was recorded directly on a fanless **8 GB Apple M1 MacBook Air** at **1.0× real wall-clock speed** (exact token arrival timestamps, zero speedup):

- 🎬 **1080p 1.0× Real-Time Demo Video (34.3s, 2.56 MB H.264):** [`media_kit/hyper_neutrino_m1_realtime_demo.mp4`](media_kit/hyper_neutrino_m1_realtime_demo.mp4)
- 📊 **Raw Live Capture Trace:** [`media_kit/demo_capture.json`](media_kit/demo_capture.json)

<table>
  <tr>
    <td width="50%">
      <img src="media_kit/02_python_coding_dual_gear.png" alt="Live Python Coding 29.8 tok/s vs 19.1 Lossless"/>
      <p align="center"><sub><b>Live Python Coding:</b> 29.8 tok/s Dual-Gear 48L vs 19.1 tok/s Lossless (1.56×) · 0.82 GB Phys RAM</sub></p>
    </td>
    <td width="50%">
      <img src="media_kit/03_suffix64_refactor_live.png" alt="Live Suffix-64 Refactoring 29.6 tok/s"/>
      <p align="center"><sub><b>Live Suffix-64 Refactoring:</b> 29.6 tok/s with 48-pass exact <code>sconv</code> rollback</sub></p>
    </td>
  </tr>
  <tr>
    <td colspan="2">
      <img src="media_kit/01_boot_and_kv_cache.png" alt="Boot and 285ms NVMe KV Cache Hit"/>
      <p align="center"><sub><b>Dedicated AI-OS Console:</b> 99.7% NVMe KV cache hit · 285 ms Turn-1 TTFT · 1.37 s Turn-2 TTFT</sub></p>
    </td>
  </tr>
</table>

---

## Architecture

```mermaid
flowchart TB
    subgraph Clients["Interfaces & Autonomous Agents"]
        OS["Dedicated AI-OS Console (hyper_os.py / ./hyper-neutrino-os)"]
        GOAL["HyperGoal-M1 v2 + Live Studio (goal_agent.py / ./hyper-neutrino-goal)"]
        SCHOLAR["HyperScholar-M1 Autonomous Study (scholar.py / ./hyper-neutrino-study)"]
        API["OpenAI-Compatible API + Web Studio (server.py · studio.html)"]
        OC["OpenCode Native Bridge (opencode_bridge.py)"]
    end

    subgraph PyLayer["Python Orchestration (engine.py · cog_kernel.py)"]
        TOK["NeutrinoChatTokenizer + VocabMeta + Escape-Tolerant Tool Parser"]
        COG["Lazy HyperCog-M1: On-Demand Python/Web/SymPy/NumPy Worker (~78 ms boot)"]
        FFI["ctypes C ABI Binding"]
    end

    subgraph Native["libhyper_neutrino_m1.dylib (C++17 · Objective-C++ · ARM64 NEON)"]
        HCTX["HyperContext-M1 (hyper_context.cpp)\n256K–1M Virtual Paging · 256D SRHT · BM25+ · MMR · 2-Hop · NVMe Spill"]
        SCHED["M1SpecScheduler (m1_scheduler.cpp)\nPer-Mode Thermal RLS · Online Platt · Adaptive Tree-16 Branching"]
        SUF["SuffixEngine (suffix_engine.cpp)\n3-Tier Rolling N-Gram (<15µs) · Suffix-64 + 48-Pass sconv Rollback"]
        SAMP["NeonSampler (neon_sampler.cpp)\nARM64 NEON 200K Vocab · Lossless Rejection + On-Demand Loop Breaker"]
        GOV["M1MemoryGovernor (m1_memory_governor.mm)\nSurgical madvise (50.3 MB hot core) · Slot 0↔1 Swap · Mach VM Guard"]
        SMV3["SuperMetalV2/v3 (super_metal_v2.mm)\nDual-Gear 48L MoE (K8↔K4) · Exact-48L Prefill C128 · Full-200K Audit"]
    end

    subgraph Metal4["Apple Silicon Metal 4 Runtime (libfermion_n2.dylib)"]
        GPU["7-Core Metal 4 GPU · k3v2 KV Cache (5.84 KB/tok) · EAGLE-3 v4 Tree-16"]
    end

    OS & GOAL & SCHOLAR & API & OC --> TOK & COG
    TOK --> FFI
    COG <--> FFI
    FFI --> HCTX & SCHED & SUF & SAMP & GOV & SMV3
    HCTX & SCHED & SUF & SAMP & GOV & SMV3 --> GPU
```

---

## Verified Benchmarks (Apple M1 8 GB · 7-Core GPU · 68.25 GB/s DRAM)

### 1. Speed vs. Quality Frontier (Dual-Gear 48L vs. Lossless vs. 36L Early-Exit)

| Mode | Active Depth | Hard Formal Logic | Python Coding | Suffix-64 / Refactor | Prefill (Exact 48L) | GPU / Phys RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lossless` (Official Bit-Exact)** | 48L Exact (`K=8`) | **15/16 (93.8%)** | `16.9–19.1 tok/s` | `15.8–19.1 tok/s` | `70.6 tok/s` | `5.55 GB / 0.83 GB` |
| **`balanced` (48L + MoE-Spec)** | 48L (`K=7, B15/18/36`) | — | `23.2 tok/s` | `26–30 tok/s` | `70.6 tok/s` | `5.55 GB / 0.83 GB` |
| **`ultra` (Super Engine v3 Default)** | **48L Dual-Gear (`K8↔K4`)** | **14/16 (87.5%)** | **`26.8–30.0 tok/s`** | **`29.6–34.0 tok/s`** | **`70.6 tok/s`** | `5.55 GB / 0.82 GB` |
| *Ablation: 36L + Trained Bridge v3* | *36L Early-Exit* | *0/4 (0%)* | *31.4 tok/s* | *35+ tok/s* | *70.6 tok/s* | *5.56 GB / 0.85 GB* |

> **Key research takeaway:** On Neutrino-2's looped transformer architecture, dropping the 3rd pass (`48L → 36L`) collapses hard multi-step logic (`0/4`) even with a norm-preserving residual bridge. Keeping **all 48 layers** and coupling MoE routing sparsity (`K=8 ↔ K=4`) to the per-token top-1/top-2 logit margin achieves nearly identical speed (**29.8 tok/s**) while retaining **87.5%** hard-logic accuracy.

### 2. Multi-Turn KV Cache & 1M-Token Virtual Context (`bench_long_context.py` · 7/7 PASS)

| Scenario | Input → Active GPU | Compression / Hit | Latency / TTFT | Result | Phys RAM / GPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multi-Turn Chat T1 (NVMe Slot 0)** | `736 tok` | **`99.7%` KV hit** | **`285 ms`** *(was 24–37s)* | PASS | `0.92 GB / 5.65 GB` |
| **Multi-Turn Chat T2–T3 (RAM Slot 1)** | `781 → 1,927 tok` | **`94.0–98.6%` KV hit** | **`1.37–1.55 s`** *(was 78–93s)* | PASS | `0.89 GB / 5.62 GB` |
| **NIAH 220K (5 depths: 5%–95%)** | `220,076 → ~2,360 tok` | `~93×` | `18–41 ms` idx / `3–6 ms` ret | **5/5 FOUND** | `0.86–1.02 GB / 5.55 GB` |
| **Multi-Hop 2-Hop 220K (`CryoCore`)** | `220,107 → 2,336 tok` | `94.2×` | `61.8 ms` / `1.7 ms` | **PASS** | `0.92 GB / 5.55 GB` |
| **500K-Token E2E Stress** | `500,055 → 2,388 tok` | `209.4×` | `90.2 ms` / `10.2 ms` | **PASS** | `0.93 GB / 5.55 GB` |
| **1,000,072-Token E2E Stress** | **`1,000,072 → 2,191 tok`** | **`456.4×`** | `223.5 ms` / `19.3 ms` | **PASS** | **`1.01 GB` / 5.55 GB** |

---

## Quick Start

### Prerequisites
- **Apple Silicon Mac** (`M1 / M2 / M3 / M4`, 8 GB+ Unified Memory) with **macOS 14+**
- **Xcode Command Line Tools** (`xcode-select --install`)
- **Fermion Research Neutrino-2** installed via `pip install -U fermion-research` (or `uv tool install fermion-research`) with model weights downloaded via `fermion doctor` / `fermion chat neutrino-2` in `~/.fermion/models/`:
  - `neutrino-2-mac.weights`
  - `neutrino-2-draft-mac-v4.weights` *(optional, enables EAGLE-3 Tree-16)*

### Build & Run

```bash
# 1. Clone and build the native C++17 / Objective-C++ / Metal 4 library
git clone https://github.com/VictorPrudencio18/hyperneutrino.git
cd hyperneutrino
make -C native clean && make -C native -j4
# (On Apple M2/M3/M4: make -C native ARCH_FLAGS=-mcpu=native -j8)

# 2. Launch the Dedicated AI-OS Console (recommended on 8 GB Macs!)
#    Audits RAM/GPU, optionally closes heavy apps (reversible with --restore),
#    locks clocks with caffeinate, and boots Super Engine v3 + HyperCog-M1.
./hyper-neutrino-os

# Inside AI-OS Console:
#   /fast                   -> Instant mode (ultra + effort=none, direct <1s replies)
#   /speed ultra|balanced|lossless
#   /effort none|minimal|low|medium|high
#   /web <query>            -> Parallel multi-source live web search
#   /load <file>            -> Index up to 1M tokens in HyperContext-M1
#   /goal "<objective>"     -> Autonomous multi-file software builder + Live Studio
#   /study "<topic>"        -> Autonomous research & verified Knowledge Book
#   /ctx | /probe | /reset | /restore

# 3. Direct CLI / Web Studio / OpenAI-Compatible API / OpenCode
./hyper-neutrino probe
./hyper-neutrino generate "Implement a thread-safe ring buffer in Python."
./hyper-neutrino studio --ctx 256k --cog         # http://127.0.0.1:8000
./hyper-neutrino opencode --ctx 256k --dir ./my_project

# 4. Run benchmarks & unit tests
./hyper-neutrino bench
./hyper-neutrino bench-long
python3 test_goal_v2.py
```

---

## Documentation

| Document | Description |
| :--- | :--- |
| **[`docs/MANUAL.md`](docs/MANUAL.md)** | Full installation, CLI flags, AI-OS console commands, OpenAI API, Web Studio, OpenCode setup, 8 GB vs 16 GB+ tuning & troubleshooting. |
| **[`docs/MATHEMATICS.md`](docs/MATHEMATICS.md)** | Apple M1 Roofline analysis, Dual-Gear Certainty-Coupled MoE math, lossless speculative rejection sampling, online thermal RLS + Platt calibration, Suffix-64 exact rollback, and HyperContext-M1 retrieval theory. |
| **[`docs/IMPLEMENTATION_GUIDE.md`](docs/IMPLEMENTATION_GUIDE.md)** | Systems engineering blueprint: C ABI boundary (`hn_*`), runtime Metal 4 shader compilation, NEON SIMD 200K sampler, virtual context paging, and porting guide to M2–M4 / other MoE models. |

---

## Repository Layout

```text
hyperneutrino/
├── README.md                         # Overview, live media, architecture & benchmarks
├── LICENSE                           # MIT License (for HyperNeutrino source code)
├── pyproject.toml / requirements.txt # Python package metadata & dependencies
├── hyper-neutrino-os                 # Dedicated Apple Silicon Focus Launcher (AI-OS)
├── hyper-neutrino                    # Portable CLI launcher
├── hyper-neutrino-goal               # Standalone HyperGoal-M1 v2 builder launcher
├── hyper-neutrino-study              # Standalone HyperScholar-M1 study launcher
├── hyper_os.py                       # Dedicated AI-OS RAM/GPU optimizer & interactive console
├── engine.py                         # ctypes C ABI bindings, chat template & robust tool parser
├── cog_kernel.py                     # Lazy HyperCog-M1 Python/Web/SymPy/NumPy coprocessor
├── goal_agent.py / goal_studio.py / goal_analyzer.py / goal_snapshots.py  # HyperGoal-M1 v2
├── scholar.py / knowledge_book.py    # HyperScholar-M1 autonomous research & verified fact book
├── server.py / studio.html           # OpenAI-compatible SSE server & Web Studio UI
├── cli.py / opencode_bridge.py       # CLI & OpenCode native integration
├── verify_and_bench.py / bench_long_context.py / bench_ptbr_*.py / test_*.py
├── media_kit/                        # Live 1.0x real-time 1080p MP4 demo & Retina PNG captures
├── docs/                             # MANUAL.md, MATHEMATICS.md, IMPLEMENTATION_GUIDE.md
└── native/
    ├── Makefile                      # clang++ ARM64 + Metal/Foundation/Accelerate/IOKit build
    ├── hyper_m1.h                    # Stable C ABI (hn_*)
    ├── hyper_engine.mm               # Native orchestrator, Slot 0↔1 KV swap, loop breaker & decode
    ├── super_metal_v2.hpp/.mm        # Metal 4 shaders: Dual-Gear MoE, Full-200K Audit, sconv rollback
    ├── hyper_context.hpp/.cpp        # HyperContext-M1 256K–1M virtual paging engine
    ├── m1_scheduler.hpp/.cpp         # Per-mode thermal RLS, Platt calibration & adaptive branching
    ├── suffix_engine.hpp/.cpp        # 3-tier rolling suffix automaton (<15µs)
    ├── neon_sampler.hpp/.cpp         # ARM64 NEON 200K vocab sampler & lossless verifier
    └── m1_memory_governor.hpp/.mm    # Surgical madvise, Mach VM pressure guard & HW probe
```

---

## License & Attribution

- **HyperNeutrino-M1 source code** in this repository is licensed under the **[MIT License](LICENSE)**.
- **Powered by Neutrino-2, Fermion Research.** Neutrino-2 model weights, draft weights, tokenizers, and `libfermion_n2.dylib` are **not** redistributed in this repository and remain subject to the **[Fermion Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2)** (`pip install fermion-research`).
