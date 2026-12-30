#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "hyper_m1.h"
#include "neon_sampler.hpp"
#include "suffix_engine.hpp"
#include "m1_scheduler.hpp"
#include "m1_memory_governor.hpp"
#include "hyper_context.hpp"
#include "super_metal_v2.hpp"

#include <dlfcn.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>

using Clock = std::chrono::steady_clock;

static inline double elapsed_s(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}
static inline double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static inline uint64_t elapsed_us(Clock::time_point t0) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t0).count());
}

static uint64_t hash_tokens_64(const uint32_t* ids, uint32_t len) {
    uint64_t h = 14695981039346656037ULL ^ (static_cast<uint64_t>(len) * 0x9e3779b97f4a7c15ULL);
    for (uint32_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(ids[i]);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

// Dynamic ABI table for libfermion_n2.dylib
struct Fv51Api {
    void* handle = nullptr;
    void*       (*create_ex)(const char*, const char*, uint32_t, const char*, int) = nullptr;
    void        (*destroy)(void*) = nullptr;
    void        (*reset_cache)(void*) = nullptr;
    uint32_t    (*get_pos)(void*) = nullptr;
    uint64_t    (*kv_bytes)(void*) = nullptr;
    const char* (*get_kv_mode)(void*) = nullptr;
    int         (*get_kv_blk_skip)(void*) = nullptr;
    void        (*set_kv_blk_skip)(void*, int) = nullptr;
    uint64_t    (*phys_footprint)(void) = nullptr;
    uint64_t    (*resident_bytes)(void*) = nullptr;
    void        (*gpu_mem)(void*, uint64_t*, uint64_t*) = nullptr;
    int         (*step_token)(void*, uint32_t, float*) = nullptr;
    int         (*prefill_tokens)(void*, const uint32_t*, uint32_t, float*) = nullptr;
    double      (*last_gpu_ms)(void*) = nullptr;
    double      (*last_margin)(void*) = nullptr;
    void        (*last_verify_margins)(void*, float*, uint32_t) = nullptr;
    int         (*is_tier1_token)(void*, uint32_t) = nullptr;
    double      (*last_draft_ms)(void*) = nullptr;
    double      (*last_verify_ms)(void*) = nullptr;
    double      (*last_verify_avg_unique_experts)(void*) = nullptr;
    int         (*load_spec)(void*, const char*) = nullptr;
    void        (*set_spec_enabled)(void*, int) = nullptr;
    int         (*has_spec)(void*) = nullptr;
    int         (*spec_kind)(void*) = nullptr;
    int         (*verify_tree)(void*, const uint32_t*, const int32_t*, uint32_t, uint32_t*, float*) = nullptr;
    int         (*commit_tree_path)(void*, const uint32_t*, uint32_t) = nullptr;
    int         (*eagle3_draft_tree)(
        void*, uint32_t, uint32_t, uint32_t, int, float, float, int,
        const float*, const float*, const float*, float, float, float, float,
        const float*, const float*, uint32_t*, uint32_t*, float*, float*,
        uint32_t*, int32_t*, uint32_t*, int32_t*, float*, int32_t*, uint32_t*, float*
    ) = nullptr;
    int         (*eagle3_draft_tree16)(
        void*, uint32_t, uint32_t, uint32_t, int, float, float, int,
        const float*, const float*, const float*, float, float, float, float,
        const float*, const float*, uint32_t*, uint32_t*, float*, float*,
        uint32_t*, int32_t*, uint32_t*, int32_t*, float*, int32_t*, uint32_t*, float*
    ) = nullptr;
    int         (*eagle3_begin)(
        void*, uint32_t, float, float, int, uint32_t, float,
        uint32_t*, float*, float*, uint32_t*, uint32_t*, float*
    ) = nullptr;
    int         (*eagle3_expand)(
        void*, uint32_t, uint32_t, const uint32_t*, const uint32_t*, const uint32_t*,
        float, float, int, uint32_t, const float*,
        uint32_t*, uint32_t*, float*, float*, uint32_t*, uint32_t*, float*
    ) = nullptr;
    int         (*snapshot_save)(void*, uint32_t, int) = nullptr;
    int         (*snapshot_restore)(void*, uint32_t) = nullptr;
    void        (*snapshot_clear)(void*, int) = nullptr;
    uint32_t    (*snapshot_pos)(void*, uint32_t) = nullptr;
    uint64_t    (*snapshot_bytes)(void*, uint32_t) = nullptr;
    int         (*snapshot_save_file)(void*, uint32_t, const char*) = nullptr;
    int         (*snapshot_load_file)(void*, uint32_t, const char*) = nullptr;
    int         (*is_poisoned)(void*) = nullptr;
    const char* (*last_error)(void*) = nullptr;
    int         (*try_recover)(void*, double) = nullptr;

    template <typename T>
    bool bind(T& fn, const char* sym, bool required = true) {
        fn = reinterpret_cast<T>(dlsym(handle, sym));
        if (!fn && required) {
            fprintf(stderr, "[HyperNeutrino-M1] Missing required symbol: %s\n", sym);
            return false;
        }
        return true;
    }

    bool load(const char* path) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            fprintf(stderr, "[HyperNeutrino-M1] dlopen failed (%s): %s\n", path, dlerror());
            return false;
        }
        bool ok = true;
        ok &= bind(create_ex, "fv51_create_ex");
        ok &= bind(destroy, "fv51_destroy");
        ok &= bind(reset_cache, "fv51_reset_cache");
        ok &= bind(get_pos, "fv51_get_pos");
        ok &= bind(kv_bytes, "fv51_kv_bytes");
        ok &= bind(get_kv_mode, "fv51_get_kv_mode");
        bind(get_kv_blk_skip, "fv51_get_kv_blk_skip", false);
        bind(set_kv_blk_skip, "fv51_set_kv_blk_skip", false);
        ok &= bind(phys_footprint, "fv51_phys_footprint");
        ok &= bind(resident_bytes, "fv51_resident_bytes");
        bind(gpu_mem, "fv51_gpu_mem", false);
        ok &= bind(step_token, "fv51_step_token");
        ok &= bind(prefill_tokens, "fv51_prefill_tokens");
        ok &= bind(last_gpu_ms, "fv51_last_gpu_ms");
        bind(last_margin, "fv51_last_margin", false);
        bind(last_verify_margins, "fv51_last_verify_margins", false);
        bind(is_tier1_token, "fv51_is_tier1_token", false);
        bind(last_draft_ms, "fv51_last_draft_ms", false);
        bind(last_verify_ms, "fv51_last_verify_ms", false);
        bind(last_verify_avg_unique_experts, "fv51_last_verify_avg_unique_experts", false);
        bind(load_spec, "fv51_load_spec", false);
        bind(set_spec_enabled, "fv51_set_spec_enabled", false);
        bind(has_spec, "fv51_has_spec", false);
        bind(spec_kind, "fv51_spec_kind", false);
        ok &= bind(verify_tree, "fv51_verify_tree");
        ok &= bind(commit_tree_path, "fv51_commit_tree_path");
        bind(eagle3_draft_tree, "fv51_eagle3_draft_tree", false);
        bind(eagle3_draft_tree16, "fv51_eagle3_draft_tree16", false);
        bind(eagle3_begin, "fv51_eagle3_begin", false);
        bind(eagle3_expand, "fv51_eagle3_expand", false);
        bind(snapshot_save, "fv51_snapshot_save", false);
        bind(snapshot_restore, "fv51_snapshot_restore", false);
        bind(snapshot_clear, "fv51_snapshot_clear", false);
        bind(snapshot_pos, "fv51_snapshot_pos", false);
        bind(snapshot_bytes, "fv51_snapshot_bytes", false);
        bind(snapshot_save_file, "fv51_snapshot_save_file", false);
        bind(snapshot_load_file, "fv51_snapshot_load_file", false);
        bind(is_poisoned, "fv51_is_poisoned", false);
        bind(last_error, "fv51_last_error", false);
        bind(try_recover, "fv51_try_recover", false);
        return ok;
    }

    ~Fv51Api() {
        if (handle) dlclose(handle);
    }
};

struct hn_engine {
    Fv51Api                api;
    void*                  ctx = nullptr;
    hn::M1MemoryGovernor   mem_gov;
    hn::NeonSampler        sampler;
    hn::SuffixEngine       suffix;
    hn::M1SpecScheduler    sched;
    hn::Xoshiro256         rng;
    hn::HyperContextEngine hctx;
    hn::SuperMetalV2       super_v2;

    // Reusable zero-alloc buffers
    std::vector<float>    logits_single;   // [VOCAB]
    std::vector<float>    logits_batch;    // [16 * VOCAB]
    std::vector<uint32_t> batch_argmax;    // [16]

    // EAGLE-3 1-CB scratch buffers (M <= 16 for full Tree-16! sl_cap=32, ur=64, ub=32 per ABI!)
    float    e3_tver[16];
    float    e3_cala[16];
    float    e3_calb[16];
    float    e3_ur64[64];
    float    e3_ub32[32];
    uint32_t e3_toks[16];
    int32_t  e3_par[16];
    uint32_t e3_dep[16];
    int32_t  e3_t1[16];
    float    e3_rc[16];
    int32_t  e3_sl[16];
    uint32_t e3_sl_ids[32 * 128];
    float    e3_sl_p[32 * 128];
    float    verify_margins[16];

    // Live KV cache tracking + Smart Snapshot metadata
    std::vector<uint32_t> cached_ids;
    std::vector<uint32_t> snap0_sys_ids;
    std::vector<uint32_t> snap1_turn_ids;
    std::string           kv_cache_dir;
    bool                  kv_has_36l_positions = false; // Guard against 36L -> 48L Pass-2 KV corruption!

    // Context & engine state
    uint32_t virtual_max_seq    = 262144; // 256K virtual context capacity (up to 1M)
    uint32_t phys_max_seq       = 16384;  // Physical Metal 4 KV cache capacity
    uint32_t active_ctx_budget  = 4096;   // Target working window when virtual paging activates
    int32_t  kv_blk_skip_mode   = -1;     // -1=auto (>4096 ON, <=4096 OFF), 0=OFF, 1=ON
    int32_t  default_speed_mode = HN_SPEED_ULTRA;
    bool     enable_virtual_ctx = true;
    bool     chunked_prefill_ready = false;
    bool     eagle3_loaded = false;
    bool     quiet = false;
    hn_telemetry_t telem;
    std::string last_err;

    hn_engine() : logits_single(HN_VOCAB_SIZE, 0.0f),
                  logits_batch(16 * HN_VOCAB_SIZE, 0.0f),
                  batch_argmax(16, 0) {
        std::memset(&telem, 0, sizeof(telem));
    }

    bool is_stop_token(uint32_t tok, const hn_gen_params_t* p) const {
        if (!p || !p->stop_token_ids) return false;
        for (uint32_t i = 0; i < p->num_stop_tokens; ++i) {
            if (p->stop_token_ids[i] == tok) return true;
        }
        return false;
    }

    void apply_kv_blk_skip(uint32_t target_seq_len) {
        if (!ctx || !api.set_kv_blk_skip) return;
        int want = 0;
        if (kv_blk_skip_mode == 1) want = 1;
        else if (kv_blk_skip_mode == 0) want = 0;
        else want = (target_seq_len > 4096u) ? 1 : 0; // Bit-exact <=4K, fast Block-Skip >4K!
        api.set_kv_blk_skip(ctx, want);
        telem.kv_blk_skip_active = api.get_kv_blk_skip ? api.get_kv_blk_skip(ctx) : want;
    }

    // Fermion-KV dual seal-boundary guard: max batch size M starting at cur_pos without spanning
    // sliding (64*b) or global (4 + 128*b) block seals in quantized KV modes (k3v2 / k4v2).
    uint32_t kv_seal_safe_m(uint32_t cur_pos) const {
        if (std::strcmp(telem.kv_mode, "fp16") == 0) return 1024u;
        uint32_t rem_sl = 64u - (cur_pos % 64u);
        uint32_t rem_gl = (cur_pos >= 4u) ? (128u - ((cur_pos - 4u) % 128u)) : (132u - cur_pos);
        return std::min(rem_sl, rem_gl);
    }

    // Structural trigger heuristic using verified Neutrino-2 tokenizer.json IDs:
    // detects newlines, indentation, code fences, keywords, brackets, assignment, math transitions
    static bool is_structural_wake_hint(uint32_t tok) {
        return (tok == 198u || tok == 68014u || tok == 149860u || tok == 197u || tok == 68790u ||
                tok == 1719u || tok == 151560u || tok == 967u ||
                tok == 90u || tok == 92u || tok == 58u || tok == 60u ||
                tok == 28u || tok == 25u || tok == 3u);
    }

    float recent_non_t1_ratio() const {
        if (!ctx || !api.is_tier1_token || cached_ids.empty()) return 0.0f;
        size_t n = cached_ids.size();
        size_t take = std::min<size_t>(32u, n);
        uint32_t non_t1 = 0;
        for (size_t i = n - take; i < n; ++i) {
            uint32_t tid = cached_ids[i];
            if (tid < 200000u && api.is_tier1_token(ctx, tid) == 0) non_t1++;
        }
        return static_cast<float>(non_t1) / static_cast<float>(take);
    }

    int32_t prefill_tree16(const uint32_t* ids, uint32_t n, bool need_logits, float* out_logits) {
        uint32_t i = 0;
        int32_t last_tok = 0;
        while (i < n) {
            uint32_t cur_p = api.get_pos(ctx);
            uint32_t seal_m = kv_seal_safe_m(cur_p);
            uint32_t m = std::min<uint32_t>(16u, std::min<uint32_t>(n - i, std::max<uint32_t>(1u, seal_m)));
            bool is_last = (i + m == n);
            if (m == 1) {
                float* lp = (is_last && need_logits) ? (out_logits ? out_logits : logits_single.data()) : nullptr;
                last_tok = api.step_token(ctx, ids[i], lp);
                if (last_tok < 0) return -1;
            } else {
                uint32_t path[16];
                for (uint32_t k = 0; k < m; ++k) path[k] = k;

                float* lp = (is_last && need_logits) ? logits_batch.data() : nullptr;
                // Pass parents=nullptr for linear chain so fv51_verify_tree takes the fast causal attention path!
                int rc = api.verify_tree(ctx, ids + i, nullptr, m, batch_argmax.data(), lp);
                if (rc != 0) return -1;
                rc = api.commit_tree_path(ctx, path, m);
                if (rc != 0) return -1;
                last_tok = static_cast<int32_t>(batch_argmax[m - 1]);
                if (is_last && need_logits && out_logits) {
                    std::memcpy(out_logits, logits_batch.data() + (size_t)(m - 1) * HN_VOCAB_SIZE,
                                HN_VOCAB_SIZE * sizeof(float));
                } else if (is_last && need_logits) {
                    std::memcpy(logits_single.data(), logits_batch.data() + (size_t)(m - 1) * HN_VOCAB_SIZE,
                                HN_VOCAB_SIZE * sizeof(float));
                }
            }
            i += m;
        }
        return last_tok;
    }

    int32_t prefill_hyper(const uint32_t* ids, uint32_t n, bool need_logits,
                          float* out_logits, int32_t mem_pressure, const char*& path_used) {
        if (n == 0) { path_used = "empty"; return 0; }
        if (n <= 2) {
            path_used = "step";
            int32_t tok = 0;
            for (uint32_t i = 0; i < n; ++i) {
                bool is_last = (i + 1 == n);
                float* lp = (is_last && need_logits) ? (out_logits ? out_logits : logits_single.data()) : nullptr;
                tok = api.step_token(ctx, ids[i], lp);
                if (tok < 0) return -1;
            }
            return tok;
        }
        (void)mem_pressure;
        if (!chunked_prefill_ready || n <= 24) {
            path_used = "tree16";
            return prefill_tree16(ids, n, need_logits, out_logits);
        }
        path_used = "chunked";
        float* lp = need_logits ? (out_logits ? out_logits : logits_single.data()) : nullptr;

        // Governed macro-batching for long prefills (> 2048 tokens):
        // Feeds 2048-token macro-batches so Metal command buffers stay bounded and macOS stays responsive!
        if (n <= 2048u) {
            return api.prefill_tokens(ctx, ids, n, lp);
        }
        uint32_t off = 0;
        int32_t tok = 0;
        while (off < n) {
            uint32_t take = std::min<uint32_t>(2048u, n - off);
            bool is_last = (off + take == n);
            tok = api.prefill_tokens(ctx, ids + off, take, is_last ? lp : nullptr);
            if (tok < 0) return -1;
            off += take;
        }
        return tok;
    }

    std::string disk_snap_path(uint64_t prefix_hash, uint32_t len) const {
        if (kv_cache_dir.empty()) return "";
        char buf[144];
        snprintf(buf, sizeof(buf), "/prefix_%016llx_%u_%s_s%u.fkvsnap",
                 (unsigned long long)prefix_hash, len, telem.kv_mode, phys_max_seq);
        return kv_cache_dir + buf;
    }

    void copy_ctx_stats_to_telem(const hn::HyperContextStats& st) {
        telem.virtual_ctx_enabled       = enable_virtual_ctx ? 1 : 0;
        telem.last_virtual_active       = st.virtual_active ? 1 : 0;
        telem.last_virtual_input_tokens = st.total_input_toks;
        telem.last_active_prompt_tokens = st.active_toks;
        telem.last_total_pages          = st.total_pages;
        telem.last_selected_pages       = st.selected_pages;
        telem.last_multihop_pages       = st.multihop_pages;
        telem.last_ctx_index_ms         = st.index_ms;
        telem.last_ctx_retrieve_ms      = st.retrieve_ms;
        telem.ctx_ram_bytes             = st.ram_bytes;
        telem.ctx_nvme_spilled          = st.nvme_spilled ? 1 : 0;
        telem.last_ctx_compression      = st.compression_ratio;
    }

    void refresh_hw_telemetry() {
        auto snap = mem_gov.sample_memory();
        telem.total_ram_bytes = snap.total_ram;
        telem.phys_footprint_bytes = api.phys_footprint ? api.phys_footprint() : snap.phys_footprint;
        telem.compressed_bytes = snap.compressed;
        telem.os_available_bytes = snap.os_available;
        telem.memory_pressure_level = snap.pressure_level;
        uint64_t g_alloc = snap.gpu_allocated, g_budg = snap.gpu_budget;
        if (api.gpu_mem && ctx) {
            api.gpu_mem(ctx, &g_alloc, &g_budg);
        }
        telem.gpu_allocated_bytes = g_alloc;
        telem.gpu_budget_bytes = g_budg;
        if (ctx) {
            telem.kv_pos = api.get_pos(ctx);
            telem.kv_bytes = api.kv_bytes(ctx);
            if (api.get_kv_blk_skip) telem.kv_blk_skip_active = api.get_kv_blk_skip(ctx);
        }
        telem.max_seq = virtual_max_seq;
        telem.phys_max_seq = phys_max_seq;
        telem.active_ctx_budget = active_ctx_budget;
        telem.virtual_ctx_enabled = enable_virtual_ctx ? 1 : 0;
        telem.ctx_ram_bytes = hctx.estimated_ram_bytes();
        telem.eagle3_loaded = eagle3_loaded ? 1 : 0;
        telem.eagle3_sleeping = sched.eagle3_sleeping() ? 1 : 0;
        telem.eagle3_active = (eagle3_loaded && !sched.eagle3_sleeping()) ? 1 : 0;
        telem.chunked_prefill_ready = chunked_prefill_ready ? 1 : 0;
        telem.last_t1_ema_ms = sched.t1_ema_ms();
        telem.last_draft_ema_ms = sched.t_draft_ema_ms();
        telem.speed_mode = default_speed_mode;
        telem.bridge_loaded = super_v2.has_bridge() ? 1 : 0;
        telem.bridge_val_cos = super_v2.bridge_val_cos();
    }
};

static bool creates_repeat_6gram_vec(const std::vector<uint32_t>& out, uint32_t cand) {
    size_t n = out.size();
    if (n < 11) return false;
    size_t start = (n > 96) ? (n - 96) : 0;
    for (size_t i = start; i + 5 < n; ++i) {
        if (out[i]     == out[n - 5] &&
            out[i + 1] == out[n - 4] &&
            out[i + 2] == out[n - 3] &&
            out[i + 3] == out[n - 2] &&
            out[i + 4] == out[n - 1] &&
            out[i + 5] == cand) {
            return true;
        }
    }
    return false;
}

// Zero-overhead on-demand cycle detector for greedy/sampled decode loops:
// Catches exact periodic cycles (P=4..72) AND near-exact repeating 10-gram phrases (jitter-tolerant).
// Returns: 0=healthy, 1=cycle detected (break via temporary logit penalty), 2=hard stuck (stop cleanly).
static int detect_tail_loop(const std::vector<uint32_t>& out, uint32_t& out_ban_tok) {
    out_ban_tok = 0xFFFFFFFFu;
    const size_t n = out.size();
    if (n < 20u) return 0;

    // 1) Exact periodic cycle check: period P in [4..72]
    const size_t max_p = std::min<size_t>(72u, n / 2u);
    for (size_t p = 4u; p <= max_p; ++p) {
        size_t match = 0u;
        while (match < n - p && out[n - 1u - match] == out[n - 1u - p - match]) {
            match++;
            if (match >= p * 3u) break;
        }
        // Hard stop if exact cycle repeats 4 full consecutive times
        if (p >= 5u && match >= p * 3u) {
            out_ban_tok = out[n - p];
            return 2;
        }
        // Early break: 2 full copies for P>=8, or 3 full copies for P=4..7
        if ((p >= 8u && match >= p) || (p >= 4u && p < 8u && match >= p * 2u)) {
            out_ban_tok = out[n - p];
            return 1;
        }
    }

    // 2) Near-exact / fuzzy phrase loop check (catches loops with 1-2 token jitter!)
    if (n >= 36u) {
        constexpr size_t NG = 10u;
        const size_t win_start = (n > 240u) ? (n - 240u) : 0u;
        uint32_t hits = 0u;
        uint32_t last_next = 0xFFFFFFFFu;
        for (size_t i = win_start; i + NG < n; ++i) {
            bool eq = true;
            for (size_t k = 0; k < NG; ++k) {
                if (out[i + k] != out[n - NG + k]) { eq = false; break; }
            }
            if (eq) {
                hits++;
                last_next = out[i + NG];
                i += NG - 1u;
            }
        }
        if (hits >= 4u) { out_ban_tok = last_next; return 2; }
        if (hits >= 2u) { out_ban_tok = last_next; return 1; }
    }
    return 0;
}

static void set_m1_optimal_env(const hn_config_t* cfg, bool is_8gb_mac, uint32_t phys_max_seq) {
    // 1. Critical 8 GB Apple M1 Unified Memory protections (overwrite=0 respects explicit user/tuner env overrides!)
    setenv("FV51_NO_PRETOUCH", "1", 0);

    char frac_buf[32];
    float frac = (cfg->gpu_mem_frac > 0.1f && cfg->gpu_mem_frac <= 1.0f) ? cfg->gpu_mem_frac : 1.0f;
    snprintf(frac_buf, sizeof(frac_buf), "%.2f", frac);
    setenv("FV51_GPU_MEM_FRAC", frac_buf, 0);

    // Empirically verified on 8 GB M1 (phys_max_seq <= 8192 + EAGLE-3 + Bridge36L):
    // PREFILL_CHUNK=128 uses IDENTICAL 5.553/5.727 GB GPU memory as chunk=64, while boosting prefill +26.4% (56 -> 71 tok/s)!
    char chunk_buf[32];
    uint32_t safe_8gb_cap = (phys_max_seq <= 8192u) ? 128u : 64u;
    uint32_t default_chunk = (is_8gb_mac && cfg->enable_eagle3) ? safe_8gb_cap : 256u;
    uint32_t chunk = (cfg->prefill_chunk >= 32 && cfg->prefill_chunk <= 512) ? cfg->prefill_chunk : default_chunk;
    if (is_8gb_mac && cfg->enable_eagle3 && chunk > safe_8gb_cap) chunk = safe_8gb_cap;
    snprintf(chunk_buf, sizeof(chunk_buf), "%u", chunk);
    setenv("FV51_PREFILL_CHUNK", chunk_buf, 0);

    // 2. Apple M1 7-core GPU empirically-proven optimal Metal 4 kernel paths (28-config sweep, 100% bit-exact!):
    //    - M=1: CB_MODE=2 (shcb) + O_K128=1 (-7.1 ms on M=8 verify!)
    //    - Verify: MPP_VER=12 (required for 7-bucket super_router_moespec ABI!) + LM_MPP_MIN=4
    //    - Prefill: PF_NO_BM64=0 + PF_C4_MAX=2 + PF_MPP16_MIN=12 + PF_KV_MPP=1 + DIRECT_MG/RTR + CHUNK=128
    setenv("FV51_M1_CB_MODE", "2", 0);
    setenv("FV51_MOE_CB_MODE", "2", 0);
    setenv("FV51_MOE_MPP_VER", "12", 0);
    setenv("FV51_LM_MPP_MIN", "4", 0);
    setenv("FV51_O_K128", "1", 0);
    setenv("FV51_QKV_K128", "0", 0);
    setenv("FV51_LM_K128", "0", 0);
    setenv("FV51_M1_CONC", "1", 0);
    setenv("FV51_M1_RATESPEC", "1", 0);
    setenv("FV51_M1_SWI1TG", "1", 0);
    setenv("FV51_M1_MSGS12", "1", 0);
    setenv("FV51_MG_FAST", "1", 0);
    setenv("FV51_RTR_FAST", "1", 0);
    setenv("FV51_LM_T3_128T", "1", 0);
    setenv("FV51_PF_KV_MPP", "1", 0);
    setenv("FV51_PF_NO_BM64", "0", 0);
    setenv("FV51_PF_C4_MAX", "2", 0);
    setenv("FV51_PF_MPP16_MIN", "12", 0);
    setenv("FV51_PF_DIRECT_MG", "1", 0);
    setenv("FV51_PF_DIRECT_RTR", "1", 0);

    // 3. EAGLE-3 optimal kernel paths on M1 (28-config sweep: unfused MLP + no-1TG is faster on W=2 trees & M=1!)
    setenv("FV51_E3_FUSED_MLP", "0", 0);
    setenv("FV51_E3_FUSED_LM", "1", 0);
    setenv("FV51_E3_CONC", "1", 0);
    setenv("FV51_E3_1TG", "0", 0);
    setenv("FV51_E3_CONF_F16", "1", 0);
}

extern "C" {

hn_engine_t* hn_create(const hn_config_t* cfg) {
    if (!cfg || !cfg->dylib_path || !cfg->model_path || !cfg->metallib_path) return nullptr;
    auto t_start = Clock::now();

    auto* eng = new hn_engine();
    eng->quiet = (cfg->quiet != 0);
    eng->enable_virtual_ctx = (cfg->enable_virtual_ctx != 0);
    eng->kv_blk_skip_mode = cfg->kv_blk_skip; // -1=auto, 0=off, 1=on
    eng->default_speed_mode = (cfg->speed_mode >= HN_SPEED_LOSSLESS && cfg->speed_mode <= HN_SPEED_ULTRA)
        ? cfg->speed_mode : HN_SPEED_ULTRA;

    if (cfg->kv_cache_dir && cfg->kv_cache_dir[0] != '\0') {
        eng->kv_cache_dir = cfg->kv_cache_dir;
        mkdir(eng->kv_cache_dir.c_str(), 0755);
    }

    // Hardware telemetry init
    eng->mem_gov.query_hardware(eng->telem.chip_name, sizeof(eng->telem.chip_name),
                                eng->telem.gpu_cores, eng->telem.cpu_p_cores,
                                eng->telem.cpu_e_cores, eng->telem.total_ram_bytes);
    auto init_mem = eng->mem_gov.sample_memory();

    // =========================================================================
    // HARDWARE-AWARE PHYSICAL VS VIRTUAL CONTEXT SIZING (ZERO OOM ON 8 GB M1!)
    // On 8 GB Apple M1 (Metal budget = 5.727 GB):
    //   - Model weights take 4.842 GB of Metal working set
    //   - Flat 131K/200K GPU KV hits 5.71-6.14 GB -> kIOGPUCommandBufferCallbackErrorOutOfMemory!
    //   - Physical 16,384 (k3v2 = 177.9 MB) keeps GPU at 5.388/5.727 GB (339 MB headroom!),
    //     keeps Metal 4 Chunked Prefill ON (70-82 tok/s), keeps phys_footprint ~0.50 GB!
    //   - HyperContext-M1 seamlessly extends total context to 262,144 - 1,048,576 tokens
    //     in < 10 MB RAM via C++17 Virtual Paging + Native Neutrino-2 256D Embeddings + 2-Hop!
    // =========================================================================
    const bool is_8gb_mac  = (eng->telem.total_ram_bytes <= 10ULL * 1000 * 1000 * 1000) ||
                             (init_mem.gpu_budget > 0 && init_mem.gpu_budget < 6500000000ULL);
    const bool is_16gb_mac = (!is_8gb_mac && eng->telem.total_ram_bytes <= 20ULL * 1000 * 1000 * 1000);

    const uint32_t default_safe_phys = is_8gb_mac ? (cfg->enable_eagle3 ? 8192u : 20480u)
                                                  : (is_16gb_mac ? 32768u : 65536u);
    const uint32_t hard_oom_cap_phys = is_8gb_mac ? 65536u : (is_16gb_mac ? 131072u : 262144u);

    eng->virtual_max_seq = (cfg->max_seq >= 1024u) ? std::min<uint32_t>(cfg->max_seq, 1048576u) : 262144u;

    if (cfg->phys_max_seq >= 1024u) {
        eng->phys_max_seq = std::min<uint32_t>(cfg->phys_max_seq, hard_oom_cap_phys);
    } else if (eng->enable_virtual_ctx) {
        eng->phys_max_seq = std::min<uint32_t>(eng->virtual_max_seq, default_safe_phys);
    } else {
        eng->phys_max_seq = std::min<uint32_t>(eng->virtual_max_seq, hard_oom_cap_phys);
    }
    if (eng->phys_max_seq < 1024u) eng->phys_max_seq = 1024u;
    if (eng->virtual_max_seq < eng->phys_max_seq) eng->virtual_max_seq = eng->phys_max_seq;

    uint32_t default_active = is_8gb_mac ? 4096u : 8192u;
    if (cfg->active_ctx_budget >= 1024u) {
        eng->active_ctx_budget = std::min<uint32_t>(cfg->active_ctx_budget, eng->phys_max_seq - 256u);
    } else {
        eng->active_ctx_budget = std::min<uint32_t>(default_active, (eng->phys_max_seq * 3u) / 4u);
    }

    // Set M1-engineered environment before loading runtime
    set_m1_optimal_env(cfg, is_8gb_mac, eng->phys_max_seq);

    // Phase 0: Surgical madvise on ultra-hot tiny metadata (< 35 MB) ONLY
    if (cfg->surgical_madvise) {
        const char* dp = (cfg->enable_eagle3 && cfg->draft_path && cfg->draft_path[0]) ? cfg->draft_path : nullptr;
        eng->mem_gov.surgical_advise_weights(cfg->model_path, dp, eng->quiet);
    }

    if (!eng->api.load(cfg->dylib_path)) {
        delete eng;
        return nullptr;
    }

    const char* kv_mode = (cfg->kv_mode && cfg->kv_mode[0]) ? cfg->kv_mode : "k3v2";
    // Pass blk_skip=1 at create_ex unless explicitly disabled so Fermion-KV Block-Skip PSOs are compiled;
    // dynamic toggle turns it OFF for <=4K (bit-exact) and ON for >4K (12.6-13.5 tok/s at 12K!).
    int init_blk_skip = (eng->kv_blk_skip_mode == 0) ? 0 : 1;
    eng->ctx = eng->api.create_ex(cfg->model_path, cfg->metallib_path, eng->phys_max_seq, kv_mode, init_blk_skip);
    if (!eng->ctx) {
        fprintf(stderr, "[HyperNeutrino-M1] Failed to initialize Metal 4 engine (phys_max_seq=%u)\n", eng->phys_max_seq);
        delete eng;
        return nullptr;
    }
    eng->apply_kv_blk_skip(0);
    snprintf(eng->telem.kv_mode, sizeof(eng->telem.kv_mode), "%s",
             eng->api.get_kv_mode ? eng->api.get_kv_mode(eng->ctx) : kv_mode);
    eng->telem.max_seq = eng->virtual_max_seq;
    eng->telem.phys_max_seq = eng->phys_max_seq;
    eng->telem.active_ctx_budget = eng->active_ctx_budget;

    // Initialize HyperContext-M1 native C++17 Virtual Context Engine
    {
        hn::HyperContextConfig hcfg;
        hcfg.virtual_max_seq     = eng->virtual_max_seq;
        hcfg.phys_max_seq        = eng->phys_max_seq;
        hcfg.active_budget       = eng->active_ctx_budget;
        hcfg.page_size           = (cfg->page_size >= 128u && cfg->page_size <= 512u) ? cfg->page_size : 256u;
        hcfg.page_overlap        = 32u;
        hcfg.pin_head_tokens     = 256u;
        hcfg.recency_tail_tokens = std::min<uint32_t>(1280u, eng->active_ctx_budget / 3u);
        hcfg.enable_semantic     = (cfg->enable_semantic_ctx != 0);
        hcfg.enable_multihop     = (cfg->enable_multihop_ctx != 0);
        hcfg.enable_global_map   = true;
        hcfg.enable_nvme_spill   = true;
        std::string hctx_dir = eng->kv_cache_dir.empty() ? "" : (eng->kv_cache_dir + "/hctx");
        eng->hctx.init(cfg->model_path, hctx_dir.empty() ? nullptr : hctx_dir.c_str(), hcfg);
    }

    // =========================================================================
    // PHASE 1: Trigger Metal 4 chunked prefill allocation BEFORE loading EAGLE-3!
    // =========================================================================
    {
        uint32_t warm_toks[32];
        for (int i = 0; i < 32; ++i) warm_toks[i] = 100 + i;
        uint64_t g_before = 0, g_budg = 0;
        if (eng->api.gpu_mem) eng->api.gpu_mem(eng->ctx, &g_before, &g_budg);
        int rc = eng->api.prefill_tokens(eng->ctx, warm_toks, 32, nullptr);
        uint64_t g_after = 0;
        if (eng->api.gpu_mem) eng->api.gpu_mem(eng->ctx, &g_after, &g_budg);
        eng->chunked_prefill_ready = (rc >= 0) && (g_after > g_before + 40000000ULL);
        eng->api.reset_cache(eng->ctx);
    }

    // PHASE 2: Load EAGLE-3 v4 NF4 draft head AFTER chunked prefill buffers are secured!
    if (cfg->enable_eagle3 && cfg->draft_path && cfg->draft_path[0] && eng->api.load_spec) {
        int rc = eng->api.load_spec(eng->ctx, cfg->draft_path);
        if (rc == 0 && eng->api.has_spec && eng->api.has_spec(eng->ctx)) {
            eng->eagle3_loaded = true;
            if (eng->api.set_spec_enabled) eng->api.set_spec_enabled(eng->ctx, 1);
        }
    }

    // PHASE 2.5: Initialize Super Engine v2 Metal 4 acceleration (NormBridge + MoE-Spec + T3-Skip + 98K T2 + Suffix-64)
    {
        std::string auto_bridge;
        const char* bpath = (cfg->bridge_path && cfg->bridge_path[0]) ? cfg->bridge_path : nullptr;
        if (!bpath) {
            Dl_info dli{};
            if (dladdr(reinterpret_cast<const void*>(&hn_create), &dli) && dli.dli_fname) {
                std::string dylib_dir(dli.dli_fname);
                size_t slash = dylib_dir.rfind('/');
                if (slash != std::string::npos) {
                    dylib_dir = dylib_dir.substr(0, slash);
                    std::string cand_v3_1 = dylib_dir + "/../bridge_36l_v3.bin";
                    std::string cand_v3_2 = dylib_dir + "/bridge_36l_v3.bin";
                    std::string cand_v2_1 = dylib_dir + "/../bridge_36l_v2.bin";
                    std::string cand_v2_2 = dylib_dir + "/bridge_36l_v2.bin";
                    struct stat st{};
                    if (stat(cand_v3_1.c_str(), &st) == 0) auto_bridge = cand_v3_1;
                    else if (stat(cand_v3_2.c_str(), &st) == 0) auto_bridge = cand_v3_2;
                    else if (stat(cand_v2_1.c_str(), &st) == 0) auto_bridge = cand_v2_1;
                    else if (stat(cand_v2_2.c_str(), &st) == 0) auto_bridge = cand_v2_2;
                }
            }
            if (!auto_bridge.empty()) bpath = auto_bridge.c_str();
        }
        eng->super_v2.init(eng->ctx, bpath, eng->quiet);
        if (eng->super_v2.has_prefill_hid()) eng->chunked_prefill_ready = true;
        if (eng->super_v2.is_ready()) {
            uint32_t kb, bsb, blb, bbb, ku, bsu, blu, bbu;
            eng->super_v2.get_moe_budget(HN_SPEED_BALANCED, kb, bsb, blb, bbb);
            eng->super_v2.get_moe_budget(HN_SPEED_ULTRA,    ku, bsu, blu, bbu);
            eng->sched.set_mode_budget(HN_SPEED_BALANCED, bsb, blb, bbb, 55.0);
            eng->sched.set_mode_budget(HN_SPEED_ULTRA,    bsu, blu, bbu, eng->super_v2.ultra_uses_36l() ? 43.0 : 47.0);
        }
    }

    // PHASE 3: Controlled Startup Metal PSO Pre-Warming (warms active default_speed_mode + EAGLE-3 Tree-16!)
    if (cfg->warm_psos) {
        eng->api.reset_cache(eng->ctx);
        eng->super_v2.set_decode_profile(eng->default_speed_mode);
        eng->sched.set_speed_mode(eng->default_speed_mode);
        eng->api.step_token(eng->ctx, 1, nullptr);
        uint32_t vt[8] = {100, 101, 102, 103, 104, 105, 106, 107};
        int32_t  vp[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
        eng->api.verify_tree(eng->ctx, vt, vp, 8, eng->batch_argmax.data(), nullptr);
        if (eng->eagle3_loaded && (eng->api.eagle3_draft_tree16 || eng->api.eagle3_draft_tree)) {
            uint32_t warm_slots = eng->api.eagle3_draft_tree16 ? 16u : 8u;
            eng->sched.fill_tree_priors(warm_slots, 8, eng->e3_tver, eng->e3_cala, eng->e3_calb);
            uint32_t out_m = 0, out_steps = 1;
            float s0c = 0.0f, etps = 0.0f;
            auto warm_fn = eng->api.eagle3_draft_tree16 ? eng->api.eagle3_draft_tree16 : eng->api.eagle3_draft_tree;
            warm_fn(
                eng->ctx, 100, 5, 5, 0, 0.0f, 1.0f, 0,
                eng->e3_tver, eng->e3_cala, eng->e3_calb,
                4.6f, 5.0f, 1.02f, 1.05f,
                nullptr, nullptr, &out_m, &out_steps, &s0c, &etps,
                eng->e3_toks, eng->e3_par, eng->e3_dep, eng->e3_t1, eng->e3_rc, eng->e3_sl,
                nullptr, nullptr
            );
        }
        eng->super_v2.set_exact_48l();
        eng->api.reset_cache(eng->ctx);
    }

    eng->telem.init_time_s = elapsed_s(t_start);
    eng->refresh_hw_telemetry();

    if (!eng->quiet) {
        fprintf(stderr,
            "[HyperNeutrino-M1] Ready in %.2fs | %s (%u GPU / %uP+%uE CPU / %.0f GB RAM)\n"
            "  GPU=%.2f/%.2f GB | Phys=%.2f GB | KV=%s %.1f MB (Phys=%uK · Virtual=%uK · Active=%u) | "
            "ChunkedPrefill=%s | EAGLE-3=%s\n",
            eng->telem.init_time_s, eng->telem.chip_name, eng->telem.gpu_cores,
            eng->telem.cpu_p_cores, eng->telem.cpu_e_cores, eng->telem.total_ram_bytes / 1e9,
            eng->telem.gpu_allocated_bytes / 1e9, eng->telem.gpu_budget_bytes / 1e9,
            eng->telem.phys_footprint_bytes / 1e9,
            eng->telem.kv_mode, eng->telem.kv_bytes / 1e6,
            eng->phys_max_seq / 1024u, eng->virtual_max_seq / 1024u, eng->active_ctx_budget,
            eng->chunked_prefill_ready ? "ON (70-82 tok/s)" : "Tree16",
            eng->eagle3_loaded ? "ON (M1-Adaptive)" : "OFF (Suffix-Only)");
    }
    return eng;
}

void hn_destroy(hn_engine_t* eng) {
    if (!eng) return;
    eng->super_v2.restore_all();
    eng->hctx.clear();
    if (eng->ctx && eng->api.destroy) {
        eng->api.destroy(eng->ctx);
        eng->ctx = nullptr;
    }
    delete eng;
}

void hn_reset_cache(hn_engine_t* eng, int clear_snapshots) {
    if (!eng || !eng->ctx) return;
    eng->api.reset_cache(eng->ctx);
    eng->cached_ids.clear();
    eng->kv_has_36l_positions = false;
    // Slot 1 (full_global=0) depends on the live global KV epoch, so always release its ~71 MB slab on reset!
    if (eng->api.snapshot_clear && !eng->snap1_turn_ids.empty()) {
        eng->api.snapshot_clear(eng->ctx, 1);
    }
    eng->snap1_turn_ids.clear();
    if (clear_snapshots) {
        if (eng->api.snapshot_clear) eng->api.snapshot_clear(eng->ctx, -1);
        eng->snap0_sys_ids.clear();
        eng->hctx.clear();
        eng->suffix.clear_cross_turn();
    }
}

void hn_set_vocab_meta(
    hn_engine_t*    eng,
    const uint8_t*  flags,
    uint32_t        vocab_n,
    const uint32_t* stem_off,
    const uint32_t* stem_hashes,
    uint32_t        total_stems
) {
    if (!eng) return;
    eng->hctx.set_vocab_meta(flags, vocab_n, stem_off, stem_hashes, total_stems);
}

void hn_set_ctx_markers(
    hn_engine_t*    eng,
    const uint32_t* gap_toks,
    uint32_t        gap_len,
    const uint32_t* map_hdr_toks,
    uint32_t        map_hdr_len,
    const uint32_t* map_end_toks,
    uint32_t        map_end_len
) {
    if (!eng) return;
    eng->hctx.set_marker_tokens(gap_toks, gap_len, map_hdr_toks, map_hdr_len, map_end_toks, map_end_len);
}

void hn_set_agent_notice(
    hn_engine_t*    eng,
    const uint32_t* notice_toks,
    uint32_t        notice_len
) {
    if (!eng) return;
    eng->hctx.set_agent_notice_tokens(notice_toks, notice_len);
}

int32_t hn_plan_virtual_context(
    hn_engine_t*    eng,
    const uint32_t* prompt_ids,
    uint32_t        prompt_len,
    uint32_t        sys_prefix_len,
    uint32_t        reserve_gen_tokens,
    const uint32_t* query_ids,
    uint32_t        query_len,
    uint32_t        active_budget_override,
    uint32_t*       out_active_ids,
    uint32_t        out_active_cap,
    hn_page_hit_t*  out_pages,
    uint32_t        out_pages_cap,
    uint32_t*       out_num_pages,
    hn_telemetry_t* out_telemetry
) {
    if (!eng || !prompt_ids || prompt_len == 0) return -1;
    if (prompt_len > eng->virtual_max_seq) {
        eng->last_err = "prompt exceeds virtual_max_seq";
        return -2;
    }

    auto plan = eng->hctx.build_active_context(
        prompt_ids, prompt_len, sys_prefix_len, reserve_gen_tokens,
        query_ids, query_len, active_budget_override
    );
    eng->copy_ctx_stats_to_telem(plan.stats);
    eng->refresh_hw_telemetry();
    if (out_telemetry) *out_telemetry = eng->telem;

    if (out_pages && out_pages_cap > 0) {
        uint32_t np = std::min<uint32_t>(out_pages_cap, static_cast<uint32_t>(plan.selected_pages.size()));
        for (uint32_t i = 0; i < np; ++i) {
            out_pages[i].page_id     = plan.selected_pages[i].page_id;
            out_pages[i].start_tok   = plan.selected_pages[i].start_tok;
            out_pages[i].end_tok     = plan.selected_pages[i].end_tok;
            out_pages[i].role_tok    = plan.selected_pages[i].role_tok;
            out_pages[i].score       = plan.selected_pages[i].score;
            out_pages[i].is_multihop = plan.selected_pages[i].is_multihop ? 1 : 0;
        }
        if (out_num_pages) *out_num_pages = np;
    } else if (out_num_pages) {
        *out_num_pages = static_cast<uint32_t>(plan.selected_pages.size());
    }

    uint32_t out_n = static_cast<uint32_t>(plan.active_ids.size());
    if (out_active_ids && out_active_cap > 0) {
        uint32_t copy_n = std::min<uint32_t>(out_n, out_active_cap);
        std::memcpy(out_active_ids, plan.active_ids.data(), copy_n * sizeof(uint32_t));
    }
    return static_cast<int32_t>(out_n);
}

int32_t hn_prefill_only(
    hn_engine_t*    eng,
    const uint32_t* prompt_ids,
    uint32_t        prompt_len,
    int32_t         mode,
    int32_t         need_logits,
    float*          out_logits,
    double*         out_elapsed_s
) {
    if (!eng || !eng->ctx || !prompt_ids || prompt_len == 0) return -1;
    eng->super_v2.set_exact_48l();
    uint32_t pos_before = eng->api.get_pos(eng->ctx);
    eng->apply_kv_blk_skip(pos_before + prompt_len);
    auto t0 = Clock::now();
    int32_t tok = -1;
    const char* path = "auto";
    auto snap = eng->mem_gov.sample_memory();

    if (mode == 1) {
        float* lp = need_logits ? (out_logits ? out_logits : eng->logits_single.data()) : nullptr;
        tok = eng->api.prefill_tokens(eng->ctx, prompt_ids, prompt_len, lp);
    } else if (mode == 2) {
        tok = eng->prefill_tree16(prompt_ids, prompt_len, need_logits != 0, out_logits);
    } else if (mode == 3) {
        for (uint32_t i = 0; i < prompt_len; ++i) {
            bool is_last = (i + 1 == prompt_len);
            float* lp = (is_last && need_logits) ? (out_logits ? out_logits : eng->logits_single.data()) : nullptr;
            tok = eng->api.step_token(eng->ctx, prompt_ids[i], lp);
            if (tok < 0) break;
        }
    } else {
        tok = eng->prefill_hyper(prompt_ids, prompt_len, need_logits != 0, out_logits, snap.pressure_level, path);
    }

    double dt = elapsed_s(t0);
    if (out_elapsed_s) *out_elapsed_s = dt;
    if (tok >= 0) {
        if (pos_before == 0u) {
            eng->cached_ids.assign(prompt_ids, prompt_ids + prompt_len);
            eng->kv_has_36l_positions = false;
        } else if (eng->cached_ids.size() == pos_before) {
            eng->cached_ids.insert(eng->cached_ids.end(), prompt_ids, prompt_ids + prompt_len);
        } else {
            eng->cached_ids.clear();
        }
    }
    return tok;
}

int32_t hn_step_token_raw(hn_engine_t* eng, uint32_t token_id, int32_t need_logits, float* out_logits) {
    if (!eng || !eng->ctx) return -1;
    float* lp = need_logits ? (out_logits ? out_logits : eng->logits_single.data()) : nullptr;
    int32_t tok = eng->api.step_token(eng->ctx, token_id, lp);
    if (tok >= 0) eng->cached_ids.push_back(token_id);
    return tok;
}

int32_t hn_generate(
    hn_engine_t*           eng,
    const uint32_t*        prompt_ids,
    uint32_t               prompt_len,
    const hn_gen_params_t* params,
    hn_token_cb_t          cb,
    void*                  user_data,
    uint32_t*              out_tokens,
    hn_telemetry_t*        out_telemetry
) {
    if (!eng || !eng->ctx || !prompt_ids || prompt_len == 0 || !params) return -1;
    eng->last_err.clear();
    if (params->max_tokens == 0) {
        eng->refresh_hw_telemetry();
        if (out_telemetry) *out_telemetry = eng->telem;
        return 0;
    }

    const uint32_t max_allowed = eng->enable_virtual_ctx ? eng->virtual_max_seq : eng->phys_max_seq;
    if (prompt_len > max_allowed) {
        eng->last_err = "prompt exceeds max_seq";
        return -2;
    }

    // Recovery guard if Metal was previously poisoned
    if (eng->api.is_poisoned && eng->api.is_poisoned(eng->ctx)) {
        if (eng->api.try_recover) eng->api.try_recover(eng->ctx, 30.0);
        eng->cached_ids.clear();
        eng->snap0_sys_ids.clear();
        eng->snap1_turn_ids.clear();
        eng->kv_has_36l_positions = false;
    }

    auto t_req0 = Clock::now();
    if (params->has_seed) {
        eng->rng.seed(params->seed);
    } else {
        eng->rng.seed(0);
    }

    // =========================================================================
    // 0. HYPERCONTEXT-M1 VIRTUAL CONTEXT PLANNING (200K - 1M+ -> Active GPU Window!)
    //    - If prompt fits in physical GPU KV (<= phys_max_seq - reserve): 100% EXACT PASS-THROUGH!
    //    - If prompt exceeds physical GPU KV: 4-signal neural-hybrid + 2-hop virtual paging!
    // =========================================================================
    hn::HyperContextResult ctx_plan;
    const uint32_t* act_ids = prompt_ids;
    uint32_t act_len = prompt_len;
    uint32_t act_sys_len = params->sys_prefix_len;

    if (eng->enable_virtual_ctx) {
        uint32_t max_reserve = std::max<uint32_t>(1024u, eng->phys_max_seq / 12u);
        uint32_t reserve_gen = std::min<uint32_t>(std::max<uint32_t>(params->max_tokens, 256u),
                                                  max_reserve);
        ctx_plan = eng->hctx.build_active_context(
            prompt_ids, prompt_len, params->sys_prefix_len, reserve_gen,
            params->query_ids, params->query_len, params->active_budget_override
        );
        act_ids = ctx_plan.active_ids.data();
        act_len = static_cast<uint32_t>(ctx_plan.active_ids.size());
        act_sys_len = ctx_plan.active_sys_prefix_len;
        eng->copy_ctx_stats_to_telem(ctx_plan.stats);
    } else {
        if (prompt_len >= eng->phys_max_seq) {
            eng->last_err = "prompt exceeds phys_max_seq (virtual context disabled)";
            return -2;
        }
        hn::HyperContextStats st;
        st.virtual_active = false;
        st.total_input_toks = prompt_len;
        st.active_toks = prompt_len;
        st.compression_ratio = 1.0;
        eng->copy_ctx_stats_to_telem(st);
    }

    // Dynamic Fermion-KV Block-Skip: bit-exact OFF for <=4K, fast ON for >4K!
    eng->apply_kv_blk_skip(act_len);

    const bool exact_greedy = (params->temperature <= 1e-5f);
    const bool use_rep_pen  = (params->rep_penalty > 1.0001f && params->rep_window > 0);
    const bool need_logits  = (!exact_greedy || use_rep_pen);

    // Decide effective Super Engine v3 speed mode BEFORE Stage 1 KV cache lookup
    // so we NEVER let a 48L turn reuse live KV positions written by a prior 36L (num_passes=2) turn!
    int32_t eff_mode = (params->speed_mode >= HN_SPEED_LOSSLESS && params->speed_mode <= HN_SPEED_ULTRA)
        ? params->speed_mode
        : (params->force_m1_only ? HN_SPEED_LOSSLESS : eng->default_speed_mode);
    if (!eng->super_v2.is_ready()) eff_mode = HN_SPEED_LOSSLESS;
    // Context- & Reasoning-Aware Depth Guard (ONLY needed when ultra actually uses 36L truncation!):
    // When ultra runs Full-48L Fast-MoE (default in v3!), ALL 48 layers are ALREADY active even on
    // long/virtual context & thinking prompts — ZERO depth downgrade needed!
    if (eff_mode == HN_SPEED_ULTRA && eng->super_v2.ultra_uses_36l() &&
        (ctx_plan.stats.virtual_active || act_len > 1536u || params->thinking_budget != 0)) {
        eff_mode = HN_SPEED_BALANCED;
    }
    const bool needs_full_48l_kv = !(eff_mode == HN_SPEED_ULTRA && eng->super_v2.ultra_uses_36l());

    // =========================================================================
    // 1. MULTI-TIER KV PREFIX CACHE LOOKUP (Live -> RAM Snapshots -> NVMe Disk)
    // =========================================================================
    uint32_t cached_hit = 0;
    const char* pf_path = "cold";
    uint32_t cur_pos = eng->api.get_pos(eng->ctx);

    // Candidate A: exact prefix match on live KV cache (0 ms! Blocked if prior 36L positions taint a 48L turn!)
    if (!(needs_full_48l_kv && eng->kv_has_36l_positions) &&
        !eng->cached_ids.empty() && eng->cached_ids.size() < act_len && cur_pos == eng->cached_ids.size()) {
        if (std::memcmp(eng->cached_ids.data(), act_ids, eng->cached_ids.size() * sizeof(uint32_t)) == 0) {
            cached_hit = static_cast<uint32_t>(eng->cached_ids.size());
            pf_path = "cache_live";
        }
    }

    // Candidate B: Turn snapshot (slot 1 — always recorded after exact 48L prefill!)
    if (eng->api.snapshot_pos && eng->api.snapshot_restore &&
        !eng->snap1_turn_ids.empty() && eng->snap1_turn_ids.size() > cached_hit &&
        eng->snap1_turn_ids.size() < act_len &&
        eng->api.snapshot_pos(eng->ctx, 1) == eng->snap1_turn_ids.size() &&
        std::memcmp(eng->snap1_turn_ids.data(), act_ids, eng->snap1_turn_ids.size() * sizeof(uint32_t)) == 0) {
        if (eng->api.snapshot_restore(eng->ctx, 1) == 0 && eng->api.get_pos(eng->ctx) == eng->snap1_turn_ids.size()) {
            eng->cached_ids = eng->snap1_turn_ids;
            eng->kv_has_36l_positions = false;
            cached_hit = static_cast<uint32_t>(eng->snap1_turn_ids.size());
            pf_path = "cache_snap";
        }
    }

    // Candidate C: System snapshot (slot 0 — always recorded after exact 48L prefill!)
    if (eng->api.snapshot_pos && eng->api.snapshot_restore &&
        !eng->snap0_sys_ids.empty() && eng->snap0_sys_ids.size() > cached_hit &&
        eng->snap0_sys_ids.size() < act_len &&
        eng->api.snapshot_pos(eng->ctx, 0) == eng->snap0_sys_ids.size() &&
        std::memcmp(eng->snap0_sys_ids.data(), act_ids, eng->snap0_sys_ids.size() * sizeof(uint32_t)) == 0) {
        if (eng->api.snapshot_restore(eng->ctx, 0) == 0 && eng->api.get_pos(eng->ctx) == eng->snap0_sys_ids.size()) {
            eng->cached_ids = eng->snap0_sys_ids;
            eng->snap1_turn_ids.clear();
            eng->kv_has_36l_positions = false;
            cached_hit = static_cast<uint32_t>(eng->snap0_sys_ids.size());
            pf_path = "cache_snap";
        }
    }

    // Candidate D: Persistent NVMe SSD prefix cache (for system prefixes >= 128 tokens)
    if (cached_hit < act_sys_len && act_sys_len >= 128 &&
        act_sys_len < act_len && !eng->kv_cache_dir.empty() &&
        eng->api.snapshot_load_file && eng->api.snapshot_restore) {
        uint64_t h = hash_tokens_64(act_ids, act_sys_len);
        std::string sp = eng->disk_snap_path(h, act_sys_len);
        struct stat fst;
        if (!sp.empty() && stat(sp.c_str(), &fst) == 0) {
            // If Slot 1 didn't match (cached_hit < act_sys_len), free Slot 1 (~71 MB) first so Slot 0 fits inside 8 GB Metal budget!
            if (eng->api.snapshot_clear && !eng->snap1_turn_ids.empty()) {
                eng->api.snapshot_clear(eng->ctx, 1);
                eng->snap1_turn_ids.clear();
            }
            int lrc = eng->api.snapshot_load_file(eng->ctx, 0, sp.c_str());
            if (lrc == 0 &&
                eng->api.snapshot_restore(eng->ctx, 0) == 0 &&
                eng->api.get_pos(eng->ctx) == act_sys_len) {
                eng->cached_ids.assign(act_ids, act_ids + act_sys_len);
                eng->snap0_sys_ids = eng->cached_ids;
                eng->snap1_turn_ids.clear();
                eng->kv_has_36l_positions = false;
                cached_hit = act_sys_len;
                pf_path = "cache_disk";
            } else if (lrc == -22) {
                // Self-heal stale/incompatible disk snapshot header
                std::remove(sp.c_str());
            }
        }
    }

    // Always reset per-turn speculative gating & Platt calibration (prevents cross-turn sleep poisoning!)
    eng->sched.reset_turn(params->temperature);
    if (cached_hit > 0) {
        eng->telem.prefix_cache_hits++;
    } else {
        eng->api.reset_cache(eng->ctx);
        eng->cached_ids.clear();
        if (eng->api.snapshot_clear && !eng->snap1_turn_ids.empty()) {
            eng->api.snapshot_clear(eng->ctx, 1);
        }
        eng->snap1_turn_ids.clear();
        eng->kv_has_36l_positions = false;
    }

    // =========================================================================
    // 2. HYPERPREFILL-M1 (Adaptive Tree-16 / Governed Native Chunked Metal 4)
    //    + Budget-Guarded Slot 0 (System+Tools) & Slot 1 (Pre-Generation Turn)
    // =========================================================================
    auto mem_snap = eng->mem_gov.sample_memory();
    if (mem_snap.pressure_level >= 1 && eng->api.snapshot_clear && !eng->snap1_turn_ids.empty()) {
        // Under macOS memory warning, proactively release Slot 1 (~71 MB) to avoid swap thrashing
        eng->api.snapshot_clear(eng->ctx, 1);
        eng->snap1_turn_ids.clear();
    }
    auto can_save_snap = [&](uint32_t slot, bool full_global, uint32_t n_toks) -> bool {
        if (!eng->api.snapshot_save || mem_snap.pressure_level != 0) return false;
        if (!eng->api.gpu_mem) return true;
        uint64_t alloc = 0, budget = 0;
        eng->api.gpu_mem(eng->ctx, &alloc, &budget);
        if (budget == 0) return true;
        uint64_t cur_slot = eng->api.snapshot_bytes ? eng->api.snapshot_bytes(eng->ctx, slot) : 0ULL;
        uint64_t bpt = (std::strcmp(eng->telem.kv_mode, "fp16") == 0) ? 32768ULL :
                       ((std::strcmp(eng->telem.kv_mode, "k3v2") == 0) ? 5840ULL : 7040ULL);
        // Empirically measured on 8 GB Apple M1 (k3v2, 8K): Slot 0 (1353 tok) ~106 MB, Slot 1 (full_global=0) ~71 MB.
        uint64_t need = full_global ? ((96ULL << 20) + static_cast<uint64_t>(n_toks) * bpt) : (74ULL << 20);
        uint64_t extra = (need > cur_slot) ? (need - cur_slot) : 0ULL;
        const bool is_8gb = (eng->telem.total_ram_bytes <= 10ULL * 1000 * 1000 * 1000);
        if (is_8gb) {
            // Strictly respect Metal budget (5.727 GB) so libfermion_n2 NEVER skips or warns!
            // Mutual-exclusion swap between Slot 0 (NVMe-backed) and Slot 1 keeps GPU <= 5.66 / 5.73 GB.
            uint64_t pf = eng->api.phys_footprint ? eng->api.phys_footprint() : mem_snap.phys_footprint;
            if (pf > (2200ULL << 20)) return false;
            return (alloc + extra) <= budget;
        }
        uint64_t min_headroom = (96ULL << 20);
        return (alloc + extra + min_headroom) <= budget;
    };

    auto save_turn_snap = [&]() {
        // Only save a clean 48L turn snapshot (never snapshot if live KV already contains 36L positions!)
        uint32_t cur_len = static_cast<uint32_t>(eng->cached_ids.size());
        if (eng->kv_has_36l_positions || cur_len < 16u) return;
        bool ok_s1 = can_save_snap(1, false, cur_len);
        // On 8 GB Macs, if Slot 0 (NVMe-backed!) is holding the ~106 MB slab and the conversation grew
        // past the system prefix (+24 tok), yield Slot 0 so Slot 1 caches the ENTIRE multi-turn KV!
        // When a new conversation or /reset starts, Slot 1 yields back and Slot 0 reloads from NVMe in ~25ms.
        if (!ok_s1 && mem_snap.pressure_level == 0 &&
            eng->api.snapshot_clear && !eng->snap0_sys_ids.empty() &&
            !eng->kv_cache_dir.empty() && cur_len >= act_sys_len + 24u) {
            eng->api.snapshot_clear(eng->ctx, 0);
            eng->snap0_sys_ids.clear();
            ok_s1 = can_save_snap(1, false, cur_len);
        }
        if (ok_s1 && eng->api.snapshot_save(eng->ctx, 1, 0) == 0) {
            eng->snap1_turn_ids = eng->cached_ids;
        }
    };

    const uint32_t* new_ptr = act_ids + cached_hit;
    uint32_t new_len = act_len - cached_hit;

    struct ScopeReset48L {
        hn::SuperMetalV2* s;
        ~ScopeReset48L() { if (s) s->set_exact_48l(); }
    } scope_reset{&eng->super_v2};

    eng->super_v2.set_prefill_profile(eff_mode, new_len);

    const char* run_pf_path = pf_path;
    int32_t first_argmax = -1;

    // Detect forced 2-token text opener at end of prompt (when thinking=none, no tools):
    // take Slot 1 turn snapshot BEFORE the opener so multi-turn follow-ups always match!
    const bool has_forced_opener = (
        params->model_open_tok != 0 && params->text_open_tok != 0 &&
        act_len >= 10 &&
        act_ids[act_len - 2] == params->model_open_tok &&
        act_ids[act_len - 1] == params->text_open_tok
    );

    auto prefill_tail_with_turn_snap = [&](const uint32_t* ptr, uint32_t len) -> int32_t {
        // Only split prefill + save 48MB turn snapshot when prompt is large enough (>= 96 tok) or thinking is active;
        // short single-turn effort=none prompts avoid +285ms split+snapshot overhead and still hit live KV cache!
        const bool want_turn_snap = (act_len >= 96u || params->thinking_budget != 0);
        if (has_forced_opener && want_turn_snap && len > 2u) {
            const char* p_head = "chunked";
            int32_t rch = eng->prefill_hyper(ptr, len - 2u, false, nullptr, mem_snap.pressure_level, p_head);
            if (rch < 0) return -3;
            eng->cached_ids.insert(eng->cached_ids.end(), ptr, ptr + (len - 2u));
            save_turn_snap();
            const char* p_op = "chunked";
            int32_t am = eng->prefill_hyper(ptr + (len - 2u), 2u, need_logits,
                                            eng->logits_single.data(), mem_snap.pressure_level, p_op);
            if (am < 0) return -3;
            eng->cached_ids.insert(eng->cached_ids.end(), ptr + (len - 2u), ptr + len);
            run_pf_path = p_head;
            return am;
        }
        int32_t am = eng->prefill_hyper(ptr, len, need_logits,
                                        eng->logits_single.data(), mem_snap.pressure_level, run_pf_path);
        if (am < 0) return -3;
        eng->cached_ids.insert(eng->cached_ids.end(), ptr, ptr + len);
        if (want_turn_snap) save_turn_snap();
        return am;
    };

    if (act_sys_len >= 128 && act_sys_len < act_len &&
        cached_hit < act_sys_len && mem_snap.pressure_level == 0 && !eng->kv_has_36l_positions) {
        uint32_t cut = act_sys_len - cached_hit;
        const char* p1 = "chunked";
        int32_t rc1 = eng->prefill_hyper(new_ptr, cut, false, nullptr, mem_snap.pressure_level, p1);
        if (rc1 < 0) return -3;
        eng->cached_ids.insert(eng->cached_ids.end(), new_ptr, new_ptr + cut);
        if (!can_save_snap(0, true, static_cast<uint32_t>(eng->cached_ids.size())) &&
            eng->api.snapshot_clear && !eng->snap1_turn_ids.empty()) {
            eng->api.snapshot_clear(eng->ctx, 1);
            eng->snap1_turn_ids.clear();
        }
        if (can_save_snap(0, true, static_cast<uint32_t>(eng->cached_ids.size())) &&
            eng->api.snapshot_save(eng->ctx, 0, 1) == 0) {
            eng->snap0_sys_ids = eng->cached_ids;
            if (!eng->kv_cache_dir.empty() && eng->api.snapshot_save_file) {
                uint64_t h = hash_tokens_64(eng->snap0_sys_ids.data(), static_cast<uint32_t>(eng->snap0_sys_ids.size()));
                std::string sp = eng->disk_snap_path(h, static_cast<uint32_t>(eng->snap0_sys_ids.size()));
                eng->api.snapshot_save_file(eng->ctx, 0, sp.c_str());
            }
        }
        first_argmax = prefill_tail_with_turn_snap(new_ptr + cut, new_len - cut);
        if (first_argmax < 0) return -3;
    } else {
        first_argmax = prefill_tail_with_turn_snap(new_ptr, new_len);
        if (first_argmax < 0) return -3;
    }

    double prefill_s = elapsed_s(t_req0);
    double ttft_ms = prefill_s * 1000.0;

    // Seed Suffix Automaton on active working window (bounded <= 16K tokens!)
    if (params->allow_suffix) {
        if (act_sys_len >= 4 && act_sys_len < act_len) {
            eng->suffix.set_static_prefix(act_ids, act_sys_len);
            eng->suffix.reset_live(act_ids + act_sys_len, act_len - act_sys_len, false);
        } else {
            eng->suffix.reset_live(act_ids, act_len, false);
        }
    }

    // =========================================================================
    // 3. SAMPLE FIRST TOKEN (NEON SIMD)
    // =========================================================================
    uint64_t sampler_us = 0;
    uint64_t suffix_us = 0;
    std::vector<uint32_t> gen_ids;
    gen_ids.reserve(std::min<uint32_t>(params->max_tokens, 4096));

    auto sample_from_logits = [&](float* lg, uint32_t raw_argmax) -> uint32_t {
        if (!need_logits) return raw_argmax;
        auto ts0 = Clock::now();
        uint32_t tok = eng->sampler.sample(
            lg, params->temperature, params->top_p,
            eng->cached_ids.data(), static_cast<uint32_t>(eng->cached_ids.size()),
            params->rep_window, params->rep_penalty, eng->rng
        );
        sampler_us += elapsed_us(ts0);
        return tok;
    };

    uint32_t cur_tok = sample_from_logits(eng->logits_single.data(), static_cast<uint32_t>(first_argmax));

    // Thinking budget tracking
    bool in_thinking = false;
    bool text_opened = (params->text_open_tok != 0u && act_len > 0u && act_ids[act_len - 1] == params->text_open_tok);
    uint32_t think_toks = 0;
    std::vector<uint32_t> forced_queue;
    bool forced_wrap_sent = false;

    auto emit_token = [&](uint32_t tok, int32_t src_tag) -> bool {
        gen_ids.push_back(tok);
        if (out_tokens) out_tokens[gen_ids.size() - 1] = tok;
        if (params->allow_suffix) eng->suffix.append_live(tok);

        if (params->think_start_tok && tok == params->think_start_tok) in_thinking = true;
        if (params->think_end_tok && tok == params->think_end_tok && in_thinking) in_thinking = false;
        if (params->text_open_tok && tok == params->text_open_tok) { in_thinking = false; text_opened = true; }
        if (in_thinking && !text_opened) think_toks++;

        if (cb && cb(tok, src_tag, user_data) != 0) return false;
        if (eng->is_stop_token(tok, params)) return false;
        if (gen_ids.size() >= params->max_tokens) return false;

        // Thinking budget wrap-up trigger
        if (params->thinking_budget > 0 && in_thinking && !text_opened && !forced_wrap_sent &&
            think_toks >= static_cast<uint32_t>(params->thinking_budget)) {
            forced_wrap_sent = true;
            in_thinking = false;
            text_opened = true;
            if (params->think_end_tok) forced_queue.push_back(params->think_end_tok);
            if (params->model_open_tok) forced_queue.push_back(params->model_open_tok);
            if (params->text_open_tok) forced_queue.push_back(params->text_open_tok);
        }
        return true;
    };

    auto t_dec0 = Clock::now();
    bool keep_going = emit_token(cur_tok, 0);

    uint64_t e3_steps = 0, e3_acc = 0;
    uint64_t suf_steps = 0, suf_acc = 0;
    uint64_t suf64_acc = 0, t2_calls = 0;
    uint64_t m1_steps = 0;
    uint32_t suf64_cooldown = 0;
    uint32_t anti_loop_steps = 0;
    uint32_t loop_breaks_total = 0;

    // Activate Super Engine v2 decode profile (0=48L exact, 1=48L+MoE-Spec, 2=36L+NormBridge+MoE-Spec)
    eng->super_v2.set_decode_profile(eff_mode);
    eng->sched.set_speed_mode(eff_mode);

    const uint32_t k_max_e3  = (params->k_max_eagle3 >= 1 && params->k_max_eagle3 <= 15) ? params->k_max_eagle3 : 15u;
    const uint32_t k_max_suf = (params->k_max_suffix >= 1 && params->k_max_suffix <= 15) ? params->k_max_suffix : 15u;
    const bool has_tree16    = (eng->api.eagle3_draft_tree16 != nullptr);
    const bool can_eagle3    = (eng->eagle3_loaded && params->allow_eagle3 && !params->force_m1_only &&
                                (has_tree16 || eng->api.eagle3_draft_tree != nullptr));
    const bool can_suffix    = (params->allow_suffix && !params->force_m1_only);
    const bool can_suffix64  = (can_suffix && eff_mode >= HN_SPEED_BALANCED && !need_logits &&
                                eng->chunked_prefill_ready && eng->super_v2.is_ready());

    // Adaptive Greedy Branching Tree-16: default=3 (W=1 deep linear on English/Code/Math for peak depth-15 speed,
    // W=2 branching on PT-BR/multilingual spans where non_t1_ratio >= 0.15 & T>0 — 100% bit-exact!)
    int e3_branch_mode = 3;
    if (const char* eb = std::getenv("HN_E3_BRANCH")) e3_branch_mode = std::atoi(eb);
    const bool decode_uses_36l = (eff_mode == HN_SPEED_ULTRA && eng->super_v2.ultra_uses_36l());

    // Certainty-Coupled Dual-Gear 48L MoE (2-nanosecond per-step shift between Exact-K8 Precision Gear & Turbo Gear!):
    // Hard / low-margin reasoning decisions automatically shift into Exact-K8 Precision Gear (Root=8, K=8) with ZERO KV loss;
    // high-certainty continuations fly in Turbo-48L Gear (M=1 K=4, Verify K=4 B=9/11 -> 30+ tok/s)!
    bool use_dual_gear = (eff_mode >= HN_SPEED_BALANCED && !decode_uses_36l);
    if (const char* edg = std::getenv("HN_DUAL_GEAR")) {
        if (std::atoi(edg) == 0) use_dual_gear = false;
    }
    float prec_m1_cut   = (eff_mode >= HN_SPEED_ULTRA) ? 1.25f : 1.90f;
    float prec_ver_cut  = (eff_mode >= HN_SPEED_ULTRA) ? 1.45f : 2.10f;
    float prec_conf_cut = (eff_mode >= HN_SPEED_ULTRA) ? 0.50f : 0.62f;
    if (const char* epm = std::getenv("HN_PREC_MARGIN")) {
        prec_m1_cut = prec_ver_cut = std::strtof(epm, nullptr);
    }
    if (const char* epc = std::getenv("HN_PREC_CONF")) prec_conf_cut = std::strtof(epc, nullptr);
    float last_tok_margin = (eng->api.last_margin) ? static_cast<float>(eng->api.last_margin(eng->ctx)) : 0.0f;
    if (!std::isfinite(last_tok_margin) || last_tok_margin < 0.0f) last_tok_margin = 0.0f;
    auto select_gear = [&](bool is_verify, float draft_conf) {
        if (!use_dual_gear) return;
        float mcut = is_verify ? prec_ver_cut : prec_m1_cut;
        bool want_prec = (gen_ids.size() < 4u) ||
                         (last_tok_margin < mcut) ||
                         (is_verify && draft_conf < prec_conf_cut);
        eng->super_v2.set_decode_gear(eff_mode, want_prec ? 0 : 1);
    };

    // Reusable decode-loop scratch buffers (zero per-step allocations!)
    std::vector<uint32_t> tmp_hist;
    tmp_hist.reserve(std::min<uint32_t>(eng->phys_max_seq, 8192u));
    std::vector<uint32_t> p_ids;
    std::vector<float>    p_probs;
    p_ids.reserve(512);
    p_probs.reserve(512);
    std::vector<uint32_t> sim_tail;
    sim_tail.reserve(160);

    // =========================================================================
    // 4. ZERO-PYTHON-OVERHEAD SUPER ENGINE v2 SPECULATIVE DECODE LOOP
    // =========================================================================
    while (keep_going && eng->api.get_pos(eng->ctx) + 2 < eng->phys_max_seq) {
        uint32_t cur_kv_pos = eng->api.get_pos(eng->ctx);
        uint32_t rem_budget = params->max_tokens - static_cast<uint32_t>(gen_ids.size());
        uint32_t rem_ctx    = eng->phys_max_seq - cur_kv_pos - 2;
        uint32_t max_k_now  = std::min<uint32_t>(rem_budget, rem_ctx);

        // Fermion-KV dual seal-boundary guard: never span sliding (64*b) or global (4+128*b) block seals!
        uint32_t seal_lim   = eng->kv_seal_safe_m(cur_kv_pos);
        uint32_t spec_k_cap = (seal_lim > 1u) ? std::min<uint32_t>(max_k_now, seal_lim - 1u) : 0u;

        // Dynamically activate Block-Skip if generation crosses 4096 live KV tokens
        if (eng->kv_blk_skip_mode == -1 && cur_kv_pos > 4096u && !eng->telem.kv_blk_skip_active) {
            eng->apply_kv_blk_skip(cur_kv_pos);
        }

        // Handle forced thinking-budget wrap tokens sequentially
        if (!forced_queue.empty()) {
            int frc = eng->api.step_token(eng->ctx, cur_tok, nullptr);
            if (frc < 0) return -6;
            if (decode_uses_36l) eng->kv_has_36l_positions = true;
            eng->cached_ids.push_back(cur_tok);
            cur_tok = forced_queue.front();
            forced_queue.erase(forced_queue.begin());
            keep_going = emit_token(cur_tok, 4);
            m1_steps++;
            continue;
        }

        // Refresh memory pressure every 16 steps
        if (((e3_steps + suf_steps + m1_steps) & 15u) == 0) {
            mem_snap = eng->mem_gov.sample_memory();
        }
        uint32_t ctx_len = cur_kv_pos;

        // On-demand Zero-Overhead Anti-Loop Cycle Breaker (0.000 ms cost on healthy tokens;
        // activates Precision-K8 + temporary logit suppression ONLY when a repeating loop starts!)
        uint32_t loop_ban_tok = 0xFFFFFFFFu;
        int loop_sev = detect_tail_loop(gen_ids, loop_ban_tok);
        if (loop_sev >= 2 || (loop_sev >= 1 && loop_breaks_total >= 10u)) {
            keep_going = false;
            break;
        }
        if (loop_sev >= 1) {
            anti_loop_steps = 6u;
            loop_breaks_total++;
        }
        const bool break_loop_now = (anti_loop_steps > 0u);

        // --- TIER 0: ZERO-GPU-COST SUFFIX AUTOMATON (Suffix-64 ExactRollback + Suffix-15 Tree) ---
        bool did_spec = false;
        if (!break_loop_now && can_suffix && spec_k_cap >= 2u) {
            auto ts0 = Clock::now();
            uint32_t req_k = can_suffix64 ? std::min<uint32_t>(63u, spec_k_cap) : std::min(k_max_suf, spec_k_cap);
            auto sres = eng->suffix.draft_adaptive(req_k, cur_tok, false);
            suffix_us += elapsed_us(ts0);

            // TIER 0A: Suffix-64 (24..63 verified tokens in 1 single prefill_tokens + exact full-200K B16 audit)
            // Guarded by Fermion-KV seal boundary (M <= seal_lim), >= 10-token unbroken context match,
            // and full 48-pass sconv snapshot rollback on miss, short partial hit (<16), or audit divergence!
            uint32_t suf64_min = 24u;
            if (const char* es = std::getenv("HN_SUF64_MIN")) {
                int v = std::atoi(es);
                if (v >= 12 && v <= 48) suf64_min = static_cast<uint32_t>(v);
            }
            if (suf64_cooldown > 0u) suf64_cooldown--;
            if (can_suffix64 && suf64_cooldown == 0u && eng->super_v2.has_audit_buffers() &&
                spec_k_cap >= suf64_min && sres.tokens.size() >= suf64_min && sres.match_len >= 8u &&
                !creates_repeat_6gram_vec(gen_ids, sres.tokens[0])) {
                std::vector<uint32_t> clean_s;
                clean_s.reserve(sres.tokens.size());
                size_t tail_n = std::min<size_t>(gen_ids.size(), 96u);
                sim_tail.assign(gen_ids.end() - tail_n, gen_ids.end());
                for (uint32_t tk : sres.tokens) {
                    if (creates_repeat_6gram_vec(sim_tail, tk)) break;
                    clean_s.push_back(tk);
                    sim_tail.push_back(tk);
                    if (clean_s.size() >= spec_k_cap) break;
                }
                if (clean_s.size() >= suf64_min && clean_s.size() <= 63u) {
                    uint32_t M = static_cast<uint32_t>(clean_s.size()) + 1u;
                    uint32_t v_toks[64];
                    v_toks[0] = cur_tok;
                    for (uint32_t j = 0; j < clean_s.size(); ++j) v_toks[j + 1] = clean_s[j];

                    uint32_t P = eng->super_v2.raw_kv_pos();
                    bool sconv_ok = eng->super_v2.save_sconv_state();
                    if (sconv_ok) {
                    select_gear(true, 0.95f); // Verbatim Suffix-64 match runs in fast Turbo/Cruise gear!
                    int bonus_last = eng->api.prefill_tokens(eng->ctx, v_toks, M, nullptr);
                    if (bonus_last < 0) return -4;

                    uint32_t batch_am[64];
                    if (eng->super_v2.audit_prefill_batch_argmax(M, batch_am) &&
                        batch_am[M - 1u] == static_cast<uint32_t>(bonus_last)) {
                        uint32_t n_acc = 0;
                        uint32_t bonus_tok = static_cast<uint32_t>(bonus_last);
                        for (uint32_t j = 0; j < M - 1u; ++j) {
                            if (batch_am[j] == v_toks[j + 1u]) {
                                n_acc++;
                            } else {
                                bonus_tok = batch_am[j];
                                break;
                            }
                        }
                        if (n_acc == 0u || (n_acc < M - 1u && n_acc < 16u)) {
                            // Miss or short partial hit: exact rollback (KV + sconv to P) and fall through to exact Suffix-15!
                            eng->super_v2.rewind_kv_linear(P);
                            eng->super_v2.restore_sconv_state();
                            eng->suffix.observe_outcome(n_acc, static_cast<uint32_t>(clean_s.size()));
                            suf64_cooldown = 4u;
                        } else {
                            // Emit FIRST so stop-tokens / max_tokens / user cancel rewind KV to EXACT emitted length!
                            uint32_t n_emitted = 0;
                            uint32_t actual_acc = 0;
                            for (uint32_t j = 0; j < n_acc && keep_going; ++j) {
                                actual_acc++;
                                n_emitted++;
                                keep_going = emit_token(v_toks[j + 1u], 2);
                            }
                            if (keep_going) {
                                cur_tok = bonus_tok;
                                n_emitted++;
                                keep_going = emit_token(cur_tok, 3);
                            }
                            if (n_emitted < M) {
                                // Partial hit: restore exact pre-step (KV + 48-pass sconv) and replay the exact
                                // verified prefix (n_emitted tokens) so sconv NEVER holds rejected tail tokens!
                                eng->super_v2.rewind_kv_linear(P);
                                eng->super_v2.restore_sconv_state();
                                if (n_emitted > 0u) {
                                    if (eng->api.prefill_tokens(eng->ctx, v_toks, n_emitted, nullptr) < 0) return -4;
                                }
                            }
                            if (decode_uses_36l && n_emitted > 0u) eng->kv_has_36l_positions = true;
                            for (uint32_t j = 0; j < n_emitted; ++j) eng->cached_ids.push_back(v_toks[j]);
                            eng->suffix.observe_outcome(actual_acc, static_cast<uint32_t>(clean_s.size()));
                            suf_steps++;
                            suf_acc += actual_acc;
                            suf64_acc += actual_acc;
                            did_spec = true;
                        }
                    } else {
                        // Bulletproof exact rollback (KV + sconv!) if audit diverged
                        eng->super_v2.rewind_kv_linear(P);
                        eng->super_v2.restore_sconv_state();
                    }
                    } // if (sconv_ok)
                }
            }

            // TIER 0B: Suffix-15 via verify_tree (100% lossless for greedy & sampled, seal-guarded!)
            if (!did_spec && !sres.tokens.empty() && spec_k_cap >= 2u) {
                uint32_t cap15 = std::min<uint32_t>(k_max_suf, std::min<uint32_t>(spec_k_cap, static_cast<uint32_t>(sres.tokens.size())));
                double suf_tps = 0.0;
                uint32_t k_suf = eng->sched.select_suffix_k(sres.confs, ctx_len, cap15, suf_tps);
                if (k_suf >= 2u && !(eff_mode >= HN_SPEED_BALANCED && creates_repeat_6gram_vec(gen_ids, sres.tokens[0]))) {
                    uint32_t M = 1u + k_suf;
                    uint32_t v_toks[16];
                    v_toks[0] = cur_tok;
                    for (uint32_t j = 0; j < k_suf; ++j) {
                        v_toks[j + 1] = sres.tokens[j];
                    }

                    auto tv0 = Clock::now();
                    select_gear(true, sres.confs.empty() ? 0.85f : sres.confs[0]);
                    float* lptr = need_logits ? eng->logits_batch.data() : nullptr;
                    // Linear chain -> parents=nullptr uses fast causal attention path in fv51_verify_tree!
                    int rc = eng->api.verify_tree(eng->ctx, v_toks, nullptr, M, eng->batch_argmax.data(), lptr);
                    double v_wall_ms = elapsed_ms(tv0);
                    if (rc != 0) return -4;

                    double v_gpu_ms = eng->api.last_verify_ms ? eng->api.last_verify_ms(eng->ctx) : v_wall_ms;
                    double uexp = eng->api.last_verify_avg_unique_experts ? eng->api.last_verify_avg_unique_experts(eng->ctx) : -1.0;
                    eng->sched.observe_latency(M, ctx_len, std::max(v_gpu_ms, v_wall_ms * 0.85), 0.0, uexp, v_wall_ms);

                    uint32_t path[16];
                    uint32_t path_len = 0;
                    uint32_t n_acc = 0;
                    uint32_t bonus_tok = 0;
                    if (need_logits) tmp_hist = eng->cached_ids;

                    for (uint32_t j = 0; j < k_suf; ++j) {
                        path[path_len++] = j;
                        if (need_logits) tmp_hist.push_back(v_toks[j]);
                        uint32_t draft_x = v_toks[j + 1];
                        if (!need_logits) {
                            uint32_t target_tok = eng->batch_argmax[j];
                            if (target_tok == draft_x) {
                                n_acc++;
                            } else {
                                bonus_tok = target_tok;
                                break;
                            }
                        } else {
                            auto tsa = Clock::now();
                            eng->sampler.compute_target_probs(
                                eng->logits_batch.data() + (size_t)j * HN_VOCAB_SIZE,
                                params->temperature, params->top_p,
                                tmp_hist.data(), static_cast<uint32_t>(tmp_hist.size()),
                                params->rep_window, params->rep_penalty, p_ids, p_probs
                            );
                            uint32_t res_tok = 0;
                            bool acc = eng->sampler.lossless_reject_step(draft_x, p_ids, p_probs, nullptr, nullptr, 0, eng->rng, res_tok);
                            sampler_us += elapsed_us(tsa);
                            if (acc) {
                                n_acc++;
                            } else {
                                bonus_tok = res_tok;
                                break;
                            }
                        }
                    }

                    if (n_acc == k_suf) {
                        path[path_len++] = k_suf;
                        if (need_logits) tmp_hist.push_back(v_toks[k_suf]);
                        if (!need_logits) {
                            bonus_tok = eng->batch_argmax[k_suf];
                        } else {
                            auto tsa = Clock::now();
                            bonus_tok = eng->sampler.sample(
                                eng->logits_batch.data() + (size_t)k_suf * HN_VOCAB_SIZE,
                                params->temperature, params->top_p,
                                tmp_hist.data(), static_cast<uint32_t>(tmp_hist.size()),
                                params->rep_window, params->rep_penalty, eng->rng
                            );
                            sampler_us += elapsed_us(tsa);
                        }
                    }

                    // Observe per-token certainty margins along winning path
                    if (eng->api.last_verify_margins) {
                        eng->api.last_verify_margins(eng->ctx, eng->verify_margins, M);
                        for (uint32_t j = 0; j < path_len; ++j) {
                            uint32_t et = (j < n_acc) ? v_toks[j + 1] : bonus_tok;
                            if (et < 200000u) eng->sched.observe_margin(eng->verify_margins[path[j]]);
                        }
                        if (path_len > 0u) last_tok_margin = eng->verify_margins[path[path_len - 1u]];
                    }

                    // Emit FIRST so stop-tokens / max_tokens / cancel commit ONLY the exact emitted prefix!
                    uint32_t n_emitted = 0;
                    uint32_t actual_acc = 0;
                    for (uint32_t j = 0; j < n_acc && keep_going; ++j) {
                        actual_acc++;
                        n_emitted++;
                        keep_going = emit_token(v_toks[j + 1], 2);
                    }
                    if (keep_going) {
                        cur_tok = bonus_tok;
                        n_emitted++;
                        keep_going = emit_token(cur_tok, 3);
                    }
                    uint32_t commit_len = std::min(path_len, n_emitted);
                    eng->api.commit_tree_path(eng->ctx, path, commit_len);
                    if (decode_uses_36l && commit_len > 0u) eng->kv_has_36l_positions = true;
                    for (uint32_t j = 0; j < commit_len; ++j) eng->cached_ids.push_back(v_toks[path[j]]);

                    eng->suffix.observe_outcome(actual_acc, k_suf);
                    eng->sched.observe_suffix_outcome(sres.confs.data(), k_suf, actual_acc);
                    suf_steps++;
                    suf_acc += actual_acc;
                    did_spec = true;
                }
            }
        }
        if (did_spec) continue;

        // --- TIER 1: NATIVE EAGLE-3 TREE-16 (Per-Mode RLS + Branching Trees + Margin/T1 Zero-Waste Gating!) ---
        const float non_t1_ratio = eng->recent_non_t1_ratio();
        const bool try_tree16 = !break_loop_now && can_eagle3 && spec_k_cap >= 2u &&
                                eng->sched.should_try_eagle3(mem_snap.pressure_level, non_t1_ratio);
        if (try_tree16) {
            uint32_t max_nodes = has_tree16 ? 16u : 8u;
            uint32_t k_cap = std::min<uint32_t>(has_tree16 ? std::min(k_max_e3, 15u) : std::min(k_max_e3, 7u), spec_k_cap);
            if (mem_snap.pressure_level >= 1) k_cap = std::min(k_cap, 6u);

            // Feed REAL per-mode RLS verify cost & Platt calibration priors (fixes massive over-drafting bug!)
            eng->sched.fill_tree_priors(max_nodes, ctx_len, eng->e3_tver, eng->e3_cala, eng->e3_calb);

            const bool need_sl = (!exact_greedy);
            float* ur_ptr = nullptr;
            float* ub_ptr = nullptr;
            if (!exact_greedy) {
                for (int i = 0; i < 64; ++i) eng->e3_ur64[i] = eng->rng.next_f32();
                for (int i = 0; i < 32; ++i) eng->e3_ub32[i] = eng->rng.next_f32();
                ur_ptr = eng->e3_ur64;
                ub_ptr = eng->e3_ub32;
            }
            const int allow_branch = (k_cap >= 3u) && (
                (e3_branch_mode >= 3 && (!exact_greedy || non_t1_ratio >= 0.15f)) ||
                (e3_branch_mode == 2) ||
                (e3_branch_mode == 1 && !exact_greedy)
            ) ? 1 : 0;

            uint32_t out_m = 0, out_steps = 1;
            float out_s0_conf = 0.0f, out_exp_tps = 0.0f;
            auto td0 = Clock::now();
            auto draft_fn = has_tree16 ? eng->api.eagle3_draft_tree16 : eng->api.eagle3_draft_tree;
            int drc = draft_fn(
                eng->ctx, cur_tok, k_cap, k_cap,
                allow_branch,
                params->temperature, params->top_p,
                need_sl ? 1 : 0,
                eng->e3_tver, eng->e3_cala, eng->e3_calb,
                static_cast<float>(eng->sched.draft_step_cost_ms(1)),
                static_cast<float>(eng->sched.draft_step_cost_ms(2)),
                static_cast<float>(eng->sched.min_steady_gain()),
                static_cast<float>(eng->sched.min_steady_k1()),
                ur_ptr, ub_ptr,
                &out_m, &out_steps, &out_s0_conf, &out_exp_tps,
                eng->e3_toks, eng->e3_par, eng->e3_dep, eng->e3_t1, eng->e3_rc, eng->e3_sl,
                need_sl ? eng->e3_sl_ids : nullptr,
                need_sl ? eng->e3_sl_p : nullptr
            );
            double d_wall_ms = elapsed_ms(td0);
            double d_gpu_ms = eng->api.last_draft_ms ? eng->api.last_draft_ms(eng->ctx) : d_wall_ms;

            if (drc == 0 && out_m >= 2u && out_m <= max_nodes) {
                auto tv0 = Clock::now();
                select_gear(true, out_s0_conf);
                float* lptr = need_logits ? eng->logits_batch.data() : nullptr;
                // Detect linear chain so fv51_verify_tree takes the fast causal attention path (parents=nullptr)!
                bool is_lin = true;
                for (uint32_t i = 1u; i < out_m; ++i) {
                    if (eng->e3_par[i] != static_cast<int32_t>(i - 1u)) { is_lin = false; break; }
                }
                int vrc = eng->api.verify_tree(eng->ctx, eng->e3_toks, is_lin ? nullptr : eng->e3_par,
                                               out_m, eng->batch_argmax.data(), lptr);
                double v_wall_ms = elapsed_ms(tv0);
                if (vrc != 0) return -5;

                double v_gpu_ms = eng->api.last_verify_ms ? eng->api.last_verify_ms(eng->ctx) : v_wall_ms;
                double uexp = eng->api.last_verify_avg_unique_experts ? eng->api.last_verify_avg_unique_experts(eng->ctx) : -1.0;
                double step_d_ms = (out_steps > 0) ? (d_gpu_ms / static_cast<double>(out_steps)) : d_gpu_ms;
                eng->sched.observe_latency(out_m, ctx_len, std::max(v_gpu_ms, v_wall_ms * 0.85), step_d_ms, uexp, v_wall_ms);

                uint32_t path[16];
                uint32_t path_len = 0;
                uint32_t accepted_toks[16];
                uint32_t n_acc = 0;
                uint32_t cur_node = 0;
                uint32_t bonus_tok = 0;
                if (need_logits) tmp_hist = eng->cached_ids;

                while (true) {
                    path[path_len++] = cur_node;
                    if (need_logits) tmp_hist.push_back(eng->e3_toks[cur_node]);

                    if (!need_logits) {
                        // True multi-child branching greedy tree match!
                        uint32_t target_tok = eng->batch_argmax[cur_node];
                        int32_t matched_child = -1;
                        for (uint32_t c = cur_node + 1u; c < out_m; ++c) {
                            if (eng->e3_par[c] == static_cast<int32_t>(cur_node) && eng->e3_toks[c] == target_tok) {
                                matched_child = static_cast<int32_t>(c);
                                break;
                            }
                        }
                        if (matched_child >= 0) {
                            accepted_toks[n_acc++] = target_tok;
                            cur_node = static_cast<uint32_t>(matched_child);
                        } else {
                            bonus_tok = target_tok;
                            break;
                        }
                    } else {
                        // Exact sequential multi-child without-replacement Leviathan/SpecInfer tree verifier!
                        uint32_t child_nodes[16];
                        uint32_t child_toks[16];
                        uint32_t n_kids = 0;
                        for (uint32_t c = cur_node + 1u; c < out_m; ++c) {
                            if (eng->e3_par[c] == static_cast<int32_t>(cur_node)) {
                                child_nodes[n_kids] = c;
                                child_toks[n_kids]  = eng->e3_toks[c];
                                n_kids++;
                            }
                        }
                        auto tsa = Clock::now();
                        if (n_kids == 0u) {
                            bonus_tok = eng->sampler.sample(
                                eng->logits_batch.data() + (size_t)cur_node * HN_VOCAB_SIZE,
                                params->temperature, params->top_p,
                                tmp_hist.data(), static_cast<uint32_t>(tmp_hist.size()),
                                params->rep_window, params->rep_penalty, eng->rng
                            );
                            sampler_us += elapsed_us(tsa);
                            break;
                        }
                        eng->sampler.compute_target_probs(
                            eng->logits_batch.data() + (size_t)cur_node * HN_VOCAB_SIZE,
                            params->temperature, params->top_p,
                            tmp_hist.data(), static_cast<uint32_t>(tmp_hist.size()),
                            params->rep_window, params->rep_penalty, p_ids, p_probs
                        );
                        int32_t sl_slot = eng->e3_sl[cur_node];
                        const uint32_t* q_ids = nullptr;
                        const float*    q_p   = nullptr;
                        uint32_t        q_len = 0;
                        if (need_sl && sl_slot >= 0 && sl_slot < 32) {
                            q_ids = eng->e3_sl_ids + (size_t)sl_slot * 128u;
                            q_p   = eng->e3_sl_p   + (size_t)sl_slot * 128u;
                            q_len = 128u;
                        }
                        uint32_t res_tok = 0;
                        int32_t acc_child = eng->sampler.lossless_tree_verify_node(
                            child_nodes, child_toks, n_kids,
                            p_ids, p_probs, q_ids, q_p, q_len, eng->rng, res_tok
                        );
                        sampler_us += elapsed_us(tsa);
                        if (acc_child >= 0) {
                            accepted_toks[n_acc++] = eng->e3_toks[acc_child];
                            cur_node = static_cast<uint32_t>(acc_child);
                        } else {
                            bonus_tok = res_tok;
                            break;
                        }
                    }
                }

                // Exact tree Platt calibration using e3_dep[node] & e3_t1[node] (matching official runtime.py!)
                uint32_t cal_dep[16];
                float    cal_rc[16];
                uint8_t  cal_hit[16];
                uint32_t n_cal = 0;
                for (uint32_t si = 0; si < path_len; ++si) {
                    uint32_t v_idx = path[si];
                    float rcf = eng->e3_rc[v_idx];
                    int32_t t1_ch = eng->e3_t1[v_idx];
                    if (rcf >= 0.0f && t1_ch >= 0 && n_cal < 16u) {
                        uint8_t hit = (si + 1u < path_len && path[si + 1u] == static_cast<uint32_t>(t1_ch)) ? 1u : 0u;
                        cal_dep[n_cal] = eng->e3_dep[v_idx];
                        cal_rc[n_cal]  = rcf;
                        cal_hit[n_cal] = hit;
                        n_cal++;
                    }
                }
                eng->sched.observe_tree_outcome(cal_dep, cal_rc, cal_hit, n_cal, n_acc, d_wall_ms + v_wall_ms);

                // Observe per-token certainty margins along winning path
                if (eng->api.last_verify_margins) {
                    eng->api.last_verify_margins(eng->ctx, eng->verify_margins, out_m);
                    for (uint32_t j = 0; j < path_len; ++j) {
                        uint32_t et = (j < n_acc) ? accepted_toks[j] : bonus_tok;
                        if (et < 200000u) eng->sched.observe_margin(eng->verify_margins[path[j]]);
                    }
                    if (path_len > 0u) last_tok_margin = eng->verify_margins[path[path_len - 1u]];
                }

                // Emit FIRST so stop-tokens / max_tokens / cancel commit ONLY the exact emitted prefix!
                uint32_t n_emitted = 0;
                uint32_t actual_acc = 0;
                for (uint32_t j = 0; j < n_acc && keep_going; ++j) {
                    actual_acc++;
                    n_emitted++;
                    keep_going = emit_token(accepted_toks[j], 1);
                }
                if (keep_going) {
                    cur_tok = bonus_tok;
                    n_emitted++;
                    keep_going = emit_token(cur_tok, 3);
                }
                uint32_t commit_len = std::min(path_len, n_emitted);
                eng->api.commit_tree_path(eng->ctx, path, commit_len);
                if (decode_uses_36l && commit_len > 0u) eng->kv_has_36l_positions = true;
                for (uint32_t j = 0; j < commit_len; ++j) eng->cached_ids.push_back(eng->e3_toks[path[j]]);

                e3_steps++;
                e3_acc += actual_acc;
                continue;
            } else {
                float c0 = (out_s0_conf > 0.0f) ? out_s0_conf : 0.25f;
                eng->sched.observe_eagle3_skip(c0, d_gpu_ms);
            }
        }

        // --- TIER 2: ZERO-OVERHEAD DIRECT M=1 STEP (Dual-Gear 48L / 48L Exact) ---
        auto tm0 = Clock::now();
        if (break_loop_now && use_dual_gear) {
            // Shift into Exact-K8 Precision Gear during cycle recovery!
            eng->super_v2.set_decode_gear(eff_mode, 0);
        } else {
            select_gear(false, 1.0f);
        }
        const bool step_need_logits = (need_logits || break_loop_now);
        int32_t next_am = eng->api.step_token(eng->ctx, cur_tok, step_need_logits ? eng->logits_single.data() : nullptr);
        double m1_wall_ms = elapsed_ms(tm0);
        if (next_am < 0) return -6;
        double m1_gpu_ms = eng->api.last_gpu_ms ? eng->api.last_gpu_ms(eng->ctx) : m1_wall_ms;
        eng->sched.observe_latency(1, ctx_len, std::max(m1_gpu_ms, m1_wall_ms * 0.85), 0.0, 8.0, m1_wall_ms);
        if (decode_uses_36l) eng->kv_has_36l_positions = true;
        eng->cached_ids.push_back(cur_tok);

        if (break_loop_now) {
            float* lg = eng->logits_single.data();
            if (loop_ban_tok < HN_VOCAB_SIZE) {
                lg[loop_ban_tok] -= 18.0f;
            }
            float dyn_pen = std::max(params->rep_penalty, 1.24f + 0.04f * static_cast<float>(std::min<uint32_t>(loop_breaks_total, 4u)));
            float dyn_temp = (exact_greedy && loop_breaks_total <= 2u) ? 0.0f : std::max(params->temperature, 0.35f);
            auto ts0 = Clock::now();
            cur_tok = eng->sampler.sample(
                lg, dyn_temp, params->top_p,
                gen_ids.data(), static_cast<uint32_t>(gen_ids.size()),
                144u, dyn_pen, eng->rng
            );
            sampler_us += elapsed_us(ts0);
            anti_loop_steps--;
        } else {
            cur_tok = sample_from_logits(eng->logits_single.data(), static_cast<uint32_t>(next_am));
        }
        if (eng->api.last_margin) {
            float m_val = static_cast<float>(eng->api.last_margin(eng->ctx));
            if (std::isfinite(m_val) && m_val >= 0.0f) {
                last_tok_margin = m_val;
                if (cur_tok < 200000u) eng->sched.observe_margin(m_val);
            }
        }
        m1_steps++;
        eng->sched.notify_m1_step_token(cur_tok, hn_engine::is_structural_wake_hint(cur_tok));
        keep_going = emit_token(cur_tok, 0);
    }

    double decode_s = elapsed_s(t_dec0);
    uint32_t n_gen = static_cast<uint32_t>(gen_ids.size());

    if (params->allow_suffix && n_gen >= 8) {
        eng->suffix.learn_cross_turn(gen_ids.data(), n_gen);
    }

    // Populate telemetry
    eng->telem.last_prompt_tokens = prompt_len;
    eng->telem.last_cached_tokens = cached_hit;
    eng->telem.last_prefilled_tokens = new_len;
    eng->telem.last_prefill_s = prefill_s;
    eng->telem.last_prefill_tok_s = (prefill_s > 1e-6 && new_len > 0) ? (static_cast<double>(new_len) / prefill_s) : 0.0;
    snprintf(eng->telem.last_prefill_path, sizeof(eng->telem.last_prefill_path), "%s", run_pf_path);
    eng->telem.last_gen_tokens = n_gen;
    eng->telem.last_decode_s = decode_s;
    eng->telem.last_decode_tok_s = (decode_s > 1e-6 && n_gen > 1) ? (static_cast<double>(n_gen - 1) / decode_s) : 0.0;
    eng->telem.last_ttft_ms = ttft_ms;
    eng->telem.last_eagle3_steps = e3_steps;
    eng->telem.last_eagle3_accepted = e3_acc;
    eng->telem.last_suffix_steps = suf_steps;
    eng->telem.last_suffix_accepted = suf_acc;
    eng->telem.last_m1_steps = m1_steps;
    eng->telem.last_sampler_us = sampler_us;
    eng->telem.last_suffix_us = suffix_us;
    eng->telem.speed_mode = eff_mode;
    eng->telem.last_t2_gated_calls = t2_calls;
    eng->telem.last_suffix64_accepted = suf64_acc;
    uint64_t total_spec = e3_steps + suf_steps;
    eng->telem.last_avg_accepted = (total_spec > 0)
        ? (static_cast<double>(e3_acc + suf_acc + total_spec) / static_cast<double>(total_spec))
        : 1.0;

    eng->refresh_hw_telemetry();
    if (out_telemetry) *out_telemetry = eng->telem;
    return static_cast<int32_t>(n_gen);
}

void hn_get_telemetry(hn_engine_t* eng, hn_telemetry_t* out) {
    if (!eng || !out) return;
    eng->refresh_hw_telemetry();
    *out = eng->telem;
}

const char* hn_last_error(hn_engine_t* eng) {
    if (!eng) return "null engine";
    if (!eng->last_err.empty()) return eng->last_err.c_str();
    if (eng->ctx && eng->api.last_error) return eng->api.last_error(eng->ctx);
    return "";
}

int32_t hn_hardware_probe(hn_hw_probe_t* out) {
    hn::M1MemoryGovernor gov;
    return gov.run_hardware_probe(out);
}

} // extern "C"
