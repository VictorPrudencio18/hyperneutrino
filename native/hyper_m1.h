#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HN_VOCAB_SIZE 200058
#define HN_API __attribute__((visibility("default")))

#define HN_SPEED_LOSSLESS 0
#define HN_SPEED_BALANCED 1
#define HN_SPEED_ULTRA    2

typedef struct {
    const char* dylib_path;         // path to libfermion_n2.dylib
    const char* model_path;         // path to neutrino-2-mac.weights
    const char* metallib_path;      // path to fermion_n2.metallib
    const char* draft_path;         // optional path to neutrino-2-draft-mac-v4.weights (NULL to disable)
    const char* kv_cache_dir;       // optional dir for persistent NVMe .fkvsnap + .hctx virtual archive
    const char* kv_mode;            // "k3v2" (compact), "k4v2" (balanced), "fp16"
    uint32_t    max_seq;            // total supported virtual context window (default 262144 = 256K, up to 1048576 = 1M)
    uint32_t    prefill_chunk;      // chunk size for Metal prefill (default 256)
    float       gpu_mem_frac;       // Metal budget fraction (default 1.0f with NO_PRETOUCH=1)
    int32_t     enable_eagle3;      // 1 = load EAGLE-3 after prefill-first init, 0 = suffix-only
    int32_t     warm_psos;          // 1 = pre-warm Metal PSOs at startup (eliminates Turn-0 6.9s stall)
    int32_t     surgical_madvise;   // 1 = MADV_WILLNEED on tiny hot metadata only
    int32_t     quiet;              // 0 = print diagnostics, 1 = quiet

    // HyperContext-M1 (200K - 1M+ Virtual Paged Long-Context Engine for 8 GB Apple M1)
    uint32_t    phys_max_seq;       // Physical Metal 4 KV capacity (0 = auto: 20480 on 8GB M1, 32768 on 16GB+)
    uint32_t    active_ctx_budget;  // Target active prompt tokens when virtual paging activates (0 = auto: 4096 on 8GB, 8192 on 16GB+)
    uint32_t    page_size;          // Semantic page size in tokens (0 = default 256)
    int32_t     kv_blk_skip;        // -1 = auto-dynamic (OFF <=4K exact, ON >4K fast), 0 = OFF, 1 = ON
    int32_t     enable_virtual_ctx; // 1 = enable HyperContext-M1 virtual paging (default), 0 = strict physical cap
    int32_t     enable_semantic_ctx;// 1 = enable native Neutrino-2 256D embedding semantic scoring
    int32_t     enable_multihop_ctx;// 1 = enable 2-hop bridging entity expansion across 200K+

    // Super Engine v2 (36L NormBridge + MoE-Spec + T3-Skip + 98K Adaptive-T2 + Suffix-64 Linear Rollback)
    int32_t     speed_mode;         // 0=lossless (48L exact), 1=balanced (48L+MoE-Spec), 2=ultra (36L+NormBridge, default)
    const char* bridge_path;        // optional path to bridge_36l_v2.bin (NULL = auto-locate next to dylib)
} hn_config_t;

typedef struct {
    uint32_t max_tokens;
    float    temperature;          // 0.0f = exact greedy
    float    top_p;                // 0.95f
    float    rep_penalty;          // 1.0f = off (exact greedy), 1.05f = CTRL penalty
    uint32_t rep_window;           // 256
    uint64_t seed;                 // 0 = random
    int32_t  has_seed;             // 1 = deterministic seeded sampling
    int32_t  allow_eagle3;         // 1 = enable M1 adaptive EAGLE-3
    int32_t  allow_suffix;         // 1 = enable C++ Suffix Automaton
    int32_t  force_m1_only;        // 1 = bypass all speculation (pure M=1 baseline)
    uint32_t k_max_eagle3;         // default 7 (M<=8 optimal for M1)
    uint32_t k_max_suffix;         // default 15 (M<=16)
    const uint32_t* stop_token_ids;
    uint32_t num_stop_tokens;
    uint32_t sys_prefix_len;       // optional static system prefix length for Tier-2 suffix + NVMe snap
    int32_t  thinking_budget;      // -1 = unlimited, 0 = no thinking cap, >0 = token budget
    uint32_t think_start_tok;      // 200008
    uint32_t think_end_tok;        // 200010
    uint32_t text_open_tok;        // 200004
    uint32_t model_open_tok;       // 200001

    // Optional per-request HyperContext-M1 controls
    const uint32_t* query_ids;     // optional explicit query token IDs for virtual paging (NULL = auto extract)
    uint32_t        query_len;     // length of query_ids
    uint32_t        active_budget_override; // 0 = engine default, >0 = override active prompt budget
    int32_t         speed_mode;    // -1 = inherit engine default, 0=lossless, 1=balanced, 2=ultra
} hn_gen_params_t;

typedef struct {
    // Hardware
    char     chip_name[64];
    uint32_t gpu_cores;
    uint32_t cpu_p_cores;
    uint32_t cpu_e_cores;
    uint64_t total_ram_bytes;
    uint64_t gpu_budget_bytes;
    uint64_t gpu_allocated_bytes;
    uint64_t phys_footprint_bytes;
    uint64_t compressed_bytes;
    uint64_t os_available_bytes;
    int32_t  memory_pressure_level; // 0=normal, 1=warn, 2=critical

    // Engine state
    uint32_t max_seq;              // Total virtual context window (e.g. 262144)
    uint32_t phys_max_seq;         // Physical Metal 4 KV cache capacity (e.g. 16384)
    uint32_t active_ctx_budget;    // Active working prompt budget when paging
    uint32_t kv_pos;
    uint64_t kv_bytes;
    char     kv_mode[16];
    int32_t  kv_blk_skip_active;
    int32_t  chunked_prefill_ready;
    int32_t  eagle3_loaded;
    int32_t  eagle3_active;         // currently awake vs sleeping
    int32_t  eagle3_sleeping;
    double   init_time_s;

    // Last request metrics
    uint32_t last_prompt_tokens;    // Total logical/virtual prompt tokens submitted
    uint32_t last_cached_tokens;
    uint32_t last_prefilled_tokens;
    double   last_prefill_s;
    double   last_prefill_tok_s;
    char     last_prefill_path[32]; // "cache_live" | "cache_snap" | "cache_disk" | "tree16" | "chunked" | "step"
    uint32_t last_gen_tokens;
    double   last_decode_s;
    double   last_decode_tok_s;
    double   last_ttft_ms;
    double   last_t1_ema_ms;
    double   last_draft_ema_ms;
    double   last_avg_accepted;
    uint64_t last_eagle3_steps;
    uint64_t last_eagle3_accepted;
    uint64_t last_suffix_steps;
    uint64_t last_suffix_accepted;
    uint64_t last_m1_steps;
    uint64_t last_sampler_us;
    uint64_t last_suffix_us;
    uint64_t prefix_cache_hits;

    // HyperContext-M1 Virtual Paging Telemetry
    int32_t  virtual_ctx_enabled;
    int32_t  last_virtual_active;
    uint32_t last_virtual_input_tokens;
    uint32_t last_active_prompt_tokens;
    uint32_t last_total_pages;
    uint32_t last_selected_pages;
    uint32_t last_multihop_pages;
    double   last_ctx_index_ms;
    double   last_ctx_retrieve_ms;
    uint64_t ctx_ram_bytes;
    int32_t  ctx_nvme_spilled;
    double   last_ctx_compression;

    // Super Engine v2 Telemetry
    int32_t  speed_mode;
    int32_t  bridge_loaded;
    double   bridge_val_cos;
    uint64_t last_t2_gated_calls;
    uint64_t last_suffix64_accepted;
} hn_telemetry_t;

typedef struct {
    uint32_t page_id;
    uint32_t start_tok;
    uint32_t end_tok;
    uint32_t role_tok;
    float    score;
    int32_t  is_multihop;
} hn_page_hit_t;

// Callback invoked for each generated token; return 0 to continue, non-zero to stop early.
typedef int (*hn_token_cb_t)(uint32_t token_id, int32_t source_tag, void* user_data);
// source_tag: 0=m1_direct, 1=eagle3_accepted, 2=suffix_accepted, 3=bonus_token, 4=forced_wrap

typedef struct hn_engine hn_engine_t;

HN_API hn_engine_t* hn_create(const hn_config_t* cfg);
HN_API void         hn_destroy(hn_engine_t* eng);
HN_API void         hn_reset_cache(hn_engine_t* eng, int clear_snapshots);

// Provide compact normalized vocabulary metadata (~2 MB) for HyperContext-M1 sub-identifier & boundary awareness
HN_API void hn_set_vocab_meta(
    hn_engine_t*    eng,
    const uint8_t*  flags,
    uint32_t        vocab_n,
    const uint32_t* stem_off,
    const uint32_t* stem_hashes,
    uint32_t        total_stems
);

// Provide tokenized gap/map markers for HyperContext-M1 active context assembly
HN_API void hn_set_ctx_markers(
    hn_engine_t*    eng,
    const uint32_t* gap_toks,
    uint32_t        gap_len,
    const uint32_t* map_hdr_toks,
    uint32_t        map_hdr_len,
    const uint32_t* map_end_toks,
    uint32_t        map_end_len
);

// Provide tokenized compaction notice for epoch-pinned multi-turn/agentic sessions (OpenCode)
HN_API void hn_set_agent_notice(
    hn_engine_t*    eng,
    const uint32_t* notice_toks,
    uint32_t        notice_len
);

// Plan/inspect HyperContext-M1 active context without running GPU forward pass.
// Returns length of planned active context written into out_active_ids (up to out_active_cap), or < 0 on error.
HN_API int32_t hn_plan_virtual_context(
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
);

// Run prefill + full native generation loop (streaming via cb)
// Accepts prompts up to eng->max_seq (200K - 1M+ via HyperContext-M1!).
// Returns number of generated tokens, or < 0 on error.
HN_API int32_t hn_generate(
    hn_engine_t*           eng,
    const uint32_t*        prompt_ids,
    uint32_t               prompt_len,
    const hn_gen_params_t* params,
    hn_token_cb_t          cb,
    void*                  user_data,
    uint32_t*              out_tokens,      // optional buffer of size params->max_tokens
    hn_telemetry_t*        out_telemetry    // optional telemetry snapshot
);

// Low-level exact prefill + single step for precision verification & benchmarks
HN_API int32_t hn_prefill_only(
    hn_engine_t*    eng,
    const uint32_t* prompt_ids,
    uint32_t        prompt_len,
    int32_t         mode,           // 0=auto(HyperPrefill), 1=native_chunked, 2=tree16, 3=serial_step
    int32_t         need_logits,
    float*          out_logits,     // optional [HN_VOCAB_SIZE]
    double*         out_elapsed_s
);

HN_API int32_t hn_step_token_raw(
    hn_engine_t* eng,
    uint32_t     token_id,
    int32_t      need_logits,
    float*       out_logits         // optional [HN_VOCAB_SIZE]
);

HN_API void hn_get_telemetry(hn_engine_t* eng, hn_telemetry_t* out);
HN_API const char* hn_last_error(hn_engine_t* eng);

// Hardware & Metal 4 micro-benchmark probe
typedef struct {
    char     device_name[64];
    uint32_t gpu_cores;
    uint32_t cpu_p_cores;
    uint32_t cpu_e_cores;
    uint64_t total_ram_bytes;
    uint64_t recommended_working_set_bytes;
    uint64_t max_buffer_bytes;
    uint64_t max_threadgroup_mem_bytes;
    double   measured_mem_bw_gbps;
    double   measured_fp16_tflops;
} hn_hw_probe_t;

HN_API int32_t hn_hardware_probe(hn_hw_probe_t* out);

#ifdef __cplusplus
}
#endif
