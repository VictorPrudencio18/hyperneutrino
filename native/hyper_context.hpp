#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string>
#include <vector>
#include <unordered_map>

namespace hn {

// Vocabulary metadata flags per token ID (200 KB static table)
enum VocabFlags : uint8_t {
    VF_NEWLINE    = 1u << 0,
    VF_PARA_BREAK = 1u << 1,
    VF_SENT_END   = 1u << 2,
    VF_STRUCT     = 1u << 3, // control tokens >= 200000, markdown headings, code fences
    VF_CONTENT    = 1u << 4, // contains alphanumeric character
    VF_DIGIT      = 1u << 5, // contains digit 0-9
    VF_ENTITY     = 1u << 6, // uppercase / identifier / CamelCase / snake_case
    VF_STOPWORD   = 1u << 7, // ultra-high-frequency EN/PT stopword
};

// Compact normalized vocabulary metadata (loaded once from tokenizer.json, ~2 MB RAM total)
struct VocabMetaTable {
    static constexpr uint32_t VOCAB_SIZE = 200058;
    bool loaded = false;
    std::vector<uint8_t>  flags;       // [VOCAB_SIZE]
    std::vector<uint32_t> stem_off;    // [VOCAB_SIZE + 1]
    std::vector<uint32_t> stem_hashes; // flat array of normalized FNV-1a 32-bit stem hashes

    void clear();
    void load(const uint8_t* fl, uint32_t vocab_n,
              const uint32_t* s_off, const uint32_t* s_hashes, uint32_t total_stems);

    inline uint8_t get_flags(uint32_t tid) const {
        if (loaded && tid < flags.size()) return flags[tid];
        if (tid >= 200000) return VF_STRUCT;
        return VF_CONTENT;
    }
};

// Zero-download, zero-GPU-cost Neutrino-2 weight-backed 256D SRHT neural embedding decoder.
// Reads exact rotated embedding coordinates directly from neutrino-2-mac.weights via F_NOCACHE pread()
// so OS unified page cache and Metal working set are NEVER polluted!
class NeutrinoEmbedder {
public:
    static constexpr uint32_t EMB_DIM = 256; // First 256 Hadamard-rotated dims (SRHT projection of 2304D)
    static constexpr uint32_t CACHE_SLOTS = 8192; // Direct-mapped cache: ~2.1 MB fixed RAM

    NeutrinoEmbedder();
    ~NeutrinoEmbedder();

    bool init(const char* weights_path);
    void close();
    bool ready() const { return ready_; }

    // Decode (or fetch from 2.1 MB cache) unit-normalized int8[256] rotated embedding for token_id.
    // Returns false for control/out-of-range tokens.
    bool get_token_vec(uint32_t token_id, int8_t out_q[EMB_DIM], float& out_scale);

private:
    struct CacheEntry {
        uint32_t tok_id = 0xFFFFFFFFu;
        float    scale  = 0.0f;
        int8_t   q[EMB_DIM];
    };

    bool ready_ = false;
    int  fd_    = -1;

    // Compact metadata + scale tables kept in RAM (~3.0 MB total; cuts pread syscalls in half!)
    std::vector<uint8_t>  tier_of_tok_; // [200058] (200 KB)
    std::vector<uint32_t> row_of_tok_;  // [200058] (800 KB)
    std::vector<uint16_t> q4_sc01_;     // [16384 * 2] first 2 fp16 scales (64 KB!)
    std::vector<uint16_t> q3_sc01_;     // [32768 * 2] first 2 fp16 scales (128 KB!)
    std::vector<uint16_t> tail_al_;     // [150848] fp16 scales (301 KB!)
    int8_t                vocab_lut_i8_[1024 * 4]; // 4 KB inline lattice LUT

    // File offsets inside neutrino-2-mac.weights (on-demand single pread, 0 resident RAM)
    uint64_t off_q4_q_    = 0;
    uint64_t off_q3_q_    = 0;
    uint64_t off_tail_p_  = 0;
    uint64_t off_t0_w_    = 0;

    std::vector<CacheEntry> cache_;
    bool decode_raw_256(uint32_t token_id, float out[EMB_DIM]);
};

struct HyperContextConfig {
    uint32_t virtual_max_seq     = 262144; // Default 256K virtual context (up to 1,048,576)
    uint32_t phys_max_seq        = 16384;  // Physical Metal 4 KV cache capacity
    uint32_t active_budget       = 6144;   // Max active prompt tokens when virtual paging activates
    uint32_t page_size           = 256;    // Target semantic page size (snapped to structural boundaries)
    uint32_t page_overlap        = 32;     // Boundary overlap to prevent splitting needles/facts
    uint32_t pin_head_tokens     = 256;    // Opening anchor tokens preserved right after system prefix
    uint32_t recency_tail_tokens = 1536;   // Minimum verbatim local recency tail tokens
    bool     enable_semantic     = true;   // Native Neutrino-2 256D neural semantic similarity
    bool     enable_multihop     = true;   // 2-hop bridging entity expansion
    bool     enable_global_map   = true;   // Compact structural outline across all paged regions
    bool     enable_nvme_spill   = true;   // Spill raw virtual archive > 64K tokens to NVMe file
};

struct HyperContextStats {
    bool     virtual_active    = false;
    uint32_t total_input_toks  = 0;
    uint32_t active_toks       = 0;
    uint32_t total_pages       = 0;
    uint32_t selected_pages    = 0;
    uint32_t multihop_pages    = 0;
    uint32_t pinned_toks       = 0;
    uint32_t tail_toks         = 0;
    uint32_t map_toks          = 0;
    double   index_ms          = 0.0;
    double   retrieve_ms       = 0.0;
    uint64_t ram_bytes         = 0;
    bool     nvme_spilled      = false;
    double   compression_ratio = 1.0;
};

struct ContextPageInfo {
    uint32_t page_id     = 0;
    uint32_t start_tok   = 0; // inclusive index in virtual prompt
    uint32_t end_tok     = 0; // exclusive index in virtual prompt
    uint32_t role_tok    = 200000; // active Neutrino-2 role token for this page
    float    score       = 0.0f;
    bool     is_multihop = false;
};

struct HyperContextResult {
    std::vector<uint32_t>        active_ids;
    uint32_t                     active_sys_prefix_len = 0;
    std::vector<ContextPageInfo> selected_pages;
    HyperContextStats            stats;
};

// HyperContext-M1: Native C++17 Virtual Paged + 4-Signal Neural-Hybrid Long-Context Engine.
// Supports 200K - 1M+ token contexts on 8 GB Apple M1 with < 10 MB RAM overhead and < 150 ms latency!
class HyperContextEngine {
public:
    HyperContextEngine();
    ~HyperContextEngine();

    bool init(const char* weights_path, const char* cache_dir, const HyperContextConfig& cfg);
    void set_config(const HyperContextConfig& cfg);
    const HyperContextConfig& config() const { return cfg_; }

    void set_vocab_meta(const uint8_t* flags, uint32_t vocab_n,
                        const uint32_t* stem_off, const uint32_t* stem_hashes, uint32_t total_stems);

    // Optional pre-tokenized gap marker templates (e.g. "\n[... omitted ...]\n" or role wrappers)
    void set_marker_tokens(const uint32_t* gap_toks, uint32_t gap_len,
                           const uint32_t* map_hdr_toks, uint32_t map_hdr_len,
                           const uint32_t* map_end_toks, uint32_t map_end_len);

    // Optional pre-tokenized notice inserted once during epoch-pinned multi-turn compaction
    void set_agent_notice_tokens(const uint32_t* notice_toks, uint32_t notice_len);

    void clear();

    // Main entry point: given an arbitrarily long prompt (up to 1M tokens),
    // either passes it through verbatim if it fits in `phys_limit`, OR builds
    // a chronologically ordered, template-safe, 4-zone Active Working Context <= `target_budget`.
    HyperContextResult build_active_context(
        const uint32_t* prompt_ids,
        uint32_t        prompt_len,
        uint32_t        sys_prefix_len,
        uint32_t        reserve_gen_tokens,
        const uint32_t* explicit_query_ids = nullptr,
        uint32_t        explicit_query_len = 0,
        uint32_t        override_active_budget = 0
    );

    // Query top-K pages directly (used by Python diagnostics, Studio UI inspector, and Map-Reduce)
    std::vector<ContextPageInfo> search_pages(
        const uint32_t* query_ids,
        uint32_t        query_len,
        uint32_t        top_k
    );

    uint64_t estimated_ram_bytes() const;
    const HyperContextStats& last_stats() const { return last_stats_; }

private:
    struct Page {
        uint32_t start = 0;
        uint32_t end   = 0;
        uint32_t len   = 0;
        uint32_t role_tok = 200000;
        uint32_t content_len = 0;
        // High-value representative tokens for fast Global Structural Map & 2-hop bridging
        uint32_t rep_toks[8];
        uint8_t  n_rep = 0;
        // Unit-normalized mean-centered Neutrino-2 256D embedding (256 bytes/page!)
        int8_t   emb_q[NeutrinoEmbedder::EMB_DIM];
        bool     has_emb = false;
    };

    // Compact posting entry (6 bytes packed -> 8 bytes aligned)
    struct Posting {
        uint32_t page_id;
        uint16_t tf;
        uint16_t pad;
    };

    HyperContextConfig cfg_;
    VocabMetaTable     vocab_;
    NeutrinoEmbedder   embedder_;
    std::string        cache_dir_;

    // Optional marker tokens
    std::vector<uint32_t> gap_marker_toks_;
    std::vector<uint32_t> map_hdr_toks_;
    std::vector<uint32_t> map_end_toks_;
    std::vector<uint32_t> agent_notice_toks_;

    // Sticky epoch-pinned sliding window state for KV-cache-stable multi-turn/agentic sessions (OpenCode)
    bool     epoch_active_    = false;
    uint64_t epoch_prefix_fp_ = 0;
    uint32_t epoch_pin_end_   = 0;
    uint32_t epoch_cut_pos_   = 0;
    uint64_t epoch_cut_hash_  = 0;

    // Cached virtual token archive (incremental prefix reuse across turns!)
    std::vector<uint32_t> archive_toks_;
    uint64_t              archive_hash_ = 0;
    int                   spill_fd_ = -1;
    std::string           spill_path_;
    uint32_t              spilled_len_ = 0;
    uint32_t              indexed_prefix_len_ = 0;
    uint64_t              indexed_prefix_hash_ = 0;

    // Pageable region bounds for currently indexed archive
    uint32_t              idx_zone_start_ = 0;
    uint32_t              idx_zone_end_   = 0;
    std::vector<Page>     pages_;
    float                 avg_page_len_   = 256.0f;

    // Dual compact inverted indices: exact token IDs + normalized accent/case/identifier stems
    std::unordered_map<uint32_t, std::vector<Posting>> tok_index_;
    std::unordered_map<uint32_t, std::vector<Posting>> stem_index_;
    std::vector<float>    corpus_mean_emb_; // [256]

    HyperContextStats     last_stats_;

    // Internal pipeline steps
    void ensure_indexed(const uint32_t* prompt_ids, uint32_t zone_start, uint32_t zone_end);
    void build_pages(const uint32_t* prompt_ids, uint32_t zone_start, uint32_t zone_end);
    void build_indices_and_embeddings(const uint32_t* prompt_ids);
    void spill_cold_archive(const uint32_t* prompt_ids, uint32_t prompt_len);

    void extract_query(const uint32_t* prompt_ids, uint32_t prompt_len,
                       uint32_t zone_start, uint32_t tail_start,
                       std::vector<uint32_t>& out_q, std::vector<float>& out_w) const;

    void score_pages_hybrid(const uint32_t* prompt_ids,
                            const std::vector<uint32_t>& q_toks,
                            const std::vector<float>& q_weights,
                            std::vector<float>& out_scores);

    void extract_bridging_query(const uint32_t* prompt_ids,
                                const std::vector<uint32_t>& seed_pages,
                                const std::vector<uint32_t>& orig_q,
                                std::vector<uint32_t>& out_bridge_q,
                                std::vector<float>& out_bridge_w) const;

    float compute_tok_idf(uint32_t tid) const;
    float compute_stem_idf(uint32_t sh) const;
};

} // namespace hn
