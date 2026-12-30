#pragma once
#include <stdint.h>
#include <vector>
#include <unordered_map>

namespace hn {

struct SuffixDraftResult {
    std::vector<uint32_t> tokens;
    std::vector<float>    confs;
    uint32_t              match_len = 0;
    float                 agreement0 = 0.0f;
    bool                  is_static = false;
};

// Blazing-fast C++17 Multi-Tier Suffix Automaton / Rolling N-Gram Drafter (<15 us lookup, 0 MB GPU)
class SuffixEngine {
public:
    static constexpr uint32_t MAX_NGRAM = 24;
    static constexpr uint32_t MIN_NGRAM = 4;
    static constexpr size_t   MAX_OCC_PER_KEY = 24;
    static constexpr size_t   MAX_STATIC_OCC = 12;
    static constexpr size_t   MAX_MEMORY_TOKENS = 16384;

    SuffixEngine();

    void reset_live(const uint32_t* prompt_tokens, uint32_t len, bool clear_static = false);
    void clear_cross_turn();
    void set_static_prefix(const uint32_t* static_tokens, uint32_t len);
    void extend_live(const uint32_t* new_tokens, uint32_t len);
    void append_live(uint32_t tok);
    void learn_cross_turn(const uint32_t* gen_tokens, uint32_t len);

    void observe_outcome(uint32_t n_accepted, uint32_t k_proposed);

    // Propose up to max_len speculative continuation tokens given optional trailing token
    SuffixDraftResult draft_adaptive(uint32_t max_len, uint32_t trailing_token, bool has_trailing) const;

    size_t live_size() const { return live_tokens_.size(); }

private:
    struct OccList {
        uint32_t count = 0;
        uint32_t pos[MAX_OCC_PER_KEY];
        void push(uint32_t p) {
            if (count < MAX_OCC_PER_KEY) {
                pos[count++] = p;
            } else {
                // Shift left (keep most recent occurrences)
                for (size_t i = 1; i < MAX_OCC_PER_KEY; ++i) pos[i - 1] = pos[i];
                pos[MAX_OCC_PER_KEY - 1] = p;
            }
        }
    };

    static uint64_t hash_ngram(const uint32_t* ptr, uint32_t k);
    static void index_sparse_anchors(
        const std::vector<uint32_t>& toks,
        std::unordered_map<uint64_t, OccList>& idx,
        uint32_t start_pos, uint32_t end_pos
    );

    SuffixDraftResult lookup_table(
        const std::vector<uint32_t>& table_tokens,
        const std::unordered_map<uint64_t, OccList>& table_index,
        const uint32_t* query_tail, uint32_t qlen,
        uint32_t max_len, uint32_t min_k, bool is_static_tbl
    ) const;

    uint32_t adaptive_width(uint32_t match_len, float agreement0, uint32_t k_cap, bool is_static) const;

    std::vector<uint32_t> live_tokens_;
    std::unordered_map<uint64_t, OccList> live_index_;

    std::vector<uint32_t> static_tokens_;
    std::unordered_map<uint64_t, OccList> static_index_;

    // Tier-3: Cross-turn recurring pattern memory (idioms, code snippets, PT/EN phrases)
    std::vector<uint32_t> mem_tokens_;
    std::unordered_map<uint64_t, OccList> mem_index_;

    float rolling_agreement_ = 1.0f;
    int   fail_cooldown_ = 0;
};

} // namespace hn
