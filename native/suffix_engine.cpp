#include "suffix_engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace hn {

SuffixEngine::SuffixEngine() {
    live_tokens_.reserve(8192);
    live_index_.reserve(32768);
    static_tokens_.reserve(4096);
    static_index_.reserve(16384);
    mem_tokens_.reserve(MAX_MEMORY_TOKENS);
    mem_index_.reserve(32768);
}

static inline uint64_t finalize_suffix_hash(uint64_t h, uint32_t k) {
    h ^= static_cast<uint64_t>(k) * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

uint64_t SuffixEngine::hash_ngram(const uint32_t* ptr, uint32_t k) {
    // Backward rolling FNV-1a from ptr[k-1] down to ptr[0] so {4,6,8,12} anchors share ONE 12-step loop!
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t d = 1; d <= k; ++d) {
        h ^= static_cast<uint64_t>(ptr[k - d]);
        h *= 1099511628211ULL;
    }
    return finalize_suffix_hash(h, k);
}

void SuffixEngine::index_sparse_anchors(
    const std::vector<uint32_t>& toks,
    std::unordered_map<uint64_t, SuffixEngine::OccList>& idx,
    uint32_t start_pos, uint32_t end_pos
) {
    const uint32_t* data = toks.data();
    for (uint32_t pos = start_pos; pos < end_pos; ++pos) {
        uint32_t max_d = std::min<uint32_t>(12u, pos);
        uint64_t h = 14695981039346656037ULL;
        for (uint32_t d = 1; d <= max_d; ++d) {
            h ^= static_cast<uint64_t>(data[pos - d]);
            h *= 1099511628211ULL;
            if (d == 4u || d == 6u || d == 8u || d == 12u) {
                idx[finalize_suffix_hash(h, d)].push(pos);
            }
        }
    }
}

void SuffixEngine::reset_live(const uint32_t* prompt_tokens, uint32_t len, bool clear_static) {
    live_tokens_.clear();
    live_index_.clear();
    rolling_agreement_ = 1.0f;
    fail_cooldown_ = 0;
    if (clear_static) {
        static_tokens_.clear();
        static_index_.clear();
    }
    if (prompt_tokens && len > 0) {
        // Bound live suffix indexing to the most recent 16,384 tokens to keep RAM < 16 MB even at 200K+ context!
        uint32_t start = (len > 16384u) ? (len - 16384u) : 0u;
        extend_live(prompt_tokens + start, len - start);
    }
}

void SuffixEngine::set_static_prefix(const uint32_t* static_tokens, uint32_t len) {
    if (!static_tokens || len == 0) {
        static_tokens_.clear();
        static_index_.clear();
        return;
    }
    uint32_t start = (len > 16384) ? (len - 16384) : 0;
    uint32_t n = len - start;
    if (n == static_tokens_.size() &&
        std::memcmp(static_tokens_.data(), static_tokens + start, n * sizeof(uint32_t)) == 0) {
        return; // Unchanged
    }
    static_tokens_.assign(static_tokens + start, static_tokens + len);
    static_index_.clear();
    if (n > 4u) index_sparse_anchors(static_tokens_, static_index_, 4u, n);
}

void SuffixEngine::extend_live(const uint32_t* new_tokens, uint32_t len) {
    if (!new_tokens || len == 0) return;
    uint32_t base = static_cast<uint32_t>(live_tokens_.size());
    live_tokens_.insert(live_tokens_.end(), new_tokens, new_tokens + len);
    uint32_t n = static_cast<uint32_t>(live_tokens_.size());
    uint32_t start_pos = std::max(base, MIN_NGRAM);
    if (n > start_pos) index_sparse_anchors(live_tokens_, live_index_, start_pos, n);
}

void SuffixEngine::append_live(uint32_t tok) {
    extend_live(&tok, 1);
}

void SuffixEngine::clear_cross_turn() {
    mem_tokens_.clear();
    mem_index_.clear();
}

void SuffixEngine::learn_cross_turn(const uint32_t* gen_tokens, uint32_t len) {
    if (!gen_tokens || len < 6) return;
    // Cap cross-turn memory cleanly at MAX_MEMORY_TOKENS
    if (mem_tokens_.size() + len > MAX_MEMORY_TOKENS) {
        // Keep the newest half to stay bounded and fresh
        size_t keep = std::min(mem_tokens_.size(), MAX_MEMORY_TOKENS / 2);
        std::vector<uint32_t> tail(mem_tokens_.end() - keep, mem_tokens_.end());
        mem_tokens_.swap(tail);
        mem_index_.clear();
        uint32_t mn = static_cast<uint32_t>(mem_tokens_.size());
        if (mn > 4u) index_sparse_anchors(mem_tokens_, mem_index_, 4u, mn);
    }
    uint32_t base = static_cast<uint32_t>(mem_tokens_.size());
    mem_tokens_.insert(mem_tokens_.end(), gen_tokens, gen_tokens + len);
    uint32_t n = static_cast<uint32_t>(mem_tokens_.size());
    uint32_t sp = std::max(base, 4u);
    if (n > sp) index_sparse_anchors(mem_tokens_, mem_index_, sp, n);
}

void SuffixEngine::observe_outcome(uint32_t n_accepted, uint32_t k_proposed) {
    if (k_proposed == 0) return;
    if (n_accepted == 0) {
        fail_cooldown_ = 3;
        rolling_agreement_ = 0.5f;
    } else if (n_accepted >= 2) {
        fail_cooldown_ = 0;
        rolling_agreement_ = 1.0f;
    } else {
        if (fail_cooldown_ > 0) fail_cooldown_--;
        rolling_agreement_ = (fail_cooldown_ == 0) ? 1.0f : 0.75f;
    }
}

SuffixDraftResult SuffixEngine::lookup_table(
    const std::vector<uint32_t>& table_tokens,
    const std::unordered_map<uint64_t, OccList>& table_index,
    const uint32_t* query_tail, uint32_t qlen,
    uint32_t max_len, uint32_t min_k, bool is_static_tbl
) const {
    SuffixDraftResult res;
    res.is_static = is_static_tbl;
    uint32_t tlen = static_cast<uint32_t>(table_tokens.size());
    if (qlen < min_k || tlen <= min_k || max_len == 0) return res;

    uint32_t best_k = 0;
    uint32_t active[MAX_OCC_PER_KEY];
    uint32_t n_active = 0;

    // Probe sparse anchors {12, 8, 6, 4} longest-first, then extend backwards up to MAX_NGRAM=24!
    static constexpr uint32_t kAnchors[4] = {12u, 8u, 6u, 4u};
    const uint32_t* tdata = table_tokens.data();
    const uint32_t max_ext = std::min(MAX_NGRAM, qlen);

    for (uint32_t a : kAnchors) {
        if (a < min_k && a != 4u) continue;
        if (a > qlen) continue;
        uint64_t h = hash_ngram(query_tail + (qlen - a), a);
        auto it = table_index.find(h);
        if (it == table_index.end()) continue;
        const OccList& occ = it->second;
        uint32_t cand_pos[MAX_OCC_PER_KEY];
        uint32_t cand_len[MAX_OCC_PER_KEY];
        uint32_t n_cand = 0;
        uint32_t local_best = 0;
        for (uint32_t i = 0; i < occ.count; ++i) {
            uint32_t p = occ.pos[i];
            if (p >= tlen || p < a) continue;
            // Verify anchor exact match (0 hash collision risk!)
            if (std::memcmp(tdata + p - a, query_tail + (qlen - a), a * sizeof(uint32_t)) != 0) continue;
            // Extend backwards to exact maximal match length up to MAX_NGRAM
            uint32_t mlen = a;
            uint32_t lim = std::min(max_ext, p);
            while (mlen < lim && tdata[p - mlen - 1u] == query_tail[qlen - mlen - 1u]) {
                mlen++;
            }
            if (mlen < min_k) continue;
            cand_pos[n_cand] = p;
            cand_len[n_cand] = mlen;
            n_cand++;
            if (mlen > local_best) local_best = mlen;
        }
        if (n_cand > 0 && local_best > best_k) {
            best_k = local_best;
            n_active = 0;
            for (uint32_t i = 0; i < n_cand; ++i) {
                if (cand_len[i] == local_best) active[n_active++] = cand_pos[i];
            }
            // If we matched at least the anchor + 1 or matched the longest anchor (12), no shorter anchor can beat it
            if (best_k >= 12u || a >= 8u) break;
        }
    }

    if (best_k == 0 || n_active == 0) return res;

    res.match_len = best_k;
    res.tokens.reserve(max_len);
    res.confs.reserve(max_len);

    // Recency-weighted voting across matched continuations
    for (uint32_t step = 0; step < max_len && n_active > 0; ++step) {
        // Small fixed-size voting table (n_active <= 24)
        uint32_t vote_tok[MAX_OCC_PER_KEY];
        float    vote_w[MAX_OCC_PER_KEY];
        uint32_t n_votes = 0;
        float tot_w = 0.0f;

        for (uint32_t r = 0; r < n_active; ++r) {
            uint32_t idx = active[r] + step;
            if (idx >= tlen) continue;
            uint32_t tok = table_tokens[idx];
            float w = 1.0f + 0.18f * static_cast<float>(r); // newer occurrence weighs more
            tot_w += w;
            bool found = false;
            for (uint32_t v = 0; v < n_votes; ++v) {
                if (vote_tok[v] == tok) { vote_w[v] += w; found = true; break; }
            }
            if (!found && n_votes < MAX_OCC_PER_KEY) {
                vote_tok[n_votes] = tok;
                vote_w[n_votes] = w;
                n_votes++;
            }
        }
        if (n_votes == 0 || tot_w <= 0.0f) break;

        uint32_t best_v = 0;
        for (uint32_t v = 1; v < n_votes; ++v) {
            if (vote_w[v] > vote_w[best_v]) best_v = v;
        }
        uint32_t win_tok = vote_tok[best_v];
        float ag = vote_w[best_v] / tot_w;
        if (step == 0) res.agreement0 = ag;

        float base_prior = 1.0f - std::exp(-0.48f * (static_cast<float>(best_k) + 0.35f * static_cast<float>(step)));
        float decay = (best_k >= 6 && ag >= 0.999f) ? 0.972f : 0.88f;
        float conf = std::min(0.990f, std::max(0.05f, ag * base_prior * decay));
        res.tokens.push_back(win_tok);
        res.confs.push_back(conf);

        // Filter active positions that agree with win_tok
        uint32_t next_active = 0;
        for (uint32_t r = 0; r < n_active; ++r) {
            uint32_t idx = active[r] + step;
            if (idx < tlen && table_tokens[idx] == win_tok) {
                active[next_active++] = active[r];
            }
        }
        n_active = next_active;
    }

    return res;
}

uint32_t SuffixEngine::adaptive_width(uint32_t match_len, float agreement0, uint32_t k_cap, bool is_static) const {
    if (k_cap == 0 || match_len <= 3) return 0; // shcb M=1 is 15-21 tok/s -> skip noisy 2..3-gram coincidences!
    bool unanimous = (agreement0 >= 0.999f);
    // Super Engine v2 Suffix-64 Linear Rollback path (when caller requests k_cap > 15!)
    if (k_cap > 15u && unanimous) {
        if (match_len >= 8) return std::min(k_cap, 63u);
        if (match_len >= 6) return std::min(k_cap, 31u);
    }
    // Calibrated for Apple M1 shcb+MPP12 knee: M=5..8 & M=12..16
    if (match_len >= 8) return std::min(k_cap, unanimous ? 15u : 7u);
    if (match_len >= 6) return std::min(k_cap, unanimous ? 7u : 5u);
    if (match_len == 5) return std::min(k_cap, unanimous ? 6u : 4u);
    if (match_len == 4) {
        if (!is_static && unanimous && rolling_agreement_ >= 0.999f) {
            return std::min(k_cap, 5u);
        }
        return 0;
    }
    return 0;
}

SuffixDraftResult SuffixEngine::draft_adaptive(uint32_t max_len, uint32_t trailing_token, bool has_trailing) const {
    SuffixDraftResult empty;
    size_t n = live_tokens_.size();
    size_t eff_n = n + (has_trailing ? 1 : 0);
    if (eff_n < MIN_NGRAM || max_len == 0) return empty;

    uint32_t qbuf[MAX_NGRAM];
    uint32_t qlen = 0;
    if (has_trailing) {
        uint32_t take = static_cast<uint32_t>(std::min<size_t>(MAX_NGRAM - 1, n));
        for (uint32_t i = 0; i < take; ++i) qbuf[i] = live_tokens_[n - take + i];
        qbuf[take] = trailing_token;
        qlen = take + 1;
    } else {
        uint32_t take = static_cast<uint32_t>(std::min<size_t>(MAX_NGRAM, n));
        for (uint32_t i = 0; i < take; ++i) qbuf[i] = live_tokens_[n - take + i];
        qlen = take;
    }

    SuffixDraftResult best = lookup_table(live_tokens_, live_index_, qbuf, qlen, max_len, MIN_NGRAM, false);

    // Tier 2: static prefix (system / tool / codebase)
    if (!static_tokens_.empty() && (best.match_len < 5 || best.tokens.size() < 2)) {
        SuffixDraftResult sres = lookup_table(static_tokens_, static_index_, qbuf, qlen, max_len, 4, true);
        if (sres.match_len >= 4 && sres.tokens.size() >= 2 &&
            (best.match_len < 4 || sres.match_len >= best.match_len + 2)) {
            best = std::move(sres);
        }
    }

    // Tier 3: cross-turn learned patterns (requires >= 5 token exact match so zero false positives!)
    if (!mem_tokens_.empty() && best.match_len < 5) {
        SuffixDraftResult mres = lookup_table(mem_tokens_, mem_index_, qbuf, qlen, max_len, 5, true);
        if (mres.match_len >= 5 && mres.tokens.size() >= 2 && mres.agreement0 >= 0.95f) {
            best = std::move(mres);
        }
    }

    if (best.tokens.empty() || best.match_len <= 2) return empty;
    uint32_t k_ad = adaptive_width(best.match_len, best.agreement0,
                                   std::min(max_len, static_cast<uint32_t>(best.tokens.size())),
                                   best.is_static);
    if (k_ad == 0) return empty;
    best.tokens.resize(k_ad);
    best.confs.resize(k_ad);
    return best;
}

} // namespace hn
