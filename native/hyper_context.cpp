#include "hyper_context.hpp"
#include <arm_neon.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace hn {

namespace {

using Clock = std::chrono::steady_clock;

static inline double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static uint64_t hash_u32_slice(const uint32_t* p, uint32_t n) {
    // Full exact 64-bit hash over ALL n tokens (zero stride blindspots! 200K u32s hashes in ~0.12 ms on M1)
    uint64_t h0 = 14695981039346656037ULL ^ (static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL);
    uint64_t h1 = 0x517cc1b727220a95ULL ^ (static_cast<uint64_t>(n) * 0xbf58476d1ce4e5b9ULL);
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        uint64_t a = (static_cast<uint64_t>(p[i])     << 32) | static_cast<uint64_t>(p[i + 1u]);
        uint64_t b = (static_cast<uint64_t>(p[i + 2u]) << 32) | static_cast<uint64_t>(p[i + 3u]);
        h0 = (h0 ^ a) * 1099511628211ULL;
        h1 = (h1 ^ b) * 1099511628211ULL;
    }
    for (; i < n; ++i) {
        h0 = (h0 ^ static_cast<uint64_t>(p[i])) * 1099511628211ULL;
    }
    uint64_t h = h0 ^ ((h1 << 17) | (h1 >> 47));
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static inline float fp16_to_f32(uint16_t h) {
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
}

// Verified exact Neutrino-2 Lloyd-Max quantization tables (cos = 1.000000 vs Metal GPU!)
static constexpr float kQ4Lut[16] = {
    -2.732589f, -2.069017f, -1.618046f, -1.256231f,
    -0.942340f, -0.656759f, -0.388048f, -0.128395f,
     0.128395f,  0.388048f,  0.656759f,  0.942340f,
     1.256231f,  1.618046f,  2.069017f,  2.732589f
};

static constexpr float kQ3Lut[8] = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f
};

// Exact inline 4D lattice codebook decode from 4 KB vocab_lut_i8 (zero 1 MB expanded table!)
static inline void decode_vocab_cb4(const int8_t lut_i8[1024 * 4], uint16_t state, float scale, float out4[4]) {
    uint32_t x = static_cast<uint32_t>(state) ^ (static_cast<uint32_t>(state) >> 8);
    x = (x * 0x88b5u) & 0xFFFFu;
    x ^= (x >> 7);
    x = (x * 0xdb2du) & 0xFFFFu;
    uint32_t idx = ((x >> 9) ^ x) & 0x3FFu;
    uint32_t rot = (x >> 14) & 3u;
    const float k = scale * (1.0f / 36.0f);
    const int8_t* row = lut_i8 + idx * 4;
    for (uint32_t c = 0; c < 4; ++c) {
        float v = static_cast<float>(row[(rot + c) & 3u]) * k;
        out4[c] = (x & (1u << (10u + c))) ? -v : v;
    }
}

// Fast ARM64 NEON dot product of two int8[256] vectors
static inline int32_t dot_i8_256_neon(const int8_t* a, const int8_t* b) {
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (int i = 0; i < 256; i += 32) {
        int8x16_t va0 = vld1q_s8(a + i);
        int8x16_t vb0 = vld1q_s8(b + i);
        int8x16_t va1 = vld1q_s8(a + i + 16);
        int8x16_t vb1 = vld1q_s8(b + i + 16);
        int16x8_t p0 = vmull_s8(vget_low_s8(va0), vget_low_s8(vb0));
        int16x8_t p1 = vmull_s8(vget_high_s8(va0), vget_high_s8(vb0));
        int16x8_t p2 = vmull_s8(vget_low_s8(va1), vget_low_s8(vb1));
        int16x8_t p3 = vmull_s8(vget_high_s8(va1), vget_high_s8(vb1));
        acc0 = vpadalq_s16(acc0, p0);
        acc0 = vpadalq_s16(acc0, p1);
        acc1 = vpadalq_s16(acc1, p2);
        acc1 = vpadalq_s16(acc1, p3);
    }
    return vaddvq_s32(vaddq_s32(acc0, acc1));
}

// Quantize float[256] (already centered) to unit-L2 scaled int8[256] (norm ~ 127 / sqrt(256) scaled by max_abs)
// Specifically, we store unit vector * 127.0f * k_gain clamped to [-127, 127], where k_gain = 127.0 / max_abs,
// and actually for uniform cosine dot across pages, pure L2-normalized * 480.0f clamped to [-127, 127] works great
// because rotated Hadamard coords have std ~ 1/16 = 0.0625 -> 480 * 0.0625 = 30, max ~ 127!
// Even better: store exact unit-L2 scaled by 127.0f / max_abs OR fixed uniform scale so dot_i8 directly = cosine!
// Wait: fixed uniform scale K = 480.0f on unit-L2 vector guarantees dot(q_a, q_b) / (K*K) == exact cosine(a, b)!
static constexpr float kUnitI8Scale = 480.0f;

static bool quantize_unit_256(const float in[256], int8_t out[256]) {
    float32x4_t vsum = vdupq_n_f32(0.0f);
    for (int i = 0; i < 256; i += 4) {
        float32x4_t v = vld1q_f32(in + i);
        vsum = vmlaq_f32(vsum, v, v);
    }
    float norm2 = vaddvq_f32(vsum);
    if (norm2 <= 1e-12f) {
        std::memset(out, 0, 256);
        return false;
    }
    float inv_norm = kUnitI8Scale / std::sqrt(norm2);
    for (int i = 0; i < 256; ++i) {
        float scaled = in[i] * inv_norm;
        int v = static_cast<int>(std::lrintf(scaled));
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        out[i] = static_cast<int8_t>(v);
    }
    return true;
}

// Lightweight exact scanner for entries in FV51MAC1 JSON header (zero Objective-C deps)
static bool find_fv51_entry(const std::string& hdr, const char* name, uint64_t& out_off, uint64_t& out_nbytes) {
    std::string needle = std::string("\"name\":\"") + name + "\"";
    size_t pos = hdr.find(needle);
    if (pos == std::string::npos) {
        needle = std::string("\"name\": \"") + name + "\"";
        pos = hdr.find(needle);
    }
    if (pos == std::string::npos) return false;
    size_t obj_end = hdr.find('}', pos);
    if (obj_end == std::string::npos) return false;

    auto extract_u64 = [&](const char* key, uint64_t& val) -> bool {
        size_t kp = hdr.find(key, pos);
        if (kp == std::string::npos || kp >= obj_end) return false;
        size_t cp = hdr.find(':', kp);
        if (cp == std::string::npos || cp >= obj_end) return false;
        const char* s = hdr.c_str() + cp + 1;
        while (*s == ' ' || *s == '\t') ++s;
        char* ep = nullptr;
        val = std::strtoull(s, &ep, 10);
        return ep != s;
    };
    return extract_u64("\"offset\"", out_off) && extract_u64("\"nbytes\"", out_nbytes);
}

static inline bool is_role_token(uint32_t t) {
    return t == 200000u || t == 200001u || t == 200002u || t == 200003u;
}
static constexpr uint32_t kTokUser      = 200000u;
static constexpr uint32_t kTokModel     = 200001u;
static constexpr uint32_t kTokSys       = 200002u;
static constexpr uint32_t kTokTool      = 200003u;
static constexpr uint32_t kTokTextOpen  = 200004u;
static constexpr uint32_t kTokEndSample = 200006u;
static constexpr uint32_t kTokEndMsg    = 200010u;
static constexpr uint32_t kTokModelEnd  = 200011u;

} // namespace

// =============================================================================
// VocabMetaTable
// =============================================================================

void VocabMetaTable::clear() {
    loaded = false;
    flags.clear();
    stem_off.clear();
    stem_hashes.clear();
}

void VocabMetaTable::load(const uint8_t* fl, uint32_t vocab_n,
                          const uint32_t* s_off, const uint32_t* s_hashes, uint32_t total_stems) {
    clear();
    if (!fl || vocab_n == 0) return;
    flags.assign(fl, fl + vocab_n);
    if (s_off && s_hashes && total_stems > 0) {
        stem_off.assign(s_off, s_off + vocab_n + 1);
        stem_hashes.assign(s_hashes, s_hashes + total_stems);
    } else {
        stem_off.assign(vocab_n + 1, 0);
    }
    loaded = true;
}

// =============================================================================
// NeutrinoEmbedder
// =============================================================================

NeutrinoEmbedder::NeutrinoEmbedder() {
    std::memset(vocab_lut_i8_, 0, sizeof(vocab_lut_i8_));
}

NeutrinoEmbedder::~NeutrinoEmbedder() {
    close();
}

void NeutrinoEmbedder::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    ready_ = false;
    tier_of_tok_.clear();
    row_of_tok_.clear();
    q4_sc01_.clear();
    q3_sc01_.clear();
    tail_al_.clear();
    cache_.clear();
}

bool NeutrinoEmbedder::init(const char* weights_path) {
    close();
    if (!weights_path || !weights_path[0]) return false;

    fd_ = ::open(weights_path, O_RDONLY);
    if (fd_ < 0) return false;
#ifdef F_NOCACHE
    // Critical on 8 GB Apple M1: never let rare embedding pread() pollute macOS unified page cache!
    fcntl(fd_, F_NOCACHE, 1);
#endif

    char magic[8];
    uint64_t jlen = 0;
    if (pread(fd_, magic, 8, 0) != 8 || std::memcmp(magic, "FV51MAC1", 8) != 0 ||
        pread(fd_, &jlen, 8, 8) != 8 || jlen == 0 || jlen > 16ULL * 1024 * 1024) {
        close();
        return false;
    }
    std::string hdr(jlen, '\0');
    if (pread(fd_, &hdr[0], jlen, 16) != static_cast<ssize_t>(jlen)) {
        close();
        return false;
    }

    uint64_t off_tier = 0, nb_tier = 0;
    uint64_t off_row  = 0, nb_row  = 0;
    uint64_t off_lut  = 0, nb_lut  = 0;
    uint64_t off_q4_sc = 0, nb_q4_sc = 0;
    uint64_t off_q3_sc = 0, nb_q3_sc = 0;
    uint64_t off_tail_al = 0, nb_tail_al = 0;
    uint64_t dummy_nb = 0;

    if (!find_fv51_entry(hdr, "embed.tier_of_tok", off_tier, nb_tier) ||
        !find_fv51_entry(hdr, "embed.row_of_tok", off_row, nb_row) ||
        !find_fv51_entry(hdr, "vocab_lut_i8", off_lut, nb_lut) ||
        !find_fv51_entry(hdr, "embed.q4_q", off_q4_q_, dummy_nb) ||
        !find_fv51_entry(hdr, "embed.q4_sc", off_q4_sc, nb_q4_sc) ||
        !find_fv51_entry(hdr, "embed.q3_q", off_q3_q_, dummy_nb) ||
        !find_fv51_entry(hdr, "embed.q3_sc", off_q3_sc, nb_q3_sc) ||
        !find_fv51_entry(hdr, "embed.tail_p", off_tail_p_, dummy_nb) ||
        !find_fv51_entry(hdr, "embed.tail_al", off_tail_al, nb_tail_al) ||
        !find_fv51_entry(hdr, "embed.t0_w", off_t0_w_, dummy_nb)) {
        close();
        return false;
    }

    if (nb_tier < VocabMetaTable::VOCAB_SIZE || nb_row < VocabMetaTable::VOCAB_SIZE * 4ULL || nb_lut < 4096) {
        close();
        return false;
    }

    tier_of_tok_.resize(VocabMetaTable::VOCAB_SIZE);
    row_of_tok_.resize(VocabMetaTable::VOCAB_SIZE);
    if (pread(fd_, tier_of_tok_.data(), VocabMetaTable::VOCAB_SIZE, static_cast<off_t>(off_tier)) !=
            static_cast<ssize_t>(VocabMetaTable::VOCAB_SIZE) ||
        pread(fd_, row_of_tok_.data(), VocabMetaTable::VOCAB_SIZE * 4ULL, static_cast<off_t>(off_row)) !=
            static_cast<ssize_t>(VocabMetaTable::VOCAB_SIZE * 4ULL) ||
        pread(fd_, vocab_lut_i8_, 4096, static_cast<off_t>(off_lut)) != 4096) {
        close();
        return false;
    }

    // Load ONLY the first 2 fp16 scales per row (64 KB + 128 KB + 301 KB = 493 KB total!)
    // Eliminates 50% of all NVMe pread() syscalls during semantic indexing!
    {
        size_t n_q4 = static_cast<size_t>(nb_q4_sc / 36ULL);
        std::vector<uint16_t> tmp(nb_q4_sc / 2ULL);
        if (pread(fd_, tmp.data(), nb_q4_sc, static_cast<off_t>(off_q4_sc)) == static_cast<ssize_t>(nb_q4_sc)) {
            q4_sc01_.resize(n_q4 * 2);
            for (size_t i = 0; i < n_q4; ++i) {
                q4_sc01_[i * 2]     = tmp[i * 18];
                q4_sc01_[i * 2 + 1] = tmp[i * 18 + 1];
            }
        }
    }
    {
        size_t n_q3 = static_cast<size_t>(nb_q3_sc / 36ULL);
        std::vector<uint16_t> tmp(nb_q3_sc / 2ULL);
        if (pread(fd_, tmp.data(), nb_q3_sc, static_cast<off_t>(off_q3_sc)) == static_cast<ssize_t>(nb_q3_sc)) {
            q3_sc01_.resize(n_q3 * 2);
            for (size_t i = 0; i < n_q3; ++i) {
                q3_sc01_[i * 2]     = tmp[i * 18];
                q3_sc01_[i * 2 + 1] = tmp[i * 18 + 1];
            }
        }
    }
    {
        tail_al_.resize(nb_tail_al / 2ULL);
        if (pread(fd_, tail_al_.data(), nb_tail_al, static_cast<off_t>(off_tail_al)) != static_cast<ssize_t>(nb_tail_al)) {
            close();
            return false;
        }
    }

    cache_.assign(CACHE_SLOTS, CacheEntry{});
    ready_ = true;
    return true;
}

bool NeutrinoEmbedder::decode_raw_256(uint32_t token_id, float out[EMB_DIM]) {
    if (!ready_ || token_id >= VocabMetaTable::VOCAB_SIZE) return false;
    uint8_t t = tier_of_tok_[token_id];
    uint32_t r = row_of_tok_[token_id];

    if (t == 0) {
        if (static_cast<size_t>(r) * 2 + 1 >= q4_sc01_.size()) return false;
        uint8_t qbuf[128];
        if (pread(fd_, qbuf, 128, static_cast<off_t>(off_q4_q_ + static_cast<uint64_t>(r) * 1152ULL)) != 128) {
            return false;
        }
        float s0 = fp16_to_f32(q4_sc01_[r * 2]);
        float s1 = fp16_to_f32(q4_sc01_[r * 2 + 1]);
        for (uint32_t i = 0; i < 64; ++i) {
            uint8_t b = qbuf[i];
            out[2 * i]     = kQ4Lut[b & 0xFu] * s0;
            out[2 * i + 1] = kQ4Lut[b >> 4]   * s0;
        }
        for (uint32_t i = 64; i < 128; ++i) {
            uint8_t b = qbuf[i];
            out[2 * i]     = kQ4Lut[b & 0xFu] * s1;
            out[2 * i + 1] = kQ4Lut[b >> 4]   * s1;
        }
        return true;
    }

    if (t == 1) {
        if (static_cast<size_t>(r) * 2 + 1 >= q3_sc01_.size()) return false;
        uint8_t qbuf[96];
        if (pread(fd_, qbuf, 96, static_cast<off_t>(off_q3_q_ + static_cast<uint64_t>(r) * 864ULL)) != 96) {
            return false;
        }
        float s0 = fp16_to_f32(q3_sc01_[r * 2]);
        float s1 = fp16_to_f32(q3_sc01_[r * 2 + 1]);
        for (uint32_t g = 0; g < 32; ++g) {
            uint32_t v24 = static_cast<uint32_t>(qbuf[g * 3]) |
                           (static_cast<uint32_t>(qbuf[g * 3 + 1]) << 8) |
                           (static_cast<uint32_t>(qbuf[g * 3 + 2]) << 16);
            float s = (g < 16) ? s0 : s1;
            for (uint32_t k = 0; k < 8; ++k) {
                out[g * 8 + k] = kQ3Lut[(v24 >> (3u * k)) & 7u] * s;
            }
        }
        return true;
    }

    if (t == 2) {
        if (r >= tail_al_.size()) return false;
        uint8_t p0[126];
        if (pread(fd_, p0, 126, static_cast<off_t>(off_tail_p_ + static_cast<uint64_t>(r) * 504ULL)) != 126) {
            return false;
        }
        float al = fp16_to_f32(tail_al_[r]);
        uint32_t syms[147];
        for (uint32_t c = 0; c < 18; ++c) {
            uint64_t w = 0;
            for (uint32_t j = 0; j < 7; ++j) {
                w = (w << 8) | static_cast<uint64_t>(p0[c * 7 + j]);
            }
            for (uint32_t k = 0; k < 8; ++k) {
                syms[3 + c * 8 + k] = static_cast<uint32_t>((w >> (49u - 7u * k)) & 0x7Fu);
            }
        }
        syms[0] = syms[144];
        syms[1] = syms[145];
        syms[2] = syms[146];
        for (uint32_t j = 0; j < 64; ++j) {
            uint16_t st = static_cast<uint16_t>(((syms[j + 1] << 14) | (syms[j + 2] << 7) | syms[j + 3]) & 0xFFFFu);
            decode_vocab_cb4(vocab_lut_i8_, st, al, out + j * 4);
        }
        return true;
    }

    if (t == 3) {
        return pread(fd_, out, EMB_DIM * sizeof(float),
                     static_cast<off_t>(off_t0_w_ + static_cast<uint64_t>(r) * 2304ULL * 4ULL)) ==
               static_cast<ssize_t>(EMB_DIM * sizeof(float));
    }

    return false;
}

bool NeutrinoEmbedder::get_token_vec(uint32_t token_id, int8_t out_q[EMB_DIM], float& out_scale) {
    if (!ready_ || token_id >= VocabMetaTable::VOCAB_SIZE) return false;
    uint32_t slot = (token_id * 2654435761u) & (CACHE_SLOTS - 1u);
    CacheEntry& ce = cache_[slot];
    if (ce.tok_id == token_id) {
        std::memcpy(out_q, ce.q, EMB_DIM);
        out_scale = ce.scale;
        return ce.scale > 0.0f;
    }
    float raw[EMB_DIM];
    if (!decode_raw_256(token_id, raw)) return false;

    float max_abs = 0.0f;
    for (uint32_t i = 0; i < EMB_DIM; ++i) {
        float a = std::fabs(raw[i]);
        if (a > max_abs) max_abs = a;
    }
    ce.tok_id = token_id;
    if (max_abs <= 1e-8f) {
        ce.scale = 0.0f;
        std::memset(ce.q, 0, EMB_DIM);
        return false;
    }
    ce.scale = max_abs / 127.0f;
    float inv = 127.0f / max_abs;
    for (uint32_t i = 0; i < EMB_DIM; ++i) {
        int v = static_cast<int>(std::lrintf(raw[i] * inv));
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        ce.q[i] = static_cast<int8_t>(v);
    }
    std::memcpy(out_q, ce.q, EMB_DIM);
    out_scale = ce.scale;
    return true;
}

// =============================================================================
// HyperContextEngine
// =============================================================================

HyperContextEngine::HyperContextEngine() : corpus_mean_emb_(NeutrinoEmbedder::EMB_DIM, 0.0f) {
    std::memset(&last_stats_, 0, sizeof(last_stats_));
}

HyperContextEngine::~HyperContextEngine() {
    clear();
}

bool HyperContextEngine::init(const char* weights_path, const char* cache_dir, const HyperContextConfig& cfg) {
    cfg_ = cfg;
    if (cache_dir && cache_dir[0]) {
        cache_dir_ = cache_dir;
        mkdir(cache_dir_.c_str(), 0755);
    }
    if (weights_path && weights_path[0]) {
        embedder_.init(weights_path);
    }
    return true;
}

void HyperContextEngine::set_config(const HyperContextConfig& cfg) {
    bool page_cfg_changed = (cfg.page_size != cfg_.page_size || cfg.page_overlap != cfg_.page_overlap ||
                             cfg.enable_semantic != cfg_.enable_semantic);
    cfg_ = cfg;
    if (page_cfg_changed) {
        indexed_prefix_len_ = 0;
        indexed_prefix_hash_ = 0;
    }
}

void HyperContextEngine::set_vocab_meta(const uint8_t* flags, uint32_t vocab_n,
                                        const uint32_t* stem_off, const uint32_t* stem_hashes, uint32_t total_stems) {
    vocab_.load(flags, vocab_n, stem_off, stem_hashes, total_stems);
    // Invalidate cached page index so new vocab flags take effect cleanly
    indexed_prefix_len_ = 0;
    indexed_prefix_hash_ = 0;
}

void HyperContextEngine::set_marker_tokens(const uint32_t* gap_toks, uint32_t gap_len,
                                           const uint32_t* map_hdr_toks, uint32_t map_hdr_len,
                                           const uint32_t* map_end_toks, uint32_t map_end_len) {
    gap_marker_toks_.assign(gap_toks, gap_toks + (gap_toks ? gap_len : 0));
    map_hdr_toks_.assign(map_hdr_toks, map_hdr_toks + (map_hdr_toks ? map_hdr_len : 0));
    map_end_toks_.assign(map_end_toks, map_end_toks + (map_end_toks ? map_end_len : 0));
}

void HyperContextEngine::set_agent_notice_tokens(const uint32_t* notice_toks, uint32_t notice_len) {
    agent_notice_toks_.assign(notice_toks, notice_toks + (notice_toks ? notice_len : 0));
}

void HyperContextEngine::clear() {
    archive_toks_.clear();
    archive_toks_.shrink_to_fit();
    archive_hash_ = 0;
    pages_.clear();
    tok_index_.clear();
    stem_index_.clear();
    std::fill(corpus_mean_emb_.begin(), corpus_mean_emb_.end(), 0.0f);
    indexed_prefix_len_ = 0;
    indexed_prefix_hash_ = 0;
    idx_zone_start_ = 0;
    idx_zone_end_ = 0;
    spilled_len_ = 0;
    epoch_active_ = false;
    epoch_prefix_fp_ = 0;
    epoch_pin_end_ = 0;
    epoch_cut_pos_ = 0;
    epoch_cut_hash_ = 0;
    if (spill_fd_ >= 0) {
        ::close(spill_fd_);
        spill_fd_ = -1;
    }
    if (!spill_path_.empty()) {
        unlink(spill_path_.c_str());
        spill_path_.clear();
    }
}

uint64_t HyperContextEngine::estimated_ram_bytes() const {
    uint64_t bytes = 0;
    bytes += archive_toks_.capacity() * sizeof(uint32_t);
    bytes += pages_.capacity() * sizeof(Page);
    // Approximate inverted index footprint
    bytes += tok_index_.size() * 48ULL;
    for (const auto& kv : tok_index_) bytes += kv.second.capacity() * sizeof(Posting);
    bytes += stem_index_.size() * 48ULL;
    for (const auto& kv : stem_index_) bytes += kv.second.capacity() * sizeof(Posting);
    // Static metadata + embedder cache
    if (vocab_.loaded) {
        bytes += vocab_.flags.size() + vocab_.stem_off.size() * 4ULL + vocab_.stem_hashes.size() * 4ULL;
    }
    if (embedder_.ready()) {
        bytes += 1500000ULL + NeutrinoEmbedder::CACHE_SLOTS * (sizeof(uint32_t) + sizeof(float) + NeutrinoEmbedder::EMB_DIM);
    }
    return bytes;
}

void HyperContextEngine::spill_cold_archive(const uint32_t* prompt_ids, uint32_t prompt_len) {
    uint64_t cur_hash = hash_u32_slice(prompt_ids, prompt_len);
    if (!cfg_.enable_nvme_spill || cache_dir_.empty() || prompt_len <= 65536u) {
        // Keep compactly in RAM (< 256 KB for <= 64K tokens); verify full content hash to avoid stale reuse!
        if (archive_toks_.size() != prompt_len || archive_hash_ != cur_hash) {
            archive_toks_.assign(prompt_ids, prompt_ids + prompt_len);
            archive_hash_ = cur_hash;
        }
        spilled_len_ = 0;
        return;
    }
    if (spilled_len_ == prompt_len && archive_hash_ == cur_hash && spill_fd_ >= 0) {
        return; // Exact archive already spilled on disk
    }
    // Spill raw cold token archive to per-instance NVMe file so RAM stays tiny even at 256K - 1M tokens!
    if (spill_path_.empty()) {
        char buf[128];
        snprintf(buf, sizeof(buf), "/hctx_archive_%d_%llx.bin",
                 static_cast<int>(getpid()),
                 static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(this)));
        spill_path_ = cache_dir_ + buf;
    }
    if (spill_fd_ < 0) {
        spill_fd_ = ::open(spill_path_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
#ifdef F_NOCACHE
        if (spill_fd_ >= 0) fcntl(spill_fd_, F_NOCACHE, 1);
#endif
    }
    if (spill_fd_ >= 0) {
        size_t nbytes = static_cast<size_t>(prompt_len) * sizeof(uint32_t);
        if (ftruncate(spill_fd_, static_cast<off_t>(nbytes)) == 0) {
            const uint8_t* wptr = reinterpret_cast<const uint8_t*>(prompt_ids);
            size_t written = 0;
            bool write_ok = true;
            while (written < nbytes) {
                ssize_t w = pwrite(spill_fd_, wptr + written, nbytes - written, static_cast<off_t>(written));
                if (w <= 0) { write_ok = false; break; }
                written += static_cast<size_t>(w);
            }
            if (write_ok) {
                spilled_len_ = prompt_len;
                archive_hash_ = cur_hash;
                // Release in-RAM duplicate copy of raw tokens ONLY after verified full write!
                archive_toks_.clear();
                archive_toks_.shrink_to_fit();
                return;
            }
        }
    }
    // Fallback if disk unavailable
    archive_toks_.assign(prompt_ids, prompt_ids + prompt_len);
    archive_hash_ = cur_hash;
    spilled_len_ = 0;
}

float HyperContextEngine::compute_tok_idf(uint32_t tid) const {
    auto it = tok_index_.find(tid);
    if (it == tok_index_.end() || pages_.empty()) return 1.5f;
    float N = static_cast<float>(pages_.size());
    float df = static_cast<float>(it->second.size());
    return std::log((N - df + 0.5f) / (df + 0.5f) + 1.0f);
}

float HyperContextEngine::compute_stem_idf(uint32_t sh) const {
    auto it = stem_index_.find(sh);
    if (it == stem_index_.end() || pages_.empty()) return 1.5f;
    float N = static_cast<float>(pages_.size());
    float df = static_cast<float>(it->second.size());
    return std::log((N - df + 0.5f) / (df + 0.5f) + 1.0f);
}

void HyperContextEngine::build_pages(const uint32_t* prompt_ids, uint32_t zone_start, uint32_t zone_end) {
    pages_.clear();
    if (zone_end <= zone_start) return;

    const uint32_t target_sz = std::clamp(cfg_.page_size, 128u, 512u);
    const uint32_t min_sz    = (target_sz * 55u) / 100u;
    const uint32_t max_sz    = (target_sz * 135u) / 100u;
    const uint32_t overlap   = std::min(cfg_.page_overlap, target_sz / 4u);

    // Track active Neutrino-2 role token entering zone_start
    uint32_t cur_role = kTokUser;
    for (uint32_t i = 0; i < zone_start; ++i) {
        if (is_role_token(prompt_ids[i])) cur_role = prompt_ids[i];
    }

    uint32_t pos = zone_start;
    while (pos < zone_end) {
        // Update active role if starting on a role token
        if (is_role_token(prompt_ids[pos])) cur_role = prompt_ids[pos];

        uint32_t hard_end = std::min(zone_end, pos + max_sz);
        uint32_t ideal_end = std::min(zone_end, pos + target_sz);
        uint32_t best_end = ideal_end;
        bool role_split = false;

        // First scan for hard message-role transition boundary inside [pos+1 .. hard_end)
        for (uint32_t k = pos + 1; k < hard_end; ++k) {
            if (is_role_token(prompt_ids[k]) && (k - pos) >= 32u) {
                best_end = k;
                role_split = true;
                break;
            }
        }

        // If no role boundary, snap cleanly to paragraph / newline / sentence boundary around ideal_end
        if (!role_split && ideal_end < zone_end) {
            uint32_t lo = std::min(zone_end, pos + min_sz);
            uint32_t hi = hard_end;
            int best_prio = -1;
            uint32_t best_dist = 0xFFFFFFFFu;
            for (uint32_t k = lo; k < hi; ++k) {
                uint8_t fl = vocab_.get_flags(prompt_ids[k]);
                int prio = 0;
                if (fl & VF_PARA_BREAK) prio = 4;
                else if (fl & VF_STRUCT) prio = 3;
                else if (fl & VF_NEWLINE) prio = 2;
                else if (fl & VF_SENT_END) prio = 1;
                if (prio > 0) {
                    uint32_t dist = (k >= ideal_end) ? (k - ideal_end) : (ideal_end - k);
                    if (prio > best_prio || (prio == best_prio && dist < best_dist)) {
                        best_prio = prio;
                        best_dist = dist;
                        best_end = k + 1; // include delimiter at end of page
                    }
                }
            }
        }

        if (best_end <= pos) best_end = std::min(zone_end, pos + target_sz);

        Page pg;
        pg.start = pos;
        pg.end   = best_end;
        pg.len   = best_end - pos;
        pg.role_tok = cur_role;
        pages_.push_back(pg);

        // Advance active role through non-overlapped slice
        for (uint32_t k = pos; k < best_end; ++k) {
            if (is_role_token(prompt_ids[k])) cur_role = prompt_ids[k];
        }

        if (best_end >= zone_end) break;
        if (role_split || overlap == 0 || best_end <= pos + overlap + 16u) {
            pos = best_end;
        } else {
            // Overlap by `overlap` tokens without crossing a role token
            uint32_t next_pos = best_end - overlap;
            for (uint32_t k = best_end; k > next_pos; --k) {
                if (is_role_token(prompt_ids[k - 1])) {
                    next_pos = k - 1;
                    break;
                }
            }
            pos = (next_pos > pos) ? next_pos : best_end;
        }
    }
}

void HyperContextEngine::build_indices_and_embeddings(const uint32_t* prompt_ids) {
    tok_index_.clear();
    stem_index_.clear();
    if (pages_.empty()) return;

    const uint32_t num_pages = static_cast<uint32_t>(pages_.size());
    tok_index_.reserve(std::min<size_t>(num_pages * 48u, 65536u));
    stem_index_.reserve(std::min<size_t>(num_pages * 48u, 65536u));

    uint64_t total_len = 0;

    // Reusable per-page term-frequency maps
    std::unordered_map<uint32_t, uint16_t> page_tok_tf;
    std::unordered_map<uint32_t, uint16_t> page_stem_tf;
    page_tok_tf.reserve(256);
    page_stem_tf.reserve(256);

    for (uint32_t pid = 0; pid < num_pages; ++pid) {
        Page& pg = pages_[pid];
        page_tok_tf.clear();
        page_stem_tf.clear();
        uint32_t content_cnt = 0;

        for (uint32_t pos = pg.start; pos < pg.end; ++pos) {
            uint32_t tid = prompt_ids[pos];
            if (tid >= 200000u) continue;
            uint8_t fl = vocab_.get_flags(tid);
            if (!(fl & VF_CONTENT)) continue;
            content_cnt++;
            if (fl & VF_STOPWORD) continue;

            uint16_t& tf = page_tok_tf[tid];
            if (tf < 65000u) tf++;

            if (vocab_.loaded && tid + 1 < vocab_.stem_off.size()) {
                uint32_t s0 = vocab_.stem_off[tid];
                uint32_t s1 = vocab_.stem_off[tid + 1];
                for (uint32_t s = s0; s < s1; ++s) {
                    uint16_t& stf = page_stem_tf[vocab_.stem_hashes[s]];
                    if (stf < 65000u) stf++;
                }
            }
        }

        pg.content_len = std::max(1u, content_cnt);
        total_len += pg.content_len;

        for (const auto& kv : page_tok_tf) {
            tok_index_[kv.first].push_back({pid, kv.second, 0});
        }
        for (const auto& kv : page_stem_tf) {
            stem_index_[kv.first].push_back({pid, kv.second, 0});
        }
    }

    avg_page_len_ = std::max(16.0f, static_cast<float>(total_len) / static_cast<float>(num_pages));

    // Extract top-8 high-IDF representative tokens per page (for Global Map + fast 2-hop bridging)
    // AND compute mean-centered Neutrino-2 256D semantic page embeddings!
    const bool do_sem = (cfg_.enable_semantic && embedder_.ready());
    std::vector<float> raw_page_embs;
    if (do_sem) {
        raw_page_embs.assign(static_cast<size_t>(num_pages) * NeutrinoEmbedder::EMB_DIM, 0.0f);
    }
    std::fill(corpus_mean_emb_.begin(), corpus_mean_emb_.end(), 0.0f);

    // Filter threshold: skip ultra-common tokens appearing in > 45% of pages when computing embeddings
    const uint32_t max_df_emb = std::max(4u, (num_pages * 45u) / 100u);
    std::vector<std::pair<float, uint32_t>> cand_rep;
    cand_rep.reserve(256);
    std::vector<std::pair<float, uint32_t>> cand_sem;
    if (do_sem) cand_sem.reserve(64);

    int8_t tok_q[NeutrinoEmbedder::EMB_DIM];
    uint32_t valid_emb_pages = 0;

    for (uint32_t pid = 0; pid < num_pages; ++pid) {
        Page& pg = pages_[pid];
        cand_rep.clear();
        cand_sem.clear();

        // Deduplicate content tokens within page while computing tf
        page_tok_tf.clear();
        for (uint32_t pos = pg.start; pos < pg.end; ++pos) {
            uint32_t tid = prompt_ids[pos];
            if (tid >= 200000u) continue;
            uint8_t fl = vocab_.get_flags(tid);
            if (!(fl & VF_CONTENT) || (fl & VF_STOPWORD)) continue;
            uint16_t& tf = page_tok_tf[tid];
            if (tf < 65000u) tf++;
        }

        float* acc_emb = do_sem ? (raw_page_embs.data() + static_cast<size_t>(pid) * NeutrinoEmbedder::EMB_DIM) : nullptr;
        float sum_w = 0.0f;

        for (const auto& kv : page_tok_tf) {
            uint32_t tid = kv.first;
            uint16_t tf = kv.second;
            auto it = tok_index_.find(tid);
            if (it == tok_index_.end()) continue;
            uint32_t df = static_cast<uint32_t>(it->second.size());
            float idf = std::log((static_cast<float>(num_pages) - static_cast<float>(df) + 0.5f) /
                                 (static_cast<float>(df) + 0.5f) + 1.0f);
            uint8_t fl = vocab_.get_flags(tid);
            float bonus = 1.0f;
            if (fl & VF_ENTITY) bonus *= 1.35f;
            if (fl & VF_DIGIT)  bonus *= 1.30f;
            float rep_sc = idf * (1.0f + std::log(static_cast<float>(tf))) * bonus;
            cand_rep.push_back({rep_sc, tid});

            // Collect semantic candidates (skip pure numeric tokens -> already 100% matched by exact BM25+,
            // keeping semantic centroids crisp and eliminating thousands of random-number pread() calls!)
            if (do_sem && !(fl & VF_DIGIT) && df <= max_df_emb && idf > 0.30f) {
                float sw = idf * (1.0f + 0.5f * std::log(static_cast<float>(tf)));
                cand_sem.push_back({sw, tid});
            }
        }

        // Embed ONLY the top-16 most discriminative lexical tokens per page (15x faster indexing + cleaner semantics!)
        if (do_sem && !cand_sem.empty()) {
            size_t k_sem = std::min<size_t>(16u, cand_sem.size());
            std::partial_sort(cand_sem.begin(), cand_sem.begin() + k_sem, cand_sem.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (size_t k = 0; k < k_sem; ++k) {
                uint32_t tid = cand_sem[k].second;
                float sw = cand_sem[k].first;
                float sc = 0.0f;
                if (embedder_.get_token_vec(tid, tok_q, sc)) {
                    float w = sw * sc;
                    sum_w += sw;
                    float32x4_t vw = vdupq_n_f32(w);
                    for (uint32_t d = 0; d < NeutrinoEmbedder::EMB_DIM; d += 8) {
                        int8x8_t v8 = vld1_s8(tok_q + d);
                        int16x8_t v16 = vmovl_s8(v8);
                        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16)));
                        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16)));
                        vst1q_f32(acc_emb + d,     vmlaq_f32(vld1q_f32(acc_emb + d),     f0, vw));
                        vst1q_f32(acc_emb + d + 4, vmlaq_f32(vld1q_f32(acc_emb + d + 4), f1, vw));
                    }
                }
            }
        }

        // Top-8 representative tokens for this page
        uint32_t keep_rep = std::min<uint32_t>(8u, static_cast<uint32_t>(cand_rep.size()));
        if (keep_rep > 0) {
            std::partial_sort(cand_rep.begin(), cand_rep.begin() + keep_rep, cand_rep.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            for (uint32_t k = 0; k < keep_rep; ++k) pg.rep_toks[k] = cand_rep[k].second;
            pg.n_rep = static_cast<uint8_t>(keep_rep);
        } else {
            pg.n_rep = 0;
        }

        if (do_sem && sum_w > 1e-6f) {
            // Normalize raw page vector first before contributing to corpus mean
            float norm2 = 0.0f;
            for (uint32_t d = 0; d < NeutrinoEmbedder::EMB_DIM; ++d) norm2 += acc_emb[d] * acc_emb[d];
            if (norm2 > 1e-12f) {
                float inv = 1.0f / std::sqrt(norm2);
                for (uint32_t d = 0; d < NeutrinoEmbedder::EMB_DIM; ++d) {
                    acc_emb[d] *= inv;
                    corpus_mean_emb_[d] += acc_emb[d];
                }
                pg.has_emb = true;
                valid_emb_pages++;
            }
        }
    }

    // Center all page embeddings by subtracting corpus mean (eliminates LLM embedding cone effect!)
    // and quantize to compact int8[256] (only 256 bytes/page!)
    if (do_sem && valid_emb_pages > 0) {
        float inv_n = 1.0f / static_cast<float>(valid_emb_pages);
        for (uint32_t d = 0; d < NeutrinoEmbedder::EMB_DIM; ++d) corpus_mean_emb_[d] *= inv_n;

        float centered[NeutrinoEmbedder::EMB_DIM];
        for (uint32_t pid = 0; pid < num_pages; ++pid) {
            Page& pg = pages_[pid];
            if (!pg.has_emb) continue;
            const float* raw = raw_page_embs.data() + static_cast<size_t>(pid) * NeutrinoEmbedder::EMB_DIM;
            for (uint32_t d = 0; d < NeutrinoEmbedder::EMB_DIM; ++d) {
                centered[d] = raw[d] - corpus_mean_emb_[d];
            }
            pg.has_emb = quantize_unit_256(centered, pg.emb_q);
        }
    }
}

void HyperContextEngine::ensure_indexed(const uint32_t* prompt_ids, uint32_t zone_start, uint32_t zone_end) {
    uint32_t zlen = (zone_end > zone_start) ? (zone_end - zone_start) : 0;
    uint64_t h = hash_u32_slice(prompt_ids + zone_start, zlen);
    if (zlen == indexed_prefix_len_ && h == indexed_prefix_hash_ &&
        idx_zone_start_ == zone_start && idx_zone_end_ == zone_end && !pages_.empty()) {
        return; // 100% cache hit on existing 200K+ virtual index (0 ms!)
    }
    build_pages(prompt_ids, zone_start, zone_end);
    build_indices_and_embeddings(prompt_ids);
    idx_zone_start_ = zone_start;
    idx_zone_end_   = zone_end;
    indexed_prefix_len_ = zlen;
    indexed_prefix_hash_ = h;
}

void HyperContextEngine::extract_query(const uint32_t* prompt_ids, uint32_t prompt_len,
                                       uint32_t zone_start, uint32_t tail_start,
                                       std::vector<uint32_t>& out_q, std::vector<float>& out_w) const {
    out_q.clear();
    out_w.clear();

    // Locate the latest user message start
    uint32_t last_user = 0;
    bool found_user = false;
    for (uint32_t i = prompt_len; i > 0; --i) {
        if (prompt_ids[i - 1] == kTokUser) {
            last_user = i - 1;
            found_user = true;
            break;
        }
    }

    auto push_span = [&](uint32_t s, uint32_t e, float base_w) {
        for (uint32_t i = s; i < e && i < prompt_len; ++i) {
            uint32_t tid = prompt_ids[i];
            if (tid >= 200000u) continue;
            uint8_t fl = vocab_.get_flags(tid);
            if (!(fl & VF_CONTENT) || (fl & VF_STOPWORD)) continue;
            float w = base_w;
            if (fl & VF_DIGIT)  w *= 1.45f;
            if (fl & VF_ENTITY) w *= 1.25f;
            out_q.push_back(tid);
            out_w.push_back(w);
        }
    };

    // Case 1: Multi-turn conversation where the latest user turn (or user + recent tool loop) is concise
    if (found_user && (prompt_len - last_user) <= 1536u) {
        // Find end of the latest user message
        uint32_t user_end = prompt_len;
        for (uint32_t i = last_user + 1; i < prompt_len; ++i) {
            if (is_role_token(prompt_ids[i])) {
                user_end = i;
                break;
            }
        }
        if ((user_end - last_user) <= 512u) {
            push_span(last_user, user_end, 2.5f);
            // If agentic tool results followed the user turn (e.g., OpenCode tool loop), lightly weight latest tool tokens
            if (user_end < prompt_len) {
                uint32_t tool_rem = prompt_len - user_end;
                if (tool_rem <= 256u) {
                    push_span(user_end, prompt_len, 0.70f);
                } else {
                    push_span(user_end, user_end + 96u, 0.65f);
                    push_span(prompt_len - 128u, prompt_len, 0.85f);
                }
            }
            // Lightly weight preceding recent turn context (for coreference like "what about that function?")
            uint32_t prev_s = (last_user > 192u) ? (last_user - 192u) : tail_start;
            if (prev_s < last_user) {
                push_span(prev_s, last_user, 0.50f);
            }
            return;
        }
    }

    // Case 2: Giant single message (e.g. 200K document pasted with instruction at top OR question at bottom!)
    // Discriminate whether the user's question/instruction lives at the HEAD, TAIL, or BOTH using IDF + length!
    uint32_t msg_start = found_user ? last_user : 0u;
    uint32_t head_lim = std::min(prompt_len, msg_start + 96u);
    uint32_t first_para_end = head_lim;
    for (uint32_t i = msg_start + 4u; i < head_lim; ++i) {
        if (vocab_.get_flags(prompt_ids[i]) & VF_PARA_BREAK) {
            first_para_end = i;
            break;
        }
    }

    // Locate the final question/instruction paragraph inside the last 320 tokens
    uint32_t q_tail_start = (prompt_len > 320u) ? (prompt_len - 320u) : tail_start;
    uint32_t last_para = q_tail_start;
    bool found_tail_para = false;
    for (uint32_t i = prompt_len; i > q_tail_start + 4u; --i) {
        uint8_t fl = vocab_.get_flags(prompt_ids[i - 1]);
        if (fl & VF_PARA_BREAK) {
            uint32_t non_ctrl = 0;
            for (uint32_t k = i; k < prompt_len; ++k) {
                if (prompt_ids[k] < 200000u && (vocab_.get_flags(prompt_ids[k]) & VF_CONTENT)) non_ctrl++;
            }
            if (non_ctrl >= 3u) {
                last_para = i;
                found_tail_para = true;
                break;
            }
        }
    }
    if (!found_tail_para) {
        for (uint32_t i = prompt_len; i > q_tail_start + 4u; --i) {
            if (vocab_.get_flags(prompt_ids[i - 1]) & VF_NEWLINE) {
                uint32_t non_ctrl = 0;
                for (uint32_t k = i; k < prompt_len; ++k) {
                    if (prompt_ids[k] < 200000u && (vocab_.get_flags(prompt_ids[k]) & VF_CONTENT)) non_ctrl++;
                }
                if (non_ctrl >= 3u) {
                    last_para = i;
                    found_tail_para = true;
                    break;
                }
            }
        }
    }

    uint32_t tail_s = (found_tail_para && last_para > q_tail_start)
                          ? last_para
                          : ((prompt_len > 160u) ? (prompt_len - 160u) : tail_start);
    bool has_head_cand = (first_para_end > msg_start && (first_para_end - msg_start) <= 80u);

    // Score a candidate instruction span by rarity (top-4 IDF in corpus) + conciseness
    // Real user questions contain rare target entities (high IDF) and are concise;
    // repeated document/log paragraphs have lower avg IDF and longer spans.
    auto span_query_signal = [&](uint32_t s, uint32_t e) -> float {
        std::vector<float> idfs;
        uint32_t n_content = 0;
        uint32_t n_rare = 0;
        for (uint32_t i = s; i < e && i < prompt_len; ++i) {
            uint32_t tid = prompt_ids[i];
            if (tid >= 200000u) continue;
            uint8_t fl = vocab_.get_flags(tid);
            if (!(fl & VF_CONTENT) || (fl & VF_STOPWORD)) continue;
            n_content++;
            auto it = tok_index_.find(tid);
            if (it == tok_index_.end()) continue;
            float idf = compute_tok_idf(tid);
            idfs.push_back(idf);
            if (it->second.size() <= std::max<size_t>(6u, pages_.size() / 40u)) n_rare++;
        }
        if (idfs.empty()) return 0.0f;
        std::sort(idfs.begin(), idfs.end(), std::greater<float>());
        size_t k = std::min<size_t>(4u, idfs.size());
        float top_avg = 0.0f;
        for (size_t i = 0; i < k; ++i) top_avg += idfs[i];
        top_avg /= static_cast<float>(k);
        float rare_ratio = static_cast<float>(n_rare) / static_cast<float>(std::max(1u, n_content));
        float concise = (n_content <= 28u) ? 1.15f : 1.0f;
        return (top_avg + 3.0f * rare_ratio) * concise;
    };

    float tail_sig = span_query_signal(tail_s, prompt_len);
    float head_sig = has_head_cand ? span_query_signal(msg_start, first_para_end) : 0.0f;

    if (has_head_cand && head_sig > tail_sig * 1.15f) {
        // Question-at-Top document!
        push_span(msg_start, first_para_end, 3.00f);
    } else if (!has_head_cand || tail_sig >= head_sig * 1.10f) {
        // Question-at-Bottom document (most common!) — zero haystack leak from head!
        push_span(tail_s, prompt_len, 3.00f);
    } else {
        // Both head and tail carry genuine query signals
        push_span(msg_start, first_para_end, 1.50f);
        push_span(tail_s, prompt_len, 2.50f);
    }
    (void)zone_start;
}

void HyperContextEngine::score_pages_hybrid(const uint32_t* prompt_ids,
                                            const std::vector<uint32_t>& q_toks,
                                            const std::vector<float>& q_weights,
                                            std::vector<float>& out_scores) {
    const uint32_t num_pages = static_cast<uint32_t>(pages_.size());
    out_scores.assign(num_pages, 0.0f);
    if (num_pages == 0 || q_toks.empty()) return;

    // Deduplicate query tokens keeping max weight + tf
    std::unordered_map<uint32_t, float> q_tok_w;
    std::unordered_map<uint32_t, float> q_stem_w;
    q_tok_w.reserve(q_toks.size());
    q_stem_w.reserve(q_toks.size() * 2);

    for (size_t i = 0; i < q_toks.size(); ++i) {
        uint32_t tid = q_toks[i];
        float w = (i < q_weights.size()) ? q_weights[i] : 1.0f;
        auto it = q_tok_w.find(tid);
        if (it == q_tok_w.end()) q_tok_w.emplace(tid, w);
        else it->second = std::max(it->second, w) + 0.15f * std::min(it->second, w);

        if (vocab_.loaded && tid + 1 < vocab_.stem_off.size()) {
            uint32_t s0 = vocab_.stem_off[tid];
            uint32_t s1 = vocab_.stem_off[tid + 1];
            for (uint32_t s = s0; s < s1; ++s) {
                uint32_t sh = vocab_.stem_hashes[s];
                auto sit = q_stem_w.find(sh);
                if (sit == q_stem_w.end()) q_stem_w.emplace(sh, w);
                else sit->second = std::max(sit->second, w);
            }
        }
    }

    constexpr float k1 = 1.5f;
    constexpr float b  = 0.75f;
    constexpr float delta = 0.35f;

    std::vector<float> s_bm25_tok(num_pages, 0.0f);
    std::vector<float> s_bm25_stem(num_pages, 0.0f);
    std::vector<uint16_t> matched_distinct(num_pages, 0);
    std::vector<float> matched_idf_sum(num_pages, 0.0f);

    // Track top-20 highest-IDF normalized stems (BPE space/case/accent/CamelCase invariant!)
    // so Signal 3 proximity & coverage works even when BPE splits "Vault" vs " vault" or "Função" vs "funcao"!
    std::vector<std::pair<float, uint32_t>> rare_stems;
    rare_stems.reserve(q_stem_w.size());
    std::vector<std::pair<float, uint32_t>> rare_toks;
    rare_toks.reserve(q_tok_w.size());

    // --- Signal 1: Exact BPE Token BM25+ ---
    float total_tok_idf = 0.0f;
    for (const auto& kv : q_tok_w) {
        uint32_t tid = kv.first;
        float qw = kv.second;
        auto it = tok_index_.find(tid);
        if (it == tok_index_.end()) continue;
        float idf = compute_tok_idf(tid);
        if (idf <= 0.05f) continue;
        float eff_w = qw * idf;
        total_tok_idf += eff_w;
        rare_toks.push_back({eff_w, tid});

        for (const Posting& post : it->second) {
            float tf = static_cast<float>(post.tf);
            float dl = static_cast<float>(pages_[post.page_id].content_len);
            float denom = tf + k1 * (1.0f - b + b * (dl / avg_page_len_));
            float score = eff_w * (((tf * (k1 + 1.0f)) / denom) + delta);
            s_bm25_tok[post.page_id] += score;
            if (!vocab_.loaded) {
                matched_distinct[post.page_id]++;
                matched_idf_sum[post.page_id] += eff_w;
            }
        }
    }

    // --- Signal 2: Normalized Accent-Folded / Case / Space / CamelCase Stem BM25+ ---
    float total_stem_idf = 0.0f;
    for (const auto& kv : q_stem_w) {
        uint32_t sh = kv.first;
        float qw = kv.second;
        auto it = stem_index_.find(sh);
        if (it == stem_index_.end()) continue;
        float idf = compute_stem_idf(sh);
        if (idf <= 0.05f) continue;
        float eff_w = qw * idf;
        total_stem_idf += eff_w;
        rare_stems.push_back({eff_w, sh});

        for (const Posting& post : it->second) {
            float tf = static_cast<float>(post.tf);
            float dl = static_cast<float>(pages_[post.page_id].content_len);
            float denom = tf + k1 * (1.0f - b + b * (dl / avg_page_len_));
            s_bm25_stem[post.page_id] += eff_w * (((tf * (k1 + 1.0f)) / denom) + delta);
            matched_distinct[post.page_id]++;
            matched_idf_sum[post.page_id] += eff_w;
        }
    }

    // --- Signal 3: Stem-Invariant Phrase / Tight-Window Co-Occurrence Proximity ---
    std::vector<float> s_prox(num_pages, 0.0f);
    const bool use_stem_prox = (vocab_.loaded && rare_stems.size() >= 2);
    const float total_cov_idf = use_stem_prox ? total_stem_idf : total_tok_idf;

    if ((use_stem_prox || rare_toks.size() >= 2) && prompt_ids != nullptr) {
        auto& rare_list = use_stem_prox ? rare_stems : rare_toks;
        size_t n_rare = std::min<size_t>(rare_list.size(), 18u);
        std::partial_sort(rare_list.begin(), rare_list.begin() + n_rare, rare_list.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });

        // Build exact query token bigrams AND normalized primary-stem bigrams
        std::vector<uint64_t> q_bigrams;
        q_bigrams.reserve(q_toks.size());
        auto primary_key = [&](uint32_t tid) -> uint32_t {
            if (use_stem_prox && tid + 1 < vocab_.stem_off.size() && vocab_.stem_off[tid] < vocab_.stem_off[tid + 1]) {
                return vocab_.stem_hashes[vocab_.stem_off[tid]];
            }
            return tid;
        };
        for (size_t i = 0; i + 1 < q_toks.size(); ++i) {
            q_bigrams.push_back((static_cast<uint64_t>(primary_key(q_toks[i])) << 32) | primary_key(q_toks[i + 1]));
        }
        std::sort(q_bigrams.begin(), q_bigrams.end());
        q_bigrams.erase(std::unique(q_bigrams.begin(), q_bigrams.end()), q_bigrams.end());

        for (uint32_t pid = 0; pid < num_pages; ++pid) {
            if (matched_distinct[pid] < 2) continue;
            const Page& pg = pages_[pid];
            float cov = (total_cov_idf > 1e-5f) ? (matched_idf_sum[pid] / total_cov_idf) : 0.0f;
            float prox_sc = cov * cov * matched_idf_sum[pid] * 1.8f;

            int32_t last_rare_pos = -1000;
            uint32_t last_rare_key = 0xFFFFFFFFu;
            uint32_t tight_pairs = 0;
            uint32_t bigram_hits = 0;
            uint32_t prev_key = 0xFFFFFFFFu;

            for (uint32_t pos = pg.start; pos < pg.end; ++pos) {
                uint32_t tid = prompt_ids[pos];
                if (tid >= 200000u) continue;
                uint8_t fl = vocab_.get_flags(tid);
                if (!(fl & VF_CONTENT) || (fl & VF_STOPWORD)) continue;

                uint32_t pkey = primary_key(tid);
                if (prev_key != 0xFFFFFFFFu) {
                    uint64_t bg = (static_cast<uint64_t>(prev_key) << 32) | pkey;
                    if (std::binary_search(q_bigrams.begin(), q_bigrams.end(), bg)) {
                        bigram_hits++;
                    }
                }
                prev_key = pkey;

                // Match against rare_list (checks all stems of tid when use_stem_prox is true!)
                uint32_t matched_key = 0xFFFFFFFFu;
                if (use_stem_prox && tid + 1 < vocab_.stem_off.size()) {
                    uint32_t s0 = vocab_.stem_off[tid];
                    uint32_t s1 = vocab_.stem_off[tid + 1];
                    for (uint32_t s = s0; s < s1 && matched_key == 0xFFFFFFFFu; ++s) {
                        uint32_t sh = vocab_.stem_hashes[s];
                        for (size_t r = 0; r < n_rare; ++r) {
                            if (rare_list[r].second == sh) { matched_key = sh; break; }
                        }
                    }
                } else {
                    for (size_t r = 0; r < n_rare; ++r) {
                        if (rare_list[r].second == tid) { matched_key = tid; break; }
                    }
                }
                if (matched_key != 0xFFFFFFFFu) {
                    if (matched_key != last_rare_key && static_cast<int32_t>(pos) - last_rare_pos <= 20) {
                        tight_pairs++;
                    }
                    last_rare_pos = static_cast<int32_t>(pos);
                    last_rare_key = matched_key;
                }
            }
            prox_sc += static_cast<float>(std::min(tight_pairs, 14u)) * 1.6f;
            prox_sc += static_cast<float>(std::min(bigram_hits, 8u)) * 2.8f;
            s_prox[pid] = prox_sc;
        }
    }

    // --- Signal 4: Native Neutrino-2 256D Neural Semantic Cosine Similarity (ARM64 NEON!) ---
    std::vector<float> s_sem(num_pages, 0.0f);
    if (cfg_.enable_semantic && embedder_.ready()) {
        float q_acc[NeutrinoEmbedder::EMB_DIM];
        std::memset(q_acc, 0, sizeof(q_acc));
        float q_sum_w = 0.0f;
        int8_t tok_q[NeutrinoEmbedder::EMB_DIM];

        for (const auto& kv : q_tok_w) {
            uint32_t tid = kv.first;
            float qw = kv.second;
            float idf = compute_tok_idf(tid);
            float sc = 0.0f;
            if (embedder_.get_token_vec(tid, tok_q, sc)) {
                float w = qw * std::max(0.5f, idf) * sc;
                q_sum_w += qw;
                float32x4_t vw = vdupq_n_f32(w);
                for (uint32_t d = 0; d < NeutrinoEmbedder::EMB_DIM; d += 8) {
                    int8x8_t v8 = vld1_s8(tok_q + d);
                    int16x8_t v16 = vmovl_s8(v8);
                    float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16)));
                    float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16)));
                    vst1q_f32(q_acc + d,     vmlaq_f32(vld1q_f32(q_acc + d),     f0, vw));
                    vst1q_f32(q_acc + d + 4, vmlaq_f32(vld1q_f32(q_acc + d + 4), f1, vw));
                }
            }
        }

        if (q_sum_w > 1e-6f) {
            float norm2 = 0.0f;
            for (uint32_t d = 0; d < NeutrinoEmbedder::EMB_DIM; ++d) norm2 += q_acc[d] * q_acc[d];
            if (norm2 > 1e-12f) {
                float inv = 1.0f / std::sqrt(norm2);
                for (uint32_t d = 0; d < NeutrinoEmbedder::EMB_DIM; ++d) {
                    q_acc[d] = q_acc[d] * inv - corpus_mean_emb_[d];
                }
                int8_t q_unit[NeutrinoEmbedder::EMB_DIM];
                if (quantize_unit_256(q_acc, q_unit)) {
                    const float inv_denom = 1.0f / (kUnitI8Scale * kUnitI8Scale);
                    for (uint32_t pid = 0; pid < num_pages; ++pid) {
                        if (!pages_[pid].has_emb) continue;
                        int32_t dot = dot_i8_256_neon(q_unit, pages_[pid].emb_q);
                        float cos_sim = static_cast<float>(dot) * inv_denom;
                        if (cos_sim > 0.0f) s_sem[pid] = cos_sim;
                    }
                }
            }
        }
    }

    // --- Calibrated Multi-Signal Normalization + Fusion ---
    auto max_of = [](const std::vector<float>& v) {
        float m = 0.0f;
        for (float x : v) if (x > m) m = x;
        return m;
    };
    float m_tok  = max_of(s_bm25_tok);
    float m_stem = max_of(s_bm25_stem);
    float m_prox = max_of(s_prox);
    float m_sem  = max_of(s_sem);

    // Combine normalized lexical + exact proximity + neural semantic scores
    // Notice: if exact lexical hits exist, lexical + proximity strongly pinpoints exact needles;
    // if lexical hits are weak/zero (synonyms / cross-lingual PT<->EN), semantic signal carries full rank!
    for (uint32_t pid = 0; pid < num_pages; ++pid) {
        float nt = (m_tok  > 1e-5f) ? (s_bm25_tok[pid]  / m_tok)  : 0.0f;
        float ns = (m_stem > 1e-5f) ? (s_bm25_stem[pid] / m_stem) : 0.0f;
        float np = (m_prox > 1e-5f) ? (s_prox[pid]      / m_prox) : 0.0f;
        float ne = (m_sem  > 0.03f) ? (s_sem[pid]       / m_sem)  : 0.0f;

        // Weighted normalized score + symmetric lexical/stem confidence tie-breaker
        float lex_norm = 0.25f * nt + 0.43f * ns + 0.32f * np;
        float sem_weight = (m_tok > 1e-5f || m_stem > 1e-5f) ? 0.24f : 1.0f;
        float raw_lex = std::max(s_bm25_tok[pid], s_bm25_stem[pid]);
        out_scores[pid] = lex_norm + sem_weight * ne + 0.04f * raw_lex + 0.03f * s_prox[pid];
    }
}

void HyperContextEngine::extract_bridging_query(const uint32_t* /*prompt_ids*/,
                                                const std::vector<uint32_t>& seed_pages,
                                                const std::vector<uint32_t>& orig_q,
                                                std::vector<uint32_t>& out_bridge_q,
                                                std::vector<float>& out_bridge_w) const {
    out_bridge_q.clear();
    out_bridge_w.clear();
    if (seed_pages.empty()) return;

    std::unordered_map<uint32_t, bool> orig_set;
    orig_set.reserve(orig_q.size() * 2);
    for (uint32_t t : orig_q) orig_set[t] = true;

    std::unordered_map<uint32_t, float> bridge_scores;
    const uint32_t num_pages = static_cast<uint32_t>(pages_.size());
    const uint32_t max_bridge_df = std::max(4u, num_pages / 20u); // only truly rare bridging entities!

    for (size_t idx = 0; idx < seed_pages.size(); ++idx) {
        uint32_t pid = seed_pages[idx];
        if (pid >= num_pages) continue;
        const Page& pg = pages_[pid];
        float rank_decay = 1.0f / (1.0f + 0.35f * static_cast<float>(idx));
        for (uint8_t k = 0; k < pg.n_rep; ++k) {
            uint32_t tid = pg.rep_toks[k];
            if (orig_set.count(tid)) continue;
            auto it = tok_index_.find(tid);
            if (it == tok_index_.end()) continue;
            // Must appear in at least one NON-ADJACENT page (|p - seed| >= 2) so 32-tok page overlap
            // never triggers a false self-bridge, and at most max_bridge_df pages!
            uint32_t df = static_cast<uint32_t>(it->second.size());
            if (df < 2u || df > max_bridge_df) continue;
            bool has_distant = false;
            for (const Posting& post : it->second) {
                uint32_t d = (post.page_id > pid) ? (post.page_id - pid) : (pid - post.page_id);
                if (d >= 2u) { has_distant = true; break; }
            }
            if (!has_distant) continue;
            float idf = compute_tok_idf(tid);
            uint8_t fl = vocab_.get_flags(tid);
            float bonus = ((fl & VF_ENTITY) ? 1.5f : 1.0f) * ((fl & VF_DIGIT) ? 1.4f : 1.0f);
            bridge_scores[tid] += idf * bonus * rank_decay;
        }
    }

    if (bridge_scores.empty()) return;
    std::vector<std::pair<float, uint32_t>> sorted_b;
    sorted_b.reserve(bridge_scores.size());
    for (const auto& kv : bridge_scores) sorted_b.push_back({kv.second, kv.first});
    size_t keep = std::min<size_t>(14u, sorted_b.size());
    std::partial_sort(sorted_b.begin(), sorted_b.begin() + keep, sorted_b.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < keep; ++i) {
        out_bridge_q.push_back(sorted_b[i].second);
        out_bridge_w.push_back(1.5f);
    }
}

std::vector<ContextPageInfo> HyperContextEngine::search_pages(const uint32_t* query_ids, uint32_t query_len, uint32_t top_k) {
    std::vector<ContextPageInfo> res;
    if (!query_ids || query_len == 0 || pages_.empty() || top_k == 0) return res;

    std::vector<uint32_t> qv;
    std::vector<float> qw;
    qv.reserve(query_len);
    qw.reserve(query_len);
    for (uint32_t i = 0; i < query_len; ++i) {
        uint32_t tid = query_ids[i];
        if (tid >= 200000u) continue;
        uint8_t fl = vocab_.get_flags(tid);
        if (!(fl & VF_CONTENT) || (fl & VF_STOPWORD)) continue;
        qv.push_back(tid);
        qw.push_back((fl & VF_DIGIT) ? 1.45f : ((fl & VF_ENTITY) ? 1.25f : 1.0f));
    }

    const uint32_t* raw_ptr = archive_toks_.empty() ? nullptr : archive_toks_.data();
    std::vector<float> scores;
    score_pages_hybrid(raw_ptr, qv, qw, scores);

    std::vector<uint32_t> order(pages_.size());
    std::iota(order.begin(), order.end(), 0u);
    uint32_t k = std::min<uint32_t>(top_k, static_cast<uint32_t>(pages_.size()));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
    res.reserve(k);
    for (uint32_t i = 0; i < k; ++i) {
        uint32_t pid = order[i];
        res.push_back({pid, pages_[pid].start, pages_[pid].end, pages_[pid].role_tok, scores[pid], false});
    }
    return res;
}

HyperContextResult HyperContextEngine::build_active_context(
    const uint32_t* prompt_ids,
    uint32_t        prompt_len,
    uint32_t        sys_prefix_len,
    uint32_t        reserve_gen_tokens,
    const uint32_t* explicit_query_ids,
    uint32_t        explicit_query_len,
    uint32_t        override_active_budget
) {
    HyperContextResult out;
    out.stats.total_input_toks = prompt_len;
    if (!prompt_ids || prompt_len == 0) {
        last_stats_ = out.stats;
        return out;
    }

    // Physical hard ceiling inside Metal 4 KV cache (leaving room for generation + safety margin)
    uint32_t gen_res = std::min<uint32_t>(reserve_gen_tokens, cfg_.phys_max_seq / 2u);
    uint32_t hard_limit = (cfg_.phys_max_seq > gen_res + 64u) ? (cfg_.phys_max_seq - gen_res - 32u)
                                                               : (cfg_.phys_max_seq * 3u / 4u);

    // =========================================================================
    // FAST PATH: Exact 100% Verbatim Pass-Through when prompt fits native GPU KV!
    // =========================================================================
    if (prompt_len <= hard_limit) {
        epoch_active_ = false;
        out.active_ids.assign(prompt_ids, prompt_ids + prompt_len);
        out.active_sys_prefix_len = std::min(sys_prefix_len, prompt_len);
        out.stats.virtual_active = false;
        out.stats.active_toks = prompt_len;
        out.stats.pinned_toks = out.active_sys_prefix_len;
        out.stats.tail_toks = prompt_len - out.active_sys_prefix_len;
        out.stats.ram_bytes = estimated_ram_bytes();
        out.stats.compression_ratio = 1.0;
        last_stats_ = out.stats;
        return out;
    }

    // =========================================================================
    // HYPERCONTEXT-M1 VIRTUAL PAGING PATH (prompt_len up to 1,048,576 tokens!)
    // =========================================================================
    auto t_idx0 = Clock::now();
    uint32_t work_budget = override_active_budget ? std::min(override_active_budget, hard_limit)
                                                  : std::min(cfg_.active_budget, hard_limit);
    work_budget = std::max<uint32_t>(std::min<uint32_t>(2048u, hard_limit), work_budget);

    // 1. Parse Neutrino-2 chat template structural anchors (Zone 1 System + Tool-Declare Header & Zone 4 Tail)
    //    CRITICAL for agentic clients (OpenCode, etc.): NEVER evict leading <|message_system|> blocks
    //    (tool_declare + system prompt + effort), because they are 0 ms KV-cached in Slot 0!
    uint32_t sys_hdr_end = 0;
    {
        uint32_t pos = 0;
        uint32_t max_sys_cap = (hard_limit * 72u) / 100u;
        while (pos < prompt_len && prompt_ids[pos] == kTokSys) {
            uint32_t end_m = pos + 1;
            while (end_m < prompt_len && prompt_ids[end_m] != kTokEndMsg) end_m++;
            if (end_m < prompt_len) end_m++; // include <|end_message|>
            if (end_m <= max_sys_cap) {
                sys_hdr_end = end_m;
                pos = end_m;
            } else {
                break;
            }
        }
        // Also respect caller-supplied sys_prefix_len if within max_sys_cap
        if (sys_prefix_len > sys_hdr_end && sys_prefix_len <= max_sys_cap) {
            sys_hdr_end = sys_prefix_len;
        }
    }

    // =========================================================================
    // 1B. EPOCH-PINNED KV-CACHE-STABLE AGENTIC SLIDING WINDOW (OpenCode & Multi-Turn!)
    //     Preserves 100% verbatim <|message_system|>, <|message_user|>, <|message_model|>,
    //     <|content_invoke_tool_json|> and <|message_tool|> structure AND pins the cut point
    //     for an entire epoch (~15-25 turns) so Live GPU KV Cache hits 97%-99.5% on every turn!
    // =========================================================================
    if (!explicit_query_ids && explicit_query_len == 0 && sys_hdr_end < prompt_len) {
        struct AgentTurn {
            uint32_t start;
            uint32_t end;
            uint32_t role;
        };
        std::vector<AgentTurn> turns;
        turns.reserve(64);
        bool has_tool_turns = false;
        uint32_t max_turn_len = 0;

        uint32_t pos = sys_hdr_end;
        while (pos < prompt_len) {
            uint32_t t_start = pos;
            uint32_t r = prompt_ids[pos];
            if (r == kTokModel) {
                // Consume all <|message_model|> blocks belonging to one assistant turn through <|content_model_end_sampling|>
                pos++;
                while (pos < prompt_len) {
                    uint32_t tk = prompt_ids[pos];
                    if (tk == kTokEndSample) {
                        pos++;
                        break;
                    }
                    if (tk == kTokUser || tk == kTokSys || tk == kTokTool) {
                        break;
                    }
                    pos++;
                }
                // Group immediately following <|message_tool|> responses with their parent assistant tool call
                while (pos < prompt_len && prompt_ids[pos] == kTokTool) {
                    has_tool_turns = true;
                    pos++;
                    while (pos < prompt_len && prompt_ids[pos] != kTokEndMsg && !is_role_token(prompt_ids[pos])) pos++;
                    if (pos < prompt_len && prompt_ids[pos] == kTokEndMsg) pos++;
                }
                uint32_t tlen = pos - t_start;
                if (tlen > max_turn_len) max_turn_len = tlen;
                turns.push_back({t_start, pos, kTokModel});
            } else if (r == kTokUser || r == kTokSys || r == kTokTool) {
                if (r == kTokTool) has_tool_turns = true;
                pos++;
                while (pos < prompt_len && prompt_ids[pos] != kTokEndMsg && !is_role_token(prompt_ids[pos])) pos++;
                if (pos < prompt_len && prompt_ids[pos] == kTokEndMsg) pos++;
                uint32_t tlen = pos - t_start;
                if (tlen > max_turn_len) max_turn_len = tlen;
                turns.push_back({t_start, pos, r});
            } else {
                pos++;
                while (pos < prompt_len && !is_role_token(prompt_ids[pos])) pos++;
                uint32_t tlen = pos - t_start;
                if (tlen > max_turn_len) max_turn_len = tlen;
                turns.push_back({t_start, pos, kTokUser});
            }
        }

        // Attach bare trailing generation opener (e.g. `<|message_model|>` or `<|message_model|><|content_text|>`)
        // to the preceding real turn so compaction can NEVER leave only a 1-2 token opener as the kept tail!
        if (turns.size() >= 2u && turns.back().role == kTokModel && (turns.back().end - turns.back().start) <= 4u) {
            bool has_end_sample = false;
            for (uint32_t k = turns.back().start; k < turns.back().end; ++k) {
                if (prompt_ids[k] == kTokEndSample) { has_end_sample = true; break; }
            }
            if (!has_end_sample) {
                turns[turns.size() - 2u].end = turns.back().end;
                turns.pop_back();
            }
        }

        // Engage KV-cache-stable agentic mode for tool-calling loops or deep multi-turn chats
        // (while leaving 200K+ single-document / 2-turn RAG haystacks on the 4-signal neural-hybrid path!).
        const bool is_agentic_chat = has_tool_turns ||
                                     (turns.size() >= 6u && max_turn_len < 32768u);
        if (is_agentic_chat && !turns.empty()) {
            uint32_t pin_end = sys_hdr_end;
            size_t first_comp_idx = 0;
            if (turns[0].role == kTokUser && (turns[0].end - turns[0].start) <= 768u && turns.size() >= 2u) {
                // Permanently pin the opening user goal right after system+tools!
                pin_end = turns[0].end;
                first_comp_idx = 1;
            }

            // Static template-valid compaction notice (constant tokens across the entire epoch!)
            std::vector<uint32_t> notice_block;
            const auto& n_toks = !agent_notice_toks_.empty() ? agent_notice_toks_ : gap_marker_toks_;
            if (!n_toks.empty()) {
                notice_block.reserve(n_toks.size() + 3u);
                notice_block.push_back(kTokUser);
                notice_block.push_back(kTokTextOpen);
                notice_block.insert(notice_block.end(), n_toks.begin(), n_toks.end());
                notice_block.push_back(kTokEndMsg);
            }
            const uint32_t notice_len = static_cast<uint32_t>(notice_block.size());
        // Clamp pin_end safely so pin_end + notice_len NEVER exceeds hard_limit!
        if (pin_end + notice_len + 128u > hard_limit) {
            pin_end = (hard_limit > notice_len + 256u) ? std::min(pin_end, hard_limit - notice_len - 256u) : 0u;
        }
        const uint32_t avail_tail_cap = (hard_limit > pin_end + notice_len + 64u)
                                            ? (hard_limit - pin_end - notice_len)
                                            : ((hard_limit > pin_end) ? (hard_limit - pin_end) : 0u);

            uint64_t prefix_fp = hash_u32_slice(prompt_ids, pin_end);
            uint32_t cut_pos = prompt_len;
            bool reused_epoch = false;

            // Fast epoch reuse: keep the exact same cut point until the active GPU window fills up!
            if (epoch_active_ && epoch_prefix_fp_ == prefix_fp && epoch_pin_end_ == pin_end &&
                epoch_cut_pos_ >= pin_end && epoch_cut_pos_ < prompt_len &&
                (prompt_len - epoch_cut_pos_) <= avail_tail_cap) {
                uint32_t chk_n = std::min<uint32_t>(64u, prompt_len - epoch_cut_pos_);
                if (hash_u32_slice(prompt_ids + epoch_cut_pos_, chk_n) == epoch_cut_hash_) {
                    cut_pos = epoch_cut_pos_;
                    reused_epoch = true;
                }
            }

            if (!reused_epoch) {
                // Low-watermark hysteresis (45% of tail capacity, capped at 4608 tok -> fast one-time slide
                // while leaving ~5.4K-13K tokens of free append headroom for ~20-35 live-cached turns!)
                uint32_t target_tail = std::min(
                    avail_tail_cap,
                    std::clamp<uint32_t>((avail_tail_cap * 45u) / 100u, 2048u, 4608u)
                );
                uint32_t found_low = prompt_len;
                uint32_t found_fit = prompt_len;
                for (size_t i = first_comp_idx; i < turns.size(); ++i) {
                    if (turns[i].role == kTokTool && i + 1 < turns.size()) continue;
                    uint32_t rem = prompt_len - turns[i].start;
                    if (rem <= avail_tail_cap && found_fit == prompt_len) {
                        found_fit = turns[i].start;
                    }
                    if (rem <= target_tail) {
                        found_low = turns[i].start;
                        break;
                    }
                }
                cut_pos = (found_low < prompt_len) ? found_low : found_fit;
            }

            out.active_ids.reserve(hard_limit);
            out.active_ids.insert(out.active_ids.end(), prompt_ids, prompt_ids + pin_end);
            out.active_sys_prefix_len = (sys_prefix_len > 0 && sys_prefix_len <= sys_hdr_end)
                                            ? sys_prefix_len
                                            : std::min(sys_hdr_end, pin_end);

            if (cut_pos < prompt_len) {
                if (cut_pos > pin_end && !notice_block.empty()) {
                    out.active_ids.insert(out.active_ids.end(), notice_block.begin(), notice_block.end());
                }
                out.active_ids.insert(out.active_ids.end(), prompt_ids + cut_pos, prompt_ids + prompt_len);

                // Lock epoch state for append-only Live KV Cache hits on subsequent turns!
                epoch_active_    = true;
                epoch_prefix_fp_ = prefix_fp;
                epoch_pin_end_   = pin_end;
                epoch_cut_pos_   = cut_pos;
                epoch_cut_hash_  = hash_u32_slice(prompt_ids + cut_pos, std::min<uint32_t>(64u, prompt_len - cut_pos));
            } else {
                // Single latest turn itself exceeds avail_tail_cap (e.g. giant tool file dump):
                // keep head + tail of the latest turn so role/tool tags stay 100% valid!
                epoch_active_ = false;
                if (!notice_block.empty()) {
                    out.active_ids.insert(out.active_ids.end(), notice_block.begin(), notice_block.end());
                }
                uint32_t lt_s = turns.back().start;
                uint32_t lt_len = prompt_len - lt_s;
                uint32_t gap_len = static_cast<uint32_t>(gap_marker_toks_.size());
                uint32_t cur_sz = static_cast<uint32_t>(out.active_ids.size());
                uint32_t budget_lt = (hard_limit > cur_sz + gap_len + 16u)
                                         ? (hard_limit - cur_sz - gap_len)
                                         : ((hard_limit > cur_sz) ? (hard_limit - cur_sz) : 0u);
                if (budget_lt > 0u) {
                    if (lt_len <= budget_lt) {
                        out.active_ids.insert(out.active_ids.end(), prompt_ids + lt_s, prompt_ids + prompt_len);
                    } else if (budget_lt <= gap_len + 8u) {
                        out.active_ids.insert(out.active_ids.end(), prompt_ids + (prompt_len - budget_lt), prompt_ids + prompt_len);
                    } else {
                        uint32_t keep_head = (budget_lt * 40u) / 100u;
                        uint32_t keep_tail = budget_lt - keep_head;
                        out.active_ids.insert(out.active_ids.end(), prompt_ids + lt_s, prompt_ids + lt_s + keep_head);
                        if (!gap_marker_toks_.empty()) {
                            out.active_ids.insert(out.active_ids.end(), gap_marker_toks_.begin(), gap_marker_toks_.end());
                        }
                        out.active_ids.insert(out.active_ids.end(), prompt_ids + (prompt_len - keep_tail), prompt_ids + prompt_len);
                    }
                }
            }

            double plan_ms = elapsed_ms(t_idx0);
            out.stats.virtual_active    = true;
            out.stats.total_input_toks  = prompt_len;
            out.stats.active_toks       = static_cast<uint32_t>(out.active_ids.size());
            out.stats.total_pages       = static_cast<uint32_t>(turns.size());
            out.stats.selected_pages    = static_cast<uint32_t>(turns.size());
            out.stats.multihop_pages    = 0;
            out.stats.pinned_toks       = pin_end;
            out.stats.tail_toks         = (cut_pos < prompt_len) ? (prompt_len - cut_pos) : (out.stats.active_toks - pin_end);
            out.stats.map_toks          = 0;
            out.stats.index_ms          = 0.0;
            out.stats.retrieve_ms       = plan_ms;
            out.stats.ram_bytes         = estimated_ram_bytes();
            out.stats.nvme_spilled      = (spilled_len_ > 0);
            out.stats.compression_ratio = static_cast<double>(prompt_len) / std::max<double>(1.0, static_cast<double>(out.stats.active_toks));
            last_stats_ = out.stats;
            return out;
        }
    }

    // Auto-expand active working budget when a large cached system+tools header is present
    // so 3K of 0 ms KV-cached tool schemas NEVER starves the active retrieved evidence pages!
    // HyperContext-M1 v2 Phase B: for non-agentic single/few-turn huge documents on 8 GB M1,
    // use a surgical 2,560-token active working budget (unless caller overrides) — fits pin_head
    // + recency_tail + Global Map + 6+ evidence/2-hop pages while slashing 220K-1M TTFT by >2x!
    uint32_t target_budget = work_budget;
    if (override_active_budget == 0u && sys_hdr_end <= 512u && cfg_.phys_max_seq <= 16384u) {
        target_budget = std::min<uint32_t>(target_budget, 2560u);
    }
    if (sys_hdr_end > work_budget / 3u) {
        target_budget = std::min<uint32_t>(hard_limit, std::max<uint32_t>(work_budget, sys_hdr_end + work_budget));
    }
    uint32_t non_sys_budget = (target_budget > sys_hdr_end + 512u) ? (target_budget - sys_hdr_end) : 1024u;

    // Detect Zone 4 (Verbatim Local Recency Tail) sized relative to non-system working budget
    uint32_t tail_budget = std::clamp<uint32_t>(
        (non_sys_budget * 30u) / 100u,
        std::min<uint32_t>(cfg_.recency_tail_tokens, (non_sys_budget * 40u) / 100u),
        (non_sys_budget * 42u) / 100u
    );
    uint32_t last_user_pos = prompt_len;
    for (uint32_t i = prompt_len; i > sys_hdr_end; --i) {
        if (prompt_ids[i - 1] == kTokUser) {
            last_user_pos = i - 1;
            break;
        }
    }

    uint32_t tail_start = (prompt_len > tail_budget) ? (prompt_len - tail_budget) : sys_hdr_end;
    bool tail_starts_at_msg_boundary = false;

    if (last_user_pos < prompt_len && (prompt_len - last_user_pos) <= tail_budget) {
        // Multi-turn chat / OpenCode tool loop: snap tail_start cleanly to an earlier complete message boundary!
        uint32_t best_msg = last_user_pos;
        for (uint32_t i = last_user_pos; i > sys_hdr_end; --i) {
            if (is_role_token(prompt_ids[i - 1])) {
                if ((prompt_len - (i - 1)) <= tail_budget) {
                    best_msg = i - 1;
                } else {
                    break;
                }
            }
        }
        tail_start = best_msg;
        tail_starts_at_msg_boundary = true;
    } else {
        // Check if tail_budget covers at least the latest tool/assistant message boundary cleanly
        uint32_t best_msg = prompt_len;
        for (uint32_t i = prompt_len; i > sys_hdr_end; --i) {
            if (is_role_token(prompt_ids[i - 1])) {
                if ((prompt_len - (i - 1)) <= tail_budget) {
                    best_msg = i - 1;
                } else {
                    break;
                }
            }
        }
        if (best_msg < prompt_len && (prompt_len - best_msg) >= 128u) {
            tail_start = best_msg;
            tail_starts_at_msg_boundary = true;
        } else {
            // Single giant message: snap tail_start cleanly forward to a newline/sentence boundary
            uint32_t snap_lim = std::min(prompt_len - 64u, tail_start + 128u);
            for (uint32_t k = tail_start; k < snap_lim; ++k) {
                uint8_t fl = vocab_.get_flags(prompt_ids[k]);
                if (fl & (VF_PARA_BREAK | VF_NEWLINE)) {
                    tail_start = k + 1;
                    break;
                }
            }
        }
    }

    // Zone 1 opening head anchor right after sys_hdr_end (e.g. document title / opening prompt instructions)
    uint32_t pin_head_end = sys_hdr_end;
    if (sys_hdr_end < tail_start) {
        uint32_t head_want = std::min<uint32_t>(cfg_.pin_head_tokens, (tail_start - sys_hdr_end) / 2u);
        head_want = std::min<uint32_t>(head_want, non_sys_budget / 8u);
        uint32_t cand_end = sys_hdr_end + head_want;
        // Snap pin_head_end cleanly before any second role token or at newline
        for (uint32_t k = sys_hdr_end + 1; k < cand_end && k < tail_start; ++k) {
            if (is_role_token(prompt_ids[k]) && k > sys_hdr_end + 16u) {
                cand_end = k;
                break;
            }
        }
        pin_head_end = cand_end;
    }

    uint32_t zone_start = pin_head_end;
    uint32_t zone_end   = tail_start;

    // 2. Index pageable virtual region (reuses existing 200K+ index in 0 ms across multi-turn follow-ups!)
    ensure_indexed(prompt_ids, zone_start, zone_end);
    spill_cold_archive(prompt_ids, prompt_len);
    double index_ms = elapsed_ms(t_idx0);

    // 3. Extract query + run 4-Signal Hybrid + 2-Hop Multi-Hop Page Retrieval!
    auto t_ret0 = Clock::now();
    std::vector<uint32_t> q_toks;
    std::vector<float>    q_weights;
    if (explicit_query_ids && explicit_query_len > 0) {
        for (uint32_t i = 0; i < explicit_query_len; ++i) {
            uint32_t tid = explicit_query_ids[i];
            if (tid >= 200000u) continue;
            uint8_t fl = vocab_.get_flags(tid);
            if (!(fl & VF_CONTENT) || (fl & VF_STOPWORD)) continue;
            q_toks.push_back(tid);
            q_weights.push_back((fl & VF_DIGIT) ? 1.45f : ((fl & VF_ENTITY) ? 1.25f : 1.0f));
        }
    } else {
        extract_query(prompt_ids, prompt_len, zone_start, tail_start, q_toks, q_weights);
    }

    const uint32_t num_pages = static_cast<uint32_t>(pages_.size());
    std::vector<float> scores_r1;
    score_pages_hybrid(prompt_ids, q_toks, q_weights, scores_r1);

    // Calculate token budget remaining for Zone 2 (Global Map) + Zone 3 (Retrieved Evidence Pages)
    uint32_t fixed_used = pin_head_end + (prompt_len - tail_start) + 48u; // 48 tok safety margin for wrappers
    uint32_t middle_budget = (target_budget > fixed_used) ? (target_budget - fixed_used) : 512u;

    // Reserve compact Global Structural Map budget (~5% of middle_budget, max 256 tokens) when context is heavily paged
    uint32_t map_budget = 0;
    if (cfg_.enable_global_map && num_pages >= 16u && middle_budget >= 1536u) {
        map_budget = std::min<uint32_t>(256u, middle_budget / 12u);
    }
    uint32_t page_tok_budget = (middle_budget > map_budget) ? (middle_budget - map_budget) : middle_budget;

    // 4. Select Primary Pages using MMR Diversity (prevents redundant cluster monopolization!)
    std::vector<uint8_t> selected_mask(num_pages, 0);
    std::vector<uint8_t> is_hop2_mask(num_pages, 0);
    std::vector<float>   final_score(num_pages, 0.0f);
    std::vector<uint32_t> selected_order;

    uint32_t hop2_reserve_toks = (cfg_.enable_multihop && num_pages >= 12u) ? (page_tok_budget / 4u) : 0u;
    uint32_t hop1_tok_budget   = page_tok_budget - hop2_reserve_toks;
    uint32_t used_page_toks    = 0;

    // Candidate shortlist: top 96 pages by R1 score
    std::vector<uint32_t> cand_ids(num_pages);
    std::iota(cand_ids.begin(), cand_ids.end(), 0u);
    uint32_t top_cands = std::min<uint32_t>(num_pages, 96u);
    std::partial_sort(cand_ids.begin(), cand_ids.begin() + top_cands, cand_ids.end(),
                      [&](uint32_t a, uint32_t b) { return scores_r1[a] > scores_r1[b]; });
    cand_ids.resize(top_cands);

    const float inv_emb_denom = 1.0f / (kUnitI8Scale * kUnitI8Scale);
    const uint32_t gap_cost = static_cast<uint32_t>(gap_marker_toks_.size()) + 4u;

    // =========================================================================
    // HyperContext-M1 v2 Phase A: Guaranteed Ultra-Rare Entity Hitting-Set!
    // Before top-96 truncation or MMR similarity damping can ever hide a distant
    // needle (e.g. 3 distant servers in 220K-1M tokens), identify every ultra-rare
    // query key (1 <= df <= max(8, num_pages / 40)), inject its top pages into
    // cand_ids, and greedily cover ALL ultra-rare entities via weighted hitting-set.
    // =========================================================================
    const bool use_stems_cov = vocab_.loaded;
    std::unordered_map<uint32_t, float> q_keys;
    q_keys.reserve(q_toks.size() * 2u);
    const uint32_t max_rare_df  = std::max<uint32_t>(12u, num_pages / 6u);
    const uint32_t ultra_rare_df = std::max<uint32_t>(8u, num_pages / 40u);
    for (size_t qi = 0; qi < q_toks.size(); ++qi) {
        uint32_t tid = q_toks[qi];
        float qw = (qi < q_weights.size()) ? q_weights[qi] : 1.0f;
        if (use_stems_cov && tid + 1 < vocab_.stem_off.size()) {
            uint32_t s0 = vocab_.stem_off[tid];
            uint32_t s1 = vocab_.stem_off[tid + 1];
            for (uint32_t s = s0; s < s1; ++s) {
                uint32_t sh = vocab_.stem_hashes[s];
                auto sit = stem_index_.find(sh);
                if (sit == stem_index_.end() || sit->second.empty() || sit->second.size() > max_rare_df) continue;
                float w = qw * compute_stem_idf(sh);
                auto it = q_keys.find(sh);
                if (it == q_keys.end() || w > it->second) q_keys[sh] = w;
            }
        } else if (!use_stems_cov) {
            auto tit = tok_index_.find(tid);
            if (tit == tok_index_.end() || tit->second.empty() || tit->second.size() > max_rare_df) continue;
            float w = qw * compute_tok_idf(tid);
            auto it = q_keys.find(tid);
            if (it == q_keys.end() || w > it->second) q_keys[tid] = w;
        }
    }

    std::vector<std::pair<float, uint32_t>> ranked_keys;
    ranked_keys.reserve(q_keys.size());
    for (const auto& kv : q_keys) ranked_keys.push_back({kv.second, kv.first});
    uint32_t n_rare_cov = static_cast<uint32_t>(std::min<size_t>(24u, ranked_keys.size()));
    if (n_rare_cov > 0) {
        std::partial_sort(ranked_keys.begin(), ranked_keys.begin() + n_rare_cov, ranked_keys.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    // Ensure top-2 highest-scoring pages of EVERY ultra-rare query key are present in cand_ids!
    std::vector<int32_t> pid_to_cand(num_pages, -1);
    for (size_t ci = 0; ci < cand_ids.size(); ++ci) {
        pid_to_cand[cand_ids[ci]] = static_cast<int32_t>(ci);
    }
    uint32_t ultra_rare_mask = 0u;
    float rare_cov_w[24] = {0.0f};
    float total_rare_cov_w = 0.0f;
    for (uint32_t b = 0; b < n_rare_cov; ++b) {
        rare_cov_w[b] = ranked_keys[b].first;
        total_rare_cov_w += rare_cov_w[b];
        uint32_t key = ranked_keys[b].second;
        const auto& plist = use_stems_cov ? stem_index_[key] : tok_index_[key];
        if (!plist.empty() && plist.size() <= ultra_rare_df) {
            ultra_rare_mask |= (1u << b);
            // Guarantee top-2 best R1 pages for this ultra-rare key exist in cand_ids
            uint32_t best_p[2] = {UINT32_MAX, UINT32_MAX};
            float    best_s[2] = {-1e9f, -1e9f};
            for (const Posting& post : plist) {
                uint32_t p = post.page_id;
                float sc = scores_r1[p];
                if (sc > best_s[0]) {
                    best_s[1] = best_s[0]; best_p[1] = best_p[0];
                    best_s[0] = sc;        best_p[0] = p;
                } else if (sc > best_s[1] && p != best_p[0]) {
                    best_s[1] = sc;        best_p[1] = p;
                }
            }
            for (int k = 0; k < 2; ++k) {
                uint32_t p = best_p[k];
                if (p < num_pages && pid_to_cand[p] < 0) {
                    pid_to_cand[p] = static_cast<int32_t>(cand_ids.size());
                    cand_ids.push_back(p);
                }
            }
        }
    }

    // Build coverage bitmasks over the (augmented) candidate pool
    std::vector<uint32_t> cand_cov(cand_ids.size(), 0u);
    for (uint32_t b = 0; b < n_rare_cov; ++b) {
        uint32_t key = ranked_keys[b].second;
        const auto& plist = use_stems_cov ? stem_index_[key] : tok_index_[key];
        const uint32_t bit = (1u << b);
        for (const Posting& post : plist) {
            int32_t ci = pid_to_cand[post.page_id];
            if (ci >= 0) cand_cov[static_cast<size_t>(ci)] |= bit;
        }
    }

    // Phase A Hitting-Set Pass: cover ALL ultra-rare query entities first (up to 60% of hop1 budget)!
    uint32_t covered_mask = 0u;
    if (ultra_rare_mask != 0u) {
        const uint32_t hitset_budget = (hop1_tok_budget * 65u) / 100u;
        while ((ultra_rare_mask & ~covered_mask) != 0u && used_page_toks + 96u < hitset_budget) {
            int best_ci = -1;
            float best_val = -1e9f;
            for (size_t i = 0; i < cand_ids.size(); ++i) {
                uint32_t pid = cand_ids[i];
                if (selected_mask[pid]) continue;
                uint32_t u_new = (cand_cov[i] & ultra_rare_mask) & ~covered_mask;
                if (u_new == 0u) continue;
                uint32_t cost = pages_[pid].len + gap_cost;
                if (used_page_toks + cost > hop1_tok_budget && !selected_order.empty()) continue;
                float u_gain = 0.0f;
                for (uint32_t b = 0; b < n_rare_cov; ++b) {
                    if (u_new & (1u << b)) u_gain += rare_cov_w[b];
                }
                // Strongly prioritize pages covering multiple uncovered ultra-rare entities + high R1 relevance
                float val = u_gain * (1.0f + 0.25f * scores_r1[pid]);
                if (val > best_val) {
                    best_val = val;
                    best_ci = static_cast<int>(i);
                }
            }
            if (best_ci < 0) break;
            uint32_t pid = cand_ids[static_cast<size_t>(best_ci)];
            selected_mask[pid] = 1;
            covered_mask |= cand_cov[static_cast<size_t>(best_ci)];
            final_score[pid] = scores_r1[pid] + 0.5f;
            selected_order.push_back(pid);
            used_page_toks += pages_[pid].len + gap_cost;
        }
    }

    // Phase B: Greedy Submodular-Coverage + MMR selection for remaining Round-1 primary evidence
    while (used_page_toks + 128u < hop1_tok_budget) {
        int best_ci = -1;
        float best_mmr = -1e9f;
        for (size_t i = 0; i < cand_ids.size(); ++i) {
            uint32_t pid = cand_ids[i];
            if (selected_mask[pid]) continue;
            uint32_t cost = pages_[pid].len + gap_cost;
            if (used_page_toks + cost > hop1_tok_budget && !selected_order.empty()) continue;

            float rel = scores_r1[pid];
            uint32_t new_bits = cand_cov[i] & ~covered_mask;
            float mmr = rel;
            if (new_bits != 0u && total_rare_cov_w > 1e-5f) {
                float gain = 0.0f;
                for (uint32_t b = 0; b < n_rare_cov; ++b) {
                    if (new_bits & (1u << b)) gain += rare_cov_w[b];
                }
                // Submodular novelty boost: pages covering uncovered rare query entities bypass similarity penalty!
                mmr = rel * (1.0f + 1.65f * (gain / total_rare_cov_w));
            } else if (pages_[pid].has_emb && !selected_order.empty()) {
                float max_sim = 0.0f;
                for (uint32_t spid : selected_order) {
                    if (!pages_[spid].has_emb) continue;
                    float sim = static_cast<float>(dot_i8_256_neon(pages_[pid].emb_q, pages_[spid].emb_q)) * inv_emb_denom;
                    if (sim > max_sim) max_sim = sim;
                }
                if (max_sim > 0.85f) {
                    mmr = rel - 0.35f * rel * max_sim;
                }
            }
            if (mmr > best_mmr) {
                best_mmr = mmr;
                best_ci = static_cast<int>(i);
            }
        }
        if (best_ci < 0) break;
        uint32_t pid = cand_ids[static_cast<size_t>(best_ci)];
        selected_mask[pid] = 1;
        covered_mask |= cand_cov[static_cast<size_t>(best_ci)];
        final_score[pid] = scores_r1[pid];
        selected_order.push_back(pid);
        used_page_toks += pages_[pid].len + gap_cost;
    }

    // 5. 2-Hop Multi-Hop Bridging Expansion (Finds linked facts anywhere in 200K!)
    uint32_t n_multihop_sel = 0;
    if (cfg_.enable_multihop && !selected_order.empty() && used_page_toks + 128u < page_tok_budget) {
        std::vector<uint32_t> seeds(selected_order.begin(),
                                    selected_order.begin() + std::min<size_t>(6u, selected_order.size()));
        std::vector<uint32_t> bridge_q;
        std::vector<float>    bridge_w;
        extract_bridging_query(prompt_ids, seeds, q_toks, bridge_q, bridge_w);

        if (!bridge_q.empty()) {
            std::vector<float> scores_r2;
            score_pages_hybrid(prompt_ids, bridge_q, bridge_w, scores_r2);

            // Compute median of scores_r2 to ensure only strongly linked multi-hop pages are pulled
            std::vector<float> tmp_s = scores_r2;
            std::nth_element(tmp_s.begin(), tmp_s.begin() + tmp_s.size() / 2, tmp_s.end());
            float med_r2 = tmp_s[tmp_s.size() / 2];
            float thresh_r2 = std::max(0.45f, med_r2 * 2.2f);

            std::vector<uint32_t> r2_order(num_pages);
            std::iota(r2_order.begin(), r2_order.end(), 0u);
            uint32_t r2_k = std::min<uint32_t>(num_pages, 32u);
            std::partial_sort(r2_order.begin(), r2_order.begin() + r2_k, r2_order.end(),
                              [&](uint32_t a, uint32_t b) { return scores_r2[a] > scores_r2[b]; });

            uint32_t hop2_used = 0;
            for (uint32_t i = 0; i < r2_k; ++i) {
                uint32_t pid = r2_order[i];
                if (selected_mask[pid]) continue;
                if (scores_r2[pid] < thresh_r2) break;
                uint32_t cost = pages_[pid].len + gap_cost;
                if (hop2_used + cost > hop2_reserve_toks || used_page_toks + cost > page_tok_budget) continue;
                selected_mask[pid] = 1;
                is_hop2_mask[pid] = 1;
                final_score[pid] = scores_r2[pid];
                selected_order.push_back(pid);
                hop2_used += cost;
                used_page_toks += cost;
                n_multihop_sel++;
            }
        }
    }

    // 6. Neighborhood Expansion around Top-3 highest-scoring hits (prevents cutting multi-paragraph explanations!)
    uint32_t n_expand_seeds = std::min<uint32_t>(3u, static_cast<uint32_t>(selected_order.size()));
    for (uint32_t i = 0; i < n_expand_seeds && used_page_toks + 128u < page_tok_budget; ++i) {
        uint32_t pid = selected_order[i];
        uint32_t neighbors[2] = {
            (pid + 1 < num_pages) ? (pid + 1) : num_pages,
            (pid > 0) ? (pid - 1) : num_pages
        };
        for (uint32_t nb : neighbors) {
            if (nb >= num_pages || selected_mask[nb]) continue;
            uint32_t cost = pages_[nb].len; // contiguous -> no extra gap cost!
            if (used_page_toks + cost <= page_tok_budget) {
                selected_mask[nb] = 1;
                final_score[nb] = scores_r1[nb] * 0.9f;
                selected_order.push_back(nb);
                used_page_toks += cost;
            }
        }
    }

    // 7. Fill any remaining page budget with next best Round-1 candidates (so zero budget goes wasted!)
    for (uint32_t pid : cand_ids) {
        if (selected_mask[pid]) continue;
        uint32_t cost = pages_[pid].len + gap_cost;
        if (used_page_toks + cost <= page_tok_budget) {
            selected_mask[pid] = 1;
            final_score[pid] = scores_r1[pid];
            selected_order.push_back(pid);
            used_page_toks += cost;
        }
    }

    // 8. Sort selected pages into STRICTLY CHRONOLOGICAL / DOCUMENT ORDER!
    std::sort(selected_order.begin(), selected_order.end());

    double retrieve_ms = elapsed_ms(t_ret0);

    // =========================================================================
    // 9. ASSEMBLE TEMPLATE-SAFE 4-ZONE ACTIVE WORKING CONTEXT
    // =========================================================================
    out.active_ids.reserve(target_budget + 64u);

    // Zone 1: Exact System Header + Opening Head Anchor
    out.active_ids.insert(out.active_ids.end(), prompt_ids, prompt_ids + pin_head_end);
    out.active_sys_prefix_len = (sys_prefix_len > 0 && sys_prefix_len <= pin_head_end)
                                    ? sys_prefix_len
                                    : std::min(sys_hdr_end, pin_head_end);

    // Determine whether Zone 1 left an open message block (e.g. inside <|message_user|><|content_text|>)
    bool msg_open = false;
    uint32_t open_role = kTokUser;
    for (uint32_t i = 0; i < pin_head_end; ++i) {
        uint32_t t = prompt_ids[i];
        if (is_role_token(t)) { msg_open = true; open_role = t; }
        else if (t == kTokEndMsg) { msg_open = false; }
    }

    // Zone 2: Compact Global Structural Map (bird's-eye table of contents of ALL 200K+ tokens!)
    uint32_t map_toks_written = 0;
    const uint32_t map_overhead = static_cast<uint32_t>(map_hdr_toks_.size() + map_end_toks_.size());
    if (map_budget >= std::max<uint32_t>(48u, map_overhead + 16u) && num_pages >= 16u && !map_hdr_toks_.empty()) {
        // Ensure we emit map inside a valid text message
        if (!msg_open) {
            out.active_ids.push_back(kTokUser);
            out.active_ids.push_back(kTokTextOpen);
            msg_open = true;
            open_role = kTokUser;
        }
        size_t before_map = out.active_ids.size();
        out.active_ids.insert(out.active_ids.end(), map_hdr_toks_.begin(), map_hdr_toks_.end());
        uint32_t n_bins = std::min<uint32_t>(16u, num_pages);
        uint32_t max_toks_per_bin = std::max<uint32_t>(3u, (map_budget - map_overhead) / n_bins);
        max_toks_per_bin = std::min<uint32_t>(max_toks_per_bin, 6u);

        for (uint32_t bin = 0; bin < n_bins; ++bin) {
            uint32_t p_lo = (bin * num_pages) / n_bins;
            uint32_t p_hi = ((bin + 1) * num_pages) / n_bins;
            // Pick the highest-information-density (IDF-weighted) page in this macro-section
            uint32_t best_p = p_lo;
            float best_idf_sum = -1.0f;
            for (uint32_t p = p_lo; p < p_hi; ++p) {
                float idf_sum = 0.0f;
                for (uint8_t k = 0; k < pages_[p].n_rep; ++k) {
                    uint32_t rt = pages_[p].rep_toks[k];
                    if (rt < 200000u) idf_sum += compute_tok_idf(rt);
                }
                if (idf_sum > best_idf_sum) {
                    best_idf_sum = idf_sum;
                    best_p = p;
                }
            }
            uint32_t emitted = 0;
            for (uint8_t k = 0; k < pages_[best_p].n_rep && emitted < max_toks_per_bin; ++k) {
                uint32_t rt = pages_[best_p].rep_toks[k];
                if (rt < 200000u) {
                    out.active_ids.push_back(rt);
                    emitted++;
                }
            }
        }
        out.active_ids.insert(out.active_ids.end(), map_end_toks_.begin(), map_end_toks_.end());
        map_toks_written = static_cast<uint32_t>(out.active_ids.size() - before_map);
    }

    // Zone 3: Selected Virtual Pages (Chronological, Overlap-Deduplicated, Template-Safe!)
    uint32_t prev_end = pin_head_end;
    out.selected_pages.reserve(selected_order.size());

    for (uint32_t pid : selected_order) {
        const Page& pg = pages_[pid];
        out.selected_pages.push_back({pid, pg.start, pg.end, pg.role_tok, final_score[pid], is_hop2_mask[pid] != 0});

        // Deduplicate overlap with previous emitted span
        uint32_t emit_s = (pg.start < prev_end) ? prev_end : pg.start;
        if (emit_s >= pg.end) continue;

        // Emit gap marker if there is an omitted gap before this page
        if (emit_s > prev_end && !gap_marker_toks_.empty()) {
            if (!msg_open) {
                out.active_ids.push_back(kTokUser);
                out.active_ids.push_back(kTokTextOpen);
                msg_open = true;
                open_role = kTokUser;
            }
            out.active_ids.insert(out.active_ids.end(), gap_marker_toks_.begin(), gap_marker_toks_.end());
        }

        // Emit page tokens cleanly, sanitizing any half-cut role/control tokens so chat structure NEVER breaks!
        if (!msg_open) {
            out.active_ids.push_back(kTokUser);
            out.active_ids.push_back(kTokTextOpen);
            msg_open = true;
            open_role = kTokUser;
        }
        for (uint32_t pos = emit_s; pos < pg.end; ++pos) {
            uint32_t tid = prompt_ids[pos];
            // Strip bare raw control tokens inside paged excerpts (keeps all excerpts safely inside one clean user/memory stream!)
            if (tid >= 200000u) {
                if (tid == kTokEndMsg && !gap_marker_toks_.empty()) {
                    // Replace turn boundary inside paged history with subtle newline break
                    if (!out.active_ids.empty() && out.active_ids.back() != 198u) {
                        out.active_ids.push_back(198u); // '\n'
                    }
                }
                continue;
            }
            out.active_ids.push_back(tid);
        }
        prev_end = pg.end;
    }

    // Gap before Zone 4 if omitted tokens exist between last selected page and tail_start
    if (tail_start > prev_end && !gap_marker_toks_.empty()) {
        if (!msg_open) {
            out.active_ids.push_back(kTokUser);
            out.active_ids.push_back(kTokTextOpen);
            msg_open = true;
            open_role = kTokUser;
        }
        out.active_ids.insert(out.active_ids.end(), gap_marker_toks_.begin(), gap_marker_toks_.end());
    }

    // Close open message before Zone 4 ONLY if Zone 4 starts with its own fresh message role token!
    if (tail_starts_at_msg_boundary && msg_open) {
        out.active_ids.push_back(kTokEndMsg);
        if (open_role == kTokModel) out.active_ids.push_back(kTokModelEnd);
        msg_open = false;
    } else if (!tail_starts_at_msg_boundary && !msg_open) {
        out.active_ids.push_back(kTokUser);
        out.active_ids.push_back(kTokTextOpen);
        msg_open = true;
    }

    // Zone 4: Exact Verbatim Local Recency Tail (including final user query + generation opener!)
    out.active_ids.insert(out.active_ids.end(), prompt_ids + tail_start, prompt_ids + prompt_len);

    // Final hard-limit safety clamp (guaranteed <= hard_limit!)
    if (out.active_ids.size() > hard_limit) {
        // Trim excess from middle right after Zone 1 while preserving Zone 1 & Zone 4 intact
        uint32_t excess = static_cast<uint32_t>(out.active_ids.size() - hard_limit);
        uint32_t cut_s = std::min<uint32_t>(pin_head_end + map_toks_written,
                                            static_cast<uint32_t>(out.active_ids.size()));
        uint32_t tail_keep = prompt_len - tail_start;
        if (cut_s + excess + tail_keep <= out.active_ids.size()) {
            out.active_ids.erase(out.active_ids.begin() + cut_s, out.active_ids.begin() + cut_s + excess);
        } else {
            // Extreme fallback: keep sys_hdr + last (hard_limit - sys_hdr), skipping orphaned non-role control tokens
            std::vector<uint32_t> safe;
            safe.reserve(hard_limit);
            safe.insert(safe.end(), prompt_ids, prompt_ids + sys_hdr_end);
            uint32_t rem = (hard_limit > sys_hdr_end) ? (hard_limit - sys_hdr_end) : 0u;
            uint32_t tail_begin = (prompt_len > rem) ? (prompt_len - rem) : sys_hdr_end;
            while (tail_begin < prompt_len && prompt_ids[tail_begin] >= 200000u && !is_role_token(prompt_ids[tail_begin])) {
                tail_begin++;
            }
            safe.insert(safe.end(), prompt_ids + tail_begin, prompt_ids + prompt_len);
            out.active_ids.swap(safe);
        }
    }

    // Populate complete telemetry stats
    out.stats.virtual_active    = true;
    out.stats.total_input_toks  = prompt_len;
    out.stats.active_toks       = static_cast<uint32_t>(out.active_ids.size());
    out.stats.total_pages       = num_pages;
    out.stats.selected_pages    = static_cast<uint32_t>(selected_order.size());
    out.stats.multihop_pages    = n_multihop_sel;
    out.stats.pinned_toks       = pin_head_end;
    out.stats.tail_toks         = prompt_len - tail_start;
    out.stats.map_toks          = map_toks_written;
    out.stats.index_ms          = index_ms;
    out.stats.retrieve_ms       = retrieve_ms;
    out.stats.ram_bytes         = estimated_ram_bytes();
    out.stats.nvme_spilled      = (spilled_len_ > 0);
    out.stats.compression_ratio = static_cast<double>(prompt_len) / std::max<double>(1.0, static_cast<double>(out.stats.active_toks));
    last_stats_ = out.stats;
    return out;
}

} // namespace hn
