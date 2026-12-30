#include "neon_sampler.hpp"
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>

namespace hn {

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

Xoshiro256::Xoshiro256(uint64_t seed_val) {
    seed(seed_val);
}

void Xoshiro256::seed(uint64_t seed_val) {
    if (seed_val == 0) {
        auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        seed_val = static_cast<uint64_t>(now) ^ 0x517cc1b727220a95ULL;
    }
    uint64_t x = seed_val;
    for (int i = 0; i < 4; ++i) s[i] = splitmix64(x);
}

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

uint64_t Xoshiro256::next_u64() {
    const uint64_t result = rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

float Xoshiro256::next_f32() {
    // 24-bit uniform in [0, 1)
    return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
}

NeonSampler::NeonSampler() {
    cands_.reserve(4096);
    tmp_p_.reserve(4096);
    p_rem_.reserve(1024);
    res_p_.reserve(1024);
    samp_ids_.reserve(1024);
    samp_probs_.reserve(1024);
    q_act_ids_.reserve(128);
    q_act_p_.reserve(128);
    seen_stamp_.assign(VOCAB, 0);
    cur_stamp_ = 1;
}

void NeonSampler::apply_rep_penalty(float* logits, const uint32_t* history, uint32_t hist_len,
                                    uint32_t window, float penalty) {
    if (!history || hist_len == 0 || penalty <= 1.0001f || window == 0) return;
    if (++cur_stamp_ == 0) {
        std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0);
        cur_stamp_ = 1;
    }
    uint32_t start = (hist_len > window) ? (hist_len - window) : 0;
    const float inv_pen = 1.0f / penalty;
    for (uint32_t i = start; i < hist_len; ++i) {
        uint32_t tid = history[i];
        if (tid >= VOCAB) continue;
        if (seen_stamp_[tid] == cur_stamp_) continue;
        seen_stamp_[tid] = cur_stamp_;
        float v = logits[tid];
        logits[tid] = (v > 0.0f) ? (v * inv_pen) : (v * penalty);
    }
}

uint32_t NeonSampler::argmax_neon(const float* logits, uint32_t n) const {
    if (n == 0) return 0;
    // Unrolled 4x4 = 16 floats/iter NEON max scan (NaN-safe, -INFINITY init).
    // Note: ARM64 vmaxq_f32 propagates NaN, so fall back to scalar finite scan if mval is non-finite.
    float32x4_t vmax0 = vdupq_n_f32(-INFINITY);
    float32x4_t vmax1 = vdupq_n_f32(-INFINITY);
    float32x4_t vmax2 = vdupq_n_f32(-INFINITY);
    float32x4_t vmax3 = vdupq_n_f32(-INFINITY);
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vmax0 = vmaxq_f32(vmax0, vld1q_f32(logits + i));
        vmax1 = vmaxq_f32(vmax1, vld1q_f32(logits + i + 4));
        vmax2 = vmaxq_f32(vmax2, vld1q_f32(logits + i + 8));
        vmax3 = vmaxq_f32(vmax3, vld1q_f32(logits + i + 12));
    }
    float32x4_t vmax = vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3));
    float mval = vmaxvq_f32(vmax);
    for (; i < n; ++i) {
        if (logits[i] > mval) mval = logits[i];
    }
    if (!std::isfinite(mval)) {
        float best_v = -INFINITY;
        uint32_t best_i = 0;
        for (uint32_t k = 0; k < n; ++k) {
            float v = logits[k];
            if (std::isfinite(v) && v > best_v) { best_v = v; best_i = k; }
        }
        return best_i;
    }
    // Locate exact first index matching mval using NEON compare
    float32x4_t vm = vdupq_n_f32(mval);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        uint32x4_t c0 = vceqq_f32(vld1q_f32(logits + i), vm);
        uint32x4_t c1 = vceqq_f32(vld1q_f32(logits + i + 4), vm);
        uint32x4_t c2 = vceqq_f32(vld1q_f32(logits + i + 8), vm);
        uint32x4_t c3 = vceqq_f32(vld1q_f32(logits + i + 12), vm);
        uint32x4_t any = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
        if (vmaxvq_u32(any) != 0) {
            for (uint32_t k = 0; k < 16; ++k) {
                if (logits[i + k] == mval) return i + k;
            }
        }
    }
    for (; i < n; ++i) {
        if (logits[i] == mval) return i;
    }
    return 0;
}

uint32_t NeonSampler::compute_target_probs(const float* logits_in, float temperature, float top_p,
                                           const uint32_t* history, uint32_t hist_len,
                                           uint32_t rep_window, float rep_penalty,
                                           std::vector<uint32_t>& out_ids,
                                           std::vector<float>& out_probs) {
    out_ids.clear();
    out_probs.clear();

    // First find max logit via NEON (NaN-safe, accounting for rep_penalty on the fly without copying 800KB!)
    float32x4_t vmax0 = vdupq_n_f32(-INFINITY);
    float32x4_t vmax1 = vdupq_n_f32(-INFINITY);
    float32x4_t vmax2 = vdupq_n_f32(-INFINITY);
    float32x4_t vmax3 = vdupq_n_f32(-INFINITY);
    uint32_t i = 0;
    for (; i + 16 <= VOCAB; i += 16) {
        vmax0 = vmaxq_f32(vmax0, vld1q_f32(logits_in + i));
        vmax1 = vmaxq_f32(vmax1, vld1q_f32(logits_in + i + 4));
        vmax2 = vmaxq_f32(vmax2, vld1q_f32(logits_in + i + 8));
        vmax3 = vmaxq_f32(vmax3, vld1q_f32(logits_in + i + 12));
    }
    float raw_max = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
    for (; i < VOCAB; ++i) {
        if (logits_in[i] > raw_max) raw_max = logits_in[i];
    }
    if (!std::isfinite(raw_max)) {
        raw_max = -INFINITY;
        for (uint32_t k = 0; k < VOCAB; ++k) {
            float v = logits_in[k];
            if (std::isfinite(v) && v > raw_max) raw_max = v;
        }
        if (!std::isfinite(raw_max)) {
            out_ids.push_back(0);
            out_probs.push_back(1.0f);
            return 1;
        }
    }

    // Mark penalized history tokens in O(rep_window)
    bool use_pen = (history && hist_len > 0 && rep_penalty > 1.0001f && rep_window > 0);
    if (use_pen) {
        if (++cur_stamp_ == 0) {
            std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0);
            cur_stamp_ = 1;
        }
        uint32_t start = (hist_len > rep_window) ? (hist_len - rep_window) : 0;
        for (uint32_t k = start; k < hist_len; ++k) {
            uint32_t tid = history[k];
            if (tid < VOCAB) seen_stamp_[tid] = cur_stamp_;
        }
    }

    if (temperature <= 1e-5f) {
        // Exact greedy
        uint32_t best_id = 0;
        if (!use_pen) {
            best_id = argmax_neon(logits_in, VOCAB);
        } else {
            // Threshold scan around raw_max / rep_penalty
            float thresh = (raw_max > 0.0f) ? (raw_max / rep_penalty - 1e-3f) : (raw_max * rep_penalty - 1e-3f);
            float best_v = -1e30f;
            float inv_pen = 1.0f / rep_penalty;
            float32x4_t vth = vdupq_n_f32(thresh);
            uint32_t j = 0;
            for (; j + 16 <= VOCAB; j += 16) {
                uint32x4_t m0 = vcgtq_f32(vld1q_f32(logits_in + j), vth);
                uint32x4_t m1 = vcgtq_f32(vld1q_f32(logits_in + j + 4), vth);
                uint32x4_t m2 = vcgtq_f32(vld1q_f32(logits_in + j + 8), vth);
                uint32x4_t m3 = vcgtq_f32(vld1q_f32(logits_in + j + 12), vth);
                if (vmaxvq_u32(vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3))) != 0) {
                    for (uint32_t k = 0; k < 16; ++k) {
                        uint32_t tid = j + k;
                        float v = logits_in[tid];
                        if (v > thresh) {
                            if (seen_stamp_[tid] == cur_stamp_) {
                                v = (v > 0.0f) ? (v * inv_pen) : (v * rep_penalty);
                            }
                            if (v > best_v) { best_v = v; best_id = tid; }
                        }
                    }
                }
            }
            for (; j < VOCAB; ++j) {
                float v = logits_in[j];
                if (seen_stamp_[j] == cur_stamp_) v = (v > 0.0f) ? (v * inv_pen) : (v * rep_penalty);
                if (v > best_v) { best_v = v; best_id = j; }
            }
        }
        out_ids.push_back(best_id);
        out_probs.push_back(1.0f);
        return 1;
    }

    // Stochastic sampling: exact threshold filter (exp(-18) = 1.5e-8 < float32 eps for softmax sum)
    // Account for rep_penalty widening the window safely
    const float inv_temp = 1.0f / temperature;
    const float inv_pen = use_pen ? (1.0f / rep_penalty) : 1.0f;
    float max_margin = 18.0f * temperature;
    float base_max = raw_max;
    if (use_pen) {
        // Worst case top token penalized -> adjust threshold for BOTH positive and negative raw_max!
        base_max = (raw_max > 0.0f) ? (raw_max * inv_pen) : (raw_max * rep_penalty);
    }
    float thresh = base_max - max_margin;

    cands_.clear();
    float32x4_t vth = vdupq_n_f32(thresh);
    uint32_t j = 0;
    for (; j + 16 <= VOCAB; j += 16) {
        uint32x4_t m0 = vcgtq_f32(vld1q_f32(logits_in + j), vth);
        uint32x4_t m1 = vcgtq_f32(vld1q_f32(logits_in + j + 4), vth);
        uint32x4_t m2 = vcgtq_f32(vld1q_f32(logits_in + j + 8), vth);
        uint32x4_t m3 = vcgtq_f32(vld1q_f32(logits_in + j + 12), vth);
        if (vmaxvq_u32(vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3))) != 0) {
            for (uint32_t k = 0; k < 16; ++k) {
                uint32_t tid = j + k;
                float v = logits_in[tid];
                if (v > thresh) {
                    if (use_pen && seen_stamp_[tid] == cur_stamp_) {
                        v = (v > 0.0f) ? (v * inv_pen) : (v * rep_penalty);
                    }
                    cands_.push_back({v, tid});
                }
            }
        }
    }
    for (; j < VOCAB; ++j) {
        float v = logits_in[j];
        if (v > thresh) {
            if (use_pen && seen_stamp_[j] == cur_stamp_) {
                v = (v > 0.0f) ? (v * inv_pen) : (v * rep_penalty);
            }
            cands_.push_back({v, j});
        }
    }

    if (cands_.empty()) {
        uint32_t bid = argmax_neon(logits_in, VOCAB);
        out_ids.push_back(bid);
        out_probs.push_back(1.0f);
        return 1;
    }

    // Sort candidates descending by penalized logit
    std::sort(cands_.begin(), cands_.end(), [](const Cand& a, const Cand& b) {
        return a.val > b.val;
    });

    const float top_val = cands_[0].val;
    double sum_exp = 0.0;
    tmp_p_.resize(cands_.size());
    for (size_t k = 0; k < cands_.size(); ++k) {
        float z = (cands_[k].val - top_val) * inv_temp;
        float e = (z > -25.0f) ? std::exp(z) : 0.0f;
        tmp_p_[k] = e;
        sum_exp += static_cast<double>(e);
    }
    if (sum_exp <= 0.0) {
        out_ids.push_back(cands_[0].id);
        out_probs.push_back(1.0f);
        return 1;
    }

    const float inv_sum = static_cast<float>(1.0 / sum_exp);
    const bool use_top_p = (top_p > 0.0f && top_p < 0.9999f);
    double cum = 0.0;
    size_t keep = 0;
    for (size_t k = 0; k < cands_.size(); ++k) {
        float p = tmp_p_[k] * inv_sum;
        if (p <= 0.0f && keep > 0) break;
        out_ids.push_back(cands_[k].id);
        out_probs.push_back(p);
        cum += static_cast<double>(p);
        keep++;
        if (use_top_p && cum >= static_cast<double>(top_p)) break;
    }

    // Re-normalize after top-p truncation
    if (cum > 0.0 && std::fabs(cum - 1.0) > 1e-6) {
        float inv_c = static_cast<float>(1.0 / cum);
        for (size_t k = 0; k < keep; ++k) out_probs[k] *= inv_c;
    }
    return static_cast<uint32_t>(keep);
}

uint32_t NeonSampler::sample(float* logits, float temperature, float top_p,
                             const uint32_t* history, uint32_t hist_len,
                             uint32_t rep_window, float rep_penalty,
                             Xoshiro256& rng) {
    uint32_t n = compute_target_probs(logits, temperature, top_p, history, hist_len,
                                      rep_window, rep_penalty, samp_ids_, samp_probs_);
    if (n <= 1) return samp_ids_.empty() ? 0 : samp_ids_[0];
    float u = rng.next_f32();
    float cum = 0.0f;
    for (uint32_t k = 0; k < n; ++k) {
        cum += samp_probs_[k];
        if (u < cum) return samp_ids_[k];
    }
    return samp_ids_[n - 1];
}

static inline uint32_t sample_sparse(const std::vector<uint32_t>& ids, const std::vector<float>& probs, Xoshiro256& rng) {
    if (ids.empty()) return 0;
    if (ids.size() == 1) return ids[0];
    double sum = 0.0;
    for (float p : probs) if (p > 0.0f) sum += static_cast<double>(p);
    if (sum <= 1e-12) return ids[0];
    double u = static_cast<double>(rng.next_f32()) * sum;
    double c = 0.0;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (probs[i] <= 0.0f) continue;
        c += static_cast<double>(probs[i]);
        if (u < c) return ids[i];
    }
    return ids.back();
}

bool NeonSampler::lossless_reject_step(
    uint32_t draft_tok,
    const std::vector<uint32_t>& p_ids,
    const std::vector<float>& p_probs,
    const uint32_t* q_ids,
    const float* q_probs,
    uint32_t q_len,
    Xoshiro256& rng,
    uint32_t& out_residual_tok
) {
    uint32_t child_node = 1u;
    int32_t acc = lossless_tree_verify_node(
        &child_node, &draft_tok, 1u, p_ids, p_probs, q_ids, q_probs, q_len, rng, out_residual_tok
    );
    return (acc >= 0);
}

int32_t NeonSampler::lossless_tree_verify_node(
    const uint32_t* child_nodes,
    const uint32_t* child_toks,
    uint32_t n_children,
    const std::vector<uint32_t>& p_ids,
    const std::vector<float>& p_probs,
    const uint32_t* q_ids,
    const float* q_probs,
    uint32_t q_len,
    Xoshiro256& rng,
    uint32_t& out_residual_tok
) {
    if (p_ids.empty()) {
        out_residual_tok = 0;
        return -1;
    }
    if (!child_nodes || !child_toks || n_children == 0u) {
        out_residual_tok = sample_sparse(p_ids, p_probs, rng);
        return -1;
    }

    // Compact non-zero base Q shortlist entries once (typically 4-32 active entries)
    q_act_ids_.clear();
    q_act_p_.clear();
    const bool has_base_q = (q_ids != nullptr && q_probs != nullptr && q_len > 0u);
    if (has_base_q) {
        for (uint32_t i = 0; i < q_len; ++i) {
            if (q_probs[i] > 0.0f) {
                q_act_ids_.push_back(q_ids[i]);
                q_act_p_.push_back(q_probs[i]);
            }
        }
    }
    const bool use_q = !q_act_ids_.empty();

    p_rem_.assign(p_probs.begin(), p_probs.end());
    res_p_.resize(p_ids.size());

    uint32_t excl[16];
    uint32_t n_excl = 0u;

    for (uint32_t ci = 0; ci < n_children; ++ci) {
        uint32_t x = child_toks[ci];

        // Compute normalized q_r over base Q excluding previously rejected siblings
        double q_norm_sum = 0.0;
        float q_x = 0.0f;
        bool point_mass = !use_q;

        if (use_q) {
            for (size_t j = 0; j < q_act_ids_.size(); ++j) {
                uint32_t qid = q_act_ids_[j];
                bool is_ex = false;
                for (uint32_t e = 0; e < n_excl; ++e) {
                    if (excl[e] == qid) { is_ex = true; break; }
                }
                if (!is_ex) q_norm_sum += static_cast<double>(q_act_p_[j]);
            }
            if (q_norm_sum <= 1e-12) {
                point_mass = true;
            } else {
                double inv_q = 1.0 / q_norm_sum;
                for (size_t j = 0; j < q_act_ids_.size(); ++j) {
                    if (q_act_ids_[j] == x) {
                        bool is_ex = false;
                        for (uint32_t e = 0; e < n_excl; ++e) {
                            if (excl[e] == x) { is_ex = true; break; }
                        }
                        if (!is_ex) q_x = static_cast<float>(static_cast<double>(q_act_p_[j]) * inv_q);
                        break;
                    }
                }
            }
        }
        if (point_mass) q_x = 1.0f;

        // Lookup p_rem(x)
        float p_x = 0.0f;
        for (size_t i = 0; i < p_ids.size(); ++i) {
            if (p_ids[i] == x) { p_x = p_rem_[i]; break; }
        }

        // Exact Leviathan / SpecInfer accept rule: min(1, p_rem(x) / q_r(x))
        if (p_x > 0.0f && q_x > 0.0f) {
            if (p_x >= q_x || rng.next_f32() < (p_x / q_x)) {
                return static_cast<int32_t>(child_nodes[ci]);
            }
        }

        // Rejected sibling: exact residual p_next = norm(max(0, p_rem - q_r))
        double sum_res = 0.0;
        double inv_q = point_mass ? 1.0 : (1.0 / q_norm_sum);
        for (size_t i = 0; i < p_ids.size(); ++i) {
            uint32_t tid = p_ids[i];
            float qv = 0.0f;
            if (point_mass) {
                if (tid == x) qv = 1.0f;
            } else {
                bool is_ex = false;
                for (uint32_t e = 0; e < n_excl; ++e) {
                    if (excl[e] == tid) { is_ex = true; break; }
                }
                if (!is_ex) {
                    for (size_t j = 0; j < q_act_ids_.size(); ++j) {
                        if (q_act_ids_[j] == tid) {
                            qv = static_cast<float>(static_cast<double>(q_act_p_[j]) * inv_q);
                            break;
                        }
                    }
                }
            }
            float d = p_rem_[i] - qv;
            if (d > 0.0f) {
                res_p_[i] = d;
                sum_res += static_cast<double>(d);
            } else {
                res_p_[i] = 0.0f;
            }
        }

        if (sum_res <= 1e-12) {
            out_residual_tok = sample_sparse(p_ids, p_rem_, rng);
            return -1;
        }
        float inv_r = static_cast<float>(1.0 / sum_res);
        for (size_t i = 0; i < p_ids.size(); ++i) {
            p_rem_[i] = res_p_[i] * inv_r;
        }
        if (n_excl < 16u) excl[n_excl++] = x;
    }

    out_residual_tok = sample_sparse(p_ids, p_rem_, rng);
    return -1;
}

} // namespace hn
