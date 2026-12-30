#pragma once
#include <stdint.h>
#include <stddef.h>
#include <vector>

namespace hn {

struct Xoshiro256 {
    uint64_t s[4];
    explicit Xoshiro256(uint64_t seed = 0);
    void seed(uint64_t seed_val);
    uint64_t next_u64();
    float next_f32(); // [0, 1)
};

// ARM64 NEON accelerated 200,058-vocab sampler + lossless speculative verifier
class NeonSampler {
public:
    static constexpr uint32_t VOCAB = 200058;

    NeonSampler();

    // Apply CTRL repetition penalty in-place (deduplicated over last window tokens)
    void apply_rep_penalty(float* logits, const uint32_t* history, uint32_t hist_len,
                           uint32_t window, float penalty);

    // Fast NEON argmax over VOCAB floats
    uint32_t argmax_neon(const float* logits, uint32_t n = VOCAB) const;

    // Sample single token with temperature + top_p (+ optional rep penalty)
    // If temperature <= 1e-5f, runs exact greedy argmax.
    uint32_t sample(float* logits, float temperature, float top_p,
                    const uint32_t* history, uint32_t hist_len,
                    uint32_t rep_window, float rep_penalty,
                    Xoshiro256& rng);

    // Build exact top-p normalized sparse probability distribution (candidates within max-18.0)
    // Stores sorted (token_id, prob) pairs in out_ids / out_probs; returns count.
    uint32_t compute_target_probs(const float* logits, float temperature, float top_p,
                                  const uint32_t* history, uint32_t hist_len,
                                  uint32_t rep_window, float rep_penalty,
                                  std::vector<uint32_t>& out_ids,
                                  std::vector<float>& out_probs);

    // Exact lossless rejection sampling step (single child):
    // Given target distribution P (p_ids, p_probs) and draft distribution Q (q_ids, q_probs, q_len),
    // and drafted token x:
    // Returns true if x is accepted; if rejected, sets residual_tok sampled from norm(max(0, P - Q)).
    bool lossless_reject_step(
        uint32_t draft_tok,
        const std::vector<uint32_t>& p_ids,
        const std::vector<float>& p_probs,
        const uint32_t* q_ids,
        const float* q_probs,
        uint32_t q_len,
        Xoshiro256& rng,
        uint32_t& out_residual_tok
    );

    // Exact sequential multi-child without-replacement Leviathan/SpecInfer tree node verifier:
    // Verifies all sibling children `child_nodes[0..n_children-1]` (with drafted tokens `child_toks`)
    // against target distribution P (p_ids, p_probs) and parent shortlist base Q (q_ids, q_probs, q_len).
    // Returns accepted child node index (>= 0), or -1 if all children rejected (sets out_residual_tok).
    int32_t lossless_tree_verify_node(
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
    );

private:
    struct Cand {
        float val;
        uint32_t id;
    };
    std::vector<Cand> cands_;
    std::vector<uint32_t> seen_stamp_;
    uint32_t cur_stamp_ = 1;

    // Reusable zero-allocation scratch buffers
    std::vector<float>    tmp_p_;
    std::vector<float>    p_rem_;
    std::vector<float>    res_p_;
    std::vector<uint32_t> samp_ids_;
    std::vector<float>    samp_probs_;
    std::vector<uint32_t> q_act_ids_;
    std::vector<float>    q_act_p_;
};

} // namespace hn
