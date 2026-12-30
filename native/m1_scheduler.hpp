#pragma once
#include <stdint.h>
#include <vector>

namespace hn {

// Apple M1 (7-core GPU, 8 GB Unified RAM) empirically calibrated speculative controller.
// Key engineering properties:
//   1. Thermal-invariant ratio RLS fitted to M1's exact verify curve (T1~118ms, R(8)~2.28x, R(16)~2.60x)
//   2. Domain/Language-Aware Zero-Waste Auto-Gating:
//      - Keeps EAGLE-3 active on high-yield regimes (Code/Math/English/JSON -> 5..7 tok/step -> 12-20+ tok/s)
//      - Puts EAGLE-3 into 0ms Sleep Mode within 3 steps on low-yield regimes (e.g., PT prose -> 1.5 tok/step)
//        so M=1 + 0.015ms Suffix runs at peak speed (~8.4-15 tok/s instead of 4.7 tok/s!)
//      - Instant wake-up on structural tokens (code fences, brackets, math, indentation) or periodic probe
//   3. Memory-pressure adaptive k_max capping to prevent 8 GB IOGPU stalls.
class M1SpecScheduler {
public:
    static constexpr uint32_t MAX_K = 16;
    static constexpr uint32_t NUM_MODES = 3; // 0=lossless, 1=balanced, 2=ultra

    M1SpecScheduler();

    // Select active speed mode (0=lossless, 1=balanced, 2=ultra) so per-mode T1 & RLS curves never cross-contaminate!
    void set_speed_mode(int32_t speed_mode);
    // Inform scheduler of exact MoE-Spec unique-expert caps & M=1 K so verify ratio priors match real hardware!
    void set_mode_budget(int32_t speed_mode, uint32_t b_small, uint32_t b_large, uint32_t b_burst, double t1_prior_ms);

    void reset_turn(float temperature);

    // Expected unique experts out of 128 (top-8 per token) for M tokens
    static double expected_unique_experts(uint32_t m, double rho = 0.50);

    double predict_verify_ratio(uint32_t m, uint32_t ctx_len) const;
    double predict_verify_ms(uint32_t m, uint32_t ctx_len) const;
    double draft_step_cost_ms(uint32_t width = 1) const;

    // Fill arrays of size m_slots (<= 16) for fv51_eagle3_draft_tree / fv51_eagle3_draft_tree16
    void fill_tree_priors(uint32_t m_slots, uint32_t ctx_len,
                          float* t_ver_ms, float* cal_a, float* cal_b) const;

    // Observe real GPU + wall latencies (keeps per-mode ratio RLS + thermal T1 tracker + wall baseline accurate)
    void observe_latency(uint32_t m, uint32_t ctx_len, double verify_ms,
                         double draft_ms, double u_actual = -1.0, double wall_ms = -1.0);

    // Observe logit top1-top2 margin from target step/verify (zero-cost certainty signal!)
    void observe_margin(float margin);

    // Observe acceptance outcomes for Platt calibration + domain zero-waste auto-gating
    void observe_eagle3_outcome(const float* raw_confs, uint32_t n_confs,
                                uint32_t n_accepted_draft, double total_step_ms);
    void observe_tree_outcome(const uint32_t* depths, const float* raw_confs,
                              const uint8_t* hits, uint32_t n_obs,
                              uint32_t n_accepted_draft, double total_step_ms);
    // Called when EAGLE-3's internal EV gate skips verify (out_m < 2): NEVER poisons Platt calibration!
    void observe_eagle3_skip(float step0_conf, double draft_ms);
    void observe_suffix_outcome(const float* raw_confs, uint32_t n_confs,
                                uint32_t n_accepted_draft);

    // Select optimal suffix prefix length K* (0 = reject suffix verify)
    uint32_t select_suffix_k(const std::vector<float>& raw_confs, uint32_t ctx_len,
                             uint32_t k_cap, double& out_expected_tps) const;

    // Zero-waste EAGLE-3 gating API (margin + non-Tier-1 language + gain aware!)
    bool should_try_eagle3(int32_t mem_pressure_level, float non_t1_ratio = 0.0f) const;
    void notify_m1_step_token(uint32_t emitted_tok, bool is_structural_trigger);

    double t1_ema_ms() const { return mode_[active_mode_].t1_ema; }
    double t_draft_ema_ms() const { return t_draft_ema_; }
    bool   eagle3_sleeping() const { return eagle3_sleeping_; }
    double gain_ema() const { return eagle3_gain_ema_; }
    double margin_ema() const { return margin_ema_; }
    uint32_t high_margin_streak() const { return high_margin_streak_; }
    double min_steady_gain() const { return 1.02; }
    double min_steady_k1() const { return 1.05; }

private:
    struct ModeState {
        double   w_ratio[4];
        double   P_ratio[4][4];
        double   t1_ema;
        double   t1_wall_ema;
        double   b_small = 128.0;
        double   b_large = 128.0;
        double   b_burst = 128.0;
        uint32_t n_lat_obs = 0;
        uint32_t n_t1_obs  = 0;
    };

    double calibrate_prob(float p, uint32_t depth_idx, bool is_suffix) const;
    void   ratio_features(uint32_t m, uint32_t ctx_len, double u_actual, double out[4]) const;
    void   update_eagle3_gating(uint32_t n_accepted_draft, double total_step_ms);

    // Per-mode thermal-invariant ratio RLS state (0=lossless, 1=balanced, 2=ultra)
    ModeState mode_[NUM_MODES];
    uint32_t  active_mode_ = 2;
    double    t_draft_ema_ = 4.5;

    // Platt calibration arrays
    double cal_a_neural_[MAX_K];
    double cal_b_neural_[MAX_K];
    double cal_a_suffix_[MAX_K];
    double cal_b_suffix_[MAX_K];

    // Zero-waste domain-aware + margin-aware EAGLE-3 gating state
    bool     eagle3_sleeping_ = false;
    double   eagle3_gain_ema_ = 1.20;
    uint32_t low_gain_streak_ = 0;
    uint32_t skip_streak_ = 0;
    uint32_t e3_verified_steps_ = 0;
    uint32_t sleep_tokens_since_probe_ = 0;
    uint32_t probe_interval_ = 24;
    double   margin_ema_ = 3.5;
    uint32_t high_margin_streak_ = 0;
};

} // namespace hn
