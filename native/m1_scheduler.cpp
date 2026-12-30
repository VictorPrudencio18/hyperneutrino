#include "m1_scheduler.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace hn {

M1SpecScheduler::M1SpecScheduler() {
    auto init_mode = [](ModeState& st, double t1_init, double w0, double w1, double w3) {
        st.w_ratio[0] = w0;     // per extra unique expert above 8
        st.w_ratio[1] = w1;     // per extra token above 1
        st.w_ratio[2] = -0.002; // ctx_k term
        st.w_ratio[3] = w3;     // M > 4 Metal 4 MPP m8 knee discount!
        std::memset(st.P_ratio, 0, sizeof(st.P_ratio));
        st.P_ratio[0][0] = 0.015;
        st.P_ratio[1][1] = 0.008;
        st.P_ratio[2][2] = 0.003;
        st.P_ratio[3][3] = 0.030;
        st.t1_ema = t1_init;
        st.t1_wall_ema = t1_init + 3.0;
        st.n_lat_obs = 0;
        st.n_t1_obs = 0;
    };

    // Per-mode empirically calibrated Apple M1 7-core GPU priors (Super Engine v3.4 Dual-Gear 48L):
    //   0 = lossless: 48L exact top-8 + O_K128: M=1 64.0ms, M=4 178ms, M=8 266ms, M=16 439ms
    //   1 = balanced: 48L Dual-Gear (Prec:Exact-K8 / Cruise:K6 B=13/16/32)
    //   2 = ultra:    48L Dual-Gear (Prec:Exact-K8 / Turbo:K4 M1 ~47ms, B=9/11/22 Verify)
    init_mode(mode_[0], 64.0, 0.145, 0.115, -0.350);
    init_mode(mode_[1], 55.0, 0.115, 0.092, -0.320);
    init_mode(mode_[2], 46.5, 0.105, 0.080, -0.300);
    mode_[0].b_small = 128.0; mode_[0].b_large = 128.0; mode_[0].b_burst = 128.0;
    mode_[1].b_small = 15.0;  mode_[1].b_large = 18.0;  mode_[1].b_burst = 36.0;
    mode_[2].b_small = 9.0;   mode_[2].b_large = 11.0;  mode_[2].b_burst = 22.0;

    active_mode_ = 2;
    t_draft_ema_ = 3.50; // Measured M1 EAGLE-3 1-step draft cost with E3_FUSED_MLP=0, E3_1TG=0

    reset_turn(0.0f);
}

void M1SpecScheduler::set_speed_mode(int32_t speed_mode) {
    if (speed_mode <= 0) active_mode_ = 0;
    else if (speed_mode == 1) active_mode_ = 1;
    else active_mode_ = 2;
}

void M1SpecScheduler::set_mode_budget(int32_t speed_mode, uint32_t b_small, uint32_t b_large,
                                      uint32_t b_burst, double t1_prior_ms) {
    uint32_t idx = (speed_mode <= 0) ? 0u : ((speed_mode == 1) ? 1u : 2u);
    mode_[idx].b_small = static_cast<double>(std::max(4u, b_small));
    mode_[idx].b_large = static_cast<double>(std::max(4u, b_large));
    mode_[idx].b_burst = static_cast<double>(std::max(4u, b_burst));
    if (mode_[idx].n_t1_obs == 0 && t1_prior_ms > 15.0) {
        mode_[idx].t1_ema = t1_prior_ms;
        mode_[idx].t1_wall_ema = t1_prior_ms + 2.5;
    }
}

void M1SpecScheduler::reset_turn(float temperature) {
    for (uint32_t i = 0; i < MAX_K; ++i) {
        cal_a_neural_[i] = 1.0;
        cal_b_neural_[i] = (temperature > 0.25f) ? -0.10 : 0.0;
        cal_a_suffix_[i] = 1.0;
        cal_b_suffix_[i] = 0.0;
    }
    eagle3_sleeping_ = false;
    eagle3_gain_ema_ = 1.15;
    low_gain_streak_ = 0;
    skip_streak_ = 0;
    e3_verified_steps_ = 0;
    sleep_tokens_since_probe_ = 0;
    probe_interval_ = 3;
    margin_ema_ = 3.5;
    high_margin_streak_ = 0;
}

double M1SpecScheduler::expected_unique_experts(uint32_t m, double rho) {
    if (m <= 1) return 8.0;
    // Empirically fitted to Neutrino-2 1-CB verify on Apple M1 (M=2->11.1, M=4->17.6, M=8->23.0, M=12->27.0, M=16->29.2)
    double m_eff = 1.0 + rho * std::pow(static_cast<double>(m - 1), 0.72);
    return 128.0 * (1.0 - std::pow(120.0 / 128.0, m_eff));
}

void M1SpecScheduler::ratio_features(uint32_t m, uint32_t ctx_len, double u_actual, double out[4]) const {
    if (m <= 1) {
        out[0] = out[1] = out[2] = out[3] = 0.0;
        return;
    }
    double u = (u_actual > 0.0) ? u_actual : expected_unique_experts(m);
    // In MoE-Spec v3 modes (balanced/ultra), active unique experts are capped at the EXACT configured B(M)!
    const ModeState& st = mode_[active_mode_];
    if (u_actual <= 0.0 && active_mode_ >= 1u) {
        double b_cap = (m <= 8u) ? st.b_small : ((m <= 16u) ? st.b_large : st.b_burst);
        if (u > b_cap) u = b_cap;
    }
    out[0] = std::max(0.0, u - 8.0);
    out[1] = static_cast<double>(m - 1);
    out[2] = static_cast<double>(ctx_len) / 1024.0;
    out[3] = (m > 4) ? 1.0 : 0.0;
}

double M1SpecScheduler::predict_verify_ratio(uint32_t m, uint32_t ctx_len) const {
    if (m <= 1) return 1.0;
    const ModeState& st = mode_[active_mode_];
    double x[4];
    ratio_features(m, ctx_len, -1.0, x);
    double dot = st.w_ratio[0]*x[0] + st.w_ratio[1]*x[1] + st.w_ratio[2]*x[2] + st.w_ratio[3]*x[3];
    return std::max(1.08, 1.0 + dot);
}

double M1SpecScheduler::predict_verify_ms(uint32_t m, uint32_t ctx_len) const {
    return mode_[active_mode_].t1_ema * predict_verify_ratio(m, ctx_len);
}

double M1SpecScheduler::draft_step_cost_ms(uint32_t width) const {
    // Measured on Apple M1 (task-94): W=1 ~ 5.1 ms, W=2 ~ 5.1 ms (branch width=2 is nearly free!)
    double mult = (width <= 1) ? 1.0 : (1.0 + 0.08 * static_cast<double>(width - 1));
    return t_draft_ema_ * mult;
}

void M1SpecScheduler::fill_tree_priors(uint32_t m_slots, uint32_t ctx_len,
                                       float* t_ver_ms, float* cal_a, float* cal_b) const {
    uint32_t n = std::min(m_slots, MAX_K);
    for (uint32_t i = 0; i < n; ++i) {
        t_ver_ms[i] = static_cast<float>(predict_verify_ms(i + 1, ctx_len));
        cal_a[i] = static_cast<float>(cal_a_neural_[i]);
        cal_b[i] = static_cast<float>(cal_b_neural_[i]);
    }
}

void M1SpecScheduler::observe_latency(uint32_t m, uint32_t ctx_len, double verify_ms,
                                      double draft_ms, double u_actual, double wall_ms) {
    ModeState& st = mode_[active_mode_];
    double vm = std::max(5.0, verify_ms);
    double wm = (wall_ms > 5.0) ? wall_ms : (vm + 2.5);
    if (m <= 1) {
        // Clamp extreme OS sleep/wake page-in outliers without artificially inflating fast 36L/ultra timings!
        double vm_clamped = std::clamp(vm, 15.0, 220.0);
        double wm_clamped = std::clamp(wm, 15.0, 240.0);
        double alpha = (st.n_t1_obs < 3) ? 0.45 : 0.25;
        st.t1_ema = (st.n_t1_obs == 0) ? vm_clamped : ((1.0 - alpha) * st.t1_ema + alpha * vm_clamped);
        st.t1_wall_ema = (st.n_t1_obs == 0) ? wm_clamped : ((1.0 - alpha) * st.t1_wall_ema + alpha * wm_clamped);
        st.n_t1_obs++;
    } else {
        double pred_r = predict_verify_ratio(m, ctx_len);
        double implied_t1 = std::clamp(vm / pred_r, 18.0, 160.0);
        double implied_wall = std::clamp(wm / pred_r, 18.0, 175.0);
        if (st.n_lat_obs == 0 && st.n_t1_obs == 0) {
            st.t1_ema = implied_t1;
            st.t1_wall_ema = implied_wall;
        } else if (st.n_t1_obs == 0) {
            st.t1_ema = 0.85 * st.t1_ema + 0.15 * implied_t1;
            st.t1_wall_ema = 0.85 * st.t1_wall_ema + 0.15 * implied_wall;
        } else {
            // Bounded thermal-drift tracking ONLY within +/-12% of grounded t1_ema so verify ratio mismatch
            // NEVER causes runaway t1_ema inflation (e.g. 56ms -> 80ms)!
            double lo = st.t1_ema * 0.88;
            double hi = st.t1_ema * 1.12;
            st.t1_ema = 0.985 * st.t1_ema + 0.015 * std::clamp(implied_t1, lo, hi);
            double wlo = st.t1_wall_ema * 0.88;
            double whi = st.t1_wall_ema * 1.12;
            st.t1_wall_ema = 0.985 * st.t1_wall_ema + 0.015 * std::clamp(implied_wall, wlo, whi);
        }

        // Update 4-feature ratio RLS when grounded
        if (st.n_t1_obs >= 1 || st.n_lat_obs >= 2) {
            double x[4];
            ratio_features(m, ctx_len, u_actual, x);
            double obs_excess = std::max(0.08, (vm / std::max(st.t1_ema, 15.0)) - 1.0);
            double lam = 0.96;
            double Px[4] = {0, 0, 0, 0};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    Px[i] += st.P_ratio[i][j] * x[j];
            double denom = lam;
            for (int i = 0; i < 4; ++i) denom += x[i] * Px[i];
            double K[4];
            for (int i = 0; i < 4; ++i) K[i] = Px[i] / denom;
            double pred_ex = 0.0;
            for (int i = 0; i < 4; ++i) pred_ex += x[i] * st.w_ratio[i];
            double err = obs_excess - pred_ex;
            for (int i = 0; i < 4; ++i) st.w_ratio[i] += K[i] * err;

            // Physical Apple M1 bounds
            st.w_ratio[0] = std::clamp(st.w_ratio[0], 0.030, 0.300);
            st.w_ratio[1] = std::clamp(st.w_ratio[1], 0.015, 0.250);
            st.w_ratio[2] = std::clamp(st.w_ratio[2], -0.015, 0.015);
            st.w_ratio[3] = std::clamp(st.w_ratio[3], -0.650, 0.250);

            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    st.P_ratio[i][j] = (st.P_ratio[i][j] - K[i] * Px[j]) / lam;
            // Bound covariance diagonal and preserve symmetry to prevent long-session RLS windup!
            for (int i = 0; i < 4; ++i) {
                st.P_ratio[i][i] = std::clamp(st.P_ratio[i][i], 1e-5, 0.25);
                for (int j = i + 1; j < 4; ++j) {
                    double sym = std::clamp(0.5 * (st.P_ratio[i][j] + st.P_ratio[j][i]), -0.25, 0.25);
                    st.P_ratio[i][j] = sym;
                    st.P_ratio[j][i] = sym;
                }
            }
        }
    }

    if (draft_ms > 0.2 && draft_ms < 250.0) {
        double alpha = (st.n_lat_obs < 8) ? 0.25 : 0.10;
        t_draft_ema_ = (1.0 - alpha) * t_draft_ema_ + alpha * draft_ms;
    }
    st.n_lat_obs++;
}

void M1SpecScheduler::observe_margin(float margin) {
    if (!std::isfinite(margin) || margin < 0.0f) return;
    double m_cap = std::min(static_cast<double>(margin), 8.0);
    margin_ema_ = 0.75 * margin_ema_ + 0.25 * m_cap;
    high_margin_streak_ = (margin >= 5.0f) ? (high_margin_streak_ + 1u) : 0u;
}

double M1SpecScheduler::calibrate_prob(float p, uint32_t depth_idx, bool is_suffix) const {
    uint32_t idx = std::min(depth_idx, MAX_K - 1);
    double pc = std::clamp(static_cast<double>(p), 1e-5, 1.0 - 1e-5);
    double logit = std::log(pc / (1.0 - pc));
    double a = is_suffix ? cal_a_suffix_[idx] : cal_a_neural_[idx];
    double b = is_suffix ? cal_b_suffix_[idx] : cal_b_neural_[idx];
    double z = std::clamp(a * logit + b, -20.0, 20.0);
    return 1.0 / (1.0 + std::exp(-z));
}

void M1SpecScheduler::update_eagle3_gating(uint32_t n_accepted_draft, double total_step_ms) {
    if (total_step_ms <= 5.0) return;
    e3_verified_steps_++;
    skip_streak_ = 0;
    double emitted = static_cast<double>(n_accepted_draft + 1);
    double step_tps = (emitted * 1000.0) / total_step_ms;
    // Wall-vs-wall comparison eliminates systematic GPU-vs-wall bias against EAGLE-3!
    double base_tps = 1000.0 / std::max(mode_[active_mode_].t1_wall_ema, 15.0);
    double gain = step_tps / std::max(base_tps, 1.0);
    eagle3_gain_ema_ = 0.65 * eagle3_gain_ema_ + 0.35 * gain;

    if (gain < 0.94 && n_accepted_draft < 2u) {
        low_gain_streak_++;
    } else {
        low_gain_streak_ = 0;
        eagle3_sleeping_ = false;
        probe_interval_ = 3;
    }

    // Tight neural backoff in Tier-1 regimes (2..8 M=1 tokens, never 24..72!):
    // Non-Tier-1 prose (e.g. Portuguese) is already skipped at 0ms by non_t1_ratio > 0.42!
    if (low_gain_streak_ >= 2 || (e3_verified_steps_ >= 3 && low_gain_streak_ >= 1 && eagle3_gain_ema_ < 0.72 && margin_ema_ < 2.8)) {
        eagle3_sleeping_ = true;
        sleep_tokens_since_probe_ = 0;
        uint32_t cap_int = (margin_ema_ < 2.4) ? 8u : 4u;
        probe_interval_ = std::min(cap_int, std::max(2u, probe_interval_ * 2u));
    } else if (eagle3_sleeping_) {
        sleep_tokens_since_probe_ = 0;
    }
}

void M1SpecScheduler::observe_eagle3_skip(float step0_conf, double draft_ms) {
    // Unverified EV-gate skip: NEVER touch Platt cal_a/cal_b!
    if (draft_ms > 0.2 && draft_ms < 250.0) {
        t_draft_ema_ = 0.90 * t_draft_ema_ + 0.10 * draft_ms;
    }
    skip_streak_++;
    if (eagle3_sleeping_) {
        sleep_tokens_since_probe_ = 0;
        uint32_t cap_int = (margin_ema_ < 2.4) ? 10u : 5u;
        probe_interval_ = std::min(cap_int, probe_interval_ + 2u);
        return;
    }
    // Brief neural backoff (2..4 M=1 tokens) when repeated EV-gate skips occur in low-certainty spans
    if ((skip_streak_ >= 2 && margin_ema_ < 2.6) ||
        (skip_streak_ >= 2 && step0_conf < 0.40f && margin_ema_ < 3.0)) {
        eagle3_sleeping_ = true;
        sleep_tokens_since_probe_ = 0;
        probe_interval_ = 3u;
    }
}

void M1SpecScheduler::observe_eagle3_outcome(const float* raw_confs, uint32_t n_confs,
                                             uint32_t n_accepted_draft, double total_step_ms) {
    const double lr = 0.04;
    uint32_t n_obs = std::min(n_confs, n_accepted_draft + 1);
    for (uint32_t i = 0; i < n_obs && i < MAX_K; ++i) {
        double y = (i < n_accepted_draft) ? 1.0 : 0.0;
        double pc = std::clamp(static_cast<double>(raw_confs[i]), 1e-5, 1.0 - 1e-5);
        double logit = std::log(pc / (1.0 - pc));
        double z = std::clamp(cal_a_neural_[i] * logit + cal_b_neural_[i], -20.0, 20.0);
        double pred = 1.0 / (1.0 + std::exp(-z));
        double grad = pred - y;
        cal_a_neural_[i] = std::clamp(cal_a_neural_[i] - lr * (grad * logit + 0.05 * (cal_a_neural_[i] - 1.0)), 0.35, 2.5);
        cal_b_neural_[i] = std::clamp(cal_b_neural_[i] - lr * (grad + 0.05 * cal_b_neural_[i]), -2.5, 2.5);
    }
    update_eagle3_gating(n_accepted_draft, total_step_ms);
}

void M1SpecScheduler::observe_tree_outcome(const uint32_t* depths, const float* raw_confs,
                                           const uint8_t* hits, uint32_t n_obs,
                                           uint32_t n_accepted_draft, double total_step_ms) {
    const double lr = 0.04;
    for (uint32_t i = 0; i < n_obs; ++i) {
        uint32_t d = std::min(depths[i], MAX_K - 1);
        double y = hits[i] ? 1.0 : 0.0;
        double pc = std::clamp(static_cast<double>(raw_confs[i]), 1e-5, 1.0 - 1e-5);
        double logit = std::log(pc / (1.0 - pc));
        double z = std::clamp(cal_a_neural_[d] * logit + cal_b_neural_[d], -20.0, 20.0);
        double pred = 1.0 / (1.0 + std::exp(-z));
        double grad = pred - y;
        cal_a_neural_[d] = std::clamp(cal_a_neural_[d] - lr * (grad * logit + 0.05 * (cal_a_neural_[d] - 1.0)), 0.35, 2.5);
        cal_b_neural_[d] = std::clamp(cal_b_neural_[d] - lr * (grad + 0.05 * cal_b_neural_[d]), -2.5, 2.5);
    }
    update_eagle3_gating(n_accepted_draft, total_step_ms);
}

void M1SpecScheduler::observe_suffix_outcome(const float* raw_confs, uint32_t n_confs,
                                             uint32_t n_accepted_draft) {
    const double lr = 0.04;
    uint32_t n_obs = std::min(n_confs, n_accepted_draft + 1);
    for (uint32_t i = 0; i < n_obs && i < MAX_K; ++i) {
        double y = (i < n_accepted_draft) ? 1.0 : 0.0;
        double pc = std::clamp(static_cast<double>(raw_confs[i]), 1e-5, 1.0 - 1e-5);
        double logit = std::log(pc / (1.0 - pc));
        double z = std::clamp(cal_a_suffix_[i] * logit + cal_b_suffix_[i], -20.0, 20.0);
        double pred = 1.0 / (1.0 + std::exp(-z));
        double grad = pred - y;
        cal_a_suffix_[i] = std::clamp(cal_a_suffix_[i] - lr * (grad * logit + 0.05 * (cal_a_suffix_[i] - 1.0)), 0.35, 2.5);
        cal_b_suffix_[i] = std::clamp(cal_b_suffix_[i] - lr * (grad + 0.05 * cal_b_suffix_[i]), -2.5, 2.5);
    }
}

uint32_t M1SpecScheduler::select_suffix_k(const std::vector<float>& raw_confs, uint32_t ctx_len,
                                          uint32_t k_cap, double& out_expected_tps) const {
    double base_tps = 1000.0 / std::max(mode_[active_mode_].t1_ema, 15.0);
    out_expected_tps = base_tps;
    if (raw_confs.empty() || k_cap == 0) return 0;

    uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(raw_confs.size()), std::min(k_cap, 15u));
    double best_tps = base_tps;
    uint32_t best_k = 0;
    double prod_p = 1.0;
    double e_toks = 1.0; // bonus token is always emitted

    for (uint32_t k = 1; k <= n; ++k) {
        double p = calibrate_prob(raw_confs[k - 1], k - 1, true);
        prod_p *= p;
        e_toks += prod_p;
        double t_ms = predict_verify_ms(k + 1, ctx_len) + 0.02; // 0.02ms CPU suffix cost!
        double tps = (e_toks * 1000.0) / t_ms;
        double req_gain = (k == 1) ? min_steady_k1() : min_steady_gain();
        if (tps > best_tps && tps >= base_tps * req_gain) {
            best_tps = tps;
            best_k = k;
        }
    }
    out_expected_tps = best_tps;
    return best_k;
}

bool M1SpecScheduler::should_try_eagle3(int32_t mem_pressure_level, float non_t1_ratio) const {
    if (mem_pressure_level >= 2) return false; // Critical RAM pressure -> protect stability
    // Mode-aware non-Tier-1 zero-waste cutoff:
    // - In lossless (M=1 ~65ms), W=2 branching wins on PT-BR up to ~55% non-T1 (+15% tok/s!).
    // - In balanced (M=1 ~55ms), skip above 28% non-T1.
    // - In ultra (M=1 ~47ms = 21 tok/s!), skip above 20% non-T1 so PT-BR runs at full ~20 tok/s without wasted verifies!
    float non_t1_cut = (active_mode_ == 0u) ? 0.55f : ((active_mode_ == 1u) ? 0.28f : 0.20f);
    if (non_t1_ratio > non_t1_cut) return false;
    if (!eagle3_sleeping_) return true;
    // Fast neural wake: probe after tight backoff interval OR immediately when certainty spikes!
    if (sleep_tokens_since_probe_ >= probe_interval_) return true;
    if (sleep_tokens_since_probe_ >= 2u &&
        ((high_margin_streak_ >= 2u && margin_ema_ >= 3.2) || margin_ema_ >= 3.6)) {
        return true;
    }
    return false;
}

void M1SpecScheduler::notify_m1_step_token(uint32_t /*emitted_tok*/, bool is_structural_trigger) {
    if (!eagle3_sleeping_) return;
    sleep_tokens_since_probe_++;
    if (is_structural_trigger && sleep_tokens_since_probe_ >= 2 && margin_ema_ >= 2.5) {
        // Wake up immediately when transitioning into a confident code / JSON / math block!
        eagle3_sleeping_ = false;
        low_gain_streak_ = 0;
        skip_streak_ = 0;
        eagle3_gain_ema_ = 1.10;
        sleep_tokens_since_probe_ = 0;
    }
}

} // namespace hn
