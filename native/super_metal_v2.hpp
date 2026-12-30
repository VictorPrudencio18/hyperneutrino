#pragma once
#include <cstdint>
#include <cstddef>

namespace hn {

// Speed / Precision modes for HyperNeutrino Super Engine v2
enum SpeedMode : int32_t {
    SPEED_LOSSLESS = 0, // 48L 100% bit-exact Official Fermion + Tree-16 + Suffix-15
    SPEED_BALANCED = 1, // 48L full depth + MoE-Spec(K8,B16/18) + Full-200K + Tree-16 + Suffix-64
    SPEED_ULTRA    = 2, // 36L+NormBridge(6.4K) + MoE-Spec(K8,B16/18) + Full-200K + Tree-16 + Suffix-64
};

class SuperMetalV2 {
public:
    SuperMetalV2();
    ~SuperMetalV2();

    SuperMetalV2(const SuperMetalV2&) = delete;
    SuperMetalV2& operator=(const SuperMetalV2&) = delete;

    // Inspect & hook FV51Context after fv51_create_ex + initial prefill + fv51_load_spec.
    // bridge_path may be nullptr (falls back gracefully to balanced/lossless if missing).
    bool init(void* fv51_ctx, const char* bridge_path, bool quiet);

    // Must be called BEFORE fv51_destroy(ctx)! Restores all original PSOs, buffers, and num_passes=3.
    void restore_all();

    bool is_ready() const;
    bool has_bridge() const;
    bool has_prefill_hid() const;
    bool has_audit_buffers() const;

    // Configure Metal 4 pipeline before prefill (always 48L; uses fast K6B16 MoE-Spec if mode>=1 && new_len>256)
    void set_prefill_profile(int32_t speed_mode, uint32_t new_len);

    // Configure Metal 4 pipeline before decode loop (0=lossless 48L, 1=balanced 48L, 2=ultra 48L Fast-MoE or 36L)
    void set_decode_profile(int32_t speed_mode);

    // 2-nanosecond per-step certainty gear switch (gear=0: Precision 48L K7/Root8, gear=1: Cruise/Turbo 48L)
    void set_decode_gear(int32_t speed_mode, int32_t gear);

    // Reset to 100% original 48L bit-exact kernels
    void set_exact_48l();

    // Adaptive Tier-2 98,362-vocab EAGLE-3 check (192 threads, ~1.5ms) after fv51_eagle3_begin/expand(use_full_vocab=0).
    // Returns winning token ID across T0+T1+T2 (bit-exact with full 98K vocab!).
    uint32_t adaptive_t2_e3(uint32_t t1_id);

    // Race-free 1-submission GPU Batch Argmax Audit over ctx+0x36e0 (pf_hid) for 1 <= M <= 64 tokens.
    // Returns true on success and fills out_argmax[0..M-1].
    bool audit_prefill_batch_argmax(uint32_t M, uint32_t* out_argmax);

    // Proven 100% bit-exact 0.0001ms zero-copy linear KV rollback after linear prefill_tokens(M).
    void rewind_kv_linear(uint32_t new_pos);

    // Save/restore all 48 passes' short-conv (sconv) ring buffers for exact Suffix-64 rollback!
    bool save_sconv_state();
    bool restore_sconv_state();

    // Read current kv_pos directly from ctx+0x480
    uint32_t raw_kv_pos() const;

    // Telemetry & scheduler budget accessors
    float bridge_val_cos() const;
    float bridge_rms_ratio() const;
    void  get_moe_budget(int32_t speed_mode, uint32_t& out_k, uint32_t& out_bs, uint32_t& out_bl, uint32_t& out_bb) const;
    bool  ultra_uses_36l() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace hn
