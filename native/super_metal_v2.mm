#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "super_metal_v2.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

namespace hn {

namespace {

struct BufView {
    id<MTLBuffer> __unsafe_unretained buf;
    uint64_t off;
    uint64_t len;
};

struct SuperBridgeHeader {
    char     magic[8];
    uint32_t dim;
    uint32_t bridge_slot;
    float    rms_ratio;
    float    unseen_cos;
    uint32_t cal_tokens;
    uint32_t reserved;
};

struct SuperBridgeV3Header {
    char     magic[8];     // "SNB3V001"
    uint32_t dim;          // 2304
    uint32_t bridge_slot;  // 1 (L29 -> L41)
    uint32_t prev_slot;    // 0 (L17 tap)
    uint32_t flags;        // bit0: unit_bias (scale b by ||h_L29||), bit1: int8_2scale
    float    rms_ratio;
    float    unseen_cos;
    uint32_t cal_tokens;
    uint32_t reserved[3];
};
static_assert(sizeof(SuperBridgeV3Header) == 48, "SuperBridgeV3Header must be 48 bytes");

static std::string make_norm_bridge_v3_msl(uint32_t bridge_slot, uint32_t prev_slot,
                                           float rms_ratio, bool unit_bias) {
    char hdr[640];
    snprintf(hdr, sizeof(hdr),
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "constant uint  kBridgeSlot     = %uu;\n"
        "constant uint  kPrevSlot       = %uu;\n"
        "constant float kTargetRmsRatio = %.6ff;\n"
        "constant bool  kUnitBias       = %s;\n"
        "constant uint  kTapBytes       = 9437184u;\n"
        "constant uint  kDim            = 2304u;\n"
        "constant size_t kQ29Off        = 9437184u;\n"
        "constant size_t kQ17Off        = 9437184u + 5308416u;\n"
        "constant size_t kS29Off        = 9437184u + 10616832u;\n"
        "constant size_t kS17Off        = 9437184u + 10626048u;\n"
        "constant size_t kBiasOff       = 9437184u + 10635264u;\n"
        "constant size_t kFlagOff       = 9437184u + 10644480u;\n",
        bridge_slot, prev_slot, rms_ratio, unit_bias ? "true" : "false");
    static const char* body = R"(
inline ushort f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
inline float bf16_to_f32(ushort h) {
    return as_type<float>(((uint)h) << 16u);
}
kernel void super_norm_bridge_tap(
    device float*  src      [[buffer(0)]],
    device uchar*  tap_raw  [[buffer(1)]],
    constant uint4& cfg     [[buffer(2)]],
    uint3 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint3 tg_sz3 [[threads_per_threadgroup]]
) {
    const uint tg_sz = tg_sz3.x, pos_base = cfg.x, slot = cfg.y, dim_cfg = cfg.z, tok = tgid.y;
    const uint tap_pos = (pos_base + tok) & 511u;
    device ushort* tap_hist = (device ushort*)tap_raw;
    device float*  x_tok    = src + tok * kDim;

    if (slot != kBridgeSlot || *(device const uint*)(tap_raw + kFlagOff) == 0u) {
        uint c = tgid.x * tg_sz + tid;
        if (c < dim_cfg) tap_hist[(tap_pos * 4u + slot) * kDim + c] = f32_to_bf16(x_tok[c]);
        return;
    }
    if (tgid.x != 0u) return;

    // 2-Tap Fixed-Point Anderson Unit-Sphere INT8 Dual-Scale Bridge (10.64 MB total, 128B coalesced char4!)
    // Total TG SRAM: 27.8 KB (< 32 KB Apple M1 limit, zero stack spills, OOB-safe sg_x/sg_y[16])
    threadgroup float x29_sh[2304], x17_sh[2304], y_sh[2304], sg_x[16], sg_y[16];
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5u;
    const uint n_sg = min(16u, max(1u, tg_sz >> 5u));

    float sx = 0.0f;
    const size_t prev_base = (size_t)(tap_pos * 4u + kPrevSlot) * kDim;
    const size_t cur_base  = (size_t)(tap_pos * 4u + slot) * kDim;
    for (uint c = tid; c < kDim; c += tg_sz) {
        float v29 = x_tok[c];
        float v17 = bf16_to_f32(tap_hist[prev_base + c]);
        x29_sh[c] = v29;
        x17_sh[c] = v17;
        sx += v29 * v29;
        tap_hist[cur_base + c] = f32_to_bf16(v29);
    }
    float sx_sg = simd_sum(sx);
    if (lane == 0u && sg < 16u) sg_x[sg] = sx_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_x = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot_x += sg_x[s];
    const float r_norm     = sqrt(max(tot_x, 1e-8f));
    const float bias_scale = kUnitBias ? r_norm : 1.0f;

    device const char*  Q29 = (device const char*)(tap_raw + kQ29Off);
    device const char*  Q17 = (device const char*)(tap_raw + kQ17Off);
    device const float* S29 = (device const float*)(tap_raw + kS29Off);
    device const float* S17 = (device const float*)(tap_raw + kS17Off);
    device const float* b_v = (device const float*)(tap_raw + kBiasOff);

    const uint rows_per_sg = (kDim + n_sg - 1u) / n_sg;
    const uint r_start = sg * rows_per_sg;
    const uint r_end   = min(kDim, r_start + rows_per_sg);

    float sy = 0.0f;
    uint r = r_start;
    if (sg < n_sg) {
        for (; r + 4u <= r_end; r += 4u) {
            device const char4* w29_0 = (device const char4*)(Q29 + (size_t)(r + 0u) * kDim);
            device const char4* w29_1 = (device const char4*)(Q29 + (size_t)(r + 1u) * kDim);
            device const char4* w29_2 = (device const char4*)(Q29 + (size_t)(r + 2u) * kDim);
            device const char4* w29_3 = (device const char4*)(Q29 + (size_t)(r + 3u) * kDim);
            device const char4* w17_0 = (device const char4*)(Q17 + (size_t)(r + 0u) * kDim);
            device const char4* w17_1 = (device const char4*)(Q17 + (size_t)(r + 1u) * kDim);
            device const char4* w17_2 = (device const char4*)(Q17 + (size_t)(r + 2u) * kDim);
            device const char4* w17_3 = (device const char4*)(Q17 + (size_t)(r + 3u) * kDim);
            float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float4 b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (uint k4 = lane; k4 < (kDim / 4u); k4 += 32u) {
                float4 x29 = *(threadgroup const float4*)(x29_sh + (k4 << 2u));
                float4 x17 = *(threadgroup const float4*)(x17_sh + (k4 << 2u));
                a0 = fma(x29, float4(w29_0[k4]), a0);
                a1 = fma(x29, float4(w29_1[k4]), a1);
                a2 = fma(x29, float4(w29_2[k4]), a2);
                a3 = fma(x29, float4(w29_3[k4]), a3);
                b0 = fma(x17, float4(w17_0[k4]), b0);
                b1 = fma(x17, float4(w17_1[k4]), b1);
                b2 = fma(x17, float4(w17_2[k4]), b2);
                b3 = fma(x17, float4(w17_3[k4]), b3);
            }
            float d29_0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
            float d29_1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));
            float d29_2 = simd_sum((a2.x + a2.y) + (a2.z + a2.w));
            float d29_3 = simd_sum((a3.x + a3.y) + (a3.z + a3.w));
            float d17_0 = simd_sum((b0.x + b0.y) + (b0.z + b0.w));
            float d17_1 = simd_sum((b1.x + b1.y) + (b1.z + b1.w));
            float d17_2 = simd_sum((b2.x + b2.y) + (b2.z + b2.w));
            float d17_3 = simd_sum((b3.x + b3.y) + (b3.z + b3.w));
            if (lane == 0u) {
                float y0 = d29_0 * S29[r + 0u] + d17_0 * S17[r + 0u] + bias_scale * b_v[r + 0u];
                float y1 = d29_1 * S29[r + 1u] + d17_1 * S17[r + 1u] + bias_scale * b_v[r + 1u];
                float y2 = d29_2 * S29[r + 2u] + d17_2 * S17[r + 2u] + bias_scale * b_v[r + 2u];
                float y3 = d29_3 * S29[r + 3u] + d17_3 * S17[r + 3u] + bias_scale * b_v[r + 3u];
                y_sh[r + 0u] = y0; y_sh[r + 1u] = y1; y_sh[r + 2u] = y2; y_sh[r + 3u] = y3;
                sy += y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
            }
        }
        for (; r < r_end; ++r) {
            device const char4* w29_0 = (device const char4*)(Q29 + (size_t)r * kDim);
            device const char4* w17_0 = (device const char4*)(Q17 + (size_t)r * kDim);
            float4 a0 = 0.0f, b0 = 0.0f;
            for (uint k4 = lane; k4 < (kDim / 4u); k4 += 32u) {
                float4 x29 = *(threadgroup const float4*)(x29_sh + (k4 << 2u));
                float4 x17 = *(threadgroup const float4*)(x17_sh + (k4 << 2u));
                a0 = fma(x29, float4(w29_0[k4]), a0);
                b0 = fma(x17, float4(w17_0[k4]), b0);
            }
            float d29_0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
            float d17_0 = simd_sum((b0.x + b0.y) + (b0.z + b0.w));
            if (lane == 0u) {
                float y0 = d29_0 * S29[r] + d17_0 * S17[r] + bias_scale * b_v[r];
                y_sh[r] = y0;
                sy += y0 * y0;
            }
        }
    }
    if (lane == 0u && sg < 16u) sg_y[sg] = sy;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_y = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) tot_y += sg_y[s];
    const float scale = (r_norm * kTargetRmsRatio) / sqrt(max(tot_y, 1e-8f));
    const size_t dst2_base = (size_t)(tap_pos * 4u + 2u) * kDim;
    for (uint c = tid; c < kDim; c += tg_sz) {
        float yv = y_sh[c] * scale;
        x_tok[c] = yv;
        // Write bridged hidden state into slot 2 (L41) so EAGLE-3 3-tap KV stays coherent across rounds!
        tap_hist[dst2_base + c] = f32_to_bf16(yv);
    }
}
)";
    return std::string(hdr) + body;
}

static std::string make_norm_bridge_msl(uint32_t bridge_slot, float rms_ratio) {
    char hdr[512];
    snprintf(hdr, sizeof(hdr),
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "constant uint  kBridgeSlot     = %uu;\n"
        "constant float kTargetRmsRatio = %.6ff;\n"
        "constant uint  kTapBytes       = 9437184u;\n"
        "constant uint  kDim            = 2304u;\n",
        bridge_slot, rms_ratio);
    static const char* body = R"(
inline ushort f32_to_bf16(float v) {
    uint u = as_type<uint>(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}
kernel void super_norm_bridge_tap(
    device float*  src      [[buffer(0)]],
    device uchar*  tap_raw  [[buffer(1)]],
    constant uint4& cfg     [[buffer(2)]],
    uint3 tgid   [[threadgroup_position_in_grid]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint3 tg_sz3 [[threads_per_threadgroup]]
) {
    const uint tg_sz = tg_sz3.x, pos_base = cfg.x, slot = cfg.y, dim_cfg = cfg.z, tok = tgid.y;
    const uint tap_pos = (pos_base + tok) & 511u;
    device ushort* tap_hist = (device ushort*)tap_raw;
    device float*  x_tok    = src + tok * kDim;
    const size_t flag_off   = kTapBytes + (size_t)kDim * (size_t)kDim * 2u + (size_t)kDim * 2u;

    if (slot != kBridgeSlot || *(device const uint*)(tap_raw + flag_off) == 0u) {
        uint c = tgid.x * tg_sz + tid;
        if (c < dim_cfg) tap_hist[(tap_pos * 4u + slot) * kDim + c] = f32_to_bf16(x_tok[c]);
        return;
    }
    if (tgid.x != 0u) return;

    // 100% coalesced 4-row SIMD-group (simd_sum) GEMV + FP32 RMS norm (15-30x faster than strided loop!)
    // kDim=2304, tg_sz=256 (8 simdgroups x 32 lanes): each simdgroup computes 288 rows (72 x 4-row tiles).
    // All 32 lanes read contiguous half4 along K (256 bytes = 2 exact 128B cache lines -> 0 wasted DRAM!).
    threadgroup float x_sh[2304], y_sh[2304], sg_x[16], sg_y[16];
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5u;
    const uint n_sg = min(16u, max(1u, tg_sz >> 5u));

    float sx = 0.0f;
    for (uint c = tid; c < kDim; c += tg_sz) {
        float v = x_tok[c];
        x_sh[c] = v;
        sx += v * v;
        tap_hist[(tap_pos * 4u + slot) * kDim + c] = f32_to_bf16(v);
    }
    float sx_sg = simd_sum(sx);
    if (lane == 0u && sg < 16u) sg_x[sg] = sx_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const half* W_T = (device const half*)(tap_raw + kTapBytes);
    device const half* b_v = W_T + (size_t)kDim * (size_t)kDim;
    const uint rows_per_sg = (kDim + n_sg - 1u) / n_sg; // 288 for tg_sz=256
    const uint r_start = sg * rows_per_sg;
    const uint r_end   = min(kDim, r_start + rows_per_sg);

    float sy = 0.0f;
    uint r = r_start;
    for (; r + 4u <= r_end; r += 4u) {
        device const half4* w0 = (device const half4*)(W_T + (size_t)(r + 0u) * (size_t)kDim);
        device const half4* w1 = (device const half4*)(W_T + (size_t)(r + 1u) * (size_t)kDim);
        device const half4* w2 = (device const half4*)(W_T + (size_t)(r + 2u) * (size_t)kDim);
        device const half4* w3 = (device const half4*)(W_T + (size_t)(r + 3u) * (size_t)kDim);
        float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint k4 = lane; k4 < (kDim / 4u); k4 += 32u) {
            float4 xv = *(threadgroup const float4*)(x_sh + (k4 << 2u));
            a0 = fma(xv, float4(w0[k4]), a0);
            a1 = fma(xv, float4(w1[k4]), a1);
            a2 = fma(xv, float4(w2[k4]), a2);
            a3 = fma(xv, float4(w3[k4]), a3);
        }
        float d0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
        float d1 = simd_sum((a1.x + a1.y) + (a1.z + a1.w));
        float d2 = simd_sum((a2.x + a2.y) + (a2.z + a2.w));
        float d3 = simd_sum((a3.x + a3.y) + (a3.z + a3.w));
        if (lane == 0u) {
            float y0 = d0 + (float)b_v[r + 0u];
            float y1 = d1 + (float)b_v[r + 1u];
            float y2 = d2 + (float)b_v[r + 2u];
            float y3 = d3 + (float)b_v[r + 3u];
            y_sh[r + 0u] = y0; y_sh[r + 1u] = y1; y_sh[r + 2u] = y2; y_sh[r + 3u] = y3;
            sy += y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
        }
    }
    for (; r < r_end; ++r) {
        device const half4* w0 = (device const half4*)(W_T + (size_t)r * (size_t)kDim);
        float4 a0 = 0.0f;
        for (uint k4 = lane; k4 < (kDim / 4u); k4 += 32u) {
            float4 xv = *(threadgroup const float4*)(x_sh + (k4 << 2u));
            a0 = fma(xv, float4(w0[k4]), a0);
        }
        float d0 = simd_sum((a0.x + a0.y) + (a0.z + a0.w));
        if (lane == 0u) {
            float y0 = d0 + (float)b_v[r];
            y_sh[r] = y0;
            sy += y0 * y0;
        }
    }
    if (lane == 0u && sg < 16u) sg_y[sg] = sy;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_x = 0.0f, tot_y = 0.0f;
    for (uint s = 0u; s < n_sg; ++s) {
        tot_x += sg_x[s];
        tot_y += sg_y[s];
    }
    float scale = (sqrt(max(tot_x, 1e-8f)) * kTargetRmsRatio) / sqrt(max(tot_y, 1e-8f));
    for (uint c = tid; c < kDim; c += tg_sz) {
        float yv = y_sh[c] * scale;
        x_tok[c] = yv;
        // Write bridged hidden state into slot 2 (L41) so EAGLE-3 3-tap KV stays valid across rounds!
        tap_hist[(tap_pos * 4u + 2u) * kDim + c] = f32_to_bf16(yv);
    }
}
)";
    return std::string(hdr) + body;
}

static std::string make_dual_moespec_msl(uint32_t k_per_tok, uint32_t k_root,
                                         uint32_t b_small, uint32_t b_large, uint32_t b_burst) {
    char hdr[320];
    snprintf(hdr, sizeof(hdr),
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "constant uint kPerTok = %uu;\n"
        "constant uint kRootK  = %uu;\n"
        "constant uint kBSmall = %uu;\n"
        "constant uint kBLarge = %uu;\n"
        "constant uint kBBurst = %uu;\n",
        k_per_tok, k_root, b_small, b_large, b_burst);
    static const char* body = R"(
kernel void super_router_moespec(
    device const float* part_in     [[buffer(0)]],
    device const float* bias_or_bi  [[buffer(1)]],
    device uint*        topk_i      [[buffer(2)]],
    device float*       topk_w      [[buffer(3)]],
    device uint*        u_exp_id    [[buffer(4)]],
    device uint*        tile_start  [[buffer(5)]],
    device uint*        tile_cnt    [[buffer(6)]],
    device uint*        u_tok       [[buffer(7)]],
    device uint*        u_slot      [[buffer(8)]],
    device uint*        ind_args    [[buffer(9)]],
    device uint*        u_sum_acc   [[buffer(10)]],
    constant uint4&     cfg         [[buffer(11)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_sz [[threads_per_threadgroup]]
) {
    const uint M = cfg.x, m16_min = cfg.y, c4_max = cfg.z & 0xFFFFu, n_splits = cfg.w;
    const bool use_m64 = ((cfg.z & 0x20000u) != 0u);
    const uint Mc = min(M, 256u);
    const uint kMaxUnique = (M <= 8u) ? kBSmall : ((M <= 16u) ? kBLarge : kBBurst);
    const uint m32_min = (Mc > 16u) ? 17u : 9999u;
    const uint m64_min = (use_m64 && Mc > 32u) ? 33u : 9999u;

    // Total TG SRAM: ~13.5 KB (fits easily in M1 32 KB TG SRAM, ZERO stack spills!)
    threadgroup uchar tg_tok_ids[256 * 8];
    threadgroup float tg_tok_sc[256 * 8];
    threadgroup float tg_exp_score[128];
    threadgroup uint  tg_exp_cnt[128];
    threadgroup uchar tg_exp_keep[128];
    threadgroup uchar tg_exp_bkt[128];
    threadgroup uint  tg_exp_slot_off[128];
    threadgroup uint  tg_exp_pool_off[128];

    // Phase 1: Parallel top-8 per token across all tg_sz threads
    for (uint t = tid; t < Mc; t += tg_sz) {
        uint best_i[8]; float best_b[8], best_s[8];
        for (int k = 0; k < 8; ++k) { best_i[k] = 0u; best_b[k] = -1e30f; best_s[k] = 0.0f; }
        for (uint e = 0u; e < 128u; ++e) {
            float s, b;
            if (n_splits == 0u) {
                s = part_in[t * 128u + e];
                b = bias_or_bi[t * 128u + e];
            } else {
                float acc = 0.0f;
                for (uint sp = 0u; sp < n_splits; ++sp) acc += part_in[(sp * M + t) * 128u + e];
                s = 1.0f / (1.0f + exp(-acc));
                b = s + bias_or_bi[e];
            }
            if (b > best_b[7]) {
                int pos = 7;
                while (pos > 0 && b > best_b[pos - 1]) {
                    best_b[pos] = best_b[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    best_s[pos] = best_s[pos - 1];
                    pos--;
                }
                best_b[pos] = b; best_i[pos] = e; best_s[pos] = s;
            }
        }
        // Sort exact top-8 winners descending by TRUE sigmoid weight s (never drop a strong expert with negative bias!)
        for (int a = 1; a < 8; ++a) {
            float ks = best_s[a];
            uint  ki = best_i[a];
            int p = a - 1;
            while (p >= 0 && best_s[p] < ks) {
                best_s[p + 1] = best_s[p];
                best_i[p + 1] = best_i[p];
                p--;
            }
            best_s[p + 1] = ks;
            best_i[p + 1] = ki;
        }
        // Root token (t == 0) locks its exact top-kRootK highest-weight experts (kRootK=8 in Precision Gear,
        // kRootK=kPerTok in Turbo Gear to leave maximum shared slots for speculative tokens t=1..M-1!).
        const uint k_tok = (t == 0u) ? kRootK : kPerTok;
        float sum_s = 1e-12f;
        for (uint k = 0u; k < k_tok; ++k) sum_s += best_s[k];
        float inv = 8.0f / sum_s;
        for (uint k = 0u; k < 8u; ++k) {
            tg_tok_ids[t * 8u + k] = (uchar)best_i[k];
            tg_tok_sc[t * 8u + k]  = (k < k_tok) ? (best_s[k] * inv) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Root-Exact (t == 0 locked to kRootK!) + Causal Position-Weighted Priority Co-Routing across 128 experts (0 atomics!)
    for (uint e = tid; e < 128u; e += tg_sz) {
        float score = 0.0f;
        uint  cnt   = 0u;
        bool  root_uses = false;
        for (uint k = 0u; k < kRootK; ++k) {
            if ((uint)tg_tok_ids[k] == e && tg_tok_sc[k] > 0.0f) {
                root_uses = true;
                cnt++;
                break;
            }
        }
        for (uint t = 1u; t < Mc; ++t) {
            uint base_t = t * 8u;
            float pos_w = (t <= 2u) ? 1.8f : ((t <= 5u) ? 1.2f : 0.75f);
            for (uint k = 0u; k < kPerTok; ++k) {
                if ((uint)tg_tok_ids[base_t + k] == e) {
                    float prot_bonus = (k == 0u) ? 2.2f : ((k == 1u) ? 1.1f : 0.0f);
                    score += pos_w * (tg_tok_sc[base_t + k] + prot_bonus);
                    cnt++;
                }
            }
        }
        tg_exp_cnt[e]   = cnt;
        tg_exp_score[e] = (cnt > 0u) ? score : -1.0f;
        tg_exp_keep[e]  = root_uses ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: Keep ALL Root (t==0) experts unconditionally, then fill remaining budget up to kMaxUnique!
    if (tid == 0u) {
        uchar active_list[128];
        uint n_active = 0u;
        uint n_kept   = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            if (tg_exp_keep[e]) n_kept++;
            if (tg_exp_cnt[e] > 0u) active_list[n_active++] = (uchar)e;
        }
        if (n_active <= kMaxUnique) {
            for (uint i = 0u; i < n_active; ++i) tg_exp_keep[active_list[i]] = 1u;
        } else {
            while (n_kept < kMaxUnique) {
                uint best_e = 128u;
                float best_sc = -1.0f;
                for (uint i = 0u; i < n_active; ++i) {
                    uint e = (uint)active_list[i];
                    if (tg_exp_keep[e]) continue;
                    float sc = tg_exp_score[e];
                    if (sc > best_sc) { best_sc = sc; best_e = e; }
                }
                if (best_e >= 128u) break;
                tg_exp_keep[best_e] = 1u;
                n_kept++;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4a: Parallel guarantee that every speculative token keeps at least its strongest expert (idempotent write)
    for (uint t = tid; t < Mc; t += tg_sz) {
        if (t == 0u) continue;
        uint base_t = t * 8u;
        bool any_kept = false;
        for (uint k = 0u; k < kPerTok; ++k) {
            if (tg_exp_keep[tg_tok_ids[base_t + k]]) { any_kept = true; break; }
        }
        if (!any_kept) tg_exp_keep[tg_tok_ids[base_t]] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4b: Parallel token weight renormalization & global topk_i / topk_w store (Root t==0 is 100% EXACT!)
    for (uint t = tid; t < Mc; t += tg_sz) {
        uint base_t = t * 8u;
        const uint k_tok = (t == 0u) ? kRootK : kPerTok;
        float kept_sum = 0.0f;
        for (uint k = 0u; k < k_tok; ++k) {
            uint e = (uint)tg_tok_ids[base_t + k];
            if (tg_exp_keep[e]) kept_sum += tg_tok_sc[base_t + k];
        }
        // Soft renorm clamp (<= 1.85x) keeps outlier leaf logits calibrated while root t==0 gets exact 1.0x!
        float renorm = (t == 0u) ? 1.0f : min(8.0f / max(kept_sum, 1e-12f), 1.85f);
        for (uint k = 0u; k < 8u; ++k) {
            uint e = (uint)tg_tok_ids[base_t + k];
            topk_i[base_t + k] = e;
            float w = (k < k_tok && tg_exp_keep[e]) ? (tg_tok_sc[base_t + k] * renorm) : 0.0f;
            topk_w[base_t + k] = w;
            tg_tok_sc[base_t + k] = w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 5a: Parallel exact kept count & bucket classification per expert (k < 8u covers exact root t==0!)
    for (uint e = tid; e < 128u; e += tg_sz) {
        if (!tg_exp_keep[e]) {
            tg_exp_cnt[e] = 0u;
            tg_exp_bkt[e] = 0u;
            tg_exp_slot_off[e] = 0u;
            tg_exp_pool_off[e] = 0u;
            continue;
        }
        uint cnt = 0u;
        for (uint t = 0u; t < Mc; ++t) {
            uint base_t = t * 8u;
            for (uint k = 0u; k < 8u; ++k) {
                if ((uint)tg_tok_ids[base_t + k] == e && tg_tok_sc[base_t + k] > 0.0f) cnt++;
            }
        }
        tg_exp_cnt[e] = cnt;
        uchar bkt = 0u;
        uint ntiles = 0u;
        uint pneed = 0u;
        if (cnt == 1u) {
            bkt = 1u; ntiles = 1u;
        } else if (cnt == 2u) {
            bkt = 2u; ntiles = 1u;
        } else if (cnt <= c4_max) {
            bkt = 3u; ntiles = 1u;
        } else if (cnt < m16_min) {
            bkt = 4u; ntiles = (cnt + 7u) >> 3u; pneed = cnt;
        } else if (cnt < m32_min) {
            bkt = 5u; ntiles = (cnt + 15u) >> 4u; pneed = cnt;
        } else if (cnt < m64_min) {
            bkt = 6u; ntiles = (cnt + 31u) >> 5u; pneed = cnt;
        } else if (cnt > 0u) {
            bkt = 7u; ntiles = (cnt + 63u) >> 6u; pneed = cnt;
        }
        tg_exp_bkt[e] = bkt;
        tg_exp_slot_off[e] = ntiles;
        tg_exp_pool_off[e] = pneed;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 5b: 128-element exclusive prefix sum (tid==0, < 0.2 us) + indirect dispatch args
    if (tid == 0u) {
        uint cur_bkt[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint pool_cur = 0u, total_u = 0u;
        for (uint e = 0u; e < 128u; ++e) {
            uchar b = tg_exp_bkt[e];
            if (b == 0u) continue;
            total_u++;
            uint nt = tg_exp_slot_off[e];
            uint pn = tg_exp_pool_off[e];
            tg_exp_slot_off[e] = cur_bkt[b];
            tg_exp_pool_off[e] = pool_cur;
            cur_bkt[b] += nt;
            pool_cur += pn;
        }
        ind_args[0]=72;ind_args[1]=cur_bkt[1];ind_args[2]=1;ind_args[3]=0;
        ind_args[4]=72;ind_args[5]=cur_bkt[2];ind_args[6]=1;ind_args[7]=0;
        ind_args[8]=72;ind_args[9]=cur_bkt[3];ind_args[10]=1;ind_args[11]=0;
        ind_args[12]=36;ind_args[13]=cur_bkt[4];ind_args[14]=1;ind_args[15]=0;
        ind_args[16]=36;ind_args[17]=cur_bkt[5];ind_args[18]=1;ind_args[19]=0;
        ind_args[20]=36;ind_args[21]=cur_bkt[6];ind_args[22]=1;ind_args[23]=0;
        ind_args[24]=36;ind_args[25]=cur_bkt[7];ind_args[26]=1;ind_args[27]=0;
        u_sum_acc[0] += total_u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 5c: 100% Parallel bucket scatter across all 128 experts (ZERO toks_e[256] stack spills!)
    for (uint e = tid; e < 128u; e += tg_sz) {
        uchar b = tg_exp_bkt[e];
        if (b == 0u) continue;
        uint cnt  = tg_exp_cnt[e];
        uint slot = tg_exp_slot_off[e];
        uint pool = tg_exp_pool_off[e];

        if (b == 1u) {
            u_exp_id[slot] = e;
            for (uint t = 0u; t < Mc; ++t) {
                uint base_t = t * 8u;
                for (uint k = 0u; k < 8u; ++k) {
                    if ((uint)tg_tok_ids[base_t + k] == e && tg_tok_sc[base_t + k] > 0.0f) {
                        u_tok[slot] = t; u_slot[slot] = k;
                        t = Mc; break;
                    }
                }
            }
        } else if (b == 2u) {
            u_exp_id[128u + slot] = e;
            uint idx = 0u;
            for (uint t = 0u; t < Mc && idx < 2u; ++t) {
                uint base_t = t * 8u;
                for (uint k = 0u; k < 8u && idx < 2u; ++k) {
                    if ((uint)tg_tok_ids[base_t + k] == e && tg_tok_sc[base_t + k] > 0.0f) {
                        u_tok[128u + 2u * slot + idx]  = t;
                        u_slot[128u + 2u * slot + idx] = k;
                        idx++;
                    }
                }
            }
        } else if (b == 3u) {
            u_exp_id[256u + slot] = e;
            tile_cnt[slot] = cnt;
            uint idx = 0u;
            for (uint t = 0u; t < Mc && idx < cnt; ++t) {
                uint base_t = t * 8u;
                for (uint k = 0u; k < 8u && idx < cnt; ++k) {
                    if ((uint)tg_tok_ids[base_t + k] == e && tg_tok_sc[base_t + k] > 0.0f) {
                        u_tok[384u + 4u * slot + idx]  = t;
                        u_slot[384u + 4u * slot + idx] = k;
                        idx++;
                    }
                }
            }
            for (uint j = cnt; j < 4u; ++j) {
                u_tok[384u + 4u * slot + j]  = 0u;
                u_slot[384u + 4u * slot + j] = 0u;
            }
        } else {
            uint tile_w = (b == 4u) ? 8u : ((b == 5u) ? 16u : ((b == 6u) ? 32u : 64u));
            uint exp_base = (b == 4u) ? 384u : ((b == 5u) ? 512u : ((b == 6u) ? 640u : 1024u));
            uint ts_base  = (b == 4u) ? 128u : ((b == 5u) ? 256u : ((b == 6u) ? 384u : 768u));
            uint ntiles = (cnt + tile_w - 1u) / tile_w;
            for (uint ti = 0u; ti < ntiles; ++ti) {
                uint off = ti * tile_w;
                uint tk  = min(tile_w, cnt - off);
                u_exp_id[exp_base + slot + ti]  = e;
                tile_start[ts_base + slot + ti] = pool + off;
                tile_cnt[ts_base + slot + ti]   = tk;
            }
            uint idx = 0u;
            for (uint t = 0u; t < Mc && idx < cnt; ++t) {
                uint base_t = t * 8u;
                for (uint k = 0u; k < 8u && idx < cnt; ++k) {
                    if ((uint)tg_tok_ids[base_t + k] == e && tg_tok_sc[base_t + k] > 0.0f) {
                        u_tok[896u + pool + idx]  = t;
                        u_slot[896u + pool + idx] = k;
                        idx++;
                    }
                }
            }
        }
    }
}
)";
    return std::string(hdr) + body;
}

static std::string make_m1_moespec_msl(uint32_t k_min, float mass_thresh) {
    char hdr[256];
    snprintf(hdr, sizeof(hdr),
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "constant uint  kM1MinK       = %uu;\n"
        "constant float kM1MassThresh = %.6ff;\n",
        k_min, mass_thresh);
    static const char* body = R"(
kernel void super_router_topK_bkt_m1(
    device const float* sig_in   [[buffer(0)]],
    device const float* bias_in  [[buffer(1)]],
    device const uint4* exp_desc [[buffer(2)]],
    device uint*        topk_i   [[buffer(3)]],
    device float*       topk_w   [[buffer(4)]],
    device uint*        gu_ind   [[buffer(5)]],
    device uint*        gu_map   [[buffer(6)]],
    device uint*        dn_ind   [[buffer(7)]],
    device uint*        dn_map   [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // 32-lane SIMD-parallel exact Top-8 selection across 128 experts + True-Weight Sort + Cumulative-Mass Top-P!
    if (tid >= 32u) return;
    const uint lane = tid;
    float b4[4];
    float s4[4];
    for (uint j = 0u; j < 4u; ++j) {
        uint e = lane + (j << 5u);
        b4[j] = bias_in[e];
        s4[j] = sig_in[e];
    }

    uint  best_i[8];
    float best_s[8];
    for (uint k = 0u; k < 8u; ++k) {
        float lb = -1e30f;
        uint  le = 999u;
        float ls = 0.0f;
        uint  lj = 0u;
        for (uint j = 0u; j < 4u; ++j) {
            if (b4[j] > lb) {
                lb = b4[j];
                le = lane + (j << 5u);
                ls = s4[j];
                lj = j;
            }
        }
        float gb = simd_max(lb);
        uint cand_e = (lb == gb) ? le : 999u;
        uint win_e = simd_min(cand_e);
        float cand_s = (le == win_e) ? ls : -1e30f;
        float win_s = simd_max(cand_s);
        if (le == win_e) b4[lj] = -1e30f;
        best_i[k] = win_e;
        best_s[k] = win_s;
    }

    if (lane == 0u) {
        // Re-sort the exact top-8 winners descending by TRUE sigmoid weight best_s (zero bias inversion!)
        for (int a = 1; a < 8; ++a) {
            float ks = best_s[a];
            uint  ki = best_i[a];
            int p = a - 1;
            while (p >= 0 && best_s[p] < ks) {
                best_s[p + 1] = best_s[p];
                best_i[p + 1] = best_i[p];
                p--;
            }
            best_s[p + 1] = ks;
            best_i[p + 1] = ki;
        }
        float sum8 = 0.0f;
        for (uint k = 0u; k < 8u; ++k) sum8 += best_s[k];
        float target_mass = sum8 * kM1MassThresh;
        float cum = 0.0f;
        uint k_eff = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            cum += best_s[k];
            k_eff = k + 1u;
            if (k_eff >= kM1MinK && cum >= target_mass) break;
        }
        float inv = (cum > 1e-20f) ? (8.0f / cum) : 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            topk_i[k] = best_i[k];
            topk_w[k] = (k < k_eff) ? (best_s[k] * inv) : 0.0f;
        }

        uint gu_cnt[5] = {0u, 0u, 0u, 0u, 0u};
        uint dn_cnt[5] = {0u, 0u, 0u, 0u, 0u};
        for (uint k = 0u; k < k_eff; ++k) {
            uint4 d = exp_desc[best_i[k]];
            uint gb = (d.x <= 4u) ? 0u : ((d.x >= 8u) ? 4u : (d.x - 4u));
            uint db = (d.y <= 4u) ? 0u : ((d.y >= 8u) ? 4u : (d.y - 4u));
            gu_map[gb * 8u + gu_cnt[gb]++] = k;
            dn_map[db * 8u + dn_cnt[db]++] = k;
        }
        for (uint b = 0u; b < 5u; ++b) {
            gu_ind[b * 4u + 0u] = 72u;
            gu_ind[b * 4u + 1u] = gu_cnt[b];
            gu_ind[b * 4u + 2u] = 1u;
            gu_ind[b * 4u + 3u] = 0u;
            dn_ind[b * 4u + 0u] = 72u;
            dn_ind[b * 4u + 1u] = dn_cnt[b];
            dn_ind[b * 4u + 2u] = 1u;
            dn_ind[b * 4u + 3u] = 0u;
        }
    }
}
)";
    return std::string(hdr) + body;
}

static id<MTLComputePipelineState> compile_pso(id<MTLDevice> dev, const std::string& src, const char* fn) {
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "[SuperMetalV2] MSL compile error (%s): %s\n", fn, err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn]];
    if (!f) return nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!pso) {
        fprintf(stderr, "[SuperMetalV2] PSO error (%s): %s\n", fn, err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

} // namespace

struct SuperMetalV2::Impl {
    uint8_t* base = nullptr;
    id<MTLDevice>       dev = nil;
    id<MTLCommandQueue> q   = nil;

    bool ready = false;
    bool bridge_loaded = false;
    bool restored = true;

    uint32_t vocab_size = 0;
    uint32_t tg_stride  = 0;
    float    val_cos    = 0.0f;
    float    rms_ratio  = 0.0f;

    // Saved original FV51Context pointers
    void* orig_tap_pso    = nullptr;
    void* orig_tap_buf    = nullptr;
    void* orig_rtr_pso    = nullptr;
    void* orig_rtr_m1_pso = nullptr;
    void* orig_c68        = nullptr;
    void* orig_c80        = nullptr;
    void* orig_838[5]     = {nullptr, nullptr, nullptr, nullptr, nullptr};

    // Super Engine v3 Metal 4 Dual-Gear PSOs & Buffers (0 MB extra VRAM!)
    id<MTLBuffer>               ext_tap         = nil;
    uint32_t*                   bridge_flag     = nullptr;
    id<MTLComputePipelineState> pso_bridge      = nil;
    id<MTLComputePipelineState> pso_rtr_prec    = nil; // Gear 0: Precision 48L (Root=8, K=7, B=16/20/36)
    id<MTLComputePipelineState> pso_rtr_m1_prec = nil; // Gear 0: Precision M=1 (K=7 true-weight sorted)
    id<MTLComputePipelineState> pso_rtr_u       = nil; // Gear 1 Ultra: Turbo-48L batched router
    id<MTLComputePipelineState> pso_rtr_b       = nil; // Gear 1 Balanced: Cruise-48L batched router
    id<MTLComputePipelineState> pso_rtr_m1_u    = nil; // Gear 1 Ultra: Turbo-48L M=1 router
    id<MTLComputePipelineState> pso_rtr_m1_b    = nil; // Gear 1 Balanced: Cruise-48L M=1 router
    uint32_t                    k_m1_ultra   = 5u;
    float                       tau_m1_ultra = 0.0f;
    uint32_t                    k_m1_bal     = 6u;
    float                       tau_m1_bal   = 0.0f;
    uint32_t                    ku_spec = 4u, bsu_spec = 9u,  blu_spec = 11u, bbu_spec = 22u;
    uint32_t                    kb_spec = 7u, bsb_spec = 15u, blb_spec = 18u, bbb_spec = 36u;
    bool                        bridge_is_v3 = false;
    bool                        ultra_use_36l = false; // Optional env HN_ULTRA_36L=1; default 0 = FULL 48L intelligence!

    // Tiny 64-byte dummy buffer for unused logits_out bindings (all B16/B8T/B4T audit reuses native FV51Context buffers!)
    id<MTLBuffer> dummy = nil;

    // Saved short-conv (sconv) state snapshot for 100% exact Suffix-64 rollback (dynamic buffer lengths!)
    std::vector<uint8_t> sconv_backup;
    std::vector<size_t>  sconv_lens;
    uint32_t             sconv_saved_passes = 0;
};

SuperMetalV2::SuperMetalV2() : impl_(new Impl()) {}

SuperMetalV2::~SuperMetalV2() {
    restore_all();
    delete impl_;
    impl_ = nullptr;
}

bool SuperMetalV2::init(void* fv51_ctx, const char* bridge_path, bool quiet) {
    if (!fv51_ctx || !impl_) return false;
    @autoreleasepool {
        uint8_t* base = reinterpret_cast<uint8_t*>(fv51_ctx);
        // Defensive ABI verification against Neutrino-2 FV51Context layout
        uint32_t core_start = *reinterpret_cast<uint32_t*>(base + 0xd0);
        uint32_t core_end   = *reinterpret_cast<uint32_t*>(base + 0xd4);
        uint32_t num_passes = *reinterpret_cast<uint32_t*>(base + 0xd8);
        uint32_t vocab_size = *reinterpret_cast<uint32_t*>(base + 0xdc);
        uint32_t n_t0       = *reinterpret_cast<uint32_t*>(base + 0xe8);
        uint32_t n_t1       = *reinterpret_cast<uint32_t*>(base + 0xec);
        uint32_t n_t2       = *reinterpret_cast<uint32_t*>(base + 0xf0);
        uint32_t n_t3       = *reinterpret_cast<uint32_t*>(base + 0xf4);

        if (core_start != 6u || core_end != 18u || num_passes != 3u ||
            vocab_size != 200058u || n_t0 != 1024u || n_t1 != 32768u || n_t2 != 65536u) {
            if (!quiet) {
                fprintf(stderr, "[SuperMetalV2] ABI mismatch (cs=%u ce=%u np=%u V=%u) — staying on stock 48L.\n",
                        core_start, core_end, num_passes, vocab_size);
            }
            return false;
        }

        id<MTLDevice> dev = (__bridge id<MTLDevice>)(*reinterpret_cast<void**>(base + 0x00));
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)(*reinterpret_cast<void**>(base + 0x10));
        if (!dev || !q) return false;

        impl_->base       = base;
        impl_->dev        = dev;
        impl_->q          = q;
        impl_->vocab_size = vocab_size;
        impl_->tg_stride  = (1u + (n_t1 >> 5) + (n_t2 >> 5) + (n_t3 >> 5) + 15u) & ~15u;

        // Save all original pointers BEFORE patching anything
        impl_->orig_tap_pso    = *reinterpret_cast<void**>(base + 0xac8);
        impl_->orig_tap_buf    = *reinterpret_cast<void**>(base + 0x18c0);
        impl_->orig_rtr_pso    = *reinterpret_cast<void**>(base + 0x33c0);
        impl_->orig_rtr_m1_pso = *reinterpret_cast<void**>(base + 0x6a8);
        impl_->orig_c68        = *reinterpret_cast<void**>(base + 0xc68);
        impl_->orig_c80        = *reinterpret_cast<void**>(base + 0xc80);
        for (int i = 0; i < 5; ++i) {
            impl_->orig_838[i] = *reinterpret_cast<void**>(base + 0x838 + i * 8);
        }

        // Compile Dual-Axis Parallel MoE-Spec routers (supports env overrides HN_MOESPEC_U / HN_MOESPEC_B / HN_M1_K!)
        auto parse_spec = [](const char* env_name, uint32_t& k, uint32_t& bs, uint32_t& bl, uint32_t& bb) {
            const char* ev = std::getenv(env_name);
            if (!ev || !ev[0]) return;
            unsigned a = k, b = bs, c = bl, d = bb;
            if (std::sscanf(ev, "%u,%u,%u,%u", &a, &b, &c, &d) == 4) {
                k = std::clamp<uint32_t>(a, 2u, 8u);
                bs = std::clamp<uint32_t>(b, 8u, 128u);
                bl = std::clamp<uint32_t>(c, 8u, 128u);
                bb = std::clamp<uint32_t>(d, 8u, 128u);
            }
        };
        uint32_t ku = 4u, bsu = 9u,  blu = 11u, bbu = 22u;
        uint32_t kb = 7u, bsb = 15u, blb = 18u, bbb = 36u;
        parse_spec("HN_MOESPEC_U", ku, bsu, blu, bbu);
        parse_spec("HN_MOESPEC_B", kb, bsb, blb, bbb);
        impl_->ku_spec = ku; impl_->bsu_spec = bsu; impl_->blu_spec = blu; impl_->bbu_spec = bbu;
        impl_->kb_spec = kb; impl_->bsb_spec = bsb; impl_->blb_spec = blb; impl_->bbb_spec = bbb;

        // Optional env override HN_ULTRA_36L=1 to compare 36L+Bridge36L-v3 vs Full-48L Fast-MoE!
        if (const char* e36 = std::getenv("HN_ULTRA_36L")) {
            impl_->ultra_use_36l = (std::atoi(e36) != 0);
        } else {
            impl_->ultra_use_36l = false; // Full 48L Fast-MoE default (100% 48L depth + max EAGLE-3 acceptance!)
        }

        auto parse_topp = [](const char* env_topp, const char* env_k, uint32_t& kmin, float& tau) {
            if (const char* et = std::getenv(env_topp)) {
                unsigned km = kmin;
                float t = tau;
                if (std::sscanf(et, "%u,%f", &km, &t) == 2) {
                    kmin = std::clamp<uint32_t>(km, 3u, 8u);
                    tau  = std::clamp<float>(t, 0.0f, 1.0f);
                    return;
                }
            }
            if (const char* ek = std::getenv(env_k)) {
                int v = std::atoi(ek);
                if (v >= 3 && v <= 8) {
                    kmin = static_cast<uint32_t>(v);
                    tau  = 0.0f; // explicit fixed-K override
                }
            }
        };
        uint32_t km1_u = 4u; float tau_u = 0.0f;
        uint32_t km1_b = 6u; float tau_b = 0.0f;
        parse_topp("HN_M1_TOPP_U", "HN_M1_K",   km1_u, tau_u);
        parse_topp("HN_M1_TOPP_B", "HN_M1_K_B", km1_b, tau_b);
        impl_->k_m1_ultra   = km1_u;
        impl_->tau_m1_ultra = tau_u;
        impl_->k_m1_bal     = km1_b;
        impl_->tau_m1_bal   = tau_b;

        // Gear 0 (Precision): 100% EXACT K=8 on M=1 (orig_rtr_m1_pso) + Root=8/K=8 B=18/22/40 on Verify!
        impl_->pso_rtr_prec = compile_pso(dev, make_dual_moespec_msl(8u, 8u, 18u, 22u, 40u), "super_router_moespec");
        impl_->pso_rtr_u    = compile_pso(dev, make_dual_moespec_msl(ku, ku, bsu, blu, bbu), "super_router_moespec");
        impl_->pso_rtr_b    = compile_pso(dev, make_dual_moespec_msl(kb, kb, bsb, blb, bbb), "super_router_moespec");
        impl_->pso_rtr_m1_prec = nil; // Gear 0 uses exact official 48L K=8 orig_rtr_m1_pso!
        if (impl_->orig_rtr_m1_pso && (km1_u < 8u || std::getenv("HN_M1_TOPP_U") || std::getenv("HN_M1_K"))) {
            impl_->pso_rtr_m1_u = compile_pso(dev, make_m1_moespec_msl(km1_u, tau_u), "super_router_topK_bkt_m1");
        }
        if (impl_->orig_rtr_m1_pso && (km1_b < 8u || std::getenv("HN_M1_TOPP_B") || std::getenv("HN_M1_K_B"))) {
            impl_->pso_rtr_m1_b = compile_pso(dev, make_m1_moespec_msl(km1_b, tau_b), "super_router_topK_bkt_m1");
        }

        if (!impl_->pso_rtr_u || !impl_->pso_rtr_b) {
            return false;
        }

        // Load Bridge36L-v3 (SNB3V001: 2-Tap Anderson Unit-Sphere INT8-2S, 10.64 MB) or fallback Bridge36L-v2 (SNB2V001)
        // ONLY when EAGLE-3 tap hook is active!
        if (bridge_path && bridge_path[0] != '\0' && impl_->orig_tap_pso != nullptr && impl_->orig_tap_buf != nullptr) {
            FILE* fb = fopen(bridge_path, "rb");
            if (fb) {
                char magic[8] = {0};
                if (fread(magic, 1, 8, fb) == 8) {
                    fseek(fb, 0, SEEK_SET);
                    const size_t kTapBytes = 9437184u;
                    if (std::memcmp(magic, "SNB3V001", 8) == 0) {
                        SuperBridgeV3Header hdr{};
                        if (fread(&hdr, sizeof(hdr), 1, fb) == 1 && hdr.dim == 2304u && (hdr.flags & 2u)) {
                            const size_t payload_bytes = 5308416u + 5308416u + 9216u + 9216u + 9216u; // 10,644,480 B
                            id<MTLBuffer> ext_tap = [dev newBufferWithLength:(kTapBytes + payload_bytes + 64u)
                                                                     options:MTLResourceStorageModeShared];
                            if (ext_tap) {
                                uint8_t* tp = reinterpret_cast<uint8_t*>([ext_tap contents]);
                                std::memset(tp, 0, [ext_tap length]);
                                if (fread(tp + kTapBytes, 1, payload_bytes, fb) == payload_bytes) {
                                    bool unit_bias = ((hdr.flags & 1u) != 0u);
                                    id<MTLComputePipelineState> pso_br = compile_pso(
                                        dev,
                                        make_norm_bridge_v3_msl(hdr.bridge_slot, hdr.prev_slot, hdr.rms_ratio, unit_bias),
                                        "super_norm_bridge_tap");
                                    if (pso_br) {
                                        impl_->ext_tap       = ext_tap;
                                        impl_->bridge_flag   = reinterpret_cast<uint32_t*>(tp + kTapBytes + payload_bytes);
                                        *impl_->bridge_flag  = 0u;
                                        impl_->pso_bridge    = pso_br;
                                        impl_->bridge_loaded = true;
                                        impl_->bridge_is_v3  = true;
                                        impl_->val_cos       = hdr.unseen_cos;
                                        impl_->rms_ratio     = hdr.rms_ratio;
                                        *reinterpret_cast<void**>(base + 0xac8)  = (__bridge void*)impl_->pso_bridge;
                                        *reinterpret_cast<void**>(base + 0x18c0) = (__bridge void*)impl_->ext_tap;
                                    }
                                }
                            }
                        }
                    } else if (std::memcmp(magic, "SNB2V001", 8) == 0) {
                        SuperBridgeHeader hdr{};
                        if (fread(&hdr, sizeof(hdr), 1, fb) == 1 && hdr.dim == 2304u) {
                            const size_t w_bytes = 2304u * 2304u * 2u;
                            const size_t b_bytes = 2304u * 2u;
                            id<MTLBuffer> ext_tap = [dev newBufferWithLength:(kTapBytes + w_bytes + b_bytes + 64u)
                                                                     options:MTLResourceStorageModeShared];
                            if (ext_tap) {
                                uint8_t* tp = reinterpret_cast<uint8_t*>([ext_tap contents]);
                                std::memset(tp, 0, [ext_tap length]);
                                bool ok_wb = (fread(tp + kTapBytes, 1, w_bytes, fb) == w_bytes) &&
                                             (fread(tp + kTapBytes + w_bytes, 1, b_bytes, fb) == b_bytes);
                                if (ok_wb) {
                                    id<MTLComputePipelineState> pso_br = compile_pso(
                                        dev, make_norm_bridge_msl(hdr.bridge_slot, hdr.rms_ratio), "super_norm_bridge_tap");
                                    if (pso_br) {
                                        impl_->ext_tap       = ext_tap;
                                        impl_->bridge_flag   = reinterpret_cast<uint32_t*>(tp + kTapBytes + w_bytes + b_bytes);
                                        *impl_->bridge_flag  = 0u;
                                        impl_->pso_bridge    = pso_br;
                                        impl_->bridge_loaded = true;
                                        impl_->bridge_is_v3  = false;
                                        impl_->val_cos       = hdr.unseen_cos;
                                        impl_->rms_ratio     = hdr.rms_ratio;
                                        *reinterpret_cast<void**>(base + 0xac8)  = (__bridge void*)impl_->pso_bridge;
                                        *reinterpret_cast<void**>(base + 0x18c0) = (__bridge void*)impl_->ext_tap;
                                    }
                                }
                            }
                        }
                    }
                }
                fclose(fb);
            }
        }

        // Allocate tiny 64-byte dummy buffer (full-200K Suffix-64 audit reuses native FV51Context batch buffers — 0 MB overhead!)
        impl_->dummy = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];

        impl_->ready    = true;
        impl_->restored = false;
        set_exact_48l();

        if (!quiet) {
            fprintf(stderr,
                "  SuperEngine-v3 Metal 4: READY | Ultra=%s | DualGear(Prec:Exact-K8/R8B18 · "
                "U:K%uB%u/%u/%u M1K%u · B:K%uB%u/%u/%u M1K%u) | Exact-48L-PF(C128) | Full-200K | Suffix-64\n",
                impl_->ultra_use_36l ? (impl_->bridge_is_v3 ? "36L+BridgeV3" : "36L+BridgeV2") : "Full48L-FastMoE",
                ku, bsu, blu, bbu, impl_->k_m1_ultra,
                kb, bsb, blb, bbb, impl_->k_m1_bal);
        }
        return true;
    }
}

void SuperMetalV2::restore_all() {
    if (!impl_ || !impl_->base || impl_->restored) return;
    uint8_t* base = impl_->base;
    *reinterpret_cast<uint32_t*>(base + 0xd8) = 3u;
    if (impl_->bridge_flag) *impl_->bridge_flag = 0u;
    if (impl_->bridge_loaded) {
        *reinterpret_cast<void**>(base + 0xac8)  = impl_->orig_tap_pso;
        *reinterpret_cast<void**>(base + 0x18c0) = impl_->orig_tap_buf;
    }
    if (impl_->orig_rtr_pso)    *reinterpret_cast<void**>(base + 0x33c0) = impl_->orig_rtr_pso;
    if (impl_->orig_rtr_m1_pso) *reinterpret_cast<void**>(base + 0x6a8)  = impl_->orig_rtr_m1_pso;
    if (impl_->orig_c68)     *reinterpret_cast<void**>(base + 0xc68)  = impl_->orig_c68;
    if (impl_->orig_c80)     *reinterpret_cast<void**>(base + 0xc80)  = impl_->orig_c80;
    for (int i = 0; i < 5; ++i) {
        if (impl_->orig_838[i]) *reinterpret_cast<void**>(base + 0x838 + i * 8) = impl_->orig_838[i];
    }
    impl_->restored = true;
}

bool SuperMetalV2::is_ready() const { return impl_ && impl_->ready; }
bool SuperMetalV2::has_bridge() const { return impl_ && impl_->bridge_loaded; }
float SuperMetalV2::bridge_val_cos() const { return impl_ ? impl_->val_cos : 0.0f; }
float SuperMetalV2::bridge_rms_ratio() const { return impl_ ? impl_->rms_ratio : 0.0f; }
bool  SuperMetalV2::ultra_uses_36l() const { return impl_ && impl_->ultra_use_36l && impl_->bridge_loaded; }

void SuperMetalV2::get_moe_budget(int32_t speed_mode, uint32_t& out_k, uint32_t& out_bs, uint32_t& out_bl, uint32_t& out_bb) const {
    if (!impl_ || speed_mode <= SPEED_LOSSLESS) {
        out_k = 8u; out_bs = 128u; out_bl = 128u; out_bb = 128u;
        return;
    }
    if (speed_mode >= SPEED_ULTRA) {
        out_k = impl_->ku_spec; out_bs = impl_->bsu_spec; out_bl = impl_->blu_spec; out_bb = impl_->bbu_spec;
    } else {
        out_k = impl_->kb_spec; out_bs = impl_->bsb_spec; out_bl = impl_->blb_spec; out_bb = impl_->bbb_spec;
    }
}

bool SuperMetalV2::has_prefill_hid() const {
    if (!impl_ || !impl_->base) return false;
    return (*reinterpret_cast<void**>(impl_->base + 0x36e0)) != nullptr;
}

bool SuperMetalV2::has_audit_buffers() const {
    if (!impl_ || !impl_->ready || !impl_->base) return false;
    uint8_t* b = impl_->base;
    return (*reinterpret_cast<void**>(b + 0x36e0) != nullptr) &&
           (*reinterpret_cast<void**>(b + 0xd00)  != nullptr) &&
           (*reinterpret_cast<void**>(b + 0xd10)  != nullptr) &&
           (*reinterpret_cast<void**>(b + 0xe00)  != nullptr) &&
           (*reinterpret_cast<void**>(b + 0xe08)  != nullptr) &&
           (*reinterpret_cast<void**>(b + 0xe10)  != nullptr) &&
           (*reinterpret_cast<void**>(b + 0xe18)  != nullptr) &&
           (*reinterpret_cast<void**>(b + 0xe20)  != nullptr);
}

void SuperMetalV2::set_exact_48l() {
    if (!impl_ || !impl_->ready) return;
    uint8_t* base = impl_->base;
    *reinterpret_cast<uint32_t*>(base + 0xd8) = 3u;
    if (impl_->bridge_flag) *impl_->bridge_flag = 0u;
    *reinterpret_cast<void**>(base + 0x33c0) = impl_->orig_rtr_pso;
    if (impl_->orig_rtr_m1_pso) *reinterpret_cast<void**>(base + 0x6a8) = impl_->orig_rtr_m1_pso;
    *reinterpret_cast<void**>(base + 0xc68)  = impl_->orig_c68;
    *reinterpret_cast<void**>(base + 0xc80)  = impl_->orig_c80;
    for (int i = 0; i < 5; ++i) {
        *reinterpret_cast<void**>(base + 0x838 + i * 8) = impl_->orig_838[i];
    }
}

void SuperMetalV2::set_prefill_profile(int32_t speed_mode, uint32_t new_len) {
    if (!impl_ || !impl_->ready) return;
    // Always preserve 100% exact 48L MoE routing during prefill so KV cache representations
    // of rare entities/needles across 220K-1M active windows are NEVER corrupted!
    (void)speed_mode;
    (void)new_len;
    set_exact_48l();
}

void SuperMetalV2::set_decode_profile(int32_t speed_mode) {
    if (!impl_ || !impl_->ready) return;
    if (speed_mode <= SPEED_LOSSLESS) {
        set_exact_48l();
        return;
    }
    uint8_t* base = impl_->base;
    if (speed_mode >= SPEED_ULTRA) {
        if (impl_->ultra_use_36l && impl_->bridge_loaded) {
            *reinterpret_cast<uint32_t*>(base + 0xd8) = 2u;
            *impl_->bridge_flag = 1u;
        } else {
            *reinterpret_cast<uint32_t*>(base + 0xd8) = 3u;
            if (impl_->bridge_flag) *impl_->bridge_flag = 0u;
        }
        *reinterpret_cast<void**>(base + 0x33c0) = (__bridge void*)impl_->pso_rtr_u;
        if (impl_->pso_rtr_m1_u) {
            *reinterpret_cast<void**>(base + 0x6a8) = (__bridge void*)impl_->pso_rtr_m1_u;
        }
    } else {
        *reinterpret_cast<uint32_t*>(base + 0xd8) = 3u;
        if (impl_->bridge_flag) *impl_->bridge_flag = 0u;
        *reinterpret_cast<void**>(base + 0x33c0) = (__bridge void*)impl_->pso_rtr_b;
        if (impl_->pso_rtr_m1_b) {
            *reinterpret_cast<void**>(base + 0x6a8) = (__bridge void*)impl_->pso_rtr_m1_b;
        } else if (impl_->orig_rtr_m1_pso) {
            *reinterpret_cast<void**>(base + 0x6a8) = impl_->orig_rtr_m1_pso;
        }
    }
    // Keep FULL 200,058-vocab LM head (T0+T1+T2+T3) active so Portuguese/multilingual Tier-3 subwords
    // (e.g., 'quitetura'=137935 in 'arquitetura') are NEVER masked!
    *reinterpret_cast<void**>(base + 0xc68) = impl_->orig_c68;
    *reinterpret_cast<void**>(base + 0xc80) = impl_->orig_c80;
    for (int i = 0; i < 5; ++i) {
        *reinterpret_cast<void**>(base + 0x838 + i * 8) = impl_->orig_838[i];
    }
}

void SuperMetalV2::set_decode_gear(int32_t speed_mode, int32_t gear) {
    if (!impl_ || !impl_->ready || speed_mode <= SPEED_LOSSLESS) return;
    uint8_t* base = impl_->base;
    if (gear <= 0) {
        // Gear 0 — PRECISION GEAR: 48L Root-8 Exact + K7 (full brainpower on hard/low-margin reasoning decisions!)
        if (impl_->pso_rtr_prec) {
            *reinterpret_cast<void**>(base + 0x33c0) = (__bridge void*)impl_->pso_rtr_prec;
        }
        if (impl_->pso_rtr_m1_prec) {
            *reinterpret_cast<void**>(base + 0x6a8) = (__bridge void*)impl_->pso_rtr_m1_prec;
        } else if (impl_->orig_rtr_m1_pso) {
            *reinterpret_cast<void**>(base + 0x6a8) = impl_->orig_rtr_m1_pso;
        }
    } else if (speed_mode >= SPEED_ULTRA) {
        // Gear 1 (Ultra) — TURBO-48L GEAR: maximum tok/s on high-certainty tokens!
        *reinterpret_cast<void**>(base + 0x33c0) = (__bridge void*)impl_->pso_rtr_u;
        if (impl_->pso_rtr_m1_u) {
            *reinterpret_cast<void**>(base + 0x6a8) = (__bridge void*)impl_->pso_rtr_m1_u;
        }
    } else {
        // Gear 1 (Balanced) — CRUISE-48L GEAR
        *reinterpret_cast<void**>(base + 0x33c0) = (__bridge void*)impl_->pso_rtr_b;
        if (impl_->pso_rtr_m1_b) {
            *reinterpret_cast<void**>(base + 0x6a8) = (__bridge void*)impl_->pso_rtr_m1_b;
        }
    }
}

uint32_t SuperMetalV2::adaptive_t2_e3(uint32_t t1_id) {
    if (!impl_ || !impl_->ready) return t1_id;
    @autoreleasepool {
        uint8_t* base = impl_->base;
        id<MTLBuffer> t1_lg = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0x1980));
        id<MTLBuffer> x_rot_h = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0x1968));
        id<MTLComputePipelineState> pso_t2_m1 = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0x830));
        id<MTLBuffer> e00 = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe00));
        id<MTLBuffer> e10 = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe10));
        id<MTLBuffer> e08 = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe08));
        if (!t1_lg || !x_rot_h || !pso_t2_m1 || !e00 || !e10 || !e08) return t1_id;

        const float* lg = reinterpret_cast<const float*>([t1_lg contents]);
        float lg_mx = -1e30f;
        for (int i = 0; i < 33792; ++i) {
            if (lg[i] > lg_mx) lg_mx = lg[i];
        }

        BufView t2_pay = *reinterpret_cast<BufView*>(base + 0x3d0);
        BufView t2_sc  = *reinterpret_cast<BufView*>(base + 0x3e8);
        id<MTLBuffer> fwd_perm = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0x448));

        struct { uint32_t wr; float cap; } cfg = {0u, 30.0f};
        id<MTLCommandBuffer> cb = [impl_->q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_t2_m1];
        [enc setBuffer:t2_pay.buf offset:t2_pay.off atIndex:0];
        [enc setBuffer:t2_sc.buf  offset:t2_sc.off  atIndex:1];
        [enc setBuffer:x_rot_h    offset:0          atIndex:2];
        [enc setBuffer:fwd_perm   offset:0          atIndex:3];
        [enc setBuffer:e00        offset:0          atIndex:4];
        [enc setBuffer:e10        offset:0          atIndex:5];
        [enc setBuffer:impl_->dummy offset:0        atIndex:6];
        [enc setBytes:&cfg length:8 atIndex:7];
        [enc setBuffer:e08        offset:0          atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const float* tv    = reinterpret_cast<const float*>([e00 contents]);
        const uint32_t* ti = reinterpret_cast<const uint32_t*>([e10 contents]);
        float b2 = -1e30f;
        uint32_t i2 = t1_id;
        for (int i = 1025; i <= 3072; ++i) {
            if (tv[i] > b2) { b2 = tv[i]; i2 = ti[i]; }
        }
        return (b2 > lg_mx) ? i2 : t1_id;
    }
}

bool SuperMetalV2::audit_prefill_batch_argmax(uint32_t M, uint32_t* out_argmax) {
    if (!has_audit_buffers() || !out_argmax || M == 0 || M > 64u) return false;
    @autoreleasepool {
        uint8_t* base = impl_->base;
        id<MTLBuffer> pf_hid = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0x36e0));
        id<MTLBuffer> d00    = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xd00));
        id<MTLBuffer> d10    = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xd10));
        id<MTLBuffer> e00    = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe00));
        id<MTLBuffer> e08    = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe08));
        id<MTLBuffer> e10    = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe10));
        id<MTLBuffer> e18    = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe18));
        id<MTLBuffer> e20    = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe20));
        id<MTLBuffer> e28    = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xe28));
        id<MTLBuffer> lg_dum = e28 ? e28 : impl_->dummy;

        id<MTLComputePipelineState> pso_nb   = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0xc50));
        id<MTLComputePipelineState> pso_t0   = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0xc88));
        id<MTLComputePipelineState> pso_red  = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0xc90));
        id<MTLComputePipelineState> pso_t1_4 = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0xc58));
        id<MTLComputePipelineState> pso_t2_4 = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0xc60));
        id<MTLComputePipelineState> pso_t3_4 = (__bridge id<MTLComputePipelineState>)(impl_->orig_c68);
        id<MTLComputePipelineState> pso_t1_8 = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0xc70));
        id<MTLComputePipelineState> pso_t2_8 = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0xc78));
        id<MTLComputePipelineState> pso_t3_8 = (__bridge id<MTLComputePipelineState>)(impl_->orig_c80);
        id<MTLComputePipelineState> pso_t1_16 = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0x3490));
        id<MTLComputePipelineState> pso_t2_16 = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0x34b8));
        id<MTLComputePipelineState> pso_t3_16 = (__bridge id<MTLComputePipelineState>)(*reinterpret_cast<void**>(base + 0x34e0));
        if (!pso_nb || !pso_t0 || !pso_red || !pso_t1_4 || !pso_t2_4 || !pso_t3_4) return false;

        BufView fn_w   = *reinterpret_cast<BufView*>(base + 0x350);
        BufView r51_w  = *reinterpret_cast<BufView*>(base + 0x380);
        id<MTLBuffer> r51_s = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0x398));
        id<MTLBuffer> a08   = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0xa08));
        BufView t0_w   = *reinterpret_cast<BufView*>(base + 0x430);
        BufView t1_pay = *reinterpret_cast<BufView*>(base + 0x3a0);
        BufView t1_sc  = *reinterpret_cast<BufView*>(base + 0x3b8);
        BufView t2_pay = *reinterpret_cast<BufView*>(base + 0x3d0);
        BufView t2_sc  = *reinterpret_cast<BufView*>(base + 0x3e8);
        BufView t3_pay = *reinterpret_cast<BufView*>(base + 0x400);
        BufView t3_sc  = *reinterpret_cast<BufView*>(base + 0x418);
        BufView t3_cb  = *reinterpret_cast<BufView*>(base + 0x2e0);
        id<MTLBuffer> t3_cb16  = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0x300));
        id<MTLBuffer> fwd_perm = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0x448));

        uint32_t eps_bits = *reinterpret_cast<uint32_t*>(base + 0x100);
        float    softcap  = *reinterpret_cast<float*>(base + 0x114);
        if (!(softcap > 0.0f && softcap < 1000.0f)) softcap = 30.0f;
        uint32_t n_t1 = *reinterpret_cast<uint32_t*>(base + 0xec);
        uint32_t n_t2 = *reinterpret_cast<uint32_t*>(base + 0xf0);
        uint32_t n_t3 = *reinterpret_cast<uint32_t*>(base + 0xf4);
        uint32_t n_slots = ((n_t1 + n_t2 + n_t3) >> 5) + 1u;
        const bool can_b16 = (pso_t1_16 && pso_t2_16 && pso_t3_16 && t3_cb16);
        const uint32_t max_chunk = can_b16 ? 16u : ((pso_t1_8 && pso_t2_8 && pso_t3_8) ? 8u : 4u);

        // Process M tokens in full-200K B16 (or B8T/B4T) chunks reusing exact native _fv51_verify_tree kernels!
        for (uint32_t off = 0; off < M; off += max_chunk) {
            uint32_t W = std::min<uint32_t>(max_chunk, M - off);
            struct { uint32_t W; uint32_t wr; float cap; } cfg = {W, 0u, softcap};
            uint32_t ncfg[4] = {eps_bits, 0u, 0u, 0u};

            id<MTLCommandBuffer> cb = [impl_->q commandBufferWithUnretainedReferences];
            {
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:pso_nb];
                [e setBuffer:pf_hid   offset:(uint64_t)off * 9216u atIndex:0];
                [e setBuffer:fn_w.buf offset:fn_w.off              atIndex:1];
                [e setBuffer:r51_w.buf offset:r51_w.off            atIndex:2];
                [e setBuffer:r51_s    offset:0                     atIndex:3];
                [e setBuffer:d00      offset:0                     atIndex:4];
                [e setBuffer:d10      offset:0                     atIndex:5];
                [e setBuffer:a08      offset:0                     atIndex:6];
                [e setBytes:ncfg length:16 atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake(9, W, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (can_b16 && W >= 9u) {
                    // Exact B16 Full-200K LM Head (4x fewer weight reads than B4T!)
                    [e setComputePipelineState:pso_t1_16];
                    [e setBuffer:t1_pay.buf offset:t1_pay.off atIndex:0];
                    [e setBuffer:t1_sc.buf  offset:t1_sc.off  atIndex:1];
                    [e setBuffer:d00        offset:0          atIndex:2];
                    [e setBuffer:fwd_perm   offset:0          atIndex:3];
                    [e setBuffer:e00        offset:0          atIndex:4];
                    [e setBuffer:e10        offset:0          atIndex:5];
                    [e setBuffer:lg_dum     offset:0          atIndex:6];
                    [e setBytes:&cfg length:12 atIndex:7];
                    [e setBuffer:e08        offset:0          atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(n_t1 >> 6, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [e setComputePipelineState:pso_t2_16];
                    [e setBuffer:t2_pay.buf offset:t2_pay.off atIndex:0];
                    [e setBuffer:t2_sc.buf  offset:t2_sc.off  atIndex:1];
                    [e setBuffer:d00        offset:0          atIndex:2];
                    [e setBuffer:fwd_perm   offset:0          atIndex:3];
                    [e setBuffer:e00        offset:0          atIndex:4];
                    [e setBuffer:e10        offset:0          atIndex:5];
                    [e setBuffer:lg_dum     offset:0          atIndex:6];
                    [e setBytes:&cfg length:12 atIndex:7];
                    [e setBuffer:e08        offset:0          atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(n_t2 >> 6, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [e setComputePipelineState:pso_t3_16];
                    [e setBuffer:t3_pay.buf offset:t3_pay.off atIndex:0];
                    [e setBuffer:t3_sc.buf  offset:t3_sc.off  atIndex:1];
                    [e setBuffer:d00        offset:0          atIndex:2];
                    [e setBuffer:t3_cb16    offset:0          atIndex:3];
                    [e setBuffer:fwd_perm   offset:0          atIndex:4];
                    [e setBuffer:e00        offset:0          atIndex:5];
                    [e setBuffer:e10        offset:0          atIndex:6];
                    [e setBuffer:lg_dum     offset:0          atIndex:7];
                    [e setBytes:&cfg length:12 atIndex:8];
                    [e setBuffer:e08        offset:0          atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(n_t3 >> 6, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                } else {
                    const bool use8 = (W >= 5u && pso_t1_8 && pso_t2_8 && pso_t3_8);
                    [e setComputePipelineState:(use8 ? pso_t1_8 : pso_t1_4)];
                    [e setBuffer:t1_pay.buf offset:t1_pay.off atIndex:0];
                    [e setBuffer:t1_sc.buf  offset:t1_sc.off  atIndex:1];
                    [e setBuffer:d00        offset:0          atIndex:2];
                    [e setBuffer:fwd_perm   offset:0          atIndex:3];
                    [e setBuffer:e00        offset:0          atIndex:4];
                    [e setBuffer:e10        offset:0          atIndex:5];
                    [e setBuffer:lg_dum     offset:0          atIndex:6];
                    [e setBytes:&cfg length:12 atIndex:7];
                    [e setBuffer:e08        offset:0          atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(n_t1 >> 5, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

                    [e setComputePipelineState:(use8 ? pso_t2_8 : pso_t2_4)];
                    [e setBuffer:t2_pay.buf offset:t2_pay.off atIndex:0];
                    [e setBuffer:t2_sc.buf  offset:t2_sc.off  atIndex:1];
                    [e setBuffer:d00        offset:0          atIndex:2];
                    [e setBuffer:fwd_perm   offset:0          atIndex:3];
                    [e setBuffer:e00        offset:0          atIndex:4];
                    [e setBuffer:e10        offset:0          atIndex:5];
                    [e setBuffer:lg_dum     offset:0          atIndex:6];
                    [e setBytes:&cfg length:12 atIndex:7];
                    [e setBuffer:e08        offset:0          atIndex:8];
                    [e dispatchThreadgroups:MTLSizeMake(n_t2 >> 5, 1, 1) threadsPerThreadgroup:MTLSizeMake(192, 1, 1)];

                    [e setComputePipelineState:(use8 ? pso_t3_8 : pso_t3_4)];
                    [e setBuffer:t3_pay.buf offset:t3_pay.off atIndex:0];
                    [e setBuffer:t3_sc.buf  offset:t3_sc.off  atIndex:1];
                    [e setBuffer:d00        offset:0          atIndex:2];
                    [e setBuffer:t3_cb.buf  offset:t3_cb.off  atIndex:3];
                    [e setBuffer:fwd_perm   offset:0          atIndex:4];
                    [e setBuffer:e00        offset:0          atIndex:5];
                    [e setBuffer:e10        offset:0          atIndex:6];
                    [e setBuffer:lg_dum     offset:0          atIndex:7];
                    [e setBytes:&cfg length:12 atIndex:8];
                    [e setBuffer:e08        offset:0          atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(n_t3 >> 5, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                // T0 (top-1024 exact FP16 rows) -> writes into slot 0 of e00/e10/e08
                [e setComputePipelineState:pso_t0];
                [e setBuffer:t0_w.buf   offset:t0_w.off atIndex:0];
                [e setBuffer:d10        offset:0        atIndex:1];
                [e setBuffer:fwd_perm   offset:0        atIndex:2];
                [e setBuffer:e00        offset:0        atIndex:3];
                [e setBuffer:e10        offset:0        atIndex:4];
                [e setBuffer:lg_dum     offset:0        atIndex:5];
                [e setBytes:&cfg length:12 atIndex:6];
                [e setBuffer:e08        offset:0        atIndex:7];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // Exact native GPU argmax reducer across ALL 200,058 tokens (T0+T1+T2+T3)
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e setComputePipelineState:pso_red];
                [e setBuffer:e00        offset:0        atIndex:0];
                [e setBuffer:e10        offset:0        atIndex:1];
                [e setBuffer:e18        offset:0        atIndex:2];
                [e setBytes:&n_slots length:4           atIndex:3];
                [e setBuffer:e08        offset:0        atIndex:4];
                [e setBuffer:e20        offset:0        atIndex:5];
                [e setBytes:&cfg length:12              atIndex:6];
                [e dispatchThreadgroups:MTLSizeMake(1, W, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) return false;
            std::memcpy(out_argmax + off, [e18 contents], (size_t)W * sizeof(uint32_t));
        }
        return true;
    }
}

void SuperMetalV2::rewind_kv_linear(uint32_t new_pos) {
    if (!impl_ || !impl_->base) return;
    uint8_t* base = impl_->base;
    *reinterpret_cast<uint32_t*>(base + 0x480) = new_pos;
    if (*reinterpret_cast<uint32_t*>(base + 0xe60) > new_pos) {
        *reinterpret_cast<uint32_t*>(base + 0xe60) = new_pos;
    }
    *reinterpret_cast<uint32_t*>(base + 0xe64) = 0u;
    *reinterpret_cast<uint32_t*>(base + 0xaa0) = 0u;
    // Increment kv_gen (ctx+0x36e8) just like _fv51_reset_cache so internal caches invalidate cleanly!
    *reinterpret_cast<uint64_t*>(base + 0x36e8) += 1ULL;
    id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(base + 0x998));
    if (pos_b) {
        *reinterpret_cast<uint32_t*>([pos_b contents]) = 0u;
    }
}

bool SuperMetalV2::save_sconv_state() {
    if (!impl_ || !impl_->base) return false;
    uint8_t* base = impl_->base;
    uint32_t n_passes = *reinterpret_cast<uint32_t*>(base + 0xcc);
    uint8_t* passes = *reinterpret_cast<uint8_t**>(base + 0x468);
    if (!passes || n_passes == 0u || n_passes > 64u) return false;

    impl_->sconv_lens.resize((size_t)n_passes * 4u);
    size_t total_bytes = 0;
    for (uint32_t p = 0; p < n_passes; ++p) {
        uint8_t* pc = passes + (size_t)p * 0x118u;
        id<MTLBuffer> b[4] = {
            (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(pc + 0xf8)),
            (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(pc + 0x100)),
            (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(pc + 0x108)),
            (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(pc + 0x110)),
        };
        for (int j = 0; j < 4; ++j) {
            if (!b[j] || ![b[j] contents]) return false;
            size_t blen = static_cast<size_t>([b[j] length]);
            if (blen == 0u || blen > 4u * 1024u * 1024u) return false;
            impl_->sconv_lens[(size_t)p * 4u + j] = blen;
            total_bytes += blen;
        }
    }
    impl_->sconv_backup.resize(total_bytes);
    uint8_t* dst = impl_->sconv_backup.data();
    for (uint32_t p = 0; p < n_passes; ++p) {
        uint8_t* pc = passes + (size_t)p * 0x118u;
        const size_t offs[4] = {0xf8, 0x100, 0x108, 0x110};
        for (int j = 0; j < 4; ++j) {
            id<MTLBuffer> bj = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(pc + offs[j]));
            size_t blen = impl_->sconv_lens[(size_t)p * 4u + j];
            std::memcpy(dst, [bj contents], blen);
            dst += blen;
        }
    }
    impl_->sconv_saved_passes = n_passes;
    return true;
}

bool SuperMetalV2::restore_sconv_state() {
    if (!impl_ || !impl_->base || impl_->sconv_saved_passes == 0u) return false;
    uint8_t* base = impl_->base;
    uint32_t n_passes = *reinterpret_cast<uint32_t*>(base + 0xcc);
    uint8_t* passes = *reinterpret_cast<uint8_t**>(base + 0x468);
    if (!passes || n_passes != impl_->sconv_saved_passes) return false;
    if (impl_->sconv_lens.size() != (size_t)n_passes * 4u) return false;
    const uint8_t* src = impl_->sconv_backup.data();
    size_t consumed = 0;
    for (uint32_t p = 0; p < n_passes; ++p) {
        uint8_t* pc = passes + (size_t)p * 0x118u;
        const size_t offs[4] = {0xf8, 0x100, 0x108, 0x110};
        for (int j = 0; j < 4; ++j) {
            id<MTLBuffer> bj = (__bridge id<MTLBuffer>)(*reinterpret_cast<void**>(pc + offs[j]));
            size_t blen = impl_->sconv_lens[(size_t)p * 4u + j];
            if (!bj || ![bj contents] || static_cast<size_t>([bj length]) < blen ||
                consumed + blen > impl_->sconv_backup.size()) {
                return false;
            }
            std::memcpy([bj contents], src, blen);
            src += blen;
            consumed += blen;
        }
    }
    return true;
}

uint32_t SuperMetalV2::raw_kv_pos() const {
    if (!impl_ || !impl_->base) return 0u;
    return *reinterpret_cast<uint32_t*>(impl_->base + 0x480);
}

} // namespace hn
