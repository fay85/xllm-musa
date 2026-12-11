/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once
// MLU590 (mtp_592) dual-IO (io0/io1) + WRAM MAP16 + LT outer-product
// primitives.
#include "kernels/mlu/bangc/src/gdn/gdn_common.h"

namespace gdn592 {

constexpr int kDim = 128;
constexpr int kStateElems = kDim * kDim;  // 16384
constexpr int kWramBytes = 512 * 1024;
constexpr int kLtCount = 16;
constexpr int kLtStride = kWramBytes / kLtCount;  // 32768
constexpr int kRowsPerLt = 4;
constexpr int kLtChunkF32 = kRowsPerLt * kDim * sizeof(float);  // 2048

__mlu_func__ __attribute__((always_inline)) void
row_sums_f32(float* dst, const float* src, int rows, int width = kDim) {
  for (int i = 0; i < rows; ++i) {
    asm volatile("sum.nram.f32 [%0], [%1], %2;" ::"r"(dst + i),
                 "r"(src + i * width),
                 "r"(width)
                 : "memory");
  }
}

__mlu_func__ __attribute__((always_inline)) float scalar_exp_592(float x) {
  if (x < -100.0f) return 0.0f;
  const float exponent = x * GDN_LOG2E;
  float out;
  asm("pow2.gpr.f32 %0, %1;" : "=r"(out) : "r"(exponent));
  return out;
}

__mlu_func__ __attribute__((always_inline)) float scalar_softplus_592(float x) {
  if (x > 20.0f) return x;
  if (x < -88.0f) return 0.0f;
  constexpr float kLn2 = 0.6931471805599453f;
  const float sum = 1.0f + scalar_exp_592(x);
  float log2_sum;
  asm("log2.gpr.f32 %0, %1;" : "=r"(log2_sum) : "r"(sum));
  return log2_sum * kLn2;
}

__mlu_func__ __attribute__((always_inline)) float scalar_sigmoid_592(float x) {
  const float neg_x = -x;
  if (neg_x > 88.0f) return 0.0f;
  if (neg_x < -88.0f) return 1.0f;
  return 1.0f / (1.0f + scalar_exp_592(neg_x));
}

__mlu_func__ __attribute__((always_inline)) void compute_gates_592(
    float& decay,
    float& beta,
    bfloat16_t a_val,
    bfloat16_t b_val,
    float dt_bias_f32,
    float neg_exp_a_f32) {
  const float x = bf16_to_f32_scalar(a_val) + dt_bias_f32;
  const float sp = scalar_softplus_592(x);
  decay = scalar_exp_592(neg_exp_a_f32 * sp);
  beta = scalar_sigmoid_592(bf16_to_f32_scalar(b_val));
}

__mlu_func__ __attribute__((always_inline)) void compute_gates_with_inv_592(
    float& decay,
    float& inv_decay,
    float& beta,
    bfloat16_t a_val,
    bfloat16_t b_val,
    float dt_bias_f32,
    float neg_exp_a_f32) {
  const float x = bf16_to_f32_scalar(a_val) + dt_bias_f32;
  const float sp = scalar_softplus_592(x);
  const float g = neg_exp_a_f32 * sp;
  decay = scalar_exp_592(g);
  inv_decay = (decay > 1e-3f) ? scalar_exp_592(-g) : 1.0f;
  beta = scalar_sigmoid_592(bf16_to_f32_scalar(b_val));
}

// LT projection: dst[m, n] = s * (src[m, k] @ wram_s[n, k]^T), where wram_s is
// MAP16.
__mlu_func__ __attribute__((always_inline)) void conv_mul_scalar_f32(
    float* dst,
    const float* src,
    const float* wram_s,
    float s,
    int m,
    int k,
    int n) {
  asm volatile(
      "conv.nram.rn.f32.f32.f32 [%[dst]], [%[src]], [%[kernel]], %[k], "
      "1, %[m], 1, 1, 1, 1, %[n], .mul.scalar(%[s]);"
      :
      : [dst] "r"(dst),
        [src] "r"(src),
        [kernel] "r"(wram_s),
        [k] "r"(k),
        [m] "r"(m),
        [n] "r"(n),
        [s] "r"(s)
      : "memory");
}

// LT plain projection: dst[m, n] = src[m, k] @ wram_s[n, k]^T (no scalar mul).
__mlu_func__ __attribute__((always_inline)) void conv_plain_f32(
    float* dst,
    const float* src,
    const float* wram_s,
    int m,
    int k,
    int n) {
  asm volatile(
      "conv.nram.rn.f32.f32.f32 [%[dst]], [%[src]], [%[kernel]], %[k], "
      "1, %[m], 1, 1, 1, 1, %[n];"
      :
      : [dst] "r"(dst),
        [src] "r"(src),
        [kernel] "r"(wram_s),
        [k] "r"(k),
        [m] "r"(m),
        [n] "r"(n)
      : "memory");
}

// LT fused outer-product + decay: dst = decay * (s_src + delta_div @ k_wram^T).
__mlu_func__ __attribute__((always_inline)) void conv_outer_add_mul_f32(
    float* dst,
    const float* delta_div,
    const float* k_wram,
    int m,
    const float* s_src,
    float decay) {
  asm volatile(
      "conv.nram.rn.f32.f32.f32 [%[dst]], [%[src]], [%[flt]], 1, "
      "1, %[m], 1, 1, 1, 1, 128, .add.partial([%[part]]), .mul.scalar(%[sc]);"
      :
      : [dst] "r"(dst),
        [src] "r"(delta_div),
        [flt] "r"(k_wram),
        [m] "r"(m),
        [part] "r"(s_src),
        [sc] "r"(decay)
      : "memory");
}

// LT outer-product + add: dst = s_scaled + delta @ k_wram^T.
__mlu_func__ __attribute__((always_inline)) void conv_outer_add_only_f32(
    float* dst,
    const float* delta,
    const float* k_wram,
    int m,
    const float* s_scaled) {
  asm volatile(
      "conv.nram.rn.f32.f32.f32 [%[dst]], [%[src]], [%[flt]], 1, "
      "1, %[m], 1, 1, 1, 1, 128, .add.partial([%[part]]);"
      :
      : [dst] "r"(dst),
        [src] "r"(delta),
        [flt] "r"(k_wram),
        [m] "r"(m),
        [part] "r"(s_scaled)
      : "memory");
}

// LT pure outer-product (for cold start S0 == 0): dst = delta @ k_wram^T.
__mlu_func__ __attribute__((always_inline)) void conv_outer_only_f32(
    float* dst,
    const float* delta,
    const float* k_wram,
    int m) {
  asm volatile(
      "conv.nram.rn.f32.f32.f32 [%[dst]], [%[src]], [%[flt]], 1, "
      "1, %[m], 1, 1, 1, 1, 128;"
      :
      : [dst] "r"(dst), [src] "r"(delta), [flt] "r"(k_wram), [m] "r"(m)
      : "memory");
}

// Direct GDRAM -> WRAM MAP16 load of `Heads` contiguous FP32 heads (each TileV
// x 128) on IO0.
template <int Heads, int TileV>
__mlu_func__ __attribute__((always_inline)) void load_state_map16_f32(
    float* wram_dst,
    const float* state_g) {
  constexpr int kVBlocks = (TileV < 64) ? 1 : (TileV / 64);
  constexpr int kActiveLts = (TileV < 64) ? (TileV / kRowsPerLt) : kLtCount;
  __memcpy_io0_async(wram_dst,
                     state_g,
                     kLtChunkF32,
                     GDRAM2WRAM,
                     kLtStride,
                     kActiveLts - 1,
                     kLtChunkF32,
                     Heads * kVBlocks - 1,
                     kLtChunkF32,
                     kActiveLts - 1,
                     kLtChunkF32 * kActiveLts,
                     Heads * kVBlocks - 1);
}

// Direct GDRAM -> WRAM MAP16 load of `Heads` contiguous FP32 heads on IO1 (for
// dual-port wave-0 fill!).
template <int Heads, int TileV>
__mlu_func__ __attribute__((always_inline)) void load_state_map16_io1_f32(
    float* wram_dst,
    const float* state_g) {
  constexpr int kVBlocks = (TileV < 64) ? 1 : (TileV / 64);
  constexpr int kActiveLts = (TileV < 64) ? (TileV / kRowsPerLt) : kLtCount;
  __memcpy_io1_async(wram_dst,
                     state_g,
                     kLtChunkF32,
                     GDRAM2WRAM,
                     kLtStride,
                     kActiveLts - 1,
                     kLtChunkF32,
                     Heads * kVBlocks - 1,
                     kLtChunkF32,
                     kActiveLts - 1,
                     kLtChunkF32 * kActiveLts,
                     Heads * kVBlocks - 1);
}

// Unpack 1 FP32 head (TileV x 128) from WRAM MAP16 -> NRAM contiguous on MV
// queue. Split across the 256 KiB half-WRAM boundary (LT 0..7 and LT 8..15) for
// full MLU590 MV bandwidth!
template <int TileV>
__mlu_func__ __attribute__((always_inline)) void unpack_state_map16_f32(
    float* nram_dst,
    const float* wram_src) {
  constexpr int kVBlocks = (TileV < 64) ? 1 : (TileV / 64);
  constexpr int kHalfLts = (TileV < 64) ? (TileV / kRowsPerLt) : (kLtCount / 2);
  __memcpy_async(nram_dst,
                 wram_src,
                 kLtChunkF32,
                 WRAM2NRAM,
                 kLtChunkF32,
                 kHalfLts - 1,
                 kLtChunkF32 * kLtCount,
                 kVBlocks - 1,
                 kLtStride,
                 kHalfLts - 1,
                 kLtChunkF32,
                 kVBlocks - 1);
  if constexpr (TileV >= 64) {
    __memcpy_async(nram_dst + 32 * kDim,
                   wram_src + (kWramBytes / 2) / sizeof(float),
                   kLtChunkF32,
                   WRAM2NRAM,
                   kLtChunkF32,
                   kLtCount / 2 - 1,
                   kLtChunkF32 * kLtCount,
                   kVBlocks - 1,
                   kLtStride,
                   kLtCount / 2 - 1,
                   kLtChunkF32,
                   kVBlocks - 1);
  }
}

// Pack 1 FP32 head (TileV x 128) from NRAM contiguous -> WRAM MAP16 on MV
// queue.
template <int TileV>
__mlu_func__ __attribute__((always_inline)) void pack_state_map16_f32(
    float* wram_dst,
    const float* nram_src) {
  constexpr int kVBlocks = (TileV < 64) ? 1 : (TileV / 64);
  __memcpy_async(wram_dst,
                 nram_src,
                 kLtChunkF32,
                 NRAM2WRAM,
                 kLtStride,
                 kLtCount / 2 - 1,
                 kLtChunkF32,
                 kVBlocks - 1,
                 kLtChunkF32,
                 kLtCount / 2 - 1,
                 kLtChunkF32 * kLtCount,
                 kVBlocks - 1);
  if constexpr (TileV >= 64) {
    __memcpy_async(wram_dst + (kWramBytes / 2) / sizeof(float),
                   nram_src + 32 * kDim,
                   kLtChunkF32,
                   NRAM2WRAM,
                   kLtStride,
                   kLtCount / 2 - 1,
                   kLtChunkF32,
                   kVBlocks - 1,
                   kLtChunkF32,
                   kLtCount / 2 - 1,
                   kLtChunkF32 * kLtCount,
                   kVBlocks - 1);
  }
}

__mlu_func__ __attribute__((always_inline)) void mark_io1_lock(int lid,
                                                               bool& pending) {
  asm volatile("sync.p.io1 %0;" ::"r"(lid) : "memory");
  pending = true;
}

__mlu_func__ __attribute__((always_inline)) void mark_io0_lock(int lid,
                                                               bool& pending) {
  asm volatile("sync.p.io0 %0;" ::"r"(lid) : "memory");
  pending = true;
}

__mlu_func__ __attribute__((always_inline)) void wait_io1_lock_mv(
    int lid,
    bool& pending) {
  if (pending) {
    pending = false;
    asm volatile("sync.v.mv %0;" ::"r"(lid) : "memory");
  }
}

__mlu_func__ __attribute__((always_inline)) void wait_io1_lock_io0(
    int lid,
    bool& pending) {
  if (pending) {
    pending = false;
    asm volatile("sync.v.io0 %0;" ::"r"(lid) : "memory");
  }
}

__mlu_func__ __attribute__((always_inline)) void wait_io1_lock_comp(
    int lid,
    bool& pending,
    float* wram_dummy,
    const float* dummy_nram) {
  if (pending) {
    pending = false;
    asm volatile("sync.v.mv %0;" ::"r"(lid) : "memory");
    __memcpy_async(wram_dummy, dummy_nram, 64, NRAM2WRAM);
    __sync_io0_io1_move_compute<false,
                                false,
                                true,
                                false,
                                false,
                                false,
                                false,
                                true>();
  }
}

// Load 128-channel BF16 conv_w [128, 4] -> FP32 [4, 128] using NRAM scratch
// (win_f32 >= 512 floats).
__mlu_func__ __attribute__((always_inline)) void unpack_conv_w_128x4(
    float* cw_dst,
    const bfloat16_t* cw_bf16_nram,
    float* tmp_512) {
  __bang_bfloat162float(tmp_512, const_cast<bfloat16_t*>(cw_bf16_nram), 512);
  __sync_compute();
  __bang_transpose(cw_dst, tmp_512, 128, 4);
  __sync_move();
}

// Compute 1-token causal conv1d + SiLU on 4x128 BF16 window -> 128 FP32 dst.
__mlu_func__ __attribute__((always_inline)) void conv1d_silu_1tok_f32(
    float* dst,
    const bfloat16_t* win_4x128,
    const float* cw_4x128,
    float* win_f32_512,
    float* tmp_128) {
  __bang_bfloat162float(win_f32_512, const_cast<bfloat16_t*>(win_4x128), 512);
  __bang_mul(dst, win_f32_512, const_cast<float*>(cw_4x128), 128);
  __bang_fusion(FUSION_FMA,
                dst,
                win_f32_512 + 128,
                const_cast<float*>(cw_4x128) + 128,
                dst,
                128,
                128);
  __bang_fusion(FUSION_FMA,
                dst,
                win_f32_512 + 256,
                const_cast<float*>(cw_4x128) + 256,
                dst,
                128,
                128);
  __bang_fusion(FUSION_FMA,
                dst,
                win_f32_512 + 384,
                const_cast<float*>(cw_4x128) + 384,
                dst,
                128,
                128);
  vec_silu_fast_f32(dst, dst, tmp_128, 128);
}

// Compute Gated RMSNorm (FP32 o_f32 -> BF16 out_bf16) using precomputed zg =
// gate_act(z) * norm_w.
__mlu_func__ __attribute__((always_inline)) void gated_rmsnorm_128_bf16(
    bfloat16_t* out_bf16,
    float* o_f32,
    const float* zg_f32,
    float* tmp_128,
    float* sum_slot) {
  __bang_square(tmp_128, o_f32, 128);
  row_sums_f32(sum_slot, tmp_128, 1, 128);
  __sync_compute();
  const float rms_inv =
      1.0f / sqrtf(__load_nram(sum_slot) * (1.0f / 128.0f) + GDN_EPS);
  __bang_mul_scalar(o_f32, o_f32, rms_inv, 128);
  __bang_mul(o_f32, o_f32, const_cast<float*>(zg_f32), 128);
  __bang_float2bfloat16_rn(out_bf16, o_f32, 128);
}

}  // namespace gdn592

// Async parallel weight load on IO0 into disjoint 512B NRAM staging (zero sync
// stalls!) w_raw_prolog layout: [0..127]=norm_w, [128..191]=A_log,
// [192..255]=dt_bias
__mlu_func__ inline void issue_weights_io0_async(float* norm_w_f32,
                                                 float* neg_exp_a_cache,
                                                 float* dt_bias_cache,
                                                 bfloat16_t* w_raw_prolog,
                                                 const void* norm_w,
                                                 const void* A_log,
                                                 const void* dt_bias,
                                                 int Hv,
                                                 int norm_is_f32,
                                                 int a_is_f32,
                                                 int dt_is_f32) {
  if (norm_is_f32) {
    __memcpy_io0_async(norm_w_f32, norm_w, 128 * sizeof(float), GDRAM2NRAM);
  } else {
    __memcpy_io0_async(
        w_raw_prolog, norm_w, 128 * sizeof(bfloat16_t), GDRAM2NRAM);
  }
  if (a_is_f32) {
    __memcpy_io0_async(
        neg_exp_a_cache, A_log, (size_t)Hv * sizeof(float), GDRAM2NRAM);
  } else {
    __memcpy_io0_async(
        w_raw_prolog + 128, A_log, (size_t)Hv * sizeof(bfloat16_t), GDRAM2NRAM);
  }
  if (dt_is_f32) {
    __memcpy_io0_async(
        dt_bias_cache, dt_bias, (size_t)Hv * sizeof(float), GDRAM2NRAM);
  } else {
    __memcpy_io0_async(w_raw_prolog + 192,
                       dt_bias,
                       (size_t)Hv * sizeof(bfloat16_t),
                       GDRAM2NRAM);
  }
}

// Convert loaded weights + compute -exp(A_log[h]) strictly for [hv_lo, hv_hi)
// Overlaps 100% with prefetch_job(0) 64 KiB state HBM load!
__mlu_func__ inline void finalize_weights_f32(float* norm_w_f32,
                                              float* neg_exp_a_cache,
                                              float* dt_bias_cache,
                                              const bfloat16_t* w_raw_prolog,
                                              int hv_lo,
                                              int hv_hi,
                                              int norm_is_f32,
                                              int a_is_f32,
                                              int dt_is_f32) {
  if (!norm_is_f32) {
    __bang_bfloat162float(
        norm_w_f32, const_cast<bfloat16_t*>(w_raw_prolog), 128);
  }
  const bfloat16_t* a_raw = w_raw_prolog + 128;
  const bfloat16_t* dt_raw = w_raw_prolog + 192;
  for (int h = hv_lo; h < hv_hi; ++h) {
    float a_val = a_is_f32 ? neg_exp_a_cache[h] : bf16_to_f32_scalar(a_raw[h]);
    neg_exp_a_cache[h] = -gdn592::scalar_exp_592(a_val);
    if (!dt_is_f32) {
      dt_bias_cache[h] = bf16_to_f32_scalar(dt_raw[h]);
    }
  }
  if (!norm_is_f32) {
    __sync_compute();
  }
}
