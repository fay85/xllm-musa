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
#include <bang.h>
#include <math.h>
#include <stdint.h>

#define GDN_LOG2E 1.44269504088896340736f
#define GDN_INV_SQRT_128 0.08838834764831844788f
#define GDN_EPS 1e-6f

#define GDN_GATE_SIGMOID 0
#define GDN_GATE_SILU 1

#define GDN_WDTYPE_A_F32 1
#define GDN_WDTYPE_DT_F32 2
#define GDN_WDTYPE_NORM_F32 4

// Exact BF16 -> FP32 scalar conversion (IEEE 754 bit shift)
__mlu_func__ inline float bf16_to_f32_scalar(bfloat16_t v) {
  uint16_t raw = *reinterpret_cast<const uint16_t*>(&v);
  uint32_t bits = static_cast<uint32_t>(raw) << 16;
  float out;
  __builtin_memcpy(&out, &bits, sizeof(float));
  return out;
}

// Native BF16 or FP32 scalar weight load from GDRAM
__mlu_func__ inline float load_weight_scalar_f32(const void* ptr,
                                                 int idx,
                                                 int is_f32) {
  if (is_f32) {
    return __load_gdram(reinterpret_cast<const float*>(ptr) + idx);
  }
  return bf16_to_f32_scalar(
      __load_gdram(reinterpret_cast<const bfloat16_t*>(ptr) + idx));
}

// Native BF16 or FP32 vector weight load from GDRAM into FP32 NRAM (race-free
// with explicit sync)
__mlu_func__ inline void load_weight_vec_f32(float* dst_f32,
                                             bfloat16_t* scratch_bf16,
                                             const void* src,
                                             int offset,
                                             int count,
                                             int pad_count,
                                             int is_f32) {
  if (is_f32) {
    if (pad_count > count) {
      __bang_write_value(dst_f32, pad_count, 0.0f);
      __sync_compute();
    }
    __memcpy(dst_f32,
             reinterpret_cast<const float*>(src) + offset,
             (size_t)count * sizeof(float),
             GDRAM2NRAM);
  } else {
    if (pad_count > count) {
      __bang_write_value(scratch_bf16, pad_count, (bfloat16_t)0.0f);
      __sync_compute();
    }
    __memcpy(scratch_bf16,
             reinterpret_cast<const bfloat16_t*>(src) + offset,
             (size_t)count * sizeof(bfloat16_t),
             GDRAM2NRAM);
    __bang_bfloat162float(dst_f32, scratch_bf16, pad_count);
  }
}

// Fast accurate vector sigmoid(x) = 1 / (1 + 2^(-x * log2e)) in FP32
__mlu_func__ inline void vec_sigmoid_f32(float* dst,
                                         const float* src,
                                         float* tmp,
                                         int n) {
  __bang_mul_scalar(tmp, const_cast<float*>(src), -GDN_LOG2E, n);
  __bang_mineq_scalar(tmp, tmp, 80.0f, n);
  __bang_maxeq_scalar(tmp, tmp, -80.0f, n);
  __bang_pow2(tmp, tmp, n);
  __bang_add_scalar(tmp, tmp, 1.0f, n);
  __bang_recip(dst, tmp, n);
}

// Fast accurate vector silu(x) = x * sigmoid(x) in FP32
__mlu_func__ inline void vec_silu_f32(float* dst,
                                      const float* src,
                                      float* tmp,
                                      int n) {
  vec_sigmoid_f32(tmp, src, tmp, n);
  __bang_mul(dst, const_cast<float*>(src), tmp, n);
}

// Hardware SFU sigmoid & silu (1-2 ops instead of 6-7 ops! Safe for BF16-cast
// Q/K/V & Z-gate: hardware sigmoid clamps at +/-7.75 with max err 0.0004 <<
// 0.0078 BF16 ULP!)
__mlu_func__ inline void vec_sigmoid_fast_f32(float* dst,
                                              const float* src,
                                              int n) {
  __bang_active_sigmoid(dst, const_cast<float*>(src), n);
}

__mlu_func__ inline void vec_silu_fast_f32(float* dst,
                                           const float* src,
                                           float* tmp,
                                           int n) {
  __bang_active_sigmoid(tmp, const_cast<float*>(src), n);
  __bang_mul(dst, const_cast<float*>(src), tmp, n);
}

template <int GATE_TYPE>
__mlu_func__ inline void vec_output_gate_fast_f32(float* dst,
                                                  const float* src,
                                                  float* tmp,
                                                  int n) {
  if (GATE_TYPE == GDN_GATE_SILU) {
    vec_silu_fast_f32(dst, src, tmp, n);
  } else {
    vec_sigmoid_fast_f32(dst, src, n);
  }
}

template <int GATE_TYPE>
__mlu_func__ inline void vec_output_gate_exact_f32(float* dst,
                                                   const float* src,
                                                   float* tmp,
                                                   int n) {
  if (GATE_TYPE == GDN_GATE_SILU) {
    vec_silu_f32(dst, src, tmp, n);
  } else {
    vec_sigmoid_f32(dst, src, tmp, n);
  }
}

// Vectorized exact beta = sigmoid(b) and decay = exp(-exp(A_log) * softplus(a +
// dt_bias)) for up to n_pad (e.g. 64, 64B-aligned) elements in ONE vector pass
// (zero scalar expf/logf!).
__mlu_func__ inline void compute_beta_decay_vec_f32(float* beta_out,
                                                    float* decay_out,
                                                    const bfloat16_t* b_bf16,
                                                    const bfloat16_t* a_bf16,
                                                    float neg_exp_A_log,
                                                    float dt_bias_val,
                                                    float* tmp1,
                                                    float* tmp2,
                                                    int n_pad) {
  __bang_bfloat162float(tmp1, const_cast<bfloat16_t*>(b_bf16), n_pad);
  vec_sigmoid_f32(beta_out, tmp1, tmp2, n_pad);

  __bang_bfloat162float(tmp1, const_cast<bfloat16_t*>(a_bf16), n_pad);
  __bang_add_scalar(tmp1, tmp1, dt_bias_val, n_pad);
  // Overflow-free exact softplus: max(x, 0) + log(1 + exp(-|x|))
  __bang_maxeq_scalar(tmp2, tmp1, 0.0f, n_pad);
  __bang_abs(tmp1, tmp1, n_pad);
  __bang_mul_scalar(tmp1, tmp1, -GDN_LOG2E, n_pad);
  __bang_maxeq_scalar(tmp1, tmp1, -80.0f, n_pad);
  __bang_pow2(tmp1, tmp1, n_pad);
  __bang_add_scalar(tmp1, tmp1, 1.0f, n_pad);
  __bang_log(tmp1, tmp1, n_pad);
  __bang_add(tmp1, tmp2, tmp1, n_pad);
  // g = -exp(A_log) * softplus, decay = exp(g) = pow2(max(g * LOG2E, -120))
  __bang_mul_scalar(tmp1, tmp1, neg_exp_A_log * GDN_LOG2E, n_pad);
  __bang_maxeq_scalar(tmp1, tmp1, -120.0f, n_pad);
  __bang_pow2(decay_out, tmp1, n_pad);
}

// Hardware-accelerated FP32 sum of 128 elements in NRAM (replaces 32-iter
// scalar loop!)
__mlu_func__ inline float sum_128_f32(const float* src) {
  return __bang_sum(const_cast<float*>(src), 128);
}

// High-bandwidth race-free bit-exact conv cache update executed AFTER
// __sync_all_ipu(). Uses wide channel chunks (up to 10240 BF16 = 20 KiB per
// transfer!) instead of 256B chunks! Requires nram_buf >= 64 KiB (32768 BF16
// elements, e.g. reuse S_buf[0]).
__mlu_func__ inline void update_conv_cache_fast(
    bfloat16_t* __restrict__ conv_cache,
    const bfloat16_t* __restrict__ qkv,
    const int32_t* __restrict__ starts,
    const int64_t* __restrict__ conv_indices,
    const int32_t* __restrict__ accepted,
    const int8_t* __restrict__ initial,
    int B,
    int fixed_q,
    int is_verify,
    int C,
    int64_t qkv_stride,
    int64_t conv_stride0,
    bfloat16_t* __restrict__ nram_buf,  // >= 32768 BF16 (64 KiB)
    int tid,
    int tdim) {
  // Choose chunks_per_req so total_blocks >= 32 (full core utilization) while
  // each chunk is as wide as possible and 3 * chunk_w <= 32768 BF16 (max
  // chunk_w <= 10240 BF16 = 20 KiB, fits 3 rows = 60 KiB!).
  int chunks_per_req = (tdim + B - 1) / B;
  if (chunks_per_req < 1) chunks_per_req = 1;
  // Ensure C % chunks_per_req == 0 or handle tail cleanly: pick chunk_w as
  // multiple of 128
  int num_128 = C >> 7;
  int blocks_per_chunk = (num_128 + chunks_per_req - 1) / chunks_per_req;
  int chunk_w = blocks_per_chunk << 7;
  if (chunk_w > 10240) chunk_w = 10240;  // 3 * 10240 * 2B = 60 KiB <= 64 KiB
  chunks_per_req = (C + chunk_w - 1) / chunk_w;

  int total_tasks = B * chunks_per_req;

  for (int idx = tid; idx < total_tasks; idx += tdim) {
    int req = idx / chunks_per_req;
    int ck = idx - req * chunks_per_req;
    int ch_off = ck * chunk_w;
    int w = (ch_off + chunk_w <= C) ? chunk_w : (C - ch_off);
    size_t row_bytes = (size_t)w * sizeof(bfloat16_t);

    int seq_start, q;
    if (fixed_q > 0) {
      seq_start = req * fixed_q;
      q = fixed_q;
    } else {
      seq_start = __load_gdram(starts + req);
      q = __load_gdram(starts + req + 1) - seq_start;
    }
    int64_t cidx = __load_gdram(conv_indices + req);
    if (q <= 0 || cidx <= 0) continue;
    int32_t acc = __load_gdram(accepted + req) - 1;
    bool init_flag = (__load_gdram(initial + req) != 0);

    bfloat16_t* conv_base = conv_cache + cidx * conv_stride0 + ch_off;

    if (is_verify) {
      // Read h1, h2 (2 rows) first into nram_buf[0 .. 2*w-1]
      if (init_flag) {
        __memcpy_async(nram_buf,
                       conv_base + (int64_t)(acc + 1) * C,
                       row_bytes,
                       GDRAM2NRAM,
                       row_bytes,
                       (int64_t)C * sizeof(bfloat16_t),
                       1);
        __sync_io();
      } else {
        __bang_write_value(nram_buf, 2 * w, (bfloat16_t)0.0f);
        __sync_compute();
      }
      // Write h1, h2 to conv[0..1]
      __memcpy_async(conv_base,
                     nram_buf,
                     row_bytes,
                     NRAM2GDRAM,
                     (int64_t)C * sizeof(bfloat16_t),
                     row_bytes,
                     1);
      // Copy q rows of qkv -> conv[2 .. 2+q-1] in batches fitting in
      // nram_buf[2*w .. 32767]
      int max_q_batch = (32768 - 2 * w) / w;
      if (max_q_batch < 1) max_q_batch = 1;
      bfloat16_t* qbuf = nram_buf + 2 * w;
      for (int t0 = 0; t0 < q; t0 += max_q_batch) {
        int cnt = (t0 + max_q_batch <= q) ? max_q_batch : (q - t0);
        __memcpy(qbuf,
                 qkv + (int64_t)(seq_start + t0) * qkv_stride + ch_off,
                 row_bytes,
                 GDRAM2NRAM,
                 row_bytes,
                 qkv_stride * sizeof(bfloat16_t),
                 cnt - 1);
        __memcpy(conv_base + (int64_t)(2 + t0) * C,
                 qbuf,
                 row_bytes,
                 NRAM2GDRAM,
                 (int64_t)C * sizeof(bfloat16_t),
                 row_bytes,
                 cnt - 1);
      }
      __sync_io();
    } else {
      // Non-verify: write last 3 rows of [h0, h1, h2, qkv[0..q-1]] to
      // conv[0..2]
      if (q >= 3) {
        __memcpy(nram_buf,
                 qkv + (int64_t)(seq_start + q - 3) * qkv_stride + ch_off,
                 row_bytes,
                 GDRAM2NRAM,
                 row_bytes,
                 qkv_stride * sizeof(bfloat16_t),
                 2);
      } else {
        int need_h = 3 - q;  // 2 if q==1, 1 if q==2
        if (init_flag) {
          __memcpy_async(nram_buf,
                         conv_base + (int64_t)(acc + q) * C,
                         row_bytes,
                         GDRAM2NRAM,
                         row_bytes,
                         (int64_t)C * sizeof(bfloat16_t),
                         need_h - 1);
        } else {
          __bang_write_value(nram_buf, need_h * w, (bfloat16_t)0.0f);
          __sync_compute();
        }
        __memcpy_async(nram_buf + need_h * w,
                       qkv + (int64_t)seq_start * qkv_stride + ch_off,
                       row_bytes,
                       GDRAM2NRAM,
                       row_bytes,
                       qkv_stride * sizeof(bfloat16_t),
                       q - 1);
        __sync_io();
      }
      __memcpy(conv_base,
               nram_buf,
               row_bytes,
               NRAM2GDRAM,
               (int64_t)C * sizeof(bfloat16_t),
               row_bytes,
               2);
    }
  }
}
