/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "core/kernels/musa/deepseek_v41/v13_musa_common.cuh"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"

namespace xllm::kernel::musa {

using namespace v13_detail;

namespace {

template <typename LogitType>
__global__ void w5c_dspark_markov_local_stage1_kernel(
    const LogitType* __restrict__ local_base_logits,  // [B, V_local]
    const int64_t* __restrict__ prev_ids,             // [B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, R]
    const c10::BFloat16* __restrict__ m_head,         // [V_local, R]
    float* __restrict__ part_vals,                    // [B, kBlocks]
    int32_t* __restrict__ part_idxs,                  // [B, kBlocks]
    int64_t v_local,
    int64_t vocab_offset,
    int64_t rank_dim,
    bool fp32_logits) {
  extern __shared__ float s_emb[];
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];

  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int64_t prev = prev_ids[b];
  const c10::BFloat16* emb_row = m_embed + prev * rank_dim;
  for (int64_t d = threadIdx.x; d < rank_dim; d += blockDim.x) {
    s_emb[d] = w5l_to_f32(emb_row[d]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  const LogitType* bl_row = local_base_logits + b * v_local;
  const int64_t vec_rank = rank_dim >> 3;

  float best_v = -INFINITY;
  int32_t best_i = 0;

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8* h_vec =
        reinterpret_cast<const W5eBf16Vec8*>(m_head + v * rank_dim);
    float dot = 0.0f;
    for (int64_t c = lane; c < vec_rank; c += 32) {
      const W5eBf16Vec8 hraw = h_vec[c];
      const int64_t base = c << 3;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dot += s_emb[base + i] * w5l_to_f32(hraw.elem[i]);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
    }
    if (lane == 0) {
      const float bias_val = w5l_to_f32(w5l_to_bf16(dot));
      float total;
      if (fp32_logits) {
        total = w5l_to_f32(bl_row[v]) + bias_val;
      } else {
        total = w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bias_val));
      }
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) {
        best_v = total;
        best_i = gidx;
      }
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      const int64_t out_idx = b * static_cast<int64_t>(gridDim.x) +
                              static_cast<int64_t>(blockIdx.x);
      part_vals[out_idx] = wv;
      part_idxs[out_idx] = wi;
    }
  }
}

template <typename LogitType, int B>
__global__ void __launch_bounds__(256) w6p_dspark_markov_shared_b_kernel(
    const LogitType* __restrict__ local_base_logits,  // [B, V_local]
    const int64_t* __restrict__ prev_ids,             // [B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, 256]
    const c10::BFloat16* __restrict__ m_head,         // [V_local, 256]
    float* __restrict__ part_vals,                    // [B, kBlocks]
    int32_t* __restrict__ part_idxs,                  // [B, kBlocks]
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_emb[B][256];
  __shared__ float s_val[B][8];
  __shared__ int32_t s_idx[B][8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int64_t prev = prev_ids[b];
    s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float best_v[B];
  int32_t best_i[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    best_v[b] = -INFINITY;
    best_i[b] = 0;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8 hraw =
        reinterpret_cast<const W5eBf16Vec8*>(m_head + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = w5l_to_f32(hraw.elem[i]);

    float dot[B];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        d += s_emb[b][base + i] * hv[i];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      dot[b] = d;
    }

    if (lane == 0) {
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const float bias_val = w5l_to_f32(w5l_to_bf16(dot[b]));
        const float blv = w5l_to_f32(local_base_logits[b * v_local + v]);
        const float total = fp32_logits
                                ? (blv + bias_val)
                                : w5l_to_f32(w5l_to_bf16(blv + bias_val));
        if (total > best_v[b] || (total == best_v[b] && gidx < best_i[b])) {
          best_v[b] = total;
          best_i[b] = gidx;
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      s_val[b][warp] = best_v[b];
      s_idx[b][warp] = best_i[b];
    }
  }
  __syncthreads();

  if (warp < B) {
    const int b = warp;
    float wv = (lane < 8) ? s_val[b][lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[b][lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      const int64_t out_idx =
          static_cast<int64_t>(b) * static_cast<int64_t>(gridDim.x) +
          static_cast<int64_t>(blockIdx.x);
      part_vals[out_idx] = wv;
      part_idxs[out_idx] = wi;
    }
  }
}

template <typename LogitType, int kB>
__global__ void __launch_bounds__(256) w7a_dspark_markov_shared_b_chunk_kernel(
    const LogitType* __restrict__ local_base_logits,  // [total_B, V_local]
    const int64_t* __restrict__ prev_ids,             // [total_B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, 256]
    const c10::BFloat16* __restrict__ m_head,         // [V_local, 256]
    float* __restrict__ part_vals,                    // [total_B, kBlocks]
    int32_t* __restrict__ part_idxs,                  // [total_B, kBlocks]
    int64_t v_local,
    int64_t vocab_offset,
    int32_t total_B,
    bool fp32_logits) {
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kB;
  const int32_t b_rem = (total_B - b_base < kB) ? (total_B - b_base) : kB;
  if (b_rem <= 0) return;
  __shared__ float s_emb[kB][256];
  __shared__ float s_val[kB][8];
  __shared__ int32_t s_idx[kB][8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    if (b < b_rem) {
      const int64_t prev = prev_ids[b_base + b];
      s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
    } else {
      s_emb[b][tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float best_v[kB];
  int32_t best_i[kB];
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    best_v[b] = -INFINITY;
    best_i[b] = 0;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8 hraw =
        reinterpret_cast<const W5eBf16Vec8*>(m_head + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = w5l_to_f32(hraw.elem[i]);

    float dot[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d += s_emb[b][base + i] * hv[i];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      dot[b] = d;
    }

    if (lane == 0) {
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
#pragma unroll
      for (int b = 0; b < kB; ++b) {
        if (b < b_rem) {
          const float bias_val = w5l_to_f32(w5l_to_bf16(dot[b]));
          const float blv =
              w5l_to_f32(local_base_logits[(b_base + b) * v_local + v]);
          const float total = fp32_logits
                                  ? (blv + bias_val)
                                  : w5l_to_f32(w5l_to_bf16(blv + bias_val));
          if (total > best_v[b] || (total == best_v[b] && gidx < best_i[b])) {
            best_v[b] = total;
            best_i[b] = gidx;
          }
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      s_val[b][warp] = best_v[b];
      s_idx[b][warp] = best_i[b];
    }
  }
  __syncthreads();

  if (warp < b_rem) {
    const int b = warp;
    float wv = (lane < 8) ? s_val[b][lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[b][lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      const int64_t out_idx =
          static_cast<int64_t>(b_base + b) * static_cast<int64_t>(gridDim.x) +
          static_cast<int64_t>(blockIdx.x);
      part_vals[out_idx] = wv;
      part_idxs[out_idx] = wi;
    }
  }
}

__global__ void w5c_dspark_pack_reduce_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int32_t* __restrict__ packed_out,  // [B, 4]: col0=float bits, col1=int32
                                       // idx, col2..3=0
    int64_t k_blocks) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t lane = threadIdx.x;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int64_t i = lane; i < k_blocks; i += 32) {
    const float v = part_vals[b * k_blocks + i];
    const int32_t idx = part_idxs[b * k_blocks + i];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(best_v);
    dst[1] = best_i;
    dst[2] = 0;
    dst[3] = 0;
  }
}

__global__ void w5c_dspark_reduce_tp_packed_kernel(
    const int32_t* __restrict__ gathered_packed,  // [world, B, 4]
    int64_t* __restrict__ prev_out,               // [B]
    int64_t* __restrict__ tokens_out,             // [B, n_spec]
    int64_t B,
    int64_t world,
    int64_t n_spec,
    int64_t step_col) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t lane = threadIdx.x;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  if (lane < world) {
    const int32_t* src =
        gathered_packed + (static_cast<int64_t>(lane) * B + b) * 4;
    best_v = __int_as_float(src[0]);
    best_i = src[1];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    const int64_t winner = static_cast<int64_t>(best_i);
    prev_out[b] = winner;
    tokens_out[b * n_spec + step_col] = winner;
  }
}

template <typename LogitType>
__global__ void w5g_dspark_add_argmax_pack_kernel(
    const LogitType* __restrict__ local_base_logits,  // [B, V_local]
    const c10::BFloat16* __restrict__ bias_bf16,      // [B, V_local]
    int32_t* __restrict__ packed_out,                 // [B, 4]
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const LogitType* bl_row = local_base_logits + b * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + b * v_local;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = tid; c < vec_v; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv = bs_v[c];
      const uint32_t l_arr[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((l_arr[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(l_arr[p] & 0xffff0000u);
        const float b0 = __uint_as_float((b_arr[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(b_arr[p] & 0xffff0000u);
        const float t0 =
            fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 =
            fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        const int32_t g1 = g0 + 1;
        if (t0 > best_v || (t0 == best_v && g0 < best_i)) {
          best_v = t0;
          best_i = g0;
        }
        if (t1 > best_v || (t1 == best_v && g1 < best_i)) {
          best_v = t1;
          best_i = g1;
        }
      }
    }
    for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float total =
          fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) {
        best_v = total;
        best_i = gidx;
      }
    }
  } else {
    for (int64_t v = tid; v < v_local; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float total =
          fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) {
        best_v = total;
        best_i = gidx;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      int32_t* dst = packed_out + b * 4;
      dst[0] = __float_as_int(wv);
      dst[1] = wi;
      dst[2] = 0;
      dst[3] = 0;
    }
  }
}

template <typename LogitType>
__global__ void __launch_bounds__(256) w8l_dspark_add_argmax_split_kernel(
    const LogitType* __restrict__ local_base_logits,  // [B, V_local]
    const c10::BFloat16* __restrict__ bias_bf16,      // [B, V_local]
    float* __restrict__ part_vals,                    // [B, 32]
    int32_t* __restrict__ part_idxs,                  // [B, 32]
    int64_t v_local,
    int64_t vocab_offset,
    int32_t splits,
    bool fp32_logits) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t b = bid / splits;
  const int32_t sp = bid - b * splits;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const LogitType* bl_row =
      local_base_logits + static_cast<int64_t>(b) * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + static_cast<int64_t>(b) * v_local;

  float best_v = -INFINITY;
  int32_t best_i = 0;
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const int64_t v_per = (vec_v + splits - 1) / splits;
    const int64_t c_beg = static_cast<int64_t>(sp) * v_per;
    const int64_t c_end = (c_beg + v_per < vec_v) ? (c_beg + v_per) : vec_v;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = c_beg + tid; c < c_end; c += 256) {
      const uint4 lv = bl_v[c];
      const uint4 bv = bs_v[c];
      const uint32_t l_arr[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((l_arr[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(l_arr[p] & 0xffff0000u);
        const float b0 = __uint_as_float((b_arr[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(b_arr[p] & 0xffff0000u);
        const float t0 =
            fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 =
            fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        const int32_t g1 = g0 + 1;
        if (t0 > best_v || (t0 == best_v && g0 < best_i)) {
          best_v = t0;
          best_i = g0;
        }
        if (t1 > best_v || (t1 == best_v && g1 < best_i)) {
          best_v = t1;
          best_i = g1;
        }
      }
    }
    if (sp == splits - 1) {
      for (int64_t v = (vec_v << 3) + tid; v < v_local; v += 256) {
        const float bv = w5l_to_f32(bs_row[v]);
        const float total =
            fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                        : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
        const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
        if (total > best_v || (total == best_v && gidx < best_i)) {
          best_v = total;
          best_i = gidx;
        }
      }
    }
  } else {
    const int64_t v_per = (v_local + splits - 1) / splits;
    const int64_t v_beg = static_cast<int64_t>(sp) * v_per;
    const int64_t v_end = (v_beg + v_per < v_local) ? (v_beg + v_per) : v_local;
    for (int64_t v = v_beg + tid; v < v_end; v += 256) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float total =
          fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) {
        best_v = total;
        best_i = gidx;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      part_vals[b * 32 + sp] = wv;
      part_idxs[b * 32 + sp] = wi;
    }
  }
}

__global__ void __launch_bounds__(32) w8l_dspark_add_argmax_reduce_kernel(
    const float* __restrict__ part_vals,    // [B, 32]
    const int32_t* __restrict__ part_idxs,  // [B, 32]
    int32_t* __restrict__ packed_out,       // [B, 4]
    int32_t splits) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  float wv = (lane < splits) ? part_vals[b * 32 + lane] : -INFINITY;
  int32_t wi = (lane < splits) ? part_idxs[b * 32 + lane] : 0;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
    if (ov > wv || (ov == wv && oi < wi)) {
      wv = ov;
      wi = oi;
    }
  }
  if (lane == 0) {
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(wv);
    dst[1] = wi;
    dst[2] = 0;
    dst[3] = 0;
  }
}

template <typename LogitType>
__global__ void __launch_bounds__(256) w5r_dspark_markov_single_b1_kernel(
    const LogitType* __restrict__ local_base_logits,
    const int64_t* __restrict__ prev_ids,
    const c10::BFloat16* __restrict__ m_embed,
    const c10::BFloat16* __restrict__ m_head,
    uint32_t* __restrict__ part_vals_u32,
    int32_t* __restrict__ part_idxs,
    uint32_t* __restrict__ done_cnt,
    int32_t* __restrict__ packed_out,
    int64_t v_local,
    int64_t vocab_offset,
    int64_t rank_dim,
    bool fp32_logits) {
  extern __shared__ float s_emb[];
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  __shared__ uint32_t s_is_last;

  const int64_t prev = prev_ids[0];
  const c10::BFloat16* emb_row = m_embed + prev * rank_dim;
  for (int64_t d = threadIdx.x; d < rank_dim; d += blockDim.x) {
    s_emb[d] = w5l_to_f32(emb_row[d]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;
  const int64_t vec_rank = rank_dim >> 3;

  float best_v = -INFINITY;
  int32_t best_i = 0;

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const uint4* h_vec = reinterpret_cast<const uint4*>(m_head + v * rank_dim);
    float dot = 0.0f;
    for (int64_t c = lane; c < vec_rank; c += 32) {
      const uint4 hv = h_vec[c];
      const int64_t base = c << 3;
      dot = fmaf(s_emb[base + 0], __uint_as_float((hv.x & 0xffffu) << 16), dot);
      dot = fmaf(s_emb[base + 1], __uint_as_float(hv.x & 0xffff0000u), dot);
      dot = fmaf(s_emb[base + 2], __uint_as_float((hv.y & 0xffffu) << 16), dot);
      dot = fmaf(s_emb[base + 3], __uint_as_float(hv.y & 0xffff0000u), dot);
      dot = fmaf(s_emb[base + 4], __uint_as_float((hv.z & 0xffffu) << 16), dot);
      dot = fmaf(s_emb[base + 5], __uint_as_float(hv.z & 0xffff0000u), dot);
      dot = fmaf(s_emb[base + 6], __uint_as_float((hv.w & 0xffffu) << 16), dot);
      dot = fmaf(s_emb[base + 7], __uint_as_float(hv.w & 0xffff0000u), dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
    }
    if (lane == 0) {
      const float bias_val = w5l_to_f32(w5l_to_bf16(dot));
      float total;
      if (fp32_logits) {
        total = w5l_to_f32(local_base_logits[v]) + bias_val;
      } else {
        total = w5l_to_f32(
            w5l_to_bf16(w5l_to_f32(local_base_logits[v]) + bias_val));
      }
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      if (total > best_v || (total == best_v && gidx < best_i)) {
        best_v = total;
        best_i = gidx;
      }
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      *reinterpret_cast<volatile uint32_t*>(part_vals_u32 + blockIdx.x) =
          __float_as_uint(wv);
      *reinterpret_cast<volatile int32_t*>(part_idxs + blockIdx.x) = wi;
      __threadfence();
      const uint32_t ticket = atomicAdd(done_cnt, 1u) + 1u;
      s_is_last = ((ticket % gridDim.x) == 0u) ? 1u : 0u;
    }
  }
  __syncthreads();
  if (s_is_last && warp == 0) {
    __threadfence();
    float gv = -INFINITY;
    int32_t gi = 0;
    for (uint32_t i = lane; i < gridDim.x; i += 32u) {
      const float v = __uint_as_float(
          *reinterpret_cast<const volatile uint32_t*>(part_vals_u32 + i));
      const int32_t idx =
          *reinterpret_cast<const volatile int32_t*>(part_idxs + i);
      if (v > gv || (v == gv && idx < gi)) {
        gv = v;
        gi = idx;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, gv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off, 32);
      if (ov > gv || (ov == gv && oi < gi)) {
        gv = ov;
        gi = oi;
      }
    }
    if (lane == 0) {
      packed_out[0] = __float_as_int(gv);
      packed_out[1] = gi;
      packed_out[2] = 0;
      packed_out[3] = 0;
    }
  }
}

template <typename LogitType>
__global__ void __launch_bounds__(256)
    w8_dspark_markov_single_batched_r256_kernel(
        const LogitType* __restrict__ local_base_logits,
        const int64_t* __restrict__ prev_ids,
        const c10::BFloat16* __restrict__ m_embed,
        const c10::BFloat16* __restrict__ m_head,
        uint32_t* __restrict__ part_vals_u32,  // [16, 60]
        int32_t* __restrict__ part_idxs,       // [16, 60]
        uint32_t* __restrict__ done_cnt,       // [1]
        int32_t* __restrict__ packed_out,      // [B, 4]
        int32_t B,
        int64_t v_local,
        int64_t vocab_offset,
        bool fp32_logits) {
  __shared__ float s_emb[16][256];
  __shared__ float s_val[16][8];
  __shared__ int32_t s_idx[16][8];
  __shared__ uint32_t s_is_last;

  for (int32_t b = 0; b < B; ++b) {
    const int64_t prev = prev_ids[b];
    const c10::BFloat16* emb_row = m_embed + prev * 256;
    s_emb[b][threadIdx.x] = w5l_to_f32(emb_row[threadIdx.x]);
  }
  __syncthreads();

  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t base = lane << 3;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float best_v[16];
  int32_t best_i[16];
#pragma unroll
  for (int32_t b = 0; b < 16; ++b) {
    best_v[b] = -INFINITY;
    best_i[b] = 0;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const uint4 hv =
        __ldg(reinterpret_cast<const uint4*>(m_head + v * 256) + lane);
    const float h0 = __uint_as_float((hv.x & 0xffffu) << 16);
    const float h1 = __uint_as_float(hv.x & 0xffff0000u);
    const float h2 = __uint_as_float((hv.y & 0xffffu) << 16);
    const float h3 = __uint_as_float(hv.y & 0xffff0000u);
    const float h4 = __uint_as_float((hv.z & 0xffffu) << 16);
    const float h5 = __uint_as_float(hv.z & 0xffff0000u);
    const float h6 = __uint_as_float((hv.w & 0xffffu) << 16);
    const float h7 = __uint_as_float(hv.w & 0xffff0000u);
    const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
    for (int32_t b = 0; b < B; ++b) {
      const float* eb = &s_emb[b][base];
      float dot = fmaf(
          eb[0],
          h0,
          fmaf(eb[1],
               h1,
               fmaf(eb[2],
                    h2,
                    fmaf(eb[3],
                         h3,
                         fmaf(eb[4],
                              h4,
                              fmaf(eb[5], h5, fmaf(eb[6], h6, eb[7] * h7)))))));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
      }
      if (lane == 0) {
        const float bias_val = w5l_to_f32(w5l_to_bf16(dot));
        const float base_l = w5l_to_f32(local_base_logits[b * v_local + v]);
        const float total = fp32_logits
                                ? (base_l + bias_val)
                                : w5l_to_f32(w5l_to_bf16(base_l + bias_val));
        if (total > best_v[b] || (total == best_v[b] && gidx < best_i[b])) {
          best_v[b] = total;
          best_i[b] = gidx;
        }
      }
    }
  }
  if (lane == 0) {
    for (int32_t b = 0; b < B; ++b) {
      s_val[b][warp] = best_v[b];
      s_idx[b][warp] = best_i[b];
    }
  }
  __syncthreads();
  // Reduce 8 warps per b across warps 0..7 in parallel!
  for (int32_t b = warp; b < B; b += 8) {
    float wv = (lane < 8) ? s_val[b][lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[b][lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      *reinterpret_cast<volatile uint32_t*>(part_vals_u32 + b * 64 +
                                            blockIdx.x) = __float_as_uint(wv);
      *reinterpret_cast<volatile int32_t*>(part_idxs + b * 64 + blockIdx.x) =
          wi;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t ticket = atomicAdd(done_cnt, 1u) + 1u;
    s_is_last = ((ticket % gridDim.x) == 0u) ? 1u : 0u;
  }
  __syncthreads();
  if (s_is_last) {
    __threadfence();
    for (int32_t b = warp; b < B; b += 8) {
      float gv = -INFINITY;
      int32_t gi = 0;
      for (uint32_t i = lane; i < gridDim.x; i += 32u) {
        const float v =
            __uint_as_float(*reinterpret_cast<const volatile uint32_t*>(
                part_vals_u32 + b * 64 + i));
        const int32_t idx =
            *reinterpret_cast<const volatile int32_t*>(part_idxs + b * 64 + i);
        if (v > gv || (v == gv && idx < gi)) {
          gv = v;
          gi = idx;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, gv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off, 32);
        if (ov > gv || (ov == gv && oi < gi)) {
          gv = ov;
          gi = oi;
        }
      }
      if (lane == 0) {
        packed_out[b * 4 + 0] = __float_as_int(gv);
        packed_out[b * 4 + 1] = gi;
        packed_out[b * 4 + 2] = 0;
        packed_out[b * 4 + 3] = 0;
      }
    }
  }
}

__global__ void w5i_local_argmax_pack_bf16_kernel(
    const c10::BFloat16* __restrict__ local_logits,  // [M, V_local]
    int32_t* __restrict__ packed_out,                // [M, 4]
    int64_t v_local,
    int64_t vocab_offset) {
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  const int64_t m = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const c10::BFloat16* row = local_logits + m * v_local;
  const int64_t vec_cols = v_local >> 3;
  const W5eBf16Vec8* row_vec = reinterpret_cast<const W5eBf16Vec8*>(row);

  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int64_t c = tid; c < vec_cols; c += blockDim.x) {
    const W5eBf16Vec8 vraw = row_vec[c];
    const int32_t base_idx = static_cast<int32_t>(vocab_offset + (c << 3));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float val = w5l_to_f32(vraw.elem[i]);
      const int32_t gidx = base_idx + i;
      if (val > best_v || (val == best_v && gidx < best_i)) {
        best_v = val;
        best_i = gidx;
      }
    }
  }
  for (int64_t c = (vec_cols << 3) + tid; c < v_local; c += blockDim.x) {
    const float val = w5l_to_f32(row[c]);
    const int32_t gidx = static_cast<int32_t>(vocab_offset + c);
    if (val > best_v || (val == best_v && gidx < best_i)) {
      best_v = val;
      best_i = gidx;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t wi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (lane == 0) {
      int32_t* dst = packed_out + m * 4;
      dst[0] = __float_as_int(wv);
      dst[1] = wi;
      dst[2] = 0;
      dst[3] = 0;
    }
  }
}

__device__ __forceinline__ bool w8o_better(float v_a,
                                           int32_t i_a,
                                           float v_b,
                                           int32_t i_b) {
  return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__device__ __forceinline__ void w8o_insert_top2(float v,
                                                int32_t i,
                                                float& v1,
                                                int32_t& i1,
                                                float& v2,
                                                int32_t& i2) {
  if (i == i1) {
    if (v > v1) v1 = v;
    return;
  }
  if (w8o_better(v, i, v1, i1)) {
    v2 = v1;
    i2 = i1;
    v1 = v;
    i1 = i;
  } else if (i != i2 && w8o_better(v, i, v2, i2)) {
    v2 = v;
    i2 = i;
  }
}

template <typename LogitType>
__global__ void w8o_dspark_add_top2_pack_kernel(
    const LogitType* __restrict__ local_base_logits,
    const c10::BFloat16* __restrict__ bias_bf16,
    int32_t* __restrict__ packed_out,
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_v1[8], s_v2[8];
  __shared__ int32_t s_i1[8], s_i2[8];
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const LogitType* bl_row = local_base_logits + b * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + b * v_local;

  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;

  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = tid; c < vec_v; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv = bs_v[c];
      const uint32_t l_arr[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((l_arr[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(l_arr[p] & 0xffff0000u);
        const float b0 = __uint_as_float((b_arr[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(b_arr[p] & 0xffff0000u);
        const float t0 =
            fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 =
            fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        w8o_insert_top2(t0, g0, v1, i1, v2, i2);
        w8o_insert_top2(t1, g0 + 1, v1, i1, v2, i2);
      }
    }
    for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float tot =
          fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      w8o_insert_top2(
          tot, static_cast<int32_t>(vocab_offset + v), v1, i1, v2, i2);
    }
  } else {
    for (int64_t v = tid; v < v_local; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float tot =
          fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      w8o_insert_top2(
          tot, static_cast<int32_t>(vocab_offset + v), v1, i1, v2, i2);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, off, 32);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off, 32);
    const float ov2 = __shfl_xor_sync(0xffffffffu, v2, off, 32);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, off, 32);
    w8o_insert_top2(ov1, oi1, v1, i1, v2, i2);
    w8o_insert_top2(ov2, oi2, v1, i1, v2, i2);
  }
  if (lane == 0) {
    s_v1[warp] = v1;
    s_i1[warp] = i1;
    s_v2[warp] = v2;
    s_i2[warp] = i2;
  }
  __syncthreads();
  if (tid == 0) {
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
    for (int w = 0; w < 8; ++w) {
      w8o_insert_top2(s_v1[w], s_i1[w], bv1, bi1, bv2, bi2);
      w8o_insert_top2(s_v2[w], s_i2[w], bv1, bi1, bv2, bi2);
    }
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(bv1);
    dst[1] = bi1;
    dst[2] = __float_as_int(bv2);
    dst[3] = bi2;
  }
}

template <typename LogitType>
__global__ void w8r_dspark_add_top2_split_kernel(
    const LogitType* __restrict__ local_base_logits,
    const c10::BFloat16* __restrict__ bias_bf16,
    int32_t* __restrict__ part_packed,  // [B, splits, 4]
    int64_t v_local,
    int64_t vocab_offset,
    int32_t splits,
    bool fp32_logits) {
  __shared__ float s_v1[8], s_v2[8];
  __shared__ int32_t s_i1[8], s_i2[8];
  const int32_t b = static_cast<int32_t>(blockIdx.x) / splits;
  const int32_t sp = static_cast<int32_t>(blockIdx.x) - b * splits;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const LogitType* bl_row =
      local_base_logits + static_cast<int64_t>(b) * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + static_cast<int64_t>(b) * v_local;

  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const int64_t chunk = (vec_v + splits - 1) / splits;
    const int64_t c0 = static_cast<int64_t>(sp) * chunk;
    const int64_t c1 = (c0 + chunk < vec_v) ? (c0 + chunk) : vec_v;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = c0 + tid; c < c1; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv = bs_v[c];
      const uint32_t l_arr[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t b_arr[4] = {bv.x, bv.y, bv.z, bv.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((l_arr[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(l_arr[p] & 0xffff0000u);
        const float b0 = __uint_as_float((b_arr[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(b_arr[p] & 0xffff0000u);
        const float t0 =
            fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 =
            fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        w8o_insert_top2(t0, g0, v1, i1, v2, i2);
        w8o_insert_top2(t1, g0 + 1, v1, i1, v2, i2);
      }
    }
    if (sp == splits - 1) {
      for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
        const float bv = w5l_to_f32(bs_row[v]);
        const float tot =
            fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                        : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
        w8o_insert_top2(
            tot, static_cast<int32_t>(vocab_offset + v), v1, i1, v2, i2);
      }
    }
  } else {
    const int64_t chunk = (v_local + splits - 1) / splits;
    const int64_t v0 = static_cast<int64_t>(sp) * chunk;
    const int64_t v1_lim = (v0 + chunk < v_local) ? (v0 + chunk) : v_local;
    for (int64_t v = v0 + tid; v < v1_lim; v += blockDim.x) {
      const float bv = w5l_to_f32(bs_row[v]);
      const float tot =
          fp32_logits ? (w5l_to_f32(bl_row[v]) + bv)
                      : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) + bv));
      w8o_insert_top2(
          tot, static_cast<int32_t>(vocab_offset + v), v1, i1, v2, i2);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, off, 32);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off, 32);
    const float ov2 = __shfl_xor_sync(0xffffffffu, v2, off, 32);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, off, 32);
    w8o_insert_top2(ov1, oi1, v1, i1, v2, i2);
    w8o_insert_top2(ov2, oi2, v1, i1, v2, i2);
  }
  if (lane == 0) {
    s_v1[warp] = v1;
    s_i1[warp] = i1;
    s_v2[warp] = v2;
    s_i2[warp] = i2;
  }
  __syncthreads();
  if (tid == 0) {
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
    for (int w = 0; w < 8; ++w) {
      w8o_insert_top2(s_v1[w], s_i1[w], bv1, bi1, bv2, bi2);
      w8o_insert_top2(s_v2[w], s_i2[w], bv1, bi1, bv2, bi2);
    }
    int32_t* dst = part_packed + (b * splits + sp) * 4;
    dst[0] = __float_as_int(bv1);
    dst[1] = bi1;
    dst[2] = __float_as_int(bv2);
    dst[3] = bi2;
  }
}

__global__ void w8r_dspark_top2_split_reduce_kernel(
    const int32_t* __restrict__ part_packed,  // [B, splits, 4]
    int32_t* __restrict__ packed_out,         // [B, 4]
    int32_t splits) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (threadIdx.x != 0) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int32_t sp = 0; sp < splits; ++sp) {
    const int32_t* p = part_packed + (b * splits + sp) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  int32_t* dst = packed_out + b * 4;
  dst[0] = __float_as_int(bv1);
  dst[1] = bi1;
  dst[2] = __float_as_int(bv2);
  dst[3] = bi2;
}

__global__ void w8o_dspark_reduce_tp_top2_packed_kernel(
    const int32_t* __restrict__ gathered,
    int64_t* __restrict__ prev_main,
    int64_t* __restrict__ prev_alt,
    int64_t* __restrict__ tokens_out,
    float* __restrict__ margin0_out,
    int64_t world,
    int64_t B,
    int64_t out_cols,
    float low_conf_margin) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  if (bi2 == 0x7fffffff) bi2 = bi1;
  prev_main[b] = static_cast<int64_t>(bi1);
  prev_alt[b] = static_cast<int64_t>(bi2);
  tokens_out[b * out_cols + 0] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + 5] = static_cast<int64_t>(bi2);
  const float margin = bv1 - bv2;
  if (margin0_out != nullptr) margin0_out[b] = margin;
  if (out_cols >= 8) {
    tokens_out[b * out_cols + 7] =
        (margin < low_conf_margin) ? int64_t{1} : int64_t{0};
  }
}

__global__ void w8t_dspark_reduce_tp_top2_depth1_kernel(
    const int32_t* __restrict__ gathered,
    const float* __restrict__ margin0_in,
    int64_t* __restrict__ prev_main,
    int64_t* __restrict__ prev_alt_inout,
    int32_t* __restrict__ best_depth_out,
    int64_t* __restrict__ tokens_out,
    int64_t world,
    int64_t B,
    int64_t out_cols,
    float low_conf_margin,
    float d1_margin_bias) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= B) return;
  float bv1 = -INFINITY, bv2 = -INFINITY;
  int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
  for (int64_t w = 0; w < world; ++w) {
    const int32_t* p = gathered + (w * B + b) * 4;
    w8o_insert_top2(__int_as_float(p[0]), p[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(__int_as_float(p[2]), p[3], bv1, bi1, bv2, bi2);
  }
  if (bi2 == 0x7fffffff) bi2 = bi1;
  prev_main[b] = static_cast<int64_t>(bi1);
  tokens_out[b * out_cols + 1] = static_cast<int64_t>(bi1);
  // W8U1_STRICT_D0_PROTECT_D1: NEVER steal Depth-0 when root a0 is uncertain
  // (m0 < d0_switch_thresh)! d1_margin_bias acts as d0_switch_thresh
  // (e.g. 2.5): only branch at Depth-1 when m0 >= d0_switch_thresh && m1 < m0!
  const float m0 = margin0_in[b];
  const float m1 = bv1 - bv2;
  const bool pick_d1 = (m0 >= d1_margin_bias) && (m1 < m0);
  const float eff_m = pick_d1 ? m1 : m0;
  const int64_t low_conf = (eff_m < low_conf_margin) ? int64_t{1} : int64_t{0};
  const int32_t depth = pick_d1 ? 1 : 0;
  best_depth_out[b] = depth;
  if (pick_d1) {
    prev_alt_inout[b] = static_cast<int64_t>(bi2);
    tokens_out[b * out_cols + 5] = static_cast<int64_t>(bi2);
  }
  if (out_cols >= 8) {
    // bit 0 = low_conf (for q=6), bit 1 = chosen_depth (0 or 1, for both q=6 &
    // q=8)
    tokens_out[b * out_cols + 7] =
        low_conf | (static_cast<int64_t>(depth) << 1);
  }
}

template <typename LogitType>
__global__ void w9j_dspark_add_argmax_sel_splitv_p1_kernel(
    const LogitType* __restrict__ local_logits_3d,
    const int32_t* __restrict__ best_depth,
    const c10::BFloat16* __restrict__ bias_bf16,
    int32_t* __restrict__ part_out,
    int64_t v_local,
    int64_t vocab_offset,
    int32_t split_v,
    bool fp32_logits) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  const int64_t b = static_cast<int64_t>(blockIdx.y);
  const int32_t sp = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t k_sel = 1 + static_cast<int64_t>(best_depth[b] != 0 ? 1 : 0);
  const LogitType* bl_row = local_logits_3d + (b * 5 + k_sel) * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + b * v_local;

  const int64_t vec_v = v_local >> 3;
  const int64_t v_chunk = (vec_v + split_v - 1) / split_v;
  const int64_t c0 = static_cast<int64_t>(sp) * v_chunk;
  const int64_t c1 = min(vec_v, c0 + v_chunk);

  float bv = -INFINITY;
  int32_t bi = 0x7fffffff;
  auto upd = [&](float val, int32_t idx) {
    if (val > bv || (val == bv && idx < bi)) {
      bv = val;
      bi = idx;
    }
  };
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = c0 + tid; c < c1; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv4 = bs_v[c];
      const uint32_t la[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t ba[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((la[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(la[p] & 0xffff0000u);
        const float b0 = __uint_as_float((ba[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(ba[p] & 0xffff0000u);
        const float t0 =
            fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 =
            fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        upd(t0, g0);
        upd(t1, g0 + 1);
      }
    }
    if (sp == split_v - 1) {
      for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
        const float tot = fp32_logits
                              ? (w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v]))
                              : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) +
                                                       w5l_to_f32(bs_row[v])));
        upd(tot, static_cast<int32_t>(vocab_offset + v));
      }
    }
  } else {
    const int64_t s0 = c0 << 3;
    const int64_t s1 = (sp == split_v - 1) ? v_local : (c1 << 3);
    for (int64_t v = s0 + tid; v < s1; v += blockDim.x) {
      const float tot = fp32_logits
                            ? (w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v]))
                            : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) +
                                                     w5l_to_f32(bs_row[v])));
      upd(tot, static_cast<int32_t>(vocab_offset + v));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    upd(ov, oi);
  }
  if (lane == 0) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = s_v[0];
    int32_t fi = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
        fv = s_v[w];
        fi = s_i[w];
      }
    }
    const int64_t po = (b * split_v + sp) * 2;
    part_out[po + 0] = __float_as_int(fv);
    part_out[po + 1] = fi;
  }
}

__global__ void w9j_dspark_add_argmax_sel_splitv_p2_kernel(
    const int32_t* __restrict__ part_out,
    int32_t* __restrict__ packed_out,
    int32_t split_v) {
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  float bv = -INFINITY;
  int32_t bi = 0x7fffffff;
  if (lane < split_v) {
    const int64_t po = (b * split_v + lane) * 2;
    bv = __int_as_float(part_out[po + 0]);
    bi = part_out[po + 1];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    packed_out[b * 4 + 0] = __float_as_int(bv);
    packed_out[b * 4 + 1] = bi;
    packed_out[b * 4 + 2] = 0;
    packed_out[b * 4 + 3] = 0;
  }
}

template <typename LogitType>
__global__ void w8t_dspark_add_argmax_sel_kernel(
    const LogitType* __restrict__ local_logits_3d,  // [B, 5, v_local]
    const int32_t* __restrict__ best_depth,         // [B] (0 -> k=1, 1 -> k=2)
    const c10::BFloat16* __restrict__ bias_bf16,    // [B, v_local]
    int32_t* __restrict__ packed_out,               // [B, 4]
    int64_t v_local,
    int64_t vocab_offset,
    bool fp32_logits) {
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  const int64_t b = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t k_sel = 1 + static_cast<int64_t>(best_depth[b] != 0 ? 1 : 0);
  const LogitType* bl_row = local_logits_3d + (b * 5 + k_sel) * v_local;
  const c10::BFloat16* bs_row = bias_bf16 + b * v_local;

  float bv = -INFINITY;
  int32_t bi = 0x7fffffff;
  auto upd = [&](float val, int32_t idx) {
    if (val > bv || (val == bv && idx < bi)) {
      bv = val;
      bi = idx;
    }
  };
  if constexpr (std::is_same_v<LogitType, c10::BFloat16>) {
    const int64_t vec_v = v_local >> 3;
    const uint4* bl_v = reinterpret_cast<const uint4*>(bl_row);
    const uint4* bs_v = reinterpret_cast<const uint4*>(bs_row);
    for (int64_t c = tid; c < vec_v; c += blockDim.x) {
      const uint4 lv = bl_v[c];
      const uint4 bv4 = bs_v[c];
      const uint32_t la[4] = {lv.x, lv.y, lv.z, lv.w};
      const uint32_t ba[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
      const int64_t base_v = c << 3;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float l0 = __uint_as_float((la[p] & 0xffffu) << 16);
        const float l1 = __uint_as_float(la[p] & 0xffff0000u);
        const float b0 = __uint_as_float((ba[p] & 0xffffu) << 16);
        const float b1 = __uint_as_float(ba[p] & 0xffff0000u);
        const float t0 =
            fp32_logits ? (l0 + b0) : w5l_to_f32(w5l_to_bf16(l0 + b0));
        const float t1 =
            fp32_logits ? (l1 + b1) : w5l_to_f32(w5l_to_bf16(l1 + b1));
        const int32_t g0 = static_cast<int32_t>(vocab_offset + base_v + p * 2);
        upd(t0, g0);
        upd(t1, g0 + 1);
      }
    }
    for (int64_t v = (vec_v << 3) + tid; v < v_local; v += blockDim.x) {
      const float tot = fp32_logits
                            ? (w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v]))
                            : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) +
                                                     w5l_to_f32(bs_row[v])));
      upd(tot, static_cast<int32_t>(vocab_offset + v));
    }
  } else {
    for (int64_t v = tid; v < v_local; v += blockDim.x) {
      const float tot = fp32_logits
                            ? (w5l_to_f32(bl_row[v]) + w5l_to_f32(bs_row[v]))
                            : w5l_to_f32(w5l_to_bf16(w5l_to_f32(bl_row[v]) +
                                                     w5l_to_f32(bs_row[v])));
      upd(tot, static_cast<int32_t>(vocab_offset + v));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
    upd(ov, oi);
  }
  if (lane == 0) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float fv = -INFINITY;
    int32_t fi = 0x7fffffff;
    for (int w = 0; w < 8; ++w) {
      if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
        fv = s_v[w];
        fi = s_i[w];
      }
    }
    int32_t* dst = packed_out + b * 4;
    dst[0] = __float_as_int(fv);
    dst[1] = fi;
    dst[2] = 0;
    dst[3] = 0;
  }
}

template <typename PosT>
__global__ void w8r_assemble_tree_step_kernel(
    const int64_t* __restrict__ dspark_in,  // [B, dsp_cols] (7 or 8)
    const int64_t* __restrict__ suf_in,     // [B, suf_cols] or nullptr
    const int32_t* __restrict__ suf_mode,   // [B] (0=dspark, 1=hybrid_tree,
                                            // 2=linear_suf) or nullptr
    int64_t* __restrict__ out_draft,        // [B, K] (K=5 or 7)
    PosT* __restrict__ positions_inout,     // [axes, B * Q]
    int64_t B,
    int64_t dsp_cols,
    int64_t suf_cols,
    int64_t K,
    int64_t Q,
    int64_t pos_axes,
    bool always_tree_dspark) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  if (threadIdx.x != 0 || r >= B) return;
  const int64_t* ds = dspark_in + r * dsp_cols;
  int64_t* od = out_draft + r * K;
  const int32_t mode = (suf_mode != nullptr) ? suf_mode[r] : 0;
  const int64_t b_draft = K - 2;  // 3 for K=5, 5 for K=7
  const int64_t b_slot = Q - 2;   // 4 for Q=6, 6 for Q=8
  // W9R_ASSEMBLE_TREE3B_Q10
  int32_t tree_depth =
      -1;  // -1=linear, 0=Depth-0, 1=Depth-1, 2=Q=10 3-Branch (d0+d1)
  const bool is_3b = (K == 9 && Q == 10 && dsp_cols >= 10);
  const int64_t flags = (!is_3b && dsp_cols >= 8) ? ds[7] : int64_t{1};
  const bool low_conf = ((flags & 1) != 0);
  const int32_t dsp_depth = ((flags & 2) != 0) ? 1 : 0;

  if (mode == 2 && suf_in != nullptr) {
    const int64_t* sf = suf_in + r * suf_cols;
    for (int64_t t = 0; t < K; ++t) {
      const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
      od[t] = (v >= 0) ? v : ds[t < 5 ? t : 0];
    }
    tree_depth = -1;
  } else if (is_3b) {
    if (mode == 1 && suf_in != nullptr) {
      const int64_t* sf = suf_in + r * suf_cols;
      for (int64_t t = 0; t < 5; ++t) {
        const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
        od[t] = (v >= 0) ? v : ds[t];
      }
      if (od[0] != ds[0]) {
        // Suffix root differs from DSpark a0 -> Depth-0 rescue [a0, a1], keep
        // [c0, c1]
        od[5] = ds[0];
        od[6] = ds[1];
        od[7] = ds[7];
        od[8] = ds[8];
      } else if (od[1] != ds[1]) {
        // Suffix matches a0, diverges at a1 -> keep Depth-0 [b0, b1], Depth-1
        // rescue [a1, a2]
        od[5] = ds[5];
        od[6] = ds[6];
        od[7] = ds[1];
        od[8] = ds[2];
      } else {
        od[5] = ds[5];
        od[6] = ds[6];
        od[7] = ds[7];
        od[8] = ds[8];
      }
    } else {
      for (int64_t t = 0; t < 9; ++t) od[t] = ds[t];
    }
    tree_depth = 2;
  } else if (mode == 1 && suf_in != nullptr) {
    // Hybrid Suffix + Adaptive Depth-0/Depth-1 DSpark Rescue Tree!
    const int64_t* sf = suf_in + r * suf_cols;
    for (int64_t t = 0; t < b_draft; ++t) {
      const int64_t v = (t < suf_cols) ? sf[t] : int64_t{-1};
      od[t] = (v >= 0) ? v : ds[t];
    }
    if (od[0] != ds[0]) {
      od[b_draft] = ds[0];
      od[b_draft + 1] = ds[1];
      tree_depth = 0;
    } else if (od[1] != ds[1]) {
      od[b_draft] = ds[1];
      od[b_draft + 1] = ds[2];
      tree_depth = 1;
    } else {
      od[b_draft] = ds[5];
      od[b_draft + 1] = ds[6];
      tree_depth = dsp_depth;
    }
  } else {
    if (K == 7) {
      for (int64_t t = 0; t < 7; ++t) od[t] = ds[t];
      tree_depth = dsp_depth;
    } else if (always_tree_dspark || low_conf) {
      od[0] = ds[0];
      od[1] = ds[1];
      od[2] = ds[2];
      od[3] = ds[5];
      od[4] = ds[6];
      tree_depth = dsp_depth;
    } else {
      for (int64_t t = 0; t < 5; ++t) od[t] = ds[t];
      tree_depth = -1;
    }
  }
  if (tree_depth == 2) {
    const int64_t axis_stride = B * Q;
    for (int64_t ax = 0; ax < pos_axes; ++ax) {
      PosT* pa = positions_inout + ax * axis_stride + r * Q;
      const PosT base = pa[0];
      pa[6] = base + static_cast<PosT>(1);
      pa[7] = base + static_cast<PosT>(2);
      pa[8] = base + static_cast<PosT>(2);
      pa[9] = base + static_cast<PosT>(3);
    }
  } else if (tree_depth >= 0) {
    const int64_t axis_stride = B * Q;
    for (int64_t ax = 0; ax < pos_axes; ++ax) {
      PosT* pa = positions_inout + ax * axis_stride + r * Q;
      const PosT base = pa[0];
      pa[b_slot] = base + static_cast<PosT>(1 + tree_depth);
      pa[b_slot + 1] = base + static_cast<PosT>(2 + tree_depth);
    }
  }
}

template <typename ScoreT, typename TableT, typename PosT>
__global__ void __launch_bounds__(128) w8o_tree_2b_fix_idx_scores_kernel(
    const c10::BFloat16* __restrict__ local_q,
    const c10::BFloat16* __restrict__ index_cache,
    const TableT* __restrict__ req_index_tables,
    const c10::BFloat16* __restrict__ local_w,
    const PosT* __restrict__ positions_all,
    ScoreT* __restrict__ local_scores,
    int64_t tok0,
    int64_t per_req_q,
    int64_t ratio,
    int64_t committed,
    int64_t block_size,
    int64_t num_blocks,
    int64_t tbl_cols,
    int64_t table_req_base,
    int64_t tbl_rows) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int64_t gtok = tok0 + t;
  const int64_t req = gtok / per_req_q;
  const int64_t q = gtok - req * per_req_q;
  // W9R_FIX_IDX_SCORES_TREE3B
  if (per_req_q != 6 && per_req_q != 8 && per_req_q != 10) return;
  const int64_t q_base = req * per_req_q;
  const int64_t start = static_cast<int64_t>(positions_all[q_base]);
  int64_t b_slot = per_req_q - 2;  // 4 for q=6, 6 for q=8
  int64_t branch_depth = -1;
  if (per_req_q == 10) {
    if (static_cast<int64_t>(positions_all[q_base + 8]) != start + 2) return;
    if (q < 6) return;
    b_slot = (q < 8) ? 6 : 8;
    branch_depth = (q < 8) ? 0 : 1;
  } else {
    if (q < b_slot) return;
    const int64_t pos_b = static_cast<int64_t>(positions_all[q_base + b_slot]);
    branch_depth = (pos_b == start + 1) ? 0 : ((pos_b == start + 2) ? 1 : -1);
    if (branch_depth < 0) return;
  }

  int64_t bad_k[2] = {-1, -1};
  int64_t good_k[2] = {-1, -1};
  int32_t n_fix = 0;
  if (ratio == 2) {
    const int64_t m = start >> 1;
    const int64_t g_off = b_slot >> 1;  // 2 for q=6, 3 for q=8
    if (branch_depth == 0) {
      if ((start & 1) == 0) {
        bad_k[0] = m;
        good_k[0] = m + g_off;
        n_fix = 1;
      } else if (q == b_slot + 1) {
        bad_k[0] = m + 1;
        good_k[0] = m + g_off;
        n_fix = 1;
      }
    } else {  // branch_depth == 1
      if ((start & 1) == 0) {
        if (q == b_slot + 1) {
          bad_k[0] = m + 1;
          good_k[0] = m + g_off;
          n_fix = 1;
        }
      } else {
        bad_k[0] = m + 1;
        good_k[0] = m + g_off;
        n_fix = 1;
      }
    }
  } else if (ratio == 1) {
    bad_k[0] = start + 1 + branch_depth;
    good_k[0] = start + b_slot;
    n_fix = 1;
    if (q == b_slot + 1) {
      bad_k[1] = start + 2 + branch_depth;
      good_k[1] = start + b_slot + 1;
      n_fix = 2;
    }
  }
  if (n_fix == 0) return;

  const int64_t tbl_row = req - table_req_base;
  if (tbl_row < 0 || tbl_row >= tbl_rows) return;
  const TableT* tbl = req_index_tables + tbl_row * tbl_cols;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  __shared__ float s_k[128];
  __shared__ float s_w[32];
  __shared__ float s_part[4];

  if (tid < 32) {
    s_w[tid] = static_cast<float>(local_w[t * 32 + tid]);
  }
  __syncthreads();

  for (int32_t f = 0; f < n_fix; ++f) {
    const int64_t bk = bad_k[f];
    const int64_t gk = good_k[f];
    if (bk < 0 || bk >= committed || gk < 0 || gk >= committed) continue;
    const int64_t blk_idx = gk / block_size;
    if (blk_idx < 0 || blk_idx >= tbl_cols) continue;
    const int64_t phys_blk = static_cast<int64_t>(tbl[blk_idx]);
    if (phys_blk < 0 || phys_blk >= num_blocks) continue;
    const int64_t k_slot = phys_blk * block_size + (gk % block_size);
    s_k[tid] = static_cast<float>(index_cache[k_slot * 128 + tid]);
    __syncthreads();

    float warp_sum = 0.0f;
    for (int32_t dh = 0; dh < 8; ++dh) {
      const int32_t h = warp * 8 + dh;
      const c10::BFloat16* q_ptr = local_q + (t * 32 + h) * 128;
      float dot = 0.0f;
#pragma unroll
      for (int32_t k = 0; k < 4; ++k) {
        const int32_t d = lane + k * 32;
        dot = fmaf(static_cast<float>(q_ptr[d]), s_k[d], dot);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
      }
      if (lane == 0 && dot > 0.0f) {
        warp_sum += w5v_bf16_round_f32(w5v_bf16_round_f32(dot) * s_w[h]);
      }
    }
    if (lane == 0) s_part[warp] = warp_sum;
    __syncthreads();
    if (tid == 0) {
      const float tot =
          w5v_bf16_round_f32(s_part[0] + s_part[1] + s_part[2] + s_part[3]);
      if constexpr (std::is_same_v<ScoreT, c10::BFloat16>) {
        local_scores[t * committed + bk] = static_cast<c10::BFloat16>(tot);
      } else {
        local_scores[t * committed + bk] = tot;
      }
    }
    __syncthreads();
  }
}

template <typename LogitType, int kB>
__global__ void __launch_bounds__(256) w9f_dspark_markov_shared_b_top2_kernel(
    const LogitType* __restrict__ local_base_logits,  // [total_B, V_local]
    const int64_t* __restrict__ prev_ids,             // [total_B]
    const c10::BFloat16* __restrict__ m_embed,        // [V_full, 256]
    const c10::BFloat16* __restrict__ m_head,         // [V_local, 256]
    int32_t* __restrict__ part_packed,                // [total_B, gridX, 4]
    int64_t v_local,
    int64_t vocab_offset,
    int32_t total_B,
    bool fp32_logits) {
  const int32_t b_base = static_cast<int32_t>(blockIdx.y) * kB;
  const int32_t b_rem = (total_B - b_base < kB) ? (total_B - b_base) : kB;
  if (b_rem <= 0) return;
  __shared__ float s_emb[kB][256];
  __shared__ float s_v1[kB][8], s_v2[kB][8];
  __shared__ int32_t s_i1[kB][8], s_i2[kB][8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    if (b < b_rem) {
      const int64_t prev = prev_ids[b_base + b];
      s_emb[b][tid] = w5l_to_f32(m_embed[prev * 256 + tid]);
    } else {
      s_emb[b][tid] = 0.0f;
    }
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  float v1[kB], v2[kB];
  int32_t i1[kB], i2[kB];
#pragma unroll
  for (int b = 0; b < kB; ++b) {
    v1[b] = -INFINITY;
    v2[b] = -INFINITY;
    i1[b] = 0x7fffffff;
    i2[b] = 0x7fffffff;
  }

  for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
    const W5eBf16Vec8 hraw =
        reinterpret_cast<const W5eBf16Vec8*>(m_head + v * 256)[lane];
    const int32_t base = lane << 3;
    float hv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = w5l_to_f32(hraw.elem[i]);

    float dot[kB];
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      float d = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) d += s_emb[b][base + i] * hv[i];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off, 32);
      }
      dot[b] = d;
    }

    if (lane == 0) {
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
#pragma unroll
      for (int b = 0; b < kB; ++b) {
        if (b < b_rem) {
          const float bias_val = w5l_to_f32(w5l_to_bf16(dot[b]));
          const float blv =
              w5l_to_f32(local_base_logits[(b_base + b) * v_local + v]);
          const float total = fp32_logits
                                  ? (blv + bias_val)
                                  : w5l_to_f32(w5l_to_bf16(blv + bias_val));
          w8o_insert_top2(total, gidx, v1[b], i1[b], v2[b], i2[b]);
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < kB; ++b) {
      s_v1[b][warp] = v1[b];
      s_i1[b][warp] = i1[b];
      s_v2[b][warp] = v2[b];
      s_i2[b][warp] = i2[b];
    }
  }
  __syncthreads();

  if (warp < b_rem && lane == 0) {
    const int b = warp;
    float bv1 = -INFINITY, bv2 = -INFINITY;
    int32_t bi1 = 0x7fffffff, bi2 = 0x7fffffff;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      w8o_insert_top2(s_v1[b][w], s_i1[b][w], bv1, bi1, bv2, bi2);
      w8o_insert_top2(s_v2[b][w], s_i2[b][w], bv1, bi1, bv2, bi2);
    }
    const int64_t out_off =
        (static_cast<int64_t>(b_base + b) * static_cast<int64_t>(gridDim.x) +
         static_cast<int64_t>(blockIdx.x)) *
        4;
    part_packed[out_off + 0] = __float_as_int(bv1);
    part_packed[out_off + 1] = bi1;
    part_packed[out_off + 2] = __float_as_int(bv2);
    part_packed[out_off + 3] = bi2;
  }
}

__global__ void __launch_bounds__(64) w9f_dspark_markov_top2_reduce_kernel(
    const int32_t* __restrict__ part_packed,
    int32_t* __restrict__ packed_out,
    int32_t n_blocks) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t* base = part_packed + static_cast<int64_t>(b) * n_blocks * 4;
  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = 0x7fffffff, i2 = 0x7fffffff;
  if (tid < n_blocks) {
    v1 = __int_as_float(base[tid * 4 + 0]);
    i1 = base[tid * 4 + 1];
    v2 = __int_as_float(base[tid * 4 + 2]);
    i2 = base[tid * 4 + 3];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov1 = __shfl_xor_sync(0xffffffffu, v1, off, 32);
    const int32_t oi1 = __shfl_xor_sync(0xffffffffu, i1, off, 32);
    const float ov2 = __shfl_xor_sync(0xffffffffu, v2, off, 32);
    const int32_t oi2 = __shfl_xor_sync(0xffffffffu, i2, off, 32);
    w8o_insert_top2(ov1, oi1, v1, i1, v2, i2);
    w8o_insert_top2(ov2, oi2, v1, i1, v2, i2);
  }
  __shared__ float sv1[2], sv2[2];
  __shared__ int32_t si1[2], si2[2];
  if ((tid & 31) == 0) {
    const int w = tid >> 5;
    sv1[w] = v1;
    si1[w] = i1;
    sv2[w] = v2;
    si2[w] = i2;
  }
  __syncthreads();
  if (tid == 0) {
    float bv1 = sv1[0], bv2 = sv2[0];
    int32_t bi1 = si1[0], bi2 = si2[0];
    w8o_insert_top2(sv1[1], si1[1], bv1, bi1, bv2, bi2);
    w8o_insert_top2(sv2[1], si2[1], bv1, bi1, bv2, bi2);
    int32_t* dst = packed_out + static_cast<int64_t>(b) * 4;
    dst[0] = __float_as_int(bv1);
    dst[1] = bi1;
    dst[2] = __float_as_int(bv2);
    dst[3] = bi2;
  }
}

}  // namespace

void v13_dspark_markov_local_pack_argmax(const torch::Tensor& local_base_logits,
                                         const torch::Tensor& prev_ids,
                                         const torch::Tensor& markov_embed,
                                         const torch::Tensor& markov_head_shard,
                                         int64_t vocab_offset,
                                         bool fp32_logits,
                                         torch::Tensor& packed_out) {
  const torch::Tensor bl = local_base_logits.contiguous();
  const torch::Tensor pv = prev_ids.contiguous();
  const torch::Tensor em = markov_embed.contiguous();
  const torch::Tensor hd = markov_head_shard.contiguous();
  const int64_t B = bl.size(0);
  const int64_t v_local = hd.size(0);
  const int64_t rank_dim = hd.size(1);
  CHECK_EQ(bl.size(1), v_local);
  torch::DeviceGuard guard(bl.device());
  static const bool tcu_batched_markov = []() {
    const char* e = std::getenv("XLLM_DSV41_DRAFT_MARKOV_TCU_BATCHED");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  static const int64_t w7h_markov_tcu_min_b = []() {
    const char* e = std::getenv("XLLM_DSV41_W7H_MARKOV_TCU_MIN_B");
    return (e && e[0]) ? std::stoll(e) : int64_t{0};
  }();
  static const bool w5r_fast_markov = []() {
    const char* e = std::getenv("XLLM_DSV41_W5R_FAST_DRAFT_MARKOV");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  static const bool w8_fast_markov_batched = []() {
    const char* e = std::getenv("XLLM_DSV41_W8_FAST_MARKOV_BATCHED");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  if (w8_fast_markov_batched && B >= 1 && B <= 16 && rank_dim == 256) {
    struct W8MarkovScratch {
      torch::Tensor vals;
      torch::Tensor idxs;
      torch::Tensor done;
    };
    static std::mutex w8_mk_mu;
    static std::unordered_map<int32_t, W8MarkovScratch> w8_mk_map;
    W8MarkovScratch* sc_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lk(w8_mk_mu);
      auto& sc = w8_mk_map[bl.device().index()];
      if (!sc.vals.defined()) {
        sc.vals = torch::zeros({16 * 64}, bl.options().dtype(torch::kInt32));
        sc.idxs = torch::zeros({16 * 64}, bl.options().dtype(torch::kInt32));
        sc.done = torch::zeros({1}, bl.options().dtype(torch::kInt32));
      }
      sc_ptr = &sc;
    }
    const auto stream_w8 = v13_current_musa_stream(bl.device());
    uint32_t* vptr =
        reinterpret_cast<uint32_t*>(sc_ptr->vals.data_ptr<int32_t>());
    int32_t* iptr = sc_ptr->idxs.data_ptr<int32_t>();
    uint32_t* dptr =
        reinterpret_cast<uint32_t*>(sc_ptr->done.data_ptr<int32_t>());
    if (bl.scalar_type() == torch::kBFloat16) {
      w8_dspark_markov_single_batched_r256_kernel<c10::BFloat16>
          <<<60, 256, 0, stream_w8>>>(bl.data_ptr<c10::BFloat16>(),
                                      pv.data_ptr<int64_t>(),
                                      em.data_ptr<c10::BFloat16>(),
                                      hd.data_ptr<c10::BFloat16>(),
                                      vptr,
                                      iptr,
                                      dptr,
                                      packed_out.data_ptr<int32_t>(),
                                      static_cast<int32_t>(B),
                                      v_local,
                                      vocab_offset,
                                      fp32_logits);
    } else {
      w8_dspark_markov_single_batched_r256_kernel<float>
          <<<60, 256, 0, stream_w8>>>(bl.data_ptr<float>(),
                                      pv.data_ptr<int64_t>(),
                                      em.data_ptr<c10::BFloat16>(),
                                      hd.data_ptr<c10::BFloat16>(),
                                      vptr,
                                      iptr,
                                      dptr,
                                      packed_out.data_ptr<int32_t>(),
                                      static_cast<int32_t>(B),
                                      v_local,
                                      vocab_offset,
                                      fp32_logits);
    }
    v13_check_musa_kernel_launch("w8_dspark_markov_single_batched_r256");
    return;
  }
  static const bool w8l_fast_markov_split = []() {
    const char* e = std::getenv("XLLM_DSV41_W8L_FAST_MARKOV_SPLIT");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
  }();
  if ((tcu_batched_markov && B >= 2) || (w8l_fast_markov_split && B >= 1) ||
      (w7h_markov_tcu_min_b > 0 && B >= w7h_markov_tcu_min_b)) {
    const torch::Tensor emb = torch::embedding(em, pv);
    static const bool w9m_markov_pad16 = []() {
      const char* e = std::getenv("XLLM_DSV41_W9M_MARKOV_PAD16");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    torch::Tensor bias_raw;
    if (w9m_markov_pad16 && B > 0 && B < 16) {
      torch::Tensor emb_pad = torch::zeros({16, emb.size(1)}, emb.options());
      emb_pad.narrow(0, 0, B).copy_(emb);
      bias_raw = torch::linear(emb_pad, hd).narrow(0, 0, B);
    } else {
      bias_raw = torch::linear(emb, hd);
    }
    const torch::Tensor bias =
        bias_raw.is_contiguous() ? bias_raw : bias_raw.contiguous();
    const auto stream = v13_current_musa_stream(bl.device());
    if (w8l_fast_markov_split && B >= 1 && B <= 16) {
      struct W8lMarkovScratch {
        torch::Tensor vals;
        torch::Tensor idxs;
      };
      static std::mutex w8l_mk_mu;
      static std::unordered_map<int32_t, W8lMarkovScratch> w8l_mk_map;
      W8lMarkovScratch* sc_ptr = nullptr;
      {
        std::lock_guard<std::mutex> lk(w8l_mk_mu);
        auto& sc = w8l_mk_map[bl.device().index()];
        if (!sc.vals.defined()) {
          sc.vals =
              torch::empty({16 * 32}, bl.options().dtype(torch::kFloat32));
          sc.idxs = torch::empty({16 * 32}, bl.options().dtype(torch::kInt32));
        }
        sc_ptr = &sc;
      }
      const int32_t splits = std::min<int32_t>(
          30, std::max<int32_t>(1, 60 / static_cast<int32_t>(B)));
      const uint32_t grid = static_cast<uint32_t>(B * splits);
      if (bl.scalar_type() == torch::kBFloat16) {
        w8l_dspark_add_argmax_split_kernel<c10::BFloat16>
            <<<grid, 256, 0, stream>>>(bl.data_ptr<c10::BFloat16>(),
                                       bias.data_ptr<c10::BFloat16>(),
                                       sc_ptr->vals.data_ptr<float>(),
                                       sc_ptr->idxs.data_ptr<int32_t>(),
                                       v_local,
                                       vocab_offset,
                                       splits,
                                       fp32_logits);
      } else {
        w8l_dspark_add_argmax_split_kernel<float>
            <<<grid, 256, 0, stream>>>(bl.data_ptr<float>(),
                                       bias.data_ptr<c10::BFloat16>(),
                                       sc_ptr->vals.data_ptr<float>(),
                                       sc_ptr->idxs.data_ptr<int32_t>(),
                                       v_local,
                                       vocab_offset,
                                       splits,
                                       fp32_logits);
      }
      w8l_dspark_add_argmax_reduce_kernel<<<static_cast<uint32_t>(B),
                                            32,
                                            0,
                                            stream>>>(
          sc_ptr->vals.data_ptr<float>(),
          sc_ptr->idxs.data_ptr<int32_t>(),
          packed_out.data_ptr<int32_t>(),
          splits);
      v13_check_musa_kernel_launch("w8l_dspark_add_argmax_split");
      return;
    }
    if (bl.scalar_type() == torch::kBFloat16) {
      w5g_dspark_add_argmax_pack_kernel<c10::BFloat16>
          <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
              bl.data_ptr<c10::BFloat16>(),
              bias.data_ptr<c10::BFloat16>(),
              packed_out.data_ptr<int32_t>(),
              v_local,
              vocab_offset,
              fp32_logits);
    } else {
      w5g_dspark_add_argmax_pack_kernel<float>
          <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
              bl.data_ptr<float>(),
              bias.data_ptr<c10::BFloat16>(),
              packed_out.data_ptr<int32_t>(),
              v_local,
              vocab_offset,
              fp32_logits);
    }
    v13_check_musa_kernel_launch("w5g_dspark_add_argmax_pack");
    return;
  }
  const int64_t kBlocks = (w5r_fast_markov && B == 1) ? 60 : 128;
  const auto stream = v13_current_musa_stream(bl.device());
  const size_t smem = static_cast<size_t>(rank_dim * sizeof(float));
  if (w5r_fast_markov && B == 1) {
    // Persistent scratch for 60-block single-kernel last-block-reduces Markov
    // (zero alloc, -5 launches!)
    struct W5rMarkovScratch {
      torch::Tensor vals;
      torch::Tensor idxs;
      torch::Tensor done;
    };
    static std::mutex mk_mu;
    static std::unordered_map<int32_t, W5rMarkovScratch> mk_map;
    W5rMarkovScratch* sc_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lk(mk_mu);
      auto& sc = mk_map[bl.device().index()];
      if (!sc.vals.defined()) {
        sc.vals = torch::zeros({64}, bl.options().dtype(torch::kInt32));
        sc.idxs = torch::zeros({64}, bl.options().dtype(torch::kInt32));
        sc.done = torch::zeros({1}, bl.options().dtype(torch::kInt32));
      }
      sc_ptr = &sc;
    }
    uint32_t* vptr =
        reinterpret_cast<uint32_t*>(sc_ptr->vals.data_ptr<int32_t>());
    int32_t* iptr = sc_ptr->idxs.data_ptr<int32_t>();
    uint32_t* dptr =
        reinterpret_cast<uint32_t*>(sc_ptr->done.data_ptr<int32_t>());
    if (bl.scalar_type() == torch::kBFloat16) {
      w5r_dspark_markov_single_b1_kernel<c10::BFloat16>
          <<<60, 256, smem, stream>>>(bl.data_ptr<c10::BFloat16>(),
                                      pv.data_ptr<int64_t>(),
                                      em.data_ptr<c10::BFloat16>(),
                                      hd.data_ptr<c10::BFloat16>(),
                                      vptr,
                                      iptr,
                                      dptr,
                                      packed_out.data_ptr<int32_t>(),
                                      v_local,
                                      vocab_offset,
                                      rank_dim,
                                      fp32_logits);
    } else {
      w5r_dspark_markov_single_b1_kernel<float>
          <<<60, 256, smem, stream>>>(bl.data_ptr<float>(),
                                      pv.data_ptr<int64_t>(),
                                      em.data_ptr<c10::BFloat16>(),
                                      hd.data_ptr<c10::BFloat16>(),
                                      vptr,
                                      iptr,
                                      dptr,
                                      packed_out.data_ptr<int32_t>(),
                                      v_local,
                                      vocab_offset,
                                      rank_dim,
                                      fp32_logits);
    }
    v13_check_musa_kernel_launch("w5r_dspark_markov_single_b1");
    return;
  }
  static const bool w6p_shared_markov = []() {
    const char* e = std::getenv("XLLM_DSV41_W6P_SHARED_MARKOV_B4");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (w6p_shared_markov && rank_dim == 256 && (B == 2 || B == 3 || B == 4)) {
    constexpr int64_t kSharedBlocks = 120;
    torch::Tensor p_vals =
        torch::empty({B, kSharedBlocks}, bl.options().dtype(torch::kFloat32));
    torch::Tensor p_idxs =
        torch::empty({B, kSharedBlocks}, bl.options().dtype(torch::kInt32));
    auto launch_shared = [&](auto b_tag) {
      constexpr int kB = decltype(b_tag)::value;
      if (bl.scalar_type() == torch::kBFloat16) {
        w6p_dspark_markov_shared_b_kernel<c10::BFloat16, kB>
            <<<kSharedBlocks, 256, 0, stream>>>(bl.data_ptr<c10::BFloat16>(),
                                                pv.data_ptr<int64_t>(),
                                                em.data_ptr<c10::BFloat16>(),
                                                hd.data_ptr<c10::BFloat16>(),
                                                p_vals.data_ptr<float>(),
                                                p_idxs.data_ptr<int32_t>(),
                                                v_local,
                                                vocab_offset,
                                                fp32_logits);
      } else {
        w6p_dspark_markov_shared_b_kernel<float, kB>
            <<<kSharedBlocks, 256, 0, stream>>>(bl.data_ptr<float>(),
                                                pv.data_ptr<int64_t>(),
                                                em.data_ptr<c10::BFloat16>(),
                                                hd.data_ptr<c10::BFloat16>(),
                                                p_vals.data_ptr<float>(),
                                                p_idxs.data_ptr<int32_t>(),
                                                v_local,
                                                vocab_offset,
                                                fp32_logits);
      }
    };
    if (B == 2)
      launch_shared(std::integral_constant<int, 2>{});
    else if (B == 3)
      launch_shared(std::integral_constant<int, 3>{});
    else
      launch_shared(std::integral_constant<int, 4>{});
    v13_check_musa_kernel_launch("w6p_dspark_markov_shared_b");
    w5c_dspark_pack_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        p_vals.data_ptr<float>(),
        p_idxs.data_ptr<int32_t>(),
        packed_out.data_ptr<int32_t>(),
        kSharedBlocks);
    v13_check_musa_kernel_launch("w5c_dspark_pack_reduce");
    return;
  }
  static const bool w7a_unlock_m96_mk = []() {
    const char* e = std::getenv("XLLM_DSV41_W7A_UNLOCK_M96");
    return e != nullptr && e[0] == '1';
  }();
  if (w7a_unlock_m96_mk && w6p_shared_markov && rank_dim == 256 && B >= 5 &&
      B <= 16) {
    constexpr int64_t kSharedBlocks = 120;
    torch::Tensor p_vals =
        torch::empty({B, kSharedBlocks}, bl.options().dtype(torch::kFloat32));
    torch::Tensor p_idxs =
        torch::empty({B, kSharedBlocks}, bl.options().dtype(torch::kInt32));
    const dim3 g(static_cast<uint32_t>(kSharedBlocks),
                 static_cast<uint32_t>((B + 7) / 8));
    if (bl.scalar_type() == torch::kBFloat16) {
      w7a_dspark_markov_shared_b_chunk_kernel<c10::BFloat16, 8>
          <<<g, 256, 0, stream>>>(bl.data_ptr<c10::BFloat16>(),
                                  pv.data_ptr<int64_t>(),
                                  em.data_ptr<c10::BFloat16>(),
                                  hd.data_ptr<c10::BFloat16>(),
                                  p_vals.data_ptr<float>(),
                                  p_idxs.data_ptr<int32_t>(),
                                  v_local,
                                  vocab_offset,
                                  static_cast<int32_t>(B),
                                  fp32_logits);
    } else {
      w7a_dspark_markov_shared_b_chunk_kernel<float, 8>
          <<<g, 256, 0, stream>>>(bl.data_ptr<float>(),
                                  pv.data_ptr<int64_t>(),
                                  em.data_ptr<c10::BFloat16>(),
                                  hd.data_ptr<c10::BFloat16>(),
                                  p_vals.data_ptr<float>(),
                                  p_idxs.data_ptr<int32_t>(),
                                  v_local,
                                  vocab_offset,
                                  static_cast<int32_t>(B),
                                  fp32_logits);
    }
    v13_check_musa_kernel_launch("w7a_dspark_markov_shared_b_chunk");
    w5c_dspark_pack_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
        p_vals.data_ptr<float>(),
        p_idxs.data_ptr<int32_t>(),
        packed_out.data_ptr<int32_t>(),
        kSharedBlocks);
    v13_check_musa_kernel_launch("w5c_dspark_pack_reduce");
    return;
  }
  torch::Tensor p_vals =
      torch::empty({B, kBlocks}, bl.options().dtype(torch::kFloat32));
  torch::Tensor p_idxs =
      torch::empty({B, kBlocks}, bl.options().dtype(torch::kInt32));
  const dim3 grid1(static_cast<uint32_t>(kBlocks), static_cast<uint32_t>(B));
  if (bl.scalar_type() == torch::kBFloat16) {
    w5c_dspark_markov_local_stage1_kernel<c10::BFloat16>
        <<<grid1, 256, smem, stream>>>(bl.data_ptr<c10::BFloat16>(),
                                       pv.data_ptr<int64_t>(),
                                       em.data_ptr<c10::BFloat16>(),
                                       hd.data_ptr<c10::BFloat16>(),
                                       p_vals.data_ptr<float>(),
                                       p_idxs.data_ptr<int32_t>(),
                                       v_local,
                                       vocab_offset,
                                       rank_dim,
                                       fp32_logits);
  } else {
    w5c_dspark_markov_local_stage1_kernel<float>
        <<<grid1, 256, smem, stream>>>(bl.data_ptr<float>(),
                                       pv.data_ptr<int64_t>(),
                                       em.data_ptr<c10::BFloat16>(),
                                       hd.data_ptr<c10::BFloat16>(),
                                       p_vals.data_ptr<float>(),
                                       p_idxs.data_ptr<int32_t>(),
                                       v_local,
                                       vocab_offset,
                                       rank_dim,
                                       fp32_logits);
  }
  v13_check_musa_kernel_launch("w5c_dspark_markov_local_stage1");
  w5c_dspark_pack_reduce_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      p_vals.data_ptr<float>(),
      p_idxs.data_ptr<int32_t>(),
      packed_out.data_ptr<int32_t>(),
      kBlocks);
  v13_check_musa_kernel_launch("w5c_dspark_pack_reduce");
}

torch::Tensor v13_local_argmax_pack_bf16(const torch::Tensor& local_logits,
                                         int64_t vocab_offset) {
  const torch::Tensor ll = local_logits.contiguous();
  CHECK_EQ(ll.dim(), 2);
  CHECK_EQ(ll.scalar_type(), torch::kBFloat16);
  const int64_t M = ll.size(0);
  const int64_t v_local = ll.size(1);
  torch::DeviceGuard guard(ll.device());
  torch::Tensor packed =
      torch::empty({M, 4}, ll.options().dtype(torch::kInt32));
  if (M == 0) return packed;
  w5i_local_argmax_pack_bf16_kernel<<<static_cast<uint32_t>(M),
                                      256,
                                      0,
                                      v13_current_musa_stream(ll.device())>>>(
      ll.data_ptr<c10::BFloat16>(),
      packed.data_ptr<int32_t>(),
      v_local,
      vocab_offset);
  v13_check_musa_kernel_launch("w5i_local_argmax_pack_bf16");
  return packed;
}

void v13_dspark_reduce_tp_argmax_packed(const torch::Tensor& gathered_packed,
                                        torch::Tensor& prev_out,
                                        torch::Tensor& tokens_out,
                                        int64_t step_col) {
  const int64_t world = gathered_packed.size(0);
  const int64_t B = gathered_packed.size(1);
  const int64_t n_spec = tokens_out.size(1);
  torch::DeviceGuard guard(gathered_packed.device());
  w5c_dspark_reduce_tp_packed_kernel<<<static_cast<uint32_t>(B),
                                       32,
                                       0,
                                       v13_current_musa_stream(
                                           gathered_packed.device())>>>(
      gathered_packed.data_ptr<int32_t>(),
      prev_out.data_ptr<int64_t>(),
      tokens_out.data_ptr<int64_t>(),
      B,
      world,
      n_spec,
      step_col);
  v13_check_musa_kernel_launch("w5c_dspark_reduce_tp_packed");
}

void v13_w8o_dspark_markov_local_pack_top2(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out) {
  torch::DeviceGuard guard(local_base_logits.device());
  const torch::Tensor bl = local_base_logits.is_contiguous()
                               ? local_base_logits
                               : local_base_logits.contiguous();
  const torch::Tensor pv =
      prev_ids.is_contiguous() ? prev_ids : prev_ids.contiguous();
  const torch::Tensor em =
      markov_embed.is_contiguous() ? markov_embed : markov_embed.contiguous();
  const torch::Tensor hd = markov_head_shard.is_contiguous()
                               ? markov_head_shard
                               : markov_head_shard.contiguous();
  const int64_t B = bl.size(0);
  const int64_t v_local = bl.size(1);
  static const bool w9f_fast_top2 = []() {
    const char* e = std::getenv("XLLM_DSV41_W9F_FAST_TOP2_MARKOV");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (w9f_fast_top2 && B >= 1 && B <= 16 && v_local >= 1024 &&
      em.size(1) == 256 && hd.size(1) == 256 &&
      em.scalar_type() == torch::kBFloat16 &&
      hd.scalar_type() == torch::kBFloat16 &&
      pv.scalar_type() == torch::kInt64) {
    const auto stream = v13_current_musa_stream(bl.device());
    struct W9fTop2Buf {
      torch::Tensor part;
    };
    static std::mutex s_mu9;
    static std::unordered_map<int32_t, W9fTop2Buf> s_map9;
    int32_t* part_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lk(s_mu9);
      auto& buf = s_map9[bl.device().index()];
      if (!buf.part.defined() || buf.part.numel() < 16 * 60 * 4) {
        buf.part =
            torch::empty({16 * 60 * 4}, bl.options().dtype(torch::kInt32));
      }
      part_ptr = buf.part.data_ptr<int32_t>();
    }
    const int32_t gx = (B <= 8) ? 60 : 30;
    auto launch_t2 = [&](auto tag) {
      using LT = decltype(tag);
      const LT* bl_p = bl.data_ptr<LT>();
      if (B == 1) {
        w9f_dspark_markov_shared_b_top2_kernel<LT, 1>
            <<<dim3(gx, 1), 256, 0, stream>>>(bl_p,
                                              pv.data_ptr<int64_t>(),
                                              em.data_ptr<c10::BFloat16>(),
                                              hd.data_ptr<c10::BFloat16>(),
                                              part_ptr,
                                              v_local,
                                              vocab_offset,
                                              static_cast<int32_t>(B),
                                              fp32_logits);
      } else if (B <= 2) {
        w9f_dspark_markov_shared_b_top2_kernel<LT, 2>
            <<<dim3(gx, 1), 256, 0, stream>>>(bl_p,
                                              pv.data_ptr<int64_t>(),
                                              em.data_ptr<c10::BFloat16>(),
                                              hd.data_ptr<c10::BFloat16>(),
                                              part_ptr,
                                              v_local,
                                              vocab_offset,
                                              static_cast<int32_t>(B),
                                              fp32_logits);
      } else if (B <= 4) {
        w9f_dspark_markov_shared_b_top2_kernel<LT, 4>
            <<<dim3(gx, 1), 256, 0, stream>>>(bl_p,
                                              pv.data_ptr<int64_t>(),
                                              em.data_ptr<c10::BFloat16>(),
                                              hd.data_ptr<c10::BFloat16>(),
                                              part_ptr,
                                              v_local,
                                              vocab_offset,
                                              static_cast<int32_t>(B),
                                              fp32_logits);
      } else {
        const uint32_t gy = static_cast<uint32_t>((B + 7) / 8);
        w9f_dspark_markov_shared_b_top2_kernel<LT, 8>
            <<<dim3(gx, gy), 256, 0, stream>>>(bl_p,
                                               pv.data_ptr<int64_t>(),
                                               em.data_ptr<c10::BFloat16>(),
                                               hd.data_ptr<c10::BFloat16>(),
                                               part_ptr,
                                               v_local,
                                               vocab_offset,
                                               static_cast<int32_t>(B),
                                               fp32_logits);
      }
    };
    if (bl.scalar_type() == torch::kBFloat16)
      launch_t2(c10::BFloat16{});
    else
      launch_t2(float{});
    w9f_dspark_markov_top2_reduce_kernel<<<static_cast<uint32_t>(B),
                                           64,
                                           0,
                                           stream>>>(
        part_ptr, packed_out.data_ptr<int32_t>(), gx);
    v13_check_musa_kernel_launch("w9f_dspark_markov_shared_b_top2");
    return;
  }
  const torch::Tensor emb = torch::embedding(em, pv);
  const torch::Tensor bias_raw = torch::linear(emb, hd);
  const torch::Tensor bias =
      bias_raw.is_contiguous() ? bias_raw : bias_raw.contiguous();
  // W8R_TOP2_HOST_SPLIT
  const auto stream = v13_current_musa_stream(bl.device());
  if (B <= 8 && v_local >= 4096) {
    const int32_t splits = (B <= 2) ? 16 : ((B <= 4) ? 8 : 4);
    struct W8rTop2Scratch {
      torch::Tensor part;
    };
    static std::mutex s_mu;
    static std::unordered_map<int32_t, W8rTop2Scratch> s_map;
    W8rTop2Scratch* sc_ptr = nullptr;
    {
      std::lock_guard<std::mutex> lk(s_mu);
      auto& sc = s_map[bl.device().index()];
      if (!sc.part.defined() || sc.part.numel() < B * splits * 4) {
        sc.part =
            torch::empty({16 * 16 * 4}, bl.options().dtype(torch::kInt32));
      }
      sc_ptr = &sc;
    }
    const uint32_t grid = static_cast<uint32_t>(B * splits);
    if (bl.scalar_type() == torch::kBFloat16) {
      w8r_dspark_add_top2_split_kernel<c10::BFloat16>
          <<<grid, 256, 0, stream>>>(bl.data_ptr<c10::BFloat16>(),
                                     bias.data_ptr<c10::BFloat16>(),
                                     sc_ptr->part.data_ptr<int32_t>(),
                                     v_local,
                                     vocab_offset,
                                     splits,
                                     fp32_logits);
    } else {
      w8r_dspark_add_top2_split_kernel<float>
          <<<grid, 256, 0, stream>>>(bl.data_ptr<float>(),
                                     bias.data_ptr<c10::BFloat16>(),
                                     sc_ptr->part.data_ptr<int32_t>(),
                                     v_local,
                                     vocab_offset,
                                     splits,
                                     fp32_logits);
    }
    w8r_dspark_top2_split_reduce_kernel<<<static_cast<uint32_t>(B),
                                          32,
                                          0,
                                          stream>>>(
        sc_ptr->part.data_ptr<int32_t>(),
        packed_out.data_ptr<int32_t>(),
        splits);
    v13_check_musa_kernel_launch("w8r_dspark_add_top2_split");
    return;
  }
  if (bl.scalar_type() == torch::kBFloat16) {
    w8o_dspark_add_top2_pack_kernel<c10::BFloat16>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            bl.data_ptr<c10::BFloat16>(),
            bias.data_ptr<c10::BFloat16>(),
            packed_out.data_ptr<int32_t>(),
            v_local,
            vocab_offset,
            fp32_logits);
  } else {
    w8o_dspark_add_top2_pack_kernel<float>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            bl.data_ptr<float>(),
            bias.data_ptr<c10::BFloat16>(),
            packed_out.data_ptr<int32_t>(),
            v_local,
            vocab_offset,
            fp32_logits);
  }
  v13_check_musa_kernel_launch("w8o_dspark_add_top2_pack");
}

void v13_w8o_dspark_reduce_tp_top2_packed(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_out,
    torch::Tensor& prev_alt_out,
    torch::Tensor& tokens_out,
    float low_conf_margin,
    const std::optional<torch::Tensor>& margin0_out) {
  torch::DeviceGuard guard(gathered_packed.device());
  const torch::Tensor gp = gathered_packed.is_contiguous()
                               ? gathered_packed
                               : gathered_packed.contiguous();
  const int64_t world = gp.size(0);
  const int64_t B = gp.size(1);
  const int64_t out_cols = tokens_out.size(1);
  CHECK_GE(out_cols, 7);
  float* m0_ptr = (margin0_out.has_value() && margin0_out->defined())
                      ? margin0_out->data_ptr<float>()
                      : nullptr;
  const auto stream = v13_current_musa_stream(gp.device());
  w8o_dspark_reduce_tp_top2_packed_kernel<<<static_cast<uint32_t>(B),
                                            32,
                                            0,
                                            stream>>>(
      gp.data_ptr<int32_t>(),
      prev_main_out.data_ptr<int64_t>(),
      prev_alt_out.data_ptr<int64_t>(),
      tokens_out.data_ptr<int64_t>(),
      m0_ptr,
      world,
      B,
      out_cols,
      low_conf_margin);
  v13_check_musa_kernel_launch("w8o_dspark_reduce_tp_top2_packed");
}

void v13_w8t_dspark_reduce_tp_top2_depth1(const torch::Tensor& gathered_packed,
                                          const torch::Tensor& margin0_in,
                                          torch::Tensor& prev_main_out,
                                          torch::Tensor& prev_alt_inout,
                                          torch::Tensor& best_depth_out,
                                          torch::Tensor& tokens_out,
                                          float low_conf_margin,
                                          float d1_margin_bias) {
  torch::DeviceGuard guard(gathered_packed.device());
  const torch::Tensor gp = gathered_packed.is_contiguous()
                               ? gathered_packed
                               : gathered_packed.contiguous();
  const int64_t world = gp.size(0);
  const int64_t B = gp.size(1);
  const int64_t out_cols = tokens_out.size(1);
  CHECK_GE(out_cols, 8);
  const auto stream = v13_current_musa_stream(gp.device());
  w8t_dspark_reduce_tp_top2_depth1_kernel<<<static_cast<uint32_t>(B),
                                            32,
                                            0,
                                            stream>>>(
      gp.data_ptr<int32_t>(),
      margin0_in.data_ptr<float>(),
      prev_main_out.data_ptr<int64_t>(),
      prev_alt_inout.data_ptr<int64_t>(),
      best_depth_out.data_ptr<int32_t>(),
      tokens_out.data_ptr<int64_t>(),
      world,
      B,
      out_cols,
      low_conf_margin,
      d1_margin_bias);
  v13_check_musa_kernel_launch("w8t_dspark_reduce_tp_top2_depth1");
}

void v13_w8t_dspark_markov_local_pack_argmax_sel(
    const torch::Tensor& local_logits_3d,
    const torch::Tensor& best_depth_in,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out) {
  torch::DeviceGuard guard(local_logits_3d.device());
  const torch::Tensor bl = local_logits_3d.is_contiguous()
                               ? local_logits_3d
                               : local_logits_3d.contiguous();
  const torch::Tensor pv =
      prev_ids.is_contiguous() ? prev_ids : prev_ids.contiguous();
  const torch::Tensor em =
      markov_embed.is_contiguous() ? markov_embed : markov_embed.contiguous();
  const torch::Tensor hd = markov_head_shard.is_contiguous()
                               ? markov_head_shard
                               : markov_head_shard.contiguous();
  const int64_t B = bl.size(0);
  const int64_t v_local = bl.size(2);
  const torch::Tensor emb = torch::embedding(em, pv);
  static const bool w9m_markov_sel_pad16 = []() {
    const char* e = std::getenv("XLLM_DSV41_W9M_MARKOV_PAD16");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  torch::Tensor bias_raw;
  if (w9m_markov_sel_pad16 && B > 0 && B < 16) {
    torch::Tensor emb_pad = torch::zeros({16, emb.size(1)}, emb.options());
    emb_pad.narrow(0, 0, B).copy_(emb);
    bias_raw = torch::linear(emb_pad, hd).narrow(0, 0, B);
  } else {
    bias_raw = torch::linear(emb, hd);
  }
  const torch::Tensor bias =
      bias_raw.is_contiguous() ? bias_raw : bias_raw.contiguous();
  // Wave 9J: 8/16-way Split-V for B<=8 (16..64 blocks -> -130us/step on Draft
  // Branch-B!)
  const auto stream = v13_current_musa_stream(bl.device());
  if (B <= 8 && v_local >= 4096) {
    const int32_t split_v = (B <= 2) ? 16 : 8;
    torch::Tensor part = torch::empty(
        {B, split_v, 2}, packed_out.options().dtype(torch::kInt32));
    if (bl.scalar_type() == torch::kBFloat16) {
      w9j_dspark_add_argmax_sel_splitv_p1_kernel<c10::BFloat16>
          <<<dim3(static_cast<uint32_t>(split_v), static_cast<uint32_t>(B)),
             256,
             0,
             stream>>>(bl.data_ptr<c10::BFloat16>(),
                       best_depth_in.data_ptr<int32_t>(),
                       bias.data_ptr<c10::BFloat16>(),
                       part.data_ptr<int32_t>(),
                       v_local,
                       vocab_offset,
                       split_v,
                       fp32_logits);
    } else {
      w9j_dspark_add_argmax_sel_splitv_p1_kernel<float>
          <<<dim3(static_cast<uint32_t>(split_v), static_cast<uint32_t>(B)),
             256,
             0,
             stream>>>(bl.data_ptr<float>(),
                       best_depth_in.data_ptr<int32_t>(),
                       bias.data_ptr<c10::BFloat16>(),
                       part.data_ptr<int32_t>(),
                       v_local,
                       vocab_offset,
                       split_v,
                       fp32_logits);
    }
    w9j_dspark_add_argmax_sel_splitv_p2_kernel<<<static_cast<uint32_t>(B),
                                                 32,
                                                 0,
                                                 stream>>>(
        part.data_ptr<int32_t>(), packed_out.data_ptr<int32_t>(), split_v);
  } else if (bl.scalar_type() == torch::kBFloat16) {
    w8t_dspark_add_argmax_sel_kernel<c10::BFloat16>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            bl.data_ptr<c10::BFloat16>(),
            best_depth_in.data_ptr<int32_t>(),
            bias.data_ptr<c10::BFloat16>(),
            packed_out.data_ptr<int32_t>(),
            v_local,
            vocab_offset,
            fp32_logits);
  } else {
    w8t_dspark_add_argmax_sel_kernel<float>
        <<<static_cast<uint32_t>(B), 256, 0, stream>>>(
            bl.data_ptr<float>(),
            best_depth_in.data_ptr<int32_t>(),
            bias.data_ptr<c10::BFloat16>(),
            packed_out.data_ptr<int32_t>(),
            v_local,
            vocab_offset,
            fp32_logits);
  }
  v13_check_musa_kernel_launch("w8t_dspark_add_argmax_sel");
}

void v13_w8r_assemble_tree_step(const torch::Tensor& dspark_in,
                                const torch::Tensor& suf_in,
                                const torch::Tensor& suf_mode_in,
                                torch::Tensor& out_draft,
                                torch::Tensor& positions_inout,
                                int64_t K,
                                bool always_tree_dspark) {
  torch::DeviceGuard guard(dspark_in.device());
  const torch::Tensor ds =
      dspark_in.is_contiguous() ? dspark_in : dspark_in.contiguous();
  const int64_t B = ds.size(0);
  const int64_t dsp_cols = ds.size(1);
  const int64_t Q = K + 1;
  const int64_t* suf_ptr = (suf_in.defined() && suf_in.numel() > 0)
                               ? suf_in.data_ptr<int64_t>()
                               : nullptr;
  const int64_t suf_cols =
      (suf_ptr != nullptr && suf_in.dim() == 2) ? suf_in.size(1) : 0;
  const int32_t* mode_ptr = (suf_mode_in.defined() && suf_mode_in.numel() >= B)
                                ? suf_mode_in.data_ptr<int32_t>()
                                : nullptr;
  const int64_t pos_axes =
      (positions_inout.dim() == 2) ? positions_inout.size(0) : 1;
  CHECK(positions_inout.is_contiguous());
  const auto stream = v13_current_musa_stream(ds.device());
  if (positions_inout.scalar_type() == torch::kInt64) {
    w8r_assemble_tree_step_kernel<int64_t>
        <<<static_cast<uint32_t>(B), 32, 0, stream>>>(
            ds.data_ptr<int64_t>(),
            suf_ptr,
            mode_ptr,
            out_draft.data_ptr<int64_t>(),
            positions_inout.data_ptr<int64_t>(),
            B,
            dsp_cols,
            suf_cols,
            K,
            Q,
            pos_axes,
            always_tree_dspark);
  } else {
    w8r_assemble_tree_step_kernel<int32_t>
        <<<static_cast<uint32_t>(B), 32, 0, stream>>>(
            ds.data_ptr<int64_t>(),
            suf_ptr,
            mode_ptr,
            out_draft.data_ptr<int64_t>(),
            positions_inout.data_ptr<int32_t>(),
            B,
            dsp_cols,
            suf_cols,
            K,
            Q,
            pos_axes,
            always_tree_dspark);
  }
  v13_check_musa_kernel_launch("w8r_assemble_tree_step");
}

void v13_w8o_tree_2b_fix_idx_scores(const torch::Tensor& local_q,
                                    const torch::Tensor& index_cache,
                                    const torch::Tensor& req_index_tables,
                                    const torch::Tensor& local_w,
                                    const torch::Tensor& positions_all,
                                    torch::Tensor& local_scores,
                                    int64_t tok0,
                                    int64_t local_toks,
                                    int64_t per_req_q,
                                    int64_t ratio,
                                    int64_t committed,
                                    int64_t table_req_base) {
  if ((per_req_q != 6 && per_req_q != 8 && per_req_q != 10) ||
      local_toks <= 0 || !local_scores.defined())
    return;  // W9R_FIX_IDX_HOST_Q6_Q8_Q10
  torch::DeviceGuard guard(local_scores.device());
  const torch::Tensor lq =
      local_q.is_contiguous() ? local_q : local_q.contiguous();
  const torch::Tensor ic =
      index_cache.is_contiguous() ? index_cache : index_cache.contiguous();
  const torch::Tensor it =
      (req_index_tables.dim() == 1 ? req_index_tables.unsqueeze(0)
                                   : req_index_tables)
          .contiguous();
  const torch::Tensor lw =
      local_w.is_contiguous() ? local_w : local_w.contiguous();
  const torch::Tensor pa = positions_all.is_contiguous()
                               ? positions_all
                               : positions_all.contiguous();
  const auto stream = v13_current_musa_stream(local_scores.device());
  const int64_t num_blocks = ic.size(0);
  const int64_t block_size = ic.size(1);
  const int64_t tbl_rows = it.size(0);
  const int64_t tbl_cols = it.size(1);

  auto dispatch_pos = [&](auto* score_ptr, auto* tbl_ptr) {
    using ScoreT = std::remove_pointer_t<decltype(score_ptr)>;
    using TableT =
        std::remove_const_t<std::remove_pointer_t<decltype(tbl_ptr)>>;
    if (pa.scalar_type() == torch::kInt64) {
      w8o_tree_2b_fix_idx_scores_kernel<ScoreT, TableT, int64_t>
          <<<static_cast<uint32_t>(local_toks), 128, 0, stream>>>(
              lq.data_ptr<c10::BFloat16>(),
              ic.data_ptr<c10::BFloat16>(),
              tbl_ptr,
              lw.data_ptr<c10::BFloat16>(),
              pa.data_ptr<int64_t>(),
              score_ptr,
              tok0,
              per_req_q,
              ratio,
              committed,
              block_size,
              num_blocks,
              tbl_cols,
              table_req_base,
              tbl_rows);
    } else {
      w8o_tree_2b_fix_idx_scores_kernel<ScoreT, TableT, int32_t>
          <<<static_cast<uint32_t>(local_toks), 128, 0, stream>>>(
              lq.data_ptr<c10::BFloat16>(),
              ic.data_ptr<c10::BFloat16>(),
              tbl_ptr,
              lw.data_ptr<c10::BFloat16>(),
              pa.data_ptr<int32_t>(),
              score_ptr,
              tok0,
              per_req_q,
              ratio,
              committed,
              block_size,
              num_blocks,
              tbl_cols,
              table_req_base,
              tbl_rows);
    }
  };
  auto dispatch_tbl = [&](auto* score_ptr) {
    if (it.scalar_type() == torch::kInt32) {
      dispatch_pos(score_ptr, it.data_ptr<int32_t>());
    } else {
      dispatch_pos(score_ptr, it.data_ptr<int64_t>());
    }
  };
  if (local_scores.scalar_type() == torch::kBFloat16) {
    dispatch_tbl(local_scores.data_ptr<c10::BFloat16>());
  } else {
    dispatch_tbl(local_scores.data_ptr<float>());
  }
  v13_check_musa_kernel_launch("w8o_tree_2b_fix_idx_scores");
}

}  // namespace xllm::kernel::musa
