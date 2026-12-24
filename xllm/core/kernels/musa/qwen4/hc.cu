/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/qwen4/kernel_utils.cuh"

namespace xllm::kernel::musa {
using namespace qwen4_detail;
namespace {

__global__ void __launch_bounds__(kThreads)
    qwen4_hc_grouped_gemma_rms_norm_kernel(const Bf16* __restrict__ streams,
                                           const Bf16* __restrict__ weight,
                                           Bf16* __restrict__ out,
                                           int32_t hc_count,
                                           int32_t hidden_size,
                                           float eps) {
  const int32_t block_id = static_cast<int32_t>(blockIdx.x);
  const int32_t row = block_id / hc_count;
  const int32_t hc = block_id % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vectors = hidden_size / kBf16PerVec;

  const int64_t row_base =
      (static_cast<int64_t>(row) * hc_count + hc) * hidden_size;
  const int64_t weight_base = static_cast<int64_t>(hc) * hidden_size;

  const uint4* x_vec = reinterpret_cast<const uint4*>(streams + row_base);
  const uint4* w_vec = reinterpret_cast<const uint4*>(weight + weight_base);
  uint4* y_vec = reinterpret_cast<uint4*>(out + row_base);

  __shared__ float warp_sums[kWarps];
  float local_sq = 0.0f;

  if (vectors == kThreads) {
    float xf[8];
    float wf[8];
    unpack_bf16x8(x_vec[tid], xf);
    unpack_bf16x8(w_vec[tid], wf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      local_sq = fmaf(xf[i], xf[i], local_sq);
    }
    const float sum_sq = block_reduce_sum_once(local_sq, warp_sums);
    const float inv_rms =
        rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = xf[i] * inv_rms * (1.0f + wf[i]);
    }
    y_vec[tid] = pack_bf16x8(yf);
    return;
  }

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float xf[8];
    unpack_bf16x8(x_vec[v], xf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      local_sq = fmaf(xf[i], xf[i], local_sq);
    }
  }
  const float sum_sq = block_reduce_sum_once(local_sq, warp_sums);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float xf[8];
    float wf[8];
    unpack_bf16x8(x_vec[v], xf);
    unpack_bf16x8(w_vec[v], wf);
    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = xf[i] * inv_rms * (1.0f + wf[i]);
    }
    y_vec[v] = pack_bf16x8(yf);
  }
}

__global__ void __launch_bounds__(kThreads)
    qwen4_hc_combine_kernel(const Bf16* __restrict__ streams,
                            const Bf16* __restrict__ block_output,
                            const Bf16* __restrict__ injection,
                            Bf16* __restrict__ out,
                            int32_t rows,
                            int32_t hc_count,
                            int32_t hidden_size) {
  const int32_t vectors_per_h = hidden_size / kBf16PerVec;
  const int64_t total_vectors =
      static_cast<int64_t>(rows) * hc_count * vectors_per_h;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vectors) {
    return;
  }
  const int32_t vec = static_cast<int32_t>(idx % vectors_per_h);
  const int64_t rh = idx / vectors_per_h;
  const int32_t hc = static_cast<int32_t>(rh % hc_count);
  const int32_t row = static_cast<int32_t>(rh / hc_count);

  float w = 1.0f;
  if (injection != nullptr) {
    const float inj =
        __bfloat162float(injection[static_cast<int64_t>(row) * hc_count + hc]);
    w = 2.0f * sigmoid_f32(inj / static_cast<float>(hc_count));
  }

  float sf[8];
  float bf[8];
  unpack_bf16x8(reinterpret_cast<const uint4*>(streams)[idx], sf);
  unpack_bf16x8(
      reinterpret_cast<const uint4*>(
          block_output)[static_cast<int64_t>(row) * vectors_per_h + vec],
      bf);
  float mf[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    mf[i] = sf[i] + __fmul_rn(bf[i], w);
  }
  reinterpret_cast<uint4*>(out)[idx] = pack_bf16x8(mf);
}

template <bool kExact2048, bool kHasInjection>
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_combine_and_norm_kernel(const Bf16* __restrict__ streams,
                                     const Bf16* __restrict__ block_output,
                                     const Bf16* __restrict__ injection,
                                     const Bf16* __restrict__ norm_weight,
                                     Bf16* __restrict__ mixed_out,
                                     Bf16* __restrict__ normed_out,
                                     int32_t hc_count,
                                     int32_t hidden_size,
                                     float inv_hc_count,
                                     float eps) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t hc = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  float w = 1.0f;
  if constexpr (kHasInjection) {
    const float inj =
        __bfloat162float(injection[static_cast<int64_t>(row) * hc_count + hc]);
    w = 2.0f * sigmoid_f32(inj * inv_hc_count);
  }

  constexpr int32_t kFixedHidden = 2048;
  const int32_t eff_hidden = kExact2048 ? kFixedHidden : hidden_size;
  const int64_t row_hc_base =
      (static_cast<int64_t>(row) * hc_count + hc) * eff_hidden;
  const int64_t block_base = static_cast<int64_t>(row) * eff_hidden;
  const int64_t weight_base = static_cast<int64_t>(hc) * eff_hidden;

  const uint4* s_vec = reinterpret_cast<const uint4*>(streams + row_hc_base);
  const uint4* b_vec =
      reinterpret_cast<const uint4*>(block_output + block_base);
  const uint4* w_vec =
      reinterpret_cast<const uint4*>(norm_weight + weight_base);
  uint4* m_vec = reinterpret_cast<uint4*>(mixed_out + row_hc_base);
  uint4* n_vec = reinterpret_cast<uint4*>(normed_out + row_hc_base);

  __shared__ float warp_sums[kWarps];
  float local_sq = 0.0f;

  if constexpr (kExact2048) {
    const uint4 s_raw = s_vec[tid];
    const uint4 b_raw = b_vec[tid];
    const uint4 w_raw = w_vec[tid];
    float sf[8];
    float bf[8];
    unpack_bf16x8(s_raw, sf);
    unpack_bf16x8(b_raw, bf);

    float mf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      mf[i] = fmaf(bf[i], w, sf[i]);
    }
    const uint4 m_raw = pack_bf16x8(mf);
    m_vec[tid] = m_raw;

    unpack_bf16x8(m_raw, mf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      local_sq = fmaf(mf[i], mf[i], local_sq);
    }
    const float sum_sq = block_reduce_sum_once(local_sq, warp_sums);
    const float inv_rms =
        rsqrtf(sum_sq * (1.0f / static_cast<float>(kFixedHidden)) + eps);

    float wf[8];
    unpack_bf16x8(w_raw, wf);
    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = mf[i] * inv_rms * (1.0f + wf[i]);
    }
    n_vec[tid] = pack_bf16x8(yf);
    return;
  }

  const int32_t vectors = hidden_size / kBf16PerVec;
  for (int32_t v = tid; v < vectors; v += kThreads) {
    float sf[8];
    float bf[8];
    unpack_bf16x8(s_vec[v], sf);
    unpack_bf16x8(b_vec[v], bf);
    float mf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      mf[i] = fmaf(bf[i], w, sf[i]);
    }
    const uint4 m_raw = pack_bf16x8(mf);
    m_vec[v] = m_raw;
    unpack_bf16x8(m_raw, mf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      local_sq = fmaf(mf[i], mf[i], local_sq);
    }
  }
  const float sum_sq = block_reduce_sum_once(local_sq, warp_sums);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float mf[8];
    float wf[8];
    unpack_bf16x8(m_vec[v], mf);
    unpack_bf16x8(w_vec[v], wf);
    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = mf[i] * inv_rms * (1.0f + wf[i]);
    }
    n_vec[v] = pack_bf16x8(yf);
  }
}

// Merged single-CTA 4-stream combine+norm for prefill (rows > 8, hc=4, h=2048):
// reads block_output once per row and performs one __syncthreads() across all 4
// streams.
template <bool kHasInjection>
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_combine_and_norm_hc4_h2048_merged_kernel(
        const Bf16* __restrict__ streams,
        const Bf16* __restrict__ block_output,
        const Bf16* __restrict__ injection,
        const Bf16* __restrict__ norm_weight,
        Bf16* __restrict__ mixed_out,
        Bf16* __restrict__ normed_out,
        float eps) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / kWarpThreads;
  const int32_t lane = tid % kWarpThreads;

  float w[4];
  if constexpr (kHasInjection) {
    const Bf16* inj_row = injection + static_cast<int64_t>(row) * 4;
#pragma unroll
    for (int32_t hc = 0; hc < 4; ++hc) {
      w[hc] = 2.0f * sigmoid_f32(__bfloat162float(inj_row[hc]) * 0.25f);
    }
  } else {
#pragma unroll
    for (int32_t hc = 0; hc < 4; ++hc) {
      w[hc] = 1.0f;
    }
  }

  const uint4 b_raw = reinterpret_cast<const uint4*>(
      block_output + static_cast<int64_t>(row) * 2048)[tid];
  const uint4* s_base = reinterpret_cast<const uint4*>(
                            streams + static_cast<int64_t>(row) * 8192) +
                        tid;
  const uint4* w_base = reinterpret_cast<const uint4*>(norm_weight) + tid;
  uint4* m_base =
      reinterpret_cast<uint4*>(mixed_out + static_cast<int64_t>(row) * 8192) +
      tid;
  uint4* n_base =
      reinterpret_cast<uint4*>(normed_out + static_cast<int64_t>(row) * 8192) +
      tid;

  const uint4 s_raw[4] = {s_base[0], s_base[256], s_base[512], s_base[768]};
  float bf[8];
  unpack_bf16x8(b_raw, bf);

  uint4 m_raw[4];
  __shared__ float warp_sums[4][kWarps];
#pragma unroll
  for (int32_t hc = 0; hc < 4; ++hc) {
    float sf[8];
    float mf[8];
    unpack_bf16x8(s_raw[hc], sf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      mf[i] = fmaf(bf[i], w[hc], sf[i]);
    }
    m_raw[hc] = pack_bf16x8(mf);
    m_base[hc * 256] = m_raw[hc];
    unpack_bf16x8(m_raw[hc], mf);
    float lsq = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      lsq = fmaf(mf[i], mf[i], lsq);
    }
    lsq = warp_reduce_sum(lsq);
    if (lane == 0) {
      warp_sums[hc][warp] = lsq;
    }
  }
  __syncthreads();

#pragma unroll
  for (int32_t hc = 0; hc < 4; ++hc) {
    float sum_sq = 0.0f;
#pragma unroll
    for (int32_t k = 0; k < kWarps; ++k) {
      sum_sq += warp_sums[hc][k];
    }
    const float inv_rms = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);
    float mf[8];
    float wf[8];
    float yf[8];
    unpack_bf16x8(m_raw[hc], mf);
    unpack_bf16x8(w_base[hc * 256], wf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = mf[i] * inv_rms * (1.0f + wf[i]);
    }
    n_base[hc * 256] = pack_bf16x8(yf);
  }
}

// Fast 16-byte warp-per-row path for lowrank=256 and 16B-aligned stride (e.g.
// 264): 8 warps = 8 rows per CTA, 1 uint4 load/store per lane.
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_split_silu_scale_vec8_warp_kernel(
        const Bf16* __restrict__ down_inject,
        Bf16* __restrict__ lowrank_out,
        Bf16* __restrict__ inject_out,
        int32_t rows,
        int32_t in_stride,
        int32_t inject_channels,
        float inv_hc) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpThreads;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpThreads;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * kWarps + warp;
  if (row >= rows) {
    return;
  }
  const Bf16* src_row = down_inject + static_cast<int64_t>(row) * in_stride;
  const uint4 raw = reinterpret_cast<const uint4*>(src_row)[lane];
  float xf[8];
  unpack_bf16x8(raw, xf);
  float yf[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const float scaled = xf[i] * inv_hc;
    yf[i] = scaled * sigmoid_f32(scaled);
  }
  reinterpret_cast<uint4*>(lowrank_out + static_cast<int64_t>(row) *
                                             256)[lane] = pack_bf16x8(yf);
  if (inject_out != nullptr && lane == 0) {
    Bf16* dst_inj = inject_out + static_cast<int64_t>(row) * inject_channels;
    if (inject_channels == 4) {
      *reinterpret_cast<uint2*>(dst_inj) =
          *reinterpret_cast<const uint2*>(src_row + 256);
    } else {
      for (int32_t c = 0; c < inject_channels; ++c) {
        dst_inj[c] = src_row[256 + c];
      }
    }
  }
}

// Handles arbitrary in_stride = lowrank + inject_channels (including 260, which
// is 8-byte aligned per row rather than 16-byte aligned).
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_split_silu_scale_vec4_kernel(const Bf16* __restrict__ down_inject,
                                          Bf16* __restrict__ lowrank_out,
                                          Bf16* __restrict__ inject_out,
                                          int32_t rows,
                                          int32_t in_stride,
                                          int32_t lowrank,
                                          int32_t inject_channels,
                                          float inv_hc) {
  const int32_t vecs_per_row = lowrank / 4;
  const int64_t total_vecs = static_cast<int64_t>(rows) * vecs_per_row;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const int32_t row = static_cast<int32_t>(idx / vecs_per_row);
  const int32_t v = static_cast<int32_t>(idx % vecs_per_row);

  const Bf16* src_row = down_inject + static_cast<int64_t>(row) * in_stride;
  const uint2 raw = reinterpret_cast<const uint2*>(src_row)[v];
  float xf[4];
  unpack_bf16x4(raw, xf);
  float yf[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const float scaled = xf[i] * inv_hc;
    yf[i] = scaled * sigmoid_f32(scaled);
  }
  reinterpret_cast<uint2*>(lowrank_out)[idx] = pack_bf16x4(yf);

  if (inject_out != nullptr && v == 0) {
    Bf16* dst_inj = inject_out + static_cast<int64_t>(row) * inject_channels;
    for (int32_t c = 0; c < inject_channels; ++c) {
      dst_inj[c] = src_row[lowrank + c];
    }
  }
}

__global__ void __launch_bounds__(kThreads)
    qwen4_hc_split_silu_scale_scalar_kernel(
        const Bf16* __restrict__ down_inject,
        Bf16* __restrict__ lowrank_out,
        Bf16* __restrict__ inject_out,
        int32_t rows,
        int32_t in_stride,
        int32_t lowrank,
        int32_t inject_channels,
        float inv_hc) {
  const int64_t total = static_cast<int64_t>(rows) * lowrank;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int32_t row = static_cast<int32_t>(idx / lowrank);
  const int32_t col = static_cast<int32_t>(idx % lowrank);
  const Bf16* src_row = down_inject + static_cast<int64_t>(row) * in_stride;
  const float scaled = __bfloat162float(src_row[col]) * inv_hc;
  lowrank_out[idx] = __float2bfloat16_rn(scaled * sigmoid_f32(scaled));
  if (inject_out != nullptr && col < inject_channels) {
    inject_out[static_cast<int64_t>(row) * inject_channels + col] =
        src_row[lowrank + col];
  }
}

template <bool kHc4H2048>
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_gate_mix_kernel(const Bf16* __restrict__ normed,
                             const Bf16* __restrict__ gate,
                             Bf16* __restrict__ out,
                             int32_t rows,
                             int32_t channels,
                             int32_t hidden_size) {
  const int32_t hc_count = kHc4H2048 ? 4 : channels;
  const int32_t vectors_per_h = (kHc4H2048 ? 2048 : hidden_size) / kBf16PerVec;
  const int64_t total_vectors = static_cast<int64_t>(rows) * vectors_per_h;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vectors) {
    return;
  }
  const int32_t row = static_cast<int32_t>(idx / vectors_per_h);
  const int32_t vec = static_cast<int32_t>(idx % vectors_per_h);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t hc = 0; hc < hc_count; ++hc) {
    const int64_t off =
        (static_cast<int64_t>(row) * hc_count + hc) * vectors_per_h + vec;
    float nf[8];
    float gf[8];
    unpack_bf16x8(reinterpret_cast<const uint4*>(normed)[off], nf);
    unpack_bf16x8(reinterpret_cast<const uint4*>(gate)[off], gf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc[i] += __fmul_rn(nf[i], sigmoid_f32(gf[i]));
    }
  }
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc[i] *= inv_hc;
  }
  reinterpret_cast<uint4*>(out)[idx] = pack_bf16x8(acc);
}

// Fused HC down_proj + silu(down / hc_count) + optional inject_proj.
// Streaming 128-bit uint4 loop with zero local-array register spill.
template <int32_t kRows, bool kExactRows>
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_down_silu_inject_kernel(const Bf16* __restrict__ normed,
                                     const Bf16* __restrict__ weight,
                                     Bf16* __restrict__ lowrank_out,
                                     Bf16* __restrict__ inject_out,
                                     int32_t total_rows,
                                     int32_t lowrank_cols,
                                     int32_t inject_cols,
                                     int32_t k,
                                     float inv_hc) {
  __shared__ float warp_partials[kWarps][kRows];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / kWarpThreads;
  const int32_t lane = tid % kWarpThreads;
  const int32_t col = static_cast<int32_t>(blockIdx.x);
  const int32_t row_base =
      kExactRows ? 0 : (static_cast<int32_t>(blockIdx.y) * kRows);
  const int32_t total_cols = lowrank_cols + inject_cols;
  if (col >= total_cols || (!kExactRows && row_base >= total_rows)) {
    return;
  }

  const uint4* w_vec =
      reinterpret_cast<const uint4*>(weight + static_cast<int64_t>(col) * k);
  const int32_t vectors = k / kBf16PerVec;

  float acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    acc[r] = 0.0f;
  }

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float wf[8];
    unpack_bf16x8(w_vec[v], wf);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      const int32_t gr = row_base + r;
      if (kExactRows || gr < total_rows) {
        const uint4* x_vec = reinterpret_cast<const uint4*>(
            normed + static_cast<int64_t>(gr) * k);
        float xf[8];
        unpack_bf16x8(x_vec[v], xf);
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
          acc[r] = fmaf(wf[e], xf[e], acc[r]);
        }
      }
    }
  }

#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const float val = warp_reduce_sum(acc[r]);
    if (lane == 0) {
      warp_partials[warp][r] = val;
    }
  }
  __syncthreads();

  if (tid < kRows) {
    const int32_t gr = row_base + tid;
    if (kExactRows || gr < total_rows) {
      float sum = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w) {
        sum += warp_partials[w][tid];
      }
      if (col < lowrank_cols) {
        // Strictly match qwen4.py: F.silu(down_bf16 / hc_count).
        const float down_bf16 = bf16_round(sum);
        const float scaled = down_bf16 * inv_hc;
        lowrank_out[static_cast<int64_t>(gr) * lowrank_cols + col] =
            __float2bfloat16_rn(scaled * sigmoid_f32(scaled));
      } else if (inject_out != nullptr) {
        inject_out[static_cast<int64_t>(gr) * inject_cols +
                   (col - lowrank_cols)] = __float2bfloat16_rn(sum);
      }
    }
  }
}

template <int32_t kRows, int32_t kHcFixed, bool kExactRows>
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_up_gate_mix_k256_kernel(const Bf16* __restrict__ lowrank,
                                     const Bf16* __restrict__ up_weight,
                                     const Bf16* __restrict__ normed,
                                     Bf16* __restrict__ out,
                                     int32_t total_rows,
                                     int32_t hc_count,
                                     int32_t hidden_size) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpThreads;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpThreads;
  const int32_t h = static_cast<int32_t>(blockIdx.x) * kWarps + warp;
  const int32_t row_base =
      kExactRows ? 0 : (static_cast<int32_t>(blockIdx.y) * kRows);
  if (h >= hidden_size || (!kExactRows && row_base >= total_rows)) {
    return;
  }

  float lr[kRows][8];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const int32_t gr = row_base + r;
    if (kExactRows || gr < total_rows) {
      const uint4 raw = reinterpret_cast<const uint4*>(
          lowrank + static_cast<int64_t>(gr) * 256)[lane];
      unpack_bf16x8(raw, lr[r]);
    } else {
#pragma unroll
      for (int32_t e = 0; e < 8; ++e) {
        lr[r][e] = 0.0f;
      }
    }
  }

  float mix_acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    mix_acc[r] = 0.0f;
  }

  const int32_t hc_iters = (kHcFixed > 0) ? kHcFixed : hc_count;
  const int32_t hyper = hc_iters * hidden_size;
  if constexpr (kHcFixed > 0) {
    // Pre-issue all kHcFixed 128-bit weight loads before computing FMAs.
    uint4 w_raws[kHcFixed];
#pragma unroll
    for (int32_t hc = 0; hc < kHcFixed; ++hc) {
      const int64_t col = static_cast<int64_t>(hc) * hidden_size + h;
      w_raws[hc] = reinterpret_cast<const uint4*>(up_weight + col * 256)[lane];
    }
#pragma unroll
    for (int32_t hc = 0; hc < kHcFixed; ++hc) {
      const int64_t col = static_cast<int64_t>(hc) * hidden_size + h;
      float wf[8];
      unpack_bf16x8(w_raws[hc], wf);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const int32_t gr = row_base + r;
        float dot = 0.0f;
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
          dot = fmaf(lr[r][e], wf[e], dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0 && (kExactRows || gr < total_rows)) {
          const float gate_bf16 = bf16_round(dot);
          const float n_val =
              __bfloat162float(normed[static_cast<int64_t>(gr) * hyper + col]);
          mix_acc[r] = fmaf(n_val, sigmoid_f32(gate_bf16), mix_acc[r]);
        }
      }
    }
  } else {
    for (int32_t hc = 0; hc < hc_count; ++hc) {
      const int64_t col = static_cast<int64_t>(hc) * hidden_size + h;
      float wf[8];
      unpack_bf16x8(reinterpret_cast<const uint4*>(up_weight + col * 256)[lane],
                    wf);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const int32_t gr = row_base + r;
        float dot = 0.0f;
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
          dot = fmaf(lr[r][e], wf[e], dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0 && (kExactRows || gr < total_rows)) {
          const float gate_bf16 = bf16_round(dot);
          const float n_val =
              __bfloat162float(normed[static_cast<int64_t>(gr) * hyper + col]);
          mix_acc[r] = fmaf(n_val, sigmoid_f32(gate_bf16), mix_acc[r]);
        }
      }
    }
  }

  if (lane == 0) {
    const float inv_hc = 1.0f / static_cast<float>(hc_iters);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      const int32_t gr = row_base + r;
      if (kExactRows || gr < total_rows) {
        out[static_cast<int64_t>(gr) * hidden_size + h] =
            __float2bfloat16_rn(mix_acc[r] * inv_hc);
      }
    }
  }
}

}  // namespace

torch::Tensor qwen4_hc_grouped_gemma_rms_norm(const torch::Tensor& streams,
                                              const torch::Tensor& weight,
                                              double eps) {
  CHECK_EQ(streams.dim(), 3);
  CHECK_EQ(streams.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weight.scalar_type(), torch::kBFloat16);
  auto s_c = streams.contiguous();
  auto w_c = weight.contiguous();
  const int64_t rows = s_c.size(0);
  const int64_t hc_count = s_c.size(1);
  const int64_t hidden = s_c.size(2);
  CHECK_EQ(w_c.numel(), hc_count * hidden);
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK(is_16b_aligned(s_c) && is_16b_aligned(w_c));

  auto out = torch::empty_like(s_c);
  if (rows == 0) {
    return out;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(s_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int32_t blocks = static_cast<int32_t>(rows * hc_count);
  qwen4_hc_grouped_gemma_rms_norm_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const Bf16*>(s_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(hc_count),
      static_cast<int32_t>(hidden),
      static_cast<float>(eps));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

torch::Tensor qwen4_hc_combine(const torch::Tensor& streams,
                               const torch::Tensor& block_output,
                               const std::optional<torch::Tensor>& injection) {
  CHECK_EQ(streams.dim(), 3);
  CHECK_EQ(block_output.dim(), 2);
  auto s_c = streams.contiguous();
  auto b_c = block_output.contiguous();
  const int64_t rows = s_c.size(0);
  const int64_t hc_count = s_c.size(1);
  const int64_t hidden = s_c.size(2);
  CHECK_EQ(b_c.size(0), rows);
  CHECK_EQ(b_c.size(1), hidden);
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK_EQ(s_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(b_c.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(s_c) && is_16b_aligned(b_c));

  torch::Tensor inj_c;
  const Bf16* inj_ptr = nullptr;
  if (injection.has_value() && injection->defined()) {
    inj_c = injection->reshape({rows, hc_count}).contiguous();
    CHECK_EQ(inj_c.scalar_type(), torch::kBFloat16);
    inj_ptr = reinterpret_cast<const Bf16*>(inj_c.data_ptr<c10::BFloat16>());
  }

  auto out = torch::empty_like(s_c);
  if (rows == 0) {
    return out;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(s_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t total_vectors = rows * hc_count * (hidden / kBf16PerVec);
  const int32_t blocks =
      static_cast<int32_t>((total_vectors + kThreads - 1) / kThreads);
  qwen4_hc_combine_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const Bf16*>(s_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(b_c.data_ptr<c10::BFloat16>()),
      inj_ptr,
      reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(hc_count),
      static_cast<int32_t>(hidden));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> qwen4_hc_combine_and_norm(
    const torch::Tensor& streams,
    const torch::Tensor& block_output,
    const std::optional<torch::Tensor>& injection,
    const torch::Tensor& norm_weight,
    double eps) {
  CHECK_EQ(streams.dim(), 3);
  CHECK_EQ(block_output.dim(), 2);
  auto s_c = streams.contiguous();
  auto b_c = block_output.contiguous();
  auto w_c = norm_weight.contiguous();
  const int64_t rows = s_c.size(0);
  const int64_t hc_count = s_c.size(1);
  const int64_t hidden = s_c.size(2);
  CHECK_EQ(b_c.size(0), rows);
  CHECK_EQ(b_c.size(1), hidden);
  CHECK_EQ(w_c.numel(), hc_count * hidden);
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK_EQ(s_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(b_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(w_c.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(s_c) && is_16b_aligned(b_c) && is_16b_aligned(w_c));

  torch::Tensor inj_c;
  const Bf16* inj_ptr = nullptr;
  if (injection.has_value() && injection->defined()) {
    inj_c = injection->reshape({rows, hc_count}).contiguous();
    CHECK_EQ(inj_c.scalar_type(), torch::kBFloat16);
    inj_ptr = reinterpret_cast<const Bf16*>(inj_c.data_ptr<c10::BFloat16>());
  }

  auto mixed_out = torch::empty_like(s_c);
  auto normed_out = torch::empty({rows, hc_count * hidden}, s_c.options());
  if (rows == 0) {
    return {mixed_out, normed_out};
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(s_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const dim3 grid(
      static_cast<unsigned int>(rows), static_cast<unsigned int>(hc_count), 1);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const auto* s_ptr =
      reinterpret_cast<const Bf16*>(s_c.data_ptr<c10::BFloat16>());
  const auto* b_ptr =
      reinterpret_cast<const Bf16*>(b_c.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>());
  auto* m_ptr = reinterpret_cast<Bf16*>(mixed_out.data_ptr<c10::BFloat16>());
  auto* n_ptr = reinterpret_cast<Bf16*>(normed_out.data_ptr<c10::BFloat16>());
  if (hidden == 2048 && hc_count == 4 && rows > 8) {
    if (inj_ptr != nullptr) {
      qwen4_hc_combine_and_norm_hc4_h2048_merged_kernel<true>
          <<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
              s_ptr,
              b_ptr,
              inj_ptr,
              w_ptr,
              m_ptr,
              n_ptr,
              static_cast<float>(eps));
    } else {
      qwen4_hc_combine_and_norm_hc4_h2048_merged_kernel<false>
          <<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
              s_ptr,
              b_ptr,
              nullptr,
              w_ptr,
              m_ptr,
              n_ptr,
              static_cast<float>(eps));
    }
  } else if (hidden == 2048) {
    if (inj_ptr != nullptr) {
      qwen4_hc_combine_and_norm_kernel<true, true>
          <<<grid, kThreads, 0, stream>>>(s_ptr,
                                          b_ptr,
                                          inj_ptr,
                                          w_ptr,
                                          m_ptr,
                                          n_ptr,
                                          static_cast<int32_t>(hc_count),
                                          2048,
                                          inv_hc,
                                          static_cast<float>(eps));
    } else {
      qwen4_hc_combine_and_norm_kernel<true, false>
          <<<grid, kThreads, 0, stream>>>(s_ptr,
                                          b_ptr,
                                          nullptr,
                                          w_ptr,
                                          m_ptr,
                                          n_ptr,
                                          static_cast<int32_t>(hc_count),
                                          2048,
                                          inv_hc,
                                          static_cast<float>(eps));
    }
  } else {
    if (inj_ptr != nullptr) {
      qwen4_hc_combine_and_norm_kernel<false, true>
          <<<grid, kThreads, 0, stream>>>(s_ptr,
                                          b_ptr,
                                          inj_ptr,
                                          w_ptr,
                                          m_ptr,
                                          n_ptr,
                                          static_cast<int32_t>(hc_count),
                                          static_cast<int32_t>(hidden),
                                          inv_hc,
                                          static_cast<float>(eps));
    } else {
      qwen4_hc_combine_and_norm_kernel<false, false>
          <<<grid, kThreads, 0, stream>>>(s_ptr,
                                          b_ptr,
                                          nullptr,
                                          w_ptr,
                                          m_ptr,
                                          n_ptr,
                                          static_cast<int32_t>(hc_count),
                                          static_cast<int32_t>(hidden),
                                          inv_hc,
                                          static_cast<float>(eps));
    }
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {mixed_out, normed_out};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
qwen4_hc_split_silu_scale(const torch::Tensor& down_inject,
                          int64_t lowrank,
                          int64_t inject_channels,
                          int64_t hc_count) {
  auto flat = down_inject.reshape({-1, down_inject.size(-1)}).contiguous();
  CHECK_EQ(flat.scalar_type(), torch::kBFloat16);
  const int64_t rows = flat.size(0);
  const int64_t in_stride = flat.size(1);
  CHECK_GE(in_stride, lowrank + inject_channels);

  auto lowrank_out = torch::empty({rows, lowrank}, flat.options());
  std::optional<torch::Tensor> inject_opt = std::nullopt;
  Bf16* inj_ptr = nullptr;
  if (inject_channels > 0) {
    inject_opt = torch::empty({rows, inject_channels}, flat.options());
    inj_ptr = reinterpret_cast<Bf16*>(inject_opt->data_ptr<c10::BFloat16>());
  }
  if (rows == 0) {
    return {lowrank_out, inject_opt};
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(flat));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  if (lowrank == 256 && in_stride % 8 == 0 && is_16b_aligned(flat) &&
      is_16b_aligned(lowrank_out) &&
      (inject_channels == 0 || inject_channels != 4 ||
       is_8b_aligned(*inject_opt))) {
    const int32_t blocks = static_cast<int32_t>((rows + kWarps - 1) / kWarps);
    qwen4_hc_split_silu_scale_vec8_warp_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const Bf16*>(flat.data_ptr<c10::BFloat16>()),
        reinterpret_cast<Bf16*>(lowrank_out.data_ptr<c10::BFloat16>()),
        inj_ptr,
        static_cast<int32_t>(rows),
        static_cast<int32_t>(in_stride),
        static_cast<int32_t>(inject_channels),
        inv_hc);
  } else if (lowrank % 4 == 0 && in_stride % 4 == 0 && is_8b_aligned(flat) &&
             is_8b_aligned(lowrank_out)) {
    const int64_t total_vecs = rows * (lowrank / 4);
    const int32_t blocks =
        static_cast<int32_t>((total_vecs + kThreads - 1) / kThreads);
    qwen4_hc_split_silu_scale_vec4_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const Bf16*>(flat.data_ptr<c10::BFloat16>()),
        reinterpret_cast<Bf16*>(lowrank_out.data_ptr<c10::BFloat16>()),
        inj_ptr,
        static_cast<int32_t>(rows),
        static_cast<int32_t>(in_stride),
        static_cast<int32_t>(lowrank),
        static_cast<int32_t>(inject_channels),
        inv_hc);
  } else {
    const int64_t total = rows * lowrank;
    const int32_t blocks =
        static_cast<int32_t>((total + kThreads - 1) / kThreads);
    qwen4_hc_split_silu_scale_scalar_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const Bf16*>(flat.data_ptr<c10::BFloat16>()),
        reinterpret_cast<Bf16*>(lowrank_out.data_ptr<c10::BFloat16>()),
        inj_ptr,
        static_cast<int32_t>(rows),
        static_cast<int32_t>(in_stride),
        static_cast<int32_t>(lowrank),
        static_cast<int32_t>(inject_channels),
        inv_hc);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {lowrank_out, inject_opt};
}

torch::Tensor qwen4_hc_gate_mix(const torch::Tensor& normed,
                                const torch::Tensor& gate,
                                int64_t hc_count) {
  const int64_t rows = normed.size(0);
  const int64_t hyper = (rows > 0) ? (normed.numel() / rows) : 0;
  CHECK_EQ(normed.numel(), rows * hyper);
  CHECK_EQ(gate.numel(), rows * hyper);
  auto n_flat = normed.contiguous().reshape({rows, hyper});
  auto g_flat = gate.contiguous().reshape({rows, hyper});
  CHECK_EQ(hyper % hc_count, 0);
  const int64_t hidden = hyper / hc_count;
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK_EQ(n_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(g_flat.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(n_flat) && is_16b_aligned(g_flat));

  auto out = torch::empty({rows, hidden}, n_flat.options());
  if (rows == 0) {
    return out;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(n_flat));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t total_vectors = rows * (hidden / kBf16PerVec);
  const int32_t blocks =
      static_cast<int32_t>((total_vectors + kThreads - 1) / kThreads);
  const auto* normed_ptr =
      reinterpret_cast<const Bf16*>(n_flat.data_ptr<c10::BFloat16>());
  const auto* gate_ptr =
      reinterpret_cast<const Bf16*>(g_flat.data_ptr<c10::BFloat16>());
  auto* out_ptr = reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>());
  if (hc_count == 4 && hidden == 2048) {
    qwen4_hc_gate_mix_kernel<true><<<blocks, kThreads, 0, stream>>>(
        normed_ptr, gate_ptr, out_ptr, static_cast<int32_t>(rows), 4, 2048);
  } else {
    qwen4_hc_gate_mix_kernel<false>
        <<<blocks, kThreads, 0, stream>>>(normed_ptr,
                                          gate_ptr,
                                          out_ptr,
                                          static_cast<int32_t>(rows),
                                          static_cast<int32_t>(hc_count),
                                          static_cast<int32_t>(hidden));
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
qwen4_hc_down_silu_inject(const torch::Tensor& normed,
                          const torch::Tensor& weight,
                          int64_t lowrank,
                          int64_t inject_channels,
                          int64_t hc_count) {
  auto n_c = normed.contiguous();
  auto w_c = weight.contiguous();
  check_aligned_bf16(n_c, 2, "normed");
  check_aligned_bf16(w_c, 2, "weight");
  CHECK_GT(lowrank, 0);
  CHECK_GE(inject_channels, 0);
  CHECK_GT(hc_count, 0);
  const int64_t rows = n_c.size(0);
  const int64_t k = n_c.size(1);
  CHECK_EQ(w_c.size(1), k);
  CHECK_LE(lowrank, w_c.size(0));
  CHECK_LE(inject_channels, w_c.size(0) - lowrank);
  CHECK_EQ(k % kBf16PerVec, 0);

  auto lowrank_out = torch::empty({rows, lowrank}, n_c.options());
  std::optional<torch::Tensor> inject_opt = std::nullopt;
  Bf16* inj_ptr = nullptr;
  if (inject_channels > 0) {
    inject_opt = torch::empty({rows, inject_channels}, n_c.options());
    inj_ptr = reinterpret_cast<Bf16*>(inject_opt->data_ptr<c10::BFloat16>());
  }
  if (rows == 0) {
    return {lowrank_out, inject_opt};
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(n_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const auto* n_ptr =
      reinterpret_cast<const Bf16*>(n_c.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>());
  auto* lo_ptr = reinterpret_cast<Bf16*>(lowrank_out.data_ptr<c10::BFloat16>());

  const int32_t total_cols = static_cast<int32_t>(lowrank + inject_channels);
  const int32_t rows_i = static_cast<int32_t>(rows);
  const int32_t lr_i = static_cast<int32_t>(lowrank);
  const int32_t inj_i = static_cast<int32_t>(inject_channels);
  const int32_t k_i = static_cast<int32_t>(k);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
#define LAUNCH_HC_DOWN(R, EXACT)                                             \
  qwen4_hc_down_silu_inject_kernel<R, EXACT><<<grid, kThreads, 0, stream>>>( \
      n_ptr, w_ptr, lo_ptr, inj_ptr, rows_i, lr_i, inj_i, k_i, inv_hc)

  if (rows <= 8) {
    const dim3 grid(static_cast<unsigned int>(total_cols), 1, 1);
    switch (rows) {
      case 1:
        LAUNCH_HC_DOWN(1, true);
        break;
      case 2:
        LAUNCH_HC_DOWN(2, true);
        break;
      case 3:
        LAUNCH_HC_DOWN(3, true);
        break;
      case 4:
        LAUNCH_HC_DOWN(4, true);
        break;
      case 5:
        LAUNCH_HC_DOWN(5, true);
        break;
      case 6:
        LAUNCH_HC_DOWN(6, true);
        break;
      case 7:
        LAUNCH_HC_DOWN(7, true);
        break;
      default:
        LAUNCH_HC_DOWN(8, true);
        break;
    }
  } else {
    const dim3 grid(static_cast<unsigned int>(total_cols),
                    static_cast<unsigned int>((rows + 7) / 8),
                    1);
    LAUNCH_HC_DOWN(8, false);
  }
#undef LAUNCH_HC_DOWN

  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {lowrank_out, inject_opt};
}

torch::Tensor qwen4_hc_up_gate_mix(const torch::Tensor& lowrank,
                                   const torch::Tensor& up_weight,
                                   const torch::Tensor& normed,
                                   int64_t hc_count) {
  auto lr_c = lowrank.contiguous();
  auto w_c = up_weight.contiguous();
  check_aligned_bf16(lr_c, 2, "lr_c");
  check_aligned_bf16(w_c, 2, "w_c");
  CHECK_EQ(lr_c.size(1), 256);
  CHECK_EQ(w_c.size(1), 256);
  const int64_t rows = lr_c.size(0);
  const int64_t hyper = w_c.size(0);
  CHECK_EQ(normed.numel(), rows * hyper);
  auto n_c = normed.contiguous().reshape({rows, hyper});
  CHECK_EQ(hyper % hc_count, 0);
  const int64_t hidden = hyper / hc_count;
  CHECK_EQ(n_c.scalar_type(), torch::kBFloat16);

  auto out = torch::empty({rows, hidden}, lr_c.options());
  if (rows == 0) {
    return out;
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(lr_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const auto* lr_ptr =
      reinterpret_cast<const Bf16*>(lr_c.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>());
  const auto* n_ptr =
      reinterpret_cast<const Bf16*>(n_c.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>());

  const unsigned int blocks_x =
      static_cast<unsigned int>((hidden + kWarps - 1) / kWarps);
  const int32_t rows_i = static_cast<int32_t>(rows);
  const int32_t hc_i = static_cast<int32_t>(hc_count);
  const int32_t h_i = static_cast<int32_t>(hidden);

#define LAUNCH_HC_UP(R, HC, EXACT)               \
  qwen4_hc_up_gate_mix_k256_kernel<R, HC, EXACT> \
      <<<grid, kThreads, 0, stream>>>(           \
          lr_ptr, w_ptr, n_ptr, o_ptr, rows_i, hc_i, h_i)

  if (rows <= 8) {
    const dim3 grid(blocks_x, 1, 1);
    if (hc_count == 4) {
      switch (rows) {
        case 1:
          LAUNCH_HC_UP(1, 4, true);
          break;
        case 2:
          LAUNCH_HC_UP(2, 4, true);
          break;
        case 3:
          LAUNCH_HC_UP(3, 4, true);
          break;
        case 4:
          LAUNCH_HC_UP(4, 4, true);
          break;
        case 5:
          LAUNCH_HC_UP(5, 4, true);
          break;
        case 6:
          LAUNCH_HC_UP(6, 4, true);
          break;
        case 7:
          LAUNCH_HC_UP(7, 4, true);
          break;
        default:
          LAUNCH_HC_UP(8, 4, true);
          break;
      }
    } else {
      switch (rows) {
        case 1:
          LAUNCH_HC_UP(1, 0, true);
          break;
        case 2:
          LAUNCH_HC_UP(2, 0, true);
          break;
        case 3:
          LAUNCH_HC_UP(3, 0, true);
          break;
        case 4:
          LAUNCH_HC_UP(4, 0, true);
          break;
        case 5:
          LAUNCH_HC_UP(5, 0, true);
          break;
        case 6:
          LAUNCH_HC_UP(6, 0, true);
          break;
        case 7:
          LAUNCH_HC_UP(7, 0, true);
          break;
        default:
          LAUNCH_HC_UP(8, 0, true);
          break;
      }
    }
  } else {
    const dim3 grid(blocks_x, static_cast<unsigned int>((rows + 7) / 8), 1);
    if (hc_count == 4) {
      LAUNCH_HC_UP(8, 4, false);
    } else {
      LAUNCH_HC_UP(8, 0, false);
    }
  }
#undef LAUNCH_HC_UP

  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

}  // namespace xllm::kernel::musa
