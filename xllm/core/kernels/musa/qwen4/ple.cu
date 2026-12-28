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
#include <cstring>
#include <optional>
#include <tuple>
#include <vector>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/qwen4/kernel_utils.cuh"

namespace xllm::kernel::musa {
using namespace qwen4_detail;
namespace {

const void* ple_table_pointer(const torch::Tensor& table,
                              const torch::Device& device) {
  if (!table.device().is_cpu()) {
    CHECK_EQ(table.device(), device);
    return table.data_ptr();
  }
  void* mapped = nullptr;
  CHECK_EQ(musaHostGetDevicePointer(&mapped, table.data_ptr(), 0), musaSuccess)
      << "PLE requires a device-mapped pinned host table";
  return mapped;
}

__global__ void __launch_bounds__(kThreads)
    qwen4_ple_gate_and_conv_norm_kernel(const Bf16* __restrict__ key,
                                        const Bf16* __restrict__ value,
                                        const Bf16* __restrict__ streams,
                                        const Bf16* __restrict__ norm_key,
                                        const Bf16* __restrict__ norm_query,
                                        const Bf16* __restrict__ norm_conv,
                                        Bf16* __restrict__ gated_out,
                                        Bf16* __restrict__ conv_in_out,
                                        int32_t hc_count,
                                        int32_t hidden_size,
                                        float eps) {
  __shared__ float warp_sums[kWarps];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t hc = static_cast<int32_t>(blockIdx.y);
  const int32_t vectors = hidden_size / kBf16PerVec;

  const int64_t base_hc =
      (static_cast<int64_t>(t) * hc_count + hc) * hidden_size;
  const int64_t w_base = static_cast<int64_t>(hc) * hidden_size;
  const int64_t v_base = static_cast<int64_t>(t) * hidden_size;

  const uint4* k_vec = reinterpret_cast<const uint4*>(key + base_hc);
  const uint4* s_vec = reinterpret_cast<const uint4*>(streams + base_hc);
  const uint4* v_vec = reinterpret_cast<const uint4*>(value + v_base);
  const uint4* nk_vec = reinterpret_cast<const uint4*>(norm_key + w_base);
  const uint4* nq_vec = reinterpret_cast<const uint4*>(norm_query + w_base);
  const uint4* nc_vec = reinterpret_cast<const uint4*>(norm_conv + w_base);
  uint4* g_vec = reinterpret_cast<uint4*>(gated_out + base_hc);
  uint4* c_vec = reinterpret_cast<uint4*>(conv_in_out + base_hc);

  const float inv_h = 1.0f / static_cast<float>(hidden_size);

  if (vectors == kThreads) {
    // Fast single-pass register-resident path for hidden_size == 2048.
    float kf[8];
    float qf[8];
    unpack_bf16x8(k_vec[tid], kf);
    unpack_bf16x8(s_vec[tid], qf);

    float k_sq = 0.0f;
    float q_sq = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      k_sq = fmaf(kf[i], kf[i], k_sq);
      q_sq = fmaf(qf[i], qf[i], q_sq);
    }
    const float k_rstd =
        rsqrtf(block_reduce_sum(k_sq, warp_sums) * inv_h + eps);
    const float q_rstd =
        rsqrtf(block_reduce_sum(q_sq, warp_sums) * inv_h + eps);

    float nkf[8];
    float nqf[8];
    unpack_bf16x8(nk_vec[tid], nkf);
    unpack_bf16x8(nq_vec[tid], nqf);

    float dot_local = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float kn = bf16_round(kf[i] * k_rstd * (1.0f + nkf[i]));
      const float qn = bf16_round(qf[i] * q_rstd * (1.0f + nqf[i]));
      dot_local = fmaf(kn, qn, dot_local);
    }
    const float dot_bf = bf16_round(block_reduce_sum(dot_local, warp_sums));
    const float score =
        bf16_round(dot_bf * rsqrtf(static_cast<float>(hidden_size)));
    const float sgn = (score > 0.0f) ? 1.0f : ((score < 0.0f) ? -1.0f : 0.0f);
    const float mag = sqrtf(fmaxf(fabsf(score), 1e-6f));
    const float gate_val = bf16_round(sigmoid_f32(sgn * mag));

    float vf[8];
    unpack_bf16x8(v_vec[tid], vf);
    float gf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      gf[i] = gate_val * vf[i];
    }
    const uint4 g_raw = pack_bf16x8(gf);
    g_vec[tid] = g_raw;
    unpack_bf16x8(g_raw, gf);

    float g_sq = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      g_sq = fmaf(gf[i], gf[i], g_sq);
    }
    const float g_rstd =
        rsqrtf(block_reduce_sum(g_sq, warp_sums) * inv_h + eps);

    float ncf[8];
    unpack_bf16x8(nc_vec[tid], ncf);
    float cf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      cf[i] = gf[i] * g_rstd * (1.0f + ncf[i]);
    }
    c_vec[tid] = pack_bf16x8(cf);
    return;
  }

  // General hidden_size % 8 == 0 path.
  float k_sq = 0.0f;
  float q_sq = 0.0f;
  for (int32_t v = tid; v < vectors; v += kThreads) {
    float kf[8];
    float qf[8];
    unpack_bf16x8(k_vec[v], kf);
    unpack_bf16x8(s_vec[v], qf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      k_sq = fmaf(kf[i], kf[i], k_sq);
      q_sq = fmaf(qf[i], qf[i], q_sq);
    }
  }
  const float k_rstd = rsqrtf(block_reduce_sum(k_sq, warp_sums) * inv_h + eps);
  const float q_rstd = rsqrtf(block_reduce_sum(q_sq, warp_sums) * inv_h + eps);

  float dot_local = 0.0f;
  for (int32_t v = tid; v < vectors; v += kThreads) {
    float kf[8];
    float qf[8];
    float nkf[8];
    float nqf[8];
    unpack_bf16x8(k_vec[v], kf);
    unpack_bf16x8(s_vec[v], qf);
    unpack_bf16x8(nk_vec[v], nkf);
    unpack_bf16x8(nq_vec[v], nqf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float kn = bf16_round(kf[i] * k_rstd * (1.0f + nkf[i]));
      const float qn = bf16_round(qf[i] * q_rstd * (1.0f + nqf[i]));
      dot_local = fmaf(kn, qn, dot_local);
    }
  }
  const float dot_bf = bf16_round(block_reduce_sum(dot_local, warp_sums));
  const float score =
      bf16_round(dot_bf * rsqrtf(static_cast<float>(hidden_size)));
  const float sgn = (score > 0.0f) ? 1.0f : ((score < 0.0f) ? -1.0f : 0.0f);
  const float mag = sqrtf(fmaxf(fabsf(score), 1e-6f));
  const float gate_val = bf16_round(sigmoid_f32(sgn * mag));

  float g_sq = 0.0f;
  for (int32_t v = tid; v < vectors; v += kThreads) {
    float vf[8];
    unpack_bf16x8(v_vec[v], vf);
    float gf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      gf[i] = gate_val * vf[i];
    }
    const uint4 g_raw = pack_bf16x8(gf);
    g_vec[v] = g_raw;
    unpack_bf16x8(g_raw, gf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      g_sq = fmaf(gf[i], gf[i], g_sq);
    }
  }
  const float g_rstd = rsqrtf(block_reduce_sum(g_sq, warp_sums) * inv_h + eps);

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float gf[8];
    float ncf[8];
    unpack_bf16x8(g_vec[v], gf);
    unpack_bf16x8(nc_vec[v], ncf);
    float cf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      cf[i] = gf[i] * g_rstd * (1.0f + ncf[i]);
    }
    c_vec[v] = pack_bf16x8(cf);
  }
}

// Vectorized 128-bit PLE dilated short conv + SiLU + residual add.
// Reads directly from history [num_seqs, state_len, C] and conv_input
// [num_seqs * tokens_per_seq, C], avoiding torch.cat allocation in prefill.
__global__ void __launch_bounds__(kThreads)
    qwen4_ple_short_conv_silu_add_vec8_kernel(
        const Bf16* __restrict__ conv_input,
        const Bf16* __restrict__ gated,
        const Bf16* __restrict__ streams,
        const Bf16* __restrict__ history_3d,
        const Bf16* __restrict__ conv_weight,  // [C, conv_kernel]
        Bf16* __restrict__ out,
        int32_t num_seqs,
        int32_t tokens_per_seq,
        int32_t channels,
        int32_t state_len,
        int32_t conv_kernel,
        int32_t dilation) {
  const int32_t vectors_per_row = channels / kBf16PerVec;
  const int32_t vec = static_cast<int32_t>(blockIdx.x) * kThreads +
                      static_cast<int32_t>(threadIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t total_rows = num_seqs * tokens_per_seq;
  if (vec >= vectors_per_row || row >= total_rows) {
    return;
  }
  const int32_t s = row / tokens_per_seq;
  const int32_t t = row % tokens_per_seq;
  const int32_t padded_pos = state_len + t;
  const int32_t c_base = vec * kBf16PerVec;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t k = 0; k < conv_kernel; ++k) {
    const int32_t src_pos = padded_pos - (conv_kernel - 1 - k) * dilation;
    const uint4 x_raw =
        (src_pos < state_len)
            ? reinterpret_cast<const uint4*>(
                  history_3d)[(static_cast<int64_t>(s) * state_len + src_pos) *
                                  vectors_per_row +
                              vec]
            : reinterpret_cast<const uint4*>(
                  conv_input)[(static_cast<int64_t>(s) * tokens_per_seq +
                               (src_pos - state_len)) *
                                  vectors_per_row +
                              vec];
    float xf[8];
    unpack_bf16x8(x_raw, xf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float w = __bfloat162float(
          conv_weight[static_cast<int64_t>(c_base + i) * conv_kernel + k]);
      acc[i] = fmaf(xf[i], w, acc[i]);
    }
  }

  const int64_t row_vec_idx = static_cast<int64_t>(row) * vectors_per_row + vec;
  float gf[8];
  float sf[8];
  unpack_bf16x8(reinterpret_cast<const uint4*>(gated)[row_vec_idx], gf);
  unpack_bf16x8(reinterpret_cast<const uint4*>(streams)[row_vec_idx], sf);

  float out_f[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const float conv_bf = bf16_round(acc[i]);
    const float act_bf = bf16_round(conv_bf * sigmoid_f32(conv_bf));
    const float sum_bf = bf16_round(gf[i] + act_bf);
    out_f[i] = sf[i] + sum_bf;
  }
  reinterpret_cast<uint4*>(out)[row_vec_idx] = pack_bf16x8(out_f);
}

template <typename TokT>
__global__ void __launch_bounds__(kThreads)
    qwen4_ple_gather_verify_sequences_kernel(
        const int64_t* __restrict__ checkpoint_tokens,
        const int32_t* __restrict__ ckpt_read_indices,
        const TokT* __restrict__ tokens,
        int64_t* __restrict__ out_sequences,
        int32_t requests,
        int32_t width,
        int32_t hist,
        int32_t total_ckpt_rows) {
  const int32_t row_len = hist + width;
  const int32_t total = requests * row_len;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total;
       idx += kThreads) {
    const int32_t req = idx / row_len;
    const int32_t col = idx - req * row_len;
    if (col < hist) {
      int32_t r = ckpt_read_indices[req];
      if (r < 0) {
        r = 0;
      } else if (r >= total_ckpt_rows) {
        r = total_ckpt_rows - 1;
      }
      out_sequences[idx] =
          checkpoint_tokens[static_cast<int64_t>(r) * hist + col];
    } else {
      out_sequences[idx] =
          static_cast<int64_t>(tokens[req * width + (col - hist)]);
    }
  }
}

template <typename TokT>
__global__ void __launch_bounds__(kThreads)
    qwen4_ple_update_verify_tokens_kernel(
        int64_t* __restrict__ checkpoint_tokens,
        const int32_t* __restrict__ ckpt_read_indices,
        const int32_t* __restrict__ write_state_indices,
        const TokT* __restrict__ tokens,
        int32_t reqs,
        int32_t width,
        int32_t hist,
        int32_t num_slots,
        int32_t total_ckpt_rows) {
  __shared__ int64_t smem_ctx[512];  // supports reqs * hist <= 512
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t total_ctx = reqs * hist;
  for (int32_t i = tid; i < total_ctx; i += kThreads) {
    const int32_t r = i / hist;
    const int32_t h = i - r * hist;
    int32_t read_idx = ckpt_read_indices[r];
    if (read_idx < 0) read_idx = 0;
    if (read_idx >= total_ckpt_rows) read_idx = total_ckpt_rows - 1;
    smem_ctx[i] = checkpoint_tokens[static_cast<int64_t>(read_idx) * hist + h];
  }
  __syncthreads();
  const int32_t total_out = reqs * width * hist;
  for (int32_t idx = tid; idx < total_out; idx += kThreads) {
    const int32_t h = idx % hist;
    const int32_t rw = idx / hist;
    const int32_t w = rw % width;
    const int32_t r = rw / width;
    const int32_t slot = write_state_indices[r];
    if (slot <= 0 || slot >= num_slots) {
      continue;
    }
    const int32_t pos = w + 1 + h;
    const int64_t val =
        (pos < hist) ? smem_ctx[r * hist + pos]
                     : static_cast<int64_t>(tokens[r * width + (pos - hist)]);
    checkpoint_tokens[(static_cast<int64_t>(slot) * width + w) * hist + h] =
        val;
  }
}

__global__ void __launch_bounds__(kThreads) qwen4_ple_update_verify_conv_kernel(
    uint4* __restrict__ checkpoint_conv,
    const uint4* __restrict__ joined,
    const int32_t* __restrict__ write_state_indices,
    int32_t width,
    int32_t conv_hist,
    int32_t joined_len,
    int32_t num_slots,
    int32_t vec_cols) {
  const int32_t row_id = static_cast<int32_t>(blockIdx.y);
  const int32_t h = row_id % conv_hist;
  const int32_t rw = row_id / conv_hist;
  const int32_t w = rw % width;
  const int32_t r = rw / width;
  const int32_t slot = write_state_indices[r];
  if (slot <= 0 || slot >= num_slots) {
    return;
  }
  const int32_t col = static_cast<int32_t>(blockIdx.x) * kThreads +
                      static_cast<int32_t>(threadIdx.x);
  if (col >= vec_cols) {
    return;
  }
  const int64_t src_row = static_cast<int64_t>(r) * joined_len + (w + 1 + h);
  const int64_t dst_row =
      (static_cast<int64_t>(slot) * width + w) * conv_hist + h;
  checkpoint_conv[dst_row * vec_cols + col] = joined[src_row * vec_cols + col];
}

template <bool IsFp8, typename TokT>
__global__ void __launch_bounds__(128) qwen4_ple_gather_verify_gpu_kernel(
    const int64_t* __restrict__ ckpt_tokens,
    const int32_t* __restrict__ read_indices,
    const TokT* __restrict__ tokens,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ local_sizes,
    const int64_t* __restrict__ local_offsets,
    const void* __restrict__ local_table,
    const uint16_t* __restrict__ fp8_lut,
    uint16_t* __restrict__ out,
    int32_t width,
    int32_t hist,
    int32_t total_ckpt_rows,
    int32_t local_heads,
    int32_t dim,
    int64_t table_rows,
    int64_t eos_token_id,
    int32_t ngram_size,
    int32_t heads_per_ngram,
    int32_t head_begin) {
  __shared__ int64_t s_row_idx;
  __shared__ uint16_t s_lut[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t token_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t local_h = static_cast<int32_t>(blockIdx.y);
  if constexpr (IsFp8) {
    s_lut[tid] = fp8_lut[tid];
    s_lut[tid + 128] = fp8_lut[tid + 128];
  }
  if (tid == 0) {
    const int32_t req = token_idx / width;
    const int32_t w = token_idx - req * width;
    int32_t r = read_indices[req];
    if (r < 0) {
      r = 0;
    } else if (r >= total_ckpt_rows) {
      r = total_ckpt_rows - 1;
    }
    const int64_t* ckpt_row = ckpt_tokens + static_cast<int64_t>(r) * hist;
    const TokT* tok_row = tokens + static_cast<int64_t>(req) * width;
    auto get_tok = [&](int32_t pos) -> int64_t {
      return pos < hist ? ckpt_row[pos]
                        : static_cast<int64_t>(tok_row[pos - hist]);
    };
    const int64_t rev0 = get_tok(w + ngram_size - 1);
    int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(rev0) *
                                         static_cast<uint64_t>(multipliers[0]));
    bool reset = false;
    const int32_t target_head = head_begin + local_h;
    const int32_t target_shift = (target_head / heads_per_ngram) + 1;
    for (int32_t shift = 1; shift <= target_shift; ++shift) {
      const int64_t prev =
          reset ? eos_token_id : get_tok(w + ngram_size - 1 - shift);
      if (prev == eos_token_id) {
        reset = true;
      }
      mixed ^= static_cast<int64_t>(static_cast<uint64_t>(prev) *
                                    static_cast<uint64_t>(multipliers[shift]));
    }
    const int64_t sz = local_sizes[local_h];
    int64_t rem = mixed % sz;
    if (rem < 0) {
      rem += sz;
    }
    int64_t row_idx = rem + local_offsets[local_h];
    if (row_idx < 0) {
      row_idx = 0;
    } else if (row_idx >= table_rows) {
      row_idx = table_rows - 1;
    }
    s_row_idx = row_idx;
  }
  __syncthreads();
  const int64_t row_idx = s_row_idx;
  uint16_t* dst =
      out + (static_cast<int64_t>(token_idx) * local_heads + local_h) * dim;
  if constexpr (IsFp8) {
    const uint8_t* src =
        static_cast<const uint8_t*>(local_table) + row_idx * dim;
    for (int32_t d = tid; d < dim; d += 128) {
      dst[d] = s_lut[src[d]];
    }
  } else {
    const uint16_t* src =
        static_cast<const uint16_t*>(local_table) + row_idx * dim;
    for (int32_t d = tid; d < dim; d += 128) {
      dst[d] = src[d];
    }
  }
}

template <bool IsFp8>
__global__ void __launch_bounds__(128) qwen4_ple_gather_windows_gpu_kernel(
    const int64_t* __restrict__ windows,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ local_sizes,
    const int64_t* __restrict__ local_offsets,
    const void* __restrict__ local_table,
    const uint16_t* __restrict__ fp8_lut,
    uint16_t* __restrict__ out,
    int32_t local_heads,
    int32_t dim,
    int64_t table_rows,
    int64_t eos_token_id,
    int32_t ngram_size,
    int32_t heads_per_ngram,
    int32_t head_begin) {
  __shared__ int64_t s_row_idx;
  __shared__ uint16_t s_lut[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t token_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t local_h = static_cast<int32_t>(blockIdx.y);
  if constexpr (IsFp8) {
    s_lut[tid] = fp8_lut[tid];
    s_lut[tid + 128] = fp8_lut[tid + 128];
  }
  if (tid == 0) {
    const int64_t* wrow =
        windows + static_cast<int64_t>(token_idx) * ngram_size;
    const int64_t rev0 = wrow[ngram_size - 1];
    int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(rev0) *
                                         static_cast<uint64_t>(multipliers[0]));
    bool reset = false;
    const int32_t target_head = head_begin + local_h;
    const int32_t target_shift = (target_head / heads_per_ngram) + 1;
    for (int32_t shift = 1; shift <= target_shift; ++shift) {
      const int64_t prev = reset ? eos_token_id : wrow[ngram_size - 1 - shift];
      if (prev == eos_token_id) {
        reset = true;
      }
      mixed ^= static_cast<int64_t>(static_cast<uint64_t>(prev) *
                                    static_cast<uint64_t>(multipliers[shift]));
    }
    const int64_t sz = local_sizes[local_h];
    int64_t rem = mixed % sz;
    if (rem < 0) {
      rem += sz;
    }
    int64_t row_idx = rem + local_offsets[local_h];
    if (row_idx < 0) {
      row_idx = 0;
    } else if (row_idx >= table_rows) {
      row_idx = table_rows - 1;
    }
    s_row_idx = row_idx;
  }
  __syncthreads();
  const int64_t row_idx = s_row_idx;
  uint16_t* dst =
      out + (static_cast<int64_t>(token_idx) * local_heads + local_h) * dim;
  if constexpr (IsFp8) {
    const uint8_t* src =
        static_cast<const uint8_t*>(local_table) + row_idx * dim;
    for (int32_t d = tid; d < dim; d += 128) {
      dst[d] = s_lut[src[d]];
    }
  } else {
    const uint16_t* src =
        static_cast<const uint16_t*>(local_table) + row_idx * dim;
    for (int32_t d = tid; d < dim; d += 128) {
      dst[d] = src[d];
    }
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> qwen4_ple_gate_and_conv_norm(
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& streams,
    const torch::Tensor& norm_key,
    const torch::Tensor& norm_query,
    const torch::Tensor& norm_conv,
    double eps) {
  CHECK_EQ(streams.dim(), 3);
  auto s_c = streams.contiguous();
  const int64_t tokens = s_c.size(0);
  const int64_t hc_count = s_c.size(1);
  const int64_t hidden = s_c.size(2);
  auto k_c = key.reshape({tokens, hc_count, hidden}).contiguous();
  auto v_c = value.reshape({tokens, hidden}).contiguous();
  auto nk_c = norm_key.contiguous();
  auto nq_c = norm_query.contiguous();
  auto nc_c = norm_conv.contiguous();
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK_EQ(s_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(k_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(v_c.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(s_c) && is_16b_aligned(k_c) && is_16b_aligned(v_c));

  auto gated = torch::empty_like(s_c);
  auto conv_in = torch::empty({tokens, hc_count * hidden}, s_c.options());
  if (tokens == 0) {
    return {gated, conv_in};
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(s_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const dim3 grid(static_cast<unsigned int>(tokens),
                  static_cast<unsigned int>(hc_count),
                  1);
  qwen4_ple_gate_and_conv_norm_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const Bf16*>(k_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(v_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(s_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(nk_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(nq_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(nc_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(gated.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(conv_in.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(hc_count),
      static_cast<int32_t>(hidden),
      static_cast<float>(eps));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {gated, conv_in};
}

torch::Tensor qwen4_ple_short_conv_silu_add(const torch::Tensor& conv_input,
                                            const torch::Tensor& gated,
                                            const torch::Tensor& streams,
                                            const torch::Tensor& history,
                                            const torch::Tensor& conv_weight,
                                            int64_t dilation) {
  auto ci_c = conv_input.reshape({-1, conv_input.size(-1)}).contiguous();
  auto g_c = gated.reshape({-1, ci_c.size(1)}).contiguous();
  auto s_c = streams.reshape({-1, ci_c.size(1)}).contiguous();
  auto h_c = (history.dim() == 2 ? history.unsqueeze(0) : history).contiguous();
  auto w_c = conv_weight.contiguous();

  const int64_t total_rows = ci_c.size(0);
  const int64_t channels = ci_c.size(1);
  const int64_t num_seqs = h_c.size(0);
  const int64_t state_len = h_c.size(1);
  const int64_t conv_kernel = w_c.size(1);
  CHECK_EQ(h_c.size(2), channels);
  CHECK_EQ(w_c.size(0), channels);
  CHECK_EQ(total_rows % num_seqs, 0);
  CHECK_EQ(state_len, (conv_kernel - 1) * dilation);
  CHECK_EQ(channels % kBf16PerVec, 0);
  CHECK_EQ(ci_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(g_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(s_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(h_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(w_c.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(ci_c) && is_16b_aligned(g_c) && is_16b_aligned(s_c) &&
        is_16b_aligned(h_c));

  auto out = torch::empty(streams.sizes(), streams.options());
  if (total_rows == 0) {
    return out;
  }
  const int64_t tokens_per_seq = total_rows / num_seqs;
  const c10::musa::OptionalMUSAGuard device_guard(device_of(ci_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t vectors = channels / kBf16PerVec;
  const dim3 grid(
      static_cast<unsigned int>((vectors + kThreads - 1) / kThreads),
      static_cast<unsigned int>(total_rows),
      1);
  qwen4_ple_short_conv_silu_add_vec8_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const Bf16*>(ci_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(g_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(s_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(h_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(num_seqs),
      static_cast<int32_t>(tokens_per_seq),
      static_cast<int32_t>(channels),
      static_cast<int32_t>(state_len),
      static_cast<int32_t>(conv_kernel),
      static_cast<int32_t>(dilation));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

void qwen4_ple_gather_verify_sequences(const torch::Tensor& checkpoint_tokens,
                                       const torch::Tensor& ckpt_read_indices,
                                       const torch::Tensor& tokens,
                                       torch::Tensor& out_sequences) {
  auto reads_c = ckpt_read_indices.contiguous();
  auto toks_c = tokens.contiguous();
  CHECK(checkpoint_tokens.scalar_type() == torch::kInt64 &&
        checkpoint_tokens.is_contiguous() && checkpoint_tokens.dim() == 3);
  CHECK(reads_c.scalar_type() == torch::kInt32 && reads_c.dim() == 1);
  CHECK(out_sequences.scalar_type() == torch::kInt64 &&
        out_sequences.is_contiguous() && out_sequences.dim() == 2);
  const int64_t requests = reads_c.size(0);
  const int64_t hist = checkpoint_tokens.size(2);
  const int64_t width = out_sequences.size(1) - hist;
  CHECK_EQ(out_sequences.size(0), requests);
  CHECK_GT(width, 0);
  CHECK_EQ(toks_c.numel(), requests * width);
  if (requests == 0) {
    return;
  }
  const int32_t total_ckpt_rows = static_cast<int32_t>(
      checkpoint_tokens.size(0) * checkpoint_tokens.size(1));
  const c10::musa::OptionalMUSAGuard device_guard(device_of(out_sequences));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (toks_c.scalar_type() == torch::kInt32) {
    qwen4_ple_gather_verify_sequences_kernel<int32_t>
        <<<1, kThreads, 0, stream>>>(checkpoint_tokens.data_ptr<int64_t>(),
                                     reads_c.data_ptr<int32_t>(),
                                     toks_c.data_ptr<int32_t>(),
                                     out_sequences.data_ptr<int64_t>(),
                                     static_cast<int32_t>(requests),
                                     static_cast<int32_t>(width),
                                     static_cast<int32_t>(hist),
                                     total_ckpt_rows);
  } else {
    CHECK_EQ(toks_c.scalar_type(), torch::kInt64);
    qwen4_ple_gather_verify_sequences_kernel<int64_t>
        <<<1, kThreads, 0, stream>>>(checkpoint_tokens.data_ptr<int64_t>(),
                                     reads_c.data_ptr<int32_t>(),
                                     toks_c.data_ptr<int64_t>(),
                                     out_sequences.data_ptr<int64_t>(),
                                     static_cast<int32_t>(requests),
                                     static_cast<int32_t>(width),
                                     static_cast<int32_t>(hist),
                                     total_ckpt_rows);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void qwen4_ple_update_verify_checkpoints(
    torch::Tensor& checkpoint_tokens,
    torch::Tensor& checkpoint_conv,
    const torch::Tensor& ckpt_read_indices,
    const torch::Tensor& write_state_indices,
    const torch::Tensor& tokens,
    const torch::Tensor& joined) {
  auto reads_c = ckpt_read_indices.contiguous();
  auto writes_c = write_state_indices.contiguous();
  auto toks_c = tokens.contiguous();
  auto joined_c = joined.contiguous();
  CHECK(checkpoint_tokens.scalar_type() == torch::kInt64 &&
        checkpoint_tokens.is_contiguous() && checkpoint_tokens.dim() == 3);
  CHECK(checkpoint_conv.scalar_type() == torch::kBFloat16 &&
        checkpoint_conv.is_contiguous() && checkpoint_conv.dim() == 4);
  CHECK(joined_c.scalar_type() == torch::kBFloat16 && joined_c.dim() == 3);
  CHECK(reads_c.scalar_type() == torch::kInt32 && reads_c.dim() == 1);
  CHECK(writes_c.scalar_type() == torch::kInt32 && writes_c.dim() == 1);
  const int64_t reqs = reads_c.size(0);
  const int64_t num_slots = checkpoint_tokens.size(0);
  const int64_t width = checkpoint_tokens.size(1);
  const int64_t hist = checkpoint_tokens.size(2);
  const int64_t conv_hist = checkpoint_conv.size(2);
  const int64_t channels = checkpoint_conv.size(3);
  CHECK_EQ(writes_c.size(0), reqs);
  CHECK_EQ(checkpoint_conv.size(0), num_slots);
  CHECK_EQ(checkpoint_conv.size(1), width);
  CHECK_EQ(joined_c.size(0), reqs);
  CHECK_EQ(joined_c.size(1), conv_hist + width);
  CHECK_EQ(joined_c.size(2), channels);
  CHECK_EQ(channels % kBf16PerVec, 0);
  CHECK_LE(reqs * hist, 512);
  if (reqs == 0) {
    return;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(checkpoint_tokens));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int32_t total_ckpt_rows = static_cast<int32_t>(num_slots * width);
  if (toks_c.scalar_type() == torch::kInt32) {
    qwen4_ple_update_verify_tokens_kernel<int32_t>
        <<<1, kThreads, 0, stream>>>(checkpoint_tokens.data_ptr<int64_t>(),
                                     reads_c.data_ptr<int32_t>(),
                                     writes_c.data_ptr<int32_t>(),
                                     toks_c.data_ptr<int32_t>(),
                                     static_cast<int32_t>(reqs),
                                     static_cast<int32_t>(width),
                                     static_cast<int32_t>(hist),
                                     static_cast<int32_t>(num_slots),
                                     total_ckpt_rows);
  } else {
    CHECK_EQ(toks_c.scalar_type(), torch::kInt64);
    qwen4_ple_update_verify_tokens_kernel<int64_t>
        <<<1, kThreads, 0, stream>>>(checkpoint_tokens.data_ptr<int64_t>(),
                                     reads_c.data_ptr<int32_t>(),
                                     writes_c.data_ptr<int32_t>(),
                                     toks_c.data_ptr<int64_t>(),
                                     static_cast<int32_t>(reqs),
                                     static_cast<int32_t>(width),
                                     static_cast<int32_t>(hist),
                                     static_cast<int32_t>(num_slots),
                                     total_ckpt_rows);
  }
  const int32_t vec_cols = static_cast<int32_t>(channels / kBf16PerVec);
  const dim3 conv_grid(
      static_cast<unsigned int>((vec_cols + kThreads - 1) / kThreads),
      static_cast<unsigned int>(reqs * width * conv_hist),
      1);
  qwen4_ple_update_verify_conv_kernel<<<conv_grid, kThreads, 0, stream>>>(
      reinterpret_cast<uint4*>(checkpoint_conv.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const uint4*>(joined_c.data_ptr<c10::BFloat16>()),
      writes_c.data_ptr<int32_t>(),
      static_cast<int32_t>(width),
      static_cast<int32_t>(conv_hist),
      static_cast<int32_t>(conv_hist + width),
      static_cast<int32_t>(num_slots),
      vec_cols);
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void qwen4_ple_gather_cpu_embedding(const torch::Tensor& sequences,
                                    const torch::Tensor& multipliers,
                                    const torch::Tensor& sizes,
                                    const torch::Tensor& offsets,
                                    const torch::Tensor& table,
                                    const std::optional<torch::Tensor>& fp8_lut,
                                    torch::Tensor& out,
                                    int64_t eos_token_id,
                                    int64_t ngram_size,
                                    int64_t heads_per_ngram) {
  CHECK(sequences.device().is_cpu() &&
        sequences.scalar_type() == torch::kInt64 && sequences.is_contiguous() &&
        sequences.dim() == 2);
  CHECK(multipliers.device().is_cpu() &&
        multipliers.scalar_type() == torch::kInt64 &&
        multipliers.is_contiguous() && multipliers.dim() == 1);
  CHECK(sizes.device().is_cpu() && sizes.scalar_type() == torch::kInt64 &&
        sizes.is_contiguous() && sizes.dim() == 1);
  CHECK(offsets.device().is_cpu() && offsets.scalar_type() == torch::kInt64 &&
        offsets.is_contiguous() && offsets.dim() == 1);
  CHECK(table.device().is_cpu() && table.is_contiguous() && table.dim() == 2);
  CHECK(out.device().is_cpu() && out.scalar_type() == torch::kBFloat16 &&
        out.is_contiguous() && out.dim() == 2);
  const int64_t batch = sequences.size(0);
  const int64_t seq_len = sequences.size(1);
  const int64_t width = seq_len - ngram_size + 1;
  const int64_t num_heads = (ngram_size - 1) * heads_per_ngram;
  const int64_t dim = table.size(1);
  CHECK_GT(width, 0);
  CHECK_EQ(multipliers.size(0), ngram_size);
  CHECK_EQ(sizes.size(0), num_heads);
  CHECK_EQ(offsets.size(0), num_heads);
  CHECK_EQ(out.size(0), batch * width);
  CHECK_EQ(out.size(1), num_heads * dim);

  const int64_t total_rows = batch * width * num_heads;
  int64_t idx_stack[256];
  std::vector<int64_t> idx_heap;
  int64_t* indices = idx_stack;
  if (total_rows > 256) {
    idx_heap.resize(total_rows);
    indices = idx_heap.data();
  }
  const int64_t* seq_ptr = sequences.data_ptr<int64_t>();
  const int64_t* mult_ptr = multipliers.data_ptr<int64_t>();
  const int64_t* sizes_ptr = sizes.data_ptr<int64_t>();
  const int64_t* offsets_ptr = offsets.data_ptr<int64_t>();
  int64_t pos = 0;
  for (int64_t b = 0; b < batch; ++b) {
    const int64_t* srow = seq_ptr + b * seq_len;
    for (int64_t w = 0; w < width; ++w) {
      const int64_t rev0 = srow[w + ngram_size - 1];
      int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(rev0) *
                                           static_cast<uint64_t>(mult_ptr[0]));
      bool reset = false;
      int64_t col = 0;
      for (int64_t shift = 1; shift < ngram_size; ++shift) {
        const int64_t prev =
            reset ? eos_token_id : srow[w + ngram_size - 1 - shift];
        if (prev == eos_token_id) {
          reset = true;
        }
        mixed ^= static_cast<int64_t>(static_cast<uint64_t>(prev) *
                                      static_cast<uint64_t>(mult_ptr[shift]));
        for (int64_t h = 0; h < heads_per_ngram; ++h) {
          const int64_t sz = sizes_ptr[col];
          int64_t rem = mixed % sz;
          if (rem < 0) {
            rem += sz;
          }
          indices[pos++] = rem + offsets_ptr[col];
          ++col;
        }
      }
    }
  }

  const int64_t table_rows = table.size(0);
  uint16_t* dst_u16 =
      reinterpret_cast<uint16_t*>(out.data_ptr<c10::BFloat16>());
  constexpr int64_t kPrefetchDist = 32;

  if (fp8_lut.has_value()) {
    CHECK(table.element_size() == 1);
    const auto& lut_t = *fp8_lut;
    CHECK(lut_t.device().is_cpu() && lut_t.scalar_type() == torch::kBFloat16 &&
          lut_t.is_contiguous() && lut_t.numel() == 256);
    uint16_t lut[256];
    std::memcpy(lut, lut_t.data_ptr<c10::BFloat16>(), sizeof(lut));
    const uint8_t* tbl_u8 = static_cast<const uint8_t*>(table.data_ptr());
    const int64_t init_pf =
        total_rows < kPrefetchDist ? total_rows : kPrefetchDist;
    for (int64_t i = 0; i < init_pf; ++i) {
      const int64_t r = indices[i];
      if (r >= 0 && r < table_rows) {
        const uint8_t* p = tbl_u8 + r * dim;
        __builtin_prefetch(p, 0, 0);
        if (dim > 64) {
          __builtin_prefetch(p + 64, 0, 0);
        }
      }
    }
    for (int64_t i = 0; i < total_rows; ++i) {
      if (i + kPrefetchDist < total_rows) {
        const int64_t nr = indices[i + kPrefetchDist];
        if (nr >= 0 && nr < table_rows) {
          const uint8_t* np = tbl_u8 + nr * dim;
          __builtin_prefetch(np, 0, 0);
          if (dim > 64) {
            __builtin_prefetch(np + 64, 0, 0);
          }
        }
      }
      const int64_t r = indices[i];
      CHECK(r >= 0 && r < table_rows);
      const uint8_t* src = tbl_u8 + r * dim;
      uint16_t* dst = dst_u16 + i * dim;
      for (int64_t d = 0; d < dim; ++d) {
        dst[d] = lut[src[d]];
      }
    }
  } else {
    CHECK(table.scalar_type() == torch::kBFloat16);
    const uint16_t* tbl_u16 =
        reinterpret_cast<const uint16_t*>(table.data_ptr<c10::BFloat16>());
    const int64_t row_bytes = dim * 2;
    const int64_t init_pf =
        total_rows < kPrefetchDist ? total_rows : kPrefetchDist;
    for (int64_t i = 0; i < init_pf; ++i) {
      const int64_t r = indices[i];
      if (r >= 0 && r < table_rows) {
        const char* p = reinterpret_cast<const char*>(tbl_u16 + r * dim);
        __builtin_prefetch(p, 0, 0);
        if (row_bytes > 64) __builtin_prefetch(p + 64, 0, 0);
        if (row_bytes > 128) __builtin_prefetch(p + 128, 0, 0);
        if (row_bytes > 192) __builtin_prefetch(p + 192, 0, 0);
      }
    }
    for (int64_t i = 0; i < total_rows; ++i) {
      if (i + kPrefetchDist < total_rows) {
        const int64_t nr = indices[i + kPrefetchDist];
        if (nr >= 0 && nr < table_rows) {
          const char* np = reinterpret_cast<const char*>(tbl_u16 + nr * dim);
          __builtin_prefetch(np, 0, 0);
          if (row_bytes > 64) __builtin_prefetch(np + 64, 0, 0);
          if (row_bytes > 128) __builtin_prefetch(np + 128, 0, 0);
          if (row_bytes > 192) __builtin_prefetch(np + 192, 0, 0);
        }
      }
      const int64_t r = indices[i];
      CHECK(r >= 0 && r < table_rows);
      std::memcpy(dst_u16 + i * dim, tbl_u16 + r * dim, row_bytes);
    }
  }
}

torch::Tensor qwen4_ple_gather_verify_gpu_embedding(
    const torch::Tensor& checkpoint_tokens,
    const torch::Tensor& ckpt_read_indices,
    const torch::Tensor& tokens,
    const torch::Tensor& multipliers,
    const torch::Tensor& local_sizes,
    const torch::Tensor& local_offsets,
    const torch::Tensor& local_table,
    const std::optional<torch::Tensor>& fp8_lut,
    int64_t eos_token_id,
    int64_t ngram_size,
    int64_t heads_per_ngram,
    int64_t head_begin) {
  auto reads_c = ckpt_read_indices.contiguous();
  auto toks_c = tokens.contiguous();
  CHECK(checkpoint_tokens.scalar_type() == torch::kInt64 &&
        checkpoint_tokens.is_contiguous() && checkpoint_tokens.dim() == 3);
  CHECK(reads_c.scalar_type() == torch::kInt32 && reads_c.dim() == 1);
  CHECK(multipliers.scalar_type() == torch::kInt64 &&
        multipliers.is_contiguous() && multipliers.dim() == 1);
  CHECK(local_sizes.scalar_type() == torch::kInt64 &&
        local_sizes.is_contiguous() && local_sizes.dim() == 1);
  CHECK(local_offsets.scalar_type() == torch::kInt64 &&
        local_offsets.is_contiguous() && local_offsets.dim() == 1);
  CHECK(local_table.is_contiguous() && local_table.dim() == 2);
  const int64_t requests = reads_c.size(0);
  const int64_t hist = checkpoint_tokens.size(2);
  const int64_t total_tokens = toks_c.numel();
  const int64_t width = requests > 0 ? total_tokens / requests : 0;
  const int64_t local_heads = local_sizes.size(0);
  const int64_t dim = local_table.size(1);
  CHECK_EQ(hist, ngram_size - 1);
  CHECK_EQ(requests * width, total_tokens);
  CHECK_EQ(local_offsets.size(0), local_heads);
  auto out = torch::empty({total_tokens, local_heads * dim},
                          torch::TensorOptions()
                              .dtype(torch::kBFloat16)
                              .device(checkpoint_tokens.device()));
  if (total_tokens == 0 || local_heads == 0) {
    return out;
  }
  const int32_t total_ckpt_rows = static_cast<int32_t>(
      checkpoint_tokens.size(0) * checkpoint_tokens.size(1));
  const c10::musa::OptionalMUSAGuard device_guard(device_of(checkpoint_tokens));
  const void* table =
      ple_table_pointer(local_table, checkpoint_tokens.device());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const dim3 grid(static_cast<unsigned int>(total_tokens),
                  static_cast<unsigned int>(local_heads),
                  1);
  const uint16_t* lut_ptr = fp8_lut.has_value()
                                ? reinterpret_cast<const uint16_t*>(
                                      fp8_lut->data_ptr<c10::BFloat16>())
                                : nullptr;
  const bool is_fp8 = fp8_lut.has_value();
  if (is_fp8) {
    CHECK_EQ(local_table.element_size(), 1);
    CHECK(fp8_lut->scalar_type() == torch::kBFloat16 &&
          fp8_lut->is_contiguous() && fp8_lut->numel() == 256);
    if (toks_c.scalar_type() == torch::kInt32) {
      qwen4_ple_gather_verify_gpu_kernel<true, int32_t>
          <<<grid, 128, 0, stream>>>(
              checkpoint_tokens.data_ptr<int64_t>(),
              reads_c.data_ptr<int32_t>(),
              toks_c.data_ptr<int32_t>(),
              multipliers.data_ptr<int64_t>(),
              local_sizes.data_ptr<int64_t>(),
              local_offsets.data_ptr<int64_t>(),
              table,
              lut_ptr,
              reinterpret_cast<uint16_t*>(out.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(width),
              static_cast<int32_t>(hist),
              total_ckpt_rows,
              static_cast<int32_t>(local_heads),
              static_cast<int32_t>(dim),
              local_table.size(0),
              eos_token_id,
              static_cast<int32_t>(ngram_size),
              static_cast<int32_t>(heads_per_ngram),
              static_cast<int32_t>(head_begin));
    } else {
      CHECK_EQ(toks_c.scalar_type(), torch::kInt64);
      qwen4_ple_gather_verify_gpu_kernel<true, int64_t>
          <<<grid, 128, 0, stream>>>(
              checkpoint_tokens.data_ptr<int64_t>(),
              reads_c.data_ptr<int32_t>(),
              toks_c.data_ptr<int64_t>(),
              multipliers.data_ptr<int64_t>(),
              local_sizes.data_ptr<int64_t>(),
              local_offsets.data_ptr<int64_t>(),
              table,
              lut_ptr,
              reinterpret_cast<uint16_t*>(out.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(width),
              static_cast<int32_t>(hist),
              total_ckpt_rows,
              static_cast<int32_t>(local_heads),
              static_cast<int32_t>(dim),
              local_table.size(0),
              eos_token_id,
              static_cast<int32_t>(ngram_size),
              static_cast<int32_t>(heads_per_ngram),
              static_cast<int32_t>(head_begin));
    }
  } else {
    CHECK_EQ(local_table.scalar_type(), torch::kBFloat16);
    if (toks_c.scalar_type() == torch::kInt32) {
      qwen4_ple_gather_verify_gpu_kernel<false, int32_t>
          <<<grid, 128, 0, stream>>>(
              checkpoint_tokens.data_ptr<int64_t>(),
              reads_c.data_ptr<int32_t>(),
              toks_c.data_ptr<int32_t>(),
              multipliers.data_ptr<int64_t>(),
              local_sizes.data_ptr<int64_t>(),
              local_offsets.data_ptr<int64_t>(),
              table,
              nullptr,
              reinterpret_cast<uint16_t*>(out.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(width),
              static_cast<int32_t>(hist),
              total_ckpt_rows,
              static_cast<int32_t>(local_heads),
              static_cast<int32_t>(dim),
              local_table.size(0),
              eos_token_id,
              static_cast<int32_t>(ngram_size),
              static_cast<int32_t>(heads_per_ngram),
              static_cast<int32_t>(head_begin));
    } else {
      CHECK_EQ(toks_c.scalar_type(), torch::kInt64);
      qwen4_ple_gather_verify_gpu_kernel<false, int64_t>
          <<<grid, 128, 0, stream>>>(
              checkpoint_tokens.data_ptr<int64_t>(),
              reads_c.data_ptr<int32_t>(),
              toks_c.data_ptr<int64_t>(),
              multipliers.data_ptr<int64_t>(),
              local_sizes.data_ptr<int64_t>(),
              local_offsets.data_ptr<int64_t>(),
              table,
              nullptr,
              reinterpret_cast<uint16_t*>(out.data_ptr<c10::BFloat16>()),
              static_cast<int32_t>(width),
              static_cast<int32_t>(hist),
              total_ckpt_rows,
              static_cast<int32_t>(local_heads),
              static_cast<int32_t>(dim),
              local_table.size(0),
              eos_token_id,
              static_cast<int32_t>(ngram_size),
              static_cast<int32_t>(heads_per_ngram),
              static_cast<int32_t>(head_begin));
    }
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

torch::Tensor qwen4_ple_gather_windows_gpu_embedding(
    const torch::Tensor& windows,
    const torch::Tensor& multipliers,
    const torch::Tensor& local_sizes,
    const torch::Tensor& local_offsets,
    const torch::Tensor& local_table,
    const std::optional<torch::Tensor>& fp8_lut,
    int64_t eos_token_id,
    int64_t ngram_size,
    int64_t heads_per_ngram,
    int64_t head_begin) {
  auto win_c = windows.contiguous();
  CHECK(win_c.scalar_type() == torch::kInt64 && win_c.dim() == 2 &&
        win_c.size(1) == ngram_size);
  CHECK(multipliers.scalar_type() == torch::kInt64 &&
        multipliers.is_contiguous() && multipliers.dim() == 1);
  CHECK(local_sizes.scalar_type() == torch::kInt64 &&
        local_sizes.is_contiguous() && local_sizes.dim() == 1);
  CHECK(local_offsets.scalar_type() == torch::kInt64 &&
        local_offsets.is_contiguous() && local_offsets.dim() == 1);
  CHECK(local_table.is_contiguous() && local_table.dim() == 2);
  const int64_t total_tokens = win_c.size(0);
  const int64_t local_heads = local_sizes.size(0);
  const int64_t dim = local_table.size(1);
  auto out = torch::empty(
      {total_tokens, local_heads * dim},
      torch::TensorOptions().dtype(torch::kBFloat16).device(windows.device()));
  if (total_tokens == 0 || local_heads == 0) {
    return out;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(windows));
  const void* table = ple_table_pointer(local_table, windows.device());
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const dim3 grid(static_cast<unsigned int>(total_tokens),
                  static_cast<unsigned int>(local_heads),
                  1);
  if (fp8_lut.has_value()) {
    CHECK_EQ(local_table.element_size(), 1);
    CHECK(fp8_lut->scalar_type() == torch::kBFloat16 &&
          fp8_lut->is_contiguous() && fp8_lut->numel() == 256);
    qwen4_ple_gather_windows_gpu_kernel<true><<<grid, 128, 0, stream>>>(
        win_c.data_ptr<int64_t>(),
        multipliers.data_ptr<int64_t>(),
        local_sizes.data_ptr<int64_t>(),
        local_offsets.data_ptr<int64_t>(),
        table,
        reinterpret_cast<const uint16_t*>(fp8_lut->data_ptr<c10::BFloat16>()),
        reinterpret_cast<uint16_t*>(out.data_ptr<c10::BFloat16>()),
        static_cast<int32_t>(local_heads),
        static_cast<int32_t>(dim),
        local_table.size(0),
        eos_token_id,
        static_cast<int32_t>(ngram_size),
        static_cast<int32_t>(heads_per_ngram),
        static_cast<int32_t>(head_begin));
  } else {
    CHECK_EQ(local_table.scalar_type(), torch::kBFloat16);
    qwen4_ple_gather_windows_gpu_kernel<false><<<grid, 128, 0, stream>>>(
        win_c.data_ptr<int64_t>(),
        multipliers.data_ptr<int64_t>(),
        local_sizes.data_ptr<int64_t>(),
        local_offsets.data_ptr<int64_t>(),
        table,
        nullptr,
        reinterpret_cast<uint16_t*>(out.data_ptr<c10::BFloat16>()),
        static_cast<int32_t>(local_heads),
        static_cast<int32_t>(dim),
        local_table.size(0),
        eos_token_id,
        static_cast<int32_t>(ngram_size),
        static_cast<int32_t>(heads_per_ngram),
        static_cast<int32_t>(head_begin));
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

}  // namespace xllm::kernel::musa
