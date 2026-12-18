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

}  // namespace xllm::kernel::musa
