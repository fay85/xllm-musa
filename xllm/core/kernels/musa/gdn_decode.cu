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

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "core/common/macros.h"
#include "core/kernels/musa/gdn_ops.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/kernels/musa/skinny_gemm.cuh"
#include "core/kernels/param.h"

namespace xllm {
namespace kernel {
namespace musa {

namespace {

// On MP31 mcc, __trap() inflates localSizeBytes to 16 KiB/thread, causing
// musaGraphInstantiate to allocate ~1 MiB * blockDim per graph executable.
// A volatile null store triggers musaErrorIllegalAddress (700) with 0B stack.
__device__ __forceinline__ void musa_device_trap() {
  *reinterpret_cast<volatile int32_t*>(static_cast<uintptr_t>(0)) = 0;
}

torch::Tensor as_long_indices(const torch::Tensor& indices) {
  if (indices.scalar_type() == torch::kLong) {
    return indices.is_contiguous() ? indices : indices.contiguous();
  }
  return indices.to(torch::kLong).contiguous();
}

std::pair<torch::Tensor, torch::Tensor> gdn_gating(const torch::Tensor& a,
                                                   const torch::Tensor& b,
                                                   const torch::Tensor& a_log,
                                                   const torch::Tensor& dt_bias,
                                                   double softplus_beta,
                                                   double softplus_threshold);

std::string get_mate_gdn_decode_uri(int64_t num_q_heads,
                                    int64_t num_v_heads,
                                    torch::ScalarType dtype);

void causal_conv1d_decode_fused(const torch::Tensor& x,
                                const torch::Tensor& weight,
                                const std::optional<torch::Tensor>& bias,
                                torch::Tensor conv_state,
                                const torch::Tensor& cache_indices,
                                torch::Tensor output_buf,
                                int32_t pad_slot_id,
                                bool silu_activation);

void gated_rms_norm_fused(const torch::Tensor& x,
                          const torch::Tensor& weight,
                          const torch::Tensor& z,
                          torch::Tensor output,
                          double eps);

void gated_rms_norm_h128_3d_fused(const torch::Tensor& x,
                                  const torch::Tensor& weight,
                                  const torch::Tensor& z,
                                  torch::Tensor output,
                                  double eps);

torch::Tensor gated_layer_norm_ref(GatedLayerNormParams& params) {
  const auto x_shape_og = params.x.sizes();
  const int64_t last_dim = params.x.size(-1);
  auto x_2d = params.x.reshape({-1, last_dim});
  const int64_t M = x_2d.size(0);
  const int64_t N = x_2d.size(1);
  const int64_t group_size_val =
      params.group_size > 0 ? params.group_size : last_dim;
  CHECK(N % group_size_val == 0)
      << "gated_layer_norm: N must be divisible by group_size";
  const int64_t ngroups = N / group_size_val;

  torch::Tensor z_2d;
  if (params.z.has_value() && params.z.value().defined()) {
    z_2d = params.z.value().reshape({-1, last_dim});
  }

  torch::Tensor x_input = x_2d;
  if (z_2d.defined() && !params.norm_before_gate) {
    x_input = x_2d * (z_2d * torch::sigmoid(z_2d));
  }

  auto x_grouped = x_input.unfold(1, group_size_val, group_size_val);
  auto x_grouped_flat = x_grouped.reshape({-1, group_size_val});

  torch::Tensor x_norm_flat;
  if (!params.is_rms_norm) {
    x_norm_flat = torch::layer_norm(x_grouped_flat,
                                    {group_size_val},
                                    torch::Tensor(),
                                    torch::Tensor(),
                                    params.eps);
  } else {
    auto mean_sq = x_grouped_flat.pow(2).mean(-1, /*keepdim=*/true);
    x_norm_flat = x_grouped_flat * torch::rsqrt(mean_sq + params.eps);
  }

  auto x_norm = x_norm_flat.reshape({M, ngroups, group_size_val})
                    .contiguous()
                    .view({M, N});
  auto y = x_norm * params.weight.to(x_norm.dtype());
  if (params.bias.defined()) {
    y = y + params.bias.to(y.dtype());
  }
  if (z_2d.defined() && params.norm_before_gate) {
    y = y * (z_2d.to(y.dtype()) * torch::sigmoid(z_2d.to(y.dtype())));
  }
  return y.reshape(x_shape_og);
}

inline torch::Tensor recurrent_gdn_step(torch::Tensor& state,
                                        const torch::Tensor& q_t,
                                        const torch::Tensor& k_t,
                                        const torch::Tensor& v_t,
                                        const torch::Tensor& g_t,
                                        const torch::Tensor& beta_t) {
  auto g_exp = g_t.exp().unsqueeze(-1).unsqueeze(-1);
  state.mul_(g_exp);
  auto kv_mem = (state * k_t.unsqueeze(-1)).sum(-2);
  auto delta = (v_t - kv_mem) * beta_t.unsqueeze(-1);
  state.add_(k_t.unsqueeze(-1) * delta.unsqueeze(-2));
  return (state * q_t.unsqueeze(-1)).sum(-2);
}

}  // namespace

torch::Tensor l2_norm(torch::Tensor& x, double eps) {
  return x / (x.pow(2).sum(-1, /*keepdim=*/true) + eps).sqrt();
}

std::pair<torch::Tensor, torch::Tensor> fused_gdn_gating(
    FusedGdnGatingParams& params) {
  const auto& A_log = params.A_log;
  const auto& a = params.a;
  const auto& b = params.b;
  const auto& dt_bias = params.dt_bias;
  CHECK_GT(a.dim(), 0);
  CHECK(a.sizes() == b.sizes())
      << "fused_gdn_gating requires matching a/b shapes";
  CHECK_EQ(A_log.numel(), a.size(-1));
  CHECK_EQ(dt_bias.numel(), a.size(-1));
  CHECK(a.device() == b.device() && a.device() == A_log.device() &&
        a.device() == dt_bias.device())
      << "fused_gdn_gating inputs must be on the same device";
  const torch::ScalarType input_dtype = a.scalar_type();

  if (!a.is_cpu() &&
      (input_dtype == torch::kFloat32 || input_dtype == torch::kBFloat16) &&
      b.scalar_type() == input_dtype) {
    return gdn_gating(a, b, A_log, dt_bias, params.beta, params.threshold);
  }

  auto a_f32 = a.to(torch::kFloat32);
  auto b_f32 = b.to(torch::kFloat32);
  auto A_log_f32 = A_log.to(torch::kFloat32);
  auto dt_bias_f32 = dt_bias.to(torch::kFloat32);

  auto pre = a_f32 + dt_bias_f32.unsqueeze(0);
  auto sp = torch::nn::functional::softplus(
      pre,
      torch::nn::functional::SoftplusFuncOptions()
          .beta(params.beta)
          .threshold(params.threshold));
  auto g_f32 = -torch::exp(A_log_f32).unsqueeze(0) * sp;
  auto beta_f32 = torch::sigmoid(b_f32);

  return {g_f32, beta_f32};
}

torch::Tensor causal_conv1d_update(
    CausalConv1dUpdateParams& params,
    const std::optional<torch::Tensor>& output_buf) {
  auto x = params.x;
  auto weight = params.weight;
  if (weight.dim() == 3) {
    CHECK(weight.size(1) == 1)
        << "causal_conv1d_update: expected weight [dim, 1, width]";
    weight = weight.squeeze(1);
  }
  CHECK(weight.dim() == 2)
      << "causal_conv1d_update: expected weight [dim, width]";
  CHECK(params.conv_state.dim() == 3)
      << "causal_conv1d_update: expected conv_state "
         "[num_cache_lines, dim, state_len]";
  CHECK(params.conv_state_indices.has_value())
      << "causal_conv1d_update: conv_state_indices is required";
  CHECK(params.query_start_loc.has_value())
      << "causal_conv1d_update: query_start_loc is required";

  const int64_t dim = weight.size(0);
  const int64_t width = weight.size(1);
  const int64_t state_len = width - 1;
  CHECK(params.conv_state.size(1) == dim)
      << "causal_conv1d_update: conv_state dim mismatch";
  CHECK(params.conv_state.size(2) == state_len)
      << "causal_conv1d_update: conv_state state_len mismatch";

  const auto& cache_indices_raw = params.conv_state_indices.value();
  const int64_t batch = cache_indices_raw.size(0);
  const int64_t conv_num_tokens_pre = x.size(0);

  if (output_buf.has_value() && output_buf->defined() &&
      conv_num_tokens_pre == batch && state_len > 0 && width >= 2 &&
      width <= 5 && cache_indices_raw.scalar_type() == torch::kInt32 &&
      cache_indices_raw.is_contiguous()) {
    causal_conv1d_decode_fused(x,
                               weight,
                               params.bias,
                               params.conv_state,
                               cache_indices_raw,
                               *output_buf,
                               static_cast<int>(params.pad_slot_id),
                               params.activation);
    return *output_buf;
  }

  auto weight_f32 = weight.to(torch::kFloat32);
  auto x_f32 = x.to(torch::kFloat32);
  auto out = torch::empty_like(x_f32);
  std::optional<torch::Tensor> bias_f32;
  if (params.bias.has_value() && params.bias.value().defined()) {
    bias_f32 = params.bias.value().to(torch::kFloat32);
  }

  const auto& cache_indices = cache_indices_raw.contiguous();
  const auto& query_start_loc = params.query_start_loc.value().contiguous();

  const int64_t conv_num_tokens = x_f32.size(0);
  if (conv_num_tokens == batch && state_len > 0) {
    auto idx = as_long_indices(cache_indices);
    auto history = params.conv_state.index_select(0, idx).to(torch::kFloat32);
    auto window = torch::cat({history, x_f32.unsqueeze(-1)}, /*dim=*/-1);
    auto token_out = (window * weight_f32.unsqueeze(0)).sum(-1);
    if (bias_f32.has_value()) {
      token_out = token_out + bias_f32.value();
    }
    if (params.activation) {
      token_out = torch::silu(token_out);
    }
    auto new_state = window.narrow(/*dim=*/-1, 1, state_len).contiguous();
    params.conv_state.index_copy_(
        0, idx, new_state.to(params.conv_state.scalar_type()));
    return token_out.to(x.scalar_type());
  }

  LOG_FIRST_N(WARNING, 5)
      << "causal_conv1d_update: fell into the D2H host-loop fallback (batch="
      << batch << ", tokens=" << conv_num_tokens << ", state_len=" << state_len
      << "). This copies cache_indices/query_start_loc to host and stalls the "
         "decode stream; expected only for non-decode shapes.";
  auto cache_indices_cpu =
      cache_indices.to(torch::kCPU, torch::kLong).contiguous();
  auto query_start_loc_cpu =
      query_start_loc.to(torch::kCPU, torch::kLong).contiguous();
  auto cache_indices_acc = cache_indices_cpu.accessor<int64_t, 1>();
  auto query_start_loc_acc = query_start_loc_cpu.accessor<int64_t, 1>();

  for (int64_t seq = 0; seq < batch; ++seq) {
    const int64_t cache_idx = cache_indices_acc[seq];
    if (cache_idx == params.pad_slot_id) {
      continue;
    }
    const int64_t start = query_start_loc_acc[seq];
    const int64_t end = query_start_loc_acc[seq + 1];
    auto history = params.conv_state[cache_idx].to(torch::kFloat32).clone();

    for (int64_t token_idx = start; token_idx < end; ++token_idx) {
      auto x_t = x_f32[token_idx];
      torch::Tensor token_out;
      if (state_len == 0) {
        token_out = weight_f32.select(1, 0) * x_t;
      } else {
        auto window = torch::cat({history, x_t.unsqueeze(-1)}, /*dim=*/-1);
        token_out = (window * weight_f32).sum(-1);
      }
      if (bias_f32.has_value()) {
        token_out = token_out + bias_f32.value();
      }
      if (params.activation) {
        token_out = torch::silu(token_out);
      }
      out[token_idx] = token_out;
      if (state_len > 0) {
        if (state_len == 1) {
          history = x_t.unsqueeze(-1);
        } else {
          history = torch::cat(
              {history.slice(/*dim=*/-1, /*start=*/1, /*end=*/state_len),
               x_t.unsqueeze(-1)},
              /*dim=*/-1);
        }
      }
    }
    params.conv_state[cache_idx] = history.to(params.conv_state.scalar_type());
  }

  return out.to(x.scalar_type());
}

torch::Tensor gated_layer_norm(GatedLayerNormParams& params,
                               const std::optional<torch::Tensor>& output_buf) {
  if (params.is_rms_norm && params.norm_before_gate && params.z.has_value() &&
      params.z.value().defined() && !params.bias.defined()) {
    const int64_t last_dim = params.x.size(-1);
    const int64_t group_size_val =
        params.group_size > 0 ? params.group_size : last_dim;
    const bool dtype_ok = params.x.scalar_type() == torch::kBFloat16 ||
                          params.x.scalar_type() == torch::kHalf ||
                          params.x.scalar_type() == torch::kFloat32;
    const torch::Tensor& z = params.z.value();
    const bool has_out = output_buf.has_value() && output_buf->defined();
    const bool common_ok =
        group_size_val == last_dim && dtype_ok &&
        params.x.scalar_type() == z.scalar_type() &&
        params.x.scalar_type() == params.weight.scalar_type() &&
        (!has_out || params.x.scalar_type() == output_buf->scalar_type()) &&
        params.weight.is_contiguous() && params.weight.dim() == 1 &&
        params.weight.size(0) == last_dim;
    const bool fused_3d_ok =
        common_ok && params.x.dim() == 3 && z.dim() == 3 &&
        params.x.sizes() == z.sizes() && last_dim == 128 &&
        params.x.stride(2) == 1 && z.stride(2) == 1 &&
        (!has_out || (output_buf->is_contiguous() &&
                      output_buf->sizes() == params.x.sizes()));
    const bool fused_nd_ok =
        common_ok && params.x.is_contiguous() && z.is_contiguous() &&
        params.x.numel() == z.numel() &&
        (!has_out || (output_buf->is_contiguous() &&
                      output_buf->numel() == params.x.numel()));
    if (fused_3d_ok || fused_nd_ok) {
      TORCH_CHECK(params.x.device().is_privateuseone(),
                  "gated_layer_norm: x must be a MUSA tensor, got ",
                  params.x.device());
      TORCH_CHECK(
          params.weight.device() == params.x.device() &&
              z.device() == params.x.device() &&
              (!has_out || output_buf->device() == params.x.device()),
          "gated_layer_norm: x, weight, z, and output_buf must be on the same "
          "MUSA device (got x=",
          params.x.device(),
          ", weight=",
          params.weight.device(),
          ", z=",
          z.device(),
          has_out ? ", output_buf=" + output_buf->device().str() : "",
          ")");
      torch::Tensor out =
          has_out ? *output_buf
                  : torch::empty(params.x.sizes(), params.x.options());
      if (fused_3d_ok) {
        if (params.x.numel() > 0) {
          gated_rms_norm_h128_3d_fused(
              params.x, params.weight, z, out, params.eps);
        }
        return out;
      }
      if (params.x.numel() > 0) {
        auto x_2d = params.x.reshape({-1, last_dim});
        auto z_2d = z.reshape({-1, last_dim});
        auto out_2d = out.reshape({-1, last_dim});
        gated_rms_norm_fused(x_2d, params.weight, z_2d, out_2d, params.eps);
      }
      return out.reshape(params.x.sizes());
    }
  }
  return gated_layer_norm_ref(params);
}

std::pair<torch::Tensor, torch::Tensor> partial_rotary_embedding(
    PartialRotaryEmbeddingParams& params) {
  partial_rotary_embedding_inplace(params.positions,
                                   params.query,
                                   params.key,
                                   params.cos_sin_cache,
                                   params.head_size,
                                   params.rotary_dim,
                                   params.is_neox_style);
  return {params.query, params.key};
}

namespace {

template <typename scalar_t>
__global__ void gdn_fused_qkvzba_split_contiguous_kernel(
    scalar_t* __restrict__ mixed_qkv,
    scalar_t* __restrict__ z,
    scalar_t* __restrict__ b,
    scalar_t* __restrict__ a,
    const scalar_t* __restrict__ mixed_qkvz,
    const scalar_t* __restrict__ mixed_ba,
    int64_t m,
    int32_t num_heads_qk,
    int32_t num_heads_v,
    int32_t head_qk,
    int32_t head_v,
    int32_t v_per_group) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t hq = static_cast<int32_t>(blockIdx.y);
  if (row >= m) {
    return;
  }

  const int32_t total_q = num_heads_qk * head_qk;
  const int32_t total_k = total_q;
  const int32_t total_v = num_heads_v * head_v;
  const int32_t qkv_dim = total_q + total_k + total_v;
  const int32_t total_qkvz = qkv_dim + total_v;
  const int32_t v_group_dim = v_per_group * head_v;

  const int64_t qkvz_base = row * total_qkvz;
  const int64_t qkv_base = row * qkv_dim;
  const int64_t z_base = row * num_heads_v * head_v;
  const int64_t ba_base = row * (2 * num_heads_v);

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < head_qk;
       d += blockDim.x) {
    mixed_qkv[qkv_base + hq * head_qk + d] =
        mixed_qkvz[qkvz_base + hq * head_qk + d];
    mixed_qkv[qkv_base + total_q + hq * head_qk + d] =
        mixed_qkvz[qkvz_base + total_q + hq * head_qk + d];
  }

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < v_group_dim;
       d += blockDim.x) {
    const int32_t v_offset = hq * v_group_dim + d;
    mixed_qkv[qkv_base + total_q + total_k + v_offset] =
        mixed_qkvz[qkvz_base + total_q + total_k + v_offset];
    z[z_base + hq * v_group_dim + d] =
        mixed_qkvz[qkvz_base + qkv_dim + v_offset];
  }

  for (int32_t d = static_cast<int32_t>(threadIdx.x); d < v_per_group;
       d += blockDim.x) {
    const int32_t v_head = hq * v_per_group + d;
    b[row * num_heads_v + v_head] = mixed_ba[ba_base + v_head];
    a[row * num_heads_v + v_head] = mixed_ba[ba_base + num_heads_v + v_head];
  }
}

void launch_gdn_fused_qkvzba_split_contiguous(const torch::Tensor& mixed_qkvz,
                                              const torch::Tensor& mixed_ba,
                                              torch::Tensor& mixed_qkv,
                                              torch::Tensor& z,
                                              torch::Tensor& b,
                                              torch::Tensor& a,
                                              int64_t num_heads_qk,
                                              int64_t num_heads_v,
                                              int64_t head_qk,
                                              int64_t head_v) {
  const int64_t m = mixed_qkvz.size(0);
  if (m == 0) {
    return;
  }
  const int32_t nk = static_cast<int32_t>(num_heads_qk);
  const int32_t nv = static_cast<int32_t>(num_heads_v);
  const int32_t hk = static_cast<int32_t>(head_qk);
  const int32_t hv = static_cast<int32_t>(head_v);
  const int32_t vpk = nv / nk;

  const at::cuda::CUDAGuard device_guard(mixed_qkvz.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const dim3 grid(static_cast<unsigned int>(m), static_cast<unsigned int>(nk));
  const int32_t threads = std::min(128, std::max(hk, vpk * hv));

  switch (mixed_qkvz.scalar_type()) {
    case torch::kBFloat16:
      gdn_fused_qkvzba_split_contiguous_kernel<__nv_bfloat16>
          <<<grid, threads, 0, stream>>>(
              reinterpret_cast<__nv_bfloat16*>(mixed_qkv.data_ptr()),
              reinterpret_cast<__nv_bfloat16*>(z.data_ptr()),
              reinterpret_cast<__nv_bfloat16*>(b.data_ptr()),
              reinterpret_cast<__nv_bfloat16*>(a.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(mixed_qkvz.data_ptr()),
              reinterpret_cast<const __nv_bfloat16*>(mixed_ba.data_ptr()),
              m,
              nk,
              nv,
              hk,
              hv,
              vpk);
      break;
    case torch::kHalf:
      gdn_fused_qkvzba_split_contiguous_kernel<__half>
          <<<grid, threads, 0, stream>>>(
              reinterpret_cast<__half*>(mixed_qkv.data_ptr()),
              reinterpret_cast<__half*>(z.data_ptr()),
              reinterpret_cast<__half*>(b.data_ptr()),
              reinterpret_cast<__half*>(a.data_ptr()),
              reinterpret_cast<const __half*>(mixed_qkvz.data_ptr()),
              reinterpret_cast<const __half*>(mixed_ba.data_ptr()),
              m,
              nk,
              nv,
              hk,
              hv,
              vpk);
      break;
    default:
      LOG(FATAL) << "gdn_fused_qkvzba_split_contiguous: unsupported dtype "
                 << mixed_qkvz.scalar_type();
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool is_compatible_output_buffer(const torch::Tensor& buffer,
                                 const torch::Tensor& input,
                                 int64_t rows,
                                 int64_t columns) {
  return buffer.defined() && buffer.dim() == 2 &&
         buffer.device() == input.device() &&
         buffer.scalar_type() == input.scalar_type() &&
         buffer.is_contiguous() && buffer.size(0) >= rows &&
         buffer.size(1) == columns;
}

}  // namespace

void gdn_fused_qkvzba_split_contiguous(const torch::Tensor& mixed_qkvz,
                                       const torch::Tensor& mixed_ba,
                                       torch::Tensor& mixed_qkv,
                                       torch::Tensor& z,
                                       torch::Tensor& b,
                                       torch::Tensor& a,
                                       int64_t num_heads_qk,
                                       int64_t num_heads_v,
                                       int64_t head_qk,
                                       int64_t head_v) {
  launch_gdn_fused_qkvzba_split_contiguous(mixed_qkvz,
                                           mixed_ba,
                                           mixed_qkv,
                                           z,
                                           b,
                                           a,
                                           num_heads_qk,
                                           num_heads_v,
                                           head_qk,
                                           head_v);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_qkvzba_split_reshape_cat_contiguous(
    FusedQkvzbaSplitReshapeParams& params,
    const FusedQkvzbaSplitReshapeExtras& extras) {
  const int64_t nk = static_cast<int64_t>(params.num_heads_qk);
  const int64_t nv = static_cast<int64_t>(params.num_heads_v);
  const int64_t hk = static_cast<int64_t>(params.head_qk);
  const int64_t hv = static_cast<int64_t>(params.head_v);
  CHECK(nk > 0 && nv > 0 && hk > 0 && hv > 0 && nv % nk == 0)
      << "fused_qkvzba_split_reshape_cat_contiguous: invalid head counts nk="
      << nk << " nv=" << nv << " hk=" << hk << " hv=" << hv;

  const auto& qkvz = params.mixed_qkvz;
  CHECK_EQ(qkvz.dim(), 2)
      << "fused_qkvzba_split_reshape_cat_contiguous: mixed_qkvz must be 2D";
  const int64_t n = qkvz.size(0);
  CHECK_LE(n, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()));
  const int64_t qkv_dim = 2 * nk * hk + nv * hv;
  const int64_t z_dim = nv * hv;
  CHECK(qkvz.size(-1) == qkv_dim + z_dim)
      << "fused_qkvzba_split_reshape_cat_contiguous: mixed_qkvz last dim "
         "mismatch, got "
      << qkvz.size(-1) << " expected " << (qkv_dim + z_dim);

  const auto& ba = params.mixed_ba;
  CHECK_EQ(ba.dim(), 2)
      << "fused_qkvzba_split_reshape_cat_contiguous: mixed_ba must be 2D";
  CHECK_EQ(ba.size(0), n)
      << "fused_qkvzba_split_reshape_cat_contiguous: row count mismatch";
  CHECK(ba.size(-1) == 2 * nv)
      << "fused_qkvzba_split_reshape_cat_contiguous: mixed_ba last dim "
         "mismatch, got "
      << ba.size(-1) << " expected " << (2 * nv);
  CHECK_EQ(ba.scalar_type(), qkvz.scalar_type())
      << "fused_qkvzba_split_reshape_cat_contiguous: input dtype mismatch";
  CHECK(ba.device() == qkvz.device())
      << "fused_qkvzba_split_reshape_cat_contiguous: input device mismatch";
  CHECK(qkvz.scalar_type() == torch::kBFloat16 ||
        qkvz.scalar_type() == torch::kFloat16)
      << "fused_qkvzba_split_reshape_cat_contiguous: unsupported dtype "
      << qkvz.scalar_type();

  const bool has_output_buffers =
      extras.mixed_qkv_out_buf.defined() || extras.z_out_buf.defined() ||
      extras.b_out_buf.defined() || extras.a_out_buf.defined();
  const bool use_output_buffers =
      is_compatible_output_buffer(extras.mixed_qkv_out_buf, qkvz, n, qkv_dim) &&
      is_compatible_output_buffer(extras.z_out_buf, qkvz, n, z_dim) &&
      is_compatible_output_buffer(extras.b_out_buf, qkvz, n, nv) &&
      is_compatible_output_buffer(extras.a_out_buf, qkvz, n, nv);
  CHECK(!has_output_buffers || use_output_buffers)
      << "fused_qkvzba_split_reshape_cat_contiguous: incompatible output "
         "buffers";
  if (use_output_buffers) {
    auto mixed_qkv_buf =
        extras.mixed_qkv_out_buf.narrow(/*dim=*/0, /*start=*/0, /*length=*/n);
    auto z_buf = extras.z_out_buf.narrow(/*dim=*/0, /*start=*/0, /*length=*/n);
    auto b_buf = extras.b_out_buf.narrow(/*dim=*/0, /*start=*/0, /*length=*/n);
    auto a_buf = extras.a_out_buf.narrow(/*dim=*/0, /*start=*/0, /*length=*/n);

    gdn_fused_qkvzba_split_contiguous(qkvz.contiguous(),
                                      ba.contiguous(),
                                      mixed_qkv_buf,
                                      z_buf,
                                      b_buf,
                                      a_buf,
                                      nk,
                                      nv,
                                      hk,
                                      hv);
    return {mixed_qkv_buf, z_buf, b_buf, a_buf};
  }

  auto mixed_qkv = torch::empty({n, qkv_dim}, qkvz.options());
  auto z = torch::empty({n, z_dim}, qkvz.options());
  auto b = torch::empty({n, nv}, ba.options());
  auto a = torch::empty({n, nv}, ba.options());
  gdn_fused_qkvzba_split_contiguous(
      qkvz.contiguous(), ba.contiguous(), mixed_qkv, z, b, a, nk, nv, hk, hv);
  return {mixed_qkv, z, b, a};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fused_qkvzba_split_reshape_cat(FusedQkvzbaSplitReshapeParams& params,
                               const FusedQkvzbaSplitReshapeExtras& extras) {
  if (extras.contiguous_input_layout) {
    return fused_qkvzba_split_reshape_cat_contiguous(params, extras);
  }
  const int64_t nk = static_cast<int64_t>(params.num_heads_qk);
  const int64_t nv = static_cast<int64_t>(params.num_heads_v);
  const int64_t hk = static_cast<int64_t>(params.head_qk);
  const int64_t hv = static_cast<int64_t>(params.head_v);
  CHECK(nk > 0 && nv > 0 && hk > 0 && hv > 0 && nv % nk == 0)
      << "fused_qkvzba_split_reshape_cat: invalid head counts nk=" << nk
      << " nv=" << nv << " hk=" << hk << " hv=" << hv;
  const int64_t vpk = nv / nk;
  const int64_t per_group = 2 * hk + 2 * vpk * hv;

  const auto& qkvz = params.mixed_qkvz;
  CHECK_EQ(qkvz.dim(), 2)
      << "fused_qkvzba_split_reshape_cat: mixed_qkvz must be 2D";
  const int64_t n = qkvz.size(0);
  CHECK(qkvz.size(-1) == nk * per_group)
      << "fused_qkvzba_split_reshape_cat: mixed_qkvz last dim mismatch, got "
      << qkvz.size(-1) << " expected " << nk * per_group;

  auto qkvz_g = qkvz.reshape({n, nk, per_group});
  auto q = qkvz_g.slice(-1, 0, hk);
  auto k = qkvz_g.slice(-1, hk, 2 * hk);
  auto v = qkvz_g.slice(-1, 2 * hk, 2 * hk + vpk * hv);
  auto z = qkvz_g.slice(-1, 2 * hk + vpk * hv, per_group);

  const auto& ba = params.mixed_ba;
  CHECK_EQ(ba.dim(), 2)
      << "fused_qkvzba_split_reshape_cat: mixed_ba must be 2D";
  CHECK_EQ(ba.size(0), n)
      << "fused_qkvzba_split_reshape_cat: row count mismatch";
  CHECK(ba.size(-1) == 2 * nv)
      << "fused_qkvzba_split_reshape_cat: mixed_ba last dim mismatch, got "
      << ba.size(-1) << " expected " << 2 * nv;
  CHECK(ba.scalar_type() == qkvz.scalar_type() && ba.device() == qkvz.device())
      << "fused_qkvzba_split_reshape_cat: input dtype/device mismatch";
  auto ba_g = ba.reshape({n, nk, 2 * vpk});
  auto b_slice = ba_g.slice(-1, 0, vpk);
  auto a_slice = ba_g.slice(-1, vpk, 2 * vpk);

  const int64_t qkv_dim = 2 * nk * hk + nv * hv;
  const int64_t z_dim = nv * hv;

  const bool has_output_buffers =
      extras.mixed_qkv_out_buf.defined() || extras.z_out_buf.defined() ||
      extras.b_out_buf.defined() || extras.a_out_buf.defined();
  const bool use_output_buffers =
      is_compatible_output_buffer(extras.mixed_qkv_out_buf, qkvz, n, qkv_dim) &&
      is_compatible_output_buffer(extras.z_out_buf, qkvz, n, z_dim) &&
      is_compatible_output_buffer(extras.b_out_buf, qkvz, n, nv) &&
      is_compatible_output_buffer(extras.a_out_buf, qkvz, n, nv);
  CHECK(!has_output_buffers || use_output_buffers)
      << "fused_qkvzba_split_reshape_cat: incompatible output buffers";
  if (use_output_buffers) {
    auto mixed_qkv_buf =
        extras.mixed_qkv_out_buf.narrow(/*dim=*/0, /*start=*/0, /*length=*/n);
    auto z_buf = extras.z_out_buf.narrow(/*dim=*/0, /*start=*/0, /*length=*/n);
    auto b_buf = extras.b_out_buf.narrow(/*dim=*/0, /*start=*/0, /*length=*/n);
    auto a_buf = extras.a_out_buf.narrow(/*dim=*/0, /*start=*/0, /*length=*/n);

    mixed_qkv_buf.narrow(/*dim=*/1, /*start=*/0, /*length=*/nk * hk)
        .view({n, nk, hk})
        .copy_(q);
    mixed_qkv_buf.narrow(/*dim=*/1, /*start=*/nk * hk, /*length=*/nk * hk)
        .view({n, nk, hk})
        .copy_(k);
    mixed_qkv_buf
        .narrow(/*dim=*/1,
                /*start=*/2 * nk * hk,
                /*length=*/nv * hv)
        .view({n, nk, vpk * hv})
        .copy_(v);
    z_buf.view({n, nk, vpk * hv}).copy_(z);
    b_buf.view({n, nk, vpk}).copy_(b_slice);
    a_buf.view({n, nk, vpk}).copy_(a_slice);

    return {mixed_qkv_buf, z_buf, b_buf, a_buf};
  }

  auto q_flat = q.reshape({n, nk * hk}).contiguous();
  auto k_flat = k.reshape({n, nk * hk}).contiguous();
  auto v_flat = v.reshape({n, nv * hv}).contiguous();
  auto z_flat = z.reshape({n, nv * hv}).contiguous();

  auto mixed_qkv = torch::cat({q_flat, k_flat, v_flat}, -1).contiguous();

  auto b = b_slice.reshape({n, nv}).contiguous();
  auto a = a_slice.reshape({n, nv}).contiguous();

  return {mixed_qkv, z_flat, b, a};
}

torch::Tensor recurrent_gated_delta_rule(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    torch::Tensor& state,
    const std::optional<torch::Tensor>& beta,
    const std::optional<double> scale,
    const std::optional<torch::Tensor>& actual_seq_lengths,
    const std::optional<torch::Tensor>& ssm_state_indices,
    const std::optional<torch::Tensor>& /*num_accepted_tokens*/,
    const std::optional<torch::Tensor>& g,
    const std::optional<torch::Tensor>& /*gk*/) {
  CHECK(scale.has_value()) << "recurrent_gated_delta_rule requires scale";
  CHECK(g.has_value()) << "recurrent_gated_delta_rule requires g";
  CHECK(beta.has_value()) << "recurrent_gated_delta_rule requires beta";

  const auto orig_dtype = value.scalar_type();
  auto q = query.to(torch::kFloat32);
  auto k = key.to(torch::kFloat32);
  auto v = value.to(torch::kFloat32);

  const int64_t Hqk = q.size(1);
  const int64_t Hv = v.size(1);
  if (Hqk != Hv) {
    CHECK(Hv % Hqk == 0) << "recurrent_gated_delta_rule: Hv (" << Hv
                         << ") must be a multiple of Hqk (" << Hqk
                         << ") for GQA expansion";
    const int64_t repeat = Hv / Hqk;
    q = q.repeat_interleave(repeat, /*dim=*/1);
    k = k.repeat_interleave(repeat, /*dim=*/1);
  }
  auto g_in = g.value().to(torch::kFloat32);
  auto beta_in = beta.value().to(torch::kFloat32);
  const double sc = scale.value();
  const double l2_eps = 1e-6;

  const int64_t num_tokens = q.size(0);
  auto out = torch::empty({num_tokens, q.size(1), v.size(-1)},
                          q.options().dtype(torch::kFloat32));

  int64_t batch_size = num_tokens;
  if (ssm_state_indices.has_value()) {
    batch_size = ssm_state_indices.value().size(0);
  }

  q = l2_norm(q, l2_eps) * static_cast<float>(sc);
  k = l2_norm(k, l2_eps);

  if (ssm_state_indices.has_value() && num_tokens == batch_size) {
    auto idx = as_long_indices(ssm_state_indices.value());
    auto st = state.index_select(0, idx)
                  .to(torch::kFloat32)
                  .transpose(-1, -2)
                  .contiguous();
    auto g_exp = g_in.exp().unsqueeze(-1).unsqueeze(-1);
    st = st * g_exp;
    auto kv_mem = (st * k.unsqueeze(-1)).sum(-2);
    auto delta = (v - kv_mem) * beta_in.unsqueeze(-1);
    st = st + k.unsqueeze(-1) * delta.unsqueeze(-2);
    auto out_v = (st * q.unsqueeze(-1)).sum(-2);
    state.index_copy_(
        0, idx, st.transpose(-1, -2).contiguous().to(state.scalar_type()));
    return out_v.to(orig_dtype);
  }

  LOG_FIRST_N(WARNING, 5)
      << "recurrent_gated_delta_rule: fell into the D2H host-loop fallback "
         "(batch_size="
      << batch_size << ", num_tokens=" << num_tokens
      << "). This copies seq/state indices to host and stalls the decode "
         "stream; expected only for non-decode shapes.";
  std::optional<torch::Tensor> actual_seq_lengths_cpu;
  if (actual_seq_lengths.has_value()) {
    actual_seq_lengths_cpu =
        actual_seq_lengths.value().to(torch::kCPU, torch::kLong).contiguous();
  }
  std::optional<torch::Tensor> ssm_state_indices_cpu;
  if (ssm_state_indices.has_value()) {
    ssm_state_indices_cpu =
        ssm_state_indices.value().to(torch::kCPU, torch::kLong).contiguous();
  }
  const int64_t* actual_seq_lengths_data =
      actual_seq_lengths_cpu.has_value()
          ? actual_seq_lengths_cpu->data_ptr<int64_t>()
          : nullptr;
  const int64_t* ssm_state_indices_data =
      ssm_state_indices_cpu.has_value()
          ? ssm_state_indices_cpu->data_ptr<int64_t>()
          : nullptr;

  for (int64_t b = 0; b < batch_size; ++b) {
    int64_t start = b;
    int64_t end = b + 1;
    if (actual_seq_lengths_data != nullptr) {
      start = actual_seq_lengths_data[b];
      end = actual_seq_lengths_data[b + 1];
    }

    int64_t slot = b;
    if (ssm_state_indices_data != nullptr) {
      slot = ssm_state_indices_data[b];
    }

    auto st = state[slot].to(torch::kFloat32).transpose(-1, -2).contiguous();

    for (int64_t t = start; t < end; ++t) {
      out[t] = recurrent_gdn_step(st, q[t], k[t], v[t], g_in[t], beta_in[t]);
    }

    state[slot] = st.transpose(-1, -2).to(state.scalar_type());
  }

  return out.to(orig_dtype);
}

namespace {

std::string mate_gdn_dtype_suffix(torch::ScalarType dtype) {
  if (dtype == torch::kBFloat16) {
    return "bf16";
  }
  if (dtype == torch::kFloat16) {
    return "f16";
  }
  LOG(FATAL) << "mate GDN decode expects bfloat16 or float16 q/k/v";
}

std::string get_mate_gdn_decode_uri(int64_t num_q_heads,
                                    int64_t num_v_heads,
                                    torch::ScalarType dtype) {
  std::ostringstream oss;
  oss << "mate_gdn_decode_hq" << num_q_heads << "_hv" << num_v_heads << "_"
      << mate_gdn_dtype_suffix(dtype);
  return oss.str();
}

std::string get_mate_gdn_decode_tvmffi_uri(int64_t num_q_heads,
                                           int64_t num_v_heads,
                                           torch::ScalarType dtype,
                                           int64_t batch_size) {
  std::ostringstream oss;
  oss << "mate_gdn_decode_tvmffi_hq" << num_q_heads << "_hv" << num_v_heads
      << "_" << mate_gdn_dtype_suffix(dtype);
  if (batch_size > 16) {
    oss << "_blarge";
  } else if (batch_size > 4) {
    oss << "_b16";
  } else if (batch_size > 2) {
    oss << "_b4";
  }
  return oss.str();
}

struct MateGdnDecodeLaunch {
  std::string uri;
  bool use_direct_tvmffi = false;
};

std::optional<MateGdnDecodeLaunch> select_mate_gdn_decode_launch(
    int64_t num_q_heads,
    int64_t num_v_heads,
    torch::ScalarType dtype,
    int64_t batch_size) {
  const std::string direct_uri = get_mate_gdn_decode_tvmffi_uri(
      num_q_heads, num_v_heads, dtype, batch_size);
  if (mate_module_available(direct_uri)) {
    MateGdnDecodeLaunch launch;
    launch.uri = direct_uri;
    launch.use_direct_tvmffi = true;
    return launch;
  }
  if (batch_size > 2) {
    return std::nullopt;
  }
  const std::string wrapper_uri =
      get_mate_gdn_decode_uri(num_q_heads, num_v_heads, dtype);
  if (!mate_module_available(wrapper_uri)) {
    return std::nullopt;
  }
  MateGdnDecodeLaunch launch;
  launch.uri = wrapper_uri;
  launch.use_direct_tvmffi = false;
  return launch;
}

}  // namespace

bool mate_gdn_decode_supported(int64_t num_k_heads,
                               int64_t num_v_heads,
                               torch::ScalarType dtype,
                               int64_t batch_size) {
  return select_mate_gdn_decode_launch(
             num_k_heads, num_v_heads, dtype, batch_size)
      .has_value();
}

torch::Tensor mate_gated_delta_rule_decode(
    musa::MateGatedDeltaRuleDecodeParams& params) {
  CHECK(params.use_qk_l2norm)
      << "mate GDN decode requires internal Q/K normalization";
  CHECK(std::isfinite(params.scale) && params.scale > 0.0)
      << "mate GDN decode requires a positive finite scale";
  auto mixed_qkv = params.mixed_qkv.contiguous();
  CHECK(mixed_qkv.dim() == 2) << "mate GDN decode expects mixed_qkv [B, D]";
  const int64_t batch_size = mixed_qkv.size(0);
  const int64_t num_k_heads = params.num_k_heads;
  const int64_t num_v_heads = params.num_v_heads;
  const int64_t head_k_dim = params.head_k_dim;
  const int64_t head_v_dim = params.head_v_dim;
  CHECK_GT(num_k_heads, 0);
  CHECK_GT(num_v_heads, 0);
  CHECK_GT(head_k_dim, 0);
  CHECK_GT(head_v_dim, 0);
  CHECK_EQ(num_v_heads % num_k_heads, 0);
  const int64_t qk_cols = num_k_heads * head_k_dim;
  const int64_t v_cols = num_v_heads * head_v_dim;
  CHECK(mixed_qkv.size(1) == 2 * qk_cols + v_cols)
      << "mate GDN decode mixed_qkv dim mismatch";
  CHECK(mixed_qkv.scalar_type() == torch::kBFloat16 ||
        mixed_qkv.scalar_type() == torch::kFloat16)
      << "mate GDN decode unsupported dtype " << mixed_qkv.scalar_type();
  CHECK(params.state.dim() == 4 && params.state.size(1) == num_v_heads &&
        params.state.size(2) == head_v_dim &&
        params.state.size(3) == head_k_dim)
      << "mate GDN decode state shape mismatch";
  CHECK_EQ(params.A_log.numel(), num_v_heads);
  CHECK_EQ(params.dt_bias.numel(), num_v_heads);
  CHECK_EQ(params.state_indices.numel(), batch_size);
  CHECK(params.state.device() == mixed_qkv.device() &&
        params.A_log.device() == mixed_qkv.device() &&
        params.dt_bias.device() == mixed_qkv.device() &&
        params.a.device() == mixed_qkv.device() &&
        params.b.device() == mixed_qkv.device() &&
        params.state_indices.device() == mixed_qkv.device())
      << "mate GDN decode inputs must be on the same device";

  // The FFI kernel accepts last-dimension-contiguous strided Q/K/V views.
  auto query = mixed_qkv.slice(/*dim=*/1, /*start=*/0, /*end=*/qk_cols)
                   .reshape({batch_size, num_k_heads, head_k_dim});
  auto key = mixed_qkv.slice(/*dim=*/1, /*start=*/qk_cols, /*end=*/2 * qk_cols)
                 .reshape({batch_size, num_k_heads, head_k_dim});
  auto value =
      mixed_qkv
          .slice(/*dim=*/1, /*start=*/2 * qk_cols, /*end=*/2 * qk_cols + v_cols)
          .reshape({batch_size, num_v_heads, head_v_dim});

  // MATE decode normalizes Q/K internally and requires FP32 state parameters.
  const torch::ScalarType io_dtype = query.scalar_type();
  auto a = (params.a.scalar_type() == io_dtype && params.a.is_contiguous())
               ? params.a
               : params.a.to(io_dtype).contiguous();
  auto b = (params.b.scalar_type() == io_dtype && params.b.is_contiguous())
               ? params.b
               : params.b.to(io_dtype).contiguous();
  if (a.dim() == 1) {
    a = a.unsqueeze(0);
  }
  if (b.dim() == 1) {
    b = b.unsqueeze(0);
  }
  CHECK(a.dim() == 2 && b.dim() == 2)
      << "mate GDN decode expects a/b shaped [B, Hv]";
  CHECK(a.size(0) == batch_size && a.size(1) == num_v_heads &&
        b.size(0) == batch_size && b.size(1) == num_v_heads)
      << "mate GDN decode a/b shape mismatch";

  auto state_f32 = (params.state.scalar_type() == torch::kFloat32 &&
                    params.state.is_contiguous())
                       ? params.state
                       : params.state.to(torch::kFloat32).contiguous();
  auto state_indices = params.state_indices.to(torch::kInt32).contiguous();
  auto a_log_f32 = params.A_log.to(torch::kFloat32).contiguous();
  auto dt_bias_f32 = params.dt_bias.to(torch::kFloat32).contiguous();
  auto output =
      params.decode_output.has_value() && params.decode_output.value().defined()
          ? params.decode_output.value()
          : torch::empty({batch_size, num_v_heads, head_v_dim},
                         value.options());
  CHECK(output.dim() == 3 && output.size(0) == batch_size &&
        output.size(1) == num_v_heads && output.size(2) == head_v_dim)
      << "mate GDN decode output shape mismatch";
  CHECK(output.scalar_type() == value.scalar_type() &&
        output.device() == value.device() && output.is_contiguous())
      << "mate GDN decode output must match value dtype/device and be "
         "contiguous";
  if (batch_size == 0) {
    return output;
  }

  const std::optional<MateGdnDecodeLaunch> launch =
      select_mate_gdn_decode_launch(
          num_k_heads, num_v_heads, query.scalar_type(), batch_size);
  CHECK(launch.has_value())
      << "Mate GDN decode has no installed module for batch_size=" << batch_size
      << ". Batches above 2 require the direct TVM-FFI module; smaller "
         "batches can use that module or the wrapper URI.";
  const bool use_direct_tvmffi = launch->use_direct_tvmffi;
  auto run = get_function(launch->uri, use_direct_tvmffi ? "main" : "run");

  {
    // Synchronize the FFI pool-stream fallback with the current torch stream.
    TvmffiStreamGuard stream_guard(query.device());

    if (use_direct_tvmffi) {
      // The native TVM-FFI ABI accepts scale as a runtime scalar.
      run(to_ffi_tensor(query),
          to_ffi_tensor(key),
          to_ffi_tensor(value),
          to_ffi_tensor(a_log_f32),
          to_ffi_tensor(a),
          to_ffi_tensor(dt_bias_f32),
          to_ffi_tensor(b),
          static_cast<float>(params.scale),
          to_ffi_tensor(state_indices),
          to_ffi_tensor(state_f32),
          to_ffi_tensor(output));
    } else {
      // The wrapper ABI uses a different argument order.
      run(to_ffi_tensor(query),
          to_ffi_tensor(key),
          to_ffi_tensor(value),
          to_ffi_tensor(a_log_f32),
          to_ffi_tensor(a),
          to_ffi_tensor(dt_bias_f32),
          to_ffi_tensor(b),
          to_ffi_tensor(state_indices),
          to_ffi_tensor(state_f32),
          to_ffi_tensor(output));
    }
  }

  // Avoid allocating a state copy when the FP32 state is updated in place.
  if (state_f32.data_ptr() != params.state.data_ptr()) {
    auto updated_state =
        state_f32.index_select(/*dim=*/0, state_indices.to(torch::kLong));
    params.state.index_copy_(
        /*dim=*/0,
        state_indices.to(torch::kLong),
        updated_state.to(params.state.scalar_type()));
  }

  return output;
}

namespace {

torch::Tensor l2norm_dim(const torch::Tensor& x, int64_t dim, double eps) {
  auto norm = torch::sqrt(torch::sum(torch::square(x), dim, true) + eps);
  return x / norm;
}

torch::Tensor repeat_heads(const torch::Tensor& t,
                           int64_t target_heads,
                           int64_t head_dim) {
  const int64_t cur = t.size(head_dim);
  if (cur == target_heads) {
    return t;
  }
  const int64_t repeats = target_heads / cur;
  std::vector<int64_t> view_shape = t.sizes().vec();
  view_shape.insert(view_shape.begin() + head_dim + 1, 1);
  std::vector<int64_t> expand_shape = view_shape;
  expand_shape[head_dim + 1] = repeats;
  std::vector<int64_t> out_shape = t.sizes().vec();
  out_shape[head_dim] = target_heads;
  return t.unsqueeze(head_dim + 1)
      .expand(expand_shape)
      .reshape(out_shape)
      .contiguous();
}

std::tuple<torch::Tensor, torch::Tensor> recurrent_one(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor g,
    torch::Tensor beta,
    std::optional<torch::Tensor> initial_state,
    bool use_qk_l2norm_in_kernel) {
  auto initial_dtype = query.dtype();
  if (use_qk_l2norm_in_kernel) {
    query = l2norm_dim(query, -1, 1e-6);
    key = l2norm_dim(key, -1, 1e-6);
  }
  auto tf = [](torch::Tensor x) {
    return x.transpose(1, 2).contiguous().to(torch::kFloat32);
  };
  query = tf(query);
  key = tf(key);
  value = tf(value);
  beta = tf(beta);
  g = tf(g);
  const int64_t vh = value.size(1);
  query = repeat_heads(query, vh, 1);
  key = repeat_heads(key, vh, 1);
  const int64_t bsz = key.size(0);
  const int64_t nh = key.size(1);
  const int64_t sl = key.size(2);
  const int64_t kd = key.size(3);
  const int64_t vd = value.size(3);
  const float scale_val = 1.0f / std::sqrt(static_cast<float>(query.size(-1)));
  query = query * scale_val;
  auto core = torch::zeros(
      {bsz, nh, sl, vd},
      torch::TensorOptions().dtype(torch::kFloat32).device(value.device()));
  torch::Tensor state;
  if (!initial_state.has_value()) {
    state = torch::zeros(
        {bsz, nh, kd, vd},
        torch::TensorOptions().dtype(torch::kFloat32).device(value.device()));
  } else {
    state = initial_state.value().to(value.device(), torch::kFloat32);
  }
  for (int64_t i = 0; i < sl; ++i) {
    auto q_t = query.select(2, i);
    auto k_t = key.select(2, i);
    auto v_t = value.select(2, i);
    auto g_t = g.select(2, i).exp().unsqueeze(-1).unsqueeze(-1);
    auto beta_t = beta.select(2, i).unsqueeze(-1);
    state = state * g_t;
    auto kv_mem = torch::sum(state * k_t.unsqueeze(-1), -2);
    auto delta = (v_t - kv_mem) * beta_t;
    state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2);
    core.select(2, i) = torch::sum(state * q_t.unsqueeze(-1), -2);
  }
  core = core.transpose(1, 2).contiguous().to(initial_dtype);
  return std::make_tuple(core, state);
}

}  // namespace

torch::Tensor fused_sigmoid_gating_delta_rule_update(
    FusedSigmoidGatingDeltaRuleUpdateParams& params) {
  auto a_f = params.a.to(torch::kFloat32);
  auto b_f = params.b.to(torch::kFloat32);
  auto dt_bias_f = params.dt_bias.to(torch::kFloat32);
  auto A_log_f = params.A_log.to(torch::kFloat32);
  auto beta = torch::sigmoid(b_f);
  auto sp = torch::nn::functional::softplus(
      a_f + dt_bias_f,
      torch::nn::functional::SoftplusFuncOptions()
          .beta(params.softplus_beta)
          .threshold(params.softplus_threshold));
  auto g = (-(A_log_f.exp()) * sp).to(params.q.dtype());
  beta = beta.to(params.q.dtype());

  auto idx_cpu =
      params.initial_state_indices.to(torch::kCPU, torch::kLong).contiguous();
  auto idx_acc = idx_cpu.accessor<int64_t, 1>();
  const int64_t bsz = params.q.size(0);
  auto& ssm = params.initial_state_source;
  std::vector<torch::Tensor> cores;
  cores.reserve(static_cast<size_t>(bsz));
  for (int64_t i = 0; i < bsz; ++i) {
    const int64_t slot = idx_acc[i];
    auto state = ssm.narrow(0, slot, 1).to(torch::kFloat32);
    auto q_i = params.q.narrow(0, i, 1);
    auto k_i = params.k.narrow(0, i, 1);
    auto v_i = params.v.narrow(0, i, 1);
    auto g_i = g.narrow(0, i, 1);
    auto beta_i = beta.narrow(0, i, 1);
    auto [core_i, state_i] = recurrent_one(
        q_i, k_i, v_i, g_i, beta_i, state, params.use_qk_l2norm_in_kernel);
    ssm.narrow(0, slot, 1).copy_(state_i.to(ssm.dtype()));
    cores.push_back(core_i);
  }
  return torch::cat(cores, 0).contiguous();
}

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T v) {
  if constexpr (std::is_same_v<T, __half>) {
    return __half2float(v);
  } else if constexpr (std::is_same_v<T, __nv_bfloat16> ||
                       std::is_same_v<T, __mt_bfloat16>) {
    return __bfloat162float(v);
  } else {
    return static_cast<float>(v);
  }
}

template <typename T>
__device__ __forceinline__ T from_f32(float v) {
  if constexpr (std::is_same_v<T, __half>) {
    return __float2half_rn(v);
  } else if constexpr (std::is_same_v<T, __nv_bfloat16> ||
                       std::is_same_v<T, __mt_bfloat16>) {
    return __float2bfloat16_rn(v);
  } else {
    return static_cast<T>(v);
  }
}

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_sigmoid_f32(float z) {
  constexpr float kLog2e = 1.4426950408889634f;
  return 1.0f / (1.0f + exp2f(-z * kLog2e));
}

}  // namespace

namespace {

template <typename T>
__global__ void __launch_bounds__(256, 1)
    l2_norm_pair_h128_rows_kernel(const T* query,
                                  const T* key,
                                  T* query_out,
                                  T* key_out,
                                  int32_t rows,
                                  int64_t num_tokens,
                                  int64_t num_heads,
                                  int64_t query_stride_b,
                                  int64_t query_stride_t,
                                  int64_t query_stride_h,
                                  int64_t key_stride_b,
                                  int64_t key_stride_t,
                                  int64_t key_stride_h,
                                  int64_t query_out_stride_b,
                                  int64_t query_out_stride_t,
                                  int64_t query_out_stride_h,
                                  int64_t key_out_stride_b,
                                  int64_t key_out_stride_t,
                                  int64_t key_out_stride_h,
                                  float eps) {
  constexpr int32_t kColumns = 128;
  constexpr int32_t kLanesPerRow = 32;
  constexpr int32_t kValuesPerLane = kColumns / kLanesPerRow;
  constexpr int32_t kRowsPerBlock = 8;

  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kLanesPerRow;
  const int32_t row_in_block = static_cast<int32_t>(threadIdx.x) / kLanesPerRow;
  const int32_t row =
      static_cast<int32_t>(blockIdx.x) * kRowsPerBlock + row_in_block;
  if (row >= rows) {
    return;
  }

  const int64_t rows_per_batch = num_tokens * num_heads;
  const int64_t batch_idx = static_cast<int64_t>(row) / rows_per_batch;
  const int64_t row_in_batch =
      static_cast<int64_t>(row) - batch_idx * rows_per_batch;
  const int64_t token_idx = row_in_batch / num_heads;
  const int64_t head_idx = row_in_batch - token_idx * num_heads;
  const int64_t query_row_offset = batch_idx * query_stride_b +
                                   token_idx * query_stride_t +
                                   head_idx * query_stride_h;
  const int64_t key_row_offset = batch_idx * key_stride_b +
                                 token_idx * key_stride_t +
                                 head_idx * key_stride_h;
  const int32_t column_base = lane * kValuesPerLane;
  float query_values[kValuesPerLane];
  float key_values[kValuesPerLane];
  float query_sum = 0.0f;
  float key_sum = 0.0f;
#pragma unroll
  for (int32_t index = 0; index < kValuesPerLane; ++index) {
    const int64_t column = static_cast<int64_t>(column_base + index);
    query_values[index] = to_f32<T>(query[query_row_offset + column]);
    key_values[index] = to_f32<T>(key[key_row_offset + column]);
    query_sum += query_values[index] * query_values[index];
    key_sum += key_values[index] * key_values[index];
  }

#pragma unroll
  for (int32_t offset = kLanesPerRow / 2; offset > 0; offset >>= 1) {
    query_sum += __shfl_xor_sync(0xffffffffu, query_sum, offset, kLanesPerRow);
    key_sum += __shfl_xor_sync(0xffffffffu, key_sum, offset, kLanesPerRow);
  }
  const float query_inv_norm = rsqrtf(query_sum + eps);
  const float key_inv_norm = rsqrtf(key_sum + eps);

  const int64_t query_out_row_offset = batch_idx * query_out_stride_b +
                                       token_idx * query_out_stride_t +
                                       head_idx * query_out_stride_h;
  const int64_t key_out_row_offset = batch_idx * key_out_stride_b +
                                     token_idx * key_out_stride_t +
                                     head_idx * key_out_stride_h;
#pragma unroll
  for (int32_t index = 0; index < kValuesPerLane; ++index) {
    const int64_t column = static_cast<int64_t>(column_base + index);
    query_out[query_out_row_offset + column] =
        from_f32<T>(query_values[index] * query_inv_norm);
    key_out[key_out_row_offset + column] =
        from_f32<T>(key_values[index] * key_inv_norm);
  }
}

template <typename T>
void launch_l2_norm_pair_h128(const torch::Tensor& query,
                              const torch::Tensor& key,
                              torch::Tensor& query_out,
                              torch::Tensor& key_out,
                              int32_t rows,
                              double eps,
                              cudaStream_t stream) {
  constexpr int32_t kRowsPerBlock = 8;
  constexpr int32_t kThreads = 256;
  const int32_t blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
  l2_norm_pair_h128_rows_kernel<T><<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const T*>(query.data_ptr()),
      reinterpret_cast<const T*>(key.data_ptr()),
      reinterpret_cast<T*>(query_out.data_ptr()),
      reinterpret_cast<T*>(key_out.data_ptr()),
      rows,
      query.size(1),
      query.size(2),
      query.stride(0),
      query.stride(1),
      query.stride(2),
      key.stride(0),
      key.stride(1),
      key.stride(2),
      query_out.stride(0),
      query_out.stride(1),
      query_out.stride(2),
      key_out.stride(0),
      key_out.stride(1),
      key_out.stride(2),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename input_t, typename output_t>
__global__ void gdn_gating_kernel(const input_t* __restrict__ a,
                                  const input_t* __restrict__ b,
                                  const float* __restrict__ A_log,
                                  const float* __restrict__ dt_bias,
                                  output_t* __restrict__ g_out,
                                  output_t* __restrict__ beta_out,
                                  int64_t n_elem,
                                  int32_t num_heads,
                                  float sp_beta,
                                  float threshold) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_elem) {
    return;
  }
  const int32_t head_idx = static_cast<int32_t>(idx % num_heads);

  const float pre = static_cast<float>(a[idx]) + dt_bias[head_idx];
  const float bx = sp_beta * pre;
  const float sp = (bx > threshold) ? pre : (log1pf(expf(bx)) / sp_beta);
  const float g = -expf(A_log[head_idx]) * sp;
  const float beta = 1.f / (1.f + expf(-static_cast<float>(b[idx])));

  g_out[idx] = static_cast<output_t>(g);
  beta_out[idx] = static_cast<output_t>(beta);
}

template <typename input_t, typename output_t>
void launch(const torch::Tensor& a,
            const torch::Tensor& b,
            const torch::Tensor& A_log_f32,
            const torch::Tensor& dt_bias_f32,
            torch::Tensor& g,
            torch::Tensor& beta,
            int64_t n_elem,
            int32_t num_heads,
            float sp_beta,
            float threshold,
            cudaStream_t stream) {
  constexpr int32_t kThreads = 256;
  const int32_t blocks =
      static_cast<int32_t>((n_elem + kThreads - 1) / kThreads);
  gdn_gating_kernel<input_t, output_t>
      <<<blocks, kThreads, 0, stream>>>(a.data_ptr<input_t>(),
                                        b.data_ptr<input_t>(),
                                        A_log_f32.data_ptr<float>(),
                                        dt_bias_f32.data_ptr<float>(),
                                        g.data_ptr<output_t>(),
                                        beta.data_ptr<output_t>(),
                                        n_elem,
                                        num_heads,
                                        sp_beta,
                                        threshold);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

namespace {

void l2_norm_pair_fused_out(const torch::Tensor& query,
                            const torch::Tensor& key,
                            torch::Tensor& query_out,
                            torch::Tensor& key_out,
                            double eps) {
  CHECK(query.sizes() == key.sizes())
      << "l2_norm_pair_fused requires matching Q/K shapes";
  CHECK(query.scalar_type() == key.scalar_type())
      << "l2_norm_pair_fused requires matching Q/K dtypes";
  CHECK(query.device() == key.device())
      << "l2_norm_pair_fused requires matching Q/K devices";
  CHECK(query.scalar_type() == torch::kBFloat16 ||
        query.scalar_type() == torch::kFloat16 ||
        query.scalar_type() == torch::kFloat32)
      << "l2_norm_pair_fused: unsupported dtype " << query.scalar_type();
  CHECK_EQ(query.dim(), 4) << "l2_norm_pair_fused requires 4D Q/K tensors";
  CHECK_EQ(query.stride(-1), 1)
      << "l2_norm_pair_fused requires contiguous Q last dimension";
  CHECK_EQ(key.stride(-1), 1)
      << "l2_norm_pair_fused requires contiguous K last dimension";
  CHECK_EQ(query.size(-1), 128)
      << "l2_norm_pair_fused currently supports head dimension 128";
  CHECK(query_out.sizes() == query.sizes() && key_out.sizes() == key.sizes())
      << "l2_norm_pair_fused output shapes must match inputs";
  CHECK(query_out.scalar_type() == query.scalar_type() &&
        key_out.scalar_type() == key.scalar_type())
      << "l2_norm_pair_fused output dtypes must match inputs";
  CHECK(query_out.device() == query.device() &&
        key_out.device() == key.device())
      << "l2_norm_pair_fused output devices must match inputs";
  CHECK_EQ(query_out.stride(-1), 1)
      << "l2_norm_pair_fused requires contiguous Q output last dimension";
  CHECK_EQ(key_out.stride(-1), 1)
      << "l2_norm_pair_fused requires contiguous K output last dimension";

  const int64_t rows_i64 = query.numel() / query.size(-1);
  CHECK_LE(rows_i64, std::numeric_limits<int32_t>::max());
  const int32_t rows = static_cast<int32_t>(rows_i64);
  if (rows == 0) {
    return;
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(query));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  switch (query.scalar_type()) {
    case torch::kBFloat16:
      launch_l2_norm_pair_h128<__nv_bfloat16>(
          query, key, query_out, key_out, rows, eps, stream);
      break;
    case torch::kHalf:
      launch_l2_norm_pair_h128<__half>(
          query, key, query_out, key_out, rows, eps, stream);
      break;
    case torch::kFloat32:
      launch_l2_norm_pair_h128<float>(
          query, key, query_out, key_out, rows, eps, stream);
      break;
    default:
      LOG(FATAL) << "l2_norm_pair_fused: unsupported dtype "
                 << query.scalar_type();
  }
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> l2_norm_pair_fused(
    const torch::Tensor& query,
    const torch::Tensor& key,
    double eps) {
  torch::Tensor query_out = torch::empty(query.sizes(), query.options());
  torch::Tensor key_out = torch::empty(key.sizes(), key.options());
  l2_norm_pair_fused_out(query, key, query_out, key_out, eps);
  return {query_out, key_out};
}

void l2_norm_pair_fused_inplace(torch::Tensor& query,
                                torch::Tensor& key,
                                double eps) {
  l2_norm_pair_fused_out(query, key, query, key, eps);
}

namespace {

std::pair<torch::Tensor, torch::Tensor> gdn_gating(const torch::Tensor& a,
                                                   const torch::Tensor& b,
                                                   const torch::Tensor& a_log,
                                                   const torch::Tensor& dt_bias,
                                                   double softplus_beta,
                                                   double softplus_threshold) {
  const int64_t num_heads = a.size(-1);
  const int64_t n_elem = a.numel();
  auto a_c = a.contiguous();
  auto b_c = b.contiguous();
  auto a_log_f32 = a_log.to(torch::kFloat32).contiguous();
  auto dt_bias_f32 = dt_bias.to(torch::kFloat32).contiguous();
  const auto output_options = a_c.options().dtype(torch::kFloat32);
  auto g = torch::empty(a_c.sizes(), output_options);
  auto beta = torch::empty(a_c.sizes(), output_options);
  if (n_elem == 0) {
    return {g, beta};
  }

  const at::cuda::OptionalCUDAGuard guard(device_of(a));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (a_c.scalar_type() == torch::kFloat32) {
    launch<float, float>(a_c,
                         b_c,
                         a_log_f32,
                         dt_bias_f32,
                         g,
                         beta,
                         n_elem,
                         static_cast<int32_t>(num_heads),
                         static_cast<float>(softplus_beta),
                         static_cast<float>(softplus_threshold),
                         stream);
  } else if (a_c.scalar_type() == torch::kBFloat16) {
    launch<at::BFloat16, float>(a_c,
                                b_c,
                                a_log_f32,
                                dt_bias_f32,
                                g,
                                beta,
                                n_elem,
                                static_cast<int32_t>(num_heads),
                                static_cast<float>(softplus_beta),
                                static_cast<float>(softplus_threshold),
                                stream);
  } else {
    LOG(FATAL) << "gdn_gating: unsupported dtype " << a_c.scalar_type();
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {g, beta};
}

template <typename T, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS, 1)
    gated_rms_norm_kernel(const T* __restrict__ x,
                          const T* __restrict__ w,
                          const T* __restrict__ z,
                          T* __restrict__ y,
                          int64_t x_stride_row,
                          int64_t z_stride_row,
                          int64_t y_stride_row,
                          int N,
                          float eps,
                          float inv_N) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const T* __restrict__ x_row = x + static_cast<int64_t>(row) * x_stride_row;
  const T* __restrict__ z_row = z + static_cast<int64_t>(row) * z_stride_row;
  T* __restrict__ y_row = y + static_cast<int64_t>(row) * y_stride_row;

  float local_sum = 0.0f;
  for (int n = tid; n < N; n += BLOCK_THREADS) {
    const float x_val = to_f32<T>(x_row[n]);
    local_sum += x_val * x_val;
  }

  __shared__ float reduce[BLOCK_THREADS];
  reduce[tid] = local_sum;
  __syncthreads();
#pragma unroll
  for (int stride = BLOCK_THREADS / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      reduce[tid] += reduce[tid + stride];
    }
    __syncthreads();
  }

  __shared__ float inv_rms_shared;
  if (tid == 0) {
    inv_rms_shared = rsqrtf(reduce[0] * inv_N + eps);
  }
  __syncthreads();
  const float inv_rms = inv_rms_shared;

  for (int n = tid; n < N; n += BLOCK_THREADS) {
    const float x_val = to_f32<T>(x_row[n]);
    const float w_val = to_f32<T>(w[n]);
    const float z_val = to_f32<T>(z_row[n]);
    const float normed = x_val * inv_rms * w_val;
    const float gate = z_val * fast_sigmoid_f32(z_val);
    y_row[n] = from_f32<T>(normed * gate);
  }
}

template <typename T>
__global__ void __launch_bounds__(256, 1)
    gated_rms_norm_h128_rows_kernel(const T* __restrict__ x,
                                    const T* __restrict__ w,
                                    const T* __restrict__ z,
                                    T* __restrict__ y,
                                    int64_t x_stride_row,
                                    int64_t z_stride_row,
                                    int64_t y_stride_row,
                                    int32_t rows,
                                    float eps) {
  // Process eight H=128 rows per block.
  constexpr int32_t kLanesPerRow = 32;
  constexpr int32_t kValuesPerLane = 4;
  constexpr int32_t kRowsPerBlock = 8;
  static_assert(kLanesPerRow * kValuesPerLane == 128);

  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kLanesPerRow;
  const int32_t row_in_block = static_cast<int32_t>(threadIdx.x) / kLanesPerRow;
  const int32_t row =
      static_cast<int32_t>(blockIdx.x) * kRowsPerBlock + row_in_block;
  if (row >= rows) {
    return;
  }

  const T* __restrict__ x_row = x + static_cast<int64_t>(row) * x_stride_row;
  const T* __restrict__ z_row = z + static_cast<int64_t>(row) * z_stride_row;
  T* __restrict__ y_row = y + static_cast<int64_t>(row) * y_stride_row;

  const int32_t column_base = lane * kValuesPerLane;
  float x_values[kValuesPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (int32_t index = 0; index < kValuesPerLane; ++index) {
    const int32_t column = column_base + index;
    x_values[index] = to_f32<T>(x_row[column]);
    local_sum += x_values[index] * x_values[index];
  }

#pragma unroll
  for (int32_t offset = kLanesPerRow / 2; offset > 0; offset >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset, kLanesPerRow);
  }
  const float inv_rms = rsqrtf(local_sum * (1.0f / 128.0f) + eps);

#pragma unroll
  for (int32_t index = 0; index < kValuesPerLane; ++index) {
    const int32_t column = column_base + index;
    const float z_value = to_f32<T>(z_row[column]);
    const float gated = z_value * fast_sigmoid_f32(z_value);
    y_row[column] =
        from_f32<T>(x_values[index] * inv_rms * to_f32<T>(w[column]) * gated);
  }
}

inline int pick_block_threads(int N) {
  int bt = 32;
  while (bt < N && bt < 1024) {
    bt <<= 1;
  }
  return bt;
}

#define GATED_RMSNORM_DISPATCH_BLOCK(T_TYPE, BT)                \
  do {                                                          \
    gated_rms_norm_kernel<T_TYPE, BT><<<rows, BT, 0, stream>>>( \
        reinterpret_cast<const T_TYPE*>(x.data_ptr()),          \
        reinterpret_cast<const T_TYPE*>(weight.data_ptr()),     \
        reinterpret_cast<const T_TYPE*>(z.data_ptr()),          \
        reinterpret_cast<T_TYPE*>(output.data_ptr()),           \
        x.stride(0),                                            \
        z.stride(0),                                            \
        output.stride(0),                                       \
        N,                                                      \
        static_cast<float>(eps),                                \
        inv_N);                                                 \
  } while (0)

template <typename T>
void launch_gated_rms_norm(const torch::Tensor& x,
                           const torch::Tensor& weight,
                           const torch::Tensor& z,
                           torch::Tensor& output,
                           int N,
                           double eps,
                           cudaStream_t stream) {
  const int rows = static_cast<int>(x.size(0));
  if (N == 128 && rows > 128) {
    constexpr int32_t kRowsPerBlock = 8;
    constexpr int32_t kThreads = 256;
    const int32_t blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
    gated_rms_norm_h128_rows_kernel<T><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const T*>(x.data_ptr()),
        reinterpret_cast<const T*>(weight.data_ptr()),
        reinterpret_cast<const T*>(z.data_ptr()),
        reinterpret_cast<T*>(output.data_ptr()),
        x.stride(0),
        z.stride(0),
        output.stride(0),
        rows,
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int block_threads = pick_block_threads(N);
  const float inv_N = 1.0f / static_cast<float>(N);
  switch (block_threads) {
    case 32:
      GATED_RMSNORM_DISPATCH_BLOCK(T, 32);
      break;
    case 64:
      GATED_RMSNORM_DISPATCH_BLOCK(T, 64);
      break;
    case 128:
      GATED_RMSNORM_DISPATCH_BLOCK(T, 128);
      break;
    case 256:
      GATED_RMSNORM_DISPATCH_BLOCK(T, 256);
      break;
    case 512:
      GATED_RMSNORM_DISPATCH_BLOCK(T, 512);
      break;
    default:
      GATED_RMSNORM_DISPATCH_BLOCK(T, 1024);
      break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#undef GATED_RMSNORM_DISPATCH_BLOCK

void gated_rms_norm_fused(const torch::Tensor& x,
                          const torch::Tensor& weight,
                          const torch::Tensor& z,
                          torch::Tensor output,
                          double eps) {
  TORCH_CHECK(x.device().is_privateuseone(),
              "gated_rms_norm_fused: x must be a MUSA tensor, got ",
              x.device());
  TORCH_CHECK(weight.device() == x.device() && z.device() == x.device() &&
                  output.device() == x.device(),
              "gated_rms_norm_fused: x, weight, z, and output must be on the "
              "same MUSA device (got x=",
              x.device(),
              ", weight=",
              weight.device(),
              ", z=",
              z.device(),
              ", output=",
              output.device(),
              ")");
  CHECK(x.dim() == 2) << "gated_rms_norm_fused: x must be 2D [M, N]";
  CHECK(z.dim() == 2) << "gated_rms_norm_fused: z must be 2D [M, N]";
  CHECK(output.dim() == 2) << "gated_rms_norm_fused: output must be 2D [M, N]";
  CHECK(weight.dim() == 1) << "gated_rms_norm_fused: weight must be 1D [N]";
  CHECK(x.size(0) == z.size(0) && x.size(0) == output.size(0))
      << "gated_rms_norm_fused: row count mismatch";
  CHECK(x.size(1) == z.size(1) && x.size(1) == output.size(1))
      << "gated_rms_norm_fused: column count mismatch";
  CHECK(weight.size(0) == x.size(1))
      << "gated_rms_norm_fused: weight size mismatch";
  CHECK(x.scalar_type() == z.scalar_type() &&
        x.scalar_type() == output.scalar_type() &&
        x.scalar_type() == weight.scalar_type())
      << "gated_rms_norm_fused: dtype mismatch";
  CHECK(x.stride(-1) == 1 && z.stride(-1) == 1 && output.stride(-1) == 1 &&
        weight.stride(0) == 1)
      << "gated_rms_norm_fused: last dim must be contiguous (stride==1)";

  const int N = static_cast<int>(x.size(1));
  CHECK(N > 0) << "gated_rms_norm_fused: hidden_size must be > 0 (got ", N, ")";
  if (x.size(0) == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  switch (x.scalar_type()) {
    case torch::kBFloat16:
      launch_gated_rms_norm<__nv_bfloat16>(
          x, weight, z, output, N, eps, stream);
      break;
    case torch::kHalf:
      launch_gated_rms_norm<__half>(x, weight, z, output, N, eps, stream);
      break;
    case torch::kFloat32:
      launch_gated_rms_norm<float>(x, weight, z, output, N, eps, stream);
      break;
    default:
      LOG(FATAL) << "gated_rms_norm_fused: unsupported dtype "
                 << x.scalar_type();
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, int32_t kRowsPerBlock>
__global__ void __launch_bounds__(kRowsPerBlock * 32, 1)
    gated_rms_norm_h128_3d_kernel(const T* __restrict__ x,
                                  const T* __restrict__ w,
                                  const T* __restrict__ z,
                                  T* __restrict__ y,
                                  int64_t x_stride_tok,
                                  int64_t x_stride_head,
                                  int64_t z_stride_tok,
                                  int64_t z_stride_head,
                                  int64_t y_stride_tok,
                                  int64_t y_stride_head,
                                  int32_t heads,
                                  int32_t rows,
                                  float eps) {
  constexpr int32_t kLanesPerRow = 32;
  constexpr int32_t kValuesPerLane = 4;
  static_assert(kLanesPerRow * kValuesPerLane == 128);

  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kLanesPerRow;
  const int32_t row_in_block = static_cast<int32_t>(threadIdx.x) / kLanesPerRow;
  const int32_t row =
      static_cast<int32_t>(blockIdx.x) * kRowsPerBlock + row_in_block;
  if (row >= rows) {
    return;
  }
  const int32_t tok = row / heads;
  const int32_t head = row - tok * heads;

  const T* __restrict__ x_row = x + static_cast<int64_t>(tok) * x_stride_tok +
                                static_cast<int64_t>(head) * x_stride_head;
  const T* __restrict__ z_row = z + static_cast<int64_t>(tok) * z_stride_tok +
                                static_cast<int64_t>(head) * z_stride_head;
  T* __restrict__ y_row = y + static_cast<int64_t>(tok) * y_stride_tok +
                          static_cast<int64_t>(head) * y_stride_head;

  const int32_t column_base = lane * kValuesPerLane;
  float x_values[kValuesPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (int32_t index = 0; index < kValuesPerLane; ++index) {
    const int32_t column = column_base + index;
    x_values[index] = to_f32<T>(x_row[column]);
    local_sum += x_values[index] * x_values[index];
  }

#pragma unroll
  for (int32_t offset = kLanesPerRow / 2; offset > 0; offset >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset, kLanesPerRow);
  }
  const float inv_rms = rsqrtf(local_sum * (1.0f / 128.0f) + eps);

#pragma unroll
  for (int32_t index = 0; index < kValuesPerLane; ++index) {
    const int32_t column = column_base + index;
    const float z_value = to_f32<T>(z_row[column]);
    const float gated = z_value * fast_sigmoid_f32(z_value);
    y_row[column] =
        from_f32<T>(x_values[index] * inv_rms * to_f32<T>(w[column]) * gated);
  }
}

template <typename T>
void launch_gated_rms_norm_h128_3d(const torch::Tensor& x,
                                   const torch::Tensor& weight,
                                   const torch::Tensor& z,
                                   torch::Tensor& output,
                                   double eps,
                                   cudaStream_t stream) {
  const int32_t tokens = static_cast<int32_t>(x.size(0));
  const int32_t heads = static_cast<int32_t>(x.size(1));
  const int32_t rows = tokens * heads;
  if (rows <= 0) {
    return;
  }
  if (rows > 128) {
    constexpr int32_t kRowsPerBlock = 8;
    const int32_t blocks = (rows + kRowsPerBlock - 1) / kRowsPerBlock;
    gated_rms_norm_h128_3d_kernel<T, kRowsPerBlock>
        <<<blocks, kRowsPerBlock * 32, 0, stream>>>(
            reinterpret_cast<const T*>(x.data_ptr()),
            reinterpret_cast<const T*>(weight.data_ptr()),
            reinterpret_cast<const T*>(z.data_ptr()),
            reinterpret_cast<T*>(output.data_ptr()),
            x.stride(0),
            x.stride(1),
            z.stride(0),
            z.stride(1),
            output.stride(0),
            output.stride(1),
            heads,
            rows,
            static_cast<float>(eps));
  } else {
    constexpr int32_t kRowsPerBlock = 1;
    gated_rms_norm_h128_3d_kernel<T, kRowsPerBlock>
        <<<rows, kRowsPerBlock * 32, 0, stream>>>(
            reinterpret_cast<const T*>(x.data_ptr()),
            reinterpret_cast<const T*>(weight.data_ptr()),
            reinterpret_cast<const T*>(z.data_ptr()),
            reinterpret_cast<T*>(output.data_ptr()),
            x.stride(0),
            x.stride(1),
            z.stride(0),
            z.stride(1),
            output.stride(0),
            output.stride(1),
            heads,
            rows,
            static_cast<float>(eps));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gated_rms_norm_h128_3d_fused(const torch::Tensor& x,
                                  const torch::Tensor& weight,
                                  const torch::Tensor& z,
                                  torch::Tensor output,
                                  double eps) {
  TORCH_CHECK(x.device().is_privateuseone(),
              "gated_rms_norm_h128_3d_fused: x must be a MUSA tensor, got ",
              x.device());
  TORCH_CHECK(weight.device() == x.device() && z.device() == x.device() &&
                  output.device() == x.device(),
              "gated_rms_norm_h128_3d_fused: x, weight, z, and output must be "
              "on the same MUSA device (got x=",
              x.device(),
              ", weight=",
              weight.device(),
              ", z=",
              z.device(),
              ", output=",
              output.device(),
              ")");
  CHECK(x.dim() == 3 && z.dim() == 3 && output.dim() == 3)
      << "gated_rms_norm_h128_3d_fused: expects 3D [tokens, heads, 128]";
  CHECK(x.sizes() == z.sizes() && x.sizes() == output.sizes())
      << "gated_rms_norm_h128_3d_fused: shape mismatch";
  CHECK(x.size(2) == 128 && weight.dim() == 1 && weight.size(0) == 128)
      << "gated_rms_norm_h128_3d_fused: head_dim must be 128";
  CHECK(x.stride(2) == 1 && z.stride(2) == 1 && output.stride(2) == 1 &&
        weight.stride(0) == 1)
      << "gated_rms_norm_h128_3d_fused: last dim must be contiguous";
  if (x.numel() == 0) {
    return;
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  switch (x.scalar_type()) {
    case torch::kBFloat16:
      launch_gated_rms_norm_h128_3d<__nv_bfloat16>(
          x, weight, z, output, eps, stream);
      break;
    case torch::kHalf:
      launch_gated_rms_norm_h128_3d<__half>(x, weight, z, output, eps, stream);
      break;
    case torch::kFloat32:
      launch_gated_rms_norm_h128_3d<float>(x, weight, z, output, eps, stream);
      break;
    default:
      LOG(FATAL) << "gated_rms_norm_h128_3d_fused: unsupported dtype "
                 << x.scalar_type();
  }
}

template <typename T>
__global__ void __launch_bounds__(256, 1)
    conv1d_decode_kernel(const T* __restrict__ x,
                         const T* __restrict__ weight,
                         const T* __restrict__ bias,
                         T* __restrict__ conv_state,
                         const int32_t* __restrict__ cache_indices,
                         T* __restrict__ out,
                         int64_t x_stride_token,
                         int64_t x_stride_dim,
                         int64_t w_stride_dim,
                         int64_t w_stride_width,
                         int64_t state_stride_seq,
                         int64_t state_stride_dim,
                         int64_t state_stride_token,
                         int64_t out_stride_token,
                         int64_t out_stride_dim,
                         int batch,
                         int dim,
                         int num_cache_lines,
                         int pad_slot_id,
                         int width,
                         bool has_bias,
                         bool silu_activation) {
  const int batch_idx = blockIdx.y;
  const int feat = blockIdx.x * blockDim.x + threadIdx.x;
  if (batch_idx >= batch || feat >= dim) {
    return;
  }
  const int32_t cache_idx = cache_indices[batch_idx];
  const int64_t out_base = static_cast<int64_t>(batch_idx) * out_stride_token +
                           static_cast<int64_t>(feat) * out_stride_dim;
  if (cache_idx == pad_slot_id || cache_idx < 0 ||
      cache_idx >= num_cache_lines) {
    out[out_base] = from_f32<T>(0.f);
    return;
  }

  const int64_t x_base = static_cast<int64_t>(batch_idx) * x_stride_token +
                         static_cast<int64_t>(feat) * x_stride_dim;
  const int64_t state_base =
      static_cast<int64_t>(cache_idx) * state_stride_seq +
      static_cast<int64_t>(feat) * state_stride_dim;
  const int64_t w_base = static_cast<int64_t>(feat) * w_stride_dim;
  const int state_len = width - 1;

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  if (state_len >= 1) {
    s0 = to_f32<T>(conv_state[state_base + 0 * state_stride_token]);
  }
  if (state_len >= 2) {
    s1 = to_f32<T>(conv_state[state_base + 1 * state_stride_token]);
  }
  if (state_len >= 3) {
    s2 = to_f32<T>(conv_state[state_base + 2 * state_stride_token]);
  }
  if (state_len >= 4) {
    s3 = to_f32<T>(conv_state[state_base + 3 * state_stride_token]);
  }
  const float x_cur = to_f32<T>(x[x_base]);

  float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
  w0 = to_f32<T>(weight[w_base + 0 * w_stride_width]);
  if (width >= 2) {
    w1 = to_f32<T>(weight[w_base + 1 * w_stride_width]);
  }
  if (width >= 3) {
    w2 = to_f32<T>(weight[w_base + 2 * w_stride_width]);
  }
  if (width >= 4) {
    w3 = to_f32<T>(weight[w_base + 3 * w_stride_width]);
  }
  if (width >= 5) {
    w4 = to_f32<T>(weight[w_base + 4 * w_stride_width]);
  }

  float acc = has_bias ? to_f32<T>(bias[feat]) : 0.0f;
  if (width == 2) {
    acc += s0 * w0 + x_cur * w1;
  } else if (width == 3) {
    acc += s0 * w0 + s1 * w1 + x_cur * w2;
  } else if (width == 4) {
    acc += s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3;
  } else {
    acc += s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + x_cur * w4;
  }
  if (silu_activation) {
    acc = silu_f32(acc);
  }
  out[out_base] = from_f32<T>(acc);

  if (state_len >= 1) {
    if (state_len >= 2) {
      conv_state[state_base + 0 * state_stride_token] = from_f32<T>(s1);
    } else {
      conv_state[state_base + 0 * state_stride_token] = from_f32<T>(x_cur);
    }
  }
  if (state_len >= 2) {
    if (state_len >= 3) {
      conv_state[state_base + 1 * state_stride_token] = from_f32<T>(s2);
    } else {
      conv_state[state_base + 1 * state_stride_token] = from_f32<T>(x_cur);
    }
  }
  if (state_len >= 3) {
    if (state_len >= 4) {
      conv_state[state_base + 2 * state_stride_token] = from_f32<T>(s3);
    } else {
      conv_state[state_base + 2 * state_stride_token] = from_f32<T>(x_cur);
    }
  }
  if (state_len >= 4) {
    conv_state[state_base + 3 * state_stride_token] = from_f32<T>(x_cur);
  }
}

template <typename T>
void launch_conv1d_decode(const torch::Tensor& x,
                          const torch::Tensor& weight,
                          const torch::Tensor* bias_or_null,
                          torch::Tensor& conv_state,
                          const torch::Tensor& cache_indices,
                          torch::Tensor& out,
                          int batch,
                          int dim,
                          int num_cache_lines,
                          int pad_slot_id,
                          int width,
                          bool silu_activation,
                          cudaStream_t stream) {
  const int threads = (dim >= 256) ? 256 : ((dim + 31) / 32) * 32;
  const int blocks_x = (dim + threads - 1) / threads;
  dim3 grid(blocks_x, batch);
  dim3 block(threads);
  conv1d_decode_kernel<T><<<grid, block, 0, stream>>>(
      reinterpret_cast<const T*>(x.data_ptr()),
      reinterpret_cast<const T*>(weight.data_ptr()),
      bias_or_null ? reinterpret_cast<const T*>(bias_or_null->data_ptr())
                   : nullptr,
      reinterpret_cast<T*>(conv_state.data_ptr()),
      cache_indices.data_ptr<int32_t>(),
      reinterpret_cast<T*>(out.data_ptr()),
      x.stride(0),
      x.stride(1),
      weight.stride(0),
      weight.stride(1),
      conv_state.stride(0),
      conv_state.stride(1),
      conv_state.stride(2),
      out.stride(0),
      out.stride(1),
      batch,
      dim,
      num_cache_lines,
      pad_slot_id,
      width,
      bias_or_null != nullptr,
      silu_activation);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void causal_conv1d_decode_fused(const torch::Tensor& x,
                                const torch::Tensor& weight,
                                const std::optional<torch::Tensor>& bias,
                                torch::Tensor conv_state,
                                const torch::Tensor& cache_indices,
                                torch::Tensor output_buf,
                                int pad_slot_id,
                                bool silu_activation) {
  CHECK(x.dim() == 2) << "causal_conv1d_decode_fused: x must be 2D";
  CHECK(weight.dim() == 2)
      << "causal_conv1d_decode_fused: weight must be 2D [dim, width]";
  CHECK(conv_state.dim() == 3)
      << "causal_conv1d_decode_fused: conv_state must be 3D";
  CHECK(cache_indices.dim() == 1)
      << "causal_conv1d_decode_fused: cache_indices must be 1D";
  CHECK(cache_indices.scalar_type() == torch::kInt32)
      << "causal_conv1d_decode_fused: cache_indices must be int32";
  CHECK(output_buf.dim() == 2)
      << "causal_conv1d_decode_fused: output_buf must be 2D";
  CHECK(x.scalar_type() == output_buf.scalar_type())
      << "causal_conv1d_decode_fused: output_buf dtype must match x";
  CHECK(x.scalar_type() == conv_state.scalar_type())
      << "causal_conv1d_decode_fused: conv_state dtype must match x";
  CHECK(x.scalar_type() == weight.scalar_type())
      << "causal_conv1d_decode_fused: weight dtype must match x";

  const int batch = static_cast<int>(x.size(0));
  const int dim = static_cast<int>(x.size(1));
  const int width = static_cast<int>(weight.size(1));
  const int num_cache_lines = static_cast<int>(conv_state.size(0));
  CHECK(width >= 2 && width <= 5)
      << "causal_conv1d_decode_fused: width must be in [2,5], got " << width;
  CHECK(weight.size(0) == dim)
      << "causal_conv1d_decode_fused: weight dim mismatch";
  CHECK(conv_state.size(1) == dim)
      << "causal_conv1d_decode_fused: conv_state dim mismatch";
  CHECK(conv_state.size(2) == width - 1)
      << "causal_conv1d_decode_fused: conv_state.state_len must be "
         "width - 1";
  CHECK(cache_indices.size(0) == batch)
      << "causal_conv1d_decode_fused: cache_indices length must match "
         "batch (=x.size(0))";
  CHECK(output_buf.size(0) == batch && output_buf.size(1) == dim)
      << "causal_conv1d_decode_fused: output_buf shape mismatch";
  CHECK(output_buf.stride(1) == 1)
      << "causal_conv1d_decode_fused: output_buf last dim must be "
         "contiguous (stride==1)";

  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const torch::Tensor* bias_ptr = nullptr;
  if (bias.has_value() && bias.value().defined()) {
    bias_ptr = &bias.value();
    CHECK(bias_ptr->scalar_type() == x.scalar_type())
        << "causal_conv1d_decode_fused: bias dtype must match x";
    CHECK(bias_ptr->numel() == dim)
        << "causal_conv1d_decode_fused: bias must have shape [dim]";
  }
  if (batch == 0 || dim == 0) {
    return;
  }

  switch (x.scalar_type()) {
    case torch::kBFloat16:
      launch_conv1d_decode<__nv_bfloat16>(x,
                                          weight,
                                          bias_ptr,
                                          conv_state,
                                          cache_indices,
                                          output_buf,
                                          batch,
                                          dim,
                                          num_cache_lines,
                                          pad_slot_id,
                                          width,
                                          silu_activation,
                                          stream);
      break;
    case torch::kHalf:
      launch_conv1d_decode<__half>(x,
                                   weight,
                                   bias_ptr,
                                   conv_state,
                                   cache_indices,
                                   output_buf,
                                   batch,
                                   dim,
                                   num_cache_lines,
                                   pad_slot_id,
                                   width,
                                   silu_activation,
                                   stream);
      break;
    case torch::kFloat32:
      launch_conv1d_decode<float>(x,
                                  weight,
                                  bias_ptr,
                                  conv_state,
                                  cache_indices,
                                  output_buf,
                                  batch,
                                  dim,
                                  num_cache_lines,
                                  pad_slot_id,
                                  width,
                                  silu_activation,
                                  stream);
      break;
    default:
      LOG(FATAL) << "causal_conv1d_decode_fused: unsupported dtype "
                 << x.scalar_type();
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int next_power_of_two(int n) {
  CHECK(n > 0);
  int p = 1;
  while (p < n) {
    p <<= 1;
  }
  return p;
}

constexpr int kFusedGdnDecodeMaxKV = 256;

template <typename scalar_t>
__global__ void fused_gdn_decode_kernel(
    const scalar_t* __restrict__ mixed_qkv,
    int64_t mixed_qkv_row_stride,
    float* __restrict__ state,
    const float* __restrict__ A_log_f32,
    const scalar_t* __restrict__ a,
    const float* __restrict__ dt_bias_f32,
    const scalar_t* __restrict__ b,
    const int32_t* __restrict__ state_indices,
    scalar_t* __restrict__ output,
    int64_t num_state_slots,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim,
    int64_t qk_cols,
    int64_t v_cols,
    float scale,
    float softplus_beta,
    float softplus_threshold) {
  const int batch = blockIdx.x;
  const int hv = blockIdx.y;
  const int tid = threadIdx.x;
  const int block_threads = blockDim.x;

  const int64_t slot = static_cast<int64_t>(state_indices[batch]);
  const int K = static_cast<int>(head_k_dim);
  const int V = static_cast<int>(head_v_dim);
  if (slot < 0) {
    for (int v = tid; v < V; v += block_threads) {
      const int64_t out_off =
          (static_cast<int64_t>(batch) * num_v_heads + hv) * head_v_dim +
          static_cast<int64_t>(v);
      output[out_off] = static_cast<scalar_t>(0);
    }
    return;
  }

  if (slot >= num_state_slots) {
    musa_device_trap();
    return;
  }

  const int group = static_cast<int>(num_v_heads / num_k_heads);
  const int hk = hv / group;

  __shared__ float q_sh[kFusedGdnDecodeMaxKV];
  __shared__ float k_sh[kFusedGdnDecodeMaxKV];
  __shared__ float v_sh[kFusedGdnDecodeMaxKV];
  __shared__ float reduce_buf[kFusedGdnDecodeMaxKV];
  __shared__ float g_exp_sh;
  __shared__ float beta_sh;

  const scalar_t* qkv_row =
      mixed_qkv + static_cast<int64_t>(batch) * mixed_qkv_row_stride;
  const int64_t q_base = static_cast<int64_t>(hk) * K;
  const int64_t k_base = qk_cols + static_cast<int64_t>(hk) * K;
  const int64_t v_base = 2 * qk_cols + static_cast<int64_t>(hv) * V;

  for (int k = tid; k < K; k += block_threads) {
    q_sh[k] = static_cast<float>(qkv_row[q_base + k]);
    k_sh[k] = static_cast<float>(qkv_row[k_base + k]);
  }
  for (int v = tid; v < V; v += block_threads) {
    v_sh[v] = static_cast<float>(qkv_row[v_base + v]);
  }
  __syncthreads();

  float local_q2 = 0.f;
  float local_k2 = 0.f;
  for (int k = tid; k < K; k += block_threads) {
    local_q2 += q_sh[k] * q_sh[k];
    local_k2 += k_sh[k] * k_sh[k];
  }
  reduce_buf[tid] = local_q2;
  __syncthreads();
  for (int s = block_threads >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      reduce_buf[tid] += reduce_buf[tid + s];
    }
    __syncthreads();
  }
  const float q_norm_inv = rsqrtf(reduce_buf[0] + 1e-6f);
  __syncthreads();
  reduce_buf[tid] = local_k2;
  __syncthreads();
  for (int s = block_threads >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      reduce_buf[tid] += reduce_buf[tid + s];
    }
    __syncthreads();
  }
  const float k_norm_inv = rsqrtf(reduce_buf[0] + 1e-6f);
  __syncthreads();

  for (int k = tid; k < K; k += block_threads) {
    q_sh[k] = q_sh[k] * q_norm_inv * scale;
    k_sh[k] = k_sh[k] * k_norm_inv;
  }

  if (tid == 0) {
    const float a_val =
        static_cast<float>(a[static_cast<int64_t>(batch) * num_v_heads + hv]);
    const float b_val =
        static_cast<float>(b[static_cast<int64_t>(batch) * num_v_heads + hv]);
    const float pre = a_val + dt_bias_f32[hv];
    const float bx = softplus_beta * pre;
    const float sp =
        (bx > softplus_threshold) ? pre : (log1pf(expf(bx)) / softplus_beta);
    const float g = -expf(A_log_f32[hv]) * sp;
    g_exp_sh = expf(g);
    beta_sh = 1.f / (1.f + expf(-b_val));
  }
  __syncthreads();

  const float g_exp = g_exp_sh;
  const float beta_val = beta_sh;

  if (tid < V) {
    const int64_t state_base =
        ((slot * num_v_heads + hv) * static_cast<int64_t>(V) +
         static_cast<int64_t>(tid)) *
        static_cast<int64_t>(K);

    float kv = 0.f;
    for (int k = 0; k < K; ++k) {
      const float s = g_exp * state[state_base + static_cast<int64_t>(k)];
      kv += s * k_sh[k];
    }

    const float delta = (v_sh[tid] - kv) * beta_val;
    // Project the updated state, preserving the recurrence's FP32 ordering.
    float o_v = 0.f;
    for (int k = 0; k < K; ++k) {
      const int64_t off = state_base + static_cast<int64_t>(k);
      const float decayed = g_exp * state[off];
      const float updated = decayed + k_sh[k] * delta;
      state[off] = updated;
      o_v += updated * q_sh[k];
    }

    const int64_t out_off =
        (static_cast<int64_t>(batch) * num_v_heads + hv) * V +
        static_cast<int64_t>(tid);
    output[out_off] = static_cast<scalar_t>(o_v);
  }
}

constexpr int32_t kFusedGdnH128Threads = 128;
constexpr int32_t kFusedGdnH128LanesPerWarp = 32;
constexpr int32_t kFusedGdnH128ValuesPerLane = 4;
constexpr int32_t kFusedGdnH128RowsPerBlock = 8;
constexpr int32_t kFusedGdnH128BlocksPerState = 16;
static_assert(kFusedGdnH128LanesPerWarp * kFusedGdnH128ValuesPerLane == 128);
static_assert(kFusedGdnH128RowsPerBlock * kFusedGdnH128BlocksPerState == 128);

struct GdnTensorStrides {
  int64_t batch;
  int64_t token;
  int64_t head;
  int64_t element;
};

GdnTensorStrides gdn_tensor_strides(const torch::Tensor& tensor) {
  return {
      tensor.stride(0), tensor.stride(1), tensor.stride(2), tensor.stride(3)};
}

template <typename scalar_t>
__global__ void __launch_bounds__(kFusedGdnH128Threads, 1)
    fused_gdn_h128_tiled_kernel(const scalar_t* __restrict__ query,
                                const scalar_t* __restrict__ key,
                                const scalar_t* __restrict__ value,
                                GdnTensorStrides query_strides,
                                GdnTensorStrides key_strides,
                                GdnTensorStrides value_strides,
                                float* __restrict__ state,
                                const float* __restrict__ a_log_f32,
                                const scalar_t* __restrict__ a,
                                const float* __restrict__ dt_bias_f32,
                                const scalar_t* __restrict__ b,
                                const int32_t* __restrict__ state_indices,
                                const int64_t* __restrict__ checkpoint_indices,
                                const int64_t* __restrict__ accepted_tokens,
                                scalar_t* __restrict__ output,
                                int64_t num_state_slots,
                                int64_t state_value_stride,
                                int64_t state_key_stride,
                                int64_t num_k_heads,
                                int64_t num_v_heads,
                                int64_t seq_len,
                                float scale,
                                float softplus_beta,
                                float softplus_threshold) {
  constexpr uint32_t kFullWarpMask = 0xffffffffu;
  constexpr int32_t kHeadDim = 128;
  constexpr int32_t kWarpsPerBlock =
      kFusedGdnH128Threads / kFusedGdnH128LanesPerWarp;
  constexpr int32_t kRowsPerWarp = kFusedGdnH128RowsPerBlock / kWarpsPerBlock;
  extern __shared__ float checkpoint_tile[];

  const int32_t batch = static_cast<int32_t>(blockIdx.x);
  const int32_t hv = static_cast<int32_t>(blockIdx.y);
  const int32_t v_block = static_cast<int32_t>(blockIdx.z);
  const int32_t lane =
      static_cast<int32_t>(threadIdx.x) % kFusedGdnH128LanesPerWarp;
  const int32_t warp =
      static_cast<int32_t>(threadIdx.x) / kFusedGdnH128LanesPerWarp;
  const int32_t v_block_start = v_block * kFusedGdnH128RowsPerBlock;

  int64_t slot = state_indices == nullptr ? batch : state_indices[batch];
  if (checkpoint_indices != nullptr) {
    const int64_t accepted = accepted_tokens[batch];
    if (accepted < 1 || accepted > seq_len) {
      musa_device_trap();
      return;
    }
    slot = checkpoint_indices[batch * seq_len + accepted - 1];
    for (int64_t token = 0; token < seq_len; ++token) {
      const int64_t checkpoint = checkpoint_indices[batch * seq_len + token];
      if (checkpoint < 0 || checkpoint >= num_state_slots) {
        musa_device_trap();
        return;
      }
    }
  }
  if (slot < 0) {
    for (int64_t token = 0; token < seq_len; ++token) {
      for (int32_t row = 0; row < kRowsPerWarp; ++row) {
        const int32_t v = v_block_start + warp + row * kWarpsPerBlock;
        const int64_t out_offset =
            ((static_cast<int64_t>(batch) * seq_len + token) * num_v_heads +
             hv) *
                kHeadDim +
            v;
        if (lane == 0) {
          output[out_offset] = static_cast<scalar_t>(0);
        }
      }
    }
    return;
  }

  // Negative slots are graph padding. Other invalid slots must fail before
  // accessing state; CUDA_KERNEL_ASSERT is disabled by Torch-MUSA.
  if (slot >= num_state_slots) {
    musa_device_trap();
    return;
  }

  const int32_t head_group_size =
      static_cast<int32_t>(num_v_heads / num_k_heads);
  const int32_t hk = hv / head_group_size;
  const int64_t state_head = (slot * num_v_heads + hv) * kHeadDim * kHeadDim;
  const float a_log_exp = lane == 0 ? expf(a_log_f32[hv]) : 0.0f;
  float state_values[kRowsPerWarp][kFusedGdnH128ValuesPerLane];
#pragma unroll
  for (int32_t row = 0; row < kRowsPerWarp; ++row) {
    const int32_t v = v_block_start + warp + row * kWarpsPerBlock;
#pragma unroll
    for (int32_t index = 0; index < kFusedGdnH128ValuesPerLane; ++index) {
      const int32_t k = lane + index * kFusedGdnH128LanesPerWarp;
      state_values[row][index] =
          state[state_head + v * state_value_stride + k * state_key_stride];
    }
  }

  // Decode and verification execute the same runtime loop and FP32
  // recurrence. Checkpoint writes do not change the state retained for the
  // next token.
  for (int64_t token = 0; token < seq_len; ++token) {
    const int64_t query_base = batch * query_strides.batch +
                               token * query_strides.token +
                               hk * query_strides.head;
    const int64_t key_base = batch * key_strides.batch +
                             token * key_strides.token + hk * key_strides.head;
    const int64_t value_base = batch * value_strides.batch +
                               token * value_strides.token +
                               hv * value_strides.head;
    float query_values[kFusedGdnH128ValuesPerLane];
    float key_values[kFusedGdnH128ValuesPerLane];
    float query_sum = 0.0f;
    float key_sum = 0.0f;
#pragma unroll
    for (int32_t index = 0; index < kFusedGdnH128ValuesPerLane; ++index) {
      const int32_t k = lane + index * kFusedGdnH128LanesPerWarp;
      query_values[index] =
          static_cast<float>(query[query_base + k * query_strides.element]);
      key_values[index] =
          static_cast<float>(key[key_base + k * key_strides.element]);
      query_sum += query_values[index] * query_values[index];
      key_sum += key_values[index] * key_values[index];
    }
#pragma unroll
    for (int32_t offset = kFusedGdnH128LanesPerWarp / 2; offset > 0;
         offset >>= 1) {
      query_sum += __shfl_xor_sync(
          kFullWarpMask, query_sum, offset, kFusedGdnH128LanesPerWarp);
      key_sum += __shfl_xor_sync(
          kFullWarpMask, key_sum, offset, kFusedGdnH128LanesPerWarp);
    }
    const float query_norm = rsqrtf(query_sum + 1e-6f) * scale;
    const float key_norm = rsqrtf(key_sum + 1e-6f);
#pragma unroll
    for (int32_t index = 0; index < kFusedGdnH128ValuesPerLane; ++index) {
      query_values[index] *= query_norm;
      key_values[index] *= key_norm;
    }

    float alpha = 0.0f;
    float beta = 0.0f;
    if (lane == 0) {
      const int64_t gate_offset = (batch * seq_len + token) * num_v_heads + hv;
      const float pre = static_cast<float>(a[gate_offset]) + dt_bias_f32[hv];
      const float scaled_pre = softplus_beta * pre;
      const float softplus = scaled_pre > softplus_threshold
                                 ? pre
                                 : log1pf(expf(scaled_pre)) / softplus_beta;
      alpha = expf(-a_log_exp * softplus);
      beta = 1.0f / (1.0f + expf(-static_cast<float>(b[gate_offset])));
    }
    alpha = __shfl_sync(kFullWarpMask, alpha, 0, kFusedGdnH128LanesPerWarp);
    beta = __shfl_sync(kFullWarpMask, beta, 0, kFusedGdnH128LanesPerWarp);
#pragma unroll
    for (int32_t row = 0; row < kRowsPerWarp; ++row) {
      const int32_t v = v_block_start + warp + row * kWarpsPerBlock;
      float state_key_sum = 0.0f;
#pragma unroll
      for (int32_t index = 0; index < kFusedGdnH128ValuesPerLane; ++index) {
        state_values[row][index] *= alpha;
        state_key_sum += state_values[row][index] * key_values[index];
      }
#pragma unroll
      for (int32_t offset = kFusedGdnH128LanesPerWarp / 2; offset > 0;
           offset >>= 1) {
        state_key_sum += __shfl_xor_sync(
            kFullWarpMask, state_key_sum, offset, kFusedGdnH128LanesPerWarp);
      }
      float v_value = lane == 0
                          ? static_cast<float>(
                                value[value_base + v * value_strides.element])
                          : 0.0f;
      v_value =
          __shfl_sync(kFullWarpMask, v_value, 0, kFusedGdnH128LanesPerWarp);
      const float delta = (v_value - state_key_sum) * beta;
      float state_query_sum = 0.0f;
#pragma unroll
      for (int32_t index = 0; index < kFusedGdnH128ValuesPerLane; ++index) {
        state_values[row][index] += key_values[index] * delta;
        state_query_sum += state_values[row][index] * query_values[index];
      }
#pragma unroll
      for (int32_t offset = kFusedGdnH128LanesPerWarp / 2; offset > 0;
           offset >>= 1) {
        state_query_sum += __shfl_xor_sync(
            kFullWarpMask, state_query_sum, offset, kFusedGdnH128LanesPerWarp);
      }
      const int64_t output_offset =
          ((batch * seq_len + token) * num_v_heads + hv) * kHeadDim + v;
      if (lane == 0) {
        output[output_offset] = static_cast<scalar_t>(state_query_sum);
      }
      if (checkpoint_indices != nullptr) {
        const int64_t checkpoint = checkpoint_indices[batch * seq_len + token];
        const int64_t checkpoint_head =
            (checkpoint * num_v_heads + hv) * kHeadDim * kHeadDim;
#pragma unroll
        for (int32_t index = 0; index < kFusedGdnH128ValuesPerLane; ++index) {
          const int32_t k = lane + index * kFusedGdnH128LanesPerWarp;
          if (state_key_stride == 1) {
            state[checkpoint_head + v * state_value_stride + k] =
                state_values[row][index];
          } else {
            checkpoint_tile[(v - v_block_start) * kHeadDim + k] =
                state_values[row][index];
          }
        }
      }
    }
    if (checkpoint_indices != nullptr && state_key_stride != 1) {
      // Transpose this block's FP32 tile in shared memory for coalesced KV
      // cache writes, without a global checkpoint tensor or layout copy.
      __syncthreads();
      const int64_t checkpoint_head =
          (checkpoint_indices[batch * seq_len + token] * num_v_heads + hv) *
          kHeadDim * kHeadDim;
      for (int32_t index = static_cast<int32_t>(threadIdx.x);
           index < kFusedGdnH128RowsPerBlock * kHeadDim;
           index += kFusedGdnH128Threads) {
        const int32_t v = index % kFusedGdnH128RowsPerBlock;
        const int32_t k = index / kFusedGdnH128RowsPerBlock;
        state[checkpoint_head + (v_block_start + v) * state_value_stride +
              k * state_key_stride] = checkpoint_tile[v * kHeadDim + k];
      }
      __syncthreads();
    }
  }
  if (checkpoint_indices == nullptr) {
#pragma unroll
    for (int32_t row = 0; row < kRowsPerWarp; ++row) {
      const int32_t v = v_block_start + warp + row * kWarpsPerBlock;
#pragma unroll
      for (int32_t index = 0; index < kFusedGdnH128ValuesPerLane; ++index) {
        const int32_t k = lane + index * kFusedGdnH128LanesPerWarp;
        state[state_head + v * state_value_stride + k * state_key_stride] =
            state_values[row][index];
      }
    }
  }
}

template <typename scalar_t>
void launch_fused_gdn_h128_tiled(const torch::Tensor& mixed_qkv,
                                 torch::Tensor& state,
                                 const torch::Tensor& a_log_f32,
                                 const torch::Tensor& a,
                                 const torch::Tensor& dt_bias_f32,
                                 const torch::Tensor& b,
                                 const torch::Tensor& state_indices_i32,
                                 torch::Tensor& output,
                                 int64_t num_k_heads,
                                 int64_t num_v_heads,
                                 int64_t qk_cols,
                                 int64_t batch_size,
                                 float scale,
                                 float softplus_beta,
                                 float softplus_threshold,
                                 cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(batch_size),
                  static_cast<unsigned int>(num_v_heads),
                  kFusedGdnH128BlocksPerState);
  const scalar_t* mixed = mixed_qkv.data_ptr<scalar_t>();
  const GdnTensorStrides strides{mixed_qkv.stride(0), 0, 128, 1};
  fused_gdn_h128_tiled_kernel<scalar_t>
      <<<grid, kFusedGdnH128Threads, 0, stream>>>(
          mixed,
          mixed + qk_cols,
          mixed + 2 * qk_cols,
          strides,
          strides,
          strides,
          state.data_ptr<float>(),
          a_log_f32.data_ptr<float>(),
          a.data_ptr<scalar_t>(),
          dt_bias_f32.data_ptr<float>(),
          b.data_ptr<scalar_t>(),
          state_indices_i32.data_ptr<int32_t>(),
          /*checkpoint_indices=*/nullptr,
          /*accepted_tokens=*/nullptr,
          output.data_ptr<scalar_t>(),
          state.size(0),
          state.stride(2),
          state.stride(3),
          num_k_heads,
          num_v_heads,
          /*seq_len=*/1,
          scale,
          softplus_beta,
          softplus_threshold);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void launch(const torch::Tensor& mixed_qkv,
            torch::Tensor& state,
            const torch::Tensor& A_log_f32,
            const torch::Tensor& a,
            const torch::Tensor& dt_bias_f32,
            const torch::Tensor& b,
            const torch::Tensor& state_indices_i32,
            torch::Tensor& output,
            int64_t num_k_heads,
            int64_t num_v_heads,
            int64_t head_k_dim,
            int64_t head_v_dim,
            int64_t qk_cols,
            int64_t v_cols,
            int64_t batch_size,
            float scale,
            float softplus_beta,
            float softplus_threshold,
            cudaStream_t stream) {
  if (head_k_dim == 128 && head_v_dim == 128) {
    launch_fused_gdn_h128_tiled<scalar_t>(mixed_qkv,
                                          state,
                                          A_log_f32,
                                          a,
                                          dt_bias_f32,
                                          b,
                                          state_indices_i32,
                                          output,
                                          num_k_heads,
                                          num_v_heads,
                                          qk_cols,
                                          batch_size,
                                          scale,
                                          softplus_beta,
                                          softplus_threshold,
                                          stream);
    return;
  }
  const int work_threads =
      static_cast<int>(head_v_dim < head_k_dim ? head_k_dim : head_v_dim);
  const int block_threads = next_power_of_two(work_threads);
  CHECK(block_threads <= kFusedGdnDecodeMaxKV)
      << "fused GDN decode block size " << block_threads
      << " exceeds kFusedGdnDecodeMaxKV " << kFusedGdnDecodeMaxKV;
  const dim3 grid(static_cast<unsigned int>(batch_size),
                  static_cast<unsigned int>(num_v_heads),
                  1);
  fused_gdn_decode_kernel<scalar_t><<<grid, block_threads, 0, stream>>>(
      mixed_qkv.data_ptr<scalar_t>(),
      mixed_qkv.stride(0),
      state.data_ptr<float>(),
      A_log_f32.data_ptr<float>(),
      a.data_ptr<scalar_t>(),
      dt_bias_f32.data_ptr<float>(),
      b.data_ptr<scalar_t>(),
      state_indices_i32.data_ptr<int32_t>(),
      output.data_ptr<scalar_t>(),
      state.size(0),
      num_k_heads,
      num_v_heads,
      head_k_dim,
      head_v_dim,
      qk_cols,
      v_cols,
      scale,
      softplus_beta,
      softplus_threshold);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::string get_mate_gdn_mtp_checkpoint_uri(int64_t num_q_heads,
                                            int64_t num_v_heads,
                                            torch::ScalarType dtype,
                                            int64_t seq_len) {
  CHECK_GT(seq_len, 0);
  CHECK(dtype == torch::kBFloat16 || dtype == torch::kFloat16);
  const char* suffix = dtype == torch::kBFloat16 ? "bf16" : "f16";
  std::ostringstream uri;
  uri << "mate_gdn_mtp_checkpoint_hq" << num_q_heads << "_hv" << num_v_heads
      << "_" << suffix << "_t" << seq_len;
  return uri.str();
}

// Optional "_b2" / "_b4" artifacts carry tile configs tuned for verify
// batches of 2-3 and >= 4 sequences; the base artifact covers the rest.
std::string select_mate_gdn_mtp_checkpoint_uri(int64_t num_q_heads,
                                               int64_t num_v_heads,
                                               torch::ScalarType dtype,
                                               int64_t seq_len,
                                               int64_t batch_size) {
  const std::string base_uri =
      get_mate_gdn_mtp_checkpoint_uri(num_q_heads, num_v_heads, dtype, seq_len);
  if (batch_size < 2) {
    return base_uri;
  }
  const std::string bucket_uri = base_uri + (batch_size >= 4 ? "_b4" : "_b2");
  return mate_module_available(bucket_uri) ? bucket_uri : base_uri;
}

}  // namespace

bool mate_gdn_mtp_checkpoint_module_available(int64_t num_q_heads,
                                              int64_t num_v_heads,
                                              torch::ScalarType dtype,
                                              int64_t seq_len) {
  if (dtype != torch::kBFloat16) {
    return false;
  }
  return mate_module_available(get_mate_gdn_mtp_checkpoint_uri(
      num_q_heads, num_v_heads, dtype, seq_len));
}

torch::Tensor mate_gated_delta_rule_mtp(
    musa::MateGatedDeltaRuleMtpParams& params) {
  CHECK(params.checkpoint_state_indices.defined())
      << "mate_gated_delta_rule_mtp requires checkpoint_state_indices";
  const auto& q = params.q;
  const auto& k = params.k;
  const auto& v = params.v;
  CHECK(q.dim() == 4 && k.sizes() == q.sizes());
  CHECK(v.dim() == 4 && q.size(0) == v.size(0) && q.size(1) == v.size(1));
  CHECK(q.scalar_type() == torch::kBFloat16 &&
        k.scalar_type() == q.scalar_type() &&
        v.scalar_type() == q.scalar_type());
  CHECK_EQ(q.size(2), params.num_k_heads);
  CHECK_EQ(v.size(2), params.num_v_heads);
  CHECK_EQ(q.size(3), params.head_k_dim);
  CHECK_EQ(v.size(3), params.head_v_dim);
  const auto& a = params.a;
  const auto& b = params.b;
  CHECK(a.dim() == 3 && b.sizes() == a.sizes() && a.size(0) == q.size(0) &&
        a.size(1) == q.size(1) && a.size(2) == params.num_v_heads);
  CHECK(a.scalar_type() == q.scalar_type() &&
        b.scalar_type() == q.scalar_type());
  const auto& A_log = params.A_log;
  const auto& dt_bias = params.dt_bias;
  CHECK(A_log.scalar_type() == torch::kFloat32 && A_log.is_contiguous() &&
        dt_bias.scalar_type() == torch::kFloat32 && dt_bias.is_contiguous());
  const auto& state = params.state;
  CHECK(state.dim() == 4 && state.scalar_type() == torch::kFloat32 &&
        state.is_contiguous() && state.size(1) == params.num_v_heads &&
        state.size(2) == params.head_v_dim &&
        state.size(3) == params.head_k_dim);
  const auto& state_indices = params.state_indices;
  const auto& checkpoint_indices = params.checkpoint_state_indices;
  CHECK(state_indices.dim() == 1 && state_indices.size(0) == q.size(0) &&
        state_indices.scalar_type() == torch::kInt32);
  CHECK(checkpoint_indices.dim() == 2 &&
        checkpoint_indices.size(0) == q.size(0) &&
        checkpoint_indices.size(1) == q.size(1) &&
        checkpoint_indices.scalar_type() == torch::kInt32 &&
        checkpoint_indices.is_contiguous());
  CHECK(params.output.defined());
  const std::string uri = select_mate_gdn_mtp_checkpoint_uri(params.num_k_heads,
                                                             params.num_v_heads,
                                                             q.scalar_type(),
                                                             q.size(1),
                                                             q.size(0));
  auto run = get_function(uri, "main");
  TvmffiStreamGuard stream_guard(q.device());
  run(to_ffi_tensor(q),
      to_ffi_tensor(k),
      to_ffi_tensor(v),
      to_ffi_tensor(A_log),
      to_ffi_tensor(a),
      to_ffi_tensor(dt_bias),
      to_ffi_tensor(b),
      static_cast<float>(params.scale),
      to_ffi_tensor(state),
      to_ffi_tensor(state_indices),
      to_ffi_tensor(checkpoint_indices),
      to_ffi_tensor(params.output));
  return params.output;
}

torch::Tensor fused_gated_delta_rule_decode(
    musa::MateGatedDeltaRuleDecodeParams& params) {
  CHECK(params.use_qk_l2norm)
      << "fused GDN decode requires internal Q/K normalization";
  CHECK(std::isfinite(params.scale) && params.scale > 0.0)
      << "fused GDN decode requires a positive finite scale";
  auto mixed_qkv = params.mixed_qkv.contiguous();
  CHECK(mixed_qkv.dim() == 2)
      << "fused GDN decode expects mixed_qkv [B, D], got " << mixed_qkv.dim()
      << "-D";

  const int64_t batch_size = mixed_qkv.size(0);
  const int64_t num_k_heads = params.num_k_heads;
  const int64_t num_v_heads = params.num_v_heads;
  const int64_t head_k_dim = params.head_k_dim;
  const int64_t head_v_dim = params.head_v_dim;
  CHECK_GT(num_k_heads, 0);
  CHECK_GT(num_v_heads, 0);
  const int64_t qk_cols = num_k_heads * head_k_dim;
  const int64_t v_cols = num_v_heads * head_v_dim;

  CHECK(mixed_qkv.size(1) == 2 * qk_cols + v_cols)
      << "fused GDN decode mixed_qkv last dim mismatch: got "
      << mixed_qkv.size(1) << " expected " << (2 * qk_cols + v_cols);
  CHECK(head_k_dim > 0 && head_k_dim <= kFusedGdnDecodeMaxKV)
      << "fused GDN decode head_k_dim " << head_k_dim << " out of range (1, "
      << kFusedGdnDecodeMaxKV << "]";
  CHECK(head_v_dim > 0 && head_v_dim <= kFusedGdnDecodeMaxKV)
      << "fused GDN decode head_v_dim " << head_v_dim << " out of range (1, "
      << kFusedGdnDecodeMaxKV << "]";
  CHECK(num_v_heads % num_k_heads == 0)
      << "fused GDN decode requires num_v_heads divisible by num_k_heads (GQA)";
  CHECK(params.state.dim() == 4)
      << "fused GDN decode expects state [pool, Hv, V, K], got "
      << params.state.dim() << "-D";
  CHECK(params.state.size(1) == num_v_heads &&
        params.state.size(2) == head_v_dim &&
        params.state.size(3) == head_k_dim)
      << "fused GDN decode state shape mismatch with head dims (expected [_, "
      << num_v_heads << ", " << head_v_dim << ", " << head_k_dim << "])";
  CHECK(params.state.is_contiguous())
      << "fused GDN decode requires contiguous state cache";
  CHECK(params.state.scalar_type() == torch::kFloat32)
      << "fused GDN decode requires fp32 state cache (got "
      << params.state.scalar_type() << ")";
  CHECK_EQ(params.A_log.numel(), num_v_heads);
  CHECK_EQ(params.dt_bias.numel(), num_v_heads);
  CHECK_EQ(params.state_indices.numel(), batch_size);
  CHECK(params.state.device() == mixed_qkv.device() &&
        params.A_log.device() == mixed_qkv.device() &&
        params.dt_bias.device() == mixed_qkv.device() &&
        params.a.device() == mixed_qkv.device() &&
        params.b.device() == mixed_qkv.device() &&
        params.state_indices.device() == mixed_qkv.device())
      << "fused GDN decode inputs must be on the same device";

  auto a = params.a;
  if (a.dim() == 1) {
    a = a.unsqueeze(0);
  }
  auto b = params.b;
  if (b.dim() == 1) {
    b = b.unsqueeze(0);
  }
  CHECK(a.dim() == 2 && b.dim() == 2)
      << "fused GDN decode expects a/b shaped [B, Hv]";
  a = (a.scalar_type() == mixed_qkv.scalar_type() && a.is_contiguous())
          ? a
          : a.to(mixed_qkv.scalar_type()).contiguous();
  b = (b.scalar_type() == mixed_qkv.scalar_type() && b.is_contiguous())
          ? b
          : b.to(mixed_qkv.scalar_type()).contiguous();
  CHECK(a.size(0) == batch_size && a.size(1) == num_v_heads &&
        b.size(0) == batch_size && b.size(1) == num_v_heads)
      << "fused GDN decode a/b shape mismatch";

  auto a_log_f32 = params.A_log.to(torch::kFloat32).contiguous();
  auto dt_bias_f32 = params.dt_bias.to(torch::kFloat32).contiguous();
  auto state_indices_i32 = params.state_indices.to(torch::kInt32).contiguous();

  torch::Tensor output;
  if (params.decode_output.has_value() &&
      params.decode_output.value().defined()) {
    output = params.decode_output.value();
    CHECK(output.dim() == 3 && output.size(0) == batch_size &&
          output.size(1) == num_v_heads && output.size(2) == head_v_dim)
        << "fused GDN decode output shape mismatch";
    CHECK(output.scalar_type() == mixed_qkv.scalar_type() &&
          output.device() == mixed_qkv.device() && output.is_contiguous())
        << "fused GDN decode output must match input dtype/device and be "
           "contiguous";
  } else {
    output = torch::empty({batch_size, num_v_heads, head_v_dim},
                          mixed_qkv.options());
  }
  if (batch_size == 0) {
    return output;
  }

  const float scale = static_cast<float>(params.scale);
  const float softplus_beta = 1.0f;
  const float softplus_threshold = 20.0f;

  const at::cuda::OptionalCUDAGuard guard(device_of(mixed_qkv));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  if (mixed_qkv.scalar_type() == torch::kBFloat16) {
    launch<at::BFloat16>(mixed_qkv,
                         params.state,
                         a_log_f32,
                         a,
                         dt_bias_f32,
                         b,
                         state_indices_i32,
                         output,
                         num_k_heads,
                         num_v_heads,
                         head_k_dim,
                         head_v_dim,
                         qk_cols,
                         v_cols,
                         batch_size,
                         scale,
                         softplus_beta,
                         softplus_threshold,
                         stream);
  } else if (mixed_qkv.scalar_type() == torch::kFloat16) {
    launch<at::Half>(mixed_qkv,
                     params.state,
                     a_log_f32,
                     a,
                     dt_bias_f32,
                     b,
                     state_indices_i32,
                     output,
                     num_k_heads,
                     num_v_heads,
                     head_k_dim,
                     head_v_dim,
                     qk_cols,
                     v_cols,
                     batch_size,
                     scale,
                     softplus_beta,
                     softplus_threshold,
                     stream);
  } else {
    LOG(FATAL) << "fused GDN decode: unsupported dtype "
               << mixed_qkv.scalar_type();
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return output;
}

namespace {

constexpr int32_t kConvVerifyCheckThreads = 64;

__device__ __forceinline__ bool invalid_conv_verify_row(int64_t slot,
                                                        int64_t accepted,
                                                        int64_t num_state_slots,
                                                        int64_t token_count) {
  return slot >= num_state_slots || accepted < 1 || accepted > token_count;
}

__global__ void __launch_bounds__(kConvVerifyCheckThreads)
    validate_conv_verify_rows(const int64_t* state_indices,
                              const int64_t* accepted,
                              int64_t batch,
                              int64_t num_state_slots,
                              int64_t token_count) {
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= batch) {
    return;
  }
  const int64_t slot = state_indices[row];
  if (slot >= 0 && invalid_conv_verify_row(
                       slot, accepted[row], num_state_slots, token_count)) {
    musa_device_trap();
  }
}

template <typename Scalar, int32_t Width>
__global__ void causal_conv_spec_verify_kernel(const Scalar* input,
                                               const Scalar* weight,
                                               Scalar* state,
                                               const int64_t* state_indices,
                                               const int64_t* accepted,
                                               const int32_t* read_indices,
                                               const bool* has_initial_state,
                                               int64_t num_state_slots,
                                               int64_t dim,
                                               int64_t seq_len,
                                               int64_t input_batch_stride,
                                               int64_t input_channel_stride,
                                               int64_t input_token_stride,
                                               int64_t state_slot_stride,
                                               int64_t state_channel_stride,
                                               int64_t state_history_stride,
                                               Scalar* output) {
  const int64_t row = blockIdx.y;
  const int64_t slot = state_indices[row];
  const int64_t token_count = Width > 0 ? Width : seq_len;
  const int64_t acc = accepted[row];
  if (blockIdx.x == 0 && threadIdx.x == 0 && slot >= 0 &&
      invalid_conv_verify_row(slot, acc, num_state_slots, token_count)) {
    musa_device_trap();
  }
  const int64_t channel =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= dim) {
    return;
  }
  const int64_t input_offset =
      row * input_batch_stride + channel * input_channel_stride;
  const int64_t output_offset = row * dim * token_count + channel;
  if (slot < 0) {
    for (int64_t token = 0; token < token_count; ++token) {
      output[output_offset + token * dim] = static_cast<Scalar>(0);
    }
    return;
  }
  if (invalid_conv_verify_row(slot, acc, num_state_slots, token_count)) {
    return;
  }
  const int64_t state_offset =
      slot * state_slot_stride + channel * state_channel_stride;
  const int64_t start = acc - 1;
  float history[3];
  const int64_t r_slot =
      read_indices != nullptr ? static_cast<int64_t>(read_indices[row]) : slot;
  const bool valid_init =
      (has_initial_state == nullptr || has_initial_state[row]) && r_slot >= 0 &&
      r_slot < num_state_slots;
  if (valid_init) {
    const int64_t read_offset =
        r_slot * state_slot_stride + channel * state_channel_stride;
    for (int32_t index = 0; index < 3; ++index) {
      history[index] = static_cast<float>(
          state[read_offset + (start + index) * state_history_stride]);
    }
  } else {
    history[0] = 0.0f;
    history[1] = 0.0f;
    history[2] = 0.0f;
  }
  const float prefix0 = history[1];
  const float prefix1 = history[2];
  for (int64_t token = 0; token < token_count; ++token) {
    const float x =
        static_cast<float>(input[input_offset + token * input_token_stride]);
    float value = x * static_cast<float>(weight[channel * 4 + 3]);
    for (int32_t index = 0; index < 3; ++index) {
      value += history[index] * static_cast<float>(weight[channel * 4 + index]);
    }
    output[output_offset + token * dim] =
        static_cast<Scalar>(value / (1.0f + expf(-value)));
    history[0] = history[1];
    history[1] = history[2];
    history[2] = x;
  }
  state[state_offset] = static_cast<Scalar>(prefix0);
  state[state_offset + state_history_stride] = static_cast<Scalar>(prefix1);
  for (int64_t token = 0; token < token_count; ++token) {
    state[state_offset + (2 + token) * state_history_stride] =
        input[input_offset + token * input_token_stride];
  }
}

template <typename Scalar, int32_t Width>
void launch_causal_conv_spec_verify(const torch::Tensor& input,
                                    const torch::Tensor& weight,
                                    torch::Tensor& state,
                                    const torch::Tensor& indices,
                                    const torch::Tensor& accepted,
                                    const int32_t* read_indices_ptr,
                                    const bool* has_init_ptr,
                                    torch::Tensor& output,
                                    dim3 grid,
                                    cudaStream_t stream) {
  constexpr int32_t kThreads = 256;
  causal_conv_spec_verify_kernel<Scalar, Width>
      <<<grid, kThreads, 0, stream>>>(input.data_ptr<Scalar>(),
                                      weight.data_ptr<Scalar>(),
                                      state.data_ptr<Scalar>(),
                                      indices.data_ptr<int64_t>(),
                                      accepted.data_ptr<int64_t>(),
                                      read_indices_ptr,
                                      has_init_ptr,
                                      state.size(0),
                                      input.size(1),
                                      input.size(2),
                                      input.stride(0),
                                      input.stride(1),
                                      input.stride(2),
                                      state.stride(0),
                                      state.stride(1),
                                      state.stride(2),
                                      output.data_ptr<Scalar>());
}

template <typename scalar_t, typename accepted_t>
struct ConvSuperstateArgs {
  const scalar_t* x;
  int64_t x_bs, x_ds, x_ts;
  const scalar_t* weight;
  int64_t w_ds, w_ws;
  scalar_t* conv_state;
  int64_t cs_bs, cs_ds, cs_ts;
  const int32_t* cache_indices;
  const accepted_t* accepted_tokens;
  const int32_t* read_indices;
  const bool* has_initial_state;
  int64_t num_state_slots;
  scalar_t* out;
  int64_t o_bs, o_ds, o_ts;
  int32_t batch;
  int32_t dim;
  bool silu_activation;
};

template <typename scalar_t, typename accepted_t>
ConvSuperstateArgs<scalar_t, accepted_t> make_conv_superstate_args(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& conv_state,
    const torch::Tensor& cache_indices,
    const torch::Tensor& accepted,
    torch::Tensor& out,
    bool silu_activation,
    const int32_t* read_indices = nullptr,
    const bool* has_initial_state = nullptr) {
  ConvSuperstateArgs<scalar_t, accepted_t> args;
  args.x = reinterpret_cast<const scalar_t*>(x.data_ptr());
  args.x_bs = x.stride(0);
  args.x_ds = x.stride(1);
  args.x_ts = x.stride(2);
  args.weight = reinterpret_cast<const scalar_t*>(weight.data_ptr());
  args.w_ds = weight.stride(0);
  args.w_ws = weight.stride(1);
  args.conv_state = reinterpret_cast<scalar_t*>(conv_state.data_ptr());
  args.cs_bs = conv_state.stride(0);
  args.cs_ds = conv_state.stride(1);
  args.cs_ts = conv_state.stride(2);
  args.cache_indices = cache_indices.data_ptr<int32_t>();
  args.accepted_tokens =
      reinterpret_cast<const accepted_t*>(accepted.data_ptr());
  args.read_indices = read_indices;
  args.has_initial_state = has_initial_state;
  args.num_state_slots = conv_state.size(0);
  args.out = reinterpret_cast<scalar_t*>(out.data_ptr());
  args.o_bs = out.stride(0);
  args.o_ds = out.stride(1);
  args.o_ts = out.stride(2);
  args.batch = static_cast<int32_t>(x.size(0));
  args.dim = static_cast<int32_t>(x.size(1));
  args.silu_activation = silu_activation;
  return args;
}

// Same math as causal_conv1d_mtp_verify_kernel without the intermediate
// snapshot, for channel d of sequence b. The window is unrolled so every load
// of a channel is in flight at once; the generic kernel serializes them per
// verify step.
template <typename scalar_t,
          typename accepted_t,
          int32_t kWidth,
          int32_t kSeqLen>
__device__ __forceinline__ void conv1d_mtp_verify_superstate_channel(
    const ConvSuperstateArgs<scalar_t, accepted_t>& args,
    int32_t b,
    int32_t d) {
  constexpr int32_t kHistLen = kWidth - 1;
  constexpr int32_t kOldPrefixLen = kWidth - 2;
  const int64_t cache_idx = args.cache_indices[b];
  if (cache_idx >= args.num_state_slots) {
    if (d == 0) {
      __trap();
    }
    return;
  }
  const int32_t accepted =
      max(1, min(kSeqLen, static_cast<int32_t>(args.accepted_tokens[b]))) - 1;
  scalar_t x_raw[kSeqLen];
#pragma unroll
  for (int32_t t = 0; t < kSeqLen; ++t) {
    x_raw[t] = args.x[b * args.x_bs + d * args.x_ds + t * args.x_ts];
  }
  float w[kWidth];
#pragma unroll
  for (int32_t i = 0; i < kWidth; ++i) {
    w[i] = to_f32(args.weight[d * args.w_ds + i * args.w_ws]);
  }
  scalar_t* out_row = args.out + b * args.o_bs + d * args.o_ds;
  if (cache_idx < 0) {
#pragma unroll
    for (int32_t t = 0; t < kSeqLen; ++t) {
      out_row[t * args.o_ts] = from_f32<scalar_t>(0.f);
    }
    return;
  }
  scalar_t* state_row =
      args.conv_state + cache_idx * args.cs_bs + d * args.cs_ds;
  scalar_t hist_raw[kHistLen];
  const int64_t r_slot = args.read_indices != nullptr
                             ? static_cast<int64_t>(args.read_indices[b])
                             : static_cast<int64_t>(cache_idx);
  const bool valid_init =
      (args.has_initial_state == nullptr || args.has_initial_state[b]) &&
      r_slot >= 0 && r_slot < args.num_state_slots;
  if (valid_init) {
    const scalar_t* read_row =
        args.conv_state + r_slot * args.cs_bs + d * args.cs_ds;
#pragma unroll
    for (int32_t h = 0; h < kHistLen; ++h) {
      hist_raw[h] = read_row[static_cast<int64_t>(accepted + h) * args.cs_ts];
    }
  } else {
#pragma unroll
    for (int32_t h = 0; h < kHistLen; ++h) {
      hist_raw[h] = from_f32<scalar_t>(0.f);
    }
  }
  float hist[kHistLen];
#pragma unroll
  for (int32_t h = 0; h < kHistLen; ++h) {
    hist[h] = to_f32(hist_raw[h]);
  }
#pragma unroll
  for (int32_t t = 0; t < kSeqLen; ++t) {
    const float xv = to_f32(x_raw[t]);
    float acc = 0.f;
#pragma unroll
    for (int32_t i = 0; i < kHistLen; ++i) {
      acc += hist[i] * w[i];
    }
    acc += xv * w[kWidth - 1];
    if (args.silu_activation) {
      acc = acc / (1.0f + expf(-acc));
    }
    out_row[t * args.o_ts] = from_f32<scalar_t>(acc);
#pragma unroll
    for (int32_t h = 0; h < kHistLen - 1; ++h) {
      hist[h] = hist[h + 1];
    }
    hist[kHistLen - 1] = xv;
  }
#pragma unroll
  for (int32_t s = 0; s < kOldPrefixLen; ++s) {
    state_row[s * args.cs_ts] = hist_raw[s + 1];
  }
#pragma unroll
  for (int32_t t = 0; t < kSeqLen; ++t) {
    state_row[static_cast<int64_t>(kOldPrefixLen + t) * args.cs_ts] = x_raw[t];
  }
}

// First `args.batch * conv_blocks` blocks compute the superstate convolution
// across all `args.batch` sequences; every later block computes one (seq_idx,
// col) tile of proj_output[batch * kSeqLen, proj_cols] = proj_input *
// proj_weight^T.
template <typename scalar_t,
          typename accepted_t,
          int32_t kWidth,
          int32_t kSeqLen>
__global__ void __launch_bounds__(skinny::kThreads)
    causal_conv1d_mtp_verify_superstate_proj_kernel(
        ConvSuperstateArgs<scalar_t, accepted_t> args,
        int32_t conv_blocks,
        const __mt_bfloat16* __restrict__ proj_input,
        const __mt_bfloat16* __restrict__ proj_weight,
        __mt_bfloat16* __restrict__ proj_output,
        int32_t proj_cols,
        int32_t proj_k) {
  __shared__ float warp_partials[skinny::kWarps][kSeqLen];
  const int32_t block = static_cast<int32_t>(blockIdx.x);
  const int32_t total_conv_blocks = args.batch * conv_blocks;
  if (block < total_conv_blocks) {
    const int32_t b = block / conv_blocks;
    const int32_t d = (block % conv_blocks) * skinny::kThreads +
                      static_cast<int32_t>(threadIdx.x);
    if (d < args.dim) {
      conv1d_mtp_verify_superstate_channel<scalar_t,
                                           accepted_t,
                                           kWidth,
                                           kSeqLen>(args, b, d);
    }
    return;
  }
  const int32_t proj_block = block - total_conv_blocks;
  const int32_t seq_idx = proj_block / proj_cols;
  const int32_t col = proj_block % proj_cols;
  const int64_t row_offset = static_cast<int64_t>(seq_idx) * kSeqLen;
  skinny::block_gemm<kSeqLen, 1>(proj_input + row_offset * proj_k,
                                 proj_weight,
                                 proj_output + row_offset * proj_cols,
                                 col,
                                 proj_cols,
                                 proj_k,
                                 warp_partials);
}

template <typename accepted_t, int32_t kSeqLen>
void launch_causal_conv1d_mtp_verify_superstate_proj(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& conv_state,
    const torch::Tensor& cache_indices,
    const torch::Tensor& accepted,
    torch::Tensor& out,
    const torch::Tensor& proj_input,
    const torch::Tensor& proj_weight,
    torch::Tensor& proj_output,
    const int32_t* read_indices_ptr,
    const bool* has_init_ptr,
    cudaStream_t stream) {
  using scalar_t = __nv_bfloat16;
  constexpr int32_t kWidth = 4;
  const int32_t batch = static_cast<int32_t>(x.size(0));
  const int32_t dim = static_cast<int32_t>(x.size(1));
  const int32_t conv_blocks = (dim + skinny::kThreads - 1) / skinny::kThreads;
  const int32_t proj_cols = static_cast<int32_t>(proj_weight.size(0));
  const int32_t total_blocks = batch * (conv_blocks + proj_cols);
  causal_conv1d_mtp_verify_superstate_proj_kernel<scalar_t,
                                                  accepted_t,
                                                  kWidth,
                                                  kSeqLen>
      <<<total_blocks, skinny::kThreads, 0, stream>>>(
          make_conv_superstate_args<scalar_t, accepted_t>(
              x,
              weight,
              conv_state,
              cache_indices,
              accepted,
              out,
              /*silu_activation=*/true,
              read_indices_ptr,
              has_init_ptr),
          conv_blocks,
          reinterpret_cast<const __mt_bfloat16*>(proj_input.data_ptr()),
          reinterpret_cast<const __mt_bfloat16*>(proj_weight.data_ptr()),
          reinterpret_cast<__mt_bfloat16*>(proj_output.data_ptr()),
          proj_cols,
          static_cast<int32_t>(proj_input.size(1)));
}

template <typename accepted_t>
void dispatch_causal_conv1d_mtp_verify_superstate_proj(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& conv_state,
    const torch::Tensor& cache_indices,
    const torch::Tensor& accepted,
    torch::Tensor& out,
    const torch::Tensor& proj_input,
    const torch::Tensor& proj_weight,
    torch::Tensor& proj_output,
    const int32_t* read_indices_ptr,
    const bool* has_init_ptr,
    cudaStream_t stream) {
  switch (x.size(2)) {
#define XLLM_CONV1D_MTP_PROJ_CASE(SEQ_LEN)                                \
  case SEQ_LEN:                                                           \
    launch_causal_conv1d_mtp_verify_superstate_proj<accepted_t, SEQ_LEN>( \
        x,                                                                \
        weight,                                                           \
        conv_state,                                                       \
        cache_indices,                                                    \
        accepted,                                                         \
        out,                                                              \
        proj_input,                                                       \
        proj_weight,                                                      \
        proj_output,                                                      \
        read_indices_ptr,                                                 \
        has_init_ptr,                                                     \
        stream);                                                          \
    return;
    XLLM_CONV1D_MTP_PROJ_CASE(2)
    XLLM_CONV1D_MTP_PROJ_CASE(3)
    XLLM_CONV1D_MTP_PROJ_CASE(4)
    XLLM_CONV1D_MTP_PROJ_CASE(5)
    XLLM_CONV1D_MTP_PROJ_CASE(6)
    XLLM_CONV1D_MTP_PROJ_CASE(7)
    XLLM_CONV1D_MTP_PROJ_CASE(8)
#undef XLLM_CONV1D_MTP_PROJ_CASE
    default:
      LOG(FATAL) << "unsupported MTP verify length " << x.size(2);
  }
}

// Accept transposed and padded views when each stride spans the inner axes.
bool has_disjoint_conv_elements(const torch::Tensor& tensor) {
  if (tensor.numel() == 0 || tensor.is_non_overlapping_and_dense()) {
    return true;
  }
  std::array<int32_t, 3> axes{0, 1, 2};
  std::sort(axes.begin(), axes.end(), [&](int32_t a, int32_t b) {
    return tensor.stride(a) < tensor.stride(b);
  });
  int64_t span = 1;
  for (int32_t axis : axes) {
    if (tensor.size(axis) <= 1) {
      continue;
    }
    if (tensor.stride(axis) < span) {
      return false;
    }
    span += (tensor.size(axis) - 1) * tensor.stride(axis);
  }
  return true;
}

void check_mtp_verify_conv_args(const torch::Tensor& x,
                                const torch::Tensor& weight,
                                const torch::Tensor& conv_state,
                                const torch::Tensor& cache_indices,
                                const torch::Tensor& num_accepted_tokens,
                                const torch::Tensor& output) {
  CHECK_EQ(x.dim(), 3) << "MTP conv x must be [batch, dim, seq_len]";
  CHECK(x.device().is_privateuseone());
  CHECK_EQ(weight.device(), x.device());
  CHECK_EQ(conv_state.device(), x.device());
  CHECK_EQ(cache_indices.device(), x.device());
  CHECK_EQ(num_accepted_tokens.device(), x.device());
  CHECK_EQ(output.device(), x.device());
  CHECK_EQ(weight.dim(), 2) << "MTP conv weight must be [dim, width]";
  CHECK_EQ(conv_state.dim(), 3);
  CHECK(cache_indices.dim() == 1 &&
        cache_indices.scalar_type() == torch::kInt32 &&
        cache_indices.is_contiguous());
  CHECK(num_accepted_tokens.dim() == 1 && num_accepted_tokens.is_contiguous() &&
        (num_accepted_tokens.scalar_type() == torch::kInt32 ||
         num_accepted_tokens.scalar_type() == torch::kInt64));
  CHECK(weight.scalar_type() == x.scalar_type() &&
        conv_state.scalar_type() == x.scalar_type() &&
        output.scalar_type() == x.scalar_type());
  CHECK(x.size(1) == weight.size(0) && conv_state.size(1) == x.size(1));
  CHECK_GE(weight.size(1), 2);
  CHECK_LE(weight.size(1), 5);
  CHECK_EQ(conv_state.size(2), weight.size(1) - 1 + x.size(2) - 1)
      << "MTP conv state length mismatch";
  CHECK_EQ(cache_indices.size(0), x.size(0));
  CHECK_EQ(num_accepted_tokens.size(0), x.size(0));
  CHECK(output.sizes() == x.sizes());
  CHECK(has_disjoint_conv_elements(conv_state)) << "overlapping MTP conv state";
  CHECK(has_disjoint_conv_elements(output)) << "overlapping MTP conv output";
}

bool is_16b_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(uint4) == 0;
}

}  // namespace

bool gdn_spec_verify_supported(int64_t query_heads,
                               int64_t value_heads,
                               int64_t seq_len,
                               torch::ScalarType dtype) {
  return dtype == torch::kBFloat16 && seq_len >= 2 && query_heads > 0 &&
         value_heads > 0 && value_heads % query_heads == 0;
}

torch::Tensor causal_conv1d_spec_verify(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    torch::Tensor& state,
    const torch::Tensor& state_indices,
    const torch::Tensor& num_accepted_tokens,
    const std::optional<torch::Tensor>& read_indices,
    const std::optional<torch::Tensor>& has_initial_state) {
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(state.dim(), 3);
  CHECK(input.scalar_type() == torch::kBFloat16 ||
        input.scalar_type() == torch::kFloat16);
  CHECK_EQ(weight.numel(), input.size(1) * 4);
  CHECK_EQ(state.size(1), input.size(1));
  CHECK_EQ(state.size(2), input.size(2) + 2);
  CHECK_EQ(state.scalar_type(), input.scalar_type());
  CHECK_EQ(weight.scalar_type(), input.scalar_type());
  for (const torch::Tensor& tensor :
       {weight, state, state_indices, num_accepted_tokens}) {
    CHECK(tensor.device() == input.device());
  }
  CHECK(state.is_non_overlapping_and_dense());
  const auto guard = at::cuda::OptionalCUDAGuard(input.device());
  const torch::Tensor w = weight.contiguous();
  const torch::Tensor indices = state_indices.to(torch::kLong).contiguous();
  const torch::Tensor accepted =
      num_accepted_tokens.to(torch::kLong).contiguous();
  CHECK_EQ(indices.numel(), input.size(0));
  CHECK_EQ(accepted.numel(), input.size(0));
  torch::Tensor read_i32;
  const int32_t* read_indices_ptr = nullptr;
  if (read_indices.has_value() && read_indices->defined()) {
    CHECK(read_indices->device() == input.device());
    CHECK_EQ(read_indices->numel(), input.size(0));
    read_i32 = (read_indices->scalar_type() == torch::kInt32 &&
                read_indices->is_contiguous())
                   ? *read_indices
                   : read_indices->to(torch::kInt32).contiguous();
    read_indices_ptr = read_i32.data_ptr<int32_t>();
  }
  torch::Tensor init_bool;
  const bool* has_init_ptr = nullptr;
  if (has_initial_state.has_value() && has_initial_state->defined()) {
    CHECK(has_initial_state->device() == input.device());
    CHECK_EQ(has_initial_state->numel(), input.size(0));
    init_bool = (has_initial_state->scalar_type() == torch::kBool &&
                 has_initial_state->is_contiguous())
                    ? *has_initial_state
                    : has_initial_state->to(torch::kBool).contiguous();
    has_init_ptr = init_bool.data_ptr<bool>();
  }
  torch::Tensor output =
      torch::empty({input.size(0), input.size(2), input.size(1)},
                   input.options())
          .transpose(1, 2);
  if (input.size(0) == 0) {
    return output;
  }
  constexpr int32_t kThreads = 256;
  const dim3 grid(
      static_cast<uint32_t>((input.size(1) + kThreads - 1) / kThreads),
      static_cast<uint32_t>(input.size(0)));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  DISPATCH_HALF_TYPES(input.scalar_type(), "causal_conv1d_spec_verify", [&] {
    if (input.size(2) == 4) {
      launch_causal_conv_spec_verify<scalar_t, 4>(input,
                                                  w,
                                                  state,
                                                  indices,
                                                  accepted,
                                                  read_indices_ptr,
                                                  has_init_ptr,
                                                  output,
                                                  grid,
                                                  stream);
    } else if (input.size(2) == 8) {
      launch_causal_conv_spec_verify<scalar_t, 8>(input,
                                                  w,
                                                  state,
                                                  indices,
                                                  accepted,
                                                  read_indices_ptr,
                                                  has_init_ptr,
                                                  output,
                                                  grid,
                                                  stream);
    } else {
      launch_causal_conv_spec_verify<scalar_t, 0>(input,
                                                  w,
                                                  state,
                                                  indices,
                                                  accepted,
                                                  read_indices_ptr,
                                                  has_init_ptr,
                                                  output,
                                                  grid,
                                                  stream);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

bool causal_conv1d_mtp_verify_with_projection_supported(
    int64_t batch,
    int64_t seq_len,
    int64_t conv_width,
    torch::ScalarType dtype,
    const torch::Tensor& proj_input,
    const torch::Tensor& proj_weight) {
  if (proj_input.dim() != 2 || proj_weight.dim() != 2) {
    return false;
  }
  if (dtype != torch::kBFloat16 ||
      proj_input.scalar_type() != torch::kBFloat16 ||
      proj_weight.scalar_type() != torch::kBFloat16) {
    return false;
  }
  const int64_t k = proj_input.size(1);
  return batch >= 1 && batch <= 16 && seq_len >= 2 &&
         seq_len <= skinny::kMaxRows && conv_width == 4 &&
         proj_input.size(0) == batch * seq_len && proj_weight.size(0) >= 1 &&
         proj_weight.size(1) == k && k % skinny::kBf16PerVector == 0 &&
         k / skinny::kBf16PerVector <=
             skinny::kThreads * skinny::kMaxVectorsPerThread &&
         proj_input.is_contiguous() && proj_weight.is_contiguous() &&
         is_16b_aligned(proj_input) && is_16b_aligned(proj_weight);
}

namespace {
template <typename scalar_t,
          typename accepted_t,
          int32_t kWidth,
          int32_t kSeqLen>
__global__ void __launch_bounds__(256) causal_conv1d_mtp_verify_direct_kernel(
    ConvSuperstateArgs<scalar_t, accepted_t> args,
    int32_t conv_blocks) {
  const int32_t block = static_cast<int32_t>(blockIdx.x);
  const int32_t b = block / conv_blocks;
  const int32_t d =
      (block % conv_blocks) * 256 + static_cast<int32_t>(threadIdx.x);
  if (b < args.batch && d < args.dim) {
    conv1d_mtp_verify_superstate_channel<scalar_t, accepted_t, kWidth, kSeqLen>(
        args, b, d);
  }
}

template <typename accepted_t, int32_t kSeqLen>
void launch_causal_conv1d_mtp_verify_direct(const torch::Tensor& x,
                                            const torch::Tensor& weight,
                                            torch::Tensor& conv_state,
                                            const torch::Tensor& cache_indices,
                                            const torch::Tensor& accepted,
                                            torch::Tensor& out,
                                            const int32_t* read_cache_indices,
                                            const bool* has_initial_state,
                                            cudaStream_t stream) {
  using scalar_t = __nv_bfloat16;
  constexpr int32_t kWidth = 4;
  constexpr int32_t kThreads = 256;
  const int32_t batch = static_cast<int32_t>(x.size(0));
  const int32_t dim = static_cast<int32_t>(x.size(1));
  const int32_t conv_blocks = (dim + kThreads - 1) / kThreads;
  const int32_t total_blocks = batch * conv_blocks;
  causal_conv1d_mtp_verify_direct_kernel<scalar_t, accepted_t, kWidth, kSeqLen>
      <<<total_blocks, kThreads, 0, stream>>>(
          make_conv_superstate_args<scalar_t, accepted_t>(
              x,
              weight,
              conv_state,
              cache_indices,
              accepted,
              out,
              /*silu_activation=*/true,
              read_cache_indices,
              has_initial_state),
          conv_blocks);
}

template <typename accepted_t>
void dispatch_causal_conv1d_mtp_verify_direct(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor& conv_state,
    const torch::Tensor& cache_indices,
    const torch::Tensor& accepted,
    torch::Tensor& out,
    const int32_t* read_cache_indices,
    const bool* has_initial_state,
    cudaStream_t stream) {
  switch (x.size(2)) {
#define XLLM_CONV1D_MTP_DIRECT_CASE(SEQ_LEN)                     \
  case SEQ_LEN:                                                  \
    launch_causal_conv1d_mtp_verify_direct<accepted_t, SEQ_LEN>( \
        x,                                                       \
        weight,                                                  \
        conv_state,                                              \
        cache_indices,                                           \
        accepted,                                                \
        out,                                                     \
        read_cache_indices,                                      \
        has_initial_state,                                       \
        stream);                                                 \
    return;
    XLLM_CONV1D_MTP_DIRECT_CASE(2)
    XLLM_CONV1D_MTP_DIRECT_CASE(3)
    XLLM_CONV1D_MTP_DIRECT_CASE(4)
#undef XLLM_CONV1D_MTP_DIRECT_CASE
    default:
      LOG(FATAL) << "unsupported direct MTP verify length " << x.size(2);
  }
}

}  // namespace

void causal_conv1d_mtp_verify_direct(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor conv_state,
    const torch::Tensor& cache_indices,
    const torch::Tensor& num_accepted_tokens,
    torch::Tensor output,
    const std::optional<torch::Tensor>& read_cache_indices,
    const std::optional<torch::Tensor>& has_initial_state) {
  check_mtp_verify_conv_args(
      x, weight, conv_state, cache_indices, num_accepted_tokens, output);
  CHECK(x.scalar_type() == torch::kBFloat16)
      << "causal_conv1d_mtp_verify_direct requires BF16";
  CHECK(x.size(2) >= 2 && x.size(2) <= 4 && weight.size(1) == 4)
      << "unsupported direct MTP verify shape: x=" << x.sizes()
      << ", weight=" << weight.sizes();
  torch::Tensor read_idx_c;
  const int32_t* read_idx_ptr = nullptr;
  if (read_cache_indices.has_value() && read_cache_indices->defined()) {
    CHECK_EQ(read_cache_indices->device(), x.device());
    read_idx_c = read_cache_indices->contiguous();
    CHECK(read_idx_c.dim() == 1 && read_idx_c.size(0) == x.size(0) &&
          read_idx_c.scalar_type() == torch::kInt32);
    read_idx_ptr = read_idx_c.data_ptr<int32_t>();
  }
  torch::Tensor has_init_c;
  const bool* has_init_ptr = nullptr;
  if (has_initial_state.has_value() && has_initial_state->defined()) {
    CHECK_EQ(has_initial_state->device(), x.device());
    has_init_c = has_initial_state->contiguous();
    CHECK(has_init_c.dim() == 1 && has_init_c.size(0) == x.size(0) &&
          has_init_c.scalar_type() == torch::kBool);
    has_init_ptr = has_init_c.data_ptr<bool>();
  }
  if (x.numel() == 0) {
    return;
  }
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (num_accepted_tokens.scalar_type() == torch::kInt32) {
    dispatch_causal_conv1d_mtp_verify_direct<int32_t>(x,
                                                      weight,
                                                      conv_state,
                                                      cache_indices,
                                                      num_accepted_tokens,
                                                      output,
                                                      read_idx_ptr,
                                                      has_init_ptr,
                                                      stream);
  } else {
    dispatch_causal_conv1d_mtp_verify_direct<int64_t>(x,
                                                      weight,
                                                      conv_state,
                                                      cache_indices,
                                                      num_accepted_tokens,
                                                      output,
                                                      read_idx_ptr,
                                                      has_init_ptr,
                                                      stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void causal_conv1d_mtp_verify_with_projection(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    torch::Tensor conv_state,
    const torch::Tensor& cache_indices,
    const torch::Tensor& num_accepted_tokens,
    torch::Tensor output,
    const torch::Tensor& proj_input,
    const torch::Tensor& proj_weight,
    torch::Tensor proj_output,
    const std::optional<torch::Tensor>& read_indices,
    const std::optional<torch::Tensor>& has_initial_state) {
  check_mtp_verify_conv_args(
      x, weight, conv_state, cache_indices, num_accepted_tokens, output);
  CHECK(causal_conv1d_mtp_verify_with_projection_supported(x.size(0),
                                                           x.size(2),
                                                           weight.size(1),
                                                           x.scalar_type(),
                                                           proj_input,
                                                           proj_weight))
      << "unsupported fused MTP conv projection: x=" << x.sizes()
      << ", proj_input=" << proj_input.sizes()
      << ", proj_weight=" << proj_weight.sizes();
  CHECK(proj_output.dim() == 2 && proj_output.is_contiguous() &&
        proj_output.scalar_type() == torch::kBFloat16 &&
        proj_output.size(0) == proj_input.size(0) &&
        proj_output.size(1) == proj_weight.size(0))
      << "fused MTP conv projection output mismatch: " << proj_output.sizes();
  torch::Tensor read_i32;
  const int32_t* read_indices_ptr = nullptr;
  if (read_indices.has_value() && read_indices->defined()) {
    CHECK(read_indices->device() == x.device());
    CHECK_EQ(read_indices->numel(), x.size(0));
    read_i32 = (read_indices->scalar_type() == torch::kInt32 &&
                read_indices->is_contiguous())
                   ? *read_indices
                   : read_indices->to(torch::kInt32).contiguous();
    read_indices_ptr = read_i32.data_ptr<int32_t>();
  }
  torch::Tensor init_bool;
  const bool* has_init_ptr = nullptr;
  if (has_initial_state.has_value() && has_initial_state->defined()) {
    CHECK(has_initial_state->device() == x.device());
    CHECK_EQ(has_initial_state->numel(), x.size(0));
    init_bool = (has_initial_state->scalar_type() == torch::kBool &&
                 has_initial_state->is_contiguous())
                    ? *has_initial_state
                    : has_initial_state->to(torch::kBool).contiguous();
    has_init_ptr = init_bool.data_ptr<bool>();
  }
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (num_accepted_tokens.scalar_type() == torch::kInt32) {
    dispatch_causal_conv1d_mtp_verify_superstate_proj<int32_t>(
        x,
        weight,
        conv_state,
        cache_indices,
        num_accepted_tokens,
        output,
        proj_input,
        proj_weight,
        proj_output,
        read_indices_ptr,
        has_init_ptr,
        stream);
  } else {
    dispatch_causal_conv1d_mtp_verify_superstate_proj<int64_t>(
        x,
        weight,
        conv_state,
        cache_indices,
        num_accepted_tokens,
        output,
        proj_input,
        proj_weight,
        proj_output,
        read_indices_ptr,
        has_init_ptr,
        stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor gated_delta_rule_spec_verify(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    torch::Tensor& state,
    const torch::Tensor& checkpoint_indices,
    const torch::Tensor& num_accepted_tokens,
    const torch::Tensor& a_log,
    const torch::Tensor& a,
    const torch::Tensor& dt_bias,
    const torch::Tensor& b,
    double scale,
    bool state_layout_vk) {
  CHECK_EQ(query.dim(), 4);
  CHECK_EQ(value.dim(), 4);
  CHECK_EQ(state.dim(), 4);
  CHECK_EQ(a.dim(), 3);
  CHECK_EQ(a.sizes(), b.sizes());
  CHECK_EQ(a.size(0), query.size(0));
  CHECK_EQ(a.size(1), query.size(1));
  CHECK_EQ(a.size(2), value.size(2));
  CHECK_EQ(a_log.numel(), value.size(2));
  CHECK_EQ(dt_bias.numel(), value.size(2));
  for (const torch::Tensor& tensor : {key, value, a, b}) {
    CHECK(tensor.device() == query.device());
    CHECK_EQ(tensor.scalar_type(), query.scalar_type());
  }
  CHECK(state.device() == query.device());
  CHECK(checkpoint_indices.device() == query.device());
  CHECK(num_accepted_tokens.device() == query.device());
  CHECK(a_log.device() == query.device());
  CHECK(dt_bias.device() == query.device());
  CHECK_EQ(query.sizes(), key.sizes());
  CHECK_EQ(query.size(0), value.size(0));
  CHECK_EQ(query.size(1), value.size(1));
  CHECK_EQ(query.size(3), 128);
  CHECK_EQ(value.size(3), 128);
  CHECK(gdn_spec_verify_supported(
      query.size(2), value.size(2), query.size(1), query.scalar_type()));
  CHECK_EQ(state.scalar_type(), torch::kFloat32);
  CHECK(state.is_contiguous());
  CHECK_EQ(state.size(1), value.size(2));
  CHECK_EQ(state.size(2), 128);
  CHECK_EQ(state.size(3), 128);
  CHECK_EQ(checkpoint_indices.dim(), 2);
  CHECK_EQ(checkpoint_indices.size(0), query.size(0));
  CHECK_EQ(checkpoint_indices.size(1), query.size(1));
  CHECK_EQ(num_accepted_tokens.dim(), 1);
  CHECK_EQ(num_accepted_tokens.numel(), query.size(0));
  CHECK(std::isfinite(scale) && scale > 0.0);
  CHECK_LE(query.size(0), std::numeric_limits<int32_t>::max());
  CHECK_LE(value.size(2), std::numeric_limits<int32_t>::max());
  const torch::Tensor a_log_f32 = a_log.to(torch::kFloat32).contiguous();
  const torch::Tensor bias_f32 = dt_bias.to(torch::kFloat32).contiguous();
  const torch::Tensor gate_a = a.contiguous();
  const torch::Tensor gate_b = b.contiguous();
  const torch::Tensor indices =
      checkpoint_indices.to(torch::kLong).contiguous();
  const torch::Tensor accepted =
      num_accepted_tokens.to(torch::kLong).contiguous();
  torch::Tensor output = torch::empty(value.sizes(), value.options());
  if (query.size(0) == 0) {
    return output;
  }
  const at::cuda::OptionalCUDAGuard guard(query.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<uint32_t>(query.size(0)),
                  static_cast<uint32_t>(value.size(2)),
                  kFusedGdnH128BlocksPerState);
  const int32_t shared_bytes =
      state_layout_vk ? 0 : kFusedGdnH128RowsPerBlock * 128 * sizeof(float);
  fused_gdn_h128_tiled_kernel<torch::BFloat16>
      <<<grid, kFusedGdnH128Threads, shared_bytes, stream>>>(
          query.data_ptr<torch::BFloat16>(),
          key.data_ptr<torch::BFloat16>(),
          value.data_ptr<torch::BFloat16>(),
          gdn_tensor_strides(query),
          gdn_tensor_strides(key),
          gdn_tensor_strides(value),
          state.data_ptr<float>(),
          a_log_f32.data_ptr<float>(),
          gate_a.data_ptr<torch::BFloat16>(),
          bias_f32.data_ptr<float>(),
          gate_b.data_ptr<torch::BFloat16>(),
          /*state_indices=*/nullptr,
          indices.data_ptr<int64_t>(),
          accepted.data_ptr<int64_t>(),
          output.data_ptr<torch::BFloat16>(),
          state.size(0),
          state_layout_vk ? state.stride(2) : state.stride(3),
          state_layout_vk ? state.stride(3) : state.stride(2),
          query.size(2),
          value.size(2),
          query.size(1),
          static_cast<float>(scale),
          /*softplus_beta=*/1.0f,
          /*softplus_threshold=*/20.0f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace musa
}  // namespace kernel
}  // namespace xllm
