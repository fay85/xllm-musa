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
    qwen4_moe_permute_vec8_kernel(const Bf16* __restrict__ hidden,
                                  const int32_t* __restrict__ dst_src,
                                  Bf16* __restrict__ out,
                                  int32_t num_assignments,
                                  int32_t top_k,
                                  int32_t vectors_per_row) {
  const int32_t dst_row = static_cast<int32_t>(blockIdx.x);
  if (dst_row >= num_assignments) {
    return;
  }
  const int32_t src_token = dst_src[dst_row] / top_k;
  const uint4* src_ptr = reinterpret_cast<const uint4*>(hidden) +
                         static_cast<int64_t>(src_token) * vectors_per_row;
  uint4* dst_ptr = reinterpret_cast<uint4*>(out) +
                   static_cast<int64_t>(dst_row) * vectors_per_row;
  for (int32_t v = static_cast<int32_t>(threadIdx.x); v < vectors_per_row;
       v += kThreads) {
    dst_ptr[v] = src_ptr[v];
  }
}

__global__ void __launch_bounds__(kThreads)
    qwen4_shared_gate_add_vec8_kernel(const Bf16* __restrict__ shared_out,
                                      const Bf16* __restrict__ gate_logits,
                                      const Bf16* __restrict__ routed,
                                      Bf16* __restrict__ out,
                                      int32_t rows,
                                      int32_t vectors_per_row) {
  const int64_t total_vecs = static_cast<int64_t>(rows) * vectors_per_row;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const int32_t row = static_cast<int32_t>(idx / vectors_per_row);
  const float scale = sigmoid_f32(__bfloat162float(gate_logits[row]));

  float sf[8];
  float rf[8];
  unpack_bf16x8(reinterpret_cast<const uint4*>(shared_out)[idx], sf);
  unpack_bf16x8(reinterpret_cast<const uint4*>(routed)[idx], rf);
  float of[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    of[i] = fmaf(scale, sf[i], rf[i]);
  }
  reinterpret_cast<uint4*>(out)[idx] = pack_bf16x8(of);
}

// Fused MoE small-decode: router_logits [M, E] + shared_gate_logits [M, 1] +
// shared_w13_swiglu [M, S] in ONE kernel launch reading `hidden` once per warp.
// 4 warps (128 threads) per block, 1 warp per output unit:
//   unit in [0, E)               -> router[unit]
//   unit == E                    -> shared_gate[0]
//   unit in [E + 1, E + 1 + S)   -> silu(gate[s]) * up[s]
template <int32_t kRows, bool kFull2048>
__global__ void __launch_bounds__(128) qwen4_moe_router_and_shared_w13_kernel(
    const Bf16* __restrict__ hidden,
    const Bf16* __restrict__ router_weight,
    const Bf16* __restrict__ shared_gate_weight,
    const Bf16* __restrict__ shared_w1_weight,
    const Bf16* __restrict__ shared_w3_weight,
    Bf16* __restrict__ router_out,
    Bf16* __restrict__ shared_gate_out,
    Bf16* __restrict__ activated_out,
    int32_t total_rows,
    int32_t width,
    int32_t router_cols,
    int32_t shared_cols) {
  const int32_t k = kFull2048 ? 2048 : width;
  constexpr int32_t kBlockWarps = 4;
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpThreads;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpThreads;
  const int32_t unit = static_cast<int32_t>(blockIdx.x) * kBlockWarps + warp;
  const int32_t row_base = static_cast<int32_t>(blockIdx.y) * kRows;
  constexpr int32_t kGroup = kWarpThreads / kRows;
  const int32_t row = row_base + lane / kGroup;
  const int32_t total_units = router_cols + 1 + shared_cols;
  if (unit >= total_units || row_base >= total_rows) {
    return;
  }

  const int32_t vectors = k / kBf16PerVec;

  if (unit <= router_cols) {
    const Bf16* w_row = (unit < router_cols)
                            ? (router_weight + static_cast<int64_t>(unit) * k)
                            : shared_gate_weight;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);

    float acc[kRows];
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      acc[r] = 0.0f;
    }

    for (int32_t v = lane; v < vectors; v += kWarpThreads) {
      float wf[8];
      unpack_bf16x8(w_vec[v], wf);
#pragma unroll
      for (int32_t r = 0; r < kRows; ++r) {
        const int32_t gr = row_base + r;
        if (kFull2048 || gr < total_rows) {
          float xf[8];
          unpack_bf16x8(reinterpret_cast<const uint4*>(
                            hidden + static_cast<int64_t>(gr) * k)[v],
                        xf);
#pragma unroll
          for (int32_t e = 0; e < 8; ++e) {
            acc[r] = fmaf(wf[e], xf[e], acc[r]);
          }
        }
      }
    }

    const float total = warp_reduce_rows(acc, lane);
    if (lane % kGroup == 0 && row < total_rows) {
      if (unit < router_cols) {
        router_out[static_cast<int64_t>(row) * router_cols + unit] =
            __float2bfloat16_rn(total);
      } else {
        shared_gate_out[row] = __float2bfloat16_rn(total);
      }
    }
    return;
  }

  const int32_t s_col = unit - (router_cols + 1);
  const uint4* w1_vec = reinterpret_cast<const uint4*>(
      shared_w1_weight + static_cast<int64_t>(s_col) * k);
  const uint4* w3_vec = reinterpret_cast<const uint4*>(
      shared_w3_weight + static_cast<int64_t>(s_col) * k);

  float gate_acc[kRows];
  float up_acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    gate_acc[r] = 0.0f;
    up_acc[r] = 0.0f;
  }

  for (int32_t v = lane; v < vectors; v += kWarpThreads) {
    const uint4 w1_raw = w1_vec[v];
    const uint4 w3_raw = w3_vec[v];
    float w1f[8];
    float w3f[8];
    unpack_bf16x8(w1_raw, w1f);
    unpack_bf16x8(w3_raw, w3f);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      const int32_t gr = row_base + r;
      if (kFull2048 || gr < total_rows) {
        float xf[8];
        unpack_bf16x8(reinterpret_cast<const uint4*>(
                          hidden + static_cast<int64_t>(gr) * k)[v],
                      xf);
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
          gate_acc[r] = fmaf(w1f[e], xf[e], gate_acc[r]);
          up_acc[r] = fmaf(w3f[e], xf[e], up_acc[r]);
        }
      }
    }
  }

  const float gate = bf16_round(warp_reduce_rows(gate_acc, lane));
  const float up = bf16_round(warp_reduce_rows(up_acc, lane));
  if (lane % kGroup == 0 && row < total_rows) {
    const float silu = bf16_round(gate * sigmoid_f32(gate));
    activated_out[static_cast<int64_t>(row) * shared_cols + s_col] =
        __float2bfloat16_rn(silu * up);
  }
}

// Fused MoE small-decode: shared_w2 GEMV + sigmoid(shared_gate) * y + routed.
template <int32_t kRows, bool kExactRows>
__global__ void __launch_bounds__(kThreads) qwen4_moe_shared_w2_gate_add_kernel(
    const Bf16* __restrict__ activated,
    const Bf16* __restrict__ w2_weight,
    const Bf16* __restrict__ shared_gate_logits,
    const Bf16* __restrict__ routed,
    Bf16* __restrict__ out,
    int32_t total_rows,
    int32_t hidden_size,
    int32_t shared_inter) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpThreads;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpThreads;
  const int32_t col = static_cast<int32_t>(blockIdx.x) * kWarps + warp;
  const int32_t row_base =
      kExactRows ? 0 : (static_cast<int32_t>(blockIdx.y) * kRows);
  if (col >= hidden_size || (!kExactRows && row_base >= total_rows)) {
    return;
  }

  const uint4* w_vec = reinterpret_cast<const uint4*>(
      w2_weight + static_cast<int64_t>(col) * shared_inter);
  const int32_t vectors = shared_inter / kBf16PerVec;

  float acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    acc[r] = 0.0f;
  }

  for (int32_t v = lane; v < vectors; v += kWarpThreads) {
    float wf[8];
    unpack_bf16x8(w_vec[v], wf);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      const int32_t gr = row_base + r;
      if (kExactRows || gr < total_rows) {
        float xf[8];
        unpack_bf16x8(
            reinterpret_cast<const uint4*>(
                activated + static_cast<int64_t>(gr) * shared_inter)[v],
            xf);
#pragma unroll
        for (int32_t e = 0; e < 8; ++e) {
          acc[r] = fmaf(wf[e], xf[e], acc[r]);
        }
      }
    }
  }

#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const float sum = warp_reduce_sum(acc[r]);
    const int32_t gr = row_base + r;
    if (lane == 0 && (kExactRows || gr < total_rows)) {
      const float scale = sigmoid_f32(__bfloat162float(shared_gate_logits[gr]));
      const float r_val = __bfloat162float(
          routed[static_cast<int64_t>(gr) * hidden_size + col]);
      out[static_cast<int64_t>(gr) * hidden_size + col] =
          __float2bfloat16_rn(fmaf(scale, bf16_round(sum), r_val));
    }
  }
}

// Splits merged [M, stride] = [gate(S) | up(S) | router(E) | sgate(1) | pad]
// into contiguous router_logits [M, E], sgate [M, 1], and activated [M, S]
// (exact BF16 F.silu(gate) * up) in ONE vectorized uint4 pass.
__device__ __forceinline__ uint4 shared_swiglu_vec8(uint4 gate, uint4 up) {
  float gate_values[kBf16PerVec];
  float up_values[kBf16PerVec];
  unpack_bf16x8(gate, gate_values);
  unpack_bf16x8(up, up_values);
#pragma unroll
  for (int32_t item = 0; item < kBf16PerVec; ++item) {
    const float value = gate_values[item];
    gate_values[item] =
        bf16_round(value * sigmoid_f32(value)) * up_values[item];
  }
  return pack_bf16x8(gate_values);
}

constexpr int32_t kRouterExperts = 256;
constexpr int32_t kRouterTopK = 8;

__global__ void __launch_bounds__(64)
    qwen4_moe_split_and_topk_kernel(const Bf16* __restrict__ merged,
                                    const float* __restrict__ router,
                                    float* __restrict__ weights,
                                    int32_t* __restrict__ ids,
                                    Bf16* __restrict__ shared_gate,
                                    Bf16* __restrict__ activated,
                                    int64_t stride,
                                    int64_t shared_inter) {
  const int64_t row = blockIdx.x;
  const int32_t lane = threadIdx.x % kWarpThreads;
  const Bf16* source = merged + row * stride;
  if (threadIdx.x >= kWarpThreads) {
    if (lane == 0) {
      shared_gate[row] =
          source[2 * shared_inter + (router == nullptr ? kRouterExperts : 0)];
    }
    for (int64_t vec = lane; vec < shared_inter / kBf16PerVec;
         vec += kWarpThreads) {
      const uint4 gate = reinterpret_cast<const uint4*>(source)[vec];
      const uint4 up =
          reinterpret_cast<const uint4*>(source + shared_inter)[vec];
      reinterpret_cast<uint4*>(activated + row * shared_inter)[vec] =
          shared_swiglu_vec8(gate, up);
    }
    return;
  }

  float scores[kBf16PerVec];
  if (router == nullptr) {
    unpack_bf16x8(
        reinterpret_cast<const uint4*>(source + 2 * shared_inter)[lane],
        scores);
  } else {
#pragma unroll
    for (int32_t item = 0; item < kBf16PerVec; ++item) {
      scores[item] = router[row * kRouterExperts + lane * kBf16PerVec + item];
    }
  }
  float maximum = scores[0];
#pragma unroll
  for (int32_t item = 1; item < kBf16PerVec; ++item) {
    maximum = fmaxf(maximum, scores[item]);
  }
#pragma unroll
  for (int32_t offset = kWarpThreads / 2; offset > 0; offset >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
  }
  float sum = 0.0f;
#pragma unroll
  for (int32_t item = 0; item < kBf16PerVec; ++item) {
    scores[item] = expf(scores[item] - maximum);
    sum += scores[item];
  }
  const float scale = 1.0f / warp_reduce_sum(sum);
#pragma unroll
  for (int32_t item = 0; item < kBf16PerVec; ++item) {
    scores[item] *= scale;
  }
  float selected[kRouterTopK];
  float selected_sum = 0.0f;
#pragma unroll
  for (int32_t rank = 0; rank < kRouterTopK; ++rank) {
    float best = scores[0];
    int32_t expert = lane * kBf16PerVec;
#pragma unroll
    for (int32_t item = 1; item < kBf16PerVec; ++item) {
      if (scores[item] > best) {
        best = scores[item];
        expert = lane * kBf16PerVec + item;
      }
    }
#pragma unroll
    for (int32_t offset = kWarpThreads / 2; offset > 0; offset >>= 1) {
      const float other = __shfl_xor_sync(0xffffffffu, best, offset);
      const int32_t index = __shfl_xor_sync(0xffffffffu, expert, offset);
      if (other > best || (other == best && index < expert)) {
        best = other;
        expert = index;
      }
    }
    if (lane == 0) {
      ids[row * kRouterTopK + rank] = expert;
      selected[rank] = best;
      selected_sum += best;
    }
#pragma unroll
    for (int32_t item = 0; item < kBf16PerVec; ++item) {
      if (lane * kBf16PerVec + item == expert) {
        scores[item] = -1.0f;
      }
    }
  }
  if (lane == 0) {
    const float inverse = 1.0f / selected_sum;
#pragma unroll
    for (int32_t rank = 0; rank < kRouterTopK; ++rank) {
      weights[row * kRouterTopK + rank] = selected[rank] * inverse;
    }
  }
}

__global__ void __launch_bounds__(kThreads)
    qwen4_moe_split_prefill_vec8_kernel(const Bf16* __restrict__ merged,
                                        Bf16* __restrict__ router_out,
                                        Bf16* __restrict__ sgate_out,
                                        Bf16* __restrict__ act_out,
                                        int32_t rows,
                                        int32_t in_stride,
                                        int32_t num_experts,
                                        int32_t shared_inter) {
  const int32_t act_vecs = shared_inter / kBf16PerVec;
  const int32_t router_vecs = num_experts / kBf16PerVec;
  const int32_t work_vecs = act_vecs + router_vecs;
  const int64_t total_work = static_cast<int64_t>(rows) * work_vecs;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_work) {
    return;
  }
  const int32_t row = static_cast<int32_t>(idx / work_vecs);
  const int32_t v = static_cast<int32_t>(idx % work_vecs);
  const Bf16* src = merged + static_cast<int64_t>(row) * in_stride;

  if (v < act_vecs) {
    const uint4 gate = reinterpret_cast<const uint4*>(src)[v];
    const uint4 up = reinterpret_cast<const uint4*>(src + shared_inter)[v];
    reinterpret_cast<uint4*>(act_out +
                             static_cast<int64_t>(row) * shared_inter)[v] =
        shared_swiglu_vec8(gate, up);
  } else {
    const int32_t rv = v - act_vecs;
    reinterpret_cast<uint4*>(router_out +
                             static_cast<int64_t>(row) * num_experts)[rv] =
        reinterpret_cast<const uint4*>(src + 2 * shared_inter)[rv];
    if (rv == 0) {
      sgate_out[row] = src[2 * shared_inter + num_experts];
    }
  }
}

}  // namespace

torch::Tensor qwen4_moe_permute(const torch::Tensor& hidden,
                                const torch::Tensor& dst_src,
                                int64_t top_k) {
  auto h_c = hidden.contiguous();
  auto idx_c = dst_src.contiguous();
  check_aligned_bf16(h_c, 2, "h_c");
  CHECK_EQ(idx_c.dim(), 1);
  CHECK_EQ(idx_c.scalar_type(), torch::kInt32);
  const int64_t num_assignments = idx_c.size(0);
  const int64_t hidden_size = h_c.size(1);
  CHECK_EQ(hidden_size % kBf16PerVec, 0);

  auto out = torch::empty({num_assignments, hidden_size}, h_c.options());
  if (num_assignments == 0) {
    return out;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(h_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  qwen4_moe_permute_vec8_kernel<<<static_cast<unsigned int>(num_assignments),
                                  kThreads,
                                  0,
                                  stream>>>(
      reinterpret_cast<const Bf16*>(h_c.data_ptr<c10::BFloat16>()),
      idx_c.data_ptr<int32_t>(),
      reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(num_assignments),
      static_cast<int32_t>(top_k),
      static_cast<int32_t>(hidden_size / kBf16PerVec));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

torch::Tensor qwen4_shared_gate_add(const torch::Tensor& shared_out,
                                    const torch::Tensor& gate_logits,
                                    const torch::Tensor& routed) {
  auto s_c = shared_out.contiguous();
  auto g_c = gate_logits.reshape({-1}).contiguous();
  auto r_c = routed.contiguous();
  CHECK_EQ(s_c.dim(), 2);
  CHECK_EQ(r_c.sizes(), s_c.sizes());
  CHECK_EQ(g_c.size(0), s_c.size(0));
  CHECK_EQ(s_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(g_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(r_c.scalar_type(), torch::kBFloat16);
  const int64_t rows = s_c.size(0);
  const int64_t hidden = s_c.size(1);
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK(is_16b_aligned(s_c) && is_16b_aligned(r_c));

  auto out = torch::empty_like(r_c);
  if (rows == 0) {
    return out;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(s_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t vectors_per_row = hidden / kBf16PerVec;
  const int64_t total_vecs = rows * vectors_per_row;
  const int32_t blocks =
      static_cast<int32_t>((total_vecs + kThreads - 1) / kThreads);
  qwen4_shared_gate_add_vec8_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const Bf16*>(s_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(g_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(r_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(vectors_per_row));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
qwen4_moe_router_and_shared_w13(const torch::Tensor& hidden,
                                const torch::Tensor& router_weight,
                                const torch::Tensor& shared_gate_weight,
                                const torch::Tensor& shared_w1_weight,
                                const torch::Tensor& shared_w3_weight) {
  auto h_c = hidden.contiguous();
  auto rw_c = router_weight.contiguous();
  auto sg_c = shared_gate_weight.contiguous();
  auto w1_c = shared_w1_weight.contiguous();
  auto w3_c = shared_w3_weight.contiguous();
  CHECK_EQ(h_c.dim(), 2);
  CHECK_EQ(rw_c.dim(), 2);
  CHECK_EQ(sg_c.dim(), 2);
  CHECK_EQ(w1_c.dim(), 2);
  CHECK_EQ(w3_c.dim(), 2);
  const int64_t rows = h_c.size(0);
  const int64_t k = h_c.size(1);
  const int64_t router_cols = rw_c.size(0);
  const int64_t shared_cols = w1_c.size(0);
  CHECK_EQ(rw_c.size(1), k);
  CHECK_EQ(sg_c.size(0), 1);
  CHECK_EQ(sg_c.size(1), k);
  CHECK_EQ(w1_c.size(1), k);
  CHECK_EQ(w3_c.size(0), shared_cols);
  CHECK_EQ(w3_c.size(1), k);
  CHECK_EQ(k % kBf16PerVec, 0);
  CHECK_EQ(h_c.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(h_c) && is_16b_aligned(rw_c) && is_16b_aligned(sg_c) &&
        is_16b_aligned(w1_c) && is_16b_aligned(w3_c));

  auto router_out = torch::empty({rows, router_cols}, h_c.options());
  auto shared_gate_out = torch::empty({rows, 1}, h_c.options());
  auto activated_out = torch::empty({rows, shared_cols}, h_c.options());
  if (rows == 0) {
    return {router_out, shared_gate_out, activated_out};
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(h_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const auto* h_ptr =
      reinterpret_cast<const Bf16*>(h_c.data_ptr<c10::BFloat16>());
  const auto* rw_ptr =
      reinterpret_cast<const Bf16*>(rw_c.data_ptr<c10::BFloat16>());
  const auto* sg_ptr =
      reinterpret_cast<const Bf16*>(sg_c.data_ptr<c10::BFloat16>());
  const auto* w1_ptr =
      reinterpret_cast<const Bf16*>(w1_c.data_ptr<c10::BFloat16>());
  const auto* w3_ptr =
      reinterpret_cast<const Bf16*>(w3_c.data_ptr<c10::BFloat16>());
  auto* ro_ptr = reinterpret_cast<Bf16*>(router_out.data_ptr<c10::BFloat16>());
  auto* sgo_ptr =
      reinterpret_cast<Bf16*>(shared_gate_out.data_ptr<c10::BFloat16>());
  auto* ao_ptr =
      reinterpret_cast<Bf16*>(activated_out.data_ptr<c10::BFloat16>());

  const int32_t total_units =
      static_cast<int32_t>(router_cols + 1 + shared_cols);
  const unsigned int blocks_x =
      static_cast<unsigned int>((total_units + 3) / 4);
  const int32_t rows_i = static_cast<int32_t>(rows);
  const int32_t k_i = static_cast<int32_t>(k);
  const int32_t rc_i = static_cast<int32_t>(router_cols);
  const int32_t sc_i = static_cast<int32_t>(shared_cols);

#define LAUNCH_MOE_ROUTER_W13(R, FULL)            \
  qwen4_moe_router_and_shared_w13_kernel<R, FULL> \
      <<<grid, 128, 0, stream>>>(h_ptr,           \
                                 rw_ptr,          \
                                 sg_ptr,          \
                                 w1_ptr,          \
                                 w3_ptr,          \
                                 ro_ptr,          \
                                 sgo_ptr,         \
                                 ao_ptr,          \
                                 rows_i,          \
                                 k_i,             \
                                 rc_i,            \
                                 sc_i)

  const dim3 grid(blocks_x, static_cast<unsigned int>((rows + 3) / 4), 1);
  if (rows == 1) {
    LAUNCH_MOE_ROUTER_W13(1, false);
  } else if (rows == 2) {
    LAUNCH_MOE_ROUTER_W13(2, false);
  } else if (k == 2048 && rows % 4 == 0) {
    LAUNCH_MOE_ROUTER_W13(4, true);
  } else {
    LAUNCH_MOE_ROUTER_W13(4, false);
  }
#undef LAUNCH_MOE_ROUTER_W13

  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {router_out, shared_gate_out, activated_out};
}

torch::Tensor qwen4_moe_shared_w2_gate_add(
    const torch::Tensor& activated,
    const torch::Tensor& w2_weight,
    const torch::Tensor& shared_gate_logits,
    const torch::Tensor& routed) {
  auto a_c = activated.contiguous();
  auto w_c = w2_weight.contiguous();
  auto g_c = shared_gate_logits.reshape({-1}).contiguous();
  auto r_c = routed.contiguous();
  check_aligned_bf16(a_c, 2, "a_c");
  check_aligned_bf16(w_c, 2, "w_c");
  CHECK_EQ(r_c.dim(), 2);
  const int64_t rows = a_c.size(0);
  const int64_t shared_inter = a_c.size(1);
  const int64_t hidden = w_c.size(0);
  CHECK_EQ(w_c.size(1), shared_inter);
  CHECK_EQ(r_c.size(0), rows);
  CHECK_EQ(r_c.size(1), hidden);
  CHECK_EQ(g_c.size(0), rows);
  CHECK_EQ(shared_inter % kBf16PerVec, 0);
  CHECK_EQ(g_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(r_c.scalar_type(), torch::kBFloat16);

  auto out = torch::empty_like(r_c);
  if (rows == 0) {
    return out;
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(a_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const auto* a_ptr =
      reinterpret_cast<const Bf16*>(a_c.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>());
  const auto* g_ptr =
      reinterpret_cast<const Bf16*>(g_c.data_ptr<c10::BFloat16>());
  const auto* r_ptr =
      reinterpret_cast<const Bf16*>(r_c.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>());

  const unsigned int blocks_x =
      static_cast<unsigned int>((hidden + kWarps - 1) / kWarps);
  const int32_t rows_i = static_cast<int32_t>(rows);
  const int32_t h_i = static_cast<int32_t>(hidden);
  const int32_t si_i = static_cast<int32_t>(shared_inter);
#define LAUNCH_MOE_W2(R, EXACT)                 \
  qwen4_moe_shared_w2_gate_add_kernel<R, EXACT> \
      <<<grid, kThreads, 0, stream>>>(          \
          a_ptr, w_ptr, g_ptr, r_ptr, o_ptr, rows_i, h_i, si_i)

  if (rows <= 4) {
    const dim3 grid(blocks_x, 1, 1);
    switch (rows) {
      case 1:
        LAUNCH_MOE_W2(1, true);
        break;
      case 2:
        LAUNCH_MOE_W2(2, true);
        break;
      case 3:
        LAUNCH_MOE_W2(3, true);
        break;
      default:
        LAUNCH_MOE_W2(4, true);
        break;
    }
  } else {
    const dim3 grid(blocks_x, static_cast<unsigned int>((rows + 3) / 4), 1);
    LAUNCH_MOE_W2(4, false);
  }
#undef LAUNCH_MOE_W2

  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
qwen4_moe_split_and_topk(const torch::Tensor& merged,
                         int64_t shared_inter,
                         const std::optional<torch::Tensor>& router) {
  CHECK(merged.device().is_privateuseone() && merged.is_contiguous());
  check_aligned_bf16(merged, 2, "merged");
  const int64_t rows = merged.size(0);
  const int64_t stride = merged.size(1);
  CHECK_GT(shared_inter, 0);
  CHECK_EQ(shared_inter % kBf16PerVec, 0);
  CHECK_EQ(stride % kBf16PerVec, 0);
  if (router.has_value()) {
    CHECK_EQ(router->device(), merged.device());
    CHECK(router->is_contiguous() && router->scalar_type() == torch::kFloat32);
    CHECK_EQ(router->dim(), 2);
    CHECK_EQ(router->size(0), rows);
    CHECK_EQ(router->size(1), kRouterExperts);
  }
  CHECK_LE(shared_inter,
           (stride - (router.has_value() ? 0 : kRouterExperts) - 1) / 2);
  CHECK_LE(rows, INT32_MAX);
  auto weights = torch::empty({rows, kRouterTopK},
                              merged.options().dtype(torch::kFloat32));
  auto ids =
      torch::empty({rows, kRouterTopK}, merged.options().dtype(torch::kInt32));
  auto shared_gate = torch::empty({rows, 1}, merged.options());
  auto activated = torch::empty({rows, shared_inter}, merged.options());
  if (rows > 0) {
    const c10::musa::MUSAGuard device_guard(merged.device().index());
    const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
    qwen4_moe_split_and_topk_kernel<<<static_cast<unsigned int>(rows),
                                      64,
                                      0,
                                      stream>>>(
        reinterpret_cast<const Bf16*>(merged.data_ptr<c10::BFloat16>()),
        router.has_value() ? router->data_ptr<float>() : nullptr,
        weights.data_ptr<float>(),
        ids.data_ptr<int32_t>(),
        reinterpret_cast<Bf16*>(shared_gate.data_ptr<c10::BFloat16>()),
        reinterpret_cast<Bf16*>(activated.data_ptr<c10::BFloat16>()),
        stride,
        shared_inter);
    CHECK_EQ(musaGetLastError(), musaSuccess);
  }
  return {weights, ids, shared_gate, activated};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_moe_split_prefill(
    const torch::Tensor& merged,
    int64_t num_experts,
    int64_t shared_inter) {
  auto m_c = merged.contiguous();
  check_aligned_bf16(m_c, 2, "m_c");
  const int64_t rows = m_c.size(0);
  const int64_t in_stride = m_c.size(1);
  CHECK_GE(in_stride, 2 * shared_inter + num_experts + 1);
  CHECK_EQ(in_stride % kBf16PerVec, 0);
  CHECK_EQ(shared_inter % kBf16PerVec, 0);
  CHECK_EQ(num_experts % kBf16PerVec, 0);

  auto router_out = torch::empty({rows, num_experts}, m_c.options());
  auto sgate_out = torch::empty({rows, 1}, m_c.options());
  auto act_out = torch::empty({rows, shared_inter}, m_c.options());
  if (rows == 0) {
    return {router_out, sgate_out, act_out};
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(m_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t work_vecs =
      (shared_inter + num_experts) / static_cast<int64_t>(kBf16PerVec);
  const int64_t total_work = rows * work_vecs;
  const int32_t blocks =
      static_cast<int32_t>((total_work + kThreads - 1) / kThreads);
  qwen4_moe_split_prefill_vec8_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const Bf16*>(m_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(router_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(sgate_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(act_out.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(in_stride),
      static_cast<int32_t>(num_experts),
      static_cast<int32_t>(shared_inter));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {router_out, sgate_out, act_out};
}

}  // namespace xllm::kernel::musa
