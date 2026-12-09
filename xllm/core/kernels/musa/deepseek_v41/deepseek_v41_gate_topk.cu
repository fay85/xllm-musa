/* Copyright 2026 The xLLM Authors.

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
#include <torch/utils.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>

#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

__device__ __forceinline__ float v41_score(float x) {
  // Evaluate sqrt(softplus(x)) as a fused function. Below -20, the
  // omitted correction is < 1e-9 relative; exp(x/2) avoids rounding the
  // intermediate exp(x) to a subnormal before taking its square root.
  if (x < -20.0f) {
    return expf(x * 0.5f);
  }
  return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ bool prefer_candidate(float score,
                                                 int32_t id,
                                                 float best,
                                                 int32_t best_id) {
  if (id == INT32_MAX) {
    return false;
  }
  if (best_id == INT32_MAX) {
    return true;
  }
  if (isnan(score) != isnan(best)) {
    return isnan(score);
  }
  return score > best ||
         ((score == best || (isnan(score) && isnan(best))) && id < best_id);
}

// Reuse the donor V4 warp-selection organization, generalized to 384
// experts and per-token modality bias. Recover weights from ORIGINAL logits
// rather than subtracting correction bias (which loses small scores).
template <int32_t Slots>
__global__ void v41_gate_kernel(const float* logits,
                                const float* bias,
                                float* weights,
                                int64_t* indices,
                                int64_t tokens,
                                int32_t experts,
                                int32_t topk,
                                bool per_token_bias,
                                bool normalize,
                                float scale) {
  const int32_t lane = threadIdx.x;
  const int64_t token = static_cast<int64_t>(blockIdx.x) * 4 + threadIdx.y;
  if (token >= tokens) {
    return;
  }
  const float* row_bias = bias + (per_token_bias ? token * experts : 0);
  float scores[Slots];
  bool eligible[Slots];
#pragma unroll
  for (int32_t i = 0; i < Slots; ++i) {
    const int32_t id = i * 32 + lane;
    eligible[i] = id < experts;
    scores[i] = id < experts
                    ? v41_score(logits[token * experts + id]) + row_bias[id]
                    : -INFINITY;
  }
  float total = 0.0f;
  for (int32_t selected = 0; selected < topk; ++selected) {
    int32_t best_id = INT32_MAX;
    float best = -INFINITY;
#pragma unroll
    for (int32_t i = 0; i < Slots; ++i) {
      const int32_t id = eligible[i] ? i * 32 + lane : INT32_MAX;
      if (prefer_candidate(scores[i], id, best, best_id)) {
        best = scores[i];
        best_id = id;
      }
    }
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      const float other = __shfl_xor_sync(0xffffffffu, best, offset, 32);
      const int32_t other_id =
          __shfl_xor_sync(0xffffffffu, best_id, offset, 32);
      if (prefer_candidate(other, other_id, best, best_id)) {
        best = other;
        best_id = other_id;
      }
    }
    if (lane == 0) {
      const float original = v41_score(logits[token * experts + best_id]);
      indices[token * topk + selected] = best_id;
      weights[token * topk + selected] = original;
      total += original;
    }
    if (lane == best_id % 32) {
      eligible[best_id / 32] = false;
    }
  }
  if (lane == 0) {
    for (int32_t selected = 0; selected < topk; ++selected) {
      const int64_t at = token * topk + selected;
      float weight = weights[at];
      if (normalize && topk > 1) {
        weight /= total + 1.0e-20f;
      }
      weights[at] = weight * scale;
    }
  }
}

// Small verify batches benefit from parallelizing the expert dimension, as in
// SGLang's MUSA fused gate. Keep v41_score, tie breaking, and the serial sum of
// selected unbiased scores identical to the existing warp-per-token path.
// One CTA owns each token; every expert has one thread (unused lanes invalid).
template <int32_t Threads>
__global__ void v41_gate_block_kernel(const float* logits,
                                      const float* bias,
                                      float* weights,
                                      int64_t* indices,
                                      int32_t experts,
                                      int32_t topk,
                                      bool per_token_bias,
                                      bool normalize,
                                      float scale) {
  constexpr int32_t kWarps = Threads / 32;
  __shared__ float warp_scores[kWarps];
  __shared__ int32_t warp_ids[kWarps];
  __shared__ int32_t selected_id;
  __shared__ float original_scores[Threads];
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid % 32;
  const int32_t warp = tid / 32;
  const int64_t token = blockIdx.x;
  const float* row_logits = logits + token * experts;
  const float* row_bias = bias + (per_token_bias ? token * experts : 0);
  bool eligible = tid < experts;
  const float original = eligible ? v41_score(row_logits[tid]) : 0.0f;
  original_scores[tid] = original;
  const float score = eligible ? original + row_bias[tid] : -INFINITY;
  float total = 0.0f;
  for (int32_t selected = 0; selected < topk; ++selected) {
    float best = score;
    int32_t best_id = eligible ? tid : INT32_MAX;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      const float other = __shfl_xor_sync(0xffffffffu, best, offset, 32);
      const int32_t other_id =
          __shfl_xor_sync(0xffffffffu, best_id, offset, 32);
      if (prefer_candidate(other, other_id, best, best_id)) {
        best = other;
        best_id = other_id;
      }
    }
    if (lane == 0) {
      warp_scores[warp] = best;
      warp_ids[warp] = best_id;
    }
    __syncthreads();
    if (warp == 0) {
      best = lane < kWarps ? warp_scores[lane] : -INFINITY;
      best_id = lane < kWarps ? warp_ids[lane] : INT32_MAX;
#pragma unroll
      for (int32_t offset = 16; offset > 0; offset /= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, best, offset, 32);
        const int32_t other_id =
            __shfl_xor_sync(0xffffffffu, best_id, offset, 32);
        if (prefer_candidate(other, other_id, best, best_id)) {
          best = other;
          best_id = other_id;
        }
      }
      if (lane == 0) {
        selected_id = best_id;
        // Reuse the unbiased score, never subtract correction bias. The first
        // CTA barrier also publishes every thread's original_scores entry.
        const float original = original_scores[best_id];
        indices[token * topk + selected] = best_id;
        weights[token * topk + selected] = original;
        total += original;
      }
    }
    __syncthreads();
    eligible = eligible && tid != selected_id;
    // The next iteration's first CTA barrier ensures all selected_id reads
    // finish before warp 0 can publish a different selected expert.
  }
  if (tid == 0) {
    for (int32_t selected = 0; selected < topk; ++selected) {
      const int64_t at = token * topk + selected;
      float weight = weights[at];
      if (normalize && topk > 1) {
        weight /= total + 1.0e-20f;
      }
      weights[at] = weight * scale;
    }
  }
}

// Canonicalize numeric ties before packing the score and its stable ID.
__device__ __forceinline__ uint64_t route_key(float score, int32_t expert) {
  constexpr uint32_t kSign = 0x80000000u;
  constexpr uint32_t kMaxExpert = 511u;
  uint32_t encoded;
  if (isnan(score)) {
    encoded = UINT32_MAX;
  } else {
    const uint32_t bits = score == 0.0f ? 0u : __float_as_uint(score);
    encoded = (bits & kSign) ? ~bits : (bits ^ kSign);
  }
  return (static_cast<uint64_t>(encoded) << 9) | (kMaxExpert - expert);
}

__device__ __forceinline__ uint64_t route_shuffle_xor(uint64_t value,
                                                      int32_t offset) {
  const uint32_t lo =
      __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(value), offset, 32);
  const uint32_t hi = __shfl_xor_sync(
      0xffffffffu, static_cast<uint32_t>(value >> 32), offset, 32);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

// First keep six sorted candidates per warp. One warp then merges those
// sorted lists. A single CTA barrier publishes the candidates and their
// unbiased scores.
__global__ void v41_gate_merge_six_kernel(const float* logits,
                                          const float* bias,
                                          float* weights,
                                          int64_t* indices,
                                          bool per_token_bias,
                                          bool normalize,
                                          float scale) {
  constexpr int32_t kExperts = 384;
  constexpr int32_t kWarps = kExperts / 32;
  constexpr int32_t kRoutes = 6;
  const int32_t expert = threadIdx.x;
  const int32_t lane = expert % 32;
  const int32_t warp = expert / 32;
  const int64_t token = blockIdx.x;
  const float original = v41_score(logits[token * kExperts + expert]);
  const float* row_bias = bias + (per_token_bias ? token * kExperts : 0);
  uint64_t key = route_key(original + row_bias[expert], expert);
  __shared__ uint64_t warp_keys[kRoutes][kWarps];
  __shared__ float original_scores[kExperts];
  original_scores[expert] = original;
#pragma unroll
  for (int32_t width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int32_t offset = width / 2; offset != 0; offset /= 2) {
      const uint64_t peer = route_shuffle_xor(key, offset);
      const bool keep_max = ((lane & width) == 0) == ((lane & offset) == 0);
      key = keep_max == (key > peer) ? key : peer;
    }
  }
  if (lane < kRoutes) {
    warp_keys[lane][warp] = key;
  }
  __syncthreads();
  if (warp != 0) {
    return;
  }
  int32_t used = 0;
  float total = 0.0f;
  float selected_scores[kRoutes];
#pragma unroll
  for (int32_t rank = 0; rank < kRoutes; ++rank) {
    uint64_t best = lane < kWarps ? warp_keys[used][lane] : 0;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      const uint64_t peer = route_shuffle_xor(best, offset);
      best = best > peer ? best : peer;
    }
    const int32_t id = 511 - static_cast<int32_t>(best & 511u);
    if (lane == 0) {
      indices[token * kRoutes + rank] = id;
      selected_scores[rank] = original_scores[id];
      total += selected_scores[rank];
    }
    used += static_cast<int32_t>(id / 32 == lane);
  }
  if (lane == 0) {
#pragma unroll
    for (int32_t rank = 0; rank < kRoutes; ++rank) {
      float weight = selected_scores[rank];
      if (normalize) {
        weight /= total + 1.0e-20f;
      }
      weights[token * kRoutes + rank] = weight * scale;
    }
  }
}

template <int32_t Slots>
void launch_gate(const torch::Tensor& logits,
                 const torch::Tensor& bias,
                 torch::Tensor& weights,
                 torch::Tensor& indices,
                 int64_t topk,
                 bool normalize,
                 double scale) {
  const dim3 grid(static_cast<uint32_t>((logits.size(0) + 3) / 4));
  const dim3 block(32, 4);
  v41_gate_kernel<Slots>
      <<<grid, block, 0, current_musa_stream(logits.device())>>>(
          logits.data_ptr<float>(),
          bias.data_ptr<float>(),
          weights.data_ptr<float>(),
          indices.data_ptr<int64_t>(),
          logits.size(0),
          static_cast<int32_t>(logits.size(1)),
          static_cast<int32_t>(topk),
          bias.dim() == 2,
          normalize,
          static_cast<float>(scale));
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_gate_topk(
    const torch::Tensor& logits,
    const torch::Tensor& bias,
    int64_t topk,
    bool normalize,
    double scale) {
  CHECK(logits.defined() && bias.defined());
  CHECK(logits.device().type() == torch::kPrivateUse1);
  CHECK_EQ(logits.device(), bias.device());
  CHECK_EQ(logits.scalar_type(), torch::kFloat32);
  CHECK_EQ(bias.scalar_type(), torch::kFloat32);
  CHECK_EQ(logits.dim(), 2);
  CHECK(bias.dim() == 1 || bias.dim() == 2);
  CHECK_EQ(bias.size(-1), logits.size(1));
  if (bias.dim() == 2) {
    CHECK_EQ(bias.size(0), logits.size(0));
  }
  CHECK(logits.is_contiguous() && bias.is_contiguous());
  CHECK_GT(logits.size(1), 0);
  CHECK_LE(logits.size(1), 1024);
  CHECK_GT(topk, 0);
  CHECK_LE(topk, logits.size(1));
  CHECK(std::isfinite(scale));
  torch::DeviceGuard guard(logits.device());
  torch::Tensor weights =
      torch::empty({logits.size(0), topk}, logits.options());
  torch::Tensor ids = torch::empty({logits.size(0), topk},
                                   logits.options().dtype(torch::kInt64));
  if (logits.size(0) == 0) {
    return {weights, ids};
  }
  const bool block_gate =
      util::get_bool_env("XLLM_DSV41_PARALLEL_GATE_TOPK", false);
  // W8A_GATE_128 (env-gated up to XLLM_DSV41_W10_MAX_M=256)
  static const int64_t w10_max_m_gt = util::get_int_env("XLLM_DSV41_W10_MAX_M", 128);
  const bool merge_routes =
      block_gate && logits.size(0) > 1 && logits.size(0) <= w10_max_m_gt &&
      logits.size(1) == 384 && topk == 6 &&
      util::get_bool_env("XLLM_DSV41_VERIFY_MERGE_GATE_ROUTES", false);
  if (merge_routes) {
    v41_gate_merge_six_kernel<<<dim3(static_cast<uint32_t>(logits.size(0))),
                                dim3(384),
                                0,
                                current_musa_stream(logits.device())>>>(
        logits.data_ptr<float>(),
        bias.data_ptr<float>(),
        weights.data_ptr<float>(),
        ids.data_ptr<int64_t>(),
        bias.dim() == 2,
        normalize,
        static_cast<float>(scale));
    LOG_FIRST_N(INFO, 1) << "Native V4.1 merges six verify gate routes: rows="
                         << logits.size(0);
  } else if (block_gate && logits.size(0) <= w10_max_m_gt && logits.size(1) <= 512) {
    v41_gate_block_kernel<512><<<dim3(static_cast<uint32_t>(logits.size(0))),
                                 dim3(512),
                                 0,
                                 current_musa_stream(logits.device())>>>(
        logits.data_ptr<float>(),
        bias.data_ptr<float>(),
        weights.data_ptr<float>(),
        ids.data_ptr<int64_t>(),
        static_cast<int32_t>(logits.size(1)),
        static_cast<int32_t>(topk),
        bias.dim() == 2,
        normalize,
        static_cast<float>(scale));
  } else if (logits.size(1) <= 128) {
    launch_gate<4>(logits, bias, weights, ids, topk, normalize, scale);
  } else if (logits.size(1) <= 256) {
    launch_gate<8>(logits, bias, weights, ids, topk, normalize, scale);
  } else if (logits.size(1) <= 384) {
    launch_gate<12>(logits, bias, weights, ids, topk, normalize, scale);
  } else if (logits.size(1) <= 512) {
    launch_gate<16>(logits, bias, weights, ids, topk, normalize, scale);
  } else {
    launch_gate<32>(logits, bias, weights, ids, topk, normalize, scale);
  }
  check_musa_kernel_launch("deepseek_v41_gate_topk");
  return {weights, ids};
}

// Wave 5D-4: Bit-exact 384-thread 1-barrier bitonic-merge top-6 with inline vision_bias!
namespace {
template <typename IdType, typename LogitT = float>
__global__ void v41_gate_merge_six_vbias_kernel(
    const LogitT* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ vision_bias,
    const IdType* __restrict__ input_ids,
    int64_t image_token_id,
    float* __restrict__ weights,
    int64_t* __restrict__ indices,
    bool normalize,
    float scale) {
  constexpr int32_t kExperts = 384;
  constexpr int32_t kWarps = kExperts / 32;
  constexpr int32_t kRoutes = 6;
  const int32_t expert = threadIdx.x;
  const int32_t lane = expert % 32;
  const int32_t warp = expert / 32;
  const int64_t token = blockIdx.x;
  const bool use_vis = (vision_bias != nullptr && input_ids != nullptr &&
                        static_cast<int64_t>(input_ids[token]) == image_token_id);
  const float* row_bias = use_vis ? vision_bias : bias;
  const float lval = static_cast<float>(logits[token * kExperts + expert]);
  const float original = v41_score(lval);
  uint64_t key = route_key(original + row_bias[expert], expert);
  __shared__ uint64_t warp_keys[kRoutes][kWarps];
  __shared__ float original_scores[kExperts];
  original_scores[expert] = original;
#pragma unroll
  for (int32_t width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int32_t offset = width / 2; offset != 0; offset /= 2) {
      const uint64_t peer = route_shuffle_xor(key, offset);
      const bool keep_max = ((lane & width) == 0) == ((lane & offset) == 0);
      key = keep_max == (key > peer) ? key : peer;
    }
  }
  if (lane < kRoutes) {
    warp_keys[lane][warp] = key;
  }
  __syncthreads();
  if (warp != 0) {
    return;
  }
  int32_t used = 0;
  float total = 0.0f;
  float selected_scores[kRoutes];
#pragma unroll
  for (int32_t rank = 0; rank < kRoutes; ++rank) {
    uint64_t best = lane < kWarps ? warp_keys[used][lane] : 0;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      const uint64_t peer = route_shuffle_xor(best, offset);
      best = best > peer ? best : peer;
    }
    const int32_t id = 511 - static_cast<int32_t>(best & 511u);
    if (lane == 0) {
      indices[token * kRoutes + rank] = id;
      selected_scores[rank] = original_scores[id];
      total += selected_scores[rank];
    }
    used += static_cast<int32_t>(id / 32 == lane);
  }
  if (lane == 0) {
#pragma unroll
    for (int32_t rank = 0; rank < kRoutes; ++rank) {
      float weight = selected_scores[rank];
      if (normalize) {
        weight /= total + 1.0e-20f;
      }
      weights[token * kRoutes + rank] = weight * scale;
    }
  }
}
}  // namespace

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_gate_topk_vbias(
    const torch::Tensor& logits,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    int64_t topk,
    bool normalize,
    double scale) {
  const torch::Tensor lc = logits.contiguous();
  const torch::Tensor bc = bias.contiguous();
  const bool has_vis = vision_bias.defined() && input_ids.defined();
  if (lc.size(1) == 384 && topk == 6 && lc.size(0) > 0 &&
      (lc.scalar_type() == torch::kFloat32 || lc.scalar_type() == torch::kBFloat16)) {
    const torch::Tensor vbc = has_vis ? vision_bias.contiguous() : torch::Tensor{};
    const torch::Tensor idc = has_vis ? input_ids.contiguous() : torch::Tensor{};
    torch::DeviceGuard guard(lc.device());
    torch::Tensor weights = torch::empty({lc.size(0), 6}, lc.options().dtype(torch::kFloat32));
    torch::Tensor ids = torch::empty({lc.size(0), 6}, lc.options().dtype(torch::kInt64));
    const float* vb_ptr = has_vis ? vbc.data_ptr<float>() : nullptr;
    const auto stream = current_musa_stream(lc.device());
    auto launch_t = [&](auto tag) {
      using LT = decltype(tag);
      if (!has_vis) {
        v41_gate_merge_six_vbias_kernel<int64_t, LT><<<dim3(static_cast<uint32_t>(lc.size(0))), dim3(384), 0, stream>>>(
            lc.data_ptr<LT>(), bc.data_ptr<float>(), nullptr, nullptr, image_token_id,
            weights.data_ptr<float>(), ids.data_ptr<int64_t>(), normalize, static_cast<float>(scale));
      } else if (idc.scalar_type() == torch::kInt32) {
        v41_gate_merge_six_vbias_kernel<int32_t, LT><<<dim3(static_cast<uint32_t>(lc.size(0))), dim3(384), 0, stream>>>(
            lc.data_ptr<LT>(), bc.data_ptr<float>(), vb_ptr, idc.data_ptr<int32_t>(), image_token_id,
            weights.data_ptr<float>(), ids.data_ptr<int64_t>(), normalize, static_cast<float>(scale));
      } else {
        v41_gate_merge_six_vbias_kernel<int64_t, LT><<<dim3(static_cast<uint32_t>(lc.size(0))), dim3(384), 0, stream>>>(
            lc.data_ptr<LT>(), bc.data_ptr<float>(), vb_ptr, idc.data_ptr<int64_t>(), image_token_id,
            weights.data_ptr<float>(), ids.data_ptr<int64_t>(), normalize, static_cast<float>(scale));
      }
    };
    if (lc.scalar_type() == torch::kBFloat16) {
      launch_t(c10::BFloat16{});
    } else {
      launch_t(float{});
    }
    check_musa_kernel_launch("deepseek_v41_gate_topk_vbias");
    return {weights, ids};
  }
  torch::Tensor eff_bias = bc;
  if (has_vis) {
    eff_bias = torch::where(
        input_ids.reshape({-1, 1}).eq(image_token_id), vision_bias, bc).contiguous();
  }
  return deepseek_v41_gate_topk(lc, eff_bias, topk, normalize, scale);
}

// ============================================================================
// Wave 5W-3: 1-Kernel Fused Gate BF16 GEMV + TopK-6 + Vbias (48 CTAs x 8 warps)
// ============================================================================
namespace {

template <int MFixed, typename IdType>
__global__ void __launch_bounds__(256)
w5w_fused_gate_gemv_topk6_kernel(const __mt_bfloat16* __restrict__ X,
                                 const __mt_bfloat16* __restrict__ W,
                                 const float* __restrict__ bias,
                                 const float* __restrict__ vision_bias,
                                 const IdType* __restrict__ input_ids,
                                 int64_t image_token_id,
                                 uint64_t* __restrict__ scratch_keys,   // [MFixed, 384]
                                 float* __restrict__ scratch_orig,      // [MFixed, 384]
                                 uint32_t* __restrict__ done_cnt,       // [1]
                                 float* __restrict__ out_weights,       // [MFixed, 6]
                                 int64_t* __restrict__ out_indices,     // [MFixed, 6]
                                 int32_t K,
                                 bool normalize,
                                 float scale) {
  const int32_t warp = threadIdx.x >> 5;
  const int32_t lane = threadIdx.x & 31;
  const int32_t expert = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  const int32_t k_v8 = K >> 3;
  const uint4* w_ptr = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(expert) * K);

  float acc[MFixed];
#pragma unroll
  for (int m = 0; m < MFixed; ++m) acc[m] = 0.0f;

  for (int32_t kv = lane; kv < k_v8; kv += 32) {
    const uint4 wv = __ldg(w_ptr + kv);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wf[j * 2 + 0] = __uint_as_float((ww[j] & 0xffffu) << 16);
      wf[j * 2 + 1] = __uint_as_float(ww[j] & 0xffff0000u);
    }
#pragma unroll
    for (int m = 0; m < MFixed; ++m) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K) + kv);
      const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[m] = fmaf(__uint_as_float((xw[j] & 0xffffu) << 16), wf[j * 2 + 0], acc[m]);
        acc[m] = fmaf(__uint_as_float(xw[j] & 0xffff0000u), wf[j * 2 + 1], acc[m]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < MFixed; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    if (lane == 0) {
      const bool use_vis = (vision_bias != nullptr && input_ids != nullptr &&
                            static_cast<int64_t>(input_ids[m]) == image_token_id);
      const float b = use_vis ? vision_bias[expert] : bias[expert];
      const float orig = v41_score(v);
      scratch_orig[m * 384 + expert] = orig;
      scratch_keys[m * 384 + expert] = route_key(orig + b, expert);
    }
  }

  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    const uint32_t arrived = atomicAdd(done_cnt, 1u) + 1u;
    s_is_last = (arrived == gridDim.x) ? 1 : 0;
    if (s_is_last) *done_cnt = 0u;
  }
  __syncthreads();
  if (!s_is_last) return;

  // Last block: warp m (0..MFixed-1) selects exact Top-6 from 384 keys in registers!
  if (warp < MFixed) {
    const volatile uint64_t* row_keys = scratch_keys + warp * 384;
    const volatile float* row_orig = scratch_orig + warp * 384;
    uint64_t my_keys[12];
#pragma unroll
    for (int j = 0; j < 12; ++j) {
      my_keys[j] = row_keys[j * 32 + lane];
    }
    float selected[6];
    float total = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 6; ++rank) {
      uint64_t best = my_keys[0];
#pragma unroll
      for (int j = 1; j < 12; ++j) {
        if (my_keys[j] > best) best = my_keys[j];
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const uint64_t peer = route_shuffle_xor(best, off);
        if (peer > best) best = peer;
      }
#pragma unroll
      for (int j = 0; j < 12; ++j) {
        if (my_keys[j] == best) my_keys[j] = 0ull;
      }
      if (lane == 0) {
        const int32_t id = 511 - static_cast<int32_t>(best & 511u);
        out_indices[warp * 6 + rank] = id;
        const float sc = row_orig[id];
        selected[rank] = sc;
        total += sc;
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int rank = 0; rank < 6; ++rank) {
        float w = selected[rank];
        if (normalize) w /= total + 1.0e-20f;
        out_weights[warp * 6 + rank] = w * scale;
      }
    }
  }
}

struct W5wGateScratch {
  torch::Tensor keys;   // [6, 384] int64
  torch::Tensor orig;   // [6, 384] float32
  torch::Tensor cnt;    // [1] int32 (zero-initialized)
};

W5wGateScratch& get_w5w_gate_scratch(const torch::Device& dev) {
  static W5wGateScratch per_dev[16];
  const int idx = dev.index() >= 0 && dev.index() < 16 ? dev.index() : 0;
  auto& s = per_dev[idx];
  if (!s.keys.defined()) {
    auto opts = torch::TensorOptions().device(dev);
    s.keys = torch::empty({6, 384}, opts.dtype(torch::kInt64));
    s.orig = torch::empty({6, 384}, opts.dtype(torch::kFloat32));
    s.cnt = torch::zeros({1}, opts.dtype(torch::kInt32));
  }
  return s;
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_w5w_fused_gate_gemv_topk6(
    const torch::Tensor& input,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale) {
  const torch::Tensor xc = input.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const torch::Tensor bc = bias.contiguous();
  const bool has_vis = vision_bias.defined() && input_ids.defined();
  const torch::Tensor vbc = has_vis ? vision_bias.contiguous() : torch::Tensor{};
  const torch::Tensor idc = has_vis ? input_ids.contiguous() : torch::Tensor{};
  const int64_t M = xc.size(0);
  const int32_t K = static_cast<int32_t>(xc.size(1));
  torch::DeviceGuard guard(xc.device());
  auto& sc = get_w5w_gate_scratch(xc.device());
  torch::Tensor out_w = torch::empty({M, 6}, xc.options().dtype(torch::kFloat32));
  torch::Tensor out_i = torch::empty({M, 6}, xc.options().dtype(torch::kInt64));
  const auto stream = current_musa_stream(xc.device());
  const __mt_bfloat16* x_ptr = reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr());
  const __mt_bfloat16* w_ptr = reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr());
  const float* b_ptr = bc.data_ptr<float>();
  const float* vb_ptr = has_vis ? vbc.data_ptr<float>() : nullptr;
  uint64_t* sk = reinterpret_cast<uint64_t*>(sc.keys.data_ptr<int64_t>());
  float* so = sc.orig.data_ptr<float>();
  uint32_t* dc = reinterpret_cast<uint32_t*>(sc.cnt.data_ptr<int32_t>());
  const float sf = static_cast<float>(scale);

  auto launch = [&](auto m_tag) {
    constexpr int kM = decltype(m_tag)::value;
    if (!has_vis) {
      w5w_fused_gate_gemv_topk6_kernel<kM, int64_t><<<48, 256, 0, stream>>>(
          x_ptr, w_ptr, b_ptr, nullptr, nullptr, image_token_id,
          sk, so, dc, out_w.data_ptr<float>(), out_i.data_ptr<int64_t>(), K, normalize, sf);
    } else if (idc.scalar_type() == torch::kInt32) {
      w5w_fused_gate_gemv_topk6_kernel<kM, int32_t><<<48, 256, 0, stream>>>(
          x_ptr, w_ptr, b_ptr, vb_ptr, idc.data_ptr<int32_t>(), image_token_id,
          sk, so, dc, out_w.data_ptr<float>(), out_i.data_ptr<int64_t>(), K, normalize, sf);
    } else {
      w5w_fused_gate_gemv_topk6_kernel<kM, int64_t><<<48, 256, 0, stream>>>(
          x_ptr, w_ptr, b_ptr, vb_ptr, idc.data_ptr<int64_t>(), image_token_id,
          sk, so, dc, out_w.data_ptr<float>(), out_i.data_ptr<int64_t>(), K, normalize, sf);
    }
  };
  switch (M) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    default: CHECK(false) << "w5w fused gate M=" << M;
  }
  check_musa_kernel_launch("deepseek_v41_w5w_fused_gate_gemv_topk6");
  return {out_w, out_i};
}
}  // namespace xllm::kernel::musa
