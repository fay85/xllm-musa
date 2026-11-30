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

#include "device_guard.h"
#include <torch/cuda.h>

#include <cmath>
#include <cstdint>

#include "kernels/cuda/cuda_ops_api.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kHashTopkThreads = 128;

__device__ __forceinline__ float stable_softplus(float x) {
  if (x > 20.0f) {
    return x;
  }
  if (x < -20.0f) {
    return expf(x);
  }
  return log1pf(expf(x));
}

template <typename InputIdT, typename Tid2eidT>
__global__ void moe_hash_sqrtsoftplus_topk_kernel(
    const float* __restrict__ x,
    const InputIdT* __restrict__ input_ids,
    const Tid2eidT* __restrict__ tid2eid,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t topk,
    float route_scale,
    float eps) {
  const int64_t token = blockIdx.x;
  const int32_t tx = threadIdx.x;
  extern __shared__ float selected_scores[];

  if (token >= num_tokens) {
    return;
  }

  const int64_t input_id = static_cast<int64_t>(input_ids[token]);
  if (tx < topk) {
    const int64_t expert =
        static_cast<int64_t>(tid2eid[input_id * topk + tx]);
    float score = 0.0f;
    if (expert >= 0 && expert < num_experts) {
      const float logit = x[token * num_experts + expert];
      score = sqrtf(fmaxf(stable_softplus(logit), 0.0f));
    }
    selected_scores[tx] = score;
    topk_ids[token * topk + tx] = static_cast<int32_t>(expert);
  }
  __syncthreads();

  if (tx == 0) {
    float denom = 0.0f;
    for (int64_t i = 0; i < topk; ++i) {
      denom += selected_scores[i];
    }
    denom = fmaxf(denom, eps);
    for (int64_t i = 0; i < topk; ++i) {
      topk_weights[token * topk + i] =
          selected_scores[i] / denom * route_scale;
    }
  }
}

template <typename InputIdT, typename Tid2eidT>
void launch_moe_hash_sqrtsoftplus_topk(
    const torch::Tensor& x,
    const torch::Tensor& input_ids,
    const torch::Tensor& tid2eid,
    torch::Tensor& topk_weights,
    torch::Tensor& topk_ids,
    double routed_scaling_factor,
    double eps) {
  const int64_t num_tokens = x.size(0);
  const int64_t num_experts = x.size(1);
  const int64_t topk = tid2eid.size(1);
  const dim3 grid(static_cast<unsigned int>(num_tokens));
  const dim3 block(kHashTopkThreads);
  const size_t smem = static_cast<size_t>(topk) * sizeof(float);
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  moe_hash_sqrtsoftplus_topk_kernel<InputIdT, Tid2eidT>
      <<<grid, block, smem, stream>>>(
          x.data_ptr<float>(),
          input_ids.data_ptr<InputIdT>(),
          tid2eid.data_ptr<Tid2eidT>(),
          topk_weights.data_ptr<float>(),
          topk_ids.data_ptr<int32_t>(),
          num_tokens,
          num_experts,
          topk,
          static_cast<float>(routed_scaling_factor),
          static_cast<float>(eps));
}

void dispatch_moe_hash_sqrtsoftplus_topk(
    const torch::Tensor& x,
    const torch::Tensor& input_ids,
    const torch::Tensor& tid2eid,
    torch::Tensor& topk_weights,
    torch::Tensor& topk_ids,
    double routed_scaling_factor,
    double eps) {
  if (input_ids.scalar_type() == torch::kInt32 &&
      tid2eid.scalar_type() == torch::kInt32) {
    launch_moe_hash_sqrtsoftplus_topk<int32_t, int32_t>(
        x, input_ids, tid2eid, topk_weights, topk_ids,
        routed_scaling_factor, eps);
  } else if (input_ids.scalar_type() == torch::kInt32 &&
             tid2eid.scalar_type() == torch::kInt64) {
    launch_moe_hash_sqrtsoftplus_topk<int32_t, int64_t>(
        x, input_ids, tid2eid, topk_weights, topk_ids,
        routed_scaling_factor, eps);
  } else if (input_ids.scalar_type() == torch::kInt64 &&
             tid2eid.scalar_type() == torch::kInt32) {
    launch_moe_hash_sqrtsoftplus_topk<int64_t, int32_t>(
        x, input_ids, tid2eid, topk_weights, topk_ids,
        routed_scaling_factor, eps);
  } else if (input_ids.scalar_type() == torch::kInt64 &&
             tid2eid.scalar_type() == torch::kInt64) {
    launch_moe_hash_sqrtsoftplus_topk<int64_t, int64_t>(
        x, input_ids, tid2eid, topk_weights, topk_ids,
        routed_scaling_factor, eps);
  } else {
    CHECK(false) << "moe_gating_top_k_hash expects input_ids and tid2eid to "
                    "be int32 or int64.";
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> moe_gating_top_k_hash(
    const torch::Tensor& x,
    int64_t k,
    const c10::optional<torch::Tensor>& bias,
    const c10::optional<torch::Tensor>& input_ids,
    const c10::optional<torch::Tensor>& tid2eid,
    int64_t k_group,
    int64_t group_count,
    double routed_scaling_factor,
    double eps,
    int64_t group_select_mode,
    int64_t renorm,
    int64_t norm_type,
    bool out_flag,
    const std::optional<torch::Tensor>& topk_weights_output,
    const std::optional<torch::Tensor>& topk_ids_output) {
  CHECK(x.defined()) << "moe_gating_top_k_hash expects x.";
  CHECK(input_ids.has_value() && input_ids.value().defined())
      << "MUSA hash gating requires input_ids.";
  CHECK(tid2eid.has_value() && tid2eid.value().defined())
      << "MUSA hash gating requires tid2eid.";
  CHECK(!bias.has_value() || !bias.value().defined())
      << "MUSA hash gating path does not apply correction bias.";
  CHECK_EQ(norm_type, 2)
      << "MUSA hash gating currently supports sqrtsoftplus only.";
  CHECK_EQ(k_group, 1) << "MUSA hash gating expects k_group == 1.";
  CHECK_EQ(group_count, 1) << "MUSA hash gating expects group_count == 1.";
  CHECK_EQ(group_select_mode, 1)
      << "MUSA hash gating expects group_select_mode == 1.";
  CHECK(!out_flag) << "MUSA hash gating does not materialize score_out.";
  (void)renorm;

  auto x_2d = x.reshape({-1, x.size(-1)}).contiguous();
  CHECK_EQ(x_2d.scalar_type(), torch::kFloat32)
      << "MUSA hash gating expects fp32 router logits.";
  CHECK_EQ(x_2d.dim(), 2) << "MUSA hash gating expects x as [T, E].";

  auto input_ids_flat = input_ids.value().reshape({-1}).contiguous();
  auto tid2eid_contig = tid2eid.value().contiguous();
  CHECK_EQ(input_ids_flat.numel(), x_2d.size(0))
      << "MUSA hash gating input_ids token count mismatch.";
  CHECK_EQ(tid2eid_contig.dim(), 2)
      << "MUSA hash gating tid2eid must be [vocab, topk].";
  CHECK_EQ(tid2eid_contig.size(1), k)
      << "MUSA hash gating tid2eid topk mismatch.";
  CHECK_GT(k, 0) << "MUSA hash gating requires k > 0.";
  CHECK_LE(k, kHashTopkThreads)
      << "MUSA hash gating supports topk <= " << kHashTopkThreads;
  CHECK_EQ(input_ids_flat.device(), x_2d.device())
      << "MUSA hash gating input_ids device mismatch.";
  CHECK_EQ(tid2eid_contig.device(), x_2d.device())
      << "MUSA hash gating tid2eid device mismatch.";

  const XLLMOptionalDeviceGuard device_guard(device_of(x_2d));
  torch::Tensor topk_weights;
  if (topk_weights_output.has_value() &&
      topk_weights_output.value().defined()) {
    topk_weights = topk_weights_output.value();
    CHECK_EQ(topk_weights.sizes(), torch::IntArrayRef({x_2d.size(0), k}));
    CHECK_EQ(topk_weights.scalar_type(), torch::kFloat32);
    CHECK_EQ(topk_weights.device(), x_2d.device());
    CHECK(topk_weights.is_contiguous());
  } else {
    topk_weights = torch::empty({x_2d.size(0), k},
                                x_2d.options().dtype(torch::kFloat32));
  }
  torch::Tensor topk_ids;
  if (topk_ids_output.has_value() && topk_ids_output.value().defined()) {
    topk_ids = topk_ids_output.value();
    CHECK_EQ(topk_ids.sizes(), torch::IntArrayRef({x_2d.size(0), k}));
    CHECK_EQ(topk_ids.scalar_type(), torch::kInt32);
    CHECK_EQ(topk_ids.device(), x_2d.device());
    CHECK(topk_ids.is_contiguous());
  } else {
    topk_ids = torch::empty({x_2d.size(0), k},
                            x_2d.options().dtype(torch::kInt32));
  }
  if (x_2d.size(0) > 0) {
    dispatch_moe_hash_sqrtsoftplus_topk(x_2d,
                                        input_ids_flat,
                                        tid2eid_contig,
                                        topk_weights,
                                        topk_ids,
                                        routed_scaling_factor,
                                        eps);
  }
  return std::make_tuple(topk_weights, topk_ids, torch::Tensor());
}

}  // namespace xllm::kernel::cuda
