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

// Fused MoE combine kernel — weighted sum in one pass.
// Replaces: torch::zeros + view + multiply + sum.
//
// This follows SGLang's apply_shuffle_mul_sum shape: for each token, reduce
// the top-k expert rows after multiplying by router weights. xLLM's caller has
// already scattered expert outputs into token-major flat order, so no extra
// permutation is needed here.
//
// Grid:  num_tokens (N) blocks
// Block: vectorized chunks along hidden dim

#include <c10/cuda/CUDAGuard.h>

#include <algorithm>

#include "device_utils.cuh"
#include "kernels/cuda/cuda_ops_api.h"

namespace xllm::kernel::cuda {

constexpr int32_t kCombineBlockSize = 256;

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kCombineBlockSize) moe_combine_kernel(
    const scalar_t* __restrict__ gemm2,       // [N*topk, H] flat-index-ordered
    const float* __restrict__ reduce_weight,  // [N, topk]
    scalar_t* __restrict__ output,            // [N, H]
    int64_t N,
    int32_t topk,
    int64_t H) {
  int64_t token_id = blockIdx.x;  // 0 .. N-1
  if (token_id >= N) return;

  constexpr int32_t kVecSize = 16 / sizeof(scalar_t);
  const int32_t tid = threadIdx.x;
  const int32_t stride = blockDim.x;
  const int64_t vec_cols = H / kVecSize;

  for (int64_t vec_idx = tid; vec_idx < vec_cols; vec_idx += stride) {
    const int64_t h_base = vec_idx * kVecSize;
    float acc[kVecSize];
#pragma unroll
    for (int32_t i = 0; i < kVecSize; ++i) {
      acc[i] = 0.0f;
    }

    for (int32_t k = 0; k < topk; ++k) {
      const int64_t flat_idx = token_id * topk + k;
      const float w = reduce_weight[flat_idx];
      const scalar_t* row = gemm2 + flat_idx * H + h_base;
#pragma unroll
      for (int32_t i = 0; i < kVecSize; ++i) {
        acc[i] += w * static_cast<float>(row[i]);
      }
    }

    scalar_t* out = output + token_id * H + h_base;
#pragma unroll
    for (int32_t i = 0; i < kVecSize; ++i) {
      out[i] = static_cast<scalar_t>(acc[i]);
    }
  }

  const int64_t remainder_start = vec_cols * kVecSize;
  for (int64_t h = remainder_start + tid; h < H; h += stride) {
    float acc = 0.0f;
    for (int32_t k = 0; k < topk; ++k) {
      const int64_t flat_idx = token_id * topk + k;
      acc += reduce_weight[flat_idx] *
             static_cast<float>(gemm2[flat_idx * H + h]);
    }
    output[token_id * H + h] = static_cast<scalar_t>(acc);
  }
}

// ---- Host-side orchestrator ----
torch::Tensor moe_combine_result(
    const torch::Tensor& gemm2,          // [N*topk, H] flat-index-ordered
    const torch::Tensor& reduce_weight,  // [N, topk] float or same as gemm2
    int64_t N,
    int32_t topk) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int64_t H = gemm2.size(1);
  auto dtype = gemm2.scalar_type();

  auto output = torch::empty({N, H}, gemm2.options());
  auto rw = reduce_weight;
  if (rw.device() != gemm2.device() ||
      rw.scalar_type() != torch::kFloat32) {
    rw = rw.to(gemm2.device(), torch::kFloat32);
  }
  if (!rw.is_contiguous()) {
    rw = rw.contiguous();
  }
  int32_t block_size = static_cast<int32_t>(
      std::min<int64_t>(kCombineBlockSize, std::max<int64_t>(1, H / 8)));

  if (dtype == torch::kFloat16) {
    moe_combine_kernel<c10::Half>
        <<<N, block_size, 0, stream>>>(gemm2.data_ptr<c10::Half>(),
                                       rw.data_ptr<float>(),
                                       output.data_ptr<c10::Half>(),
                                       N,
                                       topk,
                                       H);
  } else if (dtype == torch::kBFloat16) {
    moe_combine_kernel<c10::BFloat16>
        <<<N, block_size, 0, stream>>>(gemm2.data_ptr<c10::BFloat16>(),
                                       rw.data_ptr<float>(),
                                       output.data_ptr<c10::BFloat16>(),
                                       N,
                                       topk,
                                       H);
  } else {
    moe_combine_kernel<float>
        <<<N, block_size, 0, stream>>>(gemm2.data_ptr<float>(),
                                       rw.data_ptr<float>(),
                                       output.data_ptr<float>(),
                                       N,
                                       topk,
                                       H);
  }

  return output;
}

}  // namespace xllm::kernel::cuda
