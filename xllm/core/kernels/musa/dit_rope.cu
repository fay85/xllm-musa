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
#include <glog/logging.h>
#include <torch/cuda.h>

#include "core/kernels/musa/dit_rope.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kHeadDim = 128;
constexpr int32_t kPairsPerHead = kHeadDim / 2;
constexpr int32_t kHeadsPerBlock = 4;
constexpr int32_t kThreads = kHeadsPerBlock * kPairsPerHead;

__device__ __forceinline__ __nv_bfloat162 rotate_pair(__nv_bfloat162 input,
                                                      float cosine,
                                                      float sine) {
  const float2 pair = __bfloat1622float2(input);
  // Match the reference's separate FP32 operations before the BF16 store.
  const float even =
      __fsub_rn(__fmul_rn(pair.x, cosine), __fmul_rn(pair.y, sine));
  const float odd =
      __fadd_rn(__fmul_rn(pair.x, sine), __fmul_rn(pair.y, cosine));
  return __floats2bfloat162_rn(even, odd);
}

__global__ void dit_interleaved_rope_kernel(
    const __nv_bfloat162* __restrict__ query,
    const __nv_bfloat162* __restrict__ key,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    __nv_bfloat162* __restrict__ query_out,
    __nv_bfloat162* __restrict__ key_out,
    int32_t heads,
    int64_t query_token_stride,
    int64_t key_token_stride,
    int64_t query_head_stride,
    int64_t key_head_stride) {
  const int64_t token = blockIdx.x;
  const int32_t head =
      blockIdx.y * kHeadsPerBlock + threadIdx.x / kPairsPerHead;
  const int32_t pair = threadIdx.x % kPairsPerHead;
  if (head >= heads) {
    return;
  }
  const float c = cosine[token * kPairsPerHead + pair];
  const float s = sine[token * kPairsPerHead + pair];
  const int64_t output = (token * heads + head) * kPairsPerHead + pair;
  const int64_t q =
      token * query_token_stride + head * query_head_stride + pair;
  const int64_t k = token * key_token_stride + head * key_head_stride + pair;
  query_out[output] = rotate_pair(query[q], c, s);
  key_out[output] = rotate_pair(key[k], c, s);
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> dit_interleaved_rope_bf16(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& cosine,
    const torch::Tensor& sine) {
  CHECK(query.sizes() == key.sizes());
  CHECK_EQ(query.dim(), 4);
  CHECK_EQ(query.size(0), 1);
  CHECK_EQ(query.size(3), kHeadDim);
  CHECK(query.scalar_type() == torch::kBFloat16);
  CHECK(key.scalar_type() == torch::kBFloat16);
  CHECK_EQ(query.stride(3), 1);
  CHECK_EQ(key.stride(3), 1);
  CHECK_EQ(query.stride(1) % 2, 0);
  CHECK_EQ(key.stride(1) % 2, 0);
  CHECK_EQ(query.stride(2) % 2, 0);
  CHECK_EQ(key.stride(2) % 2, 0);
  CHECK(cosine.sizes() == torch::IntArrayRef({query.size(1), kPairsPerHead}));
  CHECK(sine.sizes() == cosine.sizes());
  CHECK(cosine.is_contiguous() && sine.is_contiguous());
  auto query_out = torch::empty(query.sizes(), query.options());
  auto key_out = torch::empty(key.sizes(), key.options());
  const int32_t heads = static_cast<int32_t>(query.size(2));
  const dim3 grid(query.size(1), (heads + kHeadsPerBlock - 1) / kHeadsPerBlock);
  const at::cuda::OptionalCUDAGuard guard(query.device());
  dit_interleaved_rope_kernel<<<grid,
                                kThreads,
                                0,
                                at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat162*>(query.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat162*>(key.data_ptr<c10::BFloat16>()),
      cosine.data_ptr<float>(),
      sine.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat162*>(query_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__nv_bfloat162*>(key_out.data_ptr<c10::BFloat16>()),
      heads,
      query.stride(1) / 2,
      key.stride(1) / 2,
      query.stride(2) / 2,
      key.stride(2) / 2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {std::move(query_out), std::move(key_out)};
}

}  // namespace xllm::kernel::musa
