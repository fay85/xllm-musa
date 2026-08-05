/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// Adapted from the MUSA schedule-overlap token replacement in the
// custom-allreduce donor checkout.  Keep the operation on the current device
// stream so decode does not round-trip placeholder indices through the CPU.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

#include <cstdint>

#include "kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kReplaceTokenThreads = 256;

__global__ void replace_token_kernel(int32_t* __restrict__ dst,
                                     const int64_t* __restrict__ src,
                                     int64_t dst_count,
                                     int64_t src_count) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= dst_count) {
    return;
  }

  const int32_t value = dst[index];
  if (value >= 0) {
    return;
  }

  const int64_t source_index = -static_cast<int64_t>(value) - 1;
  if (source_index < src_count) {
    dst[index] = static_cast<int32_t>(src[source_index]);
  }
}

}  // namespace

bool replace_token(torch::Tensor& dst,
                   const torch::Tensor& src,
                   void* explicit_stream) {
  const bool supported = dst.defined() && src.defined() &&
                         dst.scalar_type() == torch::kInt32 &&
                         src.scalar_type() == torch::kInt64 &&
                         dst.device() == src.device() &&
                         !dst.device().is_cpu() && dst.is_contiguous() &&
                         src.is_contiguous();
  if (!supported) {
    return false;
  }

  const int64_t dst_count = dst.numel();
  if (dst_count == 0) {
    return true;
  }

  const at::cuda::OptionalCUDAGuard device_guard(dst.device());
  const int32_t blocks = static_cast<int32_t>(
      (dst_count + kReplaceTokenThreads - 1) / kReplaceTokenThreads);
  const cudaStream_t stream =
      explicit_stream != nullptr
          ? reinterpret_cast<cudaStream_t>(explicit_stream)
          : c10::cuda::getCurrentCUDAStream().stream();
  replace_token_kernel<<<blocks, kReplaceTokenThreads, 0, stream>>>(
      dst.data_ptr<int32_t>(),
      src.data_ptr<int64_t>(),
      dst_count,
      src.numel());
  return true;
}

}  // namespace xllm::kernel::musa
