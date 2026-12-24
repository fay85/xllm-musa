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

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kMultiPtrCopyMaxTensors = 128;
constexpr int32_t kMultiPtrCopyThreads = 256;

struct MultiPtrCopyTable {
  uint64_t ptrs[kMultiPtrCopyMaxTensors];
};

template <bool Pack>
__global__ void multi_ptr_copy_u128_kernel(MultiPtrCopyTable table,
                                           uint4* __restrict__ packed,
                                           int64_t vec_per_item) {
  const int32_t item = static_cast<int32_t>(blockIdx.y);
  uint4* item_ptr = reinterpret_cast<uint4*>(table.ptrs[item]);
  uint4* packed_item = packed + static_cast<int64_t>(item) * vec_per_item;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (; idx < vec_per_item; idx += stride) {
    if constexpr (Pack) {
      packed_item[idx] = item_ptr[idx];
    } else {
      item_ptr[idx] = packed_item[idx];
    }
  }
}

template <bool Pack>
bool launch_multi_tensor_copy_bytes(const std::vector<torch::Tensor>& tensors,
                                    const torch::Tensor& packed) {
  const size_t n = tensors.size();
  if (n == 0 || n > static_cast<size_t>(kMultiPtrCopyMaxTensors)) {
    return false;
  }
  const int64_t bytes_per_item = static_cast<int64_t>(tensors[0].nbytes());
  if (bytes_per_item <= 0 || (bytes_per_item % 16) != 0 ||
      !packed.is_contiguous() ||
      static_cast<int64_t>(packed.nbytes()) <
          bytes_per_item * static_cast<int64_t>(n) ||
      (reinterpret_cast<uintptr_t>(packed.data_ptr()) % 16) != 0) {
    return false;
  }
  const torch::Device dev = packed.device();
  MultiPtrCopyTable table{};
  for (size_t i = 0; i < n; ++i) {
    const torch::Tensor& t = tensors[i];
    if (!t.defined() || !t.is_contiguous() || t.device() != dev ||
        static_cast<int64_t>(t.nbytes()) != bytes_per_item ||
        (reinterpret_cast<uintptr_t>(t.data_ptr()) % 16) != 0) {
      return false;
    }
    table.ptrs[i] = reinterpret_cast<uint64_t>(t.data_ptr());
  }
  const int64_t vec_per_item = bytes_per_item / 16;
  const int64_t target_blocks_per_item = std::max<int64_t>(
      1,
      std::min<int64_t>(
          32,
          (vec_per_item + kMultiPtrCopyThreads - 1) / kMultiPtrCopyThreads));
  const dim3 grid(static_cast<uint32_t>(target_blocks_per_item),
                  static_cast<uint32_t>(n));
  const XLLMDeviceGuard device_guard(dev);
  multi_ptr_copy_u128_kernel<Pack>
      <<<grid, kMultiPtrCopyThreads, 0, current_musa_stream(dev)>>>(
          table, reinterpret_cast<uint4*>(packed.data_ptr()), vec_per_item);
  check_musa_kernel_launch(Pack ? "multi_ptr_pack_u128"
                                : "multi_ptr_unpack_u128");
  return true;
}

}  // namespace

bool multi_tensor_pack_bytes(const std::vector<torch::Tensor>& srcs,
                             torch::Tensor& packed_dst) {
  return launch_multi_tensor_copy_bytes</*Pack=*/true>(srcs, packed_dst);
}

bool multi_tensor_unpack_bytes(const torch::Tensor& packed_src,
                               const std::vector<torch::Tensor>& dsts) {
  return launch_multi_tensor_copy_bytes</*Pack=*/false>(dsts, packed_src);
}

}  // namespace xllm::kernel::musa
