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
#pragma once

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "kernels/mlu/bangc/src/common/qsa_types.h"

namespace xllm::kernel::mlu::bangc {

// The caller owns all storage, including graph-capture allocator lifetimes.
// Offsets are relative to data_ptr(), which already includes storage_offset().
inline int64_t tensor_span_bytes(const torch::Tensor& tensor) {
  if (tensor.numel() == 0) {
    return 0;
  }
  int64_t last_element = 0;
  for (int64_t axis = 0; axis < tensor.dim(); ++axis) {
    const int64_t stride = tensor.stride(axis);
    CHECK_GE(stride, 0);
    const int64_t extent = std::max<int64_t>(0, tensor.size(axis) - 1);
    CHECK(stride == 0 ||
          extent <=
              (std::numeric_limits<int64_t>::max() - last_element) / stride);
    last_element += extent * stride;
  }
  CHECK_LE(last_element,
           (std::numeric_limits<int64_t>::max() - tensor.element_size()) /
               tensor.element_size());
  return last_element * tensor.element_size() + tensor.element_size();
}

inline View qsa_tensor_view(const torch::Tensor& tensor) {
  CHECK_LE(tensor.dim(), 4);
  const int64_t span = tensor_span_bytes(tensor);
  View result{tensor.data_ptr(),
              {},
              tensor.scalar_type() == torch::kInt64,
              span == 0 || span - 1 <= std::numeric_limits<uint32_t>::max()};
  for (int64_t axis = 0; axis < tensor.dim(); ++axis) {
    CHECK_GE(tensor.stride(axis), 0);
    result.stride[axis] = tensor.stride(axis);
  }
  return result;
}

}  // namespace xllm::kernel::mlu::bangc
