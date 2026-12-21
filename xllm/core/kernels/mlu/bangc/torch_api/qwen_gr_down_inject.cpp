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
#include <framework/core/MLUStream.h>

#include <limits>

#include "kernels/mlu/bangc/include/qwen_gr.h"
#include "kernels/mlu/bangc/torch_api/common/gr_tensor.h"

namespace xllm::kernel::mlu::bangc {
namespace {
constexpr int64_t kChannels = 10240;
constexpr int64_t kDownRows = 320;
constexpr int64_t kInjectRows = 4;
}  // namespace

torch::Tensor pack_gr_down_inject(const torch::Tensor& down,
                                  const torch::Tensor& inject) {
  if (!down.device().is_privateuseone() ||
      down.scalar_type() != torch::kBFloat16 ||
      inject.device() != down.device() ||
      inject.scalar_type() != down.scalar_type() ||
      down.sizes() != torch::IntArrayRef({kDownRows, kChannels}) ||
      inject.sizes() != torch::IntArrayRef({kInjectRows, kChannels})) {
    return {};
  }
  const torch::DeviceGuard guard(down.device());
  if (gr_core_count() != 32) {
    return {};
  }
  return torch::cat({down, inject}, /*dim=*/0);
}

std::tuple<torch::Tensor, torch::Tensor> gr_down_inject(
    const torch::Tensor& normed,
    const torch::Tensor& packed) {
  CHECK(normed.device().is_privateuseone() &&
        packed.device() == normed.device());
  CHECK(normed.scalar_type() == torch::kBFloat16 &&
        packed.scalar_type() == normed.scalar_type());
  CHECK(normed.dim() == 2 && normed.size(1) == kChannels &&
        normed.is_contiguous());
  CHECK(packed.sizes() ==
            torch::IntArrayRef({kDownRows + kInjectRows, kChannels}) &&
        packed.is_contiguous());
  const torch::DeviceGuard guard(normed.device());
  const int64_t rows = normed.size(0);
  CHECK_LE(rows, std::numeric_limits<int32_t>::max());
  auto low = torch::empty({rows, kDownRows}, normed.options());
  auto a = torch::empty({rows, kInjectRows}, normed.options());
  if (rows > 0) {
    launch_gr_down_inject(torch_mlu::getCurMLUStream(),
                          normed.data_ptr(),
                          packed.data_ptr(),
                          low.data_ptr(),
                          a.data_ptr(),
                          rows);
  }
  return {low, a};
}
}  // namespace xllm::kernel::mlu::bangc
