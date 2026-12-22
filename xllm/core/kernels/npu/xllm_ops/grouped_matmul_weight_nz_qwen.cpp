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

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"

namespace xllm::kernel::npu {

std::optional<torch::Tensor> grouped_matmul_weight_nz_qwen(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    const torch::Tensor& counts) {
  // Qwen3.5-35B-A3B, EP2, 16 tokens x top-8. Counts are per expert,
  // not cumulative offsets. Never read their values back during capture.
  if (x.device().type() != c10::DeviceType::PrivateUse1 ||
      x.device() != weight.device() || x.device() != counts.device() ||
      x.dim() != 2 || x.size(0) != 128 || weight.dim() != 3 ||
      weight.size(0) != 128 || weight.size(1) != x.size(1) ||
      !((x.size(1) == 2048 && weight.size(2) == 1024) ||
        (x.size(1) == 512 && weight.size(2) == 2048)) ||
      counts.dim() != 1 || counts.numel() != weight.size(0) ||
      x.scalar_type() != at::kBFloat16 ||
      weight.scalar_type() != at::kBFloat16 ||
      counts.scalar_type() != at::kLong || !x.is_contiguous() ||
      !counts.is_contiguous() || !weight.is_contiguous() ||
      at_npu::native::custom_ops::get_npu_format(weight) !=
          ACL_FORMAT_FRACTAL_NZ) {
    return std::nullopt;
  }
  static const bool kAvailable =
      aclnn::detail::get_op_api_func_addr(
          "aclnnGroupedMatmulWeightNzQwenGetWorkspaceSize") != nullptr &&
      aclnn::detail::get_op_api_func_addr("aclnnGroupedMatmulWeightNzQwen") !=
          nullptr;
  if (!kAvailable) {
    return std::nullopt;
  }
  auto out = at::empty({x.size(0), weight.size(2)}, x.options());
  const at::Tensor unused;
  // The routing op gives per-expert counts, including zero for empty experts.
  int64_t split_item = 2;
  int64_t group_type = 0;
  int64_t group_list_type = 1;
  int64_t act_type = 0;
  EXEC_NPU_CMD(aclnnGroupedMatmulWeightNzQwen,
               x,
               weight,
               unused,
               unused,
               unused,
               unused,
               unused,
               unused,
               counts,
               split_item,
               group_type,
               group_list_type,
               act_type,
               out);
  return out;
}

}  // namespace xllm::kernel::npu
