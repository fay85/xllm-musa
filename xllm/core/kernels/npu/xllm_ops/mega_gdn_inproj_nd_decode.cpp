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

std::optional<torch::Tensor> mega_gdn_inproj_nd_decode(
    const torch::Tensor& hidden,
    const torch::Tensor& w_qkvz,
    const torch::Tensor& w_ba,
    const torch::Tensor& conv_weight,
    torch::Tensor& conv_state,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& ssm_state,
    const torch::Tensor& read_indices,
    const torch::Tensor& write_indices,
    const torch::Tensor& norm_weight,
    bool fla_ssm_state_layout) {
  // Only the rank-local, unpacked Qwen3.5 projections are supported. Decide
  // before launching the kernel: a successful call mutates both state caches.
  if (hidden.dim() != 2 || conv_state.dim() != 3 || hidden.size(0) < 1 ||
      hidden.size(0) > 32 || hidden.size(1) != 2048 || conv_state.size(0) < 1 ||
      conv_state.size(0) > 4096 ||
      hidden.device().type() != c10::DeviceType::PrivateUse1) {
    return std::nullopt;
  }
  const int64_t batch = hidden.size(0);
  const int64_t slots = conv_state.size(0);
  const auto matches = [&](const torch::Tensor& tensor,
                           torch::ScalarType dtype,
                           torch::IntArrayRef shape) {
    return tensor.device() == hidden.device() &&
           tensor.scalar_type() == dtype && tensor.sizes().equals(shape) &&
           tensor.is_contiguous();
  };
  if (!matches(hidden, torch::kBFloat16, {batch, 2048}) ||
      !matches(w_qkvz, torch::kBFloat16, {6144, 2048}) ||
      !matches(w_ba, torch::kBFloat16, {32, 2048}) ||
      !matches(conv_weight, torch::kBFloat16, {4, 4096}) ||
      !matches(conv_state, torch::kBFloat16, {slots, 3, 4096}) ||
      !matches(a_log, torch::kFloat32, {16}) ||
      !matches(dt_bias, torch::kFloat32, {16}) ||
      !matches(ssm_state, torch::kFloat32, {slots, 16, 128, 128}) ||
      !matches(read_indices, torch::kInt32, {batch}) ||
      !matches(write_indices, torch::kInt32, {batch}) ||
      !matches(norm_weight, torch::kBFloat16, {128}) ||
      at_npu::native::custom_ops::get_npu_format(w_qkvz) != ACL_FORMAT_ND ||
      at_npu::native::custom_ops::get_npu_format(w_ba) != ACL_FORMAT_ND) {
    return std::nullopt;
  }
  static const bool kAvailable =
      aclnn::detail::get_op_api_func_addr(
          "aclnnMegaGdnInprojNdDecodeGetWorkspaceSize") != nullptr &&
      aclnn::detail::get_op_api_func_addr("aclnnMegaGdnInprojNdDecode") !=
          nullptr;
  if (!kAvailable) {
    return std::nullopt;
  }
  torch::Tensor out = torch::empty({batch, 16, 128}, hidden.options());
  EXEC_NPU_CMD(aclnnMegaGdnInprojNdDecode,
               hidden,
               w_qkvz,
               w_ba,
               conv_weight,
               conv_state,
               a_log,
               dt_bias,
               ssm_state,
               read_indices,
               write_indices,
               norm_weight,
               fla_ssm_state_layout,
               conv_state,
               ssm_state,
               out);
  return out;
}

}  // namespace xllm::kernel::npu
