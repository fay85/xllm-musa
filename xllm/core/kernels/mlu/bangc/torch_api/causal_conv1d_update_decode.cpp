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

#include "kernels/mlu/bangc/include/causal_conv1d_update_decode.h"

#include <framework/core/MLUStream.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <limits>

#include "kernels/mlu/bangc/src/causal_conv1d_update_decode/launch.h"
#include "kernels/mlu/bangc/torch_api/tensor_checks.h"

namespace xllm::kernel::mlu {

namespace {
bool has_broadcast_stride(const torch::Tensor& tensor) {
  for (int64_t axis = 0; axis < tensor.dim(); ++axis) {
    if (tensor.size(axis) > 1 && tensor.stride(axis) == 0) {
      return true;
    }
  }
  return false;
}
}  // namespace

bool bangc_causal_conv1d_update_decode(
    const torch::Tensor& x,
    torch::Tensor& conv_state,
    const torch::Tensor& weight,
    const torch::Tensor& indices,
    const torch::Tensor& query,
    const torch::Tensor& accepted,
    const std::optional<torch::Tensor>& bias,
    bool activation,
    int32_t seqlen,
    int32_t pad_slot,
    const std::optional<torch::Tensor>& block_idx_last_scheduled_token,
    const std::optional<torch::Tensor>& initial_state_idx,
    torch::Tensor& out) {
  if (!bangc::detail::check_tensor(x, torch::kBFloat16) ||
      (x.dim() != 2 && x.dim() != 3) || has_broadcast_stride(x) || seqlen < 1 ||
      seqlen > bangc::kMaxTokens || bias.has_value() || !activation ||
      block_idx_last_scheduled_token.has_value() ||
      initial_state_idx.has_value()) {
    return false;
  }
  const auto device = x.device();
  if (!bangc::detail::check_tensor(weight, torch::kBFloat16, device) ||
      weight.dim() != 2 || weight.size(1) != 4 ||
      has_broadcast_stride(weight) ||
      !bangc::detail::check_tensor(
          conv_state, torch::kBFloat16, device, false) ||
      conv_state.dim() != 3 ||
      (indices.defined() &&
       (!bangc::detail::check_tensor(indices, torch::kInt32, device) ||
        indices.dim() != 1)) ||
      (!query.defined() && accepted.defined())) {
    return false;
  }
  const bool is_varlen = query.defined();
  if (!indices.defined() && (is_varlen || x.size(0) > conv_state.size(0))) {
    return false;
  }
  const int64_t batch = indices.defined() ? indices.numel() : x.size(0);
  const int64_t dim = x.size(1);
  // Extra rows belong to the slot allocation, not the history to overwrite.
  const int64_t required_rows = accepted.defined() ? seqlen + 2 : 3;
  if (batch < 1 || batch > std::numeric_limits<int32_t>::max() || dim < 1 ||
      dim > std::numeric_limits<int32_t>::max() || weight.size(0) != dim ||
      conv_state.size(1) != dim || conv_state.size(2) < required_rows ||
      conv_state.stride(0) < required_rows * dim || conv_state.stride(1) != 1 ||
      conv_state.stride(2) != dim ||
      required_rows * dim > std::numeric_limits<int32_t>::max() ||
      x.numel() > std::numeric_limits<int32_t>::max() ||
      weight.numel() > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  if (is_varlen) {
    if (x.dim() != 2 ||
        !bangc::detail::check_tensor(query, torch::kInt32, device) ||
        query.dim() != 1 || query.numel() != batch + 1 ||
        (accepted.defined() &&
         (!bangc::detail::check_tensor(accepted, torch::kInt32, device) ||
          accepted.dim() != 1 || accepted.numel() != batch))) {
      return false;
    }
  } else if (x.dim() != 3 || x.size(0) != batch || x.size(2) != seqlen) {
    return false;
  }
  const torch::DeviceGuard guard(device);
  // Packed decode zeroes padded and unscheduled rows inside the kernel.
  out = torch::empty_like(x);
  const cnrtRet_t status = bangc::launch_causal_conv1d_update_decode(
      torch_mlu::getCurMLUStream(),
      x.const_data_ptr(),
      weight.const_data_ptr(),
      conv_state.mutable_data_ptr(),
      out.mutable_data_ptr(),
      indices.defined() ? indices.const_data_ptr<int32_t>() : nullptr,
      is_varlen ? query.const_data_ptr<int32_t>() : nullptr,
      accepted.defined() ? accepted.const_data_ptr<int32_t>() : nullptr,
      static_cast<int32_t>(batch),
      static_cast<int32_t>(dim),
      seqlen,
      {conv_state.size(0), conv_state.stride(0), conv_state.size(2)},
      is_varlen ? static_cast<int32_t>(x.size(0)) : seqlen,
      pad_slot,
      is_varlen ? 0 : static_cast<int32_t>(x.stride(0)),
      static_cast<int32_t>(x.stride(1)),
      static_cast<int32_t>(x.stride(is_varlen ? 0 : 2)));
  CHECK_EQ(status, cnrtSuccess);
  return true;
}

}  // namespace xllm::kernel::mlu
