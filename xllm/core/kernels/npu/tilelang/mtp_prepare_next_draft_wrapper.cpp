/* Copyright 2026 The xLLM Authors.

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

#include <c10/core/DeviceType.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <limits>

#include "core/kernels/npu/tilelang/dispatch_registry.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"

namespace xllm::kernel::npu::tilelang {
namespace {

#include "mtp_prepare_next_draft/registry.inc"
}  // namespace

std::optional<MtpDraftPrefix> try_prepare_mtp_prefix(
    const torch::Tensor& tokens,
    const torch::Tensor& hidden,
    const torch::Tensor& placeholder,
    const torch::Tensor& positions,
    const torch::Tensor& kv_lengths,
    const torch::Tensor& block_tables,
    int32_t block_size) {
  const auto batch_size = tokens.size(/*dim=*/0);
  const auto hidden_size = hidden.size(/*dim=*/-1);
  const auto device = tokens.device();
  constexpr auto kMaxOffset = std::numeric_limits<int32_t>::max();
  if (!block_tables.defined() || block_tables.dim() != 2 ||
      block_tables.size(/*dim=*/0) != batch_size ||
      block_tables.size(/*dim=*/1) == 0 || block_tables.numel() > kMaxOffset ||
      block_tables.scalar_type() != torch::kInt ||
      (tokens.scalar_type() != torch::kLong &&
       tokens.scalar_type() != torch::kInt) ||
      (hidden.scalar_type() != torch::kFloat16 &&
       hidden.scalar_type() != torch::kBFloat16) ||
      hidden.numel() > kMaxOffset || hidden_size % 16 != 0 ||
      placeholder.numel() != hidden_size ||
      placeholder.scalar_type() != hidden.scalar_type() ||
      positions.scalar_type() != torch::kInt ||
      kv_lengths.scalar_type() != torch::kInt) {
    return std::nullopt;
  }
  for (const auto* tensor : {&tokens,
                             &hidden,
                             &placeholder,
                             &positions,
                             &kv_lengths,
                             &block_tables}) {
    if (tensor->device() != device || !tensor->is_contiguous()) {
      return std::nullopt;
    }
  }
  const auto* kernel = find_mtp_prepare_next_draft_kernel_entry(
      make_mtp_prepare_next_draft_specialization(MtpPrepareNextDraftTokenBytes{
          static_cast<int32_t>(tokens.element_size())}));
  CHECK(kernel != nullptr) << available_mtp_prepare_next_draft_variant_keys();
  const auto num_tokens = tokens.numel();
  const auto options = tokens.options().dtype(/*dtype=*/torch::kInt);
  MtpDraftPrefix output{
      torch::empty({num_tokens}, options),
      torch::empty({num_tokens, hidden_size}, hidden.options()),
      torch::empty({num_tokens}, options),
      torch::empty({num_tokens}, options),
      torch::empty({num_tokens}, options)};
  kernel->fn(static_cast<uint8_t*>(tokens.data_ptr()),
             static_cast<uint8_t*>(hidden.data_ptr()),
             static_cast<uint8_t*>(placeholder.data_ptr()),
             static_cast<uint8_t*>(positions.data_ptr()),
             static_cast<uint8_t*>(kv_lengths.data_ptr()),
             static_cast<uint8_t*>(block_tables.data_ptr()),
             static_cast<uint8_t*>(output.token_ids.data_ptr()),
             static_cast<uint8_t*>(output.embeddings.data_ptr()),
             static_cast<uint8_t*>(output.positions.data_ptr()),
             static_cast<uint8_t*>(output.kv_seq_lens.data_ptr()),
             static_cast<uint8_t*>(output.cache_slots.data_ptr()),
             static_cast<int32_t>(batch_size),
             static_cast<int32_t>(tokens.size(/*dim=*/1)),
             static_cast<int32_t>(hidden_size),
             static_cast<int32_t>(block_tables.size(/*dim=*/1)),
             block_size,
             c10_npu::getCurrentNPUStream(device.index()).stream());
  return output;
}
}  // namespace xllm::kernel::npu::tilelang
