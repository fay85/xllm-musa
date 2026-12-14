/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <torch/types.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

namespace xllm::kernel::mlu::bangc {

bool dp_moe_wire_supported(const torch::Tensor& hidden_rows,
                           int64_t hidden_size,
                           int64_t topk,
                           int64_t num_dp_ranks);

// Fuses DP-MoE pre-AllGather quantization (when quantized=true) + packing of
// [hidden(|scale) | reduce_weight | expert_id] + tail zero padding into 1 op.
torch::Tensor pack_dp_moe_wire(const torch::Tensor& shard_hidden,
                               const torch::Tensor& reduce_weight,
                               const torch::Tensor& expert_id,
                               const std::optional<torch::Tensor>& input_smooth,
                               int64_t shard_rows,
                               int64_t hidden_size,
                               int64_t topk,
                               bool quantized,
                               const torch::TensorOptions& wire_options);

// Fuses DP-MoE post-AllGather padding removal (replacing torch::cat) + wire
// unpacking into contiguous (hidden_out, scales_out, reduce_weight, expert_id)
// in 1 op without double-copying hidden_size.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
unpack_dp_moe_wire(const torch::Tensor& gathered,
                   const std::vector<int32_t>& row_tokens,
                   int64_t padded_dp_rows,
                   int64_t hidden_size,
                   int64_t topk,
                   bool quantized,
                   torch::ScalarType hidden_dtype);

// Fuses DP-MoE pre-ReduceScatter scatter-to-padded + zeroing only padding rows
// + optional in-place addition of shared_out on [shared_row_offset,
// +valid_rows) into 1 op (replacing torch::zeros + N*copy_ + add_).
torch::Tensor scatter_pad_and_add_shared(
    const torch::Tensor& routed_out,
    const std::optional<torch::Tensor>& shared_out,
    const std::vector<int32_t>& row_tokens,
    int64_t padded_dp_rows,
    int64_t shared_row_offset);

}  // namespace xllm::kernel::mlu::bangc
