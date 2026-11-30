/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0 Unless required by applicable law or
agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
or implied. See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace xllm::kernel::musa {

// DSpark queries attend to all proposed rows, not a causal prefix. The
// previous-context scalar is device-resident so graph replay can update it.
// Returns chronological rows and per-query picks without modifying the cache.
std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_swa_draft_read(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& previous_context,
    int64_t window);

// Read-only q1 construction. Returns chronological rows, sparse picks, and
// the physical commit slot; the caller must run attention before writing KV.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_decode_read(const torch::Tensor& cache,
                             const torch::Tensor& current_kv,
                             const torch::Tensor& table,
                             const torch::Tensor& positions,
                             int64_t window,
                             const std::optional<torch::Tensor>& compressed,
                             const std::optional<torch::Tensor>& extra);

// Read-only causal verification block (1..6 consecutive positions). The
// returned slots preserve negative scheduler padding for masked scatter.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read(const torch::Tensor& cache,
                             const torch::Tensor& current_kv,
                             const torch::Tensor& table,
                             const torch::Tensor& positions,
                             int64_t window,
                             const std::optional<torch::Tensor>& compressed,
                             const std::optional<torch::Tensor>& extra);

// MATE sparse indices in final int32, padded and masked form.
torch::Tensor deepseek_v41_swa_prefill_sparse_picks(
    const torch::Tensor& positions,
    const std::optional<torch::Tensor>& extra,
    int64_t previous,
    int64_t floor,
    int64_t window,
    int64_t compressed_start,
    int64_t compressed_rows);

}  // namespace xllm::kernel::musa
