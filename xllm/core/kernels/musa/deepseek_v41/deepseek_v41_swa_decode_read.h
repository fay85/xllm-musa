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
#include <vector>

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

// Single-launch batched verification reader across B requests (1..64) with
// per_req_q (1..6) consecutive positions each. Produces contiguous packed rows
// [B * rows_per_req, width], prepared int32 picks [B * per_req_q, padded_stride]
// with per-request row offsets baked in, and commit slots [B * per_req_q].
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_batched(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    const std::vector<torch::Tensor>& compressed_views,
    const std::optional<torch::Tensor>& extra_batched);

// Single-launch batched noncausal draft reader across B requests (1..64).
// Produces packed rows [B * (window + q), width] and prepared int32 picks
// [B * q, padded_stride] with per-request row offsets baked in.
std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_swa_draft_read_batched(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& previous_context,
    int64_t window);

// MATE sparse indices in final int32, padded and masked form.
torch::Tensor deepseek_v41_swa_prefill_sparse_picks(
    const torch::Tensor& positions,
    const std::optional<torch::Tensor>& extra,
    int64_t previous,
    int64_t floor,
    int64_t window,
    int64_t compressed_start,
    int64_t compressed_rows);

// Round 71: base-scalar variant for callers whose positions are exactly
// torch::arange(queries) + base (the eager verify chain materialized that
// tensor with two launches per call). The kernel derives positions[row] =
// base + row in registers — the identical int64 values — and the pick
// arithmetic is otherwise unchanged.
torch::Tensor deepseek_v41_swa_prefill_sparse_picks_from_base(
    int64_t base,
    int64_t queries,
    const torch::Tensor& device_reference,
    const std::optional<torch::Tensor>& extra,
    int64_t floor,
    int64_t window,
    int64_t compressed_start,
    int64_t compressed_rows,
    int64_t pad_columns = 0);

// Round 74 (XLLM_DSV41_VERIFY_DSA_BATCHED): pooled variant — caller-owned
// output slice, caller-controlled (pooled) width, valid slots shifted by
// value_base (the request's segment base in the pooled rows tensor).
void deepseek_v41_swa_prefill_sparse_picks_from_base_offset(
    int64_t base,
    int64_t queries,
    const torch::Tensor& device_reference,
    const std::optional<torch::Tensor>& extra,
    int64_t floor,
    int64_t window,
    int64_t compressed_start,
    int64_t compressed_rows,
    int64_t pad_columns,
    int64_t output_width,
    const torch::Tensor& output,
    int64_t value_base);

}  // namespace xllm::kernel::musa
