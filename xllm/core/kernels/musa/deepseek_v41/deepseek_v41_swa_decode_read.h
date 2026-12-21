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
// [B * rows_per_req, width], prepared int32 picks [B * per_req_q,
// padded_stride] with per-request row offsets baked in, and commit slots [B *
// per_req_q].
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_batched(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    const std::vector<torch::Tensor>& compressed_views,
    const std::optional<torch::Tensor>& extra_batched);

// Each packed Q6 request has four main rows and two continuation rows.
// When compressed selections are used, pass two key views per request
// (main and continuation), including the same view twice for a linear tail.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_tree(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    const std::vector<torch::Tensor>& compressed_views,
    const std::optional<torch::Tensor>& extra_batched);

// Refresh the window and Q6 keys of a previous tree read in place. The caller
// must retain the same request positions, window and compressed selections.
// Returns fresh commit slots. Compressed rows and sparse picks stay valid.
// When fuse_branch_a_scatter is true and the SWA ring has room for window + 6
// slots, Branch-A rows (0..3 for trees, 0..5 for linear steps) are scattered
// into cache in the same warp copy.
torch::Tensor deepseek_v41_swa_verify_refresh_tree(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& table,
    const torch::Tensor& positions,
    int64_t window,
    torch::Tensor& packed_rows,
    bool fuse_branch_a_scatter = false);

// Native O(1) bitmap-dedup paged tree SWA + compressed key reader for unified
// Q6 verify graphs. Supports pure-SWA (comp_cache=nullopt) and ratio 1/2
// compressed caches with per-request unified tail keys and side slots.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_swa_verify_read_tree_paged(
    const torch::Tensor& swa_cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& swa_table,
    const torch::Tensor& positions,
    int64_t window,
    const std::optional<torch::Tensor>& comp_cache,
    const std::optional<torch::Tensor>& comp_table,
    const std::optional<torch::Tensor>& tail_keys,
    const std::optional<torch::Tensor>& side_slots,
    const std::optional<torch::Tensor>& extra_picks,
    int64_t ratio,
    int64_t committed,
    bool fuse_branch_a_scatter = false);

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

// Single-launch batched SWA read across packed late-prefill requests (2..32).
std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_swa_packed_late_read(
    const torch::Tensor& cache,
    const torch::Tensor& current_kv,
    const torch::Tensor& swa_table,
    const std::vector<int64_t>& t_starts,
    const std::vector<int64_t>& t_lens,
    const std::vector<int64_t>& kv_lens,
    const std::vector<int64_t>& w_floors,
    int64_t window);

// Single-launch batched SWA commit across packed late-prefill requests (2..32).
void deepseek_v41_swa_packed_late_commit(torch::Tensor& cache,
                                         const torch::Tensor& current_kv,
                                         const torch::Tensor& swa_table,
                                         const std::vector<int64_t>& t_starts,
                                         const std::vector<int64_t>& t_lens,
                                         const std::vector<int64_t>& kv_lens);

}  // namespace xllm::kernel::musa
