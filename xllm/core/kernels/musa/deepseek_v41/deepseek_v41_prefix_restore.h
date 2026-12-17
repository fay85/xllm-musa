/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#pragma once
#include <torch/torch.h>

#include <cstdint>
#include <vector>
namespace xllm::kernel::musa {
// Produce slots, saved rows and producing-prefix lengths in one GPU launch.
// Invalid padding pages preserve the existing clamped-read/ignored-restore
// rule.
std::vector<torch::Tensor> deepseek_v41_snapshot_prefix(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t begin,
    int64_t tokens,
    int64_t ratio,
    bool ring,
    bool recurrent,
    int64_t swa_block_size);

// Restore only rows whose producing prefix exceeds accepted. Invalid slots
// are ignored, and the caller guarantees distinct valid destination rows.
void deepseek_v41_restore_suffix(const torch::Tensor& target,
                                 const torch::Tensor& slots,
                                 const torch::Tensor& saved,
                                 const torch::Tensor& prefix_lengths,
                                 int64_t accepted);
// Wave 5B-5: Single-launch batched uint4 snapshot & restore across all caches & requests.
struct DeepseekV41BatchCacheDesc {
  uint8_t* cache_ptr;
  int64_t target_rows;
  int64_t block_size;
  int64_t row_bytes;
  int64_t buf_offset;  // per-request byte offset inside flat save buffer (aligned to 16B)
  int32_t ratio;
  int32_t table_kind;  // 0=swa, 1=c1, 2=c2
  uint8_t ring;
  uint8_t recurrent;
  uint8_t pad[6];
};

struct DeepseekV41BatchSnapshotResult {
  torch::Tensor descs_gpu;     // [T] raw bytes of DeepseekV41BatchCacheDesc
  torch::Tensor slots_gpu;     // [R, T, 6] int64
  torch::Tensor prefixes_gpu;  // [R, T, 6] int64
  torch::Tensor saved_gpu;     // [R, bytes_per_req] uint8
  int64_t num_tensors = 0;
  int64_t num_reqs = 0;
  int64_t bytes_per_req = 0;
  int64_t per_req_q = 0;
};

DeepseekV41BatchSnapshotResult deepseek_v41_snapshot_batch_fused(
    const std::vector<DeepseekV41BatchCacheDesc>& descs,
    int64_t bytes_per_req,
    const torch::Tensor& swa_table,
    const torch::Tensor& c1_table,
    const torch::Tensor& c2_table,
    const std::vector<int64_t>& begins,
    int64_t per_req_q,
    int64_t swa_block_size);

void deepseek_v41_restore_batch_fused(
    const DeepseekV41BatchSnapshotResult& snap,
    const std::vector<int64_t>& req_indices,
    const std::vector<int64_t>& accepted_lens);

// W8O_COMMIT_TREE_BRANCH_B_DECL: 15-us bit-exact scratch->committed slot copy on Branch-B win
void deepseek_v41_commit_tree_branch_b_fused(
    const DeepseekV41BatchSnapshotResult& snap,
    const std::vector<int64_t>& req_indices,
    const std::vector<int64_t>& branch_b_lens,
    const std::vector<int64_t>& begins);

// Wave 2 D5: Zero-sync GPU device-lens overload reading branch_b_lens_dev[batch_pos[k]]
// directly on compute_stream_ for --enable_schedule_overlap=true (async_output).
void deepseek_v41_commit_tree_branch_b_fused_devlens(
    const DeepseekV41BatchSnapshotResult& snap,
    const std::vector<int64_t>& req_indices,
    const std::vector<int64_t>& batch_positions,
    const torch::Tensor& branch_b_lens_dev,
    const std::vector<int64_t>& begins);

}  // namespace xllm::kernel::musa
