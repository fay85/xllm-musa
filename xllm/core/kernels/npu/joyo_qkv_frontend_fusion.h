/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#if defined(USE_NPU)
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"

namespace xllm::joyo_v2 {

inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
qkv_projection_rmsnorm_rope_gate(const torch::Tensor& input,
                                 const torch::Tensor& weight,
                                 const torch::Tensor& q_weight,
                                 const torch::Tensor& k_weight,
                                 const torch::Tensor& freqs,
                                 int64_t q_heads,
                                 int64_t kv_heads) {
  CHECK_GT(q_heads, 0);
  CHECK_LE(q_heads, 127);
  CHECK_GT(kv_heads, 0);
  CHECK_EQ(q_heads % kv_heads, 0);
  CHECK(weight.is_contiguous());
  CHECK(weight.scalar_type() == torch::kBFloat16);
  CHECK_EQ(weight.dim(), 2);
  CHECK_EQ(weight.size(0), (q_heads + 2 * kv_heads) * 128 + q_heads);
  CHECK_EQ(weight.size(1), 6144);
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(input.size(0), 1);
  const int64_t rows = input.size(1);
  CHECK_GT(rows, 0);
  CHECK_LE(rows, std::numeric_limits<int32_t>::max());
  CHECK_EQ(input.size(2), 6144);
  CHECK(input.is_contiguous());
  CHECK(input.device() == weight.device());
  CHECK(input.scalar_type() == torch::kBFloat16);
  for (const auto& weight : {q_weight, k_weight}) {
    CHECK_EQ(weight.dim(), 1);
    CHECK_EQ(weight.numel(), 128);
    CHECK(weight.is_contiguous());
    CHECK(weight.scalar_type() == torch::kBFloat16);
    CHECK(weight.device() == input.device());
  }
  CHECK_EQ(freqs.dim(), 2);
  CHECK_EQ(freqs.size(0), rows);
  CHECK_EQ(freqs.size(1), 128);
  CHECK(freqs.is_contiguous());
  CHECK(freqs.scalar_type() == torch::kFloat);
  CHECK(freqs.device() == input.device());

  const int64_t k_shift = 1;
  auto q = torch::empty({rows, q_heads, 128}, input.options());
  auto k = torch::empty({rows, kv_heads, 128}, input.options());
  auto v = torch::empty_like(k);
  auto gate = torch::empty({1, rows, q_heads}, input.options());
  EXEC_NPU_CMD(aclnnQkvProjectionRmsnormRopeGate,
               input,
               weight,
               q_weight,
               k_weight,
               freqs,
               k_shift,
               q,
               k,
               v,
               gate);
  return {std::move(q), std::move(k), std::move(v), std::move(gate)};
}

// The same projection with the Ulysses head all-to-all folded into the output stores: every rank
// writes the heads it produces for another rank straight into that rank's HCCL window. q, k and v
// come back in the head-sharded layout of the model's QKV reshard, [rows * world, heads / world,
// 128], so the packed all-to-all that follows the plain operator is not issued.
// `hcom` names the HCCL communicator of the sequence-parallel group and `world_size` its size.
// `call_tag` labels this call on every rank with the same value, different from call to call
// (1..2^31-1): the operator addresses its handshake tokens by it, and the communicator's window is
// recycled between processes and between calls.
inline std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
qkv_projection_rmsnorm_rope_gate_alltoall(const torch::Tensor& input,
                                          const torch::Tensor& weight,
                                          const torch::Tensor& q_weight,
                                          const torch::Tensor& k_weight,
                                          const torch::Tensor& freqs,
                                          const std::string& hcom,
                                          int64_t world_size,
                                          int64_t call_tag,
                                          int64_t q_heads,
                                          int64_t kv_heads) {
  CHECK_GT(q_heads, 0);
  CHECK_LE(q_heads, 127);
  CHECK_GT(kv_heads, 0);
  CHECK_EQ(q_heads % kv_heads, 0);
  CHECK(world_size == 2 || world_size == 4 || world_size == 8 || world_size == 16);
  CHECK_EQ(q_heads % world_size, 0);
  CHECK_EQ(kv_heads % world_size, 0);
  CHECK_GE(call_tag, 1);
  CHECK_LE(call_tag, std::numeric_limits<int32_t>::max());
  CHECK(!hcom.empty());
  CHECK(weight.is_contiguous());
  CHECK(weight.scalar_type() == torch::kBFloat16);
  CHECK_EQ(weight.dim(), 2);
  CHECK_EQ(weight.size(0), (q_heads + 2 * kv_heads) * 128 + q_heads);
  CHECK_EQ(weight.size(1), 6144);
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(input.size(0), 1);
  const int64_t rows = input.size(1);
  CHECK_GT(rows, 0);
  CHECK_LE(rows * world_size, std::numeric_limits<int32_t>::max());
  CHECK_EQ(input.size(2), 6144);
  CHECK(input.is_contiguous());
  CHECK(input.device() == weight.device());
  CHECK(input.scalar_type() == torch::kBFloat16);
  for (const auto& weight : {q_weight, k_weight}) {
    CHECK_EQ(weight.dim(), 1);
    CHECK_EQ(weight.numel(), 128);
    CHECK(weight.is_contiguous());
    CHECK(weight.scalar_type() == torch::kBFloat16);
    CHECK(weight.device() == input.device());
  }
  CHECK_EQ(freqs.dim(), 2);
  CHECK_EQ(freqs.size(0), rows);
  CHECK_EQ(freqs.size(1), 128);
  CHECK(freqs.is_contiguous());
  CHECK(freqs.scalar_type() == torch::kFloat);
  CHECK(freqs.device() == input.device());

  // EXEC_NPU_CMD forwards its arguments as non-const lvalue references: the communicator name
  // needs owned storage and the scalars named locals.
  std::vector<char> hcom_buf(hcom.begin(), hcom.end());
  hcom_buf.push_back('\0');
  char* hcom_ptr = hcom_buf.data();
  int64_t k_shift = 1;
  int64_t world = world_size;
  int64_t call_tag_arg = call_tag;
  const int64_t total_rows = rows * world_size;
  auto q = torch::empty({total_rows, q_heads / world_size, 128}, input.options());
  auto k = torch::empty({total_rows, kv_heads / world_size, 128}, input.options());
  auto v = torch::empty_like(k);
  auto gate = torch::empty({1, rows, q_heads}, input.options());
  EXEC_NPU_CMD(aclnnQkvProjectionRmsnormRopeGateAlltoall,
               input,
               weight,
               q_weight,
               k_weight,
               freqs,
               hcom_ptr,
               world,
               k_shift,
               call_tag_arg,
               q,
               k,
               v,
               gate);
  return {std::move(q), std::move(k), std::move(v), std::move(gate)};
}

}  // namespace xllm::joyo_v2
#endif
