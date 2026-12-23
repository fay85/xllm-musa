/* Copyright 2026 The xLLM Authors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#if defined(USE_NPU)
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <vector>

#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"

namespace xllm::joyo_v2 {

// The tail of one JoyO V2 attention in a single xllm-ops operator (AlltoallGateMatmulRmsnormGateAdd,
// Ascend910_93): the Ulysses all-to-all of the attention output, its per-head gate, the to_out
// projection and the two norms that follow the attention in the block:
//   y      = (alltoall(x1), each head's columns scaled by gate) @ x2^T
//   h      = residual + rmsnorm(y) * gate_table[ids]
//   ffn_in = rmsnorm(h) * (1 + scale[ids]) + shift[ids]
// x1 is [rows, heads_per_rank * head_dim] in head-shard layout: the attention result of the
// SP-local sequence shard with all heads of a token contiguous. Every rank receives the contiguous
// row block [rank * rows, (rank + 1) * rows) of each sender, which is what the Ulysses reshard of
// one packed batch produces, so x1 carries the tokens of all `world` ranks and the operator gives
// back this rank's `rows / world` of them. gate is [rows / world, world * heads_per_rank] with one
// coefficient per head of each output token; x2 is the to_out weight in checkpoint layout,
// [hidden, world * heads_per_rank * head_dim]. The
// norm tensors are the block's: residual [rows / world, hidden], norm_weight and next_weight
// [hidden], gate_table / scale / shift [samples, hidden] with the row of each token chosen by ids
// [rows / world] (int64). y, h and ffn_in are caller-owned [rows / world, hidden] buffers. `hcom`
// names the HCCL communicator of the sequence-parallel group.
inline void attn_tail_alltoall_gate_matmul_rmsnorm(
    const torch::Tensor& x1,
    const torch::Tensor& x2,
    const torch::Tensor& gate,
    const torch::Tensor& residual,
    const torch::Tensor& norm_weight,
    const torch::Tensor& gate_table,
    const torch::Tensor& next_weight,
    const torch::Tensor& scale,
    const torch::Tensor& shift,
    const torch::Tensor& ids,
    const std::string& hcom,
    int64_t heads_per_rank,
    int64_t head_dim,
    double eps,
    torch::Tensor& y,
    torch::Tensor& h,
    torch::Tensor& ffn_in) {
  CHECK(!hcom.empty());
  CHECK_GT(heads_per_rank, 0);
  CHECK_GT(head_dim, 0);
  CHECK_EQ(x1.dim(), 2);
  CHECK_GT(x1.size(0), 0);
  CHECK_EQ(x1.size(1), heads_per_rank * head_dim);
  CHECK(x1.is_contiguous());
  CHECK_EQ(x2.dim(), 2);
  CHECK_EQ(gate.dim(), 2);
  CHECK_GT(gate.size(0), 0);
  CHECK_EQ(gate.size(1) % heads_per_rank, 0);
  CHECK(gate.is_contiguous());
  // The matmul's K axis is the full head set: world * heads_per_rank * head_dim.
  const int64_t world = gate.size(1) / heads_per_rank;
  // x1 carries every rank's tokens; the gate, the outputs and the residual only this rank's.
  CHECK_EQ(x1.size(0), gate.size(0) * world);
  CHECK_EQ(x2.size(1), gate.size(1) * head_dim);
  CHECK(x2.is_contiguous());
  const int64_t rows = gate.size(0);
  const int64_t hidden = x2.size(0);
  for (const auto& t : {y, h, ffn_in, residual}) {
    CHECK_EQ(t.dim(), 2);
    CHECK_EQ(t.size(0), rows);
    CHECK_EQ(t.size(1), hidden);
    CHECK(t.is_contiguous());
  }
  for (const auto& t : {norm_weight, next_weight}) {
    CHECK_EQ(t.dim(), 1);
    CHECK_EQ(t.numel(), hidden);
    CHECK(t.is_contiguous());
  }
  for (const auto& t : {gate_table, scale, shift}) {
    CHECK_EQ(t.dim(), 2);
    CHECK_EQ(t.size(0), gate_table.size(0));
    CHECK_EQ(t.size(1), hidden);
    CHECK(t.is_contiguous());
  }
  CHECK_EQ(ids.dim(), 1);
  CHECK_EQ(ids.numel(), rows);
  CHECK(ids.is_contiguous());
  CHECK(ids.scalar_type() == torch::kInt64);
  CHECK(ids.device() == x1.device());
  for (const auto& t : {x1, x2, gate, residual, norm_weight, gate_table, next_weight, scale, shift, y, h, ffn_in}) {
    CHECK(t.scalar_type() == torch::kBFloat16);
    CHECK(t.device() == x1.device());
  }

  // EXEC_NPU_CMD forwards its arguments as non-const lvalue references: the communicator name
  // needs owned storage and the scalars named locals.
  std::vector<char> hcom_buf(hcom.begin(), hcom.end());
  hcom_buf.push_back('\0');
  char* hcom_ptr = hcom_buf.data();
  // allto_all_axes = [-2, -1]: exchange the head shard (the last axis of x1), the default of the
  // torch_npu binding of the operator family.
  std::vector<int64_t> axes = {-2, -1};
  at::IntArrayRef axes_array(axes);
  bool transpose_x2 = true;
  int64_t heads = heads_per_rank;
  int64_t dim = head_dim;
  float epsilon = static_cast<float>(eps);
  EXEC_NPU_CMD(aclnnAlltoallGateMatmulRmsnormGateAdd,
               x1,
               x2,
               gate,
               residual,
               norm_weight,
               gate_table,
               next_weight,
               scale,
               shift,
               ids,
               axes_array,
               hcom_ptr,
               transpose_x2,
               heads,
               dim,
               epsilon,
               y,
               h,
               ffn_in);
}

}  // namespace xllm::joyo_v2
#endif
