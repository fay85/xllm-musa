/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#include <glog/logging.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_pair_pool.h"
#include "core/kernels/musa/musa_kernel_utils.h"

namespace xllm::kernel::musa {
namespace {

// W5V_FAST_PAIR_POOL: templated TableT (zero CastOp!) + hoisted state_slot + fast math
template <typename TableT>
__device__ __forceinline__ int64_t state_slot(int64_t position,
                                              const TableT* table,
                                              int64_t table_size,
                                              int64_t block_size) {
  const int64_t block = static_cast<int64_t>(table[(position / block_size) % table_size]);
  return (block < 0 ? 0 : block) * 32 + (position & 31);
}

template <typename TableT>
__global__ void pair_pool_kernel(const float* __restrict__ values,
                                 const float* __restrict__ scores,
                                 const TableT* __restrict__ table,
                                 const float* __restrict__ value_state,
                                 const float* __restrict__ score_state,
                                 c10::BFloat16* __restrict__ output,
                                 int64_t* __restrict__ positions,
                                 int64_t start,
                                 const int64_t* __restrict__ dynamic_start,
                                 int64_t dimension,
                                 int64_t table_size,
                                 int64_t block_size) {
  if (dynamic_start != nullptr) {
    start = dynamic_start[0];
  }
  const int64_t group = blockIdx.x;
  const int64_t position = (start / 2 + group) * 2;
  const int64_t first_row = position - start;
  if (threadIdx.x == 0) {
    positions[group] = position;
  }
  const int64_t old_slot =
      (first_row < 0) ? state_slot(position, table, table_size, block_size) : 0;
  const float* v0_ptr = first_row >= 0 ? (values + first_row * dimension)
                                       : (value_state + old_slot * dimension);
  const float* s0_ptr = first_row >= 0 ? (scores + first_row * dimension)
                                       : (score_state + old_slot * dimension);
  const float* v1_ptr = values + (first_row + 1) * dimension;
  const float* s1_ptr = scores + (first_row + 1) * dimension;
  c10::BFloat16* out_ptr = output + group * dimension;
  for (int64_t col = threadIdx.x; col < dimension; col += blockDim.x) {
    const float v0 = v0_ptr[col];
    const float s0 = s0_ptr[col];
    const float v1 = v1_ptr[col];
    const float s1 = s1_ptr[col];
    const float maximum = fmaxf(s0, s1);
    const float e0 = __expf(s0 - maximum);
    const float e1 = __expf(s1 - maximum);
    const float inv_den = __frcp_rn(e0 + e1);
    const float res = fmaf(v0, e0 * inv_den, v1 * (e1 * inv_den));
    out_ptr[col] = static_cast<c10::BFloat16>(res);
  }
}

template <typename TableT>
__global__ void park_pair_tail_kernel(const float* __restrict__ values,
                                      const float* __restrict__ scores,
                                      const TableT* __restrict__ table,
                                      float* __restrict__ value_state,
                                      float* __restrict__ score_state,
                                      int64_t start,
                                      const int64_t* __restrict__ dynamic_start,
                                      int64_t count,
                                      int64_t dimension,
                                      int64_t table_size,
                                      int64_t block_size) {
  if (dynamic_start != nullptr) {
    start = dynamic_start[0];
  }
  const int64_t first = count > 32 ? count - 32 : 0;
  const int64_t row = first + blockIdx.x;
  const int64_t position = start + row;
  if (position % 2 != 0) {
    return;
  }
  const int64_t slot = state_slot(position, table, table_size, block_size);
  for (int64_t col = threadIdx.x; col < dimension; col += blockDim.x) {
    value_state[slot * dimension + col] = values[row * dimension + col];
    score_state[slot * dimension + col] = scores[row * dimension + col];
  }
}

std::tuple<torch::Tensor, torch::Tensor> pair_pool_impl(
    const torch::Tensor& values,
    const torch::Tensor& scores,
    const torch::Tensor& table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    int64_t start,
    int64_t block_size,
    const torch::Tensor& dynamic_start) {
  CHECK(values.defined() && scores.defined() && table.defined());
  CHECK(values.device().type() == torch::kPrivateUse1);
  CHECK_EQ(values.scalar_type(), torch::kFloat32);
  CHECK_EQ(scores.scalar_type(), torch::kFloat32);
  CHECK_EQ(values.sizes(), scores.sizes());
  CHECK_EQ(values.dim(), 2);
  CHECK(values.size(1) == 128 || values.size(1) == 512);
  CHECK(values.is_contiguous() && scores.is_contiguous());
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK_GE(start, 0);
  CHECK_GT(block_size, 0);
  CHECK_EQ(block_size % 32, 0);
  for (const torch::Tensor& state : {value_state, score_state}) {
    CHECK_EQ(state.device(), values.device());
    CHECK_EQ(state.scalar_type(), torch::kFloat32);
    CHECK_EQ(state.dim(), 3);
    CHECK_GT(state.size(0), 0);
    CHECK_EQ(state.size(1), 32);
    CHECK_EQ(state.size(2), values.size(1));
    CHECK(state.is_contiguous());
  }
  CHECK_EQ(value_state.sizes(), score_state.sizes());
  CHECK_EQ(scores.device(), values.device());
  CHECK_EQ(table.device(), values.device());
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  torch::DeviceGuard guard(values.device());
  // W5V_PAIR_POOL_LAUNCH: zero CastOp on int32 table!
  const torch::Tensor pages = table.contiguous();
  const int64_t count = values.size(0);
  const int64_t groups = (start + count) / 2 - start / 2;
  torch::Tensor pooled = torch::empty({groups, values.size(1)},
                                      values.options().dtype(torch::kBFloat16));
  torch::Tensor positions =
      torch::empty({groups}, table.options().dtype(torch::kInt64));
  const auto stream = current_musa_stream(values.device());
  auto launch_all = [&](auto* tbl_ptr) {
    if (groups > 0) {
      pair_pool_kernel<<<static_cast<uint32_t>(groups), 256, 0, stream>>>(
          values.data_ptr<float>(),
          scores.data_ptr<float>(),
          tbl_ptr,
          value_state.data_ptr<float>(),
          score_state.data_ptr<float>(),
          pooled.data_ptr<c10::BFloat16>(),
          positions.data_ptr<int64_t>(),
          start,
          dynamic_start.defined() ? dynamic_start.data_ptr<int64_t>() : nullptr,
          values.size(1),
          pages.numel(),
          block_size);
      check_musa_kernel_launch("V4.1 ratio-2 pair pool");
    }
    if (count > 0) {
      park_pair_tail_kernel<<<static_cast<uint32_t>(std::min<int64_t>(32, count)), 256, 0, stream>>>(
          values.data_ptr<float>(),
          scores.data_ptr<float>(),
          tbl_ptr,
          value_state.data_ptr<float>(),
          score_state.data_ptr<float>(),
          start,
          dynamic_start.defined() ? dynamic_start.data_ptr<int64_t>() : nullptr,
          count,
          values.size(1),
          pages.numel(),
          block_size);
      check_musa_kernel_launch("V4.1 ratio-2 park tail");
    }
  };
  if (pages.scalar_type() == torch::kInt32) {
    launch_all(pages.data_ptr<int32_t>());
  } else {
    launch_all(pages.data_ptr<int64_t>());
  }
  return {pooled, positions};
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_pair_pool(
    const torch::Tensor& values,
    const torch::Tensor& scores,
    const torch::Tensor& table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    int64_t start,
    int64_t block_size) {
  return pair_pool_impl(
      values, scores, table, value_state, score_state, start, block_size, {});
}

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_pair_pool_decode(
    const torch::Tensor& values,
    const torch::Tensor& scores,
    const torch::Tensor& table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& position,
    bool closes_pair,
    int64_t block_size) {
  CHECK_EQ(values.size(0), 1);
  return deepseek_v41_pair_pool_verify(values,
                                       scores,
                                       table,
                                       value_state,
                                       score_state,
                                       position,
                                       closes_pair,
                                       block_size);
}

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_pair_pool_verify(
    const torch::Tensor& values,
    const torch::Tensor& scores,
    const torch::Tensor& table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& position,
    bool starts_odd,
    int64_t block_size) {
  CHECK_GE(values.size(0), 1);
  CHECK_LE(values.size(0), 6);
  CHECK(position.defined() && position.is_contiguous());
  CHECK_EQ(position.device(), values.device());
  CHECK_EQ(position.scalar_type(), torch::kInt64);
  CHECK_EQ(position.numel(), values.size(0));
  // Only the parity is host metadata. The physical slot and output position
  // come from a stable GPU input, updated before every graph replay.
  return pair_pool_impl(values,
                        scores,
                        table,
                        value_state,
                        score_state,
                        starts_odd ? 1 : 0,
                        block_size,
                        position);
}

}  // namespace xllm::kernel::musa
