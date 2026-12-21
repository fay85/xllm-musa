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

constexpr int64_t kCompressStateRows = 32;

// `table` is indexed by SWA page (`position / block_size`), while the per-block
// compressor tail ring has fixed capacity `kCompressStateRows` (32) matching
// `kDsv41CompressStateRows` because only trailing partial groups within the
// last 32 positions are parked and re-read.
template <typename TableT>
__device__ __forceinline__ int64_t state_slot(int64_t position,
                                              const TableT* table,
                                              int64_t table_size,
                                              int64_t block_size) {
  const int64_t block =
      static_cast<int64_t>(table[(position / block_size) % table_size]);
  return (block < 0 ? 0 : block) * kCompressStateRows +
         position % kCompressStateRows;
}

// Adapt JD SGLang pair_pool_decode.py to xLLM's physical-page history.
// Match the V4.1 MUSA compressor's contraction before the final BF16 cast.
__global__ void pair_pool_kernel(const float* values,
                                 const float* scores,
                                 const int64_t* table,
                                 const float* value_state,
                                 const float* score_state,
                                 c10::BFloat16* output,
                                 int64_t* positions,
                                 int64_t start,
                                 int64_t dimension,
                                 int64_t table_size,
                                 int64_t block_size) {
  const int64_t group = blockIdx.x;
  const int64_t position = (start / 2 + group) * 2;
  const int64_t first_row = position - start;
  if (threadIdx.x == 0) {
    positions[group] = position;
  }
  for (int64_t col = threadIdx.x; col < dimension; col += blockDim.x) {
    const int64_t old_slot =
        state_slot(position, table, table_size, block_size);
    const float v0 = first_row >= 0 ? values[first_row * dimension + col]
                                    : value_state[old_slot * dimension + col];
    const float s0 = first_row >= 0 ? scores[first_row * dimension + col]
                                    : score_state[old_slot * dimension + col];
    const float v1 = values[(first_row + 1) * dimension + col];
    const float s1 = scores[(first_row + 1) * dimension + col];
    const float maximum = fmaxf(s0, s1);
    const float e0 = __expf(s0 - maximum);
    const float e1 = __expf(s1 - maximum);
    const float inverse = __frcp_rn(e0 + e1);
    const float pooled = fmaf(v0, e0 * inverse, v1 * (e1 * inverse));
    output[group * dimension + col] = static_cast<c10::BFloat16>(pooled);
  }
}

__global__ void park_pair_tail_kernel(const float* values,
                                      const float* scores,
                                      const int64_t* table,
                                      float* value_state,
                                      float* score_state,
                                      int64_t start,
                                      int64_t count,
                                      int64_t dimension,
                                      int64_t table_size,
                                      int64_t block_size) {
  const int64_t first =
      count > kCompressStateRows ? count - kCompressStateRows : 0;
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

template <typename TableT, typename PosT>
__global__ void __launch_bounds__(128) pair_pool_unified_q6_norm_512_kernel(
    const float* __restrict__ projected,
    const PosT* __restrict__ positions,
    const TableT* __restrict__ tables,
    const float* __restrict__ value_state,
    const float* __restrict__ score_state,
    const c10::BFloat16* __restrict__ norm_weight,
    c10::BFloat16* __restrict__ out_latent,
    int64_t* __restrict__ out_rope_starts,
    int64_t* __restrict__ out_side_slots,
    float* __restrict__ out_staged_value,
    float* __restrict__ out_staged_score,
    int64_t* __restrict__ out_park_slots,
    float norm_eps,
    int64_t page_size,
    int64_t table_cols) {
  constexpr int64_t kDim = 512;
  const int64_t group = static_cast<int64_t>(blockIdx.x);
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t base = req * 6;
  const int64_t start = static_cast<int64_t>(positions[base]);
  const int64_t pos4 = static_cast<int64_t>(positions[base + 4]);
  const int64_t tail_start = pos4 - start;
  const int64_t parity = start & 1;
  const int64_t m = start >> 1;
  const bool is_fork = (tail_start != 4);
  const bool is_d0 = (tail_start == 1);
  const bool is_side_group = (group == 2) && is_fork;

  const int64_t sr0 = is_d0 ? (parity == 0 ? 0 : 4) : (parity == 0 ? 4 : 1);
  const int64_t sr1 = is_d0 ? (parity == 0 ? 4 : 5) : (parity == 0 ? 5 : 4);
  const int64_t s_rope =
      is_d0 ? (start + parity) : (parity == 0 ? (start + 2) : (start + 1));
  const int64_t s_slot = (is_d0 && parity == 0) ? m : (m + 1);

  const int64_t r0 = is_side_group ? sr0 : (2 * group - parity);
  const int64_t r1 = is_side_group ? sr1 : (2 * group - parity + 1);
  const int64_t rope_pos = is_side_group ? s_rope : (2 * (m + group));
  const bool use_hist = (!is_side_group) && (group == 0) && (parity == 1);
  const TableT* const req_table = tables + req * table_cols;

  const float* v0_ptr = nullptr;
  const float* s0_ptr = nullptr;
  if (use_hist) {
    const int64_t hist_slot =
        state_slot(rope_pos, req_table, table_cols, page_size);
    v0_ptr = value_state + hist_slot * kDim;
    s0_ptr = score_state + hist_slot * kDim;
  } else {
    v0_ptr = projected + (base + r0) * (2 * kDim);
    s0_ptr = v0_ptr + kDim;
  }
  const float* const v1_ptr = projected + (base + r1) * (2 * kDim);
  const float* const s1_ptr = v1_ptr + kDim;

  const float4 v0 = reinterpret_cast<const float4*>(v0_ptr)[tid];
  const float4 s0 = reinterpret_cast<const float4*>(s0_ptr)[tid];
  const float4 v1 = reinterpret_cast<const float4*>(v1_ptr)[tid];
  const float4 s1 = reinterpret_cast<const float4*>(s1_ptr)[tid];

  const auto pool_round = [](float a0, float b0, float a1, float b1) -> float {
    const float maximum = fmaxf(b0, b1);
    const float e0 = __expf(b0 - maximum);
    const float e1 = __expf(b1 - maximum);
    const float inv = __frcp_rn(e0 + e1);
    const float pooled = fmaf(a0, e0 * inv, a1 * (e1 * inv));
    return static_cast<float>(static_cast<c10::BFloat16>(pooled));
  };

  const float c0 = pool_round(v0.x, s0.x, v1.x, s1.x);
  const float c1 = pool_round(v0.y, s0.y, v1.y, s1.y);
  const float c2 = pool_round(v0.z, s0.z, v1.z, s1.z);
  const float c3 = pool_round(v0.w, s0.w, v1.w, s1.w);

  float sq = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3;
#pragma unroll
  for (int32_t offset = 16; offset > 0; offset >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, offset, 32);
  }
  __shared__ float s_wsq[4];
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  if (lane == 0) {
    s_wsq[warp] = sq;
  }
  __syncthreads();
  const float tot_sq = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const int64_t out_idx = req * 3 + group;
  const int64_t col = static_cast<int64_t>(tid) * 4;
  c10::BFloat16* const dst = out_latent + out_idx * kDim + col;
  dst[0] = static_cast<c10::BFloat16>(c0 * inv_rms *
                                      static_cast<float>(norm_weight[col + 0]));
  dst[1] = static_cast<c10::BFloat16>(c1 * inv_rms *
                                      static_cast<float>(norm_weight[col + 1]));
  dst[2] = static_cast<c10::BFloat16>(c2 * inv_rms *
                                      static_cast<float>(norm_weight[col + 2]));
  dst[3] = static_cast<c10::BFloat16>(c3 * inv_rms *
                                      static_cast<float>(norm_weight[col + 3]));

  // Stage the three unique even-position rows per Q6 request for verify commit.
  const bool pos4_even = (pos4 & 1) == 0;
  const int64_t park_row_2 = pos4_even ? 4 : 5;
  const int64_t park_pos_2 = pos4_even ? pos4 : (pos4 + 1);
  const int64_t park_row =
      (group == 0) ? parity : ((group == 1) ? (parity + 2) : park_row_2);
  const int64_t park_pos =
      (group == 0) ? (start + parity)
                   : ((group == 1) ? (start + parity + 2) : park_pos_2);
  const float* const pv_ptr = projected + (base + park_row) * (2 * kDim);
  reinterpret_cast<float4*>(out_staged_value + out_idx * kDim)[tid] =
      reinterpret_cast<const float4*>(pv_ptr)[tid];
  reinterpret_cast<float4*>(out_staged_score + out_idx * kDim)[tid] =
      reinterpret_cast<const float4*>(pv_ptr + kDim)[tid];

  if (tid == 0) {
    out_rope_starts[out_idx] = rope_pos;
    out_park_slots[out_idx] =
        state_slot(park_pos, req_table, table_cols, page_size);
    if (group == 2) {
      out_side_slots[req] = is_fork ? s_slot : (m + 2);
    }
  }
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
  CHECK_EQ(block_size % kCompressStateRows, 0);
  for (const torch::Tensor& state : {value_state, score_state}) {
    CHECK_EQ(state.device(), values.device());
    CHECK_EQ(state.scalar_type(), torch::kFloat32);
    CHECK_EQ(state.dim(), 3);
    CHECK_GT(state.size(0), 0);
    CHECK_EQ(state.size(1), kCompressStateRows);
    CHECK_EQ(state.size(2), values.size(1));
    CHECK(state.is_contiguous());
  }
  CHECK_EQ(value_state.sizes(), score_state.sizes());
  CHECK_EQ(scores.device(), values.device());
  CHECK_EQ(table.device(), values.device());
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  torch::DeviceGuard guard(values.device());
  const torch::Tensor pages = table.to(torch::kInt64).contiguous();
  const int64_t count = values.size(0);
  const int64_t groups = (start + count) / 2 - start / 2;
  torch::Tensor pooled = torch::empty({groups, values.size(1)},
                                      values.options().dtype(torch::kBFloat16));
  torch::Tensor positions =
      torch::empty({groups}, table.options().dtype(torch::kInt64));
  if (groups > 0) {
    pair_pool_kernel<<<static_cast<uint32_t>(groups),
                       256,
                       0,
                       current_musa_stream(values.device())>>>(
        values.data_ptr<float>(),
        scores.data_ptr<float>(),
        pages.data_ptr<int64_t>(),
        value_state.data_ptr<float>(),
        score_state.data_ptr<float>(),
        pooled.data_ptr<c10::BFloat16>(),
        positions.data_ptr<int64_t>(),
        start,
        values.size(1),
        pages.numel(),
        block_size);
    check_musa_kernel_launch("V4.1 ratio-2 pair pool");
  }
  if (count > 0) {
    // Same-stream second launch keeps every old-state read before writes.
    park_pair_tail_kernel<<<static_cast<uint32_t>(
                                std::min<int64_t>(kCompressStateRows, count)),
                            256,
                            0,
                            current_musa_stream(values.device())>>>(
        values.data_ptr<float>(),
        scores.data_ptr<float>(),
        pages.data_ptr<int64_t>(),
        value_state.data_ptr<float>(),
        score_state.data_ptr<float>(),
        start,
        count,
        values.size(1),
        pages.numel(),
        block_size);
    check_musa_kernel_launch("V4.1 ratio-2 park tail");
  }
  return {pooled, positions};
}

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
deepseek_v41_pair_pool_unified_q6_norm(const torch::Tensor& projected,
                                       const torch::Tensor& positions,
                                       const torch::Tensor& tables,
                                       const torch::Tensor& value_state,
                                       const torch::Tensor& score_state,
                                       const torch::Tensor& norm_weight,
                                       double norm_eps,
                                       int64_t page_size) {
  CHECK(projected.defined() && positions.defined() && tables.defined() &&
        value_state.defined() && score_state.defined() &&
        norm_weight.defined());
  CHECK(projected.device().type() == torch::kPrivateUse1);
  CHECK_EQ(projected.dim(), 2);
  CHECK_EQ(tables.dim(), 2);
  const int64_t batch = tables.size(0);
  CHECK_GT(batch, 0);
  CHECK_EQ(projected.size(0), batch * 6);
  CHECK_EQ(projected.size(1), 1024);
  CHECK_EQ(positions.dim(), 1);
  CHECK_EQ(positions.size(0), batch * 6);
  CHECK_GT(page_size, 0);
  CHECK_EQ(page_size % kCompressStateRows, 0);
  CHECK_GT(tables.size(1), 0);
  CHECK_EQ(projected.scalar_type(), torch::kFloat32);
  CHECK_EQ(value_state.scalar_type(), torch::kFloat32);
  CHECK_EQ(score_state.scalar_type(), torch::kFloat32);
  CHECK_EQ(norm_weight.scalar_type(), torch::kBFloat16);
  CHECK_EQ(norm_weight.numel(), 512);
  CHECK_EQ(value_state.dim(), 3);
  CHECK_GT(value_state.size(0), 0);
  CHECK_EQ(value_state.size(1), kCompressStateRows);
  CHECK_EQ(value_state.size(2), 512);
  CHECK_EQ(score_state.sizes(), value_state.sizes());
  CHECK(tables.scalar_type() == torch::kInt32 ||
        tables.scalar_type() == torch::kInt64);
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  CHECK_EQ(positions.device(), projected.device());
  CHECK_EQ(tables.device(), projected.device());
  CHECK_EQ(value_state.device(), projected.device());
  CHECK_EQ(score_state.device(), projected.device());
  CHECK_EQ(norm_weight.device(), projected.device());

  torch::DeviceGuard guard(projected.device());
  const torch::Tensor proj_c = projected.contiguous();
  const torch::Tensor pos_c = positions.contiguous();
  const torch::Tensor tbl_c = tables.contiguous();
  const torch::Tensor val_c = value_state.contiguous();
  const torch::Tensor sc_c = score_state.contiguous();
  const torch::Tensor nw_c = norm_weight.contiguous();

  torch::Tensor out_latent =
      torch::empty({batch * 3, 512}, proj_c.options().dtype(torch::kBFloat16));
  torch::Tensor out_rope_starts =
      torch::empty({batch, 3}, proj_c.options().dtype(torch::kInt64));
  torch::Tensor out_side_slots =
      torch::empty({batch}, proj_c.options().dtype(torch::kInt64));
  torch::Tensor out_park_staged =
      torch::empty({2, batch, 3, 512}, proj_c.options());
  torch::Tensor out_park_slots =
      torch::empty({batch, 3}, proj_c.options().dtype(torch::kInt64));

  const musaStream_t stream = current_musa_stream(proj_c.device());
  const dim3 grid(3u, static_cast<uint32_t>(batch), 1u);
  float* const staged_value = out_park_staged.data_ptr<float>();
  float* const staged_score = staged_value + batch * 3 * 512;

  const auto launch = [&](auto table_tag, auto pos_tag) {
    using TableT = decltype(table_tag);
    using PosT = decltype(pos_tag);
    pair_pool_unified_q6_norm_512_kernel<TableT, PosT>
        <<<grid, 128, 0, stream>>>(proj_c.data_ptr<float>(),
                                   pos_c.data_ptr<PosT>(),
                                   tbl_c.data_ptr<TableT>(),
                                   val_c.data_ptr<float>(),
                                   sc_c.data_ptr<float>(),
                                   nw_c.data_ptr<c10::BFloat16>(),
                                   out_latent.data_ptr<c10::BFloat16>(),
                                   out_rope_starts.data_ptr<int64_t>(),
                                   out_side_slots.data_ptr<int64_t>(),
                                   staged_value,
                                   staged_score,
                                   out_park_slots.data_ptr<int64_t>(),
                                   static_cast<float>(norm_eps),
                                   page_size,
                                   tbl_c.size(1));
  };
  if (tbl_c.scalar_type() == torch::kInt32) {
    if (pos_c.scalar_type() == torch::kInt32) {
      launch(int32_t{}, int32_t{});
    } else {
      launch(int32_t{}, int64_t{});
    }
  } else {
    if (pos_c.scalar_type() == torch::kInt32) {
      launch(int64_t{}, int32_t{});
    } else {
      launch(int64_t{}, int64_t{});
    }
  }
  check_musa_kernel_launch("V4.1 unified Q6 pair pool norm");
  return {out_latent,
          out_rope_starts,
          out_side_slots,
          out_park_staged,
          out_park_slots};
}

}  // namespace xllm::kernel::musa
