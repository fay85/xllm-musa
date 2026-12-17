/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#include <glog/logging.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_pair_pool.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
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
  CHECK_LE(values.size(0), 16);  // W8X2_Q16_PP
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

namespace {

template <typename TableT>
__global__ void __launch_bounds__(128) w6j_batched_pair_pool_norm_512_kernel(
    const float* __restrict__ fused_kv_gate,  // [num_reqs * per_req_q, 1024]
    const TableT* __restrict__ swa_table,    // [num_reqs, table_cols]
    const float* __restrict__ value_state,   // [blocks, 32, 512]
    const float* __restrict__ score_state,   // [blocks, 32, 512]
    const int64_t* __restrict__ positions,   // [num_reqs * per_req_q]
    const c10::BFloat16* __restrict__ norm_w,// [512]
    c10::BFloat16* __restrict__ out_lat,     // [num_reqs * groups, 512]
    int64_t* __restrict__ out_rope_starts,   // [num_reqs * groups]
    int64_t* __restrict__ out_scatter_starts,// [num_reqs * groups]
    float norm_eps,
    int64_t table_cols,
    int64_t block_size,
    int64_t per_req_q,
    int64_t groups_per_req,
    int32_t is_tree_2l = 0) {
  // W10E_PAIR_POOL_NORM_TREE2L
  constexpr int64_t kDim = 512;
  const int64_t group = static_cast<int64_t>(blockIdx.x);
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int64_t q_base = req * per_req_q;
  const int64_t start = positions[q_base];
  // Wave 10A: Unified 2-branch tree across Q in {6, 8, 10} (b_slot = Q-2)!
  const int64_t b_slot_orig = per_req_q - 2;
  const int64_t pos_b = (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16)
                            ? positions[q_base + b_slot_orig]
                            : int64_t{-1};
  const bool is_wide_cu = ((per_req_q == 12 || per_req_q == 16) && pos_b == start + 2);
  const int64_t b_slot = is_wide_cu ? (group * 2) : b_slot_orig;
  const int64_t branch_depth = is_wide_cu
      ? ((group >= 3) ? ((per_req_q == 12) ? ((group >= 5) ? 1 : 0) : ((group >= 6) ? 1 : 0)) : -1)
      : ((pos_b == start + 1) ? 0 : ((pos_b == start + 2) ? 1 : -1));
  const bool is_branch_grp = is_wide_cu ? (group >= 3) : (branch_depth >= 0 && group == (groups_per_req - 1));
  const int64_t out_row = req * groups_per_req + group;

  int64_t rope_pos = (start / 2 + group) * 2;
  int64_t scat_pos = rope_pos;
  const float* v0_ptr = nullptr;
  const float* s0_ptr = nullptr;
  const float* v1_ptr = nullptr;
  const float* s1_ptr = nullptr;

  if (is_branch_grp && branch_depth == 0) {
    if ((start & 1) == 0) {
      rope_pos = start;
      scat_pos = start + b_slot;
      v0_ptr = fused_kv_gate + (q_base + 0) * (2 * kDim);
      s0_ptr = v0_ptr + kDim;
      v1_ptr = fused_kv_gate + (q_base + b_slot) * (2 * kDim);
      s1_ptr = v1_ptr + kDim;
    } else {
      rope_pos = start + 1;
      scat_pos = start + b_slot - 1;
      v0_ptr = fused_kv_gate + (q_base + ((!is_wide_cu && is_tree_2l) ? int64_t{1} : b_slot)) * (2 * kDim);
      s0_ptr = v0_ptr + kDim;
      v1_ptr = fused_kv_gate + (q_base + b_slot + 1) * (2 * kDim);
      s1_ptr = v1_ptr + kDim;
    }
  } else if (is_branch_grp && branch_depth == 1) {
    if ((start & 1) == 0) {
      // EVEN start: (alt1=b_slot at 2m+2, alt2=b_slot+1 at 2m+3) -> rope=start+2, scratch=m+g_off
      rope_pos = start + 2;
      scat_pos = start + b_slot;
      v0_ptr = fused_kv_gate + (q_base + b_slot) * (2 * kDim);
      s0_ptr = v0_ptr + kDim;
      v1_ptr = fused_kv_gate + (q_base + b_slot + 1) * (2 * kDim);
      s1_ptr = v1_ptr + kDim;
    } else {
      // ODD start: (a0=slot 1 at 2m+2, alt1=b_slot at 2m+3) -> rope=start+1, scratch=m+g_off
      rope_pos = start + 1;
      scat_pos = start + b_slot - 1;
      v0_ptr = fused_kv_gate + (q_base + 1) * (2 * kDim);
      s0_ptr = v0_ptr + kDim;
      v1_ptr = fused_kv_gate + (q_base + b_slot) * (2 * kDim);
      s1_ptr = v1_ptr + kDim;
    }
  } else {
    const int64_t first_row = rope_pos - start;
    const TableT* req_tbl = swa_table + req * table_cols;
    const int64_t old_slot =
        (first_row < 0) ? state_slot(rope_pos, req_tbl, table_cols, block_size) : 0;
    v0_ptr = first_row >= 0
        ? (fused_kv_gate + (q_base + first_row) * (2 * kDim))
        : (value_state + old_slot * kDim);
    s0_ptr = first_row >= 0
        ? (fused_kv_gate + (q_base + first_row) * (2 * kDim) + kDim)
        : (score_state + old_slot * kDim);
    v1_ptr = fused_kv_gate + (q_base + first_row + 1) * (2 * kDim);
    s1_ptr = v1_ptr + kDim;
  }
  if (threadIdx.x == 0) {
    out_rope_starts[out_row] = rope_pos;
    out_scatter_starts[out_row] = scat_pos;
  }

  const int32_t tid = threadIdx.x;  // 0..127 -> 1 float4 = 4 cols -> 512 cols total!
  const float4 v0 = reinterpret_cast<const float4*>(v0_ptr)[tid];
  const float4 s0 = reinterpret_cast<const float4*>(s0_ptr)[tid];
  const float4 v1 = reinterpret_cast<const float4*>(v1_ptr)[tid];
  const float4 s1 = reinterpret_cast<const float4*>(s1_ptr)[tid];

  auto pool_round = [](float a0, float b0, float a1, float b1) -> float {
    const float mx = fmaxf(b0, b1);
    const float e0 = __expf(b0 - mx);
    const float e1 = __expf(b1 - mx);
    const float inv = __frcp_rn(e0 + e1);
    const float res = fmaf(a0, e0 * inv, a1 * (e1 * inv));
    // Exact match to norm(pooled.to(kBFloat16))
    return static_cast<float>(static_cast<c10::BFloat16>(res));
  };

  const float r0 = pool_round(v0.x, s0.x, v1.x, s1.x);
  const float r1 = pool_round(v0.y, s0.y, v1.y, s1.y);
  const float r2 = pool_round(v0.z, s0.z, v1.z, s1.z);
  const float r3 = pool_round(v0.w, s0.w, v1.w, s1.w);

  float sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_wsq[4];
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  if (lane == 0) s_wsq[warp] = sq;
  __syncthreads();
  const float tot_sq = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
  const float inv_rms = rsqrtf(tot_sq * (1.0f / 512.0f) + norm_eps);

  const int64_t col = static_cast<int64_t>(tid) * 4;
  c10::BFloat16* dst = out_lat + out_row * kDim + col;
  dst[0] = static_cast<c10::BFloat16>(r0 * inv_rms * static_cast<float>(norm_w[col + 0]));
  dst[1] = static_cast<c10::BFloat16>(r1 * inv_rms * static_cast<float>(norm_w[col + 1]));
  dst[2] = static_cast<c10::BFloat16>(r2 * inv_rms * static_cast<float>(norm_w[col + 2]));
  dst[3] = static_cast<c10::BFloat16>(r3 * inv_rms * static_cast<float>(norm_w[col + 3]));
}

template <typename TableT>
__global__ void __launch_bounds__(128) w6j_batched_park_tail_512_kernel(
    const float* __restrict__ fused_kv_gate,
    const TableT* __restrict__ swa_table,
    float* __restrict__ value_state,
    float* __restrict__ score_state,
    const int64_t* __restrict__ positions,
    int64_t table_cols,
    int64_t block_size,
    int64_t per_req_q) {
  // W8O_PARK_TAIL_TREE2B
  constexpr int64_t kDim = 512;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t req = static_cast<int64_t>(blockIdx.y);
  const int64_t q_base = req * per_req_q;
  const int64_t start = positions[q_base];
  // Wave 10A: Unified 2-branch park_tail across Q in {6, 8, 10}
  const int64_t b_slot = per_req_q - 2;
  const int64_t pos_b = (per_req_q == 6 || per_req_q == 8 || per_req_q == 10 || per_req_q == 12 || per_req_q == 16)
                            ? positions[q_base + b_slot]
                            : int64_t{-1};
  const bool is_wide_pk = ((per_req_q == 12 || per_req_q == 16) && pos_b == start + 2);
  const bool is_tree_2b = !is_wide_pk && (pos_b == start + 1 || pos_b == start + 2);
  int64_t park_pos = start + row;
  if (is_wide_pk && row >= 6) {
    const int64_t logical_pos = positions[q_base + row];
    if ((logical_pos & 1) != 0) return;
    park_pos = (start + (start & 1)) + (row & ~int64_t{1});
  } else if (is_tree_2b && row >= b_slot) {
    const int64_t logical_pos = positions[q_base + row];
    if ((logical_pos & 1) != 0) return;
    park_pos = (start + (start & 1)) + b_slot;
  } else {
    if ((park_pos & 1) != 0) return;
  }
  const TableT* req_tbl = swa_table + req * table_cols;
  const int64_t slot = state_slot(park_pos, req_tbl, table_cols, block_size);
  const int32_t tid = threadIdx.x;
  const float4* v_src = reinterpret_cast<const float4*>(
      fused_kv_gate + (q_base + row) * (2 * kDim));
  const float4* s_src = reinterpret_cast<const float4*>(
      fused_kv_gate + (q_base + row) * (2 * kDim) + kDim);
  reinterpret_cast<float4*>(value_state + slot * kDim)[tid] = v_src[tid];
  reinterpret_cast<float4*>(score_state + slot * kDim)[tid] = s_src[tid];
}

}  // namespace

// W8O_PAIR_POOL_WRAPPER_TREE2B
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v41_pair_pool_verify_batched_norm_tree(
    const torch::Tensor& fused_kv_gate,
    const torch::Tensor& swa_table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& positions,
    const torch::Tensor& norm_weight,
    double norm_eps,
    int64_t block_size,
    int64_t num_reqs,
    int64_t per_req_q) {
  CHECK_EQ(per_req_q % 2, 0);
  CHECK_EQ(fused_kv_gate.size(0), num_reqs * per_req_q);
  CHECK_EQ(fused_kv_gate.size(1), 1024);
  CHECK_EQ(fused_kv_gate.scalar_type(), torch::kFloat32);
  CHECK_EQ(norm_weight.numel(), 512);
  CHECK_EQ(norm_weight.scalar_type(), torch::kBFloat16);
  CHECK_EQ(positions.scalar_type(), torch::kInt64);
  CHECK_EQ(swa_table.size(0), num_reqs);
  torch::DeviceGuard guard(fused_kv_gate.device());
  const torch::Tensor fg = fused_kv_gate.contiguous();
  const torch::Tensor tbl = swa_table.contiguous();
  const torch::Tensor pos = positions.contiguous();
  const torch::Tensor nw = norm_weight.contiguous();
  const int64_t groups_per_req = per_req_q / 2;
  const int64_t total_groups = num_reqs * groups_per_req;
  torch::Tensor out_lat = torch::empty(
      {total_groups, 512},
      fg.options().dtype(torch::kBFloat16));
  torch::Tensor out_rope_starts = torch::empty(
      {total_groups},
      fg.options().dtype(torch::kInt64));
  torch::Tensor out_scatter_starts = torch::empty(
      {total_groups},
      fg.options().dtype(torch::kInt64));
  const auto stream = current_musa_stream(fg.device());
  auto launch = [&](auto* tbl_ptr) {
    w6j_batched_pair_pool_norm_512_kernel<<<
        dim3(static_cast<uint32_t>(groups_per_req), static_cast<uint32_t>(num_reqs), 1),
        128, 0, stream>>>(
        fg.data_ptr<float>(),
        tbl_ptr,
        value_state.data_ptr<float>(),
        score_state.data_ptr<float>(),
        pos.data_ptr<int64_t>(),
        nw.data_ptr<c10::BFloat16>(),
        out_lat.data_ptr<c10::BFloat16>(),
        out_rope_starts.data_ptr<int64_t>(),
        out_scatter_starts.data_ptr<int64_t>(),
        static_cast<float>(norm_eps),
        tbl.size(1),
        block_size,
        per_req_q,
        groups_per_req,
        w10e_tree_2l_active_for_batch(num_reqs, per_req_q));
    w6j_batched_park_tail_512_kernel<<<
        dim3(static_cast<uint32_t>(per_req_q), static_cast<uint32_t>(num_reqs), 1),
        128, 0, stream>>>(
        fg.data_ptr<float>(),
        tbl_ptr,
        value_state.data_ptr<float>(),
        score_state.data_ptr<float>(),
        pos.data_ptr<int64_t>(),
        tbl.size(1),
        block_size,
        per_req_q);
  };
  if (tbl.scalar_type() == torch::kInt32) {
    launch(tbl.data_ptr<int32_t>());
  } else {
    launch(tbl.data_ptr<int64_t>());
  }
  check_musa_kernel_launch("V4.1 W6J batched pair pool norm + park");
  return {out_lat, out_rope_starts, out_scatter_starts};
}

std::tuple<torch::Tensor, torch::Tensor>
deepseek_v41_pair_pool_verify_batched_norm(
    const torch::Tensor& fused_kv_gate,
    const torch::Tensor& swa_table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& positions,
    const torch::Tensor& norm_weight,
    double norm_eps,
    int64_t block_size,
    int64_t num_reqs,
    int64_t per_req_q) {
  auto [lat, rs, ss] = deepseek_v41_pair_pool_verify_batched_norm_tree(
      fused_kv_gate, swa_table, value_state, score_state, positions,
      norm_weight, norm_eps, block_size, num_reqs, per_req_q);
  (void)ss;
  return {lat, rs};
}

}  // namespace xllm::kernel::musa
