/* Copyright 2026 The xLLM Authors.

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

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/qwen4/kernel_utils.cuh"

namespace xllm::kernel::musa {
using namespace qwen4_detail;
namespace {

__global__ void __launch_bounds__(kThreads)
    qwen4_mul_sigmoid_gate_vec8_kernel(const Bf16* __restrict__ output,
                                       const Bf16* __restrict__ gate,
                                       Bf16* __restrict__ out,
                                       int32_t rows,
                                       int32_t num_heads,
                                       int32_t head_dim,
                                       int64_t gate_row_stride,
                                       int64_t gate_head_stride) {
  const int32_t vecs_per_head = head_dim / kBf16PerVec;
  const int32_t vecs_per_row = num_heads * vecs_per_head;
  const int64_t total_vecs = static_cast<int64_t>(rows) * vecs_per_row;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const int32_t row = static_cast<int32_t>(idx / vecs_per_row);
  const int32_t rem = static_cast<int32_t>(idx % vecs_per_row);
  const int32_t head = rem / vecs_per_head;
  const int32_t vec = rem % vecs_per_head;

  const Bf16* g_ptr = gate + static_cast<int64_t>(row) * gate_row_stride +
                      static_cast<int64_t>(head) * gate_head_stride +
                      vec * kBf16PerVec;

  float of[8];
  float gf[8];
  unpack_bf16x8(reinterpret_cast<const uint4*>(output)[idx], of);
  unpack_bf16x8(*reinterpret_cast<const uint4*>(g_ptr), gf);
  float yf[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    yf[i] = of[i] * bf16_round(sigmoid_f32(gf[i]));
  }
  reinterpret_cast<uint4*>(out)[idx] = pack_bf16x8(yf);
}

}  // namespace

torch::Tensor qwen4_mul_sigmoid_gate(const torch::Tensor& output,
                                     const torch::Tensor& gate) {
  auto o_c = output.contiguous();
  CHECK_EQ(o_c.dim(), 3);
  CHECK_EQ(gate.dim(), 3);
  CHECK_EQ(o_c.sizes(), gate.sizes());
  CHECK_EQ(o_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(gate.scalar_type(), torch::kBFloat16);
  const int64_t rows = o_c.size(0);
  const int64_t num_heads = o_c.size(1);
  const int64_t head_dim = o_c.size(2);
  CHECK_EQ(head_dim % kBf16PerVec, 0);

  auto g_ref = (gate.stride(2) == 1 && gate.stride(1) % kBf16PerVec == 0 &&
                gate.stride(0) % kBf16PerVec == 0 && is_16b_aligned(gate))
                   ? gate
                   : gate.contiguous();
  CHECK(is_16b_aligned(o_c) && is_16b_aligned(g_ref));

  auto out = torch::empty({rows, num_heads * head_dim}, o_c.options());
  if (rows == 0) {
    return out;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(o_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int64_t total_vecs = rows * num_heads * (head_dim / kBf16PerVec);
  const int32_t blocks =
      static_cast<int32_t>((total_vecs + kThreads - 1) / kThreads);
  qwen4_mul_sigmoid_gate_vec8_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const Bf16*>(o_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(g_ref.data_ptr<c10::BFloat16>()),
      reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(num_heads),
      static_cast<int32_t>(head_dim),
      g_ref.stride(0),
      g_ref.stride(1));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

namespace {

template <typename PosT, typename SelectedT, typename LenT>
__global__ void __launch_bounds__(256) mtp_prepare_draft_step_metadata_kernel(
    const PosT* __restrict__ positions,
    int64_t pos_row_stride,
    int64_t pos_col_stride,
    int32_t pos_rows,
    int64_t pos_cols,
    const int32_t* __restrict__ block_table,
    int64_t bt_row_stride,
    int64_t bt_rows,
    int32_t max_blocks,
    const SelectedT* __restrict__ selected_rows,
    const LenT* __restrict__ lengths,
    int64_t len_step_stride,
    int64_t len_req_stride,
    int32_t steps,
    int32_t batch,
    int32_t page_size,
    PosT* __restrict__ step_positions,
    int32_t* __restrict__ table_out,
    int32_t* __restrict__ slots_out,
    int32_t* __restrict__ cu_seqlens_out) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t i = tid; i <= batch; i += blockDim.x) {
    cu_seqlens_out[i] = i;
  }
  const int32_t total_bt = batch * max_blocks;
  for (int32_t idx = tid; idx < total_bt; idx += blockDim.x) {
    const int32_t b = idx / max_blocks;
    const int32_t blk = idx - b * max_blocks;
    const int64_t raw_sel = static_cast<int64_t>(selected_rows[b]);
    if (raw_sel >= bt_rows) {
      __trap();
    }
    const int64_t sel = raw_sel < 0 ? 0 : raw_sel;
    table_out[idx] = block_table[sel * bt_row_stride + blk];
  }
  const int32_t total_sb = steps * batch;
  const int64_t max_valid_len =
      static_cast<int64_t>(max_blocks) * static_cast<int64_t>(page_size);
  for (int32_t idx = tid; idx < total_sb; idx += blockDim.x) {
    const int32_t s = idx / batch;
    const int32_t b = idx - s * batch;
    const int64_t raw_sel = static_cast<int64_t>(selected_rows[b]);
    if (raw_sel >= pos_cols) {
      __trap();
    }
    const int64_t sel = raw_sel < 0 ? 0 : raw_sel;
    for (int32_t pr = 0; pr < pos_rows; ++pr) {
      const PosT base_pos =
          positions[static_cast<int64_t>(pr) * pos_row_stride +
                    sel * pos_col_stride];
      step_positions[(static_cast<int64_t>(s) * pos_rows + pr) * batch + b] =
          base_pos + static_cast<PosT>(s + 1);
    }
    if (raw_sel < 0) {
      slots_out[idx] = -1;
    } else {
      if (raw_sel >= bt_rows) {
        __trap();
      }
      const int64_t len = static_cast<int64_t>(
          lengths[static_cast<int64_t>(s) * len_step_stride +
                  static_cast<int64_t>(b) * len_req_stride]);
      if (len < 1 || len > max_valid_len) {
        __trap();
      }
      const int64_t cache_pos = len - 1;
      const int64_t page_idx = cache_pos / page_size;
      const int64_t page_off = cache_pos - page_idx * page_size;
      const int32_t block_id = block_table[sel * bt_row_stride + page_idx];
      slots_out[idx] = block_id * page_size + static_cast<int32_t>(page_off);
    }
  }
}

template <typename PosT, typename SelectedT>
void launch_mtp_prepare_meta(const torch::Tensor& positions,
                             const torch::Tensor& block_table,
                             const torch::Tensor& selected_rows,
                             const torch::Tensor& lengths,
                             int32_t page_size,
                             torch::Tensor& step_positions,
                             torch::Tensor& table_out,
                             torch::Tensor& slots_out,
                             torch::Tensor& cu_seqlens_out,
                             musaStream_t stream) {
  const int32_t pos_rows =
      positions.dim() == 2 ? static_cast<int32_t>(positions.size(0)) : 1;
  const int64_t pos_cols = static_cast<int64_t>(positions.size(-1));
  const int64_t pos_row_stride = positions.dim() == 2 ? positions.stride(0) : 0;
  const int64_t pos_col_stride =
      positions.dim() == 2 ? positions.stride(1) : positions.stride(0);
  const int32_t steps = static_cast<int32_t>(lengths.size(0));
  const int32_t batch = static_cast<int32_t>(selected_rows.size(0));
  const int64_t bt_rows = static_cast<int64_t>(block_table.size(0));
  const int32_t max_blocks = static_cast<int32_t>(block_table.size(1));
  if (lengths.scalar_type() == torch::kInt32) {
    mtp_prepare_draft_step_metadata_kernel<PosT, SelectedT, int32_t>
        <<<1, 256, 0, stream>>>(positions.data_ptr<PosT>(),
                                pos_row_stride,
                                pos_col_stride,
                                pos_rows,
                                pos_cols,
                                block_table.data_ptr<int32_t>(),
                                block_table.stride(0),
                                bt_rows,
                                max_blocks,
                                selected_rows.data_ptr<SelectedT>(),
                                lengths.data_ptr<int32_t>(),
                                lengths.stride(0),
                                lengths.stride(1),
                                steps,
                                batch,
                                page_size,
                                step_positions.data_ptr<PosT>(),
                                table_out.data_ptr<int32_t>(),
                                slots_out.data_ptr<int32_t>(),
                                cu_seqlens_out.data_ptr<int32_t>());
  } else {
    mtp_prepare_draft_step_metadata_kernel<PosT, SelectedT, int64_t>
        <<<1, 256, 0, stream>>>(positions.data_ptr<PosT>(),
                                pos_row_stride,
                                pos_col_stride,
                                pos_rows,
                                pos_cols,
                                block_table.data_ptr<int32_t>(),
                                block_table.stride(0),
                                bt_rows,
                                max_blocks,
                                selected_rows.data_ptr<SelectedT>(),
                                lengths.data_ptr<int64_t>(),
                                lengths.stride(0),
                                lengths.stride(1),
                                steps,
                                batch,
                                page_size,
                                step_positions.data_ptr<PosT>(),
                                table_out.data_ptr<int32_t>(),
                                slots_out.data_ptr<int32_t>(),
                                cu_seqlens_out.data_ptr<int32_t>());
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
mtp_prepare_draft_step_metadata(const torch::Tensor& positions,
                                const torch::Tensor& block_table,
                                const torch::Tensor& selected_rows,
                                const torch::Tensor& lengths,
                                int64_t page_size) {
  CHECK(positions.dim() == 1 ||
        (positions.dim() == 2 && positions.size(0) == 3));
  CHECK(positions.scalar_type() == torch::kInt32 ||
        positions.scalar_type() == torch::kInt64);
  CHECK(block_table.dim() == 2 && block_table.scalar_type() == torch::kInt32 &&
        block_table.stride(1) == 1);
  CHECK(selected_rows.dim() == 1 &&
        (selected_rows.scalar_type() == torch::kInt32 ||
         selected_rows.scalar_type() == torch::kInt64));
  CHECK(lengths.dim() == 2 && (lengths.scalar_type() == torch::kInt32 ||
                               lengths.scalar_type() == torch::kInt64));
  TORCH_CHECK(positions.device().is_privateuseone(),
              "mtp_prepare_draft_step_metadata requires MUSA tensors");
  TORCH_CHECK(
      block_table.device() == positions.device() &&
          selected_rows.device() == positions.device() &&
          lengths.device() == positions.device(),
      "mtp_prepare_draft_step_metadata inputs must be on the same MUSA device");
  CHECK_EQ(lengths.size(1), selected_rows.size(0));
  CHECK_GT(page_size, 0);
  const int64_t steps = lengths.size(0);
  const int64_t batch = selected_rows.size(0);
  const int64_t max_blocks = block_table.size(1);
  if (batch > 0) {
    TORCH_CHECK(positions.size(-1) > 0,
                "mtp_prepare_draft_step_metadata requires non-empty positions");
    TORCH_CHECK(
        block_table.size(0) > 0,
        "mtp_prepare_draft_step_metadata requires non-empty block_table");
  }
  auto sel_c = selected_rows.is_contiguous() ? selected_rows
                                             : selected_rows.contiguous();
  auto step_positions =
      positions.dim() == 2
          ? torch::empty({steps, positions.size(0), batch}, positions.options())
          : torch::empty({steps, batch}, positions.options());
  auto table_out = torch::empty({batch, max_blocks}, block_table.options());
  auto slots_out =
      torch::empty({steps, batch}, block_table.options().dtype(torch::kInt32));
  auto cu_seqlens_out =
      torch::empty({batch + 1}, block_table.options().dtype(torch::kInt32));
  const c10::musa::OptionalMUSAGuard device_guard(device_of(positions));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (positions.scalar_type() == torch::kInt64 &&
      sel_c.scalar_type() == torch::kInt64) {
    launch_mtp_prepare_meta<int64_t, int64_t>(positions,
                                              block_table,
                                              sel_c,
                                              lengths,
                                              static_cast<int32_t>(page_size),
                                              step_positions,
                                              table_out,
                                              slots_out,
                                              cu_seqlens_out,
                                              stream);
  } else if (positions.scalar_type() == torch::kInt64 &&
             sel_c.scalar_type() == torch::kInt32) {
    launch_mtp_prepare_meta<int64_t, int32_t>(positions,
                                              block_table,
                                              sel_c,
                                              lengths,
                                              static_cast<int32_t>(page_size),
                                              step_positions,
                                              table_out,
                                              slots_out,
                                              cu_seqlens_out,
                                              stream);
  } else if (positions.scalar_type() == torch::kInt32 &&
             sel_c.scalar_type() == torch::kInt64) {
    launch_mtp_prepare_meta<int32_t, int64_t>(positions,
                                              block_table,
                                              sel_c,
                                              lengths,
                                              static_cast<int32_t>(page_size),
                                              step_positions,
                                              table_out,
                                              slots_out,
                                              cu_seqlens_out,
                                              stream);
  } else {
    launch_mtp_prepare_meta<int32_t, int32_t>(positions,
                                              block_table,
                                              sel_c,
                                              lengths,
                                              static_cast<int32_t>(page_size),
                                              step_positions,
                                              table_out,
                                              slots_out,
                                              cu_seqlens_out,
                                              stream);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {step_positions, table_out, slots_out, cu_seqlens_out};
}

}  // namespace xllm::kernel::musa
