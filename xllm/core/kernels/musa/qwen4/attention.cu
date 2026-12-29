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
#include <type_traits>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/qwen4/kernel_utils.cuh"

namespace xllm::kernel::musa {
using namespace qwen4_detail;
namespace {

// On MP31 mcc, __trap() inflates localSizeBytes to 16 KiB/thread, causing
// musaGraphInstantiate to allocate ~1 MiB * blockDim per graph executable.
// A volatile null store triggers musaErrorIllegalAddress (700) with 0B stack.
__device__ __forceinline__ void musa_device_trap() {
  *reinterpret_cast<volatile int32_t*>(static_cast<uintptr_t>(0)) = 0;
}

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

template <typename TableT>
__device__ __forceinline__ float load_table_f32(const TableT* ptr, int64_t idx);

template <>
__device__ __forceinline__ float load_table_f32<Bf16>(const Bf16* ptr,
                                                      int64_t idx) {
  return __bfloat162float(ptr[idx]);
}

template <>
__device__ __forceinline__ float load_table_f32<float>(const float* ptr,
                                                       int64_t idx) {
  return ptr[idx];
}

template <typename TableT>
__global__ void __launch_bounds__(kThreads)
    vision_qkv_rotary_vec4_kernel(const Bf16* __restrict__ qkv,
                                  const TableT* __restrict__ cos_table,
                                  const TableT* __restrict__ sin_table,
                                  Bf16* __restrict__ output,
                                  int32_t tokens,
                                  int32_t heads,
                                  int32_t dim) {
  const int32_t half_d = dim >> 1;
  const int32_t vecs_per_half = half_d >> 2;
  const int32_t vecs_per_token = heads * vecs_per_half;
  const int64_t total_vecs = static_cast<int64_t>(tokens) * vecs_per_token;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) {
    return;
  }
  const int32_t token = static_cast<int32_t>(idx / vecs_per_token);
  const int32_t rem = static_cast<int32_t>(idx % vecs_per_token);
  const int32_t head = rem / vecs_per_half;
  const int32_t d0 = (rem % vecs_per_half) << 2;
  const int32_t d1 = d0 + half_d;

  const int64_t cs_base = static_cast<int64_t>(token) * dim;
  float c0[4], s0[4], c1[4], s1[4];
  if constexpr (std::is_same_v<TableT, Bf16>) {
    unpack_bf16x4(*reinterpret_cast<const uint2*>(cos_table + cs_base + d0),
                  c0);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(sin_table + cs_base + d0),
                  s0);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(cos_table + cs_base + d1),
                  c1);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(sin_table + cs_base + d1),
                  s1);
  } else {
    const float4 cv0 =
        *reinterpret_cast<const float4*>(cos_table + cs_base + d0);
    const float4 sv0 =
        *reinterpret_cast<const float4*>(sin_table + cs_base + d0);
    const float4 cv1 =
        *reinterpret_cast<const float4*>(cos_table + cs_base + d1);
    const float4 sv1 =
        *reinterpret_cast<const float4*>(sin_table + cs_base + d1);
    c0[0] = cv0.x;
    c0[1] = cv0.y;
    c0[2] = cv0.z;
    c0[3] = cv0.w;
    s0[0] = sv0.x;
    s0[1] = sv0.y;
    s0[2] = sv0.z;
    s0[3] = sv0.w;
    c1[0] = cv1.x;
    c1[1] = cv1.y;
    c1[2] = cv1.z;
    c1[3] = cv1.w;
    s1[0] = sv1.x;
    s1[1] = sv1.y;
    s1[2] = sv1.z;
    s1[3] = sv1.w;
  }

  const int64_t plane_stride_in = static_cast<int64_t>(heads) * dim;
  const int64_t token_in = static_cast<int64_t>(token) * 3 * plane_stride_in +
                           static_cast<int64_t>(head) * dim;
  const int64_t plane_stride_out =
      static_cast<int64_t>(tokens) * plane_stride_in;
  const int64_t token_out = static_cast<int64_t>(token) * plane_stride_in +
                            static_cast<int64_t>(head) * dim;

#pragma unroll
  for (int32_t plane = 0; plane < 2; ++plane) {
    const Bf16* src = qkv + token_in + plane * plane_stride_in;
    Bf16* dst = output + plane * plane_stride_out + token_out;
    float x0[4], x1[4], y0[4], y1[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(src + d0), x0);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(src + d1), x1);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      y0[i] = x0[i] * c0[i] + (-x1[i]) * s0[i];
      y1[i] = x1[i] * c1[i] + x0[i] * s1[i];
    }
    *reinterpret_cast<uint2*>(dst + d0) = pack_bf16x4(y0);
    *reinterpret_cast<uint2*>(dst + d1) = pack_bf16x4(y1);
  }
  const Bf16* v_src = qkv + token_in + 2 * plane_stride_in;
  Bf16* v_dst = output + 2 * plane_stride_out + token_out;
  *reinterpret_cast<uint2*>(v_dst + d0) =
      *reinterpret_cast<const uint2*>(v_src + d0);
  *reinterpret_cast<uint2*>(v_dst + d1) =
      *reinterpret_cast<const uint2*>(v_src + d1);
}

template <typename TableT>
__global__ void __launch_bounds__(kThreads)
    vision_qkv_rotary_scalar_kernel(const Bf16* __restrict__ qkv,
                                    const TableT* __restrict__ cos_table,
                                    const TableT* __restrict__ sin_table,
                                    Bf16* __restrict__ output,
                                    int32_t tokens,
                                    int32_t heads,
                                    int32_t dim) {
  const int32_t half_d = dim >> 1;
  const int32_t elems_per_token = heads * half_d;
  const int64_t total = static_cast<int64_t>(tokens) * elems_per_token;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const int32_t token = static_cast<int32_t>(idx / elems_per_token);
  const int32_t rem = static_cast<int32_t>(idx % elems_per_token);
  const int32_t head = rem / half_d;
  const int32_t d0 = rem % half_d;
  const int32_t d1 = d0 + half_d;

  const int64_t cs_base = static_cast<int64_t>(token) * dim;
  const float c0 = load_table_f32(cos_table, cs_base + d0);
  const float s0 = load_table_f32(sin_table, cs_base + d0);
  const float c1 = load_table_f32(cos_table, cs_base + d1);
  const float s1 = load_table_f32(sin_table, cs_base + d1);

  const int64_t plane_stride_in = static_cast<int64_t>(heads) * dim;
  const int64_t token_in = static_cast<int64_t>(token) * 3 * plane_stride_in +
                           static_cast<int64_t>(head) * dim;
  const int64_t plane_stride_out =
      static_cast<int64_t>(tokens) * plane_stride_in;
  const int64_t token_out = static_cast<int64_t>(token) * plane_stride_in +
                            static_cast<int64_t>(head) * dim;

#pragma unroll
  for (int32_t plane = 0; plane < 2; ++plane) {
    const Bf16* src = qkv + token_in + plane * plane_stride_in;
    Bf16* dst = output + plane * plane_stride_out + token_out;
    const float x0 = __bfloat162float(src[d0]);
    const float x1 = __bfloat162float(src[d1]);
    dst[d0] = __float2bfloat16_rn(x0 * c0 + (-x1) * s0);
    dst[d1] = __float2bfloat16_rn(x1 * c1 + x0 * s1);
  }
  const Bf16* v_src = qkv + token_in + 2 * plane_stride_in;
  Bf16* v_dst = output + 2 * plane_stride_out + token_out;
  v_dst[d0] = v_src[d0];
  v_dst[d1] = v_src[d1];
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
      musa_device_trap();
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
      musa_device_trap();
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
        musa_device_trap();
      }
      const int64_t len = static_cast<int64_t>(
          lengths[static_cast<int64_t>(s) * len_step_stride +
                  static_cast<int64_t>(b) * len_req_stride]);
      if (len < 1 || len > max_valid_len) {
        musa_device_trap();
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

torch::Tensor vision_qkv_rotary(const torch::Tensor& qkv,
                                const torch::Tensor& cos_table,
                                const torch::Tensor& sin_table) {
  CHECK(qkv.device().is_privateuseone()) << "vision_qkv_rotary requires MUSA";
  CHECK_EQ(cos_table.device(), qkv.device());
  CHECK_EQ(sin_table.device(), qkv.device());
  auto qkv_c = qkv.contiguous();
  CHECK_EQ(qkv_c.dim(), 4);
  CHECK_EQ(qkv_c.size(1), 3);
  CHECK_EQ(qkv_c.scalar_type(), torch::kBFloat16);
  const int64_t tokens = qkv_c.size(0);
  const int64_t heads = qkv_c.size(2);
  const int64_t dim = qkv_c.size(3);
  CHECK_EQ(dim % 2, 0);
  CHECK_LE(tokens, INT32_MAX);
  CHECK_LE(heads, INT32_MAX);
  CHECK_LE(dim, INT32_MAX);
  CHECK_LE(heads * (dim / 2), INT32_MAX);

  auto cos_c = cos_table.reshape({tokens, dim}).contiguous();
  auto sin_c = sin_table.reshape({tokens, dim}).contiguous();
  CHECK_EQ(cos_c.scalar_type(), sin_c.scalar_type());
  CHECK(cos_c.scalar_type() == torch::kBFloat16 ||
        cos_c.scalar_type() == torch::kFloat32);

  auto output = torch::empty({3, tokens, heads, dim}, qkv_c.options());
  if (tokens == 0 || heads == 0 || dim == 0) {
    return output;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(qkv_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const auto* qkv_ptr =
      reinterpret_cast<const Bf16*>(qkv_c.data_ptr<c10::BFloat16>());
  auto* out_ptr = reinterpret_cast<Bf16*>(output.data_ptr<c10::BFloat16>());
  const int64_t half_d = dim / 2;
  CHECK_LE(tokens * heads * half_d, static_cast<int64_t>(INT32_MAX) * kThreads);
  const bool vec4_ok =
      (half_d % 4 == 0) && (reinterpret_cast<uintptr_t>(qkv_ptr) % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(out_ptr) % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(cos_c.data_ptr()) % 16 == 0) &&
      (reinterpret_cast<uintptr_t>(sin_c.data_ptr()) % 16 == 0);

  if (vec4_ok) {
    const int64_t total_vecs = tokens * heads * (half_d / 4);
    const int32_t blocks =
        static_cast<int32_t>((total_vecs + kThreads - 1) / kThreads);
    if (cos_c.scalar_type() == torch::kBFloat16) {
      vision_qkv_rotary_vec4_kernel<Bf16><<<blocks, kThreads, 0, stream>>>(
          qkv_ptr,
          reinterpret_cast<const Bf16*>(cos_c.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const Bf16*>(sin_c.data_ptr<c10::BFloat16>()),
          out_ptr,
          static_cast<int32_t>(tokens),
          static_cast<int32_t>(heads),
          static_cast<int32_t>(dim));
    } else {
      vision_qkv_rotary_vec4_kernel<float>
          <<<blocks, kThreads, 0, stream>>>(qkv_ptr,
                                            cos_c.data_ptr<float>(),
                                            sin_c.data_ptr<float>(),
                                            out_ptr,
                                            static_cast<int32_t>(tokens),
                                            static_cast<int32_t>(heads),
                                            static_cast<int32_t>(dim));
    }
  } else {
    const int64_t total = tokens * heads * half_d;
    const int32_t blocks =
        static_cast<int32_t>((total + kThreads - 1) / kThreads);
    if (cos_c.scalar_type() == torch::kBFloat16) {
      vision_qkv_rotary_scalar_kernel<Bf16><<<blocks, kThreads, 0, stream>>>(
          qkv_ptr,
          reinterpret_cast<const Bf16*>(cos_c.data_ptr<c10::BFloat16>()),
          reinterpret_cast<const Bf16*>(sin_c.data_ptr<c10::BFloat16>()),
          out_ptr,
          static_cast<int32_t>(tokens),
          static_cast<int32_t>(heads),
          static_cast<int32_t>(dim));
    } else {
      vision_qkv_rotary_scalar_kernel<float>
          <<<blocks, kThreads, 0, stream>>>(qkv_ptr,
                                            cos_c.data_ptr<float>(),
                                            sin_c.data_ptr<float>(),
                                            out_ptr,
                                            static_cast<int32_t>(tokens),
                                            static_cast<int32_t>(heads),
                                            static_cast<int32_t>(dim));
    }
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

}  // namespace xllm::kernel::musa
