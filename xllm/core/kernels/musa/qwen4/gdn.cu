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
    gdn_copy_single_row_vec16_kernel(uint4* __restrict__ state,
                                     const int32_t* __restrict__ read_idx,
                                     const int32_t* __restrict__ write_idx,
                                     const bool* __restrict__ valid,
                                     int32_t num_slots,
                                     int64_t row_vecs) {
  const int32_t w = write_idx[0];
  if (w <= 0 || w >= num_slots) {
    return;
  }
  const int32_t r = read_idx[0];
  const bool v = valid[0];
  if (v && r == w) {
    return;
  }
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= row_vecs) {
    return;
  }
  uint4* dst = state + static_cast<int64_t>(w) * row_vecs;
  if (v && r >= 0 && r < num_slots) {
    const uint4* src = state + static_cast<int64_t>(r) * row_vecs;
    dst[idx] = src[idx];
  } else {
    dst[idx] = make_uint4(0, 0, 0, 0);
  }
}

__global__ void __launch_bounds__(kThreads)
    gdn_gather_rows_vec16_kernel(const uint4* __restrict__ state,
                                 uint4* __restrict__ tmp,
                                 const int32_t* __restrict__ read_idx,
                                 const int32_t* __restrict__ write_idx,
                                 const bool* __restrict__ valid,
                                 int32_t rows,
                                 int32_t num_slots,
                                 int64_t row_vecs) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (row >= rows) {
    return;
  }
  const int32_t w = write_idx[row];
  const int32_t r = read_idx[row];
  const bool v = valid[row];
  if (w <= 0 || w >= num_slots || (v && r == w)) {
    return;
  }
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= row_vecs) {
    return;
  }
  uint4* dst = tmp + static_cast<int64_t>(row) * row_vecs;
  if (v && r >= 0 && r < num_slots) {
    const uint4* src = state + static_cast<int64_t>(r) * row_vecs;
    dst[idx] = src[idx];
  } else {
    dst[idx] = make_uint4(0, 0, 0, 0);
  }
}

__global__ void __launch_bounds__(kThreads)
    gdn_scatter_rows_vec16_kernel(const uint4* __restrict__ tmp,
                                  uint4* __restrict__ state,
                                  const int32_t* __restrict__ read_idx,
                                  const int32_t* __restrict__ write_idx,
                                  const bool* __restrict__ valid,
                                  int32_t rows,
                                  int32_t num_slots,
                                  int64_t row_vecs) {
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  if (row >= rows) {
    return;
  }
  const int32_t w = write_idx[row];
  const int32_t r = read_idx[row];
  const bool v = valid[row];
  if (w <= 0 || w >= num_slots || (v && r == w)) {
    return;
  }
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= row_vecs) {
    return;
  }
  const uint4* src = tmp + static_cast<int64_t>(row) * row_vecs;
  uint4* dst = state + static_cast<int64_t>(w) * row_vecs;
  dst[idx] = src[idx];
}

// 16-lane subwarp-per-head (16 lanes x 8 BF16 = 128, 16B uint4) vectorized
// GDN sigmoid-gated RMSNorm: 16 heads per 256-thread CTA, full 16B coalescing.
__global__ void __launch_bounds__(kThreads)
    qwen4_sigmoid_gated_rms_norm_h128_vec8_kernel(
        const Bf16* __restrict__ values,
        const Bf16* __restrict__ gate,
        const Bf16* __restrict__ weight,
        Bf16* __restrict__ out,
        int64_t val_row_stride,
        int64_t gate_row_stride,
        int32_t rows,
        int32_t heads,
        float eps) {
  const int32_t subwarp = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 15;
  const int32_t rh = static_cast<int32_t>(blockIdx.x) * 16 + subwarp;
  if (rh >= rows * heads) {
    return;
  }
  const int32_t row = rh / heads;
  const int32_t head = rh % heads;
  const int32_t col = lane * 8;

  const Bf16* v_ptr =
      values + static_cast<int64_t>(row) * val_row_stride + head * 128 + col;
  const Bf16* g_ptr =
      gate + static_cast<int64_t>(row) * gate_row_stride + head * 128 + col;
  Bf16* o_ptr = out + static_cast<int64_t>(rh) * 128 + col;

  float xv[8];
  float gv[8];
  float wv[8];
  unpack_bf16x8(*reinterpret_cast<const uint4*>(v_ptr), xv);
  unpack_bf16x8(*reinterpret_cast<const uint4*>(g_ptr), gv);
  unpack_bf16x8(*reinterpret_cast<const uint4*>(weight + col), wv);

  float sq = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    sq = fmaf(xv[i], xv[i], sq);
  }
#pragma unroll
  for (int32_t off = 8; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 16);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  float yv[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    yv[i] = xv[i] * inv_rms * wv[i] * sigmoid_f32(gv[i]);
  }
  *reinterpret_cast<uint4*>(o_ptr) = pack_bf16x8(yv);
}

// Warp-per-head (32 lanes x 4 BF16 = 128) fallback for 8B-aligned inputs.
__global__ void __launch_bounds__(kThreads)
    qwen4_sigmoid_gated_rms_norm_h128_kernel(const Bf16* __restrict__ values,
                                             const Bf16* __restrict__ gate,
                                             const Bf16* __restrict__ weight,
                                             Bf16* __restrict__ out,
                                             int64_t val_row_stride,
                                             int64_t gate_row_stride,
                                             int32_t rows,
                                             int32_t heads,
                                             float eps) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / kWarpThreads;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % kWarpThreads;
  const int32_t rh = static_cast<int32_t>(blockIdx.x) * kWarps + warp;
  if (rh >= rows * heads) {
    return;
  }
  const int32_t row = rh / heads;
  const int32_t head = rh % heads;
  const int32_t col = lane * 4;

  const Bf16* v_ptr =
      values + static_cast<int64_t>(row) * val_row_stride + head * 128 + col;
  const Bf16* g_ptr =
      gate + static_cast<int64_t>(row) * gate_row_stride + head * 128 + col;
  Bf16* o_ptr = out + static_cast<int64_t>(rh) * 128 + col;

  float xv[4];
  float gv[4];
  float wv[4];
  unpack_bf16x4(*reinterpret_cast<const uint2*>(v_ptr), xv);
  unpack_bf16x4(*reinterpret_cast<const uint2*>(g_ptr), gv);
  unpack_bf16x4(*reinterpret_cast<const uint2*>(weight + col), wv);

  float sq = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    sq = fmaf(xv[i], xv[i], sq);
  }
  sq = warp_reduce_sum(sq);
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  float yv[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    yv[i] = xv[i] * inv_rms * wv[i] * sigmoid_f32(gv[i]);
  }
  *reinterpret_cast<uint2*>(o_ptr) = pack_bf16x4(yv);
}

// Single-CTA update of all persistent GdnSpecVerifyMetadata tensors in one
// kernel launch (replaces ~20 Python GPU tensor ops + fills + copies per step).
template <typename ReadIndexT, typename WriteIndexT, typename AccIndexT>
__global__ void __launch_bounds__(256)
    gdn_update_verify_metadata_kernel(const ReadIndexT* __restrict__ src_read,
                                      const WriteIndexT* __restrict__ src_write,
                                      const AccIndexT* __restrict__ src_acc,
                                      int32_t active_rows,
                                      int32_t capacity,
                                      int32_t width,
                                      int32_t* __restrict__ out_read,
                                      int32_t* __restrict__ out_write,
                                      bool* __restrict__ out_has_init,
                                      int32_t* __restrict__ out_ckpt_read,
                                      int64_t* __restrict__ out_conv_i64,
                                      int64_t* __restrict__ out_conv_acc_i64,
                                      int32_t* __restrict__ out_conv_i32) {
  const int32_t i = static_cast<int32_t>(threadIdx.x);
  if (i >= capacity) {
    return;
  }
  if (i < active_rows) {
    const int32_t r = static_cast<int32_t>(src_read[i]);
    const int32_t w = static_cast<int32_t>(src_write[i]);
    const int32_t a = static_cast<int32_t>(src_acc[i]);
    const bool active = (w > 0);
    const bool has_init = (r > 0);
    out_read[i] = r;
    out_write[i] = w;
    out_has_init[i] = has_init;
    out_ckpt_read[i] = active ? (has_init ? (r * width + (a - 1)) : 0) : -1;
    const int32_t conv_slot = active ? w : -1;
    out_conv_i64[i] = static_cast<int64_t>(conv_slot);
    out_conv_acc_i64[i] = static_cast<int64_t>(a);
    if (out_conv_i32 != nullptr) {
      out_conv_i32[i] = conv_slot;
    }
  } else {
    out_read[i] = 0;
    out_write[i] = 0;
    out_has_init[i] = false;
    out_ckpt_read[i] = -1;
    out_conv_i64[i] = -1;
    out_conv_acc_i64[i] = 1;
    if (out_conv_i32 != nullptr) {
      out_conv_i32[i] = -1;
    }
  }
}

}  // namespace

void gdn_copy_state_rows(torch::Tensor& state,
                         const torch::Tensor& read,
                         const torch::Tensor& write,
                         const torch::Tensor& valid) {
  CHECK(state.is_contiguous());
  auto r_c = read.contiguous();
  auto w_c = write.contiguous();
  auto v_c = valid.contiguous();
  CHECK_EQ(r_c.dim(), 1);
  CHECK_EQ(w_c.dim(), 1);
  CHECK_EQ(v_c.dim(), 1);
  CHECK_EQ(r_c.size(0), w_c.size(0));
  CHECK_EQ(r_c.size(0), v_c.size(0));
  CHECK_EQ(r_c.scalar_type(), torch::kInt32);
  CHECK_EQ(w_c.scalar_type(), torch::kInt32);
  CHECK_EQ(v_c.scalar_type(), torch::kBool);

  const int64_t rows = r_c.size(0);
  if (rows == 0 || state.size(0) == 0) {
    return;
  }
  const int64_t row_bytes =
      (state.numel() / state.size(0)) * state.element_size();
  CHECK_EQ(row_bytes % static_cast<int64_t>(sizeof(uint4)), 0);
  CHECK(is_16b_aligned(state));
  const int64_t row_vecs = row_bytes / static_cast<int64_t>(sizeof(uint4));

  const c10::musa::OptionalMUSAGuard device_guard(device_of(state));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const unsigned int blocks_x =
      static_cast<unsigned int>((row_vecs + kThreads - 1) / kThreads);

  const int32_t num_slots = static_cast<int32_t>(state.size(0));
  if (rows == 1) {
    gdn_copy_single_row_vec16_kernel<<<blocks_x, kThreads, 0, stream>>>(
        reinterpret_cast<uint4*>(state.data_ptr()),
        r_c.data_ptr<int32_t>(),
        w_c.data_ptr<int32_t>(),
        v_c.data_ptr<bool>(),
        num_slots,
        row_vecs);
    CHECK_EQ(musaGetLastError(), musaSuccess);
    return;
  }

  auto tmp =
      torch::empty({rows, row_bytes}, state.options().dtype(torch::kUInt8));
  const dim3 grid(blocks_x, static_cast<unsigned int>(rows), 1);
  gdn_gather_rows_vec16_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(state.data_ptr()),
      reinterpret_cast<uint4*>(tmp.data_ptr()),
      r_c.data_ptr<int32_t>(),
      w_c.data_ptr<int32_t>(),
      v_c.data_ptr<bool>(),
      static_cast<int32_t>(rows),
      num_slots,
      row_vecs);
  gdn_scatter_rows_vec16_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(tmp.data_ptr()),
      reinterpret_cast<uint4*>(state.data_ptr()),
      r_c.data_ptr<int32_t>(),
      w_c.data_ptr<int32_t>(),
      v_c.data_ptr<bool>(),
      static_cast<int32_t>(rows),
      num_slots,
      row_vecs);
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

torch::Tensor qwen4_sigmoid_gated_rms_norm(const torch::Tensor& values,
                                           const torch::Tensor& gate,
                                           const torch::Tensor& weight,
                                           double eps) {
  CHECK_EQ(values.dim(), 3);
  CHECK_EQ(gate.dim(), 3);
  CHECK_EQ(values.sizes(), gate.sizes());
  CHECK_EQ(values.size(2), 128);
  CHECK_EQ(values.scalar_type(), torch::kBFloat16);
  CHECK_EQ(gate.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weight.scalar_type(), torch::kBFloat16);
  auto w_c = weight.contiguous();
  CHECK_EQ(w_c.numel(), 128);

  auto v_ref = (values.stride(2) == 1 && values.stride(1) == 128 &&
                values.stride(0) % 4 == 0 && is_8b_aligned(values))
                   ? values
                   : values.contiguous();
  auto g_ref = (gate.stride(2) == 1 && gate.stride(1) == 128 &&
                gate.stride(0) % 4 == 0 && is_8b_aligned(gate))
                   ? gate
                   : gate.contiguous();
  CHECK(is_8b_aligned(v_ref) && is_8b_aligned(g_ref) && is_8b_aligned(w_c));

  const int64_t rows = v_ref.size(0);
  const int64_t heads = v_ref.size(1);
  auto out = torch::empty({rows, heads, 128}, v_ref.options());
  if (rows == 0 || heads == 0) {
    return out;
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(v_ref));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (is_16b_aligned(v_ref) && is_16b_aligned(g_ref) && is_16b_aligned(w_c) &&
      is_16b_aligned(out) && v_ref.stride(0) % 8 == 0 &&
      g_ref.stride(0) % 8 == 0) {
    const int32_t blocks = static_cast<int32_t>((rows * heads + 15) / 16);
    qwen4_sigmoid_gated_rms_norm_h128_vec8_kernel<<<blocks,
                                                    kThreads,
                                                    0,
                                                    stream>>>(
        reinterpret_cast<const Bf16*>(v_ref.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const Bf16*>(g_ref.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>()),
        reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
        v_ref.stride(0),
        g_ref.stride(0),
        static_cast<int32_t>(rows),
        static_cast<int32_t>(heads),
        static_cast<float>(eps));
  } else {
    const int32_t blocks =
        static_cast<int32_t>((rows * heads + kWarps - 1) / kWarps);
    qwen4_sigmoid_gated_rms_norm_h128_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const Bf16*>(v_ref.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const Bf16*>(g_ref.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>()),
        reinterpret_cast<Bf16*>(out.data_ptr<c10::BFloat16>()),
        v_ref.stride(0),
        g_ref.stride(0),
        static_cast<int32_t>(rows),
        static_cast<int32_t>(heads),
        static_cast<float>(eps));
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

void gdn_update_verify_metadata(
    const torch::Tensor& read,
    const torch::Tensor& write,
    const torch::Tensor& accepted,
    int64_t width,
    torch::Tensor& out_read,
    torch::Tensor& out_write,
    torch::Tensor& out_has_init,
    torch::Tensor& out_ckpt_read,
    torch::Tensor& out_conv_i64,
    torch::Tensor& out_conv_acc_i64,
    const std::optional<torch::Tensor>& out_conv_i32) {
  auto r_c = read.contiguous();
  auto w_c = write.contiguous();
  auto a_c = accepted.contiguous();
  const int64_t active_rows = r_c.numel();
  const int64_t capacity = out_read.numel();
  CHECK_LE(active_rows, capacity);
  CHECK_LE(capacity, 256);
  CHECK_EQ(w_c.numel(), active_rows);
  CHECK_EQ(a_c.numel(), active_rows);
  if (capacity == 0) {
    return;
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(out_read));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  int32_t* conv_i32_ptr = (out_conv_i32.has_value() && out_conv_i32->defined())
                              ? out_conv_i32->data_ptr<int32_t>()
                              : nullptr;

  if (r_c.scalar_type() == torch::kInt32 &&
      w_c.scalar_type() == torch::kInt32 &&
      a_c.scalar_type() == torch::kInt32) {
    gdn_update_verify_metadata_kernel<int32_t, int32_t, int32_t>
        <<<1, 256, 0, stream>>>(r_c.data_ptr<int32_t>(),
                                w_c.data_ptr<int32_t>(),
                                a_c.data_ptr<int32_t>(),
                                static_cast<int32_t>(active_rows),
                                static_cast<int32_t>(capacity),
                                static_cast<int32_t>(width),
                                out_read.data_ptr<int32_t>(),
                                out_write.data_ptr<int32_t>(),
                                out_has_init.data_ptr<bool>(),
                                out_ckpt_read.data_ptr<int32_t>(),
                                out_conv_i64.data_ptr<int64_t>(),
                                out_conv_acc_i64.data_ptr<int64_t>(),
                                conv_i32_ptr);
  } else {
    auto r32 = r_c.to(torch::kInt32);
    auto w32 = w_c.to(torch::kInt32);
    auto a32 = a_c.to(torch::kInt32);
    gdn_update_verify_metadata_kernel<int32_t, int32_t, int32_t>
        <<<1, 256, 0, stream>>>(r32.data_ptr<int32_t>(),
                                w32.data_ptr<int32_t>(),
                                a32.data_ptr<int32_t>(),
                                static_cast<int32_t>(active_rows),
                                static_cast<int32_t>(capacity),
                                static_cast<int32_t>(width),
                                out_read.data_ptr<int32_t>(),
                                out_write.data_ptr<int32_t>(),
                                out_has_init.data_ptr<bool>(),
                                out_ckpt_read.data_ptr<int32_t>(),
                                out_conv_i64.data_ptr<int64_t>(),
                                out_conv_acc_i64.data_ptr<int64_t>(),
                                conv_i32_ptr);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

}  // namespace xllm::kernel::musa
