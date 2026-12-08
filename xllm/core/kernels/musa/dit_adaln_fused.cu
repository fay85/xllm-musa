/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <torch_musa/csrc/core/MUSAException.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include "core/kernels/musa/dit_adaln_fused.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kDim = 4096;
constexpr int32_t kThreads = 256;
constexpr int32_t kWarp = 32;
constexpr int32_t kNumWarps = kThreads / kWarp;  // 8
constexpr float kMaxFp8 = 448.0f;

typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef float f32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int32_t off = kWarp / 2; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off, kWarp);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int32_t off = kWarp / 2; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, kWarp));
  }
  return v;
}

__device__ __forceinline__ void store_b64_slc_new(uint64_t* ptr,
                                                  uint64_t value) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ == 310)
  asm volatile(
      "LSU.ST.B64 %1, %0, _, 8, 1, 1, inner_persist=4, outer_persist=2, "
      "chrnt=l2_l3, slc=new, persist=0, stride_add_first=0"
      :
      : "R"(ptr), "R"(value));
#else
  *ptr = value;
#endif
}

__device__ __forceinline__ void store_b128_slc_new(bf16x8_t* ptr,
                                                   bf16x8_t value) {
  union {
    bf16x8_t v;
    uint64_t u[2];
  } box;
  box.v = value;
  uint64_t* p = reinterpret_cast<uint64_t*>(ptr);
  store_b64_slc_new(p, box.u[0]);
  store_b64_slc_new(p + 1, box.u[1]);
}

__device__ __forceinline__ float f32x8_sum(f32x8_t v) {
  return (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + (v[6] + v[7]);
}

__device__ __forceinline__ float f32x8_sqsum(f32x8_t v) {
  f32x8_t s = v * v;
  return (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
}

__device__ __forceinline__ float f32x8_absmax(f32x8_t v) {
  float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                  fmaxf(fabsf(v[2]), fabsf(v[3])));
  float b = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])),
                  fmaxf(fabsf(v[6]), fabsf(v[7])));
  return fmaxf(a, b);
}

__device__ __forceinline__ uint64_t pack_f32x8_fp8(f32x8_t v, float inv_s) {
  f32x8_t q = v * inv_s;
  const float4 left = make_float4(q[0], q[1], q[2], q[3]);
  const float4 right = make_float4(q[4], q[5], q[6], q[7]);
  const uint32_t lo = static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(left, __MT_SATFINITE, __MT_E4M3));
  const uint32_t hi = static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(right, __MT_SATFINITE, __MT_E4M3));
  return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

// 256 threads/row, each thread processes 2 x 8 = 16 BF16 elements (2x 128-bit).
template <bool HasResidual, bool OutFp8>
__global__ void dit_adaln_fused_kernel(
    __mt_bfloat16* __restrict__ hidden_inout,
    const __mt_bfloat16* __restrict__ proj,
    const __mt_bfloat16* __restrict__ gate,
    const __mt_bfloat16* __restrict__ scale,
    __mt_bfloat16* __restrict__ out_bf16,
    uint64_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int64_t seq_len,
    int64_t gate_batch_stride,
    int64_t gate_seq_stride,
    int64_t scale_batch_stride,
    int64_t scale_seq_stride,
    float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t b = row / seq_len;
  const int64_t s = row - b * seq_len;
  const int32_t idx0 = tid;
  const int32_t idx1 = tid + kThreads;

  bf16x8_t* hidden_row = reinterpret_cast<bf16x8_t*>(hidden_inout + row * kDim);
  f32x8_t f0 = __builtin_convertvector(hidden_row[idx0], f32x8_t);
  f32x8_t f1 = __builtin_convertvector(hidden_row[idx1], f32x8_t);

  if constexpr (HasResidual) {
    const bf16x8_t* proj_row =
        reinterpret_cast<const bf16x8_t*>(proj + row * kDim);
    const bf16x8_t* gate_row = reinterpret_cast<const bf16x8_t*>(
        gate + b * gate_batch_stride + s * gate_seq_stride);
    const f32x8_t p0 = __builtin_convertvector(proj_row[idx0], f32x8_t);
    const f32x8_t p1 = __builtin_convertvector(proj_row[idx1], f32x8_t);
    const f32x8_t g0 = __builtin_convertvector(gate_row[idx0], f32x8_t);
    const f32x8_t g1 = __builtin_convertvector(gate_row[idx1], f32x8_t);
    f0 = f0 + g0 * p0;
    f1 = f1 + g1 * p1;
    store_b128_slc_new(&hidden_row[idx0], __builtin_convertvector(f0, bf16x8_t));
    store_b128_slc_new(&hidden_row[idx1], __builtin_convertvector(f1, bf16x8_t));
  }

  float sum = f32x8_sum(f0) + f32x8_sum(f1);
  float sq = f32x8_sqsum(f0) + f32x8_sqsum(f1);

  __shared__ float smem_sum[kNumWarps];
  __shared__ float smem_sq[kNumWarps];
  __shared__ float s_mean;
  __shared__ float s_inv_std;

  sum = warp_sum(sum);
  sq = warp_sum(sq);
  if (lane == 0) {
    smem_sum[warp] = sum;
    smem_sq[warp] = sq;
  }
  __syncthreads();
  if (warp == 0) {
    float ts = (lane < kNumWarps) ? smem_sum[lane] : 0.0f;
    float tq = (lane < kNumWarps) ? smem_sq[lane] : 0.0f;
    ts = warp_sum(ts);
    tq = warp_sum(tq);
    if (lane == 0) {
      constexpr float kInvDim = 1.0f / static_cast<float>(kDim);
      const float m = ts * kInvDim;
      const float var = fmaxf(tq * kInvDim - m * m, 0.0f);
      s_mean = m;
      s_inv_std = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_mean;
  const float inv_std = s_inv_std;

  const bf16x8_t* scale_row = reinterpret_cast<const bf16x8_t*>(
      scale + b * scale_batch_stride + s * scale_seq_stride);
  const f32x8_t sc0 = __builtin_convertvector(scale_row[idx0], f32x8_t);
  const f32x8_t sc1 = __builtin_convertvector(scale_row[idx1], f32x8_t);

  f0 = (f0 - mean) * inv_std * (1.0f + sc0);
  f1 = (f1 - mean) * inv_std * (1.0f + sc1);

  if constexpr (!OutFp8) {
    bf16x8_t* out_row = reinterpret_cast<bf16x8_t*>(out_bf16 + row * kDim);
    store_b128_slc_new(&out_row[idx0], __builtin_convertvector(f0, bf16x8_t));
    store_b128_slc_new(&out_row[idx1], __builtin_convertvector(f1, bf16x8_t));
  } else {
    float peak = fmaxf(f32x8_absmax(f0), f32x8_absmax(f1));
    peak = warp_max(peak);
    if (lane == 0) {
      smem_sum[warp] = peak;
    }
    __syncthreads();
    if (warp == 0) {
      float t = (lane < kNumWarps) ? smem_sum[lane] : 0.0f;
      t = warp_max(t);
      if (lane == 0) {
        const float row_scale = fmaxf(t / kMaxFp8, 1.0e-12f);
        out_scales[row] = row_scale;
        s_mean = __frcp_rn(row_scale);
      }
    }
    __syncthreads();
    const float inv_scale = s_mean;
    uint64_t* out_row = out_fp8 + row * 512;
    store_b64_slc_new(&out_row[idx0], pack_f32x8_fp8(f0, inv_scale));
    store_b64_slc_new(&out_row[idx1], pack_f32x8_fp8(f1, inv_scale));
  }
}

__global__ void dit_bhsd_to_fp8_per_row_kernel(
    const __mt_bfloat16* __restrict__ src,
    uint64_t* __restrict__ out_fp8,
    float* __restrict__ out_scales,
    int64_t seq_len,
    int64_t batch_stride,
    int64_t head_stride,
    int64_t seq_stride) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int64_t b = row / seq_len;
  const int64_t s = row - b * seq_len;

  const int32_t idx0 = tid;
  const int32_t idx1 = tid + kThreads;
  const int32_t h0 = idx0 >> 4;         // 0..15
  const int32_t d0 = (idx0 & 15) << 3;  // 0, 8, ..., 120
  const int32_t h1 = idx1 >> 4;         // 16..31
  const int32_t d1 = (idx1 & 15) << 3;

  const __mt_bfloat16* bs_ptr = src + b * batch_stride + s * seq_stride;
  const f32x8_t f0 = __builtin_convertvector(
      *reinterpret_cast<const bf16x8_t*>(
          bs_ptr + static_cast<int64_t>(h0) * head_stride + d0),
      f32x8_t);
  const f32x8_t f1 = __builtin_convertvector(
      *reinterpret_cast<const bf16x8_t*>(
          bs_ptr + static_cast<int64_t>(h1) * head_stride + d1),
      f32x8_t);

  float peak = fmaxf(f32x8_absmax(f0), f32x8_absmax(f1));
  __shared__ float smem[kNumWarps];
  __shared__ float s_inv_scale;
  peak = warp_max(peak);
  if (lane == 0) {
    smem[warp] = peak;
  }
  __syncthreads();
  if (warp == 0) {
    float t = (lane < kNumWarps) ? smem[lane] : 0.0f;
    t = warp_max(t);
    if (lane == 0) {
      const float row_scale = fmaxf(t / kMaxFp8, 1.0e-12f);
      out_scales[row] = row_scale;
      s_inv_scale = __frcp_rn(row_scale);
    }
  }
  __syncthreads();
  const float inv_scale = s_inv_scale;
  uint64_t* out_row = out_fp8 + row * 512;
  store_b64_slc_new(&out_row[idx0], pack_f32x8_fp8(f0, inv_scale));
  store_b64_slc_new(&out_row[idx1], pack_f32x8_fp8(f1, inv_scale));
}

__global__ void dit_bhsd_to_bshd_bf16_kernel(
    const __mt_bfloat16* __restrict__ src,
    __mt_bfloat16* __restrict__ dst,
    int64_t seq_len,
    int64_t batch_stride,
    int64_t head_stride,
    int64_t seq_stride) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t b = row / seq_len;
  const int64_t s = row - b * seq_len;
  const int32_t h = tid >> 4;
  const int32_t d = (tid & 15) << 3;
  const int4 raw = *reinterpret_cast<const int4*>(
      src + b * batch_stride + static_cast<int64_t>(h) * head_stride +
      s * seq_stride + d);
  reinterpret_cast<int4*>(dst + row * kDim)[tid] = raw;
}

inline void resolve_mod_strides(const torch::Tensor& mod,
                                int64_t batch,
                                int64_t seq_len,
                                int64_t& batch_stride,
                                int64_t& seq_stride) {
  CHECK_EQ(mod.dim(), 3);
  CHECK_EQ(mod.size(2), kDim);
  CHECK(mod.scalar_type() == torch::kBFloat16 && mod.is_contiguous());
  CHECK(mod.size(0) == 1 || mod.size(0) == batch);
  CHECK(mod.size(1) == 1 || mod.size(1) == seq_len);
  seq_stride = (mod.size(1) == 1) ? 0 : kDim;
  batch_stride = (mod.size(0) == 1) ? 0 : mod.size(1) * kDim;
}

}  // namespace

torch::Tensor dit_adaln_bf16(const torch::Tensor& hidden,
                             const torch::Tensor& scale,
                             float eps) {
  CHECK_EQ(hidden.dim(), 3);
  CHECK_EQ(hidden.size(2), kDim);
  CHECK(hidden.scalar_type() == torch::kBFloat16 && hidden.is_contiguous());
  const auto sc = scale.contiguous();
  const int64_t batch = hidden.size(0);
  const int64_t seq_len = hidden.size(1);
  const int64_t rows = batch * seq_len;
  int64_t sc_b_stride = 0, sc_s_stride = 0;
  resolve_mod_strides(sc, batch, seq_len, sc_b_stride, sc_s_stride);

  auto out = torch::empty_like(hidden);
  if (rows == 0) {
    return out;
  }
  const c10::DeviceGuard guard(hidden.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden.device().index()).stream();
  dit_adaln_fused_kernel<false, false><<<rows, kThreads, 0, stream>>>(
      const_cast<__mt_bfloat16*>(reinterpret_cast<const __mt_bfloat16*>(
          hidden.data_ptr<c10::BFloat16>())),
      nullptr,
      nullptr,
      reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
      nullptr,
      nullptr,
      seq_len,
      0,
      0,
      sc_b_stride,
      sc_s_stride,
      eps);
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

std::pair<torch::Tensor, torch::Tensor> dit_adaln_fp8(
    const torch::Tensor& hidden,
    const torch::Tensor& scale,
    float eps) {
  CHECK_EQ(hidden.dim(), 3);
  CHECK_EQ(hidden.size(2), kDim);
  CHECK(hidden.scalar_type() == torch::kBFloat16 && hidden.is_contiguous());
  const auto sc = scale.contiguous();
  const int64_t batch = hidden.size(0);
  const int64_t seq_len = hidden.size(1);
  const int64_t rows = batch * seq_len;
  int64_t sc_b_stride = 0, sc_s_stride = 0;
  resolve_mod_strides(sc, batch, seq_len, sc_b_stride, sc_s_stride);

  auto out_q =
      torch::empty({rows, kDim}, hidden.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s =
      torch::empty({rows, 1}, hidden.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(out_q), std::move(out_s)};
  }
  const c10::DeviceGuard guard(hidden.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden.device().index()).stream();
  dit_adaln_fused_kernel<false, true><<<rows, kThreads, 0, stream>>>(
      const_cast<__mt_bfloat16*>(reinterpret_cast<const __mt_bfloat16*>(
          hidden.data_ptr<c10::BFloat16>())),
      nullptr,
      nullptr,
      reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
      nullptr,
      reinterpret_cast<uint64_t*>(out_q.data_ptr()),
      out_s.data_ptr<float>(),
      seq_len,
      0,
      0,
      sc_b_stride,
      sc_s_stride,
      eps);
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(out_q), std::move(out_s)};
}

torch::Tensor dit_gated_add_adaln_bf16(torch::Tensor& hidden_inout,
                                       const torch::Tensor& proj,
                                       const torch::Tensor& gate,
                                       const torch::Tensor& scale,
                                       float eps) {
  CHECK_EQ(hidden_inout.dim(), 3);
  CHECK_EQ(hidden_inout.size(2), kDim);
  CHECK(hidden_inout.sizes() == proj.sizes());
  CHECK(hidden_inout.scalar_type() == torch::kBFloat16 &&
        hidden_inout.is_contiguous());
  const auto p = proj.contiguous();
  const auto g = gate.contiguous();
  const auto sc = scale.contiguous();
  const int64_t batch = hidden_inout.size(0);
  const int64_t seq_len = hidden_inout.size(1);
  const int64_t rows = batch * seq_len;
  int64_t g_b_stride = 0, g_s_stride = 0;
  int64_t sc_b_stride = 0, sc_s_stride = 0;
  resolve_mod_strides(g, batch, seq_len, g_b_stride, g_s_stride);
  resolve_mod_strides(sc, batch, seq_len, sc_b_stride, sc_s_stride);

  auto out = torch::empty_like(hidden_inout);
  if (rows == 0) {
    return out;
  }
  const c10::DeviceGuard guard(hidden_inout.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden_inout.device().index()).stream();
  dit_adaln_fused_kernel<true, false><<<rows, kThreads, 0, stream>>>(
      reinterpret_cast<__mt_bfloat16*>(hidden_inout.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(p.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(g.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
      nullptr,
      nullptr,
      seq_len,
      g_b_stride,
      g_s_stride,
      sc_b_stride,
      sc_s_stride,
      eps);
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

std::pair<torch::Tensor, torch::Tensor> dit_gated_add_adaln_fp8(
    torch::Tensor& hidden_inout,
    const torch::Tensor& proj,
    const torch::Tensor& gate,
    const torch::Tensor& scale,
    float eps) {
  CHECK_EQ(hidden_inout.dim(), 3);
  CHECK_EQ(hidden_inout.size(2), kDim);
  CHECK(hidden_inout.sizes() == proj.sizes());
  CHECK(hidden_inout.scalar_type() == torch::kBFloat16 &&
        hidden_inout.is_contiguous());
  const auto p = proj.contiguous();
  const auto g = gate.contiguous();
  const auto sc = scale.contiguous();
  const int64_t batch = hidden_inout.size(0);
  const int64_t seq_len = hidden_inout.size(1);
  const int64_t rows = batch * seq_len;
  int64_t g_b_stride = 0, g_s_stride = 0;
  int64_t sc_b_stride = 0, sc_s_stride = 0;
  resolve_mod_strides(g, batch, seq_len, g_b_stride, g_s_stride);
  resolve_mod_strides(sc, batch, seq_len, sc_b_stride, sc_s_stride);

  auto out_q = torch::empty(
      {rows, kDim}, hidden_inout.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s =
      torch::empty({rows, 1}, hidden_inout.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(out_q), std::move(out_s)};
  }
  const c10::DeviceGuard guard(hidden_inout.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden_inout.device().index()).stream();
  dit_adaln_fused_kernel<true, true><<<rows, kThreads, 0, stream>>>(
      reinterpret_cast<__mt_bfloat16*>(hidden_inout.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(p.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(g.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(sc.data_ptr<c10::BFloat16>()),
      nullptr,
      reinterpret_cast<uint64_t*>(out_q.data_ptr()),
      out_s.data_ptr<float>(),
      seq_len,
      g_b_stride,
      g_s_stride,
      sc_b_stride,
      sc_s_stride,
      eps);
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(out_q), std::move(out_s)};
}

std::pair<torch::Tensor, torch::Tensor> dit_bhsd_to_fp8_per_row(
    const torch::Tensor& input) {
  CHECK_EQ(input.dim(), 4);
  CHECK_EQ(input.size(1), 32);
  CHECK_EQ(input.size(3), 128);
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK_EQ(input.stride(3), 1);
  CHECK_EQ(input.stride(0) % 8, 0);
  CHECK_EQ(input.stride(1) % 8, 0);
  CHECK_EQ(input.stride(2) % 8, 0);
  const int64_t batch = input.size(0);
  const int64_t seq_len = input.size(2);
  const int64_t rows = batch * seq_len;
  auto out_q =
      torch::empty({rows, kDim}, input.options().dtype(torch::kFloat8_e4m3fn));
  auto out_s = torch::empty({rows, 1}, input.options().dtype(torch::kFloat32));
  if (rows == 0) {
    return {std::move(out_q), std::move(out_s)};
  }
  const c10::DeviceGuard guard(input.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(input.device().index()).stream();
  dit_bhsd_to_fp8_per_row_kernel<<<rows, kThreads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint64_t*>(out_q.data_ptr()),
      out_s.data_ptr<float>(),
      seq_len,
      input.stride(0),
      input.stride(1),
      input.stride(2));
  C10_MUSA_CHECK(musaGetLastError());
  return {std::move(out_q), std::move(out_s)};
}

torch::Tensor dit_bhsd_to_bshd_bf16(const torch::Tensor& input) {
  CHECK_EQ(input.dim(), 4);
  CHECK_EQ(input.size(1), 32);
  CHECK_EQ(input.size(3), 128);
  CHECK(input.scalar_type() == torch::kBFloat16);
  const int64_t batch = input.size(0);
  const int64_t seq_len = input.size(2);
  if (input.stride(3) == 1 && input.stride(1) == 128 &&
      input.stride(2) == kDim &&
      (batch == 1 || input.stride(0) == seq_len * kDim)) {
    return input.transpose(1, 2).reshape({batch, seq_len, kDim});
  }
  CHECK_EQ(input.stride(3), 1);
  CHECK_EQ(input.stride(0) % 8, 0);
  CHECK_EQ(input.stride(1) % 8, 0);
  CHECK_EQ(input.stride(2) % 8, 0);
  const int64_t rows = batch * seq_len;
  auto out = torch::empty({batch, seq_len, kDim}, input.options());
  if (rows == 0) {
    return out;
  }
  const c10::DeviceGuard guard(input.device());
  const auto stream =
      c10::musa::getCurrentMUSAStream(input.device().index()).stream();
  dit_bhsd_to_bshd_bf16_kernel<<<rows, 512, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>()),
      seq_len,
      input.stride(0),
      input.stride(1),
      input.stride(2));
  C10_MUSA_CHECK(musaGetLastError());
  return out;
}

}  // namespace xllm::kernel::musa
