/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/fp4_mate.h"

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime_api.h>
#include <torch/utils.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8ScaleEps = 1.0e-12f;
constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ uint32_t fp4_v0522_swiglu_bf16x2(
    uint32_t gate_packed,
    uint32_t up_packed,
    float limit,
    float& local_max) {
  __mt_bfloat162 gp = *reinterpret_cast<const __mt_bfloat162*>(&gate_packed);
  __mt_bfloat162 up = *reinterpret_cast<const __mt_bfloat162*>(&up_packed);
  float2 gf = __bfloat1622float2(gp);
  float2 uf = __bfloat1622float2(up);

  float g0 = gf.x < limit ? gf.x : limit;
  float g1 = gf.y < limit ? gf.y : limit;
  float u0 = uf.x < limit ? uf.x : limit;
  u0 = u0 > -limit ? u0 : -limit;
  float u1 = uf.y < limit ? uf.y : limit;
  u1 = u1 > -limit ? u1 : -limit;

  float d0 = 1.0f + __musa_exp2_f(-g0 * kLog2E);
  float d1 = 1.0f + __musa_exp2_f(-g1 * kLog2E);
  float v0 = (g0 * __musa_rcp_rn_f(d0)) * u0;
  float v1 = (g1 * __musa_rcp_rn_f(d1)) * u1;

  __mt_bfloat162 b2(__float2bfloat16_rn(v0), __float2bfloat16_rn(v1));
  float2 vf = __bfloat1622float2(b2);
  float a0 = fabsf(vf.x);
  float a1 = fabsf(vf.y);
  local_max = a0 > local_max ? a0 : local_max;
  local_max = a1 > local_max ? a1 : local_max;
  return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t fp4_v0522_quant_bf16x4(
    uint32_t v01,
    uint32_t v23,
    float inv_scale) {
  float2 p0 = __bfloat1622float2(*reinterpret_cast<const __mt_bfloat162*>(&v01));
  float2 p1 = __bfloat1622float2(*reinterpret_cast<const __mt_bfloat162*>(&v23));
  float q0 = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, p0.x * inv_scale));
  float q1 = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, p0.y * inv_scale));
  float q2 = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, p1.x * inv_scale));
  float q3 = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, p1.y * inv_scale));
  return static_cast<uint32_t>(__musa_cvt_float4_to_fp8x4(
      make_float4(q0, q1, q2, q3), __MT_SATFINITE, __MT_E4M3));
}

// SGLang v0.5.22 Rank #1: 288-thread (9 full warps = 2304 / 8, zero idle warps)
// persistent (E, W) masked SwiGLU + rowwise FP8 quant with __musa_exp2_f / __musa_rcp_rn_f / __stcs.
// Supports both standard [gate, up] and blk8-interleaved [g0..7, u0..7, ...] layouts.
template <bool Blk8>
__global__ void __launch_bounds__(288, 6)
fp4_swiglu_quant_v0522_masked_persistent_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    const int32_t* __restrict__ counts,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t capacity,
    float limit) {
  const int32_t expert = static_cast<int32_t>(blockIdx.x);
  const int32_t worker = static_cast<int32_t>(blockIdx.y);
  const int32_t workers = static_cast<int32_t>(gridDim.y);
  const int32_t count = min(counts[expert], capacity);
  if (worker >= count) return;

  __shared__ float smem[9];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  for (int32_t row = worker; row < count; row += workers) {
    const int64_t flat_row =
        static_cast<int64_t>(expert) * static_cast<int64_t>(capacity) + row;
    uint4 gv, uv;
    if constexpr (Blk8) {
      const uint4* base_v =
          reinterpret_cast<const uint4*>(gate_up + flat_row * 4608);
      gv = __ldg(base_v + (tid << 1));
      uv = __ldg(base_v + (tid << 1) + 1);
    } else {
      const uint4* g_ptr =
          reinterpret_cast<const uint4*>(gate_up + flat_row * 4608);
      const uint4* u_ptr =
          reinterpret_cast<const uint4*>(gate_up + flat_row * 4608 + 2304);
      gv = __ldg(g_ptr + tid);
      uv = __ldg(u_ptr + tid);
    }

    float local_max = 0.0f;
    const uint32_t v0 = fp4_v0522_swiglu_bf16x2(gv.x, uv.x, limit, local_max);
    const uint32_t v1 = fp4_v0522_swiglu_bf16x2(gv.y, uv.y, limit, local_max);
    const uint32_t v2 = fp4_v0522_swiglu_bf16x2(gv.z, uv.z, limit, local_max);
    const uint32_t v3 = fp4_v0522_swiglu_bf16x2(gv.w, uv.w, limit, local_max);

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float other = __shfl_xor_sync(0xffffffffu, local_max, off);
      local_max = other > local_max ? other : local_max;
    }
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();

    float peak = smem[0];
#pragma unroll
    for (int w = 1; w < 9; ++w) {
      float o = smem[w];
      peak = o > peak ? o : peak;
    }
    const float amax = peak > kFp8ScaleEps ? peak : kFp8ScaleEps;
    const float scale = amax * (1.0f / kFp8E4M3Max);
    if (tid == 0) {
      __stcs(scales + flat_row, scale);
    }
    const float inv_scale = __musa_rcp_rn_f(scale);
    const uint32_t pk0 = fp4_v0522_quant_bf16x4(v0, v1, inv_scale);
    const uint32_t pk1 = fp4_v0522_quant_bf16x4(v2, v3, inv_scale);
    uint2* out_ptr =
        reinterpret_cast<uint2*>(output + flat_row * 2304) + tid;
    __stcs(out_ptr, make_uint2(pk0, pk1));
    __syncthreads();
  }
}

// SGLang v0.5.22 Rank #1: 288-thread (9 full warps = 2304 / 8) label-skipping
// ragged SwiGLU + rowwise FP8 quant (skips labels[row] < 0 padding rows).
template <bool Blk8>
__global__ void __launch_bounds__(288, 6)
fp4_swiglu_quant_v0522_ragged_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    const int32_t* __restrict__ labels,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    float limit) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (labels[row] < 0) return;

  __shared__ float smem[9];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wid = tid >> 5;
  const int32_t lane = tid & 31;

  uint4 gv, uv;
  if constexpr (Blk8) {
    const uint4* base_v = reinterpret_cast<const uint4*>(
        gate_up + static_cast<int64_t>(row) * 4608);
    gv = __ldg(base_v + (tid << 1));
    uv = __ldg(base_v + (tid << 1) + 1);
  } else {
    const uint4* g_ptr = reinterpret_cast<const uint4*>(
        gate_up + static_cast<int64_t>(row) * 4608);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(
        gate_up + static_cast<int64_t>(row) * 4608 + 2304);
    gv = __ldg(g_ptr + tid);
    uv = __ldg(u_ptr + tid);
  }

  float local_max = 0.0f;
  const uint32_t v0 = fp4_v0522_swiglu_bf16x2(gv.x, uv.x, limit, local_max);
  const uint32_t v1 = fp4_v0522_swiglu_bf16x2(gv.y, uv.y, limit, local_max);
  const uint32_t v2 = fp4_v0522_swiglu_bf16x2(gv.z, uv.z, limit, local_max);
  const uint32_t v3 = fp4_v0522_swiglu_bf16x2(gv.w, uv.w, limit, local_max);

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    float other = __shfl_xor_sync(0xffffffffu, local_max, off);
    local_max = other > local_max ? other : local_max;
  }
  if (lane == 0) smem[wid] = local_max;
  __syncthreads();

  float peak = smem[0];
#pragma unroll
  for (int w = 1; w < 9; ++w) {
    float o = smem[w];
    peak = o > peak ? o : peak;
  }
  const float amax = peak > kFp8ScaleEps ? peak : kFp8ScaleEps;
  const float scale = amax * (1.0f / kFp8E4M3Max);
  if (tid == 0) {
    __stcs(scales + row, scale);
  }
  const float inv_scale = __musa_rcp_rn_f(scale);
  const uint32_t pk0 = fp4_v0522_quant_bf16x4(v0, v1, inv_scale);
  const uint32_t pk1 = fp4_v0522_quant_bf16x4(v2, v3, inv_scale);
  uint2* out_ptr =
      reinterpret_cast<uint2*>(output + static_cast<int64_t>(row) * 2304) + tid;
  __stcs(out_ptr, make_uint2(pk0, pk1));
}

// Per-device reusable FP4 MoE workspace (SGLang SGLANG_MUSA_FP4_WORKSPACE=1 pattern).
// Skipped automatically during MUSA Graph capture so graph mempool stays clean.
torch::Tensor fp4_ws_tensor(const torch::Device& dev,
                            musaStream_t stream,
                            int slot_id,
                            c10::IntArrayRef shape,
                            torch::ScalarType dtype,
                            bool zero_init) {
  static const bool use_ws =
      util::get_bool_env("XLLM_DSV41_FP4_PERSISTENT_WS", /*defaultValue=*/true);
  auto opts = torch::TensorOptions().device(dev).dtype(dtype);
  if (!use_ws) {
    return zero_init ? torch::zeros(shape, opts) : torch::empty(shape, opts);
  }
  musaStreamCaptureStatus cap_status = musaStreamCaptureStatusNone;
  if (musaStreamIsCapturing(stream, &cap_status) == musaSuccess &&
      cap_status != musaStreamCaptureStatusNone) {
    return zero_init ? torch::zeros(shape, opts) : torch::empty(shape, opts);
  }
  int64_t numel = 1;
  for (int64_t d : shape) numel *= d;
  const int64_t nbytes = numel * static_cast<int64_t>(c10::elementSize(dtype));
  if (nbytes == 0) {
    return torch::empty(shape, opts);
  }
  struct SlotBuf {
    torch::Tensor bytes;
    std::mutex mu;
  };
  static SlotBuf table[16][6];
  const int dev_idx = dev.index();
  CHECK_GE(dev_idx, 0);
  CHECK_LT(dev_idx, 16);
  CHECK_GE(slot_id, 0);
  CHECK_LT(slot_id, 6);
  auto& slot = table[dev_idx][slot_id];
  std::lock_guard<std::mutex> lock(slot.mu);
  if (!slot.bytes.defined() || slot.bytes.numel() < nbytes) {
    const int64_t alloc_bytes = ((nbytes + 4095) / 4096) * 4096;
    slot.bytes = torch::empty(
        {alloc_bytes}, torch::TensorOptions().device(dev).dtype(torch::kByte));
  }
  torch::Tensor view = slot.bytes.narrow(0, 0, nbytes).view(dtype).view(shape);
  if (zero_init) {
    CHECK_EQ(musaMemsetAsync(view.data_ptr(), 0, static_cast<size_t>(nbytes),
                             stream),
             musaSuccess);
  }
  return view;
}

__device__ __forceinline__ uint32_t fp4_cvt_f32x4_e4m3x4(
    float v0, float v1, float v2, float v3) {
  float4 f4;
  f4.x = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, v0));
  f4.y = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, v1));
  f4.z = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, v2));
  f4.w = fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, v3));
  return static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(f4, __MT_SATFINITE, __MT_E4M3));
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
  }
  if (lane == 0) {
    smem[warp] = val;
  }
  __syncthreads();
  if (warp == 0) {
    float wv = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, off));
    }
    if (lane == 0) {
      smem[0] = wv;
    }
  }
  __syncthreads();
  return smem[0];
}

// Fast single-pass (for K <= 6144) / two-pass (general K) per-token dynamic FP8 quant.
// Grid: M blocks, 256 threads/block. K must be divisible by 8.
__global__ void __launch_bounds__(256) fp4_per_token_quant_fp8_kernel(
    const c10::BFloat16* __restrict__ input,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t k_dim) {
  __shared__ float s_red[8];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec8 = k_dim >> 3;
  const uint4* src_v =
      reinterpret_cast<const uint4*>(input + static_cast<int64_t>(row) * k_dim);
  uint2* dst_v =
      reinterpret_cast<uint2*>(output + static_cast<int64_t>(row) * k_dim);

  // Common case H=5120 (vec8=640 <= 768 = 3*256): hold values in 24 regs -> 1 HBM read!
  if (vec8 <= 768) {
    float r0[8], r1[8], r2[8];
    float amax = 0.0f;
    const int32_t c0 = tid;
    const int32_t c1 = tid + 256;
    const int32_t c2 = tid + 512;
    auto load_vec8 = [&](int32_t c, float* buf) {
      const uint4 iv = __ldg(src_v + c);
      buf[0] = __uint_as_float((iv.x & 0xffffu) << 16);
      buf[1] = __uint_as_float(iv.x & 0xffff0000u);
      buf[2] = __uint_as_float((iv.y & 0xffffu) << 16);
      buf[3] = __uint_as_float(iv.y & 0xffff0000u);
      buf[4] = __uint_as_float((iv.z & 0xffffu) << 16);
      buf[5] = __uint_as_float(iv.z & 0xffff0000u);
      buf[6] = __uint_as_float((iv.w & 0xffffu) << 16);
      buf[7] = __uint_as_float(iv.w & 0xffff0000u);
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(buf[i]));
    };
    if (c0 < vec8) load_vec8(c0, r0);
    if (c1 < vec8) load_vec8(c1, r1);
    if (c2 < vec8) load_vec8(c2, r2);
    const float row_max = block_reduce_max_256(amax, s_red);
    const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
    const float inv_s = 1.0f / scale;
    if (tid == 0) scales[row] = scale;
    auto store_vec8 = [&](int32_t c, const float* buf) {
      uint2 ov;
      ov.x = fp4_cvt_f32x4_e4m3x4(buf[0] * inv_s, buf[1] * inv_s,
                                  buf[2] * inv_s, buf[3] * inv_s);
      ov.y = fp4_cvt_f32x4_e4m3x4(buf[4] * inv_s, buf[5] * inv_s,
                                  buf[6] * inv_s, buf[7] * inv_s);
      dst_v[c] = ov;
    };
    if (c0 < vec8) store_vec8(c0, r0);
    if (c1 < vec8) store_vec8(c1, r1);
    if (c2 < vec8) store_vec8(c2, r2);
    return;
  }

  float amax = 0.0f;
  for (int32_t c = tid; c < vec8; c += 256) {
    const uint4 iv = __ldg(src_v + c);
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.x & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.x & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.y & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.y & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.z & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.z & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.w & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.w & 0xffff0000u)));
  }
  const float row_max = block_reduce_max_256(amax, s_red);
  const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
  const float inv_s = 1.0f / scale;
  if (tid == 0) scales[row] = scale;
  for (int32_t c = tid; c < vec8; c += 256) {
    const uint4 iv = __ldg(src_v + c);
    uint2 ov;
    ov.x = fp4_cvt_f32x4_e4m3x4(
        __uint_as_float((iv.x & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.x & 0xffff0000u) * inv_s,
        __uint_as_float((iv.y & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.y & 0xffff0000u) * inv_s);
    ov.y = fp4_cvt_f32x4_e4m3x4(
        __uint_as_float((iv.z & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.z & 0xffff0000u) * inv_s,
        __uint_as_float((iv.w & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.w & 0xffff0000u) * inv_s);
    dst_v[c] = ov;
  }
}

struct Fp4GateLayout {
  int64_t w_off;
  int64_t id_off;
  int64_t row_stride;
};

Fp4GateLayout fp4_gate_layout(int64_t hidden, int64_t topk) {
  CHECK_GT(hidden, 0);
  CHECK_LE(hidden, INT32_MAX);
  CHECK_EQ(hidden % 16, 0);
  CHECK_GT(topk, 0);
  CHECK_LE(topk, 32);
  const auto align16 = [](int64_t bytes) { return (bytes + 15) / 16 * 16; };
  const int64_t w_off = align16(hidden + 16);
  const int64_t id_off = align16(w_off + topk * 4);
  return {w_off, id_off, align16(id_off + topk * 4)};
}

bool is_valid_fp4_packed_u8_2d(const torch::Tensor& t) {
  return t.dim() == 2 && t.scalar_type() == torch::kUInt8 &&
         (t.size(0) == 0 ||
          (t.stride(1) == 1 && t.stride(0) >= t.size(1) &&
           t.stride(0) % 16 == 0 &&
           reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0));
}

// Both packers write the same row prefix of K FP8 bytes, a float scale and
// 12 zero bytes. Return the row start for optional gate stores.
__device__ __forceinline__ uint8_t* fp4_pack_gather_fp8_row(
    const c10::BFloat16* __restrict__ input,
    uint8_t* __restrict__ packed,
    int64_t row_stride,
    int32_t k_dim) {
  __shared__ float s_red[8];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec8 = k_dim >> 3;
  const uint4* src_v =
      reinterpret_cast<const uint4*>(input + static_cast<int64_t>(row) * k_dim);
  uint8_t* dst_row = packed + static_cast<int64_t>(row) * row_stride;
  uint2* dst_v = reinterpret_cast<uint2*>(dst_row);

  if (vec8 <= 768) {
    float r0[8], r1[8], r2[8];
    float amax = 0.0f;
    const int32_t c0 = tid;
    const int32_t c1 = tid + 256;
    const int32_t c2 = tid + 512;
    auto load_vec8 = [&](int32_t c, float* buf) {
      const uint4 iv = __ldg(src_v + c);
      buf[0] = __uint_as_float((iv.x & 0xffffu) << 16);
      buf[1] = __uint_as_float(iv.x & 0xffff0000u);
      buf[2] = __uint_as_float((iv.y & 0xffffu) << 16);
      buf[3] = __uint_as_float(iv.y & 0xffff0000u);
      buf[4] = __uint_as_float((iv.z & 0xffffu) << 16);
      buf[5] = __uint_as_float(iv.z & 0xffff0000u);
      buf[6] = __uint_as_float((iv.w & 0xffffu) << 16);
      buf[7] = __uint_as_float(iv.w & 0xffff0000u);
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(buf[i]));
    };
    if (c0 < vec8) load_vec8(c0, r0);
    if (c1 < vec8) load_vec8(c1, r1);
    if (c2 < vec8) load_vec8(c2, r2);
    const float row_max = block_reduce_max_256(amax, s_red);
    const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
    const float inv_s = 1.0f / scale;
    if (tid == 0) {
      *reinterpret_cast<uint4*>(dst_row + k_dim) =
          make_uint4(__float_as_uint(scale), 0u, 0u, 0u);
    }
    auto store_vec8 = [&](int32_t c, const float* buf) {
      uint2 ov;
      ov.x = fp4_cvt_f32x4_e4m3x4(buf[0] * inv_s, buf[1] * inv_s,
                                  buf[2] * inv_s, buf[3] * inv_s);
      ov.y = fp4_cvt_f32x4_e4m3x4(buf[4] * inv_s, buf[5] * inv_s,
                                  buf[6] * inv_s, buf[7] * inv_s);
      dst_v[c] = ov;
    };
    if (c0 < vec8) store_vec8(c0, r0);
    if (c1 < vec8) store_vec8(c1, r1);
    if (c2 < vec8) store_vec8(c2, r2);
    return dst_row;
  }

  float amax = 0.0f;
  for (int32_t c = tid; c < vec8; c += 256) {
    const uint4 iv = __ldg(src_v + c);
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.x & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.x & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.y & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.y & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.z & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.z & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.w & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.w & 0xffff0000u)));
  }
  const float row_max = block_reduce_max_256(amax, s_red);
  const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
  const float inv_s = 1.0f / scale;
  if (tid == 0) {
    *reinterpret_cast<uint4*>(dst_row + k_dim) =
        make_uint4(__float_as_uint(scale), 0u, 0u, 0u);
  }
  for (int32_t c = tid; c < vec8; c += 256) {
    const uint4 iv = __ldg(src_v + c);
    uint2 ov;
    ov.x = fp4_cvt_f32x4_e4m3x4(
        __uint_as_float((iv.x & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.x & 0xffff0000u) * inv_s,
        __uint_as_float((iv.y & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.y & 0xffff0000u) * inv_s);
    ov.y = fp4_cvt_f32x4_e4m3x4(
        __uint_as_float((iv.z & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.z & 0xffff0000u) * inv_s,
        __uint_as_float((iv.w & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.w & 0xffff0000u) * inv_s);
    dst_v[c] = ov;
  }
  return dst_row;
}

__global__ void __launch_bounds__(256)
    fp4_pack_gather_fp8_kernel(const c10::BFloat16* __restrict__ input,
                               uint8_t* __restrict__ packed,
                               int32_t k_dim) {
  const int64_t row_stride = static_cast<int64_t>(k_dim) + 16;
  fp4_pack_gather_fp8_row(input, packed, row_stride, k_dim);
}

__global__ void __launch_bounds__(256)
    fp4_pack_gather_fp8_gate_u8_kernel(const c10::BFloat16* __restrict__ input,
                                       const float* __restrict__ route_weights,
                                       const int64_t* __restrict__ expert_ids,
                                       uint8_t* __restrict__ packed,
                                       int32_t hidden,
                                       int32_t topk,
                                       Fp4GateLayout layout) {
  uint8_t* dst_row =
      fp4_pack_gather_fp8_row(input, packed, layout.row_stride, hidden);

  // The activation registers are dead here. Each lane owns one word in both
  // metadata fields, including the zero padding up to the next 16B boundary.
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= (layout.id_off - layout.w_off) / 4) {
    return;
  }
  float weight = 0.0f;
  int32_t id = 0;
  if (tid < topk) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * topk + tid;
    id = static_cast<int32_t>(expert_ids[index]);
    weight = route_weights[index];
  }
  reinterpret_cast<float*>(dst_row + layout.w_off)[tid] = weight;
  reinterpret_cast<int32_t*>(dst_row + layout.id_off)[tid] = id;
}

__global__ void __launch_bounds__(256) fp4_unpack_gate_from_packed_u8_kernel(
    const uint8_t* __restrict__ packed_all,
    float* __restrict__ weights,
    int64_t* __restrict__ indices,
    int64_t rows,
    int32_t topk,
    Fp4GateLayout layout) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t row = static_cast<int64_t>(blockIdx.x) * 8 + (tid >> 5);
  const int32_t lane = tid & 31;
  if (row >= rows || lane >= topk) {
    return;
  }
  const uint8_t* src = packed_all + row * layout.row_stride;
  const int64_t index = row * topk + lane;
  weights[index] =
      __ldg(reinterpret_cast<const float*>(src + layout.w_off) + lane);
  indices[index] = static_cast<int64_t>(
      __ldg(reinterpret_cast<const int32_t*>(src + layout.id_off) + lane));
}

// Deterministic 1-block masked route counter for decode/verify (E <= 64, routes <= 1024).
// Zero atomics, zero separate memset for counts, 100% deterministic ascending route order!
__global__ void __launch_bounds__(256) fp4_masked_prep_det_kernel(
    const int64_t* __restrict__ expert_ids,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t num_routes,
    int32_t first_expert,
    int32_t local_experts) {
  __shared__ int32_t s_cnt[64];
  __shared__ int8_t s_re[256];
  __shared__ int32_t s_loc[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 64) s_cnt[tid] = 0;
  __syncthreads();

  for (int32_t base = 0; base < num_routes; base += 256) {
    const int32_t chunk_n = min(256, num_routes - base);
    const int32_t r = base + tid;
    int8_t my_e = -1;
    if (r < num_routes) {
      const int64_t e = expert_ids[r] - static_cast<int64_t>(first_expert);
      if (e >= 0 && e < local_experts) {
        my_e = static_cast<int8_t>(e);
      }
    }
    s_re[tid] = my_e;
    s_loc[tid] = -1;
    __syncthreads();
    if (tid < local_experts) {
      int32_t c = s_cnt[tid];
      const int8_t target = static_cast<int8_t>(tid);
      for (int32_t j = 0; j < chunk_n; ++j) {
        if (s_re[j] == target) {
          s_loc[j] = c++;
        }
      }
      s_cnt[tid] = c;
    }
    __syncthreads();
    if (r < num_routes) {
      route_rows[r] = s_loc[tid];
    }
    __syncthreads();
  }
  if (tid < local_experts) {
    counts[tid] = s_cnt[tid];
  }
}

// Fused deterministic 1-block masked route counter + coalesced zeroing of out_scales
// (eliminates musaMemsetAsync for out_scales during decode/verify MUSA Graphs).
__global__ void __launch_bounds__(256) fp4_masked_prep_det_zero_sa_kernel(
    const int64_t* __restrict__ expert_ids,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    float* __restrict__ out_scales,
    int32_t num_routes,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity) {
  __shared__ int32_t s_cnt[64];
  __shared__ int8_t s_re[256];
  __shared__ int32_t s_loc[256];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < 64) s_cnt[tid] = 0;
  __syncthreads();

  for (int32_t base = 0; base < num_routes; base += 256) {
    const int32_t chunk_n = min(256, num_routes - base);
    const int32_t r = base + tid;
    int8_t my_e = -1;
    if (r < num_routes) {
      const int64_t e = expert_ids[r] - static_cast<int64_t>(first_expert);
      if (e >= 0 && e < local_experts) {
        my_e = static_cast<int8_t>(e);
      }
    }
    s_re[tid] = my_e;
    s_loc[tid] = -1;
    __syncthreads();
    if (tid < local_experts) {
      int32_t c = s_cnt[tid];
      const int8_t target = static_cast<int8_t>(tid);
      for (int32_t j = 0; j < chunk_n; ++j) {
        if (s_re[j] == target) {
          s_loc[j] = c++;
        }
      }
      s_cnt[tid] = c;
    }
    __syncthreads();
    if (r < num_routes) {
      route_rows[r] = s_loc[tid];
    }
    __syncthreads();
  }
  if (tid < local_experts) {
    counts[tid] = s_cnt[tid];
  }
  const int32_t total_sc = local_experts * capacity;
  for (int32_t idx = tid; idx < total_sc; idx += 256) {
    out_scales[idx] = 0.0f;
  }
}

// Both dispatch paths use the same reduction and FP8 conversion for live rows.
// n is uniform across the CTA, including the early return before the reduction.
__device__ __forceinline__ void fp4_quant_scatter_token(
    const c10::BFloat16* __restrict__ input,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ out_scales,
    int32_t hidden,
    const int64_t* s_dst,
    int32_t n) {
  if (n == 0) {
    return;
  }
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ float s_red[8];
  const int32_t vec8 = hidden >> 3;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      input + static_cast<int64_t>(token) * hidden);

  if (vec8 <= 768) {
    float r0[8], r1[8], r2[8];
    float amax = 0.0f;
    const int32_t c0 = tid;
    const int32_t c1 = tid + 256;
    const int32_t c2 = tid + 512;
    auto load_vec8 = [&](int32_t c, float* buf) {
      const uint4 iv = __ldg(src_v + c);
      buf[0] = __uint_as_float((iv.x & 0xffffu) << 16);
      buf[1] = __uint_as_float(iv.x & 0xffff0000u);
      buf[2] = __uint_as_float((iv.y & 0xffffu) << 16);
      buf[3] = __uint_as_float(iv.y & 0xffff0000u);
      buf[4] = __uint_as_float((iv.z & 0xffffu) << 16);
      buf[5] = __uint_as_float(iv.z & 0xffff0000u);
      buf[6] = __uint_as_float((iv.w & 0xffffu) << 16);
      buf[7] = __uint_as_float(iv.w & 0xffff0000u);
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(buf[i]));
    };
    if (c0 < vec8) load_vec8(c0, r0);
    if (c1 < vec8) load_vec8(c1, r1);
    if (c2 < vec8) load_vec8(c2, r2);
    const float row_max = block_reduce_max_256(amax, s_red);
    const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
    const float inv_s = 1.0f / scale;
    if (tid < n) {
      out_scales[s_dst[tid]] = scale;
    }
    uint2 ov0, ov1, ov2;
    if (c0 < vec8) {
      ov0.x = fp4_cvt_f32x4_e4m3x4(r0[0] * inv_s, r0[1] * inv_s,
                                   r0[2] * inv_s, r0[3] * inv_s);
      ov0.y = fp4_cvt_f32x4_e4m3x4(r0[4] * inv_s, r0[5] * inv_s,
                                   r0[6] * inv_s, r0[7] * inv_s);
    }
    if (c1 < vec8) {
      ov1.x = fp4_cvt_f32x4_e4m3x4(r1[0] * inv_s, r1[1] * inv_s,
                                   r1[2] * inv_s, r1[3] * inv_s);
      ov1.y = fp4_cvt_f32x4_e4m3x4(r1[4] * inv_s, r1[5] * inv_s,
                                   r1[6] * inv_s, r1[7] * inv_s);
    }
    if (c2 < vec8) {
      ov2.x = fp4_cvt_f32x4_e4m3x4(r2[0] * inv_s, r2[1] * inv_s,
                                   r2[2] * inv_s, r2[3] * inv_s);
      ov2.y = fp4_cvt_f32x4_e4m3x4(r2[4] * inv_s, r2[5] * inv_s,
                                   r2[6] * inv_s, r2[7] * inv_s);
    }
    for (int32_t j = 0; j < n; ++j) {
      uint2* dst_v = reinterpret_cast<uint2*>(output + s_dst[j] * hidden);
      if (c0 < vec8) dst_v[c0] = ov0;
      if (c1 < vec8) dst_v[c1] = ov1;
      if (c2 < vec8) dst_v[c2] = ov2;
    }
    return;
  }

  float amax = 0.0f;
  for (int32_t c = tid; c < vec8; c += 256) {
    const uint4 iv = __ldg(src_v + c);
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.x & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.x & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.y & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.y & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.z & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.z & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.w & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.w & 0xffff0000u)));
  }
  const float row_max = block_reduce_max_256(amax, s_red);
  const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
  const float inv_s = 1.0f / scale;
  if (tid < n) {
    out_scales[s_dst[tid]] = scale;
  }
  for (int32_t c = tid; c < vec8; c += 256) {
    const uint4 iv = __ldg(src_v + c);
    uint2 ov;
    ov.x = fp4_cvt_f32x4_e4m3x4(
        __uint_as_float((iv.x & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.x & 0xffff0000u) * inv_s,
        __uint_as_float((iv.y & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.y & 0xffff0000u) * inv_s);
    ov.y = fp4_cvt_f32x4_e4m3x4(
        __uint_as_float((iv.z & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.z & 0xffff0000u) * inv_s,
        __uint_as_float((iv.w & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.w & 0xffff0000u) * inv_s);
    for (int32_t j = 0; j < n; ++j) {
      reinterpret_cast<uint2*>(output + s_dst[j] * hidden)[c] = ov;
    }
  }
}

// Two-launch path with destinations from the deterministic prep kernel.
__global__ void __launch_bounds__(256)
    fp4_fused_quant_scatter_kernel(const c10::BFloat16* __restrict__ input,
                                   const int64_t* __restrict__ expert_ids,
                                   const int32_t* __restrict__ route_rows,
                                   c10::Float8_e4m3fn* __restrict__ output,
                                   float* __restrict__ out_scales,
                                   int32_t hidden,
                                   int32_t topk,
                                   int32_t first_expert,
                                   int32_t local_experts,
                                   int32_t capacity) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ int64_t s_dst[32];
  __shared__ int32_t s_n;

  if (tid == 0) {
    int32_t n = 0;
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t route = token * topk + k;
      const int32_t row = route_rows[route];
      if (row >= 0) {
        const int64_t local_e =
            expert_ids[route] - static_cast<int64_t>(first_expert);
        if (local_e >= 0 && local_e < local_experts) {
          s_dst[n++] = local_e * static_cast<int64_t>(capacity) + row;
        }
      }
    }
    s_n = n;
  }
  __syncthreads();
  fp4_quant_scatter_token(input, output, out_scales, hidden, s_dst, s_n);
}

// One CTA per token. Bit-exact with the two-launch path including dead scales.
__global__ void __launch_bounds__(256)
    fp4_fused_1pass_prep_quant_scatter_kernel(
        const c10::BFloat16* __restrict__ input,
        const int64_t* __restrict__ expert_ids,
        int32_t* __restrict__ counts,
        int32_t* __restrict__ route_rows,
        c10::Float8_e4m3fn* __restrict__ output,
        float* __restrict__ out_scales,
        int32_t hidden,
        int32_t topk,
        int32_t num_routes,
        int32_t first_expert,
        int32_t local_experts,
        int32_t capacity) {
  __shared__ int8_t s_re[2560];
  __shared__ int32_t s_my_row[32];
  __shared__ int64_t s_dst[32];
  __shared__ int32_t s_n;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  for (int32_t r = tid; r < num_routes; r += 256) {
    const int64_t e = expert_ids[r] - static_cast<int64_t>(first_expert);
    s_re[r] = (e >= 0 && e < local_experts) ? static_cast<int8_t>(e) : -1;
  }
  __syncthreads();

  // Count all earlier matches, including any in this token, in route order.
  const int32_t r_base = token * topk;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  for (int32_t k = warp; k < topk; k += 8) {
    const int32_t route = r_base + k;
    const int8_t target_e = s_re[route];
    int32_t row = -1;
    if (target_e >= 0) {
      row = 0;
      for (int32_t j = lane; j < route; j += 32) {
        row += s_re[j] == target_e;
      }
#pragma unroll
      for (int32_t offset = 16; offset > 0; offset >>= 1) {
        row += __shfl_xor_sync(0xffffffffu, row, offset);
      }
    }
    if (lane == 0) {
      s_my_row[k] = row;
      route_rows[route] = row;
    }
  }

  // Four lanes per expert. CTA 0 publishes counts and zeros dead scales.
  if (token == 0) {
    const int32_t e = tid >> 2;
    const int32_t lane4 = tid & 3;
    int32_t count = 0;
    for (int32_t j = lane4; j < num_routes; j += 4) {
      count += s_re[j] == e;
    }
    count += __shfl_xor_sync(0xffffffffu, count, 2);
    count += __shfl_xor_sync(0xffffffffu, count, 1);
    if (e < local_experts) {
      if (lane4 == 0) {
        counts[e] = count;
      }
      const int64_t sa_base = static_cast<int64_t>(e) * capacity;
      for (int32_t row = count + lane4; row < capacity; row += 4) {
        out_scales[sa_base + row] = 0.0f;
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    const int32_t row = lane < topk ? s_my_row[lane] : -1;
    const bool live = row >= 0 && row < capacity;
    const uint32_t mask = __ballot_sync(0xffffffffu, live);
    if (live) {
      const int32_t slot = __popc(mask & ((1u << lane) - 1u));
      s_dst[slot] = static_cast<int64_t>(s_re[r_base + lane]) * capacity + row;
    }
    if (lane == 0) {
      s_n = __popc(mask);
    }
  }
  __syncthreads();
  fp4_quant_scatter_token(input, output, out_scales, hidden, s_dst, s_n);
}

// Coalesced uint4 scatter of pre-quantized FP8 tokens + per-token scales using precomputed route_rows.
__global__ void __launch_bounds__(256) fp4_masked_scatter_pre_kernel(
    const c10::Float8_e4m3fn* __restrict__ q_tok,
    const float* __restrict__ sa_tok,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ out_scales,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity) {
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int32_t row = route_rows[route];
  if (row < 0) return;
  const int64_t local_e =
      expert_ids[route] - static_cast<int64_t>(first_expert);
  if (local_e < 0 || local_e >= local_experts) return;
  const int32_t token = route / topk;
  const int64_t dst_row = local_e * static_cast<int64_t>(capacity) + row;
  if (threadIdx.x == 0) {
    out_scales[dst_row] = sa_tok[token];
  }
  const int32_t vec16 = hidden >> 4;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      q_tok + static_cast<int64_t>(token) * hidden);
  uint4* dst_v = reinterpret_cast<uint4*>(output + dst_row * hidden);
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec16; c += 256) {
    dst_v[c] = __ldg(src_v + c);
  }
}

// Coalesced uint4 scatter directly from 16B-aligned packed UInt8 [M, H + 16] tokens.
__global__ void __launch_bounds__(256) fp4_masked_scatter_packed_u8_kernel(
    const uint8_t* __restrict__ packed_tok,
    int64_t row_stride,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ out_scales,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity) {
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int32_t row = route_rows[route];
  if (row < 0) return;
  const int64_t local_e =
      expert_ids[route] - static_cast<int64_t>(first_expert);
  if (local_e < 0 || local_e >= local_experts) return;
  const int32_t token = route / topk;
  const int64_t dst_row = local_e * static_cast<int64_t>(capacity) + row;
  const uint8_t* row_ptr = packed_tok + token * row_stride;
  if (threadIdx.x == 0) {
    out_scales[dst_row] = *reinterpret_cast<const float*>(row_ptr + hidden);
  }
  const int32_t vec16 = hidden >> 4;
  const uint4* src_v = reinterpret_cast<const uint4*>(row_ptr);
  uint4* dst_v = reinterpret_cast<uint4*>(output + dst_row * hidden);
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec16; c += 256) {
    dst_v[c] = __ldg(src_v + c);
  }
}

// General atomicAdd masked scatter for large M.
__global__ void __launch_bounds__(256) fp4_masked_scatter_atomic_kernel(
    const c10::Float8_e4m3fn* __restrict__ q_tok,
    const float* __restrict__ sa_tok,
    const int64_t* __restrict__ expert_ids,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ out_scales,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity) {
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int64_t local_e =
      expert_ids[route] - static_cast<int64_t>(first_expert);
  if (local_e < 0 || local_e >= local_experts) {
    if (threadIdx.x == 0) route_rows[route] = -1;
    return;
  }
  __shared__ int32_t s_row;
  const int32_t token = route / topk;
  if (threadIdx.x == 0) {
    const int32_t r = atomicAdd(counts + local_e, 1);
    s_row = r;
    route_rows[route] = r;
    out_scales[local_e * static_cast<int64_t>(capacity) + r] = sa_tok[token];
  }
  __syncthreads();
  const int32_t row = s_row;
  const int64_t dst_row = local_e * static_cast<int64_t>(capacity) + row;
  const int32_t vec16 = hidden >> 4;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      q_tok + static_cast<int64_t>(token) * hidden);
  uint4* dst_v = reinterpret_cast<uint4*>(output + dst_row * hidden);
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec16; c += 256) {
    dst_v[c] = __ldg(src_v + c);
  }
}

// General atomicAdd masked scatter directly from packed UInt8 [M, H + 16].
__global__ void __launch_bounds__(256) fp4_masked_scatter_atomic_packed_u8_kernel(
    const uint8_t* __restrict__ packed_tok,
    int64_t row_stride,
    const int64_t* __restrict__ expert_ids,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ out_scales,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ route_rows,
    int32_t hidden,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts,
    int32_t capacity) {
  const int32_t route = static_cast<int32_t>(blockIdx.x);
  const int64_t local_e =
      expert_ids[route] - static_cast<int64_t>(first_expert);
  if (local_e < 0 || local_e >= local_experts) {
    if (threadIdx.x == 0) route_rows[route] = -1;
    return;
  }
  __shared__ int32_t s_row;
  const int32_t token = route / topk;
  const uint8_t* row_ptr = packed_tok + token * row_stride;
  if (threadIdx.x == 0) {
    const int32_t r = atomicAdd(counts + local_e, 1);
    s_row = r;
    route_rows[route] = r;
    out_scales[local_e * static_cast<int64_t>(capacity) + r] =
        *reinterpret_cast<const float*>(row_ptr + hidden);
  }
  __syncthreads();
  const int32_t row = s_row;
  const int64_t dst_row = local_e * static_cast<int64_t>(capacity) + row;
  const int32_t vec16 = hidden >> 4;
  const uint4* src_v = reinterpret_cast<const uint4*>(row_ptr);
  uint4* dst_v = reinterpret_cast<uint4*>(output + dst_row * hidden);
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < vec16; c += 256) {
    dst_v[c] = __ldg(src_v + c);
  }
}

// Masked SwiGLU (limit-clamped) + per-token dynamic FP8 quant.
// Grid: dim3(cap, E), Block: 256. Skips invalid rows >= counts[e].
template <bool Blk8>
__global__ void __launch_bounds__(256) fp4_swiglu_quant_masked_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    const int32_t* __restrict__ counts,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t intermediate,
    int32_t capacity,
    float limit) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t expert = static_cast<int32_t>(blockIdx.y);
  if (row >= counts[expert]) return;

  __shared__ float s_red[8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t flat_row =
      static_cast<int64_t>(expert) * static_cast<int64_t>(capacity) + row;
  const c10::BFloat16* row_ptr =
      gate_up + flat_row * (static_cast<int64_t>(intermediate) * 2);
  const c10::BFloat16* g_ptr = row_ptr;
  const c10::BFloat16* u_ptr = row_ptr + intermediate;
  c10::Float8_e4m3fn* o_ptr =
      output + flat_row * static_cast<int64_t>(intermediate);

  const int32_t vec8 = intermediate >> 3;
  const uint4* base_v = reinterpret_cast<const uint4*>(row_ptr);
  const uint4* gv = reinterpret_cast<const uint4*>(g_ptr);
  const uint4* uv = reinterpret_cast<const uint4*>(u_ptr);
  uint2* ov = reinterpret_cast<uint2*>(o_ptr);

  // Common case I=2304 (vec8=288 <= 512 = 2*256): hold in 16 regs -> 1 HBM read!
  if (vec8 <= 512) {
    float r0[8], r1[8];
    float amax = 0.0f;
    auto eval_vec8 = [&](int32_t c, float* out_f) {
      uint4 g4, u4;
      if constexpr (Blk8) {
        g4 = __ldg(base_v + (c << 1));
        u4 = __ldg(base_v + (c << 1) + 1);
      } else {
        g4 = __ldg(gv + c);
        u4 = __ldg(uv + c);
      }
      float gf[8] = {
          __uint_as_float((g4.x & 0xffffu) << 16),
          __uint_as_float(g4.x & 0xffff0000u),
          __uint_as_float((g4.y & 0xffffu) << 16),
          __uint_as_float(g4.y & 0xffff0000u),
          __uint_as_float((g4.z & 0xffffu) << 16),
          __uint_as_float(g4.z & 0xffff0000u),
          __uint_as_float((g4.w & 0xffffu) << 16),
          __uint_as_float(g4.w & 0xffff0000u),
      };
      float uf[8] = {
          __uint_as_float((u4.x & 0xffffu) << 16),
          __uint_as_float(u4.x & 0xffff0000u),
          __uint_as_float((u4.y & 0xffffu) << 16),
          __uint_as_float(u4.y & 0xffff0000u),
          __uint_as_float((u4.z & 0xffffu) << 16),
          __uint_as_float(u4.z & 0xffff0000u),
          __uint_as_float((u4.w & 0xffffu) << 16),
          __uint_as_float(u4.w & 0xffff0000u),
      };
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float g = fminf(gf[i], limit);
        const float u = fminf(limit, fmaxf(-limit, uf[i]));
        const float v = (g / (1.0f + __expf(-g))) * u;
        out_f[i] = v;
        amax = fmaxf(amax, fabsf(v));
      }
    };
    const int32_t c0 = tid;
    const int32_t c1 = tid + 256;
    if (c0 < vec8) eval_vec8(c0, r0);
    if (c1 < vec8) eval_vec8(c1, r1);
    const float row_max = block_reduce_max_256(amax, s_red);
    const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
    const float inv_s = 1.0f / scale;
    if (tid == 0) scales[flat_row] = scale;
    auto store_vec8 = [&](int32_t c, const float* buf) {
      uint2 st;
      st.x = fp4_cvt_f32x4_e4m3x4(buf[0] * inv_s, buf[1] * inv_s,
                                  buf[2] * inv_s, buf[3] * inv_s);
      st.y = fp4_cvt_f32x4_e4m3x4(buf[4] * inv_s, buf[5] * inv_s,
                                  buf[6] * inv_s, buf[7] * inv_s);
      ov[c] = st;
    };
    if (c0 < vec8) store_vec8(c0, r0);
    if (c1 < vec8) store_vec8(c1, r1);
    return;
  }

  float amax = 0.0f;
  for (int32_t i = tid; i < intermediate; i += 256) {
    float g_raw, u_raw;
    if constexpr (Blk8) {
      const int32_t idx = ((i >> 3) << 4) + (i & 7);
      g_raw = static_cast<float>(row_ptr[idx]);
      u_raw = static_cast<float>(row_ptr[idx + 8]);
    } else {
      g_raw = static_cast<float>(g_ptr[i]);
      u_raw = static_cast<float>(u_ptr[i]);
    }
    const float g = fminf(g_raw, limit);
    const float u = fminf(limit, fmaxf(-limit, u_raw));
    const float v = (g / (1.0f + __expf(-g))) * u;
    amax = fmaxf(amax, fabsf(v));
  }
  const float row_max = block_reduce_max_256(amax, s_red);
  const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
  const float inv_s = 1.0f / scale;
  if (tid == 0) scales[flat_row] = scale;
  for (int32_t i = tid; i < intermediate; i += 256) {
    float g_raw, u_raw;
    if constexpr (Blk8) {
      const int32_t idx = ((i >> 3) << 4) + (i & 7);
      g_raw = static_cast<float>(row_ptr[idx]);
      u_raw = static_cast<float>(row_ptr[idx + 8]);
    } else {
      g_raw = static_cast<float>(g_ptr[i]);
      u_raw = static_cast<float>(u_ptr[i]);
    }
    const float g = fminf(g_raw, limit);
    const float u = fminf(limit, fmaxf(-limit, u_raw));
    const float v = (g / (1.0f + __expf(-g))) * u;
    o_ptr[i] = c10::Float8_e4m3fn(
        fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, v * inv_s)));
  }
}

// Per-token dynamic quant for DeepEP-dispatched [E, cap, H] BF16 valid prefixes.
__global__ void __launch_bounds__(256) fp4_quant_dispatched_kernel(
    const c10::BFloat16* __restrict__ input,
    const int32_t* __restrict__ counts,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t k_dim,
    int32_t capacity) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t expert = static_cast<int32_t>(blockIdx.y);
  if (row >= counts[expert]) return;
  __shared__ float s_red[8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t flat_row =
      static_cast<int64_t>(expert) * static_cast<int64_t>(capacity) + row;
  const int32_t vec8 = k_dim >> 3;
  const uint4* src_v =
      reinterpret_cast<const uint4*>(input + flat_row * k_dim);
  uint2* dst_v = reinterpret_cast<uint2*>(output + flat_row * k_dim);
  float amax = 0.0f;
  for (int32_t c = tid; c < vec8; c += 256) {
    const uint4 iv = __ldg(src_v + c);
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.x & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.x & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.y & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.y & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.z & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.z & 0xffff0000u)));
    amax = fmaxf(amax, fabsf(__uint_as_float((iv.w & 0xffffu) << 16)));
    amax = fmaxf(amax, fabsf(__uint_as_float(iv.w & 0xffff0000u)));
  }
  const float row_max = block_reduce_max_256(amax, s_red);
  const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
  const float inv_s = 1.0f / scale;
  if (tid == 0) scales[flat_row] = scale;
  for (int32_t c = tid; c < vec8; c += 256) {
    const uint4 iv = __ldg(src_v + c);
    uint2 ov;
    ov.x = fp4_cvt_f32x4_e4m3x4(
        __uint_as_float((iv.x & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.x & 0xffff0000u) * inv_s,
        __uint_as_float((iv.y & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.y & 0xffff0000u) * inv_s);
    ov.y = fp4_cvt_f32x4_e4m3x4(
        __uint_as_float((iv.z & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.z & 0xffff0000u) * inv_s,
        __uint_as_float((iv.w & 0xffffu) << 16) * inv_s,
        __uint_as_float(iv.w & 0xffff0000u) * inv_s);
    dst_v[c] = ov;
  }
}

// Count routes per local expert (for compact masked prefill & ragged prefill).
__global__ void fp4_count_local_routes_kernel(
    const int64_t* __restrict__ ids,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ local_pos,
    int32_t total_routes,
    int32_t first_expert,
    int32_t local_experts) {
  const int32_t r = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= total_routes) return;
  const int64_t e = ids[r] - static_cast<int64_t>(first_expert);
  if (e >= 0 && e < local_experts) {
    const int32_t slot = atomicAdd(counts + e, 1);
    if (local_pos != nullptr) local_pos[r] = slot;
  } else if (local_pos != nullptr) {
    local_pos[r] = -1;
  }
}

// Prefix-sum local expert counts with alignment (256 for MATE gm3) and compute max_count.
__global__ void fp4_prefix_sum_aligned_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ max_out,
    int32_t local_experts,
    int32_t alignment) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int32_t acc = 0;
  int32_t mx = 0;
  for (int32_t e = 0; e < local_experts; ++e) {
    const int32_t c = counts[e];
    if (c > mx) mx = c;
    offsets[e] = acc;
    if (c > 0) {
      acc += ((c + alignment - 1) / alignment) * alignment;
    }
  }
  offsets[local_experts] = acc;
  if (max_out != nullptr) *max_out = mx;
}

// Ragged scatter of pre-quantized FP8 tokens + per-token FP32 scales into aligned rows.
// Grid: M (num_tokens), Block: 256.
__global__ void __launch_bounds__(256) fp4_ragged_scatter_tokens_kernel(
    const c10::Float8_e4m3fn* __restrict__ q_tok,
    const float* __restrict__ sa_tok,
    const int64_t* __restrict__ ids,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ links,
    int32_t* __restrict__ labels,
    c10::Float8_e4m3fn* __restrict__ q_out,
    float* __restrict__ sa_out,
    int32_t width,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ int32_t s_dst[32];
  __shared__ int32_t s_n;

  if (tid == 0) {
    int32_t n = 0;
    const float sc = sa_tok[token];
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t route = token * topk + k;
      const int32_t loc = links[route];
      if (loc >= 0) {
        const int32_t e =
            static_cast<int32_t>(ids[route] - static_cast<int64_t>(first_expert));
        const int32_t dst = offsets[e] + loc;
        links[route] = dst;
        labels[dst] = e;
        sa_out[dst] = sc;
        s_dst[n++] = dst;
      }
    }
    s_n = n;
  }
  __syncthreads();
  const int32_t n = s_n;
  if (n == 0) return;

  const int32_t vec16 = width >> 4;
  const uint4* src_v = reinterpret_cast<const uint4*>(
      q_tok + static_cast<int64_t>(token) * width);
  for (int32_t c = tid; c < vec16; c += 256) {
    const uint4 v = __ldg(src_v + c);
#pragma unroll 4
    for (int32_t j = 0; j < n; ++j) {
      reinterpret_cast<uint4*>(
          q_out + static_cast<int64_t>(s_dst[j]) * width)[c] = v;
    }
  }
}

// Ragged scatter directly from 16B-aligned packed UInt8 [M, width + 16] tokens.
__global__ void __launch_bounds__(256) fp4_ragged_scatter_packed_u8_kernel(
    const uint8_t* __restrict__ packed_tok,
    int64_t row_stride,
    const int64_t* __restrict__ ids,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ links,
    int32_t* __restrict__ labels,
    c10::Float8_e4m3fn* __restrict__ q_out,
    float* __restrict__ sa_out,
    int32_t width,
    int32_t topk,
    int32_t first_expert,
    int32_t local_experts) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __shared__ int32_t s_dst[32];
  __shared__ int32_t s_n;

  const uint8_t* tok_ptr = packed_tok + token * row_stride;

  if (tid == 0) {
    int32_t n = 0;
    const float sc = *reinterpret_cast<const float*>(tok_ptr + width);
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t route = token * topk + k;
      const int32_t loc = links[route];
      if (loc >= 0) {
        const int32_t e =
            static_cast<int32_t>(ids[route] - static_cast<int64_t>(first_expert));
        const int32_t dst = offsets[e] + loc;
        links[route] = dst;
        labels[dst] = e;
        sa_out[dst] = sc;
        s_dst[n++] = dst;
      }
    }
    s_n = n;
  }
  __syncthreads();
  const int32_t n = s_n;
  if (n == 0) return;

  const int32_t vec16 = width >> 4;
  const uint4* src_v = reinterpret_cast<const uint4*>(tok_ptr);
  for (int32_t c = tid; c < vec16; c += 256) {
    const uint4 v = __ldg(src_v + c);
#pragma unroll 4
    for (int32_t j = 0; j < n; ++j) {
      reinterpret_cast<uint4*>(
          q_out + static_cast<int64_t>(s_dst[j]) * width)[c] = v;
    }
  }
}

// Ragged SwiGLU (limit-clamped) + per-token dynamic FP8 quant.
// Grid: total_padded_rows, Block: 256. Skips padding rows where labels[row] < 0.
template <bool Blk8>
__global__ void __launch_bounds__(256) fp4_swiglu_quant_ragged_kernel(
    const c10::BFloat16* __restrict__ gate_up,
    const int32_t* __restrict__ labels,
    c10::Float8_e4m3fn* __restrict__ output,
    float* __restrict__ scales,
    int32_t intermediate,
    float limit) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (labels[row] < 0) return;

  __shared__ float s_red[8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const c10::BFloat16* row_ptr =
      gate_up + static_cast<int64_t>(row) * (static_cast<int64_t>(intermediate) * 2);
  const c10::BFloat16* g_ptr = row_ptr;
  const c10::BFloat16* u_ptr = row_ptr + intermediate;
  c10::Float8_e4m3fn* o_ptr =
      output + static_cast<int64_t>(row) * static_cast<int64_t>(intermediate);

  const int32_t vec8 = intermediate >> 3;
  const uint4* base_v = reinterpret_cast<const uint4*>(row_ptr);
  const uint4* gv = reinterpret_cast<const uint4*>(g_ptr);
  const uint4* uv = reinterpret_cast<const uint4*>(u_ptr);
  uint2* ov = reinterpret_cast<uint2*>(o_ptr);

  if (vec8 <= 512) {
    float r0[8], r1[8];
    float amax = 0.0f;
    auto eval_vec8 = [&](int32_t c, float* out_f) {
      uint4 g4, u4;
      if constexpr (Blk8) {
        g4 = __ldg(base_v + (c << 1));
        u4 = __ldg(base_v + (c << 1) + 1);
      } else {
        g4 = __ldg(gv + c);
        u4 = __ldg(uv + c);
      }
      float gf[8] = {
          __uint_as_float((g4.x & 0xffffu) << 16),
          __uint_as_float(g4.x & 0xffff0000u),
          __uint_as_float((g4.y & 0xffffu) << 16),
          __uint_as_float(g4.y & 0xffff0000u),
          __uint_as_float((g4.z & 0xffffu) << 16),
          __uint_as_float(g4.z & 0xffff0000u),
          __uint_as_float((g4.w & 0xffffu) << 16),
          __uint_as_float(g4.w & 0xffff0000u),
      };
      float uf[8] = {
          __uint_as_float((u4.x & 0xffffu) << 16),
          __uint_as_float(u4.x & 0xffff0000u),
          __uint_as_float((u4.y & 0xffffu) << 16),
          __uint_as_float(u4.y & 0xffff0000u),
          __uint_as_float((u4.z & 0xffffu) << 16),
          __uint_as_float(u4.z & 0xffff0000u),
          __uint_as_float((u4.w & 0xffffu) << 16),
          __uint_as_float(u4.w & 0xffff0000u),
      };
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float g = fminf(gf[i], limit);
        const float u = fminf(limit, fmaxf(-limit, uf[i]));
        const float v = (g / (1.0f + __expf(-g))) * u;
        out_f[i] = v;
        amax = fmaxf(amax, fabsf(v));
      }
    };
    const int32_t c0 = tid;
    const int32_t c1 = tid + 256;
    if (c0 < vec8) eval_vec8(c0, r0);
    if (c1 < vec8) eval_vec8(c1, r1);
    const float row_max = block_reduce_max_256(amax, s_red);
    const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
    const float inv_s = 1.0f / scale;
    if (tid == 0) scales[row] = scale;
    auto store_vec8 = [&](int32_t c, const float* buf) {
      uint2 st;
      st.x = fp4_cvt_f32x4_e4m3x4(buf[0] * inv_s, buf[1] * inv_s,
                                  buf[2] * inv_s, buf[3] * inv_s);
      st.y = fp4_cvt_f32x4_e4m3x4(buf[4] * inv_s, buf[5] * inv_s,
                                  buf[6] * inv_s, buf[7] * inv_s);
      ov[c] = st;
    };
    if (c0 < vec8) store_vec8(c0, r0);
    if (c1 < vec8) store_vec8(c1, r1);
    return;
  }

  float amax = 0.0f;
  for (int32_t i = tid; i < intermediate; i += 256) {
    float g_raw, u_raw;
    if constexpr (Blk8) {
      const int32_t idx = ((i >> 3) << 4) + (i & 7);
      g_raw = static_cast<float>(row_ptr[idx]);
      u_raw = static_cast<float>(row_ptr[idx + 8]);
    } else {
      g_raw = static_cast<float>(g_ptr[i]);
      u_raw = static_cast<float>(u_ptr[i]);
    }
    const float g = fminf(g_raw, limit);
    const float u = fminf(limit, fmaxf(-limit, u_raw));
    const float v = (g / (1.0f + __expf(-g))) * u;
    amax = fmaxf(amax, fabsf(v));
  }
  const float row_max = block_reduce_max_256(amax, s_red);
  const float scale = fmaxf(row_max, kFp8ScaleEps) * (1.0f / kFp8E4M3Max);
  const float inv_s = 1.0f / scale;
  if (tid == 0) scales[row] = scale;
  for (int32_t i = tid; i < intermediate; i += 256) {
    float g_raw, u_raw;
    if constexpr (Blk8) {
      const int32_t idx = ((i >> 3) << 4) + (i & 7);
      g_raw = static_cast<float>(row_ptr[idx]);
      u_raw = static_cast<float>(row_ptr[idx + 8]);
    } else {
      g_raw = static_cast<float>(g_ptr[i]);
      u_raw = static_cast<float>(u_ptr[i]);
    }
    const float g = fminf(g_raw, limit);
    const float u = fminf(limit, fmaxf(-limit, u_raw));
    const float v = (g / (1.0f + __expf(-g))) * u;
    o_ptr[i] = c10::Float8_e4m3fn(
        fminf(kFp8E4M3Max, fmaxf(-kFp8E4M3Max, v * inv_s)));
  }
}

// Token-block vectorized ragged weighted combine (BF16 / FP32).
template <typename OutT>
__global__ void __launch_bounds__(256) fp4_ragged_combine_tokens_kernel(
    const c10::BFloat16* __restrict__ expert,
    const int32_t* __restrict__ links,
    const float* __restrict__ weights,
    OutT* __restrict__ output,
    int32_t width,
    int32_t topk) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  __shared__ int32_t s_rows[32];
  __shared__ float s_w[32];
  __shared__ int32_t s_n;
  if (threadIdx.x == 0) {
    int32_t n = 0;
    for (int32_t k = 0; k < topk; ++k) {
      const int32_t route = token * topk + k;
      const int32_t row = links[route];
      if (row >= 0) {
        s_w[n] = weights[route];
        s_rows[n] = row;
        ++n;
      }
    }
    s_n = n;
  }
  __syncthreads();
  const int32_t n = s_n;
  if constexpr (std::is_same_v<OutT, c10::BFloat16>) {
    if ((width & 7) == 0) {
      const int32_t vec_w = width >> 3;
      uint4* out_v =
          reinterpret_cast<uint4*>(output + static_cast<int64_t>(token) * width);
      if (n == 0) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int32_t v = threadIdx.x; v < vec_w; v += 256) out_v[v] = z;
        return;
      }
      for (int32_t v = threadIdx.x; v < vec_w; v += 256) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int32_t j = 0; j < n; ++j) {
          const float wj = s_w[j];
          const uint4 ld = reinterpret_cast<const uint4*>(
              expert + static_cast<int64_t>(s_rows[j]) * width)[v];
          const c10::BFloat16* b = reinterpret_cast<const c10::BFloat16*>(&ld);
#pragma unroll
          for (int t = 0; t < 8; ++t) acc[t] += wj * static_cast<float>(b[t]);
        }
        uint4 st;
        c10::BFloat16* o = reinterpret_cast<c10::BFloat16*>(&st);
#pragma unroll
        for (int t = 0; t < 8; ++t) o[t] = static_cast<c10::BFloat16>(acc[t]);
        out_v[v] = st;
      }
      return;
    }
  }
  for (int32_t col = threadIdx.x; col < width; col += 256) {
    float sum = 0.f;
    for (int32_t j = 0; j < n; ++j) {
      sum += s_w[j] *
             static_cast<float>(
                 expert[static_cast<int64_t>(s_rows[j]) * width + col]);
    }
    output[static_cast<int64_t>(token) * width + col] = static_cast<OutT>(sum);
  }
}

int32_t pinned_read_i32(const torch::Device& dev,
                        const int32_t* dev_ptr,
                        musaStream_t stream) {
  struct Slot {
    int32_t* host = nullptr;
    musaEvent_t ev = nullptr;
    std::mutex mu;
  };
  static Slot* slots[16] = {nullptr};
  static std::mutex init_mu;
  const int dev_idx = dev.index();
  CHECK_GE(dev_idx, 0);
  CHECK_LT(dev_idx, 16);
  Slot* s = slots[dev_idx];
  if (s == nullptr) {
    std::lock_guard<std::mutex> g(init_mu);
    s = slots[dev_idx];
    if (s == nullptr) {
      auto* ns = new Slot();
      CHECK_EQ(musaHostAlloc(&ns->host, 4096, musaHostAllocPortable),
               musaSuccess);
      CHECK_EQ(musaEventCreateWithFlags(&ns->ev, musaEventDisableTiming),
               musaSuccess);
      slots[dev_idx] = ns;
      s = ns;
    }
  }
  std::lock_guard<std::mutex> lock(s->mu);
  CHECK_EQ(musaMemcpyAsync(s->host, dev_ptr, sizeof(int32_t),
                           musaMemcpyDeviceToHost, stream),
           musaSuccess);
  CHECK_EQ(musaEventRecord(s->ev, stream), musaSuccess);
  CHECK_EQ(musaEventSynchronize(s->ev), musaSuccess);
  return *s->host;
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> deepseek_v41_fp4_per_token_quant_fp8(
    const torch::Tensor& input) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK(input.is_contiguous());
  const int64_t rows = input.size(0);
  const int64_t k_dim = input.size(1);
  CHECK_GT(k_dim, 0);
  CHECK_EQ(k_dim % 8, 0);
  torch::DeviceGuard guard(input.device());
  const musaStream_t stream = current_musa_stream(input.device());
  torch::Tensor q = fp4_ws_tensor(
      input.device(), stream, 0, {rows, k_dim}, torch::kFloat8_e4m3fn, false);
  torch::Tensor scales = fp4_ws_tensor(
      input.device(), stream, 1, {rows, 1}, torch::kFloat32, true);
  if (rows > 0) {
    fp4_per_token_quant_fp8_kernel<<<static_cast<uint32_t>(rows), 256, 0,
                                     stream>>>(
        input.data_ptr<c10::BFloat16>(),
        q.data_ptr<c10::Float8_e4m3fn>(),
        scales.data_ptr<float>(),
        static_cast<int32_t>(k_dim));
    check_musa_kernel_launch("V4.1 FP4 per-token dynamic FP8 quant");
  }
  return {q, scales};
}

torch::Tensor deepseek_v41_fp4_pack_gather_fp8(const torch::Tensor& input) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK(input.is_contiguous());
  const int64_t rows = input.size(0);
  const int64_t k_dim = input.size(1);
  CHECK_GT(k_dim, 0);
  CHECK_EQ(k_dim % 16, 0);
  torch::DeviceGuard guard(input.device());
  const musaStream_t stream = current_musa_stream(input.device());
  torch::Tensor packed = torch::empty(
      {rows, k_dim + 16}, input.options().dtype(torch::kUInt8));
  if (rows > 0) {
    fp4_pack_gather_fp8_kernel<<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
        input.data_ptr<c10::BFloat16>(),
        packed.data_ptr<uint8_t>(),
        static_cast<int32_t>(k_dim));
    check_musa_kernel_launch("V4.1 FP4 pack gather FP8");
  }
  return packed;
}

torch::Tensor deepseek_v41_fp4_pack_gather_fp8_gate_u8(
    const torch::Tensor& input,
    const torch::Tensor& route_weights,
    const torch::Tensor& expert_ids) {
  CHECK(input.defined() && route_weights.defined() && expert_ids.defined());
  CHECK_EQ(input.device().type(), torch::kPrivateUse1);
  CHECK_EQ(route_weights.device(), input.device());
  CHECK_EQ(expert_ids.device(), input.device());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(route_weights.scalar_type(), torch::kFloat32);
  CHECK_EQ(expert_ids.scalar_type(), torch::kInt64);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(route_weights.dim(), 2);
  CHECK_EQ(route_weights.size(0), input.size(0));
  CHECK_EQ(expert_ids.sizes(), route_weights.sizes());
  CHECK(input.is_contiguous() && route_weights.is_contiguous() &&
        expert_ids.is_contiguous());
  const int64_t rows = input.size(0);
  CHECK_LE(rows, INT32_MAX);
  const int64_t hidden = input.size(1);
  const int64_t topk = route_weights.size(1);
  const Fp4GateLayout layout = fp4_gate_layout(hidden, topk);
  torch::DeviceGuard guard(input.device());
  torch::Tensor packed = torch::empty({rows, layout.row_stride},
                                      input.options().dtype(torch::kUInt8));
  if (rows > 0) {
    CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
    const musaStream_t stream = current_musa_stream(input.device());
    fp4_pack_gather_fp8_gate_u8_kernel<<<static_cast<uint32_t>(rows),
                                         256,
                                         0,
                                         stream>>>(
        input.data_ptr<torch::BFloat16>(),
        route_weights.data_ptr<float>(),
        expert_ids.data_ptr<int64_t>(),
        packed.data_ptr<uint8_t>(),
        static_cast<int32_t>(hidden),
        static_cast<int32_t>(topk),
        layout);
    check_musa_kernel_launch("V4.1 FP4 pack gather FP8 + gate");
  }
  return packed;
}

std::pair<torch::Tensor, torch::Tensor>
deepseek_v41_fp4_unpack_gate_from_packed_u8(const torch::Tensor& packed_all,
                                            int64_t hidden,
                                            int64_t topk) {
  CHECK(packed_all.defined() &&
        packed_all.device().type() == torch::kPrivateUse1);
  CHECK_EQ(packed_all.dim(), 2);
  CHECK_EQ(packed_all.scalar_type(), torch::kUInt8);
  CHECK(packed_all.is_contiguous());
  const Fp4GateLayout layout = fp4_gate_layout(hidden, topk);
  CHECK_EQ(packed_all.size(1), layout.row_stride);
  const int64_t rows = packed_all.size(0);
  CHECK_LE(rows, INT32_MAX);
  torch::DeviceGuard guard(packed_all.device());
  torch::Tensor weights =
      torch::empty({rows, topk}, packed_all.options().dtype(torch::kFloat32));
  torch::Tensor indices =
      torch::empty({rows, topk}, packed_all.options().dtype(torch::kInt64));
  if (rows > 0) {
    CHECK_EQ(reinterpret_cast<uintptr_t>(packed_all.data_ptr()) % 4, 0);
    const musaStream_t stream = current_musa_stream(packed_all.device());
    const uint32_t blocks = static_cast<uint32_t>((rows + 7) / 8);
    fp4_unpack_gate_from_packed_u8_kernel<<<blocks, 256, 0, stream>>>(
        packed_all.data_ptr<uint8_t>(),
        weights.data_ptr<float>(),
        indices.data_ptr<int64_t>(),
        rows,
        static_cast<int32_t>(topk),
        layout);
    check_musa_kernel_launch("V4.1 FP4 unpack gathered gate");
  }
  return {weights, indices};
}

DeepseekV41Fp4Dispatch deepseek_v41_fp4_dispatch(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    int64_t cap_align) {
  CHECK(input.defined() && expert_ids.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(expert_ids.device(), input.device());
  const bool is_packed = (input.scalar_type() == torch::kUInt8);
  CHECK(is_packed || input.scalar_type() == torch::kBFloat16);
  CHECK_EQ(expert_ids.scalar_type(), torch::kInt64);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(expert_ids.dim(), 2);
  CHECK_EQ(expert_ids.size(0), input.size(0));
  CHECK(is_packed ? is_valid_fp4_packed_u8_2d(input) : input.is_contiguous());
  CHECK(expert_ids.is_contiguous());
  CHECK_GT(local_experts, 0);
  CHECK_GE(first_expert, 0);
  CHECK(cap_align == 16 || cap_align == 32 || cap_align == 128 ||
        cap_align == 256);

  const int64_t rows = input.size(0);
  const int64_t hidden = is_packed ? (input.size(1) - 16) : input.size(1);
  const int64_t topk = expert_ids.size(1);
  const int64_t num_routes = rows * topk;
  CHECK_GT(hidden, 0);
  CHECK_EQ(hidden % 16, 0);

  // Each token routes to distinct experts => max occupancy per expert <= rows.
  const int64_t cap = std::max<int64_t>(
      cap_align, ((rows + cap_align - 1) / cap_align) * cap_align);

  torch::DeviceGuard guard(input.device());
  const musaStream_t stream = current_musa_stream(input.device());
  auto i32 = input.options().dtype(torch::kInt32);

  torch::Tensor output = fp4_ws_tensor(
      input.device(), stream, 2, {local_experts, cap, hidden},
      torch::kFloat8_e4m3fn, false);
  torch::Tensor route_rows = torch::empty({rows, topk}, i32);

  if (rows == 0) {
    torch::Tensor out_scales = fp4_ws_tensor(
        input.device(), stream, 3, {local_experts, cap, 1},
        torch::kFloat32, true);
    torch::Tensor counts = torch::zeros({local_experts}, i32);
    return {output, out_scales, counts, route_rows};
  }

  static const bool use_fused_dispatch =
      util::get_bool_env("XLLM_DSV41_FP4_FUSED_DISPATCH", /*defaultValue=*/true);

  if (use_fused_dispatch && !is_packed && local_experts <= 64 &&
      num_routes <= 2560 && topk <= 32) {
    torch::Tensor out_scales = fp4_ws_tensor(
        input.device(), stream, 3, {local_experts, cap, 1},
        torch::kFloat32, false);
    torch::Tensor counts = torch::empty({local_experts}, i32);
    static const bool use_fused_1pass = util::get_bool_env(
        "XLLM_DSV41_FP4_FUSED_1PASS_DISPATCH", /*defaultValue=*/true);
    if (use_fused_1pass) {
      fp4_fused_1pass_prep_quant_scatter_kernel<<<static_cast<uint32_t>(rows),
                                                  256,
                                                  0,
                                                  stream>>>(
          input.data_ptr<c10::BFloat16>(),
          expert_ids.data_ptr<int64_t>(),
          counts.data_ptr<int32_t>(),
          route_rows.data_ptr<int32_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          out_scales.data_ptr<float>(),
          static_cast<int32_t>(hidden),
          static_cast<int32_t>(topk),
          static_cast<int32_t>(num_routes),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(local_experts),
          static_cast<int32_t>(cap));
      check_musa_kernel_launch("V4.1 FP4 one-pass prep + quant + scatter");
      LOG_FIRST_N(INFO, 4) << "V41_FP4_FUSED_DISPATCH_ACTIVE rows=" << rows
                           << " E=" << local_experts << " cap=" << cap
                           << " one_pass=1";
      return {output, out_scales, counts, route_rows};
    }
    fp4_masked_prep_det_zero_sa_kernel<<<1, 256, 0, stream>>>(
        expert_ids.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        route_rows.data_ptr<int32_t>(),
        out_scales.data_ptr<float>(),
        static_cast<int32_t>(num_routes),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(cap));
    check_musa_kernel_launch("V4.1 FP4 fused det prep + zero sa");
    fp4_fused_quant_scatter_kernel<<<static_cast<uint32_t>(rows), 256, 0,
                                     stream>>>(
        input.data_ptr<c10::BFloat16>(),
        expert_ids.data_ptr<int64_t>(),
        route_rows.data_ptr<int32_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        out_scales.data_ptr<float>(),
        static_cast<int32_t>(hidden),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(cap));
    check_musa_kernel_launch("V4.1 FP4 fused quant + scatter");
    LOG_FIRST_N(INFO, 4) << "V41_FP4_FUSED_DISPATCH_ACTIVE rows=" << rows
                         << " E=" << local_experts << " cap=" << cap;
    return {output, out_scales, counts, route_rows};
  }

  torch::Tensor out_scales = fp4_ws_tensor(
      input.device(), stream, 3, {local_experts, cap, 1},
      torch::kFloat32, true);
  torch::Tensor counts;
  if (is_packed) {
    if (local_experts <= 64 && num_routes <= 1024) {
      counts = torch::empty({local_experts}, i32);
      fp4_masked_prep_det_kernel<<<1, 256, 0, stream>>>(
          expert_ids.data_ptr<int64_t>(),
          counts.data_ptr<int32_t>(),
          route_rows.data_ptr<int32_t>(),
          static_cast<int32_t>(num_routes),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(local_experts));
      check_musa_kernel_launch("V4.1 FP4 masked det prep (packed)");
      fp4_masked_scatter_packed_u8_kernel<<<static_cast<uint32_t>(num_routes),
                                            256, 0, stream>>>(
          input.data_ptr<uint8_t>(),
          input.stride(0),
          expert_ids.data_ptr<int64_t>(),
          route_rows.data_ptr<int32_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          out_scales.data_ptr<float>(),
          static_cast<int32_t>(hidden),
          static_cast<int32_t>(topk),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(local_experts),
          static_cast<int32_t>(cap));
      check_musa_kernel_launch("V4.1 FP4 masked det scatter (packed)");
    } else {
      counts = torch::zeros({local_experts}, i32);
      fp4_masked_scatter_atomic_packed_u8_kernel<<<
          static_cast<uint32_t>(num_routes), 256, 0, stream>>>(
          input.data_ptr<uint8_t>(),
          input.stride(0),
          expert_ids.data_ptr<int64_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          out_scales.data_ptr<float>(),
          counts.data_ptr<int32_t>(),
          route_rows.data_ptr<int32_t>(),
          static_cast<int32_t>(hidden),
          static_cast<int32_t>(topk),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(local_experts),
          static_cast<int32_t>(cap));
      check_musa_kernel_launch("V4.1 FP4 masked atomic scatter (packed)");
    }
    return {output, out_scales, counts, route_rows};
  }

  auto [q_tok, sa_tok] = deepseek_v41_fp4_per_token_quant_fp8(input);
  if (local_experts <= 64 && num_routes <= 1024) {
    counts = torch::empty({local_experts}, i32);
    fp4_masked_prep_det_kernel<<<1, 256, 0, stream>>>(
        expert_ids.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        route_rows.data_ptr<int32_t>(),
        static_cast<int32_t>(num_routes),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts));
    check_musa_kernel_launch("V4.1 FP4 masked det prep");
    fp4_masked_scatter_pre_kernel<<<static_cast<uint32_t>(num_routes), 256, 0,
                                    stream>>>(
        q_tok.data_ptr<c10::Float8_e4m3fn>(),
        sa_tok.data_ptr<float>(),
        expert_ids.data_ptr<int64_t>(),
        route_rows.data_ptr<int32_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        out_scales.data_ptr<float>(),
        static_cast<int32_t>(hidden),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(cap));
    check_musa_kernel_launch("V4.1 FP4 masked det scatter");
  } else {
    counts = torch::zeros({local_experts}, i32);
    fp4_masked_scatter_atomic_kernel<<<static_cast<uint32_t>(num_routes), 256,
                                       0, stream>>>(
        q_tok.data_ptr<c10::Float8_e4m3fn>(),
        sa_tok.data_ptr<float>(),
        expert_ids.data_ptr<int64_t>(),
        output.data_ptr<c10::Float8_e4m3fn>(),
        out_scales.data_ptr<float>(),
        counts.data_ptr<int32_t>(),
        route_rows.data_ptr<int32_t>(),
        static_cast<int32_t>(hidden),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(local_experts),
        static_cast<int32_t>(cap));
    check_musa_kernel_launch("V4.1 FP4 masked atomic scatter");
  }
  return {output, out_scales, counts, route_rows};
}

namespace {

// Scan two warps at a time. Each warp publishes its aligned sum and raw max.
__global__ void fp4_prefix_sum_aligned_fast_kernel(
    const int32_t* __restrict__ counts,
    int32_t* __restrict__ offsets,
    int32_t local_experts,
    int32_t alignment) {
  __shared__ int2 summaries[2];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  int32_t total = 0;
  int32_t max_count = 0;
  for (int32_t base = 0; base < local_experts; base += 64) {
    const int32_t e = base + tid;
    const int32_t count = e < local_experts ? counts[e] : 0;
    const int32_t padded = ((count + alignment - 1) / alignment) * alignment;
    int32_t sum = padded;
    int32_t peak = count;
#pragma unroll
    for (int32_t step = 1; step < 32; step <<= 1) {
      const int32_t prev_sum = __shfl_up_sync(0xffffffffu, sum, step);
      const int32_t prev_peak = __shfl_up_sync(0xffffffffu, peak, step);
      if (lane >= step) {
        sum += prev_sum;
        peak = max(peak, prev_peak);
      }
    }
    if (lane == 31) {
      summaries[warp] = make_int2(sum, peak);
    }
    __syncthreads();
    const int2 first = summaries[0];
    const int2 second = summaries[1];
    if (e < local_experts) {
      offsets[e] = total + (warp == 0 ? 0 : first.x) + sum - padded;
    }
    total += first.x + second.x;
    max_count = max(max_count, max(first.y, second.y));
    __syncthreads();
  }
  if (tid == 0) {
    offsets[local_experts] = total;
    offsets[local_experts + 1] = max_count;
  }
}

__device__ __forceinline__ void fp4_accumulate_bf16x8(const uint4 value,
                                                      float weight,
                                                      float2* acc) {
  const auto* pairs = reinterpret_cast<const __mt_bfloat162*>(&value);
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const float2 x = __bfloat1622float2(pairs[i]);
    acc[i].x += weight * x.x;
    acc[i].y += weight * x.y;
  }
}

__global__ void __launch_bounds__(256)
    fp4_ragged_combine_tokens_fast_bf16_kernel(
        const c10::BFloat16* __restrict__ expert,
        const int32_t* __restrict__ links,
        const float* __restrict__ weights,
        c10::BFloat16* __restrict__ output,
        int32_t width,
        int32_t topk) {
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vec_w = width >> 3;
  const auto* src = reinterpret_cast<const uint4*>(expert);
  auto* dst =
      reinterpret_cast<uint4*>(output) + static_cast<int64_t>(token) * vec_w;
  int32_t r[8];
  float w[8];
  int32_t n = 0;
#pragma unroll 8
  for (int32_t k = 0; k < topk; ++k) {
    const int32_t route = token * topk + k;
    const int32_t row = __ldg(links + route);
    if (row >= 0) {
      r[n] = row;
      w[n] = __ldg(weights + route);
      ++n;
    }
  }
  if (n == 0) {
    for (int32_t v = tid; v < vec_w; v += 256) {
      dst[v] = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  for (int32_t v = tid; v < vec_w; v += 256) {
    float2 acc[4] = {};
    if (n == 1) {
      const uint4 value = __ldg(src + static_cast<int64_t>(r[0]) * vec_w + v);
      fp4_accumulate_bf16x8(value, w[0], acc);
    } else {
      for (int32_t j = 0; j < n; ++j) {
        const uint4 value = __ldg(src + static_cast<int64_t>(r[j]) * vec_w + v);
        fp4_accumulate_bf16x8(value, w[j], acc);
      }
    }
    uint4 packed;
    auto* pairs = reinterpret_cast<__mt_bfloat162*>(&packed);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      pairs[i] = __float22bfloat162_rn(acc[i]);
    }
    dst[v] = packed;
  }
}

std::pair<int32_t, int32_t> pinned_read_2xi32(const torch::Device& dev,
                                              const int32_t* dev_ptr,
                                              musaStream_t stream) {
  struct Slot {
    int32_t* host = nullptr;
    musaEvent_t ev = nullptr;
    std::mutex mu;
  };
  static Slot slots[16];
  const int32_t idx = dev.index();
  CHECK_GE(idx, 0);
  CHECK_LT(idx, 16);
  Slot& slot = slots[idx];
  std::lock_guard<std::mutex> lock(slot.mu);
  constexpr size_t kBytes = 2 * sizeof(int32_t);
  if (slot.host == nullptr) {
    CHECK_EQ(musaHostAlloc(&slot.host, kBytes, musaHostAllocPortable),
             musaSuccess);
    CHECK_EQ(musaEventCreateWithFlags(&slot.ev, musaEventDisableTiming),
             musaSuccess);
  }
  CHECK_EQ(musaMemcpyAsync(
               slot.host, dev_ptr, kBytes, musaMemcpyDeviceToHost, stream),
           musaSuccess);
  CHECK_EQ(musaEventRecord(slot.ev, stream), musaSuccess);
  CHECK_EQ(musaEventSynchronize(slot.ev), musaSuccess);
  return {slot.host[0], slot.host[1]};
}

void count_prefill_routes(const torch::Tensor& ids,
                          const torch::Tensor& counts,
                          const torch::Tensor& links,
                          int64_t first_expert,
                          musaStream_t stream) {
  const int64_t num_routes = links.numel();
  if (num_routes == 0) {
    return;
  }
  const uint32_t blocks = static_cast<uint32_t>((num_routes + 255) / 256);
  fp4_count_local_routes_kernel<<<blocks, 256, 0, stream>>>(
      ids.data_ptr<int64_t>(),
      counts.data_ptr<int32_t>(),
      links.data_ptr<int32_t>(),
      static_cast<int32_t>(num_routes),
      static_cast<int32_t>(first_expert),
      static_cast<int32_t>(counts.numel()));
  check_musa_kernel_launch("V4.1 FP4 prefill count routes");
}

}  // namespace

bool deepseek_v41_fp4_prefill_fast_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_DSV41_FP4_PREFILL_FAST", /*defaultValue=*/true);
  return enabled;
}

DeepseekV41Fp4PrefillPlan deepseek_v41_fp4_prefill_plan(
    const torch::Tensor& ids,
    int64_t first_expert,
    int64_t local_experts) {
  CHECK(ids.defined() && ids.device().type() == torch::kPrivateUse1);
  CHECK_EQ(ids.dim(), 2);
  CHECK_EQ(ids.scalar_type(), torch::kInt64);
  CHECK(ids.is_contiguous());
  CHECK_GE(first_expert, 0);
  CHECK_GT(local_experts, 0);
  torch::DeviceGuard guard(ids.device());
  const musaStream_t stream = current_musa_stream(ids.device());
  const int64_t num_routes = ids.numel();
  const auto i32 = ids.options().dtype(torch::kInt32);
  DeepseekV41Fp4PrefillPlan plan;
  plan.counts = torch::empty({local_experts}, i32);
  CHECK_EQ(
      musaMemsetAsync(
          plan.counts.data_ptr(), 0, local_experts * sizeof(int32_t), stream),
      musaSuccess);
  plan.links = torch::empty({num_routes}, i32);
  count_prefill_routes(ids, plan.counts, plan.links, first_expert, stream);
  plan.offsets = torch::empty({local_experts + 2}, i32);
  fp4_prefix_sum_aligned_fast_kernel<<<1, 64, 0, stream>>>(
      plan.counts.data_ptr<int32_t>(),
      plan.offsets.data_ptr<int32_t>(),
      static_cast<int32_t>(local_experts),
      /*alignment=*/256);
  check_musa_kernel_launch("V4.1 FP4 prefill prefix sum");
  std::tie(plan.total_padded, plan.max_count) = pinned_read_2xi32(
      ids.device(), plan.offsets.data_ptr<int32_t>() + local_experts, stream);
  plan.route_ids = ids;
  plan.first_expert = first_expert;
  plan.local_experts = local_experts;
  plan.rows = ids.size(0);
  plan.topk = ids.size(1);
  plan.device = ids.device();
  plan.consumed = false;
  return plan;
}

namespace {

struct ConsumedPrefillPlan {
  torch::Tensor counts;
  torch::Tensor links;
  torch::Tensor offsets;
  int32_t total_padded = 0;
  int32_t max_count = 0;
};

ConsumedPrefillPlan consume_prefill_plan(DeepseekV41Fp4PrefillPlan& plan,
                                         const torch::Tensor& ids,
                                         int64_t first_expert,
                                         int64_t local_experts) {
  CHECK(!plan.consumed && plan.counts.defined() && plan.links.defined() &&
        plan.offsets.defined() && plan.route_ids.defined())
      << "DeepseekV41Fp4PrefillPlan is empty or already consumed";
  CHECK_EQ(plan.device, ids.device())
      << "DeepseekV41Fp4PrefillPlan device mismatch";
  CHECK_EQ(plan.first_expert, first_expert)
      << "DeepseekV41Fp4PrefillPlan first_expert mismatch";
  CHECK_EQ(plan.local_experts, local_experts)
      << "DeepseekV41Fp4PrefillPlan local_experts mismatch";
  CHECK_EQ(plan.rows, ids.size(0))
      << "DeepseekV41Fp4PrefillPlan rows mismatch";
  CHECK_EQ(plan.topk, ids.size(1))
      << "DeepseekV41Fp4PrefillPlan topk mismatch";
  CHECK(plan.route_ids.storage().data() == ids.storage().data() &&
        plan.route_ids.data_ptr<int64_t>() == ids.data_ptr<int64_t>())
      << "DeepseekV41Fp4PrefillPlan route source mismatch";
  CHECK_EQ(plan.counts.numel(), local_experts);
  CHECK_EQ(plan.offsets.numel(), local_experts + 2);
  CHECK_EQ(plan.links.numel(), ids.numel());
  CHECK_EQ(plan.counts.device(), plan.device);
  CHECK_EQ(plan.links.device(), plan.device);
  CHECK_EQ(plan.offsets.device(), plan.device);

  ConsumedPrefillPlan out;
  out.counts = std::move(plan.counts);
  out.links = std::move(plan.links);
  out.offsets = std::move(plan.offsets);
  out.total_padded = plan.total_padded;
  out.max_count = plan.max_count;
  plan.route_ids = torch::Tensor();
  plan.counts = torch::Tensor();
  plan.links = torch::Tensor();
  plan.offsets = torch::Tensor();
  plan.total_padded = 0;
  plan.max_count = 0;
  plan.first_expert = -1;
  plan.local_experts = 0;
  plan.rows = 0;
  plan.topk = 0;
  plan.consumed = true;
  return out;
}

void check_compact_prefill_input(const torch::Tensor& input,
                                 const torch::Tensor& expert_ids,
                                 int64_t cap_align) {
  CHECK(input.defined() && expert_ids.defined());
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(expert_ids.dim(), 2);
  const bool is_packed = input.scalar_type() == torch::kUInt8;
  CHECK(is_packed || input.scalar_type() == torch::kBFloat16);
  CHECK_EQ(expert_ids.scalar_type(), torch::kInt64);
  CHECK(is_packed ? is_valid_fp4_packed_u8_2d(input) : input.is_contiguous());
  CHECK(expert_ids.is_contiguous());
  CHECK_EQ(input.size(0), expert_ids.size(0));
  CHECK_EQ(input.device(), expert_ids.device());
  CHECK(cap_align == 16 || cap_align == 32 || cap_align == 128 ||
        cap_align == 256);
  const int64_t hidden = is_packed ? input.size(1) - 16 : input.size(1);
  CHECK_GT(hidden, 0);
  CHECK_EQ(hidden % 16, 0);
}

DeepseekV41Fp4Dispatch scatter_compact_prefill(const torch::Tensor& input,
                                               const torch::Tensor& expert_ids,
                                               const torch::Tensor& counts,
                                               const torch::Tensor& route_rows,
                                               int32_t max_cnt,
                                               int64_t first_expert,
                                               int64_t local_experts,
                                               int64_t cap_align,
                                               musaStream_t stream) {
  const bool is_packed = input.scalar_type() == torch::kUInt8;
  const int64_t hidden = is_packed ? input.size(1) - 16 : input.size(1);
  const int64_t topk = expert_ids.size(1);
  const int64_t num_routes = route_rows.numel();
  const int64_t cap = std::max<int64_t>(
      cap_align, ((static_cast<int64_t>(max_cnt) + cap_align - 1) / cap_align) *
                     cap_align);
  torch::Tensor output = fp4_ws_tensor(
      input.device(), stream, 2, {local_experts, cap, hidden},
      torch::kFloat8_e4m3fn, false);
  torch::Tensor out_scales = fp4_ws_tensor(
      input.device(), stream, 3, {local_experts, cap, 1},
      torch::kFloat32, true);
  if (max_cnt > 0) {
    if (is_packed) {
      fp4_masked_scatter_packed_u8_kernel<<<static_cast<uint32_t>(num_routes),
                                            256, 0, stream>>>(
          input.data_ptr<uint8_t>(),
          input.stride(0),
          expert_ids.data_ptr<int64_t>(),
          route_rows.data_ptr<int32_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          out_scales.data_ptr<float>(),
          static_cast<int32_t>(hidden),
          static_cast<int32_t>(topk),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(local_experts),
          static_cast<int32_t>(cap));
      check_musa_kernel_launch("V4.1 FP4 compact scatter (packed)");
    } else {
      auto [q_tok, sa_tok] = deepseek_v41_fp4_per_token_quant_fp8(input);
      fp4_masked_scatter_pre_kernel<<<static_cast<uint32_t>(num_routes), 256, 0,
                                      stream>>>(
          q_tok.data_ptr<c10::Float8_e4m3fn>(),
          sa_tok.data_ptr<float>(),
          expert_ids.data_ptr<int64_t>(),
          route_rows.data_ptr<int32_t>(),
          output.data_ptr<c10::Float8_e4m3fn>(),
          out_scales.data_ptr<float>(),
          static_cast<int32_t>(hidden),
          static_cast<int32_t>(topk),
          static_cast<int32_t>(first_expert),
          static_cast<int32_t>(local_experts),
          static_cast<int32_t>(cap));
      check_musa_kernel_launch("V4.1 FP4 compact scatter");
    }
  }
  return DeepseekV41Fp4Dispatch{output, out_scales, counts, route_rows};
}

}  // namespace

std::optional<DeepseekV41Fp4Dispatch> deepseek_v41_fp4_dispatch_compact(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    int64_t first_expert,
    int64_t local_experts,
    int64_t max_cap,
    int64_t cap_align) {
  check_compact_prefill_input(input, expert_ids, cap_align);
  const int64_t rows = input.size(0);
  const int64_t topk = expert_ids.size(1);
  if (rows == 0) {
    return deepseek_v41_fp4_dispatch(
        input, expert_ids, first_expert, local_experts, cap_align);
  }
  torch::DeviceGuard guard(input.device());
  const musaStream_t stream = current_musa_stream(input.device());
  auto i32 = input.options().dtype(torch::kInt32);
  torch::Tensor counts = torch::zeros({local_experts}, i32);
  torch::Tensor route_rows = torch::empty({rows, topk}, i32);
  count_prefill_routes(expert_ids, counts, route_rows, first_expert, stream);
  torch::Tensor offsets = torch::empty({local_experts + 1}, i32);
  torch::Tensor max_t = torch::empty({1}, i32);
  fp4_prefix_sum_aligned_kernel<<<1, 1, 0, stream>>>(
      counts.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(),
      max_t.data_ptr<int32_t>(),
      static_cast<int32_t>(local_experts),
      static_cast<int32_t>(cap_align));
  check_musa_kernel_launch("V4.1 FP4 compact max occupancy");
  const int32_t max_cnt =
      pinned_read_i32(input.device(), max_t.data_ptr<int32_t>(), stream);
  if (max_cnt > max_cap) {
    return std::nullopt;
  }
  return scatter_compact_prefill(input,
                                 expert_ids,
                                 counts,
                                 route_rows,
                                 max_cnt,
                                 first_expert,
                                 local_experts,
                                 cap_align,
                                 stream);
}

DeepseekV41Fp4Dispatch deepseek_v41_fp4_dispatch_compact_from_plan(
    const torch::Tensor& input,
    const torch::Tensor& expert_ids,
    DeepseekV41Fp4PrefillPlan& plan,
    int64_t first_expert,
    int64_t local_experts,
    int64_t cap_align) {
  check_compact_prefill_input(input, expert_ids, cap_align);
  auto consumed =
      consume_prefill_plan(plan, expert_ids, first_expert, local_experts);
  torch::DeviceGuard guard(input.device());
  const int64_t rows = input.size(0);
  const int64_t topk = expert_ids.size(1);
  return scatter_compact_prefill(input,
                                 expert_ids,
                                 consumed.counts,
                                 consumed.links.view({rows, topk}),
                                 consumed.max_count,
                                 first_expert,
                                 local_experts,
                                 cap_align,
                                 current_musa_stream(input.device()));
}

std::pair<torch::Tensor, torch::Tensor> deepseek_v41_fp4_swiglu_quant_masked(
    const torch::Tensor& gate_up,
    const torch::Tensor& counts,
    double limit,
    bool blk8_interleaved) {
  CHECK(gate_up.defined() && counts.defined());
  CHECK_EQ(gate_up.dim(), 3);
  CHECK_EQ(counts.dim(), 1);
  CHECK_EQ(gate_up.scalar_type(), torch::kBFloat16);
  CHECK_EQ(counts.scalar_type(), torch::kInt32);
  CHECK(gate_up.is_contiguous() && counts.is_contiguous());
  const int64_t experts = gate_up.size(0);
  const int64_t cap = gate_up.size(1);
  CHECK_EQ(gate_up.size(2) % 16, 0);
  const int64_t intermediate = gate_up.size(2) / 2;
  CHECK_EQ(counts.size(0), experts);

  torch::DeviceGuard guard(gate_up.device());
  const musaStream_t stream = current_musa_stream(gate_up.device());
  torch::Tensor out = fp4_ws_tensor(
      gate_up.device(), stream, 4, {experts, cap, intermediate},
      torch::kFloat8_e4m3fn, false);
  torch::Tensor scales = fp4_ws_tensor(
      gate_up.device(), stream, 5, {experts, cap, 1}, torch::kFloat32, true);
  if (experts > 0 && cap > 0) {
    static const bool use_v0522 =
        util::get_bool_env("XLLM_DSV41_FP4_V0522_OPT", /*defaultValue=*/true);
    if (use_v0522 && intermediate == 2304) {
      const int64_t workers = std::min<int64_t>(cap, cap <= 32 ? 4 : 16);
      if (blk8_interleaved) {
        fp4_swiglu_quant_v0522_masked_persistent_kernel<true><<<
            dim3(static_cast<uint32_t>(experts), static_cast<uint32_t>(workers)),
            288, 0, stream>>>(
            gate_up.data_ptr<c10::BFloat16>(),
            counts.data_ptr<int32_t>(),
            out.data_ptr<c10::Float8_e4m3fn>(),
            scales.data_ptr<float>(),
            static_cast<int32_t>(cap),
            static_cast<float>(limit));
      } else {
        fp4_swiglu_quant_v0522_masked_persistent_kernel<false><<<
            dim3(static_cast<uint32_t>(experts), static_cast<uint32_t>(workers)),
            288, 0, stream>>>(
            gate_up.data_ptr<c10::BFloat16>(),
            counts.data_ptr<int32_t>(),
            out.data_ptr<c10::Float8_e4m3fn>(),
            scales.data_ptr<float>(),
            static_cast<int32_t>(cap),
            static_cast<float>(limit));
      }
      check_musa_kernel_launch(
          "V4.1 FP4 v0522 288t persistent masked SwiGLU quant");
      LOG_FIRST_N(INFO, 4)
          << "V41_FP4_V0522_PERSISTENT_SWIGLU_ACTIVE E=" << experts
          << " cap=" << cap << " workers=" << workers
          << " blk8=" << blk8_interleaved;
    } else {
      if (blk8_interleaved) {
        fp4_swiglu_quant_masked_kernel<true><<<
            dim3(static_cast<uint32_t>(cap), static_cast<uint32_t>(experts)),
            256, 0, stream>>>(
            gate_up.data_ptr<c10::BFloat16>(),
            counts.data_ptr<int32_t>(),
            out.data_ptr<c10::Float8_e4m3fn>(),
            scales.data_ptr<float>(),
            static_cast<int32_t>(intermediate),
            static_cast<int32_t>(cap),
            static_cast<float>(limit));
      } else {
        fp4_swiglu_quant_masked_kernel<false><<<
            dim3(static_cast<uint32_t>(cap), static_cast<uint32_t>(experts)),
            256, 0, stream>>>(
            gate_up.data_ptr<c10::BFloat16>(),
            counts.data_ptr<int32_t>(),
            out.data_ptr<c10::Float8_e4m3fn>(),
            scales.data_ptr<float>(),
            static_cast<int32_t>(intermediate),
            static_cast<int32_t>(cap),
            static_cast<float>(limit));
      }
      check_musa_kernel_launch("V4.1 FP4 masked SwiGLU per-token quant");
    }
  }
  return {out, scales};
}

std::pair<torch::Tensor, torch::Tensor> deepseek_v41_fp4_quant_dispatched(
    const torch::Tensor& input,
    const torch::Tensor& counts) {
  CHECK(input.defined() && counts.defined());
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(counts.dim(), 1);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(counts.scalar_type(), torch::kInt32);
  CHECK(input.is_contiguous() && counts.is_contiguous());
  const int64_t experts = input.size(0);
  const int64_t cap = input.size(1);
  const int64_t hidden = input.size(2);
  CHECK_EQ(hidden % 8, 0);
  CHECK_EQ(counts.size(0), experts);

  torch::DeviceGuard guard(input.device());
  auto fp8 = input.options().dtype(torch::kFloat8_e4m3fn);
  auto f32 = input.options().dtype(torch::kFloat32);
  torch::Tensor out = torch::empty({experts, cap, hidden}, fp8);
  torch::Tensor scales = torch::zeros({experts, cap, 1}, f32);
  if (experts > 0 && cap > 0) {
    fp4_quant_dispatched_kernel<<<
        dim3(static_cast<uint32_t>(cap), static_cast<uint32_t>(experts)),
        256, 0, current_musa_stream(input.device())>>>(
        input.data_ptr<c10::BFloat16>(),
        counts.data_ptr<int32_t>(),
        out.data_ptr<c10::Float8_e4m3fn>(),
        scales.data_ptr<float>(),
        static_cast<int32_t>(hidden),
        static_cast<int32_t>(cap));
    check_musa_kernel_launch("V4.1 FP4 quant dispatched");
  }
  return {out, scales};
}

namespace {

torch::Tensor deepseek_v41_fp4_prefill_ragged_experts_impl(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    DeepseekV41Fp4PrefillPlan* plan,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_res,
    const torch::Tensor& gate_epi,
    const torch::Tensor& down,
    const torch::Tensor& down_res,
    const torch::Tensor& down_epi,
    int64_t first_expert,
    double limit,
    const std::string& mate_dir,
    bool output_bf16,
    bool blk8_interleaved) {
  CHECK(input.defined() && ids.defined() && weights.defined());
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(ids.dim(), 2);
  CHECK_EQ(weights.dim(), 2);
  const bool is_packed = (input.scalar_type() == torch::kUInt8);
  CHECK(is_packed || input.scalar_type() == torch::kBFloat16);
  CHECK_EQ(ids.scalar_type(), torch::kInt64);
  CHECK_EQ(weights.scalar_type(), torch::kFloat32);
  CHECK_EQ(ids.size(0), input.size(0));
  CHECK_EQ(weights.sizes(), ids.sizes());
  CHECK_EQ(ids.device(), input.device());
  CHECK_EQ(weights.device(), input.device());
  CHECK_GE(first_expert, 0);
  CHECK(is_packed ? is_valid_fp4_packed_u8_2d(input) : input.is_contiguous());
  CHECK(ids.is_contiguous() && weights.is_contiguous());

  const int64_t rows = input.size(0);
  const int64_t width = is_packed ? (input.size(1) - 16) : input.size(1);
  const int64_t topk = ids.size(1);
  const int64_t e = gate_up.size(0);
  const int64_t inner = gate_up.size(1) / 2;
  CHECK_GT(width, 0);
  CHECK_EQ(width % 16, 0);
  CHECK_EQ(inner % 8, 0);
  CHECK_LE(topk, 32);

  torch::DeviceGuard guard(input.device());
  const musaStream_t stream = current_musa_stream(input.device());
  auto f32 = input.options().dtype(torch::kFloat32);
  auto i32 = input.options().dtype(torch::kInt32);

  if (rows == 0) {
    if (plan != nullptr) {
      (void)consume_prefill_plan(*plan, ids, first_expert, e);
    }
    return torch::empty(
        {rows, width},
        output_bf16 ? input.options().dtype(torch::kBFloat16) : f32);
  }

  constexpr int64_t kAlignment = 256;
  const bool fast = deepseek_v41_fp4_prefill_fast_enabled();
  torch::Tensor links;
  torch::Tensor offsets;
  int32_t total;
  if (plan != nullptr) {
    auto consumed = consume_prefill_plan(*plan, ids, first_expert, e);
    links = std::move(consumed.links);
    offsets = std::move(consumed.offsets);
    total = consumed.total_padded;
  } else if (fast) {
    DeepseekV41Fp4PrefillPlan local_plan =
        deepseek_v41_fp4_prefill_plan(ids, first_expert, e);
    auto consumed = consume_prefill_plan(local_plan, ids, first_expert, e);
    links = std::move(consumed.links);
    offsets = std::move(consumed.offsets);
    total = consumed.total_padded;
  } else {
    const int64_t num_routes = rows * topk;
    torch::Tensor counts = torch::zeros({e}, i32);
    links = torch::empty({num_routes}, i32);
    count_prefill_routes(ids, counts, links, first_expert, stream);

    offsets = torch::empty({e + 1}, i32);
    fp4_prefix_sum_aligned_kernel<<<1, 1, 0, stream>>>(
        counts.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        nullptr,
        static_cast<int32_t>(e),
        static_cast<int32_t>(kAlignment));
    check_musa_kernel_launch("V4.1 FP4 ragged prefix sum");

    total = pinned_read_i32(
        input.device(), offsets.data_ptr<int32_t>() + e, stream);
  }
  CHECK_GE(total, 0);
  CHECK_EQ(total % kAlignment, 0);
  if (total == 0) {
    return torch::zeros(
        {rows, width},
        output_bf16 ? input.options().dtype(torch::kBFloat16) : f32);
  }

  torch::Tensor labels;
  if (fast) {
    labels = torch::empty({total}, i32);
    CHECK_EQ(musaMemsetAsync(
                 labels.data_ptr(), 0xff, total * sizeof(int32_t), stream),
             musaSuccess);
  } else {
    labels = torch::full({total}, -1, i32);
  }
  torch::Tensor q_rag = fp4_ws_tensor(
      input.device(), stream, 2, {total, width}, torch::kFloat8_e4m3fn, false);
  torch::Tensor sa_rag =
      fp4_ws_tensor(input.device(), stream, 3, {total, 1}, torch::kFloat32, true);
  if (is_packed) {
    fp4_ragged_scatter_packed_u8_kernel<<<static_cast<uint32_t>(rows), 256, 0,
                                          stream>>>(
        input.data_ptr<uint8_t>(),
        input.stride(0),
        ids.data_ptr<int64_t>(),
        offsets.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        q_rag.data_ptr<c10::Float8_e4m3fn>(),
        sa_rag.data_ptr<float>(),
        static_cast<int32_t>(width),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(e));
    check_musa_kernel_launch("V4.1 FP4 ragged scatter (packed)");
  } else {
    auto [q_tok, sa_tok] = deepseek_v41_fp4_per_token_quant_fp8(input);
    fp4_ragged_scatter_tokens_kernel<<<static_cast<uint32_t>(rows), 256, 0,
                                       stream>>>(
        q_tok.data_ptr<c10::Float8_e4m3fn>(),
        sa_tok.data_ptr<float>(),
        ids.data_ptr<int64_t>(),
        offsets.data_ptr<int32_t>(),
        links.data_ptr<int32_t>(),
        labels.data_ptr<int32_t>(),
        q_rag.data_ptr<c10::Float8_e4m3fn>(),
        sa_rag.data_ptr<float>(),
        static_cast<int32_t>(width),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(first_expert),
        static_cast<int32_t>(e));
    check_musa_kernel_launch("V4.1 FP4 ragged scatter");
  }

  torch::Tensor up = deepseek_v41_fp4_ragged_gemm(
      q_rag, sa_rag, gate_up, gate_res, gate_epi, labels, mate_dir);
  q_rag = torch::Tensor();
  sa_rag = torch::Tensor();

  torch::Tensor act_fp8 = fp4_ws_tensor(
      input.device(), stream, 4, {total, inner}, torch::kFloat8_e4m3fn, false);
  torch::Tensor act_sa =
      fp4_ws_tensor(input.device(), stream, 5, {total, 1}, torch::kFloat32, true);
  static const bool use_v0522_rag =
      util::get_bool_env("XLLM_DSV41_FP4_V0522_OPT", /*defaultValue=*/true);
  const bool used_so =
      !blk8_interleaved &&
      deepseek_v41_fp4_try_routed_swiglu_so(up, act_fp8, act_sa, limit);
  if (!used_so) {
    if (use_v0522_rag && inner == 2304) {
      if (blk8_interleaved) {
        fp4_swiglu_quant_v0522_ragged_kernel<true><<<
            static_cast<uint32_t>(total), 288, 0, stream>>>(
            up.data_ptr<c10::BFloat16>(),
            labels.data_ptr<int32_t>(),
            act_fp8.data_ptr<c10::Float8_e4m3fn>(),
            act_sa.data_ptr<float>(),
            static_cast<float>(limit));
      } else {
        fp4_swiglu_quant_v0522_ragged_kernel<false><<<
            static_cast<uint32_t>(total), 288, 0, stream>>>(
            up.data_ptr<c10::BFloat16>(),
            labels.data_ptr<int32_t>(),
            act_fp8.data_ptr<c10::Float8_e4m3fn>(),
            act_sa.data_ptr<float>(),
            static_cast<float>(limit));
      }
      check_musa_kernel_launch("V4.1 FP4 v0522 288t ragged SwiGLU quant");
      LOG_FIRST_N(INFO, 4)
          << "V41_FP4_V0522_RAGGED_SWIGLU_ACTIVE rows=" << total
          << " blk8=" << blk8_interleaved;
    } else {
      if (blk8_interleaved) {
        fp4_swiglu_quant_ragged_kernel<true><<<
            static_cast<uint32_t>(total), 256, 0, stream>>>(
            up.data_ptr<c10::BFloat16>(),
            labels.data_ptr<int32_t>(),
            act_fp8.data_ptr<c10::Float8_e4m3fn>(),
            act_sa.data_ptr<float>(),
            static_cast<int32_t>(inner),
            static_cast<float>(limit));
      } else {
        fp4_swiglu_quant_ragged_kernel<false><<<
            static_cast<uint32_t>(total), 256, 0, stream>>>(
            up.data_ptr<c10::BFloat16>(),
            labels.data_ptr<int32_t>(),
            act_fp8.data_ptr<c10::Float8_e4m3fn>(),
            act_sa.data_ptr<float>(),
            static_cast<int32_t>(inner),
            static_cast<float>(limit));
      }
      check_musa_kernel_launch("V4.1 FP4 ragged SwiGLU per-token quant");
    }
  }
  up = torch::Tensor();

  torch::Tensor projected = deepseek_v41_fp4_ragged_gemm(
      act_fp8, act_sa, down, down_res, down_epi, labels, mate_dir);
  act_fp8 = torch::Tensor();
  act_sa = torch::Tensor();

  torch::Tensor output =
      torch::empty({rows, width},
                   output_bf16 ? input.options().dtype(torch::kBFloat16) : f32);
  if (fast && output_bf16 && (width & 7) == 0 && topk <= 8) {
    const uint32_t blocks = static_cast<uint32_t>(rows);
    fp4_ragged_combine_tokens_fast_bf16_kernel<<<blocks, 256, 0, stream>>>(
        projected.data_ptr<c10::BFloat16>(),
        links.data_ptr<int32_t>(),
        weights.data_ptr<float>(),
        output.data_ptr<c10::BFloat16>(),
        static_cast<int32_t>(width),
        static_cast<int32_t>(topk));
  } else if (output_bf16) {
    fp4_ragged_combine_tokens_kernel<c10::BFloat16>
        <<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
            projected.data_ptr<c10::BFloat16>(),
            links.data_ptr<int32_t>(),
            weights.data_ptr<float>(),
            output.data_ptr<c10::BFloat16>(),
            static_cast<int32_t>(width),
            static_cast<int32_t>(topk));
  } else {
    fp4_ragged_combine_tokens_kernel<float>
        <<<static_cast<uint32_t>(rows), 256, 0, stream>>>(
            projected.data_ptr<c10::BFloat16>(),
            links.data_ptr<int32_t>(),
            weights.data_ptr<float>(),
            output.data_ptr<float>(),
            static_cast<int32_t>(width),
            static_cast<int32_t>(topk));
  }
  check_musa_kernel_launch("V4.1 FP4 ragged combine");
  LOG_FIRST_N(INFO, 4) << "V41_PREFILL_RAGGED_FP4_MATE input=" << rows
                       << " local_experts=" << e << " padded_rows=" << total
                       << " inner=" << inner << " packed_fp8=" << is_packed
                       << " blk8=" << blk8_interleaved;
  return output;
}

}  // namespace

torch::Tensor deepseek_v41_fp4_prefill_ragged_experts(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_res,
    const torch::Tensor& gate_epi,
    const torch::Tensor& down,
    const torch::Tensor& down_res,
    const torch::Tensor& down_epi,
    int64_t first_expert,
    double limit,
    const std::string& mate_dir,
    bool output_bf16,
    bool blk8_interleaved) {
  return deepseek_v41_fp4_prefill_ragged_experts_impl(input,
                                                      ids,
                                                      weights,
                                                      /*plan=*/nullptr,
                                                      gate_up,
                                                      gate_res,
                                                      gate_epi,
                                                      down,
                                                      down_res,
                                                      down_epi,
                                                      first_expert,
                                                      limit,
                                                      mate_dir,
                                                      output_bf16,
                                                      blk8_interleaved);
}

torch::Tensor deepseek_v41_fp4_prefill_ragged_experts_from_plan(
    const torch::Tensor& input,
    const torch::Tensor& ids,
    const torch::Tensor& weights,
    DeepseekV41Fp4PrefillPlan& plan,
    const torch::Tensor& gate_up,
    const torch::Tensor& gate_res,
    const torch::Tensor& gate_epi,
    const torch::Tensor& down,
    const torch::Tensor& down_res,
    const torch::Tensor& down_epi,
    int64_t first_expert,
    double limit,
    const std::string& mate_dir,
    bool output_bf16,
    bool blk8_interleaved) {
  return deepseek_v41_fp4_prefill_ragged_experts_impl(input,
                                                      ids,
                                                      weights,
                                                      &plan,
                                                      gate_up,
                                                      gate_res,
                                                      gate_epi,
                                                      down,
                                                      down_res,
                                                      down_epi,
                                                      first_expert,
                                                      limit,
                                                      mate_dir,
                                                      output_bf16,
                                                      blk8_interleaved);
}

}  // namespace xllm::kernel::musa

