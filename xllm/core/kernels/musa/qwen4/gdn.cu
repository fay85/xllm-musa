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
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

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

// Fused 128-bit float4 verify checkpoint publish + in-place sigmoid-gated
// RMSNorm (h=128). Runs copy CTAs and norm CTAs in a single launch.
__global__ void __launch_bounds__(kThreads)
    gdn_publish_verify_and_sigmoid_norm_kernel(
        const float* __restrict__ intermediate,
        float* __restrict__ state,
        const int32_t* __restrict__ write_idx,
        Bf16* __restrict__ output,
        const Bf16* __restrict__ z,
        const Bf16* __restrict__ weight,
        int32_t requests,
        int32_t width,
        int32_t num_slots,
        int64_t state_vecs,
        int32_t heads,
        int64_t z_row_stride,
        int32_t copy_blocks,
        float eps) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (bid < copy_blocks) {
    const int64_t per_req = static_cast<int64_t>(width) * state_vecs;
    const int64_t total_vecs = static_cast<int64_t>(requests) * per_req;
    const int64_t stride = static_cast<int64_t>(copy_blocks) * kThreads;
    const float4* src_all = reinterpret_cast<const float4*>(intermediate);
    float4* dst_all = reinterpret_cast<float4*>(state);
    if (requests == 1) {
      const int32_t slot = write_idx[0];
      if (slot <= 0 || slot >= num_slots) {
        return;
      }
      const int64_t dst_base = static_cast<int64_t>(slot) * per_req;
      for (int64_t idx = static_cast<int64_t>(bid) * kThreads + tid;
           idx < total_vecs;
           idx += stride) {
        dst_all[dst_base + idx] = src_all[idx];
      }
    } else {
      for (int64_t idx = static_cast<int64_t>(bid) * kThreads + tid;
           idx < total_vecs;
           idx += stride) {
        const int32_t req = static_cast<int32_t>(idx / per_req);
        const int32_t slot = write_idx[req];
        if (slot > 0 && slot < num_slots) {
          const int64_t rem = idx - static_cast<int64_t>(req) * per_req;
          dst_all[static_cast<int64_t>(slot) * per_req + rem] = src_all[idx];
        }
      }
    }
    return;
  }

  const int32_t norm_bid = bid - copy_blocks;
  const int32_t warp = tid / kWarpThreads;
  const int32_t lane = tid % kWarpThreads;
  const int32_t global_head = norm_bid * kWarps + warp;
  const int32_t total_heads = requests * width * heads;
  if (global_head >= total_heads) {
    return;
  }
  const int32_t row = global_head / heads;
  const int32_t head = global_head % heads;
  const int32_t col = lane * 4;

  Bf16* o_ptr = output + static_cast<int64_t>(global_head) * 128 + col;
  const Bf16* z_ptr =
      z + static_cast<int64_t>(row) * z_row_stride + head * 128 + col;

  float ov[4];
  float zv[4];
  float wv[4];
  unpack_bf16x4(*reinterpret_cast<const uint2*>(o_ptr), ov);
  unpack_bf16x4(*reinterpret_cast<const uint2*>(z_ptr), zv);
  unpack_bf16x4(*reinterpret_cast<const uint2*>(weight + col), wv);

  float sq = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    sq = fmaf(ov[i], ov[i], sq);
  }
  sq = warp_reduce_sum(sq);
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  float yv[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    yv[i] = ov[i] * inv_rms * wv[i] * sigmoid_f32(zv[i]);
  }
  *reinterpret_cast<uint2*>(o_ptr) = pack_bf16x4(yv);
}

// Single-CTA update of all persistent GdnSpecVerifyMetadata tensors in one
// kernel launch (replaces ~20 Python GPU tensor ops + fills + copies per step).
__global__ void __launch_bounds__(kThreads)
    gdn_update_verify_metadata_kernel(const int32_t* __restrict__ src_read,
                                      const int32_t* __restrict__ src_write,
                                      const int32_t* __restrict__ src_accepted,
                                      int64_t requests,
                                      int64_t capacity,
                                      int32_t width,
                                      int32_t* __restrict__ out_read,
                                      int32_t* __restrict__ out_write,
                                      bool* __restrict__ out_has_init,
                                      int32_t* __restrict__ out_ckpt_read,
                                      int64_t* __restrict__ out_conv_i64,
                                      int64_t* __restrict__ out_conv_acc_i64,
                                      int32_t* __restrict__ out_conv_i32,
                                      int32_t* __restrict__ out_ckpt_write) {
  const int64_t request =
      static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  if (request >= capacity) {
    return;
  }
  const bool valid = request < requests;
  const int32_t read = valid ? src_read[request] : 0;
  const int32_t write = valid ? src_write[request] : 0;
  const int32_t raw_accepted = valid ? src_accepted[request] : 1;
  const int32_t accepted =
      raw_accepted < 1 ? 1 : (raw_accepted > width ? width : raw_accepted);
  const int32_t checkpoint = read > 0 ? read * width + (accepted - 1) : 0;
  const int32_t conv_slot = write > 0 ? write : -1;
  if (out_read != nullptr) {
    out_read[request] = read;
  }
  out_write[request] = write;
  out_has_init[request] = read > 0;
  out_ckpt_read[request] = write > 0 ? checkpoint : -1;
  out_conv_i64[request] = conv_slot;
  out_conv_acc_i64[request] = accepted;
  if (out_conv_i32 != nullptr) {
    out_conv_i32[request] = conv_slot;
  }
  if (out_ckpt_write != nullptr) {
    const int64_t base = request * width;
    for (int32_t j = 0; j < width; ++j) {
      out_ckpt_write[base + j] = write > 0 ? (write * width + j) : -1;
    }
  }
}

__global__ void __launch_bounds__(kThreads)
    gdn_prepare_prefill_state_vec4_kernel(const float4* __restrict__ state,
                                          const int32_t* __restrict__ indices,
                                          const bool* __restrict__ has_initial,
                                          float4* __restrict__ initial,
                                          int32_t sequences,
                                          int32_t num_slots,
                                          int64_t state_vecs) {
  const int64_t total_vecs = static_cast<int64_t>(sequences) * state_vecs;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  const int64_t start =
      static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (sequences == 1) {
    const int32_t slot = indices[0];
    if (slot > 0 && slot < num_slots && has_initial[0]) {
      const float4* src = state + static_cast<int64_t>(slot) * state_vecs;
      for (int64_t idx = start; idx < total_vecs; idx += stride) {
        initial[idx] = src[idx];
      }
    } else {
      for (int64_t idx = start; idx < total_vecs; idx += stride) {
        initial[idx] = zero;
      }
    }
    return;
  }
  for (int64_t idx = start; idx < total_vecs; idx += stride) {
    const int32_t seq = static_cast<int32_t>(idx / state_vecs);
    const int64_t col = idx - static_cast<int64_t>(seq) * state_vecs;
    const int32_t slot = indices[seq];
    if (slot > 0 && slot < num_slots && has_initial[seq]) {
      initial[idx] = state[static_cast<int64_t>(slot) * state_vecs + col];
    } else {
      initial[idx] = zero;
    }
  }
}

__device__ __forceinline__ void zero_prefill_padding(
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ cu_seqlens,
    uint4* __restrict__ output,
    int32_t sequences,
    int64_t tokens,
    int64_t out_vecs_per_tok,
    int32_t copy_blocks) {
  const int64_t block = static_cast<int64_t>(blockIdx.x) - copy_blocks;
  const int64_t blocks = static_cast<int64_t>(gridDim.x) - copy_blocks;
  const int64_t start = block * kThreads + threadIdx.x;
  const int64_t stride = blocks * kThreads;
  for (int32_t seq = 0; seq < sequences; ++seq) {
    if (indices[seq] != 0) {
      continue;
    }
    const int64_t begin = cu_seqlens[seq];
    const int64_t end = cu_seqlens[seq + 1];
    // Clear a padding span only if it lies entirely within the output.
    if (begin < 0 || end <= begin || end > tokens) {
      continue;
    }
    const int64_t limit = end * out_vecs_per_tok;
    for (int64_t idx = begin * out_vecs_per_tok + start; idx < limit;
         idx += stride) {
      output[idx] = make_uint4(0, 0, 0, 0);
    }
  }
}

__global__ void __launch_bounds__(kThreads)
    gdn_finalize_prefill_state_vec4_kernel(
        const float4* __restrict__ final_state,
        float4* __restrict__ state,
        const int32_t* __restrict__ indices,
        const int32_t* __restrict__ cu_seqlens,
        uint4* __restrict__ output,
        int32_t sequences,
        int32_t num_slots,
        int64_t state_vecs,
        int64_t tokens,
        int64_t out_vecs_per_tok,
        int32_t copy_blocks) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (bid < copy_blocks) {
    const int64_t total_vecs = static_cast<int64_t>(sequences) * state_vecs;
    const int64_t stride = static_cast<int64_t>(copy_blocks) * kThreads;
    const int64_t start = static_cast<int64_t>(bid) * kThreads + tid;
    if (sequences == 1) {
      const int32_t slot = indices[0];
      if (slot <= 0 || slot >= num_slots) {
        return;
      }
      float4* dst = state + static_cast<int64_t>(slot) * state_vecs;
      for (int64_t idx = start; idx < total_vecs; idx += stride) {
        dst[idx] = final_state[idx];
      }
      return;
    }
    for (int64_t idx = start; idx < total_vecs; idx += stride) {
      const int32_t seq = static_cast<int32_t>(idx / state_vecs);
      const int32_t slot = indices[seq];
      if (slot > 0 && slot < num_slots) {
        const int64_t col = idx - static_cast<int64_t>(seq) * state_vecs;
        state[static_cast<int64_t>(slot) * state_vecs + col] = final_state[idx];
      }
    }
    return;
  }

  zero_prefill_padding(indices,
                       cu_seqlens,
                       output,
                       sequences,
                       tokens,
                       out_vecs_per_tok,
                       copy_blocks);
}

__global__ void __launch_bounds__(kThreads)
    gdn_prepare_prefill_state_fp16_vec4_kernel(
        const uint2* __restrict__ state,
        const int32_t* __restrict__ indices,
        const bool* __restrict__ has_initial,
        float4* __restrict__ initial,
        int32_t sequences,
        int32_t num_slots,
        int64_t state_vecs) {
  const int64_t total_vecs = static_cast<int64_t>(sequences) * state_vecs;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  const int64_t start =
      static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (sequences == 1) {
    const int32_t slot = indices[0];
    if (slot > 0 && slot < num_slots && has_initial[0]) {
      const uint2* src = state + static_cast<int64_t>(slot) * state_vecs;
      for (int64_t idx = start; idx < total_vecs; idx += stride) {
        const uint2 packed = src[idx];
        const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        initial[idx] = make_float4(f0.x, f0.y, f1.x, f1.y);
      }
    } else {
      for (int64_t idx = start; idx < total_vecs; idx += stride) {
        initial[idx] = zero;
      }
    }
    return;
  }
  for (int64_t idx = start; idx < total_vecs; idx += stride) {
    const int32_t seq = static_cast<int32_t>(idx / state_vecs);
    const int64_t col = idx - static_cast<int64_t>(seq) * state_vecs;
    const int32_t slot = indices[seq];
    if (slot > 0 && slot < num_slots && has_initial[seq]) {
      const uint2 packed = state[static_cast<int64_t>(slot) * state_vecs + col];
      const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
      const float2 f0 = __half22float2(h2[0]);
      const float2 f1 = __half22float2(h2[1]);
      initial[idx] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
      initial[idx] = zero;
    }
  }
}

__global__ void __launch_bounds__(kThreads)
    gdn_finalize_prefill_state_fp16_vec4_kernel(
        const float4* __restrict__ final_state,
        uint2* __restrict__ state,
        const int32_t* __restrict__ indices,
        const int32_t* __restrict__ cu_seqlens,
        uint4* __restrict__ output,
        int32_t sequences,
        int32_t num_slots,
        int64_t state_vecs,
        int64_t tokens,
        int64_t out_vecs_per_tok,
        int32_t copy_blocks) {
  const int32_t bid = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  if (bid < copy_blocks) {
    const int64_t total_vecs = static_cast<int64_t>(sequences) * state_vecs;
    const int64_t stride = static_cast<int64_t>(copy_blocks) * kThreads;
    const int64_t start = static_cast<int64_t>(bid) * kThreads + tid;
    if (sequences == 1) {
      const int32_t slot = indices[0];
      if (slot <= 0 || slot >= num_slots) {
        return;
      }
      uint2* dst = state + static_cast<int64_t>(slot) * state_vecs;
      for (int64_t idx = start; idx < total_vecs; idx += stride) {
        const float4 v = final_state[idx];
        uint2 packed;
        __half2* h2 = reinterpret_cast<__half2*>(&packed);
        h2[0] = __float22half2_rn(make_float2(v.x, v.y));
        h2[1] = __float22half2_rn(make_float2(v.z, v.w));
        dst[idx] = packed;
      }
      return;
    }
    for (int64_t idx = start; idx < total_vecs; idx += stride) {
      const int32_t seq = static_cast<int32_t>(idx / state_vecs);
      const int32_t slot = indices[seq];
      if (slot > 0 && slot < num_slots) {
        const int64_t col = idx - static_cast<int64_t>(seq) * state_vecs;
        const float4 v = final_state[idx];
        uint2 packed;
        __half2* h2 = reinterpret_cast<__half2*>(&packed);
        h2[0] = __float22half2_rn(make_float2(v.x, v.y));
        h2[1] = __float22half2_rn(make_float2(v.z, v.w));
        state[static_cast<int64_t>(slot) * state_vecs + col] = packed;
      }
    }
    return;
  }

  zero_prefill_padding(indices,
                       cu_seqlens,
                       output,
                       sequences,
                       tokens,
                       out_vecs_per_tok,
                       copy_blocks);
}

__global__ void __launch_bounds__(kThreads)
    gdn_prepare_prefill_gates_h32_kernel(const Bf16* __restrict__ a,
                                         const Bf16* __restrict__ b,
                                         const float* __restrict__ dt_bias,
                                         const float* __restrict__ a_log,
                                         float* __restrict__ g,
                                         float* __restrict__ beta,
                                         int64_t tokens,
                                         int64_t a_stride,
                                         int64_t b_stride) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const float bias = dt_bias[lane];
  const float neg_exp_a = -__expf(a_log[lane]);
  const int64_t row_stride = static_cast<int64_t>(gridDim.x) * kWarps;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
       row < tokens;
       row += row_stride) {
    const float av = __bfloat162float(a[row * a_stride + lane]);
    const float bv = __bfloat162float(b[row * b_stride + lane]);
    const float val = av + bias;
    const float softplus = (val > 20.0f) ? val : logf(1.0f + __expf(val));
    const int64_t out_idx = row * 32 + lane;
    g[out_idx] = neg_exp_a * softplus;
    const float sig = 1.0f / (1.0f + expf(-bv));
    beta[out_idx] = __bfloat162float(__float2bfloat16_rn(sig));
  }
}

__global__ void __launch_bounds__(kThreads)
    gdn_prepare_prefill_gates_generic_kernel(const Bf16* __restrict__ a,
                                             const Bf16* __restrict__ b,
                                             const float* __restrict__ dt_bias,
                                             const float* __restrict__ a_log,
                                             float* __restrict__ g,
                                             float* __restrict__ beta,
                                             int64_t tokens,
                                             int32_t heads,
                                             int64_t a_stride,
                                             int64_t b_stride) {
  const int64_t total = tokens * heads;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kThreads;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
       idx < total;
       idx += stride) {
    const int64_t row = idx / heads;
    const int32_t head = static_cast<int32_t>(idx - row * heads);
    const float av = __bfloat162float(a[row * a_stride + head]);
    const float bv = __bfloat162float(b[row * b_stride + head]);
    const float val = av + dt_bias[head];
    const float softplus = (val > 20.0f) ? val : logf(1.0f + __expf(val));
    g[idx] = -__expf(a_log[head]) * softplus;
    const float sig = 1.0f / (1.0f + expf(-bv));
    beta[idx] = __bfloat162float(__float2bfloat16_rn(sig));
  }
}

template <typename BtT, typename SlotT, typename KvT>
__global__ void __launch_bounds__(kThreads)
    qwen4_update_paged_decode_metadata_kernel(
        const BtT* __restrict__ src_bt,
        const SlotT* __restrict__ src_slot,
        const KvT* __restrict__ src_kv,
        int32_t* __restrict__ dst_bt,
        int32_t* __restrict__ dst_slot,
        int32_t* __restrict__ dst_kv,
        int32_t active_reqs,
        int32_t cap_reqs,
        int32_t src_bt_cols,
        int32_t dst_bt_cols,
        int32_t active_tokens,
        int32_t cap_tokens,
        int32_t query_width) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  // 1. Copy active block_table cells (no division) and zero active tail prefix.
  for (int32_t r = 0; r < active_reqs; ++r) {
    const BtT* src_row = src_bt + static_cast<int64_t>(r) * src_bt_cols;
    int32_t* dst_row = dst_bt + static_cast<int64_t>(r) * dst_bt_cols;
    for (int32_t c = tid; c < src_bt_cols; c += kThreads) {
      dst_row[c] = static_cast<int32_t>(src_row[c]);
    }
  }
  if (active_reqs < cap_reqs) {
    // Inactive rows have kv_seq_lens = query_width, so only leading blocks can
    // be read; zeroing up to max(src_bt_cols, 4) keeps 1-CTA latency <3 us even
    // for 1M-context tables.
    int32_t zero_cols = src_bt_cols > 4 ? src_bt_cols : 4;
    if (zero_cols > dst_bt_cols) {
      zero_cols = dst_bt_cols;
    }
    for (int32_t r = active_reqs; r < cap_reqs; ++r) {
      int32_t* dst_row = dst_bt + static_cast<int64_t>(r) * dst_bt_cols;
      for (int32_t c = tid; c < zero_cols; c += kThreads) {
        dst_row[c] = 0;
      }
    }
  }
  // 2. Copy slot_mapping and fill tail with -1.
  for (int32_t i = tid; i < cap_tokens; i += kThreads) {
    dst_slot[i] = (i < active_tokens) ? static_cast<int32_t>(src_slot[i]) : -1;
  }
  // 3. Copy kv_seq_lens and fill tail with query_width.
  for (int32_t i = tid; i < cap_reqs; i += kThreads) {
    dst_kv[i] =
        (i < active_reqs) ? static_cast<int32_t>(src_kv[i]) : query_width;
  }
}

template <typename RowIdxT>
__global__ void __launch_bounds__(kThreads)
    qwen4_update_mtp_draft_step_lengths_kernel(
        const int32_t* __restrict__ kv_seq_lens,
        const RowIdxT* __restrict__ selected_rows,
        int32_t* __restrict__ dst_step_lengths,
        int32_t active_rows,
        int32_t capacity,
        int32_t num_later_steps,
        int32_t kv_cap) {
  const int32_t total = num_later_steps * capacity;
  for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < total;
       idx += kThreads) {
    const int32_t step_idx = idx / capacity;
    const int32_t row = idx - step_idx * capacity;
    int32_t val = 1;
    if (row < active_rows) {
      const int64_t sel = static_cast<int64_t>(selected_rows[row]);
      if (sel >= 0 && sel < kv_cap) {
        val = kv_seq_lens[sel] + (step_idx + 1);
      }
    }
    dst_step_lengths[idx] = val;
  }
}

__global__ void __launch_bounds__(kThreads)
    gdn_publish_verify_checkpoints_vec4_kernel(
        const uint4* __restrict__ intermediate,
        uint4* __restrict__ state,
        const int32_t* __restrict__ write_indices,
        int32_t num_slots,
        int32_t width,
        int64_t state_vecs) {
  const int32_t req = static_cast<int32_t>(blockIdx.z);
  const int32_t slot = write_indices[req];
  if (slot <= 0 || slot >= num_slots) {
    return;
  }
  const int32_t step = static_cast<int32_t>(blockIdx.y);
  const int64_t vec_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vec_idx >= state_vecs) {
    return;
  }
  const int64_t src_base =
      (static_cast<int64_t>(req) * width + step) * state_vecs;
  const int64_t dst_base =
      (static_cast<int64_t>(slot) * width + step) * state_vecs;
  state[dst_base + vec_idx] = intermediate[src_base + vec_idx];
}

template <typename DtBiasT>
__device__ __forceinline__ float load_dt_bias_f32(const DtBiasT* ptr,
                                                  int32_t idx);

template <>
__device__ __forceinline__ float load_dt_bias_f32<float>(const float* ptr,
                                                         int32_t idx) {
  return ptr[idx];
}

template <>
__device__ __forceinline__ float load_dt_bias_f32<Bf16>(const Bf16* ptr,
                                                        int32_t idx) {
  return __bfloat162float(ptr[idx]);
}

// Fused GDN speculative-verify recurrence (VK layout: [slots, vh, 128, 128]).
// 1 warp per v_row, 4 consecutive K elements per lane in float4 registers,
// zero __syncthreads() inside the t=0..kWidth-1 recurrence loop.
// When kDirectWrite is true, checkpoints are written directly
// into state[write_idx * kWidth + t], avoiding the intermediate buffer copy.
template <int32_t kWidth, bool kDirectWrite, typename DtBiasT>
__global__ void __launch_bounds__(256)
    qwen4_gdn_spec_verify_kernel(const Bf16* __restrict__ mixed_qkv,
                                 const Bf16* __restrict__ a_in,
                                 const Bf16* __restrict__ b_in,
                                 const float* __restrict__ a_log,
                                 const DtBiasT* __restrict__ dt_bias,
                                 float* __restrict__ state,
                                 const int32_t* __restrict__ ckpt_read_idx,
                                 const int32_t* __restrict__ write_idx,
                                 float* __restrict__ intermediate,
                                 Bf16* __restrict__ output,
                                 int32_t num_k_heads,
                                 int32_t num_v_heads,
                                 int32_t num_slots,
                                 int64_t a_tok_stride,
                                 int64_t b_tok_stride,
                                 float scale) {
  constexpr int32_t kDim = 128;
  constexpr int32_t kTileV = 8;
  constexpr int32_t kVBlocks = kDim / kTileV;  // 16

  const int32_t req = static_cast<int32_t>(blockIdx.y);
  const int32_t read_slot = ckpt_read_idx[req];
  const int32_t vh_blk = static_cast<int32_t>(blockIdx.x);
  const int32_t vh = vh_blk / kVBlocks;
  const int32_t v_tile = (vh_blk % kVBlocks) * kTileV;
  const int32_t kh = vh / (num_v_heads / num_k_heads);

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;  // 0..7
  const int32_t lane = tid & 31;  // 0..31 -> k = lane*4 .. lane*4+3
  const int32_t v_row = v_tile + warp;

  bool valid = read_slot >= 0 && read_slot < num_slots;
  if constexpr (kDirectWrite) {
    if (gridDim.y > 1) {
      const int32_t owner = write_idx[req];
      valid = valid && owner > 0 && owner < num_slots / kWidth &&
              read_slot / kWidth == owner;
    }
  }
  if (!valid) {
    if (lane == 0) {
      const Bf16 zero_b = __float2bfloat16_rn(0.0f);
#pragma unroll
      for (int32_t t = 0; t < kWidth; ++t) {
        output[((static_cast<int64_t>(req) * kWidth + t) * num_v_heads + vh) *
                   kDim +
               v_row] = zero_b;
      }
    }
    return;
  }

  __shared__ float s_q[kWidth][kDim];
  __shared__ float s_k[kWidth][kDim];
  __shared__ float s_decay[kWidth];
  __shared__ float s_beta[kWidth];

  const int32_t conv_dim = (2 * num_k_heads + num_v_heads) * kDim;
  const int32_t q_off = kh * kDim;
  const int32_t k_off = (num_k_heads + kh) * kDim;
  const int32_t v_off = (2 * num_k_heads + vh) * kDim;

  if (warp < kWidth) {
    const int32_t t = warp;
    const int64_t tok = static_cast<int64_t>(req) * kWidth + t;
    const Bf16* tok_ptr = mixed_qkv + tok * conv_dim;
    float qf[4];
    float kf[4];
    unpack_bf16x4(*reinterpret_cast<const uint2*>(tok_ptr + q_off + lane * 4),
                  qf);
    unpack_bf16x4(*reinterpret_cast<const uint2*>(tok_ptr + k_off + lane * 4),
                  kf);
    float qsq = qf[0] * qf[0] + qf[1] * qf[1] + qf[2] * qf[2] + qf[3] * qf[3];
    float ksq = kf[0] * kf[0] + kf[1] * kf[1] + kf[2] * kf[2] + kf[3] * kf[3];
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      qsq += __shfl_xor_sync(0xffffffffu, qsq, off, 32);
      ksq += __shfl_xor_sync(0xffffffffu, ksq, off, 32);
    }
    const float q_inv = rsqrtf(qsq + 1e-6f) * scale;
    const float k_inv = rsqrtf(ksq + 1e-6f);
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      s_q[t][lane * 4 + i] = qf[i] * q_inv;
      s_k[t][lane * 4 + i] = kf[i] * k_inv;
    }
  }
  if (warp == kWidth && lane < kWidth) {
    const int64_t token = static_cast<int64_t>(req) * kWidth + lane;
    const float av = __bfloat162float(a_in[token * a_tok_stride + vh]) +
                     load_dt_bias_f32(dt_bias, vh);
    const float softplus = av > 20.0f ? av : log1pf(expf(av));
    s_decay[lane] = expf(-expf(a_log[vh]) * softplus);
    const float bv = __bfloat162float(b_in[token * b_tok_stride + vh]);
    s_beta[lane] = 1.0f / (1.0f + expf(-bv));
  }

  const int64_t head_stride = static_cast<int64_t>(kDim) * kDim;
  const int64_t slot_stride = static_cast<int64_t>(num_v_heads) * head_stride;
  const int64_t row_off = static_cast<int64_t>(vh) * head_stride +
                          static_cast<int64_t>(v_row) * kDim + lane * 4;
  float4 s_vec = *reinterpret_cast<const float4*>(
      state + static_cast<int64_t>(read_slot) * slot_stride + row_off);

  __syncthreads();

  int32_t w_base = 0;
  bool do_write = false;
  if constexpr (kDirectWrite) {
    w_base = write_idx[req];
    do_write =
        (w_base > 0 &&
         static_cast<int64_t>(w_base) * kWidth + (kWidth - 1) < num_slots);
  }

#pragma unroll
  for (int32_t t = 0; t < kWidth; ++t) {
    const float decay = s_decay[t];
    const float beta = s_beta[t];
    const float4 kf = *reinterpret_cast<const float4*>(&s_k[t][lane * 4]);
    const float4 qf = *reinterpret_cast<const float4*>(&s_q[t][lane * 4]);

    s_vec.x *= decay;
    s_vec.y *= decay;
    s_vec.z *= decay;
    s_vec.w *= decay;
    float kv = fmaf(s_vec.x,
                    kf.x,
                    fmaf(s_vec.y, kf.y, fmaf(s_vec.z, kf.z, s_vec.w * kf.w)));
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      kv += __shfl_xor_sync(0xffffffffu, kv, off, 32);
    }

    const int64_t tok = static_cast<int64_t>(req) * kWidth + t;
    const float v_val =
        __bfloat162float(mixed_qkv[tok * conv_dim + v_off + v_row]);
    const float delta = (v_val - kv) * beta;

    s_vec.x = fmaf(kf.x, delta, s_vec.x);
    s_vec.y = fmaf(kf.y, delta, s_vec.y);
    s_vec.z = fmaf(kf.z, delta, s_vec.z);
    s_vec.w = fmaf(kf.w, delta, s_vec.w);

    if constexpr (kDirectWrite) {
      if (do_write) {
        const int64_t w_slot = static_cast<int64_t>(w_base) * kWidth + t;
        *reinterpret_cast<float4*>(state + w_slot * slot_stride + row_off) =
            s_vec;
      }
    } else {
      *reinterpret_cast<float4*>(intermediate + tok * slot_stride + row_off) =
          s_vec;
    }

    float ov = fmaf(s_vec.x,
                    qf.x,
                    fmaf(s_vec.y, qf.y, fmaf(s_vec.z, qf.z, s_vec.w * qf.w)));
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      ov += __shfl_xor_sync(0xffffffffu, ov, off, 32);
    }
    if (lane == 0) {
      output[(tok * num_v_heads + vh) * kDim + v_row] = __float2bfloat16_rn(ov);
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

torch::Tensor qwen4_gdn_publish_verify_and_sigmoid_norm(
    const torch::Tensor& intermediate,
    torch::Tensor& state,
    const torch::Tensor& write_indices,
    torch::Tensor& output,
    const torch::Tensor& z,
    const torch::Tensor& weight,
    double eps) {
  auto inter_c = intermediate.contiguous();
  auto widx_c = write_indices.contiguous();
  auto w_c = weight.contiguous();
  CHECK(inter_c.scalar_type() == torch::kFloat32 && inter_c.dim() >= 2);
  CHECK(state.scalar_type() == torch::kFloat32 && state.is_contiguous() &&
        state.dim() >= 1);
  CHECK(widx_c.scalar_type() == torch::kInt32 && widx_c.dim() == 1);
  CHECK(output.scalar_type() == torch::kBFloat16 && output.is_contiguous() &&
        output.dim() == 3 && output.size(2) == 128);
  CHECK(z.scalar_type() == torch::kBFloat16 && z.dim() == 3 &&
        z.sizes() == output.sizes());
  CHECK(w_c.scalar_type() == torch::kBFloat16 && w_c.dim() == 1 &&
        w_c.size(0) == 128);

  const int64_t requests = inter_c.size(0);
  const int64_t width = inter_c.size(1);
  CHECK_EQ(widx_c.size(0), requests);
  CHECK_EQ(output.size(0), requests * width);
  const int64_t heads = output.size(1);
  if (requests == 0 || width == 0) {
    return output;
  }
  CHECK_EQ(state.size(0) % width, 0);
  const int64_t num_slots = state.size(0) / width;
  const int64_t state_size = inter_c.numel() / (requests * width);
  CHECK_EQ(state.numel() / state.size(0), state_size);
  CHECK_EQ(state_size % 4, 0);
  CHECK(is_16b_aligned(inter_c) && is_16b_aligned(state));
  CHECK(is_8b_aligned(output) && is_8b_aligned(w_c));

  auto z_ref = (z.stride(2) == 1 && z.stride(1) == 128 &&
                z.stride(0) % 4 == 0 && is_8b_aligned(z))
                   ? z
                   : z.contiguous();
  CHECK(is_8b_aligned(z_ref));

  const int64_t state_vecs = state_size / 4;
  const int64_t total_vecs = requests * width * state_vecs;
  const int32_t copy_blocks =
      total_vecs > 0 ? static_cast<int32_t>(std::min<int64_t>(
                           128, (total_vecs + kThreads - 1) / kThreads))
                     : 0;
  const int32_t norm_blocks =
      static_cast<int32_t>((requests * width * heads + kWarps - 1) / kWarps);
  const int32_t total_blocks = copy_blocks + norm_blocks;
  if (total_blocks == 0) {
    return output;
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(output));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  gdn_publish_verify_and_sigmoid_norm_kernel<<<total_blocks,
                                               kThreads,
                                               0,
                                               stream>>>(
      inter_c.data_ptr<float>(),
      state.data_ptr<float>(),
      widx_c.data_ptr<int32_t>(),
      reinterpret_cast<Bf16*>(output.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(z_ref.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const Bf16*>(w_c.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(requests),
      static_cast<int32_t>(width),
      static_cast<int32_t>(num_slots),
      state_vecs,
      static_cast<int32_t>(heads),
      z_ref.stride(0),
      copy_blocks,
      static_cast<float>(eps));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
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
    const std::optional<torch::Tensor>& out_conv_i32,
    const std::optional<torch::Tensor>& out_ckpt_write) {
  const int64_t requests = read.numel();
  const int64_t capacity = out_read.numel();
  CHECK_LE(requests, capacity);
  CHECK_GT(width, 0);
  CHECK_LE(width, std::numeric_limits<int32_t>::max());
  const auto device = out_read.device();
  for (const auto* source : {&read, &write, &accepted}) {
    CHECK_EQ(source->device(), device);
    CHECK_EQ(source->numel(), requests);
  }
  const auto check_output = [&](const torch::Tensor& output) {
    CHECK_EQ(output.device(), device);
    CHECK_EQ(output.numel(), capacity);
    CHECK(output.is_contiguous());
  };
  for (const auto* output : {&out_read,
                             &out_write,
                             &out_has_init,
                             &out_ckpt_read,
                             &out_conv_i64,
                             &out_conv_acc_i64}) {
    check_output(*output);
  }
  int32_t* conv_i32_ptr = nullptr;
  if (out_conv_i32.has_value() && out_conv_i32->defined()) {
    check_output(*out_conv_i32);
    conv_i32_ptr = out_conv_i32->data_ptr<int32_t>();
  }
  int32_t* ckpt_write_ptr = nullptr;
  if (out_ckpt_write.has_value() && out_ckpt_write->defined()) {
    CHECK_EQ(out_ckpt_write->device(), device);
    CHECK(out_ckpt_write->dim() == 2 && out_ckpt_write->size(0) == capacity &&
          out_ckpt_write->size(1) == width &&
          out_ckpt_write->scalar_type() == torch::kInt32 &&
          out_ckpt_write->is_contiguous());
    ckpt_write_ptr = out_ckpt_write->data_ptr<int32_t>();
  }
  if (capacity == 0) {
    return;
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(out_read));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const bool shared = read.data_ptr() == write.data_ptr() &&
                      read.scalar_type() == write.scalar_type() &&
                      read.sizes() == write.sizes() &&
                      read.strides() == write.strides();
  const auto read_indices = read.to(torch::kInt32).contiguous();
  const auto write_indices =
      shared ? read_indices : write.to(torch::kInt32).contiguous();
  const auto accepted_counts = accepted.to(torch::kInt32).contiguous();
  int32_t* read_ptr = out_read.data_ptr<int32_t>();
  int32_t* write_ptr = out_write.data_ptr<int32_t>();
  if (read_ptr == write_ptr) {
    CHECK(shared) << "In-place GDN verify requires shared read and write slots";
    read_ptr = nullptr;
  }
  const int64_t blocks = (capacity + kThreads - 1) / kThreads;
  gdn_update_verify_metadata_kernel<<<blocks, kThreads, 0, stream>>>(
      read_indices.data_ptr<int32_t>(),
      write_indices.data_ptr<int32_t>(),
      accepted_counts.data_ptr<int32_t>(),
      requests,
      capacity,
      static_cast<int32_t>(width),
      read_ptr,
      write_ptr,
      out_has_init.data_ptr<bool>(),
      out_ckpt_read.data_ptr<int32_t>(),
      out_conv_i64.data_ptr<int64_t>(),
      out_conv_acc_i64.data_ptr<int64_t>(),
      conv_i32_ptr,
      ckpt_write_ptr);
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

torch::Tensor gdn_prepare_prefill_state(const torch::Tensor& state,
                                        const torch::Tensor& indices,
                                        const torch::Tensor& has_initial) {
  CHECK(state.device().is_privateuseone());
  CHECK_EQ(indices.device(), state.device());
  CHECK_EQ(has_initial.device(), state.device());
  auto idx_c = indices.contiguous();
  auto has_c = has_initial.contiguous();
  CHECK((state.scalar_type() == torch::kFloat32 ||
         state.scalar_type() == torch::kFloat16) &&
        state.is_contiguous() && state.dim() >= 1);
  CHECK(idx_c.scalar_type() == torch::kInt32 && idx_c.dim() == 1);
  CHECK(has_c.scalar_type() == torch::kBool && has_c.dim() == 1);
  CHECK_EQ(idx_c.size(0), has_c.size(0));

  const int64_t sequences = idx_c.size(0);
  CHECK(sequences == 0 || state.size(0) > 0)
      << "GDN prefill requires a state slot for a nonempty batch";
  std::vector<int64_t> out_shape;
  out_shape.reserve(state.dim());
  out_shape.push_back(sequences);
  for (int64_t d = 1; d < state.dim(); ++d) {
    out_shape.push_back(state.size(d));
  }
  auto initial =
      torch::empty(out_shape, state.options().dtype(torch::kFloat32));
  if (initial.numel() == 0) {
    return initial;
  }
  const int64_t state_size = state.numel() / state.size(0);
  CHECK_EQ(state_size % 4, 0);
  CHECK(is_16b_aligned(initial));
  const int64_t state_vecs = state_size / 4;
  const int64_t total_vecs = sequences * state_vecs;
  const int32_t blocks = static_cast<int32_t>(
      std::min<int64_t>(128, (total_vecs + kThreads - 1) / kThreads));

  const c10::musa::OptionalMUSAGuard device_guard(device_of(state));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (state.scalar_type() == torch::kFloat16) {
    CHECK_EQ(reinterpret_cast<uintptr_t>(state.data_ptr()) % 8, 0);
    gdn_prepare_prefill_state_fp16_vec4_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const uint2*>(state.data_ptr()),
        idx_c.data_ptr<int32_t>(),
        has_c.data_ptr<bool>(),
        reinterpret_cast<float4*>(initial.data_ptr<float>()),
        static_cast<int32_t>(sequences),
        static_cast<int32_t>(state.size(0)),
        state_vecs);
  } else {
    CHECK(is_16b_aligned(state));
    gdn_prepare_prefill_state_vec4_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const float4*>(state.data_ptr<float>()),
        idx_c.data_ptr<int32_t>(),
        has_c.data_ptr<bool>(),
        reinterpret_cast<float4*>(initial.data_ptr<float>()),
        static_cast<int32_t>(sequences),
        static_cast<int32_t>(state.size(0)),
        state_vecs);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return initial;
}

torch::Tensor gdn_finalize_prefill_state(torch::Tensor& output,
                                         const torch::Tensor& final_state,
                                         torch::Tensor& state,
                                         const torch::Tensor& indices,
                                         const torch::Tensor& cu_seqlens) {
  CHECK(state.device().is_privateuseone());
  CHECK_EQ(output.device(), state.device());
  CHECK_EQ(final_state.device(), state.device());
  CHECK_EQ(indices.device(), state.device());
  CHECK_EQ(cu_seqlens.device(), state.device());
  auto final_c = final_state.contiguous();
  auto idx_c = indices.contiguous();
  auto cu_c = cu_seqlens.contiguous();
  CHECK(output.scalar_type() == torch::kBFloat16 && output.is_contiguous() &&
        output.dim() >= 2);
  CHECK(final_c.scalar_type() == torch::kFloat32 && final_c.dim() >= 2);
  CHECK((state.scalar_type() == torch::kFloat32 ||
         state.scalar_type() == torch::kFloat16) &&
        state.is_contiguous() && state.dim() >= 2);
  CHECK(idx_c.scalar_type() == torch::kInt32 && idx_c.dim() == 1);
  CHECK(cu_c.scalar_type() == torch::kInt32 && cu_c.dim() == 1);
  const int64_t sequences = idx_c.size(0);
  CHECK_EQ(final_c.size(0), sequences);
  CHECK_EQ(cu_c.size(0), sequences + 1);
  if (sequences == 0) {
    return output;
  }
  CHECK_GT(state.size(0), 0)
      << "GDN prefill requires a state slot for a nonempty batch";
  const int64_t state_size = state.numel() / state.size(0);
  CHECK_EQ(final_c.numel() / sequences, state_size);
  CHECK_EQ(state_size % 4, 0);
  const int64_t tokens = output.size(0);
  const int64_t out_width = tokens > 0 ? (output.numel() / tokens) : 0;
  CHECK_EQ(out_width % 8, 0);
  CHECK(is_16b_aligned(final_c) && is_16b_aligned(output));

  const int64_t state_vecs = state_size / 4;
  const int64_t total_vecs = sequences * state_vecs;
  const int64_t out_vecs_per_tok = out_width / 8;
  const int32_t copy_blocks =
      total_vecs > 0 ? static_cast<int32_t>(std::min<int64_t>(
                           128, (total_vecs + kThreads - 1) / kThreads))
                     : 0;
  const int64_t total_out_vecs = tokens * out_vecs_per_tok;
  const int32_t zero_blocks =
      total_out_vecs > 0 ? static_cast<int32_t>(std::min<int64_t>(
                               64, (total_out_vecs + kThreads - 1) / kThreads))
                         : 0;
  if (copy_blocks + zero_blocks == 0) {
    return output;
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(state));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (state.scalar_type() == torch::kFloat16) {
    CHECK_EQ(reinterpret_cast<uintptr_t>(state.data_ptr()) % 8, 0);
    gdn_finalize_prefill_state_fp16_vec4_kernel<<<copy_blocks + zero_blocks,
                                                  kThreads,
                                                  0,
                                                  stream>>>(
        reinterpret_cast<const float4*>(final_c.data_ptr<float>()),
        reinterpret_cast<uint2*>(state.data_ptr()),
        idx_c.data_ptr<int32_t>(),
        cu_c.data_ptr<int32_t>(),
        reinterpret_cast<uint4*>(output.data_ptr<c10::BFloat16>()),
        static_cast<int32_t>(sequences),
        static_cast<int32_t>(state.size(0)),
        state_vecs,
        tokens,
        out_vecs_per_tok,
        copy_blocks);
  } else {
    CHECK(is_16b_aligned(state));
    gdn_finalize_prefill_state_vec4_kernel<<<copy_blocks + zero_blocks,
                                             kThreads,
                                             0,
                                             stream>>>(
        reinterpret_cast<const float4*>(final_c.data_ptr<float>()),
        reinterpret_cast<float4*>(state.data_ptr<float>()),
        idx_c.data_ptr<int32_t>(),
        cu_c.data_ptr<int32_t>(),
        reinterpret_cast<uint4*>(output.data_ptr<c10::BFloat16>()),
        static_cast<int32_t>(sequences),
        static_cast<int32_t>(state.size(0)),
        state_vecs,
        tokens,
        out_vecs_per_tok,
        copy_blocks);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

std::tuple<torch::Tensor, torch::Tensor> gdn_prepare_prefill_gates(
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& dt_bias,
    const torch::Tensor& a_log) {
  auto bias_c = dt_bias.contiguous();
  auto alog_c = a_log.contiguous();
  CHECK(a.scalar_type() == torch::kBFloat16 && a.dim() == 2);
  CHECK(b.scalar_type() == torch::kBFloat16 && b.dim() == 2);
  CHECK_EQ(a.sizes(), b.sizes());
  CHECK(bias_c.scalar_type() == torch::kFloat32 && bias_c.dim() == 1);
  CHECK(alog_c.scalar_type() == torch::kFloat32 && alog_c.dim() == 1);
  const int64_t tokens = a.size(0);
  const int64_t heads = a.size(1);
  CHECK_EQ(bias_c.size(0), heads);
  CHECK_EQ(alog_c.size(0), heads);

  auto a_ref = (a.stride(1) == 1) ? a : a.contiguous();
  auto b_ref = (b.stride(1) == 1) ? b : b.contiguous();
  auto g = torch::empty({tokens, heads}, a.options().dtype(torch::kFloat32));
  auto beta = torch::empty({tokens, heads}, b.options().dtype(torch::kFloat32));
  if (tokens == 0 || heads == 0) {
    return {g, beta};
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(a_ref));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (heads == 32) {
    const int32_t blocks = static_cast<int32_t>(
        std::min<int64_t>(128, (tokens + kWarps - 1) / kWarps));
    gdn_prepare_prefill_gates_h32_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const Bf16*>(a_ref.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const Bf16*>(b_ref.data_ptr<c10::BFloat16>()),
        bias_c.data_ptr<float>(),
        alog_c.data_ptr<float>(),
        g.data_ptr<float>(),
        beta.data_ptr<float>(),
        tokens,
        a_ref.stride(0),
        b_ref.stride(0));
  } else {
    const int64_t total = tokens * heads;
    const int32_t blocks = static_cast<int32_t>(
        std::min<int64_t>(256, (total + kThreads - 1) / kThreads));
    gdn_prepare_prefill_gates_generic_kernel<<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const Bf16*>(a_ref.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const Bf16*>(b_ref.data_ptr<c10::BFloat16>()),
        bias_c.data_ptr<float>(),
        alog_c.data_ptr<float>(),
        g.data_ptr<float>(),
        beta.data_ptr<float>(),
        tokens,
        static_cast<int32_t>(heads),
        a_ref.stride(0),
        b_ref.stride(0));
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {g, beta};
}

void qwen4_update_paged_decode_metadata(const torch::Tensor& src_block_table,
                                        const torch::Tensor& src_slot_mapping,
                                        const torch::Tensor& src_kv_seq_lens,
                                        torch::Tensor& dst_block_table,
                                        torch::Tensor& dst_slot_mapping,
                                        torch::Tensor& dst_kv_seq_lens,
                                        int64_t query_width) {
  auto bt_c = src_block_table.contiguous();
  auto sl_c = src_slot_mapping.contiguous();
  auto kv_c = src_kv_seq_lens.contiguous();
  CHECK(bt_c.dim() == 2 && dst_block_table.dim() == 2 &&
        dst_block_table.is_contiguous() &&
        dst_block_table.scalar_type() == torch::kInt32);
  CHECK(sl_c.dim() == 1 && dst_slot_mapping.dim() == 1 &&
        dst_slot_mapping.is_contiguous() &&
        dst_slot_mapping.scalar_type() == torch::kInt32);
  CHECK(kv_c.dim() == 1 && dst_kv_seq_lens.dim() == 1 &&
        dst_kv_seq_lens.is_contiguous() &&
        dst_kv_seq_lens.scalar_type() == torch::kInt32);

  const int32_t active_reqs = static_cast<int32_t>(bt_c.size(0));
  const int32_t cap_reqs = static_cast<int32_t>(dst_kv_seq_lens.size(0));
  const int32_t src_bt_cols = static_cast<int32_t>(bt_c.size(1));
  const int32_t dst_bt_cols = static_cast<int32_t>(dst_block_table.size(1));
  const int32_t active_tokens = static_cast<int32_t>(sl_c.size(0));
  const int32_t cap_tokens = static_cast<int32_t>(dst_slot_mapping.size(0));
  CHECK_LE(active_reqs, cap_reqs);
  CHECK_LE(src_bt_cols, dst_bt_cols);
  CHECK_LE(active_tokens, cap_tokens);
  CHECK_EQ(kv_c.size(0), active_reqs);

  const c10::musa::OptionalMUSAGuard device_guard(device_of(dst_kv_seq_lens));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (bt_c.scalar_type() == torch::kInt32 &&
      sl_c.scalar_type() == torch::kInt32 &&
      kv_c.scalar_type() == torch::kInt32) {
    qwen4_update_paged_decode_metadata_kernel<int32_t, int32_t, int32_t>
        <<<1, kThreads, 0, stream>>>(bt_c.data_ptr<int32_t>(),
                                     sl_c.data_ptr<int32_t>(),
                                     kv_c.data_ptr<int32_t>(),
                                     dst_block_table.data_ptr<int32_t>(),
                                     dst_slot_mapping.data_ptr<int32_t>(),
                                     dst_kv_seq_lens.data_ptr<int32_t>(),
                                     active_reqs,
                                     cap_reqs,
                                     src_bt_cols,
                                     dst_bt_cols,
                                     active_tokens,
                                     cap_tokens,
                                     static_cast<int32_t>(query_width));
  } else {
    auto bt32 = bt_c.to(torch::kInt32).contiguous();
    auto sl32 = sl_c.to(torch::kInt32).contiguous();
    auto kv32 = kv_c.to(torch::kInt32).contiguous();
    qwen4_update_paged_decode_metadata_kernel<int32_t, int32_t, int32_t>
        <<<1, kThreads, 0, stream>>>(bt32.data_ptr<int32_t>(),
                                     sl32.data_ptr<int32_t>(),
                                     kv32.data_ptr<int32_t>(),
                                     dst_block_table.data_ptr<int32_t>(),
                                     dst_slot_mapping.data_ptr<int32_t>(),
                                     dst_kv_seq_lens.data_ptr<int32_t>(),
                                     active_reqs,
                                     cap_reqs,
                                     src_bt_cols,
                                     dst_bt_cols,
                                     active_tokens,
                                     cap_tokens,
                                     static_cast<int32_t>(query_width));
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void qwen4_update_mtp_draft_step_lengths(const torch::Tensor& kv_seq_lens,
                                         const torch::Tensor& selected_rows,
                                         torch::Tensor& dst_step_lengths) {
  auto kv_c = kv_seq_lens.contiguous();
  auto sel_c = selected_rows.contiguous();
  CHECK(kv_c.dim() == 1 && kv_c.scalar_type() == torch::kInt32);
  CHECK(sel_c.dim() == 1 && (sel_c.scalar_type() == torch::kInt32 ||
                             sel_c.scalar_type() == torch::kInt64));
  CHECK(dst_step_lengths.dim() == 2 && dst_step_lengths.is_contiguous() &&
        dst_step_lengths.scalar_type() == torch::kInt32);
  CHECK(kv_c.device() == dst_step_lengths.device() &&
        sel_c.device() == dst_step_lengths.device());
  const int32_t num_later_steps =
      static_cast<int32_t>(dst_step_lengths.size(0));
  const int32_t capacity = static_cast<int32_t>(dst_step_lengths.size(1));
  const int32_t active_rows = static_cast<int32_t>(sel_c.size(0));
  const int32_t kv_cap = static_cast<int32_t>(kv_c.size(0));
  CHECK_LE(active_rows, capacity);
  if (num_later_steps == 0 || capacity == 0) {
    return;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(dst_step_lengths));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (sel_c.scalar_type() == torch::kInt64) {
    qwen4_update_mtp_draft_step_lengths_kernel<int64_t>
        <<<1, kThreads, 0, stream>>>(kv_c.data_ptr<int32_t>(),
                                     sel_c.data_ptr<int64_t>(),
                                     dst_step_lengths.data_ptr<int32_t>(),
                                     active_rows,
                                     capacity,
                                     num_later_steps,
                                     kv_cap);
  } else {
    qwen4_update_mtp_draft_step_lengths_kernel<int32_t>
        <<<1, kThreads, 0, stream>>>(kv_c.data_ptr<int32_t>(),
                                     sel_c.data_ptr<int32_t>(),
                                     dst_step_lengths.data_ptr<int32_t>(),
                                     active_rows,
                                     capacity,
                                     num_later_steps,
                                     kv_cap);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void gdn_publish_verify_checkpoints(const torch::Tensor& intermediate,
                                    torch::Tensor& state,
                                    const torch::Tensor& write_indices) {
  auto inter_c = intermediate.contiguous();
  auto idx_c = write_indices.contiguous();
  CHECK(inter_c.dim() == 3 && inter_c.scalar_type() == torch::kFloat32);
  CHECK(state.dim() == 3 && state.is_contiguous() &&
        state.scalar_type() == torch::kFloat32);
  CHECK(idx_c.dim() == 1 && idx_c.scalar_type() == torch::kInt32);
  const int32_t requests = static_cast<int32_t>(inter_c.size(0));
  const int32_t width = static_cast<int32_t>(inter_c.size(1));
  const int64_t state_size = inter_c.size(2);
  const int32_t num_slots = static_cast<int32_t>(state.size(0));
  CHECK_EQ(idx_c.size(0), requests);
  CHECK_EQ(state.size(1), width);
  CHECK_EQ(state.size(2), state_size);
  CHECK_EQ(state_size % 4, 0);
  CHECK(is_16b_aligned(inter_c) && is_16b_aligned(state));
  if (requests == 0 || width == 0 || state_size == 0 || num_slots == 0) {
    return;
  }
  const int64_t state_vecs = state_size / 4;
  const c10::musa::OptionalMUSAGuard device_guard(device_of(state));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const dim3 grid(
      static_cast<unsigned int>((state_vecs + kThreads - 1) / kThreads),
      static_cast<unsigned int>(width),
      static_cast<unsigned int>(requests));
  gdn_publish_verify_checkpoints_vec4_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(inter_c.data_ptr()),
      reinterpret_cast<uint4*>(state.data_ptr()),
      idx_c.data_ptr<int32_t>(),
      num_slots,
      width,
      state_vecs);
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

torch::Tensor qwen4_gdn_spec_verify(
    const torch::Tensor& mixed_qkv,
    const torch::Tensor& a,
    const torch::Tensor& b,
    const torch::Tensor& a_log,
    const torch::Tensor& dt_bias,
    torch::Tensor& state,
    const torch::Tensor& ckpt_read_indices,
    const std::optional<torch::Tensor>& write_indices,
    const std::optional<torch::Tensor>& intermediate,
    int64_t num_k_heads,
    double scale) {
  auto qkv_c = mixed_qkv.contiguous();
  auto alog_c = a_log.contiguous();
  auto dtb_c = dt_bias.contiguous();
  auto ridx_c = ckpt_read_indices.contiguous();
  CHECK_EQ(qkv_c.dim(), 3);
  const int64_t requests = qkv_c.size(0);
  const int64_t width = qkv_c.size(1);
  const int64_t conv_dim = qkv_c.size(2);
  CHECK(width >= 1 && width <= 4);
  CHECK_EQ(state.dim(), 4);
  const int64_t num_slots = state.size(0);
  const int64_t num_v_heads = state.size(1);
  CHECK(state.size(2) == 128 && state.size(3) == 128);
  CHECK(num_k_heads > 0 && num_v_heads % num_k_heads == 0);
  CHECK_EQ(conv_dim, (2 * num_k_heads + num_v_heads) * 128);
  CHECK_EQ(qkv_c.scalar_type(), torch::kBFloat16);
  CHECK_EQ(state.scalar_type(), torch::kFloat32);
  CHECK(state.is_contiguous() && is_16b_aligned(state));
  CHECK(is_8b_aligned(qkv_c));
  CHECK_EQ(alog_c.scalar_type(), torch::kFloat32);
  CHECK_EQ(alog_c.numel(), num_v_heads);
  CHECK(dtb_c.scalar_type() == torch::kFloat32 ||
        dtb_c.scalar_type() == torch::kBFloat16);
  CHECK_EQ(dtb_c.numel(), num_v_heads);
  CHECK(ridx_c.dim() == 1 && ridx_c.size(0) == requests &&
        ridx_c.scalar_type() == torch::kInt32);

  auto a_2d = a.dim() == 3 ? a.reshape({requests * width, num_v_heads}) : a;
  auto b_2d = b.dim() == 3 ? b.reshape({requests * width, num_v_heads}) : b;
  if (a_2d.stride(1) != 1) {
    a_2d = a_2d.contiguous();
  }
  if (b_2d.stride(1) != 1) {
    b_2d = b_2d.contiguous();
  }
  CHECK(a_2d.dim() == 2 && a_2d.size(0) == requests * width &&
        a_2d.size(1) == num_v_heads && a_2d.scalar_type() == torch::kBFloat16);
  CHECK(b_2d.dim() == 2 && b_2d.size(0) == requests * width &&
        b_2d.size(1) == num_v_heads && b_2d.scalar_type() == torch::kBFloat16);

  const bool direct_write =
      write_indices.has_value() && write_indices->defined();
  torch::Tensor widx_c;
  const int32_t* widx_ptr = nullptr;
  float* inter_ptr = nullptr;
  if (direct_write) {
    widx_c = write_indices->contiguous();
    CHECK(widx_c.dim() == 1 && widx_c.size(0) == requests &&
          widx_c.scalar_type() == torch::kInt32);
    widx_ptr = widx_c.data_ptr<int32_t>();
  } else {
    CHECK(intermediate.has_value() && intermediate->defined());
    CHECK(intermediate->scalar_type() == torch::kFloat32 &&
          intermediate->is_contiguous() && is_16b_aligned(*intermediate));
    CHECK_EQ(intermediate->numel(), requests * width * num_v_heads * 128 * 128);
    inter_ptr = intermediate->data_ptr<float>();
  }

  auto output =
      torch::empty({requests * width, num_v_heads, 128}, qkv_c.options());
  if (requests == 0) {
    return output;
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(qkv_c));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const dim3 grid(static_cast<unsigned int>(num_v_heads * 16),
                  static_cast<unsigned int>(requests),
                  1);
  const auto* qkv_ptr =
      reinterpret_cast<const Bf16*>(qkv_c.data_ptr<c10::BFloat16>());
  const auto* a_ptr =
      reinterpret_cast<const Bf16*>(a_2d.data_ptr<c10::BFloat16>());
  const auto* b_ptr =
      reinterpret_cast<const Bf16*>(b_2d.data_ptr<c10::BFloat16>());
  auto* out_ptr = reinterpret_cast<Bf16*>(output.data_ptr<c10::BFloat16>());

#define XLLM_LAUNCH_GDN_VERIFY(W, DIRECT, DT_T, DT_PTR)             \
  qwen4_gdn_spec_verify_kernel<W, DIRECT, DT_T>                     \
      <<<grid, 256, 0, stream>>>(qkv_ptr,                           \
                                 a_ptr,                             \
                                 b_ptr,                             \
                                 alog_c.data_ptr<float>(),          \
                                 DT_PTR,                            \
                                 state.data_ptr<float>(),           \
                                 ridx_c.data_ptr<int32_t>(),        \
                                 widx_ptr,                          \
                                 inter_ptr,                         \
                                 out_ptr,                           \
                                 static_cast<int32_t>(num_k_heads), \
                                 static_cast<int32_t>(num_v_heads), \
                                 static_cast<int32_t>(num_slots),   \
                                 a_2d.stride(0),                    \
                                 b_2d.stride(0),                    \
                                 static_cast<float>(scale))

#define XLLM_DISPATCH_GDN_VERIFY_DT(W, DIRECT)                           \
  if (dtb_c.scalar_type() == torch::kFloat32) {                          \
    XLLM_LAUNCH_GDN_VERIFY(W, DIRECT, float, dtb_c.data_ptr<float>());   \
  } else {                                                               \
    XLLM_LAUNCH_GDN_VERIFY(                                              \
        W,                                                               \
        DIRECT,                                                          \
        Bf16,                                                            \
        reinterpret_cast<const Bf16*>(dtb_c.data_ptr<c10::BFloat16>())); \
  }

#define XLLM_DISPATCH_GDN_VERIFY_W(DIRECT)    \
  switch (width) {                            \
    case 1:                                   \
      XLLM_DISPATCH_GDN_VERIFY_DT(1, DIRECT); \
      break;                                  \
    case 2:                                   \
      XLLM_DISPATCH_GDN_VERIFY_DT(2, DIRECT); \
      break;                                  \
    case 3:                                   \
      XLLM_DISPATCH_GDN_VERIFY_DT(3, DIRECT); \
      break;                                  \
    default:                                  \
      XLLM_DISPATCH_GDN_VERIFY_DT(4, DIRECT); \
      break;                                  \
  }

  if (direct_write) {
    XLLM_DISPATCH_GDN_VERIFY_W(true);
  } else {
    XLLM_DISPATCH_GDN_VERIFY_W(false);
  }

#undef XLLM_DISPATCH_GDN_VERIFY_W
#undef XLLM_DISPATCH_GDN_VERIFY_DT
#undef XLLM_LAUNCH_GDN_VERIFY
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

namespace {

__device__ __forceinline__ int64_t read_int_elem(const void* ptr,
                                                 bool is_i64,
                                                 int64_t index) {
  if (is_i64) {
    return static_cast<const int64_t*>(ptr)[index];
  }
  return static_cast<int64_t>(static_cast<const int32_t*>(ptr)[index]);
}

__device__ __forceinline__ void write_int_elem(void* ptr,
                                               bool is_i64,
                                               int64_t index,
                                               int64_t value) {
  if (is_i64) {
    static_cast<int64_t*>(ptr)[index] = value;
  } else {
    static_cast<int32_t*>(ptr)[index] = static_cast<int32_t>(value);
  }
}

__global__ void __launch_bounds__(kThreads)
    musa_update_decode_graph_metadata_kernel(
        const void* __restrict__ src_ids,
        void* __restrict__ dst_ids,
        bool src_ids_i64,
        bool dst_ids_i64,
        int32_t active_tokens,
        int32_t cap_tokens,
        const void* __restrict__ src_pos,
        void* __restrict__ dst_pos,
        bool src_pos_i64,
        bool dst_pos_i64,
        int32_t pos_rows,
        const int32_t* __restrict__ src_bt,
        int32_t* __restrict__ dst_bt,
        int32_t active_reqs,
        int32_t cap_reqs,
        int32_t src_bt_cols,
        int32_t dst_bt_cols,
        bool clear_bt_tail,
        const int32_t* __restrict__ src_slots,
        int32_t* __restrict__ dst_slots,
        const int32_t* __restrict__ src_kv,
        int32_t* __restrict__ dst_kv,
        int32_t query_width,
        const void* __restrict__ src_sel,
        int64_t* __restrict__ dst_sel,
        bool src_sel_i64,
        int32_t active_sel,
        int32_t cap_sel,
        const int32_t* __restrict__ src_gdn_read,
        const int32_t* __restrict__ src_gdn_write,
        const int32_t* __restrict__ src_gdn_accepted,
        int32_t gdn_reqs,
        int32_t gdn_cap,
        int32_t gdn_width,
        int32_t* __restrict__ dst_gdn_read,
        int32_t* __restrict__ dst_gdn_write,
        bool* __restrict__ dst_gdn_has_init,
        int32_t* __restrict__ dst_gdn_ckpt_read,
        int64_t* __restrict__ dst_gdn_conv_i64,
        int64_t* __restrict__ dst_gdn_conv_acc_i64,
        int32_t* __restrict__ dst_gdn_conv_i32,
        int32_t* __restrict__ dst_gdn_ckpt_write) {
  const int32_t tid = threadIdx.x;
  if (blockIdx.x == 0) {
    for (int32_t i = tid; i < cap_tokens; i += kThreads) {
      const int64_t tok =
          i < active_tokens ? read_int_elem(src_ids, src_ids_i64, i) : 0;
      write_int_elem(dst_ids, dst_ids_i64, i, tok);
      dst_slots[i] = i < active_tokens ? src_slots[i] : -1;
    }
    const int32_t total_pos = pos_rows * cap_tokens;
    for (int32_t idx = tid; idx < total_pos; idx += kThreads) {
      const int32_t r = idx / cap_tokens;
      const int32_t c = idx - r * cap_tokens;
      const int64_t v =
          c < active_tokens
              ? read_int_elem(src_pos,
                              src_pos_i64,
                              static_cast<int64_t>(r) * active_tokens + c)
              : 0;
      write_int_elem(dst_pos, dst_pos_i64, idx, v);
    }
    for (int32_t i = tid; i < cap_reqs; i += kThreads) {
      dst_kv[i] = i < active_reqs ? src_kv[i] : query_width;
    }
    if (dst_sel != nullptr) {
      for (int32_t i = tid; i < cap_sel; i += kThreads) {
        dst_sel[i] =
            i < active_sel ? read_int_elem(src_sel, src_sel_i64, i) : -1;
      }
    }
    if (gdn_width > 0 && dst_gdn_write != nullptr) {
      for (int32_t req = tid; req < gdn_cap; req += kThreads) {
        const bool valid = req < gdn_reqs;
        const int32_t read = valid ? src_gdn_read[req] : 0;
        const int32_t write = valid ? src_gdn_write[req] : 0;
        const int32_t raw_acc = valid ? src_gdn_accepted[req] : 1;
        const int32_t acc =
            raw_acc < 1 ? 1 : (raw_acc > gdn_width ? gdn_width : raw_acc);
        const int32_t ckpt = read > 0 ? read * gdn_width + (acc - 1) : 0;
        const int32_t conv_slot = write > 0 ? write : -1;
        if (dst_gdn_read != nullptr) {
          dst_gdn_read[req] = read;
        }
        dst_gdn_write[req] = write;
        dst_gdn_has_init[req] = read > 0;
        dst_gdn_ckpt_read[req] = write > 0 ? ckpt : -1;
        dst_gdn_conv_i64[req] = conv_slot;
        dst_gdn_conv_acc_i64[req] = acc;
        if (dst_gdn_conv_i32 != nullptr) {
          dst_gdn_conv_i32[req] = conv_slot;
        }
        if (dst_gdn_ckpt_write != nullptr) {
          const int64_t base = static_cast<int64_t>(req) * gdn_width;
          for (int32_t j = 0; j < gdn_width; ++j) {
            dst_gdn_ckpt_write[base + j] =
                write > 0 ? (write * gdn_width + j) : -1;
          }
        }
      }
    }
    return;
  }
  // Parallelize block_table row copies across CTAs (one CTA per row).
  const int32_t bt_rows = clear_bt_tail ? cap_reqs : active_reqs;
  const int32_t r = static_cast<int32_t>(blockIdx.x) - 1;
  if (r >= bt_rows) {
    return;
  }
  int32_t* dst_row = dst_bt + static_cast<int64_t>(r) * dst_bt_cols;
  if (r < active_reqs) {
    const int32_t* src_row = src_bt + static_cast<int64_t>(r) * src_bt_cols;
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src_row);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst_row);
    if (((src_addr | dst_addr) & 15u) == 0u) {
      const int32_t vec_cols = src_bt_cols >> 2;
      const int4* src_vec = reinterpret_cast<const int4*>(src_row);
      int4* dst_vec = reinterpret_cast<int4*>(dst_row);
      for (int32_t c = tid; c < vec_cols; c += kThreads) {
        dst_vec[c] = src_vec[c];
      }
      const int32_t tail_start = vec_cols << 2;
      for (int32_t c = tail_start + tid; c < src_bt_cols; c += kThreads) {
        dst_row[c] = src_row[c];
      }
    } else {
      for (int32_t c = tid; c < src_bt_cols; c += kThreads) {
        dst_row[c] = src_row[c];
      }
    }
  } else {
    for (int32_t c = tid; c < dst_bt_cols; c += kThreads) {
      dst_row[c] = 0;
    }
  }
}

}  // namespace

void musa_update_decode_graph_metadata(
    const torch::Tensor& src_input_ids,
    const torch::Tensor& src_positions,
    const torch::Tensor& src_block_table,
    const torch::Tensor& src_slot_mapping,
    const torch::Tensor& src_kv_seq_lens,
    torch::Tensor& dst_input_ids,
    torch::Tensor& dst_positions,
    torch::Tensor& dst_block_table,
    torch::Tensor& dst_slot_mapping,
    torch::Tensor& dst_kv_seq_lens,
    int64_t query_width,
    bool clear_block_table_tail,
    const std::optional<torch::Tensor>& src_selected_rows,
    const std::optional<torch::Tensor>& dst_selected_rows,
    const std::optional<torch::Tensor>& src_gdn_read,
    const std::optional<torch::Tensor>& src_gdn_write,
    const std::optional<torch::Tensor>& src_gdn_accepted,
    int64_t gdn_width,
    const std::optional<torch::Tensor>& dst_gdn_read,
    const std::optional<torch::Tensor>& dst_gdn_write,
    const std::optional<torch::Tensor>& dst_gdn_has_init,
    const std::optional<torch::Tensor>& dst_gdn_ckpt_read,
    const std::optional<torch::Tensor>& dst_gdn_conv_i64,
    const std::optional<torch::Tensor>& dst_gdn_conv_acc_i64,
    const std::optional<torch::Tensor>& dst_gdn_conv_i32,
    const std::optional<torch::Tensor>& dst_gdn_ckpt_write) {
  CHECK(src_input_ids.dim() == 1 && dst_input_ids.dim() == 1 &&
        src_input_ids.is_contiguous() && dst_input_ids.is_contiguous());
  CHECK((src_input_ids.scalar_type() == torch::kInt32 ||
         src_input_ids.scalar_type() == torch::kInt64) &&
        (dst_input_ids.scalar_type() == torch::kInt32 ||
         dst_input_ids.scalar_type() == torch::kInt64));
  CHECK(src_positions.dim() == dst_positions.dim() &&
        (src_positions.dim() == 1 || src_positions.dim() == 2) &&
        src_positions.is_contiguous() && dst_positions.is_contiguous());
  CHECK((src_positions.scalar_type() == torch::kInt32 ||
         src_positions.scalar_type() == torch::kInt64) &&
        (dst_positions.scalar_type() == torch::kInt32 ||
         dst_positions.scalar_type() == torch::kInt64));
  const int32_t pos_rows = src_positions.dim() == 2
                               ? static_cast<int32_t>(src_positions.size(0))
                               : 1;
  if (src_positions.dim() == 2) {
    CHECK_EQ(src_positions.size(0), dst_positions.size(0));
  }
  const int32_t active_tokens = static_cast<int32_t>(src_input_ids.size(0));
  const int32_t cap_tokens = static_cast<int32_t>(dst_input_ids.size(0));
  CHECK_LE(active_tokens, cap_tokens);
  CHECK_EQ(src_positions.size(-1), active_tokens);
  CHECK_EQ(dst_positions.size(-1), cap_tokens);
  CHECK_EQ(src_slot_mapping.size(0), active_tokens);
  CHECK_EQ(dst_slot_mapping.size(0), cap_tokens);
  CHECK(src_block_table.dim() == 2 && dst_block_table.dim() == 2 &&
        src_block_table.is_contiguous() && dst_block_table.is_contiguous() &&
        src_block_table.scalar_type() == torch::kInt32 &&
        dst_block_table.scalar_type() == torch::kInt32);
  CHECK(src_slot_mapping.is_contiguous() && dst_slot_mapping.is_contiguous() &&
        src_slot_mapping.scalar_type() == torch::kInt32 &&
        dst_slot_mapping.scalar_type() == torch::kInt32);
  CHECK(src_kv_seq_lens.is_contiguous() && dst_kv_seq_lens.is_contiguous() &&
        src_kv_seq_lens.scalar_type() == torch::kInt32 &&
        dst_kv_seq_lens.scalar_type() == torch::kInt32);
  const int32_t active_reqs = static_cast<int32_t>(src_block_table.size(0));
  const int32_t cap_reqs = static_cast<int32_t>(dst_kv_seq_lens.size(0));
  const int32_t src_bt_cols = static_cast<int32_t>(src_block_table.size(1));
  const int32_t dst_bt_cols = static_cast<int32_t>(dst_block_table.size(1));
  CHECK_LE(active_reqs, cap_reqs);
  CHECK_LE(src_bt_cols, dst_bt_cols);
  CHECK_EQ(src_kv_seq_lens.size(0), active_reqs);

  const void* src_sel_ptr = nullptr;
  int64_t* dst_sel_ptr = nullptr;
  bool src_sel_i64 = false;
  int32_t active_sel = 0;
  int32_t cap_sel = 0;
  if (src_selected_rows.has_value() && src_selected_rows->defined() &&
      dst_selected_rows.has_value() && dst_selected_rows->defined()) {
    CHECK(src_selected_rows->dim() == 1 && src_selected_rows->is_contiguous() &&
          (src_selected_rows->scalar_type() == torch::kInt32 ||
           src_selected_rows->scalar_type() == torch::kInt64));
    CHECK(dst_selected_rows->dim() == 1 && dst_selected_rows->is_contiguous() &&
          dst_selected_rows->scalar_type() == torch::kInt64);
    active_sel = static_cast<int32_t>(src_selected_rows->size(0));
    cap_sel = static_cast<int32_t>(dst_selected_rows->size(0));
    CHECK_LE(active_sel, cap_sel);
    src_sel_i64 = src_selected_rows->scalar_type() == torch::kInt64;
    src_sel_ptr = src_selected_rows->data_ptr();
    dst_sel_ptr = dst_selected_rows->data_ptr<int64_t>();
  }

  const int32_t* gdn_r_src = nullptr;
  const int32_t* gdn_w_src = nullptr;
  const int32_t* gdn_a_src = nullptr;
  int32_t gdn_reqs = 0;
  int32_t gdn_cap = 0;
  int32_t* gdn_r_dst = nullptr;
  int32_t* gdn_w_dst = nullptr;
  bool* gdn_init_dst = nullptr;
  int32_t* gdn_ckpt_r_dst = nullptr;
  int64_t* gdn_conv_i64_dst = nullptr;
  int64_t* gdn_conv_acc_dst = nullptr;
  int32_t* gdn_conv_i32_dst = nullptr;
  int32_t* gdn_ckpt_w_dst = nullptr;
  if (gdn_width > 0 && src_gdn_read.has_value() && src_gdn_read->defined()) {
    CHECK(src_gdn_write.has_value() && src_gdn_write->defined() &&
          src_gdn_accepted.has_value() && src_gdn_accepted->defined() &&
          dst_gdn_write.has_value() && dst_gdn_write->defined() &&
          dst_gdn_has_init.has_value() && dst_gdn_has_init->defined() &&
          dst_gdn_ckpt_read.has_value() && dst_gdn_ckpt_read->defined() &&
          dst_gdn_conv_i64.has_value() && dst_gdn_conv_i64->defined() &&
          dst_gdn_conv_acc_i64.has_value() && dst_gdn_conv_acc_i64->defined());
    CHECK(src_gdn_read->scalar_type() == torch::kInt32 &&
          src_gdn_write->scalar_type() == torch::kInt32 &&
          src_gdn_accepted->scalar_type() == torch::kInt32 &&
          src_gdn_read->is_contiguous() && src_gdn_write->is_contiguous() &&
          src_gdn_accepted->is_contiguous());
    gdn_reqs = static_cast<int32_t>(src_gdn_read->size(0));
    gdn_cap = static_cast<int32_t>(dst_gdn_write->size(0));
    CHECK_LE(gdn_reqs, gdn_cap);
    CHECK_EQ(src_gdn_write->size(0), gdn_reqs);
    CHECK_EQ(src_gdn_accepted->size(0), gdn_reqs);
    gdn_r_src = src_gdn_read->data_ptr<int32_t>();
    gdn_w_src = src_gdn_write->data_ptr<int32_t>();
    gdn_a_src = src_gdn_accepted->data_ptr<int32_t>();
    gdn_w_dst = dst_gdn_write->data_ptr<int32_t>();
    gdn_init_dst = dst_gdn_has_init->data_ptr<bool>();
    gdn_ckpt_r_dst = dst_gdn_ckpt_read->data_ptr<int32_t>();
    gdn_conv_i64_dst = dst_gdn_conv_i64->data_ptr<int64_t>();
    gdn_conv_acc_dst = dst_gdn_conv_acc_i64->data_ptr<int64_t>();
    if (dst_gdn_read.has_value() && dst_gdn_read->defined()) {
      gdn_r_dst = dst_gdn_read->data_ptr<int32_t>();
    }
    if (dst_gdn_conv_i32.has_value() && dst_gdn_conv_i32->defined()) {
      gdn_conv_i32_dst = dst_gdn_conv_i32->data_ptr<int32_t>();
    }
    if (dst_gdn_ckpt_write.has_value() && dst_gdn_ckpt_write->defined()) {
      gdn_ckpt_w_dst = dst_gdn_ckpt_write->data_ptr<int32_t>();
    }
  }

  const c10::musa::OptionalMUSAGuard device_guard(device_of(dst_kv_seq_lens));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int32_t bt_rows = clear_block_table_tail ? cap_reqs : active_reqs;
  const int32_t grid_blocks = 1 + (bt_rows > 0 ? bt_rows : 0);
  musa_update_decode_graph_metadata_kernel<<<grid_blocks,
                                             kThreads,
                                             0,
                                             stream>>>(
      src_input_ids.data_ptr(),
      dst_input_ids.data_ptr(),
      src_input_ids.scalar_type() == torch::kInt64,
      dst_input_ids.scalar_type() == torch::kInt64,
      active_tokens,
      cap_tokens,
      src_positions.data_ptr(),
      dst_positions.data_ptr(),
      src_positions.scalar_type() == torch::kInt64,
      dst_positions.scalar_type() == torch::kInt64,
      pos_rows,
      src_block_table.data_ptr<int32_t>(),
      dst_block_table.data_ptr<int32_t>(),
      active_reqs,
      cap_reqs,
      src_bt_cols,
      dst_bt_cols,
      clear_block_table_tail,
      src_slot_mapping.data_ptr<int32_t>(),
      dst_slot_mapping.data_ptr<int32_t>(),
      src_kv_seq_lens.data_ptr<int32_t>(),
      dst_kv_seq_lens.data_ptr<int32_t>(),
      static_cast<int32_t>(query_width),
      src_sel_ptr,
      dst_sel_ptr,
      src_sel_i64,
      active_sel,
      cap_sel,
      gdn_r_src,
      gdn_w_src,
      gdn_a_src,
      gdn_reqs,
      gdn_cap,
      static_cast<int32_t>(gdn_width),
      gdn_r_dst,
      gdn_w_dst,
      gdn_init_dst,
      gdn_ckpt_r_dst,
      gdn_conv_i64_dst,
      gdn_conv_acc_dst,
      gdn_conv_i32_dst,
      gdn_ckpt_w_dst);
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

namespace {

template <int kThreads>
__global__ void musa_gather_rows_by_ptr_kernel(
    const int64_t* __restrict__ row_ptrs,
    uint8_t* __restrict__ out_bytes,
    int64_t row_bytes) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uintptr_t src_addr = static_cast<uintptr_t>(row_ptrs[r]);
  const uint8_t* src = reinterpret_cast<const uint8_t*>(src_addr);
  uint8_t* dst = out_bytes + r * row_bytes;
  if (((src_addr | reinterpret_cast<uintptr_t>(dst) |
        static_cast<uintptr_t>(row_bytes)) &
       15u) == 0u) {
    const int64_t vecs = row_bytes >> 4;
    const int4* src4 = reinterpret_cast<const int4*>(src);
    int4* dst4 = reinterpret_cast<int4*>(dst);
    for (int64_t i = tid; i < vecs; i += kThreads) {
      dst4[i] = src4[i];
    }
    return;
  }
  if (((src_addr | reinterpret_cast<uintptr_t>(dst) |
        static_cast<uintptr_t>(row_bytes)) &
       3u) == 0u) {
    const int64_t words = row_bytes >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = tid; i < words; i += kThreads) {
      dst32[i] = src32[i];
    }
    return;
  }
  for (int64_t i = tid; i < row_bytes; i += kThreads) {
    dst[i] = src[i];
  }
}

}  // namespace

void musa_gather_rows_by_ptr(const torch::Tensor& row_ptrs,
                             torch::Tensor& out,
                             int64_t row_bytes) {
  CHECK(row_ptrs.is_privateuseone() && row_ptrs.is_contiguous() &&
        row_ptrs.dim() == 1 && row_ptrs.scalar_type() == torch::kInt64);
  CHECK(out.is_privateuseone() && out.is_contiguous() && out.dim() == 2);
  const int64_t num_rows = row_ptrs.size(0);
  CHECK_EQ(out.size(0), num_rows);
  CHECK_GT(row_bytes, 0);
  CHECK_EQ(out.size(1) * static_cast<int64_t>(out.element_size()), row_bytes);
  if (num_rows == 0) {
    return;
  }
  const c10::musa::OptionalMUSAGuard device_guard(device_of(out));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  musa_gather_rows_by_ptr_kernel<256>
      <<<static_cast<uint32_t>(num_rows), 256, 0, stream>>>(
          row_ptrs.data_ptr<int64_t>(),
          static_cast<uint8_t*>(out.data_ptr()),
          row_bytes);
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

}  // namespace xllm::kernel::musa
