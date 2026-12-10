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
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <glog/logging.h>
#include <torch/cuda.h>

#include "core/kernels/musa/dit_rope.h"

namespace xllm::kernel::musa {
namespace {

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


constexpr int32_t kHeadDim = 128;
constexpr int32_t kNumHeads = 32;
constexpr int32_t kPairsPerHead = kHeadDim / 2;
constexpr int32_t kHeadsPerBlock = 4;
constexpr int32_t kThreads = kHeadsPerBlock * kPairsPerHead;

__device__ __forceinline__ __nv_bfloat162 rotate_pair(__nv_bfloat162 input,
                                                      float cosine,
                                                      float sine) {
  const float2 pair = __bfloat1622float2(input);
  // Match the reference's separate FP32 operations before the BF16 store.
  const float even =
      __fsub_rn(__fmul_rn(pair.x, cosine), __fmul_rn(pair.y, sine));
  const float odd =
      __fadd_rn(__fmul_rn(pair.x, sine), __fmul_rn(pair.y, cosine));
  return __floats2bfloat162_rn(even, odd);
}

__global__ void dit_interleaved_rope_kernel(
    const __nv_bfloat162* __restrict__ query,
    const __nv_bfloat162* __restrict__ key,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    __nv_bfloat162* __restrict__ query_out,
    __nv_bfloat162* __restrict__ key_out,
    int32_t heads,
    int64_t query_token_stride,
    int64_t key_token_stride,
    int64_t query_head_stride,
    int64_t key_head_stride) {
  const int64_t token = blockIdx.x;
  const int32_t head =
      blockIdx.y * kHeadsPerBlock + threadIdx.x / kPairsPerHead;
  const int32_t pair = threadIdx.x % kPairsPerHead;
  if (head >= heads) {
    return;
  }
  const float c = cosine[token * kPairsPerHead + pair];
  const float s = sine[token * kPairsPerHead + pair];
  const int64_t output = (token * heads + head) * kPairsPerHead + pair;
  const int64_t q =
      token * query_token_stride + head * query_head_stride + pair;
  const int64_t k = token * key_token_stride + head * key_head_stride + pair;
  query_out[output] = rotate_pair(query[q], c, s);
  key_out[output] = rotate_pair(key[k], c, s);
}

// 1 warp (32 lanes) per head (D=128 -> 4 BF16 = 8B = 2 RoPE pairs per lane).
// 8 warps (256 threads) per block; grid = (S, 12, B) covers all 96 = 3*32 QKV heads.
// Zero SMEM, zero __syncthreads(), 100% coalesced 8B loads & stores.
__global__ void __launch_bounds__(256, 4)
dit_fused_qkv_qknorm_rope_kv_kernel(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    __nv_bfloat16* __restrict__ q_dst,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int64_t seq_len,
    int64_t kv_len,
    int64_t kv_offset,
    int32_t num_heads,
    float eps) {
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(blockIdx.y) * 8 +
                       (static_cast<int32_t>(threadIdx.x) >> 5);
  if (warp >= 3 * num_heads) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t b = static_cast<int64_t>(blockIdx.z);

  const int32_t kind = warp / num_heads;       // 0=Q, 1=K, 2=V
  const int32_t head = warp - kind * num_heads;

  const int64_t src_base =
      (b * seq_len + s) * (static_cast<int64_t>(3) * num_heads * kHeadDim) +
      static_cast<int64_t>(kind) * (static_cast<int64_t>(num_heads) * kHeadDim) +
      static_cast<int64_t>(head) * kHeadDim;
  typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
  typedef float f32x4_t __attribute__((ext_vector_type(4)));

  const bf16x4_t raw =
      reinterpret_cast<const bf16x4_t*>(projected + src_base)[lane];

  if (kind == 2) {
    const int64_t v_base =
        ((b * num_heads + head) * kv_len + kv_offset + s) * kHeadDim;
    union { bf16x4_t v; uint64_t u; } box;
    box.v = raw;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(v_dst + v_base)[lane], box.u);
    return;
  }

  const f32x4_t fv = __builtin_convertvector(raw, f32x4_t);
  float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3];
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
  const f32x4_t wv = __builtin_convertvector(
      reinterpret_cast<const bf16x4_t*>(w_ptr)[lane], f32x4_t);
  const f32x4_t rv = (fv * inv_rms) * wv;

  const float2 c =
      reinterpret_cast<const float2*>(cosine + s * kPairsPerHead)[lane];
  const float2 sn =
      reinterpret_cast<const float2*>(sine + s * kPairsPerHead)[lane];

  const f32x4_t out_f = {
      rv[0] * c.x - rv[1] * sn.x,
      rv[0] * sn.x + rv[1] * c.x,
      rv[2] * c.y - rv[3] * sn.y,
      rv[2] * sn.y + rv[3] * c.y,
  };
  const bf16x4_t out_v = __builtin_convertvector(out_f, bf16x4_t);

  union { bf16x4_t v; uint64_t u; } out_box;
  out_box.v = out_v;
  if (kind == 0) {
    const int64_t q_base = ((b * num_heads + head) * seq_len + s) * kHeadDim;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(q_dst + q_base)[lane], out_box.u);
  } else {
    const int64_t k_base =
        ((b * num_heads + head) * kv_len + kv_offset + s) * kHeadDim;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(k_dst + k_base)[lane], out_box.u);
  }
}

// Wave 7: Token-tiled 128-bit single-head contiguous burst QKV+QKNorm+RoPE+KV.
// 16 threads/token (bf16x8_t = 128b), 16 tokens/CTA = 4 KiB contiguous writes per head!
template <int32_t TileT>
__global__ void __launch_bounds__(256, 4)
dit_fused_qkv_qknorm_rope_kv_tiled_kernel(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    __nv_bfloat16* __restrict__ q_dst,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int64_t seq_len,
    int64_t kv_len,
    int64_t kv_offset,
    int32_t num_heads,
    float eps) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  const int32_t hw = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t lane16 = static_cast<int32_t>(threadIdx.x) & 15;
  const int32_t kh = static_cast<int32_t>(blockIdx.y);
  const int32_t kind = kh / num_heads;
  const int32_t head = kh - kind * num_heads;
  const int64_t b = static_cast<int64_t>(blockIdx.z);
  const int64_t s_start = static_cast<int64_t>(blockIdx.x) * TileT;
  const int64_t tok_stride = static_cast<int64_t>(3) * num_heads * kHeadDim;
  const int64_t src_head_off =
      (b * seq_len) * tok_stride +
      static_cast<int64_t>(kind) * (static_cast<int64_t>(num_heads) * kHeadDim) +
      static_cast<int64_t>(head) * kHeadDim;

  if (kind == 2) {
    uint4* dst_base = reinterpret_cast<uint4*>(
        v_dst + ((b * num_heads + head) * kv_len + kv_offset) * kHeadDim);
    for (int32_t t = hw; t < TileT; t += 16) {
      const int64_t s = s_start + t;
      if (s < seq_len) {
        const uint4 raw = reinterpret_cast<const uint4*>(
            projected + src_head_off + s * tok_stride)[lane16];
        dst_base[s * 16 + lane16] = raw;
      }
    }
    return;
  }

  const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
  const f32x8_t wv = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(w_ptr)[lane16], f32x8_t);
  uint4* dst_base = (kind == 0)
      ? reinterpret_cast<uint4*>(
            q_dst + (b * num_heads + head) * seq_len * kHeadDim)
      : reinterpret_cast<uint4*>(
            k_dst + ((b * num_heads + head) * kv_len + kv_offset) * kHeadDim);

  for (int32_t t = hw; t < TileT; t += 16) {
    const int64_t s = s_start + t;
    if (s < seq_len) {
      const bf16x8_t raw = reinterpret_cast<const bf16x8_t*>(
          projected + src_head_off + s * tok_stride)[lane16];
      const f32x8_t fv = __builtin_convertvector(raw, f32x8_t);
      float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3] +
                 fv[4] * fv[4] + fv[5] * fv[5] + fv[6] * fv[6] + fv[7] * fv[7];
#pragma unroll
      for (int32_t off = 8; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      }
      const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
      f32x8_t rv;
      {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
        rv = (fv * inv_rms) * wv;
      }
      const float4 c =
          reinterpret_cast<const float4*>(cosine + s * kPairsPerHead)[lane16];
      const float4 sn =
          reinterpret_cast<const float4*>(sine + s * kPairsPerHead)[lane16];
      const f32x8_t out_f = {
          rv[0] * c.x - rv[1] * sn.x, rv[0] * sn.x + rv[1] * c.x,
          rv[2] * c.y - rv[3] * sn.y, rv[2] * sn.y + rv[3] * c.y,
          rv[4] * c.z - rv[5] * sn.z, rv[4] * sn.z + rv[5] * c.z,
          rv[6] * c.w - rv[7] * sn.w, rv[6] * sn.w + rv[7] * c.w,
      };
      union { bf16x8_t bv; uint4 uv; } box;
      box.bv = __builtin_convertvector(out_f, bf16x8_t);
      dst_base[s * 16 + lane16] = box.uv;
    }
  }
}

template <int32_t TileT>
__global__ void __launch_bounds__(256, 4)
dit_fused_qkv_qknorm_rope_kv_pair_tiled_kernel(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cos_pos,
    const float* __restrict__ sin_pos,
    const float* __restrict__ cos_neg,
    const float* __restrict__ sin_neg,
    __nv_bfloat16* __restrict__ q_dst,
    __nv_bfloat16* __restrict__ k_pos,
    __nv_bfloat16* __restrict__ v_pos,
    int64_t kv_len_pos,
    int64_t kv_offset_pos,
    __nv_bfloat16* __restrict__ k_neg,
    __nv_bfloat16* __restrict__ v_neg,
    int64_t kv_len_neg,
    int64_t kv_offset_neg,
    int64_t seq_len,
    int32_t num_heads,
    float eps) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  const int32_t hw = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t lane16 = static_cast<int32_t>(threadIdx.x) & 15;
  const int32_t kh = static_cast<int32_t>(blockIdx.y);
  const int32_t kind = kh / num_heads;
  const int32_t head = kh - kind * num_heads;
  const int64_t b = static_cast<int64_t>(blockIdx.z);
  const int64_t s_start = static_cast<int64_t>(blockIdx.x) * TileT;
  const int64_t tok_stride = static_cast<int64_t>(3) * num_heads * kHeadDim;
  const int64_t src_head_off =
      (b * seq_len) * tok_stride +
      static_cast<int64_t>(kind) * (static_cast<int64_t>(num_heads) * kHeadDim) +
      static_cast<int64_t>(head) * kHeadDim;
  const int64_t kv_len = (b == 0) ? kv_len_pos : kv_len_neg;
  const int64_t kv_off = (b == 0) ? kv_offset_pos : kv_offset_neg;

  if (kind == 2) {
    __nv_bfloat16* v_ptr = (b == 0) ? v_pos : v_neg;
    uint4* dst_base = reinterpret_cast<uint4*>(
        v_ptr + (static_cast<int64_t>(head) * kv_len + kv_off) * kHeadDim);
    for (int32_t t = hw; t < TileT; t += 16) {
      const int64_t s = s_start + t;
      if (s < seq_len) {
        const uint4 raw = reinterpret_cast<const uint4*>(
            projected + src_head_off + s * tok_stride)[lane16];
        dst_base[s * 16 + lane16] = raw;
      }
    }
    return;
  }

  const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
  const f32x8_t wv = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(w_ptr)[lane16], f32x8_t);
  const float* cos_ptr = (b == 0) ? cos_pos : cos_neg;
  const float* sin_ptr = (b == 0) ? sin_pos : sin_neg;
  uint4* dst_base = (kind == 0)
      ? reinterpret_cast<uint4*>(
            q_dst + (b * num_heads + head) * seq_len * kHeadDim)
      : reinterpret_cast<uint4*>(
            ((b == 0) ? k_pos : k_neg) +
            (static_cast<int64_t>(head) * kv_len + kv_off) * kHeadDim);

  for (int32_t t = hw; t < TileT; t += 16) {
    const int64_t s = s_start + t;
    if (s < seq_len) {
      const bf16x8_t raw = reinterpret_cast<const bf16x8_t*>(
          projected + src_head_off + s * tok_stride)[lane16];
      const f32x8_t fv = __builtin_convertvector(raw, f32x8_t);
      float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3] +
                 fv[4] * fv[4] + fv[5] * fv[5] + fv[6] * fv[6] + fv[7] * fv[7];
#pragma unroll
      for (int32_t off = 8; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      }
      const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
      f32x8_t rv;
      {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
        rv = (fv * inv_rms) * wv;
      }
      const float4 c =
          reinterpret_cast<const float4*>(cos_ptr + s * kPairsPerHead)[lane16];
      const float4 sn =
          reinterpret_cast<const float4*>(sin_ptr + s * kPairsPerHead)[lane16];
      const f32x8_t out_f = {
          rv[0] * c.x - rv[1] * sn.x, rv[0] * sn.x + rv[1] * c.x,
          rv[2] * c.y - rv[3] * sn.y, rv[2] * sn.y + rv[3] * c.y,
          rv[4] * c.z - rv[5] * sn.z, rv[4] * sn.z + rv[5] * c.z,
          rv[6] * c.w - rv[7] * sn.w, rv[6] * sn.w + rv[7] * c.w,
      };
      union { bf16x8_t bv; uint4 uv; } box;
      box.bv = __builtin_convertvector(out_f, bf16x8_t);
      dst_base[s * 16 + lane16] = box.uv;
    }
  }
}


__global__ void dit_fused_qkv_qknorm_rope_kv_pair_kernel(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cos_pos,
    const float* __restrict__ sin_pos,
    const float* __restrict__ cos_neg,
    const float* __restrict__ sin_neg,
    __nv_bfloat16* __restrict__ q_dst,
    __nv_bfloat16* __restrict__ k_pos,
    __nv_bfloat16* __restrict__ v_pos,
    int64_t kv_len_pos,
    int64_t kv_offset_pos,
    __nv_bfloat16* __restrict__ k_neg,
    __nv_bfloat16* __restrict__ v_neg,
    int64_t kv_len_neg,
    int64_t kv_offset_neg,
    int64_t seq_len,
    int32_t num_heads,
    float eps) {
  typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
  typedef float f32x4_t __attribute__((ext_vector_type(4)));

  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(blockIdx.y) * 8 +
                       (static_cast<int32_t>(threadIdx.x) >> 5);
  if (warp >= 3 * num_heads) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t b = static_cast<int64_t>(blockIdx.z);  // 0=pos, 1=neg

  const int32_t kind = warp / num_heads;
  const int32_t head = warp - kind * num_heads;

  const int64_t src_base =
      (b * seq_len + s) * (static_cast<int64_t>(3) * num_heads * kHeadDim) +
      static_cast<int64_t>(kind) * (static_cast<int64_t>(num_heads) * kHeadDim) +
      static_cast<int64_t>(head) * kHeadDim;
  const bf16x4_t raw =
      reinterpret_cast<const bf16x4_t*>(projected + src_base)[lane];

  const int64_t kv_len = (b == 0) ? kv_len_pos : kv_len_neg;
  const int64_t kv_off = (b == 0) ? kv_offset_pos : kv_offset_neg;

  if (kind == 2) {
    __nv_bfloat16* v_ptr = (b == 0) ? v_pos : v_neg;
    const int64_t v_base =
        (static_cast<int64_t>(head) * kv_len + kv_off + s) * kHeadDim;
    union { bf16x4_t v; uint64_t u; } box;
    box.v = raw;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(v_ptr + v_base)[lane], box.u);
    return;
  }

  const f32x4_t fv = __builtin_convertvector(raw, f32x4_t);
  float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3];
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
  const f32x4_t wv = __builtin_convertvector(
      reinterpret_cast<const bf16x4_t*>(w_ptr)[lane], f32x4_t);
  const f32x4_t rv = (fv * inv_rms) * wv;

  const float* cos_ptr = (b == 0) ? cos_pos : cos_neg;
  const float* sin_ptr = (b == 0) ? sin_pos : sin_neg;
  const float2 c =
      reinterpret_cast<const float2*>(cos_ptr + s * kPairsPerHead)[lane];
  const float2 sn =
      reinterpret_cast<const float2*>(sin_ptr + s * kPairsPerHead)[lane];

  const f32x4_t out_f = {
      rv[0] * c.x - rv[1] * sn.x,
      rv[0] * sn.x + rv[1] * c.x,
      rv[2] * c.y - rv[3] * sn.y,
      rv[2] * sn.y + rv[3] * c.y,
  };
  const bf16x4_t out_v = __builtin_convertvector(out_f, bf16x4_t);
  union { bf16x4_t v; uint64_t u; } out_box;
  out_box.v = out_v;

  if (kind == 0) {
    const int64_t q_base = ((b * num_heads + head) * seq_len + s) * kHeadDim;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(q_dst + q_base)[lane], out_box.u);
  } else {
    __nv_bfloat16* k_ptr = (b == 0) ? k_pos : k_neg;
    const int64_t k_base =
        (static_cast<int64_t>(head) * kv_len + kv_off + s) * kHeadDim;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(k_ptr + k_base)[lane], out_box.u);
  }
}


// Wave 3A: 1 warp (32 lanes) per head; grid = (S_loc, 12, 1), block = 256.
// Writes directly to [P, 3, H_loc, S_loc, 128] for a single packed All-to-All.
__global__ void __launch_bounds__(256, 4)
dit_fused_qkv_qknorm_rope_sp_pack_kernel(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    __nv_bfloat16* __restrict__ send_buf,
    int64_t s_loc,
    int32_t num_heads,
    int32_t h_loc,
    float eps) {
  typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
  typedef float f32x4_t __attribute__((ext_vector_type(4)));

  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(blockIdx.y) * 8 +
                       (static_cast<int32_t>(threadIdx.x) >> 5);
  if (warp >= 3 * num_heads) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

  const int32_t kind = warp / num_heads;       // 0=Q, 1=K, 2=V
  const int32_t head = warp - kind * num_heads;
  const int32_t dst_rank = head / h_loc;
  const int32_t local_head = head - dst_rank * h_loc;

  const int64_t src_base =
      s * (static_cast<int64_t>(3) * num_heads * kHeadDim) +
      static_cast<int64_t>(kind) * (static_cast<int64_t>(num_heads) * kHeadDim) +
      static_cast<int64_t>(head) * kHeadDim;
  const bf16x4_t raw =
      reinterpret_cast<const bf16x4_t*>(projected + src_base)[lane];

  const int64_t dst_base =
      (((static_cast<int64_t>(dst_rank) * 3 + kind) * h_loc + local_head) *
           s_loc +
       s) *
      kHeadDim;

  if (kind == 2) {
    union { bf16x4_t v; uint64_t u; } box;
    box.v = raw;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(send_buf + dst_base)[lane],
                      box.u);
    return;
  }

  const f32x4_t fv = __builtin_convertvector(raw, f32x4_t);
  float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3];
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
  const f32x4_t wv = __builtin_convertvector(
      reinterpret_cast<const bf16x4_t*>(w_ptr)[lane], f32x4_t);
  const f32x4_t rv = (fv * inv_rms) * wv;

  const float2 c =
      reinterpret_cast<const float2*>(cosine + s * kPairsPerHead)[lane];
  const float2 sn =
      reinterpret_cast<const float2*>(sine + s * kPairsPerHead)[lane];

  const f32x4_t out_f = {
      rv[0] * c.x - rv[1] * sn.x,
      rv[0] * sn.x + rv[1] * c.x,
      rv[2] * c.y - rv[3] * sn.y,
      rv[2] * sn.y + rv[3] * c.y,
  };
  const bf16x4_t out_v = __builtin_convertvector(out_f, bf16x4_t);
  union { bf16x4_t v; uint64_t u; } out_box;
  out_box.v = out_v;
  store_b64_slc_new(&reinterpret_cast<uint64_t*>(send_buf + dst_base)[lane],
                    out_box.u);
}

// Wave 3A: 16 tokens/block x 16 threads/token (each thread copies 16B = 8 BF16).
// grid = ((S_loc + 15) / 16, 3 * H_loc, P), block = 256.
__global__ void dit_sp_unpack_qkv_to_kvcache_kernel(
    const uint4* __restrict__ recv_buf,
    uint4* __restrict__ q_dst,
    uint4* __restrict__ k_dst,
    uint4* __restrict__ v_dst,
    int64_t s_loc,
    int64_t s_tot,
    int64_t kv_len,
    int64_t kv_offset,
    int32_t h_loc) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec_lane = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t s = static_cast<int64_t>(blockIdx.x) * 16 + tok_in_blk;
  if (s >= s_loc) {
    return;
  }
  const int32_t kh = static_cast<int32_t>(blockIdx.y);
  const int32_t kind = kh / h_loc;
  const int32_t h = kh - kind * h_loc;
  const int64_t src_rank = static_cast<int64_t>(blockIdx.z);

  const int64_t src_tok =
      ((src_rank * 3 + kind) * h_loc + h) * s_loc + s;
  const uint4 val = recv_buf[src_tok * 16 + vec_lane];
  const int64_t s_global = src_rank * s_loc + s;
  if (kind == 0) {
    const int64_t q_tok = static_cast<int64_t>(h) * s_tot + s_global;
    q_dst[q_tok * 16 + vec_lane] = val;
  } else if (kind == 1) {
    const int64_t k_tok =
        static_cast<int64_t>(h) * kv_len + kv_offset + s_global;
    k_dst[k_tok * 16 + vec_lane] = val;
  } else {
    const int64_t v_tok =
        static_cast<int64_t>(h) * kv_len + kv_offset + s_global;
    v_dst[v_tok * 16 + vec_lane] = val;
  }
}

// Wave 3A: 16 tokens/block x 16 threads/token (16B = 8 BF16 per thread).
// grid = ((S_loc + 15) / 16, H_loc, P), block = 256.
__global__ void dit_sp_pack_attn_out_kernel(
    const uint4* __restrict__ attn_out,
    uint4* __restrict__ send_out,
    int64_t s_loc,
    int32_t h_loc,
    int64_t stride_h_u4,
    int64_t stride_s_u4) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec_lane = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t s = static_cast<int64_t>(blockIdx.x) * 16 + tok_in_blk;
  if (s >= s_loc) {
    return;
  }
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int64_t dst_rank = static_cast<int64_t>(blockIdx.z);
  const int64_t s_global = dst_rank * s_loc + s;

  const uint4 val =
      attn_out[static_cast<int64_t>(h) * stride_h_u4 + s_global * stride_s_u4 +
               vec_lane];
  const int64_t dst_tok = (dst_rank * h_loc + h) * s_loc + s;
  send_out[dst_tok * 16 + vec_lane] = val;
}

constexpr int32_t kSpIpcBlocks = 60;
constexpr int32_t kSpIpcThreads = 512;
constexpr int32_t kSpIpcMaxRanks = 16;

struct SpIpcSignal {
  alignas(128) uint32_t start[kSpIpcBlocks][kSpIpcMaxRanks];
  alignas(128) uint32_t end[kSpIpcBlocks][kSpIpcMaxRanks];
  alignas(128) uint32_t flag[kSpIpcBlocks];
  alignas(128) uint32_t phase[4][kSpIpcBlocks][kSpIpcMaxRanks];
  alignas(128) uint32_t phase_flag[4][kSpIpcBlocks];
  // Wave 6 Track 1 V2 single-leader / NO_CFI barrier slots:
  alignas(128) uint32_t v2_arrive[4];
  alignas(128) uint32_t v2_peer_flag[4][kSpIpcMaxRanks];
  alignas(128) uint32_t v2_flag[4];
};
static_assert(sizeof(SpIpcSignal) <= 65536, "SpIpcSignal exceeds 64KiB alloc");

struct SpIpcPeerTable {
  const uint4* staging[kSpIpcMaxRanks];
  SpIpcSignal* signals[kSpIpcMaxRanks];
};

__device__ __forceinline__ uint32_t sp_ipc_barrier_start_release(
    const SpIpcPeerTable& peers,
    SpIpcSignal* self_sg,
    int32_t rank,
    int32_t sp_size) {
  __syncthreads();
  const uint32_t flag = self_sg->flag[blockIdx.x] + 1u;
  if (static_cast<int32_t>(threadIdx.x) < sp_size) {
    flushInv_byp();
    volatile_store(
        flag,
        &peers.signals[threadIdx.x]->start[blockIdx.x][rank]);
    while (volatile_load(&self_sg->start[blockIdx.x][threadIdx.x]) != flag) {}
    flushInv_byp();
  }
  __syncthreads();
  return flag;
}

__device__ __forceinline__ void sp_ipc_barrier_end(
    const SpIpcPeerTable& peers,
    SpIpcSignal* self_sg,
    int32_t rank,
    int32_t sp_size,
    uint32_t start_flag) {
  __syncthreads();
  const uint32_t end_flag = start_flag + 1u;
  if (static_cast<int32_t>(threadIdx.x) < sp_size) {
    flushInv_byp();
    volatile_store(
        end_flag,
        &peers.signals[threadIdx.x]->end[blockIdx.x][rank]);
    while (volatile_load(&self_sg->end[blockIdx.x][threadIdx.x]) != end_flag) {}
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self_sg->flag[blockIdx.x] = end_flag;
  }
}

template <int32_t P>
__global__ void __launch_bounds__(512, 1)
dit_sp_ipc_pull_unpack_qkv_kernel(
    SpIpcPeerTable peers,
    uint4* __restrict__ q_dst,
    uint4* __restrict__ k_dst,
    uint4* __restrict__ v_dst,
    int32_t rank,
    int64_t s_loc,
    int64_t s_tot,
    int64_t kv_len,
    int64_t kv_offset,
    int32_t h_loc) {
  // Single alternating barrier (slot 0 uses start[]): race-free because every
  // QKV pull is followed by AttnOut slot-1 end[] barrier before next QKV write.
  SpIpcSignal* self_sg = peers.signals[rank];
  const uint32_t sflag = sp_ipc_barrier_start_release(peers, self_sg, rank, P);
  if (threadIdx.x == 0) {
    self_sg->flag[blockIdx.x] = sflag;
  }

  const int64_t per_head = s_loc * 16;
  const int64_t per_kind = static_cast<int64_t>(h_loc) * per_head;
  const int64_t elems_per_peer = 3 * per_kind;

  const uint4* src_ptrs[P];
  int32_t peer_ids[P];
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    const int32_t p = (rank + i) % P;
    peer_ids[i] = p;
    src_ptrs[i] = peers.staging[p] + static_cast<int64_t>(rank) * elems_per_peer;
  }

  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx = tid; idx < elems_per_peer; idx += stride) {
    const int64_t kind = idx / per_kind;
    const int64_t rem1 = idx - kind * per_kind;
    const int64_t h = rem1 / per_head;
    const int64_t rem2 = rem1 - h * per_head;
    const int64_t s = rem2 >> 4;
    const int64_t vec = rem2 & 15;

    uint4* dst_base;
    if (kind == 0) {
      dst_base = q_dst + (h * s_tot + s) * 16 + vec;
    } else if (kind == 1) {
      dst_base = k_dst + (h * kv_len + kv_offset + s) * 16 + vec;
    } else {
      dst_base = v_dst + (h * kv_len + kv_offset + s) * 16 + vec;
    }

    uint4 vals[P];
#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      vals[i] = src_ptrs[i][idx];
    }
#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      dst_base[static_cast<int64_t>(peer_ids[i]) * per_head] = vals[i];
    }
  }
}

template <int32_t P>
__global__ void __launch_bounds__(512, 1)
dit_sp_ipc_pull_attn_out_bshd_kernel(
    SpIpcPeerTable peers,
    uint4* __restrict__ out_bshd,
    int32_t rank,
    int64_t s_loc,
    int32_t h_loc) {
  // Single alternating barrier (slot 1 uses end[]).
  SpIpcSignal* self_sg = peers.signals[rank];
  __syncthreads();
  const uint32_t flag = self_sg->flag[blockIdx.x] + 1u;
  if (static_cast<int32_t>(threadIdx.x) < P) {
    flushInv_byp();
    volatile_store(flag, &peers.signals[threadIdx.x]->end[blockIdx.x][rank]);
    while (volatile_load(&self_sg->end[blockIdx.x][threadIdx.x]) != flag) {}
    flushInv_byp();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self_sg->flag[blockIdx.x] = flag;
  }

  const int64_t per_head = s_loc * 16;
  const int64_t elems_per_peer = static_cast<int64_t>(h_loc) * per_head;
  const int64_t total_heads = static_cast<int64_t>(P) * h_loc;

  const uint4* src_ptrs[P];
  int32_t peer_head_base[P];
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    const int32_t p = (rank + i) % P;
    peer_head_base[i] = p * h_loc;
    src_ptrs[i] = peers.staging[p] + static_cast<int64_t>(rank) * elems_per_peer;
  }

  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx = tid; idx < elems_per_peer; idx += stride) {
    const int64_t h = idx / per_head;
    const int64_t rem = idx - h * per_head;
    const int64_t s = rem >> 4;
    const int64_t vec = rem & 15;
    const int64_t row_base = s * total_heads + h;

#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      const uint4 val = src_ptrs[i][idx];
      out_bshd[(row_base + peer_head_base[i]) * 16 + vec] = val;
    }
  }
}

struct SpIpcWritePeers {
  __nv_bfloat16* staging[kSpIpcMaxRanks];
};

struct SpIpcSignalPeers {
  SpIpcSignal* signals[kSpIpcMaxRanks];
};

// Single alternating barrier: Slot=0 uses start[], Slot=1 uses end[].
template <int32_t P, int32_t Slot>
__device__ __forceinline__ void sp_ipc_single_barrier_release(
    const SpIpcSignalPeers& sigs,
    int32_t rank) {
  __syncthreads();
  SpIpcSignal* self_sg = sigs.signals[rank];
  const uint32_t flag = self_sg->flag[blockIdx.x] + 1u;
  if (static_cast<int32_t>(threadIdx.x) < P) {
    flushInv_byp();
    if constexpr (Slot == 0) {
      volatile_store(flag, &sigs.signals[threadIdx.x]->start[blockIdx.x][rank]);
      while (volatile_load(&self_sg->start[blockIdx.x][threadIdx.x]) != flag) {}
    } else {
      volatile_store(flag, &sigs.signals[threadIdx.x]->end[blockIdx.x][rank]);
      while (volatile_load(&self_sg->end[blockIdx.x][threadIdx.x]) != flag) {}
    }
    flushInv_byp();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self_sg->flag[blockIdx.x] = flag;
  }
}

// Wave 3B: Fused QKV+QKNorm+RoPE -> Direct MTLink P2P PUSH to peer slot-0!
__global__ void __launch_bounds__(256, 4)
dit_fused_qkv_qknorm_rope_sp_push_kernel(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    SpIpcWritePeers peer_dst,
    int32_t rank,
    int64_t s_loc,
    int32_t num_heads,
    int32_t h_loc,
    float eps) {
  typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
  typedef float f32x4_t __attribute__((ext_vector_type(4)));

  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(blockIdx.y) * 8 +
                       (static_cast<int32_t>(threadIdx.x) >> 5);
  if (warp >= 3 * num_heads) {
    return;
  }
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;

  const int32_t kind = warp / num_heads;       // 0=Q, 1=K, 2=V
  const int32_t head = warp - kind * num_heads;
  const int32_t dst_rank = head / h_loc;
  const int32_t local_head = head - dst_rank * h_loc;

  const int64_t src_base =
      s * (static_cast<int64_t>(3) * num_heads * kHeadDim) +
      static_cast<int64_t>(kind) * (static_cast<int64_t>(num_heads) * kHeadDim) +
      static_cast<int64_t>(head) * kHeadDim;
  const bf16x4_t raw =
      reinterpret_cast<const bf16x4_t*>(projected + src_base)[lane];

  const int64_t dst_base =
      (((static_cast<int64_t>(rank) * 3 + kind) * h_loc + local_head) *
           s_loc +
       s) *
      kHeadDim;
  bf16x4_t* dst_ptr = reinterpret_cast<bf16x4_t*>(peer_dst.staging[dst_rank] + dst_base);

  if (kind == 2) {
    dst_ptr[lane] = raw;
    return;
  }

  const f32x4_t fv = __builtin_convertvector(raw, f32x4_t);
  float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3];
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
  const f32x4_t wv = __builtin_convertvector(
      reinterpret_cast<const bf16x4_t*>(w_ptr)[lane], f32x4_t);
  const f32x4_t rv = (fv * inv_rms) * wv;

  const float2 c =
      reinterpret_cast<const float2*>(cosine + s * kPairsPerHead)[lane];
  const float2 sn =
      reinterpret_cast<const float2*>(sine + s * kPairsPerHead)[lane];

  const f32x4_t out_f = {
      rv[0] * c.x - rv[1] * sn.x,
      rv[0] * sn.x + rv[1] * c.x,
      rv[2] * c.y - rv[3] * sn.y,
      rv[2] * sn.y + rv[3] * c.y,
  };
  dst_ptr[lane] = __builtin_convertvector(out_f, bf16x4_t);
}

// 1-barrier local HBM unpack of pushed QKV slot-0 -> q_dst, k_dst, v_dst.
template <int32_t P>
__global__ void __launch_bounds__(1024, 1)
dit_sp_ipc_unpack_local_qkv_kernel(
    SpIpcSignalPeers sigs,
    const uint4* __restrict__ local_staging,
    uint4* __restrict__ q_dst,
    uint4* __restrict__ k_dst,
    uint4* __restrict__ v_dst,
    int32_t rank,
    int64_t s_loc,
    int64_t s_tot,
    int64_t kv_len,
    int64_t kv_offset,
    int32_t h_loc) {
  sp_ipc_single_barrier_release<P, 0>(sigs, rank);

  const int64_t per_head = s_loc * 16;
  const int64_t per_kind = static_cast<int64_t>(h_loc) * per_head;
  const int64_t elems_per_src = 3 * per_kind;
  const int64_t total_elems = static_cast<int64_t>(P) * elems_per_src;

  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx = tid; idx < total_elems; idx += stride) {
    const int64_t src_rank = idx / elems_per_src;
    const int64_t r0 = idx - src_rank * elems_per_src;
    const int64_t kind = r0 / per_kind;
    const int64_t r1 = r0 - kind * per_kind;
    const int64_t h = r1 / per_head;
    const int64_t r2 = r1 - h * per_head;
    const int64_t s = r2 >> 4;
    const int64_t vec = r2 & 15;

    const uint4 val = local_staging[idx];
    const int64_t s_global = src_rank * s_loc + s;
    if (kind == 0) {
      q_dst[(h * s_tot + s_global) * 16 + vec] = val;
    } else if (kind == 1) {
      k_dst[(h * kv_len + kv_offset + s_global) * 16 + vec] = val;
    } else {
      v_dst[(h * kv_len + kv_offset + s_global) * 16 + vec] = val;
    }
  }
}

// Wave 3B: Direct MTLink P2P PUSH of attn_out to peer slot-1!
__global__ void dit_sp_pack_attn_out_push_kernel(
    const uint4* __restrict__ attn_out,
    SpIpcWritePeers peer_dst_slot1,
    int32_t rank,
    int64_t s_loc,
    int32_t h_loc,
    int64_t stride_h_u4,
    int64_t stride_s_u4) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec_lane = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t s = static_cast<int64_t>(blockIdx.x) * 16 + tok_in_blk;
  if (s >= s_loc) {
    return;
  }
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int64_t dst_rank = static_cast<int64_t>(blockIdx.z);
  const int64_t s_global = dst_rank * s_loc + s;

  const uint4 val =
      attn_out[static_cast<int64_t>(h) * stride_h_u4 + s_global * stride_s_u4 +
               vec_lane];
  const int64_t dst_tok = (static_cast<int64_t>(rank) * h_loc + h) * s_loc + s;
  reinterpret_cast<uint4*>(peer_dst_slot1.staging[dst_rank])[dst_tok * 16 + vec_lane] =
      val;
}

// 1-barrier local HBM unpack of pushed attn_out slot-1 -> direct BSHD!
template <int32_t P>
__global__ void __launch_bounds__(1024, 1)
dit_sp_ipc_unpack_local_attn_out_bshd_kernel(
    SpIpcSignalPeers sigs,
    const uint4* __restrict__ local_staging_slot1,
    uint4* __restrict__ out_bshd,
    int32_t rank,
    int64_t s_loc,
    int32_t h_loc) {
  sp_ipc_single_barrier_release<P, 1>(sigs, rank);

  const int64_t per_head = s_loc * 16;
  const int64_t elems_per_src = static_cast<int64_t>(h_loc) * per_head;
  const int64_t total_elems = static_cast<int64_t>(P) * elems_per_src;
  const int64_t total_heads = static_cast<int64_t>(P) * h_loc;

  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx = tid; idx < total_elems; idx += stride) {
    const int64_t src_rank = idx / elems_per_src;
    const int64_t r0 = idx - src_rank * elems_per_src;
    const int64_t h = r0 / per_head;
    const int64_t r1 = r0 - h * per_head;
    const int64_t s = r1 >> 4;
    const int64_t vec = r1 & 15;
    const int64_t global_h = src_rank * h_loc + h;

    out_bshd[(s * total_heads + global_h) * 16 + vec] = local_staging_slot1[idx];
  }
}

// ---------------------------------------------------------------------------
// Wave 3B: 2D Spatial Sparse Attention Kernels for 2048x2048 (128x128 grid)
// ---------------------------------------------------------------------------

// Mode 1: 2x2 Uniform Spatial KV-Pooling (1 kernel, S_kv = prefix + 4096).
// grid = ((prefix + 4096 + 7) / 8, 2 * H_loc), block = 128 (8 tokens x 16 vec8).
__global__ void dit_2d_pool2x2_kv_kernel(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int64_t prefix,
    int64_t src_kv_len,
    int32_t h_loc) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t out_tok = static_cast<int64_t>(blockIdx.x) * 8 + tok_in_blk;
  const int64_t dst_kv_len = prefix + 4096;
  if (out_tok >= dst_kv_len) {
    return;
  }
  const int32_t yh = static_cast<int32_t>(blockIdx.y);
  const bool is_v = yh >= h_loc;
  const int32_t h = is_v ? (yh - h_loc) : yh;
  const bf16x8_t* src = reinterpret_cast<const bf16x8_t*>(is_v ? v_src : k_src) +
                        static_cast<int64_t>(h) * src_kv_len * 16;
  bf16x8_t* dst = reinterpret_cast<bf16x8_t*>(is_v ? v_dst : k_dst) +
                  static_cast<int64_t>(h) * dst_kv_len * 16;

  if (out_tok < prefix) {
    dst[out_tok * 16 + vec] = src[out_tok * 16 + vec];
    return;
  }
  // Exact 2x2 strided point-sampling (preserves 100% intact 2D RoPE phase;
  // avg-pooling post-RoPE keys causes destructive cos/sin phase cancellation!).
  const int64_t p_idx = out_tok - prefix;  // 0..4095 (64x64 grid)
  const int64_t pr = p_idx >> 6;           // 0..63
  const int64_t pc = p_idx & 63;           // 0..63
  const int64_t r0 = pr << 1;
  const int64_t c0 = pc << 1;
  const int64_t base0 = prefix + r0 * 128 + c0;
  dst[out_tok * 16 + vec] = src[base0 * 16 + vec];
}

// Mode 2/3/4 helper: 4x4 avg-pool [1, H_loc, 128x128, 128] -> [2, H_loc, 1024, 128].
// grid = (128, 2 * H_loc), block = 128 (8 cells x 16 vec8).
__global__ void dit_2d_pool4x4_kv_kernel(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    __nv_bfloat16* __restrict__ k_pool,
    __nv_bfloat16* __restrict__ v_pool,
    int64_t prefix,
    int64_t src_kv_len,
    int32_t h_loc) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  const int32_t cell_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t cell = static_cast<int64_t>(blockIdx.x) * 8 + cell_in_blk;
  if (cell >= 1024) {
    return;
  }
  const int32_t yh = static_cast<int32_t>(blockIdx.y);
  const bool is_v = yh >= h_loc;
  const int32_t h = is_v ? (yh - h_loc) : yh;
  const bf16x8_t* src = reinterpret_cast<const bf16x8_t*>(is_v ? v_src : k_src) +
                        (static_cast<int64_t>(h) * src_kv_len + prefix) * 16;
  bf16x8_t* dst = reinterpret_cast<bf16x8_t*>(is_v ? v_pool : k_pool) +
                  static_cast<int64_t>(h) * 1024 * 16;

  const int64_t gr = cell >> 5;  // 0..31
  const int64_t gc = cell & 31;  // 0..31
  const int64_t r0 = gr << 2;
  const int64_t c0 = gc << 2;

  f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int32_t dr = 0; dr < 4; ++dr) {
    const int64_t row_off = (r0 + dr) * 128 + c0;
#pragma unroll
    for (int32_t dc = 0; dc < 4; ++dc) {
      acc = acc + __builtin_convertvector(src[(row_off + dc) * 16 + vec], f32x8_t);
    }
  }
  dst[cell * 16 + vec] = __builtin_convertvector(acc * (1.0f / 16.0f), bf16x8_t);
}

// Pack Q [1, H_loc, 16384, 128] -> q_tiles [16, H_loc, 1024, 128].
__global__ void dit_2d_sparse_pack_q_kernel(
    const uint4* __restrict__ q_src,
    uint4* __restrict__ q_tiles,
    int32_t h_loc) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec = static_cast<int32_t>(threadIdx.x) & 15;
  const int32_t lt = static_cast<int32_t>(blockIdx.x) * 16 + tok_in_blk;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tile = static_cast<int32_t>(blockIdx.z);
  const int32_t tr = tile >> 2;
  const int32_t tc = tile & 3;
  const int32_t row = tr * 32 + (lt >> 5);
  const int32_t col = tc * 32 + (lt & 31);
  const int64_t s = static_cast<int64_t>(row) * 128 + col;
  q_tiles[((static_cast<int64_t>(tile) * h_loc + h) * 1024 + lt) * 16 + vec] =
      q_src[(static_cast<int64_t>(h) * 16384 + s) * 16 + vec];
}

// Pack K and V [1, H_loc, prefix+16384, 128] -> k_tiles/v_tiles [16, H_loc, s_kv, 128]:
// prefix + exact win*win local halo + exact strided global (stride=4 or 2, ZERO RoPE cancellation!).
__global__ void dit_2d_sparse_pack_kv_kernel(
    const uint4* __restrict__ k_src,
    const uint4* __restrict__ v_src,
    uint4* __restrict__ k_tiles,
    uint4* __restrict__ v_tiles,
    int64_t prefix,
    int64_t src_kv_len,
    int64_t dst_kv_len,
    int32_t h_loc,
    int32_t win,
    int32_t halo,
    int32_t g_stride_shift) {  // 2 for 4x4 stride (grid=32), 1 for 2x2 stride (grid=64)
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 16 + tok_in_blk;
  if (idx >= dst_kv_len) {
    return;
  }
  const int32_t yh = static_cast<int32_t>(blockIdx.y);
  const bool is_v = yh >= h_loc;
  const int32_t h = is_v ? (yh - h_loc) : yh;
  const int32_t tile = static_cast<int32_t>(blockIdx.z);
  const int32_t tr = tile >> 2;
  const int32_t tc = tile & 3;
  const int32_t max_r0 = 128 - win;
  const int32_t r0 = max(0, min(tr * 32 - halo, max_r0));
  const int32_t c0 = max(0, min(tc * 32 - halo, max_r0));

  const uint4* src = is_v ? v_src : k_src;
  uint4* dst = is_v ? v_tiles : k_tiles;

  uint4 val;
  const int64_t local_cnt = static_cast<int64_t>(win) * win;
  if (idx < prefix) {
    val = src[(static_cast<int64_t>(h) * src_kv_len + idx) * 16 + vec];
  } else if (idx < prefix + local_cnt) {
    const int32_t l = static_cast<int32_t>(idx - prefix);
    const int32_t lr = l / win;
    const int32_t lc = l - lr * win;
    const int64_t s = static_cast<int64_t>(r0 + lr) * 128 + (c0 + lc);
    val = src[(static_cast<int64_t>(h) * src_kv_len + prefix + s) * 16 + vec];
  } else {
    const int32_t g_idx = static_cast<int32_t>(idx - prefix - local_cnt);
    const int32_t g_dim = 128 >> g_stride_shift;  // 32 or 64
    const int32_t g_dim_shift = 7 - g_stride_shift;  // 5 or 6
    const int32_t g_dim_mask = g_dim - 1;
    const int32_t pr0 = r0 >> g_stride_shift;
    const int32_t pc0 = c0 >> g_stride_shift;
    const int32_t pwin = win >> g_stride_shift;
    const int32_t top_cnt = pr0 * g_dim;
    const int32_t mid_row_w = g_dim - pwin;
    const int32_t mid_cnt = pwin * mid_row_w;
    int32_t gr, gc;
    if (g_idx < top_cnt) {
      gr = g_idx >> g_dim_shift;
      gc = g_idx & g_dim_mask;
    } else if (g_idx < top_cnt + mid_cnt) {
      const int32_t m = g_idx - top_cnt;
      const int32_t mr = m / mid_row_w;
      const int32_t mc = m - mr * mid_row_w;
      gr = pr0 + mr;
      gc = (mc < pc0) ? mc : (mc + pwin);
    } else {
      const int32_t b = g_idx - top_cnt - mid_cnt;
      gr = pr0 + pwin + (b >> g_dim_shift);
      gc = b & g_dim_mask;
    }
    // Sample center-ish exact token in each global cell (100% intact 2D RoPE!)
    const int32_t off = (g_stride_shift == 2) ? 1 : 0;
    const int32_t row = (gr << g_stride_shift) + off;
    const int32_t col = (gc << g_stride_shift) + off;
    const int64_t s = static_cast<int64_t>(row) * 128 + col;
    val = src[(static_cast<int64_t>(h) * src_kv_len + prefix + s) * 16 + vec];
  }

  dst[((static_cast<int64_t>(tile) * h_loc + h) * dst_kv_len + idx) * 16 + vec] =
      val;
}

// Unpack out_tiles [16, H_loc, 1024, 128] -> out [1, H_loc, 16384, 128].
__global__ void dit_2d_sparse_unpack_out_kernel(
    const uint4* __restrict__ out_tiles,
    uint4* __restrict__ out_full,
    int32_t h_loc,
    int64_t stride_b_u4,
    int64_t stride_h_u4,
    int64_t stride_s_u4) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec = static_cast<int32_t>(threadIdx.x) & 15;
  const int32_t lt = static_cast<int32_t>(blockIdx.x) * 16 + tok_in_blk;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tile = static_cast<int32_t>(blockIdx.z);
  const int32_t tr = tile >> 2;
  const int32_t tc = tile & 3;
  const int32_t row = tr * 32 + (lt >> 5);
  const int32_t col = tc * 32 + (lt & 31);
  const int64_t s = static_cast<int64_t>(row) * 128 + col;
  const uint4 val =
      out_tiles[static_cast<int64_t>(tile) * stride_b_u4 +
                static_cast<int64_t>(h) * stride_h_u4 +
                static_cast<int64_t>(lt) * stride_s_u4 + vec];
  out_full[(static_cast<int64_t>(h) * 16384 + s) * 16 + vec] = val;
}


// ---------------------------------------------------------------------------
// Wave 4A: Zero-Unpack Direct-Push SP IPC + 4-Phase Cyclic Barrier +
//          Blueprint A1 Dual-Stream 2-Head-Group SP IPC
// ---------------------------------------------------------------------------

template <int32_t P, int32_t Phase>
__device__ __forceinline__ void sp_ipc_phase_barrier(
    const SpIpcSignalPeers& sigs,
    int32_t rank) {
  __syncthreads();
  SpIpcSignal* self_sg = sigs.signals[rank];
  const uint32_t f = self_sg->phase_flag[Phase][blockIdx.x] + 1u;
  if (static_cast<int32_t>(threadIdx.x) < P) {
    flushInv_byp();
    volatile_store(f, &sigs.signals[threadIdx.x]->phase[Phase][blockIdx.x][rank]);
  }
  __syncthreads();
  if (static_cast<int32_t>(threadIdx.x) < P) {
    while (volatile_load(&self_sg->phase[Phase][blockIdx.x][threadIdx.x]) != f) {}
    flushInv_byp();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self_sg->phase_flag[Phase][blockIdx.x] = f;
  }
}

// 16 threads/head (bf16x8_t = 16B coalesced P2P writes), 16 heads/block = 256 threads.
// grid = (s_loc, 6, 1) covers all 96 = 3*32 QKV heads with conflict-free cyclic ring order.
__global__ void __launch_bounds__(256, 4)
dit_fused_qkv_qknorm_rope_sp_direct_push_kernel(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    SpIpcWritePeers peer_qkv_base,
    int32_t rank,
    int32_t num_heads,
    int32_t h_loc,
    int64_t s_loc,
    int64_t s_tot,
    int64_t kv_len,
    int64_t prefix,
    int64_t k_rel_bf16,
    int64_t v_rel_bf16,
    float eps) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int32_t slot16 = static_cast<int32_t>(blockIdx.y) * 16 +
                         (static_cast<int32_t>(threadIdx.x) >> 4);
  if (slot16 >= 3 * num_heads) {
    return;
  }
  const int32_t lane16 = static_cast<int32_t>(threadIdx.x) & 15;

  const int32_t kind = slot16 / num_heads;  // 0=Q, 1=K, 2=V
  // Cyclic head remap spreads MTLink writes conflict-free across all peers.
  const int32_t head = ((slot16 - kind * num_heads) + rank * h_loc) % num_heads;
  const int32_t dst_rank = head / h_loc;
  const int32_t local_h = head - dst_rank * h_loc;

  const int64_t src_base =
      s * (static_cast<int64_t>(3) * num_heads * kHeadDim) +
      static_cast<int64_t>(kind) * (static_cast<int64_t>(num_heads) * kHeadDim) +
      static_cast<int64_t>(head) * kHeadDim;
  const bf16x8_t raw =
      reinterpret_cast<const bf16x8_t*>(projected + src_base)[lane16];

  const int64_t s_global = static_cast<int64_t>(rank) * s_loc + s;
  __nv_bfloat16* peer_base = peer_qkv_base.staging[dst_rank];

  if (kind == 2) {
    const int64_t v_off =
        v_rel_bf16 + (static_cast<int64_t>(local_h) * kv_len + prefix + s_global) * kHeadDim;
    reinterpret_cast<bf16x8_t*>(peer_base + v_off)[lane16] = raw;
    return;
  }

  const f32x8_t fv = __builtin_convertvector(raw, f32x8_t);
  float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3] +
             fv[4] * fv[4] + fv[5] * fv[5] + fv[6] * fv[6] + fv[7] * fv[7];
#pragma unroll
  for (int32_t off = 8; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

  const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
  const f32x8_t wv = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(w_ptr)[lane16], f32x8_t);
  const f32x8_t rv = (fv * inv_rms) * wv;

  const float4 c =
      reinterpret_cast<const float4*>(cosine + s * kPairsPerHead)[lane16];
  const float4 sn =
      reinterpret_cast<const float4*>(sine + s * kPairsPerHead)[lane16];

  const f32x8_t out_f = {
      rv[0] * c.x - rv[1] * sn.x,
      rv[0] * sn.x + rv[1] * c.x,
      rv[2] * c.y - rv[3] * sn.y,
      rv[2] * sn.y + rv[3] * c.y,
      rv[4] * c.z - rv[5] * sn.z,
      rv[4] * sn.z + rv[5] * c.z,
      rv[6] * c.w - rv[7] * sn.w,
      rv[6] * sn.w + rv[7] * c.w,
  };
  const bf16x8_t out_v = __builtin_convertvector(out_f, bf16x8_t);

  if (kind == 0) {
    const int64_t q_off =
        (static_cast<int64_t>(local_h) * s_tot + s_global) * kHeadDim;
    reinterpret_cast<bf16x8_t*>(peer_base + q_off)[lane16] = out_v;
  } else {
    const int64_t k_off =
        k_rel_bf16 + (static_cast<int64_t>(local_h) * kv_len + prefix + s_global) * kHeadDim;
    reinterpret_cast<bf16x8_t*>(peer_base + k_off)[lane16] = out_v;
  }
}

template <int32_t P, int32_t Phase>
__global__ void __launch_bounds__(256, 1)
dit_sp_ipc_barrier_prefix_copy_kernel(
    SpIpcSignalPeers sigs,
    const uint4* __restrict__ k_prefix_src,
    const uint4* __restrict__ v_prefix_src,
    uint4* __restrict__ k_ipc_dst,
    uint4* __restrict__ v_ipc_dst,
    int32_t rank,
    int64_t kv_len,
    int64_t prefix,
    int32_t h_loc) {
  // Local prefix [0, prefix) is never written by remote peers; copy before barrier
  // to overlap the ~30 KiB copy with peer arrival.
  const int64_t per_head_u4 = prefix * 16;
  const int64_t total_u4 = static_cast<int64_t>(h_loc) * per_head_u4;
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = tid; idx < total_u4; idx += stride) {
    const int64_t h = idx / per_head_u4;
    const int64_t rem = idx - h * per_head_u4;
    const int64_t t = rem >> 4;
    const int64_t vec = rem & 15;
    const int64_t off = (h * kv_len + t) * 16 + vec;
    k_ipc_dst[off] = k_prefix_src[off];
    v_ipc_dst[off] = v_prefix_src[off];
  }
  sp_ipc_phase_barrier<P, Phase>(sigs, rank);
}

template <int32_t P, int32_t Phase>
__global__ void __launch_bounds__(128, 1)
dit_sp_ipc_barrier_only_kernel(SpIpcSignalPeers sigs, int32_t rank) {
  sp_ipc_phase_barrier<P, Phase>(sigs, rank);
}

// Cyclic 16B coalesced direct push of attn_out [1, H_loc, P*S_loc, 128]
// straight into peer BSHD [1, S_loc, P*H_loc, 128] (ZERO staging, ZERO unpack!).
__global__ void dit_sp_attn_out_direct_push_bshd_kernel(
    const uint4* __restrict__ attn_out,
    SpIpcWritePeers peer_out_bshd,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int32_t h_loc,
    int64_t stride_h_u4,
    int64_t stride_s_u4) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec_lane = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t s = static_cast<int64_t>(blockIdx.x) * 16 + tok_in_blk;
  if (s >= s_loc) {
    return;
  }
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t dst_rank = (rank + static_cast<int32_t>(blockIdx.z)) % sp_size;
  const int64_t s_global = static_cast<int64_t>(dst_rank) * s_loc + s;
  const int64_t total_heads = static_cast<int64_t>(sp_size) * h_loc;
  const int64_t global_h = static_cast<int64_t>(rank) * h_loc + h;

  const uint4 val =
      attn_out[static_cast<int64_t>(h) * stride_h_u4 + s_global * stride_s_u4 +
               vec_lane];
  reinterpret_cast<uint4*>(peer_out_bshd.staging[dst_rank])
      [(s * total_heads + global_h) * 16 + vec_lane] = val;
}

// Blueprint A1 Dual-Stream 2-Head-Group kernels:
// projected_group: [1, s_loc, 3 * (P * h_half) * 128], ordered [kind(3), dst_rank(P), local_h(h_half), 128]
__global__ void __launch_bounds__(256, 4)
dit_fused_qkv_qknorm_rope_sp_pack_group_kernel(
    const __nv_bfloat16* __restrict__ projected_group,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    __nv_bfloat16* __restrict__ send_buf,
    int64_t s_loc,
    int32_t sp_size,
    int32_t h_half,
    float eps) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  const int32_t group_heads = sp_size * h_half;  // 16 on sp=8
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int32_t slot16 = static_cast<int32_t>(blockIdx.y) * 16 +
                         (static_cast<int32_t>(threadIdx.x) >> 4);
  if (slot16 >= 3 * group_heads) {
    return;
  }
  const int32_t lane16 = static_cast<int32_t>(threadIdx.x) & 15;
  const int32_t kind = slot16 / group_heads;
  const int32_t gh = slot16 - kind * group_heads;
  const int32_t dst_rank = gh / h_half;
  const int32_t local_h = gh - dst_rank * h_half;

  const int64_t src_base =
      (s * (3 * group_heads) + slot16) * kHeadDim;
  const bf16x8_t raw =
      reinterpret_cast<const bf16x8_t*>(projected_group + src_base)[lane16];

  const int64_t dst_base =
      (((static_cast<int64_t>(dst_rank) * 3 + kind) * h_half + local_h) *
           s_loc +
       s) *
      kHeadDim;
  if (kind == 2) {
    reinterpret_cast<bf16x8_t*>(send_buf + dst_base)[lane16] = raw;
    return;
  }
  const f32x8_t fv = __builtin_convertvector(raw, f32x8_t);
  float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3] +
             fv[4] * fv[4] + fv[5] * fv[5] + fv[6] * fv[6] + fv[7] * fv[7];
#pragma unroll
  for (int32_t off = 8; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
  const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
  const f32x8_t wv = __builtin_convertvector(
      reinterpret_cast<const bf16x8_t*>(w_ptr)[lane16], f32x8_t);
  const f32x8_t rv = (fv * inv_rms) * wv;
  const float4 c =
      reinterpret_cast<const float4*>(cosine + s * kPairsPerHead)[lane16];
  const float4 sn =
      reinterpret_cast<const float4*>(sine + s * kPairsPerHead)[lane16];
  const f32x8_t out_f = {
      rv[0] * c.x - rv[1] * sn.x, rv[0] * sn.x + rv[1] * c.x,
      rv[2] * c.y - rv[3] * sn.y, rv[2] * sn.y + rv[3] * c.y,
      rv[4] * c.z - rv[5] * sn.z, rv[4] * sn.z + rv[5] * c.z,
      rv[6] * c.w - rv[7] * sn.w, rv[6] * sn.w + rv[7] * c.w,
  };
  reinterpret_cast<bf16x8_t*>(send_buf + dst_base)[lane16] =
      __builtin_convertvector(out_f, bf16x8_t);
}

template <int32_t P, int32_t Phase>
__global__ void __launch_bounds__(512, 1)
dit_sp_ipc_pull_unpack_qkv_group_kernel(
    SpIpcPeerTable peers,
    uint4* __restrict__ q_dst_group,
    uint4* __restrict__ k_dst,
    uint4* __restrict__ v_dst,
    int32_t rank,
    int64_t s_loc,
    int64_t s_tot,
    int64_t kv_len,
    int64_t kv_offset,
    int32_t h_half,
    int32_t h_offset) {
  SpIpcSignalPeers sigs{};
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    sigs.signals[i] = peers.signals[i];
  }
  sp_ipc_phase_barrier<P, Phase>(sigs, rank);

  const int64_t per_head = s_loc * 16;
  const int64_t per_kind = static_cast<int64_t>(h_half) * per_head;
  const int64_t elems_per_peer = 3 * per_kind;

  const uint4* src_ptrs[P];
  int32_t peer_ids[P];
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    const int32_t p = (rank + i) % P;
    peer_ids[i] = p;
    src_ptrs[i] = peers.staging[p] + static_cast<int64_t>(rank) * elems_per_peer;
  }
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = tid; idx < elems_per_peer; idx += stride) {
    const int64_t kind = idx / per_kind;
    const int64_t rem1 = idx - kind * per_kind;
    const int64_t h = rem1 / per_head;
    const int64_t rem2 = rem1 - h * per_head;
    const int64_t s = rem2 >> 4;
    const int64_t vec = rem2 & 15;
    uint4* dst_base;
    if (kind == 0) {
      dst_base = q_dst_group + (h * s_tot + s) * 16 + vec;
    } else if (kind == 1) {
      dst_base = k_dst + ((h_offset + h) * kv_len + kv_offset + s) * 16 + vec;
    } else {
      dst_base = v_dst + ((h_offset + h) * kv_len + kv_offset + s) * 16 + vec;
    }
#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      dst_base[static_cast<int64_t>(peer_ids[i]) * per_head] = src_ptrs[i][idx];
    }
  }
}

template <int32_t P, int32_t Phase>
__global__ void __launch_bounds__(512, 1)
dit_sp_ipc_pull_attn_out_group_bshd_kernel(
    SpIpcPeerTable peers,
    uint4* __restrict__ out_bshd,
    int32_t rank,
    int64_t s_loc,
    int32_t h_loc,
    int32_t h_half,
    int32_t h_offset) {
  SpIpcSignalPeers sigs{};
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    sigs.signals[i] = peers.signals[i];
  }
  sp_ipc_phase_barrier<P, Phase>(sigs, rank);

  const int64_t per_head = s_loc * 16;
  const int64_t elems_per_peer = static_cast<int64_t>(h_half) * per_head;
  const int64_t total_heads = static_cast<int64_t>(P) * h_loc;

  const uint4* src_ptrs[P];
  int32_t peer_head_base[P];
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    const int32_t p = (rank + i) % P;
    peer_head_base[i] = p * h_loc + h_offset;
    src_ptrs[i] = peers.staging[p] + static_cast<int64_t>(rank) * elems_per_peer;
  }
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = tid; idx < elems_per_peer; idx += stride) {
    const int64_t h = idx / per_head;
    const int64_t rem = idx - h * per_head;
    const int64_t s = rem >> 4;
    const int64_t vec = rem & 15;
    const int64_t row_base = s * total_heads + h;
    uint4 vals[P];
#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      vals[i] = src_ptrs[i][idx];
    }
#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      out_bshd[(row_base + peer_head_base[i]) * 16 + vec] = vals[i];
    }
  }
}


// 4-head 1-KiB contiguous-burst direct push of attn_out [1, 4, P*S_loc, 128]
// into peer BSHD [1, S_loc, P*4, 128]. 64 threads write 1,024 contiguous bytes
// per token to one peer GPU.
// ============================================================================
// Wave 6 Track 1: SP Direct Push V2 Kernels (STWT bursts, peer-interleaved
// cyclic scheduling, parallel prefix copy, NO_CFI 1-CTA / fused leader barrier)
// ============================================================================
__device__ __forceinline__ uint32_t sp_v2_poll_u32(uint32_t* ptr) {
#if defined(__MUSA_ARCH__)
  return volatile_load(ptr, VOLATILE_STRATEGY::NO_CFI);
#else
  return volatile_load(ptr);
#endif
}

__device__ __forceinline__ void sp_v2_store_u4(uint4* dst, uint4 v) {
#if defined(__MUSA_ARCH__)
  __stwt(dst, v);
#else
  *dst = v;
#endif
}

template <int32_t P, int32_t PostFlush>
__global__ void __launch_bounds__(128, 1)
dit_sp_ipc_v2_sep_1cta_barrier_kernel(
    SpIpcSignalPeers sigs,
    int32_t rank,
    int32_t phase) {
  SpIpcSignal* self_sg = sigs.signals[rank];
  const uint32_t f = self_sg->v2_flag[phase] + 1u;
  if (static_cast<int32_t>(threadIdx.x) < P) {
    volatile_store(f, &sigs.signals[threadIdx.x]->v2_peer_flag[phase][rank]);
    while (sp_v2_poll_u32(&self_sg->v2_peer_flag[phase][threadIdx.x]) != f) {}
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    self_sg->v2_flag[phase] = f;
    if constexpr (PostFlush == 1) {
      flushInv_byp();
    }
  }
}

template <int32_t P, int32_t PostFlush>
__device__ __forceinline__ void sp_v2_leader_barrier_end(
    const SpIpcSignalPeers& sigs,
    int32_t rank,
    int32_t phase) {
  __syncthreads();
  SpIpcSignal* self_sg = sigs.signals[rank];
  __shared__ uint32_t s_last;
  if (threadIdx.x == 0) {
    const uint32_t c = atomicAdd(&self_sg->v2_arrive[phase], 1u) + 1u;
    s_last = (c == gridDim.x) ? 1u : 0u;
  }
  __syncthreads();
  if (s_last && threadIdx.x < 32) {
    const uint32_t f = self_sg->v2_flag[phase] + 1u;
    if (static_cast<int32_t>(threadIdx.x) < P) {
      volatile_store(f, &sigs.signals[threadIdx.x]->v2_peer_flag[phase][rank]);
      while (sp_v2_poll_u32(&self_sg->v2_peer_flag[phase][threadIdx.x]) != f) {}
    }
    __syncwarp();
    if (threadIdx.x == 0) {
      self_sg->v2_flag[phase] = f;
      self_sg->v2_arrive[phase] = 0u;
      if constexpr (PostFlush == 1) {
        flushInv_byp();
      }
    }
  }
}

// Token-tiled single-peer contiguous STWT burst QKV+QKNorm+RoPE direct push
// with parallel local prefix copy folded into the same grid.
// HLocStatic: 4 for fast compile-time arithmetic (TP1xSP8, TP2xSP4, TP4xSP2), 0 for dynamic h_loc.
// FusedBar: 0 = none (followed by sep_1cta), 1 = Fused(NOF+ZERO), 2 = Fused(NOF+post).
template <int32_t P, int32_t HLocStatic, int32_t TileT, int32_t FusedBar>
__global__ void __launch_bounds__(256, 4)
dit_fused_qkv_qknorm_rope_sp_direct_push_v2_kernel(
    const __nv_bfloat16* __restrict__ projected,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    const uint4* __restrict__ k_prefix_src,
    const uint4* __restrict__ v_prefix_src,
    SpIpcWritePeers peer_qkv_base,
    SpIpcSignalPeers sigs,
    int32_t rank,
    int32_t num_heads,
    int32_t h_loc_arg,
    int64_t s_loc,
    int64_t s_tot,
    int64_t kv_len,
    int64_t prefix,
    int64_t k_rel_bf16,
    int64_t v_rel_bf16,
    float eps,
    int32_t phase) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  const int32_t h_loc = (HLocStatic > 0) ? HLocStatic : h_loc_arg;
  const int32_t heads_per_peer = 3 * h_loc;
  const int32_t hw = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t lane16 = static_cast<int32_t>(threadIdx.x) & 15;

  const int64_t n_t_tiles = (s_loc + TileT - 1) / TileT;
  const int64_t qkv_tiles = n_t_tiles * static_cast<int64_t>(heads_per_peer) * P;
  const int64_t pfx_per_head_u4 = prefix * 16;
  const int64_t pfx_total_u4 = static_cast<int64_t>(h_loc) * pfx_per_head_u4;
  const int64_t pfx_tiles = (pfx_total_u4 + 255) / 256;
  const int64_t total_work = qkv_tiles + pfx_tiles;

  const int64_t src_token_stride = static_cast<int64_t>(3) * num_heads * kHeadDim;
  const int64_t kind_stride = static_cast<int64_t>(num_heads) * kHeadDim;

  for (int64_t w = static_cast<int64_t>(blockIdx.x); w < total_work;
       w += static_cast<int64_t>(gridDim.x)) {
    if (w >= qkv_tiles) {
      const int64_t p_tile = w - qkv_tiles;
      const int64_t idx = p_tile * 256 + threadIdx.x;
      if (idx < pfx_total_u4) {
        const int64_t h = idx / pfx_per_head_u4;
        const int64_t rem = idx - h * pfx_per_head_u4;
        const int64_t t = rem >> 4;
        const int64_t vec = rem & 15;
        const int64_t off = (h * kv_len + t) * 16 + vec;
        __nv_bfloat16* local_qkv = peer_qkv_base.staging[rank];
        uint4* k_dst = reinterpret_cast<uint4*>(local_qkv + k_rel_bf16);
        uint4* v_dst = reinterpret_cast<uint4*>(local_qkv + v_rel_bf16);
        k_dst[off] = k_prefix_src[off];
        v_dst[off] = v_prefix_src[off];
      }
      continue;
    }

    // Peer-interleaved cyclic scheduling: consecutive CTAs drive all P-1 remote MTLink
    // links concurrently while t_tile outermost keeps cosine/sine L2-hot across all 60 MPs.
    const int32_t p_idx = static_cast<int32_t>(w % P);
    const int64_t rem1 = w / P;
    const int32_t kh = static_cast<int32_t>(rem1 % heads_per_peer);
    const int64_t t_tile = rem1 / heads_per_peer;

    const int32_t dst_rank = (rank + 1 + p_idx) % P;
    const int32_t kind = kh / h_loc;
    const int32_t local_h = kh - kind * h_loc;
    const int32_t head = dst_rank * h_loc + local_h;

    __nv_bfloat16* peer_base = peer_qkv_base.staging[dst_rank];
    const int64_t s_start = t_tile * TileT;
    const int64_t dst_head_base =
        (kind == 0)
            ? (static_cast<int64_t>(local_h) * s_tot + static_cast<int64_t>(rank) * s_loc) * kHeadDim
            : ((kind == 1 ? k_rel_bf16 : v_rel_bf16) +
               (static_cast<int64_t>(local_h) * kv_len + prefix + static_cast<int64_t>(rank) * s_loc) * kHeadDim);
    const int64_t src_head_off =
        static_cast<int64_t>(kind) * kind_stride + static_cast<int64_t>(head) * kHeadDim;

    if (kind == 2) {
      for (int32_t t = hw; t < TileT; t += 16) {
        const int64_t s = s_start + t;
        if (s < s_loc) {
          const bf16x8_t raw =
              reinterpret_cast<const bf16x8_t*>(projected + s * src_token_stride + src_head_off)[lane16];
          union { bf16x8_t bv; uint4 uv; } box;
          box.bv = raw;
          sp_v2_store_u4(reinterpret_cast<uint4*>(peer_base + dst_head_base + s * kHeadDim) + lane16, box.uv);
        }
      }
    } else {
      const __nv_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
      const f32x8_t wv = __builtin_convertvector(
          reinterpret_cast<const bf16x8_t*>(w_ptr)[lane16], f32x8_t);
      for (int32_t t = hw; t < TileT; t += 16) {
        const int64_t s = s_start + t;
        if (s < s_loc) {
          const bf16x8_t raw =
              reinterpret_cast<const bf16x8_t*>(projected + s * src_token_stride + src_head_off)[lane16];
          const f32x8_t fv = __builtin_convertvector(raw, f32x8_t);
          float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3] +
                     fv[4] * fv[4] + fv[5] * fv[5] + fv[6] * fv[6] + fv[7] * fv[7];
#pragma unroll
          for (int32_t off = 8; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
          }
          const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
          // Strict 0-ULP FP order matching Wave 4A direct_push even under -ffast-math.
          f32x8_t rv;
          {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
            rv = (fv * inv_rms) * wv;
          }
          const float4 c =
              reinterpret_cast<const float4*>(cosine + s * kPairsPerHead)[lane16];
          const float4 sn =
              reinterpret_cast<const float4*>(sine + s * kPairsPerHead)[lane16];
          const f32x8_t out_f = {
              rv[0] * c.x - rv[1] * sn.x,
              rv[0] * sn.x + rv[1] * c.x,
              rv[2] * c.y - rv[3] * sn.y,
              rv[2] * sn.y + rv[3] * c.y,
              rv[4] * c.z - rv[5] * sn.z,
              rv[4] * sn.z + rv[5] * c.z,
              rv[6] * c.w - rv[7] * sn.w,
              rv[6] * sn.w + rv[7] * c.w,
          };
          union { bf16x8_t bv; uint4 uv; } box;
          box.bv = __builtin_convertvector(out_f, bf16x8_t);
          sp_v2_store_u4(reinterpret_cast<uint4*>(peer_base + dst_head_base + s * kHeadDim) + lane16, box.uv);
        }
      }
    }
  }

  if constexpr (FusedBar == 1) {
    sp_v2_leader_barrier_end<P, 0>(sigs, rank, phase);
  } else if constexpr (FusedBar == 2) {
    sp_v2_leader_barrier_end<P, 1>(sigs, rank, phase);
  }
}

// Peer-interleaved Direct BSHD Push V2 for h_loc == 4 (1 KiB contiguous burst/token,
// STWT, optional end-of-kernel fused leader barrier).
template <int32_t P, int32_t TileT, int32_t FusedBar, int32_t MinBlocks>
__global__ void __launch_bounds__(256, MinBlocks)
dit_sp_attn_out_direct_push_bshd_h4_v2_kernel(
    const uint4* __restrict__ attn_out,
    SpIpcWritePeers peer_out_bshd,
    SpIpcSignalPeers sigs,
    int32_t rank,
    int64_t s_loc,
    int64_t stride_h_u4,
    int64_t stride_s_u4,
    int32_t phase) {
  const int32_t tok_in_wave = static_cast<int32_t>(threadIdx.x) >> 6;
  const int32_t within = static_cast<int32_t>(threadIdx.x) & 63;
  const int32_t h = within >> 4;        // 0..3
  const int32_t vec_lane = within & 15; // 0..15

  const int64_t n_t_tiles = (s_loc + TileT - 1) / TileT;
  const int64_t total_work = n_t_tiles * P;
  constexpr int64_t total_heads = static_cast<int64_t>(P) * 4;
  const int64_t global_h = static_cast<int64_t>(rank) * 4 + h;
  const int64_t h_off = static_cast<int64_t>(h) * stride_h_u4;

  for (int64_t w = static_cast<int64_t>(blockIdx.x); w < total_work;
       w += static_cast<int64_t>(gridDim.x)) {
    const int32_t p_idx = static_cast<int32_t>(w % P);
    const int64_t t_tile = w / P;
    const int32_t dst_rank = (rank + 1 + p_idx) % P;
    uint4* peer_out = reinterpret_cast<uint4*>(peer_out_bshd.staging[dst_rank]);
    const int64_t s_start = t_tile * TileT;
    const int64_t src_base =
        h_off + static_cast<int64_t>(dst_rank) * s_loc * stride_s_u4 + vec_lane;

    for (int32_t t = tok_in_wave; t < TileT; t += 4) {
      const int64_t s = s_start + t;
      if (s < s_loc) {
        const uint4 val = attn_out[src_base + s * stride_s_u4];
        sp_v2_store_u4(&peer_out[(s * total_heads + global_h) * 16 + vec_lane], val);
      }
    }
  }

  if constexpr (FusedBar == 1) {
    sp_v2_leader_barrier_end<P, 0>(sigs, rank, phase);
  } else if constexpr (FusedBar == 2) {
    sp_v2_leader_barrier_end<P, 1>(sigs, rank, phase);
  }
}

// Peer-interleaved Direct BSHD Push V2 for h_loc == 8 (CFG2xSP4: 2 KiB contiguous burst/token,
// 128 threads/token, 2 tokens/CTA, STWT, optional end-of-kernel fused leader barrier).
template <int32_t P, int32_t TileT, int32_t FusedBar, int32_t MinBlocks>
__global__ void __launch_bounds__(256, MinBlocks)
dit_sp_attn_out_direct_push_bshd_h8_v2_kernel(
    const uint4* __restrict__ attn_out,
    SpIpcWritePeers peer_out_bshd,
    SpIpcSignalPeers sigs,
    int32_t rank,
    int64_t s_loc,
    int64_t stride_h_u4,
    int64_t stride_s_u4,
    int32_t phase) {
  const int32_t tok_in_wave = static_cast<int32_t>(threadIdx.x) >> 7;  // 0..1
  const int32_t within = static_cast<int32_t>(threadIdx.x) & 127;
  const int32_t h = within >> 4;        // 0..7
  const int32_t vec_lane = within & 15; // 0..15

  const int64_t n_t_tiles = (s_loc + TileT - 1) / TileT;
  const int64_t total_work = n_t_tiles * P;
  constexpr int64_t total_heads = static_cast<int64_t>(P) * 8;
  const int64_t global_h = static_cast<int64_t>(rank) * 8 + h;
  const int64_t h_off = static_cast<int64_t>(h) * stride_h_u4;

  for (int64_t w = static_cast<int64_t>(blockIdx.x); w < total_work;
       w += static_cast<int64_t>(gridDim.x)) {
    const int32_t p_idx = static_cast<int32_t>(w % P);
    const int64_t t_tile = w / P;
    const int32_t dst_rank = (rank + 1 + p_idx) % P;
    uint4* peer_out = reinterpret_cast<uint4*>(peer_out_bshd.staging[dst_rank]);
    const int64_t s_start = t_tile * TileT;
    const int64_t src_base =
        h_off + static_cast<int64_t>(dst_rank) * s_loc * stride_s_u4 + vec_lane;

    for (int32_t t = tok_in_wave; t < TileT; t += 2) {
      const int64_t s = s_start + t;
      if (s < s_loc) {
        const uint4 val = attn_out[src_base + s * stride_s_u4];
        sp_v2_store_u4(&peer_out[(s * total_heads + global_h) * 16 + vec_lane], val);
      }
    }
  }

  if constexpr (FusedBar == 1) {
    sp_v2_leader_barrier_end<P, 0>(sigs, rank, phase);
  } else if constexpr (FusedBar == 2) {
    sp_v2_leader_barrier_end<P, 1>(sigs, rank, phase);
  }
}

// Peer-interleaved generic Direct BSHD Push V2 fallback for h_loc != 4 (e.g. TP1xSP4/SP2).
template <int32_t P>
__global__ void __launch_bounds__(256, 4)
dit_sp_attn_out_direct_push_bshd_generic_v2_kernel(
    const uint4* __restrict__ attn_out,
    SpIpcWritePeers peer_out_bshd,
    int32_t rank,
    int64_t s_loc,
    int32_t h_loc,
    int64_t stride_h_u4,
    int64_t stride_s_u4) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec_lane = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t n_t_tiles = (s_loc + 15) / 16;
  const int64_t total_work = n_t_tiles * static_cast<int64_t>(h_loc) * P;
  const int64_t total_heads = static_cast<int64_t>(P) * h_loc;

  for (int64_t w = static_cast<int64_t>(blockIdx.x); w < total_work;
       w += static_cast<int64_t>(gridDim.x)) {
    const int32_t p_idx = static_cast<int32_t>(w % P);
    const int64_t rem1 = w / P;
    const int32_t h = static_cast<int32_t>(rem1 % h_loc);
    const int64_t t_tile = rem1 / h_loc;
    const int64_t s = t_tile * 16 + tok_in_blk;
    if (s >= s_loc) continue;
    const int32_t dst_rank = (rank + 1 + p_idx) % P;
    const int64_t s_global = static_cast<int64_t>(dst_rank) * s_loc + s;
    const int64_t global_h = static_cast<int64_t>(rank) * h_loc + h;
    const uint4 val =
        attn_out[static_cast<int64_t>(h) * stride_h_u4 + s_global * stride_s_u4 + vec_lane];
    sp_v2_store_u4(
        &reinterpret_cast<uint4*>(peer_out_bshd.staging[dst_rank])
            [(s * total_heads + global_h) * 16 + vec_lane],
        val);
  }
}

__global__ void dit_sp_attn_out_direct_push_bshd_h4_kernel(
    const uint4* __restrict__ attn_out,
    SpIpcWritePeers peer_out_bshd,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t stride_h_u4,
    int64_t stride_s_u4) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 6;  // 0..3
  const int32_t within = static_cast<int32_t>(threadIdx.x) & 63;
  const int32_t h = within >> 4;        // 0..3
  const int32_t vec_lane = within & 15; // 0..15
  const int64_t s = static_cast<int64_t>(blockIdx.x) * 4 + tok_in_blk;
  if (s >= s_loc) {
    return;
  }
  const int32_t dst_rank = (rank + static_cast<int32_t>(blockIdx.y)) % sp_size;
  const int64_t s_global = static_cast<int64_t>(dst_rank) * s_loc + s;
  const int64_t total_heads = static_cast<int64_t>(sp_size) * 4;
  const int64_t global_h = static_cast<int64_t>(rank) * 4 + h;
  const uint4 val =
      attn_out[static_cast<int64_t>(h) * stride_h_u4 + s_global * stride_s_u4 +
               vec_lane];
  reinterpret_cast<uint4*>(peer_out_bshd.staging[dst_rank])
      [(s * total_heads + global_h) * 16 + vec_lane] = val;
}

// Wave 4A-v2: Zero-Pack mm_out(IPC) + Fused 8-Peer-MLP Pull + QKNorm + RoPE.
// Peer staging layout: [s_loc, P, 3, h_loc, 128] BF16 (from permuted qkv GEMM).
// Each warp (32 lanes, bf16x4_t = exact same FP32 reduction as pull) hoists
// all P peer reads in parallel, computes QKNorm+RoPE in registers, and stores
// 256B coalesced vectors directly to q_dst, k_dst, v_dst.
template <int32_t P, int32_t Phase>
__global__ void __launch_bounds__(512, 1)
dit_sp_ipc_zpull_qknorm_rope_unpack_kernel(
    SpIpcPeerTable peers,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ full_cosine,
    const float* __restrict__ full_sine,
    __nv_bfloat16* __restrict__ q_dst,
    __nv_bfloat16* __restrict__ k_dst,
    __nv_bfloat16* __restrict__ v_dst,
    int32_t rank,
    int64_t s_loc,
    int64_t s_tot,
    int64_t kv_len,
    int64_t kv_offset,
    int32_t h_loc,
    float eps) {
  typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
  typedef float f32x4_t __attribute__((ext_vector_type(4)));

  SpIpcSignalPeers sigs{};
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    sigs.signals[i] = peers.signals[i];
  }
  sp_ipc_phase_barrier<P, Phase>(sigs, rank);

  __shared__ const __nv_bfloat16* s_src_base[P];
  __shared__ int32_t s_peer_ids[P];
  if (static_cast<int32_t>(threadIdx.x) < P) {
    const int32_t i = static_cast<int32_t>(threadIdx.x);
    const int32_t p = (rank + i) % P;
    s_peer_ids[i] = p;
    s_src_base[i] = reinterpret_cast<const __nv_bfloat16*>(peers.staging[p]);
  }
  __syncthreads();

  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t warp_in_blk = static_cast<int32_t>(threadIdx.x) >> 5;
  const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * 16 + warp_in_blk;
  const int64_t total_warps = static_cast<int64_t>(gridDim.x) * 16;

  // Load norm weights ONCE in registers across all iterations!
  const f32x4_t wq_f = __builtin_convertvector(
      reinterpret_cast<const bf16x4_t*>(q_norm_weight)[lane], f32x4_t);
  const f32x4_t wk_f = __builtin_convertvector(
      reinterpret_cast<const bf16x4_t*>(k_norm_weight)[lane], f32x4_t);

  const int32_t heads_per_tok = 3 * h_loc;
  const int64_t total_items = s_loc * static_cast<int64_t>(heads_per_tok);

  for (int64_t item = warp_global; item < total_items; item += total_warps) {
    const int64_t s = item / heads_per_tok;
    const int32_t kh = static_cast<int32_t>(item - s * heads_per_tok);
    const int32_t kind = kh / h_loc;      // 0=Q, 1=K, 2=V
    const int32_t h = kh - kind * h_loc;  // 0..h_loc-1
    const int64_t elem_off =
        ((s * P + rank) * heads_per_tok + kh) * static_cast<int64_t>(kHeadDim);

    // Issue all P remote/local MTLink loads simultaneously!
    bf16x4_t raw[P];
#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      raw[i] = reinterpret_cast<const bf16x4_t*>(s_src_base[i] + elem_off)[lane];
    }

    if (kind == 2) {
      const int64_t v_head_base =
          (static_cast<int64_t>(h) * kv_len + kv_offset + s) * kHeadDim;
#pragma unroll
      for (int32_t i = 0; i < P; ++i) {
        const int64_t p_off = static_cast<int64_t>(s_peer_ids[i]) * s_loc * kHeadDim;
        reinterpret_cast<bf16x4_t*>(v_dst + v_head_base + p_off)[lane] = raw[i];
      }
      continue;
    }

    const f32x4_t wv = (kind == 0) ? wq_f : wk_f;
    const int64_t dst_head_base =
        (kind == 0)
            ? (static_cast<int64_t>(h) * s_tot + s) * kHeadDim
            : (static_cast<int64_t>(h) * kv_len + kv_offset + s) * kHeadDim;
    __nv_bfloat16* dst_ptr = (kind == 0) ? q_dst : k_dst;

#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      const f32x4_t fv = __builtin_convertvector(raw[i], f32x4_t);
      float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] + fv[3] * fv[3];
#pragma unroll
      for (int32_t off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      }
      const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
      const f32x4_t rv = (fv * inv_rms) * wv;

      const int64_t s_glob = static_cast<int64_t>(s_peer_ids[i]) * s_loc + s;
      const float2 c =
          reinterpret_cast<const float2*>(full_cosine + s_glob * kPairsPerHead)[lane];
      const float2 sn =
          reinterpret_cast<const float2*>(full_sine + s_glob * kPairsPerHead)[lane];
      const f32x4_t out_f = {
          rv[0] * c.x - rv[1] * sn.x,
          rv[0] * sn.x + rv[1] * c.x,
          rv[2] * c.y - rv[3] * sn.y,
          rv[2] * sn.y + rv[3] * c.y,
      };
      const int64_t p_off = static_cast<int64_t>(s_peer_ids[i]) * s_loc * kHeadDim;
      reinterpret_cast<bf16x4_t*>(dst_ptr + dst_head_base + p_off)[lane] =
          __builtin_convertvector(out_f, bf16x4_t);
    }
  }
}

template <int32_t P, int32_t Phase>
__global__ void __launch_bounds__(512, 1)
dit_sp_ipc_pull_attn_out_bshd_phase_kernel(
    SpIpcPeerTable peers,
    uint4* __restrict__ out_bshd,
    int32_t rank,
    int64_t s_loc,
    int32_t h_loc) {
  SpIpcSignalPeers sigs{};
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    sigs.signals[i] = peers.signals[i];
  }
  sp_ipc_phase_barrier<P, Phase>(sigs, rank);

  const int64_t per_head = s_loc * 16;
  const int64_t elems_per_peer = static_cast<int64_t>(h_loc) * per_head;
  const int64_t total_heads = static_cast<int64_t>(P) * h_loc;

  const uint4* src_ptrs[P];
  int32_t peer_head_base[P];
#pragma unroll
  for (int32_t i = 0; i < P; ++i) {
    const int32_t p = (rank + i) % P;
    peer_head_base[i] = p * h_loc;
    src_ptrs[i] = peers.staging[p] + static_cast<int64_t>(rank) * elems_per_peer;
  }

  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t idx = tid; idx < elems_per_peer; idx += stride) {
    const int64_t h = idx / per_head;
    const int64_t rem = idx - h * per_head;
    const int64_t s = rem >> 4;
    const int64_t vec = rem & 15;
    const int64_t row_base = s * total_heads + h;
    uint4 vals[P];
#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      vals[i] = src_ptrs[i][idx];
    }
#pragma unroll
    for (int32_t i = 0; i < P; ++i) {
      out_bshd[(row_base + peer_head_base[i]) * 16 + vec] = vals[i];
    }
  }
}


// Wave 4B Track B2: Split pack of prefix+local_window and strided global KV.
__global__ void dit_2d_sparse_pack_kv_split_kernel(
    const uint4* __restrict__ k_src,
    const uint4* __restrict__ v_src,
    uint4* __restrict__ k_loc,
    uint4* __restrict__ v_loc,
    uint4* __restrict__ k_glb,
    uint4* __restrict__ v_glb,
    int64_t prefix,
    int64_t src_kv_len,
    int64_t loc_kv_len,
    int64_t glb_kv_len,
    int32_t h_loc,
    int32_t win,
    int32_t halo,
    int32_t g_stride_shift) {
  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec = static_cast<int32_t>(threadIdx.x) & 15;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 16 + tok_in_blk;
  const int64_t total_kv_len = loc_kv_len + glb_kv_len;
  if (idx >= total_kv_len) {
    return;
  }
  const int32_t yh = static_cast<int32_t>(blockIdx.y);
  const bool is_v = yh >= h_loc;
  const int32_t h = is_v ? (yh - h_loc) : yh;
  const int32_t tile = static_cast<int32_t>(blockIdx.z);
  const int32_t tr = tile >> 2;
  const int32_t tc = tile & 3;
  const int32_t max_r0 = 128 - win;
  const int32_t r0 = max(0, min(tr * 32 - halo, max_r0));
  const int32_t c0 = max(0, min(tc * 32 - halo, max_r0));

  const uint4* src = is_v ? v_src : k_src;
  if (idx < loc_kv_len) {
    uint4 val;
    if (idx < prefix) {
      val = src[(static_cast<int64_t>(h) * src_kv_len + idx) * 16 + vec];
    } else {
      const int32_t l = static_cast<int32_t>(idx - prefix);
      const int32_t lr = l / win;
      const int32_t lc = l - lr * win;
      const int64_t s = static_cast<int64_t>(r0 + lr) * 128 + (c0 + lc);
      val = src[(static_cast<int64_t>(h) * src_kv_len + prefix + s) * 16 + vec];
    }
    uint4* dst = is_v ? v_loc : k_loc;
    dst[((static_cast<int64_t>(tile) * h_loc + h) * loc_kv_len + idx) * 16 + vec] = val;
  } else {
    const int32_t g_idx = static_cast<int32_t>(idx - loc_kv_len);
    const int32_t g_dim = 128 >> g_stride_shift;
    const int32_t g_dim_shift = 7 - g_stride_shift;
    const int32_t g_dim_mask = g_dim - 1;
    const int32_t pr0 = r0 >> g_stride_shift;
    const int32_t pc0 = c0 >> g_stride_shift;
    const int32_t pwin = win >> g_stride_shift;
    const int32_t top_cnt = pr0 * g_dim;
    const int32_t mid_row_w = g_dim - pwin;
    const int32_t mid_cnt = pwin * mid_row_w;
    int32_t gr, gc;
    if (g_idx < top_cnt) {
      gr = g_idx >> g_dim_shift;
      gc = g_idx & g_dim_mask;
    } else if (g_idx < top_cnt + mid_cnt) {
      const int32_t m = g_idx - top_cnt;
      const int32_t mr = m / mid_row_w;
      const int32_t mc = m - mr * mid_row_w;
      gr = pr0 + mr;
      gc = (mc < pc0) ? mc : (mc + pwin);
    } else {
      const int32_t b = g_idx - top_cnt - mid_cnt;
      gr = pr0 + pwin + (b >> g_dim_shift);
      gc = b & g_dim_mask;
    }
    const int32_t off = (g_stride_shift == 2) ? 1 : 0;
    const int32_t row = (gr << g_stride_shift) + off;
    const int32_t col = (gc << g_stride_shift) + off;
    const int64_t s = static_cast<int64_t>(row) * 128 + col;
    const uint4 val =
        src[(static_cast<int64_t>(h) * src_kv_len + prefix + s) * 16 + vec];
    uint4* dst = is_v ? v_glb : k_glb;
    dst[((static_cast<int64_t>(tile) * h_loc + h) * glb_kv_len + g_idx) * 16 + vec] = val;
  }
}

// Fused exact natural-log LSE merge + tile unpack into [1, H_loc, 16384, 128].
__global__ void dit_2d_sparse_lse_merge_unpack_out_kernel(
    const uint4* __restrict__ out_loc,
    const float* __restrict__ lse_loc,
    const uint4* __restrict__ out_glb,
    const float* __restrict__ lse_glb,
    uint4* __restrict__ out_full,
    int32_t h_loc,
    int64_t loc_sb_u4,
    int64_t loc_sh_u4,
    int64_t loc_ss_u4,
    int64_t glb_sb_u4,
    int64_t glb_sh_u4,
    int64_t glb_ss_u4,
    float glb_lse_bias) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  const int32_t tok_in_blk = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t vec = static_cast<int32_t>(threadIdx.x) & 15;
  const int32_t lt = static_cast<int32_t>(blockIdx.x) * 16 + tok_in_blk;
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t tile = static_cast<int32_t>(blockIdx.z);
  const int32_t tr = tile >> 2;
  const int32_t tc = tile & 3;
  const int32_t row = tr * 32 + (lt >> 5);
  const int32_t col = tc * 32 + (lt & 31);
  const int64_t s = static_cast<int64_t>(row) * 128 + col;

  const int64_t lse_idx =
      (static_cast<int64_t>(tile) * h_loc + h) * 1024 + lt;
  const float ll = lse_loc[lse_idx];
  const float lg = lse_glb[lse_idx] + glb_lse_bias;
  const float diff = ll - lg;
  float w_glb;
  if (diff > 80.0f) {
    w_glb = 0.0f;
  } else if (diff < -80.0f) {
    w_glb = 1.0f;
  } else {
    w_glb = 1.0f / (1.0f + expf(diff));
  }
  const float w_loc = 1.0f - w_glb;

  const uint4 u_loc =
      out_loc[static_cast<int64_t>(tile) * loc_sb_u4 +
              static_cast<int64_t>(h) * loc_sh_u4 +
              static_cast<int64_t>(lt) * loc_ss_u4 + vec];
  const uint4 u_glb =
      out_glb[static_cast<int64_t>(tile) * glb_sb_u4 +
              static_cast<int64_t>(h) * glb_sh_u4 +
              static_cast<int64_t>(lt) * glb_ss_u4 + vec];
  const bf16x8_t v_loc = *reinterpret_cast<const bf16x8_t*>(&u_loc);
  const bf16x8_t v_glb = *reinterpret_cast<const bf16x8_t*>(&u_glb);
  const f32x8_t fl = __builtin_convertvector(v_loc, f32x8_t);
  const f32x8_t fg = __builtin_convertvector(v_glb, f32x8_t);
  const bf16x8_t merged = __builtin_convertvector(fl * w_loc + fg * w_glb, bf16x8_t);
  out_full[(static_cast<int64_t>(h) * 16384 + s) * 16 + vec] =
      *reinterpret_cast<const uint4*>(&merged);
}

// Wave 8 Track B4: 1-CTA 2-Rank CFG P2P IPC direct exchange (2 ping-pong slots,
// 1 barrier per call, 100% MUSA Graph capture-safe & race-free).
__global__ void __launch_bounds__(512, 1)
dit_cfg_ipc_exchange_bf16_kernel(
    const uint4* __restrict__ local_noise,
    uint4* __restrict__ peer_staging,
    const uint4* __restrict__ local_staging,
    uint4* __restrict__ peer_out,
    SpIpcSignal* __restrict__ self_sg,
    SpIpcSignal* __restrict__ peer_sg,
    int32_t rank,
    int64_t numel_u4,
    int64_t slot_u4_stride) {
  __shared__ uint32_t s_f;
  if (threadIdx.x == 0) {
    s_f = self_sg->v2_flag[2] + 1u;
  }
  __syncthreads();
  const uint32_t f = s_f;
  const int64_t slot_off = static_cast<int64_t>(f & 1u) * slot_u4_stride;
  uint4* dst_peer = peer_staging + slot_off;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < numel_u4;
       i += static_cast<int64_t>(blockDim.x)) {
    sp_v2_store_u4(&dst_peer[i], local_noise[i]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t peer = 1 - rank;
    flushInv_byp();
    volatile_store(f, &peer_sg->v2_peer_flag[2][rank]);
    while (sp_v2_poll_u32(&self_sg->v2_peer_flag[2][peer]) != f) {}
    flushInv_byp();
    self_sg->v2_flag[2] = f;
  }
  __syncthreads();
  const uint4* src_local = local_staging + slot_off;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < numel_u4;
       i += static_cast<int64_t>(blockDim.x)) {
    peer_out[i] = src_local[i];
  }
}

__global__ void __launch_bounds__(512, 1)
dit_cfg_ipc_combine_euler_bf16_kernel(
    const uint4* __restrict__ sample,
    const uint4* __restrict__ local_noise,
    const float* __restrict__ delta_sigma,
    uint4* __restrict__ peer_staging,
    const uint4* __restrict__ local_staging,
    uint4* __restrict__ out,
    SpIpcSignal* __restrict__ self_sg,
    SpIpcSignal* __restrict__ peer_sg,
    int32_t rank,
    int64_t numel_u4,
    int64_t slot_u4_stride,
    float cfg_scale) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  __shared__ uint32_t s_f;
  if (threadIdx.x == 0) {
    s_f = self_sg->v2_flag[2] + 1u;
  }
  __syncthreads();
  const uint32_t f = s_f;
  const int64_t slot_off = static_cast<int64_t>(f & 1u) * slot_u4_stride;
  uint4* dst_peer = peer_staging + slot_off;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < numel_u4;
       i += static_cast<int64_t>(blockDim.x)) {
    sp_v2_store_u4(&dst_peer[i], local_noise[i]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t peer = 1 - rank;
    flushInv_byp();
    volatile_store(f, &peer_sg->v2_peer_flag[2][rank]);
    while (sp_v2_poll_u32(&self_sg->v2_peer_flag[2][peer]) != f) {}
    flushInv_byp();
    self_sg->v2_flag[2] = f;
  }
  __syncthreads();
  const uint4* src_local = local_staging + slot_off;
  const float dt = delta_sigma[0];
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < numel_u4;
       i += static_cast<int64_t>(blockDim.x)) {
    const uint4 u_loc = local_noise[i];
    const uint4 u_rem = src_local[i];
    const uint4 u_s = sample[i];
    const bf16x8_t v_pos =
        *reinterpret_cast<const bf16x8_t*>(rank == 0 ? &u_loc : &u_rem);
    const bf16x8_t v_neg =
        *reinterpret_cast<const bf16x8_t*>(rank == 0 ? &u_rem : &u_loc);
    const f32x8_t fp = __builtin_convertvector(v_pos, f32x8_t);
    const f32x8_t fn = __builtin_convertvector(v_neg, f32x8_t);
    // Bit-exact match with combine_cfg_noise BF16 rounding + FP32 Euler -> BF16.
    const bf16x8_t comb_bf16 =
        __builtin_convertvector(fn + cfg_scale * (fp - fn), bf16x8_t);
    const f32x8_t comb = __builtin_convertvector(comb_bf16, f32x8_t);
    const f32x8_t fs =
        __builtin_convertvector(*reinterpret_cast<const bf16x8_t*>(&u_s), f32x8_t);
    const bf16x8_t nxt = __builtin_convertvector(fs + dt * comb, bf16x8_t);
    out[i] = *reinterpret_cast<const uint4*>(&nxt);
  }
}

__global__ void __launch_bounds__(512, 1)
dit_cfg_ipc_combine_euler_fp32_acc_bf16_kernel(
    float* __restrict__ latents_f32,
    const uint4* __restrict__ local_noise,
    const float* __restrict__ delta_sigma,
    uint4* __restrict__ peer_staging,
    const uint4* __restrict__ local_staging,
    uint4* __restrict__ out,
    SpIpcSignal* __restrict__ self_sg,
    SpIpcSignal* __restrict__ peer_sg,
    int32_t rank,
    int64_t numel_u4,
    int64_t slot_u4_stride,
    float cfg_scale) {
  typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
  typedef float f32x8_t __attribute__((ext_vector_type(8)));

  __shared__ uint32_t s_f;
  if (threadIdx.x == 0) {
    s_f = self_sg->v2_flag[2] + 1u;
  }
  __syncthreads();
  const uint32_t f = s_f;
  const int64_t slot_off = static_cast<int64_t>(f & 1u) * slot_u4_stride;
  uint4* dst_peer = peer_staging + slot_off;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < numel_u4;
       i += static_cast<int64_t>(blockDim.x)) {
    sp_v2_store_u4(&dst_peer[i], local_noise[i]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t peer = 1 - rank;
    flushInv_byp();
    volatile_store(f, &peer_sg->v2_peer_flag[2][rank]);
    while (sp_v2_poll_u32(&self_sg->v2_peer_flag[2][peer]) != f) {}
    flushInv_byp();
    self_sg->v2_flag[2] = f;
  }
  __syncthreads();
  const uint4* src_local = local_staging + slot_off;
  f32x8_t* lat_v = reinterpret_cast<f32x8_t*>(latents_f32);
  const float dt = delta_sigma[0];
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < numel_u4;
       i += static_cast<int64_t>(blockDim.x)) {
    const uint4 u_loc = local_noise[i];
    const uint4 u_rem = src_local[i];
    const bf16x8_t v_pos =
        *reinterpret_cast<const bf16x8_t*>(rank == 0 ? &u_loc : &u_rem);
    const bf16x8_t v_neg =
        *reinterpret_cast<const bf16x8_t*>(rank == 0 ? &u_rem : &u_loc);
    const f32x8_t fp = __builtin_convertvector(v_pos, f32x8_t);
    const f32x8_t fn = __builtin_convertvector(v_neg, f32x8_t);
    const f32x8_t comb = fn + cfg_scale * (fp - fn);
    const f32x8_t next = lat_v[i] + dt * comb;
    lat_v[i] = next;
    const bf16x8_t nxt_bf16 = __builtin_convertvector(next, bf16x8_t);
    out[i] = *reinterpret_cast<const uint4*>(&nxt_bf16);
  }
}

}  // namespace

std::pair<torch::Tensor, torch::Tensor> dit_interleaved_rope_bf16(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& cosine,
    const torch::Tensor& sine) {
  CHECK(query.sizes() == key.sizes());
  CHECK_EQ(query.dim(), 4);
  CHECK_EQ(query.size(0), 1);
  CHECK_EQ(query.size(3), kHeadDim);
  CHECK(query.scalar_type() == torch::kBFloat16);
  CHECK(key.scalar_type() == torch::kBFloat16);
  CHECK_EQ(query.stride(3), 1);
  CHECK_EQ(key.stride(3), 1);
  CHECK_EQ(query.stride(1) % 2, 0);
  CHECK_EQ(key.stride(1) % 2, 0);
  CHECK_EQ(query.stride(2) % 2, 0);
  CHECK_EQ(key.stride(2) % 2, 0);
  CHECK(cosine.sizes() == torch::IntArrayRef({query.size(1), kPairsPerHead}));
  CHECK(sine.sizes() == cosine.sizes());
  CHECK(cosine.is_contiguous() && sine.is_contiguous());
  auto query_out = torch::empty(query.sizes(), query.options());
  auto key_out = torch::empty(key.sizes(), key.options());
  const int32_t heads = static_cast<int32_t>(query.size(2));
  const dim3 grid(query.size(1), (heads + kHeadsPerBlock - 1) / kHeadsPerBlock);
  const at::cuda::OptionalCUDAGuard guard(query.device());
  dit_interleaved_rope_kernel<<<grid,
                                kThreads,
                                0,
                                at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat162*>(query.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat162*>(key.data_ptr<c10::BFloat16>()),
      cosine.data_ptr<float>(),
      sine.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat162*>(query_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__nv_bfloat162*>(key_out.data_ptr<c10::BFloat16>()),
      heads,
      query.stride(1) / 2,
      key.stride(1) / 2,
      query.stride(2) / 2,
      key.stride(2) / 2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {std::move(query_out), std::move(key_out)};
}

torch::Tensor dit_fused_qkv_qknorm_rope_kv_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset,
    float eps) {
  CHECK_EQ(projected.dim(), 3);
  const int64_t batch = projected.size(0);
  const int64_t seq_len = projected.size(1);
  CHECK_EQ(k_dst.dim(), 4);
  const int64_t num_heads = k_dst.size(1);
  CHECK(num_heads > 0 && num_heads <= kNumHeads);
  CHECK_EQ(projected.size(2), 3 * num_heads * kHeadDim);
  CHECK(projected.scalar_type() == torch::kBFloat16 &&
        projected.is_contiguous());
  CHECK(q_norm_weight.scalar_type() == torch::kBFloat16 &&
        q_norm_weight.is_contiguous() && q_norm_weight.numel() == kHeadDim);
  CHECK(k_norm_weight.scalar_type() == torch::kBFloat16 &&
        k_norm_weight.is_contiguous() && k_norm_weight.numel() == kHeadDim);
  CHECK(cosine.sizes() == torch::IntArrayRef({seq_len, kPairsPerHead}));
  CHECK(sine.sizes() == cosine.sizes());
  CHECK(cosine.scalar_type() == torch::kFloat32 && cosine.is_contiguous());
  CHECK(sine.scalar_type() == torch::kFloat32 && sine.is_contiguous());
  CHECK(k_dst.sizes() == v_dst.sizes());
  CHECK_EQ(k_dst.size(0), batch);
  CHECK_EQ(k_dst.size(3), kHeadDim);
  CHECK(k_dst.scalar_type() == torch::kBFloat16 && k_dst.is_contiguous());
  CHECK(v_dst.scalar_type() == torch::kBFloat16 && v_dst.is_contiguous());
  const int64_t kv_len = k_dst.size(2);
  CHECK_GE(kv_offset, 0);
  CHECK_LE(kv_offset + seq_len, kv_len);

  auto q_out = torch::empty({batch, num_heads, seq_len, kHeadDim},
                            projected.options());
  if (batch == 0 || seq_len == 0) {
    return q_out;
  }

  const at::cuda::OptionalCUDAGuard guard(projected.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  static const bool use_tiled_rope = []() {
    const char* env = std::getenv("XLLM_DIT_ROPE_V2");
    return !(env != nullptr && std::string_view(env) == "0");
  }();
  if (use_tiled_rope && seq_len >= 64) {
    constexpr int32_t kTileT = 16;
    const dim3 grid(static_cast<uint32_t>((seq_len + kTileT - 1) / kTileT),
                    static_cast<uint32_t>(3 * num_heads),
                    static_cast<uint32_t>(batch));
    dit_fused_qkv_qknorm_rope_kv_tiled_kernel<kTileT><<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            projected.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            q_norm_weight.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            k_norm_weight.data_ptr<c10::BFloat16>()),
        cosine.data_ptr<float>(),
        sine.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_dst.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_dst.data_ptr<c10::BFloat16>()),
        seq_len,
        kv_len,
        kv_offset,
        static_cast<int32_t>(num_heads),
        eps);
  } else {
    const uint32_t y_blks = static_cast<uint32_t>((3 * num_heads + 7) / 8);
    const dim3 grid(static_cast<uint32_t>(seq_len), y_blks,
                    static_cast<uint32_t>(batch));
    dit_fused_qkv_qknorm_rope_kv_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            projected.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            q_norm_weight.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            k_norm_weight.data_ptr<c10::BFloat16>()),
        cosine.data_ptr<float>(),
        sine.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_dst.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_dst.data_ptr<c10::BFloat16>()),
        seq_len,
        kv_len,
        kv_offset,
        static_cast<int32_t>(num_heads),
        eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q_out;
}


torch::Tensor dit_fused_qkv_qknorm_rope_kv_pair_bf16(
    const torch::Tensor& projected_pair,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cos_pos,
    const torch::Tensor& sin_pos,
    const torch::Tensor& cos_neg,
    const torch::Tensor& sin_neg,
    torch::Tensor& k_pos,
    torch::Tensor& v_pos,
    int64_t kv_offset_pos,
    torch::Tensor& k_neg,
    torch::Tensor& v_neg,
    int64_t kv_offset_neg,
    float eps) {
  CHECK_EQ(projected_pair.dim(), 3);
  CHECK_EQ(projected_pair.size(0), 2);
  const int64_t seq_len = projected_pair.size(1);
  CHECK_EQ(k_pos.dim(), 4);
  CHECK_EQ(k_neg.dim(), 4);
  const int64_t num_heads = k_pos.size(1);
  CHECK(num_heads > 0 && num_heads <= kNumHeads);
  CHECK_EQ(k_neg.size(1), num_heads);
  CHECK_EQ(projected_pair.size(2), 3 * num_heads * kHeadDim);
  CHECK(projected_pair.scalar_type() == torch::kBFloat16 &&
        projected_pair.is_contiguous());
  CHECK(q_norm_weight.scalar_type() == torch::kBFloat16 &&
        q_norm_weight.is_contiguous() && q_norm_weight.numel() == kHeadDim);
  CHECK(k_norm_weight.scalar_type() == torch::kBFloat16 &&
        k_norm_weight.is_contiguous() && k_norm_weight.numel() == kHeadDim);
  CHECK(cos_pos.sizes() == torch::IntArrayRef({seq_len, kPairsPerHead}) &&
        sin_pos.sizes() == cos_pos.sizes() && cos_pos.is_contiguous() &&
        sin_pos.is_contiguous());
  CHECK(cos_neg.sizes() == torch::IntArrayRef({seq_len, kPairsPerHead}) &&
        sin_neg.sizes() == cos_neg.sizes() && cos_neg.is_contiguous() &&
        sin_neg.is_contiguous());
  CHECK(k_pos.sizes() == v_pos.sizes() && k_neg.sizes() == v_neg.sizes());
  CHECK_EQ(k_pos.size(0), 1);
  CHECK_EQ(k_neg.size(0), 1);
  CHECK_EQ(k_pos.size(3), kHeadDim);
  CHECK_EQ(k_neg.size(3), kHeadDim);
  CHECK(k_pos.is_contiguous() && v_pos.is_contiguous() &&
        k_neg.is_contiguous() && v_neg.is_contiguous());
  CHECK_LE(kv_offset_pos + seq_len, k_pos.size(2));
  CHECK_LE(kv_offset_neg + seq_len, k_neg.size(2));

  auto q_out = torch::empty({2, num_heads, seq_len, kHeadDim},
                            projected_pair.options());
  if (seq_len == 0) {
    return q_out;
  }
  const at::cuda::OptionalCUDAGuard guard(projected_pair.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  static const bool use_tiled_rope_pair = []() {
    const char* env = std::getenv("XLLM_DIT_ROPE_V2");
    return !(env != nullptr && std::string_view(env) == "0");
  }();
  if (use_tiled_rope_pair && seq_len >= 64) {
    constexpr int32_t kTileT = 16;
    const dim3 grid(static_cast<uint32_t>((seq_len + kTileT - 1) / kTileT),
                    static_cast<uint32_t>(3 * num_heads),
                    2u);
    dit_fused_qkv_qknorm_rope_kv_pair_tiled_kernel<kTileT>
        <<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(
                projected_pair.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(
                q_norm_weight.data_ptr<c10::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(
                k_norm_weight.data_ptr<c10::BFloat16>()),
            cos_pos.data_ptr<float>(),
            sin_pos.data_ptr<float>(),
            cos_neg.data_ptr<float>(),
            sin_neg.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<c10::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(k_pos.data_ptr<c10::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(v_pos.data_ptr<c10::BFloat16>()),
            k_pos.size(2),
            kv_offset_pos,
            reinterpret_cast<__nv_bfloat16*>(k_neg.data_ptr<c10::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(v_neg.data_ptr<c10::BFloat16>()),
            k_neg.size(2),
            kv_offset_neg,
            seq_len,
            static_cast<int32_t>(num_heads),
            eps);
  } else {
    const uint32_t y_blks = static_cast<uint32_t>((3 * num_heads + 7) / 8);
    const dim3 grid(static_cast<uint32_t>(seq_len), y_blks, 2u);
    dit_fused_qkv_qknorm_rope_kv_pair_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            projected_pair.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            q_norm_weight.data_ptr<c10::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            k_norm_weight.data_ptr<c10::BFloat16>()),
        cos_pos.data_ptr<float>(),
        sin_pos.data_ptr<float>(),
        cos_neg.data_ptr<float>(),
        sin_neg.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(k_pos.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_pos.data_ptr<c10::BFloat16>()),
        k_pos.size(2),
        kv_offset_pos,
        reinterpret_cast<__nv_bfloat16*>(k_neg.data_ptr<c10::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(v_neg.data_ptr<c10::BFloat16>()),
        k_neg.size(2),
        kv_offset_neg,
        seq_len,
        static_cast<int32_t>(num_heads),
        eps);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q_out;
}


torch::Tensor dit_fused_qkv_qknorm_rope_sp_pack_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    int64_t sp_size,
    float eps) {
  CHECK_EQ(projected.dim(), 3);
  CHECK_EQ(projected.size(0), 1);
  const int64_t s_loc = projected.size(1);
  CHECK_EQ(projected.size(2) % (3 * kHeadDim), 0);
  const int64_t num_heads = projected.size(2) / (3 * kHeadDim);
  CHECK(num_heads > 0 && num_heads <= kNumHeads);
  CHECK_GT(sp_size, 1);
  CHECK_EQ(num_heads % sp_size, 0);
  const int64_t h_loc = num_heads / sp_size;
  CHECK(projected.scalar_type() == torch::kBFloat16 &&
        projected.is_contiguous());
  CHECK(q_norm_weight.scalar_type() == torch::kBFloat16 &&
        q_norm_weight.is_contiguous() && q_norm_weight.numel() == kHeadDim);
  CHECK(k_norm_weight.scalar_type() == torch::kBFloat16 &&
        k_norm_weight.is_contiguous() && k_norm_weight.numel() == kHeadDim);
  CHECK(cosine.sizes() == torch::IntArrayRef({s_loc, kPairsPerHead}) &&
        sine.sizes() == cosine.sizes() && cosine.is_contiguous() &&
        sine.is_contiguous());

  auto send_buf =
      torch::empty({sp_size, 3, h_loc, s_loc, kHeadDim}, projected.options());
  if (s_loc == 0) {
    return send_buf;
  }
  const uint32_t y_blks = static_cast<uint32_t>((3 * num_heads + 7) / 8);
  const dim3 grid(static_cast<uint32_t>(s_loc), y_blks, 1u);
  const at::cuda::OptionalCUDAGuard guard(projected.device());
  dit_fused_qkv_qknorm_rope_sp_pack_kernel<<<grid,
                                             256,
                                             0,
                                             at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          projected.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          q_norm_weight.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          k_norm_weight.data_ptr<c10::BFloat16>()),
      cosine.data_ptr<float>(),
      sine.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(send_buf.data_ptr<c10::BFloat16>()),
      s_loc,
      static_cast<int32_t>(num_heads),
      static_cast<int32_t>(h_loc),
      eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return send_buf;
}

torch::Tensor dit_sp_unpack_qkv_to_kvcache_bf16(
    const torch::Tensor& recv_buf,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset) {
  CHECK_EQ(recv_buf.dim(), 5);
  const int64_t sp_size = recv_buf.size(0);
  CHECK_EQ(recv_buf.size(1), 3);
  const int64_t h_loc = recv_buf.size(2);
  const int64_t s_loc = recv_buf.size(3);
  CHECK_EQ(recv_buf.size(4), kHeadDim);
  CHECK(recv_buf.scalar_type() == torch::kBFloat16 && recv_buf.is_contiguous());
  const int64_t s_tot = sp_size * s_loc;

  CHECK_EQ(k_dst.dim(), 4);
  CHECK_EQ(v_dst.dim(), 4);
  CHECK(k_dst.sizes() == v_dst.sizes());
  CHECK_EQ(k_dst.size(0), 1);
  CHECK_EQ(k_dst.size(1), h_loc);
  CHECK_EQ(k_dst.size(3), kHeadDim);
  CHECK(k_dst.scalar_type() == torch::kBFloat16 && k_dst.is_contiguous());
  CHECK(v_dst.scalar_type() == torch::kBFloat16 && v_dst.is_contiguous());
  const int64_t kv_len = k_dst.size(2);
  CHECK_GE(kv_offset, 0);
  CHECK_LE(kv_offset + s_tot, kv_len);

  auto q_out = torch::empty({1, h_loc, s_tot, kHeadDim}, recv_buf.options());
  if (s_loc == 0) {
    return q_out;
  }
  const dim3 grid(static_cast<uint32_t>((s_loc + 15) / 16),
                  static_cast<uint32_t>(3 * h_loc),
                  static_cast<uint32_t>(sp_size));
  const at::cuda::OptionalCUDAGuard guard(recv_buf.device());
  dit_sp_unpack_qkv_to_kvcache_kernel<<<grid,
                                        256,
                                        0,
                                        at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(recv_buf.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(q_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(k_dst.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(v_dst.data_ptr<c10::BFloat16>()),
      s_loc,
      s_tot,
      kv_len,
      kv_offset,
      static_cast<int32_t>(h_loc));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q_out;
}

torch::Tensor dit_sp_pack_attn_out_bf16(
    const torch::Tensor& attn_out,
    int64_t sp_size) {
  CHECK_EQ(attn_out.dim(), 4);
  CHECK_EQ(attn_out.size(0), 1);
  const int64_t h_loc = attn_out.size(1);
  const int64_t s_tot = attn_out.size(2);
  CHECK_EQ(attn_out.size(3), kHeadDim);
  CHECK_GT(sp_size, 1);
  CHECK_EQ(s_tot % sp_size, 0);
  const int64_t s_loc = s_tot / sp_size;
  CHECK(attn_out.scalar_type() == torch::kBFloat16);
  CHECK_EQ(attn_out.stride(3), 1);
  CHECK_EQ(attn_out.stride(1) % 8, 0);
  CHECK_EQ(attn_out.stride(2) % 8, 0);

  auto send_out =
      torch::empty({sp_size, h_loc, s_loc, kHeadDim}, attn_out.options());
  if (s_loc == 0) {
    return send_out;
  }
  const dim3 grid(static_cast<uint32_t>((s_loc + 15) / 16),
                  static_cast<uint32_t>(h_loc),
                  static_cast<uint32_t>(sp_size));
  const at::cuda::OptionalCUDAGuard guard(attn_out.device());
  dit_sp_pack_attn_out_kernel<<<grid,
                                256,
                                0,
                                at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(attn_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(send_out.data_ptr<c10::BFloat16>()),
      s_loc,
      static_cast<int32_t>(h_loc),
      attn_out.stride(1) / 8,
      attn_out.stride(2) / 8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return send_out;
}


void dit_fused_qkv_qknorm_rope_sp_pack_into_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    int64_t sp_size,
    float eps,
    void* dst_staging,
    int64_t dst_staging_bytes) {
  CHECK_EQ(projected.dim(), 3);
  CHECK_EQ(projected.size(0), 1);
  const int64_t s_loc = projected.size(1);
  CHECK_EQ(projected.size(2) % (3 * kHeadDim), 0);
  const int64_t num_heads = projected.size(2) / (3 * kHeadDim);
  CHECK(num_heads > 0 && num_heads <= kNumHeads);
  CHECK(projected.scalar_type() == torch::kBFloat16 &&
        projected.is_contiguous());
  CHECK_GT(sp_size, 1);
  CHECK_EQ(num_heads % sp_size, 0);
  const int64_t h_loc = num_heads / sp_size;
  const int64_t needed_bytes =
      sp_size * 3 * h_loc * s_loc * kHeadDim * static_cast<int64_t>(sizeof(uint16_t));
  CHECK(dst_staging != nullptr && needed_bytes <= dst_staging_bytes);
  if (s_loc == 0) {
    return;
  }
  const uint32_t y_blks = static_cast<uint32_t>((3 * num_heads + 7) / 8);
  const dim3 grid(static_cast<uint32_t>(s_loc), y_blks, 1u);
  const at::cuda::OptionalCUDAGuard guard(projected.device());
  dit_fused_qkv_qknorm_rope_sp_pack_kernel<<<grid,
                                             256,
                                             0,
                                             at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          projected.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          q_norm_weight.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          k_norm_weight.data_ptr<c10::BFloat16>()),
      cosine.data_ptr<float>(),
      sine.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(dst_staging),
      s_loc,
      static_cast<int32_t>(num_heads),
      static_cast<int32_t>(h_loc),
      eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor dit_sp_ipc_pull_unpack_qkv_to_kvcache_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t h_loc,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  const int64_t s_tot = static_cast<int64_t>(sp_size) * s_loc;
  CHECK_EQ(k_dst.dim(), 4);
  CHECK_EQ(v_dst.dim(), 4);
  CHECK_EQ(k_dst.size(1), h_loc);
  CHECK_EQ(k_dst.size(3), kHeadDim);
  CHECK(k_dst.is_contiguous() && v_dst.is_contiguous());
  const int64_t kv_len = k_dst.size(2);
  CHECK_LE(kv_offset + s_tot, kv_len);

  auto q_out = torch::empty({1, h_loc, s_tot, kHeadDim}, k_dst.options());
  if (s_loc == 0) {
    return q_out;
  }
  SpIpcPeerTable peers{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peers.staging[i] = reinterpret_cast<const uint4*>(peer_staging[i]);
    peers.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(k_dst.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* q_ptr = reinterpret_cast<uint4*>(q_out.data_ptr<c10::BFloat16>());
  auto* k_ptr = reinterpret_cast<uint4*>(k_dst.data_ptr<c10::BFloat16>());
  auto* v_ptr = reinterpret_cast<uint4*>(v_dst.data_ptr<c10::BFloat16>());
  if (sp_size == 8) {
    dit_sp_ipc_pull_unpack_qkv_kernel<8><<<kSpIpcBlocks, 512, 0, stream>>>(
        peers, q_ptr, k_ptr, v_ptr, rank, s_loc, s_tot, kv_len, kv_offset,
        static_cast<int32_t>(h_loc));
  } else if (sp_size == 4) {
    dit_sp_ipc_pull_unpack_qkv_kernel<4><<<kSpIpcBlocks, 512, 0, stream>>>(
        peers, q_ptr, k_ptr, v_ptr, rank, s_loc, s_tot, kv_len, kv_offset,
        static_cast<int32_t>(h_loc));
  } else {
    dit_sp_ipc_pull_unpack_qkv_kernel<2><<<kSpIpcBlocks, 512, 0, stream>>>(
        peers, q_ptr, k_ptr, v_ptr, rank, s_loc, s_tot, kv_len, kv_offset,
        static_cast<int32_t>(h_loc));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q_out;
}

void dit_sp_pack_attn_out_into_bf16(
    const torch::Tensor& attn_out,
    int64_t sp_size,
    void* dst_staging,
    int64_t dst_staging_bytes) {
  CHECK_EQ(attn_out.dim(), 4);
  CHECK_EQ(attn_out.size(0), 1);
  const int64_t h_loc = attn_out.size(1);
  const int64_t s_tot = attn_out.size(2);
  CHECK_EQ(attn_out.size(3), kHeadDim);
  CHECK_GT(sp_size, 1);
  CHECK_EQ(s_tot % sp_size, 0);
  const int64_t s_loc = s_tot / sp_size;
  const int64_t needed_bytes =
      sp_size * h_loc * s_loc * kHeadDim * static_cast<int64_t>(sizeof(uint16_t));
  CHECK(dst_staging != nullptr && needed_bytes <= dst_staging_bytes);
  CHECK(attn_out.scalar_type() == torch::kBFloat16);
  CHECK_EQ(attn_out.stride(3), 1);
  CHECK_EQ(attn_out.stride(1) % 8, 0);
  CHECK_EQ(attn_out.stride(2) % 8, 0);
  if (s_loc == 0) {
    return;
  }
  const dim3 grid(static_cast<uint32_t>((s_loc + 15) / 16),
                  static_cast<uint32_t>(h_loc),
                  static_cast<uint32_t>(sp_size));
  const at::cuda::OptionalCUDAGuard guard(attn_out.device());
  dit_sp_pack_attn_out_kernel<<<grid,
                                256,
                                0,
                                at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(attn_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(dst_staging),
      s_loc,
      static_cast<int32_t>(h_loc),
      attn_out.stride(1) / 8,
      attn_out.stride(2) / 8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor dit_sp_ipc_pull_attn_out_bshd_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t h_loc,
    int64_t slot_bytes,
    const torch::TensorOptions& options) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  const int64_t total_heads = static_cast<int64_t>(sp_size) * h_loc;
  auto out_bshd = torch::empty({1, s_loc, total_heads * kHeadDim}, options);
  if (s_loc == 0) {
    return out_bshd;
  }
  SpIpcPeerTable peers{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peers.staging[i] = reinterpret_cast<const uint4*>(
        static_cast<const uint8_t*>(peer_staging[i]) + slot_bytes);
    peers.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(options.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* dst_ptr = reinterpret_cast<uint4*>(out_bshd.data_ptr<c10::BFloat16>());
  if (sp_size == 8) {
    dit_sp_ipc_pull_attn_out_bshd_kernel<8><<<kSpIpcBlocks, 512, 0, stream>>>(
        peers, dst_ptr, rank, s_loc, static_cast<int32_t>(h_loc));
  } else if (sp_size == 4) {
    dit_sp_ipc_pull_attn_out_bshd_kernel<4><<<kSpIpcBlocks, 512, 0, stream>>>(
        peers, dst_ptr, rank, s_loc, static_cast<int32_t>(h_loc));
  } else {
    dit_sp_ipc_pull_attn_out_bshd_kernel<2><<<kSpIpcBlocks, 512, 0, stream>>>(
        peers, dst_ptr, rank, s_loc, static_cast<int32_t>(h_loc));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_bshd;
}


void dit_fused_qkv_qknorm_rope_sp_push_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    void* const* peer_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t slot_bytes,
    float eps) {
  CHECK_EQ(projected.dim(), 3);
  CHECK_EQ(projected.size(0), 1);
  const int64_t s_loc = projected.size(1);
  CHECK_EQ(projected.size(2) % (3 * kHeadDim), 0);
  const int64_t num_heads = projected.size(2) / (3 * kHeadDim);
  CHECK(num_heads > 0 && num_heads <= kNumHeads);
  CHECK(projected.scalar_type() == torch::kBFloat16 &&
        projected.is_contiguous());
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK_EQ(num_heads % sp_size, 0);
  const int64_t h_loc = num_heads / sp_size;
  const int64_t needed_bytes =
      static_cast<int64_t>(sp_size) * 3 * h_loc * s_loc * kHeadDim * 2;
  CHECK_LE(needed_bytes, slot_bytes);
  if (s_loc == 0) {
    return;
  }
  SpIpcWritePeers peer_dst{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peer_dst.staging[i] = reinterpret_cast<__nv_bfloat16*>(peer_staging[i]);
  }
  const uint32_t y_blks = static_cast<uint32_t>((3 * num_heads + 7) / 8);
  const dim3 grid(static_cast<uint32_t>(s_loc), y_blks, 1u);
  const at::cuda::OptionalCUDAGuard guard(projected.device());
  dit_fused_qkv_qknorm_rope_sp_push_kernel<<<grid,
                                             256,
                                             0,
                                             at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          projected.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          q_norm_weight.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          k_norm_weight.data_ptr<c10::BFloat16>()),
      cosine.data_ptr<float>(),
      sine.data_ptr<float>(),
      peer_dst,
      rank,
      s_loc,
      static_cast<int32_t>(num_heads),
      static_cast<int32_t>(h_loc),
      eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor dit_sp_ipc_unpack_local_qkv_bf16(
    void* const* peer_signals,
    void* local_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t h_loc,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  const int64_t s_tot = static_cast<int64_t>(sp_size) * s_loc;
  const int64_t kv_len = k_dst.size(2);
  auto q_out = torch::empty({1, h_loc, s_tot, kHeadDim}, k_dst.options());
  if (s_loc == 0) {
    return q_out;
  }
  SpIpcSignalPeers sigs{};
  for (int32_t i = 0; i < sp_size; ++i) {
    sigs.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(k_dst.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* src = reinterpret_cast<const uint4*>(local_staging);
  auto* q_ptr = reinterpret_cast<uint4*>(q_out.data_ptr<c10::BFloat16>());
  auto* k_ptr = reinterpret_cast<uint4*>(k_dst.data_ptr<c10::BFloat16>());
  auto* v_ptr = reinterpret_cast<uint4*>(v_dst.data_ptr<c10::BFloat16>());
  if (sp_size == 8) {
    dit_sp_ipc_unpack_local_qkv_kernel<8><<<kSpIpcBlocks, 1024, 0, stream>>>(
        sigs, src, q_ptr, k_ptr, v_ptr, rank, s_loc, s_tot, kv_len, kv_offset,
        static_cast<int32_t>(h_loc));
  } else if (sp_size == 4) {
    dit_sp_ipc_unpack_local_qkv_kernel<4><<<kSpIpcBlocks, 1024, 0, stream>>>(
        sigs, src, q_ptr, k_ptr, v_ptr, rank, s_loc, s_tot, kv_len, kv_offset,
        static_cast<int32_t>(h_loc));
  } else {
    dit_sp_ipc_unpack_local_qkv_kernel<2><<<kSpIpcBlocks, 1024, 0, stream>>>(
        sigs, src, q_ptr, k_ptr, v_ptr, rank, s_loc, s_tot, kv_len, kv_offset,
        static_cast<int32_t>(h_loc));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q_out;
}

void dit_sp_pack_attn_out_push_bf16(
    const torch::Tensor& attn_out,
    void* const* peer_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t slot_bytes) {
  CHECK_EQ(attn_out.dim(), 4);
  CHECK_EQ(attn_out.size(0), 1);
  const int64_t h_loc = attn_out.size(1);
  const int64_t s_tot = attn_out.size(2);
  CHECK_EQ(attn_out.size(3), kHeadDim);
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK_EQ(s_tot % sp_size, 0);
  const int64_t s_loc = s_tot / sp_size;
  const int64_t needed_bytes =
      static_cast<int64_t>(sp_size) * h_loc * s_loc * kHeadDim * 2;
  CHECK_LE(needed_bytes, slot_bytes);
  CHECK(attn_out.scalar_type() == torch::kBFloat16);
  CHECK_EQ(attn_out.stride(3), 1);
  CHECK_EQ(attn_out.stride(1) % 8, 0);
  CHECK_EQ(attn_out.stride(2) % 8, 0);
  if (s_loc == 0) {
    return;
  }
  SpIpcWritePeers peer_dst_slot1{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peer_dst_slot1.staging[i] = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(peer_staging[i]) + slot_bytes);
  }
  const dim3 grid(static_cast<uint32_t>((s_loc + 15) / 16),
                  static_cast<uint32_t>(h_loc),
                  static_cast<uint32_t>(sp_size));
  const at::cuda::OptionalCUDAGuard guard(attn_out.device());
  dit_sp_pack_attn_out_push_kernel<<<grid,
                                     256,
                                     0,
                                     at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(attn_out.data_ptr<c10::BFloat16>()),
      peer_dst_slot1,
      rank,
      s_loc,
      static_cast<int32_t>(h_loc),
      attn_out.stride(1) / 8,
      attn_out.stride(2) / 8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor dit_sp_ipc_unpack_local_attn_out_bshd_bf16(
    void* const* peer_signals,
    void* local_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t h_loc,
    int64_t slot_bytes,
    const torch::TensorOptions& options) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  const int64_t total_heads = static_cast<int64_t>(sp_size) * h_loc;
  auto out_bshd = torch::empty({1, s_loc, total_heads * kHeadDim}, options);
  if (s_loc == 0) {
    return out_bshd;
  }
  SpIpcSignalPeers sigs{};
  for (int32_t i = 0; i < sp_size; ++i) {
    sigs.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(options.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* src = reinterpret_cast<const uint4*>(
      static_cast<uint8_t*>(local_staging) + slot_bytes);
  auto* dst = reinterpret_cast<uint4*>(out_bshd.data_ptr<c10::BFloat16>());
  if (sp_size == 8) {
    dit_sp_ipc_unpack_local_attn_out_bshd_kernel<8><<<kSpIpcBlocks, 1024, 0, stream>>>(
        sigs, src, dst, rank, s_loc, static_cast<int32_t>(h_loc));
  } else if (sp_size == 4) {
    dit_sp_ipc_unpack_local_attn_out_bshd_kernel<4><<<kSpIpcBlocks, 1024, 0, stream>>>(
        sigs, src, dst, rank, s_loc, static_cast<int32_t>(h_loc));
  } else {
    dit_sp_ipc_unpack_local_attn_out_bshd_kernel<2><<<kSpIpcBlocks, 1024, 0, stream>>>(
        sigs, src, dst, rank, s_loc, static_cast<int32_t>(h_loc));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_bshd;
}

std::pair<torch::Tensor, torch::Tensor> dit_2d_pool2x2_kv_bf16(
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    int64_t prefix) {
  CHECK_EQ(k_cache.dim(), 4);
  CHECK_EQ(k_cache.size(0), 1);
  CHECK_EQ(k_cache.size(2), prefix + 16384);
  CHECK_EQ(k_cache.size(3), kHeadDim);
  CHECK(k_cache.scalar_type() == torch::kBFloat16 && k_cache.is_contiguous());
  CHECK(v_cache.sizes() == k_cache.sizes() &&
        v_cache.scalar_type() == torch::kBFloat16 && v_cache.is_contiguous());
  const int64_t h_loc = k_cache.size(1);
  const int64_t dst_kv_len = prefix + 4096;
  auto k_out = torch::empty({1, h_loc, dst_kv_len, kHeadDim}, k_cache.options());
  auto v_out = torch::empty({1, h_loc, dst_kv_len, kHeadDim}, v_cache.options());
  const dim3 grid(static_cast<uint32_t>((dst_kv_len + 7) / 8),
                  static_cast<uint32_t>(2 * h_loc));
  const at::cuda::OptionalCUDAGuard guard(k_cache.device());
  dit_2d_pool2x2_kv_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr<c10::BFloat16>()),
      prefix,
      k_cache.size(2),
      static_cast<int32_t>(h_loc));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {std::move(k_out), std::move(v_out)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dit_2d_sparse_pack_qkv_bf16(
    const torch::Tensor& q_target,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    int64_t prefix,
    int32_t mode) {
  CHECK_EQ(q_target.dim(), 4);
  CHECK_EQ(q_target.size(0), 1);
  CHECK_EQ(q_target.size(2), 16384);
  CHECK_EQ(q_target.size(3), kHeadDim);
  CHECK(q_target.scalar_type() == torch::kBFloat16 && q_target.is_contiguous());
  CHECK_EQ(k_cache.size(2), prefix + 16384);
  CHECK(k_cache.is_contiguous() && v_cache.is_contiguous());
  const int64_t h_loc = q_target.size(1);

  int32_t win = 48;
  int32_t halo = 8;
  int32_t g_stride_shift = 2;  // 4x4 strided global
  if (mode == 3) {
    win = 64;
    halo = 16;
  } else if (mode == 4) {
    win = 40;
    halo = 4;
  } else if (mode == 5) {
    win = 48;
    halo = 8;
    g_stride_shift = 1;  // 2x2 strided global (3,520 exact tokens)
  } else if (mode == 6) {
    win = 64;
    halo = 16;
    g_stride_shift = 1;  // 64x64 local + 2x2 strided global (3,072 exact tokens)
  }
  const int32_t g_dim = 128 >> g_stride_shift;
  const int32_t pwin = win >> g_stride_shift;
  const int64_t s_kv = prefix + static_cast<int64_t>(win) * win +
                       (static_cast<int64_t>(g_dim) * g_dim -
                        static_cast<int64_t>(pwin) * pwin);

  const auto opts = q_target.options();
  auto q_tiles = torch::empty({16, h_loc, 1024, kHeadDim}, opts);
  auto k_tiles = torch::empty({16, h_loc, s_kv, kHeadDim}, opts);
  auto v_tiles = torch::empty({16, h_loc, s_kv, kHeadDim}, opts);

  const at::cuda::OptionalCUDAGuard guard(q_target.device());
  auto stream = at::cuda::getCurrentCUDAStream();

  dit_2d_sparse_pack_q_kernel<<<dim3(64u, static_cast<uint32_t>(h_loc), 16u),
                                256, 0, stream>>>(
      reinterpret_cast<const uint4*>(q_target.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(q_tiles.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(h_loc));

  dit_2d_sparse_pack_kv_kernel<<<dim3(static_cast<uint32_t>((s_kv + 15) / 16),
                                      static_cast<uint32_t>(2 * h_loc),
                                      16u),
                                 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(k_cache.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const uint4*>(v_cache.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(k_tiles.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(v_tiles.data_ptr<c10::BFloat16>()),
      prefix,
      k_cache.size(2),
      s_kv,
      static_cast<int32_t>(h_loc),
      win,
      halo,
      g_stride_shift);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {std::move(q_tiles), std::move(k_tiles), std::move(v_tiles)};
}

torch::Tensor dit_2d_sparse_unpack_out_bf16(const torch::Tensor& out_tiles) {
  CHECK_EQ(out_tiles.dim(), 4);
  CHECK_EQ(out_tiles.size(0), 16);
  CHECK_EQ(out_tiles.size(2), 1024);
  CHECK_EQ(out_tiles.size(3), kHeadDim);
  CHECK(out_tiles.scalar_type() == torch::kBFloat16);
  CHECK_EQ(out_tiles.stride(3), 1);
  CHECK_EQ(out_tiles.stride(0) % 8, 0);
  CHECK_EQ(out_tiles.stride(1) % 8, 0);
  CHECK_EQ(out_tiles.stride(2) % 8, 0);
  const int64_t h_loc = out_tiles.size(1);
  auto out_full =
      torch::empty({1, h_loc, 16384, kHeadDim}, out_tiles.options());
  const at::cuda::OptionalCUDAGuard guard(out_tiles.device());
  dit_2d_sparse_unpack_out_kernel<<<dim3(64u, static_cast<uint32_t>(h_loc), 16u),
                                    256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(out_tiles.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(out_full.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(h_loc),
      out_tiles.stride(0) / 8,
      out_tiles.stride(1) / 8,
      out_tiles.stride(2) / 8);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_full;
}



void dit_fused_qkv_qknorm_rope_sp_direct_push_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    void* const* peer_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t qkv_base_bytes,
    int64_t k_rel_bytes,
    int64_t v_rel_bytes,
    int64_t kv_len,
    int64_t prefix,
    float eps) {
  CHECK_EQ(projected.dim(), 3);
  CHECK_EQ(projected.size(0), 1);
  const int64_t s_loc = projected.size(1);
  CHECK_EQ(projected.size(2) % (3 * kHeadDim), 0);
  const int64_t num_heads = projected.size(2) / (3 * kHeadDim);
  CHECK(num_heads > 0 && num_heads <= kNumHeads);
  CHECK(projected.scalar_type() == torch::kBFloat16 && projected.is_contiguous());
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK_EQ(num_heads % sp_size, 0);
  const int32_t h_loc = static_cast<int32_t>(num_heads / sp_size);
  const int64_t s_tot = static_cast<int64_t>(sp_size) * s_loc;
  if (s_loc == 0) {
    return;
  }
  SpIpcWritePeers peer_dst{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peer_dst.staging[i] = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(peer_staging[i]) + qkv_base_bytes);
  }
  const uint32_t y_blks = static_cast<uint32_t>((3 * num_heads + 15) / 16);
  const dim3 grid(static_cast<uint32_t>(s_loc), y_blks, 1u);
  const at::cuda::OptionalCUDAGuard guard(projected.device());
  dit_fused_qkv_qknorm_rope_sp_direct_push_kernel<<<
      grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(projected.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(q_norm_weight.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(k_norm_weight.data_ptr<c10::BFloat16>()),
      cosine.data_ptr<float>(),
      sine.data_ptr<float>(),
      peer_dst,
      rank,
      static_cast<int32_t>(num_heads),
      h_loc,
      s_loc,
      s_tot,
      kv_len,
      prefix,
      k_rel_bytes / 2,
      v_rel_bytes / 2,
      eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dit_sp_ipc_barrier_prefix_copy_bf16(
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    const torch::Tensor& k_prefix_src,
    const torch::Tensor& v_prefix_src,
    void* local_k_dst,
    void* local_v_dst,
    int64_t kv_len,
    int64_t prefix,
    int64_t h_loc) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(phase >= 0 && phase < 4);
  SpIpcSignalPeers sigs{};
  for (int32_t i = 0; i < sp_size; ++i) {
    sigs.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(k_prefix_src.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* ks = reinterpret_cast<const uint4*>(k_prefix_src.data_ptr<c10::BFloat16>());
  const auto* vs = reinterpret_cast<const uint4*>(v_prefix_src.data_ptr<c10::BFloat16>());
  auto* kd = reinterpret_cast<uint4*>(local_k_dst);
  auto* vd = reinterpret_cast<uint4*>(local_v_dst);
#define LAUNCH_BP(PVAL, PH)   dit_sp_ipc_barrier_prefix_copy_kernel<PVAL, PH><<<1, 256, 0, stream>>>(       sigs, ks, vs, kd, vd, rank, kv_len, prefix, static_cast<int32_t>(h_loc))
  if (sp_size == 8) {
    if (phase == 0) { LAUNCH_BP(8, 0); }
    else if (phase == 1) { LAUNCH_BP(8, 1); }
    else if (phase == 2) { LAUNCH_BP(8, 2); }
    else { LAUNCH_BP(8, 3); }
  } else if (sp_size == 4) {
    if (phase == 0) { LAUNCH_BP(4, 0); }
    else if (phase == 1) { LAUNCH_BP(4, 1); }
    else if (phase == 2) { LAUNCH_BP(4, 2); }
    else { LAUNCH_BP(4, 3); }
  } else {
    if (phase == 0) { LAUNCH_BP(2, 0); }
    else if (phase == 1) { LAUNCH_BP(2, 1); }
    else if (phase == 2) { LAUNCH_BP(2, 2); }
    else { LAUNCH_BP(2, 3); }
  }
#undef LAUNCH_BP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dit_sp_attn_out_direct_push_bshd_bf16(
    const torch::Tensor& attn_out,
    void* const* peer_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t out_base_bytes) {
  CHECK_EQ(attn_out.dim(), 4);
  CHECK_EQ(attn_out.size(0), 1);
  const int64_t h_loc = attn_out.size(1);
  const int64_t s_tot = attn_out.size(2);
  CHECK_EQ(attn_out.size(3), kHeadDim);
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK_EQ(s_tot % sp_size, 0);
  const int64_t s_loc = s_tot / sp_size;
  CHECK(attn_out.scalar_type() == torch::kBFloat16);
  CHECK_EQ(attn_out.stride(3), 1);
  CHECK_EQ(attn_out.stride(1) % 8, 0);
  CHECK_EQ(attn_out.stride(2) % 8, 0);
  if (s_loc == 0) {
    return;
  }
  SpIpcWritePeers peer_dst{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peer_dst.staging[i] = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(peer_staging[i]) + out_base_bytes);
  }
  const at::cuda::OptionalCUDAGuard guard(attn_out.device());
  if (h_loc == 4) {
    const dim3 grid(static_cast<uint32_t>((s_loc + 3) / 4),
                    static_cast<uint32_t>(sp_size),
                    1u);
    dit_sp_attn_out_direct_push_bshd_h4_kernel<<<
        grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(attn_out.data_ptr<c10::BFloat16>()),
        peer_dst,
        rank,
        sp_size,
        s_loc,
        attn_out.stride(1) / 8,
        attn_out.stride(2) / 8);
  } else {
    const dim3 grid(static_cast<uint32_t>((s_loc + 15) / 16),
                    static_cast<uint32_t>(h_loc),
                    static_cast<uint32_t>(sp_size));
    dit_sp_attn_out_direct_push_bshd_kernel<<<
        grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(attn_out.data_ptr<c10::BFloat16>()),
        peer_dst,
        rank,
        sp_size,
        s_loc,
        static_cast<int32_t>(h_loc),
        attn_out.stride(1) / 8,
        attn_out.stride(2) / 8);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dit_sp_ipc_barrier_phase(
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    const torch::Device& device,
    int32_t num_blocks,
    void* raw_stream) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(phase >= 0 && phase < 4);
  CHECK(num_blocks >= 1 && num_blocks <= kSpIpcBlocks);
  SpIpcSignalPeers sigs{};
  for (int32_t i = 0; i < sp_size; ++i) {
    sigs.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(device);
  cudaStream_t stream = raw_stream != nullptr
                            ? static_cast<cudaStream_t>(raw_stream)
                            : at::cuda::getCurrentCUDAStream().stream();
#define LAUNCH_BO(PVAL, PH)   dit_sp_ipc_barrier_only_kernel<PVAL, PH><<<num_blocks, 128, 0, stream>>>(sigs, rank)
  if (sp_size == 8) {
    if (phase == 0) { LAUNCH_BO(8, 0); }
    else if (phase == 1) { LAUNCH_BO(8, 1); }
    else if (phase == 2) { LAUNCH_BO(8, 2); }
    else { LAUNCH_BO(8, 3); }
  } else if (sp_size == 4) {
    if (phase == 0) { LAUNCH_BO(4, 0); }
    else if (phase == 1) { LAUNCH_BO(4, 1); }
    else if (phase == 2) { LAUNCH_BO(4, 2); }
    else { LAUNCH_BO(4, 3); }
  } else {
    if (phase == 0) { LAUNCH_BO(2, 0); }
    else if (phase == 1) { LAUNCH_BO(2, 1); }
    else if (phase == 2) { LAUNCH_BO(2, 2); }
    else { LAUNCH_BO(2, 3); }
  }
#undef LAUNCH_BO
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dit_fused_qkv_qknorm_rope_sp_direct_push_v2_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    const torch::Tensor& k_prefix_src,
    const torch::Tensor& v_prefix_src,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t qkv_base_bytes,
    int64_t k_rel_bytes,
    int64_t v_rel_bytes,
    int64_t kv_len,
    int64_t prefix,
    float eps,
    int32_t sync_mode) {
  CHECK_EQ(projected.dim(), 3);
  CHECK_EQ(projected.size(0), 1);
  const int64_t s_loc = projected.size(1);
  CHECK_EQ(projected.size(2) % (3 * kHeadDim), 0);
  const int64_t num_heads = projected.size(2) / (3 * kHeadDim);
  CHECK(num_heads > 0 && num_heads <= kNumHeads);
  CHECK(projected.scalar_type() == torch::kBFloat16 && projected.is_contiguous());
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(phase >= 0 && phase < 4);
  CHECK_EQ(num_heads % sp_size, 0);
  const int32_t h_loc = static_cast<int32_t>(num_heads / sp_size);
  const int64_t s_tot = static_cast<int64_t>(sp_size) * s_loc;
  if (s_loc == 0) {
    return;
  }
  SpIpcWritePeers peer_dst{};
  SpIpcSignalPeers sigs{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peer_dst.staging[i] = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(peer_staging[i]) + qkv_base_bytes);
    sigs.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(projected.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* proj_ptr = reinterpret_cast<const __nv_bfloat16*>(projected.data_ptr<c10::BFloat16>());
  const auto* qw_ptr = reinterpret_cast<const __nv_bfloat16*>(q_norm_weight.data_ptr<c10::BFloat16>());
  const auto* kw_ptr = reinterpret_cast<const __nv_bfloat16*>(k_norm_weight.data_ptr<c10::BFloat16>());
  const auto* k_pfx_ptr = reinterpret_cast<const uint4*>(k_prefix_src.data_ptr<c10::BFloat16>());
  const auto* v_pfx_ptr = reinterpret_cast<const uint4*>(v_prefix_src.data_ptr<c10::BFloat16>());

  constexpr int32_t kTileT = 32;
  const int64_t qkv_tiles = ((s_loc + kTileT - 1) / kTileT) * static_cast<int64_t>(3 * h_loc) * sp_size;
  const int64_t pfx_tiles = (static_cast<int64_t>(h_loc) * prefix * 16 + 255) / 256;
  const int64_t total_work = qkv_tiles + pfx_tiles;
  const bool need_post_flush = (sync_mode != 0);
  static const int64_t fused_max_s = []() {
    const char* e = std::getenv("XLLM_SP_V2_QKV_FUSED_MAX_S");
    return (e != nullptr && e[0] != '\0') ? std::stoll(e) : 128LL;
  }();
  const bool use_fused =
      (!need_post_flush && s_loc <= fused_max_s && total_work > 0);
  const uint32_t grid = static_cast<uint32_t>(
      use_fused ? std::min<int64_t>(total_work, 240) : total_work);

#define LAUNCH_QKV_V2(PVAL, HL, FBAR)                                          \
  dit_fused_qkv_qknorm_rope_sp_direct_push_v2_kernel<PVAL, HL, kTileT, FBAR>   \
      <<<grid, 256, 0, stream>>>(                                              \
          proj_ptr, qw_ptr, kw_ptr, cosine.data_ptr<float>(),                  \
          sine.data_ptr<float>(), k_pfx_ptr, v_pfx_ptr, peer_dst, sigs, rank,  \
          static_cast<int32_t>(num_heads), h_loc, s_loc, s_tot, kv_len,        \
          prefix, k_rel_bytes / 2, v_rel_bytes / 2, eps, phase)

#define DISPATCH_QKV_P(PVAL)                                                   \
  do {                                                                         \
    if (use_fused) {                                                           \
      if (h_loc == 4) { LAUNCH_QKV_V2(PVAL, 4, 1); }                           \
      else if (h_loc == 8) { LAUNCH_QKV_V2(PVAL, 8, 1); }                      \
      else { LAUNCH_QKV_V2(PVAL, 0, 1); }                                      \
    } else {                                                                   \
      if (h_loc == 4) { LAUNCH_QKV_V2(PVAL, 4, 0); }                           \
      else if (h_loc == 8) { LAUNCH_QKV_V2(PVAL, 8, 0); }                      \
      else { LAUNCH_QKV_V2(PVAL, 0, 0); }                                      \
      if (!need_post_flush) {                                                  \
        dit_sp_ipc_v2_sep_1cta_barrier_kernel<PVAL, 0><<<1, 128, 0, stream>>>( \
            sigs, rank, phase);                                                \
      } else {                                                                 \
        dit_sp_ipc_v2_sep_1cta_barrier_kernel<PVAL, 1><<<1, 128, 0, stream>>>( \
            sigs, rank, phase);                                                \
      }                                                                        \
    }                                                                          \
  } while (0)

  if (sp_size == 8) { DISPATCH_QKV_P(8); }
  else if (sp_size == 4) { DISPATCH_QKV_P(4); }
  else { DISPATCH_QKV_P(2); }
#undef DISPATCH_QKV_P
#undef LAUNCH_QKV_V2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dit_sp_attn_out_direct_push_bshd_v2_bf16(
    const torch::Tensor& attn_out,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t out_base_bytes,
    int32_t sync_mode) {
  CHECK_EQ(attn_out.dim(), 4);
  CHECK_EQ(attn_out.size(0), 1);
  const int64_t h_loc = attn_out.size(1);
  const int64_t s_tot = attn_out.size(2);
  CHECK_EQ(attn_out.size(3), kHeadDim);
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(phase >= 0 && phase < 4);
  CHECK_EQ(s_tot % sp_size, 0);
  const int64_t s_loc = s_tot / sp_size;
  CHECK(attn_out.scalar_type() == torch::kBFloat16);
  CHECK_EQ(attn_out.stride(3), 1);
  CHECK_EQ(attn_out.stride(1) % 8, 0);
  CHECK_EQ(attn_out.stride(2) % 8, 0);
  if (s_loc == 0) {
    return;
  }
  SpIpcWritePeers peer_dst{};
  SpIpcSignalPeers sigs{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peer_dst.staging[i] = reinterpret_cast<__nv_bfloat16*>(
        static_cast<uint8_t*>(peer_staging[i]) + out_base_bytes);
    sigs.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(attn_out.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* src_ptr = reinterpret_cast<const uint4*>(attn_out.data_ptr<c10::BFloat16>());
  const int64_t stride_h_u4 = attn_out.stride(1) / 8;
  const int64_t stride_s_u4 = attn_out.stride(2) / 8;

  const bool need_post_flush = (sync_mode != 0);

#define DISPATCH_OUT_P(PVAL)                                                   \
  do {                                                                         \
    if (h_loc == 4) {                                                          \
      if (!need_post_flush) {                                                  \
        if (s_loc <= 128) {                                                    \
          const int64_t tw = ((s_loc + 15) / 16) * PVAL;                       \
          const uint32_t g = static_cast<uint32_t>(std::min<int64_t>(tw, 240));\
          dit_sp_attn_out_direct_push_bshd_h4_v2_kernel<PVAL, 16, 1, 4>        \
              <<<g, 256, 0, stream>>>(                                         \
                  src_ptr, peer_dst, sigs, rank, s_loc, stride_h_u4,           \
                  stride_s_u4, phase);                                         \
        } else {                                                               \
          const int64_t tw = ((s_loc + 7) / 8) * PVAL;                         \
          const uint32_t g = static_cast<uint32_t>(std::min<int64_t>(tw, 120));\
          dit_sp_attn_out_direct_push_bshd_h4_v2_kernel<PVAL, 8, 1, 2>         \
              <<<g, 256, 0, stream>>>(                                         \
                  src_ptr, peer_dst, sigs, rank, s_loc, stride_h_u4,           \
                  stride_s_u4, phase);                                         \
        }                                                                      \
      } else {                                                                 \
        const uint32_t g = static_cast<uint32_t>(((s_loc + 15) / 16) * PVAL);  \
        dit_sp_attn_out_direct_push_bshd_h4_v2_kernel<PVAL, 16, 0, 4>          \
            <<<g, 256, 0, stream>>>(                                           \
                src_ptr, peer_dst, sigs, rank, s_loc, stride_h_u4,             \
                stride_s_u4, phase);                                           \
        dit_sp_ipc_v2_sep_1cta_barrier_kernel<PVAL, 1><<<1, 128, 0, stream>>>( \
            sigs, rank, phase);                                                \
      }                                                                        \
    } else if (h_loc == 8) {                                                   \
      if (!need_post_flush) {                                                  \
        const int64_t tw = ((s_loc + 7) / 8) * PVAL;                           \
        const uint32_t g = static_cast<uint32_t>(                              \
            std::min<int64_t>(tw, (s_loc <= 256) ? 240 : 120));                \
        dit_sp_attn_out_direct_push_bshd_h8_v2_kernel<PVAL, 8, 1, 2>           \
            <<<g, 256, 0, stream>>>(                                           \
                src_ptr, peer_dst, sigs, rank, s_loc, stride_h_u4,             \
                stride_s_u4, phase);                                           \
      } else {                                                                 \
        const uint32_t g = static_cast<uint32_t>(((s_loc + 7) / 8) * PVAL);    \
        dit_sp_attn_out_direct_push_bshd_h8_v2_kernel<PVAL, 8, 0, 4>           \
            <<<g, 256, 0, stream>>>(                                           \
                src_ptr, peer_dst, sigs, rank, s_loc, stride_h_u4,             \
                stride_s_u4, phase);                                           \
        dit_sp_ipc_v2_sep_1cta_barrier_kernel<PVAL, 1><<<1, 128, 0, stream>>>( \
            sigs, rank, phase);                                                \
      }                                                                        \
    } else {                                                                   \
      const uint32_t g =                                                       \
          static_cast<uint32_t>(((s_loc + 15) / 16) * h_loc * PVAL);           \
      dit_sp_attn_out_direct_push_bshd_generic_v2_kernel<PVAL>                 \
          <<<g, 256, 0, stream>>>(                                             \
              src_ptr, peer_dst, rank, s_loc, static_cast<int32_t>(h_loc),     \
              stride_h_u4, stride_s_u4);                                       \
      if (!need_post_flush) {                                                  \
        dit_sp_ipc_v2_sep_1cta_barrier_kernel<PVAL, 0><<<1, 128, 0, stream>>>( \
            sigs, rank, phase);                                                \
      } else {                                                                 \
        dit_sp_ipc_v2_sep_1cta_barrier_kernel<PVAL, 1><<<1, 128, 0, stream>>>( \
            sigs, rank, phase);                                                \
      }                                                                        \
    }                                                                          \
  } while (0)

  if (sp_size == 8) { DISPATCH_OUT_P(8); }
  else if (sp_size == 4) { DISPATCH_OUT_P(4); }
  else { DISPATCH_OUT_P(2); }
#undef DISPATCH_OUT_P
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dit_fused_qkv_qknorm_rope_sp_pack_group_into_bf16(
    const torch::Tensor& projected_group,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    int64_t sp_size,
    int64_t h_half,
    float eps,
    void* dst_staging,
    int64_t dst_staging_bytes) {
  CHECK_EQ(projected_group.dim(), 3);
  CHECK_EQ(projected_group.size(0), 1);
  const int64_t s_loc = projected_group.size(1);
  const int64_t group_heads = sp_size * h_half;
  CHECK_EQ(projected_group.size(2), 3 * group_heads * kHeadDim);
  CHECK(projected_group.scalar_type() == torch::kBFloat16 &&
        projected_group.is_contiguous());
  const int64_t needed_bytes = 3 * group_heads * s_loc * kHeadDim * 2;
  CHECK(dst_staging != nullptr && needed_bytes <= dst_staging_bytes);
  if (s_loc == 0) {
    return;
  }
  const uint32_t y_blks = static_cast<uint32_t>((3 * group_heads + 15) / 16);
  const dim3 grid(static_cast<uint32_t>(s_loc), y_blks, 1u);
  const at::cuda::OptionalCUDAGuard guard(projected_group.device());
  dit_fused_qkv_qknorm_rope_sp_pack_group_kernel<<<
      grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(
          projected_group.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          q_norm_weight.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(
          k_norm_weight.data_ptr<c10::BFloat16>()),
      cosine.data_ptr<float>(),
      sine.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(dst_staging),
      s_loc,
      static_cast<int32_t>(sp_size),
      static_cast<int32_t>(h_half),
      eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dit_sp_ipc_pull_unpack_qkv_group_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t slot_offset_bytes,
    int64_t s_loc,
    int64_t h_half,
    int64_t h_offset,
    torch::Tensor& q_out_group,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset,
    int32_t num_blocks,
    void* raw_stream) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(phase >= 0 && phase < 4);
  CHECK(num_blocks >= 1 && num_blocks <= kSpIpcBlocks);
  const int64_t s_tot = static_cast<int64_t>(sp_size) * s_loc;
  const int64_t kv_len = k_dst.size(2);
  if (s_loc == 0) {
    return;
  }
  SpIpcPeerTable peers{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peers.staging[i] = reinterpret_cast<const uint4*>(
        static_cast<const uint8_t*>(peer_staging[i]) + slot_offset_bytes);
    peers.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(k_dst.device());
  cudaStream_t stream = raw_stream != nullptr
                            ? static_cast<cudaStream_t>(raw_stream)
                            : at::cuda::getCurrentCUDAStream().stream();
  auto* q_ptr = reinterpret_cast<uint4*>(q_out_group.data_ptr<c10::BFloat16>());
  auto* k_ptr = reinterpret_cast<uint4*>(k_dst.data_ptr<c10::BFloat16>());
  auto* v_ptr = reinterpret_cast<uint4*>(v_dst.data_ptr<c10::BFloat16>());
#define LAUNCH_PQG(PVAL, PH)   dit_sp_ipc_pull_unpack_qkv_group_kernel<PVAL, PH><<<num_blocks, 512, 0, stream>>>(       peers, q_ptr, k_ptr, v_ptr, rank, s_loc, s_tot, kv_len, kv_offset,       static_cast<int32_t>(h_half), static_cast<int32_t>(h_offset))
  if (sp_size == 8) {
    if (phase == 0) { LAUNCH_PQG(8, 0); }
    else if (phase == 1) { LAUNCH_PQG(8, 1); }
    else if (phase == 2) { LAUNCH_PQG(8, 2); }
    else { LAUNCH_PQG(8, 3); }
  } else if (sp_size == 4) {
    if (phase == 0) { LAUNCH_PQG(4, 0); }
    else if (phase == 1) { LAUNCH_PQG(4, 1); }
    else if (phase == 2) { LAUNCH_PQG(4, 2); }
    else { LAUNCH_PQG(4, 3); }
  } else {
    if (phase == 0) { LAUNCH_PQG(2, 0); }
    else if (phase == 1) { LAUNCH_PQG(2, 1); }
    else if (phase == 2) { LAUNCH_PQG(2, 2); }
    else { LAUNCH_PQG(2, 3); }
  }
#undef LAUNCH_PQG
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dit_sp_pack_attn_out_group_into_bf16(
    const torch::Tensor& attn_out_group,
    int64_t sp_size,
    void* dst_staging,
    int64_t dst_staging_bytes) {
  dit_sp_pack_attn_out_into_bf16(
      attn_out_group, sp_size, dst_staging, dst_staging_bytes);
}

void dit_sp_ipc_pull_attn_out_group_bshd_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t slot_offset_bytes,
    int64_t s_loc,
    int64_t h_loc,
    int64_t h_half,
    int64_t h_offset,
    torch::Tensor& out_bshd,
    int32_t num_blocks,
    void* raw_stream) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(phase >= 0 && phase < 4);
  CHECK(num_blocks >= 1 && num_blocks <= kSpIpcBlocks);
  if (s_loc == 0) {
    return;
  }
  SpIpcPeerTable peers{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peers.staging[i] = reinterpret_cast<const uint4*>(
        static_cast<const uint8_t*>(peer_staging[i]) + slot_offset_bytes);
    peers.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(out_bshd.device());
  cudaStream_t stream = raw_stream != nullptr
                            ? static_cast<cudaStream_t>(raw_stream)
                            : at::cuda::getCurrentCUDAStream().stream();
  auto* dst_ptr = reinterpret_cast<uint4*>(out_bshd.data_ptr<c10::BFloat16>());
#define LAUNCH_POG(PVAL, PH)   dit_sp_ipc_pull_attn_out_group_bshd_kernel<PVAL, PH><<<num_blocks, 512, 0, stream>>>(       peers, dst_ptr, rank, s_loc, static_cast<int32_t>(h_loc),       static_cast<int32_t>(h_half), static_cast<int32_t>(h_offset))
  if (sp_size == 8) {
    if (phase == 0) { LAUNCH_POG(8, 0); }
    else if (phase == 1) { LAUNCH_POG(8, 1); }
    else if (phase == 2) { LAUNCH_POG(8, 2); }
    else { LAUNCH_POG(8, 3); }
  } else if (sp_size == 4) {
    if (phase == 0) { LAUNCH_POG(4, 0); }
    else if (phase == 1) { LAUNCH_POG(4, 1); }
    else if (phase == 2) { LAUNCH_POG(4, 2); }
    else { LAUNCH_POG(4, 3); }
  } else {
    if (phase == 0) { LAUNCH_POG(2, 0); }
    else if (phase == 1) { LAUNCH_POG(2, 1); }
    else if (phase == 2) { LAUNCH_POG(2, 2); }
    else { LAUNCH_POG(2, 3); }
  }
#undef LAUNCH_POG
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


torch::Tensor dit_sp_ipc_zpull_qknorm_rope_unpack_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t qkv_slot_offset_bytes,
    int64_t s_loc,
    int64_t h_loc,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& full_cosine,
    const torch::Tensor& full_sine,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset,
    float eps) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(phase >= 0 && phase < 4);
  const int64_t s_tot = static_cast<int64_t>(sp_size) * s_loc;
  CHECK_EQ(k_dst.dim(), 4);
  CHECK_EQ(v_dst.dim(), 4);
  CHECK_EQ(k_dst.size(1), h_loc);
  CHECK_EQ(k_dst.size(3), kHeadDim);
  CHECK(k_dst.is_contiguous() && v_dst.is_contiguous());
  CHECK(full_cosine.sizes() == torch::IntArrayRef({s_tot, kPairsPerHead}));
  CHECK(full_sine.sizes() == full_cosine.sizes());
  CHECK(full_cosine.scalar_type() == torch::kFloat32 && full_cosine.is_contiguous());
  CHECK(full_sine.scalar_type() == torch::kFloat32 && full_sine.is_contiguous());
  const int64_t kv_len = k_dst.size(2);
  CHECK_LE(kv_offset + s_tot, kv_len);

  auto q_out = torch::empty({1, h_loc, s_tot, kHeadDim}, k_dst.options());
  if (s_loc == 0) {
    return q_out;
  }
  SpIpcPeerTable peers{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peers.staging[i] = reinterpret_cast<const uint4*>(
        static_cast<uint8_t*>(peer_staging[i]) + qkv_slot_offset_bytes);
    peers.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(k_dst.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* qw = reinterpret_cast<const __nv_bfloat16*>(q_norm_weight.data_ptr<c10::BFloat16>());
  auto* kw = reinterpret_cast<const __nv_bfloat16*>(k_norm_weight.data_ptr<c10::BFloat16>());
  auto* q_ptr = reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<c10::BFloat16>());
  auto* k_ptr = reinterpret_cast<__nv_bfloat16*>(k_dst.data_ptr<c10::BFloat16>());
  auto* v_ptr = reinterpret_cast<__nv_bfloat16*>(v_dst.data_ptr<c10::BFloat16>());
#define LAUNCH_ZP(PVAL, PH) \
  dit_sp_ipc_zpull_qknorm_rope_unpack_kernel<PVAL, PH><<<kSpIpcBlocks, 512, 0, stream>>>( \
      peers, qw, kw, full_cosine.data_ptr<float>(), full_sine.data_ptr<float>(), \
      q_ptr, k_ptr, v_ptr, rank, s_loc, s_tot, kv_len, kv_offset, \
      static_cast<int32_t>(h_loc), eps)
  if (sp_size == 8) {
    if (phase == 0) { LAUNCH_ZP(8, 0); }
    else if (phase == 1) { LAUNCH_ZP(8, 1); }
    else if (phase == 2) { LAUNCH_ZP(8, 2); }
    else { LAUNCH_ZP(8, 3); }
  } else if (sp_size == 4) {
    if (phase == 0) { LAUNCH_ZP(4, 0); }
    else if (phase == 1) { LAUNCH_ZP(4, 1); }
    else if (phase == 2) { LAUNCH_ZP(4, 2); }
    else { LAUNCH_ZP(4, 3); }
  } else {
    if (phase == 0) { LAUNCH_ZP(2, 0); }
    else if (phase == 1) { LAUNCH_ZP(2, 1); }
    else if (phase == 2) { LAUNCH_ZP(2, 2); }
    else { LAUNCH_ZP(2, 3); }
  }
#undef LAUNCH_ZP
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q_out;
}

torch::Tensor dit_sp_ipc_pull_attn_out_bshd_phase_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t out_slot_offset_bytes,
    int64_t s_loc,
    int64_t h_loc,
    const torch::TensorOptions& options) {
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(phase >= 0 && phase < 4);
  const int64_t total_heads = static_cast<int64_t>(sp_size) * h_loc;
  auto out_bshd = torch::empty({1, s_loc, total_heads * kHeadDim}, options);
  if (s_loc == 0) {
    return out_bshd;
  }
  SpIpcPeerTable peers{};
  for (int32_t i = 0; i < sp_size; ++i) {
    peers.staging[i] = reinterpret_cast<const uint4*>(
        static_cast<uint8_t*>(peer_staging[i]) + out_slot_offset_bytes);
    peers.signals[i] = reinterpret_cast<SpIpcSignal*>(peer_signals[i]);
  }
  const at::cuda::OptionalCUDAGuard guard(options.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto* dst = reinterpret_cast<uint4*>(out_bshd.data_ptr<c10::BFloat16>());
#define LAUNCH_PO(PVAL, PH) \
  dit_sp_ipc_pull_attn_out_bshd_phase_kernel<PVAL, PH><<<kSpIpcBlocks, 512, 0, stream>>>( \
      peers, dst, rank, s_loc, static_cast<int32_t>(h_loc))
  if (sp_size == 8) {
    if (phase == 0) { LAUNCH_PO(8, 0); }
    else if (phase == 1) { LAUNCH_PO(8, 1); }
    else if (phase == 2) { LAUNCH_PO(8, 2); }
    else { LAUNCH_PO(8, 3); }
  } else if (sp_size == 4) {
    if (phase == 0) { LAUNCH_PO(4, 0); }
    else if (phase == 1) { LAUNCH_PO(4, 1); }
    else if (phase == 2) { LAUNCH_PO(4, 2); }
    else { LAUNCH_PO(4, 3); }
  } else {
    if (phase == 0) { LAUNCH_PO(2, 0); }
    else if (phase == 1) { LAUNCH_PO(2, 1); }
    else if (phase == 2) { LAUNCH_PO(2, 2); }
    else { LAUNCH_PO(2, 3); }
  }
#undef LAUNCH_PO
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_bshd;
}


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
dit_2d_sparse_pack_qkv_split_bf16(
    const torch::Tensor& q_target,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    int64_t prefix,
    int32_t mode) {
  CHECK_EQ(q_target.dim(), 4);
  CHECK_EQ(q_target.size(0), 1);
  CHECK_EQ(q_target.size(2), 16384);
  CHECK_EQ(q_target.size(3), kHeadDim);
  CHECK(q_target.scalar_type() == torch::kBFloat16 && q_target.is_contiguous());
  CHECK_EQ(k_cache.size(2), prefix + 16384);
  CHECK(k_cache.scalar_type() == torch::kBFloat16 && k_cache.is_contiguous());
  CHECK(v_cache.sizes() == k_cache.sizes() &&
        v_cache.scalar_type() == torch::kBFloat16 && v_cache.is_contiguous());
  const int64_t h_loc = q_target.size(1);
  const int32_t win = 48;
  const int32_t halo = 8;
  const int32_t g_stride_shift = (mode == 11) ? 1 : 2;  // 11: 2x2 global, 10: 4x4 global
  const int32_t g_dim = 128 >> g_stride_shift;
  const int32_t pwin = win >> g_stride_shift;
  const int64_t loc_kv_len = prefix + static_cast<int64_t>(win) * win;
  const int64_t glb_kv_len =
      static_cast<int64_t>(g_dim) * g_dim - static_cast<int64_t>(pwin) * pwin;
  const int64_t total_kv_len = loc_kv_len + glb_kv_len;

  const auto opts = q_target.options();
  auto q_tiles = torch::empty({16, h_loc, 1024, kHeadDim}, opts);
  auto k_loc = torch::empty({16, h_loc, loc_kv_len, kHeadDim}, opts);
  auto v_loc = torch::empty({16, h_loc, loc_kv_len, kHeadDim}, opts);
  auto k_glb = torch::empty({16, h_loc, glb_kv_len, kHeadDim}, opts);
  auto v_glb = torch::empty({16, h_loc, glb_kv_len, kHeadDim}, opts);

  const at::cuda::OptionalCUDAGuard guard(q_target.device());
  auto stream = at::cuda::getCurrentCUDAStream();

  dit_2d_sparse_pack_q_kernel<<<dim3(64u, static_cast<uint32_t>(h_loc), 16u),
                                256, 0, stream>>>(
      reinterpret_cast<const uint4*>(q_target.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(q_tiles.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(h_loc));

  dit_2d_sparse_pack_kv_split_kernel<<<
      dim3(static_cast<uint32_t>((total_kv_len + 15) / 16),
           static_cast<uint32_t>(2 * h_loc),
           16u),
      256, 0, stream>>>(
      reinterpret_cast<const uint4*>(k_cache.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const uint4*>(v_cache.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(k_loc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(v_loc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(k_glb.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(v_glb.data_ptr<c10::BFloat16>()),
      prefix,
      k_cache.size(2),
      loc_kv_len,
      glb_kv_len,
      static_cast<int32_t>(h_loc),
      win,
      halo,
      g_stride_shift);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {std::move(q_tiles), std::move(k_loc), std::move(v_loc),
          std::move(k_glb), std::move(v_glb)};
}

torch::Tensor dit_2d_sparse_lse_merge_unpack_out_bf16(
    const torch::Tensor& out_loc,
    const torch::Tensor& lse_loc,
    const torch::Tensor& out_glb,
    const torch::Tensor& lse_glb,
    float glb_lse_bias) {
  CHECK_EQ(out_loc.dim(), 4);
  CHECK_EQ(out_loc.size(0), 16);
  CHECK_EQ(out_loc.size(2), 1024);
  CHECK_EQ(out_loc.size(3), kHeadDim);
  CHECK(out_loc.scalar_type() == torch::kBFloat16);
  CHECK(out_glb.sizes() == out_loc.sizes() &&
        out_glb.scalar_type() == torch::kBFloat16);
  CHECK_EQ(out_loc.stride(3), 1);
  CHECK_EQ(out_glb.stride(3), 1);
  CHECK_EQ(out_loc.stride(0) % 8, 0);
  CHECK_EQ(out_loc.stride(1) % 8, 0);
  CHECK_EQ(out_loc.stride(2) % 8, 0);
  CHECK_EQ(out_glb.stride(0) % 8, 0);
  CHECK_EQ(out_glb.stride(1) % 8, 0);
  CHECK_EQ(out_glb.stride(2) % 8, 0);
  const int64_t h_loc = out_loc.size(1);
  auto ll_c = lse_loc.to(torch::kFloat32).contiguous();
  auto lg_c = lse_glb.to(torch::kFloat32).contiguous();
  CHECK_EQ(ll_c.numel(), 16 * h_loc * 1024);
  CHECK_EQ(lg_c.numel(), 16 * h_loc * 1024);

  auto out_full =
      torch::empty({1, h_loc, 16384, kHeadDim}, out_loc.options());
  const at::cuda::OptionalCUDAGuard guard(out_loc.device());
  dit_2d_sparse_lse_merge_unpack_out_kernel<<<
      dim3(64u, static_cast<uint32_t>(h_loc), 16u),
      256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(out_loc.data_ptr<c10::BFloat16>()),
      ll_c.data_ptr<float>(),
      reinterpret_cast<const uint4*>(out_glb.data_ptr<c10::BFloat16>()),
      lg_c.data_ptr<float>(),
      reinterpret_cast<uint4*>(out_full.data_ptr<c10::BFloat16>()),
      static_cast<int32_t>(h_loc),
      out_loc.stride(0) / 8,
      out_loc.stride(1) / 8,
      out_loc.stride(2) / 8,
      out_glb.stride(0) / 8,
      out_glb.stride(1) / 8,
      out_glb.stride(2) / 8,
      glb_lse_bias);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_full;
}

std::pair<torch::Tensor, torch::Tensor> dit_cfg_ipc_exchange_bf16(
    const torch::Tensor& local_noise,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int64_t slot_bytes) {
  CHECK(rank == 0 || rank == 1);
  CHECK(local_noise.scalar_type() == torch::kBFloat16);
  const auto loc_c = local_noise.contiguous();
  const int64_t numel = loc_c.numel();
  const int64_t nbytes = numel * 2;
  CHECK_EQ(numel % 8, 0);
  CHECK_LE(nbytes, slot_bytes);
  auto peer_out = torch::empty_like(loc_c);
  if (numel == 0) {
    return rank == 0 ? std::make_pair(loc_c, peer_out)
                     : std::make_pair(peer_out, loc_c);
  }
  const int32_t peer = 1 - rank;
  const at::cuda::OptionalCUDAGuard guard(loc_c.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dit_cfg_ipc_exchange_bf16_kernel<<<1, 512, 0, stream>>>(
      reinterpret_cast<const uint4*>(loc_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<uint4*>(peer_staging[peer]),
      reinterpret_cast<const uint4*>(peer_staging[rank]),
      reinterpret_cast<uint4*>(peer_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<SpIpcSignal*>(peer_signals[rank]),
      reinterpret_cast<SpIpcSignal*>(peer_signals[peer]),
      rank,
      numel >> 3,
      slot_bytes >> 4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return rank == 0 ? std::make_pair(loc_c, peer_out)
                   : std::make_pair(peer_out, loc_c);
}

torch::Tensor dit_cfg_ipc_combine_euler_bf16(
    const torch::Tensor& sample,
    const torch::Tensor& local_noise,
    const torch::Tensor& delta_sigma,
    float cfg_scale,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int64_t slot_bytes) {
  CHECK(rank == 0 || rank == 1);
  CHECK(sample.sizes() == local_noise.sizes());
  CHECK(sample.scalar_type() == torch::kBFloat16);
  CHECK(local_noise.scalar_type() == torch::kBFloat16);
  const auto s_c = sample.contiguous();
  const auto loc_c = local_noise.contiguous();
  const auto dt_f = delta_sigma.scalar_type() == torch::kFloat32
                        ? delta_sigma
                        : delta_sigma.to(torch::kFloat32);
  const int64_t numel = s_c.numel();
  const int64_t nbytes = numel * 2;
  CHECK_EQ(numel % 8, 0);
  CHECK_LE(nbytes, slot_bytes);
  auto out = torch::empty_like(s_c);
  if (numel == 0) {
    return out;
  }
  const int32_t peer = 1 - rank;
  const at::cuda::OptionalCUDAGuard guard(s_c.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dit_cfg_ipc_combine_euler_bf16_kernel<<<1, 512, 0, stream>>>(
      reinterpret_cast<const uint4*>(s_c.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const uint4*>(loc_c.data_ptr<c10::BFloat16>()),
      dt_f.data_ptr<float>(),
      reinterpret_cast<uint4*>(peer_staging[peer]),
      reinterpret_cast<const uint4*>(peer_staging[rank]),
      reinterpret_cast<uint4*>(out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<SpIpcSignal*>(peer_signals[rank]),
      reinterpret_cast<SpIpcSignal*>(peer_signals[peer]),
      rank,
      numel >> 3,
      slot_bytes >> 4,
      cfg_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor dit_cfg_ipc_combine_euler_fp32_acc_bf16(
    torch::Tensor& latents_f32,
    const torch::Tensor& local_noise,
    const torch::Tensor& delta_sigma,
    float cfg_scale,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int64_t slot_bytes) {
  CHECK(rank == 0 || rank == 1);
  CHECK(latents_f32.sizes() == local_noise.sizes());
  CHECK(latents_f32.scalar_type() == torch::kFloat32 &&
        latents_f32.is_contiguous());
  CHECK(local_noise.scalar_type() == torch::kBFloat16);
  const auto loc_c = local_noise.contiguous();
  const auto dt_f = delta_sigma.scalar_type() == torch::kFloat32
                        ? delta_sigma
                        : delta_sigma.to(torch::kFloat32);
  const int64_t numel = latents_f32.numel();
  const int64_t nbytes = numel * 2;
  CHECK_EQ(numel % 8, 0);
  CHECK_LE(nbytes, slot_bytes);
  auto out = torch::empty_like(loc_c);
  if (numel == 0) {
    return out;
  }
  const int32_t peer = 1 - rank;
  const at::cuda::OptionalCUDAGuard guard(latents_f32.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dit_cfg_ipc_combine_euler_fp32_acc_bf16_kernel<<<1, 512, 0, stream>>>(
      latents_f32.data_ptr<float>(),
      reinterpret_cast<const uint4*>(loc_c.data_ptr<c10::BFloat16>()),
      dt_f.data_ptr<float>(),
      reinterpret_cast<uint4*>(peer_staging[peer]),
      reinterpret_cast<const uint4*>(peer_staging[rank]),
      reinterpret_cast<uint4*>(out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<SpIpcSignal*>(peer_signals[rank]),
      reinterpret_cast<SpIpcSignal*>(peer_signals[peer]),
      rank,
      numel >> 3,
      slot_bytes >> 4,
      cfg_scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace xllm::kernel::musa
