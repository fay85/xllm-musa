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
    float eps) {
  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(blockIdx.y) * 8 +
                       (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t b = static_cast<int64_t>(blockIdx.z);

  const int32_t kind = warp >> 5;   // 0=Q, 1=K, 2=V
  const int32_t head = warp & 31;   // 0..31

  const int64_t src_base =
      (b * seq_len + s) * (3 * kNumHeads * kHeadDim) +
      static_cast<int64_t>(kind) * (kNumHeads * kHeadDim) +
      static_cast<int64_t>(head) * kHeadDim;
  typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
  typedef float f32x4_t __attribute__((ext_vector_type(4)));

  const bf16x4_t raw =
      reinterpret_cast<const bf16x4_t*>(projected + src_base)[lane];

  if (kind == 2) {
    const int64_t v_base =
        ((b * kNumHeads + head) * kv_len + kv_offset + s) * kHeadDim;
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
    const int64_t q_base = ((b * kNumHeads + head) * seq_len + s) * kHeadDim;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(q_dst + q_base)[lane], out_box.u);
  } else {
    const int64_t k_base =
        ((b * kNumHeads + head) * kv_len + kv_offset + s) * kHeadDim;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(k_dst + k_base)[lane], out_box.u);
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
    float eps) {
  typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
  typedef float f32x4_t __attribute__((ext_vector_type(4)));

  const int64_t s = static_cast<int64_t>(blockIdx.x);
  const int32_t warp = static_cast<int32_t>(blockIdx.y) * 8 +
                       (static_cast<int32_t>(threadIdx.x) >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int64_t b = static_cast<int64_t>(blockIdx.z);  // 0=pos, 1=neg

  const int32_t kind = warp >> 5;
  const int32_t head = warp & 31;

  const int64_t src_base =
      (b * seq_len + s) * (3 * kNumHeads * kHeadDim) +
      static_cast<int64_t>(kind) * (kNumHeads * kHeadDim) +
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
    const int64_t q_base = ((b * kNumHeads + head) * seq_len + s) * kHeadDim;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(q_dst + q_base)[lane], out_box.u);
  } else {
    __nv_bfloat16* k_ptr = (b == 0) ? k_pos : k_neg;
    const int64_t k_base =
        (static_cast<int64_t>(head) * kv_len + kv_off + s) * kHeadDim;
    store_b64_slc_new(&reinterpret_cast<uint64_t*>(k_ptr + k_base)[lane], out_box.u);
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
  CHECK_EQ(projected.size(2), 3 * kNumHeads * kHeadDim);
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
  CHECK_EQ(k_dst.dim(), 4);
  CHECK(k_dst.sizes() == v_dst.sizes());
  CHECK_EQ(k_dst.size(0), batch);
  CHECK_EQ(k_dst.size(1), kNumHeads);
  CHECK_EQ(k_dst.size(3), kHeadDim);
  CHECK(k_dst.scalar_type() == torch::kBFloat16 && k_dst.is_contiguous());
  CHECK(v_dst.scalar_type() == torch::kBFloat16 && v_dst.is_contiguous());
  const int64_t kv_len = k_dst.size(2);
  CHECK_GE(kv_offset, 0);
  CHECK_LE(kv_offset + seq_len, kv_len);

  auto q_out = torch::empty({batch, kNumHeads, seq_len, kHeadDim},
                            projected.options());
  if (batch == 0 || seq_len == 0) {
    return q_out;
  }

  const dim3 grid(static_cast<uint32_t>(seq_len), 12u,
                  static_cast<uint32_t>(batch));
  const at::cuda::OptionalCUDAGuard guard(projected.device());
  dit_fused_qkv_qknorm_rope_kv_kernel<<<grid,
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
      reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(k_dst.data_ptr<c10::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(v_dst.data_ptr<c10::BFloat16>()),
      seq_len,
      kv_len,
      kv_offset,
      eps);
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
  CHECK_EQ(projected_pair.size(2), 3 * kNumHeads * kHeadDim);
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
  CHECK_EQ(k_pos.dim(), 4);
  CHECK_EQ(k_neg.dim(), 4);
  CHECK(k_pos.sizes() == v_pos.sizes() && k_neg.sizes() == v_neg.sizes());
  CHECK_EQ(k_pos.size(0), 1);
  CHECK_EQ(k_neg.size(0), 1);
  CHECK_EQ(k_pos.size(1), kNumHeads);
  CHECK_EQ(k_neg.size(1), kNumHeads);
  CHECK_EQ(k_pos.size(3), kHeadDim);
  CHECK_EQ(k_neg.size(3), kHeadDim);
  CHECK(k_pos.is_contiguous() && v_pos.is_contiguous() &&
        k_neg.is_contiguous() && v_neg.is_contiguous());
  CHECK_LE(kv_offset_pos + seq_len, k_pos.size(2));
  CHECK_LE(kv_offset_neg + seq_len, k_neg.size(2));

  auto q_out = torch::empty({2, kNumHeads, seq_len, kHeadDim},
                            projected_pair.options());
  if (seq_len == 0) {
    return q_out;
  }
  const dim3 grid(static_cast<uint32_t>(seq_len), 12u, 2u);
  const at::cuda::OptionalCUDAGuard guard(projected_pair.device());
  dit_fused_qkv_qknorm_rope_kv_pair_kernel<<<grid,
                                             256,
                                             0,
                                             at::cuda::getCurrentCUDAStream()>>>(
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
      eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return q_out;
}

}  // namespace xllm::kernel::musa
