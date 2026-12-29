/* Copyright 2025-2026 The xLLM Authors. All Rights Reserved.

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

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <musa_fp8.h>
#include <torch/cuda.h>

#include <cmath>
#include <type_traits>

#include "core/kernels/cuda/device_utils.cuh"
#include "core/kernels/musa/musa_ops_api.h"

using at::device_of;
using ::xllm::kernel::cuda::xllm_ldg;

namespace {

static constexpr unsigned int kFinalMask = 0xffffffffU;

template <typename T, int num>
struct packed_as;
template <>
struct packed_as<uint, 1> {
  using type = uint;
};
template <>
struct packed_as<uint, 2> {
  using type = uint2;
};
template <>
struct packed_as<uint, 4> {
  using type = uint4;
};

template <typename T>
__inline__ __device__ T warp_reduce_sum(T val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    val += __shfl_xor_sync(kFinalMask, val, mask, 32);
  return val;
}

template <typename T>
inline __device__ __host__ T div_up(T m, T n) {
  return (m + n - 1) / n;
}

__device__ __forceinline__ float fast_rsqrt(float x) {
#if defined(__MUSA_ARCH__)
  return __frsqrt_rn(x);
#else
  return rsqrtf(x);
#endif
}

// With k_cache_void set, every token also gets num_heads_v warps that copy its
// value heads to v_cache, and the key warps store their result to k_cache,
// both at the token's slot like reshape_paged_cache.
template <typename scalar_t, typename Position, int head_dim, bool interleave>
__global__ void fused_qknorm_rope_kernel(void* qkv_void,
                                         int const num_heads_q,
                                         int const num_heads_k,
                                         int64_t const qkv_row_stride,
                                         int const k_head_offset,
                                         float const eps,
                                         float const weight_offset,
                                         void const* q_weight_void,
                                         void const* k_weight_void,
                                         void const* cos_sin_cache_void,
                                         Position const* position_ids,
                                         int const num_tokens,
                                         int const rotary_dim,
                                         void* k_cache_void,
                                         void* v_cache_void,
                                         int32_t const* slot_ids,
                                         int const num_heads_v) {
  using T = scalar_t;
  T* qkv = reinterpret_cast<T*>(qkv_void);
  T const* q_weight = reinterpret_cast<T const*>(q_weight_void);
  T const* k_weight = reinterpret_cast<T const*>(k_weight_void);
  T const* cos_sin_cache = reinterpret_cast<T const*>(cos_sin_cache_void);
  T* k_cache = reinterpret_cast<T*>(k_cache_void);
  T* v_cache = reinterpret_cast<T*>(v_cache_void);

  int const warps_per_block = blockDim.x / 32;
  int const warp_id = threadIdx.x / 32;
  int const lane_id = threadIdx.x % 32;

  int const global_warp_idx = blockIdx.x * warps_per_block + warp_id;

  int const total_qk_heads = num_heads_q + num_heads_k;
  int const total_warp_heads =
      k_cache != nullptr ? total_qk_heads + num_heads_v : total_qk_heads;

  int const token_idx = global_warp_idx / total_warp_heads;
  int const local_head_idx = global_warp_idx % total_warp_heads;

  if (token_idx >= num_tokens) {
    return;
  }

  static_assert(head_dim % (32 * 2) == 0, "head_dim must be divisible by 64");
  constexpr int kNumElemsPerThread = head_dim / 32;
  float elements[kNumElemsPerThread];
  constexpr int kElemSizeBytes = kNumElemsPerThread * sizeof(scalar_t);
  static_assert(kElemSizeBytes % 4 == 0,
                "numSizeBytes must be a multiple of 4");
  constexpr int kVecSize = kElemSizeBytes / 4;
  using vec_T = typename packed_as<uint, kVecSize>::type;

  if (local_head_idx >= total_qk_heads) {
    int64_t const slot = slot_ids[token_idx];
    if (slot < 0) {
      return;
    }
    int const v_head_idx = local_head_idx - total_qk_heads;
    int64_t const src =
        static_cast<int64_t>(token_idx) * qkv_row_stride +
        static_cast<int64_t>(k_head_offset + num_heads_k + v_head_idx) *
            head_dim +
        lane_id * kNumElemsPerThread;
    int64_t const dst = (slot * num_heads_v + v_head_idx) * head_dim +
                        lane_id * kNumElemsPerThread;
    *reinterpret_cast<vec_T*>(&v_cache[dst]) =
        *reinterpret_cast<vec_T const*>(&qkv[src]);
    return;
  }

  bool const is_q = local_head_idx < num_heads_q;
  int const head_idx = is_q ? local_head_idx : local_head_idx - num_heads_q;

  int64_t offset_warp;
  if (is_q) {
    offset_warp = static_cast<int64_t>(token_idx) * qkv_row_stride +
                  static_cast<int64_t>(head_idx) * head_dim;
  } else {
    offset_warp = static_cast<int64_t>(token_idx) * qkv_row_stride +
                  static_cast<int64_t>(k_head_offset + head_idx) * head_dim;
  }
  int64_t offset_thread = offset_warp + lane_id * kNumElemsPerThread;

  float sum_of_squares = 0.0f;

  {
    vec_T vec = *reinterpret_cast<vec_T const*>(&qkv[offset_thread]);
    constexpr int kNumPackedElems = kElemSizeBytes / sizeof(scalar_t);
#pragma unroll
    for (int i = 0; i < kNumPackedElems; i++) {
      scalar_t val = *(reinterpret_cast<scalar_t*>(&vec) + i);
      float fval = static_cast<float>(val);
      sum_of_squares += fval * fval;
      elements[i] = fval;
    }
  }

  sum_of_squares = warp_reduce_sum(sum_of_squares);

  float rms_rcp =
      fast_rsqrt(sum_of_squares / static_cast<float>(head_dim) + eps);

#pragma unroll
  for (int i = 0; i < kNumElemsPerThread; i++) {
    int dim = lane_id * kNumElemsPerThread + i;
    float weight = is_q ? static_cast<float>(q_weight[dim])
                        : static_cast<float>(k_weight[dim]);
    weight += weight_offset;
    // Match standalone RMSNorm -> RoPE, which materializes a scalar_t tensor
    // between the two kernels.
    elements[i] = static_cast<float>(
        static_cast<scalar_t>(elements[i] * rms_rcp * weight));
  }

  float elements2[kNumElemsPerThread];

  int64_t pos_id = static_cast<int64_t>(position_ids[token_idx]);

  T const* cache_ptr = cos_sin_cache + pos_id * rotary_dim;
  int const embed_dim = rotary_dim / 2;
  T const* cos_ptr = cache_ptr;
  T const* sin_ptr = cache_ptr + embed_dim;
  int const rotary_lanes = rotary_dim / kNumElemsPerThread;
  if (lane_id < rotary_lanes) {
    if constexpr (interleave) {
#pragma unroll
      for (int i = 0; i < kNumElemsPerThread / 2; ++i) {
        int const idx0 = 2 * i;
        int const idx1 = 2 * i + 1;
        int const dim_idx = lane_id * kNumElemsPerThread + idx0;

        float const val0 = elements[idx0];
        float const val1 = elements[idx1];

        int const half_dim = dim_idx / 2;
        float const cos_val = static_cast<float>(xllm_ldg(cos_ptr + half_dim));
        float const sin_val = static_cast<float>(xllm_ldg(sin_ptr + half_dim));

        elements[idx0] = val0 * cos_val - val1 * sin_val;
        elements[idx1] = val0 * sin_val + val1 * cos_val;
      }
    } else {
      __syncwarp();
      int pair_offset = (rotary_dim / 2) / kNumElemsPerThread;
#pragma unroll
      for (int i = 0; i < kNumElemsPerThread; i++) {
        elements2[i] = __shfl_xor_sync(kFinalMask, elements[i], pair_offset);

        if (lane_id < pair_offset) {
          elements2[i] = -elements2[i];
        }
        int dim_idx = lane_id * kNumElemsPerThread + i;

        dim_idx = (dim_idx * 2) % rotary_dim;
        int half_dim = dim_idx / 2;
        float cos_val = static_cast<float>(xllm_ldg(cos_ptr + half_dim));
        float sin_val = static_cast<float>(xllm_ldg(sin_ptr + half_dim));

        elements[i] = elements[i] * cos_val + elements2[i] * sin_val;
      }
      __syncwarp();
    }
  }
  {
    vec_T vec;
    constexpr int kNumPackedElems = kElemSizeBytes / sizeof(scalar_t);
#pragma unroll
    for (int i = 0; i < kNumPackedElems; i++) {
      *(reinterpret_cast<scalar_t*>(&vec) + i) =
          static_cast<scalar_t>(elements[i]);
    }
    *reinterpret_cast<vec_T*>(&qkv[offset_thread]) = vec;
    if (!is_q && k_cache != nullptr) {
      int64_t const slot = slot_ids[token_idx];
      if (slot >= 0) {
        int64_t const dst = (slot * num_heads_k + head_idx) * head_dim +
                            lane_id * kNumElemsPerThread;
        *reinterpret_cast<vec_T*>(&k_cache[dst]) = vec;
      }
    }
  }
}

#define DISPATCH_INTERLEAVE(interleave, INTERLEAVE, ...) \
  if (interleave) {                                      \
    const bool INTERLEAVE = true;                        \
    __VA_ARGS__                                          \
  } else {                                               \
    const bool INTERLEAVE = false;                       \
    __VA_ARGS__                                          \
  }

template <typename scalar_t, typename Position>
void launch_fused_qknorm_rope(void* qkv,
                              int const num_tokens,
                              int const num_heads_q,
                              int const num_heads_k,
                              int64_t const qkv_row_stride,
                              int const k_head_offset,
                              int const head_dim,
                              int const rotary_dim,
                              float const eps,
                              float const weight_offset,
                              void const* q_weight,
                              void const* k_weight,
                              void const* cos_sin_cache,
                              bool const interleave,
                              Position const* position_ids,
                              void* k_cache,
                              void* v_cache,
                              int32_t const* slot_ids,
                              int const num_heads_v,
                              cudaStream_t stream) {
  constexpr int kBlockSize = 256;

  int const warps_per_block = kBlockSize / 32;
  int const total_warp_heads = k_cache != nullptr
                                   ? num_heads_q + num_heads_k + num_heads_v
                                   : num_heads_q + num_heads_k;
  int const total_warps = num_tokens * total_warp_heads;

  int const grid_size = div_up(total_warps, warps_per_block);
  dim3 gridDim(grid_size);
  dim3 blockDim(kBlockSize);

  switch (head_dim) {
    case 64:
      DISPATCH_INTERLEAVE(interleave, INTERLEAVE, {
        fused_qknorm_rope_kernel<scalar_t, Position, 64, INTERLEAVE>
            <<<gridDim, blockDim, 0, stream>>>(qkv,
                                               num_heads_q,
                                               num_heads_k,
                                               qkv_row_stride,
                                               k_head_offset,
                                               eps,
                                               weight_offset,
                                               q_weight,
                                               k_weight,
                                               cos_sin_cache,
                                               position_ids,
                                               num_tokens,
                                               rotary_dim,
                                               k_cache,
                                               v_cache,
                                               slot_ids,
                                               num_heads_v);
      });
      break;
    case 128:
      DISPATCH_INTERLEAVE(interleave, INTERLEAVE, {
        fused_qknorm_rope_kernel<scalar_t, Position, 128, INTERLEAVE>
            <<<gridDim, blockDim, 0, stream>>>(qkv,
                                               num_heads_q,
                                               num_heads_k,
                                               qkv_row_stride,
                                               k_head_offset,
                                               eps,
                                               weight_offset,
                                               q_weight,
                                               k_weight,
                                               cos_sin_cache,
                                               position_ids,
                                               num_tokens,
                                               rotary_dim,
                                               k_cache,
                                               v_cache,
                                               slot_ids,
                                               num_heads_v);
      });
      break;
    case 256:
      DISPATCH_INTERLEAVE(interleave, INTERLEAVE, {
        fused_qknorm_rope_kernel<scalar_t, Position, 256, INTERLEAVE>
            <<<gridDim, blockDim, 0, stream>>>(qkv,
                                               num_heads_q,
                                               num_heads_k,
                                               qkv_row_stride,
                                               k_head_offset,
                                               eps,
                                               weight_offset,
                                               q_weight,
                                               k_weight,
                                               cos_sin_cache,
                                               position_ids,
                                               num_tokens,
                                               rotary_dim,
                                               k_cache,
                                               v_cache,
                                               slot_ids,
                                               num_heads_v);
      });
      break;
    default:
      CHECK(false) << "Unsupported head dimension for fusedQKNormRope: "
                   << head_dim;
  }
}

}  // namespace

namespace xllm::kernel::musa {

namespace {

bool has_aligned_head_vectors(const torch::Tensor& tensor, int64_t head_dim) {
  if ((head_dim != 64 && head_dim != 128 && head_dim != 256) ||
      (tensor.scalar_type() != torch::kHalf &&
       tensor.scalar_type() != torch::kBFloat16)) {
    return false;
  }
  const int64_t vector_bytes = (head_dim / 32) * tensor.element_size();
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % vector_bytes == 0;
}

bool supports_qkv_layout(const torch::Tensor& qkv, int64_t head_dim) {
  return qkv.dim() == 2 && qkv.stride(1) == 1 &&
         has_aligned_head_vectors(qkv, head_dim) &&
         (qkv.size(0) <= 1 || (qkv.stride(0) >= qkv.size(1) &&
                               qkv.stride(0) % (head_dim / 32) == 0));
}

void run_fused_qk_norm_rope(torch::Tensor& qkv,
                            int64_t num_heads_q,
                            int64_t num_heads_k,
                            int64_t num_heads_v,
                            int64_t head_dim,
                            double eps,
                            const torch::Tensor& q_weight,
                            const torch::Tensor& k_weight,
                            const torch::Tensor& cos_sin_cache,
                            bool interleaved,
                            const torch::Tensor& position_ids,
                            int64_t k_head_offset,
                            void* k_cache,
                            void* v_cache,
                            int32_t const* slot_ids) {
  CHECK(supports_qkv_layout(qkv, head_dim))
      << "QKV requires disjoint rows aligned to the per-lane vector width";
  CHECK(position_ids.is_contiguous()) << "position_ids must be contiguous";
  CHECK(position_ids.scalar_type() == torch::kInt32 ||
        position_ids.scalar_type() == torch::kInt64)
      << "position_ids dtype is " << position_ids.scalar_type()
      << ", while Int32 or Int64 is expected";
  CHECK(q_weight.is_contiguous()) << "q_weight must be contiguous";
  CHECK(k_weight.is_contiguous()) << "k_weight must be contiguous";
  CHECK(cos_sin_cache.is_contiguous()) << "cos_sin_cache must be contiguous";

  CHECK(position_ids.dim() == 1) << "Position IDs must be 1D";
  CHECK(q_weight.dim() == 1) << "Query weights must be 1D";
  CHECK(k_weight.dim() == 1) << "Key weights must be 1D";
  CHECK(cos_sin_cache.dim() == 2) << "Cos/sin cache must be 2D";

  int64_t num_tokens = qkv.size(0);
  int64_t total_heads_per_token =
      k_head_offset > 0 ? k_head_offset + num_heads_k + num_heads_v
                        : num_heads_q + num_heads_k + num_heads_v;

  CHECK(qkv.size(1) == total_heads_per_token * head_dim)
      << "QKV tensor size mismatch";
  const int64_t qkv_row_stride = qkv.stride(0);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(qkv));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // Qwen3.5's [Q|G|K|V] layout passes a nonzero K-head offset and uses
  // Gemma RMSNorm semantics, whose effective scale is (1 + weight).
  // Standard Qwen2 attention passes offset zero and keeps regular RMSNorm.
  const float weight_offset = k_head_offset > 0 ? 1.0f : 0.0f;

  auto launch_for_position = [&]<typename scalar_t>() {
    if (position_ids.scalar_type() == torch::kInt32) {
      launch_fused_qknorm_rope<scalar_t, int32_t>(
          qkv.data_ptr(),
          static_cast<int>(num_tokens),
          static_cast<int>(num_heads_q),
          static_cast<int>(num_heads_k),
          qkv_row_stride,
          static_cast<int>(k_head_offset > 0 ? k_head_offset : num_heads_q),
          static_cast<int>(head_dim),
          static_cast<int>(cos_sin_cache.size(1)),
          static_cast<float>(eps),
          weight_offset,
          q_weight.data_ptr(),
          k_weight.data_ptr(),
          cos_sin_cache.data_ptr(),
          interleaved,
          position_ids.data_ptr<int32_t>(),
          k_cache,
          v_cache,
          slot_ids,
          static_cast<int>(num_heads_v),
          stream);
    } else {
      launch_fused_qknorm_rope<scalar_t, int64_t>(
          qkv.data_ptr(),
          static_cast<int>(num_tokens),
          static_cast<int>(num_heads_q),
          static_cast<int>(num_heads_k),
          qkv_row_stride,
          static_cast<int>(k_head_offset > 0 ? k_head_offset : num_heads_q),
          static_cast<int>(head_dim),
          static_cast<int>(cos_sin_cache.size(1)),
          static_cast<float>(eps),
          weight_offset,
          q_weight.data_ptr(),
          k_weight.data_ptr(),
          cos_sin_cache.data_ptr(),
          interleaved,
          position_ids.data_ptr<int64_t>(),
          k_cache,
          v_cache,
          slot_ids,
          static_cast<int>(num_heads_v),
          stream);
    }
  };

  if (qkv.scalar_type() == at::ScalarType::BFloat16) {
    launch_for_position.operator()<__nv_bfloat16>();
  } else if (qkv.scalar_type() == at::ScalarType::Half) {
    launch_for_position.operator()<__half>();
  } else {
    CHECK(false) << "Unsupported dtype for fused_qk_norm_rope: "
                 << qkv.scalar_type();
  }
}

}  // namespace

void fused_qk_norm_rope(torch::Tensor& qkv,
                        int64_t num_heads_q,
                        int64_t num_heads_k,
                        int64_t num_heads_v,
                        int64_t head_dim,
                        double eps,
                        const torch::Tensor& q_weight,
                        const torch::Tensor& k_weight,
                        const torch::Tensor& cos_sin_cache,
                        bool interleaved,
                        const torch::Tensor& position_ids,
                        int64_t k_head_offset) {
  run_fused_qk_norm_rope(qkv,
                         num_heads_q,
                         num_heads_k,
                         num_heads_v,
                         head_dim,
                         eps,
                         q_weight,
                         k_weight,
                         cos_sin_cache,
                         interleaved,
                         position_ids,
                         k_head_offset,
                         /*k_cache=*/nullptr,
                         /*v_cache=*/nullptr,
                         /*slot_ids=*/nullptr);
}

bool fused_qk_norm_rope_cache_supported(const torch::Tensor& qkv,
                                        const torch::Tensor& k_cache,
                                        const torch::Tensor& v_cache,
                                        const torch::Tensor& slot_mapping,
                                        int64_t num_heads_kv,
                                        int64_t head_dim) {
  return k_cache.defined() && v_cache.defined() && slot_mapping.defined() &&
         k_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes() &&
         k_cache.size(2) == num_heads_kv && k_cache.size(3) == head_dim &&
         k_cache.scalar_type() == qkv.scalar_type() &&
         v_cache.scalar_type() == qkv.scalar_type() &&
         k_cache.is_contiguous() && v_cache.is_contiguous() &&
         has_aligned_head_vectors(k_cache, head_dim) &&
         has_aligned_head_vectors(v_cache, head_dim) &&
         supports_qkv_layout(qkv, head_dim) && slot_mapping.dim() == 1 &&
         slot_mapping.scalar_type() == torch::kInt &&
         slot_mapping.is_contiguous() && slot_mapping.numel() == qkv.size(0);
}

void fused_qk_norm_rope_with_cache(torch::Tensor& qkv,
                                   int64_t num_heads_q,
                                   int64_t num_heads_kv,
                                   int64_t head_dim,
                                   double eps,
                                   const torch::Tensor& q_weight,
                                   const torch::Tensor& k_weight,
                                   const torch::Tensor& cos_sin_cache,
                                   bool interleaved,
                                   const torch::Tensor& position_ids,
                                   int64_t k_head_offset,
                                   torch::Tensor& k_cache,
                                   torch::Tensor& v_cache,
                                   const torch::Tensor& slot_mapping) {
  CHECK(fused_qk_norm_rope_cache_supported(
      qkv, k_cache, v_cache, slot_mapping, num_heads_kv, head_dim))
      << "unsupported paged cache for fused QK-norm RoPE: k_cache="
      << k_cache.sizes() << ", slot_mapping=" << slot_mapping.sizes();
  run_fused_qk_norm_rope(qkv,
                         num_heads_q,
                         num_heads_kv,
                         num_heads_kv,
                         head_dim,
                         eps,
                         q_weight,
                         k_weight,
                         cos_sin_cache,
                         interleaved,
                         position_ids,
                         k_head_offset,
                         k_cache.data_ptr(),
                         v_cache.data_ptr(),
                         slot_mapping.data_ptr<int32_t>());
}

namespace {

template <int head_dim, typename scalar_t, typename Position>
__global__ void fused_qknorm_partial_mrope_kernel(
    void const* __restrict__ qkv_void,
    void* __restrict__ q_out_void,
    void* __restrict__ k_out_void,
    int const num_heads_q,
    int const num_heads_k,
    int const total_heads_per_token,
    int const k_head_offset,
    float const eps,
    float const weight_offset,
    void const* __restrict__ q_weight_void,
    void const* __restrict__ k_weight_void,
    void const* __restrict__ cos_sin_cache_void,
    Position const* __restrict__ positions,
    int64_t const axis_stride,
    int64_t const position_stride,
    int const num_tokens,
    int const rotary_dim,
    int const time_section,
    int const height_section,
    int const width_section,
    bool const mrope_interleaved) {
  using T = scalar_t;
  T const* qkv = reinterpret_cast<T const*>(qkv_void);
  T* q_out = reinterpret_cast<T*>(q_out_void);
  T* k_out = reinterpret_cast<T*>(k_out_void);
  T const* q_weight = reinterpret_cast<T const*>(q_weight_void);
  T const* k_weight = reinterpret_cast<T const*>(k_weight_void);
  T const* cos_sin_cache = reinterpret_cast<T const*>(cos_sin_cache_void);

  int const warps_per_block = blockDim.x / 32;
  int const warp_id = threadIdx.x / 32;
  int const lane_id = threadIdx.x % 32;
  int const global_warp_idx = blockIdx.x * warps_per_block + warp_id;

  int const total_qk_heads = num_heads_q + num_heads_k;
  int const token_idx = global_warp_idx / total_qk_heads;
  int const local_head_idx = global_warp_idx % total_qk_heads;
  if (token_idx >= num_tokens) {
    return;
  }

  static_assert(head_dim % (32 * 2) == 0, "head_dim must be divisible by 64");
  constexpr int kNumElemsPerThread = head_dim / 32;
  constexpr int kElemSizeBytes = kNumElemsPerThread * sizeof(scalar_t);
  static_assert(kElemSizeBytes % 4 == 0,
                "numSizeBytes must be a multiple of 4");
  constexpr int kVecSize = kElemSizeBytes / 4;
  using vec_T = typename packed_as<uint, kVecSize>::type;

  bool const is_q = local_head_idx < num_heads_q;
  int const head_idx = is_q ? local_head_idx : local_head_idx - num_heads_q;

  int64_t const src_head_offset =
      static_cast<int64_t>(token_idx) * total_heads_per_token * head_dim +
      static_cast<int64_t>(is_q ? head_idx : (k_head_offset + head_idx)) *
          head_dim;
  int64_t const src_thread = src_head_offset + lane_id * kNumElemsPerThread;

  float elements[kNumElemsPerThread];
  float sum_of_squares = 0.0f;
  {
    vec_T vec = *reinterpret_cast<vec_T const*>(&qkv[src_thread]);
#pragma unroll
    for (int i = 0; i < kNumElemsPerThread; ++i) {
      float const fval =
          static_cast<float>(*(reinterpret_cast<scalar_t*>(&vec) + i));
      sum_of_squares += fval * fval;
      elements[i] = fval;
    }
  }

  sum_of_squares = warp_reduce_sum(sum_of_squares);
  float const rms_rcp =
      fast_rsqrt(sum_of_squares / static_cast<float>(head_dim) + eps);

#pragma unroll
  for (int i = 0; i < kNumElemsPerThread; ++i) {
    int const dim = lane_id * kNumElemsPerThread + i;
    float weight = is_q ? static_cast<float>(q_weight[dim])
                        : static_cast<float>(k_weight[dim]);
    weight += weight_offset;
    elements[i] = static_cast<float>(
        static_cast<scalar_t>(elements[i] * rms_rcp * weight));
  }

  int const half_rotary_dim = rotary_dim / 2;
  int const pair_offset = half_rotary_dim / kNumElemsPerThread;
  int const rotary_lanes = 2 * pair_offset;
  int const partner =
      (lane_id < pair_offset)
          ? (lane_id + pair_offset)
          : ((lane_id < rotary_lanes) ? (lane_id - pair_offset) : lane_id);

  int64_t const pos0 = static_cast<int64_t>(
      positions[0 * axis_stride +
                static_cast<int64_t>(token_idx) * position_stride]);
  int64_t const pos1 = static_cast<int64_t>(
      positions[1 * axis_stride +
                static_cast<int64_t>(token_idx) * position_stride]);
  int64_t const pos2 = static_cast<int64_t>(
      positions[2 * axis_stride +
                static_cast<int64_t>(token_idx) * position_stride]);

#pragma unroll
  for (int i = 0; i < kNumElemsPerThread; ++i) {
    float const other = __shfl_sync(kFinalMask, elements[i], partner);
    if (lane_id < rotary_lanes) {
      int const freq_idx =
          (lane_id < pair_offset ? lane_id : (lane_id - pair_offset)) *
              kNumElemsPerThread +
          i;
      int axis_idx = 0;
      if (mrope_interleaved) {
        int const phase = freq_idx % 3;
        if (phase == 1 && freq_idx < height_section * 3) {
          axis_idx = 1;
        } else if (phase == 2 && freq_idx < width_section * 3) {
          axis_idx = 2;
        }
      } else if (freq_idx >= time_section + height_section) {
        axis_idx = 2;
      } else if (freq_idx >= time_section) {
        axis_idx = 1;
      }
      int64_t const pos =
          (axis_idx == 0) ? pos0 : ((axis_idx == 1) ? pos1 : pos2);
      T const* cache_ptr = cos_sin_cache + pos * rotary_dim;
      float const cosine = static_cast<float>(xllm_ldg(cache_ptr + freq_idx));
      float const sine =
          static_cast<float>(xllm_ldg(cache_ptr + half_rotary_dim + freq_idx));
      if (lane_id < pair_offset) {
        elements[i] = elements[i] * cosine - other * sine;
      } else {
        elements[i] = elements[i] * cosine + other * sine;
      }
    }
  }

  vec_T out_vec;
#pragma unroll
  for (int i = 0; i < kNumElemsPerThread; ++i) {
    *(reinterpret_cast<scalar_t*>(&out_vec) + i) =
        static_cast<scalar_t>(elements[i]);
  }
  if (is_q) {
    int64_t const dst =
        (static_cast<int64_t>(token_idx) * num_heads_q + head_idx) * head_dim +
        lane_id * kNumElemsPerThread;
    *reinterpret_cast<vec_T*>(&q_out[dst]) = out_vec;
  } else {
    int64_t const dst =
        (static_cast<int64_t>(token_idx) * num_heads_k + head_idx) * head_dim +
        lane_id * kNumElemsPerThread;
    *reinterpret_cast<vec_T*>(&k_out[dst]) = out_vec;
  }
}

template <typename scalar_t, typename Position>
void launch_fused_qknorm_partial_mrope(void const* qkv,
                                       void* q_out,
                                       void* k_out,
                                       int const num_tokens,
                                       int const num_heads_q,
                                       int const num_heads_k,
                                       int const total_heads_per_token,
                                       int const k_head_offset,
                                       int const head_dim,
                                       int const rotary_dim,
                                       float const eps,
                                       float const weight_offset,
                                       void const* q_weight,
                                       void const* k_weight,
                                       void const* cos_sin_cache,
                                       Position const* positions,
                                       int64_t const axis_stride,
                                       int64_t const position_stride,
                                       int const time_section,
                                       int const height_section,
                                       int const width_section,
                                       bool const mrope_interleaved,
                                       cudaStream_t stream) {
  int const total_warps = num_tokens * (num_heads_q + num_heads_k);
  constexpr int kWarpsPerBlock = 8;
  dim3 block(kWarpsPerBlock * 32);
  dim3 grid((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
#define LAUNCH_MROPE_HD(HD)                                 \
  fused_qknorm_partial_mrope_kernel<HD, scalar_t, Position> \
      <<<grid, block, 0, stream>>>(qkv,                     \
                                   q_out,                   \
                                   k_out,                   \
                                   num_heads_q,             \
                                   num_heads_k,             \
                                   total_heads_per_token,   \
                                   k_head_offset,           \
                                   eps,                     \
                                   weight_offset,           \
                                   q_weight,                \
                                   k_weight,                \
                                   cos_sin_cache,           \
                                   positions,               \
                                   axis_stride,             \
                                   position_stride,         \
                                   num_tokens,              \
                                   rotary_dim,              \
                                   time_section,            \
                                   height_section,          \
                                   width_section,           \
                                   mrope_interleaved)
  if (head_dim == 64) {
    LAUNCH_MROPE_HD(64);
  } else if (head_dim == 128) {
    LAUNCH_MROPE_HD(128);
  } else if (head_dim == 256) {
    LAUNCH_MROPE_HD(256);
  } else {
    CHECK(false) << "Unsupported head_dim for fused_qk_norm_partial_mrope: "
                 << head_dim;
  }
#undef LAUNCH_MROPE_HD
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> fused_qk_norm_partial_mrope(
    const torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    int64_t rotary_dim,
    double eps,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    int64_t k_head_offset,
    const std::vector<int64_t>& mrope_section,
    bool mrope_interleaved) {
  CHECK(qkv.dim() == 2);
  CHECK(qkv.is_contiguous());
  CHECK(positions.dim() == 2);
  CHECK(positions.size(0) == 3);
  CHECK(positions.size(1) == qkv.size(0));
  CHECK(mrope_section.size() == 3u);
  CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256);
  const int64_t elems_per_thread = head_dim / 32;
  CHECK(rotary_dim > 0);
  CHECK(rotary_dim <= head_dim);
  CHECK((rotary_dim / 2) % elems_per_thread == 0);
  CHECK(qkv.size(1) % head_dim == 0);

  const int64_t num_tokens = qkv.size(0);
  const int64_t total_heads_per_token = qkv.size(1) / head_dim;
  torch::Tensor q_out =
      torch::empty({num_tokens, num_heads_q * head_dim}, qkv.options());
  torch::Tensor k_out =
      torch::empty({num_tokens, num_heads_k * head_dim}, qkv.options());
  if (num_tokens == 0) {
    return std::make_tuple(q_out, k_out);
  }

  const torch::Tensor cos_sin_contig =
      cos_sin_cache.scalar_type() == qkv.scalar_type() &&
              cos_sin_cache.is_contiguous()
          ? cos_sin_cache
          : cos_sin_cache.to(qkv.scalar_type()).contiguous();
  const torch::Tensor q_w_contig =
      q_weight.is_contiguous() ? q_weight : q_weight.contiguous();
  const torch::Tensor k_w_contig =
      k_weight.is_contiguous() ? k_weight : k_weight.contiguous();

  const at::cuda::OptionalCUDAGuard device_guard(device_of(qkv));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto dispatch = [&]<typename scalar_t>() {
    if (positions.scalar_type() == torch::kInt64) {
      launch_fused_qknorm_partial_mrope<scalar_t, int64_t>(
          qkv.data_ptr(),
          q_out.data_ptr(),
          k_out.data_ptr(),
          static_cast<int>(num_tokens),
          static_cast<int>(num_heads_q),
          static_cast<int>(num_heads_k),
          static_cast<int>(total_heads_per_token),
          static_cast<int>(k_head_offset),
          static_cast<int>(head_dim),
          static_cast<int>(rotary_dim),
          static_cast<float>(eps),
          /*weight_offset=*/1.0f,
          q_w_contig.data_ptr(),
          k_w_contig.data_ptr(),
          cos_sin_contig.data_ptr(),
          positions.data_ptr<int64_t>(),
          positions.stride(0),
          positions.stride(1),
          static_cast<int>(mrope_section[0]),
          static_cast<int>(mrope_section[1]),
          static_cast<int>(mrope_section[2]),
          mrope_interleaved,
          stream);
    } else if (positions.scalar_type() == torch::kInt32) {
      launch_fused_qknorm_partial_mrope<scalar_t, int32_t>(
          qkv.data_ptr(),
          q_out.data_ptr(),
          k_out.data_ptr(),
          static_cast<int>(num_tokens),
          static_cast<int>(num_heads_q),
          static_cast<int>(num_heads_k),
          static_cast<int>(total_heads_per_token),
          static_cast<int>(k_head_offset),
          static_cast<int>(head_dim),
          static_cast<int>(rotary_dim),
          static_cast<float>(eps),
          /*weight_offset=*/1.0f,
          q_w_contig.data_ptr(),
          k_w_contig.data_ptr(),
          cos_sin_contig.data_ptr(),
          positions.data_ptr<int32_t>(),
          positions.stride(0),
          positions.stride(1),
          static_cast<int>(mrope_section[0]),
          static_cast<int>(mrope_section[1]),
          static_cast<int>(mrope_section[2]),
          mrope_interleaved,
          stream);
    } else {
      CHECK(false)
          << "Unsupported positions dtype for fused_qk_norm_partial_mrope: "
          << positions.scalar_type();
    }
  };

  if (qkv.scalar_type() == torch::kBFloat16) {
    dispatch.operator()<__nv_bfloat16>();
  } else if (qkv.scalar_type() == torch::kFloat16) {
    dispatch.operator()<__half>();
  } else {
    CHECK(false) << "Unsupported dtype for fused_qk_norm_partial_mrope: "
                 << qkv.scalar_type();
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return std::make_tuple(q_out, k_out);
}

namespace {

__device__ __forceinline__ uint32_t
fix_fp8_exception_bytes_mrope(uint32_t result, uint64_t input_bits) {
  const uint32_t value0 = static_cast<uint32_t>(input_bits) & 0xffffu;
  const uint32_t value1 = static_cast<uint32_t>(input_bits >> 16) & 0xffffu;
  const uint32_t value2 = static_cast<uint32_t>(input_bits >> 32) & 0xffffu;
  const uint32_t value3 = static_cast<uint32_t>(input_bits >> 48);
  const uint32_t mask0 = (value0 & 0x7fffu) > 0x7f80u ? 0xffu : 0u;
  const uint32_t mask1 = (value1 & 0x7fffu) > 0x7f80u ? 0xff00u : 0u;
  const uint32_t mask2 = (value2 & 0x7fffu) > 0x7f80u ? 0xff0000u : 0u;
  const uint32_t mask3 = (value3 & 0x7fffu) > 0x7f80u ? 0xff000000u : 0u;
  const uint32_t mask = mask0 | mask1 | mask2 | mask3;
  if (__builtin_expect(mask == 0u, 1)) {
    return result;
  }
  const uint32_t sign0 =
      (value0 & 0x7fffu) > 0x7f80u ? 0u : ((value0 >> 8) & 0x80u);
  const uint32_t sign1 =
      (value1 & 0x7fffu) > 0x7f80u ? 0u : ((value1 >> 8) & 0x80u);
  const uint32_t sign2 =
      (value2 & 0x7fffu) > 0x7f80u ? 0u : ((value2 >> 8) & 0x80u);
  const uint32_t sign3 =
      (value3 & 0x7fffu) > 0x7f80u ? 0u : ((value3 >> 8) & 0x80u);
  const uint32_t nan_bytes = (sign0 | 0x7fu) | ((sign1 | 0x7fu) << 8) |
                             ((sign2 | 0x7fu) << 16) | ((sign3 | 0x7fu) << 24);
  return (result & ~mask) | (nan_bytes & mask);
}

__device__ __forceinline__ uint32_t cvt_bf16x4_bits_to_fp8x4(uint64_t bits) {
  const uint32_t lower = static_cast<uint32_t>(bits);
  const uint32_t upper = static_cast<uint32_t>(bits >> 32);
  const float4 values = make_float4(__uint_as_float(lower << 16),
                                    __uint_as_float(lower & 0xffff0000u),
                                    __uint_as_float(upper << 16),
                                    __uint_as_float(upper & 0xffff0000u));
  const uint32_t packed = static_cast<uint32_t>(
      __musa_cvt_float4_to_fp8x4(values, __MT_SATFINITE, __MT_E4M3));
  return fix_fp8_exception_bytes_mrope(packed, bits);
}

template <int head_dim, typename Position, typename SlotIdx>
__global__ void fused_qknorm_partial_mrope_fp8_kernel(
    void const* __restrict__ qkv_void,
    uint8_t* __restrict__ q_fp8_out,
    uint8_t* __restrict__ kv_fp8_out,
    uint8_t* __restrict__ k_cache_out,
    uint8_t* __restrict__ v_cache_out,
    SlotIdx const* __restrict__ slot_mapping,
    int const num_tokens,
    int const num_heads_q,
    int const num_heads_k,
    int const total_heads_per_token,
    int const k_head_offset,
    int const rotary_dim,
    float const eps,
    float const weight_offset,
    void const* __restrict__ q_weight_void,
    void const* __restrict__ k_weight_void,
    void const* __restrict__ cos_sin_cache_void,
    Position const* __restrict__ positions,
    int64_t const axis_stride,
    int64_t const position_stride,
    int const time_section,
    int const height_section,
    int const width_section,
    bool const mrope_interleaved) {
  static_assert(head_dim == 128 || head_dim == 256,
                "fused_qknorm_partial_mrope_fp8 supports head_dim 128 or 256");
  constexpr int kNumElemsPerThread = head_dim / 32;  // 4 or 8
  constexpr int kElemSizeBytes = kNumElemsPerThread * sizeof(__nv_bfloat16);
  constexpr int kVecSize = kElemSizeBytes / 4;
  constexpr int kWarpsPerBlock = 8;
  using vec_T = typename packed_as<uint, kVecSize>::type;

  int const token_idx = blockIdx.x;
  int const local_head_idx = blockIdx.y * kWarpsPerBlock + (threadIdx.x >> 5);
  int const lane_id = threadIdx.x & 31;
  int const heads_per_token = num_heads_q + 2 * num_heads_k;
  if (token_idx >= num_tokens || local_head_idx >= heads_per_token) {
    return;
  }

  __nv_bfloat16 const* qkv = static_cast<__nv_bfloat16 const*>(qkv_void);

  // V heads: direct BF16 -> FP8 E4M3FN cast into second half of kv_fp8_out
  // (and optionally scattered directly into paged v_cache).
  if (local_head_idx >= num_heads_q + num_heads_k) {
    int const v_head_idx = local_head_idx - (num_heads_q + num_heads_k);
    int64_t const src_offset =
        (static_cast<int64_t>(token_idx) * total_heads_per_token +
         static_cast<int64_t>(k_head_offset + num_heads_k + v_head_idx)) *
            head_dim +
        lane_id * kNumElemsPerThread;
    vec_T vec = *reinterpret_cast<vec_T const*>(&qkv[src_offset]);
    int64_t const dst = (static_cast<int64_t>(token_idx) * (2 * num_heads_k) +
                         num_heads_k + v_head_idx) *
                            head_dim +
                        lane_id * kNumElemsPerThread;
    if constexpr (kNumElemsPerThread == 8) {
      uint64_t const bits0 =
          static_cast<uint64_t>(vec.x) | (static_cast<uint64_t>(vec.y) << 32);
      uint64_t const bits1 =
          static_cast<uint64_t>(vec.z) | (static_cast<uint64_t>(vec.w) << 32);
      uint2 out_fp8;
      out_fp8.x = cvt_bf16x4_bits_to_fp8x4(bits0);
      out_fp8.y = cvt_bf16x4_bits_to_fp8x4(bits1);
      *reinterpret_cast<uint2*>(&kv_fp8_out[dst]) = out_fp8;
      if (v_cache_out != nullptr && slot_mapping != nullptr) {
        int64_t const slot = static_cast<int64_t>(slot_mapping[token_idx]);
        if (slot >= 0) {
          int64_t const cache_dst =
              (slot * num_heads_k + v_head_idx) * head_dim +
              lane_id * kNumElemsPerThread;
          *reinterpret_cast<uint2*>(&v_cache_out[cache_dst]) = out_fp8;
        }
      }
    } else {
      uint64_t const bits0 =
          static_cast<uint64_t>(vec.x) | (static_cast<uint64_t>(vec.y) << 32);
      uint32_t const out_fp8 = cvt_bf16x4_bits_to_fp8x4(bits0);
      *reinterpret_cast<uint32_t*>(&kv_fp8_out[dst]) = out_fp8;
      if (v_cache_out != nullptr && slot_mapping != nullptr) {
        int64_t const slot = static_cast<int64_t>(slot_mapping[token_idx]);
        if (slot >= 0) {
          int64_t const cache_dst =
              (slot * num_heads_k + v_head_idx) * head_dim +
              lane_id * kNumElemsPerThread;
          *reinterpret_cast<uint32_t*>(&v_cache_out[cache_dst]) = out_fp8;
        }
      }
    }
    return;
  }

  __nv_bfloat16 const* q_weight =
      static_cast<__nv_bfloat16 const*>(q_weight_void);
  __nv_bfloat16 const* k_weight =
      static_cast<__nv_bfloat16 const*>(k_weight_void);
  __nv_bfloat16 const* cos_sin_cache =
      static_cast<__nv_bfloat16 const*>(cos_sin_cache_void);

  bool const is_q = local_head_idx < num_heads_q;
  int const head_idx = is_q ? local_head_idx : local_head_idx - num_heads_q;

  int64_t const src_head_offset =
      static_cast<int64_t>(token_idx) * total_heads_per_token * head_dim +
      static_cast<int64_t>(is_q ? head_idx : (k_head_offset + head_idx)) *
          head_dim;
  int64_t const src_thread = src_head_offset + lane_id * kNumElemsPerThread;

  float elements[kNumElemsPerThread];
  float sum_of_squares = 0.0f;
  {
    vec_T vec = *reinterpret_cast<vec_T const*>(&qkv[src_thread]);
#pragma unroll
    for (int i = 0; i < kNumElemsPerThread; ++i) {
      float const fval =
          static_cast<float>(*(reinterpret_cast<__nv_bfloat16*>(&vec) + i));
      sum_of_squares += fval * fval;
      elements[i] = fval;
    }
  }

  sum_of_squares = warp_reduce_sum(sum_of_squares);
  float const rms_rcp =
      fast_rsqrt(sum_of_squares / static_cast<float>(head_dim) + eps);

  // Vectorized weight load (16B for head_dim=256, 8B for head_dim=128).
  __nv_bfloat16 const* w_ptr = is_q ? q_weight : k_weight;
  vec_T const w_vec =
      *reinterpret_cast<vec_T const*>(&w_ptr[lane_id * kNumElemsPerThread]);
  __nv_bfloat16 const* w_bf16 = reinterpret_cast<__nv_bfloat16 const*>(&w_vec);
#pragma unroll
  for (int i = 0; i < kNumElemsPerThread; ++i) {
    float const weight = static_cast<float>(w_bf16[i]) + weight_offset;
    elements[i] = static_cast<float>(
        static_cast<__nv_bfloat16>(elements[i] * rms_rcp * weight));
  }

  int const half_rotary_dim = rotary_dim / 2;
  int const pair_offset = half_rotary_dim / kNumElemsPerThread;
  int const rotary_lanes = 2 * pair_offset;

  // Only lanes covering [0, rotary_dim) participate in RoPE loads and shuffles.
  if (lane_id < rotary_lanes) {
    int const partner = (lane_id < pair_offset) ? (lane_id + pair_offset)
                                                : (lane_id - pair_offset);
    unsigned const rmask =
        (rotary_lanes >= 32) ? kFinalMask : ((1u << rotary_lanes) - 1u);

    int64_t const pos0 = static_cast<int64_t>(
        positions[0 * axis_stride +
                  static_cast<int64_t>(token_idx) * position_stride]);
    int64_t const pos1 = static_cast<int64_t>(
        positions[1 * axis_stride +
                  static_cast<int64_t>(token_idx) * position_stride]);
    int64_t const pos2 = static_cast<int64_t>(
        positions[2 * axis_stride +
                  static_cast<int64_t>(token_idx) * position_stride]);

    if (__builtin_expect(pos0 == pos1 && pos0 == pos2, 1)) {
      int const freq_base =
          (lane_id < pair_offset ? lane_id : (lane_id - pair_offset)) *
          kNumElemsPerThread;
      __nv_bfloat16 const* cache_ptr = cos_sin_cache + pos0 * rotary_dim;
      vec_T const cos_vec =
          *reinterpret_cast<vec_T const*>(cache_ptr + freq_base);
      vec_T const sin_vec = *reinterpret_cast<vec_T const*>(
          cache_ptr + half_rotary_dim + freq_base);
      __nv_bfloat16 const* cos_bf16 =
          reinterpret_cast<__nv_bfloat16 const*>(&cos_vec);
      __nv_bfloat16 const* sin_bf16 =
          reinterpret_cast<__nv_bfloat16 const*>(&sin_vec);
#pragma unroll
      for (int i = 0; i < kNumElemsPerThread; ++i) {
        float const other = __shfl_sync(rmask, elements[i], partner);
        float const cosine = static_cast<float>(cos_bf16[i]);
        float const sine = static_cast<float>(sin_bf16[i]);
        if (lane_id < pair_offset) {
          elements[i] = elements[i] * cosine - other * sine;
        } else {
          elements[i] = elements[i] * cosine + other * sine;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kNumElemsPerThread; ++i) {
        float const other = __shfl_sync(rmask, elements[i], partner);
        int const freq_idx =
            (lane_id < pair_offset ? lane_id : (lane_id - pair_offset)) *
                kNumElemsPerThread +
            i;
        int axis_idx = 0;
        if (mrope_interleaved) {
          int const phase = freq_idx % 3;
          if (phase == 1 && freq_idx < height_section * 3) {
            axis_idx = 1;
          } else if (phase == 2 && freq_idx < width_section * 3) {
            axis_idx = 2;
          }
        } else if (freq_idx >= time_section + height_section) {
          axis_idx = 2;
        } else if (freq_idx >= time_section) {
          axis_idx = 1;
        }
        int64_t const pos =
            (axis_idx == 0) ? pos0 : ((axis_idx == 1) ? pos1 : pos2);
        __nv_bfloat16 const* cache_ptr = cos_sin_cache + pos * rotary_dim;
        float const cosine = static_cast<float>(xllm_ldg(cache_ptr + freq_idx));
        float const sine = static_cast<float>(
            xllm_ldg(cache_ptr + half_rotary_dim + freq_idx));
        if (lane_id < pair_offset) {
          elements[i] = elements[i] * cosine - other * sine;
        } else {
          elements[i] = elements[i] * cosine + other * sine;
        }
      }
    }
  }

  vec_T bf16_vec;
#pragma unroll
  for (int i = 0; i < kNumElemsPerThread; ++i) {
    *(reinterpret_cast<__nv_bfloat16*>(&bf16_vec) + i) =
        static_cast<__nv_bfloat16>(elements[i]);
  }

  uint8_t* dst_base = is_q ? q_fp8_out : kv_fp8_out;
  int64_t const dst =
      is_q ? ((static_cast<int64_t>(token_idx) * num_heads_q + head_idx) *
                  head_dim +
              lane_id * kNumElemsPerThread)
           : ((static_cast<int64_t>(token_idx) * (2 * num_heads_k) + head_idx) *
                  head_dim +
              lane_id * kNumElemsPerThread);
  if constexpr (kNumElemsPerThread == 8) {
    uint64_t const bits0 = static_cast<uint64_t>(bf16_vec.x) |
                           (static_cast<uint64_t>(bf16_vec.y) << 32);
    uint64_t const bits1 = static_cast<uint64_t>(bf16_vec.z) |
                           (static_cast<uint64_t>(bf16_vec.w) << 32);
    uint2 out_fp8;
    out_fp8.x = cvt_bf16x4_bits_to_fp8x4(bits0);
    out_fp8.y = cvt_bf16x4_bits_to_fp8x4(bits1);
    *reinterpret_cast<uint2*>(&dst_base[dst]) = out_fp8;
    if (!is_q && k_cache_out != nullptr && slot_mapping != nullptr) {
      int64_t const slot = static_cast<int64_t>(slot_mapping[token_idx]);
      if (slot >= 0) {
        int64_t const cache_dst = (slot * num_heads_k + head_idx) * head_dim +
                                  lane_id * kNumElemsPerThread;
        *reinterpret_cast<uint2*>(&k_cache_out[cache_dst]) = out_fp8;
      }
    }
  } else {
    uint64_t const bits0 = static_cast<uint64_t>(bf16_vec.x) |
                           (static_cast<uint64_t>(bf16_vec.y) << 32);
    uint32_t const out_fp8 = cvt_bf16x4_bits_to_fp8x4(bits0);
    *reinterpret_cast<uint32_t*>(&dst_base[dst]) = out_fp8;
    if (!is_q && k_cache_out != nullptr && slot_mapping != nullptr) {
      int64_t const slot = static_cast<int64_t>(slot_mapping[token_idx]);
      if (slot >= 0) {
        int64_t const cache_dst = (slot * num_heads_k + head_idx) * head_dim +
                                  lane_id * kNumElemsPerThread;
        *reinterpret_cast<uint32_t*>(&k_cache_out[cache_dst]) = out_fp8;
      }
    }
  }
}

template <typename Position, typename SlotIdx>
void launch_fused_qknorm_partial_mrope_fp8(void const* qkv,
                                           uint8_t* q_fp8_out,
                                           uint8_t* kv_fp8_out,
                                           uint8_t* k_cache_out,
                                           uint8_t* v_cache_out,
                                           SlotIdx const* slot_mapping,
                                           int num_tokens,
                                           int num_heads_q,
                                           int num_heads_k,
                                           int total_heads_per_token,
                                           int k_head_offset,
                                           int head_dim,
                                           int rotary_dim,
                                           float eps,
                                           float weight_offset,
                                           void const* q_weight,
                                           void const* k_weight,
                                           void const* cos_sin_cache,
                                           Position const* positions,
                                           int64_t axis_stride,
                                           int64_t position_stride,
                                           int time_section,
                                           int height_section,
                                           int width_section,
                                           bool mrope_interleaved,
                                           cudaStream_t stream) {
  constexpr int kWarpsPerBlock = 8;
  constexpr int kBlockSize = kWarpsPerBlock * 32;
  int const heads_per_token = num_heads_q + 2 * num_heads_k;
  dim3 const grid(num_tokens,
                  (heads_per_token + kWarpsPerBlock - 1) / kWarpsPerBlock);
  dim3 const block(kBlockSize);
#define LAUNCH_MROPE_FP8_HD(HD)                                \
  fused_qknorm_partial_mrope_fp8_kernel<HD, Position, SlotIdx> \
      <<<grid, block, 0, stream>>>(qkv,                        \
                                   q_fp8_out,                  \
                                   kv_fp8_out,                 \
                                   k_cache_out,                \
                                   v_cache_out,                \
                                   slot_mapping,               \
                                   num_tokens,                 \
                                   num_heads_q,                \
                                   num_heads_k,                \
                                   total_heads_per_token,      \
                                   k_head_offset,              \
                                   rotary_dim,                 \
                                   eps,                        \
                                   weight_offset,              \
                                   q_weight,                   \
                                   k_weight,                   \
                                   cos_sin_cache,              \
                                   positions,                  \
                                   axis_stride,                \
                                   position_stride,            \
                                   time_section,               \
                                   height_section,             \
                                   width_section,              \
                                   mrope_interleaved)
  if (head_dim == 128) {
    LAUNCH_MROPE_FP8_HD(128);
  } else if (head_dim == 256) {
    LAUNCH_MROPE_FP8_HD(256);
  } else {
    CHECK(false) << "Unsupported head_dim for fused_qk_norm_partial_mrope_fp8: "
                 << head_dim;
  }
#undef LAUNCH_MROPE_FP8_HD
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> fused_qk_norm_partial_mrope_fp8(
    const torch::Tensor& qkv,
    int64_t num_heads_q,
    int64_t num_heads_k,
    int64_t head_dim,
    int64_t rotary_dim,
    double eps,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin_cache,
    const torch::Tensor& positions,
    int64_t k_head_offset,
    const std::vector<int64_t>& mrope_section,
    bool mrope_interleaved,
    std::optional<torch::Tensor> k_cache,
    std::optional<torch::Tensor> v_cache,
    std::optional<torch::Tensor> slot_mapping) {
  CHECK(qkv.defined() && positions.defined() && q_weight.defined() &&
        k_weight.defined() && cos_sin_cache.defined());
  CHECK(qkv.device().is_privateuseone());
  CHECK_EQ(positions.device(), qkv.device());
  CHECK_EQ(q_weight.device(), qkv.device());
  CHECK_EQ(k_weight.device(), qkv.device());
  CHECK_EQ(cos_sin_cache.device(), qkv.device());
  CHECK(qkv.dim() == 2);
  CHECK(qkv.is_contiguous());
  CHECK(qkv.scalar_type() == torch::kBFloat16);
  CHECK_EQ(reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16, 0);
  CHECK_EQ(q_weight.dim(), 1);
  CHECK_EQ(k_weight.dim(), 1);
  CHECK_EQ(q_weight.scalar_type(), torch::kBFloat16);
  CHECK_EQ(k_weight.scalar_type(), torch::kBFloat16);
  CHECK_EQ(q_weight.size(0), head_dim);
  CHECK_EQ(k_weight.size(0), head_dim);
  if (q_weight.is_contiguous()) {
    CHECK_EQ(reinterpret_cast<uintptr_t>(q_weight.data_ptr()) % 16, 0);
  }
  if (k_weight.is_contiguous()) {
    CHECK_EQ(reinterpret_cast<uintptr_t>(k_weight.data_ptr()) % 16, 0);
  }
  CHECK_EQ(cos_sin_cache.dim(), 2);
  CHECK_EQ(cos_sin_cache.size(1), rotary_dim);
  if (cos_sin_cache.scalar_type() == torch::kBFloat16 &&
      cos_sin_cache.is_contiguous()) {
    CHECK_EQ(reinterpret_cast<uintptr_t>(cos_sin_cache.data_ptr()) % 16, 0);
  }
  const bool is_1d_positions = (positions.dim() == 1);
  if (is_1d_positions) {
    CHECK_EQ(positions.size(0), qkv.size(0));
  } else {
    CHECK_EQ(positions.dim(), 2);
    CHECK_EQ(positions.size(0), 3);
    CHECK_EQ(positions.size(1), qkv.size(0));
    CHECK_EQ(mrope_section.size(), 3u);
  }
  const int64_t pos_axis_stride = is_1d_positions ? 0 : positions.stride(0);
  const int64_t pos_token_stride =
      is_1d_positions ? positions.stride(0) : positions.stride(1);
  const int time_section =
      mrope_section.size() == 3u ? static_cast<int>(mrope_section[0]) : 0;
  const int height_section =
      mrope_section.size() == 3u ? static_cast<int>(mrope_section[1]) : 0;
  const int width_section =
      mrope_section.size() == 3u ? static_cast<int>(mrope_section[2]) : 0;
  CHECK(head_dim == 128 || head_dim == 256);
  const int64_t elems_per_thread = head_dim / 32;
  CHECK(rotary_dim > 0);
  CHECK(rotary_dim <= head_dim);
  CHECK((rotary_dim / 2) % elems_per_thread == 0);
  CHECK(qkv.size(1) % head_dim == 0);

  const int64_t num_tokens = qkv.size(0);
  const int64_t total_heads_per_token = qkv.size(1) / head_dim;
  CHECK(total_heads_per_token >= k_head_offset + 2 * num_heads_k);

  const bool has_k_cache = k_cache.has_value() && k_cache->defined();
  const bool has_v_cache = v_cache.has_value() && v_cache->defined();
  const bool has_slot_mapping =
      slot_mapping.has_value() && slot_mapping->defined();
  CHECK((has_k_cache == has_v_cache) && (has_k_cache == has_slot_mapping))
      << "fused_qk_norm_partial_mrope_fp8 requires k_cache, v_cache, and "
         "slot_mapping to either all be provided or all be omitted";

  uint8_t* k_cache_ptr = nullptr;
  uint8_t* v_cache_ptr = nullptr;
  bool scatter_i64 = false;
  const void* slots_ptr = nullptr;
  if (has_k_cache) {
    CHECK_EQ(k_cache->device(), qkv.device());
    CHECK_EQ(v_cache->device(), qkv.device());
    CHECK_EQ(slot_mapping->device(), qkv.device());
    CHECK(k_cache->scalar_type() == torch::kFloat8_e4m3fn);
    CHECK(v_cache->scalar_type() == torch::kFloat8_e4m3fn);
    CHECK(k_cache->is_contiguous() && v_cache->is_contiguous());
    CHECK(k_cache->dim() == 4);
    CHECK(k_cache->sizes() == v_cache->sizes());
    CHECK(k_cache->size(2) == num_heads_k);
    CHECK(k_cache->size(3) == head_dim);
    CHECK_EQ(reinterpret_cast<uintptr_t>(k_cache->data_ptr()) % 16, 0);
    CHECK_EQ(reinterpret_cast<uintptr_t>(v_cache->data_ptr()) % 16, 0);
    CHECK(slot_mapping->dim() == 1);
    CHECK(slot_mapping->is_contiguous());
    CHECK(slot_mapping->size(0) >= num_tokens);
    k_cache_ptr =
        reinterpret_cast<uint8_t*>(k_cache->data_ptr<c10::Float8_e4m3fn>());
    v_cache_ptr =
        reinterpret_cast<uint8_t*>(v_cache->data_ptr<c10::Float8_e4m3fn>());
    if (slot_mapping->scalar_type() == torch::kInt64) {
      scatter_i64 = true;
      slots_ptr = slot_mapping->data_ptr<int64_t>();
    } else if (slot_mapping->scalar_type() == torch::kInt32) {
      scatter_i64 = false;
      slots_ptr = slot_mapping->data_ptr<int32_t>();
    } else {
      CHECK(false) << "Unsupported slot_mapping dtype for "
                      "fused_qk_norm_partial_mrope_fp8: "
                   << slot_mapping->scalar_type();
    }
  }

  const auto fp8_opts = qkv.options().dtype(torch::kFloat8_e4m3fn);
  torch::Tensor q_fp8 =
      torch::empty({num_tokens, num_heads_q * head_dim}, fp8_opts);
  torch::Tensor kv_fp8 =
      torch::empty({num_tokens, 2 * num_heads_k * head_dim}, fp8_opts);
  if (num_tokens == 0) {
    return std::make_tuple(q_fp8, kv_fp8);
  }

  const torch::Tensor cos_sin_contig =
      cos_sin_cache.scalar_type() == torch::kBFloat16 &&
              cos_sin_cache.is_contiguous()
          ? cos_sin_cache
          : cos_sin_cache.to(torch::kBFloat16).contiguous();
  const torch::Tensor q_w_contig =
      q_weight.is_contiguous() ? q_weight : q_weight.contiguous();
  const torch::Tensor k_w_contig =
      k_weight.is_contiguous() ? k_weight : k_weight.contiguous();
  CHECK_EQ(reinterpret_cast<uintptr_t>(cos_sin_contig.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(q_w_contig.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(k_w_contig.data_ptr()) % 16, 0);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(qkv));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  auto* q_fp8_ptr =
      reinterpret_cast<uint8_t*>(q_fp8.data_ptr<c10::Float8_e4m3fn>());
  auto* kv_fp8_ptr =
      reinterpret_cast<uint8_t*>(kv_fp8.data_ptr<c10::Float8_e4m3fn>());

  auto dispatch_slots = [&](auto const* pos_ptr) {
    using Position = std::decay_t<decltype(*pos_ptr)>;
    if (scatter_i64) {
      launch_fused_qknorm_partial_mrope_fp8<Position, int64_t>(
          qkv.data_ptr(),
          q_fp8_ptr,
          kv_fp8_ptr,
          k_cache_ptr,
          v_cache_ptr,
          static_cast<int64_t const*>(slots_ptr),
          static_cast<int>(num_tokens),
          static_cast<int>(num_heads_q),
          static_cast<int>(num_heads_k),
          static_cast<int>(total_heads_per_token),
          static_cast<int>(k_head_offset),
          static_cast<int>(head_dim),
          static_cast<int>(rotary_dim),
          static_cast<float>(eps),
          /*weight_offset=*/1.0f,
          q_w_contig.data_ptr(),
          k_w_contig.data_ptr(),
          cos_sin_contig.data_ptr(),
          pos_ptr,
          pos_axis_stride,
          pos_token_stride,
          time_section,
          height_section,
          width_section,
          mrope_interleaved,
          stream);
    } else {
      launch_fused_qknorm_partial_mrope_fp8<Position, int32_t>(
          qkv.data_ptr(),
          q_fp8_ptr,
          kv_fp8_ptr,
          k_cache_ptr,
          v_cache_ptr,
          static_cast<int32_t const*>(slots_ptr),
          static_cast<int>(num_tokens),
          static_cast<int>(num_heads_q),
          static_cast<int>(num_heads_k),
          static_cast<int>(total_heads_per_token),
          static_cast<int>(k_head_offset),
          static_cast<int>(head_dim),
          static_cast<int>(rotary_dim),
          static_cast<float>(eps),
          /*weight_offset=*/1.0f,
          q_w_contig.data_ptr(),
          k_w_contig.data_ptr(),
          cos_sin_contig.data_ptr(),
          pos_ptr,
          pos_axis_stride,
          pos_token_stride,
          time_section,
          height_section,
          width_section,
          mrope_interleaved,
          stream);
    }
  };

  if (positions.scalar_type() == torch::kInt64) {
    dispatch_slots(positions.data_ptr<int64_t>());
  } else if (positions.scalar_type() == torch::kInt32) {
    dispatch_slots(positions.data_ptr<int32_t>());
  } else {
    CHECK(false)
        << "Unsupported positions dtype for fused_qk_norm_partial_mrope_fp8: "
        << positions.scalar_type();
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return std::make_tuple(q_fp8, kv_fp8);
}

}  // namespace xllm::kernel::musa
