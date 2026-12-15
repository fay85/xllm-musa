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

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <glog/logging.h>

#include <cfloat>
#include <atomic>
#include <chrono>
#include <cstdint>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kBlockSize = 256;

__device__ __forceinline__ float positive_probability(float value) {
  return (value > 0.0f && isfinite(value)) ? value : 0.0f;
}

__global__ void rejection_sample_target_only_k1_kernel(
    const int64_t* __restrict__ draft_token_ids,
    const float* __restrict__ draft_probs,
    const float* __restrict__ target_probs,
    const float* __restrict__ uniform_rand,
    const float* __restrict__ recovery_exponential,
    const int64_t* __restrict__ bonus_token_ids,
    int32_t vocab_size,
    int64_t* __restrict__ output) {
  const int32_t batch_index = static_cast<int32_t>(blockIdx.x);
  const int32_t thread_index = static_cast<int32_t>(threadIdx.x);
  const int64_t row_offset = static_cast<int64_t>(batch_index) * vocab_size;
  const int64_t draft_token = draft_token_ids[batch_index];
  const int64_t output_offset = static_cast<int64_t>(batch_index) * 2;

  __shared__ bool rejected;
  __shared__ float shared_scores[kBlockSize];
  __shared__ int64_t shared_tokens[kBlockSize];
  if (thread_index == 0) {
    const float draft_probability =
        positive_probability(draft_probs[batch_index]);
    const float target_probability =
        (draft_token >= 0 && draft_token < vocab_size)
            ? positive_probability(target_probs[row_offset + draft_token])
            : 0.0f;
    const float acceptance_probability =
        draft_probability > 0.0f ? target_probability / draft_probability
                                 : (target_probability > 0.0f ? 1.0f : 0.0f);
    rejected = uniform_rand[batch_index] >= acceptance_probability;
    if (!rejected) {
      output[output_offset] = draft_token;
      output[output_offset + 1] = bonus_token_ids[batch_index];
    }
  }
  __syncthreads();
  if (!rejected) {
    return;
  }

  float best_score = -1.0f;
  int64_t best_token = 0;
  for (int32_t token = thread_index; token < vocab_size;
       token += static_cast<int32_t>(blockDim.x)) {
    if (static_cast<int64_t>(token) == draft_token) {
      continue;
    }
    const float probability =
        positive_probability(target_probs[row_offset + token]);
    const float exponential =
        fmaxf(recovery_exponential[row_offset + token], FLT_MIN);
    const float score = probability / exponential;
    if (score > best_score ||
        (score == best_score && static_cast<int64_t>(token) < best_token)) {
      best_score = score;
      best_token = token;
    }
  }
  shared_scores[thread_index] = best_score;
  shared_tokens[thread_index] = best_token;
  __syncthreads();

  for (int32_t stride = kBlockSize / 2; stride > 0; stride >>= 1) {
    if (thread_index < stride) {
      const float other_score = shared_scores[thread_index + stride];
      const int64_t other_token = shared_tokens[thread_index + stride];
      if (other_score > shared_scores[thread_index] ||
          (other_score == shared_scores[thread_index] &&
           other_token < shared_tokens[thread_index])) {
        shared_scores[thread_index] = other_score;
        shared_tokens[thread_index] = other_token;
      }
    }
    __syncthreads();
  }

  if (thread_index == 0) {
    output[output_offset] = shared_tokens[0];
    output[output_offset + 1] = -1;
  }
}

}  // namespace

torch::Tensor rejection_sample_target_only_k1(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& draft_probs,
    const torch::Tensor& target_probs,
    const torch::Tensor& uniform_rand,
    const torch::Tensor& recovery_exponential,
    const torch::Tensor& bonus_token_ids) {
  CHECK_EQ(draft_token_ids.dim(), 2);
  CHECK_EQ(draft_token_ids.size(1), 1);
  CHECK_EQ(draft_probs.sizes(), draft_token_ids.sizes());
  CHECK_EQ(target_probs.dim(), 3);
  CHECK_EQ(target_probs.size(0), draft_token_ids.size(0));
  CHECK_EQ(target_probs.size(1), 1);
  CHECK_EQ(uniform_rand.sizes(), draft_token_ids.sizes());
  CHECK_EQ(recovery_exponential.sizes(), target_probs.sizes());
  CHECK_EQ(bonus_token_ids.numel(), draft_token_ids.size(0));
  CHECK_GT(target_probs.size(2), 0);

  const int64_t batch_size = draft_token_ids.size(0);
  auto ids = draft_token_ids.to(torch::kInt64).contiguous();
  auto draft_probability = draft_probs.to(torch::kFloat32).contiguous();
  auto target_probability = target_probs.to(torch::kFloat32).contiguous();
  auto acceptance_rand = uniform_rand.to(torch::kFloat32).contiguous();
  auto resample_exponential =
      recovery_exponential.to(torch::kFloat32).contiguous();
  auto bonus =
      bonus_token_ids.to(torch::kInt64).reshape({batch_size}).contiguous();
  auto output = torch::empty(
      {batch_size, 2},
      torch::TensorOptions().dtype(torch::kInt64).device(ids.device()));
  if (batch_size == 0) {
    return output;
  }

  const at::cuda::OptionalCUDAGuard device_guard(ids.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  rejection_sample_target_only_k1_kernel<<<batch_size, kBlockSize, 0, stream>>>(
      ids.data_ptr<int64_t>(),
      draft_probability.data_ptr<float>(),
      target_probability.data_ptr<float>(),
      acceptance_rand.data_ptr<float>(),
      resample_exponential.data_ptr<float>(),
      bonus.data_ptr<int64_t>(),
      static_cast<int32_t>(target_probability.size(2)),
      output.data_ptr<int64_t>());
  return output;
}


// ============================================================================
// MegaKernel #1 (MUSA): Fused Non-Greedy Sampling & Rejection Verification
// - mk_fused_temp_topk_topp_sample: 2-pass 256-bin Radix-Select Top-K/Top-P +
//   in-SMEM Softmax/Nucleus/CDF sample + vectorized in-place logits writeback.
// - mk_fused_rejection_sample_from_logits: single-pass sparse/dense target-only
//   rejection sampling directly from filtered target logits.
// - mk_fast_random_sample: single-pass sparse-skipping Gumbel-max random_sample.
// ============================================================================
namespace {

__device__ __forceinline__ float mk_bf16_bits_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t mk_f32_to_bf16_bits(float v) {
  uint32_t u = __float_as_uint(v);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>(0x7fc0u);
  const uint32_t lsb = (u >> 16) & 1u;
  return static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ uint16_t mk_bf16_to_order_u16(uint16_t b) {
  if ((b & 0x7fffu) > 0x7f80u) b = 0xff80u;  // NaN -> -inf
  return (b & 0x8000u) ? static_cast<uint16_t>(~b)
                       : static_cast<uint16_t>(b ^ 0x8000u);
}

__device__ __forceinline__ uint16_t mk_f32_to_order_u16(float v) {
  uint32_t u = __float_as_uint(v);
  if ((u & 0x7fffffffu) > 0x7f800000u) u = 0xff800000u;  // NaN -> -inf
  const uint32_t ord = (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
  return static_cast<uint16_t>(ord >> 16);
}

__device__ __forceinline__ float mk_hash_uniform01(uint64_t seed,
                                                   uint32_t row,
                                                   uint32_t col) {
  uint64_t x = seed ^ (static_cast<uint64_t>(row) * 0x9e3779b97f4a7c15ULL) ^
               (static_cast<uint64_t>(col) * 0xbf58476d1ce4e5b9ULL);
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  x = x ^ (x >> 31);
  const uint32_t m = static_cast<uint32_t>((x >> 40) & 0xffffffu);
  return (static_cast<float>(m) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float mk_warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
  }
  return v;
}

__device__ __forceinline__ float mk_warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off, 32);
  }
  return v;
}

__device__ __forceinline__ int32_t mk_warp_scan_inc_i32(int32_t v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, v, off, 32);
    if (lane >= off) v += up;
  }
  return v;
}

__device__ __forceinline__ float mk_warp_scan_inc_f32(float v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const float up = __shfl_up_sync(0xffffffffu, v, off, 32);
    if (lane >= off) v += up;
  }
  return v;
}

__device__ __forceinline__ void mk_block_scan_inc_256_i32(int32_t* s_arr,
                                                          int32_t* s_warp) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  int32_t v = mk_warp_scan_inc_i32(s_arr[tid]);
  if (lane == 31) s_warp[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int32_t w = (lane < 8) ? s_warp[lane] : 0;
    w = mk_warp_scan_inc_i32(w);
    if (lane < 8) s_warp[lane] = w;
  }
  __syncthreads();
  if (warp > 0) v += s_warp[warp - 1];
  s_arr[tid] = v;
  __syncthreads();
}

__device__ __forceinline__ void mk_block_scan_inc_256_f32(float* s_arr,
                                                          float* s_warp) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float v = mk_warp_scan_inc_f32(s_arr[tid]);
  if (lane == 31) s_warp[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float w = (lane < 8) ? s_warp[lane] : 0.0f;
    w = mk_warp_scan_inc_f32(w);
    if (lane < 8) s_warp[lane] = w;
  }
  __syncthreads();
  if (warp > 0) v += s_warp[warp - 1];
  s_arr[tid] = v;
  __syncthreads();
}

__device__ __forceinline__ void mk_bitonic_sort_256_desc(float* s_val,
                                                         int32_t* s_idx) {
  const int tid = threadIdx.x;
  for (int k = 2; k <= 256; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const bool desc = ((tid & k) == 0);
        const float va = s_val[tid];
        const float vb = s_val[ixj];
        const int32_t ia = s_idx[tid];
        const int32_t ib = s_idx[ixj];
        const bool a_before_b = (va > vb) || (va == vb && ia < ib);
        if (desc ? !a_before_b : a_before_b) {
          s_val[tid] = vb;
          s_val[ixj] = va;
          s_idx[tid] = ib;
          s_idx[ixj] = ia;
        }
      }
      __syncthreads();
    }
  }
}

template <bool IsBF16>
__device__ __forceinline__ float mk_load_scaled_f32(const void* row_ptr,
                                                    int32_t col,
                                                    float inv_temp,
                                                    uint16_t& out_ord16) {
  if constexpr (IsBF16) {
    const uint16_t raw = reinterpret_cast<const uint16_t*>(row_ptr)[col];
    float vf = mk_bf16_bits_to_f32(raw);
    if (inv_temp != 1.0f) {
      vf *= inv_temp;
      const uint16_t sb = mk_f32_to_bf16_bits(vf);
      out_ord16 = mk_bf16_to_order_u16(sb);
      return mk_bf16_bits_to_f32(sb);
    } else {
      out_ord16 = mk_bf16_to_order_u16(raw);
      return vf;
    }
  } else {
    float vf = reinterpret_cast<const float*>(row_ptr)[col];
    if (inv_temp != 1.0f) vf *= inv_temp;
    out_ord16 = mk_f32_to_order_u16(vf);
    return vf;
  }
}

template <bool IsBF16>
__device__ __forceinline__ void mk_store_val(void* row_ptr,
                                             int32_t col,
                                             float vf) {
  if constexpr (IsBF16) {
    reinterpret_cast<uint16_t*>(row_ptr)[col] = mk_f32_to_bf16_bits(vf);
  } else {
    reinterpret_cast<float*>(row_ptr)[col] = vf;
  }
}

template <bool IsBF16>
__device__ __forceinline__ void mk_fill_row_neginf(void* row_ptr, int32_t V) {
  const int tid = threadIdx.x;
  if constexpr (IsBF16) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && ((V & 7) == 0);
    if (aligned16) {
      const uint4 fill_v = make_uint4(0xff80ff80u, 0xff80ff80u, 0xff80ff80u, 0xff80ff80u);
      uint4* dst = reinterpret_cast<uint4*>(row_ptr);
      const int32_t nvec = V >> 3;
      for (int32_t i = tid; i < nvec; i += 256) {
        dst[i] = fill_v;
      }
    } else {
      uint16_t* dst = reinterpret_cast<uint16_t*>(row_ptr);
      for (int32_t i = tid; i < V; i += 256) {
        dst[i] = 0xff80u;
      }
    }
  } else {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && ((V & 3) == 0);
    if (aligned16) {
      const uint32_t ni = 0xff800000u;
      const uint4 fill_v = make_uint4(ni, ni, ni, ni);
      uint4* dst = reinterpret_cast<uint4*>(row_ptr);
      const int32_t nvec = V >> 2;
      for (int32_t i = tid; i < nvec; i += 256) {
        dst[i] = fill_v;
      }
    } else {
      float* dst = reinterpret_cast<float*>(row_ptr);
      for (int32_t i = tid; i < V; i += 256) {
        dst[i] = -INFINITY;
      }
    }
  }
}

template <bool IsBF16>
__device__ __forceinline__ void mk_dense_sample_from_row(
    const void* row_ptr,
    int32_t V,
    int32_t row,
    bool do_sample_row,
    uint64_t seed,
    int64_t* next_tokens_out,
    float* s_fbuf,
    int32_t* s_ibuf) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float local_max = -INFINITY;
  int32_t local_argmax = 0;
  for (int32_t v = tid; v < V; v += 256) {
    const float vf = IsBF16
                         ? mk_bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[v])
                         : reinterpret_cast<const float*>(row_ptr)[v];
    if (vf > local_max || (vf == local_max && v < local_argmax)) {
      local_max = vf;
      local_argmax = v;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, local_max, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, local_argmax, off, 32);
    if (ov > local_max || (ov == local_max && oi < local_argmax)) {
      local_max = ov;
      local_argmax = oi;
    }
  }
  if (lane == 0) {
    s_fbuf[warp] = local_max;
    s_ibuf[warp] = local_argmax;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? s_fbuf[lane] : -INFINITY;
    int32_t bi = (lane < 8) ? s_ibuf[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_fbuf[0] = bv;
      s_ibuf[0] = bi;
    }
  }
  __syncthreads();
  const float max_v = s_fbuf[0];
  if (!do_sample_row || !isfinite(max_v)) {
    if (tid == 0) next_tokens_out[row] = static_cast<int64_t>(s_ibuf[0]);
    return;
  }
  float best_g = -INFINITY;
  int32_t best_i = s_ibuf[0];
  for (int32_t v = tid; v < V; v += 256) {
    const float vf = IsBF16
                         ? mk_bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[v])
                         : reinterpret_cast<const float*>(row_ptr)[v];
    if (isfinite(vf)) {
      const float u = mk_hash_uniform01(seed, static_cast<uint32_t>(row), static_cast<uint32_t>(v));
      const float g = (vf - max_v) - logf(-logf(u));
      if (g > best_g || (g == best_g && v < best_i)) {
        best_g = g;
        best_i = v;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_g, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_g || (ov == best_g && oi < best_i)) {
      best_g = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_fbuf[warp] = best_g;
    s_ibuf[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? s_fbuf[lane] : -INFINITY;
    int32_t bi = (lane < 8) ? s_ibuf[lane] : s_ibuf[0];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) next_tokens_out[row] = static_cast<int64_t>(bi);
  }
}

template <bool IsBF16>
__global__ void __launch_bounds__(256) mk_fused_temp_topk_topp_sample_kernel(
    void* __restrict__ logits_base,
    const float* __restrict__ temperatures,
    const int64_t* __restrict__ top_k,
    const float* __restrict__ top_p,
    const bool* __restrict__ do_sample,
    const float* __restrict__ rand_u,
    int64_t* __restrict__ next_tokens_out,
    int32_t V,
    uint64_t fallback_seed) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  void* row_ptr = IsBF16
      ? static_cast<void*>(reinterpret_cast<uint16_t*>(logits_base) + static_cast<int64_t>(row) * V)
      : static_cast<void*>(reinterpret_cast<float*>(logits_base) + static_cast<int64_t>(row) * V);

  const float raw_temp = (temperatures != nullptr) ? temperatures[row] : 1.0f;
  const float inv_temp = (raw_temp > 0.0f) ? (1.0f / raw_temp) : 1.0f;
  const int64_t raw_k64 = (top_k != nullptr) ? top_k[row] : 0;
  const int32_t K = (raw_k64 > 0 && raw_k64 < V) ? static_cast<int32_t>(raw_k64) : 0;
  const float raw_p = (top_p != nullptr) ? top_p[row] : 1.0f;
  const bool need_topp = (raw_p > 0.0f && raw_p < 1.0f);
  const bool sample_row = (do_sample != nullptr) ? do_sample[row] : true;

  __shared__ int32_t s_hist[256];
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  __shared__ float s_cdf[256];
  __shared__ int32_t s_w_i32[8];
  __shared__ float s_w_f32[8];
  __shared__ int32_t s_meta[8];

  // FAST REGIME 1: 1 <= K <= 256 (exact 2-pass Radix-Select + SMEM Top-P + Sample)
  if (K >= 1 && K <= 256) {
    s_hist[tid] = 0;
    __syncthreads();

    if constexpr (IsBF16) {
      const bool aligned16 =
          ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && ((V & 7) == 0);
      if (aligned16) {
        const uint4* src = reinterpret_cast<const uint4*>(row_ptr);
        const int32_t nvec = V >> 3;
        for (int32_t i = tid; i < nvec; i += 256) {
          const uint4 raw = __ldg(src + i);
          const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            uint16_t sb = h[e];
            if (inv_temp != 1.0f) {
              sb = mk_f32_to_bf16_bits(mk_bf16_bits_to_f32(sb) * inv_temp);
            }
            const uint16_t ord = mk_bf16_to_order_u16(sb);
            atomicAdd(&s_hist[ord >> 8], 1);
          }
        }
      } else {
        for (int32_t v = tid; v < V; v += 256) {
          uint16_t ord;
          mk_load_scaled_f32<true>(row_ptr, v, inv_temp, ord);
          atomicAdd(&s_hist[ord >> 8], 1);
        }
      }
    } else {
      for (int32_t v = tid; v < V; v += 256) {
        uint16_t ord;
        mk_load_scaled_f32<false>(row_ptr, v, inv_temp, ord);
        atomicAdd(&s_hist[ord >> 8], 1);
      }
    }
    __syncthreads();

    const int32_t rev_bin = 255 - tid;
    const int32_t bin_cnt = s_hist[rev_bin];
    s_idx[tid] = bin_cnt;
    __syncthreads();
    mk_block_scan_inc_256_i32(s_idx, s_w_i32);
    const int32_t incl = s_idx[tid];
    const int32_t excl = incl - bin_cnt;
    if (excl < K && K <= incl) {
      s_meta[0] = rev_bin;
      s_meta[1] = excl;
      s_meta[7] = (incl <= 256) ? 1 : 0;
    }
    __syncthreads();

    const int32_t hi_piv = s_meta[0];
    const int32_t cum_gt = s_meta[1];
    const int32_t fast_hi = s_meta[7];

    s_val[tid] = -INFINITY;
    s_idx[tid] = 0x7fffffff;
    s_hist[tid] = 0;
    if (tid == 0) {
      s_meta[4] = 0;
      s_meta[5] = 0;
    }
    __syncthreads();

    if constexpr (IsBF16) {
      const bool aligned16 =
          ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && ((V & 7) == 0);
      if (aligned16) {
        const uint4* src = reinterpret_cast<const uint4*>(row_ptr);
        const int32_t nvec = V >> 3;
        for (int32_t i = tid; i < nvec; i += 256) {
          const uint4 raw = __ldg(src + i);
          const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
          const int32_t base_v = i << 3;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            uint16_t sb = h[e];
            if (inv_temp != 1.0f) {
              sb = mk_f32_to_bf16_bits(mk_bf16_bits_to_f32(sb) * inv_temp);
            }
            const uint16_t ord = mk_bf16_to_order_u16(sb);
            const int32_t hi = static_cast<int32_t>(ord >> 8);
            if (hi > hi_piv || (fast_hi && hi == hi_piv)) {
              const int32_t pos = atomicAdd(&s_meta[4], 1);
              if (pos < 256) {
                s_val[pos] = mk_bf16_bits_to_f32(sb);
                s_idx[pos] = base_v + e;
              }
            } else if (!fast_hi && hi == hi_piv) {
              atomicAdd(&s_hist[ord & 0xffu], 1);
            }
          }
        }
      } else {
        for (int32_t v = tid; v < V; v += 256) {
          uint16_t ord;
          const float vf = mk_load_scaled_f32<true>(row_ptr, v, inv_temp, ord);
          const int32_t hi = static_cast<int32_t>(ord >> 8);
          if (hi > hi_piv || (fast_hi && hi == hi_piv)) {
            const int32_t pos = atomicAdd(&s_meta[4], 1);
            if (pos < 256) {
              s_val[pos] = vf;
              s_idx[pos] = v;
            }
          } else if (!fast_hi && hi == hi_piv) {
            atomicAdd(&s_hist[ord & 0xffu], 1);
          }
        }
      }
    } else {
      for (int32_t v = tid; v < V; v += 256) {
        uint16_t ord;
        const float vf = mk_load_scaled_f32<false>(row_ptr, v, inv_temp, ord);
        const int32_t hi = static_cast<int32_t>(ord >> 8);
        if (hi > hi_piv || (fast_hi && hi == hi_piv)) {
          const int32_t pos = atomicAdd(&s_meta[4], 1);
          if (pos < 256) {
            s_val[pos] = vf;
            s_idx[pos] = v;
          }
        } else if (!fast_hi && hi == hi_piv) {
          atomicAdd(&s_hist[ord & 0xffu], 1);
        }
      }
    }
    __syncthreads();

    if (!fast_hi) {
      const int32_t rem_hi = K - cum_gt;
      int32_t* s_lo_scan = reinterpret_cast<int32_t*>(s_cdf);
      const int32_t lo_bin = 255 - tid;
      const int32_t lo_cnt = s_hist[lo_bin];
      s_lo_scan[tid] = lo_cnt;
      __syncthreads();
      mk_block_scan_inc_256_i32(s_lo_scan, s_w_i32);
      const int32_t lo_incl = s_lo_scan[tid];
      const int32_t lo_excl = lo_incl - lo_cnt;
      if (lo_excl < rem_hi && rem_hi <= lo_incl) {
        s_meta[2] = lo_bin;
        s_meta[3] = rem_hi - lo_excl;
      }
      __syncthreads();
      const int32_t lo_piv = s_meta[2];
      const int32_t rem_eq = s_meta[3];
      for (int32_t v = tid; v < V; v += 256) {
        uint16_t ord;
        const float vf = mk_load_scaled_f32<IsBF16>(row_ptr, v, inv_temp, ord);
        const int32_t hi = static_cast<int32_t>(ord >> 8);
        if (hi == hi_piv) {
          const int32_t lo = static_cast<int32_t>(ord & 0xffu);
          if (lo > lo_piv) {
            const int32_t pos = atomicAdd(&s_meta[4], 1);
            if (pos < 256) {
              s_val[pos] = vf;
              s_idx[pos] = v;
            }
          } else if (lo == lo_piv) {
            const int32_t eq_i = atomicAdd(&s_meta[5], 1);
            if (eq_i < rem_eq) {
              const int32_t pos = atomicAdd(&s_meta[4], 1);
              if (pos < 256) {
                s_val[pos] = vf;
                s_idx[pos] = v;
              }
            }
          }
        }
      }
      __syncthreads();
    }

    mk_bitonic_sort_256_desc(s_val, s_idx);

    const float max_v = s_val[0];
    float e_val = 0.0f;
    if (tid < K && isfinite(s_val[tid]) && isfinite(max_v)) {
      e_val = expf(s_val[tid] - max_v);
    }
    s_cdf[tid] = e_val;
    __syncthreads();
    mk_block_scan_inc_256_f32(s_cdf, s_w_f32);

    const float total_e = s_cdf[K - 1];
    if (tid == 0) {
      int32_t n_keep = 0;
      if (total_e > 0.0f && isfinite(total_e)) {
        const float inv_total = 1.0f / total_e;
        for (int32_t i = 0; i < K; ++i) {
          if (!isfinite(s_val[i])) break;
          const float excl_p = (i == 0) ? 0.0f : (s_cdf[i - 1] * inv_total);
          if (need_topp && excl_p > raw_p) break;
          n_keep = i + 1;
        }
      }
      if (n_keep == 0) {
        n_keep = 1;
        if (s_idx[0] >= V) s_idx[0] = 0;
      }
      s_meta[6] = n_keep;

      if (next_tokens_out != nullptr) {
        if (!sample_row || n_keep == 1 || !(total_e > 0.0f && isfinite(total_e))) {
          next_tokens_out[row] = static_cast<int64_t>(s_idx[0]);
        } else {
          const float keep_sum = s_cdf[n_keep - 1];
          const float u = (rand_u != nullptr) ? rand_u[row] : 0.5f;
          const float target = u * keep_sum;
          int32_t chosen = n_keep - 1;
          for (int32_t i = 0; i < n_keep; ++i) {
            if (s_cdf[i] >= target) {
              chosen = i;
              break;
            }
          }
          next_tokens_out[row] = static_cast<int64_t>(s_idx[chosen]);
        }
      }
    }
    __syncthreads();

    mk_fill_row_neginf<IsBF16>(row_ptr, V);
    __syncthreads();
    const int32_t n_keep = s_meta[6];
    if (tid < n_keep && s_idx[tid] >= 0 && s_idx[tid] < V) {
      mk_store_val<IsBF16>(row_ptr, s_idx[tid], s_val[tid]);
    }
    return;
  }

  // GENERAL REGIME 2: K == 0 or K > 256
  if (inv_temp != 1.0f) {
    for (int32_t v = tid; v < V; v += 256) {
      uint16_t dummy;
      const float vf = mk_load_scaled_f32<IsBF16>(row_ptr, v, inv_temp, dummy);
      mk_store_val<IsBF16>(row_ptr, v, vf);
    }
    __syncthreads();
  }

  if (K > 256) {
    s_hist[tid] = 0;
    __syncthreads();
    for (int32_t v = tid; v < V; v += 256) {
      uint16_t ord;
      mk_load_scaled_f32<IsBF16>(row_ptr, v, 1.0f, ord);
      atomicAdd(&s_hist[ord >> 8], 1);
    }
    __syncthreads();
    const int32_t rev_bin = 255 - tid;
    const int32_t bin_cnt = s_hist[rev_bin];
    s_idx[tid] = bin_cnt;
    __syncthreads();
    mk_block_scan_inc_256_i32(s_idx, s_w_i32);
    const int32_t incl = s_idx[tid];
    const int32_t excl = incl - bin_cnt;
    if (excl < K && K <= incl) {
      s_meta[0] = rev_bin;
      s_meta[1] = excl;
    }
    __syncthreads();
    const int32_t hi_piv = s_meta[0];
    const int32_t rem_hi = K - s_meta[1];

    s_hist[tid] = 0;
    __syncthreads();
    for (int32_t v = tid; v < V; v += 256) {
      uint16_t ord;
      mk_load_scaled_f32<IsBF16>(row_ptr, v, 1.0f, ord);
      if (static_cast<int32_t>(ord >> 8) == hi_piv) {
        atomicAdd(&s_hist[ord & 0xffu], 1);
      }
    }
    __syncthreads();
    const int32_t lo_bin = 255 - tid;
    const int32_t lo_cnt = s_hist[lo_bin];
    s_idx[tid] = lo_cnt;
    __syncthreads();
    mk_block_scan_inc_256_i32(s_idx, s_w_i32);
    const int32_t lo_incl = s_idx[tid];
    const int32_t lo_excl = lo_incl - lo_cnt;
    if (lo_excl < rem_hi && rem_hi <= lo_incl) {
      s_meta[2] = lo_bin;
      s_meta[3] = rem_hi - lo_excl;
    }
    if (tid == 0) s_meta[5] = 0;
    __syncthreads();
    const uint16_t piv16 = static_cast<uint16_t>((hi_piv << 8) | s_meta[2]);
    const int32_t rem_eq = s_meta[3];
    for (int32_t v = tid; v < V; v += 256) {
      uint16_t ord;
      mk_load_scaled_f32<IsBF16>(row_ptr, v, 1.0f, ord);
      if (ord < piv16) {
        mk_store_val<IsBF16>(row_ptr, v, -INFINITY);
      } else if (ord == piv16) {
        if (atomicAdd(&s_meta[5], 1) >= rem_eq) {
          mk_store_val<IsBF16>(row_ptr, v, -INFINITY);
        }
      }
    }
    __syncthreads();
  }

  if (need_topp) {
    float lmax = -INFINITY;
    for (int32_t v = tid; v < V; v += 256) {
      uint16_t dummy;
      const float vf = mk_load_scaled_f32<IsBF16>(row_ptr, v, 1.0f, dummy);
      lmax = fmaxf(lmax, vf);
    }
    lmax = mk_warp_reduce_max(lmax);
    if ((tid & 31) == 0) s_w_f32[tid >> 5] = lmax;
    __syncthreads();
    if (tid < 32) {
      float mv = (tid < 8) ? s_w_f32[tid] : -INFINITY;
      mv = mk_warp_reduce_max(mv);
      if (tid == 0) s_w_f32[0] = mv;
    }
    __syncthreads();
    const float max_v = s_w_f32[0];
    if (isfinite(max_v)) {
      s_cdf[tid] = 0.0f;
      __syncthreads();
      for (int32_t v = tid; v < V; v += 256) {
        uint16_t ord;
        const float vf = mk_load_scaled_f32<IsBF16>(row_ptr, v, 1.0f, ord);
        if (isfinite(vf)) {
          atomicAdd(&s_cdf[ord >> 8], expf(vf - max_v));
        }
      }
      __syncthreads();
      const int32_t rev_bin = 255 - tid;
      const float bp = s_cdf[rev_bin];
      s_val[tid] = bp;
      __syncthreads();
      mk_block_scan_inc_256_f32(s_val, s_w_f32);
      const float tot = s_val[255];
      const float cutoff = raw_p * tot;
      if (tid == 0) {
        s_meta[0] = 0;
        s_w_f32[1] = 0.0f;
      }
      __syncthreads();
      const float incl = s_val[tid];
      const float excl = incl - bp;
      if (excl < cutoff && cutoff <= incl) {
        s_meta[0] = rev_bin;
        s_w_f32[1] = excl;
      }
      __syncthreads();
      const int32_t hi_piv = s_meta[0];
      const float rem_cut = cutoff - s_w_f32[1];
      s_cdf[tid] = 0.0f;
      __syncthreads();
      for (int32_t v = tid; v < V; v += 256) {
        uint16_t ord;
        const float vf = mk_load_scaled_f32<IsBF16>(row_ptr, v, 1.0f, ord);
        if (isfinite(vf) && static_cast<int32_t>(ord >> 8) == hi_piv) {
          atomicAdd(&s_cdf[ord & 0xffu], expf(vf - max_v));
        }
      }
      __syncthreads();
      const int32_t lo_bin = 255 - tid;
      const float lp = s_cdf[lo_bin];
      s_val[tid] = lp;
      __syncthreads();
      mk_block_scan_inc_256_f32(s_val, s_w_f32);
      if (tid == 0) s_meta[2] = 0;
      __syncthreads();
      const float lo_incl = s_val[tid];
      const float lo_excl = lo_incl - lp;
      if (lo_excl < rem_cut && rem_cut <= lo_incl) {
        s_meta[2] = lo_bin;
      }
      __syncthreads();
      const uint16_t piv16 = static_cast<uint16_t>((hi_piv << 8) | s_meta[2]);
      for (int32_t v = tid; v < V; v += 256) {
        uint16_t ord;
        mk_load_scaled_f32<IsBF16>(row_ptr, v, 1.0f, ord);
        if (ord < piv16) {
          mk_store_val<IsBF16>(row_ptr, v, -INFINITY);
        }
      }
      __syncthreads();
    }
  }

  if (next_tokens_out != nullptr) {
    mk_dense_sample_from_row<IsBF16>(
        row_ptr, V, row, sample_row, fallback_seed, next_tokens_out, s_w_f32, s_w_i32);
  }
}

template <bool IsBF16>
__global__ void __launch_bounds__(256) mk_fused_rejection_from_logits_kernel(
    const void* __restrict__ target_logits,
    const int64_t* __restrict__ draft_ids,
    const float* __restrict__ uniform_rand,
    const float* __restrict__ recover_rand,
    int8_t* __restrict__ acc_flags_out,
    int64_t* __restrict__ chosen_out,
    int32_t n_spec,
    int32_t V,
    int64_t batch_stride_rows,
    uint64_t fallback_seed) {
  const int32_t flat_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t b = flat_idx / n_spec;
  const int32_t t = flat_idx - b * n_spec;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int64_t row_linear = static_cast<int64_t>(b) * batch_stride_rows + t;
  const void* row_ptr = IsBF16
      ? static_cast<const void*>(reinterpret_cast<const uint16_t*>(target_logits) + row_linear * V)
      : static_cast<const void*>(reinterpret_cast<const float*>(target_logits) + row_linear * V);
  const int64_t draft_id = draft_ids[flat_idx];

  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  __shared__ float s_cdf[256];
  __shared__ float s_w_f32[8];
  __shared__ int32_t s_w_i32[8];
  __shared__ int32_t s_n_fin;

  if (tid == 0) s_n_fin = 0;
  __syncthreads();

  float lmax = -INFINITY;
  if constexpr (IsBF16) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && ((V & 7) == 0);
    if (aligned16) {
      const uint4* src = reinterpret_cast<const uint4*>(row_ptr);
      const int32_t nvec = V >> 3;
      for (int32_t i = tid; i < nvec; i += 256) {
        const uint4 raw = __ldg(src + i);
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&raw);
        const int32_t base_v = i << 3;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const uint16_t bits = h[e];
          if ((bits & 0x7f80u) != 0x7f80u) {
            const float vf = mk_bf16_bits_to_f32(bits);
            lmax = fmaxf(lmax, vf);
            const int32_t pos = atomicAdd(&s_n_fin, 1);
            if (pos < 256) {
              s_val[pos] = vf;
              s_idx[pos] = base_v + e;
            }
          }
        }
      }
    } else {
      const uint16_t* src = reinterpret_cast<const uint16_t*>(row_ptr);
      for (int32_t v = tid; v < V; v += 256) {
        const uint16_t bits = __ldg(src + v);
        if ((bits & 0x7f80u) != 0x7f80u) {
          const float vf = mk_bf16_bits_to_f32(bits);
          lmax = fmaxf(lmax, vf);
          const int32_t pos = atomicAdd(&s_n_fin, 1);
          if (pos < 256) {
            s_val[pos] = vf;
            s_idx[pos] = v;
          }
        }
      }
    }
  } else {
    const float* src = reinterpret_cast<const float*>(row_ptr);
    for (int32_t v = tid; v < V; v += 256) {
      const float vf = __ldg(src + v);
      if (isfinite(vf)) {
        lmax = fmaxf(lmax, vf);
        const int32_t pos = atomicAdd(&s_n_fin, 1);
        if (pos < 256) {
          s_val[pos] = vf;
          s_idx[pos] = v;
        }
      }
    }
  }

  lmax = mk_warp_reduce_max(lmax);
  if (lane == 0) s_w_f32[warp] = lmax;
  __syncthreads();
  if (warp == 0) {
    float mv = (lane < 8) ? s_w_f32[lane] : -INFINITY;
    mv = mk_warp_reduce_max(mv);
    if (lane == 0) s_w_f32[0] = mv;
  }
  __syncthreads();

  const float max_v = s_w_f32[0];
  const int32_t n_fin = s_n_fin;

  if (n_fin >= 1 && n_fin <= 256 && isfinite(max_v)) {
    float ev = 0.0f;
    float rem_ev = 0.0f;
    float draft_ev_t = 0.0f;
    if (tid < n_fin) {
      ev = expf(s_val[tid] - max_v);
      if (static_cast<int64_t>(s_idx[tid]) == draft_id) {
        draft_ev_t = ev;
        rem_ev = 0.0f;
      } else {
        rem_ev = ev;
      }
    }
    float sum_e = mk_warp_reduce_sum(ev);
    float d_e = mk_warp_reduce_sum(draft_ev_t);
    if (lane == 0) {
      s_w_f32[warp] = sum_e;
      reinterpret_cast<float*>(s_w_i32)[warp] = d_e;
    }
    __syncthreads();
    if (warp == 0) {
      float se = (lane < 8) ? s_w_f32[lane] : 0.0f;
      float de = (lane < 8) ? reinterpret_cast<float*>(s_w_i32)[lane] : 0.0f;
      se = mk_warp_reduce_sum(se);
      de = mk_warp_reduce_sum(de);
      if (lane == 0) {
        s_w_f32[0] = se;
        reinterpret_cast<float*>(s_w_i32)[0] = de;
      }
    }
    __syncthreads();
    const float total_e = s_w_f32[0];
    const float draft_e = reinterpret_cast<float*>(s_w_i32)[0];
    const float p_draft = (total_e > 0.0f) ? (draft_e / total_e) : 0.0f;

    s_cdf[tid] = rem_ev;
    __syncthreads();
    mk_block_scan_inc_256_f32(s_cdf, s_w_f32);

    if (tid == 0) {
      const float u_acc = uniform_rand[flat_idx];
      if (u_acc <= p_draft) {
        acc_flags_out[flat_idx] = 1;
        chosen_out[flat_idx] = draft_id;
      } else {
        acc_flags_out[flat_idx] = 0;
        const float rem_sum = s_cdf[n_fin - 1];
        const float u_rec = recover_rand[flat_idx];
        if (rem_sum > 0.0f && isfinite(rem_sum)) {
          const float target = u_rec * rem_sum;
          int32_t pick = -1;
          for (int32_t i = 0; i < n_fin; ++i) {
            if (static_cast<int64_t>(s_idx[i]) != draft_id && s_cdf[i] >= target) {
              pick = s_idx[i];
              break;
            }
          }
          if (pick < 0) {
            for (int32_t i = n_fin - 1; i >= 0; --i) {
              if (static_cast<int64_t>(s_idx[i]) != draft_id) {
                pick = s_idx[i];
                break;
              }
            }
          }
          chosen_out[flat_idx] = (pick >= 0) ? static_cast<int64_t>(pick) : draft_id;
        } else {
          int64_t unif_tok = static_cast<int64_t>(u_rec * static_cast<float>(V));
          if (unif_tok >= V) unif_tok = V - 1;
          chosen_out[flat_idx] = unif_tok;
        }
      }
    }
    return;
  }

  // GENERAL DENSE PATH (n_fin > 256)
  float lsum = 0.0f;
  float best_g = -INFINITY;
  int32_t best_i = 0;
  for (int32_t v = tid; v < V; v += 256) {
    const float vf = IsBF16
                         ? mk_bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[v])
                         : reinterpret_cast<const float*>(row_ptr)[v];
    if (isfinite(vf) && isfinite(max_v)) {
      lsum += expf(vf - max_v);
      if (static_cast<int64_t>(v) != draft_id) {
        const float u = mk_hash_uniform01(fallback_seed, static_cast<uint32_t>(flat_idx), static_cast<uint32_t>(v));
        const float g = (vf - max_v) - logf(-logf(u));
        if (g > best_g || (g == best_g && v < best_i)) {
          best_g = g;
          best_i = v;
        }
      }
    }
  }
  lsum = mk_warp_reduce_sum(lsum);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_g, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
    if (ov > best_g || (ov == best_g && oi < best_i)) {
      best_g = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_w_f32[warp] = lsum;
    s_val[warp] = best_g;
    s_w_i32[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float se = (lane < 8) ? s_w_f32[lane] : 0.0f;
    float bg = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t bi = (lane < 8) ? s_w_i32[lane] : 0;
    se = mk_warp_reduce_sum(se);
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bg, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
      if (ov > bg || (ov == bg && oi < bi)) {
        bg = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      float draft_e = 0.0f;
      if (draft_id >= 0 && draft_id < V && isfinite(max_v)) {
        const float dv = IsBF16
                             ? mk_bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[draft_id])
                             : reinterpret_cast<const float*>(row_ptr)[draft_id];
        if (isfinite(dv)) draft_e = expf(dv - max_v);
      }
      const float p_draft = (se > 0.0f) ? (draft_e / se) : 0.0f;
      if (uniform_rand[flat_idx] <= p_draft) {
        acc_flags_out[flat_idx] = 1;
        chosen_out[flat_idx] = draft_id;
      } else {
        acc_flags_out[flat_idx] = 0;
        if (isfinite(bg)) {
          chosen_out[flat_idx] = static_cast<int64_t>(bi);
        } else {
          int64_t unif_tok = static_cast<int64_t>(recover_rand[flat_idx] * static_cast<float>(V));
          if (unif_tok >= V) unif_tok = V - 1;
          chosen_out[flat_idx] = unif_tok;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(32) mk_finalize_rejection_mask_kernel(
    const int8_t* __restrict__ acc_flags,
    const int64_t* __restrict__ chosen,
    const int64_t* __restrict__ bonus_ids,
    int64_t* __restrict__ accepted_out,
    int64_t* __restrict__ masked_out,
    int32_t n_spec) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (threadIdx.x != 0) return;
  const int32_t n_out = n_spec + 1;
  int32_t first_rej = n_spec;
  for (int32_t t = 0; t < n_spec; ++t) {
    const int64_t tok = chosen[b * n_spec + t];
    accepted_out[b * n_out + t] = tok;
    if (first_rej == n_spec && acc_flags[b * n_spec + t] == 0) {
      first_rej = t;
    }
  }
  accepted_out[b * n_out + n_spec] = bonus_ids[b];
  if (masked_out != nullptr) {
    for (int32_t t = 0; t < n_out; ++t) {
      masked_out[b * n_out + t] = (t <= first_rej) ? accepted_out[b * n_out + t] : int64_t{-1};
    }
  }
}

template <bool IsBF16>
__global__ void __launch_bounds__(256) mk_fast_random_sample_kernel(
    const void* __restrict__ probs_base,
    int64_t* __restrict__ out_ids,
    int32_t V,
    uint64_t seed) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const void* row_ptr = IsBF16
      ? static_cast<const void*>(reinterpret_cast<const uint16_t*>(probs_base) + static_cast<int64_t>(row) * V)
      : static_cast<const void*>(reinterpret_cast<const float*>(probs_base) + static_cast<int64_t>(row) * V);

  float best_score = -1.0f;
  int32_t best_idx = 0;
  for (int32_t v = tid; v < V; v += 256) {
    const float p = IsBF16
                        ? mk_bf16_bits_to_f32(reinterpret_cast<const uint16_t*>(row_ptr)[v])
                        : reinterpret_cast<const float*>(row_ptr)[v];
    if (p > 0.0f && isfinite(p)) {
      const float u = mk_hash_uniform01(seed, static_cast<uint32_t>(row), static_cast<uint32_t>(v));
      const float exp_n = fmaxf(-logf(u), 3e-8f);
      const float score = p / exp_n;
      if (score > best_score || (score == best_score && v < best_idx)) {
        best_score = score;
        best_idx = v;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_score, off, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, off, 32);
    if (ov > best_score || (ov == best_score && oi < best_idx)) {
      best_score = ov;
      best_idx = oi;
    }
  }
  __shared__ float s_val[8];
  __shared__ int32_t s_idx[8];
  if (lane == 0) {
    s_val[warp] = best_score;
    s_idx[warp] = best_idx;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? s_val[lane] : -1.0f;
    int32_t bi = (lane < 8) ? s_idx[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) out_ids[row] = static_cast<int64_t>(bi);
  }
}

uint64_t next_mk_rng_seed() {
  static std::atomic<uint64_t> counter{0x9e3779b97f4a7c15ULL};
  uint64_t x = counter.fetch_add(0x517cc1b727220a95ULL, std::memory_order_relaxed);
  x ^= static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  return x ^ (x >> 31);
}

}  // namespace

bool mk_fused_temp_topk_topp_sample(
    torch::Tensor& logits,
    const torch::Tensor& temperatures,
    const torch::Tensor& top_k,
    const torch::Tensor& top_p,
    const torch::Tensor& do_sample,
    torch::Tensor* next_tokens_out) {
  if (!logits.defined() || logits.dim() != 2 || !logits.is_contiguous()) {
    return false;
  }
  const auto dtype = logits.scalar_type();
  if (dtype != torch::kBFloat16 && dtype != torch::kFloat32) {
    return false;
  }
  const int64_t M = logits.size(0);
  const int64_t V = logits.size(1);
  if (M <= 0 || V <= 0) {
    if (next_tokens_out != nullptr) {
      *next_tokens_out = torch::empty({M}, logits.options().dtype(torch::kInt64));
    }
    return true;
  }
  const at::cuda::OptionalCUDAGuard device_guard(logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  torch::Tensor temp_c = temperatures.defined()
                             ? temperatures.to(torch::kFloat32).contiguous()
                             : torch::Tensor();
  torch::Tensor topk_c = top_k.defined()
                             ? top_k.to(torch::kInt64).contiguous()
                             : torch::Tensor();
  torch::Tensor topp_c = top_p.defined()
                             ? top_p.to(torch::kFloat32).contiguous()
                             : torch::Tensor();
  torch::Tensor dos_c = do_sample.defined()
                            ? do_sample.to(torch::kBool).contiguous()
                            : torch::Tensor();
  torch::Tensor rand_u;
  int64_t* next_ptr = nullptr;
  if (next_tokens_out != nullptr) {
    *next_tokens_out = torch::empty({M}, logits.options().dtype(torch::kInt64));
    next_ptr = next_tokens_out->data_ptr<int64_t>();
    rand_u = torch::rand({M}, logits.options().dtype(torch::kFloat32));
  }
  const uint64_t seed = next_mk_rng_seed();
  if (dtype == torch::kBFloat16) {
    mk_fused_temp_topk_topp_sample_kernel<true><<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        logits.data_ptr(),
        temp_c.defined() ? temp_c.data_ptr<float>() : nullptr,
        topk_c.defined() ? topk_c.data_ptr<int64_t>() : nullptr,
        topp_c.defined() ? topp_c.data_ptr<float>() : nullptr,
        dos_c.defined() ? dos_c.data_ptr<bool>() : nullptr,
        rand_u.defined() ? rand_u.data_ptr<float>() : nullptr,
        next_ptr,
        static_cast<int32_t>(V),
        seed);
  } else {
    mk_fused_temp_topk_topp_sample_kernel<false><<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        logits.data_ptr(),
        temp_c.defined() ? temp_c.data_ptr<float>() : nullptr,
        topk_c.defined() ? topk_c.data_ptr<int64_t>() : nullptr,
        topp_c.defined() ? topp_c.data_ptr<float>() : nullptr,
        dos_c.defined() ? dos_c.data_ptr<bool>() : nullptr,
        rand_u.defined() ? rand_u.data_ptr<float>() : nullptr,
        next_ptr,
        static_cast<int32_t>(V),
        seed);
  }
  return true;
}

std::tuple<torch::Tensor, torch::Tensor> mk_fused_rejection_sample_from_logits(
    const torch::Tensor& target_logits,
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& bonus_token_ids,
    bool mask_out_rejected_tokens) {
  CHECK_EQ(target_logits.dim(), 3);
  const int64_t B = target_logits.size(0);
  const int64_t q_val = target_logits.size(1);
  const int64_t V = target_logits.size(2);
  const int64_t n_spec = q_val - 1;
  CHECK_GT(B, 0);
  CHECK_GT(n_spec, 0);
  CHECK_EQ(draft_token_ids.size(0), B);
  CHECK_EQ(draft_token_ids.size(1), n_spec);

  const at::cuda::OptionalCUDAGuard device_guard(target_logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  torch::Tensor logits_c = target_logits.is_contiguous()
                               ? target_logits
                               : target_logits.contiguous();
  torch::Tensor draft_c = draft_token_ids.to(torch::kInt64).contiguous();
  torch::Tensor bonus_c = bonus_token_ids.to(torch::kInt64).reshape({B}).contiguous();
  torch::Tensor rand_pair = torch::rand(
      {2, B, n_spec}, logits_c.options().dtype(torch::kFloat32));
  torch::Tensor uniform_rand = rand_pair.select(0, 0);
  torch::Tensor recover_rand = rand_pair.select(0, 1);

  torch::Tensor acc_flags = torch::empty({B, n_spec}, logits_c.options().dtype(torch::kInt8));
  torch::Tensor chosen = torch::empty({B, n_spec}, logits_c.options().dtype(torch::kInt64));
  torch::Tensor accepted_out = torch::empty({B, q_val}, logits_c.options().dtype(torch::kInt64));
  torch::Tensor masked_out;
  if (mask_out_rejected_tokens) {
    masked_out = torch::empty({B, q_val}, logits_c.options().dtype(torch::kInt64));
  }

  const uint64_t seed = next_mk_rng_seed();
  const uint32_t total_pos = static_cast<uint32_t>(B * n_spec);
  if (logits_c.scalar_type() == torch::kBFloat16) {
    mk_fused_rejection_from_logits_kernel<true><<<total_pos, 256, 0, stream>>>(
        logits_c.data_ptr(),
        draft_c.data_ptr<int64_t>(),
        uniform_rand.data_ptr<float>(),
        recover_rand.data_ptr<float>(),
        acc_flags.data_ptr<int8_t>(),
        chosen.data_ptr<int64_t>(),
        static_cast<int32_t>(n_spec),
        static_cast<int32_t>(V),
        q_val,
        seed);
  } else {
    torch::Tensor logits_f32 = (logits_c.scalar_type() == torch::kFloat32)
                                   ? logits_c
                                   : logits_c.to(torch::kFloat32).contiguous();
    mk_fused_rejection_from_logits_kernel<false><<<total_pos, 256, 0, stream>>>(
        logits_f32.data_ptr(),
        draft_c.data_ptr<int64_t>(),
        uniform_rand.data_ptr<float>(),
        recover_rand.data_ptr<float>(),
        acc_flags.data_ptr<int8_t>(),
        chosen.data_ptr<int64_t>(),
        static_cast<int32_t>(n_spec),
        static_cast<int32_t>(V),
        q_val,
        seed);
  }
  mk_finalize_rejection_mask_kernel<<<static_cast<uint32_t>(B), 32, 0, stream>>>(
      acc_flags.data_ptr<int8_t>(),
      chosen.data_ptr<int64_t>(),
      bonus_c.data_ptr<int64_t>(),
      accepted_out.data_ptr<int64_t>(),
      mask_out_rejected_tokens ? masked_out.data_ptr<int64_t>() : nullptr,
      static_cast<int32_t>(n_spec));
  return {accepted_out, masked_out};
}

torch::Tensor mk_fast_random_sample(const torch::Tensor& probs) {
  CHECK(probs.dim() == 2 || probs.dim() == 3);
  const bool is_3d = (probs.dim() == 3);
  torch::Tensor flat = is_3d ? probs.reshape({-1, probs.size(2)}) : probs;
  if (!flat.is_contiguous()) flat = flat.contiguous();
  const int64_t M = flat.size(0);
  const int64_t V = flat.size(1);
  auto out = torch::empty({M}, flat.options().dtype(torch::kInt64));
  if (M == 0) {
    return is_3d ? out.reshape({probs.size(0), probs.size(1)}) : out;
  }
  const at::cuda::OptionalCUDAGuard device_guard(flat.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const uint64_t seed = next_mk_rng_seed();
  if (flat.scalar_type() == torch::kBFloat16) {
    mk_fast_random_sample_kernel<true><<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        flat.data_ptr(), out.data_ptr<int64_t>(), static_cast<int32_t>(V), seed);
  } else {
    torch::Tensor f32 = (flat.scalar_type() == torch::kFloat32)
                            ? flat
                            : flat.to(torch::kFloat32).contiguous();
    mk_fast_random_sample_kernel<false><<<static_cast<uint32_t>(M), 256, 0, stream>>>(
        f32.data_ptr(), out.data_ptr<int64_t>(), static_cast<int32_t>(V), seed);
  }
  return is_3d ? out.reshape({probs.size(0), probs.size(1)}) : out;
}

}  // namespace xllm::kernel::musa
