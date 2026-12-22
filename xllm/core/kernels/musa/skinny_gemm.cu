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

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <musa_bf16.h>

#include <cstdint>
#include <cstdlib>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/skinny_gemm.cuh"

namespace xllm::kernel::musa {

namespace {

constexpr int32_t kColsPerBlock = 2;

template <int32_t kRows>
__global__ void __launch_bounds__(skinny::kThreads)
    skinny_gemm_kernel(const __mt_bfloat16* __restrict__ input,
                       const __mt_bfloat16* __restrict__ weight,
                       __mt_bfloat16* __restrict__ output,
                       int32_t cols,
                       int32_t k) {
  __shared__ float warp_partials[skinny::kWarps][kColsPerBlock * kRows];
  skinny::block_gemm<kRows, kColsPerBlock>(
      input,
      weight,
      output,
      static_cast<int32_t>(blockIdx.x) * kColsPerBlock,
      cols,
      k,
      warp_partials);
}

template <int32_t kRows>
void launch_skinny_gemm(const torch::Tensor& input,
                        const torch::Tensor& weight,
                        torch::Tensor& output,
                        cudaStream_t stream) {
  const int32_t k = static_cast<int32_t>(input.size(1));
  const int32_t cols = static_cast<int32_t>(weight.size(0));
  const int32_t blocks = (cols + kColsPerBlock - 1) / kColsPerBlock;
  skinny_gemm_kernel<kRows><<<blocks, skinny::kThreads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(weight.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(output.data_ptr<at::BFloat16>()),
      cols,
      k);
}

bool is_16b_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(uint4) == 0;
}

}  // namespace

bool skinny_bf16_gemm_supported(const torch::Tensor& input,
                                const torch::Tensor& weight,
                                const torch::Tensor& output) {
  if (input.dim() != 2 || weight.dim() != 2 || output.dim() != 2) {
    return false;
  }
  if (input.scalar_type() != torch::kBFloat16 ||
      weight.scalar_type() != torch::kBFloat16 ||
      output.scalar_type() != torch::kBFloat16) {
    return false;
  }
  const int64_t rows = input.size(0);
  const int64_t k = input.size(1);
  const int64_t cols = weight.size(0);
  return rows >= 1 && rows <= skinny::kMaxRows && cols >= 1 && cols <= 256 &&
         weight.size(1) == k && k % skinny::kBf16PerVector == 0 &&
         k / skinny::kBf16PerVector <=
             skinny::kThreads * skinny::kMaxVectorsPerThread &&
         output.size(0) == rows && output.size(1) == cols &&
         input.is_contiguous() && weight.is_contiguous() &&
         output.is_contiguous() && is_16b_aligned(input) &&
         is_16b_aligned(weight);
}

void skinny_bf16_gemm(const torch::Tensor& input,
                      const torch::Tensor& weight,
                      torch::Tensor& output) {
  CHECK(skinny_bf16_gemm_supported(input, weight, output))
      << "unsupported skinny BF16 GEMM: input=" << input.sizes()
      << ", weight=" << weight.sizes() << ", output=" << output.sizes();
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  switch (input.size(0)) {
    case 1:
      launch_skinny_gemm<1>(input, weight, output, stream);
      break;
    case 2:
      launch_skinny_gemm<2>(input, weight, output, stream);
      break;
    case 3:
      launch_skinny_gemm<3>(input, weight, output, stream);
      break;
    case 4:
      launch_skinny_gemm<4>(input, weight, output, stream);
      break;
    case 5:
      launch_skinny_gemm<5>(input, weight, output, stream);
      break;
    case 6:
      launch_skinny_gemm<6>(input, weight, output, stream);
      break;
    case 7:
      launch_skinny_gemm<7>(input, weight, output, stream);
      break;
    default:
      launch_skinny_gemm<skinny::kMaxRows>(input, weight, output, stream);
      break;
  }
  C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace xllm::kernel::musa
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

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <musa_bf16.h>

#include <glog/logging.h>
#include <cmath>
#include <cstdint>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kWarpThreads = 32;
constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / kWarpThreads;
constexpr int32_t kBf16PerVec = 8;

bool use_fixed_prefill_hc(int64_t rows, int64_t hc, int64_t hidden) {
  static const bool enabled = []() {
    const char* value = std::getenv("XLLM_QWEN4_FIXED_HC_PREFILL");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
  }();
  return enabled && rows >= 128 && hc == 4 && hidden == 2048;
}

bool use_hc_single_barrier() {
  static const bool enabled = []() {
    const char* value = std::getenv("XLLM_HM_HC");
    return value != nullptr && value[0] == '2' && value[1] == '\0';
  }();
  return enabled;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& raw, float* out) {
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(words[i] << 16);
    out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* in) {
  __mt_bfloat16 vals[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    vals[i] = __float2bfloat16_rn(in[i]);
  }
  return *reinterpret_cast<const uint4*>(vals);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float block_reduce_sum(float val,
                                                  float* warp_sums) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / kWarpThreads;
  const int32_t lane = tid % kWarpThreads;
#pragma unroll
  for (int32_t offset = kWarpThreads / 2; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset, kWarpThreads);
  }
  if (lane == 0) {
    warp_sums[warp] = val;
  }
  __syncthreads();
  float total = 0.0f;
  if (tid < kWarps) {
    total = warp_sums[tid];
  }
  if (warp == 0) {
#pragma unroll
    for (int32_t offset = kWarps / 2; offset > 0; offset >>= 1) {
      total += __shfl_xor_sync(0xffffffff, total, offset, kWarpThreads);
    }
    if (lane == 0) {
      warp_sums[0] = total;
    }
  }
  __syncthreads();
  return warp_sums[0];
}

__device__ __forceinline__ float hc_reduce(float val, float* warp_sums) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / kWarpThreads;
  const int32_t lane = tid % kWarpThreads;
#pragma unroll
  for (int32_t offset = kWarpThreads / 2; offset > 0; offset >>= 1) {
    val += __shfl_xor_sync(0xffffffff, val, offset, kWarpThreads);
  }
  if (lane == 0) {
    warp_sums[warp] = val;
  }
  __syncthreads();
  // Every warp reduces the same eight partials in the original lane-zero
  // order. Broadcasting within each warp avoids a second block barrier.
  float total = warp_sums[lane % kWarps];
#pragma unroll
  for (int32_t offset = kWarps / 2; offset > 0; offset >>= 1) {
    total += __shfl_xor_sync(0xffffffff, total, offset, kWarpThreads);
  }
  return __shfl_sync(0xffffffff, total, 0, kWarpThreads);
}

// 1. Grouped Gemma RMSNorm:
// Grid: (rows * hc_count), Block: 256 threads.
// Each block normalizes one [hidden_size] slice in FP32.
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_grouped_gemma_rms_norm_kernel(
        const __mt_bfloat16* __restrict__ streams,
        const __mt_bfloat16* __restrict__ weight,
        __mt_bfloat16* __restrict__ out,
        int32_t hc_count,
        int32_t hidden_size,
        float eps) {
  const int32_t block_id = static_cast<int32_t>(blockIdx.x);
  const int32_t row = block_id / hc_count;
  const int32_t hc = block_id % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vectors = hidden_size / kBf16PerVec;

  const int64_t row_base =
      (static_cast<int64_t>(row) * hc_count + hc) * hidden_size;
  const int64_t weight_base = static_cast<int64_t>(hc) * hidden_size;

  const uint4* x_vec = reinterpret_cast<const uint4*>(streams + row_base);
  const uint4* w_vec = reinterpret_cast<const uint4*>(weight + weight_base);
  uint4* y_vec = reinterpret_cast<uint4*>(out + row_base);

  float local_sq = 0.0f;
  // Fast path: H == 2048 -> vectors == 256 == kThreads (1 vec per thread).
  if (vectors == kThreads) {
    const uint4 raw_x = x_vec[tid];
    const uint4 raw_w = w_vec[tid];
    float xf[8];
    float wf[8];
    unpack_bf16x8(raw_x, xf);
    unpack_bf16x8(raw_w, wf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      local_sq += xf[i] * xf[i];
    }
    __shared__ float warp_sums[kWarps];
    const float sum_sq = block_reduce_sum(local_sq, warp_sums);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = xf[i] * inv_rms * (1.0f + wf[i]);
    }
    y_vec[tid] = pack_bf16x8(yf);
    return;
  }

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float xf[8];
    unpack_bf16x8(x_vec[v], xf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      local_sq += xf[i] * xf[i];
    }
  }
  __shared__ float warp_sums[kWarps];
  const float sum_sq = block_reduce_sum(local_sq, warp_sums);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float xf[8];
    float wf[8];
    unpack_bf16x8(x_vec[v], xf);
    unpack_bf16x8(w_vec[v], wf);
    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = xf[i] * inv_rms * (1.0f + wf[i]);
    }
    y_vec[v] = pack_bf16x8(yf);
  }
}

// 2. Fused HC SiLU scale: v = fp32(x) / hc_count; out = bf16(v * sigmoid(v)).
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_silu_scale_kernel(const __mt_bfloat16* __restrict__ hidden,
                               __mt_bfloat16* __restrict__ out,
                               int64_t total_vectors,
                               float inv_hc) {
  const int64_t v =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v >= total_vectors) {
    return;
  }
  const uint4 raw = reinterpret_cast<const uint4*>(hidden)[v];
  float xf[8];
  unpack_bf16x8(raw, xf);
  float yf[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    const float scaled = xf[i] * inv_hc;
    yf[i] = scaled * sigmoid_f32(scaled);
  }
  reinterpret_cast<uint4*>(out)[v] = pack_bf16x8(yf);
}


// 2b. Fused split + HC SiLU scale for packed [M, stride] down+inject GEMM output:
// lowrank[r, 0..lowrank) = silu(down_inject[r, 0..lowrank) / hc_count)
// injection[r, 0..hc_count) = down_inject[r, lowrank..lowrank+hc_count)
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_split_silu_scale_kernel(
        const __mt_bfloat16* __restrict__ down_inject,
        __mt_bfloat16* __restrict__ lowrank_out,
        __mt_bfloat16* __restrict__ injection_out,
        int32_t rows,
        int32_t in_stride,
        int32_t lowrank,
        int32_t hc_count,
        float inv_hc) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vecs = lowrank / kBf16PerVec;
  const __mt_bfloat16* src_row =
      down_inject + static_cast<int64_t>(row) * in_stride;
  __mt_bfloat16* dst_lr = lowrank_out + static_cast<int64_t>(row) * lowrank;
  for (int32_t v = tid; v < vecs; v += kThreads) {
    const uint4 raw = reinterpret_cast<const uint4*>(src_row)[v];
    float xf[8];
    unpack_bf16x8(raw, xf);
    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      const float scaled = xf[i] * inv_hc;
      yf[i] = scaled * sigmoid_f32(scaled);
    }
    reinterpret_cast<uint4*>(dst_lr)[v] = pack_bf16x8(yf);
  }
  if (tid < hc_count) {
    injection_out[static_cast<int64_t>(row) * hc_count + tid] =
        src_row[lowrank + tid];
  }
}

// 3. Fused HC gate mix:
// out[r, h] = bf16(mean_{hc=0..HC-1}(fp32(normed[r, hc, h]) * sigmoid(fp32(gate[r, hc, h]))))
template <bool Fixed>
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_gate_mix_kernel(const __mt_bfloat16* __restrict__ normed,
                             const __mt_bfloat16* __restrict__ gate,
                             __mt_bfloat16* __restrict__ out,
                             int32_t rows,
                             int32_t hc_count,
                             int32_t hidden_size) {
  if constexpr (Fixed) {
    hc_count = 4;
    hidden_size = 2048;
  }
  const int32_t vectors_per_h = hidden_size / kBf16PerVec;
  const int64_t total_vectors = static_cast<int64_t>(rows) * vectors_per_h;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vectors) {
    return;
  }
  const int32_t row = static_cast<int32_t>(idx / vectors_per_h);
  const int32_t vec = static_cast<int32_t>(idx % vectors_per_h);
  const float inv_hc = 1.0f / static_cast<float>(hc_count);

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int32_t hc = 0; hc < hc_count; ++hc) {
    const int64_t off =
        (static_cast<int64_t>(row) * hc_count + hc) * vectors_per_h + vec;
    const uint4 n_raw = reinterpret_cast<const uint4*>(normed)[off];
    const uint4 g_raw = reinterpret_cast<const uint4*>(gate)[off];
    float nf[8];
    float gf[8];
    unpack_bf16x8(n_raw, nf);
    unpack_bf16x8(g_raw, gf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      acc[i] += nf[i] * sigmoid_f32(gf[i]);
    }
  }
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    acc[i] *= inv_hc;
  }
  reinterpret_cast<uint4*>(out)[idx] = pack_bf16x8(acc);
}

// 4. Fused HC combine:
// mixed[r, hc, h] = bf16(fp32(streams[r, hc, h]) + fp32(block_out[r, h]) * w[r, hc])
// where w[r, hc] = injection ? 2.0f * sigmoid(fp32(injection[r, hc]) / hc_count) : 1.0f.
__global__ void __launch_bounds__(kThreads)
    qwen4_hc_combine_kernel(const __mt_bfloat16* __restrict__ streams,
                            const __mt_bfloat16* __restrict__ block_output,
                            const __mt_bfloat16* __restrict__ injection,
                            __mt_bfloat16* __restrict__ out,
                            int32_t rows,
                            int32_t hc_count,
                            int32_t hidden_size) {
  const int32_t vectors_per_h = hidden_size / kBf16PerVec;
  const int64_t total_vectors =
      static_cast<int64_t>(rows) * hc_count * vectors_per_h;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vectors) {
    return;
  }
  const int32_t vec = static_cast<int32_t>(idx % vectors_per_h);
  const int64_t rh = idx / vectors_per_h;
  const int32_t hc = static_cast<int32_t>(rh % hc_count);
  const int32_t row = static_cast<int32_t>(rh / hc_count);

  float w = 1.0f;
  if (injection != nullptr) {
    const float inj =
        __bfloat162float(injection[static_cast<int64_t>(row) * hc_count + hc]);
    w = 2.0f * sigmoid_f32(inj / static_cast<float>(hc_count));
  }

  const uint4 s_raw = reinterpret_cast<const uint4*>(streams)[idx];
  const uint4 b_raw = reinterpret_cast<const uint4*>(
      block_output)[static_cast<int64_t>(row) * vectors_per_h + vec];
  float sf[8];
  float bf[8];
  unpack_bf16x8(s_raw, sf);
  unpack_bf16x8(b_raw, bf);
  float mf[8];
#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    mf[i] = sf[i] + bf[i] * w;
  }
  reinterpret_cast<uint4*>(out)[idx] = pack_bf16x8(mf);
}

// 5. Fused HC combine + grouped Gemma RMSNorm:
// Computes mixed (stored as BF16) and normed (RMSNorm of bf16(mixed)) in one pass.
// Matches combine() followed by grouped_gemma_rms_norm() bit-for-bit by rounding
// mixed to BF16 before computing variance/norm.
template <bool Fixed, bool OneBarrier = false>
__global__ void __launch_bounds__(kThreads) qwen4_hc_combine_and_norm_kernel(
    const __mt_bfloat16* __restrict__ streams,
    const __mt_bfloat16* __restrict__ block_output,
    const __mt_bfloat16* __restrict__ injection,
    const __mt_bfloat16* __restrict__ norm_weight,
    __mt_bfloat16* __restrict__ mixed_out,
    __mt_bfloat16* __restrict__ normed_out,
    int32_t hc_count,
    int32_t hidden_size,
    float eps) {
  if constexpr (Fixed) {
    hc_count = 4;
    hidden_size = 2048;
  }
  const int32_t block_id = static_cast<int32_t>(blockIdx.x);
  const int32_t row = block_id / hc_count;
  const int32_t hc = block_id % hc_count;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t vectors = hidden_size / kBf16PerVec;

  float w = 1.0f;
  if (injection != nullptr) {
    const float inj =
        __bfloat162float(injection[static_cast<int64_t>(row) * hc_count + hc]);
    w = 2.0f * sigmoid_f32(inj / static_cast<float>(hc_count));
  }

  const int64_t row_hc_base =
      (static_cast<int64_t>(row) * hc_count + hc) * hidden_size;
  const int64_t block_base = static_cast<int64_t>(row) * hidden_size;
  const int64_t weight_base = static_cast<int64_t>(hc) * hidden_size;

  const uint4* s_vec = reinterpret_cast<const uint4*>(streams + row_hc_base);
  const uint4* b_vec = reinterpret_cast<const uint4*>(block_output + block_base);
  const uint4* w_vec = reinterpret_cast<const uint4*>(norm_weight + weight_base);
  uint4* m_vec = reinterpret_cast<uint4*>(mixed_out + row_hc_base);
  uint4* n_vec = reinterpret_cast<uint4*>(normed_out + row_hc_base);

  float local_sq = 0.0f;
  if (vectors == kThreads) {
    float sf[8];
    float bf[8];
    float wf[8];
    unpack_bf16x8(s_vec[tid], sf);
    unpack_bf16x8(b_vec[tid], bf);
    unpack_bf16x8(w_vec[tid], wf);

    float mf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      mf[i] = sf[i] + bf[i] * w;
    }
    const uint4 m_raw = pack_bf16x8(mf);
    m_vec[tid] = m_raw;

    // Round-trip through BF16 to match separate combine -> norm bit-for-bit.
    unpack_bf16x8(m_raw, mf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      local_sq += mf[i] * mf[i];
    }
    __shared__ float warp_sums[kWarps];
    const float sum_sq = OneBarrier ? hc_reduce(local_sq, warp_sums)
                                    : block_reduce_sum(local_sq, warp_sums);
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);

    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = mf[i] * inv_rms * (1.0f + wf[i]);
    }
    n_vec[tid] = pack_bf16x8(yf);
    return;
  }

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float sf[8];
    float bf[8];
    unpack_bf16x8(s_vec[v], sf);
    unpack_bf16x8(b_vec[v], bf);
    float mf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      mf[i] = sf[i] + bf[i] * w;
    }
    const uint4 m_raw = pack_bf16x8(mf);
    m_vec[v] = m_raw;
    unpack_bf16x8(m_raw, mf);
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      local_sq += mf[i] * mf[i];
    }
  }
  __shared__ float warp_sums[kWarps];
  const float sum_sq = block_reduce_sum(local_sq, warp_sums);
  const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);

  for (int32_t v = tid; v < vectors; v += kThreads) {
    float mf[8];
    float wf[8];
    unpack_bf16x8(m_vec[v], mf);
    unpack_bf16x8(w_vec[v], wf);
    float yf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      yf[i] = mf[i] * inv_rms * (1.0f + wf[i]);
    }
    n_vec[v] = pack_bf16x8(yf);
  }
}

}  // namespace

torch::Tensor qwen4_hc_grouped_gemma_rms_norm(const torch::Tensor& streams,
                                              const torch::Tensor& weight,
                                              double eps,
                                              int64_t hc_count) {
  auto flat = streams.reshape({-1, streams.size(-1)}).contiguous();
  auto w = weight.contiguous();
  const int64_t rows = flat.size(0);
  const int64_t hyper = flat.size(1);
  CHECK_EQ(hyper % hc_count, 0);
  const int64_t hidden = hyper / hc_count;
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK_EQ(flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(w.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(flat) && is_16b_aligned(w));

  auto out = torch::empty_like(flat);
  if (rows == 0) {
    return out;
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(flat));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int32_t blocks = static_cast<int32_t>(rows * hc_count);
  qwen4_hc_grouped_gemma_rms_norm_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(flat.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(w.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(hc_count),
      static_cast<int32_t>(hidden),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor qwen4_hc_silu_scale(const torch::Tensor& hidden,
                                  int64_t hc_count) {
  auto flat = hidden.contiguous();
  CHECK_EQ(flat.scalar_type(), torch::kBFloat16);
  const int64_t numel = flat.numel();
  CHECK_EQ(numel % kBf16PerVec, 0);
  CHECK(is_16b_aligned(flat));

  auto out = torch::empty_like(flat);
  if (numel == 0) {
    return out;
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(flat));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t total_vectors = numel / kBf16PerVec;
  const int32_t blocks =
      static_cast<int32_t>((total_vectors + kThreads - 1) / kThreads);
  qwen4_hc_silu_scale_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(flat.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>()),
      total_vectors,
      1.0f / static_cast<float>(hc_count));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


std::pair<torch::Tensor, torch::Tensor> qwen4_hc_split_silu_scale(
    const torch::Tensor& down_inject,
    int64_t lowrank,
    int64_t hc_count) {
  auto flat = down_inject.reshape({-1, down_inject.size(-1)}).contiguous();
  CHECK_EQ(flat.scalar_type(), torch::kBFloat16);
  const int64_t rows = flat.size(0);
  const int64_t in_stride = flat.size(1);
  CHECK_GE(in_stride, lowrank + hc_count);
  CHECK_EQ(lowrank % kBf16PerVec, 0);
  CHECK_EQ(in_stride % kBf16PerVec, 0);
  CHECK(is_16b_aligned(flat));

  auto lowrank_out = torch::empty({rows, lowrank}, flat.options());
  auto injection_out = torch::empty({rows, hc_count}, flat.options());
  if (rows == 0) {
    return {lowrank_out, injection_out};
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(flat));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  qwen4_hc_split_silu_scale_kernel<<<static_cast<int32_t>(rows),
                                     kThreads,
                                     0,
                                     stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(flat.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(lowrank_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(injection_out.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(in_stride),
      static_cast<int32_t>(lowrank),
      static_cast<int32_t>(hc_count),
      1.0f / static_cast<float>(hc_count));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {lowrank_out, injection_out};
}

torch::Tensor qwen4_hc_gate_mix(const torch::Tensor& normed,
                                const torch::Tensor& gate,
                                int64_t hc_count) {
  auto n_flat = normed.reshape({-1, normed.size(-1)}).contiguous();
  auto g_flat = gate.reshape({-1, gate.size(-1)}).contiguous();
  const int64_t rows = n_flat.size(0);
  const int64_t hyper = n_flat.size(1);
  CHECK_EQ(hyper % hc_count, 0);
  const int64_t hidden = hyper / hc_count;
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK_EQ(n_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(g_flat.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(n_flat) && is_16b_aligned(g_flat));

  auto out = torch::empty({rows, hidden}, n_flat.options());
  if (rows == 0) {
    return out;
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(n_flat));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t total_vectors = rows * (hidden / kBf16PerVec);
  const int32_t blocks =
      static_cast<int32_t>((total_vectors + kThreads - 1) / kThreads);
  if (use_fixed_prefill_hc(rows, hc_count, hidden)) {
    qwen4_hc_gate_mix_kernel<true><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(n_flat.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(g_flat.data_ptr<at::BFloat16>()),
        reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>()),
        static_cast<int32_t>(rows),
        4,
        2048);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }
  qwen4_hc_gate_mix_kernel<false><<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(n_flat.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(g_flat.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(hc_count),
      static_cast<int32_t>(hidden));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor qwen4_hc_combine(const torch::Tensor& streams,
                               const torch::Tensor& block_output,
                               const torch::Tensor& injection,
                               int64_t hc_count) {
  auto s_flat = streams.reshape({-1, streams.size(-1)}).contiguous();
  auto b_flat = block_output.reshape({-1, block_output.size(-1)}).contiguous();
  const int64_t rows = s_flat.size(0);
  const int64_t hyper = s_flat.size(1);
  const int64_t hidden = b_flat.size(1);
  CHECK_EQ(hyper, hc_count * hidden);
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK_EQ(s_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(b_flat.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(s_flat) && is_16b_aligned(b_flat));

  torch::Tensor inj_flat;
  const __mt_bfloat16* inj_ptr = nullptr;
  if (injection.defined()) {
    inj_flat = injection.reshape({-1, hc_count}).contiguous();
    CHECK_EQ(inj_flat.scalar_type(), torch::kBFloat16);
    inj_ptr = reinterpret_cast<const __mt_bfloat16*>(
        inj_flat.data_ptr<at::BFloat16>());
  }

  auto out = torch::empty_like(s_flat);
  if (rows == 0) {
    return out;
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(s_flat));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int64_t total_vectors = rows * hc_count * (hidden / kBf16PerVec);
  const int32_t blocks =
      static_cast<int32_t>((total_vectors + kThreads - 1) / kThreads);
  qwen4_hc_combine_kernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(s_flat.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(b_flat.data_ptr<at::BFloat16>()),
      inj_ptr,
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(hc_count),
      static_cast<int32_t>(hidden));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::pair<torch::Tensor, torch::Tensor> qwen4_hc_combine_and_norm(
    const torch::Tensor& streams,
    const torch::Tensor& block_output,
    const torch::Tensor& injection,
    const torch::Tensor& norm_weight,
    double eps,
    int64_t hc_count) {
  auto s_flat = streams.reshape({-1, streams.size(-1)}).contiguous();
  auto b_flat = block_output.reshape({-1, block_output.size(-1)}).contiguous();
  auto w = norm_weight.contiguous();
  const int64_t rows = s_flat.size(0);
  const int64_t hyper = s_flat.size(1);
  const int64_t hidden = b_flat.size(1);
  CHECK_EQ(hyper, hc_count * hidden);
  CHECK_EQ(hidden % kBf16PerVec, 0);
  CHECK_EQ(s_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(b_flat.scalar_type(), torch::kBFloat16);
  CHECK_EQ(w.scalar_type(), torch::kBFloat16);
  CHECK(is_16b_aligned(s_flat) && is_16b_aligned(b_flat) && is_16b_aligned(w));

  torch::Tensor inj_flat;
  const __mt_bfloat16* inj_ptr = nullptr;
  if (injection.defined()) {
    inj_flat = injection.reshape({-1, hc_count}).contiguous();
    CHECK_EQ(inj_flat.scalar_type(), torch::kBFloat16);
    inj_ptr = reinterpret_cast<const __mt_bfloat16*>(
        inj_flat.data_ptr<at::BFloat16>());
  }

  auto mixed_out = torch::empty_like(s_flat);
  auto normed_out = torch::empty_like(s_flat);
  if (rows == 0) {
    return {mixed_out, normed_out};
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(s_flat));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int32_t blocks = static_cast<int32_t>(rows * hc_count);
  if (use_fixed_prefill_hc(rows, hc_count, hidden) && rows <= 4096 &&
      use_hc_single_barrier()) {
    qwen4_hc_combine_and_norm_kernel<true, true>
        <<<blocks, kThreads, 0, stream>>>(
            static_cast<const __mt_bfloat16*>(s_flat.data_ptr()),
            static_cast<const __mt_bfloat16*>(b_flat.data_ptr()),
            inj_ptr,
            static_cast<const __mt_bfloat16*>(w.data_ptr()),
            static_cast<__mt_bfloat16*>(mixed_out.data_ptr()),
            static_cast<__mt_bfloat16*>(normed_out.data_ptr()),
            4,
            2048,
            static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {mixed_out, normed_out};
  }
  if (use_fixed_prefill_hc(rows, hc_count, hidden)) {
    qwen4_hc_combine_and_norm_kernel<true><<<blocks, kThreads, 0, stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(s_flat.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __mt_bfloat16*>(b_flat.data_ptr<at::BFloat16>()),
        inj_ptr,
        reinterpret_cast<const __mt_bfloat16*>(w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__mt_bfloat16*>(mixed_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__mt_bfloat16*>(normed_out.data_ptr<at::BFloat16>()),
        4,
        2048,
        static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {mixed_out, normed_out};
  }
  qwen4_hc_combine_and_norm_kernel<false><<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(s_flat.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(b_flat.data_ptr<at::BFloat16>()),
      inj_ptr,
      reinterpret_cast<const __mt_bfloat16*>(w.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(mixed_out.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(normed_out.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(hc_count),
      static_cast<int32_t>(hidden),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {mixed_out, normed_out};
}


// 6. Fused HC up_proj + sigmoid + gate_mix for small decode/verify rows (M<=8):
// Computes:
//   gate[r, hc, h] = dot(lowrank[r, 0..K-1], up_weight[hc*H + h, 0..K-1])
//   out[r, h]      = bf16(mean_{hc=0..HC-1}(fp32(normed[r, hc, h]) * sigmoid(bf16_rt(gate[r, hc, h]))))
// Eliminates the [M, 8192] cuBLAS up_proj GEMM + [M, 8192] global write/read + gate_mix kernel!
// Each block has 256 threads = 8 warps. Each warp computes 1 hidden index h across all 4 hc streams.
// With K=256 (32 uint4 vectors), each of the 32 lanes loads 1 uint4 (8 BF16) of lowrank[r] and up_weight[col].
template <int32_t kRows>
__global__ void __launch_bounds__(256)
    qwen4_hc_up_gate_mix_k256_kernel(
        const __mt_bfloat16* __restrict__ lowrank,    // [M, 256]
        const __mt_bfloat16* __restrict__ up_weight,  // [HC*H, 256]
        const __mt_bfloat16* __restrict__ normed,     // [M, HC*H]
        __mt_bfloat16* __restrict__ out,              // [M, H]
        int32_t total_rows,
        int32_t hc_count,
        int32_t hidden_size) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  const int32_t h = static_cast<int32_t>(blockIdx.x) * 8 + warp;
  const int32_t row_base = static_cast<int32_t>(blockIdx.y) * kRows;
  if (h >= hidden_size || row_base >= total_rows) {
    return;
  }

  float lr[kRows][8];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    const int32_t gr = row_base + r;
    if (gr < total_rows) {
      const uint4 raw = reinterpret_cast<const uint4*>(
          lowrank + static_cast<int64_t>(gr) * 256)[lane];
      unpack_bf16x8(raw, lr[r]);
    } else {
#pragma unroll
      for (int32_t e = 0; e < 8; ++e) lr[r][e] = 0.0f;
    }
  }

  float mix_acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    mix_acc[r] = 0.0f;
  }

  const int32_t hyper = hc_count * hidden_size;
  for (int32_t hc = 0; hc < hc_count; ++hc) {
    const int64_t col = static_cast<int64_t>(hc) * hidden_size + h;
    const uint4 w_raw = reinterpret_cast<const uint4*>(
        up_weight + col * 256)[lane];
    float wf[8];
    unpack_bf16x8(w_raw, wf);

#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      const int32_t gr = row_base + r;
      float dot = 0.0f;
#pragma unroll
      for (int32_t e = 0; e < 8; ++e) {
        dot += lr[r][e] * wf[e];
      }
#pragma unroll
      for (int32_t offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_xor_sync(0xffffffff, dot, offset, 32);
      }
      if (lane == 0 && gr < total_rows) {
        const float gate_bf16 = __bfloat162float(__float2bfloat16_rn(dot));
        const float n_val =
            __bfloat162float(normed[static_cast<int64_t>(gr) * hyper + col]);
        mix_acc[r] += n_val * sigmoid_f32(gate_bf16);
      }
    }
  }

  if (lane == 0) {
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      const int32_t gr = row_base + r;
      if (gr < total_rows) {
        out[static_cast<int64_t>(gr) * hidden_size + h] =
            __float2bfloat16_rn(mix_acc[r] * inv_hc);
      }
    }
  }
}

bool qwen4_hc_up_gate_mix_supported(const torch::Tensor& lowrank,
                                    const torch::Tensor& up_weight,
                                    const torch::Tensor& normed,
                                    int64_t hc_count) {
  if (lowrank.dim() != 2 || up_weight.dim() != 2 || normed.dim() != 2) {
    return false;
  }
  if (lowrank.scalar_type() != torch::kBFloat16 ||
      up_weight.scalar_type() != torch::kBFloat16 ||
      normed.scalar_type() != torch::kBFloat16) {
    return false;
  }
  const int64_t rows = lowrank.size(0);
  const int64_t k = lowrank.size(1);
  const int64_t hyper = up_weight.size(0);
  static const int64_t kMaxHcUpRows = []() { const char* e = std::getenv("XLLM_QWEN4_HC_FUSED_MAX_ROWS"); return e ? std::atoll(e) : int64_t{32}; }();
  return rows >= 1 && rows <= kMaxHcUpRows && k == 256 && up_weight.size(1) == 256 &&
         normed.size(0) == rows && normed.size(1) == hyper &&
         hyper % hc_count == 0 && lowrank.is_contiguous() &&
         up_weight.is_contiguous() && normed.is_contiguous() &&
         is_16b_aligned(lowrank) && is_16b_aligned(up_weight);
}

torch::Tensor qwen4_hc_up_gate_mix(const torch::Tensor& lowrank,
                                   const torch::Tensor& up_weight,
                                   const torch::Tensor& normed,
                                   int64_t hc_count) {
  const int64_t rows = lowrank.size(0);
  const int64_t hidden = up_weight.size(0) / hc_count;
  auto out = torch::empty({rows, hidden}, lowrank.options());
  const at::cuda::OptionalCUDAGuard device_guard(device_of(lowrank));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int32_t blocks = static_cast<int32_t>((hidden + 7) / 8);
  const auto* lr_ptr =
      reinterpret_cast<const __mt_bfloat16*>(lowrank.data_ptr<at::BFloat16>());
  const auto* w_ptr = reinterpret_cast<const __mt_bfloat16*>(
      up_weight.data_ptr<at::BFloat16>());
  const auto* n_ptr =
      reinterpret_cast<const __mt_bfloat16*>(normed.data_ptr<at::BFloat16>());
  auto* o_ptr =
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>());
  const int32_t hc = static_cast<int32_t>(hc_count);
  const int32_t h = static_cast<int32_t>(hidden);
  const int64_t hyper = hc_count * hidden;
  const int32_t total_rows_i = static_cast<int32_t>(rows);
  if (rows <= 8) {
    const dim3 grid(blocks, 1, 1);
    switch (rows) {
      case 1: qwen4_hc_up_gate_mix_k256_kernel<1><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h); break;
      case 2: qwen4_hc_up_gate_mix_k256_kernel<2><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h); break;
      case 3: qwen4_hc_up_gate_mix_k256_kernel<3><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h); break;
      case 4: qwen4_hc_up_gate_mix_k256_kernel<4><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h); break;
      case 5: qwen4_hc_up_gate_mix_k256_kernel<5><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h); break;
      case 6: qwen4_hc_up_gate_mix_k256_kernel<6><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h); break;
      case 7: qwen4_hc_up_gate_mix_k256_kernel<7><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h); break;
      case 8: qwen4_hc_up_gate_mix_k256_kernel<8><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h); break;
    }
  } else {
    const dim3 grid(blocks, static_cast<unsigned>((rows + 7) / 8), 1);
    qwen4_hc_up_gate_mix_k256_kernel<8><<<grid, 256, 0, stream>>>(lr_ptr, w_ptr, n_ptr, o_ptr, total_rows_i, hc, h);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// 7. Fused HC down_proj + silu_scale (+ optional inject_proj) for small M<=8:
// Replaces:
//   down      = skinny_bf16_gemm(normed, down_weight)       [M, lowrank]
//   lowrank   = qwen4_hc_silu_scale(down, hc_count)         [M, lowrank]
//   injection = skinny_bf16_gemm(normed, inject_weight)     [M, hc_count]
// with ONE kernel launch that reads `normed` once per block and produces both
// `lowrank` (with BF16 round-trip before silu to match bit-for-bit) and `injection`.
template <int32_t kRows>
__global__ void __launch_bounds__(skinny::kThreads)
    qwen4_hc_down_silu_inject_kernel(
        const __mt_bfloat16* __restrict__ normed,         // [M, K]
        const __mt_bfloat16* __restrict__ down_weight,    // [lowrank, K]
        const __mt_bfloat16* __restrict__ inject_weight,  // [hc_count, K] or nullptr
        __mt_bfloat16* __restrict__ lowrank_out,          // [M, lowrank]
        __mt_bfloat16* __restrict__ inject_out,           // [M, hc_count] or nullptr
        int32_t total_rows,
        int32_t lowrank_cols,
        int32_t inject_cols,
        int32_t k,
        float inv_hc) {
  __shared__ float warp_partials[skinny::kWarps][kRows];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / skinny::kWarpThreads;
  const int32_t lane = tid % skinny::kWarpThreads;
  const int32_t col = static_cast<int32_t>(blockIdx.x);
  const int32_t row_base = static_cast<int32_t>(blockIdx.y) * kRows;
  const int32_t total_cols = lowrank_cols + inject_cols;
  if (col >= total_cols || row_base >= total_rows) {
    return;
  }

  const int32_t vectors = k / skinny::kBf16PerVector;
  const __mt_bfloat16* w_row =
      col < lowrank_cols
          ? (down_weight + static_cast<int64_t>(col) * k)
          : (inject_weight + static_cast<int64_t>(col - lowrank_cols) * k);

  float acc[kRows];
#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    acc[r] = 0.0f;
  }

  for (int32_t v = tid; v < vectors; v += skinny::kThreads) {
    const int64_t offset = static_cast<int64_t>(v) * skinny::kBf16PerVector;
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_row + offset));
    float weight_f[skinny::kBf16PerVector];
    skinny::unpack_bf16x8(wv, weight_f);
#pragma unroll
    for (int32_t r = 0; r < kRows; ++r) {
      const int32_t gr = row_base + r;
      if (gr < total_rows) {
        const uint4 iv = __ldg(reinterpret_cast<const uint4*>(
            normed + static_cast<int64_t>(gr) * k + offset));
        float input_f[skinny::kBf16PerVector];
        skinny::unpack_bf16x8(iv, input_f);
#pragma unroll
        for (int32_t e = 0; e < skinny::kBf16PerVector; ++e) {
          acc[r] += weight_f[e] * input_f[e];
        }
      }
    }
  }

#pragma unroll
  for (int32_t r = 0; r < kRows; ++r) {
    float val = acc[r];
#pragma unroll
    for (int32_t offset = skinny::kWarpThreads / 2; offset > 0; offset >>= 1) {
      val += __shfl_xor_sync(0xffffffff, val, offset, skinny::kWarpThreads);
    }
    if (lane == 0) {
      warp_partials[warp][r] = val;
    }
  }
  __syncthreads();

  if (tid < kRows) {
    const int32_t gr = row_base + tid;
    if (gr < total_rows) {
      float sum = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < skinny::kWarps; ++w) {
        sum += warp_partials[w][tid];
      }
      if (col < lowrank_cols) {
        const float down_bf16 = __bfloat162float(__float2bfloat16_rn(sum));
        // Match the unfused HC path: the sigmoid also sees the scaled input.
        const float scaled = down_bf16 * inv_hc;
        const float silu_scaled = scaled * sigmoid_f32(scaled);
        lowrank_out[static_cast<int64_t>(gr) * lowrank_cols + col] =
            __float2bfloat16_rn(silu_scaled);
      } else if (inject_out != nullptr) {
        inject_out[static_cast<int64_t>(gr) * inject_cols +
                   (col - lowrank_cols)] = __float2bfloat16_rn(sum);
      }
    }
  }
}

bool qwen4_hc_down_silu_inject_supported(const torch::Tensor& normed,
                                         const torch::Tensor& down_weight,
                                         const torch::Tensor& inject_weight) {
  if (normed.dim() != 2 || down_weight.dim() != 2) {
    return false;
  }
  if (normed.scalar_type() != torch::kBFloat16 ||
      down_weight.scalar_type() != torch::kBFloat16) {
    return false;
  }
  const int64_t rows = normed.size(0);
  const int64_t k = normed.size(1);
  static const int64_t kMaxHcDownRows = []() { const char* e = std::getenv("XLLM_QWEN4_HC_FUSED_MAX_ROWS"); return e ? std::atoll(e) : int64_t{32}; }();
  if (rows < 1 || rows > kMaxHcDownRows || down_weight.size(1) != k ||
      k % skinny::kBf16PerVector != 0 ||
      k / skinny::kBf16PerVector >
          skinny::kThreads * skinny::kMaxVectorsPerThread) {
    return false;
  }
  if (!normed.is_contiguous() || !down_weight.is_contiguous() ||
      !is_16b_aligned(normed) || !is_16b_aligned(down_weight)) {
    return false;
  }
  if (inject_weight.defined()) {
    if (inject_weight.dim() != 2 ||
        inject_weight.scalar_type() != torch::kBFloat16 ||
        inject_weight.size(1) != k || !inject_weight.is_contiguous() ||
        !is_16b_aligned(inject_weight)) {
      return false;
    }
  }
  return true;
}

std::pair<torch::Tensor, torch::Tensor> qwen4_hc_down_silu_inject(
    const torch::Tensor& normed,
    const torch::Tensor& down_weight,
    const torch::Tensor& inject_weight,
    int64_t hc_count) {
  const int64_t rows = normed.size(0);
  const int64_t k = normed.size(1);
  const int64_t lowrank_cols = down_weight.size(0);
  const bool has_inject = inject_weight.defined();
  const int64_t inject_cols = has_inject ? inject_weight.size(0) : 0;

  auto lowrank_out = torch::empty({rows, lowrank_cols}, normed.options());
  torch::Tensor inject_out;
  if (has_inject) {
    inject_out = torch::empty({rows, inject_cols}, normed.options());
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(normed));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int32_t total_cols = static_cast<int32_t>(lowrank_cols + inject_cols);
  const int32_t blocks = total_cols;
  const auto* n_ptr =
      reinterpret_cast<const __mt_bfloat16*>(normed.data_ptr<at::BFloat16>());
  const auto* d_ptr = reinterpret_cast<const __mt_bfloat16*>(
      down_weight.data_ptr<at::BFloat16>());
  const auto* i_ptr = has_inject
                          ? reinterpret_cast<const __mt_bfloat16*>(
                                inject_weight.data_ptr<at::BFloat16>())
                          : nullptr;
  auto* lo_ptr = reinterpret_cast<__mt_bfloat16*>(
      lowrank_out.data_ptr<at::BFloat16>());
  auto* io_ptr = has_inject ? reinterpret_cast<__mt_bfloat16*>(
                                  inject_out.data_ptr<at::BFloat16>())
                            : nullptr;
  const float inv_hc = 1.0f / static_cast<float>(hc_count);
  const int32_t lr_c = static_cast<int32_t>(lowrank_cols);
  const int32_t inj_c = static_cast<int32_t>(inject_cols);
  const int32_t k_i = static_cast<int32_t>(k);

  const int32_t total_rows_i = static_cast<int32_t>(rows);
  if (rows <= 8) {
    const dim3 grid(blocks, 1, 1);
    switch (rows) {
      case 1: qwen4_hc_down_silu_inject_kernel<1><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc); break;
      case 2: qwen4_hc_down_silu_inject_kernel<2><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc); break;
      case 3: qwen4_hc_down_silu_inject_kernel<3><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc); break;
      case 4: qwen4_hc_down_silu_inject_kernel<4><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc); break;
      case 5: qwen4_hc_down_silu_inject_kernel<5><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc); break;
      case 6: qwen4_hc_down_silu_inject_kernel<6><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc); break;
      case 7: qwen4_hc_down_silu_inject_kernel<7><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc); break;
      case 8: qwen4_hc_down_silu_inject_kernel<8><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc); break;
    }
  } else {
    const dim3 grid(blocks, static_cast<unsigned>((rows + 7) / 8), 1);
    qwen4_hc_down_silu_inject_kernel<8><<<grid, skinny::kThreads, 0, stream>>>(n_ptr, d_ptr, i_ptr, lo_ptr, io_ptr, total_rows_i, lr_c, inj_c, k_i, inv_hc);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {lowrank_out, inject_out};
}


__global__ void __launch_bounds__(256)
    qwen4_ple_gate_and_conv_norm_kernel(
        const __mt_bfloat16* __restrict__ key,
        const __mt_bfloat16* __restrict__ value,
        const __mt_bfloat16* __restrict__ streams,
        const __mt_bfloat16* __restrict__ norm_key,
        const __mt_bfloat16* __restrict__ norm_query,
        const __mt_bfloat16* __restrict__ norm_conv,
        __mt_bfloat16* __restrict__ gated_out,
        __mt_bfloat16* __restrict__ conv_in_out,
        int32_t hc_count,
        int32_t hidden_size,
        float eps) {
  __shared__ float smem[8];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / 32;
  const int32_t lane = tid % 32;
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t hc = static_cast<int32_t>(blockIdx.y);
  const int64_t base_hc = (static_cast<int64_t>(t) * hc_count + hc) * hidden_size;
  const int64_t w_base = static_cast<int64_t>(hc) * hidden_size;
  const int64_t v_base = static_cast<int64_t>(t) * hidden_size;

  auto block_reduce_sum = [&](float v) -> float {
#pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffff, v, off, 32);
    }
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = 0.0f;
    if (tid == 0) {
#pragma unroll
      for (int32_t w = 0; w < 8; ++w) tot += smem[w];
      smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
  };

  float k_sq = 0.0f;
  float q_sq = 0.0f;
  for (int32_t i = tid; i < hidden_size; i += 256) {
    const float kv = __bfloat162float(key[base_hc + i]);
    const float qv = __bfloat162float(streams[base_hc + i]);
    k_sq += kv * kv;
    q_sq += qv * qv;
  }
  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const float k_rstd = rsqrtf(block_reduce_sum(k_sq) * inv_h + eps);
  const float q_rstd = rsqrtf(block_reduce_sum(q_sq) * inv_h + eps);

  float dot_sum = 0.0f;
  for (int32_t i = tid; i < hidden_size; i += 256) {
    const float kv = __bfloat162float(key[base_hc + i]) * k_rstd *
                     (1.0f + __bfloat162float(norm_key[w_base + i]));
    const float qv = __bfloat162float(streams[base_hc + i]) * q_rstd *
                     (1.0f + __bfloat162float(norm_query[w_base + i]));
    dot_sum += kv * qv;
  }
  const float dot = block_reduce_sum(dot_sum) * rsqrtf(static_cast<float>(hidden_size));
  const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
  const float mag = sqrtf(fabsf(dot) + eps);
  const float gate_val = __bfloat162float(__float2bfloat16_rn(sigmoid_f32(sgn * mag)));

  float g_sq = 0.0f;
  for (int32_t i = tid; i < hidden_size; i += 256) {
    const __mt_bfloat16 g_bf =
        __float2bfloat16_rn(gate_val * __bfloat162float(value[v_base + i]));
    gated_out[base_hc + i] = g_bf;
    const float gf = __bfloat162float(g_bf);
    g_sq += gf * gf;
  }
  const float g_rstd = rsqrtf(block_reduce_sum(g_sq) * inv_h + eps);

  for (int32_t i = tid; i < hidden_size; i += 256) {
    const float gf = __bfloat162float(gated_out[base_hc + i]);
    const float cn = gf * g_rstd * (1.0f + __bfloat162float(norm_conv[w_base + i]));
    conv_in_out[base_hc + i] = __float2bfloat16_rn(cn);
  }
}

__global__ void __launch_bounds__(256)
    qwen4_ple_short_conv_silu_add_kernel(
        const __mt_bfloat16* __restrict__ conv_input,
        const __mt_bfloat16* __restrict__ gated,
        const __mt_bfloat16* __restrict__ streams,
        const __mt_bfloat16* __restrict__ history_3d,
        const __mt_bfloat16* __restrict__ conv_weight,
        __mt_bfloat16* __restrict__ out,
        int32_t num_seqs,
        int32_t tokens_per_seq,
        int32_t channels,
        int32_t state_len,
        int32_t conv_kernel,
        int32_t dilation) {
  const int32_t c = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t total_rows = num_seqs * tokens_per_seq;
  if (c >= channels || row >= total_rows) {
    return;
  }
  const int32_t s = row / tokens_per_seq;
  const int32_t t = row % tokens_per_seq;
  const int32_t padded_pos = state_len + t;
  const __mt_bfloat16* w_ptr = conv_weight + static_cast<int64_t>(c) * conv_kernel;

  float acc = 0.0f;
  for (int32_t k = 0; k < conv_kernel; ++k) {
    const int32_t src_pos = padded_pos - (conv_kernel - 1 - k) * dilation;
    float x_val = 0.0f;
    if (src_pos < state_len) {
      x_val = __bfloat162float(
          history_3d[(static_cast<int64_t>(s) * state_len + src_pos) * channels + c]);
    } else {
      const int32_t cur_t = src_pos - state_len;
      x_val = __bfloat162float(
          conv_input[(static_cast<int64_t>(s) * tokens_per_seq + cur_t) * channels + c]);
    }
    acc += x_val * __bfloat162float(w_ptr[k]);
  }
  const float conv_bf = __bfloat162float(__float2bfloat16_rn(acc));
  const __mt_bfloat16 act_bf = __float2bfloat16_rn(conv_bf * sigmoid_f32(conv_bf));
  const int64_t idx = static_cast<int64_t>(row) * channels + c;
  const __mt_bfloat16 sum_bf = __float2bfloat16_rn(
      __bfloat162float(gated[idx]) + __bfloat162float(act_bf));
  out[idx] = __float2bfloat16_rn(
      __bfloat162float(sum_bf) + __bfloat162float(streams[idx]));
}

std::pair<torch::Tensor, torch::Tensor> qwen4_ple_gate_and_conv_norm(
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& streams,
    const torch::Tensor& norm_key,
    const torch::Tensor& norm_query,
    const torch::Tensor& norm_conv,
    int64_t hc_count,
    double eps) {
  const int64_t tokens = streams.size(0);
  const int64_t hidden_size = value.size(-1);
  auto key_c = key.contiguous();
  auto val_c = value.contiguous();
  auto str_c = streams.contiguous();
  auto nk_c = norm_key.contiguous();
  auto nq_c = norm_query.contiguous();
  auto nc_c = norm_conv.contiguous();
  auto gated = torch::empty_like(str_c);
  auto conv_in = torch::empty_like(str_c);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(str_c));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(hc_count), 1);
  qwen4_ple_gate_and_conv_norm_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(key_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(val_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(str_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(nk_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(nq_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(nc_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(gated.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(conv_in.data_ptr<at::BFloat16>()),
      static_cast<int32_t>(hc_count),
      static_cast<int32_t>(hidden_size),
      static_cast<float>(eps));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {gated, conv_in};
}

torch::Tensor qwen4_ple_short_conv_silu_add(
    const torch::Tensor& conv_input,
    const torch::Tensor& gated,
    const torch::Tensor& streams,
    const torch::Tensor& history_3d,
    const torch::Tensor& conv_weight,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t conv_kernel,
    int32_t dilation) {
  const int64_t channels = conv_input.size(-1);
  const int32_t state_len = static_cast<int32_t>(history_3d.size(1));
  auto ci_c = conv_input.contiguous();
  auto g_c = gated.contiguous();
  auto s_c = streams.contiguous();
  auto h_c = history_3d.to(ci_c.scalar_type()).contiguous();
  auto w_c = conv_weight.contiguous();
  auto out = torch::empty_like(ci_c);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(ci_c));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>((channels + 255) / 256),
                  static_cast<unsigned>(num_seqs * tokens_per_seq),
                  1);
  qwen4_ple_short_conv_silu_add_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __mt_bfloat16*>(ci_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(g_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(s_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(h_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __mt_bfloat16*>(w_c.data_ptr<at::BFloat16>()),
      reinterpret_cast<__mt_bfloat16*>(out.data_ptr<at::BFloat16>()),
      num_seqs,
      tokens_per_seq,
      static_cast<int32_t>(channels),
      state_len,
      conv_kernel,
      dilation);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace xllm::kernel::musa
