/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/torch.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/kernel_common.cuh"
#include "core/kernels/musa/deepseek_v41/kernels.h"
#include "core/kernels/musa/musa_aot_config.h"
#include "core/kernels/musa/musa_fp8_quant_utils.cuh"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

using namespace v13_detail;

namespace {

__device__ __forceinline__ uint16_t w5p_f32_to_bf16_raw(float f) {
  __mt_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t raw;
  memcpy(&raw, &b, 2);
  return raw;
}

template <int M_SPEC,
          int N_PER_WARP,
          int W_PER_GRP,
          int GRPS_PER_CTA,
          bool OutBF16>
__global__ void __launch_bounds__(W_PER_GRP* GRPS_PER_CTA * 32)
    w5p_bf16_gemv_f32_kernel(const uint16_t* __restrict__ X,
                             const uint16_t* __restrict__ W,
                             void* __restrict__ Y_void,
                             int M_rt,
                             int N,
                             int K) {
  constexpr int kCapM = (M_SPEC > 0) ? M_SPEC : 6;
  const int m0 = static_cast<int>(blockIdx.y) * kCapM;
  if (m0 >= M_rt) return;
  X += static_cast<int64_t>(m0) * K;
  if constexpr (OutBF16) {
    Y_void = reinterpret_cast<uint16_t*>(Y_void) + static_cast<int64_t>(m0) * N;
  } else {
    Y_void = reinterpret_cast<float*>(Y_void) + static_cast<int64_t>(m0) * N;
  }
  const int M_rem = M_rt - m0;
  const int M_eff = (M_SPEC > 0) ? M_SPEC : min(kCapM, M_rem);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int grp = warp / W_PER_GRP;
  const int w_in_grp = warp % W_PER_GRP;
  const int n0 = (blockIdx.x * GRPS_PER_CTA + grp) * N_PER_WARP;
  const int vec_k = K >> 3;

  float acc[N_PER_WARP][kCapM];
#pragma unroll
  for (int r = 0; r < N_PER_WARP; ++r)
#pragma unroll
    for (int m = 0; m < kCapM; ++m) acc[r][m] = 0.0f;

  const uint4* xp = reinterpret_cast<const uint4*>(X);
  const int tid_k = w_in_grp * 32 + lane;
  const int stride_k = W_PER_GRP * 32;

  for (int c = tid_k; c < vec_k; c += stride_k) {
    float xf[kCapM][8];
#pragma unroll
    for (int m = 0; m < kCapM; ++m) {
      if (M_SPEC > 0 || m < M_eff) {
        const uint4 xv = __ldg(xp + m * vec_k + c);
        xf[m][0] = __uint_as_float((xv.x & 0xffffu) << 16);
        xf[m][1] = __uint_as_float(xv.x & 0xffff0000u);
        xf[m][2] = __uint_as_float((xv.y & 0xffffu) << 16);
        xf[m][3] = __uint_as_float(xv.y & 0xffff0000u);
        xf[m][4] = __uint_as_float((xv.z & 0xffffu) << 16);
        xf[m][5] = __uint_as_float(xv.z & 0xffff0000u);
        xf[m][6] = __uint_as_float((xv.w & 0xffffu) << 16);
        xf[m][7] = __uint_as_float(xv.w & 0xffff0000u);
      }
    }
#pragma unroll
    for (int r = 0; r < N_PER_WARP; ++r) {
      const int n = n0 + r;
      if (n < N) {
        const uint4 wv =
            reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K)[c];
        const float w0 = __uint_as_float((wv.x & 0xffffu) << 16);
        const float w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float((wv.y & 0xffffu) << 16);
        const float w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4 = __uint_as_float((wv.z & 0xffffu) << 16);
        const float w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float((wv.w & 0xffffu) << 16);
        const float w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          if (M_SPEC > 0 || m < M_eff) {
            float a = acc[r][m];
            a = fmaf(xf[m][0], w0, a);
            a = fmaf(xf[m][1], w1, a);
            a = fmaf(xf[m][2], w2, a);
            a = fmaf(xf[m][3], w3, a);
            a = fmaf(xf[m][4], w4, a);
            a = fmaf(xf[m][5], w5, a);
            a = fmaf(xf[m][6], w6, a);
            a = fmaf(xf[m][7], w7, a);
            acc[r][m] = a;
          }
        }
      }
    }
  }

  auto store_val = [&](int m, int n, float val) {
    if constexpr (OutBF16) {
      reinterpret_cast<uint16_t*>(Y_void)[m * N + n] = w5p_f32_to_bf16_raw(val);
    } else {
      reinterpret_cast<float*>(Y_void)[m * N + n] = val;
    }
  };

  if constexpr (W_PER_GRP == 1) {
#pragma unroll
    for (int r = 0; r < N_PER_WARP; ++r) {
      const int n = n0 + r;
      if (n < N) {
#pragma unroll
        for (int m = 0; m < kCapM; ++m) {
          if (M_SPEC > 0 || m < M_eff) {
            float v = acc[r][m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
              v += __shfl_xor_sync(0xffffffffu, v, off, 32);
            }
            if (lane == 0) store_val(m, n, v);
          }
        }
      }
    }
  } else {
    __shared__ float sm[GRPS_PER_CTA][W_PER_GRP][N_PER_WARP][kCapM];
#pragma unroll
    for (int r = 0; r < N_PER_WARP; ++r) {
#pragma unroll
      for (int m = 0; m < kCapM; ++m) {
        if (M_SPEC > 0 || m < M_eff) {
          float v = acc[r][m];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off, 32);
          }
          if (lane == 0) sm[grp][w_in_grp][r][m] = v;
        }
      }
    }
    __syncthreads();
    if (w_in_grp == 0 && lane < N_PER_WARP * kCapM) {
      const int r = lane / kCapM;
      const int m = lane - r * kCapM;
      const int n = n0 + r;
      if (n < N && (M_SPEC > 0 || m < M_eff)) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < W_PER_GRP; ++w) sum += sm[grp][w][r][m];
        store_val(m, n, sum);
      }
    }
  }
}

template <bool OutBF16>
void launch_w5p_bf16_gemv_dispatch(const uint16_t* X,
                                   const uint16_t* W,
                                   void* Y,
                                   int M,
                                   int N,
                                   int K,
                                   musaStream_t stream) {
  auto launch_m = [&](auto m_tag) {
    constexpr int kM = decltype(m_tag)::value;
    constexpr int kTile = (kM > 0) ? kM : 6;
    const uint32_t gy = static_cast<uint32_t>((M + kTile - 1) / kTile);
    if (N <= 512 && K >= 1024) {
      // gate [384, 5120] -> 12.1us (M=6), ~22us (M=24), exact FP32!
      w5p_bf16_gemv_f32_kernel<kM, 1, 8, 1, OutBF16>
          <<<dim3(static_cast<uint32_t>(N), gy, 1), 256, 0, stream>>>(
              X, W, Y, M, N, K);
    } else if (N <= 1024 && K >= 2048) {
      w5p_bf16_gemv_f32_kernel<kM, 2, 4, 1, OutBF16>
          <<<dim3(static_cast<uint32_t>((N + 1) / 2), gy, 1), 128, 0, stream>>>(
              X, W, Y, M, N, K);
    } else if (K <= 1024) {
      w5p_bf16_gemv_f32_kernel<kM, 4, 1, 2, OutBF16>
          <<<dim3(static_cast<uint32_t>((N + 7) / 8), gy, 1), 64, 0, stream>>>(
              X, W, Y, M, N, K);
    } else if (K <= 2048) {
      w5p_bf16_gemv_f32_kernel<kM, 2, 1, 4, OutBF16>
          <<<dim3(static_cast<uint32_t>((N + 7) / 8), gy, 1), 128, 0, stream>>>(
              X, W, Y, M, N, K);
    } else {
      w5p_bf16_gemv_f32_kernel<kM, 2, 2, 2, OutBF16>
          <<<dim3(static_cast<uint32_t>((N + 3) / 4), gy, 1), 128, 0, stream>>>(
              X, W, Y, M, N, K);
    }
  };
  if (M % 6 == 0)
    launch_m(std::integral_constant<int, 6>{});
  else if (M % 5 == 0)
    launch_m(std::integral_constant<int, 5>{});
  else if (M == 1)
    launch_m(std::integral_constant<int, 1>{});
  else
    launch_m(std::integral_constant<int, -6>{});
}

template <int Warps, int TileM = 8>
__global__ void __launch_bounds__(Warps * 32)
    w5u_wmma_bf16_direct_kernel(const __mt_bfloat16* __restrict__ A,
                                const __mt_bfloat16* __restrict__ W,
                                __mt_bfloat16* __restrict__ out,
                                int32_t M,
                                int32_t N,
                                int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  __shared__ float partials[Warps][nM][4][32];
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] =
        a_valid[tm]
            ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
            : nullptr;
  }
  const uint4* w0_ptr = reinterpret_cast<const uint4*>(
      W + static_cast<int64_t>(col_base + frag_row) * K);
  const uint4* w1_ptr = reinterpret_cast<const uint4*>(
      W + static_cast<int64_t>(col_base + frag_row + 8) * K);

  int32_t acc[nM][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tm][i] = 0;
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = warp; ks < k_steps; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0[4] = {static_cast<int32_t>(vb0.x),
                           static_cast<int32_t>(vb0.y),
                           static_cast<int32_t>(vb1.x),
                           static_cast<int32_t>(vb1.y)};
    const int32_t b1[4] = {static_cast<int32_t>(vb0.z),
                           static_cast<int32_t>(vb0.w),
                           static_cast<int32_t>(vb1.z),
                           static_cast<int32_t>(vb1.w)};
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x),
                             static_cast<int32_t>(va.y)};
      w5u_mma_bf16_m8n16k16(acc[tm], a0, b0);
      const int32_t a1[2] = {static_cast<int32_t>(va.z),
                             static_cast<int32_t>(va.w)};
      w5u_mma_bf16_m8n16k16(acc[tm], a1, b1);
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      partials[warp][tm][i][lane] = __int_as_float(acc[tm][i]);
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = partials[0][tm][i][lane];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partials[w][tm][i][lane];
      const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
      const int32_t col = col_base + (lane & 7) + ((i & 1) ? 8 : 0);
      if (row < M) {
        out[static_cast<int64_t>(row) * N + col] = __float2bfloat16_rn(sum);
      }
    }
  }
}

template <int Warps, int SplitK, int TileM = 8>
__global__ void __launch_bounds__(Warps * 32)
    w5u_wmma_bf16_sk_kernel(const __mt_bfloat16* __restrict__ A,
                            const __mt_bfloat16* __restrict__ W,
                            float* __restrict__ P,
                            int32_t M,
                            int32_t N,
                            int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  __shared__ float partials[Warps][nM][4][32];
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * 16;
  const int32_t sk = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t chunk = (k_steps + SplitK - 1) / SplitK;
  const int32_t ks0 = sk * chunk;
  const int32_t ks1 = (ks0 + chunk < k_steps) ? (ks0 + chunk) : k_steps;

  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] =
        a_valid[tm]
            ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
            : nullptr;
  }
  const uint4* w0_ptr = reinterpret_cast<const uint4*>(
      W + static_cast<int64_t>(col_base + frag_row) * K);
  const uint4* w1_ptr = reinterpret_cast<const uint4*>(
      W + static_cast<int64_t>(col_base + frag_row + 8) * K);

  int32_t acc[nM][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tm][i] = 0;
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0[4] = {static_cast<int32_t>(vb0.x),
                           static_cast<int32_t>(vb0.y),
                           static_cast<int32_t>(vb1.x),
                           static_cast<int32_t>(vb1.y)};
    const int32_t b1[4] = {static_cast<int32_t>(vb0.z),
                           static_cast<int32_t>(vb0.w),
                           static_cast<int32_t>(vb1.z),
                           static_cast<int32_t>(vb1.w)};
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x),
                             static_cast<int32_t>(va.y)};
      w5u_mma_bf16_m8n16k16(acc[tm], a0, b0);
      const int32_t a1[2] = {static_cast<int32_t>(va.z),
                             static_cast<int32_t>(va.w)};
      w5u_mma_bf16_m8n16k16(acc[tm], a1, b1);
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      partials[warp][tm][i][lane] = __int_as_float(acc[tm][i]);
  }
  __syncthreads();
  if (warp != 0) return;
  float* dst = P + static_cast<int64_t>(sk) * M * N;
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float sum = partials[0][tm][i][lane];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partials[w][tm][i][lane];
      const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
      const int32_t col = col_base + (lane & 7) + ((i & 1) ? 8 : 0);
      if (row < M) {
        dst[static_cast<int64_t>(row) * N + col] = sum;
      }
    }
  }
}

template <int Warps, int TileM = 8>
__global__ void __launch_bounds__(Warps * 32)
    w5u_wmma_bf16_smallk_kernel(const __mt_bfloat16* __restrict__ A,
                                const __mt_bfloat16* __restrict__ W,
                                __mt_bfloat16* __restrict__ out,
                                int32_t M,
                                int32_t N,
                                int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base =
      (static_cast<int32_t>(blockIdx.x) * Warps + warp) * 16;
  if (col_base >= N) return;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] =
        a_valid[tm]
            ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
            : nullptr;
  }
  const uint4* w0_ptr = reinterpret_cast<const uint4*>(
      W + static_cast<int64_t>(col_base + frag_row) * K);
  const uint4* w1_ptr = reinterpret_cast<const uint4*>(
      W + static_cast<int64_t>(col_base + frag_row + 8) * K);

  int32_t acc[nM][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[tm][i] = 0;
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = 0; ks < k_steps; ++ks) {
    const int32_t off = ks * 4 + quad;
    const uint4 vb0 = __ldg(w0_ptr + off);
    const uint4 vb1 = __ldg(w1_ptr + off);
    const int32_t b0[4] = {static_cast<int32_t>(vb0.x),
                           static_cast<int32_t>(vb0.y),
                           static_cast<int32_t>(vb1.x),
                           static_cast<int32_t>(vb1.y)};
    const int32_t b1[4] = {static_cast<int32_t>(vb0.z),
                           static_cast<int32_t>(vb0.w),
                           static_cast<int32_t>(vb1.z),
                           static_cast<int32_t>(vb1.w)};
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      const int32_t a0[2] = {static_cast<int32_t>(va.x),
                             static_cast<int32_t>(va.y)};
      w5u_mma_bf16_m8n16k16(acc[tm], a0, b0);
      const int32_t a1[2] = {static_cast<int32_t>(va.z),
                             static_cast<int32_t>(va.w)};
      w5u_mma_bf16_m8n16k16(acc[tm], a1, b1);
    }
  }
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
      const int32_t col = col_base + (lane & 7) + ((i & 1) ? 8 : 0);
      if (row < M) {
        out[static_cast<int64_t>(row) * N + col] =
            __float2bfloat16_rn(__int_as_float(acc[tm][i]));
      }
    }
  }
}

template <int SplitK, bool OutFP32>
__global__ void w5u_sk_reduce_kernel(const float* __restrict__ P,
                                     void* __restrict__ out,
                                     int64_t total) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  float sum = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s)
    sum += P[static_cast<int64_t>(s) * total + idx];
  if constexpr (OutFP32) {
    reinterpret_cast<float*>(out)[idx] = sum;
  } else {
    reinterpret_cast<__mt_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
  }
}

template <int SplitK>
__global__ void w5u_sk_reduce_swiglu_kernel(const float* __restrict__ P,
                                            __mt_bfloat16* __restrict__ mid,
                                            int64_t M,
                                            int64_t N_half,
                                            float limit) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total_out = M * N_half;
  if (idx >= total_out) return;
  const int64_t m = idx / N_half;
  const int64_t n = idx - m * N_half;
  const int64_t N2 = N_half * 2;
  const int64_t stride_s = M * N2;
  const int64_t g_off = m * N2 + n;
  const int64_t u_off = g_off + N_half;
  float g = 0.0f, u = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    g += P[static_cast<int64_t>(s) * stride_s + g_off];
    u += P[static_cast<int64_t>(s) * stride_s + u_off];
  }
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit)
      u = limit;
    else if (u < -limit)
      u = -limit;
  }
  const float val = (g / (1.0f + __expf(-g))) * u;
  mid[idx] = __float2bfloat16_rn(val);
}

template <int Warps, int SplitK, int TileM, int nN>
__global__ void __launch_bounds__(Warps * 32)
    w6k_wmma_gate_sk_n32_kernel(const __mt_bfloat16* __restrict__ A,
                                const __mt_bfloat16* __restrict__ W,
                                float* __restrict__ P,
                                int32_t M,
                                int32_t N,
                                int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  __shared__ float partials[Warps][nM][nN][4][32];

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * (16 * nN);
  const int32_t sk = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t slice = (k_steps + SplitK - 1) / SplitK;
  const int32_t ks0 = sk * slice;
  const int32_t ks1 = (ks0 + slice < k_steps) ? (ks0 + slice) : k_steps;

  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] =
        a_valid[tm]
            ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
            : nullptr;
  }
  const uint4* w0_ptr[nN];
  const uint4* w1_ptr[nN];
#pragma unroll
  for (int tn = 0; tn < nN; ++tn) {
    const int32_t cb = col_base + tn * 16;
    w0_ptr[tn] = reinterpret_cast<const uint4*>(
        W + static_cast<int64_t>(cb + frag_row) * K);
    w1_ptr[tn] = reinterpret_cast<const uint4*>(
        W + static_cast<int64_t>(cb + frag_row + 8) * K);
  }

  int32_t acc[nM][nN][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[tm][tn][i] = 0;
    }
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    int32_t a0[nM][2], a1[nM][2];
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      a0[tm][0] = static_cast<int32_t>(va.x);
      a0[tm][1] = static_cast<int32_t>(va.y);
      a1[tm][0] = static_cast<int32_t>(va.z);
      a1[tm][1] = static_cast<int32_t>(va.w);
    }
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
      const uint4 vb0 = __ldg(w0_ptr[tn] + off);
      const uint4 vb1 = __ldg(w1_ptr[tn] + off);
      const int32_t b0[4] = {static_cast<int32_t>(vb0.x),
                             static_cast<int32_t>(vb0.y),
                             static_cast<int32_t>(vb1.x),
                             static_cast<int32_t>(vb1.y)};
      const int32_t b1[4] = {static_cast<int32_t>(vb0.z),
                             static_cast<int32_t>(vb0.w),
                             static_cast<int32_t>(vb1.z),
                             static_cast<int32_t>(vb1.w)};
#pragma unroll
      for (int tm = 0; tm < nM; ++tm) {
        w5u_mma_bf16_m8n16k16(acc[tm][tn], a0[tm], b0);
        w5u_mma_bf16_m8n16k16(acc[tm][tn], a1[tm], b1);
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        partials[warp][tm][tn][i][lane] = __int_as_float(acc[tm][tn][i]);
      }
    }
  }
  __syncthreads();
  if (warp != 0) return;

  float* dst = P + static_cast<int64_t>(sk) * M * N;
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
      const int32_t cb = col_base + tn * 16;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float sum = partials[0][tm][tn][i][lane];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum += partials[w][tm][tn][i][lane];
        const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
        const int32_t col = cb + (lane & 7) + ((i & 1) ? 8 : 0);
        if (row < M) {
          dst[static_cast<int64_t>(row) * N + col] = sum;
        }
      }
    }
  }
}

template <int Warps, int SplitK, int TileM, int nN>
__global__ void __launch_bounds__(Warps * 32)
    w6r_wmma_gate_sk_n32_par_kernel(const __mt_bfloat16* __restrict__ A,
                                    const __mt_bfloat16* __restrict__ W,
                                    float* __restrict__ P,
                                    int32_t M,
                                    int32_t N,
                                    int32_t K) {
  static_assert(TileM == 8 || TileM == 16 || TileM == 24);
  constexpr int nM = TileM / 8;
  constexpr int nTiles = nM * nN;
  static_assert(Warps >= nTiles);
  __shared__ float partials[Warps][nM][nN][4][32];

  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  const int32_t col_base = static_cast<int32_t>(blockIdx.x) * (16 * nN);
  const int32_t sk = static_cast<int32_t>(blockIdx.y);
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t quad = lane & 3;
  const int32_t frag_row = lane >> 2;
  const int32_t acc_row = lane >> 3;

  const int32_t k_steps = K >> 5;
  const int32_t slice = (k_steps + SplitK - 1) / SplitK;
  const int32_t ks0 = sk * slice;
  const int32_t ks1 = (ks0 + slice < k_steps) ? (ks0 + slice) : k_steps;

  const uint4* a_ptr[nM];
  bool a_valid[nM];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
    const int32_t r = m_base + tm * 8 + frag_row;
    a_valid[tm] = (r < M);
    a_ptr[tm] =
        a_valid[tm]
            ? reinterpret_cast<const uint4*>(A + static_cast<int64_t>(r) * K)
            : nullptr;
  }
  const uint4* w0_ptr[nN];
  const uint4* w1_ptr[nN];
#pragma unroll
  for (int tn = 0; tn < nN; ++tn) {
    const int32_t cb = col_base + tn * 16;
    w0_ptr[tn] = reinterpret_cast<const uint4*>(
        W + static_cast<int64_t>(cb + frag_row) * K);
    w1_ptr[tn] = reinterpret_cast<const uint4*>(
        W + static_cast<int64_t>(cb + frag_row + 8) * K);
  }

  int32_t acc[nM][nN][4];
#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[tm][tn][i] = 0;
    }
  }
  const uint4 zero4 = make_uint4(0, 0, 0, 0);

  for (int32_t ks = ks0 + warp; ks < ks1; ks += Warps) {
    const int32_t off = ks * 4 + quad;
    int32_t a0[nM][2], a1[nM][2];
#pragma unroll
    for (int tm = 0; tm < nM; ++tm) {
      const uint4 va = a_valid[tm] ? __ldg(a_ptr[tm] + off) : zero4;
      a0[tm][0] = static_cast<int32_t>(va.x);
      a0[tm][1] = static_cast<int32_t>(va.y);
      a1[tm][0] = static_cast<int32_t>(va.z);
      a1[tm][1] = static_cast<int32_t>(va.w);
    }
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
      const uint4 vb0 = __ldg(w0_ptr[tn] + off);
      const uint4 vb1 = __ldg(w1_ptr[tn] + off);
      const int32_t b0[4] = {static_cast<int32_t>(vb0.x),
                             static_cast<int32_t>(vb0.y),
                             static_cast<int32_t>(vb1.x),
                             static_cast<int32_t>(vb1.y)};
      const int32_t b1[4] = {static_cast<int32_t>(vb0.z),
                             static_cast<int32_t>(vb0.w),
                             static_cast<int32_t>(vb1.z),
                             static_cast<int32_t>(vb1.w)};
#pragma unroll
      for (int tm = 0; tm < nM; ++tm) {
        w5u_mma_bf16_m8n16k16(acc[tm][tn], a0[tm], b0);
        w5u_mma_bf16_m8n16k16(acc[tm][tn], a1[tm], b1);
      }
    }
  }

#pragma unroll
  for (int tm = 0; tm < nM; ++tm) {
#pragma unroll
    for (int tn = 0; tn < nN; ++tn) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        partials[warp][tm][tn][i][lane] = __int_as_float(acc[tm][tn][i]);
      }
    }
  }
  __syncthreads();
  if (warp >= nTiles) return;

  const int tm = warp / nN;
  const int tn = warp % nN;
  const int32_t cb = col_base + tn * 16;
  float* dst = P + static_cast<int64_t>(sk) * M * N;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float sum = partials[0][tm][tn][i][lane];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partials[w][tm][tn][i][lane];
    const int32_t row = m_base + tm * 8 + acc_row + (i >= 2 ? 4 : 0);
    const int32_t col = cb + (lane & 7) + ((i & 1) ? 8 : 0);
    if (row < M) {
      dst[static_cast<int64_t>(row) * N + col] = sum;
    }
  }
}

__device__ __forceinline__ float w6k_v41_score(float x) {
  if (x < -20.0f) {
    return expf(x * 0.5f);
  }
  return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
}

__device__ __forceinline__ uint64_t w6k_route_key(float score, int32_t expert) {
  constexpr uint32_t kSign = 0x80000000u;
  constexpr uint32_t kMaxExpert = 511u;
  uint32_t encoded;
  if (isnan(score)) {
    encoded = UINT32_MAX;
  } else {
    const uint32_t bits = score == 0.0f ? 0u : __float_as_uint(score);
    encoded = (bits & kSign) ? ~bits : (bits ^ kSign);
  }
  return (static_cast<uint64_t>(encoded) << 9) | (kMaxExpert - expert);
}

__device__ __forceinline__ uint64_t w6k_route_shuffle_xor(uint64_t value,
                                                          int32_t offset) {
  const uint32_t lo =
      __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(value), offset, 32);
  const uint32_t hi = __shfl_xor_sync(
      0xffffffffu, static_cast<uint32_t>(value >> 32), offset, 32);
  return (static_cast<uint64_t>(hi) << 32) | lo;
}

template <int SplitK, typename IdType>
__global__ void __launch_bounds__(384)
    w6k_sk_reduce_gate_topk6_vbias_kernel(const float* __restrict__ P,
                                          const float* __restrict__ bias,
                                          const float* __restrict__ vision_bias,
                                          const IdType* __restrict__ input_ids,
                                          int64_t image_token_id,
                                          float* __restrict__ weights,
                                          int64_t* __restrict__ indices,
                                          int32_t M,
                                          bool normalize,
                                          float scale) {
  constexpr int32_t kExperts = 384;
  constexpr int32_t kWarps = kExperts / 32;
  constexpr int32_t kRoutes = 6;
  const int32_t expert = threadIdx.x;
  const int32_t lane = expert & 31;
  const int32_t warp = expert >> 5;
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int64_t stride_s = static_cast<int64_t>(M) * kExperts;
  const int64_t base_off = static_cast<int64_t>(token) * kExperts + expert;

  float logit = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    logit += P[static_cast<int64_t>(s) * stride_s + base_off];
  }

  const bool use_vis =
      (vision_bias != nullptr && input_ids != nullptr &&
       static_cast<int64_t>(input_ids[token]) == image_token_id);
  const float* row_bias = use_vis ? vision_bias : bias;
  const float original = w6k_v41_score(logit);
  uint64_t key = w6k_route_key(original + row_bias[expert], expert);

  __shared__ uint64_t warp_keys[kRoutes][kWarps];
  __shared__ float original_scores[kExperts];
  original_scores[expert] = original;

#pragma unroll
  for (int32_t width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int32_t offset = width / 2; offset != 0; offset /= 2) {
      const uint64_t peer = w6k_route_shuffle_xor(key, offset);
      const bool keep_max = ((lane & width) == 0) == ((lane & offset) == 0);
      key = keep_max == (key > peer) ? key : peer;
    }
  }
  if (lane < kRoutes) {
    warp_keys[lane][warp] = key;
  }
  __syncthreads();
  if (warp != 0) return;

  int32_t used = 0;
  float total = 0.0f;
  float selected_scores[kRoutes];
#pragma unroll
  for (int32_t rank = 0; rank < kRoutes; ++rank) {
    uint64_t best = lane < kWarps ? warp_keys[used][lane] : 0;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      const uint64_t peer = w6k_route_shuffle_xor(best, offset);
      best = best > peer ? best : peer;
    }
    const int32_t id = 511 - static_cast<int32_t>(best & 511u);
    if (lane == 0) {
      indices[static_cast<int64_t>(token) * kRoutes + rank] = id;
      selected_scores[rank] = original_scores[id];
      total += selected_scores[rank];
    }
    used += static_cast<int32_t>(id / 32 == lane);
  }
  if (lane == 0) {
#pragma unroll
    for (int32_t rank = 0; rank < kRoutes; ++rank) {
      float weight = selected_scores[rank];
      if (normalize) {
        weight /= total + 1.0e-20f;
      }
      weights[static_cast<int64_t>(token) * kRoutes + rank] = weight * scale;
    }
  }
}

template <int SplitK, typename IdType>
__global__ void __launch_bounds__(128)
    w6l_sk_reduce_gate_topk3_vbias_kernel(const float* __restrict__ P,
                                          const float* __restrict__ bias,
                                          const float* __restrict__ vision_bias,
                                          const IdType* __restrict__ input_ids,
                                          int64_t image_token_id,
                                          float* __restrict__ weights,
                                          int64_t* __restrict__ indices,
                                          int32_t M,
                                          bool normalize,
                                          float scale) {
  constexpr int32_t kExperts = 128;
  constexpr int32_t kWarps = kExperts / 32;
  constexpr int32_t kRoutes = 3;
  const int32_t expert = threadIdx.x;
  const int32_t lane = expert & 31;
  const int32_t warp = expert >> 5;
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int64_t stride_s = static_cast<int64_t>(M) * kExperts;
  const int64_t base_off = static_cast<int64_t>(token) * kExperts + expert;

  float logit = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    logit += P[static_cast<int64_t>(s) * stride_s + base_off];
  }

  const bool use_vis =
      (vision_bias != nullptr && input_ids != nullptr &&
       static_cast<int64_t>(input_ids[token]) == image_token_id);
  const float* row_bias = use_vis ? vision_bias : bias;
  const float original = w6k_v41_score(logit);
  uint64_t key = w6k_route_key(original + row_bias[expert], expert);

  __shared__ uint64_t warp_keys[kRoutes][kWarps];
  __shared__ float original_scores[kExperts];
  original_scores[expert] = original;

#pragma unroll
  for (int32_t width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int32_t offset = width / 2; offset != 0; offset /= 2) {
      const uint64_t peer = w6k_route_shuffle_xor(key, offset);
      const bool keep_max = ((lane & width) == 0) == ((lane & offset) == 0);
      key = keep_max == (key > peer) ? key : peer;
    }
  }
  if (lane < kRoutes) {
    warp_keys[lane][warp] = key;
  }
  __syncthreads();
  if (warp != 0) return;

  int32_t used = 0;
  float total = 0.0f;
  float selected_scores[kRoutes];
#pragma unroll
  for (int32_t rank = 0; rank < kRoutes; ++rank) {
    uint64_t best = lane < kWarps ? warp_keys[used][lane] : 0;
#pragma unroll
    for (int32_t offset = 16; offset > 0; offset /= 2) {
      const uint64_t peer = w6k_route_shuffle_xor(best, offset);
      best = best > peer ? best : peer;
    }
    const int32_t id = 511 - static_cast<int32_t>(best & 511u);
    if (lane == 0) {
      indices[static_cast<int64_t>(token) * kRoutes + rank] = id;
      selected_scores[rank] = original_scores[id];
      total += selected_scores[rank];
    }
    used += static_cast<int32_t>(id / 32 == lane);
  }
  if (lane == 0) {
#pragma unroll
    for (int32_t rank = 0; rank < kRoutes; ++rank) {
      float weight = selected_scores[rank];
      if (normalize) {
        weight /= total + 1.0e-20f;
      }
      weights[static_cast<int64_t>(token) * kRoutes + rank] = weight * scale;
    }
  }
}

__device__ __forceinline__ float w6m_q32_pow2_scale(float amax) {
  const float raw_scale = fmaxf(amax, 1.0e-4f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(raw_scale);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 255u) - 127 +
                           ((bits & 0x7fffffu) != 0);
  return ldexpf(1.0f, exponent);
}

__device__ __forceinline__ uint8_t w6m_f32_to_e4m3_u8(float val, float scale) {
  const c10::Float8_e4m3fn q =
      scaled_fp8_conversion<false, c10::Float8_e4m3fn>(val, scale);
  uint8_t out;
  memcpy(&out, &q, 1);
  return out;
}

__device__ __forceinline__ void w6m_ld_16x32_e4m3(int32_t out[4],
                                                  const uint8_t* ptr,
                                                  int32_t K) {
#if defined(__MUSA_ARCH__)
  const unsigned lane = static_cast<unsigned>(threadIdx.x & 31);
  const unsigned ldm_i32 = static_cast<unsigned>(K) >> 2;
  const unsigned offset = (lane >> 2) * ldm_i32 + (lane & 3u);
  const unsigned stride = ldm_i32 * 8u;
  __musa_imma_m16n16k32_ld_a_32_x4(
      out, 0, reinterpret_cast<const int*>(ptr), offset, 4u, stride);
#else
  (void)ptr;
  (void)K;
  out[0] = out[1] = out[2] = out[3] = 0;
#endif
}

__device__ __forceinline__ void w6m_mma_e4m3_m16n16k32(int32_t d[8],
                                                       const int32_t a[4],
                                                       const int32_t b[4],
                                                       const int32_t c[8]) {
#if defined(__MUSA_ARCH__)
  // Shape=1 (row A x col B = A @ W^T), WMMAType=5 (wmma_e4m3)
  __musa_wmma_m16n16k32_mma(d, a, b, c, 0, 0, 0, 0, 0, 1, 5);
#else
  (void)a;
  (void)b;
  (void)c;
  for (int i = 0; i < 8; ++i) d[i] = 0;
#endif
}

__global__ void __launch_bounds__(256)
    w6n_bf16_to_fp8_b32_kernel(const c10::BFloat16* __restrict__ x,
                               uint8_t* __restrict__ out_fp8,
                               float* __restrict__ out_sc,
                               int32_t M,
                               int32_t pad_M,
                               int32_t K) {
  const int32_t k_blks = K >> 5;
  const int32_t blk_id = static_cast<int32_t>(blockIdx.x) * 8 +
                         (static_cast<int32_t>(threadIdx.x) >> 5);
  if (blk_id >= pad_M * k_blks) return;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  const int32_t r = blk_id / k_blks;
  if (r >= M) {
    out_fp8[static_cast<int64_t>(blk_id) * 32 + lane] = 0;
    if (lane == 0) out_sc[blk_id] = 0.0f;
    return;
  }
  const int64_t idx = static_cast<int64_t>(blk_id) * 32 + lane;
  const float fv = w5l_to_f32(x[idx]);
  float amax = fabsf(fv);
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  const float sc = w6m_q32_pow2_scale(amax);
  if (lane == 0) out_sc[blk_id] = sc;
  out_fp8[idx] = w6m_f32_to_e4m3_u8(fv, sc);
}

template <int Warps, int NumM16, int TileM = (NumM16 == 1 ? 16 : 24)>
__global__ void __launch_bounds__(Warps * 32)
    w6m_hw_fp8_n32_bf16_kernel(const uint8_t* __restrict__ A_fp8,
                               const float* __restrict__ A_sc,
                               const uint8_t* __restrict__ W_fp8,
                               const float* __restrict__ W_sc,
                               c10::BFloat16* __restrict__ O,
                               int32_t M,
                               int32_t N,
                               int32_t K) {
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 32;
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t m_rem = min(TileM, M - m_base);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_blks = K >> 5;
  const float* w_sc_row = W_sc + static_cast<int64_t>(n_base >> 5) * k_blks;
  const int32_t r_in16 = lane >> 3;
  const int32_t col8 = lane & 7;

  float acc0[NumM16][8];
  float acc1[NumM16][8];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[m][i] = 0.0f;
      acc1[m][i] = 0.0f;
    }
  }
  const int32_t zero_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t ks = warp; ks < k_blks; ks += Warps) {
    const float sw = __ldg(w_sc_row + ks);
    int32_t fb0[4], fb1[4];
    w6m_ld_16x32_e4m3(
        fb0, W_fp8 + static_cast<int64_t>(n_base) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(
        fb1, W_fp8 + static_cast<int64_t>(n_base + 16) * K + ks * 32, K);
#pragma unroll
    for (int m = 0; m < NumM16; ++m) {
      int32_t fa[4], td[8];
      w6m_ld_16x32_e4m3(
          fa, A_fp8 + static_cast<int64_t>(m_base + m * 16) * K + ks * 32, K);
      const int32_t mr = m_base + m * 16 + r_in16;
      const float s0 = sw * __ldg(A_sc + (mr + 0) * k_blks + ks);
      const float s1 = sw * __ldg(A_sc + (mr + 4) * k_blks + ks);
      const float s2 = sw * __ldg(A_sc + (mr + 8) * k_blks + ks);
      const float s3 = sw * __ldg(A_sc + (mr + 12) * k_blks + ks);

      w6m_mma_e4m3_m16n16k32(td, fa, fb0, zero_c);
      acc0[m][0] += __int_as_float(td[0]) * s0;
      acc0[m][1] += __int_as_float(td[1]) * s0;
      acc0[m][2] += __int_as_float(td[2]) * s1;
      acc0[m][3] += __int_as_float(td[3]) * s1;
      acc0[m][4] += __int_as_float(td[4]) * s2;
      acc0[m][5] += __int_as_float(td[5]) * s2;
      acc0[m][6] += __int_as_float(td[6]) * s3;
      acc0[m][7] += __int_as_float(td[7]) * s3;

      w6m_mma_e4m3_m16n16k32(td, fa, fb1, zero_c);
      acc1[m][0] += __int_as_float(td[0]) * s0;
      acc1[m][1] += __int_as_float(td[1]) * s0;
      acc1[m][2] += __int_as_float(td[2]) * s1;
      acc1[m][3] += __int_as_float(td[3]) * s1;
      acc1[m][4] += __int_as_float(td[4]) * s2;
      acc1[m][5] += __int_as_float(td[5]) * s2;
      acc1[m][6] += __int_as_float(td[6]) * s3;
      acc1[m][7] += __int_as_float(td[7]) * s3;
    }
  }

  __shared__ float s_out[Warps][TileM][32];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int32_t r = m * 16 + r_in16 + p * 4;
      if (r < m_rem) {
        s_out[warp][r][col8] = acc0[m][p * 2];
        s_out[warp][r][col8 + 8] = acc0[m][p * 2 + 1];
        s_out[warp][r][col8 + 16] = acc1[m][p * 2];
        s_out[warp][r][col8 + 24] = acc1[m][p * 2 + 1];
      }
    }
  }
  __syncthreads();
  for (int32_t idx = tid; idx < m_rem * 32; idx += Warps * 32) {
    const int32_t r = idx >> 5;
    const int32_t c = idx & 31;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) s += s_out[w][r][c];
    O[static_cast<int64_t>(m_base + r) * N + n_base + c] = w5l_to_bf16(s);
  }
}

}  // namespace

torch::Tensor v13_w5p_bf16_gemv_f32(const torch::Tensor& input_bf16,
                                    const torch::Tensor& weight_bf16) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  CHECK_LE(M, 8);
  CHECK_EQ(wc.size(1), K);
  CHECK_EQ(K % 8, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({M, N}, xc.options());
  if (M == 0 || N == 0) return out;
  launch_w5p_bf16_gemv_dispatch<true>(
      reinterpret_cast<const uint16_t*>(xc.data_ptr<c10::BFloat16>()),
      reinterpret_cast<const uint16_t*>(wc.data_ptr<c10::BFloat16>()),
      out.data_ptr<c10::BFloat16>(),
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      v13_current_musa_stream(xc.device()));
  v13_check_musa_kernel_launch("v13_w5p_bf16_gemv_f32");
  return out;
}

torch::Tensor v13_w5u_wmma_bf16_gemm(const torch::Tensor& input_bf16,
                                     const torch::Tensor& weight_bf16,
                                     int64_t split_k) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  if (M == 0) return torch::empty({0, N}, xc.options());
  if (!w5u_is_mp31_device(xc.device()) ||
      xc.scalar_type() != torch::kBFloat16 ||
      wc.scalar_type() != torch::kBFloat16 || (N % 16) != 0 || (K % 32) != 0 ||
      (reinterpret_cast<uintptr_t>(xc.data_ptr()) % 16) != 0 ||
      (reinterpret_cast<uintptr_t>(wc.data_ptr()) % 16) != 0) {
    return torch::linear(xc, wc);
  }
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out = torch::empty({M, N}, xc.options());
  const auto stream = v13_current_musa_stream(xc.device());
  const auto* a_ptr =
      reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>());
  if (split_k == 4 && K >= 1024) {
    torch::Tensor part =
        torch::empty({4, M, N}, xc.options().dtype(torch::kFloat32));
    if (M <= 8) {
      w5u_wmma_bf16_sk_kernel<4, 4, 8><<<dim3(N / 16, 4, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
    } else if (M <= 16) {
      w5u_wmma_bf16_sk_kernel<4, 4, 16><<<dim3(N / 16, 4, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
    } else if (M <= 24) {
      w5u_wmma_bf16_sk_kernel<4, 4, 24><<<dim3(N / 16, 4, 1), 128, 0, stream>>>(
          a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
    } else {
      w5u_wmma_bf16_sk_kernel<4, 4, 16>
          <<<dim3(N / 16, 4, (M + 15) / 16), 128, 0, stream>>>(
              a_ptr, w_ptr, part.data_ptr<float>(), M, N, K);
    }
    const uint32_t rblk = static_cast<uint32_t>((M * N + 255) / 256);
    w5u_sk_reduce_kernel<4, false>
        <<<rblk, 256, 0, stream>>>(part.data_ptr<float>(), o_ptr, M * N);
  } else {
    if (M <= 8) {
      w5u_wmma_bf16_direct_kernel<8, 8>
          <<<dim3(N / 16, 1), 256, 0, stream>>>(a_ptr, w_ptr, o_ptr, M, N, K);
    } else if (M <= 16) {
      w5u_wmma_bf16_direct_kernel<8, 16>
          <<<dim3(N / 16, 1), 256, 0, stream>>>(a_ptr, w_ptr, o_ptr, M, N, K);
    } else if (M <= 24) {
      w5u_wmma_bf16_direct_kernel<8, 24>
          <<<dim3(N / 16, 1), 256, 0, stream>>>(a_ptr, w_ptr, o_ptr, M, N, K);
    } else {
      w5u_wmma_bf16_direct_kernel<8, 16>
          <<<dim3(N / 16, (M + 15) / 16), 256, 0, stream>>>(
              a_ptr, w_ptr, o_ptr, M, N, K);
    }
  }
  v13_check_musa_kernel_launch("v13_w5u_wmma_bf16_gemm");
  return out;
}

int32_t v13_gate_split_k(int32_t requested, int32_t mp_count) {
  if (requested >= 0) {
    return requested;
  }
  if (mp_count >= kS5000FullMpCount) {
    return 10;
  }
  // K=5120 splits cleanly into 8 chunks of 640 on 56-MP parts.
  return requested == -2 ? 9 : 8;
}

int64_t deepseek_v41_wmma_gate_max_m(int32_t mp_count) {
  return mp_count >= kS5000FullMpCount ? 256 : 48;
}

bool deepseek_v41_is_aot_matrix_compatible(const torch::Tensor& input,
                                           const torch::Tensor& weight,
                                           int64_t alignment) {
  if (!is_torch_device(input.device()) || input.dim() != 2 ||
      weight.dim() != 2 || input.scalar_type() != torch::kBFloat16 ||
      weight.scalar_type() != torch::kBFloat16 || !input.is_contiguous() ||
      !weight.is_contiguous() || input.device() != weight.device()) {
    return false;
  }
  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t n = weight.size(0);
  return m > 0 && m <= 256 && k > 0 && k <= INT32_MAX && k % 64 == 0 && n > 0 &&
         n % alignment == 0 && n <= INT32_MAX / m && weight.size(1) == k;
}

namespace {
int64_t get_w9q_gate_max_m(const c10::Device& device) {
  return deepseek_v41_wmma_gate_max_m(get_musa_mp_count(device));
}

bool is_aot_integer_tensor(const torch::Tensor& tensor,
                           const torch::Tensor& input,
                           int64_t min_size) {
  return tensor.is_contiguous() && tensor.device() == input.device() &&
         (tensor.scalar_type() == torch::kInt32 ||
          tensor.scalar_type() == torch::kInt64) &&
         tensor.numel() >= min_size;
}

bool is_aot_float_tensor(const torch::Tensor& tensor,
                         const torch::Tensor& input,
                         int64_t min_size) {
  return tensor.is_contiguous() && tensor.device() == input.device() &&
         tensor.scalar_type() == torch::kFloat32 && tensor.numel() >= min_size;
}
}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v13_w6k_wmma_gate_topk6_vbias_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const torch::Tensor bc = bias.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(xc.device());
  auto f32_opts = xc.options().dtype(torch::kFloat32);
  auto i64_opts = xc.options().dtype(torch::kInt64);
  if (M == 0) {
    return {torch::empty({0, 6}, f32_opts), torch::empty({0, 6}, i64_opts)};
  }
  const auto stream = v13_current_musa_stream(xc.device());
  const auto* a_ptr =
      reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());

  const int32_t split_k = v13_gate_split_k(-1, get_musa_mp_count(xc.device()));
  torch::Tensor weights = torch::empty({M, 6}, f32_opts);
  torch::Tensor indices = torch::empty({M, 6}, i64_opts);
  const bool has_vis = vision_bias.defined() && input_ids.defined();
  const torch::Tensor vbc =
      has_vis ? vision_bias.contiguous() : torch::Tensor{};
  const torch::Tensor idc = has_vis ? input_ids.contiguous() : torch::Tensor{};
  const float* vb_ptr = has_vis ? vbc.data_ptr<float>() : nullptr;
  const float fscale = static_cast<float>(scale);

  if (M > 0 && M <= get_w9q_gate_max_m(xc.device()) && K == 5120 && N == 384 &&
      deepseek_v41_is_aot_matrix_compatible(xc, wc, 64) &&
      is_aot_float_tensor(bc, xc, N) &&
      (!has_vis || (is_aot_float_tensor(vbc, xc, N) &&
                    is_aot_integer_tensor(idc, xc, M))) &&
      w5u_is_mp31_device(xc.device()) &&
      is_musa_operator_built(aot::kDsv41Bf16SqmmaGateUri)) {
    torch::Tensor part = torch::empty({10, M, N}, f32_opts);
    TvmffiStreamGuard stream_guard(xc.device());
    get_function(aot::kDsv41Bf16SqmmaGateUri, "dsv41_bf16_sqmma_gate")(
        to_ffi_tensor(xc),
        to_ffi_tensor(wc),
        to_ffi_tensor(part),
        to_ffi_tensor(bc),
        to_ffi_optional_tensor(has_vis ? std::optional<torch::Tensor>(vbc)
                                       : std::nullopt),
        to_ffi_optional_tensor(has_vis ? std::optional<torch::Tensor>(idc)
                                       : std::nullopt),
        to_ffi_tensor(weights),
        to_ffi_tensor(indices),
        image_token_id,
        int64_t{6},
        normalize,
        scale);
    return {weights, indices};
  }

  auto launch_reduce = [&](auto sk_tag, const torch::Tensor& part) {
    constexpr int kSK = decltype(sk_tag)::value;
    if (has_vis && idc.scalar_type() == torch::kInt32) {
      w6k_sk_reduce_gate_topk6_vbias_kernel<kSK, int32_t>
          <<<static_cast<uint32_t>(M), 384, 0, stream>>>(
              part.data_ptr<float>(),
              bc.data_ptr<float>(),
              vb_ptr,
              idc.data_ptr<int32_t>(),
              image_token_id,
              weights.data_ptr<float>(),
              indices.data_ptr<int64_t>(),
              static_cast<int32_t>(M),
              normalize,
              fscale);
    } else {
      const int64_t* id64 = (has_vis && idc.scalar_type() == torch::kInt64)
                                ? idc.data_ptr<int64_t>()
                                : nullptr;
      w6k_sk_reduce_gate_topk6_vbias_kernel<kSK, int64_t>
          <<<static_cast<uint32_t>(M), 384, 0, stream>>>(
              part.data_ptr<float>(),
              bc.data_ptr<float>(),
              vb_ptr,
              id64,
              image_token_id,
              weights.data_ptr<float>(),
              indices.data_ptr<int64_t>(),
              static_cast<int32_t>(M),
              normalize,
              fscale);
    }
  };

  const auto launch_parallel = [&](auto split) {
    constexpr int32_t kSplitK = decltype(split)::value;
    torch::Tensor part = torch::empty({kSplitK, M, N}, f32_opts);
    const uint32_t gz = M <= 24 ? 1u : static_cast<uint32_t>((M + 23) / 24);
    const dim3 grid(static_cast<uint32_t>(N / 32), kSplitK, gz);
    if (M <= 8) {
      w6r_wmma_gate_sk_n32_par_kernel<8, kSplitK, 8, 2>
          <<<grid, 256, 0, stream>>>(a_ptr,
                                     w_ptr,
                                     part.data_ptr<float>(),
                                     static_cast<int32_t>(M),
                                     static_cast<int32_t>(N),
                                     static_cast<int32_t>(K));
    } else if (M <= 16) {
      w6r_wmma_gate_sk_n32_par_kernel<8, kSplitK, 16, 2>
          <<<grid, 256, 0, stream>>>(a_ptr,
                                     w_ptr,
                                     part.data_ptr<float>(),
                                     static_cast<int32_t>(M),
                                     static_cast<int32_t>(N),
                                     static_cast<int32_t>(K));
    } else {
      w6r_wmma_gate_sk_n32_par_kernel<6, kSplitK, 24, 2>
          <<<grid, 192, 0, stream>>>(a_ptr,
                                     w_ptr,
                                     part.data_ptr<float>(),
                                     static_cast<int32_t>(M),
                                     static_cast<int32_t>(N),
                                     static_cast<int32_t>(K));
    }
    launch_reduce(split, part);
  };

  // The partial sums depend on the number of K partitions. Keep the same
  // accumulation order as native routing for each device class.
  if (split_k == 4) {
    launch_parallel(std::integral_constant<int32_t, 4>{});
  } else if (split_k == 5) {
    launch_parallel(std::integral_constant<int32_t, 5>{});
  } else if (split_k == 8) {
    launch_parallel(std::integral_constant<int32_t, 8>{});
  } else if (split_k == 9) {
    launch_parallel(std::integral_constant<int32_t, 9>{});
  } else if (split_k == 10) {
    launch_parallel(std::integral_constant<int32_t, 10>{});
  } else {
    constexpr int kSplitK = 10;
    torch::Tensor part = torch::empty({kSplitK, M, N}, f32_opts);
    const uint32_t gz = M <= 24 ? 1u : static_cast<uint32_t>((M + 23) / 24);
    const dim3 grid(static_cast<uint32_t>(N / 32), kSplitK, gz);
    if (M <= 8) {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 8, 2>
          <<<grid, 256, 0, stream>>>(a_ptr,
                                     w_ptr,
                                     part.data_ptr<float>(),
                                     static_cast<int32_t>(M),
                                     static_cast<int32_t>(N),
                                     static_cast<int32_t>(K));
    } else if (M <= 16) {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 16, 2>
          <<<grid, 256, 0, stream>>>(a_ptr,
                                     w_ptr,
                                     part.data_ptr<float>(),
                                     static_cast<int32_t>(M),
                                     static_cast<int32_t>(N),
                                     static_cast<int32_t>(K));
    } else {
      w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 24, 2>
          <<<grid, 256, 0, stream>>>(a_ptr,
                                     w_ptr,
                                     part.data_ptr<float>(),
                                     static_cast<int32_t>(M),
                                     static_cast<int32_t>(N),
                                     static_cast<int32_t>(K));
    }
    launch_reduce(std::integral_constant<int, kSplitK>{}, part);
  }
  v13_check_musa_kernel_launch("v13_w6k_wmma_gate_topk6_vbias_bf16");
  return {weights, indices};
}

std::tuple<torch::Tensor, torch::Tensor> v13_w6l_wmma_gate_topk3_vbias_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = weight_bf16.contiguous();
  const torch::Tensor bc = bias.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(xc.device());
  auto f32_opts = xc.options().dtype(torch::kFloat32);
  auto i64_opts = xc.options().dtype(torch::kInt64);
  if (M == 0) {
    return {torch::empty({0, 3}, f32_opts), torch::empty({0, 3}, i64_opts)};
  }
  const auto stream = v13_current_musa_stream(xc.device());
  const auto* a_ptr =
      reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());

  const bool has_vis_q = vision_bias.defined() && input_ids.defined();
  const torch::Tensor vbc_q =
      has_vis_q ? vision_bias.contiguous() : torch::Tensor{};
  const torch::Tensor idc_q =
      has_vis_q ? input_ids.contiguous() : torch::Tensor{};
  if (M > 0 && M <= get_w9q_gate_max_m(xc.device()) && K == 5120 && N == 128 &&
      deepseek_v41_is_aot_matrix_compatible(xc, wc, 64) &&
      is_aot_float_tensor(bc, xc, N) &&
      (!has_vis_q || (is_aot_float_tensor(vbc_q, xc, N) &&
                      is_aot_integer_tensor(idc_q, xc, M))) &&
      w5u_is_mp31_device(xc.device()) &&
      is_musa_operator_built(aot::kDsv41Bf16SqmmaGateUri)) {
    torch::Tensor weights_q = torch::empty({M, 3}, f32_opts);
    torch::Tensor indices_q = torch::empty({M, 3}, i64_opts);
    torch::Tensor part_q = torch::empty({20, M, N}, f32_opts);
    TvmffiStreamGuard stream_guard(xc.device());
    get_function(aot::kDsv41Bf16SqmmaGateUri, "dsv41_bf16_sqmma_gate")(
        to_ffi_tensor(xc),
        to_ffi_tensor(wc),
        to_ffi_tensor(part_q),
        to_ffi_tensor(bc),
        to_ffi_optional_tensor(has_vis_q ? std::optional<torch::Tensor>(vbc_q)
                                         : std::nullopt),
        to_ffi_optional_tensor(has_vis_q ? std::optional<torch::Tensor>(idc_q)
                                         : std::nullopt),
        to_ffi_tensor(weights_q),
        to_ffi_tensor(indices_q),
        image_token_id,
        int64_t{3},
        normalize,
        scale);
    LOG_FIRST_N(INFO, 2) << "V41_W9Q_SQMMA_GATE_TOPK3_ACTIVE M=" << M;
    return {weights_q, indices_q};
  }

  constexpr int kSplitK = 10;
  torch::Tensor part = torch::empty({kSplitK, M, N}, f32_opts);
  const uint32_t gz = M <= 24 ? 1u : static_cast<uint32_t>((M + 23) / 24);
  const dim3 grid(static_cast<uint32_t>(N / 16), kSplitK, gz);
  if (M <= 8) {
    w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 8, 1>
        <<<grid, 256, 0, stream>>>(a_ptr,
                                   w_ptr,
                                   part.data_ptr<float>(),
                                   static_cast<int32_t>(M),
                                   static_cast<int32_t>(N),
                                   static_cast<int32_t>(K));
  } else if (M <= 16) {
    w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 16, 1>
        <<<grid, 256, 0, stream>>>(a_ptr,
                                   w_ptr,
                                   part.data_ptr<float>(),
                                   static_cast<int32_t>(M),
                                   static_cast<int32_t>(N),
                                   static_cast<int32_t>(K));
  } else {
    w6k_wmma_gate_sk_n32_kernel<8, kSplitK, 24, 1>
        <<<grid, 256, 0, stream>>>(a_ptr,
                                   w_ptr,
                                   part.data_ptr<float>(),
                                   static_cast<int32_t>(M),
                                   static_cast<int32_t>(N),
                                   static_cast<int32_t>(K));
  }

  torch::Tensor weights = torch::empty({M, 3}, f32_opts);
  torch::Tensor indices = torch::empty({M, 3}, i64_opts);
  const bool has_vis = vision_bias.defined() && input_ids.defined();
  const torch::Tensor vbc =
      has_vis ? vision_bias.contiguous() : torch::Tensor{};
  const torch::Tensor idc = has_vis ? input_ids.contiguous() : torch::Tensor{};
  const float* vb_ptr = has_vis ? vbc.data_ptr<float>() : nullptr;
  const float fscale = static_cast<float>(scale);

  if (has_vis && idc.scalar_type() == torch::kInt32) {
    w6l_sk_reduce_gate_topk3_vbias_kernel<kSplitK, int32_t>
        <<<static_cast<uint32_t>(M), 128, 0, stream>>>(
            part.data_ptr<float>(),
            bc.data_ptr<float>(),
            vb_ptr,
            idc.data_ptr<int32_t>(),
            image_token_id,
            weights.data_ptr<float>(),
            indices.data_ptr<int64_t>(),
            static_cast<int32_t>(M),
            normalize,
            fscale);
  } else {
    const int64_t* id64 = (has_vis && idc.scalar_type() == torch::kInt64)
                              ? idc.data_ptr<int64_t>()
                              : nullptr;
    w6l_sk_reduce_gate_topk3_vbias_kernel<kSplitK, int64_t>
        <<<static_cast<uint32_t>(M), 128, 0, stream>>>(
            part.data_ptr<float>(),
            bc.data_ptr<float>(),
            vb_ptr,
            id64,
            image_token_id,
            weights.data_ptr<float>(),
            indices.data_ptr<int64_t>(),
            static_cast<int32_t>(M),
            normalize,
            fscale);
  }
  v13_check_musa_kernel_launch("v13_w6l_wmma_gate_topk3_vbias_bf16");
  return {weights, indices};
}

torch::Tensor v13_w5u_wmma_shared_w13_swiglu_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& w13_bf16,
    double swiglu_limit) {
  const torch::Tensor xc = input_bf16.contiguous();
  const torch::Tensor wc = w13_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t N2 = wc.size(0);
  const int64_t N_half = N2 / 2;
  torch::DeviceGuard guard(xc.device());
  torch::Tensor mid = torch::empty({M, N_half}, xc.options());
  if (M == 0) return mid;
  CHECK(w5u_is_mp31_device(xc.device()));
  CHECK_EQ(N2 % 16, 0);
  CHECK_EQ(K % 32, 0);
  torch::Tensor part =
      torch::empty({8, M, N2}, xc.options().dtype(torch::kFloat32));
  const auto stream = v13_current_musa_stream(xc.device());
  const auto* a_ptr =
      reinterpret_cast<const __mt_bfloat16*>(xc.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());
  if (M <= 8) {
    w5u_wmma_bf16_sk_kernel<4, 8, 8><<<dim3(N2 / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N2, K);
  } else if (M <= 16) {
    w5u_wmma_bf16_sk_kernel<4, 8, 16><<<dim3(N2 / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N2, K);
  } else if (M <= 24) {
    w5u_wmma_bf16_sk_kernel<4, 8, 24><<<dim3(N2 / 16, 8, 1), 128, 0, stream>>>(
        a_ptr, w_ptr, part.data_ptr<float>(), M, N2, K);
  } else {
    w5u_wmma_bf16_sk_kernel<4, 8, 16>
        <<<dim3(N2 / 16, 8, (M + 15) / 16), 128, 0, stream>>>(
            a_ptr, w_ptr, part.data_ptr<float>(), M, N2, K);
  }
  const uint32_t rblk = static_cast<uint32_t>((M * N_half + 255) / 256);
  w5u_sk_reduce_swiglu_kernel<8><<<rblk, 256, 0, stream>>>(
      part.data_ptr<float>(),
      reinterpret_cast<__mt_bfloat16*>(mid.data_ptr<c10::BFloat16>()),
      M,
      N_half,
      static_cast<float>(swiglu_limit));
  v13_check_musa_kernel_launch("v13_w5u_wmma_shared_w13_swiglu_bf16");
  return mid;
}

torch::Tensor v13_w5u_wmma_shared_w2_bf16(const torch::Tensor& mid_bf16,
                                          const torch::Tensor& w2_bf16) {
  const torch::Tensor mc = mid_bf16.contiguous();
  const torch::Tensor wc = w2_bf16.contiguous();
  const int64_t M = mc.size(0);
  const int64_t K = mc.size(1);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(mc.device());
  torch::Tensor out = torch::empty({M, N}, mc.options());
  if (M == 0) return out;
  CHECK(w5u_is_mp31_device(mc.device()));
  CHECK_EQ(N % 16, 0);
  CHECK_EQ(K % 32, 0);
  const auto stream = v13_current_musa_stream(mc.device());
  const auto* a_ptr =
      reinterpret_cast<const __mt_bfloat16*>(mc.data_ptr<c10::BFloat16>());
  const auto* w_ptr =
      reinterpret_cast<const __mt_bfloat16*>(wc.data_ptr<c10::BFloat16>());
  auto* o_ptr = reinterpret_cast<__mt_bfloat16*>(out.data_ptr<c10::BFloat16>());
  if (M <= 8) {
    w5u_wmma_bf16_smallk_kernel<4, 8>
        <<<dim3((N + 63) / 64, 1), 128, 0, stream>>>(
            a_ptr, w_ptr, o_ptr, M, N, K);
  } else if (M <= 16) {
    w5u_wmma_bf16_smallk_kernel<4, 16>
        <<<dim3((N + 63) / 64, 1), 128, 0, stream>>>(
            a_ptr, w_ptr, o_ptr, M, N, K);
  } else if (M <= 24) {
    w5u_wmma_bf16_smallk_kernel<4, 24>
        <<<dim3((N + 63) / 64, 1), 128, 0, stream>>>(
            a_ptr, w_ptr, o_ptr, M, N, K);
  } else {
    w5u_wmma_bf16_smallk_kernel<4, 16>
        <<<dim3((N + 63) / 64, (M + 15) / 16), 128, 0, stream>>>(
            a_ptr, w_ptr, o_ptr, M, N, K);
  }
  v13_check_musa_kernel_launch("v13_w5u_wmma_shared_w2_bf16");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor> v13_w6n_bf16_to_fp8_b32(
    const torch::Tensor& x) {
  const torch::Tensor xc = x.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t pad_M =
      (M > 24) ? (((M + 31) / 32) * 32) : (((M + 15) / 16) * 16);
  CHECK_EQ(K % 32, 0);
  torch::DeviceGuard guard(xc.device());
  torch::Tensor out_fp8 =
      torch::empty({pad_M, K}, xc.options().dtype(torch::kUInt8));
  torch::Tensor out_sc =
      torch::empty({pad_M, K / 32}, xc.options().dtype(torch::kFloat32));
  if (M == 0) return {std::move(out_fp8), std::move(out_sc)};
  const uint32_t grid = static_cast<uint32_t>((pad_M * (K / 32) + 7) / 8);
  const auto stream = v13_current_musa_stream(xc.device());
  w6n_bf16_to_fp8_b32_kernel<<<grid, 256, 0, stream>>>(
      xc.data_ptr<c10::BFloat16>(),
      out_fp8.data_ptr<uint8_t>(),
      out_sc.data_ptr<float>(),
      static_cast<int32_t>(M),
      static_cast<int32_t>(pad_M),
      static_cast<int32_t>(K));
  v13_check_musa_kernel_launch("v13_w6n_bf16_to_fp8_b32");
  return {std::move(out_fp8), std::move(out_sc)};
}

torch::Tensor v13_w6m_hw_fp8_gemm_bf16(const torch::Tensor& a_fp8,
                                       const torch::Tensor& a_sc,
                                       const torch::Tensor& w_fp8,
                                       const torch::Tensor& w_sc,
                                       int64_t M) {
  const int64_t N = w_fp8.size(0);
  const int64_t K = w_fp8.size(1);
  CHECK_GT(M, 0);
  CHECK_LE(M, 384);
  CHECK_EQ(N % 32, 0);
  CHECK_EQ(K % 32, 0);
  torch::DeviceGuard guard(a_fp8.device());
  torch::Tensor out =
      torch::empty({M, N}, a_fp8.options().dtype(torch::kBFloat16));
  const auto stream = v13_current_musa_stream(a_fp8.device());
  const auto* a_ptr = a_fp8.data_ptr<uint8_t>();
  const auto* as_ptr = a_sc.data_ptr<float>();
  const auto* w_ptr = reinterpret_cast<const uint8_t*>(w_fp8.data_ptr());
  const auto* ws_ptr = w_sc.data_ptr<float>();
  auto* o_ptr = out.data_ptr<c10::BFloat16>();
  if (M <= 16) {
    w6m_hw_fp8_n32_bf16_kernel<8, 1, 16>
        <<<dim3(static_cast<uint32_t>(N / 32), 1u, 1u), 256, 0, stream>>>(
            a_ptr,
            as_ptr,
            w_ptr,
            ws_ptr,
            o_ptr,
            static_cast<int32_t>(M),
            static_cast<int32_t>(N),
            static_cast<int32_t>(K));
  } else if (M <= 24) {
    w6m_hw_fp8_n32_bf16_kernel<8, 2, 24>
        <<<dim3(static_cast<uint32_t>(N / 32), 1u, 1u), 256, 0, stream>>>(
            a_ptr,
            as_ptr,
            w_ptr,
            ws_ptr,
            o_ptr,
            static_cast<int32_t>(M),
            static_cast<int32_t>(N),
            static_cast<int32_t>(K));
  } else {
    const uint32_t gz = static_cast<uint32_t>((M + 31) / 32);
    w6m_hw_fp8_n32_bf16_kernel<8, 2, 32>
        <<<dim3(static_cast<uint32_t>(N / 32), 1u, gz), 256, 0, stream>>>(
            a_ptr,
            as_ptr,
            w_ptr,
            ws_ptr,
            o_ptr,
            static_cast<int32_t>(M),
            static_cast<int32_t>(N),
            static_cast<int32_t>(K));
  }
  v13_check_musa_kernel_launch("v13_w6m_hw_fp8_gemm_bf16");
  return out;
}

torch::Tensor v13_w9q_sqmma_qb_rope_m16(const torch::Tensor& qr_bf16,
                                        const torch::Tensor& w_qb_bf16,
                                        const torch::Tensor& positions,
                                        const torch::Tensor& rope_table) {
  const torch::Tensor qrc = qr_bf16.contiguous();
  const torch::Tensor wc = w_qb_bf16.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t M = qrc.size(0);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(qrc.device());
  if (N == 4096 && deepseek_v41_is_aot_matrix_compatible(qrc, wc, 64) &&
      is_aot_integer_tensor(posc, qrc, M) && tblc.dim() == 2 &&
      is_aot_float_tensor(tblc, qrc, 0) && tblc.size(0) > 0 &&
      tblc.size(0) <= INT32_MAX && tblc.size(1) <= 64 &&
      tblc.size(1) % 2 == 0 && w5u_is_mp31_device(qrc.device()) &&
      is_musa_operator_built(aot::kDsv41Bf16SqmmaQbRopeUri)) {
    torch::Tensor out = torch::empty({M, N}, qrc.options());
    TvmffiStreamGuard stream_guard(qrc.device());
    get_function(aot::kDsv41Bf16SqmmaQbRopeUri, "dsv41_bf16_sqmma_qb_rope")(
        to_ffi_tensor(qrc),
        to_ffi_tensor(wc),
        to_ffi_optional_tensor(posc),
        to_ffi_optional_tensor(tblc),
        to_ffi_tensor(out));
    LOG_FIRST_N(INFO, 4) << "V41_W9Q_SQMMA_QB_ROPE_M16_ACTIVE M=" << M;
    return out.view({M, 8, 512});
  }
  torch::Tensor q = torch::linear(qrc, wc).view({M, 8, N / 8});
  v13_rope_tail64_inplace(q, posc, tblc, /*inverse=*/false);
  return q;
}

torch::Tensor v13_w9s_sqmma_idx_qb_bf16(const torch::Tensor& qr_bf16,
                                        const torch::Tensor& w_qb_bf16) {
  const torch::Tensor qrc = qr_bf16.contiguous();
  const torch::Tensor wc = w_qb_bf16.contiguous();
  const int64_t M = qrc.size(0);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(qrc.device());
  if (M <= 16 && deepseek_v41_is_aot_matrix_compatible(qrc, wc, 64) &&
      w5u_is_mp31_device(qrc.device()) &&
      is_musa_operator_built(aot::kDsv41Bf16SqmmaQbRopeUri)) {
    torch::Tensor out = torch::empty({M, N}, qrc.options());
    TvmffiStreamGuard stream_guard(qrc.device());
    get_function(aot::kDsv41Bf16SqmmaQbRopeUri, "dsv41_bf16_sqmma_qb_rope")(
        to_ffi_tensor(qrc),
        to_ffi_tensor(wc),
        to_ffi_optional_tensor(std::nullopt),
        to_ffi_optional_tensor(std::nullopt),
        to_ffi_tensor(out));
    LOG_FIRST_N(INFO, 2) << "V41_W9S_SQMMA_IDX_QB_ACTIVE M=" << M;
    return out;
  }
  return torch::linear(qrc, wc);
}

std::tuple<torch::Tensor, torch::Tensor> v13_w9t_sqmma_qkva_norm_rope_bf16(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_qkva_bf16,
    const torch::Tensor& w_q_norm,
    const torch::Tensor& w_kv_norm,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps) {
  const torch::Tensor xc = x_bf16.contiguous();
  const torch::Tensor wc = w_qkva_bf16.contiguous();
  const torch::Tensor wqc = w_q_norm.contiguous();
  const torch::Tensor wkvc = w_kv_norm.contiguous();
  const torch::Tensor posc = positions.contiguous();
  const torch::Tensor tblc = rope_table.contiguous();
  const int64_t M = xc.size(0);
  const int64_t N = wc.size(0);
  const int64_t kv_dim = N - q_dim;
  torch::DeviceGuard guard(xc.device());
  if (deepseek_v41_is_aot_matrix_compatible(xc, wc, 64) && q_dim > 0 &&
      q_dim <= 1280 && kv_dim > 0 && kv_dim <= 1280 &&
      wqc.scalar_type() == torch::kBFloat16 && wqc.is_contiguous() &&
      wqc.device() == xc.device() && wqc.numel() >= q_dim &&
      wkvc.scalar_type() == torch::kBFloat16 && wkvc.is_contiguous() &&
      wkvc.device() == xc.device() && wkvc.numel() >= kv_dim &&
      is_aot_integer_tensor(posc, xc, M) && tblc.dim() == 2 &&
      is_aot_float_tensor(tblc, xc, 0) && tblc.size(0) > 0 &&
      tblc.size(0) <= INT32_MAX && tblc.size(1) <= 64 &&
      tblc.size(1) <= kv_dim && tblc.size(1) % 2 == 0 &&
      w5u_is_mp31_device(xc.device()) &&
      is_musa_operator_built(aot::kDsv41Bf16SqmmaQkvaNormRopeUri)) {
    torch::Tensor out_q = torch::empty({M, q_dim}, xc.options());
    torch::Tensor out_kv = torch::empty({M, kv_dim}, xc.options());
    const int64_t sk = (M <= 64) ? 2 : 1;
    torch::Tensor part =
        torch::empty({sk, M, N}, xc.options().dtype(torch::kFloat32));
    TvmffiStreamGuard stream_guard(xc.device());
    get_function(aot::kDsv41Bf16SqmmaQkvaNormRopeUri,
                 "dsv41_bf16_sqmma_qkva_norm_rope")(to_ffi_tensor(xc),
                                                    to_ffi_tensor(wc),
                                                    to_ffi_tensor(wqc),
                                                    to_ffi_tensor(wkvc),
                                                    to_ffi_tensor(posc),
                                                    to_ffi_tensor(tblc),
                                                    to_ffi_tensor(out_q),
                                                    to_ffi_tensor(out_kv),
                                                    to_ffi_tensor(part),
                                                    q_dim,
                                                    eps);
    LOG_FIRST_N(INFO, 4) << "V41_W9T_SQMMA_QKVA_NORM_ROPE_ACTIVE M=" << M;
    return {std::move(out_q), std::move(out_kv)};
  }
  torch::Tensor qkv = torch::linear(xc, wc);
  return v13_rmsnorm_split2_rope_key(qkv, wqc, wkvc, posc, tblc, q_dim, eps);
}

torch::Tensor v13_w9t_sqmma_woa_bf16(const torch::Tensor& val_bf16,
                                     const torch::Tensor& w_woa_bf16) {
  const torch::Tensor vc = val_bf16.contiguous();
  const torch::Tensor wc = w_woa_bf16.contiguous();
  const int64_t M = vc.size(0);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(vc.device());
  if (deepseek_v41_is_aot_matrix_compatible(vc, wc, 64) &&
      w5u_is_mp31_device(vc.device()) &&
      is_musa_operator_built(aot::kDsv41Bf16SqmmaWoaUri)) {
    torch::Tensor out = torch::empty({M, N}, vc.options());
    const int64_t sk = (M <= 32) ? 4 : ((M <= 96) ? 2 : 1);
    torch::Tensor part =
        (sk > 1) ? torch::empty({sk, M, N}, vc.options().dtype(torch::kFloat32))
                 : torch::Tensor{};
    TvmffiStreamGuard stream_guard(vc.device());
    get_function(aot::kDsv41Bf16SqmmaWoaUri, "dsv41_bf16_sqmma_woa")(
        to_ffi_tensor(vc),
        to_ffi_tensor(wc),
        to_ffi_tensor(out),
        to_ffi_optional_tensor(sk > 1 ? std::optional<torch::Tensor>(part)
                                      : std::nullopt));
    LOG_FIRST_N(INFO, 4) << "V41_W9T_SQMMA_WOA_ACTIVE M=" << M;
    return out;
  }
  return torch::linear(vc, wc);
}

torch::Tensor v13_w9t_sqmma_ob_bf16(const torch::Tensor& low_bf16,
                                    const torch::Tensor& w_ob_bf16) {
  const torch::Tensor lc = low_bf16.contiguous();
  const torch::Tensor wc = w_ob_bf16.contiguous();
  const int64_t M = lc.size(0);
  const int64_t N = wc.size(0);
  torch::DeviceGuard guard(lc.device());
  if (deepseek_v41_is_aot_matrix_compatible(lc, wc, 128) &&
      w5u_is_mp31_device(lc.device()) &&
      is_musa_operator_built(aot::kDsv41Bf16SqmmaObUri)) {
    torch::Tensor out = torch::empty({M, N}, lc.options());
    TvmffiStreamGuard stream_guard(lc.device());
    get_function(aot::kDsv41Bf16SqmmaObUri, "dsv41_bf16_sqmma_ob")(
        to_ffi_tensor(lc), to_ffi_tensor(wc), to_ffi_tensor(out));
    LOG_FIRST_N(INFO, 4) << "V41_W9T_SQMMA_OB_ACTIVE M=" << M;
    return out;
  }
  return torch::linear(lc, wc);
}

namespace {

__device__ __forceinline__ float mk_w2_block_max(float v) {
  constexpr uint32_t kMask = 0xffffffffu;
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(kMask, v, delta));
  }
  __shared__ float s_max[8];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    s_max[warp] = v;
  }
  __syncthreads();
  float bmax = (lane < 8) ? s_max[lane] : 0.0f;
#pragma unroll
  for (int delta = 4; delta > 0; delta >>= 1) {
    bmax = fmaxf(bmax, __shfl_xor_sync(kMask, bmax, delta));
  }
  if (threadIdx.x == 0) {
    s_max[0] = bmax;
  }
  __syncthreads();
  return s_max[0];
}

template <int kWarps>
__device__ __forceinline__ uint32_t block_max_u32_1bar(uint32_t v) {
  static_assert(kWarps > 0 && kWarps <= 32 && (kWarps & (kWarps - 1)) == 0,
                "kWarps must be a power of 2 in [1, 32]");
  constexpr uint32_t kMask = 0xffffffffu;
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) {
    v = max(v, __shfl_xor_sync(kMask, v, delta));
  }
  __shared__ uint32_t s_max[kWarps];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    s_max[warp] = v;
  }
  __syncthreads();
  uint32_t bmax = s_max[lane & (kWarps - 1)];
#pragma unroll
  for (int delta = kWarps / 2; delta > 0; delta >>= 1) {
    bmax = max(bmax, __shfl_xor_sync(kMask, bmax, delta));
  }
  return bmax;
}

__device__ __forceinline__ uint32_t bf16_abs_bits_ignore_nan(uint32_t h) {
  // Match baseline fmaxf(local_max, fabsf(x)): keep finite/Inf, ignore NaN.
  return (h <= 0x7f80u) ? h : 0u;
}

__device__ __forceinline__ uint32_t bf16_vec8_max_abs_bits(uint4 r) {
  const uint32_t a = r.x & 0x7fff7fffu;
  const uint32_t b = r.y & 0x7fff7fffu;
  const uint32_t c = r.z & 0x7fff7fffu;
  const uint32_t d = r.w & 0x7fff7fffu;
  const uint32_t m0 = max(max(bf16_abs_bits_ignore_nan(a & 0xffffu),
                              bf16_abs_bits_ignore_nan(a >> 16)),
                          max(bf16_abs_bits_ignore_nan(b & 0xffffu),
                              bf16_abs_bits_ignore_nan(b >> 16)));
  const uint32_t m1 = max(max(bf16_abs_bits_ignore_nan(c & 0xffffu),
                              bf16_abs_bits_ignore_nan(c >> 16)),
                          max(bf16_abs_bits_ignore_nan(d & 0xffffu),
                              bf16_abs_bits_ignore_nan(d >> 16)));
  return max(m0, m1);
}

__device__ __forceinline__ uint2 mk_w2_pack8_fp8(const float vals[8],
                                                 float inv_s) {
  // MP31: __musa_cvt_float4_to_fp8x4 (__musa_f2e4m3_rn_bst4) is ~5x slower
  // than two __musa_cvt_float2_to_fp8x2 (__musa_f2e4m3_rn_bst2) calls with
  // 0/65536 bit differences.
  const float2 p0 = make_float2(vals[0] * inv_s, vals[1] * inv_s);
  const float2 p1 = make_float2(vals[2] * inv_s, vals[3] * inv_s);
  const float2 p2 = make_float2(vals[4] * inv_s, vals[5] * inv_s);
  const float2 p3 = make_float2(vals[6] * inv_s, vals[7] * inv_s);
  const uint32_t lo = static_cast<uint32_t>(__musa_cvt_float2_to_fp8x2(
                          p0, __MT_SATFINITE, __MT_E4M3)) |
                      (static_cast<uint32_t>(__musa_cvt_float2_to_fp8x2(
                           p1, __MT_SATFINITE, __MT_E4M3))
                       << 16);
  const uint32_t hi = static_cast<uint32_t>(__musa_cvt_float2_to_fp8x2(
                          p2, __MT_SATFINITE, __MT_E4M3)) |
                      (static_cast<uint32_t>(__musa_cvt_float2_to_fp8x2(
                           p3, __MT_SATFINITE, __MT_E4M3))
                       << 16);
  return make_uint2(lo, hi);
}

__device__ __forceinline__ uint2 pack8_bf16_raw_to_fp8_e4m3(uint4 r,
                                                            float inv_s) {
  // Extract packed BF16 lanes via shifts/masks to avoid local-memory spills.
  const float2 p0 = make_float2(__uint_as_float(r.x << 16) * inv_s,
                                __uint_as_float(r.x & 0xffff0000u) * inv_s);
  const float2 p1 = make_float2(__uint_as_float(r.y << 16) * inv_s,
                                __uint_as_float(r.y & 0xffff0000u) * inv_s);
  const float2 p2 = make_float2(__uint_as_float(r.z << 16) * inv_s,
                                __uint_as_float(r.z & 0xffff0000u) * inv_s);
  const float2 p3 = make_float2(__uint_as_float(r.w << 16) * inv_s,
                                __uint_as_float(r.w & 0xffff0000u) * inv_s);
  const uint32_t lo = static_cast<uint32_t>(__musa_cvt_float2_to_fp8x2(
                          p0, __MT_SATFINITE, __MT_E4M3)) |
                      (static_cast<uint32_t>(__musa_cvt_float2_to_fp8x2(
                           p1, __MT_SATFINITE, __MT_E4M3))
                       << 16);
  const uint32_t hi = static_cast<uint32_t>(__musa_cvt_float2_to_fp8x2(
                          p2, __MT_SATFINITE, __MT_E4M3)) |
                      (static_cast<uint32_t>(__musa_cvt_float2_to_fp8x2(
                           p3, __MT_SATFINITE, __MT_E4M3))
                       << 16);
  return make_uint2(lo, hi);
}

__global__ void __launch_bounds__(256) mk_bf16_to_rowwise_fp8_pad16_kernel(
    const torch::BFloat16* __restrict__ x,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t M,
    int64_t K) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int64_t k8 = K >> 3;
  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + row * K);
  if (row >= M) {
    if (tid == 0) {
      out_scale[row] = 1.0f;
    }
    const uint2 z = make_uint2(0u, 0u);
    for (int64_t c = tid; c < k8; c += 256) {
      dst8[c] = z;
    }
    return;
  }
  const uint4* src8 = reinterpret_cast<const uint4*>(x + row * K);
  if (k8 <= 256) {
    uint4 raw = make_uint4(0u, 0u, 0u, 0u);
    uint32_t umax = 0u;
    if (tid < k8) {
      raw = __ldg(src8 + tid);
      umax = bf16_vec8_max_abs_bits(raw);
    }
    const uint32_t bmax_bits = block_max_u32_1bar<8>(umax);
    const float scale =
        fmaxf(__uint_as_float(bmax_bits << 16) * (1.0f / 448.0f), 1.0e-12f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) {
      out_scale[row] = scale;
    }
    if (tid < k8) {
      dst8[tid] = pack8_bf16_raw_to_fp8_e4m3(raw, inv_s);
    }
    return;
  }
  uint32_t umax = 0u;
  for (int64_t c = tid; c < k8; c += 256) {
    umax = max(umax, bf16_vec8_max_abs_bits(__ldg(src8 + c)));
  }
  const uint32_t bmax_bits = block_max_u32_1bar<8>(umax);
  const float scale =
      fmaxf(__uint_as_float(bmax_bits << 16) * (1.0f / 448.0f), 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) {
    out_scale[row] = scale;
  }
  for (int64_t c = tid; c < k8; c += 256) {
    dst8[c] = pack8_bf16_raw_to_fp8_e4m3(__ldg(src8 + c), inv_s);
  }
}

__global__ void __launch_bounds__(512) bf16_to_rowwise_fp8_pad16_1pass_kernel(
    const torch::BFloat16* __restrict__ x,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t M,
    int64_t K) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t k8 = K >> 3;
  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + row * K);
  if (row >= M) {
    if (tid == 0) {
      out_scale[row] = 1.0f;
    }
    const uint2 z = make_uint2(0u, 0u);
    for (int64_t c = tid; c < k8; c += 512) {
      dst8[c] = z;
    }
    return;
  }
  const uint4* src8 = reinterpret_cast<const uint4*>(x + row * K);
  uint4 r0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 r1 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t umax = 0u;
  if (tid < k8) {
    r0 = __ldg(src8 + tid);
    umax = max(umax, bf16_vec8_max_abs_bits(r0));
  }
  if (tid + 512 < k8) {
    r1 = __ldg(src8 + tid + 512);
    umax = max(umax, bf16_vec8_max_abs_bits(r1));
  }
  const uint32_t bmax_bits = block_max_u32_1bar<16>(umax);
  const float scale =
      fmaxf(__uint_as_float(bmax_bits << 16) * (1.0f / 448.0f), 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) {
    out_scale[row] = scale;
  }
  if (tid < k8) {
    dst8[tid] = pack8_bf16_raw_to_fp8_e4m3(r0, inv_s);
  }
  if (tid + 512 < k8) {
    dst8[tid + 512] = pack8_bf16_raw_to_fp8_e4m3(r1, inv_s);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v13_mk_bf16_to_rowwise_fp8_pad16(
    const torch::Tensor& x_bf16) {
  CHECK_EQ(x_bf16.dim(), 2);
  CHECK_EQ(x_bf16.scalar_type(), torch::kBFloat16);
  const torch::Tensor xc = x_bf16.contiguous();
  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  CHECK_EQ(K % 8, 0);
  constexpr int64_t kSmallBlockThreads = 256;
  constexpr int64_t kWideBlockThreads = 512;
  constexpr int64_t kWideMaxVec8PerRow = kWideBlockThreads * 2;
  const int64_t M_pad = ((M + 15) / 16) * 16;
  c10::DeviceGuard guard(xc.device());
  torch::Tensor out_fp8 =
      torch::empty({M_pad, K}, xc.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor out_scale =
      torch::empty({M_pad, 1}, xc.options().dtype(torch::kFloat32));
  if (M_pad == 0) {
    return {std::move(out_fp8), std::move(out_scale)};
  }
  const auto stream = current_musa_stream(xc.device());
  const int64_t k8 = K >> 3;
  if (k8 > kSmallBlockThreads && k8 <= kWideMaxVec8PerRow) {
    bf16_to_rowwise_fp8_pad16_1pass_kernel<<<static_cast<uint32_t>(M_pad),
                                             kWideBlockThreads,
                                             0,
                                             stream>>>(
        xc.data_ptr<torch::BFloat16>(),
        out_fp8.data_ptr<c10::Float8_e4m3fn>(),
        out_scale.data_ptr<float>(),
        M,
        K);
  } else {
    mk_bf16_to_rowwise_fp8_pad16_kernel<<<static_cast<uint32_t>(M_pad),
                                          kSmallBlockThreads,
                                          0,
                                          stream>>>(
        xc.data_ptr<torch::BFloat16>(),
        out_fp8.data_ptr<c10::Float8_e4m3fn>(),
        out_scale.data_ptr<float>(),
        M,
        K);
  }
  check_musa_kernel_launch("v13_mk_bf16_to_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

namespace {

__global__ void __launch_bounds__(256) mk_swiglu_rowwise_fp8_pad16_kernel(
    const torch::BFloat16* __restrict__ gate_up,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t valid_rows,
    int64_t I,
    float limit) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = threadIdx.x;
  const int64_t i8 = I >> 3;
  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + row * I);
  if (row >= valid_rows) {
    if (tid == 0) {
      out_scale[row] = 1.0f;
    }
    const uint2 z = make_uint2(0u, 0u);
    for (int64_t c = tid; c < i8; c += 256) {
      dst8[c] = z;
    }
    return;
  }
  const uint4* g8 = reinterpret_cast<const uint4*>(gate_up + row * (2 * I));
  const uint4* u8 = reinterpret_cast<const uint4*>(gate_up + row * (2 * I) + I);
  if (i8 <= 512) {
    float act[16];
    float lmax = 0.0f;
    int n_chunks = 0;
    for (int64_t c = tid; c < i8; c += 256) {
      const uint4 gr = g8[c];
      const uint4 ur = u8[c];
      const torch::BFloat16* gb = reinterpret_cast<const torch::BFloat16*>(&gr);
      const torch::BFloat16* ub = reinterpret_cast<const torch::BFloat16*>(&ur);
      const int base = n_chunks * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float g = w5l_to_f32(gb[i]);
        float u = w5l_to_f32(ub[i]);
        if (limit > 0.0f) {
          g = fminf(g, limit);
          u = fminf(fmaxf(u, -limit), limit);
        }
        const float a = (g / (1.0f + expf(-g))) * u;
        act[base + i] = a;
        lmax = fmaxf(lmax, fabsf(a));
      }
      n_chunks++;
    }
    const float scale = fmaxf(mk_w2_block_max(lmax) / 448.0f, 1.0e-12f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) {
      out_scale[row] = scale;
    }
    int ch = 0;
    for (int64_t c = tid; c < i8; c += 256) {
      dst8[c] = mk_w2_pack8_fp8(act + ch * 8, inv_s);
      ch++;
    }
    return;
  }
  float lmax = 0.0f;
  for (int64_t c = tid; c < i8; c += 256) {
    const uint4 gr = g8[c];
    const uint4 ur = u8[c];
    const torch::BFloat16* gb = reinterpret_cast<const torch::BFloat16*>(&gr);
    const torch::BFloat16* ub = reinterpret_cast<const torch::BFloat16*>(&ur);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float g = w5l_to_f32(gb[i]);
      float u = w5l_to_f32(ub[i]);
      if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
      }
      const float a = (g / (1.0f + expf(-g))) * u;
      lmax = fmaxf(lmax, fabsf(a));
    }
  }
  const float scale = fmaxf(mk_w2_block_max(lmax) / 448.0f, 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) {
    out_scale[row] = scale;
  }
  for (int64_t c = tid; c < i8; c += 256) {
    const uint4 gr = g8[c];
    const uint4 ur = u8[c];
    const torch::BFloat16* gb = reinterpret_cast<const torch::BFloat16*>(&gr);
    const torch::BFloat16* ub = reinterpret_cast<const torch::BFloat16*>(&ur);
    float av[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float g = w5l_to_f32(gb[i]);
      float u = w5l_to_f32(ub[i]);
      if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
      }
      av[i] = (g / (1.0f + expf(-g))) * u;
    }
    dst8[c] = mk_w2_pack8_fp8(av, inv_s);
  }
}

__device__ __forceinline__ float block_max_var_warps(float v,
                                                     int32_t num_warps) {
  constexpr uint32_t kMask = 0xffffffffu;
#pragma unroll
  for (int32_t delta = 16; delta > 0; delta >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(kMask, v, delta));
  }
  __shared__ float s_max[16];
  const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (lane == 0) {
    s_max[warp] = v;
  }
  __syncthreads();
  float bmax = (lane < num_warps) ? s_max[lane] : 0.0f;
#pragma unroll
  for (int32_t delta = 8; delta > 0; delta >>= 1) {
    bmax = fmaxf(bmax, __shfl_xor_sync(kMask, bmax, delta));
  }
  if (threadIdx.x == 0) {
    s_max[0] = bmax;
  }
  __syncthreads();
  return s_max[0];
}

// Two-elements-per-thread SwiGLU + rowwise FP8 quant for small widths (e.g.
// TP8 shared expert I=288 -> 160 threads, 4x fewer serial exp/rcp per thread).
__global__ void __launch_bounds__(160)
    swiglu_rowwise_fp8_pad16_vec2_kernel(const torch::BFloat16* __restrict__ gu,
                                         c10::Float8_e4m3fn* __restrict__ out,
                                         float* __restrict__ out_scale,
                                         int64_t valid_rows,
                                         int32_t I,
                                         float limit) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t i2 = I >> 1;
  uint16_t* const dst2 = reinterpret_cast<uint16_t*>(out + row * I);
  if (row >= valid_rows) {
    if (tid == 0) {
      out_scale[row] = 1.0f;
    }
    if (tid < i2) {
      dst2[tid] = 0u;
    }
    return;
  }
  constexpr float kNegLog2E = -1.4426950408889634f;
  float a0 = 0.0f;
  float a1 = 0.0f;
  float lmax = 0.0f;
  if (tid < i2) {
    const int64_t row_off = row * (static_cast<int64_t>(I) * 2);
    const uint32_t g2 =
        __ldg(reinterpret_cast<const uint32_t*>(gu + row_off) + tid);
    const uint32_t u2 =
        __ldg(reinterpret_cast<const uint32_t*>(gu + row_off + I) + tid);
    float g0 = __uint_as_float(g2 << 16);
    float g1 = __uint_as_float(g2 & 0xffff0000u);
    float u0 = __uint_as_float(u2 << 16);
    float u1 = __uint_as_float(u2 & 0xffff0000u);
    if (limit > 0.0f) {
      g0 = fminf(g0, limit);
      g1 = fminf(g1, limit);
      u0 = fminf(fmaxf(u0, -limit), limit);
      u1 = fminf(fmaxf(u1, -limit), limit);
    }
    a0 = (g0 * __frcp_rn(1.0f + exp2f(g0 * kNegLog2E))) * u0;
    a1 = (g1 * __frcp_rn(1.0f + exp2f(g1 * kNegLog2E))) * u1;
    lmax = fmaxf(fabsf(a0), fabsf(a1));
  }
  constexpr uint32_t kMask = 0xffffffffu;
#pragma unroll
  for (int32_t d = 16; d > 0; d >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(kMask, lmax, d));
  }
  __shared__ float s_wmax[5];
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  if (lane == 0 && warp < 5) {
    s_wmax[warp] = lmax;
  }
  __syncthreads();
  const int32_t nwarps = static_cast<int32_t>(blockDim.x) >> 5;
  float bmax = 0.0f;
#pragma unroll
  for (int32_t w = 0; w < 5; ++w) {
    if (w < nwarps) {
      bmax = fmaxf(bmax, s_wmax[w]);
    }
  }
  const float scale = fmaxf(bmax * (1.0f / 448.0f), 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) {
    out_scale[row] = scale;
  }
  if (tid < i2) {
    dst2[tid] = static_cast<uint16_t>(__musa_cvt_float2_to_fp8x2(
        make_float2(a0 * inv_s, a1 * inv_s), __MT_SATFINITE, __MT_E4M3));
  }
}

// Single-iteration SwiGLU + rowwise FP8 quant for (I >> 3) <= 320 (e.g. I=2304
// -> 288 threads = 9 warps). Uses block_max_var_warps (s_max[16]) and avoids
// taking addresses of local uint4 temporaries.
__global__ void __launch_bounds__(320) swiglu_rowwise_fp8_pad16_1iter_kernel(
    const torch::BFloat16* __restrict__ gate_up,
    c10::Float8_e4m3fn* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t valid_rows,
    int64_t I,
    float limit) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t i8 = static_cast<int32_t>(I >> 3);
  uint2* const dst8 = reinterpret_cast<uint2*>(out_fp8 + row * I);
  if (row >= valid_rows) {
    if (tid == 0) {
      out_scale[row] = 1.0f;
    }
    if (tid < i8) {
      dst8[tid] = make_uint2(0u, 0u);
    }
    return;
  }
  float act[8];
  float lmax = 0.0f;
  if (tid < i8) {
    const uint4* const g8 =
        reinterpret_cast<const uint4*>(gate_up + row * (2 * I));
    const uint4* const u8 =
        reinterpret_cast<const uint4*>(gate_up + row * (2 * I) + I);
    const uint4 gr = __ldg(g8 + tid);
    const uint4 ur = __ldg(u8 + tid);
    const float g_vals[8] = {
        __uint_as_float(gr.x << 16),
        __uint_as_float(gr.x & 0xffff0000u),
        __uint_as_float(gr.y << 16),
        __uint_as_float(gr.y & 0xffff0000u),
        __uint_as_float(gr.z << 16),
        __uint_as_float(gr.z & 0xffff0000u),
        __uint_as_float(gr.w << 16),
        __uint_as_float(gr.w & 0xffff0000u),
    };
    const float u_vals[8] = {
        __uint_as_float(ur.x << 16),
        __uint_as_float(ur.x & 0xffff0000u),
        __uint_as_float(ur.y << 16),
        __uint_as_float(ur.y & 0xffff0000u),
        __uint_as_float(ur.z << 16),
        __uint_as_float(ur.z & 0xffff0000u),
        __uint_as_float(ur.w << 16),
        __uint_as_float(ur.w & 0xffff0000u),
    };
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      float g = g_vals[i];
      float u = u_vals[i];
      if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
      }
      const float a = (g / (1.0f + __expf(-g))) * u;
      act[i] = a;
      lmax = fmaxf(lmax, fabsf(a));
    }
  }
  const float scale = fmaxf(
      block_max_var_warps(lmax, static_cast<int32_t>(blockDim.x) >> 5) / 448.0f,
      1.0e-12f);
  if (tid == 0) {
    out_scale[row] = scale;
  }
  if (tid < i8) {
    dst8[tid] = mk_w2_pack8_fp8(act, 1.0f / scale);
  }
}

template <typename PosT>
__global__ void __launch_bounds__(256) mk_out_rope_transpose_bf16_pad16_kernel(
    const c10::BFloat16* __restrict__ input,  // [T, 64, 512]
    const PosT* __restrict__ positions,       // [T]
    const float* __restrict__ table,          // [table_rows, 64]
    c10::BFloat16* __restrict__ out_bf16,     // [8, T_pad, 4096]
    int64_t T,
    int64_t T_pad,
    int64_t table_rows) {
  const int64_t bid = static_cast<int64_t>(blockIdx.x);
  const int64_t g = bid / T_pad;
  const int64_t t = bid - g * T_pad;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  uint4* dst8 = reinterpret_cast<uint4*>(out_bf16 + (g * T_pad + t) * 4096);
  if (t >= T) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    dst8[tid] = z;
    dst8[tid + 256] = z;
    return;
  }

  const int64_t pos = static_cast<int64_t>(positions[t]);
  const float* tbl = table + ((pos >= 0 && pos < table_rows) ? pos : 0) * 64;
  const int64_t head = g * 8 + warp;
  const uint4* src8 =
      reinterpret_cast<const uint4*>(input + (t * 64 + head) * 512);
  uint4* dst_h8 = dst8 + warp * 64;

  dst_h8[lane] = src8[lane];
  uint4 r1 = src8[32 + lane];
  const int32_t col1_base = 256 + (lane << 3);
  if (col1_base >= 448) {
    const int32_t pair0 = (col1_base - 448) >> 1;
    c10::BFloat16* b1 = reinterpret_cast<c10::BFloat16*>(&r1);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float x = w5l_to_f32(b1[2 * p]);
      const float y = w5l_to_f32(b1[2 * p + 1]);
      const float c = tbl[pair0 + p];
      const float s = -tbl[32 + pair0 + p];
      b1[2 * p] = w5l_to_bf16(x * c - y * s);
      b1[2 * p + 1] = w5l_to_bf16(y * c + x * s);
    }
  }
  dst_h8[32 + lane] = r1;
}

struct MkGrpPtrs8 {
  const c10::BFloat16* p[8];
};

__global__ void __launch_bounds__(256)
    mk_grouped_ptrs_transpose_rowwise_fp8_pad16_kernel(
        MkGrpPtrs8 ptrs,
        c10::Float8_e4m3fn* __restrict__ out_fp8,  // [T_pad, 8192]
        float* __restrict__ out_scale,             // [T_pad]
        int64_t T,
        int64_t T_pad) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  uint2* dst8 = reinterpret_cast<uint2*>(out_fp8 + t * 8192);
  if (t >= T) {
    const uint2 z = make_uint2(0u, 0u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dst8[tid + j * 256] = z;
    }
    if (tid == 0) {
      out_scale[t] = 1.0f;
    }
    return;
  }

  const uint4* src8 = reinterpret_cast<const uint4*>(ptrs.p[warp] + t * 1024);
  float v[4][8];
  float local_max = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 r = src8[j * 32 + lane];
    const torch::BFloat16* b = reinterpret_cast<const torch::BFloat16*>(&r);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[j][i] = w5l_to_f32(b[i]);
      local_max = fmaxf(local_max, fabsf(v[j][i]));
    }
  }

  const float bmax = mk_w2_block_max(local_max);
  const float scale = fmaxf(bmax / 448.0f, 1.0e-12f);
  const float inv_s = 1.0f / scale;
  if (tid == 0) {
    out_scale[t] = scale;
  }

  uint2* dst_g8 = dst8 + warp * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    dst_g8[j * 32 + lane] = mk_w2_pack8_fp8(v[j], inv_s);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> v13_mk_swiglu_rowwise_fp8_pad16(
    const torch::Tensor& gate_up_bf16,
    int64_t valid_rows,
    double limit) {
  CHECK_EQ(gate_up_bf16.dim(), 2);
  const torch::Tensor gc = gate_up_bf16.contiguous();
  const int64_t I = gc.size(1) / 2;
  CHECK_EQ(I * 2, gc.size(1));
  CHECK_EQ(I % 8, 0);
  CHECK_LE(valid_rows, gc.size(0));
  constexpr int64_t kSwigluOneIterMaxVec8 = 320;
  const int64_t M_pad = ((valid_rows + 15) / 16) * 16;
  c10::DeviceGuard guard(gc.device());
  torch::Tensor out_fp8 =
      torch::empty({M_pad, I}, gc.options().dtype(torch::kFloat8_e4m3fn));
  torch::Tensor out_scale =
      torch::empty({M_pad, 1}, gc.options().dtype(torch::kFloat32));
  if (M_pad == 0) {
    return {std::move(out_fp8), std::move(out_scale)};
  }
  const auto stream = current_musa_stream(gc.device());
  const int64_t i8 = I >> 3;
  if ((I & 1) == 0 && I > 0 && I <= 320) {
    const int64_t i2 = I >> 1;
    const uint32_t threads = static_cast<uint32_t>(((i2 + 31) / 32) * 32);
    swiglu_rowwise_fp8_pad16_vec2_kernel<<<static_cast<uint32_t>(M_pad),
                                           threads,
                                           0,
                                           stream>>>(
        gc.data_ptr<torch::BFloat16>(),
        out_fp8.data_ptr<c10::Float8_e4m3fn>(),
        out_scale.data_ptr<float>(),
        valid_rows,
        static_cast<int32_t>(I),
        static_cast<float>(limit));
  } else if ((I & 7) == 0 && i8 > 0 && i8 <= kSwigluOneIterMaxVec8) {
    const uint32_t threads = static_cast<uint32_t>(((i8 + 31) / 32) * 32);
    swiglu_rowwise_fp8_pad16_1iter_kernel<<<static_cast<uint32_t>(M_pad),
                                            threads,
                                            0,
                                            stream>>>(
        gc.data_ptr<torch::BFloat16>(),
        out_fp8.data_ptr<c10::Float8_e4m3fn>(),
        out_scale.data_ptr<float>(),
        valid_rows,
        I,
        static_cast<float>(limit));
  } else {
    mk_swiglu_rowwise_fp8_pad16_kernel<<<static_cast<uint32_t>(M_pad),
                                         256,
                                         0,
                                         stream>>>(
        gc.data_ptr<torch::BFloat16>(),
        out_fp8.data_ptr<c10::Float8_e4m3fn>(),
        out_scale.data_ptr<float>(),
        valid_rows,
        I,
        static_cast<float>(limit));
  }
  check_musa_kernel_launch("v13_mk_swiglu_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

torch::Tensor v13_mk_out_rope_transpose_bf16_pad16(
    const torch::Tensor& attention,
    const torch::Tensor& positions,
    const torch::Tensor& table) {
  CHECK_EQ(attention.dim(), 3);
  CHECK_EQ(attention.size(1), 64);
  CHECK_EQ(attention.size(2), 512);
  CHECK_EQ(table.size(1), 64);
  const torch::Tensor ac = attention.contiguous();
  const torch::Tensor pc = positions.contiguous();
  const torch::Tensor tc = table.contiguous();
  const int64_t T = ac.size(0);
  const int64_t T_pad = ((T + 15) / 16) * 16;
  c10::DeviceGuard guard(ac.device());
  auto out = torch::empty({8, T_pad, 4096}, ac.options());
  if (T_pad == 0) {
    return out;
  }
  const auto stream = current_musa_stream(ac.device());
  const uint32_t grid = static_cast<uint32_t>(8 * T_pad);
  if (pc.scalar_type() == torch::kInt32) {
    mk_out_rope_transpose_bf16_pad16_kernel<int32_t>
        <<<grid, 256, 0, stream>>>(ac.data_ptr<c10::BFloat16>(),
                                   pc.data_ptr<int32_t>(),
                                   tc.data_ptr<float>(),
                                   out.data_ptr<c10::BFloat16>(),
                                   T,
                                   T_pad,
                                   tc.size(0));
  } else {
    mk_out_rope_transpose_bf16_pad16_kernel<int64_t>
        <<<grid, 256, 0, stream>>>(ac.data_ptr<c10::BFloat16>(),
                                   pc.data_ptr<int64_t>(),
                                   tc.data_ptr<float>(),
                                   out.data_ptr<c10::BFloat16>(),
                                   T,
                                   T_pad,
                                   tc.size(0));
  }
  check_musa_kernel_launch("v13_mk_out_rope_transpose_bf16_pad16");
  return out;
}

std::tuple<torch::Tensor, torch::Tensor>
v13_mk_grouped_transpose_rowwise_fp8_pad16(const torch::Tensor& low_grouped,
                                           int64_t valid_rows) {
  CHECK_EQ(low_grouped.dim(), 3);
  CHECK_EQ(low_grouped.size(0), 8);
  CHECK_EQ(low_grouped.size(2), 1024);
  const torch::Tensor lc = low_grouped.contiguous();
  const int64_t T_pad = lc.size(1);
  CHECK_EQ(T_pad % 16, 0);
  CHECK_LE(valid_rows, T_pad);
  c10::DeviceGuard guard(lc.device());
  MkGrpPtrs8 ptrs;
  const c10::BFloat16* base = lc.data_ptr<c10::BFloat16>();
  const int64_t group_stride = T_pad * 1024;
  for (int g = 0; g < 8; ++g) {
    ptrs.p[g] = base + static_cast<int64_t>(g) * group_stride;
  }
  auto out_fp8 =
      torch::empty({T_pad, 8192}, lc.options().dtype(torch::kFloat8_e4m3fn));
  auto out_scale =
      torch::empty({T_pad, 1}, lc.options().dtype(torch::kFloat32));
  if (T_pad == 0) {
    return {std::move(out_fp8), std::move(out_scale)};
  }
  const auto stream = current_musa_stream(lc.device());
  mk_grouped_ptrs_transpose_rowwise_fp8_pad16_kernel<<<static_cast<uint32_t>(
                                                           T_pad),
                                                       256,
                                                       0,
                                                       stream>>>(
      ptrs,
      out_fp8.data_ptr<c10::Float8_e4m3fn>(),
      out_scale.data_ptr<float>(),
      valid_rows,
      T_pad);
  check_musa_kernel_launch("v13_mk_grouped_transpose_rowwise_fp8_pad16");
  return {std::move(out_fp8), std::move(out_scale)};
}

}  // namespace xllm::kernel::musa
