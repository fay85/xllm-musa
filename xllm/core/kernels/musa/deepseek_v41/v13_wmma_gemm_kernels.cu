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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <utility>

#include "core/kernels/musa/deepseek_v41/v13_musa_common.cuh"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_fp8_quant_utils.cuh"

namespace xllm::kernel::musa {

using namespace v13_detail;

namespace {

int32_t gate_mp_count(const c10::Device& device) {
  const int32_t index = device.index();
  thread_local int32_t cached_index = -1;
  thread_local int32_t cached_count = 0;
  if (cached_index != index || cached_count == 0) {
    int32_t count = 0;
    if (musaDeviceGetAttribute(&count, musaDevAttrMultiProcessorCount, index) !=
            musaSuccess ||
        count <= 0) {
      return 60;
    }
    cached_count = count;
    cached_index = index;
  }
  return cached_count;
}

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
    w9j_hw_fp8_n64_bf16_kernel(const uint8_t* __restrict__ A_fp8,
                               const float* __restrict__ A_sc,
                               const uint8_t* __restrict__ W_fp8,
                               const float* __restrict__ W_sc,
                               c10::BFloat16* __restrict__ O,
                               int32_t M,
                               int32_t N,
                               int32_t K) {
  const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 64;
  const int32_t m_base = static_cast<int32_t>(blockIdx.z) * TileM;
  const int32_t m_rem = min(TileM, M - m_base);
  if (m_rem <= 0) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t k_blks = K >> 5;
  const float* w_sc_row0 = W_sc + static_cast<int64_t>(n_base >> 5) * k_blks;
  const float* w_sc_row1 = w_sc_row0 + k_blks;
  const int32_t r_in16 = lane >> 3;
  const int32_t col8 = lane & 7;

  float acc0[NumM16][8], acc1[NumM16][8], acc2[NumM16][8], acc3[NumM16][8];
#pragma unroll
  for (int m = 0; m < NumM16; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[m][i] = 0.0f;
      acc1[m][i] = 0.0f;
      acc2[m][i] = 0.0f;
      acc3[m][i] = 0.0f;
    }
  }
  const int32_t zero_c[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int32_t ks = warp; ks < k_blks; ks += Warps) {
    const float sw0 = __ldg(w_sc_row0 + ks);
    const float sw1 = __ldg(w_sc_row1 + ks);
    int32_t fb0[4], fb1[4], fb2[4], fb3[4];
    w6m_ld_16x32_e4m3(
        fb0, W_fp8 + static_cast<int64_t>(n_base + 0) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(
        fb1, W_fp8 + static_cast<int64_t>(n_base + 16) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(
        fb2, W_fp8 + static_cast<int64_t>(n_base + 32) * K + ks * 32, K);
    w6m_ld_16x32_e4m3(
        fb3, W_fp8 + static_cast<int64_t>(n_base + 48) * K + ks * 32, K);
#pragma unroll
    for (int m = 0; m < NumM16; ++m) {
      int32_t fa[4], td[8];
      w6m_ld_16x32_e4m3(
          fa, A_fp8 + static_cast<int64_t>(m_base + m * 16) * K + ks * 32, K);
      const int32_t mr = m_base + m * 16 + r_in16;
      const float a0 = __ldg(A_sc + (mr + 0) * k_blks + ks);
      const float a1 = __ldg(A_sc + (mr + 4) * k_blks + ks);
      const float a2 = __ldg(A_sc + (mr + 8) * k_blks + ks);
      const float a3 = __ldg(A_sc + (mr + 12) * k_blks + ks);
      const float s00 = sw0 * a0, s01 = sw0 * a1, s02 = sw0 * a2,
                  s03 = sw0 * a3;
      const float s10 = sw1 * a0, s11 = sw1 * a1, s12 = sw1 * a2,
                  s13 = sw1 * a3;

      w6m_mma_e4m3_m16n16k32(td, fa, fb0, zero_c);
      acc0[m][0] += __int_as_float(td[0]) * s00;
      acc0[m][1] += __int_as_float(td[1]) * s00;
      acc0[m][2] += __int_as_float(td[2]) * s01;
      acc0[m][3] += __int_as_float(td[3]) * s01;
      acc0[m][4] += __int_as_float(td[4]) * s02;
      acc0[m][5] += __int_as_float(td[5]) * s02;
      acc0[m][6] += __int_as_float(td[6]) * s03;
      acc0[m][7] += __int_as_float(td[7]) * s03;

      w6m_mma_e4m3_m16n16k32(td, fa, fb1, zero_c);
      acc1[m][0] += __int_as_float(td[0]) * s00;
      acc1[m][1] += __int_as_float(td[1]) * s00;
      acc1[m][2] += __int_as_float(td[2]) * s01;
      acc1[m][3] += __int_as_float(td[3]) * s01;
      acc1[m][4] += __int_as_float(td[4]) * s02;
      acc1[m][5] += __int_as_float(td[5]) * s02;
      acc1[m][6] += __int_as_float(td[6]) * s03;
      acc1[m][7] += __int_as_float(td[7]) * s03;

      w6m_mma_e4m3_m16n16k32(td, fa, fb2, zero_c);
      acc2[m][0] += __int_as_float(td[0]) * s10;
      acc2[m][1] += __int_as_float(td[1]) * s10;
      acc2[m][2] += __int_as_float(td[2]) * s11;
      acc2[m][3] += __int_as_float(td[3]) * s11;
      acc2[m][4] += __int_as_float(td[4]) * s12;
      acc2[m][5] += __int_as_float(td[5]) * s12;
      acc2[m][6] += __int_as_float(td[6]) * s13;
      acc2[m][7] += __int_as_float(td[7]) * s13;

      w6m_mma_e4m3_m16n16k32(td, fa, fb3, zero_c);
      acc3[m][0] += __int_as_float(td[0]) * s10;
      acc3[m][1] += __int_as_float(td[1]) * s10;
      acc3[m][2] += __int_as_float(td[2]) * s11;
      acc3[m][3] += __int_as_float(td[3]) * s11;
      acc3[m][4] += __int_as_float(td[4]) * s12;
      acc3[m][5] += __int_as_float(td[5]) * s12;
      acc3[m][6] += __int_as_float(td[6]) * s13;
      acc3[m][7] += __int_as_float(td[7]) * s13;
    }
  }

  __shared__ float s_out[Warps][TileM][64];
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
        s_out[warp][r][col8 + 32] = acc2[m][p * 2];
        s_out[warp][r][col8 + 40] = acc2[m][p * 2 + 1];
        s_out[warp][r][col8 + 48] = acc3[m][p * 2];
        s_out[warp][r][col8 + 56] = acc3[m][p * 2 + 1];
      }
    }
  }
  __syncthreads();
  for (int32_t idx = tid; idx < m_rem * 64; idx += Warps * 32) {
    const int32_t r = idx >> 6;
    const int32_t c = idx & 63;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) s += s_out[w][r][c];
    O[static_cast<int64_t>(m_base + r) * N + n_base + c] = w5l_to_bf16(s);
  }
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
  if (mp_count >= 60) {
    return 10;
  }
  return requested == -2 ? 9 : 4;
}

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

  static const int w6r_gate_sk = []() {
    const char* e = std::getenv("XLLM_DSV41_W6R_GATE_PAR_SPLITK");
    return (e && e[0]) ? std::atoi(e) : 0;
  }();
  torch::Tensor weights = torch::empty({M, 6}, f32_opts);
  torch::Tensor indices = torch::empty({M, 6}, i64_opts);
  const bool has_vis = vision_bias.defined() && input_ids.defined();
  const torch::Tensor vbc =
      has_vis ? vision_bias.contiguous() : torch::Tensor{};
  const torch::Tensor idc = has_vis ? input_ids.contiguous() : torch::Tensor{};
  const float* vb_ptr = has_vis ? vbc.data_ptr<float>() : nullptr;
  const float fscale = static_cast<float>(scale);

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
  const int32_t split_k =
      w6r_gate_sk < 0
          ? v13_gate_split_k(w6r_gate_sk, gate_mp_count(xc.device()))
          : w6r_gate_sk;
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
  static const bool w9j_n64_ob = []() {
    const char* e = std::getenv("XLLM_DSV41_W9J_FP8_N64");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (w9j_n64_ob && (N % 64) == 0) {
    if (M <= 16) {
      w9j_hw_fp8_n64_bf16_kernel<4, 1, 16>
          <<<dim3(static_cast<uint32_t>(N / 64), 1u, 1u), 128, 0, stream>>>(
              a_ptr,
              as_ptr,
              w_ptr,
              ws_ptr,
              o_ptr,
              static_cast<int32_t>(M),
              static_cast<int32_t>(N),
              static_cast<int32_t>(K));
    } else if (M <= 24) {
      w9j_hw_fp8_n64_bf16_kernel<4, 2, 24>
          <<<dim3(static_cast<uint32_t>(N / 64), 1u, 1u), 128, 0, stream>>>(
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
      w9j_hw_fp8_n64_bf16_kernel<4, 2, 32>
          <<<dim3(static_cast<uint32_t>(N / 64), 1u, gz), 128, 0, stream>>>(
              a_ptr,
              as_ptr,
              w_ptr,
              ws_ptr,
              o_ptr,
              static_cast<int32_t>(M),
              static_cast<int32_t>(N),
              static_cast<int32_t>(K));
    }
  } else if (M <= 16) {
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

}  // namespace xllm::kernel::musa
