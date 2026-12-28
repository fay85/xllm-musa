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
#include <c10/cuda/CUDAGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/kernels/musa/dit_ipc.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kDitIpcMaxRanks = 8;
constexpr int32_t kHeadDim = 128;
constexpr int32_t kMaxHeads = 32;
constexpr int32_t kPairsPerHead = kHeadDim / 2;
constexpr int32_t kVecU4PerHead = kHeadDim / 8;
constexpr int32_t kQkvTileTokens = 32;
constexpr int64_t kQkvFusedBarrierMaxSLoc = 128;

struct alignas(128) DitIpcSignal final {
  alignas(128) uint32_t arrive[4];
  alignas(128) uint32_t peer_flag[4][kDitIpcMaxRanks];
  alignas(128) uint32_t flag[4];
};
static_assert(sizeof(DitIpcSignal) <= 65536,
              "DitIpcSignal exceeds 64 KiB allocation budget");

struct DitIpcWritePeers final {
  __mt_bfloat16* staging[kDitIpcMaxRanks];
};

struct DitIpcSignalPeers final {
  DitIpcSignal* signals[kDitIpcMaxRanks];
};

using Bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));

union Bf16x8Box {
  Bf16x8 bv;
  uint4 uv;
};

__device__ __forceinline__ uint32_t poll_u32_no_cfi(uint32_t* ptr) {
#if defined(__MUSA_ARCH__)
  return volatile_load(ptr, VOLATILE_STRATEGY::NO_CFI);
#else
  return volatile_load(ptr);
#endif
}

__device__ __forceinline__ void store_u4_wt(uint4* dst, uint4 val) {
#if defined(__MUSA_ARCH__)
  __stwt(dst, val);
#else
  *dst = val;
#endif
}

__device__ __forceinline__ uint4 load_u4_cv(const uint4* src) {
#if defined(__MUSA_ARCH__)
  return __ldcv(src);
#else
  return *src;
#endif
}

template <int32_t P, bool ReleaseFlush>
__global__ void __launch_bounds__(128, 1)
    sep_1cta_barrier_kernel(DitIpcSignalPeers sigs,
                            int32_t rank,
                            int32_t phase) {
  // Explicit release ordering before publishing peer_flag.
  __threadfence_system();
  if constexpr (ReleaseFlush) {
    if (threadIdx.x == 0) {
      flushInv_byp();
    }
  }
  __syncthreads();
  DitIpcSignal* self_sg = sigs.signals[rank];
  const uint32_t flag = poll_u32_no_cfi(&self_sg->flag[phase]) + 1u;
  if (static_cast<int32_t>(threadIdx.x) < P) {
    volatile_store(flag, &sigs.signals[threadIdx.x]->peer_flag[phase][rank]);
    while (static_cast<int32_t>(
               poll_u32_no_cfi(&self_sg->peer_flag[phase][threadIdx.x]) -
               flag) < 0) {
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    // Acquire flush: invalidate local cache once after all peers arrive so
    // subsequent consumer kernels (MATE/muDNN) see fresh reused staging slots.
    flushInv_byp();
    volatile_store(flag, &self_sg->flag[phase]);
  }
}

template <int32_t P>
__device__ __forceinline__ void
leader_barrier_end(const DitIpcSignalPeers& sigs, int32_t rank, int32_t phase) {
  // Release: fence every thread's writes before the CTA barrier so thread 0
  // cannot advance arrive before other warps' stores become system-visible.
  __threadfence_system();
  __syncthreads();
  DitIpcSignal* self_sg = sigs.signals[rank];
  __shared__ uint32_t s_last;
  if (threadIdx.x == 0) {
    const uint32_t arrived = atomicAdd(&self_sg->arrive[phase], 1u) + 1u;
    s_last = (arrived == gridDim.x) ? 1u : 0u;
  }
  __syncthreads();
  if (s_last != 0u && threadIdx.x < 32) {
    const uint32_t flag = poll_u32_no_cfi(&self_sg->flag[phase]) + 1u;
    if (static_cast<int32_t>(threadIdx.x) < P) {
      volatile_store(flag, &sigs.signals[threadIdx.x]->peer_flag[phase][rank]);
      while (static_cast<int32_t>(
                 poll_u32_no_cfi(&self_sg->peer_flag[phase][threadIdx.x]) -
                 flag) < 0) {
      }
    }
    __syncwarp();
    if (threadIdx.x == 0) {
      // Acquire: invalidate local cache once after all peers arrive so
      // subsequent consumer kernels see fresh reused staging slots.
      flushInv_byp();
      volatile_store(flag, &self_sg->flag[phase]);
      atomicExch(&self_sg->arrive[phase], 0u);
    }
  }
}

// Token-tiled single-peer contiguous write-through QKV + QK-RMSNorm +
// interleaved RoPE direct push, with local prefix K/V copy folded into the
// same grid.
template <int32_t P, int32_t HLocStatic, int32_t TileT, bool FusedBar>
__global__ void __launch_bounds__(256, 4) sp_direct_push_qkv_v2_kernel(
    const __mt_bfloat16* __restrict__ projected,
    const __mt_bfloat16* __restrict__ q_norm_weight,
    const __mt_bfloat16* __restrict__ k_norm_weight,
    const float* __restrict__ cosine,
    const float* __restrict__ sine,
    const uint4* __restrict__ k_prefix_src,
    const uint4* __restrict__ v_prefix_src,
    DitIpcWritePeers peer_qkv_base,
    DitIpcSignalPeers sigs,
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
  const int32_t h_loc = (HLocStatic > 0) ? HLocStatic : h_loc_arg;
  const int32_t heads_per_peer = 3 * h_loc;
  const int32_t hw = static_cast<int32_t>(threadIdx.x) >> 4;
  const int32_t lane16 = static_cast<int32_t>(threadIdx.x) & 15;
  const uint32_t half_mask = ((hw & 1) != 0) ? 0xffff0000u : 0x0000ffffu;

  const int64_t n_t_tiles = (s_loc + TileT - 1) / TileT;
  const int64_t qkv_tiles =
      n_t_tiles * static_cast<int64_t>(heads_per_peer) * P;
  const int64_t pfx_per_head_u4 = prefix * kVecU4PerHead;
  const int64_t pfx_total_u4 = static_cast<int64_t>(h_loc) * pfx_per_head_u4;
  const int64_t pfx_tiles = (pfx_total_u4 + 255) / 256;
  const int64_t total_work = qkv_tiles + pfx_tiles;

  const int64_t src_token_stride =
      static_cast<int64_t>(3) * num_heads * kHeadDim;
  const int64_t kind_stride = static_cast<int64_t>(num_heads) * kHeadDim;

  for (int64_t w = static_cast<int64_t>(blockIdx.x); w < total_work;
       w += static_cast<int64_t>(gridDim.x)) {
    if (w >= qkv_tiles) {
      const int64_t p_tile = w - qkv_tiles;
      const int64_t idx = p_tile * 256 + static_cast<int64_t>(threadIdx.x);
      if (idx < pfx_total_u4) {
        const int64_t h = idx / pfx_per_head_u4;
        const int64_t rem = idx - h * pfx_per_head_u4;
        const int64_t t = rem >> 4;
        const int64_t vec = rem & 15;
        const int64_t src_off = (h * prefix + t) * kVecU4PerHead + vec;
        const int64_t dst_off = (h * kv_len + t) * kVecU4PerHead + vec;
        __mt_bfloat16* local_qkv = peer_qkv_base.staging[rank];
        uint4* k_dst = reinterpret_cast<uint4*>(local_qkv + k_rel_bf16);
        uint4* v_dst = reinterpret_cast<uint4*>(local_qkv + v_rel_bf16);
        k_dst[dst_off] = k_prefix_src[src_off];
        v_dst[dst_off] = v_prefix_src[src_off];
      }
      continue;
    }

    const int32_t p_idx = static_cast<int32_t>(w % P);
    const int64_t rem1 = w / P;
    const int32_t kh = static_cast<int32_t>(rem1 % heads_per_peer);
    const int64_t t_tile = rem1 / heads_per_peer;

    const int32_t dst_rank = (rank + 1 + p_idx) % P;
    const int32_t kind = kh / h_loc;
    const int32_t local_h = kh - kind * h_loc;
    const int32_t head = dst_rank * h_loc + local_h;

    __mt_bfloat16* peer_base = peer_qkv_base.staging[dst_rank];
    const int64_t s_start = t_tile * TileT;
    const int64_t dst_head_base =
        (kind == 0) ? (static_cast<int64_t>(local_h) * s_tot +
                       static_cast<int64_t>(rank) * s_loc) *
                          kHeadDim
                    : ((kind == 1 ? k_rel_bf16 : v_rel_bf16) +
                       (static_cast<int64_t>(local_h) * kv_len + prefix +
                        static_cast<int64_t>(rank) * s_loc) *
                           kHeadDim);
    const int64_t src_head_off = static_cast<int64_t>(kind) * kind_stride +
                                 static_cast<int64_t>(head) * kHeadDim;

    if (kind == 2) {
      for (int32_t t = hw; t < TileT; t += 16) {
        const int64_t s = s_start + t;
        if (s < s_loc) {
          const Bf16x8 raw = reinterpret_cast<const Bf16x8*>(
              projected + s * src_token_stride + src_head_off)[lane16];
          Bf16x8Box box;
          box.bv = raw;
          store_u4_wt(reinterpret_cast<uint4*>(peer_base + dst_head_base +
                                               s * kHeadDim) +
                          lane16,
                      box.uv);
        }
      }
    } else {
      const __mt_bfloat16* w_ptr = (kind == 0) ? q_norm_weight : k_norm_weight;
      const F32x8 wv = __builtin_convertvector(
          reinterpret_cast<const Bf16x8*>(w_ptr)[lane16], F32x8);
      for (int32_t t = hw; t < TileT; t += 16) {
        const int64_t s = s_start + t;
        if (s < s_loc) {
          const Bf16x8 raw = reinterpret_cast<const Bf16x8*>(
              projected + s * src_token_stride + src_head_off)[lane16];
          const F32x8 fv = __builtin_convertvector(raw, F32x8);
          float sq = fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2] +
                     fv[3] * fv[3] + fv[4] * fv[4] + fv[5] * fv[5] +
                     fv[6] * fv[6] + fv[7] * fv[7];
#pragma unroll
          for (int32_t off = 8; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(half_mask, sq, off, 16);
          }
          const float mean_sq = sq * (1.0f / 128.0f);
          const float inv_rms = isinf(mean_sq) ? 0.0f : rsqrtf(mean_sq + eps);
          // Match the two BF16 rounding points in _RmsNorm before FP32 RoPE.
          const Bf16x8 norm_bf16 =
              __builtin_convertvector(fv * inv_rms, Bf16x8);
          const F32x8 norm_f = __builtin_convertvector(norm_bf16, F32x8);
          const Bf16x8 scaled_bf16 =
              __builtin_convertvector(norm_f * wv, Bf16x8);
          const F32x8 rv = __builtin_convertvector(scaled_bf16, F32x8);
          const float4 c = reinterpret_cast<const float4*>(
              cosine + s * kPairsPerHead)[lane16];
          const float4 sn =
              reinterpret_cast<const float4*>(sine + s * kPairsPerHead)[lane16];
          const F32x8 out_f = {
              __fsub_rn(__fmul_rn(rv[0], c.x), __fmul_rn(rv[1], sn.x)),
              __fadd_rn(__fmul_rn(rv[0], sn.x), __fmul_rn(rv[1], c.x)),
              __fsub_rn(__fmul_rn(rv[2], c.y), __fmul_rn(rv[3], sn.y)),
              __fadd_rn(__fmul_rn(rv[2], sn.y), __fmul_rn(rv[3], c.y)),
              __fsub_rn(__fmul_rn(rv[4], c.z), __fmul_rn(rv[5], sn.z)),
              __fadd_rn(__fmul_rn(rv[4], sn.z), __fmul_rn(rv[5], c.z)),
              __fsub_rn(__fmul_rn(rv[6], c.w), __fmul_rn(rv[7], sn.w)),
              __fadd_rn(__fmul_rn(rv[6], sn.w), __fmul_rn(rv[7], c.w)),
          };
          Bf16x8Box box;
          box.bv = __builtin_convertvector(out_f, Bf16x8);
          store_u4_wt(reinterpret_cast<uint4*>(peer_base + dst_head_base +
                                               s * kHeadDim) +
                          lane16,
                      box.uv);
        }
      }
    }
  }

  if constexpr (FusedBar) {
    leader_barrier_end<P>(sigs, rank, phase);
  }
}

// Peer-interleaved Direct BSHD Push V2 for h_loc == 4 (TP1xSP8: 1 KiB burst).
template <int32_t P, int32_t TileT, bool FusedBar, int32_t MinBlocks>
__global__ void __launch_bounds__(256, MinBlocks)
    sp_direct_push_attn_out_h4_kernel(const uint4* __restrict__ attn_out,
                                      DitIpcWritePeers peer_out_bshd,
                                      DitIpcSignalPeers sigs,
                                      int32_t rank,
                                      int64_t s_loc,
                                      int64_t stride_h_u4,
                                      int64_t stride_s_u4,
                                      int32_t phase) {
  const int32_t tok_in_wave = static_cast<int32_t>(threadIdx.x) >> 6;
  const int32_t within = static_cast<int32_t>(threadIdx.x) & 63;
  const int32_t h = within >> 4;
  const int32_t vec_lane = within & 15;

  const int64_t n_t_tiles = (s_loc + TileT - 1) / TileT;
  const int64_t total_work = n_t_tiles * P;
  constexpr int64_t kTotalHeads = static_cast<int64_t>(P) * 4;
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
        store_u4_wt(
            &peer_out[(s * kTotalHeads + global_h) * kVecU4PerHead + vec_lane],
            val);
      }
    }
  }

  if constexpr (FusedBar) {
    leader_barrier_end<P>(sigs, rank, phase);
  }
}

// Peer-interleaved Direct BSHD Push V2 for h_loc == 8 (CFG2xSP4: 2 KiB burst).
template <int32_t P, int32_t TileT, bool FusedBar, int32_t MinBlocks>
__global__ void __launch_bounds__(256, MinBlocks)
    sp_direct_push_attn_out_h8_kernel(const uint4* __restrict__ attn_out,
                                      DitIpcWritePeers peer_out_bshd,
                                      DitIpcSignalPeers sigs,
                                      int32_t rank,
                                      int64_t s_loc,
                                      int64_t stride_h_u4,
                                      int64_t stride_s_u4,
                                      int32_t phase) {
  const int32_t tok_in_wave = static_cast<int32_t>(threadIdx.x) >> 7;
  const int32_t within = static_cast<int32_t>(threadIdx.x) & 127;
  const int32_t h = within >> 4;
  const int32_t vec_lane = within & 15;

  const int64_t n_t_tiles = (s_loc + TileT - 1) / TileT;
  const int64_t total_work = n_t_tiles * P;
  constexpr int64_t kTotalHeads = static_cast<int64_t>(P) * 8;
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
        store_u4_wt(
            &peer_out[(s * kTotalHeads + global_h) * kVecU4PerHead + vec_lane],
            val);
      }
    }
  }

  if constexpr (FusedBar) {
    leader_barrier_end<P>(sigs, rank, phase);
  }
}

// Generic peer-interleaved Direct BSHD Push V2 for arbitrary h_loc.
template <int32_t P>
__global__ void __launch_bounds__(256, 4)
    sp_direct_push_attn_out_generic_kernel(const uint4* __restrict__ attn_out,
                                           DitIpcWritePeers peer_out_bshd,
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
    if (s >= s_loc) {
      continue;
    }
    const int32_t dst_rank = (rank + 1 + p_idx) % P;
    const int64_t s_global = static_cast<int64_t>(dst_rank) * s_loc + s;
    const int64_t global_h = static_cast<int64_t>(rank) * h_loc + h;
    const uint4 val = attn_out[static_cast<int64_t>(h) * stride_h_u4 +
                               s_global * stride_s_u4 + vec_lane];
    store_u4_wt(&reinterpret_cast<uint4*>(peer_out_bshd.staging[dst_rank])
                    [(s * total_heads + global_h) * kVecU4PerHead + vec_lane],
                val);
  }
}

// 1-CTA 2-rank CFG direct IPC exchange + BF16 CFG combine + FP32 Euler step.
// Uses double-buffered data and signal slots (flag & 1u) with wrap-safe
// monotonic polling so a fast rank entering step k+1 cannot overwrite step k.
__global__ void __launch_bounds__(512, 1)
    cfg_ipc_combine_euler_bf16_kernel(const uint4* __restrict__ sample,
                                      const uint4* __restrict__ local_noise,
                                      const float* __restrict__ delta_sigma,
                                      uint4* __restrict__ peer_staging,
                                      const uint4* __restrict__ local_staging,
                                      uint4* __restrict__ out,
                                      DitIpcSignal* __restrict__ self_sg,
                                      DitIpcSignal* __restrict__ peer_sg,
                                      int32_t rank,
                                      int64_t numel_u4,
                                      int64_t slot_u4_stride,
                                      float cfg_scale) {
  __shared__ uint32_t s_flag;
  if (threadIdx.x == 0) {
    s_flag = poll_u32_no_cfi(&self_sg->flag[0]) + 1u;
  }
  __syncthreads();
  const uint32_t flag = s_flag;
  const uint32_t sig_slot = flag & 1u;
  const int64_t slot_off = static_cast<int64_t>(sig_slot) * slot_u4_stride;
  uint4* dst_peer = peer_staging + slot_off;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < numel_u4;
       i += static_cast<int64_t>(blockDim.x)) {
    store_u4_wt(&dst_peer[i], local_noise[i]);
  }
  // Align with dsv41 kSystemFence + __ldcv contract: fence all threads'
  // write-through stores before CTA sync and peer_flag publish.
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const int32_t peer = 1 - rank;
    volatile_store(flag, &peer_sg->peer_flag[sig_slot][rank]);
    while (static_cast<int32_t>(
               poll_u32_no_cfi(&self_sg->peer_flag[sig_slot][peer]) - flag) <
           0) {
    }
    volatile_store(flag, &self_sg->flag[0]);
  }
  __syncthreads();
  const uint4* src_local = local_staging + slot_off;
  // Match PyTorch 0-D FP32 dt * BF16 noise promotion (BF16 product) -> FP32
  // add.
  const float cfg_scale_bf16 = __bfloat162float(__float2bfloat16(cfg_scale));
  const float dt_bf16 = __bfloat162float(__float2bfloat16(delta_sigma[0]));
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < numel_u4;
       i += static_cast<int64_t>(blockDim.x)) {
    const uint4 u_loc = local_noise[i];
    const uint4 u_rem = load_u4_cv(&src_local[i]);
    const uint4 u_s = sample[i];
    const Bf16x8 v_pos =
        *reinterpret_cast<const Bf16x8*>(rank == 0 ? &u_loc : &u_rem);
    const Bf16x8 v_neg =
        *reinterpret_cast<const Bf16x8*>(rank == 0 ? &u_rem : &u_loc);
    const F32x8 fp = __builtin_convertvector(v_pos, F32x8);
    const F32x8 fn = __builtin_convertvector(v_neg, F32x8);
    const F32x8 fs =
        __builtin_convertvector(*reinterpret_cast<const Bf16x8*>(&u_s), F32x8);
    // Explicit non-FMA per-lane rounding matching base FlowMatch & Triton
    // eager.
    F32x8 nxt_f32;
#pragma unroll
    for (int32_t k = 0; k < 8; ++k) {
      const float diff =
          __bfloat162float(__float2bfloat16(__fsub_rn(fp[k], fn[k])));
      const float scaled =
          __bfloat162float(__float2bfloat16(__fmul_rn(cfg_scale_bf16, diff)));
      const float comb =
          __bfloat162float(__float2bfloat16(__fadd_rn(fn[k], scaled)));
      const float prod =
          __bfloat162float(__float2bfloat16(__fmul_rn(dt_bf16, comb)));
      nxt_f32[k] = __fadd_rn(fs[k], prod);
    }
    Bf16x8Box box;
    box.bv = __builtin_convertvector(nxt_f32, Bf16x8);
    out[i] = box.uv;
  }
}

void check_ptr_16b_aligned(const void* ptr, const char* name) {
  CHECK_EQ(reinterpret_cast<uintptr_t>(ptr) % 16, 0u)
      << name << " must be 16-byte aligned";
}

DitIpcWritePeers parse_peer_staging(const torch::Tensor& peer_staging,
                                    int32_t world_size,
                                    int64_t byte_offset) {
  CHECK(peer_staging.device().type() == torch::kCPU &&
        peer_staging.scalar_type() == torch::kInt64);
  CHECK(peer_staging.is_contiguous() &&
        peer_staging.numel() == kDitIpcMaxRanks);
  CHECK(byte_offset >= 0 && byte_offset % 16 == 0);
  DitIpcWritePeers peers{};
  const int64_t* ptrs = peer_staging.data_ptr<int64_t>();
  for (int32_t i = 0; i < world_size; ++i) {
    CHECK(ptrs[i] != 0 && ptrs[i] % 16 == 0);
    peers.staging[i] = reinterpret_cast<__mt_bfloat16*>(
        reinterpret_cast<uint8_t*>(ptrs[i]) + byte_offset);
  }
  return peers;
}

DitIpcSignalPeers parse_peer_signals(const torch::Tensor& peer_signals,
                                     int32_t world_size) {
  CHECK(peer_signals.device().type() == torch::kCPU &&
        peer_signals.scalar_type() == torch::kInt64);
  CHECK(peer_signals.is_contiguous() &&
        peer_signals.numel() == kDitIpcMaxRanks);
  DitIpcSignalPeers sigs{};
  const int64_t* ptrs = peer_signals.data_ptr<int64_t>();
  for (int32_t i = 0; i < world_size; ++i) {
    CHECK(ptrs[i] != 0 && ptrs[i] % alignof(DitIpcSignal) == 0);
    sigs.signals[i] = reinterpret_cast<DitIpcSignal*>(ptrs[i]);
  }
  return sigs;
}

template <int32_t P, int32_t HLocStatic, bool FusedBar>
void launch_qkv_v2_kernel(uint32_t grid,
                          const __mt_bfloat16* proj_ptr,
                          const __mt_bfloat16* qw_ptr,
                          const __mt_bfloat16* kw_ptr,
                          const float* cos_ptr,
                          const float* sin_ptr,
                          const uint4* k_pfx_ptr,
                          const uint4* v_pfx_ptr,
                          const DitIpcWritePeers& peer_dst,
                          const DitIpcSignalPeers& sigs,
                          int32_t rank,
                          int32_t num_heads,
                          int32_t h_loc,
                          int64_t s_loc,
                          int64_t s_tot,
                          int64_t kv_len,
                          int64_t prefix,
                          int64_t k_rel_bf16,
                          int64_t v_rel_bf16,
                          float eps,
                          int32_t phase,
                          musaStream_t stream) {
  sp_direct_push_qkv_v2_kernel<P, HLocStatic, kQkvTileTokens, FusedBar>
      <<<grid, /*threads=*/256, /*shared_mem=*/0, stream>>>(proj_ptr,
                                                            qw_ptr,
                                                            kw_ptr,
                                                            cos_ptr,
                                                            sin_ptr,
                                                            k_pfx_ptr,
                                                            v_pfx_ptr,
                                                            peer_dst,
                                                            sigs,
                                                            rank,
                                                            num_heads,
                                                            h_loc,
                                                            s_loc,
                                                            s_tot,
                                                            kv_len,
                                                            prefix,
                                                            k_rel_bf16,
                                                            v_rel_bf16,
                                                            eps,
                                                            phase);
}

template <int32_t P>
void launch_qkv_push_for_p(const __mt_bfloat16* proj_ptr,
                           const __mt_bfloat16* qw_ptr,
                           const __mt_bfloat16* kw_ptr,
                           const float* cos_ptr,
                           const float* sin_ptr,
                           const uint4* k_pfx_ptr,
                           const uint4* v_pfx_ptr,
                           const DitIpcWritePeers& peer_dst,
                           const DitIpcSignalPeers& sigs,
                           int32_t rank,
                           int32_t num_heads,
                           int32_t h_loc,
                           int64_t s_loc,
                           int64_t s_tot,
                           int64_t kv_len,
                           int64_t prefix,
                           int64_t k_rel_bf16,
                           int64_t v_rel_bf16,
                           float eps,
                           int32_t phase,
                           bool need_post_flush,
                           musaStream_t stream) {
  const int64_t qkv_tiles = ((s_loc + kQkvTileTokens - 1) / kQkvTileTokens) *
                            static_cast<int64_t>(3 * h_loc) * P;
  const int64_t pfx_tiles =
      (static_cast<int64_t>(h_loc) * prefix * kVecU4PerHead + 255) / 256;
  const int64_t total_work = qkv_tiles + pfx_tiles;
  const bool use_fused =
      !need_post_flush && s_loc <= kQkvFusedBarrierMaxSLoc && total_work > 0;
  const uint32_t grid =
      static_cast<uint32_t>(use_fused ? std::min<int64_t>(total_work, 240)
                                      : std::min<int64_t>(total_work, 4096));

  if (use_fused) {
    if (h_loc == 4) {
      launch_qkv_v2_kernel<P, /*HLocStatic=*/4, /*FusedBar=*/true>(grid,
                                                                   proj_ptr,
                                                                   qw_ptr,
                                                                   kw_ptr,
                                                                   cos_ptr,
                                                                   sin_ptr,
                                                                   k_pfx_ptr,
                                                                   v_pfx_ptr,
                                                                   peer_dst,
                                                                   sigs,
                                                                   rank,
                                                                   num_heads,
                                                                   h_loc,
                                                                   s_loc,
                                                                   s_tot,
                                                                   kv_len,
                                                                   prefix,
                                                                   k_rel_bf16,
                                                                   v_rel_bf16,
                                                                   eps,
                                                                   phase,
                                                                   stream);
    } else if (h_loc == 8) {
      launch_qkv_v2_kernel<P, /*HLocStatic=*/8, /*FusedBar=*/true>(grid,
                                                                   proj_ptr,
                                                                   qw_ptr,
                                                                   kw_ptr,
                                                                   cos_ptr,
                                                                   sin_ptr,
                                                                   k_pfx_ptr,
                                                                   v_pfx_ptr,
                                                                   peer_dst,
                                                                   sigs,
                                                                   rank,
                                                                   num_heads,
                                                                   h_loc,
                                                                   s_loc,
                                                                   s_tot,
                                                                   kv_len,
                                                                   prefix,
                                                                   k_rel_bf16,
                                                                   v_rel_bf16,
                                                                   eps,
                                                                   phase,
                                                                   stream);
    } else {
      launch_qkv_v2_kernel<P, /*HLocStatic=*/0, /*FusedBar=*/true>(grid,
                                                                   proj_ptr,
                                                                   qw_ptr,
                                                                   kw_ptr,
                                                                   cos_ptr,
                                                                   sin_ptr,
                                                                   k_pfx_ptr,
                                                                   v_pfx_ptr,
                                                                   peer_dst,
                                                                   sigs,
                                                                   rank,
                                                                   num_heads,
                                                                   h_loc,
                                                                   s_loc,
                                                                   s_tot,
                                                                   kv_len,
                                                                   prefix,
                                                                   k_rel_bf16,
                                                                   v_rel_bf16,
                                                                   eps,
                                                                   phase,
                                                                   stream);
    }
  } else {
    if (h_loc == 4) {
      launch_qkv_v2_kernel<P, /*HLocStatic=*/4, /*FusedBar=*/false>(grid,
                                                                    proj_ptr,
                                                                    qw_ptr,
                                                                    kw_ptr,
                                                                    cos_ptr,
                                                                    sin_ptr,
                                                                    k_pfx_ptr,
                                                                    v_pfx_ptr,
                                                                    peer_dst,
                                                                    sigs,
                                                                    rank,
                                                                    num_heads,
                                                                    h_loc,
                                                                    s_loc,
                                                                    s_tot,
                                                                    kv_len,
                                                                    prefix,
                                                                    k_rel_bf16,
                                                                    v_rel_bf16,
                                                                    eps,
                                                                    phase,
                                                                    stream);
    } else if (h_loc == 8) {
      launch_qkv_v2_kernel<P, /*HLocStatic=*/8, /*FusedBar=*/false>(grid,
                                                                    proj_ptr,
                                                                    qw_ptr,
                                                                    kw_ptr,
                                                                    cos_ptr,
                                                                    sin_ptr,
                                                                    k_pfx_ptr,
                                                                    v_pfx_ptr,
                                                                    peer_dst,
                                                                    sigs,
                                                                    rank,
                                                                    num_heads,
                                                                    h_loc,
                                                                    s_loc,
                                                                    s_tot,
                                                                    kv_len,
                                                                    prefix,
                                                                    k_rel_bf16,
                                                                    v_rel_bf16,
                                                                    eps,
                                                                    phase,
                                                                    stream);
    } else {
      launch_qkv_v2_kernel<P, /*HLocStatic=*/0, /*FusedBar=*/false>(grid,
                                                                    proj_ptr,
                                                                    qw_ptr,
                                                                    kw_ptr,
                                                                    cos_ptr,
                                                                    sin_ptr,
                                                                    k_pfx_ptr,
                                                                    v_pfx_ptr,
                                                                    peer_dst,
                                                                    sigs,
                                                                    rank,
                                                                    num_heads,
                                                                    h_loc,
                                                                    s_loc,
                                                                    s_tot,
                                                                    kv_len,
                                                                    prefix,
                                                                    k_rel_bf16,
                                                                    v_rel_bf16,
                                                                    eps,
                                                                    phase,
                                                                    stream);
    }
    if (!need_post_flush) {
      sep_1cta_barrier_kernel<P, /*ReleaseFlush=*/false>
          <<<1, /*threads=*/128, /*shared_mem=*/0, stream>>>(sigs, rank, phase);
    } else {
      sep_1cta_barrier_kernel<P, /*ReleaseFlush=*/true>
          <<<1, /*threads=*/128, /*shared_mem=*/0, stream>>>(sigs, rank, phase);
    }
  }
}

template <int32_t P>
void launch_attn_out_push_for_p(const uint4* src_ptr,
                                const DitIpcWritePeers& peer_dst,
                                const DitIpcSignalPeers& sigs,
                                int32_t rank,
                                int64_t s_loc,
                                int32_t h_loc,
                                int64_t stride_h_u4,
                                int64_t stride_s_u4,
                                int32_t phase,
                                bool need_post_flush,
                                musaStream_t stream) {
  if (h_loc == 4) {
    if (!need_post_flush) {
      if (s_loc <= 128) {
        const int64_t total_work = ((s_loc + 15) / 16) * P;
        const uint32_t grid =
            static_cast<uint32_t>(std::min<int64_t>(total_work, 240));
        sp_direct_push_attn_out_h4_kernel<P,
                                          /*TileT=*/16,
                                          /*FusedBar=*/true,
                                          /*MinBlocks=*/4>
            <<<grid, /*threads=*/256, /*shared_mem=*/0, stream>>>(src_ptr,
                                                                  peer_dst,
                                                                  sigs,
                                                                  rank,
                                                                  s_loc,
                                                                  stride_h_u4,
                                                                  stride_s_u4,
                                                                  phase);
      } else {
        const int64_t total_work = ((s_loc + 7) / 8) * P;
        const uint32_t grid =
            static_cast<uint32_t>(std::min<int64_t>(total_work, 120));
        sp_direct_push_attn_out_h4_kernel<P,
                                          /*TileT=*/8,
                                          /*FusedBar=*/true,
                                          /*MinBlocks=*/2>
            <<<grid, /*threads=*/256, /*shared_mem=*/0, stream>>>(src_ptr,
                                                                  peer_dst,
                                                                  sigs,
                                                                  rank,
                                                                  s_loc,
                                                                  stride_h_u4,
                                                                  stride_s_u4,
                                                                  phase);
      }
    } else {
      const int64_t total_work = ((s_loc + 15) / 16) * P;
      const uint32_t grid =
          static_cast<uint32_t>(std::min<int64_t>(total_work, 4096));
      sp_direct_push_attn_out_h4_kernel<P,
                                        /*TileT=*/16,
                                        /*FusedBar=*/false,
                                        /*MinBlocks=*/4>
          <<<grid, /*threads=*/256, /*shared_mem=*/0, stream>>>(src_ptr,
                                                                peer_dst,
                                                                sigs,
                                                                rank,
                                                                s_loc,
                                                                stride_h_u4,
                                                                stride_s_u4,
                                                                phase);
      sep_1cta_barrier_kernel<P, /*ReleaseFlush=*/true>
          <<<1, /*threads=*/128, /*shared_mem=*/0, stream>>>(sigs, rank, phase);
    }
  } else if (h_loc == 8) {
    if (!need_post_flush) {
      const int64_t total_work = ((s_loc + 7) / 8) * P;
      const uint32_t grid = static_cast<uint32_t>(
          std::min<int64_t>(total_work, (s_loc <= 256) ? 240 : 120));
      sp_direct_push_attn_out_h8_kernel<P,
                                        /*TileT=*/8,
                                        /*FusedBar=*/true,
                                        /*MinBlocks=*/2>
          <<<grid, /*threads=*/256, /*shared_mem=*/0, stream>>>(src_ptr,
                                                                peer_dst,
                                                                sigs,
                                                                rank,
                                                                s_loc,
                                                                stride_h_u4,
                                                                stride_s_u4,
                                                                phase);
    } else {
      const int64_t total_work = ((s_loc + 7) / 8) * P;
      const uint32_t grid =
          static_cast<uint32_t>(std::min<int64_t>(total_work, 4096));
      sp_direct_push_attn_out_h8_kernel<P,
                                        /*TileT=*/8,
                                        /*FusedBar=*/false,
                                        /*MinBlocks=*/4>
          <<<grid, /*threads=*/256, /*shared_mem=*/0, stream>>>(src_ptr,
                                                                peer_dst,
                                                                sigs,
                                                                rank,
                                                                s_loc,
                                                                stride_h_u4,
                                                                stride_s_u4,
                                                                phase);
      sep_1cta_barrier_kernel<P, /*ReleaseFlush=*/true>
          <<<1, /*threads=*/128, /*shared_mem=*/0, stream>>>(sigs, rank, phase);
    }
  } else {
    const int64_t total_work =
        ((s_loc + 15) / 16) * static_cast<int64_t>(h_loc) * P;
    const uint32_t grid =
        static_cast<uint32_t>(std::min<int64_t>(total_work, 4096));
    sp_direct_push_attn_out_generic_kernel<P>
        <<<grid, /*threads=*/256, /*shared_mem=*/0, stream>>>(
            src_ptr, peer_dst, rank, s_loc, h_loc, stride_h_u4, stride_s_u4);
    if (!need_post_flush) {
      sep_1cta_barrier_kernel<P, /*ReleaseFlush=*/false>
          <<<1, /*threads=*/128, /*shared_mem=*/0, stream>>>(sigs, rank, phase);
    } else {
      sep_1cta_barrier_kernel<P, /*ReleaseFlush=*/true>
          <<<1, /*threads=*/128, /*shared_mem=*/0, stream>>>(sigs, rank, phase);
    }
  }
}

}  // namespace

int64_t dit_ipc_signal_size() {
  return static_cast<int64_t>(sizeof(DitIpcSignal));
}

torch::Tensor dit_ipc_buffer_view(const torch::Tensor& peer_pointers,
                                  int64_t rank,
                                  int64_t byte_offset,
                                  int64_t total_staging_bytes,
                                  const std::vector<int64_t>& shape,
                                  torch::Device device) {
  CHECK(peer_pointers.device().type() == torch::kCPU &&
        peer_pointers.scalar_type() == torch::kInt64);
  CHECK(peer_pointers.is_contiguous() &&
        peer_pointers.numel() == kDitIpcMaxRanks);
  CHECK(rank >= 0 && rank < kDitIpcMaxRanks);
  CHECK(byte_offset >= 0 && byte_offset % 16 == 0);
  CHECK(total_staging_bytes > 0 && byte_offset <= total_staging_bytes);
  CHECK(!shape.empty());
  CHECK(device.type() == torch::kPrivateUse1 && device.has_index());
  int64_t numel = 1;
  for (const int64_t dim : shape) {
    CHECK(dim > 0);
    CHECK(numel <= std::numeric_limits<int64_t>::max() / dim);
    numel *= dim;
  }
  CHECK(numel <= (total_staging_bytes - byte_offset) / 2);
  const int64_t base_ptr = peer_pointers.data_ptr<int64_t>()[rank];
  CHECK(base_ptr != 0 && base_ptr % 16 == 0);
  void* view_ptr = reinterpret_cast<uint8_t*>(base_ptr) + byte_offset;
  // The cached DitIpcWorkspace owns the IPC buffer for the worker lifetime.
  return torch::from_blob(
      view_ptr,
      shape,
      torch::TensorOptions().dtype(torch::kBFloat16).device(device));
}

void dit_sp_direct_push_qkv(const torch::Tensor& projected,
                            const torch::Tensor& q_norm_weight,
                            const torch::Tensor& k_norm_weight,
                            const torch::Tensor& cosine,
                            const torch::Tensor& sine,
                            const torch::Tensor& k_prefix,
                            const torch::Tensor& v_prefix,
                            const torch::Tensor& peer_staging,
                            const torch::Tensor& peer_signals,
                            int64_t rank,
                            int64_t sp_size,
                            int64_t phase,
                            int64_t qkv_base_bytes,
                            int64_t k_rel_bytes,
                            int64_t v_rel_bytes,
                            int64_t slot_bytes,
                            int64_t total_staging_bytes,
                            int64_t kv_len,
                            double eps,
                            int64_t sync_mode) {
  CHECK(projected.device().type() == torch::kPrivateUse1);
  CHECK_EQ(projected.dim(), 3);
  CHECK_EQ(projected.size(0), 1);
  const int64_t s_loc = projected.size(1);
  CHECK_EQ(projected.size(2) % (3 * kHeadDim), 0);
  const int64_t num_heads = projected.size(2) / (3 * kHeadDim);
  CHECK(num_heads > 0 && num_heads <= kMaxHeads);
  CHECK(projected.scalar_type() == torch::kBFloat16 &&
        projected.is_contiguous());
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(rank >= 0 && rank < sp_size);
  CHECK(phase >= 0 && phase < 4);
  CHECK(sync_mode == 0 || sync_mode == 1);
  CHECK(std::isfinite(eps) && eps > 0.0);
  CHECK_EQ(num_heads % sp_size, 0);

  const int32_t h_loc = static_cast<int32_t>(num_heads / sp_size);
  const int64_t s_tot = sp_size * s_loc;

  CHECK(q_norm_weight.device() == projected.device() &&
        q_norm_weight.scalar_type() == torch::kBFloat16 &&
        q_norm_weight.is_contiguous() && q_norm_weight.dim() == 1 &&
        q_norm_weight.size(0) == kHeadDim);
  CHECK(k_norm_weight.device() == projected.device() &&
        k_norm_weight.scalar_type() == torch::kBFloat16 &&
        k_norm_weight.is_contiguous() && k_norm_weight.dim() == 1 &&
        k_norm_weight.size(0) == kHeadDim);
  CHECK(cosine.device() == projected.device() &&
        cosine.scalar_type() == torch::kFloat32 && cosine.is_contiguous() &&
        cosine.dim() == 2 && cosine.size(0) == s_loc &&
        cosine.size(1) == kPairsPerHead);
  CHECK(sine.device() == projected.device() &&
        sine.scalar_type() == torch::kFloat32 && sine.is_contiguous() &&
        sine.dim() == 2 && sine.size(0) == s_loc &&
        sine.size(1) == kPairsPerHead);
  CHECK(k_prefix.device() == projected.device() &&
        v_prefix.device() == projected.device());
  CHECK(k_prefix.scalar_type() == torch::kBFloat16 &&
        v_prefix.scalar_type() == torch::kBFloat16);
  CHECK(k_prefix.is_contiguous() && v_prefix.is_contiguous());
  CHECK(k_prefix.dim() == 4 && v_prefix.dim() == 4);
  CHECK(k_prefix.sizes() == v_prefix.sizes());
  CHECK_EQ(k_prefix.size(0), 1);
  CHECK_EQ(k_prefix.size(1), h_loc);
  CHECK_EQ(k_prefix.size(3), kHeadDim);
  const int64_t prefix = k_prefix.size(2);
  CHECK_GT(s_loc, 0);
  CHECK_GE(prefix, 0);
  CHECK(kv_len >= s_tot && prefix == kv_len - s_tot);

  CHECK(total_staging_bytes > 0);
  CHECK(qkv_base_bytes >= 0 && qkv_base_bytes % 16 == 0 &&
        qkv_base_bytes <= total_staging_bytes);
  CHECK(slot_bytes > 0 && slot_bytes % 16 == 0 &&
        slot_bytes <= total_staging_bytes - qkv_base_bytes);
  CHECK(k_rel_bytes >= 0 && k_rel_bytes % 16 == 0 && k_rel_bytes <= slot_bytes);
  CHECK(v_rel_bytes >= k_rel_bytes && v_rel_bytes % 16 == 0 &&
        v_rel_bytes <= slot_bytes);
  const int64_t bytes_per_tok = static_cast<int64_t>(h_loc) * kHeadDim * 2;
  CHECK_LE(s_tot, k_rel_bytes / bytes_per_tok);
  CHECK_LE(kv_len, (v_rel_bytes - k_rel_bytes) / bytes_per_tok);
  CHECK_LE(kv_len, (slot_bytes - v_rel_bytes) / bytes_per_tok);

  check_ptr_16b_aligned(projected.data_ptr(), "projected");
  check_ptr_16b_aligned(q_norm_weight.data_ptr(), "q_norm_weight");
  check_ptr_16b_aligned(k_norm_weight.data_ptr(), "k_norm_weight");
  check_ptr_16b_aligned(cosine.data_ptr(), "cosine");
  check_ptr_16b_aligned(sine.data_ptr(), "sine");
  if (prefix > 0) {
    check_ptr_16b_aligned(k_prefix.data_ptr(), "k_prefix");
    check_ptr_16b_aligned(v_prefix.data_ptr(), "v_prefix");
  }

  const int32_t sp_i32 = static_cast<int32_t>(sp_size);
  const DitIpcWritePeers peer_dst =
      parse_peer_staging(peer_staging, sp_i32, qkv_base_bytes);
  const DitIpcSignalPeers sigs = parse_peer_signals(peer_signals, sp_i32);

  const c10::cuda::CUDAGuard guard(projected.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const auto* proj_ptr =
      reinterpret_cast<const __mt_bfloat16*>(projected.data_ptr());
  const auto* qw_ptr =
      reinterpret_cast<const __mt_bfloat16*>(q_norm_weight.data_ptr());
  const auto* kw_ptr =
      reinterpret_cast<const __mt_bfloat16*>(k_norm_weight.data_ptr());
  const float* cos_ptr = cosine.data_ptr<float>();
  const float* sin_ptr = sine.data_ptr<float>();
  const auto* k_pfx_ptr =
      prefix > 0 ? reinterpret_cast<const uint4*>(k_prefix.data_ptr())
                 : nullptr;
  const auto* v_pfx_ptr =
      prefix > 0 ? reinterpret_cast<const uint4*>(v_prefix.data_ptr())
                 : nullptr;
  const bool need_post_flush = (sync_mode != 0);

  if (sp_size == 8) {
    launch_qkv_push_for_p<8>(proj_ptr,
                             qw_ptr,
                             kw_ptr,
                             cos_ptr,
                             sin_ptr,
                             k_pfx_ptr,
                             v_pfx_ptr,
                             peer_dst,
                             sigs,
                             static_cast<int32_t>(rank),
                             static_cast<int32_t>(num_heads),
                             h_loc,
                             s_loc,
                             s_tot,
                             kv_len,
                             prefix,
                             k_rel_bytes / 2,
                             v_rel_bytes / 2,
                             static_cast<float>(eps),
                             static_cast<int32_t>(phase),
                             need_post_flush,
                             stream);
  } else if (sp_size == 4) {
    launch_qkv_push_for_p<4>(proj_ptr,
                             qw_ptr,
                             kw_ptr,
                             cos_ptr,
                             sin_ptr,
                             k_pfx_ptr,
                             v_pfx_ptr,
                             peer_dst,
                             sigs,
                             static_cast<int32_t>(rank),
                             static_cast<int32_t>(num_heads),
                             h_loc,
                             s_loc,
                             s_tot,
                             kv_len,
                             prefix,
                             k_rel_bytes / 2,
                             v_rel_bytes / 2,
                             static_cast<float>(eps),
                             static_cast<int32_t>(phase),
                             need_post_flush,
                             stream);
  } else {
    launch_qkv_push_for_p<2>(proj_ptr,
                             qw_ptr,
                             kw_ptr,
                             cos_ptr,
                             sin_ptr,
                             k_pfx_ptr,
                             v_pfx_ptr,
                             peer_dst,
                             sigs,
                             static_cast<int32_t>(rank),
                             static_cast<int32_t>(num_heads),
                             h_loc,
                             s_loc,
                             s_tot,
                             kv_len,
                             prefix,
                             k_rel_bytes / 2,
                             v_rel_bytes / 2,
                             static_cast<float>(eps),
                             static_cast<int32_t>(phase),
                             need_post_flush,
                             stream);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void dit_sp_direct_push_attn_out(const torch::Tensor& attn_out,
                                 const torch::Tensor& peer_staging,
                                 const torch::Tensor& peer_signals,
                                 int64_t rank,
                                 int64_t sp_size,
                                 int64_t phase,
                                 int64_t out_base_bytes,
                                 int64_t slot_bytes,
                                 int64_t total_staging_bytes,
                                 int64_t sync_mode) {
  CHECK(attn_out.device().type() == torch::kPrivateUse1);
  CHECK_EQ(attn_out.dim(), 4);
  CHECK_EQ(attn_out.size(0), 1);
  const int64_t h_loc = attn_out.size(1);
  const int64_t s_tot = attn_out.size(2);
  CHECK_EQ(attn_out.size(3), kHeadDim);
  CHECK(sp_size == 2 || sp_size == 4 || sp_size == 8);
  CHECK(h_loc > 0 && h_loc <= kMaxHeads / sp_size);
  CHECK(rank >= 0 && rank < sp_size);
  CHECK(phase >= 0 && phase < 4);
  CHECK(sync_mode == 0 || sync_mode == 1);
  CHECK_GT(s_tot, 0);
  CHECK_EQ(s_tot % sp_size, 0);
  const int64_t s_loc = s_tot / sp_size;
  CHECK_GT(s_loc, 0);
  CHECK(attn_out.scalar_type() == torch::kBFloat16);
  CHECK_EQ(attn_out.stride(3), 1);
  CHECK(h_loc == 1 || (attn_out.stride(1) >= 0 && attn_out.stride(1) % 8 == 0));
  CHECK(attn_out.stride(2) >= 0 && attn_out.stride(2) % 8 == 0);
  CHECK(total_staging_bytes > 0);
  CHECK(out_base_bytes >= 0 && out_base_bytes % 16 == 0 &&
        out_base_bytes <= total_staging_bytes);
  CHECK(slot_bytes > 0 && slot_bytes % 16 == 0 &&
        slot_bytes <= total_staging_bytes - out_base_bytes);
  const int64_t bytes_per_tok = (sp_size * h_loc) * kHeadDim * 2;
  CHECK_LE(s_loc, slot_bytes / bytes_per_tok);

  check_ptr_16b_aligned(attn_out.data_ptr(), "attn_out");

  const int32_t sp_i32 = static_cast<int32_t>(sp_size);
  const DitIpcWritePeers peer_dst =
      parse_peer_staging(peer_staging, sp_i32, out_base_bytes);
  const DitIpcSignalPeers sigs = parse_peer_signals(peer_signals, sp_i32);

  const c10::cuda::CUDAGuard guard(attn_out.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const auto* src_ptr = reinterpret_cast<const uint4*>(attn_out.data_ptr());
  const int64_t stride_h_u4 = (h_loc == 1) ? 0 : attn_out.stride(1) / 8;
  const int64_t stride_s_u4 = attn_out.stride(2) / 8;
  const bool need_post_flush = (sync_mode != 0);

  if (sp_size == 8) {
    launch_attn_out_push_for_p<8>(src_ptr,
                                  peer_dst,
                                  sigs,
                                  static_cast<int32_t>(rank),
                                  s_loc,
                                  static_cast<int32_t>(h_loc),
                                  stride_h_u4,
                                  stride_s_u4,
                                  static_cast<int32_t>(phase),
                                  need_post_flush,
                                  stream);
  } else if (sp_size == 4) {
    launch_attn_out_push_for_p<4>(src_ptr,
                                  peer_dst,
                                  sigs,
                                  static_cast<int32_t>(rank),
                                  s_loc,
                                  static_cast<int32_t>(h_loc),
                                  stride_h_u4,
                                  stride_s_u4,
                                  static_cast<int32_t>(phase),
                                  need_post_flush,
                                  stream);
  } else {
    launch_attn_out_push_for_p<2>(src_ptr,
                                  peer_dst,
                                  sigs,
                                  static_cast<int32_t>(rank),
                                  s_loc,
                                  static_cast<int32_t>(h_loc),
                                  stride_h_u4,
                                  stride_s_u4,
                                  static_cast<int32_t>(phase),
                                  need_post_flush,
                                  stream);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

torch::Tensor dit_cfg_ipc_combine_euler(const torch::Tensor& sample,
                                        const torch::Tensor& local_noise,
                                        const torch::Tensor& delta_sigma,
                                        double cfg_scale,
                                        const torch::Tensor& peer_staging,
                                        const torch::Tensor& peer_signals,
                                        int64_t rank,
                                        int64_t slot_bytes,
                                        int64_t total_staging_bytes) {
  CHECK(rank == 0 || rank == 1);
  CHECK(sample.device().type() == torch::kPrivateUse1);
  CHECK(local_noise.device() == sample.device());
  CHECK(delta_sigma.device() == sample.device());
  CHECK(sample.sizes() == local_noise.sizes());
  CHECK(sample.scalar_type() == torch::kBFloat16);
  CHECK(local_noise.scalar_type() == torch::kBFloat16);
  CHECK(delta_sigma.dim() == 0 &&
        delta_sigma.scalar_type() == torch::kFloat32 &&
        delta_sigma.numel() == 1 && delta_sigma.is_contiguous());
  CHECK(std::isfinite(cfg_scale) && cfg_scale > 1.0);
  CHECK(total_staging_bytes > 0);
  CHECK(slot_bytes > 0 && slot_bytes % 16 == 0 &&
        slot_bytes <= total_staging_bytes / 2);

  const int64_t numel = sample.numel();
  CHECK_EQ(numel % 8, 0);
  CHECK_LE(numel, slot_bytes / 2);
  const torch::Tensor sample_c = sample.contiguous();
  const torch::Tensor noise_c = local_noise.contiguous();

  torch::Tensor out = torch::empty_like(sample_c);
  if (numel == 0) {
    return out;
  }

  check_ptr_16b_aligned(sample_c.data_ptr(), "sample");
  check_ptr_16b_aligned(noise_c.data_ptr(), "local_noise");
  check_ptr_16b_aligned(out.data_ptr(), "out");

  const DitIpcWritePeers peers =
      parse_peer_staging(peer_staging, /*world_size=*/2, /*byte_offset=*/0);
  const DitIpcSignalPeers sigs =
      parse_peer_signals(peer_signals, /*world_size=*/2);

  const int32_t rank_i32 = static_cast<int32_t>(rank);
  const int32_t peer = 1 - rank_i32;

  const c10::cuda::CUDAGuard guard(sample_c.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  cfg_ipc_combine_euler_bf16_kernel<<<1,
                                      /*threads=*/512,
                                      /*shared_mem=*/0,
                                      stream>>>(
      reinterpret_cast<const uint4*>(sample_c.data_ptr()),
      reinterpret_cast<const uint4*>(noise_c.data_ptr()),
      delta_sigma.data_ptr<float>(),
      reinterpret_cast<uint4*>(peers.staging[peer]),
      reinterpret_cast<const uint4*>(peers.staging[rank_i32]),
      reinterpret_cast<uint4*>(out.data_ptr()),
      sigs.signals[rank_i32],
      sigs.signals[peer],
      rank_i32,
      numel >> 3,
      slot_bytes >> 4,
      static_cast<float>(cfg_scale));
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return out;
}

}  // namespace xllm::kernel::musa
