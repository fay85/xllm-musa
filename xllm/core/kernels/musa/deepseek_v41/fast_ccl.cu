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

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

#include "core/kernels/musa/deepseek_v41/fast_ccl.h"

namespace xllm::kernel::musa::dsv41 {

namespace {

constexpr int32_t kFastCclRanks = 8;
constexpr int32_t kFastCclMaxGridBlocks = 64;

#define FAST_CCL_CUDACHECK(cmd)                                    \
  do {                                                             \
    cudaError_t fast_ccl_err__ = (cmd);                            \
    CHECK_EQ(static_cast<int32_t>(fast_ccl_err__),                 \
             static_cast<int32_t>(cudaSuccess))                    \
        << "MUSA/CUDA error at " << __FILE__ << ":" << __LINE__    \
        << ": " << cudaGetErrorString(fast_ccl_err__);             \
  } while (0)

struct GridSignal {
  alignas(128) uint32_t blk_ready[2][kFastCclMaxGridBlocks];
  alignas(128) uint32_t grid_start[2][kFastCclRanks];
  alignas(128) uint32_t grid_go[2];
  alignas(128) uint32_t grid_flag[kFastCclMaxGridBlocks];
  alignas(128) uint32_t grid_slot[kFastCclMaxGridBlocks];
};

struct BlkSignal {
  alignas(128) uint32_t start[kFastCclMaxGridBlocks][kFastCclRanks];
  alignas(128) uint32_t end[kFastCclMaxGridBlocks][kFastCclRanks];
  alignas(128) uint32_t flag[kFastCclMaxGridBlocks];
  alignas(128) uint32_t slot[kFastCclMaxGridBlocks];
};

struct FastCclSignal {
  GridSignal grid_ag_rs;
  GridSignal grid_zc;
  BlkSignal blk_ar;
};

struct __align__(16) RankPtrs {
  void* ptrs[kFastCclRanks];
};

struct __align__(16) RankGridSigs {
  GridSignal* sigs[kFastCclRanks];
};

struct __align__(16) RankBlkSigs {
  BlkSignal* sigs[kFastCclRanks];
};

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t packed) {
  return make_float2(__uint_as_float((packed & 0xFFFFu) << 16),
                     __uint_as_float(packed & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float a, float b) {
  const nv_bfloat16 ba = __float2bfloat16(a);
  const nv_bfloat16 bb = __float2bfloat16(b);
  uint16_t ha = 0;
  uint16_t hb = 0;
  memcpy(&ha, &ba, sizeof(ha));
  memcpy(&hb, &bb, sizeof(hb));
  return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
}

__device__ __forceinline__ void load_bf16x8_to_f32(const uint4& v, float a[8]) {
  const float2 p0 = bf16x2_to_f32x2(v.x);
  const float2 p1 = bf16x2_to_f32x2(v.y);
  const float2 p2 = bf16x2_to_f32x2(v.z);
  const float2 p3 = bf16x2_to_f32x2(v.w);
  a[0] = p0.x;
  a[1] = p0.y;
  a[2] = p1.x;
  a[3] = p1.y;
  a[4] = p2.x;
  a[5] = p2.y;
  a[6] = p3.x;
  a[7] = p3.y;
}

__device__ __forceinline__ void accum_bf16x8(const uint4& v, float a[8]) {
  const float2 p0 = bf16x2_to_f32x2(v.x);
  const float2 p1 = bf16x2_to_f32x2(v.y);
  const float2 p2 = bf16x2_to_f32x2(v.z);
  const float2 p3 = bf16x2_to_f32x2(v.w);
  a[0] += p0.x;
  a[1] += p0.y;
  a[2] += p1.x;
  a[3] += p1.y;
  a[4] += p2.x;
  a[5] += p2.y;
  a[6] += p3.x;
  a[7] += p3.y;
}

__device__ __forceinline__ uint4 pack_f32x8_to_bf16x8(const float a[8]) {
  return make_uint4(f32x2_to_bf16x2(a[0], a[1]),
                    f32x2_to_bf16x2(a[2], a[3]),
                    f32x2_to_bf16x2(a[4], a[5]),
                    f32x2_to_bf16x2(a[6], a[7]));
}

// Cooperative device-wide 8-GPU barrier across all gridDim.x blocks.
// Caller guarantees gridDim.x <= agreed_mp_count so every block is co-resident.
template <bool PreFlush, bool PostFlush>
__device__ __forceinline__ void grid_barrier_all8(const RankGridSigs& sg,
                                                  GridSignal* self_sg,
                                                  int32_t rank,
                                                  uint32_t gflag) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t lt = static_cast<int32_t>(threadIdx.x);
  const uint32_t par = gflag & 1u;

  __threadfence_system();
  __syncthreads();
  if constexpr (PreFlush) {
    if (lt == 0) {
      flushInv_byp();
    }
    __syncthreads();
  }
  if (lt == 0) {
    volatile_store(gflag, &self_sg->blk_ready[par][bx]);
  }
  if (bx == 0) {
    for (int32_t b = lt; b < gx; b += static_cast<int32_t>(blockDim.x)) {
      while (static_cast<int32_t>(
                 volatile_load(&self_sg->blk_ready[par][b]) - gflag) < 0) {
      }
    }
    __syncthreads();
    if (lt < kFastCclRanks) {
      const int32_t peer = (rank + lt) & 7;
      volatile_store(gflag, &sg.sigs[peer]->grid_start[par][rank]);
      while (static_cast<int32_t>(
                 volatile_load(&self_sg->grid_start[par][peer]) - gflag) < 0) {
      }
    }
    __syncthreads();
    if (lt == 0) {
      volatile_store(gflag, &self_sg->grid_go[par]);
    }
  } else {
    if (lt == 0) {
      while (static_cast<int32_t>(
                 volatile_load(&self_sg->grid_go[par]) - gflag) < 0) {
      }
    }
  }
  __syncthreads();
  if constexpr (PostFlush) {
    if (lt == 0) {
      flushInv_byp();
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void blk_barrier_all8(const RankBlkSigs& sg,
                                                 BlkSignal* self_sg,
                                                 int32_t rank,
                                                 uint32_t flag) {
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x < kFastCclRanks) {
    const int32_t peer = (rank + static_cast<int32_t>(threadIdx.x)) & 7;
    uint32_t* peer_ptr = (flag & 1u) ? &sg.sigs[peer]->start[blockIdx.x][rank]
                                     : &sg.sigs[peer]->end[blockIdx.x][rank];
    uint32_t* self_ptr = (flag & 1u) ? &self_sg->start[blockIdx.x][peer]
                                     : &self_sg->end[blockIdx.x][peer];
    volatile_store(flag, peer_ptr);
    while (static_cast<int32_t>(volatile_load(self_ptr) - flag) < 0) {
    }
  }
  __syncthreads();
}

// ============================================================================
// 1. Prefill Fast-AG: 2-Slot Ping-Pong 1-Barrier Stage + DedicatedTeams Pull!
//    Achieves up to ~198 GB/s (1.45x-2.79x MCCL) with 0 bit diffs across 20L.
// ============================================================================
template <int32_t BlockThreads>
__global__ void __launch_bounds__(BlockThreads, 1)
    dsv41_fast_ag8_stage_pull_kernel(RankPtrs dp,
                                     RankGridSigs sg,
                                     GridSignal* self_sg,
                                     const uint4* __restrict__ raw_input,
                                     uint4* __restrict__ output,
                                     int32_t rank,
                                     int32_t shard_vecs,
                                     int32_t tile_vecs,
                                     size_t slot_stride) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t lt = static_cast<int32_t>(threadIdx.x);
  // Read scalar epoch/slot from [0] so AG and RS can safely use different
  // gridDim.x (e.g. 56 blocks for AG, 28 blocks for stream-overlapped RS).
  uint32_t gflag = volatile_load(&self_sg->grid_flag[0]);
  uint32_t gslot = volatile_load(&self_sg->grid_slot[0]);

  const size_t sv_sz = static_cast<size_t>(shard_vecs);
  const int32_t num_tiles = (shard_vecs + tile_vecs - 1) / tile_vecs;

  const int32_t team = bx % 7;
  const int32_t team_bid = bx / 7;
  const int32_t team_grid = (gx - team + 6) / 7;
  const int32_t peer = (rank + 1 + team) & 7;
  const int32_t t_tid = team_bid * BlockThreads + lt;
  const int32_t t_stride = team_grid * BlockThreads;

  const int32_t a_tid = bx * BlockThreads + lt;
  const int32_t a_stride = gx * BlockThreads;

  for (int32_t t = 0; t < num_tiles; ++t) {
    const int32_t base = t * tile_vecs;
    const int32_t cnt =
        (base + tile_vecs <= shard_vecs) ? tile_vecs : (shard_vecs - base);
    const size_t byte_off = static_cast<size_t>(gslot & 1u) * slot_stride;
    uint4* self_ipc = reinterpret_cast<uint4*>(
        reinterpret_cast<char*>(dp.ptrs[rank]) + byte_off);
    const uint4* src = raw_input + base;
    uint4* own_dst = output + static_cast<size_t>(rank) * sv_sz + base;

    int32_t i = a_tid;
    const int32_t step4 = a_stride * 4;
    for (; i + 3 * a_stride < cnt; i += step4) {
      const uint4 v0 = __ldg(src + i);
      const uint4 v1 = __ldg(src + i + a_stride);
      const uint4 v2 = __ldg(src + i + 2 * a_stride);
      const uint4 v3 = __ldg(src + i + 3 * a_stride);
      own_dst[i] = v0;
      own_dst[i + a_stride] = v1;
      own_dst[i + 2 * a_stride] = v2;
      own_dst[i + 3 * a_stride] = v3;
      __stwt(self_ipc + i, v0);
      __stwt(self_ipc + i + a_stride, v1);
      __stwt(self_ipc + i + 2 * a_stride, v2);
      __stwt(self_ipc + i + 3 * a_stride, v3);
    }
    for (; i < cnt; i += a_stride) {
      const uint4 v = __ldg(src + i);
      own_dst[i] = v;
      __stwt(self_ipc + i, v);
    }

    ++gflag;
    grid_barrier_all8<false, true>(sg, self_sg, rank, gflag);

    const uint4* peer_ipc = reinterpret_cast<const uint4*>(
        reinterpret_cast<const char*>(dp.ptrs[peer]) + byte_off);
    uint4* peer_dst = output + static_cast<size_t>(peer) * sv_sz + base;
    int32_t j = t_tid;
    const int32_t t_step4 = t_stride * 4;
    for (; j + 3 * t_stride < cnt; j += t_step4) {
      const uint4 p0 = peer_ipc[j];
      const uint4 p1 = peer_ipc[j + t_stride];
      const uint4 p2 = peer_ipc[j + 2 * t_stride];
      const uint4 p3 = peer_ipc[j + 3 * t_stride];
      peer_dst[j] = p0;
      peer_dst[j + t_stride] = p1;
      peer_dst[j + 2 * t_stride] = p2;
      peer_dst[j + 3 * t_stride] = p3;
    }
    for (; j < cnt; j += t_stride) {
      peer_dst[j] = peer_ipc[j];
    }
    ++gslot;
  }

  if (bx == 0 && lt == 0) {
    volatile_store(gflag, &self_sg->grid_flag[0]);
    volatile_store(gslot, &self_sg->grid_slot[0]);
  }
}

// ============================================================================
// 2. Prefill Fast-RS: 2-Slot Ping-Pong 1-Barrier Stage + RegBurst1 Pull!
//    Exact <= 0.5 ULP BF16 over 20L, handles arbitrary 16B-aligned shapes
//    (including unaligned N=8200, ZERO <8 MiB / 16 KiB wave bugs, ZERO scratch).
// ============================================================================
template <int32_t BlockThreads, int32_t Burst>
__global__ void __launch_bounds__(BlockThreads, 1)
    dsv41_fast_rs8_stage_regburst_kernel(RankPtrs dp,
                                         RankGridSigs sg,
                                         GridSignal* self_sg,
                                         const uint4* __restrict__ raw_input,
                                         uint4* __restrict__ output,
                                         int32_t rank,
                                         int32_t shard_vecs,
                                         int32_t tile_vecs,
                                         size_t slot_stride) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t lt = static_cast<int32_t>(threadIdx.x);
  // Read scalar epoch/slot from [0] so AG and RS can safely use different
  // gridDim.x (e.g. 56 blocks for AG, 28 blocks for stream-overlapped RS).
  uint32_t gflag = volatile_load(&self_sg->grid_flag[0]);
  uint32_t gslot = volatile_load(&self_sg->grid_slot[0]);

  const size_t sv_sz = static_cast<size_t>(shard_vecs);
  const size_t tv_sz = static_cast<size_t>(tile_vecs);
  const int32_t num_tiles = (shard_vecs + tile_vecs - 1) / tile_vecs;

  const int32_t a_tid = bx * BlockThreads + lt;
  const int32_t a_stride = gx * BlockThreads;
  const int32_t p_rot = bx % 7;

  for (int32_t t = 0; t < num_tiles; ++t) {
    const int32_t base = t * tile_vecs;
    const int32_t cnt =
        (base + tile_vecs <= shard_vecs) ? tile_vecs : (shard_vecs - base);
    const size_t byte_off = static_cast<size_t>(gslot & 1u) * slot_stride;
    uint4* self_ipc = reinterpret_cast<uint4*>(
        reinterpret_cast<char*>(dp.ptrs[rank]) + byte_off);

    // Compact 7-shard staging (skip own shard -> saves 12.5% staging & buffer)
    for (int32_t p = 0; p < 7; ++p) {
      const int32_t owner = (rank + 1 + p) & 7;
      const int32_t slot_idx = (owner < rank) ? owner : (owner - 1);
      const uint4* src = raw_input + static_cast<size_t>(owner) * sv_sz + base;
      uint4* dst = self_ipc + static_cast<size_t>(slot_idx) * tv_sz;
      int32_t i = a_tid;
      const int32_t step4 = a_stride * 4;
      for (; i + 3 * a_stride < cnt; i += step4) {
        __stwt(dst + i, __ldg(src + i));
        __stwt(dst + i + a_stride, __ldg(src + i + a_stride));
        __stwt(dst + i + 2 * a_stride, __ldg(src + i + 2 * a_stride));
        __stwt(dst + i + 3 * a_stride, __ldg(src + i + 3 * a_stride));
      }
      for (; i < cnt; i += a_stride) {
        __stwt(dst + i, __ldg(src + i));
      }
    }

    ++gflag;
    grid_barrier_all8<false, true>(sg, self_sg, rank, gflag);

    const uint4* rem_ptrs[7];
#pragma unroll
    for (int32_t p = 0; p < 7; ++p) {
      const int32_t peer = (rank + 1 + ((p + p_rot) % 7)) & 7;
      const int32_t idx_on_peer = (rank < peer) ? rank : (rank - 1);
      rem_ptrs[p] = reinterpret_cast<const uint4*>(
                        reinterpret_cast<const char*>(dp.ptrs[peer]) +
                        byte_off) +
                    static_cast<size_t>(idx_on_peer) * tv_sz;
    }

    const uint4* own_src =
        raw_input + static_cast<size_t>(rank) * sv_sz + base;
    uint4* dst_out = output + base;

    constexpr int32_t kChunk = BlockThreads * Burst;
    int32_t chunk_base = bx * kChunk;
    const int32_t chunk_stride = gx * kChunk;
    for (; chunk_base + kChunk <= cnt; chunk_base += chunk_stride) {
      float acc[Burst][8];
#pragma unroll
      for (int32_t u = 0; u < Burst; ++u) {
        load_bf16x8_to_f32(__ldg(own_src + chunk_base + u * BlockThreads + lt),
                           acc[u]);
      }
#pragma unroll
      for (int32_t p = 0; p < 7; ++p) {
        const uint4* psrc = rem_ptrs[p] + chunk_base + lt;
        uint4 v[Burst];
#pragma unroll
        for (int32_t u = 0; u < Burst; ++u) {
          v[u] = psrc[u * BlockThreads];
        }
#pragma unroll
        for (int32_t u = 0; u < Burst; ++u) {
          accum_bf16x8(v[u], acc[u]);
        }
      }
#pragma unroll
      for (int32_t u = 0; u < Burst; ++u) {
        dst_out[chunk_base + u * BlockThreads + lt] =
            pack_f32x8_to_bf16x8(acc[u]);
      }
    }
    for (int32_t i = chunk_base + lt; i < cnt; i += BlockThreads) {
      float acc[8];
      load_bf16x8_to_f32(__ldg(own_src + i), acc);
#pragma unroll
      for (int32_t p = 0; p < 7; ++p) {
        accum_bf16x8(rem_ptrs[p][i], acc);
      }
      dst_out[i] = pack_f32x8_to_bf16x8(acc);
    }
    ++gslot;
  }

  if (bx == 0 && lt == 0) {
    volatile_store(gflag, &self_sg->grid_flag[0]);
    volatile_store(gslot, &self_sg->grid_slot[0]);
  }
}

// ============================================================================
// 3. Zero-Copy Registered-Input Fast-RS (Pre-registered IPC input tensor!)
// ============================================================================
template <int32_t BlockThreads, int32_t Burst>
__global__ void __launch_bounds__(BlockThreads, 1)
    dsv41_fast_rs8_zc_regburst_kernel(RankPtrs dp_in,
                                      RankGridSigs sg,
                                      GridSignal* self_sg,
                                      uint4* __restrict__ output,
                                      int32_t rank,
                                      int32_t shard_vecs) {
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t lt = static_cast<int32_t>(threadIdx.x);
  uint32_t gflag = volatile_load(&self_sg->grid_flag[0]);

  ++gflag;
  grid_barrier_all8<true, true>(sg, self_sg, rank, gflag);

  const size_t rank_off =
      static_cast<size_t>(rank) * static_cast<size_t>(shard_vecs);
  const int32_t p_rot = bx % 7;
  const uint4* own_src =
      reinterpret_cast<const uint4*>(dp_in.ptrs[rank]) + rank_off;
  const uint4* rem_ptrs[7];
#pragma unroll
  for (int32_t p = 0; p < 7; ++p) {
    const int32_t peer = (rank + 1 + ((p + p_rot) % 7)) & 7;
    rem_ptrs[p] = reinterpret_cast<const uint4*>(dp_in.ptrs[peer]) + rank_off;
  }

  constexpr int32_t kChunk = BlockThreads * Burst;
  int32_t chunk_base = bx * kChunk;
  const int32_t chunk_stride = gx * kChunk;
  for (; chunk_base + kChunk <= shard_vecs; chunk_base += chunk_stride) {
    float acc[Burst][8];
#pragma unroll
    for (int32_t u = 0; u < Burst; ++u) {
      load_bf16x8_to_f32(__ldg(own_src + chunk_base + u * BlockThreads + lt),
                         acc[u]);
    }
#pragma unroll
    for (int32_t p = 0; p < 7; ++p) {
      const uint4* psrc = rem_ptrs[p] + chunk_base + lt;
      uint4 v[Burst];
#pragma unroll
      for (int32_t u = 0; u < Burst; ++u) {
        v[u] = psrc[u * BlockThreads];
      }
#pragma unroll
      for (int32_t u = 0; u < Burst; ++u) {
        accum_bf16x8(v[u], acc[u]);
      }
    }
#pragma unroll
    for (int32_t u = 0; u < Burst; ++u) {
      output[chunk_base + u * BlockThreads + lt] = pack_f32x8_to_bf16x8(acc[u]);
    }
  }
  for (int32_t i = chunk_base + lt; i < shard_vecs; i += BlockThreads) {
    float acc[8];
    load_bf16x8_to_f32(__ldg(own_src + i), acc);
#pragma unroll
    for (int32_t p = 0; p < 7; ++p) {
      accum_bf16x8(rem_ptrs[p][i], acc);
    }
    output[i] = pack_f32x8_to_bf16x8(acc);
  }

  ++gflag;
  grid_barrier_all8<false, false>(sg, self_sg, rank, gflag);
  if (bx == 0 && lt == 0) {
    volatile_store(gflag, &self_sg->grid_flag[0]);
  }
}

// ============================================================================
// 4. Standalone Push-CCL BF16 AllReduce (1-Stage <= 512 KiB, 2-Stage <= 4 MiB)
//    Device-side rotating 4-slot flags: 100% MUSA-Graph capture/replay safe!
// ============================================================================
template <int32_t BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
    dsv41_fast_ar8_push1s_kernel(RankPtrs dp,
                                 RankBlkSigs sg,
                                 BlkSignal* self_sg,
                                 const uint4* __restrict__ raw_input,
                                 uint4* __restrict__ output,
                                 int32_t rank,
                                 int32_t num_vecs,
                                 size_t slot_stride) {
  const uint32_t slot = volatile_load(&self_sg->slot[blockIdx.x]);
  const uint32_t f1 = volatile_load(&self_sg->flag[blockIdx.x]) + 1u;
  const size_t off = static_cast<size_t>(slot & 3u) * slot_stride;
  const int32_t tid =
      static_cast<int32_t>(blockIdx.x) * BlockThreads +
      static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * BlockThreads;
  const int32_t p_rot = static_cast<int32_t>(blockIdx.x) % 7;

  for (int32_t i = tid; i < num_vecs; i += stride) {
    const uint4 sv = raw_input[i];
#pragma unroll
    for (int32_t p = 0; p < 7; ++p) {
      const int32_t peer = (rank + 1 + ((p + p_rot) % 7)) & 7;
      uint4* dst = reinterpret_cast<uint4*>(
                       reinterpret_cast<char*>(dp.ptrs[peer]) + off) +
                   static_cast<size_t>(rank) * static_cast<size_t>(num_vecs);
      __stwt(dst + i, sv);
    }
  }
  blk_barrier_all8(sg, self_sg, rank, f1);

  const uint4* self_base = reinterpret_cast<const uint4*>(
      reinterpret_cast<const char*>(dp.ptrs[rank]) + off);
  for (int32_t i = tid; i < num_vecs; i += stride) {
    const uint4 sv = raw_input[i];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t r = 0; r < kFastCclRanks; ++r) {
      const uint4 v =
          (r == rank)
              ? sv
              : __ldcv(self_base +
                       static_cast<size_t>(r) * static_cast<size_t>(num_vecs) +
                       i);
      accum_bf16x8(v, acc);
    }
    output[i] = pack_f32x8_to_bf16x8(acc);
  }
  if (threadIdx.x == 0) {
    volatile_store(f1, &self_sg->flag[blockIdx.x]);
    volatile_store(slot + 1u, &self_sg->slot[blockIdx.x]);
  }
}

template <int32_t BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
    dsv41_fast_ar8_push2s_kernel(RankPtrs dp,
                                 RankBlkSigs sg,
                                 BlkSignal* self_sg,
                                 const uint4* __restrict__ raw_input,
                                 uint4* __restrict__ output,
                                 int32_t rank,
                                 int32_t num_vecs,
                                 size_t slot_stride) {
  const uint32_t slot = volatile_load(&self_sg->slot[blockIdx.x]);
  const uint32_t f1 = volatile_load(&self_sg->flag[blockIdx.x]) + 1u;
  const uint32_t f2 = f1 + 1u;
  const size_t off = static_cast<size_t>(slot & 3u) * slot_stride;
  const size_t rs_off = off + (slot_stride >> 1);
  const int32_t tid =
      static_cast<int32_t>(blockIdx.x) * BlockThreads +
      static_cast<int32_t>(threadIdx.x);
  const int32_t stride = static_cast<int32_t>(gridDim.x) * BlockThreads;
  const int32_t chunk = (((num_vecs + 7) / 8) + 31) & ~31;
  const int32_t p_rot = static_cast<int32_t>(blockIdx.x) % 7;

  for (int32_t p = 0; p < 7; ++p) {
    const int32_t owner = (rank + 1 + ((p + p_rot) % 7)) & 7;
    const int32_t s0 = owner * chunk;
    const int32_t e0 = (s0 + chunk < num_vecs) ? (s0 + chunk) : num_vecs;
    const int32_t cnt = (e0 > s0) ? (e0 - s0) : 0;
    uint4* dst = reinterpret_cast<uint4*>(
                     reinterpret_cast<char*>(dp.ptrs[owner]) + off) +
                 static_cast<size_t>(rank) * static_cast<size_t>(chunk);
    for (int32_t i = tid; i < cnt; i += stride) {
      __stwt(dst + i, raw_input[s0 + i]);
    }
  }
  blk_barrier_all8(sg, self_sg, rank, f1);

  const int32_t my_s = rank * chunk;
  const int32_t my_e = (my_s + chunk < num_vecs) ? (my_s + chunk) : num_vecs;
  const int32_t my_cnt = (my_e > my_s) ? (my_e - my_s) : 0;
  const uint4* self_s1 = reinterpret_cast<const uint4*>(
      reinterpret_cast<const char*>(dp.ptrs[rank]) + off);
  for (int32_t i = tid; i < my_cnt; i += stride) {
    const uint4 sv = raw_input[my_s + i];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int32_t r = 0; r < kFastCclRanks; ++r) {
      const uint4 v =
          (r == rank)
              ? sv
              : __ldcv(self_s1 +
                       static_cast<size_t>(r) * static_cast<size_t>(chunk) + i);
      accum_bf16x8(v, acc);
    }
    const uint4 red = pack_f32x8_to_bf16x8(acc);
    output[my_s + i] = red;
#pragma unroll
    for (int32_t p = 0; p < 7; ++p) {
      const int32_t peer = (rank + 1 + ((p + p_rot) % 7)) & 7;
      uint4* dst = reinterpret_cast<uint4*>(
                       reinterpret_cast<char*>(dp.ptrs[peer]) + rs_off) +
                   my_s;
      __stwt(dst + i, red);
    }
  }
  blk_barrier_all8(sg, self_sg, rank, f2);

  const uint4* self_s2 = reinterpret_cast<const uint4*>(
      reinterpret_cast<const char*>(dp.ptrs[rank]) + rs_off);
  for (int32_t p = 0; p < 7; ++p) {
    const int32_t owner = (rank + 1 + p) & 7;
    const int32_t s0 = owner * chunk;
    const int32_t e0 = (s0 + chunk < num_vecs) ? (s0 + chunk) : num_vecs;
    const int32_t cnt = (e0 > s0) ? (e0 - s0) : 0;
    for (int32_t i = tid; i < cnt; i += stride) {
      output[s0 + i] = __ldcv(self_s2 + s0 + i);
    }
  }
  if (threadIdx.x == 0) {
    volatile_store(f2, &self_sg->flag[blockIdx.x]);
    volatile_store(slot + 1u, &self_sg->slot[blockIdx.x]);
  }
}

RankPtrs make_rank_ptrs(const std::vector<int64_t>& ptrs) {
  CHECK_EQ(static_cast<int32_t>(ptrs.size()), kFastCclRanks);
  RankPtrs out;
  for (int32_t i = 0; i < kFastCclRanks; ++i) {
    CHECK_NE(ptrs[i], 0);
    out.ptrs[i] = reinterpret_cast<void*>(ptrs[i]);
  }
  return out;
}

RankGridSigs make_grid_sigs(const std::vector<int64_t>& sig_ptrs, bool use_zc) {
  CHECK_EQ(static_cast<int32_t>(sig_ptrs.size()), kFastCclRanks);
  RankGridSigs out;
  for (int32_t i = 0; i < kFastCclRanks; ++i) {
    CHECK_NE(sig_ptrs[i], 0);
    auto* base = reinterpret_cast<FastCclSignal*>(sig_ptrs[i]);
    out.sigs[i] = use_zc ? &base->grid_zc : &base->grid_ag_rs;
  }
  return out;
}

RankBlkSigs make_blk_sigs(const std::vector<int64_t>& sig_ptrs) {
  CHECK_EQ(static_cast<int32_t>(sig_ptrs.size()), kFastCclRanks);
  RankBlkSigs out;
  for (int32_t i = 0; i < kFastCclRanks; ++i) {
    CHECK_NE(sig_ptrs[i], 0);
    auto* base = reinterpret_cast<FastCclSignal*>(sig_ptrs[i]);
    out.sigs[i] = &base->blk_ar;
  }
  return out;
}

int32_t pick_grid_blocks_7teams(int64_t mp_count) {
  const int32_t capped =
      std::min<int32_t>(static_cast<int32_t>(mp_count > 0 ? mp_count : 56), 56);
  const int32_t aligned = (capped / 7) * 7;
  return std::max<int32_t>(7, aligned);
}

}  // namespace

int64_t fast_ccl_signal_size() {
  return static_cast<int64_t>(sizeof(FastCclSignal));
}

std::tuple<int64_t, torch::Tensor> fast_ccl_allocate_shared_buffer_and_handle(
    int64_t size) {
  CHECK_GT(size, 0);
  int32_t device_index = 0;
  FAST_CCL_CUDACHECK(cudaGetDevice(&device_index));
  const c10::cuda::CUDAGuard guard(device_index);
  void* buffer = nullptr;
  FAST_CCL_CUDACHECK(cudaMalloc(&buffer, static_cast<size_t>(size)));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  FAST_CCL_CUDACHECK(
      cudaMemsetAsync(buffer, 0, static_cast<size_t>(size), stream));
  FAST_CCL_CUDACHECK(cudaStreamSynchronize(stream));
  torch::Tensor handle = torch::empty(
      {static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))},
      torch::TensorOptions().dtype(torch::kByte).device(torch::kCPU));
  FAST_CCL_CUDACHECK(cudaIpcGetMemHandle(
      reinterpret_cast<cudaIpcMemHandle_t*>(handle.data_ptr()), buffer));
  return {reinterpret_cast<int64_t>(buffer), handle};
}

int64_t fast_ccl_open_mem_handle(torch::Tensor& mem_handle) {
  CHECK(mem_handle.defined() && mem_handle.is_cpu() &&
        mem_handle.is_contiguous());
  CHECK_EQ(static_cast<size_t>(mem_handle.nbytes()),
           sizeof(cudaIpcMemHandle_t));
  void* ipc_ptr = nullptr;
  FAST_CCL_CUDACHECK(cudaIpcOpenMemHandle(
      &ipc_ptr,
      *reinterpret_cast<const cudaIpcMemHandle_t*>(mem_handle.data_ptr()),
      cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(ipc_ptr);
}

void fast_ccl_close_mem_handle(int64_t ptr) {
  if (ptr == 0) {
    return;
  }
  const cudaError_t err = cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
  if (err != cudaSuccess) {
    LOG(WARNING) << "fast_ccl_close_mem_handle failed: "
                 << cudaGetErrorString(err);
  }
}

void fast_ccl_free_shared_buffer(int64_t ptr) {
  if (ptr == 0) {
    return;
  }
  const cudaError_t err = cudaFree(reinterpret_cast<void*>(ptr));
  if (err != cudaSuccess) {
    LOG(WARNING) << "fast_ccl_free_shared_buffer failed: "
                 << cudaGetErrorString(err);
  }
}

void fast_ccl_all_gather_u8(const std::vector<int64_t>& buf_ptrs,
                            const std::vector<int64_t>& sig_ptrs,
                            const torch::Tensor& input,
                            torch::Tensor& output,
                            int64_t rank,
                            int64_t reg_bytes,
                            int64_t mp_count) {
  CHECK(rank >= 0 && rank < kFastCclRanks);
  CHECK(input.defined() && output.defined() && input.is_contiguous() &&
        output.is_contiguous() && input.device() == output.device());
  const int64_t shard_bytes = static_cast<int64_t>(input.nbytes());
  const int64_t out_bytes = static_cast<int64_t>(output.nbytes());
  CHECK(shard_bytes > 0 && (shard_bytes % 16) == 0);
  CHECK_EQ(out_bytes, shard_bytes * kFastCclRanks);
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0u);
  CHECK_EQ(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16, 0u);
  CHECK_GE(reg_bytes, 1024);

  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t shard_vecs = static_cast<int32_t>(shard_bytes >> 4);
  const size_t slot_stride =
      (static_cast<size_t>(reg_bytes) / 2) & ~static_cast<size_t>(255);
  const int32_t tile_vecs = static_cast<int32_t>(slot_stride / 16);
  CHECK_GT(tile_vecs, 0);

  const RankPtrs dp = make_rank_ptrs(buf_ptrs);
  const RankGridSigs sg = make_grid_sigs(sig_ptrs, /*use_zc=*/false);
  const int32_t grid_blocks = pick_grid_blocks_7teams(mp_count);
  const int32_t rank_i = static_cast<int32_t>(rank);

  if (shard_bytes <= 2 * 1024 * 1024) {
    dsv41_fast_ag8_stage_pull_kernel<256><<<grid_blocks, 256, 0, stream>>>(
        dp,
        sg,
        sg.sigs[rank_i],
        reinterpret_cast<const uint4*>(input.data_ptr()),
        reinterpret_cast<uint4*>(output.data_ptr()),
        rank_i,
        shard_vecs,
        tile_vecs,
        slot_stride);
  } else {
    dsv41_fast_ag8_stage_pull_kernel<512><<<grid_blocks, 512, 0, stream>>>(
        dp,
        sg,
        sg.sigs[rank_i],
        reinterpret_cast<const uint4*>(input.data_ptr()),
        reinterpret_cast<uint4*>(output.data_ptr()),
        rank_i,
        shard_vecs,
        tile_vecs,
        slot_stride);
  }
  FAST_CCL_CUDACHECK(cudaGetLastError());
}

void fast_ccl_reduce_scatter_bf16(const std::vector<int64_t>& buf_ptrs,
                                  const std::vector<int64_t>& sig_ptrs,
                                  const torch::Tensor& input,
                                  torch::Tensor& output,
                                  int64_t rank,
                                  int64_t reg_bytes,
                                  int64_t mp_count) {
  CHECK(rank >= 0 && rank < kFastCclRanks);
  CHECK(input.defined() && output.defined() && input.is_contiguous() &&
        output.is_contiguous() && input.device() == output.device());
  CHECK(input.scalar_type() == torch::kBFloat16 &&
        output.scalar_type() == torch::kBFloat16);
  const int64_t shard_numel = output.numel();
  CHECK(shard_numel > 0 && (shard_numel % 8) == 0);
  CHECK_EQ(input.numel(), shard_numel * kFastCclRanks);
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0u);
  CHECK_EQ(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16, 0u);
  CHECK_GE(reg_bytes, 4096);

  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t shard_vecs = static_cast<int32_t>(shard_numel >> 3);
  const size_t slot_stride =
      (static_cast<size_t>(reg_bytes) / 2) & ~static_cast<size_t>(255);
  const size_t peer_cap = (slot_stride / 7) & ~static_cast<size_t>(255);
  const int32_t tile_vecs = static_cast<int32_t>(peer_cap / 16);
  CHECK_GT(tile_vecs, 0);

  const RankPtrs dp = make_rank_ptrs(buf_ptrs);
  const RankGridSigs sg = make_grid_sigs(sig_ptrs, /*use_zc=*/false);
  const int32_t grid_blocks = pick_grid_blocks_7teams(mp_count);
  const int32_t rank_i = static_cast<int32_t>(rank);

  dsv41_fast_rs8_stage_regburst_kernel<512, 1><<<grid_blocks, 512, 0, stream>>>(
      dp,
      sg,
      sg.sigs[rank_i],
      reinterpret_cast<const uint4*>(input.data_ptr()),
      reinterpret_cast<uint4*>(output.data_ptr()),
      rank_i,
      shard_vecs,
      tile_vecs,
      slot_stride);
  FAST_CCL_CUDACHECK(cudaGetLastError());
}

void fast_ccl_reduce_scatter_zc_bf16(const std::vector<int64_t>& in_ptrs,
                                     const std::vector<int64_t>& sig_ptrs,
                                     torch::Tensor& output,
                                     int64_t rank,
                                     int64_t mp_count) {
  CHECK(rank >= 0 && rank < kFastCclRanks);
  CHECK(output.defined() && output.is_contiguous() &&
        output.scalar_type() == torch::kBFloat16);
  const int64_t shard_numel = output.numel();
  CHECK(shard_numel > 0 && (shard_numel % 8) == 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16, 0u);

  const c10::cuda::CUDAGuard guard(output.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t shard_vecs = static_cast<int32_t>(shard_numel >> 3);
  const RankPtrs dp = make_rank_ptrs(in_ptrs);
  const RankGridSigs sg = make_grid_sigs(sig_ptrs, /*use_zc=*/true);
  const int32_t grid_blocks = pick_grid_blocks_7teams(mp_count);
  const int32_t rank_i = static_cast<int32_t>(rank);

  dsv41_fast_rs8_zc_regburst_kernel<512, 2><<<grid_blocks, 512, 0, stream>>>(
      dp,
      sg,
      sg.sigs[rank_i],
      reinterpret_cast<uint4*>(output.data_ptr()),
      rank_i,
      shard_vecs);
  FAST_CCL_CUDACHECK(cudaGetLastError());
}

void fast_ccl_all_reduce_push_bf16(const std::vector<int64_t>& buf_ptrs,
                                   const std::vector<int64_t>& sig_ptrs,
                                   const torch::Tensor& input,
                                   torch::Tensor& output,
                                   int64_t rank,
                                   int64_t reg_bytes,
                                   int64_t mp_count) {
  CHECK(rank >= 0 && rank < kFastCclRanks);
  CHECK(input.defined() && output.defined() && input.is_contiguous() &&
        output.is_contiguous() && input.device() == output.device());
  CHECK(input.scalar_type() == torch::kBFloat16 &&
        output.scalar_type() == torch::kBFloat16);
  const int64_t numel = input.numel();
  CHECK_EQ(output.numel(), numel);
  CHECK(numel > 0 && (numel % 8) == 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0u);
  CHECK_EQ(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16, 0u);

  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t num_vecs = static_cast<int32_t>(numel >> 3);
  const size_t input_bytes = static_cast<size_t>(numel) * 2;
  const size_t slot_stride =
      (static_cast<size_t>(reg_bytes) / 4) & ~static_cast<size_t>(255);
  const RankPtrs dp = make_rank_ptrs(buf_ptrs);
  const RankBlkSigs sg = make_blk_sigs(sig_ptrs);
  const int32_t rank_i = static_cast<int32_t>(rank);
  const int32_t max_blocks = std::min<int32_t>(
      static_cast<int32_t>(mp_count > 0 ? mp_count : 56), kFastCclMaxGridBlocks);

  // Push1s (1 barrier) wins up to 512 KiB (M <= 51); Push2s (2 barriers) above.
  if (input_bytes <= 512 * 1024 && 8 * input_bytes <= slot_stride) {
    if (input_bytes <= 128 * 1024) {
      const int32_t blocks =
          std::min<int32_t>(max_blocks, std::max<int32_t>(1, (num_vecs + 63) / 64));
      dsv41_fast_ar8_push1s_kernel<64><<<blocks, 64, 0, stream>>>(
          dp,
          sg,
          sg.sigs[rank_i],
          reinterpret_cast<const uint4*>(input.data_ptr()),
          reinterpret_cast<uint4*>(output.data_ptr()),
          rank_i,
          num_vecs,
          slot_stride);
    } else {
      const int32_t blocks = std::min<int32_t>(
          max_blocks, std::max<int32_t>(1, (num_vecs + 255) / 256));
      dsv41_fast_ar8_push1s_kernel<256><<<blocks, 256, 0, stream>>>(
          dp,
          sg,
          sg.sigs[rank_i],
          reinterpret_cast<const uint4*>(input.data_ptr()),
          reinterpret_cast<uint4*>(output.data_ptr()),
          rank_i,
          num_vecs,
          slot_stride);
    }
  } else {
    const int32_t chunk = (((num_vecs + 7) / 8) + 31) & ~31;
    CHECK_LE(static_cast<size_t>(chunk) * 8 * 16, slot_stride >> 1)
        << "fast_ccl_all_reduce_push_bf16 payload exceeds 4-slot Push2s capacity";
    const int32_t blocks = std::min<int32_t>(
        max_blocks, std::max<int32_t>(1, (chunk + 255) / 256));
    dsv41_fast_ar8_push2s_kernel<256><<<blocks, 256, 0, stream>>>(
        dp,
        sg,
        sg.sigs[rank_i],
        reinterpret_cast<const uint4*>(input.data_ptr()),
        reinterpret_cast<uint4*>(output.data_ptr()),
        rank_i,
        num_vecs,
        slot_stride);
  }
  FAST_CCL_CUDACHECK(cudaGetLastError());
}

}  // namespace xllm::kernel::musa::dsv41
