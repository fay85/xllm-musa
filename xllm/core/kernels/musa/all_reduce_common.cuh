/* Copyright 2026 The xLLM Authors.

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

#pragma once

#include <musa_bf16.h>
#include <musa_runtime.h>
#include <torch/types.h>

#include <cstdint>

namespace xllm::kernel::musa::tp_detail {

// IPC counter barriers and packed row reduction are adapted from SGLang's
// MUSA custom_all_reduce_rmsnorm.mu (Apache-2.0), based on vLLM custom AR.
// Copyright contributors to the vLLM and SGLang projects.

constexpr int32_t kMaxRanks = 8;
constexpr int32_t kMaxBlocks = 120;
constexpr int32_t kTp2NormBlocks = 120;
constexpr int32_t kTp4NormBlocks = 40;
static_assert(kTp2NormBlocks <= kMaxBlocks && kTp4NormBlocks <= kMaxBlocks);
constexpr int32_t kPack = 8;

struct alignas(128) Signal final {
  alignas(128) uint32_t self_counter[kMaxBlocks][kMaxRanks];
  alignas(128) uint32_t peer_counter[2][kMaxBlocks][kMaxRanks];
};

struct alignas(16) RankData final {
  const __mt_bfloat16* pointers[kMaxRanks];
};

struct alignas(16) RankSignals final {
  Signal* pointers[kMaxRanks];
};

struct alignas(16) Packet final {
  __mt_bfloat16 values[kPack];
};

struct alignas(32) FloatPacket final {
  float values[kPack];
};

struct alignas(16) RankPartials final {
  __mt_bfloat16* pointers[kMaxRanks];
};

template <int32_t Ranks, bool Start>
__device__ __forceinline__ void barrier(const RankSignals& signals,
                                        Signal* self,
                                        int32_t rank) {
  if constexpr (!Start) {
    // All reads of peer inputs must finish before a peer may overwrite them.
    __syncthreads_lm();
  }
  if (threadIdx.x < Ranks) {
    const uint32_t flag =
        atomicAdd(&self->self_counter[blockIdx.x][threadIdx.x], 1) + 1;
    uint32_t* peer = &signals.pointers[threadIdx.x]
                          ->peer_counter[flag & 1][blockIdx.x][rank];
    uint32_t* local = &self->peer_counter[flag & 1][blockIdx.x][threadIdx.x];
    atomicExch(peer, flag);
    while (atomicAdd(local, 0) != flag) {
    }
  }
  if constexpr (Start) {
    __syncthreads_lm();
  }
}

template <int32_t Ranks>
__device__ __forceinline__ void mid_barrier(const RankSignals& signals,
                                            Signal* self,
                                            int32_t rank) {
  // Ensure threadIdx.x == 0's system fence completes before threadIdx.x < Ranks
  // publish peer flags, and ensure all peer reads wait until all ranks arrive.
  __syncthreads_lm();
  if (threadIdx.x < Ranks) {
    const uint32_t flag =
        atomicAdd(&self->self_counter[blockIdx.x][threadIdx.x], 1) + 1;
    uint32_t* peer = &signals.pointers[threadIdx.x]
                          ->peer_counter[flag & 1][blockIdx.x][rank];
    uint32_t* local = &self->peer_counter[flag & 1][blockIdx.x][threadIdx.x];
    atomicExch(peer, flag);
    while (atomicAdd(local, 0) != flag) {
    }
  }
  __syncthreads_lm();
}

template <int32_t Ranks>
__device__ __forceinline__ Packet reduce_packet(const RankData& data,
                                                int32_t index) {
  FloatPacket sum{};
#pragma unroll
  for (int32_t peer = 0; peer < Ranks; ++peer) {
    const Packet input =
        reinterpret_cast<const Packet*>(data.pointers[peer])[index];
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      sum.values[element] += __bfloat162float(input.values[element]);
    }
  }
  Packet result;
#pragma unroll
  for (int32_t element = 0; element < kPack; ++element) {
    result.values[element] = __float2bfloat16(sum.values[element]);
  }
  return result;
}

RankSignals graph_signals(const torch::Tensor& rank_data,
                          const torch::Tensor& partial_pointers,
                          const torch::Tensor& signal_pointers,
                          const torch::Tensor& input,
                          int64_t rank,
                          int64_t world_size);

RankPartials scatter_tp4(const RankData* data,
                         const torch::Tensor& partial_pointers,
                         RankSignals signals,
                         int32_t rank,
                         int32_t rows,
                         int32_t packed_hidden,
                         int32_t blocks,
                         musaStream_t stream);

}  // namespace xllm::kernel::musa::tp_detail
