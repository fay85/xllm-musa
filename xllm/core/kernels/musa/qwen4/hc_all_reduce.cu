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

#include <glog/logging.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

#include "core/kernels/musa/all_reduce_common.cuh"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/qwen4/kernel_utils.cuh"

namespace xllm::kernel::musa {
using namespace tp_detail;
namespace {

constexpr int32_t kHcStreams = 4;
constexpr int32_t kHcHidden = 2048;
constexpr int32_t kHcThreads = kHcHidden / kPack;
static_assert(kHcThreads == qwen4_detail::kThreads);

struct HcBuffers {
  const Packet* streams;
  const __mt_bfloat16* injection;
  const Packet* weight;
  Packet* mixed;
  Packet* normed;
};

template <int32_t Ranks, int32_t StreamsPerBlock, bool Sharded>
__global__ void __launch_bounds__(kHcThreads)
    all_reduce_hc_norm_kernel(const RankData* data,
                              RankPartials partials,
                              RankSignals signals,
                              HcBuffers buffers,
                              int32_t rank,
                              int32_t rows,
                              float eps) {
  constexpr int32_t kGroups = kHcStreams / StreamsPerBlock;
  constexpr int32_t kWarps = qwen4_detail::kWarps;
  constexpr int32_t kWarpSize = qwen4_detail::kWarpThreads;
  const int32_t thread = threadIdx.x;
  const int32_t first_hc = (blockIdx.x % kGroups) * StreamsPerBlock;
  const int32_t stride = gridDim.x / kGroups;
  __shared__ float warp_sums[StreamsPerBlock][kWarps];
  if constexpr (!Sharded) {
    barrier<Ranks, true>(signals, signals.pointers[rank], rank);
  }
  Packet weights[StreamsPerBlock];
#pragma unroll
  for (int32_t hc = 0; hc < StreamsPerBlock; ++hc) {
    weights[hc] = buffers.weight[(first_hc + hc) * kHcThreads + thread];
  }
  for (int32_t row = blockIdx.x / kGroups; row < rows; row += stride) {
    Packet reduced;
    if constexpr (Sharded) {
      const auto* shard =
          reinterpret_cast<const Packet*>(partials.pointers[row % Ranks]);
      reduced = shard[(row / Ranks) * kHcThreads + thread];
    } else {
      reduced = reduce_packet<Ranks>(*data, row * kHcThreads + thread);
    }
    const int32_t channel = row * kHcStreams + first_hc;
    const int32_t base = channel * kHcThreads + thread;
    Packet mixed[StreamsPerBlock];
#pragma unroll
    for (int32_t hc = 0; hc < StreamsPerBlock; ++hc) {
      const float inject = __bfloat162float(buffers.injection[channel + hc]);
      const float scale = 2.0f * qwen4_detail::sigmoid_f32(inject / kHcStreams);
      const int32_t offset = base + hc * kHcThreads;
      const Packet residual = buffers.streams[offset];
      float squares = 0.0f;
#pragma unroll
      for (int32_t element = 0; element < kPack; ++element) {
        const float value = fmaf(__bfloat162float(reduced.values[element]),
                                 scale,
                                 __bfloat162float(residual.values[element]));
        mixed[hc].values[element] = __float2bfloat16_rn(value);
        const float rounded = __bfloat162float(mixed[hc].values[element]);
        squares = fmaf(rounded, rounded, squares);
      }
      buffers.mixed[offset] = mixed[hc];
      squares = qwen4_detail::warp_reduce_sum(squares);
      if (thread % kWarpSize == 0) {
        warp_sums[hc][thread / kWarpSize] = squares;
      }
    }
    __syncthreads_lm();
#pragma unroll
    for (int32_t hc = 0; hc < StreamsPerBlock; ++hc) {
      float sum = 0.0f;
#pragma unroll
      for (int32_t warp = 0; warp < kWarps; ++warp) {
        sum += warp_sums[hc][warp];
      }
      const float inv_rms = rsqrtf(sum / kHcHidden + eps);
      Packet normalized;
#pragma unroll
      for (int32_t element = 0; element < kPack; ++element) {
        const float value = __bfloat162float(mixed[hc].values[element]);
        const float gamma = __bfloat162float(weights[hc].values[element]);
        normalized.values[element] =
            __float2bfloat16_rn(value * inv_rms * (1.0f + gamma));
      }
      buffers.normed[base + hc * kHcThreads] = normalized;
    }
    if (row + stride < rows) {
      __syncthreads_lm();
    }
  }
  barrier<Ranks, false>(signals, signals.pointers[rank], rank);
}
}  // namespace

std::tuple<torch::Tensor, torch::Tensor> tp_all_reduce_qwen4_hc_norm(
    const torch::Tensor& rank_data,
    const torch::Tensor& partial_pointers,
    const torch::Tensor& signal_pointers,
    const torch::Tensor& input,
    const torch::Tensor& streams,
    const torch::Tensor& injection,
    const torch::Tensor& weight,
    int64_t rank,
    int64_t world_size,
    double eps) {
  const RankSignals signals = graph_signals(
      rank_data, partial_pointers, signal_pointers, input, rank, world_size);
  const int32_t rows = static_cast<int32_t>(input.size(0));
  CHECK_EQ(input.size(1), kHcHidden);
  CHECK(streams.sizes() == torch::IntArrayRef({rows, kHcStreams, kHcHidden}));
  CHECK(injection.sizes() == torch::IntArrayRef({rows, kHcStreams}));
  CHECK(weight.dim() == 1 && weight.numel() == kHcStreams * kHcHidden);
  for (const auto& tensor : {streams, injection, weight}) {
    CHECK(tensor.device() == input.device() &&
          tensor.scalar_type() == input.scalar_type() &&
          tensor.is_contiguous());
  }
  CHECK_EQ(reinterpret_cast<uintptr_t>(streams.data_ptr()) % alignof(Packet),
           0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % alignof(Packet), 0);
  const c10::musa::OptionalMUSAGuard guard(device_of(input));
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  auto mixed = torch::empty_like(streams);
  auto normed = torch::empty({rows, kHcStreams * kHcHidden}, streams.options());
  const HcBuffers buffers{
      static_cast<const Packet*>(streams.data_ptr()),
      static_cast<const __mt_bfloat16*>(injection.data_ptr()),
      static_cast<const Packet*>(weight.data_ptr()),
      static_cast<Packet*>(mixed.data_ptr()),
      static_cast<Packet*>(normed.data_ptr())};
  const auto* data = static_cast<const RankData*>(rank_data.data_ptr());
  const int32_t local_rank = static_cast<int32_t>(rank);
  const float epsilon = static_cast<float>(eps);
  if (world_size == 2 && rows <= kTp2NormBlocks / kHcStreams) {
    all_reduce_hc_norm_kernel<2, 1, false>
        <<<rows * kHcStreams, kHcThreads, 0, stream>>>(
            data, RankPartials{}, signals, buffers, local_rank, rows, epsilon);
  } else if (world_size == 2) {
    const int32_t blocks = std::min(rows, kTp2NormBlocks);
    all_reduce_hc_norm_kernel<2, kHcStreams, false>
        <<<blocks, kHcThreads, 0, stream>>>(
            data, RankPartials{}, signals, buffers, local_rank, rows, epsilon);
  } else if (rows <= kTp4NormBlocks) {
    all_reduce_hc_norm_kernel<4, kHcStreams, false>
        <<<rows, kHcThreads, 0, stream>>>(
            data, RankPartials{}, signals, buffers, local_rank, rows, epsilon);
  } else {
    const auto partials = scatter_tp4(data,
                                      partial_pointers,
                                      signals,
                                      local_rank,
                                      rows,
                                      kHcThreads,
                                      kTp4NormBlocks,
                                      stream);
    all_reduce_hc_norm_kernel<4, kHcStreams, true>
        <<<kTp4NormBlocks, kHcThreads, 0, stream>>>(
            data, partials, signals, buffers, local_rank, rows, epsilon);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return {mixed, normed};
}

}  // namespace xllm::kernel::musa
