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

#include <c10/cuda/CUDAGuard.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>
#include <torch/cuda.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <type_traits>

#include "core/kernels/musa/all_reduce_common.cuh"
#include "core/kernels/musa/all_reduce_norm.h"
#include "core/kernels/musa/norm_utils.cuh"

namespace xllm::kernel::musa {
using namespace tp_detail;
namespace {

// On MP31 mcc, __trap() inflates localSizeBytes to 16 KiB/thread, causing
// musaGraphInstantiate to allocate ~1 MiB * blockDim per graph executable.
// A volatile null store triggers musaErrorIllegalAddress (700) with 0B stack.
__device__ __forceinline__ void musa_device_trap() {
  *reinterpret_cast<volatile int32_t*>(static_cast<uintptr_t>(0)) = 0;
}

struct alignas(8) Fp8Packet final {
  __mt_fp8_e4m3 values[kPack];
};

struct Fp8Output final {
  __mt_fp8_e4m3* values;
  float* scales;
  __mt_bfloat16* normed_bf16;
};

template <int32_t Ranks>
__global__ void __launch_bounds__(256) all_reduce_kernel(const RankData* data,
                                                         RankSignals signals,
                                                         Signal* self,
                                                         Packet* output,
                                                         int32_t rank,
                                                         int32_t packets) {
  barrier<Ranks, true>(signals, self, rank);
  for (int32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < packets;
       index += gridDim.x * blockDim.x) {
    output[index] = reduce_packet<Ranks>(*data, index);
  }
  barrier<Ranks, false>(signals, self, rank);
}

template <int32_t Ranks>
__global__ void __launch_bounds__(256)
    reduce_scatter_kernel(RankData data,
                          const RankData* registered_data,
                          RankPartials partials,
                          RankSignals signals,
                          Signal* self,
                          int32_t rank,
                          int32_t rows,
                          int32_t packed_hidden) {
  if (registered_data != nullptr) {
    data = *registered_data;
  }
  barrier<Ranks, true>(signals, self, rank);
  const int32_t shard_rows = (rows + Ranks - 1 - rank) / Ranks;
  const int32_t packets = shard_rows * packed_hidden;
  for (int32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < packets;
       index += gridDim.x * blockDim.x) {
    const int32_t row = (index / packed_hidden) * Ranks + rank;
    const int32_t source = row * packed_hidden + index % packed_hidden;
    reinterpret_cast<Packet*>(partials.pointers[rank])[index] =
        reduce_packet<Ranks>(data, source);
  }
  // Publish every thread's shard writes before peers can gather them.
  __musa_barrier_slc();
  __syncthreads_lm();
  if (threadIdx.x == 0) {
    __threadfence_system_noflush();
  }
  barrier<Ranks, false>(signals, self, rank);
}

template <int32_t Ranks>
__global__ void __launch_bounds__(256) gather_kernel(RankPartials partials,
                                                     RankSignals signals,
                                                     Signal* self,
                                                     Packet* output,
                                                     int32_t rank,
                                                     int32_t packets,
                                                     int32_t packed_hidden) {
  for (int32_t index = blockIdx.x * blockDim.x + threadIdx.x; index < packets;
       index += gridDim.x * blockDim.x) {
    const int32_t row = index / packed_hidden;
    const int32_t source =
        (row / Ranks) * packed_hidden + index % packed_hidden;
    output[index] =
        reinterpret_cast<const Packet*>(partials.pointers[row % Ranks])[source];
  }
  // Publish input writeback before peers enter the next reduction.
  __musa_barrier_slc();
  __syncthreads_lm();
  if (threadIdx.x == 0) {
    __threadfence_system_noflush();
  }
  // All peer shard reads finish before the next reduction can reuse them.
  barrier<Ranks, false>(signals, self, rank);
}

template <int32_t Ranks,
          bool Sharded,
          typename Output,
          bool SkipEndBarrier = false>
__global__ void __launch_bounds__(1024, 1)
    all_reduce_norm_kernel(RankData data,
                           const RankData* registered_data,
                           RankPartials partials,
                           RankSignals signals,
                           Signal* self,
                           const __mt_bfloat16* residual,
                           __mt_bfloat16* residual_out,
                           Output normalized,
                           const __mt_bfloat16* weight,
                           int32_t rank,
                           int32_t rows,
                           int32_t hidden,
                           float eps) {
  if (registered_data != nullptr) {
    data = *registered_data;
  }
  __shared__ float warp_sums[32];
  const int32_t tid = threadIdx.x;
  const int32_t packed_hidden = hidden / kPack;
  if constexpr (!Sharded) {
    barrier<Ranks, true>(signals, self, rank);
  }

  for (int32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float values[kPack] = {};
    float square_sum = 0.0f;
    const int32_t index = row * packed_hidden + tid;
    Packet result;
    if (tid < packed_hidden) {
      if constexpr (Sharded) {
        const Packet sum = reinterpret_cast<const Packet*>(
            partials
                .pointers[row % Ranks])[(row / Ranks) * packed_hidden + tid];
#pragma unroll
        for (int32_t element = 0; element < kPack; ++element) {
          values[element] = __bfloat162float(sum.values[element]);
        }
      } else {
#pragma unroll
        for (int32_t peer = 0; peer < Ranks; ++peer) {
          const Packet input =
              reinterpret_cast<const Packet*>(data.pointers[peer])[index];
#pragma unroll
          for (int32_t element = 0; element < kPack; ++element) {
            values[element] += __bfloat162float(input.values[element]);
          }
        }
      }
      const Packet skip = reinterpret_cast<const Packet*>(residual)[index];
#pragma unroll
      for (int32_t element = 0; element < kPack; ++element) {
        // Match the BF16 all-reduce result before adding the residual.
        values[element] = __bfloat162float(__float2bfloat16(values[element]));
        values[element] += __bfloat162float(skip.values[element]);
        result.values[element] = __float2bfloat16(values[element]);
        square_sum += values[element] * values[element];
      }
    }
    square_sum = block_sum(square_sum, warp_sums);
    const float inv_rms = fast_rsqrt(square_sum * (1.0f / hidden) + eps);
    if (tid < packed_hidden) {
      reinterpret_cast<Packet*>(residual_out)[index] = result;
      const Packet gamma = reinterpret_cast<const Packet*>(weight)[tid];
      Packet output;
#pragma unroll
      for (int32_t element = 0; element < kPack; ++element) {
        output.values[element] =
            __float2bfloat16(values[element] * inv_rms *
                             (__bfloat162float(gamma.values[element]) + 1.0f));
      }
      if constexpr (std::is_same_v<Output, Fp8Output>) {
        if (normalized.normed_bf16 != nullptr) {
          reinterpret_cast<Packet*>(normalized.normed_bf16)[index] = output;
        }
        // Keep the existing BF16 normalization rounding before quantization.
        float maximum = 1e-10f;
#pragma unroll
        for (int32_t element = 0; element < kPack; ++element) {
          values[element] = __bfloat162float(output.values[element]);
          maximum = fmaxf(maximum, fabsf(values[element]));
        }
        maximum = fp8_group_amax(maximum);
        const float scale = maximum / kFp8E4M3Max;
        if ((tid & 15) == 0) {
          normalized.scales[row * (hidden / 128) + tid / 16] = scale;
        }
        const float inverse_scale = __fdividef(1.0f, scale);
        Fp8Packet quantized_output;
#pragma unroll
        for (int32_t element = 0; element < kPack; ++element) {
          const float value =
              fminf(kFp8E4M3Max,
                    fmaxf(-kFp8E4M3Max, values[element] * inverse_scale));
          quantized_output.values[element] = static_cast<__mt_fp8_e4m3>(value);
        }
        reinterpret_cast<Fp8Packet*>(normalized.values)[index] =
            quantized_output;
      } else {
        reinterpret_cast<Packet*>(normalized)[index] = output;
      }
    }
    __syncthreads_lm();
  }
  if constexpr (!Sharded && !SkipEndBarrier) {
    barrier<Ranks, false>(signals, self, rank);
  }
}

template <int32_t Ranks, bool SkipEndBarrier>
__global__ void __launch_bounds__(320)
    all_reduce_norm_2pack_kernel(RankData data,
                                 const RankData* registered_data,
                                 RankSignals signals,
                                 Signal* self,
                                 const __mt_bfloat16* residual,
                                 __mt_bfloat16* residual_out,
                                 Fp8Output normalized,
                                 const __mt_bfloat16* weight,
                                 int32_t rank,
                                 int32_t rows,
                                 float eps) {
  constexpr int32_t kHidden5120 = 5120;
  constexpr int32_t kPackedHidden = kHidden5120 / kPack;
  constexpr int32_t kHalfPacked = kPackedHidden / 2;
  constexpr int32_t kScaleGroups = kHidden5120 / 128;
  if (registered_data != nullptr) {
    data = *registered_data;
  }
  __shared__ float warp_sums[32];
  const int32_t tid = threadIdx.x;
  barrier<Ranks, true>(signals, self, rank);

  for (int32_t row = blockIdx.x; row < rows; row += gridDim.x) {
    float values0[kPack] = {};
    float values1[kPack] = {};
    const int32_t idx0 = row * kPackedHidden + tid;
    const int32_t idx1 = idx0 + kHalfPacked;
#pragma unroll
    for (int32_t peer = 0; peer < Ranks; ++peer) {
      const Packet in0 =
          reinterpret_cast<const Packet*>(data.pointers[peer])[idx0];
      const Packet in1 =
          reinterpret_cast<const Packet*>(data.pointers[peer])[idx1];
#pragma unroll
      for (int32_t element = 0; element < kPack; ++element) {
        values0[element] += __bfloat162float(in0.values[element]);
        values1[element] += __bfloat162float(in1.values[element]);
      }
    }
    const Packet skip0 = reinterpret_cast<const Packet*>(residual)[idx0];
    const Packet skip1 = reinterpret_cast<const Packet*>(residual)[idx1];
    Packet result0;
    Packet result1;
    float square_sum = 0.0f;
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      values0[element] = __bfloat162float(__float2bfloat16(values0[element]));
      values0[element] += __bfloat162float(skip0.values[element]);
      result0.values[element] = __float2bfloat16(values0[element]);
      square_sum += values0[element] * values0[element];

      values1[element] = __bfloat162float(__float2bfloat16(values1[element]));
      values1[element] += __bfloat162float(skip1.values[element]);
      result1.values[element] = __float2bfloat16(values1[element]);
      square_sum += values1[element] * values1[element];
    }
    square_sum = block_sum(square_sum, warp_sums);
    const float inv_rms =
        fast_rsqrt(square_sum * (1.0f / static_cast<float>(kHidden5120)) + eps);
    reinterpret_cast<Packet*>(residual_out)[idx0] = result0;
    reinterpret_cast<Packet*>(residual_out)[idx1] = result1;

    const Packet gamma0 = reinterpret_cast<const Packet*>(weight)[tid];
    const Packet gamma1 =
        reinterpret_cast<const Packet*>(weight)[tid + kHalfPacked];
    Packet output0;
    Packet output1;
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      output0.values[element] =
          __float2bfloat16(values0[element] * inv_rms *
                           (__bfloat162float(gamma0.values[element]) + 1.0f));
      output1.values[element] =
          __float2bfloat16(values1[element] * inv_rms *
                           (__bfloat162float(gamma1.values[element]) + 1.0f));
    }
    if (normalized.normed_bf16 != nullptr) {
      reinterpret_cast<Packet*>(normalized.normed_bf16)[idx0] = output0;
      reinterpret_cast<Packet*>(normalized.normed_bf16)[idx1] = output1;
    }

    float max0 = 1e-10f;
    float max1 = 1e-10f;
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      values0[element] = __bfloat162float(output0.values[element]);
      max0 = fmaxf(max0, fabsf(values0[element]));
      values1[element] = __bfloat162float(output1.values[element]);
      max1 = fmaxf(max1, fabsf(values1[element]));
    }
    max0 = fp8_group_amax(max0);
    max1 = fp8_group_amax(max1);
    const float scale0 = max0 / kFp8E4M3Max;
    const float scale1 = max1 / kFp8E4M3Max;
    if ((tid & 15) == 0) {
      normalized.scales[row * kScaleGroups + tid / 16] = scale0;
      normalized.scales[row * kScaleGroups + (tid + kHalfPacked) / 16] = scale1;
    }
    const float inv_scale0 = __fdividef(1.0f, scale0);
    const float inv_scale1 = __fdividef(1.0f, scale1);
    Fp8Packet q_out0;
    Fp8Packet q_out1;
#pragma unroll
    for (int32_t element = 0; element < kPack; ++element) {
      q_out0.values[element] = static_cast<__mt_fp8_e4m3>(fminf(
          kFp8E4M3Max, fmaxf(-kFp8E4M3Max, values0[element] * inv_scale0)));
      q_out1.values[element] = static_cast<__mt_fp8_e4m3>(fminf(
          kFp8E4M3Max, fmaxf(-kFp8E4M3Max, values1[element] * inv_scale1)));
    }
    reinterpret_cast<Fp8Packet*>(normalized.values)[idx0] = q_out0;
    reinterpret_cast<Fp8Packet*>(normalized.values)[idx1] = q_out1;
    __syncthreads_lm();
  }
  if constexpr (!SkipEndBarrier) {
    barrier<Ranks, false>(signals, self, rank);
  }
}

}  // namespace

RankSignals tp_detail::graph_signals(const torch::Tensor& rank_data,
                                     const torch::Tensor& partial_pointers,
                                     const torch::Tensor& signal_pointers,
                                     const torch::Tensor& input,
                                     int64_t rank,
                                     int64_t world_size) {
  CHECK(world_size == 2 || world_size == 4);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK(input.dim() == 2 && input.is_contiguous());
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(input.size(1) > 0 && input.size(1) <= 8192 &&
        input.size(1) % kPack == 0);
  CHECK(input.size(0) > 0 && input.size(0) <= INT32_MAX / input.size(1));
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  for (const torch::Tensor& pointers :
       {rank_data, partial_pointers, signal_pointers}) {
    CHECK(pointers.scalar_type() == torch::kInt64);
    CHECK(pointers.is_contiguous() && pointers.numel() == kMaxRanks);
  }
  CHECK(signal_pointers.device().type() == torch::kCPU);
  CHECK(partial_pointers.device().type() == torch::kCPU);
  CHECK(rank_data.device() == input.device());
  CHECK_EQ(
      reinterpret_cast<uintptr_t>(rank_data.data_ptr()) % alignof(RankData), 0);
  RankSignals signals{};
  const int64_t* pointers = signal_pointers.data_ptr<int64_t>();
  for (int32_t peer = 0; peer < world_size; ++peer) {
    CHECK(pointers[peer] != 0 && pointers[peer] % alignof(Signal) == 0);
    signals.pointers[peer] = reinterpret_cast<Signal*>(pointers[peer]);
  }
  return signals;
}

RankPartials tp_detail::scatter_tp4(const RankData* data,
                                    const torch::Tensor& partial_pointers,
                                    RankSignals signals,
                                    int32_t rank,
                                    int32_t rows,
                                    int32_t packed_hidden,
                                    int32_t blocks,
                                    musaStream_t stream) {
  RankPartials partials{};
  const int64_t* shard_pointers = partial_pointers.data_ptr<int64_t>();
  for (int32_t peer = 0; peer < 4; ++peer) {
    CHECK(shard_pointers[peer] != 0 && shard_pointers[peer] % 16 == 0);
    partials.pointers[peer] =
        reinterpret_cast<__mt_bfloat16*>(shard_pointers[peer]);
  }
  reduce_scatter_kernel<4><<<blocks, 256, 0, stream>>>(RankData{},
                                                       data,
                                                       partials,
                                                       signals,
                                                       signals.pointers[rank],
                                                       rank,
                                                       rows,
                                                       packed_hidden);
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return partials;
}

int64_t tp_norm_signal_size() { return sizeof(Signal); }

torch::Tensor tp_all_reduce(const torch::Tensor& rank_data,
                            const torch::Tensor& partial_pointers,
                            const torch::Tensor& signal_pointers,
                            const torch::Tensor& input,
                            int64_t rank,
                            int64_t world_size) {
  const RankSignals signals = graph_signals(
      rank_data, partial_pointers, signal_pointers, input, rank, world_size);
  const c10::cuda::CUDAGuard guard(input.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const int32_t packets = static_cast<int32_t>(input.numel() / kPack);
  const bool two_stage = world_size == 4 && packets > kTp4NormBlocks * 256;
  // Reduce-scatter finishes peer input reads before gather writes them back.
  torch::Tensor output = two_stage ? input : torch::empty_like(input);
  const int32_t block_limit = world_size == 2 ? kMaxBlocks : kTp4NormBlocks;
  const int32_t blocks = std::min<int32_t>(block_limit, (packets + 255) / 256);
  const RankData* data = static_cast<const RankData*>(rank_data.data_ptr());
  if (world_size == 2) {
    all_reduce_kernel<2>
        <<<blocks, 256, 0, stream>>>(data,
                                     signals,
                                     signals.pointers[rank],
                                     static_cast<Packet*>(output.data_ptr()),
                                     static_cast<int32_t>(rank),
                                     packets);
  } else if (!two_stage) {
    all_reduce_kernel<4>
        <<<blocks, 256, 0, stream>>>(data,
                                     signals,
                                     signals.pointers[rank],
                                     static_cast<Packet*>(output.data_ptr()),
                                     static_cast<int32_t>(rank),
                                     packets);
  } else {
    const int32_t rows = static_cast<int32_t>(input.size(0));
    const int32_t packed_hidden = static_cast<int32_t>(input.size(1) / kPack);
    const auto partials = scatter_tp4(data,
                                      partial_pointers,
                                      signals,
                                      rank,
                                      rows,
                                      packed_hidden,
                                      blocks,
                                      stream);
    gather_kernel<4>
        <<<blocks, 256, 0, stream>>>(partials,
                                     signals,
                                     signals.pointers[rank],
                                     static_cast<Packet*>(output.data_ptr()),
                                     static_cast<int32_t>(rank),
                                     packets,
                                     packed_hidden);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return output;
}

torch::Tensor tp_norm_staging_view(const torch::Tensor& rank_data,
                                   int64_t rank,
                                   int64_t rows,
                                   int64_t hidden,
                                   torch::Device device) {
  CHECK(rank_data.device().type() == torch::kCPU &&
        rank_data.scalar_type() == torch::kInt64);
  CHECK(rank_data.is_contiguous() && rank_data.numel() == kMaxRanks);
  CHECK(rank >= 0 && rank < kMaxRanks);
  CHECK(hidden > 0 && hidden <= 8192 && hidden % kPack == 0);
  CHECK(rows > 0 && rows <= INT32_MAX / hidden);
  CHECK(device.type() == torch::kPrivateUse1 && device.has_index());
  const int64_t pointer = rank_data.data_ptr<int64_t>()[rank];
  CHECK(pointer != 0 && pointer % 16 == 0);
  // The cached communicator owns the IPC allocation for the worker lifetime.
  return torch::from_blob(
      reinterpret_cast<void*>(pointer),
      {rows, hidden},
      torch::TensorOptions().dtype(torch::kBFloat16).device(device));
}

namespace {

template <bool Quantized>
void launch_tp_norm(const torch::Tensor& rank_data,
                    const torch::Tensor& partial_pointers,
                    const torch::Tensor& signal_pointers,
                    const torch::Tensor& input,
                    const torch::Tensor& residual,
                    torch::Tensor& residual_out,
                    torch::Tensor& output,
                    const std::optional<torch::Tensor>& scales,
                    const torch::Tensor& weight,
                    int64_t staging_pointer,
                    int64_t rank,
                    int64_t world_size,
                    double eps,
                    bool skip_end_barrier) {
  RankData data{};
  const RankData* registered_data = nullptr;
  CHECK_EQ(rank_data.numel(), kMaxRanks);
  CHECK(rank_data.is_contiguous());
  CHECK_EQ(rank_data.scalar_type(), torch::kInt64);
  if (staging_pointer == 0) {
    CHECK_NE(rank_data.device().type(), torch::kCPU);
    CHECK_EQ(rank_data.device().type(), input.device().type());
    CHECK_EQ(rank_data.get_device(), input.get_device());
    registered_data = static_cast<const RankData*>(rank_data.data_ptr());
  } else {
    CHECK_EQ(rank_data.device().type(), torch::kCPU);
    const int64_t* input_pointers =
        static_cast<const int64_t*>(rank_data.data_ptr());
    for (int32_t peer = 0; peer < world_size; ++peer) {
      data.pointers[peer] =
          reinterpret_cast<const __mt_bfloat16*>(input_pointers[peer]);
    }
  }
  RankPartials partials{};
  CHECK_EQ(partial_pointers.device().type(), torch::kCPU);
  const int64_t* shard_pointers =
      static_cast<const int64_t*>(partial_pointers.data_ptr());
  for (int32_t peer = 0; peer < world_size; ++peer) {
    partials.pointers[peer] =
        reinterpret_cast<__mt_bfloat16*>(shard_pointers[peer]);
  }
  RankSignals signals{};
  const int64_t* pointers =
      static_cast<const int64_t*>(signal_pointers.data_ptr());
  for (int32_t peer = 0; peer < world_size; ++peer) {
    signals.pointers[peer] = reinterpret_cast<Signal*>(pointers[peer]);
  }
  const c10::cuda::CUDAGuard guard(input.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const size_t bytes = static_cast<size_t>(input.size(0) * input.size(1)) * 2;
  if (staging_pointer != 0 &&
      input.data_ptr() != reinterpret_cast<void*>(staging_pointer)) {
    CHECK_EQ(musaMemcpyAsync(reinterpret_cast<void*>(staging_pointer),
                             input.data_ptr(),
                             bytes,
                             musaMemcpyDeviceToDevice,
                             stream),
             musaSuccess);
  }
  const int32_t rows = static_cast<int32_t>(input.size(0));
  const int32_t hidden = static_cast<int32_t>(input.size(1));
  const int32_t threads = ((hidden / kPack + 31) / 32) * 32;
  const int32_t blocks =
      world_size == 4 && rows > 1024
          ? rows
          : std::min<int32_t>(world_size == 2 ? kTp2NormBlocks : kTp4NormBlocks,
                              rows);
  // Sharded gather does not access Signal; only barrier grids are bounded.
  if (blocks == 0) {
    return;
  }
  using Output = std::conditional_t<Quantized, Fp8Output, __mt_bfloat16*>;
  Output destination;
  if constexpr (Quantized) {
    destination = {static_cast<__mt_fp8_e4m3*>(output.data_ptr()),
                   scales->data_ptr<float>(),
                   nullptr};
  } else {
    destination = static_cast<__mt_bfloat16*>(output.data_ptr());
  }
#define XLLM_LAUNCH_AR_NORM(ranks, sharded, skip_end)             \
  all_reduce_norm_kernel<ranks, sharded, Output, skip_end>        \
      <<<blocks, threads, 0, stream>>>(                           \
          data,                                                   \
          registered_data,                                        \
          partials,                                               \
          signals,                                                \
          signals.pointers[rank],                                 \
          static_cast<const __mt_bfloat16*>(residual.data_ptr()), \
          static_cast<__mt_bfloat16*>(residual_out.data_ptr()),   \
          destination,                                            \
          static_cast<const __mt_bfloat16*>(weight.data_ptr()),   \
          static_cast<int32_t>(rank),                             \
          rows,                                                   \
          hidden,                                                 \
          static_cast<float>(eps))
  if (world_size == 2) {
    if (skip_end_barrier) {
      XLLM_LAUNCH_AR_NORM(2, false, true);
    } else {
      XLLM_LAUNCH_AR_NORM(2, false, false);
    }
  } else if (rows > 1024) {
    const int32_t shard_blocks = std::min<int32_t>(
        kMaxBlocks, (((rows + 3) / 4) * (hidden / kPack) + 255) / 256);
    reduce_scatter_kernel<4>
        <<<shard_blocks, 256, 0, stream>>>(data,
                                           registered_data,
                                           partials,
                                           signals,
                                           signals.pointers[rank],
                                           static_cast<int32_t>(rank),
                                           rows,
                                           hidden / kPack);
    XLLM_LAUNCH_AR_NORM(4, true, false);
    // The next call's start barrier cannot publish on a rank until this
    // stream has finished all gather CTAs. Every peer must reach that barrier
    // before overwriting any partials. Gather reads only partials, so staging
    // the next input before the barrier is safe; no separate end kernel is
    // needed. This also holds when the next call changes its row count.
  } else if (skip_end_barrier) {
    XLLM_LAUNCH_AR_NORM(4, false, true);
  } else {
    XLLM_LAUNCH_AR_NORM(4, false, false);
  }
#undef XLLM_LAUNCH_AR_NORM
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>>
tp_all_reduce_gemma_rms_norm(const torch::Tensor& rank_data,
                             const torch::Tensor& partial_pointers,
                             const torch::Tensor& signal_pointers,
                             const torch::Tensor& input,
                             const torch::Tensor& residual,
                             const torch::Tensor& weight,
                             int64_t staging_pointer,
                             int64_t rank,
                             int64_t world_size,
                             double eps,
                             bool quantized,
                             bool skip_end_barrier) {
  CHECK(world_size == 2 || world_size == 4);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK(input.dim() == 2 && input.is_contiguous());
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(input.size(1) > 0 && input.size(1) <= 8192 &&
        input.size(1) % kPack == 0);
  CHECK(input.size(0) > 0 && input.size(0) <= INT32_MAX / input.size(1));
  CHECK(residual.sizes() == input.sizes() && residual.is_contiguous());
  CHECK(residual.device() == input.device() &&
        residual.scalar_type() == input.scalar_type());
  CHECK(weight.dim() == 1 && weight.size(0) == input.size(1) &&
        weight.is_contiguous());
  CHECK(weight.device() == input.device() &&
        weight.scalar_type() == input.scalar_type());
  CHECK(!quantized || input.size(1) % 128 == 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);
  for (const torch::Tensor& pointers : {partial_pointers, signal_pointers}) {
    CHECK(pointers.device().type() == torch::kCPU &&
          pointers.scalar_type() == torch::kInt64);
    CHECK(pointers.is_contiguous() && pointers.numel() == kMaxRanks);
  }
  torch::Tensor output =
      torch::empty(input.sizes(),
                   input.options().dtype(quantized ? torch::kFloat8_e4m3fn
                                                   : torch::kBFloat16));
  torch::Tensor residual_out = torch::empty_like(input);
  std::optional<torch::Tensor> scales =
      quantized ? std::optional<torch::Tensor>(
                      torch::empty({input.size(0), input.size(1) / 128},
                                   input.options().dtype(torch::kFloat32)))
                : std::nullopt;
  if (quantized) {
    launch_tp_norm<true>(rank_data,
                         partial_pointers,
                         signal_pointers,
                         input,
                         residual,
                         residual_out,
                         output,
                         scales,
                         weight,
                         staging_pointer,
                         rank,
                         world_size,
                         eps,
                         skip_end_barrier);
  } else {
    launch_tp_norm<false>(rank_data,
                          partial_pointers,
                          signal_pointers,
                          input,
                          residual,
                          residual_out,
                          output,
                          scales,
                          weight,
                          staging_pointer,
                          rank,
                          world_size,
                          eps,
                          skip_end_barrier);
  }
  return {output, residual_out, scales};
}

void tp_all_reduce_gemma_rms_norm_quant_out(
    const torch::Tensor& rank_data,
    const torch::Tensor& partial_pointers,
    const torch::Tensor& signal_pointers,
    const torch::Tensor& input,
    const torch::Tensor& residual,
    torch::Tensor& residual_out,
    torch::Tensor& output_q,
    torch::Tensor& output_s,
    const std::optional<torch::Tensor>& normed_bf16_out,
    const torch::Tensor& weight,
    int64_t staging_pointer,
    int64_t rank,
    int64_t world_size,
    double eps,
    bool skip_end_barrier) {
  CHECK(world_size == 2 || world_size == 4);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK(input.dim() == 2 && input.is_contiguous());
  CHECK(input.scalar_type() == torch::kBFloat16);
  CHECK(input.size(1) > 0 && input.size(1) <= 8192 && input.size(1) % 128 == 0);
  CHECK(input.size(0) > 0 && input.size(0) <= INT32_MAX / input.size(1));
  CHECK_EQ(residual.device(), input.device());
  CHECK_EQ(residual_out.device(), input.device());
  CHECK_EQ(output_q.device(), input.device());
  CHECK_EQ(output_s.device(), input.device());
  CHECK_EQ(weight.device(), input.device());
  CHECK(residual.scalar_type() == torch::kBFloat16);
  CHECK(residual_out.scalar_type() == torch::kBFloat16);
  CHECK(output_q.scalar_type() == torch::kFloat8_e4m3fn);
  CHECK(output_s.scalar_type() == torch::kFloat32);
  CHECK(weight.scalar_type() == torch::kBFloat16);
  CHECK(residual.sizes() == input.sizes() && residual.is_contiguous());
  CHECK(residual_out.sizes() == input.sizes() && residual_out.is_contiguous());
  CHECK(output_q.sizes() == input.sizes() && output_q.is_contiguous());
  CHECK(output_s.sizes() ==
            torch::IntArrayRef({input.size(0), input.size(1) / 128}) &&
        output_s.is_contiguous());
  CHECK(weight.dim() == 1 && weight.size(0) == input.size(1) &&
        weight.is_contiguous());
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(residual.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(residual_out.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);
  CHECK_EQ(
      reinterpret_cast<uintptr_t>(output_q.data_ptr()) % alignof(Fp8Packet), 0);

  RankData data{};
  const RankData* registered_data = nullptr;
  if (staging_pointer == 0) {
    registered_data = static_cast<const RankData*>(rank_data.data_ptr());
  } else {
    const int64_t* input_pointers =
        static_cast<const int64_t*>(rank_data.data_ptr());
    for (int32_t peer = 0; peer < world_size; ++peer) {
      data.pointers[peer] =
          reinterpret_cast<const __mt_bfloat16*>(input_pointers[peer]);
    }
  }
  RankPartials partials{};
  const int64_t* shard_pointers =
      static_cast<const int64_t*>(partial_pointers.data_ptr());
  for (int32_t peer = 0; peer < world_size; ++peer) {
    partials.pointers[peer] =
        reinterpret_cast<__mt_bfloat16*>(shard_pointers[peer]);
  }
  RankSignals signals{};
  const int64_t* pointers =
      static_cast<const int64_t*>(signal_pointers.data_ptr());
  for (int32_t peer = 0; peer < world_size; ++peer) {
    signals.pointers[peer] = reinterpret_cast<Signal*>(pointers[peer]);
  }
  const c10::cuda::CUDAGuard guard(input.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const size_t bytes = static_cast<size_t>(input.size(0) * input.size(1)) * 2;
  if (staging_pointer != 0 &&
      input.data_ptr() != reinterpret_cast<void*>(staging_pointer)) {
    CHECK_EQ(musaMemcpyAsync(reinterpret_cast<void*>(staging_pointer),
                             input.data_ptr(),
                             bytes,
                             musaMemcpyDeviceToDevice,
                             stream),
             musaSuccess);
  }
  const int32_t rows = static_cast<int32_t>(input.size(0));
  const int32_t hidden = static_cast<int32_t>(input.size(1));
  const int32_t threads = ((hidden / kPack + 31) / 32) * 32;
  const int32_t blocks =
      world_size == 4 && rows > 1024
          ? rows
          : std::min<int32_t>(world_size == 2 ? kTp2NormBlocks : kTp4NormBlocks,
                              rows);
  if (blocks == 0) {
    return;
  }
  __mt_bfloat16* normed_bf16_ptr = nullptr;
  if (normed_bf16_out.has_value() && normed_bf16_out->defined()) {
    CHECK_EQ(normed_bf16_out->device(), input.device());
    CHECK(normed_bf16_out->scalar_type() == torch::kBFloat16);
    CHECK(normed_bf16_out->sizes() == input.sizes() &&
          normed_bf16_out->is_contiguous());
    CHECK_EQ(reinterpret_cast<uintptr_t>(normed_bf16_out->data_ptr()) % 16, 0);
    normed_bf16_ptr = static_cast<__mt_bfloat16*>(normed_bf16_out->data_ptr());
  }
  Fp8Output destination{static_cast<__mt_fp8_e4m3*>(output_q.data_ptr()),
                        output_s.data_ptr<float>(),
                        normed_bf16_ptr};
#define XLLM_LAUNCH_AR_NORM_OUT(ranks, sharded, skip_end)         \
  all_reduce_norm_kernel<ranks, sharded, Fp8Output, skip_end>     \
      <<<blocks, threads, 0, stream>>>(                           \
          data,                                                   \
          registered_data,                                        \
          partials,                                               \
          signals,                                                \
          signals.pointers[rank],                                 \
          static_cast<const __mt_bfloat16*>(residual.data_ptr()), \
          static_cast<__mt_bfloat16*>(residual_out.data_ptr()),   \
          destination,                                            \
          static_cast<const __mt_bfloat16*>(weight.data_ptr()),   \
          static_cast<int32_t>(rank),                             \
          rows,                                                   \
          hidden,                                                 \
          static_cast<float>(eps))
  if (world_size == 2) {
    if (hidden == 5120) {
      if (skip_end_barrier) {
        all_reduce_norm_2pack_kernel<2, true><<<blocks, 320, 0, stream>>>(
            data,
            registered_data,
            signals,
            signals.pointers[rank],
            static_cast<const __mt_bfloat16*>(residual.data_ptr()),
            static_cast<__mt_bfloat16*>(residual_out.data_ptr()),
            destination,
            static_cast<const __mt_bfloat16*>(weight.data_ptr()),
            static_cast<int32_t>(rank),
            rows,
            static_cast<float>(eps));
      } else {
        all_reduce_norm_2pack_kernel<2, false><<<blocks, 320, 0, stream>>>(
            data,
            registered_data,
            signals,
            signals.pointers[rank],
            static_cast<const __mt_bfloat16*>(residual.data_ptr()),
            static_cast<__mt_bfloat16*>(residual_out.data_ptr()),
            destination,
            static_cast<const __mt_bfloat16*>(weight.data_ptr()),
            static_cast<int32_t>(rank),
            rows,
            static_cast<float>(eps));
      }
    } else if (skip_end_barrier) {
      all_reduce_norm_kernel<2, false, Fp8Output, true>
          <<<blocks, threads, 0, stream>>>(
              data,
              registered_data,
              partials,
              signals,
              signals.pointers[rank],
              static_cast<const __mt_bfloat16*>(residual.data_ptr()),
              static_cast<__mt_bfloat16*>(residual_out.data_ptr()),
              destination,
              static_cast<const __mt_bfloat16*>(weight.data_ptr()),
              static_cast<int32_t>(rank),
              rows,
              hidden,
              static_cast<float>(eps));
    } else {
      XLLM_LAUNCH_AR_NORM_OUT(2, false, false);
    }
  } else if (rows > 1024) {
    const int32_t shard_blocks = std::min<int32_t>(
        kMaxBlocks, (((rows + 3) / 4) * (hidden / kPack) + 255) / 256);
    reduce_scatter_kernel<4>
        <<<shard_blocks, 256, 0, stream>>>(data,
                                           registered_data,
                                           partials,
                                           signals,
                                           signals.pointers[rank],
                                           static_cast<int32_t>(rank),
                                           rows,
                                           hidden / kPack);
    XLLM_LAUNCH_AR_NORM_OUT(4, true, false);
  } else if (skip_end_barrier) {
    XLLM_LAUNCH_AR_NORM_OUT(4, false, true);
  } else {
    XLLM_LAUNCH_AR_NORM_OUT(4, false, false);
  }
#undef XLLM_LAUNCH_AR_NORM_OUT
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

namespace {

struct alignas(16) BroadcastBufs final {
  void* pointers[kMaxRanks];
};

template <int32_t Ranks>
__global__ void __launch_bounds__(256)
    ipc_all_gather_last_dim_kernel(BroadcastBufs staging,
                                   RankSignals signals,
                                   Signal* self,
                                   const uint4* __restrict__ input_chunk,
                                   uint4* __restrict__ output_chunk,
                                   int32_t chunk_rows,
                                   int32_t local_vecs,
                                   int32_t rank) {
  const int32_t total_vecs = chunk_rows * local_vecs;
  const int32_t out_row_vecs = local_vecs * Ranks;
  uint4* local_staging = static_cast<uint4*>(staging.pointers[rank]);
  for (int32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vecs;
       idx += gridDim.x * blockDim.x) {
    const int32_t r = idx / local_vecs;
    const int32_t c = idx % local_vecs;
    const uint4 v = input_chunk[idx];
    local_staging[idx] = v;
    output_chunk[static_cast<int64_t>(r) * out_row_vecs +
                 static_cast<int64_t>(rank) * local_vecs + c] = v;
  }
  __musa_barrier_slc();
  __syncthreads_lm();
  if (threadIdx.x == 0) {
    __threadfence_system_noflush();
  }
  mid_barrier<Ranks>(signals, self, rank);
  const int32_t peer = 1 - rank;
  const uint4* peer_staging = static_cast<const uint4*>(staging.pointers[peer]);
  for (int32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_vecs;
       idx += gridDim.x * blockDim.x) {
    const int32_t r = idx / local_vecs;
    const int32_t c = idx % local_vecs;
    output_chunk[static_cast<int64_t>(r) * out_row_vecs +
                 static_cast<int64_t>(peer) * local_vecs + c] =
        peer_staging[idx];
  }
  barrier<Ranks, false>(signals, self, rank);
}

struct alignas(16) ArgmaxPair {
  float val;
  int32_t pad;
  int64_t idx;
};

template <int32_t Ranks>
__global__ void __launch_bounds__(256)
    ipc_argmax_reduce_kernel(BroadcastBufs bufs,
                             RankSignals signals,
                             Signal* self,
                             const float* __restrict__ local_values,
                             const int64_t* __restrict__ local_indices,
                             int64_t* __restrict__ global_indices,
                             int32_t rows,
                             int64_t id_offset,
                             int32_t rank) {
  auto* local_buf = static_cast<ArgmaxPair*>(bufs.pointers[rank]);
  const int64_t rank_offset = static_cast<int64_t>(rank) * id_offset;
  for (int32_t i = threadIdx.x; i < rows; i += blockDim.x) {
    local_buf[i] =
        ArgmaxPair{local_values[i], 0, local_indices[i] + rank_offset};
  }
  __musa_barrier_slc();
  __syncthreads_lm();
  if (threadIdx.x == 0) {
    __threadfence_system_noflush();
  }
  mid_barrier<Ranks>(signals, self, rank);
  const auto* buf0 = static_cast<const ArgmaxPair*>(bufs.pointers[0]);
  const auto* buf1 = static_cast<const ArgmaxPair*>(bufs.pointers[1]);
  for (int32_t i = threadIdx.x; i < rows; i += blockDim.x) {
    const ArgmaxPair p0 = buf0[i];
    const ArgmaxPair p1 = buf1[i];
    const bool nan0 = isnan(p0.val);
    const bool nan1 = isnan(p1.val);
    bool pick1 = false;
    if (nan0 != nan1) {
      pick1 = nan1;
    } else if (nan0 && nan1) {
      pick1 = p1.idx < p0.idx;
    } else {
      pick1 = (p1.val > p0.val) || (p1.val == p0.val && p1.idx < p0.idx);
    }
    global_indices[i] = pick1 ? p1.idx : p0.idx;
  }
  barrier<Ranks, false>(signals, self, rank);
}

void check_cpu_pointer_table(const torch::Tensor& pointers) {
  CHECK(pointers.defined() && pointers.device().type() == torch::kCPU &&
        pointers.scalar_type() == torch::kInt64 && pointers.is_contiguous() &&
        pointers.numel() == kMaxRanks);
}

}  // namespace

void tp_ipc_all_gather_last_dim(const torch::Tensor& buffer_ptrs_cpu,
                                const torch::Tensor& signal_ptrs_cpu,
                                const torch::Tensor& input,
                                torch::Tensor& output,
                                int64_t rank,
                                int64_t world_size,
                                int64_t max_chunk_bytes) {
  CHECK_EQ(world_size, 2);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(input.device().type() == torch::kPrivateUse1 && input.is_contiguous());
  CHECK(output.device() == input.device() && output.is_contiguous());
  CHECK_EQ(output.scalar_type(), input.scalar_type());
  CHECK(input.dim() == 2 && output.dim() == 2);
  CHECK_EQ(output.size(0), input.size(0));
  CHECK_EQ(output.size(1), input.size(1) * world_size);

  const int64_t rows = input.size(0);
  const int64_t local_row_bytes =
      input.size(1) * static_cast<int64_t>(input.element_size());
  CHECK_GT(rows, 0);
  CHECK_GT(local_row_bytes, 0);
  CHECK_EQ(local_row_bytes % 16, 0);
  CHECK_LE(local_row_bytes, max_chunk_bytes);
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16, 0);

  check_cpu_pointer_table(buffer_ptrs_cpu);
  check_cpu_pointer_table(signal_ptrs_cpu);
  BroadcastBufs staging{};
  const int64_t* b_ptrs = buffer_ptrs_cpu.data_ptr<int64_t>();
  for (int32_t peer = 0; peer < world_size; ++peer) {
    CHECK(b_ptrs[peer] != 0 && b_ptrs[peer] % alignof(uint4) == 0);
    staging.pointers[peer] = reinterpret_cast<void*>(b_ptrs[peer]);
  }
  RankSignals signals{};
  const int64_t* s_ptrs = signal_ptrs_cpu.data_ptr<int64_t>();
  for (int32_t peer = 0; peer < world_size; ++peer) {
    CHECK(s_ptrs[peer] != 0 && s_ptrs[peer] % alignof(Signal) == 0);
    signals.pointers[peer] = reinterpret_cast<Signal*>(s_ptrs[peer]);
  }

  const int32_t local_vecs = static_cast<int32_t>(local_row_bytes / 16);
  const int64_t max_chunk_rows =
      std::max<int64_t>(1, max_chunk_bytes / local_row_bytes);
  constexpr int32_t kGatherBlocks = 60;
  static_assert(kGatherBlocks <= kMaxBlocks);

  const c10::cuda::CUDAGuard guard(input.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const auto* base_in = static_cast<const uint4*>(input.data_ptr());
  auto* base_out = static_cast<uint4*>(output.data_ptr());
  for (int64_t r0 = 0; r0 < rows; r0 += max_chunk_rows) {
    const int32_t chunk_rows =
        static_cast<int32_t>(std::min(rows - r0, max_chunk_rows));
    const int32_t total_vecs = chunk_rows * local_vecs;
    const int32_t blocks = std::min<int32_t>(
        kGatherBlocks, std::max<int32_t>(1, (total_vecs + 1023) / 1024));
    const uint4* in_chunk = base_in + r0 * local_vecs;
    uint4* out_chunk = base_out + r0 * (local_vecs * world_size);
    ipc_all_gather_last_dim_kernel<2>
        <<<blocks, 256, 0, stream>>>(staging,
                                     signals,
                                     signals.pointers[rank],
                                     in_chunk,
                                     out_chunk,
                                     chunk_rows,
                                     local_vecs,
                                     static_cast<int32_t>(rank));
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

namespace {

template <typename IdT, int32_t Ranks>
__global__ void __launch_bounds__(256)
    ipc_embed_all_gather_kernel(BroadcastBufs staging,
                                RankSignals signals,
                                Signal* self,
                                const IdT* __restrict__ ids,
                                const uint4* __restrict__ weight,
                                uint4* __restrict__ output,
                                int32_t chunk_rows,
                                int64_t vocab_size,
                                int32_t local_vecs,
                                int32_t rank) {
  const int32_t out_row_vecs = local_vecs * Ranks;
  uint4* local_staging = static_cast<uint4*>(staging.pointers[rank]);
  for (int32_t r = blockIdx.x; r < chunk_rows; r += gridDim.x) {
    const int64_t tok = static_cast<int64_t>(ids[r]);
    if (tok < 0 || tok >= vocab_size) {
      musa_device_trap();
    }
    const uint4* w_row = weight + tok * local_vecs;
    for (int32_t c = threadIdx.x; c < local_vecs; c += blockDim.x) {
      const uint4 v = w_row[c];
      local_staging[static_cast<int64_t>(r) * local_vecs + c] = v;
      output[static_cast<int64_t>(r) * out_row_vecs +
             static_cast<int64_t>(rank) * local_vecs + c] = v;
    }
  }
  __musa_barrier_slc();
  __syncthreads_lm();
  if (threadIdx.x == 0) {
    __threadfence_system_noflush();
  }
  mid_barrier<Ranks>(signals, self, rank);
  const int32_t peer = 1 - rank;
  const uint4* peer_staging = static_cast<const uint4*>(staging.pointers[peer]);
  for (int32_t r = blockIdx.x; r < chunk_rows; r += gridDim.x) {
    for (int32_t c = threadIdx.x; c < local_vecs; c += blockDim.x) {
      output[static_cast<int64_t>(r) * out_row_vecs +
             static_cast<int64_t>(peer) * local_vecs + c] =
          peer_staging[static_cast<int64_t>(r) * local_vecs + c];
    }
  }
  barrier<Ranks, false>(signals, self, rank);
}

template <typename IdT, int32_t Ranks>
__global__ void __launch_bounds__(1024, 1)
    ipc_embed_all_gather_gemma_rmsnorm_kernel(
        BroadcastBufs staging,
        RankSignals signals,
        Signal* self,
        const IdT* __restrict__ ids,
        const uint4* __restrict__ weight,
        const __mt_bfloat16* __restrict__ gamma,
        __mt_bfloat16* __restrict__ normed_out,
        __mt_bfloat16* __restrict__ residual_out,
        int32_t chunk_rows,
        int64_t vocab_size,
        int32_t local_vecs,
        int32_t full_vecs,
        int32_t hidden,
        float eps,
        int32_t rank) {
  __shared__ float warp_sums[32];
  uint4* local_staging = static_cast<uint4*>(staging.pointers[rank]);
  for (int32_t r = blockIdx.x; r < chunk_rows; r += gridDim.x) {
    const int64_t tok = static_cast<int64_t>(ids[r]);
    if (tok < 0 || tok >= vocab_size) {
      musa_device_trap();
    }
    const uint4* w_row = weight + tok * local_vecs;
    for (int32_t c = threadIdx.x; c < local_vecs; c += blockDim.x) {
      local_staging[static_cast<int64_t>(r) * local_vecs + c] = w_row[c];
    }
  }
  __musa_barrier_slc();
  __syncthreads_lm();
  if (threadIdx.x == 0) {
    __threadfence_system_noflush();
  }
  mid_barrier<Ranks>(signals, self, rank);
  const auto* buf0 = static_cast<const Packet*>(staging.pointers[0]);
  const auto* buf1 = static_cast<const Packet*>(staging.pointers[1]);
  const Packet* g_ptr = reinterpret_cast<const Packet*>(gamma);
  auto* norm_p = reinterpret_cast<Packet*>(normed_out);
  auto* res_p = reinterpret_cast<Packet*>(residual_out);
  for (int32_t r = blockIdx.x; r < chunk_rows; r += gridDim.x) {
    const int64_t out_base = static_cast<int64_t>(r) * full_vecs;
    const int64_t stg_base = static_cast<int64_t>(r) * local_vecs;
    float sq_sum = 0.0f;
    Packet p_reg;
    const int32_t tid = threadIdx.x;
    if (tid < full_vecs) {
      const bool from_r1 = tid >= local_vecs;
      const int32_t col = from_r1 ? (tid - local_vecs) : tid;
      p_reg = from_r1 ? buf1[stg_base + col] : buf0[stg_base + col];
      res_p[out_base + tid] = p_reg;
#pragma unroll
      for (int32_t e = 0; e < kPack; ++e) {
        const float v = __bfloat162float(p_reg.values[e]);
        sq_sum += v * v;
      }
    }
    sq_sum = block_sum(sq_sum, warp_sums);
    const float inv_rms = fast_rsqrt(sq_sum * (1.0f / hidden) + eps);
    if (tid < full_vecs) {
      const Packet g = g_ptr[tid];
      Packet out_p;
#pragma unroll
      for (int32_t e = 0; e < kPack; ++e) {
        out_p.values[e] =
            __float2bfloat16(__bfloat162float(p_reg.values[e]) * inv_rms *
                             (__bfloat162float(g.values[e]) + 1.0f));
      }
      norm_p[out_base + tid] = out_p;
    }
    block_sync();
  }
  barrier<Ranks, false>(signals, self, rank);
}

template <typename IdT, int32_t Ranks>
__global__ void __launch_bounds__(1024, 1)
    ipc_embed_all_gather_dual_gemma_rmsnorm_concat_kernel(
        BroadcastBufs staging,
        RankSignals signals,
        Signal* self,
        const IdT* __restrict__ ids,
        const uint4* __restrict__ weight,
        const __mt_bfloat16* __restrict__ carried_hidden,
        const __mt_bfloat16* __restrict__ emb_gamma,
        const __mt_bfloat16* __restrict__ hid_gamma,
        __mt_bfloat16* __restrict__ output,
        int32_t chunk_rows,
        int64_t vocab_size,
        int32_t local_vecs,
        int32_t full_vecs,
        int32_t hidden,
        float eps,
        int32_t rank) {
  __shared__ float emb_warp_sums[32];
  __shared__ float hid_warp_sums[32];
  uint4* local_staging = static_cast<uint4*>(staging.pointers[rank]);
  for (int32_t r = blockIdx.x; r < chunk_rows; r += gridDim.x) {
    const int64_t tok = static_cast<int64_t>(ids[r]);
    if (tok < 0 || tok >= vocab_size) {
      musa_device_trap();
    }
    const uint4* w_row = weight + tok * local_vecs;
    for (int32_t c = threadIdx.x; c < local_vecs; c += blockDim.x) {
      local_staging[static_cast<int64_t>(r) * local_vecs + c] = w_row[c];
    }
  }
  __musa_barrier_slc();
  __syncthreads_lm();
  if (threadIdx.x == 0) {
    __threadfence_system_noflush();
  }
  mid_barrier<Ranks>(signals, self, rank);
  const auto* buf0 = static_cast<const Packet*>(staging.pointers[0]);
  const auto* buf1 = static_cast<const Packet*>(staging.pointers[1]);
  const auto* hid_p = reinterpret_cast<const Packet*>(carried_hidden);
  const auto* eg_ptr = reinterpret_cast<const Packet*>(emb_gamma);
  const auto* hg_ptr = reinterpret_cast<const Packet*>(hid_gamma);
  auto* out_p = reinterpret_cast<Packet*>(output);
  for (int32_t r = blockIdx.x; r < chunk_rows; r += gridDim.x) {
    const int64_t stg_base = static_cast<int64_t>(r) * local_vecs;
    const int64_t hid_base = static_cast<int64_t>(r) * full_vecs;
    const int64_t out_base = static_cast<int64_t>(r) * (full_vecs * 2);
    float emb_sq = 0.0f;
    float hid_sq = 0.0f;
    Packet e_reg;
    Packet h_reg;
    const int32_t tid = threadIdx.x;
    if (tid < full_vecs) {
      const bool from_r1 = tid >= local_vecs;
      const int32_t col = from_r1 ? (tid - local_vecs) : tid;
      e_reg = from_r1 ? buf1[stg_base + col] : buf0[stg_base + col];
      h_reg = hid_p[hid_base + tid];
#pragma unroll
      for (int32_t e = 0; e < kPack; ++e) {
        const float ev = __bfloat162float(e_reg.values[e]);
        const float hv = __bfloat162float(h_reg.values[e]);
        emb_sq += ev * ev;
        hid_sq += hv * hv;
      }
    }
    emb_sq = block_sum(emb_sq, emb_warp_sums);
    hid_sq = block_sum(hid_sq, hid_warp_sums);
    const float inv_h = 1.0f / static_cast<float>(hidden);
    const float emb_inv = fast_rsqrt(emb_sq * inv_h + eps);
    const float hid_inv = fast_rsqrt(hid_sq * inv_h + eps);
    if (tid < full_vecs) {
      const Packet eg = eg_ptr[tid];
      const Packet hg = hg_ptr[tid];
      Packet eo;
      Packet ho;
#pragma unroll
      for (int32_t e = 0; e < kPack; ++e) {
        eo.values[e] =
            __float2bfloat16(__bfloat162float(e_reg.values[e]) * emb_inv *
                             (__bfloat162float(eg.values[e]) + 1.0f));
        ho.values[e] =
            __float2bfloat16(__bfloat162float(h_reg.values[e]) * hid_inv *
                             (__bfloat162float(hg.values[e]) + 1.0f));
      }
      out_p[out_base + tid] = eo;
      out_p[out_base + full_vecs + tid] = ho;
    }
    block_sync();
  }
  barrier<Ranks, false>(signals, self, rank);
}

void load_ipc_broadcast_tables(const torch::Tensor& buffer_ptrs_cpu,
                               const torch::Tensor& signal_ptrs_cpu,
                               int64_t world_size,
                               BroadcastBufs& staging,
                               RankSignals& signals) {
  check_cpu_pointer_table(buffer_ptrs_cpu);
  check_cpu_pointer_table(signal_ptrs_cpu);
  const int64_t* b_ptrs = buffer_ptrs_cpu.data_ptr<int64_t>();
  const int64_t* s_ptrs = signal_ptrs_cpu.data_ptr<int64_t>();
  for (int32_t peer = 0; peer < world_size; ++peer) {
    CHECK(b_ptrs[peer] != 0 && b_ptrs[peer] % alignof(uint4) == 0);
    CHECK(s_ptrs[peer] != 0 && s_ptrs[peer] % alignof(Signal) == 0);
    staging.pointers[peer] = reinterpret_cast<void*>(b_ptrs[peer]);
    signals.pointers[peer] = reinterpret_cast<Signal*>(s_ptrs[peer]);
  }
}

}  // namespace

void tp_ipc_embed_all_gather(const torch::Tensor& buffer_ptrs_cpu,
                             const torch::Tensor& signal_ptrs_cpu,
                             const torch::Tensor& input_ids,
                             const torch::Tensor& weight,
                             torch::Tensor& output,
                             int64_t rank,
                             int64_t world_size,
                             int64_t max_chunk_bytes) {
  CHECK_EQ(world_size, 2);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(input_ids.device().type() == torch::kPrivateUse1 &&
        input_ids.dim() == 1 && input_ids.is_contiguous());
  CHECK(input_ids.scalar_type() == torch::kInt32 ||
        input_ids.scalar_type() == torch::kInt64);
  CHECK(weight.device() == input_ids.device() && weight.dim() == 2 &&
        weight.is_contiguous() && weight.scalar_type() == torch::kBFloat16);
  CHECK(output.device() == input_ids.device() && output.dim() == 2 &&
        output.is_contiguous() && output.scalar_type() == torch::kBFloat16);
  const int64_t rows = input_ids.size(0);
  const int64_t local_hidden = weight.size(1);
  CHECK_EQ(output.size(0), rows);
  CHECK_EQ(output.size(1), local_hidden * world_size);
  if (rows == 0) {
    return;
  }
  const int64_t local_row_bytes = local_hidden * 2;
  CHECK_EQ(local_row_bytes % 16, 0);
  CHECK_LE(local_row_bytes, max_chunk_bytes);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16, 0);
  BroadcastBufs staging{};
  RankSignals signals{};
  load_ipc_broadcast_tables(
      buffer_ptrs_cpu, signal_ptrs_cpu, world_size, staging, signals);
  const int32_t local_vecs = static_cast<int32_t>(local_row_bytes / 16);
  const int64_t max_chunk_rows =
      std::max<int64_t>(1, max_chunk_bytes / local_row_bytes);
  constexpr int32_t kGatherBlocks = 60;
  const c10::cuda::CUDAGuard guard(input_ids.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  for (int64_t r0 = 0; r0 < rows; r0 += max_chunk_rows) {
    const int32_t chunk_rows =
        static_cast<int32_t>(std::min(rows - r0, max_chunk_rows));
    const int32_t blocks = std::min<int32_t>(kGatherBlocks, chunk_rows);
    uint4* out_ptr =
        reinterpret_cast<uint4*>(output.data_ptr()) + r0 * (local_vecs * 2);
    if (input_ids.scalar_type() == torch::kInt32) {
      ipc_embed_all_gather_kernel<int32_t, 2><<<blocks, 256, 0, stream>>>(
          staging,
          signals,
          signals.pointers[rank],
          input_ids.data_ptr<int32_t>() + r0,
          reinterpret_cast<const uint4*>(weight.data_ptr()),
          out_ptr,
          chunk_rows,
          weight.size(0),
          local_vecs,
          static_cast<int32_t>(rank));
    } else {
      ipc_embed_all_gather_kernel<int64_t, 2><<<blocks, 256, 0, stream>>>(
          staging,
          signals,
          signals.pointers[rank],
          input_ids.data_ptr<int64_t>() + r0,
          reinterpret_cast<const uint4*>(weight.data_ptr()),
          out_ptr,
          chunk_rows,
          weight.size(0),
          local_vecs,
          static_cast<int32_t>(rank));
    }
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void tp_ipc_embed_all_gather_gemma_rmsnorm(const torch::Tensor& buffer_ptrs_cpu,
                                           const torch::Tensor& signal_ptrs_cpu,
                                           const torch::Tensor& input_ids,
                                           const torch::Tensor& weight,
                                           const torch::Tensor& norm_weight,
                                           double eps,
                                           torch::Tensor& normed_out,
                                           torch::Tensor& residual_out,
                                           int64_t rank,
                                           int64_t world_size,
                                           int64_t max_chunk_bytes) {
  CHECK_EQ(world_size, 2);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(input_ids.device().type() == torch::kPrivateUse1 &&
        input_ids.dim() == 1 && input_ids.is_contiguous());
  CHECK(input_ids.scalar_type() == torch::kInt32 ||
        input_ids.scalar_type() == torch::kInt64);
  CHECK(weight.device() == input_ids.device() && weight.dim() == 2 &&
        weight.is_contiguous() && weight.scalar_type() == torch::kBFloat16);
  CHECK(norm_weight.device() == input_ids.device() && norm_weight.dim() == 1 &&
        norm_weight.is_contiguous() &&
        norm_weight.scalar_type() == torch::kBFloat16);
  const int64_t rows = input_ids.size(0);
  const int64_t local_hidden = weight.size(1);
  const int64_t hidden = local_hidden * world_size;
  CHECK_EQ(norm_weight.size(0), hidden);
  CHECK(normed_out.device() == input_ids.device() &&
        normed_out.is_contiguous() &&
        normed_out.scalar_type() == torch::kBFloat16 &&
        normed_out.size(0) == rows && normed_out.size(1) == hidden);
  CHECK(residual_out.device() == input_ids.device() &&
        residual_out.is_contiguous() &&
        residual_out.scalar_type() == torch::kBFloat16 &&
        residual_out.size(0) == rows && residual_out.size(1) == hidden);
  if (rows == 0) {
    return;
  }
  const int64_t local_row_bytes = local_hidden * 2;
  const int32_t full_vecs = static_cast<int32_t>(hidden / kPack);
  CHECK_EQ(local_row_bytes % 16, 0);
  CHECK_LE(local_row_bytes, max_chunk_bytes);
  CHECK_LE(full_vecs, 1024);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(norm_weight.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(normed_out.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(residual_out.data_ptr()) % 16, 0);
  BroadcastBufs staging{};
  RankSignals signals{};
  load_ipc_broadcast_tables(
      buffer_ptrs_cpu, signal_ptrs_cpu, world_size, staging, signals);
  const int32_t local_vecs = static_cast<int32_t>(local_row_bytes / 16);
  const int32_t threads = std::max<int32_t>(64, ((full_vecs + 31) / 32) * 32);
  const int64_t max_chunk_rows =
      std::max<int64_t>(1, max_chunk_bytes / local_row_bytes);
  constexpr int32_t kGatherBlocks = 60;
  const c10::cuda::CUDAGuard guard(input_ids.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  for (int64_t r0 = 0; r0 < rows; r0 += max_chunk_rows) {
    const int32_t chunk_rows =
        static_cast<int32_t>(std::min(rows - r0, max_chunk_rows));
    const int32_t blocks = std::min<int32_t>(kGatherBlocks, chunk_rows);
    auto* norm_ptr =
        reinterpret_cast<__mt_bfloat16*>(normed_out.data_ptr()) + r0 * hidden;
    auto* res_ptr =
        reinterpret_cast<__mt_bfloat16*>(residual_out.data_ptr()) + r0 * hidden;
    if (input_ids.scalar_type() == torch::kInt32) {
      ipc_embed_all_gather_gemma_rmsnorm_kernel<int32_t, 2>
          <<<blocks, threads, 0, stream>>>(
              staging,
              signals,
              signals.pointers[rank],
              input_ids.data_ptr<int32_t>() + r0,
              reinterpret_cast<const uint4*>(weight.data_ptr()),
              reinterpret_cast<const __mt_bfloat16*>(norm_weight.data_ptr()),
              norm_ptr,
              res_ptr,
              chunk_rows,
              weight.size(0),
              local_vecs,
              full_vecs,
              static_cast<int32_t>(hidden),
              static_cast<float>(eps),
              static_cast<int32_t>(rank));
    } else {
      ipc_embed_all_gather_gemma_rmsnorm_kernel<int64_t, 2>
          <<<blocks, threads, 0, stream>>>(
              staging,
              signals,
              signals.pointers[rank],
              input_ids.data_ptr<int64_t>() + r0,
              reinterpret_cast<const uint4*>(weight.data_ptr()),
              reinterpret_cast<const __mt_bfloat16*>(norm_weight.data_ptr()),
              norm_ptr,
              res_ptr,
              chunk_rows,
              weight.size(0),
              local_vecs,
              full_vecs,
              static_cast<int32_t>(hidden),
              static_cast<float>(eps),
              static_cast<int32_t>(rank));
    }
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void tp_ipc_embed_all_gather_dual_gemma_rmsnorm_concat(
    const torch::Tensor& buffer_ptrs_cpu,
    const torch::Tensor& signal_ptrs_cpu,
    const torch::Tensor& input_ids,
    const torch::Tensor& weight,
    const torch::Tensor& carried_hidden,
    const torch::Tensor& emb_norm_weight,
    const torch::Tensor& hid_norm_weight,
    double eps,
    torch::Tensor& output,
    int64_t rank,
    int64_t world_size,
    int64_t max_chunk_bytes) {
  CHECK_EQ(world_size, 2);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(input_ids.device().type() == torch::kPrivateUse1 &&
        input_ids.dim() == 1 && input_ids.is_contiguous());
  CHECK(input_ids.scalar_type() == torch::kInt32 ||
        input_ids.scalar_type() == torch::kInt64);
  CHECK(weight.device() == input_ids.device() && weight.dim() == 2 &&
        weight.is_contiguous() && weight.scalar_type() == torch::kBFloat16);
  CHECK(carried_hidden.device() == input_ids.device() &&
        carried_hidden.dim() == 2 && carried_hidden.is_contiguous() &&
        carried_hidden.scalar_type() == torch::kBFloat16);
  CHECK(emb_norm_weight.device() == input_ids.device() &&
        emb_norm_weight.is_contiguous() &&
        emb_norm_weight.scalar_type() == torch::kBFloat16);
  CHECK(hid_norm_weight.device() == input_ids.device() &&
        hid_norm_weight.is_contiguous() &&
        hid_norm_weight.scalar_type() == torch::kBFloat16);
  const int64_t rows = input_ids.size(0);
  const int64_t local_hidden = weight.size(1);
  const int64_t hidden = local_hidden * world_size;
  CHECK_EQ(carried_hidden.size(0), rows);
  CHECK_EQ(carried_hidden.size(1), hidden);
  CHECK_EQ(emb_norm_weight.numel(), hidden);
  CHECK_EQ(hid_norm_weight.numel(), hidden);
  CHECK(output.device() == input_ids.device() && output.dim() == 2 &&
        output.is_contiguous() && output.scalar_type() == torch::kBFloat16 &&
        output.size(0) == rows && output.size(1) == hidden * 2);
  if (rows == 0) {
    return;
  }
  const int64_t local_row_bytes = local_hidden * 2;
  const int32_t full_vecs = static_cast<int32_t>(hidden / kPack);
  CHECK_EQ(local_row_bytes % 16, 0);
  CHECK_LE(local_row_bytes, max_chunk_bytes);
  CHECK_LE(full_vecs, 1024);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(carried_hidden.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(emb_norm_weight.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(hid_norm_weight.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16, 0);
  BroadcastBufs staging{};
  RankSignals signals{};
  load_ipc_broadcast_tables(
      buffer_ptrs_cpu, signal_ptrs_cpu, world_size, staging, signals);
  const int32_t local_vecs = static_cast<int32_t>(local_row_bytes / 16);
  const int32_t threads = std::max<int32_t>(64, ((full_vecs + 31) / 32) * 32);
  const int64_t max_chunk_rows =
      std::max<int64_t>(1, max_chunk_bytes / local_row_bytes);
  constexpr int32_t kGatherBlocks = 60;
  const c10::cuda::CUDAGuard guard(input_ids.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  for (int64_t r0 = 0; r0 < rows; r0 += max_chunk_rows) {
    const int32_t chunk_rows =
        static_cast<int32_t>(std::min(rows - r0, max_chunk_rows));
    const int32_t blocks = std::min<int32_t>(kGatherBlocks, chunk_rows);
    const auto* hid_ptr =
        reinterpret_cast<const __mt_bfloat16*>(carried_hidden.data_ptr()) +
        r0 * hidden;
    auto* out_ptr =
        reinterpret_cast<__mt_bfloat16*>(output.data_ptr()) + r0 * (hidden * 2);
    if (input_ids.scalar_type() == torch::kInt32) {
      ipc_embed_all_gather_dual_gemma_rmsnorm_concat_kernel<int32_t, 2>
          <<<blocks, threads, 0, stream>>>(
              staging,
              signals,
              signals.pointers[rank],
              input_ids.data_ptr<int32_t>() + r0,
              reinterpret_cast<const uint4*>(weight.data_ptr()),
              hid_ptr,
              reinterpret_cast<const __mt_bfloat16*>(
                  emb_norm_weight.data_ptr()),
              reinterpret_cast<const __mt_bfloat16*>(
                  hid_norm_weight.data_ptr()),
              out_ptr,
              chunk_rows,
              weight.size(0),
              local_vecs,
              full_vecs,
              static_cast<int32_t>(hidden),
              static_cast<float>(eps),
              static_cast<int32_t>(rank));
    } else {
      ipc_embed_all_gather_dual_gemma_rmsnorm_concat_kernel<int64_t, 2>
          <<<blocks, threads, 0, stream>>>(
              staging,
              signals,
              signals.pointers[rank],
              input_ids.data_ptr<int64_t>() + r0,
              reinterpret_cast<const uint4*>(weight.data_ptr()),
              hid_ptr,
              reinterpret_cast<const __mt_bfloat16*>(
                  emb_norm_weight.data_ptr()),
              reinterpret_cast<const __mt_bfloat16*>(
                  hid_norm_weight.data_ptr()),
              out_ptr,
              chunk_rows,
              weight.size(0),
              local_vecs,
              full_vecs,
              static_cast<int32_t>(hidden),
              static_cast<float>(eps),
              static_cast<int32_t>(rank));
    }
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void tp_ipc_argmax_reduce(const torch::Tensor& buf_pointers,
                          const torch::Tensor& signal_pointers,
                          const torch::Tensor& local_values,
                          const torch::Tensor& local_indices,
                          torch::Tensor& global_indices,
                          int64_t id_offset,
                          int64_t rank,
                          int64_t world_size) {
  CHECK_EQ(world_size, 2);
  CHECK(rank >= 0 && rank < world_size);
  CHECK(local_values.device().type() == torch::kPrivateUse1 &&
        local_indices.device() == local_values.device() &&
        global_indices.device() == local_values.device());
  CHECK(local_values.is_contiguous() && local_indices.is_contiguous() &&
        global_indices.is_contiguous());
  CHECK(local_values.scalar_type() == torch::kFloat &&
        local_indices.scalar_type() == torch::kLong &&
        global_indices.scalar_type() == torch::kLong);
  CHECK(local_values.dim() == 1 && local_indices.dim() == 1 &&
        global_indices.dim() == 1);
  CHECK_EQ(local_values.size(0), local_indices.size(0));
  CHECK_EQ(global_indices.size(0), local_indices.size(0));
  const int32_t rows = static_cast<int32_t>(local_values.size(0));
  CHECK_GT(rows, 0);
  CHECK_LE(rows * static_cast<int64_t>(sizeof(ArgmaxPair)), 4096);

  check_cpu_pointer_table(buf_pointers);
  check_cpu_pointer_table(signal_pointers);
  BroadcastBufs bufs{};
  const int64_t* b_ptrs = buf_pointers.data_ptr<int64_t>();
  for (int32_t peer = 0; peer < world_size; ++peer) {
    CHECK(b_ptrs[peer] != 0 && b_ptrs[peer] % alignof(ArgmaxPair) == 0);
    bufs.pointers[peer] = reinterpret_cast<void*>(b_ptrs[peer]);
  }
  RankSignals signals{};
  const int64_t* s_ptrs = signal_pointers.data_ptr<int64_t>();
  for (int32_t peer = 0; peer < world_size; ++peer) {
    CHECK(s_ptrs[peer] != 0 && s_ptrs[peer] % alignof(Signal) == 0);
    signals.pointers[peer] = reinterpret_cast<Signal*>(s_ptrs[peer]);
  }

  const c10::cuda::CUDAGuard guard(local_values.device());
  const musaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  ipc_argmax_reduce_kernel<2>
      <<<1, 256, 0, stream>>>(bufs,
                              signals,
                              signals.pointers[rank],
                              local_values.data_ptr<float>(),
                              local_indices.data_ptr<int64_t>(),
                              global_indices.data_ptr<int64_t>(),
                              rows,
                              id_offset,
                              static_cast<int32_t>(rank));
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

}  // namespace xllm::kernel::musa
