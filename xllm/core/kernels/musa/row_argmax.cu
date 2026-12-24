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
#include <glog/logging.h>
#include <musa_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {

namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kBf16PerVector = 8;
constexpr int64_t kTargetBlocks = 512;
constexpr int64_t kMinCols = 16384;
constexpr int64_t kNoIndex = std::numeric_limits<int64_t>::max();
constexpr int64_t kFastTargetBlocks = 1024;

// Branchless order-preserving uint16_t key matching torch::argmax on BF16:
// NaN (any sign/payload) -> 0xffff (ties keep lower index), -0.0 == +0.0 -> 0x8000.
__device__ __forceinline__ uint16_t bf16_argmax_key(uint16_t u) {
  uint32_t k = (u & 0x8000u) ? (~u & 0xffffu) : (u | 0x8000u);
  k = ((u & 0x7fffu) > 0x7f80u) ? 0xffffu : k;
  k = (u == 0x8000u) ? 0x8000u : k;
  return static_cast<uint16_t>(k);
}

__device__ __forceinline__ uint64_t warp_max_packed_u64(uint64_t v) {
#pragma unroll
  for (int32_t off = 16; off > 0; off >>= 1) {
    const uint32_t lo = static_cast<uint32_t>(v);
    const uint32_t hi = static_cast<uint32_t>(v >> 32);
    const uint32_t olo = __shfl_down_sync(0xffffffffu, lo, off);
    const uint32_t ohi = __shfl_down_sync(0xffffffffu, hi, off);
    const uint64_t ov = (static_cast<uint64_t>(ohi) << 32) | olo;
    if (ov > v) {
      v = ov;
    }
  }
  return v;
}

__global__ void __launch_bounds__(kThreads)
    chunk_argmax_bf16_fast_kernel(const __mt_bfloat16* __restrict__ input,
                                  int32_t cols,
                                  int32_t chunk_vectors,
                                  uint64_t* __restrict__ chunk_packed) {
  __shared__ uint64_t warp_best[kThreads / 32];
  const int32_t row = static_cast<int32_t>(blockIdx.y);
  const int32_t chunk = static_cast<int32_t>(blockIdx.x);
  const int32_t vectors = cols >> 3;
  const int32_t begin = chunk * chunk_vectors;
  const int32_t end =
      begin + chunk_vectors < vectors ? begin + chunk_vectors : vectors;
  const uint4* row_input =
      reinterpret_cast<const uint4*>(input + static_cast<int64_t>(row) * cols);
  uint16_t best_key = 0u;
  uint32_t best_idx = 0xffffffffu;
  // Indices visited by each thread are strictly increasing, so strict '>' keeps
  // the lowest index on ties.
  for (int32_t vector = begin + static_cast<int32_t>(threadIdx.x);
       vector < end;
       vector += kThreads) {
    const uint4 raw = row_input[vector];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    const int32_t base = vector << 3;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const uint16_t k0 = bf16_argmax_key(static_cast<uint16_t>(words[i] & 0xffffu));
      if (k0 > best_key) {
        best_key = k0;
        best_idx = static_cast<uint32_t>(base + 2 * i);
      }
      const uint16_t k1 = bf16_argmax_key(static_cast<uint16_t>(words[i] >> 16));
      if (k1 > best_key) {
        best_key = k1;
        best_idx = static_cast<uint32_t>(base + 2 * i + 1);
      }
    }
  }
  uint64_t packed =
      (static_cast<uint64_t>(best_key) << 32) | static_cast<uint32_t>(~best_idx);
  packed = warp_max_packed_u64(packed);
  if ((threadIdx.x & 31) == 0) {
    warp_best[threadIdx.x >> 5] = packed;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    uint64_t q = (threadIdx.x < (kThreads / 32)) ? warp_best[threadIdx.x] : 0ULL;
    q = warp_max_packed_u64(q);
    if (threadIdx.x == 0) {
      chunk_packed[static_cast<int64_t>(row) * gridDim.x + chunk] = q;
    }
  }
}

__global__ void __launch_bounds__(kThreads)
    merge_argmax_fast_kernel(const uint64_t* __restrict__ chunk_packed,
                             int32_t chunks,
                             const int64_t* __restrict__ column_ids,
                             int64_t* __restrict__ output) {
  __shared__ uint64_t warp_best[kThreads / 32];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  uint64_t packed = (static_cast<int32_t>(threadIdx.x) < chunks)
                        ? chunk_packed[static_cast<int64_t>(row) * chunks +
                                       static_cast<int32_t>(threadIdx.x)]
                        : 0ULL;
  packed = warp_max_packed_u64(packed);
  if ((threadIdx.x & 31) == 0) {
    warp_best[threadIdx.x >> 5] = packed;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    uint64_t q = (threadIdx.x < (kThreads / 32)) ? warp_best[threadIdx.x] : 0ULL;
    q = warp_max_packed_u64(q);
    if (threadIdx.x == 0) {
      const uint32_t inv_idx = static_cast<uint32_t>(q);
      const int64_t winner =
          (inv_idx == 0u) ? kNoIndex : static_cast<int64_t>(~inv_idx);
      output[row] =
          (column_ids != nullptr && winner != kNoIndex) ? column_ids[winner]
                                                        : winner;
    }
  }
}

// torch::argmax order: NaN ranks above every number and ties keep the lower
// index.
__device__ __forceinline__ bool ranks_before(float value,
                                             int64_t index,
                                             float other_value,
                                             int64_t other_index) {
  const bool is_nan = isnan(value);
  const bool other_is_nan = isnan(other_value);
  if (is_nan != other_is_nan) {
    return is_nan;
  }
  if (!is_nan && value != other_value) {
    return value > other_value;
  }
  return index < other_index;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& raw, float* out) {
  const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(words[i] << 16);
    out[2 * i + 1] = __uint_as_float(words[i] & 0xffff0000u);
  }
}

// Leaves the best (value, index) of the block in values[0] and indices[0].
__device__ void reduce_block_best(float value,
                                  int64_t index,
                                  float* values,
                                  int64_t* indices) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  values[tid] = value;
  indices[tid] = index;
  __syncthreads();
  for (int32_t stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride && ranks_before(values[tid + stride],
                                     indices[tid + stride],
                                     values[tid],
                                     indices[tid])) {
      values[tid] = values[tid + stride];
      indices[tid] = indices[tid + stride];
    }
    __syncthreads();
  }
}

// One block finds the best entry of one column chunk of one row.
__global__ void __launch_bounds__(kThreads)
    chunk_argmax_bf16_kernel(const __mt_bfloat16* __restrict__ input,
                             int64_t cols,
                             int64_t chunk_vectors,
                             float* __restrict__ chunk_values,
                             int64_t* __restrict__ chunk_indices) {
  __shared__ float values[kThreads];
  __shared__ int64_t indices[kThreads];
  const int64_t row = blockIdx.y;
  const int64_t chunk = blockIdx.x;
  const int64_t vectors = cols / kBf16PerVector;
  const int64_t begin = chunk * chunk_vectors;
  const int64_t end =
      begin + chunk_vectors < vectors ? begin + chunk_vectors : vectors;
  const uint4* row_input = reinterpret_cast<const uint4*>(input + row * cols);
  float best = -INFINITY;
  int64_t best_index = kNoIndex;
  for (int64_t vector = begin + threadIdx.x; vector < end; vector += kThreads) {
    float unpacked[kBf16PerVector];
    unpack_bf16x8(row_input[vector], unpacked);
#pragma unroll
    for (int32_t e = 0; e < kBf16PerVector; ++e) {
      const int64_t index = vector * kBf16PerVector + e;
      if (ranks_before(unpacked[e], index, best, best_index)) {
        best = unpacked[e];
        best_index = index;
      }
    }
  }
  reduce_block_best(best, best_index, values, indices);
  if (threadIdx.x == 0) {
    chunk_values[row * gridDim.x + chunk] = values[0];
    chunk_indices[row * gridDim.x + chunk] = indices[0];
  }
}

// One block merges the chunk winners of one row.
__global__ void __launch_bounds__(kThreads)
    merge_argmax_kernel(const float* __restrict__ chunk_values,
                        const int64_t* __restrict__ chunk_indices,
                        int32_t chunks,
                        const int64_t* __restrict__ column_ids,
                        int64_t* __restrict__ output) {
  __shared__ float values[kThreads];
  __shared__ int64_t indices[kThreads];
  const int64_t row = blockIdx.x;
  float value = -INFINITY;
  int64_t index = kNoIndex;
  if (static_cast<int32_t>(threadIdx.x) < chunks) {
    value = chunk_values[row * chunks + threadIdx.x];
    index = chunk_indices[row * chunks + threadIdx.x];
  }
  reduce_block_best(value, index, values, indices);
  if (threadIdx.x == 0) {
    const int64_t winner = indices[0];
    output[row] =
        (column_ids != nullptr && winner != kNoIndex) ? column_ids[winner]
                                                      : winner;
  }
}

bool is_16b_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignof(uint4) == 0;
}

struct CompactVocabEntry {
  const void* data_ptr = nullptr;
  int64_t cols = 0;
  int64_t full_vocab_size = 0;
  torch::Tensor column_ids;
};

struct DeviceCompactVocabEntry {
  int64_t cols = 0;
  int64_t full_vocab_size = 0;
  torch::Tensor column_ids;
};

thread_local CompactVocabEntry s_last_compact_vocab;
std::mutex g_device_compact_vocab_mu;
DeviceCompactVocabEntry g_device_compact_vocab[16];

}  // namespace

void register_compact_vocab_column_ids(const torch::Tensor& compact_logits,
                                       const torch::Tensor& column_ids) {
  if (!compact_logits.defined() || !column_ids.defined()) {
    s_last_compact_vocab = CompactVocabEntry{};
    return;
  }
  s_last_compact_vocab.data_ptr = compact_logits.data_ptr();
  s_last_compact_vocab.cols = compact_logits.size(-1);
  s_last_compact_vocab.full_vocab_size = 0;
  s_last_compact_vocab.column_ids = column_ids;
}

void register_compact_vocab_metadata(const torch::Tensor& compact_logits,
                                     const torch::Tensor& column_ids,
                                     int64_t full_vocab_size) {
  register_compact_vocab_column_ids(compact_logits, column_ids);
  if (!compact_logits.defined() || !column_ids.defined()) {
    return;
  }
  s_last_compact_vocab.full_vocab_size = full_vocab_size;
  if (!column_ids.is_cpu()) {
    const int32_t dev = column_ids.device().index();
    if (dev >= 0 && dev < 16) {
      std::lock_guard<std::mutex> lock(g_device_compact_vocab_mu);
      g_device_compact_vocab[dev].cols = column_ids.size(0);
      g_device_compact_vocab[dev].full_vocab_size = full_vocab_size;
      g_device_compact_vocab[dev].column_ids = column_ids;
    }
  }
}

torch::Tensor lookup_compact_vocab_column_ids(const torch::Tensor& logits) {
  if (!logits.defined() || !s_last_compact_vocab.column_ids.defined()) {
    return torch::Tensor();
  }
  if (logits.data_ptr() == s_last_compact_vocab.data_ptr &&
      logits.size(-1) == s_last_compact_vocab.cols) {
    return s_last_compact_vocab.column_ids;
  }
  return torch::Tensor();
}

std::pair<torch::Tensor, int64_t> lookup_compact_vocab_metadata(
    const torch::Tensor& logits) {
  if (!logits.defined() || !s_last_compact_vocab.column_ids.defined()) {
    return {torch::Tensor(), 0};
  }
  if (logits.data_ptr() == s_last_compact_vocab.data_ptr &&
      logits.size(-1) == s_last_compact_vocab.cols) {
    return {s_last_compact_vocab.column_ids,
            s_last_compact_vocab.full_vocab_size};
  }
  return {torch::Tensor(), 0};
}

torch::Tensor lookup_device_compact_vocab_column_ids(int32_t device_index,
                                                     int64_t compact_cols,
                                                     int64_t full_vocab_size) {
  if (device_index < 0 || device_index >= 16 || compact_cols <= 0) {
    return torch::Tensor();
  }
  std::lock_guard<std::mutex> lock(g_device_compact_vocab_mu);
  const DeviceCompactVocabEntry& entry = g_device_compact_vocab[device_index];
  if (entry.column_ids.defined() && entry.cols == compact_cols &&
      (full_vocab_size <= 0 || entry.full_vocab_size <= 0 ||
       entry.full_vocab_size == full_vocab_size)) {
    return entry.column_ids;
  }
  return torch::Tensor();
}

torch::Tensor lookup_device_compact_vocab_column_ids(int32_t device_index,
                                                     int64_t compact_cols) {
  return lookup_device_compact_vocab_column_ids(
      device_index, compact_cols, /*full_vocab_size=*/0);
}

bool row_argmax_supported(const torch::Tensor& input) {
  return input.defined() && !input.is_cpu() && input.dim() >= 1 &&
         input.scalar_type() == torch::kBFloat16 && input.is_contiguous() &&
         input.size(-1) >= kMinCols && input.size(-1) % kBf16PerVector == 0 &&
         input.numel() > 0 && is_16b_aligned(input);
}

torch::Tensor row_argmax(const torch::Tensor& input,
                         const torch::Tensor& column_ids) {
  CHECK(row_argmax_supported(input))
      << "unsupported row argmax input: " << input.sizes() << " "
      << input.scalar_type();
  const int64_t cols = input.size(-1);
  const int64_t rows = input.numel() / cols;
  const int64_t* column_ids_ptr = nullptr;
  if (column_ids.defined()) {
    CHECK(column_ids.dim() == 1 && column_ids.size(0) == cols &&
          column_ids.scalar_type() == torch::kLong &&
          column_ids.is_contiguous() && column_ids.device() == input.device())
        << "invalid row_argmax column_ids: " << column_ids.sizes();
    column_ids_ptr = column_ids.data_ptr<int64_t>();
  }
  const std::vector<int64_t> output_sizes(input.sizes().begin(),
                                          input.sizes().end() - 1);
  torch::Tensor output =
      torch::empty(output_sizes, input.options().dtype(torch::kLong));
  static const bool fast_argmax = []() {
    const char* env = std::getenv("XLLM_MUSA_FAST_ARGMAX");
    return env == nullptr || env[0] != '0';
  }();
  const int64_t vectors = cols / kBf16PerVector;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (fast_argmax && cols <= std::numeric_limits<int32_t>::max()) {
    const int64_t wanted_chunks =
        std::clamp<int64_t>(kFastTargetBlocks / rows, 1, kThreads);
    const int64_t chunk_vectors = (vectors + wanted_chunks - 1) / wanted_chunks;
    const int64_t chunks = (vectors + chunk_vectors - 1) / chunk_vectors;
    torch::Tensor chunk_packed =
        torch::empty({rows, chunks}, input.options().dtype(torch::kLong));
    uint64_t* packed_ptr =
        reinterpret_cast<uint64_t*>(chunk_packed.data_ptr<int64_t>());
    chunk_argmax_bf16_fast_kernel<<<dim3(static_cast<uint32_t>(chunks),
                                         static_cast<uint32_t>(rows)),
                                    kThreads,
                                    0,
                                    stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<at::BFloat16>()),
        static_cast<int32_t>(cols),
        static_cast<int32_t>(chunk_vectors),
        packed_ptr);
    merge_argmax_fast_kernel<<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
        packed_ptr,
        static_cast<int32_t>(chunks),
        column_ids_ptr,
        output.data_ptr<int64_t>());
  } else {
    const int64_t wanted_chunks =
        std::clamp<int64_t>(kTargetBlocks / rows, 1, kThreads);
    const int64_t chunk_vectors = (vectors + wanted_chunks - 1) / wanted_chunks;
    const int64_t chunks = (vectors + chunk_vectors - 1) / chunk_vectors;
    torch::Tensor chunk_values =
        torch::empty({rows, chunks}, input.options().dtype(torch::kFloat));
    torch::Tensor chunk_indices =
        torch::empty({rows, chunks}, input.options().dtype(torch::kLong));
    chunk_argmax_bf16_kernel<<<dim3(static_cast<uint32_t>(chunks),
                                    static_cast<uint32_t>(rows)),
                               kThreads,
                               0,
                               stream>>>(
        reinterpret_cast<const __mt_bfloat16*>(input.data_ptr<at::BFloat16>()),
        cols,
        chunk_vectors,
        chunk_values.data_ptr<float>(),
        chunk_indices.data_ptr<int64_t>());
    merge_argmax_kernel<<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
        chunk_values.data_ptr<float>(),
        chunk_indices.data_ptr<int64_t>(),
        static_cast<int32_t>(chunks),
        column_ids_ptr,
        output.data_ptr<int64_t>());
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return output;
}

}  // namespace xllm::kernel::musa
