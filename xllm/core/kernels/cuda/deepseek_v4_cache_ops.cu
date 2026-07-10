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

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <string>

#include "cuda_ops_api.h"
#include "device_utils.cuh"
#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kGatherCacheBlockSize = 256;
constexpr int32_t kHcPreCombineBlockSize = 256;
constexpr int32_t kScatterCacheBlockSize = 256;

bool env_enabled(const char* name, bool default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || std::string(value).empty()) {
    return default_value;
  }
  return std::string(value) != "0" && std::string(value) != "false" &&
         std::string(value) != "FALSE";
}

bool dsv4_musa_cache_gather_sync_enabled() {
#if defined(USE_MUSA)
  return env_enabled("XLLM_DSV4_MUSA_CACHE_GATHER_SYNC", true);
#else
  return env_enabled("XLLM_DSV4_MUSA_CACHE_GATHER_SYNC", false);
#endif
}

bool dsv4_musa_cache_scatter_sync_enabled() {
  return env_enabled("XLLM_DSV4_MUSA_CACHE_SCATTER_SYNC", false);
}

template <typename index_t, typename vec_t>
__global__ void XLLM_KERNEL_ATTR(kScatterCacheBlockSize)
    dsv4_scatter_cache_kernel(const char* __restrict__ values,
                              char* __restrict__ cache,
                              const index_t* __restrict__ slot_ids,
                              int64_t update_rows,
                              int64_t cache_rows,
                              int64_t row_bytes) {
  const int64_t row = blockIdx.x;
  if (row >= update_rows) {
    return;
  }

  const int64_t slot = static_cast<int64_t>(slot_ids[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }

  const int64_t vec_count = row_bytes / static_cast<int64_t>(sizeof(vec_t));
  const vec_t* src = reinterpret_cast<const vec_t*>(values + row * row_bytes);
  vec_t* dst = reinterpret_cast<vec_t*>(cache + slot * row_bytes);
  for (int64_t idx = threadIdx.x; idx < vec_count; idx += blockDim.x) {
    dst[idx] = src[idx];
  }
}

template <typename scalar_t, typename index_t>
__global__ void XLLM_KERNEL_ATTR(kScatterCacheBlockSize)
    dsv4_scatter_flashmla_cache_kernel(
        const scalar_t* __restrict__ values,
        scalar_t* __restrict__ cache,
        const index_t* __restrict__ slot_ids,
        int64_t update_rows,
        int64_t cache_rows,
        int64_t value_width,
        int64_t cache_width,
        int64_t rope_head_dim) {
  const int64_t row = blockIdx.x;
  if (row >= update_rows) {
    return;
  }

  const int64_t slot = static_cast<int64_t>(slot_ids[row]);
  if (slot < 0 || slot >= cache_rows) {
    return;
  }

  const scalar_t* src = values + row * value_width;
  scalar_t* dst = cache + slot * cache_width;
  for (int64_t col = threadIdx.x; col < cache_width; col += blockDim.x) {
    const int64_t src_col =
        col < value_width ? col : value_width - rope_head_dim +
                                    (col - value_width);
    dst[col] = src[src_col];
  }
}

template <typename index_t>
void dispatch_dsv4_scatter_flashmla_cache(
    const torch::Tensor& value_2d,
    torch::Tensor& cache_2d,
    const torch::Tensor& slots,
    int64_t update_rows,
    int64_t cache_rows,
    int64_t value_width,
    int64_t cache_width,
    int64_t rope_head_dim) {
  const dim3 grid(update_rows);
  const dim3 block(kScatterCacheBlockSize);
  DISPATCH_FLOATING_TYPES(
      value_2d.scalar_type(), "dsv4_scatter_flashmla_cache", [&] {
        dsv4_scatter_flashmla_cache_kernel<scalar_t, index_t>
            <<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
                value_2d.data_ptr<scalar_t>(),
                cache_2d.data_ptr<scalar_t>(),
                slots.data_ptr<index_t>(),
                update_rows,
                cache_rows,
                value_width,
                cache_width,
                rope_head_dim);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (dsv4_musa_cache_scatter_sync_enabled()) {
    C10_CUDA_CHECK(cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream()));
  }
}

template <typename index_t, typename vec_t>
void launch_dsv4_scatter_cache_typed(const torch::Tensor& value_2d,
                                     torch::Tensor& cache_2d,
                                     const torch::Tensor& slots,
                                     int64_t update_rows,
                                     int64_t cache_rows,
                                     int64_t row_bytes) {
  const dim3 grid(update_rows);
  const dim3 block(kScatterCacheBlockSize);
  dsv4_scatter_cache_kernel<index_t, vec_t>
      <<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const char*>(value_2d.data_ptr()),
          reinterpret_cast<char*>(cache_2d.data_ptr()),
          slots.data_ptr<index_t>(),
          update_rows,
          cache_rows,
          row_bytes);
}

template <typename index_t>
void dispatch_dsv4_scatter_cache(const torch::Tensor& value_2d,
                                 torch::Tensor& cache_2d,
                                 const torch::Tensor& slots,
                                 int64_t update_rows,
                                 int64_t cache_rows,
                                 int64_t row_bytes) {
  const uintptr_t ptr_or =
      reinterpret_cast<uintptr_t>(value_2d.data_ptr()) |
      reinterpret_cast<uintptr_t>(cache_2d.data_ptr());
  if (row_bytes % 16 == 0 && (ptr_or & 0xF) == 0) {
    launch_dsv4_scatter_cache_typed<index_t, uint4>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else if (row_bytes % 4 == 0 && (ptr_or & 0x3) == 0) {
    launch_dsv4_scatter_cache_typed<index_t, uint32_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else if (row_bytes % 2 == 0 && (ptr_or & 0x1) == 0) {
    launch_dsv4_scatter_cache_typed<index_t, uint16_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else {
    launch_dsv4_scatter_cache_typed<index_t, uint8_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (dsv4_musa_cache_scatter_sync_enabled()) {
    C10_CUDA_CHECK(cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream()));
  }
}

template <typename scalar_t, typename index_t>
__global__ void XLLM_KERNEL_ATTR(kGatherCacheBlockSize)
    dsv4_gather_cache_kernel(const scalar_t* __restrict__ cache,
                             const index_t* __restrict__ block_table,
                             scalar_t* __restrict__ output,
                             int64_t sequence_index,
                             int64_t gather_len,
                             int64_t row_width,
                             int64_t block_size,
                             int64_t num_blocks,
                             int64_t max_blocks_per_seq) {
  const int64_t row = blockIdx.x;
  if (row >= gather_len) {
    return;
  }

  const int64_t table_idx = row / block_size;
  const int64_t block_offset = row % block_size;
  if (table_idx >= max_blocks_per_seq) {
    return;
  }

  int64_t block_id = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_seq + table_idx]);
  int64_t flat = block_id * block_size + block_offset;
  if ((flat < 0 || flat >= num_blocks * block_size) && block_id > 0) {
    flat = (block_id - 1) * block_size + block_offset;
  }

  scalar_t* dst = output + row * row_width;
  if (flat < 0 || flat >= num_blocks * block_size) {
    for (int64_t col = threadIdx.x; col < row_width; col += blockDim.x) {
      dst[col] = scalar_t{};
    }
    return;
  }

  const scalar_t* src = cache + flat * row_width;
  for (int64_t col = threadIdx.x; col < row_width; col += blockDim.x) {
    dst[col] = src[col];
  }
}

template <typename scalar_t>
void dispatch_dsv4_gather_cache(const torch::Tensor& cache_2d,
                                const torch::Tensor& block_table,
                                torch::Tensor& output,
                                int64_t sequence_index,
                                int64_t gather_len,
                                int64_t row_width,
                                int64_t block_size,
                                int64_t num_blocks,
                                int64_t max_blocks_per_seq) {
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  dim3 grid(gather_len);
  dim3 block(std::min<int64_t>(row_width, kGatherCacheBlockSize));
  if (block_table.scalar_type() == torch::kInt32) {
    dsv4_gather_cache_kernel<scalar_t, int32_t>
        <<<grid, block, 0, stream>>>(
            cache_2d.data_ptr<scalar_t>(),
            block_table.data_ptr<int32_t>(),
            output.data_ptr<scalar_t>(),
            sequence_index,
            gather_len,
            row_width,
            block_size,
            num_blocks,
            max_blocks_per_seq);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (dsv4_musa_cache_gather_sync_enabled()) {
      C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return;
  }
  dsv4_gather_cache_kernel<scalar_t, int64_t>
      <<<grid, block, 0, stream>>>(
          cache_2d.data_ptr<scalar_t>(),
          block_table.data_ptr<int64_t>(),
          output.data_ptr<scalar_t>(),
          sequence_index,
          gather_len,
          row_width,
          block_size,
          num_blocks,
          max_blocks_per_seq);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  if (dsv4_musa_cache_gather_sync_enabled()) {
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kHcPreCombineBlockSize)
    dsv4_hc_pre_combine_kernel(const scalar_t* __restrict__ x_hc,
                               const float* __restrict__ pre,
                               scalar_t* __restrict__ output,
                               int64_t num_tokens,
                               int64_t hc_mult,
                               int64_t hidden_size) {
  const int64_t token = blockIdx.x;
  const int64_t hidden = blockIdx.y * blockDim.x + threadIdx.x;
  if (token >= num_tokens || hidden >= hidden_size) {
    return;
  }

  float acc = 0.0f;
  const int64_t x_base = token * hc_mult * hidden_size + hidden;
  const int64_t pre_base = token * hc_mult;
  for (int64_t i = 0; i < hc_mult; ++i) {
    acc += static_cast<float>(x_hc[x_base + i * hidden_size]) *
           pre[pre_base + i];
  }
  output[token * hidden_size + hidden] = static_cast<scalar_t>(acc);
}

template <typename scalar_t>
void dispatch_dsv4_hc_pre_combine(const torch::Tensor& x_hc,
                                  const torch::Tensor& pre,
                                  torch::Tensor& output,
                                  int64_t num_tokens,
                                  int64_t hc_mult,
                                  int64_t hidden_size) {
  dim3 grid(num_tokens,
            (hidden_size + kHcPreCombineBlockSize - 1) /
                kHcPreCombineBlockSize);
  dim3 block(kHcPreCombineBlockSize);
  dsv4_hc_pre_combine_kernel<scalar_t>
      <<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
          x_hc.data_ptr<scalar_t>(),
          pre.data_ptr<float>(),
          output.data_ptr<scalar_t>(),
          num_tokens,
          hc_mult,
          hidden_size);
}

}  // namespace

torch::Tensor deepseek_v4_gather_cache(
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const std::optional<torch::Tensor>& output) {
  CHECK(cache.defined() && block_table.defined())
      << "deepseek_v4_gather_cache expects cache and block_table.";
  CHECK_GT(kv_len, 0) << "deepseek_v4_gather_cache expects positive kv_len.";
  CHECK_GE(cache.dim(), 3)
      << "DeepSeek-V4 gather cache expects [blocks, block_size, ..., dim].";
  CHECK_EQ(block_table.dim(), 2)
      << "DeepSeek-V4 gather cache expects block_table [batch, max_blocks].";
  CHECK_GE(sequence_index, 0);
  CHECK_LT(sequence_index, block_table.size(0));
  CHECK(block_table.scalar_type() == torch::kInt32 ||
        block_table.scalar_type() == torch::kInt64)
      << "DeepSeek-V4 gather cache expects int32/int64 block_table.";
  CHECK(cache.is_contiguous())
      << "DeepSeek-V4 gather cache expects contiguous cache.";
  CHECK(block_table.is_contiguous())
      << "DeepSeek-V4 gather cache expects contiguous block_table.";

  const int64_t block_size = cache.size(1);
  const int64_t num_blocks = cache.size(0);
  const int64_t max_blocks_per_seq = block_table.size(1);
  const int64_t gather_len =
      std::min<int64_t>(kv_len, max_blocks_per_seq * block_size);
  CHECK_GT(gather_len, 0);

  auto cache_2d = cache.view({num_blocks * block_size, -1});
  const int64_t row_width = cache_2d.size(1);
  torch::Tensor out =
      output.has_value()
          ? output.value()
          : torch::empty({gather_len, row_width}, cache.options());
  CHECK(out.defined());
  CHECK_EQ(out.dim(), 2);
  CHECK_EQ(out.size(0), gather_len);
  CHECK_EQ(out.size(1), row_width);
  CHECK_EQ(out.scalar_type(), cache.scalar_type());
  CHECK(out.is_contiguous())
      << "DeepSeek-V4 gather cache output must be contiguous.";

  DISPATCH_FLOATING_TYPES(cache.scalar_type(), "dsv4_gather_cache", [&] {
    dispatch_dsv4_gather_cache<scalar_t>(cache_2d,
                                         block_table,
                                         out,
                                         sequence_index,
                                         gather_len,
                                         row_width,
                                         block_size,
                                         num_blocks,
                                         max_blocks_per_seq);
  });
  return out;
}

void deepseek_v4_scatter_cache(torch::Tensor cache,
                               torch::Tensor slot_ids,
                               torch::Tensor values) {
  if (!cache.defined() || !slot_ids.defined() || !values.defined() ||
      cache.numel() == 0 || slot_ids.numel() == 0 || values.numel() == 0) {
    return;
  }
  CHECK_EQ(cache.scalar_type(), values.scalar_type())
      << "DeepSeek-V4 scatter cache expects cache/value dtype match.";
  CHECK_EQ(cache.device(), values.device())
      << "DeepSeek-V4 scatter cache expects cache/value device match.";
  CHECK(cache.is_contiguous())
      << "DeepSeek-V4 scatter cache expects contiguous cache.";
  CHECK_GE(values.dim(), 1)
      << "DeepSeek-V4 scatter cache expects value dim >= 1.";
  CHECK(slot_ids.scalar_type() == torch::kInt32 ||
        slot_ids.scalar_type() == torch::kInt64)
      << "DeepSeek-V4 scatter cache expects int32/int64 slot mapping.";

  auto value_2d = values.reshape({-1, values.size(values.dim() - 1)})
                      .contiguous();
  const int64_t value_width = value_2d.size(1);
  const int64_t cache_width = cache.size(cache.dim() - 1);
  CHECK_GT(value_width, 0);
  CHECK_GT(cache_width, 0);
  CHECK_EQ(cache.numel() % cache_width, 0)
      << "DeepSeek-V4 scatter cache cannot flatten destination cache.";
  auto cache_2d = cache.view({-1, cache_width});
  const int64_t cache_rows = cache_2d.size(0);
  auto slots = slot_ids.reshape({-1});
  if (slots.device() != cache.device()) {
    slots = slots.to(cache.device());
  }
  slots = slots.contiguous();

  const int64_t update_rows =
      std::min<int64_t>(slots.size(0), value_2d.size(0));
  if (update_rows <= 0) {
    return;
  }
  constexpr int64_t kFlashMlaRopeHeadDim = 64;
  if (cache_width != value_width) {
    CHECK_EQ(cache_width, value_width + kFlashMlaRopeHeadDim)
        << "DeepSeek-V4 scatter only supports equal row widths or the "
           "FlashMLA [V, Kpe] cache layout.";
    if (slots.scalar_type() == torch::kInt32) {
      dispatch_dsv4_scatter_flashmla_cache<int32_t>(value_2d,
                                                    cache_2d,
                                                    slots,
                                                    update_rows,
                                                    cache_rows,
                                                    value_width,
                                                    cache_width,
                                                    kFlashMlaRopeHeadDim);
    } else {
      dispatch_dsv4_scatter_flashmla_cache<int64_t>(value_2d,
                                                    cache_2d,
                                                    slots,
                                                    update_rows,
                                                    cache_rows,
                                                    value_width,
                                                    cache_width,
                                                    kFlashMlaRopeHeadDim);
    }
    return;
  }

  const int64_t row_bytes = value_width * value_2d.element_size();
  if (slots.scalar_type() == torch::kInt32) {
    dispatch_dsv4_scatter_cache<int32_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  } else {
    dispatch_dsv4_scatter_cache<int64_t>(
        value_2d, cache_2d, slots, update_rows, cache_rows, row_bytes);
  }
}

torch::Tensor deepseek_v4_hc_pre_combine(
    const torch::Tensor& x_hc,
    const torch::Tensor& pre,
    const std::optional<torch::Tensor>& output) {
  CHECK(x_hc.defined() && pre.defined())
      << "deepseek_v4_hc_pre_combine expects x_hc and pre.";
  CHECK_EQ(x_hc.dim(), 3)
      << "DeepSeek-V4 hc_pre_combine expects x_hc [tokens, hc_mult, hidden].";
  CHECK_EQ(pre.dim(), 2)
      << "DeepSeek-V4 hc_pre_combine expects pre [tokens, hc_mult].";
  CHECK(x_hc.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine expects contiguous x_hc.";
  CHECK(pre.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine expects contiguous pre.";
  CHECK_EQ(pre.scalar_type(), torch::kFloat32)
      << "DeepSeek-V4 hc_pre_combine expects fp32 pre.";
  CHECK_EQ(pre.device(), x_hc.device());

  const int64_t num_tokens = x_hc.size(0);
  const int64_t hc_mult = x_hc.size(1);
  const int64_t hidden_size = x_hc.size(2);
  CHECK_GT(num_tokens, 0);
  CHECK_GT(hc_mult, 0);
  CHECK_GT(hidden_size, 0);
  CHECK_EQ(pre.size(0), num_tokens);
  CHECK_EQ(pre.size(1), hc_mult);

  torch::Tensor out =
      output.has_value() ? output.value()
                         : torch::empty({num_tokens, hidden_size},
                                        x_hc.options());
  CHECK(out.defined());
  CHECK_EQ(out.dim(), 2);
  CHECK_EQ(out.size(0), num_tokens);
  CHECK_EQ(out.size(1), hidden_size);
  CHECK_EQ(out.scalar_type(), x_hc.scalar_type());
  CHECK_EQ(out.device(), x_hc.device());
  CHECK(out.is_contiguous())
      << "DeepSeek-V4 hc_pre_combine output must be contiguous.";

  DISPATCH_FLOATING_TYPES(x_hc.scalar_type(), "dsv4_hc_pre_combine", [&] {
    dispatch_dsv4_hc_pre_combine<scalar_t>(
        x_hc, pre, out, num_tokens, hc_mult, hidden_size);
  });
  return out;
}

}  // namespace xllm::kernel::cuda
