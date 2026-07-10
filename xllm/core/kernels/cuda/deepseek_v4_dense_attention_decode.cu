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
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>

#include "cuda_ops_api.h"
#include "device_utils.cuh"
#include "utils.h"

namespace xllm::kernel::cuda {
namespace {

constexpr int32_t kDecodeAttentionBlockSize = 256;
constexpr int64_t kWarpFusedSafeMaxTotalLen = 512;

bool env_enabled(const char* name, bool default_value = false) {
  const char* value = std::getenv(name);
  if (value == nullptr || std::string(value).empty()) {
    return default_value;
  }
  return std::string(value) != "0" && std::string(value) != "false" &&
         std::string(value) != "FALSE";
}

bool dsv4_paged_decode_trace_enabled() {
  static const bool enabled =
      env_enabled("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_TRACE");
  return enabled;
}

bool dsv4_paged_decode_sync_enabled() {
  static const bool enabled =
      env_enabled("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_SYNC");
  return enabled;
}

bool dsv4_paged_decode_warp_fused_enabled() {
  return env_enabled("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED");
}

bool dsv4_mate_flashmla_enabled() {
  return env_enabled("XLLM_DSV4_MUSA_MATE_FLASHMLA");
}

std::string dsv4_mate_flashmla_uri() {
  const char* value = std::getenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_URI");
  return value == nullptr || std::string(value).empty() ? "mla_ops"
                                                        : std::string(value);
}

ffi::Optional<ffi::Function> try_get_dsv4_mate_flashmla_function(
    bool direct_mla,
    std::string* reason) {
  const char* ops_path = std::getenv("FLASHINFER_OPS_PATH");
  if (ops_path == nullptr || std::string(ops_path).empty()) {
    if (reason != nullptr) {
      *reason = "FLASHINFER_OPS_PATH is not set";
    }
    return ffi::Optional<ffi::Function>();
  }

  const std::string uri = dsv4_mate_flashmla_uri();
  const std::string so_path = path_to_uri_so_lib(uri);
  std::ifstream so_file(so_path);
  if (!so_file.good()) {
    if (reason != nullptr) {
      *reason = "Mate FlashMLA module is missing: " + so_path;
    }
    return ffi::Optional<ffi::Function>();
  }

  try {
    const char* function_name =
        direct_mla ? "mla" : "dispatch_mla_impl_for_fa_interface";
    auto func = get_module(uri)->GetFunction(function_name);
    if (!func.defined()) {
      if (reason != nullptr) {
        *reason = std::string(function_name) + " is not exported by " + so_path;
      }
      return ffi::Optional<ffi::Function>();
    }
    return func;
  } catch (const std::exception& ex) {
    if (reason != nullptr) {
      *reason = "failed to load Mate FlashMLA: " + std::string(ex.what());
    }
    return ffi::Optional<ffi::Function>();
  }
}

bool dsv4_mate_flashmla_direct_enabled() {
  const char* value = std::getenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT");
  if (value == nullptr || std::string(value).empty()) {
    return true;
  }
  const std::string normalized(value);
  return normalized != "0" && normalized != "false" && normalized != "FALSE";
}

int64_t dsv4_mate_flashmla_max_kv_len() {
  const char* value =
      std::getenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN");
  if (value == nullptr || std::string(value).empty()) {
    return int64_t{64};
  }
  return std::max<int64_t>(std::atoll(value), 0);
}

void warn_dsv4_mate_flashmla_fallback(const std::string& reason) {
  if (env_enabled("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT")) {
    CHECK(false) << "DeepSeek-V4 Mate FlashMLA unavailable: " << reason;
  }
  static std::once_flag once;
  std::call_once(once, [&reason]() {
    LOG(WARNING) << "DeepSeek-V4 Mate FlashMLA fallback: " << reason;
  });
}

torch::Tensor try_dsv4_mate_flashmla_decode(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const torch::Tensor& attn_sink,
    double softmax_scale) {
  constexpr int64_t kModelHeadDim = 512;
  constexpr int64_t kNopeHeadDim = 448;
  constexpr int64_t kMateLatentHeadDim = 512;
  constexpr int64_t kMateCacheHeadDim = 576;
  constexpr int64_t kMatePageSize = 64;
  constexpr int64_t kXllmPageSize = 128;
  constexpr int64_t kWorkspaceBytes = 16 * 1024 * 1024;

  if (!dsv4_mate_flashmla_enabled()) {
    return torch::Tensor();
  }
  const int64_t max_kv_len = dsv4_mate_flashmla_max_kv_len();
  if (max_kv_len <= 0 || kv_len > max_kv_len) {
    return torch::Tensor();
  }
  if (q.dim() != 3 || q.size(0) != 1 || q.size(-1) != kModelHeadDim ||
      cache.dim() < 3 ||
      (cache.size(1) != kMatePageSize &&
       cache.size(1) != kXllmPageSize) ||
      cache.size(-1) != kMateCacheHeadDim || block_table.dim() != 2 ||
      sequence_index < 0 || sequence_index >= block_table.size(0) ||
      kv_len <= 0 || (q.scalar_type() != torch::kBFloat16 &&
                      q.scalar_type() != torch::kFloat16)) {
    return torch::Tensor();
  }

  std::string reason;
  const bool direct_mla = dsv4_mate_flashmla_direct_enabled();
  auto func_opt = try_get_dsv4_mate_flashmla_function(direct_mla, &reason);
  if (!func_opt.defined()) {
    warn_dsv4_mate_flashmla_fallback(reason);
    return torch::Tensor();
  }

  try {
    const int64_t num_heads = q.size(1);
    auto mate_cache = cache;
    auto page_table =
        block_table.slice(/*dim=*/0,
                          /*start=*/sequence_index,
                          /*end=*/sequence_index + 1)
            .to(q.device())
            .to(torch::kInt32)
            .contiguous();
    if (cache.size(1) == kXllmPageSize) {
      if (!cache.is_contiguous()) {
        warn_dsv4_mate_flashmla_fallback(
            "128-token cache must be contiguous for zero-copy page splitting");
        return torch::Tensor();
      }
      auto split_sizes = cache.sizes().vec();
      split_sizes[0] *= kXllmPageSize / kMatePageSize;
      split_sizes[1] = kMatePageSize;
      mate_cache = cache.view(split_sizes);

      auto first_subpage = page_table * 2;
      page_table = torch::stack({first_subpage, first_subpage + 1}, -1)
                       .reshape({1, -1})
                       .contiguous();
    }
    const int64_t used_pages =
        (kv_len + kMatePageSize - 1) / kMatePageSize;
    if (used_pages > page_table.size(1)) {
      warn_dsv4_mate_flashmla_fallback(
          "full-prefix attention exceeds the expanded page table");
      return torch::Tensor();
    }
    auto used_page_ids = page_table.slice(/*dim=*/1,
                                          /*start=*/0,
                                          /*end=*/used_pages)
                             .reshape({-1});
    // Mate's non-ASM kernel derives PageCount from ckv.size(0), while xLLM's
    // cache is globally over-provisioned. Compact the active prefix so cache
    // and page-table extents agree. Keep one valid lookahead page for Mate's
    // next-page prefetch, including prefixes that span multiple 64-token
    // pages. The inactive copy is cleared below.
    used_page_ids = torch::cat(
        {used_page_ids, used_page_ids.slice(/*dim=*/0, /*start=*/used_pages - 1)},
        /*dim=*/0);
    mate_cache = mate_cache.index_select(
        /*dim=*/0, used_page_ids.to(torch::kLong));
    // xLLM allocates KV pages without initializing rows that have not been
    // written yet. Mate may still load masked value rows from the final page,
    // where 0 * NaN contaminates the output accumulator. The compact buffer is
    // private to this launch, so clear only its inactive tail.
    auto compact_rows = mate_cache.view(
        {-1, mate_cache.size(-2), mate_cache.size(-1)});
    if (kv_len < compact_rows.size(0)) {
      compact_rows.slice(/*dim=*/0, /*start=*/kv_len).zero_();
    }
    page_table = torch::arange(
                     used_page_ids.numel(),
                     torch::TensorOptions()
                         .dtype(torch::kInt32)
                         .device(q.device()))
                     .view({1, -1});

    auto q_4d = q.unsqueeze(1);
    auto q_latent = torch::zeros(
        {1, 1, num_heads, kMateLatentHeadDim}, q.options());
    q_latent.slice(/*dim=*/-1, /*start=*/0, /*end=*/kNopeHeadDim)
        .copy_(q_4d.slice(
            /*dim=*/-1, /*start=*/0, /*end=*/kNopeHeadDim));
    auto q_rope = q_4d.slice(/*dim=*/-1,
                             /*start=*/kNopeHeadDim,
                             /*end=*/kModelHeadDim)
                      .contiguous();
    auto ckv = mate_cache.slice(/*dim=*/-1,
                                /*start=*/0,
                                /*end=*/kMateLatentHeadDim);
    auto kpe = mate_cache.slice(/*dim=*/-1,
                                /*start=*/kMateLatentHeadDim,
                                /*end=*/kMateCacheHeadDim);
    auto cache_seqlens = torch::full(
        {1},
        kv_len,
        torch::TensorOptions().dtype(torch::kInt32).device(q.device()));
    auto output = torch::empty_like(q_latent);
    auto softmax_lse = torch::empty(
        {1, 1, num_heads},
        torch::TensorOptions().dtype(torch::kFloat32).device(q.device()));
    torch::Tensor workspace;
    if (!direct_mla) {
      workspace = torch::empty(
          {kWorkspaceBytes},
          torch::TensorOptions().dtype(torch::kUInt8).device(q.device()));
    }
    bind_musa_tvmffi_stream(q.device());
    wait_musa_ffi_stream_for_current(q.device());
    auto func = func_opt.value();
    if (direct_mla) {
      func(to_ffi_tensor(q_latent),
           to_ffi_tensor(q_rope),
           to_ffi_tensor(ckv),
           to_ffi_tensor(kpe),
           to_ffi_tensor(page_table),
           to_ffi_tensor(cache_seqlens),
           to_ffi_tensor(output),
           to_ffi_tensor(softmax_lse),
           softmax_scale,
           /*is_causal=*/false);
    } else {
      func(to_ffi_tensor(q_latent),
           to_ffi_tensor(q_rope),
           to_ffi_tensor(ckv),
           to_ffi_tensor(kpe),
           to_ffi_tensor(cache_seqlens),
           to_ffi_tensor(page_table),
           softmax_scale,
           /*is_causal=*/false,
           /*cu_seqlens_q=*/ffi::Optional<ffi::Tensor>(),
           /*max_seqlen_q=*/ffi::Optional<int64_t>(),
           to_ffi_tensor(output),
           to_ffi_tensor(softmax_lse),
           to_ffi_tensor(workspace),
           /*is_inited=*/false);
    }
    wait_current_musa_stream_for_ffi(q.device());

    if (env_enabled("XLLM_DSV4_MUSA_MATE_FLASHMLA_SYNC")) {
      sync_musa_ffi_stream(q.device());
    }

    if (env_enabled("XLLM_DSV4_MUSA_MATE_FLASHMLA_VERIFY")) {
      static thread_local int64_t raw_compare_call = 0;
      const int64_t call = raw_compare_call++;
      auto output_fp32 = output.to(torch::kFloat32);
      auto lse_fp32 = softmax_lse.to(torch::kFloat32);
      LOG(INFO) << "[DSV4_MATE_FLASHMLA_RAW] call=" << call
                << " inferred_layer=" << (call % 43) << " kv_len=" << kv_len
                << " q_latent_absmax="
                << q_latent.abs().max().item<float>()
                << " q_rope_absmax=" << q_rope.abs().max().item<float>()
                << " ckv_absmax=" << ckv.abs().max().item<float>()
                << " kpe_absmax=" << kpe.abs().max().item<float>()
                << " output_finite="
                << output_fp32.isfinite().all().item<bool>()
                << " output_absmax=" << output_fp32.abs().max().item<float>()
                << " lse_finite=" << lse_fp32.isfinite().all().item<bool>()
                << " lse_min=" << lse_fp32.min().item<float>()
                << " lse_max=" << lse_fp32.max().item<float>();
    }

    auto model_output =
        output.slice(/*dim=*/2, /*start=*/0, /*end=*/num_heads);
    auto model_lse =
        softmax_lse.slice(/*dim=*/2, /*start=*/0, /*end=*/num_heads);
    if (attn_sink.defined() && attn_sink.numel() == num_heads) {
      auto sink = attn_sink.to(torch::kFloat32).view({1, 1, num_heads});
      auto retained_mass = torch::sigmoid(model_lse - sink).unsqueeze(-1);
      model_output.mul_(retained_mass.to(model_output.scalar_type()));
    }
    return model_output.squeeze(1).contiguous();
  } catch (const std::exception& ex) {
    warn_dsv4_mate_flashmla_fallback(ex.what());
    return torch::Tensor();
  }
}

bool dsv4_paged_decode_warp_fused_allow_unsafe_long() {
  return env_enabled(
      "XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_ALLOW_UNSAFE_LONG");
}

int64_t dsv4_paged_decode_warp_fused_requested_max_total_len() {
  const char* value =
      std::getenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN");
  if (value == nullptr || std::string(value).empty()) {
    return kWarpFusedSafeMaxTotalLen;
  }
  const int64_t parsed = std::atoll(value);
  return parsed > 0 ? parsed : int64_t{0};
}

int64_t dsv4_paged_decode_warp_fused_max_total_len() {
  const int64_t requested =
      dsv4_paged_decode_warp_fused_requested_max_total_len();
  if (dsv4_paged_decode_warp_fused_allow_unsafe_long()) {
    return requested;
  }
  return requested > 0 ? std::min<int64_t>(requested, kWarpFusedSafeMaxTotalLen)
                       : int64_t{0};
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kDecodeAttentionBlockSize)
    dsv4_dense_decode_scores_kernel(const scalar_t* __restrict__ q,
                                    const scalar_t* __restrict__ kv,
                                    const scalar_t* __restrict__ compressed_kv,
                                    float* __restrict__ scores,
                                    int64_t num_heads,
                                    int64_t head_dim,
                                    int64_t kv_len,
                                    int64_t compressed_kv_len,
                                    float softmax_scale) {
  const int64_t head = blockIdx.x;
  const int64_t token = blockIdx.y;
  const int64_t total_len = kv_len + compressed_kv_len;
  if (head >= num_heads || token >= total_len) {
    return;
  }

  const scalar_t* row = token < kv_len
                            ? kv + token * head_dim
                            : compressed_kv + (token - kv_len) * head_dim;
  const scalar_t* q_row = q + head * head_dim;

  float sum = 0.0f;
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    sum += convert_to_float(q_row[dim]) * convert_to_float(row[dim]);
  }

  __shared__ float shared[kDecodeAttentionBlockSize];
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scores[head * total_len + token] = shared[0] * softmax_scale;
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kDecodeAttentionBlockSize)
    dsv4_dense_decode_context_kernel(const float* __restrict__ scores,
                                     const scalar_t* __restrict__ kv,
                                     const scalar_t* __restrict__ compressed_kv,
                                     const float* __restrict__ attn_sink,
                                     scalar_t* __restrict__ output,
                                     int64_t num_heads,
                                     int64_t head_dim,
                                     int64_t kv_len,
                                     int64_t compressed_kv_len,
                                     bool has_attn_sink) {
  const int64_t head = blockIdx.x;
  const int64_t total_len = kv_len + compressed_kv_len;
  if (head >= num_heads || total_len <= 0) {
    return;
  }

  const float* head_scores = scores + head * total_len;

  float local_max = -INFINITY;
  for (int64_t token = threadIdx.x; token < total_len; token += blockDim.x) {
    local_max = fmaxf(local_max, head_scores[token]);
  }

  __shared__ float shared[kDecodeAttentionBlockSize];
  shared[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] =
          fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_score = shared[0];

  float local_denom = 0.0f;
  for (int64_t token = threadIdx.x; token < total_len; token += blockDim.x) {
    local_denom += expf(head_scores[token] - max_score);
  }
  shared[threadIdx.x] = local_denom;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    }
    __syncthreads();
  }
  float denom = shared[0];
  if (has_attn_sink) {
    denom += expf(attn_sink[head] - max_score);
  }
  denom = fmaxf(denom, 1.0e-20f);

  scalar_t* out_head = output + head * head_dim;
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < total_len; ++token) {
      const scalar_t* row = token < kv_len
                                ? kv + token * head_dim
                                : compressed_kv + (token - kv_len) * head_dim;
      const float prob = expf(head_scores[token] - max_score) / denom;
      acc += prob * convert_to_float(row[dim]);
    }
    out_head[dim] = static_cast<scalar_t>(acc);
  }
}

template <typename index_t>
__device__ __forceinline__ int64_t
dsv4_paged_flat_row_from_table(const index_t* __restrict__ block_table,
                               int64_t sequence_index,
                               int64_t logical_pos,
                               int64_t block_size,
                               int64_t num_blocks,
                               int64_t max_blocks_per_seq) {
  const int64_t table_idx = logical_pos / block_size;
  const int64_t block_offset = logical_pos % block_size;
  if (table_idx < 0 || table_idx >= max_blocks_per_seq) {
    return int64_t{-1};
  }

  int64_t block_id = static_cast<int64_t>(
      block_table[sequence_index * max_blocks_per_seq + table_idx]);
  int64_t flat = block_id * block_size + block_offset;
  if ((flat < 0 || flat >= num_blocks * block_size) && block_id > 0) {
    flat = (block_id - 1) * block_size + block_offset;
  }
  return (flat >= 0 && flat < num_blocks * block_size) ? flat : int64_t{-1};
}

template <typename index_t>
__global__ void XLLM_KERNEL_ATTR(kDecodeAttentionBlockSize)
    dsv4_paged_row_indices_kernel(const index_t* __restrict__ block_table,
                                  int64_t* __restrict__ row_indices,
                                  int64_t sequence_index,
                                  int64_t kv_start,
                                  int64_t kv_window_len,
                                  int64_t block_size,
                                  int64_t num_blocks,
                                  int64_t max_blocks_per_seq) {
  const int64_t token = blockIdx.x * blockDim.x + threadIdx.x;
  if (token >= kv_window_len) {
    return;
  }

  const int64_t logical_pos = kv_start + token;
  row_indices[token] = dsv4_paged_flat_row_from_table(block_table,
                                                      sequence_index,
                                                      logical_pos,
                                                      block_size,
                                                      num_blocks,
                                                      max_blocks_per_seq);
}

#if !defined(USE_DCU)
__device__ __forceinline__ float dsv4_warp_sum(float value) {
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

__device__ __forceinline__ float dsv4_block_max(float value,
                                                float* __restrict__ scratch) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] =
          fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  return scratch[0];
}

__device__ __forceinline__ float dsv4_block_sum(float value,
                                                float* __restrict__ scratch) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      scratch[threadIdx.x] += scratch[threadIdx.x + stride];
    }
    __syncthreads();
  }
  return scratch[0];
}

template <typename scalar_t, typename index_t>
__global__ void XLLM_KERNEL_ATTR(kDecodeAttentionBlockSize)
    dsv4_paged_decode_warp_fused_kernel(
        const scalar_t* __restrict__ q,
        const scalar_t* __restrict__ cache,
        const index_t* __restrict__ block_table,
        const scalar_t* __restrict__ dense_compressed_kv,
        const scalar_t* __restrict__ compressed_cache,
        const index_t* __restrict__ compressed_block_table,
        const float* __restrict__ attn_sink,
        scalar_t* __restrict__ output,
        int64_t sequence_index,
        int64_t kv_start,
        int64_t kv_window_len,
        int64_t block_size,
        int64_t num_blocks,
        int64_t max_blocks_per_seq,
        int64_t compressed_sequence_index,
        int64_t paged_compressed_kv_len,
        int64_t compressed_block_size,
        int64_t compressed_num_blocks,
        int64_t compressed_max_blocks_per_seq,
        int64_t num_heads,
        int64_t head_dim,
        int64_t dense_compressed_kv_len,
        int64_t row_width,
        int64_t compressed_row_width,
        float softmax_scale,
        bool has_attn_sink) {
  const int64_t head = blockIdx.x;
  const int64_t total_len =
      kv_window_len + paged_compressed_kv_len + dense_compressed_kv_len;
  if (head >= num_heads || total_len <= 0) {
    return;
  }

  extern __shared__ float shared[];
  float* scores = shared;
  float* reduce = shared + total_len;

  constexpr int kWarpsPerBlock = kDecodeAttentionBlockSize / WARP_SIZE;
  const int warp_id = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  const scalar_t* q_row = q + head * head_dim;

  for (int64_t token = warp_id; token < total_len; token += kWarpsPerBlock) {
    bool row_valid = true;
    const scalar_t* row = nullptr;
    if (token < kv_window_len) {
      const int64_t flat = dsv4_paged_flat_row_from_table(block_table,
                                                          sequence_index,
                                                          kv_start + token,
                                                          block_size,
                                                          num_blocks,
                                                          max_blocks_per_seq);
      row_valid = flat >= 0;
      row = row_valid ? cache + flat * row_width : cache;
    } else if (token < kv_window_len + paged_compressed_kv_len) {
      const int64_t compressed_token = token - kv_window_len;
      const int64_t flat =
          dsv4_paged_flat_row_from_table(compressed_block_table,
                                         compressed_sequence_index,
                                         compressed_token,
                                         compressed_block_size,
                                         compressed_num_blocks,
                                         compressed_max_blocks_per_seq);
      row_valid = flat >= 0;
      row = row_valid ? compressed_cache + flat * compressed_row_width
                      : compressed_cache;
    } else {
      row = dense_compressed_kv +
            (token - kv_window_len - paged_compressed_kv_len) * head_dim;
    }

    float sum = 0.0f;
    if (row_valid) {
      for (int64_t dim = lane; dim < head_dim; dim += WARP_SIZE) {
        sum += convert_to_float(q_row[dim]) * convert_to_float(row[dim]);
      }
      sum = dsv4_warp_sum(sum);
    }
    if (lane == 0) {
      scores[token] = row_valid ? sum * softmax_scale : -INFINITY;
    }
  }
  __syncthreads();

  float local_max = -INFINITY;
  for (int64_t token = threadIdx.x; token < total_len; token += blockDim.x) {
    local_max = fmaxf(local_max, scores[token]);
  }
  const float max_score = dsv4_block_max(local_max, reduce);

  float local_denom = 0.0f;
  for (int64_t token = threadIdx.x; token < total_len; token += blockDim.x) {
    local_denom += expf(scores[token] - max_score);
  }
  float denom = dsv4_block_sum(local_denom, reduce);
  if (threadIdx.x == 0 && has_attn_sink) {
    reduce[0] = denom + expf(attn_sink[head] - max_score);
  } else if (threadIdx.x == 0) {
    reduce[0] = denom;
  }
  __syncthreads();
  denom = fmaxf(reduce[0], 1.0e-20f);

  scalar_t* out_head = output + head * head_dim;
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < total_len; ++token) {
      bool row_valid = true;
      const scalar_t* row = nullptr;
      if (token < kv_window_len) {
        const int64_t flat = dsv4_paged_flat_row_from_table(block_table,
                                                            sequence_index,
                                                            kv_start + token,
                                                            block_size,
                                                            num_blocks,
                                                            max_blocks_per_seq);
        row_valid = flat >= 0;
        row = row_valid ? cache + flat * row_width : cache;
      } else if (token < kv_window_len + paged_compressed_kv_len) {
        const int64_t compressed_token = token - kv_window_len;
        const int64_t flat =
            dsv4_paged_flat_row_from_table(compressed_block_table,
                                           compressed_sequence_index,
                                           compressed_token,
                                           compressed_block_size,
                                           compressed_num_blocks,
                                           compressed_max_blocks_per_seq);
        row_valid = flat >= 0;
        row = row_valid ? compressed_cache + flat * compressed_row_width
                        : compressed_cache;
      } else {
        row = dense_compressed_kv +
              (token - kv_window_len - paged_compressed_kv_len) * head_dim;
      }
      if (!row_valid) {
        continue;
      }
      const float prob = expf(scores[token] - max_score) / denom;
      acc += prob * convert_to_float(row[dim]);
    }
    out_head[dim] = static_cast<scalar_t>(acc);
  }
}
#endif  // !defined(USE_DCU)

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kDecodeAttentionBlockSize)
    dsv4_paged_decode_scores_kernel(
        const scalar_t* __restrict__ q,
        const scalar_t* __restrict__ cache,
        const int64_t* __restrict__ row_indices,
        const scalar_t* __restrict__ dense_compressed_kv,
        const scalar_t* __restrict__ compressed_cache,
        const int64_t* __restrict__ compressed_row_indices,
        float* __restrict__ scores,
        int64_t num_heads,
        int64_t head_dim,
        int64_t kv_window_len,
        int64_t paged_compressed_kv_len,
        int64_t dense_compressed_kv_len,
        int64_t row_width,
        int64_t compressed_row_width,
        float softmax_scale) {
  const int64_t head = blockIdx.x;
  const int64_t token = blockIdx.y;
  const int64_t total_len =
      kv_window_len + paged_compressed_kv_len + dense_compressed_kv_len;
  if (head >= num_heads || token >= total_len) {
    return;
  }

  bool row_valid = true;
  const scalar_t* row = nullptr;
  if (token < kv_window_len) {
    const int64_t flat = row_indices[token];
    row_valid = flat >= 0;
    row = row_valid ? cache + flat * row_width : cache;
  } else if (token < kv_window_len + paged_compressed_kv_len) {
    const int64_t flat = compressed_row_indices[token - kv_window_len];
    row_valid = flat >= 0;
    row = row_valid ? compressed_cache + flat * compressed_row_width
                    : compressed_cache;
  } else {
    row = dense_compressed_kv +
          (token - kv_window_len - paged_compressed_kv_len) * head_dim;
  }
  if (!row_valid) {
    if (threadIdx.x == 0) {
      scores[head * total_len + token] = -INFINITY;
    }
    return;
  }

  const scalar_t* q_row = q + head * head_dim;
  float sum = 0.0f;
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    sum += convert_to_float(q_row[dim]) * convert_to_float(row[dim]);
  }

  __shared__ float shared[kDecodeAttentionBlockSize];
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scores[head * total_len + token] = shared[0] * softmax_scale;
  }
}

template <typename scalar_t>
__global__ void XLLM_KERNEL_ATTR(kDecodeAttentionBlockSize)
    dsv4_paged_decode_context_kernel(
        const float* __restrict__ scores,
        const scalar_t* __restrict__ cache,
        const int64_t* __restrict__ row_indices,
        const scalar_t* __restrict__ dense_compressed_kv,
        const scalar_t* __restrict__ compressed_cache,
        const int64_t* __restrict__ compressed_row_indices,
        const float* __restrict__ attn_sink,
        scalar_t* __restrict__ output,
        int64_t num_heads,
        int64_t head_dim,
        int64_t kv_window_len,
        int64_t paged_compressed_kv_len,
        int64_t dense_compressed_kv_len,
        int64_t row_width,
        int64_t compressed_row_width,
        bool has_attn_sink) {
  const int64_t head = blockIdx.x;
  const int64_t total_len =
      kv_window_len + paged_compressed_kv_len + dense_compressed_kv_len;
  if (head >= num_heads || total_len <= 0) {
    return;
  }

  const float* head_scores = scores + head * total_len;

  float local_max = -INFINITY;
  for (int64_t token = threadIdx.x; token < total_len; token += blockDim.x) {
    local_max = fmaxf(local_max, head_scores[token]);
  }

  __shared__ float shared[kDecodeAttentionBlockSize];
  shared[threadIdx.x] = local_max;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] =
          fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float max_score = shared[0];

  float local_denom = 0.0f;
  for (int64_t token = threadIdx.x; token < total_len; token += blockDim.x) {
    local_denom += expf(head_scores[token] - max_score);
  }
  shared[threadIdx.x] = local_denom;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    }
    __syncthreads();
  }
  float denom = shared[0];
  if (has_attn_sink) {
    denom += expf(attn_sink[head] - max_score);
  }
  denom = fmaxf(denom, 1.0e-20f);

  scalar_t* out_head = output + head * head_dim;
  for (int64_t dim = threadIdx.x; dim < head_dim; dim += blockDim.x) {
    float acc = 0.0f;
    for (int64_t token = 0; token < total_len; ++token) {
      bool row_valid = true;
      const scalar_t* row = nullptr;
      if (token < kv_window_len) {
        const int64_t flat = row_indices[token];
        row_valid = flat >= 0;
        row = row_valid ? cache + flat * row_width : cache;
      } else if (token < kv_window_len + paged_compressed_kv_len) {
        const int64_t flat = compressed_row_indices[token - kv_window_len];
        row_valid = flat >= 0;
        row = row_valid ? compressed_cache + flat * compressed_row_width
                        : compressed_cache;
      } else {
        row = dense_compressed_kv +
              (token - kv_window_len - paged_compressed_kv_len) * head_dim;
      }
      if (!row_valid) {
        continue;
      }
      const float prob = expf(head_scores[token] - max_score) / denom;
      acc += prob * convert_to_float(row[dim]);
    }
    out_head[dim] = static_cast<scalar_t>(acc);
  }
}

}  // namespace

torch::Tensor deepseek_v4_dense_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output) {
  CHECK(q.defined() && kv.defined())
      << "deepseek_v4_dense_attention_decode expects q and kv.";
  CHECK_EQ(q.dim(), 3) << "q must be [1, num_heads, head_dim].";
  CHECK_EQ(q.size(0), 1) << "q must contain exactly one decode token.";
  CHECK_EQ(kv.dim(), 2) << "kv must be [kv_len, head_dim].";
  CHECK_EQ(q.size(2), kv.size(1)) << "q/kv head_dim mismatch.";
  CHECK_EQ(q.scalar_type(), kv.scalar_type()) << "q/kv dtype mismatch.";
  CHECK(q.is_contiguous()) << "q must be contiguous.";
  CHECK(kv.is_contiguous()) << "kv must be contiguous.";

  const bool has_compressed =
      compressed_kv.defined() && compressed_kv.numel() > 0;
  if (has_compressed) {
    CHECK_EQ(compressed_kv.dim(), 2)
        << "compressed_kv must be [compressed_kv_len, head_dim].";
    CHECK_EQ(compressed_kv.size(1), q.size(2))
        << "compressed_kv head_dim mismatch.";
    CHECK_EQ(compressed_kv.scalar_type(), q.scalar_type())
        << "compressed_kv dtype mismatch.";
    CHECK(compressed_kv.is_contiguous()) << "compressed_kv must be contiguous.";
  }

  const bool has_sink = attn_sink.defined() && attn_sink.numel() > 0;
  if (has_sink) {
    CHECK_EQ(attn_sink.dim(), 1) << "attn_sink must be [num_heads].";
    CHECK_EQ(attn_sink.size(0), q.size(1)) << "attn_sink num_heads mismatch.";
    CHECK_EQ(attn_sink.scalar_type(), torch::kFloat32)
        << "attn_sink must be float32.";
    CHECK(attn_sink.is_contiguous()) << "attn_sink must be contiguous.";
  }

  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t kv_len = kv.size(0);
  const int64_t compressed_kv_len = has_compressed ? compressed_kv.size(0) : 0;
  const int64_t total_len = kv_len + compressed_kv_len;

  torch::Tensor out =
      output.has_value() ? output.value() : torch::empty_like(q);
  CHECK(out.defined());
  CHECK(out.sizes() == q.sizes()) << "output must have shape " << q.sizes();
  CHECK_EQ(out.scalar_type(), q.scalar_type()) << "output dtype mismatch.";
  CHECK(out.is_contiguous()) << "output must be contiguous.";

  if (total_len <= 0) {
    out.zero_();
    return out;
  }

  auto scores = torch::empty(
      {num_heads, total_len},
      torch::TensorOptions().dtype(torch::kFloat32).device(q.device()));
  const dim3 score_grid(num_heads, total_len);
  const dim3 block(kDecodeAttentionBlockSize);
  DISPATCH_FLOATING_TYPES(
      q.scalar_type(), "dsv4_dense_decode_scores_kernel", [&] {
        dsv4_dense_decode_scores_kernel<scalar_t>
            <<<score_grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
                q.data_ptr<scalar_t>(),
                kv.data_ptr<scalar_t>(),
                has_compressed ? compressed_kv.data_ptr<scalar_t>() : nullptr,
                scores.data_ptr<float>(),
                num_heads,
                head_dim,
                kv_len,
                compressed_kv_len,
                static_cast<float>(softmax_scale));
      });

  const dim3 context_grid(num_heads);
  DISPATCH_FLOATING_TYPES(
      q.scalar_type(), "dsv4_dense_decode_context_kernel", [&] {
        dsv4_dense_decode_context_kernel<scalar_t>
            <<<context_grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
                scores.data_ptr<float>(),
                kv.data_ptr<scalar_t>(),
                has_compressed ? compressed_kv.data_ptr<scalar_t>() : nullptr,
                has_sink ? attn_sink.data_ptr<float>() : nullptr,
                out.data_ptr<scalar_t>(),
                num_heads,
                head_dim,
                kv_len,
                compressed_kv_len,
                has_sink);
      });

  return out;
}

torch::Tensor deepseek_v4_paged_attention_decode_with_paged_compressed_kv(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t window_size,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& compressed_cache,
    const torch::Tensor& compressed_block_table,
    int64_t compressed_sequence_index,
    int64_t requested_compressed_kv_len,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output) {
  CHECK(q.defined() && cache.defined() && block_table.defined())
      << "deepseek_v4_paged_attention_decode expects q/cache/block_table.";
  CHECK_EQ(q.dim(), 3) << "q must be [1, num_heads, head_dim].";
  CHECK_EQ(q.size(0), 1) << "q must contain exactly one decode token.";
  CHECK_GE(cache.dim(), 3)
      << "cache must be [num_blocks, block_size, ..., head_dim].";
  CHECK_EQ(block_table.dim(), 2) << "block_table must be [batch, max_blocks].";
  CHECK_GE(sequence_index, 0);
  CHECK_LT(sequence_index, block_table.size(0));
  CHECK_GT(kv_len, 0);
  CHECK(q.is_contiguous()) << "q must be contiguous.";
  CHECK(cache.is_contiguous()) << "cache must be contiguous.";
  CHECK(block_table.scalar_type() == torch::kInt32 ||
        block_table.scalar_type() == torch::kInt64)
      << "block_table must be int32 or int64.";
  CHECK_EQ(q.scalar_type(), cache.scalar_type()) << "q/cache dtype mismatch.";
  CHECK_EQ(q.device(), cache.device()) << "q/cache device mismatch.";

  const int64_t num_blocks = cache.size(0);
  const int64_t block_size = cache.size(1);
  const int64_t max_blocks_per_seq = block_table.size(1);
  CHECK_GT(num_blocks, 0);
  CHECK_GT(block_size, 0);
  CHECK_GT(max_blocks_per_seq, 0);

  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t rows = num_blocks * block_size;
  CHECK_EQ(cache.numel() % rows, 0)
      << "cache cannot be flattened as [blocks * block_size, row_width].";
  const int64_t row_width = cache.numel() / rows;
  CHECK_GE(row_width, head_dim)
      << "cache row width must cover q head_dim, got row_width=" << row_width
      << " head_dim=" << head_dim;

  const bool has_dense_compressed =
      compressed_kv.defined() && compressed_kv.numel() > 0;
  if (has_dense_compressed) {
    CHECK_EQ(compressed_kv.dim(), 2)
        << "compressed_kv must be [compressed_kv_len, head_dim].";
    CHECK_EQ(compressed_kv.size(1), head_dim)
        << "compressed_kv head_dim mismatch.";
    CHECK_EQ(compressed_kv.scalar_type(), q.scalar_type())
        << "compressed_kv dtype mismatch.";
    CHECK_EQ(compressed_kv.device(), q.device())
        << "compressed_kv device mismatch.";
    CHECK(compressed_kv.is_contiguous()) << "compressed_kv must be contiguous.";
  }

  const bool has_paged_compressed = requested_compressed_kv_len > 0 &&
                                    compressed_cache.defined() &&
                                    compressed_block_table.defined();
  int64_t compressed_num_blocks = 0;
  int64_t compressed_block_size = 0;
  int64_t compressed_max_blocks_per_seq = 0;
  int64_t compressed_row_width = head_dim;
  if (has_paged_compressed) {
    CHECK_GE(compressed_cache.dim(), 3)
        << "compressed_cache must be [num_blocks, block_size, ..., head_dim].";
    CHECK_EQ(compressed_block_table.dim(), 2)
        << "compressed_block_table must be [batch, max_blocks].";
    CHECK_GE(compressed_sequence_index, 0);
    CHECK_LT(compressed_sequence_index, compressed_block_table.size(0));
    CHECK(compressed_cache.is_contiguous())
        << "compressed_cache must be contiguous.";
    CHECK(compressed_block_table.scalar_type() == torch::kInt32 ||
          compressed_block_table.scalar_type() == torch::kInt64)
        << "compressed_block_table must be int32 or int64.";
    CHECK_EQ(compressed_cache.scalar_type(), q.scalar_type())
        << "compressed_cache dtype mismatch.";
    CHECK_EQ(compressed_cache.device(), q.device())
        << "compressed_cache device mismatch.";

    compressed_num_blocks = compressed_cache.size(0);
    compressed_block_size = compressed_cache.size(1);
    compressed_max_blocks_per_seq = compressed_block_table.size(1);
    CHECK_GT(compressed_num_blocks, 0);
    CHECK_GT(compressed_block_size, 0);
    CHECK_GT(compressed_max_blocks_per_seq, 0);
    const int64_t compressed_rows =
        compressed_num_blocks * compressed_block_size;
    CHECK_EQ(compressed_cache.numel() % compressed_rows, 0)
        << "compressed_cache cannot be flattened as paged rows.";
    compressed_row_width = compressed_cache.numel() / compressed_rows;
    CHECK_GE(compressed_row_width, head_dim)
        << "compressed cache row width must cover q head_dim.";
  }

  const bool has_sink = attn_sink.defined() && attn_sink.numel() > 0;
  if (has_sink) {
    CHECK_EQ(attn_sink.dim(), 1) << "attn_sink must be [num_heads].";
    CHECK_EQ(attn_sink.size(0), num_heads) << "attn_sink num_heads mismatch.";
    CHECK_EQ(attn_sink.scalar_type(), torch::kFloat32)
        << "attn_sink must be float32.";
    CHECK_EQ(attn_sink.device(), q.device()) << "attn_sink device mismatch.";
    CHECK(attn_sink.is_contiguous()) << "attn_sink must be contiguous.";
  }

  const int64_t effective_kv_len =
      std::min<int64_t>(kv_len, max_blocks_per_seq * block_size);
  const int64_t kv_window_len =
      window_size > 0 ? std::min<int64_t>(effective_kv_len, window_size)
                      : effective_kv_len;
  const int64_t kv_start = effective_kv_len - kv_window_len;
  const int64_t dense_compressed_kv_len =
      has_dense_compressed ? compressed_kv.size(0) : int64_t{0};
  const int64_t paged_compressed_kv_len =
      has_paged_compressed ? std::min<int64_t>(requested_compressed_kv_len,
                                               compressed_max_blocks_per_seq *
                                                   compressed_block_size)
                           : int64_t{0};
  const int64_t total_len =
      kv_window_len + paged_compressed_kv_len + dense_compressed_kv_len;

  if (dsv4_paged_decode_trace_enabled()) {
    LOG(INFO) << "[DSV4_PAGED_DECODE] q=" << q.sizes()
              << " cache=" << cache.sizes()
              << " block_table=" << block_table.sizes()
              << " sequence_index=" << sequence_index << " kv_len=" << kv_len
              << " effective_kv_len=" << effective_kv_len
              << " window_size=" << window_size << " kv_start=" << kv_start
              << " kv_window_len=" << kv_window_len
              << " paged_compressed_kv_len=" << paged_compressed_kv_len
              << " dense_compressed_kv_len=" << dense_compressed_kv_len
              << " total_len=" << total_len << " row_width=" << row_width
              << " block_size=" << block_size << " num_blocks=" << num_blocks
              << " max_blocks_per_seq=" << max_blocks_per_seq
              << " block_table_dtype=" << block_table.scalar_type()
              << " dtype=" << q.scalar_type();
  }

  torch::Tensor out =
      output.has_value() ? output.value() : torch::empty_like(q);
  CHECK(out.defined());
  CHECK(out.sizes() == q.sizes()) << "output must have shape " << q.sizes();
  CHECK_EQ(out.scalar_type(), q.scalar_type()) << "output dtype mismatch.";
  CHECK(out.is_contiguous()) << "output must be contiguous.";

  if (total_len <= 0) {
    out.zero_();
    return out;
  }

  auto block_table_contig = block_table.to(cache.device()).contiguous();
  auto compressed_block_table_contig =
      has_paged_compressed ? compressed_block_table.to(cache.device())
                                 .to(block_table.scalar_type())
                                 .contiguous()
                           : block_table_contig;

  torch::Tensor mate_output_for_compare;

#if !defined(USE_DCU)
  if (kv_start == 0 && paged_compressed_kv_len == 0 &&
      dense_compressed_kv_len == 0) {
    auto mate_output = try_dsv4_mate_flashmla_decode(q,
                                                     cache,
                                                     block_table_contig,
                                                     sequence_index,
                                                     effective_kv_len,
                                                     attn_sink,
                                                     softmax_scale);
    if (mate_output.defined()) {
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] Mate FlashMLA launch kv_len="
                  << effective_kv_len << " num_heads=" << num_heads;
      }
      if (env_enabled("XLLM_DSV4_MUSA_MATE_FLASHMLA_VERIFY")) {
        mate_output_for_compare = mate_output;
      } else {
        out.copy_(mate_output);
        return out;
      }
    }
  }
#endif

#if !defined(USE_DCU)
  const int64_t warp_fused_max_total_len =
      dsv4_paged_decode_warp_fused_max_total_len();
  const int64_t warp_fused_requested_max_total_len =
      dsv4_paged_decode_warp_fused_requested_max_total_len();
  if (dsv4_paged_decode_trace_enabled() &&
      dsv4_paged_decode_warp_fused_enabled() &&
      warp_fused_requested_max_total_len != warp_fused_max_total_len &&
      total_len > warp_fused_max_total_len) {
    LOG(INFO)
        << "[DSV4_PAGED_DECODE] warp_fused skip unsafe long total_len="
        << total_len
        << " requested_max_total_len=" << warp_fused_requested_max_total_len
        << " effective_max_total_len=" << warp_fused_max_total_len
        << " set "
           "XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_ALLOW_UNSAFE_LONG=1 "
           "to debug long fused decode";
  }
  if (dsv4_paged_decode_warp_fused_enabled() && warp_fused_max_total_len > 0 &&
      total_len <= warp_fused_max_total_len) {
    const dim3 fused_grid(num_heads);
    const dim3 fused_block(kDecodeAttentionBlockSize);
    const size_t shared_bytes =
        static_cast<size_t>(total_len + kDecodeAttentionBlockSize) *
        sizeof(float);
    const auto stream = c10::cuda::getCurrentCUDAStream();

    if (dsv4_paged_decode_trace_enabled()) {
      LOG(INFO) << "[DSV4_PAGED_DECODE] warp_fused launch total_len="
                << total_len << " kv_window_len=" << kv_window_len
                << " paged_compressed_kv_len=" << paged_compressed_kv_len
                << " dense_compressed_kv_len=" << dense_compressed_kv_len
                << " shared_bytes=" << shared_bytes;
    }

    if (block_table.scalar_type() == torch::kInt32) {
      DISPATCH_FLOATING_TYPES(
          q.scalar_type(), "dsv4_paged_decode_warp_fused_i32", [&] {
            dsv4_paged_decode_warp_fused_kernel<scalar_t, int32_t>
                <<<fused_grid, fused_block, shared_bytes, stream>>>(
                    q.data_ptr<scalar_t>(),
                    cache.data_ptr<scalar_t>(),
                    block_table_contig.data_ptr<int32_t>(),
                    has_dense_compressed ? compressed_kv.data_ptr<scalar_t>()
                                         : nullptr,
                    has_paged_compressed ? compressed_cache.data_ptr<scalar_t>()
                                         : nullptr,
                    compressed_block_table_contig.data_ptr<int32_t>(),
                    has_sink ? attn_sink.data_ptr<float>() : nullptr,
                    out.data_ptr<scalar_t>(),
                    sequence_index,
                    kv_start,
                    kv_window_len,
                    block_size,
                    num_blocks,
                    max_blocks_per_seq,
                    compressed_sequence_index,
                    paged_compressed_kv_len,
                    compressed_block_size,
                    compressed_num_blocks,
                    compressed_max_blocks_per_seq,
                    num_heads,
                    head_dim,
                    dense_compressed_kv_len,
                    row_width,
                    compressed_row_width,
                    static_cast<float>(softmax_scale),
                    has_sink);
          });
    } else {
      DISPATCH_FLOATING_TYPES(
          q.scalar_type(), "dsv4_paged_decode_warp_fused_i64", [&] {
            dsv4_paged_decode_warp_fused_kernel<scalar_t, int64_t>
                <<<fused_grid, fused_block, shared_bytes, stream>>>(
                    q.data_ptr<scalar_t>(),
                    cache.data_ptr<scalar_t>(),
                    block_table_contig.data_ptr<int64_t>(),
                    has_dense_compressed ? compressed_kv.data_ptr<scalar_t>()
                                         : nullptr,
                    has_paged_compressed ? compressed_cache.data_ptr<scalar_t>()
                                         : nullptr,
                    compressed_block_table_contig.data_ptr<int64_t>(),
                    has_sink ? attn_sink.data_ptr<float>() : nullptr,
                    out.data_ptr<scalar_t>(),
                    sequence_index,
                    kv_start,
                    kv_window_len,
                    block_size,
                    num_blocks,
                    max_blocks_per_seq,
                    compressed_sequence_index,
                    paged_compressed_kv_len,
                    compressed_block_size,
                    compressed_num_blocks,
                    compressed_max_blocks_per_seq,
                    num_heads,
                    head_dim,
                    dense_compressed_kv_len,
                    row_width,
                    compressed_row_width,
                    static_cast<float>(softmax_scale),
                    has_sink);
          });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (mate_output_for_compare.defined()) {
      auto diff = (mate_output_for_compare.to(torch::kFloat32) -
                   out.to(torch::kFloat32))
                      .abs();
      static thread_local int64_t compare_call = 0;
      const int64_t call = compare_call++;
      LOG(INFO) << "[DSV4_MATE_FLASHMLA_VERIFY] call=" << call
                << " inferred_layer=" << (call % 43)
                << " kv_len=" << effective_kv_len
                << " max_abs=" << diff.max().item<float>()
                << " mean_abs=" << diff.mean().item<float>()
                << " nonzero=" << diff.ne(0).sum().item<int64_t>()
                << " elements=" << diff.numel();
    }
    if (dsv4_paged_decode_sync_enabled()) {
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] warp_fused sync begin";
      }
      C10_CUDA_CHECK(cudaStreamSynchronize(stream));
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] warp_fused sync done";
      }
    }
    return out;
  }
#endif  // !defined(USE_DCU)

  auto row_indices = torch::empty(
      {kv_window_len},
      torch::TensorOptions().dtype(torch::kLong).device(q.device()));
  auto compressed_row_indices = torch::empty(
      {paged_compressed_kv_len},
      torch::TensorOptions().dtype(torch::kLong).device(q.device()));
  auto scores = torch::empty(
      {num_heads, total_len},
      torch::TensorOptions().dtype(torch::kFloat32).device(q.device()));
  const dim3 score_grid(num_heads, total_len);
  const dim3 context_grid(num_heads);
  const dim3 block(kDecodeAttentionBlockSize);
  const auto stream = c10::cuda::getCurrentCUDAStream();

  if (kv_window_len > 0) {
    const dim3 index_grid(
        ceil_div<int64_t>(kv_window_len, kDecodeAttentionBlockSize));
    if (block_table_contig.scalar_type() == torch::kInt32) {
      dsv4_paged_row_indices_kernel<int32_t><<<index_grid, block, 0, stream>>>(
          block_table_contig.data_ptr<int32_t>(),
          row_indices.data_ptr<int64_t>(),
          sequence_index,
          kv_start,
          kv_window_len,
          block_size,
          num_blocks,
          max_blocks_per_seq);
    } else {
      dsv4_paged_row_indices_kernel<int64_t><<<index_grid, block, 0, stream>>>(
          block_table_contig.data_ptr<int64_t>(),
          row_indices.data_ptr<int64_t>(),
          sequence_index,
          kv_start,
          kv_window_len,
          block_size,
          num_blocks,
          max_blocks_per_seq);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (dsv4_paged_decode_sync_enabled()) {
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] row_indices sync begin";
      }
      C10_CUDA_CHECK(cudaStreamSynchronize(stream));
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] row_indices sync done";
      }
    }
  }

  if (paged_compressed_kv_len > 0) {
    const dim3 compressed_index_grid(
        ceil_div<int64_t>(paged_compressed_kv_len, kDecodeAttentionBlockSize));
    if (compressed_block_table_contig.scalar_type() == torch::kInt32) {
      dsv4_paged_row_indices_kernel<int32_t>
          <<<compressed_index_grid, block, 0, stream>>>(
              compressed_block_table_contig.data_ptr<int32_t>(),
              compressed_row_indices.data_ptr<int64_t>(),
              compressed_sequence_index,
              /*kv_start=*/0,
              paged_compressed_kv_len,
              compressed_block_size,
              compressed_num_blocks,
              compressed_max_blocks_per_seq);
    } else {
      dsv4_paged_row_indices_kernel<int64_t>
          <<<compressed_index_grid, block, 0, stream>>>(
              compressed_block_table_contig.data_ptr<int64_t>(),
              compressed_row_indices.data_ptr<int64_t>(),
              compressed_sequence_index,
              /*kv_start=*/0,
              paged_compressed_kv_len,
              compressed_block_size,
              compressed_num_blocks,
              compressed_max_blocks_per_seq);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }

  DISPATCH_FLOATING_TYPES(q.scalar_type(), "dsv4_paged_decode_attention", [&] {
    dsv4_paged_decode_scores_kernel<scalar_t><<<score_grid, block, 0, stream>>>(
        q.data_ptr<scalar_t>(),
        cache.data_ptr<scalar_t>(),
        row_indices.data_ptr<int64_t>(),
        has_dense_compressed ? compressed_kv.data_ptr<scalar_t>() : nullptr,
        has_paged_compressed ? compressed_cache.data_ptr<scalar_t>() : nullptr,
        compressed_row_indices.data_ptr<int64_t>(),
        scores.data_ptr<float>(),
        num_heads,
        head_dim,
        kv_window_len,
        paged_compressed_kv_len,
        dense_compressed_kv_len,
        row_width,
        compressed_row_width,
        static_cast<float>(softmax_scale));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (dsv4_paged_decode_sync_enabled()) {
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] scores sync begin";
      }
      C10_CUDA_CHECK(cudaStreamSynchronize(stream));
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] scores sync done";
      }
    }
    dsv4_paged_decode_context_kernel<scalar_t>
        <<<context_grid, block, 0, stream>>>(
            scores.data_ptr<float>(),
            cache.data_ptr<scalar_t>(),
            row_indices.data_ptr<int64_t>(),
            has_dense_compressed ? compressed_kv.data_ptr<scalar_t>() : nullptr,
            has_paged_compressed ? compressed_cache.data_ptr<scalar_t>()
                                 : nullptr,
            compressed_row_indices.data_ptr<int64_t>(),
            has_sink ? attn_sink.data_ptr<float>() : nullptr,
            out.data_ptr<scalar_t>(),
            num_heads,
            head_dim,
            kv_window_len,
            paged_compressed_kv_len,
            dense_compressed_kv_len,
            row_width,
            compressed_row_width,
            has_sink);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (dsv4_paged_decode_sync_enabled()) {
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] context "
                     "sync begin";
      }
      C10_CUDA_CHECK(cudaStreamSynchronize(stream));
      if (dsv4_paged_decode_trace_enabled()) {
        LOG(INFO) << "[DSV4_PAGED_DECODE] context "
                     "sync done";
      }
    }
  });
  return out;
}

torch::Tensor deepseek_v4_paged_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t window_size,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output) {
  return deepseek_v4_paged_attention_decode_with_paged_compressed_kv(
      q,
      cache,
      block_table,
      sequence_index,
      kv_len,
      window_size,
      compressed_kv,
      torch::Tensor(),
      torch::Tensor(),
      /*compressed_sequence_index=*/0,
      /*compressed_kv_len=*/0,
      attn_sink,
      softmax_scale,
      output);
}

}  // namespace xllm::kernel::cuda
