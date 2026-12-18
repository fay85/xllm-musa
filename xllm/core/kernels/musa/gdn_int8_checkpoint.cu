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

#include "core/kernels/musa/gdn_int8_checkpoint.h"

#ifndef C10_USE_GLOG
#define C10_USE_GLOG 1
#endif
#include <c10/util/env.h>
#include <glog/logging.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "core/framework/block/musa/gdn_prefix_transfer.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

constexpr int32_t kQuantThreads = 128;
constexpr int32_t kTiledStateDim = 128;
constexpr int32_t kTiledColumns = 16;
constexpr int32_t kConvCopyThreads = 256;

template <typename T>
__device__ __forceinline__ float ssm_to_float(T v);

template <>
__device__ __forceinline__ float ssm_to_float<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ float ssm_to_float<__mt_bfloat16>(__mt_bfloat16 v) {
  return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float ssm_to_float<__half>(__half v) {
  return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T float_to_ssm(float v);

template <>
__device__ __forceinline__ float float_to_ssm<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ __mt_bfloat16 float_to_ssm<__mt_bfloat16>(float v) {
  return __float2bfloat16_rn(v);
}

template <>
__device__ __forceinline__ __half float_to_ssm<__half>(float v) {
  return __float2half_rn(v);
}

template <typename SsmT>
__global__ void quantize_ssm_to_int8_kernel(
    const uint64_t* __restrict__ ssm_ptrs,
    int8_t* __restrict__ qdata,
    __mt_bfloat16* __restrict__ scales,
    int64_t num_ckpt_slots,
    int64_t num_heads,
    int64_t head_v_dim,
    int64_t head_k_dim,
    int64_t active_slot,
    int64_t ckpt_slot) {
  const int64_t layer = static_cast<int64_t>(blockIdx.y);
  const int64_t head = static_cast<int64_t>(blockIdx.x);
  const int64_t head_elems = head_v_dim * head_k_dim;
  const int64_t slot_elems = num_heads * head_elems;
  const SsmT* __restrict__ src =
      reinterpret_cast<const SsmT*>(ssm_ptrs[layer]) +
      active_slot * slot_elems + head * head_elems;
  int8_t* __restrict__ dst_q =
      qdata +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_elems;
  __mt_bfloat16* __restrict__ dst_scale =
      scales +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_k_dim;

  for (int64_t k = static_cast<int64_t>(threadIdx.x); k < head_k_dim;
       k += static_cast<int64_t>(blockDim.x)) {
    float amax = 0.0f;
    for (int64_t v = 0; v < head_v_dim; ++v) {
      const float val = fabsf(ssm_to_float(src[v * head_k_dim + k]));
      amax = fmaxf(amax, val);
    }
    const float raw_scale = fmaxf(amax, 1e-8f) / 127.0f;
    const __mt_bfloat16 scale_bf16 = __float2bfloat16_rn(raw_scale);
    float q_scale = __bfloat162float(scale_bf16);
    if (q_scale < 1e-12f) {
      q_scale = 1e-12f;
    }
    const float inv_scale = 1.0f / q_scale;
    dst_scale[k] = scale_bf16;

    for (int64_t v = 0; v < head_v_dim; ++v) {
      const float val = ssm_to_float(src[v * head_k_dim + k]);
      float qf = nearbyintf(val * inv_scale);
      qf = fminf(fmaxf(qf, -127.0f), 127.0f);
      dst_q[v * head_k_dim + k] = static_cast<int8_t>(qf);
    }
  }
}

template <typename SsmT>
__global__ void dequantize_ssm_from_int8_kernel(
    const uint64_t* __restrict__ ssm_ptrs,
    const int8_t* __restrict__ qdata,
    const __mt_bfloat16* __restrict__ scales,
    int64_t num_ckpt_slots,
    int64_t num_heads,
    int64_t head_v_dim,
    int64_t head_k_dim,
    int64_t active_slot,
    int64_t ckpt_slot) {
  const int64_t layer = static_cast<int64_t>(blockIdx.y);
  const int64_t head = static_cast<int64_t>(blockIdx.x);
  const int64_t head_elems = head_v_dim * head_k_dim;
  const int64_t slot_elems = num_heads * head_elems;
  SsmT* __restrict__ dst = reinterpret_cast<SsmT*>(ssm_ptrs[layer]) +
                           active_slot * slot_elems + head * head_elems;
  const int8_t* __restrict__ src_q =
      qdata +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_elems;
  const __mt_bfloat16* __restrict__ src_scale =
      scales +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_k_dim;

  for (int64_t k = static_cast<int64_t>(threadIdx.x); k < head_k_dim;
       k += static_cast<int64_t>(blockDim.x)) {
    const float q_scale = __bfloat162float(src_scale[k]);
    for (int64_t v = 0; v < head_v_dim; ++v) {
      const float val = static_cast<float>(src_q[v * head_k_dim + k]) * q_scale;
      dst[v * head_k_dim + k] = float_to_ssm<SsmT>(val);
    }
  }
}

__global__ void copy_conv_slot_kernel(const uint64_t* __restrict__ conv_ptrs,
                                      uint16_t* __restrict__ conv_ckpt,
                                      int64_t num_ckpt_slots,
                                      int64_t conv_elems_per_slot,
                                      int64_t active_slot,
                                      int64_t ckpt_slot,
                                      bool to_ckpt) {
  const int64_t layer = static_cast<int64_t>(blockIdx.y);
  uint16_t* __restrict__ active_ptr =
      reinterpret_cast<uint16_t*>(conv_ptrs[layer]) +
      active_slot * conv_elems_per_slot;
  uint16_t* __restrict__ ckpt_ptr =
      conv_ckpt + (layer * num_ckpt_slots + ckpt_slot) * conv_elems_per_slot;
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  if ((conv_elems_per_slot & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(active_ptr) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(ckpt_ptr) & 15) == 0) {
    const int64_t vec_elems = conv_elems_per_slot >> 3;
    if (idx >= vec_elems) {
      return;
    }
    uint4* __restrict__ a4 = reinterpret_cast<uint4*>(active_ptr);
    uint4* __restrict__ c4 = reinterpret_cast<uint4*>(ckpt_ptr);
    if (to_ckpt) {
      c4[idx] = a4[idx];
    } else {
      a4[idx] = c4[idx];
    }
    return;
  }
  if (idx >= conv_elems_per_slot) {
    return;
  }
  if (to_ckpt) {
    ckpt_ptr[idx] = active_ptr[idx];
  } else {
    active_ptr[idx] = ckpt_ptr[idx];
  }
}

constexpr int64_t kGdnHostSlabSlots = 64;

__global__ void pack_gdn_ckpt_slot_to_staging_kernel(
    const uint8_t* __restrict__ qdata,
    const uint8_t* __restrict__ scales,
    const uint8_t* __restrict__ conv_ckpt,
    uint8_t* __restrict__ staging,
    int64_t num_ckpt_slots,
    int64_t ckpt_slot,
    int64_t q_layer_bytes,
    int64_t s_layer_bytes,
    int64_t c_layer_bytes,
    int64_t q_total_bytes,
    int64_t s_total_bytes) {
  const int64_t layer = static_cast<int64_t>(blockIdx.y);
  const int64_t tid =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
      static_cast<int64_t>(threadIdx.x);
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

  const uint8_t* src_q =
      qdata + (layer * num_ckpt_slots + ckpt_slot) * q_layer_bytes;
  uint8_t* dst_q = staging + layer * q_layer_bytes;
  const int64_t q_vec = q_layer_bytes / 16;
  for (int64_t i = tid; i < q_vec; i += stride) {
    reinterpret_cast<uint4*>(dst_q)[i] =
        reinterpret_cast<const uint4*>(src_q)[i];
  }
  for (int64_t b = q_vec * 16 + tid; b < q_layer_bytes; b += stride) {
    dst_q[b] = src_q[b];
  }

  const uint8_t* src_s =
      scales + (layer * num_ckpt_slots + ckpt_slot) * s_layer_bytes;
  uint8_t* dst_s = staging + q_total_bytes + layer * s_layer_bytes;
  const int64_t s_vec = s_layer_bytes / 16;
  for (int64_t i = tid; i < s_vec; i += stride) {
    reinterpret_cast<uint4*>(dst_s)[i] =
        reinterpret_cast<const uint4*>(src_s)[i];
  }
  for (int64_t b = s_vec * 16 + tid; b < s_layer_bytes; b += stride) {
    dst_s[b] = src_s[b];
  }

  const uint8_t* src_c =
      conv_ckpt + (layer * num_ckpt_slots + ckpt_slot) * c_layer_bytes;
  uint8_t* dst_c =
      staging + q_total_bytes + s_total_bytes + layer * c_layer_bytes;
  const int64_t c_vec = c_layer_bytes / 16;
  for (int64_t i = tid; i < c_vec; i += stride) {
    reinterpret_cast<uint4*>(dst_c)[i] =
        reinterpret_cast<const uint4*>(src_c)[i];
  }
  for (int64_t b = c_vec * 16 + tid; b < c_layer_bytes; b += stride) {
    dst_c[b] = src_c[b];
  }
}

struct GdnHostSlab {
  uint8_t* ptr = nullptr;
  bool is_pinned = false;
};

struct GdnInt8CheckpointPool {
  c10::Device device = c10::Device(c10::kPrivateUse1, 0);
  int64_t num_active_slots = 0;
  int64_t ssm_checkpoint_stride = 1;
  int64_t num_ckpt_slots = 0;
  int64_t num_host_ckpt_slots = 0;
  int64_t num_layers = 0;
  int64_t num_heads = 0;
  int64_t head_v_dim = 0;
  int64_t head_k_dim = 0;
  int64_t conv_elems_per_slot = 0;
  int64_t conv_history_len = 0;
  int64_t conv_channels = 0;
  int64_t q_layer_bytes = 0;
  int64_t s_layer_bytes = 0;
  int64_t c_layer_bytes = 0;
  int64_t q_slot_bytes = 0;
  int64_t s_slot_bytes = 0;
  int64_t c_slot_bytes = 0;
  int64_t total_slot_bytes = 0;
  torch::ScalarType ssm_dtype = torch::kFloat32;
  torch::ScalarType conv_dtype = torch::kBFloat16;
  torch::Tensor qdata;
  torch::Tensor scale;
  torch::Tensor conv_ckpt;
  torch::Tensor staging_buf;
  torch::Tensor d_ssm_ptrs;
  torch::Tensor d_conv_ptrs;
  std::mutex host_slab_mutex;
  std::vector<GdnHostSlab> host_slabs;
  std::mutex side_stream_mutex;
  std::optional<c10::musa::MUSAStream> side_stream;
  std::optional<c10::musa::MUSAStream> demote_stream;
  musaEvent_t main_to_side_event = nullptr;
  musaEvent_t side_done_event = nullptr;
  musaEvent_t main_to_demote_event = nullptr;
  musaEvent_t demote_pack_done_event = nullptr;
  musaEvent_t demote_done_event = nullptr;
  bool side_stream_has_pending = false;
  bool demote_has_pending_pack = false;
  bool demote_has_pending_d2h = false;

  ~GdnInt8CheckpointPool() {
    if (main_to_side_event != nullptr) {
      musaEventDestroy(main_to_side_event);
      main_to_side_event = nullptr;
    }
    if (side_done_event != nullptr) {
      musaEventDestroy(side_done_event);
      side_done_event = nullptr;
    }
    if (main_to_demote_event != nullptr) {
      musaEventDestroy(main_to_demote_event);
      main_to_demote_event = nullptr;
    }
    if (demote_pack_done_event != nullptr) {
      musaEventDestroy(demote_pack_done_event);
      demote_pack_done_event = nullptr;
    }
    if (demote_done_event != nullptr) {
      musaEventDestroy(demote_done_event);
      demote_done_event = nullptr;
    }
    for (auto& slab : host_slabs) {
      if (slab.ptr != nullptr) {
        if (slab.is_pinned) {
          musaFreeHost(slab.ptr);
        } else {
          std::free(slab.ptr);
        }
        slab.ptr = nullptr;
      }
    }
  }
};

uint8_t* ensure_host_ckpt_slot_ptr(GdnInt8CheckpointPool* pool,
                                   int64_t host_slot,
                                   bool* out_is_pinned,
                                   bool startup_allocation = false) {
  CHECK(pool != nullptr);
  CHECK_GE(host_slot, 0);
  CHECK_LT(host_slot, pool->num_host_ckpt_slots);
  const size_t slab_idx = static_cast<size_t>(host_slot / kGdnHostSlabSlots);
  const int64_t in_slab = host_slot % kGdnHostSlabSlots;
  CHECK_LT(slab_idx, pool->host_slabs.size());

  std::lock_guard<std::mutex> lock(pool->host_slab_mutex);
  GdnHostSlab& slab = pool->host_slabs[slab_idx];
  if (slab.ptr == nullptr) {
    const int64_t slots_in_slab = std::min<int64_t>(
        kGdnHostSlabSlots,
        pool->num_host_ckpt_slots -
            static_cast<int64_t>(slab_idx) * kGdnHostSlabSlots);
    const size_t bytes =
        static_cast<size_t>(slots_in_slab * pool->total_slot_bytes);
    const XLLMOptionalDeviceGuard device_guard(pool->device);
    void* raw = nullptr;
    const auto allocation_start = std::chrono::steady_clock::now();
    musaError_t err = musaHostAlloc(&raw, bytes, musaHostAllocDefault);
    if (err == musaSuccess && raw != nullptr) {
      slab.ptr = static_cast<uint8_t*>(raw);
      slab.is_pinned = true;
    } else {
      musaGetLastError();
      void* fallback = nullptr;
      CHECK_EQ(posix_memalign(&fallback, 4096, bytes), 0)
          << "Failed to allocate host DRAM slab for GDN Int8 L2 pool";
      slab.ptr = static_cast<uint8_t*>(fallback);
      slab.is_pinned = false;
    }
    const double allocation_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - allocation_start)
            .count();
    LOG(INFO) << "Allocated MUSA GDN Int8 Host L2 Slab #" << slab_idx
              << ": slots=" << slots_in_slab
              << ", bytes=" << (bytes / (1024.0 * 1024.0)) << " MB"
              << ", pinned=" << slab.is_pinned
              << ", source=" << (startup_allocation ? "startup" : "serving")
              << ", alloc_ms=" << allocation_ms;
  }
  if (out_is_pinned != nullptr) {
    *out_is_pinned = slab.is_pinned;
  }
  return slab.ptr + in_slab * pool->total_slot_bytes;
}

const uint8_t* lookup_host_ckpt_slot_ptr(GdnInt8CheckpointPool* pool,
                                         int64_t host_slot,
                                         bool* out_is_pinned) {
  CHECK(pool != nullptr);
  CHECK_GE(host_slot, 0);
  CHECK_LT(host_slot, pool->num_host_ckpt_slots);
  const size_t slab_idx = static_cast<size_t>(host_slot / kGdnHostSlabSlots);
  const int64_t in_slab = host_slot % kGdnHostSlabSlots;
  std::lock_guard<std::mutex> lock(pool->host_slab_mutex);
  CHECK_LT(slab_idx, pool->host_slabs.size());
  const GdnHostSlab& slab = pool->host_slabs[slab_idx];
  CHECK(slab.ptr != nullptr)
      << "GDN Host L2 slot " << host_slot << " restored before slab allocation";
  if (out_is_pinned != nullptr) {
    *out_is_pinned = slab.is_pinned;
  }
  return slab.ptr + in_slab * pool->total_slot_bytes;
}

std::mutex& pool_mutex() {
  static std::mutex m;
  return m;
}

template <typename SsmT>
__global__ void quantize_single_layer_ssm_to_int8_kernel(
    const SsmT* __restrict__ src_layer_ssm,
    int8_t* __restrict__ qdata,
    __mt_bfloat16* __restrict__ scales,
    int64_t layer,
    int64_t num_ckpt_slots,
    int64_t num_heads,
    int64_t head_v_dim,
    int64_t head_k_dim,
    int64_t ckpt_slot) {
  const int64_t head = static_cast<int64_t>(blockIdx.x);
  const int64_t head_elems = head_v_dim * head_k_dim;
  const SsmT* __restrict__ src = src_layer_ssm + head * head_elems;
  int8_t* __restrict__ dst_q =
      qdata +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_elems;
  __mt_bfloat16* __restrict__ dst_scale =
      scales +
      ((layer * num_ckpt_slots + ckpt_slot) * num_heads + head) * head_k_dim;

  for (int64_t k = static_cast<int64_t>(threadIdx.x); k < head_k_dim;
       k += static_cast<int64_t>(blockDim.x)) {
    float amax = 0.0f;
    for (int64_t v = 0; v < head_v_dim; ++v) {
      const float val = fabsf(ssm_to_float(src[v * head_k_dim + k]));
      amax = fmaxf(amax, val);
    }
    const float raw_scale = fmaxf(amax, 1e-8f) / 127.0f;
    const __mt_bfloat16 scale_bf16 = __float2bfloat16_rn(raw_scale);
    float q_scale = __bfloat162float(scale_bf16);
    if (q_scale < 1e-12f) {
      q_scale = 1e-12f;
    }
    const float inv_scale = 1.0f / q_scale;
    dst_scale[k] = scale_bf16;

    for (int64_t v = 0; v < head_v_dim; ++v) {
      const float val = ssm_to_float(src[v * head_k_dim + k]);
      float qf = nearbyintf(val * inv_scale);
      qf = fminf(fmaxf(qf, -127.0f), 127.0f);
      dst_q[v * head_k_dim + k] = static_cast<int8_t>(qf);
    }
  }
}

// Specialization for the 128 x 128 SSM state. The caller dispatches all other
// shapes to quantize_single_layer_ssm_to_int8_kernel.
template <typename SsmT>
__device__ __forceinline__ void quantize_ssm_tile(
    const SsmT* __restrict__ src_layer_ssm,
    int8_t* __restrict__ qdata,
    __mt_bfloat16* __restrict__ scales,
    int64_t layer,
    int64_t num_ckpt_slots,
    int64_t num_heads,
    int64_t ckpt_slot) {
  constexpr int32_t kParts = kQuantThreads / kTiledColumns;
  const int64_t head = blockIdx.x / (kTiledStateDim / kTiledColumns);
  const int32_t col = threadIdx.x % kTiledColumns;
  const int32_t part = threadIdx.x / kTiledColumns;
  const int32_t k =
      (blockIdx.x % (kTiledStateDim / kTiledColumns)) * kTiledColumns + col;
  const int64_t slot_head =
      (layer * num_ckpt_slots + ckpt_slot) * num_heads + head;
  const SsmT* src =
      src_layer_ssm + (head * kTiledStateDim * kTiledStateDim) + k;
  int8_t* dst = qdata + slot_head * kTiledStateDim * kTiledStateDim + k;
  __shared__ float maxes[kParts][kTiledColumns];
  float values[kTiledStateDim / kParts];
  float amax = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < kTiledStateDim / kParts; ++i) {
    const float val = ssm_to_float(src[(i * kParts + part) * kTiledStateDim]);
    values[i] = val;
    amax = fmaxf(amax, fabsf(val));
  }
  maxes[part][col] = amax;
  __syncthreads();
  if (part == 0) {
#pragma unroll
    for (int32_t i = 1; i < kParts; ++i) {
      amax = fmaxf(amax, maxes[i][col]);
    }
    const __mt_bfloat16 scale =
        __float2bfloat16_rn(fmaxf(amax, 1e-8f) / 127.0f);
    scales[slot_head * kTiledStateDim + k] = scale;
    maxes[0][col] = 1.0f / fmaxf(__bfloat162float(scale), 1e-12f);
  }
  __syncthreads();
  const float inv_scale = maxes[0][col];
#pragma unroll
  for (int32_t i = 0; i < kTiledStateDim / kParts; ++i) {
    const float q = nearbyintf(values[i] * inv_scale);
    dst[(i * kParts + part) * kTiledStateDim] =
        static_cast<int8_t>(fminf(fmaxf(q, -127.0f), 127.0f));
  }
}

template <typename SsmT>
__global__ void quantize_single_layer_ssm_to_int8_tiled_kernel(
    const SsmT* __restrict__ src_layer_ssm,
    int8_t* __restrict__ qdata,
    __mt_bfloat16* __restrict__ scales,
    int64_t layer,
    int64_t num_ckpt_slots,
    int64_t num_heads,
    int64_t ckpt_slot) {
  quantize_ssm_tile(src_layer_ssm,
                    qdata,
                    scales,
                    layer,
                    num_ckpt_slots,
                    num_heads,
                    ckpt_slot);
}

template <typename SsmT>
__global__ void quantize_ssm_tile_and_store_conv_kernel(
    const SsmT* __restrict__ src_layer_ssm,
    int8_t* __restrict__ qdata,
    __mt_bfloat16* __restrict__ scales,
    int64_t layer,
    int64_t num_ckpt_slots,
    int64_t num_heads,
    int64_t ckpt_slot,
    const uint32_t* __restrict__ history,
    uint32_t* __restrict__ checkpoint,
    int64_t history_row_pairs,
    int64_t channel_pairs,
    int64_t dst_cols) {
  const int64_t quant_blocks = num_heads * (kTiledStateDim / kTiledColumns);
  if (blockIdx.x < quant_blocks) {
    quantize_ssm_tile(src_layer_ssm,
                      qdata,
                      scales,
                      layer,
                      num_ckpt_slots,
                      num_heads,
                      ckpt_slot);
    return;
  }

  const int64_t pair =
      (static_cast<int64_t>(blockIdx.x) - quant_blocks) * blockDim.x +
      threadIdx.x;
  if (pair >= channel_pairs) {
    return;
  }
  // Store [dst_rows, channels] directly in history-major layout matching
  // KVCacheShape::kConvHistoryAxis.
  const uint32_t first = history[pair];
  const uint32_t second = history[history_row_pairs + pair];
  const uint32_t third = history[2 * history_row_pairs + pair];
  checkpoint[pair] = first;
  checkpoint[channel_pairs + pair] = second;
  checkpoint[2 * channel_pairs + pair] = third;
  if (dst_cols == 6) {
    checkpoint[3 * channel_pairs + pair] = 0u;
    checkpoint[4 * channel_pairs + pair] = 0u;
    checkpoint[5 * channel_pairs + pair] = 0u;
  }
}

__global__ void copy_single_layer_conv_to_ckpt_kernel(
    const uint16_t* __restrict__ src_conv,
    uint16_t* __restrict__ conv_ckpt,
    int64_t layer,
    int64_t num_ckpt_slots,
    int64_t conv_elems_per_slot,
    int64_t src_elems,
    int64_t ckpt_slot) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= conv_elems_per_slot) {
    return;
  }
  uint16_t* __restrict__ ckpt_ptr =
      conv_ckpt + (layer * num_ckpt_slots + ckpt_slot) * conv_elems_per_slot;
  ckpt_ptr[idx] = (idx < src_elems) ? src_conv[idx] : uint16_t{0};
}

thread_local ScopedGdnSinglepassCheckpointPlan* tls_active_singlepass_plan =
    nullptr;

std::unordered_map<const void*, std::shared_ptr<GdnInt8CheckpointPool>>&
pool_registry() {
  static std::unordered_map<const void*, std::shared_ptr<GdnInt8CheckpointPool>>
      reg;
  return reg;
}

std::unordered_map<const void*,
                   std::pair<std::shared_ptr<GdnInt8CheckpointPool>, int64_t>>&
layer_pool_registry() {
  static std::unordered_map<
      const void*,
      std::pair<std::shared_ptr<GdnInt8CheckpointPool>, int64_t>>
      reg;
  return reg;
}

const void* find_pool_key(const std::vector<::xllm::KVCache>& kv_caches) {
  for (const auto& kv : kv_caches) {
    const torch::Tensor ssm = kv.get_ssm_cache();
    if (ssm.defined() && ssm.numel() > 0) {
      return ssm.data_ptr();
    }
  }
  return nullptr;
}

bool pool_matches_kv_caches(const GdnInt8CheckpointPool& pool,
                            const std::vector<::xllm::KVCache>& kv_caches) {
  int64_t linear_layers = 0;
  for (const auto& kv : kv_caches) {
    const torch::Tensor ssm = kv.get_ssm_cache();
    if (ssm.defined() && ssm.numel() > 0) {
      if (linear_layers == 0) {
        if (ssm.device() != pool.device ||
            ssm.size(0) != pool.num_active_slots ||
            ssm.size(1) != pool.num_heads || ssm.size(2) != pool.head_v_dim ||
            ssm.size(3) != pool.head_k_dim) {
          return false;
        }
      }
      ++linear_layers;
    }
  }
  return linear_layers == pool.num_layers;
}

std::shared_ptr<GdnInt8CheckpointPool> lookup_pool(
    const std::vector<::xllm::KVCache>& kv_caches) {
  const void* key = find_pool_key(kv_caches);
  if (key == nullptr) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(pool_mutex());
  auto& reg = pool_registry();
  auto it = reg.find(key);
  if (it == reg.end() || !pool_matches_kv_caches(*it->second, kv_caches)) {
    return nullptr;
  }
  return it->second;
}

}  // namespace

void init_gdn_int8_checkpoint_pool(
    const std::vector<::xllm::KVCache>& kv_caches,
    int64_t num_ckpt_slots) {
  if (num_ckpt_slots <= 0) {
    return;
  }
  std::vector<uint64_t> ssm_ptrs;
  std::vector<uint64_t> conv_ptrs;
  int64_t num_active_slots = 0;
  int64_t ssm_checkpoint_stride = 1;
  int64_t num_heads = 0;
  int64_t head_v_dim = 0;
  int64_t head_k_dim = 0;
  int64_t conv_elems = 0;
  int64_t conv_history_len = 0;
  int64_t conv_channels = 0;
  torch::ScalarType ssm_dtype = torch::kFloat32;
  torch::ScalarType conv_dtype = torch::kBFloat16;
  std::optional<c10::Device> dev;

  for (const auto& kv : kv_caches) {
    const torch::Tensor ssm = kv.get_ssm_cache();
    const torch::Tensor conv = kv.get_conv_cache();
    if (!ssm.defined() || ssm.numel() == 0) {
      continue;
    }
    CHECK(conv.defined() && conv.numel() > 0)
        << "GDN layer must define both conv and ssm caches";
    CHECK(ssm.is_contiguous() && conv.is_contiguous())
        << "GDN caches must be contiguous for Int8 checkpointing";
    CHECK_EQ(ssm.dim(), 4);
    CHECK_EQ(conv.dim(), 3);
    CHECK_EQ(conv.element_size(), 2)
        << "GDN conv cache must have 2-byte elements";
    CHECK_EQ(ssm.size(0) % conv.size(0), 0)
        << "SSM physical rows must be divisible by logical Conv slots";
    const int64_t layer_stride = ssm.size(0) / conv.size(0);
    if (!dev.has_value()) {
      dev = ssm.device();
      num_active_slots = conv.size(0);
      ssm_checkpoint_stride = layer_stride;
      num_heads = ssm.size(1);
      head_v_dim = ssm.size(2);
      head_k_dim = ssm.size(3);
      conv_history_len = conv.size(1);
      conv_channels = conv.size(2);
      conv_elems = conv_history_len * conv_channels;
      ssm_dtype = ssm.scalar_type();
      conv_dtype = conv.scalar_type();
      CHECK_EQ(torch::elementSize(conv_dtype), 2u)
          << "conv_cache expected 16-bit dtype, got " << conv_dtype;
    } else {
      CHECK_EQ(conv.size(0), num_active_slots);
      CHECK_EQ(layer_stride, ssm_checkpoint_stride);
      CHECK_EQ(ssm.size(1), num_heads);
      CHECK_EQ(ssm.size(2), head_v_dim);
      CHECK_EQ(ssm.size(3), head_k_dim);
      CHECK_EQ(conv.size(1), conv_history_len);
      CHECK_EQ(conv.size(2), conv_channels);
      CHECK_EQ(ssm.scalar_type(), ssm_dtype);
      CHECK_EQ(conv.scalar_type(), conv_dtype);
    }
    ssm_ptrs.push_back(reinterpret_cast<uint64_t>(ssm.data_ptr()));
    conv_ptrs.push_back(reinterpret_cast<uint64_t>(conv.data_ptr()));
  }

  if (ssm_ptrs.empty() || !dev.has_value()) {
    return;
  }

  auto pool = std::make_shared<GdnInt8CheckpointPool>();
  pool->device = *dev;
  pool->num_active_slots = num_active_slots;
  pool->ssm_checkpoint_stride = ssm_checkpoint_stride;
  pool->num_ckpt_slots = num_ckpt_slots;
  pool->num_layers = static_cast<int64_t>(ssm_ptrs.size());
  pool->num_heads = num_heads;
  pool->head_v_dim = head_v_dim;
  pool->head_k_dim = head_k_dim;
  pool->conv_elems_per_slot = conv_elems;
  pool->conv_history_len = conv_history_len;
  pool->conv_channels = conv_channels;
  pool->num_host_ckpt_slots =
      static_cast<int64_t>(::xllm::musa::resolve_gdn_host_ckpt_slots(
          static_cast<uint32_t>(num_ckpt_slots)));
  pool->q_layer_bytes = num_heads * head_v_dim * head_k_dim;
  pool->s_layer_bytes = num_heads * head_k_dim * 2;
  pool->c_layer_bytes = conv_elems * 2;
  pool->q_slot_bytes = pool->num_layers * pool->q_layer_bytes;
  pool->s_slot_bytes = pool->num_layers * pool->s_layer_bytes;
  pool->c_slot_bytes = pool->num_layers * pool->c_layer_bytes;
  pool->total_slot_bytes =
      pool->q_slot_bytes + pool->s_slot_bytes + pool->c_slot_bytes;
  pool->ssm_dtype = ssm_dtype;
  pool->conv_dtype = conv_dtype;
  if (pool->num_host_ckpt_slots > 0) {
    const size_t num_slabs = static_cast<size_t>(
        (pool->num_host_ckpt_slots + kGdnHostSlabSlots - 1) /
        kGdnHostSlabSlots);
    pool->host_slabs.resize(num_slabs);
  }

  const XLLMOptionalDeviceGuard device_guard(*dev);
  pool->qdata = torch::empty(
      {pool->num_layers, num_ckpt_slots, num_heads, head_v_dim, head_k_dim},
      torch::TensorOptions().dtype(torch::kInt8).device(*dev));
  pool->scale =
      torch::empty({pool->num_layers, num_ckpt_slots, num_heads, head_k_dim},
                   torch::TensorOptions().dtype(torch::kBFloat16).device(*dev));
  pool->conv_ckpt =
      torch::empty({pool->num_layers, num_ckpt_slots, conv_elems},
                   torch::TensorOptions().dtype(conv_dtype).device(*dev));
  if (pool->num_host_ckpt_slots > 0) {
    pool->staging_buf =
        torch::empty({pool->total_slot_bytes},
                     torch::TensorOptions().dtype(torch::kUInt8).device(*dev));
  }

  torch::Tensor h_ssm_ptrs =
      torch::from_blob(ssm_ptrs.data(),
                       {pool->num_layers},
                       torch::TensorOptions().dtype(torch::kInt64))
          .clone();
  torch::Tensor h_conv_ptrs =
      torch::from_blob(conv_ptrs.data(),
                       {pool->num_layers},
                       torch::TensorOptions().dtype(torch::kInt64))
          .clone();
  pool->d_ssm_ptrs = h_ssm_ptrs.to(*dev);
  pool->d_conv_ptrs = h_conv_ptrs.to(*dev);
  musaDeviceSynchronize();

  // Reserve the first slabs before publishing the pool so their pinned
  // allocations do not stall the first checkpoint demotions.
  constexpr int64_t kDefaultHostL2PreallocSlabs = 2;
  const int64_t preallocated_slabs =
      std::clamp<int64_t>(kDefaultHostL2PreallocSlabs,
                          0,
                          static_cast<int64_t>(pool->host_slabs.size()));
  for (int64_t slab = 0; slab < preallocated_slabs; ++slab) {
    ensure_host_ckpt_slot_ptr(pool.get(),
                              slab * kGdnHostSlabSlots,
                              /*out_is_pinned=*/nullptr,
                              /*startup_allocation=*/true);
  }

  const void* key = reinterpret_cast<const void*>(ssm_ptrs[0]);
  {
    std::lock_guard<std::mutex> lock(pool_mutex());
    auto& reg = pool_registry();
    auto prev_it = reg.find(key);
    if (prev_it != reg.end()) {
      auto& layer_reg = layer_pool_registry();
      for (auto lit = layer_reg.begin(); lit != layer_reg.end();) {
        if (lit->second.first == prev_it->second) {
          lit = layer_reg.erase(lit);
        } else {
          ++lit;
        }
      }
    }
    reg[key] = pool;
    auto& layer_reg = layer_pool_registry();
    for (size_t layer_i = 0; layer_i < ssm_ptrs.size(); ++layer_i) {
      layer_reg[reinterpret_cast<const void*>(ssm_ptrs[layer_i])] =
          std::make_pair(pool, static_cast<int64_t>(layer_i));
    }
  }

  const int64_t total_bytes =
      pool->qdata.nbytes() + pool->scale.nbytes() + pool->conv_ckpt.nbytes();
  LOG(INFO) << "Initialized MUSA GDN Int8 Checkpoint Pool: layers="
            << pool->num_layers << ", active_slots=" << pool->num_active_slots
            << ", ssm_checkpoint_stride=" << pool->ssm_checkpoint_stride
            << ", hbm_ckpt_slots=" << pool->num_ckpt_slots
            << ", host_l2_ckpt_slots=" << pool->num_host_ckpt_slots << " (lazy "
            << kGdnHostSlabSlots << "-slot pinned slabs)"
            << ", hbm_bytes=" << (total_bytes / (1024.0 * 1024.0)) << " MB";
}

void unregister_gdn_int8_checkpoint_pool(
    const std::vector<::xllm::KVCache>& kv_caches) {
  const void* key = find_pool_key(kv_caches);
  if (key == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(pool_mutex());
  auto& reg = pool_registry();
  auto& layer_reg = layer_pool_registry();
  auto it = reg.find(key);
  if (it != reg.end()) {
    const std::shared_ptr<GdnInt8CheckpointPool> pool = it->second;
    for (auto lit = layer_reg.begin(); lit != layer_reg.end();) {
      if (lit->second.first == pool) {
        lit = layer_reg.erase(lit);
      } else {
        ++lit;
      }
    }
    reg.erase(it);
  }
  for (const auto& kv : kv_caches) {
    const torch::Tensor ssm = kv.get_ssm_cache();
    if (ssm.defined() && ssm.numel() > 0) {
      layer_reg.erase(ssm.data_ptr());
    }
  }
}

int64_t get_gdn_int8_checkpoint_slots(
    const std::vector<::xllm::KVCache>& kv_caches) {
  auto pool = lookup_pool(kv_caches);
  return pool ? pool->num_ckpt_slots : 0;
}

bool is_musa_stream_capturing(musaStream_t stream) {
  musaStreamCaptureStatus status = musaStreamCaptureStatusNone;
  return musaStreamIsCapturing(stream, &status) == musaSuccess &&
         status != musaStreamCaptureStatusNone;
}

void sync_side_stream_to_stream(GdnInt8CheckpointPool* pool,
                                musaStream_t target_stream) {
  std::lock_guard<std::mutex> lock(pool->side_stream_mutex);
  if (pool->side_stream_has_pending && pool->side_done_event != nullptr) {
    CHECK_EQ(musaStreamWaitEvent(target_stream, pool->side_done_event, 0),
             musaSuccess);
    pool->side_stream_has_pending = false;
  }
}

void sync_demote_pack_to_stream(GdnInt8CheckpointPool* pool,
                                musaStream_t target_stream) {
  std::lock_guard<std::mutex> lock(pool->side_stream_mutex);
  if (pool->demote_has_pending_pack &&
      pool->demote_pack_done_event != nullptr) {
    CHECK_EQ(
        musaStreamWaitEvent(target_stream, pool->demote_pack_done_event, 0),
        musaSuccess);
    pool->demote_has_pending_pack = false;
  }
}

void sync_demote_d2h_to_stream(GdnInt8CheckpointPool* pool,
                               musaStream_t target_stream) {
  std::lock_guard<std::mutex> lock(pool->side_stream_mutex);
  if (pool->demote_has_pending_d2h && pool->demote_done_event != nullptr) {
    CHECK_EQ(musaStreamWaitEvent(target_stream, pool->demote_done_event, 0),
             musaSuccess);
    pool->demote_has_pending_d2h = false;
    pool->demote_has_pending_pack = false;
  }
}

void store_gdn_int8_checkpoint(const std::vector<::xllm::KVCache>& kv_caches,
                               int32_t active_slot_id,
                               int32_t ckpt_logical_id) {
  auto pool = lookup_pool(kv_caches);
  CHECK(pool != nullptr) << "GDN Int8 Checkpoint Pool is not initialized";
  CHECK_GT(active_slot_id, 0);
  CHECK_LT(active_slot_id, pool->num_active_slots);
  const int64_t ckpt_slot =
      static_cast<int64_t>(ckpt_logical_id) - pool->num_active_slots;
  CHECK_GE(ckpt_slot, 0);
  CHECK_LT(ckpt_slot, pool->num_ckpt_slots);

  const XLLMOptionalDeviceGuard device_guard(pool->device);
  musaStream_t stream = current_musa_stream(pool->device);
  sync_side_stream_to_stream(pool.get(), stream);
  sync_demote_pack_to_stream(pool.get(), stream);

  const dim3 quant_grid(static_cast<uint32_t>(pool->num_heads),
                        static_cast<uint32_t>(pool->num_layers));
  const uint64_t* ssm_ptrs =
      reinterpret_cast<const uint64_t*>(pool->d_ssm_ptrs.data_ptr<int64_t>());
  int8_t* qdata = pool->qdata.data_ptr<int8_t>();
  __mt_bfloat16* scales =
      reinterpret_cast<__mt_bfloat16*>(pool->scale.data_ptr());

  // Speculative verification uses the other SSM rows as scratch.
  const int64_t ssm_row =
      static_cast<int64_t>(active_slot_id) * pool->ssm_checkpoint_stride;
  if (pool->ssm_dtype == torch::kFloat32) {
    quantize_ssm_to_int8_kernel<float>
        <<<quant_grid, kQuantThreads, 0, stream>>>(ssm_ptrs,
                                                   qdata,
                                                   scales,
                                                   pool->num_ckpt_slots,
                                                   pool->num_heads,
                                                   pool->head_v_dim,
                                                   pool->head_k_dim,
                                                   ssm_row,
                                                   ckpt_slot);
  } else if (pool->ssm_dtype == torch::kBFloat16) {
    quantize_ssm_to_int8_kernel<__mt_bfloat16>
        <<<quant_grid, kQuantThreads, 0, stream>>>(ssm_ptrs,
                                                   qdata,
                                                   scales,
                                                   pool->num_ckpt_slots,
                                                   pool->num_heads,
                                                   pool->head_v_dim,
                                                   pool->head_k_dim,
                                                   ssm_row,
                                                   ckpt_slot);
  } else if (pool->ssm_dtype == torch::kFloat16) {
    quantize_ssm_to_int8_kernel<__half>
        <<<quant_grid, kQuantThreads, 0, stream>>>(ssm_ptrs,
                                                   qdata,
                                                   scales,
                                                   pool->num_ckpt_slots,
                                                   pool->num_heads,
                                                   pool->head_v_dim,
                                                   pool->head_k_dim,
                                                   ssm_row,
                                                   ckpt_slot);
  } else {
    LOG(FATAL) << "Unsupported GDN SSM dtype for Int8 checkpoint: "
               << pool->ssm_dtype;
  }
  check_musa_kernel_launch("quantize_ssm_to_int8_kernel");

  const int64_t conv_blocks_x =
      (pool->conv_elems_per_slot + kConvCopyThreads - 1) / kConvCopyThreads;
  const dim3 conv_grid(static_cast<uint32_t>(conv_blocks_x),
                       static_cast<uint32_t>(pool->num_layers));
  copy_conv_slot_kernel<<<conv_grid, kConvCopyThreads, 0, stream>>>(
      reinterpret_cast<const uint64_t*>(pool->d_conv_ptrs.data_ptr<int64_t>()),
      reinterpret_cast<uint16_t*>(pool->conv_ckpt.data_ptr()),
      pool->num_ckpt_slots,
      pool->conv_elems_per_slot,
      active_slot_id,
      ckpt_slot,
      /*to_ckpt=*/true);
  check_musa_kernel_launch("copy_conv_slot_kernel(store)");
  LOG_FIRST_N(INFO, 3) << "MUSA GDN Int8 Checkpoint store: active_slot="
                       << active_slot_id << " -> ckpt_slot=" << ckpt_slot
                       << " (logical_id=" << ckpt_logical_id << ")";
}

ScopedGdnSinglepassCheckpointPlan::ScopedGdnSinglepassCheckpointPlan(
    std::vector<GdnSinglepassInteriorTarget> targets)
    : targets_(std::move(targets)), prev_(tls_active_singlepass_plan) {
  tls_active_singlepass_plan = this;
}

ScopedGdnSinglepassCheckpointPlan::~ScopedGdnSinglepassCheckpointPlan() {
  tls_active_singlepass_plan = prev_;
}

bool has_active_gdn_singlepass_checkpoints() {
  return tls_active_singlepass_plan != nullptr &&
         !tls_active_singlepass_plan->targets().empty();
}

void record_active_gdn_singlepass_cp2_ownership(int32_t ckpt_logical_id,
                                                bool r0_writes,
                                                bool r1_writes) {
  if (tls_active_singlepass_plan != nullptr) {
    tls_active_singlepass_plan->record_cp2_ownership(
        ckpt_logical_id, r0_writes, r1_writes);
  }
}

std::vector<GdnSinglepassInteriorTarget>
get_active_gdn_singlepass_checkpoints_for_slot(int32_t live_slot_id) {
  std::vector<GdnSinglepassInteriorTarget> out;
  if (tls_active_singlepass_plan == nullptr || live_slot_id <= 0) {
    return out;
  }
  for (const auto& t : tls_active_singlepass_plan->targets()) {
    if (t.live_slot_id == live_slot_id) {
      out.push_back(t);
    }
  }
  std::sort(out.begin(),
            out.end(),
            [](const GdnSinglepassInteriorTarget& a,
               const GdnSinglepassInteriorTarget& b) {
              return a.offset_tokens < b.offset_tokens;
            });
  return out;
}

void wait_gdn_int8_checkpoint_side_stream(
    const torch::Tensor& layer_ssm_cache) {
  if (!layer_ssm_cache.defined()) {
    return;
  }
  std::shared_ptr<GdnInt8CheckpointPool> pool;
  {
    std::lock_guard<std::mutex> lock(pool_mutex());
    auto& layer_reg = layer_pool_registry();
    auto it = layer_reg.find(layer_ssm_cache.data_ptr());
    if (it != layer_reg.end()) {
      pool = it->second.first;
    }
  }
  if (pool == nullptr) {
    return;
  }
  const XLLMOptionalDeviceGuard device_guard(pool->device);
  musaStream_t main_stream = current_musa_stream(pool->device);
  sync_side_stream_to_stream(pool.get(), main_stream);
}

void store_gdn_int8_checkpoint_from_tensors(
    const torch::Tensor& layer_ssm_cache,
    const torch::Tensor& layer_ssm_state,
    const torch::Tensor& layer_conv_state,
    int32_t ckpt_logical_id) {
  CHECK(layer_ssm_cache.defined()) << "layer_ssm_cache must be defined";
  std::shared_ptr<GdnInt8CheckpointPool> pool;
  int64_t layer_idx = -1;
  {
    std::lock_guard<std::mutex> lock(pool_mutex());
    auto& layer_reg = layer_pool_registry();
    auto it = layer_reg.find(layer_ssm_cache.data_ptr());
    if (it != layer_reg.end()) {
      pool = it->second.first;
      layer_idx = it->second.second;
    }
  }
  CHECK(pool != nullptr && layer_idx >= 0)
      << "GDN Int8 Checkpoint layer pool not found for layer_ssm_cache";
  const int64_t ckpt_slot =
      static_cast<int64_t>(ckpt_logical_id) - pool->num_active_slots;
  CHECK_GE(ckpt_slot, 0);
  CHECK_LT(ckpt_slot, pool->num_ckpt_slots);

  const XLLMOptionalDeviceGuard device_guard(pool->device);
  musaStream_t main_stream = current_musa_stream(pool->device);
  musaStream_t stream = main_stream;
  const bool use_side_stream = !is_musa_stream_capturing(main_stream);

  torch::Tensor ssm_contig = layer_ssm_state;
  if (ssm_contig.scalar_type() != pool->ssm_dtype) {
    ssm_contig = ssm_contig.to(pool->ssm_dtype);
  }
  if (!ssm_contig.is_contiguous()) {
    ssm_contig = ssm_contig.contiguous();
  }
  CHECK_EQ(ssm_contig.dim(), 3);
  CHECK_EQ(ssm_contig.size(0), pool->num_heads);
  CHECK_EQ(ssm_contig.size(1), pool->head_v_dim);
  CHECK_EQ(ssm_contig.size(2), pool->head_k_dim);

  torch::Tensor conv = layer_conv_state;
  if (conv.scalar_type() != pool->conv_dtype) {
    conv = conv.to(pool->conv_dtype);
  }
  CHECK_EQ(conv.dim(), 2);
  CHECK_EQ(conv.size(1), pool->conv_channels);
  const int64_t src_rows = conv.size(0);
  const int64_t dst_rows = pool->conv_history_len;
  const int64_t channels = pool->conv_channels;
  CHECK_GT(src_rows, 0);
  CHECK_LE(src_rows, dst_rows);

  int8_t* qdata = pool->qdata.data_ptr<int8_t>();
  __mt_bfloat16* scales =
      reinterpret_cast<__mt_bfloat16*>(pool->scale.data_ptr());
  const bool use_tiled =
      pool->head_v_dim == kTiledStateDim && pool->head_k_dim == kTiledStateDim;

  const bool combine =
      use_tiled && src_rows == 3 && (dst_rows == 3 || dst_rows == 6) &&
      channels % 2 == 0 && conv.stride(1) == 1 && conv.stride(0) % 2 == 0 &&
      !conv.is_neg() && !conv.is_conj() &&
      reinterpret_cast<uintptr_t>(conv.data_ptr()) % alignof(uint32_t) == 0;
  if (!combine && !conv.is_contiguous()) {
    conv = conv.contiguous();
  }

  std::unique_lock<std::mutex> side_lock(pool->side_stream_mutex,
                                         std::defer_lock);
  if (use_side_stream) {
    side_lock.lock();
    if (!pool->side_stream.has_value()) {
      pool->side_stream = c10::musa::getStreamFromPool(
          /*isHighPriority=*/false, pool->device.index());
      CHECK_EQ(musaEventCreateWithFlags(&pool->main_to_side_event,
                                        musaEventDisableTiming),
               musaSuccess);
      CHECK_EQ(musaEventCreateWithFlags(&pool->side_done_event,
                                        musaEventDisableTiming),
               musaSuccess);
    }
    stream = pool->side_stream->stream();
    if (pool->demote_has_pending_pack &&
        pool->demote_pack_done_event != nullptr) {
      CHECK_EQ(musaStreamWaitEvent(stream, pool->demote_pack_done_event, 0),
               musaSuccess);
      pool->demote_has_pending_pack = false;
    }
    CHECK_EQ(musaEventRecord(pool->main_to_side_event, main_stream),
             musaSuccess);
    CHECK_EQ(musaStreamWaitEvent(stream, pool->main_to_side_event, 0),
             musaSuccess);
  } else {
    sync_side_stream_to_stream(pool.get(), main_stream);
    sync_demote_pack_to_stream(pool.get(), main_stream);
  }

  const auto launch_quantize = [&](const auto* src) {
    if (combine) {
      const int64_t quant_blocks =
          pool->num_heads * (kTiledStateDim / kTiledColumns);
      const int64_t pairs = channels / 2;
      const int64_t conv_blocks = (pairs + kQuantThreads - 1) / kQuantThreads;
      const int64_t slot_offset =
          (layer_idx * pool->num_ckpt_slots + ckpt_slot) *
          pool->conv_elems_per_slot;
      uint32_t* dst = reinterpret_cast<uint32_t*>(pool->conv_ckpt.data_ptr()) +
                      slot_offset / 2;
      const dim3 grid(static_cast<uint32_t>(quant_blocks + conv_blocks));
      quantize_ssm_tile_and_store_conv_kernel<<<grid,
                                                kQuantThreads,
                                                0,
                                                stream>>>(
          src,
          qdata,
          scales,
          layer_idx,
          pool->num_ckpt_slots,
          pool->num_heads,
          ckpt_slot,
          reinterpret_cast<const uint32_t*>(conv.data_ptr()),
          dst,
          conv.stride(0) / 2,
          pairs,
          dst_rows);
    } else if (use_tiled) {
      const dim3 grid(static_cast<uint32_t>(pool->num_heads *
                                            (kTiledStateDim / kTiledColumns)));
      quantize_single_layer_ssm_to_int8_tiled_kernel<<<grid,
                                                       kQuantThreads,
                                                       0,
                                                       stream>>>(
          src,
          qdata,
          scales,
          layer_idx,
          pool->num_ckpt_slots,
          pool->num_heads,
          ckpt_slot);
    } else {
      const dim3 grid(static_cast<uint32_t>(pool->num_heads));
      quantize_single_layer_ssm_to_int8_kernel<<<grid,
                                                 kQuantThreads,
                                                 0,
                                                 stream>>>(src,
                                                           qdata,
                                                           scales,
                                                           layer_idx,
                                                           pool->num_ckpt_slots,
                                                           pool->num_heads,
                                                           pool->head_v_dim,
                                                           pool->head_k_dim,
                                                           ckpt_slot);
    }
  };
  if (pool->ssm_dtype == torch::kFloat32) {
    launch_quantize(ssm_contig.data_ptr<float>());
  } else if (pool->ssm_dtype == torch::kBFloat16) {
    launch_quantize(
        reinterpret_cast<const __mt_bfloat16*>(ssm_contig.data_ptr()));
  } else if (pool->ssm_dtype == torch::kFloat16) {
    launch_quantize(reinterpret_cast<const __half*>(ssm_contig.data_ptr()));
  } else {
    LOG(FATAL) << "Unsupported GDN SSM dtype for Int8 checkpoint: "
               << pool->ssm_dtype;
  }
  check_musa_kernel_launch(combine
                               ? "quantize_ssm_tile_and_store_conv_kernel"
                               : "quantize_single_layer_ssm_to_int8_kernel");

  if (!combine) {
    const int64_t conv_blocks_x =
        (pool->conv_elems_per_slot + kConvCopyThreads - 1) / kConvCopyThreads;
    const dim3 conv_grid(static_cast<uint32_t>(conv_blocks_x), 1u);
    copy_single_layer_conv_to_ckpt_kernel<<<conv_grid,
                                            kConvCopyThreads,
                                            0,
                                            stream>>>(
        reinterpret_cast<const uint16_t*>(conv.data_ptr()),
        reinterpret_cast<uint16_t*>(pool->conv_ckpt.data_ptr()),
        layer_idx,
        pool->num_ckpt_slots,
        pool->conv_elems_per_slot,
        src_rows * channels,
        ckpt_slot);
    check_musa_kernel_launch("copy_single_layer_conv_to_ckpt_kernel");
  }

  if (use_side_stream) {
    const c10::Stream side_c10_stream = pool->side_stream->unwrap();
    ssm_contig.record_stream(side_c10_stream);
    conv.record_stream(side_c10_stream);
    CHECK_EQ(musaEventRecord(pool->side_done_event, stream), musaSuccess);
    pool->side_stream_has_pending = true;
    side_lock.unlock();
  }

  if (layer_idx == 0 && tls_active_singlepass_plan != nullptr) {
    tls_active_singlepass_plan->mark_written(ckpt_logical_id);
  }
  LOG_FIRST_N(INFO, 6)
      << "MUSA GDN Single-Pass Interior Checkpoint store: ckpt_slot="
      << ckpt_slot << " (logical_id=" << ckpt_logical_id << ")";
}

torch::Tensor allocate_gdn_int8_checkpoint_packet(
    const std::vector<::xllm::KVCache>& kv_caches) {
  auto pool = lookup_pool(kv_caches);
  CHECK(pool != nullptr) << "GDN Int8 Checkpoint Pool is not initialized";
  const XLLMOptionalDeviceGuard device_guard(pool->device);
  const int64_t q_bytes =
      pool->num_layers * pool->num_heads * pool->head_v_dim * pool->head_k_dim;
  const int64_t s_bytes =
      pool->num_layers * pool->num_heads * pool->head_k_dim * 2;
  const int64_t c_bytes = pool->num_layers * pool->conv_elems_per_slot * 2;
  return torch::empty(
      {q_bytes + s_bytes + c_bytes},
      torch::TensorOptions().dtype(torch::kUInt8).device(pool->device));
}

torch::Tensor pack_gdn_int8_checkpoint_slot(
    const std::vector<::xllm::KVCache>& kv_caches,
    int32_t ckpt_logical_id) {
  auto pool = lookup_pool(kv_caches);
  CHECK(pool != nullptr) << "GDN Int8 Checkpoint Pool is not initialized";
  const int64_t ckpt_slot =
      static_cast<int64_t>(ckpt_logical_id) - pool->num_active_slots;
  CHECK_GE(ckpt_slot, 0);
  CHECK_LT(ckpt_slot, pool->num_ckpt_slots);
  const XLLMOptionalDeviceGuard device_guard(pool->device);
  sync_side_stream_to_stream(pool.get(), current_musa_stream(pool->device));
  torch::Tensor q_part = pool->qdata.select(1, ckpt_slot)
                             .contiguous()
                             .view(torch::kUInt8)
                             .view({-1});
  torch::Tensor s_part = pool->scale.select(1, ckpt_slot)
                             .contiguous()
                             .view(torch::kUInt8)
                             .view({-1});
  torch::Tensor c_part = pool->conv_ckpt.select(1, ckpt_slot)
                             .contiguous()
                             .view(torch::kUInt8)
                             .view({-1});
  return torch::cat({q_part, s_part, c_part}, /*dim=*/0);
}

void unpack_gdn_int8_checkpoint_slot(
    const std::vector<::xllm::KVCache>& kv_caches,
    int32_t ckpt_logical_id,
    const torch::Tensor& packet) {
  auto pool = lookup_pool(kv_caches);
  CHECK(pool != nullptr) << "GDN Int8 Checkpoint Pool is not initialized";
  const int64_t ckpt_slot =
      static_cast<int64_t>(ckpt_logical_id) - pool->num_active_slots;
  CHECK_GE(ckpt_slot, 0);
  CHECK_LT(ckpt_slot, pool->num_ckpt_slots);
  const XLLMOptionalDeviceGuard device_guard(pool->device);
  musaStream_t unpack_stream = current_musa_stream(pool->device);
  sync_side_stream_to_stream(pool.get(), unpack_stream);
  sync_demote_pack_to_stream(pool.get(), unpack_stream);
  const int64_t q_bytes =
      pool->num_layers * pool->num_heads * pool->head_v_dim * pool->head_k_dim;
  const int64_t s_bytes =
      pool->num_layers * pool->num_heads * pool->head_k_dim * 2;
  const int64_t c_bytes = pool->num_layers * pool->conv_elems_per_slot * 2;
  CHECK_EQ(packet.numel(), q_bytes + s_bytes + c_bytes);

  torch::Tensor q_dst = pool->qdata.select(1, ckpt_slot);
  torch::Tensor s_dst = pool->scale.select(1, ckpt_slot);
  torch::Tensor c_dst = pool->conv_ckpt.select(1, ckpt_slot);
  q_dst.copy_(
      packet.narrow(0, 0, q_bytes).view(torch::kInt8).view(q_dst.sizes()));
  s_dst.copy_(packet.narrow(0, q_bytes, s_bytes)
                  .view(pool->scale.scalar_type())
                  .view(s_dst.sizes()));
  c_dst.copy_(packet.narrow(0, q_bytes + s_bytes, c_bytes)
                  .view(pool->conv_dtype)
                  .view(c_dst.sizes()));
}

void demote_gdn_int8_checkpoint_to_host(
    const std::vector<::xllm::KVCache>& kv_caches,
    int32_t src_hbm_logical_id,
    int32_t dst_host_logical_id) {
  auto pool = lookup_pool(kv_caches);
  CHECK(pool != nullptr) << "GDN Int8 Checkpoint Pool is not initialized";
  if (pool->num_host_ckpt_slots <= 0) {
    return;
  }
  const int64_t hbm_slot =
      static_cast<int64_t>(src_hbm_logical_id) - pool->num_active_slots;
  const int64_t host_slot = static_cast<int64_t>(dst_host_logical_id) -
                            (pool->num_active_slots + pool->num_ckpt_slots);
  CHECK_GE(hbm_slot, 0);
  CHECK_LT(hbm_slot, pool->num_ckpt_slots);
  CHECK_GE(host_slot, 0);
  CHECK_LT(host_slot, pool->num_host_ckpt_slots);

  bool is_pinned = false;
  uint8_t* dst_host =
      ensure_host_ckpt_slot_ptr(pool.get(), host_slot, &is_pinned);

  const XLLMOptionalDeviceGuard device_guard(pool->device);
  musaStream_t main_stream = current_musa_stream(pool->device);
  const bool use_async_demote =
      is_pinned && !is_musa_stream_capturing(main_stream);

  musaStream_t exec_stream = main_stream;
  std::unique_lock<std::mutex> side_lock(pool->side_stream_mutex,
                                         std::defer_lock);
  if (use_async_demote) {
    side_lock.lock();
    if (!pool->demote_stream.has_value()) {
      pool->demote_stream = c10::musa::getStreamFromPool(
          /*isHighPriority=*/false, pool->device.index());
      CHECK_EQ(musaEventCreateWithFlags(&pool->main_to_demote_event,
                                        musaEventDisableTiming),
               musaSuccess);
      CHECK_EQ(musaEventCreateWithFlags(&pool->demote_pack_done_event,
                                        musaEventDisableTiming),
               musaSuccess);
      CHECK_EQ(musaEventCreateWithFlags(&pool->demote_done_event,
                                        musaEventDisableTiming),
               musaSuccess);
    }
    exec_stream = pool->demote_stream->stream();
    if (pool->side_stream_has_pending && pool->side_done_event != nullptr) {
      CHECK_EQ(musaStreamWaitEvent(exec_stream, pool->side_done_event, 0),
               musaSuccess);
    }
    CHECK_EQ(musaEventRecord(pool->main_to_demote_event, main_stream),
             musaSuccess);
    CHECK_EQ(musaStreamWaitEvent(exec_stream, pool->main_to_demote_event, 0),
             musaSuccess);
  } else {
    sync_side_stream_to_stream(pool.get(), main_stream);
    sync_demote_d2h_to_stream(pool.get(), main_stream);
  }

  const dim3 pack_grid(64u, static_cast<uint32_t>(pool->num_layers));
  pack_gdn_ckpt_slot_to_staging_kernel<<<pack_grid, 256, 0, exec_stream>>>(
      reinterpret_cast<const uint8_t*>(pool->qdata.data_ptr()),
      reinterpret_cast<const uint8_t*>(pool->scale.data_ptr()),
      reinterpret_cast<const uint8_t*>(pool->conv_ckpt.data_ptr()),
      pool->staging_buf.data_ptr<uint8_t>(),
      pool->num_ckpt_slots,
      hbm_slot,
      pool->q_layer_bytes,
      pool->s_layer_bytes,
      pool->c_layer_bytes,
      pool->q_slot_bytes,
      pool->s_slot_bytes);
  check_musa_kernel_launch("pack_gdn_ckpt_slot_to_staging_kernel");
  if (use_async_demote) {
    CHECK_EQ(musaEventRecord(pool->demote_pack_done_event, exec_stream),
             musaSuccess);
    pool->demote_has_pending_pack = true;
  }

  CHECK_EQ(musaMemcpyAsync(dst_host,
                           pool->staging_buf.data_ptr(),
                           static_cast<size_t>(pool->total_slot_bytes),
                           musaMemcpyDeviceToHost,
                           exec_stream),
           musaSuccess)
      << "Failed D2H demote of GDN Int8 checkpoint to Host L2";
  if (use_async_demote) {
    CHECK_EQ(musaEventRecord(pool->demote_done_event, exec_stream),
             musaSuccess);
    pool->demote_has_pending_d2h = true;
    side_lock.unlock();
  } else if (!is_pinned) {
    musaStreamSynchronize(exec_stream);
  }
  LOG_FIRST_N(INFO, 6)
      << "MUSA GDN Int8 Checkpoint L1->Host L2 demote: hbm_slot=" << hbm_slot
      << " (id=" << src_hbm_logical_id << ") -> host_slot=" << host_slot
      << " (id=" << dst_host_logical_id << ")";
}

void restore_gdn_int8_checkpoint(std::vector<::xllm::KVCache>& kv_caches,
                                 int32_t active_write_id,
                                 int32_t ckpt_logical_id) {
  auto pool = lookup_pool(kv_caches);
  CHECK(pool != nullptr) << "GDN Int8 Checkpoint Pool is not initialized";
  CHECK_GT(active_write_id, 0);
  CHECK_LT(active_write_id, pool->num_active_slots);
  const int64_t ckpt_offset =
      static_cast<int64_t>(ckpt_logical_id) - pool->num_active_slots;
  CHECK_GE(ckpt_offset, 0);
  CHECK_LT(ckpt_offset, pool->num_ckpt_slots + pool->num_host_ckpt_slots);

  const XLLMOptionalDeviceGuard device_guard(pool->device);
  musaStream_t stream = current_musa_stream(pool->device);
  sync_side_stream_to_stream(pool.get(), stream);

  const int8_t* qdata = nullptr;
  const __mt_bfloat16* scales = nullptr;
  uint16_t* conv_src = nullptr;
  int64_t effective_num_slots = pool->num_ckpt_slots;
  int64_t effective_slot = ckpt_offset;

  if (ckpt_offset < pool->num_ckpt_slots) {
    qdata = pool->qdata.data_ptr<int8_t>();
    scales = reinterpret_cast<const __mt_bfloat16*>(pool->scale.data_ptr());
    conv_src = reinterpret_cast<uint16_t*>(pool->conv_ckpt.data_ptr());
  } else {
    // Host L2 restore reuses staging_buf and may read a freshly demoted slot:
    // ensure any in-flight async demote D2H has finished before H2D restore.
    sync_demote_d2h_to_stream(pool.get(), stream);
    const int64_t host_slot = ckpt_offset - pool->num_ckpt_slots;
    bool is_pinned = false;
    const uint8_t* src_host =
        lookup_host_ckpt_slot_ptr(pool.get(), host_slot, &is_pinned);
    uint8_t* stage_ptr = pool->staging_buf.data_ptr<uint8_t>();
    CHECK_EQ(musaMemcpyAsync(stage_ptr,
                             src_host,
                             static_cast<size_t>(pool->total_slot_bytes),
                             musaMemcpyHostToDevice,
                             stream),
             musaSuccess)
        << "Failed H2D restore of GDN Int8 checkpoint from Host L2";
    qdata = reinterpret_cast<const int8_t*>(stage_ptr);
    scales =
        reinterpret_cast<const __mt_bfloat16*>(stage_ptr + pool->q_slot_bytes);
    conv_src = reinterpret_cast<uint16_t*>(stage_ptr + pool->q_slot_bytes +
                                           pool->s_slot_bytes);
    effective_num_slots = 1;
    effective_slot = 0;
    LOG_FIRST_N(INFO, 6)
        << "MUSA GDN Int8 Host L2 Checkpoint restore: host_slot=" << host_slot
        << " (logical_id=" << ckpt_logical_id
        << ") -> active_slot=" << active_write_id;
  }

  const dim3 quant_grid(static_cast<uint32_t>(pool->num_heads),
                        static_cast<uint32_t>(pool->num_layers));
  const uint64_t* ssm_ptrs =
      reinterpret_cast<const uint64_t*>(pool->d_ssm_ptrs.data_ptr<int64_t>());

  const int64_t ssm_row =
      static_cast<int64_t>(active_write_id) * pool->ssm_checkpoint_stride;
  if (pool->ssm_dtype == torch::kFloat32) {
    dequantize_ssm_from_int8_kernel<float>
        <<<quant_grid, kQuantThreads, 0, stream>>>(ssm_ptrs,
                                                   qdata,
                                                   scales,
                                                   effective_num_slots,
                                                   pool->num_heads,
                                                   pool->head_v_dim,
                                                   pool->head_k_dim,
                                                   ssm_row,
                                                   effective_slot);
  } else if (pool->ssm_dtype == torch::kBFloat16) {
    dequantize_ssm_from_int8_kernel<__mt_bfloat16>
        <<<quant_grid, kQuantThreads, 0, stream>>>(ssm_ptrs,
                                                   qdata,
                                                   scales,
                                                   effective_num_slots,
                                                   pool->num_heads,
                                                   pool->head_v_dim,
                                                   pool->head_k_dim,
                                                   ssm_row,
                                                   effective_slot);
  } else if (pool->ssm_dtype == torch::kFloat16) {
    dequantize_ssm_from_int8_kernel<__half>
        <<<quant_grid, kQuantThreads, 0, stream>>>(ssm_ptrs,
                                                   qdata,
                                                   scales,
                                                   effective_num_slots,
                                                   pool->num_heads,
                                                   pool->head_v_dim,
                                                   pool->head_k_dim,
                                                   ssm_row,
                                                   effective_slot);
  } else {
    LOG(FATAL) << "Unsupported GDN SSM dtype for Int8 checkpoint: "
               << pool->ssm_dtype;
  }
  check_musa_kernel_launch("dequantize_ssm_from_int8_kernel");

  const int64_t conv_blocks_x =
      (pool->conv_elems_per_slot + kConvCopyThreads - 1) / kConvCopyThreads;
  const dim3 conv_grid(static_cast<uint32_t>(conv_blocks_x),
                       static_cast<uint32_t>(pool->num_layers));
  copy_conv_slot_kernel<<<conv_grid, kConvCopyThreads, 0, stream>>>(
      reinterpret_cast<const uint64_t*>(pool->d_conv_ptrs.data_ptr<int64_t>()),
      conv_src,
      effective_num_slots,
      pool->conv_elems_per_slot,
      active_write_id,
      effective_slot,
      /*to_ckpt=*/false);
  check_musa_kernel_launch("copy_conv_slot_kernel(restore)");
  if (ckpt_offset < pool->num_ckpt_slots) {
    LOG_FIRST_N(INFO, 3) << "MUSA GDN Int8 Checkpoint restore: ckpt_slot="
                         << ckpt_offset << " (logical_id=" << ckpt_logical_id
                         << ") -> active_slot=" << active_write_id;
  }
}

}  // namespace xllm::kernel::musa
