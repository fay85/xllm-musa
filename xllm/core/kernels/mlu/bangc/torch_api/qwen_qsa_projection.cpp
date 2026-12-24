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
#include "kernels/mlu/bangc/include/qwen_qsa_projection.h"

#include <glog/logging.h>

#include <cmath>
#include <limits>
#include <utility>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/src/qwen_qsa_projection/launchers.h"
#include "kernels/mlu/bangc/torch_api/common/tensor_view.h"

namespace xllm::kernel::mlu::bangc {
namespace {

struct ProjectionResources {
  int32_t cores = 0;
  int32_t clusters = 0;
  int32_t sram = 0;
  int32_t wram = 0;
  int32_t nram = 0;
};

ProjectionResources projection_resources() {
  int32_t ordinal = 0;
  CHECK_EQ(cnrtGetDevice(&ordinal), cnrtSuccess);
  static thread_local int32_t cached_device = -1;
  static thread_local ProjectionResources cached_resources;
  if (cached_device == ordinal) {
    return cached_resources;
  }
  ProjectionResources resources;
  for (const auto& [attribute, result] :
       {std::pair{cnrtAttrMcorePerCluster, &resources.cores},
        std::pair{cnrtAttrClusterCount, &resources.clusters},
        std::pair{cnrtAttrSramSizePerMcore, &resources.sram},
        std::pair{cnrtAttrWramSizePerMcore, &resources.wram},
        std::pair{cnrtAttrNramSizePerMcore, &resources.nram}}) {
    CHECK_EQ(cnrtDeviceGetAttribute(result, attribute, ordinal), cnrtSuccess);
  }
  cached_resources = resources;
  cached_device = ordinal;
  return resources;
}

bool supports_resources(const ProjectionResources& resources) {
  // Bounds of the generic native templates; physical grid sizes are queried.
  constexpr int32_t kCoreCapacity = 16;
  constexpr int32_t kMaxDim = kQsaProjectionMaxDim;
  constexpr int32_t kGenericRows = 64;
  constexpr int32_t kGenericK = 128;
  constexpr int32_t kShortGenericRows = 16;
  constexpr int32_t kSramBytes =
      (kCoreCapacity * kMaxDim * kGenericK + kShortGenericRows * kGenericK) *
      sizeof(uint16_t);
  constexpr int32_t kWramBytes = kMaxDim * kGenericK * sizeof(uint16_t);
  constexpr int32_t kNramBytes =
      (kGenericRows * kGenericK + 4 * kGenericRows * kMaxDim) *
          sizeof(uint16_t) +
      (2 * kGenericRows * kMaxDim + 2 * kMaxDim + kGenericRows) *
          sizeof(float) +
      kQsaProjectionRopeScratchBytes;
  return resources.cores > 0 && resources.cores <= kCoreCapacity &&
         resources.clusters > 0 && resources.sram >= kSramBytes &&
         resources.wram >= kWramBytes && resources.nram >= kNramBytes;
}

bool is_typed_row_view(const torch::Tensor& tensor,
                       const torch::Device& device,
                       torch::ScalarType dtype) {
  if (!tensor.defined() || tensor.device() != device ||
      tensor.scalar_type() != dtype || tensor.dim() < 1 || tensor.dim() > 4 ||
      tensor.stride(-1) != 1) {
    return false;
  }
  for (int64_t axis = 0; axis < tensor.dim(); ++axis) {
    if (tensor.stride(axis) < 0) {
      return false;
    }
  }
  return true;
}

bool is_bf16_row_view(const torch::Tensor& tensor,
                      const torch::Device& device) {
  return is_typed_row_view(tensor, device, torch::kBFloat16);
}

bool has_representable_source_stride(const torch::Tensor& tensor) {
  // The SDK's strided copy takes a signed 32-bit source pitch in bytes.
  // A single row never advances that pitch; divide before comparing to avoid
  // overflowing when a tensor view has a large element stride.
  return tensor.size(0) <= 1 ||
         tensor.stride(0) <=
             std::numeric_limits<int32_t>::max() / tensor.element_size();
}

View dense_cache_view(const torch::Tensor& tensor) {
  View view = qsa_tensor_view(tensor);
  // [M,H,D] storage is a virtual [one page,H,M,D] cache, without a copy.
  view.stride[0] = tensor.numel();
  view.stride[1] = tensor.stride(1);
  view.stride[2] = tensor.stride(0);
  view.stride[3] = tensor.stride(2);
  return view;
}

bool supports_qsa_projection_common(const QsaProjectionInput& input,
                                    bool allow_w8a8_qkv) {
  if (!input.input.defined() || input.input.dim() != 2 ||
      !input.input.device().is_privateuseone()) {
    return false;
  }
  const torch::Device device = input.input.device();
  const bool qkv_quantized = allow_w8a8_qkv && input.qkv_weight.defined() &&
                             input.qkv_weight.scalar_type() == torch::kInt8;
  for (const auto& tensor : {input.input,
                             input.index_weight,
                             input.cosine,
                             input.sine,
                             input.key_cache,
                             input.value_cache,
                             input.index_cache}) {
    if (!is_bf16_row_view(tensor, device)) {
      return false;
    }
  }
  if (qkv_quantized) {
    if (!is_typed_row_view(input.qkv_weight, device, torch::kInt8)) {
      return false;
    }
  } else if (!is_bf16_row_view(input.qkv_weight, device)) {
    return false;
  }
  if (input.qkv_weight.dim() != 2 || input.index_weight.dim() != 2 ||
      input.cosine.dim() != 2 || input.sine.sizes() != input.cosine.sizes() ||
      input.key_cache.dim() != 4 ||
      input.value_cache.sizes() != input.key_cache.sizes() ||
      input.index_cache.dim() != 4 || input.index_cache.size(1) != 1) {
    return false;
  }
  for (const auto& tensor : {input.q_gamma, input.k_gamma, input.index_gamma}) {
    if (!tensor.defined() || tensor.device() != device ||
        tensor.scalar_type() != torch::kFloat32 || !tensor.is_contiguous()) {
      return false;
    }
  }
  if (qkv_quantized) {
    if (!input.qkv_weight_scale.defined() ||
        input.qkv_weight_scale.device() != device ||
        input.qkv_weight_scale.scalar_type() != torch::kFloat32 ||
        !input.qkv_weight_scale.is_contiguous() ||
        input.qkv_weight_scale.numel() != input.qkv_weight.size(0)) {
      return false;
    }
    if (input.qkv_input_smooth.defined() &&
        (input.qkv_input_smooth.device() != device ||
         input.qkv_input_smooth.scalar_type() != torch::kFloat32 ||
         !input.qkv_input_smooth.is_contiguous() ||
         input.qkv_input_smooth.numel() != input.input.size(1))) {
      return false;
    }
  }
  const int64_t rows = input.input.size(0);
  const int64_t hidden = input.input.size(1);
  const int64_t dim = input.key_cache.size(3);
  const int64_t index_dim = input.index_gamma.numel();
  const int64_t rotary = input.cosine.size(1);
  const int64_t kv_heads = input.key_cache.size(1);
  if (rows > std::numeric_limits<int32_t>::max() || hidden <= 0 ||
      hidden % 128 != 0 || dim <= 0 || dim > 256 || dim % 64 != 0 ||
      index_dim <= 0 || index_dim > 256 || index_dim % 64 != 0 || rotary <= 0 ||
      rotary % 32 != 0 || rotary > dim || rotary > index_dim ||
      input.cosine.size(0) != rows || input.query_heads <= 0 ||
      input.query_heads > 64 || input.index_heads <= 0 ||
      input.index_heads > 64 || kv_heads <= 0 || kv_heads > 64 ||
      input.q_gamma.numel() != dim || input.k_gamma.numel() != dim ||
      input.qkv_weight.size(1) != hidden ||
      input.index_weight.size(1) != hidden ||
      input.qkv_weight.size(0) != 2 * (input.query_heads + kv_heads) * dim ||
      input.index_weight.size(0) != (input.index_heads + 1) * index_dim ||
      input.index_cache.size(0) != input.key_cache.size(0) ||
      input.index_cache.size(2) != input.key_cache.size(2) ||
      input.index_cache.size(3) != index_dim + 2 * rotary ||
      input.key_cache.size(2) <= 0 ||
      input.key_cache.size(2) > std::numeric_limits<int32_t>::max() ||
      !std::isfinite(input.eps) || input.eps <= 0 ||
      static_cast<float>(input.eps) <= 0) {
    return false;
  }
  if (rows > 0 && (!has_representable_source_stride(input.input) ||
                   !has_representable_source_stride(input.qkv_weight) ||
                   !has_representable_source_stride(input.index_weight) ||
                   !has_representable_source_stride(input.cosine) ||
                   !has_representable_source_stride(input.sine))) {
    return false;
  }
  if (input.cache_mode == QsaProjectionCacheMode::PAGED) {
    if (!input.slots.defined() || input.slots.device() != device ||
        input.slots.dim() != 1 || input.slots.numel() != rows ||
        input.slots.stride(0) < 0 ||
        (input.slots.scalar_type() != torch::kInt32 &&
         input.slots.scalar_type() != torch::kInt64) ||
        !has_representable_source_stride(input.slots)) {
      return false;
    }
  } else if (input.cache_mode != QsaProjectionCacheMode::DENSE) {
    return false;
  }
  const torch::DeviceGuard guard(device);
  return supports_resources(projection_resources());
}

}  // namespace

bool supports_qwen_qsa_projection(const QsaProjectionInput& input) {
  return supports_qsa_projection_common(input, /*allow_w8a8_qkv=*/false);
}

namespace {

constexpr int32_t kCpFieldWidth = 256;
constexpr int32_t kCpRecordWidth = 3 * kCpFieldWidth;

// The standalone IndexQ kernel partitions rows across 32 IPUs. Decode must
// match that reduction order, and the CP branch uses the same 8-cluster grid.
bool supports_local_projection(const QsaProjectionInput& input,
                               bool allow_w8a8_qkv = false) {
  if (!supports_qsa_projection_common(input, allow_w8a8_qkv)) {
    return false;
  }
  const int64_t hidden = input.input.size(1);
  const bool qkv_quantized = input.qkv_weight.scalar_type() == torch::kInt8;
  if (qkv_quantized) {
    const int64_t qkv_clusters = (2 * (input.query_heads + 1) + 3) / 4;
    const int64_t idx_clusters = (input.index_heads + 1 + 3) / 4;
    auto fits_w8a8_wram_stride = [](const torch::Tensor& tensor) -> bool {
      return tensor.size(0) <= 1 ||
             tensor.stride(0) <= std::numeric_limits<int32_t>::max() /
                                     (4 * tensor.element_size());
    };
    if (hidden != 2048 || qkv_clusters + idx_clusters > 8 ||
        !fits_w8a8_wram_stride(input.qkv_weight) ||
        !fits_w8a8_wram_stride(input.index_weight)) {
      return false;
    }
  } else if (!((hidden == 2048 && input.query_heads == 8) ||
               (hidden == 2560 && input.query_heads == 3))) {
    return false;
  }
  if (input.index_heads != 4 || input.index_gamma.numel() != 128 ||
      input.cosine.size(1) != 64 || input.key_cache.size(1) != 1 ||
      input.key_cache.size(2) != 16 || input.key_cache.size(3) != 256 ||
      static_cast<float>(input.eps) != 1e-6F) {
    return false;
  }
  const torch::DeviceGuard guard(input.input.device());
  const ProjectionResources device = projection_resources();
  return device.cores == 4 && device.clusters == 8 &&
         device.nram >= 512 * 1024 && device.wram >= 512 * 1024 &&
         device.sram >= 2 * 1024 * 1024;
}

// The single-row reduction and the 96-row TP8 reduction must use the
// standalone index query kernel to preserve the order of selected indices.
bool needs_separate_index_query(const QsaProjectionInput& input) {
  const int64_t rows = input.input.size(0);
  return rows == 1 || (rows == 96 && input.input.size(1) == 2560);
}

QsaProjectionParams projection_params(const QsaProjectionInput& input) {
  const int64_t rows = input.input.size(0);
  const bool dense_cache = input.cache_mode == QsaProjectionCacheMode::DENSE;
  QsaProjectionParams params{};
  params.input = qsa_tensor_view(input.input);
  params.qkv_weight = qsa_tensor_view(input.qkv_weight);
  params.index_weight = qsa_tensor_view(input.index_weight);
  params.cosine = qsa_tensor_view(input.cosine);
  params.sine = qsa_tensor_view(input.sine);
  params.dense_cache = dense_cache;
  params.prepare_index_query = input.prepare_index_query;
  if (!dense_cache) {
    params.key_cache = qsa_tensor_view(input.key_cache);
    params.value_cache = qsa_tensor_view(input.value_cache);
    params.index_cache = qsa_tensor_view(input.index_cache);
    params.slots = qsa_tensor_view(input.slots);
  }
  params.q_gamma = input.q_gamma.data_ptr<float>();
  params.k_gamma = input.k_gamma.data_ptr<float>();
  params.iq_gamma = input.index_gamma.data_ptr<float>();
  params.qkv_quantized = input.qkv_weight.scalar_type() == torch::kInt8;
  params.qkv_weight_scale =
      params.qkv_quantized ? input.qkv_weight_scale.data_ptr<float>() : nullptr;
  params.qkv_input_smooth =
      params.qkv_quantized && input.qkv_input_smooth.defined()
          ? input.qkv_input_smooth.data_ptr<float>()
          : nullptr;
  params.rows = rows;
  params.hidden = input.input.size(1);
  params.cache_pages = dense_cache ? 1 : input.key_cache.size(0);
  params.page_size =
      static_cast<int32_t>(dense_cache ? rows : input.key_cache.size(2));
  if (params.page_size > 0 &&
      (params.page_size & (params.page_size - 1)) == 0) {
    int32_t shift = 0;
    int32_t ps = params.page_size;
    while (ps > 1) {
      ps >>= 1;
      ++shift;
    }
    params.page_shift = shift;
  } else {
    params.page_shift = -1;
  }
  params.q_heads = static_cast<int32_t>(input.query_heads);
  params.kv_heads = static_cast<int32_t>(input.key_cache.size(1));
  params.index_heads = static_cast<int32_t>(input.index_heads);
  params.dim = static_cast<int32_t>(input.key_cache.size(3));
  params.index_dim = static_cast<int32_t>(input.index_gamma.numel());
  params.rotary_dim = static_cast<int32_t>(input.cosine.size(1));
  params.eps = static_cast<float>(input.eps);
  return params;
}

QsaProjectionOutput allocate_queries(const QsaProjectionInput& input,
                                     QsaProjectionParams& params) {
  QsaProjectionOutput output;
  output.query = torch::empty({params.rows, params.q_heads, params.dim},
                              input.input.options());
  output.gate = torch::empty_like(output.query);
  output.index_query =
      torch::empty({params.rows, params.index_heads, params.index_dim},
                   input.input.options());
  params.query = output.query.data_ptr();
  params.gate = output.gate.data_ptr();
  params.index_query = output.index_query.data_ptr();
  return output;
}
}  // namespace

QsaProjectionOutput qwen_qsa_projection(const QsaProjectionInput& input) {
  CHECK(supports_qwen_qsa_projection(input));
  const torch::DeviceGuard guard(input.input.device());
  QsaProjectionParams params = projection_params(input);
  QsaProjectionOutput output = allocate_queries(input, params);
  if (params.dense_cache) {
    output.key = torch::empty({params.rows, params.kv_heads, params.dim},
                              input.input.options());
    output.value = torch::empty_like(output.key);
    output.packed_index =
        torch::empty({params.rows, 1, params.index_dim + 2 * params.rotary_dim},
                     input.input.options());
    params.key_cache = dense_cache_view(output.key);
    params.value_cache = dense_cache_view(output.value);
    params.index_cache = dense_cache_view(output.packed_index);
  }
  if (params.rows == 0) {
    return output;
  }
  const ProjectionResources resources = projection_resources();
  launch_qsa_projection(torch_mlu::getCurMLUStream(),
                        params,
                        resources.cores,
                        resources.clusters,
                        resources.sram,
                        resources.wram,
                        resources.nram);
  return output;
}

bool supports_qwen_qsa_decode_projection(const QsaProjectionInput& input) {
  if (input.cache_mode != QsaProjectionCacheMode::PAGED ||
      input.prepare_index_query ||
      !supports_local_projection(input, /*allow_w8a8_qkv=*/true)) {
    return false;
  }
  if (needs_separate_index_query(input)) {
    return input.index_gamma.dim() == 1 && input.cosine.is_contiguous() &&
           input.sine.is_contiguous();
  }
  // Only these graph sizes have an exact fused reduction.
  const int64_t rows = input.input.size(0);
  return rows == 2 || rows == 4 || rows == 8 || rows == 16 || rows == 32 ||
         rows == 48 || rows == 64 || rows == 96;
}

QsaProjectionOutput qwen_qsa_decode_projection(
    const QsaProjectionInput& input) {
  CHECK(supports_qwen_qsa_decode_projection(input));
  const torch::DeviceGuard guard(input.input.device());
  const bool separate = needs_separate_index_query(input);
  QsaProjectionOutput output;
  if (separate && input.input.size(1) == 2560) {
    output = qwen_qsa_projection(input);
  } else {
    QsaProjectionParams params = projection_params(input);
    output = allocate_queries(input, params);
    CHECK(launch_qsa_decode_projection(torch_mlu::getCurMLUStream(), params));
  }
  if (separate) {
    output.index_query = try_qsa_index_query(output.index_query,
                                             input.index_gamma,
                                             input.cosine,
                                             input.sine,
                                             input.eps);
    CHECK(output.index_query.defined());
  }
  return output;
}

bool supports_qwen_qsa_cp_projection(const QsaProjectionInput& input) {
  if (input.cache_mode != QsaProjectionCacheMode::DENSE ||
      !supports_local_projection(input)) {
    return false;
  }
  const int64_t rows = input.input.size(0);
  const int64_t capacity = input.key_cache.size(0) * input.key_cache.size(2);
  constexpr int32_t kFieldBytes = kCpFieldWidth * sizeof(uint16_t);
  return (rows == 1024 || rows == 2048 || rows == 4096 || rows == 8192) &&
         input.slots.defined() &&
         input.slots.device() == input.input.device() &&
         input.slots.dim() == 1 && input.slots.numel() == 2 * rows &&
         input.slots.scalar_type() == torch::kInt32 &&
         input.slots.is_contiguous() && input.key_cache.is_contiguous() &&
         input.value_cache.is_contiguous() &&
         input.index_cache.is_contiguous() && capacity > 0 &&
         capacity <= std::numeric_limits<int32_t>::max() / kFieldBytes;
}

torch::Tensor qwen_qsa_cp_cache_projection(const QsaProjectionInput& input) {
  CHECK(supports_qwen_qsa_cp_projection(input));
  const torch::DeviceGuard guard(input.input.device());
  QsaProjectionParams params = projection_params(input);
  torch::Tensor packed =
      torch::empty({params.rows, kCpRecordWidth}, input.input.options());
  // Each virtual dense view keeps the full 768-element row stride. The
  // returned allocation owns all three fields until AllGather completes.
  auto field = [&](int64_t column) {
    return dense_cache_view(
        packed.narrow(1, column, kCpFieldWidth).unsqueeze(1));
  };
  params.key_cache = field(0);
  params.value_cache = field(kCpFieldWidth);
  params.index_cache = field(2 * kCpFieldWidth);
  launch_qsa_cp_projection(
      torch_mlu::getCurMLUStream(), params, QsaCpHeads::CACHE);
  return packed;
}

QsaProjectionOutput qwen_qsa_cp_local_projection(
    const QsaProjectionInput& input) {
  CHECK(supports_qwen_qsa_cp_projection(input));
  const torch::DeviceGuard guard(input.input.device());
  QsaProjectionParams params = projection_params(input);
  QsaProjectionOutput output = allocate_queries(input, params);
  launch_qsa_cp_projection(
      torch_mlu::getCurMLUStream(), params, QsaCpHeads::LOCAL);
  return output;
}

void qwen_qsa_cp_restore_cache(const torch::Tensor& gathered,
                               const torch::Tensor& restore,
                               const QsaProjectionInput& input) {
  CHECK(supports_qwen_qsa_cp_projection(input));
  const torch::DeviceGuard guard(input.input.device());
  const int64_t rows = input.slots.numel();
  CHECK(gathered.defined() && gathered.device() == input.input.device() &&
        gathered.scalar_type() == torch::kBFloat16 &&
        gathered.is_contiguous() && gathered.numel() == rows * kCpRecordWidth);
  const int64_t* permutation = nullptr;
  if (restore.defined() && restore.numel() != 0) {
    CHECK(restore.device() == input.input.device() && restore.is_contiguous() &&
          restore.scalar_type() == torch::kInt64 && restore.dim() == 1 &&
          restore.numel() == rows);
    permutation = restore.data_ptr<int64_t>();
  } else {
    CHECK_EQ(rows, 2048);
  }
  const int64_t capacity = input.key_cache.size(0) * input.key_cache.size(2);
  launch_qsa_cp_restore(torch_mlu::getCurMLUStream(),
                        gathered.data_ptr(),
                        permutation,
                        input.slots.data_ptr<int32_t>(),
                        input.key_cache.data_ptr(),
                        input.value_cache.data_ptr(),
                        input.index_cache.data_ptr(),
                        static_cast<int32_t>(rows),
                        static_cast<int32_t>(capacity));
}

torch::Tensor try_qsa_index_query(const torch::Tensor& query,
                                  const torch::Tensor& scale,
                                  const torch::Tensor& cos,
                                  const torch::Tensor& sin,
                                  double eps) {
  if (!query.defined() || !std::isfinite(eps) ||
      static_cast<float>(eps) <= 0.0f) {
    return {};
  }
  const auto is_contiguous_typed = [](const torch::Tensor& x,
                                      const torch::Device& device,
                                      torch::ScalarType type) {
    return x.defined() && x.device() == device && x.scalar_type() == type &&
           x.is_contiguous();
  };
  const torch::Device device = query.device();
  if (!device.is_privateuseone() || query.scalar_type() != torch::kBFloat16 ||
      query.dim() != 3 || query.size(1) != 4 || query.size(2) != 128 ||
      query.stride(0) < 512 || query.stride(1) != 128 || query.stride(2) != 1 ||
      !is_contiguous_typed(scale, device, torch::kFloat32) ||
      scale.sizes() != torch::IntArrayRef({128}) ||
      !is_contiguous_typed(cos, device, torch::kBFloat16) ||
      !is_contiguous_typed(sin, device, torch::kBFloat16) ||
      cos.sizes() != torch::IntArrayRef({query.size(0), 64}) ||
      cos.sizes() != sin.sizes()) {
    return {};
  }
  const torch::DeviceGuard guard(device);
  torch::Tensor out = torch::empty(query.sizes(), query.options());
  launch_qsa_index_query(torch_mlu::getCurMLUStream(),
                         query.size(0),
                         query.stride(0),
                         query.data_ptr(),
                         scale.data_ptr<float>(),
                         cos.data_ptr(),
                         sin.data_ptr(),
                         static_cast<float>(eps),
                         out.data_ptr());
  return out;
}

}  // namespace xllm::kernel::mlu::bangc
