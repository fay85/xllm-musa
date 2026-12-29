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

#include <c10/core/DeviceType.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/torch_npu.h>

#include <cstdint>
#include <utility>

#include "acl/acl.h"
#include "core/kernels/npu/tilelang/dispatch_registry.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"

#ifndef XLLM_TL_FUSED_QK_ROPE_TRANSPOSE_REGISTRY_INC
#error "XLLM_TL_FUSED_QK_ROPE_TRANSPOSE_REGISTRY_INC is not defined"
#endif

namespace xllm::kernel::npu::tilelang {
namespace {

constexpr int64_t kSupportedHeadDim = 128;
constexpr int64_t kSupportedRopeDim = 96;
constexpr int64_t kMaxCompileSeqLen = 131072;
constexpr int64_t kMaxCompileQkElems = 1073741824;
constexpr int64_t kBf16DmaAlignElems = 16;

#include XLLM_TL_FUSED_QK_ROPE_TRANSPOSE_REGISTRY_INC

bool is_nd_bf16(const torch::Tensor& tensor) {
  if (!tensor.defined() ||
      tensor.device().type() != c10::DeviceType::PrivateUse1 ||
      tensor.scalar_type() != torch::kBFloat16) {
    return false;
  }
  const int64_t format = at_npu::native::get_npu_format(tensor);
  return format == 0 || format == 2;
}

bool has_valid_rope_cos_sin(const torch::Tensor& cos,
                            const torch::Tensor& sin,
                            int64_t seq_len,
                            const torch::Device& device) {
  if (!is_nd_bf16(cos) || !is_nd_bf16(sin) || cos.device() != device ||
      sin.device() != device || !cos.is_contiguous() || !sin.is_contiguous() ||
      cos.sizes() != sin.sizes()) {
    return false;
  }
  const bool valid_2d = cos.dim() == 2 && cos.size(0) == seq_len &&
                        cos.size(1) == kSupportedRopeDim;
  const bool valid_4d = cos.dim() == 4 && cos.size(0) == 1 &&
                        cos.size(1) == seq_len && cos.size(2) == 1 &&
                        cos.size(3) == kSupportedRopeDim;
  return valid_2d || valid_4d;
}

FusedQkRopeTransposeSpecialization build_runtime_specialization(
    int64_t head_dim,
    int64_t rope_dim,
    int64_t num_heads,
    c10::ScalarType dtype) {
  return make_fused_qk_rope_transpose_specialization(
      FusedQkRopeTransposeHeadDim{static_cast<int32_t>(head_dim)},
      FusedQkRopeTransposeRopeDim{static_cast<int32_t>(rope_dim)},
      FusedQkRopeTransposeNumHeads{static_cast<int32_t>(num_heads)},
      FusedQkRopeTransposeDType{to_tilelang_dtype(dtype)});
}

uint8_t* to_byte_ptr(const torch::Tensor& tensor) {
  return reinterpret_cast<uint8_t*>(const_cast<void*>(tensor.data_ptr()));
}

}  // namespace

bool can_fused_qk_rope_transpose(const torch::Tensor& query,
                                 const torch::Tensor& key,
                                 const torch::Tensor& cos,
                                 const torch::Tensor& sin) {
  if (!is_nd_bf16(query) || !is_nd_bf16(key) ||
      query.device() != key.device() || query.dim() != 4 || key.dim() != 4 ||
      query.sizes() != key.sizes() || query.size(0) != 1) {
    return false;
  }
  const int64_t seq_len = query.size(1);
  const int64_t num_heads = query.size(2);
  const int64_t head_dim = query.size(3);
  if (seq_len <= 0 || seq_len > kMaxCompileSeqLen || num_heads <= 0 ||
      head_dim != kSupportedHeadDim) {
    return false;
  }
  const int64_t row_elems = num_heads * head_dim;
  const int64_t in_s_stride = query.stride(1);
  if (query.stride(3) != 1 || query.stride(2) != head_dim ||
      key.stride(3) != 1 || key.stride(2) != head_dim ||
      in_s_stride != key.stride(1) || in_s_stride < row_elems ||
      (in_s_stride % kBf16DmaAlignElems) != 0 ||
      (seq_len - 1) * in_s_stride + row_elems > kMaxCompileQkElems) {
    return false;
  }
  if (!has_valid_rope_cos_sin(cos, sin, seq_len, query.device())) {
    return false;
  }
  const FusedQkRopeTransposeSpecialization specialization =
      build_runtime_specialization(
          head_dim, kSupportedRopeDim, num_heads, query.scalar_type());
  return find_fused_qk_rope_transpose_kernel_entry(specialization) != nullptr;
}

std::pair<torch::Tensor, torch::Tensor> fused_qk_rope_transpose(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& cos,
    const torch::Tensor& sin) {
  CHECK(can_fused_qk_rope_transpose(query, key, cos, sin))
      << "TileLang fused_qk_rope_transpose: unsupported input contract";

  const int64_t seq_len = query.size(1);
  const int64_t num_heads = query.size(2);
  const int64_t head_dim = query.size(3);
  const int64_t in_s_stride = query.stride(1);
  const FusedQkRopeTransposeSpecialization specialization =
      build_runtime_specialization(
          head_dim, kSupportedRopeDim, num_heads, query.scalar_type());
  const auto* entry = find_fused_qk_rope_transpose_kernel_entry(specialization);
  CHECK(entry != nullptr)
      << "TileLang fused_qk_rope_transpose: no compiled variant. Available: "
      << available_fused_qk_rope_transpose_variant_keys();

  torch::Tensor query_out =
      torch::empty({1, num_heads, seq_len, head_dim}, query.options());
  torch::Tensor key_out =
      torch::empty({1, num_heads, seq_len, head_dim}, key.options());
  const int32_t device_id = query.device().index();
  aclrtStream stream = c10_npu::getCurrentNPUStream(device_id).stream();
  entry->fn(to_byte_ptr(query),
            to_byte_ptr(key),
            to_byte_ptr(cos),
            to_byte_ptr(sin),
            to_byte_ptr(query_out),
            to_byte_ptr(key_out),
            static_cast<int32_t>(seq_len),
            static_cast<int32_t>(in_s_stride),
            stream);
  return {std::move(query_out), std::move(key_out)};
}

}  // namespace xllm::kernel::npu::tilelang
