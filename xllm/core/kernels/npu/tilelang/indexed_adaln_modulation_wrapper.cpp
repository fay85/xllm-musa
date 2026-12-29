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

#include "acl/acl.h"
#include "core/kernels/npu/tilelang/dispatch_registry.h"
#include "core/kernels/npu/tilelang/tilelang_ops_api.h"

#ifndef XLLM_TL_INDEXED_ADALN_MODULATION_REGISTRY_INC
#error "XLLM_TL_INDEXED_ADALN_MODULATION_REGISTRY_INC is not defined"
#endif

namespace xllm::kernel::npu::tilelang {
namespace {

constexpr int64_t kAdalnModulationTerms = 6;
constexpr int64_t kMaxCompileSeqLen = 262144;
constexpr int64_t kMaxCompileModRows = 4096;
constexpr int32_t kOpModeScaleShift = 0;
constexpr int32_t kOpModeGateMul = 1;
constexpr int32_t kOpModeGatedAdd = 2;
constexpr int64_t kGatedAddTerm = 5;

#include XLLM_TL_INDEXED_ADALN_MODULATION_REGISTRY_INC

bool is_nd_format(const torch::Tensor& tensor) {
  const int64_t format = at_npu::native::get_npu_format(tensor);
  return format == 0 || format == 2;
}

bool is_npu_bf16_contiguous_nd(const torch::Tensor& tensor) {
  return tensor.defined() &&
         tensor.device().type() == c10::DeviceType::PrivateUse1 &&
         tensor.scalar_type() == torch::kBFloat16 && tensor.is_contiguous() &&
         is_nd_format(tensor);
}

IndexedAdalnModulationSpecialization build_runtime_specialization(
    int64_t hidden_size,
    int32_t op_mode,
    c10::ScalarType dtype) {
  return make_indexed_adaln_modulation_specialization(
      IndexedAdalnModulationHiddenSize{static_cast<int32_t>(hidden_size)},
      IndexedAdalnModulationOpMode{op_mode},
      IndexedAdalnModulationDType{to_tilelang_dtype(dtype)});
}

bool has_all_mode_specializations(int64_t hidden_size, c10::ScalarType dtype) {
  return find_indexed_adaln_modulation_kernel_entry(
             build_runtime_specialization(
                 hidden_size, kOpModeScaleShift, dtype)) != nullptr &&
         find_indexed_adaln_modulation_kernel_entry(
             build_runtime_specialization(
                 hidden_size, kOpModeGateMul, dtype)) != nullptr &&
         find_indexed_adaln_modulation_kernel_entry(
             build_runtime_specialization(
                 hidden_size, kOpModeGatedAdd, dtype)) != nullptr;
}

uint8_t* to_byte_ptr(const torch::Tensor& tensor) {
  return reinterpret_cast<uint8_t*>(const_cast<void*>(tensor.data_ptr()));
}

void run_indexed_adaln_kernel(const torch::Tensor& x_in,
                              const torch::Tensor& residual_in,
                              const torch::Tensor& table,
                              const torch::Tensor& indices,
                              torch::Tensor& y_out,
                              int32_t op_mode,
                              int64_t term0,
                              int64_t term1) {
  CHECK(can_indexed_adaln_modulation(x_in, table, indices))
      << "TileLang indexed_adaln_modulation: unsupported input contract";
  CHECK(is_npu_bf16_contiguous_nd(residual_in) &&
        residual_in.device() == x_in.device() &&
        residual_in.sizes() == x_in.sizes());
  CHECK(is_npu_bf16_contiguous_nd(y_out) && y_out.device() == x_in.device() &&
        y_out.sizes() == x_in.sizes());
  CHECK_GE(term0, 0);
  CHECK_LT(term0, kAdalnModulationTerms);
  CHECK_GE(term1, 0);
  CHECK_LT(term1, kAdalnModulationTerms);

  const int64_t seq_len = x_in.size(1);
  const int64_t hidden_size = x_in.size(2);
  const IndexedAdalnModulationSpecialization specialization =
      build_runtime_specialization(hidden_size, op_mode, x_in.scalar_type());
  const auto* entry =
      find_indexed_adaln_modulation_kernel_entry(specialization);
  CHECK(entry != nullptr)
      << "TileLang indexed_adaln_modulation: no compiled variant. Available: "
      << available_indexed_adaln_modulation_variant_keys();

  const bool use_indices = indices.defined();
  uint8_t* idx_ptr = use_indices ? to_byte_ptr(indices) : to_byte_ptr(table);
  const int32_t device_id = x_in.device().index();
  aclrtStream stream = c10_npu::getCurrentNPUStream(device_id).stream();
  entry->fn(to_byte_ptr(x_in),
            to_byte_ptr(residual_in),
            to_byte_ptr(table),
            idx_ptr,
            to_byte_ptr(y_out),
            static_cast<int32_t>(seq_len),
            use_indices ? 1 : 0,
            static_cast<int32_t>(term0),
            static_cast<int32_t>(term1),
            stream);
}

}  // namespace

bool can_indexed_adaln_modulation(const torch::Tensor& hidden_states,
                                  const torch::Tensor& table,
                                  const torch::Tensor& indices) {
  if (!is_npu_bf16_contiguous_nd(hidden_states) ||
      !is_npu_bf16_contiguous_nd(table) ||
      hidden_states.device() != table.device()) {
    return false;
  }
  if (hidden_states.dim() != 3 || hidden_states.size(0) != 1) {
    return false;
  }
  const int64_t seq_len = hidden_states.size(1);
  const int64_t hidden_size = hidden_states.size(2);
  if (seq_len <= 0 || seq_len > kMaxCompileSeqLen || hidden_size <= 0) {
    return false;
  }
  if (table.dim() != 3 || table.size(0) <= 0 ||
      table.size(0) > kMaxCompileModRows ||
      table.size(1) != kAdalnModulationTerms || table.size(2) != hidden_size) {
    return false;
  }
  if (indices.defined()) {
    if (indices.device() != hidden_states.device() ||
        indices.scalar_type() != torch::kInt32 || !indices.is_contiguous() ||
        !is_nd_format(indices) || indices.dim() != 1 ||
        indices.size(0) < seq_len || indices.size(0) > kMaxCompileSeqLen) {
      return false;
    }
  }
  return has_all_mode_specializations(hidden_size, hidden_states.scalar_type());
}

void indexed_adaln_scale_shift_inplace(torch::Tensor& hidden_states,
                                       const torch::Tensor& table,
                                       const torch::Tensor& indices,
                                       int64_t shift_term,
                                       int64_t scale_term) {
  run_indexed_adaln_kernel(hidden_states,
                           hidden_states,
                           table,
                           indices,
                           hidden_states,
                           kOpModeScaleShift,
                           shift_term,
                           scale_term);
}

void indexed_adaln_gate_mul_inplace(torch::Tensor& hidden_states,
                                    const torch::Tensor& table,
                                    const torch::Tensor& indices,
                                    int64_t gate_term) {
  run_indexed_adaln_kernel(hidden_states,
                           hidden_states,
                           table,
                           indices,
                           hidden_states,
                           kOpModeGateMul,
                           gate_term,
                           /*term1=*/0);
}

torch::Tensor indexed_adaln_gated_add(const torch::Tensor& residual,
                                      const torch::Tensor& update,
                                      const torch::Tensor& table,
                                      const torch::Tensor& indices) {
  torch::Tensor output = torch::empty_like(residual);
  run_indexed_adaln_kernel(update,
                           residual,
                           table,
                           indices,
                           output,
                           kOpModeGatedAdd,
                           kGatedAddTerm,
                           /*term1=*/0);
  return output;
}

}  // namespace xllm::kernel::npu::tilelang
