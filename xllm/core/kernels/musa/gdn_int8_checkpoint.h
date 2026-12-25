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

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <utility>

namespace xllm::kernel::musa {

// Caller-provided device tensor handles and geometry for the MUSA GDN INT8
// checkpoint compute kernels. Owned by the storage layer; this compute layer
// holds no global registry or scheduler state.
struct GdnInt8CheckpointLayout {
  torch::Device device = torch::kCPU;
  int64_t num_layers = 0;
  int64_t num_active_slots = 0;
  // Single-row SSM contract only (ssm_checkpoint_stride == 1); MTP multi-row
  // layouts are rejected at buffer construction time.
  int64_t ssm_checkpoint_stride = 1;
  int64_t num_ckpt_slots = 0;
  int64_t num_heads = 0;
  int64_t head_v_dim = 0;
  int64_t head_k_dim = 0;
  int64_t conv_elems_per_slot = 0;
  torch::ScalarType ssm_dtype = torch::kBFloat16;
  torch::Tensor qdata;
  torch::Tensor scale;
  torch::Tensor conv_ckpt;
  torch::Tensor d_ssm_ptrs;
  torch::Tensor d_conv_ptrs;
};

// Validated, immutable view over checkpoint device buffers. Construction
// validates geometry, single-row SSM contract, explicit indexed MUSA device
// (`kPrivateUse1`), dtype, contiguity, shapes, and pointer-table lengths once
// so launch hot paths only check slot bounds.
class GdnInt8CheckpointBuffers final {
 public:
  static std::optional<GdnInt8CheckpointBuffers> create(
      GdnInt8CheckpointLayout layout);

  const torch::Device& device() const { return layout_.device; }
  int64_t num_layers() const { return layout_.num_layers; }
  int64_t num_active_slots() const { return layout_.num_active_slots; }
  int64_t ssm_checkpoint_stride() const {
    return layout_.ssm_checkpoint_stride;
  }
  int64_t num_ckpt_slots() const { return layout_.num_ckpt_slots; }
  int64_t num_heads() const { return layout_.num_heads; }
  int64_t head_v_dim() const { return layout_.head_v_dim; }
  int64_t head_k_dim() const { return layout_.head_k_dim; }
  int64_t conv_elems_per_slot() const { return layout_.conv_elems_per_slot; }
  torch::ScalarType ssm_dtype() const { return layout_.ssm_dtype; }
  const torch::Tensor& qdata() const { return layout_.qdata; }
  const torch::Tensor& scale() const { return layout_.scale; }
  const torch::Tensor& conv_ckpt() const { return layout_.conv_ckpt; }
  const torch::Tensor& d_ssm_ptrs() const { return layout_.d_ssm_ptrs; }
  const torch::Tensor& d_conv_ptrs() const { return layout_.d_conv_ptrs; }

 private:
  explicit GdnInt8CheckpointBuffers(GdnInt8CheckpointLayout layout)
      : layout_(std::move(layout)) {}

  GdnInt8CheckpointLayout layout_;
};

// Quantizes physical live slot `active_slot` (SSM per-K int8 in [-127, 127] +
// bf16 scale) and copies its bf16 conv slot into physical archive slot
// `ckpt_slot` on the current MUSA stream. Non-finite SSM elements (NaN/±Inf)
// are excluded from the per-K scale reduction and encoded with the reserved
// sentinel -128 so they do not pollute finite siblings in the same K column.
void launch_gdn_int8_checkpoint_store(const GdnInt8CheckpointBuffers& buffers,
                                      int32_t active_slot,
                                      int32_t ckpt_slot);

// Dequantizes physical archive slot `ckpt_slot` (clamping finite products to
// the target SSM dtype range so rounding scale up cannot produce Inf, and
// restoring reserved sentinel -128 elements as quiet NaN) and copies its bf16
// conv slot into physical live slot `active_slot` on the current MUSA stream.
void launch_gdn_int8_checkpoint_restore(const GdnInt8CheckpointBuffers& buffers,
                                        int32_t active_slot,
                                        int32_t ckpt_slot);

}  // namespace xllm::kernel::musa
