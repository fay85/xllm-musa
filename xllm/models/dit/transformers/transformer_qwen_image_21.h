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
#pragma once

#include <glog/logging.h>
#include <torch/torch.h>
#if defined(USE_MUSA)
#include <ATen/SDPBackend.h>
#include <ATen/ops/_fused_sdp_choice.h>
#include <ATen/ops/_scaled_dot_product_attention_flash_musa.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <ATen/ops/swish_glu.h>
#include <torch_musa/csrc/core/MUSAEvent.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include "core/kernels/musa/dit_adaln_fused.h"
#include "core/kernels/musa/dit_rope.h"
#include "models/dit/transformers/qwen_image_21_fp8.h"
#endif
#if defined(USE_NPU)
#include <torch_npu/csrc/aten/CustomFunctions.h>

#include "core/kernels/npu/npu_ops_api.h"
#endif
#if defined(USE_NPU) || defined(USE_MUSA)
#include "core/framework/parallel_state/parallel_state.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/dit_cache/dit_cache_config.h"
#include "core/framework/dit_model_loader.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/state_dict/utils.h"
#include "core/layers/common/ada_layer_norm.h"
#include "core/layers/common/add_matmul.h"
#include "core/layers/common/linear.h"

namespace xllm::qwen_image_21 {

// Joint sequence layout and rotary positions.

using ImageShape = std::array<int64_t, 3>;

struct SequenceLayout {
  torch::Tensor source_indices;  // expanded joint position -> original VLM slot
  torch::Tensor image_positions;
  torch::Tensor image_ids;
  torch::Tensor target_mask;
  torch::Tensor allowed_attention;  // [1,1,L,L], true means allowed
  torch::Tensor rope_cos;           // [L,head_dim/2], interleaved pairs
  torch::Tensor rope_sin;
  int64_t target_tokens = 0;
  int64_t prefix_tokens = 0;
  int64_t prompt_tokens = 0;
  bool has_padding = false;
  int64_t attention_query_offset = 0;
  torch::Tensor rope_cos_interleaved;  // FP32 [1,L,1,head_dim]
  torch::Tensor rope_sin_interleaved;
  bool t2i_exact_split = false;
  torch::Tensor full_rope_cos;
  torch::Tensor full_rope_sin;
};

// Each adjacent even/odd pair shares one frequency. Prepare full-width caches
// once per layout, not once per layer or diffusion step.
inline void prepare_interleaved_rope_cache(SequenceLayout& layout) {
  layout.rope_cos_interleaved =
      layout.rope_cos.repeat_interleave(/*repeats=*/2, /*dim=*/-1)
          .unsqueeze(0)
          .unsqueeze(2);
  layout.rope_sin_interleaved =
      layout.rope_sin.repeat_interleave(/*repeats=*/2, /*dim=*/-1)
          .unsqueeze(0)
          .unsqueeze(2);
}

// Layout is constructed once per positive/negative branch, outside the layers.
// Both masks cover only the VLM sequence; target slots are appended here.
inline SequenceLayout prepare_sequence_layout(
    const torch::Tensor& image_pad_mask,
    const torch::Tensor& prompt_mask,
    const std::vector<ImageShape>& image_shapes,
    const std::vector<int64_t>& axes_dims,
    const torch::Device& device,
    bool causal_block = true) {
  CHECK_EQ(image_pad_mask.dim(), 2);
  CHECK_EQ(image_pad_mask.size(0), 1)
      << "QwenImage21 initially supports batch=1";
  CHECK(image_pad_mask.scalar_type() == torch::kBool);
  CHECK(!image_shapes.empty());
  CHECK_EQ(axes_dims.size(), 3);
  const int64_t prompt_tokens = image_pad_mask.size(1);
  CHECK_GT(prompt_tokens, 0);
  auto slots = image_pad_mask.to(torch::kCPU).contiguous();
  auto valid = prompt_mask.defined() ? prompt_mask.to(torch::kCPU).contiguous()
                                     : torch::ones_like(slots);
  CHECK(valid.sizes() == slots.sizes());
  CHECK((valid.eq(0) | valid.eq(1)).all().item<bool>());
  valid = valid.to(torch::kBool);
  // The upstream encoder strips left padding and right-pads the final embeds.
  CHECK(valid[0][0].item<bool>())
      << "Expected right-padded nonempty VLM sequence";
  bool seen_padding = false;
  const bool* slot_data = slots.data_ptr<bool>();
  const bool* valid_data = valid.data_ptr<bool>();
  std::vector<int64_t> source, positions, ids, frame, rows, cols;
  std::vector<uint8_t> key_valid;
  int64_t image_tokens = 0;
  for (const auto& shape : image_shapes) {
    CHECK_EQ(shape[0], 1);
    CHECK_GT(shape[1], 0);
    CHECK_GT(shape[2], 0);
    CHECK_EQ(shape[1] % 2, 0);
    CHECK_EQ(shape[2] % 2, 0);
    image_tokens += shape[1] * shape[2];
  }
  const int64_t target_tokens = image_shapes.back()[1] * image_shapes.back()[2];
  const int64_t condition_tokens = image_tokens - target_tokens;
  CHECK_EQ(slots.sum().item<int64_t>() * 4, condition_tokens)
      << "VLM image slots and VAE image shapes disagree";
  const int64_t joint_tokens =
      prompt_tokens + 3 * (condition_tokens / 4) + target_tokens;
  source.reserve(joint_tokens);
  positions.reserve(image_tokens);
  ids.reserve(joint_tokens);
  key_valid.reserve(joint_tokens);
  frame.reserve(joint_tokens);
  rows.reserve(joint_tokens);
  cols.reserve(joint_tokens);
  // Keep image blocks separate using their declared lengths, even when their
  // slot runs are adjacent and have no intervening text tokens.
  int64_t block = 0;
  int64_t within_block = 0;
  int64_t position = 0;
  const int64_t slots_count = prompt_tokens + target_tokens / 4;
  for (int64_t slot = 0; slot < slots_count; ++slot) {
    const bool is_target = slot >= prompt_tokens;
    const bool is_image = is_target || slot_data[slot];
    const bool is_valid = is_target || valid_data[slot];
    if (!is_target) {
      CHECK(!seen_padding || !is_valid) << "Expected right padding";
      seen_padding = seen_padding || !is_valid;
      CHECK(!is_image || is_valid) << "Image slots must be valid VLM tokens";
    }
    if (!is_image) {
      CHECK_EQ(within_block, 0) << "Text token splits a condition-image block";
      source.emplace_back(slot);
      ids.emplace_back(-1);
      key_valid.emplace_back(is_valid);
      frame.emplace_back(position);
      rows.emplace_back(position);
      cols.emplace_back(position);
      ++position;
      continue;
    }
    CHECK_LT(block, static_cast<int64_t>(image_shapes.size()));
    const int64_t height = image_shapes[block][1];
    const int64_t width = image_shapes[block][2];
    for (int64_t repeat = 0; repeat < 4; ++repeat) {
      positions.emplace_back(static_cast<int64_t>(ids.size()));
      source.emplace_back(slot);
      ids.emplace_back(block);
      key_valid.emplace_back(1);
      frame.emplace_back(position);
      rows.emplace_back(within_block / width - (height - height / 2));
      cols.emplace_back(within_block % width - (width - width / 2));
      ++within_block;
    }
    if (within_block == height * width) {
      position += std::max(height, width);
      within_block = 0;
      ++block;
    }
  }
  CHECK_EQ(block, static_cast<int64_t>(image_shapes.size()));
  CHECK_EQ(within_block, 0);
  CHECK_EQ(static_cast<int64_t>(source.size()), joint_tokens);
  // Reference tables cover [0,8192) and [-1024,0); reject out-of-range
  // coordinates instead of inadvertently indexing the negative-position tail.
  for (int64_t coordinate : frame) {
    CHECK_GE(coordinate, 0);
    CHECK_LT(coordinate, 8192);
  }
  for (const auto* coordinates : {&rows, &cols}) {
    for (int64_t coordinate : *coordinates) {
      CHECK_GE(coordinate, -1024);
      CHECK_LT(coordinate, 8192);
    }
  }
  auto cpu_long =
      torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU);
  auto image_ids = torch::tensor(ids, cpu_long).to(device);
  auto indices = torch::arange(joint_tokens, cpu_long).to(device);
#if defined(USE_MUSA)
  // Exact 2-call FlashAttention split for T2I: causal prefix + unmasked target.
  // target_tokens % 32 == 0 guarantees padding_ == 0 for every valid sp_size | 32.
  const bool t2i_exact_split =
      device.type() == torch::kPrivateUse1 && causal_block && !seen_padding &&
      condition_tokens == 0 && (target_tokens % 32 == 0);
#else
  const bool t2i_exact_split = false;
#endif
  torch::Tensor allowed;
  if (!t2i_exact_split) {
    auto same_image = image_ids.unsqueeze(1).eq(image_ids.unsqueeze(0)) &
                      image_ids.unsqueeze(1).ge(0);
    allowed =
        causal_block
            ? (indices.unsqueeze(1).ge(indices.unsqueeze(0)) | same_image)
            : torch::ones({joint_tokens, joint_tokens},
                          image_ids.options().dtype(torch::kBool));
    auto key_mask =
        torch::tensor(key_valid, torch::TensorOptions().dtype(torch::kUInt8))
            .to(device, torch::kBool);
    allowed = (allowed & key_mask.unsqueeze(0)).unsqueeze(0).unsqueeze(0).contiguous();
  }
  std::vector<torch::Tensor> cos_parts, sin_parts;
  cos_parts.reserve(3);
  sin_parts.reserve(3);
  const std::array<const std::vector<int64_t>*, 3> coordinates{
      &frame, &rows, &cols};
  const auto dev_f32 =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  for (int64_t axis = 0; axis < 3; ++axis) {
    CHECK_GT(axes_dims[axis], 0);
    CHECK_EQ(axes_dims[axis] % 2, 0);
    auto exponent =
        torch::arange(0, axes_dims[axis], 2, dev_f32) / axes_dims[axis];
    auto frequency = 1.0 / torch::pow(10000.0, exponent);
    auto angle = torch::tensor(*coordinates[axis], cpu_long)
                     .to(device, torch::kFloat32)
                     .unsqueeze(1) *
                 frequency;
    cos_parts.emplace_back(torch::cos(angle));
    sin_parts.emplace_back(torch::sin(angle));
  }
  SequenceLayout layout{torch::tensor(source, cpu_long).to(device),
                        torch::tensor(positions, cpu_long).to(device),
                        image_ids,
                        indices.ge(joint_tokens - target_tokens),
                        allowed,
                        torch::cat(cos_parts, -1),
                        torch::cat(sin_parts, -1),
                        target_tokens,
                        joint_tokens - target_tokens,
                        prompt_tokens,
                        seen_padding};
  layout.t2i_exact_split = t2i_exact_split;
  prepare_interleaved_rope_cache(layout);
  return layout;
}

inline torch::Tensor apply_rotary(const torch::Tensor& input,
                                  const SequenceLayout& layout) {
  CHECK_EQ(input.dim(), 4);  // [B,S,H,D]
  CHECK_EQ(input.size(1), layout.rope_cos.size(0));
  CHECK_EQ(input.size(3), layout.rope_cos.size(1) * 2);
#if defined(USE_NPU)
  CHECK(layout.rope_cos_interleaved.defined());
  CHECK(layout.rope_sin_interleaved.defined());
  // Match the reference's FP32 complex rotation and adjacent-element pairs.
  return at_npu::native::custom_ops::npu_rotary_mul(
             input.to(torch::kFloat32),
             layout.rope_cos_interleaved,
             layout.rope_sin_interleaved,
             /*rotary_mode=*/"interleave")
      .to(input.scalar_type());
#else
  auto pairs =
      input.to(torch::kFloat32)
          .reshape({input.size(0), input.size(1), input.size(2), -1, 2});
  auto even = pairs.select(-1, 0);
  auto odd = pairs.select(-1, 1);
  auto cosine = layout.rope_cos.unsqueeze(1);
  auto sine = layout.rope_sin.unsqueeze(1);
  return torch::stack({even * cosine - odd * sine, even * sine + odd * cosine},
                      -1)
      .flatten(-2)
      .to(input.scalar_type());
#endif
}

// Exact prefix K/V for the current request. A decode graph can reuse the
// storage after prefill has replaced it with the next request's values.
inline void write_prefix_buffer(torch::Tensor& buffer,
                                const torch::Tensor& values) {
  if (!buffer.defined()) {
    buffer = values.clone(torch::MemoryFormat::Contiguous);
    return;
  }
  CHECK(buffer.sizes() == values.sizes());
  buffer.copy_(values);
}

struct PrefixLayerKV {
  // Owned, contiguous [B,H,prefix,D]. Never views into full-sequence storage.
  torch::Tensor key;
  torch::Tensor value;
};

// One cache per CFG branch. Each request binds its own prompt and condition
// latents and publishes new K/V after its first step.
class PrefixKVCache final {
 public:
  explicit PrefixKVCache(int64_t num_layers) {
    CHECK_GT(num_layers, 0);
    layers_.resize(static_cast<size_t>(num_layers));
  }
  PrefixKVCache(const PrefixKVCache&) = delete;
  PrefixKVCache& operator=(const PrefixKVCache&) = delete;
  PrefixKVCache(PrefixKVCache&&) = default;
  PrefixKVCache& operator=(PrefixKVCache&&) = default;

  bool ready() const { return ready_; }
  int64_t num_layers() const { return static_cast<int64_t>(layers_.size()); }
  PrefixLayerKV& layer(int64_t index) { return layers_.at(index); }
  const PrefixLayerKV& layer(int64_t index) const { return layers_.at(index); }
  const SequenceLayout& decode_layout() const { return decode_layout_; }
  const SequenceLayout& sp_decode_layout() const {
    CHECK(sp_bound_) << "SP decode layout not bound";
    return sp_decode_layout_;
  }
  bool sp_bound() const { return sp_bound_; }

  void reset_request() {
    source_identity_ = torch::Tensor{};
    prompt_identity_ = torch::Tensor{};
    ready_ = false;
    sp_bound_ = false;
  }

  template <typename SpLayoutT>
  void bind_sp(const SpLayoutT& sp_layout) {
    if (sp_bound_) {
      return;
    }
    const auto& src = sp_layout.local(/*decode=*/true);
    sp_decode_layout_.target_tokens = src.target_tokens;
    sp_decode_layout_.prompt_tokens = src.prompt_tokens;
    sp_decode_layout_.prefix_tokens = 0;
    sp_decode_layout_.attention_query_offset = src.attention_query_offset;
    sp_decode_layout_.has_padding = src.has_padding;
    sp_decode_layout_.t2i_exact_split = false;
    write_prefix_buffer(sp_decode_layout_.target_mask, src.target_mask);
    write_prefix_buffer(sp_decode_layout_.rope_cos, src.rope_cos);
    write_prefix_buffer(sp_decode_layout_.rope_sin, src.rope_sin);
    write_prefix_buffer(sp_decode_layout_.rope_cos_interleaved,
                        src.rope_cos_interleaved);
    write_prefix_buffer(sp_decode_layout_.rope_sin_interleaved,
                        src.rope_sin_interleaved);
    if (src.full_rope_cos.defined()) {
      write_prefix_buffer(sp_decode_layout_.full_rope_cos, src.full_rope_cos);
    } else {
      sp_decode_layout_.full_rope_cos = torch::Tensor{};
    }
    if (src.full_rope_sin.defined()) {
      write_prefix_buffer(sp_decode_layout_.full_rope_sin, src.full_rope_sin);
    } else {
      sp_decode_layout_.full_rope_sin = torch::Tensor{};
    }
    const auto& mask = sp_layout.attention_mask(/*decode=*/true);
    if (mask.defined()) {
      write_prefix_buffer(sp_decode_layout_.allowed_attention, mask);
    } else {
      sp_decode_layout_.allowed_attention = torch::Tensor{};
    }
    sp_bound_ = true;
  }

  // Bind once to the stable branch inputs. Reject accidental reuse with a
  // different branch/layout rather than serving from stale K/V.
  void bind(const SequenceLayout& layout, const torch::Tensor& prompt) {
    if (source_identity_.defined()) {
      CHECK(source_identity_.is_same(layout.source_indices))
          << "Prefix cache layout changed";
      CHECK(prompt_identity_.is_same(prompt))
          << "Prefix cache prompt/CFG branch changed";
      return;
    }
    CHECK_GT(layout.prefix_tokens, 0);
    CHECK_GT(layout.target_tokens, 0);
    source_identity_ = layout.source_indices;
    prompt_identity_ = prompt;
    decode_layout_.target_tokens = layout.target_tokens;
    decode_layout_.prompt_tokens = layout.prompt_tokens;
    // No prefix rows are recomputed. All query rows are target-image tokens.
    decode_layout_.prefix_tokens = 0;
    decode_layout_.attention_query_offset = layout.prefix_tokens;
    decode_layout_.has_padding = layout.has_padding;
    write_prefix_buffer(decode_layout_.target_mask,
                        layout.target_mask.slice(0, layout.prefix_tokens));
    write_prefix_buffer(decode_layout_.rope_cos,
                        layout.rope_cos.slice(0, layout.prefix_tokens));
    write_prefix_buffer(decode_layout_.rope_sin,
                        layout.rope_sin.slice(0, layout.prefix_tokens));
    write_prefix_buffer(
        decode_layout_.rope_cos_interleaved,
        layout.rope_cos_interleaved.slice(1, layout.prefix_tokens));
    write_prefix_buffer(
        decode_layout_.rope_sin_interleaved,
        layout.rope_sin_interleaved.slice(1, layout.prefix_tokens));
    // Target queries may attend to all valid prefix and target keys.
    if (layout.has_padding) {
      write_prefix_buffer(
          decode_layout_.allowed_attention,
          layout.allowed_attention.slice(2, layout.prefix_tokens));
    }
  }

  void mark_ready(int64_t prefix_tokens) {
    CHECK(!ready_);
    for (const auto& layer : layers_) {
      CHECK(layer.key.defined() && layer.value.defined());
      CHECK_EQ(layer.key.dim(), 4);
      CHECK_GE(layer.key.size(2), prefix_tokens);
      CHECK(layer.key.sizes() == layer.value.sizes());
    }
    ready_ = true;  // Publish only after all layers have completed prefill.
  }

  int64_t bytes() const {
    int64_t total = 0;
    for (const auto& layer : layers_) {
      if (layer.key.defined()) {
        total += layer.key.numel() * layer.key.element_size();
        total += layer.value.numel() * layer.value.element_size();
      }
    }
    return total;
  }

 private:
  std::vector<PrefixLayerKV> layers_;
  SequenceLayout decode_layout_;
  SequenceLayout sp_decode_layout_;
  torch::Tensor source_identity_;
  torch::Tensor prompt_identity_;
  bool ready_ = false;
  bool sp_bound_ = false;
};

// Sequence partitioning and Ulysses transport.

// QwenImage21 uses equal Q/K/V head counts. Ulysses redistributes whole heads,
// so any positive divisor is valid; this is not a fixed SP degree whitelist.
// Validate before allocating model weights or entering request collectives.
inline void validate_ulysses_head_partition(int64_t num_heads,
                                            int64_t sp_size) {
  CHECK_GT(num_heads, 0) << "Ulysses num_heads must be positive";
  CHECK_GT(sp_size, 0) << "Ulysses sp_size must be positive";
  CHECK_EQ(num_heads % sp_size, 0)
      << "Ulysses requires num_heads divisible by sp_size: num_heads="
      << num_heads << ", sp_size=" << sp_size;
}

// Per-request/per-CFG-branch geometry. Original prefix is replicated, only the
// target tail is padded/sharded. Coordinate tensors are never locally rebased.
class SpSequenceLayout final {
 public:
  SpSequenceLayout(const SequenceLayout& full, int32_t rank, int32_t size)
      : rank_(rank),
        size_(size),
        target_tokens_(full.target_tokens),
        prefix_tokens_(full.prefix_tokens),
        source_identity_(full.source_indices) {
    CHECK_GT(size, 1);
    CHECK_GE(rank, 0);
    CHECK_LT(rank, size);
    CHECK_GT(target_tokens_, 0);
    shard_tokens_ = (target_tokens_ + size - 1) / size;
    padding_ = shard_tokens_ * size - target_tokens_;
    local_decode_.target_tokens = shard_tokens_;
    local_decode_.prompt_tokens = full.prompt_tokens;
    local_decode_.target_mask =
        torch::ones({shard_tokens_}, full.target_mask.options());
    local_decode_.rope_cos =
        shard(full.rope_cos.slice(0, prefix_tokens_), 0, 1.0);
    local_decode_.rope_sin =
        shard(full.rope_sin.slice(0, prefix_tokens_), 0, 0.0);
    {
      auto fcos = full.rope_cos.slice(0, prefix_tokens_);
      auto fsin = full.rope_sin.slice(0, prefix_tokens_);
      if (padding_ != 0) {
        auto ps = fcos.sizes().vec();
        ps[0] = padding_;
        fcos = torch::cat({fcos, torch::full(ps, 1.0, fcos.options())}, 0);
        fsin = torch::cat({fsin, torch::full(ps, 0.0, fsin.options())}, 0);
      }
      local_decode_.full_rope_cos = fcos.contiguous();
      local_decode_.full_rope_sin = fsin.contiguous();
    }
    local_decode_.has_padding = full.has_padding || padding_ != 0;
    local_decode_.attention_query_offset = prefix_tokens_;
    prepare_interleaved_rope_cache(local_decode_);
    local_prefill_ = local_decode_;
    local_prefill_.prefix_tokens = prefix_tokens_;
    local_prefill_.attention_query_offset = 0;
    local_prefill_.target_mask =
        torch::cat({full.target_mask.slice(0, 0, prefix_tokens_),
                    local_decode_.target_mask});
    local_prefill_.rope_cos = torch::cat(
        {full.rope_cos.slice(0, 0, prefix_tokens_), local_decode_.rope_cos});
    local_prefill_.rope_sin = torch::cat(
        {full.rope_sin.slice(0, 0, prefix_tokens_), local_decode_.rope_sin});
    prepare_interleaved_rope_cache(local_prefill_);
    local_prefill_.t2i_exact_split = full.t2i_exact_split && padding_ == 0;
    const int64_t total = prefix_tokens_ + target_tokens_;
    if (local_prefill_.t2i_exact_split) {
      // Exact 2-call T2I split needs no [L, L] mask for prefill or decode.
    } else {
      CHECK(full.allowed_attention.defined());
      if (padding_ == 0) {
        prefill_mask_ = full.allowed_attention;
      } else {
        prefill_mask_ = torch::zeros({1, 1, total + padding_, total + padding_},
                                     full.allowed_attention.options());
        prefill_mask_.slice(2, 0, total)
            .slice(3, 0, total)
            .copy_(full.allowed_attention);
        // Dummy target queries attend valid real keys; dummy keys are ALWAYS
        // masked. Avoid all-masked softmax rows and discard padded outputs later.
        prefill_mask_.slice(2, total)
            .slice(3, 0, total)
            .copy_(full.allowed_attention.slice(
                2, prefix_tokens_, prefix_tokens_ + 1));
      }
      if (full.has_padding || padding_ != 0) {
        decode_mask_ = prefill_mask_.slice(2, prefix_tokens_).contiguous();
      }
    }
  }

  torch::Tensor shard(const torch::Tensor& target,
                      int64_t axis,
                      double pad_value = 0.0) const {
    CHECK_EQ(target.size(axis), target_tokens_);
    auto padded = target;
    if (padding_ != 0) {
      auto shape = target.sizes().vec();
      shape[axis] = padding_;
      padded = torch::cat(
          {target, torch::full(shape, pad_value, target.options())}, axis);
    }
    return padded.narrow(axis, rank_ * shard_tokens_, shard_tokens_)
        .contiguous();
  }
  torch::Tensor split_joint(const torch::Tensor& joint) const {
    CHECK_EQ(joint.size(1), prefix_tokens_ + target_tokens_);
    return torch::cat({joint.slice(1, 0, prefix_tokens_),
                       shard(joint.slice(1, prefix_tokens_), 1)},
                      1);
  }
  void validate(const SequenceLayout& full) const {
    CHECK(source_identity_.is_same(full.source_indices))
        << "SP branch/layout changed";
  }
  const SequenceLayout& local(bool decode) const {
    return decode ? local_decode_ : local_prefill_;
  }
  const torch::Tensor& attention_mask(bool decode) const {
    return decode ? decode_mask_ : prefill_mask_;
  }
  int32_t rank() const { return rank_; }
  int32_t size() const { return size_; }
  int64_t target_tokens() const { return target_tokens_; }
  int64_t prefix_tokens() const { return prefix_tokens_; }
  int64_t shard_tokens() const { return shard_tokens_; }
  int64_t padding() const { return padding_; }

 private:
  int32_t rank_;
  int32_t size_;
  int64_t target_tokens_;
  int64_t prefix_tokens_;
  int64_t shard_tokens_;
  int64_t padding_;
  torch::Tensor source_identity_;
  SequenceLayout local_prefill_;
  SequenceLayout local_decode_;
  torch::Tensor prefill_mask_;
  torch::Tensor decode_mask_;
};

class UlyssesContext final {
 public:
#if defined(USE_NPU) || defined(USE_MUSA)
  UlyssesContext(const SequenceLayout& full, ProcessGroup* group)
      : layout_(full, group->rank(), group->world_size()), group_(group) {}
#else
  UlyssesContext(const SequenceLayout& full, int32_t rank, int32_t size)
      : layout_(full, rank, size) {}
#endif
  const SpSequenceLayout& layout() const { return layout_; }
#if defined(USE_NPU) || defined(USE_MUSA)
  ProcessGroup* group() const { return group_; }
  void all_to_all_single(torch::Tensor& output,
                         const torch::Tensor& input) const {
    group_->all_to_all_single(
        output, input, /*output_split_sizes=*/{}, /*input_split_sizes=*/{},
        /*async_op=*/false);
  }
#endif

  // BNSD local-sequence/full-head -> BNSD global-sequence/local-head.
  torch::Tensor to_head_shard(const torch::Tensor& input) const {
#if defined(USE_NPU) || defined(USE_MUSA)
    return parallel_state::all_to_all_4D(input.transpose(1, 2).contiguous(),
                                         /*scatter_idx=*/2,
                                         /*gather_idx=*/1,
                                         /*async_ops=*/false,
                                         group_)()
        .transpose(1, 2);
#else
    LOG(FATAL) << "Ulysses communication requires an NPU or MUSA build";
    return {};
#endif
  }
  torch::Tensor to_sequence_shard(const torch::Tensor& input) const {
#if defined(USE_NPU) || defined(USE_MUSA)
    return parallel_state::all_to_all_4D(input.transpose(1, 2).contiguous(),
                                         /*scatter_idx=*/1,
                                         /*gather_idx=*/2,
                                         /*async_ops=*/false,
                                         group_)()
        .transpose(1, 2);
#else
    LOG(FATAL) << "Ulysses communication requires an NPU or MUSA build";
    return {};
#endif
  }
  torch::Tensor gather_prefix_heads(const torch::Tensor& input) const {
#if defined(USE_NPU) || defined(USE_MUSA)
    return parallel_state::gather(input.contiguous(), group_, /*dim=*/1);
#else
    LOG(FATAL) << "Ulysses communication requires an NPU or MUSA build";
    return {};
#endif
  }
  torch::Tensor gather_target(const torch::Tensor& input) const {
#if defined(USE_NPU) || defined(USE_MUSA)
    return parallel_state::gather(input.contiguous(), group_, /*dim=*/1)
        .slice(1, 0, layout_.target_tokens())
        .contiguous();
#else
    LOG(FATAL) << "Ulysses communication requires an NPU or MUSA build";
    return {};
#endif
  }

 private:
  SpSequenceLayout layout_;
#if defined(USE_NPU) || defined(USE_MUSA)
  ProcessGroup* group_;  // Non-owning; communicator outlives the request.
#endif
};

// Approximate request-local TaylorSeer; behavior unchanged.

inline void validate_taylorseer_options(const TaylorSeerOptions& options) {
  CHECK_GE(options.warmup_steps, 0);
  CHECK_GT(options.skip_interval_steps, 0)
      << "TaylorSeer interval must be positive";
  CHECK_GE(options.n_derivatives, 0);
  CHECK_LE(options.n_derivatives, 4)
      << "QwenImage21 TaylorSeer supports order 0..4";
}

// Approximate block-stack OUTPUT cache, before norm_out/proj_out. One object
// per request AND CFG branch AND SP rank. Fixed step-index scheduling requires
// no rank-local similarity decision and therefore cannot diverge within SP.
// With prefix KV enabled, first-step prefill is deliberately not recorded:
// its [prefix,target] output must never be used as target-only history.
inline std::string resolve_res_env_spec(const char* raw_env,
                                         int64_t target_tokens) {
  if (raw_env == nullptr || raw_env[0] == '\0') {
    return {};
  }
  std::string spec(raw_env);
  if (spec.find(':') == std::string::npos) {
    return spec;
  }
  // Format: "1024:valA;2048:valB" (key matches side=sqrt(target_tokens)*16 or target_tokens)
  const int64_t approx_side =
      (target_tokens == 1024)
          ? 512
          : ((target_tokens == 4096) ? 1024
                                     : ((target_tokens == 16384) ? 2048 : 0));
  const std::string k_side = approx_side > 0 ? std::to_string(approx_side) : "";
  const std::string k_tok = std::to_string(target_tokens);
  std::string fallback;
  size_t pos = 0;
  while (pos < spec.size()) {
    size_t semi = spec.find(';', pos);
    std::string part =
        (semi == std::string::npos) ? spec.substr(pos) : spec.substr(pos, semi - pos);
    pos = (semi == std::string::npos) ? spec.size() : semi + 1;
    size_t colon = part.find(':');
    if (colon == std::string::npos) {
      continue;
    }
    std::string key = part.substr(0, colon);
    std::string val = part.substr(colon + 1);
    if ((!k_side.empty() && key == k_side) || key == k_tok) {
      return val;
    }
    if (key == "*" || key == "default") {
      fallback = val;
    }
  }
  return fallback;
}

class RequestTaylorSeer final {
 public:
  enum class StepTier { kFull, kRefresh, kHit };

  RequestTaylorSeer(TaylorSeerOptions options,
                    int64_t total_steps,
                    std::vector<double> step_sigmas = {},
                    int64_t target_tokens = 0)
      : options_(options),
        total_steps_(total_steps),
        step_sigmas_(std::move(step_sigmas)) {
    validate_taylorseer_options(options_);
    CHECK_GT(total_steps_, 0);
    // Optional Wave 3B env overrides (supports per-resolution "1024:...;2048:...")
    if (const auto ord = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_ORDER"), target_tokens);
        !ord.empty()) {
      options_.n_derivatives = std::max<int64_t>(0, std::min<int64_t>(2, std::stoll(ord)));
    }
    if (const auto wu = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_WARMUP"), target_tokens);
        !wu.empty()) {
      options_.warmup_steps = std::max<int64_t>(1, std::stoll(wu));
    }
    if (const auto iv = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_INTERVAL"), target_tokens);
        !iv.empty()) {
      options_.skip_interval_steps = std::max<int64_t>(1, std::stoll(iv));
    }
    if (const auto sp = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_SPACE"), target_tokens);
        !sp.empty()) {
      use_sigma_space_ = (sp == "sigma") &&
                         (static_cast<int64_t>(step_sigmas_.size()) >= total_steps_);
    } else {
      // Default to sigma-space when sigmas are available and non-uniform anchors
      // or sigma mode are active; keep step-space backward compatible if no sigmas.
      use_sigma_space_ =
          static_cast<int64_t>(step_sigmas_.size()) >= total_steps_;
    }
    if (const auto c1s = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_C1_SCALE"), target_tokens);
        !c1s.empty()) {
      c1_scale_ = std::stod(c1s);
    }
    if (const auto c2s = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_C2_SCALE"), target_tokens);
        !c2s.empty()) {
      c2_scale_ = std::stod(c2s);
    }
    if (const auto mr = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_MAX_RATIO"), target_tokens);
        !mr.empty()) {
      max_ratio_ = std::max(0.0, std::stod(mr));
    }
    if (const auto anc = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_ANCHORS"), target_tokens);
        !anc.empty()) {
      anchor_mask_.assign(static_cast<size_t>(total_steps_ + 1), false);
      anchor_mask_[1] = true;  // Step 0 (1-indexed 1) prefix prefill always full.
      size_t p = 0;
      int64_t parsed = 0;
      while (p < anc.size()) {
        size_t comma = anc.find(',', p);
        std::string tok = (comma == std::string::npos) ? anc.substr(p)
                                                       : anc.substr(p, comma - p);
        p = (comma == std::string::npos) ? anc.size() : comma + 1;
        if (tok.empty()) continue;
        int64_t idx0 = std::stoll(tok);
        if (idx0 >= 0 && idx0 < total_steps_) {
          anchor_mask_[static_cast<size_t>(idx0 + 1)] = true;
          ++parsed;
        }
      }
      has_custom_anchors_ = (parsed > 0);
    }
    if (const auto ref_s = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_REFRESH_STEPS"), target_tokens);
        !ref_s.empty()) {
      refresh_mask_.assign(static_cast<size_t>(total_steps_ + 1), false);
      size_t p = 0;
      int64_t parsed = 0;
      while (p < ref_s.size()) {
        size_t comma = ref_s.find(',', p);
        std::string tok = (comma == std::string::npos) ? ref_s.substr(p)
                                                       : ref_s.substr(p, comma - p);
        p = (comma == std::string::npos) ? ref_s.size() : comma + 1;
        if (tok.empty()) continue;
        int64_t idx0 = std::stoll(tok);
        if (idx0 >= 1 && idx0 < total_steps_) {
          refresh_mask_[static_cast<size_t>(idx0 + 1)] = true;
          ++parsed;
        }
      }
      has_refresh_ = (parsed > 0);
    }
    if (const auto rng = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_REFRESH_RANGE"), target_tokens);
        !rng.empty()) {
      size_t comma = rng.find(',');
      if (comma != std::string::npos) {
        mid_k_early_ = std::max<int64_t>(0, std::stoll(rng.substr(0, comma)));
        mid_k_late_ = std::max<int64_t>(mid_k_early_, std::stoll(rng.substr(comma + 1)));
      }
    }
    if (const auto mo = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_MID_ORDER"), target_tokens);
        !mo.empty()) {
      mid_order_ = std::max<int64_t>(0, std::min<int64_t>(2, std::stoll(mo)));
    }
    if (const auto mc1 = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_MID_C1_SCALE"), target_tokens);
        !mc1.empty()) {
      mid_c1_scale_ = std::stod(mc1);
    }
    if (const auto mmr = resolve_res_env_spec(
            std::getenv("QWEN_IMAGE21_TS_MID_MAX_RATIO"), target_tokens);
        !mmr.empty()) {
      mid_max_ratio_ = std::max(0.0, std::stod(mmr));
    } else {
      mid_max_ratio_ = max_ratio_;
    }
    derivatives_.reserve(static_cast<size_t>(options_.n_derivatives) + 1);
  }
  RequestTaylorSeer(const RequestTaylorSeer&) = delete;
  RequestTaylorSeer& operator=(const RequestTaylorSeer&) = delete;
  RequestTaylorSeer(RequestTaylorSeer&&) = default;
  RequestTaylorSeer& operator=(RequestTaylorSeer&&) = default;

  void bind(const torch::Tensor& source_indices, const torch::Tensor& prompt) {
    if (!source_identity_.defined()) {
      source_identity_ = source_indices;
      prompt_identity_ = prompt;
    } else {
      CHECK(source_identity_.is_same(source_indices))
          << "TaylorSeer layout changed";
      CHECK(prompt_identity_.is_same(prompt))
          << "TaylorSeer CFG branch changed";
    }
  }

  double step_coord(int64_t step_1idx) const {
    if (use_sigma_space_) {
      return step_sigmas_[static_cast<size_t>(step_1idx - 1)];
    }
    return static_cast<double>(step_1idx);
  }

  // Deterministic preview of full/refresh/hit schedule + Newton coefficients
  // [total_steps, 2] for zero-H2D HitGraph and RefreshGraph execution.
  std::pair<torch::Tensor, torch::Tensor> build_coeffs_tables(
      const torch::Device& device,
      bool prefix_prefill_step1) const {
    std::vector<float> hit_buf(static_cast<size_t>(total_steps_) * 2, 0.0f);
    std::vector<float> mid_buf(static_cast<size_t>(total_steps_) * 2, 0.0f);
    const int64_t first_elig = prefix_prefill_step1 ? 2 : 1;
    const int64_t anchor =
        std::max<int64_t>(options_.warmup_steps, first_elig);
    bool have0 = false, have1 = false, have2 = false;
    double u_last = 0.0, u_prev = 0.0;
    bool m_have0 = false, m_have1 = false, m_have2 = false;
    double mu_last = 0.0, mu_prev = 0.0;
    for (int64_t s = 1; s <= total_steps_; ++s) {
      const bool is_pref = prefix_prefill_step1 && (s == 1);
      bool full = false;
      if (is_pref || !have0) {
        full = true;
      } else if (has_custom_anchors_) {
        full = anchor_mask_[static_cast<size_t>(s)];
      } else {
        full = (s <= anchor) || (s == total_steps_) ||
               (options_.skip_interval_steps == 1) ||
               ((s - anchor) % options_.skip_interval_steps == 0);
      }
      const bool refresh =
          !full && has_refresh_ && m_have0 && refresh_mask_[static_cast<size_t>(s)];
      const double u = step_coord(s);
      if (full) {
        if (!is_pref) {
          if (!have0) {
            have0 = true;
            u_last = u;
          } else if (!have1) {
            have1 = (options_.n_derivatives >= 1);
            u_prev = u_last;
            u_last = u;
          } else {
            have2 = (options_.n_derivatives >= 2);
            u_prev = u_last;
            u_last = u;
          }
          if (has_refresh_) {
            if (!m_have0) {
              m_have0 = true;
              mu_last = u;
            } else if (!m_have1) {
              m_have1 = (mid_order_ >= 1);
              mu_prev = mu_last;
              mu_last = u;
            } else {
              m_have2 = (mid_order_ >= 2);
              mu_prev = mu_last;
              mu_last = u;
            }
          }
        }
      } else if (refresh) {
        double mdt = u - mu_last;
        if (m_have1 && mid_max_ratio_ > 0.0) {
          const double mdu_prev = mu_last - mu_prev;
          if (mdu_prev != 0.0) {
            const double mlim = mid_max_ratio_ * std::abs(mdu_prev);
            if (std::abs(mdt) > mlim) {
              mdt = std::copysign(mlim, mdt);
            }
          }
        }
        const float mc1 =
            (m_have1 && mid_order_ >= 1) ? static_cast<float>(mdt * mid_c1_scale_) : 0.0f;
        const float mc2 =
            (m_have2 && mid_order_ >= 2)
                ? static_cast<float>(mdt * (u - mu_prev) * c2_scale_)
                : 0.0f;
        mid_buf[static_cast<size_t>(s - 1) * 2 + 0] = mc1;
        mid_buf[static_cast<size_t>(s - 1) * 2 + 1] = mc2;
        if (!have0) {
          have0 = true;
          u_last = u;
        } else if (!have1) {
          have1 = (options_.n_derivatives >= 1);
          u_prev = u_last;
          u_last = u;
        } else {
          have2 = (options_.n_derivatives >= 2);
          u_prev = u_last;
          u_last = u;
        }
      } else {
        double dt = u - u_last;
        if (have1 && max_ratio_ > 0.0) {
          const double du_prev = u_last - u_prev;
          if (du_prev != 0.0) {
            const double limit = max_ratio_ * std::abs(du_prev);
            if (std::abs(dt) > limit) {
              dt = std::copysign(limit, dt);
            }
          }
        }
        const float c1 = have1 ? static_cast<float>(dt * c1_scale_) : 0.0f;
        const float c2 =
            (have2 && options_.n_derivatives >= 2)
                ? static_cast<float>(dt * (u - u_prev) * c2_scale_)
                : 0.0f;
        hit_buf[static_cast<size_t>(s - 1) * 2 + 0] = c1;
        hit_buf[static_cast<size_t>(s - 1) * 2 + 1] = c2;
      }
    }
    auto hit_t = torch::from_blob(hit_buf.data(), {total_steps_, 2}, torch::kFloat32)
                     .clone()
                     .to(device);
    auto mid_t = torch::from_blob(mid_buf.data(), {total_steps_, 2}, torch::kFloat32)
                     .clone()
                     .to(device);
    return {std::move(hit_t), std::move(mid_t)};
  }

  torch::Tensor build_hit_coeffs_table(const torch::Device& device,
                                       bool prefix_prefill_step1) const {
    return build_coeffs_tables(device, prefix_prefill_step1).first;
  }

  StepTier begin_step_tier(int64_t step, bool prefix_prefill) {
    CHECK(!awaiting_record_) << "Previous full/refresh step was not recorded";
    CHECK(!awaiting_mid_record_) << "Previous full mid-delta was not recorded";
    CHECK_EQ(step, current_step_ + 1)
        << "TaylorSeer needs consecutive actual denoise step ids";
    CHECK_LE(step, total_steps_);
    current_step_ = step;
    prefix_prefill_ = prefix_prefill;
    if (prefix_prefill) {
      CHECK_EQ(step, 1) << "Prefix prefill can only be the first denoise step";
      first_eligible_step_ = 2;
    }
    const int64_t anchor =
        std::max<int64_t>(options_.warmup_steps, first_eligible_step_);
    bool full = false;
    if (prefix_prefill || !has_d0_) {
      full = true;
    } else if (has_custom_anchors_) {
      full = anchor_mask_[static_cast<size_t>(step)];
    } else {
      full = step <= anchor || step == total_steps_ ||
             options_.skip_interval_steps == 1 ||
             (step - anchor) % options_.skip_interval_steps == 0;
    }
    if (full) {
      ++full_steps_;
      awaiting_record_ = true;
      awaiting_mid_record_ = has_refresh_ && !prefix_prefill;
      return StepTier::kFull;
    }
    if (has_refresh_ && mid_has_d0_ && refresh_mask_[static_cast<size_t>(step)]) {
      ++refresh_steps_;
      awaiting_record_ = true;
      awaiting_mid_record_ = false;
      return StepTier::kRefresh;
    }
    ++hit_steps_;
    return StepTier::kHit;
  }

  // A false result means execute ALL blocks; caller must then call record() or record_into_fixed().
  bool begin_step(int64_t step, bool prefix_prefill) {
    CHECK(!awaiting_record_) << "Previous full step was not recorded";
    CHECK_EQ(step, current_step_ + 1)
        << "TaylorSeer needs consecutive actual denoise step ids";
    CHECK_LE(step, total_steps_);
    current_step_ = step;
    prefix_prefill_ = prefix_prefill;
    if (prefix_prefill) {
      CHECK_EQ(step, 1) << "Prefix prefill can only be the first denoise step";
      first_eligible_step_ = 2;
    }
    const int64_t anchor =
        std::max<int64_t>(options_.warmup_steps, first_eligible_step_);
    bool full = false;
    if (prefix_prefill || !has_d0_) {
      full = true;
    } else if (has_custom_anchors_) {
      full = anchor_mask_[static_cast<size_t>(step)];
    } else {
      full = step <= anchor || step == total_steps_ ||
             options_.skip_interval_steps == 1 ||
             (step - anchor) % options_.skip_interval_steps == 0;
    }
    if (full) {
      ++full_steps_;
      awaiting_record_ = true;
    } else {
      ++hit_steps_;
    }
    return !full;
  }

  void record(const torch::Tensor& output) {
    CHECK(awaiting_record_);
    awaiting_record_ = false;
    if (prefix_prefill_) {
      return;
    }
    CHECK(output.defined());
    auto value = output.detach().to(torch::kFloat32).clone();
    if (!derivatives_.empty()) {
      CHECK(value.sizes() == derivatives_[0].sizes())
          << "TaylorSeer phase/shape changed";
      CHECK(value.device() == derivatives_[0].device());
    }
    const double u_cur = step_coord(current_step_);
    std::vector<torch::Tensor> next;
    next.reserve(static_cast<size_t>(options_.n_derivatives) + 1);
    next.emplace_back(std::move(value));
    if (has_d0_ && options_.n_derivatives >= 1) {
      const double du1 = u_cur - u_last_;
      CHECK_NE(du1, 0.0);
      next.emplace_back((next[0] - derivatives_[0]) / du1);
      if (has_d1_ && options_.n_derivatives >= 2 && derivatives_.size() >= 2) {
        const double du2 = u_cur - u_prev_;
        CHECK_NE(du2, 0.0);
        next.emplace_back((next[1] - derivatives_[1]) / du2);
        has_d2_ = true;
      }
      has_d1_ = true;
      u_prev_ = u_last_;
    }
    has_d0_ = true;
    u_last_ = u_cur;
    derivatives_ = std::move(next);
    last_full_step_ = current_step_;
  }

#if defined(USE_MUSA)
  // In-place fixed-address FP32 update for HitGraph (0 allocations).
  void record_into_fixed(const torch::Tensor& joint_bf16,
                         torch::Tensor& d0,
                         torch::Tensor& d1,
                         torch::Tensor& d2) {
    CHECK(awaiting_record_);
    awaiting_record_ = false;
    if (prefix_prefill_) {
      return;
    }
    const double u_cur = step_coord(current_step_);
    const bool prev_has_d0 = has_d0_;
    const bool prev_has_d1 = has_d1_;
    float inv_du1 = 0.0f;
    float inv_du2 = 0.0f;
    if (prev_has_d0 && options_.n_derivatives >= 1) {
      const double du1 = u_cur - u_last_;
      CHECK_NE(du1, 0.0);
      inv_du1 = static_cast<float>(1.0 / du1);
      if (prev_has_d1 && options_.n_derivatives >= 2) {
        const double du2 = u_cur - u_prev_;
        CHECK_NE(du2, 0.0);
        inv_du2 = static_cast<float>(1.0 / du2);
        has_d2_ = true;
      }
      has_d1_ = true;
      u_prev_ = u_last_;
    }
    has_d0_ = true;
    u_last_ = u_cur;
    last_full_step_ = current_step_;
    fixed_bytes_ = d0.numel() * d0.element_size() *
                   (1 + (options_.n_derivatives >= 1 ? 1 : 0) +
                    (options_.n_derivatives >= 2 ? 1 : 0));
    kernel::musa::dit_taylor_record_update_f32(
        joint_bf16,
        d0,
        d1,
        d2,
        prev_has_d0 && options_.n_derivatives >= 1,
        prev_has_d1 && options_.n_derivatives >= 2,
        inv_du1,
        inv_du2);
  }

  void record_mid_diff_into_fixed(const torch::Tensor& hi_bf16,
                                  const torch::Tensor& lo_bf16,
                                  torch::Tensor& mid_d0,
                                  torch::Tensor& mid_d1,
                                  torch::Tensor& mid_d2) {
    CHECK(awaiting_mid_record_);
    awaiting_mid_record_ = false;
    if (prefix_prefill_) {
      return;
    }
    const double u_cur = step_coord(current_step_);
    const bool prev_has_d0 = mid_has_d0_;
    const bool prev_has_d1 = mid_has_d1_;
    float inv_du1 = 0.0f;
    float inv_du2 = 0.0f;
    if (prev_has_d0 && mid_order_ >= 1) {
      const double du1 = u_cur - mid_u_last_;
      CHECK_NE(du1, 0.0);
      inv_du1 = static_cast<float>(1.0 / du1);
      if (prev_has_d1 && mid_order_ >= 2) {
        const double du2 = u_cur - mid_u_prev_;
        CHECK_NE(du2, 0.0);
        inv_du2 = static_cast<float>(1.0 / du2);
        mid_has_d2_ = true;
      }
      mid_has_d1_ = true;
      mid_u_prev_ = mid_u_last_;
    }
    mid_has_d0_ = true;
    mid_u_last_ = u_cur;
    kernel::musa::dit_taylor_record_diff_update_f32(
        hi_bf16,
        lo_bf16,
        mid_d0,
        mid_d1,
        mid_d2,
        prev_has_d0 && mid_order_ >= 1,
        prev_has_d1 && mid_order_ >= 2,
        inv_du1,
        inv_du2);
  }
#endif

  std::pair<float, float> predict_coeffs() const {
    CHECK(!awaiting_record_ && !prefix_prefill_ && has_d0_);
    const double u_cur = step_coord(current_step_);
    double dt = u_cur - u_last_;
    if (has_d1_ && max_ratio_ > 0.0) {
      const double du_prev = u_last_ - u_prev_;
      if (du_prev != 0.0) {
        const double limit = max_ratio_ * std::abs(du_prev);
        if (std::abs(dt) > limit) {
          dt = std::copysign(limit, dt);
        }
      }
    }
    const float c1 = has_d1_ ? static_cast<float>(dt * c1_scale_) : 0.0f;
    const float c2 =
        (has_d2_ && options_.n_derivatives >= 2)
            ? static_cast<float>(dt * (u_cur - u_prev_) * c2_scale_)
            : 0.0f;
    return {c1, c2};
  }

  torch::Tensor predict(torch::IntArrayRef expected_sizes,
                        const torch::Device& device,
                        torch::ScalarType scalar_type) const {
    CHECK(!awaiting_record_ && !prefix_prefill_ && !derivatives_.empty());
    CHECK(expected_sizes == derivatives_[0].sizes())
        << "TaylorSeer phase/shape changed";
    CHECK(device == derivatives_[0].device());
    auto [c1, c2] = predict_coeffs();
    auto result = derivatives_[0].clone();
    if (c1 != 0.0f && derivatives_.size() >= 2) {
      result.add_(derivatives_[1], c1);
    }
    if (c2 != 0.0f && derivatives_.size() >= 3) {
      result.add_(derivatives_[2], c2);
    }
    return result.to(scalar_type);
  }

  torch::Tensor predict(const torch::Tensor& current_input) const {
    return predict(current_input.sizes(),
                   current_input.device(),
                   current_input.scalar_type());
  }

  int64_t full_steps() const { return full_steps_; }
  int64_t refresh_steps() const { return refresh_steps_; }
  int64_t hit_steps() const { return hit_steps_; }
  bool has_refresh() const { return has_refresh_; }
  int64_t mid_k_early() const { return mid_k_early_; }
  int64_t mid_k_late() const { return mid_k_late_; }
  int64_t mid_max_order() const { return mid_order_; }
  int64_t max_order() const { return options_.n_derivatives; }
  bool use_sigma_space() const { return use_sigma_space_; }
  int64_t available_order() const {
    return has_d2_ ? 2 : (has_d1_ ? 1 : (has_d0_ ? 0 : -1));
  }
  int64_t bytes() const {
    if (fixed_bytes_ > 0) {
      return fixed_bytes_;
    }
    int64_t size = 0;
    for (const auto& derivative : derivatives_) {
      size += derivative.numel() * derivative.element_size();
    }
    return size;
  }

 private:
  TaylorSeerOptions options_;
  int64_t total_steps_;
  std::vector<double> step_sigmas_;
  std::vector<bool> anchor_mask_;
  bool has_custom_anchors_ = false;
  bool use_sigma_space_ = false;
  double c1_scale_ = 1.0;
  double c2_scale_ = 1.0;
  double max_ratio_ = 0.0;
  int64_t current_step_ = 0;
  int64_t last_full_step_ = 0;
  int64_t first_eligible_step_ = 1;
  std::vector<bool> refresh_mask_;
  bool has_refresh_ = false;
  int64_t mid_k_early_ = 0;
  int64_t mid_k_late_ = 30;
  int64_t mid_order_ = 0;
  double mid_c1_scale_ = 1.0;
  double mid_max_ratio_ = 0.0;
  bool awaiting_mid_record_ = false;
  bool mid_has_d0_ = false;
  bool mid_has_d1_ = false;
  bool mid_has_d2_ = false;
  double mid_u_last_ = 0.0;
  double mid_u_prev_ = 0.0;
  int64_t full_steps_ = 0;
  int64_t refresh_steps_ = 0;
  int64_t hit_steps_ = 0;
  bool prefix_prefill_ = false;
  bool awaiting_record_ = false;
  bool has_d0_ = false;
  bool has_d1_ = false;
  bool has_d2_ = false;
  double u_last_ = 0.0;
  double u_prev_ = 0.0;
  int64_t fixed_bytes_ = 0;
  torch::Tensor source_identity_;
  torch::Tensor prompt_identity_;
  std::vector<torch::Tensor> derivatives_;
};

}  // namespace xllm::qwen_image_21

namespace xllm {

struct QwenImage21TransformerConfig {
  int64_t in_channels = 64;
  int64_t out_channels = 64;
  int64_t context_in_dim = 4096;
  int64_t num_layers = 32;
  int64_t num_heads = 32;
  int64_t head_dim = 128;
  int64_t mlp_ratio = 3;
  int64_t patch_size = 1;
  double eps = 1e-6;
  bool causal_condition = true;
  bool causal_block = true;
  std::vector<int64_t> axes_dims_rope = {16, 56, 56};
};

namespace qwen_image_21 {

class RmsNormImpl final : public torch::nn::Module {
 public:
  RmsNormImpl(int64_t dim,
              double eps,
              bool zero_centered,
              const torch::TensorOptions& options)
      : eps_(eps), zero_centered_(zero_centered) {
    weight_ = register_parameter("weight", torch::empty({dim}, options));
  }
  torch::Tensor forward(const torch::Tensor& input) {
#if defined(USE_NPU)
    if (!zero_centered_) {
      // Match diffusers RMSNorm's NPU path: cast to a low-precision weight
      // dtype when needed, then let npu_rms_norm apply the checkpoint scale.
      auto x = input;
      if (weight_.scalar_type() == torch::kFloat16 ||
          weight_.scalar_type() == torch::kBFloat16) {
        x = x.to(weight_.scalar_type());
      }
      return std::get<0>(
          at_npu::native::custom_ops::npu_rms_norm(x, weight_, eps_));
    }
#endif
    auto x = input.to(torch::kFloat32);
    x = x * torch::rsqrt(x.square().mean(-1, /*keepdim=*/true) + eps_);
    if (zero_centered_) {
      return (x * (weight_.to(torch::kFloat32) + 1)).to(input.scalar_type());
    }
    // Retain the non-NPU Q/K reference path.
    return x.to(input.scalar_type()) * weight_;
  }

  void load_state_dict(const StateDict& state_dict) {
    weight::load_weight(state_dict, "weight", weight_, weight_is_loaded_);
  }

  void verify_loaded_weights(const std::string& prefix) const {
    CHECK(weight_is_loaded_)
        << "weight is not loaded for " << prefix + "weight";
  }

  const torch::Tensor& weight() const { return weight_; }
  double eps() const { return eps_; }

 private:
  double eps_;
  bool zero_centered_;
  torch::Tensor weight_;
  bool weight_is_loaded_ = false;
};
TORCH_MODULE(RmsNorm);

class TextProjectionImpl final : public torch::nn::Module {
 public:
  TextProjectionImpl(int64_t context_dim,
                     int64_t dim,
                     double eps,
                     const torch::TensorOptions& options) {
    norm_ =
        register_module("text_norm", RmsNorm(context_dim, eps, true, options));
    input_ = register_module(
        "in_layer",
        layer::AddMatmul(context_dim, dim, /*with_bias=*/false, options));
    output_ = register_module(
        "out_layer", layer::AddMatmul(dim, dim, /*with_bias=*/false, options));
  }
  torch::Tensor forward(const torch::Tensor& input) {
    return output_->forward(
        torch::gelu(input_->forward(norm_->forward(input)), "tanh"));
  }

  void load_state_dict(const StateDict& state_dict) {
    norm_->load_state_dict(state_dict.get_dict_with_prefix("text_norm."));
    input_->load_state_dict(state_dict.get_dict_with_prefix("in_layer."));
    output_->load_state_dict(state_dict.get_dict_with_prefix("out_layer."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    norm_->verify_loaded_weights(prefix + "text_norm.");
    input_->verify_loaded_weights(prefix + "in_layer.");
    output_->verify_loaded_weights(prefix + "out_layer.");
  }

 private:
  RmsNorm norm_{nullptr};
  layer::AddMatmul input_{nullptr}, output_{nullptr};
};
TORCH_MODULE(TextProjection);

class TimestepEmbedderImpl final : public torch::nn::Module {
 public:
  TimestepEmbedderImpl(int64_t dim, const torch::TensorOptions& options) {
    input_ = register_module(
        "linear_1", layer::AddMatmul(256, dim, /*with_bias=*/false, options));
    output_ = register_module(
        "linear_2", layer::AddMatmul(dim, dim, /*with_bias=*/false, options));
  }
  torch::Tensor forward(const torch::Tensor& input) {
    return output_->forward(torch::silu(input_->forward(input)));
  }

  void load_state_dict(const StateDict& state_dict) {
    input_->load_state_dict(state_dict.get_dict_with_prefix("linear_1."));
    output_->load_state_dict(state_dict.get_dict_with_prefix("linear_2."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    input_->verify_loaded_weights(prefix + "linear_1.");
    output_->verify_loaded_weights(prefix + "linear_2.");
  }

 private:
  layer::AddMatmul input_{nullptr}, output_{nullptr};
};
TORCH_MODULE(TimestepEmbedder);

class TimeProjectionImpl final : public torch::nn::Module {
 public:
  TimeProjectionImpl(int64_t dim, const torch::TensorOptions& options) {
    embedder_ =
        register_module("timestep_embedder", TimestepEmbedder(dim, options));
    // Build the FP32 table on CPU to match the reference, then keep it on
    // the model device so the timestep projection can be graph-captured.
    frequencies_ = torch::exp(-std::log(10000.0) *
                              torch::arange(128, torch::kFloat32) / 128)
                       .to(options.device());
  }
  torch::Tensor forward(const torch::Tensor& timestep,
                        torch::ScalarType out_dtype) {
    auto angles = timestep.to(torch::kFloat32).unsqueeze(1) * 1000.0 *
                  frequencies_.to(timestep.device());
    auto embedding = torch::cat({torch::cos(angles), torch::sin(angles)}, -1);
    // Preserve the reference's cast through the timestep dtype.
    return embedder_->forward(embedding.to(timestep.scalar_type()).to(out_dtype));
  }
  torch::Tensor forward(const torch::Tensor& timestep,
                        const torch::Tensor& hidden) {
    return forward(timestep, hidden.scalar_type());
  }

  void load_state_dict(const StateDict& state_dict) {
    embedder_->load_state_dict(
        state_dict.get_dict_with_prefix("timestep_embedder."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    embedder_->verify_loaded_weights(prefix + "timestep_embedder.");
  }

 private:
  TimestepEmbedder embedder_{nullptr};
  torch::Tensor frequencies_;
};
TORCH_MODULE(TimeProjection);

inline torch::Tensor transformer_attention(const torch::Tensor& q,
                                           const torch::Tensor& k,
                                           const torch::Tensor& v,
                                           const torch::Tensor& allowed,
                                           int64_t query_offset = 0,
                                           bool is_causal = false) {
  const double scale = 1.0 / std::sqrt(static_cast<double>(q.size(-1)));
#if defined(USE_NPU)
  CHECK(q.scalar_type() == torch::kBFloat16 ||
        q.scalar_type() == torch::kFloat16);
  CHECK_EQ(q.size(-1), 128)
      << "The initial NPU path targets the QwenImage21 checkpoint";
  // Preserve the full-sequence target's offset within CANN's query tile.
  // Starting a rectangular decode at row zero can select different BF16
  // reduction rounding than prefill when the prefix is not tile-aligned.
  // Dummy query rows have no effect on any real row (attention is row-wise);
  // discard them immediately. This pads Q only, never K/V or model tokens.
  constexpr int64_t kQueryTileRows = 128;
  CHECK_GE(query_offset, 0);
  const int64_t query_padding = query_offset % kQueryTileRows;
  auto query = q.contiguous();
  auto mask = allowed;
  if (query_padding != 0) {
    auto dummy = torch::zeros({q.size(0), q.size(1), query_padding, q.size(3)},
                              q.options());
    query = torch::cat({dummy, query}, 2);
    if (mask.defined()) {
      // Use the first real row's valid keys for dummy rows; no all-masked rows.
      auto dummy_mask = mask.slice(2, 0, 1).expand(
          {mask.size(0), mask.size(1), query_padding, mask.size(3)});
      mask = torch::cat({dummy_mask, mask}, 2);
    }
  }
  // CANN bool masks use true=blocked, unlike the reference's true=allowed.
  const std::optional<torch::Tensor> blocked =
      mask.defined()
          ? std::optional<torch::Tensor>(mask.logical_not().contiguous())
          : std::nullopt;
  auto result = at_npu::native::custom_ops::npu_fusion_attention_v3(
      query,
      k.contiguous(),
      v.contiguous(),
      q.size(1),
      "BNSD",
      /*pse=*/std::nullopt,
      /*padding_mask=*/std::nullopt,
      /*atten_mask=*/blocked,
      scale,
      /*keep_prob=*/1.0,
      /*pre_tockens=*/2147483647,
      /*next_tockens=*/2147483647);
  return std::get<0>(result).slice(2, query_padding);

#else
  static_cast<void>(query_offset);
#if defined(USE_MUSA)
  if (q.device().type() == torch::kPrivateUse1) {
    const auto mask = allowed.defined() ? std::optional(allowed) : std::nullopt;
    // Ask TorchMUSA whether it can fuse this exact shape and mask. The
    // reference below bounds workspace when the runtime selects math SDPA.
    const int64_t backend = at::_fused_sdp_choice(
        q, k, v, mask, /*dropout_p=*/0.0, is_causal, scale);
    if (backend == static_cast<int64_t>(at::SDPBackend::flash_attention)) {
      LOG_FIRST_N(INFO, 1) << "QwenImage21 DiT using MUSA fused SDPA";
      // The supplied mask already encodes causal text and bidirectional image
      // blocks. True means the query is allowed to see that key.
      return torch::scaled_dot_product_attention(
          q, k, v, mask, /*dropout_p=*/0.0, is_causal, scale);
    }
    LOG_FIRST_N(WARNING, 1)
        << "QwenImage21 DiT fused SDPA unavailable for Q=" << q.sizes()
        << " K=" << k.sizes() << " V=" << v.sizes()
        << "; using chunked FP32 attention";
  }
#endif
  // Chunk queries to avoid allocating the full [B,H,S,S] score matrix.
  constexpr int64_t kQueryChunk = 512;
  auto key_t = k.to(torch::kFloat32).transpose(-1, -2);
  auto value = v.to(torch::kFloat32);
  std::vector<torch::Tensor> chunks;
  chunks.reserve(
      static_cast<size_t>((q.size(2) + kQueryChunk - 1) / kQueryChunk));
  for (int64_t start = 0; start < q.size(2); start += kQueryChunk) {
    const int64_t rows = std::min(kQueryChunk, q.size(2) - start);
    auto scores =
        torch::matmul(q.narrow(2, start, rows).to(torch::kFloat32), key_t) *
        scale;
    if (allowed.defined()) {
      scores = scores.masked_fill(allowed.narrow(2, start, rows).logical_not(),
                                  -std::numeric_limits<float>::infinity());
    } else if (is_causal) {
      auto q_idx = torch::arange(start, start + rows, q.options().dtype(torch::kLong)).unsqueeze(1);
      auto k_idx = torch::arange(k.size(2), q.options().dtype(torch::kLong)).unsqueeze(0);
      scores = scores.masked_fill(q_idx.lt(k_idx).unsqueeze(0).unsqueeze(0),
                                  -std::numeric_limits<float>::infinity());
    }
    chunks.emplace_back(
        torch::matmul(torch::softmax(scores, -1), value).to(q.scalar_type()));
  }
  return chunks.size() == 1 ? chunks[0] : torch::cat(chunks, 2);
#endif
}

class AttentionImpl final : public torch::nn::Module {
 public:
  AttentionImpl(int64_t heads,
                int64_t head_dim,
                double eps,
                ProcessGroup* process_group,
                const torch::TensorOptions& options)
      : head_dim_(head_dim),
        full_dim_(heads * head_dim)
#if defined(USE_MUSA)
        ,
        device_(options.device())
#endif
  {
    const int64_t tp_size =
        process_group != nullptr ? process_group->world_size() : 1;
    CHECK_GT(tp_size, 0);
    CHECK_EQ(heads % tp_size, 0)
        << "Attention num_heads=" << heads
        << " must be divisible by tp_size=" << tp_size;
    heads_ = heads / tp_size;
    qkv_ = register_module("to_qkv",
                           layer::ColumnParallelLinear(full_dim_,
                                                       3 * full_dim_,
                                                       /*bias=*/false,
                                                       /*gather_output=*/false,
                                                       QuantArgs{},
                                                       process_group,
                                                       options));
    norm_q_ = register_module("norm_q", RmsNorm(head_dim, eps, false, options));
    norm_k_ = register_module("norm_k", RmsNorm(head_dim, eps, false, options));
    output_ = register_module("to_out",
                              layer::RowParallelLinear(
                                  full_dim_,
                                  full_dim_,
                                  /*bias=*/false,
                                  /*input_is_parallelized=*/true,
                                  /*enable_result_reduction=*/true,
                                  QuantArgs{},
                                  process_group,
                                  options));
  }
  void set_layer_index(int64_t index) { layer_index_ = index; }
  bool uses_fp8_qkv() const {
#if defined(USE_MUSA)
    return static_cast<bool>(qkv_fp8_);
#else
    return false;
#endif
  }

  torch::Tensor forward(const torch::Tensor& input,
                        const SequenceLayout& layout,
                        PrefixLayerKV* cache = nullptr,
                        bool decode = false,
                        const UlyssesContext* sp = nullptr) {
#if defined(USE_MUSA)
    if (decode && sp != nullptr && cache != nullptr && !qkv_fp8_ &&
        !output_fp8_ && input.size(0) == 1 &&
        input.device().type() == torch::kPrivateUse1 &&
        input.scalar_type() == torch::kBFloat16 && heads_ > 0 &&
        heads_ <= 32 && head_dim_ == 128) {
      const auto m = sp_ipc_mode();
      const int64_t auto_s_tot = sp->layout().size() * sp->layout().shard_tokens();
      const bool use_zpull =
          (m == SpIpcMode::kZPull || m == SpIpcMode::kZPullDout) ||
          (m == SpIpcMode::kAuto && auto_s_tot > 16384);
      if (use_zpull) {
        auto maybe = try_forward_sp_ipc_zpull(
            input, layout, cache, sp, /*direct_out=*/m == SpIpcMode::kZPullDout);
        if (maybe.defined()) {
          return maybe;
        }
      } else if (m == SpIpcMode::kOverlap) {
        auto maybe = try_forward_sp_ipc_overlap(input, layout, cache, sp);
        if (maybe.defined()) {
          return maybe;
        }
      }
    }
#endif
    torch::Tensor projected;
#if defined(USE_MUSA)
    if (qkv_fp8_) {
      projected = qkv_fp8_->forward(input);
    } else
#endif
    {
      projected = qkv_->forward(input);
    }
    return forward_from_projected(
        projected, input.size(0), input.size(1), layout, cache, decode, sp);
  }

#if defined(USE_MUSA)
  torch::Tensor forward_quantized(const torch::Tensor& quantized,
                                  const torch::Tensor& scales,
                                  int64_t batch,
                                  int64_t seq_len,
                                  const SequenceLayout& layout,
                                  PrefixLayerKV* cache = nullptr,
                                  bool decode = false,
                                  const UlyssesContext* sp = nullptr) {
    CHECK(qkv_fp8_);
    auto projected = qkv_fp8_->forward_quantized(quantized, scales, batch, seq_len);
    return forward_from_projected(
        projected, batch, seq_len, layout, cache, decode, sp);
  }

  torch::Tensor forward_from_projected_pair(
      const torch::Tensor& projected_pair,
      const SequenceLayout& pos_layout,
      const SequenceLayout& neg_layout,
      PrefixLayerKV* pos_cache,
      PrefixLayerKV* neg_cache) {
    CHECK_EQ(projected_pair.size(0), 2);
    const int64_t seq_len = projected_pair.size(1);
    CHECK(pos_cache != nullptr && neg_cache != nullptr);
    CHECK(pos_cache->key.defined() && neg_cache->key.defined());
    const int64_t pos_prefix = pos_layout.attention_query_offset;
    const int64_t neg_prefix = neg_layout.attention_query_offset;
    CHECK_EQ(pos_cache->key.size(2), pos_prefix + seq_len);
    CHECK_EQ(neg_cache->key.size(2), neg_prefix + seq_len);
    auto proj_c = projected_pair.contiguous();
    auto q_pair = kernel::musa::dit_fused_qkv_qknorm_rope_kv_pair_bf16(
        proj_c,
        norm_q_->weight(),
        norm_k_->weight(),
        pos_layout.rope_cos,
        pos_layout.rope_sin,
        neg_layout.rope_cos,
        neg_layout.rope_sin,
        pos_cache->key,
        pos_cache->value,
        pos_prefix,
        neg_cache->key,
        neg_cache->value,
        neg_prefix,
        static_cast<float>(norm_q_->eps()));
    auto attn_pos = transformer_attention(q_pair.slice(0, 0, 1),
                                          pos_cache->key,
                                          pos_cache->value,
                                          pos_layout.allowed_attention,
                                          pos_prefix);
    auto attn_neg = transformer_attention(q_pair.slice(0, 1, 2),
                                          neg_cache->key,
                                          neg_cache->value,
                                          neg_layout.allowed_attention,
                                          neg_prefix);
    if (output_fp8_) {
      auto [aq, as] =
          kernel::musa::dit_bhsd_pair_to_fp8_per_row(attn_pos, attn_neg);
      return output_fp8_->forward_quantized(aq, as, /*batch=*/2, seq_len);
    }
    auto flattened =
        kernel::musa::dit_bhsd_pair_to_bshd_bf16(attn_pos, attn_neg);
    return output_->forward(flattened);
  }

  torch::Tensor forward_quantized_pair(const torch::Tensor& quantized,
                                       const torch::Tensor& scales,
                                       int64_t seq_len,
                                       const SequenceLayout& pos_layout,
                                       const SequenceLayout& neg_layout,
                                       PrefixLayerKV* pos_cache,
                                       PrefixLayerKV* neg_cache) {
    CHECK(qkv_fp8_);
    auto projected =
        qkv_fp8_->forward_quantized(quantized, scales, /*batch=*/2, seq_len);
    return forward_from_projected_pair(
        projected, pos_layout, neg_layout, pos_cache, neg_cache);
  }

  torch::Tensor forward_pair(const torch::Tensor& input_pair,
                             const SequenceLayout& pos_layout,
                             const SequenceLayout& neg_layout,
                             PrefixLayerKV* pos_cache,
                             PrefixLayerKV* neg_cache) {
    torch::Tensor projected =
        qkv_fp8_ ? qkv_fp8_->forward(input_pair) : qkv_->forward(input_pair);
    return forward_from_projected_pair(
        projected, pos_layout, neg_layout, pos_cache, neg_cache);
  }
#endif

  torch::Tensor forward_from_projected(const torch::Tensor& projected,
                                       int64_t batch,
                                       int64_t seq_len,
                                       const SequenceLayout& layout,
                                       PrefixLayerKV* cache,
                                       bool decode,
                                       const UlyssesContext* sp) {
#if defined(USE_MUSA)
    if (projected.device().type() == torch::kPrivateUse1 &&
        projected.scalar_type() == torch::kBFloat16 && heads_ > 0 &&
        heads_ <= 32 && head_dim_ == 128 &&
        layout.rope_cos.scalar_type() == torch::kFloat32) {
      const auto proj_contig = projected.contiguous();
      const float eps = static_cast<float>(norm_q_->eps());
      torch::Tensor result;
      if (sp != nullptr && batch == 1 && cache != nullptr) {
        // Wave 3A: Packed-QKV Ulysses SP (direct MTLink IPC on single node,
        // clean MCCL all_to_all_single fallback on multi-node 16-GPU).
        const auto& geometry = sp->layout();
        validate_ulysses_head_partition(heads_, geometry.size());
        const int64_t sp_size = geometry.size();
        const int64_t h_loc = heads_ / sp_size;
        const int64_t head_begin = geometry.rank() * h_loc;
        const int64_t prefix = geometry.prefix_tokens();
        const int64_t s_loc = geometry.shard_tokens();
        const int64_t s_tot = sp_size * s_loc;
        const auto* sp_ipc = (sp->group() != nullptr)
                                 ? sp->group()->sp_ipc_handle()
                                 : nullptr;
        const int64_t qkv_bytes = sp_size * 3 * h_loc * s_loc * head_dim_ * 2;
        const bool use_ipc =
            sp_ipc != nullptr && sp_ipc->enabled &&
            sp_ipc->world_size == sp_size && qkv_bytes <= sp_ipc->staging_bytes;

        const auto ipc_mode = sp_ipc_mode();
        const bool use_push = use_ipc && (ipc_mode == SpIpcMode::kPush);
        if (decode) {
          CHECK(cache->key.defined() && cache->value.defined());
          torch::Tensor& active_k = cache->key;
          torch::Tensor& active_v = cache->value;
          CHECK_EQ(active_k.size(1), h_loc);
          CHECK_EQ(active_k.size(2), prefix + s_tot);
          const int64_t kv_len = prefix + s_tot;
          auto align256 = [](int64_t n) { return (n + 255) & ~int64_t{255}; };
          const int64_t q_bytes = align256(h_loc * s_tot * head_dim_ * 2);
          const int64_t kv_bytes = align256(h_loc * kv_len * head_dim_ * 2);
          const int64_t out_bytes = s_loc * heads_ * head_dim_ * 2;
          const int64_t total_staging =
              sp_ipc != nullptr ? sp_ipc->total_staging_bytes : 0;
          const int64_t direct_qkv_slot_bytes =
              (total_staging >= 288LL * 1024 * 1024) ? (108LL * 1024 * 1024)
                                                     : (60LL * 1024 * 1024);
          const int64_t direct_out_slot_bytes =
              (total_staging >= 288LL * 1024 * 1024) ? (36LL * 1024 * 1024)
                                                     : (20LL * 1024 * 1024);
          const int64_t pair_stride_bytes =
              direct_qkv_slot_bytes + direct_out_slot_bytes;
          const bool use_direct =
              use_ipc && (ipc_mode == SpIpcMode::kDirect || (ipc_mode == SpIpcMode::kAuto && s_tot <= 16384)) &&
              (total_staging >= 2 * pair_stride_bytes) &&
              (q_bytes + 2 * kv_bytes <= direct_qkv_slot_bytes) &&
              (out_bytes <= direct_out_slot_bytes) &&
              sp_ipc_direct_allowed_tls();
          if (use_direct) {
            const int32_t pair = (sp_ipc_direct_pair_tls()++) & 1;
            const int64_t qkv_base = pair ? pair_stride_bytes : 0LL;
            const int64_t out_base = qkv_base + direct_qkv_slot_bytes;
            const int32_t ph_qkv = pair ? 2 : 0;
            const int32_t ph_out = pair ? 3 : 1;
            auto* local_base = static_cast<uint8_t*>(sp_ipc->local_staging);
            void* local_q = local_base + qkv_base;
            void* local_k = local_base + qkv_base + q_bytes;
            void* local_v = local_base + qkv_base + q_bytes + kv_bytes;
            void* local_out = local_base + out_base;
            const bool use_push_v2 = sp_push_v2_enabled();
            const int32_t sync_mode = sp_push_sync_mode();
            if (use_push_v2) {
              kernel::musa::dit_fused_qkv_qknorm_rope_sp_direct_push_v2_bf16(
                  proj_contig,
                  norm_q_->weight(),
                  norm_k_->weight(),
                  layout.rope_cos,
                  layout.rope_sin,
                  active_k,
                  active_v,
                  sp_ipc->peer_staging,
                  sp_ipc->peer_signals,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  ph_qkv,
                  qkv_base,
                  q_bytes,
                  q_bytes + kv_bytes,
                  kv_len,
                  prefix,
                  eps,
                  sync_mode);
            } else {
              kernel::musa::dit_fused_qkv_qknorm_rope_sp_direct_push_bf16(
                  proj_contig,
                  norm_q_->weight(),
                  norm_k_->weight(),
                  layout.rope_cos,
                  layout.rope_sin,
                  sp_ipc->peer_staging,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  qkv_base,
                  q_bytes,
                  q_bytes + kv_bytes,
                  kv_len,
                  prefix,
                  eps);
              kernel::musa::dit_sp_ipc_barrier_prefix_copy_bf16(
                  sp_ipc->peer_signals,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  ph_qkv,
                  active_k,
                  active_v,
                  local_k,
                  local_v,
                  kv_len,
                  prefix,
                  h_loc);
            }
            auto q_ipc = torch::from_blob(
                local_q, {1, h_loc, s_tot, head_dim_}, proj_contig.options());
            auto k_ipc = torch::from_blob(
                local_k, {1, h_loc, kv_len, head_dim_}, proj_contig.options());
            auto v_ipc = torch::from_blob(
                local_v, {1, h_loc, kv_len, head_dim_}, proj_contig.options());
            const int32_t s2d = sparse_2d_mode(
                /*decode=*/true, s_tot, layout.allowed_attention.defined());
            auto head_output =
                (s2d > 0)
                    ? run_2d_sparse_attention(q_ipc, k_ipc, v_ipc, prefix, s2d)
                    : transformer_attention(q_ipc,
                                            k_ipc,
                                            v_ipc,
                                            layout.allowed_attention,
                                            prefix,
                                            /*is_causal=*/false);
            if (use_push_v2) {
              kernel::musa::dit_sp_attn_out_direct_push_bshd_v2_bf16(
                  head_output,
                  sp_ipc->peer_staging,
                  sp_ipc->peer_signals,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  ph_out,
                  out_base,
                  sync_mode);
            } else {
              kernel::musa::dit_sp_attn_out_direct_push_bshd_bf16(
                  head_output,
                  sp_ipc->peer_staging,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  out_base);
              kernel::musa::dit_sp_ipc_barrier_phase(
                  sp_ipc->peer_signals,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  ph_out,
                  proj_contig.device());
            }
            auto bshd_out = torch::from_blob(
                local_out, {1, s_loc, heads_ * head_dim_}, proj_contig.options());
            return output_fp8_ ? output_fp8_->forward(bshd_out)
                               : output_->forward(bshd_out);
          }
          torch::Tensor q_target;
          if (use_push) {
            kernel::musa::dit_fused_qkv_qknorm_rope_sp_push_bf16(
                proj_contig,
                norm_q_->weight(),
                norm_k_->weight(),
                layout.rope_cos,
                layout.rope_sin,
                sp_ipc->peer_staging,
                sp_ipc->rank,
                sp_ipc->world_size,
                sp_ipc->staging_bytes,
                eps);
            q_target = kernel::musa::dit_sp_ipc_unpack_local_qkv_bf16(
                sp_ipc->peer_signals,
                sp_ipc->local_staging,
                sp_ipc->rank,
                sp_ipc->world_size,
                s_loc,
                h_loc,
                active_k,
                active_v,
                /*kv_offset=*/prefix);
          } else if (use_ipc) {
            kernel::musa::dit_fused_qkv_qknorm_rope_sp_pack_into_bf16(
                proj_contig,
                norm_q_->weight(),
                norm_k_->weight(),
                layout.rope_cos,
                layout.rope_sin,
                sp_size,
                eps,
                sp_ipc->local_staging,
                sp_ipc->staging_bytes);
            q_target = kernel::musa::dit_sp_ipc_pull_unpack_qkv_to_kvcache_bf16(
                sp_ipc->peer_staging,
                sp_ipc->peer_signals,
                sp_ipc->rank,
                sp_ipc->world_size,
                s_loc,
                h_loc,
                active_k,
                active_v,
                /*kv_offset=*/prefix);
          } else {
            auto send_qkv = kernel::musa::dit_fused_qkv_qknorm_rope_sp_pack_bf16(
                proj_contig,
                norm_q_->weight(),
                norm_k_->weight(),
                layout.rope_cos,
                layout.rope_sin,
                sp_size,
                eps);
            auto recv_qkv = torch::empty_like(send_qkv);
            sp->all_to_all_single(recv_qkv, send_qkv);
            q_target = kernel::musa::dit_sp_unpack_qkv_to_kvcache_bf16(
                recv_qkv, active_k, active_v, /*kv_offset=*/prefix);
          }
          const int32_t s2d = sparse_2d_mode(
              /*decode=*/true, s_tot, layout.allowed_attention.defined());
          auto head_output =
              (s2d > 0)
                  ? run_2d_sparse_attention(
                        q_target, active_k, active_v, prefix, s2d)
                  : transformer_attention(q_target,
                                          active_k,
                                          active_v,
                                          layout.allowed_attention,
                                          prefix,
                                          /*is_causal=*/false);
          if (use_push) {
            kernel::musa::dit_sp_pack_attn_out_push_bf16(
                head_output,
                sp_ipc->peer_staging,
                sp_ipc->rank,
                sp_ipc->world_size,
                sp_ipc->staging_bytes);
            auto bshd_out =
                kernel::musa::dit_sp_ipc_unpack_local_attn_out_bshd_bf16(
                    sp_ipc->peer_signals,
                    sp_ipc->local_staging,
                    sp_ipc->rank,
                    sp_ipc->world_size,
                    s_loc,
                    h_loc,
                    sp_ipc->staging_bytes,
                    proj_contig.options());
            return output_fp8_ ? output_fp8_->forward(bshd_out)
                               : output_->forward(bshd_out);
          }
          if (use_ipc) {
            void* slot1_dst =
                static_cast<uint8_t*>(sp_ipc->local_staging) + sp_ipc->staging_bytes;
            kernel::musa::dit_sp_pack_attn_out_into_bf16(
                head_output, sp_size, slot1_dst, sp_ipc->staging_bytes);
            auto bshd_out = kernel::musa::dit_sp_ipc_pull_attn_out_bshd_bf16(
                sp_ipc->peer_staging,
                sp_ipc->peer_signals,
                sp_ipc->rank,
                sp_ipc->world_size,
                s_loc,
                h_loc,
                sp_ipc->staging_bytes,
                proj_contig.options());
            return output_fp8_ ? output_fp8_->forward(bshd_out)
                               : output_->forward(bshd_out);
          }
          auto send_out =
              kernel::musa::dit_sp_pack_attn_out_bf16(head_output, sp_size);
          auto recv_out = torch::empty_like(send_out);
          sp->all_to_all_single(recv_out, send_out);
          result = recv_out.view({1, heads_, s_loc, head_dim_});
        } else {
          const std::vector<int64_t> kv_shape{
              1, h_loc, prefix + s_tot, head_dim_};
          if (!cache->key.defined() || cache->key.sizes() != kv_shape ||
              cache->key.device() != proj_contig.device() ||
              cache->key.scalar_type() != proj_contig.scalar_type()) {
            cache->key = torch::empty(kv_shape, proj_contig.options());
            cache->value = torch::empty(kv_shape, proj_contig.options());
          }
          // 1) Local 32-head QKV for replicated prefix tokens [0, prefix).
          auto pref_proj = proj_contig.slice(1, 0, prefix).contiguous();
          auto pref_k = torch::empty({1, heads_, prefix, head_dim_},
                                     proj_contig.options());
          auto pref_v = torch::empty({1, heads_, prefix, head_dim_},
                                     proj_contig.options());
          auto pref_q = kernel::musa::dit_fused_qkv_qknorm_rope_kv_bf16(
              pref_proj,
              norm_q_->weight(),
              norm_k_->weight(),
              layout.rope_cos.slice(0, 0, prefix).contiguous(),
              layout.rope_sin.slice(0, 0, prefix).contiguous(),
              pref_k,
              pref_v,
              /*kv_offset=*/0,
              eps);
          cache->key.slice(2, 0, prefix)
              .copy_(pref_k.slice(1, head_begin, head_begin + h_loc));
          cache->value.slice(2, 0, prefix)
              .copy_(pref_v.slice(1, head_begin, head_begin + h_loc));

          // 2) Packed-QKV SP for target tokens [prefix, prefix + s_loc).
          auto tgt_proj = proj_contig.slice(1, prefix).contiguous();
          auto tgt_cos = layout.rope_cos.slice(0, prefix).contiguous();
          auto tgt_sin = layout.rope_sin.slice(0, prefix).contiguous();
          torch::Tensor q_target;
          if (use_push) {
            kernel::musa::dit_fused_qkv_qknorm_rope_sp_push_bf16(
                tgt_proj,
                norm_q_->weight(),
                norm_k_->weight(),
                tgt_cos,
                tgt_sin,
                sp_ipc->peer_staging,
                sp_ipc->rank,
                sp_ipc->world_size,
                sp_ipc->staging_bytes,
                eps);
            q_target = kernel::musa::dit_sp_ipc_unpack_local_qkv_bf16(
                sp_ipc->peer_signals,
                sp_ipc->local_staging,
                sp_ipc->rank,
                sp_ipc->world_size,
                s_loc,
                h_loc,
                cache->key,
                cache->value,
                /*kv_offset=*/prefix);
          } else if (use_ipc) {
            kernel::musa::dit_fused_qkv_qknorm_rope_sp_pack_into_bf16(
                tgt_proj,
                norm_q_->weight(),
                norm_k_->weight(),
                tgt_cos,
                tgt_sin,
                sp_size,
                eps,
                sp_ipc->local_staging,
                sp_ipc->staging_bytes);
            q_target = kernel::musa::dit_sp_ipc_pull_unpack_qkv_to_kvcache_bf16(
                sp_ipc->peer_staging,
                sp_ipc->peer_signals,
                sp_ipc->rank,
                sp_ipc->world_size,
                s_loc,
                h_loc,
                cache->key,
                cache->value,
                /*kv_offset=*/prefix);
          } else {
            auto send_qkv = kernel::musa::dit_fused_qkv_qknorm_rope_sp_pack_bf16(
                tgt_proj,
                norm_q_->weight(),
                norm_k_->weight(),
                tgt_cos,
                tgt_sin,
                sp_size,
                eps);
            auto recv_qkv = torch::empty_like(send_qkv);
            sp->all_to_all_single(recv_qkv, send_qkv);
            q_target = kernel::musa::dit_sp_unpack_qkv_to_kvcache_bf16(
                recv_qkv, cache->key, cache->value, /*kv_offset=*/prefix);
          }

          // 3) Step 0 attention: exact 2-call FA split for T2I, else general mask.
          if (layout.t2i_exact_split && geometry.padding() == 0) {
            auto prefix_out = transformer_attention(
                pref_q, pref_k, pref_v, torch::Tensor{}, 0, /*is_causal=*/true);
            const int32_t s2d0 = sparse_2d_mode(/*decode=*/false, s_tot, false);
            auto head_tgt_out =
                (s2d0 > 0)
                    ? run_2d_sparse_attention(
                          q_target, cache->key, cache->value, prefix, s2d0)
                    : transformer_attention(q_target,
                                            cache->key,
                                            cache->value,
                                            torch::Tensor{},
                                            prefix,
                                            /*is_causal=*/false);
            if (use_push) {
              kernel::musa::dit_sp_pack_attn_out_push_bf16(
                  head_tgt_out,
                  sp_ipc->peer_staging,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  sp_ipc->staging_bytes);
              auto target_bshd =
                  kernel::musa::dit_sp_ipc_unpack_local_attn_out_bshd_bf16(
                      sp_ipc->peer_signals,
                      sp_ipc->local_staging,
                      sp_ipc->rank,
                      sp_ipc->world_size,
                      s_loc,
                      h_loc,
                      sp_ipc->staging_bytes,
                      proj_contig.options());
              auto prefix_bshd = kernel::musa::dit_bhsd_to_bshd_bf16(prefix_out);
              auto joint_bshd = torch::cat({prefix_bshd, target_bshd}, 1);
              return output_fp8_ ? output_fp8_->forward(joint_bshd)
                                 : output_->forward(joint_bshd);
            }
            if (use_ipc) {
              void* slot1_dst =
                  static_cast<uint8_t*>(sp_ipc->local_staging) + sp_ipc->staging_bytes;
              kernel::musa::dit_sp_pack_attn_out_into_bf16(
                  head_tgt_out, sp_size, slot1_dst, sp_ipc->staging_bytes);
              auto target_bshd = kernel::musa::dit_sp_ipc_pull_attn_out_bshd_bf16(
                  sp_ipc->peer_staging,
                  sp_ipc->peer_signals,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  s_loc,
                  h_loc,
                  sp_ipc->staging_bytes,
                  proj_contig.options());
              auto prefix_bshd = kernel::musa::dit_bhsd_to_bshd_bf16(prefix_out);
              auto joint_bshd = torch::cat({prefix_bshd, target_bshd}, 1);
              return output_fp8_ ? output_fp8_->forward(joint_bshd)
                                 : output_->forward(joint_bshd);
            }
            auto send_out = kernel::musa::dit_sp_pack_attn_out_bf16(
                head_tgt_out, sp_size);
            auto recv_out = torch::empty_like(send_out);
            sp->all_to_all_single(recv_out, send_out);
            auto target_out = recv_out.view({1, heads_, s_loc, head_dim_});
            result = torch::cat({prefix_out, target_out}, 2);
          } else {
            auto joint_q = torch::cat(
                {pref_q.slice(1, head_begin, head_begin + h_loc), q_target}, 2);
            auto head_output =
                transformer_attention(joint_q,
                                      cache->key,
                                      cache->value,
                                      geometry.attention_mask(/*decode=*/false),
                                      0,
                                      /*is_causal=*/false);
            auto prefix_out =
                sp->gather_prefix_heads(head_output.slice(2, 0, prefix));
            if (use_push) {
              kernel::musa::dit_sp_pack_attn_out_push_bf16(
                  head_output.slice(2, prefix),
                  sp_ipc->peer_staging,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  sp_ipc->staging_bytes);
              auto target_bshd =
                  kernel::musa::dit_sp_ipc_unpack_local_attn_out_bshd_bf16(
                      sp_ipc->peer_signals,
                      sp_ipc->local_staging,
                      sp_ipc->rank,
                      sp_ipc->world_size,
                      s_loc,
                      h_loc,
                      sp_ipc->staging_bytes,
                      proj_contig.options());
              auto prefix_bshd = kernel::musa::dit_bhsd_to_bshd_bf16(prefix_out);
              auto joint_bshd = torch::cat({prefix_bshd, target_bshd}, 1);
              return output_fp8_ ? output_fp8_->forward(joint_bshd)
                                 : output_->forward(joint_bshd);
            }
            if (use_ipc) {
              void* slot1_dst =
                  static_cast<uint8_t*>(sp_ipc->local_staging) + sp_ipc->staging_bytes;
              kernel::musa::dit_sp_pack_attn_out_into_bf16(
                  head_output.slice(2, prefix), sp_size, slot1_dst,
                  sp_ipc->staging_bytes);
              auto target_bshd = kernel::musa::dit_sp_ipc_pull_attn_out_bshd_bf16(
                  sp_ipc->peer_staging,
                  sp_ipc->peer_signals,
                  sp_ipc->rank,
                  sp_ipc->world_size,
                  s_loc,
                  h_loc,
                  sp_ipc->staging_bytes,
                  proj_contig.options());
              auto prefix_bshd = kernel::musa::dit_bhsd_to_bshd_bf16(prefix_out);
              auto joint_bshd = torch::cat({prefix_bshd, target_bshd}, 1);
              return output_fp8_ ? output_fp8_->forward(joint_bshd)
                                 : output_->forward(joint_bshd);
            }
            auto send_out = kernel::musa::dit_sp_pack_attn_out_bf16(
                head_output.slice(2, prefix), sp_size);
            auto recv_out = torch::empty_like(send_out);
            sp->all_to_all_single(recv_out, send_out);
            auto target_out = recv_out.view({1, heads_, s_loc, head_dim_});
            result = torch::cat({prefix_out, target_out}, 2);
          }
        }
      } else {
        torch::Tensor q, k, v;
        if (sp == nullptr && cache != nullptr) {
          if (!decode) {
            const std::vector<int64_t> kv_shape{
                batch, heads_, seq_len, head_dim_};
            if (!cache->key.defined() || cache->key.sizes() != kv_shape ||
                cache->key.device() != proj_contig.device() ||
                cache->key.scalar_type() != proj_contig.scalar_type()) {
              cache->key = torch::empty(kv_shape, proj_contig.options());
              cache->value = torch::empty(kv_shape, proj_contig.options());
            }
            q = kernel::musa::dit_fused_qkv_qknorm_rope_kv_bf16(
                proj_contig,
                norm_q_->weight(),
                norm_k_->weight(),
                layout.rope_cos,
                layout.rope_sin,
                cache->key,
                cache->value,
                /*kv_offset=*/0,
                eps);
            k = cache->key;
            v = cache->value;
          } else {
            CHECK(cache->key.defined() && cache->value.defined());
            const int64_t prefix = layout.attention_query_offset;
            CHECK_EQ(cache->key.size(2), prefix + seq_len);
            q = kernel::musa::dit_fused_qkv_qknorm_rope_kv_bf16(
                proj_contig,
                norm_q_->weight(),
                norm_k_->weight(),
                layout.rope_cos,
                layout.rope_sin,
                cache->key,
                cache->value,
                /*kv_offset=*/prefix,
                eps);
            k = cache->key;
            v = cache->value;
          }
        } else {
          k = torch::empty({batch, heads_, seq_len, head_dim_},
                           proj_contig.options());
          v = torch::empty({batch, heads_, seq_len, head_dim_},
                           proj_contig.options());
          q = kernel::musa::dit_fused_qkv_qknorm_rope_kv_bf16(
              proj_contig,
              norm_q_->weight(),
              norm_k_->weight(),
              layout.rope_cos,
              layout.rope_sin,
              k,
              v,
              /*kv_offset=*/0,
              eps);
          if (!decode && cache != nullptr) {
            write_prefix_buffer(cache->key, k.slice(2, 0, layout.prefix_tokens));
            write_prefix_buffer(cache->value,
                                v.slice(2, 0, layout.prefix_tokens));
          }
        }
        if (sp != nullptr) {
          const auto& geometry = sp->layout();
          validate_ulysses_head_partition(heads_, geometry.size());
          const int64_t head_count = heads_ / geometry.size();
          const int64_t head_begin = geometry.rank() * head_count;
          const int64_t prefix = decode ? 0 : geometry.prefix_tokens();
          auto prefix_q = q.slice(2, 0, prefix)
                              .slice(1, head_begin, head_begin + head_count);
          torch::Tensor prefix_k, prefix_v;
          if (decode) {
            CHECK(cache != nullptr && cache->key.defined() &&
                  cache->value.defined());
            prefix_k = cache->key.slice(1, head_begin, head_begin + head_count);
            prefix_v =
                cache->value.slice(1, head_begin, head_begin + head_count);
          } else {
            prefix_k = k.slice(2, 0, prefix)
                           .slice(1, head_begin, head_begin + head_count);
            prefix_v = v.slice(2, 0, prefix)
                           .slice(1, head_begin, head_begin + head_count);
          }
          auto target_q = sp->to_head_shard(q.slice(2, prefix));
          auto target_k = sp->to_head_shard(k.slice(2, prefix));
          auto target_v = sp->to_head_shard(v.slice(2, prefix));
          auto joint_q = decode ? target_q : torch::cat({prefix_q, target_q}, 2);
          auto joint_k = torch::cat({prefix_k, target_k}, 2);
          auto joint_v = torch::cat({prefix_v, target_v}, 2);
          auto head_output =
              transformer_attention(joint_q,
                                    joint_k,
                                    joint_v,
                                    geometry.attention_mask(decode),
                                    decode ? geometry.prefix_tokens() : 0);
          auto target_output =
              sp->to_sequence_shard(head_output.slice(2, prefix));
          if (decode) {
            result = target_output;
          } else {
            auto prefix_output =
                sp->gather_prefix_heads(head_output.slice(2, 0, prefix));
            result = torch::cat({prefix_output, target_output}, 2);
          }
        } else if (!decode && layout.t2i_exact_split) {
          const int64_t prefix = layout.prefix_tokens;
          auto prefix_out = transformer_attention(q.slice(2, 0, prefix),
                                                  k.slice(2, 0, prefix),
                                                  v.slice(2, 0, prefix),
                                                  torch::Tensor{},
                                                  0,
                                                  /*is_causal=*/true);
          auto target_out = transformer_attention(q.slice(2, prefix),
                                                  k,
                                                  v,
                                                  torch::Tensor{},
                                                  prefix,
                                                  /*is_causal=*/false);
          result = torch::cat({prefix_out, target_out}, 2);
        } else {
          const int32_t s2d = sparse_2d_mode(
              decode, seq_len, layout.allowed_attention.defined());
          result = (decode && s2d > 0)
                       ? run_2d_sparse_attention(
                             q, k, v, layout.attention_query_offset, s2d)
                       : transformer_attention(q,
                                               k,
                                               v,
                                               layout.allowed_attention,
                                               layout.attention_query_offset);
        }
      }
      if (output_fp8_) {
        auto [aq, as] = kernel::musa::dit_bhsd_to_fp8_per_row(result);
        return output_fp8_->forward_quantized(aq, as, batch, seq_len);
      }
      auto flattened = kernel::musa::dit_bhsd_to_bshd_bf16(result);
      return output_->forward(flattened);
    }
#endif
    const std::vector<int64_t> shape{batch, seq_len, heads_, head_dim_};
    auto qkv = projected.chunk(/*chunks=*/3, /*dim=*/-1);
    auto q = qkv[0].reshape(shape);
    auto k = qkv[1].reshape(shape);
    auto v = qkv[2].reshape(shape);
    // diffusers aligns normalized Q/K with V's dtype before applying RoPE.
    q = norm_q_->forward(q).to(v.scalar_type());
    k = norm_k_->forward(k).to(v.scalar_type());
#if defined(USE_MUSA)
    if (q.device().type() == torch::kPrivateUse1 &&
        q.scalar_type() == torch::kBFloat16 && q.size(0) == 1 &&
        q.size(-1) == 128) {
      std::tie(q, k) = kernel::musa::dit_interleaved_rope_bf16(
          q, k, layout.rope_cos, layout.rope_sin);
    } else
#endif
    {
      q = apply_rotary(q, layout);
      k = apply_rotary(k, layout);
    }
    q = q.transpose(1, 2);
    k = k.transpose(1, 2);
    v = v.transpose(1, 2);
    if (!decode && cache != nullptr) {
      write_prefix_buffer(cache->key, k.slice(2, 0, layout.prefix_tokens));
      write_prefix_buffer(cache->value, v.slice(2, 0, layout.prefix_tokens));
    }
    torch::Tensor result;
    if (sp != nullptr) {
      const auto& geometry = sp->layout();
      validate_ulysses_head_partition(heads_, geometry.size());
      const int64_t head_count = heads_ / geometry.size();
      const int64_t head_begin = geometry.rank() * head_count;
      const int64_t prefix = decode ? 0 : geometry.prefix_tokens();
      auto prefix_q =
          q.slice(2, 0, prefix).slice(1, head_begin, head_begin + head_count);
      torch::Tensor prefix_k, prefix_v;
      if (decode) {
        CHECK(cache != nullptr && cache->key.defined() &&
              cache->value.defined());
        prefix_k = cache->key.slice(1, head_begin, head_begin + head_count);
        prefix_v = cache->value.slice(1, head_begin, head_begin + head_count);
      } else {
        prefix_k =
            k.slice(2, 0, prefix).slice(1, head_begin, head_begin + head_count);
        prefix_v =
            v.slice(2, 0, prefix).slice(1, head_begin, head_begin + head_count);
      }
      auto target_q = sp->to_head_shard(q.slice(2, prefix));
      auto target_k = sp->to_head_shard(k.slice(2, prefix));
      auto target_v = sp->to_head_shard(v.slice(2, prefix));
      auto joint_q = decode ? target_q : torch::cat({prefix_q, target_q}, 2);
      auto joint_k = torch::cat({prefix_k, target_k}, 2);
      auto joint_v = torch::cat({prefix_v, target_v}, 2);
      auto head_output =
          transformer_attention(joint_q,
                                joint_k,
                                joint_v,
                                geometry.attention_mask(decode),
                                decode ? geometry.prefix_tokens() : 0);
      auto target_output = sp->to_sequence_shard(head_output.slice(2, prefix));
      if (decode) {
        result = target_output;
      } else {
        auto prefix_output =
            sp->gather_prefix_heads(head_output.slice(2, 0, prefix));
        result = torch::cat({prefix_output, target_output}, 2);
      }
    } else {
      if (decode) {
        CHECK(cache != nullptr && cache->key.defined() &&
              cache->value.defined());
        k = torch::cat({cache->key, k}, 2);
        v = torch::cat({cache->value, v}, 2);
      }
      result = transformer_attention(
          q, k, v, layout.allowed_attention, layout.attention_query_offset);
    }
    auto flattened = result.transpose(1, 2).reshape({batch, seq_len, heads_ * head_dim_});
#if defined(USE_MUSA)
    if (output_fp8_) {
      return output_fp8_->forward(flattened);
    }
#endif
    return output_->forward(flattened);
  }

  void load_state_dict(const StateDict& state_dict) {
#if defined(USE_MUSA)
    if (state_dict.has("to_q._weight_qdata")) {
      unregister_module("to_qkv");
      qkv_ = nullptr;
      qkv_fp8_ = register_module(
          "to_qkv",
          RowwiseFp8Projection(state_dict,
                               std::initializer_list<std::string_view>{
                                   "to_q.", "to_k.", "to_v."},
                               device_));
    } else
#endif
    {
      qkv_->load_state_dict(state_dict, {"to_q.", "to_k.", "to_v."});
    }
    norm_q_->load_state_dict(state_dict.get_dict_with_prefix("norm_q."));
    norm_k_->load_state_dict(state_dict.get_dict_with_prefix("norm_k."));
#if defined(USE_MUSA)
    if (state_dict.has("to_out.0._weight_qdata")) {
      unregister_module("to_out");
      output_ = nullptr;
      output_fp8_ = register_module(
          "to_out",
          RowwiseFp8Projection(
              state_dict,
              std::initializer_list<std::string_view>{"to_out.0."},
              device_));
    } else
#endif
    {
      output_->load_state_dict(state_dict.get_dict_with_prefix("to_out.0."));
    }
  }

  void verify_loaded_weights(const std::string& prefix) const {
#if defined(USE_MUSA)
    CHECK(qkv_ || qkv_fp8_);
    CHECK(output_ || output_fp8_);
#endif
    if (qkv_) {
      CHECK(qkv_->is_weight_loaded())
          << "weight is not loaded for " << prefix + "to_qkv.weight";
    }
    norm_q_->verify_loaded_weights(prefix + "norm_q.");
    norm_k_->verify_loaded_weights(prefix + "norm_k.");
    if (output_) {
      CHECK(output_->is_weight_loaded())
          << "weight is not loaded for " << prefix + "to_out.0.weight";
    }
  }

 private:
#if defined(USE_MUSA)
  enum class SpIpcMode { kAuto, kPull, kPush, kDirect, kOverlap, kZPull, kZPullDout };

  static bool sp_push_v2_enabled() {
    static const bool enabled = []() {
      const char* env = std::getenv("XLLM_DIT_SP_PUSH_V2");
      return !(env != nullptr && std::string_view(env) == "0");
    }();
    return enabled;
  }

  // 0 = fast (1cta_ZERO / Fused NOF+ZERO), 1 = safe (1cta_post stream-drain + 1-thr flushInv_byp).
  static int32_t sp_push_sync_mode() {
    static const int32_t mode = []() {
      const char* env = std::getenv("XLLM_DIT_SP_PUSH_SYNC");
      if (env != nullptr && std::string_view(env) == "safe") {
        return 1;
      }
      return 0;
    }();
    return mode;
  }

  static SpIpcMode sp_ipc_mode() {
    static const SpIpcMode mode = []() {
      const char* ov = std::getenv("XLLM_DIT_SP_IPC_OVERLAP");
      if (ov != nullptr && std::string_view(ov) == "1") {
        return SpIpcMode::kOverlap;
      }
      const char* env = std::getenv("XLLM_DIT_SP_IPC_MODE");
      if (env == nullptr || env[0] == '\0' || std::string_view(env) == "auto") {
        return SpIpcMode::kAuto;
      }
      if (std::string_view(env) == "zpull") {
        return SpIpcMode::kZPull;
      }
      if (std::string_view(env) == "zpull_dout") {
        return SpIpcMode::kZPullDout;
      }
      if (std::string_view(env) == "direct") {
        return SpIpcMode::kDirect;
      }
      if (std::string_view(env) == "pull") {
        return SpIpcMode::kPull;
      }
      if (std::string_view(env) == "push") {
        return SpIpcMode::kPush;
      }
      if (std::string_view(env) == "overlap") {
        return SpIpcMode::kOverlap;
      }
      return SpIpcMode::kAuto;
    }();
    return mode;
  }

  void ensure_zpull_qkv_weight(int64_t sp_size) {
    if (qkv_w_zpull_.defined() && qkv_w_zpull_sp_size_ == sp_size) {
      return;
    }
    const int64_t h_loc = heads_ / sp_size;
    const int64_t in_dim = full_dim_;
    const int64_t out_dim = heads_ * head_dim_;
    // Permute [3, sp_size, h_loc, head_dim, in_dim] -> [sp_size, 3, h_loc, head_dim, in_dim]
    auto w = qkv_->weight().view({3, sp_size, h_loc, head_dim_, in_dim});
    qkv_w_zpull_ =
        w.permute({1, 0, 2, 3, 4}).contiguous().view({3 * out_dim, in_dim});
    qkv_w_zpull_sp_size_ = sp_size;
  }

  torch::Tensor try_forward_sp_ipc_zpull(const torch::Tensor& input,
                                         const SequenceLayout& layout,
                                         PrefixLayerKV* cache,
                                         const UlyssesContext* sp,
                                         bool direct_out) {
    const auto& geometry = sp->layout();
    const int64_t sp_size = geometry.size();
    if (sp_size <= 1 || (heads_ % sp_size) != 0 || sp->group() == nullptr) {
      return {};
    }
    const auto* sp_ipc = sp->group()->sp_ipc_handle();
    const int64_t h_loc = heads_ / sp_size;
    const int64_t s_loc = geometry.shard_tokens();
    const int64_t s_tot = sp_size * s_loc;
    const int64_t prefix = geometry.prefix_tokens();
    const int64_t qkv_bytes = sp_size * 3 * h_loc * s_loc * head_dim_ * 2;
    const int64_t out_bytes = sp_size * h_loc * s_loc * head_dim_ * 2;
    constexpr int64_t kSlotQkvBytes = 60LL * 1024 * 1024;
    constexpr int64_t kSlotOutBytes = 20LL * 1024 * 1024;
    if (sp_ipc == nullptr || !sp_ipc->enabled ||
        sp_ipc->world_size != sp_size ||
        sp_ipc->total_staging_bytes < 160LL * 1024 * 1024 ||
        qkv_bytes > kSlotQkvBytes || out_bytes > kSlotOutBytes ||
        !sp_ipc_direct_allowed_tls() ||
        !layout.full_rope_cos.defined() ||
        layout.full_rope_cos.scalar_type() != torch::kFloat32) {
      return {};
    }
    ensure_zpull_qkv_weight(sp_size);
    const int32_t pair = (sp_ipc_direct_pair_tls()++) & 1;
    const int64_t qkv_base = pair ? (80LL * 1024 * 1024) : 0LL;
    const int64_t out_base = pair ? (140LL * 1024 * 1024) : (60LL * 1024 * 1024);
    const int32_t ph_qkv = pair ? 2 : 0;
    const int32_t ph_out = pair ? 3 : 1;

    auto* local_base = static_cast<uint8_t*>(sp_ipc->local_staging);
    const int64_t in_dim = full_dim_;
    const int64_t dim = heads_ * head_dim_;
    auto in_2d = input.contiguous().view({s_loc, in_dim});
    auto staging_2d = torch::from_blob(
        local_base + qkv_base, {s_loc, 3 * dim}, in_2d.options());
    at::mm_out(staging_2d, in_2d, qkv_w_zpull_.t());

    torch::Tensor& active_k = cache->key;
    torch::Tensor& active_v = cache->value;
    auto q_target = kernel::musa::dit_sp_ipc_zpull_qknorm_rope_unpack_bf16(
        sp_ipc->peer_staging,
        sp_ipc->peer_signals,
        sp_ipc->rank,
        sp_ipc->world_size,
        ph_qkv,
        qkv_base,
        s_loc,
        h_loc,
        norm_q_->weight(),
        norm_k_->weight(),
        layout.full_rope_cos,
        layout.full_rope_sin,
        active_k,
        active_v,
        /*kv_offset=*/prefix,
        static_cast<float>(norm_q_->eps()));

    const int32_t s2d = sparse_2d_mode(
        /*decode=*/true, s_tot, layout.allowed_attention.defined());
    auto head_output =
        (s2d > 0)
            ? run_2d_sparse_attention(q_target, active_k, active_v, prefix, s2d)
            : transformer_attention(q_target,
                                    active_k,
                                    active_v,
                                    layout.allowed_attention,
                                    prefix,
                                    /*is_causal=*/false);

    if (direct_out) {
      kernel::musa::dit_sp_attn_out_direct_push_bshd_bf16(
          head_output,
          sp_ipc->peer_staging,
          sp_ipc->rank,
          sp_ipc->world_size,
          out_base);
      kernel::musa::dit_sp_ipc_barrier_phase(
          sp_ipc->peer_signals,
          sp_ipc->rank,
          sp_ipc->world_size,
          ph_out,
          in_2d.device(),
          /*num_blocks=*/1);
      auto bshd_out = torch::from_blob(
          local_base + out_base, {1, s_loc, dim}, in_2d.options());
      return output_->forward(bshd_out);
    }

    kernel::musa::dit_sp_pack_attn_out_into_bf16(
        head_output, sp_size, local_base + out_base, kSlotOutBytes);
    auto bshd_out = kernel::musa::dit_sp_ipc_pull_attn_out_bshd_phase_bf16(
        sp_ipc->peer_staging,
        sp_ipc->peer_signals,
        sp_ipc->rank,
        sp_ipc->world_size,
        ph_out,
        out_base,
        s_loc,
        h_loc,
        in_2d.options());
    return output_->forward(bshd_out);
  }

  static int32_t sp_ipc_overlap_blocks() {
    static const int32_t blks = []() {
      const char* env = std::getenv("XLLM_DIT_SP_IPC_OVERLAP_BLOCKS");
      if (env == nullptr || env[0] == '\0') return 16;
      return std::max<int32_t>(1, std::min<int32_t>(60, std::atoi(env)));
    }();
    return blks;
  }

  static c10::musa::MUSAStream& shared_comm_stream(c10::DeviceIndex dev_idx) {
    static std::optional<c10::musa::MUSAStream> stream;
    if (!stream.has_value()) {
      stream.emplace(c10::musa::getStreamFromPool(/*isHighPriority=*/true, dev_idx));
    }
    return *stream;
  }

  void ensure_overlap_qkv_weights(int64_t sp_size) {
    if (qkv_w_g0_.defined() && qkv_w_g_sp_size_ == sp_size) {
      return;
    }
    const int64_t h_loc = heads_ / sp_size;
    const int64_t h_half = h_loc / 2;
    const int64_t in_dim = full_dim_;
    // qkv_->weight() is [3*heads*head_dim, in_dim] = [3, sp_size, h_loc, head_dim, in_dim]
    auto w = qkv_->weight().view({3, sp_size, h_loc, head_dim_, in_dim});
    qkv_w_g0_ = w.slice(2, 0, h_half)
                    .contiguous()
                    .view({3 * sp_size * h_half * head_dim_, in_dim});
    qkv_w_g1_ = w.slice(2, h_half, h_loc)
                    .contiguous()
                    .view({3 * sp_size * h_half * head_dim_, in_dim});
    qkv_w_g_sp_size_ = sp_size;
  }

  torch::Tensor try_forward_sp_ipc_overlap(const torch::Tensor& input,
                                           const SequenceLayout& layout,
                                           PrefixLayerKV* cache,
                                           const UlyssesContext* sp) {
    const auto& geometry = sp->layout();
    const int64_t sp_size = geometry.size();
    if (sp_size <= 1 || (heads_ % sp_size) != 0) {
      return {};
    }
    const int64_t h_loc = heads_ / sp_size;
    if ((h_loc % 2) != 0 || sp->group() == nullptr) {
      return {};
    }
    const auto* sp_ipc = sp->group()->sp_ipc_handle();
    const int64_t s_loc = geometry.shard_tokens();
    const int64_t s_tot = sp_size * s_loc;
    const int64_t h_half = h_loc / 2;
    const int64_t prefix = geometry.prefix_tokens();
    constexpr int64_t kOvSlotBytes = 32LL * 1024 * 1024;
    const int64_t grp_qkv_bytes = sp_size * 3 * h_half * s_loc * head_dim_ * 2;
    if (sp_ipc == nullptr || !sp_ipc->enabled ||
        sp_ipc->world_size != sp_size ||
        sp_ipc->total_staging_bytes < 4 * kOvSlotBytes ||
        grp_qkv_bytes > kOvSlotBytes ||
        layout.rope_cos.scalar_type() != torch::kFloat32) {
      return {};
    }
    if (sparse_2d_mode(/*decode=*/true, s_tot, layout.allowed_attention.defined()) > 0) {
      return {};
    }
    ensure_overlap_qkv_weights(sp_size);
    const float eps = static_cast<float>(norm_q_->eps());
    const int32_t blks = sp_ipc_overlap_blocks();
    const c10::DeviceIndex dev_idx = input.device().index();
    const auto comp_stream = c10::musa::getCurrentMUSAStream(dev_idx);
    const auto comm_stream = shared_comm_stream(dev_idx);
    void* comm_raw = static_cast<void*>(comm_stream.stream());
    auto* local_base = static_cast<uint8_t*>(sp_ipc->local_staging);

    // Pre-allocate all outputs on comp_stream BEFORE forking comm_stream (graph-safe!)
    auto q_g0 = torch::empty({1, h_half, s_tot, head_dim_}, input.options());
    auto q_g1 = torch::empty({1, h_half, s_tot, head_dim_}, input.options());
    auto bshd_out = torch::empty({1, s_loc, heads_ * head_dim_}, input.options());


    // 1) G0 QKV GEMM + pack -> slot 0
    auto proj_g0 = torch::nn::functional::linear(input, qkv_w_g0_).contiguous();
    kernel::musa::dit_fused_qkv_qknorm_rope_sp_pack_group_into_bf16(
        proj_g0, norm_q_->weight(), norm_k_->weight(),
        layout.rope_cos, layout.rope_sin, sp_size, h_half, eps,
        local_base + 0 * kOvSlotBytes, kOvSlotBytes);
    ev_q0_.record(comp_stream);

    // Overlap #1: S_comm pulls G0 QKV (phase 0) while S_comp runs G1 QKV GEMM + pack
    ev_q0_.block(comm_stream);
    kernel::musa::dit_sp_ipc_pull_unpack_qkv_group_bf16(
        sp_ipc->peer_staging, sp_ipc->peer_signals, sp_ipc->rank, sp_ipc->world_size,
        /*phase=*/0, /*slot_offset=*/0 * kOvSlotBytes, s_loc, h_half, /*h_offset=*/0,
        q_g0, cache->key, cache->value, /*kv_offset=*/prefix, blks, comm_raw);
    ev_g0_kv_.record(comm_stream);

    auto proj_g1 = torch::nn::functional::linear(input, qkv_w_g1_).contiguous();
    kernel::musa::dit_fused_qkv_qknorm_rope_sp_pack_group_into_bf16(
        proj_g1, norm_q_->weight(), norm_k_->weight(),
        layout.rope_cos, layout.rope_sin, sp_size, h_half, eps,
        local_base + 1 * kOvSlotBytes, kOvSlotBytes);
    ev_q1_.record(comp_stream);

    // Overlap #2: S_comp runs G0 FA while S_comm pulls G1 QKV (phase 1)
    ev_q1_.block(comm_stream);
    kernel::musa::dit_sp_ipc_pull_unpack_qkv_group_bf16(
        sp_ipc->peer_staging, sp_ipc->peer_signals, sp_ipc->rank, sp_ipc->world_size,
        /*phase=*/1, /*slot_offset=*/1 * kOvSlotBytes, s_loc, h_half, /*h_offset=*/h_half,
        q_g1, cache->key, cache->value, /*kv_offset=*/prefix, blks, comm_raw);
    ev_g1_kv_.record(comm_stream);

    ev_g0_kv_.block(comp_stream);
    auto out_g0 = transformer_attention(
        q_g0,
        cache->key.slice(1, 0, h_half),
        cache->value.slice(1, 0, h_half),
        layout.allowed_attention,
        prefix,
        /*is_causal=*/false);
    kernel::musa::dit_sp_pack_attn_out_group_into_bf16(
        out_g0, sp_size, local_base + 2 * kOvSlotBytes, kOvSlotBytes);
    ev_g0_fa_.record(comp_stream);

    // Overlap #3: S_comp runs G1 FA while S_comm pulls G0 AttnOut (phase 2)
    ev_g0_fa_.block(comm_stream);
    kernel::musa::dit_sp_ipc_pull_attn_out_group_bshd_bf16(
        sp_ipc->peer_staging, sp_ipc->peer_signals, sp_ipc->rank, sp_ipc->world_size,
        /*phase=*/2, /*slot_offset=*/2 * kOvSlotBytes, s_loc, h_loc, h_half, /*h_offset=*/0,
        bshd_out, blks, comm_raw);

    ev_g1_kv_.block(comp_stream);
    auto out_g1 = transformer_attention(
        q_g1,
        cache->key.slice(1, h_half, h_loc),
        cache->value.slice(1, h_half, h_loc),
        layout.allowed_attention,
        prefix,
        /*is_causal=*/false);
    kernel::musa::dit_sp_pack_attn_out_group_into_bf16(
        out_g1, sp_size, local_base + 3 * kOvSlotBytes, kOvSlotBytes);
    ev_g1_fa_.record(comp_stream);

    // Final G1 AttnOut pull (phase 3) + join back to comp_stream before to_out
    ev_g1_fa_.block(comm_stream);
    kernel::musa::dit_sp_ipc_pull_attn_out_group_bshd_bf16(
        sp_ipc->peer_staging, sp_ipc->peer_signals, sp_ipc->rank, sp_ipc->world_size,
        /*phase=*/3, /*slot_offset=*/3 * kOvSlotBytes, s_loc, h_loc, h_half, /*h_offset=*/h_half,
        bshd_out, blks, comm_raw);
    ev_g1_out_.record(comm_stream);
    ev_g1_out_.block(comp_stream);
    return output_->forward(bshd_out);
  }

  static std::pair<int64_t, int64_t> parse_block_range(const char* env,
                                                       int64_t def_lo,
                                                       int64_t def_hi) {
    if (env == nullptr || env[0] == '\0') {
      return {def_lo, def_hi};
    }
    std::string str(env);
    auto comma = str.find(',');
    if (comma == std::string::npos) {
      return {def_lo, def_hi};
    }
    return {std::stoll(str.substr(0, comma)),
            std::stoll(str.substr(comma + 1))};
  }

 public:
  static int64_t& current_decode_step_tls() {
    thread_local int64_t step = 1;
    return step;
  }

  static int32_t& sp_ipc_direct_pair_tls() {
    thread_local int32_t pair = 0;
    return pair;
  }

  static bool& sp_ipc_direct_allowed_tls() {
    thread_local bool allowed = false;
    return allowed;
  }

  static int64_t sparse_2d_start_step() {
    static const int64_t st = []() -> int64_t {
      const char* env = std::getenv("QWEN_IMAGE21_2D_SPARSE_START_STEP");
      if (env == nullptr || env[0] == '\0') return 1;
      return std::max<int64_t>(1, std::stoll(env));
    }();
    return st;
  }

  static int64_t min_dense_warmup_end_step() {
    int64_t end_step = 1;
    const char* s2d = std::getenv("QWEN_IMAGE21_2D_SPARSE_ATTN");
    if (s2d != nullptr && std::atoi(s2d) > 0) {
      end_step = std::max(end_step, sparse_2d_start_step());
    }
    return end_step;
  }

 private:

  int32_t sparse_2d_mode(bool decode, int64_t target_tokens, bool has_mask) const {
    if (target_tokens != 16384 || has_mask) {
      return 0;
    }
    static const int32_t mode = []() -> int32_t {
      const char* env = std::getenv("QWEN_IMAGE21_2D_SPARSE_ATTN");
      if (env == nullptr || env[0] == '\0') return 0;
      return static_cast<int32_t>(std::atoi(env));
    }();
    if (mode <= 0) {
      return 0;
    }
    if (decode) {
      if (current_decode_step_tls() < sparse_2d_start_step()) {
        return 0;
      }
      static const auto range = parse_block_range(
          std::getenv("QWEN_IMAGE21_2D_SPARSE_BLOCKS"), 2, 29);
      return (layer_index_ >= range.first && layer_index_ <= range.second)
                 ? mode
                 : 0;
    }
    static const auto s0_range = parse_block_range(
        std::getenv("QWEN_IMAGE21_2D_SPARSE_STEP0_BLOCKS"), 999, -1);
    return (layer_index_ >= s0_range.first && layer_index_ <= s0_range.second)
               ? mode
               : 0;
  }

  template <typename Fn>
  static auto invoke_flash_musa_sdpa_impl(
      Fn fn,
      const torch::Tensor& q,
      const torch::Tensor& k,
      const torch::Tensor& v,
      double scale,
      int) -> decltype(fn(q, k, v, std::nullopt, 0.0, false, false, scale)) {
    // torch_musa >= 2.9.1 (8 args: ..., bool is_causal, bool return_debug_mask, scale)
    return fn(q, k, v, std::nullopt, 0.0, false, /*return_debug_mask=*/false, scale);
  }

  template <typename Fn>
  static auto invoke_flash_musa_sdpa_impl(
      Fn fn,
      const torch::Tensor& q,
      const torch::Tensor& k,
      const torch::Tensor& v,
      double scale,
      long) -> decltype(fn(q, k, v, std::nullopt, 0.0, false, scale)) {
    // torch_musa 2.9.0 (7 args: ..., bool is_causal, scale)
    return fn(q, k, v, std::nullopt, 0.0, false, scale);
  }

  static torch::Tensor run_2d_sparse_attention(const torch::Tensor& q_target,
                                               const torch::Tensor& k_cache,
                                               const torch::Tensor& v_cache,
                                               int64_t prefix,
                                               int32_t mode) {
    if (mode == 10 || mode == 11) {
      auto [q_t, k_loc, v_loc, k_glb, v_glb] =
          kernel::musa::dit_2d_sparse_pack_qkv_split_bf16(
              q_target, k_cache, v_cache, prefix, mode);
      const double scale = 1.0 / std::sqrt(static_cast<double>(q_t.size(-1)));
      auto sdpa_fn = [](auto&&... args)
          -> decltype(at::_scaled_dot_product_attention_flash_musa(
              std::forward<decltype(args)>(args)...)) {
        return at::_scaled_dot_product_attention_flash_musa(
            std::forward<decltype(args)>(args)...);
      };
      auto res_loc = invoke_flash_musa_sdpa_impl(sdpa_fn, q_t, k_loc, v_loc, scale, 0);
      auto res_glb = invoke_flash_musa_sdpa_impl(sdpa_fn, q_t, k_glb, v_glb, scale, 0);
      const float glb_bias =
          (mode == 11) ? std::log(4.0f) : std::log(16.0f);
      return kernel::musa::dit_2d_sparse_lse_merge_unpack_out_bf16(
          std::get<0>(res_loc),
          std::get<1>(res_loc),
          std::get<0>(res_glb),
          std::get<1>(res_glb),
          glb_bias);
    }
    if (mode == 1) {
      auto [k_pool, v_pool] =
          kernel::musa::dit_2d_pool2x2_kv_bf16(k_cache, v_cache, prefix);
      return transformer_attention(
          q_target, k_pool, v_pool, torch::Tensor{}, prefix, /*is_causal=*/false);
    }
    auto [q_t, k_t, v_t] = kernel::musa::dit_2d_sparse_pack_qkv_bf16(
        q_target, k_cache, v_cache, prefix, mode);
    auto out_t = transformer_attention(
        q_t, k_t, v_t, torch::Tensor{}, prefix, /*is_causal=*/false);
    return kernel::musa::dit_2d_sparse_unpack_out_bf16(out_t);
  }
#endif

  int64_t layer_index_ = 0;
  int64_t heads_ = 0, head_dim_ = 0, full_dim_ = 0;
  layer::ColumnParallelLinear qkv_{nullptr};
  RmsNorm norm_q_{nullptr}, norm_k_{nullptr};
  layer::RowParallelLinear output_{nullptr};
#if defined(USE_MUSA)
  torch::Device device_;
  RowwiseFp8Projection qkv_fp8_{nullptr}, output_fp8_{nullptr};
  torch::Tensor qkv_w_g0_, qkv_w_g1_, qkv_w_zpull_;
  int64_t qkv_w_g_sp_size_ = 0;
  int64_t qkv_w_zpull_sp_size_ = 0;
  at::musa::MUSAEvent ev_q0_, ev_q1_, ev_g0_kv_, ev_g1_kv_, ev_g0_fa_, ev_g1_fa_, ev_g1_out_;
#endif
};
TORCH_MODULE(Attention);

class SwiGluImpl final : public torch::nn::Module {
 public:
  SwiGluImpl(int64_t dim,
             int64_t hidden,
             ProcessGroup* process_group,
             const torch::TensorOptions& options)
#if defined(USE_MUSA)
      : device_(options.device())
#endif
  {
    // npu_swiglu applies SiLU to the first half: [gate_layer, proj].
    gate_up_ =
        register_module("gate_up",
                        layer::ColumnParallelLinear(dim,
                                                    2 * hidden,
                                                    /*bias=*/false,
                                                    /*gather_output=*/false,
                                                    QuantArgs{},
                                                    process_group,
                                                    options));
    output_ = register_module(
        "out",
        layer::RowParallelLinear(hidden,
                                 dim,
                                 /*bias=*/false,
                                 /*input_is_parallelized=*/true,
                                 /*enable_result_reduction=*/true,
                                 QuantArgs{},
                                 process_group,
                                 options));
  }
  torch::Tensor forward(const torch::Tensor& input) {
    torch::Tensor projected;
#if defined(USE_MUSA)
    if (gate_up_fp8_) {
      projected = gate_up_fp8_->forward(input);
    } else
#endif
    {
      projected = gate_up_->forward(input);
    }
    return forward_from_projected(projected);
  }

  bool uses_fp8_gate_up() const {
#if defined(USE_MUSA)
    return static_cast<bool>(gate_up_fp8_);
#else
    return false;
#endif
  }

#if defined(USE_MUSA)
  torch::Tensor forward_quantized(const torch::Tensor& quantized,
                                  const torch::Tensor& scales,
                                  int64_t batch,
                                  int64_t seq_len) {
    CHECK(gate_up_fp8_);
    return forward_from_projected(
        gate_up_fp8_->forward_quantized(quantized, scales, batch, seq_len));
  }
#endif

  torch::Tensor forward_from_projected(const torch::Tensor& projected) {
#if defined(USE_MUSA)
    if (output_fp8_) {
      return output_fp8_->forward(projected, /*swiglu=*/true);
    }
#endif
#if defined(USE_NPU)
    return output_->forward(
        kernel::npu::active(projected, /*act_mode=*/"swiglu"));
#elif defined(USE_MUSA)
    if (projected.device().type() == torch::kPrivateUse1 &&
        projected.scalar_type() == torch::kBFloat16) {
      if (projected.size(-1) % 16 == 0) {
        return output_->forward(kernel::musa::dit_swiglu_bf16(projected));
      }
      auto act = at::swish_glu(projected.flatten(0, 1).contiguous())
                     .view({projected.size(0), projected.size(1), -1});
      return output_->forward(act);
    }
    auto parts = projected.chunk(/*chunks=*/2, /*dim=*/-1);
    return output_->forward(torch::silu(parts[0]) * parts[1]);
#else
    auto parts = projected.chunk(/*chunks=*/2, /*dim=*/-1);
    return output_->forward(torch::silu(parts[0]) * parts[1]);
#endif
  }

  void load_state_dict(const StateDict& state_dict) {
#if defined(USE_MUSA)
    if (state_dict.has("gate_layer._weight_qdata")) {
      unregister_module("gate_up");
      gate_up_ = nullptr;
      gate_up_fp8_ = register_module(
          "gate_up",
          RowwiseFp8Projection(
              state_dict,
              std::initializer_list<std::string_view>{"gate_layer.", "proj."},
              device_));
    } else
#endif
    {
      gate_up_->load_state_dict(state_dict, {"gate_layer.", "proj."});
    }
#if defined(USE_MUSA)
    if (state_dict.has("out._weight_qdata")) {
      unregister_module("out");
      output_ = nullptr;
      output_fp8_ = register_module(
          "out",
          RowwiseFp8Projection(state_dict,
                               std::initializer_list<std::string_view>{"out."},
                               device_));
    } else
#endif
    {
      output_->load_state_dict(state_dict.get_dict_with_prefix("out."));
    }
  }

  void verify_loaded_weights(const std::string& prefix) const {
#if defined(USE_MUSA)
    CHECK(gate_up_ || gate_up_fp8_);
    CHECK(output_ || output_fp8_);
#endif
    if (gate_up_) {
      CHECK(gate_up_->is_weight_loaded())
          << "weight is not loaded for " << prefix + "gate_up.weight";
    }
    if (output_) {
      CHECK(output_->is_weight_loaded())
          << "weight is not loaded for " << prefix + "out.weight";
    }
  }

 private:
  layer::ColumnParallelLinear gate_up_{nullptr};
  layer::RowParallelLinear output_{nullptr};
#if defined(USE_MUSA)
  torch::Device device_;
  RowwiseFp8Projection gate_up_fp8_{nullptr}, output_fp8_{nullptr};
#endif
};
TORCH_MODULE(SwiGlu);

inline torch::Tensor select_modulation(const torch::Tensor& parameters,
                                       const torch::Tensor& target_mask,
                                       bool causal_condition,
                                       bool decode = false) {
  if (!causal_condition) {
    return parameters.unsqueeze(1);
  }
  CHECK_EQ(parameters.size(0), 2);  // batch=1 plus the t=0 row
  if (decode) {
    // Cached decode contains only target rows, including SP padding. Keep
    // [1,1,D] for broadcasting instead of materializing [1,local_tokens,D].
    return parameters.slice(0, 0, 1).unsqueeze(1);
  }
  return torch::where(target_mask.reshape({1, -1, 1}),
                      parameters.slice(0, 0, 1).unsqueeze(1),
                      parameters.slice(0, 1, 2).unsqueeze(1));
}

struct BlockModulation {
  torch::Tensor scale1;
  torch::Tensor gate1_tanh;
  torch::Tensor scale2;
  torch::Tensor gate2_tanh;
};

// Shared by all blocks in one step/CFG branch, never retained across steps.
inline BlockModulation prepare_block_modulation(const torch::Tensor& modulation,
                                                const SequenceLayout& layout,
                                                bool causal_condition,
                                                bool decode) {
  auto parts = modulation.chunk(4, -1);
  auto scale1 =
      select_modulation(parts[0], layout.target_mask, causal_condition, decode);
  auto gate1 =
      select_modulation(parts[1], layout.target_mask, causal_condition, decode);
  auto scale2 =
      select_modulation(parts[2], layout.target_mask, causal_condition, decode);
  auto gate2 =
      select_modulation(parts[3], layout.target_mask, causal_condition, decode);
  // AdaLayerNorm adds one internally; keep the selected scales unmodified.
  return {scale1, gate1.tanh(), scale2, gate2.tanh()};
}

inline torch::Tensor apply_adaptive_layer_norm(
    layer::AdaLayerNorm& norm,
    const torch::Tensor& hidden,
    const torch::Tensor& scale,
    const torch::Tensor& zero_shift) {
#if defined(USE_NPU)
  return norm->forward(hidden, scale, zero_shift);
#else
  return torch::nn::functional::layer_norm(
             hidden,
             torch::nn::functional::LayerNormFuncOptions({hidden.size(-1)})
                 .eps(norm->eps())) *
         (1 + scale);
#endif
}

class TransformerBlockImpl final : public torch::nn::Module {
 public:
  TransformerBlockImpl(const QwenImage21TransformerConfig& config,
                       ProcessGroup* process_group,
                       const torch::TensorOptions& options)
      : dim_(config.num_heads * config.head_dim) {
    norm1_ = register_module(
        "norm1",
        layer::AdaLayerNorm(
            dim_, config.eps, /*elementwise_affine=*/false, options));
    norm2_ = register_module(
        "norm2",
        layer::AdaLayerNorm(
            dim_, config.eps, /*elementwise_affine=*/false, options));
    attention_ = register_module("attn",
                                 Attention(config.num_heads,
                                           config.head_dim,
                                           config.eps,
                                           process_group,
                                           options));
    mlp_ = register_module(
        "img_mlp",
        SwiGlu(dim_, dim_ * config.mlp_ratio, process_group, options));
  }
  torch::Tensor forward(torch::Tensor hidden,
                        const BlockModulation& modulation,
                        const SequenceLayout& layout,
                        const torch::Tensor& zero_shift,
                        PrefixLayerKV* cache = nullptr,
                        bool decode = false,
                        const UlyssesContext* sp = nullptr) {
    auto normalized = apply_adaptive_layer_norm(
        norm1_, hidden, modulation.scale1, zero_shift);
    hidden =
        hidden + modulation.gate1_tanh *
                     attention_->forward(normalized, layout, cache, decode, sp);
    normalized = apply_adaptive_layer_norm(
        norm2_, hidden, modulation.scale2, zero_shift);
    hidden = hidden + modulation.gate2_tanh * mlp_->forward(normalized);
    return hidden.scalar_type() == torch::kFloat16 ? hidden.clamp(-65504, 65504)
                                                   : hidden;
  }

  void load_state_dict(const StateDict& state_dict) {
    attention_->load_state_dict(state_dict.get_dict_with_prefix("attn."));
    mlp_->load_state_dict(state_dict.get_dict_with_prefix("img_mlp."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    attention_->verify_loaded_weights(prefix + "attn.");
    mlp_->verify_loaded_weights(prefix + "img_mlp.");
  }

  bool uses_fp8() const {
    return attention_->uses_fp8_qkv() && mlp_->uses_fp8_gate_up();
  }
  double norm_eps() const { return norm1_->eps(); }
  Attention& attention() { return attention_; }
  SwiGlu& mlp() { return mlp_; }

 private:
  int64_t dim_;
  layer::AdaLayerNorm norm1_{nullptr}, norm2_{nullptr};
  Attention attention_{nullptr};
  SwiGlu mlp_{nullptr};
};
TORCH_MODULE(TransformerBlock);

class OutputNormImpl final : public torch::nn::Module {
 public:
  OutputNormImpl(int64_t dim,
                 double eps,
                 bool causal_condition,
                 const torch::TensorOptions& options)
      : causal_condition_(causal_condition) {
    norm_ = register_module(
        "norm",
        layer::AdaLayerNorm(dim, eps, /*elementwise_affine=*/false, options));
    linear_ = register_module(
        "linear", layer::AddMatmul(dim, dim, /*with_bias=*/false, options));
  }
  torch::Tensor compute_scale(const torch::Tensor& time,
                              const SequenceLayout& layout,
                              bool decode = false) {
    return select_modulation(linear_->forward(torch::silu(time)),
                             layout.target_mask,
                             causal_condition_,
                             decode);
  }
  double eps() const { return norm_->eps(); }

  torch::Tensor forward(const torch::Tensor& hidden,
                        const torch::Tensor& time,
                        const SequenceLayout& layout,
                        const torch::Tensor& zero_shift,
                        bool decode = false) {
    // Output scale has its own weights; only the target-row selection is shared
    // with block modulation during cached decode.
    auto scale = compute_scale(time, layout, decode);
    return apply_adaptive_layer_norm(norm_, hidden, scale, zero_shift);
  }

  void load_state_dict(const StateDict& state_dict) {
    linear_->load_state_dict(state_dict.get_dict_with_prefix("linear."));
  }

  void verify_loaded_weights(const std::string& prefix) const {
    linear_->verify_loaded_weights(prefix + "linear.");
  }

 private:
  bool causal_condition_;
  layer::AdaLayerNorm norm_{nullptr};
  layer::AddMatmul linear_{nullptr};
};
TORCH_MODULE(OutputNorm);

}  // namespace qwen_image_21

// Component-only implementation. The pipeline owns preprocessing, scheduler,
// CFG, device movement and per-request layouts; no VLM is constructed here.
class QwenImage21Transformer2DModelImpl final : public torch::nn::Module {
 public:
  QwenImage21Transformer2DModelImpl(
      QwenImage21TransformerConfig config,
      ProcessGroup* process_group,
      const torch::TensorOptions& options =
          torch::TensorOptions().dtype(torch::kFloat32))
      : config_(std::move(config)) {
    CHECK(process_group != nullptr)
        << "QwenImage21 Transformer requires a TP process group";
    tp_size_ = process_group->world_size();
    CHECK_GT(tp_size_, 0) << "QwenImage21 Transformer tp_size must be positive";
    CHECK_EQ(config_.patch_size, 1);
    CHECK_GT(config_.num_heads, 0);
    CHECK_EQ(config_.num_heads % tp_size_, 0)
        << "QwenImage21 Transformer requires num_heads divisible by tp_size: "
        << config_.num_heads << " vs " << tp_size_;
    CHECK_GT(config_.num_layers, 0);
    CHECK_GT(config_.mlp_ratio, 0);
    CHECK_GT(config_.eps, 0);
    CHECK_EQ(std::accumulate(config_.axes_dims_rope.begin(),
                             config_.axes_dims_rope.end(),
                             int64_t{0}),
             config_.head_dim);
    const int64_t dim = config_.num_heads * config_.head_dim;
    CHECK_EQ((dim * config_.mlp_ratio) % tp_size_, 0)
        << "QwenImage21 Transformer requires mlp hidden divisible by tp_size";
    image_in_ = register_module(
        "img_in",
        layer::AddMatmul(
            config_.in_channels, dim, /*with_bias=*/false, options));
    text_in_ =
        register_module("txt_in",
                        qwen_image_21::TextProjection(
                            config_.context_in_dim, dim, config_.eps, options));
    time_ = register_module("time_text_embed",
                            qwen_image_21::TimeProjection(dim, options));
    modulation_ = register_module(
        "modulation",
        torch::nn::Sequential(
            torch::nn::SiLU(),
            layer::AddMatmul(dim, 4 * dim, /*with_bias=*/false, options)));
    blocks_ = register_module("transformer_blocks", torch::nn::ModuleList());
    for (int64_t i = 0; i < config_.num_layers; ++i) {
      auto blk =
          qwen_image_21::TransformerBlock(config_, process_group, options);
      blk->attention()->set_layer_index(i);
      blocks_->push_back(std::move(blk));
    }
    norm_ = register_module(
        "norm_out",
        qwen_image_21::OutputNorm(
            dim, config_.eps, config_.causal_condition, options));
    output_ = register_module(
        "proj_out",
        layer::AddMatmul(
            dim, config_.out_channels, /*with_bias=*/false, options));
  }

  qwen_image_21::SequenceLayout prepare_layout(
      const torch::Tensor& image_pad_mask,
      const torch::Tensor& prompt_mask,
      const std::vector<qwen_image_21::ImageShape>& shapes,
      const torch::Device& device) const {
    return qwen_image_21::prepare_sequence_layout(image_pad_mask,
                                                  prompt_mask,
                                                  shapes,
                                                  config_.axes_dims_rope,
                                                  device,
                                                  config_.causal_block);
  }

  // Prefill/uncached: hidden is [condition latents, target latents]. Cached
  // decode: hidden contains only the target. The same branch layout and prompt
  // tensor must be supplied throughout the request. Return target noise only.
  torch::Tensor forward(const torch::Tensor& hidden,
                        const torch::Tensor& encoder_hidden,
                        const torch::Tensor& timestep,
                        const qwen_image_21::SequenceLayout& layout,
                        qwen_image_21::PrefixKVCache* cache = nullptr,
                        const qwen_image_21::UlyssesContext* sp = nullptr,
                        qwen_image_21::RequestTaylorSeer* taylorseer = nullptr,
                        int64_t step_id = 0,
                        bool sp_sharded_io = false) {
#if defined(USE_NPU) || defined(USE_MUSA)
    CHECK(hidden.device().type() == torch::kPrivateUse1)
        << "QwenImage21 Transformer requires accelerator inputs";
#endif
    CHECK_EQ(hidden.dim(), 3);
    CHECK_EQ(hidden.size(0), 1);
    CHECK_EQ(hidden.size(2), config_.in_channels);
    CHECK_EQ(encoder_hidden.dim(), 3);
    CHECK_EQ(encoder_hidden.size(0), 1);
    CHECK_EQ(encoder_hidden.size(1), layout.prompt_tokens);
    CHECK_EQ(encoder_hidden.size(2), config_.context_in_dim);
    CHECK_EQ(timestep.numel(), 1);
    CHECK(hidden.device() == encoder_hidden.device());
    CHECK(hidden.device() == layout.source_indices.device());
    if (sp != nullptr) {
      qwen_image_21::validate_ulysses_head_partition(
          config_.num_heads / tp_size_, sp->layout().size());
    }
    if (cache != nullptr) {
      CHECK(config_.causal_condition && config_.causal_block)
          << "Prefix KV cache requires causal_condition and causal_block";
      CHECK_EQ(cache->num_layers(), config_.num_layers);
      cache->bind(layout, encoder_hidden);
    }
    const bool decode = cache != nullptr && cache->ready();
    if (sp != nullptr) {
      sp->layout().validate(layout);
      if (cache != nullptr && !cache->sp_bound()) {
        cache->bind_sp(sp->layout());
      }
    }
    const bool use_sharded_io = decode && sp != nullptr && sp_sharded_io;
    CHECK_EQ(hidden.size(1),
             use_sharded_io
                 ? sp->layout().shard_tokens()
                 : (decode ? layout.target_tokens
                           : layout.image_positions.numel()));
    const auto& active_layout =
        sp != nullptr
            ? (decode && cache != nullptr ? cache->sp_decode_layout()
                                          : sp->layout().local(decode))
            : (decode ? cache->decode_layout() : layout);
    torch::Tensor joint;
    if (decode) {
      // No text projection, condition-image projection, or prefix FFN work.
      joint = image_in_->forward(
          (sp != nullptr && !use_sharded_io) ? sp->layout().shard(hidden, 1)
                                             : hidden);
    } else {
      auto text = text_in_->forward(encoder_hidden);
      joint =
          torch::cat({text,
                      torch::zeros({1, layout.target_tokens / 4, text.size(2)},
                                   text.options())},
                     1)
              .index_select(1, layout.source_indices);
      joint.index_copy_(1, layout.image_positions, image_in_->forward(hidden));
      if (sp != nullptr) {
        joint = sp->layout().split_joint(joint);
      }
    }
    auto t = timestep.to(hidden.options()).reshape({1});
    if (config_.causal_condition) {
      t = torch::cat({t, torch::zeros_like(t)});
    }
    auto time = time_->forward(t, joint);
    auto modulation = modulation_->forward(time);
    // Reuse one materialized zero shift for all blocks and the final norm.
    // Match token-wise prefill scales; keep decode modulation broadcastable.
    torch::Tensor zero_shift;
#if defined(USE_NPU)
    const int64_t modulation_tokens =
        config_.causal_condition && !decode ? joint.size(1) : 1;
    zero_shift = torch::zeros({joint.size(0), modulation_tokens, joint.size(2)},
                              joint.options());
#endif
    bool approximate = false;
    if (taylorseer != nullptr) {
      taylorseer->bind(layout.source_indices, encoder_hidden);
      approximate = taylorseer->begin_step(
          step_id, /*prefix_prefill=*/cache != nullptr && !decode);
    }
    torch::Tensor normalized;
    if (approximate) {
      joint = taylorseer->predict(joint);
#if defined(USE_MUSA)
      if (joint.device().type() == torch::kPrivateUse1 &&
          joint.scalar_type() == torch::kBFloat16 && joint.size(2) == 4096) {
        auto out_scale = norm_->compute_scale(time, active_layout, decode);
        normalized = kernel::musa::dit_adaln_bf16(
            joint.contiguous(), out_scale, static_cast<float>(norm_->eps()));
      } else
#endif
      {
        normalized =
            norm_->forward(joint, time, active_layout, zero_shift, decode);
      }
    } else {
      const auto block_modulation = qwen_image_21::prepare_block_modulation(
          modulation, active_layout, config_.causal_condition, decode);
#if defined(USE_MUSA)
      if (joint.device().type() == torch::kPrivateUse1 &&
          joint.scalar_type() == torch::kBFloat16 && joint.size(2) == 4096 &&
          config_.num_layers > 0) {
        joint = joint.contiguous();
        const int64_t batch = joint.size(0);
        const int64_t seq_len = joint.size(1);
        const float eps = static_cast<float>(config_.eps);
        const auto out_scale = norm_->compute_scale(time, active_layout, decode);
        const bool fp8_blocks = all_blocks_fp8_;
        if (fp8_blocks) {
          qwen_image_21::AttentionImpl::sp_ipc_direct_pair_tls() = 0;
          qwen_image_21::AttentionImpl::sp_ipc_direct_allowed_tls() =
              decode && ((config_.num_layers % 2) == 0);
          auto [q_in, s_in] = kernel::musa::dit_adaln_fp8(
              joint, block_modulation.scale1, eps);
          for (int64_t index = 0; index < config_.num_layers; ++index) {
            auto& block =
                blocks_->at<qwen_image_21::TransformerBlockImpl>(index);
            auto* layer_cache =
                cache == nullptr ? nullptr : &cache->layer(index);
            auto attn_out = block.attention()->forward_quantized(
                q_in, s_in, batch, seq_len, active_layout, layer_cache, decode, sp);
            auto [mq, ms] = kernel::musa::dit_gated_add_adaln_fp8(
                joint,
                attn_out,
                block_modulation.gate1_tanh,
                block_modulation.scale2,
                eps);
            auto mlp_out = block.mlp()->forward_quantized(mq, ms, batch, seq_len);
            if (index + 1 < config_.num_layers) {
              std::tie(q_in, s_in) = kernel::musa::dit_gated_add_adaln_fp8(
                  joint,
                  mlp_out,
                  block_modulation.gate2_tanh,
                  block_modulation.scale1,
                  eps);
            } else {
              normalized = kernel::musa::dit_gated_add_adaln_bf16(
                  joint,
                  mlp_out,
                  block_modulation.gate2_tanh,
                  out_scale,
                  static_cast<float>(norm_->eps()));
            }
          }
        } else {
          qwen_image_21::AttentionImpl::sp_ipc_direct_pair_tls() = 0;
          qwen_image_21::AttentionImpl::sp_ipc_direct_allowed_tls() =
              decode && ((config_.num_layers % 2) == 0);
          auto norm_in = kernel::musa::dit_adaln_bf16(
              joint, block_modulation.scale1, eps);
          for (int64_t index = 0; index < config_.num_layers; ++index) {
            auto& block =
                blocks_->at<qwen_image_21::TransformerBlockImpl>(index);
            auto* layer_cache =
                cache == nullptr ? nullptr : &cache->layer(index);
            auto attn_out = block.attention()->forward(
                norm_in, active_layout, layer_cache, decode, sp);
            auto mlp_in = kernel::musa::dit_gated_add_adaln_bf16(
                joint,
                attn_out,
                block_modulation.gate1_tanh,
                block_modulation.scale2,
                eps);
            auto mlp_out = block.mlp()->forward(mlp_in);
            if (index + 1 < config_.num_layers) {
              norm_in = kernel::musa::dit_gated_add_adaln_bf16(
                  joint,
                  mlp_out,
                  block_modulation.gate2_tanh,
                  block_modulation.scale1,
                  eps);
            } else {
              normalized = kernel::musa::dit_gated_add_adaln_bf16(
                  joint,
                  mlp_out,
                  block_modulation.gate2_tanh,
                  out_scale,
                  static_cast<float>(norm_->eps()));
            }
          }
        }
      } else
#endif
      {
        for (int64_t index = 0; index < config_.num_layers; ++index) {
          auto* layer_cache = cache == nullptr ? nullptr : &cache->layer(index);
          joint = blocks_->at<qwen_image_21::TransformerBlockImpl>(index).forward(
              std::move(joint),
              block_modulation,
              active_layout,
              zero_shift,
              layer_cache,
              decode,
              sp);
        }
        normalized =
            norm_->forward(joint, time, active_layout, zero_shift, decode);
      }
      if (taylorseer != nullptr) {
        taylorseer->record(joint);
      }
    }
    auto result =
        output_->forward(normalized.slice(1, active_layout.prefix_tokens));
    if (cache != nullptr && !decode) {
      cache->mark_ready(layout.prefix_tokens);
    }
    return (sp != nullptr && !use_sharded_io) ? sp->gather_target(result)
                                              : result;
  }

#if defined(USE_MUSA)
  // Decode-only full step returning {pre_norm_joint, noise_output} for
  // per-branch MUSA graph capture (used by cfg_size=2 and TaylorSeer).
  std::pair<torch::Tensor, torch::Tensor> forward_decode_full_with_joint(
      const torch::Tensor& hidden,
      const torch::Tensor& encoder_hidden,
      const torch::Tensor& timestep,
      const qwen_image_21::SequenceLayout& layout,
      qwen_image_21::PrefixKVCache* cache,
      const qwen_image_21::UlyssesContext* sp = nullptr,
      bool sp_sharded_io = false,
      torch::Tensor* mid_in_out = nullptr,
      torch::Tensor* mid_out_out = nullptr,
      int64_t mid_k_early = -1,
      int64_t mid_k_late = -1) {
    CHECK(cache != nullptr && cache->ready());
    cache->bind(layout, encoder_hidden);
    if (sp != nullptr && !cache->sp_bound()) {
      cache->bind_sp(sp->layout());
    }
    const bool use_sharded_io = sp != nullptr && sp_sharded_io;
    const auto& active_layout =
        sp != nullptr ? cache->sp_decode_layout() : cache->decode_layout();
    auto target_hidden =
        (sp != nullptr && !use_sharded_io) ? sp->layout().shard(hidden, 1)
                                           : hidden;
    auto joint = image_in_->forward(target_hidden).contiguous();
    auto t = timestep.to(hidden.options()).reshape({1});
    if (config_.causal_condition) {
      t = torch::cat({t, torch::zeros_like(t)});
    }
    auto time = time_->forward(t, joint);
    auto modulation = modulation_->forward(time);
    const auto block_modulation = qwen_image_21::prepare_block_modulation(
        modulation, active_layout, config_.causal_condition, /*decode=*/true);
    const int64_t batch = joint.size(0);
    const int64_t seq_len = joint.size(1);
    const float eps = static_cast<float>(config_.eps);
    const auto out_scale =
        norm_->compute_scale(time, active_layout, /*decode=*/true);
    torch::Tensor normalized;
    if (joint.device().type() == torch::kPrivateUse1 &&
        joint.scalar_type() == torch::kBFloat16 && joint.size(2) == 4096 &&
        config_.num_layers > 0) {
      const bool fp8_blocks = all_blocks_fp8_;
      if (fp8_blocks) {
        qwen_image_21::AttentionImpl::sp_ipc_direct_pair_tls() = 0;
        qwen_image_21::AttentionImpl::sp_ipc_direct_allowed_tls() =
            ((config_.num_layers % 2) == 0);
        auto [q_in, s_in] =
            kernel::musa::dit_adaln_fp8(joint, block_modulation.scale1, eps);
        for (int64_t index = 0; index < config_.num_layers; ++index) {
          auto& block = blocks_->at<qwen_image_21::TransformerBlockImpl>(index);
          auto* layer_cache = &cache->layer(index);
          auto attn_out = block.attention()->forward_quantized(
              q_in, s_in, batch, seq_len, active_layout, layer_cache,
              /*decode=*/true, sp);
          auto [mq, ms] = kernel::musa::dit_gated_add_adaln_fp8(
              joint, attn_out, block_modulation.gate1_tanh,
              block_modulation.scale2, eps);
          auto mlp_out = block.mlp()->forward_quantized(mq, ms, batch, seq_len);
          if (index + 1 < config_.num_layers) {
            std::tie(q_in, s_in) = kernel::musa::dit_gated_add_adaln_fp8(
                joint, mlp_out, block_modulation.gate2_tanh,
                block_modulation.scale1, eps);
          } else {
            normalized = kernel::musa::dit_gated_add_adaln_bf16(
                joint, mlp_out, block_modulation.gate2_tanh, out_scale,
                static_cast<float>(norm_->eps()));
          }
        }
      } else {
        qwen_image_21::AttentionImpl::sp_ipc_direct_pair_tls() = 0;
        qwen_image_21::AttentionImpl::sp_ipc_direct_allowed_tls() =
            ((config_.num_layers % 2) == 0);
        auto norm_in =
            kernel::musa::dit_adaln_bf16(joint, block_modulation.scale1, eps);
        for (int64_t index = 0; index < config_.num_layers; ++index) {
          if (mid_in_out != nullptr && index == mid_k_early) {
            *mid_in_out = joint.clone();
          }
          auto& block = blocks_->at<qwen_image_21::TransformerBlockImpl>(index);
          auto* layer_cache = &cache->layer(index);
          auto attn_out = block.attention()->forward(
              norm_in, active_layout, layer_cache, /*decode=*/true, sp);
          auto mlp_in = kernel::musa::dit_gated_add_adaln_bf16(
              joint, attn_out, block_modulation.gate1_tanh,
              block_modulation.scale2, eps);
          auto mlp_out = block.mlp()->forward(mlp_in);
          if (index + 1 < config_.num_layers) {
            norm_in = kernel::musa::dit_gated_add_adaln_bf16(
                joint, mlp_out, block_modulation.gate2_tanh,
                block_modulation.scale1, eps);
          } else {
            normalized = kernel::musa::dit_gated_add_adaln_bf16(
                joint, mlp_out, block_modulation.gate2_tanh, out_scale,
                static_cast<float>(norm_->eps()));
          }
          if (mid_out_out != nullptr && index == mid_k_late) {
            *mid_out_out = joint.clone();
          }
        }
      }
    } else {
      torch::Tensor zero_shift;
      for (int64_t index = 0; index < config_.num_layers; ++index) {
        joint = blocks_->at<qwen_image_21::TransformerBlockImpl>(index).forward(
            std::move(joint), block_modulation, active_layout, zero_shift,
            &cache->layer(index), /*decode=*/true, sp);
      }
      normalized = norm_->forward(
          joint, time, active_layout, zero_shift, /*decode=*/true);
    }
    auto result =
        output_->forward(normalized.slice(1, active_layout.prefix_tokens));
    auto noise =
        (sp != nullptr && !use_sharded_io) ? sp->gather_target(result) : result;
    return {std::move(joint), std::move(noise)};
  }

#if defined(USE_MUSA)
  // Wave 4B Track C1: Ultra-Thin Partial-Depth Refresh Step (Graph-capturable!).
  std::pair<torch::Tensor, torch::Tensor> forward_decode_refresh_with_joint(
      const torch::Tensor& hidden,
      const torch::Tensor& encoder_hidden,
      const torch::Tensor& timestep,
      const qwen_image_21::SequenceLayout& layout,
      qwen_image_21::PrefixKVCache* cache,
      const torch::Tensor& mid_d0,
      const torch::Tensor& mid_d1,
      const torch::Tensor& mid_d2,
      const torch::Tensor& mid_coeffs_f32,
      int64_t k_early,
      int64_t k_late,
      const qwen_image_21::UlyssesContext* sp = nullptr,
      bool sp_sharded_io = false) {
    CHECK(cache != nullptr && cache->ready());
    CHECK_GE(k_early, 0);
    CHECK_LE(k_early, k_late);
    CHECK_LT(k_late, config_.num_layers - 1);
    cache->bind(layout, encoder_hidden);
    if (sp != nullptr && !cache->sp_bound()) {
      cache->bind_sp(sp->layout());
    }
    const bool use_sharded_io = sp != nullptr && sp_sharded_io;
    const auto& active_layout =
        sp != nullptr ? cache->sp_decode_layout() : cache->decode_layout();
    auto target = (sp != nullptr && !use_sharded_io)
                      ? sp->layout().shard(hidden, 1)
                      : hidden;
    auto joint = image_in_->forward(target).contiguous();
    auto t = timestep.to(hidden.options()).reshape({1});
    if (config_.causal_condition) {
      t = torch::cat({t, torch::zeros_like(t)});
    }
    auto time = time_->forward(t, hidden.scalar_type());
    auto modulation = modulation_->forward(time);
    const auto block_modulation = qwen_image_21::prepare_block_modulation(
        modulation, active_layout, config_.causal_condition, /*decode=*/true);
    const float eps = static_cast<float>(config_.eps);
    const auto out_scale = norm_->compute_scale(time, active_layout, /*decode=*/true);

    const int64_t live_layers = k_early + (config_.num_layers - 1 - k_late);
    qwen_image_21::AttentionImpl::sp_ipc_direct_pair_tls() = 0;
    qwen_image_21::AttentionImpl::sp_ipc_direct_allowed_tls() =
        ((live_layers % 2) == 0);

    if (k_early > 0) {
      auto norm_in =
          kernel::musa::dit_adaln_bf16(joint, block_modulation.scale1, eps);
      for (int64_t index = 0; index < k_early; ++index) {
        auto& block = blocks_->at<qwen_image_21::TransformerBlockImpl>(index);
        auto* layer_cache = &cache->layer(index);
        auto attn_out = block.attention()->forward(
            norm_in, active_layout, layer_cache, /*decode=*/true, sp);
        auto mlp_in = kernel::musa::dit_gated_add_adaln_bf16(
            joint, attn_out, block_modulation.gate1_tanh,
            block_modulation.scale2, eps);
        auto mlp_out = block.mlp()->forward(mlp_in);
        norm_in = kernel::musa::dit_gated_add_adaln_bf16(
            joint, mlp_out, block_modulation.gate2_tanh,
            block_modulation.scale1, eps);
      }
    }

    auto norm_in = kernel::musa::dit_taylor_add_adaln_bf16(
        joint, mid_d0, mid_d1, mid_d2, mid_coeffs_f32, block_modulation.scale1, eps);

    torch::Tensor normalized;
    for (int64_t index = k_late + 1; index < config_.num_layers; ++index) {
      auto& block = blocks_->at<qwen_image_21::TransformerBlockImpl>(index);
      auto* layer_cache = &cache->layer(index);
      auto attn_out = block.attention()->forward(
          norm_in, active_layout, layer_cache, /*decode=*/true, sp);
      auto mlp_in = kernel::musa::dit_gated_add_adaln_bf16(
          joint, attn_out, block_modulation.gate1_tanh,
          block_modulation.scale2, eps);
      auto mlp_out = block.mlp()->forward(mlp_in);
      if (index + 1 < config_.num_layers) {
        norm_in = kernel::musa::dit_gated_add_adaln_bf16(
            joint, mlp_out, block_modulation.gate2_tanh,
            block_modulation.scale1, eps);
      } else {
        normalized = kernel::musa::dit_gated_add_adaln_bf16(
            joint, mlp_out, block_modulation.gate2_tanh, out_scale,
            static_cast<float>(norm_->eps()));
      }
    }
    auto result =
        output_->forward(normalized.slice(1, active_layout.prefix_tokens));
    auto noise =
        (sp != nullptr && !use_sharded_io) ? sp->gather_target(result) : result;
    return {std::move(joint), std::move(noise)};
  }
#endif

  // Decode-only TaylorSeer cache hit step (skips all 32 transformer blocks).
  torch::Tensor forward_decode_taylorseer_hit(
      const torch::Tensor& hidden,
      const torch::Tensor& timestep,
      const qwen_image_21::SequenceLayout& layout,
      qwen_image_21::PrefixKVCache* cache,
      qwen_image_21::RequestTaylorSeer* taylorseer,
      const qwen_image_21::UlyssesContext* sp = nullptr,
      bool sp_sharded_io = false) {
    CHECK(cache != nullptr && cache->ready() && taylorseer != nullptr);
    if (sp != nullptr && !cache->sp_bound()) {
      cache->bind_sp(sp->layout());
    }
    const bool use_sharded_io = sp != nullptr && sp_sharded_io;
    const auto& active_layout =
        sp != nullptr ? cache->sp_decode_layout() : cache->decode_layout();
    const int64_t local_tokens =
        sp != nullptr ? sp->layout().shard_tokens() : hidden.size(1);
    const std::array<int64_t, 3> expected_shape{
        hidden.size(0), local_tokens, config_.num_heads * config_.head_dim};
    auto t = timestep.to(hidden.options()).reshape({1});
    if (config_.causal_condition) {
      t = torch::cat({t, torch::zeros_like(t)});
    }
    auto time = time_->forward(t, hidden.scalar_type());
    auto joint =
        taylorseer->predict(expected_shape, hidden.device(), hidden.scalar_type());
    auto out_scale =
        norm_->compute_scale(time, active_layout, /*decode=*/true);
    torch::Tensor normalized;
    if (joint.device().type() == torch::kPrivateUse1 &&
        joint.scalar_type() == torch::kBFloat16 && joint.size(2) == 4096) {
      normalized = kernel::musa::dit_adaln_bf16(
          joint.contiguous(), out_scale, static_cast<float>(norm_->eps()));
    } else {
      torch::Tensor zero_shift;
      normalized = norm_->forward(
          joint, time, active_layout, zero_shift, /*decode=*/true);
    }
    auto result =
        output_->forward(normalized.slice(1, active_layout.prefix_tokens));
    return (sp != nullptr && !use_sharded_io) ? sp->gather_target(result)
                                              : result;
  }

#if defined(USE_MUSA)
  // Wave 3B: Fused SP-sharded TaylorSeer HitGraph body:
  // time_ -> norm_scale -> dit_taylor_predict_adaln_bf16 -> output_ -> dit_euler_update_bf16.
  torch::Tensor forward_decode_taylorseer_hit_fused_euler(
      const torch::Tensor& latents_shard,
      const torch::Tensor& raw_timestep,
      const torch::Tensor& delta_sigma,
      const torch::Tensor& coeffs_f32,
      const qwen_image_21::PrefixKVCache* cache,
      const torch::Tensor& d0,
      const torch::Tensor& d1,
      const torch::Tensor& d2,
      bool use_sp_layout) {
    CHECK(cache != nullptr && cache->ready());
    const auto& active_layout =
        use_sp_layout ? cache->sp_decode_layout() : cache->decode_layout();
    auto t = (raw_timestep.expand({1}).to(latents_shard.options()) / 1000.0)
                 .reshape({1});
    if (config_.causal_condition) {
      t = torch::cat({t, torch::zeros_like(t)});
    }
    auto time = time_->forward(t, latents_shard);
    const auto out_scale =
        norm_->compute_scale(time, active_layout, /*decode=*/true);
    auto normalized = kernel::musa::dit_taylor_predict_adaln_bf16(
        d0, d1, d2, coeffs_f32, out_scale, static_cast<float>(norm_->eps()));
    auto noise =
        output_->forward(normalized.slice(1, active_layout.prefix_tokens));
    return kernel::musa::dit_euler_update_bf16(
        latents_shard, noise, delta_sigma);
  }
#endif

  // Wave 2: Single-GPU Batch-CFG (B=2) decode pass sharing time_, modulation_,
  // out_scale, and image_in_ once per step, and batching all 32 blocks' GEMMs/norms/MLP.
  std::pair<torch::Tensor, torch::Tensor> forward_decode_cfg_pair(
      const torch::Tensor& hidden,
      const torch::Tensor& timestep,
      const qwen_image_21::SequenceLayout& pos_layout,
      const qwen_image_21::SequenceLayout& neg_layout,
      qwen_image_21::PrefixKVCache* pos_cache,
      qwen_image_21::PrefixKVCache* neg_cache) {
    CHECK(pos_cache != nullptr && pos_cache->ready());
    CHECK(neg_cache != nullptr && neg_cache->ready());
    CHECK_EQ(hidden.size(0), 1);
    const auto& active_pos = pos_cache->decode_layout();
    const auto& active_neg = neg_cache->decode_layout();
    CHECK_EQ(active_pos.prefix_tokens, 0);
    CHECK_EQ(active_neg.prefix_tokens, 0);
    auto img = image_in_->forward(hidden);
    const int64_t seq_len = img.size(1);
    auto t = timestep.to(img.options()).reshape({1});
    if (config_.causal_condition) {
      t = torch::cat({t, torch::zeros_like(t)});
    }
    auto time = time_->forward(t, img.scalar_type());
    auto modulation = modulation_->forward(time);
    const auto block_modulation = qwen_image_21::prepare_block_modulation(
        modulation, active_pos, config_.causal_condition, /*decode=*/true);
    const auto out_scale =
        norm_->compute_scale(time, active_pos, /*decode=*/true);

    auto joint = torch::cat({img, img}, 0).contiguous();
    const float eps = static_cast<float>(config_.eps);
    torch::Tensor normalized;
    if (all_blocks_fp8_) {
      auto [q_in, s_in] =
          kernel::musa::dit_adaln_fp8(joint, block_modulation.scale1, eps);
      for (int64_t index = 0; index < config_.num_layers; ++index) {
        auto& block = blocks_->at<qwen_image_21::TransformerBlockImpl>(index);
        auto attn_out = block.attention()->forward_quantized_pair(
            q_in,
            s_in,
            seq_len,
            active_pos,
            active_neg,
            &pos_cache->layer(index),
            &neg_cache->layer(index));
        auto [mq, ms] = kernel::musa::dit_gated_add_adaln_fp8(
            joint,
            attn_out,
            block_modulation.gate1_tanh,
            block_modulation.scale2,
            eps);
        auto mlp_out = block.mlp()->forward_quantized(mq, ms, /*batch=*/2, seq_len);
        if (index + 1 < config_.num_layers) {
          std::tie(q_in, s_in) = kernel::musa::dit_gated_add_adaln_fp8(
              joint,
              mlp_out,
              block_modulation.gate2_tanh,
              block_modulation.scale1,
              eps);
        } else {
          normalized = kernel::musa::dit_gated_add_adaln_bf16(
              joint,
              mlp_out,
              block_modulation.gate2_tanh,
              out_scale,
              static_cast<float>(norm_->eps()));
        }
      }
    } else {
      auto norm_in =
          kernel::musa::dit_adaln_bf16(joint, block_modulation.scale1, eps);
      for (int64_t index = 0; index < config_.num_layers; ++index) {
        auto& block = blocks_->at<qwen_image_21::TransformerBlockImpl>(index);
        auto attn_out = block.attention()->forward_pair(
            norm_in,
            active_pos,
            active_neg,
            &pos_cache->layer(index),
            &neg_cache->layer(index));
        auto mlp_in = kernel::musa::dit_gated_add_adaln_bf16(
            joint,
            attn_out,
            block_modulation.gate1_tanh,
            block_modulation.scale2,
            eps);
        auto mlp_out = block.mlp()->forward(mlp_in);
        if (index + 1 < config_.num_layers) {
          norm_in = kernel::musa::dit_gated_add_adaln_bf16(
              joint,
              mlp_out,
              block_modulation.gate2_tanh,
              block_modulation.scale1,
              eps);
        } else {
          normalized = kernel::musa::dit_gated_add_adaln_bf16(
              joint,
              mlp_out,
              block_modulation.gate2_tanh,
              out_scale,
              static_cast<float>(norm_->eps()));
        }
      }
    }
    auto noise_pair = output_->forward(normalized);
    return {std::move(joint), std::move(noise_pair)};
  }

  torch::Tensor forward_decode_taylorseer_hit_pair(
      const torch::Tensor& hidden,
      const torch::Tensor& timestep,
      qwen_image_21::PrefixKVCache* pos_cache,
      qwen_image_21::RequestTaylorSeer* pos_ts,
      qwen_image_21::RequestTaylorSeer* neg_ts) {
    CHECK(pos_cache != nullptr && pos_cache->ready());
    CHECK(pos_ts != nullptr && neg_ts != nullptr);
    const auto& active_pos = pos_cache->decode_layout();
    const std::array<int64_t, 3> expected_shape{
        1, hidden.size(1), config_.num_heads * config_.head_dim};
    auto t = timestep.to(hidden.options()).reshape({1});
    if (config_.causal_condition) {
      t = torch::cat({t, torch::zeros_like(t)});
    }
    auto time = time_->forward(t, hidden.scalar_type());
    auto out_scale =
        norm_->compute_scale(time, active_pos, /*decode=*/true);
    auto j_pos =
        pos_ts->predict(expected_shape, hidden.device(), hidden.scalar_type());
    auto j_neg =
        neg_ts->predict(expected_shape, hidden.device(), hidden.scalar_type());
    auto joint_pair = torch::cat({j_pos, j_neg}, 0).contiguous();
    auto normalized = kernel::musa::dit_adaln_bf16(
        joint_pair, out_scale, static_cast<float>(norm_->eps()));
    return output_->forward(normalized);
  }

#endif

  const QwenImage21TransformerConfig& config() const { return config_; }

  void load_state_dict(const StateDict& state_dict) {
    image_in_->load_state_dict(state_dict.get_dict_with_prefix("img_in."));
    text_in_->load_state_dict(state_dict.get_dict_with_prefix("txt_in."));
    time_->load_state_dict(state_dict.get_dict_with_prefix("time_text_embed."));
    modulation_->at<layer::AddMatmulImpl>(1).load_state_dict(
        state_dict.get_dict_with_prefix("modulation.1."));
    norm_->load_state_dict(state_dict.get_dict_with_prefix("norm_out."));
    output_->load_state_dict(state_dict.get_dict_with_prefix("proj_out."));
    for (size_t i = 0; i < blocks_->size(); ++i) {
      blocks_->at<qwen_image_21::TransformerBlockImpl>(i).load_state_dict(
          state_dict.get_dict_with_prefix("transformer_blocks." +
                                          std::to_string(i) + "."));
    }
    all_blocks_fp8_ = !blocks_->is_empty();
    for (size_t i = 0; i < blocks_->size(); ++i) {
      if (!blocks_->at<qwen_image_21::TransformerBlockImpl>(i).uses_fp8()) {
        all_blocks_fp8_ = false;
        break;
      }
    }
  }

  void verify_loaded_weights(const std::string& prefix = "") const {
    image_in_->verify_loaded_weights(prefix + "img_in.");
    text_in_->verify_loaded_weights(prefix + "txt_in.");
    time_->verify_loaded_weights(prefix + "time_text_embed.");
    modulation_->at<layer::AddMatmulImpl>(1).verify_loaded_weights(
        prefix + "modulation.1.");
    norm_->verify_loaded_weights(prefix + "norm_out.");
    output_->verify_loaded_weights(prefix + "proj_out.");
    for (size_t i = 0; i < blocks_->size(); ++i) {
      blocks_->at<qwen_image_21::TransformerBlockImpl>(i).verify_loaded_weights(
          prefix + "transformer_blocks." + std::to_string(i) + ".");
    }
  }

  void load_model(std::unique_ptr<DiTFolderLoader> loader) {
    CHECK(loader != nullptr);
    for (const auto& state_dict : loader->get_state_dicts()) {
      load_state_dict(*state_dict);
    }
    verify_loaded_weights("");
  }

 private:
  QwenImage21TransformerConfig config_;
  int64_t tp_size_ = 1;
  layer::AddMatmul image_in_{nullptr}, output_{nullptr};
  qwen_image_21::TextProjection text_in_{nullptr};
  qwen_image_21::TimeProjection time_{nullptr};
  qwen_image_21::OutputNorm norm_{nullptr};
  torch::nn::Sequential modulation_{nullptr};
  torch::nn::ModuleList blocks_{nullptr};
  bool all_blocks_fp8_ = false;
};
TORCH_MODULE(QwenImage21Transformer2DModel);

}  // namespace xllm
