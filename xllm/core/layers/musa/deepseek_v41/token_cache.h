/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <glog/logging.h>
#include <torch/torch.h>
#include <torch/utils.h>

#include <cstdint>
#include <optional>
#include <utility>

#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// The original-QDQ BF16 token cache carrier, with scheduler-owned physical
// storage and page tables. Neither the layer nor this view owns a private
// copy of history; host swap and Mooncake transfer see this same tensor.
class DeepseekV41TokenCache final {
 public:
  explicit DeepseekV41TokenCache(torch::Tensor cache)
      : cache_(std::move(cache)) {
    CHECK(cache_.defined());
    CHECK(cache_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(cache_.scalar_type(), torch::kBFloat16);
    CHECK_EQ(cache_.dim(), 3);
    CHECK(cache_.is_contiguous());
    CHECK_GT(cache_.size(0), 0);
    CHECK_GT(cache_.size(1), 0);
    CHECK_GT(cache_.size(2), 0);
  }

  void commit(const torch::Tensor& values,
              const torch::Tensor& rows,
              const torch::Tensor& table,
              int64_t rows_ratio = 1) {
    const DeepseekV41ProfileRange range(
        "V41/Attention/compressed_cache_commit");
    check_table(table);
    CHECK(values.defined() && rows.defined());
    CHECK_EQ(values.device(), cache_.device());
    CHECK_EQ(rows.device(), cache_.device());
    CHECK_EQ(values.scalar_type(), cache_.scalar_type());
    CHECK_EQ(values.dim(), 2);
    CHECK_EQ(values.size(1), cache_.size(2));
    CHECK_EQ(rows.dim(), 1);
    CHECK_EQ(rows.size(0), values.size(0));
    CHECK(rows.scalar_type() == torch::kInt64 ||
          rows.scalar_type() == torch::kInt32);
    torch::DeviceGuard guard(cache_.device());
    if (values.size(0) == 0) {
      return;
    }
    static const bool fused_slots =
        util::get_bool_env("XLLM_DSV41_PREFILL_FUSED_SLOTS", true);
    if (fused_slots && cache_.scalar_type() == torch::kBFloat16) {
      kernel::musa::v13_paged_scatter_commit(
          cache_, table, values, rows, rows_ratio);
      return;
    }
    const torch::Tensor effective_rows =
        rows_ratio > 1 ? torch::floor_divide(rows, rows_ratio)
                       : rows.to(torch::kInt64);
    // Compressor commits are chronological and unique. Invalid real write
    // metadata is an error; never clamp it into physical block zero.
    cache_.view({-1, cache_.size(2)})
        .index_copy_(0, slots(effective_rows, table, false), values);
  }

  torch::Tensor gather(const torch::Tensor& table,
                       int64_t committed,
                       int64_t capacity) const {
    const DeepseekV41ProfileRange range(
        "V41/Attention/compressed_cache_gather");
    check_table(table);
    CHECK_GE(committed, 0);
    CHECK_GE(capacity, committed);
    CHECK_LE(capacity, table.size(1) * cache_.size(1));
    torch::DeviceGuard guard(cache_.device());
    static const bool fused_slots =
        util::get_bool_env("XLLM_DSV41_PREFILL_FUSED_SLOTS", true);
    // Wave 5B-0: handle both BF16 (index) and UInt8 (FP4 key) via fused uint4 paged gather!
    if (fused_slots && (cache_.scalar_type() == torch::kBFloat16 ||
                        cache_.scalar_type() == torch::kUInt8)) {
      return kernel::musa::v13_paged_gather(
          cache_, table, committed, torch::Tensor{}, capacity);
    }
    const torch::Tensor rows =
        torch::arange(capacity, table.options().dtype(torch::kInt64));
    const torch::Tensor values = cache_.view({-1, cache_.size(2)})
                                     .index_select(0, slots(rows, table, true));
    return torch::where(rows.lt(committed).unsqueeze(-1), values, 0);
  }

  // Fixed capacity with a device-side visible length, for graph replay.
  // Padding is zeroed before scoring, including NaNs in unallocated pages.
  torch::Tensor gather_visible(const torch::Tensor& table,
                               const torch::Tensor& visible,
                               int64_t capacity) const {
    check_table(table);
    CHECK(visible.defined());
    CHECK_EQ(visible.device(), cache_.device());
    CHECK_EQ(visible.numel(), 1);
    CHECK(visible.scalar_type() == torch::kInt32 ||
          visible.scalar_type() == torch::kInt64);
    CHECK_GE(capacity, 0);
    CHECK_LE(capacity, table.size(1) * cache_.size(1));
    torch::DeviceGuard guard(cache_.device());
    static const bool use_vec4 =
        util::get_bool_env("XLLM_DSV41_VEC4_GATHER_CACHE", true);
    if (use_vec4 && (cache_.size(2) & 7) == 0 && (cache_.size(2) >> 3) <= 256 &&
        table.is_contiguous() && visible.is_contiguous() &&
        ((reinterpret_cast<uintptr_t>(cache_.data_ptr()) & 15u) == 0u)) {
      return kernel::musa::v13_gather_cache_visible_vec4(
          cache_, table, visible, capacity);
    }
    const torch::Tensor rows =
        torch::arange(capacity, table.options().dtype(torch::kInt64));
    const torch::Tensor values = cache_.view({-1, cache_.size(2)})
                                     .index_select(0, slots(rows, table, true));
    return torch::where(rows.lt(visible.reshape({1})).unsqueeze(-1), values, 0);
  }

 private:
  void check_table(const torch::Tensor& table) const {
    CHECK(table.defined());
    CHECK_EQ(table.device(), cache_.device());
    CHECK_EQ(table.dim(), 2);
    CHECK_EQ(table.size(0), 1) << "Native token cache currently C1/eager";
    CHECK_GT(table.size(1), 0);
    CHECK(table.scalar_type() == torch::kInt32 ||
          table.scalar_type() == torch::kInt64);
  }

  torch::Tensor slots(const torch::Tensor& rows,
                      const torch::Tensor& table,
                      bool padding_read) const {
    const torch::Tensor blocks =
        table.select(0, 0)
            .index_select(0, torch::floor_divide(rows, cache_.size(1)))
            .to(torch::kInt64);
    return (padding_read ? blocks.clamp_min(0) : blocks) * cache_.size(1) +
           rows.remainder(cache_.size(1));
  }

  torch::Tensor cache_;
};

// A read-only snapshot for one published source within one model forward.
// The owner must discard it before publishing a different source or advancing
// the request/token. It never caches across a scheduler update or a PD import.
// Materialization stays lazy because REUSE does not consume indexer keys.
class DeepseekV41TokenCacheReadView final {
 public:
  DeepseekV41TokenCacheReadView(
      torch::Tensor cache,
      torch::Tensor table,
      int64_t committed,
      int64_t capacity,
      std::optional<torch::Tensor> visible = std::nullopt,
      int64_t head_pad = 0)
      : cache_(std::move(cache)),
        table_(std::move(table)),
        committed_(committed),
        capacity_(capacity),
        visible_(std::move(visible)),
        head_pad_(head_pad > 0 ? head_pad : 0) {
    CHECK_GE(committed_, 0);
    CHECK_GE(capacity_, committed_);
  }

  const torch::Tensor& materialize() {
    if (!values_.has_value()) {
      const DeepseekV41ProfileRange range(
          "V41/Attention/compressed_cache_materialize");
      torch::Tensor gathered =
          visible_.has_value()
              ? DeepseekV41TokenCache(cache_).gather_visible(
                    table_, visible_.value(), capacity_)
              : DeepseekV41TokenCache(cache_).gather(
                    table_, committed_, capacity_);
      if (head_pad_ > 0 && !visible_.has_value() && committed_ == capacity_ &&
          gathered.dim() == 2 && gathered.scalar_type() == torch::kBFloat16) {
        torch::Tensor buf = torch::empty(
            {head_pad_ + capacity_, gathered.size(1)}, gathered.options());
        if (capacity_ > 0) {
          buf.narrow(0, head_pad_, capacity_).copy_(gathered);
        }
        padded_values_ = std::move(buf);
        values_ = padded_values_->narrow(0, head_pad_, capacity_);
      } else {
        values_ = std::move(gathered);
      }
    }
    return *values_;
  }

  int64_t head_pad() const { return padded_values_.has_value() ? head_pad_ : 0; }

  torch::Tensor padded_buffer() const {
    return padded_values_.has_value() ? *padded_values_ : torch::Tensor{};
  }

 private:
  torch::Tensor cache_;
  torch::Tensor table_;
  int64_t committed_;
  int64_t capacity_;
  std::optional<torch::Tensor> visible_;
  int64_t head_pad_ = 0;
  std::optional<torch::Tensor> padded_values_;
  std::optional<torch::Tensor> values_;
};

}  // namespace xllm::layer
