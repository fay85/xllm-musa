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

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_engram_gather.h"

namespace xllm::layer {

// Original FP8-E4M3 table bytes and UE8M0 per-32 scales remain device resident
// and row-sharded by whole Engram heads, as in the current original model.
// Lookup decodes only requested rows, never the complete table into BF16.
class DeepseekV41EngramEmbedding final {
 public:
  DeepseekV41EngramEmbedding(torch::Tensor weight,
                             torch::Tensor scales,
                             int64_t vocab_start,
                             int64_t head_start,
                             int64_t local_heads,
                             ProcessGroup* group = nullptr,
                             std::string aot_directory = {})
      : weight_(std::move(weight)),
        scales_(std::move(scales)),
        vocab_start_(vocab_start),
        head_start_(head_start),
        local_heads_(local_heads),
        group_(group),
        aot_directory_(std::move(aot_directory)) {
    CHECK(weight_.defined() && scales_.defined());
    CHECK(weight_.device().type() == torch::kPrivateUse1 || weight_.is_cpu());
    CHECK_EQ(scales_.device(), weight_.device());
    CHECK_EQ(weight_.scalar_type(), torch::kUInt8);
    CHECK_EQ(scales_.scalar_type(), torch::kUInt8);
    CHECK_EQ(weight_.dim(), 2);
    CHECK_EQ(scales_.dim(), 2);
    CHECK_GT(weight_.size(0), 0);
    CHECK_GT(weight_.size(1), 0);
    CHECK_EQ(weight_.size(1) % 32, 0);
    CHECK_EQ(scales_.sizes(),
             torch::IntArrayRef({weight_.size(0), weight_.size(1) / 32}));
    CHECK_GE(vocab_start_, 0);
    CHECK_GE(head_start_, 0);
    CHECK_GT(local_heads_, 0);
    if (weight_.is_cpu()) {
      weight_ = weight_.contiguous();
      scales_ = scales_.contiguous();
    }
  }

  torch::Tensor local(const torch::Tensor& hash_ids) const {
    CHECK(hash_ids.defined());
    CHECK(hash_ids.device().type() == torch::kPrivateUse1);
    CHECK(weight_.is_cpu() || hash_ids.device() == weight_.device());
    CHECK(hash_ids.scalar_type() == torch::kInt32 ||
          hash_ids.scalar_type() == torch::kInt64);
    CHECK_EQ(hash_ids.dim(), 2);
    CHECK_GE(hash_ids.size(1), head_start_ + local_heads_);
    torch::DeviceGuard guard(hash_ids.device());
    torch::Tensor owned;
    torch::Tensor payload;
    torch::Tensor raw_scale;
    if (weight_.is_cpu()) {
      const torch::Tensor columns_cpu =
          hash_ids.narrow(1, head_start_, local_heads_)
              .to(torch::kCPU, torch::kInt64)
              .contiguous();
      if (!aot_directory_.empty() && weight_.size(1) == 256) {
        const int64_t total_rows = columns_cpu.numel();
        if (total_rows == 0) {
          return torch::empty({hash_ids.size(0), local_heads_, weight_.size(1)},
                              hash_ids.options().dtype(torch::kBFloat16));
        }
        const int64_t vocab_rows = weight_.size(0);
        const int64_t cols = weight_.size(1);
        const int64_t scale_cols = scales_.size(1);
        const int64_t* col_ptr = columns_cpu.data_ptr<int64_t>();
        const uint8_t* w_src = weight_.data_ptr<uint8_t>();
        const uint8_t* s_src = scales_.data_ptr<uint8_t>();
        // Synchronous D2H on columns_cpu above guarantees all prior async H2D
        // DMA copies from our pinned staging buffers on this stream have
        // finished before we refill them.
        std::lock_guard<std::mutex> lock(pin_mu_);
        if (!idx_pin_.defined() || idx_pin_.size(0) < total_rows) {
          const int64_t cap = std::max<int64_t>(total_rows, 512);
          const auto pin_u8 = torch::TensorOptions()
                                  .device(torch::kCPU)
                                  .dtype(torch::kUInt8)
                                  .pinned_memory(true);
          const auto pin_i64 = torch::TensorOptions()
                                   .device(torch::kCPU)
                                   .dtype(torch::kInt64)
                                   .pinned_memory(true);
          w_pin_ = torch::empty({cap, cols}, pin_u8);
          s_pin_ = torch::empty({cap, scale_cols}, pin_u8);
          idx_pin_ = torch::empty({cap}, pin_i64);
        }
        uint8_t* w_dst = w_pin_.data_ptr<uint8_t>();
        uint8_t* s_dst = s_pin_.data_ptr<uint8_t>();
        int64_t* local_ptr = idx_pin_.data_ptr<int64_t>();
        int64_t n_owned = 0;
        for (int64_t i = 0; i < total_rows; ++i) {
          const int64_t rel = col_ptr[i] - vocab_start_;
          if (rel >= 0 && rel < vocab_rows) {
            std::memcpy(w_dst + n_owned * cols, w_src + rel * cols, cols);
            std::memcpy(s_dst + n_owned * scale_cols,
                        s_src + rel * scale_cols,
                        scale_cols);
            local_ptr[i] = n_owned++;
          } else {
            local_ptr[i] = -1;
          }
        }
        int64_t xfer_rows = n_owned;
        if (xfer_rows == 0) {
          std::memset(w_dst, 0, cols);
          std::memset(s_dst, 0, scale_cols);
          xfer_rows = 1;
        }
        const torch::Tensor w_gpu =
            w_pin_.narrow(0, 0, xfer_rows)
                .to(hash_ids.device(), /*non_blocking=*/true);
        const torch::Tensor s_gpu =
            s_pin_.narrow(0, 0, xfer_rows)
                .to(hash_ids.device(), /*non_blocking=*/true);
        const torch::Tensor idx_gpu =
            idx_pin_.narrow(0, 0, total_rows)
                .to(hash_ids.device(), /*non_blocking=*/true);
        LOG_FIRST_N(INFO, 2)
            << "Native V4.1 Engram CPU pinned compact AOT gather: total_rows="
            << total_rows << " owned_rows=" << n_owned;
        return kernel::musa::deepseek_v41_engram_gather(
                   w_gpu, s_gpu, idx_gpu, /*row_lo=*/0, aot_directory_)
            .view({hash_ids.size(0), local_heads_, weight_.size(1)});
      }
      const torch::Tensor owned_cpu =
          columns_cpu.ge(vocab_start_)
              .logical_and(columns_cpu.lt(vocab_start_ + weight_.size(0)));
      const torch::Tensor ids_cpu =
          (columns_cpu - vocab_start_).clamp(0, weight_.size(0) - 1).flatten();
      payload = weight_.index_select(0, ids_cpu)
                    .to(hash_ids.device())
                    .to(torch::kInt32);
      raw_scale = scales_.index_select(0, ids_cpu)
                      .to(hash_ids.device())
                      .to(torch::kInt32);
      owned = owned_cpu.to(hash_ids.device());
    } else {
      const torch::Tensor columns =
          hash_ids.narrow(1, head_start_, local_heads_).to(torch::kInt64);
      if (!aot_directory_.empty()) {
        return kernel::musa::deepseek_v41_engram_gather(weight_,
                                                        scales_,
                                                        columns.contiguous(),
                                                        vocab_start_,
                                                        aot_directory_)
            .view({hash_ids.size(0), local_heads_, weight_.size(1)});
      }
      owned = columns.ge(vocab_start_)
                  .logical_and(columns.lt(vocab_start_ + weight_.size(0)));
      const torch::Tensor ids =
          (columns - vocab_start_).clamp(0, weight_.size(0) - 1).flatten();
      payload = weight_.index_select(0, ids).to(torch::kInt32);
      raw_scale = scales_.index_select(0, ids).to(torch::kInt32);
    }
    const torch::Tensor magnitude = torch::bitwise_and(payload, 127);
    const torch::Tensor exponent =
        torch::bitwise_and(torch::bitwise_right_shift(magnitude, 3), 15);
    const torch::Tensor mantissa =
        torch::bitwise_and(magnitude, 7).to(torch::kFloat32);
    const torch::Tensor normal =
        (1.0 + mantissa / 8.0) *
        torch::exp2(exponent.to(torch::kFloat32) - 7.0);
    const torch::Tensor subnormal = mantissa * (1.0 / 512.0);
    torch::Tensor decoded = torch::where(exponent.gt(0), normal, subnormal);
    decoded = torch::where(
        magnitude.eq(127), std::numeric_limits<float>::quiet_NaN(), decoded);
    decoded = decoded * torch::where(payload.ge(128), -1.0, 1.0);
    torch::Tensor bits = torch::where(
        raw_scale.eq(0), 0x00400000, torch::bitwise_left_shift(raw_scale, 23));
    bits = torch::where(raw_scale.eq(255), 0x7fc00000, bits);
    const torch::Tensor scale =
        bits.contiguous().view(torch::kFloat32).repeat_interleave(32, -1);
    const torch::Tensor rows =
        (decoded * scale)
            .to(torch::kBFloat16)
            .view({hash_ids.size(0), local_heads_, weight_.size(1)});
    return torch::where(owned.unsqueeze(-1), rows, 0);
  }

  torch::Tensor lookup(const torch::Tensor& hash_ids) const {
    const int64_t world_size = group_ == nullptr ? 1 : group_->world_size();
    CHECK_EQ(hash_ids.size(1), local_heads_ * world_size);
    CHECK_EQ(head_start_,
             local_heads_ * (group_ == nullptr ? 0 : group_->rank()));
    torch::Tensor loc = local(hash_ids);
    if (group_ != nullptr && world_size > 1) {
      torch::Tensor loc_contig = loc.contiguous();
      if (auto gathered = musa_allgather_custom(group_, loc_contig)) {
        return gathered
            ->view({world_size, loc_contig.size(0), local_heads_,
                    weight_.size(1)})
            .permute({1, 0, 2, 3})
            .reshape({loc_contig.size(0), world_size * local_heads_,
                      weight_.size(1)})
            .contiguous();
      }
    }
    return parallel_state::gather(loc, group_, /*dim=*/1);
  }

 private:
  torch::Tensor weight_;
  torch::Tensor scales_;
  int64_t vocab_start_;
  int64_t head_start_;
  int64_t local_heads_;
  ProcessGroup* group_;
  std::string aot_directory_;
  mutable std::mutex pin_mu_;
  mutable torch::Tensor w_pin_;
  mutable torch::Tensor s_pin_;
  mutable torch::Tensor idx_pin_;
};

}  // namespace xllm::layer
