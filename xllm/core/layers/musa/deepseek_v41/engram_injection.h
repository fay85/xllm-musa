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

#include <optional>
#include <utility>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_engram_gate.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/layers/musa/deepseek_v41/feed_forward.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// Native projection and gated injection after Engram head lookup/all-gather.
// This class does not own the large table or invent a second hash algorithm.
// The decoder must supply original-order gathered BF16 embedding columns.
class DeepseekV41EngramInjection final {
 public:
  DeepseekV41EngramInjection(torch::Tensor projection,
                             torch::Tensor query_weight,
                             torch::Tensor key_weight,
                             bool original_fp8_activation,
                             torch::Tensor wkv_k_fp8 = {},
                             torch::Tensor wkv_k_scale = {},
                             ProcessGroup* tp_group = nullptr)
      : projection_(check_projection(std::move(projection)),
                    original_fp8_activation),
        query_weight_(std::move(query_weight)),
        key_weight_(std::move(key_weight)),
        wkv_k_fp8_(std::move(wkv_k_fp8)),
        wkv_k_scale_(std::move(wkv_k_scale)),
        tp_group_(tp_group) {
    CHECK(query_weight_.defined() && key_weight_.defined());
    CHECK(query_weight_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(query_weight_.device(), key_weight_.device());
    CHECK_EQ(query_weight_.sizes(), torch::IntArrayRef({4, 5120}));
    CHECK_EQ(query_weight_.sizes(), key_weight_.sizes());
    CHECK_EQ(query_weight_.scalar_type(), key_weight_.scalar_type());
    CHECK(query_weight_.scalar_type() == torch::kBFloat16 ||
          query_weight_.scalar_type() == torch::kFloat32);
    CHECK(query_weight_.is_contiguous() && key_weight_.is_contiguous());
  }

  torch::Tensor forward(const torch::Tensor& residual,
                        const torch::Tensor& gathered_embedding,
                        const std::optional<torch::Tensor>& token_mask) const {
    CHECK(residual.defined() && gathered_embedding.defined());
    CHECK_EQ(residual.device(), query_weight_.device());
    CHECK_EQ(gathered_embedding.device(), residual.device());
    CHECK_EQ(residual.scalar_type(), torch::kBFloat16);
    CHECK_EQ(gathered_embedding.scalar_type(), torch::kBFloat16);
    CHECK_EQ(residual.dim(), 3);
    CHECK_EQ(residual.size(1), 4);
    CHECK_EQ(residual.size(2), 5120);
    CHECK_EQ(gathered_embedding.dim(), 2);
    CHECK_EQ(gathered_embedding.size(0), residual.size(0));
    const int64_t rows = residual.size(0);
    if (rows <= 512) {
      static const bool w6r_engram_kshard =
          util::get_bool_env("XLLM_DSV41_W6R_ENGRAM_TP8_KSHARD", false);
      static const bool w6l_wmma_engram =
          util::get_bool_env("XLLM_DSV41_W6L_WMMA_ENGRAM_PROJ", true);
      static const bool skip_qdq_engram =
          util::get_bool_env("XLLM_DSV41_DECODE_BF16_SKIP_QDQ", false);
      torch::Tensor kv;
      static const int64_t w7a_max_m_eg =
          util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 256 : 24;
      if (w6r_engram_kshard && wkv_k_fp8_.defined() && wkv_k_scale_.defined() &&
          tp_group_ != nullptr && tp_group_->world_size() == 8 &&
          rows > 0 && rows <= w7a_max_m_eg &&
          gathered_embedding.size(1) == wkv_k_fp8_.size(1)) {
        auto [x_fp8, x_sc] =
            kernel::musa::v13_w6n_bf16_to_fp8_b32(gathered_embedding);
        torch::Tensor part = kernel::musa::v13_w6m_hw_fp8_gemm_bf16(
            x_fp8, x_sc, wkv_k_fp8_, wkv_k_scale_, rows);
        if (auto red = xllm::musa_allreduce_tp_custom(tp_group_, part)) {
          kv = std::move(*red);
        } else {
          tp_group_->allreduce(part);
          kv = std::move(part);
        }
        LOG_FIRST_N(INFO, 2) << "V41_W6R_ENGRAM_TP8_KSHARD_ACTIVE rows=" << rows
                             << " k_loc=" << gathered_embedding.size(1);
      } else if (w6l_wmma_engram && rows > 0 && rows <= 24 &&
          !projection_.has_fp8_scale() &&
          projection_.weight().scalar_type() == torch::kBFloat16 &&
          gathered_embedding.scalar_type() == torch::kBFloat16 &&
          (gathered_embedding.size(1) % 32) == 0 &&
          (projection_.weight().size(0) % 16) == 0) {
        torch::Tensor act = gathered_embedding.contiguous();
        if (!skip_qdq_engram) {
          act = std::get<0>(kernel::musa::deepseek_v41_block32_qdq(act));
        }
        kv = kernel::musa::v13_w5u_wmma_bf16_gemm(act, projection_.weight(), 0);
        LOG_FIRST_N(INFO, 2) << "V41_W6L_WMMA_ENGRAM_PROJ_ACTIVE rows=" << rows;
      } else {
        kv = projection_.forward(gathered_embedding);
      }
      return kernel::musa::deepseek_v41_engram_gate(
          residual, kv, query_weight_, key_weight_, token_mask);
    }
    std::vector<torch::Tensor> parts;
    parts.reserve((rows + 511) / 512);
    for (int64_t start = 0; start < rows; start += 512) {
      const int64_t count = std::min<int64_t>(512, rows - start);
      const torch::Tensor kv =
          projection_.forward(gathered_embedding.narrow(0, start, count));
      const std::optional<torch::Tensor> sub_mask =
          token_mask.has_value()
              ? std::make_optional(token_mask->narrow(0, start, count))
              : std::nullopt;
      parts.emplace_back(kernel::musa::deepseek_v41_engram_gate(
          residual.narrow(0, start, count), kv, query_weight_, key_weight_,
          sub_mask));
    }
    return torch::cat(parts, 0);
  }

 private:
  static torch::Tensor check_projection(torch::Tensor weight) {
    CHECK(weight.defined());
    CHECK_EQ(weight.dim(), 2);
    CHECK_EQ(weight.size(0), 25600);
    return weight;
  }

  DeepseekV41Dense projection_;
  torch::Tensor query_weight_;
  torch::Tensor key_weight_;
  torch::Tensor wkv_k_fp8_;
  torch::Tensor wkv_k_scale_;
  ProcessGroup* tp_group_ = nullptr;
};

}  // namespace xllm::layer
