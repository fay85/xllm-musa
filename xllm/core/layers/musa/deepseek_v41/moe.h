/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <chrono>
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch/utils.h>

#include <c10/core/Event.h>
#include <c10/core/Stream.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "torch_musa/csrc/core/MUSAStream.h"
#include "torch_musa/csrc/core/MUSACachingAllocator.h"

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/layers/common/dp_utils.h"
#include "core/layers/musa/deepseek_v41/deep_ep_ll_runtime.h"
#include "core/layers/musa/deepseek_v41/dp_context.h"
#include "core/layers/musa/deepseek_v41/feed_forward.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/layers/musa/deepseek_v41/fp4_experts.h"
#include "core/layers/musa/deepseek_v41/w4a8_experts.h"
#include "core/util/env_var.h"

namespace xllm::layer {

enum class DeepseekV41ExpertFormat : int8_t {
  ORIGINAL_FP4,
  W4AFP8_MT,
  NATIVE_FP4_MATE
};

inline bool is_fast_w4_expert_format(DeepseekV41ExpertFormat fmt) {
  return fmt == DeepseekV41ExpertFormat::W4AFP8_MT ||
         fmt == DeepseekV41ExpertFormat::NATIVE_FP4_MATE;
}

struct DeepseekV41MoeConfig {
  std::shared_ptr<DeepseekV41DeepEpLlRuntime> deep_ep_ll;
  DeepseekV41ExpertFormat expert_format = DeepseekV41ExpertFormat::ORIGINAL_FP4;
  bool dense = false;
  bool dp_moe = false;
  bool gate_cache_fp32_weight = false;
  bool prefill_gate_row_partition = false;
  bool prefill_compact_experts = false;
  bool gate_bf16_fp32_projection = false;
  bool gate_simt_projection = false;
  bool prefill_gate_bf16_fp32_projection = false;
  bool original_fp8_activation = true;
  bool decode_ep_custom_allreduce = false;
  bool verify_custom_allreduce = false;
  bool prefill_custom_allreduce = false;
  bool shared_expert_tp_reduce = false;
  bool decode_packed_shared_gate_up = false;
  bool verify_skinny_projection = false;
  bool w4a8_static_activation = false;
  bool w4a8_valid_prefix_swiglu = false;
  bool prefill_valid_prefix_swiglu = false;
  bool prefill_parallel_swiglu = false;
  bool prefill_shared_row_partition = false;
  int64_t first_expert = 0;
  int64_t layer_index = -1;
  bool buddy_prefill = false;
  int64_t buddy_first_expert = 0;
  int64_t buddy_parity = -1;
  int64_t own_expert_offset = 0;
  int64_t topk = 6;
  int64_t image_token_id = 129264;
  bool normalize = true;
  double scale = 1.5;
  double limit = 10.0;
  std::string bmm_so_path;
  std::string w4a8_so_path;
  std::string fp4_mate_dir;
  std::string fp4_m32_so_path;
  std::string prefill_ragged_provider;
  std::string dense_prequant_directory;
  int64_t max_partial_bytes = 512 * 1024 * 1024;
};

struct DeepseekV41MoeWeights {
  // Shared/dense w1,w3,w2. Routed packed matrices and scales same ordering.
  std::vector<torch::Tensor> shared;
  std::vector<torch::Tensor> shared_fp8_scales;
  std::array<torch::Tensor, 3> expert;
  std::array<torch::Tensor, 3> scale;
  std::array<torch::Tensor, 2> epilogue;
  std::array<double, 2> expert_input_scale = {0.0, 0.0};
  torch::Tensor gate;
  torch::Tensor bias;
  std::optional<torch::Tensor> vision_bias;
};

// Native EP-local experts and replicated shared expert. The framework owns
// the non-owning EP group for longer than the model. All ranks participate
// once even when their local expert list is empty. No Python forward call.
// Large-M retains the current eager segment-metadata D2H boundary, NOT a
// grouped-MegaMoE implementation; all projection/activation math stays GPU.

// Wave 5G-1: Optional fused AR/RS + Add(shared_out) + mHC Post-Combine + Pre-Mix + RMSNorm tail
struct DeepseekV41FusedMhcTail {
  const torch::Tensor* residual = nullptr;
  const torch::Tensor* h_post = nullptr;
  const torch::Tensor* h_comb = nullptr;
  const torch::Tensor* h_pre = nullptr;
  const torch::Tensor* norm_w = nullptr;  // nullptr -> post-combine only!
  double eps = 1e-6;
  std::function<void()> before_ar_join;
  torch::Tensor res1_out;
  torch::Tensor norm_out;
  bool applied = false;
};

class DeepseekV41Moe final {
 public:
  DeepseekV41Moe(DeepseekV41MoeConfig config,
                 DeepseekV41MoeWeights weights,
                 ProcessGroup* ep_group = nullptr)
      : config_(std::move(config)),
        weights_(std::move(weights)),
        shared_(shared_weight(0),
                shared_weight(1),
                shared_weight(2),
                config_.limit,
                config_.original_fp8_activation,
                config_.decode_packed_shared_gate_up,
                config_.verify_skinny_projection,
                weights_.shared_fp8_scales,
                config_.dense_prequant_directory),
        ep_group_(ep_group) {
    if (config_.dense) {
      return;
    }
    CHECK(!config_.prefill_shared_row_partition ||
          (ep_group_ != nullptr && ep_group_->world_size() == 8 &&
           !config_.shared_expert_tp_reduce && !config_.deep_ep_ll));
    CHECK(!config_.prefill_gate_row_partition ||
          (ep_group_ != nullptr && ep_group_->world_size() == 8 &&
           !config_.deep_ep_ll));
    CHECK_GE(config_.first_expert, 0);
    CHECK(weights_.gate.defined());
    CHECK_EQ(weights_.gate.dim(), 2);
    if (!config_.shared_expert_tp_reduce && ep_group_ != nullptr &&
        ep_group_->world_size() == 8 &&
        util::get_bool_env("XLLM_DSV41_DECODE_SHARED_TP8", true)) {
      const int64_t rank = ep_group_->rank();
      const int64_t inter = weights_.shared[0].size(0);
      if (inter % (8 * 32) == 0) {
        const int64_t local_inter = inter / 8;
        const auto deq = [](const torch::Tensor& w, const torch::Tensor& s) {
          if (w.scalar_type() == torch::kBFloat16) return w.contiguous();
          const int64_t n = w.size(0), k = w.size(1);
          return (w.to(torch::kFloat32).view({n / 32, 32, k / 32, 32}) *
                  s.view({n / 32, 1, k / 32, 1}))
              .view({n, k})
              .to(torch::kBFloat16)
              .contiguous();
        };
        const bool has_s = weights_.shared_fp8_scales.size() == 3;
        const bool eager_bf16 = DeepseekV41Dense::eager_bf16_dense_enabled();
        const torch::Tensor& sh_w1 =
            eager_bf16 ? shared_.gate_weight() : weights_.shared[0];
        const torch::Tensor& sh_w3 =
            eager_bf16 ? shared_.up_weight() : weights_.shared[1];
        const torch::Tensor& sh_w2 =
            eager_bf16 ? shared_.down_weight() : weights_.shared[2];
        const torch::Tensor w1 = deq(
            sh_w1.narrow(0, rank * local_inter, local_inter).contiguous(),
            (has_s && !eager_bf16)
                ? weights_.shared_fp8_scales[0]
                      .narrow(0, rank * (local_inter / 32), local_inter / 32)
                      .contiguous()
                : torch::Tensor{});
        const torch::Tensor w3 = deq(
            sh_w3.narrow(0, rank * local_inter, local_inter).contiguous(),
            (has_s && !eager_bf16)
                ? weights_.shared_fp8_scales[1]
                      .narrow(0, rank * (local_inter / 32), local_inter / 32)
                      .contiguous()
                : torch::Tensor{});
        shared_w13_tp8_bf16_ = torch::cat({w1, w3}, 0).contiguous();
        shared_w2_tp8_bf16_ = deq(
            sh_w2.narrow(1, rank * local_inter, local_inter).contiguous(),
            (has_s && !eager_bf16)
                ? weights_.shared_fp8_scales[2]
                      .narrow(1, rank * (local_inter / 32), local_inter / 32)
                      .contiguous()
                : torch::Tensor{});
        // Wave 5T-1: Only retain TP8 FP8 shared weights when W5T_SHARED_OV_MODE
        // selects an FP8 shared path (1, 2, or 4).
        const int64_t w5t_sh_ov =
            util::get_int_env("XLLM_DSV41_W5T_SHARED_OV_MODE", 0);
        const bool need_shared_tp8_fp8 =
            (w5t_sh_ov == 1 || w5t_sh_ov == 2 || w5t_sh_ov == 4);
        if (need_shared_tp8_fp8 && !eager_bf16 && has_s &&
            weights_.shared[0].scalar_type() == torch::kFloat8_e4m3fn &&
            weights_.shared[1].scalar_type() == torch::kFloat8_e4m3fn &&
            weights_.shared[2].scalar_type() == torch::kFloat8_e4m3fn) {
          torch::Tensor w1_fp8 = weights_.shared[0].narrow(0, rank * local_inter, local_inter).contiguous();
          torch::Tensor w3_fp8 = weights_.shared[1].narrow(0, rank * local_inter, local_inter).contiguous();
          torch::Tensor s1_fp8 = weights_.shared_fp8_scales[0].narrow(0, rank * (local_inter / 32), local_inter / 32).to(torch::kFloat32).contiguous();
          torch::Tensor s3_fp8 = weights_.shared_fp8_scales[1].narrow(0, rank * (local_inter / 32), local_inter / 32).to(torch::kFloat32).contiguous();
          shared_w13_tp8_fp8_ = torch::cat({w1_fp8, w3_fp8}, 0).contiguous();
          shared_w13_tp8_scale_ = torch::cat({s1_fp8, s3_fp8}, 0).contiguous();
          torch::Tensor w2_fp8 = weights_.shared[2].narrow(1, rank * local_inter, local_inter).contiguous();
          torch::Tensor s2_fp8 = weights_.shared_fp8_scales[2].narrow(1, rank * (local_inter / 32), local_inter / 32).to(torch::kFloat32).contiguous();
          const int64_t pad_k = ((local_inter + 127) / 128) * 128;
          if (pad_k == local_inter) {
            shared_w2_tp8_fp8_pad_ = w2_fp8;
            shared_w2_tp8_scale_pad_ = s2_fp8;
          } else {
            shared_w2_tp8_fp8_pad_ = torch::zeros({w2_fp8.size(0), pad_k}, w2_fp8.options());
            shared_w2_tp8_fp8_pad_.narrow(1, 0, local_inter).copy_(w2_fp8);
            shared_w2_tp8_scale_pad_ = torch::zeros({s2_fp8.size(0), pad_k / 32}, s2_fp8.options());
            shared_w2_tp8_scale_pad_.narrow(1, 0, local_inter / 32).copy_(s2_fp8);
          }
          decode_shared_tp8_fp8_ready_ = true;
        }
        if (util::get_bool_env("XLLM_DSV41_W9V_W8A16_SQMMA", false)) {
          auto qi8 = [](const torch::Tensor& w_bf16) -> std::pair<torch::Tensor, torch::Tensor> {
            torch::Tensor wf = w_bf16.to(torch::kFloat32);
            torch::Tensor sn =
                (std::get<0>(wf.abs().max(/*dim=*/1)) / 127.0f).clamp_min(1.0e-12f).contiguous();
            torch::Tensor wi8 =
                torch::round(wf / sn.unsqueeze(1)).clamp(-127.0f, 127.0f).to(torch::kInt8).contiguous();
            return {std::move(wi8), std::move(sn)};
          };
          std::tie(shared_w13_tp8_i8_, shared_w13_tp8_i8_scale_) = qi8(shared_w13_tp8_bf16_);
          std::tie(shared_w2_tp8_i8_, shared_w2_tp8_i8_scale_) = qi8(shared_w2_tp8_bf16_);
          shared_w9v_i8_ready_ = true;
          // Free unused FP8 shared copies when FP8 shared is OFF -> ZERO net VRAM overhead!
          if (!util::get_bool_env("XLLM_DSV41_W5T_SHARED_FP8", false)) {
            shared_w13_tp8_fp8_ = torch::Tensor{};
            shared_w13_tp8_scale_ = torch::Tensor{};
            shared_w2_tp8_fp8_pad_ = torch::Tensor{};
            shared_w2_tp8_scale_pad_ = torch::Tensor{};
            decode_shared_tp8_fp8_ready_ = false;
          }
        }
        static const bool mk_late128_sh_fp8 =
            util::get_bool_env("XLLM_DSV41_MK_LATE128_FP8_DENSE", false) &&
            util::get_int_env("XLLM_DSV41_MK_LATE128_FP8_MIN_M", 161) <= 128;
        if (mk_late128_sh_fp8 &&
            (shared_w13_tp8_bf16_.size(0) % 16) == 0 && (shared_w13_tp8_bf16_.size(1) % 16) == 0 &&
            (shared_w2_tp8_bf16_.size(0) % 16) == 0 && (shared_w2_tp8_bf16_.size(1) % 16) == 0) {
          auto qfp8 = [](const torch::Tensor& w_bf16) {
            torch::Tensor wf = w_bf16.to(torch::kFloat32);
            torch::Tensor sc =
                (std::get<0>(wf.abs().max(/*dim=*/1, /*keepdim=*/true)) / 448.0f)
                    .clamp_min(1.0e-12f);
            torch::Tensor q =
                (wf / sc).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn).contiguous();
            return std::make_pair(q.t(), sc.t().contiguous());
          };
          std::tie(shared_w13_tp8_rowfp8_t_, shared_w13_tp8_rowfp8_sc_) = qfp8(shared_w13_tp8_bf16_);
          std::tie(shared_w2_tp8_rowfp8_t_, shared_w2_tp8_rowfp8_sc_) = qfp8(shared_w2_tp8_bf16_);
          shared_late128_fp8_ready_ = true;
          LOG_FIRST_N(INFO, 2) << "V41_MK_LATE128_SHARED_ROWFP8_READY local_inter=" << local_inter;
        }
        decode_shared_tp8_ready_ = true;
        LOG_FIRST_N(INFO, 2) << "V41_DECODE_SHARED_TP8_ACTIVE local_inter="
                             << local_inter;
      }
    }
    if (DeepseekV41Dense::eager_bf16_dense_enabled() ||
        DeepseekV41Dense::hybrid_mate_dense_prefill_enabled()) {
      weights_.shared.clear();
      weights_.shared_fp8_scales.clear();
      if (util::get_bool_env("XLLM_DSV41_MK_PF_FP8_DENSE", false)) {
        shared_.enable_rowwise_fp8_scaled_mm();
      }
    }
    // Wave 5B-4: construct verify_shared_overlap_ whenever decode_shared_tp8_ready_ is active!
    // Wave 5C-OPT8c: Default OFF (side_ stream concurrent muBLAS inside MUSA Graph is unsafe).
    const bool enable_tp8_shared_overlap =
        decode_shared_tp8_ready_ &&
        util::get_bool_env("XLLM_DSV41_DECODE_SHARED_TP8_OVERLAP", false);
    const bool enable_legacy_shared_overlap =
        config_.shared_expert_tp_reduce && config_.verify_custom_allreduce &&
        util::get_bool_env("XLLM_DSV41_VERIFY_SHARED_EXPERT_OVERLAP", false);
    if ((enable_tp8_shared_overlap || enable_legacy_shared_overlap) &&
        is_fast_w4_expert_format(config_.expert_format)) {
      verify_shared_overlap_ =
          std::make_unique<DeepseekV41VerifyOverlap>(weights_.gate.device());
    }
    CHECK_EQ(weights_.expert[0].dim(), 3);
    const int64_t count = weights_.expert[0].size(0);
    CHECK_GT(count, 0);
    CHECK_LE((config_.buddy_prefill ? config_.buddy_first_expert : config_.first_expert) + count, weights_.gate.size(0));
    const int64_t own_count =
        ep_group_ == nullptr ? weights_.gate.size(0)
                             : weights_.gate.size(0) / ep_group_->world_size();
    if (ep_group_ == nullptr) {
      CHECK_EQ(config_.first_expert, 0);
      CHECK_EQ(count, weights_.gate.size(0))
          << "A partial expert slice requires its native EP process group";
    } else if (config_.buddy_prefill) {
      CHECK_EQ(count, own_count * 2);
      CHECK_EQ(config_.first_expert, own_count * ep_group_->rank());
    } else if (count > own_count && (count % own_count) == 0 &&
               (ep_group_->world_size() % (count / own_count)) == 0) {
      // W6A: Hybrid EP x TP MoE sharding (e.g. EP4xTP2 count=96, EP2xTP4 count=192).
      const int64_t moe_tp = count / own_count;
      CHECK_EQ(config_.first_expert, (ep_group_->rank() / moe_tp) * count);
    } else {
      CHECK_EQ(count * ep_group_->world_size(), weights_.gate.size(0));
      CHECK_EQ(config_.first_expert, count * ep_group_->rank());
    }
    for (int32_t index = 0; index < 3; ++index) {
      if (is_fast_w4_expert_format(config_.expert_format) && index == 2) {
        continue;
      }
      CHECK(weights_.expert[index].defined() &&
            weights_.scale[index].defined());
      CHECK_EQ(weights_.expert[index].dim(), 3);
      CHECK_EQ(weights_.scale[index].dim(), 3);
      CHECK_EQ(weights_.expert[index].size(0), count);
      CHECK_EQ(weights_.scale[index].size(0), count);
    }
    gate_ = std::make_unique<DeepseekV41Gate>(
        weights_.gate,
        weights_.bias,
        weights_.vision_bias,
        config_.image_token_id,
        config_.topk,
        config_.normalize,
        config_.scale,
        config_.gate_cache_fp32_weight,
        config_.gate_bf16_fp32_projection,
        config_.gate_simt_projection,
        config_.prefill_gate_bf16_fp32_projection);
    if (ep_group_ != nullptr && ep_group_->world_size() > 1 &&
        config_.w4a8_static_activation &&
        weights_.expert_input_scale[0] > 0.0) {
      common_gather_scale_ = check_common_gather_scale(
          ep_group_, weights_.expert_input_scale[0], weights_.gate.options());
    }
    if (config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT) {
      const torch::Tensor own_gu = config_.buddy_prefill
          ? weights_.expert[0].narrow(0, config_.own_expert_offset, own_count)
          : weights_.expert[0];
      const torch::Tensor own_gus = config_.buddy_prefill
          ? weights_.scale[0].narrow(0, config_.own_expert_offset, own_count)
          : weights_.scale[0];
      const torch::Tensor own_dn = config_.buddy_prefill
          ? weights_.expert[1].narrow(0, config_.own_expert_offset, own_count)
          : weights_.expert[1];
      const torch::Tensor own_dns = config_.buddy_prefill
          ? weights_.scale[1].narrow(0, config_.own_expert_offset, own_count)
          : weights_.scale[1];
      w4a8_ = std::make_unique<DeepseekV41W4A8Experts>(
          own_gu,
          own_gus,
          own_dn,
          own_dns,
          config_.first_expert,
          config_.limit,
          config_.w4a8_so_path,
          weights_.expert_input_scale[0],
          weights_.expert_input_scale[1],
          config_.w4a8_valid_prefix_swiglu,
          config_.prefill_valid_prefix_swiglu,
          config_.prefill_parallel_swiglu);
      if (config_.buddy_prefill) {
        w4a8_->set_buddy_prefill(weights_.expert[0],
                                 weights_.scale[0],
                                 weights_.expert[1],
                                 weights_.scale[1],
                                 config_.buddy_first_expert,
                                 config_.buddy_parity);
      }
      // Drop duplicate references in weights_ BEFORE init_hot_slots so the old
      // 48-expert tensors are freed immediately (0 GB leak, 100% decode-graph-safe!).
      weights_.expert[0] = torch::Tensor();
      weights_.expert[1] = torch::Tensor();
      weights_.scale[0] = torch::Tensor();
      weights_.scale[1] = torch::Tensor();
      // Wave 8H: Global Power-of-Two-Choices (P2C) EP8 Decode Work-Stealing!
      static const int64_t kW8P2cSlots = []() {
        const int64_t v = util::get_int_env("XLLM_DSV41_W8_P2C_SLOTS", 0);
        return (v > 0 && v <= 42 && (v % 7) == 0) ? v : int64_t{0};
      }();
      static const int64_t kW8P2cMaxLayers =
          util::get_int_env("XLLM_DSV41_W8_P2C_LAYERS", 40);
      if (kW8P2cSlots > 0 && !config_.buddy_prefill && config_.layer_index >= 0 &&
          config_.layer_index < kW8P2cMaxLayers && ep_group_ != nullptr &&
          ep_group_->world_size() == 8 && w4a8_->local_expert_count() == 48 &&
          w4a8_->first_expert() == ep_group_->rank() * 48) {
        w4a8_->init_hot_slots(kW8P2cSlots);
        const int my_rank = ep_group_->rank();
        const int64_t k_per_rank = kW8P2cSlots / 7;
        auto& u_gu = w4a8_->unified_gate_up();
        auto& u_gs = w4a8_->unified_gate_up_scale();
        auto& u_dn = w4a8_->unified_down();
        auto& u_ds = w4a8_->unified_down_scale();
        const int64_t gu_b = u_gu.select(0, 0).nbytes();
        const int64_t gs_b = u_gs.select(0, 0).nbytes();
        const int64_t dn_b = u_dn.select(0, 0).nbytes();
        const int64_t ds_b = u_ds.select(0, 0).nbytes();
        const int64_t exp_b = gu_b + gs_b + dn_b + ds_b;
        auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(u_gu.device());
        torch::Tensor send_u8 = torch::empty({exp_b}, u8_opts);
        for (int64_t idx = 0; idx < kW8P2cSlots; ++idx) {
          send_u8.narrow(0, 0, gu_b).copy_(u_gu.select(0, idx).view(torch::kUInt8).reshape({gu_b}));
          send_u8.narrow(0, gu_b, gs_b).copy_(u_gs.select(0, idx).view(torch::kUInt8).reshape({gs_b}));
          send_u8.narrow(0, gu_b + gs_b, dn_b).copy_(u_dn.select(0, idx).view(torch::kUInt8).reshape({dn_b}));
          send_u8.narrow(0, gu_b + gs_b + dn_b, ds_b).copy_(u_ds.select(0, idx).view(torch::kUInt8).reshape({ds_b}));
          torch::Tensor gathered = ep_group_->allgather_base_sync(send_u8).reshape({8, exp_b});
          const int delta = 1 + static_cast<int>(idx % 7);
          const int src_p = (my_rank - delta) & 7;
          const int64_t dst_slot = 48 + static_cast<int64_t>(delta - 1) * k_per_rank + (idx / 7);
          auto src = gathered.select(0, src_p);
          u_gu.select(0, dst_slot).view(torch::kUInt8).reshape({gu_b}).copy_(src.narrow(0, 0, gu_b));
          u_gs.select(0, dst_slot).view(torch::kUInt8).reshape({gs_b}).copy_(src.narrow(0, gu_b, gs_b));
          u_dn.select(0, dst_slot).view(torch::kUInt8).reshape({dn_b}).copy_(src.narrow(0, gu_b + gs_b, dn_b));
          u_ds.select(0, dst_slot).view(torch::kUInt8).reshape({ds_b}).copy_(src.narrow(0, gu_b + gs_b + dn_b, ds_b));
        }
        send_u8 = torch::Tensor();
        w4a8_->enable_p2c_decode(my_rank, kW8P2cSlots);
        c10::musa::MUSACachingAllocator::emptyCache();
        LOG_FIRST_N(INFO, 2) << "V41_W8H_P2C_DECODE_ACTIVE layer=" << config_.layer_index
                             << " rank=" << my_rank << " p2c_slots=" << kW8P2cSlots
                             << " total_slots=" << (48 + kW8P2cSlots);
      } else if (!config_.buddy_prefill && config_.layer_index >= 0 &&
          config_.layer_index < 21 && ep_group_ != nullptr &&
          ep_group_->world_size() == 8 &&
          !config_.prefill_ragged_provider.empty() &&
          w4a8_->local_expert_count() == 48 &&
          util::get_bool_env("XLLM_DSV41_PREFILL_EP_DYNAMIC_BALANCE", true) &&
          !util::get_bool_env("XLLM_DSV41_STRIDED_EXPERTS", false)) {
        static const int64_t kCacheSlots = []() {
          const char* p = std::getenv("XLLM_DSV41_EP_BALANCE_CACHE_SLOTS");
          int64_t v = (p && p[0]) ? std::stoll(p) : int64_t{20};
          return std::max<int64_t>(8, std::min<int64_t>(48, v));
        }();
        w4a8_->init_hot_slots(kCacheSlots);
        ep_hot_cache_.cap = kCacheSlots;
        auto dev = w4a8_->gate_up().device();
        ep_hot_cache_.expert_map_gpu = torch::empty(
            {384}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        ep_hot_cache_.expert_map_cpu = torch::empty(
            {384}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        ep_hot_cache_.expert_map_miss_gpu = torch::empty(
            {384}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
        ep_hot_cache_.expert_map_miss_cpu = torch::empty(
            {384}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        c10::musa::MUSACachingAllocator::emptyCache();
        LOG_FIRST_N(INFO, 2)
            << "V41_W43_UNIFIED_HOT_SLOTS_INIT layer=" << config_.layer_index
            << " slots=" << kCacheSlots;
      }
      return;
    }
    if (config_.expert_format == DeepseekV41ExpertFormat::NATIVE_FP4_MATE) {
      CHECK(weights_.epilogue[0].defined() && weights_.epilogue[1].defined());
      const torch::Tensor own_gu = config_.buddy_prefill
          ? weights_.expert[0].narrow(0, config_.own_expert_offset, own_count)
          : weights_.expert[0];
      const torch::Tensor own_gur = config_.buddy_prefill
          ? weights_.scale[0].narrow(0, config_.own_expert_offset, own_count)
          : weights_.scale[0];
      const torch::Tensor own_gue = config_.buddy_prefill
          ? weights_.epilogue[0].narrow(0, config_.own_expert_offset, own_count)
          : weights_.epilogue[0];
      const torch::Tensor own_dn = config_.buddy_prefill
          ? weights_.expert[1].narrow(0, config_.own_expert_offset, own_count)
          : weights_.expert[1];
      const torch::Tensor own_dnr = config_.buddy_prefill
          ? weights_.scale[1].narrow(0, config_.own_expert_offset, own_count)
          : weights_.scale[1];
      const torch::Tensor own_dne = config_.buddy_prefill
          ? weights_.epilogue[1].narrow(0, config_.own_expert_offset, own_count)
          : weights_.epilogue[1];
      fp4_ = std::make_unique<DeepseekV41Fp4Experts>(
          own_gu,
          own_gur,
          own_gue,
          own_dn,
          own_dnr,
          own_dne,
          config_.first_expert,
          config_.limit,
          config_.fp4_mate_dir,
          config_.fp4_m32_so_path);
      weights_.expert[0] = torch::Tensor();
      weights_.expert[1] = torch::Tensor();
      weights_.scale[0] = torch::Tensor();
      weights_.scale[1] = torch::Tensor();
      weights_.epilogue[0] = torch::Tensor();
      weights_.epilogue[1] = torch::Tensor();
      return;
    }
    CHECK(!config_.bmm_so_path.empty());
    decode_ = std::make_unique<DeepseekV41PackedRoutedExperts>(
        weights_.expert[0],
        weights_.scale[0],
        weights_.expert[1],
        weights_.scale[1],
        weights_.expert[2],
        weights_.scale[2],
        config_.first_expert,
        config_.limit,
        /*block32_quant=*/true);
    experts_.reserve(count);
    for (int64_t index = 0; index < count; ++index) {
      experts_.emplace_back(weights_.expert[0].select(0, index),
                            weights_.scale[0].select(0, index),
                            weights_.expert[1].select(0, index),
                            weights_.scale[1].select(0, index),
                            weights_.expert[2].select(0, index),
                            weights_.scale[2].select(0, index),
                            config_.limit,
                            config_.bmm_so_path,
                            config_.max_partial_bytes);
    }
  }

  torch::Tensor compute_shared_tp8_fp8(const torch::Tensor& xc, bool use_fp8_w2) const {
    const torch::Tensor packed = kernel::musa::deepseek_v41_dense_block32(
        xc, shared_w13_tp8_fp8_, shared_w13_tp8_scale_, config_.dense_prequant_directory);
    const int64_t local_inter = shared_w2_tp8_bf16_.size(1);
    const torch::Tensor mid = torch::empty({xc.size(0), local_inter}, xc.options());
    kernel::musa::deepseek_v4_shared_swiglu(packed, config_.limit, mid);
    if (use_fp8_w2 && shared_w2_tp8_fp8_pad_.defined()) {
      const int64_t pad_k = shared_w2_tp8_fp8_pad_.size(1);
      torch::Tensor mid_in = mid;
      if (pad_k > local_inter) {
        mid_in = torch::zeros({xc.size(0), pad_k}, xc.options());
        mid_in.narrow(1, 0, local_inter).copy_(mid);
      }
      return kernel::musa::deepseek_v41_dense_block32(
          mid_in, shared_w2_tp8_fp8_pad_, shared_w2_tp8_scale_pad_, config_.dense_prequant_directory);
    }
    return kernel::musa::v13_shared_w2_bf16(mid, shared_w2_tp8_bf16_);
  }

  torch::Tensor compute_shared_tp8(const torch::Tensor& input) const {
    static const bool skip_qdq =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_SKIP_QDQ", false);
    const bool do_qdq = config_.original_fp8_activation && !skip_qdq;
    torch::Tensor act = input.contiguous();
    if (do_qdq) {
      act = std::get<0>(kernel::musa::deepseek_v41_block32_qdq(act));
    }
    static const int64_t w5t_sh_ov_serial =
        util::get_int_env("XLLM_DSV41_W5T_SHARED_OV_MODE", 0);
    if (w5t_sh_ov_serial == 4 && decode_shared_tp8_fp8_ready_ && !do_qdq &&
        act.scalar_type() == torch::kBFloat16 && act.size(0) > 0 && act.size(0) <= 512 &&
        !config_.dense_prequant_directory.empty() &&
        (reinterpret_cast<uintptr_t>(act.data_ptr()) % 16) == 0 &&
        kernel::musa::deepseek_v41_dense_block32_fused_available(config_.dense_prequant_directory)) {
      LOG_FIRST_N(INFO, 2) << "V41_W5T_SHARED_FP8_SERIAL_ACTIVE rows=" << act.size(0);
      return compute_shared_tp8_fp8(act, true);
    }
    static const bool mk_late128_sh_s =
        util::get_bool_env("XLLM_DSV41_MK_LATE128_FP8_DENSE", false);
    static const int64_t mk_late128_sh_min_m =
        util::get_int_env("XLLM_DSV41_MK_LATE128_FP8_MIN_M", 161);
    if (mk_late128_sh_s && shared_late128_fp8_ready_ && !do_qdq &&
        act.size(0) >= mk_late128_sh_min_m && act.scalar_type() == torch::kBFloat16) {
      const int64_t rows = act.size(0);
      auto [xf, xs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(act);
      torch::Tensor gu = at::_scaled_mm(
          xf, shared_w13_tp8_rowfp8_t_, xs, shared_w13_tp8_rowfp8_sc_,
          std::nullopt, std::nullopt, torch::kBFloat16);
      auto [af, as] = kernel::musa::v13_mk_swiglu_rowwise_fp8_pad16(gu, rows, config_.limit);
      torch::Tensor out = at::_scaled_mm(
          af, shared_w2_tp8_rowfp8_t_, as, shared_w2_tp8_rowfp8_sc_,
          std::nullopt, std::nullopt, torch::kBFloat16).narrow(0, 0, rows);
      LOG_FIRST_N(INFO, 2) << "V41_MK_LATE128_SHARED_ROWFP8_ACTIVE rows=" << rows;
      return out;
    }
    static const bool w5u_wmma_sh_serial =
        util::get_bool_env("XLLM_DSV41_W5U_WMMA_SHARED_SERIAL", false);
    static const int64_t w5u_wmma_sh_max_rows =
        util::get_int_env("XLLM_DSV41_W5U_WMMA_SHARED_MAX_ROWS", 96);
    if (w5u_wmma_sh_serial && !do_qdq && act.size(0) > 0 &&
        act.size(0) <= w5u_wmma_sh_max_rows &&
        act.scalar_type() == torch::kBFloat16 &&
        (act.size(1) % 32) == 0 && (shared_w13_tp8_bf16_.size(0) % 16) == 0 &&
        (shared_w2_tp8_bf16_.size(1) % 32) == 0 && (shared_w2_tp8_bf16_.size(0) % 16) == 0 &&
        (reinterpret_cast<uintptr_t>(act.data_ptr()) % 16) == 0) {
      static const int64_t w9v_sh_max_m_s =
          util::get_int_env("XLLM_DSV41_W9V_SHARED_MAX_M", 0);
      if (shared_w9v_i8_ready_ && w9v_sh_max_m_s > 0 && act.size(0) <= w9v_sh_max_m_s &&
          (shared_w13_tp8_i8_.size(0) % 64) == 0 && (act.size(1) % 64) == 0 &&
          (shared_w2_tp8_i8_.size(0) % 128) == 0 && (shared_w2_tp8_i8_.size(1) % 16) == 0) {
        torch::Tensor mid = kernel::musa::v13_w9v_w8a16_shared_w13_swiglu(
            act, shared_w13_tp8_i8_, shared_w13_tp8_i8_scale_, config_.limit);
        return kernel::musa::v13_w9v_w8a16_shared_w2(
            mid, shared_w2_tp8_i8_, shared_w2_tp8_i8_scale_);
      }
      static const bool w9t_sqmma_sh_s =
          util::get_bool_env("XLLM_DSV41_W9T_SQMMA_SHARED", false);
      torch::Tensor mid = (w9t_sqmma_sh_s && act.size(0) <= 128 &&
                           (shared_w13_tp8_bf16_.size(0) % 64) == 0 &&
                           (act.size(1) % 64) == 0)
          ? kernel::musa::v13_w9t_sqmma_shared_w13_swiglu_bf16(
                act, shared_w13_tp8_bf16_, config_.limit)
          : kernel::musa::v13_w5u_wmma_shared_w13_swiglu_bf16(
                act, shared_w13_tp8_bf16_, config_.limit);
      LOG_FIRST_N(INFO, 2) << "V41_W5U_WMMA_SHARED_SERIAL_ACTIVE rows=" << act.size(0);
      return kernel::musa::v13_w5u_wmma_shared_w2_bf16(mid, shared_w2_tp8_bf16_);
    }
    static const bool w5p_gemv =
        util::get_bool_env("XLLM_DSV41_W5P_FAST_GEMV", false);
    if (w5p_gemv && !do_qdq && act.size(0) > 0 && act.size(0) <= 6 &&
        act.scalar_type() == torch::kBFloat16 && (act.size(1) % 8) == 0 &&
        (shared_w2_tp8_bf16_.size(1) % 8) == 0) {
      torch::Tensor mid = kernel::musa::v13_w5p_shared_w13_swiglu_bf16(
          act, shared_w13_tp8_bf16_, config_.limit);
      LOG_FIRST_N(INFO, 2) << "V41_W5P_FAST_SHARED_ACTIVE rows=" << act.size(0);
      return kernel::musa::v13_w5p_shared_w2_bf16(mid, shared_w2_tp8_bf16_);
    }
    const torch::Tensor packed = torch::linear(act, shared_w13_tp8_bf16_);
    torch::Tensor mid;
    if (do_qdq) {
      mid = kernel::musa::v13_shared_swiglu_qdq_split(packed, config_.limit);
    } else {
      mid = torch::empty({input.size(0), shared_w2_tp8_bf16_.size(1)},
                         input.options());
      kernel::musa::deepseek_v4_shared_swiglu(packed, config_.limit, mid);
    }
    return torch::linear(mid, shared_w2_tp8_bf16_).contiguous();
  }

  // Wave 5A-8: sub-block helpers for MUSA-Graph decode profiler.
  bool is_dense() const { return config_.dense; }
  bool decode_shared_tp8_ready() const { return decode_shared_tp8_ready_; }
  ProcessGroup* ep_group() const { return ep_group_; }
  std::tuple<torch::Tensor, torch::Tensor> profile_gate(
      const torch::Tensor& input,
      const std::optional<torch::Tensor>& input_ids) {
    return gate_->forward(input, input_ids);
  }
  // W8_XRAY_MOE_ACCESSOR
  const DeepseekV41W4A8Experts* w4a8_ptr() const { return w4a8_.get(); }
  torch::Tensor profile_dense_ffn(const torch::Tensor& input) {
    return shared_.forward(input);
  }
  torch::Tensor profile_w4a8(const torch::Tensor& input,
                             const torch::Tensor& indices,
                             const torch::Tensor& route_weights) {
    if (fp4_ != nullptr) {
      return fp4_->forward(input, indices, route_weights, /*output_bf16=*/true);
    }
    return forward_w4a8(input, indices, route_weights, /*output_bf16=*/true);
  }

  torch::Tensor forward(const torch::Tensor& input,
                        const std::optional<torch::Tensor>& input_ids,
                        DeepseekV41FusedMhcTail* fused_mhc = nullptr) {
    const DeepseekV41ProfileRange range("V41/MoE");
    if (config_.dense) {
      return shared_.forward(input);
    }
    torch::Tensor shared_local;
    // W5K_PURE_SHARED_OVERLAP: Dedicated high-priority side stream running 100% pure-MUSA
    // (ZERO muBLAS!) v13_shared_w13_swiglu_bf16 + v13_shared_w2_bf16 completely hidden behind gate+w4a8!
    struct W5kPureSharedStream {
      c10::Stream side;
      c10::Event fork_ev;
      c10::Event join_ev;
      explicit W5kPureSharedStream(const torch::Device& dev)
          : side(c10::musa::getStreamFromPool(/*isHighPriority=*/true, dev.index()).unwrap()),
            fork_ev(dev.type()),
            join_ev(dev.type()) {}
      static W5kPureSharedStream& for_device(const torch::Device& dev) {
        static std::mutex mu;
        static std::unordered_map<int32_t, std::unique_ptr<W5kPureSharedStream>> map;
        std::lock_guard<std::mutex> lk(mu);
        auto& ptr = map[dev.index()];
        if (!ptr) ptr = std::make_unique<W5kPureSharedStream>(dev);
        return *ptr;
      }
    };
    W5kPureSharedStream* pure_sh_ctx = nullptr;
    static const bool pure_shared_overlap =
        util::get_bool_env("XLLM_DSV41_DECODE_PURE_SHARED_OVERLAP", false);
    static const bool skip_qdq_pure =
        util::get_bool_env("XLLM_DSV41_DECODE_TP8_SKIP_QDQ", false);
    const bool do_qdq_pure = config_.original_fp8_activation && !skip_qdq_pure;
    static const int64_t tp8_max_rows =
        util::get_int_env("XLLM_DSV41_DECODE_TP8_MAX_ROWS", 128);
    static const int64_t pure_sh_max_rows =
        util::get_int_env("XLLM_DSV41_DECODE_PURE_SHARED_MAX_ROWS", 6);
    static const bool w5u_wmma_sh_ov =
        util::get_bool_env("XLLM_DSV41_W5U_WMMA_SHARED_OVERLAP", false);
    static const int64_t w5u_wmma_sh_ov_max =
        util::get_int_env("XLLM_DSV41_W5U_WMMA_SHARED_MAX_ROWS", 96);
    if (w5u_wmma_sh_ov && !config_.shared_expert_tp_reduce &&
        decode_shared_tp8_ready_ && !do_qdq_pure &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= w5u_wmma_sh_ov_max &&
        (input.size(1) % 32) == 0 && (shared_w13_tp8_bf16_.size(0) % 16) == 0 &&
        (shared_w2_tp8_bf16_.size(1) % 32) == 0 && (shared_w2_tp8_bf16_.size(0) % 16) == 0) {
      const c10::Stream main_s =
          c10::musa::getCurrentMUSAStream(input.device().index()).unwrap();
      auto& ctx = W5kPureSharedStream::for_device(input.device());
      torch::Tensor xc = input.contiguous();
      if (ctx.side != main_s && (reinterpret_cast<uintptr_t>(xc.data_ptr()) % 16) == 0) {
        pure_sh_ctx = &ctx;
        ctx.fork_ev.record(main_s);
        ctx.fork_ev.block(ctx.side);
        const c10::impl::VirtualGuardImpl impl(ctx.side.device_type());
        impl.recordDataPtrOnStream(xc.storage().data_ptr(), ctx.side);
        {
          c10::StreamGuard sg(ctx.side);
          static const bool mk_late128_sh_ov =
              util::get_bool_env("XLLM_DSV41_MK_LATE128_FP8_DENSE", false);
          static const int64_t w9v_sh_max_m =
              util::get_int_env("XLLM_DSV41_W9V_SHARED_MAX_M", 0);
          static const int64_t mk_late128_sh_ov_min_m =
              util::get_int_env("XLLM_DSV41_MK_LATE128_FP8_MIN_M", 161);
          if (mk_late128_sh_ov && shared_late128_fp8_ready_ && xc.size(0) >= mk_late128_sh_ov_min_m) {
            const int64_t rows = xc.size(0);
            auto [xf, xs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(xc);
            torch::Tensor gu = at::_scaled_mm(
                xf, shared_w13_tp8_rowfp8_t_, xs, shared_w13_tp8_rowfp8_sc_,
                std::nullopt, std::nullopt, torch::kBFloat16);
            auto [af, as] = kernel::musa::v13_mk_swiglu_rowwise_fp8_pad16(gu, rows, config_.limit);
            shared_local = at::_scaled_mm(
                af, shared_w2_tp8_rowfp8_t_, as, shared_w2_tp8_rowfp8_sc_,
                std::nullopt, std::nullopt, torch::kBFloat16).narrow(0, 0, rows);
            LOG_FIRST_N(INFO, 2) << "V41_MK_LATE128_SHARED_OV_ROWFP8_ACTIVE rows=" << rows;
          } else if (shared_w9v_i8_ready_ && w9v_sh_max_m > 0 && xc.size(0) <= w9v_sh_max_m &&
              (shared_w13_tp8_i8_.size(0) % 64) == 0 && (xc.size(1) % 64) == 0 &&
              (shared_w2_tp8_i8_.size(0) % 128) == 0 && (shared_w2_tp8_i8_.size(1) % 16) == 0) {
            torch::Tensor mid = kernel::musa::v13_w9v_w8a16_shared_w13_swiglu(
                xc, shared_w13_tp8_i8_, shared_w13_tp8_i8_scale_, config_.limit);
            shared_local = kernel::musa::v13_w9v_w8a16_shared_w2(
                mid, shared_w2_tp8_i8_, shared_w2_tp8_i8_scale_);
          } else {
            static const bool w9t_sqmma_sh =
                util::get_bool_env("XLLM_DSV41_W9T_SQMMA_SHARED", false);
            torch::Tensor mid = (w9t_sqmma_sh && xc.size(0) <= 128 &&
                                 (shared_w13_tp8_bf16_.size(0) % 64) == 0 &&
                                 (xc.size(1) % 64) == 0)
                ? kernel::musa::v13_w9t_sqmma_shared_w13_swiglu_bf16(
                      xc, shared_w13_tp8_bf16_, config_.limit)
                : kernel::musa::v13_w5u_wmma_shared_w13_swiglu_bf16(
                      xc, shared_w13_tp8_bf16_, config_.limit);
            shared_local = kernel::musa::v13_w5u_wmma_shared_w2_bf16(mid, shared_w2_tp8_bf16_);
          }
        }
        ctx.join_ev.record(ctx.side);
        LOG_FIRST_N(INFO, 2)
            << "V41_W5U_WMMA_SHARED_OVERLAP_ACTIVE rows=" << input.size(0);
      }
    }
    static const int64_t w5t_sh_ov =
        util::get_int_env("XLLM_DSV41_W5T_SHARED_OV_MODE", 0);
    if ((w5t_sh_ov == 1 || w5t_sh_ov == 2) && !config_.shared_expert_tp_reduce &&
        decode_shared_tp8_ready_ && decode_shared_tp8_fp8_ready_ && !do_qdq_pure &&
        !config_.dense_prequant_directory.empty() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= tp8_max_rows &&
        kernel::musa::deepseek_v41_dense_block32_fused_available(config_.dense_prequant_directory)) {
      const c10::Stream main_s =
          c10::musa::getCurrentMUSAStream(input.device().index()).unwrap();
      auto& ctx = W5kPureSharedStream::for_device(input.device());
      torch::Tensor xc = input.contiguous();
      if (ctx.side != main_s && (reinterpret_cast<uintptr_t>(xc.data_ptr()) % 16) == 0) {
        pure_sh_ctx = &ctx;
        ctx.fork_ev.record(main_s);
        ctx.fork_ev.block(ctx.side);
        const c10::impl::VirtualGuardImpl impl(ctx.side.device_type());
        impl.recordDataPtrOnStream(xc.storage().data_ptr(), ctx.side);
        {
          c10::StreamGuard sg(ctx.side);
          shared_local = compute_shared_tp8_fp8(xc, w5t_sh_ov == 2);
        }
        ctx.join_ev.record(ctx.side);
        LOG_FIRST_N(INFO, 2) << "V41_W5T_FP8_SHARED_OVERLAP_ACTIVE mode=" << w5t_sh_ov
                             << " rows=" << input.size(0);
      }
    }
    if (!pure_sh_ctx && pure_shared_overlap && !config_.shared_expert_tp_reduce &&
        decode_shared_tp8_ready_ && !do_qdq_pure &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= pure_sh_max_rows &&
        (input.size(1) % 8) == 0 && (shared_w2_tp8_bf16_.size(1) % 8) == 0) {
      const c10::Stream main_s =
          c10::musa::getCurrentMUSAStream(input.device().index()).unwrap();
      auto& ctx = W5kPureSharedStream::for_device(input.device());
      if (ctx.side != main_s) {
        pure_sh_ctx = &ctx;
        torch::Tensor xc = input.contiguous();
        ctx.fork_ev.record(main_s);
        ctx.fork_ev.block(ctx.side);
        const c10::impl::VirtualGuardImpl impl(ctx.side.device_type());
        impl.recordDataPtrOnStream(xc.storage().data_ptr(), ctx.side);
        {
          c10::StreamGuard sg(ctx.side);
          torch::Tensor mid = kernel::musa::v13_shared_w13_swiglu_bf16(
              xc, shared_w13_tp8_bf16_, config_.limit);
          shared_local = kernel::musa::v13_shared_w2_bf16(mid, shared_w2_tp8_bf16_);
        }
        ctx.join_ev.record(ctx.side);
        LOG_FIRST_N(INFO, 2)
            << "V41_W5K_PURE_SHARED_OVERLAP_ACTIVE rows=" << input.size(0);
      }
    }
    const bool overlap_tp8_shared =
        !pure_sh_ctx && !config_.shared_expert_tp_reduce && decode_shared_tp8_ready_ &&
        verify_shared_overlap_ != nullptr && input.size(0) > 1 &&
        input.size(0) <= tp8_max_rows && verify_shared_overlap_->can_fork();
    if (overlap_tp8_shared) {
      shared_local = verify_shared_overlap_->launch(
          input, [&]() { return compute_shared_tp8(input); });
      LOG_FIRST_N(INFO, 2)
          << "V41_W5A_DECODE_SHARED_TP8_OVERLAP_ACTIVE rows=" << input.size(0);
    } else if (config_.shared_expert_tp_reduce && verify_shared_overlap_ &&
               input.size(0) > 1 && input.size(0) <= 384 &&
               verify_shared_overlap_->can_fork()) {
      shared_local = verify_shared_overlap_->launch(
          input, [&]() { return shared_.forward(input).to(torch::kFloat32); });
      LOG_FIRST_N(INFO, 1)
          << "Native V4.1 overlaps shared and routed verify experts: rows="
          << input.size(0);
    }
    torch::Tensor route_weights;
    torch::Tensor indices;
    {
      const DeepseekV41ProfileRange gate_range("V41/MoE/gate");
      std::tie(route_weights, indices) = gate_->forward(input, input_ids);
    }
    if (config_.dp_moe) {
      return forward_dp_moe(input, indices, route_weights);
    }
    if (config_.deep_ep_ll) {
      CHECK(!config_.shared_expert_tp_reduce);
      CHECK(w4a8_ != nullptr || fp4_ != nullptr);
      const int64_t capacity = config_.deep_ep_ll->capacity();
      std::vector<torch::Tensor> chunks;
      chunks.reserve((input.size(0) + capacity - 1) / capacity);
      for (int64_t start = 0; start < input.size(0); start += capacity) {
        const int64_t count = std::min(capacity, input.size(0) - start);
        chunks.emplace_back(forward_dispatched(
            input.narrow(0, start, count).contiguous(),
            indices.narrow(0, start, count).contiguous(),
            route_weights.narrow(0, start, count).contiguous()));
      }
      CHECK(!chunks.empty());
      torch::Tensor output =
          chunks.size() == 1 ? chunks.front() : torch::cat(chunks, 0);
      // LL combine already applies routing weights and merges every expert.
      // Add the full owner shared expert once, with no routed TP/EP sum.
      return (output.to(torch::kFloat32) +
              shared_.forward(input).to(torch::kFloat32))
          .to(input.scalar_type());
    }
    static const bool tp8_custom_ar_bf16 =
        util::get_bool_env("XLLM_DSV41_CUSTOM_AR_BF16", false);
    static const bool direct_bf16_decode =
        util::get_bool_env("XLLM_DSV41_DECODE_DIRECT_BF16_MOE", true);
    const bool use_direct_bf16_decode =
        direct_bf16_decode && tp8_custom_ar_bf16 &&
        is_fast_w4_expert_format(config_.expert_format) &&
        config_.decode_ep_custom_allreduce && decode_shared_tp8_ready_ &&
        !config_.shared_expert_tp_reduce && ep_group_ != nullptr &&
        ep_group_->world_size() > 1 && input.size(0) > 0 &&
        input.size(0) <= util::get_int_env("XLLM_DSV41_PREFILL_DIRECT_BF16_MAX_ROWS", 128) &&
        input.scalar_type() == torch::kBFloat16;
    static const bool fused_w4a8_ar_mhc =
        util::get_bool_env("XLLM_DSV41_DECODE_W4A8_AR_MHC_FUSED", true);
    static const bool fused_ar_mhc_top =
        util::get_bool_env("XLLM_DSV41_DECODE_AR_MHC_FUSED", true);
    static const bool w6g_ov_fused_w4a8 =
        util::get_bool_env("XLLM_DSV41_W6G_OVERLAP_FUSED_W4A8", true);
    static const int64_t w7f_moe_ar_mhc_max_m = []() {
      const int64_t w4 = util::get_int_env("XLLM_DSV41_DECODE_W4A8_AR_MHC_FUSED_MAX_M", 0);
      return w4 > 0 ? w4 : util::get_int_env("XLLM_DSV41_DECODE_AR_MHC_FUSED_MAX_M", 0);
    }();
    const int64_t eff_w4_ar_max_m =
        w7f_moe_ar_mhc_max_m > 0 ? std::min<int64_t>(128, w7f_moe_ar_mhc_max_m) : 128;
    // W8B_BYPASS_OLD_FUSED_W4A8: use Wave 8B WMMA W4A8 + Wave 8C fast 2-stage AR+mHC instead of old 16lookup!
    const bool use_w8_wmma_here = (w4a8_ != nullptr && w4a8_->can_w8_wmma(input, indices));
    if (fused_w4a8_ar_mhc && fused_ar_mhc_top && fused_mhc != nullptr &&
        !use_w8_wmma_here &&
        fused_mhc->residual != nullptr && use_direct_bf16_decode &&
        (w4a8_ != nullptr || fp4_ != nullptr) &&
        (!shared_local.defined() || w6g_ov_fused_w4a8) &&
        input.size(0) <= eff_w4_ar_max_m) {
      auto [down_raw, route_rows_raw, mapped_ids_raw, first_exp] =
          fp4_ != nullptr ? fp4_->forward_raw(input, indices)
                          : w4a8_->forward_raw(input, indices);
      torch::Tensor shared_out;
      if (shared_local.defined()) {
        if (pure_sh_ctx != nullptr) {
          const c10::Stream main_s =
              c10::musa::getCurrentMUSAStream(input.device().index()).unwrap();
          pure_sh_ctx->join_ev.block(main_s);
          const c10::impl::VirtualGuardImpl impl(main_s.device_type());
          impl.recordDataPtrOnStream(shared_local.storage().data_ptr(), main_s);
          pure_sh_ctx = nullptr;
        } else if (verify_shared_overlap_ != nullptr) {
          verify_shared_overlap_->join(shared_local);
        }
        shared_out = shared_local.contiguous();
      } else {
        shared_out = compute_shared_tp8(input);
      }
      if (fused_mhc->before_ar_join) {
        fused_mhc->before_ar_join();
      }
      std::optional<torch::Tensor> opt_hpre =
          fused_mhc->h_pre != nullptr ? std::make_optional(*fused_mhc->h_pre) : std::nullopt;
      std::optional<torch::Tensor> opt_nw =
          fused_mhc->norm_w != nullptr ? std::make_optional(*fused_mhc->norm_w) : std::nullopt;
      auto fused_res = musa_w4a8_combine_ar_mhc_custom(
          ep_group_, down_raw, mapped_ids_raw, route_rows_raw, route_weights, first_exp,
          shared_out, *fused_mhc->residual, *fused_mhc->h_post, *fused_mhc->h_comb,
          opt_hpre, opt_nw, fused_mhc->eps);
      if (fused_res.has_value()) {
        fused_mhc->res1_out = std::move(fused_res->first);
        fused_mhc->norm_out = std::move(fused_res->second);
        fused_mhc->applied = true;
        LOG_FIRST_N(INFO, 2) << "V41_W6G_FUSED_W4A8_AR_MHC_ACTIVE rows=" << input.size(0)
                             << " overlapped_shared=" << (shared_local.defined() ? 1 : 0);
        return torch::Tensor{};
      }
    }
    // Wave 5T-1 mode=3: Post-gate shared overlap (runs ONLY alongside ZERO-muBLAS w4a8!)
    if (w5t_sh_ov == 3 && !pure_sh_ctx && !shared_local.defined() &&
        !config_.shared_expert_tp_reduce && decode_shared_tp8_ready_ &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= tp8_max_rows &&
        is_fast_w4_expert_format(config_.expert_format)) {
      const c10::Stream main_s =
          c10::musa::getCurrentMUSAStream(input.device().index()).unwrap();
      auto& ctx = W5kPureSharedStream::for_device(input.device());
      if (ctx.side != main_s) {
        pure_sh_ctx = &ctx;
        torch::Tensor xc = input.contiguous();
        ctx.fork_ev.record(main_s);
        ctx.fork_ev.block(ctx.side);
        const c10::impl::VirtualGuardImpl impl(ctx.side.device_type());
        impl.recordDataPtrOnStream(xc.storage().data_ptr(), ctx.side);
        {
          c10::StreamGuard sg(ctx.side);
          shared_local = compute_shared_tp8(xc);
        }
        ctx.join_ev.record(ctx.side);
        LOG_FIRST_N(INFO, 2) << "V41_W5T_POSTGATE_SHARED_OVERLAP_ACTIVE rows=" << input.size(0);
      }
    }
    static const bool w6k_nonpart_bf16 =
        util::get_bool_env("XLLM_DSV41_W6K_NONPART_BF16_PREFILL", false);
    static const int64_t w6k_nonpart_max =
        util::get_int_env("XLLM_DSV41_W6K_NONPART_BF16_MAX_ROWS", 1536);
    static const int64_t w6k_nonpart_rag_min =
        util::get_int_env("XLLM_DSV41_RAGGED_MIN_ROWS", 1024);
    static const bool w9n_compact_pf_128_en =
        util::get_bool_env("XLLM_DSV41_W9_COMPACT_PF_128", false);
    static const bool w9w_late_ragged_128 =
        util::get_bool_env("XLLM_DSV41_W9W_LATE_RAGGED_128", false);
    const int64_t w9n_nonpart_min_rows =
        (w9n_compact_pf_128_en || w9w_late_ragged_128) ? int64_t{128} : int64_t{129};
    const bool use_w6k_nonpart_bf16 =
        w6k_nonpart_bf16 &&
        is_fast_w4_expert_format(config_.expert_format) &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) >= w9n_nonpart_min_rows && input.size(0) <= w6k_nonpart_max;
    torch::Tensor routed;
    if (config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT) {
      if (use_w6k_nonpart_bf16) {
        static const int64_t w8j_compact_pf_max =
            util::get_int_env("XLLM_DSV41_W8J_COMPACT_PREFILL_MAX_ROWS", 0);
        if (w8j_compact_pf_max > 0 && input.size(0) >= w9n_nonpart_min_rows &&
            input.size(0) <= w8j_compact_pf_max) {
          routed = w4a8_->forward_compact_prefill(
              input, indices, route_weights, /*output_bf16=*/true);
        }
        if (routed.defined()) {
          // handled by Wave 8J compact lookup prefill
        } else if (!config_.prefill_ragged_provider.empty() &&
            input.size(0) >= w6k_nonpart_rag_min) {
          const DeepseekV41ProfileRange grouped("V41/MoE/prefill_ragged");
          routed = w4a8_->forward_ragged(
              input, indices, route_weights, config_.prefill_ragged_provider,
              /*output_bf16=*/true, /*allow_buddy=*/true);
        } else if (input.size(0) > 512) {
          routed = w4a8_->forward_compact(
              input, indices, route_weights, /*output_bf16=*/true);
          if (!routed.defined()) {
            routed = forward_w4a8(
                input, indices, route_weights, /*output_bf16=*/true);
          }
        } else {
          // W9E_COMPACT_PF_128: optional 0-sync W8J compact prefill for rows in [128, 256]
          static const bool w9_compact_pf_128 =
              util::get_bool_env("XLLM_DSV41_W9_COMPACT_PF_128", false);
          if (w9_compact_pf_128 && input.size(0) >= 128 && input.size(0) <= 256) {
            routed = w4a8_->forward_compact_prefill(
                input, indices, route_weights, /*output_bf16=*/true);
          }
          if (!routed.defined()) {
            routed = forward_w4a8(
                input, indices, route_weights, /*output_bf16=*/true);
          }
        }
        LOG_FIRST_N(INFO, 2) << "V41_W6K_NONPART_BF16_PREFILL_ACTIVE rows=" << input.size(0);
      } else if (!config_.prefill_ragged_provider.empty() && input.size(0) > 384 &&
          input.size(0) <= kDeepseekV41PrefillMaxRows) {
        const DeepseekV41ProfileRange grouped("V41/MoE/prefill_ragged");
        routed = w4a8_->forward_ragged(
            input, indices, route_weights, config_.prefill_ragged_provider);
      } else {
        routed = forward_w4a8(
            input, indices, route_weights, use_direct_bf16_decode);
      }
    } else if (config_.expert_format == DeepseekV41ExpertFormat::NATIVE_FP4_MATE) {
      const bool out_bf16 = use_direct_bf16_decode || use_w6k_nonpart_bf16;
      if (input.size(0) > 128) {
        static const int64_t fp4_compact_max_rows =
            util::get_int_env("XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_ROWS", 8192);
        if (input.size(0) <= fp4_compact_max_rows) {
          routed = fp4_->forward_compact_prefill(
              input, indices, route_weights, out_bf16);
        }
        if (!routed.defined()) {
          routed = fp4_->forward_ragged(
              input, indices, route_weights, out_bf16);
        }
      } else {
        routed = fp4_->forward(input, indices, route_weights, out_bf16);
      }
    } else if (input.size(0) <= 8) {
      routed = decode_->forward(input, indices, route_weights);
    } else {
      routed = local_experts(input, indices, route_weights);
    }
    bool shared_joined_pre_ar = false;
    if (config_.shared_expert_tp_reduce) {
      CHECK(ep_group_ != nullptr && ep_group_->world_size() > 1);
      if (shared_local.defined()) {
        verify_shared_overlap_->join(shared_local);
      } else {
        shared_local = shared_.forward(input).to(torch::kFloat32);
      }
      routed.add_(shared_local);
      shared_joined_pre_ar = true;
    } else if (decode_shared_tp8_ready_ && input.size(0) > 0 &&
               (input.size(0) <= tp8_max_rows || use_w6k_nonpart_bf16)) {
      const DeepseekV41ProfileRange shared_range("V41/MoE/shared_tp8");
      static const bool shared_fused_gemv =
          util::get_bool_env("XLLM_DSV41_DECODE_SHARED_FUSED_GEMV", true);
      static const bool skip_qdq_sh =
          util::get_bool_env("XLLM_DSV41_DECODE_TP8_SKIP_QDQ", false);
      const bool do_qdq_sh = config_.original_fp8_activation && !skip_qdq_sh;
      if (shared_fused_gemv && !shared_local.defined() && !do_qdq_sh &&
          use_direct_bf16_decode && routed.scalar_type() == torch::kBFloat16 &&
          input.scalar_type() == torch::kBFloat16 && input.size(0) <= 24 &&
          (input.size(1) % 8) == 0 && (shared_w2_tp8_bf16_.size(1) % 8) == 0) {
        // Wave 5F-4: 4 kernels -> 2 kernels (fused W13+SwiGLU + fused W2+AddInplace)!
        torch::Tensor mid = kernel::musa::v13_shared_w13_swiglu_bf16(
            input, shared_w13_tp8_bf16_, config_.limit);
        kernel::musa::v13_shared_w2_add_inplace_bf16(
            mid, shared_w2_tp8_bf16_, routed);
        LOG_FIRST_N(INFO, 2)
            << "V41_W5F_SHARED_FUSED_GEMV_ACTIVE rows=" << input.size(0);
      } else {
        torch::Tensor shared_out;
        if (shared_local.defined()) {
          if (pure_sh_ctx != nullptr) {
            const c10::Stream main_s =
                c10::musa::getCurrentMUSAStream(shared_local.device().index()).unwrap();
            pure_sh_ctx->join_ev.block(main_s);
            const c10::impl::VirtualGuardImpl impl(main_s.device_type());
            impl.recordDataPtrOnStream(shared_local.storage().data_ptr(), main_s);
          } else {
            verify_shared_overlap_->join(shared_local);
          }
          shared_out = std::move(shared_local);
        } else {
          shared_out = compute_shared_tp8(input);
        }
        static const bool fused_ar_mhc =
            util::get_bool_env("XLLM_DSV41_DECODE_AR_MHC_FUSED", true);
        // W8C_EP_AR_MAX_M_128
        const int64_t eff_ep_ar_max_m =
            w7f_moe_ar_mhc_max_m > 0 ? std::min<int64_t>(128, w7f_moe_ar_mhc_max_m) : 128;
        if (fused_ar_mhc && fused_mhc != nullptr && fused_mhc->residual != nullptr &&
            use_direct_bf16_decode && routed.scalar_type() == torch::kBFloat16 &&
            shared_out.scalar_type() == torch::kBFloat16 &&
            ep_group_ != nullptr && ep_group_->world_size() > 1 &&
            config_.decode_ep_custom_allreduce && input.size(0) <= eff_ep_ar_max_m) {
          if (fused_mhc->before_ar_join) {
            fused_mhc->before_ar_join();
          }
          std::optional<torch::Tensor> opt_hpre =
              fused_mhc->h_pre != nullptr ? std::make_optional(*fused_mhc->h_pre) : std::nullopt;
          std::optional<torch::Tensor> opt_nw =
              fused_mhc->norm_w != nullptr ? std::make_optional(*fused_mhc->norm_w) : std::nullopt;
          auto fused_res = musa_allreduce_mhc_post_norm_custom(
              ep_group_, routed, shared_out, *fused_mhc->residual,
              *fused_mhc->h_post, *fused_mhc->h_comb, opt_hpre, opt_nw, fused_mhc->eps);
          if (fused_res.has_value()) {
            fused_mhc->res1_out = std::move(fused_res->first);
            fused_mhc->norm_out = std::move(fused_res->second);
            fused_mhc->applied = true;
            LOG_FIRST_N(INFO, 2) << "V41_W5G_FUSED_MOE_AR_ADD_MHC_ACTIVE rows=" << input.size(0);
            return torch::Tensor{};
          }
        }
        if ((use_direct_bf16_decode || use_w6k_nonpart_bf16) &&
            routed.scalar_type() == torch::kBFloat16 &&
            shared_out.scalar_type() == torch::kBFloat16) {
          kernel::musa::deepseek_v41_bf16_add_fp32_inplace(routed, shared_out);
          LOG_FIRST_N(INFO, 2)
              << "V41_D1D2_DIRECT_BF16_DECODE_ACTIVE rows=" << input.size(0);
        } else {
          routed.add_(shared_out.to(torch::kFloat32));
        }
      }
      shared_joined_pre_ar = true;
    }
    if (ep_group_ != nullptr && ep_group_->world_size() > 1) {
      const DeepseekV41ProfileRange reduction_range(
          "V41/MoE/EP_allreduce",
          /*layer=*/-1,
          /*tokens=*/routed.size(0),
          /*context=*/-1,
          /*payload_bytes=*/static_cast<int64_t>(routed.nbytes()),
          /*group_size=*/ep_group_->world_size());
      static const bool mk_late128_mccl_ar =
          util::get_bool_env("XLLM_DSV41_MK_LATE128_MCCL_AR", !util::get_bool_env("XLLM_DSV41_PREFILL_CUSTOM_ALLREDUCE", false));
      const int64_t custom_rows = config_.verify_custom_allreduce ? 384 : 16;
      if (!(mk_late128_mccl_ar && input.size(0) == 128) &&
          ((config_.decode_ep_custom_allreduce && input.size(0) > 0 &&
            input.size(0) <= custom_rows) ||
           (config_.prefill_custom_allreduce && input.size(0) > 6 &&
            input.size(0) <= 512))) {
        torch::Tensor ar_in =
            (tp8_custom_ar_bf16 && routed.scalar_type() != torch::kBFloat16)
                ? routed.to(torch::kBFloat16)
                : routed;
        std::optional<torch::Tensor> reduced =
            musa_allreduce_tp_custom(ep_group_, ar_in);
        CHECK(reduced.has_value())
            << "Selected native V4.1 decode EP custom reduction is unsupported";
        routed = std::move(reduced.value());
        LOG_FIRST_N(INFO, 1)
            << "Native V4.1 decode routed EP backend=custom, group_size="
            << ep_group_->world_size() << ", bytes=" << routed.nbytes();
      } else if (use_w6k_nonpart_bf16 && routed.scalar_type() == torch::kBFloat16 &&
                 input.size(0) <= 2048) {  // W8P_MOE_AR_CAP_2048
        if (auto reduced = musa_allreduce_tp_custom(ep_group_, routed)) {
          routed = std::move(reduced.value());
        } else {
          ep_group_->allreduce(routed);
        }
      } else {
        ep_group_->allreduce(routed);
      }
    }
    if (!shared_joined_pre_ar) {
      routed.add_(forward_shared(input).to(torch::kFloat32));
    }
    return routed.scalar_type() == input.scalar_type()
               ? routed
               : routed.to(input.scalar_type());
  }

  // Wave 5E-4 (Claude R31): eligible static FP8 scale for producer-fused post-attention norm!
  std::optional<double> prefill_fused_fp8_local_scale(int64_t total_rows) const {
    static const bool mhc_fused_fp8 =
        util::get_bool_env("XLLM_DSV41_MHC_FUSED_FP8", true);
    static const bool prefill_fp8_ep_gather =
        util::get_bool_env("XLLM_DSV41_PREFILL_FP8_EP_GATHER", false);
    static const int64_t ragged_min_rows =
        util::get_int_env("XLLM_DSV41_RAGGED_MIN_ROWS", 1024);
    if (!mhc_fused_fp8 || !prefill_fp8_ep_gather || config_.dense ||
        !config_.prefill_gate_row_partition || ep_group_ == nullptr ||
        ep_group_->world_size() != 8 || !config_.w4a8_static_activation ||
        config_.prefill_ragged_provider.empty() ||
        weights_.expert_input_scale.empty() ||
        !(weights_.expert_input_scale[0] > 0.0) ||
        total_rows < ragged_min_rows ||
        total_rows > kDeepseekV41PrefillMaxRows) {
      return std::nullopt;
    }
    return weights_.expert_input_scale[0];
  }

  torch::Tensor forward_partitioned_prefill(
      const torch::Tensor& local,
      const std::optional<torch::Tensor>& input_ids,
      const std::optional<torch::Tensor>& local_fp8 = std::nullopt) {
    const DeepseekV41ProfileRange range("V41/MoE/partitioned");
    static const bool prefill_alloc_warmup =
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOC_WARMUP", true);
    static bool alloc_warmup_done = false;
    if (prefill_alloc_warmup && !alloc_warmup_done && !config_.dense) {
      alloc_warmup_done = true;
      try {
        auto tmp = torch::empty({256LL * 1024 * 1024},
                                local.options().dtype(torch::kByte));
        (void)tmp;
      } catch (...) {}
    }
    if (config_.dense) {
      return shared_.forward(local);
    }
    CHECK((w4a8_ != nullptr || fp4_ != nullptr) && ep_group_ != nullptr);
    CHECK(!config_.deep_ep_ll && !config_.shared_expert_tp_reduce &&
          !config_.prefill_custom_allreduce);
    static const bool prefill_fp8_ep_gather =
        util::get_bool_env("XLLM_DSV41_PREFILL_FP8_EP_GATHER", false);
    static const bool prefill_bf16_ep_reduce =
        util::get_bool_env("XLLM_DSV41_PREFILL_BF16_EP_REDUCE", false);
    const int64_t rows = local.size(0) * ep_group_->world_size();
    static const int64_t ragged_min_rows =
        util::get_int_env("XLLM_DSV41_RAGGED_MIN_ROWS", 1024);
    const bool fp8_eligible =
        prefill_fp8_ep_gather && config_.prefill_gate_row_partition &&
        ep_group_->world_size() == 8 && config_.w4a8_static_activation &&
        !config_.prefill_ragged_provider.empty() &&
        !weights_.expert_input_scale.empty() &&
        weights_.expert_input_scale[0] > 0.0 && rows >= ragged_min_rows &&
        rows <= kDeepseekV41PrefillMaxRows;
    if (fp8_eligible && !common_gather_scale_.has_value()) {
      common_gather_scale_ = check_common_gather_scale(
          ep_group_, weights_.expert_input_scale[0], local.options());
    }
    static const bool overlap_shared_rs =
        util::get_bool_env("XLLM_DSV41_PREFILL_SHARED_RS_OVERLAP", true);
    static const bool late_shared_overlap =
        util::get_bool_env("XLLM_DSV41_LATE_SHARED_OVERLAP", false);
    torch::Tensor shared_out;
    SharedOverlapStream* overlap_ctx = nullptr;
    const c10::Stream main_stream =
        c10::musa::getCurrentMUSAStream(local.device().index()).unwrap();
    const c10::impl::VirtualGuardImpl stream_impl(local.device().type());
    auto launch_shared_overlap = [&]() {
      if (overlap_shared_rs && overlap_ctx == nullptr && local.size(0) >= 16) {
        SharedOverlapStream& ctx = shared_overlap_stream(local.device());
        if (ctx.stream != main_stream) {
          overlap_ctx = &ctx;
          ctx.fork_event.record(main_stream);
          ctx.fork_event.block(ctx.stream);
          stream_impl.recordDataPtrOnStream(local.storage().data_ptr(),
                                            ctx.stream);
          {
            const c10::StreamGuard guard(ctx.stream);
            const DeepseekV41ProfileRange shared_range("V41/MoE/shared_overlap");
            shared_out = shared_.forward(local);
          }
          ctx.join_event.record(ctx.stream);
        }
      }
    };
    static const bool mk_deep_prof_moe =
        util::get_bool_env("XLLM_V41_MK_DEEP_PROF", false);
    static int mk_moe_prof_cnt = 0;
    const bool do_moe_prof = mk_deep_prof_moe && ep_group_ != nullptr &&
        ep_group_->rank() == 0 && (config_.layer_index == 0 || config_.layer_index == 4) &&
        (local.size(0) * ep_group_->world_size() >= 256) && mk_moe_prof_cnt < 30;
    auto moe_now_us = []() -> double {
      return std::chrono::duration<double, std::micro>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    auto moe_sync = [&]() {
      c10::musa::getCurrentMUSAStream(local.device().index()).synchronize();
    };
    double mp_t0 = 0.0, mp_t1 = 0.0, mp_t2 = 0.0, mp_t3 = 0.0, mp_t4 = 0.0, mp_t5 = 0.0;
    if (do_moe_prof) { moe_sync(); mp_t0 = moe_now_us(); }
    if (!late_shared_overlap) {
      launch_shared_overlap();
    }
    const bool packed_fp8 = fp8_eligible && common_gather_scale_.value_or(false);
    static const bool fp4_prefill_fp8_ag =
        util::get_bool_env("XLLM_DSV41_FP4_PREFILL_FP8_AG", false);
    const bool fp4_packed_fp8 =
        fp4_ != nullptr && fp4_prefill_fp8_ag &&
        config_.prefill_gate_row_partition &&
        ep_group_->world_size() == 8 &&
        local.scalar_type() == torch::kBFloat16 &&
        (local.size(1) % 16) == 0 &&
        local.size(0) > 0;
    static const bool w6p_ipc_ag =
        util::get_bool_env("XLLM_DSV41_W6P_IPC_PREFILL_AG", false);
    static const bool fp4_prefill_fuse_gate_ag_en = util::get_bool_env(
        "XLLM_DSV41_FP4_PREFILL_FUSE_GATE_AG", /*defaultValue=*/true);
    static const int64_t fp4_fuse_min_rows = util::get_int_env(
        "XLLM_DSV41_FP4_PREFILL_FUSE_GATE_AG_MIN_ROWS", /*defaultValue=*/1024);
    static const int64_t fp4_fuse_max_rows = util::get_int_env(
        "XLLM_DSV41_FP4_PREFILL_FUSE_GATE_AG_MAX_ROWS", /*defaultValue=*/8192);
    // Select the collective using only rank-invariant conditions.
    const bool fp4_fuse_gate_ag = fp4_packed_fp8 && !packed_fp8 &&
                                  !w6p_ipc_ag && fp4_prefill_fuse_gate_ag_en &&
                                  rows >= fp4_fuse_min_rows &&
                                  rows <= fp4_fuse_max_rows;
    const torch::Tensor to_send =
        packed_fp8
            ? (local_fp8.has_value() && local_fp8->defined()
                   ? local_fp8->contiguous()
                   : kernel::musa::deepseek_v41_pack_gather_fp8(
                         local.contiguous(), weights_.expert_input_scale[0]))
            : (fp4_fuse_gate_ag
                   ? torch::Tensor()
                   : (fp4_packed_fp8
                          ? kernel::musa::deepseek_v41_fp4_pack_gather_fp8(
                                local.contiguous())
                          : local));
    if (do_moe_prof) { moe_sync(); mp_t1 = moe_now_us(); }
    static const bool overlap_input_ag_gate =
        util::get_bool_env("XLLM_DSV41_OVERLAP_INPUT_AG_GATE", false);
    torch::Tensor input;
    torch::Tensor weights;
    torch::Tensor indices;
    static const int64_t w6p_ipc_ag_max =
        util::get_int_env("XLLM_DSV41_W6P_IPC_PREFILL_AG_MAX_BYTES", 2097152);
    static const bool fuse_moe_fp8_gate_ag = []() {
      const char* e_w6p = std::getenv("XLLM_DSV41_W6P_FUSE_MOE_FP8_GATE_AG");
      const char* e_mk = std::getenv("XLLM_DSV41_MK_PF_FUSE_FP8_GATE_AG");
      if ((e_w6p != nullptr && e_w6p[0] == '0' && e_w6p[1] == '\0') ||
          (e_mk != nullptr && e_mk[0] == '0' && e_mk[1] == '\0')) {
        return false;
      }
      if ((e_w6p != nullptr && e_w6p[0] == '1' && e_w6p[1] == '\0') ||
          (e_mk != nullptr && e_mk[0] == '1' && e_mk[1] == '\0')) {
        return true;
      }
      return true;
    }();
    if (fuse_moe_fp8_gate_ag && packed_fp8 && !w6p_ipc_ag &&
        config_.prefill_gate_row_partition && ep_group_->world_size() == 8 &&
        to_send.dim() == 2 && to_send.scalar_type() == torch::kUInt8 &&
        (to_send.size(1) % 16) == 0) {
      const int64_t lrows = local.size(0);
      const int64_t total_g = lrows * ep_group_->world_size();
      std::optional<torch::Tensor> local_ids;
      if (input_ids.has_value() && input_ids->defined()) {
        CHECK_EQ(input_ids->numel(), total_g);
        local_ids =
            input_ids->reshape({-1}).narrow(0, ep_group_->rank() * lrows, lrows);
      }
      torch::Tensor lw;
      torch::Tensor li;
      {
        const DeepseekV41ProfileRange gate_range("V41/MoE/gate");
        std::tie(lw, li) = gate_->forward(local, local_ids);
      }
      CHECK_EQ(lw.scalar_type(), torch::kFloat32);
      CHECK_EQ(li.scalar_type(), torch::kInt64);
      const int64_t topk_gate = lw.size(1);
      torch::Tensor packed_u8 = kernel::musa::deepseek_v41_prefill_pack_fp8_gate_u8(
          to_send.contiguous(), lw.contiguous(), li.contiguous());
      torch::Tensor all_packed;
      {
        const DeepseekV41ProfileRange agrange("V41/MoE/fused_fp8_gate_ag");
        all_packed = ep_group_->allgather_base_sync(packed_u8)
                         .contiguous()
                         .reshape({total_g, packed_u8.size(1)});
      }
      std::tie(input, weights, indices) =
          kernel::musa::deepseek_v41_prefill_unpack_fp8_gate_u8(
              all_packed, to_send.size(1), topk_gate);
      LOG_FIRST_N(INFO, 2)
          << "V41_W6P_FUSE_MOE_FP8_GATE_AG_ACTIVE rows=" << total_g
          << " stride_b=" << packed_u8.size(1) << " topk=" << topk_gate;
    } else if (fp4_fuse_gate_ag) {
      const int64_t lrows = local.size(0);
      const int64_t total_g = rows;
      std::optional<torch::Tensor> local_ids;
      if (input_ids.has_value() && input_ids->defined()) {
        CHECK_EQ(input_ids->numel(), total_g);
        local_ids = input_ids->reshape({-1}).narrow(
            0, ep_group_->rank() * lrows, lrows);
      }
      torch::Tensor lw;
      torch::Tensor li;
      {
        const DeepseekV41ProfileRange gate_range("V41/MoE/gate");
        std::tie(lw, li) = gate_->forward(local, local_ids);
      }
      const int64_t topk_gate = lw.size(1);
      const torch::Tensor packed_u8 =
          kernel::musa::deepseek_v41_fp4_pack_gather_fp8_gate_u8(
              local.contiguous(), lw.contiguous(), li.contiguous());
      torch::Tensor all_packed;
      {
        const DeepseekV41ProfileRange ag_range("V41/MoE/fp4_fused_fp8_gate_ag");
        all_packed =
            ep_group_->allgather_base_sync(packed_u8).contiguous().reshape(
                {total_g, packed_u8.size(1)});
      }
      std::tie(weights, indices) =
          kernel::musa::deepseek_v41_fp4_unpack_gate_from_packed_u8(
              all_packed, local.size(1), topk_gate);
      input = all_packed.narrow(1, 0, local.size(1) + 16);
      LOG_FIRST_N(INFO, 2) << "V41_FP4_PREFILL_FUSE_GATE_AG_ACTIVE rows="
                           << total_g << " stride_b=" << packed_u8.size(1)
                           << " topk=" << topk_gate;
    } else if (overlap_input_ag_gate && config_.prefill_gate_row_partition &&
        ep_group_->world_size() == 8 && to_send.dim() == 2 &&
        to_send.is_contiguous()) {
      // W6P-1: Use fast direct MTLink IPC AllGather whenever to_send <= 2MB/rank (covers ALL L0..39 real prefills!)
      bool used_ipc_in_ag = false;
      torch::Tensor ag_out;
      decltype(ep_group_->allgather_base_async(to_send, ag_out)) ag_in_work{};
      if (w6p_ipc_ag && static_cast<int64_t>(to_send.nbytes()) <= w6p_ipc_ag_max) {
        torch::Tensor ts_c = to_send.contiguous();
        if (auto cag = musa_allgather_custom(ep_group_, ts_c)) {
          input = cag->reshape({-1, to_send.size(1)});
          used_ipc_in_ag = true;
          LOG_FIRST_N(INFO, 4) << "V41_W6P_MOE_IPC_INPUT_AG_ACTIVE rows=" << input.size(0)
                               << " send_bytes=" << ts_c.nbytes();
        }
      }
      if (!used_ipc_in_ag) {
        ag_out = torch::empty(
            {ep_group_->world_size(), to_send.size(0), to_send.size(1)},
            to_send.options());
        ag_in_work = ep_group_->allgather_base_async(to_send, ag_out);
      }
      torch::Tensor packed_gate;
      int64_t topk_gate = 0;
      {
        const DeepseekV41ProfileRange gate_range("V41/MoE/gate");
        const int64_t lrows = local.size(0);
        const int64_t total_g = lrows * ep_group_->world_size();
        std::optional<torch::Tensor> local_ids;
        if (input_ids.has_value() && input_ids->defined()) {
          CHECK_EQ(input_ids->numel(), total_g);
          local_ids =
              input_ids->reshape({-1}).narrow(0, ep_group_->rank() * lrows, lrows);
        }
        const auto [lw, li] = gate_->forward(local, local_ids);
        CHECK_EQ(lw.scalar_type(), torch::kFloat32);
        CHECK_EQ(li.scalar_type(), torch::kInt64);
        topk_gate = lw.size(1);
        packed_gate = torch::cat({lw.view(torch::kInt32), li.to(torch::kInt32)}, 1);
      }
      if (!used_ipc_in_ag) {
        ag_in_work->wait();
        input = ag_out.reshape({-1, to_send.size(1)});
      }
      {
        const DeepseekV41ProfileRange grange("V41/MoE/gate_rows_allgather");
        static const bool w6j_gate_ipc =
            util::get_bool_env("XLLM_DSV41_W6J_PREFILL_GATE_IPC_AG", false);
        torch::Tensor pg_c = packed_gate.contiguous();
        torch::Tensor all;
        if (w6j_gate_ipc && static_cast<int64_t>(pg_c.nbytes()) <= 262144) {
          if (auto cag = musa_allgather_custom(ep_group_, pg_c)) {
            all = cag->reshape({local.size(0) * ep_group_->world_size(), 2 * topk_gate});
          }
        }
        if (!all.defined()) {
          all = ep_group_->allgather_base_sync(pg_c)
                    .reshape({local.size(0) * ep_group_->world_size(), 2 * topk_gate});
        }
        weights = all.narrow(1, 0, topk_gate).contiguous().view(torch::kFloat32);
        indices = all.narrow(1, topk_gate, topk_gate).to(torch::kInt64).contiguous();
      }
      LOG_FIRST_N(INFO, 2)
          << "V41_W45_OVERLAP_INPUT_AG_GATE_ACTIVE rows=" << input.size(0)
          << " late_shared=" << late_shared_overlap << " ipc_in=" << used_ipc_in_ag;
    } else {
      static const bool ipc_tiny_prefill =
          util::get_bool_env("XLLM_DSV41_PREFILL_IPC_SMALL_COLL", false);
      torch::Tensor ts_c = to_send.contiguous();
      // Wave 5D-2: Strictly cap prefill IPC AG <= 512KB/rank so it stays well inside [0..4MB).
      if (ipc_tiny_prefill && static_cast<int64_t>(ts_c.nbytes()) <= 524288) {
        if (auto cag = musa_allgather_custom(ep_group_, ts_c)) {
          input = cag->reshape({-1, to_send.size(1)});
        }
      }
      if (!input.defined()) {
        input = ep_group_->allgather_base_sync(ts_c).reshape({-1, to_send.size(1)});
      }
      {
        const DeepseekV41ProfileRange gate_range("V41/MoE/gate");
        std::tie(weights, indices) =
            config_.prefill_gate_row_partition
                ? forward_gate_partition(local, input_ids)
                : gate_->forward(input, input_ids);
      }
    }
    if (packed_fp8) {
      LOG_FIRST_N(INFO, 4) << "V41_FP8_EP_GATHER rank=" << ep_group_->rank()
                           << " rows=" << rows
                           << " sent_bytes=" << to_send.nbytes()
                           << " bf16_bytes=" << local.nbytes();
    }
    if (do_moe_prof) { moe_sync(); mp_t2 = moe_now_us(); }
    if (fp4_packed_fp8 && !fp4_fuse_gate_ag) {
      LOG_FIRST_N(INFO, 4) << "V41_FP4_PREFILL_FP8_AG_ACTIVE rank="
                           << ep_group_->rank() << " rows=" << rows
                           << " sent_bytes=" << to_send.nbytes()
                           << " bf16_bytes=" << local.nbytes();
    }
    torch::Tensor routed;
    const bool use_ragged =
        !config_.prefill_ragged_provider.empty() &&
        input.size(0) >= ragged_min_rows &&
        input.size(0) <= kDeepseekV41PrefillMaxRows;
    const bool direct_bf16 =
        prefill_bf16_ep_reduce && use_ragged &&
        local.scalar_type() == torch::kBFloat16;
    static const int64_t w8j_compact_pf_max_part =
        util::get_int_env("XLLM_DSV41_W8J_COMPACT_PREFILL_MAX_ROWS", 0);
    static const int64_t w9f_compact_pf_min_rows =
        util::get_int_env("XLLM_DSV41_W9F_COMPACT_PF_MIN_ROWS", 129);
    if (fp4_ != nullptr) {
      const bool direct_bf16_fp4 =
          prefill_bf16_ep_reduce && local.scalar_type() == torch::kBFloat16;
      static const int64_t fp4_compact_max_rows =
          util::get_int_env("XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_ROWS", 8192);
      if (input.size(0) <= 128) {
        routed = fp4_->forward(input, indices, weights, direct_bf16_fp4);
      } else {
        if (input.size(0) <= fp4_compact_max_rows) {
          routed = fp4_->forward_compact_prefill(
              input, indices, weights, direct_bf16_fp4);
        }
        if (!routed.defined()) {
          routed = fp4_->forward_ragged(
              input, indices, weights, direct_bf16_fp4);
        }
      }
    } else if (use_ragged && w8j_compact_pf_max_part > 0 &&
        input.size(0) >= w9f_compact_pf_min_rows && input.size(0) <= w8j_compact_pf_max_part) {
      routed = w4a8_->forward_compact_prefill(
          input, indices, weights, direct_bf16);
    }
    if (routed.defined()) {
      // handled by Wave 8J compact lookup prefill (2.4x faster than m128 ragged!)
    } else if (use_ragged) {
      static const bool ep_dyn_balance =
          util::get_bool_env("XLLM_DSV41_PREFILL_EP_DYNAMIC_BALANCE", true);
      static const bool strided_experts =
          util::get_bool_env("XLLM_DSV41_STRIDED_EXPERTS", false);
      const bool can_dyn_balance =
          ep_dyn_balance && !strided_experts && direct_bf16 &&
          ep_group_ != nullptr && ep_group_->world_size() == 8 &&
          input.size(0) >= util::get_int_env("XLLM_DSV41_MK_EP_BAL_MIN_ROWS", 2048) &&
          (input.size(0) % 8 == 0) &&
          w4a8_->local_expert_count() == 48 && !w4a8_->has_buddy() &&
          w4a8_->first_expert() == ep_group_->rank() * 48;
      if (can_dyn_balance && w4a8_->has_hot_slots() && !w4a8_->p2c_decode_enabled()) {
        // W4.4-HybridUnifiedMoE:
        // - Separate kHitSkewThresh=384 (FREE cached hits!) vs kMissSkewThresh=2048
        //   (only pay an AllGather miss on real >=2048-row skew!).
        // - Warm path (misses==0): 0.00 ms AllGather + ONE single-pass m256 unified GEMM!
        // - Cold path (misses>0): allgather_base_async OVERLAPPED behind unified GEMM of
        //   (local + cached hits), then 0-sync mapped_add on ONLY the missed experts!
        static const int64_t kMaxBalanceExperts = []() {
          const char* p = std::getenv("XLLM_DSV41_EP_BALANCE_MAX_EXPERTS");
          int64_t v = (p && p[0]) ? std::stoll(p) : int64_t{24};
          return std::max<int64_t>(0, std::min<int64_t>(36, v));
        }();
        static const int64_t kMaxAllgatherRounds = []() {
          const char* p = std::getenv("XLLM_DSV41_EP_BALANCE_AG_ROUNDS");
          int64_t v = (p && p[0]) ? std::stoll(p) : int64_t{1};
          return std::max<int64_t>(0, std::min<int64_t>(4, v));
        }();
        static const int64_t kHitSkewThresh = []() {
          const char* p = std::getenv("XLLM_DSV41_EP_BALANCE_SKEW_THRESH");
          return (p && p[0]) ? std::stoll(p) : int64_t{384};
        }();
        static const int64_t kMissSkewThresh = []() {
          const char* p = std::getenv("XLLM_DSV41_EP_BALANCE_MISS_SKEW_THRESH");
          return (p && p[0]) ? std::stoll(p) : int64_t{4096};
        }();
        static const int64_t kMinGain = []() {
          const char* p = std::getenv("XLLM_DSV41_EP_BALANCE_MIN_GAIN");
          return (p && p[0]) ? std::stoll(p) : int64_t{256};
        }();
        static const int64_t kMissMinGain = []() {
          const char* p = std::getenv("XLLM_DSV41_EP_BALANCE_MISS_MIN_GAIN");
          return (p && p[0]) ? std::stoll(p) : int64_t{1536};
        }();

        auto& cache = ep_hot_cache_;
        const int my_rank = ep_group_->rank();
        const auto& gu_ref = w4a8_->gate_up();
        const auto& gs_ref = w4a8_->gate_up_scale();
        const auto& dn_ref = w4a8_->down();
        const auto& ds_ref = w4a8_->down_scale();
        const int64_t gu_bytes = gu_ref.size(1) * gu_ref.size(2) * gu_ref.element_size();
        const int64_t gs_bytes = gs_ref.size(1) * gs_ref.size(2) * gs_ref.element_size();
        const int64_t dn_bytes = dn_ref.size(1) * dn_ref.size(2) * dn_ref.element_size();
        const int64_t ds_bytes = ds_ref.size(1) * ds_ref.size(2) * ds_ref.element_size();
        const int64_t exp_bytes = gu_bytes + gs_bytes + dn_bytes + ds_bytes;

        struct EpAgBuf {
          torch::Tensor send_u8;
          torch::Tensor recv_u8;
        };
        auto get_ag_buf = [&](const torch::Device& dev, int64_t max_rounds) -> EpAgBuf& {
          static std::mutex mu;
          static std::unordered_map<int, EpAgBuf> map;
          std::lock_guard<std::mutex> lk(mu);
          auto& b = map[dev.index()];
          const int64_t need = std::max<int64_t>(1, max_rounds) * exp_bytes;
          if (!b.send_u8.defined() || b.send_u8.numel() < need) {
            auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(dev);
            b.send_u8 = torch::empty({need}, u8_opts);
            b.recv_u8 = torch::empty({8 * need}, u8_opts);
          }
          return b;
        };

        auto align_up = [](int64_t x, int64_t a) -> int64_t {
          return x <= 0 ? 0 : ((x + a - 1) / a) * a;
        };

        torch::Tensor counts2d_cpu =
            kernel::musa::deepseek_v41_count_global_and_rem_experts(
                indices.contiguous(), my_rank, 384)
                .to(torch::kCPU);
        const int32_t* cnt = counts2d_cpu.data_ptr<int32_t>();
        const int32_t* rem_cnt = cnt + 384;

        int64_t rank_load[8] = {0};
        for (int r = 0; r < 8; ++r) {
          int64_t s = 0;
          for (int k = 0; k < 48; ++k) {
            s += align_up(cnt[r * 48 + k], 256);
          }
          rank_load[r] = s;
        }
        const int64_t before_max = *std::max_element(rank_load, rank_load + 8);
        int64_t before_sum = 0;
        for (int r = 0; r < 8; ++r) before_sum += rank_load[r];
        const int64_t before_mean = before_sum / 8;

        bool chosen_flag[384] = {false};
        bool missed_flag[384] = {false};
        bool slot_pinned[64] = {false};
        std::vector<int32_t> chosen_hits;
        std::vector<int32_t> chosen_misses;
        chosen_hits.reserve(kMaxBalanceExperts);
        chosen_misses.reserve(kMaxBalanceExperts);
        // While cache is filling (<24 filled), allow up to 3 overlapped misses/rank
        // to aggressively balance hot experts at ZERO AllGather stall!
        const int64_t ag_cap_per_rank =
            (cache.num_filled < std::min<int64_t>(cache.cap, int64_t{24}))
                ? std::max<int64_t>(kMaxAllgatherRounds, int64_t{3})
                : kMaxAllgatherRounds;
        std::array<std::vector<std::pair<int32_t, int32_t>>, 8> rank_misses;
        int64_t hits = 0;
        int64_t misses = 0;

        for (int64_t iter = 0; iter < kMaxBalanceExperts; ++iter) {
          int max_r = 0;
          int64_t sum_l = rank_load[0];
          for (int r = 1; r < 8; ++r) {
            sum_l += rank_load[r];
            if (rank_load[r] > rank_load[max_r]) max_r = r;
          }
          const int64_t mean_l = sum_l / 8;
          const int64_t skew = rank_load[max_r] - mean_l;
          if (skew < kHitSkewThresh) break;

          // Only allow a cache miss if skew >= kMissSkewThresh (or cache still warming)!
          const int64_t eff_miss_thresh =
              (cache.num_filled < cache.cap / 2) ? int64_t{1024} : kMissSkewThresh;
          const bool can_miss_here =
              (skew >= eff_miss_thresh) &&
              static_cast<int64_t>(rank_misses[max_r].size()) < ag_cap_per_rank;

          int best_cached = -1;
          int32_t best_cached_c = 0;
          int best_any = -1;
          int32_t best_any_c = 0;
          for (int k = 0; k < 48; ++k) {
            const int e = max_r * 48 + k;
            if (chosen_flag[e]) continue;
            const int32_t c = cnt[e];
            if (c > best_any_c) {
              best_any_c = c;
              best_any = e;
            }
            if (cache.expert_to_slot[e] >= 0 && c > best_cached_c) {
              best_cached_c = c;
              best_cached = e;
            }
          }
          int best_e = -1;
          int32_t best_c = 0;
          bool is_miss = false;
          if (best_cached >= 0 &&
              (!can_miss_here || best_cached_c * 4 >= best_any_c * 3)) {
            best_e = best_cached;
            best_c = best_cached_c;
            is_miss = false;
          } else if (best_any >= 0 && can_miss_here) {
            best_e = best_any;
            best_c = best_any_c;
            is_miss = (cache.expert_to_slot[best_e] < 0);
          } else if (best_cached >= 0) {
            best_e = best_cached;
            best_c = best_cached_c;
            is_miss = false;
          }
          if (best_e < 0 || best_c < 512) break;
          const int64_t per_rank = (best_c + 7) / 8;
          const int64_t add_rows = align_up(per_rank, 256);
          const int64_t rem_rows = align_up(best_c, 256);
          const int64_t req_gain = is_miss ? kMissMinGain : kMinGain;
          if (rem_rows - add_rows < req_gain) {
            // If miss wasn't profitable enough, try best_cached if available!
            if (is_miss && best_cached >= 0 && best_cached_c >= 512) {
              const int64_t c_add = align_up((best_cached_c + 7) / 8, 256);
              const int64_t c_rem = align_up(best_cached_c, 256);
              if (c_rem - c_add >= kMinGain) {
                best_e = best_cached;
                best_c = best_cached_c;
                is_miss = false;
              } else {
                break;
              }
            } else {
              break;
            }
          }

          int32_t slot = cache.expert_to_slot[best_e];
          if (slot >= 0) {
            ++hits;
            chosen_hits.push_back(best_e);
          } else {
            if (cache.num_filled < cache.cap) {
              slot = cache.num_filled++;
            } else {
              int32_t vic = -1;
              uint64_t vic_clk = UINT64_MAX;
              for (int32_t s = 0; s < cache.cap; ++s) {
                if (!slot_pinned[s] && cache.slot_last_used[s] < vic_clk) {
                  vic_clk = cache.slot_last_used[s];
                  vic = s;
                }
              }
              if (vic < 0) break;
              const int32_t old_e = cache.slot_to_expert[vic];
              if (old_e >= 0) cache.expert_to_slot[old_e] = -1;
              slot = vic;
            }
            cache.slot_to_expert[slot] = best_e;
            cache.expert_to_slot[best_e] = slot;
            rank_misses[max_r].emplace_back(best_e, slot);
            missed_flag[best_e] = true;
            chosen_misses.push_back(best_e);
            ++misses;
          }
          slot_pinned[slot] = true;
          cache.slot_last_used[slot] = ++cache.clock;
          chosen_flag[best_e] = true;
          const int64_t eff_rem = align_up(best_c, 256);
          const int64_t eff_add = align_up((best_c + 7) / 8, 256);
          rank_load[max_r] -= eff_rem;
          for (int r = 0; r < 8; ++r) rank_load[r] += eff_add;
        }

        if (chosen_hits.empty() && chosen_misses.empty()) {
          const DeepseekV41ProfileRange grouped("V41/MoE/prefill_ragged");
          routed = w4a8_->forward_ragged_masked(
              input, indices, weights, config_.prefill_ragged_provider,
              direct_bf16, 0ULL, rank_load[my_rank]);
        } else {
          int64_t max_r_misses = 0;
          for (int r = 0; r < 8; ++r) {
            max_r_misses = std::max<int64_t>(
                max_r_misses, static_cast<int64_t>(rank_misses[r].size()));
          }

          // Step 1 (ONLY if misses > 0): Launch async AllGather BEFORE Step 2 compute!
          c10::intrusive_ptr<c10d::Work> ag_work;
          torch::Tensor send_slice, recv_slice;
          if (max_r_misses > 0) {
            const DeepseekV41ProfileRange brange("V41/MoE/ep_balance_bcast");
            auto& ag = get_ag_buf(input.device(), max_r_misses);
            const int64_t send_bytes = max_r_misses * exp_bytes;
            send_slice = ag.send_u8.narrow(0, 0, send_bytes);
            recv_slice = ag.recv_u8.narrow(0, 0, 8 * send_bytes).view({8, send_bytes});
            for (int64_t idx = 0; idx < static_cast<int64_t>(rank_misses[my_rank].size()); ++idx) {
              const int loc_e = rank_misses[my_rank][idx].first - my_rank * 48;
              const int64_t off = idx * exp_bytes;
              send_slice.narrow(0, off, gu_bytes)
                  .copy_(gu_ref[loc_e].view(torch::kUInt8).flatten());
              send_slice.narrow(0, off + gu_bytes, gs_bytes)
                  .copy_(gs_ref[loc_e].view(torch::kUInt8).flatten());
              send_slice.narrow(0, off + gu_bytes + gs_bytes, dn_bytes)
                  .copy_(dn_ref[loc_e].view(torch::kUInt8).flatten());
              send_slice.narrow(0, off + gu_bytes + gs_bytes + dn_bytes, ds_bytes)
                  .copy_(ds_ref[loc_e].view(torch::kUInt8).flatten());
            }
            ag_work = ep_group_->allgather_base_async(send_slice, recv_slice);
          }

          // Step 2: Run ONE unified m256 ragged GEMM over (local unsplit + cached HITS),
          // 100% OVERLAPPED with ag_work if any misses exist!
          int32_t* mp = cache.expert_map_cpu.data_ptr<int32_t>();
          std::fill(mp, mp + 384, -1);
          int64_t known_total_main = 0;
          int64_t max_active_slot = 48;
          for (int k = 0; k < 48; ++k) {
            const int e = my_rank * 48 + k;
            if (missed_flag[e]) {
              // Own expert that is a miss -> already in [0..47], compute our 1/8 share right now!
              mp[e] = k | 0x40000000;
              known_total_main += align_up(rem_cnt[e], 256);
            } else if (chosen_flag[e]) {
              mp[e] = k | 0x40000000;
              known_total_main += align_up(rem_cnt[e], 256);
            } else {
              mp[e] = k;
              known_total_main += align_up(cnt[e], 256);
            }
          }
          for (int32_t e : chosen_hits) {
            if (e >= my_rank * 48 && e < (my_rank + 1) * 48) continue;
            const int32_t dst_slot = 48 + cache.expert_to_slot[e];
            mp[e] = dst_slot | 0x40000000;
            known_total_main += align_up(rem_cnt[e], 256);
            if (dst_slot + 1 > max_active_slot) max_active_slot = dst_slot + 1;
          }
          cache.expert_map_gpu.copy_(cache.expert_map_cpu, /*non_blocking=*/true);

          {
            const DeepseekV41ProfileRange grouped("V41/MoE/prefill_ragged");
            routed = w4a8_->forward_ragged_unified(
                input,
                indices,
                weights,
                cache.expert_map_gpu,
                max_active_slot,
                my_rank,
                config_.prefill_ragged_provider,
                direct_bf16,
                known_total_main);
          }

          // Step 3 (ONLY if remote misses exist): 0 ms wait (hidden behind Step 2!),
          // unpack remote misses into unified[48 + slot], and accumulate with ZERO .item() sync!
          if (ag_work.defined()) {
            ag_work->wait();
            auto& u_gu = w4a8_->unified_gate_up();
            auto& u_gs = w4a8_->unified_gate_up_scale();
            auto& u_dn = w4a8_->unified_down();
            auto& u_ds = w4a8_->unified_down_scale();
            int32_t* mm = cache.expert_map_miss_cpu.data_ptr<int32_t>();
            std::fill(mm, mm + 384, -1);
            int64_t known_total_miss = 0;
            int64_t max_miss_slot = 0;
            for (int r = 0; r < 8; ++r) {
              if (r == my_rank) continue;  // own misses already computed in Step 2!
              for (int64_t idx = 0; idx < static_cast<int64_t>(rank_misses[r].size()); ++idx) {
                const int32_t e = rank_misses[r][idx].first;
                const int32_t dst_slot = 48 + rank_misses[r][idx].second;
                const int64_t off = idx * exp_bytes;
                auto r_row = recv_slice[r];
                u_gu[dst_slot].view(torch::kUInt8).flatten()
                    .copy_(r_row.narrow(0, off, gu_bytes));
                u_gs[dst_slot].view(torch::kUInt8).flatten()
                    .copy_(r_row.narrow(0, off + gu_bytes, gs_bytes));
                u_dn[dst_slot].view(torch::kUInt8).flatten()
                    .copy_(r_row.narrow(0, off + gu_bytes + gs_bytes, dn_bytes));
                u_ds[dst_slot].view(torch::kUInt8).flatten()
                    .copy_(r_row.narrow(0, off + gu_bytes + gs_bytes + dn_bytes, ds_bytes));
                mm[e] = dst_slot;
                known_total_miss += align_up(rem_cnt[e], 256);
                if (dst_slot + 1 > max_miss_slot) max_miss_slot = dst_slot + 1;
              }
            }
            if (known_total_miss > 0) {
              const DeepseekV41ProfileRange hrange("V41/MoE/ep_balance_ragged");
              cache.expert_map_miss_gpu.copy_(cache.expert_map_miss_cpu, /*non_blocking=*/true);
              kernel::musa::deepseek_v41_prefill_ragged_experts_mapped_add(
                  input.contiguous(),
                  indices.contiguous(),
                  weights.contiguous(),
                  u_gu.narrow(0, 0, max_miss_slot),
                  u_gs.narrow(0, 0, max_miss_slot),
                  u_dn.narrow(0, 0, max_miss_slot),
                  u_ds.narrow(0, 0, max_miss_slot),
                  cache.expert_map_miss_gpu,
                  my_rank,
                  /*alignment=*/256,
                  w4a8_->gate_up_input_scale(),
                  w4a8_->down_input_scale(),
                  w4a8_->limit(),
                  config_.prefill_ragged_provider,
                  routed,
                  known_total_miss);
            }
          }
          const int64_t after_max = *std::max_element(rank_load, rank_load + 8);
          LOG_FIRST_N(INFO, 25)
              << "V41_W44_HYBRID_UNIFIED_MOE rows=" << input.size(0)
              << " hits=" << hits << " misses=" << misses
              << " ag_rounds=" << max_r_misses
              << " filled=" << cache.num_filled << "/" << cache.cap
              << " before_max=" << before_max << " after_max=" << after_max
              << " before_mean=" << before_mean;
        }
      } else {
        const DeepseekV41ProfileRange grouped("V41/MoE/prefill_ragged");
        routed = w4a8_->forward_ragged(
            input, indices, weights, config_.prefill_ragged_provider,
            direct_bf16, /*allow_buddy=*/true);
      }
    } else if (config_.prefill_compact_experts &&
               input.size(0) > kDeepseekV41PrefillTileRows) {
      // W6I-4: pass direct_bf16 (or prefill_bf16_ep_reduce) so compact avoids FP32 RS bloat!
      const bool compact_bf16 =
          prefill_bf16_ep_reduce && local.scalar_type() == torch::kBFloat16;
      routed = w4a8_->forward_compact(input, indices, weights, compact_bf16);
    }
    if (!routed.defined()) {
      routed = forward_w4a8(input, indices, weights, direct_bf16);
    }
    if (direct_bf16 ||
        (prefill_bf16_ep_reduce && local.scalar_type() == torch::kBFloat16)) {
      torch::Tensor rs_in =
          routed.scalar_type() == torch::kBFloat16 ? routed
                                                   : routed.to(torch::kBFloat16);
      if (do_moe_prof) { moe_sync(); mp_t3 = moe_now_us(); }
      if (late_shared_overlap) {
        launch_shared_overlap();
      }
      torch::Tensor reduced_bf16;
      {
        const DeepseekV41ProfileRange reduction_range(
            "V41/MoE/EP_reduce_scatter_bf16");
        static const bool ipc_tiny_prefill =
            util::get_bool_env("XLLM_DSV41_PREFILL_IPC_SMALL_COLL", false);
        torch::Tensor rsc = rs_in.contiguous();
        // W6S-5: Configurable prefill IPC RS cap (default 2MB; up to 8MB with 16MB IPC buffer -> covers toks<=780!)
        static const int64_t prefill_ipc_rs_max_bytes =
            util::get_int_env("XLLM_DSV41_W6S_PREFILL_IPC_MOE_RS_MAX_BYTES", 0);
        if (ipc_tiny_prefill && static_cast<int64_t>(rsc.nbytes()) <= prefill_ipc_rs_max_bytes) {
          if (auto crs = musa_reduce_scatter_custom(ep_group_, rsc)) {
            reduced_bf16 = std::move(*crs);
          }
        }
        if (!reduced_bf16.defined()) {
          reduced_bf16 = torch::empty_like(local);
          ep_group_->reduce_scatter(rsc, reduced_bf16);
        }
      }
      LOG_FIRST_N(INFO, 2)
          << "Native V4.1 P BF16 EP reduce-scatter direct=" << direct_bf16
          << " overlap_shared=" << (overlap_ctx != nullptr)
          << " rows=" << rs_in.size(0) << " bytes=" << rs_in.nbytes();
      if (do_moe_prof) { moe_sync(); mp_t4 = moe_now_us(); }
      if (overlap_ctx != nullptr) {
        overlap_ctx->join_event.block(main_stream);
        stream_impl.recordDataPtrOnStream(shared_out.storage().data_ptr(),
                                          main_stream);
      } else {
        const DeepseekV41ProfileRange shared_range("V41/MoE/shared");
        shared_out = shared_.forward(local);
      }
      kernel::musa::deepseek_v41_bf16_add_fp32_inplace(reduced_bf16, shared_out);
      if (do_moe_prof) {
        moe_sync();
        mp_t5 = moe_now_us();
        ++mk_moe_prof_cnt;
        LOG(INFO) << "V41_MK_PROF_EARLY_MOE layer=" << config_.layer_index
                  << " rows=" << input.size(0)
                  << " pack_us=" << (mp_t1 - mp_t0)
                  << " ag_gate_us=" << (mp_t2 - mp_t1)
                  << " w4a8_us=" << (mp_t3 - mp_t2)
                  << " rs_us=" << (mp_t4 - mp_t3)
                  << " sh_add_us=" << (mp_t5 - mp_t4)
                  << " sum_us=" << (mp_t5 - mp_t0);
      }
      return reduced_bf16;
    }
    CHECK_EQ(routed.scalar_type(), torch::kFloat32);
    torch::Tensor output = torch::empty(local.sizes(), routed.options());
    {
      const DeepseekV41ProfileRange reduction_range(
          "V41/MoE/EP_reduce_scatter");
      ep_group_->reduce_scatter(routed, output);
    }
    if (overlap_ctx != nullptr) {
      overlap_ctx->join_event.block(main_stream);
      stream_impl.recordDataPtrOnStream(shared_out.storage().data_ptr(),
                                        main_stream);
    } else {
      const DeepseekV41ProfileRange shared_range("V41/MoE/shared");
      shared_out = shared_.forward(local);
    }
    output.add_(shared_out.to(torch::kFloat32));
    return output.to(local.scalar_type());
  }

  // D3: DP8-sharded batched decode on ep_group_ (dp_size=1 unified server, B=8,16,32).
  // Reuses the proven sender-FP8 packed IPC AllGather + W4A8 forward_packed_fp8
  // + direct BF16 IPC ReduceScatter + local shared expert combine!
  torch::Tensor forward_dp_sharded_decode(
      const torch::Tensor& local_input,
      const std::optional<torch::Tensor>& local_ids,
      DeepseekV41FusedMhcTail* fused_mhc = nullptr) {
    const DeepseekV41ProfileRange range("V41/MoE/DP8_sharded_decode");
    if (config_.dense) {
      return shared_.forward(local_input);
    }
    CHECK(ep_group_ != nullptr && ep_group_->world_size() > 1 &&
          (w4a8_ != nullptr || fp4_ != nullptr));
    torch::Tensor route_weights;
    torch::Tensor indices;
    {
      const DeepseekV41ProfileRange gate_range("V41/MoE/gate");
      std::tie(route_weights, indices) = gate_->forward(local_input, local_ids);
    }
    const int64_t total_rows = local_input.size(0) * ep_group_->world_size();
    const bool want_direct_bf16_rs =
        local_input.scalar_type() == torch::kBFloat16 && total_rows <= 512;
    const bool fp8_eligible =
        config_.w4a8_static_activation && !weights_.expert_input_scale.empty() &&
        weights_.expert_input_scale[0] > 0.0 && local_input.dim() == 2 &&
        local_input.scalar_type() == torch::kBFloat16 &&
        local_input.size(1) % 128 == 0 && total_rows <= 512 &&
        common_gather_scale_.value_or(false);
    torch::Tensor routed;
    if (fp8_eligible) {
      torch::Tensor packed_local =
          kernel::musa::deepseek_v41_dp_pack_moe_inputs_fp8(
              local_input.contiguous(),
              route_weights.contiguous(),
              indices.contiguous(),
              weights_.expert_input_scale[0]);
      torch::Tensor packed_global;
      if (auto custom_ag = musa_allgather_custom(ep_group_, packed_local)) {
        packed_global = custom_ag->flatten(0, 1);
      } else {
        packed_global =
            ep_group_->allgather_base_sync(packed_local).flatten(0, 1);
      }
      LOG_FIRST_N(INFO, 2)
          << "V41_D3_DP8_MOE_ACTIVE backend=fp8_packed_ipc rows="
          << packed_global.size(0) << " local_rows=" << local_input.size(0);
      static const bool fused_w4a8_rs_mhc =
          util::get_bool_env("XLLM_DSV41_DECODE_W4A8_AR_MHC_FUSED", true);
      static const bool fused_ar_mhc_dp8_top =
          util::get_bool_env("XLLM_DSV41_DECODE_AR_MHC_FUSED", true);
      if (fused_w4a8_rs_mhc && fused_ar_mhc_dp8_top && want_direct_bf16_rs &&
          fused_mhc != nullptr && fused_mhc->residual != nullptr &&
          packed_global.size(0) <= 128) {
        auto [down_raw, rr_raw, rw_raw, ids_raw, first_exp] =
            w4a8_->forward_packed_fp8_raw(packed_global, local_input.size(1), indices.size(1));
        torch::Tensor shared_out = shared_.forward(local_input).contiguous();
        std::optional<torch::Tensor> opt_hpre =
            fused_mhc->h_pre != nullptr ? std::make_optional(*fused_mhc->h_pre) : std::nullopt;
        std::optional<torch::Tensor> opt_nw =
            fused_mhc->norm_w != nullptr ? std::make_optional(*fused_mhc->norm_w) : std::nullopt;
        auto fused_res = musa_w4a8_combine_rs_mhc_custom(
            ep_group_, down_raw, ids_raw, rr_raw, rw_raw, first_exp,
            shared_out, *fused_mhc->residual, *fused_mhc->h_post, *fused_mhc->h_comb,
            opt_hpre, opt_nw, fused_mhc->eps);
        if (fused_res.has_value()) {
          fused_mhc->res1_out = std::move(fused_res->first);
          fused_mhc->norm_out = std::move(fused_res->second);
          fused_mhc->applied = true;
          LOG_FIRST_N(INFO, 2) << "V41_W5H_FUSED_DP8_W4A8_RS_MHC_ACTIVE local_rows=" << local_input.size(0);
          return torch::Tensor{};
        }
      }
      routed = w4a8_->forward_packed_fp8(
          packed_global, local_input.size(1), indices.size(1), want_direct_bf16_rs);
    } else {
      torch::Tensor packed_local = kernel::musa::deepseek_v4_dp_pack_moe_inputs(
          local_input, route_weights, indices);
      torch::Tensor packed_global;
      if (auto custom_ag = musa_allgather_custom(ep_group_, packed_local)) {
        packed_global = custom_ag->flatten(0, 1);
      } else {
        packed_global =
            ep_group_->allgather_base_sync(packed_local).flatten(0, 1);
      }
      auto [global_input, global_weights, global_ids] =
          kernel::musa::deepseek_v4_dp_unpack_moe_inputs(
              packed_global,
              local_input.size(1),
              local_input.scalar_type(),
              route_weights.size(1),
              route_weights.scalar_type(),
              indices.scalar_type());
      routed = fp4_ != nullptr
          ? fp4_->forward(
                global_input, global_ids, global_weights, want_direct_bf16_rs)
          : w4a8_->forward(
                global_input, global_ids, global_weights, want_direct_bf16_rs);
    }
    torch::Tensor rs_in =
        routed.scalar_type() == torch::kBFloat16
            ? routed.contiguous()
            : routed.to(torch::kBFloat16).contiguous();
    torch::Tensor shared_out = shared_.forward(local_input).contiguous();
    static const bool fused_ar_mhc_dp8 =
        util::get_bool_env("XLLM_DSV41_DECODE_AR_MHC_FUSED", true);
    if (fused_ar_mhc_dp8 && fused_mhc != nullptr && fused_mhc->residual != nullptr &&
        rs_in.scalar_type() == torch::kBFloat16 && shared_out.scalar_type() == torch::kBFloat16) {
      std::optional<torch::Tensor> opt_hpre =
          fused_mhc->h_pre != nullptr ? std::make_optional(*fused_mhc->h_pre) : std::nullopt;
      std::optional<torch::Tensor> opt_nw =
          fused_mhc->norm_w != nullptr ? std::make_optional(*fused_mhc->norm_w) : std::nullopt;
      auto fused_res = musa_reduce_scatter_add_mhc_post_norm_custom(
          ep_group_, rs_in, shared_out, *fused_mhc->residual,
          *fused_mhc->h_post, *fused_mhc->h_comb, opt_hpre, opt_nw, fused_mhc->eps);
      if (fused_res.has_value()) {
        fused_mhc->res1_out = std::move(fused_res->first);
        fused_mhc->norm_out = std::move(fused_res->second);
        fused_mhc->applied = true;
        LOG_FIRST_N(INFO, 2) << "V41_W5G_FUSED_DP8_RS_ADD_MHC_ACTIVE local_rows=" << local_input.size(0);
        return torch::Tensor{};
      }
    }
    torch::Tensor local_routed_bf16;
    if (auto custom_rs = musa_reduce_scatter_custom(ep_group_, rs_in)) {
      local_routed_bf16 = custom_rs->contiguous();
    } else {
      local_routed_bf16 = torch::empty_like(local_input);
      ep_group_->reduce_scatter(rs_in, local_routed_bf16);
    }
    kernel::musa::deepseek_v41_bf16_add_fp32_inplace(local_routed_bf16,
                                                     shared_out);
    return local_routed_bf16;
  }

  void forward_empty(int64_t owner_rows, const torch::TensorOptions& options) {
    CHECK(config_.deep_ep_ll != nullptr &&
          (w4a8_ != nullptr || fp4_ != nullptr));
    CHECK_GT(owner_rows, 0);
    const torch::Tensor input =
        torch::empty({0, weights_.gate.size(1)}, options);
    const torch::Tensor ids =
        torch::empty({0, config_.topk}, options.dtype(torch::kInt64));
    const torch::Tensor weights =
        torch::empty({0, config_.topk}, options.dtype(torch::kFloat32));
    for (int64_t start = 0; start < owner_rows;
         start += config_.deep_ep_ll->capacity()) {
      forward_dispatched(input, ids, weights);
    }
  }

 private:
  std::tuple<torch::Tensor, torch::Tensor> forward_gate_partition(
      const torch::Tensor& local,
      const std::optional<torch::Tensor>& input_ids) const {
    const int64_t rows = local.size(0);
    const int64_t total = rows * ep_group_->world_size();
    std::optional<torch::Tensor> local_ids;
    if (input_ids.has_value() && input_ids->defined()) {
      CHECK_EQ(input_ids->numel(), total);
      local_ids =
          input_ids->reshape({-1}).narrow(0, ep_group_->rank() * rows, rows);
    }
    const auto [weights, indices] = gate_->forward(local, local_ids);
    CHECK_EQ(weights.scalar_type(), torch::kFloat32);
    CHECK_EQ(indices.scalar_type(), torch::kInt64);
    const int64_t topk = weights.size(1);
    // Keep FP32 route weights bitwise and carry the bounded expert IDs as i32.
    const torch::Tensor packed =
        torch::cat({weights.view(torch::kInt32), indices.to(torch::kInt32)}, 1);
    const DeepseekV41ProfileRange range("V41/MoE/gate_rows_allgather");
    const torch::Tensor all =
        ep_group_->allgather_base_sync(packed).reshape({total, 2 * topk});
    return {all.narrow(1, 0, topk).contiguous().view(torch::kFloat32),
            all.narrow(1, topk, topk).to(torch::kInt64).contiguous()};
  }

  torch::Tensor forward_dp_moe(const torch::Tensor& input,
                               const torch::Tensor& indices,
                               const torch::Tensor& route_weights) {
    const DeepseekV41ProfileRange range("V41/MoE/DP_EP");
    CHECK(ep_group_ != nullptr && ep_group_->world_size() > 1);
    const DeepseekV41DpStepContext* dp = DeepseekV41DpStepGuard::current();
    CHECK(dp != nullptr && dp->parallel_args != nullptr &&
          dp->dp_token_nums != nullptr)
        << "V4.1 DP-MoE requires active DeepseekV41DpStepGuard";
    ProcessGroup* dp_group = dp->parallel_args->dp_local_process_group_;
    CHECK(dp_group != nullptr &&
          dp_group->world_size() == ep_group_->world_size());
    torch::Tensor local_routed;
    if (dp->uniform_rows) {
      static const bool dp_fp8_packed =
          util::get_bool_env("XLLM_DSV41_DP_FP8_PACKED_GATHER", false);
      static const bool dp_ipc_ag =
          util::get_bool_env("XLLM_DSV41_DP_IPC_ALLGATHER", true);
      static const bool custom_rs_bf16 =
          util::get_bool_env("XLLM_DSV41_CUSTOM_RS_BF16", false);
      static const bool custom_ar_bf16 =
          util::get_bool_env("XLLM_DSV41_CUSTOM_AR_BF16", false);
      static const bool dp_custom_ar =
          util::get_bool_env("XLLM_DSV41_DP_CUSTOM_AR_REDUCE", true);
      static const bool direct_bf16_combine =
          util::get_bool_env("XLLM_DSV41_DIRECT_BF16_COMBINE", true);
      const int64_t total_dp_rows = input.size(0) * dp_group->world_size();
      const bool want_direct_bf16_rs =
          direct_bf16_combine && custom_rs_bf16 && dp_custom_ar &&
          is_fast_w4_expert_format(config_.expert_format) &&
          (w4a8_ != nullptr || fp4_ != nullptr) &&
          input.scalar_type() == torch::kBFloat16 &&
          total_dp_rows <= 512;
      const bool fp8_dp_eligible =
          dp_fp8_packed && w4a8_ != nullptr && config_.w4a8_static_activation &&
          weights_.expert_input_scale[0] > 0.0 && input.dim() == 2 &&
          input.scalar_type() == torch::kBFloat16 && input.size(1) % 128 == 0 &&
          route_weights.scalar_type() == torch::kFloat32 &&
          indices.scalar_type() == torch::kInt64 && total_dp_rows <= 512;
      torch::Tensor routed;
      if (fp8_dp_eligible && common_gather_scale_.value_or(false)) {
        torch::Tensor packed_local =
            kernel::musa::deepseek_v41_dp_pack_moe_inputs_fp8(
                input.contiguous(),
                route_weights.contiguous(),
                indices.contiguous(),
                weights_.expert_input_scale[0]);
        torch::Tensor packed_global;
        if (dp_ipc_ag) {
          if (auto custom_ag = musa_allgather_custom(dp_group, packed_local)) {
            packed_global = custom_ag->flatten(0, 1);
          }
        }
        if (!packed_global.defined()) {
          packed_global =
              dp_group->allgather_base_sync(packed_local).flatten(0, 1);
        }
        LOG_FIRST_N(INFO, 2)
            << "Native V4.1 DP8 MoE sender-FP8 packed AG rows="
            << packed_global.size(0)
            << ", local_bytes=" << packed_local.nbytes();
        routed = w4a8_->forward_packed_fp8(
            packed_global, input.size(1), indices.size(1), want_direct_bf16_rs);
      } else {
        const bool use_packed =
            util::get_bool_env("XLLM_DSV41_DP_PACKED_MOE_GATHER", true) &&
            input.dim() == 2 &&
            (input.size(1) * input.element_size()) % 16 == 0;
        torch::Tensor global_input;
        torch::Tensor global_weights;
        torch::Tensor global_ids;
        if (use_packed) {
          torch::Tensor packed_local =
              kernel::musa::deepseek_v4_dp_pack_moe_inputs(
                  input, route_weights, indices);
          torch::Tensor packed_global;
          if (dp_ipc_ag) {
            if (auto custom_ag =
                    musa_allgather_custom(dp_group, packed_local)) {
              packed_global = custom_ag->flatten(0, 1);
            }
          }
          if (!packed_global.defined()) {
            packed_global =
                dp_group->allgather_base_sync(packed_local).flatten(0, 1);
          }
          std::tie(global_input, global_weights, global_ids) =
              kernel::musa::deepseek_v4_dp_unpack_moe_inputs(
                  packed_global,
                  input.size(1),
                  input.scalar_type(),
                  route_weights.size(1),
                  route_weights.scalar_type(),
                  indices.scalar_type());
        } else {
          global_input =
              dp_group->allgather_base_sync(input.contiguous()).flatten(0, 1);
          global_weights =
              dp_group->allgather_base_sync(route_weights.contiguous())
                  .flatten(0, 1);
          global_ids =
              dp_group->allgather_base_sync(indices.contiguous()).flatten(0, 1);
        }
        routed = compute_local_routed(
            global_input, global_ids, global_weights, want_direct_bf16_rs);
      }
      const int64_t local_rows = input.size(0);
      std::optional<torch::Tensor> custom_scattered;
      if (custom_rs_bf16 && dp_custom_ar && routed.size(0) <= 512) {
        torch::Tensor rs_in =
            routed.scalar_type() == torch::kBFloat16
                ? routed.contiguous()
                : routed.to(torch::kBFloat16).contiguous();
        custom_scattered = musa_reduce_scatter_custom(dp_group, rs_in);
        if (!custom_scattered.has_value()) {
          custom_scattered = musa_reduce_scatter_custom(ep_group_, rs_in);
        }
      }
      if (custom_scattered.has_value()) {
        if (direct_bf16_combine &&
            custom_scattered->scalar_type() == torch::kBFloat16 &&
            input.scalar_type() == torch::kBFloat16) {
          torch::Tensor out_bf16 = custom_scattered->contiguous();
          torch::Tensor shared_out = shared_.forward(input).contiguous();
          kernel::musa::deepseek_v41_bf16_add_fp32_inplace(out_bf16,
                                                           shared_out);
          LOG_FIRST_N(INFO, 1)
              << "Native V4.1 DP8 MoE EP reduction backend=custom_rs_bf16_direct"
              << ", rows=" << routed.size(0)
              << ", local_rows=" << local_rows
              << ", in_bytes=" << routed.nbytes();
          return out_bf16;
        }
        local_routed = custom_scattered->to(torch::kFloat32).contiguous();
        LOG_FIRST_N(INFO, 1)
            << "Native V4.1 DP8 MoE EP reduction backend=custom_rs_bf16"
            << ", rows=" << routed.size(0)
            << ", local_rows=" << local_rows
            << ", in_bytes="
            << (routed.scalar_type() == torch::kBFloat16 ? routed.nbytes()
                                                         : routed.nbytes() / 2);
      } else {
        if (routed.scalar_type() != torch::kFloat32) {
          routed = routed.to(torch::kFloat32).contiguous();
        }
        std::optional<torch::Tensor> custom_reduced;
        if (dp_custom_ar && routed.size(0) <= 512) {
          torch::Tensor ar_in =
              custom_ar_bf16 ? routed.to(torch::kBFloat16).contiguous() : routed;
          custom_reduced = musa_allreduce_custom(dp_group, ar_in);
          if (!custom_reduced.has_value()) {
            custom_reduced = musa_allreduce_tp_custom(ep_group_, ar_in);
          }
        }
        if (custom_reduced.has_value()) {
          local_routed =
              custom_reduced
                  ->narrow(0, dp_group->rank() * local_rows, local_rows)
                  .to(torch::kFloat32)
                  .contiguous();
          LOG_FIRST_N(INFO, 1)
              << "Native V4.1 DP8 MoE EP reduction backend=custom_ar_slice"
              << (custom_ar_bf16 ? "_bf16" : "_fp32")
              << ", rows=" << routed.size(0)
              << ", bytes="
              << (custom_ar_bf16 ? routed.nbytes() / 2 : routed.nbytes());
        } else {
          static const bool dp_prefill_bf16_rs =
              util::get_bool_env("XLLM_DSV41_PREFILL_BF16_EP_REDUCE", false);
          if (dp_prefill_bf16_rs && routed.size(0) > 512 &&
              routed.scalar_type() == torch::kFloat32) {
            routed = routed.to(torch::kBFloat16).contiguous();
          }
          local_routed = torch::empty(input.sizes(), routed.options());
          const DeepseekV41ProfileRange rs_range("V41/MoE/DP_reduce_scatter");
          dp_group->reduce_scatter(routed, local_routed);
        }
      }
    } else {
      static const bool dp_bcast_gather =
          util::get_bool_env("XLLM_DSV41_DP_BROADCAST_GATHER", true);
      const auto& dp_nums = *dp->dp_token_nums;
      const int64_t world = dp_group->world_size();
      int64_t total_tokens = 0;
      int64_t max_tokens = 0;
      for (int32_t n : dp_nums) {
        total_tokens += n;
        if (n > max_tokens) max_tokens = n;
      }
      torch::Tensor gathered_hidden;
      torch::Tensor gathered_weights;
      torch::Tensor gathered_ids;
      if (dp_bcast_gather && max_tokens > 128 &&
          total_tokens * 2 < world * max_tokens) {
        const DeepseekV41ProfileRange bg_range("V41/MoE/DP_broadcast_gather");
        const int64_t my_rank = dp_group->rank();
        gathered_hidden =
            torch::empty({total_tokens, input.size(1)}, input.options());
        gathered_weights = torch::empty({total_tokens, route_weights.size(1)},
                                        route_weights.options());
        gathered_ids =
            torch::empty({total_tokens, indices.size(1)}, indices.options());
        int64_t offset = 0;
        for (int64_t r = 0; r < world; ++r) {
          const int64_t n = dp_nums[r];
          if (n <= 0) continue;
          torch::Tensor h_slice = gathered_hidden.narrow(0, offset, n);
          torch::Tensor w_slice = gathered_weights.narrow(0, offset, n);
          torch::Tensor i_slice = gathered_ids.narrow(0, offset, n);
          if (r == my_rank) {
            h_slice.copy_(input);
            w_slice.copy_(route_weights);
            i_slice.copy_(indices);
          }
          dp_group->broadcast(h_slice, static_cast<int32_t>(r));
          dp_group->broadcast(w_slice, static_cast<int32_t>(r));
          dp_group->broadcast(i_slice, static_cast<int32_t>(r));
          offset += n;
        }
        LOG_FIRST_N(INFO, 2)
            << "V41_DP_BROADCAST_GATHER total_tokens=" << total_tokens
            << " max_tokens=" << max_tokens << " world=" << world;
      } else {
        SelectedMoeInputs gathered = gather_selected_moe_inputs(
            input,
            route_weights,
            indices,
            *dp->dp_token_nums,
            *dp->parallel_args);
        gathered_hidden = std::move(gathered.hidden_states);
        gathered_weights = std::move(gathered.topk_weights);
        gathered_ids = std::move(gathered.topk_ids);
      }
      torch::Tensor routed = compute_local_routed(
          gathered_hidden, gathered_ids, gathered_weights);
      {
        const DeepseekV41ProfileRange ar_range("V41/MoE/DP_allreduce");
        static const bool dp_prefill_bf16_ar =
            util::get_bool_env("XLLM_DSV41_PREFILL_BF16_EP_REDUCE", false);
        if (dp_prefill_bf16_ar && routed.size(0) > 512 &&
            routed.scalar_type() == torch::kFloat32) {
          routed = routed.to(torch::kBFloat16);
        }
        ep_group_->allreduce(routed);
      }
      local_routed = slice_selected_moe_output(
          routed, *dp->dp_token_nums, *dp->parallel_args);
    }
    local_routed.add_(shared_.forward(input).to(local_routed.scalar_type()));
    return local_routed.to(input.scalar_type());
  }

  torch::Tensor compute_local_routed(const torch::Tensor& input,
                                     const torch::Tensor& indices,
                                     const torch::Tensor& route_weights,
                                     bool output_bf16 = false) {
    if (config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT) {
      if (!config_.prefill_ragged_provider.empty() && input.size(0) > 127) {
        const DeepseekV41ProfileRange grouped("V41/MoE/dp_prefill_ragged");
        if (input.size(0) <= kDeepseekV41PrefillMaxRows) {
          return w4a8_->forward_ragged(
              input, indices, route_weights, config_.prefill_ragged_provider);
        }
        std::vector<torch::Tensor> chunks;
        for (int64_t start = 0; start < input.size(0);
             start += kDeepseekV41PrefillMaxRows) {
          const int64_t count =
              std::min(kDeepseekV41PrefillMaxRows, input.size(0) - start);
          chunks.emplace_back(w4a8_->forward_ragged(
              input.narrow(0, start, count),
              indices.narrow(0, start, count),
              route_weights.narrow(0, start, count),
              config_.prefill_ragged_provider));
        }
        return torch::cat(chunks, 0);
      }
      return forward_w4a8(input, indices, route_weights, output_bf16);
    }
    if (config_.expert_format == DeepseekV41ExpertFormat::NATIVE_FP4_MATE) {
      if (input.size(0) <= 128) {
        return fp4_->forward(input, indices, route_weights, output_bf16);
      }
      static const int64_t fp4_compact_max_rows =
          util::get_int_env("XLLM_DSV41_FP4_COMPACT_PREFILL_MAX_ROWS", 8192);
      if (input.size(0) <= fp4_compact_max_rows) {
        torch::Tensor res = fp4_->forward_compact_prefill(
            input, indices, route_weights, output_bf16);
        if (res.defined()) return res;
      }
      if (input.size(0) <= kDeepseekV41PrefillMaxRows) {
        return fp4_->forward_ragged(input, indices, route_weights, output_bf16);
      }
      std::vector<torch::Tensor> chunks;
      for (int64_t start = 0; start < input.size(0);
           start += kDeepseekV41PrefillMaxRows) {
        const int64_t count =
            std::min(kDeepseekV41PrefillMaxRows, input.size(0) - start);
        chunks.emplace_back(fp4_->forward_ragged(
            input.narrow(0, start, count),
            indices.narrow(0, start, count),
            route_weights.narrow(0, start, count),
            output_bf16));
      }
      return torch::cat(chunks, 0);
    }
    if (input.size(0) <= 8) {
      return decode_->forward(input, indices, route_weights);
    }
    return local_experts(input, indices, route_weights);
  }

  torch::Tensor forward_w4a8(const torch::Tensor& input,
                             const torch::Tensor& indices,
                             const torch::Tensor& weights,
                             bool output_bf16 = false) const {
    if (input.size(0) <= kDeepseekV41PrefillTileRows) {
      return w4a8_->forward(input, indices, weights, output_bf16);
    }
    CHECK_LE(input.size(0), kDeepseekV41PrefillMaxRows);
    std::vector<torch::Tensor> expert_tiles;
    deepseek_v41_for_each_prefill_tile(
        input.size(0), [&](int64_t start, int64_t count) {
          expert_tiles.emplace_back(
              w4a8_->forward(input.narrow(0, start, count),
                             indices.narrow(0, start, count),
                             weights.narrow(0, start, count),
                             output_bf16));
        });
    return torch::cat(expert_tiles, 0);
  }

  torch::Tensor forward_shared(const torch::Tensor& input) {
    const DeepseekV41ProfileRange range("V41/MoE/shared");
    if (!config_.prefill_shared_row_partition || input.size(0) <= 8 ||
        (ep_group_ != nullptr && input.size(0) % ep_group_->world_size() != 0)) {
      return shared_.forward(input);
    }
    CHECK(ep_group_ != nullptr);
    CHECK_LE(input.size(0), kDeepseekV41PrefillMaxRows);
    const int64_t world = ep_group_->world_size();
    CHECK_EQ(input.size(0) % world, 0);
    const int64_t count = input.size(0) / world;
    // Full shared weights stay replicated. Only independent token rows are
    // partitioned, so there is no partial-output sum or duplicate EP reduce.
    const torch::Tensor local =
        shared_.forward(input.narrow(0, ep_group_->rank() * count, count));
    const DeepseekV41ProfileRange gather_range("V41/MoE/shared_allgather");
    return ep_group_->allgather_base_sync(local.contiguous())
        .reshape(input.sizes());
  }

  torch::Tensor forward_dispatched(const torch::Tensor& input,
                                   const torch::Tensor& ids,
                                   const torch::Tensor& weights) {
    const DeepseekV41ProfileRange range("V41/MoE/DeepEP_LL");
    auto& bridge = config_.deep_ep_ll->bridge();
    auto [received, counts] = bridge.dispatch(input, ids);
    return bridge.combine(
        fp4_ != nullptr ? fp4_->forward_dispatched(received, counts)
                        : w4a8_->forward_dispatched(received, counts),
        ids, weights);
  }

  torch::Tensor shared_weight(int64_t index) const {
    CHECK_EQ(weights_.shared.size(), 3);
    return weights_.shared[index];
  }

  torch::Tensor local_experts(const torch::Tensor& input,
                              const torch::Tensor& ids,
                              const torch::Tensor& weights) {
    const torch::Tensor flat = ids.reshape({-1});
    const int64_t expert_count = static_cast<int64_t>(experts_.size());
    const torch::Tensor local =
        torch::nonzero(
            flat.ge(config_.first_expert)
                .logical_and(flat.lt(config_.first_expert + expert_count)))
            .flatten();
    const torch::Tensor local_ids = flat.index_select(0, local);
    const torch::Tensor order = torch::argsort(local_ids,
                                               /*stable=*/true,
                                               /*dim=*/0,
                                               /*descending=*/false);
    const torch::Tensor routes = local.index_select(0, order);
    const torch::Tensor sorted = local_ids.index_select(0, order);
    const torch::Tensor rows = torch::floor_divide(routes, config_.topk);
    const torch::Tensor route_weights =
        weights.flatten().index_select(0, routes);
    auto [active, inverse, counts] =
        torch::unique_consecutive(sorted,
                                  /*return_inverse=*/false,
                                  /*return_counts=*/true);
    // Host metadata only, once per layer: no CPU activation/weight math.
    const torch::Tensor segments =
        torch::stack({active - config_.first_expert, counts}, 1)
            .to(torch::kCPU)
            .to(torch::kInt64)
            .contiguous();
    const auto segments_data = segments.accessor<int64_t, 2>();
    torch::Tensor output =
        torch::zeros_like(input, input.options().dtype(torch::kFloat32));
    int64_t offset = 0;
    for (int64_t segment = 0; segment < segments.size(0); ++segment) {
      const int64_t expert = segments_data[segment][0];
      const int64_t count = segments_data[segment][1];
      CHECK_GE(expert, 0);
      CHECK_LT(expert, experts_.size());
      const torch::Tensor token_rows = rows.narrow(0, offset, count);
      const torch::Tensor value =
          experts_[expert].forward(input.index_select(0, token_rows),
                                   route_weights.narrow(0, offset, count));
      output.index_add_(0, token_rows, value.to(torch::kFloat32));
      offset += count;
    }
    return output;
  }

  struct SharedOverlapStream {
    c10::Stream stream;
    c10::Event fork_event;
    c10::Event join_event;

    explicit SharedOverlapStream(const torch::Device& device)
        : stream(c10::musa::getStreamFromPool(/*isHighPriority=*/false,
                                              device.index())
                     .unwrap()),
          fork_event(device.type()),
          join_event(device.type()) {}
  };

  static SharedOverlapStream& shared_overlap_stream(
      const torch::Device& device) {
    static std::mutex mu;
    static std::unordered_map<int32_t, std::unique_ptr<SharedOverlapStream>>
        pools;
    std::lock_guard<std::mutex> lock(mu);
    auto& slot = pools[device.index()];
    if (!slot) {
      slot = std::make_unique<SharedOverlapStream>(device);
    }
    return *slot;
  }

  DeepseekV41MoeConfig config_;
  static bool check_common_gather_scale(ProcessGroup* group,
                                        double scale_val,
                                        const torch::TensorOptions& opts) {
    // Pad to 16 bytes (4 float32s) and use IPC custom AllGather first so
    // model load / init never enqueues WorkMCCL entries onto moe_ep_group
    // right before startup graph precapture (prevents MUSA 4.x watchdog race).
    torch::Tensor scale4 = torch::full(
        {4}, static_cast<float>(scale_val), opts.dtype(torch::kFloat32));
    torch::Tensor scales;
    if (auto custom = musa_allgather_custom(group, scale4)) {
      scales = custom->select(/*dim=*/1, /*index=*/0);
    } else {
      scales = group->allgather_base_sync(scale4.narrow(0, 0, 1)).reshape({-1});
    }
    return scales.eq(scales.select(0, 0)).all().item<bool>();
  }

  DeepseekV41MoeWeights weights_;
  DeepseekV41SharedMlp shared_;
  std::unique_ptr<DeepseekV41Gate> gate_;
  std::unique_ptr<DeepseekV41PackedRoutedExperts> decode_;
  std::unique_ptr<DeepseekV41VerifyOverlap> verify_shared_overlap_;
  std::unique_ptr<DeepseekV41W4A8Experts> w4a8_;
  std::unique_ptr<DeepseekV41Fp4Experts> fp4_;
  std::vector<DeepseekV41PartitionRoutedMlp> experts_;
  ProcessGroup* ep_group_;
  struct EpHotCache {
    torch::Tensor expert_map_gpu;
    torch::Tensor expert_map_cpu;
    torch::Tensor expert_map_miss_gpu;
    torch::Tensor expert_map_miss_cpu;
    int64_t cap = 0;
    int32_t num_filled = 0;
    uint64_t clock = 0;
    std::array<int32_t, 64> slot_to_expert;
    std::array<int32_t, 384> expert_to_slot;
    std::array<uint64_t, 64> slot_last_used;
    EpHotCache() {
      slot_to_expert.fill(-1);
      expert_to_slot.fill(-1);
      slot_last_used.fill(0);
    }
  };
  mutable EpHotCache ep_hot_cache_;
  std::optional<bool> common_gather_scale_;
  bool decode_shared_tp8_ready_ = false;
  bool shared_w9v_i8_ready_ = false;
  torch::Tensor shared_w13_tp8_i8_;
  torch::Tensor shared_w13_tp8_i8_scale_;
  torch::Tensor shared_w2_tp8_i8_;
  torch::Tensor shared_w2_tp8_i8_scale_;
  bool decode_shared_tp8_fp8_ready_ = false;
  torch::Tensor shared_w13_tp8_bf16_;
  torch::Tensor shared_w2_tp8_bf16_;
  torch::Tensor shared_w13_tp8_fp8_, shared_w13_tp8_scale_;
  torch::Tensor shared_w2_tp8_fp8_pad_, shared_w2_tp8_scale_pad_;
  bool shared_late128_fp8_ready_ = false;
  torch::Tensor shared_w13_tp8_rowfp8_t_, shared_w13_tp8_rowfp8_sc_;
  torch::Tensor shared_w2_tp8_rowfp8_t_, shared_w2_tp8_rowfp8_sc_;
};

}  // namespace xllm::layer
