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

#include <c10/core/Event.h>
#include <c10/core/Stream.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "torch_musa/csrc/core/MUSAStream.h"

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/layers/common/dp_utils.h"
#include "core/layers/musa/deepseek_v41/deep_ep_ll_runtime.h"
#include "core/layers/musa/deepseek_v41/dp_context.h"
#include "core/layers/musa/deepseek_v41/feed_forward.h"
#include "core/layers/musa/deepseek_v41/prefill_tail.h"
#include "core/layers/musa/deepseek_v41/profile_range.h"
#include "core/layers/musa/deepseek_v41/w4a8_experts.h"
#include "core/util/env_var.h"

namespace xllm::layer {

enum class DeepseekV41ExpertFormat : int8_t { ORIGINAL_FP4, W4AFP8_MT };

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
  int64_t topk = 6;
  int64_t image_token_id = 129264;
  bool normalize = true;
  double scale = 1.5;
  double limit = 10.0;
  std::string bmm_so_path;
  std::string w4a8_so_path;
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
    if (config_.shared_expert_tp_reduce && config_.verify_custom_allreduce &&
        config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT &&
        util::get_bool_env("XLLM_DSV41_VERIFY_SHARED_EXPERT_OVERLAP", false)) {
      verify_shared_overlap_ =
          std::make_unique<DeepseekV41VerifyOverlap>(weights_.gate.device());
    }
    CHECK_EQ(weights_.expert[0].dim(), 3);
    const int64_t count = weights_.expert[0].size(0);
    CHECK_GT(count, 0);
    CHECK_LE(config_.first_expert + count, weights_.gate.size(0));
    if (ep_group_ == nullptr) {
      CHECK_EQ(config_.first_expert, 0);
      CHECK_EQ(count, weights_.gate.size(0))
          << "A partial expert slice requires its native EP process group";
    } else {
      CHECK_EQ(count * ep_group_->world_size(), weights_.gate.size(0));
      CHECK_EQ(config_.first_expert, count * ep_group_->rank());
    }
    for (int32_t index = 0; index < 3; ++index) {
      if (config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT &&
          index == 2) {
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
      const auto scale = torch::full(
          {1},
          weights_.expert_input_scale[0],
          weights_.gate.options().dtype(torch::kFloat32));
      const auto scales = ep_group_->allgather_base_sync(scale).reshape({-1});
      common_gather_scale_ = scales.eq(scales.select(0, 0)).all().item<bool>();
    }
    if (config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT) {
      w4a8_ = std::make_unique<DeepseekV41W4A8Experts>(
          weights_.expert[0],
          weights_.scale[0],
          weights_.expert[1],
          weights_.scale[1],
          config_.first_expert,
          config_.limit,
          config_.w4a8_so_path,
          weights_.expert_input_scale[0],
          weights_.expert_input_scale[1],
          config_.w4a8_valid_prefix_swiglu,
          config_.prefill_valid_prefix_swiglu,
          config_.prefill_parallel_swiglu);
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

  torch::Tensor forward(const torch::Tensor& input,
                        const std::optional<torch::Tensor>& input_ids) {
    const DeepseekV41ProfileRange range("V41/MoE");
    if (config_.dense) {
      return shared_.forward(input);
    }
    torch::Tensor shared_local;
    if (verify_shared_overlap_ && input.size(0) > 1 && input.size(0) <= 6 &&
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
      CHECK(w4a8_ != nullptr);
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
    torch::Tensor routed;
    if (config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT) {
      if (!config_.prefill_ragged_provider.empty() && input.size(0) > 127 &&
          input.size(0) <= kDeepseekV41PrefillMaxRows) {
        const DeepseekV41ProfileRange grouped("V41/MoE/prefill_ragged");
        routed = w4a8_->forward_ragged(
            input, indices, route_weights, config_.prefill_ragged_provider);
      } else {
        routed = forward_w4a8(input, indices, route_weights);
      }
    } else if (input.size(0) <= 8) {
      routed = decode_->forward(input, indices, route_weights);
    } else {
      routed = local_experts(input, indices, route_weights);
    }
    if (config_.shared_expert_tp_reduce) {
      CHECK(ep_group_ != nullptr && ep_group_->world_size() > 1);
      // Local shared slices must join the routed FP32 sum exactly once.
      // The same reduction now combines both sources, with no extra collective.
      if (shared_local.defined()) {
        verify_shared_overlap_->join(shared_local);
      } else {
        shared_local = shared_.forward(input).to(torch::kFloat32);
      }
      routed.add_(shared_local);
    }
    if (ep_group_ != nullptr && ep_group_->world_size() > 1) {
      const DeepseekV41ProfileRange reduction_range(
          "V41/MoE/EP_allreduce",
          /*layer=*/-1,
          /*tokens=*/routed.size(0),
          /*context=*/-1,
          /*payload_bytes=*/static_cast<int64_t>(routed.nbytes()),
          /*group_size=*/ep_group_->world_size());
      const int64_t custom_rows = config_.verify_custom_allreduce ? 6 : 1;
      if ((config_.decode_ep_custom_allreduce && input.size(0) > 0 &&
           input.size(0) <= custom_rows) ||
          (config_.prefill_custom_allreduce && input.size(0) > 6 &&
           input.size(0) <= 512)) {
        CHECK_EQ(routed.scalar_type(), torch::kFloat32);
        std::optional<torch::Tensor> reduced =
            musa_allreduce_tp_custom(ep_group_, routed);
        CHECK(reduced.has_value())
            << "Selected native V4.1 decode EP custom reduction is unsupported";
        routed = std::move(reduced.value());
        LOG_FIRST_N(INFO, 1)
            << "Native V4.1 decode routed EP backend=custom, group_size="
            << ep_group_->world_size() << ", bytes=" << routed.nbytes();
      } else {
        ep_group_->allreduce(routed);
      }
    }
    if (!config_.shared_expert_tp_reduce) {
      // The original shared output is replicated and joins after the EP sum.
      routed.add_(forward_shared(input).to(torch::kFloat32));
    }
    return routed.to(input.scalar_type());
  }

  // Round 31 (port of sglang #45632/#46163 producer fusion): when engaged,
  // the producer of the partitioned-prefill MoE input (the post-attention
  // RMSNorm in the decoder layer) should emit the FP8 EP all-gather
  // payload in its epilogue for this many total rows, and the standalone
  // pack kernel is then skipped. Mirrors the eligibility chain of the
  // packed-FP8 gather in forward_partitioned_prefill; the cross-rank
  // `common_gather_scale_` verdict stays lazy in the forward (a miss
  // simply falls back to the standalone pack). nullopt = bf16 only.
  std::optional<double> prefill_fused_fp8_local_scale(
      int64_t total_rows) const {
    static const bool mhc_fused_fp8 =
        util::get_bool_env("XLLM_DSV41_MHC_FUSED_FP8", true);
    static const bool prefill_fp8_ep_gather =
        util::get_bool_env("XLLM_DSV41_PREFILL_FP8_EP_GATHER", false);
    if (!mhc_fused_fp8 || !prefill_fp8_ep_gather ||
        !config_.prefill_gate_row_partition || ep_group_ == nullptr ||
        ep_group_->world_size() != 8 || !config_.w4a8_static_activation ||
        config_.prefill_ragged_provider.empty() ||
        weights_.expert_input_scale.empty() ||
        !(weights_.expert_input_scale[0] > 0.0) || total_rows <= 127 ||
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
    // Round 13: one-time allocator pool pre-growth. The first full-size
    // request otherwise pays synchronizing muMalloc stalls mid-layer (the
    // round-13 cold trace: 12 >1ms aten::empty stalls, worst 48.31ms —
    // enough host drift to leave one rank ~54ms late at the EP
    // reduce-scatter while seven ranks spin in the ring kernel; the warm
    // second request had zero such stalls). One blanket allocation of the
    // steady-state activation working set, freed immediately, leaves the
    // cached blocks for the per-layer allocations to carve from: the
    // synchronizing muMalloc happens once, up front, before any collective
    // can be desynchronized by it.
    static const bool prefill_alloc_warmup =
        util::get_bool_env("XLLM_DSV41_PREFILL_ALLOC_WARMUP", true);
    static bool alloc_warmup_done = false;
    if (prefill_alloc_warmup && !alloc_warmup_done) {
      alloc_warmup_done = true;
      try {
        constexpr int64_t kWarmupBytes = int64_t{1280} * 1024 * 1024;
        const torch::Tensor blanket = torch::empty(
            {kWarmupBytes / 2}, local.options().dtype(torch::kBFloat16));
      } catch (const std::exception&) {
        // Not enough free memory for the warmup blanket: proceed un-warmed
        // (the original first-request behavior).
      }
    }
    if (config_.dense) {
      return shared_.forward(local);
    }
    CHECK(w4a8_ != nullptr && ep_group_ != nullptr);
    CHECK(!config_.deep_ep_ll && !config_.shared_expert_tp_reduce &&
          !config_.prefill_custom_allreduce);
    static const bool prefill_fp8_ep_gather =
        util::get_bool_env("XLLM_DSV41_PREFILL_FP8_EP_GATHER", false);
    static const bool prefill_bf16_ep_reduce =
        util::get_bool_env("XLLM_DSV41_PREFILL_BF16_EP_REDUCE", false);
    const int64_t rows = local.size(0) * ep_group_->world_size();
    const bool fp8_eligible =
        prefill_fp8_ep_gather && config_.prefill_gate_row_partition &&
        ep_group_->world_size() == 8 && config_.w4a8_static_activation &&
        !config_.prefill_ragged_provider.empty() &&
        !weights_.expert_input_scale.empty() &&
        weights_.expert_input_scale[0] > 0.0 && rows > 127 &&
        rows <= kDeepseekV41PrefillMaxRows;
    if (fp8_eligible && !common_gather_scale_.has_value()) {
      const auto scale = torch::full({1},
                                     weights_.expert_input_scale[0],
                                     local.options().dtype(torch::kFloat32));
      const auto scales = ep_group_->allgather_base_sync(scale).reshape({-1});
      common_gather_scale_ = scales.eq(scales.select(0, 0)).all().item<bool>();
    }
    const bool packed_fp8 = fp8_eligible && common_gather_scale_.value_or(false);
    if (packed_fp8 && local_fp8.has_value() && local_fp8->defined()) {
      // Round 31: the producer-side norm epilogue already quantized these
      // rows with the same static scale; those bytes replace the standalone
      // pack kernel's output.
      CHECK_EQ(local_fp8->scalar_type(), torch::kUInt8);
      CHECK_EQ(local_fp8->dim(), 2);
      CHECK_EQ(local_fp8->sizes(), local.sizes());
    }
    const torch::Tensor to_send =
        packed_fp8
            ? (local_fp8.has_value() && local_fp8->defined()
                   ? local_fp8->contiguous()
                   : kernel::musa::deepseek_v41_pack_gather_fp8(
                         local.contiguous(), weights_.expert_input_scale[0]))
            : local;
    static const bool prefill_ag_gate_overlap =
        util::get_bool_env("XLLM_DSV41_PREFILL_AG_GATE_OVERLAP", true);
    torch::Tensor input;
    c10::intrusive_ptr<c10d::Work> gather_work;
    if (prefill_ag_gate_overlap && config_.prefill_gate_row_partition) {
      // Round 26: fire the EP all-gather early and join it after the gate.
      // The row-partition router below only reads the LOCAL rows, so its
      // kernels can share the gather's flight window: AllgatherOptions
      // defaults to async_op, so ProcessGroupMCCL runs the collective kernel
      // on its dedicated stream (syncStream gates it on this stream's
      // producers, and the returned work stashes input/output for the
      // allocator). wait() below blocks this stream on the gather's end
      // event - the same join allgather_base_sync would have taken
      // immediately, before the router had anything to overlap with.
      std::vector<int64_t> gather_sizes = to_send.sizes().vec();
      gather_sizes.insert(gather_sizes.begin(), ep_group_->world_size());
      input = torch::empty(gather_sizes, to_send.options());
      gather_work = ep_group_->allgather_base_async(to_send, input);
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_AG_GATE_OVERLAP rank="
                           << ep_group_->rank() << " rows=" << rows
                           << " send_bytes=" << to_send.nbytes();
    } else {
      input = ep_group_->allgather_base_sync(to_send)
                  .reshape({-1, local.size(1)});
    }
    if (packed_fp8) {
      LOG_FIRST_N(INFO, 4) << "V41_FP8_EP_GATHER rank=" << ep_group_->rank()
                           << " rows=" << rows
                           << " sent_bytes=" << to_send.nbytes()
                           << " bf16_bytes=" << local.nbytes();
    }
    torch::Tensor weights;
    torch::Tensor indices;
    {
      const DeepseekV41ProfileRange gate_range("V41/MoE/gate");
      std::tie(weights, indices) =
          config_.prefill_gate_row_partition
              ? forward_gate_partition(local, input_ids)
              : gate_->forward(input, input_ids);
    }
    static const bool ragged_async_item =
        util::get_bool_env("XLLM_DSV41_RAGGED_ASYNC_ITEM", true);
    // Same condition the expert dispatch below applies to the reshaped
    // gathered rows (rows == input.size(0) after the join), hoisted above
    // the join so the metadata chain can launch early.
    const bool use_ragged =
        !config_.prefill_ragged_provider.empty() && rows > 127 &&
        rows <= kDeepseekV41PrefillMaxRows;
    std::optional<kernel::musa::DeepseekV41RaggedMetadata> ragged_metadata;
    if (ragged_async_item && use_ragged) {
      // Round 32 (sglang #45472 host-sync family): launch the ragged route
      // counts, the offset prefix and the pinned async readback of the
      // segment total BEFORE joining the EP all-gather. The chain reads
      // only the router ids, so it does not depend on the gathered rows;
      // the expert stage below then waits on the readback event (the
      // producing chain) instead of the .item() full-stream drain, which
      // previously also covered the gather join and its cross-rank skew.
      ragged_metadata = w4a8_->begin_ragged_metadata(indices);
    }
    if (gather_work != nullptr) {
      // Join the in-flight gather before the expert stages read the gathered
      // rows (and take the reshape the sync path applies up front).
      gather_work->wait();
      input = input.reshape({-1, local.size(1)});
    }
    torch::Tensor routed;
    const bool direct_bf16 =
        prefill_bf16_ep_reduce && use_ragged &&
        local.scalar_type() == torch::kBFloat16;
    if (use_ragged) {
      const DeepseekV41ProfileRange grouped("V41/MoE/prefill_ragged");
      routed = w4a8_->forward_ragged(
          input,
          indices,
          weights,
          config_.prefill_ragged_provider,
          direct_bf16,
          ragged_metadata.has_value() ? &ragged_metadata.value() : nullptr);
    } else if (config_.prefill_compact_experts &&
               input.size(0) > kDeepseekV41PrefillTileRows) {
      routed = w4a8_->forward_compact(input, indices, weights);
    }
    if (!routed.defined()) {
      routed = forward_w4a8(input, indices, weights);
    }
    static const bool overlap_shared_rs =
        util::get_bool_env("XLLM_DSV41_PREFILL_SHARED_RS_OVERLAP", true);
    torch::Tensor shared_out;
    SharedOverlapStream* overlap_ctx = nullptr;
    const c10::Stream main_stream =
        c10::musa::getCurrentMUSAStream(local.device().index()).unwrap();
    const c10::impl::VirtualGuardImpl stream_impl(local.device().type());
    if (overlap_shared_rs && local.size(0) >= 64) {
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
    if (direct_bf16 ||
        (prefill_bf16_ep_reduce && local.scalar_type() == torch::kBFloat16)) {
      torch::Tensor rs_in =
          routed.scalar_type() == torch::kBFloat16 ? routed
                                                   : routed.to(torch::kBFloat16);
      torch::Tensor reduced_bf16 = torch::empty_like(local);
      {
        const DeepseekV41ProfileRange reduction_range(
            "V41/MoE/EP_reduce_scatter_bf16");
        // Round 15: env-gated RS arrival-skew logger. steady_clock is
        // CLOCK_MONOTONIC — identical across the ranks' processes on one
        // host — so the cross-rank ts deltas measure the TRUE collective
        // arrival skew with ~zero overhead (no profiler distortion).
        static const bool rs_skew_log =
            util::get_bool_env("XLLM_DSV41_RS_SKEW_LOG", false);
        if (rs_skew_log) {
          const int64_t ns = std::chrono::duration_cast<
              std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count();
          fprintf(stderr, "RS_SKEW r=%d ts=%lld rows=%lld\n",
                  ep_group_->rank(), static_cast<long long>(ns),
                  static_cast<long long>(rs_in.size(0)));
        }
        ep_group_->reduce_scatter(rs_in, reduced_bf16);
      }
      LOG_FIRST_N(INFO, 2)
          << "Native V4.1 P BF16 EP reduce-scatter direct=" << direct_bf16
          << " overlap_shared=" << (overlap_ctx != nullptr)
          << " rows=" << rs_in.size(0) << " bytes=" << rs_in.nbytes();
      if (overlap_ctx != nullptr) {
        overlap_ctx->join_event.block(main_stream);
        stream_impl.recordDataPtrOnStream(shared_out.storage().data_ptr(),
                                          main_stream);
      } else {
        const DeepseekV41ProfileRange shared_range("V41/MoE/shared");
        shared_out = shared_.forward(local);
      }
      kernel::musa::deepseek_v41_bf16_add_fp32_inplace(reduced_bf16, shared_out);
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

  void forward_empty(int64_t owner_rows, const torch::TensorOptions& options) {
    CHECK(config_.deep_ep_ll != nullptr && w4a8_ != nullptr);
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
          config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT &&
          w4a8_ != nullptr && input.scalar_type() == torch::kBFloat16 &&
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
          local_routed = torch::empty(input.sizes(), routed.options());
          const DeepseekV41ProfileRange rs_range("V41/MoE/DP_reduce_scatter");
          dp_group->reduce_scatter(routed, local_routed);
        }
      }
    } else {
      SelectedMoeInputs gathered = gather_selected_moe_inputs(
          input,
          route_weights,
          indices,
          *dp->dp_token_nums,
          *dp->parallel_args);
      torch::Tensor routed = compute_local_routed(
          gathered.hidden_states, gathered.topk_ids, gathered.topk_weights);
      {
        const DeepseekV41ProfileRange ar_range("V41/MoE/DP_allreduce");
        ep_group_->allreduce(routed);
      }
      local_routed = slice_selected_moe_output(
          routed, *dp->dp_token_nums, *dp->parallel_args);
    }
    local_routed.add_(shared_.forward(input).to(torch::kFloat32));
    return local_routed.to(input.scalar_type());
  }

  torch::Tensor compute_local_routed(const torch::Tensor& input,
                                     const torch::Tensor& indices,
                                     const torch::Tensor& route_weights,
                                     bool output_bf16 = false) {
    if (config_.expert_format == DeepseekV41ExpertFormat::W4AFP8_MT) {
      return forward_w4a8(input, indices, route_weights, output_bf16);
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
    CHECK_LE(input.size(0), 512);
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
        w4a8_->forward_dispatched(received, counts), ids, weights);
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
  DeepseekV41MoeWeights weights_;
  DeepseekV41SharedMlp shared_;
  std::unique_ptr<DeepseekV41Gate> gate_;
  std::unique_ptr<DeepseekV41PackedRoutedExperts> decode_;
  std::unique_ptr<DeepseekV41VerifyOverlap> verify_shared_overlap_;
  std::unique_ptr<DeepseekV41W4A8Experts> w4a8_;
  std::vector<DeepseekV41PartitionRoutedMlp> experts_;
  ProcessGroup* ep_group_;
  std::optional<bool> common_gather_scale_;
};

}  // namespace xllm::layer
