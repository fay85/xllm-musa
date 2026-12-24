/* Copyright 2025-2026 The xLLM Authors.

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

#include "core/layers/mlu/fused_moe.h"

#include <glog/logging.h>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

#include "common/global_flags.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/framework/model_context.h"
#include "core/runtime/decode_graph_bucket.h"
#include "framework/parallel_state/parallel_state.h"
#include "kernels/mlu/mlu_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/common/dp_utils.h"
#include "platform/model_stream_registry.h"
#include "util/tensor_helper.h"
#include "util/utils.h"

namespace xllm {
namespace layer {

namespace {

constexpr int64_t kQwen4MegaMoeMaxDirectRows = 16;

struct TokenShard {
  int64_t offset;
  int64_t valid_rows;
  int64_t padded_rows;
};

// DeepEP needs at least one dispatch row per rank, including idle ranks.
TokenShard tp_token_shard(int64_t rows, int32_t size, int32_t rank) {
  const int64_t width = std::max<int64_t>(1, (rows + size - 1) / size);
  const int64_t offset = std::min(rows, rank * width);
  return {offset, std::min(width, rows - offset), width};
}

TokenShard tp_token_shard(int64_t rows, ProcessGroup* group) {
  return tp_token_shard(
      rows, group ? group->world_size() : 1, group ? group->rank() : 0);
}

}  // namespace

bool is_decode_all2all_batch(const ModelInputParams& input, int32_t dp_size) {
  const auto& flags = input.parallel.dp_is_decode;
  if (dp_size == 1) {
    return input.meta.batch_forward_type.is_decode() ||
           has_device_rewritten_tokens(input) ||
           (!flags.empty() && flags.front() == 1);
  }
  // Use the same scheduler vote on every EP rank, including idle ranks.
  // Draft and verify inputs inherit it even when attention uses chunked
  // prefill.
  const auto& rows = input.parallel.raw_dp_global_token_nums.empty()
                         ? input.parallel.dp_global_token_nums
                         : input.parallel.raw_dp_global_token_nums;
  if (flags.size() != static_cast<size_t>(dp_size) ||
      rows.size() != flags.size()) {
    return false;
  }
  bool any_decode = false;
  for (size_t rank = 0; rank < flags.size(); ++rank) {
    if (rows[rank] > 0) {
      if (flags[rank] != 1) {
        return false;
      }
      any_decode = true;
    }
  }
  return any_decode;
}

FusedMoEImpl::FusedMoEImpl(const ModelContext& context,
                           const FusedMoEArgs& moe_args)
    : FusedMoEImpl(
          context.get_model_args(),
          moe_args,
          context.get_quant_args(),
          context.get_parallel_args(),
          context.get_tensor_options(),
          context.stream_registry()->get(ExecutionStreamRole::COMMUNICATION),
          context.stream_registry()->get(
              ExecutionStreamRole::AUXILIARY_COMPUTE)) {}

FusedMoEImpl::FusedMoEImpl(const ModelArgs& model_args,
                           const FusedMoEArgs& moe_args,
                           const QuantArgs& quant_args,
                           const ParallelArgs& parallel_args,
                           const torch::TensorOptions& options,
                           const std::shared_ptr<Stream>& routed_comm_stream,
                           const std::shared_ptr<Stream>& shared_compute_stream,
                           InputLayout layout)
    : num_total_experts_(model_args.n_routed_experts()),
      topk_(model_args.num_experts_per_tok()),
      hidden_size_(model_args.hidden_size()),
      n_shared_experts_(model_args.n_shared_experts()),
      enable_result_reduction_(moe_args.enable_result_reduction),
      device_(options.device()),
      parallel_args_(parallel_args),
      options_(options) {
  CHECK(routed_comm_stream != nullptr)
      << "FusedMoE requires a model-scoped communication stream";
  CHECK(shared_compute_stream != nullptr)
      << "FusedMoE requires a model-scoped auxiliary compute stream";
  routed_stream_ = routed_comm_stream;
  shared_stream_ = shared_compute_stream;

  const int64_t ep_size = parallel_args.ep_size();
  tp_pg_ = ep_size > 1 ? parallel_args.moe_tp_group_ : parallel_args.tp_group_;
  const std::string& type = model_args.model_type();
  is_qwen4_model_ = type == "qwen4_exp" || type == "qwen4_exp_mtp";
  const bool clamp = type == "deepseek_v4" || type == "deepseek_v41" ||
                     util::is_deepseek_v41_dspark_model_type(type) ||
                     type == "glm5_next";
  const std::optional<float> swiglu_limit =
      clamp ? std::make_optional(model_args.swiglu_limit()) : std::nullopt;
  experts_ = std::make_unique<RoutedExperts>(*this,
                                             model_args,
                                             moe_args,
                                             quant_args,
                                             parallel_args,
                                             options,
                                             swiglu_limit);
  use_a8_quant_ = experts_->weight_bits() != 16;
  enable_mega_moe_ = moe_args.enable_mega_moe;
  const bool partitioned_ep = layout == InputLayout::PARTITIONABLE &&
                              ep_size > 1 &&
                              ep_size == parallel_args.world_size();
  const int32_t degree = EPLBConfig::get_instance().expert_parallel_degree();
  if ((degree == 2 && ep_size > 1) || (degree == 0 && partitioned_ep)) {
    init_decode_all2all();
  }

  if ((degree == 0 || degree == 2) && partitioned_ep &&
      parallel_args.cp_size() > 1) {
    const auto& scheduler = SchedulerConfig::get_instance();
    int64_t tokens = scheduler.max_tokens_per_batch();
    if (scheduler.enable_chunked_prefill() &&
        scheduler.max_tokens_per_chunk_for_prefill() > 0) {
      tokens = std::min<int64_t>(tokens,
                                 scheduler.max_tokens_per_chunk_for_prefill());
    }
    CHECK_GT(tokens, 0);
    // Size for one balanced CP chunk. Ragged ranks, multiple chunks or
    // expanded token rows run more rounds using the actual row counts.
    const int64_t rows = (tokens - 1) / parallel_args.cp_size() + 1;
    constexpr int64_t kMaxPrefillRowsPerRound = 4096;
    prefill_channel_ =
        make_all2all_channel(std::min(rows, kMaxPrefillRowsPerRound));
  }

  const int64_t qwen_decode_ep_size =
      (is_qwen4_model_ && parallel_args.dp_size() == 1 &&
       parallel_args.cp_size() == 1)
          ? parallel_args.ep_size()
          : 0;
  gate_ = register_module("gate",
                          MoEGate(model_args,
                                  quant_args,
                                  options,
                                  moe_args.use_hash,
                                  moe_args.enable_mega_moe,
                                  qwen_decode_ep_size));
  if (n_shared_experts_ > 0) {
    CHECK(parallel_args.single_rank_group_ != nullptr)
        << "shared experts require single_rank_group_";
    // Shared experts always run with full weights on the local rank. This
    // keeps the shared path independent from TP/EP sharding.
    shared_pg_ = parallel_args.single_rank_group_;
    shared_.mlp = register_module(
        "shared_experts",
        MluDenseMLP(hidden_size_,
                    model_args.moe_intermediate_size() * n_shared_experts_,
                    moe_args.is_gated,
                    false,
                    model_args.hidden_act(),
                    enable_result_reduction_,
                    quant_args,
                    shared_pg_,
                    options,
                    "",
                    static_cast<double>(swiglu_limit.value_or(0.0f)),
                    /*apply_fc1_sequence_parallel=*/true,
                    /*shared_expert=*/true));
  }

  if (moe_args.enable_mega_moe && moe_args.is_gated &&
      model_args.hidden_act() == "silu" && !swiglu_limit &&
      !moe_args.use_hash && tp_pg_->world_size() == 1 &&
      options.dtype().toScalarType() == torch::kBFloat16) {
    const MegaMoeConfig config{hidden_size_,
                               model_args.moe_intermediate_size(),
                               num_total_experts_,
                               topk_,
                               ep_size,
                               experts_->weight_bits(),
                               n_shared_experts_};
    if (MegaMoeExecutor::supported(
            config, options.device(), experts_->group_size())) {
      mega_.emplace(config,
                    parallel_args,
                    *experts_,
                    gate_,
                    *routed_stream_,
                    *shared_stream_);
    }
  }
}

FusedMoEImpl::RouteInfo FusedMoEImpl::prep_route(
    torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& input_ids) {
  torch::Tensor hidden_states_2d =
      hidden_states.reshape({-1, hidden_states.size(-1)});

  RouteInfo route_info;
  std::tie(route_info.reduce_weight, route_info.expert_id) =
      gate_->forward(hidden_states_2d, input_ids);
  return route_info;
}

FusedMoEImpl::RouteInfo FusedMoEImpl::route_shard(
    const torch::Tensor& rows,
    int64_t offset,
    int64_t count,
    const std::optional<torch::Tensor>& input_ids) {
  if (count == 0) {
    return {torch::empty({0, topk_}, rows.options().dtype(torch::kFloat32)),
            torch::empty({0, topk_}, rows.options().dtype(torch::kInt32))};
  }
  torch::Tensor local = rows.narrow(0, offset, count);
  std::optional<torch::Tensor> ids;
  if (input_ids.has_value()) {
    torch::Tensor flat = input_ids->reshape({-1});
    if (flat.numel() != rows.size(0)) {
      CHECK_GT(flat.numel(), 0);
      CHECK_EQ(rows.size(0) % flat.numel(), 0);
      flat = flat.repeat_interleave(rows.size(0) / flat.numel());
    }
    ids = flat.narrow(0, offset, count);
  }
  return prep_route(local, ids);
}

torch::Tensor FusedMoEImpl::pack_quantized_input(const torch::Tensor& rows,
                                                 ProcessGroup* replicas) const {
  CHECK(has_shared_input_smooth());
  CHECK_EQ(rows.dim(), 2);
  CHECK_EQ(rows.size(1), hidden_size_);
  const auto [start, valid, width] = tp_token_shard(rows.size(0), replicas);
  const bool gather =
      replicas && replicas->world_size() > 1 && rows.size(0) > 0;
  auto packed =
      torch::empty({gather ? width : valid,
                    hidden_size_ + static_cast<int64_t>(sizeof(float))},
                   rows.options().dtype(torch::kInt8));
  if (valid > 0) {
    auto local = packed.narrow(0, 0, valid);
    std::optional<torch::Tensor> scale;
    if (hidden_size_ % sizeof(float) == 0) {
      scale = view_as_dtype(local, torch::kFloat32)
                  .select(1, hidden_size_ / sizeof(float));
    }
    auto [values, scales] = experts_->quantize_rows(
        rows.narrow(/*dim=*/0, start, valid),
        local.narrow(/*dim=*/1, /*start=*/0, hidden_size_),
        scale);
    if (!scale.has_value()) {
      local.slice(1, hidden_size_)
          .copy_(view_as_dtype(scales.reshape({valid, 1}), torch::kInt8));
    }
  }
  return gather ? replicas->allgather_base_sync(packed).flatten(0, 1).narrow(
                      0, 0, rows.size(0))
                : packed;
}

torch::Tensor FusedMoEImpl::forward_packed_input(
    const torch::Tensor& packed,
    const RouteInfo& route,
    torch::ScalarType output_dtype) {
  experts_->ensure_weights_verified();
  CHECK(has_shared_input_smooth() && packed.scalar_type() == torch::kInt8);
  auto scales =
      view_as_dtype(
          packed.slice(1, hidden_size_).clone(torch::MemoryFormat::Contiguous),
          torch::kFloat32)
          .flatten();
  return experts_->forward(packed.narrow(1, 0, hidden_size_).contiguous(),
                           route,
                           output_dtype,
                           scales);
}

torch::Tensor FusedMoEImpl::forward_quantized_experts(
    const torch::Tensor& hidden_int8,
    const torch::Tensor& scales,
    const RouteInfo& route,
    torch::ScalarType output_dtype) {
  experts_->ensure_weights_verified();
  CHECK(has_shared_input_smooth() && hidden_int8.scalar_type() == torch::kInt8);
  return experts_->forward(hidden_int8, route, output_dtype, scales);
}

torch::Tensor FusedMoEImpl::forward_quantized_rows(const torch::Tensor& rows,
                                                   const RouteInfo& route) {
  experts_->ensure_weights_verified();
  if (experts_->can_fuse_quant_expand(rows, route.expert_id)) {
    return experts_->forward(
        rows, route, rows.scalar_type(), /*input_scale=*/std::nullopt);
  }
  auto* replicas = replicated_group();
  if (replicas && replicas->world_size() > 1) {
    return forward_packed_input(
        pack_quantized_input(rows, replicas), route, rows.scalar_type());
  }
  auto [values, scales] = experts_->quantize_rows(rows);
  return experts_->forward(values, route, rows.scalar_type(), scales);
}

torch::Tensor FusedMoEImpl::pack_route(const RouteInfo& route) {
  // Reinterpret the IDs so the collective preserves every INT32 bit.
  return torch::cat(
      {route.reduce_weight,
       route.expert_id.to(torch::kInt32).contiguous().view(torch::kFloat32)},
      1);
}

FusedMoEImpl::RouteInfo FusedMoEImpl::unpack_route(
    const torch::Tensor& packed) {
  const int64_t topk = packed.size(1) / 2;
  return {packed.narrow(1, 0, topk).contiguous(),
          packed.narrow(1, topk, topk).contiguous().view(torch::kInt32)};
}

ProcessGroup* FusedMoEImpl::replicated_group() const {
  // Native MLU prefill CP is admitted with DP=1. Outside an active CP
  // shard the entire TP x CP domain holds the same token rows.
  if (parallel_args_.cp_size() > 1) {
    CHECK_EQ(parallel_args_.dp_size(), 1);
    return parallel_args_.process_group_;
  }
  return parallel_args_.tp_group_;
}

FusedMoEImpl::RouteInfo FusedMoEImpl::route_within_group(
    const torch::Tensor& rows,
    ProcessGroup* replicas,
    const std::optional<torch::Tensor>& input_ids) {
  const int64_t count = rows.size(0);
  const auto shard = tp_token_shard(count, replicas);
  RouteInfo route =
      route_shard(rows, shard.offset, shard.valid_rows, input_ids);
  if (!replicas || replicas->world_size() == 1 || count == 0) {
    return route;
  }
  torch::Tensor packed = pad_tokens(pack_route(route), shard.padded_rows).first;
  return unpack_route(
      replicas->allgather_base_sync(packed).flatten(0, 1).narrow(0, 0, count));
}

FusedMoEImpl::RouteInfo FusedMoEImpl::route_replicated(
    const torch::Tensor& rows,
    const std::optional<torch::Tensor>& input_ids) {
  return route_within_group(rows, replicated_group(), input_ids);
}

torch::Tensor FusedMoEImpl::forward_decode_shard(
    const torch::Tensor& rows,
    const std::optional<FusedMoEImpl::RouteInfo>& selected,
    const std::optional<torch::Tensor>& input_ids) {
  return dispatch_and_gather(rows, replicated_group(), selected, input_ids);
}

torch::Tensor FusedMoEImpl::dispatch_and_gather(
    const torch::Tensor& rows,
    ProcessGroup* replicas,
    const std::optional<RouteInfo>& selected,
    const std::optional<torch::Tensor>& input_ids) {
  const auto [start, valid, width] = tp_token_shard(rows.size(0), replicas);
  torch::Tensor shard = pad_tokens(rows.narrow(0, start, valid), width).first;
  std::optional<FusedMoEImpl::RouteInfo> route;
  // Defer routing into forward_experts_all2all when the shard is unpadded and
  // has no caller-supplied route/input_ids so eligible batches can fuse
  // gate + topk + gen_idx + quantize/expand in mega_gate_dispatch.
  if (selected.has_value() || input_ids.has_value() || valid < width ||
      width == 0) {
    FusedMoEImpl::RouteInfo resolved;
    if (selected.has_value()) {
      resolved = {selected->reduce_weight.narrow(0, start, valid),
                  selected->expert_id.narrow(0, start, valid)};
    } else {
      resolved = route_shard(rows, start, valid, input_ids);
    }
    if (valid < width) {
      resolved.reduce_weight = pad_tokens(resolved.reduce_weight, width).first;
      resolved.expert_id = pad_tokens(resolved.expert_id, width).first;
      fill_padding_route(resolved, valid);
    }
    route = std::move(resolved);
  }
  torch::Tensor output =
      forward_experts(shard, /*enable_all2all_communication=*/true, route);
  return parallel_state::gather(output, replicas, /*dim=*/0)
      .narrow(0, 0, rows.size(0));
}

torch::Tensor FusedMoEImpl::forward_shared(const torch::Tensor& hidden_states) {
  if (!shared_.mlp) {
    return {};
  }
  const int64_t num_rows =
      hidden_size_ > 0 ? hidden_states.numel() / hidden_size_ : 0;
  // In TP+EP AllReduce mode, mega_->forward_shared Union8 kernels serialize
  // with large-batch CNCL Ring AllReduce (> 16). Launch the cluster-independent
  // Union4 shared expert kernel so it overlaps concurrently with Ring
  // AllReduce for both BF16 and W8A8 decode batches.
  const bool overlap_allreduce =
      is_qwen4_model_ && parallel_args_.dp_size() == 1 &&
      parallel_args_.ep_size() > 1 && num_rows > kQwen4MegaMoeMaxDirectRows;
  if (mega_) {
    return mega_->forward_shared(
        hidden_states, shared_, /*concurrent_allreduce=*/overlap_allreduce);
  }
  return weight_shared_output(
      shared_, hidden_states, shared_.mlp(hidden_states));
}

std::optional<torch::Tensor> FusedMoEImpl::try_forward_dp_local(
    const torch::Tensor& rows,
    const std::vector<int32_t>& counts) {
  if (!mega_) {
    return std::nullopt;
  }
  experts_->ensure_weights_verified();
  return mega_->try_dp(rows, counts, shared_);
}

std::optional<torch::Tensor> FusedMoEImpl::try_forward_direct(
    const torch::Tensor& hidden_states,
    const std::optional<RouteInfo>& route) {
  if (!mega_) {
    return std::nullopt;
  }
  torch::Tensor rows = hidden_states.reshape({-1, hidden_size_});
  if (is_qwen4_model_ && parallel_args_.dp_size() == 1 &&
      parallel_args_.ep_size() > 1 &&
      rows.size(0) > kQwen4MegaMoeMaxDirectRows) {
    return std::nullopt;
  }
  if (route) {
    check_route(rows, *route);
  }
  auto result = mega_->try_direct(
      rows, route, enable_result_reduction_ ? &shared_ : nullptr);
  if (!result) {
    return std::nullopt;
  }
  auto output = result->rows.reshape(hidden_states.sizes());
  if (enable_result_reduction_ && !result->includes_shared) {
    final_comm_allreduce(output, hidden_states);
  }
  return output;
}

void FusedMoEImpl::check_route(const torch::Tensor& hidden_states_2d,
                               const RouteInfo& route_info) const {
  CHECK(route_info.reduce_weight.defined())
      << "route_info.reduce_weight must be defined";
  CHECK(route_info.expert_id.defined())
      << "route_info.expert_id must be defined";
  CHECK_EQ(route_info.reduce_weight.dim(), 2)
      << "route_info.reduce_weight must be 2D";
  CHECK_EQ(route_info.expert_id.dim(), 2) << "route_info.expert_id must be 2D";
  CHECK_EQ(route_info.reduce_weight.size(0), hidden_states_2d.size(0))
      << "route_info.reduce_weight token count mismatch";
  CHECK_EQ(route_info.expert_id.size(0), hidden_states_2d.size(0))
      << "route_info.expert_id token count mismatch";
  CHECK_EQ(route_info.reduce_weight.size(1), topk_)
      << "route_info.reduce_weight topk mismatch";
  CHECK_EQ(route_info.expert_id.size(1), topk_)
      << "route_info.expert_id topk mismatch";
  CHECK(route_info.reduce_weight.scalar_type() == torch::kFloat32)
      << "route_info.reduce_weight must be float32";
  CHECK(route_info.reduce_weight.device() == hidden_states_2d.device())
      << "route_info.reduce_weight device mismatch";
  CHECK(route_info.expert_id.device() == hidden_states_2d.device())
      << "route_info.expert_id device mismatch";
  auto expert_dtype = route_info.expert_id.scalar_type();
  CHECK(expert_dtype == torch::kInt || expert_dtype == torch::kLong)
      << "route_info.expert_id must be int32 or int64";
}

FusedMoEImpl::RouteInfo FusedMoEImpl::get_route(
    torch::Tensor& hidden_states_2d,
    bool /*enable_all2all_communication*/,
    const std::optional<RouteInfo>& route_info,
    const std::optional<torch::Tensor>& input_ids) {
  if (!route_info.has_value()) {
    return prep_route(hidden_states_2d, input_ids);
  }

  check_route(hidden_states_2d, route_info.value());
  RouteInfo route = route_info.value();
  if (route.expert_id.scalar_type() != torch::kInt) {
    route.expert_id = route.expert_id.to(torch::kInt);
  }
  return route;
}

torch::Tensor FusedMoEImpl::forward_experts(
    const torch::Tensor& hidden_states,
    bool enable_all2all_communication,
    const std::optional<RouteInfo>& route_info,
    const std::optional<torch::Tensor>& input_ids) {
  experts_->ensure_weights_verified();
  // Dispatcher: route to the appropriate path based on communication mode
  if (enable_all2all_communication) {
    return forward_experts_all2all(
        hidden_states, route_info, input_ids, decode_channel_);
  }

  if (!input_ids) {
    if (auto output = try_forward_direct(hidden_states, route_info)) {
      return *output;
    }
  }
  return forward_experts_base(hidden_states, route_info, input_ids);
}

bool FusedMoEImpl::use_decode_all2all(const ModelInputParams& input) const {
  return !decode_channel_.deep_ep.is_empty() &&
         is_decode_all2all_batch(input, parallel_args_.dp_size());
}

torch::Tensor FusedMoEImpl::forward(const torch::Tensor& hidden_states,
                                    const ModelInputParams& input_params) {
  torch::Tensor rows = hidden_states.reshape({-1, hidden_states.size(-1)});
  if (use_decode_all2all(input_params)) {
    return forward_decode_shard(rows, std::nullopt, std::nullopt)
        .reshape(hidden_states.sizes());
  }
  if (need_dp_moe_gather(parallel_args_, /*enable_moe_all2all=*/false)) {
    CHECK(enable_result_reduction_)
        << "DP MoE gather requires result reduction before slicing local rows";
    return forward_dp(hidden_states, input_params);
  }

  experts_->ensure_weights_verified();
  if (auto output = try_forward_direct(rows, std::nullopt)) {
    return output->reshape(hidden_states.sizes());
  }
  RouteInfo route = route_replicated(rows);
  if (has_shared_input_smooth()) {
    auto output = forward_quantized_rows(rows, route);
    if (enable_result_reduction_) {
      final_comm_allreduce(output, rows);
    }
    return output.reshape(hidden_states.sizes());
  }

  return forward_experts_base(rows, route, std::nullopt)
      .reshape(hidden_states.sizes());
}

torch::Tensor FusedMoEImpl::forward_dp(
    const torch::Tensor& hidden_states,
    const ModelInputParams& input,
    const std::optional<RouteInfo>& selected,
    const std::optional<torch::Tensor>& input_ids) {
  const auto dp_rows = moe_dp_row_counts(hidden_states, input, parallel_args_);
  auto rows = hidden_states.reshape({-1, hidden_states.size(-1)});
  if (selected.has_value()) {
    check_route(rows, *selected);
  }
  if (std::all_of(dp_rows.begin(), dp_rows.end(), [](int32_t count) {
        return count == 0;
      })) {
    return hidden_states;
  }
  auto* dp = parallel_args_.dp_local_process_group_;
  auto* tp = parallel_args_.tp_group_;

  if (!selected && !input_ids) {
    if (auto output = try_forward_dp_local(rows, dp_rows)) {
      return output->reshape(hidden_states.sizes());
    }
  }
  const int32_t tp_size = tp ? tp->world_size() : 1;
  auto* group = tp_size == 1 ? dp : parallel_args_.process_group_;
  CHECK(group != nullptr);
  CHECK_EQ(group->world_size(), dp_rows.size() * tp_size);
  CHECK_EQ(group->rank(), dp->rank() * tp_size + (tp ? tp->rank() : 0));

  std::vector<int32_t> shard_rows;
  shard_rows.reserve(group->world_size());
  for (const int32_t row_count : dp_rows) {
    for (int32_t rank = 0; rank < tp_size; ++rank) {
      shard_rows.emplace_back(static_cast<int32_t>(
          tp_token_shard(row_count, tp_size, rank).valid_rows));
    }
  }
  experts_->ensure_weights_verified();
  const auto shard = tp_token_shard(rows.size(0), tp);
  auto local = rows.narrow(0, shard.offset, shard.valid_rows);
  const RouteInfo route =
      selected.has_value()
          ? RouteInfo{selected->reduce_weight.narrow(
                          0, shard.offset, shard.valid_rows),
                      selected->expert_id.narrow(
                          0, shard.offset, shard.valid_rows)}
          : route_shard(rows, shard.offset, shard.valid_rows, input_ids);
  auto payload =
      has_shared_input_smooth() ? pack_quantized_input(local) : local;
  auto gathered = parallel_state::gather(payload, group, shard_rows);
  auto global_route = unpack_route(
      parallel_state::gather(pack_route(route), group, shard_rows));
  auto output =
      has_shared_input_smooth()
          ? forward_packed_input(gathered, global_route, rows.scalar_type())
          : experts_->forward(gathered, global_route, rows.scalar_type());
  final_comm_allreduce(output, rows, dp_rows);
  return output.reshape(hidden_states.sizes());
}

void FusedMoEImpl::init_decode_all2all() {
  const int64_t max_seqs =
      std::max<int64_t>(SchedulerConfig::get_instance().max_seqs_per_batch(),
                        parallel_args_.ep_size());
  const int64_t step_width =
      1 + static_cast<int64_t>(
              SpeculativeConfig::get_instance().num_speculative_tokens());
  int64_t capacity = max_seqs * step_width;
  const auto& execution = ExecutionConfig::get_instance();
  if (execution.enable_graph() &&
      !execution.enable_graph_mode_decode_no_padding()) {
    // Per-rank request buckets end at the local request limit. Also cover
    // fallback rounding of flat token rows or grouped requests.
    capacity =
        std::max(runtime::padded_decode_graph_bucket(capacity),
                 runtime::padded_decode_graph_bucket(max_seqs) * step_width);
  }
  decode_channel_ = make_all2all_channel(capacity);
}

void FusedMoEImpl::verify_loaded_weights() const {
  gate_->verify_loaded_weights();
  experts_->verify_loaded_weights();
}
void FusedMoEImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }

  if (n_shared_experts_ > 0) {
    shared_.mlp->load_state_dict(
        state_dict.get_dict_with_prefix("shared_experts."));
  }
  gate_->load_state_dict(state_dict.get_dict_with_prefix("gate."));

  experts_->load_state_dict(state_dict.get_dict_with_prefix("experts."));
}
}  // namespace layer
}  // namespace xllm
