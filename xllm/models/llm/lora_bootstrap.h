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

#include <algorithm>

#include "core/framework/lora/lora_runtime.h"
#include "core/framework/model_context.h"

namespace xllm {

// Start the LoRA hot-swap executor for this engine. The runtime keeps the
// model's device / dtype so /v1/load_lora_adapter knows where to place
// weights, and set_model_device_dtype also spawns the pinned executor
// thread that owns the NPU context -- without it every dynamic load fails
// with "executor not started". The hot-swap install
// config passes the TP / MoE shape the executor needs to pick between the
// per-proj and MoE-experts installers.
//
// Called from the CausalLM base ctors so every model family gets it without
// per-model edits. Idempotent and last-writer-wins (single model per engine
// today); the executor itself only spawns once. No-op when LoRA is
// disabled, so stock deployments pay one enabled() check per model build.
inline void bootstrap_lora_runtime(const ModelContext& context) {
  auto& runtime = LoRARuntime::instance();
  if (!runtime.enabled()) {
    return;
  }

  const auto& options = context.get_tensor_options();
  const torch::Device device = options.device();
  const torch::ScalarType dtype = options.dtype().toScalarType();
  runtime.set_model_device_dtype(device, dtype);

  const ModelArgs& model_args = context.get_model_args();
  const ParallelArgs& parallel_args = context.get_parallel_args();

  LoRARuntime::HotswapConfig cfg;
  const int32_t tp_size = std::max<int32_t>(1, parallel_args.tp_size());
  const int32_t tp_rank = parallel_args.tp_group_ != nullptr
                              ? parallel_args.tp_group_->rank()
                              : parallel_args.rank() % tp_size;
  if (parallel_args.tp_group_ == nullptr && tp_size > 1) {
    LOG(WARNING) << "[LoRA bootstrap] tp_group is unavailable; assuming TP "
                    "rank "
                 << tp_rank << " from global rank " << parallel_args.rank();
  }
  cfg.tp = TPInfo{tp_size, tp_rank};
  cfg.dp_size = std::max<int32_t>(1, parallel_args.dp_size());
  cfg.install_per_proj = true;

  // Per-projection TP shard plan for the attention projections that the LoRA
  // wrappers consume. Sizes mirror Qwen3NextAttention/Qwen2Attention:
  //   q: (n_heads / tp) * head_dim, doubled when attn_output_gate fuses the
  //      gate lane into q;
  //   k/v: (n_kv_heads / tp) * head_dim, or one head when tp > n_kv_heads
  //      (replicated across tp groups);
  //   o: input is n_heads * head_dim, split evenly by tp.
  // gate/up/down are intentionally left full for now: their local size
  // depends on the MLP variant (dense vs shared expert) and is handled by the
  // wrappers' forward-time slicing.
  if (tp_size > 1 && LoRARuntime::instance().config().enable_lora_tp_shard) {
    const int64_t total_heads = model_args.n_heads();
    const int64_t total_kv_heads =
        model_args.n_kv_heads().value_or(total_heads);
    const int64_t head_dim = model_args.head_dim();
    if (total_heads > 0 && total_heads % tp_size == 0 && head_dim > 0) {
      const bool gate = model_args.attn_output_gate();
      const int64_t q_heads_local = total_heads / tp_size;
      const int64_t q_full = (gate ? total_heads * 2 : total_heads) * head_dim;
      const int64_t q_local =
          (gate ? q_heads_local * 2 : q_heads_local) * head_dim;
      ProjShard q_shard;
      q_shard.out_full = q_full;
      q_shard.out_local = q_local;
      q_shard.shard_b = true;
      q_shard.b_shard_index = tp_rank;
      q_shard.b_num_shards = tp_size;
      cfg.proj_shards.emplace("q_proj", q_shard);

      const int64_t kv_heads_local =
          total_kv_heads >= tp_size ? total_kv_heads / tp_size : 1;
      const int64_t kv_full = total_kv_heads * head_dim;
      const int64_t kv_local = kv_heads_local * head_dim;
      const int32_t kv_num_shards = static_cast<int32_t>(kv_full / kv_local);
      const int32_t kv_shard_index =
          kv_num_shards > 0 ? tp_rank * kv_num_shards / tp_size : 0;
      ProjShard kv_shard;
      kv_shard.out_full = kv_full;
      kv_shard.out_local = kv_local;
      kv_shard.shard_b = true;
      kv_shard.b_shard_index = kv_shard_index;
      kv_shard.b_num_shards = kv_num_shards;
      cfg.proj_shards.emplace("k_proj", kv_shard);
      cfg.proj_shards.emplace("v_proj", kv_shard);

      const int64_t o_full = total_heads * head_dim;
      const int64_t o_local = q_heads_local * head_dim;
      ProjShard o_shard;
      o_shard.in_full = o_full;
      o_shard.in_local = o_local;
      o_shard.shard_a = true;
      cfg.proj_shards.emplace("o_proj", o_shard);
    }
  }

  // MoE discriminator: only MoE checkpoints carry activated experts, so a
  // positive num_experts_per_tok is the reliable "is MoE" probe. Dense
  // models default to 0 and skip the experts installer entirely.
  cfg.install_moe_experts = model_args.num_experts_per_tok() > 0;
  cfg.num_experts_total = model_args.num_experts();
  // Same shard math as FusedMoE (num_experts / ep_size, ep_rank * slice).
  const int32_t ep_size = std::max<int32_t>(1, parallel_args.ep_size());
  cfg.num_experts_per_rank = cfg.num_experts_total / ep_size;
  int32_t ep_rank = 0;
  if (ep_size > 1) {
    if (parallel_args.moe_ep_group_ != nullptr) {
      ep_rank = parallel_args.moe_ep_group_->rank();
    } else {
      // No EP group during early bootstrap: fall back to the common
      // innermost-EP rank layout and let the loud warning point at any
      // deployment where that assumption breaks.
      ep_rank = parallel_args.rank() % ep_size;
      LOG(WARNING) << "[LoRA bootstrap] ep_size=" << ep_size
                   << " but no moe_ep_group yet; assuming ep_rank=" << ep_rank
                   << " from rank " << parallel_args.rank();
    }
  }
  cfg.start_expert_id = ep_rank * cfg.num_experts_per_rank;
  cfg.moe_intermediate_size = model_args.moe_intermediate_size();

  // Expert MLP shard. FusedMoE picks tp_pg_ = moe_tp_group_ when it exists,
  // else the attention tp group; mirror that so the stored A_down/B_gate
  // slices line up with the base weights. Under EP these groups differ
  // (e.g. tp=8, ep=8 -> moe_tp=1). If the group is not created yet, fall
  // back to the standard tp/ep split with rank-in-group = tp_rank %
  // moe_tp_size.
  TPInfo moe_tp = cfg.tp;
  if (parallel_args.moe_tp_group_ != nullptr) {
    moe_tp.tp_size =
        std::max<int32_t>(1, parallel_args.moe_tp_group_->world_size());
    moe_tp.tp_rank = parallel_args.moe_tp_group_->rank();
  } else if (ep_size > 1) {
    moe_tp.tp_size = std::max<int32_t>(1, tp_size / ep_size);
    moe_tp.tp_rank = tp_size > 0 ? (tp_rank % moe_tp.tp_size) : 0;
  }
  cfg.moe_tp = moe_tp;

  runtime.set_hotswap_config(cfg);
  LOG(INFO) << "[LoRA bootstrap] hot-swap executor armed on device=" << device
            << " dtype=" << dtype << " tp_size=" << parallel_args.tp_size()
            << " dp_size=" << cfg.dp_size
            << " moe_tp=" << moe_tp.tp_size << "/" << moe_tp.tp_rank
            << " moe=" << cfg.install_moe_experts;
}

}  // namespace xllm
