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

#include "core/layers/mlu/joyai/joyai_decoder_layer.h"

#include <glog/logging.h>

#include <utility>

#include "framework/parallel_state/parallel_state.h"
#include "layers/common/dp_utils.h"

namespace xllm {
namespace layer {

namespace {

bool is_mtp_layer(const ModelArgs& model_args) {
  return model_args.model_type().ends_with("_mtp");
}

}  // namespace

JoyaiDecoderLayerImpl::JoyaiDecoderLayerImpl(const ModelContext& context,
                                             int32_t layer_id)
    : parallel_args_(context.get_parallel_args()) {
  const auto& model_args = context.get_model_args();
  const auto& quant_args = context.get_quant_args();
  const auto& options = context.get_tensor_options();
  const bool mtp_layer = is_mtp_layer(model_args);
  is_moe_layer_ = mtp_layer ? model_args.mtp_mlp_type() != "dense"
                            : layer_id >= model_args.first_k_dense_replace();

  if (parallel_args_.ep_size() > 1) {
    CHECK(parallel_args_.ep_size() == parallel_args_.world_size())
        << "JoyAI MoE only supports ep_size equal to world size";
  }

  attention_ = register_module("self_attn", JoyaiAttention(context));
  input_norm_ = register_module(
      "input_layernorm",
      RMSNorm(model_args.hidden_size(), model_args.rms_norm_eps(), options));
  post_norm_ = register_module(
      "post_attention_layernorm",
      RMSNorm(model_args.hidden_size(), model_args.rms_norm_eps(), options));

  if (is_moe_layer_) {
    const std::shared_ptr<ModelStreamRegistry>& stream_registry =
        context.stream_registry();
    sparse_moe_ = register_module(
        "mlp",
        JoyaiSparseMoEBlock(
            model_args,
            quant_args,
            parallel_args_,
            options,
            stream_registry->get(ExecutionStreamRole::COMMUNICATION),
            stream_registry->get(ExecutionStreamRole::AUXILIARY_COMPUTE),
            "model.layers." + std::to_string(layer_id) + ".mlp"));
  } else {
    mlp_ = register_module("mlp",
                           MluDenseMLP(model_args.hidden_size(),
                                       model_args.intermediate_size(),
                                       /*is_gated=*/true,
                                       /*has_bias=*/false,
                                       model_args.hidden_act(),
                                       /*enable_result_reduction=*/false,
                                       quant_args,
                                       parallel_args_.tp_group_,
                                       options));
  }
}

void JoyaiDecoderLayerImpl::load_state_dict(const StateDict& state_dict) {
  attention_->load_state_dict(state_dict.get_dict_with_prefix("self_attn."));
  input_norm_->load_state_dict(
      state_dict.get_dict_with_prefix("input_layernorm."));
  post_norm_->load_state_dict(
      state_dict.get_dict_with_prefix("post_attention_layernorm."));
  if (sparse_moe_) {
    sparse_moe_->load_state_dict(state_dict.get_dict_with_prefix("mlp."));
  } else {
    mlp_->load_state_dict(state_dict.get_dict_with_prefix("mlp."));
  }
}

void JoyaiDecoderLayerImpl::verify_loaded_weights() const {
  attention_->verify_loaded_weights();
  if (sparse_moe_) {
    sparse_moe_->verify_loaded_weights();
  }
}

torch::Tensor JoyaiDecoderLayerImpl::reduce_out(torch::Tensor x,
                                                ProcessGroup* pg) const {
  if (pg == nullptr || pg->world_size() <= 1) {
    return x;
  }
  return parallel_state::reduce(x, pg);
}

torch::Tensor JoyaiDecoderLayerImpl::forward_mtp(
    torch::Tensor& x,
    std::optional<torch::Tensor>& residual,
    torch::Tensor& positions,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    const std::optional<torch::Tensor>& /*input_ids*/,
    const std::optional<DsaTopkState>& /*topk_input*/,
    std::optional<DsaTopkState>& /*topk_output*/) {
  return forward_impl(x,
                      residual,
                      positions,
                      attn_metadata,
                      kv_cache,
                      input_params,
                      /*allow_residual_threading=*/false);
}

torch::Tensor JoyaiDecoderLayerImpl::forward(
    torch::Tensor& x,
    std::optional<torch::Tensor>& residual,
    torch::Tensor& positions,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    const std::optional<torch::Tensor>& /*input_ids*/) {
  return forward_impl(x,
                      residual,
                      positions,
                      attn_metadata,
                      kv_cache,
                      input_params,
                      /*allow_residual_threading=*/true);
}

torch::Tensor JoyaiDecoderLayerImpl::forward_impl(
    torch::Tensor& x,
    std::optional<torch::Tensor>& residual,
    torch::Tensor& positions,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    bool allow_residual_threading) {
  const int64_t input_tokens = (x.defined() && x.dim() >= 1) ? x.size(0) : 0;
  std::optional<JoyaiSparseMoEBlockImpl::ExecCfg> exec_cfg;
  if (sparse_moe_) {
    exec_cfg = sparse_moe_->plan_exec(input_params);
  }

  const bool allow_fused_mla =
      attention_->can_run_fused_mla(attn_metadata, kv_cache) &&
      !(parallel_args_.tp_group_ != nullptr &&
        parallel_args_.tp_group_->world_size() > 1 && exec_cfg.has_value() &&
        exec_cfg->enable_all2all);

  torch::Tensor ffn_in;
  torch::Tensor skip_local;
  std::optional<JoyaiSparseMoEBlockImpl::PrepOut> moe_prep;

  if (allow_fused_mla) {
    auto [fused_ffn_in, residual_out] =
        attention_->forward_fused_mla(positions,
                                      x,
                                      residual,
                                      input_norm_->weight(),
                                      post_norm_->weight(),
                                      attn_metadata,
                                      kv_cache);
    if (!sparse_moe_) {
      ffn_in = fused_ffn_in;
      skip_local = residual_out;
    } else if (exec_cfg->enable_all2all) {
      moe_prep = JoyaiSparseMoEBlockImpl::PrepOut{
          .ffn_in = fused_ffn_in,
          .skip_local = residual_out,
          .pad_info = {fused_ffn_in.size(0),
                       fused_ffn_in.size(0),
                       /*active=*/false},
          .need_tp_pad = true,
      };
      ffn_in = fused_ffn_in;
      skip_local = residual_out;
    } else if (exec_cfg->need_dp_gather) {
      const int64_t target_tokens = get_dp_gather_tokens(
          input_params.parallel.dp_global_token_nums, parallel_args_);
      auto pad = pad_tokens(fused_ffn_in, target_tokens);
      torch::Tensor ffn_shard = pad.first;
      if (parallel_args_.tp_group_ != nullptr &&
          parallel_args_.tp_group_->world_size() > 1) {
        const int64_t tp_size = parallel_args_.tp_group_->world_size();
        CHECK_EQ(target_tokens % tp_size, 0)
            << "target_tokens " << target_tokens
            << " must be divisible by tp_size " << tp_size;
        const int64_t shard_tokens = target_tokens / tp_size;
        const int64_t tp_rank = parallel_args_.tp_group_->rank();
        ffn_shard =
            ffn_shard
                .slice(0, tp_rank * shard_tokens, (tp_rank + 1) * shard_tokens)
                .contiguous();
      }
      CHECK(parallel_args_.dp_local_process_group_ != nullptr)
          << "dp gather prep requires dp_local_process_group_";
      const int64_t dp_rank = parallel_args_.dp_local_process_group_->rank();
      CHECK_GE(dp_rank, 0);
      CHECK_LT(dp_rank,
               static_cast<int64_t>(
                   input_params.parallel.dp_global_token_nums.size()));
      const int64_t local_token_num =
          input_params.parallel.dp_global_token_nums[dp_rank];
      moe_prep = JoyaiSparseMoEBlockImpl::PrepOut{
          .ffn_in = ffn_shard,
          .skip_local = residual_out.slice(0, 0, local_token_num),
          .pad_info = pad.second,
          .need_dp_gather = true,
      };
      ffn_in = ffn_shard;
      skip_local = moe_prep->skip_local;
    } else {
      moe_prep = JoyaiSparseMoEBlockImpl::PrepOut{
          .ffn_in = fused_ffn_in,
          .skip_local = residual_out,
      };
      ffn_in = fused_ffn_in;
      skip_local = residual_out;
    }
  } else {
    if (residual.has_value() && residual->defined()) {
      std::tie(x, residual) = input_norm_->forward(x, residual);
    } else {
      residual = x;
      x = std::get<0>(input_norm_->forward(x));
    }

    x = attention_->forward_fallback(positions, x, attn_metadata, kv_cache);
    if (sparse_moe_ && (exec_cfg->enable_all2all || exec_cfg->need_dp_gather)) {
      moe_prep = sparse_moe_->prep_in(std::move(x),
                                      residual.value(),
                                      input_params,
                                      exec_cfg.value(),
                                      PostAttnLayout::TP_SHARD);
      moe_prep->ffn_in = std::get<0>(post_norm_->forward(moe_prep->ffn_in));
      ffn_in = moe_prep->ffn_in;
      skip_local = moe_prep->skip_local;
    } else {
      x = reduce_out(std::move(x), parallel_args_.tp_group_);
      skip_local = x + residual.value();
      ffn_in = std::get<0>(post_norm_->forward(skip_local));
      if (sparse_moe_) {
        moe_prep = JoyaiSparseMoEBlockImpl::PrepOut{
            .ffn_in = ffn_in,
            .skip_local = skip_local,
        };
      }
    }
  }

  auto make_comm_fns = [this]() {
    return JoyaiSparseMoEBlockImpl::CommFns{
        .reduce =
            [this](torch::Tensor y, ProcessGroup* pg) {
              return reduce_out(std::move(y), pg);
            },
        .launch_reduce =
            [](torch::Tensor y, ProcessGroup* pg) {
              return parallel_state::launch_reduce(std::move(y), pg);
            },
        .finish_reduce =
            [](parallel_state::ReduceAsyncCtx ctx) {
              return parallel_state::finish_reduce(std::move(ctx));
            },
    };
  };

  if (sparse_moe_ && moe_prep.has_value() &&
      sparse_moe_->can_use_dp_local_shared(*moe_prep)) {
    x = sparse_moe_->forward_dp_local_shared(
        *moe_prep, input_params, make_comm_fns());
    residual = std::nullopt;
    return x;
  }

  x = ffn_in;
  if (moe_prep.has_value()) {
    x = sparse_moe_->gather_in(*moe_prep, input_params);
  }

  if (sparse_moe_) {
    x = sparse_moe_->forward_joyai(
        std::move(x), exec_cfg->enable_all2all, make_comm_fns());
  } else {
    x = mlp_(std::move(x));
    x = reduce_out(std::move(x), parallel_args_.tp_group_);
  }

  const bool can_thread_residual =
      allow_residual_threading && allow_fused_mla &&
      attention_->supports_residual_threading(attn_metadata, input_tokens);

  if (moe_prep.has_value() &&
      (moe_prep->need_dp_gather || moe_prep->need_tp_pad)) {
    x = sparse_moe_->merge_out(std::move(x), *moe_prep, input_params);
  } else if (can_thread_residual && skip_local.sizes() == x.sizes()) {
    residual = skip_local;
    return x;
  } else {
    x = x + skip_local;
  }

  residual = std::nullopt;
  return x;
}

}  // namespace layer
}  // namespace xllm
