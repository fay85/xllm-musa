/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/layers/musa/glm5_next/glm5_next_decoder_layer.h"

#include <ATen/record_function.h>
#include <glog/logging.h>

#include <string>
#include <tuple>
#include <utility>

#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/layers/common/dsa_topk_share_plan.h"
#include "core/util/env_var.h"

namespace xllm::layer {
namespace {

std::string layer_type_at(const std::vector<std::string>& types,
                          int32_t layer_id,
                          const std::string& fallback) {
  CHECK_GE(layer_id, 0);
  if (layer_id < static_cast<int32_t>(types.size())) {
    return types[static_cast<size_t>(layer_id)];
  }
  return fallback;
}

}  // namespace

Glm5NextLayerRole resolve_glm5_next_layer_role(const ModelArgs& args,
                                               int32_t layer_id) {
  const std::string attention_type =
      layer_type_at(args.layer_types(), layer_id, "deepseek_sparse_attention");
  CHECK(attention_type == "linear_attention" ||
        attention_type == "deepseek_sparse_attention" ||
        attention_type == "attention" || attention_type == "full_attention")
      << "Unsupported GLM5-Next attention layer type at layer " << layer_id
      << ": " << attention_type;
  const std::string mlp_type =
      layer_type_at(args.mlp_layer_types(), layer_id, "sparse");
  CHECK(mlp_type == "dense" || mlp_type == "sparse")
      << "Unsupported GLM5-Next MLP layer type at layer " << layer_id << ": "
      << mlp_type;
  return {
      .attention = attention_type == "linear_attention"
                       ? Glm5NextAttentionRole::KDA
                       : Glm5NextAttentionRole::DSA,
      .mlp = mlp_type == "dense" ? Glm5NextMlpRole::DENSE
                                 : Glm5NextMlpRole::SPARSE,
  };
}

Glm5NextDecoderLayerImpl::Glm5NextDecoderLayerImpl(const ModelContext& context,
                                                   int32_t layer_id)
    : layer_id_(layer_id),
      role_(resolve_glm5_next_layer_role(context.get_model_args(), layer_id)),
      uses_mhc_(context.get_model_args().model_type() != "glm5_next_mtp") {
  const ModelArgs& args = context.get_model_args();
  const QuantArgs& quant_args = context.get_quant_args();
  const ParallelArgs& parallel_args = context.get_parallel_args();
  const torch::TensorOptions& options = context.get_tensor_options();
  prefill_cp_enabled_ = parallel_args.cp_size() > 1 &&
                        util::get_bool_env("XLLM_GLM5_PREFILL_CP", false);
  if (prefill_cp_enabled_) {
    CHECK(parallel_args.tp_group_ != nullptr);
    CHECK_EQ(parallel_args.tp_group_->world_size(), 1);
    single_rank_group_ = std::make_unique<ProcessGroup>(0, 1, options.device());
  }
  const int64_t hidden_size = args.hidden_size();
  const double norm_eps = static_cast<double>(args.rms_norm_eps());
  if (uses_mhc_) {
    attn_hc_pre_ = register_module("attn_hc_pre",
                                   MHCPre(args.hc_mult(),
                                          hidden_size,
                                          args.hc_sinkhorn_iters(),
                                          static_cast<double>(args.hc_eps()),
                                          norm_eps,
                                          options));
    ffn_hc_pre_ = register_module("ffn_hc_pre",
                                  MHCPre(args.hc_mult(),
                                         hidden_size,
                                         args.hc_sinkhorn_iters(),
                                         static_cast<double>(args.hc_eps()),
                                         norm_eps,
                                         options));
    hc_post_ = register_module("hc_post", MHCPost(norm_eps));
  }
  input_norm_ = register_module(
      "input_layernorm", RMSNorm(hidden_size, args.rms_norm_eps(), options));
  post_norm_ =
      register_module("post_attention_layernorm",
                      RMSNorm(hidden_size, args.rms_norm_eps(), options));
  if (role_.attention == Glm5NextAttentionRole::KDA) {
    linear_attention_ =
        register_module("self_attn", Glm5NextLinearAttention(context));
  } else {
    const int32_t plan_layer_id =
        args.model_type() == "glm5_next_mtp" ? 0 : layer_id;
    enable_indexer_ = DsaTopkSharePlan(args).layer_uses_indexer(plan_layer_id);
    mla_attention_ = register_module(
        "self_attn",
        Glm5NextMLAAttention(args, parallel_args, options, enable_indexer_));
  }
  if (role_.mlp == Glm5NextMlpRole::DENSE) {
    dense_mlp_ = register_module(
        "mlp",
        DenseMLP(hidden_size,
                 args.intermediate_size(),
                 /*is_gated=*/true,
                 /*has_bias=*/false,
                 args.hidden_act(),
                 /*enable_result_reduction=*/!prefill_cp_enabled_,
                 quant_args,
                 single_rank_group_ ? single_rank_group_.get()
                                    : parallel_args.tp_group_,
                 options,
                 /*module_prefix=*/"",
                 static_cast<double>(args.swiglu_limit())));
  } else {
    sparse_gate_ =
        register_module("gate", RoutedMoeGate(args, quant_args, options));
    sparse_moe_ = register_module(
        "mlp", RoutedMoe(args, quant_args, parallel_args, options, layer_id));
  }
}

void Glm5NextDecoderLayerImpl::load_state_dict(const StateDict& state_dict) {
  const StateDict attention_state = state_dict.get_dict_with_prefix(
      std::vector<std::string>{"self_attn.", "attn."});
  if (linear_attention_) {
    linear_attention_->load_state_dict(attention_state);
  } else {
    mla_attention_->load_state_dict(attention_state);
  }
  input_norm_->load_state_dict(
      state_dict.get_dict_with_prefix("input_layernorm."));
  post_norm_->load_state_dict(
      state_dict.get_dict_with_prefix("post_attention_layernorm."));
  const StateDict mlp_state =
      state_dict.get_dict_with_prefix(std::vector<std::string>{"mlp.", "ffn."});
  if (dense_mlp_) {
    dense_mlp_->load_state_dict(mlp_state);
  } else {
    StateDict gate_state = mlp_state.get_dict_with_prefix("gate.");
    if (gate_state.size() == 0) {
      gate_state = state_dict.get_dict_with_prefix("gate.");
    }
    if (gate_state.size() > 0) {
      sparse_gate_->load_state_dict(gate_state);
    }
    sparse_moe_->load_state_dict(mlp_state);
  }
  if (uses_mhc_) {
    attn_hc_pre_->load_state_dict(
        get_mhc_state(state_dict, "attn_hc_pre.", "hc_attn_"));
    ffn_hc_pre_->load_state_dict(
        get_mhc_state(state_dict, "ffn_hc_pre.", "hc_ffn_"));
  }
}

void Glm5NextDecoderLayerImpl::verify_loaded_weights() const {
  if (uses_mhc_) {
    attn_hc_pre_->verify_loaded_weights("attn_hc_pre.");
    ffn_hc_pre_->verify_loaded_weights("ffn_hc_pre.");
  }
  if (linear_attention_) {
    linear_attention_->verify_loaded_weights("self_attn.");
  } else {
    mla_attention_->verify_loaded_weights();
  }
  if (sparse_gate_) {
    sparse_gate_->verify_loaded_weights("mlp.gate.");
  }
  if (sparse_moe_) {
    sparse_moe_->verify_loaded_weights("mlp.");
  }
}

void Glm5NextDecoderLayerImpl::run_idle_experts(
    const torch::Tensor& empty,
    const ModelInputParams& params) {
  if (sparse_moe_) {
    sparse_moe_->run_idle_experts(empty, params);
  }
}

torch::Tensor Glm5NextDecoderLayerImpl::forward(
    torch::Tensor& hidden_states,
    std::optional<torch::Tensor>& residual,
    torch::Tensor& positions,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    std::optional<PendingMHC>* pending_mhc,
    bool is_last_layer,
    kernel::musa::Glm5NextIndexerSelection* shared_selection,
    kernel::musa::SparseMlaDecodePlan* verify_plan) {
  // Keep Torch and TVM-FFI work on one concrete compute stream for the whole
  // layer.  The KDA path contains collectives on the MCCL stream; its
  // ProcessGroup wait joins those collectives back to this current stream.
  kernel::musa::TvmffiComputeStreamGuard compute_stream_guard(
      hidden_states.device());
  const bool use_prefill_cp = attn_metadata.glm5_prefill_cp_enabled;
  CHECK(!use_prefill_cp || prefill_cp_enabled_);
  if (use_prefill_cp) {
    CHECK(attn_metadata.is_prefill || attn_metadata.is_chunked_prefill);
    CHECK(!attn_metadata.is_dummy && !attn_metadata.is_mixed &&
          !attn_metadata.is_spec_verify);
    const int64_t rows = attn_metadata.glm5_prefill_local_row_end -
                         attn_metadata.glm5_prefill_local_row_begin;
    CHECK_EQ(hidden_states.size(0), rows);
    CHECK_EQ(positions.numel(), rows);
    if (pending_mhc != nullptr && pending_mhc->has_value()) {
      CHECK_EQ(pending_mhc->value().residual.size(0), rows);
      CHECK_EQ(pending_mhc->value().x.size(0), rows);
    }
  }
  residual = std::nullopt;
  const bool has_pending = pending_mhc != nullptr && pending_mhc->has_value();
  if (!uses_mhc_) {
    CHECK(!has_pending)
        << "GLM5 MTP decoder does not support a pending mHC state";
  }
  torch::Tensor residual_attention;
  MHCPreOutput attention_hc;
  torch::Tensor attention_input;
  if (!uses_mhc_) {
    residual_attention = hidden_states;
    RECORD_USER_SCOPE("nn.Module: RMSNorm_input");
    attention_input = std::get<0>(input_norm_->forward(hidden_states));
  } else if (has_pending) {
    PendingMHC& pending = pending_mhc->value();
    RECORD_USER_SCOPE("nn.Module: MHCPre_post_pre_norm");
    std::tie(attention_input,
             residual_attention,
             attention_hc.post,
             attention_hc.comb) =
        attn_hc_pre_->post_pre_norm(pending.x,
                                    pending.residual,
                                    pending.post,
                                    pending.comb,
                                    input_norm_->weight());
    pending_mhc->reset();
  } else {
    residual_attention = hidden_states;
    {
      RECORD_USER_SCOPE("nn.Module: MHCPre_forward");
      attention_hc = attn_hc_pre_->forward(hidden_states);
    }
    attention_input =
        attention_hc.output.numel() == 0 ? attention_hc.output : ([&]() {
          RECORD_USER_SCOPE("nn.Module: RMSNorm_input");
          return std::get<0>(input_norm_->forward(attention_hc.output));
        })();
  }

  torch::Tensor attention_output;
  if (linear_attention_) {
    RECORD_USER_SCOPE("nn.Module: Glm5NextLinearAttention");
    attention_output = linear_attention_->forward(
        attention_input, attn_metadata, kv_cache, input_params);
  } else {
    if (!enable_indexer_) {
      CHECK_NOTNULL(shared_selection);
    }
    RECORD_USER_SCOPE("nn.Module: DeepseekV2AttentionMLA");
    auto [output, selection] =
        mla_attention_->forward(positions,
                                attention_input,
                                attn_metadata,
                                kv_cache,
                                enable_indexer_ ? nullptr : shared_selection,
                                verify_plan);
    if (enable_indexer_ && shared_selection != nullptr) {
      *shared_selection = std::move(selection);
    }
    attention_output = std::move(output);
  }

  auto run_ffn = [&](torch::Tensor ffn_input) {
    torch::Tensor ffn_output;
    if (dense_mlp_) {
      if (use_prefill_cp && ffn_input.size(0) == 0) {
        ffn_output = torch::empty_like(ffn_input);
      } else {
        RECORD_USER_SCOPE("nn.Module: DeepseekV2MLP");
        ffn_output = dense_mlp_->forward(ffn_input);
      }
    } else {
      torch::Tensor ffn_input_2d = ffn_input.reshape({-1, ffn_input.size(-1)});
      const bool is_prefill =
          attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;
      ModelInputParams moe_input_params;
      moe_input_params.parallel.dp_global_token_nums =
          input_params.parallel.dp_global_token_nums;
      moe_input_params.attn_metadata = input_params.attn_metadata;
      moe_input_params.is_spec_verify = input_params.is_spec_verify;
      moe_input_params.meta.batch_forward_type =
          input_params.meta.batch_forward_type;
      if (moe_input_params.meta.batch_forward_type.is_empty()) {
        if (attn_metadata.is_chunked_prefill) {
          moe_input_params.meta.batch_forward_type =
              BatchForwardType::CHUNKED_PREFILL;
        } else if (attn_metadata.is_prefill) {
          moe_input_params.meta.batch_forward_type = BatchForwardType::PREFILL;
        } else {
          moe_input_params.meta.batch_forward_type = BatchForwardType::DECODE;
        }
      }
      auto pending_shared = sparse_moe_->enqueue_verify_shared_expert(
          ffn_input_2d, moe_input_params);
      RECORD_USER_SCOPE("nn.Module: MoEGate");
      auto [topk_weights, topk_ids] =
          sparse_gate_->forward(ffn_input_2d, is_prefill);
      {
        RECORD_USER_SCOPE("nn.Module: DeepEPMoE");
        ffn_output = sparse_moe_->forward_with_selected_experts(
            ffn_input_2d,
            topk_weights,
            topk_ids,
            moe_input_params,
            /*skip_tp_allreduce=*/false,
            /*output_buffer=*/{},
            /*token_shard=*/nullptr,
            std::move(pending_shared));
      }
      ffn_output = ffn_output.reshape(ffn_input.sizes());
    }
    return ffn_output;
  };

  if (!uses_mhc_) {
    torch::Tensor residual_ffn = residual_attention + attention_output;
    RECORD_USER_SCOPE("nn.Module: RMSNorm_post_attention");
    torch::Tensor ffn_input = std::get<0>(post_norm_->forward(residual_ffn));
    hidden_states = residual_ffn + run_ffn(std::move(ffn_input));
    return hidden_states;
  }

  torch::Tensor ffn_input;
  torch::Tensor residual_ffn;
  MHCPreOutput ffn_hc;
  {
    RECORD_USER_SCOPE("nn.Module: MHCPre_post_pre_norm");
    std::tie(ffn_input, residual_ffn, ffn_hc.post, ffn_hc.comb) =
        ffn_hc_pre_->post_pre_norm(attention_output,
                                   residual_attention,
                                   attention_hc.post,
                                   attention_hc.comb,
                                   post_norm_->weight());
  }
  torch::Tensor ffn_output = run_ffn(std::move(ffn_input));
  if (!is_last_layer && pending_mhc != nullptr) {
    pending_mhc->emplace(
        PendingMHC{ffn_output, residual_ffn, ffn_hc.post, ffn_hc.comb});
    return ffn_output;
  }
  {
    RECORD_USER_SCOPE("nn.Module: MHCPost");
    std::tie(hidden_states, std::ignore) =
        hc_post_->forward(ffn_output, residual_ffn, ffn_hc.post, ffn_hc.comb);
  }
  return hidden_states;
}

}  // namespace xllm::layer
