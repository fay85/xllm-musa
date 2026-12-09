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

#include "layers/musa/qwen4_decoder_layer.h"

#include "core/layers/musa/pcp_context.h"

#include <glog/logging.h>

#include <algorithm>

#include <vector>

#include "layers/musa/normalized_hidden_states.h"

namespace xllm {
namespace layer {
namespace {

// PCP splits token rows. Qwen4 QSA has no context-parallel kernel, matching
// vLLM, so attention and PLE run on the gathered sequence and the result is
// sliced back to this rank. GDN already continues the recurrent state.
torch::Tensor pcp_full_token_axis(const torch::Tensor& local,
                                  const musa_pcp::Context& context) {
  if (local.dim() <= 1) {
    return musa_pcp::gather_rows(local, context);
  }
  const int64_t token_dim = local.dim() - 1;
  auto token_first = local.transpose(0, token_dim).contiguous();
  auto gathered = musa_pcp::gather_rows(token_first, context);
  return gathered.transpose(0, token_dim).contiguous();
}

torch::Tensor& step_tokens_storage() {
  static torch::Tensor tokens;
  return tokens;
}

}  // namespace

void bind_qwen4_step_tokens(const torch::Tensor& tokens) {
  step_tokens_storage() = tokens;
}

const torch::Tensor& qwen4_step_tokens() { return step_tokens_storage(); }

Qwen4DecoderLayerImpl::Qwen4DecoderLayerImpl(const ModelContext& context,
                                             int32_t layer_id)
    : layer_id_(layer_id) {
  const auto& args = context.get_model_args();
  const auto& quant_args = context.get_quant_args();
  const auto& parallel_args = context.get_parallel_args();
  const auto& options = context.get_tensor_options();
  full_attention_ = is_full_attention_layer(args, layer_id_);
  CHECK_GT(args.hc_count(), 1);
  CHECK_GT(args.hc_lowrank(), 0);

  std::vector<int32_t> ple_layers = args.ple_layer_ids();
  std::sort(ple_layers.begin(), ple_layers.end());
  ple_layers.erase(std::unique(ple_layers.begin(), ple_layers.end()),
                   ple_layers.end());
  for (size_t index = 0; index < ple_layers.size(); ++index) {
    if (ple_layers[index] == layer_id_ + 1) {
      ple_ = register_module(
          "ple", Qwen4PLE(args, static_cast<int32_t>(index), options));
      break;
    }
  }

  attn_hc_ = register_module(
      "attn_hyper_connection",
      Qwen4GatedResidual(args.hc_count(),
                         args.hidden_size(),
                         args.hc_lowrank(),
                         args.rms_norm_eps(),
                         /*use_combine=*/true,
                         options));
  mlp_hc_ = register_module(
      "mlp_hyper_connection",
      Qwen4GatedResidual(args.hc_count(),
                         args.hidden_size(),
                         args.hc_lowrank(),
                         args.rms_norm_eps(),
                         /*use_combine=*/true,
                         options));
  if (full_attention_) {
    CHECK_GT(args.indexer_n_heads(), 0)
        << "Qwen4 full_attention layers are Qwen Sparse Attention";
    self_attn_ = register_module(
        "self_attn",
        Qwen4QSA(args, quant_args, parallel_args, options, layer_id_));
  } else {
    linear_attn_ = register_module(
        "linear_attn",
        Qwen3_5GatedDeltaNet(args, quant_args, parallel_args, options));
  }
  moe_ = register_module("mlp",
                         Qwen3_5FusedMoE(args,
                                         FusedMoEArgs{.is_gated = true},
                                         quant_args,
                                         parallel_args,
                                         options));
}

void Qwen4DecoderLayerImpl::load_state_dict(const StateDict& state_dict) {
  if (ple_) {
    ple_->load_state_dict(state_dict.get_dict_with_prefix("ple."));
  }
  attn_hc_->load_state_dict(
      state_dict.get_dict_with_prefix("attn_hyper_connection."));
  mlp_hc_->load_state_dict(
      state_dict.get_dict_with_prefix("mlp_hyper_connection."));
  if (full_attention_) {
    self_attn_->load_state_dict(state_dict.get_dict_with_prefix("self_attn."));
  } else {
    linear_attn_->load_state_dict(
        state_dict.get_dict_with_prefix("linear_attn."));
  }
  moe_->load_state_dict(state_dict.get_dict_with_prefix("mlp."));
}

void Qwen4DecoderLayerImpl::verify_loaded_weights(
    const std::string& prefix) const {
  if (ple_) {
    ple_->verify_loaded_weights(prefix + "ple.");
  }
  attn_hc_->verify_loaded_weights(prefix + "attn_hyper_connection.");
  mlp_hc_->verify_loaded_weights(prefix + "mlp_hyper_connection.");
  if (full_attention_) {
    self_attn_->verify_loaded_weights(prefix + "self_attn.");
  } else {
    linear_attn_->verify_loaded_weights(prefix + "linear_attn.");
  }
  moe_->verify_loaded_weights();
}

torch::Tensor Qwen4DecoderLayerImpl::forward(
    torch::Tensor& x,
    std::optional<torch::Tensor>& residual,
    torch::Tensor& positions,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    const torch::Tensor& mrope_cos_sin) {
  (void)residual;
  (void)mrope_cos_sin;
  const auto& cu = input_params.attention.host.q_cu_seq_lens;
  musa_pcp::Context* pcp = attn_metadata.pcp_context;
  const bool pcp_rows =
      pcp != nullptr && x.size(0) != pcp->row_offsets.back();
  if (ple_) {
    if (attn_metadata.enable_cuda_graph &&
        (input_params.meta.batch_forward_type.is_decode() ||
         input_params.is_spec_verify)) {
      x = ple_->forward_decode_graph(x);
    } else if (pcp_rows) {
      auto full_x = musa_pcp::gather_rows(x, *pcp);
      auto full_positions = pcp_full_token_axis(positions, *pcp);
      const std::vector<int32_t> full_cu = {
          0, static_cast<int32_t>(full_x.size(0))};
      auto full_out =
          ple_->forward(full_x, qwen4_step_tokens(), full_cu, full_positions);
      x = musa_pcp::shard_rows(full_out, *pcp, /*dim=*/0);
    } else {
      // Packed verify owns one PLE history. Take its live rows directly
      // instead of interpreting the builder's cumulative host lengths twice.
      if (input_params.is_spec_verify) {
        CHECK_EQ(input_params.meta.num_sequences, 1);
        x = ple_->forward(x, qwen4_step_tokens(), {}, positions, true);
      } else {
        int32_t save_ckpt_id = -1;
        if (input_params.meta.batch_forward_type.no_decode() &&
            input_params.meta.num_sequences == 1 &&
            !input_params.embedding.linear_state_ids.empty()) {
          save_ckpt_id = input_params.embedding.linear_state_ids[0];
        }
        x = ple_->forward(
            x, qwen4_step_tokens(), cu, positions, false, -1, save_ckpt_id);
      }
    }
  }
  auto attention = attn_hc_->mix(x);
  torch::Tensor attention_out;
  if (full_attention_) {
    if (pcp_rows) {
      auto full_input = musa_pcp::gather_rows(attention.block_input, *pcp);
      auto full_positions = pcp_full_token_axis(positions, *pcp);
      const std::vector<int32_t> full_cu = {
          0, static_cast<int32_t>(full_input.size(0))};
      auto full_out = self_attn_->forward(
          full_input, full_positions, full_cu, kv_cache, attn_metadata);
      attention_out = musa_pcp::shard_rows(full_out, *pcp, /*dim=*/0);
    } else {
      attention_out = self_attn_->forward(
          attention.block_input, positions, cu, kv_cache, attn_metadata);
    }
  } else if (pcp_rows) {
    // Rank 0's prefix matches a single-GPU prefill of the same tokens. The
    // Mate continuation on rank 1 does not match the tail of that prefill
    // (Qwen4 has 32 value heads; the Qwen3.8 handoff stays on its own path).
    // Both ranks gather so the collective stays paired. Rank 0 then runs only
    // its prefix. Rank 1 reruns the whole sequence and keeps its own tail, so
    // the spliced output is the full-sequence result and its recurrent state
    // is the one decode reads.
    auto full_input = musa_pcp::gather_rows(attention.block_input, *pcp);
    AttentionMetadata meta = attn_metadata;
    meta.pcp_context = nullptr;
    NormalizedHiddenStates normed;
    if (pcp->cp_rank == 0) {
      normed.values = attention.block_input;
      attention_out = linear_attn_->forward(
          normed, meta, kv_cache, input_params);
    } else {
      const int32_t n = static_cast<int32_t>(full_input.size(0));
      int32_t history = 0;
      if (!attn_metadata.kv_seq_lens_vec.empty()) {
        history = attn_metadata.kv_seq_lens_vec[0] - n;
        if (history < 0) {
          history = 0;
        }
      }
      meta.is_prefill = history == 0;
      meta.is_chunked_prefill = history > 0;
      meta.max_query_len = n;
      meta.max_seq_len = history + n;
      meta.total_kv_len = history + n;
      meta.q_seq_lens_vec = {n};
      meta.kv_seq_lens_vec = {history + n};
      const auto idx_opt = torch::TensorOptions()
                               .dtype(torch::kInt32)
                               .device(full_input.device());
      meta.q_cu_seq_lens = torch::tensor(std::vector<int32_t>{0, n}, idx_opt);
      meta.kv_cu_seq_lens =
          torch::tensor(std::vector<int32_t>{0, history + n}, idx_opt);
      meta.q_seq_lens = torch::tensor(std::vector<int32_t>{n}, idx_opt);
      meta.kv_seq_lens =
          torch::tensor(std::vector<int32_t>{history + n}, idx_opt);
      meta.has_initial_states = torch::full(
          {1},
          history > 0,
          torch::TensorOptions()
              .dtype(torch::kBool)
              .device(full_input.device()));
      normed.values = full_input;
      auto full_out =
          linear_attn_->forward(normed, meta, kv_cache, input_params);
      attention_out = musa_pcp::shard_rows(full_out, *pcp, /*dim=*/0);
    }
  } else {
    NormalizedHiddenStates normed;
    normed.values = attention.block_input;
    attention_out = linear_attn_->forward(
        normed, attn_metadata, kv_cache, input_params);
  }
  auto mlp = mlp_hc_->combine_and_mix(
      attention.streams, attention_out, attention.injection);
  auto mlp_out = moe_->forward(mlp.block_input, input_params);
  x = mlp_hc_->combine(mlp.streams, mlp_out, mlp.injection);
  return x;
}

}  // namespace layer
}  // namespace xllm
