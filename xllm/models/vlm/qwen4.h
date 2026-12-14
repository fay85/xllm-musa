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

#pragma once

#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include "models/llm/qwen4.h"
#include "models/vlm/qwen3_5.h"

namespace xllm {

using Qwen4ForConditionalGenerationImpl =
    Qwen3VLForConditionalGenerationBase<Qwen3_5_VisionTransformer,
                                        Qwen4ForCausalLM>;
TORCH_MODULE(Qwen4ForConditionalGeneration);

#define LOAD_QWEN4_VLM_ARG(name, default_value)           \
  LOAD_ARG_OR(name, "text_config." #name, default_value); \
  LOAD_ARG_OR(name, #name, args->name())

REGISTER_CAUSAL_VLM_MODEL(qwen4_moe, Qwen4ForConditionalGeneration);
REGISTER_MPOSITION_GENERATOR(qwen4_moe, Qwen3VLMPositionGenerator);
REGISTER_MULTIMODAL_PROCESSOR(qwen4_moe, Qwen35MultimodalProcessor);
REGISTER_MODEL_ARGS(qwen4_moe, [&] {
  LOAD_ARG_OR(model_type, "model_type", "qwen4_moe");
  LOAD_ARG_OR(dtype, "text_config.dtype", "bfloat16");
  LOAD_ARG_OR(vocab_size, "text_config.vocab_size", 248320);
  LOAD_ARG_OR(hidden_size, "text_config.hidden_size", 2048);
  LOAD_ARG_OR(hidden_act, "text_config.hidden_act", "silu");
  LOAD_ARG_OR(intermediate_size, "text_config.intermediate_size", 512);
  LOAD_ARG_OR(n_layers, "text_config.num_hidden_layers", 40);
  LOAD_ARG_OR(n_heads, "text_config.num_attention_heads", 16);
  LOAD_ARG(n_kv_heads, "text_config.num_key_value_heads");
  LOAD_ARG_OR(
      max_position_embeddings, "text_config.max_position_embeddings", 262144);
  LOAD_ARG_OR(rms_norm_eps, "text_config.rms_norm_eps", 1e-6);
  LOAD_ARG_OR(bos_token_id, "text_config.bos_token_id", 151643);
  LOAD_ARG_OR(eos_token_id, "text_config.eos_token_id", 248044);
  LOAD_ARG_OR(
      rope_theta, "text_config.rope_parameters.rope_theta", 10000000.0f);
  LOAD_ARG_OR(head_dim, "text_config.head_dim", 256);
  LOAD_ARG_OR(tie_word_embeddings, "tie_word_embeddings", false);
  LOAD_ARG(layer_types, "text_config.layer_types");
  LOAD_ARG_OR(
      linear_conv_kernel_dim, "text_config.linear_conv_kernel_dim", 4);
  LOAD_ARG_OR(linear_key_head_dim, "text_config.linear_key_head_dim", 128);
  LOAD_ARG_OR(
      linear_value_head_dim, "text_config.linear_value_head_dim", 128);
  LOAD_ARG_OR(linear_num_key_heads, "text_config.linear_num_key_heads", 16);
  LOAD_ARG_OR(linear_num_value_heads,
              "text_config.linear_num_value_heads",
              static_cast<int32_t>(args->n_heads() * 2));
  LOAD_ARG_OR(
      full_attention_interval, "text_config.full_attention_interval", 4);
  LOAD_ARG_OR(attn_output_gate, "text_config.attn_output_gate", true);
  LOAD_ARG_OR(
      num_nextn_predict_layers, "text_config.mtp_num_hidden_layers", 0);
  LOAD_ARG_OR(num_nextn_predict_layers,
              "text_config.num_nextn_predict_layers",
              args->num_nextn_predict_layers());
  LOAD_ARG_OR(attention_bias, "text_config.attention_bias", false);
  LOAD_ARG_OR(attention_dropout, "text_config.attention_dropout", 0.0f);
  LOAD_ARG_OR(initializer_range, "text_config.initializer_range", 0.02f);
  LOAD_ARG_OR(
      mlp_only_layers, "text_config.mlp_only_layers", std::vector<int32_t>());
  LOAD_ARG_OR(rope_scaling_mrope_section,
              "text_config.rope_parameters.mrope_section",
              std::vector<int64_t>({11, 11, 10}));
  LOAD_ARG_OR(rope_scaling_mrope_interleaved,
              "text_config.rope_parameters.mrope_interleaved",
              true);
  LOAD_ARG_OR(rope_scaling_rope_type,
              "text_config.rope_parameters.rope_type",
              "default");
  if (args->rope_scaling_rope_type() == "default") {
    args->rope_scaling_rope_type() = "mrope";
  }
  LOAD_ARG_OR(partial_rotary_factor,
              "text_config.rope_parameters.partial_rotary_factor",
              0.25f);
  LOAD_ARG_OR(mamba_ssm_dtype, "text_config.mamba_ssm_dtype", "float32");

  // Vision config
  LOAD_ARG_OR(image_token_id, "image_token_id", 248056);
  LOAD_ARG_OR(video_token_id, "video_token_id", 248057);
  LOAD_ARG_OR(vision_start_token_id, "vision_start_token_id", 248053);
  LOAD_ARG_OR(vision_end_token_id, "vision_end_token_id", 248054);
  LOAD_ARG_OR(mm_deepstack_visual_indexes,
              "vision_config.deepstack_visual_indexes",
              std::vector<int64_t>());
  LOAD_ARG_OR(mm_num_hidden_layers, "vision_config.depth", 27);
  LOAD_ARG_OR(mm_hidden_act, "vision_config.hidden_act", "gelu_pytorch_tanh");
  LOAD_ARG_OR(mm_hidden_size, "vision_config.hidden_size", 1152);
  LOAD_ARG_OR(mm_num_channels, "vision_config.in_channels", 3);
  LOAD_ARG_OR(mm_initializer_range, "vision_config.initializer_range", 0.02f);
  LOAD_ARG_OR(mm_intermediate_size, "vision_config.intermediate_size", 4304);
  LOAD_ARG_OR(mm_num_attention_heads, "vision_config.num_heads", 16);
  LOAD_ARG_OR(mm_num_position_embeddings,
              "vision_config.num_position_embeddings",
              2304);
  LOAD_ARG_OR(mm_projection_dim,
              "vision_config.out_hidden_size",
              args->hidden_size());
  LOAD_ARG_OR(mm_patch_size, "vision_config.patch_size", 16);
  LOAD_ARG_OR(mm_spatial_merge_size, "vision_config.spatial_merge_size", 2);
  LOAD_ARG_OR(mm_temporal_patch_size, "vision_config.temporal_patch_size", 2);
  LOAD_ARG_OR_FUNC(mm_head_dim, "vision_config.head_dim", [&] {
    return args->mm_hidden_size() / args->mm_num_attention_heads();
  });

  // MoE + Qwen4 specific args
  LOAD_ARG_OR(decoder_sparse_step, "text_config.decoder_sparse_step", 1);
  LOAD_ARG_OR(moe_intermediate_size, "text_config.moe_intermediate_size", 512);
  LOAD_ARG_OR(num_experts, "text_config.num_experts", 256);
  LOAD_ARG_OR(n_routed_experts, "text_config.num_experts", args->num_experts());
  LOAD_ARG_OR(num_experts_per_tok, "text_config.num_experts_per_tok", 8);
  LOAD_ARG_OR(shared_expert_intermediate_size,
              "text_config.shared_expert_intermediate_size",
              512);
  SET_ARG(n_shared_experts,
          args->shared_expert_intermediate_size() > 0 ? 1 : 0);
  SET_ARG(norm_topk_prob, true);
  SET_ARG(scoring_func, "softmax");
  SET_ARG(topk_method, "");
  SET_ARG(n_group, -1);
  SET_ARG(topk_group, 0);
  SET_ARG(routed_scaling_factor, 1.0f);
  LOAD_ARG_OR(mtp_rope_theta, "text_config.mtp.rope_theta", args->rope_theta());
  LOAD_ARG_OR(mtp_rope_theta, "mtp.rope_theta", args->mtp_rope_theta());
  LOAD_QWEN4_VLM_ARG(hc_count, 4);
  LOAD_QWEN4_VLM_ARG(hc_lowrank, 256);
  LOAD_QWEN4_VLM_ARG(indexer_budget, 2048);
  LOAD_QWEN4_VLM_ARG(indexer_compress_ratio, 4);
  LOAD_QWEN4_VLM_ARG(indexer_head_dim, 128);
  LOAD_QWEN4_VLM_ARG(indexer_kv_heads, 1);
  LOAD_QWEN4_VLM_ARG(indexer_n_heads, 4);
  LOAD_QWEN4_VLM_ARG(heads_per_ngram, 8);
  LOAD_QWEN4_VLM_ARG(ngram_size, 3);
  LOAD_QWEN4_VLM_ARG(ngram_vocab_size_base, 10000000);
  LOAD_QWEN4_VLM_ARG(make_ngram_vocab_size_divisible_by, 512);
  LOAD_QWEN4_VLM_ARG(ple_conv_kernel_size, 4);
  LOAD_QWEN4_VLM_ARG(ple_embed_dim, 2048);
  LOAD_QWEN4_VLM_ARG(split_ngram_parts, 128);
  LOAD_QWEN4_VLM_ARG(ngram_seed, 1234);
  LOAD_QWEN4_VLM_ARG(output_gate_type, std::string("silu"));
  LOAD_ARG_OR(ple_layer_ids,
              "text_config.ple_layer_ids",
              std::vector<int32_t>({2}));
  LOAD_ARG_OR(ple_layer_ids, "ple_layer_ids", args->ple_layer_ids());
  SET_ARG(attn_output_gate, true);
  SET_ARG(stop_token_ids,
          std::unordered_set<int32_t>({args->eos_token_id(), 248046}));
});

#undef LOAD_QWEN4_VLM_ARG

}  // namespace xllm
