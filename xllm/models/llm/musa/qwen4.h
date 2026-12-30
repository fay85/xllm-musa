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

#pragma once

#include "models/llm/qwen3_5.h"

namespace xllm {

inline bool load_qwen4_args_impl(JsonReader json,
                                 ModelArgs* args,
                                 bool vision) {
  if (!vision && !json.contains("text_config")) {
    json.mutable_data()["text_config"] = json.data();
  }
  auto loader = ModelRegistry::get_model_args_loader(
      vision ? "qwen3_5_moe" : "qwen3_5_moe_text");
  if (!loader || !loader(json, args)) {
    return false;
  }
  SET_ARG(model_type, vision ? "qwen4_moe" : "qwen4_moe_text");
  LOAD_ARG_OR(hc_mult, "text_config.hc_count", 4);
  // QSA stores one uncompressed index key per token in the native index cache.
  LOAD_ARG_OR(index_head_dim, "text_config.indexer_head_dim", 128);
  LOAD_ARG_OR(index_n_heads, "text_config.indexer_n_heads", 4);
  LOAD_ARG_OR(
      ple_layer_ids, "text_config.ple_layer_ids", std::vector<int64_t>{2});
  LOAD_ARG_OR(ngram_size, "text_config.ngram_size", 3);
  LOAD_ARG_OR(heads_per_ngram, "text_config.heads_per_ngram", 8);
  LOAD_ARG_OR(split_ngram_parts, "text_config.split_ngram_parts", 128);
  LOAD_ARG_OR(ple_conv_kernel_size, "text_config.ple_conv_kernel_size", 4);
  LOAD_ARG_OR(linear_output_gate, "text_config.output_gate_type", "sigmoid");
  return true;
}

inline bool load_qwen4_text_args(const JsonReader& json, ModelArgs* args) {
  return load_qwen4_args_impl(json, args, false);
}

REGISTER_MODEL_BACKEND(qwen4_moe_text, "llm");
REGISTER_MODEL_ARGS_LOADER(qwen4_moe_text, load_qwen4_text_args);
REGISTER_MODEL_BACKEND(qwen4_moe_mtp, "llm");

inline void configure_qwen4_mtp_args(ModelArgs& args, bool is_python_model) {
  CHECK(is_python_model);
  CHECK_EQ(args.num_nextn_predict_layers(), 1);
  args.model_type("qwen4_moe_mtp");
  args.n_layers(1);
  args.layer_types({"full_attention"});
  args.full_attention_interval(1);
  args.ple_layer_ids({});
}

inline const bool kQwen4DcpPolicyRegistered = [] {
  for (const char* name : {"qwen4_moe", "qwen4_moe_text", "qwen4_moe_mtp"}) {
    ModelRegistry::register_dcp_kv_head_replication(name);
  }
  return true;
}();

inline const bool kQwen4MtpAdapterRegistered = [] {
  for (const char* name : {"qwen4_moe", "qwen4_moe_text"}) {
    ModelRegistry::register_mtp_args_adapter(name, &configure_qwen4_mtp_args);
  }
  return true;
}();

}  // namespace xllm
