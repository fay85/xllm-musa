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

#include <absl/strings/str_replace.h>
#include <glog/logging.h>

#include <filesystem>
#include <regex>
#include <string>

#include "models/vlm/qwen3_5.h"

namespace xllm {

inline bool load_qwen4_moe_args(const JsonReader& json,
                                ModelArgs* args,
                                bool multimodal) {
  const auto base = ModelRegistry::get_model_args_loader(
      multimodal ? "qwen3_5_moe" : "qwen3_5_moe_text");
  if (!base || !base(json, args)) {
    return false;
  }
  args->model_type(multimodal ? "qwen4_moe" : "qwen4_moe_text");
  // The eager index pool stores raw keys and the group-start rotary phases.
  const int32_t index_dim =
      json.value<int32_t>("text_config.indexer_head_dim").value_or(128);
  args->index_n_heads(
      json.value<int32_t>("text_config.indexer_n_heads").value_or(4));
  args->index_topk(
      json.value<int32_t>("text_config.indexer_budget").value_or(0));
  args->index_head_dim(
      index_dim +
      static_cast<int32_t>(args->head_dim() * args->partial_rotary_factor()));
  args->ple_layer_ids(
      json.value<std::vector<int64_t>>("text_config.ple_layer_ids")
          .value_or(std::vector<int64_t>{}));
  args->ngram_size(json.value<int64_t>("text_config.ngram_size").value_or(3));
  args->ple_conv_kernel_size(
      json.value<int64_t>("text_config.ple_conv_kernel_size").value_or(4));
  args->hc_mult(json.value<int32_t>("text_config.hc_count").value_or(4));
  args->requires_eager_execution(false);
  return true;
}

namespace qwen4_moe {

inline bool load_tokenizer_args(const JsonReader& json, TokenizerArgs* args) {
  const auto dir = std::filesystem::path(args->vocab_file()).parent_path();
  if (dir.filename() != "tokenizer-compat") {
    // Prefer a native tokenizer's embedded template over a compatibility
    // template, while keeping standalone templates in the same directory.
    if (std::filesystem::exists(dir / "chat_template.json") ||
        std::filesystem::exists(dir / "chat_template.jinja")) {
      return true;
    }
    if (auto value = json.value<std::string>("chat_template")) {
      args->chat_template() = *value;
      return true;
    }
  }
  // Minja lacks Jinja's sort filter. Resolved Qwen4 tool results have
  // integer positions in call_ids. Walking those positions preserves the
  // stable order of equal keys used by the checkpoint's template.
  absl::StrReplaceAll({{"{%- set order.pending = order.pending | "
                        "sort(attribute='position') -%}",
                        R"({%- set sorted = namespace(items=[]) -%}
{%- for call_id in order.call_ids -%}
  {%- set position = loop.index0 -%}
  {%- for item in order.pending -%}
    {%- if item.position == position -%}
      {%- set sorted.items = sorted.items + [item] -%}
    {%- endif -%}
  {%- endfor -%}
{%- endfor -%}
{%- set order.pending = sorted.items -%})"}},
                      &args->chat_template());
  static const std::regex unsupported_sort(R"(\|\s*sort\b)");
  if (std::regex_search(args->chat_template(), unsupported_sort)) {
    LOG(ERROR) << "Unsupported Jinja sort filter in Qwen4 chat template at "
               << args->vocab_file();
    return false;
  }
  return true;
}

inline void configure_mtp_args(ModelArgs& args, bool /*is_python_model*/) {
  CHECK_EQ(args.num_nextn_predict_layers(), 1);
  args.model_type("qwen4_moe_mtp");
  args.layer_types({"full_attention"});
  args.full_attention_interval(1);
  args.n_layers(1);
  args.linear_num_value_heads(0);
  args.linear_num_key_heads(0);
  args.ple_layer_ids({});
}

inline const bool kAdaptersRegistered = []() {
  for (const char* name : {"qwen4_moe", "qwen4_moe_text"}) {
    ModelRegistry::register_tokenizer_args_loader(name, load_tokenizer_args);
    ModelRegistry::register_mtp_args_adapter(name, configure_mtp_args);
  }
  return true;
}();

}  // namespace qwen4_moe

REGISTER_MODEL_BACKEND(qwen4_moe_text, "llm");
REGISTER_MODEL_ARGS_LOADER(qwen4_moe_text,
                           [](const JsonReader& json, ModelArgs* args) {
                             return load_qwen4_moe_args(
                                 json, args, /*multimodal=*/false);
                           });
REGISTER_MODEL_BACKEND(qwen4_moe, "vlm");
REGISTER_MODEL_ARGS_LOADER(qwen4_moe,
                           [](const JsonReader& json, ModelArgs* args) {
                             return load_qwen4_moe_args(
                                 json, args, /*multimodal=*/true);
                           });
REGISTER_MPOSITION_GENERATOR(qwen4_moe, Qwen3VLMPositionGenerator);
REGISTER_MULTIMODAL_PROCESSOR(qwen4_moe, Qwen35MultimodalProcessor);

}  // namespace xllm
