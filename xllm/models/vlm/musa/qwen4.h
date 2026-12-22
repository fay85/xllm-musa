#pragma once

#include "core/framework/config/model_config.h"
#include "models/llm/musa/qwen4.h"
#include "models/vlm/qwen3_5.h"

namespace xllm {

inline bool load_qwen4_args(const JsonReader& json, ModelArgs* args) {
  return load_qwen4_args_impl(
      json, args, ModelConfig::get_instance().backend() == "vlm");
}

REGISTER_MODEL_BACKEND(qwen4_moe, "llm");
REGISTER_MODEL_ARGS_LOADER(qwen4_moe, load_qwen4_args);
REGISTER_MPOSITION_GENERATOR(qwen4_moe, Qwen3VLMPositionGenerator);
REGISTER_MULTIMODAL_PROCESSOR(qwen4_moe, Qwen35MultimodalProcessor);

}  // namespace xllm
