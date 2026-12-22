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
#include "models/llm/mlu/qwen4_exp.h"
#include "models/vlm/qwen3_5.h"
namespace xllm {
using Qwen4ExpForConditionalGenerationImpl =
    Qwen3VLForConditionalGenerationBase<Qwen3_VisionTransformer,
                                        Qwen4ExpForCausalLM>;
TORCH_MODULE(Qwen4ExpForConditionalGeneration);
REGISTER_CAUSAL_VLM_MODEL_WITH_VARNAME(qwen4_exp_vlm,
                                       qwen4_exp,
                                       Qwen4ExpForConditionalGeneration);
// Match the default backend set by the Qwen4Exp VLM factory above.
REGISTER_MODEL_BACKEND(qwen4_moe, "vlm");
REGISTER_MPOSITION_GENERATOR(qwen4_exp, Qwen3VLMPositionGenerator);
REGISTER_MULTIMODAL_PROCESSOR(qwen4_exp, Qwen35MultimodalProcessor);
}  // namespace xllm
