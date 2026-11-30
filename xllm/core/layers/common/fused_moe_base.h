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

<<<<<<<< HEAD:xllm/core/layers/common/fused_moe_base.h
#include <string>
========
#include "qwen2_5_vision_layer.h"
>>>>>>>> multibatch:xllm/core/layers/qwen2_vision_layer.h

namespace xllm {
namespace layer {

<<<<<<<< HEAD:xllm/core/layers/common/fused_moe_base.h
struct FusedMoEArgs {
  bool is_gated = true;
  bool enable_result_reduction = true;
  bool skip_gate_load = false;
  bool use_hash = false;
  std::string module_prefix;
};
========
class Qwen2_VisionLayerImpl : public Qwen2_5_VisionLayerImpl {
 public:
  Qwen2_VisionLayerImpl(const ModelContext& context);
  void load_state_dict(const StateDict& state_dict);
};
TORCH_MODULE(Qwen2_VisionLayer);
>>>>>>>> multibatch:xllm/core/layers/qwen2_vision_layer.h

}  // namespace layer
}  // namespace xllm