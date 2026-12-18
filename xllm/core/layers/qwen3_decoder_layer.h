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

#include "core/layers/common/qwen3_attention.h"
#include "core/layers/qwen2_decoder_layer.h"

namespace xllm {
namespace layer {

class Qwen3DecoderLayerImpl final : public Qwen2DecoderLayerImpl {
 public:
  explicit Qwen3DecoderLayerImpl(const ModelContext& context,
                                 int32_t layer_id = -1)
      : Qwen2DecoderLayerImpl(context,
                              layer_id,
                              std::make_shared<Qwen3AttentionImpl>(context)) {}
};
TORCH_MODULE(Qwen3DecoderLayer);

}  // namespace layer
}  // namespace xllm
