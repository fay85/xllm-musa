<<<<<<<< HEAD:xllm/core/layers/musa/qwen3_next_decoder_layer_impl.h
/* Copyright 2025-2026 The xLLM Authors.
========
/* Copyright 2026 The xLLM Authors. All Rights Reserved.
>>>>>>>> multibatch:xllm/core/layers/npu/loader/eagle3_decoder_loader.h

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

<<<<<<<< HEAD:xllm/core/layers/musa/qwen3_next_decoder_layer_impl.h
#include "layers/musa/qwen3_next_gated_delta_net.h"
#include "layers/musa/qwen3_next_hybrid_decoder_layer_base.h"
========
#include <map>
#include <vector>

#include "core/layers/npu/npu_base_layer.h"
>>>>>>>> multibatch:xllm/core/layers/npu/loader/eagle3_decoder_loader.h

namespace xllm {
namespace layer {

<<<<<<<< HEAD:xllm/core/layers/musa/qwen3_next_decoder_layer_impl.h
class Qwen3NextDecoderLayerImpl : public Qwen3HybridDecoderLayerImplBase {
 public:
  explicit Qwen3NextDecoderLayerImpl(const ModelContext& context,
                                     int32_t layer_id);

 protected:
  Qwen3NextDecoderLayerImpl(
      const ModelContext& context,
      int32_t layer_id,
      std::shared_ptr<Qwen3GatedDeltaNetBaseImpl> linear_attention_module);
};
TORCH_MODULE(Qwen3NextDecoderLayer);
========
class Eagle3DecoderLoader : public BaseLoader {
 public:
  Eagle3DecoderLoader(uint64_t weight_count,
                      const ModelContext& context,
                      LoadMode mode = LoadMode::kEager);

  void load_state_dict(const StateDict& state_dict) override;
  void verify_loaded_weights() const override;

 protected:
  void merge_host_at_weights() override;
  TransposeType check_transpose(at::Tensor& tensor);
  int device_id_;
};
>>>>>>>> multibatch:xllm/core/layers/npu/loader/eagle3_decoder_loader.h

}  // namespace layer
}  // namespace xllm
