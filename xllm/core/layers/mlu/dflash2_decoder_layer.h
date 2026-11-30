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

#include <torch/torch.h>

#include <optional>

<<<<<<<< HEAD:xllm/core/layers/mlu/dflash2_decoder_layer.h
#include "core/layers/common/dense_mlp.h"
#include "core/layers/common/qwen2_attention.h"
#include "core/layers/common/rms_norm.h"
#include "core/layers/mlu/dflash2_grouped_conv.h"
#include "framework/kv_cache/kv_cache.h"
========
#include "common/dense_mlp.h"
#include "common/qwen2_vision_attention.h"
#include "common/rms_norm.h"
>>>>>>>> multibatch:xllm/core/layers/qwen2_5_vision_layer.h
#include "framework/model/model_args.h"
#include "framework/model_context.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/state_dict/state_dict.h"

namespace xllm::layer::mlu {

<<<<<<<< HEAD:xllm/core/layers/mlu/dflash2_decoder_layer.h
class DFlash2DecoderLayerImpl final : public torch::nn::Module {
 public:
  explicit DFlash2DecoderLayerImpl(const ModelContext& context,
                                   int32_t layer_id = -1);
========
class Qwen2_5_VisionLayerImpl : public torch::nn::Module {
 public:
  Qwen2_5_VisionLayerImpl(const ModelContext& context,
                          bool is_qwen3_style = false);
>>>>>>>> multibatch:xllm/core/layers/qwen2_5_vision_layer.h

  void load_state_dict(const StateDict& state_dict);

  void verify_loaded_weights(const std::string& prefix) const;

  torch::Tensor forward(torch::Tensor& x,
<<<<<<<< HEAD:xllm/core/layers/mlu/dflash2_decoder_layer.h
                        std::optional<torch::Tensor>& residual,
                        torch::Tensor& positions,
                        const AttentionMetadata& attn_metadata,
                        KVCache& kv_cache,
                        const ModelInputParams& input_params);
========
                        torch::Tensor& m_cos_pos,
                        torch::Tensor& m_sin_pos,
                        torch::Tensor& cu_seq_len,
                        std::vector<int32_t>& cu_seq_len_vec,
                        int node_id);
>>>>>>>> multibatch:xllm/core/layers/qwen2_5_vision_layer.h

 protected:
  Qwen2VisionAttention attention_{nullptr};
  DenseMLP mlp_{nullptr};
<<<<<<<< HEAD:xllm/core/layers/mlu/dflash2_decoder_layer.h
  RMSNorm input_norm_{nullptr};
  RMSNorm post_norm_{nullptr};
  DFlash2GroupedConv attention_conv_{nullptr};
  DFlash2GroupedConv mlp_conv_{nullptr};

  ParallelArgs parallel_args_;
};
TORCH_MODULE(DFlash2DecoderLayer);
========
  RMSNorm norm1_{nullptr};
  RMSNorm norm2_{nullptr};
};
TORCH_MODULE(Qwen2_5_VisionLayer);
>>>>>>>> multibatch:xllm/core/layers/qwen2_5_vision_layer.h

}  // namespace xllm::layer::mlu
