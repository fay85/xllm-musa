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

#include <torch/torch.h>

#include <cstdint>
#include <optional>

#include "core/layers/mlu/deepseek_v32/dsa_topk_state.h"
#include "core/layers/mlu/joyai/joyai_attention.h"
#include "core/layers/mlu/joyai/joyai_sparse_moe_block.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_input_params.h"
#include "framework/model_context.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/parallel_state/process_group.h"
#include "framework/state_dict/state_dict.h"
#include "layers/common/attention_metadata.h"
#include "layers/common/rms_norm.h"
#include "layers/mlu/dense_mlp.h"

namespace xllm {
namespace layer {

class JoyaiDecoderLayerImpl final : public torch::nn::Module {
 public:
  JoyaiDecoderLayerImpl(const ModelContext& context, int32_t layer_id);
  ~JoyaiDecoderLayerImpl() override = default;

  void load_state_dict(const StateDict& state_dict);
  void verify_loaded_weights() const;

  torch::Tensor forward(
      torch::Tensor& x,
      std::optional<torch::Tensor>& residual,
      torch::Tensor& positions,
      const AttentionMetadata& attn_metadata,
      KVCache& kv_cache,
      const ModelInputParams& input_params,
      const std::optional<torch::Tensor>& input_ids = std::nullopt);

  torch::Tensor forward_mtp(torch::Tensor& x,
                            std::optional<torch::Tensor>& residual,
                            torch::Tensor& positions,
                            const AttentionMetadata& attn_metadata,
                            KVCache& kv_cache,
                            const ModelInputParams& input_params,
                            const std::optional<torch::Tensor>& input_ids,
                            const std::optional<DsaTopkState>& topk_input,
                            std::optional<DsaTopkState>& topk_output);

 private:
  torch::Tensor forward_impl(torch::Tensor& x,
                             std::optional<torch::Tensor>& residual,
                             torch::Tensor& positions,
                             const AttentionMetadata& attn_metadata,
                             KVCache& kv_cache,
                             const ModelInputParams& input_params,
                             bool allow_residual_threading);
  torch::Tensor reduce_out(torch::Tensor x, ProcessGroup* pg) const;

  ParallelArgs parallel_args_;
  bool is_moe_layer_ = false;

  JoyaiAttention attention_{nullptr};
  MluDenseMLP mlp_{nullptr};
  JoyaiSparseMoEBlock sparse_moe_{nullptr};
  RMSNorm input_norm_{nullptr};
  RMSNorm post_norm_{nullptr};
};

TORCH_MODULE(JoyaiDecoderLayer);

}  // namespace layer
}  // namespace xllm
