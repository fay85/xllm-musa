<<<<<<<< HEAD:xllm/core/runtime/musa/deepseek_v4_prefix_block_copy.h
/* Copyright 2026 The xLLM Authors.
========
/* Copyright 2026 The xLLM Authors. All Rights Reserved.
>>>>>>>> multibatch:xllm/core/framework/multimodal/embedding_output.h

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <torch/torch.h>

<<<<<<<< HEAD:xllm/core/runtime/musa/deepseek_v4_prefix_block_copy.h
#include <vector>

namespace xllm {

class KVCache;
struct BlockTransferInfo;

namespace musa {
========
#include <string>
#include <unordered_map>

namespace xllm {

struct EmbeddingOutput {
  torch::Tensor embedding;
  std::unordered_map<std::string, torch::Tensor> metadata;
};
>>>>>>>> multibatch:xllm/core/framework/multimodal/embedding_output.h

bool apply_deepseek_v4_prefix_block_copies(
    const std::vector<BlockTransferInfo>& transfers,
    std::vector<KVCache>* kv_caches,
    const torch::Device& device);

}  // namespace musa
}  // namespace xllm
