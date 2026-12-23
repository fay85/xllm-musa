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

#include <torch/types.h>

#include <cstdint>

namespace xllm {

struct SampleOutput;

// The checkpoint's d2t entry is an offset from the draft token id.
// An absent d2t table means the draft uses target token ids directly.
class DraftVocabMapping final {
 public:
  DraftVocabMapping() = default;
  DraftVocabMapping(const torch::Tensor& draft_token_id_offsets,
                    int64_t draft_vocab_size,
                    int64_t target_vocab_size,
                    const torch::Device& device);

  bool has_mapping() const { return draft_to_target_ids_.defined(); }
  void remap(SampleOutput& output) const;

 private:
  torch::Tensor draft_to_target_ids_;
  int64_t target_vocab_size_ = 0;
};

}  // namespace xllm
