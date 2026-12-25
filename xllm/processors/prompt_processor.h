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

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/util/hash_util.h"

namespace xllm {

class Tokenizer;

class PromptProcessor {
 public:
  virtual ~PromptProcessor() = default;

  // false rejects the request at construction.
  virtual bool process(std::string& prompt, const MMData& mm_data) = 0;
  virtual bool expand_pretokenized(const std::vector<int32_t>& base_tokens,
                                   const MMData& mm_data,
                                   std::vector<int32_t>& out_tokens,
                                   const Tokenizer* tokenizer = nullptr) {
    (void)base_tokens;
    (void)mm_data;
    (void)out_tokens;
    (void)tokenizer;
    return false;
  }
  virtual bool find_mm_spans(const std::vector<int32_t>& token_ids,
                             MMData& mm_data) = 0;

  // Special token after which the expanded prompt tokenizes independently of
  // what precedes it; empty disables segment reuse.
  virtual std::string_view segment_delimiter() const { return {}; }
};

}  // namespace xllm
