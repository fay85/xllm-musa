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

  // Optional fast path: expand media placeholders directly into token IDs
  // without round-tripping thousands of repeated special token strings through
  // the tokenizer. Returns: 1 = handled OK, 0 = not handled (use legacy
  // process+tokenize), -1 = invalid prompt/media (reject request).
  virtual int32_t process_and_tokenize(std::string& prompt,
                                       const MMData& mm_data,
                                       const Tokenizer* tokenizer,
                                       std::vector<int32_t>& token_ids) {
    (void)prompt;
    (void)mm_data;
    (void)tokenizer;
    (void)token_ids;
    return 0;
  }

  // Optional segment-cache warmup called concurrently with media decoding.
  virtual void prewarm_prompt_segments(const std::string& prompt,
                                       const Tokenizer* tokenizer) const {
    (void)prompt;
    (void)tokenizer;
  }

  virtual bool validate_text_tokens(
      const std::vector<int32_t>& /*token_ids*/) const {
    return true;
  }

  // Optional token-level fixup, run after tokenization and before
  // find_mm_spans. Used by models whose placeholder blocks need
  // position-dependent padding (e.g. DeepSeek-V4.1 compressor alignment).
  virtual bool adjust_token_layout(std::vector<int32_t>& token_ids,
                                   const MMData& mm_data) {
    (void)token_ids;
    (void)mm_data;
    return true;
  }

  virtual bool find_mm_spans(const std::vector<int32_t>& token_ids,
                             MMData& mm_data) = 0;
};

}  // namespace xllm
