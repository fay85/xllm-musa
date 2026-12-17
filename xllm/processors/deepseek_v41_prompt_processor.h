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

#include <cstdint>
#include <string>
#include <vector>

#include "core/common/constants.h"
#include "core/framework/model/model_args.h"
#include "processors/prompt_processor.h"

namespace xllm {

class Tokenizer;

// Expands the DeepSeek-V4.1 image placeholder into the sentinel block the model
// expects: every non-pad slot uses the native `<｜deepseek_image｜>` token
// (129264) and the compressor-alignment pads use
// `<|place_holder_mm_span_0436|>` (129265), laid out in the N order of
// `vllm/models/deepseek_v4/common/mm_preprocess.py:build_image_block`. The
// Python model then scatters the ViT+aligner rows at the 129264 positions.
class DeepseekV41PromptProcessor final : public PromptProcessor {
 public:
  explicit DeepseekV41PromptProcessor(const ModelArgs& args);
  DeepseekV41PromptProcessor(const ModelArgs& args, const Tokenizer* tokenizer);

  // Expands one placeholder per `image_grid_thw` entry, in order. A shortfall
  // (fewer placeholders than images) is rejected: the leftover images would
  // have no span and their embeddings would be dropped. A surplus (more
  // placeholders than images, e.g. a literal `<image>` in user text) is NOT
  // rejected -- a benign marker in prose must not fail the whole request -- but
  // stripped from the tail with a WARNING, so the silent correction stays
  // observable.
  bool process(std::string& prompt, const MMData& mm_data) override;
  int process_and_tokenize(std::string& prompt,
                           const MMData& mm_data,
                           const Tokenizer* tokenizer,
                           std::vector<int32_t>& token_ids) override;
  void prewarm_prompt_segments(const std::string& prompt,
                               const Tokenizer* tokenizer) const override;
  // Prepends `COMPRESS_PAD_TO - 1 - start_idx % COMPRESS_PAD_TO` IMAGE_PAD
  // sentinels before every image block so its first token lands at
  // `COMPRESS_PAD_TO - 1 (mod COMPRESS_PAD_TO)` -- the last slot of the
  // compressor's 4-token run boundary (mirrors the online splice in
  // `mm_preprocess.py:_apply_token_matches_with_placeholders`).
  bool adjust_token_layout(std::vector<int32_t>& token_ids,
                           const MMData& mm_data) override;
  bool find_mm_spans(const std::vector<int32_t>& token_ids,
                     MMData& mm_data) override;

 private:
  // Block role sequence for one image; see `deepseek_v41_image_processor.cpp`.
  std::vector<char> image_block_roles(int64_t n_vit_h, int64_t n_vit_w) const;

  // Number of sentinel (non-pad) tokens in one image block, derived from a
  // per-image `image_grid_thw` tensor. -1 when the grid is unusable.
  int32_t block_sentinel_count(const torch::Tensor& grid) const;

  int32_t image_token_id_ = -1;
  int32_t image_pad_id_ = -1;
  int64_t downsample_ratio_ = 3;
  bool use_compress_pad_layout_ = true;

  // Native placeholder (U+FF5C fullwidth bars), emitted tokenizer spelling
  // (e.g. `<｜image2｜>` on 1017 or `<｜deepseek_image｜>` on compress-pad
  // checkpoints), and generic `<image>` alias.
  const std::string image_token_ = kDeepseekV41ImagePlaceholder;
  std::string emit_image_token_ = kDeepseekV41ImagePlaceholder;
  const std::string image_pad_token_ = kDeepseekV41ImagePadPlaceholder;
  const std::string image_alias_ = kDeepseekV41ImageAlias;
};

// Resolves the tokenizer spelling for `image_token_id` that round-trips via
// `token_to_id` back to `image_token_id`. Returns empty string if unresolvable.
std::string resolve_deepseek_v41_image_token(const Tokenizer& tokenizer,
                                             int32_t image_token_id);

// True when the tokenizer binds `kDeepseekV41ImagePadPlaceholder` to
// `image_token_id + 1` (legacy row-pair-interleave + compress-pad layout).
// False on DeepSeek-V4.1-Flash-1017 reading-order checkpoints where `id+1` is
// a regular text/table token and no pad sentinels are inserted.
bool uses_deepseek_v41_compress_pad_layout(const Tokenizer& tokenizer,
                                           int32_t image_token_id);

// Checks that the tokenizer binds `image_token_id` consistently for either the
// compress-pad layout or the 1017 reading-order layout. Returns true when
// `image_token_id` is negative (text-only checkpoint).
bool validate_deepseek_v41_tokenizer_binding(const Tokenizer& tokenizer,
                                             int32_t image_token_id);

}  // namespace xllm
