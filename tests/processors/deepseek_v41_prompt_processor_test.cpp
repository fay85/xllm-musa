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

#include "processors/deepseek_v41_prompt_processor.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "framework/chat_template/deepseek_v41_cpp_template.h"

namespace xllm {
namespace {

constexpr int32_t kImageTokenId = 129264;
constexpr int32_t kImagePadId = 129265;

// The processor injects the shared protocol spellings (see
// core/common/constants.h); reference the same constants so the test cannot
// drift from production.
const std::string kImageToken = kDeepseekV41ImagePlaceholder;
const std::string kImagePadToken = kDeepseekV41ImagePadPlaceholder;

DeepseekV41PromptProcessor make_processor() {
  ModelArgs args;
  args.image_token_id(kImageTokenId);
  return DeepseekV41PromptProcessor(args);
}

MMData make_grid_mm_data(std::initializer_list<std::vector<int64_t>> grids) {
  MMData data;
  for (const auto& grid : grids) {
    const torch::Tensor grid_tensor =
        torch::tensor(grid, torch::dtype(torch::kInt64)).reshape({1, 2});
    data.add(
        MMType::IMAGE,
        MMDataItem(MMType::IMAGE, MMDict{{"image_grid_thw", grid_tensor}}));
  }
  return data;
}

// Extracts the per-image block role mask from a processed prompt: one entry
// per expanded placeholder token, 'S' for the sentinel (129264) and 'P' for
// the compressor-alignment pad (129265).
std::string extract_role_mask(const std::string& prompt) {
  const std::string image_token(kImageToken);
  const std::string image_pad(kImagePadToken);
  std::string mask;
  size_t i = 0;
  while (i < prompt.size()) {
    if (prompt.compare(i, image_token.size(), image_token) == 0) {
      mask.push_back('S');
      i += image_token.size();
    } else if (prompt.compare(i, image_pad.size(), image_pad) == 0) {
      mask.push_back('P');
      i += image_pad.size();
    } else {
      ++i;
    }
  }
  return mask;
}

std::vector<int32_t> block_tokens(const std::string& mask) {
  std::vector<int32_t> tokens;
  tokens.reserve(mask.size());
  for (const char role : mask) {
    tokens.push_back(role == 'P' ? kImagePadId : kImageTokenId);
  }
  return tokens;
}

// Golden sentinel/pad masks from the Python vision-block layout.
struct LayoutCase {
  int64_t n_vit_h;
  int64_t n_vit_w;
  const char* mask;  // 'S' sentinel, 'P' compressor-alignment pad
};

const LayoutCase kLayoutCases[] = {
    {/* n_vit=(6, 6) n_llm=(2, 2) */ 6, 6, "SSSSSSSPPS"},
    {/* n_vit=(9, 9) n_llm=(3, 3) */ 9, 9, "SSSSSSSSSSPSPSPSPS"},
    {/* n_vit=(3, 3) n_llm=(1, 1) */ 3, 3, "SSPSPS"},
    {/* n_vit=(6, 15) n_llm=(2, 5) */ 6, 15, "SSSSSSSSSSSSSS"},
    {/* n_vit=(7, 8) n_llm=(3, 3) */ 7, 8, "SSSSSSSSSSPSPSPSPS"},
    {/* n_vit=(12, 9) n_llm=(4, 3) */ 12, 9, "SSSSSSSSSSSSSSSSSS"},
    {/* n_vit=(9, 3) n_llm=(3, 1) */ 9, 3, "SSSSSSPSPS"},
    {/* n_vit=(5, 5) n_llm=(2, 2) */ 5, 5, "SSSSSSSPPS"},
};

class DeepseekV41LayoutTest : public ::testing::TestWithParam<LayoutCase> {};

TEST_P(DeepseekV41LayoutTest, ProcessMatchesPythonGoldenMask) {
  const LayoutCase& test_case = GetParam();
  auto processor = make_processor();
  MMData mm_data = make_grid_mm_data({{test_case.n_vit_h, test_case.n_vit_w}});
  std::string prompt = "look at <image> please";
  ASSERT_TRUE(processor.process(prompt, mm_data));
  const std::string mask = extract_role_mask(prompt);
  EXPECT_EQ(mask, test_case.mask);
  // The surrounding text survives the expansion.
  EXPECT_NE(prompt.find("look at "), std::string::npos);
  EXPECT_NE(prompt.find(" please"), std::string::npos);
}

INSTANTIATE_TEST_SUITE_P(DeepseekV41LayoutCases,
                         DeepseekV41LayoutTest,
                         ::testing::ValuesIn(kLayoutCases));

TEST(DeepseekV41PromptProcessorTest,
     ProcessRejectsFewerPlaceholdersThanImages) {
  auto processor = make_processor();
  MMData mm_data = make_grid_mm_data({{6, 6}, {3, 3}});
  std::string prompt = std::string("only one ") + kImageToken + " here";
  EXPECT_FALSE(processor.process(prompt, mm_data));
}

TEST(DeepseekV41PromptProcessorTest, RestoresEscapedImageLiteral) {
  auto processor = make_processor();
  MMData mm_data = make_grid_mm_data({{6, 6}});
  std::string prompt = std::string("literal ") +
                       kDeepseekV41ImageLiteralSentinel + " and <image>";
  ASSERT_TRUE(processor.process(prompt, mm_data));
  EXPECT_EQ(extract_role_mask(prompt), std::string(kLayoutCases[0].mask));
  EXPECT_NE(prompt.find("literal <image> and "), std::string::npos);
  EXPECT_EQ(prompt.find(kDeepseekV41ImageLiteralSentinel), std::string::npos);
}

TEST(DeepseekV41PromptProcessorTest, RestoresEscapedImageLiteralWithoutImages) {
  auto processor = make_processor();
  MMData mm_data;
  std::string prompt =
      std::string("literal ") + kDeepseekV41ImageLiteralSentinel;
  ASSERT_TRUE(processor.process(prompt, mm_data));
  EXPECT_EQ(prompt, "literal <image>");
}

// A prompt with more placeholders than images (e.g. a caller marker plus a
// template-injected one) must not leave a stray native placeholder: the surplus
// tokenizes to the image sentinel id with no embed row and would crash
// `get_input_embeddings`. The first placeholder is expanded and the rest are
// stripped.
TEST(DeepseekV41PromptProcessorTest, ProcessStripsSurplusPlaceholders) {
  auto processor = make_processor();
  MMData mm_data = make_grid_mm_data({{6, 6}});
  std::string prompt = std::string("x <image> y ") + kImageToken + " z";
  ASSERT_TRUE(processor.process(prompt, mm_data));
  // Exactly one image block; the leftover native placeholder is gone.
  EXPECT_EQ(extract_role_mask(prompt), std::string(kLayoutCases[0].mask));
  EXPECT_NE(prompt.find("x "), std::string::npos);
  EXPECT_NE(prompt.find(" z"), std::string::npos);
}

TEST(DeepseekV41PromptProcessorTest, ProcessExpandsNativeTokenAndMultiple) {
  auto processor = make_processor();
  MMData mm_data = make_grid_mm_data({{6, 6}, {3, 3}});
  std::string prompt = std::string("a ") + kImageToken + " b <image> c";
  ASSERT_TRUE(processor.process(prompt, mm_data));
  const std::string mask = extract_role_mask(prompt);
  // First image (6, 6) then second image (3, 3); the fixed text is intact.
  const std::string mask_6x6 = kLayoutCases[0].mask;
  const std::string mask_3x3 = kLayoutCases[2].mask;
  EXPECT_EQ(mask, mask_6x6 + mask_3x3);
  EXPECT_NE(prompt.find("a "), std::string::npos);
  EXPECT_NE(prompt.find(" b "), std::string::npos);
  EXPECT_NE(prompt.find(" c"), std::string::npos);
}

TEST(DeepseekV41PromptProcessorTest, AdjustTokenLayoutInsertsCompressPads) {
  auto processor = make_processor();
  // grid (6, 6): block mask "SSSSSSSPPS" (10 tokens, 8 sentinels).
  MMData mm_data = make_grid_mm_data({{6, 6}});
  const std::vector<int32_t> block = block_tokens("SSSSSSSPPS");
  std::vector<int32_t> token_ids = {1, 2, 3, 4, 5};
  token_ids.insert(token_ids.end(), block.begin(), block.end());
  token_ids.push_back(6);

  const size_t original_start = 5;  // block begins after 5 text tokens
  const int32_t expected_pads =
      4 - 1 - static_cast<int32_t>(original_start % 4);  // = 2
  ASSERT_TRUE(processor.adjust_token_layout(token_ids, mm_data));

  ASSERT_EQ(token_ids.size(), block.size() + 6 + expected_pads);
  // Text tokens are untouched.
  for (size_t k = 0; k < original_start; ++k) {
    EXPECT_EQ(token_ids[k], static_cast<int32_t>(k + 1));
  }
  EXPECT_EQ(token_ids.back(), 6);
  // Inserted compressor pads sit right before the block.
  for (int32_t k = 0; k < expected_pads; ++k) {
    EXPECT_EQ(token_ids[original_start + k], kImagePadId);
  }
  // The block itself is preserved verbatim and its first sentinel lands on
  // the reference alignment ((start % 4) == COMPRESS_PAD_TO - 1).
  const size_t block_start = original_start + expected_pads;
  EXPECT_EQ(block_start % 4, 3u);
  for (size_t k = 0; k < block.size(); ++k) {
    EXPECT_EQ(token_ids[block_start + k], block[k]);
  }
}

TEST(DeepseekV41PromptProcessorTest, AdjustTokenLayoutAlignsAdjacentBlocks) {
  auto processor = make_processor();
  // Two images with no text between them: the sentinel run is contiguous and
  // must be segmented per image so each block is aligned independently.
  MMData mm_data = make_grid_mm_data({{6, 6}, {3, 3}});
  const std::vector<int32_t> block1 = block_tokens("SSSSSSSPPS");
  const std::vector<int32_t> block2 = block_tokens("SSPSPS");
  std::vector<int32_t> token_ids = {9, 8};
  token_ids.insert(token_ids.end(), block1.begin(), block1.end());
  token_ids.insert(token_ids.end(), block2.begin(), block2.end());
  token_ids.insert(token_ids.end(), {7, 6, 5});

  ASSERT_TRUE(processor.adjust_token_layout(token_ids, mm_data));

  // block1 starts at 2 -> 1 pad; block2 then starts at 2 + 1 + 10 = 13 -> 2
  // pads. Both first sentinels end up at % 4 == 3.
  const size_t text_prefix = 2;
  const int32_t pads1 = 4 - 1 - static_cast<int32_t>(text_prefix % 4);
  const size_t block1_start = text_prefix + pads1;
  const size_t block2_orig_start = block1_start + block1.size();
  const int32_t pads2 = 4 - 1 - static_cast<int32_t>(block2_orig_start % 4);
  const size_t block2_start = block2_orig_start + pads2;

  ASSERT_EQ(token_ids.size(),
            text_prefix + pads1 + block1.size() + pads2 + block2.size() + 3);
  EXPECT_EQ(block1_start % 4, 3u);
  EXPECT_EQ(block2_start % 4, 3u);
  for (size_t k = 0; k < block1.size(); ++k) {
    EXPECT_EQ(token_ids[block1_start + k], block1[k]);
  }
  for (size_t k = 0; k < block2.size(); ++k) {
    EXPECT_EQ(token_ids[block2_start + k], block2[k]);
  }
  EXPECT_EQ(token_ids[0], 9);
  EXPECT_EQ(token_ids[1], 8);
  EXPECT_EQ(token_ids[token_ids.size() - 3], 7);
  EXPECT_EQ(token_ids[token_ids.size() - 2], 6);
  EXPECT_EQ(token_ids[token_ids.size() - 1], 5);
}

TEST(DeepseekV41PromptProcessorTest, FindMMSpansSegmentsAdjacentBlocks) {
  auto processor = make_processor();
  MMData mm_data = make_grid_mm_data({{6, 6}, {3, 3}});
  const std::vector<int32_t> block1 = block_tokens("SSSSSSSPPS");
  const std::vector<int32_t> block2 = block_tokens("SSPSPS");
  std::vector<int32_t> token_ids = {9, 8};
  token_ids.insert(token_ids.end(), block1.begin(), block1.end());
  token_ids.insert(token_ids.end(), block2.begin(), block2.end());
  token_ids.insert(token_ids.end(), {7, 6, 5});
  ASSERT_TRUE(processor.adjust_token_layout(token_ids, mm_data));
  ASSERT_TRUE(processor.find_mm_spans(token_ids, mm_data));

  const auto& items = mm_data.items<MMItemVec>();
  ASSERT_EQ(items.size(), 2u);

  // Item 0: span covers the compressor pads + block 1; only the sentinel
  // positions are masked in.
  const auto& state0 = items[0].state();
  const int32_t start0 = state0.token_pos().offset;
  const int32_t length0 = state0.token_pos().length;
  EXPECT_EQ(start0, 2);  // first compressor pad inserted before block 1
  EXPECT_EQ(length0, 1 + 10);
  EXPECT_EQ(state0.mm_token_num(), 8);
  ASSERT_TRUE(state0.mm_token_mask().defined());
  ASSERT_EQ(state0.mm_token_mask().numel(), length0);
  for (int32_t k = 0; k < length0; ++k) {
    EXPECT_EQ(state0.mm_token_mask()[k].item<bool>(),
              token_ids[start0 + k] == kImageTokenId)
        << "mask mismatch at " << k;
  }

  // Item 1: independently segmented second block.
  const auto& state1 = items[1].state();
  const int32_t start1 = state1.token_pos().offset;
  const int32_t length1 = state1.token_pos().length;
  EXPECT_EQ(start1, 2 + 1 + 10);  // first compressor pad of block 2
  EXPECT_EQ(length1, 2 + 6);
  EXPECT_EQ(state1.mm_token_num(), 4);
  ASSERT_TRUE(state1.mm_token_mask().defined());
  ASSERT_EQ(state1.mm_token_mask().numel(), length1);
  for (int32_t k = 0; k < length1; ++k) {
    EXPECT_EQ(state1.mm_token_mask()[k].item<bool>(),
              token_ids[start1 + k] == kImageTokenId)
        << "mask mismatch at " << k;
  }
}

TEST(DeepseekV41PromptProcessorTest, FindMMSpansRejectsUnassignedItems) {
  auto processor = make_processor();
  // Two items declared, but the token sequence only carries one block: the
  // second image would have no span, so the call must fail.
  MMData mm_data = make_grid_mm_data({{6, 6}, {3, 3}});
  const std::vector<int32_t> block = block_tokens("SSSSSSSPPS");
  std::vector<int32_t> token_ids = {1, 2};
  token_ids.insert(token_ids.end(), block.begin(), block.end());
  token_ids.push_back(3);
  EXPECT_FALSE(processor.find_mm_spans(token_ids, mm_data));
}

TEST(DeepseekV41PromptProcessorTest, FindMMSpansSkipsNonImageItems) {
  auto processor = make_processor();
  // A non-image item before the image must not consume the image's sentinel
  // block: the image still gets its own span and the call succeeds.
  MMData mm_data;
  mm_data.add(MMType::VIDEO, MMDataItem(MMType::VIDEO));
  const torch::Tensor grid_tensor =
      torch::tensor({6, 6}, torch::dtype(torch::kInt64)).reshape({1, 2});
  mm_data.add(
      MMType::IMAGE,
      MMDataItem(MMType::IMAGE, MMDict{{"image_grid_thw", grid_tensor}}));
  const std::vector<int32_t> block = block_tokens("SSSSSSSPPS");
  std::vector<int32_t> token_ids = {1, 2};
  token_ids.insert(token_ids.end(), block.begin(), block.end());
  token_ids.push_back(3);

  ASSERT_TRUE(processor.find_mm_spans(token_ids, mm_data));

  const auto& items = mm_data.items<MMItemVec>();
  ASSERT_EQ(items.size(), 2u);
  EXPECT_EQ(items[0].type(), MMType::VIDEO);
  // The image (item 1) owns the block, not the skipped video item.
  const auto& state = items[1].state();
  EXPECT_EQ(state.token_pos().offset, 2);
  EXPECT_EQ(state.token_pos().length, 10);
  EXPECT_EQ(state.mm_token_num(), 8);
}

TEST(DeepseekV41PromptProcessorTest, ProcessReadsTrailingGridColumns) {
  auto processor = make_processor();
  // A THW-style 3-column grid [t, n_vit_h, n_vit_w]: only the trailing two
  // columns drive the block layout, matching block_sentinel_count/Python.
  MMData mm_data;
  const torch::Tensor thw =
      torch::tensor({1, 6, 6}, torch::dtype(torch::kInt64)).reshape({1, 3});
  mm_data.add(MMType::IMAGE,
              MMDataItem(MMType::IMAGE, MMDict{{"image_grid_thw", thw}}));
  std::string prompt = "look <image>";
  ASSERT_TRUE(processor.process(prompt, mm_data));
  EXPECT_EQ(extract_role_mask(prompt), std::string(kLayoutCases[0].mask));
}

class StubTokenizer final : public Tokenizer {
 public:
  StubTokenizer(int32_t image_id,
                std::optional<int32_t> pad_id,
                std::string_view image_token = kImageToken,
                bool emit_bos = false,
                int32_t text_id = 1,
                bool emit_eos = false)
      : image_id_(image_id),
        pad_id_(pad_id),
        image_token_(image_token),
        emit_bos_(emit_bos),
        text_id_(text_id),
        emit_eos_(emit_eos) {}

  std::optional<int32_t> token_to_id(
      const std::string_view& token) const override {
    if (token == image_token_) {
      return image_id_;
    }
    if (token == kImagePadToken && pad_id_.has_value()) {
      return pad_id_.value();
    }
    return std::nullopt;
  }

  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens = true) const override {
    ++encode_calls_;
    ids->clear();
    ids->reserve(text.size() + 1);
    if (emit_bos_ && add_special_tokens) {
      ids->emplace_back(2);
    }
    size_t from = 0;
    while (from < text.size()) {
      const size_t image_marker = text.find(image_token_, from);
      const size_t pad_marker = pad_id_.has_value()
                                    ? text.find(kImagePadToken, from)
                                    : std::string::npos;
      const size_t marker = std::min(image_marker, pad_marker);
      const size_t end = marker == std::string::npos ? text.size() : marker;
      for (size_t index = from; index < end; ++index) {
        ids->emplace_back(text_id_);
      }
      if (marker == std::string::npos) {
        break;
      }
      const bool is_pad = pad_marker < image_marker;
      ids->emplace_back(is_pad ? *pad_id_ : image_id_);
      from = marker + (is_pad ? kImagePadToken.size() : image_token_.size());
    }
    if (emit_eos_ && add_special_tokens) {
      ids->emplace_back(4);
    }
    return true;
  }

  std::string id_to_token(int32_t id) const override {
    return id == image_id_ ? std::string(image_token_) : "";
  }

  int32_t encode_calls() const { return encode_calls_.load(); }

 private:
  int32_t image_id_;
  std::optional<int32_t> pad_id_;
  std::string_view image_token_;
  bool emit_bos_;
  int32_t text_id_;
  bool emit_eos_;
  mutable std::atomic<int32_t> encode_calls_{0};
};

TEST(DeepseekV41PromptProcessorTest, FastTokenizationMatchesExpandedPrompt) {
  ModelArgs args;
  args.image_token_id(kImageTokenId);
  const StubTokenizer compress(
      kImageTokenId, kImagePadId, kImageToken, /*emit_bos=*/true);
  const StubTokenizer other_compress(kImageTokenId,
                                     kImagePadId,
                                     kImageToken,
                                     /*emit_bos=*/true,
                                     /*text_id=*/3);
  DeepseekV41PromptProcessor processor(args, &compress);
  auto check = [](DeepseekV41PromptProcessor& proc,
                  const Tokenizer& tokenizer) {
    MMData mm_data = make_grid_mm_data({{6, 6}, {3, 3}});
    std::string prompt = std::string("<image>middle<image>tail<image>") +
                         kDeepseekV41ImageLiteralSentinel;
    std::string reference = prompt;
    proc.prewarm_prompt_segments(prompt, &tokenizer);
    std::vector<int32_t> actual;
    ASSERT_EQ(proc.process_and_tokenize(prompt, mm_data, &tokenizer, actual),
              1);
    std::vector<int32_t> expected;
    ASSERT_TRUE(proc.process(reference, mm_data));
    ASSERT_TRUE(tokenizer.encode(reference, &expected));
    ASSERT_TRUE(proc.adjust_token_layout(actual, mm_data));
    ASSERT_TRUE(proc.adjust_token_layout(expected, mm_data));
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(prompt, reference);

    std::string short_prompt = "<image>";
    EXPECT_EQ(
        proc.process_and_tokenize(short_prompt, mm_data, &tokenizer, actual),
        -1);

    std::string long_text(2050, 'x');
    long_text += "<｜User｜>hello<｜Assistant｜>world<｜end▁of▁sentence｜>";
    MMData empty;
    proc.prewarm_prompt_segments(long_text, &tokenizer);
    ASSERT_EQ(proc.process_and_tokenize(long_text, empty, &tokenizer, actual),
              1);
    ASSERT_TRUE(tokenizer.encode(long_text, &expected));
    EXPECT_EQ(actual, expected);
  };
  check(processor, compress);
  check(processor, other_compress);
  check(processor, compress);
  {
    std::string single_delim;
    single_delim.reserve(500 * 16);
    for (int32_t i = 0; i < 500; ++i) {
      single_delim.append("<｜User｜>abc");
    }
    MMData empty;
    std::vector<int32_t> actual;
    std::vector<int32_t> expected;
    processor.prewarm_prompt_segments(single_delim, &compress);
    ASSERT_EQ(
        processor.process_and_tokenize(single_delim, empty, &compress, actual),
        1);
    ASSERT_TRUE(compress.encode(single_delim, &expected));
    EXPECT_EQ(actual, expected);
  }
  {
    // Context-sensitive single-token delimiter stub proving all 3 added
    // delimiters split and hit seg_cache_ while matching full tokenization.
    class AtomicDelimTokenizer final : public Tokenizer {
     public:
      bool encode(const std::string_view& text,
                  std::vector<int32_t>* ids,
                  bool /*add_special_tokens*/ = true) const override {
        ++encode_calls_;
        ids->clear();
        static constexpr std::array<std::string_view, 6> kDelims = {
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜tool▁outputs▁end｜>",
            "<｜tool▁calls▁end｜>",
            "</think>",
        };
        size_t pos = 0;
        while (pos < text.size()) {
          bool matched = false;
          for (size_t i = 0; i < kDelims.size(); ++i) {
            if (text.compare(pos, kDelims[i].size(), kDelims[i]) == 0) {
              ids->emplace_back(500 + static_cast<int32_t>(i));
              pos += kDelims[i].size();
              matched = true;
              break;
            }
          }
          if (!matched) {
            // Context-sensitive bigram merge inside plain text.
            if (pos + 1 < text.size() && text[pos] == 'o' &&
                text[pos + 1] == 'k') {
              ids->emplace_back(400);
              pos += 2;
            } else {
              ids->emplace_back(static_cast<unsigned char>(text[pos]));
              ++pos;
            }
          }
        }
        return true;
      }
      std::optional<int32_t> token_to_id(
          const std::string_view& token) const override {
        if (token == kDeepseekV41ImagePlaceholder) {
          return kImageTokenId;
        }
        if (token == kDeepseekV41ImagePadPlaceholder) {
          return kImagePadId;
        }
        return std::nullopt;
      }
      std::string id_to_token(int32_t /*id*/) const override { return ""; }
      int32_t encode_calls() const { return encode_calls_.load(); }

     private:
      mutable std::atomic<int32_t> encode_calls_{0};
    };

    const AtomicDelimTokenizer atomic_tok;
    DeepseekV41PromptProcessor atomic_proc(args, &atomic_tok);
    std::string multi_delim(2100, 'y');
    for (int32_t i = 0; i < 64; ++i) {
      multi_delim.append("</think></think>");
      multi_delim.append("<｜tool▁calls▁end｜><｜tool▁outputs▁end｜>ok ");
    }
    MMData empty;
    std::vector<int32_t> actual;
    std::vector<int32_t> expected;
    atomic_proc.prewarm_prompt_segments(multi_delim, &atomic_tok);
    const int32_t calls_after_prewarm = atomic_tok.encode_calls();
    ASSERT_EQ(atomic_proc.process_and_tokenize(
                  multi_delim, empty, &atomic_tok, actual),
              1);
    // Repeated lookup of the same >2048B prompt must hit seg_cache_.
    const int32_t calls_before_repeat = atomic_tok.encode_calls();
    std::vector<int32_t> repeat_actual;
    ASSERT_EQ(atomic_proc.process_and_tokenize(
                  multi_delim, empty, &atomic_tok, repeat_actual),
              1);
    EXPECT_EQ(atomic_tok.encode_calls(), calls_before_repeat);
    EXPECT_GT(calls_after_prewarm, 0);
    ASSERT_TRUE(atomic_tok.encode(multi_delim, &expected));
    EXPECT_EQ(actual, expected);
    EXPECT_EQ(repeat_actual, expected);

    // Reordering the three newly added delimiter atoms after the cached prefix
    // hits seg_cache_ with zero encode calls iff all 3 delimiters are enabled
    // (masks 000..110 all incur 1-2 misses).
    std::string reordered(2100, 'y');
    reordered.append("<｜tool▁outputs▁end｜>ok ");
    reordered.append("<｜tool▁calls▁end｜>");
    reordered.append("</think>");
    const int32_t calls_before_reordered = atomic_tok.encode_calls();
    std::vector<int32_t> reordered_actual;
    std::vector<int32_t> reordered_expected;
    ASSERT_EQ(atomic_proc.process_and_tokenize(
                  reordered, empty, &atomic_tok, reordered_actual),
              1);
    EXPECT_EQ(atomic_tok.encode_calls() - calls_before_reordered, 0);
    ASSERT_TRUE(atomic_tok.encode(reordered, &reordered_expected));
    EXPECT_EQ(reordered_actual, reordered_expected);

    // A fresh prefix sharing the cached suffix still verifies add_special
    // handling and full-string equivalence.
    std::string shifted = std::string(2100, 'q');
    shifted.append(multi_delim.substr(2100));
    const int32_t calls_before_shifted = atomic_tok.encode_calls();
    std::vector<int32_t> shifted_actual;
    std::vector<int32_t> shifted_expected;
    ASSERT_EQ(atomic_proc.process_and_tokenize(
                  shifted, empty, &atomic_tok, shifted_actual),
              1);
    EXPECT_EQ(atomic_tok.encode_calls() - calls_before_shifted, 1);
    ASSERT_TRUE(atomic_tok.encode(shifted, &shifted_expected));
    EXPECT_EQ(shifted_actual, shifted_expected);
  }
  {
    // Non-atomic tokenizers merging "\n</think>" or "</think></think>" must
    // disable "</think>" via the atomicity probe while keeping other single
    // token delimiters active and matching full encode().
    class MergingThinkTokenizer final : public Tokenizer {
     public:
      explicit MergingThinkTokenizer(std::string_view merged_pattern)
          : merged_pattern_(merged_pattern) {}
      bool encode(const std::string_view& text,
                  std::vector<int32_t>* ids,
                  bool /*add_special_tokens*/ = true) const override {
        ++encode_calls_;
        ids->clear();
        size_t pos = 0;
        while (pos < text.size()) {
          if (text.compare(pos, merged_pattern_.size(), merged_pattern_) == 0) {
            ids->emplace_back(999);
            pos += merged_pattern_.size();
          } else if (text.compare(pos, 8, "</think>") == 0) {
            ids->emplace_back(998);
            pos += 8;
          } else if (text.compare(pos, 12, "<｜User｜>") == 0) {
            ids->emplace_back(997);
            pos += 12;
          } else {
            ids->emplace_back(static_cast<unsigned char>(text[pos]));
            ++pos;
          }
        }
        return true;
      }
      std::optional<int32_t> token_to_id(
          const std::string_view& token) const override {
        if (token == kDeepseekV41ImagePlaceholder) {
          return kImageTokenId;
        }
        if (token == kDeepseekV41ImagePadPlaceholder) {
          return kImagePadId;
        }
        return std::nullopt;
      }
      std::string id_to_token(int32_t /*id*/) const override { return ""; }
      int32_t encode_calls() const { return encode_calls_.load(); }

     private:
      std::string_view merged_pattern_;
      mutable std::atomic<int32_t> encode_calls_{0};
    };
    for (const std::string_view pattern : std::array<std::string_view, 3>{
             "a</think>", "\n</think>", "</think></think>"}) {
      const MergingThinkTokenizer merging_tok(pattern);
      DeepseekV41PromptProcessor merging_proc(args, &merging_tok);
      std::string seg_a("<｜User｜>hi");
      seg_a.append(pattern);
      seg_a.append("b");
      std::string seg_b("<｜User｜>tail<｜Assistant｜>r");
      seg_b.append(std::string(64, 'k'));
      seg_b.append(pattern);
      std::string text(2100, 'z');
      text.append(seg_a);
      text.append(seg_b);
      MMData empty;
      std::vector<int32_t> actual;
      std::vector<int32_t> expected;
      merging_proc.prewarm_prompt_segments(text, &merging_tok);
      ASSERT_EQ(
          merging_proc.process_and_tokenize(text, empty, &merging_tok, actual),
          1);
      ASSERT_TRUE(merging_tok.encode(text, &expected));
      EXPECT_EQ(actual, expected) << "pattern=" << pattern;

      // Reordering <｜User｜> segments must hit seg_cache_ (0 misses),
      // proving <｜User｜> remains active even when </think> is disabled.
      std::string reordered_user(2100, 'z');
      reordered_user.append(seg_b);
      reordered_user.append(seg_a);
      const int32_t calls_before_reordered = merging_tok.encode_calls();
      std::vector<int32_t> reordered_actual;
      std::vector<int32_t> reordered_expected;
      ASSERT_EQ(merging_proc.process_and_tokenize(
                    reordered_user, empty, &merging_tok, reordered_actual),
                1);
      EXPECT_EQ(merging_tok.encode_calls() - calls_before_reordered, 0)
          << "pattern=" << pattern;
      ASSERT_TRUE(merging_tok.encode(reordered_user, &reordered_expected));
      EXPECT_EQ(reordered_actual, reordered_expected) << "pattern=" << pattern;

      // Dropping "<｜Assistant｜>r..." from seg_b must miss once: if the
      // multi-token delimiter <｜Assistant｜> had mistakenly split seg_b,
      // "<｜User｜>tail" would already be cached and incur 0 misses.
      std::string without_assistant(2100, 'z');
      without_assistant.append(seg_a);
      without_assistant.append("<｜User｜>tail");
      const int32_t calls_before_without = merging_tok.encode_calls();
      std::vector<int32_t> without_actual;
      std::vector<int32_t> without_expected;
      ASSERT_EQ(merging_proc.process_and_tokenize(
                    without_assistant, empty, &merging_tok, without_actual),
                1);
      EXPECT_EQ(merging_tok.encode_calls() - calls_before_without, 1)
          << "pattern=" << pattern;
      ASSERT_TRUE(merging_tok.encode(without_assistant, &without_expected));
      EXPECT_EQ(without_actual, without_expected) << "pattern=" << pattern;
    }
  }
  {
    const StubTokenizer cache_tokenizer(kImageTokenId, kImagePadId);
    DeepseekV41PromptProcessor cache_processor(args, &cache_tokenizer);
    std::vector<std::string> segments;
    segments.reserve(70);
    for (int32_t i = 0; i < 70; ++i) {
      std::string segment = std::to_string(i) + ":";
      segment.resize(200000, 'a');
      segments.emplace_back(std::move(segment));
    }
    for (size_t i = 0; i < 66; ++i) {
      cache_processor.prewarm_prompt_segments(segments[i], &cache_tokenizer);
    }
    cache_processor.prewarm_prompt_segments(segments[0], &cache_tokenizer);
    for (size_t i = 66; i < segments.size(); ++i) {
      cache_processor.prewarm_prompt_segments(segments[i], &cache_tokenizer);
    }
    const int32_t calls_before = cache_tokenizer.encode_calls();
    cache_processor.prewarm_prompt_segments(segments[0], &cache_tokenizer);
    EXPECT_EQ(cache_tokenizer.encode_calls(), calls_before);
    cache_processor.prewarm_prompt_segments(segments[1], &cache_tokenizer);
    EXPECT_EQ(cache_tokenizer.encode_calls(), calls_before + 1);
  }
  std::atomic<bool> concurrent_ok{true};
  auto check_concurrent = [&](const Tokenizer& tokenizer) {
    for (int32_t i = 0; i < 16; ++i) {
      std::string text(2100, 'x');
      MMData empty;
      std::vector<int32_t> actual;
      std::vector<int32_t> expected;
      processor.prewarm_prompt_segments(text, &tokenizer);
      if (processor.process_and_tokenize(text, empty, &tokenizer, actual) !=
              1 ||
          !tokenizer.encode(text, &expected) || actual != expected) {
        concurrent_ok.store(false);
      }
    }
  };
  std::thread first(check_concurrent, std::cref(compress));
  std::thread second(check_concurrent, std::cref(other_compress));
  first.join();
  second.join();
  EXPECT_TRUE(concurrent_ok.load());
  const StubTokenizer suffix(kImageTokenId,
                             kImagePadId,
                             kImageToken,
                             /*emit_bos=*/true,
                             /*text_id=*/1,
                             /*emit_eos=*/true);
  MMData mm_data = make_grid_mm_data({{6, 6}});
  std::string prompt = "text<image>tail";
  std::vector<int32_t> ids;
  EXPECT_EQ(processor.process_and_tokenize(prompt, mm_data, &suffix, ids), 0);
  EXPECT_EQ(prompt, "text<image>tail");
#if defined(USE_MUSA)
  const StubTokenizer reading(kImageTokenId,
                              std::nullopt,
                              kDeepseekV41ReadingOrderImagePlaceholder,
                              /*emit_bos=*/true);
  DeepseekV41PromptProcessor reading_processor(args, &reading);
  check(reading_processor, reading);
#endif
}

TEST(DeepseekV41PromptProcessorTest, TokenizerBindingSelectsImageLayout) {
  const StubTokenizer compress_pad(kImageTokenId, kImagePadId);
  EXPECT_TRUE(
      validate_deepseek_v41_tokenizer_binding(compress_pad, kImageTokenId));
  EXPECT_TRUE(
      uses_deepseek_v41_compress_pad_layout(compress_pad, kImageTokenId));
  EXPECT_FALSE(validate_deepseek_v41_tokenizer_binding(
      StubTokenizer(kImageTokenId + 1, kImagePadId), kImageTokenId));
  EXPECT_TRUE(validate_deepseek_v41_tokenizer_binding(StubTokenizer(0, 1), -1));

  const StubTokenizer missing_pad(kImageTokenId, std::nullopt);
  EXPECT_FALSE(
      validate_deepseek_v41_tokenizer_binding(missing_pad, kImageTokenId));

  const StubTokenizer ordinary_a(kImageTokenId, kImagePadId, "a");
  EXPECT_FALSE(
      validate_deepseek_v41_tokenizer_binding(ordinary_a, kImageTokenId));
  EXPECT_FALSE(
      uses_deepseek_v41_reading_order_layout(ordinary_a, kImageTokenId));
  ModelArgs ordinary_args;
  ordinary_args.image_token_id(kImageTokenId);
  DeepseekV41PromptProcessor ordinary_processor(ordinary_args, &ordinary_a);
  MMData ordinary_mm = make_grid_mm_data({{6, 6}});
  std::string ordinary_prompt = "cat <image>";
  ASSERT_TRUE(ordinary_processor.process(ordinary_prompt, ordinary_mm));
  EXPECT_NE(ordinary_prompt.find("cat "), std::string::npos);
  EXPECT_EQ(ordinary_prompt.find("a"), 1u);
  EXPECT_EQ(ordinary_prompt.find("<｜image2｜>"), std::string::npos);

  constexpr std::string_view kReadingOrderImageToken = "<｜image2｜>";
  const StubTokenizer nonadjacent_pad(kImageTokenId, kImagePadId + 1);
  const StubTokenizer reading_order(
      kImageTokenId, kImagePadId + 1, kReadingOrderImageToken);
  EXPECT_FALSE(
      validate_deepseek_v41_tokenizer_binding(nonadjacent_pad, kImageTokenId));
#if defined(USE_MUSA)
  ASSERT_TRUE(
      validate_deepseek_v41_tokenizer_binding(reading_order, kImageTokenId));
  EXPECT_FALSE(
      uses_deepseek_v41_compress_pad_layout(reading_order, kImageTokenId));
  EXPECT_TRUE(
      uses_deepseek_v41_reading_order_layout(reading_order, kImageTokenId));
  ModelArgs args;
  args.image_token_id(kImageTokenId);
  DeepseekV41PromptProcessor processor(args, &reading_order);
  // Two adjacent images (including odd-height 9x3) expand without pad tokens,
  // skip compress-pad alignment, and segment cleanly by reading-order count.
  MMData mm_data = make_grid_mm_data({{6, 6}, {9, 3}});
  std::string prompt = "look <image><image> here";
  ASSERT_TRUE(processor.process(prompt, mm_data));
  std::string expected = "look ";
  for (int32_t i = 0; i < 16; ++i) {
    expected.append(kReadingOrderImageToken);
  }
  expected.append(" here");
  EXPECT_EQ(prompt, expected);

  std::vector<int32_t> token_ids = {7};
  token_ids.insert(token_ids.end(), 16, kImageTokenId);
  token_ids.emplace_back(8);
  const std::vector<int32_t> unpadded_tokens = token_ids;
  ASSERT_TRUE(processor.adjust_token_layout(token_ids, mm_data));
  EXPECT_EQ(token_ids, unpadded_tokens);
  ASSERT_TRUE(processor.find_mm_spans(token_ids, mm_data));
  const auto& items = mm_data.items<MMItemVec>();
  ASSERT_EQ(items.size(), 2u);
  EXPECT_EQ(items[0].state().token_pos().offset, 1);
  EXPECT_EQ(items[0].state().token_pos().length, 8);
  EXPECT_EQ(items[0].state().mm_token_num(), 8);
  EXPECT_TRUE(items[0].state().mm_token_mask().all().item<bool>());
  EXPECT_EQ(items[1].state().token_pos().offset, 9);
  EXPECT_EQ(items[1].state().token_pos().length, 8);
  EXPECT_EQ(items[1].state().mm_token_num(), 8);
  EXPECT_TRUE(items[1].state().mm_token_mask().all().item<bool>());

  std::vector<int32_t> seven_tokens(7, kImageTokenId);
  MMData seven_mm = make_grid_mm_data({{6, 6}});
  EXPECT_FALSE(processor.find_mm_spans(seven_tokens, seven_mm));

  std::vector<int32_t> eight_tokens(8, kImageTokenId);
  MMData eight_mm = make_grid_mm_data({{6, 6}});
  ASSERT_TRUE(processor.find_mm_spans(eight_tokens, eight_mm));
  EXPECT_EQ(eight_mm.items<MMItemVec>()[0].state().mm_token_num(), 8);

  std::vector<int32_t> nine_tokens(9, kImageTokenId);
  MMData nine_mm = make_grid_mm_data({{6, 6}});
  EXPECT_FALSE(processor.find_mm_spans(nine_tokens, nine_mm));

  std::vector<int32_t> trailing_tokens(8, kImageTokenId);
  trailing_tokens.emplace_back(7);
  trailing_tokens.emplace_back(kImageTokenId);
  MMData trailing_mm = make_grid_mm_data({{6, 6}});
  EXPECT_FALSE(processor.find_mm_spans(trailing_tokens, trailing_mm));

  // Minimal tokenizers that omit id_to_token/token_to_id keep compress_pad.
  const Tokenizer unresolvable_stub;
  DeepseekV41PromptProcessor fallback_processor(args, &unresolvable_stub);
  MMData fallback_mm = make_grid_mm_data({{6, 6}});
  std::string fallback_prompt = "look <image>";
  ASSERT_TRUE(fallback_processor.process(fallback_prompt, fallback_mm));
  EXPECT_EQ(extract_role_mask(fallback_prompt),
            std::string(kLayoutCases[0].mask));
#else
  EXPECT_FALSE(
      validate_deepseek_v41_tokenizer_binding(reading_order, kImageTokenId));
#endif
}

#if defined(USE_MUSA)
TEST(DeepseekV41PromptProcessorTest,
     ReadingOrderTemplateToSpanPreservesMidTextImagePosition) {
  constexpr std::string_view kReadingOrderImageToken = "<｜image2｜>";
  const StubTokenizer tokenizer(
      kImageTokenId, std::nullopt, kReadingOrderImageToken);
  TokenizerArgs tokenizer_args;
  DeepseekV41CppTemplate encoder(tokenizer_args,
                                 /*use_compress_pad_layout=*/false);
  ChatMessages messages;
  messages.emplace_back(
      "user",
      MMContentVec{MMContent("image_url", ImageURL{"image.png", {}}),
                   MMContent("text", "前文<｜image2｜>后文")});
  const nlohmann::ordered_json kwargs = nlohmann::json::object();
  const std::optional<std::string> prompt =
      encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(prompt.has_value());
  std::string rendered = prompt.value();
  const size_t before_text = rendered.find("前文");
  const size_t marker = rendered.find(kReadingOrderImageToken);
  const size_t after_text = rendered.find("后文");
  ASSERT_NE(before_text, std::string::npos);
  ASSERT_NE(marker, std::string::npos);
  ASSERT_NE(after_text, std::string::npos);
  EXPECT_LT(before_text, marker);
  EXPECT_LT(marker, after_text);
  EXPECT_EQ(rendered.substr(0, before_text).find(kReadingOrderImageToken),
            std::string::npos);
  EXPECT_EQ(rendered.find(kReadingOrderImageToken,
                          marker + kReadingOrderImageToken.size()),
            std::string::npos);

  DeepseekV41CppTemplate compress_encoder(tokenizer_args);
  const std::optional<std::string> compress_prompt =
      compress_encoder.apply(messages, /*json_tools=*/{}, kwargs);
  ASSERT_TRUE(compress_prompt.has_value());
  const size_t compress_native =
      compress_prompt->find(kDeepseekV41ImagePlaceholder);
  const size_t compress_reading_order =
      compress_prompt->find(kReadingOrderImageToken);
  ASSERT_NE(compress_native, std::string::npos);
  ASSERT_NE(compress_reading_order, std::string::npos);
  EXPECT_LT(compress_native, compress_reading_order);

  ModelArgs args;
  args.image_token_id(kImageTokenId);
  DeepseekV41PromptProcessor processor(args, &tokenizer);
  MMData mm_data = make_grid_mm_data({{6, 6}});
  ASSERT_TRUE(processor.process(rendered, mm_data));
  const size_t expanded_marker = rendered.find(kReadingOrderImageToken);
  const size_t expanded_after_text = rendered.find("后文", expanded_marker);
  ASSERT_NE(expanded_marker, std::string::npos);
  ASSERT_NE(expanded_after_text, std::string::npos);

  std::vector<int32_t> token_ids;
  ASSERT_TRUE(tokenizer.encode(rendered, &token_ids));
  std::vector<int32_t> before_text_tokens;
  ASSERT_TRUE(
      tokenizer.encode(rendered.substr(0, before_text), &before_text_tokens));
  std::vector<int32_t> after_image_tokens;
  ASSERT_TRUE(tokenizer.encode(rendered.substr(0, expanded_after_text),
                               &after_image_tokens));
  ASSERT_TRUE(processor.adjust_token_layout(token_ids, mm_data));
  ASSERT_TRUE(processor.find_mm_spans(token_ids, mm_data));

  const auto& state = mm_data.items<MMItemVec>()[0].state();
  const int32_t span_start = state.token_pos().offset;
  const int32_t span_end = span_start + state.token_pos().length;
  EXPECT_GT(span_start, static_cast<int32_t>(before_text_tokens.size()));
  EXPECT_EQ(state.token_pos().length, 8);
  EXPECT_EQ(state.mm_token_num(), 8);
  EXPECT_EQ(span_end, static_cast<int32_t>(after_image_tokens.size()));
}
#endif

}  // namespace
}  // namespace xllm
