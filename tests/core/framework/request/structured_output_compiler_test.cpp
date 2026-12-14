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

#include "core/framework/request/structured_output_compiler.h"

#include <gtest/gtest.h>

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/options.h"
#include "core/framework/model/model_args.h"
#include "core/framework/tokenizer/tokenizer.h"

namespace xllm {
namespace {

// A tokenizer whose terminator decodes to "<|im_end|>" but whose encode of
// that text is controllable: the id axis (encode -> pure terminators) is the
// only acceptance path for encodable entries, the text axis alone must not
// bypass it (an ordinary-token split would suffix-match inside the body).
class TerminatorTextTokenizer final : public Tokenizer {
 public:
  explicit TerminatorTextTokenizer(int32_t terminator_id)
      : terminator_id_(terminator_id) {}

  void set_encode_ids(const std::vector<int32_t>& ids) { encode_ids_ = ids; }
  // Text-aware override: lets a test give distinct entries distinct ids while
  // keeping the default mapping for everything else.
  void set_encode_ids_for(const std::string& text,
                          const std::vector<int32_t>& ids) {
    text_encode_ids_[text] = ids;
  }

  // Records every encode call so tests can assert classification uses the
  // same arguments build_stopping_checker does (default add_special_tokens).
  mutable std::vector<std::pair<std::string, bool>> encode_calls;

  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool add_special_tokens = true) const override {
    encode_calls.emplace_back(std::string(text), add_special_tokens);
    const auto it = text_encode_ids_.find(std::string(text));
    if (it != text_encode_ids_.end()) {
      if (it->second.empty()) {
        return false;
      }
      *ids = it->second;
      return true;
    }
    if (encode_ids_.empty()) {
      return false;
    }
    *ids = encode_ids_;
    return true;
  }

  std::string decode_token(int32_t id) const override {
    if (id == terminator_id_) {
      return "<|im_end|>";
    }
    return std::string(1, static_cast<char>('a' + id % 26));
  }

 private:
  int32_t terminator_id_;
  std::vector<int32_t> encode_ids_;
  std::unordered_map<std::string, std::vector<int32_t>> text_encode_ids_;
};

StructuredOutputCompiler::StopEntryClassification ClassifyWithTerminatorText(
    const std::vector<int32_t>& encode_ids) {
  TerminatorTextTokenizer tokenizer(/*terminator_id=*/9);
  tokenizer.set_encode_ids(encode_ids);
  ModelArgs model_args;
  model_args.stop_token_ids(std::unordered_set<int32_t>{9});
  Options options;
  StructuredOutputCompiler compiler(tokenizer, model_args, options);
  return compiler.classify_stop_entries({"<|im_end|>"});
}

// The entry names the terminator text AND encodes purely to the terminator
// id: accepted (the only safe text-axis-compatible outcome).
TEST(StructuredOutputCompilerTest, TerminatorTextEncodingToTerminatorAccepted) {
  const auto verdict = ClassifyWithTerminatorText({9});
  EXPECT_EQ(verdict.verdict,
            StructuredOutputCompiler::StopEntryVerdict::ACCEPT);
  EXPECT_TRUE(verdict.entry.empty());
}

// The entry names the terminator text but the tokenizer splits it into
// ordinary tokens: the stopping checker would suffix-match those tokens
// anywhere in the body, so the text axis must not accept it.
TEST(StructuredOutputCompilerTest,
     TerminatorTextEncodingToOrdinaryTokensIsBodyConflict) {
  const auto verdict = ClassifyWithTerminatorText({5, 7});
  EXPECT_EQ(verdict.verdict,
            StructuredOutputCompiler::StopEntryVerdict::BODY_CONFLICT);
  EXPECT_EQ(verdict.entry, "<|im_end|>");
}

// The tokenizer cannot encode the entry at all: the stopping checker rejects
// such an entry outright ("Failed to encode stop sequence"), so the verdict
// must be UNENCODABLE too - the request fails either way, but this message
// names the offending entry and the fix.
TEST(StructuredOutputCompilerTest, UnencodableEntryIsReported) {
  const auto verdict = ClassifyWithTerminatorText({});
  EXPECT_EQ(verdict.verdict,
            StructuredOutputCompiler::StopEntryVerdict::UNENCODABLE);
  EXPECT_EQ(verdict.entry, "<|im_end|>");
}

// Mixed encoding (terminator + ordinary token): not pure, body conflict.
TEST(StructuredOutputCompilerTest, MixedEncodingIsBodyConflict) {
  const auto verdict = ClassifyWithTerminatorText({9, 5});
  EXPECT_EQ(verdict.verdict,
            StructuredOutputCompiler::StopEntryVerdict::BODY_CONFLICT);
  EXPECT_EQ(verdict.entry, "<|im_end|>");
}

// Multi-entry path: one entry names the terminator text (encodes purely to
// the terminator id) and another conflicts with the body - the conflict must
// still be reported with the offending entry, and the recorded encode calls
// must match what build_stopping_checker passes.
TEST(StructuredOutputCompilerTest, MultiEntryConflictStillReported) {
  TerminatorTextTokenizer tokenizer(/*terminator_id=*/9);
  tokenizer.set_encode_ids({9});
  ModelArgs model_args;
  model_args.stop_token_ids(std::unordered_set<int32_t>{9});
  Options options;
  StructuredOutputCompiler compiler(tokenizer, model_args, options);
  // "\n\n" encodes to ordinary token 5: a genuine body conflict.
  tokenizer.set_encode_ids_for("\n\n", {5});
  const auto verdict = compiler.classify_stop_entries({"<|im_end|>", "\n\n"});
  EXPECT_EQ(verdict.verdict,
            StructuredOutputCompiler::StopEntryVerdict::BODY_CONFLICT);
  EXPECT_EQ(verdict.entry, "\n\n");
  // Classification must encode exactly what the checker would (same text,
  // default add_special_tokens=true).
  ASSERT_EQ(tokenizer.encode_calls.size(), 2U);
  EXPECT_EQ(tokenizer.encode_calls[0],
            std::make_pair(std::string("<|im_end|>"), true));
  EXPECT_EQ(tokenizer.encode_calls[1],
            std::make_pair(std::string("\n\n"), true));
}

}  // namespace
}  // namespace xllm
