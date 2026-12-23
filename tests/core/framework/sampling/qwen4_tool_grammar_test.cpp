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

#include "core/framework/sampling/qwen4_tool_grammar.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xllm {
namespace {

using Grammar = Qwen4ToolGrammar;
using Ids = Grammar::Tokens;

// Minimal Qwen4 vocabulary fixture for these headers. Encode complete pieces
// before falling back to a distinct token per byte. No model, device or Torch.
Ids encode(const std::string& text, bool merged_newlines = false) {
  static const std::vector<std::pair<std::string_view, int32_t>> pieces{
      {"<tool_call>", 248058},
      {"</tool_call>", 248059},
      {"}</", 5193},
      {"]</", 29945},
      {"></", 1419},
      {"><", 1721},
      {" </", 672},
      {" <", 361},
      {"</", 510},
      {"<", 27},
      {">", 29},
      {"function", 1628},
      {"parameter", 15704},
      {"=read", 86779},
      {"_file", 2378},
      {"=name", 37943},
      {"=e", 39054},
      {"=", 28},
      {"\n", 198},
      {" ", 220},
      {"2", 17}};
  std::string_view in(text);
  Ids out;
  while (!in.empty()) {
    if (merged_newlines && in.substr(0, 3) == "\n</") {
      out.push_back(50001);
      in.remove_prefix(3);
      continue;
    }
    if (merged_newlines && in.substr(0, 2) == ">\n") {
      out.push_back(50002);
      in.remove_prefix(2);
      continue;
    }
    if (in.substr(0, 13) == "></tool_call>" ||
        in.substr(0, 12) == "><tool_call>") {
      out.push_back(29);
      in.remove_prefix(1);
      continue;
    }
    auto found = std::find_if(pieces.begin(), pieces.end(), [&](const auto& e) {
      return in.substr(0, e.first.size()) == e.first;
    });
    if (found == pieces.end()) {
      out.push_back(1000 + static_cast<unsigned char>(in.front()));
      in.remove_prefix(1);
    } else {
      out.push_back(found->second);
      in.remove_prefix(found->first.size());
    }
  }
  return out;
}

Grammar make_grammar(bool merge = false) {
  return Grammar(
      {{"e", {"name", "name2"}}, {"read_file", {"path"}}, {"ping", {}}},
      [merge](const std::string& s) { return encode(s, merge); });
}

bool mask_permits(const Grammar& g, int32_t token) {
  auto allowed = g.allowed_tokens();
  auto blocked = g.blocked_tokens();
  return (allowed.empty() ||
          std::find(allowed.begin(), allowed.end(), token) != allowed.end()) &&
         std::find(blocked.begin(), blocked.end(), token) == blocked.end();
}

bool feed(Grammar& g, const Ids& ids) {
  for (auto id : ids) {
    const bool permitted = mask_permits(g, id);
    EXPECT_EQ(permitted, g.can_accept_token(id)) << id;
    const bool accepted = g.accept_token(id);
    EXPECT_EQ(permitted, accepted) << id;
    if (!accepted) return false;
  }
  return true;
}

TEST(Qwen4ToolGrammarTest, IdleAndEmptyTools) {
  auto g = make_grammar();
  EXPECT_TRUE(feed(g, encode("ordinary <function=e> text")));
  EXPECT_FALSE(g.active());
  EXPECT_TRUE(g.allowed_tokens().empty());
  EXPECT_TRUE(g.blocked_tokens().empty());
  EXPECT_FALSE(g.accept_token(-1));
  EXPECT_TRUE(g.accept_token(248058));
  EXPECT_TRUE(g.active());
  EXPECT_FALSE(g.accept_token(248058));
  Grammar empty({}, [](const auto& s) { return encode(s); });
  EXPECT_TRUE(empty.accept_token(248058));
  EXPECT_FALSE(empty.active());
}

TEST(Qwen4ToolGrammarTest, WholeHeaderTokensAndIndependentSpeculation) {
  auto g = make_grammar();
  ASSERT_TRUE(feed(g, {248058, 198, 27, 1628}));
  EXPECT_FALSE(feed(g, {27362}));  // =get
  EXPECT_FALSE(g.can_accept_token(248046));
  auto copy = g;
  ASSERT_TRUE(feed(copy, {86779}));  // =read
  EXPECT_FALSE(feed(copy, {29}));    // read is not read_file
  ASSERT_TRUE(feed(copy, {2378, 29, 198, 510, 1628, 29, 198, 248059}));
  EXPECT_FALSE(copy.active());
  ASSERT_TRUE(feed(g, {39054, 29, 198, 27, 15704, 37943, 29}));
  EXPECT_TRUE(g.active());
  EXPECT_TRUE(g.allowed_tokens().empty());
  for (auto id : {248044, 248045, 248046, 248058, 248059, 248068, 248069}) {
    EXPECT_FALSE(feed(g, {id}));
  }
  EXPECT_TRUE(feed(
      g,
      encode("\n{\"任意\": [42]}\n</parameter>\n</function>\n</tool_call>")));
  EXPECT_FALSE(g.active());
}

TEST(Qwen4ToolGrammarTest, PrunesUsedParametersWithoutLosingLongerNames) {
  auto g = make_grammar();
  ASSERT_TRUE(feed(g, encode("<tool_call>  <function=e>\n<parameter=name>")));
  auto nested = g;
  EXPECT_FALSE(feed(nested, encode("\n<parameter=name>")));
  auto implicit = g;
  EXPECT_FALSE(feed(implicit, encode("\n</function>")));
  ASSERT_TRUE(feed(g, encode("test</parameter>\n<parameter=name")));
  EXPECT_FALSE(feed(g, {29}));  // duplicate name
  ASSERT_TRUE(feed(g, encode("2></parameter>")));
  EXPECT_FALSE(feed(g, {27}));  // all parameter names exhausted
  EXPECT_FALSE(feed(g, {248059}));
  EXPECT_TRUE(feed(g, encode("</function>\n</tool_call>")));
  EXPECT_FALSE(g.active());
  EXPECT_TRUE(feed(g,
                   encode("<tool_call><function=e><parameter=name>again</"
                          "parameter></function></tool_call>")));
  EXPECT_FALSE(g.active());
}

TEST(Qwen4ToolGrammarTest, ZeroParametersAndPerToolScope) {
  auto g = make_grammar();
  ASSERT_TRUE(feed(g, encode("<tool_call>\t<function=ping>")));
  EXPECT_FALSE(feed(g, {27}));
  EXPECT_TRUE(feed(g, encode("</function></tool_call>")));
  ASSERT_TRUE(feed(g, encode("<tool_call>\n<function=read_file>\n<parameter")));
  EXPECT_FALSE(feed(g, {37943}));  // =name belongs only to e
  ASSERT_TRUE(feed(g, encode("=path>  </parameter></function>\n</tool_call>")));
  EXPECT_FALSE(g.active());
}

TEST(Qwen4ToolGrammarTest, AdjacentTagsAreAtomicAndRespectDuplicates) {
  auto g = make_grammar();
  ASSERT_TRUE(feed(g, {248058, 27, 1628, 39054, 1721, 15704, 37943, 29}));
  ASSERT_TRUE(
      feed(g, encode("value</parameter><parameter=name2>last</parameter")));
  EXPECT_FALSE(feed(g, {1721}));  // no unused name remains
  ASSERT_TRUE(feed(g, {1419, 1628, 29, 248059}));
  EXPECT_FALSE(g.active());
  ASSERT_TRUE(feed(g, {248058, 27, 1628, 86779, 2378, 1419, 1628, 29, 248059}));
  EXPECT_FALSE(g.active());
}

TEST(Qwen4ToolGrammarTest, FreeValuesAndCompactJsonBeforeAClose) {
  auto g = make_grammar();
  ASSERT_TRUE(feed(g, encode("<tool_call>\n<function=e>\n<parameter=name>\n")));
  ASSERT_TRUE(
      feed(g, encode("a < b; <span>text</span>; {\"limit\":2}</parameter>")));
  EXPECT_FALSE(feed(g, {248046}));
  ASSERT_TRUE(feed(g, encode("\n<parameter=name2>\n[1,2]</parameter>")));
  ASSERT_TRUE(feed(g, encode("\n</function>\n</tool_call>")));
  EXPECT_FALSE(g.active());
  EXPECT_TRUE(feed(g, {248046}));
}

TEST(Qwen4ToolGrammarTest, MergedNewlineDelimiters) {
  auto g = make_grammar(true);
  ASSERT_TRUE(
      feed(g, encode("<tool_call>\n<function=e>\n<parameter=name>\n", true)));
  ASSERT_TRUE(feed(g, encode("A\n</parameter>\n", true)));
  EXPECT_FALSE(feed(g, {248059}));
  ASSERT_TRUE(feed(g, encode("</function>\n</tool_call>", true)));
  EXPECT_FALSE(g.active());
}

}  // namespace
}  // namespace xllm
