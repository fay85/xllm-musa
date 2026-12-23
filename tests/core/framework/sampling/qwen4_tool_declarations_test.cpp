/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xllm-ai/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/framework/sampling/qwen4_tool_declarations.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

namespace xllm::qwen4_tools {
namespace {

TEST(Qwen4ToolDeclarationsTest, OnlySendDeclaredNames) {
  const JsonTool first("function",
                       JsonFunction("lookup",
                                    "<tools>example</tools>",
                                    {{"type", "object"},
                                     {"properties",
                                      {{"city", {{"type", "string"}}},
                                       {"nearby", {{"type", "boolean"}}}}},
                                     {"additionalProperties", false}}));
  const JsonTool second("function",
                        JsonFunction("clock", "", nlohmann::json::object()));
  const auto names = encode_declarations({first, second});
  ASSERT_TRUE(names.has_value());
  EXPECT_EQ(*names, R"({"lookup":["city","nearby"],"clock":[]})");
  EXPECT_TRUE(valid_declarations(*names));
}

TEST(Qwen4ToolDeclarationsTest, EmptyToolsLeaveOrdinarySampling) {
  const auto names = encode_declarations({});
  ASSERT_TRUE(names.has_value());
  EXPECT_TRUE(names->empty());
  EXPECT_FALSE(valid_declarations(*names));
}

TEST(Qwen4ToolDeclarationsTest, PlainAndMixedBatches) {
  EXPECT_FALSE(has_tool_rows({}));
  EXPECT_FALSE(has_tool_rows({"", "", ""}));
  EXPECT_TRUE(has_tool_rows({"", R"({"lookup":["city"]})", ""}));
  EXPECT_TRUE(has_tool_rows({R"({"clock":[]})", ""}));
}

TEST(Qwen4ToolDeclarationsTest, RejectAmbiguousDeclarationsBeforeDispatch) {
  JsonTool tool("function", JsonFunction("lookup", "", {{"type", "object"}}));
  EXPECT_FALSE(encode_declarations({tool, tool}).has_value());
  tool.type = "custom";
  EXPECT_FALSE(encode_declarations({tool}).has_value());
  tool.type = "function";
  tool.function.name = "a>b";
  EXPECT_FALSE(encode_declarations({tool}).has_value());
  tool.function.name = "lookup";
  tool.function.parameters["properties"] = nlohmann::json::array();
  EXPECT_FALSE(encode_declarations({tool}).has_value());
  tool.function.parameters["properties"] = {
      {"bad\nkey", nlohmann::json::object()}};
  EXPECT_FALSE(encode_declarations({tool}).has_value());
}

TEST(Qwen4ToolDeclarationsTest, RejectMismatchedWireShape) {
  for (const auto* wire : {"",
                           "{",
                           "{}",
                           "null",
                           "[]",
                           R"({"lookup":"city"})",
                           R"({"lookup":[null]})",
                           R"({"lookup":["city","city"]})",
                           R"({"lookup":["<parameter>"]})",
                           R"({"bad name":[]})"}) {
    EXPECT_FALSE(valid_declarations(wire));
  }
}

TEST(Qwen4ToolDeclarationsTest, OnlyResumeCommittedUnclosedCall) {
  constexpr int32_t kOpen = 248058;
  constexpr int32_t kClose = 248059;
  const std::vector<int32_t> generated = {
      19, kOpen, 10, kClose, 44, kOpen, 20, 21, -1, -2};
  EXPECT_TRUE(open_tool_suffix(generated, 0).empty());
  EXPECT_EQ(open_tool_suffix(generated, 2), (std::vector<int32_t>{kOpen}));
  EXPECT_TRUE(open_tool_suffix(generated, 4).empty());
  EXPECT_TRUE(open_tool_suffix(generated, 5).empty());
  EXPECT_EQ(open_tool_suffix(generated, 8),
            (std::vector<int32_t>{kOpen, 20, 21}));
  const std::vector<int32_t> next = {
      19, kOpen, 10, kClose, 44, kOpen, 20, 21, kClose, -2};
  EXPECT_TRUE(open_tool_suffix(next, 9).empty());
}

}  // namespace
}  // namespace xllm::qwen4_tools
