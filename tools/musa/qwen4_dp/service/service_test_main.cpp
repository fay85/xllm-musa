#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <iterator>

#include "chat_template/jinja_chat_template.h"

#include "xllm/function_call/qwen3_coder_detector.h"

TEST(Qwen4ToolDetector, SupportsNakedOrWrappedFunction) {
  const std::string call =
      "<function=get_temp>\n<parameter=city>\nShanghai\n</parameter>\n"
      "</function>";
  for (const auto& text : {call, "<tool_call>" + call + "</tool_call>"}) {
    xllm::function_call::Qwen3CoderDetector detector;
    EXPECT_FALSE(detector.has_tool_call("plain"));
    ASSERT_TRUE(detector.has_tool_call(text));
    auto result = detector.detect_and_parse(text, {});
    ASSERT_EQ(result.calls.size(), 1u);
    EXPECT_EQ(result.calls[0].name, "get_temp");
    EXPECT_EQ(nlohmann::json::parse(result.calls[0].parameters)["city"],
              "Shanghai");
    EXPECT_TRUE(result.normal_text.empty());
  }
}

TEST(Qwen4ToolDetector, OfficialTemplateOrdersResultsByCallId) {
  const char* path = std::getenv("QWEN4_CHAT_TEMPLATE");
  if (!path) {
    GTEST_SKIP() << "Set QWEN4_CHAT_TEMPLATE to the model chat_template.jinja";
  }
  std::ifstream stream(path);
  ASSERT_TRUE(stream.good());
  xllm_service::TokenizerArgs args;
  args.chat_template(std::string(std::istreambuf_iterator<char>(stream), {}));
  args.bos_token("");
  args.eos_token("");
  xllm_service::JinjaChatTemplate tmpl(args);
  xllm_service::ChatMessages messages;
  messages.emplace_back("user", "Weather in A and B?");
  messages.emplace_back("assistant", "");
  messages.back().tool_calls = xllm_service::Message::ToolCallVec{
      {"a", "function", {"get_temp", R"({"city":"A"})"}},
      {"b", "function", {"get_temp", R"({"city":"B"})"}}};
  messages.emplace_back("tool", "RESULT_B");
  messages.back().tool_call_id = "b";
  messages.emplace_back("tool", "RESULT_A");
  messages.back().tool_call_id = "a";
  messages.emplace_back("user", "Report.");
  const auto result = tmpl.apply(messages);
  ASSERT_TRUE(result);
  EXPECT_NE(result->find("<function=get_temp>"), std::string::npos);
  EXPECT_NE(result->find("<parameter=city>\nA\n"), std::string::npos);
  ASSERT_NE(result->find("RESULT_B"), std::string::npos);
  EXPECT_LT(result->find("RESULT_A"), result->find("RESULT_B")) << *result;
}

TEST(Qwen4ToolDetector, DropsOnlyOrphanInvokeTailBeforeFunction) {
  using xllm::function_call::Qwen3CoderDetector;
  xllm::JsonTool tool;
  tool.function.name = "probe";
  tool.function.parameters = nlohmann::json::parse(
      R"({"properties":{"value":{"type":"string"}}})");
  const std::vector<xllm::JsonTool> tools{tool};
  const std::string prefix = "plain text\n";
  const std::string orphan = "</parameter>\n</invoke>\n\n";
  const std::string function =
      "<function=probe>\n<parameter=value>\nA</invoke>B\n</parameter>\n"
      "</function>";
  for (const auto& call : {function, "<tool_call>\n" + function +
                                        "\n</tool_call>"}) {
    const auto input = prefix + orphan + call;
    Qwen3CoderDetector detector;
    const auto result = detector.detect_and_parse(input, tools);
    ASSERT_EQ(result.calls.size(), 1u);
    EXPECT_EQ(result.normal_text, prefix);
    EXPECT_EQ(result.calls[0].name, "probe");
    EXPECT_EQ(nlohmann::json::parse(result.calls[0].parameters)["value"],
              "A</invoke>B");
    // Exercise every boundary as well as a one-byte stream.
    for (size_t cut = 0; cut <= input.size() + 1; ++cut) {
      Qwen3CoderDetector stream;
      std::string text, args;
      int named = 0;
      auto feed = [&](const std::string& delta) {
        const auto chunk = stream.parse_streaming_increment(delta, tools);
        text += chunk.normal_text;
        for (const auto& tc : chunk.calls) {
          EXPECT_EQ(tc.tool_index, 0);
          if (tc.name) {
            EXPECT_EQ(*tc.name, "probe");
            ++named;
          }
          args += tc.parameters;
        }
      };
      if (cut > input.size()) {
        for (char ch : input) {
          feed(std::string(1, ch));
        }
      } else {
        feed(input.substr(0, cut));
        feed(input.substr(cut));
      }
      EXPECT_EQ(named, 1);
      EXPECT_EQ(text, prefix) << cut;
      EXPECT_EQ(nlohmann::json::parse(args)["value"], "A</invoke>B");
    }
  }
}

TEST(Qwen4ToolDetector, PreservesLiteralXmlAndFlushesAtEos) {
  xllm::JsonTool tool;
  tool.function.name = "probe";
  const std::vector<xllm::JsonTool> tools{tool};
  const std::vector<std::string> inputs = {
      "use </parameter> in the example",
      "literal </parameter>\n</invoke>\n",
      "literal </parameter>\n</invoke><funct",
      "literal </parameter>\n</invoke>\nordinary text",
      "literal </parameter> and </invoke> 2 < 3",
      "<xml>text</xml>", "literal </invoke>", "trailing <"};
  for (const auto& input : inputs) {
    xllm::function_call::Qwen3CoderDetector stream;
    std::string text;
    for (char ch : input) {
      auto chunk = stream.parse_streaming_increment(std::string(1, ch), tools);
      ASSERT_TRUE(chunk.calls.empty());
      text += chunk.normal_text;
    }
    text += stream.finish_preserved_text();
    EXPECT_TRUE(stream.finish_preserved_text().empty());
    EXPECT_EQ(text, input);
    EXPECT_EQ(stream.detect_and_parse(input, tools).normal_text, input);
  }
}


int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
