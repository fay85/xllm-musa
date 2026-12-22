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

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
