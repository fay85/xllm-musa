#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <iterator>

#include "chat_template/jinja_chat_template.h"
#include "http_service/chat_json_parser.h"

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


TEST(Qwen4ToolDetector, RejectBadHistoryBeforeRawMultimodalDispatch) {
  using J = nlohmann::json;
  J body = J::parse(R"({
    "model":"Qwen/Qwen4-35B-A3B-FP8",
    "messages":[
      {"role":"assistant","tool_calls":[{"type":"function","id":"a",
       "function":{"name":"probe","arguments":{}}}]},
      {"role":"user","content":[{"type":"image_url","image_url":{"url":"local"}}]}
    ]})");
  auto& fn = body["messages"][0]["tool_calls"][0]["function"];
  for (const J& bad : std::vector<J>{R"({"x":"truncated)", "[]", "null", "true",
                                     R"("{\"p\":1}")", 3, nullptr, J::array()}) {
    fn["arguments"] = bad;
    const auto result = xllm_service::normalize_chat_json(body.dump());
    EXPECT_FALSE(result.ok);
    EXPECT_NE(result.error.find("messages[0].tool_calls[0].function.arguments"),
              std::string::npos);
    EXPECT_EQ(result.error.find("truncated"), std::string::npos);
  }
  fn.erase("arguments");
  EXPECT_FALSE(xllm_service::normalize_chat_json(body.dump()).ok);
  for (const J& valid : std::vector<J>{"", "  ", "{}", R"({ "b":1,"a":"x" })",
                                      J::parse(R"({"value":[1,2]})")}) {
    fn["arguments"] = valid;
    const auto result = xllm_service::normalize_chat_json(body.dump());
    ASSERT_TRUE(result.ok);
    const auto normalized = J::parse(result.json);
    const auto& wire = normalized["messages"][0]["tool_calls"][0]
                                 ["function"]["arguments"];
    ASSERT_TRUE(wire.is_string());
    if (valid.is_string()) {
      EXPECT_EQ(wire, valid);
    } else {
      EXPECT_EQ(J::parse(wire.get<std::string>()), valid);
    }
  }
  fn["arguments"] = "[]";
  body["model"] = "other";
  EXPECT_TRUE(xllm_service::normalize_chat_json(body.dump()).ok);
}

TEST(Qwen4ToolDetector, ConcatenateTextPartsAndUseCanonicalSchema) {
  using J = nlohmann::json;
  J body = J::parse(R"({"model":"qwen4","messages":[{"role":"user",
      "content":[{"type":"text","text":"a"},{"type":"text","text":"b"},
                 {"type":"text","text":"c"}]}]})");
  auto normalized = xllm_service::normalize_chat_json(body.dump());
  ASSERT_TRUE(normalized.ok);
  EXPECT_EQ(J::parse(normalized.json)["messages"][0]["content"], "abc");
  body["model"] = "qwen40";
  normalized = xllm_service::normalize_chat_json(body.dump());
  ASSERT_TRUE(normalized.ok);
  EXPECT_EQ(J::parse(normalized.json)["messages"][0]["content"], "a\nb\nc");
  const char* path = std::getenv("QWEN4_CHAT_TEMPLATE");
  ASSERT_NE(path, nullptr);
  std::ifstream stream(path);
  ASSERT_TRUE(stream.good());
  xllm_service::TokenizerArgs args;
  args.chat_template(std::string(std::istreambuf_iterator<char>(stream), {}));
  args.bos_token("");
  args.eos_token("");
  xllm_service::JinjaChatTemplate tmpl(args);
  xllm_service::JsonTool t;
  t.function.name = "probe";
  t.function.parameters = J::parse(
      R"({"type":"object","properties":{"x":{"enum":[2.0,1.5,-0.0]}}})");
  xllm_service::ChatMessages messages;
  messages.emplace_back("user", "hello");
  messages.emplace_back("assistant", "");
  messages.back().tool_calls = xllm_service::Message::ToolCallVec{
      {"a", "function", {"probe", R"({"z":"first","a":"last"})"}}};
  messages.emplace_back("tool", "ok");
  messages.back().tool_call_id = "a";
  messages.emplace_back("user", "next");
  const auto result = tmpl.apply(messages, {t});
  ASSERT_TRUE(result.has_value());
  EXPECT_NE(result->find("[2, 1.5, -0.0]"), std::string::npos);
  EXPECT_NE(result->find("<parameter=a>"), std::string::npos);
  EXPECT_LT(result->find("<parameter=z>"), result->find("<parameter=a>"));
}


int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
