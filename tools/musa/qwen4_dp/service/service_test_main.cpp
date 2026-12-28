#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <iterator>

#include "chat_template/jinja_chat_template.h"
#include "scheduler/response_handler.h"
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
    xllm::JsonTool tool;
    tool.function.name = "get_temp";
    auto result = detector.detect_and_parse(text, {tool});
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



namespace {
using xllm::function_call::Qwen3CoderDetector;

std::vector<xllm::JsonTool> guard_tools() {
  xllm::JsonTool item;
  item.function.name = "probe";
  item.function.parameters = nlohmann::json::parse(
      R"({"properties":{"v":{"type":"string"},"n":{"type":"integer"}}})");
  return {item};
}

TEST(Qwen4ToolDetector, RejectsUnknownOrTaggedNameAcrossEveryBoundary) {
  auto tools = guard_tools();
  for (std::string name : {"", "other", "probe ", " probe", "probe\n",
                           "probe<parameter=v", "probe</tool_call",
                           "probe<|im_end|", "probe\tfoo"}) {
    const auto input = "<tool_call>\n<function=" + name +
                       ">\n<parameter=v>x</parameter></function></tool_call>";
    Qwen3CoderDetector full;
    auto result = full.detect_and_parse(input, tools);
    EXPECT_TRUE(result.calls.empty());
    EXPECT_TRUE(full.invalid_tool_output(true));
    for (size_t cut = 0; cut <= input.size(); ++cut) {
      Qwen3CoderDetector d;
      EXPECT_TRUE(d.parse_streaming_increment(input.substr(0, cut), tools)
                      .calls.empty());
      EXPECT_TRUE(d.parse_streaming_increment(input.substr(cut), tools)
                      .calls.empty());
      EXPECT_TRUE(d.invalid_tool_output(true));
      EXPECT_TRUE(d.parse_streaming_increment("<function=probe>", tools)
                      .calls.empty());
    }
  }
  tools.front().function.name = "probe<parameter=v";
  Qwen3CoderDetector tagged;
  EXPECT_TRUE(tagged.parse_streaming_increment(
      "<function=probe<parameter=v>", tools).calls.empty());
  EXPECT_TRUE(tagged.invalid_tool_output());
}

TEST(Qwen4ToolDetector, StreamsValidNameAndArgumentsWithoutExtraLookahead) {
  auto tools = guard_tools();
  Qwen3CoderDetector d;
  const auto delta = d.parse_streaming_increment("ok<function=probe>", tools);
  ASSERT_EQ(delta.calls.size(), 1u);
  EXPECT_EQ(delta.normal_text, "ok");
  EXPECT_EQ(delta.calls[0].name, "probe");
  EXPECT_EQ(delta.calls[0].parameters, "");
  EXPECT_FALSE(d.invalid_tool_output());
  EXPECT_TRUE(d.invalid_tool_output(true));
  std::string args;
  const std::string body = "<parameter=v>\nA</invoke>B\n</parameter>"
                           "<parameter=n>42</parameter>";
  for (char c : body) {
    const auto part = d.parse_streaming_increment(std::string(1, c), tools);
    for (const auto& call : part.calls) args += call.parameters;
  }
  EXPECT_NE(args.find("42"), std::string::npos);
  const auto tail = d.parse_streaming_increment("</function>tail", tools);
  EXPECT_EQ(tail.normal_text, "tail");
  for (const auto& call : tail.calls) args += call.parameters;
  EXPECT_FALSE(d.invalid_tool_output(true));
  EXPECT_EQ(nlohmann::json::parse(args),
            nlohmann::json::parse(R"({"v":"A</invoke>B","n":42})"));
  const auto multi =
      "<tool_call><function=probe></function>\n"
      "<function=probe><parameter=n>7</parameter></function></tool_call>";
  auto both = d.detect_and_parse(std::string("a") + multi + "b", tools);
  ASSERT_EQ(both.calls.size(), 2u);
  EXPECT_EQ(both.normal_text, "ab");
  EXPECT_EQ(both.calls[0].parameters, "{}");
  EXPECT_EQ(nlohmann::json::parse(both.calls[1].parameters)["n"], 7);
}

TEST(Qwen4ToolDetector, PreservesCodeAndXmlWithoutInventingCalls) {
  for (const std::string& plain : {
           "XML <item>ok</item> and </function> in text",
           "use \x60<function=undeclared>literal</function>\x60",
           "\x60\x60\x60xml\n<tool_call><function=probe></function></tool_call>\n\x60\x60\x60",
           "ordinary <parameter=v>example</parameter>",
           "partial <funct"}) {
    Qwen3CoderDetector d;
    std::string text;
    for (char c : plain) {
      auto chunk = d.parse_streaming_increment(std::string(1, c), guard_tools());
      EXPECT_TRUE(chunk.calls.empty());
      text += chunk.normal_text;
    }
    text += d.finish_preserved_text();
    EXPECT_FALSE(d.invalid_tool_output(true));
    EXPECT_EQ(text, plain);
    auto result = d.detect_and_parse(plain, guard_tools());
    EXPECT_EQ(result.normal_text, plain);
    EXPECT_TRUE(result.calls.empty());
  }
  Qwen3CoderDetector d;
  const std::string sample = "<function=probe></function>";
  EXPECT_EQ(d.detect_and_parse(sample, {}).normal_text, sample);
}

TEST(Qwen4ToolDetector, NeverAcceptsBrokenSecondCallOrTruncatedJson) {
  for (const std::string& input : {
           "<function=probe", "<tool_call>", "<function=probe>",
           "<function=probe><parameter=v>x",
           "<function=probe><parameter=v>x</parameter>",
           "<function=probe><parameter=v>x</tool_call>",
           "<function=probe><function=probe></function>",
           "<function=probe><parameter=v>1</parameter>"
           "<parameter=v>2</parameter></function>",
           "<function=probe></function><function=undeclared>",
           "<tool_call><function=probe></function>"}) {
    Qwen3CoderDetector d;
    auto result = d.detect_and_parse(input, guard_tools());
    EXPECT_TRUE(d.invalid_tool_output(true));
    EXPECT_TRUE(result.calls.empty());
    Qwen3CoderDetector stream;
    for (char c : input)
      stream.parse_streaming_increment(std::string(1, c), guard_tools());
    EXPECT_TRUE(stream.invalid_tool_output(true));
  }
}

class GuardDone final : public google::protobuf::Closure {
 public:
  int count = 0;
  void Run() override { ++count; }
};
class GuardSink final : public xllm_service::StreamOutputSink {
 public:
  std::string wire;
  int write(const butil::IOBuf& bytes) override {
    wire += bytes.to_string();
    return 0;
  }
  void notify_on_stopped(google::protobuf::Closure*) override {}
};
struct GuardRequest {
  brpc::Controller controller;
  GuardDone done;
  xllm::proto::ChatRequest request;
  xllm::proto::ChatResponse response;
  std::shared_ptr<GuardSink> sink = std::make_shared<GuardSink>();
  std::shared_ptr<xllm_service::ChatCallData> call;
  xllm_service::ResponseHandler handler;
  std::vector<xllm_service::JsonTool> tools{1};
  std::shared_ptr<xllm_service::ChatStreamParseState> state;
  explicit GuardRequest(bool stream) {
    tools.front().function.name = "probe";
    request.add_tools()->mutable_function()->set_name("probe");
    call = std::make_shared<xllm_service::ChatCallData>(
        &controller, stream, &done, &request, &response, nullptr, sink);
    state = handler.create_chat_stream_parse_state(tools, "Qwen4", "qwen3_coder");
  }
  bool send(std::string text, bool final, bool usage_only = false) {
    xllm_service::llm::RequestOutput output;
    output.finished = final;
    if (!usage_only) {
      auto& seq = output.outputs.emplace_back();
      seq.index = 0;
      seq.text = std::move(text);
      if (final) seq.finish_reason = "stop";
    }
    return handler.send_delta_to_client(call, false, 0, "Qwen4", output, state);
  }
};

TEST(Qwen4ToolDetector, Http500BeforeCommitAndNonStreaming) {
  for (bool stream : {true, false}) {
    GuardRequest req(stream);
    const std::string bad = "<function=probe<tool_call></function>";
    if (stream) {
      EXPECT_FALSE(req.send(bad, true));
    } else {
      xllm_service::llm::RequestOutput output;
      output.finished = true;
      auto& seq = output.outputs.emplace_back();
      seq.index = 0;
      seq.text = bad;
      seq.finish_reason = "stop";
      EXPECT_FALSE(req.handler.send_result_to_client(
          req.call, 0, "Qwen4", output, req.tools, "qwen3_coder"));
    }
    EXPECT_EQ(req.controller.http_response().status_code(), 500);
    const auto body = nlohmann::json::parse(
        req.controller.response_attachment().to_string());
    EXPECT_EQ(body["error"]["code"], "invalid_tool_output");
    EXPECT_FALSE(body.contains("choices"));
    EXPECT_TRUE(req.sink->wire.empty());
    EXPECT_TRUE(req.call->invalid_generated_output());
  }
}

TEST(Qwen4ToolDetector, ErrorAfterCommitHasNoSuccessTerminal) {
  for (bool usage_only : {true, false}) {
    GuardRequest req(true);
    ASSERT_TRUE(req.send("<function=probe>", false));
    EXPECT_NE(req.sink->wire.find("probe"), std::string::npos);
    EXPECT_FALSE(req.send("", true, usage_only));
    EXPECT_TRUE(req.call->invalid_generated_output());
    auto offset = req.sink->wire.rfind("data: ");
    ASSERT_NE(offset, std::string::npos);
    const auto last = nlohmann::json::parse(req.sink->wire.substr(offset + 6));
    EXPECT_EQ(last["error"]["code"], "invalid_tool_output");
    EXPECT_EQ(req.sink->wire.find("[DONE]"), std::string::npos);
    EXPECT_EQ(req.sink->wire.find("finish_reason\":\"tool_calls"), std::string::npos);
  }
  GuardRequest req(true);
  ASSERT_TRUE(req.send("ordinary content", false));
  EXPECT_FALSE(req.send("<function=forged>", true));
  EXPECT_NE(req.sink->wire.find("ordinary content"), std::string::npos);
  EXPECT_EQ(req.sink->wire.find("forged"), std::string::npos);
  EXPECT_NE(req.sink->wire.find("invalid_tool_output"), std::string::npos);
  EXPECT_EQ(req.sink->wire.find("[DONE]"), std::string::npos);
}

TEST(Qwen4ToolDetector, SuccessfulSseStillFinishesNormally) {
  GuardRequest req(true);
  ASSERT_TRUE(req.send("<function=probe>", false));
  EXPECT_NE(req.sink->wire.find("probe"), std::string::npos);
  ASSERT_TRUE(req.send("</function>", true));
  EXPECT_FALSE(req.call->invalid_generated_output());
  EXPECT_NE(req.sink->wire.find("tool_calls"), std::string::npos);
  EXPECT_NE(req.sink->wire.find("[DONE]"), std::string::npos);
}
}  // namespace


TEST(Qwen4ToolDetector, AcceptsClosedEmptyAndExplicitParameterSeparators) {
  for (const std::string& body : {
           "<parameter=v></parameter><parameter=n>7</parameter>",
           "<parameter=v><parameter=n>7</function>"}) {
    auto input = "<function=probe>" + body;
    if (!input.ends_with("</function>")) input += "</function>";
    Qwen3CoderDetector d;
    const auto result = d.detect_and_parse(input, guard_tools());
    ASSERT_FALSE(d.invalid_tool_output(true));
    ASSERT_EQ(result.calls.size(), 1u);
    EXPECT_EQ(nlohmann::json::parse(result.calls[0].parameters),
              nlohmann::json::parse(R"({"v":"","n":7})"));
  }
}

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

#include "chat_template/qwen4_segments.h"
#include "http_service/request_execution_context.h"
#include "scheduler/xllm_chat_parse_bridge.h"
#include "xllm/parser/reasoning_detector.h"

TEST(Qwen4ToolDetector, StripsOrphanToolCallClosingTailAndPreservesRest) {
  using xllm::function_call::Qwen3CoderDetector;
  const auto tools = guard_tools();
  const std::string input =
      "e=温暖|我这边暂时没法直接拨打电话呢。\n"
      "</parameter>\n</parameter>\n</tool_call>>"
      "e=温暖|您可以用手机给家人朋友打个电话，这样更方便沟通。";
  const std::string expected =
      "e=温暖|我这边暂时没法直接拨打电话呢。\n"
      "e=温暖|您可以用手机给家人朋友打个电话，这样更方便沟通。";

  Qwen3CoderDetector nonstream;
  auto res = nonstream.detect_and_parse(input, tools);
  EXPECT_FALSE(nonstream.invalid_tool_output(true));
  EXPECT_TRUE(res.calls.empty());
  EXPECT_EQ(res.normal_text, expected);

  // Every 1-byte streaming split boundary
  {
    Qwen3CoderDetector stream;
    std::string out;
    for (char ch : input) {
      auto d = stream.parse_streaming_increment(std::string(1, ch), tools);
      ASSERT_TRUE(d.calls.empty());
      out += d.normal_text;
    }
    out += stream.finish_preserved_text();
    EXPECT_FALSE(stream.invalid_tool_output(true));
    EXPECT_EQ(out, expected);
  }

  // Standalone orphan </tool_call> at EOS
  {
    const std::string eos_in = "hello</tool_call>";
    Qwen3CoderDetector stream;
    std::string out;
    for (char ch : eos_in) {
      auto d = stream.parse_streaming_increment(std::string(1, ch), tools);
      ASSERT_TRUE(d.calls.empty());
      out += d.normal_text;
    }
    out += stream.finish_preserved_text();
    EXPECT_EQ(out, "hello");
  }

  // Non-streaming chat parse bridge with orphan closing tail (no <tool_call> opener)
  {
    xllm_service::JsonTool jt;
    jt.type = "function";
    jt.function.name = "probe";
    jt.function.parameters = nlohmann::json::parse(
        R"({"properties":{"v":{"type":"string"}}})");
    google::protobuf::Arena arena;
    auto parsed = xllm_service::parse_chat_output_with_xllm(
        input, {jt}, "qwen4_moe", "stop", "qwen3_coder", "qwen35",
        /*force_reasoning=*/false, &arena, /*suppress_reasoning_output=*/false);
    EXPECT_FALSE(parsed.invalid_tool_output);
    EXPECT_FALSE(parsed.tool_calls.has_value());
    EXPECT_EQ(parsed.finish_reason, "stop");
    EXPECT_EQ(parsed.text, expected);
  }
}

TEST(Qwen4ToolDetector, StripsStrayThinkEndAndSplitsReasoningBeforeTools) {
  // 1. Stray </think> when thinking is off (POCV2_S5A_0093 & V25_S8F_SR_0018)
  {
    xllm::ReasoningDetector det("<think>", "</think>", /*force_reasoning=*/false,
                                /*stream_reasoning=*/true);
    std::string s1 = "line1</think>line2";
    auto r1 = det.detect_and_parse(s1);
    EXPECT_FALSE(r1.reasoning_text.has_value());
    EXPECT_EQ(r1.normal_text.value_or(""), "line1line2");

    std::string s2 = "</think>";
    auto r2 = det.detect_and_parse(s2);
    EXPECT_FALSE(r2.reasoning_text.has_value());
    EXPECT_EQ(r2.normal_text.value_or(""), "");
  }
  {
    xllm::ReasoningDetector det("<think>", "</think>", /*force_reasoning=*/false,
                                /*stream_reasoning=*/true);
    std::string c1 = "line1</think>line2";
    auto r1 = det.parse_streaming_increment(c1);
    EXPECT_FALSE(r1.reasoning_text.has_value());
    EXPECT_EQ(r1.normal_text.value_or(""), "line1line2");

    std::string c2 = "</think>";
    auto r2 = det.parse_streaming_increment(c2);
    EXPECT_FALSE(r2.reasoning_text.has_value());
    EXPECT_FALSE(r2.normal_text.has_value());
  }

  // 2. Non-stream: backticks and <function=...> inside <think> must NOT break
  // real tool call after </think>.
  {
    xllm_service::JsonTool jt;
    jt.type = "function";
    jt.function.name = "probe";
    jt.function.parameters = nlohmann::json::parse(
        R"({"properties":{"v":{"type":"string"}}})");
    const std::string raw =
        "Let me check ```unclosed and draft <function=other> first.</think>"
        "ok<tool_call>\n<function=probe>\n<parameter=v>\nhi\n</parameter>\n"
        "</function>\n</tool_call>";
    google::protobuf::Arena arena;
    auto parsed = xllm_service::parse_chat_output_with_xllm(
        raw, {jt}, "qwen4_moe", "stop", "qwen3_coder", "qwen35",
        /*force_reasoning=*/true, &arena, /*suppress_reasoning_output=*/false);
    EXPECT_FALSE(parsed.invalid_tool_output);
    ASSERT_TRUE(parsed.reasoning_content.has_value());
    EXPECT_NE(parsed.reasoning_content->find("unclosed"), std::string::npos);
    EXPECT_EQ(parsed.text, "ok");
    ASSERT_TRUE(parsed.tool_calls.has_value());
    ASSERT_EQ(parsed.tool_calls->size(), 1);
    EXPECT_EQ((*parsed.tool_calls)[0].function().name(), "probe");
    EXPECT_EQ(parsed.finish_reason, "tool_calls");
  }

  // 3. reasoning_effort="off" disables force_reasoning; template detection
  // works even without the comment header.
  EXPECT_FALSE(xllm_service::get_enable_thinking_from_request(
      nlohmann::json({{"reasoning_effort", "off"}}), "qwen35"));
  EXPECT_TRUE(xllm_service::get_enable_thinking_from_request(
      nlohmann::json({{"reasoning_effort", "xhigh"}}), "qwen35"));
  EXPECT_TRUE(xllm_service::qwen4_detail::is_qwen4_chat_template(
      "{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort "
      "+ '.' -}}<function={function-name}><think>"));
}


TEST(Qwen4ToolDetector, AllowsLengthTruncationInsideUnclosedToolCall) {
  std::vector<xllm::JsonTool> tools;
  {
    xllm::JsonTool t;
    t.type = "function";
    t.function.name = "memory_manager";
    t.function.parameters = nlohmann::json::parse(
        R"({"properties":{"mode":{"type":"string"},"instruction":{"type":"string"}}})");
    tools.push_back(t);
  }
  xllm_service::JsonTool sjt;
  sjt.type = "function";
  sjt.function.name = "memory_manager";
  sjt.function.parameters = tools[0].function.parameters;

  // 1. max_tokens=1 produces lone "<tool_call>" with finish_reason="length"
  {
    google::protobuf::Arena arena;
    auto parsed = xllm_service::parse_chat_output_with_xllm(
        "<tool_call>", {sjt}, "qwen4_moe", "length", "qwen3_coder", "qwen35",
        /*force_reasoning=*/false, &arena, /*suppress_reasoning_output=*/false);
    EXPECT_FALSE(parsed.invalid_tool_output);
    EXPECT_EQ(parsed.finish_reason, "length");
    EXPECT_TRUE(parsed.text.empty());
    EXPECT_FALSE(parsed.tool_calls.has_value());
  }

  // 2. Truncated mid-parameter with preceding normal text -> keep text, drop
  // incomplete call, finish_reason="length", no invalid_tool_output.
  {
    const std::string raw =
        "Let me check memory<tool_call>\n<function=memory_manager>\n"
        "<parameter=mode>\nread\n</parameter>\n<parameter=instruction>\nUncle Li";
    google::protobuf::Arena arena;
    auto parsed = xllm_service::parse_chat_output_with_xllm(
        raw, {sjt}, "qwen4_moe", "length", "qwen3_coder", "qwen35",
        /*force_reasoning=*/false, &arena, /*suppress_reasoning_output=*/false);
    EXPECT_FALSE(parsed.invalid_tool_output);
    EXPECT_EQ(parsed.finish_reason, "length");
    EXPECT_EQ(parsed.text, "Let me check memory");
    EXPECT_FALSE(parsed.tool_calls.has_value());
  }

  // 3. First call completed, second call truncated mid-parameter -> keep first
  // valid call, drop incomplete second call, finish_reason="length".
  {
    const std::string raw =
        "<tool_call>\n<function=memory_manager>\n<parameter=mode>\nread\n"
        "</parameter>\n<parameter=instruction>\nUncle Li hometown\n</parameter>\n"
        "</function>\n</tool_call>"
        "<tool_call>\n<function=memory_manager>\n<parameter=mode>\nread";
    google::protobuf::Arena arena;
    auto parsed = xllm_service::parse_chat_output_with_xllm(
        raw, {sjt}, "qwen4_moe", "length", "qwen3_coder", "qwen35",
        /*force_reasoning=*/false, &arena, /*suppress_reasoning_output=*/false);
    EXPECT_FALSE(parsed.invalid_tool_output);
    EXPECT_EQ(parsed.finish_reason, "length");
    ASSERT_TRUE(parsed.tool_calls.has_value());
    ASSERT_EQ(parsed.tool_calls->size(), 1);
    EXPECT_EQ((*parsed.tool_calls)[0].function().name(), "memory_manager");
  }

  // 4. Same unclosed <tool_call> under finish_reason="stop" MUST still reject!
  {
    google::protobuf::Arena arena;
    auto parsed = xllm_service::parse_chat_output_with_xllm(
        "<tool_call>", {sjt}, "qwen4_moe", "stop", "qwen3_coder", "qwen35",
        /*force_reasoning=*/false, &arena, /*suppress_reasoning_output=*/false);
    EXPECT_TRUE(parsed.invalid_tool_output);
  }

  // 5. Undeclared tool name MUST still reject even under finish_reason="length"!
  {
    google::protobuf::Arena arena;
    auto parsed = xllm_service::parse_chat_output_with_xllm(
        "<tool_call>\n<function=undeclared_tool>\n<parameter=x>\n1",
        {sjt}, "qwen4_moe", "length", "qwen3_coder", "qwen35",
        /*force_reasoning=*/false, &arena, /*suppress_reasoning_output=*/false);
    EXPECT_TRUE(parsed.invalid_tool_output);
  }

  // 6. Streaming detector: allow_truncated=true + accept_length_truncation
  // leaves detector clean for subsequent usage-only final frame.
  {
    Qwen3CoderDetector stream;
    auto d1 = stream.parse_streaming_increment("<tool_call>", tools);
    EXPECT_FALSE(stream.invalid_tool_output(false));
    EXPECT_TRUE(stream.invalid_tool_output(true, /*allow_truncated=*/false));
    EXPECT_FALSE(stream.invalid_tool_output(true, /*allow_truncated=*/true));
    stream.accept_length_truncation();
    EXPECT_FALSE(stream.invalid_tool_output(true, /*allow_truncated=*/false));
    EXPECT_TRUE(stream.finish_preserved_text().empty());
  }

  // 7. End-to-end streaming max_tokens=1 ("<tool_call>" + finish_reason="length")
  // commits HTTP 200 SSE with finish_reason="length" and [DONE] (no empty_response 500).
  {
    GuardRequest req(/*stream=*/true);
    xllm_service::llm::RequestOutput out1;
    out1.finished = false;
    {
      auto& seq = out1.outputs.emplace_back();
      seq.index = 0;
      seq.text = "<tool_call>";
      seq.finish_reason = "length";
    }
    EXPECT_TRUE(req.handler.send_delta_to_client(
        req.call, true, 0, "Qwen4", out1, req.state));
    xllm_service::llm::RequestOutput out2;
    out2.finished = true;
    out2.usage = xllm_service::llm::Usage{10, 1, 11};
    EXPECT_TRUE(req.handler.send_delta_to_client(
        req.call, true, 0, "Qwen4", out2, req.state));
    EXPECT_EQ(req.controller.http_response().status_code(), 200);
    EXPECT_NE(req.sink->wire.find("\"finish_reason\":\"length\""), std::string::npos);
    EXPECT_NE(req.sink->wire.find("data: [DONE]"), std::string::npos);
    EXPECT_EQ(req.sink->wire.find("<tool_call>"), std::string::npos);
    EXPECT_EQ(req.sink->wire.find("\"error\""), std::string::npos);
  }
}

TEST(Qwen4ToolDetector, HonorsPatchedTemplateDefaultEffort) {
  const std::string patched_else_off =
      "{%- set enable_thinking = enable_thinking | default(none) -%}\n"
      "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n"
      "{%- if enable_thinking is none -%}\n"
      "    {%- set effort = reasoning_effort if reasoning_effort is not none else 'off' -%}\n"
      "{%- endif -%}\n";
  EXPECT_EQ(xllm_service::qwen4_detail::detect_default_reasoning_effort(patched_else_off), "off");

  const std::string patched_default_false =
      "{%- set enable_thinking = enable_thinking | default(false) -%}\n"
      "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n";
  EXPECT_EQ(xllm_service::qwen4_detail::detect_default_reasoning_effort(patched_default_false), "off");

  const std::string patched_effort_low =
      "{%- set enable_thinking = enable_thinking | default(none) -%}\n"
      "{%- set reasoning_effort = reasoning_effort | default('low') -%}\n";
  EXPECT_EQ(xllm_service::qwen4_detail::detect_default_reasoning_effort(patched_effort_low), "low");

  const std::string official_high =
      "{%- set enable_thinking = enable_thinking | default(none) -%}\n"
      "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n"
      "{%- if enable_thinking is none -%}\n"
      "    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n"
      "{%- endif -%}\n";
  EXPECT_EQ(xllm_service::qwen4_detail::detect_default_reasoning_effort(official_high), "high");

  // build_qwen4_segments uses default_effort="off" when kwargs omitted,
  // and still lets explicit enable_thinking=true override to "high".
  xllm_service::ChatMessages msgs;
  msgs.emplace_back("user", std::string("hello"));
  auto off_segs = xllm_service::qwen4_detail::build_qwen4_segments(
      msgs, {}, nlohmann::ordered_json::object(), true, "off");
  ASSERT_TRUE(off_segs.has_value());
  const std::string off_text = xllm_service::qwen4_detail::join_segments_text(*off_segs);
  EXPECT_NE(off_text.find("Reasoning effort is set to off."), std::string::npos);
  EXPECT_TRUE(off_text.ends_with("<think></think>"));

  auto on_segs = xllm_service::qwen4_detail::build_qwen4_segments(
      msgs, {}, nlohmann::ordered_json({{"enable_thinking", true}}), true, "off");
  ASSERT_TRUE(on_segs.has_value());
  const std::string on_text = xllm_service::qwen4_detail::join_segments_text(*on_segs);
  EXPECT_NE(on_text.find("Reasoning effort is set to high."), std::string::npos);
  EXPECT_TRUE(on_text.ends_with("<think>"));

  // get_enable_thinking_from_request respects default_enable_thinking=false
  // when kwargs omit thinking controls, and lets explicit kwargs override it.
  EXPECT_FALSE(xllm_service::get_enable_thinking_from_request(
      nlohmann::json::object(), "qwen35", /*default_enable_thinking=*/false));
  EXPECT_TRUE(xllm_service::get_enable_thinking_from_request(
      nlohmann::json({{"enable_thinking", true}}), "qwen35",
      /*default_enable_thinking=*/false));
  EXPECT_TRUE(xllm_service::get_enable_thinking_from_request(
      nlohmann::json({{"reasoning_effort", "high"}}), "qwen35",
      /*default_enable_thinking=*/false));
}
