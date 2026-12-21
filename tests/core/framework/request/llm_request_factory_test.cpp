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

#include "framework/request/llm_request_factory.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "common/options.h"
#include "common/rate_limiter.h"
#include "core/common/message.h"
#include "core/common/types.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/xgrammar_machine.h"
#include "core/framework/observability/request_observation_collector.h"
#include "core/platform/platform.h"
#include "framework/chat_template/chat_template.h"
#include "framework/model/model_args.h"
#include "framework/request/request_output.h"
#include "framework/request/request_params.h"
#include "framework/tokenizer/tokenizer.h"

namespace xllm {
namespace {

// Deterministic tokenizer used for factory tests. It encodes each character to
// a token id inside the vocabulary range, and can be told to fail encoding of
// any text containing the marker "FAIL" so stop-sequence encode errors can be
// exercised independently of prompt encoding.
class FakeTokenizer final : public Tokenizer {
 public:
  explicit FakeTokenizer(int32_t vocab_size) : vocab_size_(vocab_size) {}

  bool encode(const std::string_view& text,
              std::vector<int32_t>* ids,
              bool /*add_special_tokens*/ = true) const override {
    if (text.find("FAIL") != std::string_view::npos) {
      return false;
    }
    ids->clear();
    for (const char c : text) {
      ids->push_back(static_cast<int32_t>(static_cast<unsigned char>(c)) %
                     vocab_size_);
    }
    if (ids->empty() && !empty_encodes_to_nothing_) {
      ids->push_back(1);
    }
    return true;
  }

  // Lets a test observe the production behavior of an empty stop entry, whose
  // tokenizer encodes "" to no tokens at all (the default here keeps one token
  // so empty-prompt paths stay unchanged).
  void set_empty_encodes_to_nothing(bool value) {
    empty_encodes_to_nothing_ = value;
  }

  size_t vocab_size() const override {
    return static_cast<size_t>(vocab_size_);
  }

  // Non-empty, deterministic pieces so the builtin JSON-object grammar can be
  // built for structured-output tests. Only spelling is synthetic.
  std::string decode_token(int32_t id) const override {
    if (id < 0) {
      return {};
    }
    return std::string(1, static_cast<char>('a' + (id % 26)));
  }

  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<FakeTokenizer>(*this);
  }

  bool get_constraint_vocab(std::vector<std::string>* pieces) const override {
    pieces->assign(static_cast<size_t>(vocab_size_), std::string());
    // Only byte-range ids that exist in this vocabulary may be filled: a
    // vocabulary smaller than 256 must not write past the vector.
    const int32_t byte_ids = std::min<int32_t>(vocab_size_, 256);
    for (int32_t id = 0; id < byte_ids; ++id) {
      (*pieces)[id] = std::string(1, static_cast<char>(id));
    }
    return true;
  }

 private:
  int32_t vocab_size_ = 1000;
  bool empty_encodes_to_nothing_ = false;
};

// Chat template that renders to a fixed prompt, or reports failure when
// configured to, so the message overload's error path can be tested without a
// real Jinja template.
class FakeChatTemplate final : public ChatTemplate {
 public:
  std::optional<std::string> apply(
      const ChatMessages& messages) const override {
    return apply(messages, {}, nlohmann::ordered_json::object());
  }

  std::optional<std::string> apply(
      const ChatMessages& /*messages*/,
      const std::vector<xllm::JsonTool>& /*json_tools*/,
      const nlohmann::ordered_json& /*chat_template_kwargs*/) const override {
    if (!succeed_) {
      return std::nullopt;
    }
    return rendered_prompt_;
  }

  void set_succeed(bool succeed) { succeed_ = succeed; }

 private:
  bool succeed_ = true;
  std::string rendered_prompt_ = "rendered prompt";
};

// Records the last error surfaced through the OutputCallback.
struct CallbackCapture {
  bool called = false;
  std::optional<Status> status;
  std::string service_request_id;
  std::string target_xservice_addr;
};

// Restores a process-global config field on scope exit, so one case's toggles
// cannot leak into the next one.
template <typename T>
class ScopedConfigValue final {
 public:
  ScopedConfigValue(T& field, T value) : field_(field), previous_(field) {
    field_ = std::move(value);
  }
  ~ScopedConfigValue() { field_ = std::move(previous_); }
  ScopedConfigValue(const ScopedConfigValue&) = delete;
  ScopedConfigValue& operator=(const ScopedConfigValue&) = delete;

 private:
  T& field_;
  T previous_;
};

OutputCallback make_capture_callback(CallbackCapture* capture) {
  return [capture](RequestOutput output) {
    capture->called = true;
    capture->status = output.status;
    capture->service_request_id = output.service_request_id;
    capture->target_xservice_addr = output.target_xservice_addr;
    return false;
  };
}

class LLMRequestFactoryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    previous_backend_ =
        ServiceConfig::get_instance().structured_output_backend();
    ModelConfig& model_config = ModelConfig::get_instance();
    original_enable_qwen3_reranker_ = model_config.enable_qwen3_reranker();
    model_config.enable_qwen3_reranker(false);
    // Simulate the caller (service entry) having acquired a rate-limit slot.
    rate_limiter_.is_limited();
    ASSERT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
  }

  void TearDown() override {
    ServiceConfig::get_instance().structured_output_backend(previous_backend_);
    ModelConfig::get_instance().enable_qwen3_reranker(
        original_enable_qwen3_reranker_);
  }

  std::unique_ptr<LLMRequestFactory> make_factory(
      int32_t vocab_size = 1000,
      int32_t max_position = 2048,
      std::string task = "generate",
      int64_t model_vocab_size = 0) {
    tokenizer_ = std::make_unique<FakeTokenizer>(vocab_size);
    chat_template_ = std::make_unique<FakeChatTemplate>();
    model_args_.vocab_size(model_vocab_size > 0 ? model_vocab_size : vocab_size)
        .max_position_embeddings(max_position)
        .eos_token_id(-1);
    // enable_chunked_prefill defaults true; keep it so the prompt length limit
    // is exactly max_position_embeddings.
    options_.enable_service_routing(false).num_speculative_tokens(0);
    if (ServiceConfig::get_instance().structured_output_mode() !=
        StructuredOutputMode::BUILTIN) {
      model_args_.eos_token_id(256);
    }
    return std::make_unique<LLMRequestFactory>(
        tokenizer_.get(),
        chat_template_.get(),
        &model_args_,
        &options_,
        &rate_limiter_,
        std::move(task),
        [](const std::vector<RequestOutput>&) { return std::vector<bool>{}; });
  }

  std::shared_ptr<Request> make_request(LLMRequestFactory& factory,
                                        const RequestParams& sp,
                                        CallbackCapture& capture,
                                        std::string prompt = "hello") {
    return factory.create(
        std::move(prompt), {}, sp, {}, make_capture_callback(&capture));
  }

  std::unique_ptr<FakeTokenizer> tokenizer_;
  std::unique_ptr<FakeChatTemplate> chat_template_;
  ModelArgs model_args_;
  Options options_;
  RateLimiter rate_limiter_;
  bool original_enable_qwen3_reranker_ = false;
  std::string previous_backend_;
};

#if defined(USE_XGRAMMAR)
TEST_F(LLMRequestFactoryTest, XGrammarFailureIsIsolatedAndPreservesTokens) {
  ServiceConfig::get_instance().structured_output_backend("xgrammar");
  auto factory = make_factory(/*vocab_size=*/256,
                              /*max_position=*/2048,
                              /*task=*/"generate",
                              /*model_vocab_size=*/288);
  RequestParams sp;
  sp.max_tokens = 16;
  sp.response_format = ResponseFormatType::REGEX;
  sp.response_format_regex = "yes";
  CallbackCapture capture;
  auto healthy = make_request(*factory, sp, capture);
  ASSERT_NE(healthy, nullptr);
  {
    rate_limiter_.is_limited();
    auto failed = make_request(*factory, sp, capture);
    ASSERT_NE(failed, nullptr);
    Sequence& sequence = *failed->sequences().front();
    sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
    sequence.append_token('y');
    const size_t num_tokens = sequence.num_tokens();
    sequence.append_token('x');
    EXPECT_TRUE(failed->finished());
    EXPECT_EQ(sequence.num_tokens(), num_tokens);
    const RequestOutput output = failed->generate_output(*tokenizer_);
    ASSERT_TRUE(output.status.has_value());
    EXPECT_TRUE(output.outputs.empty());
  }
  Sequence& sequence = *healthy->sequences().front();
  sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
  for (const int32_t token_id :
       {int32_t{'y'}, int32_t{'e'}, int32_t{'s'}, 256}) {
    sequence.append_token(token_id);
  }
  EXPECT_FALSE(healthy->error_status().has_value());
  EXPECT_TRUE(healthy->finished());
}

TEST_F(LLMRequestFactoryTest, XGrammarRejectsInvalidGrammarAndRequestModes) {
  ServiceConfig::get_instance().structured_output_backend("xgrammar");
  auto factory = make_factory();
  for (int32_t mode = 0; mode < 5; ++mode) {
    RequestParams sp;
    sp.response_format = ResponseFormatType::REGEX;
    sp.response_format_regex = mode == 0 ? "[" : "yes";
    sp.beam_width = mode == 1 ? 2 : 0;
    sp.is_sample_request = mode == 2;
    sp.ignore_eos = mode == 3;
    if (mode == 4) {
      sp.stop_token_ids = std::vector<int32_t>{257};
    }
    CallbackCapture capture;
    EXPECT_EQ(make_request(*factory, sp, capture, "FAIL"), nullptr);
    ASSERT_TRUE(capture.status.has_value());
    EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(capture.status->param(), "response_format");
    EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
    rate_limiter_.is_limited();
  }
  RequestParams plain;
  plain.ignore_eos = true;
  CallbackCapture capture;
  EXPECT_NE(make_request(*factory, plain, capture), nullptr);
  EXPECT_FALSE(capture.called);
}

TEST_F(LLMRequestFactoryTest, XGrammarEbnfHealthyPathAndRejections) {
  ServiceConfig::get_instance().structured_output_backend("xgrammar");
  auto factory = make_factory(/*vocab_size=*/256,
                              /*max_position=*/2048,
                              /*task=*/"generate",
                              /*model_vocab_size=*/288);
  // Healthy grammar: mirrors the regex fixture's "yes" acceptance path.
  // Scoped: the rate-limit slot is released by the request's destructor,
  // not by finish, so the request must be gone before the count below.
  {
    RequestParams healthy_sp;
    healthy_sp.max_tokens = 16;
    healthy_sp.response_format = ResponseFormatType::EBNF;
    healthy_sp.response_format_ebnf = "root ::= \"yes\"";
    CallbackCapture healthy_capture;
    auto healthy = make_request(*factory, healthy_sp, healthy_capture);
    ASSERT_NE(healthy, nullptr);
    Sequence& sequence = *healthy->sequences().front();
    sequence.kv_state().set_kv_cache_tokens_num(sequence.num_prompt_tokens());
    for (const int32_t token_id :
         {int32_t{'y'}, int32_t{'e'}, int32_t{'s'}, 256}) {
      sequence.append_token(token_id);
    }
    EXPECT_FALSE(healthy->error_status().has_value());
    EXPECT_TRUE(healthy->finished());
  }

  // Syntax error: the EBNF parser rejects the unbalanced bracket.
  RequestParams syntax_sp;
  syntax_sp.response_format = ResponseFormatType::EBNF;
  syntax_sp.response_format_ebnf = "root ::= [";
  CallbackCapture syntax_capture;
  rate_limiter_.is_limited();
  EXPECT_EQ(make_request(*factory, syntax_sp, syntax_capture, "FAIL"), nullptr);
  ASSERT_TRUE(syntax_capture.status.has_value());
  EXPECT_EQ(syntax_capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(syntax_capture.status->param(), "response_format");
  // Pin the exception path: the "Failed to initialize" prefix is constructed
  // only in compile_ebnf's catch block, so its presence proves the EBNF
  // parse error was caught as a std::runtime_error-family exception and
  // converted to a request error rather than escaping the compile call.
  EXPECT_NE(syntax_capture.status->message().find(
                "Failed to initialize XGrammar constraint"),
            std::string::npos);

  // Dead grammar: a self-referential root admits no token, so the
  // compile-time probe rejects the request instead of letting decode stall
  // on an all-deny mask.
  RequestParams dead_sp;
  dead_sp.response_format = ResponseFormatType::EBNF;
  dead_sp.response_format_ebnf = "root ::= root";
  CallbackCapture dead_capture;
  rate_limiter_.is_limited();
  EXPECT_EQ(make_request(*factory, dead_sp, dead_capture, "FAIL"), nullptr);
  ASSERT_TRUE(dead_capture.status.has_value());
  EXPECT_EQ(dead_capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(dead_capture.status->param(), "response_format");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
  rate_limiter_.is_limited();
}

#endif

// Eagle3 drafts with a reduced vocabulary; the target-vocabulary constraint
// mask would abort the sampler on the draft logits, so reject the request.
TEST_F(LLMRequestFactoryTest, RejectsConstraintWithUnsupportedSpeculative) {
  ServiceConfig::get_instance().structured_output_backend("xgrammar");
  auto factory = make_factory(/*vocab_size=*/256,
                              /*max_position=*/2048,
                              /*task=*/"generate",
                              /*model_vocab_size=*/288);
  options_.num_speculative_tokens(2);
  options_.speculative_algorithm("Eagle3");
  RequestParams sp;
  sp.max_tokens = 16;
  sp.response_format = ResponseFormatType::REGEX;
  sp.response_format_regex = "yes";

  CallbackCapture capture;
  EXPECT_EQ(make_request(*factory, sp, capture, "x"), nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->param(), "response_format");
  EXPECT_NE(capture.status->message().find("speculative algorithm"),
            std::string::npos);
  EXPECT_NE(capture.status->message().find("response_format=regex"),
            std::string::npos);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);

  // MTP drives the constraint channel and stays supported.
  rate_limiter_.is_limited();
  options_.speculative_algorithm("MTP");
  CallbackCapture mtp_capture;
  EXPECT_NE(make_request(*factory, sp, mtp_capture, "x"), nullptr);
  EXPECT_FALSE(mtp_capture.called);
}

// The admission rule runs before the backend split: builtin json_object also
// rides the unified constraint channel (install_filter_bitmask), so Eagle3's
// reduced-vocab draft mask must be rejected there too, not just for xgrammar
// formats.
TEST_F(LLMRequestFactoryTest,
       RejectsBuiltinJsonObjectWithUnsupportedSpeculative) {
  ServiceConfig::get_instance().structured_output_backend("builtin");
  auto factory = make_factory();
  options_.num_speculative_tokens(2);
  options_.speculative_algorithm("Eagle3");
  RequestParams sp;
  sp.max_tokens = 16;
  sp.response_format = ResponseFormatType::JSON_OBJECT;

  CallbackCapture capture;
  EXPECT_EQ(make_request(*factory, sp, capture, "x"), nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->param(), "response_format");
  EXPECT_NE(capture.status->message().find("speculative algorithm"),
            std::string::npos);
  EXPECT_NE(capture.status->message().find("response_format=json_object"),
            std::string::npos);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);

  // MTP drives the constraint channel and keeps builtin json_object supported.
  rate_limiter_.is_limited();
  options_.speculative_algorithm("MTP");
  CallbackCapture mtp_capture;
  EXPECT_NE(make_request(*factory, sp, mtp_capture, "x"), nullptr);
  EXPECT_FALSE(mtp_capture.called);
}

TEST_F(LLMRequestFactoryTest, DirectTokenLookupValidatesIdsAndSingleStep) {
  auto factory = make_factory();
  for (int32_t mode : {0, 1, 2, 3, 4}) {
    RequestParams sp;
    sp.max_tokens = mode == 3 ? 2 : 1;
    sp.logprob_token_ids = mode == 0   ? std::vector<int32_t>{-1}
                           : mode == 1 ? std::vector<int32_t>{1, 1}
                                       : std::vector<int32_t>{1000};
    if (mode == 3 || mode == 4) {
      sp.logprob_token_ids = {1};
    }
    sp.streaming = mode == 4;
    CallbackCapture capture;
    EXPECT_EQ(make_request(*factory, sp, capture), nullptr);
    ASSERT_TRUE(capture.status.has_value());
    EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
    if (mode < 4) {
      rate_limiter_.is_limited();
    }
  }
}

TEST_F(LLMRequestFactoryTest, TokenLookupRejectsUnsupportedSpeculativeDecoder) {
  auto factory = make_factory();
  options_.num_speculative_tokens(1);
  RequestParams sp;
  sp.max_tokens = 1;
  sp.logprob_token_ids = {1};
  CallbackCapture capture;
  EXPECT_EQ(make_request(*factory, sp, capture), nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_NE(capture.status->message().find("speculative decoding"),
            std::string::npos);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RerankerRejectsLogprobTokenIdsBeforeEncoding) {
  auto factory = make_factory();
  ModelConfig::get_instance().enable_qwen3_reranker(true);
  RequestParams sp;
  sp.logprob_token_ids = {1};
  sp.service_request_id = "reranker-completion";
  sp.source_xservice_addr = "source-service";
  CallbackCapture capture;

  auto request = factory->create(/*prompt=*/"FAIL",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(capture.status->message().find("enable_qwen3_reranker"),
            std::string::npos);
  EXPECT_EQ(capture.service_request_id, sp.service_request_id);
  EXPECT_EQ(capture.target_xservice_addr, sp.source_xservice_addr);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RerankerRejectsChatLogprobTokenIds) {
  auto factory = make_factory();
  ModelConfig::get_instance().enable_qwen3_reranker(true);
  RequestParams sp;
  sp.logprob_token_ids = {1};
  CallbackCapture capture;

  auto request = factory->create(/*messages=*/std::vector<Message>{},
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(capture.status->message().find("enable_qwen3_reranker"),
            std::string::npos);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RerankerAcceptsRequestsWithoutLogprobTokenIds) {
  auto factory = make_factory();
  ModelConfig::get_instance().enable_qwen3_reranker(true);
  RequestParams sp;
  sp.max_tokens = 1;
  CallbackCapture capture;

  auto request = factory->create(/*prompt=*/"rerank this prompt",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
}

TEST_F(LLMRequestFactoryTest, JevRejectsMissingLogprobTokenIds) {
  auto factory = make_factory();
  model_args_.jev_prompt_attention("bidirectional");
  RequestParams sp;
  sp.max_tokens = 1;
  CallbackCapture capture;

  auto request = factory->create(/*prompt=*/"answer<think>\n\n</think>\n\n",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, JevRejectsStreamingEvenWhenBestOfDisablesIt) {
  auto factory = make_factory();
  model_args_.jev_prompt_attention("bidirectional");
  RequestParams sp;
  sp.max_tokens = 1;
  sp.best_of = 2;
  sp.stream_requested = true;
  sp.logprob_token_ids = {1};
  CallbackCapture capture;

  auto request = factory->create(/*prompt=*/"answer<think>\n\n</think>\n\n",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, JevComparesEncodedTokenSuffixNotPromptText) {
  auto factory = make_factory();
  model_args_.jev_prompt_attention("bidirectional");
  RequestParams sp;
  sp.max_tokens = 1;
  sp.logprob_token_ids = {1};
  CallbackCapture capture;

  auto request =
      factory->create(/*prompt=*/"answer<think>\n\n</think>\n\n",
                      /*prompt_tokens=*/std::vector<int32_t>{1, 2, 3},
                      sp,
                      /*call=*/std::nullopt,
                      make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(
      capture.status->message(),
      "Bidirectional Jev prompt does not match the required token suffix");
  EXPECT_EQ(capture.status->message().find("<think>"), std::string::npos);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, JevAcceptsEncodedCompletionSuffix) {
  auto factory = make_factory();
  model_args_.jev_prompt_attention("bidirectional");
  RequestParams sp;
  sp.request_id = "jev-completion";
  sp.max_tokens = 1;
  sp.logprob_token_ids = {1};
  CallbackCapture capture;

  auto request = factory->create(/*prompt=*/"answer<think>\n\n</think>\n\n",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_FALSE(request->state().sampling_param.logprobs);
  EXPECT_EQ(request->state().sampling_param.top_logprobs, 0);
  EXPECT_EQ(request->state().sampling_param.logprob_token_ids,
            (std::vector<int32_t>{1}));
}

TEST_F(LLMRequestFactoryTest, JevRejectsChatBeforeRendering) {
  auto factory = make_factory();
  model_args_.jev_prompt_attention("bidirectional");
  RequestParams sp;
  sp.max_tokens = 1;
  sp.logprob_token_ids = {1};
  CallbackCapture capture;

  auto request = factory->create(/*messages=*/std::vector<Message>{},
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RejectsEmptyPromptAndReleasesRateLimitSlot) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;

  auto request = factory->create(/*prompt=*/"",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.called);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(), "Prompt is empty");
  // The factory must release the rate-limit slot on every early return.
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, FailsWhenPromptEncodingFails) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;

  auto request = factory->create(/*prompt=*/"please FAIL here",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(), "Failed to encode prompt");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, PrefillPhaseTimingPreservesRoutedTokens) {
  options_.instance_role(InstanceRole::PREFILL);
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  sp.request_id = "prefill-phases";
  sp.max_tokens = 16;
  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.set_trace_level(3);
  context.mutable_correlation()->set_request_uid("phase-uid");
  sp.observation = RequestObservationCollector::resolve(context, nullptr);
  const std::vector<int32_t> tokens{1, 2};
  auto request = factory->create(
      "hello", tokens, sp, std::nullopt, make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  ASSERT_TRUE(request->observation_context());
  EXPECT_EQ(request->observation_context()->correlation().request_uid(),
            "phase-uid");
  EXPECT_FALSE(request->observation_context()->return_trace());
  EXPECT_FALSE(request->snapshot_engine_trace());
  ASSERT_FALSE(request->sequences().empty());
  EXPECT_EQ(request->sequences().front()->num_prompt_tokens(), tokens.size());
  EXPECT_FALSE(capture.called);
}

TEST_F(LLMRequestFactoryTest, TokenizesTextWhenRoutedTokensAreEmpty) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  sp.request_id = "routed-text";
  sp.max_tokens = 16;

  auto request = factory->create(/*prompt=*/"hello",
                                 /*prompt_tokens=*/std::vector<int32_t>{},
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

TEST_F(LLMRequestFactoryTest, RejectsEmptyTextWithEmptyRoutedTokens) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;

  auto request = factory->create(/*prompt=*/"",
                                 /*prompt_tokens=*/std::vector<int32_t>{},
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(), "Prompt is empty");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RejectsPromptTokensOutOfVocabulary) {
  auto factory = make_factory(/*vocab_size=*/100);
  CallbackCapture capture;
  RequestParams sp;

  auto request = factory->create(/*prompt=*/"",
                                 /*prompt_tokens=*/std::vector<int>{5, 200},
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(capture.status->message().find("out of vocabulary range"),
            std::string::npos);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, RejectsPromptLongerThanContext) {
  auto factory = make_factory(/*vocab_size=*/1000, /*max_position=*/8);
  CallbackCapture capture;
  RequestParams sp;
  sp.service_request_id = "service-req";
  sp.source_xservice_addr = "service-address";

  auto request = factory->create(
      /*prompt=*/"",
      /*prompt_tokens=*/std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8},
      sp,
      /*call=*/std::nullopt,
      make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(), "Prompt is too long");
  EXPECT_EQ(capture.status->reason(), FailureReason::PROMPT_TOO_LONG);
  EXPECT_EQ(capture.service_request_id, sp.service_request_id);
  EXPECT_EQ(capture.target_xservice_addr, sp.source_xservice_addr);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, SampleSlotsRespectSwaCompactionWindow) {
  if (!Platform::is_mlu() && !Platform::is_npu()) {
    GTEST_SKIP() << "SWA compaction requires native MLU or Python NPU";
  }
  auto& config = ModelConfig::get_instance();
  ScopedConfigValue<bool> replay(config.enable_swa_bounded_replay(), true);
  ScopedConfigValue<std::string> impl(config.model_impl(),
                                      Platform::is_npu() ? "python" : "native");
  model_args_.model_type("deepseek_v41").window_size(128);
  auto factory = make_factory();
  RequestParams sp;
  sp.is_sample_request = true;
  sp.sample_slots = {{.request_id = "sample", .token_position = 1}};
  const std::string prompt(129, 'a');

  CallbackCapture rejected;
  EXPECT_EQ(make_request(*factory, sp, rejected, prompt), nullptr);
  ASSERT_TRUE(rejected.status.has_value());
  EXPECT_EQ(rejected.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(rejected.status->message().find("SWA bounded replay"),
            std::string::npos);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);

  ASSERT_FALSE(rate_limiter_.is_limited());
  CallbackCapture at_window;
  EXPECT_NE(make_request(*factory, sp, at_window, prompt.substr(0, 128)),
            nullptr);
  EXPECT_FALSE(at_window.called);

  // Slot 2 reads row 1, the first retained row of the 129-token prompt.
  sp.sample_slots.front().token_position = 2;
  ASSERT_FALSE(rate_limiter_.is_limited());
  CallbackCapture retained;
  EXPECT_NE(make_request(*factory, sp, retained, prompt), nullptr);
  EXPECT_FALSE(retained.called);

  // The flag alone must not restrict an implementation without compaction.
  sp.sample_slots.front().token_position = 1;
  config.model_impl("python_v2");
  ASSERT_FALSE(rate_limiter_.is_limited());
  CallbackCapture untrimmed;
  EXPECT_NE(make_request(*factory, sp, untrimmed, prompt), nullptr);
  EXPECT_FALSE(untrimmed.called);
}

TEST_F(LLMRequestFactoryTest, FailsWhenStopSequenceEncodingFails) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  sp.stop = std::vector<std::string>{"FAIL-STOP"};

  auto request = factory->create(/*prompt=*/"hello world",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->message(), "Failed to encode stop sequence");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest,
       CreatesRequestForValidPromptAndKeepsRateLimitSlot) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  sp.timing = std::make_shared<RequestTiming>();
  sp.request_id = "req-1";
  sp.max_tokens = 16;

  auto request = factory->create(/*prompt=*/"hello world",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_EQ(request->state().timing, sp.timing);
  EXPECT_EQ(request->sequences().front()->request_timing(), sp.timing);
  EXPECT_FALSE(capture.called);
  // On success the slot stays held; it is later released when the request is
  // completed/destroyed by the scheduler, not by the factory.
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

// verify_params only knows the model-agnostic 2000 cap; the factory knows the
// vocabulary. A top-k above it would throw inside the sampler and, since the
// batch uses max(top_logprobs), take every request in the batch down with it.
TEST_F(LLMRequestFactoryTest, RejectsTopLogprobsAboveVocabulary) {
  auto factory = make_factory(/*vocab_size=*/1000);
  CallbackCapture capture;
  RequestParams sp;
  sp.max_tokens = 16;
  sp.beam_width = 4;
  sp.logprobs = false;
  // Under the 2000 cap, so it passes verify_params, but above the vocabulary.
  sp.top_logprobs = 1500;

  auto request = factory->create(/*prompt=*/"hello world",
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(capture.status->message().find("top_logprobs (1500)"),
            std::string::npos);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, MessageOverloadFailsWhenTemplateRejects) {
  auto factory = make_factory();
  chat_template_->set_succeed(false);
  CallbackCapture capture;
  RequestParams sp;
  std::vector<Message> messages;
  messages.emplace_back("user", std::string("hi"));

  auto request = factory->create(messages,
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->message(),
            "Failed to construct prompt from messages");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

RequestParams traced_params() {
  RequestParams sp;
  sp.request_id = "frontend-timing";
  sp.max_tokens = 16;
  proto::RequestObservationContext context;
  context.set_schema_version(1);
  context.set_trace_level(1);
  context.set_return_trace(true);
  context.mutable_correlation()->set_request_uid("frontend-uid");
  sp.observation = RequestObservationCollector::resolve(context, nullptr);
  return sp;
}

TEST_F(LLMRequestFactoryTest, ChatTraceIncludesLocalFrontendStages) {
  auto factory = make_factory();
  CallbackCapture capture;
  ChatMessages messages;
  messages.emplace_back("user", std::string("hi"));
  auto request = factory->create(messages,
                                 std::nullopt,
                                 traced_params(),
                                 std::nullopt,
                                 make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  const auto trace = request->snapshot_engine_trace();
  ASSERT_TRUE(trace);
  const auto& timing = trace->timing_summary();
  ASSERT_TRUE(timing.has_chat_template_wait_ms());
  EXPECT_DOUBLE_EQ(timing.chat_template_wait_ms(), 0.0);
  ASSERT_TRUE(timing.has_chat_template_render_ms());
  EXPECT_GE(timing.chat_template_render_ms(), 0.0);
  ASSERT_TRUE(timing.has_tokenizer_encode_ms());
  EXPECT_GE(timing.tokenizer_encode_ms(), 0.0);
}

TEST_F(LLMRequestFactoryTest, TextTraceIncludesOnlyEncoding) {
  auto factory = make_factory();
  CallbackCapture capture;
  auto request = factory->create("hello",
                                 std::vector<int>{},
                                 traced_params(),
                                 std::nullopt,
                                 make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  const auto trace = request->snapshot_engine_trace();
  ASSERT_TRUE(trace);
  const auto& timing = trace->timing_summary();
  EXPECT_FALSE(timing.has_chat_template_wait_ms());
  EXPECT_FALSE(timing.has_chat_template_render_ms());
  EXPECT_TRUE(timing.has_tokenizer_encode_ms());
}

TEST_F(LLMRequestFactoryTest, RoutedTokensSkipFrontendTiming) {
  auto factory = make_factory();
  CallbackCapture capture;
  auto request = factory->create("hello",
                                 std::vector<int>{1, 2},
                                 traced_params(),
                                 std::nullopt,
                                 make_capture_callback(&capture));
  ASSERT_NE(request, nullptr);
  const auto trace = request->snapshot_engine_trace();
  ASSERT_TRUE(trace);
  const auto& timing = trace->timing_summary();
  EXPECT_FALSE(timing.has_chat_template_wait_ms());
  EXPECT_FALSE(timing.has_chat_template_render_ms());
  EXPECT_FALSE(timing.has_tokenizer_encode_ms());
}

TEST_F(LLMRequestFactoryTest, MessageOverloadCreatesRequestOnSuccess) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  sp.request_id = "req-chat";
  sp.max_tokens = 16;
  std::vector<Message> messages;
  messages.emplace_back("user", std::string("hi"));

  auto request = factory->create(messages,
                                 /*prompt_tokens=*/std::nullopt,
                                 sp,
                                 /*call=*/std::nullopt,
                                 make_capture_callback(&capture));

  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 1);
}

}  // namespace
TEST_F(LLMRequestFactoryTest, InvalidHistoryReleasesSlot) {
  auto factory = make_factory();
  CallbackCapture capture;
  RequestParams sp;
  Message assistant("assistant", "");
  Message::ToolCall call;
  call.function.arguments = "[]";
  assistant.tool_calls = Message::ToolCallVec{call};
  auto request = factory->create(ChatMessages{assistant},
                                 std::nullopt,
                                 sp,
                                 std::nullopt,
                                 make_capture_callback(&capture));
  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->reason(), FailureReason::INVALID_PARAMETER);
  EXPECT_EQ(capture.status->param(),
            "messages[0].tool_calls[0].function.arguments");
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest, AutoServesBuiltinWhenXGrammarIsUnavailable) {
  ServiceConfig::get_instance().structured_output_backend("auto");
  ScopedConfigValue<std::string> unavailable_guard(
      ServiceConfig::get_instance().xgrammar_unavailable_reason(),
      "native topology is unsupported");
  auto factory = make_factory();
  {
    RequestParams json;
    json.response_format = ResponseFormatType::JSON_OBJECT;
    CallbackCapture capture;
    auto request = make_request(*factory, json, capture);
    ASSERT_NE(request, nullptr);
    EXPECT_NE(dynamic_cast<const BuiltinJsonConstraintMachine*>(
                  request->state().constraint_machine.get()),
              nullptr);
    EXPECT_TRUE(request->state().xgrammar_spec.empty());
  }

  for (const ResponseFormatType format : {ResponseFormatType::JSON_SCHEMA,
                                          ResponseFormatType::REGEX,
                                          ResponseFormatType::EBNF}) {
    rate_limiter_.is_limited();
    RequestParams extended;
    extended.response_format = format;
    extended.response_format_schema = R"({"type":"object"})";
    extended.response_format_regex = "yes";
    extended.response_format_ebnf = "root ::= \"yes\"";
    CallbackCapture capture;
    EXPECT_EQ(make_request(*factory, extended, capture, "FAIL"), nullptr);
    ASSERT_TRUE(capture.status.has_value());
    EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(capture.status->message().find("native topology"),
              std::string::npos);
    EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
  }
}

TEST_F(LLMRequestFactoryTest, AutoCompilerFailureStillServesBuiltin) {
  ServiceConfig::get_instance().structured_output_backend("auto");
  // XGrammar's GrammarCompiler constructor throws std::runtime_error for an
  // invalid cache capacity. This exercises the factory's exception boundary,
  // rather than only the earlier tokenizer-vocabulary validation.
  ScopedConfigValue<int64_t> cache_guard(
      ServiceConfig::get_instance().xgrammar_cache_max_memory_bytes(), -2);
  auto factory = make_factory();
  RequestParams json;
  json.response_format = ResponseFormatType::JSON_OBJECT;
  CallbackCapture json_capture;
  auto request = make_request(*factory, json, json_capture);
  ASSERT_NE(request, nullptr);
  EXPECT_NE(dynamic_cast<const BuiltinJsonConstraintMachine*>(
                request->state().constraint_machine.get()),
            nullptr);
  request.reset();
  rate_limiter_.is_limited();

  RequestParams regex;
  regex.response_format = ResponseFormatType::REGEX;
  regex.response_format_regex = "yes";
  CallbackCapture capture;
  EXPECT_EQ(make_request(*factory, regex, capture, "FAIL"), nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_FALSE(capture.status->message().empty());
}

TEST_F(LLMRequestFactoryTest, XGrammarCompilerFailureRejectsStructuredRequest) {
  ServiceConfig::get_instance().structured_output_backend("xgrammar");
  ScopedConfigValue<int64_t> cache_guard(
      ServiceConfig::get_instance().xgrammar_cache_max_memory_bytes(), -2);
  auto factory = make_factory();
  ASSERT_NE(factory, nullptr)
      << "explicit-xgrammar compiler construction failure must be nonfatal";

  RequestParams regex;
  regex.response_format = ResponseFormatType::REGEX;
  regex.response_format_regex = "yes";
  CallbackCapture capture;
  EXPECT_EQ(make_request(*factory, regex, capture, "FAIL"), nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(capture.status->param(), "response_format");
  EXPECT_FALSE(capture.status->message().empty());
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

// These cases require the optional XGrammar machine and its RTTI.
#if defined(USE_XGRAMMAR)
TEST_F(LLMRequestFactoryTest, AutoFactoryMixesBuiltinXGrammarAndPlainRequests) {
  ServiceConfig::get_instance().structured_output_backend("auto");
  ScopedConfigValue<std::string> parser_guard(
      ModelConfig::get_instance().reasoning_parser(), "");
  auto factory = make_factory();
  {
    RequestParams json;
    json.response_format = ResponseFormatType::JSON_OBJECT;
    CallbackCapture capture;
    auto request = make_request(*factory, json, capture);
    ASSERT_NE(request, nullptr);
    EXPECT_TRUE(request->state().sampling_param.json_object);
    EXPECT_NE(dynamic_cast<const BuiltinJsonConstraintMachine*>(
                  request->state().constraint_machine.get()),
              nullptr);
  }
  {
    rate_limiter_.is_limited();
    RequestParams schema;
    schema.response_format = ResponseFormatType::JSON_SCHEMA;
    schema.response_format_schema = R"({"type":"object"})";
    CallbackCapture capture;
    auto request = make_request(*factory, schema, capture);
    ASSERT_NE(request, nullptr);
    EXPECT_FALSE(request->state().sampling_param.json_object);
    EXPECT_NE(dynamic_cast<const XGrammarConstraintMachine*>(
                  request->state().constraint_machine.get()),
              nullptr);
    EXPECT_EQ(request->state().xgrammar_spec.type,
              GrammarSpec::Type::JSON_SCHEMA);
    EXPECT_EQ(request->state().xgrammar_spec.source,
              schema.response_format_schema);
    // No reasoning phase: the request keeps the plain JSON grammar and the
    // legacy single-text contract even though XGrammar is installed.
    EXPECT_FALSE(request->state().split_reasoning_body);
  }
  rate_limiter_.is_limited();
  CallbackCapture capture;
  auto plain = make_request(*factory, RequestParams{}, capture);
  ASSERT_NE(plain, nullptr);
  EXPECT_EQ(plain->state().constraint_machine, nullptr);
}

TEST_F(LLMRequestFactoryTest, XGrammarThinkingTransportsEffectiveEbnf) {
  ServiceConfig::get_instance().structured_output_backend("auto");
  ScopedConfigValue<std::string> parser_guard(
      ModelConfig::get_instance().reasoning_parser(), "qwen3");
  auto factory = make_factory();
  RequestParams schema;
  schema.response_format = ResponseFormatType::JSON_SCHEMA;
  schema.response_format_schema = R"({"type":"object"})";
  CallbackCapture capture;
  auto request = factory->create("hello",
                                 std::nullopt,
                                 schema,
                                 std::nullopt,
                                 make_capture_callback(&capture),
                                 ChatTemplateGenerationMode::REASONING);
  ASSERT_NE(request, nullptr);
  EXPECT_EQ(request->state().xgrammar_spec.type, GrammarSpec::Type::EBNF);
  EXPECT_NE(request->state().xgrammar_spec.source.find("</think>"),
            std::string::npos);
  EXPECT_NE(request->state().xgrammar_spec.source,
            schema.response_format_schema);
  // Engine-owned split contract: a compiled json_schema constraint plus an
  // explicit reasoning phase splits reasoning text from the constrained body.
  EXPECT_TRUE(request->state().split_reasoning_body);
  EXPECT_TRUE(request->state().json_reasoning_enabled);
}

TEST_F(LLMRequestFactoryTest, XGrammarCompilesWhenGenerationModeIsUnknown) {
  // Baseline parity: XGrammar routes never read the generation mode, so an
  // unrecognizable chat template must still compile the plain response
  // grammar. Only the thinking wrapper is skipped; the request must not fail.
  ServiceConfig::get_instance().structured_output_backend("auto");
  ScopedConfigValue<std::string> parser_guard(
      ModelConfig::get_instance().reasoning_parser(), "qwen3");
  auto factory = make_factory();
  RequestParams sp;
  sp.response_format = ResponseFormatType::REGEX;
  sp.response_format_regex = "yes";
  CallbackCapture capture;
  auto request = factory->create("hello",
                                 std::nullopt,
                                 sp,
                                 std::nullopt,
                                 make_capture_callback(&capture),
                                 ChatTemplateGenerationMode::UNKNOWN);
  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  EXPECT_NE(dynamic_cast<const XGrammarConstraintMachine*>(
                request->state().constraint_machine.get()),
            nullptr);
  // No thinking wrapper: the transported source is the bare response grammar.
  EXPECT_EQ(request->state().xgrammar_spec.source, "yes");
}
#endif  // defined(USE_XGRAMMAR)

TEST_F(LLMRequestFactoryTest,
       BuiltinJsonObjectStillRequiresKnownGenerationMode) {
  // The builtin json_object grammar consumes the generation mode, so this is
  // the only route that keeps the baseline rejection (and its wording).
  ServiceConfig::get_instance().structured_output_backend("builtin");
  ServiceConfig::get_instance().enable_json_object_output(true);
  auto factory = make_factory();
  RequestParams sp;
  sp.response_format = ResponseFormatType::JSON_OBJECT;
  CallbackCapture capture;
  auto request = factory->create("hello",
                                 std::nullopt,
                                 sp,
                                 std::nullopt,
                                 make_capture_callback(&capture),
                                 ChatTemplateGenerationMode::UNKNOWN);
  EXPECT_EQ(request, nullptr);
  ASSERT_TRUE(capture.status.has_value());
  EXPECT_EQ(capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(
      capture.status->message().find(
          "JSON object constraint requires a recognizable chat generation "
          "mode"),
      std::string::npos)
      << capture.status->message();
  EXPECT_EQ(rate_limiter_.get_num_concurrent_requests(), 0);
}

TEST_F(LLMRequestFactoryTest,
       BuiltinJsonObjectIgnoresTerminatorAndEmptyStopEntries) {
  // OpenAI-compatible clients routinely pass the model's own EOS in `stop`
  // (and sometimes an empty entry). Those cannot end the stream inside the
  // constrained body: the builtin machine masks the terminator set while the
  // body is incomplete, and an empty entry encodes to no tokens. Rejecting
  // them turned a valid request into a 400 with no safety benefit.
  ServiceConfig::get_instance().structured_output_backend("builtin");
  auto factory = make_factory();
  // FakeTokenizer maps 'h' (0x68) to token 104 at vocab size 1000.
  model_args_.stop_token_ids(std::unordered_set<int32_t>{104});
  tokenizer_->set_empty_encodes_to_nothing(true);

  RequestParams sp;
  sp.max_tokens = 16;
  sp.response_format = ResponseFormatType::JSON_OBJECT;
  sp.stop = std::vector<std::string>{"h", ""};

  CallbackCapture capture;
  const std::shared_ptr<Request> request =
      make_request(*factory, sp, capture, "x");
  ASSERT_NE(request, nullptr);
  EXPECT_FALSE(capture.called);
  // The empty entry must not survive into the checker: "" encodes to no
  // tokens, and an empty stop sequence would be undefined behavior on every
  // generated token.
  ASSERT_EQ(request->state().stopping_checker.get_stop_sequences().size(), 1U);
  EXPECT_EQ(request->state().stopping_checker.get_stop_sequences()[0][0], 104);

  // An entry the tokenizer cannot encode is reported here, with the
  // response_format parameter, instead of surfacing later as a generic
  // stop-sequence error.
  RequestParams unencodable = sp;
  unencodable.stop = std::vector<std::string>{"FAIL"};
  CallbackCapture unencodable_capture;
  EXPECT_EQ(make_request(*factory, unencodable, unencodable_capture, "x"),
            nullptr);
  ASSERT_TRUE(unencodable_capture.status.has_value());
  EXPECT_EQ(unencodable_capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(unencodable_capture.status->param(), "response_format");
  EXPECT_NE(unencodable_capture.status->message().find("Failed to encode stop"),
            std::string::npos)
      << unencodable_capture.status->message();

  // A real text entry beside the benign ones still rejects the request.
  RequestParams mixed = sp;
  mixed.stop = std::vector<std::string>{"h", "y"};
  CallbackCapture mixed_capture;
  EXPECT_EQ(make_request(*factory, mixed, mixed_capture, "x"), nullptr);
  ASSERT_TRUE(mixed_capture.status.has_value());
  EXPECT_EQ(mixed_capture.status->code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(mixed_capture.status->param(), "response_format");
  EXPECT_NE(mixed_capture.status->message().find("\"y\""), std::string::npos)
      << mixed_capture.status->message();

  // include_stop_str_in_output only affects visible output on the builtin
  // route; it does not compile a grammar, so it must not reject the request.
  RequestParams visible_stop = sp;
  visible_stop.include_stop_str_in_output = true;
  CallbackCapture visible_stop_capture;
  EXPECT_NE(make_request(*factory, visible_stop, visible_stop_capture, "x"),
            nullptr);
  EXPECT_FALSE(visible_stop_capture.called);

  // The strict xgrammar route must make the same empty-entry decision: an
  // empty string is dropped by the stopping checker, so it cannot truncate the
  // constrained body and must not become a 400.
  ServiceConfig::get_instance().structured_output_backend("xgrammar");
  auto xgrammar_factory = make_factory();
  tokenizer_->set_empty_encodes_to_nothing(true);
  RequestParams empty_only = sp;
  empty_only.stop = std::vector<std::string>{""};
  CallbackCapture empty_only_capture;
  const std::shared_ptr<Request> xgrammar_request =
      make_request(*xgrammar_factory, empty_only, empty_only_capture, "x");
  ASSERT_NE(xgrammar_request, nullptr);
  EXPECT_FALSE(empty_only_capture.called);
  EXPECT_TRUE(
      xgrammar_request->state().stopping_checker.get_stop_sequences().empty());
}

}  // namespace xllm
