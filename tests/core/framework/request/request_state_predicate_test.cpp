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

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "core/framework/request/request_state.h"
#include "disagg_pd.pb.h"

namespace xllm {
namespace {

// The predicate only inspects nullness, so a tagged address is enough to mark
// each constraint as installed without compiling a grammar.
template <typename T>
std::shared_ptr<const T> fake_constraint() {
  static const char tag = 0;
  return std::shared_ptr<const T>(reinterpret_cast<const T*>(&tag),
                                  [](const T*) {});
}

TEST(RequestStatePredicateTest,
     ShouldDisableResponseParsersForEachCombination) {
  struct Case {
    const char* name;
    bool xgrammar;
    bool json_object;
    bool json_reasoning;
    bool split;
    bool expected;
  };

  const Case cases[] = {
      {"unconstrained", false, false, false, false, false},
      {"xgrammar", true, false, false, false, true},
      {"json_object_without_reasoning", false, true, false, false, true},
      {"json_object_with_reasoning", false, true, true, false, false},
      {"split", false, false, false, true, true},
  };

  for (const Case& test_case : cases) {
    RequestState state;
    if (test_case.xgrammar) {
      state.xgrammar_constraint = fake_constraint<CompiledXGrammar>();
    }
    if (test_case.json_object) {
      state.json_object_grammar = fake_constraint<JsonObjectGrammar>();
    }
    state.json_reasoning_enabled = test_case.json_reasoning;
    state.split_reasoning_body = test_case.split;

    EXPECT_EQ(state.should_disable_response_parsers(), test_case.expected)
        << test_case.name;
  }
}

TEST(RequestStatePredicateTest, DisableResponseParsersPresenceSurvivesWire) {
  const auto roundtrip = [](const proto::DisaggStreamGeneration& generation) {
    std::string payload;
    EXPECT_TRUE(generation.SerializeToString(&payload));
    proto::DisaggStreamGeneration parsed;
    EXPECT_TRUE(parsed.ParseFromString(payload));
    return parsed;
  };

  // An Engine that predates the contract sends no field at all.
  proto::DisaggStreamGeneration absent;
  const proto::DisaggStreamGeneration parsed_absent = roundtrip(absent);
  EXPECT_FALSE(parsed_absent.has_disable_response_parsers());

  // An explicit false must survive as "present with value false"; the Service
  // must not mistake it for an old Engine.
  proto::DisaggStreamGeneration explicit_false;
  explicit_false.set_disable_response_parsers(false);
  const proto::DisaggStreamGeneration parsed_false = roundtrip(explicit_false);
  ASSERT_TRUE(parsed_false.has_disable_response_parsers());
  EXPECT_FALSE(parsed_false.disable_response_parsers());

  proto::DisaggStreamGeneration explicit_true;
  explicit_true.set_disable_response_parsers(true);
  const proto::DisaggStreamGeneration parsed_true = roundtrip(explicit_true);
  ASSERT_TRUE(parsed_true.has_disable_response_parsers());
  EXPECT_TRUE(parsed_true.disable_response_parsers());
}

// Decode re-derives the split decision from its own ModelConfig. When that
// configuration drifts from the prefill instance's (an unregistered
// --reasoning_parser yields no think-end marker), publishing SPLIT would
// promise a reasoning channel the local splitter cannot produce, so the
// contract must not be published at all.
TEST(RequestStatePredicateTest, SplitContractRequiresLocallyHonorableMarker) {
  const std::string marker = " response";
  const std::string empty_marker;

  EXPECT_TRUE(split_reasoning_body_available(true, true, &marker));
  EXPECT_FALSE(split_reasoning_body_available(false, true, &marker))
      << "no installed constraint";
  EXPECT_FALSE(split_reasoning_body_available(true, false, &marker))
      << "reasoning phase not explicitly enabled";
  EXPECT_FALSE(split_reasoning_body_available(true, true, nullptr))
      << "drifted reasoning_parser on the decode instance";
  EXPECT_FALSE(split_reasoning_body_available(true, true, &empty_marker))
      << "empty marker cannot drive the splitter";
}

}  // namespace
}  // namespace xllm
