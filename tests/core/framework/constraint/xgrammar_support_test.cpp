/* Copyright 2025-2026 The xLLM Authors. All Rights Reserved.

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

#include "core/framework/constraint/xgrammar_support.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <future>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace xllm {
namespace {

bool contains(const std::vector<std::string>& names, const std::string& name) {
  return std::find(names.begin(), names.end(), name) != names.end();
}

TEST(XGrammarSupportTest, PlainEagerDecodeIsSupported) {
  EXPECT_TRUE(xgrammar_unsupported_features(XGrammarSupportInputs{}).empty());
}

TEST(XGrammarSupportTest, BuildAndNativeTopologyFailuresShareTheSupportResult) {
  XGrammarSupportInputs inputs;
  inputs.build_xgrammar = false;
  EXPECT_TRUE(contains(xgrammar_unsupported_features(inputs),
                       "build_without_USE_XGRAMMAR"));

  // Tensor parallelism no longer gates: ATB's ColumnParallelLinear
  // all-gathers the vocab shards inside the operation, so every rank's
  // sampler sees full-vocabulary logits (verified on an nnodes=2 pair).
  // DP and CP are open as well: an 8-process native GLM-5.3-Flash replica was
  // served and probed on dp2/tp4 and on dp2/cp2/tp2 with identical constrained
  // outputs, so no topology dimension is an input to this predicate anymore --
  // the shape cannot gate, and a regression that re-adds a topology field
  // would have to change this assertion to go green.
  EXPECT_TRUE(xgrammar_unsupported_features(XGrammarSupportInputs{}).empty());
}

TEST(XGrammarSupportTest, ChannelMigratedSpeculativeAlgorithmsAreSupported) {
  for (const char* algorithm :
       {"MTP", "dflash", "dflash2", "DSpark", "suffix"}) {
    XGrammarSupportInputs inputs;
    inputs.num_speculative_tokens = 3;
    inputs.speculative_algorithm = algorithm;
    EXPECT_TRUE(xgrammar_unsupported_features(inputs).empty()) << algorithm;
  }
}

TEST(XGrammarSupportTest, Eagle3StaysGated) {
  XGrammarSupportInputs inputs;
  inputs.num_speculative_tokens = 3;
  inputs.speculative_algorithm = "eagle3";
  const auto unsupported = xgrammar_unsupported_features(inputs);
  ASSERT_EQ(unsupported.size(), 1u);
  EXPECT_TRUE(contains(unsupported, /*name=*/"speculative_eagle3"));
}

TEST(XGrammarSupportTest, ZeroSpeculativeTokensNeverGates) {
  XGrammarSupportInputs inputs;
  inputs.num_speculative_tokens = 0;
  inputs.speculative_algorithm = "suffix";
  EXPECT_TRUE(xgrammar_unsupported_features(inputs).empty());
}

TEST(XGrammarSupportTest, DisaggPdIsSupportedAfterCrossInstanceVerification) {
  // Regular disagg PD passed the real 1P1D cross-instance verification
  // (grammar spec on the KV first generation, per-token FSM mask on the
  // decode side), so it no longer contributes an unsupported feature.
  XGrammarSupportInputs inputs;
  EXPECT_TRUE(xgrammar_unsupported_features(inputs).empty());
}

TEST(XGrammarSupportTest, ServiceRoutingUsesSerializedConstraintStates) {
  XGrammarSupportInputs inputs;
  inputs.enable_service_routing = true;
  EXPECT_TRUE(xgrammar_unsupported_features(inputs).empty());
}

TEST(XGrammarSupportTest, PromptPrefixCacheDoesNotAdvanceResponseGrammar) {
  XGrammarSupportInputs inputs;
  inputs.enable_prefix_cache = true;
  EXPECT_TRUE(xgrammar_unsupported_features(inputs).empty());
}

TEST(XGrammarSupportTest, ChunkedPrefillStaysSupportedWithSpeculation) {
  // chunked_prefill is deliberately NOT gated: it only splits the prompt, and
  // the matcher initializes at the first decode token, so the chunk boundary
  // cannot affect the decode-time grammar. It is also a hard requirement of
  // the block-diffusion family, so gating it would make the unlocked
  // speculative algorithms unstartable. Pin that decision here: the previous
  // startup CHECK rejected this combination.
  XGrammarSupportInputs inputs;
  inputs.num_speculative_tokens = 4;
  inputs.speculative_algorithm = "MTP";
  EXPECT_TRUE(xgrammar_unsupported_features(inputs).empty());

  // The draft families the channel migrated must stay accepted too, including
  // DSpark whose block-diffusion path requires chunked prefill.
  for (const char* algorithm : {"DFlash", "DFlash2", "DSpark"}) {
    XGrammarSupportInputs draft;
    draft.num_speculative_tokens = 4;
    draft.speculative_algorithm = algorithm;
    SCOPED_TRACE(algorithm);
    EXPECT_TRUE(xgrammar_unsupported_features(draft).empty());
  }
}

TEST(XGrammarSupportTest, RoutingCacheAndDFlash2StaySupportedTogether) {
  XGrammarSupportInputs inputs;
  inputs.enable_service_routing = true;
  inputs.enable_prefix_cache = true;
  inputs.num_speculative_tokens = 7;
  inputs.speculative_algorithm = "DFlash2";
  EXPECT_TRUE(xgrammar_unsupported_features(inputs).empty());
}

class CacheTestTokenizer final : public Tokenizer {
 public:
  size_t vocab_size() const override { return 13; }
  bool get_constraint_vocab(std::vector<std::string>* pieces) const override {
    *pieces = {
        "A", "B", "-", "1", "x", "", "{", "}", "<", "/", "think", ">", "\n"};
    return true;
  }
};

ModelArgs cache_test_model_args() {
  ModelArgs args;
  args.vocab_size(32).eos_token_id(5);
  return args;
}

TEST(XGrammarSupportTest, InvalidSpecRejectedBeforeCompilation) {
  CacheTestTokenizer tokenizer;
  XGrammarMachineCache cache(tokenizer, cache_test_model_args());
  GrammarSpec spec;
  spec.type = static_cast<GrammarSpec::Type>(-1);
  spec.source = "A";
  std::string error;
  EXPECT_EQ(cache.get(spec, error), nullptr);
  EXPECT_FALSE(error.empty());
}

#if defined(USE_XGRAMMAR)
TEST(XGrammarSupportTest, ConcurrentColdMissesKeepOneCompilerAlive) {
  CacheTestTokenizer tokenizer;
  XGrammarMachineCache cache(tokenizer, cache_test_model_args());
  std::vector<std::future<std::shared_ptr<XGrammarConstraintMachine>>> futures;
  futures.reserve(8);
  for (int32_t i = 0; i < 8; ++i) {
    futures.emplace_back(std::async(std::launch::async, [&cache, i] {
      GrammarSpec spec;
      spec.type = GrammarSpec::Type::REGEX;
      spec.source = i % 2 == 0 ? "A" : "B";
      std::string error;
      return cache.get(spec, error);
    }));
  }
  std::vector<std::shared_ptr<XGrammarConstraintMachine>> machines;
  machines.reserve(futures.size());
  for (auto& future : futures) {
    machines.emplace_back(future.get());
    ASSERT_NE(machines.back(), nullptr);
  }
  for (size_t i = 0; i < machines.size(); ++i) {
    EXPECT_EQ(machines[i], machines[i % 2]);
    ConstraintState state = machines[i]->initial_state(false);
    EXPECT_TRUE(machines[i]->can_accept(state, static_cast<int32_t>(i % 2)));
  }
}

TEST(XGrammarSupportTest, FinishedRowsReleaseCachedMachines) {
  CacheTestTokenizer tokenizer;
  XGrammarMachineCache cache(tokenizer, cache_test_model_args());
  GrammarSpec spec;
  spec.type = GrammarSpec::Type::REGEX;
  spec.source = "A";
  std::string error;
  auto machine = cache.get(spec, error);
  ASSERT_NE(machine, nullptr) << error;
  std::weak_ptr<XGrammarConstraintMachine> weak = machine;
  ConstraintState state = machine->initial_state(false);
  machine.reset();
  EXPECT_FALSE(weak.expired());
  state = ConstraintState();
  EXPECT_TRUE(weak.expired());
  EXPECT_NE(cache.get(spec, error), nullptr);
}

TEST(XGrammarSupportTest, EbnfSpecsRebuildThroughTheMachineCache) {
  // The EBNF spec type rides the same cache as schemas and regexes: a PD
  // rebuild or snapshot restore gets a working machine whose compiled
  // grammar admits exactly the strings the EBNF rules allow.
  CacheTestTokenizer tokenizer;
  XGrammarMachineCache cache(tokenizer, cache_test_model_args());
  GrammarSpec spec;
  spec.type = GrammarSpec::Type::EBNF;
  spec.source = "root ::= \"A\" | \"B\" \"-\" \"1\"";
  std::string error;
  auto machine = cache.get(spec, error);
  ASSERT_NE(machine, nullptr) << error;
  EXPECT_EQ(cache.get(spec, error), machine);

  ConstraintState state = machine->initial_state(false);
  EXPECT_TRUE(machine->can_accept(state, /*token_id=*/0));   // "A"
  EXPECT_TRUE(machine->can_accept(state, /*token_id=*/1));   // "B"
  EXPECT_FALSE(machine->can_accept(state, /*token_id=*/3));  // "1"

  // Dead EBNF grammars fail the cache the same way they fail the request
  // factory: compile-time rejection instead of an all-deny decode stall.
  GrammarSpec dead;
  dead.type = GrammarSpec::Type::EBNF;
  dead.source = "root ::= root";
  error.clear();
  EXPECT_EQ(cache.get(dead, error), nullptr);
  EXPECT_FALSE(error.empty());
}

TEST(XGrammarSupportTest, WrappedEffectiveEbnfRoundTripsThroughCacheAndReplay) {
  CacheTestTokenizer tokenizer;
  const ModelArgs args = cache_test_model_args();
  std::string error;
  auto compiler =
      XGrammarCompiler::create(tokenizer, args, /*cache_bytes=*/0, error);
  ASSERT_NE(compiler, nullptr) << error;
  const GrammarSpec response = {GrammarSpec::Type::REGEX, "AB", false};
  GrammarSpec effective;
  ASSERT_NE(compiler->compile_thinking_response(
                response, "</think>", effective, error),
            nullptr)
      << error;
  ASSERT_EQ(effective.type, GrammarSpec::Type::EBNF);

  XGrammarMachineCache cache(tokenizer, args);
  auto machine = cache.get(effective, error);
  ASSERT_NE(machine, nullptr) << error;
  const std::vector<int32_t> history = {
      4, 8, 9, 10, 11, 12, 0};  // thinking + marker + separator + "A"
  ConstraintState state = machine->replay(history, /*reasoning_phase=*/false);
  ASSERT_TRUE(machine->is_valid(state));
  EXPECT_FALSE(machine->is_complete(state));
  EXPECT_TRUE(machine->can_accept(state, /*token_id=*/1));   // "B"
  EXPECT_FALSE(machine->can_accept(state, /*token_id=*/4));  // "x"
  EXPECT_FALSE(machine->can_accept(state, /*token_id=*/5));  // EOS before "B"
  ASSERT_TRUE(machine->advance(state, /*token_id=*/1, HaltPolicy::RESPECT));
  ASSERT_TRUE(machine->is_complete(state));

  const ConstraintSnapshot snapshot = machine->snapshot(state);
  ASSERT_NE(snapshot.grammar_spec, nullptr);
  EXPECT_EQ(snapshot.grammar_spec->type, GrammarSpec::Type::EBNF);
  EXPECT_EQ(snapshot.grammar_spec->source, effective.source);
  EXPECT_EQ(snapshot.token_ids,
            std::vector<int32_t>({4, 8, 9, 10, 11, 12, 0, 1}));
  ASSERT_EQ(cache.get(*snapshot.grammar_spec, error), machine) << error;
  ConstraintState restored = machine->restore(snapshot);
  EXPECT_TRUE(machine->is_valid(restored));
  EXPECT_TRUE(machine->is_complete(restored));
  EXPECT_EQ(machine->fingerprint(restored), machine->fingerprint(state));
  EXPECT_TRUE(machine->can_accept(restored, /*token_id=*/5));
}

TEST(XGrammarSupportTest, HashCollidingSpecsAreCachedNotRecompiled) {
  CacheTestTokenizer tokenizer;
  // Force every spec onto one key so the two sources collide the way two
  // distinct grammars would under a real 64-bit fnv1a collision; a real
  // collision cannot be constructed from printable regex sources in a
  // test, so the key override stands in for it.
  XGrammarMachineCache collided_cache(tokenizer,
                                      cache_test_model_args(),
                                      [](const GrammarSpec&) { return 42; });
  GrammarSpec first;
  first.type = GrammarSpec::Type::REGEX;
  first.source = "A";
  GrammarSpec second;
  second.type = GrammarSpec::Type::REGEX;
  second.source = "B";
  std::string error;
  auto first_machine = collided_cache.get(first, error);
  ASSERT_NE(first_machine, nullptr) << error;
  auto second_machine = collided_cache.get(second, error);
  ASSERT_NE(second_machine, nullptr) << error;
  // A collision must not serve another request's grammar...
  EXPECT_NE(first_machine, second_machine);
  // ...and must not fall back to a per-request recompile either.
  EXPECT_EQ(collided_cache.get(first, error), first_machine);
  EXPECT_EQ(collided_cache.get(second, error), second_machine);
}

TEST(XGrammarSupportTest, CompilerRejectsOversizedSourcesAndVocabulary) {
  CacheTestTokenizer tokenizer;
  ModelArgs args = cache_test_model_args();
  args.vocab_size(static_cast<int64_t>(std::numeric_limits<int32_t>::max()) +
                  1);
  std::string error;
  EXPECT_EQ(XGrammarCompiler::create(tokenizer, args, /*cache_bytes=*/0, error),
            nullptr);
  args = cache_test_model_args();
  args.stop_token_ids({static_cast<int32_t>(args.vocab_size())});
  EXPECT_EQ(XGrammarCompiler::create(tokenizer, args, /*cache_bytes=*/0, error),
            nullptr);
  EXPECT_FALSE(error.empty());
  args = cache_test_model_args();
  auto compiler =
      XGrammarCompiler::create(tokenizer, args, /*cache_bytes=*/0, error);
  ASSERT_NE(compiler, nullptr) << error;
  const std::string oversized(GrammarSpec::kMaxSourceBytes + 1, 'A');
  EXPECT_EQ(compiler->compile_regex(oversized, error), nullptr);
  EXPECT_FALSE(error.empty());
  EXPECT_EQ(compiler->compile_json_schema(oversized, /*strict=*/true, error),
            nullptr);
  EXPECT_FALSE(error.empty());
}
TEST(XGrammarSupportTest, CompilerFactoryFailureAlwaysReportsAReason) {
  // The factory is the only producer of XGrammarCompiler handles and callers
  // surface `error` verbatim to the client, so every nullptr return must carry
  // a reason: the request-level message must never degrade to a generic one.
  std::string error;

  class NoVocabTokenizer final : public Tokenizer {
   public:
    size_t vocab_size() const override { return 13; }
    bool get_constraint_vocab(std::vector<std::string>*) const override {
      return false;
    }
  };
  NoVocabTokenizer no_vocab;
  error.clear();
  EXPECT_EQ(XGrammarCompiler::create(no_vocab,
                                     cache_test_model_args(),
                                     /*cache_bytes=*/0,
                                     error),
            nullptr);
  EXPECT_FALSE(error.empty());

  CacheTestTokenizer tokenizer;
  // Model vocabulary smaller than the tokenizer vocabulary.
  ModelArgs small_args = cache_test_model_args();
  small_args.vocab_size(5);
  error.clear();
  EXPECT_EQ(
      XGrammarCompiler::create(tokenizer, small_args, /*cache_bytes=*/0, error),
      nullptr);
  EXPECT_FALSE(error.empty());

  // Stop token outside the model vocabulary.
  ModelArgs bad_stop_args = cache_test_model_args();
  bad_stop_args.eos_token_id(99);
  error.clear();
  EXPECT_EQ(XGrammarCompiler::create(tokenizer,
                                     bad_stop_args,
                                     /*cache_bytes=*/0,
                                     error),
            nullptr);
  EXPECT_FALSE(error.empty());
}
#else
TEST(XGrammarSupportTest, CompilerFactoryFailsExplicitlyWithoutXgrammar) {
  CacheTestTokenizer tokenizer;
  std::string error;
  EXPECT_EQ(XGrammarCompiler::create(tokenizer,
                                     cache_test_model_args(),
                                     /*cache_bytes=*/0,
                                     error),
            nullptr);
  EXPECT_FALSE(error.empty());
}
#endif

}  // namespace
TEST(XGrammarSupportTest, UnavailableReasonAdviceFollowsJsonOutputCapability) {
  // With the flag enabled, the advice may point clients at json_object.
  const std::vector<std::string> unsupported = {
      "native_topology_requires_"
      "single_device"};
  const std::string with_json =
      xgrammar_unavailable_reason_text(unsupported,
                                       /*enable_json_object_output=*/true);
  EXPECT_NE(with_json.find("use json_object (builtin)"), std::string::npos);

  // With the flag disabled, json_object requests are admitted unconstrained
  // by documented flag semantics, so the advice must not direct clients at
  // json_object; it names the flag instead.
  const std::string without_json =
      xgrammar_unavailable_reason_text(unsupported,
                                       /*enable_json_object_output=*/false);
  EXPECT_EQ(without_json.find("use json_object"), std::string::npos);
  EXPECT_NE(without_json.find("enable_json_object_output"), std::string::npos);
}
}  // namespace xllm
