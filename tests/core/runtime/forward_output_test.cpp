/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <vector>

#include "runtime/forward_params.h"
#include "runtime/params_utils.h"

namespace xllm {
namespace {

TEST(QueryOutputShapeTest, AcceptsOrdinaryAndAlignedTokenLayouts) {
  EXPECT_TRUE(valid_query_output_shape({}, {}, {}));
  const auto tokens = torch::tensor({9, 10}, torch::kLong);
  const auto ids = torch::tensor({{65, -1}, {65, 66}}, torch::kLong);
  const auto values = torch::zeros({2, 2}, torch::kFloat32);
  EXPECT_TRUE(valid_query_output_shape(tokens, {}, {}));
  EXPECT_TRUE(valid_query_output_shape(tokens, ids, values));
  EXPECT_TRUE(valid_query_output_shape(
      tokens.view({1, 2}), ids.view({1, 2, 2}), values.view({1, 2, 2})));
}

TEST(QueryOutputShapeTest, RejectsMissingScalarAndMisalignedQueryTensors) {
  const auto tokens = torch::tensor({9, 10}, torch::kLong);
  const auto ids = torch::tensor({{65, -1}, {65, 66}}, torch::kLong);
  const auto values = torch::zeros({2, 2}, torch::kFloat32);
  EXPECT_FALSE(valid_query_output_shape(tokens, ids, {}));
  EXPECT_FALSE(valid_query_output_shape(tokens, {}, values));
  EXPECT_FALSE(valid_query_output_shape(tokens, torch::tensor(65), values));
  EXPECT_FALSE(valid_query_output_shape(
      tokens, ids.slice(0, 0, 1), values.slice(0, 0, 1)));
  EXPECT_FALSE(valid_query_output_shape(tokens, ids, values.slice(0, 0, 1)));
  EXPECT_FALSE(valid_query_output_shape(tokens, ids, torch::zeros({2, 3})));
  EXPECT_FALSE(valid_query_output_shape(tokens, ids.to(torch::kInt), values));
  EXPECT_FALSE(
      valid_query_output_shape(tokens, ids, values.to(torch::kFloat64)));
  EXPECT_FALSE(valid_query_output_shape(tokens, ids.t(), values.t()));
}

TEST(BuildTokenQueryTest, MissingOrScalarRowsDoNotIndexOutOfBounds) {
  const auto tokens = torch::tensor({9, 10}, torch::kLong);
  const auto ids = torch::tensor({{65}}, torch::kLong);
  const auto values = torch::tensor({{-0.3F}});
  const Token missing = build_token(1, tokens, {}, {}, {}, ids, values);
  EXPECT_EQ(missing.id, 10);
  EXPECT_TRUE(missing.queried_token_ids.empty());
  EXPECT_TRUE(missing.queried_token_logprobs.empty());
  const Token scalar = build_token(
      0, tokens, {}, {}, {}, torch::tensor(65), torch::tensor(-0.3F));
  EXPECT_TRUE(scalar.queried_token_ids.empty());
  EXPECT_TRUE(scalar.queried_token_logprobs.empty());
  EXPECT_FALSE(query_output_row(ids, -1).defined());
  EXPECT_FALSE(query_output_row(ids, 1).defined());
}

TEST(BuildTokenQueryTest, RemovesPaddingPerRowWithoutSampledLogprobs) {
  const auto tokens = torch::tensor({9, 10, 11}, torch::kLong);
  const auto ids =
      torch::tensor({{65, 66, -1}, {70, 71, 72}, {-1, -1, -1}}, torch::kLong);
  const auto values = torch::tensor(
      {{-0.3F, -2.1F, -8.F}, {-1.2F, -0.5F, -3.F}, {-8.F, -8.F, -8.F}},
      torch::kFloat32);
  const Token short_row = build_token(0, tokens, {}, {}, {}, ids, values);
  ASSERT_EQ(short_row.queried_token_ids.size(), 2u);
  ASSERT_EQ(short_row.queried_token_logprobs.size(), 2u);
  EXPECT_EQ(short_row.queried_token_ids[0], 65);
  EXPECT_EQ(short_row.queried_token_ids[1], 66);
  EXPECT_FLOAT_EQ(short_row.queried_token_logprobs[1], -2.1F);
  const Token full_row = build_token(1, tokens, {}, {}, {}, ids, values);
  EXPECT_EQ(full_row.queried_token_ids.size(), 3u);
  EXPECT_EQ(full_row.queried_token_logprobs.size(), 3u);
  EXPECT_EQ(full_row.queried_token_ids[2], 72);
  const Token empty_row = build_token(2, tokens, {}, {}, {}, ids, values);
  EXPECT_TRUE(empty_row.queried_token_ids.empty());
  EXPECT_TRUE(empty_row.queried_token_logprobs.empty());
  // Slices must not mutate the batch tensors or another request's row.
  EXPECT_EQ(ids.index({0, 2}).item<int64_t>(), -1);
  EXPECT_EQ(ids.index({1, 2}).item<int64_t>(), 72);
}

TEST(BuildTokenQueryTest, KeepsInteriorPaddingAndDuplicateIds) {
  const auto tokens = torch::tensor({9}, torch::kLong);
  const auto ids = torch::tensor({{65, -1, 65, -1}}, torch::kLong);
  const auto values = torch::tensor({{-0.3F, -8.F, -0.3F, -8.F}});
  const Token token = build_token(0, tokens, {}, {}, {}, ids, values);
  ASSERT_EQ(token.queried_token_ids.size(), 3u);
  ASSERT_EQ(token.queried_token_logprobs.size(), 3u);
  EXPECT_EQ(token.queried_token_ids[0], 65);
  EXPECT_EQ(token.queried_token_ids[1], -1);
  EXPECT_EQ(token.queried_token_ids[2], 65);
}

TEST(BuildTokenQueryTest, PreservesMismatchedWidthsForValidation) {
  const auto tokens = torch::tensor({9}, torch::kLong);
  const auto ids = torch::tensor({{65, 66, -1}}, torch::kLong);
  for (const auto& values : {torch::tensor({{-0.3F}}),
                             torch::tensor({{-0.3F, -2.1F, -8.F, -8.F}})}) {
    const Token token = build_token(0, tokens, {}, {}, {}, ids, values);
    EXPECT_EQ(token.queried_token_ids.size(), 2u);
    EXPECT_EQ(token.queried_token_logprobs.size(),
              static_cast<size_t>(values.numel()));
    EXPECT_NE(token.queried_token_ids.size(),
              token.queried_token_logprobs.size());
  }
}

TEST(BuildTokenQueryTest, PreservesOrdinaryTopKWithoutQueries) {
  const auto tokens = torch::tensor({9}, torch::kLong);
  const auto logprobs = torch::tensor({-0.2F});
  const auto top_ids = torch::tensor({{9, 10}}, torch::kLong);
  const auto top_values = torch::tensor({{-0.2F, -1.5F}});
  const Token token = build_token(0, tokens, logprobs, top_ids, top_values);
  EXPECT_TRUE(token.queried_token_ids.empty());
  EXPECT_TRUE(token.queried_token_logprobs.empty());
  ASSERT_TRUE(token.logprob.has_value());
  EXPECT_FLOAT_EQ(token.logprob.value(), -0.2F);
  ASSERT_EQ(token.top_tokens.size(), 2u);
  EXPECT_EQ(token.top_tokens[1], 10);
  EXPECT_FLOAT_EQ(token.top_logprobs[1], -1.5F);
}

TEST(ForwardOutputTest, NonDriverFailureIsReturnedWhenEplbIsDisabled) {
  std::optional<ForwardOutput> output = make_non_driver_forward_output(
      ForwardOutput{}, {"request-a"}, {}, /*eplb_enabled=*/false);

  ASSERT_TRUE(output.has_value());
  EXPECT_EQ(output->failed_request_ids,
            (std::vector<std::string>{"request-a"}));
}

TEST(ForwardOutputTest, NonDriverUnsafeFailureKeepsBothSets) {
  std::optional<ForwardOutput> output = make_non_driver_forward_output(
      ForwardOutput{}, {"request-a"}, {"request-a"}, /*eplb_enabled=*/false);

  ASSERT_TRUE(output.has_value());
  EXPECT_EQ(output->failed_request_ids,
            (std::vector<std::string>{"request-a"}));
  EXPECT_EQ(output->unsafe_request_ids,
            (std::vector<std::string>{"request-a"}));
}

TEST(ForwardOutputTest, NonDriverSuccessRemainsEmptyWhenEplbIsDisabled) {
  std::optional<ForwardOutput> output = make_non_driver_forward_output(
      ForwardOutput{}, {}, {}, /*eplb_enabled=*/false);

  EXPECT_FALSE(output.has_value());
}

TEST(ForwardOutputTest, NonDriverEplbOutputIsRetainedWithoutFailures) {
  std::optional<ForwardOutput> output = make_non_driver_forward_output(
      ForwardOutput{}, {}, {}, /*eplb_enabled=*/true);

  ASSERT_TRUE(output.has_value());
  EXPECT_TRUE(output->failed_request_ids.empty());
}

}  // namespace
}  // namespace xllm
