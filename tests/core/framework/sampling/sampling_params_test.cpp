/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include "sampling_params.h"

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>

#include "core/framework/sampling/logits_processor.h"

namespace xllm {

TEST(QueryAdmissionTest, BoundsAndLocalModelAreValidatedSeparately) {
  EXPECT_FALSE(query_token_ids_error(std::vector<int32_t>{}).has_value());
  EXPECT_FALSE(query_token_ids_error(std::vector<int32_t>{0, 1}).has_value());
  EXPECT_TRUE(query_token_ids_error(std::vector<int32_t>{-1}).has_value());
  EXPECT_TRUE(query_token_ids_error(std::vector<int32_t>{1, 1}).has_value());
  std::vector<int32_t> ids;
  for (int32_t id = 0; id < 256; ++id) {
    ids.push_back(id);
  }
  EXPECT_FALSE(query_token_ids_error(ids).has_value());
  ids.push_back(256);
  EXPECT_TRUE(query_token_ids_error(ids).has_value());
  EXPECT_FALSE(query_vocab_error(std::vector<int32_t>{1}, 2).has_value());
  EXPECT_TRUE(query_vocab_error(std::vector<int32_t>{2}, 2).has_value());
  EXPECT_TRUE(query_vocab_error(std::vector<int32_t>{1}, 0).has_value());
  EXPECT_FALSE(query_vocab_error(std::vector<int32_t>{}, 0).has_value());
  EXPECT_FALSE(query_capability_error(std::vector<int32_t>{1}, 0).has_value());
  EXPECT_TRUE(query_capability_error(std::vector<int32_t>{1}, 1).has_value());
  EXPECT_FALSE(query_capability_error(std::vector<int32_t>{}, 1).has_value());
}

TEST(QueryAdmissionTest, RequestConstraintsReturnTheOffendingParameter) {
  EXPECT_FALSE(query_request_error(false, 1, 1, 0).has_value());
  EXPECT_FALSE(query_request_error(false, 1, 1, 1).has_value());
  EXPECT_EQ(query_request_error(true, 1, 1, 1)->first, "stream");
  EXPECT_EQ(query_request_error(false, 2, 1, 1)->first, "max_tokens");
  EXPECT_EQ(query_request_error(false, 1, 2, 1)->first, "n");
  EXPECT_EQ(query_request_error(false, 1, 1, 2)->first, "best_of");
  EXPECT_EQ(query_request_error(false, 1, 1, -1)->first, "best_of");
  EXPECT_EQ(query_request_error(false, 1, 1, 1, 2)->first, "beam_width");
  EXPECT_EQ(query_request_error(false, 1, 1, 1, 0, 2)->first, "beam_width");
}

TEST(SamplingParamsTest, NormalConcat) {
  // construct sampling_parameters_1
  RequestSamplingParam request_1, request_2;
  std::vector<int32_t> selected_token_idxes_1{11, 23};
  std::vector<int32_t> sample_idxes_1{0, 1};
  std::vector<std::vector<int64_t>> unique_token_ids_vec_1{
      std::vector<int64_t>{
          151645, 100022, 104202, 104167, 198, 77091, 872, 220, 151644},
      std::vector<int64_t>{
          151645, 100022, 104202, 104167, 198, 77091, 872, 220, 151644}};
  std::vector<std::vector<int32_t>> unique_token_counts_vec_1{
      std::vector<int32_t>{1, 1, 1, 1, 3, 1, 1, 1, 2},
      std::vector<int32_t>{1, 1, 1, 1, 3, 1, 1, 1, 2}};
  std::vector<int32_t> unique_token_lens_vec_1{9, 9};

  SamplingParameters sampling_parameters_1;
  sampling_parameters_1.init(
      std::vector<const RequestSamplingParam*>{&request_1, &request_2},
      selected_token_idxes_1,
      sample_idxes_1,
      unique_token_ids_vec_1,
      unique_token_counts_vec_1,
      unique_token_lens_vec_1);

  // construct sampling_parameters_2
  RequestSamplingParam request_3, request_4;
  std::vector<int32_t> selected_token_idxes_2{13, 28};
  std::vector<int32_t> sample_idxes_2{0, 1};
  std::vector<std::vector<int64_t>> unique_token_ids_vec_2{
      std::vector<int64_t>{151645,
                           119414,
                           100287,
                           26288,
                           101239,
                           198,
                           77091,
                           106055,
                           872,
                           220,
                           151644},
      std::vector<int64_t>{0,
                           62112,
                           9370,
                           107425,
                           151645,
                           99489,
                           106309,
                           198,
                           77091,
                           71618,
                           872,
                           220,
                           151644}};
  std::vector<std::vector<int32_t>> unique_token_counts_vec_2{
      std::vector<int32_t>{1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 2},
      std::vector<int32_t>{0, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 2}};
  std::vector<int32_t> unique_token_lens_vec_2{11, 12};

  SamplingParameters sampling_parameters_2;
  sampling_parameters_2.init(
      std::vector<const RequestSamplingParam*>{&request_3, &request_4},
      selected_token_idxes_2,
      sample_idxes_2,
      unique_token_ids_vec_2,
      unique_token_counts_vec_2,
      unique_token_lens_vec_2);

  // construct expected output
  torch::Tensor result_selected_token_idxes = torch::tensor({11, 23, 37, 52});
  torch::Tensor result_sample_idxes = torch::tensor({0, 1, 2, 3});

  // execute concat
  sampling_parameters_1.concat(sampling_parameters_2);

  // check results
  EXPECT_TRUE(torch::equal(sampling_parameters_1.selected_token_idxes,
                           result_selected_token_idxes));
  EXPECT_TRUE(
      torch::equal(sampling_parameters_1.sample_idxes, result_sample_idxes));
}

TEST(SamplingParamsTest, ConcatPadsUnconstrainedRows) {
  RequestSamplingParam constrained_request;
  SamplingParameters constrained;
  constrained.init({&constrained_request},
                   {0},
                   {0},
                   {},
                   {},
                   {},
                   {torch::tensor({0.0F, -1.0e9F})});

  RequestSamplingParam unconstrained_request;
  SamplingParameters unconstrained;
  unconstrained.init({&unconstrained_request}, {1}, {0}, {}, {}, {});

  constrained.concat(unconstrained);

  ASSERT_TRUE(constrained.filter_mask.defined());
  ASSERT_EQ(constrained.filter_mask.sizes(), torch::IntArrayRef({2, 2}));
  EXPECT_EQ(constrained.filter_mask.index({0, 1}).item<float>(), -1.0e9F);
  EXPECT_EQ(constrained.filter_mask.index({1, 0}).item<float>(), 0.0F);
  EXPECT_EQ(constrained.filter_mask.index({1, 1}).item<float>(), 0.0F);
}

TEST(SamplingParamsTest, TokenLookupFollowsSampleRowsAndConcatPadding) {
  RequestSamplingParam queried;
  queried.logprobs = true;
  queried.top_logprobs = 2;
  queried.logprob_token_ids = {5, 1};
  RequestSamplingParam ordinary;
  ordinary.logprobs = true;
  ordinary.top_logprobs = 3;
  SamplingParameters first;
  first.init({&ordinary, &queried, &ordinary}, {0, 1, 2}, {1, 0}, {}, {}, {});
  ASSERT_TRUE(first.logprob_token_ids.defined());
  EXPECT_TRUE(torch::equal(first.logprob_token_ids,
                           torch::tensor({{5, 1}, {-1, -1}}, torch::kInt)));

  RequestSamplingParam short_query = queried;
  short_query.logprob_token_ids = {2};
  SamplingParameters second;
  second.init({&short_query}, {0}, {0}, {}, {}, {});
  first.concat(second);
  EXPECT_TRUE(
      torch::equal(first.sample_idxes, torch::tensor({1, 0, 3}, torch::kInt)));
  ASSERT_EQ(first.logprob_token_ids.sizes(), torch::IntArrayRef({3, 2}));
  EXPECT_TRUE(
      torch::equal(first.logprob_token_ids,
                   torch::tensor({{5, 1}, {-1, -1}, {2, -1}}, torch::kInt)));
  EXPECT_FALSE(first.use_top_p_gather);
  first.use_top_p_gather = true;
  SamplingParameters moved = first.to(torch::kCPU, torch::kFloat32);
  EXPECT_TRUE(moved.use_top_p_gather);
  EXPECT_TRUE(torch::equal(moved.logprob_token_ids, first.logprob_token_ids));
}

TEST(SamplingParamsTest, ToPreservesFp32TemperaturesAndTopP) {
  RequestSamplingParam req;
  req.temperature = 0.7F;
  req.top_p = 0.95F;
  req.frequency_penalty = 0.25F;

  SamplingParameters params;
  params.init({&req}, {0}, {0}, {{1}}, {{1}}, {1});

  SamplingParameters moved = params.to(torch::kCPU, torch::kBFloat16);
  ASSERT_TRUE(moved.temperatures.defined());
  ASSERT_TRUE(moved.top_p.defined());
  ASSERT_TRUE(moved.frequency_penalties.defined());
  EXPECT_EQ(moved.temperatures.scalar_type(), torch::kFloat32);
  EXPECT_EQ(moved.top_p.scalar_type(), torch::kFloat32);
  EXPECT_EQ(moved.frequency_penalties.scalar_type(), torch::kBFloat16);
  EXPECT_FLOAT_EQ(moved.temperatures.item<float>(), 0.7F);
  EXPECT_FLOAT_EQ(moved.top_p.item<float>(), 0.95F);

  torch::Tensor logits =
      torch::tensor({{1.0F, 2.0F, 3.0F, 4.0F}},
                    torch::TensorOptions().dtype(torch::kBFloat16));
  apply_temperatures(logits, moved.temperatures);
  apply_top_k_top_p(logits, moved.top_k, moved.top_p);
  EXPECT_EQ(logits.scalar_type(), torch::kBFloat16);
  EXPECT_TRUE(std::isfinite(logits.index({0, 3}).item<float>()));
}

}  // namespace xllm
