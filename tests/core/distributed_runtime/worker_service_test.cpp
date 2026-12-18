/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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
#include <torch/torch.h>

#include "core/common/metrics.h"
#include "core/framework/speculative/metrics.h"

namespace xllm {
namespace {

TEST(WorkerServiceMetricsTest, RecordsConstrainedAcceptanceByPosition) {
  const auto tokens = torch::tensor(
      {{10, 11, 12, -1}, {20, 21, -1, -1}, {30, -1, -1, -1}}, torch::kInt32);
  const double constrained_proposals =
      COUNTER_VALUE(speculative_num_draft_tokens_constrained_total);
  const double constrained_accepts =
      COUNTER_VALUE(speculative_num_accepted_tokens_constrained_total);
  const auto* first_position =
      MULTI_COUNTER_speculative_num_accepted_tokens_per_pos.get_stats(
          /*labels_value=*/{"0"});
  const auto* second_position =
      MULTI_COUNTER_speculative_num_accepted_tokens_per_pos.get_stats(
          /*labels_value=*/{"1"});
  const double first_before = first_position->get_value();
  const double second_before = second_position->get_value();

  const auto stats =
      record_speculative_acceptance(tokens, /*constrained_mask=*/{0, 1, 1});

  ASSERT_EQ(stats.size(), 3);
  EXPECT_EQ(stats[0].accepted_tokens, 2);
  EXPECT_EQ(stats[1].proposed_tokens, 3);
  EXPECT_EQ(stats[2].accepted_tokens, 0);
  EXPECT_DOUBLE_EQ(
      COUNTER_VALUE(speculative_num_draft_tokens_constrained_total),
      constrained_proposals + 6);
  EXPECT_DOUBLE_EQ(
      COUNTER_VALUE(speculative_num_accepted_tokens_constrained_total),
      constrained_accepts + 1);
  EXPECT_DOUBLE_EQ(first_position->get_value(), first_before + 2);
  EXPECT_DOUBLE_EQ(second_position->get_value(), second_before + 1);
}

}  // namespace
}  // namespace xllm
