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

#include <cstdint>
#include <set>
#include <vector>

#include "core/framework/lora/lora_context.h"
#include "core/framework/lora/lora_runtime.h"

namespace xllm {
namespace {

// The three behaviour changes in this PR turn silent fallbacks into explicit
// failures. These tests pin the cheap, deterministic half of that contract:
// frame validation (process-level fail-fast) and the shared install budget.

TEST(LoRAScopeContract, RejectsAdapterIdsWithoutSeqLens) {
  std::vector<uint64_t> adapter_ids{1};
  LoRAContextFrame frame;
  frame.adapter_ids = &adapter_ids;
  EXPECT_DEATH(
      { LoRAScope scope(frame); },
      "adapter_ids but no q_seq_lens_vec");
}

TEST(LoRAScopeContract, RejectsMisalignedAdapterIdsAndSeqLens) {
  std::vector<uint64_t> adapter_ids{1, 2};
  std::vector<int32_t> q_seq_lens{4};
  LoRAContextFrame frame;
  frame.adapter_ids = &adapter_ids;
  frame.q_seq_lens_vec = &q_seq_lens;
  EXPECT_DEATH({ LoRAScope scope(frame); }, "size mismatch");
}

TEST(LoRAScopeContract, RejectsSeqLensWithoutAdapterIds) {
  std::vector<int32_t> q_seq_lens{4};
  LoRAContextFrame frame;
  frame.q_seq_lens_vec = &q_seq_lens;
  EXPECT_DEATH(
      { LoRAScope scope(frame); },
      "q_seq_lens_vec but no adapter_ids");
}

TEST(LoRAScopeContract, AcceptsAlignedFrameAndPops) {
  std::vector<uint64_t> adapter_ids{1};
  std::vector<int32_t> q_seq_lens{4};
  LoRAContextFrame frame;
  frame.adapter_ids = &adapter_ids;
  frame.q_seq_lens_vec = &q_seq_lens;
  {
    LoRAScope scope(frame);
    ASSERT_NE(current_lora_context(), nullptr);
    EXPECT_EQ(current_lora_context()->adapter_ids, &adapter_ids);
  }
  EXPECT_EQ(current_lora_context(), nullptr);
}

TEST(LoRABudget, CountsDenseAndExpertAdaptersTogether) {
  EXPECT_FALSE(LoRARuntime::exceeds_install_budget({}, {}, 2));
  // The same adapter present in both stores is one adapter, not two.
  EXPECT_FALSE(LoRARuntime::exceeds_install_budget({1}, {1}, 2));
  // Two distinct adapters fill a max_loras=2 budget.
  EXPECT_TRUE(LoRARuntime::exceeds_install_budget({1}, {2}, 2));
  EXPECT_TRUE(LoRARuntime::exceeds_install_budget({1}, {1, 2}, 2));
  // Expert-only adapters must consume the same budget as dense ones. This is
  // the regression that let them bypass max_loras and exhaust HBM.
  EXPECT_TRUE(LoRARuntime::exceeds_install_budget({}, {7, 8}, 2));
  // max_loras <= 0 means unlimited.
  EXPECT_FALSE(LoRARuntime::exceeds_install_budget({1, 2, 3}, {4, 5}, 0));
}

TEST(LoRADpGuard, RejectsOnlyExpertAdaptersWhenDpGathers) {
  // dp_size=1: expert adapters are allowed regardless of tensor count.
  EXPECT_FALSE(LoRARuntime::moe_expert_load_rejected_for_dp(1, 0));
  EXPECT_FALSE(LoRARuntime::moe_expert_load_rejected_for_dp(1, 5));
  // dp_size>1 but attention-only: no expert tensors, keep it loadable.
  EXPECT_FALSE(LoRARuntime::moe_expert_load_rejected_for_dp(2, 0));
  // dp_size>1 with expert tensors: reject.
  EXPECT_TRUE(LoRARuntime::moe_expert_load_rejected_for_dp(2, 5));
}

TEST(LoRAConsumerRegistry, DenseAndExpertConsumersAreTrackedSeparately) {
  auto& runtime = LoRARuntime::instance();
  constexpr int32_t kLayer = 9001;

  runtime.register_consumer(kLayer, ProjId::kQ);
  EXPECT_TRUE(runtime.has_consumer_plan());
  EXPECT_TRUE(runtime.has_consumer(kLayer, ProjId::kQ));
  EXPECT_FALSE(runtime.has_consumer(kLayer, ProjId::kK));
  EXPECT_FALSE(runtime.has_expert_consumer(kLayer, ProjId::kQ));

  runtime.register_expert_consumer(kLayer, ProjId::kGate);
  EXPECT_TRUE(runtime.has_expert_consumer_plan());
  EXPECT_TRUE(runtime.has_expert_consumer(kLayer, ProjId::kGate));
  EXPECT_FALSE(runtime.has_expert_consumer(kLayer, ProjId::kUp));
}

}  // namespace
}  // namespace xllm
