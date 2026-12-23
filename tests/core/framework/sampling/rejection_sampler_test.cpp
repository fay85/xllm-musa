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

#include "core/framework/speculative/rejection_sampler.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <limits>
#include <utility>

#include "core/framework/sampling/sampler.h"
#include "core/platform/platform.h"

#ifdef USE_NPU
#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"
#endif

namespace xllm {

TEST(RejectionSamplerTest, SyntheticAcceptanceUsesConfiguredRates) {
  {
    SamplingParameters params;
    params.sampling_mode = SamplingMode::GREEDY;
    const auto draft_token_ids =
        torch::tensor({{1, 2}}, /*options=*/torch::kInt64);
    const auto target_logits = torch::tensor({{9.0f, 0.0f, 0.0f, 0.0f},
                                              {0.0f, 0.0f, 0.0f, 9.0f},
                                              {0.0f, 0.0f, 9.0f, 0.0f}});
    const SampleOutput output = rejection_sample(
        params,
        draft_token_ids,
        /*draft_logits=*/{},
        target_logits,
        /*target_hidden_states=*/{}, /*synthetic_acceptance_rates=*/
        {1.0, 0.0});
    EXPECT_TRUE(
        torch::equal(output.next_tokens,
                     torch::tensor({{1, 3, -1}}, /*options=*/torch::kInt64)));
  }

  {
    SamplingParameters params;
    params.sampling_mode = SamplingMode::RANDOM;
    const auto draft_token_ids =
        torch::zeros(/*size=*/{1, 1}, /*options=*/torch::kInt64);
    const auto draft_probs = torch::tensor({{{0.6f, 0.1f, 0.3f}}});
    const auto target_probs = torch::tensor({0.2f, 0.1f, 0.7f});
    const auto target_logits =
        torch::stack({target_probs.log(), target_probs.log()});
    const SampleOutput output = rejection_sample(
        params,
        draft_token_ids,
        draft_probs.log(),
        target_logits,
        /*target_hidden_states=*/{}, /*synthetic_acceptance_rates=*/
        {0.0});
    EXPECT_TRUE(
        torch::equal(output.next_tokens,
                     torch::tensor({{2, -1}}, /*options=*/torch::kInt64)));
  }
}

TEST(RejectionSamplerTest, LogitsOnlyVerifyMasksEachDraftAndBonusPosition) {
  SamplingParameters verify_sampling_params;
  const float blocked = -std::numeric_limits<float>::infinity();
  verify_sampling_params.filter_mask =
      torch::tensor({{0.0f, blocked, blocked, blocked},
                     {blocked, 0.0f, blocked, blocked},
                     {blocked, 0.0f, blocked, blocked},
                     {blocked, blocked, 0.0f, blocked},
                     {blocked, 0.0f, blocked, blocked},
                     {blocked, blocked, blocked, 0.0f}});

  const auto logits = torch::tensor(/*data=*/{0.0f, 1.0f, 9.0f, 0.0f})
                          .repeat(/*repeats=*/{6, 1});
  const auto draft_token_ids =
      torch::tensor({{0, 2}, {2, 1}}, /*options=*/torch::kInt64);

  const SampleOutput output =
      rejection_sample(verify_sampling_params, draft_token_ids, {}, logits);
  EXPECT_TRUE(torch::equal(
      output.next_tokens,
      torch::tensor({{0, 1, -1}, {2, 1, 3}}, /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, GreedyTokensMatchFullLogits) {
  SamplingParameters params;
  params.sampling_mode = SamplingMode::GREEDY;
  params.selected_token_idxes = torch::arange(6);
  params.sample_idxes = params.selected_token_idxes;
  const auto draft = torch::tensor({{1, 0}, {1, 2}}, torch::kLong);
  const auto logits = torch::tensor({{0.f, 1.f, 1.f},
                                     {0.f, 0.f, 1.f},
                                     {1.f, 0.f, 0.f},
                                     {0.f, 1.f, 0.f},
                                     {0.f, 0.f, 1.f},
                                     {1.f, 0.f, 0.f}});
  const auto full = rejection_sample(params, draft, {}, logits);
  EXPECT_TRUE(torch::equal(verify_greedy_tokens(draft, logits.argmax(-1)),
                           full.next_tokens));
}

TEST(RejectionSamplerTest, UsesLogitsForAcceptanceRecoveryAndBonus) {
  const float blocked = -std::numeric_limits<float>::infinity();
  SamplingParameters params;

  params.sampling_mode = SamplingMode::RANDOM;
  params.logprobs = true;
  params.max_top_logprobs = 2;
  params.top_k = torch::ones(/*size=*/{2}, /*options=*/torch::kInt64);
  const auto draft_token_ids =
      torch::tensor({{0, 1}, {2, 0}}, /*options=*/torch::kInt64);
  const auto draft_logits =
      torch::tensor({{{10.0f, blocked, blocked}, {blocked, 20.0f, blocked}},
                     {{blocked, blocked, 2.0f}, {1.0f, blocked, blocked}}});
  const auto target_logits = torch::tensor({{5.0f, 0.0f, 0.0f},
                                            {0.0f, 0.0f, 6.0f},
                                            {0.0f, 3.0f, 0.0f},
                                            {0.0f, 0.0f, 7.0f},
                                            {8.0f, 0.0f, 0.0f},
                                            {0.0f, 4.0f, 0.0f}});
  const auto output =
      rejection_sample(params, draft_token_ids, draft_logits, target_logits);
  EXPECT_TRUE(torch::equal(
      output.next_tokens,
      torch::tensor({{0, 2, -1}, {2, 0, 1}}, /*options=*/torch::kInt64)));
  EXPECT_TRUE(output.logprobs.eq(/*other=*/0).all().item<bool>());
  EXPECT_TRUE(torch::isneginf(output.top_logprobs.select(/*dim=*/-1,
                                                         /*index=*/1))
                  .all()
                  .item<bool>());
}

TEST(RejectionSamplerTest, ReturnsBonusWhenDraftIsEmpty) {
  SamplingParameters params;
  params.sampling_mode = SamplingMode::GREEDY;
  const auto draft_token_ids =
      torch::empty(/*size=*/{2, 0}, /*options=*/torch::kInt64);
  const auto target_logits = torch::tensor({{0.0f, 1.0f}, {1.0f, 0.0f}});
  const auto output =
      rejection_sample(params, draft_token_ids, {}, target_logits);
  EXPECT_TRUE(
      torch::equal(output.next_tokens,
                   torch::tensor({{1}, {0}}, /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, GrammarInvalidDraftUsesFullTargetDistribution) {
  SamplingParameters params;

  params.sampling_mode = SamplingMode::RANDOM;
  const float blocked = -std::numeric_limits<float>::infinity();
  const auto logits = torch::tensor({{blocked, 10.0f}, {1.0f, blocked}});
  const auto draft_token_ids = torch::tensor({{-1}}, /*options=*/torch::kInt64);
  const auto draft_logits = torch::tensor({{{blocked, 3.0f}}});
  const auto output =
      rejection_sample(params, draft_token_ids, draft_logits, logits);
  EXPECT_TRUE(torch::equal(
      output.next_tokens, torch::tensor({{1, -1}}, /*options=*/torch::kInt64)));
}

#if defined(USE_MUSA)
TEST(RejectionSamplerTest, NaNTilesKeepValidVocabularyTokens) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  for (const auto& [dtype, mode] :
       {std::pair{torch::kFloat32, SamplingMode::GREEDY},
        std::pair{torch::kFloat32, SamplingMode::RANDOM},
        std::pair{torch::kBFloat16, SamplingMode::MIXED}}) {
    const auto options = torch::TensorOptions().dtype(dtype).device(device);
    const auto target = torch::full(
        /*size=*/{4, 4097}, std::numeric_limits<float>::quiet_NaN(), options);
    target.select(/*dim=*/1, /*index=*/4096).fill_(/*value=*/0);
    const auto ids = torch::full(
        /*size=*/{2, 1}, /*fill_value=*/4096, options.dtype(torch::kInt64));
    const auto draft = target.narrow(/*dim=*/0, /*start=*/0, /*length=*/2)
                           .unsqueeze(/*dim=*/1);
    SamplingParameters params;
    params.do_sample = torch::tensor({true, false}).to(device);
    params.sampling_mode = mode;
    const auto output = rejection_sample(params, ids, draft, target);
    EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                             torch::tensor({{4096, 4096}, {4096, 4096}},
                                           /*options=*/torch::kInt64)));
    params.sampling_mode =
        mode == SamplingMode::MIXED ? mode : SamplingMode::RANDOM;
    params.do_sample =
        params.do_sample.repeat_interleave(/*repeats=*/2, /*dim=*/0);
    params.selected_token_idxes = torch::arange(
        /*end=*/4, torch::dtype(/*dtype=*/torch::kLong).device(device));
    params.sample_idxes = params.selected_token_idxes;
    auto logits = target;
    const auto sampled = sample(logits, params);
    EXPECT_TRUE(sampled.next_tokens.eq(/*other=*/4096).all().item<bool>());
  }
}

TEST(RejectionSamplerTest, OutOfRangeDraftUsesFullTargetDistribution) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const float blocked = -std::numeric_limits<float>::infinity();
  const auto target = torch::full(/*size=*/{6, 2}, blocked, options);
  target.select(/*dim=*/1, /*index=*/1).fill_(/*value=*/0);
  const auto draft = torch::full(/*size=*/{3, 1, 2}, blocked, options);
  draft.select(/*dim=*/2, /*index=*/0).fill_(/*value=*/0);
  const auto ids =
      torch::tensor({{2}, {7}, {-1}}, /*options=*/torch::kInt64).to(device);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::MIXED;
  params.do_sample = torch::tensor({true, true, false}).to(device);
  const auto output = rejection_sample(params, ids, draft, target);
  EXPECT_TRUE(torch::equal(
      output.next_tokens.cpu(),
      torch::tensor({{1, -1}, {1, -1}, {1, -1}}, /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, EmptyDistributionsKeepDefinedRecovery) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto options =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  for (const float blocked : {std::numeric_limits<float>::quiet_NaN(),
                              -std::numeric_limits<float>::infinity()}) {
    const auto target = torch::full(/*size=*/{4, 4097}, blocked, options);
    target.narrow(/*dim=*/0, /*start=*/0, /*length=*/2)
        .select(/*dim=*/1, /*index=*/4096)
        .fill_(/*value=*/0);
    const auto draft = torch::full(/*size=*/{2, 1, 4097}, blocked, options);
    const auto ids =
        torch::zeros(/*size=*/{2, 1}, options.dtype(torch::kInt64));
    SamplingParameters params;
    params.sampling_mode = SamplingMode::RANDOM;
    const auto output = rejection_sample(params, ids, draft, target);
    EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                             torch::tensor({{4096, -1}, {0, -1}},
                                           /*options=*/torch::kInt64)));
    SamplingParameters cpu_params;
    cpu_params.sampling_mode = SamplingMode::RANDOM;
    const auto reference = rejection_sample(cpu_params,
                                            ids.narrow(0, 1, 1).cpu(),
                                            draft.narrow(0, 1, 1).cpu(),
                                            target.narrow(0, 2, 2).cpu());
    EXPECT_TRUE(torch::equal(output.next_tokens.select(0, 1).cpu(),
                             reference.next_tokens.select(0, 0)));
  }
}
#endif

#if defined(USE_NPU)
TEST(RejectionSamplerTest, NpuFusedGreedyMatchesTorchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto target_cpu = torch::tensor({{0.0f, 5.0f, 0.0f, 0.0f},
                                         {0.0f, 0.0f, 5.0f, 0.0f},
                                         {0.0f, 0.0f, 0.0f, 5.0f},
                                         {5.0f, 0.0f, 0.0f, 0.0f},
                                         {0.0f, 5.0f, 0.0f, 0.0f},
                                         {0.0f, 0.0f, 0.0f, 5.0f}});
  const auto draft_ids =
      torch::tensor({{1, 2}, {0, 1}}, /*options=*/torch::kInt64);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::GREEDY;

  const auto expected = rejection_sample(params, draft_ids, {}, target_cpu);
  const auto target = target_cpu.to(device);
  const auto ids = draft_ids.to(device);
  const auto fused = kernel::npu::rejection_sample(
      target.view({2, 3, 4}), ids, {}, /*random=*/false, {});
  EXPECT_TRUE(torch::equal(fused.cpu(), expected.next_tokens));

  const auto actual = rejection_sample(params, ids, {}, target);
  EXPECT_TRUE(torch::equal(actual.next_tokens.cpu(), expected.next_tokens));
  EXPECT_TRUE(torch::equal(expected.next_tokens,
                           torch::tensor({{1, 2, 3}, {0, 1, 3}},
                                         /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, NpuFusedMixedUsesPerSequenceMask) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  auto target_cpu = torch::full(
      /*size=*/{6, 4},
      /*fill_value=*/-20.0f,
      /*options=*/torch::kBFloat16);
  const std::vector<std::pair<int64_t, int64_t>> hot_tokens = {
      {0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 1}, {5, 2}};
  for (const auto& [row, token] : hot_tokens) {
    target_cpu[row][token] = 20.0f;
  }
  const auto target = target_cpu.to(device);
  const auto draft_ids =
      torch::tensor({{1, 2}, {0, 0}}, /*options=*/torch::kInt64).to(device);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::MIXED;
  params.do_sample =
      torch::tensor({true, false}, /*options=*/torch::kBool).to(device);

  const auto output = rejection_sample(params, draft_ids, {}, target);
  EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                           torch::tensor({{1, 2, 3}, {0, 1, -1}},
                                         /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, NpuSyntheticAcceptanceUsesTorchPath) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto target_cpu = torch::tensor({{9.0f, 0.0f, 0.0f, 0.0f},
                                         {0.0f, 0.0f, 0.0f, 9.0f},
                                         {0.0f, 0.0f, 9.0f, 0.0f}});
  const auto target = target_cpu.to(device);
  const auto draft_ids =
      torch::tensor({{1, 2}}, /*options=*/torch::kInt64).to(device);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::GREEDY;

  const auto output =
      rejection_sample(params,
                       draft_ids,
                       /*draft_logits=*/{},
                       target,
                       /*target_hidden_states=*/{},
                       /*synthetic_acceptance_rates=*/{1.0, 0.0});
  EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                           torch::tensor({{1, 3, -1}},
                                         /*options=*/torch::kInt64)));
}

TEST(RejectionSamplerTest, NpuVerifyWidthBoundaryUsesFusedAt127AndTorchAt128) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::GREEDY;

  {
    constexpr int64_t kDraftTokens = 127;
    constexpr int64_t kVerifyWidth = kDraftTokens + 1;
    constexpr int64_t kVocabSize = 4;
    auto target_cpu = torch::zeros({kVerifyWidth, kVocabSize}, torch::kFloat32);
    auto draft_cpu = torch::empty({1, kDraftTokens}, torch::kInt64);
    for (int64_t i = 0; i < kDraftTokens; ++i) {
      const int64_t token = i % kVocabSize;
      target_cpu[i][token] = 5.0f;
      draft_cpu[0][i] = token;
    }
    target_cpu[kDraftTokens][3] = 5.0f;

    const auto expected = rejection_sample(params, draft_cpu, {}, target_cpu);
    const auto target = target_cpu.to(device);
    const auto ids = draft_cpu.to(device);
    const auto grouped = target.view({1, kVerifyWidth, kVocabSize});
    EXPECT_TRUE(kernel::npu::supports_rejection_sample(grouped, ids, {}, {}));
    const auto fused =
        kernel::npu::rejection_sample(grouped, ids, {}, /*random=*/false, {});
    EXPECT_TRUE(torch::equal(fused.cpu(), expected.next_tokens));

    const auto actual = rejection_sample(params, ids, {}, target);
    EXPECT_TRUE(torch::equal(actual.next_tokens.cpu(), expected.next_tokens));
  }

  {
    constexpr int64_t kDraftTokens = 128;
    constexpr int64_t kVerifyWidth = kDraftTokens + 1;
    constexpr int64_t kVocabSize = 4;
    auto target_cpu = torch::zeros({kVerifyWidth, kVocabSize}, torch::kFloat32);
    auto draft_cpu = torch::empty({1, kDraftTokens}, torch::kInt64);
    for (int64_t i = 0; i < kDraftTokens; ++i) {
      const int64_t token = i % kVocabSize;
      target_cpu[i][token] = 5.0f;
      draft_cpu[0][i] = token;
    }
    // Reject at the 128th draft slot so the fallback path checks tail handling.
    target_cpu[kDraftTokens - 1].zero_();
    target_cpu[kDraftTokens - 1][2] = 5.0f;
    draft_cpu[0][kDraftTokens - 1] = 0;
    target_cpu[kDraftTokens][1] = 5.0f;

    const auto expected = rejection_sample(params, draft_cpu, {}, target_cpu);
    const auto target = target_cpu.to(device);
    const auto ids = draft_cpu.to(device);
    const auto grouped = target.view({1, kVerifyWidth, kVocabSize});
    EXPECT_FALSE(kernel::npu::supports_rejection_sample(grouped, ids, {}, {}));

    const auto actual = rejection_sample(params, ids, {}, target);
    EXPECT_TRUE(torch::equal(actual.next_tokens.cpu(), expected.next_tokens));
    EXPECT_EQ(actual.next_tokens.cpu()[0][kDraftTokens - 1].item<int64_t>(), 2);
    EXPECT_EQ(actual.next_tokens.cpu()[0][kDraftTokens].item<int64_t>(), -1);
  }
}

TEST(RejectionSamplerTest, NpuEmptyDraftUsesTorchPath) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::GREEDY;
  const auto draft_ids =
      torch::empty(/*size=*/{2, 0}, /*options=*/torch::kInt64).to(device);
  const auto target = torch::tensor({{0.0f, 1.0f}, {1.0f, 0.0f}}).to(device);
  EXPECT_FALSE(kernel::npu::supports_rejection_sample(
      target.view({2, 1, 2}), draft_ids, {}, {}));

  const auto output = rejection_sample(params, draft_ids, {}, target);
  EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                           torch::tensor({{1}, {0}},
                                         /*options=*/torch::kInt64)));
}
#endif

#if defined(USE_MLU) || defined(USE_MUSA)
TEST(RejectionSamplerTest, MixedVerifyReturnsTokensAndLogprobs) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Sampling backend device is unavailable";
  }
  const torch::Device device(torch::kPrivateUse1, 0);
  SamplingParameters params;
  params.sampling_mode = SamplingMode::MIXED;
  params.do_sample = torch::tensor({true, false}).to(device);
  params.logprobs = true;
  params.max_top_logprobs = 2;
  const float blocked = -std::numeric_limits<float>::infinity();
  const auto target =
      torch::tensor(
          {{blocked, 0.f}, {0.f, blocked}, {0.f, 0.f}, {blocked, 0.f}})
          .to(device);
  const auto ids = torch::tensor({{-1}, {0}}, torch::kInt32).to(device);
  const auto hidden =
      torch::arange(12, torch::kFloat32).view({4, 3}).to(device);
  const auto output = rejection_sample(params, ids, {}, target, hidden);
  EXPECT_TRUE(torch::equal(output.next_tokens.cpu(),
                           torch::tensor({{1, -1}, {0, 1}}, torch::kInt64)));
  EXPECT_TRUE(
      torch::allclose(output.logprobs.cpu(),
                      torch::tensor({{0.f, 0.f}, {-std::log(2.f), 0.f}})));
  EXPECT_EQ(output.top_tokens.sizes(), torch::IntArrayRef({2, 2, 2}));
  EXPECT_TRUE(torch::equal(output.embeddings, hidden.view({2, 2, 3})));
}
#endif

}  // namespace xllm
