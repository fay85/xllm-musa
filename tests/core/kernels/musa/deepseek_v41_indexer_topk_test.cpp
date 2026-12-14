/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/deepseek_v41_indexer_topk.h"

#include <gtest/gtest.h>
#include <musa_runtime_api.h>
#include <torch_musa/csrc/core/MUSAHooksInterface.h>

#include <cstdint>
#include <optional>

namespace xllm::kernel::musa {
namespace {

TEST(DeepseekV41IndexerTopkTest, PreservesLowBitsAtMultiblockWidth) {
  int device_count = 0;
  if (musaGetDeviceCount(&device_count) != musaSuccess || device_count == 0) {
    GTEST_SKIP() << "MUSA device unavailable";
  }
  at::detail::getMUSAHooks().initMUSA();
  const torch::Device device(torch::kPrivateUse1, 0);
  constexpr int32_t kWidth = 4096;
  constexpr int32_t kTopK = 32;
  // Every score rounds to 1 in BF16. The winning columns differ only
  // in the low FP32 bits, and the two rows have different visible ends.
  const auto row = 1.0f + torch::arange(kWidth, torch::kFloat32) * 0x1p-23f;
  const auto scores = torch::stack({row, row}).to(device);
  const auto visible =
      torch::tensor({kWidth, kWidth / 2}, torch::kInt32).to(device);
  const auto expected = torch::stack(
      {torch::arange(kWidth - kTopK, kWidth, torch::kInt32),
       torch::arange(kWidth / 2 - kTopK, kWidth / 2, torch::kInt32)});
  const auto actual =
      deepseek_v41_indexer_select_native(scores, visible, kTopK, std::nullopt);
  EXPECT_TRUE(torch::equal(actual.cpu(), expected));

  // An explicit BF16 guarantee still permits the optimized implementation.
  const auto rounded = torch::ones_like(scores);
  const auto ties =
      deepseek_v41_indexer_select_native(rounded,
                                         visible,
                                         kTopK,
                                         std::nullopt,
                                         /*pos_ratio=*/0,
                                         /*bf16_scores_guaranteed=*/true);
  EXPECT_TRUE(torch::equal(ties.cpu(),
                           torch::arange(kTopK, torch::kInt32).repeat({2, 1})));
}

}  // namespace
}  // namespace xllm::kernel::musa
