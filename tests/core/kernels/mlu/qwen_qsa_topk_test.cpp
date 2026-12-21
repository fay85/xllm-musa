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
#include "kernels/mlu/bangc/include/qwen_qsa_topk.h"

#include <framework/core/MLUStream.h>
#include <framework/core/device.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "kernels/mlu/bangc/include/qwen_flash_next.h"
#include "kernels/mlu/bangc/include/qwen_qsa_pool_score.h"
#include "kernels/mlu/kpool.h"
#include "platform/platform.h"

namespace xllm::kernel::mlu::bangc {
namespace {
// Independent host oracle: sort original pool IDs, retaining ID order for ties.
// NaN/+inf occupy their TopK ranks and are subsequently replaced with -1.
torch::Tensor expected_ids(const torch::Tensor& scores,
                           const torch::Tensor& visible) {
  const torch::Tensor cpu = scores.cpu().to(torch::kFloat32).contiguous();
  const torch::Tensor lengths = visible.cpu().contiguous();
  torch::Tensor output = torch::full({scores.size(0), 512}, -1, torch::kInt32);
  const auto values = cpu.accessor<float, 2>();
  const auto lens = lengths.accessor<int32_t, 1>();
  auto ids = output.accessor<int32_t, 2>();
  for (int64_t row = 0; row < scores.size(0); ++row) {
    const int64_t complete = std::min<int64_t>(scores.size(1), lens[row] / 4);
    if (complete <= 512) {
      continue;
    }
    std::vector<int32_t> candidates(static_cast<size_t>(complete));
    std::iota(candidates.begin(), candidates.end(), 0);
    std::stable_sort(
        candidates.begin(), candidates.end(), [&](int32_t left, int32_t right) {
          const float a = values[row][left];
          const float b = values[row][right];
          if (std::isnan(a) != std::isnan(b)) {
            return std::isnan(a);
          }
          return a > b;
        });
    for (int64_t column = 0; column < 512; ++column) {
      const int32_t id = candidates[column];
      ids[row][column] = std::isfinite(values[row][id]) ? id : -1;
    }
  }
  return output;
}

TEST(QwenQsaTopkTest, DecodeIndexerPreservesOrderedIdsAndPageSummaries) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261215);
  const torch::Device device(Platform::type_torch(), 0);
  const auto bf16 =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  const auto ints = bf16.dtype(torch::kInt32);
  constexpr int64_t kGroups = 513;
  // The first request closes pool 513, the second is dense, the third has
  // a partial tail and the last is a padded graph row.
  const auto kv = torch::tensor({0, 2052, 4100, 6155, 6155}, ints);
  const auto valid = torch::tensor({3}, ints);
  const auto table =
      torch::arange(4 * 132, ints).reshape({4, 132}).slice(1, 0, 129);
  const auto query = torch::randn({4, 4, 128}, bf16);
  const auto weight = torch::ones({128}, bf16.dtype(torch::kFloat32));
  auto cache = torch::randn({4 * 132, 1, 16, 256}, bf16);
  if (!can_use_qwen_qsa_decode_indexer(
          query, cache, table, kv, valid, weight, kGroups)) {
    GTEST_SKIP() << "Requires the BangC decode indexer";
  }
  auto reference = cache.clone();
  auto metadata = qsa_uniform_metadata(kv, valid, 1, 1, 4, true);
  auto scores = qwen_qsa_pool_score(query,
                                    reference,
                                    table,
                                    metadata.score_offsets,
                                    metadata.visible,
                                    weight,
                                    metadata.commit_bounds,
                                    1,
                                    kGroups,
                                    4,
                                    64,
                                    1e-6,
                                    true);
  auto visible = torch::empty({4}, ints);
  auto ids = torch::empty({4, 512}, ints);
  ASSERT_TRUE(try_qwen_qsa_decode_indexer_out(
      query, cache, table, kv, valid, weight, kGroups, visible, ids));
  EXPECT_TRUE(torch::equal(visible.cpu(), metadata.visible.cpu()));
  // Match the FP32 selection used by the model, including the order of IDs.
  // The BF16 selector sorts by score and skips dense rows.
  const auto expected = select_kpool(scores, 512).to(torch::kInt32);
  EXPECT_TRUE(torch::equal(ids.cpu(), expected.cpu()));
  EXPECT_TRUE(torch::equal(cache.cpu(), reference.cpu()));
}

TEST(QwenQsaTopkTest, DecodeSelectionIgnoresUnusedGraphCapacity) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261216);
  const torch::Device device(Platform::type_torch(), 0);
  const auto bf16 =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  const auto ints = bf16.dtype(torch::kInt32);
  constexpr int32_t kPages = 1088;
  constexpr int32_t kLength = 16381;
  const auto weight = torch::ones({128}, bf16.dtype(torch::kFloat32));
  for (const int32_t batch : {8, 48}) {
    SCOPED_TRACE(batch);
    auto query = torch::randn({batch, 4, 128}, bf16);
    query[0].zero_();
    // No row closes a pool. All rows can share the same read-only pages.
    auto cache = torch::randn({kPages, 1, 16, 256}, bf16);
    const auto table = torch::arange(kPages, ints).repeat({batch, 1});
    const auto kv = torch::arange(batch + 1, ints) * kLength;
    const auto valid = torch::tensor({batch - 1}, ints);
    auto visible = torch::empty({batch}, ints);
    auto expected = torch::empty({batch, 512}, ints);
    auto actual = torch::empty_like(expected);
    constexpr int32_t kGroups = kLength / 4;
    if (!can_use_qwen_qsa_decode_indexer(
            query, cache, table, kv, valid, weight, kGroups)) {
      GTEST_SKIP() << "Requires the BangC decode indexer";
    }
    ASSERT_TRUE(try_qwen_qsa_decode_indexer_out(
        query, cache, table, kv, valid, weight, kGroups, visible, expected));
    ASSERT_TRUE(try_qwen_qsa_decode_indexer_out(
        query, cache, table, kv, valid, weight, kPages * 4, visible, actual));
    EXPECT_TRUE(torch::equal(actual.cpu(), expected.cpu()));
  }
}

TEST(QwenQsaTopkTest, ScoreDtypesAndPerQueryVisibility) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261105);
  const torch::Device device(Platform::type_torch(), 0);
  const std::vector<std::pair<int64_t, int64_t>> shapes = {{1, 513},
                                                           {3, 516},
                                                           {4, 768},
                                                           {7, 1024},
                                                           {16, 1536},
                                                           {32, 1537},
                                                           {64, 8192},
                                                           {128, 8193},
                                                           {512, 1024},
                                                           {2, 16383}};
  for (const torch::ScalarType dtype : {torch::kFloat32, torch::kBFloat16}) {
    for (const auto& [rows, pools] : shapes) {
      SCOPED_TRACE(::testing::Message() << "rows=" << rows << " pools=" << pools
                                        << " dtype=" << dtype);
      const torch::Tensor cpu_scores = torch::randn({rows, pools}).to(dtype);
      torch::Tensor cpu_visible = torch::empty({rows}, torch::kInt32);
      auto lengths = cpu_visible.accessor<int32_t, 1>();
      for (int64_t row = 0; row < rows; ++row) {
        lengths[row] = static_cast<int32_t>(row % 5 == 0   ? 4 * pools
                                            : row % 5 == 1 ? 2051
                                            : row % 5 == 2 ? 2052
                                            : row % 5 == 3 ? 0
                                                           : 4 * pools - 1);
      }
      const torch::Tensor scores = cpu_scores.to(device);
      const torch::Tensor visible = cpu_visible.to(device);
      ASSERT_TRUE(supports_qwen_qsa_topk(scores, visible, 512, 4));
      const torch::Tensor actual = qwen_qsa_topk(scores, visible);
      EXPECT_EQ(actual.scalar_type(), torch::kInt32);
      EXPECT_TRUE(
          torch::equal(actual.cpu(), expected_ids(cpu_scores, cpu_visible)));
    }
  }
}

TEST(QwenQsaTopkTest, ChunkBoundaryMixedVisibilityAndSignedScores) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261105);
  const torch::Device device(Platform::type_torch(), 0);
  constexpr int64_t kRows = 128;
  constexpr int64_t kPools = 8193;
  const torch::Tensor random = torch::randn({kRows, kPools});
  torch::Tensor cpu_visible = torch::empty({kRows}, torch::kInt32);
  auto lengths = cpu_visible.accessor<int32_t, 1>();
  for (int64_t row = 0; row < kRows; ++row) {
    lengths[row] = static_cast<int32_t>(row % 4 == 0   ? 4 * kPools
                                        : row % 4 == 1 ? 2052
                                        : row % 4 == 2 ? 0
                                                       : 4 * (kPools - 1));
  }
  for (const torch::ScalarType dtype : {torch::kFloat32, torch::kBFloat16}) {
    for (const torch::Tensor& input : {random, random.abs(), -random.abs()}) {
      const torch::Tensor scores = input.to(dtype);
      const torch::Tensor actual =
          qwen_qsa_topk(scores.to(device), cpu_visible.to(device));
      EXPECT_TRUE(
          torch::equal(actual.cpu(), expected_ids(scores, cpu_visible)));
    }
  }
}

TEST(QwenQsaTopkTest, TiesNonfiniteAndNoncontiguousInputs) {
  torch::NoGradGuard no_grad;
  const torch::Device device(Platform::type_torch(), 0);
  for (const torch::ScalarType dtype : {torch::kFloat32, torch::kBFloat16}) {
    torch::Tensor storage =
        torch::zeros({4, 1024, 2}, torch::TensorOptions().dtype(dtype));
    torch::Tensor cpu_scores = storage.select(2, 1);
    cpu_scores[0][0] = std::numeric_limits<float>::quiet_NaN();
    cpu_scores[0][1] = std::numeric_limits<float>::infinity();
    cpu_scores[0][2] = -std::numeric_limits<float>::infinity();
    cpu_scores[1].fill_(-std::numeric_limits<float>::infinity());
    const torch::Tensor cpu_visible =
        torch::tensor({4096, 4096, 2051, 2052}, torch::kInt32);
    const torch::Tensor scores = storage.to(device).select(2, 1);
    ASSERT_FALSE(scores.is_contiguous());
    const torch::Tensor actual = qwen_qsa_topk(scores, cpu_visible.to(device));
    EXPECT_TRUE(
        torch::equal(actual.cpu(), expected_ids(cpu_scores, cpu_visible)));
  }
}

TEST(QwenQsaTopkTest, GraphReplaysReadNewScoresAndVisibility) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261105);
  const torch::Device device(Platform::type_torch(), 0);
  torch::Tensor scores =
      torch::randn({4, 1024}).to(torch::kBFloat16).to(device);
  torch::Tensor visible =
      torch::full({4}, 4096, scores.options().dtype(torch::kInt32));
  torch_mlu::synchronize();
  torch_mlu::mlu::MLUStreamGuard guard(torch_mlu::getStreamFromPool(false, 0));
  torch::Tensor actual = qwen_qsa_topk(scores, visible);
  torch_mlu::synchronize();
  torch_mlu::MLUGraph graph;
  graph.capture_begin();
  actual = qwen_qsa_topk(scores, visible);
  graph.capture_end();
  for (const int32_t length : {0, 2051, 2052, 4096, 2052}) {
    visible.fill_(length);
    scores.copy_(scores.flip({1}));
    graph.replay();
    torch_mlu::synchronize();
    EXPECT_TRUE(torch::equal(actual.cpu(), expected_ids(scores, visible)));
  }
}

TEST(QwenQsaTopkTest, UnsupportedDomainsAreRejectedBeforeExecution) {
  const torch::Device device(Platform::type_torch(), 0);
  const torch::Tensor scores =
      torch::zeros({1, 1024}, torch::TensorOptions().device(device));
  const torch::Tensor visible =
      torch::full({1}, 4096, scores.options().dtype(torch::kInt32));
  EXPECT_FALSE(
      supports_qwen_qsa_topk(scores, visible.to(torch::kInt64), 512, 4));
  EXPECT_FALSE(supports_qwen_qsa_topk(scores, visible, 256, 4));
  EXPECT_FALSE(supports_qwen_qsa_topk(scores, visible, 512, 8));
  EXPECT_FALSE(
      supports_qwen_qsa_topk(scores.narrow(1, 0, 512), visible, 512, 4));
  EXPECT_FALSE(
      supports_qwen_qsa_topk(scores.to(torch::kFloat16), visible, 512, 4));
}
}  // namespace
}  // namespace xllm::kernel::mlu::bangc
