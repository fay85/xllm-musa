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
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ple_cpu.h"

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "layers/mlu/qwen4_exp_ple_test_utils.h"

namespace xllm::layer::qwen4_exp {
namespace {
std::vector<PleCpuEmbeddingShard> make_shards(
    std::span<const int64_t> row_counts,
    int64_t row_bytes) {
  std::vector<PleCpuEmbeddingShard> shards;
  shards.reserve(row_counts.size());
  int64_t first_row = 0;
  for (int64_t rows : row_counts) {
    auto storage = std::make_shared<std::vector<std::byte>>(rows * row_bytes);
    for (int64_t row = 0; row < rows; ++row) {
      for (int64_t column = 0; column < row_bytes; ++column) {
        (*storage)[row * row_bytes + column] =
            static_cast<std::byte>(((first_row + row) * 17 + column) % 256);
      }
    }
    shards.emplace_back(
        PleCpuEmbeddingShard{storage->data(), rows, row_bytes, storage});
    first_row += rows;
  }
  return shards;
}

TEST(Qwen4ExpPleCpuTest, KeepsCurrentEosAndTruncatesOlderPredecessors) {
  auto shards =
      make_shards(std::array<int64_t, 3>{13, 13, 10}, /*row_bytes=*/7);
  PleCpuLookup lookup(std::move(shards),
                      {1, 3, 5},
                      {5, 7, 11, 13},
                      {0, 5, 12, 23},
                      /*heads_per_ngram=*/2,
                      /*eos_token_id=*/99,
                      /*max_tokens=*/4);
  const std::array<int64_t, 4> tokens = {7, 99, 5, 6};
  const std::array<int64_t, 2> history = {2, 3};
  const std::array<int32_t, 1> q_lens = {4};
  std::array<int64_t, 16> actual;
  const int64_t count = lookup.hash_batch(tokens, history, q_lens, actual);
  // E.g. the EOS token hashes with its predecessors: 99 XOR (7*3)=118,
  // then XOR (3*5)=121. The next token's older predecessors become EOS.
  const std::array<int64_t, 16> expected = {
      4, 5, 16, 27, 3, 11, 12, 27, 0, 11, 20, 23, 4, 7, 14, 28};
  EXPECT_EQ(count, 4);
  EXPECT_EQ(actual, expected);
}

TEST(Qwen4ExpPleCpuTest, MatchesTorchForOverflowVariableQueriesAndVerify) {
  const int64_t eos = 42;
  const int64_t limit = std::numeric_limits<int64_t>::max();
  const std::vector<int64_t> multipliers = {limit, limit - 2, 5, limit - 6, -7};
  const std::vector<int64_t> sizes = {5, 7, 11, 13, 17, 19, 23, 29};
  const std::vector<int64_t> offsets = {0, 5, 12, 23, 36, 53, 72, 95};
  const std::vector<int64_t> tokens = {limit, 11, eos, -13, 1, 0, -limit};
  const std::vector<int64_t> histories = {
      1, eos, 3, 4, 10, 11, 12, 13, 20, 21, 22, 23, 30, eos, 32, 33};
  const std::vector<int32_t> q_lens = {1, 4, 0, 2};
  auto shards =
      make_shards(std::array<int64_t, 3>{50, 50, 24}, /*row_bytes=*/9);
  PleCpuLookup lookup(std::move(shards),
                      multipliers,
                      sizes,
                      offsets,
                      /*heads_per_ngram=*/2,
                      eos,
                      /*max_tokens=*/7);
  std::vector<int64_t> actual(tokens.size() * sizes.size());
  EXPECT_EQ(lookup.hash_batch(tokens, histories, q_lens, actual), 7);
  const auto options = torch::TensorOptions().dtype(torch::kLong);
  const auto input = torch::tensor(tokens, options);
  const auto context = torch::tensor(histories, options).reshape({4, 4});
  std::vector<torch::Tensor> expected_sequences;
  expected_sequences.reserve(q_lens.size());
  int64_t begin = 0;
  for (size_t seq = 0; seq < q_lens.size(); ++seq) {
    const int64_t length = q_lens[seq];
    expected_sequences.emplace_back(
        reference_ngram_indices(input.slice(/*dim=*/0, begin, begin + length),
                                context[seq],
                                torch::tensor(multipliers, options),
                                torch::tensor(sizes, options),
                                torch::tensor(offsets, options),
                                /*heads_per_ngram=*/2,
                                eos));
    begin += length;
  }
  const auto expected = torch::cat(expected_sequences, /*dim=*/0).contiguous();
  ASSERT_EQ(expected.numel(), actual.size());
  EXPECT_EQ(std::memcmp(actual.data(),
                        expected.data_ptr<int64_t>(),
                        actual.size() * sizeof(int64_t)),
            0);
}

TEST(Qwen4ExpPleCpuTest, PreservesPaddingAndCopiesRawRowsFromShortShard) {
  auto shards =
      make_shards(std::array<int64_t, 3>{13, 13, 10}, /*row_bytes=*/7);
  PleCpuLookup lookup(std::move(shards),
                      {1, 3, 5},
                      {5, 7, 11, 13},
                      {0, 5, 12, 23},
                      /*heads_per_ngram=*/2,
                      /*eos_token_id=*/99,
                      /*max_tokens=*/4);
  const std::array<int64_t, 4> tokens = {7, 99, 5, 999};
  const std::array<int64_t, 4> history = {2, 3, 4, 5};
  const std::array<int32_t, 2> q_lens = {3, 0};
  std::array<int64_t, 16> indices;
  indices.fill(-1);
  EXPECT_EQ(lookup.hash_batch(tokens, history, q_lens, indices), 3);
  for (size_t index = 12; index < indices.size(); ++index) {
    EXPECT_EQ(indices[index], -1);
  }
  std::array<std::byte, 112> actual;
  actual.fill(std::byte{0xA5});
  EXPECT_EQ(lookup.lookup_batch(tokens, history, q_lens, actual), 3);
  std::array<std::byte, 112> expected;
  expected.fill(std::byte{0xA5});
  lookup.lookup_rows(std::span<const int64_t>(indices.data(), /*count=*/12),
                     expected);
  EXPECT_EQ(std::memcmp(actual.data(), expected.data(), actual.size()), 0);
  for (size_t row = 0; row < 12; ++row) {
    for (size_t column = 0; column < 7; ++column) {
      EXPECT_EQ(actual[row * 7 + column],
                static_cast<std::byte>((indices[row] * 17 + column) % 256));
    }
  }
  for (size_t index = 84; index < actual.size(); ++index) {
    EXPECT_EQ(actual[index], std::byte{0xA5});
  }
}

TEST(Qwen4ExpPleCpuTest, MapsTheMinimumSignedHashToANonnegativeRemainder) {
  auto shards = make_shards(std::array<int64_t, 1>{3}, /*row_bytes=*/2);
  PleCpuLookup lookup(std::move(shards),
                      {1, 0},
                      {3},
                      {0},
                      /*heads_per_ngram=*/1,
                      /*eos_token_id=*/99,
                      /*max_tokens=*/1);
  const std::array<int64_t, 1> tokens = {std::numeric_limits<int64_t>::min()};
  const std::array<int64_t, 1> history = {5};
  const std::array<int32_t, 1> q_lens = {1};
  std::array<int64_t, 1> indices;
  EXPECT_EQ(lookup.hash_batch(tokens, history, q_lens, indices), 1);
  // -2^63 = -3 * 3074457345618258603 + 1.
  EXPECT_EQ(indices.front(), 1);
}

TEST(Qwen4ExpPleCpuTest, RetainsStorageAndHandlesUnevenShardBoundaries) {
  auto shards = make_shards(std::array<int64_t, 3>{7, 11, 5}, /*row_bytes=*/3);
  std::weak_ptr<const void> storage = shards.back().owner;
  PleCpuLookup lookup(std::move(shards),
                      {1, 3},
                      {23},
                      {0},
                      /*heads_per_ngram=*/1,
                      /*eos_token_id=*/99,
                      /*max_tokens=*/1);
  EXPECT_FALSE(storage.expired());
  const std::array<int64_t, 6> indices = {0, 6, 7, 17, 18, 22};
  std::array<std::byte, 18> output;
  lookup.lookup_rows(indices, output);
  for (size_t row = 0; row < indices.size(); ++row) {
    for (size_t column = 0; column < 3; ++column) {
      EXPECT_EQ(output[row * 3 + column],
                static_cast<std::byte>((indices[row] * 17 + column) % 256));
    }
  }
}

TEST(Qwen4ExpPleCpuTest, AcceptsAnEmptyBatchWithoutTouchingOutput) {
  auto shards = make_shards(std::array<int64_t, 1>{7}, /*row_bytes=*/3);
  PleCpuLookup lookup(std::move(shards),
                      {1, 3},
                      {7},
                      {0},
                      /*heads_per_ngram=*/1,
                      /*eos_token_id=*/99,
                      /*max_tokens=*/0);
  std::array<std::byte, 3> output;
  output.fill(std::byte{0xC1});
  EXPECT_EQ(lookup.lookup_batch({}, {}, {}, output), 0);
  EXPECT_EQ(output.front(), std::byte{0xC1});
}

TEST(Qwen4ExpPleCpuTest, RejectsDeviceIndicesOutsideTheTable) {
  auto shards = make_shards(std::array<int64_t, 1>{7}, /*row_bytes=*/3);
  PleCpuLookup lookup(std::move(shards),
                      {1, 3},
                      {7},
                      {0},
                      /*heads_per_ngram=*/1,
                      /*eos_token_id=*/99,
                      /*max_tokens=*/1);
  std::array<std::byte, 3> output;
  const std::array<int64_t, 1> negative = {-1};
  const std::array<int64_t, 1> past_end = {7};
  EXPECT_DEATH(lookup.lookup_rows(negative, output), "index");
  EXPECT_DEATH(lookup.lookup_rows(past_end, output), "index");
}
}  // namespace
}  // namespace xllm::layer::qwen4_exp
