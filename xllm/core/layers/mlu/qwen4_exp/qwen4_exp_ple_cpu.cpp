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

#include <glog/logging.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <utility>

namespace xllm::layer::qwen4_exp {
namespace {
int64_t checked_product(int64_t left, int64_t right) {
  CHECK_GE(left, 0);
  CHECK_GT(right, 0);
  CHECK_LE(left, std::numeric_limits<int64_t>::max() / right);
  return left * right;
}

int64_t token_count(std::span<const int32_t> q_lens) {
  int64_t count = 0;
  for (int32_t length : q_lens) {
    CHECK_GE(length, 0);
    CHECK_LE(count, std::numeric_limits<int64_t>::max() - length);
    count += length;
  }
  return count;
}
}  // namespace

PleCpuLookup::PleCpuLookup(std::vector<PleCpuEmbeddingShard> shards,
                           std::vector<int64_t> multipliers,
                           std::vector<int64_t> vocab_sizes,
                           std::vector<int64_t> offsets,
                           int64_t heads_per_ngram,
                           int64_t eos_token_id,
                           int64_t max_tokens)
    : multipliers_(std::move(multipliers)),
      vocab_sizes_(std::move(vocab_sizes)),
      offsets_(std::move(offsets)),
      heads_per_ngram_(heads_per_ngram),
      eos_token_id_(eos_token_id) {
  CHECK_GE(multipliers_.size(), 2);
  CHECK_GT(heads_per_ngram_, 0);
  CHECK_EQ(vocab_sizes_.size(),
           checked_product(history_length(), heads_per_ngram_));
  CHECK_EQ(offsets_.size(), vocab_sizes_.size());
  CHECK(!shards.empty());
  row_bytes_ = shards.front().row_bytes;
  CHECK_GT(row_bytes_, 0);
  shards_.reserve(shards.size());
  for (auto& shard : shards) {
    CHECK(shard.data != nullptr);
    CHECK(shard.owner != nullptr);
    CHECK_GT(shard.rows, 0);
    CHECK_EQ(shard.row_bytes, row_bytes_);
    checked_product(shard.rows, row_bytes_);
    CHECK_LE(total_rows_, std::numeric_limits<int64_t>::max() - shard.rows);
    shards_.emplace_back(CachedShard{static_cast<const std::byte*>(shard.data),
                                     total_rows_,
                                     total_rows_ + shard.rows,
                                     std::move(shard.owner)});
    total_rows_ += shard.rows;
  }
  // Checkpoint shards have a common row count except for the shorter last
  // shard.
  const int64_t shard_rows = shards.front().rows;
  const bool regular =
      std::all_of(shards.begin(),
                  shards.end() - 1,
                  [shard_rows](const PleCpuEmbeddingShard& shard) {
                    return shard.rows == shard_rows;
                  }) &&
      shards.back().rows <= shard_rows;
  regular_shard_rows_ = regular ? shard_rows : 0;
  for (size_t head = 0; head < vocab_sizes_.size(); ++head) {
    CHECK_GT(vocab_sizes_[head], 0);
    CHECK_GE(offsets_[head], 0);
    CHECK_LE(vocab_sizes_[head], total_rows_);
    CHECK_LE(offsets_[head], total_rows_ - vocab_sizes_[head]);
  }
  indices_.resize(checked_product(max_tokens, num_heads()));
}

int64_t PleCpuLookup::hash_batch(std::span<const int64_t> tokens,
                                 std::span<const int64_t> histories,
                                 std::span<const int32_t> q_lens,
                                 std::span<int64_t> indices) const {
  const int64_t count = token_count(q_lens);
  const int64_t heads = num_heads();
  const int64_t context_length = history_length();
  CHECK_LE(count, tokens.size());
  CHECK_LE(checked_product(count, heads), indices.size());
  CHECK_LE(checked_product(static_cast<int64_t>(q_lens.size()), context_length),
           histories.size());
  int64_t begin = 0;
  for (size_t seq = 0; seq < q_lens.size(); ++seq) {
    const int64_t length = q_lens[seq];
    const int64_t* history = histories.data() + seq * context_length;
    for (int64_t pos = 0; pos < length; ++pos) {
      // Unsigned arithmetic explicitly implements Torch int64 wraparound.
      uint64_t mixed = static_cast<uint64_t>(tokens[begin + pos]) *
                       static_cast<uint64_t>(multipliers_[0]);
      bool crossed_eos = false;
      for (int64_t shift = 1; shift <= context_length; ++shift) {
        const int64_t prior = pos >= shift
                                  ? tokens[begin + pos - shift]
                                  : history[context_length + pos - shift];
        crossed_eos = crossed_eos || prior == eos_token_id_;
        const int64_t lexical_token = crossed_eos ? eos_token_id_ : prior;
        mixed ^= static_cast<uint64_t>(lexical_token) *
                 static_cast<uint64_t>(multipliers_[shift]);
        // bit_cast preserves the signed interpretation without signed overflow.
        const int64_t signed_hash = std::bit_cast<int64_t>(mixed);
        const int64_t head_begin = (shift - 1) * heads_per_ngram_;
        for (int64_t local_head = 0; local_head < heads_per_ngram_;
             ++local_head) {
          const int64_t head = head_begin + local_head;
          const int64_t modulus = vocab_sizes_[head];
          const int64_t remainder = signed_hash % modulus;
          const int64_t nonnegative =
              remainder < 0 ? remainder + modulus : remainder;
          indices[(begin + pos) * heads + head] = nonnegative + offsets_[head];
        }
      }
    }
    begin += length;
  }
  return count;
}

void PleCpuLookup::lookup_rows(std::span<const int64_t> indices,
                               std::span<std::byte> output) const {
  CHECK_LE(checked_product(static_cast<int64_t>(indices.size()), row_bytes_),
           output.size());
  std::byte* destination = output.data();
  for (int64_t index : indices) {
    CHECK_GE(index, 0);
    CHECK_LT(index, total_rows_);
    const auto& shard =
        regular_shard_rows_ > 0
            ? shards_[index / regular_shard_rows_]
            : *std::upper_bound(shards_.begin(),
                                shards_.end(),
                                index,
                                [](int64_t row, const CachedShard& candidate) {
                                  return row < candidate.end;
                                });
    const int64_t byte_offset = (index - shard.begin) * row_bytes_;
    std::memcpy(destination, shard.data + byte_offset, row_bytes_);
    destination += row_bytes_;
  }
}

int64_t PleCpuLookup::lookup_batch(std::span<const int64_t> tokens,
                                   std::span<const int64_t> histories,
                                   std::span<const int32_t> q_lens,
                                   std::span<std::byte> output) {
  const int64_t count = hash_batch(tokens, histories, q_lens, indices_);
  lookup_rows(std::span<const int64_t>(indices_.data(), count * num_heads()),
              output);
  return count;
}

}  // namespace xllm::layer::qwen4_exp
