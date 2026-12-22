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

#include <cnrt.h>
#include <framework/core/MLUStream.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include "core/layers/mlu/qwen4_exp/qwen4_exp_ple_cpu.h"
#include "layers/mlu/qwen4_exp_ple_test_utils.h"

namespace xllm::layer::qwen4_exp {
namespace {

constexpr int64_t kBatch = 16;
constexpr int64_t kQuery = 4;
constexpr int64_t kTokens = kBatch * kQuery;
constexpr int64_t kHeads = 16;

enum class LookupMode : int32_t { TORCH_CPU, INTEGER_CPU };

std::vector<int64_t> integers(const torch::Tensor& tensor) {
  const int64_t* data = tensor.data_ptr<int64_t>();
  return {data, data + tensor.numel()};
}

class LookupTable final {
 public:
  LookupTable() {
    shards_.emplace_back(torch::arange(4096 * 160, torch::kInt16)
                             .reshape({4096, 160})
                             .view(torch::kBFloat16));
    multipliers_ = torch::tensor({17, 31, 53}, torch::kInt64);
    sizes_ = torch::full({kHeads}, 251, torch::kInt64);
    offsets_ = torch::arange(kHeads, torch::kInt64) * 251;
  }

  std::unique_ptr<PleCpuLookup> lookup(int64_t eos) const {
    std::vector<PleCpuEmbeddingShard> descriptors;
    descriptors.reserve(shards_.size());
    for (const torch::Tensor& shard : shards_) {
      descriptors.emplace_back(PleCpuEmbeddingShard{
          shard.data_ptr(),
          shard.size(0),
          shard.size(1) * static_cast<int64_t>(shard.element_size()),
          std::make_shared<torch::Tensor>(shard)});
    }
    return std::make_unique<PleCpuLookup>(std::move(descriptors),
                                          integers(multipliers_),
                                          integers(sizes_),
                                          integers(offsets_),
                                          /*heads_per_ngram=*/8,
                                          eos,
                                          kTokens);
  }

  std::vector<torch::Tensor> shards_;
  torch::Tensor multipliers_;
  torch::Tensor sizes_;
  torch::Tensor offsets_;
};

class LookupPipeline final {
 public:
  LookupPipeline(const LookupTable& table, LookupMode mode, int64_t eos)
      : table_(table), mode_(mode), eos_(eos), lookup_(table.lookup(eos)) {
    auto host = torch::TensorOptions().device(torch::kCPU).pinned_memory(true);
    auto device =
        host.device(torch::Device(torch::kPrivateUse1, 0)).pinned_memory(false);
    host_tokens_ = torch::empty({kTokens}, host.dtype(torch::kInt64));
    host_history_ = torch::empty({kBatch, 2}, host.dtype(torch::kInt64));
    host_output_ =
        torch::empty({kTokens, kHeads * table.shards_.front().size(1)},
                     host.dtype(torch::kBFloat16));
    host_verify_ =
        torch::empty_like(host_output_, host.dtype(torch::kBFloat16));
    input_ = torch::zeros({kTokens}, device.dtype(torch::kInt64));
    tokens_ = torch::empty_like(input_);
    output_ = torch::empty_like(host_output_, device.dtype(torch::kBFloat16));
    q_lens_.assign(kBatch, kQuery);
    host_history_.fill_(eos);
    run();
    torch_mlu::getCurrentMLUStream().synchronize();
    {
      torch_mlu::mlu::MLUStreamGuard guard(
          torch_mlu::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0));
      graph_.capture_begin();
      run();
      graph_.capture_end();
    }
  }

  void set_input(const torch::Tensor& tokens, const torch::Tensor& history) {
    input_.copy_(tokens);
    host_history_.copy_(history);
    torch_mlu::getCurrentMLUStream().synchronize();
  }

  void replay() {
    graph_.replay();
    torch_mlu::getCurrentMLUStream().synchronize();
    CHECK(!failed_.load()) << error_;
  }

  torch::Tensor result() {
    host_verify_.copy_(output_, /*non_blocking=*/true);
    torch_mlu::getCurrentMLUStream().synchronize();
    return host_verify_;
  }

 private:
  void run() {
    tokens_.copy_(input_);
    host_tokens_.copy_(tokens_, /*non_blocking=*/true);
    CHECK_EQ(cnrtInvokeHostFunc(
                 torch_mlu::getCurrentMLUStream().stream(), callback, this),
             cnrtSuccess);
    output_.copy_(host_output_, /*non_blocking=*/true);
  }

  static void callback(void* data) noexcept {
    auto& state = *static_cast<LookupPipeline*>(data);
    try {
      if (state.mode_ == LookupMode::TORCH_CPU) {
        torch::NoGradGuard guard;
        int64_t begin = 0;
        const int64_t rows = state.table_.shards_.front().size(0);
        const int64_t bytes = state.lookup_->row_bytes();
        for (int32_t length : state.q_lens_) {
          const int64_t seq = begin / kQuery;
          torch::Tensor ids =
              reference_ngram_indices(
                  state.host_tokens_.slice(/*dim=*/0, begin, begin + length),
                  state.host_history_[seq],
                  state.table_.multipliers_,
                  state.table_.sizes_,
                  state.table_.offsets_,
                  /*heads_per_ngram=*/8,
                  state.eos_)
                  .flatten();
          auto* output =
              static_cast<std::byte*>(state.host_output_.data_ptr()) +
              begin * kHeads * bytes;
          for (int64_t row = 0; row < ids.numel(); ++row) {
            const int64_t id = ids.data_ptr<int64_t>()[row];
            const torch::Tensor& shard = state.table_.shards_.at(id / rows);
            std::memcpy(output + row * bytes,
                        static_cast<const std::byte*>(shard.data_ptr()) +
                            (id % rows) * bytes,
                        bytes);
          }
          begin += length;
        }
      } else {
        std::span<std::byte> output{
            static_cast<std::byte*>(state.host_output_.data_ptr()),
            static_cast<size_t>(state.host_output_.numel()) *
                state.host_output_.element_size()};
        state.lookup_->lookup_batch(
            {state.host_tokens_.data_ptr<int64_t>(), kTokens},
            {state.host_history_.data_ptr<int64_t>(), kBatch * 2},
            state.q_lens_,
            output);
      }
    } catch (const std::exception& error) {
      std::snprintf(state.error_, sizeof(state.error_), "%s", error.what());
      state.failed_.store(true);
    }
  }

  const LookupTable& table_;
  LookupMode mode_;
  int64_t eos_;
  std::unique_ptr<PleCpuLookup> lookup_;
  std::vector<int32_t> q_lens_;
  torch::Tensor input_, tokens_, output_;
  torch::Tensor host_tokens_, host_history_, host_output_;
  torch::Tensor host_verify_;
  torch_mlu::MLUGraph graph_;
  std::atomic<bool> failed_{false};
  char error_[512] = {};
};

TEST(Qwen4PleLookupTest, ReplayMatchesTorchRowsWithChangingLexicalHistory) {
  LookupTable table;
  constexpr int64_t eos = 7;
  constexpr int64_t vocab = 1024;
  LookupPipeline reference(table, LookupMode::TORCH_CPU, eos);
  LookupPipeline candidate(table, LookupMode::INTEGER_CPU, eos);
  torch::manual_seed(85123);
  for (int64_t sample = 0; sample < 8; ++sample) {
    torch::Tensor tokens = torch::randint(vocab, {kTokens}, torch::kInt64);
    torch::Tensor history = torch::randint(vocab, {kBatch, 2}, torch::kInt64);
    tokens[(sample * 13) % kTokens].fill_(eos);
    history[sample % kBatch][sample % 2].fill_(eos);
    reference.set_input(tokens, history);
    candidate.set_input(tokens, history);
    reference.replay();
    candidate.replay();
    const auto expected = reference.result();
    const auto actual = candidate.result();
    ASSERT_EQ(actual.sizes(), expected.sizes());
    EXPECT_EQ(
        std::memcmp(expected.data_ptr(), actual.data_ptr(), expected.nbytes()),
        0);
  }
}

}  // namespace
}  // namespace xllm::layer::qwen4_exp
