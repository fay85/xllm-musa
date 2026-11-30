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

#include "core/layers/musa/glm5_next/glm5_next_mla_attention.h"

#include <ATen/ThreadLocalState.h>
#include <c10/core/StreamGuard.h>
#include <gtest/gtest.h>
#include <musa_runtime_api.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAHooksInterface.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <future>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/framework/kv_cache/kv_cache_estimation.h"
#include "core/framework/kv_cache/kv_cache_shape.h"
#include "core/framework/kv_cache/kv_cache_utils.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/layers/musa/glm5_next/glm5_next_decoder_layer.h"
#include "core/layers/musa/glm5_next/glm5_next_graph_policy.h"
#include "core/layers/musa/musa_mega_moe.h"
#include "core/layers/musa/routed_moe_gate.h"
#include "core/platform/musa_graph_handle.h"
#include "models/llm/musa/glm5_next.h"

namespace xllm::layer {
namespace {
using Weights = std::unordered_map<std::string, torch::Tensor>;
using Selection = kernel::musa::Glm5NextIndexerSelection;

class GlmSparseTest : public ::testing::Test {
 protected:
  void SetUp() override {
    at::detail::getMUSAHooks().initMUSA();
    torch::manual_seed(53);
    stream_ = c10::musa::getStreamFromPool(false, 0);
    guard_ = std::make_unique<c10::StreamGuard>(stream_.unwrap());
  }
  torch::NoGradGuard no_grad_;
  torch::Device device_{torch::kPrivateUse1, 0};
  c10::musa::MUSAStream stream_ = c10::musa::getDefaultMUSAStream();
  std::unique_ptr<c10::StreamGuard> guard_;
};

// CPU reference uses scalar Hadamard/scoring and never calls CPU BLAS.
std::array<float, 128> rotate(std::array<float, 128> input) {
  for (int32_t stride = 1; stride < 128; stride *= 2) {
    const auto previous = input;
    for (int32_t lane = 0; lane < 128; ++lane) {
      input[lane] = (lane & stride) ? previous[lane ^ stride] - previous[lane]
                                    : previous[lane] + previous[lane ^ stride];
    }
  }
  for (float& value : input) {
    value = static_cast<float>(c10::BFloat16(value * 0.08838834764831845f));
  }
  return input;
}

std::array<float, 128> quantize(std::array<float, 128> input) {
  float maximum = 1e-4;
  for (float value : input) {
    maximum = std::max(maximum, std::abs(value));
  }
  const float scale = std::exp2(std::ceil(std::log2(maximum / 448.0f)));
  for (float& value : input) {
    value = static_cast<float>(c10::Float8_e4m3fn(value / scale)) * scale;
  }
  return input;
}

torch::Tensor decode_index_cache(const torch::Tensor& cache) {
  auto bytes = cache.cpu().view({-1, 64 * 132});
  auto values = bytes.narrow(1, 0, 64 * 128)
                    .contiguous()
                    .view(torch::kFloat8_e4m3fn)
                    .to(torch::kFloat32)
                    .view({-1, 64, 128});
  auto scales = bytes.narrow(1, 64 * 128, 64 * 4)
                    .contiguous()
                    .view(torch::kFloat32)
                    .view({-1, 64, 1});
  return (values * scales).view({-1, 128});
}

torch::Tensor pool_reference(const torch::Tensor& keys,
                             const torch::Tensor& gates,
                             const torch::Tensor& ape) {
  auto k = keys.cpu().to(torch::kFloat32).contiguous();
  auto g = gates.cpu().to(torch::kFloat32).contiguous();
  auto a = ape.cpu().to(torch::kFloat32).contiguous();
  auto out = torch::empty({k.size(0) / 4, 128}, torch::kFloat32);
  for (int64_t pool = 0; pool < out.size(0); ++pool) {
    std::array<float, 128> value{};
    for (int64_t d = 0; d < 128; ++d) {
      float maximum = -INFINITY;
      for (int64_t j = 0; j < 4; ++j) {
        maximum = std::max(maximum,
                           g.data_ptr<float>()[(pool * 4 + j) * 128 + d] +
                               a.data_ptr<float>()[j * 128 + d]);
      }
      float numerator = 0, denominator = 0;
      for (int64_t j = 0; j < 4; ++j) {
        const float p = std::exp(g.data_ptr<float>()[(pool * 4 + j) * 128 + d] +
                                 a.data_ptr<float>()[j * 128 + d] - maximum);
        numerator += p * k.data_ptr<float>()[(pool * 4 + j) * 128 + d];
        denominator += p;
      }
      value[d] = static_cast<float>(c10::BFloat16(numerator / denominator));
    }
    value = quantize(rotate(value));
    std::copy(value.begin(), value.end(), out.data_ptr<float>() + pool * 128);
  }
  return out;
}

std::vector<int64_t> reference_tokens(const torch::Tensor& query,
                                      const torch::Tensor& weights,
                                      const torch::Tensor& pools,
                                      int64_t position,
                                      int64_t topk) {
  std::vector<int64_t> tokens;
  if (position + 1 <= topk) {
    tokens.resize(position + 1);
    std::iota(tokens.begin(), tokens.end(), 0);
    return tokens;
  }
  auto q = query.cpu().to(torch::kFloat32).contiguous();
  auto w = weights.cpu().to(torch::kFloat32).contiguous();
  std::vector<double> scores((position + 1) / 4, 0);
  for (int64_t h = 0; h < 32; ++h) {
    std::array<float, 128> value{};
    std::copy_n(q.data_ptr<float>() + h * 128, 128, value.begin());
    value = quantize(rotate(value));
    for (int64_t p = 0; p < static_cast<int64_t>(scores.size()); ++p) {
      double dot = 0;
      for (int64_t d = 0; d < 128; ++d) {
        dot += value[d] * pools.data_ptr<float>()[p * 128 + d];
      }
      scores[p] += w.data_ptr<float>()[h] * std::max(dot, 0.0) / 64.0;
    }
  }
  std::vector<int64_t> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
    return scores[a] > scores[b];
  });
  for (int64_t i = 0; i < std::min<int64_t>(topk / 4, order.size()); ++i) {
    for (int64_t j = 0; j < 4; ++j) {
      tokens.push_back(order[i] * 4 + j);
    }
  }
  for (int64_t j = ((position + 1) / 4) * 4; j <= position; ++j) {
    tokens.push_back(j);
  }
  std::sort(tokens.begin(), tokens.end());
  return tokens;
}

std::vector<int64_t> selected_tokens(const Selection& selection, int64_t row) {
  auto values = selection.tokens[row].cpu().contiguous();
  std::vector<int64_t> result;
  for (int64_t i = 0; i < values.numel(); ++i) {
    const int32_t token = values.data_ptr<int32_t>()[i];
    if (token >= 0) {
      result.push_back(token);
    }
  }
  std::sort(result.begin(), result.end());
  return result;
}

TEST_F(GlmSparseTest, ParallelIndexPoolMatchesDecodeWithPaddingAndTailRestore) {
  const auto opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto q = torch::randn({20, 32, 128}, opts);
  auto k = torch::randn({20, 128}, opts);
  auto gates = torch::randn({20, 128}, opts);
  auto weights = torch::randn({20, 32}, opts.dtype(torch::kFloat32));
  auto ape = torch::randn({4, 128}, opts.dtype(torch::kFloat32));
  auto positions = torch::tensor(
      {0, 1, -1, 2, 3, 4, 5, -1, -1, -1, -1, -1, 6, 7, 8, 9, 10, 11, -1, -1},
      opts.dtype(torch::kInt64));
  auto table = torch::tensor({{1}}, opts.dtype(torch::kInt32));
  auto parallel_cache =
      torch::zeros({2, 64, 1, 132}, opts.dtype(torch::kUInt8));
  auto serial_cache = torch::zeros_like(parallel_cache);
  auto parallel_tail = torch::randn({3, 2, 4, 128}, opts);
  auto serial_tail = parallel_tail.clone();
  auto one = torch::tensor({0, 1}, opts.dtype(torch::kInt32));
  for (int32_t phase = 0; phase < 2; ++phase) {
    const int64_t start = phase == 0 ? 0 : 12;
    const int64_t count = phase == 0 ? 12 : 8;
    auto ids = torch::tensor({phase + 1}, opts.dtype(torch::kInt32));
    auto read_ids = torch::tensor({1}, opts.dtype(torch::kInt32));
    auto cu = torch::tensor({0, static_cast<int32_t>(count)},
                            opts.dtype(torch::kInt32));
    auto actual =
        kernel::musa::glm5_next_indexer(q.narrow(0, start, count),
                                        k.narrow(0, start, count),
                                        gates.narrow(0, start, count),
                                        weights.narrow(0, start, count),
                                        ape,
                                        positions.narrow(0, start, count),
                                        cu,
                                        ids,
                                        read_ids,
                                        table,
                                        parallel_cache,
                                        parallel_tail,
                                        12,
                                        2048);
    for (int64_t offset = 0; offset < count; ++offset) {
      const int64_t row = start + offset;
      auto expected =
          kernel::musa::glm5_next_indexer(q.narrow(0, row, 1),
                                          k.narrow(0, row, 1),
                                          gates.narrow(0, row, 1),
                                          weights.narrow(0, row, 1),
                                          ape,
                                          positions.narrow(0, row, 1),
                                          one,
                                          ids,
                                          offset == 0 ? read_ids : ids,
                                          table,
                                          serial_cache,
                                          serial_tail,
                                          12,
                                          2048);
      EXPECT_EQ(selected_tokens(actual, offset), selected_tokens(expected, 0));
    }
    ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
    EXPECT_TRUE(torch::equal(parallel_cache.cpu(), serial_cache.cpu()));
    EXPECT_TRUE(torch::equal(parallel_tail.cpu(), serial_tail.cpu()));
  }
}

TEST_F(GlmSparseTest, IndexPoolMatchesFormulaAcrossPageAndRequestBoundaries) {
  auto opts = torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto q = torch::randn({526, 32, 128}, opts) * 0.1;
  auto k = torch::randn({526, 128}, opts) * 0.1;
  auto gate = torch::randn({526, 128}, opts) * 0.2;
  auto weights = torch::randn({526, 32}, opts.dtype(torch::kFloat32)) * 0.1;
  auto ape = torch::randn({4, 128}, opts.dtype(torch::kFloat32)) * 0.1;
  auto positions = torch::cat({torch::arange(257, torch::kInt64),
                               torch::arange(269, torch::kInt64)})
                       .to(device_);
  auto table = torch::tensor({{1, 3}, {0, 2}}, torch::kInt32).to(device_);
  auto cu = torch::tensor({0, 257, 526}, torch::kInt32).to(device_);
  auto ids = torch::tensor({1, 2}, torch::kInt32).to(device_);
  auto cache = torch::zeros({4, 64, 1, 132}, opts.dtype(torch::kUInt8));
  auto tail = torch::zeros({3, 2, 4, 128}, opts);
  auto selected = kernel::musa::glm5_next_indexer(q,
                                                  k,
                                                  gate,
                                                  weights,
                                                  ape,
                                                  positions,
                                                  cu,
                                                  ids,
                                                  ids,
                                                  table,
                                                  cache,
                                                  tail,
                                                  269,
                                                  8);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  auto decoded = decode_index_cache(cache);
  for (int64_t request = 0; request < 2; ++request) {
    const int64_t offset = request == 0 ? 0 : 257;
    const int64_t size = request == 0 ? 257 : 269;
    auto expected = pool_reference(
        k.narrow(0, offset, size), gate.narrow(0, offset, size), ape);
    auto actual = torch::empty_like(expected);
    for (int64_t p = 0; p < expected.size(0); ++p) {
      const int64_t page = request == 0 ? (p < 64 ? 1 : 3) : (p < 64 ? 0 : 2);
      actual[p].copy_(decoded[page * 64 + p % 64]);
    }
    EXPECT_TRUE(torch::allclose(actual, expected, 0.08, 0.004));
    for (int64_t position : {0, 3, 7, 8, 10, 11, 12, 254, 255, 256}) {
      SCOPED_TRACE(::testing::Message()
                   << "req=" << request << " pos=" << position);
      EXPECT_EQ(selected_tokens(selected, offset + position),
                reference_tokens(q[offset + position],
                                 weights[offset + position],
                                 actual,
                                 position,
                                 8));
    }
  }
  EXPECT_EQ(tail[0].cpu().abs().sum().item<float>(), 0);
}

TEST_F(GlmSparseTest, ProductionTop512PoolsExpands2048TokensAndThreeTokenTail) {
  auto opts = torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto q = torch::randn({2053, 32, 128}, opts) * 0.1;
  auto k = torch::randn({2053, 128}, opts) * 0.1;
  auto gates = torch::randn({2053, 128}, opts) * 0.2;
  auto weights = torch::randn({2053, 32}, opts.dtype(torch::kFloat32)) * 0.1;
  auto ape = torch::randn({4, 128}, opts.dtype(torch::kFloat32)) * 0.1;
  auto positions = torch::arange(2053, opts.dtype(torch::kInt64));
  auto cu = torch::tensor({0, 2053}, torch::kInt32).to(device_);
  auto states = torch::tensor({1}, torch::kInt32).to(device_);
  auto table = torch::arange(9, opts.dtype(torch::kInt32)).unsqueeze(0);
  auto cache = torch::zeros({9, 64, 1, 132}, opts.dtype(torch::kUInt8));
  auto tail = torch::zeros({2, 2, 4, 128}, opts);
  auto selected = kernel::musa::glm5_next_indexer(q,
                                                  k,
                                                  gates,
                                                  weights,
                                                  ape,
                                                  positions,
                                                  cu,
                                                  states,
                                                  states,
                                                  table,
                                                  cache,
                                                  tail,
                                                  2053,
                                                  2048);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  auto pools = decode_index_cache(cache);
  EXPECT_EQ(selected.tokens.size(1), 2176);
  EXPECT_EQ(selected.lengths[2050].cpu().item<int32_t>(), 2051);
  for (int64_t position : {2047, 2048, 2049, 2050, 2051, 2052}) {
    SCOPED_TRACE(position);
    EXPECT_EQ(selected_tokens(selected, position),
              reference_tokens(
                  q[position], weights[position], pools, position, 2048));
  }
}

TEST_F(GlmSparseTest, EqualIndexScoresChooseLowestVisiblePoolsInLogicalOrder) {
  constexpr int64_t kPools = 17000;
  constexpr int64_t kTopTokens = 1024;
  constexpr int64_t kContext = kPools * 4 + 3;
  constexpr int64_t kPages = (kContext + 255) / 256;
  const auto opts = torch::TensorOptions().device(device_);
  auto query = torch::zeros({1, 32, 128}, opts.dtype(torch::kBFloat16));
  auto weights = torch::ones({1, 32}, opts.dtype(torch::kFloat32));
  auto cache = torch::zeros({kPages, 64, 1, 132}, opts.dtype(torch::kUInt8));
  auto table = torch::arange(kPages, opts.dtype(torch::kInt32)).unsqueeze(0);
  auto positions = torch::full({1}, kContext - 1, opts.dtype(torch::kInt64));
  auto rows = torch::zeros({1}, opts.dtype(torch::kInt32));
  auto expected =
      torch::cat({torch::arange(kTopTokens, torch::kInt32),
                  torch::arange(kContext - 3, kContext, torch::kInt32)});
  for (int repeat = 0; repeat < 4; ++repeat) {
    auto result = kernel::musa::glm5_next_indexer_select(
        query, weights, positions, rows, table, cache, kContext, kTopTokens);
    EXPECT_EQ(result.lengths.cpu().item<int32_t>(), expected.numel());
    EXPECT_TRUE(torch::equal(
        result.tokens[0].narrow(0, 0, expected.numel()).cpu(), expected));
  }
}

TEST_F(GlmSparseTest, NonpagedSelectionRespectsRequestAndCausalEnd) {
  // The first request has increasing key scales, the second decreasing ones.
  // Their Q rows alternate so a single MQA tile spans both logical prefixes.
  constexpr int64_t kPages = 12;
  const auto opts = torch::TensorOptions().device(device_);
  auto pages = torch::arange(kPages, torch::kInt32).flip({0});
  auto table = torch::stack({pages, pages + kPages});
  table[1][11] = -1;
  auto bytes = torch::full({2 * kPages, 64 * 132}, 0x38, torch::kUInt8);
  auto scales = torch::arange(1, kPages * 64 + 1, torch::kFloat32);
  scales = torch::cat({scales.view({kPages, 64}).flip({0}),
                       scales.flip({0}).view({kPages, 64}).flip({0})});
  bytes.narrow(1, 64 * 128, 64 * 4).copy_(scales.view(torch::kUInt8));
  auto cache = bytes.view({2 * kPages, 64, 1, 132}).to(device_);
  auto positions =
      torch::tensor({0, 2047, 2048, 2303, 2306, 2702, 2998, -1}, torch::kInt64);
  auto rows = torch::tensor({0, 1, 0, 1, 0, 1, 0, -1}, torch::kInt32);
  const int64_t count = positions.numel();
  auto q = torch::zeros({count, 32, 128}, opts.dtype(torch::kBFloat16));
  q.select(2, 0).fill_(1);
  auto weights = torch::ones({count, 32}, opts.dtype(torch::kFloat32));
  // The longer graph capacity forces two gather groups. Only the leading
  // pages are mapped, and both runs must select the same logical tokens.
  for (const int64_t capacity : {2999, 1048576}) {
    SCOPED_TRACE(capacity);
    auto padded_table =
        torch::full({2, (capacity + 255) / 256}, -1, torch::kInt32);
    padded_table.narrow(1, 0, kPages).copy_(table);
    auto selection =
        kernel::musa::glm5_next_indexer_select(q,
                                               weights,
                                               positions.to(device_),
                                               rows.to(device_),
                                               padded_table.to(device_),
                                               cache,
                                               capacity,
                                               /*token_topk=*/2048);
    for (int64_t row = 0; row < count; ++row) {
      const int64_t end = positions[row].item<int64_t>() + 1;
      const int64_t pooled = end / 4 * 4;
      const int64_t wanted = std::min<int64_t>(pooled, 2048);
      const int64_t start =
          rows[row].item<int32_t>() == 0 ? pooled - wanted : 0;
      std::vector<int64_t> expected(wanted);
      std::iota(expected.begin(), expected.end(), start);
      for (int64_t token = pooled; token < end; ++token) {
        expected.emplace_back(token);
      }
      SCOPED_TRACE(row);
      EXPECT_EQ(selection.lengths[row].cpu().item<int32_t>(), expected.size());
      EXPECT_EQ(selected_tokens(selection, row), expected);
    }
  }
}

TEST_F(GlmSparseTest, CpPoolByteIndicesAddressPayloadAndScalePlanes) {
  const auto options =
      torch::TensorOptions().device(device_).dtype(torch::kInt64);
  auto slots = torch::tensor({64, 0, 127, 63}, options);
  auto indices = kernel::musa::glm5_next_pool_byte_indices(slots);
  auto page_bytes =
      torch::arange(2 * 64 * 132, torch::kInt64).reshape({2, 64 * 132});
  auto payload = page_bytes.narrow(1, 0, 64 * 128).reshape({128, 128});
  auto scales = page_bytes.narrow(1, 64 * 128, 64 * 4).reshape({128, 4});
  auto expected = torch::cat({payload, scales}, 1).index_select(0, slots.cpu());
  EXPECT_TRUE(torch::equal(indices.cpu(), expected.flatten()));
  EXPECT_EQ(
      kernel::musa::glm5_next_pool_byte_indices(torch::empty({0}, options))
          .numel(),
      0);
}

TEST_F(GlmSparseTest, CpPayloadScatterWritesPoolsAndTail) {
  const auto opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto keys = torch::randn({4, 128}, opts) * 0.1;
  auto gates = torch::randn({4, 128}, opts) * 0.1;
  auto tail_payload = torch::cat({keys, gates}, 1).contiguous();
  constexpr int64_t kTailBytes = 4 * 512;
  auto gathered =
      torch::empty({kTailBytes + 132},
                   torch::TensorOptions().device(device_).dtype(torch::kUInt8));
  gathered.narrow(0, 0, kTailBytes)
      .copy_(tail_payload.view(torch::kUInt8).flatten());
  auto packet = torch::arange(132, torch::kInt64).to(torch::kUInt8).to(device_);
  gathered.narrow(0, kTailBytes, 132).copy_(packet);

  std::vector<int64_t> destinations;
  for (int64_t byte = 0; byte < 128; ++byte) {
    destinations.emplace_back(byte);
  }
  for (int64_t byte = 0; byte < 4; ++byte) {
    destinations.emplace_back(8192 + byte);
  }
  const auto int64_options =
      torch::TensorOptions().device(device_).dtype(torch::kInt64);
  auto pool_source_offsets = torch::tensor({kTailBytes}, int64_options);
  auto pool_cache_indices = torch::tensor(destinations, int64_options);
  auto tail_source_offsets = torch::arange(0, kTailBytes, 512, int64_options);
  auto positions = torch::arange(
      4, torch::TensorOptions().device(device_).dtype(torch::kInt64));
  auto cu = torch::tensor({0, 4}, torch::kInt32).to(device_);
  auto ids = torch::tensor({1}, torch::kInt32).to(device_);
  auto cache =
      torch::zeros({1, 64, 1, 132},
                   torch::TensorOptions().device(device_).dtype(torch::kUInt8));
  auto tail = torch::zeros({2, 2, 4, 128}, opts);

  kernel::musa::glm5_next_indexer_scatter_cp(gathered,
                                             pool_source_offsets,
                                             pool_cache_indices,
                                             tail_source_offsets,
                                             positions,
                                             cu,
                                             ids,
                                             ids,
                                             cache,
                                             tail);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  auto cache_cpu = cache.flatten().cpu();
  auto packet_cpu = packet.cpu();
  for (size_t index = 0; index < destinations.size(); ++index) {
    EXPECT_EQ(cache_cpu[destinations[index]].item<uint8_t>(),
              packet_cpu[index].item<uint8_t>());
  }
  auto tail_cpu = tail.cpu();
  auto keys_cpu = keys.cpu();
  auto gates_cpu = gates.cpu();
  for (int64_t ring = 0; ring < 4; ++ring) {
    EXPECT_TRUE(torch::equal(tail_cpu[1][0][ring], keys_cpu[ring]));
    EXPECT_TRUE(torch::equal(tail_cpu[1][1][ring], gates_cpu[ring]));
  }
}

ModelArgs model_args(int64_t heads = 8,
                     int64_t hidden = 64,
                     int64_t rank = 32) {
  ModelArgs args;
  args.hidden_size(hidden);
  args.q_lora_rank(rank);
  args.n_heads(heads);
  args.qk_nope_head_dim(256);
  args.qk_rope_head_dim(0);
  args.v_head_dim(256);
  args.kv_lora_rank(512);
  args.index_n_heads(32);
  args.index_head_dim(128);
  args.index_kpool(4);
  args.index_topk(8);
  args.index_kpool_compress(true);
  args.index_kpool_always_select_tail(true);
  args.rms_norm_eps(1e-5);
  return args;
}

Weights make_weights(const ModelArgs& args) {
  Weights w;
  auto add = [&](const std::string& name, std::vector<int64_t> shape) {
    w[name] = torch::randn(shape, torch::kBFloat16) * 0.02;
  };
  add("q_a_proj.weight", {args.q_lora_rank(), args.hidden_size()});
  add("kv_a_proj_with_mqa.weight", {512, args.hidden_size()});
  add("q_b_proj.weight", {args.n_heads() * 256, args.q_lora_rank()});
  add("kv_b_proj.weight", {args.n_heads() * 512, 512});
  add("o_proj.weight", {args.hidden_size(), args.n_heads() * 256});
  w["q_a_layernorm.weight"] =
      torch::ones({args.q_lora_rank()}, torch::kBFloat16);
  w["kv_a_layernorm.weight"] = torch::ones({512}, torch::kBFloat16);
  add("indexer.wq_b.weight", {32 * 128, args.q_lora_rank()});
  add("indexer.wk.weight", {128, args.hidden_size()});
  add("indexer.weights_proj.weight", {32, args.hidden_size()});
  add("indexer.index_kpool_compress_gate", {128, args.hidden_size()});
  w["indexer.k_norm.weight"] = torch::ones({128}, torch::kFloat32);
  w["indexer.k_norm.bias"] = torch::randn({128}, torch::kFloat32) * 0.01;
  w["indexer.index_kpool_compress_ape"] =
      torch::randn({4, 128}, torch::kFloat32) * 0.1;
  return w;
}

AttentionMetadata metadata(int64_t start,
                           int64_t count,
                           const torch::Device& device) {
  AttentionMetadata meta{};
  meta.q_cu_seq_lens =
      torch::tensor({int64_t{0}, count}, torch::kInt32).to(device);
  meta.block_table = torch::tensor({{0, 1}}, torch::kInt32).to(device);
  meta.slot_mapping =
      torch::arange(start,
                    start + count,
                    torch::TensorOptions().dtype(torch::kInt64).device(device));
  meta.linear_state_indices = torch::tensor({1}, torch::kInt32).to(device);
  meta.max_seq_len = start + count;
  return meta;
}

TEST(GlmGraphPolicyTest, ContextGrowthSelectsNewGraphWithoutPaddingStateRows) {
  EXPECT_EQ(glm5_next_graph_context_capacity(2048), 4096);
  EXPECT_EQ(glm5_next_graph_key(1, 2048), glm5_next_graph_key(1, 4096));
  EXPECT_NE(glm5_next_graph_key(1, 4096), glm5_next_graph_key(1, 4097));
  EXPECT_NE(glm5_next_graph_key(1, 4097), glm5_next_graph_key(2, 4097));
  EXPECT_EQ(glm5_next_graph_context_capacity(1048576), 1048576);
}

TEST_F(GlmSparseTest,
       DecodeGraphMatchesEagerAcrossTopkPageAndStateSlotBoundaries) {
  for (bool fp8_cache : {false, true}) {
    SCOPED_TRACE(fp8_cache);
    namespace km = kernel::musa;
    auto args = model_args();
    args.index_topk(2048);
    auto weights = make_weights(args);
    ProcessGroup group(0, 1, device_);
    ParallelArgs parallel(0, 1, &group);
    parallel.tp_group_ = &group;
    auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
    Glm5NextSparseAttention layer(args, parallel, opts);
    layer->load_state_dict(StateDict(weights));
    layer->verify_loaded_weights();
    km::TvmffiStreamOverrideGuard ffi_stream(
        device_, reinterpret_cast<void*>(stream_.stream()));
    // Exercise both sides of the 2048-token selection threshold and a new
    // context bucket. Each graph must use fresh positions, pages and state IDs.
    for (int64_t batch_size : {1, 2}) {
      for (int64_t start : {2044, 4092}) {
        auto cache = Glm5NextSparseAttentionImpl::create_cache(
            32 * batch_size, 4, opts, fp8_cache);
        auto reference = Glm5NextSparseAttentionImpl::create_cache(
            32 * batch_size, 4, opts, fp8_cache);
        auto meta = metadata(0, start, device_);
        meta.block_table =
            torch::arange(32 * batch_size, opts.dtype(torch::kInt32))
                .view({batch_size, 32});
        meta.q_cu_seq_lens =
            torch::arange(batch_size + 1, opts.dtype(torch::kInt32)) * start;
        meta.linear_state_indices =
            torch::arange(1, batch_size + 1, opts.dtype(torch::kInt32));
        auto page_offsets =
            torch::arange(batch_size, opts.dtype(torch::kInt64)) * 8192;
        auto history_positions = torch::arange(start, opts.dtype(torch::kInt64))
                                     .repeat({batch_size});
        meta.slot_mapping =
            history_positions + page_offsets.repeat_interleave(start);
        auto history = torch::randn({start * batch_size, 64}, opts) * 0.3;
        layer->forward(history_positions, history, meta, cache);
        reference.get_k_cache().copy_(cache.get_k_cache());
        reference.get_index_cache().copy_(cache.get_index_cache());
        reference.get_kpool_tail().copy_(cache.get_kpool_tail());
        auto saved_tail = cache.get_kpool_tail().clone();
        auto input = torch::randn({batch_size, 64}, opts) * 0.3;
        auto pos = torch::full({batch_size}, start, opts.dtype(torch::kInt64));
        meta.q_cu_seq_lens =
            torch::arange(batch_size + 1, opts.dtype(torch::kInt32));
        meta.slot_mapping = pos + page_offsets;
        meta.max_seq_len = start < 2048 ? 4096 : 8192;
        meta.enable_cuda_graph = true;
        auto execute = [&]() {
          return layer->forward(pos, input, meta, cache);
        };
        execute();
        cache.get_kpool_tail().copy_(saved_tail);
        km::begin_ffi_alloc_record();
        execute();
        auto allocations = km::end_ffi_alloc_record();
        cache.get_kpool_tail().copy_(saved_tail);
        stream_.synchronize();
        MusaGraphHandle graph;
        graph.capture_begin();
        km::begin_ffi_alloc_replay(&allocations);
        auto output = execute();
        graph.capture_end();
        km::end_ffi_alloc_replay();
        cache.get_kpool_tail().copy_(saved_tail);
        for (int64_t step = 0; step < 10; ++step) {
          input.normal_(0.0, 0.3);
          pos.fill_(start + step);
          meta.slot_mapping.copy_(pos + page_offsets);
          if (step == 5) {
            // Restore both a new slot and a reassigned slot without losing
            // either request's tail. Replay must use the new IDs for both rows.
            auto new_ids =
                (batch_size == 1 ? torch::tensor({3}, torch::kInt64)
                                 : torch::tensor({3, 1}, torch::kInt64))
                    .to(device_);
            auto old_ids = meta.linear_state_indices.to(torch::kInt64);
            cache.get_kpool_tail().index_copy_(
                0, new_ids, cache.get_kpool_tail().index_select(0, old_ids));
            reference.get_kpool_tail().index_copy_(
                0,
                new_ids,
                reference.get_kpool_tail().index_select(0, old_ids));
            meta.linear_state_indices.copy_(new_ids);
          }
          auto expected = layer->forward(pos, input, meta, reference);
          auto expected_output = expected.first.clone();
          auto expected_selection = expected.second.tokens.clone();
          graph.replay();
          stream_.synchronize();
          EXPECT_TRUE(torch::allclose(output.first.cpu().to(torch::kFloat32),
                                      expected_output.cpu().to(torch::kFloat32),
                                      0.002,
                                      0.0002))
              << start << ":" << step;
          EXPECT_TRUE(torch::equal(output.second.tokens.cpu(),
                                   expected_selection.cpu()));
          EXPECT_TRUE(torch::equal(output.second.lengths.cpu(),
                                   expected.second.lengths.cpu()));
          EXPECT_TRUE(torch::equal(cache.get_kpool_tail().cpu(),
                                   reference.get_kpool_tail().cpu()));
          EXPECT_TRUE(torch::equal(cache.get_index_cache().cpu(),
                                   reference.get_index_cache().cpu()));
          EXPECT_TRUE(torch::equal(cache.get_k_cache().cpu(),
                                   reference.get_k_cache().cpu()));
        }
      }
    }
  }
}

TEST_F(GlmSparseTest, PrefillGraphPreservesPackedSequencesAndCacheWrites) {
  for (bool fp8_cache : {false, true}) {
    SCOPED_TRACE(fp8_cache);
    namespace km = kernel::musa;
    auto args = model_args();
    args.index_topk(2048);
    ProcessGroup group(0, 1, device_);
    ParallelArgs parallel(0, 1, &group);
    parallel.tp_group_ = &group;
    auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
    Glm5NextSparseAttention layer(args, parallel, opts);
    layer->load_state_dict(StateDict(make_weights(args)));
    layer->verify_loaded_weights();
    km::TvmffiStreamOverrideGuard ffi_stream(
        device_, reinterpret_cast<void*>(stream_.stream()));
    auto cache =
        Glm5NextSparseAttentionImpl::create_cache(24, 4, opts, fp8_cache);
    auto reference =
        Glm5NextSparseAttentionImpl::create_cache(24, 4, opts, fp8_cache);
    // Different sequence lengths exercise packed IndexPool updates and the
    // selection threshold. Both sequences start at position zero on each
    // replay.
    auto meta = metadata(0, 4101, device_);
    meta.is_prefill = true;
    meta.max_seq_len = 2052;
    meta.q_cu_seq_lens =
        torch::tensor({0, 2049, 4101}, torch::kInt32).to(device_);
    meta.block_table =
        torch::arange(24, opts.dtype(torch::kInt32)).view({2, 12});
    meta.linear_state_indices =
        torch::tensor({1, 2}, torch::kInt32).to(device_);
    auto pos = torch::cat({torch::arange(2049, opts.dtype(torch::kInt64)),
                           torch::arange(2052, opts.dtype(torch::kInt64))});
    meta.slot_mapping = pos.clone();
    meta.slot_mapping.narrow(0, 2049, 2052).add_(12 * 256);
    auto input = torch::randn({4101, 64}, opts) * 0.3;
    auto execute = [&]() { return layer->forward(pos, input, meta, cache); };
    execute();
    km::begin_ffi_alloc_record();
    execute();
    auto allocations = km::end_ffi_alloc_record();
    stream_.synchronize();
    meta.enable_cuda_graph = true;
    MusaGraphHandle graph;
    graph.capture_begin();
    km::begin_ffi_alloc_replay(&allocations);
    auto output = execute();
    graph.capture_end();
    km::end_ffi_alloc_replay();
    for (int32_t step = 0; step < 4; ++step) {
      input.normal_(0.0, 0.3);
      if (step == 2) {
        meta.linear_state_indices.copy_(
            torch::tensor({3, 1}, torch::kInt32).to(device_));
        meta.block_table.copy_(meta.block_table.flip({0}));
        meta.slot_mapping.narrow(0, 0, 2049).add_(12 * 256);
        meta.slot_mapping.narrow(0, 2049, 2052).sub_(12 * 256);
      }
      // Poison current-token storage before replay so the eager reference
      // cannot accidentally hide missing writes in the captured path.
      cache.get_k_cache().zero_();
      cache.get_index_cache().zero_();
      cache.get_kpool_tail().zero_();
      reference.get_k_cache().zero_();
      reference.get_index_cache().zero_();
      reference.get_kpool_tail().zero_();
      graph.replay();
      auto replayed_output = output.first.clone();
      auto replayed_selection = output.second.tokens.clone();
      auto expected = layer->forward(pos, input, meta, reference);
      stream_.synchronize();
      EXPECT_TRUE(torch::allclose(replayed_output.cpu().to(torch::kFloat32),
                                  expected.first.cpu().to(torch::kFloat32),
                                  0.002,
                                  0.0002));
      EXPECT_TRUE(
          torch::equal(replayed_selection.cpu(), expected.second.tokens.cpu()));
      EXPECT_TRUE(torch::equal(output.second.lengths.cpu(),
                               expected.second.lengths.cpu()));
      EXPECT_TRUE(torch::equal(cache.get_k_cache().cpu(),
                               reference.get_k_cache().cpu()));
      EXPECT_TRUE(torch::equal(cache.get_index_cache().cpu(),
                               reference.get_index_cache().cpu()));
      EXPECT_TRUE(torch::equal(cache.get_kpool_tail().cpu(),
                               reference.get_kpool_tail().cpu()));
    }
  }
}

// Independent dense K/V form. Projections are separate GEMMs, norms use their
// defining formulas, and the indexer uses scalar CPU reference math.
std::pair<torch::Tensor, std::vector<std::vector<int64_t>>> full_reference(
    const torch::Tensor& x,
    const Weights& weights,
    const ModelArgs& args) {
  auto linear = [&](const torch::Tensor& value, const std::string& name) {
    return torch::matmul(
        value, weights.at(name).to(value.device(), value.scalar_type()).t());
  };
  auto norm = [&](const torch::Tensor& value, const std::string& name) {
    auto f = value.to(torch::kFloat32);
    return (f * (f.square().mean(-1, true) + args.rms_norm_eps()).rsqrt() *
            weights.at(name).to(x.device(), torch::kFloat32))
        .to(torch::kBFloat16);
  };
  auto qc = norm(linear(x, "q_a_proj.weight"), "q_a_layernorm.weight");
  auto c =
      norm(linear(x, "kv_a_proj_with_mqa.weight"), "kv_a_layernorm.weight");
  auto query =
      linear(qc, "q_b_proj.weight").view({x.size(0), args.n_heads(), 256});
  auto expanded = linear(c, "kv_b_proj.weight")
                      .view({x.size(0), args.n_heads(), 512})
                      .to(torch::kFloat32);
  auto iq = linear(qc, "indexer.wq_b.weight").view({x.size(0), 32, 128});
  auto ik = linear(x, "indexer.wk.weight").to(torch::kFloat32);
  auto centered = ik - ik.mean(-1, true);
  ik = (centered * (centered.square().mean(-1, true) + 1e-6).rsqrt() *
            weights.at("indexer.k_norm.weight").to(x.device()) +
        weights.at("indexer.k_norm.bias").to(x.device()))
           .to(torch::kBFloat16);
  auto gate = linear(x, "indexer.index_kpool_compress_gate");
  auto hw = linear(x.to(torch::kFloat32), "indexer.weights_proj.weight");
  auto pools =
      pool_reference(ik, gate, weights.at("indexer.index_kpool_compress_ape"));
  auto out = torch::zeros({x.size(0), args.n_heads(), 256},
                          x.options().dtype(torch::kFloat32));
  std::vector<std::vector<int64_t>> selections;
  for (int64_t row = 0; row < x.size(0); ++row) {
    auto ids =
        reference_tokens(iq[row], hw[row], pools, row, args.index_topk());
    selections.push_back(ids);
    auto selected = torch::tensor(ids, torch::kInt64).to(x.device());
    auto kv = expanded.index_select(0, selected).transpose(0, 1);
    auto logits = torch::bmm(query[row].to(torch::kFloat32).unsqueeze(1),
                             kv.narrow(2, 0, 256).transpose(1, 2)) *
                  0.0625;
    out[row].copy_(
        torch::bmm(logits.softmax(-1), kv.narrow(2, 256, 256)).squeeze(1));
  }
  return {linear(out.to(torch::kBFloat16).flatten(1, 2), "o_proj.weight"),
          selections};
}

TEST_F(GlmSparseTest,
       CompleteForwardMatchesIndependentReferenceAndChunkedDecode) {
  auto args = model_args();
  auto weights = make_weights(args);
  ProcessGroup group(0, 1, device_);
  ParallelArgs parallel(0, 1, &group);
  parallel.tp_group_ = &group;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  Glm5NextSparseAttention layer(args, parallel, opts);
  layer->load_state_dict(StateDict(weights));
  layer->verify_loaded_weights();
  auto x = torch::randn({17, 64}, opts) * 0.3;
  auto positions = torch::arange(17, opts.dtype(torch::kInt64));
  auto cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto full = layer->forward(positions, x, metadata(0, 17, device_), cache);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  auto expected = full_reference(x, weights, args);
  EXPECT_TRUE(torch::allclose(full.first.cpu().to(torch::kFloat32),
                              expected.first.cpu().to(torch::kFloat32),
                              0.04,
                              0.004));
  for (int64_t row = 0; row < 17; ++row) {
    EXPECT_EQ(selected_tokens(full.second, row), expected.second[row]);
  }
  auto chunk_cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  std::vector<torch::Tensor> outputs;
  int64_t start = 0;
  for (int64_t end : {1, 3, 4, 7, 12, 13, 14, 17}) {
    auto result = layer->forward(positions.narrow(0, start, end - start),
                                 x.narrow(0, start, end - start),
                                 metadata(start, end - start, device_),
                                 chunk_cache);
    outputs.push_back(result.first);
    for (int64_t row = 0; row < end - start; ++row) {
      EXPECT_EQ(selected_tokens(result.second, row),
                selected_tokens(full.second, start + row));
    }
    start = end;
  }
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(torch::cat(outputs, 0).cpu().to(torch::kFloat32),
                              full.first.cpu().to(torch::kFloat32),
                              0.01,
                              0.001));
  EXPECT_TRUE(torch::equal(cache.get_kpool_tail().cpu(),
                           chunk_cache.get_kpool_tail().cpu()));
  EXPECT_TRUE(torch::equal(cache.get_index_cache().cpu(),
                           chunk_cache.get_index_cache().cpu()));
}

TEST_F(GlmSparseTest,
       LoadsShardedCheckpointWithFp8BlockScalesAndReusesSelection) {
  auto args = model_args();
  auto source = make_weights(args);
  auto dense = source;
  Weights scales;
  for (const std::string& name : {"q_a_proj.weight",
                                  "kv_a_proj_with_mqa.weight",
                                  "q_b_proj.weight",
                                  "o_proj.weight"}) {
    const auto shape = source.at(name).sizes();
    auto scale = torch::rand({(shape[0] + 127) / 128, (shape[1] + 127) / 128},
                             torch::kFloat32) *
                     0.01 +
                 0.01;
    auto expanded = scale.repeat_interleave(128, 0)
                        .repeat_interleave(128, 1)
                        .narrow(0, 0, shape[0])
                        .narrow(1, 0, shape[1]);
    auto packed = (source.at(name).to(torch::kFloat32) / expanded)
                      .to(torch::kFloat8_e4m3fn);
    source[name] = packed;
    dense[name] = (packed.to(torch::kFloat32) * expanded).to(torch::kBFloat16);
    scales[name.substr(0, name.size() - 6) + "weight_scale_inv"] = scale;
  }
  ProcessGroup group(0, 1, device_);
  ParallelArgs parallel(0, 1, &group);
  parallel.tp_group_ = &group;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  Glm5NextSparseAttention layer(args, parallel, opts);
  layer->load_state_dict(StateDict(source));
  for (const auto& [name, tensor] : scales) {
    layer->load_state_dict(StateDict({{name, tensor}}));
  }
  layer->verify_loaded_weights();
  Glm5NextSparseAttention baseline(args, parallel, opts);
  baseline->load_state_dict(StateDict(dense));
  baseline->verify_loaded_weights();
  auto x = torch::randn({17, 64}, opts) * 0.3;
  auto positions = torch::arange(17, opts.dtype(torch::kInt64));
  auto cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto baseline_cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto actual = layer->forward(positions, x, metadata(0, 17, device_), cache);
  auto expected =
      baseline->forward(positions, x, metadata(0, 17, device_), baseline_cache);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(actual.first.cpu().to(torch::kFloat32),
                              expected.first.cpu().to(torch::kFloat32),
                              0.005,
                              0.0005));
  Glm5NextSparseAttention reuse(args, parallel, opts, false);
  reuse->load_state_dict(StateDict(dense));
  reuse->verify_loaded_weights();
  auto reuse_cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto reused = reuse->forward(
      positions, x, metadata(0, 17, device_), reuse_cache, &expected.second);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(reused.first.cpu().to(torch::kFloat32),
                              expected.first.cpu().to(torch::kFloat32),
                              0.005,
                              0.0005));
  EXPECT_EQ(reuse_cache.get_kpool_tail().cpu().abs().sum().item<float>(), 0);
}

class CompletedReduction final : public c10d::Work {
 public:
  bool wait(std::chrono::milliseconds = std::chrono::milliseconds{0}) override {
    return true;
  }
};

class ReductionRecorder final : public ProcessGroup {
 public:
  explicit ReductionRecorder(int32_t rank, const torch::Device& device)
      : ProcessGroup(rank, 2, device) {}
  void allreduce(torch::Tensor& tensor) override {
    ++calls;
    partial = tensor.clone();
  }
  c10::intrusive_ptr<c10d::Work> allreduce_async(
      torch::Tensor& tensor) override {
    allreduce(tensor);
    return c10::make_intrusive<CompletedReduction>();
  }
  int32_t calls = 0;
  torch::Tensor partial;
};

TEST_F(GlmSparseTest,
       TensorParallelShardsAndOutputReductionMatchUnshardedLayer) {
  auto args = model_args(16);
  auto weights = make_weights(args);
  ProcessGroup one(0, 1, device_);
  ParallelArgs serial(0, 1, &one);
  serial.tp_group_ = &one;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  Glm5NextSparseAttention full(args, serial, opts);
  full->load_state_dict(StateDict(weights));
  full->verify_loaded_weights();
  auto x = torch::randn({13, 64}, opts) * 0.3;
  auto positions = torch::arange(13, opts.dtype(torch::kInt64));
  auto cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto expected = full->forward(positions, x, metadata(0, 13, device_), cache);
  std::vector<torch::Tensor> partials;
  for (int32_t rank = 0; rank < 2; ++rank) {
    ReductionRecorder group(rank, device_);
    ParallelArgs parallel(rank, 2, &group);
    parallel.tp_group_ = &group;
    Glm5NextSparseAttention layer(args, parallel, opts);
    layer->load_state_dict(StateDict(weights));
    layer->verify_loaded_weights();
    auto state = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
    auto output = layer->forward(positions, x, metadata(0, 13, device_), state);
    EXPECT_EQ(group.calls, 1);
    EXPECT_EQ(group.partial.device(), device_);
    partials.push_back(output.first.to(torch::kFloat32));
    for (int64_t row = 0; row < 13; ++row) {
      EXPECT_EQ(selected_tokens(output.second, row),
                selected_tokens(expected.second, row));
    }
  }
  auto reduced = (partials[0] + partials[1]).to(torch::kBFloat16);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(reduced.cpu().to(torch::kFloat32),
                              expected.first.cpu().to(torch::kFloat32),
                              0.04,
                              0.004));
}

TEST_F(GlmSparseTest, VerifyScheduleCanBeReusedAcrossIndependentLayerCaches) {
  auto args = model_args();
  args.index_topk(2048);
  ProcessGroup group(0, 1, device_);
  ParallelArgs parallel(0, 1, &group);
  parallel.tp_group_ = &group;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  Glm5NextSparseAttention layer(args, parallel, opts);
  layer->load_state_dict(StateDict(make_weights(args)));
  auto pos = torch::arange(62, 68, opts.dtype(torch::kLong));
  auto meta = metadata(62, 6, device_);
  meta.is_spec_verify = true;
  meta.linear_state_indices.fill_(2);
  kernel::musa::SparseMlaDecodePlan plan;
  for (int64_t state_slots : {4, 4, 2}) {
    // With two slots, state ID 2 is padding and no latent row may be written.
    auto cache =
        Glm5NextSparseAttentionImpl::create_cache(2, state_slots, opts, true);
    auto reference =
        Glm5NextSparseAttentionImpl::create_cache(2, state_slots, opts, true);
    auto x = torch::randn({6, args.hidden_size()}, opts);
    auto expected = layer->forward(pos, x, meta, reference);
    const auto previous_metadata = plan.metadata;
    const auto previous_slots = plan.state_slots;
    auto actual = layer->forward(pos, x, meta, cache, nullptr, &plan);
    ASSERT_TRUE(plan.metadata.defined());
    ASSERT_TRUE(plan.splits.defined());
    EXPECT_EQ(plan.state_slots, state_slots);
    if (previous_metadata.defined()) {
      EXPECT_EQ(plan.metadata.is_same(previous_metadata),
                previous_slots == state_slots);
    }
    EXPECT_TRUE(torch::equal(actual.first.cpu(), expected.first.cpu()));
    EXPECT_TRUE(torch::equal(actual.second.lengths.cpu(),
                             expected.second.lengths.cpu()));
    EXPECT_TRUE(
        torch::equal(cache.get_k_cache().cpu(), reference.get_k_cache().cpu()));
    if (state_slots == 2) {
      EXPECT_EQ(cache.get_k_cache().cpu().count_nonzero().item<int64_t>(), 0);
    }
  }
}

TEST_F(GlmSparseTest, FullFp8LayerMatchesChunkedDecode) {
  auto args = model_args();
  auto weights = make_weights(args);
  ProcessGroup group(0, 1, device_);
  ParallelArgs parallel(0, 1, &group);
  parallel.tp_group_ = &group;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  Glm5NextSparseAttention layer(args, parallel, opts);
  layer->load_state_dict(StateDict(weights));
  layer->verify_loaded_weights();
  auto x = torch::randn({17, 64}, opts) * 0.3;
  auto positions = torch::arange(17, opts.dtype(torch::kInt64));
  auto cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts, true);
  auto full = layer->forward(positions, x, metadata(0, 17, device_), cache);
  auto chunk_cache =
      Glm5NextSparseAttentionImpl::create_cache(2, 3, opts, true);
  std::vector<torch::Tensor> outputs;
  int64_t start = 0;
  for (int64_t end : {3, 4, 11, 12, 13, 14, 17}) {
    auto result = layer->forward(positions.narrow(0, start, end - start),
                                 x.narrow(0, start, end - start),
                                 metadata(start, end - start, device_),
                                 chunk_cache);
    outputs.push_back(result.first);
    for (int64_t row = 0; row < end - start; ++row) {
      EXPECT_EQ(selected_tokens(result.second, row),
                selected_tokens(full.second, start + row));
    }
    start = end;
  }
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(torch::cat(outputs, 0).cpu().to(torch::kFloat32),
                              full.first.cpu().to(torch::kFloat32),
                              0.02,
                              0.002));
  EXPECT_TRUE(
      torch::equal(cache.get_k_cache().cpu(), chunk_cache.get_k_cache().cpu()));
}

TEST_F(GlmSparseTest, BatchedRequestsPaddingTailRestoreAndSlotReuse) {
  auto args = model_args();
  auto weights = make_weights(args);
  ProcessGroup group(0, 1, device_);
  ParallelArgs parallel(0, 1, &group);
  parallel.tp_group_ = &group;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  Glm5NextSparseAttention layer(args, parallel, opts);
  layer->load_state_dict(StateDict(weights));
  layer->verify_loaded_weights();
  auto x = torch::randn({11, 64}, opts) * 0.3;
  auto y = torch::randn({13, 64}, opts) * 0.3;
  auto positions = torch::cat({torch::arange(10, torch::kInt64),
                               torch::arange(13, torch::kInt64),
                               torch::tensor({-1}, torch::kInt64)})
                       .to(device_);
  AttentionMetadata batch{};
  batch.q_cu_seq_lens =
      torch::tensor({0, 10, 23, 24}, torch::kInt32).to(device_);
  batch.block_table =
      torch::tensor({{1, 3}, {0, 2}, {-1, -1}}, torch::kInt32).to(device_);
  batch.linear_state_indices =
      torch::tensor({1, 2, 0}, torch::kInt32).to(device_);
  batch.slot_mapping = torch::cat({torch::arange(256, 266, torch::kInt64),
                                   torch::arange(13, torch::kInt64),
                                   torch::tensor({-1}, torch::kInt64)})
                           .to(device_);
  batch.max_seq_len = 13;
  auto cache = Glm5NextSparseAttentionImpl::create_cache(4, 4, opts);
  auto actual = layer->forward(
      positions,
      torch::cat({x.narrow(0, 0, 10), y, torch::zeros({1, 64}, opts)}, 0),
      batch,
      cache);
  auto xcache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto ycache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto expected_x = layer->forward(torch::arange(10, opts.dtype(torch::kInt64)),
                                   x.narrow(0, 0, 10),
                                   metadata(0, 10, device_),
                                   xcache);
  auto expected_y = layer->forward(torch::arange(13, opts.dtype(torch::kInt64)),
                                   y,
                                   metadata(0, 13, device_),
                                   ycache);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(
      torch::allclose(actual.first.narrow(0, 0, 10).cpu().to(torch::kFloat32),
                      expected_x.first.cpu().to(torch::kFloat32),
                      0.01,
                      0.001));
  EXPECT_TRUE(
      torch::allclose(actual.first.narrow(0, 10, 13).cpu().to(torch::kFloat32),
                      expected_y.first.cpu().to(torch::kFloat32),
                      0.01,
                      0.001));
  EXPECT_EQ(actual.first[23].cpu().abs().sum().item<float>(), 0);
  EXPECT_TRUE(selected_tokens(actual.second, 23).empty());
  EXPECT_EQ(cache.get_kpool_tail()[0].cpu().abs().sum().item<float>(), 0);
  auto saved_tail = cache.get_kpool_tail()[1].clone();
  auto restored_meta = metadata(10, 1, device_);
  restored_meta.block_table =
      torch::tensor({{1, 3}}, torch::kInt32).to(device_);
  restored_meta.slot_mapping += 256;
  restored_meta.linear_state_indices =
      torch::tensor({3}, torch::kInt32).to(device_);
  restored_meta.linear_state_read_indices =
      torch::tensor({1}, torch::kInt32).to(device_);
  auto restored = layer->forward(torch::tensor({10}, torch::kInt64).to(device_),
                                 x.narrow(0, 10, 1),
                                 restored_meta,
                                 cache);
  auto next = layer->forward(torch::tensor({10}, torch::kInt64).to(device_),
                             x.narrow(0, 10, 1),
                             metadata(10, 1, device_),
                             xcache);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(restored.first.cpu().to(torch::kFloat32),
                              next.first.cpu().to(torch::kFloat32),
                              0.01,
                              0.001));
  EXPECT_TRUE(torch::equal(cache.get_kpool_tail()[1].cpu(), saved_tail.cpu()));
  EXPECT_TRUE(torch::equal(cache.get_kpool_tail()[3].cpu(),
                           xcache.get_kpool_tail()[1].cpu()));
  auto reset_meta = metadata(0, 1, device_);
  reset_meta.block_table = torch::tensor({{3, 1}}, torch::kInt32).to(device_);
  reset_meta.slot_mapping += 768;
  reset_meta.linear_state_indices =
      torch::tensor({3}, torch::kInt32).to(device_);
  auto reset = layer->forward(torch::tensor({0}, torch::kInt64).to(device_),
                              y.narrow(0, 0, 1),
                              reset_meta,
                              cache);
  auto fresh = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto fresh_result =
      layer->forward(torch::tensor({0}, torch::kInt64).to(device_),
                     y.narrow(0, 0, 1),
                     metadata(0, 1, device_),
                     fresh);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::equal(cache.get_kpool_tail()[3].cpu(),
                           fresh.get_kpool_tail()[1].cpu()));
  EXPECT_TRUE(torch::equal(reset.first.cpu(), fresh_result.first.cpu()));
}

// Launched in two fresh processes by the validation command. Each process owns
// a real MUSA device and MCCL ProcessGroup, rather than a test collective.
TEST_F(GlmSparseTest, McclTensorParallelWorker) {
  const char* rank_text = std::getenv("XLLM_GLM_TP_RANK");
  const char* port_text = std::getenv("XLLM_GLM_TP_PORT");
  if (rank_text == nullptr || port_text == nullptr) {
    GTEST_SKIP() << "Run with the two-process MCCL validation launcher";
  }
  const int32_t rank = std::stoi(rank_text);
  const torch::Device device(torch::kPrivateUse1, rank);
  c10::musa::MUSAGuard device_guard(device);
  const auto stream = c10::musa::getStreamFromPool(false, rank);
  c10::StreamGuard stream_guard(stream.unwrap());
  auto group = create_process_group(rank,
                                    rank,
                                    std::vector<int32_t>{0, 1},
                                    2,
                                    2,
                                    std::stoi(port_text),
                                    "127.0.0.1",
                                    "glm_sparse_tp",
                                    device);
  ParallelArgs parallel(rank, 2, group.get());
  parallel.tp_group_ = group.get();
  auto args = model_args(16);
  auto weights = make_weights(args);
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  Glm5NextSparseAttention layer(args, parallel, opts);
  layer->load_state_dict(StateDict(weights));
  layer->verify_loaded_weights();
  auto x = (torch::randn({13, 64}, torch::kBFloat16) * 0.3).to(device);
  auto positions = torch::arange(13, opts.dtype(torch::kInt64));
  auto cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto actual = layer->forward(positions, x, metadata(0, 13, device), cache);
  ProcessGroup one(0, 1, device);
  ParallelArgs serial(0, 1, &one);
  serial.tp_group_ = &one;
  Glm5NextSparseAttention full(args, serial, opts);
  full->load_state_dict(StateDict(weights));
  full->verify_loaded_weights();
  auto full_cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto expected =
      full->forward(positions, x, metadata(0, 13, device), full_cache);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(actual.first.cpu().to(torch::kFloat32),
                              expected.first.cpu().to(torch::kFloat32),
                              0.04,
                              0.004));
}

TEST_F(GlmSparseTest, ProductionDimensionsWithSyntheticWeights) {
  auto args = model_args(64, 4096, 1536);
  args.index_topk(2048);
  auto weights = make_weights(args);
  ProcessGroup group(0, 1, device_);
  ParallelArgs parallel(0, 1, &group);
  parallel.tp_group_ = &group;
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  Glm5NextSparseAttention layer(args, parallel, opts);
  layer->load_state_dict(StateDict(weights));
  layer->verify_loaded_weights();
  auto x = torch::randn({1, 4096}, opts) * 0.1;
  auto cache = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto actual = layer->forward(torch::tensor({0}, torch::kInt64).to(device_),
                               x,
                               metadata(0, 1, device_),
                               cache);
  auto raw =
      torch::matmul(x, weights.at("kv_a_proj_with_mqa.weight").to(device_).t())
          .to(torch::kFloat32);
  auto c =
      (raw * (raw.square().mean(-1, true) + 1e-5).rsqrt()).to(torch::kBFloat16);
  auto kv = torch::matmul(c, weights.at("kv_b_proj.weight").to(device_).t())
                .view({1, 64, 512});
  auto expected =
      torch::matmul(kv.narrow(2, 256, 256).contiguous().flatten(1, 2),
                    weights.at("o_proj.weight").to(device_).t());
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_EQ(actual.first.sizes(), torch::IntArrayRef({1, 4096}));
  EXPECT_EQ(actual.second.tokens.size(1), 2176);
  EXPECT_TRUE(torch::allclose(actual.first.cpu().to(torch::kFloat32),
                              expected.cpu().to(torch::kFloat32),
                              0.04,
                              0.01));
}
TEST_F(GlmSparseTest,
       DecoderLayerSparseMoeFp8ScaleInvMatchesReferenceInPrefillAndDecode) {
  auto args = model_args(8, 128, 128);
  args.n_layers(4)
      .layer_types({"linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "deepseek_sparse_attention"})
      .mlp_layer_types({"dense", "dense", "dense", "sparse"})
      .n_routed_experts(288)
      .num_experts_per_tok(8)
      .n_shared_experts(1)
      .moe_intermediate_size(128)
      .routed_scaling_factor(2.5f)
      .norm_topk_prob(true)
      .scoring_func("sigmoid")
      .topk_method("noaux_tc")
      .swiglu_limit(10.0f)
      .hidden_act("silu")
      .hc_mult(4)
      .hc_sinkhorn_iters(4)
      .hc_eps(1e-6f);

  const Glm5NextLayerRole dense_role = resolve_glm5_next_layer_role(args, 0);
  EXPECT_EQ(dense_role.attention, Glm5NextAttentionRole::KDA);
  EXPECT_EQ(dense_role.mlp, Glm5NextMlpRole::DENSE);
  const Glm5NextLayerRole sparse_role = resolve_glm5_next_layer_role(args, 3);
  EXPECT_EQ(sparse_role.attention, Glm5NextAttentionRole::DSA);
  EXPECT_EQ(sparse_role.mlp, Glm5NextMlpRole::SPARSE);

  ProcessGroup group(0, 1, device_);
  ParallelArgs parallel(0, 1, &group);
  parallel.tp_group_ = &group;
  QuantArgs quant_args;
  quant_args.quant_method("fp8");
  quant_args.weight_block_size({128, 128});
  const auto opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  ModelContext context(parallel, args, quant_args, opts);

  Weights attn_weights = make_weights(args);
  Weights full_fp8;
  Weights full_dense;
  for (const auto& [name, tensor] : attn_weights) {
    full_fp8["self_attn." + name] = tensor;
    full_dense["self_attn." + name] = tensor;
  }

  const int64_t hidden = args.hidden_size();
  const int64_t moe_inter = args.moe_intermediate_size();
  const int64_t mix_size = args.hc_mult() * (args.hc_mult() + 2);
  for (const std::string& prefix : {"attn_hc_pre.", "ffn_hc_pre."}) {
    auto fn =
        torch::randn({mix_size, args.hc_mult() * hidden}, torch::kBFloat16) *
        0.01f;
    auto base = torch::randn({mix_size}, torch::kFloat32) * 0.05f;
    auto scale = torch::randn({3}, torch::kFloat32) * 0.05f;
    full_fp8[prefix + "hc_fn"] = fn;
    full_fp8[prefix + "hc_base"] = base;
    full_fp8[prefix + "hc_scale"] = scale;
    full_dense[prefix + "hc_fn"] = fn;
    full_dense[prefix + "hc_base"] = base;
    full_dense[prefix + "hc_scale"] = scale;
  }
  auto in_norm = torch::ones({hidden}, torch::kBFloat16);
  auto post_norm = torch::ones({hidden}, torch::kBFloat16);
  full_fp8["input_layernorm.weight"] = in_norm;
  full_fp8["post_attention_layernorm.weight"] = post_norm;
  full_dense["input_layernorm.weight"] = in_norm;
  full_dense["post_attention_layernorm.weight"] = post_norm;

  auto gate_w = torch::randn({288, hidden}, torch::kBFloat16) * 0.02f;
  auto gate_b = torch::randn({288}, torch::kFloat32) * 0.01f;
  full_fp8["mlp.gate.weight"] = gate_w;
  full_fp8["mlp.gate.e_score_correction_bias"] = gate_b;
  full_dense["mlp.gate.weight"] = gate_w;
  full_dense["mlp.gate.e_score_correction_bias"] = gate_b;

  auto quantize_128 = [&](const std::string& key, int64_t rows, int64_t cols) {
    auto fp32 = torch::randn({rows, cols}, torch::kFloat32) * 0.02f;
    auto scale =
        torch::rand({(rows + 127) / 128, (cols + 127) / 128}, torch::kFloat32) *
            0.01f +
        0.01f;
    auto expanded = scale.repeat_interleave(128, 0)
                        .repeat_interleave(128, 1)
                        .narrow(0, 0, rows)
                        .narrow(1, 0, cols);
    auto fp8 = (fp32 / expanded).to(torch::kFloat8_e4m3fn);
    auto dequant = (fp8.to(torch::kFloat32) * expanded).to(torch::kBFloat16);
    full_fp8[key + ".weight"] = fp8;
    full_fp8[key + ".weight_scale_inv"] = scale;
    full_dense[key + ".weight"] = dequant;
  };

  quantize_128("mlp.shared_experts.gate_proj", moe_inter, hidden);
  quantize_128("mlp.shared_experts.up_proj", moe_inter, hidden);
  quantize_128("mlp.shared_experts.down_proj", hidden, moe_inter);
  for (int32_t e = 0; e < 288; ++e) {
    const std::string ep = "mlp.experts." + std::to_string(e);
    quantize_128(ep + ".gate_proj", moe_inter, hidden);
    quantize_128(ep + ".up_proj", moe_inter, hidden);
    quantize_128(ep + ".down_proj", hidden, moe_inter);
  }

  Glm5NextDecoderLayer fp8_layer(context, /*layer_id=*/3);
  fp8_layer->load_state_dict(StateDict(full_fp8));
  fp8_layer->verify_loaded_weights();

  ModelContext dense_context(parallel, args, QuantArgs(), opts);
  Glm5NextDecoderLayer dense_layer(dense_context, /*layer_id=*/3);
  dense_layer->load_state_dict(StateDict(full_dense));
  dense_layer->verify_loaded_weights();

  auto x_prefill = torch::randn({5, 4, hidden}, opts) * 0.1f;
  auto x_prefill_ref = x_prefill.clone();
  auto pos_prefill = torch::arange(5, opts.dtype(torch::kInt64));
  auto cache_fp8 = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  auto cache_ref = Glm5NextSparseAttentionImpl::create_cache(2, 3, opts);
  std::optional<torch::Tensor> residual;
  ModelInputParams prefill_params;
  prefill_params.meta.batch_forward_type = BatchForwardType::PREFILL;
  auto out_prefill = fp8_layer->forward(x_prefill,
                                        residual,
                                        pos_prefill,
                                        metadata(0, 5, device_),
                                        cache_fp8,
                                        prefill_params);
  auto ref_prefill = dense_layer->forward(x_prefill_ref,
                                          residual,
                                          pos_prefill,
                                          metadata(0, 5, device_),
                                          cache_ref,
                                          prefill_params);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(out_prefill.cpu().to(torch::kFloat32),
                              ref_prefill.cpu().to(torch::kFloat32),
                              0.04,
                              0.02));

  auto x_decode = torch::randn({1, 4, hidden}, opts) * 0.1f;
  auto x_decode_ref = x_decode.clone();
  auto pos_decode = torch::tensor({5}, opts.dtype(torch::kInt64));
  ModelInputParams decode_params;
  decode_params.meta.batch_forward_type = BatchForwardType::DECODE;
  auto out_decode = fp8_layer->forward(x_decode,
                                       residual,
                                       pos_decode,
                                       metadata(5, 1, device_),
                                       cache_fp8,
                                       decode_params);
  auto ref_decode = dense_layer->forward(x_decode_ref,
                                         residual,
                                         pos_decode,
                                         metadata(5, 1, device_),
                                         cache_ref,
                                         decode_params);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
  EXPECT_TRUE(torch::allclose(out_decode.cpu().to(torch::kFloat32),
                              ref_decode.cpu().to(torch::kFloat32),
                              0.04,
                              0.02));
}

TEST_F(GlmSparseTest, EngineKVCacheAndSharedSelectionCrossLayerForward) {
  for (bool fp8_cache : {false, true}) {
    SCOPED_TRACE(fp8_cache);
    constexpr int64_t hidden = 256;
    constexpr int64_t moe_inter = 128;
    auto args = model_args(8, hidden, 512);
    args.model_type("glm5_next");
    args.n_layers(2);
    args.enable_mla(true);
    args.hc_mult(4);
    args.hc_sinkhorn_iters(20);
    args.hc_eps(1e-6f);
    args.rms_norm_eps(1e-5f);
    args.hidden_act("silu");
    args.intermediate_size(512);
    args.moe_intermediate_size(moe_inter);
    args.n_routed_experts(288);
    args.num_experts_per_tok(8);
    args.n_shared_experts(1);
    args.routed_scaling_factor(2.5f);
    args.norm_topk_prob(true);
    args.n_group(1);
    args.topk_group(1);
    args.scoring_func("sigmoid");
    args.topk_method("noaux_tc");
    args.swiglu_limit(10.0f);
    args.layer_types(
        {"deepseek_sparse_attention", "deepseek_sparse_attention"});
    args.mlp_layer_types({"dense", "dense"});
    args.indexer_types({"full", "shared"});

    KVCacheEstimateOptions est_options;
    est_options.dtype = torch::kBFloat16;
    est_options.kv_cache_dtype = fp8_cache ? "fp8_e4m3" : "auto";
    est_options.cache_size_in_bytes = 64LL * 1024 * 1024;
    est_options.block_size = 256;
    est_options.world_size = 1;
    est_options.n_local_kv_heads = 1;
    est_options.max_seqs_per_batch = 2;
    est_options.kpool_layout = KPoolCacheLayout::COMPRESSED_WITH_TAIL;

    const KVCacheCapacity capacity =
        estimate_kv_cache_capacity(args, est_options);
    EXPECT_EQ(capacity.num_full_attention_layers(), 2);
    EXPECT_EQ(capacity.slot_size(), fp8_cache ? 528 : 1024);
    EXPECT_EQ(capacity.scale_slot_size(), 0);
    EXPECT_EQ(capacity.enable_mla_kv_cache_fp8(), fp8_cache);
    EXPECT_EQ(capacity.num_indexer_layers(), 1);
    EXPECT_EQ(capacity.kpool_tail_len(), 4);
    EXPECT_EQ(capacity.index_block_size(), 64 * 132);

    const KVCacheShape shape(capacity, args, /*world_size=*/1);
    ASSERT_TRUE(shape.has_index_cache_shape());
    ASSERT_TRUE(shape.has_kpool_tail_shape());
    EXPECT_EQ(shape.key_cache_shape()[1], 256);
    EXPECT_EQ(shape.key_cache_shape()[2], 1);
    EXPECT_EQ(shape.key_cache_shape()[3], fp8_cache ? 528 : 512);
    EXPECT_TRUE(shape.value_cache_shape().empty());
    EXPECT_EQ(shape.index_cache_shape()[1], 64);
    EXPECT_EQ(shape.index_cache_shape()[2], 1);
    EXPECT_EQ(shape.index_cache_shape()[3], 132);
    EXPECT_EQ(shape.kpool_tail_shape()[1], 2);
    EXPECT_EQ(shape.kpool_tail_shape()[2], 4);
    EXPECT_EQ(shape.kpool_tail_shape()[3], 128);

    KVCacheCreateOptions create_options;
    create_options.device(device_)
        .dtype(torch::kBFloat16)
        .num_layers(2)
        .layer_types(args.layer_types())
        .model_type(args.model_type())
        .enable_lighting_indexer(true)
        .enable_mla_kv_cache_fp8(fp8_cache)
        .indexer_cache_enabled_layers(
            resolve_indexer_cache_enabled_layers(args, args.n_layers()));

    KVCache cache_layer0(shape, create_options, /*layer_id=*/0);
    KVCache cache_layer1(shape, create_options, /*layer_id=*/1);
    EXPECT_TRUE(cache_layer0.get_k_cache().defined());
    EXPECT_EQ(cache_layer0.get_k_cache().scalar_type(),
              fp8_cache ? torch::kUInt8 : torch::kBFloat16);
    EXPECT_TRUE(cache_layer0.get_index_cache().defined());
    EXPECT_EQ(cache_layer0.get_index_cache().scalar_type(), torch::kUInt8);
    EXPECT_TRUE(cache_layer0.get_kpool_tail().defined());
    EXPECT_EQ(cache_layer0.get_kpool_tail().scalar_type(), torch::kBFloat16);
    EXPECT_TRUE(cache_layer1.get_k_cache().defined());
    EXPECT_FALSE(cache_layer1.get_index_cache().defined());
    EXPECT_FALSE(cache_layer1.get_kpool_tail().defined());

    ProcessGroup group(0, 1, device_);
    ParallelArgs parallel(0, 1, &group);
    parallel.tp_group_ = &group;
    const auto opts =
        torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
    ModelContext context(parallel, args, QuantArgs(), opts);
    Glm5NextDecoderLayer layer0(context, /*layer_id=*/0);
    Glm5NextDecoderLayer layer1(context, /*layer_id=*/1);

    const int64_t mix_size = args.hc_mult() * (args.hc_mult() + 2);
    auto make_layer_weights = [&](bool include_indexer) {
      auto base = make_weights(args);
      Weights weights;
      for (const auto& [k, v] : base) {
        if (!include_indexer && k.rfind("indexer.", 0) == 0) {
          continue;
        }
        weights["self_attn." + k] = v;
      }
      weights["input_layernorm.weight"] =
          torch::ones({hidden}, torch::kBFloat16);
      weights["post_attention_layernorm.weight"] =
          torch::ones({hidden}, torch::kBFloat16);
      for (const std::string& prefix : {"attn_hc_pre.", "ffn_hc_pre."}) {
        weights[prefix + "hc_fn"] =
            torch::randn({mix_size, args.hc_mult() * hidden},
                         torch::kBFloat16) *
            0.01f;
        weights[prefix + "hc_base"] =
            torch::randn({mix_size}, torch::kFloat32) * 0.05f;
        weights[prefix + "hc_scale"] =
            torch::randn({3}, torch::kFloat32) * 0.05f;
      }
      weights["mlp.gate_proj.weight"] =
          torch::randn({512, hidden}, torch::kBFloat16) * 0.02f;
      weights["mlp.up_proj.weight"] =
          torch::randn({512, hidden}, torch::kBFloat16) * 0.02f;
      weights["mlp.down_proj.weight"] =
          torch::randn({hidden, 512}, torch::kBFloat16) * 0.02f;
      return weights;
    };

    layer0->load_state_dict(
        StateDict(make_layer_weights(/*include_indexer=*/true)));
    layer0->verify_loaded_weights();
    layer1->load_state_dict(
        StateDict(make_layer_weights(/*include_indexer=*/false)));
    layer1->verify_loaded_weights();

    auto x_prefill = torch::randn({5, 4, hidden}, opts) * 0.1f;
    auto pos_prefill = torch::arange(5, opts.dtype(torch::kInt64));
    std::optional<torch::Tensor> residual;
    std::optional<PendingMHC> pending_mhc;
    Selection shared_selection;
    ModelInputParams prefill_params;
    prefill_params.meta.batch_forward_type = BatchForwardType::PREFILL;
    auto meta_prefill = metadata(0, 5, device_);

    x_prefill = layer0->forward(x_prefill,
                                residual,
                                pos_prefill,
                                meta_prefill,
                                cache_layer0,
                                prefill_params,
                                &pending_mhc,
                                /*is_last_layer=*/false,
                                &shared_selection);
    EXPECT_TRUE(shared_selection.lengths.defined());
    auto out_prefill = layer1->forward(x_prefill,
                                       residual,
                                       pos_prefill,
                                       meta_prefill,
                                       cache_layer1,
                                       prefill_params,
                                       &pending_mhc,
                                       /*is_last_layer=*/true,
                                       &shared_selection);
    ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
    EXPECT_TRUE(torch::isfinite(out_prefill.cpu()).all().item<bool>());

    auto x_decode = torch::randn({1, 4, hidden}, opts) * 0.1f;
    auto pos_decode = torch::tensor({5}, opts.dtype(torch::kInt64));
    ModelInputParams decode_params;
    decode_params.meta.batch_forward_type = BatchForwardType::DECODE;
    auto meta_decode = metadata(5, 1, device_);
    Selection decode_shared_selection;
    x_decode = layer0->forward(x_decode,
                               residual,
                               pos_decode,
                               meta_decode,
                               cache_layer0,
                               decode_params,
                               &pending_mhc,
                               /*is_last_layer=*/false,
                               &decode_shared_selection);
    auto out_decode = layer1->forward(x_decode,
                                      residual,
                                      pos_decode,
                                      meta_decode,
                                      cache_layer1,
                                      decode_params,
                                      &pending_mhc,
                                      /*is_last_layer=*/true,
                                      &decode_shared_selection);
    ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
    EXPECT_TRUE(torch::isfinite(out_decode.cpu()).all().item<bool>());
  }
}

TEST_F(GlmSparseTest, SigmoidRoutingPreservesMixtureAndGraphReplay) {
  auto args = model_args();
  args.hidden_size(288);
  args.n_routed_experts(288);
  args.num_experts_per_tok(8);
  args.n_activated_experts(8);
  args.n_group(1);
  args.topk_group(1);
  args.scoring_func("sigmoid");
  args.topk_method("noaux_tc");
  args.norm_topk_prob(true);
  args.routed_scaling_factor(2.5);
  auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
  RoutedMoeGate gate(args, QuantArgs(), opts);
  Weights weights;
  weights["weight"] = torch::eye(288, torch::kFloat32);
  weights["e_score_correction_bias"] =
      torch::randn({288}, torch::kFloat32) * 0.1;
  gate->load_state_dict(StateDict(weights));
  gate->verify_loaded_weights();
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device_, reinterpret_cast<void*>(stream_.stream()));
  auto reference_gate = [&](const torch::Tensor& logits) {
    auto scores = torch::sigmoid(logits);
    auto ids = std::get<1>(torch::topk(
        scores + gate->named_parameters()["bias"], 8, -1, true, false));
    auto selected = scores.gather(1, ids);
    auto scale = selected.sum(-1, true).clamp_min(1e-20).reciprocal();
    return std::make_tuple(selected * scale * 2.5, ids.to(torch::kInt32));
  };
  for (int64_t rows : {1, 2, 16, 2048}) {
    auto input = torch::randn({rows, 288}, opts);
    gate->forward(input, false);
    stream_.synchronize();
    MusaGraphHandle graph;
    graph.capture_begin();
    auto captured = gate->forward(input, false);
    graph.capture_end();
    for (int32_t step = 0; step < 5; ++step) {
      if (step < 2) {
        input.normal_();
      } else {
        input.fill_(step == 2 ? -60.0 : (step == 3 ? -1000.0 : 1000.0));
      }
      graph.replay();
      auto actual_weights = std::get<0>(captured).cpu();
      auto actual_ids = std::get<1>(captured).cpu().to(torch::kInt64);
      auto reference = reference_gate(input);
      auto expected_weights = std::get<0>(reference).cpu();
      auto expected_ids = std::get<1>(reference).cpu().to(torch::kInt64);
      EXPECT_TRUE(torch::equal(actual_ids, expected_ids));
      auto actual_dense = torch::zeros({rows, 288});
      auto expected_dense = torch::zeros_like(actual_dense);
      actual_dense.scatter_(1, actual_ids, actual_weights);
      expected_dense.scatter_(1, expected_ids, expected_weights);
      EXPECT_TRUE(torch::equal(actual_dense.ne(0), expected_dense.ne(0)));
      EXPECT_TRUE(torch::allclose(actual_dense, expected_dense, 1e-6, 1e-7));
      EXPECT_TRUE(torch::isfinite(actual_weights).all().item<bool>());
      EXPECT_TRUE(torch::allclose(
          actual_weights.sum(-1), expected_weights.sum(-1), 1e-6, 1e-7));
    }
  }
  // One-ULP choice margin: the old exp2/reciprocal sigmoid reverses the
  // ordering of experts 7 and 8 (0.499999881 versus 0.500000119).
  auto near_tie = torch::zeros({1, 288}, opts);
  near_tie.select(1, 7).fill_(3.664468765258789);
  near_tie.select(1, 8).fill_(1.7978020906448364);
  auto edge_bias = torch::full({288}, -10.0, opts);
  edge_bias.narrow(0, 0, 7).fill_(1.0);
  edge_bias[7].fill_(-0.4750221371650696);
  edge_bias[8].fill_(-0.3578811287879944);
  gate->named_parameters()["bias"].copy_(edge_bias);
  auto expected = reference_gate(near_tie);
  EXPECT_TRUE(std::get<1>(expected).cpu().eq(7).any().item<bool>());
  gate->forward(near_tie, false);
  stream_.synchronize();
  MusaGraphHandle near_tie_graph;
  near_tie_graph.capture_begin();
  auto actual = gate->forward(near_tie, false);
  near_tie_graph.capture_end();
  near_tie_graph.replay();
  EXPECT_TRUE(torch::equal(std::get<0>(std::get<1>(actual).sort(-1)).cpu(),
                           std::get<0>(std::get<1>(expected).sort(-1)).cpu()));
  EXPECT_FALSE(std::get<1>(actual).cpu().eq(8).any().item<bool>());
  // Exact ties must retain muDNN's selected IDs AND their original order.
  // MATE top-k chooses different experts even with identical input scores.
  for (int64_t rows : {1, 2048}) {
    auto tied_input = torch::zeros({rows, 288}, opts);
    gate->named_parameters()["bias"].zero_();
    for (bool boundary_only : {false, true}) {
      if (boundary_only) {
        edge_bias.fill_(-10.0);
        edge_bias.narrow(0, 0, 7).fill_(1.0);
        edge_bias.narrow(0, 7, 2).zero_();
        gate->named_parameters()["bias"].copy_(edge_bias);
      }
      auto reference = reference_gate(tied_input);
      gate->forward(tied_input, false);
      stream_.synchronize();
      MusaGraphHandle tied_graph;
      tied_graph.capture_begin();
      auto result = gate->forward(tied_input, false);
      tied_graph.capture_end();
      tied_graph.replay();
      EXPECT_TRUE(torch::equal(std::get<1>(result).cpu(),
                               std::get<1>(reference).cpu()));
      EXPECT_TRUE(torch::allclose(
          std::get<0>(result).cpu(), std::get<0>(reference).cpu(), 1e-6, 1e-7));
    }
  }
}

TEST_F(GlmSparseTest, SharedSwiGluMatchesClampedBf16Reference) {
  for (int64_t width : {33, 256, 2048}) {
    auto host_input =
        (torch::arange(6 * width, torch::kFloat32).remainder(47) - 23)
            .reshape({3, 2 * width})
            .to(torch::kBFloat16);
    auto input = host_input.to(device_);
    // Exercise an unaligned but contiguous caller-provided output as well.
    for (int offset : {0, 1}) {
      auto output = torch::empty({3 * width + offset}, input.options())
                        .narrow(0, offset, 3 * width)
                        .view({3, width});
      auto actual =
          kernel::musa::deepseek_v4_shared_swiglu(input, 10.0, output);
      auto gate =
          host_input.narrow(1, 0, width).to(torch::kFloat32).clamp_max(10);
      auto up =
          host_input.narrow(1, width, width).to(torch::kFloat32).clamp(-10, 10);
      EXPECT_TRUE(torch::equal(actual.cpu(),
                               (torch::silu(gate) * up).to(torch::kBFloat16)));
    }
  }
}

TEST_F(GlmSparseTest, GlmFp8RouterAppliesBiasOnlyToSelection) {
  auto args = model_args();
  args.hidden_size(4096);
  args.n_routed_experts(288);
  args.num_experts_per_tok(8);
  args.n_activated_experts(8);
  args.n_group(1);
  args.topk_group(1);
  args.scoring_func("sigmoid");
  args.topk_method("noaux_tc");
  args.norm_topk_prob(true);
  args.routed_scaling_factor(2.5);
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  RoutedMoeGate gate(args, QuantArgs(), opts);
  Weights weights;
  // Expose the first 288 input coordinates directly as BF16 router logits.
  auto projection = torch::zeros({288, 4096}, torch::kBFloat16);
  projection.narrow(1, 0, 288).copy_(torch::eye(288));
  weights["weight"] = projection;
  auto bias = torch::arange(288, torch::kFloat32) * 0.00003;
  weights["e_score_correction_bias"] = bias;
  gate->load_state_dict(StateDict(weights));
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device_, reinterpret_cast<void*>(stream_.stream()));
  for (int64_t rows : {1, 2500}) {
    auto input = torch::zeros({rows, 4096}, opts);
    auto host_logits =
        (torch::arange(rows).unsqueeze(1) + torch::arange(288).unsqueeze(0))
            .remainder(31)
            .to(torch::kBFloat16) *
        0.125;
    input.narrow(1, 0, 288).copy_(host_logits);
    auto [weights_out, ids] = gate->forward(input, true);
    auto scores = torch::sigmoid(host_logits.to(torch::kFloat32));
    auto expected_ids = std::get<1>((scores + bias).topk(8, -1));
    auto expected = scores.gather(1, expected_ids);
    expected *= 2.5 / expected.sum(-1, true);
    auto actual_dense = torch::zeros_like(scores);
    actual_dense.scatter_(1, ids.cpu().to(torch::kInt64), weights_out.cpu());
    auto expected_dense = torch::zeros_like(scores);
    expected_dense.scatter_(1, expected_ids, expected);
    EXPECT_TRUE(torch::allclose(actual_dense, expected_dense, 1e-5, 1e-6));
  }
}

TEST_F(GlmSparseTest, AttentionDpReturnsUnequalRowsToExpertSenders) {
  const char* rank_text = std::getenv("XLLM_GLM_MEGA_RANK");
  if (!rank_text) {
    GTEST_SKIP() << "Requires eight-process MegaMoE launcher";
  }
  const int32_t rank = std::stoi(rank_text);
  const torch::Device device(torch::kPrivateUse1, rank);
  c10::musa::MUSAGuard device_guard(device);
  const auto stream = c10::musa::getStreamFromPool(false, rank);
  c10::StreamGuard stream_guard(stream.unwrap());
  auto group = create_process_group(rank,
                                    rank,
                                    {0, 1, 2, 3, 4, 5, 6, 7},
                                    8,
                                    8,
                                    29963,
                                    "127.0.0.1",
                                    "glm_attention_dp",
                                    device);
  auto workspace = MusaMegaMoe::acquire(group.get());
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device, reinterpret_cast<void*>(stream.stream()));
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  auto fp8 = opts.dtype(torch::kFloat8_e4m3fn);
  auto fp32 = opts.dtype(torch::kFloat32);
  auto w13 = torch::ones({36, 4096, 4096}, fp8);
  auto s13 = torch::ones({36, 32, 32}, fp32);
  s13.narrow(1, 0, 16).fill_(1.0 / 256);
  s13.narrow(1, 16, 16).fill_(1.0 / 1024);
  std::tie(w13, s13) = MusaMegaMoe::transform_gate_up(w13, s13);
  auto w2 = torch::ones({36, 4096, 2048}, fp8);
  auto s2 = torch::full(
      {36, 32, 16}, static_cast<float>(rank + 1) / (8 * 2048), fp32);
  for (int32_t round = 0; round < 3; ++round) {
    const int32_t rows = round == 0 ? (rank == 3 ? 6 : 0) : (rank + round) % 8;
    const int32_t max_rows = round == 0 ? 6 : 7;
    // Vary the input per source rank and row. All eight expert ranks
    // contribute, but each sender must receive only its own rows in order.
    auto values = (torch::arange(rows, fp32) + rank + 1) / 16;
    auto input = values.to(torch::kBFloat16)
                     .unsqueeze(1)
                     .expand({rows, 4096})
                     .contiguous();
    auto ids = (torch::arange(8, opts.dtype(torch::kInt32)) * 36)
                   .unsqueeze(0)
                   .repeat({rows, 1});
    auto weights = torch::full({rows, 8}, 2.5 / 8, fp32);
    auto actual = workspace->forward_local_shard(
        input, ids, weights, w13, s13, w2, s2, 10.0, max_rows, false, {});
    auto gate = (values * 16).clamp_max(10);
    auto expected = ((gate * gate.sigmoid()) * (values * 4) * (2.5 * 4.5 / 8))
                        .unsqueeze(1)
                        .expand({rows, 4096});
    EXPECT_EQ(actual.sizes(), input.sizes());
    EXPECT_TRUE(torch::allclose(
        actual.to(torch::kFloat32).cpu(), expected.cpu(), 0.04, 0.02))
        << "rank=" << rank << " round=" << round;
  }
  ASSERT_EQ(musaStreamSynchronize(stream.stream()), musaSuccess);
}

TEST_F(GlmSparseTest, MegaMoeEp8WorkerPreservesClampOwnershipAndReplay) {
  const char* rank_text = std::getenv("XLLM_GLM_MEGA_RANK");
  if (rank_text == nullptr) {
    GTEST_SKIP() << "Requires eight-process MegaMoE launcher";
  }
  const int32_t rank = std::stoi(rank_text);
  const torch::Device device(torch::kPrivateUse1, rank);
  c10::musa::MUSAGuard device_guard(device);
  const auto stream = c10::musa::getStreamFromPool(false, rank);
  c10::StreamGuard stream_guard(stream.unwrap());
  auto group =
      create_process_group(rank,
                           rank,
                           std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7},
                           8,
                           8,
                           29961,
                           "127.0.0.1",
                           "glm_mega_ep",
                           device);
  auto workspace = MusaMegaMoe::acquire(group.get());
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device, reinterpret_cast<void*>(stream.stream()));
  auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  {
    auto args = model_args(64, 4096, 1536);
    args.model_type("glm5_next");
    args.n_routed_experts(288);
    args.num_experts_per_tok(8);
    args.moe_intermediate_size(2048);
    args.n_shared_experts(0);
    ParallelArgs parallel(rank, 8, group.get());
    parallel.tp_group_ = group.get();
    QuantArgs quant;
    quant.quant_method("fp8");
    RoutedMoe moe(args, quant, parallel, opts);
    Weights unowned;
    unowned["experts." + std::to_string(((rank + 1) % 8) * 36) +
            ".gate_proj.weight"] =
        torch::ones({2048, 4096}, torch::kFloat8_e4m3fn);
    moe->load_state_dict(StateDict(unowned));
    EXPECT_FALSE(moe->named_parameters().contains("w13"));
    EXPECT_FALSE(moe->named_parameters().contains("w2"));
  }
  // Constant matrices give an independent closed-form reference and force
  // gate>10/up>10, so silently dropping the clamp cannot pass this test.
  auto gate =
      torch::full({36, 2048, 4096}, 1.0, opts.dtype(torch::kFloat8_e4m3fn));
  auto up = torch::ones_like(gate);
  auto w13 = torch::cat({gate, up}, 1);
  auto s13 = torch::ones({36, 32, 32}, opts.dtype(torch::kFloat32));
  s13.narrow(1, 0, 16).fill_(1.0 / 256);
  s13.narrow(1, 16, 16).fill_(1.0 / 1024);
  std::tie(w13, s13) = MusaMegaMoe::transform_gate_up(w13, s13);
  gate = torch::Tensor();
  up = torch::Tensor();
  auto w2 =
      torch::full({36, 4096, 2048}, 1.0, opts.dtype(torch::kFloat8_e4m3fn));
  // Each destination rank has a distinct expert scale, exposing missing or
  // duplicated remote contributions as well as route weighting errors.
  auto s2 = torch::full({36, 32, 16},
                        static_cast<float>(rank + 1) / (8 * 2048),
                        opts.dtype(torch::kFloat32));
  for (int64_t tokens : {1, 9, 2048, 4096, 4092, 2048}) {
    SCOPED_TRACE(tokens);
    LOG(INFO) << "GLM_MEGA_SHAPE tokens=" << tokens;
    auto input = torch::ones({tokens, 4096}, opts);
    auto ids = (torch::arange(8, opts.dtype(torch::kInt32)) * 36)
                   .unsqueeze(0)
                   .repeat({tokens, 1});
    auto weights =
        torch::full({tokens, 8}, 2.5 / 8, opts.dtype(torch::kFloat32));
    auto execute = [&]() {
      return workspace->forward(input, ids, weights, w13, s13, w2, s2, 10.0);
    };
    auto eager = execute();
    group->allreduce(eager);
    stream.synchronize();
    MusaGraphHandle graph;
    graph.capture_begin();
    auto output = execute();
    graph.capture_end();
    for (float value : {0.5f, 1.0f, 4.0f, 1.0f}) {
      input.fill_(value);
      graph.replay();
      auto combined = output.clone();
      group->allreduce(combined);
      auto expected = execute();
      group->allreduce(expected);
      stream.synchronize();
      EXPECT_TRUE(torch::equal(combined.cpu(), expected.cpu()))
          << "input=" << value << " max_difference="
          << (combined.cpu().to(torch::kFloat32) -
              expected.cpu().to(torch::kFloat32))
                 .abs()
                 .max()
                 .item<float>();
      const double clipped_gate = std::min(16.0 * value, 10.0);
      const double clipped_up = std::min(4.0 * value, 10.0);
      const double activation =
          clipped_gate / (1.0 + std::exp(-clipped_gate)) * clipped_up;
      const double expected_scalar = activation * 2.5 * 4.5 / 8;
      EXPECT_TRUE(torch::allclose(combined.cpu().to(torch::kFloat32),
                                  torch::full({tokens, 4096}, expected_scalar),
                                  0.04,
                                  0.02))
          << "tokens=" << tokens << " input=" << value
          << " actual=" << combined.cpu()[0][0].item<float>()
          << " expected=" << expected_scalar;
    }
  }
  for (int64_t total : {7, 32769}) {
    const int64_t count = total / 8 + (rank < total % 8);
    auto input = torch::ones({count, 4096}, opts);
    auto ids = (torch::arange(8, opts.dtype(torch::kInt32)) * 36)
                   .unsqueeze(0)
                   .repeat({count, 1});
    auto weights =
        torch::full({count, 8}, 2.5 / 8, opts.dtype(torch::kFloat32));
    auto actual = workspace->forward_local_shard(
        input, ids, weights, w13, s13, w2, s2, 10.0, (total + 7) / 8, true, {});
    stream.synchronize();
    const double expected =
        10.0 / (1.0 + std::exp(-10.0)) * 4.0 * 2.5 * 4.5 / 8;
    EXPECT_TRUE(torch::allclose(actual.cpu().to(torch::kFloat32),
                                torch::full({count, 4096}, expected),
                                0.04,
                                0.02))
        << "global rows=" << total << " local rows=" << count;
  }
  // Check quantized dispatch and nonuniform block scales against independent
  // BF16 matrix operations. Each rank owns a different nonzero local expert.
  torch::manual_seed(1700 + rank);
  const int64_t local_expert = 5 + 3 * rank;
  auto float_opts = opts.dtype(torch::kFloat32);
  auto make_quantized = [&](int64_t rows, int64_t cols) {
    auto scales =
        torch::rand({rows / 128, cols / 128}, float_opts) * 0.002 + 0.001;
    auto expanded = scales.repeat_interleave(128, 0).repeat_interleave(128, 1);
    auto quantized = (torch::randn({rows, cols}, float_opts) * 0.02 / expanded)
                         .to(torch::kFloat8_e4m3fn);
    auto reference =
        (quantized.to(torch::kFloat32) * expanded).to(torch::kBFloat16);
    return std::make_tuple(quantized, scales, reference);
  };
  auto [gate_q, gate_s, gate_ref] = make_quantized(2048, 4096);
  auto [up_q, up_s, up_ref] = make_quantized(2048, 4096);
  auto [down_q, down_s, down_ref] = make_quantized(4096, 2048);
  {
    auto raw = torch::zeros_like(w13);
    auto scales = torch::ones({36, 32, 32}, float_opts);
    raw[local_expert].narrow(0, 0, 2048).copy_(gate_q);
    raw[local_expert].narrow(0, 2048, 2048).copy_(up_q);
    scales[local_expert].narrow(0, 0, 16).copy_(gate_s);
    scales[local_expert].narrow(0, 16, 16).copy_(up_s);
    std::tie(w13, s13) = MusaMegaMoe::transform_gate_up(raw, scales);
  }
  w2[local_expert].copy_(down_q);
  s2[local_expert].copy_(down_s);
  for (int64_t tokens : {1, 9, 2048}) {
    SCOPED_TRACE(tokens);
    torch::manual_seed(1800 + tokens);
    auto input =
        torch::randn({tokens, 4096}, torch::kBFloat16).to(device) * 0.5;
    auto expert_ranks = torch::arange(8, opts.dtype(torch::kInt32));
    auto ids = (expert_ranks * 39 + 5).unsqueeze(0).repeat({tokens, 1});
    auto weights = (torch::arange(1, 9, float_opts) * (2.5 / 36))
                       .unsqueeze(0)
                       .repeat({tokens, 1});
    auto actual =
        workspace->forward(input, ids, weights, w13, s13, w2, s2, 10.0);
    group->allreduce(actual);
    auto gate_result =
        torch::matmul(input, gate_ref.t()).to(torch::kFloat32).clamp_max(10.0);
    auto up_result =
        torch::matmul(input, up_ref.t()).to(torch::kFloat32).clamp(-10.0, 10.0);
    auto activation =
        (torch::silu(gate_result) * up_result).to(torch::kBFloat16);
    auto reference = torch::matmul(activation, down_ref.t());
    reference.mul_((rank + 1) * (2.5 / 36));
    group->allreduce(reference);
    stream.synchronize();
    auto actual_fp32 = actual.cpu().to(torch::kFloat32).flatten();
    auto expected_fp32 = reference.cpu().to(torch::kFloat32).flatten();
    EXPECT_TRUE(torch::isfinite(actual_fp32).all().item<bool>());
    const double relative_l2 =
        ((actual_fp32 - expected_fp32).norm() / expected_fp32.norm())
            .item<double>();
    const double cosine = ((actual_fp32 * expected_fp32).sum() /
                           (actual_fp32.norm() * expected_fp32.norm()))
                              .item<double>();
    LOG(INFO) << "GLM_MEGA_REFERENCE tokens=" << tokens
              << " relative_l2=" << relative_l2 << " cosine=" << cosine;
    EXPECT_LT(relative_l2, 0.08);
    EXPECT_GT(cosine, 0.995);
  }
}

// Quantized top-k is discontinuous at BF16/FP8 rounding boundaries. Build a
// single-device reference with the same GEMM row shapes, then use the original
// unpartitioned IndexPool update and attention kernels. No CP communication or
// CP cache-update helper participates in this oracle.
std::pair<torch::Tensor, Selection> dsa_partition_reference(
    Glm5NextSparseAttention& layer,
    const torch::Tensor& input,
    const torch::Tensor& positions,
    const AttentionMetadata& meta,
    KVCache& cache,
    const ModelArgs& args,
    int64_t world) {
  auto modules = layer->named_modules();
  auto replicated = [&](const std::string& name, const torch::Tensor& value) {
    return std::dynamic_pointer_cast<ReplicatedLinearImpl>(modules[name])
        ->forward(value)
        .clone();
  };
  auto norm = [&](const std::string& name, torch::Tensor value) {
    return std::get<0>(std::dynamic_pointer_cast<RMSNormImpl>(modules[name])
                           ->forward(value))
        .clone();
  };
  auto column = [&](const std::string& name, const torch::Tensor& value) {
    return std::dynamic_pointer_cast<ColumnParallelLinearImpl>(modules[name])
        ->forward(value)
        .clone();
  };
  const int64_t tokens = input.size(0);
  auto key = torch::empty({tokens, 128}, input.options());
  auto gate = torch::empty_like(key);
  auto q = torch::empty({tokens, args.n_heads(), 256}, input.options());
  auto latent = torch::empty({tokens, 512}, input.options());
  auto iq = torch::empty({tokens, 32, 128}, input.options());
  auto weights =
      torch::empty({tokens, 32}, input.options().dtype(torch::kFloat32));
  auto shards = torch::tensor_split(input, world);
  int64_t begin = 0;
  for (int64_t rank = 0; rank < world; ++rank) {
    const int64_t count = shards[rank].size(0);
    if (count == 0) {
      continue;
    }
    auto raw = replicated("indexer_wk_weights_proj", shards[rank])
                   .narrow(1, 0, 128)
                   .to(torch::kFloat32)
                   .contiguous();
    key.narrow(0, begin, count)
        .copy_(norm("indexer_k_norm", raw).to(torch::kBFloat16));
    gate.narrow(0, begin, count)
        .copy_(replicated("indexer_compress_gate", shards[rank]));
    begin += count;
    auto rows = torch::arange(count, positions.options()) * world + rank;
    auto x = input.index_select(0, rows);
    auto fused = replicated("fused_qkv_a_proj", x);
    auto q_norm = norm("q_a_layernorm",
                       fused.narrow(1, 0, args.q_lora_rank()).contiguous());
    latent.index_copy_(
        0,
        rows,
        norm("kv_a_layernorm",
             fused.narrow(1, args.q_lora_rank(), 512).contiguous()));
    q.index_copy_(
        0, rows, column("q_b_proj", q_norm).view({count, args.n_heads(), 256}));
    iq.index_copy_(
        0, rows, replicated("indexer_wq_b", q_norm).view({count, 32, 128}));
    weights.index_copy_(
        0, rows, replicated("indexer_weights_proj", x.to(torch::kFloat32)));
  }
  auto parameters = layer->named_parameters();
  auto index_cache = cache.get_index_cache();
  auto tail = cache.get_kpool_tail();
  auto selection =
      kernel::musa::glm5_next_indexer(iq,
                                      key,
                                      gate,
                                      weights,
                                      parameters["indexer_compress_ape"],
                                      positions,
                                      meta.q_cu_seq_lens,
                                      meta.linear_state_indices,
                                      meta.linear_state_read_indices,
                                      meta.block_table,
                                      index_cache,
                                      tail,
                                      meta.max_seq_len,
                                      args.index_topk());
  auto kv = parameters["kv_b_proj.weight"].view({args.n_heads(), 512, 512});
  auto wk = kv.narrow(1, 0, 256).transpose(1, 2).contiguous();
  auto wv = kv.narrow(1, 256, 256).transpose(1, 2).contiguous();
  auto main_cache = cache.get_k_cache();
  auto attention = glm5_next_mla_attention(q,
                                           latent,
                                           wk,
                                           wv,
                                           selection.tokens,
                                           selection.lengths,
                                           selection.rows,
                                           positions,
                                           meta.block_table,
                                           meta.slot_mapping,
                                           main_cache);
  auto output =
      std::dynamic_pointer_cast<RowParallelLinearImpl>(modules["o_proj"])
          ->forward(attention.flatten(1, 2))
          .clone();
  return {output, selection};
}

class DsaCpCountingGroup final : public ProcessGroup {
 public:
  explicit DsaCpCountingGroup(ProcessGroup& delegate)
      : ProcessGroup(delegate.rank(), delegate.world_size(), delegate.device()),
        delegate_(delegate) {}
  torch::Tensor allgather_base_sync(const torch::Tensor& input) override {
    record(input);
    return delegate_.allgather_base_sync(input);
  }
  c10::intrusive_ptr<c10d::Work> allgather_base_async(
      const torch::Tensor& input,
      torch::Tensor& output) override {
    record(input);
    return delegate_.allgather_base_async(input, output);
  }
  void all_to_all_single(
      torch::Tensor output,
      torch::Tensor input,
      std::vector<int64_t> receive = {},
      std::vector<int64_t> send = {},
      bool async = false,
      c10::intrusive_ptr<c10d::Work>* work = nullptr) override {
    ++exchanges;
    delegate_.all_to_all_single(output, input, receive, send, async, work);
  }
  void allreduce(torch::Tensor& input) override {
    ++reductions;
    delegate_.allreduce(input);
  }
  c10::intrusive_ptr<c10d::Work> allreduce_async(
      torch::Tensor& input) override {
    ++reductions;
    return delegate_.allreduce_async(input);
  }
  c10::intrusive_ptr<c10d::Work> send_async(const torch::Tensor& tensor,
                                            int dst,
                                            int tag = 0) override {
    ++halo_sends;
    return delegate_.send_async(tensor, dst, tag);
  }
  c10::intrusive_ptr<c10d::Work> recv_async(torch::Tensor& tensor,
                                            int src,
                                            int tag = 0) override {
    ++halo_recvs;
    return delegate_.recv_async(tensor, src, tag);
  }
  int64_t exchanges = 0, reductions = 0, latent_gathers = 0, pool_gathers = 0,
          halo_gathers = 0, halo_sends = 0, halo_recvs = 0;

 private:
  void record(const torch::Tensor& input) {
    if (input.dim() == 1) {
      if (input.scalar_type() == torch::kUInt8) {
        ++pool_gathers;  // fused pool packets and recurrent tail rows
      } else {
        EXPECT_EQ(input.scalar_type(), torch::kInt64);  // positions only
      }
      return;
    }
    EXPECT_EQ(input.dim(), 2);
    if (input.scalar_type() == torch::kUInt8) {
      EXPECT_EQ(input.size(1), 132);
      ++pool_gathers;
    } else {
      EXPECT_EQ(input.scalar_type(), torch::kBFloat16);
      EXPECT_EQ(input.size(1), 512);
      ++latent_gathers;
    }
  }
  ProcessGroup& delegate_;
};

TEST(GlmDsaCpTest, McclContextParallelWorker) {
  const char* rank_text = std::getenv("XLLM_GLM_DSA_CP_RANK");
  const char* port_text = std::getenv("XLLM_GLM_DSA_CP_PORT");
  if (rank_text == nullptr || port_text == nullptr) {
    GTEST_SKIP() << "Requires run_dsa_cp_test.sh";
  }
  at::detail::getMUSAHooks().initMUSA();
  torch::NoGradGuard no_grad;
  torch::manual_seed(532);
  const int32_t rank = std::stoi(rank_text);
  constexpr int32_t kWorld = 8;
  const bool production = std::getenv("XLLM_GLM_DSA_CP_PRODUCTION") != nullptr;
  const torch::Device device(torch::kPrivateUse1, rank);
  c10::musa::MUSAGuard device_guard(device);
  const auto stream = c10::musa::getStreamFromPool(false, rank);
  c10::StreamGuard stream_guard(stream.unwrap());
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device, reinterpret_cast<void*>(stream.stream()));
  std::vector<int32_t> ranks(kWorld);
  std::iota(ranks.begin(), ranks.end(), 0);
  auto real = create_process_group(rank,
                                   rank,
                                   ranks,
                                   kWorld,
                                   kWorld,
                                   std::stoi(port_text),
                                   "127.0.0.1",
                                   "glm_dsa_cp_test",
                                   device);
  DsaCpCountingGroup counted(*real);
  ProcessGroup one(0, 1, device);
  ParallelArgs cp(rank,
                  kWorld,
                  /*dp_size=*/1,
                  /*cp_size=*/kWorld,
                  real.get(),
                  /*ep_size=*/1);
  cp.tp_group_ = &one;
  cp.cp_group_ = &counted;
  cp.kv_split_size(1);
  ParallelArgs serial(0, 1, &one);
  serial.tp_group_ = &one;
  auto args = production ? model_args(64, 4096, 1536) : model_args(64);
  args.index_topk(std::getenv("XLLM_GLM_DSA_CP_TOPK") == nullptr
                      ? 64
                      : std::stoi(std::getenv("XLLM_GLM_DSA_CP_TOPK")));
  auto weights = make_weights(args);
  auto opts = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  Glm5NextSparseAttention local(args, cp, opts), full(args, serial, opts);
  Glm5NextSparseAttention reused(args, cp, opts, /*enable_indexer=*/false);
  std::vector<Glm5NextSparseAttention> layers{local, full, reused};
  for (auto& layer : layers) {
    layer->load_state_dict(StateDict(weights));
    layer->verify_loaded_weights();
  }
  EXPECT_EQ(local->named_parameters()["q_b_proj.weight"].size(0), 64 * 256);
  auto compare = [&](const torch::Tensor& actual,
                     const torch::Tensor& expected,
                     const std::string& label) {
    ASSERT_EQ(actual.sizes(), expected.sizes()) << label;
    if (actual.numel() == 0) {
      return;
    }
    auto a = actual.cpu().to(torch::kFloat32);
    auto b = expected.cpu().to(torch::kFloat32);
    const float error = (a - b).abs().max().item<float>();
    EXPECT_TRUE(torch::allclose(a, b, 0.04, 0.004))
        << label << " error=" << error;
    LOG(INFO) << "DSA CP " << label << " rank=" << rank
              << " max_abs_error=" << error;
  };
  const std::vector<int64_t> lengths =
      production ? std::vector<int64_t>{129}
                 : std::vector<int64_t>{1, 7, 128, 129, 2048, 4092, 4096};
  for (const bool fp8_cache : {false, true}) {
    for (const int64_t tokens : lengths) {
      SCOPED_TRACE("tokens=" + std::to_string(tokens) +
                   " fp8=" + std::to_string(fp8_cache));
      auto local_cache =
          Glm5NextSparseAttentionImpl::create_cache(36, 6, opts, fp8_cache);
      auto full_cache =
          Glm5NextSparseAttentionImpl::create_cache(36, 6, opts, fp8_cache);
      auto reference_cache =
          Glm5NextSparseAttentionImpl::create_cache(36, 6, opts, fp8_cache);
      auto reuse_cache =
          Glm5NextSparseAttentionImpl::create_cache(36, 6, opts, fp8_cache);
      const int64_t batch = tokens == 1 ? 1 : 2;
      std::vector<int64_t> starts(batch, 0);
      for (int32_t phase = 0; phase < 2; ++phase) {
        const std::vector<int64_t> sizes =
            phase == 0
                ? (batch == 1 ? std::vector<int64_t>{tokens}
                              : std::vector<int64_t>{tokens / 7 + 1,
                                                     tokens - tokens / 7 - 1})
                : (batch == 1 ? std::vector<int64_t>{3}
                              : std::vector<int64_t>{3, 5});
        std::vector<int32_t> cu{0}, ids, read_ids;
        std::vector<int64_t> positions, slots;
        ids.reserve(batch);
        read_ids.reserve(batch);
        positions.reserve(tokens + 8);
        slots.reserve(tokens + 8);
        cu.reserve(batch + 1);
        auto table = torch::arange(batch * 18, torch::kInt32)
                         .view({batch, 18})
                         .flip({1})
                         .contiguous();
        for (int64_t request = 0; request < batch; ++request) {
          for (int64_t position = starts[request];
               position < starts[request] + sizes[request];
               ++position) {
            positions.emplace_back(position);
            slots.emplace_back(
                table.data_ptr<int32_t>()[request * 18 + position / 256] * 256 +
                position % 256);
          }
          cu.emplace_back(positions.size());
          ids.emplace_back(request + 1 + (phase == 1 ? 2 : 0));
          read_ids.emplace_back(request + 1);
          starts[request] += sizes[request];
        }
        AttentionMetadata meta{};
        meta.is_prefill = true;
        meta.is_chunked_prefill = phase == 1;
        meta.q_cu_seq_lens = torch::tensor(cu, torch::kInt32).to(device);
        meta.block_table = table.to(device);
        meta.linear_state_indices =
            torch::tensor(ids, torch::kInt32).to(device);
        meta.linear_state_read_indices =
            torch::tensor(read_ids, torch::kInt32).to(device);
        meta.slot_mapping = torch::tensor(slots, torch::kInt64).to(device);
        meta.max_seq_len = *std::max_element(starts.begin(), starts.end());
        auto pos = torch::tensor(positions, torch::kInt64).to(device);
        auto input =
            (torch::randn({pos.numel(), args.hidden_size()}, torch::kBFloat16) *
             0.3)
                .to(device);
        auto unpartitioned = full->forward(pos, input, meta, full_cache);
        auto expected = dsa_partition_reference(
            full, input, pos, meta, reference_cache, args, kWorld);
        const auto baseline_diff =
            expected.first.cpu().to(torch::kFloat32) -
            unpartitioned.first.cpu().to(torch::kFloat32);
        const double relative_rmse =
            std::sqrt(baseline_diff.square().mean().item<double>() /
                      unpartitioned.first.cpu()
                          .to(torch::kFloat32)
                          .square()
                          .mean()
                          .item<double>());
        const auto changed_rows =
            std::get<0>(expected.second.tokens.cpu().sort(1))
                .ne(std::get<0>(unpartitioned.second.tokens.cpu().sort(1)))
                .any(1);
        const double changed_fraction =
            changed_rows.to(torch::kFloat32).mean().item<double>();
        EXPECT_LT(relative_rmse, 0.02) << "unpartitioned BF16 baseline drift";
        EXPECT_LE(changed_fraction, 0.01)
            << "unpartitioned candidate-set drift";
        LOG(INFO) << "DSA full-M baseline tokens=" << pos.numel()
                  << " rank=" << rank << " relative_rmse=" << relative_rmse
                  << " changed_rows=" << changed_rows.sum().item<int64_t>()
                  << " max_abs_error="
                  << baseline_diff.abs().max().item<float>();
        auto sharded = meta;
        sharded.glm5_prefill_cp_enabled = true;
        sharded.glm5_prefill_cp_rank = rank;
        sharded.glm5_prefill_cp_size = kWorld;
        sharded.glm5_prefill_global_rows = pos.numel();
        sharded.glm5_prefill_row_offsets = {0};
        auto partitions = torch::tensor_split(
            torch::arange(pos.numel(), torch::kInt64), kWorld);
        for (const auto& part : partitions) {
          sharded.glm5_prefill_row_offsets.emplace_back(
              sharded.glm5_prefill_row_offsets.back() + part.numel());
        }
        const int64_t begin = sharded.glm5_prefill_row_offsets[rank];
        const int64_t count = partitions[rank].numel();
        sharded.glm5_prefill_local_row_begin = begin;
        sharded.glm5_prefill_local_row_end = begin + count;
        sharded.glm5_prefill_cp_layout =
            build_glm5_next_cp_layout(pos, sharded, counted);
        const int64_t exchanges = counted.exchanges,
                      gathers = counted.latent_gathers,
                      pool_gathers = counted.pool_gathers,
                      halo_gathers = counted.halo_gathers,
                      halo_sends = counted.halo_sends,
                      halo_recvs = counted.halo_recvs;
        int64_t expected_halo_sends = 0;
        int64_t expected_halo_recvs = 0;
        if (count > 0) {
          const int64_t source_end = begin + count;
          for (int32_t dst = rank + 1; dst < kWorld; ++dst) {
            if (partitions[dst].numel() == 0) {
              continue;
            }
            if (sharded.glm5_prefill_row_offsets[dst] - 3 >= source_end) {
              break;
            }
            ++expected_halo_sends;
          }
        }
        int32_t last_owner = -1;
        for (int64_t row = std::max<int64_t>(0, begin - 3); row < begin;
             ++row) {
          const int32_t owner = static_cast<int32_t>(
              std::upper_bound(sharded.glm5_prefill_row_offsets.begin(),
                               sharded.glm5_prefill_row_offsets.end(),
                               row) -
              sharded.glm5_prefill_row_offsets.begin() - 1);
          if (owner != last_owner) {
            ++expected_halo_recvs;
            last_owner = owner;
          }
        }
        auto actual = local->forward(pos.narrow(0, begin, count),
                                     input.narrow(0, begin, count),
                                     sharded,
                                     local_cache);
        EXPECT_EQ(counted.exchanges,
                  exchanges + 2);  // activation scatter/restore
        EXPECT_EQ(counted.latent_gathers, gathers + 1);
        EXPECT_EQ(counted.pool_gathers, pool_gathers + 1);
        EXPECT_EQ(counted.halo_gathers, halo_gathers);
        EXPECT_EQ(counted.halo_sends, halo_sends + expected_halo_sends);
        EXPECT_EQ(counted.halo_recvs, halo_recvs + expected_halo_recvs);
        EXPECT_EQ(counted.reductions, 0);
        compare(actual.first,
                expected.first.narrow(0, begin, count),
                "prefill output");
        EXPECT_TRUE(torch::equal(
            std::get<0>(actual.second.tokens.cpu().sort(1)),
            std::get<0>(
                expected.second.tokens.narrow(0, begin, count).cpu().sort(1))));
        EXPECT_TRUE(
            torch::equal(actual.second.rows.cpu(),
                         expected.second.rows.narrow(0, begin, count).cpu()));
        EXPECT_TRUE(torch::equal(
            actual.second.lengths.cpu(),
            expected.second.lengths.narrow(0, begin, count).cpu()));
        EXPECT_TRUE(torch::equal(local_cache.get_k_cache().cpu(),
                                 reference_cache.get_k_cache().cpu()));
        EXPECT_TRUE(torch::equal(local_cache.get_index_cache().cpu(),
                                 reference_cache.get_index_cache().cpu()));
        EXPECT_TRUE(torch::equal(local_cache.get_kpool_tail().cpu(),
                                 reference_cache.get_kpool_tail().cpu()));
        auto shared = reused->forward(pos.narrow(0, begin, count),
                                      input.narrow(0, begin, count),
                                      sharded,
                                      reuse_cache,
                                      &actual.second);
        compare(shared.first, actual.first, "shared selection output");
        EXPECT_TRUE(torch::equal(shared.second.tokens.cpu(),
                                 actual.second.tokens.cpu()));
      }
      // Read the completed CP caches through the original single-rank path.
      // Only KDA/DSA state ownership is checked; this is not CP Decode support.
      auto next = metadata(starts[0], 1, device);
      next.block_table =
          torch::arange(18, torch::kInt32).flip({0}).unsqueeze(0).to(device);
      next.linear_state_indices = torch::tensor({3}, torch::kInt32).to(device);
      next.slot_mapping =
          torch::tensor({(17 - starts[0] / 256) * 256 + starts[0] % 256},
                        torch::kInt64)
              .to(device);
      auto input =
          (torch::randn({1, args.hidden_size()}, torch::kBFloat16) * 0.3)
              .to(device);
      auto pos = torch::tensor({starts[0]}, torch::kInt64).to(device);
      compare(full->forward(pos, input, next, local_cache).first,
              full->forward(pos, input, next, reference_cache).first,
              "first token after CP");
    }
  }
  EXPECT_GT(counted.pool_gathers, 0);
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
}

TEST_F(GlmSparseTest, VerifySharedExpertMatchesUnsplitForwardAcrossStreams) {
  const auto opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  ProcessGroup one(0, 1, device_);
  QuantArgs quant;
  quant.quant_method("fp8").weight_block_size({128, 128});
  RoutedMoeSharedExpert shared(4096, 256, "silu", quant, &one, opts, 10.0);
  Weights weights;
  for (const std::string projection : {"gate_proj", "up_proj", "down_proj"}) {
    const int32_t rows = projection == "down_proj" ? 4096 : 256;
    const int32_t cols = projection == "down_proj" ? 256 : 4096;
    weights[projection + ".weight"] =
        (torch::randn({rows, cols}, torch::kFloat32) * 5)
            .to(torch::kFloat8_e4m3fn);
    weights[projection + ".weight_scale_inv"] =
        torch::full({rows / 128, cols / 128}, 0.001, torch::kFloat32);
  }
  shared->load_state_dict(StateDict(weights));
  const auto side =
      c10::musa::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0);
  ASSERT_NE(side.stream(), stream_.stream());
  musaEvent_t ready, done;
  ASSERT_EQ(musaEventCreateWithFlags(&ready, musaEventDisableTiming),
            musaSuccess);
  ASSERT_EQ(musaEventCreateWithFlags(&done, musaEventDisableTiming),
            musaSuccess);
  for (int32_t rows : {6, 1, 12, 6}) {
    auto input = torch::randn({rows, 4096}, torch::kBFloat16).to(device_);
    auto expected = shared->forward(input).clone();
    ASSERT_EQ(musaEventRecord(ready, stream_.stream()), musaSuccess);
    ASSERT_EQ(musaStreamWaitEvent(side.stream(), ready, 0), musaSuccess);
    torch::Tensor partial;
    {
      c10::StreamGuard side_guard(side.unwrap());
      partial = shared->start_verify(input);
      ASSERT_EQ(musaEventRecord(done, side.stream()), musaSuccess);
    }
    ASSERT_EQ(musaStreamWaitEvent(stream_.stream(), done, 0), musaSuccess);
    const auto actual = shared->finish_verify(partial, input);
    EXPECT_TRUE(torch::equal(actual.cpu(), expected.cpu())) << "rows=" << rows;

    // Exercise the eager verify fork/join with the complete shared MLP on
    // the auxiliary stream and an independent result on the caller.
    auto next_input = input.neg();
    auto reference = shared->forward(next_input).clone();
    ASSERT_EQ(musaEventRecord(ready, stream_.stream()), musaSuccess);
    auto pending = std::async(
        std::launch::async, at::wrapPropagateTLSState([&] {
          c10::StreamGuard side_guard(side.unwrap());
          EXPECT_EQ(musaStreamWaitEvent(side.stream(), ready, 0), musaSuccess);
          auto output = shared->forward(next_input);
          EXPECT_EQ(musaEventRecord(done, side.stream()), musaSuccess);
          return output;
        }));
    auto routed = next_input.mul(0.5);
    auto side_output = pending.get();
    ASSERT_EQ(musaStreamWaitEvent(stream_.stream(), done, 0), musaSuccess);
    EXPECT_TRUE(
        torch::equal((routed + side_output).cpu(), (routed + reference).cpu()))
        << "rows=" << rows;
  }
  EXPECT_EQ(musaEventDestroy(done), musaSuccess);
  EXPECT_EQ(musaEventDestroy(ready), musaSuccess);
}

TEST_F(GlmSparseTest, CpLocalOperationsAtModelDimensions) {
  // Production dimensions with FP8 replicated weights. The eight contiguous
  // shards are checked independently on one device; the mixed-model worker
  // separately verifies real CP8 communication and model wiring.
  const auto opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  ProcessGroup one(0, 1, device_);
  QuantArgs quant;
  quant.quant_method("fp8").weight_block_size({128, 128});
  DenseMLP dense(
      4096, 12288, true, false, "silu", false, quant, &one, opts, "", 10.0);
  RoutedMoeSharedExpert shared(4096, 2048, "silu", quant, &one, opts, 10.0);
  auto make_fp8 = [](int64_t intermediate) {
    Weights weights;
    for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
      const int64_t rows = proj == "down_proj" ? 4096 : intermediate;
      const int64_t cols = proj == "down_proj" ? intermediate : 4096;
      weights[proj + ".weight"] =
          (torch::randn({rows, cols}, torch::kFloat32) * 5.0)
              .to(torch::kFloat8_e4m3fn);
      weights[proj + ".weight_scale_inv"] =
          torch::full({rows / 128, cols / 128}, 0.001, torch::kFloat32);
    }
    return weights;
  };
  dense->load_state_dict(StateDict(make_fp8(12288)));
  shared->load_state_dict(StateDict(make_fp8(2048)));
  MHCPre pre(4, 4096, 20, 1e-6, 1e-5, opts);
  pre->load_state_dict(
      StateDict({{"hc_fn", torch::randn({24, 16384}, torch::kBFloat16) * 0.01},
                 {"hc_base", torch::randn({24}, torch::kFloat32) * 0.05},
                 {"hc_scale", torch::randn({3}, torch::kFloat32) * 0.05}}));
  RMSNorm norm(4096, 1e-5, opts);
  norm->load_state_dict(
      StateDict({{"weight", torch::ones({4096}, torch::kBFloat16)}}));
  auto input = (torch::randn({129, 4096}, torch::kBFloat16) * 0.3).to(device_);
  auto run = [&](const torch::Tensor& x) {
    auto residual = kernel::musa::mhc_expand(x, 4);
    auto first = pre->forward(residual);
    auto normalized = x.size(0) == 0 ? first.output
                                     : std::get<0>(norm->forward(first.output));
    auto dense_out = x.size(0) == 0 ? torch::empty_like(normalized)
                                    : dense->forward(normalized).clone();
    auto [second, next_residual, post, comb] = pre->post_pre_norm(
        dense_out, residual, first.post, first.comb, norm->weight());
    auto shared_out = shared->forward(second).clone();
    auto output = kernel::musa::mhc_contract_mean(
        kernel::musa::mhc_post(shared_out, next_residual, post, comb));
    return std::vector<torch::Tensor>{dense_out, shared_out, output};
  };
  auto expected = run(input);
  for (int64_t rank = 0; rank < 8; ++rank) {
    const int64_t begin = rank * 16 + std::min<int64_t>(rank, 1);
    const int64_t count = 16 + (rank == 0 ? 1 : 0);
    auto actual = run(input.narrow(0, begin, count));
    for (int64_t stage = 0; stage < 3; ++stage) {
      auto a = actual[stage].cpu().to(torch::kFloat32);
      auto b =
          expected[stage].narrow(0, begin, count).cpu().to(torch::kFloat32);
      const float maximum = (a - b).abs().max().item<float>();
      const float rms =
          ((a - b).square().mean() / b.square().mean()).sqrt().item<float>();
      EXPECT_TRUE(torch::allclose(a, b, 0.04, 0.004))
          << "stage=" << stage << " max=" << maximum;
      EXPECT_LT(rms, 0.02);
      LOG(INFO) << "CP3 dimensions rank=" << rank << " stage=" << stage
                << " max_abs=" << maximum << " relative_rms=" << rms;
    }
  }
  for (const auto& output : run(input.narrow(0, 0, 0))) {
    EXPECT_EQ(output.sizes(), torch::IntArrayRef({0, 4096}));
  }
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
}

TEST(GlmLocalCpDeathTest, RejectsInvalidEpAndMoeTpContracts) {
  const auto opts =
      torch::TensorOptions().device(torch::kCPU).dtype(torch::kBFloat16);
  ProcessGroup one(0, 1, torch::kCPU);
  ProcessGroup eight(0, 8, torch::kCPU);
  ParallelArgs cp(0, 8, 1, 8, &eight, 1);
  cp.tp_group_ = &one;
  cp.cp_group_ = &eight;
  cp.moe_tp_group_ = &eight;
  ModelArgs args;
  args.model_type("glm5_next")
      .hidden_size(128)
      .moe_intermediate_size(128)
      .n_routed_experts(8)
      .num_experts_per_tok(2);
  EXPECT_DEATH(
      {
        setenv("XLLM_GLM5_PREFILL_CP", "1", 1);
        RoutedMoe layer(args, QuantArgs(), cp, opts);
      },
      "moe_tp must be 1");
  cp.moe_tp_group_ = &one;
  cp.ep_size(8);
  cp.moe_ep_group_ = nullptr;
  EXPECT_DEATH(
      {
        setenv("XLLM_GLM5_PREFILL_CP", "1", 1);
        RoutedMoe layer(args, QuantArgs(), cp, opts);
      },
      "requires moe_ep_group");
}

// Mixed-model CP3 integration: all local elementwise/FFN operations are
// exercised between both CP attention layouts, including an empty shard.
class GlmLocalCpGroup final : public ProcessGroup {
 public:
  explicit GlmLocalCpGroup(ProcessGroup& group)
      : ProcessGroup(group.rank(), group.world_size(), group.device()),
        group_(group) {}
  torch::Tensor allgather_base_sync(const torch::Tensor& x) override {
    ++gathers;
    return group_.allgather_base_sync(x);
  }
  c10::intrusive_ptr<c10d::Work> allgather_base_async(
      const torch::Tensor& x,
      torch::Tensor& y) override {
    ++gathers;
    return group_.allgather_base_async(x, y);
  }
  void reduce_scatter(const torch::Tensor& x, torch::Tensor& y) override {
    ++scatters;
    group_.reduce_scatter(x, y);
  }
  void all_to_all_single(
      torch::Tensor output,
      torch::Tensor input,
      std::vector<int64_t> receive = {},
      std::vector<int64_t> send = {},
      bool async = false,
      c10::intrusive_ptr<c10d::Work>* work = nullptr) override {
    ++exchanges;
    group_.all_to_all_single(output, input, receive, send, async, work);
  }
  void allreduce(torch::Tensor& x) override {
    ++reductions;
    group_.allreduce(x);
  }
  c10::intrusive_ptr<c10d::Work> allreduce_async(torch::Tensor& x) override {
    ++reductions;
    return group_.allreduce_async(x);
  }
  int64_t gathers = 0, scatters = 0, exchanges = 0, reductions = 0;

 private:
  ProcessGroup& group_;
};

TEST(GlmEpTest, AllToAllDispatchCombineWorker) {
  const char* rank_text = std::getenv("XLLM_GLM_EP_RANK");
  const char* port_text = std::getenv("XLLM_GLM_EP_PORT");
  if (rank_text == nullptr || port_text == nullptr) {
    GTEST_SKIP() << "Requires eight-process EP launcher";
  }
  at::detail::getMUSAHooks().initMUSA();
  torch::NoGradGuard no_grad;
  const int32_t rank = std::stoi(rank_text);
  constexpr int32_t kWorld = 8;
  const torch::Device device(torch::kPrivateUse1, rank);
  c10::musa::MUSAGuard device_guard(device);
  const auto stream = c10::musa::getStreamFromPool(false, rank);
  c10::StreamGuard stream_guard(stream.unwrap());
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device, reinterpret_cast<void*>(stream.stream()));
  auto group = create_process_group(rank,
                                    rank,
                                    {0, 1, 2, 3, 4, 5, 6, 7},
                                    kWorld,
                                    kWorld,
                                    std::stoi(port_text),
                                    "127.0.0.1",
                                    "glm_ep_dispatch_test",
                                    device);
  ProcessGroup one(0, 1, device);
  ParallelArgs distributed(rank, kWorld, 1, kWorld, group.get(), kWorld);
  distributed.tp_group_ = &one;
  distributed.cp_group_ = group.get();
  distributed.moe_tp_group_ = &one;
  distributed.moe_ep_group_ = group.get();
  ParallelArgs serial(0, 1, &one);
  serial.tp_group_ = &one;
  serial.moe_tp_group_ = &one;

  ModelArgs args;
  args.model_type("glm5_next")
      .hidden_size(128)
      .moe_intermediate_size(128)
      .n_routed_experts(8)
      .num_experts_per_tok(2)
      .n_activated_experts(2)
      .n_shared_experts(0)
      .swiglu_limit(10.0f)
      .hidden_act("silu");
  const auto options =
      torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  Weights weights;
  torch::manual_seed(1401);
  for (int32_t expert = 0; expert < 8; ++expert) {
    const std::string prefix = "experts." + std::to_string(expert) + ".";
    weights[prefix + "gate_proj.weight"] =
        (torch::randn({128, 128}, torch::kFloat32) * 0.02).to(torch::kBFloat16);
    weights[prefix + "up_proj.weight"] =
        (torch::randn({128, 128}, torch::kFloat32) * 0.02).to(torch::kBFloat16);
    weights[prefix + "down_proj.weight"] =
        (torch::randn({128, 128}, torch::kFloat32) * 0.02).to(torch::kBFloat16);
  }
  setenv("XLLM_GLM5_PREFILL_CP", "1", 1);
  setenv("XLLM_GLM5_PREFILL_EP", "1", 1);
  RoutedMoe distributed_moe(args, QuantArgs(), distributed, options);
  setenv("XLLM_GLM5_PREFILL_CP", "0", 1);
  setenv("XLLM_GLM5_PREFILL_EP", "0", 1);
  RoutedMoe serial_moe(args, QuantArgs(), serial, options);
  distributed_moe->load_state_dict(StateDict(weights));
  serial_moe->load_state_dict(StateDict(weights));
  distributed_moe->verify_loaded_weights();
  serial_moe->verify_loaded_weights();

  for (const int64_t tokens :
       {int64_t{0}, int64_t{1}, int64_t{7}, int64_t{33}}) {
    const int64_t local_tokens = rank == 7 ? 0 : tokens + rank % 3;
    auto input = torch::randn({local_tokens, 128}, options) * 0.1;
    auto ids = torch::arange(local_tokens * 2, options.dtype(torch::kInt32))
                   .remainder(8)
                   .view({local_tokens, 2});
    auto weights_for_route =
        torch::full({local_tokens, 2}, 0.5, options.dtype(torch::kFloat32));
    ModelInputParams params;
    params.meta.batch_forward_type = BatchForwardType::PREFILL;
    RoutedMoeTokenShard token_shard;
    token_shard.cp_rank = rank;
    token_shard.cp_size = kWorld;
    token_shard.global_rows =
        torch::arange(local_tokens, options.dtype(torch::kInt64));
    token_shard.request_rows = torch::zeros_like(token_shard.global_rows);
    token_shard.positions = token_shard.global_rows.clone();
    auto expected = serial_moe->forward_with_selected_experts(
        input, weights_for_route, ids, params);
    auto actual = distributed_moe->forward_with_selected_experts(
        input, weights_for_route, ids, params, false, {}, &token_shard);
    ASSERT_EQ(actual.sizes(), expected.sizes());
    EXPECT_TRUE(torch::allclose(actual.cpu().to(torch::kFloat32),
                                expected.cpu().to(torch::kFloat32),
                                0.002,
                                0.002))
        << "rank=" << rank << " tokens=" << local_tokens;
  }
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
}

TEST(GlmEpTest, Fp8AllToAllMatchesDenseExpertsWorker) {
  const char* rank_text = std::getenv("XLLM_GLM_EP_RANK");
  const char* port_text = std::getenv("XLLM_GLM_EP_PORT");
  if (rank_text == nullptr || port_text == nullptr) {
    GTEST_SKIP() << "Requires eight-process EP launcher";
  }
  at::detail::getMUSAHooks().initMUSA();
  torch::NoGradGuard no_grad;
  const int32_t rank = std::stoi(rank_text);
  constexpr int32_t kWorld = 8;
  const torch::Device device(torch::kPrivateUse1, rank);
  c10::musa::MUSAGuard device_guard(device);
  const auto stream = c10::musa::getStreamFromPool(false, rank);
  c10::StreamGuard stream_guard(stream.unwrap());
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device, reinterpret_cast<void*>(stream.stream()));
  auto group = create_process_group(rank,
                                    rank,
                                    {0, 1, 2, 3, 4, 5, 6, 7},
                                    kWorld,
                                    kWorld,
                                    std::stoi(port_text) + 1,
                                    "127.0.0.1",
                                    "glm_ep_fp8_dispatch_test",
                                    device);
  ProcessGroup one(0, 1, device);
  ParallelArgs distributed(rank, kWorld, 1, kWorld, group.get(), kWorld);
  distributed.tp_group_ = &one;
  distributed.cp_group_ = group.get();
  distributed.moe_tp_group_ = &one;
  distributed.moe_ep_group_ = group.get();
  ParallelArgs serial(0, 1, &one);
  serial.tp_group_ = &one;
  serial.moe_tp_group_ = &one;

  ModelArgs args;
  args.model_type("glm5_next")
      .hidden_size(128)
      .moe_intermediate_size(128)
      .n_routed_experts(288)
      .num_experts_per_tok(8)
      .n_activated_experts(8)
      .n_shared_experts(0)
      .swiglu_limit(10.0f)
      .hidden_act("silu");
  const auto options =
      torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  Weights weights;
  Weights dense_weights;
  // Constant power-of-two weights make FP8 dequantization exact. Each
  // expert has a distinct scale; a missing or misrouted contribution is
  // observable without tolerances hiding a small random activation.
  for (int32_t expert = 0; expert < 288; ++expert) {
    const std::string prefix = "experts." + std::to_string(expert) + ".";
    const float scale = (1 + expert % 3) / 64.0f;
    for (const std::string& projection :
         {"gate_proj", "up_proj", "down_proj"}) {
      weights[prefix + projection + ".weight"] =
          torch::ones({128, 128}, torch::kFloat32).to(torch::kFloat8_e4m3fn);
      weights[prefix + projection + ".weight_scale_inv"] =
          torch::full({1, 1}, scale, torch::kFloat32);
      dense_weights[prefix + projection + ".weight"] =
          torch::full({128, 128}, scale, torch::kBFloat16);
    }
  }
  setenv("XLLM_GLM5_PREFILL_CP", "1", 1);
  setenv("XLLM_GLM5_PREFILL_EP", "1", 1);
  QuantArgs quant;
  quant.quant_method("fp8").weight_block_size({128, 128});
  RoutedMoe distributed_moe(args, quant, distributed, options);
  setenv("XLLM_GLM5_PREFILL_CP", "0", 1);
  setenv("XLLM_GLM5_PREFILL_EP", "0", 1);
  RoutedMoe serial_moe(args, QuantArgs(), serial, options);
  distributed_moe->load_state_dict(StateDict(weights));
  serial_moe->load_state_dict(StateDict(dense_weights));
  distributed_moe->verify_loaded_weights();
  serial_moe->verify_loaded_weights();

  for (const bool decode : {false, true}) {
    for (const int64_t tokens : {int64_t{1}, int64_t{7}, int64_t{65}}) {
      const int64_t local_tokens = decode ? tokens : (rank == 7 ? 0 : tokens);
      auto input = torch::ones({local_tokens, 128}, options);
      for (const int64_t first_expert : {int64_t{0}, int64_t{280}}) {
        auto ids =
            (torch::arange(8, options.dtype(torch::kInt32)) + first_expert)
                .unsqueeze(0)
                .repeat({local_tokens, 1});
        auto weights_for_route = torch::full(
            {local_tokens, 8}, 0.125, options.dtype(torch::kFloat32));
        ModelInputParams params;
        params.meta.batch_forward_type =
            decode ? BatchForwardType::DECODE : BatchForwardType::PREFILL;
        RoutedMoeTokenShard token_shard;
        token_shard.cp_rank = rank;
        token_shard.cp_size = kWorld;
        token_shard.global_rows =
            torch::arange(local_tokens, options.dtype(torch::kInt64));
        token_shard.request_rows = torch::zeros_like(token_shard.global_rows);
        token_shard.positions = token_shard.global_rows.clone();
        auto expected = serial_moe
                            ->forward_with_selected_experts(
                                input, weights_for_route, ids, params)
                            .cpu()
                            .to(torch::kFloat32);
        auto actual =
            distributed_moe
                ->forward_with_selected_experts(input,
                                                weights_for_route,
                                                ids,
                                                params,
                                                false,
                                                {},
                                                decode ? nullptr : &token_shard)
                .cpu()
                .to(torch::kFloat32);
        ASSERT_EQ(actual.sizes(), expected.sizes());
        EXPECT_TRUE(torch::allclose(actual, expected, 0.02, 0.02))
            << "rank=" << rank << " tokens=" << local_tokens
            << " decode=" << decode << " first_expert=" << first_expert
            << " expected mean=" << expected.mean().item<float>()
            << " actual mean=" << actual.mean().item<float>();
      }
    }
  }
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
}

TEST(GlmLocalCpTest, MixedModelPrefillWorker) {
  const char* rank_text = std::getenv("XLLM_GLM_LOCAL_CP_RANK");
  const char* port_text = std::getenv("XLLM_GLM_LOCAL_CP_PORT");
  if (rank_text == nullptr || port_text == nullptr) {
    GTEST_SKIP() << "Requires run_local_cp_test.sh";
  }
  at::detail::getMUSAHooks().initMUSA();
  torch::NoGradGuard no_grad;
  torch::manual_seed(533);
  const int32_t rank = std::stoi(rank_text);
  const bool random_indexer =
      std::getenv("XLLM_GLM_LOCAL_CP_RANDOM_INDEXER") != nullptr;
  const torch::Device device(torch::kPrivateUse1, rank);
  c10::musa::MUSAGuard device_guard(device);
  const auto stream = c10::musa::getStreamFromPool(false, rank);
  c10::StreamGuard stream_guard(stream.unwrap());
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device, reinterpret_cast<void*>(stream.stream()));
  auto group = create_process_group(rank,
                                    rank,
                                    {0, 1, 2, 3, 4, 5, 6, 7},
                                    8,
                                    8,
                                    std::stoi(port_text),
                                    "127.0.0.1",
                                    "glm_local_cp_test",
                                    device);
  GlmLocalCpGroup counted(*group);
  ProcessGroup one(0, 1, device);
  ParallelArgs cp(rank, 8, 1, 8, group.get(), 1);
  cp.tp_group_ = &one;
  cp.cp_group_ = &counted;
  cp.moe_tp_group_ = &one;
  cp.moe_ep_group_ = &one;
  cp.kv_split_size(1);
  ParallelArgs serial(0, 1, &one);
  serial.tp_group_ = &one;
  serial.moe_tp_group_ = &one;
  auto opts = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto args = model_args(64, 128, 128);
  args.model_type("glm5_next")
      .vocab_size(32)
      .n_layers(4)
      .enable_mla(true)
      .layer_types({"linear_attention",
                    "deepseek_sparse_attention",
                    "deepseek_sparse_attention",
                    "linear_attention"})
      .mlp_layer_types({"dense", "dense", "dense", "sparse"})
      .indexer_types({"full", "full", "shared", "full"})
      .index_topk(2048)
      .linear_num_key_heads(64)
      .linear_num_value_heads(64)
      .linear_key_head_dim(128)
      .linear_value_head_dim(128)
      .linear_conv_kernel_dim(4)
      .intermediate_size(256)
      .moe_intermediate_size(128)
      .n_routed_experts(8)
      .num_experts_per_tok(2)
      .n_shared_experts(1)
      .routed_scaling_factor(2.5f)
      .norm_topk_prob(true)
      .n_group(1)
      .topk_group(1)
      .scoring_func("sigmoid")
      .topk_method("noaux_tc")
      .swiglu_limit(10.0f)
      .hidden_act("silu")
      .hc_mult(4)
      .hc_sinkhorn_iters(20)
      .hc_eps(1e-6f);
  QuantArgs quant;
  quant.quant_method("fp8").weight_block_size({128, 128});
  Weights weights;
  auto add = [&](const std::string& name, std::vector<int64_t> shape) {
    weights[name] =
        (torch::randn(shape, torch::kFloat32) * 0.02).to(torch::kBFloat16);
  };
  auto add_fp8 = [&](const std::string& name, int64_t rows, int64_t cols) {
    auto value = torch::randn({rows, cols}, torch::kFloat32) * 0.02;
    auto scale = torch::full({rows / 128, cols / 128}, 0.01, torch::kFloat32);
    weights[name + ".weight"] = (value / 0.01).to(torch::kFloat8_e4m3fn);
    weights[name + ".weight_scale_inv"] = scale;
  };
  add("embed_tokens.weight", {32, 128});
  weights["norm.weight"] = torch::ones({128}, torch::kBFloat16);
  for (int32_t i = 0; i < 4; ++i) {
    const std::string prefix = "layers." + std::to_string(i) + ".";
    const std::string attn = prefix + "self_attn.";
    if (i == 0 || i == 3) {
      for (const std::string name : {"q", "k", "v"}) {
        add(attn + name + "_proj.weight", {8192, 128});
        add(attn + name + "_conv1d.weight", {8192, 1, 4});
      }
      add(attn + "b_proj.weight", {64, 128});
      for (const std::string name : {"f", "g"}) {
        add(attn + name + "_a_proj.weight", {128, 128});
        add(attn + name + "_b_proj.weight", {8192, 128});
      }
      add(attn + "o_proj.weight", {128, 8192});
      weights[attn + "o_norm.weight"] = torch::ones({128}, torch::kBFloat16);
      weights[attn + "A_log"] = torch::zeros({1, 1, 64, 1}, torch::kFloat32);
      weights[attn + "dt_bias"] = torch::zeros({8192}, torch::kFloat32);
    } else {
      for (const auto& [key, value] : make_weights(args)) {
        if (i != 2 || key.rfind("indexer.", 0) != 0) {
          // Isolate the local-token plumbing from discontinuous quantized
          // DSA top-k changes after upstream BF16 reductions. CP2 separately
          // tests random scoring against its partitioned projection oracle.
          weights[attn + key] =
              !random_indexer && key == "indexer.weights_proj.weight"
                  ? torch::zeros_like(value)
                  : value;
        }
      }
    }
    for (const std::string norm :
         {"input_layernorm", "post_attention_layernorm"}) {
      weights[prefix + norm + ".weight"] = torch::ones({128}, torch::kBFloat16);
    }
    for (const std::string mhc : {"attn_hc_pre.", "ffn_hc_pre."}) {
      add(prefix + mhc + "hc_fn", {24, 512});
      weights[prefix + mhc + "hc_base"] = torch::randn({24}) * 0.05;
      weights[prefix + mhc + "hc_scale"] = torch::randn({3}) * 0.05;
    }
    if (i < 3) {
      add_fp8(prefix + "mlp.gate_proj", 256, 128);
      add_fp8(prefix + "mlp.up_proj", 256, 128);
      add_fp8(prefix + "mlp.down_proj", 128, 256);
    } else {
      add(prefix + "mlp.gate.weight", {8, 128});
      weights[prefix + "mlp.gate.e_score_correction_bias"] =
          torch::randn({8}) * 0.01;
      for (int32_t expert = -1; expert < 8; ++expert) {
        const std::string name =
            prefix + "mlp." +
            (expert < 0 ? "shared_experts"
                        : "experts." + std::to_string(expert));
        for (const std::string proj : {"gate_proj", "up_proj", "down_proj"}) {
          add_fp8(name + "." + proj, 128, 128);
        }
      }
    }
  }
  using ::xllm::musa::model::Glm5NextModel;
  Glm5NextModel local(ModelContext(cp, args, quant, opts));
  // Environment switches only select construction; both model instances then
  // execute their own stored contracts on the same device and stream.
  ASSERT_EQ(setenv("XLLM_GLM5_PREFILL_CP", "0", 1), 0);
  Glm5NextModel full(ModelContext(serial, args, quant, opts));
  ASSERT_EQ(setenv("XLLM_GLM5_PREFILL_CP", "1", 1), 0);
  for (auto& model : std::vector<Glm5NextModel>{local, full}) {
    model->load_state_dict(StateDict(weights));
    model->verify_loaded_weights();
  }
  const int64_t vocab_size = args.vocab_size();
  LmHead lm_head(ModelContext(cp, args, QuantArgs(), opts));
  lm_head->load_state_dict(StateDict(
      {{"weight",
        (torch::randn({vocab_size, args.hidden_size()}, torch::kFloat32) * 0.02)
            .to(torch::kBFloat16)}}));
  // Full Dense/Shared weights must be present on each CP rank.
  auto local_params = local->named_parameters();
  EXPECT_EQ(local_params["layers.0.mlp.gate_up_proj.weight"].size(0), 512);
  EXPECT_EQ(
      local_params["layers.3.mlp.shared_experts.gate_up_proj.weight"].size(0),
      256);
  auto make_caches = [&](bool partitioned) {
    std::vector<KVCache> caches;
    for (int32_t i = 0; i < 4; ++i) {
      if (i == 0 || i == 3) {
        const int64_t heads = partitioned ? 8 : 64;
        caches.emplace_back(LinearAttentionKVCacheTensors{
            torch::zeros({3, 3 * heads * 128, 3}, opts),
            torch::zeros({3, heads, 128, 128}, opts.dtype(torch::kFloat32))});
      } else if (i == 1) {
        caches.emplace_back(
            Glm5NextSparseAttentionImpl::create_cache(32, 3, opts));
      } else {
        // The engine allocates neither an Indexer pool nor a tail for a shared
        // layer.
        IndexedKVCacheTensors tensors;
        tensors.kv_cache_tensors.key_cache =
            torch::zeros({32, 256, 1, 512}, opts);
        caches.emplace_back(tensors);
      }
    }
    return caches;
  };
  for (const int64_t total : {1, 7, 128, 129, 2048, 4092}) {
    auto local_caches = make_caches(true);
    auto full_caches = make_caches(false);
    const int64_t batch = total == 1 ? 1 : 2;
    std::vector<int64_t> starts(batch, 0);
    for (int32_t phase = 0; phase < 2; ++phase) {
      const std::vector<int64_t> sizes =
          phase == 0
              ? (batch == 1
                     ? std::vector<int64_t>{total}
                     : std::vector<int64_t>{total / 3, total - total / 3})
              : (batch == 1 ? std::vector<int64_t>{3}
                            : std::vector<int64_t>{3, 5});
      std::vector<int32_t> cu{0}, ids;
      std::vector<int64_t> positions, slots, requests;
      for (int64_t request = 0; request < batch; ++request) {
        for (int64_t j = 0; j < sizes[request]; ++j) {
          positions.push_back(starts[request] + j);
          slots.push_back(request * 16 * 256 + starts[request] + j);
          requests.push_back(request);
        }
        starts[request] += sizes[request];
        cu.push_back(positions.size());
        ids.push_back(request + 1);
      }
      auto pos = torch::tensor(positions, torch::kInt64).to(device);
      auto tokens =
          torch::arange(pos.numel(), torch::kInt64).remainder(32).to(device);
      ModelInputParams params;
      params.meta.batch_forward_type = phase == 0
                                           ? BatchForwardType::PREFILL
                                           : BatchForwardType::CHUNKED_PREFILL;
      params.embedding.linear_state_ids = ids;
      params.attn_metadata = std::make_shared<AttentionMetadata>();
      auto& meta = *params.attn_metadata;
      meta.is_prefill = phase == 0;
      meta.is_chunked_prefill = phase == 1;
      meta.q_cu_seq_lens = torch::tensor(cu, torch::kInt32).to(device);
      meta.block_table =
          torch::arange(batch * 16, torch::kInt32).view({batch, 16}).to(device);
      meta.slot_mapping = torch::tensor(slots, torch::kInt64).to(device);
      meta.linear_state_indices = torch::tensor(ids, torch::kInt32).to(device);
      meta.has_initial_states =
          torch::full({batch}, phase == 1, opts.dtype(torch::kBool));
      meta.max_query_len = *std::max_element(sizes.begin(), sizes.end());
      meta.max_seq_len = *std::max_element(starts.begin(), starts.end());
      // Alternate raw token IDs and supplied embeddings (VL entry contract).
      if (phase == 1) {
        params.embedding.input_embedding = weights.at("embed_tokens.weight")
                                               .index_select(0, tokens.cpu())
                                               .to(device);
      }
      const int64_t begin =
          rank * (pos.numel() / 8) + std::min<int64_t>(rank, pos.numel() % 8);
      const int64_t count = pos.numel() / 8 + (rank < pos.numel() % 8 ? 1 : 0);
      auto expected =
          full->forward(tokens, pos, full_caches, params).hidden_states.clone();
      const int64_t previous_scatters = counted.scatters;
      auto output =
          local->forward(tokens, pos, local_caches, params).hidden_states;
      EXPECT_EQ(output.sizes(), torch::IntArrayRef({count, 128}));
      EXPECT_EQ(counted.scatters - previous_scatters, 2);
      EXPECT_EQ(counted.reductions, 0);
      EXPECT_FALSE(
          meta.glm5_prefill_cp_enabled);  // caller metadata is not mutated
      auto shard_meta = meta;
      shard_meta.glm5_prefill_cp_enabled = true;
      shard_meta.glm5_prefill_cp_rank = rank;
      shard_meta.glm5_prefill_cp_size = 8;
      shard_meta.glm5_prefill_local_row_begin = begin;
      shard_meta.glm5_prefill_local_row_end = begin + count;
      auto identity =
          make_routed_moe_token_shard(shard_meta, pos.narrow(0, begin, count));
      EXPECT_TRUE(torch::equal(identity.global_rows.cpu(),
                               torch::arange(begin, begin + count)));
      EXPECT_TRUE(torch::equal(
          identity.request_rows.cpu().to(torch::kInt64),
          torch::tensor(requests, torch::kInt64).narrow(0, begin, count)));
      EXPECT_TRUE(torch::equal(identity.positions.cpu(),
                               pos.narrow(0, begin, count).cpu()));
      auto restored = local->restore_prefill_cp_hidden(output);
      ASSERT_EQ(restored.sizes(), expected.sizes());
      if (count > 0) {
        const float restore_error =
            (restored.narrow(0, begin, count).cpu().to(torch::kFloat32) -
             expected.narrow(0, begin, count).cpu().to(torch::kFloat32))
                .abs()
                .max()
                .item<float>();
        EXPECT_LE(restore_error, 0.06f) << "S=" << total << " phase=" << phase;
      }
      auto selected =
          torch::tensor(
              std::vector<int64_t>{0, std::max<int64_t>(0, pos.numel() - 1)},
              torch::TensorOptions().dtype(torch::kInt64))
              .to(device);
      auto actual_logits = lm_head->forward(restored.index_select(0, selected));
      auto expected_logits =
          lm_head->forward(expected.index_select(0, selected));
      EXPECT_TRUE(torch::allclose(actual_logits.cpu().to(torch::kFloat32),
                                  expected_logits.cpu().to(torch::kFloat32),
                                  0.05,
                                  0.04))
          << "S=" << total << " phase=" << phase;
      ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
      if (count > 0) {
        auto a = output.cpu().to(torch::kFloat32);
        auto b = expected.narrow(0, begin, count).cpu().to(torch::kFloat32);
        const float maximum = (a - b).abs().max().item<float>();
        const float rms =
            ((a - b).square().mean() / b.square().mean()).sqrt().item<float>();
        EXPECT_TRUE(torch::allclose(a, b, 0.05, 0.04))
            << "S=" << total << " phase=" << phase << " max=" << maximum;
        EXPECT_LT(rms, 0.02);
        LOG(INFO) << "CP3 rank=" << rank << " S=" << total << " phase=" << phase
                  << " rows=" << count << " max_abs=" << maximum
                  << " relative_rms=" << rms;
      }
    }
  }
  EXPECT_GT(counted.gathers, 0);
  EXPECT_GT(counted.exchanges, 0);
}

TEST(GlmLocalCpTest, FinalNormLmHeadRestoreWorker) {
  const char* rank_text = std::getenv("XLLM_GLM_LOCAL_CP_RANK");
  const char* port_text = std::getenv("XLLM_GLM_LOCAL_CP_PORT");
  if (rank_text == nullptr || port_text == nullptr) {
    GTEST_SKIP() << "Requires run_local_cp_test.sh";
  }
  at::detail::getMUSAHooks().initMUSA();
  torch::NoGradGuard no_grad;
  const int32_t rank = std::stoi(rank_text);
  constexpr int32_t kWorld = 8;
  const torch::Device device(torch::kPrivateUse1, rank);
  c10::musa::MUSAGuard device_guard(device);
  const auto stream = c10::musa::getStreamFromPool(false, rank);
  c10::StreamGuard stream_guard(stream.unwrap());
  kernel::musa::TvmffiStreamOverrideGuard ffi_stream(
      device, reinterpret_cast<void*>(stream.stream()));
  auto group = create_process_group(rank,
                                    rank,
                                    {0, 1, 2, 3, 4, 5, 6, 7},
                                    kWorld,
                                    kWorld,
                                    std::stoi(port_text) + 1,
                                    "127.0.0.1",
                                    "glm_lm_head_cp_test",
                                    device);
  ProcessGroup one(0, 1, device);
  ParallelArgs cp(rank, kWorld, 1, kWorld, group.get(), 1);
  cp.tp_group_ = &one;
  cp.cp_group_ = group.get();
  cp.moe_tp_group_ = &one;
  cp.moe_ep_group_ = &one;
  ParallelArgs serial(0, 1, &one);
  serial.tp_group_ = &one;
  serial.moe_tp_group_ = &one;

  ModelArgs args;
  args.model_type("glm5_next")
      .hidden_size(32)
      .vocab_size(17)
      .n_layers(0)
      .hc_mult(4)
      .rms_norm_eps(1e-5);
  const auto opts =
      torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  ASSERT_EQ(setenv("XLLM_GLM5_PREFILL_CP", "1", 1), 0);
  ::xllm::musa::model::Glm5NextForCausalLM local(
      ModelContext(cp, args, QuantArgs(), opts));
  ASSERT_EQ(setenv("XLLM_GLM5_PREFILL_CP", "0", 1), 0);
  ::xllm::musa::model::Glm5NextForCausalLM full(
      ModelContext(serial, args, QuantArgs(), opts));
  ASSERT_EQ(setenv("XLLM_GLM5_PREFILL_CP", "1", 1), 0);
  for (auto& parameter : local->named_parameters()) {
    parameter.value().fill_(0.01);
  }
  for (auto& parameter : full->named_parameters()) {
    parameter.value().fill_(0.01);
  }

  for (const int64_t kTokens : {int64_t{1}, int64_t{7}, int64_t{129}}) {
    auto tokens = torch::arange(kTokens, torch::kInt64)
                      .remainder(args.vocab_size())
                      .to(device);
    auto positions = torch::arange(kTokens, torch::kInt64).to(device);
    auto make_params = [&]() {
      ModelInputParams params;
      params.meta.batch_forward_type = BatchForwardType::PREFILL;
      params.attn_metadata = std::make_shared<AttentionMetadata>();
      params.attn_metadata->is_prefill = true;
      params.attn_metadata->q_cu_seq_lens =
          torch::tensor(std::vector<int32_t>{0, static_cast<int32_t>(kTokens)},
                        torch::kInt32)
              .to(device);
      params.attn_metadata->block_table =
          torch::zeros({1, 1}, torch::kInt32).to(device);
      params.attn_metadata->slot_mapping =
          torch::arange(kTokens, torch::kInt64).to(device);
      params.attn_metadata->max_query_len = kTokens;
      params.attn_metadata->max_seq_len = kTokens;
      return params;
    };
    std::vector<KVCache> no_cache;
    auto expected =
        full->forward(tokens, positions, no_cache, make_params()).hidden_states;
    auto actual = local->forward(tokens, positions, no_cache, make_params())
                      .hidden_states;
    const int64_t count = kTokens / kWorld + (rank < kTokens % kWorld ? 1 : 0);
    EXPECT_EQ(actual.size(0), count);
    auto selected =
        torch::tensor(std::vector<int64_t>{0, kTokens / 2, kTokens - 1},
                      torch::TensorOptions().dtype(torch::kInt64))
            .to(device);
    auto actual_logits = local->logits(actual, selected);
    auto expected_logits = full->logits(expected, selected);
    EXPECT_TRUE(torch::allclose(actual_logits.cpu().to(torch::kFloat32),
                                expected_logits.cpu().to(torch::kFloat32),
                                0.002,
                                0.002));
    torch::Tensor actual_hidden;
    torch::Tensor expected_hidden;
    auto actual_logits_with_hidden =
        local->logits(actual, selected, actual_hidden);
    auto expected_logits_with_hidden =
        full->logits(expected, selected, expected_hidden);
    EXPECT_TRUE(
        torch::allclose(actual_logits_with_hidden.cpu().to(torch::kFloat32),
                        expected_logits_with_hidden.cpu().to(torch::kFloat32),
                        0.002,
                        0.002));
    EXPECT_TRUE(torch::allclose(actual_hidden.cpu().to(torch::kFloat32),
                                expected_hidden.cpu().to(torch::kFloat32),
                                0.002,
                                0.002));
    LOG(INFO) << "CP4 restore S=" << kTokens << " rank=" << rank
              << " local_rows=" << count;
  }
  ASSERT_EQ(musaDeviceSynchronize(), musaSuccess);
}

}  // namespace
}  // namespace xllm::layer
