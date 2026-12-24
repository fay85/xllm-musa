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
#include "kernels/mlu/bangc/include/qwen_qsa_pool_attention.h"

#include <framework/core/MLUStream.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "kernels/mlu/bangc/include/qwen_qsa_pool_score.h"
#include "kernels/mlu/bangc/include/qwen_qsa_projection.h"
#include "platform/platform.h"

namespace xllm::kernel::mlu::bangc {
namespace {
using torch::indexing::Slice;

struct Inputs {
  torch::Tensor query;
  torch::Tensor key;
  torch::Tensor value;
  torch::Tensor ids;
  torch::Tensor visible;
  torch::Tensor table;
  int64_t span;
};

torch::Tensor forward(const Inputs& input) {
  return qwen_qsa_pool_attention(input.query,
                                 input.key,
                                 input.value,
                                 input.ids.defined()
                                     ? std::optional<torch::Tensor>(input.ids)
                                     : std::nullopt,
                                 input.visible,
                                 input.table,
                                 input.span,
                                 /*block_size=*/16,
                                 /*token_budget=*/2048,
                                 /*pool_size=*/4);
}

// Integer expansion is an independent CPU oracle, with input order and
// duplicate IDs retained. Production does not materialize these slots.
torch::Tensor slots_of(const Inputs& input) {
  auto visible = input.visible.cpu().contiguous();
  auto table = input.table.cpu().contiguous();
  auto ids =
      input.ids.defined() ? input.ids.cpu().contiguous() : torch::Tensor();
  auto slots = torch::full({visible.numel(), 2051}, -1, torch::kInt64);
  for (int64_t row = 0; row < visible.numel(); ++row) {
    const int64_t length = std::max<int64_t>(0, visible[row].item<int32_t>());
    const int64_t complete = length / 4;
    const bool dense = complete <= 512;
    const int64_t pools = dense ? complete : (ids.defined() ? ids.size(1) : 0);
    int64_t written = 0;
    auto append = [&](int64_t token) {
      if (token < 0 || token >= length || token / 16 >= table.size(1)) {
        return;
      }
      const int32_t page = table[row / input.span][token / 16].item<int32_t>();
      if (page >= 0) {
        slots[row][written++] = static_cast<int64_t>(page) * 16 + token % 16;
      }
    };
    for (int64_t column = 0; column < pools; ++column) {
      const int64_t id = dense ? column : ids[row][column].item<int32_t>();
      if (id < 0 || id > (dense ? complete - 1 : (length - 1) / 4)) {
        continue;
      }
      for (int64_t member = 0; member < 4; ++member) {
        append(id * 4 + member);
      }
    }
    for (int64_t token = complete * 4; token < length; ++token) {
      append(token);
    }
  }
  return slots;
}

torch::Tensor reference(const Inputs& input, bool fp64) {
  const auto slots = slots_of(input);
  const int64_t rows = input.query.size(0);
  if (rows == 0) {
    return torch::empty_like(input.query).cpu();
  }
  const torch::Device device =
      fp64 ? torch::Device(torch::kCPU) : input.query.device();
  auto physical = slots.clamp_min(0).to(device);
  auto key = input.key.to(device)
                 .contiguous()
                 .index({torch::floor_divide(physical, 16),
                         Slice(),
                         physical.remainder(16)})
                 .transpose(1, 2);
  auto value = input.value.to(device)
                   .contiguous()
                   .index({torch::floor_divide(physical, 16),
                           Slice(),
                           physical.remainder(16)})
                   .transpose(1, 2);
  auto valid = (slots >= 0).to(device).unsqueeze(1).unsqueeze(-1);
  key = torch::where(valid, key, 0);
  value = torch::where(valid, value, 0);
  auto query = input.query.to(device).contiguous();
  if (fp64) {
    query = query.to(torch::kFloat64);
    key = key.to(torch::kFloat64);
    value = value.to(torch::kFloat64);
  }
  auto scores = torch::matmul(query.reshape({rows,
                                             input.key.size(1),
                                             query.size(1) / input.key.size(1),
                                             query.size(2)}),
                              key.transpose(2, 3)) /
                std::sqrt(static_cast<double>(query.size(2)));
  scores = scores.to(fp64 ? torch::kFloat64 : torch::kFloat32);
  scores.masked_fill_((slots < 0).to(device).unsqueeze(1).unsqueeze(1),
                      -INFINITY);
  auto active = ((input.visible.cpu() > 0) & (slots >= 0).any(1))
                    .to(device)
                    .reshape({rows, 1, 1, 1});
  scores = torch::where(active, scores, 0);
  auto probability = torch::softmax(scores, -1).to(query.scalar_type());
  auto output = torch::matmul(probability, value).reshape_as(query);
  return torch::where(active.reshape({rows, 1, 1}), output, 0);
}

struct ErrorMetrics {
  double diff1;
  double diff2;
  int64_t above;
  int64_t below;
};

ErrorMetrics metrics(const torch::Tensor& golden, const torch::Tensor& value) {
  auto actual = value.cpu().to(torch::kFloat64);
  auto delta = actual - golden;
  auto denominator = torch::where(golden == 0, 1e-9, golden).abs();
  return {
      (delta.abs().sum() / denominator.sum()).item<double>(),
      (delta.square().sum() / denominator.square().sum()).sqrt().item<double>(),
      (actual > golden).sum().item<int64_t>(),
      (actual < golden).sum().item<int64_t>()};
}

void expect_output(const Inputs& input, const torch::Tensor& actual) {
  ASSERT_TRUE(torch::isfinite(actual).all().item<bool>());
  EXPECT_TRUE(actual.is_contiguous());
  EXPECT_EQ(actual.scalar_type(), torch::kBFloat16);
  EXPECT_EQ(actual.sizes(), input.query.sizes());
  if (actual.numel() == 0) {
    return;
  }
  const auto golden = reference(input, /*fp64=*/true);
  const ErrorMetrics base = metrics(golden, reference(input, /*fp64=*/false));
  const ErrorMetrics result = metrics(golden, actual);
  const double alpha = actual.numel() > 100 ? 10.0 : 100000.0;
  EXPECT_LE(result.diff1, std::max(base.diff1, 1e-4) * alpha);
  EXPECT_LE(result.diff2, std::max(base.diff2, 1e-4) * alpha);
  const int64_t changed = result.above + result.below;
  const bool base_one_sided = (base.above > 0 && base.below == 0) ||
                              (base.below > 0 && base.above == 0);
  EXPECT_TRUE(changed < 100 || (result.above > 0 && result.below > 0) ||
              base_one_sided);
  auto inactive = input.visible <= 0;
  EXPECT_EQ(actual.index({inactive}).count_nonzero().item<int64_t>(), 0);
}

Inputs make_inputs(int64_t batch,
                   int64_t span,
                   int64_t heads,
                   int64_t kv_heads,
                   int64_t dim,
                   int64_t length) {
  const torch::Device device(Platform::type_torch(), 0);
  const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16);
  const int64_t pages = std::max<int64_t>(1, (length + 15) / 16);
  auto query =
      (torch::randn({batch * span, heads, dim}, bf16) * 0.5).to(device);
  auto cache =
      (torch::randn({2, pages, kv_heads, 16, dim}, bf16) * 0.5).to(device);
  auto table = torch::arange(pages, torch::kInt32)
                   .flip({0})
                   .repeat({batch, 1})
                   .to(device);
  auto visible = torch::full({batch * span}, length, table.options());
  auto ids = torch::arange(512, torch::kInt32)
                 .flip({0})
                 .repeat({batch * span, 1})
                 .to(device);
  return {query, cache[0], cache[1], ids, visible, table, span};
}

TEST(QwenQsaPoolTest, RaggedMetadataPreservesRequestBoundariesAndPadding) {
  const torch::Device device(Platform::type_torch(), 0);
  const auto ints = torch::TensorOptions().device(device).dtype(torch::kInt32);
  const auto metadata =
      qsa_ragged_metadata(torch::tensor({0, 10, 22, 31}, ints),
                          torch::tensor({5}, ints),
                          torch::tensor({0, 1, 4, 6}, ints),
                          torch::tensor({0, 2, 2, 3}, ints),
                          /*capacity=*/6,
                          /*pool=*/4,
                          /*with_bounds=*/true);
  EXPECT_TRUE(torch::equal(metadata.visible,
                           torch::tensor({10, 10, 11, 12, 8, 0}, ints)));
  EXPECT_TRUE(
      torch::equal(metadata.score_offsets, torch::tensor({0, 4, 4, 6}, ints)));
  EXPECT_TRUE(torch::equal(metadata.commit_bounds,
                           torch::tensor({{2, 3}, {0, 0}, {1, 2}}, ints)));
}

TEST(QwenQsaPoolTest, DenseSparseAndTailsAcrossTensorParallelShapes) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261029);
  for (const int64_t tp : {1, 2, 4, 8}) {
    for (const int64_t length : {3, 2048, 2051, 2052, 4099}) {
      SCOPED_TRACE(::testing::Message() << "tp=" << tp << " length=" << length);
      Inputs input =
          make_inputs(1, 1, 24 / tp, std::max<int64_t>(1, 2 / tp), 256, length);
      expect_output(input, forward(input));
    }
  }
}

TEST(QwenQsaPoolTest, MixedRowsPreserveDuplicatesPageMasksAndStrides) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(42);
  for (const int64_t dim : {63, 128, 256}) {
    Inputs input = make_inputs(2, 4, 3, 1, dim, 4099);
    input.visible.copy_(torch::tensor(
        {0, 1, 2048, 2051, 2052, 2055, 4098, 4099}, torch::kInt32));
    input.query[0].fill_(std::numeric_limits<float>::quiet_NaN());
    input.ids[4][0] = 512;
    input.ids[4][1] = 512;
    input.ids[5][0] = -1;
    input.ids[6][0] = int32_t{1} << 30;
    input.table[0][1] = -1;
    input.table[1][127] = -1;
    auto strided = [](const torch::Tensor& tensor) {
      auto shape = tensor.sizes().vec();
      shape.back() = shape.back() * 2 + 1;
      auto storage = torch::full(shape, -7, tensor.options());
      auto view = storage.slice(-1, 1, shape.back(), 2);
      view.copy_(tensor);
      return view;
    };
    input.query = strided(input.query);
    input.key = strided(input.key);
    input.value = strided(input.value);
    input.ids = strided(input.ids);
    input.table = strided(input.table);
    input.visible = strided(input.visible);
    expect_output(input, forward(input));
  }
}

TEST(QwenQsaPoolTest, SharedNegativeScoresAndInactiveNanRows) {
  torch::NoGradGuard no_grad;
  for (const int64_t seed : {2026, 1234, 42}) {
    torch::manual_seed(seed);
    for (const int64_t length : {2000, 6000}) {
      Inputs input = make_inputs(2, 16, 3, 1, 256, length);
      input.query.fill_(0);
      input.query.select(2, 0).fill_(16);
      input.key.select(3, 0).fill_(-100000);
      input.visible.slice(0, 1, 32, 3).zero_();
      input.query.slice(0, 1, 32, 3)
          .fill_(std::numeric_limits<float>::quiet_NaN());
      expect_output(input, forward(input));
    }
  }
}

TEST(QwenQsaPoolTest, SharedPreservesDuplicatePoolsAndPartialTails) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(42);
  Inputs input = make_inputs(2, 16, 3, 1, 256, 6003);
  input.ids.select(1, 0).fill_(0);
  input.ids.select(1, 1).fill_(0);
  input.ids.select(1, 2).fill_(1500);
  expect_output(input, forward(input));
}

TEST(QwenQsaPoolTest, MissingIdsEmptyRowsAndEmptyTables) {
  torch::NoGradGuard no_grad;
  Inputs input = make_inputs(1, 3, 3, 1, 64, 31);
  input.ids = torch::Tensor();
  expect_output(input, forward(input));
  input.table = input.table.narrow(1, 0, 0);
  EXPECT_EQ(forward(input).count_nonzero().item<int64_t>(), 0);
  input = make_inputs(0, 1, 3, 1, 64, 31);
  expect_output(input, forward(input));
}

TEST(QwenQsaPoolTest, ActiveRowsWithoutValidPagesAreZero) {
  torch::NoGradGuard no_grad;
  Inputs input = make_inputs(2, 16, 3, 1, 256, 6000);
  input.table[0].fill_(-1);
  input.query.narrow(0, 0, 16).fill_(std::numeric_limits<float>::quiet_NaN());
  const auto actual = forward(input);
  expect_output(input, actual);
  EXPECT_EQ(actual.narrow(0, 0, 16).count_nonzero().item<int64_t>(), 0);
}

TEST(QwenQsaPoolTest, WideCacheQueryAndTableAddresses) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(1234);
  Inputs input = make_inputs(3, 1, 3, 1, 64, 48);
  auto wide = [](const torch::Tensor& tensor,
                 const std::vector<int64_t>& strides) {
    auto result =
        torch::empty_strided(tensor.sizes(), strides, tensor.options());
    for (int64_t row = 0; row < tensor.size(0); ++row) {
      result[row].copy_(tensor[row]);
    }
    return result;
  };
  input.key = wide(input.key, {(int64_t{1} << 30) + 1024, 1024, 64, 1});
  input.value = wide(input.value, {(int64_t{1} << 30) + 1024, 1024, 64, 1});
  expect_output(input, forward(input));
  input = make_inputs(3, 1, 3, 1, 64, 48);
  input.table = wide(input.table, {(int64_t{1} << 29) + 16, 1});
  expect_output(input, forward(input));
  input = make_inputs(1, 1, 2, 1, 64, 48);
  auto compact = input.query;
  input.query = torch::empty_strided(
      {1, 2, 64}, {128, (int64_t{1} << 31) + 128, 1}, compact.options());
  for (int64_t head = 0; head < 2; ++head) {
    input.query[0][head].copy_(compact[0][head]);
  }
  const auto actual = forward(input);
  input.query = compact;
  expect_output(input, actual);
}

TEST(QwenQsaPoolTest, NondefaultStreamGraphReadsDenseSparseTransitions) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(2026);
  for (const int64_t span : {1, 3, 4, 16}) {
    Inputs input = make_inputs(2, span, 3, 1, 256, 6000);
    torch_mlu::synchronize();
    torch_mlu::mlu::MLUStreamGuard guard(
        torch_mlu::getStreamFromPool(false, 0));
    auto actual = forward(input);
    torch_mlu::synchronize();
    torch_mlu::MLUGraph graph;
    graph.capture_begin();
    actual = forward(input);
    graph.capture_end();
    auto unrelated = torch::ones({32, 16, 256}, input.query.options());
    for (const int64_t length : {702, 2051, 2052, 0, 6000, 702}) {
      input.visible.fill_(length);
      input.ids.copy_(input.ids.flip({1}));
      input.query.mul_(0.9);
      input.value.mul_(0.8);
      graph.replay();
      torch_mlu::synchronize();
      expect_output(input, actual);
    }
    EXPECT_EQ(unrelated.sum().item<float>(), 32 * 16 * 256);
  }
}

TEST(QwenQsaPoolTest, RequestPartitionsStayStableAcrossBatchPadding) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261029);
  for (const int64_t heads : {1, 3, 8}) {
    const int64_t kv_heads = heads == 8 ? 2 : 1;
    for (const int64_t span : {1, 3, 4, 8, 16}) {
      Inputs input = make_inputs(1, span, heads, kv_heads, 256, 4099);
      input.visible.copy_(
          torch::arange(4100 - span, 4100, input.visible.options()));
      const auto expected = forward(input);
      expect_output(input, expected);
      for (const int64_t batch : {3, 4, 16}) {
        SCOPED_TRACE(::testing::Message() << "heads=" << heads << " span="
                                          << span << " batch=" << batch);
        Inputs padded = input;
        padded.query = input.query.repeat({batch, 1, 1});
        padded.query.narrow(0, span, (batch - 1) * span)
            .fill_(std::numeric_limits<float>::quiet_NaN());
        padded.ids = input.ids.repeat({batch, 1});
        padded.table = input.table.repeat({batch, 1});
        padded.visible = torch::zeros({batch * span}, input.visible.options());
        padded.visible.narrow(0, 0, span).copy_(input.visible);
        const auto actual = forward(padded);
        EXPECT_TRUE(torch::equal(expected, actual.narrow(0, 0, span)));
        EXPECT_EQ(actual.narrow(0, span, (batch - 1) * span)
                      .count_nonzero()
                      .item<int64_t>(),
                  0);
      }
    }
  }
}

TEST(QwenQsaPoolTest, GatedDecodeMatchesSmallerBatchesAcrossWaveBoundary) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261215);
  for (const int64_t heads : {3, 8}) {
    SCOPED_TRACE(::testing::Message() << "heads=" << heads);
    Inputs input = make_inputs(/*batch=*/48,
                               /*span=*/1,
                               heads,
                               /*kv_heads=*/1,
                               /*dim=*/256,
                               /*length=*/4099);
    const auto gate = torch::randn_like(input.query);
    // Exercise all tail lengths across the wave boundary, plus a padded row.
    input.visible.copy_(
        4099 - torch::arange(48, input.visible.options()).remainder(4));
    input.visible[47].fill_(0);
    const auto run = [&](int64_t start, int64_t count) {
      return qwen_qsa_pool_attention(input.query.narrow(0, start, count),
                                     input.key,
                                     input.value,
                                     input.ids.narrow(0, start, count),
                                     input.visible.narrow(0, start, count),
                                     input.table.narrow(0, start, count),
                                     /*span=*/1,
                                     /*block_size=*/16,
                                     /*token_budget=*/2048,
                                     /*pool_size=*/4,
                                     gate.narrow(0, start, count));
    };
    const auto actual = run(0, 48);
    for (int64_t first = 0; first < 48; first += 16) {
      EXPECT_TRUE(torch::equal(actual.narrow(0, first, 16), run(first, 16)));
    }
  }
}

TEST(QwenQsaPoolTest, RejectsInt64Metadata) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        Inputs input = make_inputs(1, 1, 3, 1, 64, 48);
        input.visible = input.visible.to(torch::kInt64);
        forward(input);
      },
      "int32");
  EXPECT_DEATH(
      {
        Inputs input = make_inputs(1, 1, 3, 1, 64, 48);
        input.table = input.table.to(torch::kInt64);
        forward(input);
      },
      "int32");
  EXPECT_DEATH(
      {
        Inputs input = make_inputs(1, 1, 3, 1, 64, 48);
        input.ids = input.ids.to(torch::kInt64);
        forward(input);
      },
      "int32");
}

TEST(QwenQsaPoolTest, QuantizedPoolAttentionMatchesSeparateQuant) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261222);
  constexpr int64_t kSpan = 1, kBlock = 16, kBudget = 2048, kPool = 4;
  Inputs in = make_inputs(/*batch=*/32,
                          kSpan,
                          /*heads=*/8,
                          /*kv_heads=*/1,
                          /*dim=*/256,
                          /*visible_tokens=*/2100);
  // Mix sparse, short-dense, tail-only (<= 3), and padded (0) rows.
  std::vector<int32_t> vis_host(32, 2100);
  for (const auto& [idx, val] :
       std::initializer_list<std::pair<int32_t, int32_t>>{
           {0, 3}, {1, 48}, {4, 2}, {5, 0}, {16, 1}, {17, 64}}) {
    vis_host[idx] = val;
  }
  in.visible.copy_(
      torch::tensor(vis_host, torch::kInt32).to(in.visible.device()));
  const torch::Tensor gate = torch::randn_like(in.query);
  const torch::Tensor smooth =
      (torch::rand({8 * 256}, in.query.options().dtype(torch::kFloat32)) + 0.5f)
          .contiguous();
  ASSERT_TRUE(supports_qwen_qsa_pool_attention_quant(in.query,
                                                     in.key,
                                                     in.value,
                                                     in.ids,
                                                     in.visible,
                                                     in.table,
                                                     kSpan,
                                                     kBlock,
                                                     kBudget,
                                                     kPool,
                                                     gate,
                                                     smooth));
  auto [y_q, y_scale] = qwen_qsa_pool_attention_quant(in.query,
                                                      in.key,
                                                      in.value,
                                                      in.ids,
                                                      in.visible,
                                                      in.table,
                                                      kSpan,
                                                      kBlock,
                                                      kBudget,
                                                      kPool,
                                                      gate,
                                                      smooth);
  const torch::Tensor ref_bf16 = qwen_qsa_pool_attention(in.query,
                                                         in.key,
                                                         in.value,
                                                         in.ids,
                                                         in.visible,
                                                         in.table,
                                                         kSpan,
                                                         kBlock,
                                                         kBudget,
                                                         kPool,
                                                         gate);
  const torch::Tensor ref_f32 =
      ref_bf16.flatten(1).cpu().to(torch::kFloat32) * smooth.cpu().unsqueeze(0);
  const torch::Tensor ref_scale =
      std::get<0>(ref_f32.abs().max(/*dim=*/1)) / 127.0f;
  const torch::Tensor got_scale = y_scale.cpu();
  const torch::Tensor got_f32 =
      y_q.cpu().to(torch::kFloat32) * got_scale.unsqueeze(1);
  EXPECT_TRUE(
      torch::allclose(got_scale, ref_scale, /*rtol=*/1e-2, /*atol=*/1e-4));
  EXPECT_TRUE(torch::allclose(got_f32, ref_f32, /*rtol=*/3e-2, /*atol=*/5e-2));
  EXPECT_EQ(got_f32[5].abs().max().item<float>(), 0.0f);
}

TEST(QwenQsaPoolTest, W8a8DecodeProjectionMatchesReference) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(20261223);
  const torch::Device dev(torch::kPrivateUse1, 0);
  const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
  const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  constexpr int64_t kH = 2048, kQHeads = 8, kIHeads = 4, kDim = 256;
  constexpr int64_t kQkvOut = (2 * kQHeads + 2) * kDim;
  const torch::Tensor qkv_w_i8 =
      torch::randint(-120, 121, {kQkvOut, kH}, torch::kInt8).to(dev);
  const torch::Tensor qkv_ws =
      (torch::rand({kQkvOut}, torch::kFloat32) * 0.01f + 0.002f).to(f32);
  const torch::Tensor qkv_sm =
      (torch::rand({kH}, torch::kFloat32) + 0.5f).to(f32);
  const torch::Tensor qkv_w_bf16 =
      (qkv_w_i8.to(torch::kFloat32) * qkv_ws.unsqueeze(1) * qkv_sm.unsqueeze(0))
          .to(torch::kBFloat16)
          .contiguous();
  const torch::Tensor idx_w =
      (torch::randn({kIHeads * 128 + 128, kH}, torch::kFloat32) * 0.05f)
          .to(bf16);
  const torch::Tensor q_g =
      (torch::randn({kDim}, torch::kFloat32) * 0.1f + 1.0f).to(f32);
  const torch::Tensor k_g =
      (torch::randn({kDim}, torch::kFloat32) * 0.1f + 1.0f).to(f32);
  const torch::Tensor iq_g =
      (torch::randn({128}, torch::kFloat32) * 0.1f + 1.0f).to(f32);
  for (const int64_t rows : {1, 96}) {
    SCOPED_TRACE(rows);
    const torch::Tensor x =
        (torch::randn({rows, kH}, torch::kFloat32) * 0.5f).to(bf16);
    const torch::Tensor angles = torch::randn({rows, 64}, torch::kFloat32);
    const torch::Tensor cos = torch::cos(angles).to(bf16);
    const torch::Tensor sin = torch::sin(angles).to(bf16);
    const torch::Tensor slots = torch::arange(
        rows, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    auto make_in = [&](bool quant) {
      QsaProjectionInput in;
      in.input = x;
      in.qkv_weight = quant ? qkv_w_i8 : qkv_w_bf16;
      if (quant) {
        in.qkv_weight_scale = qkv_ws;
        in.qkv_input_smooth = qkv_sm;
      }
      in.index_weight = idx_w;
      in.q_gamma = q_g;
      in.k_gamma = k_g;
      in.index_gamma = iq_g;
      in.cosine = cos;
      in.sine = sin;
      in.slots = slots;
      in.key_cache = torch::zeros({8, 1, 16, kDim}, bf16);
      in.value_cache = torch::zeros({8, 1, 16, kDim}, bf16);
      in.index_cache = torch::zeros({8, 1, 16, 256}, bf16);
      in.query_heads = kQHeads;
      in.index_heads = kIHeads;
      in.prepare_index_query = false;
      return in;
    };
    QsaProjectionInput q_in = make_in(/*quant=*/true);
    QsaProjectionInput r_in = make_in(/*quant=*/false);
    ASSERT_TRUE(supports_qwen_qsa_decode_projection(q_in));
    ASSERT_TRUE(supports_qwen_qsa_decode_projection(r_in));
    QsaProjectionOutput got = qwen_qsa_decode_projection(q_in);
    QsaProjectionOutput ref = qwen_qsa_decode_projection(r_in);
    auto rel_l2 = [](const torch::Tensor& a, const torch::Tensor& b) {
      const torch::Tensor af = a.cpu().to(torch::kFloat32);
      const torch::Tensor bf = b.cpu().to(torch::kFloat32);
      return ((af - bf).norm() / (bf.norm() + 1e-6f)).item<float>();
    };
    EXPECT_LT(rel_l2(got.query, ref.query), 0.03f);
    EXPECT_LT(rel_l2(got.gate, ref.gate), 0.03f);
    EXPECT_LT(rel_l2(got.index_query, ref.index_query), 0.01f);
    EXPECT_LT(rel_l2(q_in.key_cache, r_in.key_cache), 0.03f);
    EXPECT_LT(rel_l2(q_in.value_cache, r_in.value_cache), 0.03f);
    EXPECT_LT(rel_l2(q_in.index_cache, r_in.index_cache), 0.01f);
  }
}
}  // namespace
}  // namespace xllm::kernel::mlu::bangc
