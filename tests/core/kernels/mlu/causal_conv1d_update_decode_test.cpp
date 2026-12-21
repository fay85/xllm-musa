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

#include "kernels/mlu/bangc/include/causal_conv1d_update_decode.h"

#include <framework/core/MLUStream.h>
#include <framework/core/device.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "kernels/mlu/mlu_ops_api.h"

namespace xllm {
namespace {

using xllm::kernel::mlu::causal_conv1d_update_decode;

torch::Tensor bf16_randn(torch::IntArrayRef shape, const torch::Device& dev) {
  return torch::randn(
      shape, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));
}

bool tensors_allclose(const torch::Tensor& a,
                      const torch::Tensor& b,
                      double rtol,
                      double atol) {
  torch::Tensor ac = a.to(torch::kCPU).to(torch::kFloat32).contiguous();
  torch::Tensor bc = b.to(torch::kCPU).to(torch::kFloat32).contiguous();
  if (ac.sizes() != bc.sizes()) {
    return false;
  }
  torch::Tensor diff = (ac - bc).abs();
  torch::Tensor tol = atol + rtol * bc.abs();
  return (diff <= tol).all().item<bool>();
}

class CausalConv1dUpdateDecodeJitTest : public ::testing::Test {
 protected:
  torch::Device device() { return torch::Device(torch::kPrivateUse1, 0); }
};

TEST_F(CausalConv1dUpdateDecodeJitTest, PaddingSkipsStateWithoutApc) {
  const torch::DeviceGuard guard(device());
  const auto ints =
      torch::TensorOptions().device(device()).dtype(torch::kInt32);
  for (int32_t width : {2, 3, 4, 5}) {
    auto state = bf16_randn({3, 128, width + 2}, device());
    auto reference = state.clone();
    auto weight = bf16_randn({128, 4}, device());
    auto input = bf16_randn({3 * width, 128}, device());
    auto actual = causal_conv1d_update_decode(
        input,
        state,
        weight,
        std::nullopt,
        torch::tensor({1, 0, 0}, ints),
        /*activation=*/true,
        /*pad_slot_id=*/0,
        torch::tensor({0, width, 2 * width, 3 * width}, ints),
        width,
        torch::tensor({width, 1, 1}, ints));
    auto expected = causal_conv1d_update_decode(input.narrow(0, 0, width),
                                                reference,
                                                weight,
                                                std::nullopt,
                                                torch::tensor({1}, ints),
                                                /*activation=*/true,
                                                /*pad_slot_id=*/0,
                                                torch::tensor({0, width}, ints),
                                                width,
                                                torch::tensor({width}, ints));
    EXPECT_TRUE(torch::equal(state, reference));
    EXPECT_TRUE(torch::equal(actual.narrow(0, 0, width), expected));
    EXPECT_TRUE(
        torch::equal(actual.narrow(0, width, 2 * width),
                     torch::zeros_like(actual.narrow(0, width, 2 * width))));
  }

  // Dense, short FP32 decode can skip the padding slot without storing output.
  SCOPED_TRACE("dense FP32 padding");
  const auto fp32 = ints.dtype(torch::kFloat32);
  const auto input = torch::ones({2, 8, 2}, fp32);
  auto state = torch::ones({2, 8, 1}, fp32);
  state[1].fill_(3.0);
  const auto weight = torch::ones({8, 2}, fp32);
  const auto actual = causal_conv1d_update_decode(input,
                                                  state,
                                                  weight,
                                                  /*bias_opt=*/std::nullopt,
                                                  torch::tensor({0, 1}, ints),
                                                  /*activation=*/false,
                                                  /*pad_slot_id=*/1);
  EXPECT_TRUE(torch::equal(actual[0], torch::full({8, 2}, 2.0, fp32)));
  EXPECT_TRUE(torch::equal(actual[1], torch::zeros({8, 2}, fp32)));
  EXPECT_TRUE(torch::equal(state[1], torch::full({8, 1}, 3.0, fp32)));
}

TEST_F(CausalConv1dUpdateDecodeJitTest, AcceptsUncompiledDim) {
  torch::DeviceGuard guard(device());
  int32_t dim = 1000;
  int32_t width = 4;
  int32_t batch = 2;
  torch::Tensor x = bf16_randn({batch, dim, 1}, device());
  torch::Tensor conv_state = bf16_randn({batch, dim, width - 1}, device());
  auto split_state = torch::cat({conv_state, torch::zeros_like(conv_state)}, 0);
  auto initial = conv_state.clone();
  torch::Tensor weight = bf16_randn({dim, width}, device());
  torch::Tensor conv_state_indices = torch::arange(
      0, batch, torch::TensorOptions().dtype(torch::kInt32).device(device()));

  torch::Tensor out = causal_conv1d_update_decode(x,
                                                  conv_state,
                                                  weight,
                                                  std::nullopt,
                                                  conv_state_indices,
                                                  /*activation=*/true,
                                                  /*pad_slot_id=*/-1);
  auto split_out = causal_conv1d_update_decode(x,
                                               split_state,
                                               weight,
                                               std::nullopt,
                                               conv_state_indices + batch,
                                               /*activation=*/true,
                                               /*pad_slot_id=*/-1,
                                               std::nullopt,
                                               /*max_query_len=*/1,
                                               std::nullopt,
                                               std::nullopt,
                                               std::nullopt,
                                               conv_state_indices);
  EXPECT_TRUE(torch::equal(split_out, out));
  EXPECT_TRUE(torch::equal(split_state.narrow(0, 0, batch), initial));
  EXPECT_TRUE(torch::equal(split_state.narrow(0, batch, batch), conv_state));
  torch_mlu::synchronize();
  EXPECT_EQ(out.sizes(), torch::IntArrayRef({batch, dim, 1}));
  EXPECT_TRUE(torch::isfinite(out.to(torch::kFloat32)).all().item<bool>());
}

TEST_F(CausalConv1dUpdateDecodeJitTest,
       Tp2GraphPaddedSpecDecodeFitsNramAndUpdatesState) {
  torch::DeviceGuard guard(device());
  constexpr int32_t kDim = 12288;
  constexpr int32_t kWidth = 4;
  constexpr int32_t kBatch = 8;
  constexpr int32_t kNullSlot = 64;
  torch::TensorOptions bf16_options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device());
  torch::TensorOptions int_options =
      torch::TensorOptions().dtype(torch::kInt32).device(device());
  torch::Tensor x = torch::ones({32, kDim}, bf16_options);
  torch::Tensor weight = torch::ones({kDim, kWidth}, bf16_options);
  torch::Tensor conv_state = torch::zeros({65, kDim, 6}, bf16_options);
  torch::Tensor conv_state_indices = torch::tensor(
      std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, kNullSlot}, int_options);
  torch::Tensor query_start_loc = torch::tensor(
      std::vector<int32_t>{0, 4, 8, 12, 16, 20, 24, 28, 28}, int_options);
  torch::Tensor accepted_tokens =
      torch::full({kBatch}, /*fill_value=*/4, int_options);

  torch::Tensor out = causal_conv1d_update_decode(x,
                                                  conv_state,
                                                  weight,
                                                  /*bias_opt=*/std::nullopt,
                                                  conv_state_indices,
                                                  /*activation=*/false,
                                                  /*pad_slot_id=*/kNullSlot,
                                                  query_start_loc,
                                                  /*max_query_len=*/4,
                                                  accepted_tokens);
  torch_mlu::synchronize();

  torch::Tensor expected = torch::zeros_like(out);
  for (int32_t sequence = 0; sequence < kBatch - 1; ++sequence) {
    for (int32_t token = 0; token < kWidth; ++token) {
      expected[sequence * kWidth + token].fill_(token + 1);
    }
  }
  EXPECT_TRUE(torch::equal(out, expected));
  EXPECT_TRUE(torch::equal(conv_state[0].select(/*dim=*/1, /*index=*/5),
                           torch::ones({kDim}, bf16_options)));
  EXPECT_TRUE(torch::equal(conv_state[kNullSlot],
                           torch::zeros({kDim, 6}, bf16_options)));
}

TEST_F(CausalConv1dUpdateDecodeJitTest,
       PreservesAdjacentSlotAcrossConsecutiveDecode) {
  torch::DeviceGuard guard(device());
  const int32_t dim = 2048;
  const int32_t width = 4;
  const int32_t num_slots = 3;
  const float canary = 7.0f;
  torch::TensorOptions bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device());
  torch::TensorOptions int_opts =
      torch::TensorOptions().dtype(torch::kInt32).device(device());
  torch::Tensor x = torch::zeros({1, dim, 1}, bf16_opts);
  torch::Tensor weight = torch::ones({dim, width}, bf16_opts);
  torch::Tensor conv_state =
      torch::zeros({num_slots, dim, width - 1}, bf16_opts);
  conv_state[1].fill_(canary);
  torch::Tensor adjacent_slot = conv_state[1].clone();
  torch::Tensor first_slot = torch::zeros({1}, int_opts);

  causal_conv1d_update_decode(x,
                              conv_state,
                              weight,
                              std::nullopt,
                              first_slot,
                              /*activation=*/false,
                              /*pad_slot_id=*/-1);
  torch_mlu::synchronize();

  EXPECT_TRUE(torch::equal(conv_state[1], adjacent_slot))
      << "decoding slot 0 must not overwrite adjacent slot 1";

  torch::Tensor second_slot = torch::ones({1}, int_opts);
  torch::Tensor out = causal_conv1d_update_decode(x,
                                                  conv_state,
                                                  weight,
                                                  std::nullopt,
                                                  second_slot,
                                                  /*activation=*/false,
                                                  /*pad_slot_id=*/-1);
  torch_mlu::synchronize();
  torch::Tensor expected = torch::full_like(out, canary * (width - 1));

  EXPECT_TRUE(torch::equal(out, expected))
      << "the next decode must observe the original state of slot 1";
}

TEST_F(CausalConv1dUpdateDecodeJitTest,
       SpecVarlenKeepsAcceptedStateWindowLayout) {
  torch::DeviceGuard guard(device());
  constexpr int32_t kDim = 4;
  constexpr int32_t kWidth = 4;
  constexpr int32_t kBatch = 2;
  constexpr int32_t kMaxQueryLen = 3;
  constexpr int32_t kStateLen = kWidth - 1 + kMaxQueryLen - 1;
  torch::TensorOptions bf16_options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device());
  torch::TensorOptions int_options =
      torch::TensorOptions().dtype(torch::kInt32).device(device());
  torch::Tensor x =
      torch::arange(1, 1 + 4 * kDim, bf16_options).view({4, kDim});
  torch::Tensor conv_state =
      torch::arange(101, 101 + kBatch * kDim * kStateLen, bf16_options)
          .view({kBatch, kDim, kStateLen});
  torch::Tensor original_state = conv_state.clone();
  torch::Tensor weight = torch::zeros({kDim, kWidth}, bf16_options);
  torch::Tensor conv_state_indices = torch::arange(0, kBatch, int_options);
  torch::Tensor query_start_loc =
      torch::tensor(std::vector<int32_t>{0, 1, 4}, int_options);
  torch::Tensor num_accepted_tokens =
      torch::tensor(std::vector<int32_t>{1, 2}, int_options);

  torch::Tensor expected_state = original_state.clone();
  torch::Tensor expected_first_prefix =
      torch::cat({original_state[0].slice(/*dim=*/1, /*start=*/1, /*end=*/3),
                  x[0].unsqueeze(/*dim=*/1)},
                 /*dim=*/1);
  expected_state[0]
      .slice(/*dim=*/1, /*start=*/0, /*end=*/3)
      .copy_(expected_first_prefix);
  torch::Tensor expected_second = torch::cat(
      {original_state[1].slice(/*dim=*/1, /*start=*/2, /*end=*/4),
       x.slice(/*dim=*/0, /*start=*/1).transpose(/*dim0=*/0, /*dim1=*/1)},
      /*dim=*/1);
  expected_state[1].copy_(expected_second);

  causal_conv1d_update_decode(x,
                              conv_state,
                              weight,
                              /*bias_opt=*/std::nullopt,
                              conv_state_indices,
                              /*activation=*/false,
                              /*pad_slot_id=*/-1,
                              query_start_loc,
                              /*max_query_len=*/kMaxQueryLen,
                              num_accepted_tokens);
  torch_mlu::synchronize();

  EXPECT_TRUE(tensors_allclose(conv_state,
                               expected_state,
                               /*rtol=*/0.0,
                               /*atol=*/0.0))
      << "spec varlen must preserve accepted state window layout while "
         "writing only the actual query tokens";

  // APC reads the original slots and writes a distinct pair of destinations.
  auto apc_state = original_state.repeat({2, 1, 1});
  weight.select(1, 3).fill_(1);
  const auto slots =
      torch::tensor({{0, 2}, {1, 3}}, int_options.dtype(torch::kInt64));
  const auto out =
      causal_conv1d_update_decode(x,
                                  apc_state,
                                  weight,
                                  std::nullopt,
                                  slots,
                                  /*activation=*/false,
                                  /*pad_slot_id=*/-1,
                                  query_start_loc.to(torch::kInt64),
                                  kMaxQueryLen,
                                  num_accepted_tokens.to(torch::kInt16),
                                  torch::ones({kBatch}, int_options),
                                  torch::zeros({kBatch}, int_options));
  EXPECT_TRUE(torch::equal(out, x));
  EXPECT_TRUE(
      torch::equal(apc_state, torch::cat({original_state, expected_state})));
}

TEST_F(CausalConv1dUpdateDecodeJitTest, PackedShortQueryPreservesHistory) {
  const torch::DeviceGuard guard(device());
  const auto ints =
      torch::TensorOptions().device(device()).dtype(torch::kInt32);
  const auto opts = ints.dtype(torch::kBFloat16);
  const auto x = torch::ones({64}, opts).as_strided({1, 64}, {0, 1});
  const auto weight = torch::ones({64, 4}, opts);
  const auto offsets = torch::tensor({0, 1, 1}, ints);
  const auto original = torch::tensor({10, 20, 30}, opts).repeat({2, 64, 1});
  auto state = original.clone();
  const auto run = [&](const std::optional<torch::Tensor>& accepted) {
    return causal_conv1d_update_decode(x,
                                       state,
                                       weight,
                                       std::nullopt,
                                       std::nullopt,
                                       /*activation=*/false,
                                       /*pad_slot_id=*/-1,
                                       offsets,
                                       /*max_query_len=*/2,
                                       accepted);
  };
  EXPECT_TRUE(torch::equal(run(std::nullopt), torch::full_like(x, 61)));
  EXPECT_TRUE(
      torch::equal(state[0], torch::tensor({20, 1, 30}, opts).repeat({64, 1})));
  EXPECT_TRUE(torch::equal(state[1], original[1]));

  // The empty request needs no accepted count. The live request writes
  // a speculative window of two history rows followed by the input.
  state.copy_(original);
  EXPECT_TRUE(
      torch::equal(run(torch::ones({1}, ints)), torch::full_like(x, 61)));
  EXPECT_TRUE(
      torch::equal(state[0], torch::tensor({20, 30, 1}, opts).repeat({64, 1})));
  EXPECT_TRUE(torch::equal(state[1], original[1]));
}

TEST_F(CausalConv1dUpdateDecodeJitTest, BangcVarlenGraphReplay) {
  torch::InferenceMode inference;
  const torch::DeviceGuard guard(device());
  const auto stream = torch_mlu::getStreamFromPool(false, 0);
  torch_mlu::mlu::MLUStreamGuard stream_guard(stream);
  constexpr int32_t kDim = 257;
  auto backing = bf16_randn({3, 7, kDim}, device());
  const auto original = backing.cpu();
  auto state = backing.transpose(1, 2);
  auto input = bf16_randn({5, kDim}, device());
  auto weight = bf16_randn({kDim, 4}, device());
  const auto ints =
      torch::TensorOptions().device(device()).dtype(torch::kInt32);
  const auto indices = torch::tensor({1, 2, 0}, ints);
  // The padding interval extends one row beyond the allocated input.
  const auto query = torch::tensor({0, 1, 1, 6}, ints);
  const auto accepted = torch::tensor({2, 1, 1}, ints);
  const auto run = [&]() {
    return causal_conv1d_update_decode(input,
                                       state,
                                       weight,
                                       /*bias_opt=*/std::nullopt,
                                       indices,
                                       /*activation=*/true,
                                       /*pad_slot_id=*/0,
                                       query,
                                       /*max_query_len=*/5,
                                       accepted);
  };
  auto actual = run();
  stream.synchronize();
  torch_mlu::MLUGraph graph;
  graph.capture_begin();
  actual = run();
  auto consumed = actual + 1.0;
  graph.capture_end();
  for (int32_t step = 0; step < 3; ++step) {
    backing.copy_(original);
    input.fill_(step + 1.0);
    graph.replay();
    stream.synchronize();
    const auto rows = input.cpu();
    const auto window =
        torch::cat({original[1].narrow(0, 1, 3), rows.narrow(0, 0, 1)}, 0);
    auto expected_state = original.clone();
    expected_state[1].narrow(0, 0, 3).copy_(window.narrow(0, 1, 3));
    auto expected = torch::zeros_like(rows).to(torch::kFloat32);
    // Multiply and accumulate in FP32 across all decode dispatch paths.
    const auto products =
        window.to(torch::kFloat32) * weight.cpu().t().to(torch::kFloat32);
    expected[0].copy_(torch::silu(products.sum(0)));
    EXPECT_TRUE(tensors_allclose(actual, expected, 1e-2, 1e-3));
    EXPECT_TRUE(torch::equal(backing.cpu(), expected_state));
    EXPECT_TRUE(torch::equal(actual.narrow(0, 1, 4).cpu(),
                             torch::zeros_like(rows.narrow(0, 1, 4))));
    EXPECT_TRUE(torch::equal(consumed.cpu(), actual.cpu() + 1.0));
  }
}

void check_chunked_decode(torch::Device device, int32_t max_tokens) {
  SCOPED_TRACE(max_tokens);
  constexpr int32_t kBatch = 131;
  constexpr int32_t kDim = 12288;
  const bool packed = max_tokens > 1;
  const auto ints = torch::TensorOptions().device(device).dtype(torch::kInt32);
  std::vector<int32_t> slots(kBatch), offsets(kBatch + 1), accepted(kBatch);
  for (int32_t b = 0; b < kBatch; ++b) {
    slots[b] = b == 127 || b == 128 ? 0 : kBatch - b;
    offsets[b + 1] = offsets[b] + (packed ? b % (max_tokens + 1) : 1);
    accepted[b] = packed ? 1 + b % max_tokens : 1;
  }
  // Two channel tiles, padding on both sides of the chunk boundary and
  // unused state rows in the single-token prefetch path.
  auto backing =
      bf16_randn({kBatch + 1, packed ? max_tokens + 2 : 6, kDim}, device);
  auto state = backing.transpose(1, 2);
  auto x = bf16_randn({offsets.back(), kDim}, device);
  auto weight = bf16_randn({kDim, 4}, device);
  // Rounding the first product to BF16 before summing loses the unit residual.
  backing[slots[1]][accepted[1] - 1][0].fill_(17);
  backing[slots[1]][accepted[1]][0].fill_(1);
  weight[0].copy_(torch::tensor({17, -288, 0, 0}, weight.options()));
  auto expected_state = backing.cpu();
  torch::Tensor actual;
  ASSERT_TRUE(kernel::mlu::bangc_causal_conv1d_update_decode(
      packed ? x : x.unsqueeze(2),
      state,
      weight,
      torch::tensor(slots, ints),
      packed ? torch::tensor(offsets, ints) : torch::Tensor(),
      packed ? torch::tensor(accepted, ints) : torch::Tensor(),
      std::nullopt,
      /*activation=*/true,
      max_tokens,
      /*pad_slot=*/0,
      std::nullopt,
      std::nullopt,
      actual));

  const auto input = x.cpu();
  const auto weights = weight.cpu().t().to(torch::kFloat32);
  auto expected = torch::zeros(input.sizes(), torch::kFloat32);
  for (int32_t b = 0; b < kBatch; ++b) {
    const int32_t tokens = offsets[b + 1] - offsets[b];
    if (slots[b] == 0 || tokens == 0) {
      continue;
    }
    auto slot = expected_state[slots[b]];
    const auto window = torch::cat({slot.narrow(0, accepted[b] - 1, 3),
                                    input.narrow(0, offsets[b], tokens)});
    slot.narrow(0, 0, tokens + 2).copy_(window.slice(0, 1));
    for (int32_t t = 0; t < tokens; ++t) {
      const auto products =
          window.narrow(0, t, 4).to(torch::kFloat32) * weights;
      expected[offsets[b] + t].copy_(torch::silu(products.sum(0)));
    }
  }
  EXPECT_TRUE(tensors_allclose(actual.view_as(x), expected, 1e-2, 2e-3));
  EXPECT_TRUE(torch::equal(backing.cpu(), expected_state));
}

TEST_F(CausalConv1dUpdateDecodeJitTest, BangcChunkedDecodePreservesSlots) {
  const torch::DeviceGuard guard(device());
  check_chunked_decode(device(), /*max_tokens=*/1);
  check_chunked_decode(device(), /*max_tokens=*/5);
}

}  // namespace
}  // namespace xllm
