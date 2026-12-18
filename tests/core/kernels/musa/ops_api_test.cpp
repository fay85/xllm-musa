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

#include "core/kernels/ops_api.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSAGuard.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <vector>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_indexer_topk.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_paged_index.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_pair_pool.h"
#include "core/kernels/musa/deepseek_v41/deepseek_v41_swa_decode_read.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/deepseek_v4_dsa_rope.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_ops_library.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "core/util/env_var.h"

namespace xllm {
void register_dsv41_custom_all_reduce_kernel();
}  // namespace xllm

namespace xllm::kernel {
namespace {

TEST(MusaOpsApiTest, Dsv41Vec8RopePreservesMidpoints) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  // Two adjacent vector loads use the same operands. The native kernel
  // contracts the cosine term at 449 and rounds separately at 459.
  auto keys = torch::zeros({8, 512}, torch::kBFloat16);
  auto table = torch::zeros({8, 64}, torch::kFloat32);
  keys[0][450] = 1.8046875f;
  table[0][1] = 1.0f;
  for (const int32_t pair : {0, 5}) {
    keys[0][448 + 2 * pair] = 0.020263671875f;
    keys[0][449 + 2 * pair] = 0.625f;
    table[0][pair] = -0.9563494324684143f;
    table[0][32 + pair] = 0.29222553968429565f;
  }
  const auto positions = torch::arange(8, torch::kInt64).to(device.unwrap());
  const auto rotated =
      musa::deepseek_v41_rope_table_qdq(keys.to(device.unwrap()),
                                        positions,
                                        table.to(device.unwrap()),
                                        /*inverse=*/false)
          .cpu();
  EXPECT_EQ(rotated[0][449].item<float>(), -0.5625f);
  EXPECT_EQ(rotated[0][459].item<float>(), -0.625f);
  table.slice(1, 32, 64).neg_();
  const auto heads = keys.unsqueeze(1).repeat({1, 64, 1}).to(device.unwrap());
  const auto inverse =
      musa::deepseek_v41_rope_table_qdq(
          heads, positions, table.to(device.unwrap()), /*inverse=*/true)
          .cpu();
  EXPECT_EQ(inverse[0][39][449].item<float>(), -0.5625f);
  EXPECT_EQ(inverse[0][39][459].item<float>(), -0.625f);
}

TEST(MusaOpsApiTest, Dsv41EngramKShardPreservesScaleBlocks) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto input =
      torch::ones({6, 768}, torch::kBFloat16).to(device.unwrap());
  // E4M3 byte 56 denotes one. Change the last 32-column block of the
  // second output tile to catch a scale transposition or a missing tail.
  const auto weight =
      torch::full({64, 768}, 56, torch::kUInt8).to(device.unwrap());
  auto scale = torch::ones({2, 24}, torch::kFloat32);
  scale.index_put_({1, 23}, 2.0f);
  const auto [quantized, factors] = musa::v13_w6n_bf16_to_fp8_b32(input);
  const auto output = musa::v13_w6m_hw_fp8_gemm_bf16(
      quantized, factors, weight, scale.to(device.unwrap()), input.size(0));
  auto expected = torch::full({6, 64}, 768, torch::kBFloat16);
  expected.narrow(1, 32, 32).fill_(800);
  EXPECT_TRUE(torch::equal(output.cpu(), expected));
}

TEST(MusaOpsApiTest, Dsv41IndexProjectionHandlesPartialTiles) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto options = torch::TensorOptions().dtype(torch::kBFloat16);
  const auto hidden =
      torch::arange(73, options).view({73, 1}).expand({73, 5120}).contiguous();
  // Select one column in each of the four K partitions. The expected
  // result is exactly representable for all 73 rows, including the tail.
  auto weight = torch::zeros({32, 5120}, options);
  for (int64_t part = 0; part < 4; ++part) {
    weight.select(1, part * 1280).fill_(0.25);
  }
  const auto x = hidden.to(device.unwrap());
  const auto w = weight.to(device.unwrap());
  const auto projected = musa::v13_w5u_wmma_bf16_gemm(x, w, /*split_k=*/4);
  const auto small = musa::v13_w5p_bf16_gemv_f32(x.narrow(0, 0, 6), w);
  EXPECT_TRUE(torch::equal(projected.cpu(), hidden.narrow(1, 0, 32)));
  EXPECT_TRUE(
      torch::equal(small.cpu(), hidden.narrow(0, 0, 6).narrow(1, 0, 32)));
}

TEST(MusaOpsApiTest, Dsv41GateSplitKMatchesDeviceCapacity) {
  EXPECT_EQ(musa::v13_gate_split_k(-1, 56), 4);
  EXPECT_EQ(musa::v13_gate_split_k(-2, 56), 9);
  EXPECT_EQ(musa::v13_gate_split_k(-1, 60), 10);
  EXPECT_EQ(musa::v13_gate_split_k(-2, 64), 10);
  EXPECT_EQ(musa::v13_gate_split_k(5, 56), 5);
  EXPECT_EQ(musa::v13_gate_split_k(0, 64), 0);
}

TEST(MusaOpsApiTest, Dsv41PairPoolRoundsAfterWeightedSum) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto values = torch::tensor({0.37890625f, -3.76953125f})
                          .view({2, 1})
                          .repeat({1, 128})
                          .to(device.unwrap());
  const auto scores = torch::tensor({0.0f, -0.69314718056f})
                          .view({2, 1})
                          .repeat({1, 128})
                          .to(device.unwrap());
  const auto table =
      torch::zeros({1, 1}, values.options().dtype(torch::kInt32));
  auto value_state = torch::zeros({1, 32, 128}, values.options());
  auto score_state = torch::zeros_like(value_state);
  const auto [pooled, starts] = musa::deepseek_v41_pair_pool(values,
                                                             scores,
                                                             table,
                                                             value_state,
                                                             score_state,
                                                             /*start=*/0,
                                                             /*block_size=*/32);
  // Weights 2/3 and 1/3 put the separate products at a BF16 midpoint.
  EXPECT_EQ(starts.cpu().item<int64_t>(), 0);
  EXPECT_EQ(pooled.cpu().index({0, 0}).item<float>(), -1.0078125f);
}

TEST(MusaOpsApiTest, Dsv41PrefillPreCombinePreservesBf16Rounding) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto values =
      torch::tensor({-0.0927734375f, 0.26953125f, -0.08984375f, 0.021484375f})
          .reshape({1, 4, 1})
          .repeat({16, 1, 8})
          .to(torch::kBFloat16);
  const auto pre = torch::tensor({0.8768372535705566f,
                                  0.2963886857032776f,
                                  4.788464502780698e-05f,
                                  0.06848467886447906f})
                       .repeat({16, 1});
  const auto output = musa::deepseek_v4_hc_pre_combine(
      values.to(device.unwrap()), pre.to(device.unwrap()));
  // This lane lands on opposite sides of a BF16 rounding boundary when
  // the first two multiplications are contracted in the opposite order.
  EXPECT_EQ(output.cpu().index({0, 5}).item<float>(), 5.841255187988281e-06f);
}

TEST(MusaOpsApiTest, Dsv41PackedTreeReadsOnlyItsCausalBranch) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto options =
      torch::TensorOptions().device(device.unwrap()).dtype(torch::kBFloat16);
  const auto cache = torch::arange(24, options).reshape({3, 8, 1});
  const auto current = torch::arange(30, 48, options).reshape({18, 1});
  const auto pages =
      torch::tensor({0, 2, 1}).reshape({3, 1}).to(device.unwrap());
  const auto pos =
      torch::tensor(
          {0, 1, 2, 3, 1, 2, 7, 8, 9, 10, 9, 10, 10, 11, 12, 13, 14, 15})
          .to(device.unwrap());
  std::vector<torch::Tensor> views;
  for (int64_t i = 0; i < 6; ++i) {
    views.emplace_back(torch::full({1, 1}, 60 + i, options));
  }
  const auto extra = torch::zeros({18, 1}, options.dtype(torch::kInt32));
  const auto [rows, picks, slots] = musa::deepseek_v41_swa_verify_read_tree(
      cache, current, pages, pos, 4, views, extra);
  const auto indices = picks.cpu().to(torch::kLong).narrow(1, 0, 5);
  const auto values = rows.cpu()
                          .flatten()
                          .index_select(0, indices.clamp_min(0).flatten())
                          .reshape({18, 5})
                          .masked_fill(indices.lt(0), -1);
  // Early context, then a page wrap, then an ordinary six-row path.
  EXPECT_TRUE(torch::equal(values[5], torch::tensor({-1, 30, 34, 35, 61})));
  EXPECT_TRUE(torch::equal(values[10], torch::tensor({22, 36, 37, 40, 63})));
  EXPECT_TRUE(torch::equal(values[11], torch::tensor({36, 37, 40, 41, 63})));
  EXPECT_TRUE(torch::equal(values[17], torch::tensor({44, 45, 46, 47, 65})));
  EXPECT_TRUE(torch::equal(values[9], torch::tensor({36, 37, 38, 39, 62})));
  EXPECT_TRUE(torch::equal(
      slots.cpu(),
      torch::tensor(
          {0, 1, 2, 3, 1, 2, 23, 16, 17, 18, 17, 18, 10, 11, 12, 13, 14, 15})));
}

TEST(MusaOpsApiTest, Dsv41PackedTreeReadsPartialCompressedTiles) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto options =
      torch::TensorOptions().device(device.unwrap()).dtype(torch::kBFloat16);
  // Three selections per query leave a partial tile at the request boundary.
  for (const int64_t batch : {4, 5}) {
    const auto cache = torch::zeros({batch, 8, 512}, options);
    const auto current = torch::zeros({6 * batch, 512}, options);
    const auto pages =
        torch::arange(batch).view({batch, 1}).to(device.unwrap());
    const auto positions = torch::tensor({8, 9, 10, 11, 9, 10})
                               .repeat({batch})
                               .to(device.unwrap());
    std::vector<torch::Tensor> views;
    views.reserve(batch * 2);
    for (int64_t i = 0; i < batch * 2; ++i) {
      // Side branches use contiguous slices offset by a single BF16 element.
      views.emplace_back(torch::full({1025}, i + 1, options)
                             .narrow(0, i % 2, 1024)
                             .view({2, 512}));
    }
    auto extra =
        torch::tensor({1, -1, 2}).repeat({6 * batch, 1}).to(device.unwrap());
    if (batch == 4) {
      extra = extra.to(torch::kInt32);
    }
    const auto [rows, picks, slots] = musa::deepseek_v41_swa_verify_read_tree(
        cache, current, pages, positions, /*window=*/4, views, extra);
    const auto selected = picks.slice(1, 4, 7).cpu();
    const auto values = rows.cpu();
    EXPECT_EQ(slots.size(0), batch * 6);
    for (int64_t row = 0; row < 6 * batch; ++row) {
      const int64_t request = row / 6;
      const int64_t first = request * 28 + 10 + (row % 6) * 3;
      const int64_t expected = 2 * request + (row % 6 < 4 ? 1 : 2);
      EXPECT_EQ(selected[row][0].item<int64_t>(), first);
      EXPECT_EQ(selected[row][1].item<int64_t>(), -1);
      EXPECT_EQ(selected[row][2].item<int64_t>(), -1);
      EXPECT_TRUE(values[first].eq(expected).all().item<bool>());
      EXPECT_TRUE(values.narrow(0, first + 1, 2).eq(0).all().item<bool>());
    }
  }
}

TEST(MusaOpsApiTest, Dsv41PackedTreeRefreshMatchesFreshRead) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto options =
      torch::TensorOptions().device(device.unwrap()).dtype(torch::kBFloat16);
  const auto pages = torch::tensor({0, 1, 2}).view({3, 1}).to(device.unwrap());
  const auto next_pages =
      torch::tensor({2, 0, -1}).view({3, 1}).to(device.unwrap());
  const auto positions =
      torch::tensor(
          {0, 1, 2, 3, 1, 2, 7, 8, 9, 10, 9, 10, 10, 11, 12, 13, 14, 15})
          .to(device.unwrap());
  const auto views = torch::arange(1, 13, torch::kBFloat16)
                         .view({6, 2, 1})
                         .expand({6, 2, 512})
                         .contiguous()
                         .to(device.unwrap())
                         .unbind();
  const auto extra =
      torch::tensor({1, -1, 0}).repeat({18, 1}).to(device.unwrap());
  const auto cache = torch::zeros({3, 8, 512}, options);
  const auto current = torch::zeros({18, 512}, options);
  const auto [rows, picks, slots] = musa::deepseek_v41_swa_verify_read_tree(
      cache, current, pages, positions, /*window=*/4, views, extra);
  const auto next_cache = torch::arange(24, options)
                              .view({3, 8, 1})
                              .expand({3, 8, 512})
                              .contiguous();
  const auto next_current = torch::arange(30, 48, options)
                                .view({18, 1})
                                .expand({18, 512})
                                .contiguous();
  const auto [expected, indices, expected_slots] =
      musa::deepseek_v41_swa_verify_read_tree(next_cache,
                                              next_current,
                                              next_pages,
                                              positions,
                                              /*window=*/4,
                                              views,
                                              extra);
  EXPECT_FALSE(torch::equal(slots.cpu(), expected_slots.cpu()));
  EXPECT_TRUE(torch::equal(picks.cpu(), indices.cpu()));
  // Check both ordinary output and a contiguous slice with a BF16 offset.
  for (const int64_t offset : {0, 1}) {
    auto packed = torch::empty({rows.numel() + offset}, options)
                      .narrow(0, offset, rows.numel())
                      .view_as(rows);
    packed.copy_(rows);
    const auto refreshed = musa::deepseek_v41_swa_verify_refresh_tree(
        next_cache, next_current, next_pages, positions, /*window=*/4, packed);
    EXPECT_TRUE(torch::equal(packed.cpu(), expected.cpu()));
    EXPECT_TRUE(torch::equal(refreshed.cpu(), expected_slots.cpu()));
  }
}

TEST(MusaOpsApiTest, Dsv41BatchedLinearReadsLastCompressedView) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  // A linear request has one view. Cross both an 8-key tile boundary and
  // column 256 of the picks, then wrap onto a masked page for commit.
  constexpr int64_t kBatch = 64;
  constexpr int64_t kWindow = 252;
  constexpr int64_t kQueries = 3;
  constexpr int64_t kColumns = 7;
  constexpr int64_t kRowsPerReq = kWindow + kQueries * (1 + kColumns);
  const auto options =
      torch::TensorOptions().device(device.unwrap()).dtype(torch::kBFloat16);
  const auto cache = torch::full({1, 256, 512}, 13, options);
  const auto current = torch::full({kBatch * kQueries, 512}, 17, options);
  const auto pages =
      torch::tensor({0, -1}).repeat({kBatch, 1}).to(device.unwrap());
  const auto positions =
      torch::tensor({255, 256, 257}).repeat({kBatch}).to(device.unwrap());
  const auto views = torch::arange(1, 2 * kBatch + 1, torch::kBFloat16)
                         .view({kBatch, 2, 1})
                         .expand({kBatch, 2, 512})
                         .contiguous()
                         .to(device.unwrap())
                         .unbind();
  const auto extra = torch::tensor({0, 1, -1, 2, 0, 0, 1})
                         .repeat({kBatch * kQueries, 1})
                         .to(device.unwrap());
  const auto [rows, picks, slots] = musa::deepseek_v41_swa_verify_read_batched(
      cache, current, pages, positions, kWindow, views, extra);
  const auto last =
      rows.narrow(0, (kBatch - 1) * kRowsPerReq, kRowsPerReq).cpu();
  EXPECT_TRUE(last.narrow(0, 0, kWindow).eq(13).all().item<bool>());
  EXPECT_TRUE(last.narrow(0, kWindow, kQueries).eq(17).all().item<bool>());
  EXPECT_TRUE(last[kRowsPerReq - kColumns].eq(127).all().item<bool>());
  EXPECT_TRUE(last[kRowsPerReq - 1].eq(128).all().item<bool>());
  const auto indices = picks.cpu();
  EXPECT_EQ(indices.size(1), 320);
  EXPECT_EQ(
      indices[kBatch * kQueries - 1][kWindow + kColumns - 1].item<int32_t>(),
      kBatch * kRowsPerReq - 1);
  EXPECT_TRUE(indices.slice(1, kWindow + kColumns).eq(-1).all().item<bool>());
  EXPECT_TRUE(torch::equal(slots.cpu(),
                           torch::tensor({255, -256, -255}).repeat({kBatch})));
}

TEST(MusaOpsApiTest, Dsv41PackedQkvNormalizesBeforeKeyRotation) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  constexpr int64_t kQuery = 1280;
  constexpr int64_t kKey = 512;
  constexpr double kEps = 1e-6;
  auto packed = torch::ones({2, kQuery + kKey}, torch::kBFloat16);
  packed.narrow(/*dim=*/1, /*start=*/0, kQuery).fill_(2);
  const auto q_weight = torch::full({kQuery}, 3, torch::kBFloat16);
  auto kv_weight = torch::ones({kKey}, torch::kBFloat16);
  kv_weight[kKey - 1] = 2;
  auto table = torch::zeros({2, 64}, torch::kFloat32);
  table[0].narrow(/*dim=*/0, /*start=*/0, /*length=*/32).fill_(1);
  table[1].narrow(/*dim=*/0, /*start=*/32, /*length=*/32).fill_(1);
  const auto positions = torch::tensor({1, 0}, torch::kInt64);
  ensure_xllm_ops_registered();
  const auto op = c10::Dispatcher::singleton().findSchemaOrThrow(
      "xllm_ops::deepseek_v41_qkv_norm_rope", "");
  std::vector<torch::IValue> stack{packed.to(device.unwrap()),
                                   q_weight.to(device.unwrap()),
                                   kv_weight.to(device.unwrap()),
                                   positions.to(device.unwrap()),
                                   table.to(device.unwrap()),
                                   kEps};
  op.callBoxed(&stack);
  ASSERT_EQ(stack.size(), 2);
  EXPECT_TRUE(torch::equal(stack[0].toTensor().cpu(), q_weight.repeat({2, 1})));
  auto expected = kv_weight.repeat({2, 1});
  expected[0]
      .slice(/*dim=*/0, /*start=*/kKey - 64, /*end=*/kKey, /*step=*/2)
      .fill_(-1);
  expected[0][kKey - 2] = -2;
  expected[0][kKey - 1] = 1;
  EXPECT_TRUE(torch::equal(stack[1].toTensor().cpu(), expected));
}

TEST(MusaOpsApiTest, Dsv41TailNormConsumesRoundedResidualStreams) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  constexpr int64_t kRows = 128;
  constexpr int64_t kWidth = 5120;
  constexpr double kEps = 1e-6;
  const auto options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
  const auto residual = torch::ones({kRows, 4, kWidth}, options);
  const auto value = torch::ones({kRows, kWidth}, options);
  const auto pre =
      torch::full({kRows, 4}, 0.25, options.dtype(torch::kFloat32));
  const auto post = torch::tensor({0.0f, 0.5f, -0.5f, 1.0f})
                        .repeat({kRows, 1})
                        .to(device.unwrap());
  const auto comb =
      torch::eye(4, options.dtype(torch::kFloat32)).repeat({kRows, 1, 1});
  const auto weight =
      torch::ones({kWidth + 8}, options).narrow(/*dim=*/0, /*start=*/8, kWidth);
  ensure_xllm_ops_registered();
  const auto op = c10::Dispatcher::singleton().findSchemaOrThrow(
      "xllm_ops::deepseek_v41_mhc_post_norm", "");
  std::vector<torch::IValue> stack{
      value, residual, post, comb, pre, weight, kEps};
  op.callBoxed(&stack);
  ASSERT_EQ(stack.size(), 2);
  const auto updated = stack[0].toTensor();
  const auto normalized = stack[1].toTensor();
  const auto expected =
      (residual.cpu().to(torch::kFloat32) + post.cpu().unsqueeze(-1))
          .to(torch::kBFloat16);
  EXPECT_TRUE(torch::equal(updated.cpu(), expected));
  const auto pre_op = c10::Dispatcher::singleton().findSchemaOrThrow(
      "xllm_ops::deepseek_v41_mhc_pre_norm", "");
  std::vector<torch::IValue> separate{updated, pre, weight, kEps};
  pre_op.callBoxed(&separate);
  ASSERT_EQ(separate.size(), 1);
  EXPECT_TRUE(torch::equal(normalized.cpu(), separate[0].toTensor().cpu()));
  EXPECT_TRUE(torch::equal(normalized.cpu(), value.cpu()));
}

TEST(MusaOpsApiTest, Dsv41PagedGatherPreservesVisibleRowsAndPadding) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto pages =
      torch::tensor({2, 0, 1}, torch::kInt32).view({1, 3}).to(device.unwrap());
  const auto visible = torch::tensor({18}, torch::kInt64).to(device.unwrap());
  // The last block covers a partial page with two visible rows and
  // an invisible row. Exercise the same layout at an unaligned storage offset.
  for (const int64_t width : {128, 512}) {
    const auto data =
        torch::arange(24 * width + 1).remainder(251).to(torch::kBFloat16);
    const auto storage = data.to(device.unwrap());
    for (const int64_t offset : {0, 1}) {
      const auto cache =
          storage.narrow(/*dim=*/0, offset, 24 * width).view({3, 8, width});
      const auto input =
          data.narrow(/*dim=*/0, offset, 24 * width).view({3, 8, width});
      const auto expected =
          torch::cat({input[2],
                      input[0],
                      input[1].narrow(/*dim=*/0, /*start=*/0, /*length=*/2),
                      torch::zeros({1, width}, input.options())});
      const auto actual = musa::deepseek_v41_paged_gather(
          cache, pages, /*committed=*/19, visible, /*capacity=*/19);
      EXPECT_TRUE(torch::equal(actual.cpu(), expected));
    }
  }
}

TEST(MusaOpsApiTest, Dsv41Bf16MhcNormalizesAllMixingChannels) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto options =
      torch::TensorOptions().device(device.unwrap()).dtype(torch::kFloat32);
  const auto bf16 = options.dtype(torch::kBFloat16);
  constexpr double kEps = 1e-6;
  const auto residual = torch::ones({2, 20480}, bf16);
  const auto raw = torch::ones({2, 24}, bf16);
  const auto identity = torch::eye(4);
  raw.slice(1, 8).copy_(identity.flatten().to(bf16).expand({2, 16}));
  residual[1].mul_(2);
  raw[1].mul_(2);
  const auto [pre, post, comb] =
      musa::v13_mhc_bf16_rms_meta(residual,
                                  raw,
                                  torch::ones({3}, options),
                                  torch::zeros({24}, options),
                                  kEps,
                                  /*sinkhorn_iters=*/20,
                                  kEps);
  // Both rows normalize to the same logits. The symmetric matrix is already
  // doubly stochastic after softmax, up to the Sinkhorn epsilon.
  const auto expected = torch::ones({2, 4}).sigmoid();
  EXPECT_TRUE(torch::allclose(pre.cpu(), expected + kEps));
  EXPECT_TRUE(torch::allclose(post.cpu(), 2 * expected));
  EXPECT_TRUE(torch::allclose(comb.cpu(),
                              identity.softmax(-1).expand({2, 4, 4}),
                              /*rtol=*/1e-5,
                              /*atol=*/1e-5));
}

TEST(MusaOpsApiTest, Dsv41GateOrdersDefaultStreamProducersAndConsumers) {
  if (Platform::device_count() == 0 ||
      !std::getenv("XLLM_DSV41_B045_OPS_PATH")) {
    GTEST_SKIP() << "Requires a MUSA device and the DSV4.1 B045 operator pack";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const c10::musa::MUSAStreamGuard guard(c10::musa::getDefaultMUSAStream(0));
  constexpr int64_t kRows = 228;
  constexpr int64_t kExperts = 384;
  constexpr int64_t kHidden = 5120;
  const auto options =
      torch::TensorOptions().device(device.unwrap()).dtype(torch::kBFloat16);
  torch::Tensor input = torch::empty({kRows, kHidden}, options);
  const torch::Tensor weight = torch::ones({kExperts, kHidden}, options);
  torch::Tensor output =
      torch::empty({kRows, kExperts}, options.dtype(torch::kFloat32));
  std::array<torch::Tensor, 8> snapshots;
  for (std::size_t i = 0; i < snapshots.size(); ++i) {
    input.fill_(static_cast<float>(i + 1));
    output.fill_(std::numeric_limits<float>::quiet_NaN());
    const torch::Tensor logits =
        musa::deepseek_v4_gate_bf16_fp32(input, weight, output);
    ASSERT_TRUE(logits.defined());
    // The consumer must see this iteration's result without a host barrier.
    snapshots[i] = logits.clone();
  }
  for (std::size_t i = 0; i < snapshots.size(); ++i) {
    EXPECT_TRUE(snapshots[i]
                    .cpu()
                    .eq(static_cast<float>(i + 1) * kHidden)
                    .all()
                    .item<bool>())
        << i;
  }
}

TEST(MusaOpsApiTest, Dsv41IndexerKeepsFloat32BoundaryTiesInColumnOrder) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  constexpr int64_t kWidth = 4099;
  constexpr int64_t kTopK = 4;
  constexpr float kEpsilon = std::numeric_limits<float>::epsilon();
  torch::Tensor scores =
      torch::full({3, kWidth}, 1.0f + kEpsilon, torch::kFloat32);
  scores.index_put_({0, 100}, 1.0f + 2.0f * kEpsilon);
  scores.index_put_({0, 3800}, 1.0f + 2.0f * kEpsilon);
  scores.index_put_({0, 0}, 2.0f);
  scores.index_put_({0, 15}, std::numeric_limits<float>::quiet_NaN());
  scores.index_put_({0, 4098}, std::numeric_limits<float>::infinity());
  torch::Tensor candidates = torch::zeros({3, kWidth}, torch::kBool);
  for (int64_t col : {15, 100, 200, 700, 1200, 3800, 4098}) {
    candidates.index_put_({0, col}, true);
  }
  for (int64_t col : {1, 6, 8, 4098}) {
    candidates.index_put_({1, col}, true);
  }
  // Visible lengths are already score columns, including an empty row.
  const torch::Tensor visible = torch::tensor({4099, 8, -1}, torch::kInt32);
  const torch::Tensor expected = torch::tensor(
      {{100, 200, 700, 3800}, {1, 6, -1, -1}, {-1, -1, -1, -1}}, torch::kInt32);
  const torch::Tensor selected =
      musa::deepseek_v41_indexer_select_native(scores.to(device.unwrap()),
                                               visible.to(device.unwrap()),
                                               kTopK,
                                               candidates.to(device.unwrap()));
  EXPECT_TRUE(torch::equal(selected.cpu(), expected));
}

TEST(MusaOpsApiTest, Dsv41CandidateMaskKeepsFirstTiesAcrossChunksAndLatest) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  constexpr int64_t kBlockSize = 8;
  constexpr int64_t kWidth = 1030 * kBlockSize + 3;
  constexpr float kTie = 1.0f + std::numeric_limits<float>::epsilon();
  torch::Tensor scores = torch::zeros({2, kWidth}, torch::kFloat32);
  for (const int64_t block : {510, 512, 513}) {
    scores[0][block * kBlockSize] = kTie;
  }
  scores[1][0] = 2.0f;
  scores[1][kBlockSize] = 3.0f;
  scores[1][2 * kBlockSize] = 4.0f;
  const torch::Tensor visible = torch::tensor({kWidth, 3 * kBlockSize + 1});
  torch::Tensor expected = torch::zeros_like(scores, torch::kBool);
  for (const int64_t block : {510, 512, 1030}) {
    const int64_t start = block * kBlockSize;
    expected[0].slice(0, start, start + kBlockSize).fill_(true);
  }
  expected[1].slice(0, kBlockSize, 4 * kBlockSize).fill_(true);
  const torch::Tensor candidates = musa::deepseek_v41_indexer_candidates_native(
      scores.to(device.unwrap()), visible.to(device.unwrap()), 3, kBlockSize);
  EXPECT_TRUE(torch::equal(candidates.cpu(), expected));
}

TEST(MusaOpsApiTest, Dsv41IndexerCompactsInColumnOrderAcrossStreams) {
  if (!util::get_bool_env("XLLM_DSV41_W5Q_MULTIBLOCK_SELECT", true) ||
      !util::get_bool_env("XLLM_DSV41_W9G_SELECT_NOSORT", false)) {
    GTEST_SKIP()
        << "Enable W5Q multi-block selection and W9G stable compaction";
  }
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  constexpr int64_t kWidth = 16403;
  constexpr int64_t kQueries = 8;
  constexpr int64_t kTopK = 512;
  constexpr std::size_t kStreams = 2;
  constexpr float kEpsilon = std::numeric_limits<float>::epsilon();
  const std::array<c10::musa::MUSAStream, kStreams> streams{
      c10::musa::getStreamFromPool(), c10::musa::getStreamFromPool()};
  ASSERT_NE(streams[0].stream(), streams[1].stream());

  std::array<torch::Tensor, kStreams> scores;
  std::array<torch::Tensor, kStreams> visible;
  std::array<torch::Tensor, kStreams> expected;
  for (std::size_t i = 0; i < kStreams; ++i) {
    const int64_t length = i == 0 ? 4099 : kWidth;
    const int64_t first_pick = length - 2 * kTopK;
    torch::Tensor host_scores =
        torch::full({kQueries, kWidth}, 8.0f, torch::kFloat32);
    host_scores.slice(1, 0, length).fill_(0.0f);
    host_scores.slice(1, first_pick, length)
        .fill_(i == 0 ? 1.0f + kEpsilon : 4.0f);
    host_scores.select(1, length - 1)
        .fill_(i == 0 ? 1.0f + 2.0f * kEpsilon : 5.0f);
    scores[i] = host_scores.to(device.unwrap());
    visible[i] =
        torch::full({kQueries}, length, torch::kInt64).to(device.unwrap());
    expected[i] = torch::arange(first_pick, first_pick + kTopK, torch::kInt32)
                      .repeat({kQueries, 1});
    expected[i].select(1, kTopK - 1).fill_(length - 1);
  }
  c10::musa::getCurrentMUSAStream(device.unwrap().index()).synchronize();

  std::array<std::array<torch::Tensor, kStreams>, 4> results;
  for (auto& pair : results) {
    for (std::size_t i = 0; i < kStreams; ++i) {
      const c10::musa::MUSAStreamGuard guard(streams[i]);
      pair[i] = musa::deepseek_v41_indexer_select_native(
          scores[i], visible[i], kTopK, std::nullopt);
    }
  }
  for (const auto& stream : streams) {
    stream.synchronize();
  }
  for (const auto& pair : results) {
    for (std::size_t i = 0; i < kStreams; ++i) {
      EXPECT_TRUE(torch::equal(pair[i].cpu(), expected[i]));
    }
  }
}

TEST(MusaOpsApiTest, Q6AssemblyUsesPerRequestConfidenceAndBranchDepth) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  const torch::Tensor payload = torch::tensor({{10, 11, 12, 13, 14, 25, 26, 0},
                                               {20, 21, 22, 23, 24, 35, 36, 1},
                                               {30, 31, 32, 33, 34, 45, 46, 3}},
                                              torch::kInt64)
                                    .to(device.unwrap());
  torch::Tensor positions =
      torch::tensor(
          {0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25},
          torch::kInt32)
          .repeat({3, 1})
          .to(device.unwrap());
  torch::Tensor drafts = torch::empty({3, 5}, payload.options());
  musa::v13_w8r_assemble_tree_step(
      payload, {}, {}, drafts, positions, /*out_k=*/5, /*always_tree=*/false);

  const torch::Tensor expected_drafts = torch::tensor(
      {{10, 11, 12, 13, 14}, {20, 21, 22, 35, 36}, {30, 31, 32, 45, 46}},
      torch::kInt64);
  const torch::Tensor expected_positions =
      torch::tensor(
          {0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 11, 12, 20, 21, 22, 23, 22, 23},
          torch::kInt32)
          .repeat({3, 1});
  EXPECT_TRUE(torch::equal(drafts.cpu(), expected_drafts));
  EXPECT_TRUE(torch::equal(positions.cpu(), expected_positions));
}

TEST(MusaOpsApiTest, TreeVerifyKeepsScoresAndEmbeddingsOnTheAcceptedBranch) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  struct TreeCase {
    int64_t width;
    std::vector<int64_t> positions;
    std::vector<int64_t> draft;
    std::vector<int64_t> target;
    std::vector<int64_t> branch_wins;
    std::vector<int64_t> expected_tokens;
    std::vector<int64_t> expected_target_rows;
  };
  const std::vector<TreeCase> cases = {
      {6,
       {10, 11, 12, 13, 11, 12},
       {20, 21, 22, 77, 78},
       {77, 31, 32, 33, 79, 80},
       {2},
       {77, 79, -1, -1, -1, -1},
       {0, 4, 2, 3, 4, 5}},
      {8,
       {10, 11, 12, 13, 14, 15, 12, 13},
       {20, 21, 22, 23, 24, 77, 78},
       {20, 77, 32, 33, 34, 35, 78, 79},
       {14},
       {20, 77, 78, 79, -1, -1, -1, -1},
       {0, 1, 6, 7, 4, 5, 6, 7}},
      {10,
       {10, 11, 12, 13, 14, 15, 11, 12, 12, 13,
        30, 31, 32, 33, 34, 35, 31, 32, 32, 33},
       {20, 21, 22, 23, 24, 77, 78, 88, 89, 40, 41, 42, 43, 44, 72, 73, 91, 92},
       {77, 31, 32, 33, 34, 35, 78, 79, 90, 91,
        40, 91, 52, 53, 54, 55, 73, 74, 93, 94},
       {3, 13},
       {77, 78, 79, -1, -1, -1, -1, -1, -1, -1,
        40, 91, 93, -1, -1, -1, -1, -1, -1, -1},
       {0, 6, 7, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 13, 14, 15, 16, 17, 18, 19}}};
  for (const TreeCase& example : cases) {
    SCOPED_TRACE(example.width);
    const int64_t batch = static_cast<int64_t>(example.branch_wins.size());
    const int64_t width = example.width;
    const torch::Tensor draft = torch::tensor(example.draft, torch::kInt64)
                                    .view({batch, width - 1})
                                    .to(device.unwrap());
    const torch::Tensor target = torch::tensor(example.target, torch::kInt64)
                                     .view({batch, width})
                                     .to(device.unwrap());
    const torch::Tensor positions =
        torch::tensor(example.positions, torch::kInt32)
            .repeat({3, 1})
            .to(device.unwrap());
    const torch::Tensor original =
        torch::arange(batch * width, torch::kFloat32).view({batch, width, 1});
    const torch::Tensor embeddings = original.to(device.unwrap());
    const torch::Tensor accepted = torch::empty_like(target);
    const torch::Tensor branch_wins = torch::empty({batch}, target.options());
    const torch::Tensor target_rows = torch::empty_like(target);
    musa::deepseek_v4_tree_2b_greedy_verify_tokens(draft,
                                                   target,
                                                   positions,
                                                   accepted,
                                                   branch_wins,
                                                   embeddings,
                                                   target_rows);

    const torch::Tensor expected_tokens =
        torch::tensor(example.expected_tokens, torch::kInt64)
            .view({batch, width});
    const torch::Tensor expected_rows =
        torch::tensor(example.expected_target_rows, torch::kInt64);
    EXPECT_TRUE(torch::equal(accepted.cpu(), expected_tokens));
    EXPECT_TRUE(torch::equal(
        branch_wins.cpu(), torch::tensor(example.branch_wins, torch::kInt64)));
    EXPECT_TRUE(torch::equal(target_rows.cpu().view({-1}), expected_rows));
    EXPECT_TRUE(torch::equal(embeddings.cpu().view({-1}),
                             expected_rows.to(torch::kFloat32)));
  }
}

TEST(MusaOpsApiTest, UngatedActivationPreservesOutputStorage) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  ActivationParams params;
  params.input = torch::tensor({{-2.0f, -0.5f, 0.0f, 1.0f}}, torch::kFloat32)
                     .to(device.unwrap());
  params.output = torch::empty_like(params.input);
  params.is_gated = false;
  params.act_mode = "silu";
  const torch::Tensor original = params.output;
  active(params);
  EXPECT_EQ(params.output.data_ptr(), original.data_ptr());
  EXPECT_TRUE(torch::allclose(original.cpu(), torch::silu(params.input.cpu())));
}

TEST(MusaOpsApiTest, NativeRmsNormPreservesGammaOffsetAndResidual) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  constexpr int64_t kHidden = 1024;
  constexpr double kEps = 1e-6;
  // Plain BF16, Gemma with/without residual, and Float vec8 residual loading.
  for (int32_t scenario = 0; scenario < 4; ++scenario) {
    const torch::ScalarType dtype =
        scenario == 2 ? torch::kFloat32 : torch::kBFloat16;
    const bool gamma_offset = scenario == 1 || scenario == 3;
    SCOPED_TRACE(torch::toString(dtype));
    const torch::Tensor input =
        torch::linspace(-1.5, 2.0, 2 * kHidden).reshape({2, kHidden}).to(dtype);
    const torch::Tensor residual = input.flip({1}).contiguous();
    const torch::Tensor weight = torch::linspace(-0.4, 0.4, kHidden).to(dtype);
    const double tolerance = dtype == torch::kFloat32 ? 1e-5 : 1e-2;
    FusedLayerNormParams params;
    params.input = input.to(device.unwrap());
    params.output = torch::empty_like(params.input);
    params.weight = weight.to(device.unwrap());
    params.eps = kEps;
    params.add_gamma_offset = gamma_offset;
    const torch::Tensor original_output = params.output;
    torch::Tensor sum = input.to(torch::kFloat32);
    if (scenario == 1 || scenario == 2) {
      params.residual = residual.to(device.unwrap());
      sum.add_(residual.to(torch::kFloat32));
    }
    fused_layernorm(params);
    const torch::Tensor gamma =
        weight.to(torch::kFloat32) + (gamma_offset ? 1.0 : 0.0);
    const torch::Tensor expected =
        (sum * torch::rsqrt(sum.square().mean(-1, true) + kEps) * gamma)
            .to(dtype);
    if (scenario == 0) {
      EXPECT_TRUE(torch::equal(params.output.cpu(), expected));
    } else {
      EXPECT_TRUE(
          torch::allclose(params.output.cpu(), expected, tolerance, tolerance));
    }
    if (scenario == 1 || scenario == 2) {
      EXPECT_TRUE(torch::equal(params.residual_out->cpu(), sum.to(dtype)));
    } else {
      EXPECT_EQ(params.output.data_ptr(), original_output.data_ptr());
      params.output = torch::Tensor();
      fused_layernorm(params);
      EXPECT_TRUE(torch::equal(params.output, original_output));
      EXPECT_FALSE(params.residual_out.has_value());
      EXPECT_TRUE(torch::equal(params.input.cpu(), input));
    }
  }
}

TEST(MusaOpsApiTest, LayerNormPreservesPreallocatedOutputs) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  FusedLayerNormParams params;
  params.input =
      torch::linspace(-1.0, 2.0, 256).reshape({4, 64}).to(device.unwrap());
  params.residual = params.input * 0.25;
  params.weight = torch::linspace(0.4, 1.2, 64).to(device.unwrap());
  params.beta = torch::linspace(-0.2, 0.2, 64).to(device.unwrap());
  params.output = torch::empty_like(params.input);
  params.residual_out = torch::empty_like(params.input);
  params.mode = "layernorm";
  params.eps = 1e-6;
  const torch::Tensor output = params.output;
  const torch::Tensor residual_out = params.residual_out.value();
  const torch::Tensor input = params.input.clone();
  const torch::Tensor residual = params.residual->clone();
  const torch::Tensor sum = input + residual;
  const torch::Tensor expected = torch::layer_norm(
      sum.cpu(), {64}, params.weight.cpu(), params.beta->cpu(), params.eps);
  fused_layernorm(params);
  EXPECT_EQ(params.output.data_ptr(), output.data_ptr());
  EXPECT_EQ(params.residual_out->data_ptr(), residual_out.data_ptr());
  EXPECT_TRUE(torch::allclose(params.output.cpu(), expected, 1e-5, 1e-5));
  EXPECT_TRUE(torch::equal(params.residual_out.value(), sum));
  EXPECT_TRUE(torch::equal(params.input, input));
  EXPECT_TRUE(torch::equal(params.residual.value(), residual));
  params.output = residual_out;
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(fused_layernorm(params), "must not share storage");
}

TEST(MusaOpsApiTest, Dsv41PagedScatterAndGatherGuardOutOfBoundsPageColumns) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  // !1175 #3854907: paged_scatter_commit must skip rows whose page_column is
  // outside [0, table_columns) instead of reading out-of-bounds table memory.
  torch::Tensor cache = torch::zeros(
      {2, 4, 8},
      torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap()));
  const torch::Tensor table =
      torch::tensor({{1, 0}}, torch::kInt32).to(device.unwrap());
  const torch::Tensor values = torch::arange(24, torch::kFloat32)
                                   .view({3, 8})
                                   .to(torch::kBFloat16)
                                   .to(device.unwrap());
  // Row 0 -> logical 1 (in-bounds, page_column=0 -> page 1, slot 1)
  // Row 1 -> logical 10 (OOB, page_column=2 >= 2 -> skipped)
  // Row 2 -> logical -4 (OOB, page_column=-1 < 0 -> skipped)
  const torch::Tensor rows =
      torch::tensor({1, 10, -4}, torch::kInt64).to(device.unwrap());
  musa::deepseek_v41_paged_scatter_commit(
      cache, table, values, rows, /*rows_ratio=*/1);

  torch::Tensor expected_cache = torch::zeros({2, 4, 8}, torch::kBFloat16);
  expected_cache.index_put_({1, 1}, values[0].cpu());
  EXPECT_TRUE(torch::equal(cache.cpu(), expected_cache));

  // !1175 #3854908: paged_gather must clamp visible[0] to [0, committed] and
  // zero-fill rows whose page_column >= table_columns.
  const torch::Tensor visible_overflow =
      torch::tensor({20}, torch::kInt64).to(device.unwrap());
  const torch::Tensor gathered = musa::deepseek_v41_paged_gather(
      cache, table, /*committed=*/10, visible_overflow, /*capacity=*/12);
  torch::Tensor expected_gathered = torch::zeros({12, 8}, torch::kBFloat16);
  expected_gathered.index_put_({1}, values[0].cpu());
  EXPECT_TRUE(torch::equal(gathered.cpu(), expected_gathered));
}

TEST(MusaOpsApiTest,
     Dsv41PairPoolSupportsBlockSize128AndRejectsInvalidMultiples) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  // !1175 #3854912: production SWA page span is 128 while trailing ring state
  // has 32 rows; multiples of 32 succeed and non-multiples fail CHECK.
  const torch::Tensor values = torch::tensor({0.37890625f, -3.76953125f})
                                   .view({2, 1})
                                   .repeat({1, 128})
                                   .to(device.unwrap());
  const torch::Tensor scores = torch::tensor({0.0f, -0.69314718056f})
                                   .view({2, 1})
                                   .repeat({1, 128})
                                   .to(device.unwrap());
  const torch::Tensor table =
      torch::zeros({1, 2}, values.options().dtype(torch::kInt32));
  torch::Tensor value_state = torch::zeros({2, 32, 128}, values.options());
  torch::Tensor score_state = torch::zeros_like(value_state);
  const auto [pooled, starts] =
      musa::deepseek_v41_pair_pool(values,
                                   scores,
                                   table,
                                   value_state,
                                   score_state,
                                   /*start=*/0,
                                   /*block_size=*/128);
  EXPECT_EQ(starts.cpu().item<int64_t>(), 0);
  EXPECT_EQ(pooled.cpu().index({0, 0}).item<float>(), -1.0078125f);

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(musa::deepseek_v41_pair_pool(values,
                                            scores,
                                            table,
                                            value_state,
                                            score_state,
                                            /*start=*/0,
                                            /*block_size=*/48),
               "kCompressStateRows");
}

TEST(MusaOpsApiTest, Dsv41GateTopkHandlesNonInt64InputIdsAndStridedVisionBias) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  const auto float_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(device.unwrap());
  torch::Tensor logits = torch::zeros({3, 16}, float_opts);
  logits.index_put_({torch::indexing::Slice(), 0}, 3.0f);
  logits.index_put_({torch::indexing::Slice(), 1}, 2.0f);
  torch::Tensor bias = torch::zeros({16}, float_opts);

  torch::Tensor vision_bias_backing = torch::zeros({16, 2}, float_opts);
  vision_bias_backing.index_put_({12, 0}, 10.0f);
  vision_bias_backing.index_put_({13, 0}, 9.0f);
  const torch::Tensor strided_vision_bias = vision_bias_backing.select(1, 0);
  ASSERT_FALSE(strided_vision_bias.is_contiguous());

  const torch::Tensor strided_int32_ids =
      torch::tensor({99, 0, 7, 0, 99, 0}, torch::kInt32)
          .to(device.unwrap())
          .slice(0, 0, 6, 2);
  ASSERT_FALSE(strided_int32_ids.is_contiguous());

  const auto [weights, ids] =
      musa::deepseek_v41_gate_topk(logits,
                                   bias,
                                   /*topk=*/2,
                                   /*normalize=*/false,
                                   /*scale=*/1.0,
                                   strided_vision_bias,
                                   strided_int32_ids,
                                   /*image_token_id=*/99);
  const auto [ref_weights, ref_ids] = musa::deepseek_v41_gate_topk(
      logits,
      bias,
      /*topk=*/2,
      /*normalize=*/false,
      /*scale=*/1.0,
      strided_vision_bias.contiguous(),
      strided_int32_ids.to(torch::kInt64).contiguous(),
      /*image_token_id=*/99);
  EXPECT_TRUE(torch::equal(ids.cpu(), ref_ids.cpu()));
  EXPECT_TRUE(torch::allclose(weights.cpu(), ref_weights.cpu()));
  const torch::Tensor ids_cpu = ids.cpu();
  EXPECT_EQ(ids_cpu.index({0, 0}).item<int64_t>(), 12);
  EXPECT_EQ(ids_cpu.index({0, 1}).item<int64_t>(), 13);
  EXPECT_EQ(ids_cpu.index({1, 0}).item<int64_t>(), 0);
  EXPECT_EQ(ids_cpu.index({1, 1}).item<int64_t>(), 1);
  EXPECT_EQ(ids_cpu.index({2, 0}).item<int64_t>(), 12);
  EXPECT_EQ(ids_cpu.index({2, 1}).item<int64_t>(), 13);
}

TEST(MusaOpsApiTest,
     Dsv41SwaPackedLateAndV13IndexerGuardContiguityAndAlignment) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  const auto bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device.unwrap());
  // Odd element storage_offset yields a contiguous BF16 view that is NOT
  // 16-byte aligned, exercising the scalar fallback when (channels & 7) == 0.
  torch::Tensor cache_backing = torch::zeros({1 + 2 * 4 * 16}, bf16_opts);
  torch::Tensor unaligned_cache =
      cache_backing.narrow(0, 1, 2 * 4 * 16).view({2, 4, 16});
  ASSERT_TRUE(unaligned_cache.is_contiguous());
  ASSERT_NE(reinterpret_cast<uintptr_t>(unaligned_cache.data_ptr()) & 15u, 0u);

  torch::Tensor current_kv = torch::arange(2 * 16, torch::kFloat32)
                                 .view({2, 16})
                                 .to(torch::kBFloat16)
                                 .to(device.unwrap());
  const torch::Tensor swa_table =
      torch::tensor({{0, 1}}, torch::kInt32).to(device.unwrap());
  musa::deepseek_v41_swa_packed_late_commit(unaligned_cache,
                                            current_kv,
                                            swa_table,
                                            /*t_starts=*/{0},
                                            /*t_lens=*/{2},
                                            /*kv_lens=*/{2});
  EXPECT_TRUE(torch::equal(
      unaligned_cache.index({0, torch::indexing::Slice(0, 2)}).cpu(),
      current_kv.cpu()));

  const auto [rows, picks] =
      musa::deepseek_v41_swa_packed_late_read(unaligned_cache,
                                              current_kv,
                                              swa_table,
                                              /*t_starts=*/{0},
                                              /*t_lens=*/{2},
                                              /*kv_lens=*/{4},
                                              /*w_floors=*/{0},
                                              /*window=*/2);
  EXPECT_EQ(rows.size(0), 4);
  EXPECT_TRUE(torch::equal(rows.index({torch::indexing::Slice(0, 2)}).cpu(),
                           current_kv.cpu()));
  EXPECT_TRUE(torch::equal(rows.index({torch::indexing::Slice(2, 4)}).cpu(),
                           current_kv.cpu()));
  EXPECT_EQ(picks.size(0), 2);

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  torch::Tensor non_contig_cache =
      torch::zeros({2, 16, 4}, bf16_opts).transpose(1, 2);
  ASSERT_FALSE(non_contig_cache.is_contiguous());
  EXPECT_DEATH(musa::deepseek_v41_swa_packed_late_read(non_contig_cache,
                                                       current_kv,
                                                       swa_table,
                                                       /*t_starts=*/{0},
                                                       /*t_lens=*/{2},
                                                       /*kv_lens=*/{2},
                                                       /*w_floors=*/{0},
                                                       /*window=*/2),
               "is_contiguous");

  const torch::Tensor query = torch::zeros({1, 32, 128}, bf16_opts);
  const torch::Tensor non_contig_idx_cache =
      torch::zeros({1, 128, 8}, bf16_opts).transpose(1, 2);
  const torch::Tensor idx_table =
      torch::zeros({1}, torch::kInt32).to(device.unwrap());
  const torch::Tensor head_weights =
      torch::ones({1, 32}, torch::kFloat32).to(device.unwrap());
  const torch::Tensor position =
      torch::zeros({1}, torch::kInt32).to(device.unwrap());
  ASSERT_FALSE(non_contig_idx_cache.is_contiguous());
  EXPECT_DEATH(musa::v13_indexer_score_paged_q1_bf16(query,
                                                     non_contig_idx_cache,
                                                     idx_table,
                                                     head_weights,
                                                     position,
                                                     /*committed=*/8,
                                                     /*ratio=*/1),
               "is_contiguous");
}

TEST(MusaOpsApiTest, Dsv41CustomArOpenMemHandleRejectsInvalidHandleTensor) {
  xllm::register_dsv41_custom_all_reduce_kernel();
  auto op = c10::Dispatcher::singleton()
                .findSchemaOrThrow("_C_dsv41_custom_ar::open_mem_handle", "")
                .typed<int64_t(torch::Tensor&)>();

  GTEST_FLAG_SET(death_test_style, "threadsafe");
  torch::Tensor short_handle = torch::zeros({8}, torch::kByte);
  EXPECT_DEATH(op.call(short_handle), "byte size mismatch");

  torch::Tensor strided_handle =
      torch::zeros({64, 2}, torch::kByte).select(1, 0);
  ASSERT_FALSE(strided_handle.is_contiguous());
  EXPECT_DEATH(op.call(strided_handle), "must be contiguous");
}

}  // namespace
}  // namespace xllm::kernel
