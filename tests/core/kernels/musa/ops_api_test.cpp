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

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/sampling/sampling_params.h"
#include "core/kernels/musa/deepseek_v41/dsa_rope.h"
#include "core/kernels/musa/deepseek_v41/engram_gather.h"
#include "core/kernels/musa/deepseek_v41/indexer_score.h"
#include "core/kernels/musa/deepseek_v41/indexer_topk.h"
#include "core/kernels/musa/deepseek_v41/kernels.h"
#include "core/kernels/musa/deepseek_v41/ops_api.h"
#include "core/kernels/musa/deepseek_v41/paged_index.h"
#include "core/kernels/musa/deepseek_v41/pair_pool.h"
#include "core/kernels/musa/deepseek_v41/swa_decode_read.h"
#include "core/kernels/musa/deepseek_v41/w4a8.h"
#include "core/kernels/musa/musa_aot_config.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_ops_library.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "torch_musa/csrc/aten/musa/MUSAGraph.h"

namespace xllm {
void register_dsv41_custom_all_reduce_kernel();
}  // namespace xllm

namespace xllm::kernel {
namespace {

TEST(MusaOpsApiTest, Qwen4QsaPreservesScoreAndLogicalOrder) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto dev = device.unwrap();
  const auto indices = torch::TensorOptions().dtype(torch::kInt32).device(dev);
  constexpr int64_t kTopK = 512;
  // Check that both shared scores and global scratch rank 64 above 4.21875.
  for (const int64_t cols : {1024, 12289}) {
    SCOPED_TRACE(cols);
    // Ties at the cutoff must prefer earlier groups across tiles.
    constexpr int64_t kHigher = 300;
    auto scores = torch::full({2, cols}, 4.21875, torch::kBFloat16);
    scores[0].narrow(0, cols - kTopK, kTopK).fill_(64.0);
    scores[1].narrow(0, cols - kHigher, kHigher).fill_(64.0);
    const auto pages =
        torch::arange((cols + 31) / 32, torch::kInt32).repeat({2, 1}).to(dev);
    auto scratch = torch::empty({2, cols}, indices.dtype(torch::kFloat32));
    const auto groups = torch::arange(cols, torch::kInt32);
    const auto expected =
        torch::stack({groups.narrow(0, cols - kTopK, kTopK),
                      torch::cat({groups.narrow(0, 0, kTopK - kHigher),
                                  groups.narrow(0, cols - kHigher, kHigher)})});
    // The two FP32 values round to the same BF16 value. Selecting by
    // their upper bits alone would choose the earliest groups in both rows.
    const auto precise = torch::where(scores.eq(64), 1.00001f, 1.0f);
    for (const auto& input : {scores, precise}) {
      for (const bool compact : {false, true}) {
        const int64_t width = compact ? kTopK + 1 : kTopK * 4 + 3;
        auto slots = torch::empty({2, width}, indices);
        musa::qwen4_qsa_mqa_topk_map_slots(input.to(dev),
                                           scratch,
                                           torch::zeros({2}, indices),
                                           pages,
                                           torch::full({2}, cols * 4, indices),
                                           torch::full({2}, cols, indices),
                                           std::nullopt,
                                           slots,
                                           /*page_size=*/128,
                                           /*ratio=*/4);
        const auto result = slots.cpu();
        if (compact) {
          EXPECT_TRUE(
              torch::equal(result.narrow(1, 0, kTopK), expected * 4 + 3));
          EXPECT_TRUE(result.select(1, kTopK).eq(-1).all().item<bool>());
        } else {
          const auto tokens =
              expected.unsqueeze(-1) * 4 + torch::arange(4, torch::kInt32);
          EXPECT_TRUE(
              torch::equal(result.narrow(1, 0, kTopK * 4), tokens.flatten(1)));
          EXPECT_TRUE(result.narrow(1, kTopK * 4, 3).eq(-1).all().item<bool>());
        }
      }
    }
  }

  const auto bf16 = indices.dtype(torch::kBFloat16);
  // All scores tie. Reversing physical pages distinguishes logical order
  // from address order, and the third row ends in a partial group.
  const auto pages = torch::arange(192, torch::kInt32).flip({0});
  const auto [blocks, masks, tiles] = musa::qwen4_qsa_select_decode(
      torch::zeros({3, 4, 128}, bf16),
      torch::zeros({192, 128, 1, 128}, bf16),
      pages.repeat({3, 1}).to(dev),
      torch::tensor({24000, 24000, 24001}, indices),
      torch::full({3}, 6000, indices),
      /*group_size=*/3);
  const auto logical = torch::arange(512, torch::kInt32) * 4 + 3;
  const auto expected =
      pages.index_select(0, logical.floor_divide(128).to(torch::kLong)) * 128 +
      logical.remainder(128);
  EXPECT_EQ(tiles.cpu()[0].item<int32_t>(), 33);
  EXPECT_TRUE(torch::equal(blocks.cpu()[0].narrow(0, 0, 512), expected));
  EXPECT_TRUE(masks.cpu()[0].narrow(0, 0, 512).eq(7).all().item<bool>());
  EXPECT_EQ(blocks.cpu()[0][512].item<int32_t>(), 4 * 128 + 64);
  EXPECT_EQ(masks.cpu()[0][512].item<int32_t>(), 4);
}

TEST(MusaOpsApiTest, Qwen4FusedVerifyMatchesSingleRequest) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto dev = device.unwrap();
  const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
  const auto fp32 = bf16.dtype(torch::kFloat32);
  constexpr int64_t kRows = 15;
  const auto streams = torch::randn({kRows, 8192}, bf16);
  const auto hc_down = torch::randn({264, 8192}, bf16) * 0.01;
  const auto hc_up = torch::randn({8192, 256}, bf16) * 0.01;
  const auto logits = torch::randn({kRows, 16}, bf16);
  const auto gate_up =
      torch::randn({16, 1024, 2048}, bf16).to(torch::kFloat8_e4m3fn);
  const auto down =
      torch::randn({16, 2048, 512}, bf16).to(torch::kFloat8_e4m3fn);
  const auto gate_scale = torch::full({16, 8, 16}, 0.02, fp32);
  const auto down_scale = torch::full({16, 16, 4}, 0.02, fp32);
  const auto shared = torch::randn({kRows, 512}, bf16);
  const auto shared_down = torch::randn({2048, 512}, bf16) * 0.02;
  const auto shared_gate = torch::randn({kRows, 1}, bf16);

  auto verify = [&](int64_t start, int64_t rows) {
    const auto inputs = streams.narrow(0, start, rows);
    const auto [low, inject] =
        musa::qwen4_hc_down_silu_inject(inputs, hc_down, 256, 4, 4);
    const auto mixed = musa::qwen4_hc_up_gate_mix(low, hc_up, inputs, 4);
    return musa::qwen4_moe_decode_fused(mixed,
                                        logits.narrow(0, start, rows),
                                        gate_up,
                                        gate_scale,
                                        down,
                                        down_scale,
                                        shared.narrow(0, start, rows),
                                        shared_down,
                                        shared_gate.narrow(0, start, rows));
  };
  // K=2 verifies three rows per request across partial and full 12-row tiles.
  const auto full = verify(0, kRows).cpu();
  ASSERT_TRUE(torch::isfinite(full).all().item<bool>());
  EXPECT_TRUE(torch::equal(full.narrow(0, 0, 12), verify(0, 12).cpu()));
  for (int64_t row = 0; row < kRows; row += 3) {
    EXPECT_TRUE(torch::equal(full.narrow(0, row, 3), verify(row, 3).cpu()));
  }

  // A cyclic shift distinguishes sorted positions from the inverse mapping.
  const auto experts = torch::randn({kRows * 8, 2048}, bf16);
  const auto positions =
      torch::arange(kRows * 8, bf16.dtype(torch::kInt)).roll({1});
  const auto weights = torch::randn({kRows, 8}, fp32).softmax(1);
  const auto residual = streams.view({kRows, 4, 2048});
  const auto shared_out = torch::randn({kRows, 2048}, bf16);
  const auto norm = torch::randn({4, 2048}, bf16);
  const auto routed = musa::moe_combine_result_indexed(
      experts, positions, weights, kRows, 8, shared_out, shared_gate);
  const auto [ref_mixed, ref_normed] = musa::qwen4_hc_combine_and_norm(
      residual, routed, std::nullopt, norm, 1e-6);
  const auto [mixed, normed] = musa::qwen4_moe_combine_and_hc_norm(experts,
                                                                   positions,
                                                                   weights,
                                                                   shared_out,
                                                                   shared_gate,
                                                                   residual,
                                                                   std::nullopt,
                                                                   norm,
                                                                   1e-6);
  EXPECT_TRUE(torch::equal(mixed, ref_mixed));
  EXPECT_TRUE(torch::equal(normed, ref_normed));

  // Only the last valid slot is writable. Negative slots are padding.
  const auto state = torch::zeros({2, 257, 4}, bf16);
  const auto input = torch::ones({2, 257, 2}, bf16);
  auto output = torch::full_like(input, -1);
  musa::causal_conv1d_mtp_verify_direct(
      input,
      torch::ones({257, 4}, bf16),
      state,
      torch::tensor({1, -1}, torch::kInt32).to(dev),
      torch::ones({2}, bf16.dtype(torch::kInt32)),
      output);
  EXPECT_TRUE(output[0].gt(0).all().item<bool>());
  EXPECT_TRUE(output[1].eq(0).all().item<bool>());
  EXPECT_TRUE(state[1].narrow(1, 2, 2).eq(1).all().item<bool>());
  EXPECT_TRUE(state[0].eq(0).all().item<bool>());
}

TEST(MusaOpsApiTest, TopKTopPPreservesPenaltyRoundingAndTokenOrder) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device musa_device(/*device_index=*/0);
  musa_device.set_device();
  musa_device.init_device_context();
  const auto device = musa_device.unwrap();
  // Rounding only once after both penalties flips the top token in each case.
  for (const auto dtype : {torch::kBFloat16, torch::kFloat16}) {
    const bool bf16 = dtype == torch::kBFloat16;
    auto row = bf16 ? torch::tensor({{0.5078125F, -0.10302734375F}})
                    : torch::tensor({{0.1484375F, -0.496337890625F}});
    auto logits = row.to(device, dtype);
    SamplingPenalties penalties;
    penalties.unique_token_ids = torch::zeros({1, 1}, torch::kLong).to(device);
    penalties.unique_token_counts =
        torch::tensor({{3}}, torch::kInt).to(device);
    penalties.frequency_penalties = torch::full({1}, 0.1F, logits.options());
    penalties.presence_penalties = torch::full({1}, 0.3F, logits.options());
    penalties.repetition_penalties = torch::full({1}, 1.1F, logits.options());
    ASSERT_TRUE(apply_sampling_penalties(logits, penalties));
    EXPECT_EQ(logits.argmax().item<int64_t>(), bf16 ? 1 : 0);
  }
  // Guard columns detect writes through the bitonic padding sentinel.
  constexpr float kMasked = -std::numeric_limits<float>::infinity();
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  auto guarded = torch::tensor({{0.F, -1.F, kNan, kMasked, 9.F},
                                {0.F, kNan, 1.F, kMasked, 9.F}})
                     .to(device);
  TopKPParams joint{.logits = guarded.narrow(1, 0, 4),
                    .top_k = torch::tensor({3, 3}, torch::kLong).to(device),
                    .top_p = torch::tensor({0.5F, 0.1F}).to(device)};
  apply_top_k_top_p(joint);
  EXPECT_TRUE(
      torch::equal(guarded.cpu(),
                   torch::tensor({{0.F, kMasked, kMasked, kMasked, 9.F},
                                  {kMasked, kMasked, 1.F, kMasked, 9.F}})));

  auto tail = torch::full({1, 12}, kMasked);
  tail[0][0] = 0.F;
  tail[0].narrow(0, 1, 3).fill_(-17.5F);
  tail[0].narrow(0, 4, 4).fill_(-18.25F);
  TopKPParams near_one{
      .logits = tail.to(device),
      .top_k = torch::tensor({8}, torch::kLong).to(device),
      .top_p = torch::tensor({std::nextafter(1.F, 0.F)}).to(device)};
  apply_top_k_top_p(near_one);
  tail[0].narrow(0, 4, 4).fill_(kMasked);
  EXPECT_TRUE(torch::equal(near_one.logits.cpu(), tail));

  auto overflow = torch::zeros({1, 8192}, torch::kHalf);
  overflow[0][0] = 8.F;
  overflow[0][1] = 1.F;
  TopKPParams cold{.logits = overflow.to(device),
                   .temperatures = torch::tensor({0.0001F}).to(device),
                   .top_k = torch::ones({1}, torch::kLong).to(device)};
  apply_top_k_top_p(cold);
  EXPECT_TRUE(torch::equal(torch::isneginf(cold.logits.cpu()).flatten(),
                           torch::arange(8192) > 0));
  EXPECT_TRUE(torch::isposinf(cold.logits.cpu()[0][0]).item<bool>());

  // One token holds exactly half of the probability. The next coarse
  // bucket must contribute its first token even at equality.
  const auto scores = torch::zeros({5, 8192});
  scores[0].fill_(-std::numeric_limits<float>::infinity());
  scores[0][0] = 0.F;
  scores[0].narrow(0, 1, 4).fill_(-std::log(4.F));
  // The same equality inside one coarse bucket forces radix refinement.
  scores[4].narrow(0, 2048, 4096).fill_(-std::log(2.F));
  scores[4]
      .narrow(0, 6144, 2048)
      .fill_(-std::numeric_limits<float>::infinity());
  const auto top_k =
      torch::tensor({-1, 35, 1024, -1, -1}, torch::kLong).to(device);
  const auto top_p = torch::tensor({0.5F, 1.F, 0.5F, 0.5F, 0.5F}).to(device);
  const auto counts = torch::tensor({2, 35, 513, 4097, 2049}).unsqueeze(1);
  const auto mask = torch::arange(8192).unsqueeze(0) < counts;
  // Cover sharded and unaligned single-block paths with identical ties.
  for (int64_t offset : {0, 1}) {
    auto buffer = torch::empty({scores.size(0), 8192 + offset},
                               scores.options().device(device));
    auto view = buffer.narrow(1, offset, 8192);
    view.copy_(scores);
    TopKPParams params{.logits = view, .top_k = top_k, .top_p = top_p};
    apply_top_k_top_p(params);
    EXPECT_TRUE(torch::equal(torch::isfinite(view.cpu()), mask));
  }
  auto tied =
      torch::full({1, 32768},
                  -1.F,
                  scores.options().device(device).dtype(torch::kBFloat16));
  TopKPParams params{.logits = tied, .top_p = top_p.narrow(0, 0, 1)};
  apply_top_k_top_p(params);
  EXPECT_TRUE(torch::equal(torch::isfinite(tied.cpu()).squeeze(0),
                           torch::arange(32768) <= 16384));
}

TEST(MusaOpsApiTest, Dsv41BuiltinSqmmaAndIndexerAotMatchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto dev = device.unwrap();
  for (const auto* uri : {musa::aot::kDsv41W4a8MaskedGemmUri,
                          musa::aot::kDsv41W4a8MaskedGuSwigluUri,
                          musa::aot::kDsv41W4a8RaggedGuSwigluUri,
                          musa::aot::kDsv41W4a8RaggedDnUri,
                          musa::aot::kDsv41Fp8MqaLogitsOutUri,
                          musa::aot::kDsv41Bf16PagedMqaUri,
                          musa::aot::kDsv41Bf16SqmmaGateUri,
                          musa::aot::kDsv41Bf16SqmmaQbRopeUri,
                          musa::aot::kDsv41Bf16SqmmaWoaUri,
                          musa::aot::kDsv41Bf16SqmmaObUri,
                          musa::aot::kDsv41Bf16SqmmaQkvaNormRopeUri}) {
    ASSERT_TRUE(musa::is_musa_operator_built(uri)) << uri;
  }
  torch::manual_seed(20261221);
  const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16);
  const auto pos = torch::arange(16, torch::kInt32).to(dev);
  auto table_cpu = torch::zeros({32, 64}, torch::kFloat32);
  table_cpu.narrow(1, 32, 32).fill_(1.0);
  const auto table = table_cpu.to(dev);

  // Different bias order for image and text exercises int32 IDs and both paths.
  auto gx_cpu = torch::zeros({16, 5120}, bf16);
  for (const int64_t col : {0, 1280, 2560, 3840}) {
    gx_cpu.select(1, col).fill_(1.0);
  }
  const auto gx = gx_cpu.to(dev);
  const auto ids = torch::arange(16, torch::kInt32).remainder(2).to(dev);
  for (const int64_t n : {384, 128}) {
    SCOPED_TRACE(n);
    const int64_t k = n == 384 ? 6 : 3;
    auto gate_weight = torch::zeros({n, 5120}, bf16);
    for (const int64_t col : {0, 1280, 2560, 3840}) {
      gate_weight.select(1, col).copy_(
          (torch::arange(n, torch::kFloat32) / n * 0.125).to(torch::kBFloat16));
    }
    const auto w = gate_weight.to(dev);
    const auto scores =
        torch::log1p(torch::exp(torch::linear(gx_cpu.to(torch::kFloat32),
                                              gate_weight.to(torch::kFloat32))))
            .sqrt();
    const auto bias_cpu = torch::arange(n, torch::kFloat32) * 0.25;
    const auto vision_cpu = bias_cpu.flip({0}).contiguous();
    const auto result =
        n == 384 ? musa::v13_w6k_wmma_gate_topk6_vbias_bf16(gx,
                                                            w,
                                                            bias_cpu.to(dev),
                                                            vision_cpu.to(dev),
                                                            ids,
                                                            1,
                                                            true,
                                                            1.0)
                 : musa::v13_w6l_wmma_gate_topk3_vbias_bf16(gx,
                                                            w,
                                                            bias_cpu.to(dev),
                                                            vision_cpu.to(dev),
                                                            ids,
                                                            1,
                                                            true,
                                                            1.0);
    const auto indices = std::get<1>(result).cpu();
    const auto weights = std::get<0>(result).cpu();
    for (int64_t row = 0; row < 16; ++row) {
      const auto ranked =
          (scores[row] + (row % 2 ? vision_cpu : bias_cpu)).topk(k + 1);
      const auto ranked_values = std::get<0>(ranked);
      ASSERT_GT((ranked_values[k - 1] - ranked_values[k]).item<float>(), 0.2f);
      const auto expected = std::get<1>(ranked).narrow(0, 0, k);
      EXPECT_TRUE(torch::equal(indices[row], expected));
      const auto selected = scores[row].index_select(0, expected);
      EXPECT_TRUE(
          torch::allclose(weights[row], selected / selected.sum(), 1e-4, 1e-4));
    }
  }

  const auto x_cpu = (torch::randn({16, 512}) * 0.1).to(torch::kBFloat16);
  const auto w_cpu = (torch::randn({512, 512}) * 0.1).to(torch::kBFloat16);
  const auto x = x_cpu.to(dev);
  const auto w = w_cpu.to(dev);
  const auto ref =
      torch::linear(x_cpu.to(torch::kFloat32), w_cpu.to(torch::kFloat32));
  for (const auto& got : {musa::v13_w9s_sqmma_idx_qb_bf16(x, w),
                          musa::v13_w9t_sqmma_woa_bf16(x, w),
                          musa::v13_w9t_sqmma_ob_bf16(x, w)}) {
    EXPECT_TRUE(
        torch::allclose(got.cpu().to(torch::kFloat32), ref, 0.03, 0.03));
  }
  const auto qw_cpu = (torch::randn({4096, 512}) * 0.1).to(torch::kBFloat16);
  const auto qr =
      musa::v13_w9q_sqmma_qb_rope_m16(x, qw_cpu.to(dev), pos, table);
  ASSERT_EQ(qr.sizes(), torch::IntArrayRef({16, 8, 512}));
  auto qr_ref =
      torch::linear(x_cpu.to(torch::kFloat32), qw_cpu.to(torch::kFloat32))
          .view({16, 8, 512});
  const auto qr_tail = qr_ref.narrow(2, 448, 64).clone();
  qr_ref.narrow(2, 448, 64)
      .copy_(torch::stack(
                 {-qr_tail.slice(2, 1, 64, 2), qr_tail.slice(2, 0, 64, 2)}, -1)
                 .flatten(-2));
  EXPECT_TRUE(
      torch::allclose(qr.cpu().to(torch::kFloat32), qr_ref, 0.03, 0.03));

  const auto norm = torch::ones({256}, bf16).to(dev);
  const auto qkv = musa::v13_w9t_sqmma_qkva_norm_rope_bf16(
      x, w, norm, norm, pos, table, 256, 1e-6);
  const auto qkv_ref = ref.to(torch::kBFloat16).to(torch::kFloat32);
  for (int64_t i = 0; i < 2; ++i) {
    const auto segment = qkv_ref.narrow(1, i * 256, 256);
    auto expected =
        segment * torch::rsqrt(segment.square().mean(1, true) + 1e-6);
    if (i == 1) {
      const auto tail = expected.narrow(1, 192, 64).clone();
      expected.narrow(1, 192, 64)
          .copy_(torch::stack(
                     {-tail.slice(1, 1, 64, 2), tail.slice(1, 0, 64, 2)}, -1)
                     .flatten(-2));
    }
    const auto actual = i == 0 ? std::get<0>(qkv) : std::get<1>(qkv);
    EXPECT_TRUE(torch::allclose(
        actual.cpu().to(torch::kFloat32), expected, 0.04, 0.04));
  }

  const auto query_cpu =
      (torch::randn({24, 32, 128}) * 0.2).to(torch::kBFloat16);
  const auto keys_cpu = (torch::randn({256, 128}) * 0.2).to(torch::kBFloat16);
  const auto hw_cpu = torch::rand({24, 32}).to(torch::kBFloat16);
  const auto positions = torch::full({16}, 191, torch::kInt32).to(dev);
  const auto score = musa::deepseek_v41_indexer_score(
                         query_cpu.narrow(0, 0, 16).contiguous().to(dev),
                         keys_cpu.to(dev),
                         hw_cpu.narrow(0, 0, 16).contiguous().to(dev),
                         positions,
                         192,
                         1,
                         "")
                         .cpu();
  const auto ref_scores =
      (torch::relu(
           torch::matmul(query_cpu.narrow(0, 0, 16).to(torch::kFloat32),
                         keys_cpu.narrow(0, 0, 192).to(torch::kFloat32).t())) *
       hw_cpu.narrow(0, 0, 16).to(torch::kFloat32).unsqueeze(-1))
          .sum(1);
  EXPECT_TRUE(torch::allclose(score.narrow(1, 0, 192), ref_scores, 0.12, 0.12));
  EXPECT_TRUE(torch::isneginf(score.narrow(1, 192, 64)).all().item<bool>());

  const auto cache = keys_cpu.view({4, 64, 128}).to(dev);
  const auto blocks = torch::tensor({{0, 1}, {2, 3}}, torch::kInt32).to(dev);
  for (const int64_t per_req : {1, 2, 12}) {
    SCOPED_TRACE(per_req);
    const int64_t rows = per_req * 2;
    const auto actual = musa::deepseek_v41_sqmma_indexer_score_paged(
                            query_cpu.narrow(0, 0, rows).contiguous().to(dev),
                            cache,
                            blocks,
                            hw_cpu.narrow(0, 0, rows).contiguous().to(dev),
                            torch::full({rows}, 127, torch::kInt32).to(dev),
                            128,
                            1,
                            {},
                            2)
                            .cpu();
    ASSERT_EQ(actual.sizes(), torch::IntArrayRef({rows, 128}));
    for (int64_t row = 0; row < rows; ++row) {
      const auto key =
          keys_cpu.narrow(0, (row / per_req) * 128, 128).to(torch::kFloat32);
      const auto expected =
          (torch::relu(torch::mm(query_cpu[row].to(torch::kFloat32), key.t())) *
           hw_cpu[row].to(torch::kFloat32).unsqueeze(-1))
              .sum(0);
      EXPECT_TRUE(torch::allclose(actual[row], expected, 0.04, 0.04));
    }
  }
}

TEST(MusaOpsApiTest, Dsv41BuiltinW4a8MaskedAndRaggedAotMatchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto dev = device.unwrap();
  // Both nibbles encode signed INT4, with alternating expert signs.
  const auto make_weight = [&](int64_t groups, int64_t n, int64_t k) {
    auto packed = torch::full({groups, n, k / 2}, 17, torch::kInt8);
    for (int64_t e = 1; e < groups; e += 2) {
      packed.select(0, e).fill_(-1);
    }
    return packed.to(dev);
  };
  const auto make_scales = [&](int64_t groups, int64_t n, int64_t k) {
    return torch::arange(1, groups + 1, torch::kFloat32)
        .view({groups, 1, 1})
        .expand({groups, n, k / 128})
        .contiguous()
        .to(torch::kBFloat16)
        .to(dev);
  };
  const auto dequant_dot = [](const torch::Tensor& activation,
                              const torch::Tensor& activation_scale,
                              const torch::Tensor& packed_weight,
                              const torch::Tensor& weight_scale) {
    const auto raw = packed_weight.cpu().contiguous().view(torch::kUInt8);
    const auto low = torch::bitwise_and(raw, 15).to(torch::kInt32);
    const auto high = torch::bitwise_right_shift(raw, 4).to(torch::kInt32);
    const auto code = torch::stack({low, high}, -1).flatten();
    const auto signed_code =
        torch::where(code.ge(8), code - 16, code).to(torch::kFloat32);
    const auto expanded_scale =
        weight_scale.cpu().to(torch::kFloat32).repeat_interleave(128);
    return (activation.cpu().to(torch::kFloat32) *
            activation_scale.cpu().to(torch::kFloat32) * signed_code *
            expanded_scale)
        .sum()
        .item<float>();
  };
  const auto fp8 = torch::kFloat8_e4m3fn;
  for (const int64_t cap : {32, 64}) {
    for (const int64_t mode : {0, 1, 2}) {
      SCOPED_TRACE(cap);
      SCOPED_TRACE(mode);
      for (const bool gate : {false, true}) {
        const int64_t k = gate ? 5120 : 512;
        const int64_t n = gate ? 1024 : 5120;
        const auto input =
            torch::full({48, cap, k}, 0.0078125f).to(fp8).to(dev);
        const auto scale =
            torch::full({48, cap, 1}, 0.5f, torch::kFloat32).to(dev);
        const auto counts = torch::ones({48}, torch::kInt32).to(dev);
        const auto weight = make_weight(48, n, k);
        const auto ws = make_scales(48, n, k);
        const auto out =
            musa::deepseek_v41_w4a8_masked_gemm(
                input, scale, weight, ws, counts, "", true, true, mode)
                .cpu()
                .to(torch::kFloat32);
        for (int64_t e = 0; e < 48; ++e) {
          const float expected =
              dequant_dot(input[e][0], scale[e][0], weight[e][0], ws[e][0]);
          EXPECT_TRUE(torch::allclose(
              out[e][0], torch::full({n}, expected), 0.02, 0.02));
        }
      }
      const auto input =
          torch::full({48, cap, 512}, 0.001953125f).to(fp8).to(dev);
      const auto scale =
          torch::full({48, cap, 1}, 0.5f, torch::kFloat32).to(dev);
      const auto counts = torch::ones({48}, torch::kInt32).to(dev);
      const auto weight = make_weight(48, 512, 512);
      const auto ws = make_scales(48, 512, 512);
      const auto result = musa::deepseek_v41_w4a8_masked_gemm_swiglu_fp8(
          input, scale, weight, ws, counts, 64.0, 1.0, mode);
      ASSERT_TRUE(result.has_value());
      const auto out = result->first.cpu().to(torch::kFloat32);
      for (int64_t e = 0; e < 48; ++e) {
        const float v =
            dequant_dot(input[e][0], scale[e][0], weight[e][0], ws[e][0]);
        const float expected = v * v / (1.0f + std::exp(-v));
        EXPECT_TRUE(
            torch::allclose(out[e][0],
                            torch::full({256}, std::min(expected, 448.0f)),
                            0.08,
                            0.15));
      }
    }
  }
  for (const int64_t alignment : {16, 32}) {
    for (const bool dynamic : {false, true}) {
      if (alignment == 32 && !dynamic) {
        continue;
      }
      SCOPED_TRACE(alignment);
      SCOPED_TRACE(dynamic);
      const auto labels_cpu = torch::arange(64 / alignment, torch::kInt32)
                                  .repeat_interleave(alignment);
      const auto labels = labels_cpu.to(dev);
      const auto live = dynamic ? torch::full({1}, 64, torch::kInt32).to(dev)
                                : torch::Tensor();
      const auto input = torch::full({64, 256}, 0.00390625f).to(fp8).to(dev);
      const auto scale = torch::full({64, 1}, 0.5f, torch::kFloat32).to(dev);
      const auto ws = make_scales(4, 512, 256);
      const auto weight = make_weight(4, 512, 256);
      const auto gu =
          musa::deepseek_v41_ragged_s4fp8_gemm_swiglu_fp8(
              input, scale, weight, ws, labels, 64.0, 1.0, alignment, live)
              .cpu()
              .to(torch::kFloat32);
      const auto dn =
          musa::deepseek_v41_ragged_s4fp8_gemm(input,
                                               scale,
                                               make_weight(4, 256, 256),
                                               make_scales(4, 256, 256),
                                               labels,
                                               "",
                                               alignment,
                                               live)
              .cpu()
              .to(torch::kFloat32);
      for (int64_t row = 0; row < 64; ++row) {
        const int64_t e = row / alignment;
        const float v =
            dequant_dot(input[row], scale[row], weight[e][0], ws[e][0]);
        EXPECT_TRUE(
            torch::allclose(dn[row], torch::full({256}, v), 0.01, 0.01));
        EXPECT_TRUE(
            torch::allclose(gu[row],
                            torch::full({256}, v * v / (1.0f + std::exp(-v))),
                            0.08,
                            0.08));
      }
    }
  }
}

TEST(MusaOpsApiTest, DeepseekV41W4a8DecodeRaggedMultiGraphCaptureMatchesEager) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires MUSA";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const torch::Device dev = device.unwrap();

  constexpr int64_t kExperts = 16;
  constexpr int64_t kWidth = 256;
  constexpr int64_t kInner = 256;
  constexpr int64_t kTopk = 3;
  constexpr double kLimit = 64.0;

  auto make_weight = [&](int64_t n, int64_t k) {
    torch::Tensor packed = torch::full({kExperts, n, k / 2}, 17, torch::kInt8);
    for (int64_t e = 1; e < kExperts; e += 2) {
      packed.select(0, e).fill_(-1);
    }
    return packed.to(dev);
  };
  auto make_scales = [&](int64_t n, int64_t k) {
    return torch::arange(1, kExperts + 1, torch::kFloat32)
        .view({kExperts, 1, 1})
        .expand({kExperts, n, k / 128})
        .contiguous()
        .to(torch::kBFloat16)
        .to(dev);
  };

  const torch::Tensor gate_up = make_weight(kInner * 2, kWidth);
  const torch::Tensor gate_scale = make_scales(kInner * 2, kWidth);
  const torch::Tensor down = make_weight(kWidth, kInner);
  const torch::Tensor down_scale = make_scales(kWidth, kInner);

  auto run_step = [&](const torch::Tensor& input,
                      const torch::Tensor& expert_ids,
                      const torch::Tensor& route_weights,
                      double in_scale,
                      double act_scale) {
    auto [projected, route_rows, mapped_ids, first_expert] =
        musa::deepseek_v41_w4a8_forward_raw_ragged_decode(input,
                                                          expert_ids,
                                                          gate_up,
                                                          gate_scale,
                                                          down,
                                                          down_scale,
                                                          /*first_expert=*/0,
                                                          in_scale,
                                                          act_scale,
                                                          kLimit);
    torch::Tensor combined =
        musa::deepseek_v41_w4a8_combine(projected,
                                        mapped_ids,
                                        route_rows,
                                        route_weights,
                                        first_expert,
                                        /*output_bf16=*/true);
    return std::make_pair(combined, mapped_ids);
  };

  const std::array<std::tuple<bool, double, double>, 2> cases = {{
      {false, 0.137, 0.271},
      {true, 0.193, 0.317},
  }};
  for (const auto& [prewarm, in_scale, act_scale] : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "prewarm=" << prewarm << " in_scale=" << in_scale
                 << " act_scale=" << act_scale);
    if (prewarm) {
      musa::deepseek_v41_w4a8_prewarm_const_scale(dev, in_scale);
      musa::deepseek_v41_w4a8_prewarm_const_scale(dev, act_scale);
    }
    const int64_t m1 = 8;
    const int64_t m2 = 6;
    const torch::Tensor x1 =
        torch::full({m1, kWidth}, 0.25f, torch::kBFloat16).to(dev);
    const torch::Tensor ids1 =
        (torch::arange(m1 * kTopk, torch::kInt64) % kExperts)
            .view({m1, kTopk})
            .to(dev);
    const torch::Tensor w1 =
        torch::full({m1, kTopk}, 1.0f / kTopk, torch::kFloat32).to(dev);

    const torch::Tensor x2 =
        torch::full({m2, kWidth}, 0.25f, torch::kBFloat16).to(dev);
    const torch::Tensor ids2 =
        (torch::arange(m2 * kTopk, torch::kInt64) % kExperts)
            .view({m2, kTopk})
            .to(dev);
    const torch::Tensor w2 =
        torch::full({m2, kTopk}, 1.0f / kTopk, torch::kFloat32).to(dev);

    const c10::musa::MUSAStream graph_stream = c10::musa::getStreamFromPool();
    const c10::musa::MempoolId_t pool = at::musa::graph_pool_handle();
    at::musa::MUSAGraph g1;
    at::musa::MUSAGraph g2;
    std::pair<torch::Tensor, torch::Tensor> g1_out;
    std::pair<torch::Tensor, torch::Tensor> g2_out;
    device.synchronize_default_stream();
    {
      const c10::musa::MUSAStreamGuard guard(graph_stream);
      g1.capture_begin(pool, musaStreamCaptureModeThreadLocal);
      g1_out = run_step(x1, ids1, w1, in_scale, act_scale);
      g1.capture_end();

      g2.capture_begin(pool, musaStreamCaptureModeThreadLocal);
      g2_out = run_step(x2, ids2, w2, in_scale, act_scale);
      g2.capture_end();
    }
    graph_stream.synchronize();

    // Replay ONLY g2 to ensure g2 did not alias uninitialized g1 pool tensors.
    g2.replay();
    graph_stream.synchronize();

    // Run eager reference after capture for the un-prewarmed case so capture
    // truly exercises the cold cache-miss path under is_stream_capturing().
    const auto [eager_out, eager_ids] =
        run_step(x2, ids2, w2, in_scale, act_scale);
    const torch::Tensor eager_f32 = eager_out.cpu().to(torch::kFloat32);
    ASSERT_TRUE(torch::isfinite(eager_f32).all().item<bool>());
    ASSERT_GT(eager_f32.abs().max().item<float>(), 0.0f);
    ASSERT_EQ(eager_ids.cpu().abs().sum().item<int64_t>(), 0);

    const torch::Tensor g2_f32 = g2_out.first.cpu().to(torch::kFloat32);
    EXPECT_TRUE(torch::isfinite(g2_f32).all().item<bool>());
    EXPECT_TRUE(torch::allclose(g2_f32, eager_f32, 1e-2, 1e-2))
        << "max_abs=" << (g2_f32 - eager_f32).abs().max().item<float>();
    EXPECT_EQ(g2_out.second.cpu().abs().sum().item<int64_t>(), 0);
  }
}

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
  // K=5120 splits cleanly into 8 chunks of 640 on 56-MP devices.
  EXPECT_EQ(musa::v13_gate_split_k(-1, 56), 8);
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
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "Requires a MUSA device";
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
  musa::deepseek_v41_dspark_assemble_tree_step(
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
  EXPECT_DEATH(
      musa::deepseek_v41_indexer_score_paged_q1_bf16(query,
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

TEST(MusaOpsApiTest, Dsv41Q6UnifiedPrepAndCommitOpsMatchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  torch::manual_seed(42);
  const auto bf16_opts =
      torch::TensorOptions().device(device.unwrap()).dtype(torch::kBFloat16);
  const auto i64_opts =
      torch::TensorOptions().device(device.unwrap()).dtype(torch::kInt64);

  {
    SCOPED_TRACE("pair_pool_unified_q6_norm");
    constexpr int64_t kBatch = 3;
    constexpr int64_t kPageSize = 64;
    constexpr double kEps = 1e-6;
    const torch::Tensor projected_cpu = torch::randn({kBatch * 6, 1024});
    const torch::Tensor positions_cpu = torch::tensor({10,
                                                       11,
                                                       12,
                                                       13,
                                                       14,
                                                       15,
                                                       11,
                                                       12,
                                                       13,
                                                       14,
                                                       12,
                                                       13,
                                                       12,
                                                       13,
                                                       14,
                                                       15,
                                                       14,
                                                       15},
                                                      torch::kInt64);
    const torch::Tensor tables_cpu =
        torch::tensor({{0, 1}, {1, 0}, {0, 1}}, torch::kInt32);
    const torch::Tensor value_state_cpu = torch::randn({2, 32, 512});
    const torch::Tensor score_state_cpu = torch::randn({2, 32, 512});
    const torch::Tensor norm_weight_cpu =
        torch::randn({512}).to(torch::kBFloat16);

    const auto [latent, rope_starts, side_slots, park_staged, park_slots] =
        musa::deepseek_v41_pair_pool_unified_q6_norm(
            projected_cpu.to(device.unwrap()),
            positions_cpu.to(device.unwrap()),
            tables_cpu.to(device.unwrap()),
            value_state_cpu.to(device.unwrap()),
            score_state_cpu.to(device.unwrap()),
            norm_weight_cpu.to(device.unwrap()),
            kEps,
            kPageSize);

    EXPECT_TRUE(
        torch::equal(rope_starts.cpu(),
                     torch::tensor({{10, 12, 14}, {10, 12, 12}, {12, 14, 14}},
                                   torch::kInt64)));
    EXPECT_TRUE(torch::equal(side_slots.cpu(),
                             torch::tensor({7, 6, 7}, torch::kInt64)));
    EXPECT_EQ(latent.sizes(), (torch::IntArrayRef{kBatch * 3, 512}));
    EXPECT_EQ(park_staged.sizes(), (torch::IntArrayRef{2, kBatch, 3, 512}));
    EXPECT_EQ(park_slots.sizes(), (torch::IntArrayRef{kBatch, 3}));

    const torch::Tensor v0 = value_state_cpu.index({1, 10});
    const torch::Tensor s0 = score_state_cpu.index({1, 10});
    const torch::Tensor v1 =
        projected_cpu.index({6, torch::indexing::Slice(0, 512)});
    const torch::Tensor s1 =
        projected_cpu.index({6, torch::indexing::Slice(512, 1024)});
    const torch::Tensor mx = torch::maximum(s0, s1);
    const torch::Tensor e0 = torch::exp(s0 - mx);
    const torch::Tensor e1 = torch::exp(s1 - mx);
    const torch::Tensor pooled_bf16 = ((v0 * e0 + v1 * e1) / (e0 + e1))
                                          .to(torch::kBFloat16)
                                          .to(torch::kFloat32);
    const torch::Tensor inv_rms =
        torch::rsqrt(pooled_bf16.square().mean() + kEps);
    const torch::Tensor ref_row =
        (pooled_bf16 * inv_rms * norm_weight_cpu.to(torch::kFloat32))
            .to(torch::kBFloat16);
    EXPECT_TRUE(torch::allclose(latent.cpu().index({3}).to(torch::kFloat32),
                                ref_row.to(torch::kFloat32),
                                /*rtol=*/1e-2,
                                /*atol=*/2e-2));
    EXPECT_EQ(park_slots.cpu().index({1, 0}).item<int64_t>(), 1 * 32 + 12);
    EXPECT_TRUE(
        torch::equal(park_staged.cpu().index({0, 1, 0}),
                     projected_cpu.index({7, torch::indexing::Slice(0, 512)})));
    EXPECT_TRUE(torch::equal(
        park_staged.cpu().index({1, 1, 0}),
        projected_cpu.index({7, torch::indexing::Slice(512, 1024)})));
  }

  {
    SCOPED_TRACE("swa_fused_branch_a_and_unified_commit_all_caches");
    constexpr int64_t kBatch = 2;
    constexpr int64_t kPage = 16;
    constexpr int64_t kBlocks = 5;
    constexpr int64_t kWidth = 64;
    constexpr int64_t kWindow = 16;
    const torch::Tensor swa_table =
        torch::tensor({{1, 2}, {3, 4}}, torch::kInt32).to(device.unwrap());
    const torch::Tensor positions = torch::tensor(
        {16, 17, 18, 19, 17, 18, 16, 17, 18, 19, 20, 21}, i64_opts);
    const torch::Tensor init_cache = torch::arange(kBlocks * kPage, bf16_opts)
                                         .view({kBlocks, kPage, 1})
                                         .expand({kBlocks, kPage, kWidth})
                                         .contiguous();
    const torch::Tensor current = torch::arange(100, 112, bf16_opts)
                                      .view({kBatch * 6, 1})
                                      .expand({kBatch * 6, kWidth})
                                      .contiguous();

    torch::Tensor cache_ref = init_cache.clone();
    torch::Tensor cache_fused = init_cache.clone();
    const auto [rows_ref, picks_ref, slots_ref] =
        musa::deepseek_v41_swa_verify_read_tree_paged(
            cache_ref,
            current,
            swa_table,
            positions,
            kWindow,
            /*comp_cache=*/std::nullopt,
            /*comp_table=*/std::nullopt,
            /*tail_keys=*/std::nullopt,
            /*side_slots=*/std::nullopt,
            /*extra_picks=*/std::nullopt,
            /*ratio=*/0,
            /*committed=*/0,
            /*fuse_branch_a_scatter=*/false);
    const auto [rows_fused, picks_fused, slots_fused] =
        musa::deepseek_v41_swa_verify_read_tree_paged(
            cache_fused,
            current,
            swa_table,
            positions,
            kWindow,
            /*comp_cache=*/std::nullopt,
            /*comp_table=*/std::nullopt,
            /*tail_keys=*/std::nullopt,
            /*side_slots=*/std::nullopt,
            /*extra_picks=*/std::nullopt,
            /*ratio=*/0,
            /*committed=*/0,
            /*fuse_branch_a_scatter=*/true);
    EXPECT_TRUE(torch::equal(rows_fused.cpu(), rows_ref.cpu()));
    EXPECT_TRUE(torch::equal(picks_fused.cpu(), picks_ref.cpu()));
    EXPECT_TRUE(torch::equal(slots_fused.cpu(), slots_ref.cpu()));
    EXPECT_TRUE(torch::equal(cache_fused[1].cpu(), init_cache[1].cpu()));
    EXPECT_TRUE(torch::equal(cache_fused[3].cpu(), init_cache[3].cpu()));
    EXPECT_TRUE(torch::equal(cache_fused[2].narrow(0, 0, 4).cpu(),
                             current.narrow(0, 0, 4).cpu()));
    EXPECT_TRUE(torch::equal(cache_fused[4].narrow(0, 0, 6).cpu(),
                             current.narrow(0, 6, 6).cpu()));

    const torch::Tensor accepted = torch::tensor(
        {{1, 2, 3, -1, -1, -1}, {1, 2, 3, 4, 5, 6}}, torch::kInt64);
    const torch::Tensor winners = torch::tensor({3, 0}, torch::kInt64);
    const auto make_swa_meta = [&](torch::Tensor& cache,
                                   const torch::Tensor& slots) {
      return torch::tensor({{static_cast<int64_t>(
                                 reinterpret_cast<uintptr_t>(cache.data_ptr())),
                             static_cast<int64_t>(
                                 reinterpret_cast<uintptr_t>(slots.data_ptr())),
                             static_cast<int64_t>(reinterpret_cast<uintptr_t>(
                                 current.data_ptr())),
                             kBlocks * kPage}},
                           torch::kInt64)
          .to(device.unwrap());
    };
    const torch::Tensor c1_table =
        torch::tensor({{1, 2}, {3, 4}}, torch::kInt32).to(device.unwrap());
    const torch::Tensor c2_table = c1_table;
    torch::Tensor c1_idx_ref = torch::zeros({kBlocks, kPage, 16}, bf16_opts);
    torch::Tensor c1_key_ref = torch::zeros({kBlocks, kPage, 16}, bf16_opts);
    torch::Tensor c1_idx_fused = c1_idx_ref.clone();
    torch::Tensor c1_key_fused = c1_key_ref.clone();
    const torch::Tensor c1_vals_idx = torch::arange(10, 22, bf16_opts)
                                          .view({12, 1})
                                          .expand({12, 16})
                                          .contiguous();
    const torch::Tensor c1_vals_key = torch::arange(30, 42, bf16_opts)
                                          .view({12, 1})
                                          .expand({12, 16})
                                          .contiguous();
    const torch::Tensor c1_starts = positions;
    torch::Tensor c2_idx_ref = torch::zeros({kBlocks, kPage, 16}, bf16_opts);
    torch::Tensor c2_key_ref = torch::zeros({kBlocks, kPage, 16}, bf16_opts);
    torch::Tensor c2_idx_fused = c2_idx_ref.clone();
    torch::Tensor c2_key_fused = c2_key_ref.clone();
    const torch::Tensor c2_vals_idx = torch::arange(50, 56, bf16_opts)
                                          .view({6, 1})
                                          .expand({6, 16})
                                          .contiguous();
    const torch::Tensor c2_vals_key = torch::arange(70, 76, bf16_opts)
                                          .view({6, 1})
                                          .expand({6, 16})
                                          .contiguous();
    const torch::Tensor c2_starts =
        torch::tensor({32, 34, 32, 32, 34, 36}, i64_opts);
    const auto make_comp_meta = [&](const torch::Tensor& ca,
                                    const torch::Tensor& cb,
                                    const torch::Tensor& va,
                                    const torch::Tensor& vb,
                                    const torch::Tensor& starts_t) {
      return torch::tensor({{static_cast<int64_t>(
                                 reinterpret_cast<uintptr_t>(ca.data_ptr())),
                             static_cast<int64_t>(
                                 reinterpret_cast<uintptr_t>(cb.data_ptr())),
                             static_cast<int64_t>(
                                 reinterpret_cast<uintptr_t>(va.data_ptr())),
                             static_cast<int64_t>(
                                 reinterpret_cast<uintptr_t>(vb.data_ptr())),
                             static_cast<int64_t>(reinterpret_cast<uintptr_t>(
                                 starts_t.data_ptr())),
                             kPage,
                             kBlocks * kPage,
                             int64_t{16},
                             kPage,
                             kBlocks * kPage,
                             int64_t{16}}},
                           torch::kInt64)
          .to(device.unwrap());
    };
    const auto f32_opts =
        torch::TensorOptions().device(device.unwrap()).dtype(torch::kFloat32);
    torch::Tensor park_kv = torch::zeros({40, 8}, f32_opts);
    torch::Tensor park_sc = torch::zeros({40, 8}, f32_opts);
    const torch::Tensor park_slots =
        torch::tensor({2, 3, -1, 5, 6, 7}, i64_opts);
    const torch::Tensor park_kv_src =
        torch::arange(1, 7, f32_opts).view({6, 1}).expand({6, 8}).contiguous();
    const torch::Tensor park_sc_src = torch::arange(11, 17, f32_opts)
                                          .view({6, 1})
                                          .expand({6, 8})
                                          .contiguous();
    const torch::Tensor park_meta =
        torch::tensor({{static_cast<int64_t>(
                            reinterpret_cast<uintptr_t>(park_kv.data_ptr())),
                        static_cast<int64_t>(
                            reinterpret_cast<uintptr_t>(park_sc.data_ptr())),
                        static_cast<int64_t>(
                            reinterpret_cast<uintptr_t>(park_slots.data_ptr())),
                        static_cast<int64_t>(reinterpret_cast<uintptr_t>(
                            park_kv_src.data_ptr())),
                        static_cast<int64_t>(reinterpret_cast<uintptr_t>(
                            park_sc_src.data_ptr())),
                        int64_t{40},
                        int64_t{8},
                        int64_t{40},
                        int64_t{8}}},
                      torch::kInt64)
            .to(device.unwrap());
    torch::Tensor eng_hist =
        torch::zeros({kBlocks * kPage}, torch::kInt32).to(device.unwrap());
    const torch::Tensor eng_slots = positions.to(torch::kInt64);
    const torch::Tensor eng_mapped =
        torch::arange(200, 212, torch::kInt32).to(device.unwrap());

    musa::v13_w6j_unified_graph_commit(
        accepted,
        winners,
        /*starts=*/{16, 16},
        make_swa_meta(cache_ref, slots_ref),
        kWidth,
        eng_hist,
        eng_slots,
        eng_mapped,
        make_comp_meta(
            c1_idx_ref, c1_key_ref, c1_vals_idx, c1_vals_key, c1_starts),
        c1_table,
        /*c1_stride=*/6,
        make_comp_meta(
            c2_idx_ref, c2_key_ref, c2_vals_idx, c2_vals_key, c2_starts),
        c2_table,
        /*c2_stride=*/3,
        park_meta,
        /*park_stride=*/3,
        /*swa_branch_a_fused=*/false,
        /*compressed_branch_a_fused=*/false,
        /*engram_branch_a_fused=*/false);
    // Simulate fused Branch A pre-fill for C1/C2 before fused commit.
    c1_idx_fused[2][0].copy_(c1_vals_idx[0]);
    c1_idx_fused[4].narrow(0, 0, 6).copy_(c1_vals_idx.narrow(0, 6, 6));
    c2_idx_fused[2][0].copy_(c2_vals_idx[2]);
    c2_idx_fused[4].narrow(0, 0, 3).copy_(c2_vals_idx.narrow(0, 3, 3));
    musa::v13_w6j_unified_graph_commit(
        accepted,
        winners,
        /*starts=*/{16, 16},
        make_swa_meta(cache_fused, slots_fused),
        kWidth,
        eng_hist,
        eng_slots,
        eng_mapped,
        make_comp_meta(
            c1_idx_fused, c1_key_fused, c1_vals_idx, c1_vals_key, c1_starts),
        c1_table,
        /*c1_stride=*/6,
        make_comp_meta(
            c2_idx_fused, c2_key_fused, c2_vals_idx, c2_vals_key, c2_starts),
        c2_table,
        /*c2_stride=*/3,
        /*park_layer_meta=*/std::nullopt,
        /*park_stride=*/0,
        /*swa_branch_a_fused=*/true,
        /*compressed_branch_a_fused=*/true,
        /*engram_branch_a_fused=*/true);
    EXPECT_TRUE(torch::equal(cache_fused[2].narrow(0, 0, 3).cpu(),
                             cache_ref[2].narrow(0, 0, 3).cpu()));
    EXPECT_TRUE(torch::equal(cache_fused[4].narrow(0, 0, 6).cpu(),
                             cache_ref[4].narrow(0, 0, 6).cpu()));
    EXPECT_TRUE(torch::equal(c1_idx_fused[2].narrow(0, 0, 3).cpu(),
                             c1_idx_ref[2].narrow(0, 0, 3).cpu()));
    EXPECT_TRUE(torch::equal(c2_idx_fused[2][0].cpu(), c2_idx_ref[2][0].cpu()));
    EXPECT_TRUE(torch::equal(c2_idx_fused[4].narrow(0, 0, 3).cpu(),
                             c2_idx_ref[4].narrow(0, 0, 3).cpu()));
    EXPECT_TRUE(torch::equal(park_kv[2].cpu(), park_kv_src[0].cpu()));
    EXPECT_TRUE(torch::equal(eng_hist[18].cpu(), eng_mapped[5].cpu()));
    EXPECT_TRUE(torch::equal(eng_hist[21].cpu(), eng_mapped[11].cpu()));

    torch::Tensor cache_refresh = init_cache.clone();
    torch::Tensor packed_refresh = rows_ref.clone();
    const torch::Tensor slots_refresh =
        musa::deepseek_v41_swa_verify_refresh_tree(
            cache_refresh,
            current,
            swa_table,
            positions,
            kWindow,
            packed_refresh,
            /*fuse_branch_a_scatter=*/true);
    EXPECT_TRUE(torch::equal(packed_refresh.cpu(), rows_ref.cpu()));
    EXPECT_TRUE(torch::equal(slots_refresh.cpu(), slots_ref.cpu()));
    EXPECT_TRUE(torch::equal(cache_refresh[2].narrow(0, 0, 4).cpu(),
                             current.narrow(0, 0, 4).cpu()));
    EXPECT_TRUE(torch::equal(cache_refresh[4].narrow(0, 0, 6).cpu(),
                             current.narrow(0, 6, 6).cpu()));

    {
      SCOPED_TRACE("swa_tree_paged_comp_bitmap_dedup_and_tail_rows");
      constexpr int64_t kCommitted = 16;
      const torch::Tensor comp_cache =
          torch::arange(500, 500 + kBlocks * kPage, bf16_opts)
              .view({kBlocks, kPage, 1})
              .expand({kBlocks, kPage, kWidth})
              .contiguous();
      const torch::Tensor comp_table =
          torch::tensor({{1, 2}, {3, 4}}, torch::kInt32).to(device.unwrap());
      const torch::Tensor tail_keys = torch::arange(1000, 1006, bf16_opts)
                                          .view({kBatch, 3, 1})
                                          .expand({kBatch, 3, kWidth})
                                          .contiguous();
      const torch::Tensor side_slots =
          torch::tensor({5, 6}, torch::kInt32).to(device.unwrap());
      torch::Tensor extra_cpu = torch::zeros({kBatch * 6, 4}, torch::kInt32);
      for (int64_t req = 0; req < kBatch; ++req) {
        const int32_t s_slot = req == 0 ? 5 : 6;
        for (int64_t q = 0; q < 6; ++q) {
          extra_cpu[req * 6 + q][0] = 3;
          extra_cpu[req * 6 + q][1] = 3;       // duplicate committed pick
          extra_cpu[req * 6 + q][2] = 8;       // m = start >> 1 -> tail row 0
          extra_cpu[req * 6 + q][3] = s_slot;  // tail row 2 when q >= 4
        }
      }
      torch::Tensor cache_comp = init_cache.clone();
      const auto [rows_comp, picks_comp, slots_comp] =
          musa::deepseek_v41_swa_verify_read_tree_paged(
              cache_comp,
              current,
              swa_table,
              positions,
              kWindow,
              comp_cache,
              comp_table,
              tail_keys,
              side_slots,
              extra_cpu.to(device.unwrap()),
              /*ratio=*/2,
              kCommitted,
              /*fuse_branch_a_scatter=*/false);
      (void)slots_comp;
      const torch::Tensor rows_cpu = rows_comp.cpu();
      const torch::Tensor picks_cpu = picks_comp.cpu();
      const torch::Tensor comp_cpu = comp_cache.cpu();
      const torch::Tensor tail_cpu = tail_keys.cpu();
      for (int64_t q = 0; q < 6; ++q) {
        const int32_t p0 = picks_cpu[q][kWindow + 0].item<int32_t>();
        const int32_t p1 = picks_cpu[q][kWindow + 1].item<int32_t>();
        const int32_t p2 = picks_cpu[q][kWindow + 2].item<int32_t>();
        const int32_t p3 = picks_cpu[q][kWindow + 3].item<int32_t>();
        EXPECT_EQ(p0, p1);
        EXPECT_NE(p0, p2);
        EXPECT_TRUE(torch::equal(rows_cpu[p0], comp_cpu[1][3]));
        EXPECT_TRUE(torch::equal(rows_cpu[p2], tail_cpu[0][0]));
        if (q >= 4) {
          EXPECT_TRUE(torch::equal(rows_cpu[p3], tail_cpu[0][2]));
        } else {
          EXPECT_TRUE(torch::equal(rows_cpu[p3], comp_cpu[1][5]));
        }
      }
      const int32_t r1_p0 = picks_cpu[6][kWindow + 0].item<int32_t>();
      const int32_t r1_p1 = picks_cpu[6][kWindow + 1].item<int32_t>();
      const int32_t r1_p2 = picks_cpu[6][kWindow + 2].item<int32_t>();
      const int32_t r1_p3 = picks_cpu[10][kWindow + 3].item<int32_t>();
      EXPECT_EQ(r1_p0, r1_p1);
      EXPECT_TRUE(torch::equal(rows_cpu[r1_p0], comp_cpu[3][3]));
      EXPECT_TRUE(torch::equal(rows_cpu[r1_p2], tail_cpu[1][0]));
      EXPECT_TRUE(torch::equal(rows_cpu[r1_p3], tail_cpu[1][2]));
    }
  }

  {
    SCOPED_TRACE("w6r_q6_replay_prepare_and_tail_clear");
    const torch::Tensor src_tokens =
        torch::tensor({11, 22, 33, 44, 55, 66}, torch::kInt32)
            .to(device.unwrap());
    torch::Tensor dst_tokens =
        torch::zeros({6}, torch::kInt64).to(device.unwrap());
    const torch::Tensor src_pos =
        torch::tensor({16, 17, 18, 19, 17, 18}, torch::kInt64)
            .to(device.unwrap());
    torch::Tensor dst_pos =
        torch::zeros({6}, torch::kInt64).to(device.unwrap());
    const torch::Tensor src_swa =
        torch::tensor({{5, 6}}, torch::kInt32).to(device.unwrap());
    torch::Tensor dst_swa =
        torch::tensor({{9, 9, 9, 9, 77}}, torch::kInt32).to(device.unwrap());
    const torch::Tensor src_c1 =
        torch::tensor({{1, 2}}, torch::kInt32).to(device.unwrap());
    torch::Tensor dst_c1 =
        torch::tensor({{8, 8, 8, 66}}, torch::kInt64).to(device.unwrap());

    musa::v13_w6r_q6_refresh_inputs(src_tokens,
                                    dst_tokens,
                                    src_pos,
                                    dst_pos,
                                    src_swa,
                                    dst_swa,
                                    /*prev_swa_cols=*/4,
                                    src_c1,
                                    dst_c1,
                                    /*prev_c1_cols=*/3,
                                    /*src_c2_table=*/std::nullopt,
                                    /*dst_c2_table=*/std::nullopt,
                                    /*prev_c2_cols=*/0);
    EXPECT_TRUE(
        torch::equal(dst_tokens.cpu(),
                     torch::tensor({11, 22, 33, 44, 55, 66}, torch::kInt64)));
    EXPECT_TRUE(torch::equal(
        dst_pos.cpu(), torch::tensor({16, 17, 18, 19, 17, 18}, torch::kInt64)));
    EXPECT_TRUE(torch::equal(
        dst_swa.cpu(), torch::tensor({{5, 6, -1, -1, 77}}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(dst_c1.cpu(),
                             torch::tensor({{1, 2, -1, 66}}, torch::kInt64)));

    constexpr int64_t kVocab = 32;
    constexpr int64_t kCols = 32;
    torch::Tensor eng_history =
        torch::zeros({16}, torch::kInt32).to(device.unwrap());
    const torch::Tensor token_map =
        torch::arange(64, torch::kInt64).to(device.unwrap());
    const torch::Tensor mults =
        torch::tensor({{3, 5, 7, 11}, {13, 17, 19, 23}}, torch::kInt64)
            .to(device.unwrap());
    const torch::Tensor primes =
        torch::full({2, 3, 8}, kVocab, torch::kInt64).to(device.unwrap());
    const torch::Tensor eng_offsets =
        torch::zeros({2, 24}, torch::kInt64).to(device.unwrap());
    const torch::Tensor w0 =
        torch::randint(0, 255, {kVocab, kCols}, torch::kUInt8);
    const torch::Tensor s0 =
        torch::randint(100, 140, {kVocab, 1}, torch::kUInt8);
    torch::Tensor hashes =
        torch::zeros({6, 2, 3}, torch::kInt32).to(device.unwrap());
    torch::Tensor active = torch::zeros({6}, torch::kBool).to(device.unwrap());
    torch::Tensor mapped = torch::zeros({6}, torch::kInt32).to(device.unwrap());
    torch::Tensor slots = torch::zeros({6}, torch::kInt64).to(device.unwrap());
    torch::Tensor out0 = torch::empty({6, 3 * kCols}, bf16_opts);
    torch::Tensor out1 = torch::empty({6, 3 * kCols}, bf16_opts);
    torch::Tensor dst_tokens2 =
        torch::zeros({6}, torch::kInt64).to(device.unwrap());
    torch::Tensor dst_pos2 =
        torch::zeros({6}, torch::kInt64).to(device.unwrap());
    torch::Tensor dst_swa2 =
        torch::tensor({{9, 9, 9, 9, 77}}, torch::kInt32).to(device.unwrap());
    musa::deepseek_v41_w6r_q6_replay_prepare(
        src_tokens,
        dst_tokens2,
        src_pos,
        dst_pos2,
        src_swa,
        dst_swa2,
        /*prev_swa_cols=*/4,
        /*src_c1_table=*/std::nullopt,
        /*dst_c1_table=*/std::nullopt,
        /*prev_c1_cols=*/0,
        /*src_c2_table=*/std::nullopt,
        /*dst_c2_table=*/std::nullopt,
        /*prev_c2_cols=*/0,
        eng_history,
        token_map,
        mults,
        primes,
        eng_offsets,
        /*lookback=*/std::nullopt,
        /*lookback_positions=*/std::nullopt,
        /*pad_id=*/0,
        /*head_start=*/0,
        /*page_size=*/16,
        w0,
        s0,
        /*row_start0=*/0,
        w0,
        s0,
        /*row_start1=*/0,
        hashes,
        active,
        mapped,
        slots,
        out0,
        out1,
        /*fuse_branch_a_history=*/true);
    EXPECT_TRUE(torch::equal(dst_tokens2.cpu(), dst_tokens.cpu()));
    EXPECT_TRUE(torch::equal(dst_swa2.cpu(), dst_swa.cpu()));
    EXPECT_TRUE(
        torch::equal(mapped.cpu().narrow(0, 0, 4),
                     src_tokens.cpu().narrow(0, 0, 4).to(torch::kInt32)));
  }
}

TEST(MusaOpsApiTest, Dsv41IndexerMultiblockStableAndPosRatioMatchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  torch::manual_seed(2026);

  {
    SCOPED_TRACE("fused_stable_multiblock_select_all_modes");
    constexpr int64_t kWidth = 8192;
    constexpr int64_t kTopK = 64;
    constexpr int64_t kRows = 4;
    torch::Tensor scores = torch::full({kRows, kWidth}, -4.0f, torch::kFloat32);
    torch::Tensor cand = torch::ones({kRows, kWidth}, torch::kBool);
    const torch::Tensor visible =
        torch::tensor({int64_t{20}, kWidth, kWidth, kWidth}, torch::kInt32);
    scores[0][3] = std::numeric_limits<float>::quiet_NaN();
    scores[0][11] = std::numeric_limits<float>::infinity();
    scores[0][15] = 2.0f;
    for (int64_t i = 0; i < kTopK; ++i) {
      scores[1][i * 127 + 5] = (i % 2 == 0) ? 3.0f : 2.5f;
    }
    for (int64_t i = 0; i < 20; ++i) {
      scores[2][i * 397 + 19] = 6.0f;
    }
    for (int64_t i = 0; i < 120; ++i) {
      const int64_t col = i * 67 + 3;
      if (scores[2][col].item<float>() < 5.0f) {
        scores[2][col] = 2.0f;
      }
    }
    for (int64_t i = 0; i < 40; ++i) {
      scores[3][i * 199 + 7] = 5.0f;
      cand[3][i * 199 + 7] = (i % 2 == 0);
    }
    for (int64_t i = 0; i < 160; ++i) {
      const int64_t col = i * 49 + 2;
      if (scores[3][col].item<float>() < 4.0f) {
        scores[3][col] = 1.5f;
        cand[3][col] = (i % 2 == 1);
      }
    }

    const auto ref_row = [&](int64_t r, bool use_cand) {
      const int64_t vis = visible[r].item<int64_t>();
      std::vector<std::pair<float, int32_t>> items;
      items.reserve(static_cast<size_t>(vis));
      const float* s_ptr = scores[r].data_ptr<float>();
      const bool* c_ptr = cand[r].data_ptr<bool>();
      for (int64_t c = 0; c < vis; ++c) {
        if (use_cand && !c_ptr[c]) {
          continue;
        }
        if (!std::isfinite(s_ptr[c])) {
          continue;
        }
        items.emplace_back(s_ptr[c], static_cast<int32_t>(c));
      }
      std::stable_sort(
          items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) {
              return a.first > b.first;
            }
            return a.second < b.second;
          });
      const size_t keep = std::min<size_t>(items.size(), kTopK);
      std::vector<int32_t> cols;
      cols.reserve(static_cast<size_t>(kTopK));
      for (size_t i = 0; i < keep; ++i) {
        cols.emplace_back(items[i].second);
      }
      std::sort(cols.begin(), cols.end());
      while (cols.size() < static_cast<size_t>(kTopK)) {
        cols.emplace_back(-1);
      }
      return torch::tensor(cols, torch::kInt32);
    };

    const torch::Tensor scores_dev = scores.to(device.unwrap());
    const torch::Tensor vis_dev = visible.to(device.unwrap());
    const torch::Tensor cand_dev = cand.to(device.unwrap());
    const torch::Tensor out_no_cand =
        musa::deepseek_v41_indexer_select_bf16_native(
            scores_dev, vis_dev, kTopK, std::nullopt)
            .cpu();
    const torch::Tensor out_with_cand =
        musa::deepseek_v41_indexer_select_bf16_native(
            scores_dev, vis_dev, kTopK, cand_dev)
            .cpu();
    for (int64_t r = 0; r < kRows; ++r) {
      EXPECT_TRUE(torch::equal(out_no_cand[r], ref_row(r, /*use_cand=*/false)));
      EXPECT_TRUE(
          torch::equal(out_with_cand[r], ref_row(r, /*use_cand=*/true)));
    }
  }

  {
    SCOPED_TRACE("vectorized_candidates_and_pos_ratio");
    constexpr int64_t kRows = 6;
    constexpr int64_t kWidth = 24576;
    constexpr int64_t kBlockSize = 8;
    constexpr int64_t kTopKBlocks = 2048;
    constexpr int64_t kTopK = 512;
    torch::Tensor scores_bf16 = torch::randn({kRows, kWidth}, torch::kFloat32)
                                    .to(torch::kBFloat16)
                                    .to(torch::kFloat32);
    scores_bf16[0].slice(0, 1000, 1700).fill_(3.5f);
    scores_bf16[0][16] = -std::numeric_limits<float>::infinity();
    scores_bf16[0][24] = std::numeric_limits<float>::quiet_NaN();
    scores_bf16[1].slice(0, 0, 8).fill_(
        -std::numeric_limits<float>::infinity());
    scores_bf16[2].slice(0, 12000, 13200).fill_(2.25f);
    scores_bf16[5].slice(0, 4088, 4600).fill_(4.0f);
    scores_bf16[5][4096] = std::numeric_limits<float>::quiet_NaN();

    const torch::Tensor positions =
        torch::tensor({-2, 0, 8197, 24575, 30001, 60000}, torch::kInt64);
    const torch::Tensor scores_dev = scores_bf16.to(device.unwrap());
    const torch::Tensor pos_dev = positions.to(device.unwrap());

    for (const int64_t ratio : {int64_t{1}, int64_t{2}}) {
      const torch::Tensor expected_vis =
          torch::div(positions + 1, ratio, "floor")
              .clamp(0, kWidth)
              .to(torch::kInt32);
      const torch::Tensor vis_dev = expected_vis.to(device.unwrap());
      const torch::Tensor cands_pos =
          musa::deepseek_v41_indexer_candidates_native(
              scores_dev, pos_dev, kTopKBlocks, kBlockSize, ratio);
      const torch::Tensor cands_vis =
          musa::deepseek_v41_indexer_candidates_native(
              scores_dev, vis_dev, kTopKBlocks, kBlockSize);
      EXPECT_TRUE(torch::equal(cands_pos.cpu(), cands_vis.cpu()));
      const torch::Tensor sel_no_cand_pos =
          musa::deepseek_v41_indexer_select_bf16_native(
              scores_dev, pos_dev, kTopK, std::nullopt, ratio);
      const torch::Tensor sel_no_cand_vis =
          musa::deepseek_v41_indexer_select_bf16_native(
              scores_dev, vis_dev, kTopK, std::nullopt);
      EXPECT_TRUE(torch::equal(sel_no_cand_pos.cpu(), sel_no_cand_vis.cpu()));
      const torch::Tensor sel_cand_pos =
          musa::deepseek_v41_indexer_select_bf16_native(
              scores_dev, pos_dev, kTopK, cands_pos, ratio);
      const torch::Tensor sel_cand_vis =
          musa::deepseek_v41_indexer_select_bf16_native(
              scores_dev, vis_dev, kTopK, cands_vis);
      EXPECT_TRUE(torch::equal(sel_cand_pos.cpu(), sel_cand_vis.cpu()));

      for (const int64_t r : {int64_t{2}, int64_t{5}}) {
        const int64_t vis_r = expected_vis[r].item<int64_t>();
        const int64_t active_blocks = (vis_r + kBlockSize - 1) / kBlockSize;
        const int64_t latest_blk = (vis_r - 1) / kBlockSize;
        std::vector<std::pair<float, int64_t>> blk_items;
        blk_items.reserve(static_cast<size_t>(active_blocks));
        const float* row_ptr = scores_bf16[r].const_data_ptr<float>();
        for (int64_t b = 0; b < active_blocks; ++b) {
          bool any_valid = false;
          float m = -std::numeric_limits<float>::infinity();
          for (int64_t c = b * kBlockSize;
               c < std::min((b + 1) * kBlockSize, kWidth);
               ++c) {
            const float v = row_ptr[c];
            if (!(std::isinf(v) && v < 0.0f)) {
              if (!any_valid || v > m || std::isnan(v)) {
                m = v;
              }
              any_valid = true;
            }
          }
          if (b == latest_blk) {
            m = std::numeric_limits<float>::infinity();
          }
          if (!std::isnan(m) && !(std::isinf(m) && m < 0.0f)) {
            blk_items.emplace_back(m == 0.0f ? 0.0f : m, b);
          }
        }
        std::stable_sort(blk_items.begin(),
                         blk_items.end(),
                         [](const auto& a, const auto& b) {
                           if (a.first != b.first) {
                             return a.first > b.first;
                           }
                           return a.second < b.second;
                         });
        torch::Tensor cands_ref = torch::zeros({kWidth}, torch::kBool);
        const size_t keep_b = std::min<size_t>(blk_items.size(), kTopKBlocks);
        for (size_t i = 0; i < keep_b; ++i) {
          const int64_t start = blk_items[i].second * kBlockSize;
          cands_ref.slice(0, start, std::min(start + kBlockSize, kWidth))
              .fill_(true);
        }
        EXPECT_TRUE(torch::equal(cands_pos[r].cpu(), cands_ref));

        std::vector<std::pair<float, int32_t>> items;
        items.reserve(static_cast<size_t>(vis_r));
        const bool* cand_ptr = cands_ref.const_data_ptr<bool>();
        for (int64_t c = 0; c < vis_r; ++c) {
          if (cand_ptr[c] && std::isfinite(row_ptr[c])) {
            items.emplace_back(row_ptr[c] == 0.0f ? 0.0f : row_ptr[c],
                               static_cast<int32_t>(c));
          }
        }
        std::stable_sort(
            items.begin(), items.end(), [](const auto& a, const auto& b) {
              if (a.first != b.first) {
                return a.first > b.first;
              }
              return a.second < b.second;
            });
        const size_t keep_k = std::min<size_t>(items.size(), kTopK);
        std::vector<int32_t> expected_cols;
        expected_cols.reserve(kTopK);
        for (size_t i = 0; i < keep_k; ++i) {
          expected_cols.emplace_back(items[i].second);
        }
        std::sort(expected_cols.begin(), expected_cols.end());
        while (expected_cols.size() < kTopK) {
          expected_cols.emplace_back(-1);
        }
        EXPECT_TRUE(torch::equal(sel_cand_pos[r].cpu(),
                                 torch::tensor(expected_cols, torch::kInt32)));
      }

      torch::Tensor scores_fp32 = scores_bf16.clone();
      scores_fp32[2][12500] = 2.25f + std::numeric_limits<float>::epsilon();
      const torch::Tensor fp32_pos = musa::deepseek_v41_indexer_select_native(
          scores_fp32.to(device.unwrap()), pos_dev, kTopK, cands_pos, ratio);
      const torch::Tensor fp32_vis = musa::deepseek_v41_indexer_select_native(
          scores_fp32.to(device.unwrap()), vis_dev, kTopK, cands_vis);
      EXPECT_TRUE(torch::equal(fp32_pos.cpu(), fp32_vis.cpu()));
    }
  }

  {
    SCOPED_TRACE("pos_ratio_extreme_visible_values");
    constexpr int64_t kRows = 5;
    constexpr int64_t kWidth = 64;
    constexpr int64_t kBlockSize = 8;
    constexpr int64_t kTopKBlocks = 4;
    constexpr int64_t kTopK = 8;
    const std::array<int64_t, 5> raw_values{
        std::numeric_limits<int64_t>::min(),
        -1,
        0,
        1,
        std::numeric_limits<int64_t>::max()};
    const auto resolve_visible =
        [](int64_t raw, int32_t pos_ratio, int64_t width) -> int64_t {
      if (width <= 0) {
        return 0;
      }
      const int64_t max_vis = width;
      if (pos_ratio > 0) {
        if (raw < 0) {
          return 0;
        }
        const uint64_t num = static_cast<uint64_t>(raw) + 1ULL;
        const uint64_t denom = static_cast<uint64_t>(pos_ratio);
        const uint64_t vis = num / denom;
        return vis >= static_cast<uint64_t>(max_vis)
                   ? max_vis
                   : static_cast<int64_t>(vis);
      }
      if (raw <= 0) {
        return 0;
      }
      return raw > max_vis ? max_vis : raw;
    };
    const std::vector<int64_t> raw_values_vec(raw_values.begin(),
                                              raw_values.end());
    const torch::Tensor scores =
        torch::arange(kWidth, torch::kFloat32).repeat({kRows, 1});
    const torch::Tensor positions =
        torch::tensor(raw_values_vec, torch::kInt64);
    const torch::Tensor scores_dev = scores.to(device.unwrap());
    const torch::Tensor positions_dev = positions.to(device.unwrap());

    for (const int64_t ratio :
         {int64_t{0}, int64_t{1}, int64_t{2}, int64_t{4}}) {
      const int32_t ratio_i32 = static_cast<int32_t>(ratio);
      const torch::Tensor actual_mask =
          musa::deepseek_v41_indexer_candidates_native(
              scores_dev, positions_dev, kTopKBlocks, kBlockSize, ratio);
      torch::Tensor expected_mask = torch::zeros({kRows, kWidth}, torch::kBool);
      torch::Tensor expected_indices =
          torch::full({kRows, kTopK}, -1, torch::kInt32);
      for (int64_t row = 0; row < kRows; ++row) {
        const int64_t visible =
            resolve_visible(raw_values[row], ratio_i32, kWidth);
        const int64_t active_blocks = (visible + kBlockSize - 1) / kBlockSize;
        const int64_t first_kept_block =
            std::max<int64_t>(0, active_blocks - kTopKBlocks);
        for (int64_t block = first_kept_block; block < active_blocks; ++block) {
          const int64_t start = block * kBlockSize;
          expected_mask[row]
              .slice(0, start, std::min(start + kBlockSize, kWidth))
              .fill_(true);
        }

        std::vector<int32_t> candidate_indices;
        candidate_indices.reserve(static_cast<size_t>(visible));
        for (int64_t column = 0; column < visible; ++column) {
          if (expected_mask[row][column].item<bool>()) {
            candidate_indices.emplace_back(static_cast<int32_t>(column));
          }
        }
        const size_t first_index =
            candidate_indices.size() > static_cast<size_t>(kTopK)
                ? candidate_indices.size() - static_cast<size_t>(kTopK)
                : 0;
        for (size_t i = first_index; i < candidate_indices.size(); ++i) {
          expected_indices.index_put_(
              {row, static_cast<int64_t>(i - first_index)},
              candidate_indices[i]);
        }
      }

      const torch::Tensor actual_bf16 =
          musa::deepseek_v41_indexer_select_bf16_native(
              scores_dev, positions_dev, kTopK, actual_mask, ratio);
      const torch::Tensor actual_fp32 =
          musa::deepseek_v41_indexer_select_native(
              scores_dev, positions_dev, kTopK, actual_mask, ratio);
      EXPECT_TRUE(torch::equal(actual_mask.cpu(), expected_mask));
      EXPECT_TRUE(torch::equal(actual_bf16.cpu(), expected_indices));
      EXPECT_TRUE(torch::equal(actual_fp32.cpu(), expected_indices));
    }
  }
}

TEST(MusaOpsApiTest,
     Dsv41AsyncEngramSplitRopeQdqAndRaggedCombineMatchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();

  {
    SCOPED_TRACE("split_qkv_norm_rope");
    torch::manual_seed(17);
    constexpr int64_t kRows = 24;
    constexpr int64_t kQuery = 1536;
    constexpr int64_t kKey = 512;
    constexpr double kEps = 1e-6;
    const torch::Tensor raw_q =
        torch::randn({kRows, kQuery}, torch::kBFloat16).to(device.unwrap());
    const torch::Tensor raw_kv =
        torch::randn({kRows, kKey}, torch::kBFloat16).to(device.unwrap());
    const torch::Tensor q_weight =
        torch::randn({kQuery}, torch::kBFloat16).to(device.unwrap());
    const torch::Tensor kv_weight =
        torch::randn({kKey}, torch::kBFloat16).to(device.unwrap());
    const torch::Tensor positions =
        torch::arange(kRows, torch::kInt64).to(device.unwrap());
    const torch::Tensor table =
        torch::randn({kRows + 4, 64}, torch::kFloat32).to(device.unwrap());
    ensure_xllm_ops_registered();
    const auto packed_op = c10::Dispatcher::singleton().findSchemaOrThrow(
        "xllm_ops::deepseek_v41_qkv_norm_rope", "");
    const auto split_op = c10::Dispatcher::singleton().findSchemaOrThrow(
        "xllm_ops::deepseek_v41_qkv_norm_rope_split", "");
    std::vector<torch::IValue> packed_stack{torch::cat({raw_q, raw_kv}, 1),
                                            q_weight,
                                            kv_weight,
                                            positions,
                                            table,
                                            kEps};
    packed_op.callBoxed(&packed_stack);
    std::vector<torch::IValue> split_stack{
        raw_q, raw_kv, q_weight, kv_weight, positions, table, kEps};
    split_op.callBoxed(&split_stack);
    ASSERT_EQ(packed_stack.size(), 2);
    ASSERT_EQ(split_stack.size(), 2);
    EXPECT_TRUE(torch::equal(split_stack[0].toTensor().cpu(),
                             packed_stack[0].toTensor().cpu()));
    EXPECT_TRUE(torch::equal(split_stack[1].toTensor().cpu(),
                             packed_stack[1].toTensor().cpu()));
  }

  {
    SCOPED_TRACE("async_engram_cpu_lut_and_avx2_dequant");
    torch::manual_seed(23);
    constexpr int64_t kRows = 512;
    constexpr int64_t kHeads = 3;
    constexpr int64_t kVocab = 128;
    constexpr int64_t kCols = 256;
    const torch::Tensor hashes_dev =
        torch::randint(10, 10 + kVocab, {kRows, 2, kHeads}, torch::kInt32)
            .to(device.unwrap());
    const torch::Tensor w0 =
        torch::randint(0, 255, {kVocab, kCols}, torch::kUInt8);
    const torch::Tensor s0 =
        torch::randint(100, 140, {kVocab, kCols / 32}, torch::kUInt8);
    const torch::Tensor w1 =
        torch::randint(0, 255, {kVocab, kCols}, torch::kUInt8);
    const torch::Tensor s1 =
        torch::randint(100, 140, {kVocab, kCols / 32}, torch::kUInt8);
    const auto out_opts =
        torch::TensorOptions().device(device.unwrap()).dtype(torch::kBFloat16);
    torch::Tensor sync0 = torch::empty({kRows, kHeads * kCols}, out_opts);
    torch::Tensor sync1 = torch::empty({kRows, kHeads * kCols}, out_opts);
    musa::deepseek_v41_engram_cpu_lut_gather_2layers(hashes_dev,
                                                     w0,
                                                     s0,
                                                     /*row_start0=*/10,
                                                     w1,
                                                     s1,
                                                     /*row_start1=*/10,
                                                     sync0,
                                                     sync1);

    const int64_t cancel_handle =
        musa::deepseek_v41_engram_cpu_lut_gather_2layers_start(
            hashes_dev, w0, s0, /*row_start0=*/10, w1, s1, /*row_start1=*/10);
    torch::Tensor cancel0 = torch::empty({kRows, kHeads * kCols}, out_opts);
    musa::deepseek_v41_engram_cpu_lut_gather_layer_finish(
        cancel_handle, /*layer_idx=*/0, cancel0);
    musa::deepseek_v41_engram_cpu_lut_gather_cancel(cancel_handle);
    EXPECT_TRUE(torch::equal(cancel0.cpu().view(torch::kInt16),
                             sync0.cpu().view(torch::kInt16)));

    const int64_t handle =
        musa::deepseek_v41_engram_cpu_lut_gather_2layers_start(
            hashes_dev, w0, s0, /*row_start0=*/10, w1, s1, /*row_start1=*/10);
    torch::Tensor async0 = torch::empty({kRows, kHeads * kCols}, out_opts);
    torch::Tensor async1 = torch::empty({kRows, kHeads * kCols}, out_opts);
    musa::deepseek_v41_engram_cpu_lut_gather_layer_finish(
        handle, /*layer_idx=*/0, async0);
    musa::deepseek_v41_engram_cpu_lut_gather_layer_finish(
        handle, /*layer_idx=*/1, async1);
    EXPECT_TRUE(torch::equal(async0.cpu().view(torch::kInt16),
                             sync0.cpu().view(torch::kInt16)));
    EXPECT_TRUE(torch::equal(async1.cpu().view(torch::kInt16),
                             sync1.cpu().view(torch::kInt16)));

    constexpr int64_t kFullVocab = 256;
    constexpr int64_t kScaleCols = kCols / 32;
    torch::Tensor fw0 = torch::empty({kFullVocab, kCols}, torch::kUInt8);
    torch::Tensor fs0 = torch::empty({kFullVocab, kScaleCols}, torch::kUInt8);
    uint8_t* w_ptr = fw0.data_ptr<uint8_t>();
    uint8_t* s_ptr = fs0.data_ptr<uint8_t>();
    for (int64_t sc = 0; sc < kFullVocab; ++sc) {
      for (int64_t c = 0; c < kCols; ++c) {
        w_ptr[sc * kCols + c] = static_cast<uint8_t>(c);
      }
      for (int64_t g = 0; g < kScaleCols; ++g) {
        s_ptr[sc * kScaleCols + g] = static_cast<uint8_t>(sc);
      }
    }
    torch::Tensor hashes_cpu = torch::zeros({kFullVocab, 2, 1}, torch::kInt32);
    int32_t* h_ptr = hashes_cpu.data_ptr<int32_t>();
    for (int64_t r = 0; r < kFullVocab; ++r) {
      h_ptr[r * 2] = static_cast<int32_t>(r);
      h_ptr[r * 2 + 1] = static_cast<int32_t>(255 - r);
    }
    torch::Tensor fout0 = torch::empty({kFullVocab, kCols}, out_opts);
    torch::Tensor fout1 = torch::empty({kFullVocab, kCols}, out_opts);
    musa::deepseek_v41_engram_cpu_lut_gather_2layers(
        hashes_cpu.to(device.unwrap()),
        fw0,
        fs0,
        /*row_start0=*/0,
        fw0,
        fs0,
        /*row_start1=*/0,
        fout0,
        fout1);
    std::array<float, 256> fp8_lut{};
    std::array<float, 256> scale_lut{};
    for (int32_t b = 0; b < 256; ++b) {
      const int32_t mag = b & 127;
      const int32_t exp = (mag >> 3) & 15;
      const float mant = static_cast<float>(mag & 7);
      float value = (exp > 0)
                        ? ((1.0f + mant * 0.125f) * std::ldexp(1.0f, exp - 7))
                        : (mant * (1.0f / 512.0f));
      if (mag == 127) {
        value = std::numeric_limits<float>::quiet_NaN();
      }
      if (b >= 128) {
        value = -value;
      }
      fp8_lut[static_cast<size_t>(b)] = value;
    }
    for (int32_t sc = 0; sc < 256; ++sc) {
      const uint32_t bits =
          (sc == 0)
              ? 0x00400000u
              : ((sc == 255) ? 0x7FC00000u : (static_cast<uint32_t>(sc) << 23));
      float factor = 0.0f;
      std::memcpy(&factor, &bits, sizeof(factor));
      scale_lut[static_cast<size_t>(sc)] = factor;
    }
    torch::Tensor expected0 = torch::empty({kFullVocab, kCols}, torch::kInt16);
    torch::Tensor expected1 = torch::empty({kFullVocab, kCols}, torch::kInt16);
    int16_t* e0_ptr = expected0.data_ptr<int16_t>();
    int16_t* e1_ptr = expected1.data_ptr<int16_t>();
    const auto pack_bf16 = [](float vf) -> int16_t {
      uint32_t bits = 0;
      std::memcpy(&bits, &vf, sizeof(bits));
      const uint16_t bf =
          ((bits & 0x7FFFFFFFu) > 0x7F800000u)
              ? static_cast<uint16_t>((bits >> 16) | 0x0040u)
              : static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >>
                                      16);
      return static_cast<int16_t>(bf);
    };
    for (int64_t r = 0; r < kFullVocab; ++r) {
      for (int64_t c = 0; c < kCols; ++c) {
        e0_ptr[r * kCols + c] = pack_bf16(fp8_lut[static_cast<size_t>(c)] *
                                          scale_lut[static_cast<size_t>(r)]);
        e1_ptr[r * kCols + c] =
            pack_bf16(fp8_lut[static_cast<size_t>(c)] *
                      scale_lut[static_cast<size_t>(255 - r)]);
      }
    }
    const auto expect_bf16_exact_modulo_nan_sign =
        [](const torch::Tensor& actual_bf16, const torch::Tensor& exp_i16) {
          const torch::Tensor act_i32 =
              actual_bf16.cpu().view(torch::kInt16).to(torch::kInt32) & 0xFFFF;
          const torch::Tensor exp_i32 = exp_i16.to(torch::kInt32) & 0xFFFF;
          const torch::Tensor exp_nan = (exp_i32 & 0x7FFF) > 0x7F80;
          const torch::Tensor act_nan = (act_i32 & 0x7FFF) > 0x7F80;
          EXPECT_TRUE(torch::equal(act_i32.masked_fill(exp_nan, 0),
                                   exp_i32.masked_fill(exp_nan, 0)));
          EXPECT_TRUE(torch::equal(act_nan, exp_nan));
        };
    expect_bf16_exact_modulo_nan_sign(fout0, expected0);
    expect_bf16_exact_modulo_nan_sign(fout1, expected1);
  }

  {
    SCOPED_TRACE("inplace_rope_transpose_qdq_ragged_meta_and_combine");
    torch::manual_seed(20261218);
    constexpr int64_t kRows = 73;
    const torch::Tensor inp =
        torch::randn({kRows, 64, 512}, torch::kBFloat16).to(device.unwrap());
    const torch::Tensor table =
        torch::randn({kRows + 16, 64}, torch::kFloat32).to(device.unwrap());
    for (const torch::ScalarType pos_dtype : {torch::kInt32, torch::kInt64}) {
      const torch::Tensor pos =
          torch::arange(kRows, pos_dtype).to(device.unwrap());
      const torch::Tensor ref =
          musa::deepseek_v41_rope_table_qdq(inp, pos, table, /*inverse=*/true);
      torch::Tensor inplace_buf = inp.clone();
      const torch::Tensor got = musa::deepseek_v41_rope_table_qdq_inplace(
          inplace_buf, pos, table, /*inverse=*/true);
      EXPECT_EQ(got.data_ptr(), inplace_buf.data_ptr());
      EXPECT_TRUE(torch::equal(got.cpu().view(torch::kInt16),
                               ref.cpu().view(torch::kInt16)));
    }

    constexpr int64_t kWideRows = 576;
    const torch::Tensor winp =
        torch::randn({kWideRows, 64, 512}, torch::kBFloat16)
            .to(device.unwrap());
    const torch::Tensor wtable =
        torch::randn({kWideRows + 16, 64}, torch::kFloat32).to(device.unwrap());
    for (const torch::ScalarType pos_dtype : {torch::kInt32, torch::kInt64}) {
      const torch::Tensor pos =
          torch::arange(kWideRows, pos_dtype).to(device.unwrap());
      const torch::Tensor rotated =
          musa::deepseek_v41_rope_table(winp, pos, wtable, /*inverse=*/true);
      const torch::Tensor expected =
          std::get<0>(
              musa::deepseek_v41_block32_qdq(rotated.reshape({-1, 512})))
              .view({kWideRows, 8, 4096})
              .transpose(0, 1)
              .contiguous();
      const torch::Tensor actual =
          musa::deepseek_v41_output_rope_qdq_transpose_bf16(winp, pos, wtable);
      EXPECT_EQ(actual.sizes(), expected.sizes());
      EXPECT_TRUE(torch::equal(actual.cpu().view(torch::kInt16),
                               expected.cpu().view(torch::kInt16)));
    }

    constexpr int64_t kGroups = 8;
    constexpr int64_t kTRows = 137;
    constexpr int64_t kInner = 1024;
    const torch::Tensor grouped =
        torch::randn({kGroups, kTRows, kInner}, torch::kBFloat16)
            .to(device.unwrap());
    const torch::Tensor t_expected = std::get<0>(
        musa::deepseek_v41_block32_qdq(grouped.transpose(0, 1)
                                           .reshape({kTRows, kGroups * kInner})
                                           .contiguous()));
    const torch::Tensor t_actual =
        musa::deepseek_v41_transpose_block32_qdq(grouped);
    EXPECT_EQ(t_actual.sizes(), t_expected.sizes());
    EXPECT_TRUE(torch::equal(t_actual.cpu().view(torch::kInt16),
                             t_expected.cpu().view(torch::kInt16)));

    constexpr int64_t kMetaRows = 300;
    constexpr int64_t kTopK = 6;
    constexpr int64_t kFirst = 48;
    constexpr int64_t kLocalExperts = 48;
    constexpr int64_t kWidth = 5120;
    constexpr int64_t kMInner = 2304;
    const torch::Tensor ids_cpu =
        torch::randint(0, 384, {kMetaRows, kTopK}, torch::kInt64);
    const torch::Tensor ids_dev = ids_cpu.to(device.unwrap());
    auto [counts, offsets, links, handle] =
        musa::deepseek_v41_prefill_ragged_metadata_begin_handle(
            ids_dev, kFirst, kLocalExperts, kWidth, kMInner);
    const int64_t total =
        musa::deepseek_v41_prefill_ragged_metadata_finish_handle(handle);
    const torch::Tensor counts_cpu = counts.cpu();
    const torch::Tensor offsets_cpu = offsets.cpu();
    std::vector<int32_t> expected_counts(kLocalExperts, 0);
    const int64_t* ids_ptr = ids_cpu.const_data_ptr<int64_t>();
    for (int64_t i = 0; i < ids_cpu.numel(); ++i) {
      const int64_t e = ids_ptr[i] - kFirst;
      if (e >= 0 && e < kLocalExperts) {
        ++expected_counts[static_cast<size_t>(e)];
      }
    }
    int32_t running = 0;
    constexpr int32_t kAlign = 128;
    for (int64_t e = 0; e < kLocalExperts; ++e) {
      EXPECT_EQ(counts_cpu[e].item<int32_t>(),
                expected_counts[static_cast<size_t>(e)]);
      EXPECT_EQ(offsets_cpu[e].item<int32_t>(), running);
      running +=
          ((expected_counts[static_cast<size_t>(e)] + kAlign - 1) / kAlign) *
          kAlign;
    }
    EXPECT_EQ(offsets_cpu[kLocalExperts].item<int32_t>(), running);
    EXPECT_EQ(total, static_cast<int64_t>(running));
    const char* ragged_dir = std::getenv("XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR");
    if (ragged_dir != nullptr && ragged_dir[0] != '\0') {
      const torch::Tensor x_dev =
          torch::randn({kMetaRows, kWidth}, torch::kBFloat16)
              .to(device.unwrap());
      const torch::Tensor w_dev =
          torch::rand({kMetaRows, kTopK}, torch::kFloat32).to(device.unwrap());
      const torch::Tensor gu_dev =
          torch::randint(
              -8, 8, {kLocalExperts, 2 * kMInner, kWidth / 2}, torch::kInt8)
              .to(device.unwrap());
      const torch::Tensor gs_dev =
          torch::full({kLocalExperts, 2 * kMInner, kWidth / 128},
                      0.01f,
                      torch::kBFloat16)
              .to(device.unwrap());
      const torch::Tensor dn_dev =
          torch::randint(
              -8, 8, {kLocalExperts, kWidth, kMInner / 2}, torch::kInt8)
              .to(device.unwrap());
      const torch::Tensor ds_dev =
          torch::full(
              {kLocalExperts, kWidth, kMInner / 128}, 0.01f, torch::kBFloat16)
              .to(device.unwrap());
      musa::DeepseekV41RaggedMetadata ref_meta =
          musa::deepseek_v41_prefill_ragged_metadata_begin(
              ids_dev, kFirst, kLocalExperts, kWidth, kMInner);
      const torch::Tensor ref_out =
          musa::deepseek_v41_prefill_ragged_experts(x_dev,
                                                    ids_dev,
                                                    w_dev,
                                                    gu_dev,
                                                    gs_dev,
                                                    dn_dev,
                                                    ds_dev,
                                                    kFirst,
                                                    /*a_scale=*/0.05,
                                                    /*b_scale=*/0.05,
                                                    /*scale=*/10.0,
                                                    ragged_dir,
                                                    /*output_bf16=*/true,
                                                    &ref_meta);
      const torch::Tensor prep_out =
          musa::deepseek_v41_prefill_ragged_experts_prepared(
              x_dev,
              ids_dev,
              w_dev,
              gu_dev,
              gs_dev,
              dn_dev,
              ds_dev,
              kFirst,
              /*a_scale=*/0.05,
              /*b_scale=*/0.05,
              /*scale=*/10.0,
              ragged_dir,
              /*output_bf16=*/true,
              counts,
              offsets,
              links,
              total);
      EXPECT_TRUE(torch::equal(prep_out.cpu().view(torch::kInt16),
                               ref_out.cpu().view(torch::kInt16)));

      {
        SCOPED_TRACE("const_scale_cross_stream_isolation");
        constexpr double kInputScale = 0.07;
        constexpr double kActivationScale = 0.09;
        const c10::musa::MUSAStream current_stream =
            c10::musa::getCurrentMUSAStream(device.unwrap().index());
        current_stream.synchronize();
        const std::array<c10::musa::MUSAStream, 2> streams{
            c10::musa::getStreamFromPool(), c10::musa::getStreamFromPool()};
        ASSERT_NE(streams[0].stream(), streams[1].stream());
        const auto run_on_stream =
            [&](const c10::musa::MUSAStream& stream) -> torch::Tensor {
          const c10::musa::MUSAStreamGuard stream_guard(stream);
          return musa::deepseek_v41_prefill_ragged_experts(
              x_dev,
              ids_dev,
              w_dev,
              gu_dev,
              gs_dev,
              dn_dev,
              ds_dev,
              kFirst,
              kInputScale,
              kActivationScale,
              /*scale=*/10.0,
              ragged_dir,
              /*output_bf16=*/true);
        };
        std::array<torch::Tensor, 2> stream_outputs;
        for (std::size_t i = 0; i < streams.size(); ++i) {
          stream_outputs[i] = run_on_stream(streams[i]);
        }
        streams[0].synchronize();
        streams[1].synchronize();

        const c10::musa::MUSAStream default_stream =
            c10::musa::getDefaultMUSAStream(device.unwrap().index());
        const torch::Tensor default_out = run_on_stream(default_stream);
        default_stream.synchronize();
        const torch::Tensor default_bits =
            default_out.cpu().view(torch::kInt16);
        for (const torch::Tensor& stream_output : stream_outputs) {
          EXPECT_TRUE(torch::equal(stream_output.cpu().view(torch::kInt16),
                                   default_bits));
        }
      }
    }

    constexpr int64_t kTokens = 17;
    constexpr int64_t kExperts = 4;
    constexpr int64_t kFirstExpert = 8;
    constexpr int64_t kCapacity = 12;
    for (const int64_t hidden :
         {static_cast<int64_t>(5120), static_cast<int64_t>(5124)}) {
      torch::manual_seed(20261218 + hidden);
      const torch::Tensor expert_out_cpu =
          torch::randn({kExperts, kCapacity, hidden}, torch::kBFloat16);
      const torch::Tensor expert_ids_cpu =
          torch::randint(kFirstExpert - 2,
                         kFirstExpert + kExperts + 2,
                         {kTokens, kTopK},
                         torch::kInt64);
      torch::Tensor route_rows_cpu =
          torch::full({kTokens, kTopK}, /*fill_value=*/-1, torch::kInt32);
      for (int64_t t = 0; t < kTokens; ++t) {
        for (int64_t s = 0; s < kTopK; ++s) {
          const int64_t eid = expert_ids_cpu[t][s].item<int64_t>();
          if (eid >= kFirstExpert && eid < kFirstExpert + kExperts) {
            route_rows_cpu[t][s] = static_cast<int32_t>((t + s) % kCapacity);
          }
        }
      }
      const torch::Tensor route_weights_cpu =
          torch::rand({kTokens, kTopK}, torch::kFloat32);
      const torch::Tensor actual =
          musa::deepseek_v41_w4a8_combine(expert_out_cpu.to(device.unwrap()),
                                          expert_ids_cpu.to(device.unwrap()),
                                          route_rows_cpu.to(device.unwrap()),
                                          route_weights_cpu.to(device.unwrap()),
                                          kFirstExpert,
                                          /*output_bf16=*/true)
              .cpu();
      torch::Tensor expected =
          torch::zeros({kTokens, hidden}, torch::kBFloat16);
      const auto eo_acc = expert_out_cpu.accessor<c10::BFloat16, 3>();
      const auto id_acc = expert_ids_cpu.accessor<int64_t, 2>();
      const auto rr_acc = route_rows_cpu.accessor<int32_t, 2>();
      const auto rw_acc = route_weights_cpu.accessor<float, 2>();
      auto ex_acc = expected.accessor<c10::BFloat16, 2>();
      for (int64_t t = 0; t < kTokens; ++t) {
        for (int64_t c = 0; c < hidden; ++c) {
          float acc = 0.0f;
          for (int64_t s = 0; s < kTopK; ++s) {
            const int32_t row = rr_acc[t][s];
            if (row >= 0) {
              const int64_t local_e = id_acc[t][s] - kFirstExpert;
              acc = std::fmaf(static_cast<float>(eo_acc[local_e][row][c]),
                              rw_acc[t][s],
                              acc);
            }
          }
          ex_acc[t][c] = static_cast<c10::BFloat16>(acc);
        }
      }
      EXPECT_TRUE(torch::equal(actual.view(torch::kInt16),
                               expected.view(torch::kInt16)));
    }
  }
}

TEST(MusaOpsApiTest, Dsv41W4a8RaggedDecodeFp8Pad16AndGatePackMatchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  const torch::Device dev = device.unwrap();

  {
    SCOPED_TRACE("w4a8_prewarm_zero_ids");
    musa::deepseek_v41_w4a8_prewarm_zero_ids(dev);
  }
  {
    SCOPED_TRACE("prefill_pack_unpack_fp8_gate_u8_roundtrip");
    const torch::Tensor fp8_u8 = torch::randint(
        0, 255, {5, 32}, torch::TensorOptions().dtype(torch::kUInt8));
    const torch::Tensor weights = torch::randn({5, 6}, torch::kFloat32);
    const torch::Tensor ids = torch::randint(
        0, 48, {5, 6}, torch::TensorOptions().dtype(torch::kInt64));
    const torch::Tensor packed = musa::deepseek_v41_prefill_pack_fp8_gate_u8(
        fp8_u8.to(dev), weights.to(dev), ids.to(dev));
    auto [out_fp8, out_w, out_ids] =
        musa::deepseek_v41_prefill_unpack_fp8_gate_u8(
            packed, /*hidden=*/32, /*topk=*/6);
    EXPECT_TRUE(torch::equal(out_fp8.cpu(), fp8_u8));
    EXPECT_TRUE(torch::equal(out_w.cpu(), weights));
    EXPECT_TRUE(torch::equal(out_ids.cpu(), ids));
  }
  {
    SCOPED_TRACE("mk_bf16_and_swiglu_rowwise_fp8_pad16");
    const torch::Tensor x =
        (torch::randn({5, 64}, torch::kFloat32) * 0.5f).to(torch::kBFloat16);
    auto [xfp8, xscale] = musa::v13_mk_bf16_to_rowwise_fp8_pad16(x.to(dev));
    EXPECT_EQ(xfp8.size(0), 16);
    EXPECT_EQ(xscale.size(0), 16);
    const torch::Tensor x_deq = xfp8.cpu().narrow(0, 0, 5).to(torch::kFloat32) *
                                xscale.cpu().narrow(0, 0, 5);
    EXPECT_TRUE(torch::allclose(x_deq, x.to(torch::kFloat32), 0.125, 0.05));
    EXPECT_EQ(xfp8.cpu()
                  .narrow(0, 5, 11)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);

    const torch::Tensor gu =
        (torch::randn({16, 64}, torch::kFloat32) * 0.5f).to(torch::kBFloat16);
    auto [sfp8, sscale] = musa::v13_mk_swiglu_rowwise_fp8_pad16(
        gu.to(dev), /*valid_rows=*/5, /*limit=*/7.0);
    EXPECT_EQ(sfp8.size(0), 16);
    EXPECT_EQ(sfp8.size(1), 32);
    const torch::Tensor g_f = gu.narrow(0, 0, 5)
                                  .narrow(1, 0, 32)
                                  .to(torch::kFloat32)
                                  .clamp(-7.0, 7.0);
    const torch::Tensor u_f = gu.narrow(0, 0, 5)
                                  .narrow(1, 32, 32)
                                  .to(torch::kFloat32)
                                  .clamp(-7.0, 7.0);
    const torch::Tensor sw_ref = g_f * torch::sigmoid(g_f) * u_f;
    const torch::Tensor sw_deq =
        sfp8.cpu().narrow(0, 0, 5).to(torch::kFloat32) *
        sscale.cpu().narrow(0, 0, 5);
    EXPECT_TRUE(torch::allclose(sw_deq, sw_ref, 0.15, 0.05));
    EXPECT_EQ(sfp8.cpu()
                  .narrow(0, 5, 11)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);
  }
  {
    SCOPED_TRACE("mk_out_rope_and_grouped_transpose_pad16");
    const torch::Tensor attn =
        torch::randn({3, 64, 512}, torch::kFloat32).to(torch::kBFloat16);
    const torch::Tensor pos = torch::tensor({0, 2, 5}, torch::kInt32);
    const torch::Tensor tbl = torch::zeros({16, 64}, torch::kFloat32);
    tbl.slice(1, 0, 32).fill_(1.0f);
    const torch::Tensor out_t = musa::v13_mk_out_rope_transpose_bf16_pad16(
        attn.to(dev), pos.to(dev), tbl.to(dev));
    EXPECT_EQ(out_t.sizes(), (torch::IntArrayRef{8, 16, 4096}));
    const torch::Tensor out_ref =
        attn.view({3, 8, 8, 512}).permute({1, 0, 2, 3}).reshape({8, 3, 4096});
    EXPECT_TRUE(torch::equal(out_t.cpu().narrow(1, 0, 3).view(torch::kInt16),
                             out_ref.view(torch::kInt16)));

    const torch::Tensor grp =
        (torch::randn({8, 16, 1024}, torch::kFloat32) * 0.5f)
            .to(torch::kBFloat16);
    auto [gfp8, gscale] = musa::v13_mk_grouped_transpose_rowwise_fp8_pad16(
        grp.to(dev), /*valid_rows=*/3);
    EXPECT_EQ(gfp8.sizes(), (torch::IntArrayRef{16, 8192}));
    const torch::Tensor g_ref =
        grp.narrow(1, 0, 3).permute({1, 0, 2}).reshape({3, 8192});
    const torch::Tensor g_deq = gfp8.cpu().narrow(0, 0, 3).to(torch::kFloat32) *
                                gscale.cpu().narrow(0, 0, 3);
    EXPECT_TRUE(torch::allclose(g_deq, g_ref.to(torch::kFloat32), 0.125, 0.05));
    EXPECT_EQ(gfp8.cpu()
                  .narrow(0, 3, 13)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);
  }
}

TEST(MusaOpsApiTest, Dsv41IndexerWideCandidatesAndW9ySmem1024MatchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  const torch::Device dev = device.unwrap();

  {
    SCOPED_TRACE("wide_candidates_over_4096_blocks");
    constexpr int64_t kBlockSize = 4;
    constexpr int64_t kBlocks = 4100;
    constexpr int64_t kWidth = kBlocks * kBlockSize;
    torch::Tensor scores = torch::full({2, kWidth}, -10.0f, torch::kFloat32);
    scores[0][10 * kBlockSize + 1] = 100.0f;
    scores[0][4097 * kBlockSize + 2] = 50.0f;
    scores[0][4098 * kBlockSize] = 25.0f;
    scores[1][5 * kBlockSize] = 90.0f;
    scores[1][4099 * kBlockSize + 3] = 80.0f;
    const torch::Tensor visible =
        torch::tensor({kWidth, kWidth}, torch::kInt32);
    const torch::Tensor actual =
        musa::deepseek_v41_indexer_candidates_native(
            scores.to(dev), visible.to(dev), /*topk_blocks=*/3, kBlockSize)
            .cpu();
    torch::Tensor expected = torch::zeros({2, kWidth}, torch::kBool);
    // The block containing the last visible token (4099) is pinned to +inf,
    // so top-3 keeps {10, 4097, 4099} on row 0 and {0, 5, 4099} on row 1.
    for (const int64_t blk : {10, 4097, 4099}) {
      expected[0]
          .slice(0, blk * kBlockSize, (blk + 1) * kBlockSize)
          .fill_(true);
    }
    for (const int64_t blk : {0, 5, 4099}) {
      expected[1]
          .slice(0, blk * kBlockSize, (blk + 1) * kBlockSize)
          .fill_(true);
    }
    EXPECT_TRUE(torch::equal(actual[0], expected[0]));
    EXPECT_TRUE(torch::equal(actual[1], expected[1]));
  }
  {
    SCOPED_TRACE("w9y_smem1024_bf16_select");
    constexpr int64_t kWidth = 2048;
    constexpr int64_t kTopK = 32;
    torch::Tensor raw = torch::arange(kWidth, torch::kFloat32);
    torch::Tensor s0 =
        torch::sin(raw * 0.13f).to(torch::kBFloat16).to(torch::kFloat32);
    torch::Tensor s1 =
        torch::cos(raw * 0.19f).to(torch::kBFloat16).to(torch::kFloat32);
    torch::Tensor scores = torch::stack({s0, s1}, 0);
    const torch::Tensor visible = torch::tensor({1800, 1500}, torch::kInt32);
    const torch::Tensor out =
        musa::deepseek_v41_indexer_select_bf16_native(scores.to(dev),
                                                      visible.to(dev),
                                                      kTopK,
                                                      std::nullopt,
                                                      /*pos_ratio=*/0)
            .cpu();
    for (int64_t q = 0; q < 2; ++q) {
      const int64_t lim = visible[q].item<int32_t>();
      torch::Tensor masked = scores[q].clone();
      masked.slice(0, lim, kWidth)
          .fill_(-std::numeric_limits<float>::infinity());
      const float ref_kth =
          std::get<0>(masked.topk(kTopK))[kTopK - 1].item<float>();
      std::vector<int32_t> picked;
      for (int64_t i = 0; i < kTopK; ++i) {
        const int32_t col = out[q][i].item<int32_t>();
        EXPECT_GE(col, 0);
        EXPECT_LT(col, lim);
        EXPECT_GE(scores[q][col].item<float>(), ref_kth);
        picked.push_back(col);
      }
      std::sort(picked.begin(), picked.end());
      EXPECT_EQ(std::adjacent_find(picked.begin(), picked.end()), picked.end());
    }
  }
}

TEST(MusaOpsApiTest, Dsv41Tp8NonGreedySamplingVitNormAndU8LutMatchReference) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  const torch::Device dev = device.unwrap();

  {
    SCOPED_TRACE("local_penalty_topk_and_merge_sample");
    torch::Tensor logits = torch::full({2, 256}, -2.0f, torch::kFloat32);
    logits[0][10] = 5.0f;
    logits[0][20] = 4.0f;
    logits[1][30] = 6.0f;
    logits[1][40] = 5.5f;
    torch::Tensor logits_gpu = logits.to(torch::kBFloat16).to(dev);
    const torch::Tensor uniq_ids =
        torch::tensor({{10, 0}, {0, 0}}, torch::kInt64).to(dev);
    const torch::Tensor uniq_cnt =
        torch::tensor({{2, 0}, {0, 0}}, torch::kInt32).to(dev);
    const torch::Tensor uniq_len = torch::tensor({1, 0}, torch::kInt32).to(dev);
    const torch::Tensor freq =
        torch::tensor({1.5f, 0.0f}, torch::kFloat32).to(dev);
    const torch::Tensor presence_penalty =
        torch::tensor({0.5f, 0.0f}, torch::kFloat32).to(dev);
    const torch::Tensor rep =
        torch::tensor({1.0f, 1.0f}, torch::kFloat32).to(dev);
    const torch::Tensor temp =
        torch::tensor({1.0f, 1.0f}, torch::kFloat32).to(dev);
    // Token 10 penalized: 5.0 - (2*1.5 + 0.5) = 1.5 < 4.0 (token 20 wins!)
    const torch::Tensor packed =
        musa::deepseek_v41_local_penalty_topk_bf16(logits_gpu,
                                                   /*vocab_offset=*/0,
                                                   /*k_out=*/4,
                                                   uniq_ids,
                                                   uniq_cnt,
                                                   uniq_len,
                                                   freq,
                                                   presence_penalty,
                                                   rep,
                                                   temp);
    const torch::Tensor gathered = packed.unsqueeze(0).contiguous();
    const torch::Tensor top_k = torch::tensor({2, 2}, torch::kInt64).to(dev);
    const torch::Tensor top_p =
        torch::tensor({1.0f, 1.0f}, torch::kFloat32).to(dev);
    const torch::Tensor do_sample =
        torch::tensor({false, true}, torch::kBool).to(dev);
    const torch::Tensor u =
        torch::tensor({0.0f, 0.99f}, torch::kFloat32).to(dev);
    auto [next_tok, sparse_ids, sparse_probs] =
        musa::deepseek_v41_merge_topk_topp_sample(
            gathered, top_k, top_p, do_sample, u, /*rng_seed=*/42);
    EXPECT_EQ(next_tok.cpu()[0].item<int64_t>(), 20);
    EXPECT_EQ(next_tok.cpu()[1].item<int64_t>(), 40);
    EXPECT_EQ(sparse_ids.size(0), 2);
    EXPECT_EQ(sparse_probs.size(0), 2);

    // Single-penalty independence across chunk8 (M=2), radix256 (M=4), and
    // generic large-vocab (V=16385), plus non-mutation on large vocab.
    const auto expect_packed_token = [](const torch::Tensor& packed_out,
                                        int64_t row,
                                        int32_t expected_tok,
                                        std::optional<float> expected_val) {
      const torch::Tensor cpu_row = packed_out.cpu().select(0, row);
      bool found = false;
      float found_val = 0.0f;
      for (int64_t j = 0; j < cpu_row.size(0); ++j) {
        if (cpu_row[j][1].item<int32_t>() == expected_tok) {
          const int32_t bits = cpu_row[j][0].item<int32_t>();
          std::memcpy(&found_val, &bits, sizeof(float));
          found = true;
          break;
        }
      }
      ASSERT_TRUE(found) << "row=" << row << " missing token " << expected_tok;
      if (expected_val.has_value()) {
        EXPECT_FLOAT_EQ(found_val, *expected_val);
      }
    };
    const auto check_single_penalty_path = [&](int64_t rows, int64_t vocab) {
      torch::Tensor case_logits =
          torch::full({rows, vocab}, -2.0f, torch::kFloat32);
      for (int64_t r = 0; r < rows; ++r) {
        case_logits[r][10] = 5.0f;
        case_logits[r][20] = 4.0f;
      }
      const torch::Tensor case_logits_orig = case_logits.to(torch::kBFloat16);
      const torch::Tensor case_logits_gpu = case_logits_orig.to(dev);
      const torch::Tensor case_uid =
          torch::full({rows, 1}, 10, torch::kInt64).to(dev);
      const torch::Tensor case_ucnt =
          torch::ones({rows, 1}, torch::kInt32).to(dev);
      const torch::Tensor case_ulen =
          torch::ones({rows}, torch::kInt32).to(dev);
      const torch::Tensor only_pen =
          torch::full({rows}, 2.0f, torch::kFloat32).to(dev);
      const torch::Tensor no_pen;
      const torch::Tensor no_temp;

      const torch::Tensor freq_only =
          musa::deepseek_v41_local_penalty_topk_bf16(case_logits_gpu,
                                                     /*vocab_offset=*/0,
                                                     /*k_out=*/4,
                                                     case_uid,
                                                     case_ucnt,
                                                     case_ulen,
                                                     only_pen,
                                                     no_pen,
                                                     no_pen,
                                                     no_temp);
      // Token 10 penalized: 5.0 - 1*2.0 = 3.0 < 4.0 (token 20 wins).
      expect_packed_token(freq_only, /*row=*/0, /*expected_tok=*/20, 4.0f);
      expect_packed_token(freq_only, /*row=*/0, /*expected_tok=*/10, 3.0f);

      const torch::Tensor pres_only =
          musa::deepseek_v41_local_penalty_topk_bf16(case_logits_gpu,
                                                     /*vocab_offset=*/0,
                                                     /*k_out=*/4,
                                                     case_uid,
                                                     case_ucnt,
                                                     case_ulen,
                                                     no_pen,
                                                     only_pen,
                                                     no_pen,
                                                     no_temp);
      expect_packed_token(pres_only, /*row=*/0, /*expected_tok=*/20, 4.0f);
      expect_packed_token(pres_only, /*row=*/0, /*expected_tok=*/10, 3.0f);
      EXPECT_TRUE(torch::equal(case_logits_gpu.cpu().view(torch::kInt16),
                               case_logits_orig.view(torch::kInt16)));
    };
    check_single_penalty_path(/*rows=*/2, /*vocab=*/256);
    check_single_penalty_path(/*rows=*/4, /*vocab=*/256);
    check_single_penalty_path(/*rows=*/1, /*vocab=*/16385);

    // Verify large-vocab temperature scaling + frequency penalty leaves caller
    // logits bit-identical.
    {
      torch::Tensor large_cpu = torch::full({1, 16385}, -2.0f, torch::kFloat32);
      large_cpu[0][10] = 5.0f;
      large_cpu[0][20] = 4.0f;
      const torch::Tensor large_orig = large_cpu.to(torch::kBFloat16);
      const torch::Tensor large_gpu = large_orig.to(dev);
      const torch::Tensor large_uid =
          torch::tensor({{10}}, torch::kInt64).to(dev);
      const torch::Tensor large_ucnt =
          torch::tensor({{2}}, torch::kInt32).to(dev);
      const torch::Tensor large_ulen =
          torch::tensor({1}, torch::kInt32).to(dev);
      const torch::Tensor large_freq =
          torch::tensor({1.0f}, torch::kFloat32).to(dev);
      const torch::Tensor large_temp =
          torch::tensor({2.0f}, torch::kFloat32).to(dev);
      const torch::Tensor empty_t;
      const torch::Tensor large_packed =
          musa::deepseek_v41_local_penalty_topk_bf16(large_gpu,
                                                     /*vocab_offset=*/0,
                                                     /*k_out=*/4,
                                                     large_uid,
                                                     large_ucnt,
                                                     large_ulen,
                                                     large_freq,
                                                     empty_t,
                                                     empty_t,
                                                     large_temp);
      // Token 10: (5.0 - 2.0) / 2.0 = 1.5; token 20: 4.0 / 2.0 = 2.0.
      expect_packed_token(large_packed, /*row=*/0, /*expected_tok=*/20, 2.0f);
      expect_packed_token(large_packed, /*row=*/0, /*expected_tok=*/10, 1.5f);
      EXPECT_TRUE(torch::equal(large_gpu.cpu().view(torch::kInt16),
                               large_orig.view(torch::kInt16)));
    }

    // Cross-stream isolation for chunk8 scratch buffers (M=2, V=256, k_out=4).
    {
      const c10::musa::MUSAStream s0 = c10::musa::getStreamFromPool();
      const c10::musa::MUSAStream s1 = c10::musa::getStreamFromPool();
      ASSERT_NE(s0.stream(), s1.stream());
      torch::Tensor a_cpu = torch::full({2, 256}, -2.0f, torch::kFloat32);
      a_cpu[0][11] = 6.0f;
      a_cpu[1][12] = 6.0f;
      torch::Tensor b_cpu = torch::full({2, 256}, -2.0f, torch::kFloat32);
      b_cpu[0][21] = 6.0f;
      b_cpu[1][22] = 6.0f;
      const torch::Tensor a_gpu = a_cpu.to(torch::kBFloat16).to(dev);
      const torch::Tensor b_gpu = b_cpu.to(torch::kBFloat16).to(dev);
      const torch::Tensor empty_t;
      constexpr int32_t kIters = 16;
      std::vector<torch::Tensor> outs_a;
      std::vector<torch::Tensor> outs_b;
      outs_a.reserve(kIters);
      outs_b.reserve(kIters);
      c10::musa::getCurrentMUSAStream(dev.index()).synchronize();
      for (int32_t i = 0; i < kIters; ++i) {
        {
          const c10::musa::MUSAStreamGuard g0(s0);
          outs_a.emplace_back(
              musa::deepseek_v41_local_penalty_topk_bf16(a_gpu,
                                                         /*vocab_offset=*/0,
                                                         /*k_out=*/4,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t));
        }
        {
          const c10::musa::MUSAStreamGuard g1(s1);
          outs_b.emplace_back(
              musa::deepseek_v41_local_penalty_topk_bf16(b_gpu,
                                                         /*vocab_offset=*/0,
                                                         /*k_out=*/4,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t,
                                                         empty_t));
        }
      }
      s0.synchronize();
      s1.synchronize();
      for (int32_t i = 0; i < kIters; ++i) {
        expect_packed_token(outs_a[i], /*row=*/0, /*expected_tok=*/11, 6.0f);
        expect_packed_token(outs_a[i], /*row=*/1, /*expected_tok=*/12, 6.0f);
        expect_packed_token(outs_b[i], /*row=*/0, /*expected_tok=*/21, 6.0f);
        expect_packed_token(outs_b[i], /*row=*/1, /*expected_tok=*/22, 6.0f);
      }
    }
  }
  {
    SCOPED_TRACE("mk_u8_to_bf16_norm_lut_exact");
    const torch::Tensor u8 =
        torch::arange(256, torch::kInt64).to(torch::kUInt8);
    const torch::Tensor actual =
        musa::deepseek_v41_u8_to_bf16_norm_lut(u8.to(dev)).cpu();
    const torch::Tensor expected =
        (((torch::arange(256, torch::kFloat32) / 255.0f) - 0.5f) / 0.5f)
            .to(torch::kBFloat16);
    EXPECT_TRUE(
        torch::equal(actual.view(torch::kInt16), expected.view(torch::kInt16)));
  }
  {
    SCOPED_TRACE("vit_add_bias_and_add_rmsnorm_inplace");
    constexpr int64_t kRows = 2;
    constexpr int64_t kHidden = 256;
    const torch::Tensor x_orig =
        torch::randn({kRows, kHidden}, torch::kFloat32).to(torch::kBFloat16);
    const torch::Tensor bias =
        torch::randn({kHidden}, torch::kFloat32).to(torch::kBFloat16);
    const torch::Tensor w = torch::ones({kHidden}, torch::kFloat32);
    torch::Tensor x_gpu = x_orig.clone().to(dev);
    const torch::Tensor out_b =
        musa::deepseek_v41_vit_add_bias_rmsnorm_inplace(
            x_gpu, bias.to(dev), w.to(dev), /*eps=*/1e-6)
            .cpu();
    const torch::Tensor sum_ref =
        (x_orig.to(torch::kFloat32) + bias.to(torch::kFloat32))
            .to(torch::kBFloat16);
    EXPECT_TRUE(torch::allclose(x_gpu.cpu().to(torch::kFloat32),
                                sum_ref.to(torch::kFloat32),
                                1e-2,
                                1e-2));
    const torch::Tensor sf = sum_ref.to(torch::kFloat32);
    const torch::Tensor rms_ref =
        sf * torch::rsqrt(sf.pow(2).mean(-1, true) + 1e-6f);
    EXPECT_TRUE(
        torch::allclose(out_b.to(torch::kFloat32), rms_ref, 2e-2, 2e-2));

    const torch::Tensor add =
        torch::randn({kRows, kHidden}, torch::kFloat32).to(torch::kBFloat16);
    torch::Tensor x2_gpu = x_orig.clone().to(dev);
    const torch::Tensor out_a =
        musa::deepseek_v41_vit_add_rmsnorm_inplace(
            x2_gpu, add.to(dev), w.to(dev), /*eps=*/1e-6)
            .cpu();
    const torch::Tensor sum2_ref =
        (x_orig.to(torch::kFloat32) + add.to(torch::kFloat32))
            .to(torch::kBFloat16);
    const torch::Tensor sf2 = sum2_ref.to(torch::kFloat32);
    const torch::Tensor rms2_ref =
        sf2 * torch::rsqrt(sf2.pow(2).mean(-1, true) + 1e-6f);
    EXPECT_TRUE(
        torch::allclose(x2_gpu.cpu().to(torch::kFloat32), sf2, 1e-2, 1e-2));
    EXPECT_TRUE(
        torch::allclose(out_a.to(torch::kFloat32), rms2_ref, 2e-2, 2e-2));
  }
}

TEST(MusaOpsApiTest, Dsv41OptKernelsRowwiseSwigluPenaltyAndMarkovMatchRef) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const torch::Device dev = device.unwrap();
  torch::manual_seed(20261222);

  {
    SCOPED_TRACE("l8c_fp8_rowwise_1pass_k6k");
    const torch::Tensor x =
        (torch::randn({5, 5120}, torch::kFloat32) * 0.5f).to(torch::kBFloat16);
    auto [fp8, scale] = musa::v13_mk_bf16_to_rowwise_fp8_pad16(x.to(dev));
    EXPECT_EQ(fp8.sizes(), torch::IntArrayRef({16, 5120}));
    const torch::Tensor deq = fp8.cpu().narrow(0, 0, 5).to(torch::kFloat32) *
                              scale.cpu().narrow(0, 0, 5);
    EXPECT_TRUE(torch::allclose(deq, x.to(torch::kFloat32), 0.15, 0.05));
    EXPECT_EQ(fp8.cpu()
                  .narrow(0, 5, 11)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);
  }
  {
    SCOPED_TRACE("l8h_swiglu_rowwise_fp8_1iter");
    const torch::Tensor gu =
        (torch::randn({16, 4608}, torch::kFloat32) * 0.4f).to(torch::kBFloat16);
    auto [fp8, scale] = musa::v13_mk_swiglu_rowwise_fp8_pad16(
        gu.to(dev), /*valid_rows=*/5, /*limit=*/7.0);
    EXPECT_EQ(fp8.sizes(), torch::IntArrayRef({16, 2304}));
    const torch::Tensor g = gu.narrow(0, 0, 5)
                                .narrow(1, 0, 2304)
                                .to(torch::kFloat32)
                                .clamp_max(7.0);
    const torch::Tensor u = gu.narrow(0, 0, 5)
                                .narrow(1, 2304, 2304)
                                .to(torch::kFloat32)
                                .clamp(-7.0, 7.0);
    const torch::Tensor ref = torch::silu(g) * u;
    const torch::Tensor deq = fp8.cpu().narrow(0, 0, 5).to(torch::kFloat32) *
                              scale.cpu().narrow(0, 0, 5);
    EXPECT_TRUE(torch::allclose(deq, ref, 0.15, 0.05));
  }
  {
    SCOPED_TRACE("l9b_fast_penalty_topk_with_ties");
    constexpr int64_t kV = 4096;
    constexpr int64_t kOut = 8;
    torch::Tensor logits_cpu = torch::full({1, kV}, -2.0f, torch::kBFloat16);
    logits_cpu[0][10] = 5.0f;  // penalized by 3*0.5 -> 3.5f
    logits_cpu[0][20] = 4.0f;
    logits_cpu[0][30] = 4.0f;
    logits_cpu[0][40] = 4.0f;
    logits_cpu[0][50] = 3.0f;
    logits_cpu[0][60] = 3.0f;
    logits_cpu[0][70] = 3.0f;
    logits_cpu[0][80] = 3.0f;
    logits_cpu[0][90] = 3.2f;  // penalized by 3*0.5 -> 1.7f (must drop out)
    torch::Tensor pen_cpu = torch::zeros({2, kV}, torch::kInt16);
    pen_cpu[0][10] = 3;
    pen_cpu[0][90] = 3;
    torch::Tensor logits_dev = logits_cpu.to(dev);
    torch::Tensor packed =
        torch::empty({1, kOut, 2}, logits_dev.options().dtype(torch::kInt32));
    auto i32_dev = logits_dev.options().dtype(torch::kInt32);
    auto f32_dev = logits_dev.options().dtype(torch::kFloat32);
    musa::deepseek_v41_local_penalty_topk_table_bf16_out(
        logits_dev,
        /*vocab_offset=*/100,
        kOut,
        pen_cpu.to(dev),
        torch::tensor({0}, i32_dev),
        torch::tensor({0.5f}, f32_dev),
        torch::tensor({0.5f}, f32_dev),
        torch::tensor({1.0f}, f32_dev),
        torch::tensor({1.0f}, f32_dev),
        /*B=*/1,
        /*Q=*/1,
        packed);
    const torch::Tensor p_cpu = packed.cpu().reshape({kOut, 2});
    std::vector<std::pair<int32_t, float>> pairs;
    std::vector<int32_t> ids;
    std::vector<float> scores;
    for (int64_t i = 0; i < kOut; ++i) {
      const int32_t bits = p_cpu[i][0].item<int32_t>();
      float score = 0.0f;
      std::memcpy(&score, &bits, sizeof(score));
      const int32_t id = p_cpu[i][1].item<int32_t>();
      pairs.emplace_back(id, score);
      ids.push_back(id);
      scores.push_back(score);
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids,
              (std::vector<int32_t>{110, 120, 130, 140, 150, 160, 170, 180}));
    std::sort(scores.begin(), scores.end(), std::greater<float>());
    EXPECT_EQ(
        scores,
        (std::vector<float>{4.0f, 4.0f, 4.0f, 3.5f, 3.0f, 3.0f, 3.0f, 3.0f}));
    for (const auto& [id, score] : pairs) {
      if (id == 110) {
        EXPECT_FLOAT_EQ(score, 3.5f);
      } else if (id == 120 || id == 130 || id == 140) {
        EXPECT_FLOAT_EQ(score, 4.0f);
      } else {
        EXPECT_FLOAT_EQ(score, 3.0f);
      }
    }
  }
  {
    SCOPED_TRACE("l9a_markov_top2_split_and_unaligned");
    const std::array<std::tuple<int64_t, int64_t, int64_t>, 3> cases{{
        {8, 4096, 1000},   // exercises split-4 on both 56-MP and 60-MP
        {10, 4096, 1000},  // split-4 on 60-MP, w8o fallback on 56-MP
        {4, 4097, 3},      // odd v_local + unaligned slice scalar fallback
    }};
    for (const auto& [kB, kV, vocab_offset] : cases) {
      SCOPED_TRACE(testing::Message()
                   << "B=" << kB << " V=" << kV << " off=" << vocab_offset);
      const bool use_unaligned_slice = (kV & 7) != 0;
      const torch::Tensor bl_full =
          (torch::randn({kB, kV + (use_unaligned_slice ? 1 : 0)},
                        torch::kFloat32) *
           0.5f)
              .to(torch::kBFloat16);
      const torch::Tensor bl =
          use_unaligned_slice ? bl_full.narrow(1, 1, kV).contiguous() : bl_full;
      const torch::Tensor prev = torch::randint(0, 64, {kB}, torch::kInt64);
      const torch::Tensor emb =
          (torch::randn({64, 256}, torch::kFloat32) * 0.1f)
              .to(torch::kBFloat16);
      const torch::Tensor head =
          (torch::randn({kV, 256}, torch::kFloat32) * 0.1f)
              .to(torch::kBFloat16);
      torch::Tensor packed = torch::empty(
          {kB, 4}, torch::TensorOptions().device(dev).dtype(torch::kInt32));
      musa::deepseek_v41_dspark_markov_local_pack_top2(bl.to(dev),
                                                       prev.to(dev),
                                                       emb.to(dev),
                                                       head.to(dev),
                                                       vocab_offset,
                                                       /*fp32_logits=*/false,
                                                       packed);
      const torch::Tensor bias_cpu =
          torch::linear(torch::embedding(emb, prev), head);
      const torch::Tensor ref_logits =
          (bl.to(torch::kFloat32) + bias_cpu.to(torch::kFloat32))
              .to(torch::kBFloat16)
              .to(torch::kFloat32);
      const auto [ref_vals, ref_idx] = ref_logits.topk(2, -1);
      const torch::Tensor got = packed.cpu();
      for (int64_t b = 0; b < kB; ++b) {
        const int32_t bits0 = got[b][0].item<int32_t>();
        const int32_t bits1 = got[b][2].item<int32_t>();
        float val0 = 0.0f;
        float val1 = 0.0f;
        std::memcpy(&val0, &bits0, sizeof(val0));
        std::memcpy(&val1, &bits1, sizeof(val1));
        EXPECT_FLOAT_EQ(val0, ref_vals[b][0].item<float>());
        EXPECT_FLOAT_EQ(val1, ref_vals[b][1].item<float>());
        EXPECT_EQ(got[b][1].item<int32_t>(),
                  ref_idx[b][0].item<int32_t>() + vocab_offset);
        EXPECT_EQ(got[b][3].item<int32_t>(),
                  ref_idx[b][1].item<int32_t>() + vocab_offset);
      }
    }
  }
}

TEST(MusaOpsApiTest, Dsv41AsyncQ6EngramOverlapAndDecodeParMatchSync) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const torch::Device dev = device.unwrap();
  torch::manual_seed(20261223);
  constexpr int64_t kRows = 36;
  constexpr int64_t kVocab = 128;
  constexpr int64_t kCols = 32;
  const auto bf16_opts =
      torch::TensorOptions().device(dev).dtype(torch::kBFloat16);
  const auto i32_opts = torch::TensorOptions().device(dev).dtype(torch::kInt32);
  const auto i64_opts = torch::TensorOptions().device(dev).dtype(torch::kInt64);
  const torch::Tensor src_tokens = torch::arange(1, kRows + 1, i32_opts);
  const torch::Tensor src_pos = torch::arange(0, 6, i64_opts).repeat({6});
  const torch::Tensor src_swa =
      torch::tensor({{0, 1}, {2, 3}, {0, 1}, {2, 3}, {0, 1}, {2, 3}}, i32_opts);
  const torch::Tensor eng_history = torch::zeros({64}, i32_opts);
  const torch::Tensor token_map = torch::arange(0, 64, i64_opts);
  const torch::Tensor mults =
      torch::tensor({{3, 5, 7, 11}, {13, 17, 19, 23}}, i64_opts);
  const torch::Tensor primes = torch::full({2, 3, 8}, kVocab, i64_opts);
  torch::Tensor eng_offsets = torch::zeros({2, 24}, i64_opts);
  eng_offsets[1].fill_(8);
  const torch::Tensor w0 =
      torch::randint(0, 120, {kVocab, kCols}, torch::kUInt8);
  const torch::Tensor s0 = torch::randint(100, 140, {kVocab, 1}, torch::kUInt8);
  const torch::Tensor w1 =
      torch::randint(0, 120, {kVocab, kCols}, torch::kUInt8);
  const torch::Tensor s1 = torch::randint(100, 140, {kVocab, 1}, torch::kUInt8);
  constexpr int64_t kRowStart1 = 8;
  torch::Tensor ref0 = torch::empty({kRows, 3 * kCols}, bf16_opts);
  torch::Tensor ref1 = torch::empty({kRows, 3 * kCols}, bf16_opts);
  musa::deepseek_v41_w6r_q6_replay_prepare(
      src_tokens,
      torch::zeros({kRows}, i64_opts),
      src_pos,
      torch::zeros({kRows}, i64_opts),
      src_swa,
      torch::full({6, 3}, 9, i32_opts),
      2,
      std::nullopt,
      std::nullopt,
      0,
      std::nullopt,
      std::nullopt,
      0,
      eng_history,
      token_map,
      mults,
      primes,
      eng_offsets,
      std::nullopt,
      std::nullopt,
      0,
      0,
      16,
      w0,
      s0,
      0,
      w1,
      s1,
      kRowStart1,
      torch::zeros({kRows, 2, 3}, i32_opts),
      torch::zeros({kRows}, i32_opts.dtype(torch::kBool)),
      torch::zeros({kRows}, i32_opts),
      torch::zeros({kRows}, i64_opts),
      ref0,
      ref1,
      false);
  const auto stream = c10::musa::getCurrentMUSAStream(dev.index());
  stream.synchronize();
  ASSERT_GT(ref0.cpu().to(torch::kFloat32).abs().sum().item<float>(), 0.0f);
  ASSERT_GT(ref1.cpu().to(torch::kFloat32).abs().sum().item<float>(), 0.0f);
  EXPECT_FALSE(torch::equal(ref0.cpu().view(torch::kInt16),
                            ref1.cpu().view(torch::kInt16)));

  for (const bool par : {false, true}) {
    SCOPED_TRACE(par ? "decode_par_true" : "decode_par_false");
    torch::Tensor out0 = torch::zeros({kRows, 3 * kCols}, bf16_opts);
    torch::Tensor out1 = torch::zeros({kRows, 3 * kCols}, bf16_opts);
    torch::Tensor ready = torch::zeros({2}, i32_opts);
    torch::Tensor expected = torch::zeros({1}, i32_opts);
    const auto t0 = std::chrono::steady_clock::now();
    musa::deepseek_v41_engram_decode_prepare_async_start(
        src_tokens,
        torch::zeros({kRows}, i64_opts),
        src_pos,
        torch::zeros({kRows}, i64_opts),
        src_swa,
        torch::full({6, 3}, 9, i32_opts),
        /*prev_swa_cols=*/2,
        /*src_comp0_table=*/std::nullopt,
        /*dst_comp0_table=*/std::nullopt,
        /*prev_comp0_cols=*/0,
        /*src_comp1_table=*/std::nullopt,
        /*dst_comp1_table=*/std::nullopt,
        /*prev_comp1_cols=*/0,
        eng_history,
        token_map,
        mults,
        primes,
        eng_offsets,
        /*lookback=*/std::nullopt,
        /*lookback_positions=*/std::nullopt,
        /*pad_id=*/0,
        /*head_start=*/0,
        /*page_size=*/16,
        torch::zeros({kRows, 2, 3}, i32_opts),
        torch::zeros({kRows}, i32_opts.dtype(torch::kBool)),
        torch::zeros({kRows}, i32_opts),
        torch::zeros({kRows}, i64_opts),
        expected,
        /*fuse_branch_a_history=*/false);
    musa::deepseek_v41_engram_wait_ready(ready, expected, /*layer_idx=*/0);
    musa::deepseek_v41_engram_wait_ready(ready, expected, /*layer_idx=*/1);
    musa::deepseek_v41_engram_decode_prepare_async_finish(w0,
                                                          s0,
                                                          /*row_start0=*/0,
                                                          w1,
                                                          s1,
                                                          kRowStart1,
                                                          out0,
                                                          out1,
                                                          ready,
                                                          par);
    // Back-to-back second step without host stream sync exercises
    // prev_replay_done cross-step ordering.
    torch::Tensor out0_s2 = torch::zeros({kRows, 3 * kCols}, bf16_opts);
    torch::Tensor out1_s2 = torch::zeros({kRows, 3 * kCols}, bf16_opts);
    torch::Tensor expected_s2 = torch::zeros({1}, i32_opts);
    musa::deepseek_v41_engram_decode_prepare_async_start(
        src_tokens,
        torch::zeros({kRows}, i64_opts),
        src_pos,
        torch::zeros({kRows}, i64_opts),
        src_swa,
        torch::full({6, 3}, 9, i32_opts),
        /*prev_swa_cols=*/2,
        /*src_comp0_table=*/std::nullopt,
        /*dst_comp0_table=*/std::nullopt,
        /*prev_comp0_cols=*/0,
        /*src_comp1_table=*/std::nullopt,
        /*dst_comp1_table=*/std::nullopt,
        /*prev_comp1_cols=*/0,
        eng_history,
        token_map,
        mults,
        primes,
        eng_offsets,
        /*lookback=*/std::nullopt,
        /*lookback_positions=*/std::nullopt,
        /*pad_id=*/0,
        /*head_start=*/0,
        /*page_size=*/16,
        torch::zeros({kRows, 2, 3}, i32_opts),
        torch::zeros({kRows}, i32_opts.dtype(torch::kBool)),
        torch::zeros({kRows}, i32_opts),
        torch::zeros({kRows}, i64_opts),
        expected_s2,
        /*fuse_branch_a_history=*/false);
    musa::deepseek_v41_engram_wait_ready(ready, expected_s2, /*layer_idx=*/0);
    musa::deepseek_v41_engram_wait_ready(ready, expected_s2, /*layer_idx=*/1);
    musa::deepseek_v41_engram_decode_prepare_async_finish(w0,
                                                          s0,
                                                          /*row_start0=*/0,
                                                          w1,
                                                          s1,
                                                          kRowStart1,
                                                          out0_s2,
                                                          out1_s2,
                                                          ready,
                                                          par);
    stream.synchronize();
    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
            .count();
    EXPECT_LT(elapsed_s, 5.0);
    const int32_t exp1 = expected.cpu().item<int32_t>();
    const int32_t exp2 = expected_s2.cpu().item<int32_t>();
    const torch::Tensor ready_cpu = ready.cpu();
    EXPECT_GT(exp1, 0);
    EXPECT_GT(exp2, exp1);
    EXPECT_EQ(ready_cpu[0].item<int32_t>(), exp2);
    EXPECT_EQ(ready_cpu[1].item<int32_t>(), exp2);
    EXPECT_TRUE(torch::equal(out0.cpu().view(torch::kInt16),
                             ref0.cpu().view(torch::kInt16)));
    EXPECT_TRUE(torch::equal(out1.cpu().view(torch::kInt16),
                             ref1.cpu().view(torch::kInt16)));
    EXPECT_TRUE(torch::equal(out0_s2.cpu().view(torch::kInt16),
                             ref0.cpu().view(torch::kInt16)));
    EXPECT_TRUE(torch::equal(out1_s2.cpu().view(torch::kInt16),
                             ref1.cpu().view(torch::kInt16)));
  }

  // Verify explicit Torch schema default arg (9 args) and async_abort reset.
  ensure_xllm_ops_registered();
  const auto finish_op = c10::Dispatcher::singleton().findSchemaOrThrow(
      "xllm_ops::deepseek_v41_engram_decode_prepare_async_finish", "");
  ASSERT_EQ(finish_op.schema().arguments().size(), 10u);
  ASSERT_TRUE(finish_op.schema().arguments()[9].default_value().has_value());
  EXPECT_FALSE(finish_op.schema().arguments()[9].default_value()->toBool());
  torch::Tensor abort_out0 = torch::zeros({kRows, 3 * kCols}, bf16_opts);
  torch::Tensor abort_out1 = torch::zeros({kRows, 3 * kCols}, bf16_opts);
  torch::Tensor abort_ready = torch::zeros({2}, i32_opts);
  torch::Tensor abort_expected = torch::zeros({1}, i32_opts);
  musa::deepseek_v41_engram_decode_prepare_async_start(
      src_tokens,
      torch::zeros({kRows}, i64_opts),
      src_pos,
      torch::zeros({kRows}, i64_opts),
      src_swa,
      torch::full({6, 3}, 9, i32_opts),
      2,
      std::nullopt,
      std::nullopt,
      0,
      std::nullopt,
      std::nullopt,
      0,
      eng_history,
      token_map,
      mults,
      primes,
      eng_offsets,
      std::nullopt,
      std::nullopt,
      0,
      0,
      16,
      torch::zeros({kRows, 2, 3}, i32_opts),
      torch::zeros({kRows}, i32_opts.dtype(torch::kBool)),
      torch::zeros({kRows}, i32_opts),
      torch::zeros({kRows}, i64_opts),
      abort_expected,
      false);
  musa::deepseek_v41_engram_decode_prepare_async_abort(abort_expected);
  musa::deepseek_v41_engram_decode_prepare_async_start(
      src_tokens,
      torch::zeros({kRows}, i64_opts),
      src_pos,
      torch::zeros({kRows}, i64_opts),
      src_swa,
      torch::full({6, 3}, 9, i32_opts),
      2,
      std::nullopt,
      std::nullopt,
      0,
      std::nullopt,
      std::nullopt,
      0,
      eng_history,
      token_map,
      mults,
      primes,
      eng_offsets,
      std::nullopt,
      std::nullopt,
      0,
      0,
      16,
      torch::zeros({kRows, 2, 3}, i32_opts),
      torch::zeros({kRows}, i32_opts.dtype(torch::kBool)),
      torch::zeros({kRows}, i32_opts),
      torch::zeros({kRows}, i64_opts),
      abort_expected,
      false);
  musa::deepseek_v41_engram_wait_ready(abort_ready, abort_expected, 0);
  musa::deepseek_v41_engram_wait_ready(abort_ready, abort_expected, 1);
  std::vector<torch::IValue> finish_stack{w0,
                                          s0,
                                          int64_t{0},
                                          w1,
                                          s1,
                                          kRowStart1,
                                          abort_out0,
                                          abort_out1,
                                          abort_ready,
                                          false};
  finish_op.callBoxed(&finish_stack);
  stream.synchronize();
  EXPECT_TRUE(torch::equal(abort_out0.cpu().view(torch::kInt16),
                           ref0.cpu().view(torch::kInt16)));
  EXPECT_TRUE(torch::equal(abort_out1.cpu().view(torch::kInt16),
                           ref1.cpu().view(torch::kInt16)));
}

TEST(MusaOpsApiTest, Dsv41EngramWaitReadyExitsOnNegativeAbortFlag) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto dev = device.unwrap();
  const auto i32_opts = torch::TensorOptions().device(dev).dtype(torch::kInt32);
  torch::Tensor ready_abort = torch::tensor({-1, 0}, i32_opts);
  torch::Tensor expected_pos = torch::tensor({5}, i32_opts);
  torch::Tensor ready_zero = torch::tensor({0, 0}, i32_opts);
  torch::Tensor expected_abort = torch::tensor({-1}, i32_opts);
  torch::Tensor ready_met = torch::tensor({5, 7}, i32_opts);
  torch::Tensor ready_poisoned = torch::tensor({-2, 0}, i32_opts);
  const auto t0 = std::chrono::steady_clock::now();
  musa::deepseek_v41_engram_wait_ready(
      ready_abort, expected_pos, /*layer_idx=*/0);
  musa::deepseek_v41_engram_wait_ready(
      ready_zero, expected_abort, /*layer_idx=*/1);
  musa::deepseek_v41_engram_wait_ready(
      ready_met, expected_pos, /*layer_idx=*/0);
  musa::deepseek_v41_engram_wait_ready(
      ready_met, expected_pos, /*layer_idx=*/1);
  musa::deepseek_v41_engram_wait_ready(
      ready_poisoned, expected_pos, /*layer_idx=*/0);
  c10::musa::getCurrentMUSAStream(dev.index()).synchronize();
  const double elapsed_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  EXPECT_LT(elapsed_s, 5.0);
  EXPECT_EQ(ready_abort.cpu()[0].item<int32_t>(), -1);
  EXPECT_EQ(ready_abort.cpu()[1].item<int32_t>(), 0);
  EXPECT_EQ(ready_zero.cpu()[0].item<int32_t>(), 0);
  EXPECT_EQ(ready_zero.cpu()[1].item<int32_t>(), 0);
  EXPECT_EQ(ready_poisoned.cpu()[0].item<int32_t>(), -2);

  // Verify capturing engram_wait_ready across many MUSA graphs does not bloat
  // driver-side HBM allocations outside PyTorch's caching allocator.
  size_t free_before = 0;
  size_t total_mem = 0;
  ASSERT_EQ(musaMemGetInfo(&free_before, &total_mem), musaSuccess);
  auto stream =
      c10::musa::getStreamFromPool(/*isHighPriority=*/false, dev.index());
  const auto pool = at::musa::graph_pool_handle();
  std::vector<std::unique_ptr<at::musa::MUSAGraph>> graphs;
  graphs.reserve(80);
  for (int i = 0; i < 80; ++i) {
    auto g = std::make_unique<at::musa::MUSAGraph>();
    {
      c10::musa::MUSAStreamGuard guard(stream);
      g->capture_begin(pool, musaStreamCaptureModeThreadLocal);
      musa::deepseek_v41_engram_wait_ready(ready_met, expected_pos, 0);
      musa::deepseek_v41_engram_wait_ready(ready_met, expected_pos, 1);
      g->capture_end();
    }
    graphs.emplace_back(std::move(g));
    if ((i + 1) % 20 == 0) {
      size_t free_now = 0;
      size_t total_now = 0;
      ASSERT_EQ(musaMemGetInfo(&free_now, &total_now), musaSuccess);
      const double delta_mib =
          static_cast<double>(free_before - free_now) / (1024.0 * 1024.0);
      std::cout << "[EngramWaitReadyGraphMem] graphs=" << (i + 1)
                << " delta_mib=" << delta_mib << std::endl;
    }
  }
  size_t free_after = 0;
  size_t total_after = 0;
  ASSERT_EQ(musaMemGetInfo(&free_after, &total_after), musaSuccess);
  const double total_delta_mib =
      (free_before >= free_after)
          ? static_cast<double>(free_before - free_after) / (1024.0 * 1024.0)
          : 0.0;
  // S5000 baseline without __trap() is ~380 MiB (~4.0 MiB/graph + ~59 MiB
  // initial pool); with __trap() this jumped to 5609.7 MiB (~68.1 MiB/graph).
  EXPECT_LT(total_delta_mib, 512.0) << "80-graph wait_ready HBM delta MiB";
  for (auto& g : graphs) {
    g->reset();
  }
  stream.synchronize();
}

TEST(MusaOpsApiTest, Dsv41PrefillRaggedExpertsOutputRowAlign) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const auto dev = device.unwrap();
  torch::manual_seed(20261223);
  constexpr int64_t kRows = 5;
  constexpr int64_t kTopK = 6;
  constexpr int64_t kLocalExperts = 48;
  constexpr int64_t kWidth = 5120;
  constexpr int64_t kInner = 2304;
  const torch::Tensor x_dev =
      torch::randn({kRows, kWidth},
                   torch::TensorOptions().device(dev).dtype(torch::kBFloat16));
  const torch::Tensor ids_dev =
      torch::arange(kRows * kTopK,
                    torch::TensorOptions().device(dev).dtype(torch::kInt64))
          .remainder(kLocalExperts)
          .view({kRows, kTopK});
  const torch::Tensor w_dev =
      torch::full({kRows, kTopK},
                  1.0f / static_cast<float>(kTopK),
                  torch::TensorOptions().device(dev).dtype(torch::kFloat32));
  const torch::Tensor gu_dev =
      torch::randint(-8,
                     8,
                     {kLocalExperts, 2 * kInner, kWidth / 2},
                     torch::TensorOptions().device(dev).dtype(torch::kInt8));
  const torch::Tensor gs_dev =
      torch::full({kLocalExperts, 2 * kInner, kWidth / 128},
                  0.01f,
                  torch::TensorOptions().device(dev).dtype(torch::kBFloat16));
  const torch::Tensor dn_dev =
      torch::randint(-8,
                     8,
                     {kLocalExperts, kWidth, kInner / 2},
                     torch::TensorOptions().device(dev).dtype(torch::kInt8));
  const torch::Tensor ds_dev =
      torch::full({kLocalExperts, kWidth, kInner / 128},
                  0.01f,
                  torch::TensorOptions().device(dev).dtype(torch::kBFloat16));

  for (const bool out_bf16 : {true, false}) {
    SCOPED_TRACE(out_bf16 ? "output_bf16_true" : "output_bf16_false");
    const auto expect_dtype = out_bf16 ? torch::kBFloat16 : torch::kFloat32;
    const torch::Tensor empty_unaligned =
        musa::deepseek_v41_prefill_ragged_experts(x_dev,
                                                  ids_dev,
                                                  w_dev,
                                                  gu_dev,
                                                  gs_dev,
                                                  dn_dev,
                                                  ds_dev,
                                                  /*first=*/kLocalExperts,
                                                  /*input_scale=*/0.05,
                                                  /*activation_scale=*/0.05,
                                                  /*limit=*/10.0,
                                                  /*directory=*/"",
                                                  out_bf16,
                                                  /*metadata=*/nullptr,
                                                  /*output_row_align=*/1);
    EXPECT_EQ(empty_unaligned.sizes(), torch::IntArrayRef({kRows, kWidth}));
    EXPECT_EQ(empty_unaligned.scalar_type(), expect_dtype);
    const torch::Tensor empty_aligned =
        musa::deepseek_v41_prefill_ragged_experts(x_dev,
                                                  ids_dev,
                                                  w_dev,
                                                  gu_dev,
                                                  gs_dev,
                                                  dn_dev,
                                                  ds_dev,
                                                  /*first=*/kLocalExperts,
                                                  /*input_scale=*/0.05,
                                                  /*activation_scale=*/0.05,
                                                  /*limit=*/10.0,
                                                  /*directory=*/"",
                                                  out_bf16,
                                                  /*metadata=*/nullptr,
                                                  /*output_row_align=*/8);
    EXPECT_EQ(empty_aligned.sizes(), torch::IntArrayRef({8, kWidth}));
    EXPECT_EQ(empty_aligned.scalar_type(), expect_dtype);
    EXPECT_EQ(empty_aligned.narrow(0, kRows, 8 - kRows)
                  .to(torch::kFloat32)
                  .abs()
                  .sum()
                  .item<float>(),
              0.0f);

    if (musa::is_musa_operator_built(musa::aot::kDsv41W4a8RaggedGuSwigluUri) &&
        musa::is_musa_operator_built(musa::aot::kDsv41W4a8RaggedDnUri)) {
      const torch::Tensor out_unaligned =
          musa::deepseek_v41_prefill_ragged_experts(x_dev,
                                                    ids_dev,
                                                    w_dev,
                                                    gu_dev,
                                                    gs_dev,
                                                    dn_dev,
                                                    ds_dev,
                                                    /*first=*/0,
                                                    /*input_scale=*/0.05,
                                                    /*activation_scale=*/0.05,
                                                    /*limit=*/10.0,
                                                    /*directory=*/"",
                                                    out_bf16,
                                                    /*metadata=*/nullptr,
                                                    /*output_row_align=*/1);
      EXPECT_EQ(out_unaligned.sizes(), torch::IntArrayRef({kRows, kWidth}));
      EXPECT_EQ(out_unaligned.scalar_type(), expect_dtype);
      ASSERT_GT(
          out_unaligned.cpu().to(torch::kFloat32).abs().sum().item<float>(),
          0.0f);
      const torch::Tensor out_aligned =
          musa::deepseek_v41_prefill_ragged_experts(x_dev,
                                                    ids_dev,
                                                    w_dev,
                                                    gu_dev,
                                                    gs_dev,
                                                    dn_dev,
                                                    ds_dev,
                                                    /*first=*/0,
                                                    /*input_scale=*/0.05,
                                                    /*activation_scale=*/0.05,
                                                    /*limit=*/10.0,
                                                    /*directory=*/"",
                                                    out_bf16,
                                                    /*metadata=*/nullptr,
                                                    /*output_row_align=*/8);
      EXPECT_EQ(out_aligned.sizes(), torch::IntArrayRef({8, kWidth}));
      EXPECT_EQ(out_aligned.scalar_type(), expect_dtype);
      EXPECT_TRUE(torch::equal(out_aligned.narrow(0, 0, kRows).cpu(),
                               out_unaligned.cpu()));
      EXPECT_EQ(out_aligned.narrow(0, kRows, 8 - kRows)
                    .cpu()
                    .to(torch::kFloat32)
                    .abs()
                    .sum()
                    .item<float>(),
                0.0f);
      const char* ragged_dir =
          std::getenv("XLLM_DSV41_PREFILL_RAGGED_S4FP8_DIR");
      if (out_bf16 && ragged_dir != nullptr && ragged_dir[0] != '\0') {
        auto [counts, offsets, links, meta_handle] =
            musa::deepseek_v41_prefill_ragged_metadata_begin_handle(
                ids_dev, /*first=*/0, kLocalExperts, kWidth, kInner);
        const int64_t total =
            musa::deepseek_v41_prefill_ragged_metadata_finish_handle(
                meta_handle);
        const torch::Tensor out_prepared_unaligned =
            musa::deepseek_v41_prefill_ragged_experts_prepared(
                x_dev,
                ids_dev,
                w_dev,
                gu_dev,
                gs_dev,
                dn_dev,
                ds_dev,
                /*first=*/0,
                /*input_scale=*/0.05,
                /*activation_scale=*/0.05,
                /*limit=*/10.0,
                ragged_dir,
                /*output_bf16=*/true,
                counts,
                offsets,
                links,
                total,
                /*output_row_align=*/1);
        const torch::Tensor out_prepared =
            musa::deepseek_v41_prefill_ragged_experts_prepared(
                x_dev,
                ids_dev,
                w_dev,
                gu_dev,
                gs_dev,
                dn_dev,
                ds_dev,
                /*first=*/0,
                /*input_scale=*/0.05,
                /*activation_scale=*/0.05,
                /*limit=*/10.0,
                ragged_dir,
                /*output_bf16=*/true,
                counts,
                offsets,
                links,
                total,
                /*output_row_align=*/8);
        EXPECT_EQ(out_prepared.sizes(), torch::IntArrayRef({8, kWidth}));
        EXPECT_TRUE(torch::equal(out_prepared.narrow(0, 0, kRows).cpu(),
                                 out_prepared_unaligned.cpu()));
        EXPECT_EQ(out_prepared.narrow(0, kRows, 8 - kRows)
                      .cpu()
                      .to(torch::kFloat32)
                      .abs()
                      .sum()
                      .item<float>(),
                  0.0f);
      }
    }
  }
}

TEST(MusaOpsApiTest, Dsv41Fp8AndSwaDecodeBoundaryCoverage) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  device.init_device_context();
  const torch::Device dev = device.unwrap();
  torch::manual_seed(20261225);

  {
    SCOPED_TRACE("fp8_rowwise_nan_row_and_wide_k");
    torch::Tensor x = torch::zeros({2, 64}, torch::kFloat32);
    x[0][0] = std::numeric_limits<float>::quiet_NaN();
    x[0][1] = 2.0f;
    x[0][2] = -4.0f;
    x[1][0] = 1.5f;
    auto [fp8, scale] =
        musa::v13_mk_bf16_to_rowwise_fp8_pad16(x.to(torch::kBFloat16).to(dev));
    const torch::Tensor scale_cpu = scale.cpu();
    EXPECT_NEAR(scale_cpu[0][0].item<float>(), 4.0f / 448.0f, 1e-4f);
    EXPECT_NEAR(scale_cpu[1][0].item<float>(), 1.5f / 448.0f, 1e-4f);
    const torch::Tensor row0_deq =
        fp8.cpu()[0].to(torch::kFloat32) * scale_cpu[0][0].item<float>();
    EXPECT_NEAR(row0_deq[1].item<float>(), 2.0f, 0.25f);
    EXPECT_NEAR(row0_deq[2].item<float>(), -4.0f, 0.25f);

    const torch::Tensor wide =
        (torch::randn({3, 8256}, torch::kFloat32) * 0.5f).to(torch::kBFloat16);
    auto [wfp8, wscale] = musa::v13_mk_bf16_to_rowwise_fp8_pad16(wide.to(dev));
    EXPECT_EQ(wfp8.sizes(), torch::IntArrayRef({16, 8256}));
    const torch::Tensor wdeq = wfp8.cpu().narrow(0, 0, 3).to(torch::kFloat32) *
                               wscale.cpu().narrow(0, 0, 3);
    EXPECT_TRUE(torch::allclose(wdeq, wide.to(torch::kFloat32), 0.15, 0.05));
  }
  {
    SCOPED_TRACE("swiglu_rowwise_fp8_vec2");
    const torch::Tensor gu =
        (torch::randn({16, 384}, torch::kFloat32) * 0.4f).to(torch::kBFloat16);
    auto [fp8, scale] = musa::v13_mk_swiglu_rowwise_fp8_pad16(
        gu.to(dev), /*valid_rows=*/5, /*limit=*/7.0);
    EXPECT_EQ(fp8.sizes(), torch::IntArrayRef({16, 192}));
    const torch::Tensor g =
        gu.narrow(0, 0, 5).narrow(1, 0, 192).to(torch::kFloat32).clamp_max(7.0);
    const torch::Tensor u = gu.narrow(0, 0, 5)
                                .narrow(1, 192, 192)
                                .to(torch::kFloat32)
                                .clamp(-7.0, 7.0);
    const torch::Tensor ref = torch::silu(g) * u;
    const torch::Tensor deq = fp8.cpu().narrow(0, 0, 5).to(torch::kFloat32) *
                              scale.cpu().narrow(0, 0, 5);
    EXPECT_TRUE(torch::allclose(deq, ref, 0.15, 0.05));
    EXPECT_EQ(fp8.cpu()
                  .narrow(0, 5, 11)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);
  }
  {
    SCOPED_TRACE("w4a8_ragged_prep_atomic_1024_and_fallback_1025");
    constexpr int64_t kExperts = 16;
    constexpr int64_t kWidth = 256;
    constexpr int64_t kInner = 256;
    auto make_weight = [&](int64_t n, int64_t k) {
      torch::Tensor packed =
          torch::full({kExperts, n, k / 2}, 17, torch::kInt8);
      for (int64_t e = 1; e < kExperts; e += 2) {
        packed.select(0, e).fill_(-1);
      }
      return packed.to(dev);
    };
    auto make_scales = [&](int64_t n, int64_t k) {
      return (torch::arange(1, kExperts + 1, torch::kFloat32) / 16.0f)
          .view({kExperts, 1, 1})
          .expand({kExperts, n, k / 128})
          .contiguous()
          .to(torch::kBFloat16)
          .to(dev);
    };
    const torch::Tensor gate_up = make_weight(kInner * 2, kWidth);
    const torch::Tensor gate_scale = make_scales(kInner * 2, kWidth);
    const torch::Tensor down = make_weight(kWidth, kInner);
    const torch::Tensor down_scale = make_scales(kWidth, kInner);
    for (const auto& [m, topk] :
         std::array<std::pair<int64_t, int64_t>, 2>{{{128, 8}, {205, 5}}}) {
      const torch::Tensor x =
          ((torch::arange(m * kWidth, torch::kInt64) % 7 - 3)
               .to(torch::kFloat32) *
           0.0625f)
              .view({m, kWidth})
              .to(torch::kBFloat16)
              .to(dev);
      const torch::Tensor ids =
          (torch::arange(m * topk, torch::kInt64) % kExperts)
              .view({m, topk})
              .to(dev);
      auto [projected, route_rows, mapped_ids, first_expert] =
          musa::deepseek_v41_w4a8_forward_raw_ragged_decode(x,
                                                            ids,
                                                            gate_up,
                                                            gate_scale,
                                                            down,
                                                            down_scale,
                                                            /*first_expert=*/0,
                                                            0.137,
                                                            0.271,
                                                            64.0);
      EXPECT_EQ(first_expert, 0);
      EXPECT_GE(projected.size(1), m * topk);
      EXPECT_EQ(route_rows.numel(), m * topk);
      EXPECT_EQ(mapped_ids.cpu().abs().sum().item<int64_t>(), 0);
      const torch::Tensor route_rows_cpu =
          route_rows.cpu().to(torch::kInt64).reshape({-1});
      EXPECT_GE(route_rows_cpu.min().item<int64_t>(), 0);
      EXPECT_LT(route_rows_cpu.max().item<int64_t>(), projected.size(1));
      EXPECT_EQ(std::get<0>(torch::_unique(route_rows_cpu)).numel(), m * topk);
      const torch::Tensor live_f32 =
          projected.cpu()
              .index_select(/*dim=*/1, route_rows_cpu)
              .to(torch::kFloat32);
      ASSERT_TRUE(torch::isfinite(live_f32).all().item<bool>());

      // Cross-check every route against m<=32 fused-kernel reference slices.
      std::vector<torch::Tensor> ref_chunks;
      for (int64_t off = 0; off < m; off += 32) {
        const int64_t len = std::min<int64_t>(32, m - off);
        auto [ref_proj, ref_rows, ref_ids, ref_first] =
            musa::deepseek_v41_w4a8_forward_raw_ragged_decode(
                x.narrow(0, off, len),
                ids.narrow(0, off, len),
                gate_up,
                gate_scale,
                down,
                down_scale,
                /*first_expert=*/0,
                0.137,
                0.271,
                64.0);
        (void)ref_ids;
        (void)ref_first;
        ref_chunks.emplace_back(
            ref_proj.cpu()
                .index_select(/*dim=*/1,
                              ref_rows.cpu().to(torch::kInt64).reshape({-1}))
                .to(torch::kFloat32));
      }
      const torch::Tensor ref_f32 = torch::cat(ref_chunks, /*dim=*/1);
      EXPECT_GT(live_f32.std().item<float>(), 0.0f);
      EXPECT_TRUE(torch::allclose(live_f32, ref_f32, 1e-2, 1e-2))
          << "m=" << m << " topk=" << topk
          << " max_abs=" << (live_f32 - ref_f32).abs().max().item<float>();
    }
  }
  {
    SCOPED_TRACE("swa_width512_scatter_multword_bitmap_hash_and_neg_table");
    constexpr int64_t kBatch = 2;
    constexpr int64_t kBlocks = 8;
    constexpr int64_t kPage = 8;
    constexpr int64_t kWidth = 512;
    constexpr int64_t kWindow = 4;
    const auto bf16_opts =
        torch::TensorOptions().dtype(torch::kBFloat16).device(dev);
    const torch::Tensor init_cache =
        torch::arange(1, 1 + kBlocks * kPage, bf16_opts)
            .view({kBlocks, kPage, 1})
            .expand({kBlocks, kPage, kWidth})
            .contiguous();
    const torch::Tensor current =
        torch::arange(200, 200 + kBatch * 6, bf16_opts)
            .view({kBatch * 6, 1})
            .expand({kBatch * 6, kWidth})
            .contiguous();
    const torch::Tensor positions =
        torch::tensor({16, 17, 18, 19, 17, 18, 32, 33, 34, 35, 36, 37},
                      torch::kInt64)
            .to(dev);
    const torch::Tensor swa_table =
        torch::tensor({{1, 2}, {3, 4}}, torch::kInt32).to(dev);
    constexpr int64_t kCompBlocks = 16;
    const torch::Tensor comp_cache =
        torch::arange(500, 500 + kCompBlocks * kPage, bf16_opts)
            .view({kCompBlocks, kPage, 1})
            .expand({kCompBlocks, kPage, kWidth})
            .contiguous();
    const torch::Tensor comp_table = torch::arange(kCompBlocks, torch::kInt32)
                                         .view({1, kCompBlocks})
                                         .expand({kBatch, kCompBlocks})
                                         .contiguous()
                                         .to(dev);
    const torch::Tensor tail_keys = torch::arange(1000, 1006, bf16_opts)
                                        .view({kBatch, 3, 1})
                                        .expand({kBatch, 3, kWidth})
                                        .contiguous();
    const torch::Tensor side_slots =
        torch::tensor({5, 6}, torch::kInt32).to(dev);
    // Cover bitmap words 0..3 (3, 35, 67, 127), duplicate collision (35), and
    // tail/side row (8 for req0 m=16>>1, 5 for req0 q>=4 side slot).
    torch::Tensor extra_cpu = torch::zeros({kBatch * 6, 6}, torch::kInt32);
    for (int64_t req = 0; req < kBatch; ++req) {
      for (int64_t q = 0; q < 6; ++q) {
        const int64_t row = req * 6 + q;
        extra_cpu[row][0] = 3;
        extra_cpu[row][1] = 35;
        extra_cpu[row][2] = 35;
        extra_cpu[row][3] = 67;
        extra_cpu[row][4] = 127;
        extra_cpu[row][5] = (req == 0) ? 8 : 5;
      }
    }
    const torch::Tensor extra_dev = extra_cpu.to(dev);
    const int64_t rows_per_req = kWindow + 6 + 6 * 6;
    const torch::Tensor init_cpu = init_cache.cpu();
    const torch::Tensor cur_cpu = current.cpu();
    const torch::Tensor comp_cpu = comp_cache.cpu();
    const torch::Tensor tail_cpu = tail_keys.cpu();

    auto check_swa_result = [&](const torch::Tensor& cache_out,
                                const torch::Tensor& rows_out,
                                const torch::Tensor& picks_out,
                                bool expect_tail_row0) {
      const torch::Tensor rows_cpu = rows_out.cpu();
      const torch::Tensor picks_cpu = picks_out.cpu();
      const torch::Tensor cache_cpu = cache_out.cpu();
      // Historical SWA reads (allow_ldg=false under fuse_branch_a_scatter).
      EXPECT_TRUE(torch::equal(rows_cpu.narrow(0, 0, kWindow),
                               init_cpu[2].narrow(0, 4, kWindow)));
      EXPECT_TRUE(torch::equal(rows_cpu.narrow(0, rows_per_req, kWindow),
                               init_cpu[4].narrow(0, 4, kWindow)));
      // Linear scatter writes for req0 (block 1) and req1 (block 3).
      EXPECT_TRUE(
          torch::equal(cache_cpu[1].narrow(0, 0, 4), cur_cpu.narrow(0, 0, 4)));
      EXPECT_TRUE(
          torch::equal(cache_cpu[3].narrow(0, 0, 6), cur_cpu.narrow(0, 6, 6)));
      // Multi-word committed keys & duplicate collision dedup.
      const int32_t p0 = picks_cpu[0][kWindow + 0].item<int32_t>();
      const int32_t p1 = picks_cpu[0][kWindow + 1].item<int32_t>();
      const int32_t p2 = picks_cpu[0][kWindow + 2].item<int32_t>();
      const int32_t p3 = picks_cpu[0][kWindow + 3].item<int32_t>();
      const int32_t p4 = picks_cpu[0][kWindow + 4].item<int32_t>();
      const int32_t p5 = picks_cpu[0][kWindow + 5].item<int32_t>();
      EXPECT_EQ(p1, p2);
      EXPECT_TRUE(torch::equal(rows_cpu[p0], comp_cpu[0][3]));
      EXPECT_TRUE(torch::equal(rows_cpu[p1], comp_cpu[4][3]));
      EXPECT_TRUE(torch::equal(rows_cpu[p3], comp_cpu[8][3]));
      EXPECT_TRUE(torch::equal(rows_cpu[p4], comp_cpu[15][7]));
      if (expect_tail_row0) {
        EXPECT_TRUE(torch::equal(rows_cpu[p5], tail_cpu[0][0]));
      } else {
        EXPECT_TRUE(torch::equal(rows_cpu[p5], comp_cpu[1][0]));
      }
    };

    // Multi-word bitmap: (128 + 3 + 31) >> 5 = 5 words + width=512 + scatter.
    torch::Tensor cache_bm = init_cache.clone();
    auto [rows_bm, picks_bm, slots_bm] =
        musa::deepseek_v41_swa_verify_read_tree_paged(
            cache_bm,
            current,
            swa_table,
            positions,
            kWindow,
            comp_cache,
            comp_table,
            tail_keys,
            side_slots,
            extra_dev,
            /*ratio=*/2,
            /*committed=*/128,
            /*fuse_branch_a_scatter=*/true);
    (void)slots_bm;
    check_swa_result(cache_bm, rows_bm, picks_bm, /*expect_tail_row0=*/true);

    // Hash dedup fallback (committed=65537 > 65536) + width=512 + scatter.
    torch::Tensor cache_hash = init_cache.clone();
    auto [rows_h, picks_h, slots_h] =
        musa::deepseek_v41_swa_verify_read_tree_paged(
            cache_hash,
            current,
            swa_table,
            positions,
            kWindow,
            comp_cache,
            comp_table,
            tail_keys,
            side_slots,
            extra_dev,
            /*ratio=*/2,
            /*committed=*/65537,
            /*fuse_branch_a_scatter=*/true);
    (void)slots_h;
    check_swa_result(cache_hash, rows_h, picks_h, /*expect_tail_row0=*/true);

    // Negative page-table entry must zero-fill instead of reading block 0.
    torch::Tensor cache_neg = init_cache.clone();
    cache_neg[0].fill_(999.0f);
    const torch::Tensor neg_table =
        torch::tensor({{1, -1}, {3, 4}}, torch::kInt32).to(dev);
    auto [rows_neg, picks_neg, slots_neg] =
        musa::deepseek_v41_swa_verify_read_tree_paged(
            cache_neg,
            current,
            neg_table,
            positions,
            kWindow,
            comp_cache,
            comp_table,
            tail_keys,
            side_slots,
            extra_dev,
            /*ratio=*/2,
            /*committed=*/128,
            /*fuse_branch_a_scatter=*/true);
    (void)picks_neg;
    (void)slots_neg;
    EXPECT_EQ(rows_neg.cpu()
                  .narrow(0, 0, kWindow)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);
  }
}

TEST(MusaOpsApiTest, Dsv41Rows129To144Cap256Boundary) {
  if (Platform::device_count() == 0) {
    GTEST_SKIP() << "No MUSA device available";
  }
  Device device(/*device_index=*/0);
  device.set_device();
  const torch::Device dev(torch::kPrivateUse1, 0);
  // Cover M=144 (b=24), M=256 (cap), and M=257 (fallback) across gate WMMA
  // (N=384/128), AOT SQMMA attention ops, and radix256 local penalty topk.
  constexpr int64_t kHidden = 5120;
  constexpr int64_t kOut = 64;
  constexpr int64_t kVocabLocal = 16160;

  musa::deepseek_v41_w4a8_prewarm_zero_ids(dev);

  auto bf16_to_f32_rne = [](float v) -> float {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7fffffffu) <= 0x7f800000u) {
      const uint32_t lsb = (u >> 16) & 1u;
      u += 0x7fffu + lsb;
    }
    u &= 0xffff0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
  };

  // R2-F3: Lock the WMMA gate and AOT SQMMA dispatch predicates at M=144/256
  // vs M=257 so silent fallbacks to CUDA/torch::linear fail this test.
  EXPECT_EQ(musa::deepseek_v41_wmma_gate_max_m(/*mp_count=*/56), 48);
  EXPECT_EQ(musa::deepseek_v41_wmma_gate_max_m(/*mp_count=*/60), 256);
  EXPECT_EQ(musa::deepseek_v41_wmma_gate_max_m(/*mp_count=*/64), 256);

  // F5: Strong BF16-exact scores flip top-k completely away from bias ordering.
  for (const int64_t n : {int64_t{384}, int64_t{128}}) {
    const int64_t topk = n == 384 ? 6 : 3;
    const torch::Tensor bias_cpu = torch::arange(n, torch::kFloat32) * 0.002f;
    const torch::Tensor vision_cpu = bias_cpu.flip({0}).contiguous();
    torch::Tensor w_cpu = torch::zeros({n, kHidden}, torch::kBFloat16);
    for (int64_t j = 0; j < topk; ++j) {
      w_cpu[10 + j][0] = 0.5f * static_cast<float>(j);
      w_cpu[10 + j][1280] = 8.0f;
      w_cpu[16 + j][0] = 0.5f * static_cast<float>(j);
      w_cpu[16 + j][2560] = 8.0f;
    }
    const torch::Tensor w_gpu = w_cpu.to(dev);
    const torch::Tensor bias_gpu = bias_cpu.to(dev);
    const torch::Tensor vision_gpu = vision_cpu.to(dev);

    for (const int64_t rows : {int64_t{144}, int64_t{256}}) {
      SCOPED_TRACE(::testing::Message() << "gate n=" << n << " rows=" << rows);
      const double scale = rows == 256 ? 2.5 : 1.0;
      const std::vector<int64_t> check_rows =
          rows == 144 ? std::vector<int64_t>{0, 127, 128, 132, 138, 143}
                      : std::vector<int64_t>{0, 127, 128, 144, 255};
      torch::Tensor x_cpu = torch::zeros({rows, kHidden}, torch::kBFloat16);
      for (const int64_t row : check_rows) {
        x_cpu[row][0] = 4.0f;
        x_cpu[row][1280] = (row % 2 == 0) ? 4.0f : 0.0f;
        x_cpu[row][2560] = (row % 2 == 1) ? 4.0f : 0.0f;
      }
      const torch::Tensor ids_cpu =
          (torch::arange(rows, torch::kInt64) % 2).contiguous();
      auto [weights_gpu, indices_gpu] =
          n == 384
              ? musa::v13_w6k_wmma_gate_topk6_vbias_bf16(x_cpu.to(dev),
                                                         w_gpu,
                                                         bias_gpu,
                                                         vision_gpu,
                                                         ids_cpu.to(dev),
                                                         /*image_token_id=*/1,
                                                         /*normalize=*/true,
                                                         scale)
              : musa::v13_w6l_wmma_gate_topk3_vbias_bf16(x_cpu.to(dev),
                                                         w_gpu,
                                                         bias_gpu,
                                                         vision_gpu,
                                                         ids_cpu.to(dev),
                                                         /*image_token_id=*/1,
                                                         /*normalize=*/true,
                                                         scale);
      const torch::Tensor weights_cpu = weights_gpu.cpu();
      const torch::Tensor indices_cpu = indices_gpu.cpu();
      ASSERT_EQ(indices_cpu.sizes(), (torch::IntArrayRef{rows, topk}));
      EXPECT_TRUE(torch::isfinite(weights_cpu).all().item<bool>());
      const torch::Tensor scores =
          torch::log1p(torch::exp(torch::linear(x_cpu.to(torch::kFloat32),
                                                w_cpu.to(torch::kFloat32))))
              .sqrt();
      for (const int64_t row : check_rows) {
        const torch::Tensor active_bias = row % 2 == 1 ? vision_cpu : bias_cpu;
        const auto ranked = (scores[row] + active_bias).topk(topk + 1);
        const torch::Tensor expected = std::get<1>(ranked).narrow(0, 0, topk);
        const torch::Tensor bias_only = std::get<1>(active_bias.topk(topk));
        ASSERT_FALSE(torch::equal(expected, bias_only)) << "row=" << row;
        ASSERT_GT((std::get<0>(ranked)[topk - 1] - std::get<0>(ranked)[topk])
                      .item<float>(),
                  1.0f);
        EXPECT_TRUE(torch::equal(indices_cpu[row], expected)) << "row=" << row;
        const torch::Tensor selected = scores[row].index_select(0, expected);
        const torch::Tensor expected_w =
            (selected / selected.sum()) * static_cast<float>(scale);
        EXPECT_TRUE(torch::allclose(weights_cpu[row], expected_w, 1e-4, 1e-4))
            << "row=" << row;
      }
    }
  }

  // F1: Cover AOT SQMMA ob, woa, qb_rope (rope_cols=64 and 0), and
  // qkva_norm_rope at M=144, 256 (AOT) and M=257 (fallback).
  torch::manual_seed(20261225);
  const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16);
  const torch::Tensor w_sq_cpu =
      (torch::randn({512, 512}) * 0.1f).to(torch::kBFloat16);
  const torch::Tensor qw_cpu =
      (torch::randn({4096, 512}) * 0.1f).to(torch::kBFloat16);
  const torch::Tensor w_sq = w_sq_cpu.to(dev);
  const torch::Tensor qw = qw_cpu.to(dev);
  const torch::Tensor norm = torch::ones({256}, bf16).to(dev);
  auto table_cpu = torch::zeros({32, 64}, torch::kFloat32);
  table_cpu.narrow(1, 32, 32).fill_(1.0f);
  const torch::Tensor table = table_cpu.to(dev);
  const torch::Tensor table_zero =
      torch::empty({1, 0}, torch::kFloat32).to(dev);

  for (const int64_t rows : {int64_t{144}, int64_t{256}, int64_t{257}}) {
    SCOPED_TRACE(::testing::Message() << "sqmma rows=" << rows);
    const torch::Tensor x_sq_cpu =
        (torch::randn({rows, 512}) * 0.1f).to(torch::kBFloat16);
    const torch::Tensor x_sq = x_sq_cpu.to(dev);
    const bool expect_aot = rows <= 256;
    EXPECT_EQ(musa::deepseek_v41_is_aot_matrix_compatible(
                  x_sq, w_sq, /*alignment=*/64),
              expect_aot);
    EXPECT_EQ(musa::deepseek_v41_is_aot_matrix_compatible(
                  x_sq, w_sq, /*alignment=*/128),
              expect_aot);
    if (rows == 144) {
      EXPECT_FALSE(musa::deepseek_v41_is_aot_matrix_compatible(
          x_sq.narrow(/*dim=*/0, /*start=*/0, /*length=*/0),
          w_sq,
          /*alignment=*/64));
      EXPECT_FALSE(musa::deepseek_v41_is_aot_matrix_compatible(
          x_sq,
          w_sq.narrow(/*dim=*/0, /*start=*/0, /*length=*/64),
          /*alignment=*/128));
    }
    const torch::Tensor pos =
        torch::arange(rows, torch::kInt32).remainder(32).to(dev);
    const torch::Tensor ref = torch::linear(x_sq_cpu.to(torch::kFloat32),
                                            w_sq_cpu.to(torch::kFloat32));
    for (const torch::Tensor& got : {musa::v13_w9t_sqmma_woa_bf16(x_sq, w_sq),
                                     musa::v13_w9t_sqmma_ob_bf16(x_sq, w_sq)}) {
      EXPECT_TRUE(
          torch::allclose(got.cpu().to(torch::kFloat32), ref, 0.03, 0.03));
    }

    const torch::Tensor qr_base =
        torch::linear(x_sq_cpu.to(torch::kFloat32), qw_cpu.to(torch::kFloat32))
            .view({rows, 8, 512});
    const torch::Tensor qr_norope =
        musa::v13_w9q_sqmma_qb_rope_m16(x_sq, qw, pos, table_zero);
    EXPECT_TRUE(torch::allclose(
        qr_norope.cpu().to(torch::kFloat32), qr_base, 0.03, 0.03));

    const torch::Tensor qr =
        musa::v13_w9q_sqmma_qb_rope_m16(x_sq, qw, pos, table);
    torch::Tensor qr_ref = qr_base.clone();
    const torch::Tensor qr_tail = qr_ref.narrow(2, 448, 64).clone();
    qr_ref.narrow(2, 448, 64)
        .copy_(
            torch::stack(
                {-qr_tail.slice(2, 1, 64, 2), qr_tail.slice(2, 0, 64, 2)}, -1)
                .flatten(-2));
    EXPECT_TRUE(
        torch::allclose(qr.cpu().to(torch::kFloat32), qr_ref, 0.03, 0.03));

    const auto qkv = musa::v13_w9t_sqmma_qkva_norm_rope_bf16(
        x_sq, w_sq, norm, norm, pos, table, 256, 1e-6);
    const torch::Tensor qkv_ref = ref.to(torch::kBFloat16).to(torch::kFloat32);
    for (int64_t i = 0; i < 2; ++i) {
      const torch::Tensor segment = qkv_ref.narrow(1, i * 256, 256);
      torch::Tensor expected =
          segment * torch::rsqrt(segment.square().mean(1, true) + 1e-6);
      if (i == 1) {
        const torch::Tensor tail = expected.narrow(1, 192, 64).clone();
        expected.narrow(1, 192, 64)
            .copy_(torch::stack(
                       {-tail.slice(1, 1, 64, 2), tail.slice(1, 0, 64, 2)}, -1)
                       .flatten(-2));
      }
      const torch::Tensor actual = i == 0 ? std::get<0>(qkv) : std::get<1>(qkv);
      EXPECT_TRUE(torch::allclose(
          actual.cpu().to(torch::kFloat32), expected, 0.04, 0.04));
    }
  }

  // F6: Assert the exact radix256 dispatch boundary and verify full rank
  // 0..63 token IDs and BF16 scores with non-empty penalties and temperatures.
  EXPECT_TRUE(musa::deepseek_v41_local_penalty_topk_uses_radix256(
      144, kVocabLocal, kOut));
  EXPECT_TRUE(musa::deepseek_v41_local_penalty_topk_uses_radix256(
      256, kVocabLocal, kOut));
  EXPECT_FALSE(musa::deepseek_v41_local_penalty_topk_uses_radix256(
      257, kVocabLocal, kOut));

  for (const int64_t rows : {int64_t{144}, int64_t{256}, int64_t{257}}) {
    SCOPED_TRACE(::testing::Message() << "penalty_topk rows=" << rows);
    const std::vector<int64_t> check_rows =
        rows == 144 ? std::vector<int64_t>{0, 127, 128, 132, 138, 143}
                    : (rows == 256 ? std::vector<int64_t>{0, 128, 144, 255}
                                   : std::vector<int64_t>{0, 256});
    constexpr int64_t kVocabOffset = 1000;
    constexpr int64_t kMaxUnique = 4;
    torch::Tensor logits_cpu =
        torch::full({rows, kVocabLocal}, -8.0f, torch::kBFloat16);
    torch::Tensor uid_cpu = torch::full({rows, kMaxUnique}, -1, torch::kInt64);
    torch::Tensor ucnt_cpu = torch::zeros({rows, kMaxUnique}, torch::kInt32);
    torch::Tensor ulen_cpu = torch::zeros({rows}, torch::kInt32);
    torch::Tensor fpen_cpu = torch::zeros({rows}, torch::kFloat32);
    torch::Tensor ppen_cpu = torch::zeros({rows}, torch::kFloat32);
    torch::Tensor rpen_cpu = torch::ones({rows}, torch::kFloat32);
    torch::Tensor temp_cpu = torch::ones({rows}, torch::kFloat32);

    for (const int64_t row : check_rows) {
      fpen_cpu[row] = 0.5f;
      ppen_cpu[row] = 0.25f;
      rpen_cpu[row] = 1.5f;
      temp_cpu[row] = 2.0f;
      ulen_cpu[row] = 2;
      const int64_t base = (row * 97 + 13) % (kVocabLocal - kOut - 8);
      for (int64_t rank = 0; rank < kOut + 4; ++rank) {
        logits_cpu[row][base + rank] =
            16.0f - 0.125f * static_cast<float>(rank);
      }
      // Penalize top-0 and top-2 heavily enough to reorder the top-64 list.
      uid_cpu[row][0] = kVocabOffset + base;
      ucnt_cpu[row][0] = 6;
      uid_cpu[row][1] = kVocabOffset + base + 2;
      ucnt_cpu[row][1] = 3;
    }

    const torch::Tensor packed_cpu =
        musa::deepseek_v41_local_penalty_topk_bf16(logits_cpu.to(dev),
                                                   kVocabOffset,
                                                   kOut,
                                                   uid_cpu.to(dev),
                                                   ucnt_cpu.to(dev),
                                                   ulen_cpu.to(dev),
                                                   fpen_cpu.to(dev),
                                                   ppen_cpu.to(dev),
                                                   rpen_cpu.to(dev),
                                                   temp_cpu.to(dev))
            .cpu();
    ASSERT_EQ(packed_cpu.numel(), rows * kOut * 2);
    const int32_t* ptr = packed_cpu.data_ptr<int32_t>();
    const torch::Tensor logits_f32 = logits_cpu.to(torch::kFloat32);
    for (const int64_t row : check_rows) {
      std::vector<std::pair<float, int32_t>> expected;
      expected.reserve(static_cast<size_t>(kVocabLocal));
      const float fp = fpen_cpu[row].item<float>();
      const float pp = ppen_cpu[row].item<float>();
      const float rp = rpen_cpu[row].item<float>();
      const float temp = temp_cpu[row].item<float>();
      std::vector<int32_t> counts(static_cast<size_t>(kVocabLocal), 0);
      for (int64_t j = 0; j < ulen_cpu[row].item<int32_t>(); ++j) {
        const int64_t tok = uid_cpu[row][j].item<int64_t>();
        counts[static_cast<size_t>(tok - kVocabOffset)] =
            ucnt_cpu[row][j].item<int32_t>();
      }
      const float* row_ptr = logits_f32[row].data_ptr<float>();
      for (int64_t col = 0; col < kVocabLocal; ++col) {
        float s = row_ptr[col];
        const int32_t c = counts[static_cast<size_t>(col)];
        if (c > 0) {
          const float c_fp = bf16_to_f32_rne(static_cast<float>(c) * fp);
          s = bf16_to_f32_rne(s - c_fp);
          s = bf16_to_f32_rne(s - pp);
          s = bf16_to_f32_rne((s < 0.0f) ? (s * rp) : (s / rp));
        }
        s = bf16_to_f32_rne(s / temp);
        expected.emplace_back(s, static_cast<int32_t>(kVocabOffset + col));
      }
      auto cmp = [](const std::pair<float, int32_t>& a,
                    const std::pair<float, int32_t>& b) {
        return (a.first > b.first) ||
               (a.first == b.first && a.second < b.second);
      };
      std::partial_sort(
          expected.begin(), expected.begin() + kOut, expected.end(), cmp);

      std::vector<std::pair<float, int32_t>> actual;
      actual.reserve(static_cast<size_t>(kOut));
      for (int64_t rank = 0; rank < kOut; ++rank) {
        const int32_t bits = ptr[(row * kOut + rank) * 2];
        float score = 0.0f;
        std::memcpy(&score, &bits, sizeof(score));
        actual.emplace_back(score, ptr[(row * kOut + rank) * 2 + 1]);
      }
      std::sort(actual.begin(), actual.end(), cmp);
      for (int64_t rank = 0; rank < kOut; ++rank) {
        EXPECT_EQ(actual[static_cast<size_t>(rank)].second,
                  expected[static_cast<size_t>(rank)].second)
            << "row=" << row << " rank=" << rank;
        EXPECT_FLOAT_EQ(actual[static_cast<size_t>(rank)].first,
                        expected[static_cast<size_t>(rank)].first)
            << "row=" << row << " rank=" << rank;
      }
    }
  }
}

TEST(MusaOpsApiTest, GatherRowsByPtr) {
  auto d = torch::Device(torch::kPrivateUse1, 0);
  auto fn = musa::gather_rows_by_ptr;
  for (auto [dt, c, rb] : {std::tuple{torch::kBFloat16, 64, 128},
                           {torch::kInt32, 3, 12},
                           {torch::kUInt8, 7, 7}}) {
    auto s = torch::arange(4 * c, dt).to(d).view({4, c});
    auto b = reinterpret_cast<int64_t>(s.data_ptr());
    auto p = torch::tensor({b + 3 * rb, b, b + 2 * rb}, torch::kInt64).to(d);
    auto o = torch::empty({3, c}, s.options()), z = o.slice(0, 0, 0);
    fn(p, o, rb);
    EXPECT_TRUE(torch::equal(o[0], s[3]) && torch::equal(o[1], s[0]) &&
                torch::equal(o[2], s[2]));
    EXPECT_THROW(fn(p, o, rb + 1), c10::Error);
    fn(p.slice(0, 0, 0), z, rb);
  }
  auto r = torch::arange(24, torch::kBFloat16).to(d).view({3, 8});
  auto m = std::vector{r.slice(0, 0, 1).expand({2, -1}), r.slice(0, 1)};
  EXPECT_TRUE(torch::equal(concat_row_slices(m), torch::cat(m)));
  auto ref = torch::arange(96, torch::kBFloat16).to(d).view({3, 4, 8});
  std::vector<int32_t> lens{1, 3, 2};
  for (bool span : {true, false}) {
    auto src = ref.clone();
    std::vector<torch::Tensor> sl;
    ASSERT_TRUE(musa::try_clone_target_embeddings(src, lens, span, sl));
    src.zero_();
    ASSERT_EQ(sl.size(), 3u);
    for (int i = 0; i < 3; ++i) {
      auto e = span ? ref[i].narrow(0, 0, lens[i]) : ref[i][lens[i] - 1];
      auto sp = sl[i].storage().data();
      EXPECT_TRUE(sp != sl[(i + 1) % 3].storage().data() &&
                  torch::equal(sl[i].cpu(), e.cpu()));
    }
  }
}
}  // namespace
}  // namespace xllm::kernel
