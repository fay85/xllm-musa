/* Copyright 2026 The xLLM Authors.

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

#include "core/framework/weight_streaming/weight_stream_runtime.h"

#include <acl/acl.h>
#include <c10/core/DeviceGuard.h>
#include <folly/ScopeGuard.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUFormat.h>

#include <stdexcept>
#include <utility>
#include <vector>

namespace xllm {
namespace {
TEST(WeightStreamRuntimeTest, PackedFormatsAndAddressesSurviveReuseAndAbort) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  // Construct before the first tensor materializes the device context.
  WeightStreamRuntime runtime(device,
                              /*total_layers=*/6,
                              /*resident_layers=*/1,
                              /*buffer_layers=*/2);
  // The last group has just one layer, but needs more bytes than either full
  // group. Its weights must still fit and survive reuse of the first slot.
  const auto weight_rows = [](int32_t layer) -> int32_t {
    return layer == 5 ? 512 : 16 * (layer + 1);
  };
  for (int32_t layer = 0; layer < 6; ++layer) {
    auto weight = torch::full(
        {weight_rows(layer), 17},
        layer,
        torch::TensorOptions().dtype(torch::kBFloat16).device(device));
    weight = at_npu::native::npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ);
    auto scale = torch::full(
        {16},
        layer + 0.5,
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
    auto quant_weight =
        torch::full({weight_rows(layer), 17},
                    layer + 1,
                    torch::TensorOptions().dtype(torch::kInt8).device(device));
    quant_weight =
        at_npu::native::npu_format_cast(quant_weight, ACL_FORMAT_FRACTAL_NZ);
    auto encoded_scale =
        torch::full({16},
                    layer + 101,
                    torch::TensorOptions().dtype(torch::kInt64).device(device));
    runtime.append_layer(layer, {weight, scale, quant_weight, encoded_scale});
  }
  runtime.seal_and_allocate_buffers();
  // Even with serial submission, three groups cycle the G0 slot A/B/A.
  // A repeated mapping must reuse the original views without reallocating.
  std::vector<std::vector<torch::Tensor>> outputs;
  outputs.reserve(15);
  for (int32_t iteration = 0; iteration < 3; ++iteration) {
    auto frame = runtime.submit();
    for (int32_t layer = 0; layer < 6; ++layer) {
      frame->wait_layer(layer);
      if (layer > 0) {
        const auto weights = frame->layer_weights(layer);
        const size_t local =
            static_cast<size_t>(layer - runtime.first_streamed_layer());
        const size_t slot = frame->layer_slots()[local];
        const auto slot_weights = runtime.layer_slot_weights(layer, slot);
        EXPECT_EQ(weights[0].data_ptr(), slot_weights[0].data_ptr());
        const auto initial_weights = runtime.layer_slot_weights(
            layer, (local / 2) % runtime.slot_count());
        if (iteration == 1) {
          EXPECT_NE(weights[0].data_ptr(), initial_weights[0].data_ptr());
        } else {
          EXPECT_EQ(weights[0].data_ptr(), initial_weights[0].data_ptr());
        }
        outputs.emplace_back(std::vector<torch::Tensor>{weights[0].clone(),
                                                        weights[1].clone(),
                                                        weights[2].clone(),
                                                        weights[3].clone()});
      }
      frame->record_layer(layer);
    }
    frame->finish(true);
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    const int32_t layer = static_cast<int32_t>(i % 5) + 1;
    const auto expected = torch::full(
        {weight_rows(layer), 17}, layer, torch::dtype(torch::kBFloat16));
    EXPECT_TRUE(torch::equal(outputs[i][0].cpu(), expected));
    EXPECT_EQ(outputs[i][1].scalar_type(), torch::kFloat32);
    EXPECT_DOUBLE_EQ(outputs[i][1].cpu()[0].item<double>(), layer + 0.5);
    EXPECT_EQ(outputs[i][2].scalar_type(), torch::kInt8);
    EXPECT_TRUE(torch::equal(
        outputs[i][2].cpu(),
        torch::full(
            {weight_rows(layer), 17}, layer + 1, torch::dtype(torch::kInt8))));
    EXPECT_EQ(outputs[i][3].scalar_type(), torch::kInt64);
    EXPECT_EQ(outputs[i][3].cpu()[0].item<int64_t>(), layer + 101);
  }
  auto interrupted = runtime.submit();
  torch::Tensor partial_output;
  EXPECT_THROW(
      [&] {
        auto retire = folly::makeGuard([&] { interrupted->finish(false); });
        interrupted->wait_layer(0);
        interrupted->record_layer(0);
        interrupted->wait_layer(1);
        partial_output = interrupted->layer_weights(1).front().clone();
        throw std::runtime_error("model execution failed");
      }(),
      std::runtime_error);
  auto resumed = runtime.submit();
  for (int32_t layer = 0; layer < 6; ++layer) {
    resumed->wait_layer(layer);
    resumed->record_layer(layer);
  }
  resumed->finish(true);
  EXPECT_TRUE(
      torch::equal(partial_output.cpu(),
                   torch::ones({32, 17}, torch::dtype(torch::kBFloat16))));
  // Shutdown must also release a loader waiting for an unpublished boundary.
  auto closing = runtime.submit();
  closing->wait_layer(1);
  auto closing_output = closing->layer_weights(1).front().clone();
  runtime.close();
  EXPECT_TRUE(
      torch::equal(closing_output.cpu(),
                   torch::ones({32, 17}, torch::dtype(torch::kBFloat16))));
  EXPECT_THROW(runtime.submit(), std::invalid_argument);
}
TEST(WeightStreamRuntimeTest,
     ZeroResidentPrefixLoadsTheFirstLayerAndReusesSlots) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  WeightStreamRuntime runtime(device,
                              /*total_layers=*/3,
                              /*resident_layers=*/0,
                              /*buffer_layers=*/1);
  for (int32_t layer = 0; layer < 3; ++layer) {
    runtime.append_layer(
        layer,
        {torch::full(
            {16}, layer + 1, torch::dtype(torch::kBFloat16).device(device))});
  }
  runtime.seal_and_allocate_buffers();
  std::vector<torch::Tensor> outputs;
  outputs.reserve(6);
  for (int32_t iteration = 0; iteration < 2; ++iteration) {
    auto forward = runtime.submit();
    for (int32_t layer = 0; layer < 3; ++layer) {
      forward->wait_layer(layer);
      outputs.emplace_back(forward->layer_weights(layer).front().clone());
      forward->record_layer(layer);
    }
    forward->finish(true);
  }
  for (size_t index = 0; index < outputs.size(); ++index) {
    EXPECT_TRUE(torch::equal(outputs[index].cpu(),
                             torch::full({16},
                                         static_cast<int32_t>(index % 3) + 1,
                                         torch::dtype(torch::kBFloat16))));
  }
  runtime.close();
}
TEST(WeightStreamRuntimeTest, LoadsOnlyTheCurrentForwardAndRecoversAfterAbort) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  WeightStreamRuntime runtime(device,
                              /*total_layers=*/3,
                              /*resident_layers=*/0,
                              /*buffer_layers=*/1);
  for (int32_t layer = 0; layer < 3; ++layer) {
    runtime.append_layer(
        layer,
        {torch::full(
            {16}, layer + 1, torch::dtype(torch::kBFloat16).device(device))});
  }
  runtime.seal_and_allocate_buffers();
  auto first = runtime.submit();
  for (int32_t layer = 0; layer < 3; ++layer) {
    first->wait_layer(layer);
    first->record_layer(layer);
  }
  first->finish(true);
  // Until the next submit(), both slots still contain this forward's final
  // groups; finishing a forward must not enqueue next-forward H2D.
  ASSERT_EQ(aclrtSynchronizeDevice(), ACL_SUCCESS);
  EXPECT_TRUE(
      torch::equal(first->layer_weights(0).front().cpu(),
                   torch::full({16}, 3, torch::dtype(torch::kBFloat16))));
  EXPECT_TRUE(
      torch::equal(first->layer_weights(1).front().cpu(),
                   torch::full({16}, 2, torch::dtype(torch::kBFloat16))));

  auto interrupted = runtime.submit();
  auto discarded = runtime.submit();
  auto resumed = runtime.submit();
  EXPECT_NE(interrupted->layer_slots(), discarded->layer_slots());
  EXPECT_EQ(interrupted->layer_slots(), resumed->layer_slots());
  // Drop a queued forward before it can touch a slot. The successor must
  // still honor the dependencies of the interrupted forward.
  discarded->finish(false);
  interrupted->wait_layer(0);
  auto partial = interrupted->layer_weights(0).front().clone();
  interrupted->record_layer(0);
  interrupted->wait_layer(1);
  // The first slot may already have been reused for group 2. The successor
  // must wait for retirement instead of an event that will never be recorded.
  interrupted->cancel_pending_copies();
  EXPECT_THROW(interrupted->wait_layer(1), std::logic_error);
  interrupted->finish(false);
  std::vector<torch::Tensor> outputs;
  outputs.reserve(3);
  for (int32_t layer = 0; layer < 3; ++layer) {
    resumed->wait_layer(layer);
    outputs.emplace_back(resumed->layer_weights(layer).front().clone());
    resumed->record_layer(layer);
  }
  resumed->finish(true);
  EXPECT_TRUE(torch::equal(partial.cpu(),
                           torch::ones({16}, torch::dtype(torch::kBFloat16))));
  for (size_t index = 0; index < outputs.size(); ++index) {
    EXPECT_TRUE(torch::equal(outputs[index].cpu(),
                             torch::full({16},
                                         static_cast<int32_t>(index) + 1,
                                         torch::dtype(torch::kBFloat16))));
  }
  runtime.close();
}
class WeightStreamPrefetchTest : public testing::TestWithParam<int32_t> {};

TEST_P(WeightStreamPrefetchTest, LoadsG0BeforeThePreviousTailFinishes) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  const int32_t groups = GetParam();
  constexpr int32_t kGroupLayers = 2;
  const int32_t tail_layer = (groups - 1) * kGroupLayers;
  const int32_t total_layers = tail_layer + 1;  // A one-layer tail group.
  WeightStreamRuntime runtime(device,
                              total_layers,
                              /*resident_layers=*/0,
                              /*buffer_layers=*/kGroupLayers);
  for (int32_t layer = 0; layer < total_layers; ++layer) {
    runtime.append_layer(
        layer,
        {torch::full(
            {16}, layer + 1, torch::dtype(torch::kBFloat16).device(device))});
  }
  runtime.seal_and_allocate_buffers();
  const auto check_weights = [](const WeightForwardContext& frame,
                                int32_t layer) {
    EXPECT_TRUE(torch::equal(
        frame.layer_weights(layer).front().cpu(),
        torch::full({16}, layer + 1, torch::dtype(torch::kBFloat16))));
  };

  auto current = runtime.submit();
  auto next = runtime.submit();
  ASSERT_EQ(current->layer_slots().front(), 0u);
  ASSERT_EQ(next->layer_slots().front(), static_cast<size_t>(groups % 2));
  ASSERT_NE(next->layer_weights(0).front().data_ptr(),
            current->layer_weights(tail_layer).front().data_ptr());
  if (groups > 1) {
    EXPECT_EQ(
        next->layer_weights(0).front().data_ptr(),
        current->layer_weights(tail_layer - kGroupLayers).front().data_ptr());
  }
  for (int32_t layer = 0; layer < tail_layer; ++layer) {
    current->wait_layer(layer);
    current->record_layer(layer);
  }
  // The old tail has not recorded its consumer event. The next G0 must be
  // available now on the other slot, without overwriting the old tail.
  next->wait_layer(0);
  check_weights(*next, /*layer=*/0);
  current->wait_layer(tail_layer);
  check_weights(*current, tail_layer);
  current->record_layer(tail_layer);
  current->finish(true);
  for (int32_t layer = 0; layer < total_layers; ++layer) {
    next->wait_layer(layer);
    check_weights(*next, layer);
    next->record_layer(layer);
  }
  next->finish(true);
  auto third = runtime.submit();
  EXPECT_EQ(third->layer_slots(), current->layer_slots());
  third->finish(false);
  runtime.close();
}

INSTANTIATE_TEST_SUITE_P(GroupCounts,
                         WeightStreamPrefetchTest,
                         testing::Values(1, 5, 6));

TEST(WeightStreamRuntimeTest, CanClosePartiallyPackedInitialization) {
  const torch::Device device(torch::kPrivateUse1, 0);
  c10::DeviceGuard guard(device);
  WeightStreamRuntime runtime(device,
                              /*total_layers=*/6,
                              /*resident_layers=*/1,
                              /*buffer_layers=*/2);
  // One pinned group and one unfinished group must both be released, even
  // though initialization never reaches HBM-buffer allocation.
  auto weight =
      torch::ones({16, 17}, torch::dtype(torch::kBFloat16).device(device));
  for (int32_t layer = 0; layer < 4; ++layer) {
    runtime.append_layer(layer, {weight});
  }
  EXPECT_THROW(runtime.seal_and_allocate_buffers(), std::invalid_argument);
  runtime.close();
  runtime.close();
  EXPECT_THROW(runtime.append_layer(4, {weight}), std::invalid_argument);
  EXPECT_THROW(runtime.submit(), std::invalid_argument);
}
}  // namespace
}  // namespace xllm
