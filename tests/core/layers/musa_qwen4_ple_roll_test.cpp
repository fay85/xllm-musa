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

#include <gtest/gtest.h>
#include <musa_runtime_api.h>
#include <torch/torch.h>
#include <torch_musa/csrc/core/MUSAHooksInterface.h>

#include <cstdint>

#include "core/layers/musa/qwen4_ple.h"

namespace xllm::layer {
namespace {

TEST(Qwen4PleRollTest, CommitsOnlyAcceptedRowsAfterLiveSlotChange) {
  int device_count = 0;
  if (musaGetDeviceCount(&device_count) != musaSuccess || device_count == 0) {
    GTEST_SKIP() << "MUSA device unavailable";
  }
  at::detail::getMUSAHooks().initMUSA();
  torch::NoGradGuard guard;
  const torch::Device device(torch::kPrivateUse1, 0);
  const auto options = torch::dtype(torch::kFloat).device(device);
  ModelArgs args;
  args.hc_count(2)
      .hidden_size(8)
      .vocab_size(128)
      .ple_embed_dim(16)
      .ngram_size(3)
      .heads_per_ngram(1)
      .ngram_vocab_size_base(127)
      .ple_conv_kernel_size(3)
      .split_ngram_parts(1)
      .rms_norm_eps(1e-6);
  Qwen4PLEImpl ple(args, /*ple_dense_layer_id=*/0, options);
  for (auto& param : ple.parameters()) {
    param.copy_(torch::sin(torch::arange(param.numel(), torch::kFloat) * 0.17)
                    .view_as(param));
  }
  const auto ids = torch::arange(1, 16, torch::kLong);
  const auto streams =
      torch::cos(torch::arange(240, torch::kFloat)).view({15, 16}).to(device);
  const auto positions = torch::arange(15, torch::kLong);
  const auto run =
      [&](int32_t slot, int64_t start, int64_t count, bool verify) {
        return ple
            .forward(streams.narrow(0, start, count),
                     ids.narrow(0, start, count),
                     {},
                     positions.narrow(0, start, count),
                     verify,
                     {slot})
            .cpu();
      };
  for (int32_t accepted : {1, 2, 3}) {
    SCOPED_TRACE(accepted);
    run(1, 0, 8, false);
    run(1, 8, 3, true);
    ple.copy_live_state(1, 2, /*preserve_pending=*/true);
    ple.copy_live_state(1, 3, /*preserve_pending=*/false);
    const auto expected = run(1, 8 + accepted, 3, true);
    const auto rolled = run(2, 8 + accepted, 3, true);
    const auto stale = run(3, 8 + accepted, 3, true);
    EXPECT_TRUE(torch::equal(expected, rolled));
    EXPECT_FALSE(torch::equal(expected, stale));
  }
}

}  // namespace
}  // namespace xllm::layer
