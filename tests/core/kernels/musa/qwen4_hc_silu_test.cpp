/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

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

#include "core/kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
namespace {

TEST(Qwen4HcSiluTest, FusedDownScalesBeforeActivation) {
  int device_count = 0;
  if (musaGetDeviceCount(&device_count) != musaSuccess || device_count == 0) {
    GTEST_SKIP() << "MUSA device unavailable";
  }
  at::detail::getMUSAHooks().initMUSA();
  torch::NoGradGuard guard;
  const torch::Device device(torch::kPrivateUse1, 0);
  constexpr int64_t kHcCount = 4;
  // Exact single-channel products isolate SiLU from GEMM reduction rounding.
  const auto down = torch::zeros({256, 8192}, torch::kBFloat16);
  down.select(1, 0).copy_(torch::arange(256, torch::kFloat).remainder(17) - 8);
  const auto weight = down.to(device);
  const auto injection = down.narrow(0, 0, kHcCount).to(device);
  for (int64_t rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 18, 21, 24, 32}) {
    SCOPED_TRACE(rows);
    auto input = torch::zeros({rows, 8192}, torch::kBFloat16);
    input.select(1, 0).copy_(torch::arange(rows, torch::kFloat).remainder(3) +
                             1);
    const auto gpu = input.to(device);
    const auto projected =
        input.select(1, 0).unsqueeze(1) * down.select(1, 0).unsqueeze(0);
    const auto scaled = projected.to(torch::kFloat) / kHcCount;
    const auto expected =
        (scaled * torch::sigmoid(scaled)).to(torch::kBFloat16);
    ASSERT_TRUE(torch::equal(
        qwen4_hc_silu_scale(projected.to(device), kHcCount).cpu(), expected));
    for (const auto& inject : {torch::Tensor(), injection}) {
      ASSERT_TRUE(qwen4_hc_down_silu_inject_supported(gpu, weight, inject));
      const auto result =
          qwen4_hc_down_silu_inject(gpu, weight, inject, kHcCount);
      EXPECT_TRUE(torch::equal(result.first.cpu(), expected));
      if (inject.defined()) {
        EXPECT_TRUE(torch::equal(result.second.cpu(),
                                 projected.narrow(1, 0, kHcCount)));
      }
    }
  }
}
}  // namespace
}  // namespace xllm::kernel::musa
