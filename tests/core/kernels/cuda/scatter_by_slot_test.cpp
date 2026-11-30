/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <gtest/gtest.h>
#include <c10/musa/MUSAFunctions.h>
#include <torch/torch.h>

namespace xllm::kernel {

#if defined(XLLM_TORCH_MUSA)
namespace musa {
#else
namespace cuda {
#endif

void scatter_by_slot(torch::Tensor cache,
                     torch::Tensor slot_ids,
                     torch::Tensor values);

#if defined(XLLM_TORCH_MUSA)
}  // namespace musa
namespace backend = musa;
#else
}  // namespace cuda
namespace backend = cuda;
#endif

namespace test {
namespace {

class ScatterBySlotTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (c10::musa::device_count() <= 0) {
      GTEST_SKIP() << "MUSA not available, skipping test.";
    }
#if defined(XLLM_TORCH_MUSA)
    device_ = torch::Device(c10::DeviceType::PrivateUse1, 0);
#else
    device_ = torch::Device(torch::kCUDA, 0);
#endif
  }

  torch::Device device_ = torch::Device(torch::kCPU);
};

TEST_F(ScatterBySlotTest, HandlesInt32SlotsAndSkipsNegativeSlots) {
  auto fp32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  auto cache = torch::zeros({6, 4}, fp32_opts);
  auto values = torch::arange(16, fp32_opts).reshape({4, 4}).contiguous();
  auto slots = torch::tensor({2, -1, 4, 1}, i32_opts);

  backend::scatter_by_slot(cache, slots, values);
  c10::musa::device_synchronize();

  auto expected = torch::zeros({6, 4}, torch::kFloat32);
  expected.index_put_({2}, torch::tensor({0, 1, 2, 3}, torch::kFloat32));
  expected.index_put_({4}, torch::tensor({8, 9, 10, 11}, torch::kFloat32));
  expected.index_put_({1}, torch::tensor({12, 13, 14, 15}, torch::kFloat32));

  EXPECT_TRUE(torch::allclose(cache.cpu(), expected));
}

TEST_F(ScatterBySlotTest, HandlesInt64SlotsAndFlattensValueRows) {
  auto fp32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i64_opts = torch::TensorOptions().device(device_).dtype(torch::kInt64);

  auto cache = torch::zeros({8, 3}, fp32_opts);
  auto values = torch::arange(12, fp32_opts).reshape({2, 2, 3}).contiguous();
  auto slots = torch::tensor({7, 0, 3}, i64_opts);

  backend::scatter_by_slot(cache, slots, values);
  c10::musa::device_synchronize();

  auto expected = torch::zeros({8, 3}, torch::kFloat32);
  expected.index_put_({7}, torch::tensor({0, 1, 2}, torch::kFloat32));
  expected.index_put_({0}, torch::tensor({3, 4, 5}, torch::kFloat32));
  expected.index_put_({3}, torch::tensor({6, 7, 8}, torch::kFloat32));

  EXPECT_TRUE(torch::allclose(cache.cpu(), expected));
}

}  // namespace
}  // namespace test
}  // namespace xllm::kernel
