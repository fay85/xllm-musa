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

#include <optional>

namespace xllm::kernel {

#if defined(XLLM_TORCH_MUSA)
namespace musa {
#else
namespace cuda {
#endif

void deepseek_v4_scatter_cache(torch::Tensor cache,
                               torch::Tensor slot_ids,
                               torch::Tensor values);

torch::Tensor deepseek_v4_gather_cache(
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const std::optional<torch::Tensor>& output = std::nullopt);

#if defined(XLLM_TORCH_MUSA)
}  // namespace musa
namespace backend = musa;
#else
}  // namespace cuda
namespace backend = cuda;
#endif

namespace test {
namespace {

class DeepseekV4CacheOpsTest : public ::testing::Test {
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

TEST_F(DeepseekV4CacheOpsTest, ScatterCacheRoundTripsThroughGatherCache) {
  const int64_t num_blocks = 4;
  const int64_t block_size = 4;
  const int64_t head_dim = 8;
  const int64_t num_tokens = 5;

  auto fp32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto i64_opts = torch::TensorOptions().device(device_).dtype(torch::kInt64);

  auto cache =
      torch::zeros({num_blocks, block_size, 1, head_dim}, fp32_opts)
          .contiguous();
  auto values =
      (torch::arange(num_tokens * head_dim, fp32_opts).reshape(
           {num_tokens, 1, head_dim}) *
       0.125)
          .contiguous();
  auto slots = torch::tensor({0, 5, -1, 11, 13}, i32_opts);

  backend::deepseek_v4_scatter_cache(cache, slots, values);
  c10::musa::device_synchronize();

  auto flat_expected =
      torch::zeros({num_blocks * block_size, head_dim}, fp32_opts);
  auto valid_slots = torch::tensor({0, 5, 11, 13}, i64_opts);
  auto valid_rows = torch::tensor({0, 1, 3, 4}, i64_opts);
  flat_expected.index_copy_(
      /*dim=*/0,
      valid_slots,
      values.reshape({num_tokens, head_dim}).index_select(0, valid_rows));

  EXPECT_TRUE(torch::allclose(cache.view({-1, head_dim}), flat_expected))
      << "scatter-cache destination differs from expected flat cache.";

  auto block_table = torch::tensor({{0, 1, 2, 3}}, i32_opts);
  auto gathered = backend::deepseek_v4_gather_cache(
      cache, block_table, /*sequence_index=*/0, num_blocks * block_size);
  c10::musa::device_synchronize();

  EXPECT_TRUE(torch::allclose(gathered, flat_expected))
      << "gather-cache readback differs after scatter-cache write.";
}

TEST_F(DeepseekV4CacheOpsTest, ScatterCacheSupportsInt64SlotsAndBFloat16Rows) {
  const int64_t num_blocks = 3;
  const int64_t block_size = 3;
  const int64_t head_dim = 9;
  const int64_t num_tokens = 4;

  auto bf16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto i64_opts = torch::TensorOptions().device(device_).dtype(torch::kInt64);

  auto cache =
      torch::zeros({num_blocks, block_size, head_dim}, bf16_opts).contiguous();
  auto values =
      (torch::arange(num_tokens * head_dim,
                     torch::TensorOptions().device(device_).dtype(torch::kFloat32))
           .reshape({num_tokens, head_dim}) *
       0.03125)
          .to(torch::kBFloat16)
          .contiguous();
  auto slots = torch::tensor({8, 2, -1, 6}, i64_opts);

  backend::deepseek_v4_scatter_cache(cache, slots, values);
  c10::musa::device_synchronize();

  auto flat_expected =
      torch::zeros({num_blocks * block_size, head_dim}, bf16_opts);
  auto valid_slots = torch::tensor({8, 2, 6}, i64_opts);
  auto valid_rows = torch::tensor({0, 1, 3}, i64_opts);
  flat_expected.index_copy_(
      /*dim=*/0, valid_slots, values.index_select(0, valid_rows));

  EXPECT_TRUE(torch::allclose(cache.view({-1, head_dim}).to(torch::kFloat32),
                              flat_expected.to(torch::kFloat32)))
      << "bf16 scatter-cache destination differs from expected flat cache.";
}

}  // namespace
}  // namespace test
}  // namespace xllm::kernel
