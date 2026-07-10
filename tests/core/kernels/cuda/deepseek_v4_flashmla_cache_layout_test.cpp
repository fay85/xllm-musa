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

#include <c10/musa/MUSAFunctions.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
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

torch::Tensor deepseek_v4_dense_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_paged_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t window_size,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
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

TEST(DeepseekV4FlashMlaCacheLayoutTest, PacksValueAndRopeInOneScatter) {
  if (c10::musa::device_count() <= 0) {
    GTEST_SKIP() << "MUSA not available, skipping test.";
  }
#if defined(XLLM_TORCH_MUSA)
  const torch::Device device(c10::DeviceType::PrivateUse1, 0);
#else
  const torch::Device device(torch::kCUDA, 0);
#endif
  auto options = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto values = torch::arange(3 * 512, options).reshape({3, 1, 512});
  auto cache = torch::zeros({2, 4, 1, 576}, options);
  auto slots = torch::tensor(
      {1, 6, 3}, torch::TensorOptions().device(device).dtype(torch::kInt32));

  backend::deepseek_v4_scatter_cache(cache, slots, values);
  c10::musa::device_synchronize();

  auto flat = cache.view({-1, 576});
  auto value_2d = values.view({-1, 512});
  for (int64_t row = 0; row < slots.size(0); ++row) {
    const int64_t slot = slots[row].item<int32_t>();
    EXPECT_TRUE(torch::equal(flat[slot].slice(0, 0, 512).cpu(),
                             value_2d[row].cpu()));
    EXPECT_TRUE(torch::equal(flat[slot].slice(0, 512, 576).cpu(),
                             value_2d[row].slice(0, 448, 512).cpu()));
  }
}

TEST(DeepseekV4FlashMlaCacheLayoutTest,
     PagedDecodeMatchesDenseWithPackedRows) {
  if (c10::musa::device_count() <= 0) {
    GTEST_SKIP() << "MUSA not available, skipping test.";
  }
#if defined(XLLM_TORCH_MUSA)
  const torch::Device device(c10::DeviceType::PrivateUse1, 0);
#else
  const torch::Device device(torch::kCUDA, 0);
#endif
  torch::manual_seed(20260710);
  auto options = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto i32 = torch::TensorOptions().device(device).dtype(torch::kInt32);
  constexpr int64_t kSequenceLength = 256;
  constexpr int64_t kPageSize = 64;
  constexpr int64_t kNumHeads = 16;
  constexpr int64_t kHeadDim = 512;

  auto q = (torch::randn({1, kNumHeads, kHeadDim}, options) * 0.1)
               .contiguous();
  auto values = (torch::randn({kSequenceLength, 1, kHeadDim}, options) * 0.1)
                    .contiguous();
  auto packed_cache = torch::zeros(
      {kSequenceLength / kPageSize, kPageSize, 1, kHeadDim + 64}, options);
  auto slots = torch::arange(kSequenceLength, i32);
  backend::deepseek_v4_scatter_cache(packed_cache, slots, values);

  auto block_table =
      torch::arange(kSequenceLength / kPageSize, i32).view({1, -1});
  auto sink = torch::linspace(-0.05, 0.05, kNumHeads, options)
                  .to(torch::kFloat32)
                  .contiguous();
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
  auto expected = backend::deepseek_v4_dense_attention_decode(
      q,
      values.squeeze(1).contiguous(),
      torch::Tensor(),
      sink,
      scale);
  auto actual = backend::deepseek_v4_paged_attention_decode(q,
                                                            packed_cache,
                                                            block_table,
                                                            0,
                                                            kSequenceLength,
                                                            kSequenceLength,
                                                            torch::Tensor(),
                                                            sink,
                                                            scale);
  c10::musa::device_synchronize();

  EXPECT_TRUE(torch::allclose(actual.cpu(), expected.cpu(), 2e-2, 2e-2))
      << "576-wide FlashMLA cache layout changed paged decode output; max_abs="
      << (actual.cpu() - expected.cpu()).abs().max().item<float>();
}

}  // namespace
}  // namespace test
}  // namespace xllm::kernel
