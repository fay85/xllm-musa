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

#include <cstdlib>
#include <optional>

namespace xllm::kernel {

#if defined(XLLM_TORCH_MUSA)
namespace musa {
#else
namespace cuda {
#endif

torch::Tensor deepseek_v4_dense_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_paged_attention_decode_with_paged_compressed_kv(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t window_size,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& compressed_cache,
    const torch::Tensor& compressed_block_table,
    int64_t compressed_sequence_index,
    int64_t compressed_kv_len,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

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

class DeepseekV4PagedCompressedAttentionDecodeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (c10::musa::device_count() <= 0) {
      GTEST_SKIP() << "MUSA not available, skipping test.";
    }
    torch::manual_seed(20260710);
#if defined(XLLM_TORCH_MUSA)
    device_ = torch::Device(c10::DeviceType::PrivateUse1, 0);
#else
    device_ = torch::Device(torch::kCUDA, 0);
#endif
  }

  void expect_matches_gather_dense(const torch::Tensor& q,
                                   const torch::Tensor& cache,
                                   const torch::Tensor& block_table,
                                   int64_t sequence_index,
                                   int64_t kv_len,
                                   int64_t window_size,
                                   const torch::Tensor& dense_compressed_kv,
                                   const torch::Tensor& compressed_cache,
                                   const torch::Tensor& compressed_block_table,
                                   int64_t compressed_sequence_index,
                                   int64_t compressed_kv_len,
                                   const torch::Tensor& attn_sink,
                                   double softmax_scale) const {
    auto dense_kv = backend::deepseek_v4_gather_cache(
        cache, block_table, sequence_index, kv_len);
    auto dense_compressed =
        backend::deepseek_v4_gather_cache(compressed_cache,
                                          compressed_block_table,
                                          compressed_sequence_index,
                                          compressed_kv_len);
    c10::musa::device_synchronize();

    dense_kv = dense_kv.reshape({-1, dense_kv.size(dense_kv.dim() - 1)});
    if (window_size > 0 && dense_kv.size(0) > window_size) {
      dense_kv = dense_kv.slice(
          /*dim=*/0, dense_kv.size(0) - window_size, dense_kv.size(0));
    }
    if (dense_compressed_kv.defined() && dense_compressed_kv.numel() > 0) {
      dense_compressed =
          torch::cat({dense_compressed, dense_compressed_kv}, /*dim=*/0);
    }

    auto expected = backend::deepseek_v4_dense_attention_decode(
        q.contiguous(),
        dense_kv.contiguous(),
        dense_compressed.contiguous(),
        attn_sink,
        softmax_scale);
    auto actual =
        backend::deepseek_v4_paged_attention_decode_with_paged_compressed_kv(
            q.contiguous(),
            cache,
            block_table,
            sequence_index,
            kv_len,
            window_size,
            dense_compressed_kv,
            compressed_cache,
            compressed_block_table,
            compressed_sequence_index,
            compressed_kv_len,
            attn_sink,
            softmax_scale);
    c10::musa::device_synchronize();

    EXPECT_TRUE(torch::allclose(actual.cpu(), expected.cpu(), 1e-5, 1e-5))
        << "paged compressed decode output diverges from gather+dense "
           "reference\n"
        << "actual=" << actual.cpu() << "\nexpected=" << expected.cpu();
  }

  torch::Device device_ = torch::Device(torch::kCPU);
};

TEST_F(DeepseekV4PagedCompressedAttentionDecodeTest,
       SupportsMixedBlockTableDtypesAndDenseTail) {
  unsetenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED");
  auto fp32 = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32 = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto i64 = torch::TensorOptions().device(device_).dtype(torch::kInt64);

  auto q = torch::randn({1, 3, 8}, fp32) * 0.2;
  auto cache = torch::randn({6, 4, 1, 8}, fp32).contiguous();
  auto block_table = torch::tensor({{2, 5, 0}, {3, 1, 4}}, i32);
  auto compressed_cache = torch::randn({7, 3, 1, 8}, fp32).contiguous();
  auto compressed_block_table = torch::tensor({{5, 2, 0}, {4, 1, 6}}, i64);
  auto dense_tail = torch::randn({2, 8}, fp32) * 0.1;
  auto sink = torch::tensor({0.11f, -0.03f, 0.07f}, fp32);

  expect_matches_gather_dense(q,
                              cache,
                              block_table,
                              /*sequence_index=*/1,
                              /*kv_len=*/11,
                              /*window_size=*/6,
                              dense_tail,
                              compressed_cache,
                              compressed_block_table,
                              /*compressed_sequence_index=*/1,
                              /*compressed_kv_len=*/7,
                              sink,
                              /*softmax_scale=*/0.37);
}

TEST_F(DeepseekV4PagedCompressedAttentionDecodeTest,
       WarpFusedPathReadsCompressedCacheDirectly) {
  setenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED", "1", 1);
  setenv(
      "XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN", "512", 1);
  auto fp32 = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32 = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto i64 = torch::TensorOptions().device(device_).dtype(torch::kInt64);

  auto q = torch::randn({1, 5, 16}, fp32) * 0.2;
  auto cache = torch::randn({8, 4, 1, 16}, fp32).contiguous();
  auto block_table = torch::tensor({{7, 2, 5, 1}, {3, 6, 0, 4}}, i64);
  auto compressed_cache = torch::randn({6, 4, 1, 16}, fp32).contiguous();
  auto compressed_block_table = torch::tensor({{4, 1, 5}, {2, 0, 3}}, i32);
  auto sink = torch::tensor({0.01f, -0.02f, 0.03f, -0.04f, 0.05f}, fp32);

  expect_matches_gather_dense(q,
                              cache,
                              block_table,
                              /*sequence_index=*/0,
                              /*kv_len=*/14,
                              /*window_size=*/9,
                              torch::Tensor(),
                              compressed_cache,
                              compressed_block_table,
                              /*compressed_sequence_index=*/0,
                              /*compressed_kv_len=*/9,
                              sink,
                              /*softmax_scale=*/0.21);

  unsetenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED");
  unsetenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN");
}

}  // namespace
}  // namespace test
}  // namespace xllm::kernel
