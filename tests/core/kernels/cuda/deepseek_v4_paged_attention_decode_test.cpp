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

class DeepseekV4PagedAttentionDecodeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (c10::musa::device_count() <= 0) {
      GTEST_SKIP() << "MUSA not available, skipping test.";
    }
    torch::manual_seed(2026);
#if defined(XLLM_TORCH_MUSA)
    device_ = torch::Device(c10::DeviceType::PrivateUse1, 0);
#else
    device_ = torch::Device(torch::kCUDA, 0);
#endif
  }

  torch::Tensor gather_dense_reference(const torch::Tensor& q,
                                       const torch::Tensor& cache,
                                       const torch::Tensor& block_table,
                                       int64_t sequence_index,
                                       int64_t kv_len,
                                       int64_t window_size,
                                       const torch::Tensor& compressed_kv,
                                       const torch::Tensor& attn_sink,
                                       double softmax_scale) const {
    auto gathered =
        backend::deepseek_v4_gather_cache(
            cache, block_table, sequence_index, kv_len);
    c10::musa::device_synchronize();

    auto kv = gathered.reshape({-1, gathered.size(gathered.dim() - 1)});
    if (window_size > 0 && kv.size(0) > window_size) {
      kv = kv.slice(/*dim=*/0,
                    /*start=*/kv.size(0) - window_size,
                    /*end=*/kv.size(0));
    }

    auto out = backend::deepseek_v4_dense_attention_decode(q.contiguous(),
                                                           kv.contiguous(),
                                                           compressed_kv,
                                                           attn_sink,
                                                           softmax_scale);
    c10::musa::device_synchronize();
    return out;
  }

  void expect_paged_matches_gather_dense(const torch::Tensor& q,
                                         const torch::Tensor& cache,
                                         const torch::Tensor& block_table,
                                         int64_t sequence_index,
                                         int64_t kv_len,
                                         int64_t window_size,
                                         const torch::Tensor& compressed_kv,
                                         const torch::Tensor& attn_sink,
                                         double softmax_scale) const {
    auto expected = gather_dense_reference(q,
                                           cache,
                                           block_table,
                                           sequence_index,
                                           kv_len,
                                           window_size,
                                           compressed_kv,
                                           attn_sink,
                                           softmax_scale);
    auto actual = backend::deepseek_v4_paged_attention_decode(q.contiguous(),
                                                              cache,
                                                              block_table,
                                                              sequence_index,
                                                              kv_len,
                                                              window_size,
                                                              compressed_kv,
                                                              attn_sink,
                                                              softmax_scale);
    c10::musa::device_synchronize();

    EXPECT_TRUE(
        torch::allclose(actual.cpu(), expected.cpu(), 1e-5, 1e-5))
        << "paged decode output diverges from gather+dense reference\n"
        << "actual=" << actual.cpu() << "\nexpected=" << expected.cpu();
  }

  torch::Device device_ = torch::Device(torch::kCPU);
};

TEST_F(DeepseekV4PagedAttentionDecodeTest,
       MatchesGatherDenseWithWindowCompressedKvAndSink) {
  const int64_t num_blocks = 5;
  const int64_t block_size = 4;
  const int64_t head_dim = 8;
  const int64_t num_heads = 3;
  const int64_t sequence_index = 1;
  const int64_t kv_len = 11;
  const int64_t window_size = 6;
  const double softmax_scale = 0.37;

  auto fp32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  auto q = torch::randn({1, num_heads, head_dim}, fp32_opts) * 0.2;
  auto cache =
      (torch::arange(num_blocks * block_size * head_dim, fp32_opts)
           .reshape({num_blocks, block_size, 1, head_dim}) *
       0.01)
          .contiguous();
  auto block_table = torch::tensor({{2, 0, 4, 1}, {3, 1, 0, 2}}, i32_opts);
  auto compressed_kv = torch::randn({3, head_dim}, fp32_opts) * 0.1;
  auto attn_sink = torch::tensor({0.15f, -0.05f, 0.07f}, fp32_opts);

  expect_paged_matches_gather_dense(q,
                                    cache,
                                    block_table,
                                    sequence_index,
                                    kv_len,
                                    window_size,
                                    compressed_kv,
                                    attn_sink,
                                    softmax_scale);
}

TEST_F(DeepseekV4PagedAttentionDecodeTest,
       MatchesGatherDenseWithInt64BlockTableAndFullWindow) {
  const int64_t num_blocks = 4;
  const int64_t block_size = 3;
  const int64_t head_dim = 7;
  const int64_t num_heads = 2;
  const int64_t sequence_index = 0;
  const int64_t kv_len = 9;
  const int64_t window_size = 0;
  const double softmax_scale = 0.5;

  auto fp32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i64_opts = torch::TensorOptions().device(device_).dtype(torch::kInt64);

  auto q = torch::randn({1, num_heads, head_dim}, fp32_opts) * 0.2;
  auto cache =
      (torch::arange(num_blocks * block_size * head_dim, fp32_opts)
           .reshape({num_blocks, block_size, head_dim}) *
       0.02)
          .contiguous();
  auto block_table = torch::tensor({{1, 3, 0}, {2, 0, 1}}, i64_opts);

  expect_paged_matches_gather_dense(q,
                                    cache,
                                    block_table,
                                    sequence_index,
                                    kv_len,
                                    window_size,
                                    torch::Tensor(),
                                    torch::Tensor(),
                                    softmax_scale);
}

TEST_F(DeepseekV4PagedAttentionDecodeTest,
       MatchesGatherDenseWhenWindowExceedsKvLen) {
  const int64_t num_blocks = 3;
  const int64_t block_size = 5;
  const int64_t head_dim = 6;
  const int64_t num_heads = 4;
  const int64_t sequence_index = 0;
  const int64_t kv_len = 7;
  const int64_t window_size = 64;
  const double softmax_scale = 0.25;

  auto fp32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  auto q = torch::randn({1, num_heads, head_dim}, fp32_opts) * 0.2;
  auto cache =
      torch::randn({num_blocks, block_size, 1, head_dim}, fp32_opts).contiguous();
  auto block_table = torch::tensor({{0, 2, 1}}, i32_opts);
  auto compressed_kv = torch::randn({2, head_dim}, fp32_opts) * 0.1;

  expect_paged_matches_gather_dense(q,
                                    cache,
                                    block_table,
                                    sequence_index,
                                    kv_len,
                                    window_size,
                                    compressed_kv,
                                    torch::Tensor(),
                                    softmax_scale);
}

TEST_F(DeepseekV4PagedAttentionDecodeTest,
       WarpFusedPathMatchesGatherDenseReference) {
  setenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED", "1", 1);
  setenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN",
         "4096",
         1);

  const int64_t num_blocks = 6;
  const int64_t block_size = 4;
  const int64_t head_dim = 16;
  const int64_t num_heads = 5;
  const int64_t sequence_index = 1;
  const int64_t kv_len = 14;
  const int64_t window_size = 9;
  const double softmax_scale = 0.21;

  auto fp32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  auto q = torch::randn({1, num_heads, head_dim}, fp32_opts) * 0.2;
  auto cache =
      torch::randn({num_blocks, block_size, 1, head_dim}, fp32_opts).contiguous();
  auto block_table = torch::tensor({{0, 2, 3, 5}, {4, 1, 0, 3}}, i32_opts);
  auto compressed_kv = torch::randn({5, head_dim}, fp32_opts) * 0.1;
  auto attn_sink =
      torch::tensor({0.01f, -0.03f, 0.02f, 0.04f, -0.02f}, fp32_opts);

  expect_paged_matches_gather_dense(q,
                                    cache,
                                    block_table,
                                    sequence_index,
                                    kv_len,
                                    window_size,
                                    compressed_kv,
                                    attn_sink,
                                    softmax_scale);

  unsetenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED");
  unsetenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN");
}

}  // namespace
}  // namespace test
}  // namespace xllm::kernel
