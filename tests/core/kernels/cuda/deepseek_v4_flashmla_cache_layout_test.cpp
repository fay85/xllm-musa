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

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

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
  auto slots_cpu = slots.cpu();
  for (int64_t row = 0; row < slots.size(0); ++row) {
    const int64_t slot = slots_cpu[row].item<int32_t>();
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
  constexpr int64_t kPageSize = 128;
  constexpr int64_t kCacheBlocks = 8;
  constexpr int64_t kNumHeads = 16;
  constexpr int64_t kHeadDim = 512;

  auto q = (torch::randn({1, kNumHeads, kHeadDim}, options) * 0.1)
               .contiguous();
  auto values = (torch::randn({kSequenceLength, 1, kHeadDim}, options) * 0.1)
                    .contiguous();
  auto packed_cache = torch::zeros(
      {kCacheBlocks, kPageSize, 1, kHeadDim + 64}, options);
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
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN", "4096", 1);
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
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN");

  EXPECT_TRUE(torch::allclose(actual.cpu(), expected.cpu(), 2e-2, 2e-2))
      << "576-wide FlashMLA cache layout changed paged decode output; max_abs="
      << (actual.cpu() - expected.cpu()).abs().max().item<float>();
}

TEST(DeepseekV4FlashMlaCacheLayoutTest,
     RepeatedGrowingDecodeMatchesDenseForEpHeadCounts) {
  if (c10::musa::device_count() <= 0) {
    GTEST_SKIP() << "MUSA not available, skipping test.";
  }
#if defined(XLLM_TORCH_MUSA)
  const torch::Device device(c10::DeviceType::PrivateUse1, 0);
#else
  const torch::Device device(torch::kCUDA, 0);
#endif
  torch::manual_seed(20260711);
  auto options = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto i32 = torch::TensorOptions().device(device).dtype(torch::kInt32);
  constexpr int64_t kSequenceLength = 256;
  constexpr int64_t kPageSize = 128;
  constexpr int64_t kHeadDim = 512;
  const std::vector<int64_t> kv_lens = {
      1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 255, 256};

  auto values = (torch::randn({kSequenceLength, 1, kHeadDim}, options) * 0.1)
                    .contiguous();
  auto packed_cache =
      torch::zeros({8, kPageSize, 1, kHeadDim + 64}, options);
  auto block_table =
      torch::arange(kSequenceLength / kPageSize, i32).view({1, -1});
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN", "4096", 1);
  for (int64_t num_heads : {int64_t{16}, int64_t{8}}) {
    auto sink = torch::linspace(-0.05, 0.05, num_heads, options)
                    .to(torch::kFloat32)
                    .contiguous();
    for (int round = 0; round < 3; ++round) {
      packed_cache.zero_();
      int64_t populated_len = 0;
      for (int64_t kv_len : kv_lens) {
        backend::deepseek_v4_scatter_cache(
            packed_cache,
            torch::arange(populated_len, kv_len, i32),
            values.slice(/*dim=*/0, /*start=*/populated_len, /*end=*/kv_len));
        populated_len = kv_len;
        auto q = (torch::randn({1, num_heads, kHeadDim}, options) * 0.1)
                     .contiguous();
        auto expected = backend::deepseek_v4_dense_attention_decode(
            q,
            values.slice(/*dim=*/0, /*start=*/0, /*end=*/kv_len)
                .squeeze(1)
                .contiguous(),
            torch::Tensor(),
            sink,
            scale);
        auto actual = backend::deepseek_v4_paged_attention_decode(q,
                                                                  packed_cache,
                                                                  block_table,
                                                                  0,
                                                                  kv_len,
                                                                  kv_len,
                                                                  torch::Tensor(),
                                                                  sink,
                                                                  scale);
        c10::musa::device_synchronize();
        EXPECT_TRUE(torch::allclose(actual.cpu(), expected.cpu(), 2e-2, 2e-2))
            << "Mate direct MLA diverged at heads=" << num_heads
            << " round=" << round << " kv_len=" << kv_len
            << " max_abs="
            << (actual.cpu() - expected.cpu()).abs().max().item<float>();
      }
    }
  }
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN");
}

TEST(DeepseekV4FlashMlaCacheLayoutTest, DecodePerformanceAB) {
  const char* enabled = std::getenv("XLLM_DSV4_RUN_FLASHMLA_BENCHMARK");
  if (enabled == nullptr || std::string(enabled) != "1") {
    GTEST_SKIP() << "Set XLLM_DSV4_RUN_FLASHMLA_BENCHMARK=1 to run.";
  }
  if (c10::musa::device_count() <= 0) {
    GTEST_SKIP() << "MUSA not available, skipping test.";
  }
#if defined(XLLM_TORCH_MUSA)
  const torch::Device device(c10::DeviceType::PrivateUse1, 0);
#else
  const torch::Device device(torch::kCUDA, 0);
#endif
  torch::manual_seed(20260716);
  auto options = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto i32 = torch::TensorOptions().device(device).dtype(torch::kInt32);
  constexpr int64_t kPageSize = 128;
  constexpr int64_t kMaxKvLen = 4096;
  constexpr int64_t kNumHeads = 16;
  constexpr int64_t kHeadDim = 512;
  constexpr int64_t kWarmup = 5;
  constexpr int64_t kIterations = 100;

  auto q = torch::randn({1, kNumHeads, kHeadDim}, options).contiguous();
  auto values =
      torch::randn({kMaxKvLen, 1, kHeadDim}, options).contiguous();
  auto block_table =
      torch::arange(kMaxKvLen / kPageSize, i32).view({1, -1});
  auto sink = torch::linspace(-0.05, 0.05, kNumHeads, options)
                  .to(torch::kFloat32)
                  .contiguous();
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN", "4096", 1);
  for (int64_t kv_len :
       {int64_t{64},
        int64_t{128},
        int64_t{193},
        int64_t{256},
        int64_t{511},
        int64_t{512},
        int64_t{513},
        int64_t{1024},
        int64_t{2048},
        int64_t{4096}}) {
    auto packed_cache =
        torch::zeros({kMaxKvLen / kPageSize,
                      kPageSize,
                      1,
                      kHeadDim + 64},
                     options);
    backend::deepseek_v4_scatter_cache(
        packed_cache,
        torch::arange(kv_len, i32),
        values.slice(/*dim=*/0, /*start=*/0, /*end=*/kv_len));
    auto run = [&](int mode) {
      setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA", mode == 0 ? "0" : "1", 1);
      setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY",
             mode == 2 ? "1" : "0",
             1);
      return backend::deepseek_v4_paged_attention_decode(q,
                                                         packed_cache,
                                                         block_table,
                                                         0,
                                                         kv_len,
                                                         kv_len,
                                                         torch::Tensor(),
                                                         sink,
                                                         scale);
    };
    for (int64_t i = 0; i < kWarmup; ++i) {
      (void)run(0);
      (void)run(1);
      (void)run(2);
    }
    c10::musa::device_synchronize();
    auto fallback = run(0);
    auto compact = run(1);
    auto zero_copy = run(2);
    c10::musa::device_synchronize();
    EXPECT_TRUE(torch::allclose(
        compact.cpu().to(torch::kFloat32),
        fallback.cpu().to(torch::kFloat32),
        /*rtol=*/2e-2,
        /*atol=*/2e-2));
    EXPECT_TRUE(torch::allclose(
        zero_copy.cpu().to(torch::kFloat32),
        fallback.cpu().to(torch::kFloat32),
        /*rtol=*/2e-2,
        /*atol=*/2e-2));

    auto measure = [&](int mode) {
      const auto start = std::chrono::steady_clock::now();
      for (int64_t i = 0; i < kIterations; ++i) {
        (void)run(mode);
      }
      c10::musa::device_synchronize();
      return std::chrono::duration<double, std::micro>(
                 std::chrono::steady_clock::now() - start)
                 .count() /
             static_cast<double>(kIterations);
    };
    const double fallback_us = measure(0);
    const double compact_us = measure(1);
    const double zero_copy_us = measure(2);
    std::cout << "DSV4_FLASHMLA_AB kv_len=" << kv_len
              << " fallback_us=" << fallback_us
              << " compact_us=" << compact_us
              << " zero_copy_us=" << zero_copy_us
              << " compact_speedup=" << fallback_us / compact_us
              << " zero_copy_speedup=" << fallback_us / zero_copy_us
              << std::endl;
  }
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY");
}

TEST(DeepseekV4FlashMlaCacheLayoutTest,
     ModelScaleDecodeMatchesDenseWithAndWithoutSink) {
  if (c10::musa::device_count() <= 0) {
    GTEST_SKIP() << "MUSA not available, skipping test.";
  }
#if defined(XLLM_TORCH_MUSA)
  const torch::Device device(c10::DeviceType::PrivateUse1, 0);
#else
  const torch::Device device(torch::kCUDA, 0);
#endif
  torch::manual_seed(20260712);
  auto options = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto i32 = torch::TensorOptions().device(device).dtype(torch::kInt32);
  constexpr int64_t kSequenceLength = 128;
  constexpr int64_t kPageSize = 128;
  constexpr int64_t kNumHeads = 16;
  constexpr int64_t kHeadDim = 512;

  auto values = torch::randn({kSequenceLength, 1, kHeadDim}, options)
                    .contiguous();
  auto block_table = torch::zeros({1, 1}, i32);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN", "4096", 1);
  for (int64_t kv_len : {int64_t{30}, int64_t{64}, int64_t{128}}) {
    auto packed_cache =
        torch::zeros({4, kPageSize, 1, kHeadDim + 64}, options);
    backend::deepseek_v4_scatter_cache(
        packed_cache,
        torch::arange(kv_len, i32),
        values.slice(/*dim=*/0, /*start=*/0, /*end=*/kv_len));
    auto q = torch::randn({1, kNumHeads, kHeadDim}, options).contiguous();
    for (const auto& sink :
         {torch::Tensor(),
          torch::linspace(-2.5, 2.5, kNumHeads, options)
              .to(torch::kFloat32)
              .contiguous()}) {
      auto expected = backend::deepseek_v4_dense_attention_decode(
          q,
          values.slice(/*dim=*/0, /*start=*/0, /*end=*/kv_len)
              .squeeze(1)
              .contiguous(),
          torch::Tensor(),
          sink,
          scale);
      auto actual = backend::deepseek_v4_paged_attention_decode(q,
                                                                packed_cache,
                                                                block_table,
                                                                0,
                                                                kv_len,
                                                                kv_len,
                                                                torch::Tensor(),
                                                                sink,
                                                                scale);
      c10::musa::device_synchronize();
      auto actual_cpu = actual.cpu().to(torch::kFloat32);
      auto expected_cpu = expected.cpu().to(torch::kFloat32);
      EXPECT_TRUE(torch::allclose(actual_cpu, expected_cpu, 1e-2, 1e-2))
          << "Mate model-scale MLA diverged at kv_len=" << kv_len
          << " has_sink=" << sink.defined() << " max_abs="
          << (actual_cpu - expected_cpu).abs().max().item<float>();
    }
  }
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN");
}

TEST(DeepseekV4FlashMlaCacheLayoutTest,
     CompactsFragmentedPhysicalPagesAndNonzeroSequence) {
  if (c10::musa::device_count() <= 0) {
    GTEST_SKIP() << "MUSA not available, skipping test.";
  }
#if defined(XLLM_TORCH_MUSA)
  const torch::Device device(c10::DeviceType::PrivateUse1, 0);
#else
  const torch::Device device(torch::kCUDA, 0);
#endif
  torch::manual_seed(20260714);
  auto options = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto i32 = torch::TensorOptions().device(device).dtype(torch::kInt32);
  constexpr int64_t kKvLen = 193;
  constexpr int64_t kPageSize = 128;
  constexpr int64_t kCacheBlocks = 8;
  constexpr int64_t kNumHeads = 16;
  constexpr int64_t kHeadDim = 512;

  auto q = torch::randn({1, kNumHeads, kHeadDim}, options).contiguous();
  auto values = torch::randn({kKvLen, 1, kHeadDim}, options).contiguous();
  auto packed_cache = torch::full(
      {kCacheBlocks, kPageSize, 1, kHeadDim + 64}, NAN, options);
  auto block_table = torch::tensor(
      {{0, 0, 0, 0}, {5, 2, 0, 0}}, i32);
  auto slots = torch::empty({kKvLen}, i32);
  auto slots_cpu = torch::empty({kKvLen}, torch::TensorOptions().dtype(torch::kInt32));
  auto slots_accessor = slots_cpu.accessor<int32_t, 1>();
  for (int64_t token = 0; token < kKvLen; ++token) {
    const int64_t physical_block = token < kPageSize ? 5 : 2;
    slots_accessor[token] = physical_block * kPageSize + token % kPageSize;
  }
  slots.copy_(slots_cpu);
  backend::deepseek_v4_scatter_cache(packed_cache, slots, values);

  auto expected = backend::deepseek_v4_dense_attention_decode(
      q,
      values.squeeze(1).contiguous(),
      torch::Tensor(),
      torch::Tensor(),
      1.0 / std::sqrt(static_cast<double>(kHeadDim)));

  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN", "4096", 1);
  auto actual = backend::deepseek_v4_paged_attention_decode(q,
                                                            packed_cache,
                                                            block_table,
                                                            1,
                                                            kKvLen,
                                                            kKvLen,
                                                            torch::Tensor(),
                                                            torch::Tensor(),
                                                            1.0 / std::sqrt(static_cast<double>(kHeadDim)));
  c10::musa::device_synchronize();
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN");

  auto actual_cpu = actual.cpu().to(torch::kFloat32);
  auto expected_cpu = expected.cpu().to(torch::kFloat32);
  EXPECT_TRUE(actual_cpu.isfinite().all().item<bool>());
  EXPECT_TRUE(torch::allclose(actual_cpu, expected_cpu, 1e-2, 1e-2))
      << "Mate FlashMLA failed for fragmented pages/nonzero sequence; max_abs="
      << (actual_cpu - expected_cpu).abs().max().item<float>();
}

TEST(DeepseekV4FlashMlaCacheLayoutTest,
     IgnoresUninitializedRowsAfterActivePrefix) {
  if (c10::musa::device_count() <= 0) {
    GTEST_SKIP() << "MUSA not available, skipping test.";
  }
#if defined(XLLM_TORCH_MUSA)
  const torch::Device device(c10::DeviceType::PrivateUse1, 0);
#else
  const torch::Device device(torch::kCUDA, 0);
#endif
  torch::manual_seed(20260713);
  auto options = torch::TensorOptions().device(device).dtype(torch::kBFloat16);
  auto i32 = torch::TensorOptions().device(device).dtype(torch::kInt32);
  constexpr int64_t kPageSize = 128;
  constexpr int64_t kNumHeads = 16;
  constexpr int64_t kHeadDim = 512;

  auto q = torch::randn({1, kNumHeads, kHeadDim}, options).contiguous();
  auto sink = torch::linspace(-2.5, 2.5, kNumHeads, options)
                  .to(torch::kFloat32)
                  .contiguous();
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));

  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN", "4096", 1);
  for (int64_t kv_len :
       {int64_t{67}, int64_t{128}, int64_t{193}, int64_t{256}}) {
    auto values =
        torch::randn({kv_len, 1, kHeadDim}, options).contiguous();
    auto packed_cache =
        torch::full({4, kPageSize, 1, kHeadDim + 64}, NAN, options);
    backend::deepseek_v4_scatter_cache(
        packed_cache, torch::arange(kv_len, i32), values);
    auto block_table = torch::arange(
                           (kv_len + kPageSize - 1) / kPageSize,
                           i32)
                           .view({1, -1});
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
                                                              kv_len,
                                                              kv_len,
                                                              torch::Tensor(),
                                                              sink,
                                                              scale);
    c10::musa::device_synchronize();
    auto actual_cpu = actual.cpu().to(torch::kFloat32);
    auto expected_cpu = expected.cpu().to(torch::kFloat32);
    EXPECT_TRUE(actual_cpu.isfinite().all().item<bool>())
        << "non-finite output at kv_len=" << kv_len;
    EXPECT_TRUE(torch::allclose(actual_cpu, expected_cpu, 1e-2, 1e-2))
        << "Mate FlashMLA consumed inactive NaN cache rows at kv_len="
        << kv_len << " max_abs="
        << (actual_cpu - expected_cpu).abs().max().item<float>();
  }
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MIN_KV_LEN");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_ZERO_COPY");
  unsetenv("XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN");

}

}  // namespace
}  // namespace test
}  // namespace xllm::kernel
