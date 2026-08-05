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

#include "kv_cache_estimation.h"

#include <gtest/gtest.h>

#include <cstdlib>

#include "framework/model/model_args.h"

namespace xllm {
namespace {

ModelArgs make_standard_args() {
  ModelArgs model_args;
  model_args.n_layers(4).head_dim(16);
  return model_args;
}

KVCacheEstimateOptions make_estimate_options() {
  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat16;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 1024 * 1024;
  options.block_size = 16;
  options.world_size = 1;
  options.n_local_kv_heads = 2;
  options.max_seqs_per_batch = 8;
  options.max_concurrent_requests = 8;
  return options;
}

}  // namespace

TEST(KVCacheEstimationTest, EstimatesStandardAttentionBlocks) {
  ModelArgs model_args = make_standard_args();
  KVCacheEstimateOptions options = make_estimate_options();

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.cache_size_in_bytes(), 1024 * 1024);
  EXPECT_EQ(capacity.block_size(), 16);
  EXPECT_EQ(capacity.slot_size(), 128);
  EXPECT_EQ(capacity.n_layers(), 4);
  EXPECT_EQ(capacity.num_full_attention_layers(), 4);
  EXPECT_EQ(capacity.num_linear_attention_layers(), 0);
  EXPECT_EQ(capacity.n_blocks(), 128);
}

TEST(KVCacheEstimationTest, ReservesLinearAttentionState) {
  ModelArgs model_args = make_standard_args();
  model_args.full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  KVCacheEstimateOptions options = make_estimate_options();
  options.n_local_linear_k_heads = 2;
  options.n_local_linear_v_heads = 2;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.num_full_attention_layers(), 2);
  EXPECT_EQ(capacity.num_linear_attention_layers(), 2);
  EXPECT_EQ(capacity.num_linear_state_blocks(), 10);
  EXPECT_EQ(capacity.linear_slot_size(), 256);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 5120);
  EXPECT_EQ(capacity.n_blocks(), 254);
}

TEST(KVCacheEstimationTest, Qwen35MtpExpandsConvStateLen) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("qwen3_5")
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  KVCacheEstimateOptions options = make_estimate_options();
  options.n_local_linear_k_heads = 2;
  options.n_local_linear_v_heads = 2;
  options.num_speculative_tokens = 1;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.linear_conv_state_len(), 3);
  EXPECT_EQ(capacity.linear_ssm_checkpoint_stride(), 2);
  EXPECT_EQ(capacity.linear_slot_size(), 448);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 8960);
}

TEST(KVCacheEstimationTest, Qwen35TextMtpUsesSsmCheckpointStride) {
  ModelArgs model_args = make_standard_args();
  model_args.model_type("qwen3_5_text")
      .full_attention_interval(2)
      .linear_num_key_heads(2)
      .linear_num_value_heads(2)
      .linear_key_head_dim(4)
      .linear_value_head_dim(8)
      .linear_conv_kernel_dim(3);
  KVCacheEstimateOptions options = make_estimate_options();
  options.n_local_linear_k_heads = 2;
  options.n_local_linear_v_heads = 2;
  options.num_speculative_tokens = 1;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.linear_conv_state_len(), 3);
  EXPECT_EQ(capacity.linear_ssm_checkpoint_stride(), 2);
  EXPECT_EQ(capacity.linear_slot_size(), 448);
  EXPECT_EQ(capacity.linear_cache_size_in_bytes(), 8960);
}

TEST(KVCacheEstimationTest, EstimatesDeepSeekV4Pools) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .window_size(257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 2818048;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;

  KVCacheCapacity capacity = estimate_kv_cache_capacity(model_args, options);

  EXPECT_EQ(capacity.swa_count(), 19);
#if defined(USE_MLU)
  EXPECT_EQ(capacity.c4_count(), 64);
  EXPECT_EQ(capacity.c128_count(), 2);
  EXPECT_EQ(capacity.n_blocks(), 256);
#else
  EXPECT_EQ(capacity.c4_count(), 96);
  EXPECT_EQ(capacity.c128_count(), 3);
  EXPECT_EQ(capacity.n_blocks(), 384);
#endif
}

TEST(KVCacheEstimationTest, EstimatesDeepSeekV4MtpPools) {
  std::vector<int32_t> target_ratios(43, 128);
  target_ratios[0] = 1;
  target_ratios[1] = 1;
  for (int64_t layer = 2; layer < 23; ++layer) {
    target_ratios[static_cast<size_t>(layer)] = 4;
  }

  ModelArgs target_args;
  target_args.model_type("deepseek_v4")
      .n_layers(43)
      .head_dim(512)
      .index_head_dim(128)
      .window_size(128)
      .max_seq_len(16384)
      .compress_ratios(target_ratios);
  ModelArgs draft_args;
  draft_args.model_type("deepseek_v4_mtp")
      .n_layers(1)
      .head_dim(512)
      .index_head_dim(128)
      .window_size(128)
      .max_seq_len(16384)
      .compress_ratios({1});

  KVCacheEstimateOptions target_options;
  target_options.dtype = torch::kBFloat16;
  target_options.kv_cache_dtype = "auto";
  target_options.cache_size_in_bytes = 27LL * 1024 * 1024 * 1024;
  target_options.block_size = 128;
  target_options.world_size = 8;
  target_options.max_seqs_per_batch = 1;
  target_options.max_tokens_per_batch = 10240;
  target_options.max_concurrent_requests = 1;
  target_options.num_speculative_tokens = 1;

  KVCacheEstimateOptions draft_options = target_options;
  draft_options.is_draft_engine = true;
  draft_options.draft_model_args = nullptr;
  draft_options.draft_options = nullptr;
  target_options.draft_model_args = &draft_args;
  target_options.draft_options = &draft_options;

  const KVCacheCapacity capacity =
      estimate_kv_cache_capacity(target_args, target_options);
  EXPECT_GT(capacity.swa_count(), 0);
  EXPECT_GT(capacity.c4_count(), 0);
  EXPECT_GT(capacity.c128_count(), 0);
  EXPECT_EQ(capacity.c4_count(), 32 * capacity.c128_count());
}

#if defined(XLLM_TORCH_MUSA)
TEST(KVCacheEstimationTest, AccountsForMateModel1PackedCaches) {
  ModelArgs model_args;
  model_args.model_type("deepseek_v4")
      .n_layers(3)
      .head_dim(16)
      .index_head_dim(8)
      .window_size(257)
      .compress_ratios({1, 4, 128});

  KVCacheEstimateOptions options;
  options.dtype = torch::kFloat32;
  options.kv_cache_dtype = "auto";
  options.cache_size_in_bytes = 64 * 1024 * 1024;
  options.block_size = 128;
  options.max_seqs_per_batch = 4;

  const char* previous = std::getenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA");
  const std::string previous_value = previous == nullptr ? "" : previous;
  unsetenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA");
  const KVCacheCapacity baseline =
      estimate_kv_cache_capacity(model_args, options);

  setenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA", "1", /*overwrite=*/1);
  const KVCacheCapacity with_mate =
      estimate_kv_cache_capacity(model_args, options);

  if (previous == nullptr) {
    unsetenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA");
  } else {
    setenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA",
           previous_value.c_str(),
           /*overwrite=*/1);
  }

  EXPECT_EQ(with_mate.swa_count(), baseline.swa_count());
  EXPECT_LT(with_mate.c4_count(), baseline.c4_count());
  EXPECT_LT(with_mate.c128_count(), baseline.c128_count());
  EXPECT_EQ(with_mate.c4_count(), 32 * with_mate.c128_count());
}
#endif

}  // namespace xllm
