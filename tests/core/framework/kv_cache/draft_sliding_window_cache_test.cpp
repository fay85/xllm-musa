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

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <vector>

#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_args.h"
#include "runtime/draft_model_spec_worker_impl.h"
#include "worker.pb.h"

namespace xllm {
namespace {

ModelArgs make_draft_args() {
  ModelArgs args;
  args.model_type("dflash")
      .n_layers(5)
      .n_heads(1)
      .n_kv_heads(1)
      .head_dim(16)
      .use_sliding_window(true)
      .sliding_window(16);
  return args;
}

KVCacheCapacity make_capacity(bool enable_group) {
  KVCacheCapacity capacity;
  capacity.n_blocks(128).block_size(8);
  if (enable_group) {
    capacity.swa_count(14);
  }
  return capacity;
}

TEST(DraftSlidingWindowCacheTest, UsesIndependentRowsAfterWorkerRpc) {
  ModelArgs target_args;
  target_args.model_type("glm5_next").n_heads(4).n_kv_heads(2).head_dim(32);
  const KVCacheCapacity planned = make_capacity(/*enable_group=*/true);
  proto::CacheBlockCounts serialized;
  cache_block_counts_to_proto(planned.block_counts(), &serialized);
  CacheBlockCounts counts;
  ASSERT_TRUE(cache_block_counts_from_proto(serialized, &counts));
  EXPECT_EQ(counts.at(BlockType::KV), 128);
  EXPECT_EQ(counts.at(BlockType::SWA), 14);
  counts.at(BlockType::SWA) = 12;
  KVCacheCapacity allocated = planned;
  ASSERT_TRUE(allocated.set_block_counts(counts));
  const KVCacheShape restored(allocated, target_args, /*world_size=*/1);
  EXPECT_FALSE(restored.has_grouped_cache_layout());
  EXPECT_EQ(restored.key_cache_shape().front(), 128);
  EXPECT_EQ(restored.value_cache_shape().front(), 128);
  const auto draft_shape =
      build_speculative_draft_kv_cache_shape(restored,
                                             make_draft_args(),
                                             /*block_size=*/8,
                                             /*draft_world_size=*/1,
                                             /*kv_cache_dtype=*/"auto");
  EXPECT_EQ(draft_shape.swa_count(), 12);
  EXPECT_EQ(draft_shape.key_cache_shape().front(), 12);
  EXPECT_EQ(draft_shape.value_cache_shape().front(), 12);
  const auto options = torch::TensorOptions().dtype(torch::kFloat16);
  const auto key = torch::empty(draft_shape.key_cache_shape(), options);
  const auto value = torch::empty(draft_shape.value_cache_shape(), options);
  EXPECT_EQ(key.nbytes() + value.nbytes(), 2 * 12 * 8 * 16 * 2);
  const auto draft_options = get_kv_cache_create_options(
      make_draft_args(), draft_shape, /*is_spec_draft=*/true);
  EXPECT_EQ(draft_options.kv_block_type(), BlockType::SWA);
  EXPECT_EQ(get_kv_cache_create_options(
                make_draft_args(), draft_shape, /*is_spec_draft=*/false)
                .kv_block_type(),
            BlockType::SWA);
  const KVCache cache(KVCacheTensors{key, value},
                      draft_options.kv_block_type());
  const auto tensors = cache.get_cache_tensors();
  ASSERT_EQ(tensors.size(), 2u);
  EXPECT_EQ(tensors[0].group_id, cache_group_id(BlockType::SWA));
  EXPECT_EQ(tensors[1].group_id, cache_group_id(BlockType::SWA));
  EXPECT_EQ(cache.get_block_type_tensors(BlockType::SWA).size(), 2u);
  EXPECT_TRUE(cache.get_block_type_tensors(BlockType::KV).empty());
  EXPECT_EQ(get_kv_cache_create_options(
                target_args, restored, /*is_spec_draft=*/false)
                .kv_block_type(),
            BlockType::KV);
  const KVCacheShape fallback(
      make_capacity(/*enable_group=*/false), target_args, /*world_size=*/1);
  const auto full_draft =
      build_speculative_draft_kv_cache_shape(fallback,
                                             make_draft_args(),
                                             /*block_size=*/8,
                                             /*draft_world_size=*/1,
                                             /*kv_cache_dtype=*/"auto");
  EXPECT_EQ(full_draft.key_cache_shape().front(), 128);
  EXPECT_EQ(full_draft.swa_count(), 0);
  EXPECT_EQ(get_kv_cache_create_options(
                make_draft_args(), full_draft, /*is_spec_draft=*/true)
                .kv_block_type(),
            BlockType::KV);
}

TEST(DraftSlidingWindowCacheTest, DraftBuilderLeavesDsv4GroupedShapeUnchanged) {
  for (const std::string model_type : {"deepseek_v4", "deepseek_v41"}) {
    KVCacheCapacity capacity;
    capacity.block_size(128).swa_count(10).n_blocks(8);
    ModelArgs args;
    args.model_type(model_type);
    const KVCacheShape original(capacity, args, /*world_size=*/1);
    const KVCacheShape draft_shape =
        build_speculative_draft_kv_cache_shape(original,
                                               make_draft_args(),
                                               /*block_size=*/128,
                                               /*draft_world_size=*/1,
                                               /*kv_cache_dtype=*/"auto");
    EXPECT_TRUE(draft_shape.has_grouped_cache_layout());
    EXPECT_EQ(draft_shape.key_cache_shape(), original.key_cache_shape());
    EXPECT_EQ(draft_shape.kpool_layout(), original.kpool_layout());
    EXPECT_EQ(draft_shape.swa_count(), 10);
  }
}

}  // namespace
}  // namespace xllm
