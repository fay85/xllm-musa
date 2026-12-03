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

#include "core/runtime/provider_contract.h"

#include <gtest/gtest.h>

#include <algorithm>

#include "core/common/types.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/block/block_manager_pool.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

class DescriptorEngine final : public Engine {
 public:
  explicit DescriptorEngine(const std::string& model_type,
                            int32_t compress_ratio = 1) {
    args_.model_type(model_type)
        .dtype("bfloat16")
        .n_layers(2)
        .n_heads(8)
        .n_kv_heads(8)
        .head_dim(64)
        .compress_ratios({compress_ratio, compress_ratio});
    tokenizer_args_.chat_template("{{ messages }}");
  }

  ForwardOutput step(std::vector<Batch>&) override { return {}; }
  void update_last_step_result(std::vector<Batch>&) override {}
  std::vector<int64_t> get_active_activation_memory() const override {
    return {};
  }
};

TEST(ProviderContractTest, RegistersActualCacheGroupsForFlatAndGroupedPools) {
  auto& model = ModelConfig::get_instance();
  auto& parallel = ParallelConfig::get_instance();
  auto& disagg = DisaggPDConfig::get_instance();
  const ModelConfig saved_model = model;
  const ParallelConfig saved_parallel = parallel;
  const DisaggPDConfig saved_disagg = disagg;
  const ScopeGuard restore_config([&] {
    model = saved_model;
    parallel = saved_parallel;
    disagg = saved_disagg;
  });
  model.backend("llm").model_id("test-model");
  parallel.tp_size(1).dp_size(1).cp_size(1).ep_size(1).kv_split_size(1);
  disagg.enable_disagg_pd(true).kv_cache_transfer_mode("PUSH");

  InstanceInfo instance;
  instance.name = "127.0.0.1:7442";
  instance.incarnation_id = "test-incarnation";
  instance.type = "PREFILL";
  instance.cluster_ids = {1};

  const std::vector<std::string> model_types = {
      "", "deepseek_v4", "deepseek_v41"};
  const std::vector<std::vector<std::string>> expected = {
      {"group:0"}, {"group:0", "group:1"}, {"group:0", "group:1"}};
  for (size_t index = 0; index < model_types.size(); ++index) {
    SCOPED_TRACE(index);
    const DescriptorEngine engine(model_types[index]);
    BlockManagerPool::Options options;
    options.num_blocks(4)
        .swa_block_size(128)
        .enable_prefix_cache(false)
        .sliding_window_size(128)
        .swa_blocks_per_seq(2)
        .swa_num_blocks(8)
        .block_size(128)
        .max_seqs_per_batch(1)
        .max_tokens_per_batch(128);
    if (!model_types[index].empty()) {
      options.manager_types({1, 0});
    }
    const BlockManagerPool pool(options);
    std::string error;
    const auto config = collect_native_provider_descriptor_config(
        instance, engine, pool, &error);
    EXPECT_TRUE(config.has_value()) << error;
    if (!config.has_value()) {
      continue;
    }
    EXPECT_EQ(config->cache_groups, expected[index]);
    const auto descriptor = build_native_provider_descriptor(*config, &error);
    ASSERT_TRUE(descriptor.has_value()) << error;
    EXPECT_EQ(descriptor->contract_version(), 1u);
    EXPECT_EQ(descriptor->identity().protocol_version(), 1u);
    EXPECT_FALSE(config->kv_layout_contract.empty());
    EXPECT_TRUE(config->kv_transfer_layout_contract.empty());
    EXPECT_EQ(descriptor->kv().kv_layout_digest().size(), 64u);
    EXPECT_TRUE(descriptor->kv().transfer_compatibility_digest().empty());

    const DescriptorEngine different_layout(model_types[index],
                                            /*compress_ratio=*/2);
    const auto different_config = collect_native_provider_descriptor_config(
        instance, different_layout, pool, &error);
    ASSERT_TRUE(different_config.has_value()) << error;
    EXPECT_EQ(different_config->cache_groups, config->cache_groups);
    EXPECT_NE(different_config->kv_layout_contract, config->kv_layout_contract);
    EXPECT_TRUE(different_config->kv_transfer_layout_contract.empty());
    const auto different_descriptor =
        build_native_provider_descriptor(*different_config, &error);
    ASSERT_TRUE(different_descriptor.has_value()) << error;
    EXPECT_NE(different_descriptor->kv().kv_layout_digest(),
              descriptor->kv().kv_layout_digest());
    EXPECT_TRUE(
        different_descriptor->kv().transfer_compatibility_digest().empty());
  }
}

TEST(ProviderContractTest, RegistersPullDisaggPdAndMusaCpLastRank) {
  auto& model = ModelConfig::get_instance();
  auto& parallel = ParallelConfig::get_instance();
  auto& disagg = DisaggPDConfig::get_instance();
  const ModelConfig saved_model = model;
  const ParallelConfig saved_parallel = parallel;
  const DisaggPDConfig saved_disagg = disagg;
  const ScopeGuard restore_config([&] {
    model = saved_model;
    parallel = saved_parallel;
    disagg = saved_disagg;
  });
  model.backend("vlm").model_id("test-vlm-model");
  parallel.tp_size(8).dp_size(1).cp_size(1).ep_size(1).kv_split_size(1);
  disagg.enable_disagg_pd(true).kv_cache_transfer_mode("PULL");

  const DescriptorEngine engine("deepseek_v41");
  BlockManagerPool::Options options;
  options.num_blocks(4)
      .swa_block_size(128)
      .enable_prefix_cache(false)
      .sliding_window_size(128)
      .swa_blocks_per_seq(2)
      .swa_num_blocks(8)
      .block_size(128)
      .max_seqs_per_batch(1)
      .max_tokens_per_batch(128)
      .manager_types({1, 0});
  const BlockManagerPool pool(options);

  for (const std::string& role : {"PREFILL", "DECODE"}) {
    InstanceInfo instance;
    instance.name = role == "PREFILL" ? "127.0.0.1:25881" : "127.0.0.1:25882";
    instance.incarnation_id = "test-incarnation-" + role;
    instance.type = role;
    instance.dp_size = 1;
    instance.cluster_ids = {1, 2, 3, 4, 5, 6, 7, 8};

    std::string error;
    const auto config = collect_native_provider_descriptor_config(
        instance, engine, pool, &error);
    ASSERT_TRUE(config.has_value()) << role << ": " << error;
    EXPECT_EQ(config->connector, "pull");
    EXPECT_EQ(config->tp, 8u);
    EXPECT_EQ(config->dp, 1u);
    EXPECT_EQ(config->cp, 1u);

    const auto descriptor = build_native_provider_descriptor(*config, &error);
    ASSERT_TRUE(descriptor.has_value()) << role << ": " << error;
    EXPECT_EQ(descriptor->kv().connector(), "pull");
    EXPECT_EQ(descriptor->endpoint().data_transport(), "pull");
    ASSERT_FALSE(descriptor->serving().execution_modes().empty());
    EXPECT_EQ(descriptor->serving().execution_modes(0).transfer_mode(),
              proto::TRANSFER_MODE_LAYERWISE_PUSH);
    const auto& features = descriptor->serving().api_features();
    const bool has_preprocess =
        std::find(features.begin(), features.end(), "multimodal_preprocess") !=
        features.end();
    EXPECT_EQ(has_preprocess, role == "PREFILL");
  }

  // MUSA CP last-rank publishing: cp=4, kv_split_size=1, tp=2 -> 2 published
  // endpoints (one per TP rank on the last CP rank).
  parallel.tp_size(2).dp_size(1).cp_size(4).ep_size(1).kv_split_size(1);
  InstanceInfo cp_instance;
  cp_instance.name = "127.0.0.1:25883";
  cp_instance.incarnation_id = "test-cp";
  cp_instance.type = "PREFILL";
  cp_instance.dp_size = 1;
  cp_instance.cluster_ids = {1, 2};

  std::string error;
  const auto cp_config = collect_native_provider_descriptor_config(
      cp_instance, engine, pool, &error);
  ASSERT_TRUE(cp_config.has_value()) << error;
  EXPECT_EQ(cp_config->tp, 2u);
  EXPECT_EQ(cp_config->dp, 1u);
  EXPECT_EQ(cp_config->cp, 1u);
}

}  // namespace
}  // namespace xllm
