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
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/util/scope_guard.h"
#include "runtime/params_utils.h"
#include "worker.pb.h"

namespace xllm {
namespace {

bool store_probe_manifest_empty(const StoreProbeManifest& manifest) {
  return !store_probe_manifest_has_report(manifest) &&
         manifest.physical_block_size == 0 &&
         manifest.linear_checkpoint_alignment == 0 &&
         manifest.swa_block_size == 0 && manifest.swa_window_blocks == 0;
}

class DescriptorEngine final : public Engine {
 public:
  explicit DescriptorEngine(const std::string& model_type,
                            int32_t compress_ratio = 1,
                            size_t device_count = 0)
      : activation_memory_(device_count, 0) {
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
    return activation_memory_;
  }
  size_t device_count() const override { return activation_memory_.size(); }

 private:
  std::vector<int64_t> activation_memory_;
};

class ScopedProviderContractConfig final {
 public:
  ScopedProviderContractConfig()
      : saved_model_(ModelConfig::get_instance()),
        saved_parallel_(ParallelConfig::get_instance()),
        saved_disagg_(DisaggPDConfig::get_instance()) {
    auto& model = ModelConfig::get_instance();
    auto& parallel = ParallelConfig::get_instance();
    DisaggPDConfig::get_instance().enable_disagg_pd(false);
    model.backend("llm").model_id("test-model");
    parallel.tp_size(1).dp_size(1).cp_size(1).ep_size(1).kv_split_size(1);
  }

  ScopedProviderContractConfig(const ScopedProviderContractConfig&) = delete;
  ScopedProviderContractConfig& operator=(const ScopedProviderContractConfig&) =
      delete;

  ~ScopedProviderContractConfig() {
    ModelConfig::get_instance() = saved_model_;
    ParallelConfig::get_instance() = saved_parallel_;
    DisaggPDConfig::get_instance() = saved_disagg_;
  }

 private:
  ModelConfig saved_model_;
  ParallelConfig saved_parallel_;
  DisaggPDConfig saved_disagg_;
};

InstanceInfo make_default_instance(const std::string& type) {
  InstanceInfo instance;
  instance.name = "127.0.0.1:7442";
  instance.incarnation_id = "test-incarnation";
  instance.type = type;
  return instance;
}

TEST(ProviderContractTest, ConvertsStoreProbeKeysAcrossWorkerBoundary) {
  StoreProbeKeyGroups flat;
  flat.kv.emplace_back("flat-kv");
  proto::AllocateKVCacheResponse response;
  store_probe_keys_to_worker_response(flat, &response);
  EXPECT_FALSE(response.has_grouped_store_keys());
  EXPECT_EQ(response.store_key_prefixes(0), "flat-kv");
  EXPECT_EQ(store_probe_keys_from_worker_response(response).kv, flat.kv);

  StoreProbeKeyGroups grouped;
  grouped.kv.emplace_back("grouped-kv");
  grouped.linear.emplace_back("linear");
  response.Clear();
  store_probe_keys_to_worker_response(grouped, &response);
  EXPECT_TRUE(response.store_key_prefixes().empty());
  ASSERT_TRUE(response.has_grouped_store_keys());
  EXPECT_EQ(response.grouped_store_keys().linear(0), "linear");
  const StoreProbeKeyGroups grouped_roundtrip =
      store_probe_keys_from_worker_response(response);
  EXPECT_EQ(grouped_roundtrip.kv, grouped.kv);
  EXPECT_EQ(grouped_roundtrip.linear, grouped.linear);

  // A mixed legacy/grouped worker response is ambiguous and disables the hint.
  response.add_store_key_prefixes("ambiguous");
  EXPECT_TRUE(store_probe_key_groups_empty(
      store_probe_keys_from_worker_response(response)));
}

TEST(ProviderContractTest, RegistersActualCacheGroupsForFlatAndGroupedPools) {
  const ScopedProviderContractConfig config;
  auto& disagg = DisaggPDConfig::get_instance();
  disagg.enable_disagg_pd(true).kv_cache_transfer_mode("PUSH");

  InstanceInfo instance = make_default_instance("PREFILL");
  instance.cluster_ids = {1};

  const std::vector<std::string> model_types = {
      "", "deepseek_v4", "deepseek_v41"};
  const std::vector<std::vector<std::string>> expected = {
      {"group:0"}, {"group:0", "group:1"}, {"group:0", "group:1"}};
  for (size_t index = 0; index < model_types.size(); ++index) {
    SCOPED_TRACE(index);
    const DescriptorEngine engine(model_types[index]);
    BlockManagerPool::Options options;
    options.num_blocks(4).enable_prefix_cache(false).kv_block_size(128);
    if (!model_types[index].empty()) {
      options.kv_block_size(128);
      options.block_pools()[BlockType::KV] = 4;
      options.swa_block_size(128).sliding_window_size(128).swa_blocks_per_seq(
          2);
      options.block_pools()[BlockType::SWA] = 8;
    }
    const BlockManagerPool pool(options);
    std::string error;
    const auto config = collect_native_provider_descriptor_config(
        instance, engine, pool, &error);
    EXPECT_TRUE(config.has_value()) << error;
    if (!config.has_value()) {
      continue;
    }
    EXPECT_TRUE(store_probe_manifest_empty(
        pool.store_probe_manifest({})));  // Non-hierarchical pool.
    EXPECT_EQ(config->cache_groups, expected[index]);
    const auto descriptor = build_native_provider_descriptor(*config, &error);
    ASSERT_TRUE(descriptor.has_value()) << error;
    EXPECT_FALSE(descriptor->kv().has_store_probe());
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

TEST(ProviderContractTest, PublishesOnlyStoreKeyGeometryOutsideTheProfile) {
  const ScopedProviderContractConfig settings;
  auto instance = make_default_instance("DEFAULT");
  instance.dp_size = 1;
  const DescriptorEngine engine("");
  BlockManagerPool::Options options;
  options.num_blocks(4).kv_block_size(128);
  const BlockManagerPool pool(options);
  std::string error;
  auto config =
      collect_native_provider_descriptor_config(instance, engine, pool, &error);
  ASSERT_TRUE(config) << error;
  const auto baseline = build_native_provider_descriptor(*config, &error);
  ASSERT_TRUE(baseline) << error;
  const std::string prefix("kv\0", 3);
  config->store_probe.required_key_prefixes.emplace_back(prefix);
  // A hybrid-only report survives registration without making a legacy reader
  // believe that KV alone is sufficient, or changing the execution profile.
  auto hybrid = *config;
  hybrid.store_probe.required_key_prefixes.clear();
  hybrid.store_probe.physical_block_size = 128;
  hybrid.store_probe.linear_checkpoint_alignment = 256;
  hybrid.store_probe.grouped_keys.kv.emplace_back(prefix);
  hybrid.store_probe.grouped_keys.linear.emplace_back("state");
  const auto grouped = build_native_provider_descriptor(hybrid, &error);
  ASSERT_TRUE(grouped) << error;
  EXPECT_EQ(grouped->kv().store_probe().physical_block_size(), 128U);
  EXPECT_EQ(grouped->kv().store_probe().linear_checkpoint_alignment(), 256U);
  ASSERT_EQ(grouped->kv().store_probe().grouped_keys().kv_size(), 1);
  EXPECT_EQ(grouped->kv().store_probe().grouped_keys().kv(0), prefix);
  ASSERT_EQ(grouped->kv().store_probe().grouped_keys().linear_size(), 1);
  EXPECT_EQ(grouped->kv().store_probe().grouped_keys().linear(0), "state");
  EXPECT_EQ(grouped->profile_digest(), baseline->profile_digest());
  // The Store grid is reported as observed (including non-divisors); it does
  // not replace the HBM grid or affect the execution profile.
  for (uint32_t width : {128u, 64u, 96u}) {
    SCOPED_TRACE(width);
    config->store_probe.physical_block_size = width;
    const auto actual = build_native_provider_descriptor(*config, &error);
    ASSERT_TRUE(actual) << error;
    EXPECT_EQ(actual->kv().block_size(), 128u);
    EXPECT_EQ(actual->kv().store_probe().physical_block_size(), width);
    EXPECT_EQ(actual->profile_digest(), baseline->profile_digest());
  }
}

TEST(ProviderContractTest, PublishesHashVersionFromActualBlockLookahead) {
  const ScopedProviderContractConfig config;
  InstanceInfo instance = make_default_instance("DEFAULT");
  instance.dp_size = 1;

  const DescriptorEngine engine(/*model_type=*/"");
  for (const size_t num_lookahead_tokens : {size_t{0}, size_t{1}}) {
    SCOPED_TRACE(num_lookahead_tokens);
    BlockManagerPool::Options options;
    options.num_blocks(4).kv_block_size(128).num_lookahead_tokens(
        num_lookahead_tokens);
    const BlockManagerPool pool(options);
    std::string error;
    const auto config = collect_native_provider_descriptor_config(
        instance, engine, pool, &error);
    ASSERT_TRUE(config.has_value()) << error;
    EXPECT_EQ(config->hash_version, num_lookahead_tokens == 0 ? 1u : 2u);

    const auto descriptor = build_native_provider_descriptor(*config, &error);
    ASSERT_TRUE(descriptor.has_value()) << error;
    EXPECT_EQ(descriptor->kv().hash_version(), config->hash_version);
    EXPECT_EQ(descriptor->kv().hash_seed(), config->hash_seed);
  }
}

TEST(ProviderContractTest, RejectsUnpublishedBlockHashLookahead) {
  const ScopedProviderContractConfig config;
  InstanceInfo instance = make_default_instance("DEFAULT");
  instance.dp_size = 1;

  BlockManagerPool::Options options;
  options.num_blocks(4).kv_block_size(128).num_lookahead_tokens(2);
  const BlockManagerPool pool(options);
  const DescriptorEngine engine(/*model_type=*/"");
  std::string error;
  EXPECT_FALSE(
      collect_native_provider_descriptor_config(instance, engine, pool, &error)
          .has_value());
  EXPECT_NE(error.find("lookahead 2"), std::string::npos) << error;
}

TEST(ProviderContractTest, TaskOnlyDescriptorPublishesStaticNonKvState) {
  ProviderDescriptorConfig config{
      .task_only = true,
      .engine_uid = "127.0.0.1:8010",
      .instance_pool_id = "image-pool",
      .api_address = "127.0.0.1:8010",
      .role = proto::ENGINE_ROLE_AGGREGATED,
      .runtime_version = "test-runtime",
      .hardware_runtime_version = "test-hardware",
      .model_revision = "dit-model",
      .tokenizer_revision = "dit-model",
      .chat_template_contract = "dit-renderer",
      .renderer_contract = "dit-renderer",
      .quantization = "model-dtype=bfloat16",
      .soc = "test-soc",
      .device_count = 4,
      .tp = 1,
      .dp = 1,
      .pp = 1,
      .ep = 1,
      .cp = 1,
      .kv_layout_contract = "task-no-kv-v1",
      .kv_cache_dtype = "none",
      .block_size = 1,
      .hash_version = 0,
      .hash_seed = 0,
      .cache_isolation_domain = "",
      .cache_groups = {},
      .head_shard_mapping_contract = "task-no-kv-v1",
      .connector = "none",
      .connector_version = "builtin-test-runtime",
      .scheduler_class = "dit_one_shot",
      .max_num_seqs = 1,
      .max_num_batched_tokens = 1,
      .scheduler_policy_contract = "dit-one-shot-v1",
      .api_features = {"image_generation"},
  };
  std::string error;
  const auto descriptor = build_native_provider_descriptor(config, &error);
  ASSERT_TRUE(descriptor.has_value()) << error;
  EXPECT_TRUE(descriptor->task_only());
  EXPECT_EQ(descriptor->endpoint().data_transport(), "brpc");
  EXPECT_TRUE(descriptor->has_kv());
  EXPECT_EQ(descriptor->kv().cache_dtype(), "none");
  EXPECT_EQ(descriptor->kv().transfer_modes_size(), 1);
  EXPECT_EQ(descriptor->kv().transfer_modes(0), proto::TRANSFER_MODE_NONE);
  EXPECT_EQ(descriptor->capabilities_size(), 1);

  EngineStateSnapshot snapshot;
  EngineStateBuilder builder(*descriptor);
  const auto state = builder.build(snapshot, &error);
  ASSERT_TRUE(state.has_value()) << error;
  EXPECT_EQ(state->per_dp_size(), 0);
}

TEST(ProviderContractTest, AggregatedReceiverPublishesEmbeddingReceive) {
  auto& model = ModelConfig::get_instance();
  auto& parallel = ParallelConfig::get_instance();
  auto& disagg = DisaggPDConfig::get_instance();
  auto& multimodal = MultimodalConfig::get_instance();
  const ModelConfig saved_model = model;
  const ParallelConfig saved_parallel = parallel;
  const DisaggPDConfig saved_disagg = disagg;
  const MultimodalConfig saved_multimodal = multimodal;
  const ScopeGuard restore_config([&] {
    model = saved_model;
    parallel = saved_parallel;
    disagg = saved_disagg;
    multimodal = saved_multimodal;
  });
  model.backend("vlm").model_id("test-model");
  parallel.tp_size(1).dp_size(1).cp_size(1).ep_size(1).kv_split_size(1);
  disagg.enable_disagg_pd(false);

  const DescriptorEngine engine(/*model_type=*/"");
  InstanceInfo instance;
  instance.name = "127.0.0.1:7442";
  instance.incarnation_id = "test-incarnation";
  instance.type = "DEFAULT";
  BlockManagerPool::Options options;
  options.num_blocks(128).kv_block_size(128).enable_prefix_cache(false);
  const BlockManagerPool pool(options);
  const auto publishes_receive = [&](int64_t pool_size) {
    multimodal.embedding_receive_pool_size(pool_size);
    std::string error;
    const auto config = collect_native_provider_descriptor_config(
        instance, engine, pool, &error);
    EXPECT_TRUE(config.has_value()) << error;
    if (!config.has_value()) {
      return false;
    }
    EXPECT_NE(std::find(config->api_features.begin(),
                        config->api_features.end(),
                        kMultimodalPreprocessApiFeature),
              config->api_features.end());
    return std::find(config->api_features.begin(),
                     config->api_features.end(),
                     kEmbeddingReceiveApiFeature) != config->api_features.end();
  };
  EXPECT_FALSE(publishes_receive(/*pool_size=*/0));
  EXPECT_TRUE(publishes_receive(/*pool_size=*/64));
}

TEST(ProviderContractTest, VlmDecodeAdvertisesPreprocess) {
  const ScopedProviderContractConfig scoped_config;
  ModelConfig::get_instance().backend("vlm");
  DisaggPDConfig::get_instance().enable_disagg_pd(true).kv_cache_transfer_mode(
      "PUSH");
  InstanceInfo instance = make_default_instance("DECODE");
  instance.cluster_ids = {1};
  const DescriptorEngine engine(/*model_type=*/"");
  BlockManagerPool::Options options;
  options.num_blocks(4).kv_block_size(128).enable_prefix_cache(false);
  const BlockManagerPool pool(options);
  std::string error;
  const auto config =
      collect_native_provider_descriptor_config(instance, engine, pool, &error);
  ASSERT_TRUE(config.has_value()) << error;
  EXPECT_EQ(config->role, proto::ENGINE_ROLE_DECODE);
  EXPECT_NE(std::find(config->api_features.begin(),
                      config->api_features.end(),
                      kMultimodalPreprocessApiFeature),
            config->api_features.end());
}

TEST(ProviderContractTest, EncoderRegistersByRoleWithoutKvCache) {
  const ScopedProviderContractConfig scoped_config;
  ModelConfig::get_instance().backend("vlm").task("generate");
  ParallelConfig::get_instance().tp_size(2);

  const DescriptorEngine engine(
      /*model_type=*/"", /*compress_ratio=*/1, /*device_count=*/2);
  const InstanceInfo instance = make_default_instance("ENCODER");

  std::string error;
  const auto config =
      collect_encoder_provider_descriptor_config(instance, engine, &error);
  ASSERT_TRUE(config.has_value()) << error;
  const auto descriptor = build_native_provider_descriptor(*config, &error);
  ASSERT_TRUE(descriptor.has_value()) << error;
  EXPECT_EQ(descriptor->serving().role(), proto::ENGINE_ROLE_ENCODER);
  EXPECT_EQ(descriptor->topology().device_count(), 2u);
  EXPECT_EQ(descriptor->topology().tp(), 2u);
}

TEST(ProviderContractTest, PublishesLocalPrefixRoutingMetadata) {
  const ScopedProviderContractConfig scoped_config;
  DisaggPDConfig::get_instance().enable_disagg_pd(true).kv_cache_transfer_mode(
      "PUSH");
  const DescriptorEngine engine("");
  InstanceInfo prefill = make_default_instance("PREFILL");
  prefill.dp_size = 1;
  prefill.cluster_ids = {1};
  InstanceInfo decode = make_default_instance("DECODE");
  decode.dp_size = 1;
  decode.cluster_ids = {1};
  auto build = [&](const InstanceInfo& inst,
                   const BlockManagerPool::Options& opts) {
    const BlockManagerPool pool(opts);
    std::string err;
    const auto cfg =
        collect_native_provider_descriptor_config(inst, engine, pool, &err);
    EXPECT_TRUE(cfg.has_value()) << err;
    if (!cfg.has_value()) {
      return proto::ProviderDescriptor{};
    }
    auto desc = build_native_provider_descriptor(*cfg, &err);
    EXPECT_TRUE(desc.has_value()) << err;
    return desc.value_or(proto::ProviderDescriptor{});
  };
  auto lin_opts = [](int32_t split, int32_t stride, bool dec = false) {
    BlockManagerPool::Options opts;
    opts.num_blocks(16)
        .kv_block_size(128)
        .kv_split_size(split)
        .linear_checkpoint_stride(stride)
        .instance_is_decode(dec)
        .block_pools({{BlockType::KV, 16}, {BlockType::LINEAR, 8}});
    return opts;
  };

  auto d1 = build(prefill, lin_opts(1, 256));
  EXPECT_EQ(d1.kv().block_size(), 128u);
  EXPECT_EQ(d1.kv().prefix_hash_block_size(), 128u);
  EXPECT_EQ(d1.kv().linear_checkpoint_stride(), 256u);
  EXPECT_FALSE(d1.kv().has_swa_prefix());

  ParallelConfig::get_instance().cp_size(4).kv_split_size(4);
  prefill.cluster_ids = {1, 2, 3, 4};
  auto d2 = build(prefill, lin_opts(4, 128));
  prefill.cluster_ids = {1};
  ParallelConfig::get_instance().cp_size(1).kv_split_size(1);
  EXPECT_EQ(d2.kv().block_size(), 128u);
  EXPECT_EQ(d2.kv().prefix_hash_block_size(), 32u);
  EXPECT_EQ(d2.kv().linear_checkpoint_stride(), 128u);

  for (bool replay : {false, true}) {
    BlockManagerPool::Options swa_o;
    swa_o.num_blocks(16)
        .kv_block_size(128)
        .swa_block_size(64)
        .sliding_window_size(128)
        .swa_blocks_per_seq(2)
        .enable_swa_prefix_replay(replay)
        .block_pools({{BlockType::KV, 16}, {BlockType::SWA, 16}});
    auto ds = build(prefill, swa_o);
    ASSERT_TRUE(ds.kv().has_swa_prefix());
    EXPECT_EQ(ds.kv().swa_prefix().block_size(), 64u);
    EXPECT_EQ(ds.kv().swa_prefix().window_blocks(), 2u);
    EXPECT_EQ(ds.kv().swa_prefix().restore_alignment(), 128u);
    EXPECT_EQ(ds.kv().swa_prefix().replay_tokens(), replay ? 128u : 0u);
  }

  auto dd = build(decode, lin_opts(1, 128, true));
  EXPECT_EQ(dd.kv().prefix_hash_block_size(), 128u);
  EXPECT_EQ(dd.kv().linear_checkpoint_stride(), 0u);
  EXPECT_FALSE(dd.kv().has_swa_prefix());
}

}  // namespace
}  // namespace xllm
