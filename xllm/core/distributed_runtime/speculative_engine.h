/* Copyright 2025-2026 The xLLM Authors.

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

#pragma once

#include "common/macros.h"
#include "engine.h"
#include "framework/batch/batch.h"
#include "framework/block/block_manager_pool.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/model/model_args.h"
#include "framework/tokenizer/tokenizer.h"
#include "framework/tokenizer/tokenizer_args.h"
#include "llm_engine.h"
#include "vlm_engine.h"

namespace xllm {

template <typename TargetEngine>
class SpeculativeEngineBase final : public Engine {
 public:
  // create an engine with the given devices
  explicit SpeculativeEngineBase(const runtime::Options& options);

  ~SpeculativeEngineBase() override;

  bool init(MasterStatus master_status) override;

  // step the engine forward
  ForwardOutput step(std::vector<Batch>& batch) override;

  bool take_mtp_prefill_draft_pending() override {
    return engine_->take_mtp_prefill_draft_pending();
  }

  void finish_mtp_prefill_draft() override {
    engine_->finish_mtp_prefill_draft();
  }

  bool supports_async_dp_step() const override {
    return engine_->supports_async_dp_step();
  }
  void step_dp_group(uint32_t dp_rank, Batch& batch) override {
    engine_->step_dp_group(dp_rank, batch);
  }

  const StoreProbeKeyGroups& store_key_prefixes() const override {
    return engine_->store_key_prefixes();
  }

  const Tokenizer* tokenizer() const override { return engine_->tokenizer(); }

  BlockManagerPool* block_manager_pool() const override {
    return engine_->block_manager_pool();
  }

  HierarchyBlockManagerPool* hierarchy_block_manager_pool() const override {
    return engine_->hierarchy_block_manager_pool();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  runtime::DecodeGraphWarmupConfig decode_graph_warmup_config() const override;

  bool start_profile() override { return engine_->start_profile(); }

  bool stop_profile() override { return engine_->stop_profile(); }

  const TokenizerArgs& tokenizer_args() const override {
    return engine_->tokenizer_args();
  }

  void update_last_step_result(std::vector<Batch>& batch) override;

  // return the active activation memory
  std::vector<int64_t> get_active_activation_memory() const override;

  // EPD receive runs on the target engine; drafts never read embeddings.
  bool can_receive_embeddings() const override;
  void start_embedding_receive(Request& consumer) override;
  bool cancel_embedding_receive(std::string uid) override;
  bool report_embedding_delivery(
      std::vector<EmbeddingItemDelivery> items) override;
  void set_embedding_report_endpoint(std::string endpoint) override;
  void shutdown_embedding_resources() override;

  // P/D
  bool pull_kv_blocks(const int32_t src_dp_size,
                      const int32_t src_dp_rank,
                      const std::vector<uint64_t>& src_cluster_ids,
                      const std::vector<std::string>& src_addrs,
                      const int32_t dst_dp_rank,
                      const std::vector<KVTransferMapping>& mappings,
                      const std::string& rpc_attempt_id = {}) override;

  HostTransferDispatch transfer_kv_blocks(
      const uint32_t dp_rank,
      const std::vector<BlockTransferInfo>& blocks) override;

  void transfer_kv_blocks(
      const uint32_t dp_rank,
      const uint64_t batch_id,
      const std::vector<BlockTransferInfo>& blocks) override;

  void prefetch_from_storage(
      const uint32_t dp_rank,
      std::shared_ptr<const StoragePrefetchRequest> request,
      PrefetchResult::StopPredicate stop_requested,
      PrefetchResult::DoneCallback done) override;

  folly::SemiFuture<std::vector<uint8_t>> probe_from_storage(
      const uint32_t dp_rank,
      const std::vector<BlockTransferInfo>& blocks) override;

  void get_cache_info(std::vector<uint64_t>& cluster_ids,
                      std::vector<std::string>& addrs,
                      std::vector<uint16_t>& ports) override;

  bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                    const std::vector<std::string>& addrs,
                    const std::vector<uint16_t>& ports,
                    const int32_t src_dp_size,
                    const int32_t src_kv_split_size = 1) override;

  bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                      const std::vector<std::string>& addrs,
                      const std::vector<uint16_t>& ports,
                      const int32_t src_dp_size,
                      const int32_t src_kv_split_size = 1) override;

 private:
  bool init_model(MasterStatus master_status);

  bool allocate_kv_cache();

  // dtype

  // options
  const runtime::Options options_;

  // engine
  std::unique_ptr<TargetEngine> engine_;

  // draft engine
  std::unique_ptr<LLMEngine> draft_engine_;

  ModelArgs model_args_;

  std::shared_ptr<DistManager> dist_manager_ = nullptr;
};

}  // namespace xllm
