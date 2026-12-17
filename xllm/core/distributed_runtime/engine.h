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
#include <folly/futures/Future.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/store_probe_types.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "framework/batch/batch.h"
#include "framework/block/block_manager_pool.h"
#include "framework/block/hierarchy_block_manager_pool.h"
#include "framework/config/kv_cache_config.h"
#include "framework/kv_cache_transfer/prefetch_result.h"
#include "framework/model/model_args.h"
#include "framework/tokenizer/tokenizer.h"
#include "framework/tokenizer/tokenizer_args.h"
#include "runtime/decode_graph_bucket.h"
#include "runtime/options.h"
#include "util/threadpool.h"

namespace xllm {

class Request;
class WorkerClient;

struct HostTransferDispatch {
  size_t target_count = 0;
  std::vector<folly::SemiFuture<uint32_t>> replies;
  // Optional per-worker expected completion counts for stripe-routed transfers.
  std::vector<size_t> expected_counts{};
};

class Engine {
 public:
  virtual ~Engine() = default;

  virtual bool init() { return true; };

  virtual bool init(MasterStatus master_status) { return true; };

  // execute model with batch input
  virtual ForwardOutput step(std::vector<Batch>& batch) = 0;

  // True when step() published an MTP target token and still owes the
  // draft prefill. The scheduler sends that token before calling
  // finish_mtp_prefill_draft().
  virtual bool take_mtp_prefill_draft_pending() { return false; }

  virtual void finish_mtp_prefill_draft() {}

  virtual bool supports_async_dp_step() const { return false; }
  // Executes one DP rank's batch in place; results reach the scheduler
  // through the Batch itself, so nothing is returned.
  virtual void step_dp_group(uint32_t /*dp_rank*/, Batch& /*batch*/) {
    NOT_IMPLEMENTED();
  }

  virtual void update_last_step_result(std::vector<Batch>& batch) = 0;

  // return the tokenizer
  virtual const Tokenizer* tokenizer() const { return tokenizer_.get(); }

  // return the block manager
  virtual BlockManagerPool* block_manager_pool() const {
    auto p = reinterpret_cast<BlockManagerPool*>(kv_cache_manager_.get());
    if (!p) {
      LOG(FATAL) << "kv_cache_manager_ is not BlockManagerPool type!";
    }
    return p;
  }

  virtual HierarchyBlockManagerPool* hierarchy_block_manager_pool() const {
    return dynamic_cast<HierarchyBlockManagerPool*>(kv_cache_manager_.get());
  }

  // return the model args
  virtual const ModelArgs& model_args() const { return args_; }

  virtual runtime::DecodeGraphWarmupConfig decode_graph_warmup_config() const {
    return {};
  }

  // return the tokenizer args
  virtual const TokenizerArgs& tokenizer_args() const {
    return tokenizer_args_;
  }

  // Metadata observed by the Store owner mapped to DP 0; empty if unavailable.
  virtual const StoreProbeKeyGroups& store_key_prefixes() const {
    return store_key_prefixes_;
  }

  // return the active activation memory
  virtual std::vector<int64_t> get_active_activation_memory() const = 0;

  // Only the ENCODER descriptor collector needs this; default fails closed.
  virtual size_t device_count() const { return 0; }

  // Whether this engine is configured to receive embeddings from remote
  // encoders. Admission checks this before accepting a request that carries
  // embedding sources, so it must agree with the receiver the implementation
  // actually creates. The base engine has no receiver.
  virtual bool can_receive_embeddings() const { return false; }

  // The scheduler pins the request sequences to the receive DP rank first.
  // Attaches a state that reports readiness or failure. The spans that bound
  // prefill per token travel in the request state, so every engine reads the
  // same granularity the scheduler chose.
  virtual void start_embedding_receive(Request& /*consumer*/) {
    NOT_IMPLEMENTED();
  }

  virtual bool cancel_embedding_receive(std::string /*uid*/) { return false; }

  virtual bool report_embedding_delivery(
      std::vector<EmbeddingItemDelivery> /*items*/) {
    return false;
  }

  virtual void accept_embedding_delivery_async(
      EmbeddingDeliveryPlan /*plan*/,
      std::function<void(EmbeddingDeliveryAcceptance)> /*done*/) {
    NOT_IMPLEMENTED();
  }

  virtual void accept_embedding_deliveries_async(
      std::vector<EmbeddingDeliveryPlan> /*plans*/,
      std::function<void(std::vector<EmbeddingDeliveryAcceptance>)> /*done*/) {
    NOT_IMPLEMENTED();
  }

  // Encoders send Reports to this disaggregated PD control address.
  virtual void set_embedding_report_endpoint(std::string /*endpoint*/) {
    NOT_IMPLEMENTED();
  }

  virtual void shutdown_embedding_resources() { NOT_IMPLEMENTED(); }

  // P/D
  virtual bool pull_kv_blocks(const int32_t src_dp_size,
                              const int32_t src_dp_rank,
                              const std::vector<uint64_t>& src_cluster_ids,
                              const std::vector<std::string>& src_addrs,
                              const int32_t dst_dp_rank,
                              const std::vector<KVTransferMapping>& mappings,
                              const std::string& rpc_attempt_id = {}) {
    NOT_IMPLEMENTED();
    return false;
  };

  virtual HostTransferDispatch transfer_kv_blocks(
      const uint32_t dp_rank,
      const std::vector<BlockTransferInfo>& blocks) {
    NOT_IMPLEMENTED();
    return {};
  };

  virtual void transfer_kv_blocks(
      const uint32_t dp_rank,
      const uint64_t batch_id,
      const std::vector<BlockTransferInfo>& blocks) {
    NOT_IMPLEMENTED();
  };

  virtual void prefetch_from_storage(
      const uint32_t dp_rank,
      std::shared_ptr<const StoragePrefetchRequest> request,
      PrefetchResult::StopPredicate stop_requested,
      PrefetchResult::DoneCallback done) {
    NOT_IMPLEMENTED();
  };

  virtual folly::SemiFuture<std::vector<uint8_t>> probe_from_storage(
      const uint32_t dp_rank,
      const std::vector<BlockTransferInfo>& blocks) {
    (void)dp_rank;
    (void)blocks;
    return folly::makeSemiFuture(std::vector<uint8_t>{});
  }

  virtual void get_cache_info(std::vector<uint64_t>& cluster_ids,
                              std::vector<std::string>& addrs,
                              std::vector<uint16_t>& ports) {
    NOT_IMPLEMENTED();
  };

  virtual bool link_cluster(const std::vector<uint64_t>& cluster_ids,
                            const std::vector<std::string>& addrs,
                            const std::vector<uint16_t>& ports,
                            const int32_t src_dp_size,
                            const int32_t src_kv_split_size = 1) {
    NOT_IMPLEMENTED();
    return false;
  };

  virtual bool unlink_cluster(const std::vector<uint64_t>& cluster_ids,
                              const std::vector<std::string>& addrs,
                              const std::vector<uint16_t>& ports,
                              const int32_t src_dp_size,
                              const int32_t src_kv_split_size = 1) {
    NOT_IMPLEMENTED();
    return false;
  };

  // P2P link for weight transfer - each worker links to one remote addr.
  virtual bool sleep(MasterStatus master_status) {
    LOG(FATAL) << " sleep is not implemented!";
    return false;
  };

  virtual bool update_weights(const std::string& weights_path) {
    LOG(FATAL) << " update_weights is not implemented!";
    return false;
  }

  // Multi-tenant LoRA serving: broadcast adapter load / unload to all
  // workers so the CPU->device copy runs on each worker's own
  // threadpool thread (primed device context). Implementations should
  // fan out via RemoteWorker::load_lora_adapter_async and fail if any
  // worker fails. lora_int_id is the API-assigned adapter id every
  // worker must adopt.
  virtual bool load_lora_broadcast(const std::string& lora_name,
                                   const std::string& lora_path,
                                   const std::string& base_model_name,
                                   uint64_t lora_int_id) {
    LOG(FATAL) << " load_lora_broadcast is not implemented!";
    return false;
  }

  virtual bool unload_lora_broadcast(const std::string& lora_name) {
    LOG(FATAL) << " unload_lora_broadcast is not implemented!";
    return false;
  }

  virtual bool wakeup(const WakeupOptions& options) {
    LOG(FATAL) << " wakeup is not implemented!";
    return false;
  };

  // Start/stop online timeline profiling on all workers. CUDA only for now.
  virtual bool start_profile() {
    LOG(ERROR) << "start_profile is not implemented for this engine!";
    return false;
  };

  virtual bool stop_profile() {
    LOG(ERROR) << "stop_profile is not implemented for this engine!";
    return false;
  };

 protected:
  StoreProbeKeyGroups store_key_prefixes_;
  void init_host_restore_threadpool(const runtime::Options& options,
                                    uint32_t dp_group_size);

  void register_host_restore(
      const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
      uint32_t dp_rank,
      uint32_t dp_size,
      uint32_t dp_width,
      uint64_t batch_id,
      const std::vector<BlockTransferInfo>& blocks);

  void configure_prefix_cache(runtime::Options& options) const {
    if (!options.is_draft_engine()) {
      KVCacheConfig::get_instance().enable_prefix_cache(
          options.enable_prefix_cache());
    }
  }

  // model args
  ModelArgs args_;

  // Tokenizer args
  TokenizerArgs tokenizer_args_;

  // kv cache manager
  std::unique_ptr<KVCacheManager> kv_cache_manager_;

  // tokenizer
  std::unique_ptr<Tokenizer> tokenizer_;

 private:
  std::unique_ptr<ThreadPool> host_restore_threadpool_;
};
}  // namespace xllm
