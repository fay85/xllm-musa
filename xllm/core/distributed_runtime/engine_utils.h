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

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/store_probe_types.h"
#include "framework/block/block_manager_pool.h"
#include "framework/kv_cache/host_cache_plane_layout.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache_transfer/prefetch_result.h"
#include "framework/kv_cache_transfer/storage_probe.h"
#include "framework/model/model_args.h"

namespace xllm {

class DistManager;
struct HostTransferDispatch;
struct RawForwardOutput;
class WorkerClient;

namespace runtime {
class Options;
struct DecodeGraphWarmupConfig;
}  // namespace runtime

void prepare_engine_launch(const runtime::Options& options);

std::vector<int64_t> collect_active_activation_memory(
    const std::vector<std::shared_ptr<WorkerClient>>& workers);

bool start_worker_profile(
    const std::vector<std::shared_ptr<WorkerClient>>& workers);

bool stop_worker_profile(
    const std::vector<std::shared_ptr<WorkerClient>>& workers);

// Marks the engine unhealthy, cancels its workers and terminates the process.
[[noreturn]] void abort_worker_group(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const std::string& reason);

CacheBlockCounts profile_worker_cache(
    const std::vector<std::shared_ptr<WorkerClient>>& workers);

bool allocate_worker_cache(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const CacheBlockCounts& hbm,
    std::vector<CacheBlockCounts>* host_by_rank,
    std::span<const uint32_t> store_worker_by_dp = {},
    StoreProbeKeyGroups* store_key_prefixes = nullptr,
    std::vector<uint8_t>* store_ready_by_rank = nullptr);

struct HostCacheArenaInfo {
  int32_t machine_id = -1;
  uint32_t store_worker_rank = 0;      // min global rank on this physical node
  std::vector<uint32_t> worker_ranks;  // DP worker ranks on this physical node
};

struct HostCacheDpTopology {
  int32_t host_owner_dp = 0;
  bool is_cross_node = false;
  std::vector<HostCacheArenaInfo> arenas;
  std::vector<uint32_t> store_workers;
};

enum class StoreIoOp : uint8_t {
  GET = 0,
  PUT = 1,
};

struct StoreMachineRrState {
  int32_t machine_id = -1;
  uint32_t fallback_worker_rank = 0;
  std::vector<uint32_t> candidate_ranks;
  std::atomic<uint64_t> get_cursor{0};
  std::atomic<uint64_t> put_cursor{0};
};

struct StoreIoRouter {
  bool rr_enabled = true;
  std::unordered_map<int32_t, std::unique_ptr<StoreMachineRrState>> machines;
};

struct HostCacheTopology {
  std::vector<HostCacheDpTopology> dp_topologies;
  uint32_t probe_worker_rank = 0;
  // All Instance worker ranks grouped by machine_id (sorted, deduplicated).
  std::unordered_map<int32_t, std::vector<uint32_t>> machine_ranks;
  // Per-machine Get/Put round-robin router populated after cache allocation.
  std::shared_ptr<StoreIoRouter> store_io_router;
};

void configure_store_io_router(HostCacheTopology* topology,
                               std::span<const uint8_t> store_ready_by_rank,
                               bool rr_enabled);

HostCacheTopology build_host_cache_topology(
    uint32_t dp_size,
    std::span<const int32_t> machine_by_rank,
    std::span<const int32_t> token_stripe_by_local_rank,
    int32_t kv_split_size,
    uint32_t probe_worker_rank,
    const CacheBlockCounts* hbm = nullptr,
    int32_t prefill_layerwise_reuse_window = 0);

HostCacheTopology build_host_cache_topology(
    const runtime::Options& options,
    uint32_t worker_count,
    const DistManager* dist_manager,
    std::span<const int32_t> token_stripe_by_local_rank = {},
    int32_t kv_split_size = 1,
    const CacheBlockCounts* hbm = nullptr);

HostCacheTopology build_profiled_host_cache_topology(
    const runtime::Options& options,
    uint32_t worker_count,
    uint32_t dp_local_size,
    const DistManager* dist_manager,
    const ModelArgs& args,
    int32_t kv_split,
    const CacheBlockCounts& hbm);

void configure_device_block_manager(BlockManagerPool::Options& block_options,
                                    const runtime::Options& runtime_options,
                                    const ModelArgs& args,
                                    const CacheBlockCounts& hbm);
std::unique_ptr<KVCacheManager> make_cache_manager(
    BlockManagerPool::Options block_options,
    const HostCacheTopology& topology,
    const std::vector<CacheBlockCounts>& host_by_rank);

// Builds draft options from the target options. On the controller
// (node_rank == 0), MLU block-diffusion drafts with CP > 1 merge CP into TP,
// preserving DP: cp_size = 1 and tp_size = world_size / dp_size. Here,
// world_size is the actual worker client count, so cache sizing follows the
// draft worker layout.
runtime::Options build_draft_engine_options(const runtime::Options& options,
                                            int64_t world_size);

// Resolves configured sizes to global warmup batches or effective token-row
// shapes for the shared text and multimodal warmup scheduler.
runtime::DecodeGraphWarmupConfig build_decode_graph_warmup_config(
    const runtime::Options& options);

// Configures `options` for the DeepSeek-V4 family (V4 and V4.1): DeepSeek-V4
// serves its compressed KV through a composite block manager (SWA + one unified
// KV manager) plus the sliding-window pool sizing
// derived from `kv_cache_cap`. Without this, a plain single-KV pool is built,
// the sequence never owns composite (SWA/KV) blocks,
// `host_block_tables` stays empty, and the DSA attention loses its block
// tables -> garbage output even for pure-text requests.
//
// Extracted from LLMEngine's inline KV-block-manager configuration and shared
// by both LLMEngine and VLMEngine (a past VLM-side omission of this block
// caused exactly that drift). No-op for non-DSV4 model types.
std::vector<uint32_t> dp_group_worker_indices(uint32_t dp_rank,
                                              uint32_t dp_size,
                                              uint32_t local_worker_count,
                                              size_t worker_count);

std::vector<uint32_t> storage_worker_indices(uint32_t dp_rank,
                                             size_t worker_count,
                                             const HostCacheTopology& topology);

std::vector<uint32_t> select_store_worker_indices(
    uint32_t dp_rank,
    size_t worker_count,
    const HostCacheTopology& topology,
    StoreIoOp op);

std::vector<uint32_t> probe_storage_worker_indices(
    size_t worker_count,
    const HostCacheTopology& topology);

bool uses_adjacent_dcp_token_stripes(int32_t cp_size,
                                     int32_t kv_split_size,
                                     std::string_view model_type);

HostTransferDispatch dispatch_host_transfer(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    uint32_t dp_rank,
    uint32_t dp_size,
    uint32_t dp_width,
    const HostCacheTopology& topology,
    const std::vector<BlockTransferInfo>& blocks);

void dispatch_storage_prefetch(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    const std::vector<uint32_t>& worker_indices,
    std::shared_ptr<const StoragePrefetchRequest> request,
    PrefetchResult::DoneCallback done);

folly::SemiFuture<StorageProbeResult> dispatch_storage_probe(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    const std::vector<uint32_t>& worker_indices,
    const StorageProbeRequest& probe);

// Logical block-manager width for kv-split caches; tensor allocation keeps
// its physical width. Shared by text and multimodal engine setup.
int32_t fold_kv_cache_block_size(int32_t block_size, int32_t kv_split_size);

// Folds per-rank failure and constrained-output errors from a non-driver peer
// into the DP group driver's RawForwardOutput without allocating when empty.
void merge_non_driver_failure_metadata(RawForwardOutput& driver_output,
                                       const RawForwardOutput& peer_output);

}  // namespace xllm
