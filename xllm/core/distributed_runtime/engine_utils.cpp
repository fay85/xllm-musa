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

#include "core/distributed_runtime/engine_utils.h"

#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/common/global_flags.h"
#include "core/common/health_check_manager.h"
#include "core/distributed_runtime/dist_manager.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#include "core/platform/platform.h"
#include "core/runtime/decode_graph_bucket.h"
#include "core/runtime/forward_params.h"
#include "core/runtime/options.h"
#include "core/util/threadpool.h"
#include "core/util/utils.h"
#include "framework/block/block_utils.h"
#include "framework/block/hierarchy_block_manager_pool.h"
#include "framework/kv_cache/deepseek_v4_cache_geometry.h"
#include "framework/kv_cache/host_cache_plan.h"
#include "framework/kv_cache/host_cache_plane_layout.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "runtime/worker_client.h"

namespace xllm {

void prepare_engine_launch(const runtime::Options& options) {
  const auto& address = options.master_node_addr();
  CHECK(address && !address->empty()) << "Set --master_node_addr";
  CHECK_GT(options.dp_size(), 0);
  CHECK_GT(options.cp_size(), 0);
  const auto& devices = options.devices();
  CHECK(!devices.empty()) << "At least one device is required";
  CHECK(!devices.front().is_cpu()) << "CPU device is not supported";
  for (const auto& device : devices) {
    CHECK_EQ(device.type(), devices.front().type())
        << "All devices should be the same type";
  }
#if defined(USE_NPU)
  FLAGS_enable_atb_comm_multiprocess =
      options.enable_offline_inference() || options.nnodes() > 1;
#endif
}

namespace {

template <typename Operation>
auto run_on_cache_workers(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const Operation& operation) {
  CHECK(!workers.empty());
  CHECK_LE(workers.size(), std::numeric_limits<int32_t>::max() / 2);
  TaskGroup tasks(static_cast<int32_t>(workers.size()));
  std::vector<decltype(operation(*workers.front()))> results(workers.size());
  // Every rank must be able to run concurrently. An arena attach can wait
  // for its owner to reach allocation.
  ThreadPool pool(workers.size(), /*cpu_binding=*/false, "Engine.cache_init");
  for (size_t rank = 0; rank < workers.size(); ++rank) {
    pool.schedule(
        tasks.wrap([&, rank] { results[rank] = operation(*workers[rank]); }));
  }
  tasks.wait();
  return results;
}

bool has_host_cache_blocks(std::span<const CacheBlockCounts> host_by_rank) {
  return std::any_of(
      host_by_rank.begin(),
      host_by_rank.end(),
      [](const CacheBlockCounts& counts) { return !counts.empty(); });
}

std::optional<std::string_view> swa_prefix_replay_unsupported_reason(
    const BlockManagerPool::Options& block_options,
    const runtime::Options& runtime_options,
    const ModelArgs& args,
    const CacheBlockCounts& hbm) {
  if (!uses_dsv41_swa_compaction(args.model_type())) {
    return "requires DeepSeek-V4.1 bounded replay on Python NPU, MUSA "
           "python_v2, or native MLU";
  }
  if (runtime_options.task_type() != "generate") {
    return "requires autoregressive generation";
  }
  if (!hbm.contains(BlockType::KV) || !hbm.contains(BlockType::SWA)) {
    return "requires both main KV and SWA caches";
  }
  if (runtime_options.enable_disagg_pd() &&
      runtime_options.kv_cache_transfer_mode() != "PUSH") {
    // TODO: PULL mode requires trimming excess leading Prefill SWA blocks and
    // skipping Decode shared KV blocks in
    // DisaggPDScheduler::decode_recv_first_generation().
    return "only supports PUSH transfer mode in disaggregated PD";
  }
  const bool is_decode_instance =
      block_options.instance_is_decode() ||
      runtime_options.instance_role() == InstanceRole::DECODE;
  if (is_decode_instance ||
      (runtime_options.enable_disagg_pd() &&
       runtime_options.instance_role() != InstanceRole::PREFILL)) {
    return "requires a Prefill role in disaggregated PD";
  }
  if (runtime_options.embedding_receive_pool_size() > 0) {
    // TODO: Remote embedding receive (EPD) uses
    // kv_cache_tokens_num() - num_prefix_cache_tokens() on WAIT_EMBEDDING to
    // distinguish unstarted vs. started prefills, while SWA replay rewinds
    // kv_cache_tokens_num() below prefix_cached_tokens().
    return "does not support remote embedding receive (EPD)";
  }
  if (KVCacheConfig::get_instance().enable_in_batch_prefix_cache() ||
      SchedulerConfig::get_instance().use_zero_evict()) {
    return "does not support in-batch prefix caching or zero eviction";
  }
  if (block_options.kv_split_size() != 1) {
    return "does not support KV-split context parallelism";
  }
  if (runtime_options.enable_prefill_piecewise_graph()) {
    return "does not support piecewise prefill graphs";
  }
  if (runtime_options.num_speculative_tokens() != 0 &&
      (!SpeculativeConfig::is_dspark_algorithm(
           runtime_options.speculative_algorithm()) ||
       runtime_options.draft_model_path().value_or("").empty())) {
    return "only supports DSpark speculative decoding with a draft model";
  }
  if (block_options.sliding_window_size() == 0) {
    return "requires a positive SWA window";
  }
  if (block_options.swa_block_size() <= 0 ||
      block_options.sliding_window_size() % block_options.swa_block_size() !=
          0 ||
      block_options.kv_block_size() % block_options.swa_block_size() != 0) {
    return "requires SWA-block-aligned window and main KV blocks";
  }
  // Shared main KV must end on every compressor group boundary: replay rows
  // rebuild SWA only and cannot restore a partially committed compressor group.
  const auto& ratios = args.compress_ratios();
  const bool aligned_main_kv =
      !ratios.empty() && block_options.kv_block_size() > 0 &&
      std::all_of(
          ratios.begin(), ratios.end(), [&block_options](int32_t ratio) {
            return ratio >= 0 &&
                   (ratio <= 1 || block_options.kv_block_size() % ratio == 0);
          });
  if (!aligned_main_kv) {
    return "requires compression-group-aligned main KV blocks";
  }
  return std::nullopt;
}

template <typename Operation>
bool run_worker_profile_operation(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    std::string_view gerund,
    std::string_view verb,
    std::string_view label,
    const Operation& operation) {
  LOG(INFO) << gerund << " profiler on " << workers.size() << " worker(s).";
  if (workers.empty()) {
    LOG(ERROR) << "No worker clients available to " << verb << " profiling.";
    return false;
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(workers.size());
  for (const auto& worker : workers) {
    futures.emplace_back(operation(*worker));
  }

  const auto results = folly::collectAll(futures).get();
  bool all_ok = true;
  for (size_t rank = 0; rank < results.size(); ++rank) {
    const auto& result = results[rank];
    if (!result.hasValue() || !result.value()) {
      LOG(ERROR) << label << " profile failed on worker rank " << rank << ".";
      all_ok = false;
    }
  }
  return all_ok;
}

}  // namespace

std::vector<int64_t> collect_active_activation_memory(
    const std::vector<std::shared_ptr<WorkerClient>>& workers) {
  std::vector<folly::SemiFuture<int64_t>> futures;
  futures.reserve(workers.size());
  for (const auto& worker : workers) {
    futures.emplace_back(worker->get_active_activation_memory_async());
  }
  const auto results = folly::collectAll(futures).get();
  std::vector<int64_t> memories;
  memories.reserve(results.size());
  for (const auto& result : results) {
    memories.emplace_back(result.value());
  }
  return memories;
}

bool start_worker_profile(
    const std::vector<std::shared_ptr<WorkerClient>>& workers) {
  return run_worker_profile_operation(
      workers,
      /*gerund=*/"Starting",
      /*verb=*/"start",
      /*label=*/"Start",
      [](WorkerClient& worker) { return worker.start_profile_async(); });
}

bool stop_worker_profile(
    const std::vector<std::shared_ptr<WorkerClient>>& workers) {
  return run_worker_profile_operation(
      workers,
      /*gerund=*/"Stopping",
      /*verb=*/"stop",
      /*label=*/"Stop",
      [](WorkerClient& worker) { return worker.stop_profile_async(); });
}

[[noreturn]] void abort_worker_group(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const std::string& reason) {
  HealthCheckManager::instance().set_unhealthy(reason);
  for (const auto& worker : workers) {
    worker->cancel_execution();
  }
  LOG(FATAL) << reason
             << "; worker state is not recoverable, restart the worker group";
}

CacheBlockCounts profile_worker_cache(
    const std::vector<std::shared_ptr<WorkerClient>>& workers) {
  const auto results = run_on_cache_workers(workers, [](WorkerClient& worker) {
    return worker.probe_cache_capacity();
  });
  CacheBlockCounts common;
  for (size_t rank = 0; rank < results.size(); ++rank) {
    const CacheBlockCounts& counts = results[rank];
    CHECK(!counts.empty()) << "Empty cache profile from rank " << rank;
    if (rank == 0) {
      common = counts;
    }
    CHECK_EQ(common.size(), counts.size());
    for (auto& [type, count] : common) {
      const auto entry = counts.find(type);
      CHECK(entry != counts.end())
          << "Inconsistent cache types at rank " << rank;
      CHECK_GT(entry->second, 0);
      CHECK_LE(entry->second, std::numeric_limits<int32_t>::max());
      count = std::min(count, entry->second);
    }
  }
  return common;
}

bool allocate_worker_cache(
    const std::vector<std::shared_ptr<WorkerClient>>& workers,
    const CacheBlockCounts& hbm,
    std::vector<CacheBlockCounts>* host_by_rank,
    std::span<const uint32_t> store_worker_by_dp,
    StoreProbeKeyGroups* store_key_prefixes,
    std::vector<uint8_t>* store_ready_by_rank) {
  auto results = run_on_cache_workers(workers, [&](WorkerClient& worker) {
    return worker.allocate_kv_cache(hbm);
  });
  std::vector<CacheBlockCounts> host;
  host.reserve(workers.size());
  std::vector<uint8_t> store_ready;
  if (store_ready_by_rank != nullptr) {
    store_ready.reserve(workers.size());
  }
  for (size_t rank = 0; rank < results.size(); ++rank) {
    CacheAllocation& result = results[rank];
    if (!result.ok || result.hbm != hbm) {
      LOG(ERROR)
          << "Cache allocation failed or returned mismatched HBM capacity"
          << " for rank " << rank;
      return false;
    }
    host.emplace_back(std::move(result.host));
    if (store_ready_by_rank != nullptr) {
      store_ready.push_back(static_cast<uint8_t>(result.store_ready ? 1 : 0));
    }
  }
  if (store_ready_by_rank != nullptr) {
    *store_ready_by_rank = std::move(store_ready);
  }
  if (store_key_prefixes != nullptr) {
    // Report DP 0's mapped Store owner, not an agreement among replicas.
    const size_t rank = store_worker_by_dp.empty() ? results.size()
                                                   : store_worker_by_dp.front();
    *store_key_prefixes = rank < results.size()
                              ? std::move(results[rank].store_key_prefixes)
                              : StoreProbeKeyGroups{};
  }
  *host_by_rank = std::move(host);
  return true;
}

void configure_device_block_manager(BlockManagerPool::Options& block_options,
                                    const runtime::Options& runtime_options,
                                    const ModelArgs& args,
                                    const CacheBlockCounts& hbm) {
  const bool has_swa = hbm.contains(BlockType::SWA);
  const bool has_kv = hbm.contains(BlockType::KV);

  if (has_swa) {
    // The scheduler uses the model's token spans for request admission.
    int64_t window_i64 = block_options.sliding_window_size();
    int64_t swa_block_size_i64 = block_options.kv_block_size();
    if (is_glm5_next_target_model(args)) {
      CHECK(has_kv);
      CHECK_GT(window_i64, 0);
      CHECK_GT(swa_block_size_i64, 0);
    } else {
      const bool npu_v4 =
          Platform::is_npu() &&
          !util::is_deepseek_v41_family_model_type(args.model_type());
      const int32_t physical_kv_size =
          static_cast<int32_t>(dsv4_kv_block_size(npu_v4));
      const int32_t kv_split =
          util::is_deepseek_v41_model_type(args.model_type())
              ? block_options.kv_split_size()
              : 1;
      block_options.kv_block_size(
          fold_kv_cache_block_size(physical_kv_size, kv_split));
      swa_block_size_i64 = dsv4_swa_block_size();
      window_i64 = std::max(args.window_size(), 1);
      if (args.max_seq_len() > 0) {
        window_i64 = std::min<int64_t>(window_i64, args.max_seq_len());
      }
    }
    CHECK_LE(window_i64, std::numeric_limits<uint32_t>::max());
    CHECK_GE(runtime_options.max_tokens_per_batch(), 0);
    const int64_t blocks_per_seq_i64 =
        get_swa_blocks_per_seq(window_i64, swa_block_size_i64);
    CHECK_LE(blocks_per_seq_i64, std::numeric_limits<uint32_t>::max());
    if (!has_kv) {
      block_options.enable_prefix_cache(false);
    }
    block_options.swa_block_size(static_cast<int32_t>(swa_block_size_i64))
        .sliding_window_size(static_cast<uint32_t>(window_i64))
        .swa_blocks_per_seq(static_cast<uint32_t>(blocks_per_seq_i64));
  }

  BlockCounts pools;
  for (const auto& [type, count] : hbm) {
    CHECK_GT(count, 0) << "HBM block count must be positive for BlockType "
                       << static_cast<int32_t>(type);
    CHECK_LE(count, std::numeric_limits<uint32_t>::max());
    const uint32_t count_u32 = static_cast<uint32_t>(count);
    switch (type) {
      case BlockType::KV:
      case BlockType::SWA:
      case BlockType::LINEAR:
        pools.emplace(type, count_u32);
        break;
      case BlockType::EMBEDDING:
        if (runtime_options.num_speculative_tokens() > 0) {
          pools.emplace(BlockType::EMBEDDING, count_u32);
        }
        break;
      default:
        LOG(FATAL) << "Unsupported HBM BlockType "
                   << static_cast<int32_t>(type);
    }
  }

  const auto kv = hbm.find(BlockType::KV);
  block_options.dp_size(runtime_options.dp_size())
      .num_blocks(kv == hbm.end() ? 0U : static_cast<uint32_t>(kv->second))
      .num_speculative_tokens(runtime_options.num_speculative_tokens())
      .block_pools(std::move(pools));
  if ((block_options.instance_is_decode() ||
       runtime_options.instance_role() == InstanceRole::DECODE) &&
      hbm.contains(BlockType::LINEAR) && block_options.enable_prefix_cache()) {
    block_options.enable_prefix_cache(false);
    LOG(INFO) << "Disabling prefix cache on decode instance for LINEAR "
                 "attention model.";
  }
  block_options.enable_swa_prefix_replay(false);
  if (!ModelConfig::get_instance().enable_swa_bounded_replay() ||
      !block_options.enable_prefix_cache()) {
    return;
  }
  const bool is_decode_instance =
      block_options.instance_is_decode() ||
      runtime_options.instance_role() == InstanceRole::DECODE;
  if (runtime_options.enable_disagg_pd() && is_decode_instance &&
      runtime_options.kv_cache_transfer_mode() == "PUSH") {
    // PD Decode never runs prefill compaction and keeps its SWA leaf private;
    // preserve main KV prefix caching and KV-only Host/Store offload under
    // PUSH transfer (PULL is not yet supported for SWA bounded replay).
    block_options.instance_is_decode(true);
    return;
  }
  const auto reason = swa_prefix_replay_unsupported_reason(
      block_options, runtime_options, args, hbm);
  if (!reason.has_value()) {
    block_options.enable_swa_prefix_replay(true);
    return;
  }
  if (uses_dsv41_swa_compaction(args.model_type())) {
    block_options.enable_prefix_cache(false);
    LOG(WARNING) << "SWA prefix replay is unavailable: " << reason.value()
                 << "; disabling prefix cache because "
                    "enable_swa_bounded_replay skips consumer-layer SWA writes";
  } else {
    LOG(WARNING) << "SWA prefix replay is unavailable: " << reason.value()
                 << "; keeping the existing prefix cache policy";
  }
}

HostCacheTopology build_host_cache_topology(
    uint32_t dp_size,
    std::span<const int32_t> machine_by_rank,
    std::span<const int32_t> token_stripe_by_local_rank,
    int32_t kv_split_size,
    uint32_t probe_worker_rank,
    const CacheBlockCounts* hbm,
    int32_t prefill_layerwise_reuse_window) {
  CHECK_GT(dp_size, 0U);
  CHECK(!machine_by_rank.empty());
  CHECK_LE(machine_by_rank.size(), std::numeric_limits<uint32_t>::max());
  CHECK_EQ(machine_by_rank.size() % dp_size, 0U);
  const uint32_t worker_count = static_cast<uint32_t>(machine_by_rank.size());
  const uint32_t dp_width = worker_count / dp_size;
  CHECK_LT(probe_worker_rank, worker_count);

  std::unordered_map<int32_t, uint32_t> first_worker_by_machine;
  std::unordered_map<int32_t, std::vector<uint32_t>> ranks_by_machine;
  std::unordered_map<int32_t, std::unordered_set<uint32_t>> dps_by_machine;
  for (uint32_t rank = 0; rank < worker_count; ++rank) {
    const int32_t machine = machine_by_rank[rank];
    CHECK_GE(machine, 0);
    first_worker_by_machine.try_emplace(machine, rank);
    ranks_by_machine[machine].emplace_back(rank);
    dps_by_machine[machine].insert(rank / dp_width);
  }

  HostCacheTopology topology;
  topology.probe_worker_rank = probe_worker_rank;
  topology.machine_ranks = std::move(ranks_by_machine);
  topology.dp_topologies.reserve(dp_size);

  for (uint32_t dp = 0; dp < dp_size; ++dp) {
    const uint32_t begin = dp * dp_width;
    HostCacheDpTopology dp_topo;
    std::unordered_map<int32_t, size_t> arena_idx_by_machine;
    for (uint32_t local_r = 0; local_r < dp_width; ++local_r) {
      const uint32_t global_r = begin + local_r;
      const int32_t machine = machine_by_rank[global_r];
      auto [it, inserted] =
          arena_idx_by_machine.try_emplace(machine, dp_topo.arenas.size());
      if (inserted) {
        HostCacheArenaInfo arena;
        arena.machine_id = machine;
        arena.store_worker_rank = first_worker_by_machine.at(machine);
        dp_topo.arenas.emplace_back(std::move(arena));
      }
      dp_topo.arenas[it->second].worker_ranks.emplace_back(global_r);
    }

    dp_topo.is_cross_node = dp_topo.arenas.size() > 1;
    if (!dp_topo.is_cross_node) {
      const uint32_t owner_rank = dp_topo.arenas[0].store_worker_rank;
      dp_topo.host_owner_dp = static_cast<int32_t>(owner_rank / dp_width);
      dp_topo.store_workers.emplace_back(owner_rank);
    } else {
      const size_t num_arenas = dp_topo.arenas.size();
      CHECK_EQ(dp_width % num_arenas, 0U)
          << "Cross-node DP Host cache requires equal-width nodes.";
      const size_t expected_node_width = dp_width / num_arenas;
      for (const HostCacheArenaInfo& arena : dp_topo.arenas) {
        CHECK_EQ(dps_by_machine.at(arena.machine_id).size(), 1U)
            << "Cross-node DP Host cache forbids sharing a physical node "
               "across multiple DPs.";
        CHECK_EQ(arena.worker_ranks.size(), expected_node_width)
            << "Cross-node DP Host cache requires uniform node width.";
        dp_topo.store_workers.emplace_back(arena.store_worker_rank);
      }
      dp_topo.host_owner_dp = static_cast<int32_t>(dp);

      if (hbm != nullptr) {
        CHECK_EQ(prefill_layerwise_reuse_window, 0)
            << "Cross-node DP Host cache does not support prefill layerwise "
               "offload.";
        CHECK(hbm->contains(BlockType::KV))
            << "Cross-node DP Host cache requires BlockType::KV.";
        CHECK(!hbm->contains(BlockType::SWA) &&
              !hbm->contains(BlockType::LINEAR))
            << "Cross-node DP Host cache does not support SWA or LINEAR "
               "caches.";
      }

      if (!token_stripe_by_local_rank.empty()) {
        CHECK_GT(kv_split_size, 1)
            << "Cross-node DP Host cache requires kv_split_size > 1.";
        CHECK_EQ(static_cast<size_t>(kv_split_size) % num_arenas, 0U)
            << "Cross-node DP Host cache requires node count to divide "
               "kv_split_size.";
        CHECK_EQ(token_stripe_by_local_rank.size(), dp_width);
        std::vector<int32_t> arena_by_stripe(kv_split_size, -1);
        for (uint32_t local_r = 0; local_r < dp_width; ++local_r) {
          const int32_t stripe = token_stripe_by_local_rank[local_r];
          CHECK_GE(stripe, 0);
          CHECK_LT(stripe, kv_split_size);
          const int32_t arena_idx = static_cast<int32_t>(
              arena_idx_by_machine.at(machine_by_rank[begin + local_r]));
          if (arena_by_stripe[stripe] < 0) {
            arena_by_stripe[stripe] = arena_idx;
          } else {
            CHECK_EQ(arena_by_stripe[stripe], arena_idx)
                << "Cross-node DP Host cache requires token stripe " << stripe
                << " to stay within one physical machine.";
          }
        }
        const size_t stripes_per_arena =
            static_cast<size_t>(kv_split_size) / num_arenas;
        std::vector<size_t> stripe_counts(num_arenas);
        for (int32_t stripe = 0; stripe < kv_split_size; ++stripe) {
          const int32_t arena_idx = arena_by_stripe[stripe];
          CHECK_GE(arena_idx, 0)
              << "Cross-node DP Host cache missing owner for stripe " << stripe;
          ++stripe_counts[arena_idx];
        }
        for (size_t count : stripe_counts) {
          CHECK_EQ(count, stripes_per_arena)
              << "Cross-node DP Host cache requires equal stripe count per "
                 "physical machine.";
        }
      }
    }
    topology.dp_topologies.emplace_back(std::move(dp_topo));
  }

  return topology;
}

HostCacheTopology build_host_cache_topology(
    const runtime::Options& options,
    uint32_t worker_count,
    const DistManager* dist_manager,
    std::span<const int32_t> token_stripe_by_local_rank,
    int32_t kv_split_size,
    const CacheBlockCounts* hbm) {
  if (!options.host_cache_enabled() || worker_count == 0) {
    return {};
  }
  std::vector<int32_t> fallback_machines;
  std::span<const int32_t> machine_by_rank;
  uint32_t probe_worker_rank = 0;
  if (dist_manager != nullptr && !dist_manager->host_cache_machines().empty()) {
    machine_by_rank = dist_manager->host_cache_machines();
    CHECK_EQ(machine_by_rank.size(), worker_count);
    probe_worker_rank =
        static_cast<uint32_t>(dist_manager->host_cache_probe_worker_rank());
  } else {
    CHECK_GT(options.nnodes(), 0);
    const uint32_t node_count = static_cast<uint32_t>(options.nnodes());
    CHECK_EQ(worker_count % node_count, 0U);
    const uint32_t node_width = worker_count / node_count;
    fallback_machines.reserve(worker_count);
    for (uint32_t rank = 0; rank < worker_count; ++rank) {
      fallback_machines.emplace_back(static_cast<int32_t>(rank / node_width));
    }
    machine_by_rank = fallback_machines;
    probe_worker_rank = 0;
  }
  return build_host_cache_topology(
      options.dp_size(),
      machine_by_rank,
      token_stripe_by_local_rank,
      kv_split_size,
      probe_worker_rank,
      hbm,
      KVCacheConfig::get_instance().prefill_layerwise_reuse_window());
}

HostCacheTopology build_profiled_host_cache_topology(
    const runtime::Options& options,
    uint32_t worker_count,
    uint32_t dp_local_size,
    const DistManager* dist_manager,
    const ModelArgs& args,
    int32_t kv_split,
    const CacheBlockCounts& hbm) {
  const auto stripes = build_token_stripe_by_local_rank(
      dp_local_size,
      kv_split,
      uses_adjacent_dcp_token_stripes(
          options.cp_size(), kv_split, args.model_type()));
  return build_host_cache_topology(
      options, worker_count, dist_manager, stripes, kv_split, &hbm);
}

std::unique_ptr<KVCacheManager> make_cache_manager(
    BlockManagerPool::Options block_options,
    const HostCacheTopology& topology,
    const std::vector<CacheBlockCounts>& host_by_rank) {
  CHECK(!host_by_rank.empty());
  if (!has_host_cache_blocks(host_by_rank) ||
      !block_options.enable_prefix_cache()) {
    return std::make_unique<BlockManagerPool>(std::move(block_options));
  }

  CHECK_GT(block_options.dp_size(), 0);
  const uint32_t dp_size = static_cast<uint32_t>(block_options.dp_size());
  CHECK_EQ(topology.dp_topologies.size(), dp_size);
  CHECK_EQ(host_by_rank.size() % dp_size, 0U);
  const size_t dp_width = host_by_rank.size() / dp_size;

  std::vector<int32_t> owners(dp_size);
  std::vector<BlockCounts> capacities(dp_size);
  const auto install = [&](uint32_t owner, const CacheBlockCounts& counts) {
    CHECK(!counts.empty()) << "Missing Host cache capacity for DP " << owner;
    for (const auto& [type, count] : counts) {
      CHECK_GT(count, 0);
      CHECK_LE(count, std::numeric_limits<int32_t>::max());
      capacities[owner].emplace(type, static_cast<uint32_t>(count));
      block_options.host_num_blocks_by_type().try_emplace(
          type, static_cast<uint32_t>(count));
    }
  };

  for (uint32_t dp = 0; dp < dp_size; ++dp) {
    const HostCacheDpTopology& dp_topo = topology.dp_topologies[dp];
    CHECK(!dp_topo.arenas.empty());
    if (!dp_topo.is_cross_node) {
      const size_t begin = dp * dp_width;
      const size_t owner = dp_topo.arenas[0].store_worker_rank;
      const CacheBlockCounts& counts = host_by_rank[owner];
      for (size_t rank = begin; rank < begin + dp_width; ++rank) {
        CHECK(host_by_rank[rank] == counts)
            << "Inconsistent Host cache capacity at rank " << rank
            << " for owner rank " << owner;
      }
      owners[dp] = dp_topo.host_owner_dp;
      if (dp_topo.host_owner_dp == static_cast<int32_t>(dp)) {
        install(dp, counts);
      }
    } else {
      CacheBlockCounts min_counts;
      bool capacity_differs = false;
      for (size_t arena_idx = 0; arena_idx < dp_topo.arenas.size();
           ++arena_idx) {
        const HostCacheArenaInfo& arena = dp_topo.arenas[arena_idx];
        CHECK(!arena.worker_ranks.empty());
        const CacheBlockCounts& arena_counts =
            host_by_rank[arena.store_worker_rank];
        for (const uint32_t rank : arena.worker_ranks) {
          CHECK(host_by_rank[rank] == arena_counts)
              << "Inconsistent Host cache capacity at rank " << rank
              << " within machine " << arena.machine_id;
        }
        if (arena_idx == 0) {
          min_counts = arena_counts;
        } else {
          CHECK_EQ(min_counts.size(), arena_counts.size())
              << "Mismatched Host cache block types across arenas for DP "
              << dp;
          for (auto& [type, count] : min_counts) {
            const auto it = arena_counts.find(type);
            CHECK(it != arena_counts.end())
                << "Missing Host cache block type "
                << static_cast<int32_t>(type) << " on machine "
                << arena.machine_id;
            if (it->second != count) {
              capacity_differs = true;
              count = std::min(count, it->second);
            }
          }
        }
      }
      if (capacity_differs) {
        LOG(WARNING)
            << "Cross-node DP " << dp
            << " Host cache arenas reported different capacities; clamping to "
               "minimum across all arenas.";
      }
      owners[dp] = static_cast<int32_t>(dp);
      install(dp, min_counts);
    }
  }
  block_options.enable_host_offload(true)
      .host_owner_by_dp(std::move(owners))
      .host_counts_by_owner(std::move(capacities));
  return std::make_unique<HierarchyBlockManagerPool>(std::move(block_options));
}

runtime::Options build_draft_engine_options(const runtime::Options& options,
                                            int64_t world_size) {
  runtime::Options draft_options = options;
  draft_options.model_path(options.draft_model_path().value_or(""))
      .backend("llm")
      .enable_speculative_decode(/*enable_speculative_decode=*/false)
      .enable_graph(/*enable_graph=*/false)
      .is_draft_engine(true);
  // Only the controller owns worker clients and plans cache capacity.
  if (options.node_rank() == 0 && options.cp_size() > 1 &&
      Platform::uses_cp_independent_tp_for_block_diffusion_draft() &&
      SpeculativeConfig::is_block_diffusion_algorithm(
          options.speculative_algorithm())) {
    CHECK_GT(world_size, 0);
    CHECK_LE(world_size, std::numeric_limits<int32_t>::max());
    CHECK_GT(options.dp_size(), 0);
    CHECK_EQ(world_size % options.dp_size(), 0);
    // Cache estimation and allocation must use the draft worker's TP domain.
    draft_options.world_size(static_cast<int32_t>(world_size))
        .cp_size(1)
        .tp_size(static_cast<int32_t>(world_size / options.dp_size()));
  }
  return draft_options;
}

runtime::DecodeGraphWarmupConfig build_decode_graph_warmup_config(
    const runtime::Options& options) {
  runtime::DecodeGraphWarmupConfig warmup_config;
  warmup_config.num_speculative_tokens = options.num_speculative_tokens();
  warmup_config.enable_graph_mode_decode_no_padding =
      options.enable_graph_mode_decode_no_padding();
  const auto& execution_config = ExecutionConfig::get_instance();
  switch (warmup_config.capture_size_unit) {
    case GraphCaptureSizeUnit::REQUESTS_PER_DP_RANK: {
      const auto& local_sizes = execution_config.graph_capture_sizes();
      auto& global_sizes = warmup_config.global_warmup_batch_sizes;
      global_sizes.reserve(local_sizes.size());
      for (int32_t requests_per_rank : local_sizes) {
        global_sizes.emplace_back(static_cast<int64_t>(requests_per_rank) *
                                  options.dp_size());
      }
      if (!global_sizes.empty()) {
        LOG(INFO) << "Decode warmup requests_per_dp_rank=" << local_sizes
                  << ", global_batch_sizes=" << global_sizes;
      }
      break;
    }
    case GraphCaptureSizeUnit::TOKEN_ROWS_PER_DP_RANK:
      warmup_config.max_graph_batch_size =
          execution_config.acl_graph_decode_batch_size_limit();
      warmup_config.graph_capture_sizes =
          runtime::get_decode_graph_capture_sizes(
              options,
              SpeculativeConfig::num_decode_tokens_per_req(
                  options.num_speculative_tokens()));
      break;
    case GraphCaptureSizeUnit::UNSUPPORTED:
      break;
  }
  return warmup_config;
}

std::vector<uint32_t> dp_group_worker_indices(uint32_t dp_rank,
                                              uint32_t dp_size,
                                              uint32_t local_worker_count,
                                              size_t worker_count) {
  CHECK_LE(worker_count, std::numeric_limits<uint32_t>::max());
  CHECK_GT(dp_size, 0U);
  CHECK_LT(dp_rank, dp_size);
  CHECK_GT(local_worker_count, 0U);
  CHECK_EQ(static_cast<uint64_t>(local_worker_count) * dp_size, worker_count)
      << "DP-local worker width does not partition the worker group";
  const uint64_t begin = static_cast<uint64_t>(dp_rank) * local_worker_count;

  std::vector<uint32_t> worker_indices;
  worker_indices.reserve(local_worker_count);
  for (uint32_t local_rank = 0; local_rank < local_worker_count; ++local_rank) {
    worker_indices.emplace_back(static_cast<uint32_t>(begin + local_rank));
  }
  return worker_indices;
}

std::vector<uint32_t> storage_worker_indices(
    uint32_t dp_rank,
    size_t worker_count,
    const HostCacheTopology& topology) {
  CHECK_LT(dp_rank, topology.dp_topologies.size());
  const std::vector<uint32_t>& workers =
      topology.dp_topologies[dp_rank].store_workers;
  CHECK(!workers.empty());
  for (const uint32_t worker_rank : workers) {
    CHECK_LT(worker_rank, worker_count);
  }
  return workers;
}

void configure_store_io_router(HostCacheTopology* topology,
                               std::span<const uint8_t> store_ready_by_rank,
                               bool rr_enabled) {
  CHECK(topology != nullptr);
  auto router = std::make_shared<StoreIoRouter>();
  router->rr_enabled = rr_enabled;
  for (const auto& [machine_id, all_ranks] : topology->machine_ranks) {
    if (all_ranks.empty()) {
      continue;
    }
    std::vector<uint32_t> sorted = all_ranks;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    auto state = std::make_unique<StoreMachineRrState>();
    state->machine_id = machine_id;
    state->fallback_worker_rank = sorted.front();
    const auto is_ready = [&](uint32_t rank) {
      return rank < store_ready_by_rank.size() &&
             store_ready_by_rank[rank] != 0;
    };
    if (rr_enabled) {
      for (const uint32_t rank : sorted) {
        if (is_ready(rank)) {
          state->candidate_ranks.emplace_back(rank);
        }
      }
    } else if (is_ready(state->fallback_worker_rank)) {
      state->candidate_ranks.emplace_back(state->fallback_worker_rank);
    }
    std::ostringstream ranks_str;
    for (size_t i = 0; i < state->candidate_ranks.size(); ++i) {
      if (i > 0) {
        ranks_str << ',';
      }
      ranks_str << state->candidate_ranks[i];
    }
    LOG(INFO) << "[StoreIoRouter] machine_id=" << machine_id
              << ", rr_enabled=" << rr_enabled
              << ", fallback_rank=" << state->fallback_worker_rank
              << ", ready_candidates=[" << ranks_str.str() << "]";
    router->machines.emplace(machine_id, std::move(state));
  }
  topology->store_io_router = std::move(router);
}

std::vector<uint32_t> select_store_worker_indices(
    uint32_t dp_rank,
    size_t worker_count,
    const HostCacheTopology& topology,
    StoreIoOp op) {
  CHECK_LT(dp_rank, topology.dp_topologies.size());
  if (topology.store_io_router == nullptr) {
    return storage_worker_indices(dp_rank, worker_count, topology);
  }
  const HostCacheDpTopology& dp_topo = topology.dp_topologies[dp_rank];
  CHECK(!dp_topo.arenas.empty());
  std::vector<uint32_t> selected;
  selected.reserve(dp_topo.arenas.size());
  for (const HostCacheArenaInfo& arena : dp_topo.arenas) {
    const auto it = topology.store_io_router->machines.find(arena.machine_id);
    if (it == topology.store_io_router->machines.end() ||
        it->second->candidate_ranks.empty()) {
      return {};
    }
    StoreMachineRrState& state = *it->second;
    const uint64_t ticket =
        (op == StoreIoOp::GET ? state.get_cursor : state.put_cursor)
            .fetch_add(1, std::memory_order_relaxed);
    const uint32_t rank =
        state.candidate_ranks[ticket % state.candidate_ranks.size()];
    CHECK_LT(rank, worker_count);
    selected.emplace_back(rank);
  }
  return selected;
}

std::vector<uint32_t> probe_storage_worker_indices(
    size_t worker_count,
    const HostCacheTopology& topology) {
  CHECK(!topology.dp_topologies.empty());
  CHECK_LT(topology.probe_worker_rank, worker_count);
  return {topology.probe_worker_rank};
}

bool uses_adjacent_dcp_token_stripes(int32_t cp_size,
                                     int32_t kv_split_size,
                                     std::string_view model_type) {
  if (cp_size != 1 || kv_split_size <= 1) {
    return false;
  }
  if constexpr (Platform::is_mlu()) {
    return true;
  }
#if defined(USE_NPU)
  const bool python_impl = ModelConfig::is_python_model_impl(
      ModelConfig::get_instance().model_impl());
  if (python_impl) {
    return is_qwen3_5_target_model_type(model_type);
  }
  return KernelConfig::get_instance().npu_kernel_backend() == "TORCH";
#else
  (void)model_type;
  return false;
#endif
}

HostTransferDispatch dispatch_host_transfer(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    uint32_t dp_rank,
    uint32_t dp_size,
    uint32_t dp_width,
    const HostCacheTopology& topology,
    const std::vector<BlockTransferInfo>& blocks) {
  CHECK(!blocks.empty());
  const size_t worker_count = worker_clients.size();
  const std::vector<uint32_t> worker_indices =
      blocks.front().transfer_type == TransferType::H2G
          ? select_store_worker_indices(
                dp_rank, worker_count, topology, StoreIoOp::PUT)
          : dp_group_worker_indices(dp_rank, dp_size, dp_width, worker_count);
  if (worker_indices.empty()) {
    LOG(WARNING) << "No ready Store worker for H2G Put, dp_rank=" << dp_rank;
    std::vector<folly::SemiFuture<uint32_t>> failed;
    failed.emplace_back(folly::makeSemiFuture<uint32_t>(0U));
    return {1U, std::move(failed), {blocks.size()}};
  }
  std::vector<folly::SemiFuture<uint32_t>> futures;
  futures.reserve(worker_indices.size());
  for (const uint32_t worker_rank : worker_indices) {
    futures.emplace_back(
        worker_clients[worker_rank]->transfer_kv_blocks(blocks));
  }
  std::vector<size_t> expected_counts(worker_indices.size(), blocks.size());
  return {
      worker_indices.size(), std::move(futures), std::move(expected_counts)};
}

void dispatch_storage_prefetch(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    const std::vector<uint32_t>& worker_indices,
    std::shared_ptr<const StoragePrefetchRequest> request,
    PrefetchResult::DoneCallback done) {
  CHECK(request != nullptr);
  CHECK(request->valid());
  CHECK(!worker_indices.empty());
  // Validate every index before creating a result or dispatching any worker.
  CHECK_LT(*std::max_element(worker_indices.begin(), worker_indices.end()),
           worker_clients.size())
      << "Prefetch worker index exceeds client count";
  auto result = std::make_shared<PrefetchResult>(worker_indices.size(),
                                                 request->block_count(),
                                                 std::move(done),
                                                 worker_indices);
  for (const uint32_t rank : worker_indices) {
    worker_clients[rank]->prefetch_from_storage(request, result);
  }
}

folly::SemiFuture<StorageProbeResult> dispatch_storage_probe(
    const std::vector<std::shared_ptr<WorkerClient>>& worker_clients,
    const std::vector<uint32_t>& worker_indices,
    const StorageProbeRequest& probe) {
  if (worker_indices.size() != 1 ||
      worker_indices.front() >= worker_clients.size()) {
    return folly::makeSemiFuture<StorageProbeResult>(
        std::runtime_error("Expected one Store probe worker"));
  }
  return worker_clients[worker_indices.front()]->probe_from_storage(probe);
}

int32_t fold_kv_cache_block_size(int32_t block_size, int32_t kv_split_size) {
  CHECK_GT(block_size, 0);
  CHECK_GT(kv_split_size, 0);
  CHECK_LE(block_size, std::numeric_limits<int32_t>::max() / kv_split_size)
      << "Effective KV block size exceeds int32_t range";
  return block_size * kv_split_size;
}

void merge_non_driver_failure_metadata(RawForwardOutput& driver_output,
                                       const RawForwardOutput& peer_output) {
  if (peer_output.failed_request_ids.empty() &&
      peer_output.unsafe_request_ids.empty() &&
      peer_output.json_object_errors.empty()) {
    return;
  }

  auto merge_unique_ids = [](std::vector<std::string>& dst,
                             const std::vector<std::string>& src) {
    if (src.empty()) {
      return;
    }
    std::unordered_set<std::string> seen(dst.begin(), dst.end());
    dst.reserve(dst.size() + src.size());
    for (const std::string& id : src) {
      if (seen.insert(id).second) {
        dst.push_back(id);
      }
    }
  };

  merge_unique_ids(driver_output.failed_request_ids,
                   peer_output.failed_request_ids);
  merge_unique_ids(driver_output.unsafe_request_ids,
                   peer_output.unsafe_request_ids);

  if (!peer_output.json_object_errors.empty()) {
    std::unordered_set<std::string> seen_seq_ids;
    seen_seq_ids.reserve(driver_output.json_object_errors.size() +
                         peer_output.json_object_errors.size());
    for (const JsonObjectOutputError& error :
         driver_output.json_object_errors) {
      seen_seq_ids.insert(error.sample_sequence_id);
    }
    for (const JsonObjectOutputError& error : peer_output.json_object_errors) {
      if (seen_seq_ids.insert(error.sample_sequence_id).second) {
        driver_output.json_object_errors.push_back(error);
      }
    }
  }
}

}  // namespace xllm
