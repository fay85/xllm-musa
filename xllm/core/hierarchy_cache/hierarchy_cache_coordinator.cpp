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

#include "core/hierarchy_cache/hierarchy_cache_coordinator.h"

#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/distributed_runtime/engine.h"
#include "core/framework/block/block.h"
#include "core/framework/block/block_utils.h"
#include "core/framework/block/composite_block_manager.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/kv_cache_transfer/prefetch_result.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "core/framework/request/request.h"
#include "core/framework/request/sequence.h"
#include "core/scheduler/scheduler.h"
#include "core/util/log_field.h"
#include "util/env_var.h"
#include "util/timer.h"

namespace xllm {

class HierarchyCacheCoordinator::OffloadTask final {
 public:
  void add(OffloadBlockPair pair);
  [[nodiscard]] folly::Future<folly::Unit> start(
      Engine& engine,
      uint32_t dp_rank,
      CompositeBlockManager& host_manager,
      bool store_enabled) &&;

 private:
  std::vector<BlockTransferInfo> transfers_;
  std::vector<BlockType> host_block_types_;
  std::vector<Block> device_blocks_;
  std::vector<Block> host_blocks_;
};

class HierarchyCacheCoordinator::PrefetchTask final {
 public:
  using DoneCallback = HierarchyCacheCoordinator::PrefetchDoneCallback;

  static size_t compute_target_tokens(const CompositeBlockManager& host_manager,
                                      const BlockManagerOptions& options,
                                      const Sequence& sequence);

  static void start(Engine* engine,
                    CompositeBlockManager* host_manager,
                    const BlockManagerOptions& options,
                    int32_t dp_rank,
                    size_t base_tokens,
                    size_t target_tokens,
                    std::shared_ptr<Request> request,
                    DoneCallback done);
};

namespace {
// An RPC error can arrive while the worker still has a DMA or Store request
// in flight. Only a reply from each worker establishes buffer lifetime.
bool host_transfer_succeeded(const std::vector<folly::Try<uint32_t>>& results,
                             size_t workers,
                             const std::vector<size_t>& expected_counts,
                             size_t default_blocks,
                             size_t dp_rank,
                             const char* operation) {
  CHECK_GT(workers, 0U);
  CHECK_EQ(results.size(), workers)
      << operation << " missing worker acknowledgement at dp_rank=" << dp_rank;
  CHECK(expected_counts.empty() || expected_counts.size() == workers);
  bool success = true;
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& result = results[i];
    CHECK(result.hasValue())
        << operation << " completion unknown at dp_rank=" << dp_rank << ": "
        << result.exception().what();
    const size_t expected =
        expected_counts.empty() ? default_blocks : expected_counts[i];
    if (result.value() != expected) {
      LOG(WARNING) << operation << " at dp_rank=" << dp_rank << " completed "
                   << result.value() << " of " << expected << " blocks";
      success = false;
    }
  }
  return success;
}

void publish_host_blocks(const std::vector<Block>& host_blocks,
                         const std::vector<BlockType>& host_block_types,
                         CompositeBlockManager& host_manager) {
  CHECK_EQ(host_blocks.size(), host_block_types.size());
  std::unordered_map<BlockType, std::vector<Block>> blocks_by_type;
  for (size_t i = 0; i < host_blocks.size(); ++i) {
    blocks_by_type[host_block_types[i]].emplace_back(host_blocks[i]);
  }
  for (const auto& [type, blocks] : blocks_by_type) {
    VLOG(1) << "[HostCache][OffloadComplete] type="
            << static_cast<int32_t>(type) << " blocks=" << blocks.size()
            << " publish=1";
    host_manager.cache_blocks(type, blocks);
  }
}

}  // namespace

void HierarchyCacheCoordinator::OffloadTask::add(OffloadBlockPair pair) {
  const bool is_split = pair.dsts.size() > 1;
  bool any_dst = false;
  for (size_t stripe = 0; stripe < pair.dsts.size(); ++stripe) {
    Block& dst = pair.dsts[stripe];
    if (!dst.is_valid()) {
      continue;
    }
    BlockTransferInfo info(pair.src.id(),
                           dst.id(),
                           dst.get_immutable_hash_value(),
                           TransferType::D2H,
                           pair.block_type);
    info.checkpoint_row = pair.checkpoint_row;
    info.token_stripe = is_split ? static_cast<int32_t>(stripe) : -1;
    transfers_.emplace_back(std::move(info));
    host_block_types_.emplace_back(pair.block_type);
    host_blocks_.emplace_back(std::move(dst));
    any_dst = true;
  }
  if (any_dst) {
    device_blocks_.emplace_back(std::move(pair.src));
  }
}

folly::Future<folly::Unit> HierarchyCacheCoordinator::OffloadTask::start(
    Engine& engine,
    uint32_t dp_rank,
    CompositeBlockManager& host_manager,
    bool store_enabled) && {
  auto copy = engine.transfer_kv_blocks(dp_rank, transfers_);
  return folly::collectAll(std::move(copy.replies))
      .via(&folly::InlineExecutor::instance())
      .thenValue([session = std::move(*this),
                  &engine,
                  dp_rank,
                  &host_manager,
                  store_enabled,
                  expected_workers = copy.target_count,
                  expected_counts = std::move(copy.expected_counts)](
                     std::vector<folly::Try<uint32_t>>&& results) mutable
                     -> folly::Future<folly::Unit> {
        const bool copied = host_transfer_succeeded(results,
                                                    expected_workers,
                                                    expected_counts,
                                                    session.host_blocks_.size(),
                                                    dp_rank,
                                                    "D2H");
        session.device_blocks_.clear();
        if (!copied) {
          return folly::makeFuture();
        }
        publish_host_blocks(
            session.host_blocks_, session.host_block_types_, host_manager);
        if (!store_enabled) {
          return folly::makeFuture();
        }
        for (BlockTransferInfo& info : session.transfers_) {
          info.transfer_type = TransferType::H2G;
        }
        auto put = engine.transfer_kv_blocks(dp_rank, session.transfers_);
        return folly::collectAll(std::move(put.replies))
            .via(&folly::InlineExecutor::instance())
            .thenValue([host_blocks = std::move(session.host_blocks_),
                        dp_rank,
                        expected_workers = put.target_count,
                        put_expected_counts = std::move(put.expected_counts)](
                           std::vector<folly::Try<uint32_t>>&& results) {
              host_transfer_succeeded(results,
                                      expected_workers,
                                      put_expected_counts,
                                      host_blocks.size(),
                                      dp_rank,
                                      "H2G");
            });
      });
}

namespace {

int64_t prefetch_duration_from_ms(double duration_ms) {
  if (!std::isfinite(duration_ms) || duration_ms <= 0.0) {
    return 0;
  }
  const double duration_us = duration_ms * 1000.0;
  if (duration_us >= static_cast<double>(std::numeric_limits<int64_t>::max())) {
    return std::numeric_limits<int64_t>::max();
  }
  return static_cast<int64_t>(duration_us);
}

// Recorded independently of diagnostics. Tokens are the published reusable
// prefix, not Worker GET volume.
void record_store_prefetch_master_metrics(size_t prompt_tokens,
                                          size_t host_hit_tokens,
                                          size_t target_tokens,
                                          size_t fetched_tokens,
                                          double latency_ms,
                                          PrefetchStopReason stop_reason) {
  MULTI_COUNTER_ADD(store_prefetch_master_sessions_total,
                    prefetch_stop_reason_name(stop_reason),
                    1);
  COUNTER_ADD(store_prefetch_master_prompt_tokens_total, prompt_tokens);
  COUNTER_ADD(store_prefetch_master_host_hit_tokens_total, host_hit_tokens);
  COUNTER_ADD(store_prefetch_master_target_tokens_total, target_tokens);
  COUNTER_ADD(store_prefetch_master_fetched_tokens_total, fetched_tokens);
  HISTOGRAM_OBSERVE(store_prefetch_master_latency_microseconds,
                    prefetch_duration_from_ms(latency_ms));
}

void log_prefetch_summary(const Request& request,
                          const Sequence& sequence,
                          int32_t dp_rank,
                          size_t host_hit_tokens,
                          size_t target_tokens,
                          size_t fetched_tokens,
                          const PrefetchSummary& summary) {
  LOG(INFO) << "[StorePrefetch] request_id: " << request.request_id()
            << ", dp_rank: " << dp_rank
            << ", prompt_tokens: " << sequence.num_prompt_tokens()
            << ", host_hit_tokens: " << host_hit_tokens
            << ", target_tokens: " << target_tokens
            << ", fetched_tokens: " << fetched_tokens << ", stop_reason: "
            << prefetch_stop_reason_name(summary.stop_reason) << std::fixed
            << std::setprecision(2) << ", latency: " << summary.latency_ms
            << "ms";
}

// Store data a read targets; a probe names its target the same way.
enum class StoreReadKind { KV, LINEAR, SWA, LINEAR_SWA };

// Named fields keep the two adjacent sizes from being swapped at the call site.
struct StoreReadContext {
  StoreReadKind kind = StoreReadKind::KV;
  bool probe = false;
  size_t base_tokens = 0;
  size_t target_tokens = 0;
  size_t store_blocks = 0;
};

// Shares the block-type spelling so the label has one owner.
const char* store_read_kind_label(StoreReadKind kind) {
  switch (kind) {
    case StoreReadKind::KV:
      return block_type_label(BlockType::KV);
    case StoreReadKind::LINEAR:
      return block_type_label(BlockType::LINEAR);
    case StoreReadKind::SWA:
      return block_type_label(BlockType::SWA);
    case StoreReadKind::LINEAR_SWA:
      return "linear+swa";
  }
  // Log-only caller: a value not covered here must not stop the service.
  return "unhandled";
}

// Logged before the read is submitted so a stall is visible before completion.
void log_store_start(const Request& request,
                     int32_t dp_rank,
                     const StoreReadContext& read) {
  const auto& context = request.observation_context();
  const char* operation = read.probe ? "probe" : "get";
  VLOG(1) << "event=storage_prefetch_started request_id="
          << encode_log_field(request.request_id()) << " request_uid="
          << (context ? encode_log_field(context->correlation().request_uid())
                      : "")
          << " dp_rank=" << dp_rank << " host_hit_tokens=" << read.base_tokens
          << " target_tokens=" << read.target_tokens
          << " operation=" << operation
          << " read_type=" << store_read_kind_label(read.kind)
          << " store_blocks=" << read.store_blocks;
}

bool has_prefix_leaf(const CompositeBlockManager::LeafMap& leaves,
                     BlockType type) {
  const auto it = leaves.find(type);
  return it != leaves.end() && it->second.supports_prefix_cache &&
         it->second.leaf != nullptr;
}

size_t prefetch_align_size(const CompositeBlockManager::LeafMap& leaves,
                           const BlockManagerOptions& options) {
  if (options.kv_block_size() > 0) {
    return static_cast<size_t>(options.kv_block_size());
  }
  const auto kv_leaf = leaves.find(BlockType::KV);
  CHECK(kv_leaf != leaves.end());
  CHECK_GT(kv_leaf->second.leaf->block_size(), 0u);
  return kv_leaf->second.leaf->block_size();
}

size_t valid_block_size(const Slice<Block>& blocks) {
  for (const Block& block : blocks) {
    if (block.is_valid()) {
      return block.size();
    }
  }
  return 0;
}

struct FlatKvPrefetchPlan {
  StoragePrefetchRequest request;
  size_t host_kv_block_size = 0;
  size_t base_kv_blocks = 0;
};

FlatKvPrefetchPlan build_flat_kv_prefetch_request(
    const Sequence* sequence,
    const BlockManagerOptions& options) {
  CHECK(sequence != nullptr);
  const KVCacheState& host_state = sequence->host_kv_state();
  const Slice<Block> kv_blocks = host_state.blocks(BlockType::KV);
  const size_t host_kv_block_size = valid_block_size(kv_blocks);
  if (host_kv_block_size == 0 || kv_blocks.empty()) {
    return {};
  }
  const size_t unit_size = options.kv_block_size() > 0
                               ? static_cast<size_t>(options.kv_block_size())
                               : host_kv_block_size;
  CHECK_GT(host_kv_block_size, 0u);
  CHECK_EQ(unit_size % host_kv_block_size, 0u);
  const size_t kv_split = unit_size / host_kv_block_size;
  const size_t base_kv_blocks =
      host_state.prefix_cached_tokens() / host_kv_block_size;
  if (base_kv_blocks >= kv_blocks.size()) {
    return {};
  }

  FlatKvPrefetchPlan plan;
  plan.host_kv_block_size = host_kv_block_size;
  plan.base_kv_blocks = base_kv_blocks;
  plan.request.blocks.reserve(kv_blocks.size() - base_kv_blocks);
  for (size_t block_index = base_kv_blocks; block_index < kv_blocks.size();
       ++block_index) {
    if (!kv_blocks[block_index].is_valid()) {
      break;
    }
    BlockTransferInfo info(
        /*src_id=*/-1,
        /*dst_id=*/kv_blocks[block_index].id(),
        kv_blocks[block_index].get_immutable_hash_value(),
        TransferType::G2H,
        BlockType::KV);
    if (kv_split > 1) {
      info.token_stripe = static_cast<int32_t>(block_index % kv_split);
    }
    plan.request.blocks.emplace_back(std::move(info));
  }
  return plan;
}

void finalize_kv_and_commit(Sequence* sequence,
                            CompositeBlockManager* host_manager,
                            size_t kv_publish_tokens,
                            size_t final_tokens,
                            bool publish) {
  CHECK(sequence != nullptr);
  CHECK(host_manager != nullptr);
  KVCacheState& host_state = sequence->host_kv_state();
  if (!publish) {
    host_state.reset();
    return;
  }
  PrefixCacheAdapterIdScope adapter_scope(sequence->adapter_id());
  const auto& leaves = host_manager->leaf_entries();
  const auto kv_it = leaves.find(BlockType::KV);
  if (kv_it != leaves.end() && kv_it->second.leaf != nullptr) {
    const size_t publish_tokens = std::max(kv_publish_tokens, final_tokens);
    kv_it->second.leaf->trim_prefetch_blocks(sequence, publish_tokens);
    if (publish_tokens > final_tokens) {
      const size_t kv_bs = kv_it->second.leaf->block_size();
      const size_t keep_kv = kv_bs > 0 ? final_tokens / kv_bs : 0;
      std::vector<Block> kv_blocks = host_state.take_blocks(BlockType::KV);
      if (kv_blocks.size() > keep_kv) {
        kv_blocks.resize(keep_kv);
      }
      if (kv_blocks.empty()) {
        host_state.erase_blocks(BlockType::KV);
      } else {
        host_state.replace_composite_blocks(
            BlockType::KV, std::move(kv_blocks), keep_kv);
      }
    }
  }
  host_state.set_prefix_cached_tokens(final_tokens);
  host_state.set_kv_cache_tokens_num(final_tokens);
  host_state.set_prefix_cache_matched();
}

size_t contiguous_hit_blocks(const PrefetchSummary& summary) {
  size_t hits = 0;
  while (hits < summary.hits.size() && summary.hits[hits] != 0) {
    ++hits;
  }
  return hits;
}

struct LinearProbeCandidate {
  size_t tokens = 0;
  size_t checkpoint_index = 0;
  bool host_present = false;
  size_t probe_index = 0;
};

struct SwaProbePlan {
  size_t probe_offset = 0;
  size_t swa_block_size = 0;
  size_t swa_blocks_per_seq = 0;
  size_t min_idx = 0;
  std::vector<uint8_t> host_present;
};

class ParallelAuxSession final
    : public std::enable_shared_from_this<ParallelAuxSession> {
 public:
  Engine* engine = nullptr;
  CompositeBlockManager* host_manager = nullptr;
  std::shared_ptr<Request> request;
  Sequence* sequence = nullptr;
  int32_t dp_rank = 0;
  size_t base_tokens = 0;
  size_t base_aligned = 0;
  size_t base_kv_tokens = 0;
  size_t host_kv_block_size = 0;
  size_t target_tokens = 0;
  size_t align_tokens = 0;
  size_t kv_dispatched_blocks = 0;
  std::vector<BlockTransferInfo> probe_blocks;
  bool has_linear = false;
  std::shared_ptr<std::atomic<size_t>> max_useful_blocks;
  std::vector<LinearProbeCandidate> linear_candidates;
  SwaProbePlan swa_plan;
  HierarchyCacheCoordinator::PrefetchDoneCallback done;
  Timer timer;

  std::mutex mutex;
  bool kv_done = false;
  bool probe_done = false;
  PrefetchSummary kv_summary;
  std::vector<uint8_t> store_probe_hits;

  void start(StoragePrefetchRequest kv_request);

  void complete_probe(std::vector<uint8_t> hits) {
    bool ready = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      store_probe_hits = std::move(hits);
      const size_t cap = max_useful_blocks->load(std::memory_order_acquire);
      max_useful_blocks->store(compute_max_useful_blocks(cap),
                               std::memory_order_release);
      probe_done = true;
      ready = kv_done;
    }
    if (ready) {
      run_phase2_or_finalize();
    }
  }

  void probe_failed() {
    COUNTER_ADD(store_prefetch_probe_failed_total, 1);
    LOG(WARNING) << "[StorePrefetch] ProbeStorage failed for request_id="
                 << request->request_id() << ", dp_rank=" << dp_rank;
    complete_probe({});
  }

  void select_candidate(size_t limit) {
    if (request->finished() || request->cancelled()) {
      complete_probe({});
      return;
    }
    const size_t max_tokens = base_kv_tokens + limit * host_kv_block_size;
    size_t count = probe_blocks.size();
    size_t tokens = 0;
    if (has_linear) {
      count = linear_candidates.size();
      while (count && linear_candidates[count - 1].tokens > max_tokens) {
        --count;
      }
      if (count > 0) {
        tokens = linear_candidates[count - 1].tokens;
      }
    } else {
      const size_t available =
          (swa_plan.min_idx + count) * swa_plan.swa_block_size;
      tokens = std::min(max_tokens, available) / align_tokens * align_tokens;
    }
    if (tokens <= base_kv_tokens || tokens <= base_aligned) {
      complete_probe({});
      return;
    }
    const size_t cap = (tokens - base_kv_tokens) / host_kv_block_size;
    max_useful_blocks->store(cap, std::memory_order_release);
    size_t padding = 0;
    if (!has_linear) {
      const size_t end = tokens / swa_plan.swa_block_size;
      count = end - swa_plan.min_idx;
      const size_t first_end =
          (base_aligned + align_tokens) / swa_plan.swa_block_size;
      padding = swa_plan.swa_blocks_per_seq -
                swa_tail_blocks(first_end, swa_plan.swa_blocks_per_seq);
    }
    if (has_linear && swa_plan.swa_block_size > 0) {
      // Trim checkpoints before shifting the SWA bitmap to its new offset.
      probe_blocks.erase(probe_blocks.begin() + count,
                         probe_blocks.begin() + swa_plan.probe_offset);
      linear_candidates.resize(count);
      swa_plan.probe_offset = count;
      count += std::min(tokens / swa_plan.swa_block_size - swa_plan.min_idx,
                        swa_plan.host_present.size());
    }
    probe_blocks.erase(probe_blocks.begin() + count, probe_blocks.end());
    log_aux_probe(tokens, count);
    // Every short window already requires the first block. Repeat it only
    // in the wire request so a short KV read can reuse the original indices.
    std::vector<BlockTransferInfo> padded;
    if (padding) {
      padded.reserve(padding + count);
      padded.assign(padding, probe_blocks.front());
      padded.insert(padded.end(), probe_blocks.begin(), probe_blocks.end());
    }
    engine->probe_from_storage(dp_rank, padding ? padded : probe_blocks)
        .via(&folly::InlineExecutor::instance())
        .thenTry([self = shared_from_this(), count, padding](
                     folly::Try<std::vector<uint8_t>> result) {
          if (!result.hasValue() || result.value().size() != count + padding) {
            self->probe_failed();
            return;
          }
          auto& hits = result.value();
          hits.erase(hits.begin(), hits.begin() + padding);
          self->complete_probe(std::move(hits));
        });
  }

  void on_kv_done(PrefetchSummary summary) {
    bool ready = false;
    {
      std::lock_guard<std::mutex> lock(mutex);
      kv_summary = std::move(summary);
      kv_done = true;
      ready = probe_done;
    }
    if (ready) {
      run_phase2_or_finalize();
    }
  }

 private:
  void log_aux_probe(size_t tokens, size_t count) const {
    log_store_start(
        *request,
        dp_rank,
        {.kind = has_linear && swa_plan.swa_block_size > 0
                     ? StoreReadKind::LINEAR_SWA
                     : (has_linear ? StoreReadKind::LINEAR : StoreReadKind::SWA),
         .probe = true,
         .base_tokens = base_tokens,
         .target_tokens = tokens,
         .store_blocks = count});
  }

  bool store_hit(size_t index) const {
    return index < store_probe_hits.size() && store_probe_hits[index] != 0;
  }

  bool window_available(size_t tokens) const {
    if (swa_plan.swa_block_size == 0) {
      return true;
    }
    const size_t end = tokens / swa_plan.swa_block_size;
    const size_t begin =
        end - swa_tail_blocks(end, swa_plan.swa_blocks_per_seq);
    if (begin < swa_plan.min_idx ||
        end - swa_plan.min_idx > swa_plan.host_present.size()) {
      return false;
    }
    for (size_t index = begin; index < end; ++index) {
      const size_t offset = index - swa_plan.min_idx;
      if (!swa_plan.host_present[offset] &&
          !store_hit(swa_plan.probe_offset + offset)) {
        return false;
      }
    }
    return true;
  }

  size_t find_deepest_swa_tokens(size_t max_tokens) const {
    // Mooncake returns only the selected window. Validate its entire tail
    // before using it, including for a KV transfer that stopped early.
    const auto last = std::find(store_probe_hits.rbegin(),
                                store_probe_hits.rend(),
                                uint8_t{1});
    if (last == store_probe_hits.rend()) {
      return 0;
    }
    const size_t count = last.base() - store_probe_hits.begin();
    const size_t end = swa_plan.min_idx + count;
    const size_t tokens = end * swa_plan.swa_block_size;
    const size_t width = swa_tail_blocks(end, swa_plan.swa_blocks_per_seq);
    if (tokens > max_tokens || tokens <= base_aligned ||
        tokens % align_tokens != 0 || count < width ||
        std::find(last.base() - width, last.base(), 0) != last.base()) {
      return 0;
    }
    return tokens;
  }

  size_t compute_max_useful_blocks(size_t max_blocks) const {
    const size_t max_tokens = base_kv_tokens + max_blocks * host_kv_block_size;
    size_t best_tokens = 0;
    if (has_linear) {
      for (const auto& c : linear_candidates) {
        if (c.tokens <= max_tokens &&
            (c.host_present || store_hit(c.probe_index)) &&
            window_available(c.tokens)) {
          best_tokens = std::max(best_tokens, c.tokens);
        }
      }
    } else {
      best_tokens = find_deepest_swa_tokens(max_tokens);
    }
    return best_tokens <= base_kv_tokens
               ? 0
               : (best_tokens - base_kv_tokens) / host_kv_block_size;
  }

  void finish(size_t kv_publish_tokens,
              size_t final_tokens,
              bool publish,
              PrefetchStopReason stop_reason,
              bool record_metrics) {
    if (record_metrics) {
      const double latency_ms = timer.elapsed_milliseconds();
      const size_t fetched_tokens =
          publish ? final_tokens - std::min(final_tokens, base_tokens) : 0;
      request->record_store_prefetch(fetched_tokens, latency_ms);
      record_store_prefetch_master_metrics(sequence->num_prompt_tokens(),
                                           base_tokens,
                                           target_tokens,
                                           fetched_tokens,
                                           latency_ms,
                                           stop_reason);
      if (util::store_prefetch_stats_enabled()) {
        PrefetchSummary logged = kv_summary;
        logged.stop_reason = stop_reason;
        logged.latency_ms = latency_ms;
        log_prefetch_summary(*request,
                             *sequence,
                             dp_rank,
                             base_tokens,
                             target_tokens,
                             fetched_tokens,
                             logged);
      }
    }
    finalize_kv_and_commit(
        sequence, host_manager, kv_publish_tokens, final_tokens, publish);
    done(std::move(request));
  }

  void run_phase2_linear(size_t kv_hit_tokens) {
    BlockManager& linear_leaf =
        *host_manager->leaf_entries().at(BlockType::LINEAR).leaf;
    std::optional<std::vector<Block>> host_matched_linear;
    for (auto it = linear_candidates.rbegin(); it != linear_candidates.rend();
         ++it) {
      const LinearProbeCandidate& cand = *it;
      if (cand.tokens > kv_hit_tokens || !window_available(cand.tokens)) {
        continue;
      }
      Block matched;
      if (cand.host_present) {
        if (!host_matched_linear.has_value()) {
          const LeafBlockHashes owned_hashes =
              compute_leaf_block_hashes(*sequence, linear_leaf);
          host_matched_linear =
              linear_leaf.allocate_shared(sequence->hash_tokens(),
                                          {},
                                          sequence->mm_data(),
                                          owned_hashes.slice());
        }
        if (cand.checkpoint_index < host_matched_linear->size() &&
            (*host_matched_linear)[cand.checkpoint_index].is_valid()) {
          matched = std::move((*host_matched_linear)[cand.checkpoint_index]);
        }
      }
      if (!matched.is_valid() && !store_hit(cand.probe_index)) {
        continue;
      }
      StoragePrefetchRequest phase2_req;
      phase2_req.request_id = request->request_id();
      if (!matched.is_valid()) {
        if (!linear_leaf.allocate_for_prefetch(sequence, cand.tokens)) {
          break;
        }
        const auto blocks = sequence->host_kv_state().blocks(BlockType::LINEAR);
        CHECK_GT(blocks.size(), cand.checkpoint_index);
        const Block& tail = blocks[cand.checkpoint_index];
        CHECK(tail.is_valid());
        phase2_req.blocks.emplace_back(-1,
                                       tail.id(),
                                       tail.get_immutable_hash_value(),
                                       TransferType::G2H,
                                       BlockType::LINEAR);
      }
      if (swa_plan.swa_block_size > 0) {
        auto& window = *host_manager->leaf_entries().at(BlockType::SWA).leaf;
        if (!window.allocate_for_prefetch(sequence, cand.tokens)) {
          if (!matched.is_valid()) {
            linear_leaf.trim_prefetch_blocks(sequence, base_tokens);
          }
          break;
        }
        const auto blocks = sequence->host_kv_state().blocks(BlockType::SWA);
        const size_t end = cand.tokens / swa_plan.swa_block_size;
        const size_t begin =
            end - swa_tail_blocks(end, swa_plan.swa_blocks_per_seq);
        for (size_t index = begin; index < end; ++index) {
          if (!swa_plan.host_present[index - swa_plan.min_idx]) {
            const Block& page = blocks[index];
            phase2_req.blocks.emplace_back(-1,
                                           page.id(),
                                           page.get_immutable_hash_value(),
                                           TransferType::G2H,
                                           BlockType::SWA);
          }
        }
      }
      if (phase2_req.blocks.empty()) {
        sequence->host_kv_state().replace_composite_blocks(
            BlockType::LINEAR, {std::move(matched)}, 0);
        finish(kv_hit_tokens, cand.tokens, true, kv_summary.stop_reason, true);
        return;
      }
      const size_t expected = phase2_req.blocks.size();
      auto phase2_req_ptr =
          std::make_shared<const StoragePrefetchRequest>(std::move(phase2_req));
      auto self = shared_from_this();
      // A probe hit submits this second read after the KV stream; log it so
      // the request's I/O sequence is complete when one of them stalls.
      log_store_start(
          *request,
          dp_rank,
          {.kind = swa_plan.swa_block_size > 0 ? StoreReadKind::LINEAR_SWA
                                               : StoreReadKind::LINEAR,
           .base_tokens = base_tokens,
           .target_tokens = cand.tokens,
           .store_blocks = phase2_req_ptr->blocks.size()});
      engine->prefetch_from_storage(
          dp_rank,
          phase2_req_ptr,
          [req = request]() { return req->finished() || req->cancelled(); },
          [self = std::move(self),
           kv_hit_tokens,
           cand,
           expected,
           matched = std::move(matched)](PrefetchSummary p2_summary) mutable {
            CHECK(!p2_summary.unconfirmed_writes)
                << "Phase 2 LINEAR G2H completion unknown for request "
                << self->request->request_id();
            if (self->request->finished() || self->request->cancelled()) {
              self->finish(/*kv_publish_tokens=*/0,
                           /*final_tokens=*/0,
                           /*publish=*/false,
                           PrefetchStopReason::CANCELLED,
                           /*record_metrics=*/true);
              return;
            }
            PrefixCacheAdapterIdScope adapter_scope(
                self->sequence->adapter_id());
            BlockManager& leaf =
                *self->host_manager->leaf_entries().at(BlockType::LINEAR).leaf;
            const bool p2_hit = contiguous_hit_blocks(p2_summary) == expected;
            const size_t accepted = p2_hit ? cand.tokens : self->base_tokens;
            if (self->swa_plan.swa_block_size > 0) {
              self->host_manager->leaf_entries()
                  .at(BlockType::SWA)
                  .leaf->trim_prefetch_blocks(self->sequence, accepted);
            }
            if (!matched.is_valid()) {
              leaf.trim_prefetch_blocks(self->sequence, accepted);
            } else if (p2_hit) {
              self->sequence->host_kv_state().replace_composite_blocks(
                  BlockType::LINEAR, {std::move(matched)}, 0);
            }
            if (p2_hit) {
              self->finish(kv_hit_tokens,
                           cand.tokens,
                           /*publish=*/true,
                           self->kv_summary.stop_reason,
                           /*record_metrics=*/true);
              return;
            }
            self->finish(kv_hit_tokens,
                         self->base_tokens,
                         /*publish=*/true,
                         p2_summary.stop_reason,
                         /*record_metrics=*/true);
          });
      return;
    }
    finish(kv_hit_tokens,
           base_tokens,
           /*publish=*/true,
           kv_summary.stop_reason,
           /*record_metrics=*/true);
  }

  void run_phase2_swa(size_t kv_hit_tokens) {
    BlockManager& swa_leaf =
        *host_manager->leaf_entries().at(BlockType::SWA).leaf;
    const Slice<Block> existing_swa =
        sequence->host_kv_state().blocks(BlockType::SWA);
    const size_t tokens = find_deepest_swa_tokens(kv_hit_tokens);
    if (tokens != 0) {
      const size_t swa_end = tokens / swa_plan.swa_block_size;
      const size_t swa_begin =
          swa_end - swa_tail_blocks(swa_end, swa_plan.swa_blocks_per_seq);
      std::vector<Block> target_swa(swa_end);
      std::vector<size_t> missing_indices;
      for (size_t idx = swa_begin; idx < swa_end; ++idx) {
        if (idx < existing_swa.size() && existing_swa[idx].is_valid()) {
          target_swa[idx] = existing_swa[idx];
        } else {
          missing_indices.push_back(idx);
        }
      }

      if (missing_indices.empty()) {
        PrefixCacheAdapterIdScope adapter_scope(sequence->adapter_id());
        sequence->host_kv_state().replace_composite_blocks(
            BlockType::SWA, std::move(target_swa), swa_end);
        swa_leaf.trim_prefetch_blocks(sequence, tokens);
        finish(kv_hit_tokens,
               tokens,
               /*publish=*/true,
               kv_summary.stop_reason,
               /*record_metrics=*/true);
        return;
      }

      const size_t cached_swa =
          sequence->host_kv_state().prefix_cached_tokens() /
          swa_plan.swa_block_size;
      for (size_t idx = 0; idx < existing_swa.size() && idx < target_swa.size();
           ++idx) {
        if (!target_swa[idx].is_valid() && existing_swa[idx].is_valid()) {
          target_swa[idx] = existing_swa[idx];
        }
      }
      sequence->host_kv_state().replace_composite_blocks(
          BlockType::SWA, std::move(target_swa), cached_swa);
      if (!swa_leaf.allocate_for_prefetch(sequence, tokens)) {
        swa_leaf.trim_prefetch_blocks(sequence, base_tokens);
        finish(kv_hit_tokens,
               base_tokens,
               /*publish=*/true,
               kv_summary.stop_reason,
               /*record_metrics=*/true);
        return;
      }

      const Slice<Block> swa_blocks =
          sequence->host_kv_state().blocks(BlockType::SWA);
      StoragePrefetchRequest phase2_req;
      phase2_req.request_id = request->request_id();
      phase2_req.blocks.reserve(missing_indices.size());
      for (const size_t idx : missing_indices) {
        CHECK_LT(idx, swa_blocks.size());
        CHECK(swa_blocks[idx].is_valid());
        phase2_req.blocks.emplace_back(
            /*src_id=*/-1,
            /*dst_id=*/swa_blocks[idx].id(),
            swa_blocks[idx].get_immutable_hash_value(),
            TransferType::G2H,
            BlockType::SWA);
      }
      const size_t missing_count = missing_indices.size();
      auto phase2_req_ptr =
          std::make_shared<const StoragePrefetchRequest>(std::move(phase2_req));
      auto self = shared_from_this();
      // The probed SWA window is a separate read from the KV stream; log it
      // with the window depth so a partial prefetch is traceable per request.
      log_store_start(*request,
                      dp_rank,
                      {.kind = StoreReadKind::SWA,
                       .base_tokens = base_tokens,
                       .target_tokens = tokens,
                       .store_blocks = phase2_req_ptr->blocks.size()});
      engine->prefetch_from_storage(
          dp_rank,
          phase2_req_ptr,
          [req = request]() { return req->finished() || req->cancelled(); },
          [self = std::move(self), kv_hit_tokens, tokens, missing_count](
              PrefetchSummary p2_summary) mutable {
            CHECK(!p2_summary.unconfirmed_writes)
                << "Phase 2 SWA G2H completion unknown for request "
                << self->request->request_id();
            if (self->request->finished() || self->request->cancelled()) {
              self->finish(/*kv_publish_tokens=*/0,
                           /*final_tokens=*/0,
                           /*publish=*/false,
                           PrefetchStopReason::CANCELLED,
                           /*record_metrics=*/true);
              return;
            }
            PrefixCacheAdapterIdScope adapter_scope(
                self->sequence->adapter_id());
            BlockManager& leaf =
                *self->host_manager->leaf_entries().at(BlockType::SWA).leaf;
            const bool p2_hit =
                contiguous_hit_blocks(p2_summary) == missing_count;
            if (p2_hit) {
              leaf.trim_prefetch_blocks(self->sequence, tokens);
              self->finish(kv_hit_tokens,
                           tokens,
                           /*publish=*/true,
                           self->kv_summary.stop_reason,
                           /*record_metrics=*/true);
              return;
            }
            leaf.trim_prefetch_blocks(self->sequence, self->base_tokens);
            self->finish(kv_hit_tokens,
                         self->base_tokens,
                         /*publish=*/true,
                         p2_summary.stop_reason,
                         /*record_metrics=*/true);
          });
      return;
    }

    finish(kv_hit_tokens,
           base_tokens,
           /*publish=*/true,
           kv_summary.stop_reason,
           /*record_metrics=*/true);
  }

  void run_phase2_or_finalize() {
    CHECK(!kv_summary.unconfirmed_writes)
        << "G2H completion unknown for request " << request->request_id()
        << " at dp_rank=" << dp_rank;
    const bool kv_transfer_ok = kv_dispatched_blocks == 0 ||
                                kv_summary.hits.size() == kv_dispatched_blocks;
    const bool cancelled = request->finished() || request->cancelled();
    if (!kv_transfer_ok || cancelled) {
      finish(/*kv_publish_tokens=*/0,
             /*final_tokens=*/0,
             /*publish=*/false,
             kv_summary.stop_reason,
             /*record_metrics=*/kv_dispatched_blocks > 0);
      return;
    }

    const size_t kv_hit_blocks = contiguous_hit_blocks(kv_summary);
    const size_t kv_hit_tokens =
        kv_hit_blocks == 0
            ? base_tokens
            : std::max(base_tokens,
                       base_kv_tokens + kv_hit_blocks * host_kv_block_size);
    if (kv_hit_blocks == 0) {
      finish(base_tokens,
             base_tokens,
             /*publish=*/true,
             kv_summary.stop_reason,
             /*record_metrics=*/kv_dispatched_blocks > 0);
      return;
    }

    // Only LINEAR can re-lease a shallower checkpoint after a short read.
    if (has_linear && swa_plan.swa_block_size == 0 &&
        kv_hit_blocks < max_useful_blocks->load(std::memory_order_acquire)) {
      select_candidate(kv_hit_blocks);
      return;
    }
    if (has_linear) {
      run_phase2_linear(kv_hit_tokens);
    } else {
      run_phase2_swa(kv_hit_tokens);
    }
  }
};

}  // namespace

size_t HierarchyCacheCoordinator::PrefetchTask::compute_target_tokens(
    const CompositeBlockManager& host_manager,
    const BlockManagerOptions& options,
    const Sequence& sequence) {
  const size_t align_tokens =
      prefetch_align_size(host_manager.leaf_entries(), options);
  return store_prefetch_target_tokens(sequence.tokens().size(), align_tokens);
}

void HierarchyCacheCoordinator::PrefetchTask::start(
    Engine* engine,
    CompositeBlockManager* host_manager,
    const BlockManagerOptions& options,
    int32_t dp_rank,
    size_t base_tokens,
    size_t target_tokens,
    std::shared_ptr<Request> request,
    DoneCallback done) {
  CHECK(host_manager != nullptr);
  CHECK(request != nullptr);
  CHECK(done != nullptr);

  Sequence* sequence = request->sequences().front().get();
  CHECK(sequence != nullptr);
  const CompositeBlockManager::LeafMap& host_leaves =
      host_manager->leaf_entries();
  const size_t align_tokens = prefetch_align_size(host_leaves, options);

  const bool has_kv = has_prefix_leaf(host_leaves, BlockType::KV);
  const bool has_linear = has_prefix_leaf(host_leaves, BlockType::LINEAR);
  const bool has_swa = host_leaves.contains(BlockType::SWA);

  auto finish_without_store = [&](size_t final_tokens) {
    finalize_kv_and_commit(
        sequence, host_manager, final_tokens, final_tokens, /*publish=*/true);
    done(std::move(request));
  };

  if (!has_kv) {
    finish_without_store(base_tokens);
    return;
  }

  // Allocate Host KV destinations first. Auxiliary leaves (LINEAR / SWA) are
  // NOT pre-allocated up front: they are probed in parallel with KV streaming
  // and allocated only for the winning checkpoint / trailing window.
  host_leaves.at(BlockType::KV)
      .leaf->allocate_for_prefetch(sequence, target_tokens);

  FlatKvPrefetchPlan kv_plan =
      build_flat_kv_prefetch_request(sequence, options);
  StoragePrefetchRequest kv_request = std::move(kv_plan.request);
  kv_request.request_id = request->request_id();
  if (kv_request.blocks.empty()) {
    finish_without_store(base_tokens);
    return;
  }

  CHECK(engine != nullptr) << "Mooncake prefetch requires an Engine.";
  const size_t host_kv_block_size = kv_plan.host_kv_block_size;
  const size_t base_kv_tokens = kv_plan.base_kv_blocks * host_kv_block_size;

  // Fast single-phase path for pure KV models (no LINEAR, no SWA).
  if (!has_linear && !has_swa) {
    auto storage_request_ptr =
        std::make_shared<const StoragePrefetchRequest>(std::move(kv_request));
    auto finalize = [host_manager,
                     request,
                     sequence,
                     dp_rank,
                     base_tokens,
                     base_kv_tokens,
                     host_kv_block_size,
                     target_tokens,
                     storage_request_ptr,
                     done = std::move(done)](PrefetchSummary summary) mutable {
      CHECK(!summary.unconfirmed_writes)
          << "G2H completion unknown for request " << request->request_id()
          << " at dp_rank=" << dp_rank;
      const bool transfer_ok =
          summary.hits.size() == storage_request_ptr->blocks.size();
      const bool publish =
          transfer_ok && !request->finished() && !request->cancelled();
      const size_t hit_blocks = contiguous_hit_blocks(summary);
      const size_t final_tokens =
          hit_blocks == 0
              ? base_tokens
              : std::max(base_tokens,
                         base_kv_tokens + hit_blocks * host_kv_block_size);
      const size_t fetched_tokens =
          publish ? final_tokens - std::min(final_tokens, base_tokens) : 0;
      request->record_store_prefetch(fetched_tokens, summary.latency_ms);
      record_store_prefetch_master_metrics(sequence->num_prompt_tokens(),
                                           base_tokens,
                                           target_tokens,
                                           fetched_tokens,
                                           summary.latency_ms,
                                           summary.stop_reason);
      if (util::store_prefetch_stats_enabled()) {
        log_prefetch_summary(*request,
                             *sequence,
                             dp_rank,
                             base_tokens,
                             target_tokens,
                             fetched_tokens,
                             summary);
      }
      finalize_kv_and_commit(
          sequence, host_manager, final_tokens, final_tokens, publish);
      done(std::move(request));
    };

    CHECK(storage_request_ptr->valid());
    log_store_start(*request,
                    dp_rank,
                    {.kind = StoreReadKind::KV,
                     .base_tokens = base_tokens,
                     .target_tokens = target_tokens,
                     .store_blocks = storage_request_ptr->blocks.size()});
    engine->prefetch_from_storage(
        dp_rank,
        storage_request_ptr,
        [request]() { return request->finished() || request->cancelled(); },
        std::move(finalize));
    return;
  }

  // Parallel two-phase path for KV + LINEAR or KV + SWA.
  const size_t base_aligned = (base_tokens / align_tokens) * align_tokens;
  const size_t kv_blocks = kv_request.blocks.size();
  const size_t kv_max_tokens = base_kv_tokens + kv_blocks * host_kv_block_size;

  std::vector<BlockTransferInfo> probe_blocks;
  std::vector<LinearProbeCandidate> linear_candidates;
  SwaProbePlan swa_plan;

  if (has_linear) {
    BlockManager& linear_leaf = *host_leaves.at(BlockType::LINEAR).leaf;
    const size_t linear_bs = linear_leaf.block_size();
    CHECK_GT(linear_bs, 0u);
    const size_t align_size =
        SchedulerConfig::get_instance().resolve_linear_checkpoint_align_size(
            align_tokens);
    const LeafBlockHashes owned_hashes =
        compute_leaf_block_hashes(*sequence, linear_leaf);
    const Slice<XXH3Key> linear_hashes = owned_hashes.slice();
    const auto host_hits = has_swa ? linear_leaf.probe_prefix_hits(linear_hashes)
                                   : std::vector<uint8_t>{};
    for (size_t tokens = base_aligned + align_tokens; tokens <= kv_max_tokens;
         tokens += align_tokens) {
      if (tokens <= base_tokens || tokens % linear_bs != 0 ||
          tokens % align_size != 0) {
        continue;
      }
      const size_t checkpoint_index = tokens / linear_bs - 1;
      if (checkpoint_index >= linear_hashes.size()) {
        break;
      }
      const XXH3Key hash = linear_hashes[checkpoint_index];
      const size_t probe_idx = probe_blocks.size();
      probe_blocks.emplace_back(
          /*src_id=*/-1,
          /*dst_id=*/-1,
          hash.data,
          TransferType::G2H,
          BlockType::LINEAR);
      linear_candidates.push_back(LinearProbeCandidate{
          tokens,
          checkpoint_index,
          checkpoint_index < host_hits.size() && host_hits[checkpoint_index],
          probe_idx});
    }
    if (linear_candidates.empty()) {
      finish_without_store(base_tokens);
      return;
    }
  }
  if (has_swa) {
    swa_plan.probe_offset = probe_blocks.size();
    BlockManager& swa_leaf = *host_leaves.at(BlockType::SWA).leaf;
    swa_plan.swa_block_size = static_cast<size_t>(options.swa_block_size());
    swa_plan.swa_blocks_per_seq =
        static_cast<size_t>(options.swa_blocks_per_seq());
    CHECK_GT(swa_plan.swa_block_size, 0u);
    CHECK_EQ(align_tokens % swa_plan.swa_block_size, 0u);
    const Slice<XXH3Key> swa_hashes =
        sequence->block_hashes(static_cast<uint32_t>(swa_plan.swa_block_size),
                               swa_leaf.options().num_lookahead_tokens());
    const size_t first_swa_end =
        (base_aligned + align_tokens) / swa_plan.swa_block_size;
    swa_plan.min_idx =
        first_swa_end -
        swa_tail_blocks(first_swa_end, swa_plan.swa_blocks_per_seq);
    const size_t max_aligned = (kv_max_tokens / align_tokens) * align_tokens;
    const size_t max_idx =
        std::min(max_aligned / swa_plan.swa_block_size, swa_hashes.size());
    if (max_idx <= swa_plan.min_idx) {
      finish_without_store(base_tokens);
      return;
    }
    const Slice<Block> existing_swa =
        sequence->host_kv_state().blocks(BlockType::SWA);
    const size_t count = max_idx - swa_plan.min_idx;
    if (has_linear) {
      swa_plan.host_present.reserve(count);
    }
    probe_blocks.reserve(probe_blocks.size() + count);
    for (size_t idx = swa_plan.min_idx; idx < max_idx; ++idx) {
      if (has_linear) {
        swa_plan.host_present.push_back(
            idx < existing_swa.size() && existing_swa[idx].is_valid());
      }
      probe_blocks.emplace_back(
          /*src_id=*/-1,
          /*dst_id=*/-1,
          swa_hashes[idx].data,
          TransferType::G2H,
          BlockType::SWA);
    }
  }

  auto session = std::make_shared<ParallelAuxSession>();
  session->engine = engine;
  session->host_manager = host_manager;
  session->request = request;
  session->sequence = sequence;
  session->dp_rank = dp_rank;
  session->base_tokens = base_tokens;
  session->base_aligned = base_aligned;
  session->base_kv_tokens = base_kv_tokens;
  session->host_kv_block_size = host_kv_block_size;
  session->target_tokens = target_tokens;
  session->align_tokens = align_tokens;
  session->probe_blocks = std::move(probe_blocks);
  session->has_linear = has_linear;
  session->max_useful_blocks = std::make_shared<std::atomic<size_t>>(kv_blocks);
  session->linear_candidates = std::move(linear_candidates);
  session->swa_plan = std::move(swa_plan);
  session->done = std::move(done);

  log_store_start(*request,
                  dp_rank,
                  {.kind = StoreReadKind::KV,
                   .probe = true,
                   .base_tokens = base_tokens,
                   .target_tokens = target_tokens,
                   .store_blocks = kv_blocks});
  auto probe = engine->probe_from_storage(dp_rank, kv_request.blocks);
  std::move(probe)
      .via(&folly::InlineExecutor::instance())
      .thenTry([session, kv = std::move(kv_request)](
                   folly::Try<std::vector<uint8_t>> result) mutable {
        if (!result.hasValue() || result.value().size() != kv.blocks.size()) {
          session->probe_failed();
          session->on_kv_done(PrefetchSummary{});
          return;
        }
        const auto& hits = result.value();
        const auto first_miss = std::find(hits.begin(), hits.end(), 0);
        if (util::store_prefetch_stats_enabled() && first_miss != hits.end()) {
          LOG(INFO) << "[StorePrefetch][KVProbe] request_id: "
                    << session->request->request_id()
                    << ", tail_blocks: " << hits.end() - first_miss
                    << ", tail_present_blocks: "
                    << std::count(first_miss, hits.end(), 1);
        }
        kv.blocks.erase(kv.blocks.begin() + (first_miss - hits.begin()),
                        kv.blocks.end());
        session->start(std::move(kv));
      });
}

void ParallelAuxSession::start(StoragePrefetchRequest kv_request) {
  const size_t limit = kv_request.blocks.size();
  kv_request.max_useful_blocks = max_useful_blocks;
  select_candidate(limit);
  const size_t cap = max_useful_blocks->load(std::memory_order_acquire);
  if (cap == 0) {
    on_kv_done(PrefetchSummary{});
    return;
  }
  kv_request.blocks.erase(kv_request.blocks.begin() + cap,
                          kv_request.blocks.end());
  kv_dispatched_blocks = kv_request.blocks.size();
  auto kv_request_ptr =
      std::make_shared<const StoragePrefetchRequest>(std::move(kv_request));
  CHECK(kv_request_ptr->valid());
  log_store_start(*request,
                  dp_rank,
                  {.kind = StoreReadKind::KV,
                   .base_tokens = base_tokens,
                   .target_tokens = target_tokens,
                   .store_blocks = kv_request_ptr->blocks.size()});
  engine->prefetch_from_storage(
      dp_rank,
      kv_request_ptr,
      [req = request]() { return req->finished() || req->cancelled(); },
      [self = shared_from_this()](PrefetchSummary summary) {
        self->on_kv_done(std::move(summary));
      });
}

HierarchyCacheCoordinator::HierarchyCacheCoordinator(
    Engine* engine,
    HierarchyBlockManagerPool* pool,
    Scheduler* scheduler)
    : engine_(engine), pool_(pool), scheduler_(scheduler) {
  CHECK(engine_ != nullptr) << "HierarchyCacheCoordinator requires an Engine.";
  CHECK(pool_ != nullptr)
      << "HierarchyCacheCoordinator requires a HierarchyBlockManagerPool.";
  const BlockManagerPool::Options& opts = pool_->options();
  write_store_ =
      opts.enable_kvcache_store() &&
      !(opts.enable_disagg_pd() && opts.instance_is_decode() &&
        KVCacheStoreConfig::get_instance().decode_store_memory_only());
}

HierarchyCacheCoordinator::~HierarchyCacheCoordinator() { stop_ingress(); }

void HierarchyCacheCoordinator::bind_scheduler(Scheduler* scheduler) {
  scheduler_ = scheduler;
}

void HierarchyCacheCoordinator::stop_ingress() {
  stopping_.store(true, std::memory_order_release);
  prefetch_transfers_.wait();
}

bool HierarchyCacheCoordinator::should_skip_pre_admission_prefetch(
    Request& request) const {
  if (request.cancelled() || request.finished() ||
      request.sequences().empty()) {
    return true;
  }
  const BlockManagerPool::Options& opts = pool_->options();
  if (!opts.enable_prefix_cache() || !opts.enable_kvcache_store()) {
    return true;
  }
  // Multi-DP remote embedding requests need scheduler-thread DP routing before
  // starting parallel embedding receive; pass through directly.
  if (has_remote_embeddings(request.state().embedding_receive) &&
      opts.dp_size() > 1) {
    return true;
  }
  const Sequence* seq = request.sequences().front().get();
  if (seq == nullptr || seq->has_any_blocks()) {
    return true;
  }
  const uint64_t usable_blocks =
      pool_->num_blocks() > 1 ? pool_->num_blocks() - 1 : 0;
  const uint64_t max_tokens =
      usable_blocks * static_cast<uint64_t>(std::max(pool_->block_size(), 1));
  if (max_tokens > 0 && seq->num_tokens() > max_tokens) {
    return true;
  }
  return false;
}

bool HierarchyCacheCoordinator::submit(std::shared_ptr<Request> request) {
  if (request == nullptr || stopping_.load(std::memory_order_acquire)) {
    return false;
  }
  CHECK(scheduler_ != nullptr)
      << "HierarchyCacheCoordinator::submit requires a bound Scheduler.";

  if (should_skip_pre_admission_prefetch(*request)) {
    return scheduler_->add_request(request);
  }

  const size_t inflight_before =
      inflight_prefetches_.fetch_add(1, std::memory_order_relaxed);
  const size_t queue_capacity = scheduler_->request_queue_capacity();
  if (queue_capacity > 0) {
    const size_t pending = scheduler_->admission_pending_requests();
    if (pending + inflight_before >= queue_capacity) {
      const size_t prev =
          inflight_prefetches_.fetch_sub(1, std::memory_order_acq_rel);
      CHECK_GT(prev, 0u);
      return false;
    }
  }

  prefetch(std::move(request), [this](std::shared_ptr<Request> completed) {
    if (!stopping_.load(std::memory_order_acquire) && completed != nullptr) {
      scheduler_->add_request(completed);
    }
    const size_t prev =
        inflight_prefetches_.fetch_sub(1, std::memory_order_acq_rel);
    CHECK_GT(prev, 0u);
  });
  return true;
}

void HierarchyCacheCoordinator::prefetch(std::shared_ptr<Request> request,
                                         PrefetchDoneCallback done) {
  CHECK(request != nullptr);
  CHECK(done != nullptr);
  const BlockManagerPool::Options& opts = pool_->options();
  if (!opts.enable_prefix_cache() || !opts.enable_kvcache_store() ||
      request->sequences().empty()) {
    done(std::move(request));
    return;
  }

  Sequence* sequence = request->sequences().front().get();
  CHECK(sequence != nullptr);
  CHECK(!sequence->has_any_blocks())
      << "Mooncake prefetch admission requires an empty Sequence state.";

  const int32_t dp_rank = pool_->resolve_dp_rank(sequence);
  CompositeBlockManager* host_manager =
      pool_->host_manager_for_dp(static_cast<size_t>(dp_rank));
  CHECK(host_manager != nullptr);
  if (!host_manager->prefix_cache_enabled()) {
    done(std::move(request));
    return;
  }

  auto completion = prefetch_transfers_.track();
  const size_t target_tokens =
      PrefetchTask::compute_target_tokens(*host_manager, opts, *sequence);
  host_manager->allocate_shared_for_sequence(sequence,
                                             sequence->host_kv_state());
  const size_t base_tokens = sequence->host_kv_state().prefix_cached_tokens();
  VLOG(1) << "[HostCache][PrefetchHit] request_id=" << request->request_id()
          << " dp_rank=" << dp_rank << " host_hit_tokens=" << base_tokens;
  if (base_tokens >= target_tokens) {
    pool_->apply_host_swa_prefix_replay_cursor(static_cast<size_t>(dp_rank),
                                               sequence);
    done(std::move(request));
    completion.reset();
    return;
  }

  PrefetchTask::start(
      engine_,
      host_manager,
      opts,
      dp_rank,
      base_tokens,
      target_tokens,
      std::move(request),
      [this,
       dp_rank = static_cast<size_t>(dp_rank),
       completion = std::move(completion),
       done = std::move(done)](std::shared_ptr<Request> completed) mutable {
        if (completed != nullptr && !completed->sequences().empty()) {
          CHECK(completed->sequences().front() != nullptr);
          pool_->apply_host_swa_prefix_replay_cursor(
              dp_rank, completed->sequences().front().get());
        }
        done(std::move(completed));
        completion.reset();
      });
}

std::vector<BlockTransferInfo>
HierarchyCacheCoordinator::build_load_transfer_batch(
    const std::vector<LoadBlockPair>& pairs) {
  std::vector<BlockTransferInfo> transfers;
  for (const LoadBlockPair& pair : pairs) {
    const bool is_split = pair.srcs.size() > 1;
    for (size_t stripe = 0; stripe < pair.srcs.size(); ++stripe) {
      const Block& src = pair.srcs[stripe];
      if (!src.is_valid()) {
        continue;
      }
      BlockTransferInfo info(src.id(),
                             pair.dst.id(),
                             src.get_immutable_hash_value(),
                             TransferType::H2D,
                             pair.block_type);
      info.token_stripe = is_split ? static_cast<int32_t>(stripe) : -1;
      transfers.emplace_back(std::move(info));
    }
  }
  return transfers;
}

void HierarchyCacheCoordinator::dispatch_load_for_dp(size_t dp_rank,
                                                     Batch& batch) {
  std::vector<LoadBlockPair> pairs = pool_->take_pending_load_pairs(dp_rank);
  if (pairs.empty()) {
    return;
  }
  std::vector<BlockTransferInfo> transfers = build_load_transfer_batch(pairs);
  if (transfers.empty()) {
    return;
  }
  std::vector<Block> source_host_blocks;
  std::unordered_set<uint64_t> pinned_keys;
  source_host_blocks.reserve(pairs.size());
  pinned_keys.reserve(pairs.size());
  for (LoadBlockPair& pair : pairs) {
    const uint64_t type_key = static_cast<uint64_t>(pair.block_type) << 32;
    for (Block& src : pair.srcs) {
      if (!src.is_valid()) {
        continue;
      }
      const uint64_t key = type_key | static_cast<uint32_t>(src.id());
      if (pinned_keys.emplace(key).second) {
        source_host_blocks.emplace_back(std::move(src));
      }
    }
  }
  batch.add_inflight_blocks(std::move(source_host_blocks));
  batch.set_batch_id();
  batch.set_host_restore_blocks(std::move(transfers));
}

void HierarchyCacheCoordinator::flush_offload_for_dp(size_t dp_rank) {
  std::vector<OffloadBlockPair> pairs =
      pool_->take_pending_offload_pairs(dp_rank);
  if (pairs.empty()) {
    return;
  }
  OffloadTask task;
  for (OffloadBlockPair& pair : pairs) {
    task.add(std::move(pair));
  }
  CompositeBlockManager* host_manager = pool_->host_manager_for_dp(dp_rank);
  CHECK(host_manager != nullptr);
  auto completion = offload_transfers_.track();
  std::move(task)
      .start(
          *engine_, static_cast<uint32_t>(dp_rank), *host_manager, write_store_)
      .ensure([completion = std::move(completion)]() mutable {
        completion.reset();
      });
}

void HierarchyCacheCoordinator::dispatch_before_step(
    std::vector<Batch>& batches) {
  const size_t num_dp = pool_->dp_size();
  for (size_t dp = 0; dp < num_dp; ++dp) {
    if (dp < batches.size() && !batches[dp].empty()) {
      dispatch_load_for_dp(dp, batches[dp]);
    } else {
      (void)pool_->take_pending_load_pairs(dp);
    }
    flush_offload_for_dp(dp);
  }
}

void HierarchyCacheCoordinator::dispatch_before_step_for_dp(size_t dp_rank,
                                                            Batch& batch) {
  if (!batch.empty()) {
    dispatch_load_for_dp(dp_rank, batch);
  } else {
    (void)pool_->take_pending_load_pairs(dp_rank);
  }
  flush_offload_for_dp(dp_rank);
}

void HierarchyCacheCoordinator::flush_offload() {
  const size_t num_dp = pool_->dp_size();
  for (size_t dp = 0; dp < num_dp; ++dp) {
    (void)pool_->take_pending_load_pairs(dp);
    flush_offload_for_dp(dp);
  }
}

bool HierarchyCacheCoordinator::has_pending_async_block_release() const {
  return offload_transfers_.has_pending() || pool_->has_pending_offload_pairs();
}

}  // namespace xllm
