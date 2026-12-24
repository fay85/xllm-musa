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
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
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

struct StoreReadContext {
  bool probe = false;
  size_t base_tokens = 0;
  size_t target_tokens = 0;
  size_t kv = 0;
  size_t linear = 0;
  size_t swa = 0;
};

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
          << " store_blocks=" << read.kv + read.linear + read.swa
          << " kv_blocks=" << read.kv << " linear_blocks=" << read.linear
          << " swa_blocks=" << read.swa;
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

void record_prefetch_allocate_failure(const Request& request,
                                      int32_t dp_rank,
                                      BlockType block_type,
                                      size_t base_tokens,
                                      size_t target_tokens) {
  MULTI_COUNTER_ADD(
      store_prefetch_allocate_failed_total, block_type_label(block_type), 1);
  LOG(WARNING) << "[StorePrefetch] Host block allocation failed for request_id="
               << request.request_id() << ", dp_rank=" << dp_rank
               << ", block_type=" << block_type_label(block_type)
               << ", base_tokens=" << base_tokens
               << ", target_tokens=" << target_tokens;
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

}  // namespace

class HierarchyCacheCoordinator::PrefetchTask final
    : public std::enable_shared_from_this<
          HierarchyCacheCoordinator::PrefetchTask> {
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

  PrefetchTask(Engine* engine,
               CompositeBlockManager* manager,
               BlockManager* kv,
               int32_t rank,
               size_t base,
               size_t target,
               size_t block_size,
               size_t base_blocks,
               size_t kv_split,
               std::shared_ptr<Request> request,
               HierarchyCacheCoordinator::PrefetchDoneCallback done,
               StorageProbeKeys kv_keys)
      : engine_(engine),
        manager_(manager),
        kv_(kv),
        rank_(rank),
        base_(base),
        target_(target),
        request_(std::move(request)),
        sequence_(request_->sequences().front().get()),
        done_(std::move(done)),
        block_size_(block_size),
        base_blocks_(base_blocks),
        kv_split_(kv_split),
        kv_count_(kv_keys.hash_keys.size()) {
    probe_.keys.emplace(BlockType::KV, std::move(kv_keys));
  }

  void start(const BlockManagerOptions& options) {
    const auto& leaves = manager_->leaf_entries();
    if (has_prefix_leaf(leaves, BlockType::LINEAR)) {
      linear_ = leaves.at(BlockType::LINEAR).leaf.get();
    }
    if (leaves.contains(BlockType::SWA)) {
      swa_ = leaves.at(BlockType::SWA).leaf.get();
    }
    if (linear_ || swa_) {
      build_candidates(options);
      if (probe_.boundaries.empty()) {
        probe_status_ = "skipped";
        summary_.stop_reason = PrefetchStopReason::COMPLETE;
        finish(base_);
        return;
      }
    }
    probe();
  }

 private:
  size_t tokens(size_t count) const {
    return count ? (base_blocks_ + count) * block_size_ : base_;
  }

  bool cancelled() const {
    return request_->finished() || request_->cancelled();
  }

  void build_candidates(const BlockManagerOptions& options) {
    size_t step = prefetch_align_size(manager_->leaf_entries(), options);
    size_t limit = std::min(target_, tokens(kv_count_));
    LeafBlockHashes linear_hashes;
    Slice<XXH3Key> pages;
    if (linear_ != nullptr) {
      const size_t alignment =
          SchedulerConfig::get_instance().resolve_linear_checkpoint_align_size(
              step);
      step = std::lcm(std::lcm(step, alignment),
                      static_cast<size_t>(linear_->block_size()));
      linear_hashes = compute_leaf_block_hashes(*sequence_, *linear_);
      limit =
          std::min(limit, linear_hashes.slice().size() * linear_->block_size());
    }
    if (swa_ != nullptr) {
      pages = sequence_->block_hashes(swa_->block_size(),
                                      swa_->options().num_lookahead_tokens());
      limit = std::min(limit, pages.size() * swa_->block_size());
      CHECK_EQ(step % swa_->block_size(), 0u);
    }
    const size_t first = (base_ / step + 1) * step;
    if (first > limit) {
      return;
    }
    StorageProbeKeys linear_keys;
    for (size_t position = first; position <= limit; position += step) {
      probe_.boundaries.push_back(position / block_size_ - base_blocks_);
      if (linear_ != nullptr) {
        const size_t index = position / linear_->block_size() - 1;
        linear_keys.hash_keys.emplace_back(linear_hashes.slice()[index]);
      }
    }
    if (swa_ != nullptr && linear_ != nullptr) {
      PrefixCacheAdapterIdScope scope(sequence_->adapter_id());
      std::vector<Block> shared =
          linear_->allocate_shared(sequence_->hash_tokens(),
                                   /*existed_shared_blocks=*/{},
                                   sequence_->mm_data(),
                                   linear_hashes.slice());
      for (size_t count = probe_.boundaries.size(); count > 0; --count) {
        const size_t index =
            tokens(probe_.boundaries[count - 1]) / linear_->block_size() - 1;
        if (index < shared.size() && shared[index].is_valid()) {
          pinned_linear_ = std::move(shared[index]);
          linear_keys.pinned.assign(probe_.boundaries.size(), 0);
          linear_keys.pinned[count - 1] = 1;
          break;
        }
      }
    }
    if (linear_ != nullptr) {
      probe_.keys.emplace(BlockType::LINEAR, std::move(linear_keys));
    }
    if (swa_ == nullptr) {
      return;
    }
    probe_.swa_width = options.swa_blocks_per_seq();
    probe_.swa_stride = step / swa_->block_size();
    const size_t first_end = first / swa_->block_size();
    const size_t last_end =
        tokens(probe_.boundaries.back()) / swa_->block_size();
    const auto existing = sequence_->host_kv_state().blocks(BlockType::SWA);
    const size_t slot_count = last_end + probe_.swa_width - first_end;
    StorageProbeKeys swa_keys;
    swa_keys.hash_keys.reserve(slot_count);
    swa_keys.pinned.reserve(slot_count);
    for (size_t slot = first_end; slot < last_end + probe_.swa_width; ++slot) {
      const bool padding = slot < probe_.swa_width;
      const size_t index = padding ? 0 : slot - probe_.swa_width;
      swa_keys.hash_keys.emplace_back(pages[index]);
      swa_keys.pinned.push_back(
          padding || (index < existing.size() && existing[index].is_valid()));
    }
    probe_.keys.emplace(BlockType::SWA, std::move(swa_keys));
  }

  void probe() {
    if (cancelled()) {
      probe_status_ = "cancelled";
      summary_.stop_reason = PrefetchStopReason::CANCELLED;
      finish(base_);
      return;
    }
    log_store_start(*request_,
                    rank_,
                    {.probe = true,
                     .base_tokens = base_,
                     .target_tokens = tokens(kv_count_),
                     .kv = kv_count_,
                     .linear = probe_.block_count(BlockType::LINEAR),
                     .swa = probe_.block_count(BlockType::SWA)});
    probe_timer_.reset();
    engine_->probe_from_storage(rank_, probe_)
        .via(&folly::InlineExecutor::instance())
        .thenTry(
            [self = shared_from_this()](folly::Try<StorageProbeResult> result) {
              self->on_probe_done(std::move(result));
            });
  }

  std::optional<size_t> select_prefix(const StorageProbeResult& result) {
    const auto kv_it = result.hits.find(BlockType::KV);
    if (kv_it == result.hits.end() || kv_it->second.size() != kv_count_) {
      return std::nullopt;
    }
    const std::vector<uint8_t>& kv_hits = kv_it->second;
    const size_t prefix = static_cast<size_t>(
        std::find(kv_hits.begin(), kv_hits.end(), 0) - kv_hits.begin());
    probe_kv_hit_ = prefix;
    const auto& boundaries = probe_.boundaries;
    if (boundaries.empty()) {
      return prefix;
    }
    const std::vector<uint8_t>* linear_hits = nullptr;
    if (linear_ != nullptr) {
      const auto it = result.hits.find(BlockType::LINEAR);
      if (it == result.hits.end() ||
          it->second.size() != probe_.block_count(BlockType::LINEAR)) {
        return std::nullopt;
      }
      linear_hits = &it->second;
      size_t linear_hit_count = 0;
      for (size_t i = 0; i < linear_hits->size(); ++i) {
        if (probe_.is_pinned(BlockType::LINEAR, i) || (*linear_hits)[i] != 0) {
          ++linear_hit_count;
        }
      }
      probe_linear_hit_ = linear_hit_count;
    }
    const std::vector<uint8_t>* swa_hits = nullptr;
    if (swa_ != nullptr) {
      const auto it = result.hits.find(BlockType::SWA);
      if (it == result.hits.end() ||
          it->second.size() != probe_.block_count(BlockType::SWA)) {
        return std::nullopt;
      }
      swa_hits = &it->second;
      size_t swa_hit_count = 0;
      for (size_t i = 0; i < swa_hits->size(); ++i) {
        if (probe_.is_pinned(BlockType::SWA, i) || (*swa_hits)[i] != 0) {
          ++swa_hit_count;
        }
      }
      probe_swa_hit_ = swa_hit_count;
    }
    for (size_t count = boundaries.size(); count > 0; --count) {
      const size_t index = count - 1;
      if (boundaries[index] > prefix) {
        continue;
      }
      if (linear_hits != nullptr &&
          !probe_.is_pinned(BlockType::LINEAR, index) &&
          (*linear_hits)[index] == 0) {
        continue;
      }
      if (swa_hits != nullptr) {
        const size_t swa_begin = index * probe_.swa_stride;
        bool window_ready = true;
        for (size_t page = 0; page < probe_.swa_width; ++page) {
          if (!probe_.is_pinned(BlockType::SWA, swa_begin + page) &&
              (*swa_hits)[swa_begin + page] == 0) {
            window_ready = false;
            break;
          }
        }
        if (!window_ready) {
          continue;
        }
      }
      return boundaries[index];
    }
    return 0;
  }

  void on_probe_done(folly::Try<StorageProbeResult> reply) {
    probe_rpc_ms_ = probe_timer_.elapsed_milliseconds();
    if (cancelled()) {
      probe_status_ = "cancelled";
      summary_.stop_reason = PrefetchStopReason::CANCELLED;
      finish(base_);
      return;
    }
    if (!reply.hasValue()) {
      probe_status_ = "failed";
      summary_.stop_reason = PrefetchStopReason::WORKER_FAILED;
      if (reply.hasException()) {
        COUNTER_ADD(store_prefetch_probe_failed_total, 1);
        LOG(WARNING) << "Store probe failed for " << request_->request_id()
                     << ": " << reply.exception().what();
      }
      finish(base_);
      return;
    }
    const std::optional<size_t> selected = select_prefix(reply.value());
    if (!selected.has_value()) {
      probe_status_ = "invalid";
      summary_.stop_reason = PrefetchStopReason::WORKER_FAILED;
      COUNTER_ADD(store_prefetch_probe_failed_total, 1);
      LOG(WARNING) << "Store probe returned invalid result for "
                   << request_->request_id();
      finish(base_);
      return;
    }
    selected_ = *selected;
    if (selected_ == 0) {
      probe_status_ = "miss";
      summary_.stop_reason = PrefetchStopReason::MISS;
      finish(base_);
      return;
    }
    probe_status_ = "hit";
    PrefixCacheAdapterIdScope scope(sequence_->adapter_id());
    auto read = std::make_shared<StoragePrefetchRequest>();
    read->request_id = request_->request_id();
    if (!allocate_and_build_read(*read)) {
      summary_.stop_reason = PrefetchStopReason::ALLOC_FAILED;
      finish(base_);
      return;
    }
    if (cancelled()) {
      summary_.stop_reason = PrefetchStopReason::CANCELLED;
      finish(base_);
      return;
    }
    prefetch(std::move(read));
  }

  bool allocate_and_build_read(StoragePrefetchRequest& read) {
    const size_t position = tokens(selected_);
    auto& state = sequence_->host_kv_state();
    auto append = [&](BlockType type, const Block& block, int32_t stripe = -1) {
      BlockTransferInfo info(/*src_id=*/-1,
                             block.id(),
                             block.get_immutable_hash_value(),
                             TransferType::G2H,
                             type);
      info.token_stripe = stripe;
      read.blocks.emplace_back(std::move(info));
    };

    if (!kv_->allocate_for_prefetch(sequence_, position)) {
      record_prefetch_allocate_failure(
          *request_, rank_, BlockType::KV, base_, position);
      return false;
    }
    const Slice<Block> kv_blocks = state.blocks(BlockType::KV);
    CHECK_GE(kv_blocks.size(), base_blocks_ + selected_);
    read.blocks.reserve(selected_ + (linear_ != nullptr ? 1u : 0u) +
                        probe_.swa_width);
    for (size_t offset = 0; offset < selected_; ++offset) {
      const size_t block_index = base_blocks_ + offset;
      CHECK(kv_blocks[block_index].is_valid());
      const int32_t stripe =
          kv_split_ > 1 ? static_cast<int32_t>(block_index % kv_split_) : -1;
      append(BlockType::KV, kv_blocks[block_index], stripe);
    }

    if (linear_ != nullptr) {
      const auto& boundaries = probe_.boundaries;
      const size_t candidate = static_cast<size_t>(
          std::lower_bound(boundaries.begin(), boundaries.end(), selected_) -
          boundaries.begin());
      CHECK_LT(candidate, boundaries.size());
      CHECK_EQ(boundaries[candidate], selected_);
      if (!probe_.is_pinned(BlockType::LINEAR, candidate)) {
        pinned_linear_ = Block();
        const size_t checkpoint_index = position / linear_->block_size() - 1;
        const LeafBlockHashes linear_hashes =
            compute_leaf_block_hashes(*sequence_, *linear_);
        std::vector<Block> shared =
            linear_->allocate_shared(sequence_->hash_tokens(),
                                     /*existed_shared_blocks=*/{},
                                     sequence_->mm_data(),
                                     linear_hashes.slice());
        if (checkpoint_index < shared.size() &&
            shared[checkpoint_index].is_valid()) {
          pinned_linear_ = std::move(shared[checkpoint_index]);
        } else {
          if (!linear_->allocate_for_prefetch(sequence_, position)) {
            record_prefetch_allocate_failure(
                *request_, rank_, BlockType::LINEAR, base_, position);
            return false;
          }
          allocated_linear_ = true;
          append(BlockType::LINEAR,
                 state.blocks(BlockType::LINEAR)[checkpoint_index]);
        }
      }
    }
    if (swa_ != nullptr) {
      const size_t end = position / swa_->block_size();
      const size_t begin = end - swa_tail_blocks(end, probe_.swa_width);
      const Slice<Block> existing = state.blocks(BlockType::SWA);
      std::vector<size_t> missing;
      missing.reserve(end - begin);
      for (size_t index = begin; index < end; ++index) {
        if (index >= existing.size() || !existing[index].is_valid()) {
          missing.push_back(index);
        }
      }
      if (!swa_->allocate_for_prefetch(sequence_, position)) {
        record_prefetch_allocate_failure(
            *request_, rank_, BlockType::SWA, base_, position);
        return false;
      }
      allocated_swa_ = true;
      const Slice<Block> pages = state.blocks(BlockType::SWA);
      for (const size_t index : missing) {
        append(BlockType::SWA, pages[index]);
      }
    }
    return true;
  }

  void prefetch(std::shared_ptr<StoragePrefetchRequest> read) {
    expected_ = read->blocks.size();
    CHECK(read->valid());
    log_store_start(*request_,
                    rank_,
                    {.base_tokens = base_,
                     .target_tokens = tokens(selected_),
                     .kv = selected_,
                     .linear = static_cast<size_t>(allocated_linear_),
                     .swa = expected_ - selected_ - allocated_linear_});
    get_timer_.reset();
    engine_->prefetch_from_storage(
        rank_,
        std::move(read),
        [self = shared_from_this()](PrefetchSummary summary) {
          self->on_prefetch_done(std::move(summary));
        });
  }

  void on_prefetch_done(PrefetchSummary summary) {
    prefetch_ms_ = get_timer_.elapsed_milliseconds();
    CHECK(!summary.unconfirmed_writes)
        << "G2H completion unknown for request " << request_->request_id();
    summary_ = std::move(summary);
    fetched_ = std::min(summary_.prefix, selected_);
    const bool complete = summary_.prefix == expected_;
    finish(probe_.boundaries.empty() || complete ? tokens(fetched_) : base_);
  }

  void finish(size_t accepted) {
    const bool publish = !cancelled();
    PrefixCacheAdapterIdScope scope(sequence_->adapter_id());
    if (publish) {
      if (allocated_swa_) {
        swa_->trim_prefetch_blocks(sequence_, accepted);
      }
      if (allocated_linear_) {
        linear_->trim_prefetch_blocks(sequence_, accepted);
      } else if (accepted > base_ && pinned_linear_.is_valid()) {
        sequence_->host_kv_state().replace_composite_blocks(
            BlockType::LINEAR, {std::move(pinned_linear_)}, 0);
      }
    }
    if (!publish) {
      summary_.stop_reason = PrefetchStopReason::CANCELLED;
    }
    summary_.latency_ms = timer_.elapsed_milliseconds();
    const size_t fetched_tokens =
        publish ? accepted - std::min(accepted, base_) : 0;
    request_->record_store_prefetch(fetched_tokens, summary_.latency_ms);
    if (expected_) {
      record_store_prefetch_master_metrics(sequence_->num_prompt_tokens(),
                                           base_,
                                           target_,
                                           fetched_tokens,
                                           summary_.latency_ms,
                                           summary_.stop_reason);
    }
    if (util::store_prefetch_stats_enabled()) {
      StorePrefetchLogInfo info;
      info.request_id = request_->request_id();
      info.dp_rank = rank_;
      info.prompt_tokens = sequence_->num_prompt_tokens();
      info.target_tokens = target_;
      info.host_hit_tokens = base_;
      info.store_hit_tokens = fetched_tokens;
      info.probe_status = probe_status_;
      info.probe_kv_hit = probe_kv_hit_;
      info.probe_kv_total = kv_count_;
      info.has_linear = linear_ != nullptr;
      info.probe_linear_hit = probe_linear_hit_;
      info.probe_linear_total = probe_.block_count(BlockType::LINEAR);
      info.has_swa = swa_ != nullptr;
      info.probe_swa_hit = probe_swa_hit_;
      info.probe_swa_total = probe_.block_count(BlockType::SWA);
      info.probe_selected_blocks = selected_;
      info.probe_rpc_ms = probe_rpc_ms_;
      info.get_expected_blocks = expected_;
      info.get_prefix_blocks = summary_.prefix;
      info.prefetch_ms = prefetch_ms_;
      info.total_ms = summary_.latency_ms;
      info.stop_reason = summary_.stop_reason;
      info.worker_stats = summary_.worker_stats;
      info.worker_count = summary_.worker_count;
      if (!publish) {
        log_store_prefetch_summary(info, /*hbm_hit_tokens=*/0);
      } else {
        sequence_->set_store_prefetch_log_info(std::move(info));
      }
    }
    finalize_kv_and_commit(
        sequence_, manager_, tokens(fetched_), accepted, publish);
    done_(std::move(request_));
  }

  Engine* engine_;
  CompositeBlockManager* manager_;
  BlockManager* kv_;
  int32_t rank_;
  size_t base_;
  size_t target_;
  std::shared_ptr<Request> request_;
  Sequence* sequence_;
  HierarchyCacheCoordinator::PrefetchDoneCallback done_;
  size_t block_size_;
  size_t base_blocks_;
  size_t kv_split_;
  size_t kv_count_;
  BlockManager* linear_ = nullptr;
  BlockManager* swa_ = nullptr;
  Block pinned_linear_;
  StorageProbeRequest probe_;
  size_t selected_ = 0;
  size_t fetched_ = 0;
  size_t expected_ = 0;
  bool allocated_linear_ = false;
  bool allocated_swa_ = false;
  std::string probe_status_ = "skipped";
  size_t probe_kv_hit_ = 0;
  size_t probe_linear_hit_ = 0;
  size_t probe_swa_hit_ = 0;
  double probe_rpc_ms_ = 0.0;
  double prefetch_ms_ = 0.0;
  PrefetchSummary summary_;
  Timer timer_;
  Timer probe_timer_;
  Timer get_timer_;
};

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
  if (has_prefix_leaf(host_leaves, BlockType::KV)) {
    BlockManager* kv = host_leaves.at(BlockType::KV).leaf.get();
    const size_t block_size = kv->block_size();
    CHECK_GT(block_size, 0u);
    const size_t unit_size = options.kv_block_size() > 0
                                 ? static_cast<size_t>(options.kv_block_size())
                                 : block_size;
    CHECK_EQ(unit_size % block_size, 0u);
    const size_t kv_split = unit_size / block_size;
    const size_t base_blocks = base_tokens / block_size;
    const Slice<XXH3Key> kv_hashes =
        sequence->block_hashes(static_cast<uint32_t>(block_size),
                               kv->options().num_lookahead_tokens());
    const size_t target_blocks =
        std::min(target_tokens / block_size, kv_hashes.size());
    if (target_blocks > base_blocks) {
      CHECK(engine != nullptr);
      StorageProbeKeys kv_keys;
      kv_keys.hash_keys.assign(kv_hashes.begin() + base_blocks,
                               kv_hashes.begin() + target_blocks);
      std::make_shared<PrefetchTask>(engine,
                                     host_manager,
                                     kv,
                                     dp_rank,
                                     base_tokens,
                                     target_tokens,
                                     block_size,
                                     base_blocks,
                                     kv_split,
                                     std::move(request),
                                     std::move(done),
                                     std::move(kv_keys))
          ->start(options);
      return;
    }
  }
  if (util::store_prefetch_stats_enabled()) {
    StorePrefetchLogInfo info;
    info.request_id = request->request_id();
    info.dp_rank = dp_rank;
    info.prompt_tokens = sequence->num_prompt_tokens();
    info.target_tokens = target_tokens;
    info.host_hit_tokens = base_tokens;
    info.store_hit_tokens = 0;
    info.probe_status = "skipped";
    info.stop_reason = PrefetchStopReason::COMPLETE;
    sequence->set_store_prefetch_log_info(std::move(info));
  }
  finalize_kv_and_commit(
      sequence, host_manager, base_tokens, base_tokens, true);
  done(std::move(request));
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
    if (util::store_prefetch_stats_enabled()) {
      StorePrefetchLogInfo info;
      info.request_id = request->request_id();
      info.dp_rank = dp_rank;
      info.prompt_tokens = sequence->num_prompt_tokens();
      info.target_tokens = target_tokens;
      info.host_hit_tokens = base_tokens;
      info.store_hit_tokens = 0;
      info.probe_status = "skipped";
      info.stop_reason = PrefetchStopReason::COMPLETE;
      sequence->set_store_prefetch_log_info(std::move(info));
    }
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
