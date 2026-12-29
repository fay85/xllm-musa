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

#include "core/runtime/encoder_executor.h"

#include <glog/logging.h>

#include <array>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/instance_name.h"
#include "core/common/metrics.h"
#include "core/framework/embedding_transfer/encoder_host_cache.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/observability/encoder_trace.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/platform/batch_memcpy.h"
#include "core/platform/device.h"
#include "core/util/log_field.h"
#include "core/util/pretty_print.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

void report_device_cache(const EncoderCache& cache,
                         const EncoderCache::Stats& before,
                         int32_t rank) {
  const auto& after = cache.stats();
  const auto count = [](const char* result, uint64_t delta) {
    if (delta > 0) {
      MULTI_COUNTER_ADD_2_LABELS(
          encoder_cache_operations_total, "hbm_insert", result, delta);
    }
  };
  count("inserted", after.inserted - before.inserted);
  count("exists", after.existing - before.existing);
  count("oversized", after.oversized - before.oversized);
  count("no_space", after.no_space - before.no_space);
  if (after.evicted != before.evicted) {
    MULTI_COUNTER_ADD(
        encoder_cache_evictions_total, "hbm", after.evicted - before.evicted);
    MULTI_COUNTER_ADD(encoder_cache_evicted_bytes_total,
                      "hbm",
                      after.evicted_bytes - before.evicted_bytes);
  }
  if (after.oversized != before.oversized ||
      after.no_space != before.no_space) {
    VLOG(2) << "[EncoderCache] op=hbm_insert rank=" << rank
            << " oversized=" << after.oversized - before.oversized
            << " no_space=" << after.no_space - before.no_space
            << " used=" << readable_size(cache.used_bytes());
  }
  if (after.evicted != before.evicted || after.inserted != before.inserted) {
    const std::string label = std::to_string(rank);
    MULTI_GAUGE_SET(encoder_cache_hbm_used_bytes, label, cache.used_bytes());
    MULTI_GAUGE_SET(encoder_cache_hbm_entries, label, cache.entries());
  }
}

bool collect_unembedded(MMBatchData& data,
                        std::vector<MMDataItem*>& candidates,
                        bool count_embedded = false,
                        bool* traced = nullptr) {
  for (auto& entry : data.mm_data_vec()) {
    if (!entry.hold<MMItemVec>()) {
      candidates.clear();
      return false;
    }
    candidates.reserve(candidates.size() + entry.size());
    for (auto& item : entry.items<MMItemVec>()) {
      if (traced && item.state().trace.level) {
        *traced = true;
      }
      if (!item.is_embedded()) {
        candidates.emplace_back(&item);
      } else if (count_embedded) {
        MULTI_COUNTER_ADD(encoder_cache_bypass_total, "embedded", 1);
      }
    }
  }
  return true;
}

// Keep collectives and reports indexed by original item. Only physical
// cache operations and encoder inputs use the representative index.
class EncoderMissPlan {
 public:
  void build(const std::vector<MMDataItem*>& items) {
    primary_.clear();
    size_t first = items.size();
    std::unordered_map<EncoderCache::Key, size_t, EncoderCache::KeyHash> seen;
    const auto add = [&](size_t i) {
      const auto& item = *items[i];
      return seen
          .try_emplace(
              EncoderCache::Key{item.state().schedule_data().key, item.type()},
              i)
          .first->second;
    };
    for (size_t i = 0; i < items.size(); ++i) {
      if (items[i]->is_embedded()) {
        continue;
      }
      if (first == items.size()) {
        first = i;
        continue;
      }
      if (seen.empty()) {
        add(first);
      }
      const auto source = add(i);
      if (source != i) {
        if (primary_.empty()) {
          primary_.resize(items.size(), items.size());
        }
        primary_[i] = source;
      }
    }
  }

  size_t source(size_t i) const {
    return primary_.empty() || primary_[i] == primary_.size() ? i : primary_[i];
  }

  bool has_duplicates() const { return !primary_.empty(); }

 private:
  std::vector<size_t> primary_;
};

// Decisions refer to the original items, even when cold duplicates are
// temporarily replaced by a smaller batch. Only the owner exports results.
class EncoderReports {
 public:
  using Item = proto::EncoderItemTrace;
  using Tier = proto::EncoderTierState;

  void begin(const ModelInputParams& params,
             EncoderCache* cache,
             EncoderHostCache* host) {
    uint32_t row = 0;
    for (auto& entry : params.multimodal.mm_data.mm_data_vec()) {
      if (!entry.hold<MMItemVec>()) {
        continue;
      }
      for (auto& item : entry.items<MMItemVec>()) {
        const auto& state = item.state();
        if (!state.trace.level) {
          continue;
        }
        uint32_t slot =
            params.multimodal.independent_encoder ? row : state.seq_index();
        auto& report = reports_[slot];
        report.set_sequence_slot(slot);
        report.set_dispatch_id(params.meta.batch_id);
        if (state.trace.level < 2) {
          continue;
        }
        auto* d = report.add_decisions();
        items_[&item] = d;
        d->set_item_index(state.trace.index);
        d->set_modality(item.type().to_string().value_or("unknown"));
        d->set_mm_tokens(state.mm_token_num());
        if (params.meta.batch_id) {
          d->set_batch_id(params.meta.batch_id);
        }
        const auto hash = InstanceName::name()->get_name_hash();
        if (!hash.empty()) {
          d->set_producer_id(
              (params.multimodal.independent_encoder ? "encoder:" : "worker:") +
              hash);
        }
        auto* tiers = d->mutable_tiers();
        tiers->set_hbm(cache ? Tier::ON : Tier::OFF);
        tiers->set_host(host ? Tier::ON : Tier::OFF);
        tiers->set_store(host && host->store_enabled() ? Tier::ON : Tier::OFF);
        tiers->set_store_io(host && host->store_io_enabled() ? Tier::ON
                                                             : Tier::OFF);
        if (item.is_embedded()) {
          d->set_source(Item::PROVIDED);
          d->set_action(Item::PASSTHROUGH);
          d->set_reason("provided");
        }
      }
      ++row;
    }
  }

  Item* get(const MMDataItem& item) const {
    if (items_.empty()) {
      return nullptr;
    }
    const auto it = items_.find(&item);
    return it == items_.end() ? nullptr : it->second;
  }
  void alias(const MMDataItem& copy, const MMDataItem& original) {
    if (auto* d = get(original)) {
      items_[&copy] = d;
    }
  }

  void decision(MMDataItem& item,
                const EncoderHostCache::LookupInfo& lookup,
                bool enabled,
                bool use_cache) {
    auto* d = get(item);
    if (!d) {
      return;
    }
    const std::string_view store = lookup.store;
    if (item.is_embedded()) {
      d->set_source(store == "hit"                           ? Item::STORE
                    : std::string_view(lookup.host) == "hit" ? Item::HOST
                                                             : Item::HBM);
      d->set_action(Item::REUSED);
    } else {
      d->set_source(enabled ? Item::COLD : Item::BYPASS);
      d->set_action(Item::COMPUTED);
      if (!enabled) {
        d->set_reason(use_cache ? "disabled" : "audio_in_video");
      } else if (!d->has_reason()) {
        if (store != "skipped" && store != "miss" && store != "hit") {
          d->set_reason("store_error");
        } else if (std::string_view(lookup.host) == "invalid") {
          d->set_reason("invalid");
        }
      }
    }
  }
  void finish(const ModelInputParams& params, EncoderClock::time_point start) {
    if (reports_.empty()) {
      return;
    }
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        EncoderClock::now() - start)
                        .count();
    for (auto [item, d] : items_) {
      if (!item->is_embedded()) {
        continue;
      }
      const auto tensor =
          item->get<torch::Tensor>(get_embedding_key(item->type()));
      if (tensor && tensor->defined()) {
        d->set_embedding_bytes(tensor->nbytes());
        d->set_embedding_dtype(c10::toString(tensor->scalar_type()));
      }
    }
    for (auto& [slot, report] : reports_) {
      report.set_executor_us(us);
      params.multimodal.encoder_traces.emplace_back(report.SerializeAsString());
    }
  }

 private:
  std::unordered_map<uint32_t, proto::EncoderWorkerTrace> reports_;
  std::unordered_map<const MMDataItem*, Item*> items_;
};

// A rank can reject the first occurrence (shape or consensus) but accept
// another. Pick the first surviving CPU hit for each physical transfer.
void upload_hits(const std::vector<MMDataItem*>& items,
                 const std::vector<size_t>& hits,
                 const std::vector<const EncoderHostCache::PageView*>& pending,
                 const EncoderMissPlan& plan,
                 const torch::Device& device,
                 EncoderCache* cache,
                 const EncoderReports& reports) {
  std::vector<size_t> first;
  if (plan.has_duplicates()) {
    first.resize(items.size(), items.size());
  }
  std::vector<size_t> uploads;
  for (auto i : hits) {
    if (!first.empty()) {
      auto& index = first[plan.source(i)];
      if (index != items.size()) {
        continue;
      }
      index = i;
    }
    uploads.push_back(i);
  }
  const auto start = EncoderClock::now();
  const Device target(device);
  auto copier = create_batch_memcpy(target);
  auto stream = target.current_stream();
  std::vector<torch::Tensor> results, sources, destinations;
  results.reserve(uploads.size());
  size_t bytes = 0;
  for (auto i : uploads) {
    const auto& view = *pending[i];
    auto& output = results.emplace_back(torch::empty(
        {view.rows, view.cols}, view.ranges.front().options().device(device)));
    bytes += output.nbytes();
    auto flat = output.flatten();
    int64_t offset = 0;
    for (const auto& range : view.ranges) {
      sources.push_back(range);
      destinations.push_back(flat.narrow(0, offset, range.numel()));
      offset += range.numel();
    }
    CHECK_EQ(offset, output.numel());
  }
  // Match KV Host transfer. Page views protect the sources through completion.
  if (copier && copier->submit_h2d(sources, destinations, stream.get())) {
    CHECK_EQ(stream->synchronize(), 0) << "Encoder H2D failed";
  } else {
    // A failed batch has drained. Overwrite every destination before exposing
    // it.
    if (copier) {
      MULTI_COUNTER_ADD(encoder_cache_fallback_total, "h2d", 1);
      LOG_EVERY_N(WARNING, 100) << "[EncoderCache] op=h2d result=batch_failed";
    }
    for (size_t i = 0; i < sources.size(); ++i) {
      destinations[i].copy_(sources[i]);
    }
  }

  // One wait per batch. Attribute its duration once and count each copy's
  // bytes only on the physical owner, never on an alias.
  const auto elapsed = record_encoder_operation("h2d", "ok", start, bytes);
  if (uploads.size() > 1) {
    MULTI_COUNTER_ADD_2_LABELS(
        encoder_cache_operations_total, "h2d", "ok", uploads.size() - 1);
  }
  for (size_t j = 0; j < uploads.size(); ++j) {
    auto& item = *items[uploads[j]];
    auto& embedding = results[j];
    auto* trace = reports.get(item);
    trace_encoder_op(trace,
                     "h2d",
                     "ok",
                     j == 0 ? std::optional<uint64_t>(elapsed) : std::nullopt,
                     embedding.nbytes());
    if (cache) {
      embedding = cache
                      ->insert_read_only(item.state().schedule_data().key,
                                         embedding,
                                         item.type(),
                                         trace)
                      .value_or(embedding);
    }
    item.mutable_data().insert_or_assign(get_embedding_key(item.type()),
                                         std::move(embedding));
  }
  if (!first.empty()) {
    for (auto i : hits) {
      const auto source = first[plan.source(i)];
      if (i != source) {
        auto key = get_embedding_key(items[i]->type());
        items[i]->mutable_data().insert_or_assign(
            key, items[source]->get<torch::Tensor>(key).value());
      }
    }
  }
}

// Count logical decisions locally, then update bvar once per populated
// source/modality pair. Physical lookups can also happen on followers.
class EncoderBatchStats final {
 public:
  void record(const ModelInputParams& params,
              const MMDataItem& item,
              size_t index,
              const EncoderHostCache::LookupInfo& lookup) {
    Source* source = &cold_;
    if (item.is_embedded()) {
      if (std::string_view(lookup.store) == "hit") {
        source = &store_;
      } else if (std::string_view(lookup.host) == "hit") {
        source = &host_;
      } else {
        source = &hbm_;
      }
    }
    source->add(item);
    if (!VLOG_IS_ON(2)) {
      return;
    }
    const bool independent = params.multimodal.independent_encoder;
    const auto& ids = independent ? params.embedding.request_ids
                                  : params.embedding.sequence_attach_ids;
    const size_t seq =
        independent ? index : static_cast<size_t>(item.state().seq_index());
    const bool identified = seq < ids.size();
    const auto& position = item.state().mm_item_index();
    VLOG(2) << "[EncoderCache][Item] batch_id=" << params.meta.batch_id
            << (independent ? " request_uid=" : " attach_id=")
            << (identified ? encode_log_field(ids[seq]) : "unknown")
            << " mm_item_index="
            << (position ? std::to_string(*position) : "unknown")
            << " modality=" << item.type().to_string().value_or("unknown")
            << " rows=" << item.state().mm_token_num()
            << " host=" << lookup.host << " store=" << lookup.store
            << " store_us=" << lookup.store_us << " source=" << source->name;
  }

  // Use existing blocking copies as timing boundaries for single items.
  void record_ready(const MMDataItem& item,
                    const char* operation,
                    EncoderClock::duration duration) {
    const auto us =
        std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
    MULTI_HISTOGRAM_OBSERVE(encoder_cache_latency_microseconds, operation, us);
    if (VLOG_IS_ON(1)) {
      const auto embedding =
          item.get<torch::Tensor>(get_embedding_key(item.type())).value();
      ready_ = std::string(" op=") + operation +
               " elapsed_us=" + std::to_string(us) +
               " modality=" + item.type().to_string().value_or("unknown") +
               " rows=" + std::to_string(item.state().mm_token_num()) +
               " embedding=" + readable_size(embedding.nbytes());
    }
  }

  void finish(const ModelInputParams& params,
              int64_t computed,
              int64_t computed_tokens,
              size_t dedup,
              size_t dedup_tokens,
              int64_t host_us) const {
    const size_t reused = hbm_.report() + host_.report() + store_.report();
    const size_t eligible = reused + cold_.report();
    if (eligible > 0) {
      record_encoder_token_hits(eligible, reused);
    }
    if (computed > 0) {
      COUNTER_ADD(encoder_compute_items_total, computed);
      COUNTER_ADD(encoder_compute_mm_tokens_total, computed_tokens);
      MULTI_HISTOGRAM_OBSERVE(
          encoder_cache_latency_microseconds, "encode_host_batch", host_us);
    }
    if (dedup > 0) {
      COUNTER_ADD(encoder_batch_dedup_items_total, dedup);
      COUNTER_ADD(encoder_batch_dedup_mm_tokens_total, dedup_tokens);
    }
    if (eligible == 0 && computed == 0) {
      return;
    }
    VLOG(1) << "[EncoderCache][Batch] batch_id=" << params.meta.batch_id
            << " mode="
            << (params.multimodal.independent_encoder ? "epd" : "colocated")
            << " rank=" << params.multimodal.encoder_rank
            << " hbm=" << hbm_.items << " host=" << host_.items
            << " store=" << store_.items << " cold=" << cold_.items
            << " dedup=" << dedup << " computed=" << computed
            << " reused_tokens=" << reused << " eligible_tokens=" << eligible
            << " computed_tokens=" << computed_tokens
            << " dedup_tokens=" << dedup_tokens
            << " encode_host_us=" << (computed > 0 ? host_us : 0) << ready_;
  }

 private:
  struct Counts {
    size_t items = 0;
    size_t tokens = 0;
  };

  struct Source {
    const char* name;
    size_t items = 0;
    // MMType values are bit flags. Only individual media are encoded.
    std::array<Counts, MMType::AUDIO + 1> counts{};

    void add(const MMDataItem& item) {
      auto& count = counts.at(item.type());
      ++items;
      ++count.items;
      count.tokens += item.state().mm_token_num();
    }

    size_t report() const {
      size_t tokens = 0;
      for (MMType type : {MMType::IMAGE, MMType::VIDEO, MMType::AUDIO}) {
        const auto& count = counts[type];
        if (count.items == 0) {
          continue;
        }
        const auto modality = type.to_string().value();
        MULTI_COUNTER_ADD_2_LABELS(
            encoder_cache_items_total, name, modality, count.items);
        MULTI_COUNTER_ADD_2_LABELS(
            encoder_cache_mm_tokens_total, name, modality, count.tokens);
        tokens += count.tokens;
      }
      return tokens;
    }
  };

  Source hbm_{"hbm"};
  Source host_{"host"};
  Source store_{"store"};
  Source cold_{"cold"};
  std::string ready_;
};

}  // namespace

EncoderExecutor::EncoderExecutor(int64_t max_cache_bytes,
                                 bool single_rank,
                                 std::unordered_set<MMKey> no_concat_keys)
    : single_rank_(single_rank), no_concat_keys_(std::move(no_concat_keys)) {
  if (max_cache_bytes > 0) {
    cache_ = std::make_unique<EncoderCache>(max_cache_bytes, single_rank);
  }
}

void EncoderExecutor::prepare(const ModelInputParams& params,
                              const EncodeFunction& run_encoder) {
  auto& data = params.multimodal.mm_data;
  if (!data.valid()) {
    return;
  }
  const auto& batch = params.execution_batch;
  CHECK_GT(batch.num_reqs, 0)
      << "multimodal encoder prepare requires execution_batch with logical "
         "requests";
  CHECK_EQ(batch.num_scheduled_tokens.size(),
           static_cast<size_t>(batch.num_reqs))
      << "scheduled token counts do not match logical request count";
  CHECK_EQ(batch.num_computed_tokens.size(),
           static_cast<size_t>(batch.num_reqs))
      << "computed token counts do not match logical request count";
  EncoderEmbeddingGatherVisitor gather(batch.num_computed_tokens,
                                       batch.num_scheduled_tokens);
  encode(params, run_encoder);
  CHECK(data.foreach (gather));
  CHECK(gather.finish(data));
}

void EncoderExecutor::encode(const ModelInputParams& params,
                             const EncodeFunction& run_encoder) {
  auto& data = params.multimodal.mm_data;
  const bool use_cache =
      !params.meta.is_graph_warmup && !data.has("audio_in_video_mask");
  EncoderCache* cache = use_cache ? cache_.get() : nullptr;
  auto* host = use_cache ? params.multimodal.encoder_host_cache : nullptr;
  auto* group = params.multimodal.encoder_group;
  const bool driver_only = use_cache && params.multimodal.encoder_driver_only;
  const bool leader = !group || group->rank() == 0;
  const bool owner = leader && params.multimodal.encoder_metrics_owner &&
                     !params.meta.is_graph_warmup;
  EncoderReports reports;
  const auto executor_start = EncoderClock::now();
  params.multimodal.encoder_traces.clear();
  bool traced = false;
  const auto before = cache ? cache->stats() : EncoderCache::Stats{};
  std::vector<MMDataItem*> candidates;
  if ((cache || host || driver_only || owner) &&
      !collect_unembedded(data, candidates, owner, owner ? &traced : nullptr)) {
    host = nullptr;
  }
  if (traced) {
    reports.begin(params, cache, host);
  }
  EncoderBatchStats stats;
  std::vector<EncoderHostCache::LookupInfo> lookups;
  if (owner && host) {
    lookups.resize(candidates.size());
  }
  if (cache != nullptr) {
    const auto start = EncoderClock::now();
    EncoderCacheLookupVisitor lookup(cache,
                                     params.multimodal.encoder_embedding_dim);
    CHECK(data.foreach (lookup));
    record_encoder_operation("hbm_lookup_batch", "ok", start);
    if (traced) {
      for (const auto* item : candidates) {
        trace_encoder_op(reports.get(*item),
                         "hbm_lookup",
                         item->is_embedded() ? "hit" : "miss");
      }
    }
  }
  if ((host || driver_only) && !candidates.empty()) {
    EncoderMissPlan plan;
    plan.build(candidates);
    auto hits =
        torch::zeros({static_cast<int64_t>(candidates.size())}, torch::kInt32);
    int32_t* mask = hits.data_ptr<int32_t>();
    std::vector<EncoderHostCache::PageView> views;
    std::vector<const EncoderHostCache::PageView*> pending;
    const auto lookup_host = [&] {
      std::vector<EncoderHostCache::Item> requests;
      std::vector<size_t> slots;
      for (size_t i = 0; i < candidates.size(); ++i) {
        auto& item = *candidates[i];
        if (!leader && !mask[i]) {
          continue;
        }
        mask[i] = item.is_embedded();
        if (!host || mask[i]) {
          continue;
        }
        if (slots.empty()) {
          slots.resize(candidates.size(), candidates.size());
        }
        auto& slot = slots[plan.source(i)];
        if (slot == candidates.size()) {
          slot = requests.size();
          requests.push_back({item.state().schedule_data().key,
                              item.type(),
                              reports.get(item),
                              {},
                              owner ? &lookups[i] : nullptr});
        }
        // Only ranks asked to check this position may report a hit.
        mask[i] = -1;
      }
      if (requests.empty()) {
        return;
      }
      views = host->lookup_unique(requests, leader);
      pending.resize(candidates.size(), nullptr);
      for (size_t index = 0; index < candidates.size(); ++index) {
        if (mask[index] != -1) {
          continue;
        }
        auto& item = *candidates[index];
        const size_t slot = slots[plan.source(index)];
        auto& request = requests[slot];
        if (owner && request.info != &lookups[index]) {
          lookups[index] = *request.info;
          lookups[index].store_us = 0;
        }
        const auto& view = views[slot];
        if (!view.ranges.empty() && view.rows == item.state().mm_token_num() &&
            (params.multimodal.encoder_embedding_dim <= 0 ||
             view.cols == params.multimodal.encoder_embedding_dim)) {
          if (params.multimodal.encoder_device &&
              !params.multimodal.encoder_device->is_cpu()) {
            pending[index] = &view;
          } else {
            if (!request.embedding.defined()) {
              request.embedding = view.materialize();
            }
            item.add(get_embedding_key(item.type()), request.embedding);
          }
        } else if (!view.ranges.empty()) {
          MULTI_COUNTER_ADD(encoder_cache_fallback_total, "shape", 1);
          if (auto* d = reports.get(item)) {
            d->set_reason("shape");
            trace_encoder_op(d, "shape", "rejected");
          }
          VLOG(2) << "[EncoderCache] reason=shape batch_id="
                  << params.meta.batch_id
                  << " rank=" << params.multimodal.encoder_rank
                  << " item=" << index << " rows=" << view.rows
                  << " cols=" << view.cols;
        }
        mask[index] = pending[index] || item.is_embedded();
      }
    };
    if (leader) {
      lookup_host();
    }
    if (group && group->world_size() > 1) {
      // Only the leader reads Store and publishes hits to shared Host memory.
      const auto start = EncoderClock::now();
      auto device_hits = hits.to(group->device());
      group->broadcast(device_hits);
      if (!leader) {
        hits = device_hits.cpu();
        mask = hits.data_ptr<int32_t>();
        if (!driver_only) {
          lookup_host();
          device_hits = hits.to(group->device());
        }
      }
      if (!driver_only) {
        // Another DP can evict a hit before a follower reads it. Re-encode on
        // all ranks if any rank no longer has the embedding.
        group->allreduce(device_hits, c10d::ReduceOp::MIN);
        hits = device_hits.cpu();
        mask = hits.data_ptr<int32_t>();
      }
      record_encoder_operation("consensus", "ok", start);
    }
    std::vector<size_t> cpu_hits;
    for (size_t i = 0; i < candidates.size(); ++i) {
      auto& item = *candidates[i];
      const std::string key = get_embedding_key(item.type());
      const bool needs_upload = !pending.empty() && pending[i];
      if (!mask[i]) {
        const bool rejected = needs_upload || item.is_embedded();
        if (owner && rejected) {
          MULTI_COUNTER_ADD(encoder_cache_fallback_total, "consensus", 1);
          if (auto* d = reports.get(item)) {
            d->set_reason("consensus");
            trace_encoder_op(d, "consensus", "rejected");
          }
          VLOG(2) << "[EncoderCache] reason=consensus batch_id="
                  << params.meta.batch_id << " item=" << i;
        }
        item.mutable_data().erase(key);
        continue;
      }
      if (needs_upload) {
        cpu_hits.push_back(i);
      } else if (!item.is_embedded()) {
        // Non-driver E ranks only need to skip this item, not deliver it.
        CHECK(driver_only && !leader);
        item.add(key, torch::Tensor{});
      }
    }
    if (!cpu_hits.empty()) {
      upload_hits(candidates,
                  cpu_hits,
                  pending,
                  plan,
                  *params.multimodal.encoder_device,
                  cache,
                  reports);
    }
  }
  if (lookups.size() == 1 && candidates.front()->is_embedded() &&
      std::string_view(lookups.front().store) == "hit") {
    trace_encoder_op(reports.get(*candidates.front()),
                     "single_store_ready",
                     "ok",
                     std::chrono::duration_cast<std::chrono::microseconds>(
                         EncoderClock::now() - lookups.front().store_start)
                         .count());
    stats.record_ready(*candidates.front(),
                       "single_store_ready",
                       EncoderClock::now() - lookups.front().store_start);
  }
  // Count after rank consensus, before deduplication changes item positions.
  if (owner && !cache && !host && !candidates.empty()) {
    MULTI_COUNTER_ADD(encoder_cache_bypass_total,
                      use_cache ? "disabled" : "audio_in_video",
                      candidates.size());
  }
  if (owner && (cache || host)) {
    const bool aligned =
        !params.multimodal.independent_encoder ||
        params.embedding.request_ids.size() == candidates.size();
    const EncoderHostCache::LookupInfo skipped;
    for (size_t i = 0; i < candidates.size(); ++i) {
      stats.record(params,
                   *candidates[i],
                   aligned ? i : params.embedding.request_ids.size(),
                   lookups.empty() ? skipped : lookups[i]);
    }
  }
  if (traced) {
    for (size_t i = 0; i < candidates.size(); ++i) {
      reports.decision(
          *candidates[i],
          lookups.empty() ? EncoderHostCache::LookupInfo{} : lookups[i],
          cache || host,
          use_cache);
    }
  }
  size_t dedup = 0;
  size_t dedup_tokens = 0;
  // Only duplicate cold items need a rebuilt encoder batch.
  std::optional<MMBatchData> original;
  ScopeGuard restore([&] {
    if (original) {
      data = std::move(*original);
    }
  });
  std::vector<std::pair<MMDataItem*, size_t>> destinations;
  if ((cache || host || driver_only) && (single_rank_ || host || driver_only) &&
      candidates.size() >= 2) {
    struct ColdKey {
      EncoderCache::Key cache_key;
      int32_t tokens;
      bool operator==(const ColdKey& other) const = default;
    };
    struct ColdKeyHash {
      size_t operator()(const ColdKey& key) const noexcept {
        size_t seed = EncoderCache::KeyHash{}(key.cache_key);
        seed ^= std::hash<int32_t>{}(key.tokens) + 0x9e3779b9 + (seed << 6) +
                (seed >> 2);
        return seed;
      }
    };
    MMDataItem* first_cold = nullptr;
    std::unordered_map<ColdKey, size_t, ColdKeyHash> by_key;
    const auto cold_key = [](const MMDataItem& item) {
      return ColdKey{
          {item.state().schedule_data().key, item.type()},
          item.state().mm_token_num(),
      };
    };
    for (auto* item : candidates) {
      if (item->is_embedded()) {
        continue;
      }
      if (!first_cold) {
        first_cold = item;
        continue;
      }
      if (by_key.empty()) {
        by_key.emplace(cold_key(*first_cold), 0);
        destinations.emplace_back(first_cold, 0);
      }
      const auto [it, inserted] =
          by_key.try_emplace(cold_key(*item), by_key.size());
      if (!inserted) {
        ++dedup;
      }
      destinations.emplace_back(item, it->second);
    }
    if (dedup > 0) {
      MMItemVec misses;
      misses.reserve(destinations.size() - dedup);
      uint32_t types = MMType::NONE;
      for (const auto& [item, index] : destinations) {
        if (index == misses.size()) {
          types |= item->type();
          misses.emplace_back(*item);
          reports.alias(misses.back(), *item);
        } else {
          if (auto* d = reports.get(*item)) {
            d->set_action(proto::EncoderItemTrace::DEDUP);
          }
          dedup_tokens += item->state().mm_token_num();
        }
      }
      original.emplace(std::move(data));
      data = MMBatchData(types, {});
      data.mm_data_vec().emplace_back(types, std::move(misses));
    }
  }

  const auto gather_start = EncoderClock::now();
  EncoderInputGatherVisitor inputs(no_concat_keys_);
  CHECK(data.foreach (inputs));
  CHECK(inputs.finish(data));

  const auto start = EncoderClock::now();
  MMDict outputs = run_encoder(params);
  const auto end = EncoderClock::now();
  candidates.clear();
  if (host && leader) {
    CHECK(collect_unembedded(data, candidates));
  }
  EncoderOutputScatterVisitor scatter(outputs, cache);
  if (traced) {
    scatter.trace = [&](const MMDataItem& item) { return reports.get(item); };
  }
  CHECK(data.foreach (scatter));
  CHECK(scatter.finish());
  if (!candidates.empty()) {
    std::vector<EncoderHostCache::Item> inserts;
    EncoderClock::time_point copied;
    const bool sample = lookups.size() == 1 &&
                        std::string_view(lookups.front().store) == "miss";
    for (const auto* item : candidates) {
      if (!item->has("audio|ctc_ids")) {
        inserts.push_back(
            {item->state().schedule_data().key,
             item->type(),
             reports.get(*item),
             item->get<torch::Tensor>(get_embedding_key(item->type())).value(),
             nullptr,
             sample && reports.get(*item) ? &copied : nullptr});
      }
    }
    host->insert_batch(inserts,
                       params.multimodal.encoder_device,
                       sample ? std::optional(gather_start) : std::nullopt);
    const auto* item = candidates.front();
    if (copied != EncoderClock::time_point{}) {
      trace_encoder_op(reports.get(*item),
                       "single_cold_ready",
                       "ok",
                       std::chrono::duration_cast<std::chrono::microseconds>(
                           copied - gather_start)
                           .count());
      stats.record_ready(*item, "single_cold_ready", copied - gather_start);
    }
  }
  if (cache) {
    report_device_cache(*cache, before, params.multimodal.encoder_rank);
  }
  if (owner) {
    const int64_t computed =
        scatter.image_idx + scatter.video_idx + scatter.audio_idx;
    const int64_t host_us =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start)
            .count();
    if (traced && computed == 1) {
      for (auto& entry : data.mm_data_vec()) {
        if (!entry.hold<MMItemVec>()) {
          continue;
        }
        for (auto& item : entry.items<MMItemVec>()) {
          auto* d = reports.get(item);
          if (d && d->action() == proto::EncoderItemTrace::COMPUTED) {
            trace_encoder_op(d, "encode_host_batch", "ok", host_us);
          }
        }
      }
    }
    stats.finish(params,
                 computed,
                 scatter.computed_mm_tokens,
                 dedup,
                 dedup_tokens,
                 host_us);
  }

  if (original) {
    const auto& items = data.mm_data_vec().front().items<MMItemVec>();
    for (const auto& [item, index] : destinations) {
      const auto& encoded = items[index].data();
      for (const auto& [key, unused] : outputs) {
        if (const auto it = encoded.find(key); it != encoded.end()) {
          item->add(key, it->second);
        }
      }
    }
  }
  reports.finish(params, executor_start);
}

}  // namespace xllm
