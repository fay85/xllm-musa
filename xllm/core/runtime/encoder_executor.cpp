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

#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/encoder_host_cache.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

bool collect_unembedded(MMBatchData& data,
                        std::vector<MMDataItem*>& candidates) {
  for (auto& entry : data.mm_data_vec()) {
    if (!entry.hold<MMItemVec>()) {
      candidates.clear();
      return false;
    }
    candidates.reserve(candidates.size() + entry.size());
    for (auto& item : entry.items<MMItemVec>()) {
      if (!item.is_embedded()) {
        candidates.emplace_back(&item);
      }
    }
  }
  return true;
}

}  // namespace

EncoderExecutor::EncoderExecutor(int64_t max_cache_bytes, bool single_rank)
    : single_rank_(single_rank) {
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
  std::vector<MMDataItem*> candidates;
  if (host || driver_only) {
    if (!collect_unembedded(data, candidates)) {
      host = nullptr;
    }
  }
  if (cache != nullptr) {
    EncoderCacheLookupVisitor lookup(cache);
    CHECK(data.foreach (lookup));
  }
  if (!candidates.empty()) {
    auto hits =
        torch::zeros({static_cast<int64_t>(candidates.size())}, torch::kInt32);
    int32_t* mask = hits.data_ptr<int32_t>();
    const auto lookup_host = [&](MMDataItem& item) {
      if (host && !item.is_embedded()) {
        auto value =
            host->lookup(item.state().schedule_data().key, item.type());
        if (value.defined() && value.size(0) == item.state().mm_token_num() &&
            (params.multimodal.encoder_embedding_dim <= 0 ||
             value.size(1) == params.multimodal.encoder_embedding_dim)) {
          item.add(get_embedding_key(item.type()), std::move(value));
        }
      }
      return item.is_embedded();
    };
    if (leader) {
      for (size_t i = 0; i < candidates.size(); ++i) {
        mask[i] = lookup_host(*candidates[i]);
      }
    }
    if (group && group->world_size() > 1) {
      // Only the leader reads Store and publishes hits to shared Host memory.
      auto device_hits = hits.to(group->device());
      group->broadcast(device_hits);
      if (!leader) {
        hits = device_hits.cpu();
        mask = hits.data_ptr<int32_t>();
        if (!driver_only) {
          for (size_t i = 0; i < candidates.size(); ++i) {
            mask[i] = mask[i] && lookup_host(*candidates[i]);
          }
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
    }
    for (size_t i = 0; i < candidates.size(); ++i) {
      auto& item = *candidates[i];
      const std::string key = get_embedding_key(item.type());
      if (!mask[i]) {
        item.mutable_data().erase(key);
        continue;
      }
      if (!item.is_embedded()) {
        // Non-driver E ranks only need to skip this item, not deliver it.
        CHECK(driver_only && !leader);
        item.add(key, torch::Tensor{});
        continue;
      }
      auto embedding = item.get<torch::Tensor>(key).value();
      // VLM gather and E driver delivery both expect device tensors. Copy CPU
      // hits here so the HBM cache can retain them as well.
      if (embedding.is_cpu() && params.multimodal.encoder_device) {
        embedding = embedding.to(*params.multimodal.encoder_device);
        if (cache) {
          embedding =
              cache
                  ->insert_read_only(
                      item.state().schedule_data().key, embedding, item.type())
                  .value_or(embedding);
        }
        item.mutable_data().insert_or_assign(key, std::move(embedding));
      }
    }
  }
  // Only duplicate cold items need a rebuilt encoder batch.
  std::optional<MMBatchData> original;
  ScopeGuard restore([&] {
    if (original) {
      data = std::move(*original);
    }
  });
  std::vector<std::pair<MMDataItem*, size_t>> destinations;
  if ((cache != nullptr || host != nullptr) && single_rank_) {
    std::unordered_map<EncoderCache::Key, size_t, EncoderCache::KeyHash> by_key;
    for (auto& entry : data.mm_data_vec()) {
      if (!entry.hold<MMItemVec>()) {
        destinations.clear();
        break;
      }
      for (auto& item : entry.items<MMItemVec>()) {
        if (item.is_embedded()) {
          continue;
        }
        const EncoderCache::Key key{item.state().schedule_data().key,
                                    item.type()};
        const auto it = by_key.try_emplace(key, by_key.size()).first;
        destinations.emplace_back(&item, it->second);
      }
    }
    if (by_key.size() < destinations.size()) {
      MMItemVec misses;
      misses.reserve(by_key.size());
      uint32_t types = MMType::NONE;
      for (const auto& [item, index] : destinations) {
        if (index == misses.size()) {
          types |= item->type();
          misses.emplace_back(*item);
        }
      }
      original.emplace(std::move(data));
      data = MMBatchData(types, {});
      data.mm_data_vec().emplace_back(types, std::move(misses));
    }
  }

  EncoderInputGatherVisitor inputs;
  CHECK(data.foreach (inputs));
  CHECK(inputs.finish(data));

  MMDict outputs = run_encoder(params);
  candidates.clear();
  if (host && leader) {
    CHECK(collect_unembedded(data, candidates));
  }
  EncoderOutputScatterVisitor scatter(outputs, cache);
  CHECK(data.foreach (scatter));
  CHECK(scatter.finish());
  for (const auto* item : candidates) {
    if (!item->has("audio|ctc_ids")) {
      host->insert(
          item->state().schedule_data().key,
          item->type(),
          item->get<torch::Tensor>(get_embedding_key(item->type())).value());
    }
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
}

}  // namespace xllm
