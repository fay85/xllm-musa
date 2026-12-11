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

#include "core/framework/multimodal/mm_visitor.h"
#include "core/util/scope_guard.h"

namespace xllm {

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
  EncoderCache* cache =
      !params.meta.is_graph_warmup && !data.has("audio_in_video_mask")
          ? cache_.get()
          : nullptr;
  if (cache != nullptr) {
    EncoderCacheLookupVisitor lookup(cache);
    CHECK(data.foreach (lookup));
  }
  // Only duplicate cold items need a rebuilt encoder batch.
  std::optional<MMBatchData> original;
  ScopeGuard restore([&] {
    if (original) {
      data = std::move(*original);
    }
  });
  std::vector<std::pair<MMDataItem*, size_t>> destinations;
  if (cache != nullptr && single_rank_) {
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
  EncoderOutputScatterVisitor scatter(outputs, cache);
  CHECK(data.foreach (scatter));
  CHECK(scatter.finish());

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
