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

#include "core/framework/multimodal/mm_input.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>

#include "core/common/metrics.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/multimodal/mm_handler.h"
#include "core/util/blocking_counter.h"
#include "core/util/threadpool.h"

namespace xllm {

namespace {

struct ProcessTask {
  size_t content_index = 0;
  size_t input_index = 0;
};

void apply_uuid_key(const MMContent& content, MMInputItem& item) {
  if (content.uuid.has_value()) {
    // Key by caller-supplied uuid so cache hits skip download/decode.
    item.hash_key = hash_string(content.uuid.value());
  }
}

}  // namespace

bool is_inline_media(const MMContent& content) {
  if (content.type == "image_url") {
    return content.image_url.url.starts_with("data:");
  }
  if (content.type == "video_url") {
    return content.video_url.url.starts_with("data:");
  }
  return content.type == "audio_url" &&
         content.audio_url.url.starts_with("data:");
}

bool MMInput::foreach (MMInputItem::IVisitor& v) const {
  for (const MMInputItem& item : items_) {
    if (!v.visit(item)) {
      return false;
    }
  }
  return true;
}

MMInputTransfer::MMInputTransfer(const VideoFrameSelector& select_frames) {
  mm_handlers_ = std::make_unique<MMHandlerSet>(select_frames);
}

ThreadPool& MMInputTransfer::pool() {
  std::call_once(pool_once_, [this] {
    threadpool_ = std::make_unique<ThreadPool>(/*num_threads=*/16,
                                               /*cpu_binding=*/false,
                                               /*name=*/"MMInputTransfer");
  });
  return *threadpool_;
}

MMInputTransfer::~MMInputTransfer() {}

MMErrCode MMInputTransfer::trans(const std::vector<Message>& messages,
                                 MMInput& inputs,
                                 const std::vector<Action>* actions,
                                 const EarlyCacheHitFn& early_cache_hit) {
  inputs.clear();
  MediaRequestBudget media_budget;
  size_t item_offset = 0;

  for (size_t idx = 0; idx < messages.size(); ++idx) {
    const auto& message = messages[idx];
    const auto* mmc = std::get_if<MMContentVec>(&message.content);
    if (mmc == nullptr) {
      continue;
    }

    std::vector<MMInputItem> ins;
    MMErrCode code = this->trans_parallel(*mmc,
                                          ins,
                                          inputs.payload(),
                                          actions,
                                          item_offset,
                                          media_budget,
                                          early_cache_hit);
    if (code != MMErrCode::SUCCESS) {
      inputs.clear();
      return code;
    }

    item_offset += ins.size();
    inputs.insert(std::move(ins));
  }
  if (actions != nullptr) {
    CHECK_EQ(item_offset, actions->size());
  }
  return MMErrCode::SUCCESS;
}

MMErrCode MMInputTransfer::decode_loaded(const MMContentVec& media,
                                         MMInput& inputs) {
  CHECK_EQ(media.size(), inputs.size());
  std::vector<Action> actions;
  actions.reserve(media.size());
  for (const auto& input : inputs.items()) {
    const bool ready =
        input.has_type(MMType::VIDEO)
            ? input.decode_video.defined()
            : input.decode_image.defined() || input.decode_audio.defined();
    actions.push_back(ready ? Action::SKIP : Action::DECODE_LOADED);
  }
  // Validate the decoded images against their headers and batch limit
  // without charging the probe's pixel reservations a second time.
  MediaRequestBudget budget;
  return trans_parallel(
      media, inputs.mutable_items(), inputs.payload(), &actions, 0, budget);
}

MMErrCode MMInputTransfer::process_item(
    const MMContent& content,
    MMInputItem& input,
    const BinaryPayload& payload,
    MediaRequestBudget* media_budget,
    Action action,
    size_t global_item_index,
    const EarlyCacheHitFn& early_cache_hit) {
  MMHandlerBase::SkipDecodePredicate skip_decode;
  if (early_cache_hit && action == Action::DECODE) {
    skip_decode = [&early_cache_hit, global_item_index](const XXH3Key& key) {
      return early_cache_hit(global_item_index, key);
    };
  }
  MMErrCode code = mm_handlers_->process(content.type,
                                         content,
                                         input,
                                         payload,
                                         media_budget,
                                         action,
                                         skip_decode);
  const bool success = code == MMErrCode::SUCCESS;
  if (success && action == Action::DECODE && !input.is_embedding()) {
    apply_uuid_key(content, input);
  }
  const char* modality = "unknown";
  const char* representation = "unknown";
  if (content.type == "image" || content.type == "image_url") {
    modality = "image";
    representation = "raw";
  } else if (content.type == "video" || content.type == "video_url") {
    modality = "video";
    representation = "raw";
  } else if (content.type == "audio" || content.type == "audio_url") {
    modality = "audio";
    representation = "raw";
  } else if (content.type == "image_embedding") {
    modality = "image";
    representation = "embedding";
  } else if (content.type == "video_embedding") {
    modality = "video";
    representation = "embedding";
  } else if (content.type == "audio_embedding") {
    modality = "audio";
    representation = "embedding";
  }
  MULTI_COUNTER_ADD_3_LABELS(mm_input_items_total,
                             modality,
                             representation,
                             success ? "success" : "failed",
                             1);
  return code;
}

MMErrCode MMInputTransfer::trans_parallel(
    const MMContentVec& mmc,
    std::vector<MMInputItem>& inputs,
    const BinaryPayload& payload,
    const std::vector<Action>* actions,
    size_t item_offset,
    MediaRequestBudget& media_budget,
    const EarlyCacheHitFn& early_cache_hit) {
  size_t mm_count =
      std::count_if(mmc.begin(), mmc.end(), [](const MMContent& item) {
        return item.type != "text";
      });
  if (actions != nullptr) {
    CHECK_LE(item_offset + mm_count, actions->size());
  }
  inputs.resize(mm_count);
  std::vector<ProcessTask> tasks;
  tasks.reserve(mm_count);

  size_t out_idx = 0;
  for (size_t idx = 0; idx < mmc.size(); ++idx) {
    const MMContent& content = mmc[idx];
    const std::string& type = content.type;
    if (type == "text") {
      continue;
    }
    const size_t input_index = out_idx++;
    if (actions != nullptr &&
        (*actions)[item_offset + input_index] == Action::SKIP) {
      continue;
    }

    MMInputItem& item = inputs[input_index];
    if (raw_content_type_to_mm_type(type) == MMType::NONE) {
      MMErrCode code = process_item(content, item, payload, &media_budget);
      if (code != MMErrCode::SUCCESS) {
        return code;
      }
      continue;
    }

    tasks.emplace_back(ProcessTask{
        .content_index = idx,
        .input_index = input_index,
    });
  }

  if (tasks.empty()) {
    return MMErrCode::SUCCESS;
  }

  if (tasks.size() == 1) {
    ProcessTask& t = tasks[0];
    const std::string& type = mmc[t.content_index].type;
    MMErrCode code = process_item(
        mmc[t.content_index],
        inputs[t.input_index],
        payload,
        &media_budget,
        actions ? (*actions)[item_offset + t.input_index] : Action::DECODE,
        item_offset + t.input_index,
        early_cache_hit);
    if (code != MMErrCode::SUCCESS) {
      LOG(ERROR) << "process failed at input index " << t.input_index
                 << ", type=" << type;
    }
    return code;
  }

  std::atomic<MMErrCode> error{MMErrCode::SUCCESS};
  BlockingCounter counter(static_cast<int32_t>(tasks.size()));
  for (size_t i = 0; i < tasks.size(); ++i) {
    pool().schedule([&, i]() {
      if (error.load() == MMErrCode::SUCCESS) {
        ProcessTask& t = tasks[i];
        const std::string& type = mmc[t.content_index].type;
        MMErrCode code = process_item(
            mmc[t.content_index],
            inputs[t.input_index],
            payload,
            &media_budget,
            actions ? (*actions)[item_offset + t.input_index] : Action::DECODE,
            item_offset + t.input_index,
            early_cache_hit);
        if (code != MMErrCode::SUCCESS) {
          LOG(ERROR) << "process failed at input index " << t.input_index
                     << ", type=" << type;
          MMErrCode expected = MMErrCode::SUCCESS;
          error.compare_exchange_strong(expected, code);
        }
      }
      counter.decrement_count();
    });
  }
  counter.wait();
  return error.load();
}

}  // namespace xllm
