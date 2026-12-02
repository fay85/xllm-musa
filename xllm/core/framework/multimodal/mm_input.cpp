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

#include "mm_input.h"

#include <algorithm>
#include <atomic>

#include "core/common/metrics.h"
#include "core/util/blocking_counter.h"
#include "core/util/threadpool.h"
#include "mm_handler.h"

namespace xllm {
namespace {

struct ProcessTask {
  size_t content_index = 0;
  size_t input_index = 0;
};

}  // namespace

bool MMInput::foreach (MMInputItem::IVisitor& v) const {
  for (const MMInputItem& item : items_) {
    if (!v.visit(item)) {
      return false;
    }
  }
  return true;
}

MMInputTransfer::MMInputTransfer() {
  mm_handlers_ = std::make_unique<MMHandlerSet>();
  threadpool_ = std::make_unique<ThreadPool>(/*num_threads=*/16,
                                             /*cpu_binding=*/false,
                                             /*name=*/"MMInputTransfer");
}

MMInputTransfer::~MMInputTransfer() {}

MMErrCode MMInputTransfer::trans(const std::vector<Message>& messages,
                                 MMInput& inputs) {
  inputs.clear();
  size_t total_mm_count = 0;
  for (const auto& message : messages) {
    if (const auto* mmc = std::get_if<MMContentVec>(&message.content)) {
      for (const MMContent& item : *mmc) {
        if (item.type != "text") {
          ++total_mm_count;
        }
      }
    }
  }
  if (total_mm_count == 0) {
    return MMErrCode::SUCCESS;
  }

  struct FlatTask {
    const MMContent* content = nullptr;
    size_t input_index = 0;
    MMPayload payload;
  };

  std::vector<MMInputItem> all_items(total_mm_count);
  std::vector<FlatTask> url_tasks;
  url_tasks.reserve(total_mm_count);

  size_t out_idx = 0;
  for (const auto& message : messages) {
    const auto* mmc = std::get_if<MMContentVec>(&message.content);
    if (mmc == nullptr) {
      continue;
    }
    for (const MMContent& item : *mmc) {
      if (item.type == "text") {
        continue;
      }
      if (is_url_type(item.type)) {
        url_tasks.push_back(FlatTask{
            .content = &item,
            .input_index = out_idx,
            .payload = slice_payload(item, inputs.payload()),
        });
      } else {
        MMErrCode code = mm_handlers_->process(
            item.type, item, all_items[out_idx], inputs.payload());
        if (code != MMErrCode::SUCCESS) {
          return code;
        }
      }
      ++out_idx;
    }
  }

  if (url_tasks.size() == 1) {
    FlatTask& t = url_tasks[0];
    MMErrCode code = mm_handlers_->process(
        t.content->type, *t.content, all_items[t.input_index], t.payload);
    if (code != MMErrCode::SUCCESS) {
      LOG(ERROR) << "process failed at input index " << t.input_index
                 << ", type=" << t.content->type;
      return code;
    }
  } else if (url_tasks.size() > 1) {
    std::atomic<MMErrCode> error{MMErrCode::SUCCESS};
    BlockingCounter counter(static_cast<int32_t>(url_tasks.size() - 1));
    for (size_t i = 1; i < url_tasks.size(); ++i) {
      threadpool_->schedule([&, i]() {
        if (error.load(std::memory_order_relaxed) == MMErrCode::SUCCESS) {
          FlatTask& t = url_tasks[i];
          MMErrCode code = mm_handlers_->process(
              t.content->type, *t.content, all_items[t.input_index], t.payload);
          if (code != MMErrCode::SUCCESS) {
            LOG(ERROR) << "process failed at input index " << t.input_index
                       << ", type=" << t.content->type;
            MMErrCode expected = MMErrCode::SUCCESS;
            error.compare_exchange_strong(expected, code);
          }
        }
        counter.decrement_count();
      });
    }
    // Execute task 0 inline on caller thread while worker threads fetch tasks 1..N-1.
    {
      FlatTask& t0 = url_tasks[0];
      MMErrCode code0 = mm_handlers_->process(
          t0.content->type, *t0.content, all_items[t0.input_index], t0.payload);
      if (code0 != MMErrCode::SUCCESS) {
        LOG(ERROR) << "process failed at input index " << t0.input_index
                   << ", type=" << t0.content->type;
        MMErrCode expected = MMErrCode::SUCCESS;
        error.compare_exchange_strong(expected, code0);
      }
    }
    counter.wait();
    if (error.load() != MMErrCode::SUCCESS) {
      return error.load();
    }
  }

  inputs.insert(all_items);
  return MMErrCode::SUCCESS;
}

MMErrCode MMInputTransfer::process_item(const MMContent& content,
                                        MMInputItem& input,
                                        const BinaryPayload& payload) {
  MMErrCode code = mm_handlers_->process(content.type, content, input, payload);
  const bool success = code == MMErrCode::SUCCESS;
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

MMErrCode MMInputTransfer::trans_parallel(const MMContentVec& mmc,
                                          std::vector<MMInputItem>& inputs,
                                          const BinaryPayload& payload) {
  size_t mm_count =
      std::count_if(mmc.begin(), mmc.end(), [](const MMContent& item) {
        return item.type != "text";
      });
  inputs.resize(mm_count);
  std::vector<ProcessTask> tasks;
  tasks.reserve(mm_count);

  size_t out_idx = 0;
  for (size_t idx = 0; idx < mmc.size(); ++idx) {
    const std::string& type = mmc[idx].type;
    if (type == "text") {
      continue;
    }

    if (type == "image" || type == "image_url" || type == "video" ||
        type == "video_url" || type == "audio" || type == "audio_url") {
      tasks.emplace_back(ProcessTask{
          .content_index = idx,
          .input_index = out_idx,
      });
    } else {
      MMErrCode code = process_item(mmc[idx], inputs[out_idx], payload);
      if (code != MMErrCode::SUCCESS) {
        return code;
      }
    }
    ++out_idx;
  }

  if (tasks.empty()) {
    return MMErrCode::SUCCESS;
  }

  std::atomic<MMErrCode> error{MMErrCode::SUCCESS};
  BlockingCounter counter(static_cast<int32_t>(tasks.size()));
  for (size_t i = 0; i < tasks.size(); ++i) {
    threadpool_->schedule([&, i]() {
      if (error.load() == MMErrCode::SUCCESS) {
        ProcessTask& t = tasks[i];
        const std::string& type = mmc[t.content_index].type;
        MMErrCode code =
            process_item(mmc[t.content_index], inputs[t.input_index], payload);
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

MMErrCode MMInputTransfer::trans(const MMContentVec& mmc,
                                 std::vector<MMInputItem>& inputs,
                                 const BinaryPayload& payload) {
  inputs.clear();
  for (size_t idx = 0; idx < mmc.size(); ++idx) {
    const auto& item = mmc[idx];
    const auto& type = item.type;

    if (type != "text") {
      MMInputItem input;
      MMErrCode code = process_item(item, input, payload);
      if (code != MMErrCode::SUCCESS) {
        return code;
      }

      inputs.emplace_back(std::move(input));
    }
  }

  return MMErrCode::SUCCESS;
}

}  // namespace xllm
