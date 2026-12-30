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

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "core/common/message.h"
#include "core/common/types.h"
#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/embedding_output.h"
#include "core/framework/multimodal/mm_type.h"
#include "core/util/binary_payload.h"
#include "core/util/hash_util.h"

namespace xllm {

bool is_inline_media(const MMContent& content);

using EmbeddingInput = EmbeddingOutput;

struct MMInputItem {
  class IVisitor {
   public:
    virtual ~IVisitor() = default;
    virtual bool visit(const MMInputItem& item) = 0;
  };

  void clear() { *this = MMInputItem(); }

  std::optional<torch::Tensor> get_decode_data(MMType type_) const {
    if (type_ == MMType::IMAGE) {
      return decode_image;
    } else if (type_ == MMType::VIDEO) {
      return decode_video;
    } else if (type_ == MMType::AUDIO) {
      return decode_audio;
    } else {
      return std::nullopt;
    }
  }

  bool has_type(MMType type_) const { return (type & type_) != 0; }

  bool is_embedding() const { return embedding.embedding.defined(); }

  uint32_t type = MMType::NONE;

  std::string raw_data;  // binary
  MediaHeader header;    // Populated by the metadata probe.
  std::optional<XXH3Key> hash_key;

  torch::Tensor decode_image;  // image: rgb, [c,h,w], uint8
  torch::Tensor decode_video;  // video: rgb, [t,c,h,w], uint8
  torch::Tensor decode_audio;  // audio: mono, [t], float32

  VideoMetadata video_meta;
  AudioMetadata audio_meta;
  EmbeddingInput embedding;
};

class MMInput {
 public:
  MMInput() = default;
  explicit MMInput(BinaryPayload payload) : payload_(std::move(payload)) {}

  bool empty() const { return items_.empty(); }
  void clear() { items_.clear(); }
  size_t size() const { return items_.size(); }

  const std::vector<MMInputItem>& items() const { return items_; }
  std::vector<MMInputItem>& mutable_items() { return items_; }

  void insert(const std::vector<MMInputItem>& inputs) {
    items_.insert(items_.end(), inputs.begin(), inputs.end());
  }

  void insert(std::vector<MMInputItem>&& inputs) {
    items_.insert(items_.end(),
                  std::make_move_iterator(inputs.begin()),
                  std::make_move_iterator(inputs.end()));
  }

  void reserve(size_t count) { items_.reserve(count); }

  void insert(MMInputItem input) { items_.emplace_back(std::move(input)); }

  std::vector<torch::Tensor> get_decode_data(MMType type) const {
    std::vector<torch::Tensor> vec;

    for (const auto& item : items_) {
      if (item.has_type(type)) {
        if (item.is_embedding()) {
          continue;
        }
        auto t = item.get_decode_data(type);
        if (t) {
          vec.emplace_back(*t);
        }
      }
    }
    return vec;
  }

  bool foreach (MMInputItem::IVisitor& v) const;

  const BinaryPayload& payload() const { return payload_; }

 private:
  BinaryPayload payload_;
  std::vector<MMInputItem> items_;
};

enum class MMErrCode : uint8_t {
  SUCCESS = 0,
  LOAD_DATA_ERR = 1,
  LOAD_HTTP_ERR = 2,
  LOAD_LOCAL_ERR = 3,
  INVALID_URL_ERR = 4,
  PARSE_EMB_ERR = 5,
  DECODE_ERR = 6,
  HANDLER_ERR = 7,
  VIDEO_DECODE_LIMIT = 8,
  VIDEO_DECODE_BUSY = 9,
  IMAGE_DECODE_LIMIT = 10,
  MEDIA_ENCODED_LIMIT = 11,
  IMAGE_HEADER_ERR = 12,
};

inline const char* MMErrToString(MMErrCode code) {
  switch (code) {
    case MMErrCode::LOAD_DATA_ERR:
      return "Failed to load multimodal input from data url.";
    case MMErrCode::LOAD_HTTP_ERR:
      return "Failed to download multimodal input from http url.";
    case MMErrCode::LOAD_LOCAL_ERR:
      return "Failed to download multimodal input from local url.";
    case MMErrCode::PARSE_EMB_ERR:
      return "Failed to parse input multimodal embedding.";
    case MMErrCode::IMAGE_DECODE_LIMIT:
      return "Image exceeds the pixel or request decode budget.";
    case MMErrCode::MEDIA_ENCODED_LIMIT:
      return "Media exceeds the encoded file or request byte budget.";
    case MMErrCode::IMAGE_HEADER_ERR:
      return "Image header is invalid or unsupported. Expected static 8-bit "
             "JPEG or WebP, or static PNG up to 8 bits per channel.";
    case MMErrCode::DECODE_ERR:
      return "Failed to decode multimodal input.";
    case MMErrCode::VIDEO_DECODE_LIMIT:
      return "Sampled video exceeds the per-video RGB decode budget.";
    case MMErrCode::VIDEO_DECODE_BUSY:
      return "Sampled video RGB decode budget is busy; retry later.";
    case MMErrCode::INVALID_URL_ERR:
      return "Multimodal input url must be data URL (base64 or binary) / "
             "http(s) URL / local file URL.";
    case MMErrCode::HANDLER_ERR:
      return "Unsupported multimodal input type.";
    default:
      return "Unknown error occurred when loading/decoding multimodal input.";
  }
}

class MMHandlerSet;
class MediaRequestBudget;
class ThreadPool;

class MMInputTransfer {
 public:
  explicit MMInputTransfer(const VideoFrameSelector& select_frames = {});
  ~MMInputTransfer();

  // A mutable source still needs a content check on a prepared cache hit.
  enum class Action { DECODE, LOAD_ONLY, SKIP, PROBE, DECODE_LOADED };
  using EarlyCacheHitFn = std::function<bool(size_t, const XXH3Key&)>;

  MMErrCode trans(const std::vector<Message>& messages,
                  MMInput& inputs,
                  const std::vector<Action>* actions = nullptr,
                  const EarlyCacheHitFn& early_cache_hit = nullptr);

  // Complete a probed raw-media batch without reading its sources again.
  MMErrCode decode_loaded(const MMContentVec& media, MMInput& inputs);

 private:
  MMErrCode process_item(const MMContent& content,
                         MMInputItem& input,
                         const BinaryPayload& payload,
                         MediaRequestBudget* media_budget,
                         Action action = Action::DECODE,
                         size_t global_item_index = 0,
                         const EarlyCacheHitFn& early_cache_hit = nullptr);
  MMErrCode trans_parallel(const MMContentVec& mmc,
                           std::vector<MMInputItem>& inputs,
                           const BinaryPayload& payload,
                           const std::vector<Action>* actions,
                           size_t item_offset,
                           MediaRequestBudget& media_budget,
                           const EarlyCacheHitFn& early_cache_hit = nullptr);

  // Lazily creates threadpool_ on first use.
  ThreadPool& pool();

  std::unique_ptr<MMHandlerSet> mm_handlers_;
  std::once_flag pool_once_;
  std::unique_ptr<ThreadPool> threadpool_;
};

}  // namespace xllm
