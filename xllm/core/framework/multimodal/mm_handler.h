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

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/message.h"
#include "core/common/types.h"
#include "mm_input.h"

namespace xllm {

struct MMInputItem;
class BinaryPayload;
class MMInput;
class MediaCodec;
class MediaRequestBudget;

class MMHandlerBase {
 public:
  MMHandlerBase() = default;
  virtual ~MMHandlerBase() = default;

  using SkipDecodePredicate = std::function<bool(const XXH3Key&)>;

  MMErrCode process(const MMContent& content,
                    MMInputItem& input,
                    const BinaryPayload& payload,
                    MediaRequestBudget* media_budget = nullptr,
                    bool load_only = false,
                    const SkipDecodePredicate& skip_decode = nullptr);

  virtual MMErrCode load(const MMContent& content,
                         MMInputItem& input,
                         const BinaryPayload& payload) = 0;
  virtual MMErrCode load(const MMContent& content,
                         MMInputItem& input,
                         const BinaryPayload& payload,
                         MediaRequestBudget* /*media_budget*/) {
    return load(content, input, payload);
  }

  virtual MMErrCode decode(MMInputItem& input) = 0;
  virtual MMErrCode decode(MMInputItem& input,
                           MediaRequestBudget* /*media_budget*/) {
    return decode(input);
  }

 protected:
  MMErrCode load_media(
      const MMContent& content,
      MMInputItem& input,
      const BinaryPayload& payload,
      MMType type,
      std::string_view data_url_prefix,
      const std::string& url,
      const std::unordered_map<std::string, std::string>& headers,
      bool allow_local,
      MediaRequestBudget* media_budget);

 private:
  MMErrCode load_from_dataurl(const std::string& url,
                              std::string& data,
                              const BinaryPayload& payload,
                              MMType modality,
                              uint64_t max_bytes,
                              MediaRequestBudget& budget);
  MMErrCode load_from_local(const std::string& url,
                            std::string& data,
                            MMType modality,
                            uint64_t max_bytes,
                            MediaRequestBudget& budget);
  MMErrCode load_from_http(
      const std::string& url,
      std::string& data,
      const std::unordered_map<std::string, std::string>& headers,
      MMType modality,
      uint64_t max_bytes,
      MediaRequestBudget& budget);
};

class ImageHandler : public MMHandlerBase {
 public:
  ImageHandler() = default;
  ~ImageHandler() = default;

  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 const BinaryPayload& payload) override;
  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 const BinaryPayload& payload,
                 MediaRequestBudget* media_budget) override;
  MMErrCode decode(MMInputItem& input) override;
  MMErrCode decode(MMInputItem& input,
                   MediaRequestBudget* media_budget) override;

 private:
  std::string dataurl_prefix_{"data:image"};
};

class VideoHandler : public MMHandlerBase {
 public:
  explicit VideoHandler(VideoFrameSelector select_frames = {},
                        std::shared_ptr<MediaCodec> codec = nullptr);
  ~VideoHandler() override;

  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 const BinaryPayload& payload) override;
  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 const BinaryPayload& payload,
                 MediaRequestBudget* media_budget) override;
  MMErrCode decode(MMInputItem& input) override;

 private:
  std::string dataurl_prefix_{"data:video"};
  VideoFrameSelector select_frames_;
  std::shared_ptr<MediaCodec> codec_;
};

class AudioHandler : public MMHandlerBase {
 public:
  AudioHandler() = default;
  ~AudioHandler() = default;

  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 const BinaryPayload& payload) override;
  MMErrCode load(const MMContent& content,
                 MMInputItem& input,
                 const BinaryPayload& payload,
                 MediaRequestBudget* media_budget) override;
  MMErrCode decode(MMInputItem& input) override;

 private:
  std::string dataurl_prefix_{"data:audio"};
};

class MMHandlerSet {
 public:
  explicit MMHandlerSet(const VideoFrameSelector& select_frames = {});
  ~MMHandlerSet();

  MMErrCode process(
      const std::string& type,
      const MMContent& content,
      MMInputItem& input,
      const BinaryPayload& payload,
      MediaRequestBudget* media_budget = nullptr,
      MMInputTransfer::Action action = MMInputTransfer::Action::DECODE,
      const MMHandlerBase::SkipDecodePredicate& skip_decode = nullptr);

 private:
  MMErrCode probe(MMInputItem& input, MediaRequestBudget& budget);
  VideoHandler probe_video_;
  std::unordered_map<std::string, std::shared_ptr<MMHandlerBase>> handlers_;
};

}  // namespace xllm
