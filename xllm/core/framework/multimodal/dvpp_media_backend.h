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
#pragma once

#include <memory>
#include <optional>
#include <string_view>

#include "core/framework/multimodal/dvpp/video_decoder.h"
#include "core/framework/multimodal/mm_codec.h"

namespace xllm {

class DvppMediaBackend final : public MediaCodec {
 public:
  static std::shared_ptr<MediaCodec> get_or_create();

 private:
  std::optional<SampledVideoDecodeStatus> decode_video_with_device(
      std::string_view raw_data,
      const VideoFrameSelector& select_frames,
      torch::Tensor& tensor,
      VideoMetadata& metadata,
      uint64_t max_video_bytes,
      uint64_t max_total_bytes) override;

  DvppVideoDecoder video_decoder_;
};

}  // namespace xllm
