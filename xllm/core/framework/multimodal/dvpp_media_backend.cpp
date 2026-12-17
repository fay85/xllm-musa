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
#include "core/framework/multimodal/dvpp_media_backend.h"

#include <mutex>

namespace xllm {

std::shared_ptr<MediaCodec> DvppMediaBackend::get_or_create() {
  // Share channels across handlers without keeping them alive past shutdown.
  static std::mutex mutex;
  static std::weak_ptr<DvppMediaBackend> backend;
  std::lock_guard<std::mutex> lock(mutex);
  auto instance = backend.lock();
  if (!instance) {
    instance = std::make_shared<DvppMediaBackend>();
    backend = instance;
  }
  return instance;
}

std::optional<SampledVideoDecodeStatus>
DvppMediaBackend::decode_video_with_device(
    std::string_view raw_data,
    const VideoFrameSelector& select_frames,
    torch::Tensor& tensor,
    VideoMetadata& metadata,
    uint64_t max_video_bytes,
    uint64_t max_total_bytes) {
  return video_decoder_.decode(raw_data,
                               select_frames,
                               tensor,
                               metadata,
                               max_video_bytes,
                               max_total_bytes);
}

}  // namespace xllm
