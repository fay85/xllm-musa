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

#include <torch/torch.h>

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace xllm {

class MMType {
 public:
  enum Value : uint32_t {
    NONE = 0,
    IMAGE = 1 << 0,
    VIDEO = 1 << 1,
    AUDIO = 1 << 2,
    EMBEDDING = 1 << 3
  };

  MMType() = default;
  constexpr MMType(Value v) : value_(v) {}
  constexpr operator Value() const { return value_; }
  explicit operator bool() const = delete;

  constexpr bool operator==(MMType rhs) const { return value_ == rhs.value_; }
  constexpr bool operator!=(MMType rhs) const { return value_ != rhs.value_; }

  constexpr bool operator==(Value v) const { return value_ == v; }
  constexpr bool operator!=(Value v) const { return value_ != v; }

  std::optional<std::string> to_string() const;

 private:
  Value value_ = Value::NONE;
};

// Only valid for IMAGE / VIDEO / AUDIO multimodal items.
std::string get_embedding_key(MMType type);

inline MMType raw_content_type_to_mm_type(std::string_view type) {
  if (type == "image" || type == "image_url") {
    return MMType::IMAGE;
  }
  if (type == "video" || type == "video_url") {
    return MMType::VIDEO;
  }
  if (type == "audio" || type == "audio_url") {
    return MMType::AUDIO;
  }
  return MMType::NONE;
}

struct MediaHeader {
  int32_t width = 0;
  int32_t height = 0;
  int32_t frames = 0;
  double fps = 0;
  int64_t samples = 0;
};

struct ImageMetadata {
  int32_t height = 0;
  int32_t width = 0;
};

struct VideoMetadata {
  double fps = 0.0;              // original fps
  int32_t total_num_frames = 0;  // original frames
  double duration = 0.0;
  double sampled_fps = 0.0;
  torch::Tensor frame_indices;
  std::vector<double> timestamps;
  bool frames_preselected = false;
};

class VideoFrameSelector final {
 public:
  std::function<std::vector<int64_t>(const VideoMetadata&)> select;
  bool apply_display_rotation = false;
  bool match_opencv_rgb = false;

  explicit operator bool() const { return static_cast<bool>(select); }

  std::vector<int64_t> operator()(const VideoMetadata& metadata) const {
    return select(metadata);
  }
};

struct AudioMetadata {
  int32_t sample_rate = 0;
  int32_t num_channels = 0;
  double duration = 0.0;
};

}  // namespace xllm
