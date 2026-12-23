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

#include <glog/logging.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/framework/multimodal/mm_type.h"
#include "processors/processor_util.h"

namespace xllm {

class VideoProcessor {
 public:
  // Return std::nullopt when metadata requires full preprocessing.
  virtual std::optional<MMDataItem> compute_metadata(const MediaHeader&) const {
    return std::nullopt;
  }

  virtual ~VideoProcessor() = default;

  virtual bool process(const torch::Tensor& origin_video,
                       const VideoMetadata& metadata,
                       MMDataItem& output_item) const = 0;

  virtual VideoFrameSelector video_frame_selector() const { return {}; }

 protected:
  static std::optional<VideoMetadata> metadata_from_header(
      const MediaHeader& header) {
    // Bound work derived from the container before any frame has been decoded.
    if (header.height <= 0 || header.width <= 0 || header.height > 65535 ||
        header.width > 65535 || header.frames <= 0 ||
        !std::isfinite(header.fps) || header.fps <= 0 ||
        header.frames / header.fps >= INT32_MAX) {
      return std::nullopt;
    }
    VideoMetadata meta;
    meta.fps = header.fps;
    meta.total_num_frames = header.frames;
    meta.duration = header.frames / header.fps;
    return meta;
  }

  static void set_frame_indices(VideoMetadata& metadata,
                                const torch::Tensor& indices) {
    metadata.frame_indices = indices;
    metadata.timestamps.clear();
    metadata.timestamps.reserve(indices.numel());
    const double fps = metadata.fps > 0.0 ? metadata.fps : 24.0;
    for (int64_t i = 0; i < indices.numel(); ++i) {
      metadata.timestamps.push_back(indices[i].item<int64_t>() / fps);
    }
    metadata.sampled_fps = metadata.total_num_frames > 0 && metadata.fps > 0.0
                               ? static_cast<double>(indices.numel()) /
                                     metadata.total_num_frames * metadata.fps
                               : fps;
  }

  static torch::Tensor video_grid(int64_t frames,
                                  int64_t height,
                                  int64_t width,
                                  int32_t temporal_patch,
                                  int32_t patch) {
    return torch::tensor({(frames + temporal_patch - 1) / temporal_patch,
                          height / patch,
                          width / patch})
        .reshape({1, 3});
  }

  static MMDataItem video_metadata_from_grid(
      VideoMetadata metadata,
      const torch::Tensor& grid,
      int32_t merge_size,
      std::optional<double> seconds_per_grid = std::nullopt) {
    MMDataItem item(
        MMType::VIDEO, MMDict{{"video_grid_thw", grid}}, std::move(metadata));
    if (seconds_per_grid) {
      item.add("second_per_grid_ts",
               torch::tensor({*seconds_per_grid}, torch::kFloat32));
    }
    item.mutable_state().mutable_mm_token_num() =
        grid_thw_token_num(grid, merge_size);
    return item;
  }

  VideoProcessor() = default;
  explicit VideoProcessor(const ModelArgs& args)
      : output_dtype_(get_pixel_output_dtype(args.dtype())) {}

  torch::ScalarType output_dtype_ = torch::kFloat32;
};

class VideoNoneProcessor final : public VideoProcessor {
 public:
  VideoNoneProcessor() = default;
  explicit VideoNoneProcessor(const ModelArgs&) {}

  bool process(const torch::Tensor& origin_video,
               const VideoMetadata& metadata,
               MMDataItem& output_item) const override {
    LOG(ERROR) << "Video processor is not configured.";
    return false;
  }
};

}  // namespace xllm
