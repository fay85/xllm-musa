/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <atomic>
#include <cstdint>
#include <memory>
#include <opencv2/opencv.hpp>
#include <optional>
#include <string>
#include <string_view>

#include "core/common/message.h"
#include "core/common/types.h"
#include "core/framework/multimodal/mm_type.h"
#include "provider.pb.h"

struct AVFormatContext;
struct AVIOContext;

namespace xllm {

class MMData;
struct PreparedMultimodalInput;
bool encode_prepared_media_metadata(const MMData& data,
                                    proto::MMDataEntry* output,
                                    bool include_tensors);
Status decode_prepared_multimodal_input(const proto::MultimodalPrompt& prompt,
                                        PreparedMultimodalInput& output);

Status decode_media_input(const proto::MMInputData& source, MMContent& content);
Status decode_image_media_input(const proto::ImageMediaInput& image,
                                MMContent& content,
                                std::string& payload);

inline constexpr uint64_t kImageDecodeBytesPerPixel = 7;

class MediaRequestBudget final {
 public:
  MediaRequestBudget();
  explicit MediaRequestBudget(uint64_t max_bytes) : max_bytes_(max_bytes) {}
  bool reserve_image_decode(uint64_t bytes);
  bool admit_image(std::string_view bytes,
                   cv::Size& size,
                   bool* limit_exceeded = nullptr,
                   bool* invalid_header = nullptr);
  bool reserve_encoded(MMType type, uint64_t bytes);

 private:
  const uint64_t max_bytes_;
  std::atomic<uint64_t> used_bytes_{0};
  std::atomic<uint64_t> encoded_image_bytes_{0};
  std::atomic<uint64_t> encoded_bytes_{0};
};

class OpenCVImageDecoder {
 public:
  OpenCVImageDecoder() = default;
  ~OpenCVImageDecoder() = default;

  bool decode(std::string_view raw_data,
              torch::Tensor& t,
              bool preserve_alpha = false,
              MediaRequestBudget* budget = nullptr,
              bool* limit_exceeded = nullptr,
              bool* invalid_header = nullptr);
};

class OpenCVImageEncoder {
 public:
  OpenCVImageEncoder() = default;
  ~OpenCVImageEncoder() = default;

  // Encode CPU RGB/RGBA [C, H, W]: float32 in [0, 1] or uint8 in [0, 255].
  bool encode(const torch::Tensor& t, std::string& raw_data);

 private:
  bool valid(const torch::Tensor& t);
};

enum class SampledVideoDecodeStatus {
  SUCCESS,
  DECODE_ERROR,
  VIDEO_LIMIT,
  BUSY
};

// FFmpeg borrows the input bytes and stores this object's address in AVIO.
class MemoryMediaInput final {
 public:
  explicit MemoryMediaInput(std::string_view data) : data_(data) {}
  ~MemoryMediaInput();
  MemoryMediaInput(const MemoryMediaInput&) = delete;
  MemoryMediaInput& operator=(const MemoryMediaInput&) = delete;
  bool open();
  AVFormatContext* format() const { return format_; }

 private:
  static int32_t read(void* opaque, uint8_t* output, int32_t size);
  static int64_t seek(void* opaque, int64_t offset, int32_t whence);
  std::string_view data_;
  int64_t position_ = 0;
  AVFormatContext* format_ = nullptr;
  AVIOContext* io_ = nullptr;
};

// Retained packets and sampled RGB frames share the process-wide host budget.
class VideoByteReservation final {
 public:
  VideoByteReservation() = default;
  ~VideoByteReservation();
  VideoByteReservation(const VideoByteReservation&) = delete;
  VideoByteReservation& operator=(const VideoByteReservation&) = delete;
  bool acquire(uint64_t bytes, uint64_t limit, uint64_t total);

 private:
  uint64_t bytes_ = 0;
};

SampledVideoDecodeStatus allocate_sampled_frames(size_t count,
                                                 int32_t height,
                                                 int32_t width,
                                                 bool planar,
                                                 uint64_t max_video_bytes,
                                                 uint64_t max_total_bytes,
                                                 torch::Tensor& frames);

class FFmpegVideoDecoder {
 public:
  FFmpegVideoDecoder() = default;
  ~FFmpegVideoDecoder() = default;

  // Return no layout for inputs that require decoding.
  static std::optional<MediaHeader> probe(std::string_view raw_data);

  bool decode(std::string_view raw_data, torch::Tensor& t, VideoMetadata& meta);
  SampledVideoDecodeStatus decode_sampled(
      std::string_view raw_data,
      const VideoFrameSelector& select_frames,
      torch::Tensor& tensor,
      VideoMetadata& metadata,
      uint64_t max_video_bytes,
      uint64_t max_total_bytes);
};

// Shared by concurrent handlers. The last owner releases the device pool.
class MediaCodec {
 public:
  static std::shared_ptr<MediaCodec> create();
  virtual ~MediaCodec() = default;
  SampledVideoDecodeStatus decode_video(std::string_view raw_data,
                                        const VideoFrameSelector& select_frames,
                                        torch::Tensor& tensor,
                                        VideoMetadata& metadata);

 protected:
  // A disengaged result declines the input before device submission.
  virtual std::optional<SampledVideoDecodeStatus> decode_video_with_device(
      std::string_view,
      const VideoFrameSelector&,
      torch::Tensor&,
      VideoMetadata&,
      uint64_t,
      uint64_t) {
    return std::nullopt;
  }
};

class FFmpegAudioDecoder {
 public:
  FFmpegAudioDecoder() = default;
  ~FFmpegAudioDecoder() = default;

  // The sample count assumes the default 16 kHz mono output.
  static std::optional<MediaHeader> probe(std::string_view raw_data);

  bool decode(std::string_view raw_data,
              torch::Tensor& t,
              AudioMetadata& meta,
              int64_t target_sr = 16000,
              int32_t target_channels = 1);
};

class FFmpegVideoEncoder final {
 public:
  FFmpegVideoEncoder() = default;
  ~FFmpegVideoEncoder() = default;

  // Encode CPU RGB video [T, 3, H, W]: float32 in [0, 1] or contiguous
  // uint8 in [0, 255], with explicit container format ("mp4", "avi", etc.).
  bool encode(const torch::Tensor& video,
              double fps,
              const std::string& format,
              std::string& raw_data);

  bool encode(const torch::Tensor& video,
              const torch::Tensor& audio,
              double fps,
              int32_t sample_rate,
              const std::string& format,
              std::string& raw_data);
};
}  // namespace xllm
