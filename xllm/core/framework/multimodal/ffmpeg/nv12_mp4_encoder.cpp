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

#include "core/framework/multimodal/ffmpeg/nv12_mp4_encoder.h"

extern "C" {
#include <libswscale/swscale.h>
}

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/framework/multimodal/ffmpeg/memory_media_writer.h"

namespace xllm {
using media_detail::MemoryAudioWriter;
using media_detail::MemoryMediaWriter;

namespace {
// Report encoding failures to the Python caller.
void require(bool ok, const char* message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}
}  // namespace

// Match the host encoder's full-frame chroma filtering at stripe boundaries.
// NV12 only changes how the two chroma planes are stored.
void Nv12Mp4Encoder::convert_rgb(const torch::Tensor& rgb, torch::Tensor nv12) {
  require(rgb.device().is_cpu() && rgb.scalar_type() == torch::kUInt8 &&
              rgb.is_contiguous() && rgb.dim() == 4 && rgb.size(3) == 3 &&
              rgb.size(1) > 0 && rgb.size(2) > 0 && rgb.size(1) % 2 == 0 &&
              rgb.size(2) % 2 == 0 && rgb.size(1) <= INT32_MAX &&
              rgb.size(2) <= INT32_MAX / 3 && nv12.device().is_cpu() &&
              nv12.scalar_type() == torch::kUInt8 && nv12.is_contiguous() &&
              nv12.dim() == 3 && nv12.size(0) == rgb.size(0) &&
              nv12.size(1) == rgb.size(1) * 3 / 2 &&
              nv12.size(2) == rgb.size(2),
          "Expected matching, even-sized, contiguous CPU uint8 RGB and NV12 "
          "frames");
  const int32_t width = static_cast<int32_t>(rgb.size(2));
  const int32_t height = static_cast<int32_t>(rgb.size(1));
  const int64_t pixels = rgb.size(1) * rgb.size(2);
  std::unique_ptr<SwsContext, decltype(&sws_freeContext)> context(
      sws_getContext(width,
                     height,
                     AV_PIX_FMT_RGB24,
                     width,
                     height,
                     AV_PIX_FMT_NV12,
                     SWS_BILINEAR,
                     nullptr,
                     nullptr,
                     nullptr),
      sws_freeContext);
  require(context != nullptr, "Cannot initialize RGB to NV12 conversion");
  const int32_t src_stride[4] = {3 * width};
  const int32_t dst_stride[4] = {width, width};
  for (int64_t i = 0; i < rgb.size(0); ++i) {
    const uint8_t* src[4] = {rgb.data_ptr<uint8_t>() + i * 3 * pixels};
    uint8_t* y = nv12.data_ptr<uint8_t>() + i * 3 * pixels / 2;
    uint8_t* dst[4] = {y, y + pixels};
    require(
        sws_scale(context.get(), src, src_stride, 0, height, dst, dst_stride) ==
            height,
        "Incomplete RGB to NV12 conversion");
  }
}

// Encode CPU NV12 frames with x264 and mux audio into the same MP4.
class Nv12Mp4Encoder::Impl final : public MemoryMediaWriter {
 public:
  Impl() { finished_ = true; }
  ~Impl() override {
    for (AVPacket* packet : audio_packets) {
      av_packet_free(&packet);
    }
    av_frame_free(&frame);
  }

  void open(int32_t width, int32_t height, int32_t fps, int32_t rate) {
    require(width > 0 && height > 0 && width % 2 == 0 && height % 2 == 0 &&
                fps > 0 && rate >= 0,
            "Invalid NV12 video parameters");
    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "preset", "veryfast", 0);
    av_dict_set(&opts, "crf", "18", 0);
    av_dict_set(&opts, "profile", "high", 0);
    av_dict_set(&opts, "level", "4.1", 0);
    const bool ok = init("mp4",
                         AV_CODEC_ID_H264,
                         width,
                         height,
                         fps,
                         AV_PIX_FMT_NV12,
                         &opts,
                         /*defer_header=*/true);
    av_dict_free(&opts);
    require(ok, "Cannot initialize NV12 H.264 encoder");
    AVStream* stream = nullptr;
    if (rate > 0) {
      require(audio.open(rate, /*channels=*/2, /*global_header=*/true),
              "Cannot open AAC");
      stream = audio.add_stream(fmt_ctx_);
      require(stream, "Cannot create AAC stream");
    }
    require(avformat_write_header(fmt_ctx_, nullptr) >= 0,
            "Cannot write MP4 header");
    if (stream) {
      audio_index = stream->index;
      audio_time_base = stream->time_base;
    }
    frame = av_frame_alloc();
    require(frame, "Cannot allocate NV12 frame");
    frame->format = AV_PIX_FMT_NV12;
    frame->width = width;
    frame->height = height;

    finished_ = false;
  }

  using MemoryMediaWriter::send_frame;
  // The video thread is the sole muxer. The AAC producer publishes once.
  std::atomic<bool> audio_ready{false};
  bool submitted = false;
  void publish_audio() {
    if (submitted || !audio_ready.load(std::memory_order_acquire)) return;
    for (AVPacket* packet : audio_packets) {
      require(av_interleaved_write_frame(fmt_ctx_, packet) >= 0,
              "Cannot mux AAC");
    }
    submitted = true;
  }
  torch::Tensor close() {
    publish_audio();
    require(send_frame(nullptr), "Cannot drain H.264");
    finished_ = true;
    require(av_write_trailer(fmt_ctx_) >= 0, "Cannot finalize MP4");
    auto bytes =
        torch::empty({1, static_cast<int64_t>(out_buf_.size())}, torch::kUInt8);
    std::memcpy(bytes.data_ptr<uint8_t>(), out_buf_.data(), out_buf_.size());
    return bytes;
  }

  AVFrame* frame = nullptr;
  MemoryAudioWriter audio;
  int32_t audio_index = -1;
  AVRational audio_time_base{};
  std::vector<AVPacket*> audio_packets;
  int64_t frames = 0;
};

Nv12Mp4Encoder::Nv12Mp4Encoder(int32_t width,
                               int32_t height,
                               int32_t fps,
                               int32_t audio_rate)
    : impl_(std::make_unique<Impl>()) {
  impl_->open(width, height, fps, audio_rate);
}
Nv12Mp4Encoder::~Nv12Mp4Encoder() = default;

void Nv12Mp4Encoder::append(const torch::Tensor& frames) {
  require(impl_ != nullptr, "Encoder is closed");
  AVFrame* frame = impl_->frame;
  const int32_t height = frame->height;
  const int32_t width = frame->width;
  require(frames.device().is_cpu() && frames.is_contiguous() &&
              frames.scalar_type() == torch::kUInt8 && frames.dim() == 3 &&
              frames.size(1) == height * 3 / 2 && frames.size(2) == width,
          "Expected CPU NV12 [T,3H/2,W]");
  const uint8_t* src = frames.data_ptr<uint8_t>();
  for (int64_t i = 0; i < frames.size(0); ++i) {
    // Keep the immutable tensor storage alive until FFmpeg drops its last
    // reference.
    av_frame_unref(frame);
    const int64_t pixels = static_cast<int64_t>(height) * width;
    auto owner = std::make_unique<torch::Tensor>(frames);
    auto* buf = av_buffer_create(
        const_cast<uint8_t*>(src),
        pixels * 3 / 2,
        [](void* opaque, uint8_t*) {
          delete static_cast<torch::Tensor*>(opaque);
        },
        owner.get(),
        AV_BUFFER_FLAG_READONLY);
    require(buf, "Cannot reference NV12 frame");
    owner.release();
    frame->format = AV_PIX_FMT_NV12;
    frame->width = width;
    frame->height = height;
    frame->buf[0] = buf;
    frame->data[0] = buf->data;
    frame->data[1] = buf->data + pixels;
    frame->linesize[0] = width;
    frame->linesize[1] = width;
    src += pixels * 3 / 2;
    impl_->publish_audio();
    frame->pts = impl_->frames++;
    require(impl_->send_frame(frame), "H.264 encode failed");
  }
}

void Nv12Mp4Encoder::write_audio(const torch::Tensor& samples) {
  require(impl_ && impl_->audio_index >= 0 && impl_->audio_packets.empty() &&
              samples.device().is_cpu() && samples.is_contiguous() &&
              samples.scalar_type() == torch::kFloat32 && samples.dim() == 2 &&
              samples.size(0) == 2 && samples.size(1) > 0,
          "Expected a stereo FP32 CPU tensor");
  require(impl_->audio.encode(samples,
                              impl_->audio_time_base,
                              impl_->audio_index,
                              impl_->audio_packets),
          "AAC encode failed");
  impl_->audio_ready.store(true, std::memory_order_release);
}

torch::Tensor Nv12Mp4Encoder::finish() {
  require(impl_ && impl_->frames > 0 &&
              (impl_->audio_index < 0 || !impl_->audio_packets.empty()),
          "Missing MP4 frames or audio");
  auto writer = std::move(impl_);
  return writer->close();
}

}  // namespace xllm
