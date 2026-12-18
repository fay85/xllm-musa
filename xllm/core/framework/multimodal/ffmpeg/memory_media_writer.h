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

#include <glog/logging.h>
#include <torch/types.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/opt.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
}

namespace xllm::media_detail {
// ---- MemoryMediaWriter (in-memory encoding base class) ----

struct MemWriteCtx {
  std::vector<uint8_t>* buf;
  int64_t pos;
};

struct Writer {
  static int32_t write(void* opaque, uint8_t* buf, int32_t buf_size) {
    auto* mc = static_cast<MemWriteCtx*>(opaque);
    int64_t end_pos = mc->pos + buf_size;
    if (end_pos > static_cast<int64_t>(mc->buf->size())) {
      mc->buf->resize(static_cast<size_t>(end_pos), 0);
    }
    std::memcpy(mc->buf->data() + mc->pos, buf, static_cast<size_t>(buf_size));
    mc->pos = end_pos;
    return buf_size;
  }

  static int64_t seek(void* opaque, int64_t offset, int32_t whence) {
    auto* mc = static_cast<MemWriteCtx*>(opaque);
    if (whence == AVSEEK_SIZE) {
      return static_cast<int64_t>(mc->buf->size());
    }
    int64_t pos = 0;
    switch (whence) {
      case SEEK_SET:
        pos = offset;
        break;
      case SEEK_CUR:
        pos = mc->pos + offset;
        break;
      case SEEK_END:
        pos = static_cast<int64_t>(mc->buf->size()) + offset;
        break;
      default:
        return AVERROR(EINVAL);
    }
    if (pos < 0) {
      return AVERROR(EINVAL);
    }
    mc->pos = pos;
    return pos;
  }
};

class MemoryMediaWriter {
 public:
  MemoryMediaWriter() = default;

  virtual ~MemoryMediaWriter() {
    if (pkt_) {
      av_packet_free(&pkt_);
    }
    if (codec_ctx_) {
      avcodec_free_context(&codec_ctx_);
    }
    if (fmt_ctx_) {
      if (!finished_) {
        av_write_trailer(fmt_ctx_);
      }
      avformat_free_context(fmt_ctx_);
    }
    if (avio_ctx_) {
      av_freep(&avio_ctx_->buffer);
      avio_context_free(&avio_ctx_);
    }
  }

 protected:
  // Initializes the output format context and in-memory AVIO writer.
  bool init_memory_output_context(const char* format) {
    constexpr int32_t kAvioBufferSize = 1 << 16;
    uint8_t* avio_buffer =
        static_cast<uint8_t*>(av_malloc(static_cast<size_t>(kAvioBufferSize)));
    if (avio_buffer == nullptr) {
      return false;
    }

    avio_ctx_ = avio_alloc_context(avio_buffer,
                                   kAvioBufferSize,
                                   1,
                                   &write_ctx_,
                                   nullptr,
                                   &Writer::write,
                                   &Writer::seek);
    if (avio_ctx_ == nullptr) {
      av_freep(reinterpret_cast<void**>(&avio_buffer));
      return false;
    }
    avio_ctx_->seekable = AVIO_SEEKABLE_NORMAL;

    const AVOutputFormat* output_format =
        av_guess_format(format, nullptr, nullptr);
    if (output_format == nullptr) {
      LOG(ERROR) << "MemoryMediaWriter: no muxer for " << format;
      return false;
    }

    if (avformat_alloc_output_context2(
            &fmt_ctx_, output_format, nullptr, nullptr) < 0 ||
        fmt_ctx_ == nullptr) {
      return false;
    }
    fmt_ctx_->pb = avio_ctx_;
    fmt_ctx_->flags |= AVFMT_FLAG_CUSTOM_IO;
    return true;
  }

  bool init(const char* format,
            AVCodecID codec_id,
            int32_t width,
            int32_t height,
            double fps,
            AVPixelFormat pix_fmt,
            AVDictionary** opts = nullptr,
            bool defer_header = false) {
    const AVCodec* codec = avcodec_find_encoder(codec_id);
    if (!codec) {
      LOG(ERROR) << "MemoryMediaWriter: encoder not found, codec_id="
                 << avcodec_get_name(codec_id);
      return false;
    }

    if (!init_memory_output_context(format)) {
      return false;
    }

    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
      return false;
    }

    codec_ctx_->width = width;
    codec_ctx_->height = height;
    codec_ctx_->time_base = {1, static_cast<int32_t>(std::llround(fps))};
    codec_ctx_->framerate = {static_cast<int32_t>(std::llround(fps)), 1};
    codec_ctx_->pix_fmt = pix_fmt;
    if (pix_fmt == AV_PIX_FMT_NV12) {
      codec_ctx_->color_range = AVCOL_RANGE_MPEG;
      codec_ctx_->colorspace = AVCOL_SPC_SMPTE170M;
      fmt_ctx_->max_interleave_delta = 0;
    }

    if (fmt_ctx_->oformat->flags & AVFMT_GLOBALHEADER) {
      codec_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }

    if (avcodec_open2(codec_ctx_, codec, opts) < 0) {
      LOG(ERROR) << "MemoryMediaWriter: avcodec_open2 failed for "
                 << codec->name;
      return false;
    }

    stream_ = avformat_new_stream(fmt_ctx_, nullptr);
    if (!stream_) {
      return false;
    }
    stream_->time_base = codec_ctx_->time_base;
    if (avcodec_parameters_from_context(stream_->codecpar, codec_ctx_) < 0) {
      return false;
    }

    if (!defer_header && avformat_write_header(fmt_ctx_, nullptr) < 0) {
      LOG(ERROR) << "MemoryMediaWriter: avformat_write_header failed";
      return false;
    }

    pkt_ = av_packet_alloc();
    if (!pkt_) {
      return false;
    }

    LOG(INFO) << "MemoryMediaWriter: initialized " << codec->name << " ["
              << format << "] " << width << "x" << height << " @ " << fps
              << " fps";
    return true;
  }

  bool send_frame(AVFrame* frame) {
    if (avcodec_send_frame(codec_ctx_, frame) < 0) {
      return false;
    }
    return drain_packets();
  }

  bool finish() {
    avcodec_send_frame(codec_ctx_, nullptr);
    if (!drain_packets()) {
      return false;
    }
    av_write_trailer(fmt_ctx_);
    finished_ = true;
    return true;
  }

  std::vector<uint8_t> take_output() { return std::move(out_buf_); }

  AVCodecContext* codec_ctx() { return codec_ctx_; }
  AVStream* stream() { return stream_; }

  bool drain_packets() {
    while (avcodec_receive_packet(codec_ctx_, pkt_) == 0) {
      if (pkt_->duration == 0) {
        pkt_->duration = av_rescale_q(
            1, av_inv_q(codec_ctx_->framerate), codec_ctx_->time_base);
      }
      av_packet_rescale_ts(pkt_, codec_ctx_->time_base, stream_->time_base);
      pkt_->stream_index = stream_->index;
      if (av_interleaved_write_frame(fmt_ctx_, pkt_) < 0) {
        av_packet_unref(pkt_);
        return false;
      }
      av_packet_unref(pkt_);
    }
    return true;
  }

  AVFormatContext* fmt_ctx_ = nullptr;
  AVIOContext* avio_ctx_ = nullptr;
  AVCodecContext* codec_ctx_ = nullptr;
  AVPacket* pkt_ = nullptr;
  AVStream* stream_ = nullptr;
  MemWriteCtx write_ctx_{&out_buf_, 0};
  std::vector<uint8_t> out_buf_;
  bool finished_ = false;
};

class MemoryAudioWriter {
 public:
  MemoryAudioWriter() = default;

  ~MemoryAudioWriter() {
    av_frame_free(&frame_);
    swr_free(&swr_ctx_);
    avcodec_free_context(&codec_ctx_);
  }

  // Set up the AAC encoder and a FLTP -> codec-format resampler for
  // `channels` planar-float input at `sample_rate`.
  bool open(int32_t sample_rate, int32_t channels, bool global_header) {
    const AVCodec* codec = avcodec_find_encoder(AV_CODEC_ID_AAC);
    if (!codec) {
      LOG(ERROR) << "MemoryAudioWriter: AAC encoder not available";
      return false;
    }
    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
      return false;
    }
    codec_ctx_->bit_rate = 192000;
    codec_ctx_->sample_rate = sample_rate;
    codec_ctx_->time_base = {1, sample_rate};
    codec_ctx_->sample_fmt = AV_SAMPLE_FMT_FLTP;
    if (codec->sample_fmts) {
      codec_ctx_->sample_fmt = codec->sample_fmts[0];
      for (const AVSampleFormat* sample_fmt = codec->sample_fmts;
           *sample_fmt != AV_SAMPLE_FMT_NONE;
           ++sample_fmt) {
        if (*sample_fmt == AV_SAMPLE_FMT_FLTP) {
          codec_ctx_->sample_fmt = *sample_fmt;
          break;
        }
      }
    }
    av_channel_layout_default(&codec_ctx_->ch_layout, channels);
    if (global_header) {
      codec_ctx_->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }
    if (avcodec_open2(codec_ctx_, codec, nullptr) < 0) {
      LOG(ERROR) << "MemoryAudioWriter: failed to open AAC encoder";
      return false;
    }

    AVChannelLayout input_layout;
    av_channel_layout_default(&input_layout, channels);
    const bool swr_ok = swr_alloc_set_opts2(&swr_ctx_,
                                            &codec_ctx_->ch_layout,
                                            codec_ctx_->sample_fmt,
                                            sample_rate,
                                            &input_layout,
                                            AV_SAMPLE_FMT_FLTP,
                                            sample_rate,
                                            0,
                                            nullptr) >= 0 &&
                        swr_ctx_ && swr_init(swr_ctx_) >= 0;
    av_channel_layout_uninit(&input_layout);
    if (!swr_ok) {
      LOG(ERROR) << "MemoryAudioWriter: failed to initialize audio resampler";
      return false;
    }

    frame_size_ = codec_ctx_->frame_size > 0 ? codec_ctx_->frame_size : 1024;
    frame_ = av_frame_alloc();
    if (!frame_) {
      return false;
    }
    frame_->format = codec_ctx_->sample_fmt;
    frame_->sample_rate = sample_rate;
    frame_->nb_samples = frame_size_;
    if (av_channel_layout_copy(&frame_->ch_layout, &codec_ctx_->ch_layout) <
            0 ||
        av_frame_get_buffer(frame_, 0) < 0) {
      return false;
    }
    channels_ = channels;
    return true;
  }

  // Create the output audio stream in `out` from the opened encoder.
  AVStream* add_stream(AVFormatContext* out) {
    AVStream* stream = avformat_new_stream(out, nullptr);
    if (!stream) {
      return nullptr;
    }
    stream->time_base = codec_ctx_->time_base;
    if (avcodec_parameters_from_context(stream->codecpar, codec_ctx_) < 0) {
      return nullptr;
    }
    return stream;
  }

  // Encode a [channels, samples] float32 CPU tensor into AAC packets rescaled
  // to `stream_tb` and tagged with `stream_index`.
  bool encode(const torch::Tensor& audio,
              AVRational stream_tb,
              int32_t stream_index,
              std::vector<AVPacket*>& packets) {
    const int64_t samples = audio.size(1);
    const float* audio_ptr = audio.data_ptr<float>();
    AVPacket* packet = av_packet_alloc();
    if (!packet) {
      return false;
    }
    bool encoding_succeeded = true;
    auto drain = [&]() {
      while (avcodec_receive_packet(codec_ctx_, packet) == 0) {
        AVPacket* out_packet = av_packet_clone(packet);
        av_packet_unref(packet);
        if (!out_packet) {
          encoding_succeeded = false;
          return;
        }
        av_packet_rescale_ts(out_packet, codec_ctx_->time_base, stream_tb);
        out_packet->stream_index = stream_index;
        packets.push_back(out_packet);
      }
    };

    int64_t sample_offset = 0;
    int64_t audio_pts = 0;
    while (sample_offset < samples) {
      if (av_frame_make_writable(frame_) < 0 ||
          av_samples_set_silence(
              frame_->data, 0, frame_size_, channels_, codec_ctx_->sample_fmt) <
              0) {
        encoding_succeeded = false;
        break;
      }
      const int32_t valid_samples = static_cast<int32_t>(
          std::min<int64_t>(frame_size_, samples - sample_offset));
      const uint8_t* input_data[AV_NUM_DATA_POINTERS] = {};
      for (int32_t channel = 0; channel < channels_; ++channel) {
        input_data[channel] = reinterpret_cast<const uint8_t*>(
            audio_ptr + channel * samples + sample_offset);
      }
      if (swr_convert(
              swr_ctx_, frame_->data, frame_size_, input_data, valid_samples) <
          0) {
        LOG(ERROR) << "MemoryAudioWriter: audio conversion failed";
        encoding_succeeded = false;
        break;
      }
      frame_->nb_samples = frame_size_;
      frame_->pts = audio_pts;
      if (avcodec_send_frame(codec_ctx_, frame_) < 0) {
        encoding_succeeded = false;
        break;
      }
      drain();
      if (!encoding_succeeded) {
        break;
      }
      sample_offset += valid_samples;
      audio_pts += frame_size_;
    }

    if (encoding_succeeded && sample_offset >= samples &&
        avcodec_send_frame(codec_ctx_, nullptr) >= 0) {
      drain();
    } else {
      encoding_succeeded = false;
    }
    av_packet_free(&packet);
    return encoding_succeeded && !packets.empty();
  }

 private:
  AVCodecContext* codec_ctx_ = nullptr;
  SwrContext* swr_ctx_ = nullptr;
  AVFrame* frame_ = nullptr;
  int32_t frame_size_ = 1024;
  int32_t channels_ = 0;
};

}  // namespace xllm::media_detail
