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
#include "core/framework/multimodal/mm_codec.h"

#ifdef USE_NPU
#include "core/framework/multimodal/dvpp_media_backend.h"
#endif

#include <google/protobuf/map.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <thread>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/cpu.h>
#include <libavutil/display.h>
#include <libavutil/intreadwrite.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

#include "core/framework/config/multimodal_config.h"
#include "core/framework/multimodal/ffmpeg/memory_media_writer.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/util/scope_guard.h"

namespace xllm {

namespace {
constexpr size_t kMaxImageBytes = 16 * 1024 * 1024;
constexpr size_t kMaxImageHeaderBytes = 16 * 1024;
constexpr size_t kDataUrlOverheadBytes = 256;
constexpr size_t kMaxHeaderCount = 32;

bool valid_bounded_media_source(
    std::string_view url,
    size_t byte_count,
    const google::protobuf::Map<std::string, std::string>& headers,
    std::string_view data_url_prefix) {
  if (byte_count > kMaxImageBytes ||
      url.size() > ((kMaxImageBytes + 2) / 3) * 4 + kDataUrlOverheadBytes) {
    return false;
  }
  if (headers.size() > kMaxHeaderCount) {
    return false;
  }
  size_t header_bytes = 0;
  for (const auto& [key, value] : headers) {
    header_bytes += key.size() + value.size();
    if (key.empty() || key.find_first_of("\r\n:") != std::string_view::npos ||
        value.find_first_of("\r\n") != std::string_view::npos) {
      return false;
    }
  }
  if (header_bytes > kMaxImageHeaderBytes) {
    return false;
  }
  return byte_count != 0 || url.starts_with("http://") ||
         url.starts_with("https://") || url.starts_with(data_url_prefix);
}

}  // namespace

Status decode_media_input(const proto::MMInputData& source,
                          MMContent& content) {
  const std::string& type = source.type();
  const auto decode = [&](const auto& input,
                          std::string_view data_url_prefix,
                          auto& output) -> Status {
    const std::string_view url = input.url();
    if (url.starts_with("data:") && !url.starts_with(data_url_prefix)) {
      return {StatusCode::INVALID_ARGUMENT, "Mismatched media data URL"};
    }
    if (!valid_bounded_media_source(url, 0, input.headers(), data_url_prefix)) {
      return {StatusCode::INVALID_ARGUMENT, "Invalid bounded media source"};
    }
    content.type = type;
    output.url = input.url();
    output.headers.clear();
    output.headers.reserve(input.headers().size());
    for (const auto& [key, value] : input.headers()) {
      output.headers.emplace(key, value);
    }
    return {};
  };
  if (type == "image_url" && source.has_image_url()) {
    return decode(source.image_url(), "data:image/", content.image_url);
  }
  if (type == "video_url" && source.has_video_url()) {
    return decode(source.video_url(), "data:video/", content.video_url);
  }
  if (type == "audio_url" && source.has_audio_url()) {
    return decode(source.audio_url(), "data:audio/", content.audio_url);
  }
  return {StatusCode::INVALID_ARGUMENT, "Missing Native media source"};
}

Status decode_image_media_input(const proto::ImageMediaInput& image,
                                MMContent& content,
                                std::string& payload) {
  if (image.content_case() == proto::ImageMediaInput::CONTENT_NOT_SET ||
      (image.has_data() && image.data().empty()) ||
      !valid_bounded_media_source(
          image.url(), image.data().size(), image.headers(), "data:image/")) {
    return {StatusCode::INVALID_ARGUMENT, "Invalid image input"};
  }
  content.type = "image_url";
  auto& url = content.image_url;
  if (image.has_data()) {
    url.url = "data:image/jpeg;binary," + std::to_string(payload.size()) + "," +
              std::to_string(image.data().size());
    payload.append(image.data());
  } else {
    url.url = image.url();
  }
  url.headers.clear();
  url.headers.reserve(image.headers_size());
  for (const auto& [key, value] : image.headers()) {
    url.headers.emplace(key, value);
  }
  return {};
}

bool encode_prepared_media_metadata(const MMData& data,
                                    proto::MMDataEntry* output,
                                    bool include_tensors) {
  if (!data.hold<MMItemVec>() ||
      !mmdata_entry_to_proto(data, output, include_tensors)) {
    return false;
  }

  // Service validates the union of source types. An embedded audio track
  // contributes tokens but does not add a separate audio source.
  uint32_t types = MMType::NONE;
  for (int32_t i = 0; i < output->items_size(); ++i) {
    auto* item = output->mutable_items(i);
    types |= item->type();
    item->set_mm_item_index(static_cast<uint32_t>(i));
  }
  output->set_type(types);
  return true;
}

Status decode_prepared_multimodal_input(const proto::MultimodalPrompt& prompt,
                                        PreparedMultimodalInput& output) {
  PreparedMultimodalInput input;
  input.token_ids.assign(prompt.token_ids().begin(), prompt.token_ids().end());
  // Local prompt processing rebuilds the token masks.
  auto decoded = proto_to_mmdata_entry(prompt.mm_data(),
                                       /*decode_token_mask=*/false);
  if (!decoded) {
    return {StatusCode::INVALID_ARGUMENT, "Invalid prepared media metadata"};
  }
  input.metadata = std::move(*decoded);
  if (!prompt.prompt_text().empty()) {
    input.prompt = prompt.prompt_text();
  }
  input.media.reserve(prompt.sources_size());
  for (const auto& source : prompt.sources()) {
    MMContent content("text", "");
    Status status = decode_media_input(source.media(), content);
    if (!status.ok()) {
      return status;
    }
    input.media.emplace_back(std::move(content));
  }
  output = std::move(input);
  return {};
}

namespace {

// Downstream multimodal preprocess expects a 3-channel RGB image. For BGRA
// input, composite alpha onto the configured RGB background.
void blend_bgra_to_rgb(const cv::Mat& image,
                       cv::Mat& rgb_image,
                       const std::array<uint8_t, 3>& background) {
  rgb_image = cv::Mat(image.rows, image.cols, CV_8UC3);

  for (int32_t row = 0; row < image.rows; ++row) {
    const cv::Vec4b* src_row = image.ptr<cv::Vec4b>(row);
    cv::Vec3b* dst_row = rgb_image.ptr<cv::Vec3b>(row);

    for (int32_t col = 0; col < image.cols; ++col) {
      const float alpha = src_row[col][3] / 255.0f;
      const float blue = src_row[col][0];
      const float green = src_row[col][1];
      const float red = src_row[col][2];

      dst_row[col][0] = static_cast<uint8_t>(
          std::round(red * alpha + background[0] * (1.0f - alpha)));
      dst_row[col][1] = static_cast<uint8_t>(
          std::round(green * alpha + background[1] * (1.0f - alpha)));
      dst_row[col][2] = static_cast<uint8_t>(
          std::round(blue * alpha + background[2] * (1.0f - alpha)));
    }
  }
}

// OpenCV decodes different image formats into different channel layouts:
// 1 channel -> GRAY, 3 channels -> BGR, 4 channels -> BGRA. Normalize them
// here so the decoder path always returns a 3-channel RGB image.
void convert_decoded_image_to_rgb(const cv::Mat& image,
                                  cv::Mat& rgb_image,
                                  const std::array<uint8_t, 3>& background) {
  const int32_t channels = image.channels();

  if (channels == 4) {
    blend_bgra_to_rgb(image, rgb_image, background);
  } else if (channels == 3) {
    cv::cvtColor(image, rgb_image, cv::COLOR_BGR2RGB);
  } else if (channels == 1) {
    cv::cvtColor(image, rgb_image, cv::COLOR_GRAY2RGB);
  } else {
    LOG(FATAL) << "unsupported channel count: " << channels;
  }
}

bool use_neon_rgba_for_video(const AVFrame& frame) {
#if defined(__aarch64__) && LIBSWSCALE_VERSION_MAJOR == 7
  return (av_get_cpu_flags() & AV_CPU_FLAG_NEON) &&
         frame.format == AV_PIX_FMT_YUV420P &&
         frame.color_range != AVCOL_RANGE_JPEG && frame.width % 16 == 0 &&
         frame.height % 2 == 0;
#else
  return false;
#endif
}

struct VideoColorConversion {
  int32_t width;
  int32_t height;
  AVPixelFormat input;
  AVPixelFormat output;
  AVColorSpace colorspace;
  AVColorRange range;
  AVChromaLocation chroma;

  bool operator==(const VideoColorConversion&) const = default;
};

SwsContext* make_opencv_color_context(const VideoColorConversion& color) {
  const auto* desc = av_pix_fmt_desc_get(color.input);
  if (!desc) {
    return nullptr;
  }
  auto* context = sws_alloc_context();
  if (!context) {
    return nullptr;
  }
  const auto chroma = color.chroma == AVCHROMA_LOC_UNSPECIFIED
                          ? AVCHROMA_LOC_CENTER
                          : color.chroma;
  int32_t chroma_x = 0;
  int32_t chroma_y = 0;
  if (av_chroma_location_enum_to_pos(&chroma_x, &chroma_y, chroma) == 0) {
    av_opt_set_int(context,
                   "src_h_chr_pos",
                   chroma_x * ((1 << desc->log2_chroma_w) - 1),
                   0);
    av_opt_set_int(context,
                   "src_v_chr_pos",
                   chroma_y * ((1 << desc->log2_chroma_h) - 1),
                   0);
  }
  av_opt_set_int(context, "srcw", color.width, 0);
  av_opt_set_int(context, "srch", color.height, 0);
  av_opt_set_int(context, "dstw", color.width, 0);
  av_opt_set_int(context, "dsth", color.height, 0);
  av_opt_set_pixel_fmt(context, "src_format", color.input, 0);
  av_opt_set_pixel_fmt(context, "dst_format", color.output, 0);
  const bool full_range = color.range == AVCOL_RANGE_JPEG;
  av_opt_set_int(context, "src_range", full_range, 0);
  av_opt_set_int(context, "sws_flags", SWS_BICUBIC, 0);
  if (sws_init_context(context, nullptr, nullptr) < 0 ||
      sws_setColorspaceDetails(context,
                               sws_getCoefficients(color.colorspace),
                               full_range,
                               sws_getCoefficients(SWS_CS_DEFAULT),
                               1,
                               0,
                               1 << 16,
                               1 << 16) < 0) {
    sws_freeContext(context);
    return nullptr;
  }
  return context;
}

std::optional<cv::RotateFlags> get_video_rotation(
    const AVCodecParameters& params) {
  const AVPacketSideData* side_data =
      av_packet_side_data_get(params.coded_side_data,
                              params.nb_coded_side_data,
                              AV_PKT_DATA_DISPLAYMATRIX);
  std::array<int32_t, 9> matrix{};
  if (!side_data || side_data->size < sizeof(matrix)) {
    return std::nullopt;
  }
  std::memcpy(matrix.data(), side_data->data, sizeof(matrix));
  const double angle = -av_display_rotation_get(matrix.data());
  if (!std::isfinite(angle)) {
    return std::nullopt;
  }
  switch (std::lround(angle)) {
    case 90:
      return cv::ROTATE_90_CLOCKWISE;
    case -90:
      return cv::ROTATE_90_COUNTERCLOCKWISE;
    case -180:
    case 180:
      return cv::ROTATE_180;
    default:
      return std::nullopt;
  }
}

std::atomic_flag parallel_video_decoder_in_use{};

}  // namespace

MemoryMediaInput::~MemoryMediaInput() {
  avformat_close_input(&format_);
  if (io_) {
    av_freep(&io_->buffer);
    avio_context_free(&io_);
  }
}

bool MemoryMediaInput::open() {
  if (data_.size() > static_cast<size_t>(INT64_MAX) || io_) {
    return false;
  }
  constexpr int32_t kBufferSize = 1 << 16;
  auto* buffer = static_cast<uint8_t*>(av_malloc(kBufferSize));
  if (!buffer) {
    return false;
  }
  io_ = avio_alloc_context(buffer, kBufferSize, 0, this, read, nullptr, seek);
  if (!io_) {
    av_free(buffer);
    return false;
  }
  format_ = avformat_alloc_context();
  if (!format_) {
    return false;
  }
  io_->seekable = AVIO_SEEKABLE_NORMAL;
  format_->pb = io_;
  format_->flags |= AVFMT_FLAG_CUSTOM_IO;
  return avformat_open_input(&format_, nullptr, nullptr, nullptr) >= 0 &&
         avformat_find_stream_info(format_, nullptr) >= 0;
}

int32_t MemoryMediaInput::read(void* opaque, uint8_t* output, int32_t size) {
  auto& self = *static_cast<MemoryMediaInput*>(opaque);
  if (size <= 0) {
    return AVERROR(EINVAL);
  }
  const size_t count =
      std::min(static_cast<size_t>(size), self.data_.size() - self.position_);
  if (count == 0) {
    return AVERROR_EOF;
  }
  std::memcpy(output, self.data_.data() + self.position_, count);
  self.position_ += count;
  return static_cast<int32_t>(count);
}

int64_t MemoryMediaInput::seek(void* opaque, int64_t offset, int32_t whence) {
  auto& self = *static_cast<MemoryMediaInput*>(opaque);
  whence &= ~AVSEEK_FORCE;
  if (whence == AVSEEK_SIZE) {
    return static_cast<int64_t>(self.data_.size());
  }
  int64_t base = 0;
  if (whence == SEEK_CUR) {
    base = self.position_;
  } else if (whence == SEEK_END) {
    base = static_cast<int64_t>(self.data_.size());
  } else if (whence != SEEK_SET) {
    return AVERROR(EINVAL);
  }
  if (offset < -base ||
      offset > static_cast<int64_t>(self.data_.size()) - base) {
    return AVERROR(EINVAL);
  }
  self.position_ = base + offset;
  return self.position_;
}

class MemoryMediaReader {
 public:
  MemoryMediaReader(const uint8_t* data, size_t size)
      : input_(std::string_view(reinterpret_cast<const char*>(data), size)) {}

  ~MemoryMediaReader() {
    if (frm_) {
      av_frame_free(&frm_);
    }
    if (pkt_) {
      av_packet_free(&pkt_);
    }
    if (codec_ctx_) {
      avcodec_free_context(&codec_ctx_);
    }
    if (parallel_video_decode_) {
      parallel_video_decoder_in_use.clear(std::memory_order_relaxed);
    }
  }

  bool init(AVMediaType type,
            int32_t decoder_threads = 0,
            bool prefer_parallel_video = false) {
    if (!input_.open()) {
      return false;
    }
    fmt_ctx_ = input_.format();

    for (uint32_t i = 0; i < fmt_ctx_->nb_streams; ++i) {
      AVStream* stream = fmt_ctx_->streams[i];
      if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
          !(stream->disposition & AV_DISPOSITION_ATTACHED_PIC)) {
        has_video_stream_ = true;
        break;
      }
    }

    stream_index_ = av_find_best_stream(fmt_ctx_, type, -1, -1, nullptr, 0);
    if (stream_index_ < 0) {
      return false;
    }

    AVStream* st = fmt_ctx_->streams[stream_index_];
    const AVCodec* codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec) {
      return false;
    }

    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
      return false;
    }

    constexpr int32_t kMaxVideoDecoderThreads = 16;
    constexpr int64_t kMinParallelVideoPixels = 1280 * 720;
    constexpr int64_t kMinParallelVideoFrames = 120;
    if (prefer_parallel_video && st->nb_frames >= kMinParallelVideoFrames &&
        static_cast<int64_t>(st->codecpar->width) * st->codecpar->height >=
            kMinParallelVideoPixels &&
        (codec->capabilities & AV_CODEC_CAP_FRAME_THREADS)) {
      const int32_t thread_limit =
          std::min<int32_t>(av_cpu_count(), kMaxVideoDecoderThreads);
      if (thread_limit > decoder_threads) {
        parallel_video_decode_ = !parallel_video_decoder_in_use.test_and_set(
            std::memory_order_relaxed);
        if (parallel_video_decode_) {
          decoder_threads = thread_limit;
        }
      }
    }
    if (decoder_threads > 0) {
      codec_ctx_->thread_count = decoder_threads;
    }
    if (avcodec_parameters_to_context(codec_ctx_, st->codecpar) < 0 ||
        avcodec_open2(codec_ctx_, codec, nullptr) < 0) {
      return false;
    }

    pkt_ = av_packet_alloc();
    frm_ = av_frame_alloc();
    if (!pkt_ || !frm_) {
      return false;
    }

    return true;
  }

  bool decode() {
    CHECK(fmt_ctx_ && codec_ctx_ && pkt_ && frm_) << "ffmpeg init failed";
    CHECK_GE(stream_index_, 0) << "stream index not found";

    // read packets, send to decoder, pull frames
    while (av_read_frame(fmt_ctx_, pkt_) >= 0) {
      if (pkt_->stream_index == stream_index_) {
        if (avcodec_send_packet(codec_ctx_, pkt_) == 0) {
          while (avcodec_receive_frame(codec_ctx_, frm_) == 0) {
            // handle_frame: video->push RGB frame, audio->append PCM
            if (!handle_frame(frm_)) {
              av_packet_unref(pkt_);
              return false;
            }
          }
        }
      }
      av_packet_unref(pkt_);
    }

    // flush decoder at end of stream
    avcodec_send_packet(codec_ctx_, nullptr);
    while (avcodec_receive_frame(codec_ctx_, frm_) == 0) {
      if (!handle_frame(frm_)) {
        return false;
      }
    }

    return true;
  }

  // video->RGB tensor, audio->PCM samples
  virtual bool handle_frame(AVFrame* f) = 0;

 protected:
  MemoryMediaInput input_;
  AVFormatContext* fmt_ctx_ = nullptr;
  AVCodecContext* codec_ctx_ = nullptr;
  AVPacket* pkt_ = nullptr;
  AVFrame* frm_ = nullptr;
  int32_t stream_index_ = -1;
  bool has_video_stream_ = false;
  bool parallel_video_decode_ = false;
};

namespace {

std::atomic<uint64_t> retained_video_bytes{0};

}  // namespace

VideoByteReservation::~VideoByteReservation() {
  retained_video_bytes.fetch_sub(bytes_, std::memory_order_relaxed);
}

bool VideoByteReservation::acquire(uint64_t bytes,
                                   uint64_t limit,
                                   uint64_t total) {
  if (bytes > limit || bytes_ > limit - bytes || bytes > total) {
    return false;
  }
  uint64_t used = retained_video_bytes.load(std::memory_order_relaxed);
  while (used <= total - bytes) {
    if (retained_video_bytes.compare_exchange_weak(
            used, used + bytes, std::memory_order_relaxed)) {
      bytes_ += bytes;
      return true;
    }
  }
  return false;
}

SampledVideoDecodeStatus allocate_sampled_frames(size_t count,
                                                 int32_t height,
                                                 int32_t width,
                                                 bool planar,
                                                 uint64_t max_video_bytes,
                                                 uint64_t max_total_bytes,
                                                 torch::Tensor& frames) {
  using Status = SampledVideoDecodeStatus;
  if (height <= 0 || width <= 0 || count == 0) {
    return Status::DECODE_ERROR;
  }
  const uint64_t frame_bytes = static_cast<uint64_t>(height) * width * 3;
  if (count > std::min(max_video_bytes, max_total_bytes) / frame_bytes) {
    return Status::VIDEO_LIMIT;
  }
  auto reservation = std::make_shared<VideoByteReservation>();
  if (!reservation->acquire(
          count * frame_bytes, max_video_bytes, max_total_bytes)) {
    return Status::BUSY;
  }
  const int64_t n = static_cast<int64_t>(count);
  const std::array<int64_t, 4> shape =
      planar ? std::array<int64_t, 4>{n, 3, height, width}
             : std::array<int64_t, 4>{n, height, width, 3};
  auto owned = torch::empty(shape, torch::kUInt8);
  auto* data = owned.data_ptr<uint8_t>();
  frames = torch::from_blob(
      data,
      shape,
      [owned = std::move(owned),
       reservation = std::move(reservation)](void*) mutable {
        owned.reset();
        reservation.reset();
      },
      torch::kUInt8);
  return Status::SUCCESS;
}

class MemoryVideoReader : public MemoryMediaReader {
 public:
  MemoryVideoReader(const uint8_t* data, size_t size)
      : MemoryMediaReader(data, size) {}

  ~MemoryVideoReader() {
    if (sws_ctx_) {
      sws_freeContext(sws_ctx_);
    }
    if (rgb_frame_) {
      av_frame_free(&rgb_frame_);
    }
  }

  bool init(VideoMetadata& metadata,
            int32_t decoder_threads = 0,
            bool prefer_parallel_video = false) {
    if (!MemoryMediaReader::init(
            AVMEDIA_TYPE_VIDEO, decoder_threads, prefer_parallel_video)) {
      return false;
    }

    // init VideoMetadata
    AVStream* st = fmt_ctx_->streams[stream_index_];
    AVRational r =
        st->avg_frame_rate.num ? st->avg_frame_rate : st->r_frame_rate;
    metadata.fps = (r.num && r.den) ? av_q2d(r) : 0.0;
    metadata.total_num_frames = 0;
    metadata.duration = 0.0;
    return true;
  }

  int32_t frame_count_hint() const {
    const AVStream* stream = fmt_ctx_->streams[stream_index_];
    if (stream->nb_frames > 0 && stream->nb_frames <= INT32_MAX) {
      return static_cast<int32_t>(stream->nb_frames);
    }
    return 0;
  }

  int32_t count_video_packets() {
    int32_t count = 0;
    int32_t result = 0;
    while ((result = av_read_frame(fmt_ctx_, pkt_)) >= 0) {
      const bool is_video = pkt_->stream_index == stream_index_;
      av_packet_unref(pkt_);
      if (!is_video) {
        continue;
      }
      if (count == INT32_MAX) {
        return 0;
      }
      ++count;
    }
    return result == AVERROR_EOF ? count : 0;
  }

  int32_t decoded_count() const { return scan_complete_ ? decoded_count_ : 0; }

  bool scan() {
    selective_ = true;
    scan_complete_ = decode();
    return scan_complete_;
  }

  bool read_sampled(const VideoFrameSelector& select_frames,
                    torch::Tensor& tensor,
                    VideoMetadata& metadata,
                    uint64_t max_video_bytes,
                    uint64_t max_total_bytes) {
    selective_ = true;
    if (select_frames.apply_display_rotation) {
      rotation_ =
          get_video_rotation(*fmt_ctx_->streams[stream_index_]->codecpar);
    }
    planar_selected_frames_ = parallel_video_decode_ && !rotation_;
    match_opencv_rgb_ = select_frames.match_opencv_rgb;
    max_video_bytes_ = std::min(max_video_bytes, max_total_bytes);
    max_total_bytes_ = max_total_bytes;
    selected_ = select_frames(metadata);
    if (!std::is_sorted(selected_.begin(), selected_.end()) ||
        (!selected_.empty() &&
         (selected_.front() < 0 ||
          selected_.back() >= metadata.total_num_frames))) {
      return false;
    }
    selected_.erase(std::unique(selected_.begin(), selected_.end()),
                    selected_.end());
    if (!scan()) {
      return false;
    }
    if (decoded_count_ == metadata.total_num_frames && !selected_.empty() &&
        next_selected_ == selected_.size()) {
      tensor = planar_selected_frames_ ? selected_frames_
                                       : selected_frames_.permute({0, 3, 1, 2});
      metadata.frame_indices = torch::tensor(selected_, torch::kInt64);
      metadata.frames_preselected = true;
      return true;
    }
    return false;
  }

  SampledVideoDecodeStatus sampled_failure() const { return sampled_failure_; }

  bool read(torch::Tensor& tensor, VideoMetadata& metadata) {
    CHECK(frames_.empty()) << "frames is not cleared before read";

    if (!decode()) {
      return false;
    }
    if (frames_.empty()) {
      return false;
    }

    tensor = torch::stack(frames_);  // [T,C,H,W]
    metadata.total_num_frames = static_cast<int32_t>(frames_.size());
    metadata.duration =
        (metadata.fps > 0.0)
            ? static_cast<double>(metadata.total_num_frames) / metadata.fps
            : 0.0;
    return true;
  }

  bool handle_frame(AVFrame* f) override {
    if (!frame_size_) {
      frame_size_.emplace(f->width, f->height);
    } else if (frame_size_->width != f->width ||
               frame_size_->height != f->height) {
      const size_t frame_index =
          selective_ ? static_cast<size_t>(decoded_count_) : frames_.size();
      LOG(ERROR) << "Video frame " << frame_index + 1 << " has dimensions "
                 << f->width << "x" << f->height << ", expected "
                 << frame_size_->width << "x" << frame_size_->height
                 << " (width x height). All video frames must have the same "
                    "dimensions.";
      return false;
    }

    if (selective_) {
      if (decoded_count_ == INT32_MAX) {
        return false;
      }
      const int32_t frame_index = decoded_count_++;
      if (next_selected_ == selected_.size() ||
          selected_[next_selected_] != frame_index) {
        return true;
      }
      if (!prepare_selected_frames(f->height, f->width)) {
        return false;
      }
    }
    const bool use_rgba = match_opencv_rgb_ && use_neon_rgba_for_video(*f);
    const AVPixelFormat output_format = use_rgba            ? AV_PIX_FMT_RGBA
                                        : match_opencv_rgb_ ? AV_PIX_FMT_BGR24
                                                            : AV_PIX_FMT_RGB24;
    const auto input_format = static_cast<AVPixelFormat>(f->format);
    if (match_opencv_rgb_) {
      const VideoColorConversion color{f->width,
                                       f->height,
                                       input_format,
                                       output_format,
                                       f->colorspace,
                                       f->color_range,
                                       f->chroma_location};
      if (!color_conversion_ || *color_conversion_ != color) {
        SwsContext* context = make_opencv_color_context(color);
        if (!context) {
          return false;
        }
        sws_freeContext(sws_ctx_);
        sws_ctx_ = context;
        color_conversion_ = color;
      }
    } else {
      sws_ctx_ = sws_getCachedContext(sws_ctx_,
                                      f->width,
                                      f->height,
                                      input_format,
                                      f->width,
                                      f->height,
                                      output_format,
                                      SWS_BILINEAR,
                                      nullptr,
                                      nullptr,
                                      nullptr);
    }
    if (!sws_ctx_) {
      return false;
    }

    // use an FFmpeg-allocated frame so sws_scale writes into a buffer with the
    // correct padded linesize
    if (!rgb_frame_) {
      rgb_frame_ = av_frame_alloc();
      if (!rgb_frame_) {
        return false;
      }
    }

    // (re)allocate the RGB buffer when input changes
    if (rgb_frame_->width != f->width || rgb_frame_->height != f->height ||
        rgb_frame_->format != output_format || !rgb_frame_->data[0]) {
      av_frame_unref(rgb_frame_);
      rgb_frame_->format = output_format;
      rgb_frame_->width = f->width;
      rgb_frame_->height = f->height;
      if (av_frame_get_buffer(rgb_frame_, 0) < 0) {
        return false;
      }
    }
    if (av_frame_make_writable(rgb_frame_) < 0) {
      return false;
    }

    if (sws_scale(sws_ctx_,
                  f->data,
                  f->linesize,
                  0,
                  f->height,
                  rgb_frame_->data,
                  rgb_frame_->linesize) != f->height) {
      return false;
    }

    if (selective_) {
      return store_selected_frame(output_format);
    }

    // build CHW uint8 tensor
    const int64_t H = f->height;
    const int64_t W = f->width;
    const int64_t src_ls = rgb_frame_->linesize[0];
    constexpr int64_t pixel_stride = 3;

    torch::Tensor rgb =
        torch::from_blob(rgb_frame_->data[0],
                         {3, H, W},  // [C,H,W]
                         {1, src_ls, pixel_stride},
                         torch::TensorOptions().dtype(torch::kUInt8));
    // Ensure each stored frame owns its storage even if the view is contiguous.
    frames_.emplace_back(rgb.is_contiguous() ? rgb.clone() : rgb.contiguous());
    return true;
  }

 private:
  bool prepare_selected_frames(int32_t height, int32_t width) {
    const bool swap_dimensions = rotation_ && *rotation_ != cv::ROTATE_180;
    const int32_t output_width = swap_dimensions ? height : width;
    const int32_t output_height = swap_dimensions ? width : height;
    if (selected_frames_.defined()) {
      return selected_frames_.size(planar_selected_frames_ ? 2 : 1) ==
                 output_height &&
             selected_frames_.size(planar_selected_frames_ ? 3 : 2) ==
                 output_width;
    }
    const auto status = allocate_sampled_frames(selected_.size(),
                                                output_height,
                                                output_width,
                                                planar_selected_frames_,
                                                max_video_bytes_,
                                                max_total_bytes_,
                                                selected_frames_);
    if (status != SampledVideoDecodeStatus::SUCCESS) {
      sampled_failure_ = status;
      return false;
    }
    return true;
  }

  bool store_selected_frame(AVPixelFormat format) {
    const int32_t width = rgb_frame_->width;
    const int32_t height = rgb_frame_->height;
    const int64_t plane_bytes = static_cast<int64_t>(width) * height;
    uint8_t* destination =
        selected_frames_.data_ptr<uint8_t>() + next_selected_ * plane_bytes * 3;
    const bool use_rgba = format == AV_PIX_FMT_RGBA;
    const bool convert = use_rgba || format == AV_PIX_FMT_BGR24;
    const auto conversion = use_rgba ? cv::COLOR_RGBA2RGB : cv::COLOR_BGR2RGB;
    cv::Mat source(height,
                   width,
                   use_rgba ? CV_8UC4 : CV_8UC3,
                   rgb_frame_->data[0],
                   rgb_frame_->linesize[0]);
    if (planar_selected_frames_) {
      const bool bgr = format == AV_PIX_FMT_BGR24;
      std::array<cv::Mat, 4> planes = {
          cv::Mat(height,
                  width,
                  CV_8UC1,
                  destination + (bgr ? 2 * plane_bytes : 0)),
          cv::Mat(height, width, CV_8UC1, destination + plane_bytes),
          cv::Mat(height,
                  width,
                  CV_8UC1,
                  destination + (bgr ? 0 : 2 * plane_bytes)),
          planar_alpha_};
      cv::split(source, planes.data());
      planar_alpha_ = std::move(planes[3]);
    } else if (rotation_) {
      if (convert) {
        cv::cvtColor(source, rotation_buffer_, conversion);
        source = rotation_buffer_;
      }
      cv::Mat rgb(selected_frames_.size(1),
                  selected_frames_.size(2),
                  CV_8UC3,
                  destination);
      cv::rotate(source, rgb, *rotation_);
    } else if (convert) {
      cv::Mat rgb(height, width, CV_8UC3, destination);
      cv::cvtColor(source, rgb, conversion);
    } else {
      const int64_t row_bytes = static_cast<int64_t>(width) * 3;
      for (int32_t row = 0; row < height; ++row) {
        std::memcpy(destination + row * row_bytes,
                    rgb_frame_->data[0] +
                        static_cast<int64_t>(row) * rgb_frame_->linesize[0],
                    row_bytes);
      }
    }
    ++next_selected_;
    return true;
  }

  std::optional<cv::Size> frame_size_;
  SwsContext* sws_ctx_ = nullptr;
  std::optional<VideoColorConversion> color_conversion_;
  AVFrame* rgb_frame_ = nullptr;
  std::vector<torch::Tensor> frames_;
  bool selective_ = false;
  bool match_opencv_rgb_ = false;
  bool planar_selected_frames_ = false;
  uint64_t max_video_bytes_ = 0;
  uint64_t max_total_bytes_ = 0;
  SampledVideoDecodeStatus sampled_failure_ =
      SampledVideoDecodeStatus::DECODE_ERROR;
  bool scan_complete_ = false;
  int32_t decoded_count_ = 0;
  size_t next_selected_ = 0;
  std::vector<int64_t> selected_;
  torch::Tensor selected_frames_;
  std::optional<cv::RotateFlags> rotation_;
  cv::Mat rotation_buffer_;
  cv::Mat planar_alpha_;
};

class MemoryAudioReader : public MemoryMediaReader {
 public:
  MemoryAudioReader(const uint8_t* data,
                    size_t size,
                    int64_t target_sr = 16000,
                    int32_t target_channels = 1)
      : MemoryMediaReader(data, size) {
    target_sr_ = target_sr;
    target_ch_ = target_channels;
  }

  ~MemoryAudioReader() {
    if (swr_ctx_) {
      swr_free(&swr_ctx_);
    }
  }

  bool init(AudioMetadata& metadata) {
    if (!MemoryMediaReader::init(AVMEDIA_TYPE_AUDIO)) {
      return false;
    }

    AVStream* st = fmt_ctx_->streams[stream_index_];
    codec_ctx_->pkt_timebase = st->time_base;

    // setup resampler
    swr_ctx_ = swr_alloc();
    if (!swr_ctx_) {
      return false;
    }

    AVChannelLayout in_layout;
    if (av_channel_layout_copy(&in_layout, &codec_ctx_->ch_layout) < 0) {
      return false;
    }

    AVChannelLayout out_layout;
    av_channel_layout_default(&out_layout, target_ch_);

    if (swr_alloc_set_opts2(&swr_ctx_,
                            &out_layout,
                            AV_SAMPLE_FMT_FLT,
                            target_sr_,
                            &in_layout,
                            codec_ctx_->sample_fmt,
                            codec_ctx_->sample_rate,
                            0,
                            nullptr) < 0) {
      av_channel_layout_uninit(&out_layout);
      av_channel_layout_uninit(&in_layout);
      return false;
    }

    av_channel_layout_uninit(&out_layout);
    av_channel_layout_uninit(&in_layout);

    // Preserve explicit averaging for standalone audio; use FFmpeg for video
    // audio.
    int32_t in_ch = codec_ctx_->ch_layout.nb_channels;
    if (target_ch_ == 1 && in_ch == 2 && !has_video_stream_) {
      constexpr double matrix[2] = {0.5, 0.5};
      if (swr_set_matrix(swr_ctx_, matrix, in_ch) < 0) {
        return false;
      }
    }

    if (swr_init(swr_ctx_) < 0) {
      return false;
    }

    // init AudioMetadata
    metadata.sample_rate = target_sr_;
    metadata.num_channels = target_ch_;
    metadata.duration = 0.0;
    return true;
  }

  bool read(torch::Tensor& tensor, AudioMetadata& metadata) {
    CHECK(swr_ctx_) << "SwrContext is null";
    CHECK(pcm_.empty()) << "PCM buffer is not cleared before read";

    if (!decode()) {
      return false;
    }

    // flush resampler buffered samples after decode
    while (true) {
      if (resample_to_pcm(nullptr, 0) <= 0) {
        break;
      }
    }

    if (pcm_.empty()) {
      return false;
    }

    // Keep decoded audio uniformly shaped as [channels, samples].
    CHECK_EQ(pcm_.size() % static_cast<size_t>(target_ch_), 0);
    const int64_t sample_count =
        static_cast<int64_t>(pcm_.size() / static_cast<size_t>(target_ch_));
    torch::Tensor transposed =
        torch::from_blob(pcm_.data(),
                         {sample_count, target_ch_},
                         torch::TensorOptions().dtype(torch::kFloat32))
            .permute({1, 0});
    // Guarantee an owned contiguous copy without double-copying multi-channel
    // audio.
    tensor = transposed.is_contiguous() ? transposed.clone()
                                        : transposed.contiguous();
    metadata.duration = static_cast<double>(sample_count) / target_sr_;
    metadata.sample_rate = target_sr_;
    metadata.num_channels = target_ch_;
    return true;
  }

  bool handle_frame(AVFrame* f) override {
    return resample_to_pcm((const uint8_t**)f->extended_data, f->nb_samples) >=
           0;
  }

  int32_t resample_to_pcm(const uint8_t** in_data, int32_t nb_samples) {
    int32_t out_nb = swr_get_out_samples(swr_ctx_, nb_samples);
    if (out_nb < 0) {
      return out_nb;
    }
    if (out_nb == 0) {
      return 0;
    }

    const size_t required =
        static_cast<size_t>(out_nb) * static_cast<size_t>(target_ch_);
    if (out_buf_.size() < required) {
      out_buf_.resize(required);
    }
    uint8_t* out_data[1] = {reinterpret_cast<uint8_t*>(out_buf_.data())};

    // convert input frame samples to target format
    int32_t converted =
        swr_convert(swr_ctx_, out_data, out_nb, in_data, nb_samples);
    if (converted < 0) {
      return converted;
    }
    if (converted == 0) {
      return 0;
    }

    // append converted samples to pcm buffer
    const int64_t n = static_cast<int64_t>(converted * target_ch_);
    pcm_.insert(pcm_.end(), out_buf_.data(), out_buf_.data() + n);
    return converted;
  }

 private:
  SwrContext* swr_ctx_ = nullptr;
  int32_t target_sr_ = 16000;
  int32_t target_ch_ = 1;
  std::vector<float> out_buf_;
  std::vector<float> pcm_;
};

namespace {

uint32_t read_image_uint(std::string_view data,
                         size_t offset,
                         size_t count,
                         bool little_endian) {
  uint32_t value = 0;
  for (size_t index = 0; index < count; ++index) {
    const size_t source = little_endian ? count - index - 1 : index;
    value = (value << 8) | static_cast<uint8_t>(data[offset + source]);
  }
  return value;
}

std::optional<cv::Size> jpeg_dimensions(std::string_view data) {
  size_t offset = 2;
  std::optional<cv::Size> dimensions;
  while (offset < data.size()) {
    if (static_cast<uint8_t>(data[offset++]) != 0xff) {
      return std::nullopt;
    }
    while (offset < data.size() && static_cast<uint8_t>(data[offset]) == 0xff) {
      ++offset;
    }
    if (offset >= data.size()) {
      return std::nullopt;
    }
    const uint8_t marker = static_cast<uint8_t>(data[offset++]);
    if (marker == 0xda) {
      return dimensions;
    }
    if (marker == 0xd9 || marker == 0 || marker == 0xd8 ||
        data.size() - offset < 2) {
      return std::nullopt;
    }
    const uint32_t length = read_image_uint(data, offset, 2, false);
    if (length < 2 || length > data.size() - offset) {
      return std::nullopt;
    }
    if (marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 &&
        marker != 0xcc) {
      if (dimensions || length < 8 || data[offset + 2] != 8) {
        return std::nullopt;
      }
      const uint32_t components = static_cast<uint8_t>(data[offset + 7]);
      if ((components != 1 && components != 3 && components != 4) ||
          length != 8 + components * 3) {
        return std::nullopt;
      }
      dimensions = cv::Size(read_image_uint(data, offset + 5, 2, false),
                            read_image_uint(data, offset + 3, 2, false));
    }
    offset += length;
  }
  return std::nullopt;
}

std::optional<cv::Size> webp_dimensions(std::string_view data) {
  if (data.size() < 20 ||
      read_image_uint(data, 4, 4, true) != data.size() - 8) {
    return std::nullopt;
  }
  std::optional<cv::Size> canvas;
  std::optional<cv::Size> dimensions;
  size_t offset = 12;
  while (data.size() - offset >= 8) {
    const std::string_view chunk = data.substr(offset, 4);
    const uint32_t length = read_image_uint(data, offset + 4, 4, true);
    offset += 8;
    if (length > data.size() - offset) {
      return std::nullopt;
    }
    if (chunk == "ANIM" || chunk == "ANMF") {
      return std::nullopt;
    }
    if (chunk == "VP8X") {
      if (canvas || length != 10 || (data[offset] & 2) != 0) {
        return std::nullopt;
      }
      canvas = cv::Size(1 + read_image_uint(data, offset + 4, 3, true),
                        1 + read_image_uint(data, offset + 7, 3, true));
    } else if (chunk == "VP8 ") {
      if (dimensions || length < 10 || (data[offset] & 1) != 0 ||
          data.substr(offset + 3, 3) != "\x9d\x01\x2a") {
        return std::nullopt;
      }
      dimensions =
          cv::Size(read_image_uint(data, offset + 6, 2, true) & 0x3fff,
                   read_image_uint(data, offset + 8, 2, true) & 0x3fff);
    } else if (chunk == "VP8L") {
      if (dimensions || length < 5 ||
          static_cast<uint8_t>(data[offset]) != 0x2f) {
        return std::nullopt;
      }
      const uint32_t bits = read_image_uint(data, offset + 1, 4, true);
      if ((bits >> 29) != 0) {
        return std::nullopt;
      }
      dimensions = cv::Size(1 + (bits & 0x3fff), 1 + ((bits >> 14) & 0x3fff));
    }
    const uint64_t padded_length = static_cast<uint64_t>(length) + (length & 1);
    if (padded_length > data.size() - offset) {
      return std::nullopt;
    }
    offset += padded_length;
  }
  if (offset != data.size() || (canvas && dimensions != canvas)) {
    return std::nullopt;
  }
  return dimensions;
}

std::optional<cv::Size> image_dimensions(std::string_view data) {
  if (data.size() >= 33 && data.substr(0, 8) == "\x89PNG\r\n\x1a\n" &&
      read_image_uint(data, 8, 4, false) == 13 &&
      data.substr(12, 4) == "IHDR") {
    const uint32_t width = read_image_uint(data, 16, 4, false);
    const uint32_t height = read_image_uint(data, 20, 4, false);
    if (width > INT32_MAX || height > INT32_MAX ||
        static_cast<uint8_t>(data[24]) > 8) {
      return std::nullopt;
    }
    constexpr size_t kChunkOverhead = 12;
    for (size_t offset = 33; data.size() - offset >= kChunkOverhead;) {
      const uint32_t length = read_image_uint(data, offset, 4, false);
      const std::string_view type = data.substr(offset + 4, 4);
      if (length > data.size() - offset - kChunkOverhead || type == "acTL" ||
          type == "fcTL" || type == "fdAT") {
        return std::nullopt;
      }
      if (type == "IEND") {
        if (length == 0 && data.size() - offset == kChunkOverhead) {
          return cv::Size(width, height);
        }
        return std::nullopt;
      }
      offset += length + kChunkOverhead;
    }
    return std::nullopt;
  }
  if (data.size() >= 2 && static_cast<uint8_t>(data[0]) == 0xff &&
      static_cast<uint8_t>(data[1]) == 0xd8) {
    return jpeg_dimensions(data);
  }
  if (data.size() >= 12 && data.substr(0, 4) == "RIFF" &&
      data.substr(8, 4) == "WEBP") {
    return webp_dimensions(data);
  }
  return std::nullopt;
}

}  // namespace

MediaRequestBudget::MediaRequestBudget()
    : MediaRequestBudget(
          static_cast<uint64_t>(std::max(
              0,
              MultimodalConfig::get_instance().image_decode_request_mib())) *
          kBytesPerMiB) {}

namespace {

bool reserve_bytes(std::atomic<uint64_t>& used_bytes,
                   uint64_t limit,
                   uint64_t bytes) {
  if (bytes > limit) {
    return false;
  }
  uint64_t used = used_bytes.load(std::memory_order_relaxed);
  while (used <= limit - bytes) {
    if (used_bytes.compare_exchange_weak(
            used, used + bytes, std::memory_order_relaxed)) {
      return true;
    }
  }
  return false;
}

}  // namespace

bool MediaRequestBudget::reserve_image_decode(uint64_t bytes) {
  return reserve_bytes(used_bytes_, max_bytes_, bytes);
}

bool MediaRequestBudget::reserve_encoded(MMType type, uint64_t bytes) {
  const auto& config = MultimodalConfig::get_instance();
  if (!reserve_bytes(encoded_bytes_,
                     static_cast<uint64_t>(config.media_encoded_request_mib()) *
                         kBytesPerMiB,
                     bytes)) {
    return false;
  }
  if (type == MMType::IMAGE &&
      !reserve_bytes(encoded_image_bytes_,
                     static_cast<uint64_t>(config.image_encoded_request_mib()) *
                         kBytesPerMiB,
                     bytes)) {
    encoded_bytes_.fetch_sub(bytes, std::memory_order_relaxed);
    return false;
  }
  return true;
}

bool MediaRequestBudget::admit_image(std::string_view raw_data,
                                     cv::Size& size,
                                     bool* limit_exceeded,
                                     bool* invalid_header) {
  const auto dimensions = image_dimensions(raw_data);
  if (!dimensions || dimensions->width <= 0 || dimensions->height <= 0) {
    if (invalid_header != nullptr) {
      *invalid_header = true;
    }
    const char* format = "unknown";
    if (raw_data.starts_with("BM")) {
      format = "BMP";
    } else if (raw_data.starts_with("GIF")) {
      format = "GIF";
    } else if (raw_data.starts_with("II") || raw_data.starts_with("MM")) {
      format = "TIFF";
    } else if (raw_data.starts_with("\x89PNG")) {
      format = "PNG";
    } else if (raw_data.starts_with("\xff\xd8")) {
      format = "JPEG";
    } else if (raw_data.starts_with("RIFF") && raw_data.size() >= 12 &&
               raw_data.substr(8, 4) == "WEBP") {
      format = "WebP";
    }
    LOG(WARNING) << "Invalid or unsupported image header: format=" << format
                 << ", bytes=" << raw_data.size();
    return false;
  }
  const int64_t pixels =
      static_cast<int64_t>(dimensions->width) * dimensions->height;
  const auto& config = MultimodalConfig::get_instance();
  // Count four decoded 8-bit channels and the converted RGB buffer.
  if (pixels > config.image_decode_max_pixels() ||
      static_cast<uint64_t>(pixels) >
          std::numeric_limits<uint64_t>::max() / kImageDecodeBytesPerPixel ||
      !reserve_image_decode(static_cast<uint64_t>(pixels) *
                            kImageDecodeBytesPerPixel)) {
    if (limit_exceeded != nullptr) {
      *limit_exceeded = true;
    }
    return false;
  }
  size = *dimensions;
  return true;
}

bool OpenCVImageDecoder::decode(std::string_view raw_data,
                                torch::Tensor& t,
                                bool preserve_alpha,
                                MediaRequestBudget* budget,
                                bool* limit_exceeded,
                                bool* invalid_header) {
  t.reset();
  if (limit_exceeded != nullptr) {
    *limit_exceeded = false;
  }
  if (invalid_header != nullptr) {
    *invalid_header = false;
  }
  if (raw_data.empty() ||
      raw_data.size() >
          static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    LOG(ERROR) << "opencv image decode got empty or oversized data";
    return false;
  }
  cv::Size dimensions;
  if (budget && !budget->admit_image(
                    raw_data, dimensions, limit_exceeded, invalid_header)) {
    return false;
  }
  cv::Mat buffer(1,
                 static_cast<int32_t>(raw_data.size()),
                 CV_8UC1,
                 const_cast<char*>(raw_data.data()));
  cv::Mat image;
  try {
    image = cv::imdecode(buffer, cv::IMREAD_UNCHANGED);
  } catch (const cv::Exception& error) {
    LOG(WARNING) << "OpenCV image decode failed, code=" << error.code;
    return false;
  }
  if (budget && (image.size() != dimensions || image.depth() != CV_8U)) {
    return false;
  }
  if (image.empty()) {
    LOG(INFO) << "opencv image decode failed";
    return false;
  }

  if (image.channels() != 1 && image.channels() != 3 && image.channels() != 4) {
    return false;
  }
  if (image.channels() == 4 && image.depth() != CV_8U) {
    return false;
  }
  cv::Mat rgb_image;
  if (preserve_alpha) {
    if (image.channels() == 4) {
      cv::cvtColor(image, rgb_image, cv::COLOR_BGRA2RGBA);
    } else if (image.channels() == 3) {
      cv::cvtColor(image, rgb_image, cv::COLOR_BGR2RGBA);
    } else if (image.channels() == 1) {
      cv::cvtColor(image, rgb_image, cv::COLOR_GRAY2RGBA);
    } else {
      LOG(ERROR) << "Unsupported image channel count: " << image.channels();
      return false;
    }
    if (rgb_image.depth() != CV_8U) {
      LOG(ERROR) << "RGBA DiT inputs currently require 8-bit pixels";
      return false;
    }
  } else {
    const auto background =
        budget != nullptr ? MultimodalConfig::get_instance().image_background()
                          : MultimodalConfig::kDefaultImageBackground;
    if (image.depth() == CV_8U &&
        (image.channels() == 3 || image.channels() == 4)) {
      const int64_t height = image.rows;
      const int64_t width = image.cols;
      const int32_t channels = image.channels();
      t = torch::empty({3, height, width}, torch::dtype(torch::kUInt8));
      uint8_t* red = t.data_ptr<uint8_t>();
      uint8_t* green = red + height * width;
      uint8_t* blue = green + height * width;
      for (int32_t y = 0; y < image.rows; ++y) {
        const uint8_t* src = image.ptr<uint8_t>(y);
        for (int64_t x = 0; x < width; ++x) {
          const int64_t src_offset = x * channels;
          const int64_t dst_offset = static_cast<int64_t>(y) * width + x;
          if (channels == 3) {
            red[dst_offset] = src[src_offset + 2];
            green[dst_offset] = src[src_offset + 1];
            blue[dst_offset] = src[src_offset];
          } else {
            const float alpha = src[src_offset + 3] / 255.0f;
            red[dst_offset] = static_cast<uint8_t>(std::round(
                src[src_offset + 2] * alpha + background[0] * (1.0f - alpha)));
            green[dst_offset] = static_cast<uint8_t>(std::round(
                src[src_offset + 1] * alpha + background[1] * (1.0f - alpha)));
            blue[dst_offset] = static_cast<uint8_t>(std::round(
                src[src_offset] * alpha + background[2] * (1.0f - alpha)));
          }
        }
      }
      return true;
    }
    convert_decoded_image_to_rgb(image, rgb_image, background);
  }

  if (rgb_image.depth() == CV_8U && rgb_image.isContinuous()) {
    t = torch::from_blob(
            rgb_image.data,
            {rgb_image.rows, rgb_image.cols, rgb_image.channels()},
            [owner = rgb_image](void*) mutable { owner.release(); },
            torch::kUInt8)
            .permute({2, 0, 1});
    return true;
  }

  torch::Tensor tensor =
      torch::from_blob(rgb_image.data,
                       {rgb_image.rows, rgb_image.cols, rgb_image.channels()},
                       torch::TensorOptions().dtype(torch::kUInt8));

  t = tensor.permute({2, 0, 1}).clone();  // [C, H, W]
  return true;
}

bool OpenCVImageEncoder::encode(const torch::Tensor& t, std::string& raw_data) {
  if (!valid(t)) {
    return false;
  }

  const int32_t channels = static_cast<int32_t>(t.size(0));
  const int32_t height = static_cast<int32_t>(t.size(1));
  const int32_t width = static_cast<int32_t>(t.size(2));
  cv::Mat mat_8u;
  if (t.scalar_type() == torch::kUInt8) {
    const torch::Tensor contig = t.is_contiguous() ? t : t.contiguous();
    const int64_t plane_size =
        static_cast<int64_t>(height) * static_cast<int64_t>(width);
    uint8_t* data_ptr = const_cast<uint8_t*>(contig.const_data_ptr<uint8_t>());
    std::array<cv::Mat, 4> bgr_planes = {
        cv::Mat(height, width, CV_8UC1, data_ptr + 2 * plane_size),
        cv::Mat(height, width, CV_8UC1, data_ptr + plane_size),
        cv::Mat(height, width, CV_8UC1, data_ptr),
        channels == 4
            ? cv::Mat(height, width, CV_8UC1, data_ptr + 3 * plane_size)
            : cv::Mat(),
    };
    cv::merge(bgr_planes.data(), static_cast<size_t>(channels), mat_8u);
  } else {
    torch::Tensor img = t.permute({1, 2, 0}).contiguous();
    cv::Mat mat(
        height, width, CV_MAKETYPE(CV_32F, channels), img.data_ptr<float>());
    mat.convertTo(mat_8u, CV_MAKETYPE(CV_8U, channels), /*alpha=*/255.0);
    cv::cvtColor(mat_8u,
                 mat_8u,
                 channels == 4 ? cv::COLOR_RGBA2BGRA : cv::COLOR_RGB2BGR);
  }

  std::vector<uchar> data;
  if (!cv::imencode(".png", mat_8u, data)) {
    LOG(ERROR) << "image encode failed";
    return false;
  }

  raw_data.assign(data.begin(), data.end());
  return true;
}

bool OpenCVImageEncoder::valid(const torch::Tensor& t) {
  if (!t.defined() || t.dim() != 3 || (t.size(0) != 3 && t.size(0) != 4)) {
    LOG(ERROR) << "input tensor must be RGB/RGBA CHW tensor";
    return false;
  }

  if (t.size(1) <= 0 || t.size(2) <= 0 ||
      t.size(1) > std::numeric_limits<int32_t>::max() ||
      t.size(2) > std::numeric_limits<int32_t>::max()) {
    LOG(ERROR) << "input tensor must have positive image dimensions";
    return false;
  }

  if (!t.device().is_cpu() || (t.scalar_type() != torch::kFloat32 &&
                               t.scalar_type() != torch::kUInt8)) {
    LOG(ERROR) << "tensor must be cpu float32 or uint8";
    return false;
  }

  return true;
}

namespace {
using Bytes = std::string_view;

uint32_t be32(Bytes bytes, size_t offset = 0) {
  return AV_RB32(bytes.data() + offset);
}

// Reject malformed boxes, including truncated track lists.
template <typename Visitor>
bool visit_boxes(Bytes data, Bytes kind, Visitor visitor) {
  while (!data.empty()) {
    if (data.size() < 8) {
      return false;
    }
    const size_t size = be32(data);
    if (size < 8 || size > data.size()) {
      return false;
    }
    if (data.substr(4, 4) == kind && !visitor(data.substr(8, size - 8))) {
      return false;
    }
    data.remove_prefix(size);
  }
  return true;
}

Bytes atom(Bytes data, Bytes kind) {
  std::optional<Bytes> found;
  const bool valid = visit_boxes(data, kind, [&](Bytes payload) {
    if (found) {
      return false;
    }
    found = payload;
    return true;
  });
  return valid ? found.value_or(Bytes{}) : Bytes{};
}

// FFmpeg applies MP4 edits while demuxing. A stream-copy cut can still report
// the original sample count or start with pictures missing their references.
// Only accept a complete constant-rate timeline. Otherwise let the decoder
// count.
bool complete_timeline(AVFormatContext* format, AVStream* stream) {
  constexpr int64_t kMaxHeaderSamples = 1 << 20;
  const int64_t count = stream->nb_frames;
  const int64_t duration = stream->duration;
  if (count <= 0 || count > kMaxHeaderSamples || stream->start_time < 0 ||
      stream->time_base.num != 1 || duration <= 0 || duration % count != 0 ||
      avformat_index_get_entries_count(stream) != count) {
    return false;
  }
  const int64_t step = duration / count;
  const AVIndexEntry* first = avformat_index_get_entry(stream, /*idx=*/0);
  if (!first || first->flags != AVINDEX_KEYFRAME ||
      first->timestamp > INT64_MAX - duration) {
    return false;
  }
  for (int32_t i = 1; i < count; ++i) {
    const AVIndexEntry* entry = avformat_index_get_entry(stream, i);
    if (!entry || (entry->flags & AVINDEX_DISCARD_FRAME) ||
        entry->timestamp != first->timestamp + i * step) {
      return false;
    }
  }

  AVPacket* packet = av_packet_alloc();
  if (!packet) {
    return false;
  }
  ScopeGuard packet_guard([&packet] { av_packet_free(&packet); });
  // B-frames may arrive out of order. Each presentation slot must occur once,
  // with the first keyframe at the start of the presentation timeline.
  std::vector<bool> seen(count);
  int64_t frames = 0;
  int rc;
  for (; (rc = av_read_frame(format, packet)) >= 0; av_packet_unref(packet)) {
    if (packet->stream_index != stream->index) {
      continue;
    }
    if ((packet->flags & (AV_PKT_FLAG_DISCARD | AV_PKT_FLAG_CORRUPT)) ||
        packet->pts < stream->start_time) {
      return false;
    }
    const int64_t pts = packet->pts - stream->start_time;
    if (frames == 0 && (pts != 0 || !(packet->flags & AV_PKT_FLAG_KEY))) {
      return false;
    }
    if (pts >= duration || pts % step != 0 || seen[pts / step]) {
      return false;
    }
    seen[pts / step] = true;
    ++frames;
  }
  return rc == AVERROR_EOF && frames == count;
}

bool matches_track(Bytes media, const AVStream& stream) {
  const Bytes stbl = atom(atom(media, "minf"), "stbl");
  const Bytes stsd = atom(stbl, "stsd");
  if (stsd.size() < 44 || be32(stsd, 4) != 1 ||
      be32(stsd, 8) != stsd.size() - 8) {
    return false;
  }
  const Bytes codec = stsd.substr(12, 4);
  // A codec crop can change the visible size without updating the single
  // VisualSampleEntry. Keep those streams on the decoder path.
  return (codec == "avc1" || codec == "hvc1" || codec == "hev1") &&
         AV_RB16(stsd.data() + 40) == stream.codecpar->width &&
         AV_RB16(stsd.data() + 42) == stream.codecpar->height;
}
}  // namespace

std::optional<MediaHeader> FFmpegVideoDecoder::probe(std::string_view data) {
  MemoryMediaInput reader(data);
  const Bytes moov = atom(data, "moov");
  // In fragmented MP4 the initial table may cover just the first fragment.
  if (moov.empty() || !atom(moov, "mvex").empty() || !reader.open()) {
    return {};
  }
  auto* format = reader.format();
  const int32_t index =
      av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (index < 0) {
    return {};
  }
  AVStream* stream = format->streams[index];
  const auto* codec = stream->codecpar;
  const AVRational fps = stream->avg_frame_rate.num ? stream->avg_frame_rate
                                                    : stream->r_frame_rate;
  // FFmpeg composes the movie and track transforms.
  if (codec->width <= 0 || codec->height <= 0 || fps.num <= 0 || fps.den <= 0 ||
      av_packet_side_data_get(codec->coded_side_data,
                              codec->nb_coded_side_data,
                              AV_PKT_DATA_DISPLAYMATRIX)) {
    return {};
  }
  bool found = false;
  const bool valid = visit_boxes(moov, "trak", [&](Bytes track) {
    const Bytes media = atom(track, "mdia");
    const Bytes handler = atom(media, "hdlr");
    if (handler.size() < 12) {
      return false;
    }
    if (handler.substr(8, 4) != "vide") {
      return true;
    }
    if (found || !matches_track(media, *stream)) {
      return false;
    }
    found = true;
    return true;
  });
  if (!valid || !found || !complete_timeline(format, stream)) {
    return {};
  }
  MediaHeader header;
  header.width = codec->width;
  header.height = codec->height;
  header.frames = static_cast<int32_t>(stream->nb_frames);
  header.fps = av_q2d(fps);
  return header;
}

bool FFmpegVideoDecoder::decode(std::string_view raw_data,
                                torch::Tensor& t,
                                VideoMetadata& metadata) {
  MemoryVideoReader reader(reinterpret_cast<const uint8_t*>(raw_data.data()),
                           raw_data.size());

  if (!reader.init(metadata) || !reader.read(t, metadata)) {
    LOG(INFO) << "video decode failed";
    return false;
  }
  return true;
}

SampledVideoDecodeStatus FFmpegVideoDecoder::decode_sampled(
    std::string_view raw_data,
    const VideoFrameSelector& select_frames,
    torch::Tensor& tensor,
    VideoMetadata& metadata,
    uint64_t max_video_bytes,
    uint64_t max_total_bytes) {
  using Status = SampledVideoDecodeStatus;
  if (!select_frames) {
    return Status::DECODE_ERROR;
  }
  const auto* bytes = reinterpret_cast<const uint8_t*>(raw_data.data());
  constexpr int32_t kSampledDecoderThreads = 4;
  int32_t observed_frames = 0;
  std::optional<int32_t> packet_count;
  const auto read = [&](int32_t frame_count) {
    MemoryVideoReader reader(bytes, raw_data.size());
    VideoMetadata candidate;
    if (!reader.init(candidate,
                     kSampledDecoderThreads,
                     select_frames.match_opencv_rgb)) {
      return Status::DECODE_ERROR;
    }
    if (!(candidate.fps > 0.0)) {
      if (!select_frames.match_opencv_rgb) {
        return Status::DECODE_ERROR;
      }
      candidate.fps = 24.0;
    }
    candidate.total_num_frames =
        frame_count > 0 ? frame_count : reader.frame_count_hint();
    if (candidate.total_num_frames == 0) {
      packet_count = reader.count_video_packets();
      return Status::DECODE_ERROR;
    }
    candidate.duration = candidate.total_num_frames / candidate.fps;
    if (!reader.read_sampled(select_frames,
                             tensor,
                             candidate,
                             max_video_bytes,
                             max_total_bytes)) {
      if (reader.decoded_count() != candidate.total_num_frames) {
        observed_frames = reader.decoded_count();
      }
      return reader.sampled_failure();
    }
    metadata = std::move(candidate);
    return Status::SUCCESS;
  };
  const auto status = read(0);
  if (!packet_count) {
    return status == Status::DECODE_ERROR && observed_frames > 0
               ? read(observed_frames)
               : status;
  }
  if (*packet_count > 0) {
    const auto packet_status = read(*packet_count);
    if (packet_status == Status::SUCCESS) {
      return packet_status;
    }
    if (observed_frames > 0) {
      return read(observed_frames);
    }
  }
  {
    MemoryVideoReader counter(bytes, raw_data.size());
    VideoMetadata ignored;
    if (!counter.init(
            ignored, kSampledDecoderThreads, select_frames.match_opencv_rgb) ||
        !counter.scan() || counter.decoded_count() <= 0) {
      return Status::DECODE_ERROR;
    }
    observed_frames = counter.decoded_count();
  }
  return read(observed_frames);
}

std::shared_ptr<MediaCodec> MediaCodec::create() {
#ifdef USE_NPU
  if (MultimodalConfig::get_instance().media_backend_type() ==
      MediaBackend::DEVICE) {
    return DvppMediaBackend::get_or_create();
  }
#endif
  return std::make_shared<MediaCodec>();
}

SampledVideoDecodeStatus MediaCodec::decode_video(
    std::string_view raw_data,
    const VideoFrameSelector& select_frames,
    torch::Tensor& tensor,
    VideoMetadata& metadata) {
  FFmpegVideoDecoder cpu;
  if (!select_frames) {
    return cpu.decode(raw_data, tensor, metadata)
               ? SampledVideoDecodeStatus::SUCCESS
               : SampledVideoDecodeStatus::DECODE_ERROR;
  }
  const auto& config = MultimodalConfig::get_instance();
  constexpr uint64_t kMiB = 1024 * 1024;
  const auto limit = config.video_decode_max_mib() * kMiB;
  const auto total = config.video_decode_total_mib() * kMiB;
  if (auto status = decode_video_with_device(
          raw_data, select_frames, tensor, metadata, limit, total)) {
    return *status;
  }
  return cpu.decode_sampled(
      raw_data, select_frames, tensor, metadata, limit, total);
}

// Only the canonical mono PCM header can be interpreted without decoding.
std::optional<MediaHeader> FFmpegAudioDecoder::probe(std::string_view b) {
  const char* p = b.data();
  if (b.size() < 44 || b.substr(0, 4) != "RIFF" ||
      b.substr(8, 8) != "WAVEfmt " || b.substr(36, 4) != "data" ||
      AV_RL32(p + 16) != 16 || AV_RL16(p + 20) != 1 || AV_RL16(p + 22) != 1 ||
      AV_RL32(p + 24) != 16000 || AV_RL16(p + 32) != 2 ||
      AV_RL16(p + 34) != 16 || AV_RL32(p + 40) != b.size() - 44 ||
      b.size() % 2 != 0) {
    return {};
  }
  MediaHeader h;
  h.samples = static_cast<int64_t>((b.size() - 44) / 2);
  return h;
}

bool FFmpegAudioDecoder::decode(std::string_view raw_data,
                                torch::Tensor& t,
                                AudioMetadata& metadata,
                                int64_t target_sr,
                                int32_t target_channels) {
  MemoryAudioReader reader(reinterpret_cast<const uint8_t*>(raw_data.data()),
                           raw_data.size(),
                           target_sr,
                           target_channels);

  if (!reader.init(metadata) || !reader.read(t, metadata)) {
    LOG(INFO) << "audio decode failed";
    return false;
  }
  return true;
}

using media_detail::MemoryAudioWriter;
using media_detail::MemoryMediaWriter;

class MemoryVideoWriter final : public MemoryMediaWriter {
 public:
  MemoryVideoWriter() = default;

  ~MemoryVideoWriter() {
    if (sws_ctx_) {
      sws_freeContext(sws_ctx_);
    }
    if (yuv_frame_) {
      av_frame_free(&yuv_frame_);
    }
  }

  bool write(const torch::Tensor& video,
             double fps,
             const std::string& format,
             std::string& raw_data) {
    if (video.dim() != 4 || video.size(1) != 3) {
      LOG(ERROR) << "MemoryVideoWriter: expects [T,C,H,W] with C=3, got "
                 << video.sizes();
      return false;
    }
    if (!video.device().is_cpu() || (video.scalar_type() != torch::kUInt8 &&
                                     video.scalar_type() != torch::kFloat32)) {
      LOG(ERROR) << "MemoryVideoWriter: expects cpu float32 or uint8 tensor";
      return false;
    }
    if (video.scalar_type() == torch::kUInt8 && !video.is_contiguous()) {
      LOG(ERROR) << "MemoryVideoWriter: expects contiguous uint8 tensor";
      return false;
    }
    const AVPixelFormat src_pix_fmt = video.scalar_type() == torch::kUInt8
                                          ? AV_PIX_FMT_GBRP
                                          : AV_PIX_FMT_RGB24;

    const int64_t T = video.size(0);
    const int64_t H = video.size(2);
    const int64_t W = video.size(3);
    if (T == 0 || H == 0 || W == 0) {
      LOG(ERROR) << "MemoryVideoWriter: empty dimensions T=" << T << " H=" << H
                 << " W=" << W;
      return false;
    }

    AVCodecID codec_id;
    AVPixelFormat pix_fmt;
    AVDictionary* opts = nullptr;

    if (format == "avi") {
      codec_id = AV_CODEC_ID_MJPEG;
      pix_fmt = AV_PIX_FMT_YUVJ420P;
    } else {
      const AVCodec* x264_codec = avcodec_find_encoder_by_name("libx264");

      if (x264_codec) {
        codec_id = x264_codec->id;
        pix_fmt = AV_PIX_FMT_YUV420P;
        av_dict_set(&opts, "crf", "18", 0);
        av_dict_set(&opts, "preset", "veryfast", 0);
        av_dict_set(&opts, "profile", "high", 0);
        av_dict_set(&opts, "level", "4.1", 0);
        LOG(INFO) << "Using libx264 H.264 encoder with CRF=18 preset=veryfast"
                  << " input_dtype="
                  << (video.scalar_type() == torch::kUInt8 ? "uint8"
                                                           : "float32")
                  << " source_pix_fmt="
                  << (video.scalar_type() == torch::kUInt8 ? "gbrp" : "rgb24");
      } else {
        codec_id = AV_CODEC_ID_MPEG4;
        pix_fmt = AV_PIX_FMT_YUV420P;
        av_dict_set(&opts, "mbd", "2", 0);
        LOG(WARNING) << "libx264 not available, using MPEG4 fallback";
      }
    }

    if (!init(format.c_str(),
              codec_id,
              static_cast<int32_t>(W),
              static_cast<int32_t>(H),
              fps,
              pix_fmt,
              &opts)) {
      if (opts) av_dict_free(&opts);
      return false;
    }
    if (opts) av_dict_free(&opts);

    sws_ctx_ = sws_getContext(static_cast<int32_t>(W),
                              static_cast<int32_t>(H),
                              src_pix_fmt,
                              static_cast<int32_t>(W),
                              static_cast<int32_t>(H),
                              pix_fmt,
                              SWS_BILINEAR,
                              nullptr,
                              nullptr,
                              nullptr);
    if (!sws_ctx_) {
      LOG(ERROR) << "MemoryVideoWriter: sws_getContext failed";
      return false;
    }

    yuv_frame_ = av_frame_alloc();
    if (!yuv_frame_) {
      return false;
    }
    yuv_frame_->format = pix_fmt;
    yuv_frame_->width = static_cast<int32_t>(W);
    yuv_frame_->height = static_cast<int32_t>(H);
    if (av_frame_get_buffer(yuv_frame_, 0) < 0) {
      return false;
    }

    const auto encode_frame = [this, H](const uint8_t* const* src_data,
                                        const int32_t* src_linesize,
                                        int64_t pts) -> bool {
      if (av_frame_make_writable(yuv_frame_) < 0) {
        return false;
      }
      sws_scale(sws_ctx_,
                src_data,
                src_linesize,
                /*src_slice_y=*/0,
                static_cast<int32_t>(H),
                yuv_frame_->data,
                yuv_frame_->linesize);
      yuv_frame_->pts = pts;
      return send_frame(yuv_frame_);
    };

    if (video.scalar_type() == torch::kUInt8) {
      const int64_t plane_size = H * W;
      const uint8_t* video_data = video.const_data_ptr<uint8_t>();
      const int32_t src_linesize[AV_NUM_DATA_POINTERS] = {
          static_cast<int32_t>(W),
          static_cast<int32_t>(W),
          static_cast<int32_t>(W),
          0};
      const uint8_t* src_data[AV_NUM_DATA_POINTERS] = {};
      for (int64_t t = 0; t < T; ++t) {
        const uint8_t* frame_data = video_data + t * 3 * plane_size;
        // GBRP planes are G/B/R; the tensor channels are R/G/B.
        src_data[0] = frame_data + plane_size;
        src_data[1] = frame_data + 2 * plane_size;
        src_data[2] = frame_data;
        if (!encode_frame(src_data, src_linesize, t)) {
          return false;
        }
      }
    } else {
      const auto video_acc = video.accessor<float, 4>();
      const int64_t stride = W * 3;
      std::vector<uint8_t> rgb_buf(static_cast<size_t>(H * stride));
      const uint8_t* src_data[AV_NUM_DATA_POINTERS] = {
          rgb_buf.data(), nullptr, nullptr, nullptr};
      const int32_t src_linesize[AV_NUM_DATA_POINTERS] = {
          static_cast<int32_t>(stride), 0, 0, 0};
      for (int64_t t = 0; t < T; ++t) {
        for (int64_t y = 0; y < H; ++y) {
          for (int64_t x = 0; x < W; ++x) {
            rgb_buf[static_cast<size_t>(y * stride + x * 3 + 0)] =
                static_cast<uint8_t>(
                    std::clamp(video_acc[t][0][y][x] * 255.0f, 0.0f, 255.0f));
            rgb_buf[static_cast<size_t>(y * stride + x * 3 + 1)] =
                static_cast<uint8_t>(
                    std::clamp(video_acc[t][1][y][x] * 255.0f, 0.0f, 255.0f));
            rgb_buf[static_cast<size_t>(y * stride + x * 3 + 2)] =
                static_cast<uint8_t>(
                    std::clamp(video_acc[t][2][y][x] * 255.0f, 0.0f, 255.0f));
          }
        }
        if (!encode_frame(src_data, src_linesize, t)) {
          return false;
        }
      }
    }

    if (!finish()) {
      return false;
    }

    auto out = take_output();
    raw_data.assign(out.begin(), out.end());

    LOG(INFO) << "MemoryVideoWriter: encoded " << T << " frames (" << W << "x"
              << H << ") at " << fps << " fps [" << format << "], output "
              << out.size() << " bytes";
    return true;
  }

 private:
  SwsContext* sws_ctx_ = nullptr;
  AVFrame* yuv_frame_ = nullptr;
};

class MemoryVideoAudioWriter final : public MemoryMediaWriter {
 public:
  MemoryVideoAudioWriter() = default;

  bool write(const torch::Tensor& video,
             const torch::Tensor& audio_in,
             double fps,
             int32_t sample_rate,
             const std::string& format,
             std::string& raw_data) {
    // Normalize audio to planar [channels, samples].
    torch::Tensor audio = audio_in.cpu().to(torch::kFloat32).contiguous();
    if (audio.dim() == 1) {
      audio = audio.unsqueeze(0);
    }
    if (audio.dim() != 2 || audio.size(0) <= 0 ||
        audio.size(0) > AV_NUM_DATA_POINTERS || audio.size(1) <= 0 ||
        sample_rate <= 0) {
      LOG(ERROR) << "MemoryVideoAudioWriter: invalid audio tensor "
                 << audio.sizes();
      return false;
    }
    const int32_t channels = static_cast<int32_t>(audio.size(0));

    if (video.scalar_type() == torch::kUInt8) {
      return write_direct_uint8_video(
          video, audio, channels, fps, sample_rate, format, raw_data);
    }
    return write_remuxed_video(
        video, audio, channels, fps, sample_rate, format, raw_data);
  }

 private:
  AVRational video_codec_time_base_{1, 24};

  bool write_remuxed_video(const torch::Tensor& video,
                           const torch::Tensor& audio,
                           int32_t channels,
                           double fps,
                           int32_t sample_rate,
                           const std::string& format,
                           std::string& raw_data) {
    std::string video_data;
    {
      MemoryVideoWriter video_writer;
      if (!video_writer.write(video, fps, format, video_data)) {
        return false;
      }
    }

    if (!init_memory_output_context(format.c_str())) {
      return false;
    }

    AVStream* out_video_stream = nullptr;
    std::vector<AVPacket*> video_packets;
    if (!copy_video_packets(video_data, out_video_stream, video_packets)) {
      free_packets(video_packets);
      return false;
    }

    MemoryAudioWriter audio_writer;
    const bool global_header =
        (fmt_ctx_->oformat->flags & AVFMT_GLOBALHEADER) != 0;
    if (!audio_writer.open(sample_rate, channels, global_header)) {
      free_packets(video_packets);
      return false;
    }
    AVStream* out_audio_stream = audio_writer.add_stream(fmt_ctx_);
    if (!out_audio_stream || avformat_write_header(fmt_ctx_, nullptr) < 0) {
      LOG(ERROR) << "MemoryVideoAudioWriter: failed to initialize mux";
      free_packets(video_packets);
      return false;
    }

    std::vector<AVPacket*> audio_packets;
    if (!audio_writer.encode(audio,
                             out_audio_stream->time_base,
                             out_audio_stream->index,
                             audio_packets)) {
      LOG(ERROR) << "MemoryVideoAudioWriter: AAC encoder produced no packets";
      free_packets(video_packets);
      free_packets(audio_packets);
      return false;
    }

    const bool mux_succeeded = interleave_and_write(
        out_video_stream, out_audio_stream, video_packets, audio_packets);
    free_packets(video_packets);
    free_packets(audio_packets);
    if (!mux_succeeded) {
      return false;
    }

    std::vector<uint8_t> out = take_output();
    raw_data.assign(out.begin(), out.end());
    finished_ = true;
    return !raw_data.empty();
  }

  // Single-pass muxer for planar uint8 [T, 3, H, W] CPU video tensors: encodes
  // GBRP frames directly into H.264/MPEG4 packets while encoding AAC audio in
  // parallel, avoiding intermediate MP4 container muxing and demuxing.
  bool write_direct_uint8_video(const torch::Tensor& video,
                                const torch::Tensor& audio,
                                int32_t channels,
                                double fps,
                                int32_t sample_rate,
                                const std::string& format,
                                std::string& raw_data) {
    if (!init_memory_output_context(format.c_str())) {
      return false;
    }
    const bool global_header =
        (fmt_ctx_->oformat->flags & AVFMT_GLOBALHEADER) != 0;

    AVStream* out_video_stream = avformat_new_stream(fmt_ctx_, nullptr);
    if (out_video_stream == nullptr) {
      return false;
    }

    MemoryAudioWriter audio_writer;
    if (!audio_writer.open(sample_rate, channels, global_header)) {
      return false;
    }
    AVStream* out_audio_stream = audio_writer.add_stream(fmt_ctx_);
    if (out_audio_stream == nullptr) {
      return false;
    }
    const AVRational audio_encode_tb = out_audio_stream->time_base;
    const int32_t audio_stream_index = out_audio_stream->index;

    std::vector<AVPacket*> video_packets;
    std::vector<AVPacket*> audio_packets;
    ScopeGuard packets_guard([&video_packets, &audio_packets] {
      free_packets(video_packets);
      free_packets(audio_packets);
    });

    bool audio_ok = false;
    bool video_ok = false;
    {
      std::thread audio_thread([&audio_writer,
                                &audio,
                                audio_encode_tb,
                                audio_stream_index,
                                &audio_packets,
                                &audio_ok]() {
        audio_ok = audio_writer.encode(
            audio, audio_encode_tb, audio_stream_index, audio_packets);
      });
      ScopeGuard join_guard([&audio_thread] {
        if (audio_thread.joinable()) {
          audio_thread.join();
        }
      });
      video_ok = encode_uint8_video_packets(
          video, fps, format, global_header, out_video_stream, video_packets);
    }

    if (!video_ok || !audio_ok) {
      return false;
    }
    if (avformat_write_header(fmt_ctx_, nullptr) < 0) {
      LOG(ERROR) << "MemoryVideoAudioWriter: failed to initialize mux";
      return false;
    }

    for (AVPacket* pkt : video_packets) {
      av_packet_rescale_ts(
          pkt, video_codec_time_base_, out_video_stream->time_base);
      pkt->stream_index = out_video_stream->index;
    }
    if (out_audio_stream->time_base.num != audio_encode_tb.num ||
        out_audio_stream->time_base.den != audio_encode_tb.den) {
      for (AVPacket* pkt : audio_packets) {
        av_packet_rescale_ts(pkt, audio_encode_tb, out_audio_stream->time_base);
        pkt->stream_index = out_audio_stream->index;
      }
    }

    if (!interleave_and_write(
            out_video_stream, out_audio_stream, video_packets, audio_packets)) {
      return false;
    }

    std::vector<uint8_t> out = take_output();
    raw_data.assign(out.begin(), out.end());
    finished_ = true;
    return !raw_data.empty();
  }

  bool encode_uint8_video_packets(const torch::Tensor& video,
                                  double fps,
                                  const std::string& format,
                                  bool global_header,
                                  AVStream* out_video_stream,
                                  std::vector<AVPacket*>& packets) {
    if (video.dim() != 4 || video.size(1) != 3) {
      LOG(ERROR) << "MemoryVideoAudioWriter: expects [T,C,H,W] with C=3, got "
                 << video.sizes();
      return false;
    }
    if (!video.device().is_cpu() || video.scalar_type() != torch::kUInt8) {
      LOG(ERROR) << "MemoryVideoAudioWriter: expects cpu uint8 video tensor";
      return false;
    }
    const torch::Tensor contig_video =
        video.is_contiguous() ? video : video.contiguous();
    const int64_t frame_count = contig_video.size(0);
    const int64_t height = contig_video.size(2);
    const int64_t width = contig_video.size(3);
    if (frame_count <= 0 || height <= 0 || width <= 0 || fps <= 0.0) {
      return false;
    }

    AVCodecID codec_id = AV_CODEC_ID_MPEG4;
    AVPixelFormat pix_fmt = AV_PIX_FMT_YUV420P;
    AVDictionary* opts = nullptr;
    ScopeGuard opts_guard([&opts] {
      if (opts != nullptr) {
        av_dict_free(&opts);
      }
    });
    if (format == "avi") {
      codec_id = AV_CODEC_ID_MJPEG;
      pix_fmt = AV_PIX_FMT_YUVJ420P;
    } else {
      const AVCodec* x264_codec = avcodec_find_encoder_by_name("libx264");
      if (x264_codec != nullptr) {
        codec_id = x264_codec->id;
        av_dict_set(&opts, "crf", "18", /*flags=*/0);
        av_dict_set(&opts, "preset", "veryfast", /*flags=*/0);
        av_dict_set(&opts, "profile", "high", /*flags=*/0);
        av_dict_set(&opts, "level", "4.1", /*flags=*/0);
      } else {
        av_dict_set(&opts, "mbd", "2", /*flags=*/0);
      }
    }

    const AVCodec* codec = avcodec_find_encoder(codec_id);
    if (codec == nullptr) {
      return false;
    }
    AVCodecContext* vctx = avcodec_alloc_context3(codec);
    if (vctx == nullptr) {
      return false;
    }
    ScopeGuard vctx_guard([&vctx] { avcodec_free_context(&vctx); });

    const int32_t rounded_fps =
        std::max<int32_t>(1, static_cast<int32_t>(std::llround(fps)));
    vctx->width = static_cast<int32_t>(width);
    vctx->height = static_cast<int32_t>(height);
    vctx->time_base = {1, rounded_fps};
    vctx->framerate = {rounded_fps, 1};
    vctx->pix_fmt = pix_fmt;
    const int32_t cpu_threads = av_cpu_count();
    vctx->thread_count =
        cpu_threads > 0 ? std::min<int32_t>(cpu_threads, 16) : 8;
    if (global_header) {
      vctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    }
    if (avcodec_open2(vctx, codec, &opts) < 0) {
      LOG(ERROR) << "MemoryVideoAudioWriter: avcodec_open2 failed for "
                 << codec->name;
      return false;
    }
    video_codec_time_base_ = vctx->time_base;
    out_video_stream->time_base = vctx->time_base;
    if (avcodec_parameters_from_context(out_video_stream->codecpar, vctx) < 0) {
      return false;
    }
    out_video_stream->codecpar->codec_tag = 0;

    SwsContext* sws = sws_getContext(static_cast<int32_t>(width),
                                     static_cast<int32_t>(height),
                                     AV_PIX_FMT_GBRP,
                                     static_cast<int32_t>(width),
                                     static_cast<int32_t>(height),
                                     pix_fmt,
                                     SWS_BILINEAR,
                                     /*srcFilter=*/nullptr,
                                     /*dstFilter=*/nullptr,
                                     /*param=*/nullptr);
    if (sws == nullptr) {
      return false;
    }
    ScopeGuard sws_guard([&sws] { sws_freeContext(sws); });

    AVFrame* yuv = av_frame_alloc();
    if (yuv == nullptr) {
      return false;
    }
    ScopeGuard yuv_guard([&yuv] { av_frame_free(&yuv); });
    yuv->format = pix_fmt;
    yuv->width = static_cast<int32_t>(width);
    yuv->height = static_cast<int32_t>(height);
    if (av_frame_get_buffer(yuv, /*align=*/0) < 0) {
      return false;
    }

    AVPacket* pkt = av_packet_alloc();
    if (pkt == nullptr) {
      return false;
    }
    ScopeGuard pkt_guard([&pkt] { av_packet_free(&pkt); });

    packets.reserve(static_cast<size_t>(frame_count));
    const auto drain = [&]() -> bool {
      while (avcodec_receive_packet(vctx, pkt) == 0) {
        if (pkt->duration == 0) {
          pkt->duration =
              av_rescale_q(1, av_inv_q(vctx->framerate), vctx->time_base);
        }
        AVPacket* cloned = av_packet_clone(pkt);
        av_packet_unref(pkt);
        if (cloned == nullptr) {
          return false;
        }
        packets.emplace_back(cloned);
      }
      return true;
    };

    const int64_t plane_size = height * width;
    const uint8_t* video_ptr = contig_video.const_data_ptr<uint8_t>();
    const int32_t src_linesize[AV_NUM_DATA_POINTERS] = {
        static_cast<int32_t>(width),
        static_cast<int32_t>(width),
        static_cast<int32_t>(width),
        0};
    const uint8_t* src_data[AV_NUM_DATA_POINTERS] = {};
    for (int64_t t = 0; t < frame_count; ++t) {
      if (av_frame_make_writable(yuv) < 0) {
        return false;
      }
      const uint8_t* frame_ptr = video_ptr + t * 3 * plane_size;
      // Planar GBRP channel order maps [R, G, B] -> [G, B, R].
      src_data[0] = frame_ptr + plane_size;
      src_data[1] = frame_ptr + 2 * plane_size;
      src_data[2] = frame_ptr;
      sws_scale(sws,
                src_data,
                src_linesize,
                /*src_slice_y=*/0,
                static_cast<int32_t>(height),
                yuv->data,
                yuv->linesize);
      yuv->pts = t;
      if (avcodec_send_frame(vctx, yuv) < 0 || !drain()) {
        return false;
      }
    }
    if (avcodec_send_frame(vctx, /*frame=*/nullptr) < 0 || !drain()) {
      return false;
    }
    return !packets.empty();
  }
  static void free_packets(std::vector<AVPacket*>& packets) {
    for (AVPacket*& packet : packets) {
      if (packet) {
        av_packet_free(&packet);
      }
    }
    packets.clear();
  }

  // Demux the already-encoded video bytestream, create a matching output video
  // stream (parameter copy) in fmt_ctx_, and collect its packets rescaled to
  // that stream.
  bool copy_video_packets(const std::string& video_data,
                          AVStream*& out_video_stream,
                          std::vector<AVPacket*>& packets) {
    MemoryMediaInput input(video_data);
    if (!input.open()) {
      LOG(ERROR) << "MemoryVideoAudioWriter: failed to open encoded video";
      return false;
    }
    AVFormatContext* input_format = input.format();

    const int32_t input_video_index = av_find_best_stream(
        input_format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (input_video_index < 0) {
      LOG(ERROR) << "MemoryVideoAudioWriter: encoded video stream not found";
      return false;
    }
    AVStream* input_video_stream = input_format->streams[input_video_index];

    out_video_stream = avformat_new_stream(fmt_ctx_, nullptr);
    if (out_video_stream == nullptr ||
        avcodec_parameters_copy(out_video_stream->codecpar,
                                input_video_stream->codecpar) < 0) {
      LOG(ERROR) << "MemoryVideoAudioWriter: failed to copy video parameters";
      return false;
    }
    out_video_stream->codecpar->codec_tag = 0;
    out_video_stream->time_base = input_video_stream->time_base;

    AVPacket* packet = av_packet_alloc();
    if (packet == nullptr) {
      return false;
    }
    ScopeGuard packet_guard([&packet] { av_packet_free(&packet); });

    while (av_read_frame(input_format, packet) >= 0) {
      if (packet->stream_index != input_video_index) {
        av_packet_unref(packet);
        continue;
      }

      AVPacket* video_packet = av_packet_clone(packet);
      av_packet_unref(packet);
      if (video_packet == nullptr) {
        LOG(ERROR) << "MemoryVideoAudioWriter: failed to clone video packet";
        return false;
      }
      av_packet_rescale_ts(video_packet,
                           input_video_stream->time_base,
                           out_video_stream->time_base);
      video_packet->stream_index = out_video_stream->index;
      packets.push_back(video_packet);
    }

    if (packets.empty()) {
      LOG(ERROR) << "MemoryVideoAudioWriter: encoded video has no packets";
      return false;
    }
    return true;
  }

  static int64_t packet_timestamp(const AVPacket* packet) {
    return packet->dts != AV_NOPTS_VALUE ? packet->dts : packet->pts;
  }

  // Merge the pre-collected video/audio packets in timestamp order and write
  // them to fmt_ctx_, then finalize the container.
  bool interleave_and_write(AVStream* video_stream,
                            AVStream* audio_stream,
                            std::vector<AVPacket*>& video_packets,
                            std::vector<AVPacket*>& audio_packets) {
    size_t video_index = 0;
    size_t audio_index = 0;
    while (video_index < video_packets.size() ||
           audio_index < audio_packets.size()) {
      bool use_video = audio_index >= audio_packets.size();
      if (!use_video && video_index < video_packets.size()) {
        const AVPacket* video_packet = video_packets[video_index];
        const AVPacket* audio_packet = audio_packets[audio_index];
        use_video = av_compare_ts(packet_timestamp(video_packet),
                                  video_stream->time_base,
                                  packet_timestamp(audio_packet),
                                  audio_stream->time_base) <= 0;
      }
      AVPacket*& next_packet = use_video ? video_packets[video_index++]
                                         : audio_packets[audio_index++];
      const int32_t write_result =
          av_interleaved_write_frame(fmt_ctx_, next_packet);
      av_packet_free(&next_packet);
      if (write_result < 0) {
        LOG(ERROR) << "MemoryVideoAudioWriter: failed to write muxed MP4";
        return false;
      }
    }
    if (av_write_trailer(fmt_ctx_) < 0) {
      LOG(ERROR) << "MemoryVideoAudioWriter: failed to write muxed MP4";
      return false;
    }
    avio_flush(avio_ctx_);
    return true;
  }
};

bool FFmpegVideoEncoder::encode(const torch::Tensor& video,
                                double fps,
                                const std::string& format,
                                std::string& raw_data) {
  MemoryVideoWriter writer;
  return writer.write(video, fps, format, raw_data);
}

bool FFmpegVideoEncoder::encode(const torch::Tensor& video,
                                const torch::Tensor& audio,
                                double fps,
                                int32_t sample_rate,
                                const std::string& format,
                                std::string& raw_data) {
  MemoryVideoAudioWriter writer;
  return writer.write(video, audio, fps, sample_rate, format, raw_data);
}

}  // namespace xllm
