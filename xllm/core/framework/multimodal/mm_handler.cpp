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

#include "core/framework/multimodal/mm_handler.h"

#include <butil/base64.h>
#include <butil/strings/string_number_conversions.h>
#include <butil/strings/string_piece.h>
#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <string_view>

#include "common/global_flags.h"
#include "core/common/constants.h"
#include "core/framework/config/multimodal_config.h"
#include "core/util/binary_payload.h"
#include "core/util/hash_util.h"
#include "core/util/http_downloader.h"
#include "mm_codec.h"
#include "mm_embedding_handler.h"

namespace xllm {
namespace {

bool parse_binary_range(std::string_view data, size_t& offset, size_t& length) {
  const size_t separator = data.find(',');
  if (separator == std::string_view::npos || separator == 0 ||
      separator + 1 == data.size() ||
      data.find(',', separator + 1) != std::string_view::npos) {
    return false;
  }

  const std::string_view offset_text = data.substr(0, separator);
  const std::string_view length_text = data.substr(separator + 1);
  const auto is_decimal_digit = [](char value) {
    return value >= '0' && value <= '9';
  };
  if (!std::all_of(offset_text.begin(), offset_text.end(), is_decimal_digit) ||
      !std::all_of(length_text.begin(), length_text.end(), is_decimal_digit) ||
      !butil::StringToSizeT(
          butil::StringPiece(offset_text.data(), offset_text.size()),
          &offset) ||
      !butil::StringToSizeT(
          butil::StringPiece(length_text.data(), length_text.size()),
          &length)) {
    return false;
  }
  return length > 0;
}

}  // namespace

namespace {

// Parse --mm_download_headers once; it is fixed after startup.
const std::unordered_map<std::string, std::string>& global_download_headers() {
  static const std::unordered_map<std::string, std::string> headers =
      parse_headers_json(
          MultimodalConfig::get_instance().mm_download_headers());
  return headers;
}

uint64_t max_encoded_media_bytes(MMType type) {
  const auto& config = MultimodalConfig::get_instance();
  switch (static_cast<MMType::Value>(type)) {
    case MMType::IMAGE:
      return config.image_encoded_max_mib() * kBytesPerMiB;
    case MMType::AUDIO:
      return config.audio_encoded_max_mib() * kBytesPerMiB;
    case MMType::VIDEO:
      return config.video_encoded_max_mib() * kBytesPerMiB;
    default:
      return 0;
  }
}

bool accept_encoded_media(MMType modality,
                          size_t size,
                          uint64_t max_bytes,
                          MediaRequestBudget& budget) {
  return size <= max_bytes && budget.reserve_encoded(modality, size);
}

}  // namespace

MMErrCode MMHandlerBase::process(const MMContent& content,
                                 MMInputItem& input,
                                 const BinaryPayload& payload,
                                 MediaRequestBudget* media_budget,
                                 bool load_only,
                                 const SkipDecodePredicate& skip_decode) {
  MMErrCode code = this->load(content, input, payload, media_budget);
  if (code != MMErrCode::SUCCESS) return code;

  if (!content.uuid.has_value() && !input.raw_data.empty()) {
    input.hash_key = hash_string(input.raw_data);
    const auto& background =
        MultimodalConfig::get_instance().image_background();
    if (input.type == MMType::IMAGE &&
        background != MultimodalConfig::kDefaultImageBackground) {
      std::string key = input.hash_key->to_hex();
      key.append(reinterpret_cast<const char*>(background.data()),
                 background.size());
      input.hash_key = hash_string(key);
    }
  }

  if (load_only) {
    return MMErrCode::SUCCESS;
  }

  if (input.hash_key.has_value() && skip_decode &&
      skip_decode(*input.hash_key)) {
    return MMErrCode::SUCCESS;
  }

  code = this->decode(input, media_budget);
  if (code != MMErrCode::SUCCESS) {
    return code;
  }

  return MMErrCode::SUCCESS;
}

MMErrCode MMHandlerBase::load_from_dataurl(const std::string& url,
                                           std::string& raw_data,
                                           const BinaryPayload& payload,
                                           MMType modality,
                                           uint64_t max_bytes,
                                           MediaRequestBudget& budget) {
  size_t pos = url.find_first_of(';');
  if (pos == std::string::npos) return MMErrCode::LOAD_DATA_ERR;

  butil::StringPiece sub(url, pos + 1);
  pos = sub.find_first_of(',');
  if (pos == std::string::npos) return MMErrCode::LOAD_DATA_ERR;

  butil::StringPiece type(sub, 0, pos);
  butil::StringPiece data(sub, pos + 1);

  if (type == "base64") {
    const std::string_view encoded(data.data(), data.size());
    const size_t remainder = encoded.size() % 4;
    const size_t padding =
        encoded.ends_with("==") ? 2 : (encoded.ends_with("=") ? 1 : 0);
    if (remainder == 1 || (remainder != 0 && padding != 0)) {
      return MMErrCode::LOAD_DATA_ERR;
    }
    const size_t bytes =
        encoded.size() / 4 * 3 + (remainder == 0 ? 0 : remainder - 1) - padding;
    if (!accept_encoded_media(modality, bytes, max_bytes, budget)) {
      return MMErrCode::MEDIA_ENCODED_LIMIT;
    }
    std::string padded;
    if (remainder != 0) {
      padded.assign(encoded);
      padded.append(4 - remainder, '=');
      data = butil::StringPiece(padded.data(), padded.size());
    }
    if (!butil::Base64Decode(data, &raw_data)) {
      return MMErrCode::LOAD_DATA_ERR;
    }
    return MMErrCode::SUCCESS;
  } else if (type == "binary") {
    size_t offset = 0;
    size_t length = 0;
    if (!parse_binary_range(
            std::string_view(data.data(), data.size()), offset, length)) {
      return MMErrCode::LOAD_DATA_ERR;
    }
    if (!accept_encoded_media(modality, length, max_bytes, budget)) {
      return MMErrCode::MEDIA_ENCODED_LIMIT;
    }
    if (!payload.copy_to(offset, length, raw_data)) {
      return MMErrCode::LOAD_DATA_ERR;
    }
    return MMErrCode::SUCCESS;
  } else {
    LOG(ERROR) << " data url is invalid, url is " << url;
    return MMErrCode::LOAD_DATA_ERR;
  }
}

MMErrCode MMHandlerBase::load_from_local(const std::string& url,
                                         std::string& data,
                                         MMType modality,
                                         uint64_t max_bytes,
                                         MediaRequestBudget& budget) {
  std::string path = url;
  const std::string prefix = "file://";
  if (path.compare(0, prefix.size(), prefix) == 0) {
    path = path.substr(prefix.size());
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    LOG(ERROR) << "failed to open local file: " << path;
    return MMErrCode::LOAD_LOCAL_ERR;
  }

  std::array<char, 8192> chunk;
  while (in.read(chunk.data(), chunk.size()) || in.gcount() > 0) {
    const size_t bytes = static_cast<size_t>(in.gcount());
    if (bytes > max_bytes - data.size() ||
        !budget.reserve_encoded(modality, bytes)) {
      return MMErrCode::MEDIA_ENCODED_LIMIT;
    }
    data.append(chunk.data(), bytes);
  }
  return in.eof() && !in.bad() ? MMErrCode::SUCCESS : MMErrCode::LOAD_LOCAL_ERR;
}

MMErrCode MMHandlerBase::load_from_http(
    const std::string& url,
    std::string& data,
    const std::unordered_map<std::string, std::string>& headers,
    MMType modality,
    uint64_t max_bytes,
    MediaRequestBudget& budget) {
  bool size_rejected = false;
  BRpcDownloader downloader(
      global_download_headers(),
      MultimodalConfig::get_instance().mm_download_timeout_ms(),
      [&](size_t bytes) {
        const bool file_limit_exceeded = bytes > max_bytes;
        size_rejected =
            file_limit_exceeded || !budget.reserve_encoded(modality, bytes);
        if (size_rejected) {
          LOG(WARNING) << "HTTP media size rejected: bytes=" << bytes
                       << ", reason="
                       << (file_limit_exceeded ? "file limit"
                                               : "request budget");
        }
        return !size_rejected;
      });
  if (!downloader.fetch_data(url, data, headers)) {
    return size_rejected ? MMErrCode::MEDIA_ENCODED_LIMIT
                         : MMErrCode::LOAD_HTTP_ERR;
  }
  return MMErrCode::SUCCESS;
}

MMErrCode MMHandlerBase::load_media(
    const MMContent& content,
    MMInputItem& input,
    const BinaryPayload& payload,
    MMType type,
    std::string_view data_url_prefix,
    const std::string& url,
    const std::unordered_map<std::string, std::string>& headers,
    bool allow_local,
    MediaRequestBudget* media_budget) {
  MediaRequestBudget local_budget;
  MediaRequestBudget& budget =
      media_budget != nullptr ? *media_budget : local_budget;
  const uint64_t max_bytes = max_encoded_media_bytes(type);
  input.clear();
  input.type = type;
  if (content.binary.has_value()) {
    if (!accept_encoded_media(
            type, content.binary->size(), max_bytes, budget)) {
      return MMErrCode::MEDIA_ENCODED_LIMIT;
    }
    input.raw_data = content.binary.value();
    return input.raw_data.empty() ? MMErrCode::LOAD_DATA_ERR
                                  : MMErrCode::SUCCESS;
  }
  if (url.starts_with(data_url_prefix)) {
    return load_from_dataurl(
        url, input.raw_data, payload, type, max_bytes, budget);
  }
  if (url.starts_with("http")) {
    return load_from_http(
        url, input.raw_data, headers, type, max_bytes, budget);
  }
  if (allow_local) {
    const MMErrCode code =
        load_from_local(url, input.raw_data, type, max_bytes, budget);
    if (code != MMErrCode::LOAD_LOCAL_ERR) {
      return code;
    }
  }
  return MMErrCode::INVALID_URL_ERR;
}

MMErrCode ImageHandler::load(const MMContent& content,
                             MMInputItem& input,
                             const BinaryPayload& payload) {
  return load(content, input, payload, /*media_budget=*/nullptr);
}

MMErrCode ImageHandler::load(const MMContent& content,
                             MMInputItem& input,
                             const BinaryPayload& payload,
                             MediaRequestBudget* media_budget) {
  return load_media(content,
                    input,
                    payload,
                    MMType::IMAGE,
                    dataurl_prefix_,
                    content.image_url.url,
                    content.image_url.headers,
                    /*allow_local=*/true,
                    media_budget);
}

MMErrCode ImageHandler::decode(MMInputItem& input) {
  return decode(input, nullptr);
}

MMErrCode ImageHandler::decode(MMInputItem& input,
                               MediaRequestBudget* media_budget) {
  MediaRequestBudget local_budget;
  OpenCVImageDecoder decoder;
  bool limit_exceeded = false;
  bool invalid_header = false;
  if (!decoder.decode(input.raw_data,
                      input.decode_image,
                      /*preserve_alpha=*/false,
                      media_budget != nullptr ? media_budget : &local_budget,
                      &limit_exceeded,
                      &invalid_header)) {
    if (invalid_header) {
      return MMErrCode::IMAGE_HEADER_ERR;
    }
    return limit_exceeded ? MMErrCode::IMAGE_DECODE_LIMIT
                          : MMErrCode::DECODE_ERR;
  }
  return MMErrCode::SUCCESS;
}

VideoHandler::VideoHandler(VideoFrameSelector select_frames,
                           std::shared_ptr<MediaCodec> codec)
    : select_frames_(std::move(select_frames)),
      codec_(codec ? std::move(codec) : MediaCodec::create()) {}

VideoHandler::~VideoHandler() = default;

MMErrCode VideoHandler::load(const MMContent& content,
                             MMInputItem& input,
                             const BinaryPayload& payload) {
  return load(content, input, payload, /*media_budget=*/nullptr);
}

MMErrCode VideoHandler::load(const MMContent& content,
                             MMInputItem& input,
                             const BinaryPayload& payload,
                             MediaRequestBudget* media_budget) {
  return load_media(content,
                    input,
                    payload,
                    MMType::VIDEO,
                    dataurl_prefix_,
                    content.video_url.url,
                    content.video_url.headers,
                    /*allow_local=*/true,
                    media_budget);
}

MMErrCode VideoHandler::decode(MMInputItem& input) {
  if (MultimodalConfig::get_instance().use_audio_in_video() &&
      !input.decode_audio.defined()) {
    FFmpegAudioDecoder audio_decoder;
    if (audio_decoder.decode(
            input.raw_data, input.decode_audio, input.audio_meta)) {
      input.type |= MMType::AUDIO;
    } else {
      LOG(ERROR) << "decode audio in video failed";
      return MMErrCode::DECODE_ERR;
    }
  }

  switch (codec_->decode_video(
      input.raw_data, select_frames_, input.decode_video, input.video_meta)) {
    case SampledVideoDecodeStatus::SUCCESS:
      return MMErrCode::SUCCESS;
    case SampledVideoDecodeStatus::VIDEO_LIMIT:
      return MMErrCode::VIDEO_DECODE_LIMIT;
    case SampledVideoDecodeStatus::BUSY:
      return MMErrCode::VIDEO_DECODE_BUSY;
    case SampledVideoDecodeStatus::DECODE_ERROR:
      return MMErrCode::DECODE_ERR;
  }
  return MMErrCode::DECODE_ERR;
}

MMErrCode AudioHandler::load(const MMContent& content,
                             MMInputItem& input,
                             const BinaryPayload& payload) {
  return load(content, input, payload, /*media_budget=*/nullptr);
}

MMErrCode AudioHandler::load(const MMContent& content,
                             MMInputItem& input,
                             const BinaryPayload& payload,
                             MediaRequestBudget* media_budget) {
  return load_media(content,
                    input,
                    payload,
                    MMType::AUDIO,
                    dataurl_prefix_,
                    content.audio_url.url,
                    content.audio_url.headers,
                    /*allow_local=*/false,
                    media_budget);
}

MMErrCode AudioHandler::decode(MMInputItem& input) {
  FFmpegAudioDecoder decoder;
  if (!decoder.decode(input.raw_data, input.decode_audio, input.audio_meta)) {
    return MMErrCode::DECODE_ERR;
  }
  return MMErrCode::SUCCESS;
}

MMHandlerSet::MMHandlerSet(const VideoFrameSelector& select_frames)
    : probe_video_(select_frames, std::make_shared<MediaCodec>()) {
  handlers_["image"] = std::make_unique<ImageHandler>();
  handlers_["video"] = std::make_shared<VideoHandler>(select_frames);
  handlers_["audio"] = std::make_unique<AudioHandler>();
  handlers_["image_url"] = std::make_unique<ImageHandler>();
  // Both input representations share one bounded DVPP channel pool.
  handlers_["video_url"] = handlers_["video"];
  handlers_["audio_url"] = std::make_unique<AudioHandler>();
  handlers_["image_embedding"] =
      std::make_unique<MMEmbeddingHandler>(MMType::IMAGE);
  handlers_["video_embedding"] =
      std::make_unique<MMEmbeddingHandler>(MMType::VIDEO);
  handlers_["audio_embedding"] =
      std::make_unique<MMEmbeddingHandler>(MMType::AUDIO);
}

MMHandlerSet::~MMHandlerSet() {}

// Use the same image header parser and pixel quota as OpenCVImageDecoder.
// For ambiguous video containers only the probe falls back to CPU decode.
MMErrCode MMHandlerSet::probe(MMInputItem& raw, MediaRequestBudget& budget) {
  auto& header = raw.header;
  if (raw.type == MMType::IMAGE) {
    cv::Size size;
    bool exceeded = false;
    if (!budget.admit_image(raw.raw_data, size, &exceeded)) {
      return exceeded ? MMErrCode::IMAGE_DECODE_LIMIT
                      : MMErrCode::IMAGE_HEADER_ERR;
    }
    header.width = size.width;
    header.height = size.height;
    return MMErrCode::SUCCESS;
  }
  const bool video = raw.type == MMType::VIDEO;
  const auto metadata = video ? FFmpegVideoDecoder::probe(raw.raw_data)
                              : FFmpegAudioDecoder::probe(raw.raw_data);
  if (metadata) {
    header = *metadata;
  } else if (video) {
    VLOG(1) << "Decoding media for layout: video";
    const auto result = probe_video_.decode(raw);
    if (result != MMErrCode::SUCCESS) {
      return result;
    }
    header.height = raw.decode_video.size(2);
    header.width = raw.decode_video.size(3);
    header.frames = raw.video_meta.total_num_frames;
    header.fps = raw.video_meta.fps;
  }
  if ((!video && !metadata) ||
      (video && MultimodalConfig::get_instance().use_audio_in_video())) {
    if (!raw.decode_audio.defined() &&
        handlers_.at("audio")->decode(raw) != MMErrCode::SUCCESS) {
      return MMErrCode::DECODE_ERR;
    }
    raw.type |= MMType::AUDIO;
    header.samples = raw.decode_audio.numel();
  }
  return MMErrCode::SUCCESS;
}

MMErrCode MMHandlerSet::process(
    const std::string& type,
    const MMContent& content,
    MMInputItem& input,
    const BinaryPayload& payload,
    MediaRequestBudget* media_budget,
    MMInputTransfer::Action action,
    const MMHandlerBase::SkipDecodePredicate& skip_decode) {
  auto itor = handlers_.find(type);
  if (itor == handlers_.end()) {
    return MMErrCode::HANDLER_ERR;
  }

  auto& handler = itor->second;
  using Action = MMInputTransfer::Action;
  if (action == Action::DECODE_LOADED) {
    return handler->decode(input, media_budget);
  }
  const auto code =
      handler->process(content,
                       input,
                       payload,
                       media_budget,
                       action != Action::DECODE,
                       action == Action::DECODE ? skip_decode : nullptr);
  if (code != MMErrCode::SUCCESS || action != Action::PROBE) {
    return code;
  }
  CHECK(media_budget);
  return probe(input, *media_budget);
}

}  // namespace xllm
