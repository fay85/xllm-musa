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

#include "core/framework/multimodal/mm_codec.h"

#include <butil/base64.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "core/framework/config/multimodal_config.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

std::string make_mjpeg_video(const std::vector<cv::Size>& frame_sizes) {
  std::string video;
  for (const auto& size : frame_sizes) {
    const cv::Mat frame(size, CV_8UC3, cv::Scalar(0, 0, 0));
    std::vector<uint8_t> encoded;
    EXPECT_TRUE(cv::imencode(".jpg", frame, encoded));
    video.append(reinterpret_cast<const char*>(encoded.data()), encoded.size());
  }
  return video;
}

TEST(ImageDecodeBudgetTest, RejectsInvalidAndOversizedRequestsThenRecovers) {
  auto& config = MultimodalConfig::get_instance();
  const int64_t saved_pixels = config.image_decode_max_pixels();
  const int32_t saved_mib = config.image_decode_request_mib();
  config.image_decode_max_pixels(100000);
  config.image_decode_request_mib(1);
  const auto make_image = [](int32_t size) {
    const cv::Mat image(size, size, CV_8UC4, cv::Scalar(0, 0, 0, 0));
    std::vector<uint8_t> encoded;
    EXPECT_TRUE(cv::imencode(".png", image, encoded));
    MMContent item("image", "");
    item.binary.emplace(reinterpret_cast<const char*>(encoded.data()),
                        encoded.size());
    return item;
  };
  MMContent broken("image", "");
  broken.binary = "invalid image";
  const auto large = make_image(320);
  const auto valid = make_image(300);
  MMInputTransfer transfer;
  MMInput input;
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{broken})}, input),
            MMErrCode::IMAGE_HEADER_ERR);
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{large})}, input),
            MMErrCode::IMAGE_DECODE_LIMIT);
  EXPECT_EQ(
      transfer.trans({Message("user", MMContentVec{valid, valid})}, input),
      MMErrCode::IMAGE_DECODE_LIMIT);
  EXPECT_TRUE(input.empty());
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{valid}),
                            Message("user", MMContentVec{valid})},
                           input),
            MMErrCode::IMAGE_DECODE_LIMIT);
  EXPECT_TRUE(input.empty());
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{valid})}, input),
            MMErrCode::SUCCESS);
  EXPECT_EQ(input.size(), 1);
  config.image_decode_max_pixels(saved_pixels);
  config.image_decode_request_mib(saved_mib);
}

TEST(MediaRequestBudgetTest, LimitsEncodedBytesAcrossMessagesAndModalities) {
  auto& config = MultimodalConfig::get_instance();
  const int32_t saved_single = config.image_encoded_max_mib();
  const int32_t saved_request = config.image_encoded_request_mib();
  const int32_t saved_media = config.media_encoded_request_mib();
  ScopeGuard restore([&] {
    config.media_encoded_request_mib(saved_media);
    config.image_encoded_max_mib(saved_single);
    config.image_encoded_request_mib(saved_request);
  });
  config.image_encoded_max_mib(1);
  config.image_encoded_request_mib(1);

  cv::RNG rng(123);
  std::vector<uint8_t> encoded;
  for (int32_t width = 480; width < 488; ++width) {
    cv::Mat image(479, width, CV_8UC3);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    ASSERT_TRUE(cv::imencode(".png", image, encoded));
    if (encoded.size() % 3 != 0) {
      break;
    }
  }
  ASSERT_NE(encoded.size() % 3, 0u);
  constexpr size_t kMiB = 1024 * 1024;
  ASSERT_GT(encoded.size(), kMiB / 2);
  ASSERT_LT(encoded.size(), kMiB);
  std::string base64;
  butil::Base64Encode(
      butil::StringPiece(reinterpret_cast<const char*>(encoded.data()),
                         encoded.size()),
      &base64);
  MMContent item("image_url", ImageURL{"data:image/png;base64," + base64, {}});
  MMContent oversized("image", "");
  oversized.binary.emplace(kMiB + 1, 'x');
  MMInputTransfer transfer;
  MMInput input;
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{oversized})}, input),
            MMErrCode::MEDIA_ENCODED_LIMIT);
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{item, item})}, input),
            MMErrCode::MEDIA_ENCODED_LIMIT);
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{item}),
                            Message("user", MMContentVec{item})},
                           input),
            MMErrCode::MEDIA_ENCODED_LIMIT);
  config.image_encoded_request_mib(saved_request);
  config.media_encoded_request_mib(1);
  for (const char* modality : {"video", "audio"}) {
    SCOPED_TRACE(modality);
    MMContent media(modality, "");
    media.binary.emplace(kMiB / 2, 'x');
    EXPECT_EQ(transfer.trans({Message("user", MMContentVec{item}),
                              Message("user", MMContentVec{media})},
                             input),
              MMErrCode::MEDIA_ENCODED_LIMIT);
  }
  EXPECT_TRUE(input.empty());
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{item})}, input),
            MMErrCode::SUCCESS);
  base64.erase(base64.find('='));
  MMContent unpadded("image_url",
                     ImageURL{"data:image/png;base64," + base64, {}});
  EXPECT_EQ(transfer.trans({Message("user", MMContentVec{unpadded})}, input),
            MMErrCode::SUCCESS);
}

TEST(FFmpegVideoDecoderTest, DecodesFramesWithMatchingShapes) {
  const std::string video = make_mjpeg_video({{16, 16}, {16, 16}});
  FFmpegVideoDecoder decoder;
  torch::Tensor frames;
  VideoMetadata metadata;

  ASSERT_TRUE(decoder.decode(video, frames, metadata));
  EXPECT_EQ(frames.sizes(), (std::vector<int64_t>{2, 3, 16, 16}));
  EXPECT_EQ(metadata.total_num_frames, 2);
}

TEST(FFmpegVideoDecoderTest, RejectsFramesWithDifferentShapes) {
  const std::string video = make_mjpeg_video({{16, 16}, {32, 16}});
  FFmpegVideoDecoder decoder;
  torch::Tensor frames;
  VideoMetadata metadata;

  EXPECT_FALSE(decoder.decode(video, frames, metadata));
  EXPECT_FALSE(frames.defined());
  EXPECT_EQ(metadata.total_num_frames, 0);
}

TEST(FFmpegVideoDecoderTest, SamplesMjpegWithoutFrameCountMetadata) {
  const std::string video = make_mjpeg_video({{16, 16}, {16, 16}, {16, 16}});
  const VideoFrameSelector selector{.select =
                                        [](const VideoMetadata& metadata) {
                                          return std::vector<int64_t>{
                                              0, metadata.total_num_frames - 1};
                                        },
                                    .match_opencv_rgb = true};
  constexpr uint64_t kTwoFramesBytes = 2 * 3 * 16 * 16;
  using Status = SampledVideoDecodeStatus;
  FFmpegVideoDecoder decoder;
  torch::Tensor frames;
  VideoMetadata metadata;

  EXPECT_EQ(decoder.decode_sampled(video,
                                   selector,
                                   frames,
                                   metadata,
                                   kTwoFramesBytes,
                                   kTwoFramesBytes - 1),
            Status::VIDEO_LIMIT);
  EXPECT_FALSE(frames.defined());

  ASSERT_EQ(
      decoder.decode_sampled(
          video, selector, frames, metadata, kTwoFramesBytes, kTwoFramesBytes),
      Status::SUCCESS);
  EXPECT_EQ(frames.sizes(), (std::vector<int64_t>{2, 3, 16, 16}));
  EXPECT_EQ(metadata.total_num_frames, 3);
  EXPECT_TRUE(torch::equal(metadata.frame_indices, torch::tensor({0, 2})));
}

TEST(FFmpegVideoDecoderTest, RejectsShapeChangesInUnselectedFrames) {
  const std::string video = make_mjpeg_video({{16, 16}, {32, 16}, {16, 16}});
  const VideoFrameSelector selector{.select = [](const VideoMetadata&) {
    return std::vector<int64_t>{0, 2};
  }};
  constexpr uint64_t kTwoFramesBytes = 2 * 3 * 16 * 16;
  using Status = SampledVideoDecodeStatus;
  FFmpegVideoDecoder decoder;
  torch::Tensor frames;
  VideoMetadata metadata;

  EXPECT_EQ(
      decoder.decode_sampled(
          video, selector, frames, metadata, kTwoFramesBytes, kTwoFramesBytes),
      Status::DECODE_ERROR);
  EXPECT_FALSE(frames.defined());
}

TEST(OpenCVImageEncoderTest, EncodesUInt8AndFloat32WithoutMutatingInput) {
  OpenCVImageEncoder encoder;
  OpenCVImageDecoder decoder;

  {
    SCOPED_TRACE("uint8_rgb");
    const torch::Tensor rgb =
        torch::tensor({10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120},
                      torch::dtype(torch::kUInt8))
            .reshape({3, 2, 2});
    std::string encoded;
    torch::Tensor decoded;
    ASSERT_TRUE(encoder.encode(rgb, encoded));
    ASSERT_TRUE(decoder.decode(encoded, decoded));
    EXPECT_TRUE(torch::equal(decoded, rgb));
  }

  {
    SCOPED_TRACE("uint8_rgba_non_contiguous");
    const torch::Tensor rgba =
        torch::tensor(
            {11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26},
            torch::dtype(torch::kUInt8))
            .reshape({4, 2, 2})
            .transpose(1, 2);
    ASSERT_FALSE(rgba.is_contiguous());
    std::string encoded;
    torch::Tensor decoded;
    ASSERT_TRUE(encoder.encode(rgba, encoded));
    ASSERT_TRUE(decoder.decode(encoded, decoded, /*preserve_alpha=*/true));
    EXPECT_TRUE(torch::equal(decoded, rgba.contiguous()));
  }

  {
    SCOPED_TRACE("uint8_1x1_preserves_input");
    const torch::Tensor pixel =
        torch::tensor({12, 34, 56}, torch::dtype(torch::kUInt8))
            .reshape({3, 1, 1});
    const torch::Tensor expected = pixel.clone();
    std::string encoded;
    torch::Tensor decoded;
    ASSERT_TRUE(encoder.encode(pixel, encoded));
    EXPECT_TRUE(torch::equal(pixel, expected));
    ASSERT_TRUE(decoder.decode(encoded, decoded));
    EXPECT_TRUE(torch::equal(decoded, expected));
  }

  {
    SCOPED_TRACE("float32_rgb");
    const torch::Tensor rgb =
        torch::tensor({0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f},
                      torch::dtype(torch::kFloat32))
            .reshape({3, 1, 2});
    const torch::Tensor expected =
        torch::tensor({0, 255, 255, 0, 0, 255}, torch::dtype(torch::kUInt8))
            .reshape({3, 1, 2});
    std::string encoded;
    torch::Tensor decoded;
    ASSERT_TRUE(encoder.encode(rgb, encoded));
    ASSERT_TRUE(decoder.decode(encoded, decoded));
    EXPECT_TRUE(torch::equal(decoded, expected));
  }

  std::string invalid_encoded;
  EXPECT_FALSE(
      encoder.encode(torch::zeros({3, 2, 2}, torch::kInt32), invalid_encoded));
  EXPECT_FALSE(
      encoder.encode(torch::zeros({3, 0, 2}, torch::kUInt8), invalid_encoded));
}

}  // namespace
}  // namespace xllm
