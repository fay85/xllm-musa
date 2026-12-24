/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/framework/request/dit_request.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/multimodal/mm_codec.h"
#ifdef USE_NPU
#include "core/framework/multimodal/ffmpeg/nv12_mp4_encoder.h"
#endif

namespace xllm {
namespace {

DiTRequest create_request(DiTRequestKind request_kind,
                          DiTGenerationParams generation_params = {}) {
  DiTInputParams input_params;
  DiTOutputFunc output_func;
  DiTOutputsFunc outputs_func;
  DiTRequestState state(std::move(input_params),
                        std::move(generation_params),
                        std::move(output_func),
                        std::move(outputs_func),
                        request_kind);
  return DiTRequest("request", "x-request", "time", std::move(state));
}

#ifdef USE_NPU
TEST(DiTRequestTest, ConvertsRgbIntoSharedNv12Frames) {
  auto rgb = torch::zeros({2, 1088, 1920, 3}, torch::kUInt8);
  rgb[1].fill_(255);
  auto frames = torch::empty({2, 1632, 1920}, torch::kUInt8);
  Nv12Mp4Encoder::convert_rgb(rgb, frames);
  EXPECT_TRUE(frames[0].narrow(0, 0, 1088).eq(16).all().item<bool>());
  EXPECT_TRUE(frames[1].narrow(0, 0, 1088).eq(235).all().item<bool>());
  EXPECT_TRUE(frames.narrow(1, 1088, 544).eq(128).all().item<bool>());
  EXPECT_THROW(Nv12Mp4Encoder::convert_rgb(rgb, frames[0]), std::runtime_error);
}

#endif

TEST(DiTRequestTest, GeneratesVideoOutputByRequestKind) {
  DiTGenerationParams params;
  params.num_videos_per_prompt = 1;
  params.video_fps = 8.0;
  DiTRequest request = create_request(DiTRequestKind::kVideo, params);
  request.handle_forward_output(torch::zeros({1, 1, 3, 2, 2}));

  DiTRequestOutput output = request.generate_output();

  ASSERT_EQ(output.outputs.size(), 1u);
  EXPECT_FALSE(output.outputs[0].video.empty());
  EXPECT_TRUE(output.outputs[0].image.empty());
  EXPECT_TRUE(output.outputs[0].audio.empty());
  EXPECT_EQ(output.outputs[0].num_frames, 1);
  EXPECT_DOUBLE_EQ(output.outputs[0].video_fps, 8.0);
}

#ifdef USE_NPU
TEST(DiTRequestTest, PassesThroughMuxedMp4) {
  DiTGenerationParams params;
  params.num_videos_per_prompt = 1;
  Nv12Mp4Encoder encoder(
      /*width=*/64, /*height=*/32, /*fps=*/24, /*audio_rate=*/44100);
  const torch::Tensor nv12 = torch::full({2, 48, 64}, 128, torch::kUInt8);
  encoder.append(nv12);
  encoder.write_audio(torch::zeros({2, 4410}, torch::kFloat32));
  encoder.append(nv12.narrow(0, 0, 1));
  auto bytes = encoder.finish();
  const std::string mp4(
      reinterpret_cast<const char*>(bytes.data_ptr<uint8_t>()), bytes.numel());
  params.width = 64;
  params.height = 32;
  params.num_frames = 3;
  params.video_fps = 24.0;
  auto encoded = create_request(DiTRequestKind::kVideo, params);
  encoded.handle_forward_output(bytes, {}, /*encoded_video=*/true);
  auto raw = create_request(DiTRequestKind::kVideo, params);
  raw.handle_forward_output(bytes);
  const auto rejected = raw.generate_output();
  ASSERT_TRUE(rejected.status.has_value());
  EXPECT_EQ(rejected.status->code(), StatusCode::UNKNOWN);
  EXPECT_TRUE(rejected.outputs.empty());
  const auto result = encoded.generate_output();
  ASSERT_EQ(result.outputs.size(), 1u);
  ASSERT_EQ(result.outputs[0].video, mp4);
  EXPECT_EQ(result.outputs[0].num_frames, 3);
  EXPECT_DOUBLE_EQ(result.outputs[0].video_fps, 24.0);
  FFmpegVideoDecoder video;
  torch::Tensor frames;
  VideoMetadata meta;
  ASSERT_TRUE(video.decode(mp4, frames, meta));
  EXPECT_EQ(frames.sizes(), (std::vector<int64_t>{3, 3, 32, 64}));
  FFmpegAudioDecoder audio;
  torch::Tensor samples;
  AudioMetadata info;
  ASSERT_TRUE(audio.decode(
      mp4, samples, info, /*target_sr=*/44100, /*target_channels=*/2));
  EXPECT_EQ(samples.size(0), 2);
  EXPECT_GE(samples.size(1), 4410);

  auto malformed = create_request(DiTRequestKind::kVideo, params);
  malformed.handle_forward_output(
      torch::zeros_like(bytes), {}, /*encoded_video=*/true);
  const auto invalid = malformed.generate_output();
  ASSERT_TRUE(invalid.status.has_value());
  EXPECT_EQ(invalid.status->code(), StatusCode::UNKNOWN);
  EXPECT_TRUE(invalid.outputs.empty());
}

#endif

TEST(DiTRequestTest, GeneratesAudioOutputByRequestKind) {
  DiTGenerationParams params;
  params.audio_sampling_rate = 24000;
  DiTRequest request = create_request(DiTRequestKind::kAudio, params);
  request.handle_forward_output(torch::zeros({1, 32}));

  DiTRequestOutput output = request.generate_output();

  ASSERT_EQ(output.outputs.size(), 1u);
  ASSERT_GE(output.outputs[0].audio.size(), 12u);
  EXPECT_EQ(output.outputs[0].audio.substr(0, 4), "RIFF");
  EXPECT_EQ(output.outputs[0].audio.substr(8, 4), "WAVE");
  EXPECT_TRUE(output.outputs[0].image.empty());
  EXPECT_TRUE(output.outputs[0].video.empty());
}

TEST(DiTRequestTest, GeneratesTextOutputByRequestKind) {
  DiTRequest request = create_request(DiTRequestKind::kText);
  request.handle_forward_text_output("generated text");

  DiTRequestOutput output = request.generate_output();

  ASSERT_EQ(output.outputs.size(), 1u);
  EXPECT_EQ(output.outputs[0].text, "generated text");
  EXPECT_TRUE(output.outputs[0].image.empty());
  EXPECT_TRUE(output.outputs[0].video.empty());
  EXPECT_TRUE(output.outputs[0].audio.empty());
}

TEST(DiTRequestTest, GeneratesSingleImageOutputByDefault) {
  DiTRequest request = create_request(DiTRequestKind::kImage);
  request.handle_forward_output(torch::zeros({1, 3, 2, 2}));
  const int64_t before =
      HISTOGRAM_dit_output_build_latency_milliseconds.count();

  const DiTRequestOutput output = request.generate_output();

  EXPECT_EQ(HISTOGRAM_dit_output_build_latency_milliseconds.count(),
            before + 1);
  ASSERT_EQ(output.outputs.size(), 1u);
  EXPECT_FALSE(output.outputs[0].image.empty());
  EXPECT_TRUE(output.outputs[0].video.empty());
  EXPECT_TRUE(output.outputs[0].audio.empty());
  EXPECT_EQ(output.outputs[0].index, 0);
}

TEST(DiTRequestTest, GeneratesImageOutputsAndRecordsOneMetricSample) {
  DiTGenerationParams params;
  params.num_images_per_prompt = 2;
  DiTRequest request = create_request(DiTRequestKind::kImage, params);
  request.handle_forward_output(torch::zeros({2, 3, 2, 2}));
  const int64_t before =
      HISTOGRAM_dit_output_build_latency_milliseconds.count();

  const DiTRequestOutput output = request.generate_output();

  EXPECT_EQ(HISTOGRAM_dit_output_build_latency_milliseconds.count(),
            before + 1);
  ASSERT_EQ(output.outputs.size(), 2u);
  EXPECT_FALSE(output.outputs[0].image.empty());
  EXPECT_FALSE(output.outputs[1].image.empty());
  EXPECT_TRUE(output.outputs[0].video.empty());
  EXPECT_TRUE(output.outputs[0].audio.empty());
  EXPECT_EQ(output.outputs[0].index, 0);
  EXPECT_EQ(output.outputs[1].index, 1);
  EXPECT_EQ(output.outputs[0].image, output.outputs[1].image);
}

TEST(DiTRequestTest, GeneratesImageAndVideoOutputsFromUInt8Tensors) {
  {
    SCOPED_TRACE("image_uint8");
    DiTGenerationParams params;
    params.num_images_per_prompt = 2;
    DiTRequest request = create_request(DiTRequestKind::kImage, params);
    const torch::Tensor batch =
        torch::tensor(
            {10,  20,  30,  40,  50,  60,  70,  80,  90,  100, 110, 120,
             130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240},
            torch::dtype(torch::kUInt8))
            .reshape({2, 3, 2, 2});
    request.handle_forward_output(batch);

    const DiTRequestOutput output = request.generate_output();

    ASSERT_EQ(output.outputs.size(), 2u);
    OpenCVImageDecoder decoder;
    for (size_t index = 0; index < output.outputs.size(); ++index) {
      EXPECT_TRUE(output.outputs[index].video.empty());
      EXPECT_TRUE(output.outputs[index].audio.empty());
      EXPECT_EQ(output.outputs[index].index, index);
      torch::Tensor decoded;
      ASSERT_TRUE(decoder.decode(output.outputs[index].image, decoded));
      EXPECT_TRUE(torch::equal(decoded, batch[static_cast<int64_t>(index)]));
    }
  }

  {
    SCOPED_TRACE("image_rgba_uint8");
    DiTRequest request = create_request(DiTRequestKind::kImage);
    const torch::Tensor rgba =
        torch::tensor(
            {11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26},
            torch::dtype(torch::kUInt8))
            .reshape({1, 4, 2, 2});
    request.handle_forward_output(rgba);

    const DiTRequestOutput output = request.generate_output();

    ASSERT_EQ(output.outputs.size(), 1u);
    OpenCVImageDecoder decoder;
    torch::Tensor decoded;
    ASSERT_TRUE(decoder.decode(output.outputs[0].image,
                               decoded,
                               /*preserve_alpha=*/true));
    EXPECT_TRUE(torch::equal(decoded, rgba[0]));
  }

  {
    SCOPED_TRACE("video_uint8");
    DiTGenerationParams params;
    params.num_videos_per_prompt = 1;
    params.video_fps = 8.0;
    DiTRequest request = create_request(DiTRequestKind::kVideo, params);
    const torch::Tensor video =
        torch::full({1, 2, 3, 16, 16}, 128, torch::kUInt8);
    request.handle_forward_output(video);

    const DiTRequestOutput output = request.generate_output();

    ASSERT_EQ(output.outputs.size(), 1u);
    EXPECT_FALSE(output.outputs[0].video.empty());
    EXPECT_TRUE(output.outputs[0].image.empty());
    EXPECT_TRUE(output.outputs[0].audio.empty());
    EXPECT_EQ(output.outputs[0].num_frames, 2);
    EXPECT_EQ(output.outputs[0].height, 16);
    EXPECT_EQ(output.outputs[0].width, 16);
    EXPECT_DOUBLE_EQ(output.outputs[0].video_fps, 8.0);
    FFmpegVideoDecoder decoder;
    torch::Tensor frames;
    VideoMetadata metadata;
    ASSERT_TRUE(decoder.decode(output.outputs[0].video, frames, metadata));
    EXPECT_EQ(frames.sizes(), (std::vector<int64_t>{2, 3, 16, 16}));
    EXPECT_NEAR(frames.to(torch::kFloat32).mean().item<float>(), 128.0f, 16.0f);
  }
}

}  // namespace
}  // namespace xllm
