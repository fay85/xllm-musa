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

#include <torch/types.h>

#include <cstdint>
#include <memory>

namespace xllm {

// Accept CPU NV12 chunks as the decoder produces them. The audio and video
// producers may run concurrently. Join both before finalizing the container.
class Nv12Mp4Encoder final {
 public:
  Nv12Mp4Encoder(int32_t width,
                 int32_t height,
                 int32_t fps,
                 int32_t audio_rate);
  ~Nv12Mp4Encoder();
  // Write complete RGB frames directly into the shared NV12 queue.
  static void convert_rgb(const torch::Tensor& rgb, torch::Tensor nv12);
  void append(const torch::Tensor& frames);
  void write_audio(const torch::Tensor& samples);
  torch::Tensor finish();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xllm
