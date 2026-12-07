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

#include <cstdint>

namespace lanczos {

void resize_8bpc(const uint8_t* src,
                 int32_t src_w,
                 int32_t src_h,
                 int32_t channels,
                 int32_t dst_w,
                 int32_t dst_h,
                 uint8_t* dst);

void resize_f32(const float* src,
                int32_t src_w,
                int32_t src_h,
                int32_t channels,
                int32_t dst_w,
                int32_t dst_h,
                float* dst);

// NCHW uint8 image, batch 1. Matches PIL's channel-last Lanczos resize and
// returns NCHW. Channels stay 3 or 4; alpha is not invented.
inline torch::Tensor resize_rgba_like_pil(const torch::Tensor& image,
                                          int64_t dst_width,
                                          int64_t dst_height) {
  CHECK(image.dim() == 4);
  CHECK(image.size(0) == 1);
  CHECK(image.scalar_type() == torch::kUInt8);
  CHECK(image.device().is_cpu());
  CHECK(dst_width > 0 && dst_height > 0);
  CHECK(dst_width <= 32768 && dst_height <= 32768);
  const int64_t channels = image.size(1);
  const int64_t src_height = image.size(2);
  const int64_t src_width = image.size(3);
  CHECK(channels >= 1 && channels <= 4);
  CHECK(src_width <= 32768 && src_height <= 32768);
  auto src = image.squeeze(0).permute({1, 2, 0}).contiguous();
  auto dst = torch::empty({dst_height, dst_width, channels}, image.options());
  resize_8bpc(src.data_ptr<uint8_t>(),
              static_cast<int32_t>(src_width),
              static_cast<int32_t>(src_height),
              static_cast<int32_t>(channels),
              static_cast<int32_t>(dst_width),
              static_cast<int32_t>(dst_height),
              dst.data_ptr<uint8_t>());
  return dst.permute({2, 0, 1}).unsqueeze(0).contiguous();
}

}  // namespace lanczos
