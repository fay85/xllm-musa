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

#include "processors/deepseek_v41_image_processor.h"

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "core/common/constants.h"
#include "core/platform/platform.h"
#include "core/util/threadpool.h"
#include "core/util/utils.h"
#include "processors/deepseek_v41_prompt_processor.h"
#include "processors/transforms.h"

namespace xllm {

namespace {

// An image block never shrinks below a 1x1 ViT grid: 4 tokens in reading order
// (`[START, IMG, NEWLINE, END]`), or 6 tokens in compress-pad layout.
constexpr int64_t kMinImageTokensReadingOrder = 4;
constexpr int64_t kMinImageTokensCompressPad = 6;
// Splice-time pads reserved by the prompt processor before the image block.
constexpr int64_t kPadSlots = kDeepseekV41CompressPadTo - 1;
constexpr size_t kMaxImageProcessThreads = 8;

const std::array<torch::BFloat16, 256>& u8_norm_lut() {
  static const std::array<torch::BFloat16, 256> kNormLut = []() {
    std::array<torch::BFloat16, 256> lut{};
    torch::Tensor vals = torch::arange(/*end=*/256, torch::kFloat32);
    vals = ((vals / 255.0) - 0.5) / 0.5;
    vals = vals.to(torch::kBFloat16).contiguous();
    const torch::BFloat16* ptr = vals.data_ptr<torch::BFloat16>();
    for (int32_t i = 0; i < 256; ++i) {
      lut[static_cast<size_t>(i)] = ptr[i];
    }
    return lut;
  }();
  return kNormLut;
}

void copy_u8_patch_channel_to_bf16(const uint8_t* src_c,
                                   torch::BFloat16* dst_c,
                                   int64_t fit_h,
                                   int64_t fit_w,
                                   int64_t y0,
                                   int64_t x0,
                                   int64_t top,
                                   int64_t left,
                                   int64_t patch_size,
                                   const std::array<torch::BFloat16, 256>& lut,
                                   torch::BFloat16 pad_val) {
  const int64_t dy_begin = std::clamp<int64_t>(top - y0, 0, patch_size);
  const int64_t dy_end =
      std::clamp<int64_t>(top + fit_h - y0, dy_begin, patch_size);
  const int64_t dx_begin = std::clamp<int64_t>(left - x0, 0, patch_size);
  const int64_t dx_end =
      std::clamp<int64_t>(left + fit_w - x0, dx_begin, patch_size);

  for (int64_t dy = 0; dy < dy_begin; ++dy) {
    std::fill_n(dst_c + dy * patch_size, patch_size, pad_val);
  }
  for (int64_t dy = dy_begin; dy < dy_end; ++dy) {
    const int64_t sy = y0 + dy - top;
    const uint8_t* src_row = src_c + sy * fit_w;
    torch::BFloat16* dst_row = dst_c + dy * patch_size;
    std::fill_n(dst_row, dx_begin, pad_val);
    for (int64_t dx = dx_begin; dx < dx_end; ++dx) {
      dst_row[dx] = lut[src_row[x0 + dx - left]];
    }
    std::fill_n(dst_row + dx_end, patch_size - dx_end, pad_val);
  }
  for (int64_t dy = dy_end; dy < patch_size; ++dy) {
    std::fill_n(dst_c + dy * patch_size, patch_size, pad_val);
  }
}

torch::Tensor patchify_u8_cpu(const torch::Tensor& resized,
                              int64_t channels,
                              int64_t n_vit_h,
                              int64_t n_vit_w,
                              int64_t patch_size,
                              int64_t fit_h,
                              int64_t fit_w,
                              int64_t top,
                              int64_t left) {
  constexpr uint8_t kPadU8 = 127;
  const torch::Tensor resized_contig = resized.contiguous();
  const uint8_t* src = resized_contig.data_ptr<uint8_t>();
  torch::Tensor pixel_values = torch::empty(
      {n_vit_h * n_vit_w, channels, patch_size, patch_size},
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  uint8_t* dst = pixel_values.data_ptr<uint8_t>();
  const int64_t c_stride_dst = patch_size * patch_size;
  const int64_t patch_elems = channels * c_stride_dst;
  const int64_t src_hw = fit_h * fit_w;
  for (int64_t py = 0; py < n_vit_h; ++py) {
    const int64_t y0 = py * patch_size;
    const bool interior_y = (y0 >= top) && (y0 + patch_size <= top + fit_h);
    for (int64_t px = 0; px < n_vit_w; ++px) {
      const int64_t x0 = px * patch_size;
      uint8_t* patch_dst = dst + (py * n_vit_w + px) * patch_elems;
      if (interior_y && (x0 >= left) && (x0 + patch_size <= left + fit_w)) {
        const int64_t base_off = (y0 - top) * fit_w + (x0 - left);
        for (int64_t c = 0; c < channels; ++c) {
          const uint8_t* src_c = src + c * src_hw + base_off;
          uint8_t* dst_c = patch_dst + c * c_stride_dst;
          for (int64_t dy = 0; dy < patch_size; ++dy) {
            std::memcpy(dst_c + dy * patch_size,
                        src_c + dy * fit_w,
                        static_cast<size_t>(patch_size));
          }
        }
        continue;
      }
      const int64_t dy_begin = std::clamp<int64_t>(top - y0, 0, patch_size);
      const int64_t dy_end =
          std::clamp<int64_t>(top + fit_h - y0, dy_begin, patch_size);
      const int64_t dx_begin = std::clamp<int64_t>(left - x0, 0, patch_size);
      const int64_t dx_end =
          std::clamp<int64_t>(left + fit_w - x0, dx_begin, patch_size);
      for (int64_t c = 0; c < channels; ++c) {
        const uint8_t* src_c = src + c * src_hw;
        uint8_t* dst_c = patch_dst + c * c_stride_dst;
        for (int64_t dy = 0; dy < dy_begin; ++dy) {
          std::memset(
              dst_c + dy * patch_size, kPadU8, static_cast<size_t>(patch_size));
        }
        for (int64_t dy = dy_begin; dy < dy_end; ++dy) {
          const int64_t sy = y0 + dy - top;
          const uint8_t* src_row = src_c + sy * fit_w;
          uint8_t* dst_row = dst_c + dy * patch_size;
          std::memset(dst_row, kPadU8, static_cast<size_t>(dx_begin));
          if (dx_end > dx_begin) {
            std::memcpy(dst_row + dx_begin,
                        src_row + (x0 + dx_begin - left),
                        static_cast<size_t>(dx_end - dx_begin));
          }
          std::memset(dst_row + dx_end,
                      kPadU8,
                      static_cast<size_t>(patch_size - dx_end));
        }
        for (int64_t dy = dy_end; dy < patch_size; ++dy) {
          std::memset(
              dst_c + dy * patch_size, kPadU8, static_cast<size_t>(patch_size));
        }
      }
    }
  }
  return pixel_values;
}

torch::Tensor normalize_u8_patches_to_bf16(const torch::Tensor& resized,
                                           int64_t channels,
                                           int64_t n_vit_h,
                                           int64_t n_vit_w,
                                           int64_t patch_size,
                                           int64_t fit_h,
                                           int64_t fit_w,
                                           int64_t top,
                                           int64_t left) {
  CHECK_EQ(resized.dim(), 3);
  CHECK_EQ(resized.size(0), channels);
  CHECK_EQ(resized.size(1), fit_h);
  CHECK_EQ(resized.size(2), fit_w);
  CHECK_EQ(resized.scalar_type(), torch::kUInt8);
  CHECK(resized.device().is_cpu());
  const std::array<torch::BFloat16, 256>& lut = u8_norm_lut();
  const torch::Tensor resized_contig = resized.contiguous();
  const uint8_t* src = resized_contig.data_ptr<uint8_t>();
  torch::Tensor pixel_values = torch::empty(
      {n_vit_h * n_vit_w, channels, patch_size, patch_size},
      torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU));
  torch::BFloat16* dst = pixel_values.data_ptr<torch::BFloat16>();
  const torch::BFloat16 pad_val = lut[127];
  const int64_t c_stride_dst = patch_size * patch_size;
  const int64_t patch_elems = channels * c_stride_dst;
  const int64_t src_hw = fit_h * fit_w;
  for (int64_t py = 0; py < n_vit_h; ++py) {
    const int64_t y0 = py * patch_size;
    for (int64_t px = 0; px < n_vit_w; ++px) {
      const int64_t x0 = px * patch_size;
      torch::BFloat16* patch_dst = dst + (py * n_vit_w + px) * patch_elems;
      for (int64_t c = 0; c < channels; ++c) {
        copy_u8_patch_channel_to_bf16(src + c * src_hw,
                                      patch_dst + c * c_stride_dst,
                                      fit_h,
                                      fit_w,
                                      y0,
                                      x0,
                                      top,
                                      left,
                                      patch_size,
                                      lut,
                                      pad_val);
      }
    }
  }
  return pixel_values;
}

MPMCThreadPool& image_process_pool() {
  static const size_t num_threads =
      std::min<size_t>(std::max<size_t>(std::thread::hardware_concurrency(), 1),
                       kMaxImageProcessThreads);
  static MPMCThreadPool pool(num_threads,
                             /*cpu_binding=*/false,
                             /*fn=*/nullptr,
                             /*ln=*/0,
                             /*pool_name=*/"DeepseekV41ImageProcessor");
  return pool;
}

// Reference inference/image_processor.py:num_image_tokens (reading order) or
// vllm mm_preprocess.py:grid_tokens (compress-pad layout).
int64_t grid_tokens(int64_t n_vit_h,
                    int64_t n_vit_w,
                    int64_t downsample_ratio,
                    bool use_compress_pad_layout) {
  const int64_t n_llm_h = util::ceil_div(n_vit_h, downsample_ratio);
  const int64_t n_llm_w = util::ceil_div(n_vit_w, downsample_ratio);
  int64_t num_tokens = n_llm_h * (n_llm_w + 1) + 2;
  if (!use_compress_pad_layout) {
    return num_tokens;
  }
  if (n_llm_h % 2 == 1) {
    num_tokens += n_llm_w + 1;
  }
  num_tokens += ((((n_llm_h + 1) / 2) * (n_llm_w + 1)) % 2) * 2;
  return num_tokens;
}

// Mirrors inference/image_processor.py:solve_resize_ratio (reading order) or
// vllm mm_preprocess.py:solve_resize_ratio (compress-pad layout).
void solve_resize_ratio(double height,
                        double width,
                        int64_t patch_size,
                        int64_t downsample_ratio,
                        int64_t max_n_token,
                        bool use_compress_pad_layout,
                        int64_t& best_height,
                        int64_t& best_width,
                        int64_t& num_tokens) {
  CHECK_GT(height, 0.0);
  CHECK_GT(width, 0.0);
  const double ratio = height / width;
  const int64_t cell = patch_size * downsample_ratio;
  const double radicand = (max_n_token - 2) / ratio + 0.25;
  const double max_w_float = radicand > 0.0 ? std::sqrt(radicand) - 0.5 : 0.0;
  const double max_h_float = max_w_float * ratio;
  const double min_h_float = use_compress_pad_layout ? 2.0 : 1.0;
  if (max_w_float < 1.0) {
    int64_t max_h = (max_n_token - 2) / 2;
    if (use_compress_pad_layout && max_h % 2 == 1) {
      max_h -= 1;
    } else if (!use_compress_pad_layout) {
      max_h = std::max<int64_t>(1, max_h);
    }
    best_width = cell;
    best_height = max_h * cell;
  } else if (max_h_float < min_h_float) {
    const int64_t max_h = use_compress_pad_layout ? 2 : 1;
    int64_t max_w = ((max_n_token - 2) / max_h) - 1;
    if (!use_compress_pad_layout) {
      max_w = std::max<int64_t>(1, max_w);
    }
    best_width = max_w * cell;
    best_height = max_h * cell;
  } else {
    const int64_t max_w = static_cast<int64_t>(std::floor(max_w_float));
    int64_t max_h = static_cast<int64_t>(std::floor(max_h_float));
    if (use_compress_pad_layout && max_h % 2 == 1) {
      max_h -= 1;
    }
    const double beta = std::min(max_w * cell / width, max_h * cell / height);
    best_width = static_cast<int64_t>(std::floor(width * beta / patch_size)) *
                 patch_size;
    best_height = static_cast<int64_t>(std::floor(height * beta / patch_size)) *
                  patch_size;
  }
  // Never emit a sub-patch canvas: keep at least one patch per side so the
  // downstream pad/resize always sees positive dimensions.
  best_width = std::max<int64_t>(best_width, patch_size);
  best_height = std::max<int64_t>(best_height, patch_size);
  num_tokens = grid_tokens(best_height / patch_size,
                           best_width / patch_size,
                           downsample_ratio,
                           use_compress_pad_layout);
}

}  // namespace

DeepseekV41ImageProcessor::DeepseekV41ImageProcessor(const ModelArgs& args)
    : DeepseekV41ImageProcessor(args, /*tokenizer=*/nullptr) {}

DeepseekV41ImageProcessor::DeepseekV41ImageProcessor(
    const ModelArgs& args,
    [[maybe_unused]] const Tokenizer* tokenizer) {
  if (args.mm_image_patch_size() > 0) {
    patch_size_ = args.mm_image_patch_size();
  } else if (args.mm_patch_size() > 0) {
    patch_size_ = args.mm_patch_size();
  }
  if (args.mm_downsample_ratio() > 0) {
    downsample_ratio_ = args.mm_downsample_ratio();
  }
  if (args.mm_num_channels() > 0) {
    channels_ = args.mm_num_channels();
  }
#if defined(USE_MUSA)
  if (tokenizer != nullptr && uses_deepseek_v41_reading_order_layout(
                                  *tokenizer, args.image_token_id())) {
    use_compress_pad_layout_ = false;
  }
#endif
  max_n_token_ = args.mm_image_max_tokens();
  const int64_t min_max_tokens = use_compress_pad_layout_
                                     ? (kMinImageTokensCompressPad + kPadSlots)
                                     : kMinImageTokensReadingOrder;
  CHECK(max_n_token_ == 0 || max_n_token_ >= min_max_tokens)
      << "max_image_tokens must be 0 (disabled) or at least " << min_max_tokens
      << ", got " << max_n_token_;
  min_pixels_ = args.mm_image_min_pixels();
  keep_uint8_patches_ = Platform::is_musa();
}

DeepseekV41ImageProcessor::Canvas DeepseekV41ImageProcessor::plan_canvas(
    int64_t src_h,
    int64_t src_w) const {
  const int64_t p = patch_size_;
  const int64_t r = downsample_ratio_;
  double width = static_cast<double>(src_w);
  double height = static_cast<double>(src_h);

  if (min_pixels_ > 0 && width * height > 0 &&
      width * height < static_cast<double>(min_pixels_)) {
    double scale =
        std::sqrt(static_cast<double>(min_pixels_) / (width * height));
    width *= scale;
    height *= scale;
  }

  int64_t best_width = static_cast<int64_t>(std::ceil(width / p)) * p;
  int64_t best_height = static_cast<int64_t>(std::ceil(height / p)) * p;

  // safe_resize: shrink until the block fits within token_limit.
  const int64_t pad_reserve = use_compress_pad_layout_ ? kPadSlots : 0;
  const int64_t min_block_tokens = use_compress_pad_layout_
                                       ? kMinImageTokensCompressPad
                                       : kMinImageTokensReadingOrder;
  const int64_t token_limit = max_n_token_ > 0 ? max_n_token_ - pad_reserve : 0;
  int64_t budget = token_limit;
  int64_t num_tokens =
      grid_tokens(best_height / p, best_width / p, r, use_compress_pad_layout_);
  while (budget >= min_block_tokens && num_tokens > budget) {
    solve_resize_ratio(static_cast<double>(src_h),
                       static_cast<double>(src_w),
                       p,
                       r,
                       budget,
                       use_compress_pad_layout_,
                       best_height,
                       best_width,
                       num_tokens);
    budget -= 1;
  }
  if (max_n_token_ > 0) {
    CHECK_LE(num_tokens, token_limit)
        << "DeepSeek-V4.1 image needs " << num_tokens
        << " tokens, but max_image_tokens leaves " << token_limit;
  }

  // Resize preserving aspect, then grey-pad to (best_height, best_width).
  const double scale = std::min(best_width / width, best_height / height);
  const int64_t fit_w =
      std::max<int64_t>(1, static_cast<int64_t>(std::llround(width * scale)));
  const int64_t fit_h =
      std::max<int64_t>(1, static_cast<int64_t>(std::llround(height * scale)));
  return {best_height, best_width, fit_h, fit_w};
}

MMDataItem DeepseekV41ImageProcessor::spatial_layout(const Canvas& plan) const {
  // This processor emits HW, not THW. Compressor pads occupy prompt
  // positions but never contribute embedding rows.
  const int64_t h = plan.height / patch_size_;
  const int64_t w = plan.width / patch_size_;
  auto grid = torch::tensor({h, w}, torch::kInt64).reshape({1, 2});
  MMDataItem item(MMType::IMAGE, MMDict{{"image_grid_thw", grid}});
  const int64_t rows = util::ceil_div(h, downsample_ratio_);
  const int64_t cols = util::ceil_div(w, downsample_ratio_);
  item.mutable_state().mutable_mm_token_num() =
      static_cast<int32_t>(rows * (cols + 1) + 2);
  return item;
}

std::optional<MMDataItem> DeepseekV41ImageProcessor::compute_metadata(
    const MediaHeader& header) const {
  if (header.height <= 0 || header.width <= 0) {
    return std::nullopt;
  }
  const auto plan = plan_canvas(header.height, header.width);
  // Bound untrusted headers before expanding the prompt or allocating pixels.
  if (plan.height > INT32_MAX / channels_ / 2 / plan.width) {
    return std::nullopt;
  }
  return spatial_layout(plan);
}

torch::Tensor DeepseekV41ImageProcessor::process_image(
    const torch::Tensor& image,
    const Canvas& plan) const {
  const auto& [best_height, best_width, fit_h, fit_w] = plan;
  const int64_t channels = channels_;
  const int64_t p = patch_size_;
  const int64_t n_vit_h = best_height / p;
  const int64_t n_vit_w = best_width / p;
  // The image already carries 8-bit data in [0, 255]; resize_pil_bicubic
  // mirrors Pillow's 8bpc resampler and passes a uint8 input through without
  // quantization, so there is no float round-trip here.
  torch::Tensor resized = transforms::resize_pil_bicubic(image, fit_h, fit_w);
  const int64_t top = (best_height - fit_h) / 2;
  const int64_t left = (best_width - fit_w) / 2;
  if (keep_uint8_patches_ && resized.device().is_cpu() &&
      resized.scalar_type() == torch::kUInt8) {
    // Keep uint8 patches on CPU so the MUSA vision encoder performs
    // H2D + LUT normalization in one device pass.
    return patchify_u8_cpu(
        resized, channels, n_vit_h, n_vit_w, p, fit_h, fit_w, top, left);
  }
  return normalize_u8_patches_to_bf16(
      resized, channels, n_vit_h, n_vit_w, p, fit_h, fit_w, top, left);
}

bool DeepseekV41ImageProcessor::process(
    const std::vector<torch::Tensor>& images,
    std::vector<MMDataItem>& output_items) const {
  output_items.clear();
  const size_t num_images = images.size();
  for (const torch::Tensor& image : images) {
    if (image.dim() != 3 || image.size(0) != channels_) {
      const int64_t got_channels = image.dim() == 3 ? image.size(0) : -1;
      LOG(ERROR) << "DeepSeek-V4.1 image must be [C, H, W] with C=" << channels_
                 << ", got dim " << image.dim() << " and C=" << got_channels;
      return false;
    }
    if (image.size(1) <= 0 || image.size(2) <= 0) {
      LOG(ERROR) << "DeepSeek-V4.1 image must have positive height and width, "
                 << "got " << image.size(1) << "x" << image.size(2);
      return false;
    }
  }

  auto process_one = [&](size_t i) {
    const auto& image = images[i];
    const auto plan = plan_canvas(image.size(1), image.size(2));
    auto item = spatial_layout(plan);
    item.add("pixel_values", process_image(image, plan));
    return item;
  };
  if (num_images == 1) {
    output_items.emplace_back(process_one(0));
  } else if (num_images > 1) {
    output_items.assign(num_images, MMDataItem(MMType::NONE));
    image_process_pool().parallel_for(
        num_images, /*grain=*/1, [&](size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            output_items[i] = process_one(i);
          }
        });
  }
  return true;
}

}  // namespace xllm
