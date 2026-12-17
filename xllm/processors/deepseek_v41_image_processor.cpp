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
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <future>
#include <vector>

#include "core/common/constants.h"
#include "core/util/blocking_counter.h"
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
  if (!use_compress_pad_layout) {
    if (max_w_float < 1.0) {
      const int64_t max_h = std::max<int64_t>(1, (max_n_token - 2) / 2);
      best_height = max_h * cell;
      best_width = cell;
    } else if (max_h_float < 1.0) {
      const int64_t max_w = std::max<int64_t>(1, max_n_token - 3);
      best_height = cell;
      best_width = max_w * cell;
    } else {
      const int64_t max_w = static_cast<int64_t>(std::floor(max_w_float));
      const int64_t max_h = static_cast<int64_t>(std::floor(max_h_float));
      const double beta = std::min(max_w * cell / width, max_h * cell / height);
      best_width = static_cast<int64_t>(std::floor(width * beta / patch_size)) *
                   patch_size;
      best_height =
          static_cast<int64_t>(std::floor(height * beta / patch_size)) *
          patch_size;
    }
  } else if (max_w_float < 1.0) {
    int64_t max_w = 1;
    int64_t max_h = (max_n_token - 2) / (max_w + 1);
    if (max_h % 2 == 1) {
      max_h -= 1;
    }
    best_width = max_w * cell;
    best_height = max_h * cell;
  } else if (max_h_float < 2.0) {
    int64_t max_h = 2;
    int64_t max_w = ((max_n_token - 2) / max_h) - 1;
    best_width = max_w * cell;
    best_height = max_h * cell;
  } else {
    int64_t max_w = static_cast<int64_t>(std::floor(max_w_float));
    int64_t max_h = static_cast<int64_t>(std::floor(max_h_float));
    if (max_h % 2 == 1) {
      max_h -= 1;
    }
    double beta = std::min(max_w * cell / width, max_h * cell / height);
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
    const Tokenizer* tokenizer) {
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
  if (tokenizer != nullptr && args.image_token_id() >= 0) {
    use_compress_pad_layout_ = uses_deepseek_v41_compress_pad_layout(
        *tokenizer, args.image_token_id());
  }
  max_n_token_ = args.mm_image_max_tokens();
  const int64_t min_max_tokens =
      use_compress_pad_layout_ ? (kMinImageTokensCompressPad + kPadSlots)
                               : kMinImageTokensReadingOrder;
  CHECK(max_n_token_ == 0 || max_n_token_ >= min_max_tokens)
      << "max_image_tokens must be 0 (disabled) or at least " << min_max_tokens
      << ", got " << max_n_token_;
  min_pixels_ = args.mm_image_min_pixels();
}

void DeepseekV41ImageProcessor::process_image(const torch::Tensor& image,
                                              torch::Tensor& pixel_values,
                                              torch::Tensor& grid) const {
  const int64_t p = patch_size_;
  const int64_t r = downsample_ratio_;
  const auto& img = image;  // [C, H, W], 8-bit in [0, 255]
  const int64_t channels = channels_;
  const int64_t src_h = img.size(1);
  const int64_t src_w = img.size(2);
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
  const int64_t token_limit =
      max_n_token_ > 0 ? max_n_token_ - pad_reserve : 0;
  int64_t budget = token_limit;
  int64_t num_tokens = grid_tokens(
      best_height / p, best_width / p, r, use_compress_pad_layout_);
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
  const int64_t n_vit_h = best_height / p;
  const int64_t n_vit_w = best_width / p;

  // Resize preserving aspect, then grey-pad to (best_height, best_width).
  double scale = std::min(best_width / width, best_height / height);
  int64_t fit_w =
      std::max<int64_t>(1, static_cast<int64_t>(std::llround(width * scale)));
  int64_t fit_h =
      std::max<int64_t>(1, static_cast<int64_t>(std::llround(height * scale)));
  // The image already carries 8-bit data in [0, 255]; resize_pil_bicubic
  // mirrors Pillow's 8bpc resampler and passes a uint8 input through without
  // quantization, so there is no float round-trip here.
  auto resized = transforms::resize_pil_bicubic(img, fit_h, fit_w);
  // Grey-pad canvas, explicitly 8-bit in [0, 255] like `resized` (which
  // resize_pil_bicubic always returns as uint8); pinning the dtype keeps the
  // uint8 block from being implicitly promoted if a caller ever passes a
  // non-uint8 `img`.
  // Wave 5C-OPT7: Single-pass 256-entry BF16 LUT direct patchify (replaces 6 float32/permute passes!).
  const int64_t top = (best_height - fit_h) / 2;
  const int64_t left = (best_width - fit_w) / 2;
  if (resized.device().is_cpu() && resized.scalar_type() == torch::kUInt8) {
    static const bool mk_u8_pixels = []() {
      const char* e = std::getenv("XLLM_DSV41_MK_UINT8_PIXELS");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    if (mk_u8_pixels) {
      const torch::Tensor r_c = resized.contiguous();
      const uint8_t* src = r_c.data_ptr<uint8_t>();
      pixel_values = torch::empty(
          {n_vit_h * n_vit_w, channels, p, p},
          torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
      uint8_t* dst = pixel_values.data_ptr<uint8_t>();
      constexpr uint8_t kPadU8 = 127;
      const int64_t patch_elems = channels * p * p;
      const int64_t c_stride_dst = p * p;
      const int64_t src_hw = fit_h * fit_w;
      for (int64_t py = 0; py < n_vit_h; ++py) {
        const int64_t y0 = py * p;
        const bool interior_y = (y0 >= top) && (y0 + p <= top + fit_h);
        for (int64_t px = 0; px < n_vit_w; ++px) {
          const int64_t x0 = px * p;
          uint8_t* patch_dst = dst + (py * n_vit_w + px) * patch_elems;
          if (interior_y && (x0 >= left) && (x0 + p <= left + fit_w)) {
            const int64_t base_off = (y0 - top) * fit_w + (x0 - left);
            for (int64_t c = 0; c < channels; ++c) {
              const uint8_t* src_c = src + c * src_hw + base_off;
              uint8_t* dst_c = patch_dst + c * c_stride_dst;
              for (int64_t dy = 0; dy < p; ++dy) {
                std::memcpy(dst_c + dy * p, src_c + dy * fit_w, static_cast<size_t>(p));
              }
            }
          } else {
            for (int64_t c = 0; c < channels; ++c) {
              const uint8_t* src_c = src + c * src_hw;
              uint8_t* dst_c = patch_dst + c * c_stride_dst;
              for (int64_t dy = 0; dy < p; ++dy) {
                const int64_t sy = y0 + dy - top;
                uint8_t* dst_row = dst_c + dy * p;
                if (sy < 0 || sy >= fit_h) {
                  std::memset(dst_row, kPadU8, static_cast<size_t>(p));
                } else {
                  const uint8_t* src_row = src_c + sy * fit_w;
                  for (int64_t dx = 0; dx < p; ++dx) {
                    const int64_t sx = x0 + dx - left;
                    dst_row[dx] = (sx >= 0 && sx < fit_w) ? src_row[sx] : kPadU8;
                  }
                }
              }
            }
          }
        }
      }
      grid = torch::tensor({n_vit_h, n_vit_w}, torch::dtype(torch::kInt64))
                 .reshape({1, 2});
      return;
    }
    static const std::array<c10::BFloat16, 256> kNormLut = []() {
      std::array<c10::BFloat16, 256> lut{};
      auto t = torch::arange(256, torch::kFloat32);
      t = ((t / 255.0) - 0.5) / 0.5;
      t = t.to(torch::kBFloat16).contiguous();
      const auto* ptr = t.data_ptr<c10::BFloat16>();
      for (int i = 0; i < 256; ++i) lut[i] = ptr[i];
      return lut;
    }();
    const torch::Tensor r_c = resized.contiguous();
    const uint8_t* src = r_c.data_ptr<uint8_t>();
    pixel_values = torch::empty(
        {n_vit_h * n_vit_w, channels, p, p},
        torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCPU));
    c10::BFloat16* dst = pixel_values.data_ptr<c10::BFloat16>();
    const c10::BFloat16 pad_val = kNormLut[127];
    const int64_t patch_elems = channels * p * p;
    const int64_t c_stride_dst = p * p;
    const int64_t src_hw = fit_h * fit_w;
    for (int64_t py = 0; py < n_vit_h; ++py) {
      const int64_t y0 = py * p;
      const bool interior_y = (y0 >= top) && (y0 + p <= top + fit_h);
      for (int64_t px = 0; px < n_vit_w; ++px) {
        const int64_t x0 = px * p;
        c10::BFloat16* patch_dst = dst + (py * n_vit_w + px) * patch_elems;
        if (interior_y && (x0 >= left) && (x0 + p <= left + fit_w)) {
          const int64_t base_off = (y0 - top) * fit_w + (x0 - left);
          for (int64_t c = 0; c < channels; ++c) {
            const uint8_t* src_c = src + c * src_hw + base_off;
            c10::BFloat16* dst_c = patch_dst + c * c_stride_dst;
            for (int64_t dy = 0; dy < p; ++dy) {
              const uint8_t* src_row = src_c + dy * fit_w;
              c10::BFloat16* dst_row = dst_c + dy * p;
              for (int64_t dx = 0; dx < p; ++dx) {
                dst_row[dx] = kNormLut[src_row[dx]];
              }
            }
          }
        } else {
          for (int64_t c = 0; c < channels; ++c) {
            const uint8_t* src_c = src + c * src_hw;
            c10::BFloat16* dst_c = patch_dst + c * c_stride_dst;
            for (int64_t dy = 0; dy < p; ++dy) {
              const int64_t sy = y0 + dy - top;
              c10::BFloat16* dst_row = dst_c + dy * p;
              if (sy < 0 || sy >= fit_h) {
                for (int64_t dx = 0; dx < p; ++dx) dst_row[dx] = pad_val;
              } else {
                const uint8_t* src_row = src_c + sy * fit_w;
                for (int64_t dx = 0; dx < p; ++dx) {
                  const int64_t sx = x0 + dx - left;
                  dst_row[dx] = (sx >= 0 && sx < fit_w) ? kNormLut[src_row[sx]] : pad_val;
                }
              }
            }
          }
        }
      }
    }
  } else {
    auto canvas = torch::full(
        {channels, best_height, best_width},
        127.0,
        torch::TensorOptions().dtype(torch::kUInt8).device(img.device()));
    canvas.index_put_({torch::indexing::Slice(),
                       torch::indexing::Slice(top, top + fit_h),
                       torch::indexing::Slice(left, left + fit_w)},
                      resized);
    auto x = canvas / 255.0;
    x = (x - 0.5) / 0.5;
    x = x.to(torch::kBFloat16);
    pixel_values = x.reshape({channels, n_vit_h, p, n_vit_w, p})
                       .permute({1, 3, 0, 2, 4})
                       .reshape({n_vit_h * n_vit_w, channels, p, p})
                       .contiguous();
  }
  grid = torch::tensor({n_vit_h, n_vit_w}, torch::dtype(torch::kInt64))
             .reshape({1, 2});
}

bool DeepseekV41ImageProcessor::process(
    const std::vector<torch::Tensor>& images,
    std::vector<MMDataItem>& output_items) const {
  output_items.clear();
  const size_t n = images.size();
  for (const auto& image : images) {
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
  if (n <= 1) {
    output_items.reserve(n);
    for (const auto& image : images) {
      torch::Tensor pixel_values, grid;
      process_image(image, pixel_values, grid);
      output_items.emplace_back(
          MMType::IMAGE,
          MMDict{{"pixel_values", pixel_values}, {"image_grid_thw", grid}});
    }
    return true;
  }
  std::vector<torch::Tensor> pvs(n), grids(n);
  static ThreadPool* img_proc_pool = new ThreadPool(
      /*num_threads=*/16, /*cpu_binding=*/false, /*name=*/"DSV41ImgProc");
  BlockingCounter img_cnt(static_cast<int32_t>(n - 1));
  for (size_t i = 1; i < n; ++i) {
    img_proc_pool->schedule([&, i]() {
      process_image(images[i], pvs[i], grids[i]);
      img_cnt.decrement_count();
    });
  }
  process_image(images[0], pvs[0], grids[0]);
  img_cnt.wait();
  output_items.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    output_items.emplace_back(
        MMType::IMAGE,
        MMDict{{"pixel_values", std::move(pvs[i])},
               {"image_grid_thw", std::move(grids[i])}});
  }
  return true;
}

}  // namespace xllm
