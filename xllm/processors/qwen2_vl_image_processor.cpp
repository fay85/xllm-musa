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

#include "processors/qwen2_vl_image_processor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "processors/transforms.h"

namespace xllm {

namespace {

using Size = std::pair<int32_t, int32_t>;

std::optional<Size> smart_resize(int32_t height,
                                 int32_t width,
                                 int32_t factor = 28,
                                 int32_t min_pixels = 56 * 56,
                                 int32_t max_pixels = 14 * 14 * 4 * 1280) {
  if (static_cast<double>(std::max(height, width)) / std::min(height, width) >
      200) {
    LOG(ERROR) << "Absolute aspect ratio must be smaller than 200, height: "
               << height << ", width: " << width;
    return std::nullopt;
  }

  // Header dimensions can reach INT32_MAX before decoding. Rounding up
  // to a patch boundary can exceed it even when the final grid is small.
  int64_t h_bar =
      static_cast<int64_t>(std::rint(height / static_cast<double>(factor))) *
      factor;
  int64_t w_bar =
      static_cast<int64_t>(std::rint(width / static_cast<double>(factor))) *
      factor;

  const int64_t resized_pixels = h_bar * w_bar;
  if (resized_pixels > max_pixels) {
    double beta = std::sqrt((static_cast<int64_t>(height) * width) /
                            static_cast<double>(max_pixels));
    h_bar = std::max(factor,
                     static_cast<int32_t>(std::floor(
                         height / beta / static_cast<double>(factor))) *
                         factor);
    w_bar = std::max(factor,
                     static_cast<int32_t>(std::floor(
                         width / beta / static_cast<double>(factor))) *
                         factor);
  } else if (resized_pixels < min_pixels) {
    double beta = std::sqrt(
        min_pixels / static_cast<double>(static_cast<int64_t>(height) * width));
    h_bar = static_cast<int32_t>(
                std::ceil(height * beta / static_cast<double>(factor))) *
            factor;
    w_bar = static_cast<int32_t>(
                std::ceil(width * beta / static_cast<double>(factor))) *
            factor;
  }

  return Size{static_cast<int32_t>(h_bar), static_cast<int32_t>(w_bar)};
}

// token-budget smart_resize, mirroring HF Glm5NextImageProcessor. The
// pixel budget is ``tokens * pixels_per_token`` where
// ``pixels_per_token = temporal_factor * factor^2`` and ``factor =
// patch_size * merge_size``. For a single image HF passes
// ``num_frames == temporal_factor`` (the image is temporally duplicated), so
// ``aligned_frames`` is at least ``temporal_factor``; we mirror that here.
std::optional<Size> smart_resize_tokens(int32_t num_frames,
                                        int32_t height,
                                        int32_t width,
                                        int32_t temporal_factor,
                                        int32_t factor,
                                        int32_t min_tokens,
                                        int32_t max_tokens) {
  if (static_cast<double>(std::max(height, width)) / std::min(height, width) >
      200) {
    LOG(ERROR) << "Absolute aspect ratio must be smaller than 200, height: "
               << height << ", width: " << width;
    return std::nullopt;
  }

  const int64_t pixels_per_token =
      static_cast<int64_t>(temporal_factor) * factor * factor;
  int64_t min_pixels = static_cast<int64_t>(min_tokens) * pixels_per_token;
  int64_t max_pixels = static_cast<int64_t>(max_tokens) * pixels_per_token;

  auto align = [](int32_t value, int32_t f) {
    return ((value + f - 1) / f) * f;
  };

  auto fit_within_budget = [&](int32_t aligned_frames) -> Size {
    int32_t low = 1;
    int32_t high = height;
    int32_t best_h = factor;
    int32_t best_w = factor;
    while (low <= high) {
      int32_t content_h = (low + high) / 2;
      int32_t content_w =
          std::max(1,
                   static_cast<int32_t>(std::floor(static_cast<double>(width) *
                                                   content_h / height)));
      int32_t cand_h = align(content_h, factor);
      int32_t cand_w = align(content_w, factor);
      int64_t budget = static_cast<int64_t>(aligned_frames) * cand_h * cand_w;
      if (budget <= max_pixels) {
        best_h = cand_h;
        best_w = cand_w;
        low = content_h + 1;
      } else {
        high = content_h - 1;
      }
    }
    return std::make_pair(best_h, best_w);
  };

  int32_t aligned_frames = std::max(
      temporal_factor,
      static_cast<int32_t>(
          std::rint(num_frames / static_cast<double>(temporal_factor))) *
          temporal_factor);
  int32_t aligned_h = align(height, factor);
  int32_t aligned_w = align(width, factor);
  int64_t aligned_budget =
      static_cast<int64_t>(aligned_frames) * aligned_h * aligned_w;

  if (aligned_budget < min_pixels) {
    double scale =
        std::sqrt(static_cast<double>(min_pixels) /
                  (static_cast<double>(num_frames) * height * width));
    aligned_h = align(
        std::max(1, static_cast<int32_t>(std::ceil(height * scale))), factor);
    aligned_w = align(
        std::max(1, static_cast<int32_t>(std::ceil(width * scale))), factor);
    aligned_budget =
        static_cast<int64_t>(aligned_frames) * aligned_h * aligned_w;
  }

  if (aligned_budget > max_pixels) {
    auto fitted = fit_within_budget(aligned_frames);
    aligned_h = fitted.first;
    aligned_w = fitted.second;
  }

  return std::make_pair(aligned_h, aligned_w);
}

}  // namespace

Qwen2VLImageProcessor::Qwen2VLImageProcessor(const ModelArgs& args,
                                             const ProcessorConfig& config)
    : ImageProcessor(args) {
  image_mean_ = torch::tensor(args.mm_image_normalize_mean(),
                              torch::dtype(torch::kFloat32));
  image_std_ = torch::tensor(args.mm_image_normalize_std(),
                             torch::dtype(torch::kFloat32));
  if (args.mm_image_max_pixels() && args.mm_image_min_pixels()) {
    min_pixels_ = args.mm_image_min_pixels();
    max_pixels_ = args.mm_image_max_pixels();
  } else if (args.mm_image_shortest_edge() && args.mm_image_longest_edge()) {
    min_pixels_ = args.mm_image_shortest_edge();
    max_pixels_ = args.mm_image_longest_edge();
  }
  if (args.mm_image_patch_size() > 0) {
    patch_size_ = args.mm_image_patch_size();
  }
  if (args.mm_image_temporal_patch_size() > 0) {
    temporal_patch_size_ = args.mm_image_temporal_patch_size();
  }
  if (args.mm_image_merge_size() > 0) {
    merge_size_ = args.mm_image_merge_size();
  }
  min_tokens_ = args.mm_image_min_tokens();
  max_tokens_ = args.mm_image_max_tokens();
  use_glm_image_padding_ =
      args.model_type() == "glm5_next" && min_tokens_ > 0 && max_tokens_ > 0;

  min_pixels_ =
      config.value("image.min_pixels",
                   config.value("image.size.shortest_edge", min_pixels_));
  max_pixels_ = config.value(
      "image.max_pixels", config.value("image.size.longest_edge", max_pixels_));
  if (!config.empty("image")) {
    CHECK(min_tokens_ <= 0 || max_tokens_ <= 0)
        << "Pixel overrides are unsupported for token-budget resizing";
    CHECK_GT(min_pixels_, 0) << "min_pixels must be positive";
    CHECK_LE(min_pixels_, max_pixels_)
        << "min_pixels must not exceed max_pixels after merging defaults";
    const int64_t factor = static_cast<int64_t>(patch_size_) * merge_size_;
    CHECK_LE(factor, max_pixels_ / factor)
        << "max_pixels must fit at least one aligned image patch group";
  }

  if (do_rescale_ && do_normalize_) {
    image_mean_.mul_(1.0 / rescale_factor_);
    image_std_.mul_(1.0 / rescale_factor_);
    do_rescale_ = false;
  }
}

std::optional<Size> Qwen2VLImageProcessor::target_size(int32_t height,
                                                       int32_t width) const {
  const int32_t factor = patch_size_ * merge_size_;
  if (min_tokens_ > 0 && max_tokens_ > 0) {
    return smart_resize_tokens(temporal_patch_size_,
                               height,
                               width,
                               temporal_patch_size_,
                               factor,
                               min_tokens_,
                               max_tokens_);
  }
  return smart_resize(height, width, factor, min_pixels_, max_pixels_);
}

std::optional<MMDataItem> Qwen2VLImageProcessor::compute_metadata(
    const MediaHeader& header) const {
  const int32_t height = header.height;
  const int32_t width = header.width;
  if (!do_resize_ || height <= 0 || width <= 0 || patch_size_ <= 0 ||
      merge_size_ <= 0 || temporal_patch_size_ <= 0) {
    return std::nullopt;
  }
  // The token-budget alignment uses signed 32-bit dimensions. Reject
  // oversized headers before computing the aligned canvas.
  if (min_tokens_ > 0 && max_tokens_ > 0 &&
      static_cast<int64_t>(height) * width > INT32_MAX) {
    return std::nullopt;
  }
  const auto size = target_size(height, width);
  if (!size || size->first <= 0 || size->second <= 0) {
    return std::nullopt;
  }
  return image_metadata_from_grid(
      size->first / patch_size_, size->second / patch_size_, merge_size_);
}

bool Qwen2VLImageProcessor::process_image(
    const std::vector<torch::Tensor>& images,
    std::vector<torch::Tensor>& pixel_values,
    std::vector<torch::Tensor>& thw) const {
  torch::Tensor batch_images = torch::stack(images);
  const auto shape = batch_images.sizes();
  const int64_t batch_size = shape[0];
  int64_t resized_height = shape[2];
  int64_t resized_width = shape[3];

  if (do_resize_) {
    const auto size = target_size(static_cast<int32_t>(resized_height),
                                  static_cast<int32_t>(resized_width));
    if (!size) {
      return false;
    }

    std::tie(resized_height, resized_width) = *size;
    if (use_glm_image_padding_) {
      // GLM keeps content aspect ratio and pads only the right/bottom edges.
      // Enlarge content only when its area falls below the minimum token
      // budget.
      const int64_t height = shape[2];
      const int64_t width = shape[3];
      const int64_t factor = static_cast<int64_t>(patch_size_) * merge_size_;
      const bool allow_upscale =
          height * width < static_cast<int64_t>(min_tokens_) * factor * factor;
      double scale = std::min(static_cast<double>(resized_height) / height,
                              static_cast<double>(resized_width) / width);
      if (!allow_upscale) {
        scale = std::min(1.0, scale);
      }
      const int64_t content_height =
          std::clamp(static_cast<int64_t>(std::floor(height * scale)),
                     int64_t{1},
                     resized_height);
      const int64_t content_width =
          std::clamp(static_cast<int64_t>(std::floor(width * scale)),
                     int64_t{1},
                     resized_width);
      if (height != content_height || width != content_width) {
        batch_images = transforms::resize(
            batch_images, {content_height, content_width}, resample_, true);
      }
      auto canvas = torch::zeros(
          {batch_size, images.front().size(0), resized_height, resized_width},
          batch_images.options());
      canvas.slice(2, 0, content_height)
          .slice(3, 0, content_width)
          .copy_(batch_images);
      batch_images = std::move(canvas);
    } else {
      batch_images = transforms::resize(
          batch_images, {resized_height, resized_width}, resample_, true);
    }
  }

  if (do_normalize_) {
    batch_images = transforms::normalize(
        batch_images, image_mean_, image_std_, output_dtype_);
  }

  if (do_rescale_) {
    batch_images = transforms::rescale(batch_images, rescale_factor_);
  }

  torch::Tensor patches = batch_images.unsqueeze(1);
  if (temporal_patch_size_ > 1) {
    torch::Tensor repeats =
        patches.repeat({1, temporal_patch_size_ - 1, 1, 1, 1});
    patches = torch::cat({patches, repeats}, 1);
  }

  const auto patch_shape = patches.sizes();
  const int64_t channel = patch_shape[2];
  const int64_t grid_t = patch_shape[1] / temporal_patch_size_;
  const int64_t grid_h = resized_height / patch_size_;
  const int64_t grid_w = resized_width / patch_size_;
  VLOG(1) << "Image preprocessing: grid_thw=[" << grid_t << "," << grid_h << ","
          << grid_w << "], visual_tokens="
          << grid_t * grid_h * grid_w / (merge_size_ * merge_size_);

  patches = patches.view({batch_size,
                          grid_t,
                          temporal_patch_size_,
                          channel,
                          grid_h / merge_size_,
                          merge_size_,
                          patch_size_,
                          grid_w / merge_size_,
                          merge_size_,
                          patch_size_});

  patches = patches.permute({0, 1, 4, 7, 5, 8, 3, 2, 6, 9});
  torch::Tensor batch_pixel_values = patches.reshape(
      {batch_size,
       grid_t * grid_h * grid_w,
       channel * temporal_patch_size_ * patch_size_ * patch_size_});
  torch::Tensor batch_thw = torch::tensor({grid_t, grid_h, grid_w})
                                .repeat({batch_size, 1})
                                .reshape({batch_size, 1, 3});

  pixel_values = batch_pixel_values.unbind(0);
  thw = batch_thw.unbind(0);
  return true;
}

bool Qwen2VLImageProcessor::process(
    const std::vector<torch::Tensor>& images,
    std::vector<MMDataItem>& output_items) const {
  std::vector<torch::Tensor> pixel_values;
  std::vector<torch::Tensor> thw;
  if (!process_image(images, pixel_values, thw)) {
    return false;
  }

  output_items.clear();
  output_items.reserve(images.size());
  const size_t image_size = images.size();
  for (size_t index = 0; index < image_size; ++index) {
    MMDataItem& item =
        output_items.emplace_back(MMType::IMAGE,
                                  MMDict{{"pixel_values", pixel_values[index]},
                                         {"image_grid_thw", thw[index]}});
    item.mutable_state().mutable_mm_token_num() =
        grid_thw_token_num(thw[index], merge_size_);
  }
  return true;
}

}  // namespace xllm
