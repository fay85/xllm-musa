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

#include <optional>
#include <vector>

#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/multimodal/mm_type.h"
#include "processors/processor_util.h"

namespace xllm {

class ImageProcessor {
 public:
  // Return std::nullopt when metadata requires full preprocessing.
  virtual std::optional<MMDataItem> compute_metadata(const MediaHeader&) const {
    return std::nullopt;
  }

  virtual ~ImageProcessor() = default;

  // Returns true when `process()` requires all input images in a single call
  // to share the same [C, H, W] shape. Processors that handle each image
  // independently can override this to false so mixed-size requests stay in
  // one parallel batch instead of splitting into serial 1-image buckets.
  virtual bool requires_uniform_image_shapes() const { return true; }

  virtual bool process(const std::vector<torch::Tensor>& images,
                       std::vector<MMDataItem>& output_items) const = 0;

 protected:
  static MMDataItem image_metadata_from_grid(int64_t grid_h,
                                             int64_t grid_w,
                                             int32_t merge_size) {
    auto grid = torch::tensor({int64_t{1}, grid_h, grid_w}).reshape({1, 3});
    MMDataItem item(MMType::IMAGE, MMDict{{"image_grid_thw", grid}});
    item.mutable_state().mutable_mm_token_num() =
        grid_thw_token_num(grid, merge_size);
    return item;
  }

  ImageProcessor() = default;
  explicit ImageProcessor(const ModelArgs& args)
      : output_dtype_(get_pixel_output_dtype(args.dtype())) {}

  torch::ScalarType output_dtype_ = torch::kFloat32;
};

class ImageNoneProcessor final : public ImageProcessor {
 public:
  ImageNoneProcessor() = default;
  explicit ImageNoneProcessor(const ModelArgs&) {}

  bool process(const std::vector<torch::Tensor>& images,
               std::vector<MMDataItem>& output_items) const override {
    LOG(ERROR) << "Image processor is not configured.";
    return false;
  }
};

}  // namespace xllm
