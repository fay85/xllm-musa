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

#include "models/dit/pipelines/qwen_image_21_validator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace xllm {
namespace {

constexpr int32_t kQwenImage21MinSize = 32;
constexpr int32_t kQwenImage21MaxSize = 32768;
constexpr int32_t kQwenImage21MinInferenceSteps = 2;
constexpr int32_t kQwenImage21SpatialScale = 16;
constexpr int32_t kQwenImage21MaxConditionImages = 4;
constexpr int64_t kQwenImage21MaxAspectRatio = 200;
constexpr int64_t kQwenImage21ContextInDim = 4096;
constexpr int64_t kQwenImage21LatentChannels = 64;
constexpr uint64_t kQwenImage21OutputChannels = 4;
constexpr std::array<std::string_view, 6> kQwenImage21ReservedPromptTokens = {
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
};

bool contains_reserved_prompt_token(std::string_view prompt) {
  for (const std::string_view reserved : kQwenImage21ReservedPromptTokens) {
    if (prompt.find(reserved) != std::string_view::npos) {
      return true;
    }
  }
  return false;
}

bool is_valid_qwen_image_21_size(int64_t width, int64_t height) {
  return width >= kQwenImage21MinSize && width <= kQwenImage21MaxSize &&
         height >= kQwenImage21MinSize && height <= kQwenImage21MaxSize &&
         width % 32 == 0 && height % 32 == 0;
}

bool has_finite_generation_floats(const DiTGenerationParams& gen) {
  return std::isfinite(gen.true_cfg_scale) &&
         std::isfinite(gen.guidance_scale) && std::isfinite(gen.strength) &&
         std::isfinite(gen.cfg_renorm_min) && std::isfinite(gen.video_fps) &&
         std::isfinite(gen.guidance_scale_2) &&
         std::isfinite(gen.boundary_ratio) && std::isfinite(gen.flow_shift) &&
         std::isfinite(gen.temperature) && std::isfinite(gen.top_p) &&
         std::isfinite(gen.repetition_penalty);
}

std::pair<int64_t, int64_t> calculate_qwen_image_21_dimensions(
    int64_t target_area,
    int64_t width,
    int64_t height) {
  const double ratio = static_cast<double>(width) / static_cast<double>(height);
  const double raw_width = std::sqrt(static_cast<double>(target_area) * ratio);
  const double raw_height = raw_width / ratio;
  const int64_t aligned_w =
      static_cast<int64_t>(std::floor(raw_width / 32.0 + 0.5)) * 32;
  const int64_t aligned_h =
      static_cast<int64_t>(std::floor(raw_height / 32.0 + 0.5)) * 32;
  return {aligned_w, aligned_h};
}

bool validate_qwen_image_21_vae_width(int64_t width,
                                      int32_t vae_size,
                                      const char* label,
                                      Status& status) {
  if (vae_size > 1 && width / kQwenImage21SpatialScale < vae_size) {
    const int64_t min_width =
        ((static_cast<int64_t>(vae_size) * kQwenImage21SpatialScale + 31) /
         32) *
        32;
    status = Status(
        StatusCode::INVALID_ARGUMENT,
        std::string("QwenImage21 ") + label + " width " +
            std::to_string(width) +
            " is too narrow for vae_size=" + std::to_string(vae_size) +
            "; requires width // " + std::to_string(kQwenImage21SpatialScale) +
            " >= " + std::to_string(vae_size) +
            " (minimum 32-aligned width: " + std::to_string(min_width) + ")");
    return false;
  }
  return true;
}

bool validate_qwen_image_21_dense_mask_budget(int64_t prompt_tokens,
                                              int64_t condition_tokens,
                                              int64_t target_tokens,
                                              bool has_padding,
                                              int32_t sp_size,
                                              int64_t max_mask_bytes,
                                              Status& status) {
  if (max_mask_bytes <= 0) {
    return true;
  }
  const int64_t sp_padding =
      (sp_size > 1) ? ((sp_size - (target_tokens % sp_size)) % sp_size) : 0;
  const bool allow_piecewise = (sp_size <= 1) || (target_tokens % sp_size == 0);
  const bool piecewise = allow_piecewise && !has_padding &&
                         condition_tokens == 0 && sp_padding == 0;
  if (piecewise) {
    return true;
  }
  const int64_t prefix_tokens = prompt_tokens + 3 * (condition_tokens / 4);
  const int64_t padded_total = prefix_tokens + target_tokens + sp_padding;
  if (padded_total > 0 && padded_total > max_mask_bytes / padded_total) {
    status =
        Status(StatusCode::RESOURCE_EXHAUSTED,
               "Explicit attention mask for " + std::to_string(padded_total) +
                   " tokens exceeds limit (" + std::to_string(max_mask_bytes) +
                   " bytes); reduce output resolution or condition images",
               FailureReason::INVALID_PARAMETER);
    return false;
  }
  return true;
}

bool add_input_payload_bytes(uint64_t& total_bytes,
                             uint64_t tensor_bytes,
                             uint64_t max_input_payload_bytes,
                             const char* label,
                             Status& status) {
  if (max_input_payload_bytes == 0 || tensor_bytes > max_input_payload_bytes ||
      total_bytes > max_input_payload_bytes - tensor_bytes) {
    const uint64_t projected =
        (tensor_bytes > std::numeric_limits<uint64_t>::max() - total_bytes)
            ? std::numeric_limits<uint64_t>::max()
            : (total_bytes + tensor_bytes);
    status =
        Status(StatusCode::RESOURCE_EXHAUSTED,
               std::string("QwenImage21 ") + label + " requires at least " +
                   std::to_string(projected) +
                   " input payload bytes, exceeding worker transport limit (" +
                   std::to_string(max_input_payload_bytes) +
                   " bytes); reduce input size or increase "
                   "max_body_size/input_shm_size",
               FailureReason::INVALID_PARAMETER);
    return false;
  }
  total_bytes += tensor_bytes;
  return true;
}

bool is_supported_external_float_dtype(const torch::Tensor& tensor) {
  const torch::ScalarType dtype = tensor.scalar_type();
  return dtype == torch::kFloat32 || dtype == torch::kBFloat16 ||
         dtype == torch::kFloat16;
}

bool add_tensor_parameters_bytes(uint64_t& total_bytes,
                                 const TensorParameters& parameters,
                                 uint64_t max_input_payload_bytes,
                                 const char* label,
                                 Status& status) {
  for (const auto& [key, value] : parameters) {
    const uint64_t key_bytes = static_cast<uint64_t>(key.size());
    uint64_t value_bytes = sizeof(uint64_t);
    if (std::holds_alternative<bool>(value)) {
      value_bytes = sizeof(bool);
    } else if (const auto* str = std::get_if<std::string>(&value)) {
      value_bytes = static_cast<uint64_t>(str->size());
    } else if (const auto* vec = std::get_if<std::vector<int64_t>>(&value)) {
      value_bytes =
          (vec->size() > std::numeric_limits<uint64_t>::max() / sizeof(int64_t))
              ? std::numeric_limits<uint64_t>::max()
              : static_cast<uint64_t>(vec->size()) * sizeof(int64_t);
    }
    if (!add_input_payload_bytes(
            total_bytes, key_bytes, max_input_payload_bytes, label, status) ||
        !add_input_payload_bytes(
            total_bytes, value_bytes, max_input_payload_bytes, label, status)) {
      return false;
    }
  }
  return true;
}

bool validate_input_payload_budget(const DiTInputParams& input,
                                   uint64_t max_input_payload_bytes,
                                   Status& status) {
  if (max_input_payload_bytes == 0) {
    status = Status(StatusCode::RESOURCE_EXHAUSTED,
                    "QwenImage21 worker input transport limit is 0 bytes",
                    FailureReason::INVALID_PARAMETER);
    return false;
  }
  uint64_t raw_input_bytes = 0;
  for (const std::string_view text :
       {std::string_view(input.prompt),
        std::string_view(input.prompt_2),
        std::string_view(input.negative_prompt),
        std::string_view(input.negative_prompt_2),
        std::string_view(input.audio_prompt_text)}) {
    if (!add_input_payload_bytes(raw_input_bytes,
                                 static_cast<uint64_t>(text.size()),
                                 max_input_payload_bytes,
                                 "prompt strings",
                                 status)) {
      return false;
    }
  }
  for (const MediaNamedTensor& source : input.media_sources.entries()) {
    if (!add_input_payload_bytes(raw_input_bytes,
                                 static_cast<uint64_t>(source.name.size()),
                                 max_input_payload_bytes,
                                 "condition images",
                                 status) ||
        !add_input_payload_bytes(raw_input_bytes,
                                 static_cast<uint64_t>(source.modality.size()),
                                 max_input_payload_bytes,
                                 "condition images",
                                 status) ||
        !add_tensor_parameters_bytes(raw_input_bytes,
                                     source.parameters,
                                     max_input_payload_bytes,
                                     "condition images",
                                     status)) {
      return false;
    }
    if (source.tensor.defined() &&
        !add_input_payload_bytes(raw_input_bytes,
                                 static_cast<uint64_t>(source.tensor.nbytes()),
                                 max_input_payload_bytes,
                                 "condition images",
                                 status)) {
      return false;
    }
  }
  for (const NamedTensor& source : input.tensor_sources.entries()) {
    if (!add_input_payload_bytes(raw_input_bytes,
                                 static_cast<uint64_t>(source.name.size()),
                                 max_input_payload_bytes,
                                 "input tensors",
                                 status) ||
        !add_tensor_parameters_bytes(raw_input_bytes,
                                     source.parameters,
                                     max_input_payload_bytes,
                                     "input tensors",
                                     status)) {
      return false;
    }
    if (source.tensor.defined() &&
        !add_input_payload_bytes(raw_input_bytes,
                                 static_cast<uint64_t>(source.tensor.nbytes()),
                                 max_input_payload_bytes,
                                 "input tensors",
                                 status)) {
      return false;
    }
  }
  return true;
}

bool inspect_external_prompt_embed_metadata(
    const NamedTensor& source,
    const std::vector<std::pair<int64_t, int64_t>>& cond_sizes,
    int64_t& prompt_tokens,
    bool& has_padding,
    Status& status) {
  const torch::Tensor& tensor = source.tensor;
  if (!tensor.defined() || !is_supported_external_float_dtype(tensor)) {
    status = Status(
        StatusCode::INVALID_ARGUMENT,
        source.name + " must use float32, bfloat16, or float16 embeddings");
    return false;
  }
  if (tensor.dim() != 2 || tensor.size(0) <= 0 ||
      tensor.size(1) != kQwenImage21ContextInDim) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    source.name + " must be unbatched [L, 4096] with L > 0");
    return false;
  }
  prompt_tokens = tensor.size(0);

  auto read_binary_mask = [&](const char* param_name,
                              std::vector<int64_t>& out,
                              bool required) -> bool {
    const auto it = source.parameters.find(param_name);
    if (it == source.parameters.end()) {
      if (required) {
        status = Status(StatusCode::INVALID_ARGUMENT,
                        source.name + " is missing required " + param_name);
        return false;
      }
      return true;
    }
    const auto* values = std::get_if<std::vector<int64_t>>(&it->second);
    if (values == nullptr ||
        static_cast<int64_t>(values->size()) != prompt_tokens) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      source.name + " parameter " + param_name +
                          " must have length " + std::to_string(prompt_tokens));
      return false;
    }
    for (const int64_t value : *values) {
      if (value != 0 && value != 1) {
        status = Status(
            StatusCode::INVALID_ARGUMENT,
            source.name + " parameter " + param_name + " must contain 0/1");
        return false;
      }
    }
    out = *values;
    return true;
  };

  std::vector<int64_t> valid(static_cast<size_t>(prompt_tokens), 1);
  std::vector<int64_t> image(static_cast<size_t>(prompt_tokens), 0);
  if (!read_binary_mask("prompt_embeds_mask", valid, /*required=*/false) ||
      !read_binary_mask("image_pad_mask", image, !cond_sizes.empty())) {
    return false;
  }

  std::vector<int64_t> expected_sizes;
  expected_sizes.reserve(cond_sizes.size() * 2);
  std::vector<int64_t> slot_counts;
  slot_counts.reserve(cond_sizes.size());
  for (const auto& [cond_w, cond_h] : cond_sizes) {
    expected_sizes.emplace_back(cond_w);
    expected_sizes.emplace_back(cond_h);
    slot_counts.emplace_back((cond_w / 32) * (cond_h / 32));
  }

  const auto sizes_it = source.parameters.find("input_image_sizes");
  if (sizes_it != source.parameters.end()) {
    const auto* declared = std::get_if<std::vector<int64_t>>(&sizes_it->second);
    if (declared == nullptr || *declared != expected_sizes) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      source.name +
                          " input_image_sizes must match resized condition "
                          "images in [w, h] order");
      return false;
    }
  } else if (!cond_sizes.empty()) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    source.name +
                        " requires input_image_sizes for externally encoded "
                        "condition images");
    return false;
  }

  if (valid.front() != 1) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    source.name + " must be nonempty and right-padded");
    return false;
  }

  bool padding = false;
  size_t block = 0;
  int64_t consumed = 0;
  int64_t position = 0;
  for (int64_t i = 0; i < prompt_tokens; ++i) {
    const size_t idx = static_cast<size_t>(i);
    if ((padding && valid[idx] != 0) || (image[idx] != 0 && valid[idx] == 0)) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      source.name +
                          " contains left/interior padding or a padded image "
                          "slot");
      return false;
    }
    padding = padding || (valid[idx] == 0);
    if (image[idx] != 0) {
      if (block >= slot_counts.size()) {
        status = Status(StatusCode::INVALID_ARGUMENT,
                        source.name + " has too many image slots");
        return false;
      }
      ++consumed;
      if (consumed == slot_counts[block]) {
        position +=
            std::max(cond_sizes[block].first, cond_sizes[block].second) /
            kQwenImage21SpatialScale;
        consumed = 0;
        ++block;
      }
    } else {
      if (consumed != 0) {
        status =
            Status(StatusCode::INVALID_ARGUMENT,
                   source.name + " splits an image block with a text token");
        return false;
      }
      ++position;
    }
  }
  if (block != slot_counts.size() || consumed != 0) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    source.name +
                        " image slots do not match the condition-image latent "
                        "grid");
    return false;
  }
  if (position >= 8192) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    source.name + " exceeds the reference RoPE position range");
    return false;
  }
  has_padding = padding;
  return true;
}

bool validate_finite_prompt_embed(const NamedTensor& source, Status& status) {
  if (!torch::isfinite(source.tensor).all().item<bool>()) {
    status =
        Status(StatusCode::INVALID_ARGUMENT,
               source.name + " must contain finite floating point embeddings");
    return false;
  }
  return true;
}

bool validate_external_prompt_branch(
    const DiTInputParams& input,
    const char* name,
    const std::vector<std::pair<int64_t, int64_t>>& cond_sizes,
    int64_t condition_tokens,
    int64_t target_tokens,
    int32_t sp_size,
    int64_t max_mask_bytes,
    std::optional<NamedTensorConstRef>& out_source,
    Status& status) {
  out_source = input.tensor_sources.get_named_tensor(name);
  if (!out_source.has_value()) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    std::string("Missing QwenImage21 ") + name);
    return false;
  }
  int64_t prompt_tokens = 0;
  bool has_padding = false;
  if (!inspect_external_prompt_embed_metadata(
          out_source->get(), cond_sizes, prompt_tokens, has_padding, status)) {
    return false;
  }
  return validate_qwen_image_21_dense_mask_budget(prompt_tokens,
                                                  condition_tokens,
                                                  target_tokens,
                                                  has_padding,
                                                  sp_size,
                                                  max_mask_bytes,
                                                  status);
}

}  // namespace

bool verify_qwen_image_21_params(const DiTInputParams& input,
                                 const DiTGenerationParams& gen,
                                 const DiTModelValidationOptions& options,
                                 Status& status) {
  if (options.request_kind != DiTRequestKind::kImage) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "QwenImage21 only supports image generation/editing "
                    "requests");
    return false;
  }
  if (!is_valid_qwen_image_21_size(gen.width, gen.height)) {
    status = Status(
        StatusCode::INVALID_ARGUMENT,
        "QwenImage21 output width/height must be multiples of 32 in [32, "
        "32768], got (" +
            std::to_string(gen.width) + ", " + std::to_string(gen.height) +
            ")");
    return false;
  }
  if (gen.num_inference_steps < kQwenImage21MinInferenceSteps ||
      gen.num_inference_steps > kQwenImage21MaxInferenceSteps) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "QwenImage21 num_inference_steps must be in [" +
                        std::to_string(kQwenImage21MinInferenceSteps) + ", " +
                        std::to_string(kQwenImage21MaxInferenceSteps) +
                        "], got " + std::to_string(gen.num_inference_steps));
    return false;
  }
  if (gen.num_images_per_prompt != 1 || gen.seed < 0 ||
      !has_finite_generation_floats(gen) || gen.true_cfg_scale < 1.0f) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "QwenImage21 requires num_images_per_prompt=1, seed>=0, "
                    "true_cfg_scale>=1, and finite floating-point parameters");
    return false;
  }
  const uint64_t output_bytes = static_cast<uint64_t>(gen.width) *
                                static_cast<uint64_t>(gen.height) *
                                kQwenImage21OutputChannels * sizeof(float);
  if (output_bytes > options.max_output_payload_bytes) {
    status =
        Status(StatusCode::RESOURCE_EXHAUSTED,
               "QwenImage21 output tensor for (" + std::to_string(gen.width) +
                   ", " + std::to_string(gen.height) + ") requires " +
                   std::to_string(output_bytes) +
                   " bytes, exceeding worker transport limit (" +
                   std::to_string(options.max_output_payload_bytes) +
                   " bytes); reduce output resolution or increase "
                   "max_body_size/output_shm_size",
               FailureReason::INVALID_PARAMETER);
    return false;
  }

  const int32_t vae_size = std::max<int32_t>(1, options.vae_size);
  const int32_t sp_size = std::max<int32_t>(1, options.sp_size);
  const int64_t max_mask_bytes =
      options.use_python_v2 ? kQwenImage21MaxDenseAttentionMaskBytes : 0;
  if (!validate_qwen_image_21_vae_width(
          gen.width, vae_size, "output", status)) {
    return false;
  }

  const bool has_prompt_embed = input.tensor_sources.contains("prompt_embed");
  const bool has_neg_embed =
      input.tensor_sources.contains("negative_prompt_embed");
  const bool internal_prompt = !has_prompt_embed && !has_neg_embed;
  if (internal_prompt && !options.dit_enable_text_encoder) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "QwenImage21 requests without prompt_embed require "
                    "--dit_enable_text_encoder=true");
    return false;
  }
  if (!internal_prompt && !has_prompt_embed) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "Missing QwenImage21 prompt_embed");
    return false;
  }

  if (input.media_sources.size() >
      static_cast<size_t>(kQwenImage21MaxConditionImages)) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "QwenImage21 supports at most 4 condition images, got " +
                        std::to_string(input.media_sources.size()));
    return false;
  }

  if (!validate_input_payload_budget(
          input, options.max_input_payload_bytes, status)) {
    return false;
  }

  std::vector<std::pair<int64_t, int64_t>> cond_sizes;
  cond_sizes.reserve(input.media_sources.size());
  int64_t condition_tokens = 0;
  for (const MediaNamedTensor& source : input.media_sources.entries()) {
    if (source.modality != "image") {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "Unsupported condition modality: " + source.modality);
      return false;
    }
    const torch::Tensor& img = source.tensor;
    if (!img.defined() || img.dim() != 3 ||
        (img.size(0) != 3 && img.size(0) != 4) ||
        img.scalar_type() != torch::kUInt8 || img.size(1) <= 0 ||
        img.size(2) <= 0) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "Invalid condition image tensor for QwenImage21");
      return false;
    }
    if (options.dit_vae_image_size <= 0) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "dit_vae_image_size must be positive");
      return false;
    }
    const auto [cond_w, cond_h] = calculate_qwen_image_21_dimensions(
        options.dit_vae_image_size, img.size(2), img.size(1));
    if (!is_valid_qwen_image_21_size(cond_w, cond_h)) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "Resized condition image (" + std::to_string(cond_w) +
                          ", " + std::to_string(cond_h) +
                          ") must be 32-aligned in [32, 32768]");
      return false;
    }
    if (!validate_qwen_image_21_vae_width(
            cond_w, vae_size, "condition image", status)) {
      return false;
    }
    if (internal_prompt &&
        std::max(cond_w, cond_h) >
            kQwenImage21MaxAspectRatio * std::min(cond_w, cond_h)) {
      status =
          Status(StatusCode::INVALID_ARGUMENT,
                 "QwenImage21 condition images require aspect ratio <= 200");
      return false;
    }
    cond_sizes.emplace_back(cond_w, cond_h);
    condition_tokens += (cond_h / kQwenImage21SpatialScale) *
                        (cond_w / kQwenImage21SpatialScale);
  }

  const int64_t target_tokens =
      (static_cast<int64_t>(gen.height) / kQwenImage21SpatialScale) *
      (static_cast<int64_t>(gen.width) / kQwenImage21SpatialScale);
  const std::optional<torch::Tensor> latent =
      input.tensor_sources.get("latent");
  if (latent.has_value()) {
    const bool valid_shape =
        latent->defined() && is_supported_external_float_dtype(*latent) &&
        latent->dim() == 2 && latent->size(0) == target_tokens &&
        latent->size(1) == kQwenImage21LatentChannels;
    if (!valid_shape) {
      status =
          Status(StatusCode::INVALID_ARGUMENT,
                 "Initial latents must be finite floating point with unbatched "
                 "shape [" +
                     std::to_string(target_tokens) + ", 64]");
      return false;
    }
  }

  // Run all O(1) / metadata / budget checks before O(N) torch::isfinite scans.
  std::optional<NamedTensorConstRef> pos_src;
  std::optional<NamedTensorConstRef> neg_src;
  if (internal_prompt) {
    if (input.prompt.size() > kQwenImage21MaxPromptBytes ||
        (gen.true_cfg_scale > 1.0f &&
         input.negative_prompt.size() > kQwenImage21MaxPromptBytes)) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "QwenImage21 prompt exceeds maximum byte length (" +
                          std::to_string(kQwenImage21MaxPromptBytes) + ")");
      return false;
    }
    if (contains_reserved_prompt_token(input.prompt) ||
        (gen.true_cfg_scale > 1.0f &&
         contains_reserved_prompt_token(input.negative_prompt))) {
      status = Status(
          StatusCode::INVALID_ARGUMENT,
          "QwenImage21 prompt contains a reserved multimodal/chat token");
      return false;
    }
    if (!validate_qwen_image_21_dense_mask_budget(/*prompt_tokens=*/1,
                                                  condition_tokens,
                                                  target_tokens,
                                                  /*has_padding=*/false,
                                                  sp_size,
                                                  max_mask_bytes,
                                                  status)) {
      return false;
    }
  } else {
    if (!validate_external_prompt_branch(input,
                                         "prompt_embed",
                                         cond_sizes,
                                         condition_tokens,
                                         target_tokens,
                                         sp_size,
                                         max_mask_bytes,
                                         pos_src,
                                         status)) {
      return false;
    }
    const auto cache_flag_it =
        pos_src->get().parameters.find("enable_prefix_kv_cache");
    if (cache_flag_it != pos_src->get().parameters.end() &&
        !std::holds_alternative<bool>(cache_flag_it->second)) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "enable_prefix_kv_cache parameter must be a bool");
      return false;
    }
    if (gen.true_cfg_scale > 1.0f && has_neg_embed &&
        !validate_external_prompt_branch(input,
                                         "negative_prompt_embed",
                                         cond_sizes,
                                         condition_tokens,
                                         target_tokens,
                                         sp_size,
                                         max_mask_bytes,
                                         neg_src,
                                         status)) {
      return false;
    }
  }

  if (latent.has_value() && !torch::isfinite(*latent).all().item<bool>()) {
    status =
        Status(StatusCode::INVALID_ARGUMENT,
               "Initial latents must be finite floating point with unbatched "
               "shape [" +
                   std::to_string(target_tokens) + ", 64]");
    return false;
  }
  if (pos_src.has_value() &&
      !validate_finite_prompt_embed(pos_src->get(), status)) {
    return false;
  }
  if (neg_src.has_value() &&
      !validate_finite_prompt_embed(neg_src->get(), status)) {
    return false;
  }
  return true;
}

}  // namespace xllm
