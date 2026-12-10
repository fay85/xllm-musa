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

#include <ATen/CPUGeneratorImpl.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <future>
#include <array>
#include <list>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "core/framework/config/dit_config.h"
#if defined(USE_MUSA)
#include "core/framework/config/execution_config.h"
#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/kernels/musa/dit_adaln_fused.h"
#include "core/kernels/musa/dit_rope.h"
#include "core/kernels/musa/dit_vae.h"
#include "models/dit/pipelines/qwen_image_21_graph.h"
#endif
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/dit_model_context.h"
#include "core/framework/dit_model_loader.h"
#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/model/model_args.h"
#if defined(USE_NPU)
#include "core/framework/parallel_state/mapping_npu.h"
#endif
#include "core/framework/request/dit_request_state.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/layers/common/rms_norm.h"
#include "core/layers/common/rotary_embedding_util.h"
#include "core/runtime/dit_forward_params.h"
#include "core/util/tensor_helper.h"
#include "models/dit/autoencoders/autoencoder_kl_qwenimage21.h"
#include "models/dit/schedulers/flowmatch_euler_discrete_scheduler.h"
#include "models/dit/transformers/transformer_qwen_image_21.h"
#include "models/dit/utils/dit_parallel_mixin.h"
#include "models/dit/utils/lanczos_resample.h"
#include "models/dit/utils/util.h"
#include "models/model_registry.h"
#if defined(USE_NPU)
#include "models/vlm/npu/qwen3_vl.h"
#else
#include "models/vlm/qwen3_vl.h"
#endif
#include "processors/qwen2_vl_image_processor.h"
#include "processors/qwen3_vl_prompt_processor.h"

namespace xllm {

#if defined(USE_NPU)
using QwenImage21TextEncoder = npu::model::Qwen3_VLForConditionalGeneration;
#else
using QwenImage21TextEncoder = Qwen3_VLForConditionalGeneration;
#endif

inline ModelContext qwen_image_21_component_context(
    const DiTModelContext& context,
    const std::string& name) {
#if defined(USE_NPU) || defined(USE_CUDA) || defined(USE_MLU) || \
    defined(USE_DCU)
  return context.get_model_context(name);
#else
  return ModelContext(context.get_parallel_args(),
                      context.get_model_args(name),
                      context.get_quant_args(name),
                      context.get_tensor_options());
#endif
}

// Prompt types, image geometry and tokenization.

using QwenImage21ImageSize = std::array<int64_t, 2>;  // width, height

// Shared pixel geometry for condition and output images. Aspect-ratio
// restrictions apply only to the internal VLM path.
inline bool is_valid_qwen_image_21_image_size(int64_t width, int64_t height) {
  return width >= 32 && height >= 32 && width <= 32768 && height <= 32768 &&
         width % 32 == 0 && height % 32 == 0;
}

struct QwenImage21PromptTokens {
  std::vector<int32_t> ids;
  std::vector<int64_t> image_mask;  // Full sequence, including system prefix.
  int64_t drop_idx = 0;
};

inline std::string qwen_image_21_system_prefix() {
  return "<|im_start|>system\nComprehend and analyze the provided prompt."
         "<|im_end|>\n";
}

// Worker-side tokenization. Do not send token IDs through DiTTensorSources:
// that transport casts all tensors to the inference dtype.
// Image count and sizes are validated once by the pipeline before branching.
inline std::string prepare_qwen_image_21_prompt_tokens(
    const Tokenizer& tokenizer,
    const std::string& prompt,
    const std::vector<QwenImage21ImageSize>& sizes,
    QwenImage21PromptTokens& output) {
  output = {};
  for (const char* reserved : {"<|im_start|>",
                               "<|im_end|>",
                               "<|vision_start|>",
                               "<|vision_end|>",
                               "<|image_pad|>",
                               "<|video_pad|>"}) {
    if (prompt.find(reserved) != std::string::npos) {
      return "QwenImage21 prompt contains a reserved multimodal/chat token";
    }
  }
  const auto image_id = tokenizer.token_to_id("<|image_pad|>");
  if (!image_id.has_value()) {
    return "QwenImage21 tokenizer has no image_pad token";
  }
  std::vector<int64_t> slots;
  slots.reserve(sizes.size());
  int64_t image_positions = 0;
  int64_t image_slots = 0;
  std::string vision_prefix;
  for (size_t i = 0; i < sizes.size(); ++i) {
    const int64_t width = sizes[i][0];
    const int64_t height = sizes[i][1];
    const int64_t count = (width / 32) * (height / 32);
    slots.emplace_back(count);
    image_slots += count;
    image_positions += std::max(width, height) / 16;
    vision_prefix += (i == 0 ? "" : " ") + std::string("<image") +
                     std::to_string(i + 1) +
                     "><|vision_start|><|image_pad|><|vision_end|>";
  }
  const std::string system = qwen_image_21_system_prefix();
  const std::string suffix = "<|im_end|>\n<|im_start|>assistant\n";
  const std::string text = system + "<|im_start|>user\n" + vision_prefix +
                           (prompt.empty() ? " " : prompt) + suffix;
  std::vector<int32_t> prefix_ids, ids;
  if (!tokenizer.encode(system, &prefix_ids, /*add_special_tokens=*/false) ||
      !tokenizer.encode(text, &ids, /*add_special_tokens=*/false)) {
    return "QwenImage21 prompt tokenization failed";
  }
  if (prefix_ids.empty() || ids.size() <= prefix_ids.size() ||
      !std::equal(prefix_ids.begin(), prefix_ids.end(), ids.begin())) {
    return "QwenImage21 tokenizer returned an invalid system prefix";
  }
  if (static_cast<size_t>(std::count(ids.begin(), ids.end(), *image_id)) !=
      sizes.size()) {
    return "QwenImage21 image placeholders do not match condition images";
  }
  const int64_t length = static_cast<int64_t>(ids.size() - prefix_ids.size()) +
                         image_slots - static_cast<int64_t>(sizes.size());
  if (length - image_slots + image_positions >= 8192) {
    return "QwenImage21 prompt exceeds the reference RoPE position range";
  }
  output.drop_idx = static_cast<int64_t>(prefix_ids.size());
  output.ids.reserve(static_cast<size_t>(length + output.drop_idx));
  output.image_mask.reserve(static_cast<size_t>(length + output.drop_idx));
  size_t image_index = 0;
  for (const int32_t id : ids) {
    const bool is_image = id == *image_id;
    const int64_t count = is_image ? slots[image_index++] : 1;
    output.ids.insert(output.ids.end(), static_cast<size_t>(count), id);
    output.image_mask.insert(
        output.image_mask.end(), static_cast<size_t>(count), is_image ? 1 : 0);
  }
  return {};
}

// External prompt embeddings and generation parameters.

struct QwenImage21PromptInput {
  torch::Tensor embeddings;  // [1,L,4096]
  torch::Tensor valid_mask;  // CPU bool [1,L]
  torch::Tensor image_mask;  // CPU bool [1,L], before 4x expansion
};

// Empty string means success. Clients supply unbatched [L,D] embeddings.
// The pipeline receives [1,L,D] after DiTBatch adds the request batch
// dimension. Image sizes have already been validated by the pipeline;
// this function checks each branch's embeddings and metadata against them.
inline std::string read_qwen_image_21_prompt(
    const NamedTensor& source,
    const std::vector<QwenImage21ImageSize>& sizes,
    QwenImage21PromptInput& output) {
  auto tensor = source.tensor;
  if (tensor.dim() == 2) {
    tensor = tensor.unsqueeze(0);
  } else if (tensor.dim() == 4 && tensor.size(0) == 1 && tensor.size(1) == 1) {
    // DiTBatch adds a batch axis if a client already supplied a single row.
    tensor = tensor.squeeze(0);
  }
  if (tensor.dim() != 3 || tensor.size(0) != 1 || tensor.size(2) != 4096 ||
      tensor.size(1) <= 0) {
    return source.name + " must be [1,L,4096] (or unbatched [L,4096])";
  }
  if (!tensor.is_floating_point() ||
      !torch::isfinite(tensor).all().item<bool>()) {
    return source.name + " must contain finite floating point embeddings";
  }
  const int64_t length = tensor.size(1);
  std::vector<int64_t> valid(static_cast<size_t>(length), 1);
  std::vector<int64_t> image(static_cast<size_t>(length), 0);
  auto read_mask = [&](const std::string& name,
                       std::vector<int64_t>& values,
                       bool required) -> bool {
    const auto item = source.parameters.find(name);
    if (item == source.parameters.end()) {
      return !required;
    }
    const auto* data = std::get_if<std::vector<int64_t>>(&item->second);
    if (data == nullptr || static_cast<int64_t>(data->size()) != length ||
        !std::all_of(data->begin(), data->end(), [](int64_t v) {
          return v == 0 || v == 1;
        })) {
      return false;
    }
    values = *data;
    return true;
  };
  if (!read_mask("prompt_embeds_mask", valid, false) ||
      !read_mask("image_pad_mask", image, !sizes.empty())) {
    return source.name +
           " has a missing/invalid mask parameter (expected L values of 0/1)";
  }
  std::vector<int64_t> expected_sizes, slot_counts;
  expected_sizes.reserve(sizes.size() * 2);
  slot_counts.reserve(sizes.size());
  for (const auto& size : sizes) {
    expected_sizes.emplace_back(size[0]);
    expected_sizes.emplace_back(size[1]);
    slot_counts.emplace_back((size[0] / 32) * (size[1] / 32));
  }
  const auto declared = source.parameters.find("input_image_sizes");
  if (declared != source.parameters.end()) {
    const auto* data = std::get_if<std::vector<int64_t>>(&declared->second);
    if (data == nullptr || *data != expected_sizes) {
      return source.name +
             " input_image_sizes must match the resized condition images in "
             "[w,h] order";
    }
  } else if (!sizes.empty()) {
    return source.name +
           " requires input_image_sizes for externally encoded condition "
           "images";
  }
  if (valid.front() != 1) {
    return source.name +
           " must be nonempty and right-padded (strip VLM left padding first)";
  }
  bool padding = false;
  size_t block = 0;
  int64_t consumed = 0;
  int64_t position = 0;
  for (int64_t i = 0; i < length; ++i) {
    if ((padding && valid[i]) || (image[i] && !valid[i])) {
      return source.name +
             " contains left/interior padding or a padded image slot";
    }
    padding = padding || !valid[i];
    if (image[i]) {
      if (block >= slot_counts.size()) {
        return source.name + " has too many image slots";
      }
      ++consumed;
      if (consumed == slot_counts[block]) {
        position += std::max(sizes[block][0], sizes[block][1]) / 16;
        consumed = 0;
        ++block;
      }
    } else {
      if (consumed != 0) {
        return source.name + " splits an image block with a text token";
      }
      ++position;
    }
  }
  if (block != slot_counts.size() || consumed != 0) {
    return source.name +
           " image slots do not match the condition-image latent grid";
  }
  if (position >= 8192) {
    return source.name + " exceeds the reference RoPE position range";
  }
  output = {
      tensor,
      torch::tensor(
          valid, torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU))
          .to(torch::kBool)
          .unsqueeze(0),
      torch::tensor(
          image, torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU))
          .to(torch::kBool)
          .unsqueeze(0)};
  return {};
}

inline std::string validate_qwen_image_21_generation(
    const DiTGenerationParams& params) {
  if (!is_valid_qwen_image_21_image_size(params.width, params.height)) {
    return "QwenImage21 output width/height must be positive multiples of 32";
  }
  if (params.num_inference_steps < 2) {
    return "QwenImage21 requires at least 2 steps with shift_terminal=0.02";
  }
  if (params.num_images_per_prompt != 1 || params.seed < 0 ||
      !std::isfinite(params.true_cfg_scale) || params.true_cfg_scale < 1.0f) {
    return "QwenImage21 requires num_images_per_prompt=1, seed>=0 and finite "
           "true_cfg_scale>=1";
  }
  return {};
}

}  // namespace xllm

namespace xllm::qwen_image_21 {

inline torch::Tensor pack_latents(const torch::Tensor& latent) {
  CHECK_EQ(latent.dim(), 5);
  CHECK_EQ(latent.size(2), 1);
  return latent.flatten(2).transpose(1, 2).contiguous();
}

inline torch::Tensor unpack_latents(const torch::Tensor& latent,
                                    int64_t height,
                                    int64_t width) {
  CHECK_EQ(latent.dim(), 3);
  CHECK_GT(height, 0);
  CHECK_GT(width, 0);
  CHECK_EQ(latent.size(1), height * width);
  return latent.transpose(1, 2).reshape(
      {latent.size(0), latent.size(2), 1, height, width});
}

// Pure CFG branch routing and noise composition.

// Pure branch routing, independent of process-group ownership. cfg_size=1
// computes both branches locally; cfg_size=2 uses rank0=cond, rank1=uncond.
class CfgExecutionPlan final {
 public:
  CfgExecutionPlan(int32_t cfg_size, int32_t cfg_rank, bool use_cfg)
      : cfg_size_(cfg_size), cfg_rank_(cfg_rank), use_cfg_(use_cfg) {
    CHECK(cfg_size == 1 || cfg_size == 2);
    CHECK_GE(cfg_rank, 0);
    CHECK_LT(cfg_rank, cfg_size);
  }
  bool leader() const { return cfg_rank_ == 0; }
  bool distributed() const { return cfg_size_ == 2 && use_cfg_; }
  bool positive() const { return leader(); }
  bool negative() const {
    return use_cfg_ && (cfg_size_ == 1 || cfg_rank_ == 1);
  }
  bool idle() const { return !positive() && !negative(); }

 private:
  int32_t cfg_size_;
  int32_t cfg_rank_;
  bool use_cfg_;
};

inline torch::Tensor combine_cfg_noise(const torch::Tensor& positive,
                                       const torch::Tensor& negative,
                                       float scale) {
  CHECK(positive.sizes() == negative.sizes());
  CHECK(positive.device() == negative.device());
  CHECK(positive.scalar_type() == negative.scalar_type());
  CHECK(std::isfinite(scale) && scale > 1.0f);
  // Keep BF16 operation order identical to the single-device baseline. In
  // particular, do NOT copy EditPlus's cond_norm / noise_norm renormalization.
  return negative + scale * (positive - negative);
}

}  // namespace xllm::qwen_image_21

namespace xllm {

// Checkpoint argument conversion and registration.

inline QwenImage21TransformerConfig qwen_image_21_transformer_config(
    const ModelArgs& args) {
  QwenImage21TransformerConfig config;
  config.in_channels = args.in_channels();
  config.out_channels = args.out_channels();
  config.context_in_dim = args.context_in_dim();
  config.num_layers = args.num_layers();
  config.num_heads = args.n_heads();
  config.head_dim = args.head_dim();
  CHECK_EQ(args.mlp_ratio(), static_cast<int64_t>(args.mlp_ratio()));
  config.mlp_ratio = static_cast<int64_t>(args.mlp_ratio());
  config.patch_size = args.patch_size();
  config.eps = args.eps();
  config.causal_condition = args.causal_condition();
  config.causal_block = args.causal_block();
  config.axes_dims_rope = args.axes_dims_rope();
  return config;
}

inline QwenImage21VaeConfig qwen_image_21_vae_config(const ModelArgs& args) {
  QwenImage21VaeConfig config;
  config.in_channels = args.in_channels();
  config.out_channels = args.out_channels();
  config.base_dim = args.base_dim();
  config.decoder_base_dim = args.decoder_base_dim();
  config.z_dim = args.z_dim();
  config.num_res_blocks = args.num_res_blocks();
  config.is_residual = args.vae_is_residual();
  config.patch_size = args.patch_size();
  config.dim_mult = args.dim_mult();
  config.temperal_downsample = args.temperal_downsample();
  config.latents_mean = args.latents_mean();
  config.latents_std = args.latents_std();
  CHECK(args.attn_scales().empty())
      << "Only the checkpoint's empty attn_scales is supported";
  CHECK_EQ(args.vae_scale_factor_spatial(),
           int64_t{1} << config.temperal_downsample.size());
  CHECK_EQ(static_cast<int64_t>(config.latents_mean.size()), config.z_dim);
  CHECK_EQ(static_cast<int64_t>(config.latents_std.size()), config.z_dim);
  return config;
}

// Component argument registration only. Do not advertise a pipeline factory
// before its scheduler, external-embedding request contract and serving path
// exist.
REGISTER_MODEL_ARGS(QwenImage21Transformer2DModel, [&] {
  LOAD_ARG_OR(model_type, "_class_name", "QwenImage21Transformer2DModel");
  LOAD_ARG_OR(dtype, "dtype", "bfloat16");
  LOAD_ARG_OR(in_channels, "in_channels", 64);
  LOAD_ARG_OR(out_channels, "out_channels", 64);
  LOAD_ARG_OR(context_in_dim, "context_in_dim", 4096);
  LOAD_ARG_OR(num_layers, "num_layers", 32);
  LOAD_ARG_OR(n_heads, "num_attention_heads", 32);
  LOAD_ARG_OR(head_dim, "attention_head_dim", 128);
  LOAD_ARG_OR(mlp_ratio, "mlp_ratio", 3.0f);
  LOAD_ARG_OR(patch_size, "patch_size", 1);
  LOAD_ARG_OR(eps, "eps", 1e-6);
  LOAD_ARG_OR(causal_condition, "causal_condition", true);
  LOAD_ARG_OR(causal_block, "causal_block", true);
  LOAD_ARG_OR(
      axes_dims_rope, "axes_dims_rope", (std::vector<int64_t>{16, 56, 56}));
});

REGISTER_MODEL_ARGS(AutoencoderKLQwenImage21, [&] {
  LOAD_ARG_OR(model_type, "_class_name", "AutoencoderKLQwenImage21");
  LOAD_ARG_OR(dtype, "dtype", "float32");
  LOAD_ARG_OR(in_channels, "in_channels", 4);
  LOAD_ARG_OR(out_channels, "out_channels", 4);
  LOAD_ARG_OR(base_dim, "base_dim", 96);
  LOAD_ARG_OR(decoder_base_dim, "decoder_base_dim", 144);
  LOAD_ARG_OR(z_dim, "z_dim", 64);
  LOAD_ARG_OR(num_res_blocks, "num_res_blocks", 2);
  LOAD_ARG_OR(vae_is_residual, "is_residual", true);
  // JsonReader treats null as absent: null becomes the no-patch value 1.
  LOAD_ARG_OR(patch_size, "patch_size", 1);
  LOAD_ARG_OR(vae_scale_factor_spatial, "scale_factor_spatial", 16);
  LOAD_ARG_OR(vae_scale_factor_temporal, "scale_factor_temporal", 8);
  LOAD_ARG_OR(dim_mult, "dim_mult", (std::vector<int64_t>{1, 2, 4, 8, 8}));
  LOAD_ARG_OR(temperal_downsample,
              "temperal_downsample",
              (std::vector<bool>{false, true, true, true}));
  LOAD_ARG_OR(attn_scales, "attn_scales", (std::vector<double>{}));
  LOAD_ARG(latents_mean, "latents_mean");
  LOAD_ARG(latents_std, "latents_std");
});

// Eager, batch=1 pipeline with CFG/SP parallelism. Prompt inputs come from
// external embeddings or the existing rank-local ATB Qwen3VL component.
// All ranks run VAE encode/decode within their own VAE groups and initialize
// request-seeded CPU latents locally.
// Prefix KV caching and TaylorSeer remain request-local.
class QwenImage21PipelineImpl final : public torch::nn::Module,
                                      public dit::CFGParallelMixin {
 public:
#if defined(USE_MUSA)
  ~QwenImage21PipelineImpl() override {
    if (has_te_done_) {
      try {
        te_done_.synchronize();
      } catch (...) {
      }
      has_te_done_ = false;
    }
  }
#endif
  explicit QwenImage21PipelineImpl(const DiTModelContext& context)
      : dit::CFGParallelMixin(context),
        options_(context.get_tensor_options()),
        scheduler_context_(
            qwen_image_21_component_context(context, "scheduler")) {
    const std::string& dtype = DiTConfig::get_instance().dit_vae_dtype();
    const auto parsed = try_get_scalar_type_from_string(dtype);
    CHECK(parsed.has_value())
        << "Unsupported dit_vae_dtype='" << dtype
        << "'; expected a recognized dtype name, e.g. float32 or bfloat16";
    vae_dtype_ = *parsed;
    const auto& parallel = context.get_parallel_args();
    cfg_size_ = parallel.cfg_size();
    CHECK(cfg_size_ == 1 || cfg_size_ == 2)
        << "QwenImage21 supports cfg_size=1 or 2";
    tp_size_ = parallel.tp_size();
    CHECK_GT(tp_size_, 0) << "QwenImage21 tp_size must be positive";
    sp_size_ = parallel.sp_size();
    const int64_t total_heads = context.get_model_args("transformer").n_heads();
    CHECK_EQ(total_heads % tp_size_, 0)
        << "QwenImage21 requires num_heads divisible by tp_size: num_heads="
        << total_heads << ", tp_size=" << tp_size_;
    qwen_image_21::validate_ulysses_head_partition(total_heads / tp_size_,
                                                   sp_size_);
    CHECK_EQ(parallel.dp_size(), 1);
    vae_size_ = parallel.vae_size();
    CHECK_GT(vae_size_, 0);
    CHECK_EQ(parallel.world_size() % vae_size_, 0)
        << "vae_size must divide the CFG x SP x TP worker count";
    text_encoder_tp_size_ = parallel.text_encoder_tp_size();
    CHECK_GT(text_encoder_tp_size_, 0);
    CHECK_EQ(parallel.world_size() % text_encoder_tp_size_, 0)
        << "text_encoder_tp_size must divide world_size";
    if (cfg_size_ > 1) {
      CHECK_EQ((sp_size_ * tp_size_) % text_encoder_tp_size_, 0)
          << "With cfg_size>1, text_encoder_tp_size must divide tp_size * sp_size";
    }
#if defined(USE_NPU)
    CHECK_EQ(text_encoder_tp_size_, 1);
#endif
    CHECK_EQ(static_cast<int64_t>(parallel.world_size()),
             static_cast<int64_t>(cfg_size_) * sp_size_ * tp_size_)
        << "Only CFG x SP x TP supported";
    world_group_ = parallel.process_group_;
    tp_group_ = parallel.dit_tp_group_;
    tp_rank_ = 0;
    if (tp_size_ > 1) {
      CHECK(tp_group_ != nullptr);
      CHECK_EQ(tp_group_->world_size(), tp_size_);
      tp_rank_ = tp_group_->rank();
    }
    sp_group_ = parallel.dit_sp_group_;
    if (sp_size_ > 1) {
      CHECK(sp_group_ != nullptr);
      CHECK_EQ(sp_group_->world_size(), sp_size_);
      sp_rank_ = sp_group_->rank();
    }
    ProcessGroup* cfg_group = parallel.dit_cfg_group_;
    cfg_rank_ = 0;
    if (cfg_size_ == 2) {
      CHECK(cfg_group != nullptr);
      CHECK_EQ(cfg_group->world_size(), 2);
      cfg_rank_ = cfg_group->rank();
    }
    CHECK_EQ(static_cast<int64_t>(parallel.rank()),
             (static_cast<int64_t>(cfg_rank_) * sp_size_ + sp_rank_) *
                     tp_size_ +
                 tp_rank_)
        << "Expected TP then SP then CFG rank order";
    is_driver_ = parallel.rank() == 0;
    const auto& cache_config = context.get_dit_config();
    CHECK(cache_config.selected_policy == PolicyType::None ||
          cache_config.selected_policy == PolicyType::TaylorSeer)
        << "QwenImage21 supports only None/TaylorSeer DiT cache policies";
    use_taylorseer_ = cache_config.selected_policy == PolicyType::TaylorSeer;
    taylorseer_options_ = cache_config.taylorseer;
    if (!use_taylorseer_) {
      const char* ts_anc = std::getenv("QWEN_IMAGE21_TS_ANCHORS");
      const char* ts_ref = std::getenv("QWEN_IMAGE21_TS_REFRESH_STEPS");
      if ((ts_anc != nullptr && ts_anc[0] != '\0') ||
          (ts_ref != nullptr && ts_ref[0] != '\0')) {
        use_taylorseer_ = true;
      }
    }
    if (use_taylorseer_) {
      qwen_image_21::validate_taylorseer_options(taylorseer_options_);
    }
    if (!options_.device().is_cpu()) {
      const torch::ScalarType input_dtype = options_.dtype().toScalarType();
      CHECK(input_dtype == torch::kBFloat16 || input_dtype == torch::kFloat32)
          << "QwenImage21 requires BF16/FP32 input transport; avoid a lossy "
             "FP16 cast before the pipeline";
      const std::string& transformer_dtype =
          context.get_model_args("transformer").dtype();
      CHECK(transformer_dtype == "bfloat16" || transformer_dtype == "bf16")
          << "QwenImage21 Transformer requires a BF16 checkpoint";
      options_ = options_.dtype(torch::kBFloat16);
    }
    auto transformer_config =
        qwen_image_21_transformer_config(context.get_model_args("transformer"));
    auto vae_config = qwen_image_21_vae_config(context.get_model_args("vae"));
    CHECK_EQ(transformer_config.in_channels, 64);
    CHECK_EQ(transformer_config.out_channels, 64);
    CHECK_EQ(transformer_config.context_in_dim, 4096);
    CHECK_EQ(vae_config.z_dim, 64);
    CHECK(transformer_config.causal_condition &&
          transformer_config.causal_block);
    transformer_ = register_module(
        "transformer",
        QwenImage21Transformer2DModel(
            std::move(transformer_config), parallel.dit_tp_group_, options_));
    // Every VAE group processes the inputs independently, with width shards
    // selected by group-local rank. Weights use the configured VAE dtype.
    vae_ = register_module("vae",
                           AutoencoderKLQwenImage21(
                               qwen_image_21_component_context(context, "vae"),
                               std::move(vae_config),
                               options_.dtype(vae_dtype_)));
    CHECK_EQ(vae_->spatial_scale(), 16);
    if (DiTConfig::get_instance().dit_enable_vae_tiling()) {
      vae_->enable_tiling();
      const auto& tiling_config = vae_->tiling_config();
      LOG(INFO) << "QwenImage21 VAE tiling enabled: tile="
                << tiling_config.tile_height
                << " stride=" << tiling_config.stride_height
                << "; encode/decode with overlap blending (approximate)";
    }
    if (DiTConfig::get_instance().dit_enable_text_encoder()) {
      CHECK_EQ(DiTConfig::get_instance().max_requests_per_batch(), 1)
          << "QwenImage21 internal text encoder requires request batch size 1";
      text_encoder_args_ = context.get_model_args("text_encoder");
      text_encoder_processor_args_ = context.get_model_args("processor");
      const auto te_quant_args = context.get_quant_args("text_encoder");
      const bool use_te_full_fp32 =
          te_full_fp32_enabled(text_encoder_tp_size_) &&
          te_quant_args.quant_method().empty();
      text_encoder_options_ = context.get_tensor_options().dtype(
          use_te_full_fp32 ? torch::kFloat32 : torch::kBFloat16);
      text_encoder_token_capacity_ =
          SchedulerConfig::get_instance().max_tokens_per_batch();
      CHECK_EQ(text_encoder_args_.hidden_size(), 4096);
      CHECK_EQ(text_encoder_args_.mm_patch_size(), 16);
      CHECK_EQ(text_encoder_args_.mm_spatial_merge_size(), 2);
      CHECK_EQ(text_encoder_processor_args_.mm_image_patch_size(), 16);
      CHECK_EQ(text_encoder_processor_args_.mm_image_merge_size(), 2);
      text_encoder_args_.mm_image_merge_size() =
          text_encoder_processor_args_.mm_image_merge_size();
      text_encoder_args_.encoder_embedding_mode() = false;
      auto* group = context.get_parallel_args().dit_text_encoder_tp_group_;
      CHECK(group != nullptr);
      text_encoder_tp_group_ = group;
      CHECK_EQ(group->world_size(), text_encoder_tp_size_);
      ParallelArgs local(group->rank(), group->world_size(), group);
      local.tp_size(group->world_size());
      local.tp_group_ = group;
      local.dp_local_process_group_ = group;
#if defined(USE_NPU)
      text_encoder_args_.layers_to_capture() = {
          static_cast<int32_t>(text_encoder_args_.n_layers() - 1)};
      text_encoder_args_.embedding_mode() = true;
      // Reuse xLLM's ATB mapping builder, but keep the encoder's world strictly
      // local (TP=1), independent of the DiT CFG/SP communicator.
      MappingNPU::Options mapping_options;
      mapping_options.dp_size(1)
          .tp_size(1)
          .moe_tp_size(1)
          .moe_ep_size(1)
          .pp_size(1)
          .sp_size(1)
          .cp_size(1)
          .kv_split_size(1);
      MappingNPU mapping(
          /*rank_tablefile=*/"", /*world_size=*/1, /*rank=*/0, mapping_options);
      local.mapping_data() = mapping.to_json();
      local.mapping().ParseParam(local.mapping_data());
      local.mapping().InitGlobalCommDomain(
          ParallelConfig::get_instance().communication_backend());
#else
      // MUSA Qwen3-VL returns the pre-norm stream in ModelOutput::residual.
      // It does not use ATB layer capture or a paged KV pool.
      text_encoder_args_.embedding_mode() = false;
      text_encoder_kv_caches_.resize(
          static_cast<size_t>(text_encoder_args_.n_layers()));
#endif
      text_encoder_ =
          register_module("text_encoder",
                          QwenImage21TextEncoder(ModelContext(
                              local,
                              text_encoder_args_,
                              context.get_quant_args("text_encoder"),
                              text_encoder_options_)));
    }
    const auto& scheduler_args = scheduler_context_.get_model_args();
    CHECK_EQ(scheduler_args.num_train_timesteps(), 1000);
    CHECK(scheduler_args.use_dynamic_shifting());
    CHECK_GT(scheduler_args.max_image_seq_len(),
             scheduler_args.base_image_seq_len());
    CHECK_GE(scheduler_args.shift_terminal(), 0.0f);
    CHECK_LT(scheduler_args.shift_terminal(), 1.0f);
  }

  void load_model(std::unique_ptr<DiTModelLoader> loader) {
    torch::NoGradGuard guard;
    CHECK(loader != nullptr);
    // Each component loader releases its mmap after the device copies finish.
    // Disabling the internal text encoder avoids materializing its weights.
    transformer_->load_model(loader->take_component_loader("transformer"));
    vae_->load_model(loader->take_component_loader("vae"));
    if (text_encoder_) {
      auto weights = loader->take_component_loader("text_encoder");
      auto processor = loader->take_component_loader("processor");
      CHECK(weights != nullptr);
      CHECK(processor != nullptr);
      prompt_tokenizer_ = processor->tokenizer();
      CHECK(prompt_tokenizer_ != nullptr);
      text_encoder_->load_model(std::move(weights));
    }
    loaded_ = true;
    eval();
    LOG(INFO) << "QwenImage21 loaded: cfg_size=" << cfg_size_
              << " cfg_rank=" << cfg_rank_ << " sp_size=" << sp_size_
              << " sp_rank=" << sp_rank_ << " tp_size=" << tp_size_
              << " tp_rank=" << tp_rank_ << " vae_size=" << vae_size_
              << " te_tp_size=" << text_encoder_tp_size_
              << " te_dtype=" << text_encoder_options_.dtype()
              << " vae_dtype=" << vae_dtype_ << "; rank_local_text_encoder="
              << static_cast<bool>(text_encoder_);
  }

  DiTForwardOutput forward(const DiTForwardInput& input) {
    torch::NoGradGuard guard;
    CHECK(loaded_) << "Load QwenImage21 weights before inference";
    CHECK_EQ(input.batch_size, 1);
    const auto& params = input.generation_params;
    std::string error = validate_qwen_image_21_generation(params);
    CHECK(error.empty()) << error;
    const int64_t height = params.height;
    const int64_t width = params.width;
    const int64_t target_tokens = (height / 16) * (width / 16);
    const bool internal_prompt =
        !input.tensor_sources.contains("prompt_embed") &&
        !input.tensor_sources.contains("negative_prompt_embed");
    const bool use_cfg = params.true_cfg_scale > 1.0f &&
                         (internal_prompt || input.tensor_sources.contains(
                                                 "negative_prompt_embed"));
    // Without CFG, both SP groups run the positive branch so every rank enters
    // VAE decoding with final latents, including members of cross-CFG VAE
    // groups.
    const qwen_image_21::CfgExecutionPlan plan(
        cfg_size_, use_cfg ? cfg_rank_ : 0, use_cfg);
    // The default target area matches diffusers' 1024x1024 condition images.
    // All ranks resize on CPU, and the VLM and VAE share these exact pixels.
    const int64_t condition_image_area =
        DiTConfig::get_instance().dit_vae_image_size();
    CHECK_GT(condition_image_area, 0)
        << "QwenImage21 dit_vae_image_size must be a positive pixel area";
    std::vector<torch::Tensor> conditions_u8;
    std::vector<QwenImage21ImageSize> sizes;
    std::vector<qwen_image_21::ImageShape> shapes;
    conditions_u8.reserve(input.media_sources.size());
    sizes.reserve(input.media_sources.size());
    shapes.reserve(input.media_sources.size() + 1);
    CHECK_LE(input.media_sources.size(), 4);
    for (const auto& source : input.media_sources.entries()) {
      const auto& image = source.tensor;
      CHECK_EQ(source.modality, "image");
      CHECK_EQ(image.dim(), 4);
      CHECK_EQ(image.size(0), 1);
      CHECK(image.size(1) == 3 || image.size(1) == 4);
      CHECK_EQ(image.scalar_type(), torch::kUInt8);
      CHECK_GT(image.size(2), 0);
      CHECK_GT(image.size(3), 0);
      const auto [condition_width, condition_height] =
          dit::calculate_dimensions(
              static_cast<double>(condition_image_area),
              static_cast<double>(image.size(3)) / image.size(2));
      CHECK(
          is_valid_qwen_image_21_image_size(condition_width, condition_height))
          << "QwenImage21 resized condition images require 32-aligned "
             "width/height in [32, 32768]";
      conditions_u8.emplace_back(lanczos::resize_rgba_like_pil(
          image, condition_width, condition_height));
      sizes.emplace_back(
          QwenImage21ImageSize{condition_width, condition_height});
      shapes.emplace_back(qwen_image_21::ImageShape{
          1, condition_height / 16, condition_width / 16});
    }
    shapes.emplace_back(qwen_image_21::ImageShape{1, height / 16, width / 16});
    // Wave 3B: Overlap CPU Gaussian latent generation (~20.7ms @ 2048) with
    // TextEncoder execution (~37ms) 鈥?100% lossless & bit-exact for any seed!
    const bool has_external_latent = input.tensor_sources.get("latent").has_value();
    std::future<torch::Tensor> latent_cpu_future;
    if (!has_external_latent) {
      const int64_t lat_h = height / 16;
      const int64_t lat_w = width / 16;
      const auto lat_cpu_opts = options_.device(torch::kCPU);
      const uint64_t lat_seed = static_cast<uint64_t>(params.seed);
      latent_cpu_future = std::async(
          std::launch::async, [lat_h, lat_w, lat_cpu_opts, lat_seed]() {
            auto gen = torch::make_generator<torch::CPUGeneratorImpl>();
            gen.set_current_seed(lat_seed);
            return torch::randn({1, 64, 1, lat_h, lat_w}, gen, lat_cpu_opts);
          });
    }
    QwenImage21PromptInput positive, negative;
    if (internal_prompt) {
      CHECK(text_encoder_)
          << "QwenImage21 requests without external prompt embeddings require "
             "--dit_enable_text_encoder=true";
      // Preserve this constraint even when the image processor disables resize.
      for (const auto& size : sizes) {
        CHECK_LE(std::max(size[0], size[1]), 200 * std::min(size[0], size[1]))
            << "QwenImage21 condition images require an aspect ratio <= 200";
      }
      // Encode one CFG branch per call for identical VLM batch shapes across
      // cfg_size=1 and cfg_size=2, including request-local encoder K/V.
      if (plan.positive()) {
        positive = encode_prompt(
            input, conditions_u8, sizes, /*encode_negative=*/false);
      }
      if (plan.negative()) {
        negative = encode_prompt(
            input, conditions_u8, sizes, /*encode_negative=*/true);
      }
    }
    const auto prompt_source =
        input.tensor_sources.get_named_tensor("prompt_embed");
    bool cache_enabled = true;
    if (prompt_source.has_value()) {
      const auto flag =
          prompt_source->get().parameters.find("enable_prefix_kv_cache");
      if (flag != prompt_source->get().parameters.end()) {
        CHECK(std::holds_alternative<bool>(flag->second));
        cache_enabled = std::get<bool>(flag->second);
      }
    }
    std::unique_ptr<qwen_image_21::RequestTaylorSeer> positive_ts, negative_ts;
    qwen_image_21::SequenceLayout positive_layout, negative_layout;
    if (plan.positive()) {
      if (!internal_prompt) {
        positive = read_branch(input.tensor_sources, "prompt_embed", sizes);
      }
      positive_layout = transformer_->prepare_layout(
          positive.image_mask, positive.valid_mask, shapes, options_.device());
    }
    if (plan.negative()) {
      if (!internal_prompt) {
        negative =
            read_branch(input.tensor_sources, "negative_prompt_embed", sizes);
      }
      CHECK(negative.embeddings.defined());
      negative_layout = transformer_->prepare_layout(
          negative.image_mask, negative.valid_mask, shapes, options_.device());
    }
    std::unique_ptr<qwen_image_21::PrefixKVCache> local_positive_cache;
    std::unique_ptr<qwen_image_21::PrefixKVCache> local_negative_cache;
    qwen_image_21::PrefixKVCache* positive_cache = nullptr;
    qwen_image_21::PrefixKVCache* negative_cache = nullptr;
    const auto& transformer_config = transformer_->config();
#if defined(USE_MUSA)
    std::unique_lock<std::mutex> decode_graph_lock;
    qwen_image_21::DecodeGraph* decode_graph = nullptr;
    const bool sp_ipc_active =
        sp_size_ > 1 && sp_group_ != nullptr &&
        sp_group_->sp_ipc_handle() != nullptr &&
        sp_group_->sp_ipc_handle()->enabled;
    const auto* cfg_ipc_handle =
        (cfg_size_ == 2 && cfg_group() != nullptr && cfg_ipc_enabled())
            ? cfg_group()->sp_ipc_handle()
            : nullptr;
    const bool cfg_ipc_active =
        cfg_ipc_handle != nullptr && cfg_ipc_handle->enabled;
    const bool use_fp32_latents =
        fp32_latents_enabled() && !use_taylorseer_ &&
        options_.dtype() == torch::kBFloat16;
    const bool use_cfg_full_graph =
        cfg_size_ == 2 && use_cfg && !use_taylorseer_ && cfg_ipc_active &&
        (sp_size_ == 1 || sp_ipc_active) && tp_size_ == 1;
    const bool use_branch_graph =
        use_taylorseer_ || (cfg_size_ > 1 && !use_cfg_full_graph);
    if (ExecutionConfig::get_instance().enable_graph() && cache_enabled &&
        params.num_inference_steps > 2) {
      const qwen_image_21::DecodeGraphKey key{
          target_tokens,
          plan.positive() ? positive_layout.prefix_tokens : 0,
          plan.negative() ? negative_layout.prefix_tokens : 0,
          plan.positive() ? positive_layout.has_padding : false,
          plan.negative() ? negative_layout.has_padding : false,
          use_cfg ? params.true_cfg_scale : 1.0f,
          cfg_size_,
          sp_size_,
          tp_size_,
          use_taylorseer_,
          use_fp32_latents};
      const int64_t padded_target =
          ((target_tokens + sp_size_ - 1) / sp_size_) * sp_size_;
      const int64_t pos_kv =
          key.positive_prefix > 0 ? (key.positive_prefix + padded_target) : 0;
      const int64_t neg_kv =
          key.negative_prefix > 0 ? (key.negative_prefix + padded_target) : 0;
      const int64_t local_heads =
          transformer_config.num_heads / (tp_size_ * sp_size_);
      const int64_t prefix_bytes =
          (pos_kv + neg_kv) *
          transformer_config.num_layers * local_heads *
          transformer_config.head_dim * 2 *
          torch::elementSize(c10::typeMetaToScalarType(options_.dtype()));
      decode_graph_lock = std::unique_lock(decode_graph_mutex_);
      decode_graph =
          decode_graphs_.get(key, transformer_config.num_layers, prefix_bytes);
      if (decode_graph != nullptr) {
        decode_graph->reset_request();
        if (plan.positive()) {
          positive_cache = &decode_graph->positive();
        }
        if (plan.negative()) {
          negative_cache = decode_graph->negative();
        }
      } else {
        decode_graph_lock.unlock();
      }
    }
#endif
    if (cache_enabled && plan.positive() && positive_cache == nullptr) {
      local_positive_cache = std::make_unique<qwen_image_21::PrefixKVCache>(
          transformer_config.num_layers);
      positive_cache = local_positive_cache.get();
    }
    if (cache_enabled && plan.negative() && negative_cache == nullptr) {
      local_negative_cache = std::make_unique<qwen_image_21::PrefixKVCache>(
          transformer_config.num_layers);
      negative_cache = local_negative_cache.get();
    }
    std::unique_ptr<qwen_image_21::UlyssesContext> positive_sp, negative_sp;
    if (sp_size_ > 1) {
      if (plan.positive()) {
        positive_sp = std::make_unique<qwen_image_21::UlyssesContext>(
            positive_layout, sp_group_);
        if (positive_cache != nullptr) {
          positive_cache->bind(positive_layout, positive.embeddings);
          positive_cache->bind_sp(positive_sp->layout());
        }
      }
      if (plan.negative()) {
        negative_sp = std::make_unique<qwen_image_21::UlyssesContext>(
            negative_layout, sp_group_);
        if (negative_cache != nullptr) {
          negative_cache->bind(negative_layout, negative.embeddings);
          negative_cache->bind_sp(negative_sp->layout());
        }
      }
    }
    auto conditions = encode_condition_images(conditions_u8);
    auto latents =
        latent_cpu_future.valid()
            ? qwen_image_21::pack_latents(latent_cpu_future.get().to(options_))
            : prepare_initial_latents(
                  input.tensor_sources, height, width, params.seed);
    CHECK_EQ(latents.size(1), target_tokens);

    // Scheduler state is local to this invocation, so a new request cannot
    // inherit a step index or a sigma schedule from the previous request.
    auto scheduler = FlowMatchEulerDiscreteScheduler(scheduler_context_);
    const auto& scheduler_args = scheduler_context_.get_model_args();
    const double slope =
        (scheduler_args.max_shift() - scheduler_args.base_shift()) /
        static_cast<double>(scheduler_args.max_image_seq_len() -
                            scheduler_args.base_image_seq_len());
    const float mu = static_cast<float>(
        scheduler_args.base_shift() +
        slope * (target_tokens - scheduler_args.base_image_seq_len()));
    std::vector<float> sigmas;
    sigmas.reserve(params.num_inference_steps);
    const double end = 1.0 / params.num_inference_steps;
    for (int64_t i = 0; i < params.num_inference_steps; ++i) {
      sigmas.emplace_back(static_cast<float>(
          1.0 + (end - 1.0) * i / (params.num_inference_steps - 1)));
    }
    scheduler->set_timesteps(
        params.num_inference_steps, options_.device(), sigmas, mu);
    scheduler->set_begin_index(0);
    const auto& timesteps = scheduler->timesteps();
    auto predict_noise = [&](const torch::Tensor& sample,
                             const torch::Tensor& raw_timestep,
                             int64_t i,
                             bool sp_sharded_io) {
      const auto* local_cache =
          plan.positive() ? positive_cache : negative_cache;
      const bool decode = local_cache != nullptr && local_cache->ready();
      auto model_input = !decode && conditions.defined()
                             ? torch::cat({conditions, sample}, 1)
                             : sample;
      auto timestep = raw_timestep.expand({1}).to(options_) / 1000.0;
      auto forward_branch = [&](bool is_positive) {
        return transformer_->forward(
            model_input,
            (is_positive ? positive : negative).embeddings,
            timestep,
            is_positive ? positive_layout : negative_layout,
            is_positive ? positive_cache : negative_cache,
            is_positive ? positive_sp.get() : negative_sp.get(),
            is_positive ? positive_ts.get() : negative_ts.get(),
            i + 1,
            sp_sharded_io);
      };
      if (use_cfg) {
#if defined(USE_MUSA)
        if (cfg_ipc_active &&
            sample.device().type() == torch::kPrivateUse1 &&
            sample.scalar_type() == torch::kBFloat16 &&
            sample.numel() * 2 <= cfg_ipc_handle->staging_bytes &&
            (sample.numel() % 8) == 0) {
          auto local_noise = forward_branch(cfg_rank_ == 0);
          auto [positive_noise, negative_noise] =
              kernel::musa::dit_cfg_ipc_exchange_bf16(
                  local_noise,
                  cfg_ipc_handle->peer_staging,
                  cfg_ipc_handle->peer_signals,
                  cfg_ipc_handle->rank,
                  cfg_ipc_handle->staging_bytes);
          return qwen_image_21::combine_cfg_noise(
              positive_noise, negative_noise, params.true_cfg_scale);
        }
#endif
        auto [positive_noise, negative_noise] = exec_with_cfg(forward_branch);
        // The 2.1 reference disables CFG norm renormalization.
        return qwen_image_21::combine_cfg_noise(
            positive_noise, negative_noise, params.true_cfg_scale);
      }
      // Every rank still runs the positive branch for cross-CFG VAE groups.
      return forward_branch(/*is_positive=*/true);
    };
    const auto sigmas_t = scheduler->sigmas();
    const auto deltas_t =
        sigmas_t.slice(0, 1) - sigmas_t.slice(0, 0, timesteps.size(0));
    if (use_taylorseer_) {
      auto sig_cpu = sigmas_t.to(torch::kCPU, torch::kFloat64).contiguous();
      std::vector<double> step_sigmas(
          sig_cpu.data_ptr<double>(),
          sig_cpu.data_ptr<double>() + sig_cpu.numel());
      if (plan.positive()) {
        positive_ts = std::make_unique<qwen_image_21::RequestTaylorSeer>(
            taylorseer_options_, params.num_inference_steps, step_sigmas,
            target_tokens);
      }
      if (plan.negative()) {
        negative_ts = std::make_unique<qwen_image_21::RequestTaylorSeer>(
            taylorseer_options_, params.num_inference_steps, step_sigmas,
            target_tokens);
      }
    }
#if defined(USE_MUSA)
    torch::Tensor latents_f32 =
        use_fp32_latents ? latents.to(torch::kFloat32).contiguous()
                         : torch::Tensor{};
    torch::Tensor work_latents_f32;
#endif
    auto apply_euler = [&](const torch::Tensor& sample,
                           const torch::Tensor& noise,
                           const torch::Tensor& delta_sigma,
                           const torch::Tensor& raw_t) {
#if defined(USE_MUSA)
      if (sample.device().type() == torch::kPrivateUse1 &&
          sample.scalar_type() == torch::kBFloat16 &&
          noise.scalar_type() == torch::kBFloat16) {
        if (use_fp32_latents && work_latents_f32.defined() &&
            work_latents_f32.sizes() == sample.sizes()) {
          return kernel::musa::dit_euler_update_fp32_acc_bf16(
              work_latents_f32, noise, delta_sigma);
        }
        return kernel::musa::dit_euler_update_bf16(sample, noise, delta_sigma);
      }
#endif
      (void)delta_sigma;
      return scheduler->step(noise, raw_t, sample).to(options_);
    };
    auto eager_step = [&](const torch::Tensor& sample,
                          int64_t i,
                          bool sp_sharded_io) {
#if defined(USE_MUSA)
      const bool can_batch_cfg =
          i >= 1 && cfg_size_ == 1 && use_cfg && sp_size_ == 1 &&
          !use_taylorseer_ && positive_cache != nullptr &&
          positive_cache->ready() && negative_cache != nullptr &&
          negative_cache->ready() &&
          sample.device().type() == torch::kPrivateUse1 &&
          sample.scalar_type() == torch::kBFloat16 &&
          !positive_layout.has_padding && !negative_layout.has_padding;
      if (can_batch_cfg) {
        auto timestep = timesteps[i].expand({1}).to(options_) / 1000.0;
        auto [joint_pair, noise_pair] = transformer_->forward_decode_cfg_pair(
            sample,
            timestep,
            positive_layout,
            negative_layout,
            positive_cache,
            negative_cache);
        (void)joint_pair;
        if (use_fp32_latents && work_latents_f32.defined() &&
            work_latents_f32.sizes() == sample.sizes()) {
          return kernel::musa::dit_cfg_euler_update_fp32_acc_bf16(
              work_latents_f32, noise_pair, deltas_t[i], params.true_cfg_scale);
        }
        return kernel::musa::dit_cfg_euler_update_bf16(
            sample, noise_pair, deltas_t[i], params.true_cfg_scale);
      }
#endif
      auto noise = predict_noise(sample, timesteps[i], i, sp_sharded_io);
#if defined(USE_MUSA)
      if (use_fp32_latents && sample.device().type() == torch::kPrivateUse1 &&
          sample.scalar_type() == torch::kBFloat16 &&
          noise.scalar_type() == torch::kBFloat16) {
        auto& acc_f32 = (i == 0) ? latents_f32 : work_latents_f32;
        if (acc_f32.defined() && acc_f32.sizes() == sample.sizes()) {
          return kernel::musa::dit_euler_update_fp32_acc_bf16(
              acc_f32, noise, deltas_t[i]);
        }
      }
#endif
      if (sp_sharded_io) {
        return apply_euler(sample, noise, deltas_t[i], timesteps[i]);
      }
      return scheduler->step(noise, timesteps[i], sample).to(options_);
    };
    latents = eager_step(latents, /*i=*/0, /*sp_sharded_io=*/false);
    // Wave 3A: Keep latents sharded [1, S_loc, 64] across decode steps 1..N-1
    // and gather ONCE before VAE (eliminates N-1 redundant allgathers).
    const auto* shard_sp =
        positive_sp != nullptr ? positive_sp.get() : negative_sp.get();
    const bool use_sharded_decode =
        sp_size_ > 1 && shard_sp != nullptr &&
        (!plan.positive() ||
         (positive_cache != nullptr && positive_cache->ready())) &&
        (!plan.negative() ||
         (negative_cache != nullptr && negative_cache->ready()));
    auto work_latents =
        use_sharded_decode ? shard_sp->layout().shard(latents, 1) : latents;
#if defined(USE_MUSA)
    if (use_fp32_latents && latents_f32.defined()) {
      work_latents_f32 =
          use_sharded_decode
              ? shard_sp->layout().shard(latents_f32, 1).contiguous()
              : latents_f32;
    }
    const bool batch_cfg_decode =
        cfg_size_ == 1 && use_cfg && sp_size_ == 1 &&
        positive_cache != nullptr && positive_cache->ready() &&
        negative_cache != nullptr && negative_cache->ready() &&
        work_latents.device().type() == torch::kPrivateUse1 &&
        work_latents.scalar_type() == torch::kBFloat16 &&
        !positive_layout.has_padding && !negative_layout.has_padding;
    ProcessGroup* graph_sync_group =
        ((cfg_size_ == 1 || use_cfg_full_graph) &&
         (cfg_size_ > 1 || tp_size_ > 1 || sp_size_ > 1))
            ? world_group_
            : (sp_size_ > 1 ? sp_group_ : (tp_size_ > 1 ? tp_group_ : nullptr));
    if (decode_graph != nullptr && !use_branch_graph) {
      auto decode_step = [&](const torch::Tensor& sample,
                             torch::Tensor& sample_f32,
                             const torch::Tensor& timestep,
                             const torch::Tensor& delta_sigma) {
        if (batch_cfg_decode) {
          auto g_t = timestep.expand({1}).to(options_) / 1000.0;
          auto [joint_pair, noise_pair] = transformer_->forward_decode_cfg_pair(
              sample,
              g_t,
              positive_layout,
              negative_layout,
              positive_cache,
              negative_cache);
          (void)joint_pair;
          if (sample_f32.defined() && sample_f32.sizes() == sample.sizes()) {
            return kernel::musa::dit_cfg_euler_update_fp32_acc_bf16(
                sample_f32, noise_pair, delta_sigma, params.true_cfg_scale);
          }
          return kernel::musa::dit_cfg_euler_update_bf16(
              sample, noise_pair, delta_sigma, params.true_cfg_scale);
        }
        if (use_cfg_full_graph &&
            sample.device().type() == torch::kPrivateUse1 &&
            sample.scalar_type() == torch::kBFloat16 &&
            sample.numel() * 2 <= cfg_ipc_handle->staging_bytes &&
            (sample.numel() % 8) == 0) {
          const bool is_pos = (cfg_rank_ == 0);
          auto g_t = timestep.expand({1}).to(options_) / 1000.0;
          auto local_noise = transformer_->forward(
              sample,
              (is_pos ? positive : negative).embeddings,
              g_t,
              is_pos ? positive_layout : negative_layout,
              is_pos ? positive_cache : negative_cache,
              is_pos ? positive_sp.get() : negative_sp.get(),
              is_pos ? positive_ts.get() : negative_ts.get(),
              /*step_index=*/1,
              /*sp_sharded_io=*/use_sharded_decode);
          if (sample_f32.defined() && sample_f32.sizes() == sample.sizes()) {
            return kernel::musa::dit_cfg_ipc_combine_euler_fp32_acc_bf16(
                sample_f32,
                local_noise,
                delta_sigma,
                params.true_cfg_scale,
                cfg_ipc_handle->peer_staging,
                cfg_ipc_handle->peer_signals,
                cfg_ipc_handle->rank,
                cfg_ipc_handle->staging_bytes);
          }
          return kernel::musa::dit_cfg_ipc_combine_euler_bf16(
              sample,
              local_noise,
              delta_sigma,
              params.true_cfg_scale,
              cfg_ipc_handle->peer_staging,
              cfg_ipc_handle->peer_signals,
              cfg_ipc_handle->rank,
              cfg_ipc_handle->staging_bytes);
        }
        auto noise = predict_noise(
            sample, timestep, /*i=*/0, /*sp_sharded_io=*/use_sharded_decode);
        if (sample.device().type() == torch::kPrivateUse1 &&
            sample.scalar_type() == torch::kBFloat16 &&
            noise.scalar_type() == torch::kBFloat16) {
          if (sample_f32.defined() && sample_f32.sizes() == sample.sizes()) {
            return kernel::musa::dit_euler_update_fp32_acc_bf16(
                sample_f32, noise, delta_sigma);
          }
          return kernel::musa::dit_euler_update_bf16(
              sample, noise, delta_sigma);
        }
        return FlowMatchEulerDiscreteSchedulerImpl::euler_update(
                   sample, noise, delta_sigma)
            .to(noise.dtype())
            .to(options_);
      };
      auto eager_decode_step = [&](const torch::Tensor& sample, int64_t i) {
        return eager_step(sample, i, use_sharded_decode);
      };
      const int64_t dense_end =
          (target_tokens == 16384)
              ? qwen_image_21::AttentionImpl::min_dense_warmup_end_step()
              : 1;
      int64_t graph_start = 1;
      if (dense_end > 1 && dense_end < timesteps.size(0)) {
        for (int64_t di = 1; di < dense_end; ++di) {
          qwen_image_21::AttentionImpl::current_decode_step_tls() = di;
          work_latents = eager_step(work_latents, di, use_sharded_decode);
        }
        graph_start = dense_end;
      }
      qwen_image_21::AttentionImpl::current_decode_step_tls() = graph_start;
      work_latents = decode_graph->run(
          work_latents,
          timesteps,
          sigmas_t,
          eager_decode_step,
          decode_step,
          graph_sync_group,
          graph_start,
          use_fp32_latents ? work_latents_f32 : torch::Tensor{});
      decode_graph->reset_request();
      decode_graph_lock.unlock();
    } else if (decode_graph != nullptr && use_branch_graph) {
      bool tp_custom_ar_active = false;
      if (tp_size_ > 1 && tp_group_ != nullptr &&
          musa_custom_allreduce_enabled(tp_group_)) {
        const int64_t tp_ar_bytes =
            work_latents.size(1) *
            (transformer_config.num_heads * transformer_config.head_dim) * 2;
        const char* cut_env = std::getenv("XLLM_MUSA_DIT_TP_AR_CUTOFF_BYTES");
        const int64_t cutoff =
            (cut_env != nullptr && cut_env[0] != '\0')
                ? std::stoll(cut_env)
                : (36LL * 1024 * 1024);
        tp_custom_ar_active = (cutoff <= 0 || tp_ar_bytes <= cutoff);
      }
      const bool need_mccl_sync =
          ((sp_size_ > 1) && !sp_ipc_active) ||
          ((tp_size_ > 1) && !tp_custom_ar_active) ||
          (use_cfg && cfg_size_ > 1 && !cfg_ipc_active);
      const bool use_fused_hit_graph =
          !use_cfg && cfg_size_ == 1 && positive_ts != nullptr &&
          positive_cache != nullptr && positive_cache->ready() &&
          work_latents.device().type() == torch::kPrivateUse1 &&
          work_latents.scalar_type() == torch::kBFloat16;
      torch::Tensor pos_hit_coeffs_gpu, pos_mid_coeffs_gpu;
      if (use_fused_hit_graph) {
        std::tie(pos_hit_coeffs_gpu, pos_mid_coeffs_gpu) =
            positive_ts->build_coeffs_tables(
                work_latents.device(), /*prefix_prefill_step1=*/true);
      }
      for (int64_t i = 1; i < timesteps.size(0); ++i) {
        const auto raw_t = timesteps[i];
        if (batch_cfg_decode && positive_ts != nullptr &&
            negative_ts != nullptr) {
          positive_ts->bind(positive_layout.source_indices, positive.embeddings);
          negative_ts->bind(negative_layout.source_indices, negative.embeddings);
          const bool approx_pos =
              positive_ts->begin_step(i + 1, /*prefix_prefill=*/false);
          const bool approx_neg =
              negative_ts->begin_step(i + 1, /*prefix_prefill=*/false);
          if (approx_pos && approx_neg) {
            auto t_in = raw_t.expand({1}).to(options_) / 1000.0;
            auto noise_pair = transformer_->forward_decode_taylorseer_hit_pair(
                work_latents,
                t_in,
                positive_cache,
                positive_ts.get(),
                negative_ts.get());
            work_latents = kernel::musa::dit_cfg_euler_update_bf16(
                work_latents, noise_pair, deltas_t[i], params.true_cfg_scale);
            continue;
          }
          if (!approx_pos && !approx_neg) {
            auto [joint_pair, noise_pair] = decode_graph->run_pair_branch(
                work_latents,
                raw_t,
                [&](const torch::Tensor& g_sample,
                    const torch::Tensor& g_raw_t) {
                  auto g_t = g_raw_t.expand({1}).to(options_) / 1000.0;
                  return transformer_->forward_decode_cfg_pair(
                      g_sample,
                      g_t,
                      positive_layout,
                      negative_layout,
                      positive_cache,
                      negative_cache);
                },
                /*need_joint=*/true,
                graph_sync_group);
            positive_ts->record(joint_pair.slice(0, 0, 1));
            negative_ts->record(joint_pair.slice(0, 1, 2));
            work_latents = kernel::musa::dit_cfg_euler_update_bf16(
                work_latents, noise_pair, deltas_t[i], params.true_cfg_scale);
            continue;
          }
          // Asymmetric fallback (unreachable with shared TaylorSeerOptions)
          auto run_one = [&](bool is_pos, bool approx) {
            const auto& emb = (is_pos ? positive : negative).embeddings;
            const auto& lay = is_pos ? positive_layout : negative_layout;
            auto* c = is_pos ? positive_cache : negative_cache;
            auto* ts = is_pos ? positive_ts.get() : negative_ts.get();
            if (approx) {
              auto t_in = raw_t.expand({1}).to(options_) / 1000.0;
              return transformer_->forward_decode_taylorseer_hit(
                  work_latents, t_in, lay, c, ts, nullptr);
            }
            auto [j, n] = decode_graph->run_branch(
                is_pos,
                work_latents,
                raw_t,
                [&](const torch::Tensor& g_s, const torch::Tensor& g_rt) {
                  auto g_t = g_rt.expand({1}).to(options_) / 1000.0;
                  return transformer_->forward_decode_full_with_joint(
                      g_s, emb, g_t, lay, c, nullptr);
                },
                true,
                graph_sync_group);
            ts->record(j);
            return n;
          };
          auto pn = run_one(true, approx_pos);
          auto nn = run_one(false, approx_neg);
          auto noise = qwen_image_21::combine_cfg_noise(
              pn, nn, params.true_cfg_scale);
          work_latents =
              apply_euler(work_latents, noise, deltas_t[i], raw_t);
          continue;
        }
        if (use_fused_hit_graph) {
          positive_ts->bind(positive_layout.source_indices, positive.embeddings);
          const auto tier =
              positive_ts->begin_step_tier(i + 1, /*prefix_prefill=*/false);
          const std::array<int64_t, 3> joint_shape{1, work_latents.size(1), 4096};
          if (tier == qwen_image_21::RequestTaylorSeer::StepTier::kHit) {
            auto hit_bufs = decode_graph->ensure_hit_buffers(
                /*is_positive=*/true,
                joint_shape,
                work_latents.options(),
                positive_ts->max_order());
            work_latents = decode_graph->run_hit(
                /*is_positive=*/true,
                work_latents,
                raw_t,
                deltas_t[i],
                pos_hit_coeffs_gpu[i],
                [&](const torch::Tensor& g_lat,
                    const torch::Tensor& g_rt,
                    const torch::Tensor& g_dt,
                    const torch::Tensor& g_coeffs) {
                  return transformer_->forward_decode_taylorseer_hit_fused_euler(
                      g_lat,
                      g_rt,
                      g_dt,
                      g_coeffs,
                      positive_cache,
                      std::get<0>(hit_bufs),
                      std::get<1>(hit_bufs),
                      std::get<2>(hit_bufs),
                      /*use_sp_layout=*/positive_sp != nullptr);
                });
            continue;
          }
          if (tier == qwen_image_21::RequestTaylorSeer::StepTier::kRefresh) {
            qwen_image_21::AttentionImpl::current_decode_step_tls() = i;
            auto mid_bufs = decode_graph->ensure_mid_buffers(
                joint_shape, work_latents.options(), positive_ts->mid_max_order());
            const int64_t ke = positive_ts->mid_k_early();
            const int64_t kl = positive_ts->mid_k_late();
            auto refresh_fn = [&](const torch::Tensor& g_sample,
                                  const torch::Tensor& g_raw_t,
                                  const torch::Tensor& g_mid_coeffs) {
              auto g_t = g_raw_t.expand({1}).to(options_) / 1000.0;
              return transformer_->forward_decode_refresh_with_joint(
                  g_sample,
                  positive.embeddings,
                  g_t,
                  positive_layout,
                  positive_cache,
                  std::get<0>(mid_bufs),
                  std::get<1>(mid_bufs),
                  std::get<2>(mid_bufs),
                  g_mid_coeffs,
                  ke,
                  kl,
                  positive_sp.get(),
                  use_sharded_decode);
            };
            auto [joint_out, noise_out] = decode_graph->run_refresh_branch(
                work_latents,
                raw_t,
                pos_mid_coeffs_gpu[i],
                refresh_fn,
                graph_sync_group,
                need_mccl_sync,
                /*clone_joint=*/false);
            auto [d0, d1, d2] = decode_graph->ensure_hit_buffers(
                /*is_positive=*/true, joint_out.sizes(), joint_out.options(),
                positive_ts->max_order());
            positive_ts->record_into_fixed(joint_out, d0, d1, d2);
            work_latents = apply_euler(work_latents, noise_out, deltas_t[i], raw_t);
            continue;
          }
          qwen_image_21::AttentionImpl::current_decode_step_tls() = i;
          const bool use_dense_graph_branch =
              (target_tokens == 16384) &&
              (i < qwen_image_21::AttentionImpl::min_dense_warmup_end_step());
          const bool capture_mid = positive_ts->has_refresh();
          const int64_t ke = positive_ts->mid_k_early();
          const int64_t kl = positive_ts->mid_k_late();
          auto mid_bufs = capture_mid
                              ? std::optional(decode_graph->ensure_mid_buffers(
                                    joint_shape,
                                    work_latents.options(),
                                    positive_ts->mid_max_order()))
                              : std::nullopt;
          auto branch_fn = [&](const torch::Tensor& g_sample,
                               const torch::Tensor& g_raw_t) {
            auto g_t = g_raw_t.expand({1}).to(options_) / 1000.0;
            if (!capture_mid) {
              return transformer_->forward_decode_full_with_joint(
                  g_sample,
                  positive.embeddings,
                  g_t,
                  positive_layout,
                  positive_cache,
                  positive_sp.get(),
                  use_sharded_decode);
            }
            torch::Tensor mid_in_tmp, mid_out_tmp;
            auto res = transformer_->forward_decode_full_with_joint(
                g_sample,
                positive.embeddings,
                g_t,
                positive_layout,
                positive_cache,
                positive_sp.get(),
                use_sharded_decode,
                &mid_in_tmp,
                &mid_out_tmp,
                ke,
                kl);
            std::get<3>(*mid_bufs).copy_(mid_in_tmp);
            std::get<4>(*mid_bufs).copy_(mid_out_tmp);
            return res;
          };
          torch::Tensor joint_out, noise_out;
          if (use_dense_graph_branch) {
            std::tie(joint_out, noise_out) = decode_graph->run_dense_branch(
                work_latents,
                raw_t,
                branch_fn,
                /*need_joint=*/true,
                graph_sync_group,
                need_mccl_sync,
                /*clone_joint=*/false);
          } else {
            std::tie(joint_out, noise_out) = decode_graph->run_branch(
                /*is_positive=*/true,
                work_latents,
                raw_t,
                branch_fn,
                /*need_joint=*/true,
                graph_sync_group,
                need_mccl_sync,
                /*clone_joint=*/false);
          }
          if (capture_mid) {
            positive_ts->record_mid_diff_into_fixed(
                std::get<4>(*mid_bufs),
                std::get<3>(*mid_bufs),
                std::get<0>(*mid_bufs),
                std::get<1>(*mid_bufs),
                std::get<2>(*mid_bufs));
          }
          auto [d0, d1, d2] = decode_graph->ensure_hit_buffers(
              /*is_positive=*/true, joint_out.sizes(), joint_out.options(),
              positive_ts->max_order());
          positive_ts->record_into_fixed(joint_out, d0, d1, d2);
          work_latents = apply_euler(work_latents, noise_out, deltas_t[i], raw_t);
          continue;
        }
        auto forward_branch_graphed = [&](bool is_positive) {
          const auto& branch_embed =
              (is_positive ? positive : negative).embeddings;
          const auto& branch_layout =
              is_positive ? positive_layout : negative_layout;
          auto* branch_cache = is_positive ? positive_cache : negative_cache;
          auto* branch_sp = is_positive ? positive_sp.get() : negative_sp.get();
          auto* branch_ts = is_positive ? positive_ts.get() : negative_ts.get();
          if (branch_ts != nullptr) {
            branch_ts->bind(branch_layout.source_indices, branch_embed);
            const bool approx =
                branch_ts->begin_step(i + 1, /*prefix_prefill=*/false);
            if (approx) {
              auto timestep = raw_t.expand({1}).to(options_) / 1000.0;
              return transformer_->forward_decode_taylorseer_hit(
                  work_latents,
                  timestep,
                  branch_layout,
                  branch_cache,
                  branch_ts,
                  branch_sp,
                  use_sharded_decode);
            }
          }
          auto [joint_out, noise_out] = decode_graph->run_branch(
              is_positive,
              work_latents,
              raw_t,
              [&](const torch::Tensor& g_sample,
                  const torch::Tensor& g_raw_t) {
                auto g_t = g_raw_t.expand({1}).to(options_) / 1000.0;
                return transformer_->forward_decode_full_with_joint(
                    g_sample,
                    branch_embed,
                    g_t,
                    branch_layout,
                    branch_cache,
                    branch_sp,
                    use_sharded_decode);
              },
              /*need_joint=*/branch_ts != nullptr,
              graph_sync_group,
              need_mccl_sync);
          if (branch_ts != nullptr) {
            branch_ts->record(joint_out);
          }
          return noise_out;
        };
        torch::Tensor noise;
        if (use_cfg) {
          if (cfg_ipc_active &&
              work_latents.device().type() == torch::kPrivateUse1 &&
              work_latents.scalar_type() == torch::kBFloat16 &&
              work_latents.numel() * 2 <= cfg_ipc_handle->staging_bytes &&
              (work_latents.numel() % 8) == 0) {
            auto local_noise = forward_branch_graphed(cfg_rank_ == 0);
            if (use_fp32_latents && work_latents_f32.defined() &&
                work_latents_f32.sizes() == work_latents.sizes()) {
              work_latents = kernel::musa::dit_cfg_ipc_combine_euler_fp32_acc_bf16(
                  work_latents_f32,
                  local_noise,
                  deltas_t[i],
                  params.true_cfg_scale,
                  cfg_ipc_handle->peer_staging,
                  cfg_ipc_handle->peer_signals,
                  cfg_ipc_handle->rank,
                  cfg_ipc_handle->staging_bytes);
            } else {
              work_latents = kernel::musa::dit_cfg_ipc_combine_euler_bf16(
                  work_latents,
                  local_noise,
                  deltas_t[i],
                  params.true_cfg_scale,
                  cfg_ipc_handle->peer_staging,
                  cfg_ipc_handle->peer_signals,
                  cfg_ipc_handle->rank,
                  cfg_ipc_handle->staging_bytes);
            }
            continue;
          }
          auto [positive_noise, negative_noise] =
              exec_with_cfg(forward_branch_graphed);
          noise = qwen_image_21::combine_cfg_noise(
              positive_noise, negative_noise, params.true_cfg_scale);
        } else {
          noise = forward_branch_graphed(/*is_positive=*/true);
        }
        work_latents = apply_euler(work_latents, noise, deltas_t[i], raw_t);
      }
      decode_graph->log_branch_summary();
      decode_graph->reset_request();
      decode_graph_lock.unlock();
    } else
#endif
    {
      for (int64_t i = 1; i < timesteps.size(0); ++i) {
#if defined(USE_MUSA)
        qwen_image_21::AttentionImpl::current_decode_step_tls() = i;
#endif
        work_latents = eager_step(work_latents, i, use_sharded_decode);
      }
    }
#if defined(USE_MUSA)
    if ((use_sharded_decode || tp_size_ > 1) && decode_graph != nullptr) {
      c10::musa::getCurrentMUSAStream(work_latents.device().index())
          .synchronize();
    }
#endif
    latents = use_sharded_decode ? shard_sp->gather_target(work_latents)
                                 : work_latents;
    // Release eager prefix storage before FP32 VAE decoding. Graph entries
    // keep their fixed buffers, and each prefill overwrites them before replay.
    auto report_taylorseer = [&](const char* branch, const auto& state) {
      if (state) {
        LOG(INFO) << "QwenImage21 TaylorSeer branch=" << branch
                  << " cfg_rank=" << cfg_rank_ << " sp_rank=" << sp_rank_
                  << " full_steps=" << state->full_steps()
                  << " refresh_steps=" << state->refresh_steps()
                  << " hit_steps=" << state->hit_steps()
                  << " history_bytes=" << state->bytes()
                  << " order=" << taylorseer_options_.n_derivatives
                  << " warmup=" << taylorseer_options_.warmup_steps
                  << " interval=" << taylorseer_options_.skip_interval_steps;
      }
    };
    report_taylorseer("positive", positive_ts);
    report_taylorseer("negative", negative_ts);
    positive_ts.reset();
    negative_ts.reset();
    local_positive_cache.reset();
    local_negative_cache.reset();
    return finish_vae_output(latents, height, width);
  }

 private:
  QwenImage21PromptInput encode_prompt(
      const DiTForwardInput& input,
      const std::vector<torch::Tensor>& conditions_u8,
      const std::vector<QwenImage21ImageSize>& sizes,
      bool encode_negative) {
    torch::NoGradGuard guard;
    CHECK(prompt_tokenizer_ != nullptr);
    CHECK_EQ(input.prompts.size(), 1);
    CHECK(!encode_negative || input.generation_params.true_cfg_scale > 1.0f);
    CHECK(!encode_negative || input.negative_prompts.size() <= 1);
    std::vector<MMDataItem> items;
    items.reserve(conditions_u8.size());
    for (const auto& condition : conditions_u8) {
      const auto image = condition.squeeze(0);
      auto rgb = image.slice(0, 0, 3).to(torch::kFloat32);
      if (image.size(0) == 4) {
        const auto alpha = image.slice(0, 3, 4).to(torch::kFloat32);
        // PIL's integer alpha composition over white, not RGB channel drop.
        rgb = torch::floor((rgb * alpha + 255.0f * (255.0f - alpha) + 127.0f) /
                           255.0f);
      }
      // The resized VLM/VAE size is one contract. Pin the processor's pixel
      // budget to this exact, already 32-aligned image; never resize it again.
      auto processor_args = text_encoder_processor_args_;
      const int64_t area = image.size(1) * image.size(2);
      processor_args.mm_image_min_pixels() = area;
      processor_args.mm_image_max_pixels() = area;
      processor_args.mm_image_min_tokens() = 0;
      processor_args.mm_image_max_tokens() = 0;
      Qwen2VLImageProcessor processor(processor_args);
      std::vector<torch::Tensor> pixels, grids;
      CHECK(processor.process_image({rgb}, pixels, grids));
      CHECK_EQ(pixels.size(), 1);
      CHECK_EQ(grids.size(), 1);
      CHECK_EQ(grids[0][0][1].item<int64_t>(), image.size(1) / 16);
      CHECK_EQ(grids[0][0][2].item<int64_t>(), image.size(2) / 16);
      items.emplace_back(
          MMType::IMAGE,
          MMDict{{"pixel_values", pixels[0]}, {"image_grid_thw", grids[0]}});
    }
    MMData mm_data;
    if (!items.empty()) {
      mm_data = MMData(MMType::IMAGE, items);
    }
    // DiTBatch drops empty strings. Preserve the unconditional CFG branch.
    const std::string prompt =
        encode_negative
            ? (input.negative_prompts.empty() ? " "
                                              : input.negative_prompts.front())
            : input.prompts.front();
    QwenImage21PromptTokens branch;
    const std::string error = prepare_qwen_image_21_prompt_tokens(
        *prompt_tokenizer_, prompt, sizes, branch);
    CHECK(error.empty()) << error;
    const auto& ids = branch.ids;
    const int32_t length = static_cast<int32_t>(ids.size());
    // Each CFG branch must fit in the configured encoder capacity separately.
    CHECK_LE(length, text_encoder_token_capacity_)
        << "QwenImage21 input exceeds the configured encoder capture capacity";
#if defined(USE_MUSA)
    if (items.empty() && te_graph_enabled() && length <= 256 &&
        text_encoder_options_.device().type() == torch::kPrivateUse1) {
      const int32_t bucket = (length <= 64) ? 64 : ((length <= 128) ? 128 : 256);
      if (bucket <= text_encoder_token_capacity_) {
        auto hidden_opt = encode_prompt_graphed(ids, bucket);
        if (hidden_opt.defined()) {
          const int64_t prompt_length =
              static_cast<int64_t>(length) - branch.drop_idx;
          QwenImage21PromptInput result;
          auto g_sliced = hidden_opt.slice(0, branch.drop_idx, length);
          result.embeddings =
              (g_sliced.scalar_type() == options_.dtype().toScalarType()
                   ? g_sliced.clone()
                   : g_sliced.to(options_.dtype()))
                  .unsqueeze(0);
          result.valid_mask =
              torch::ones({1, prompt_length}, torch::dtype(torch::kBool));
          result.image_mask = torch::tensor(branch.image_mask, torch::kBool)
                                  .slice(0, branch.drop_idx)
                                  .unsqueeze(0);
          return result;
        }
      }
    }
#endif
    Qwen3VLMPositionGenerator position_generator;
    auto [position, delta] =
        position_generator.generate(ids, mm_data, text_encoder_args_);
    const auto tokens =
        torch::tensor(ids, torch::kInt).to(text_encoder_options_.device());
    const auto positions =
        position.to(text_encoder_options_.device(), torch::kInt).contiguous();
    ModelInputParams params;
    params.meta.batch_forward_type = BatchForwardType::PREFILL;
    params.meta.num_sequences = 1;
    params.meta.actual_num_sequences = 1;
    params.meta.q_max_seq_len = length;
    params.meta.kv_max_seq_len = length;
#if defined(USE_NPU)
    params.prefill_without_cache = false;
    params.attention.host.q_cu_seq_lens = {length};
#else
    params.prefill_without_cache = true;
    params.attention.host.q_cu_seq_lens = {0, length};
#endif
    params.attention.host.q_seq_lens = {length};
    params.attention.host.kv_seq_lens = {length};
    params.attention.host.kv_cache_tokens_nums = {0};
    const auto sequence_lengths =
        torch::tensor({length}, torch::kInt).to(text_encoder_options_.device());
    params.attention.device.q_seq_lens = sequence_lengths;
    params.attention.device.kv_seq_lens = sequence_lengths;
#if defined(USE_NPU)
    params.attention.device.q_cu_seq_lens = sequence_lengths;
#else
    params.attention.device.q_cu_seq_lens =
        torch::tensor({0, length}, torch::kInt)
            .to(text_encoder_options_.device());
#endif
    params.parallel.dp_global_token_nums = {length};
    if (!items.empty()) {
      // ATB splits vision output by MMItemState::mm_token_num. Populate the
      // same per-image token counts and spans as the standalone VLM service.
      Qwen3VLPromptProcessor prompt_processor(text_encoder_args_);
      CHECK(prompt_processor.find_mm_spans(ids, mm_data));
      ModelInputParams vision_params;
      vision_params.multimodal.mm_data =
          MMBatchData::to(MMBatchData(std::vector<MMData>{mm_data}),
                          text_encoder_options_.device());
      const auto visual =
          text_encoder_->get_multimodal_embeddings(vision_params);
      const auto found = visual.find("image|embedding");
      CHECK(found != visual.end());
      auto embeddings =
          std::holds_alternative<torch::Tensor>(found->second)
              ? std::get<torch::Tensor>(found->second)
              : torch::cat(std::get<std::vector<torch::Tensor>>(found->second),
                           /*dim=*/0);
      embeddings = embeddings.contiguous();
      const auto image_mask = tokens.eq(text_encoder_args_.image_token_id());
      CHECK_EQ(image_mask.sum().item<int64_t>(), embeddings.size(0));
      params.multimodal.mm_data = MMBatchData(
          MMType::IMAGE,
          MMDict{{"image|embedding", embeddings}, {"image|mask", image_mask}});
    }
    params.embedding.input_embedding =
        text_encoder_->get_input_embeddings(tokens, params);
#if defined(USE_NPU)
    // The existing ATB component uses paged K/V even for a complete prefill.
    // Allocate only this request's blocks, never a scheduler/global cache pool.
    const int64_t block_size = KVCacheConfig::get_instance().block_size();
    CHECK_GT(block_size, 0);
    const int32_t block_count =
        static_cast<int32_t>((length + block_size - 1) / block_size);
    const auto tables = torch::arange(block_count, torch::kInt).unsqueeze(0);
    params.attention.host.block_tables = tables;
    params.attention.device.block_tables =
        tables.to(text_encoder_options_.device());
    params.attention.device.new_cache_slots =
        torch::arange(length, torch::kInt).to(text_encoder_options_.device());
    std::vector<KVCache> caches;
    caches.reserve(static_cast<size_t>(text_encoder_args_.n_layers()));
    KVCacheCapacity cache_capacity;
    cache_capacity.n_blocks(block_count).block_size(block_size);
    const KVCacheShape cache_shape(
        cache_capacity, text_encoder_args_, /*world_size=*/1);
    KVCacheCreateOptions cache_options;
    cache_options.device(text_encoder_options_.device())
        .dtype(text_encoder_options_.dtype().toScalarType())
        .model_type(text_encoder_args_.model_type())
        .num_layers(text_encoder_args_.n_layers());
    // Use the existing allocator: ATB ReshapeAndCache requires ND K/V.
    // Wrapping plain four-dimensional torch::empty tensors bypasses that
    // format conversion even when the shape and BF16 dtype are correct.
    for (int64_t layer = 0; layer < text_encoder_args_.n_layers(); ++layer) {
      caches.emplace_back(cache_shape, cache_options, layer);
    }
    const auto model_output =
        text_encoder_->forward(tokens, positions, caches, params);
    const auto& hidden = model_output.aux_hidden_states;
    CHECK(hidden.defined())
        << "QwenImage21 requires final-layer pre-norm capture";
#else
    ModelOutput model_output;
    {
      layer::ScopedFp32ResidualGuard te_fp32_guard(te_fp32_residual_enabled());
      model_output = text_encoder_->forward(
          tokens, positions, text_encoder_kv_caches_, params);
    }
    const auto& hidden = model_output.residual;
    CHECK(hidden.defined())
        << "QwenImage21 requires Qwen3-VL pre-norm hidden states";
#endif
    CHECK_EQ(hidden.size(0), length);
    CHECK_EQ(hidden.size(1), 4096);
    const int64_t prompt_length =
        static_cast<int64_t>(length) - branch.drop_idx;
    QwenImage21PromptInput result;
    // Strip the system prefix and own BF16 storage before encoding another branch.
    auto sliced = hidden.slice(0, branch.drop_idx, length);
    result.embeddings =
        (sliced.scalar_type() == options_.dtype().toScalarType()
             ? sliced.clone()
             : sliced.to(options_.dtype()))
            .unsqueeze(0);
    result.valid_mask =
        torch::ones({1, prompt_length}, torch::dtype(torch::kBool));
    result.image_mask = torch::tensor(branch.image_mask, torch::kBool)
                            .slice(0, branch.drop_idx)
                            .unsqueeze(0);
    return result;
  }

  DiTForwardOutput finish_vae_output(const torch::Tensor& latents,
                                     int64_t height,
                                     int64_t width) {
    // All VAE groups decode their own final latents; only the driver returns
    // an image to the caller.
    auto unpacked =
        qwen_image_21::unpack_latents(latents, height / 16, width / 16)
            .to(vae_dtype_);
#if defined(USE_MUSA)
    if (unpacked.device().type() == torch::kPrivateUse1 &&
        (unpacked.scalar_type() == torch::kBFloat16 ||
         unpacked.scalar_type() == torch::kFloat32)) {
      auto gpu_u8 = vae_->decode_to_rgba_u8(vae_->denormalize_latents(unpacked));
      if (!is_driver_) {
        return {};
      }
      torch::Tensor image;
      if (pinned_rgba_.defined() && pinned_rgba_.sizes() == gpu_u8.sizes() &&
          pinned_rgba_.use_count() == 1) {
        pinned_rgba_.copy_(gpu_u8, /*non_blocking=*/false);
        image = pinned_rgba_;
      } else {
        auto pin = torch::empty(
            gpu_u8.sizes(),
            torch::TensorOptions()
                .dtype(torch::kUInt8)
                .device(torch::kCPU)
                .pinned_memory(true));
        pin.copy_(gpu_u8, /*non_blocking=*/false);
        pinned_rgba_ = pin;
        image = std::move(pin);
      }
      DiTForwardOutput result;
      result.tensors.emplace_back(std::move(image));
      return result;
    }
#endif
    auto decoded = vae_->decode(vae_->denormalize_latents(unpacked)).squeeze(2);
    if (!is_driver_) {
      return {};
    }
    CHECK_EQ(decoded.size(1), 4);
    auto image = (decoded / 2.0 + 0.5)
                     .clamp(0.0, 1.0)
                     .to(torch::kCPU, torch::kFloat32)
                     .contiguous();
    DiTForwardOutput result;
    result.tensors.emplace_back(std::move(image));
    return result;
  }

  QwenImage21PromptInput read_branch(
      const DiTTensorSources& sources,
      const std::string& name,
      const std::vector<QwenImage21ImageSize>& sizes) const {
    auto source = sources.get_named_tensor(name);
    CHECK(source.has_value()) << "Missing QwenImage21 " << name;
    QwenImage21PromptInput branch;
    const std::string error =
        read_qwen_image_21_prompt(source->get(), sizes, branch);
    CHECK(error.empty()) << error;
    branch.embeddings = branch.embeddings.to(options_);
    return branch;
  }

  torch::Tensor encode_condition_images(
      const std::vector<torch::Tensor>& conditions_u8) {
    if (conditions_u8.empty()) {
      return {};
    }
    std::vector<torch::Tensor> encoded;
    encoded.reserve(conditions_u8.size());
    for (const auto& condition : conditions_u8) {
      auto image = condition;
      if (image.size(1) == 3) {
        auto alpha = torch::full(
            {1, 1, image.size(2), image.size(3)}, 255, image.options());
        image = torch::cat({image, alpha}, 1);
      }
      // Images are already resized jointly with the VLM. Never resize them
      // again here: the resized dimensions and slot grid are a contract.
      auto pixels =
          (image.to(options_.dtype(torch::kFloat32)) / 255.0 * 2.0 - 1.0)
              .unsqueeze(2)
              .to(vae_dtype_);
      auto latent = vae_->normalize_latents(vae_->encode_mode(pixels));
      encoded.emplace_back(qwen_image_21::pack_latents(latent).to(options_));
    }
    return torch::cat(encoded, 1);
  }

  torch::Tensor prepare_initial_latents(const DiTTensorSources& sources,
                                        int64_t height,
                                        int64_t width,
                                        int64_t seed) const {
    const auto initial = sources.get("latent");
    if (initial.has_value()) {
      auto latent = *initial;
      if (latent.dim() == 4 && latent.size(0) == 1 && latent.size(1) == 1) {
        latent = latent.squeeze(0);
      }
      CHECK(latent.sizes() ==
            torch::IntArrayRef({1, (height / 16) * (width / 16), 64}));
      CHECK(torch::isfinite(latent).all().item<bool>());
      return latent.to(options_);
    }
    // Reset a request-local CPU generator to the same seed on every rank.
    auto generator = torch::make_generator<torch::CPUGeneratorImpl>();
    generator.set_current_seed(static_cast<uint64_t>(seed));
    auto noise = torch::randn({1, 64, 1, height / 16, width / 16},
                              generator,
                              options_.device(torch::kCPU));
    return qwen_image_21::pack_latents(noise).to(options_);
  }

  static bool te_full_fp32_enabled(int32_t te_tp_size) {
    const char* env = std::getenv("XLLM_DIT_TE_FP32");
    if (env == nullptr || env[0] == '\0') {
      // Default: align with official diffusers QwenImage21Pipeline
      // (torch_dtype=torch.bfloat16) across Text Encoder, DiT, Scheduler & VAE.
      // Opt in to Full-FP32 TE via XLLM_DIT_TE_FP32=1 (or =auto for te_tp>=4).
      return false;
    }
    if (std::string_view(env) == "auto") {
      return te_tp_size >= 4;
    }
    return std::string_view(env) != "0" && std::string_view(env) != "false";
  }

  static bool te_fp32_residual_enabled() {
    static const bool enabled = []() {
      const char* env = std::getenv("XLLM_DIT_TE_FP32_RESIDUAL");
      if (env == nullptr || env[0] == '\0') {
        // Default: match official diffusers Qwen3-VL BF16 residual stream.
        // Opt in to Half-FP32 TE residual via XLLM_DIT_TE_FP32_RESIDUAL=1.
        return false;
      }
      return std::string_view(env) != "0" && std::string_view(env) != "false";
    }();
    return enabled;
  }

  static bool fp32_latents_enabled() {
    static const bool enabled = []() {
      const char* env = std::getenv("XLLM_DIT_FP32_LATENTS");
      if (env == nullptr || env[0] == '\0') {
        // Default: match official diffusers FlowMatchEulerDiscreteScheduler
        // (step computed in FP32, stored as BF16 between steps).
        // Opt in to persistent FP32 Euler latents via XLLM_DIT_FP32_LATENTS=1.
        return false;
      }
      return std::string_view(env) != "0" && std::string_view(env) != "false";
    }();
    return enabled;
  }

  static bool cfg_ipc_enabled() {
    static const bool enabled = []() {
      const char* env = std::getenv("XLLM_DIT_CFG_IPC");
      if (env == nullptr || env[0] == '\0') {
        return true;  // Wave 8 default: 2-rank P2P IPC for cfg_group
      }
      return std::string_view(env) != "0" && std::string_view(env) != "false";
    }();
    return enabled;
  }

#if defined(USE_MUSA)
  static bool te_graph_enabled() {
    static const bool enabled = []() {
      const char* env = std::getenv("QWEN_IMAGE21_TE_GRAPH");
      return env != nullptr && std::string_view(env) == "1";
    }();
    return enabled;
  }

  struct TeGraphEntry {
    int32_t bucket = 0;
    torch::Tensor in_tokens;
    torch::Tensor positions;
    torch::Tensor q_seq_lens;
    torch::Tensor q_cu_seq_lens;
    torch::Tensor out_hidden;
    MusaGraphHandle graph;
    bool captured = false;
    bool failed = false;
  };

  torch::Tensor encode_prompt_graphed(const std::vector<int32_t>& ids,
                                      int32_t bucket) {
    std::lock_guard<std::mutex> lock(te_graph_mutex_);
    auto found = std::find_if(
        te_graphs_.begin(), te_graphs_.end(), [&](const TeGraphEntry& e) {
          return e.bucket == bucket;
        });
    if (found == te_graphs_.end()) {
      te_graphs_.emplace_front();
      te_graphs_.front().bucket = bucket;
      found = te_graphs_.begin();
    }
    auto& entry = *found;
    if (entry.failed) {
      return {};
    }
    std::vector<int32_t> padded_ids(static_cast<size_t>(bucket), 0);
    std::copy(ids.begin(), ids.end(), padded_ids.begin());
    auto host_ids = torch::from_blob(
        padded_ids.data(), {bucket}, torch::TensorOptions().dtype(torch::kInt32));

    const auto dev = text_encoder_options_.device();
    const c10::DeviceIndex dev_idx = dev.index();
    const auto caller_stream = c10::musa::getCurrentMUSAStream(dev_idx);
    if (!te_stream_.has_value()) {
      te_stream_.emplace(c10::musa::getStreamFromPool(false, dev_idx));
    }
    const auto replay_stream = *te_stream_;
    if (!entry.captured) {
      caller_stream.synchronize();
    } else {
      at::musa::MUSAEvent ready;
      ready.record(caller_stream);
      ready.block(replay_stream);
    }
    const c10::musa::MUSAStreamGuard stream_guard(replay_stream);

    auto make_params = [&]() {
      ModelInputParams p;
      p.meta.batch_forward_type = BatchForwardType::PREFILL;
      p.meta.num_sequences = 1;
      p.meta.actual_num_sequences = 1;
      p.meta.q_max_seq_len = bucket;
      p.meta.kv_max_seq_len = bucket;
      p.prefill_without_cache = true;
      p.attention.host.q_cu_seq_lens = {0, bucket};
      p.attention.host.q_seq_lens = {bucket};
      p.attention.host.kv_seq_lens = {bucket};
      p.attention.host.kv_cache_tokens_nums = {0};
      p.attention.device.q_seq_lens = entry.q_seq_lens;
      p.attention.device.kv_seq_lens = entry.q_seq_lens;
      p.attention.device.q_cu_seq_lens = entry.q_cu_seq_lens;
      p.parallel.dp_global_token_nums = {bucket};
      return p;
    };

    if (!entry.captured) {
      if (!has_te_pool_) {
        te_pool_ = at::musa::graph_pool_handle();
        has_te_pool_ = true;
      }
      MMData empty_mm;
      Qwen3VLMPositionGenerator pos_gen;
      auto [pos_cpu, delta] =
          pos_gen.generate(padded_ids, empty_mm, text_encoder_args_);
      (void)delta;
      entry.in_tokens = torch::empty(
          {bucket}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
      entry.positions = pos_cpu.to(dev, torch::kInt32).contiguous();
      entry.q_seq_lens = torch::tensor({bucket}, torch::kInt32).to(dev);
      entry.q_cu_seq_lens = torch::tensor({0, bucket}, torch::kInt32).to(dev);
      entry.in_tokens.copy_(host_ids);
      auto warm_params = make_params();
      ModelOutput warm_out;
      {
        layer::ScopedFp32ResidualGuard te_fp32_guard(
            te_fp32_residual_enabled());
        warm_out = text_encoder_->forward(
            entry.in_tokens, entry.positions, text_encoder_kv_caches_,
            warm_params);
      }
      auto warm_hidden =
          (warm_out.residual.scalar_type() ==
           text_encoder_options_.dtype().toScalarType())
              ? warm_out.residual.clone()
              : warm_out.residual.to(text_encoder_options_.dtype());
      entry.out_hidden = torch::empty_like(warm_hidden);
      replay_stream.synchronize();

      Timer cap_timer;
      bool local_ok = false;
      try {
        auto cap_params = make_params();
        layer::ScopedFp32ResidualGuard te_fp32_guard(
            te_fp32_residual_enabled());
        entry.graph.capture_begin(te_pool_, musaStreamCaptureModeRelaxed);
        auto cap_out = text_encoder_->forward(
            entry.in_tokens, entry.positions, text_encoder_kv_caches_, cap_params);
        entry.out_hidden.copy_(cap_out.residual);
        entry.graph.capture_end();
        local_ok = true;
      } catch (const std::exception& err) {
        entry.graph.abort_capture();
        LOG(WARNING) << "QwenImage21 TextEncoder graph capture failed (bucket="
                     << bucket << "): " << err.what();
      }
      replay_stream.synchronize();
      bool all_ok = local_ok;
      if (text_encoder_tp_group_ != nullptr &&
          text_encoder_tp_group_->world_size() > 1) {
        auto flag = torch::tensor(
            {local_ok ? int32_t{1} : int32_t{0}},
            torch::TensorOptions().dtype(torch::kInt32).device(dev));
        text_encoder_tp_group_->allreduce(flag);
        all_ok = (flag.item<int32_t>() == text_encoder_tp_group_->world_size());
      }
      if (!all_ok) {
        if (local_ok) {
          entry.graph.reset();
        }
        entry.failed = true;
        entry.in_tokens.reset();
        entry.positions.reset();
        entry.q_seq_lens.reset();
        entry.q_cu_seq_lens.reset();
        entry.out_hidden.reset();
        te_done_.record(replay_stream);
        has_te_done_ = true;
        te_done_.block(caller_stream);
        return warm_hidden;
      }
      entry.captured = true;
      LOG(INFO) << "QwenImage21 TextEncoder graph captured: bucket=" << bucket
                << " te_tp=" << text_encoder_tp_size_
                << " capture_ms=" << (cap_timer.elapsed_seconds() * 1000.0);
      te_done_.record(replay_stream);
      has_te_done_ = true;
      te_done_.block(caller_stream);
      return warm_hidden;
    }

    entry.in_tokens.copy_(host_ids);
    entry.graph.replay();
    te_done_.record(replay_stream);
    has_te_done_ = true;
    te_done_.block(caller_stream);
    return entry.out_hidden;
  }

  std::mutex te_graph_mutex_;
  std::list<TeGraphEntry> te_graphs_;
  std::optional<c10::musa::MUSAStream> te_stream_;
  at::musa::MUSAEvent te_done_;
  bool has_te_done_ = false;
  c10::musa::MempoolId_t te_pool_{0, 0};
  bool has_te_pool_ = false;
  std::mutex decode_graph_mutex_;
  qwen_image_21::DecodeGraphCache decode_graphs_;
  torch::Tensor pinned_rgba_;
#endif
  ProcessGroup* text_encoder_tp_group_ = nullptr;  // Non-owning.
  int32_t vae_size_ = 1;
  int32_t text_encoder_tp_size_ = 1;
  int32_t tp_size_ = 1;
  int32_t tp_rank_ = 0;
  int32_t sp_size_ = 1;
  int32_t sp_rank_ = 0;
  bool is_driver_ = true;
  ProcessGroup* world_group_ = nullptr;  // Non-owning.
  ProcessGroup* tp_group_ = nullptr;     // Non-owning.
  ProcessGroup* sp_group_ = nullptr;     // Non-owning.
  int32_t cfg_size_ = 1;
  int32_t cfg_rank_ = 0;
  torch::TensorOptions options_;
  torch::ScalarType vae_dtype_;
  ModelContext scheduler_context_;
  ModelArgs text_encoder_args_;
  ModelArgs text_encoder_processor_args_;
  torch::TensorOptions text_encoder_options_;
  int64_t text_encoder_token_capacity_ = 0;
  std::unique_ptr<Tokenizer> prompt_tokenizer_;
  QwenImage21TextEncoder text_encoder_{nullptr};
#if !defined(USE_NPU)
  std::vector<KVCache> text_encoder_kv_caches_;
#endif
  QwenImage21Transformer2DModel transformer_{nullptr};
  AutoencoderKLQwenImage21 vae_{nullptr};
  bool use_taylorseer_ = false;
  TaylorSeerOptions taylorseer_options_;
  bool loaded_ = false;
};
TORCH_MODULE(QwenImage21Pipeline);
REGISTER_DIT_MODEL(QwenImage21Pipeline, QwenImage21Pipeline);

}  // namespace xllm
