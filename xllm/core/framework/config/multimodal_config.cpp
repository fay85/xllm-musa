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

#include "core/framework/config/multimodal_config.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "core/common/constants.h"
#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/distributed_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/model/model_args.h"

DEFINE_bool(use_ctc,
            false,
            "Enable the CTC head of audio models whose checkpoint ships "
            "one. The server renders the CTC chat-template region "
            "(context variable use_ctc, default off) only while this is "
            "on, so a client must not emit its own CTC segment.");

DEFINE_bool(enable_return_embedding_modality_tags,
            false,
            "For embedding (VLM) workers: append per-token modality tags to "
            "full multimodal embedding outputs.");

DEFINE_int32(limit_image_per_prompt,
             8,
             "Maximum number of image per prompt. Only applicable for "
             "multimodal models.");

DEFINE_string(mm_args,
              "{}",
              "Service-level processor overrides grouped by modality as JSON. "
              "Fields are interpreted by the selected native processor. "
              "Example: '{\"image\":{\"max_pixels\":1048576}}'");

DEFINE_int32(fps_min_frames,
             4,
             "Minimum number of frames sampled from a video when sampling "
             "with fps (qwen_omni_utils FPS_MIN_FRAMES). Only applicable for "
             "Qwen omni-series multimodal models.");

DEFINE_int32(fps_max_frames,
             768,
             "Maximum number of frames sampled from a video when sampling "
             "with fps (qwen_omni_utils FPS_MAX_FRAMES). Only applicable for "
             "Qwen omni-series multimodal models.");

DEFINE_int32(video_max_token_num,
             -1,
             "Per-frame token budget for video frames; the pixel budget is "
             "video_max_token_num * (patch_size * merge_size)^2. -1 uses "
             "video_max_pixels from the model configuration.");

DEFINE_int32(
    max_vit_attention_units_per_chunk,
    0,
    "Max complete spatial ViT attention units per encoder chunk for NPU "
    "Qwen2-VL, Qwen2.5-VL, Qwen3-VL and Qwen3.5 VL (dense and MoE). Each "
    "image is one unit; videos contribute their temporal grid units. Values "
    "<= 0 disable "
    "visual attention chunking.");

DEFINE_int64(max_encoder_cache_size,
             -1,
             "Encoder HBM cache MiB per worker. 0 disables; -1 uses the "
             "E device budget after reserving the embedding send pool, and "
             "defaults to 256 MiB for other roles.");

DEFINE_int64(max_processor_cache_items,
             256,
             "Maximum number of multimodal processor results cached on the "
             "master. Capacity is counted by item. "
             "Default is 256; set to 0 to disable processor cache.");

DEFINE_bool(enable_return_mm_full_embeddings,
            false,
            "return vit and sequence embeddings for vlm models");

DEFINE_string(mm_download_headers,
              "",
              "Service-level default HTTP headers for multimodal downloads, "
              "as a JSON object. Per-request headers take precedence. "
              "Example: '{\"Authorization\":\"Bearer xxx\"}'");

DEFINE_int32(mm_download_timeout_ms,
             2000,
             "Timeout in milliseconds for each multimodal HTTP download. "
             "Must be positive.");

DEFINE_bool(
    use_audio_in_video,
    false,
    "Whether to decode both audio and video when the input is a video.");

DEFINE_string(media_io_kwargs,
              "{}",
              "JSON media input limits and I/O options.");

DEFINE_bool(enable_mm_encoder_dp,
            false,
            "Enable encoder data parallelism for multi-modal models.");

DEFINE_bool(enable_mm_encoder_profile,
            true,
            "Profile vision encoder DP and SP latencies at model startup to "
            "calibrate dynamic SP/DP switching.");

DEFINE_string(mm_encoder_parallel_mode,
              "",
              "Vision encoder parallelism mode: auto (dynamic SP/DP switch by "
              "LPT load imbalance), dp, sp, tp, or replicated. Empty uses the "
              "model default or --enable_mm_encoder_dp.");

DEFINE_double(mm_encoder_imbalance_threshold,
              1.25,
              "Fallback LPT load imbalance ratio threshold (max_rank_load / "
              "avg_load) above which uncalibrated auto encoder parallelism "
              "(--enable_mm_encoder_profile=false) switches from DP to SP.");

DEFINE_int32(mm_encoder_sp_min_patches,
             256,
             "Minimum total patch count required for auto encoder parallelism "
             "to switch from DP to SP across both profiled and heuristic "
             "selection (0 disables the small-batch guard).");

DEFINE_int64(embedding_receive_pool_size,
             0,
             "Prefill receive pool capacity in MiB (1 MiB = 1048576 bytes); "
             "zero disables reception.");

DEFINE_int64(embedding_send_pool_size,
             4096,
             "Encoder rank 0 send pool capacity in MiB. "
             "Zero sizes the pool from the encoder device memory budget. "
             "Default is 4096 MiB.");

DEFINE_int64(embedding_delivery_max_inflight_deliveries,
             4096,
             "Maximum in-flight encoder deliveries from key reservation until "
             "delivery acknowledgement.");

DEFINE_int32(
    embedding_receive_timeout_ms,
    60000,
    "Prefill receive budget in ms for one remote embedding request, "
    "from Prepare until every item is readable. Prefill owns this "
    "deadline; the Service does not provide one. It covers encoder "
    "queueing plus encoding, so it must absorb the slowest modality "
    "the deployment serves (video encodes run far longer than images).");
DEFINE_int32(embedding_control_port,
             7778,
             "Port of the embedding control brpc server. Encoders receive "
             "Accept calls and Prefill instances receive Reports.");

DEFINE_string(media_backend,
              "cpu",
              "Media operations: cpu or device. Unsupported operations and "
              "media formats fall back to CPU before device submission.");

namespace xllm {

void MultimodalConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(use_ctc);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_return_embedding_modality_tags);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(limit_image_per_prompt);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_args);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(fps_min_frames);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(fps_max_frames);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(video_max_token_num);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_vit_attention_units_per_chunk);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_encoder_cache_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(max_processor_cache_items);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_return_mm_full_embeddings);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_download_headers);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_download_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(use_audio_in_video);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(media_io_kwargs);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(media_backend);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_receive_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_send_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_control_port);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_delivery_max_inflight_deliveries);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(embedding_receive_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_mm_encoder_dp);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_mm_encoder_profile);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_encoder_parallel_mode);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_encoder_imbalance_threshold);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(mm_encoder_sp_min_patches);
}

void MultimodalConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(use_ctc);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_return_embedding_modality_tags);
  XLLM_CONFIG_ASSIGN_FROM_JSON(limit_image_per_prompt);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_args);
  XLLM_CONFIG_ASSIGN_FROM_JSON(fps_min_frames);
  XLLM_CONFIG_ASSIGN_FROM_JSON(fps_max_frames);
  XLLM_CONFIG_ASSIGN_FROM_JSON(video_max_token_num);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_vit_attention_units_per_chunk);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_encoder_cache_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(max_processor_cache_items);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_return_mm_full_embeddings);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_download_headers);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_download_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(use_audio_in_video);
  audio_max_upload_file_mb(json.value_or<int32_t>("audio_max_upload_file_mb",
                                                  audio_max_upload_file_mb()));
  audio_max_decode_duration_s(json.value_or<int32_t>(
      "audio_max_decode_duration_s", audio_max_decode_duration_s()));
  image_decode_max_pixels(json.value_or<int64_t>("image_decode_max_pixels",
                                                 image_decode_max_pixels()));
  image_decode_request_mib(json.value_or<int32_t>("image_decode_request_mib",
                                                  image_decode_request_mib()));
  image_encoded_max_mib(
      json.value_or<int32_t>("image_encoded_max_mib", image_encoded_max_mib()));
  image_encoded_request_mib(json.value_or<int32_t>(
      "image_encoded_request_mib", image_encoded_request_mib()));
  audio_encoded_max_mib(
      json.value_or<int32_t>("audio_encoded_max_mib", audio_encoded_max_mib()));
  video_encoded_max_mib(
      json.value_or<int32_t>("video_encoded_max_mib", video_encoded_max_mib()));
  media_encoded_request_mib(json.value_or<int32_t>(
      "media_encoded_request_mib", media_encoded_request_mib()));
  if (!config::is_flag_specified("media_io_kwargs")) {
    if (const auto* media = json.resolve("media_io_kwargs")) {
      CHECK(media->is_object() || media->is_string())
          << "media_io_kwargs must be a JSON object or a JSON string";
      media_io_kwargs(media->is_object() ? media->dump()
                                         : media->get<std::string>());
    }
  }
  video_decode_max_mib(
      json.value_or<int32_t>("video_decode_max_mib", video_decode_max_mib()));
  video_decode_total_mib(json.value_or<int32_t>("video_decode_total_mib",
                                                video_decode_total_mib()));
  XLLM_CONFIG_ASSIGN_FROM_JSON(media_backend);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_receive_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_send_pool_size);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_control_port);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_delivery_max_inflight_deliveries);
  XLLM_CONFIG_ASSIGN_FROM_JSON(embedding_receive_timeout_ms);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_mm_encoder_dp);
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_mm_encoder_profile);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_encoder_parallel_mode);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_encoder_imbalance_threshold);
  XLLM_CONFIG_ASSIGN_FROM_JSON(mm_encoder_sp_min_patches);
}

void MultimodalConfig::append_config_json(
    nlohmann::ordered_json& config_json) const {
  const MultimodalConfig default_config;
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, media_backend);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_receive_pool_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_send_pool_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_control_port);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_delivery_max_inflight_deliveries);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, embedding_receive_timeout_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, use_ctc);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_return_embedding_modality_tags);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, limit_image_per_prompt);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(config_json, default_config, mm_args);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, fps_min_frames);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, fps_max_frames);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, video_max_token_num);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_vit_attention_units_per_chunk);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_encoder_cache_size);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, max_processor_cache_items);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_return_mm_full_embeddings);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, mm_download_headers);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, mm_download_timeout_ms);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, use_audio_in_video);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, audio_max_upload_file_mb);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, audio_max_decode_duration_s);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_decode_max_pixels);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_decode_request_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_encoded_max_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, image_encoded_request_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, audio_encoded_max_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, video_encoded_max_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, media_encoded_request_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, media_io_kwargs);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, video_decode_max_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, video_decode_total_mib);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_mm_encoder_dp);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, enable_mm_encoder_profile);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, mm_encoder_parallel_mode);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, mm_encoder_imbalance_threshold);
  APPEND_CONFIG_JSON_VALUE_IF_NOT_DEFAULT(
      config_json, default_config, mm_encoder_sp_min_patches);
}

MultimodalConfig& MultimodalConfig::get_instance() {
  static MultimodalConfig config;
  return config;
}

void MultimodalConfig::initialize() {
  const MultimodalConfig defaults;
  audio_max_upload_file_mb(defaults.audio_max_upload_file_mb());
  audio_max_decode_duration_s(defaults.audio_max_decode_duration_s());
  video_decode_max_mib(defaults.video_decode_max_mib());
  video_decode_total_mib(defaults.video_decode_total_mib());
  image_decode_max_pixels(defaults.image_decode_max_pixels());
  image_decode_request_mib(defaults.image_decode_request_mib());
  image_encoded_max_mib(defaults.image_encoded_max_mib());
  image_encoded_request_mib(defaults.image_encoded_request_mib());
  audio_encoded_max_mib(defaults.audio_encoded_max_mib());
  video_encoded_max_mib(defaults.video_encoded_max_mib());
  media_encoded_request_mib(defaults.media_encoded_request_mib());
  from_flags();
  const auto& json_config = config::get_parsed_json_config();
  if (json_config) {
    from_json(*json_config);
  }
  image_background_ = kDefaultImageBackground;
  const auto media = nlohmann::json::parse(media_io_kwargs(), nullptr, false);
  CHECK(media.is_object()) << "media_io_kwargs must be a JSON object";
  bool has_video_decode_max =
      json_config &&
      json_config->value<int32_t>("video_decode_max_mib").has_value();
  for (const auto& [group, options] : media.items()) {
    CHECK(group == "image" || group == "audio" || group == "video" ||
          group == "request")
        << "Unsupported media_io_kwargs group: " << group;
    CHECK(options.is_object())
        << "media_io_kwargs." << group << " must be an object";
    for (const auto& [key, value] : options.items()) {
      if (group == "image" && key == "rgba_background_color") {
        CHECK(value.is_array() && value.size() == image_background_.size())
            << "rgba_background_color must contain three RGB components";
        for (size_t channel = 0; channel < image_background_.size();
             ++channel) {
          const auto& component = value[channel];
          CHECK(component.is_number_integer() && component.get<double>() >= 0 &&
                component.get<double>() <= 255)
              << "RGB components must be integers in [0, 255]";
          image_background_[channel] = component.get<uint8_t>();
        }
        continue;
      }
      CHECK(value.is_number_integer() && value.get<double>() >= 0 &&
            value.get<double>() <= std::numeric_limits<int32_t>::max())
          << "Invalid media_io_kwargs." << group << "." << key;
      const int32_t limit = value.get<int32_t>();
      if (group == "request" && key == "encoded_max_mib") {
        media_encoded_request_mib(limit);
      } else if (group == "image" && key == "encoded_max_mib") {
        image_encoded_max_mib(limit);
      } else if (group == "image" && key == "encoded_request_mib") {
        image_encoded_request_mib(limit);
      } else if (group == "image" && key == "decode_max_pixels") {
        image_decode_max_pixels(limit);
      } else if (group == "image" && key == "decode_request_mib") {
        image_decode_request_mib(limit);
      } else if (group == "audio" && key == "encoded_max_mib") {
        audio_encoded_max_mib(limit);
      } else if (group == "audio" && key == "upload_max_mib") {
        audio_max_upload_file_mb(limit);
      } else if (group == "audio" && key == "decode_max_duration_s") {
        audio_max_decode_duration_s(limit);
      } else if (group == "video" && key == "encoded_max_mib") {
        video_encoded_max_mib(limit);
      } else if (group == "video" && key == "decode_max_mib") {
        video_decode_max_mib(limit);
        has_video_decode_max = true;
      } else if (group == "video" && key == "decode_process_mib") {
        video_decode_total_mib(limit);
      } else {
        LOG(FATAL) << "Unsupported media_io_kwargs." << group << "." << key;
      }
    }
  }
  CHECK_GT(image_decode_max_pixels(), 0);
  CHECK_GT(image_decode_request_mib(), 0);
  CHECK_GT(image_encoded_max_mib(), 0);
  CHECK_GT(image_encoded_request_mib(), 0);
  CHECK_GT(audio_encoded_max_mib(), 0);
  CHECK_GT(audio_max_upload_file_mb(), 0);
  CHECK_GE(audio_max_decode_duration_s(), 0);
  CHECK_GT(video_encoded_max_mib(), 0);
  CHECK_GT(media_encoded_request_mib(), 0);
  CHECK(media_backend() == "cpu" || media_backend() == "device")
      << "media_backend must be cpu or device";
  CHECK_GT(mm_download_timeout_ms(), 0);
  if (!has_video_decode_max) {
    video_decode_max_mib(
        std::min(video_decode_max_mib(), video_decode_total_mib()));
  }
  CHECK_GT(video_decode_max_mib(), 0);
  CHECK_GE(video_decode_total_mib(), video_decode_max_mib());
  const std::string& encoder_mode = mm_encoder_parallel_mode();
  CHECK(encoder_mode.empty() || encoder_mode == "auto" ||
        encoder_mode == "dp" || encoder_mode == "sp" || encoder_mode == "tp" ||
        encoder_mode == "replicated")
      << "Unsupported mm_encoder_parallel_mode: " << encoder_mode
      << " (expected auto, dp, sp, tp, or replicated)";
  if (enable_mm_encoder_dp()) {
    CHECK(encoder_mode.empty() || encoder_mode == "dp" ||
          encoder_mode == "auto")
        << "enable_mm_encoder_dp=true conflicts with mm_encoder_parallel_mode="
        << encoder_mode;
  }
  CHECK(std::isfinite(mm_encoder_imbalance_threshold()) &&
        mm_encoder_imbalance_threshold() >= 1.0)
      << "mm_encoder_imbalance_threshold must be finite and >= 1.0, got "
      << mm_encoder_imbalance_threshold();
  CHECK_GE(mm_encoder_sp_min_patches(), 0)
      << "mm_encoder_sp_min_patches must be >= 0";
  processor_args_ = nlohmann::json::object();
  if (mm_args().empty()) {
    return;
  }
  processor_args_ = nlohmann::json::parse(mm_args(), nullptr, false);
  CHECK(!processor_args_.is_discarded()) << "mm_args must be valid JSON";
  CHECK(processor_args_.is_object())
      << "mm_args must be a JSON object, got " << processor_args_.type_name();
  for (const auto& [modality, values] : processor_args_.items()) {
    CHECK(modality == "image" || modality == "video" || modality == "audio")
        << "Unsupported mm_args modality: " << modality;
    CHECK(values.is_object()) << "mm_args." << modality << " must be an object";
  }
}

void MultimodalConfig::validate_embedding_pool_sizes(
    int64_t receive_mib,
    int64_t send_mib,
    int64_t encoder_cache_mib) {
  const auto validate_capacity = [](int64_t mib, const char* name) {
    constexpr int64_t kMaxCapacityMiB =
        std::numeric_limits<int64_t>::max() / kBytesPerMiB;
    CHECK_GE(mib, 0) << name << " must be >= 0";
    CHECK_LE(mib, kMaxCapacityMiB) << name << " exceeds int64 bytes";
  };
  validate_capacity(receive_mib, "embedding_receive_pool_size");
  validate_capacity(send_mib, "embedding_send_pool_size");
  if (encoder_cache_mib != -1) {
    validate_capacity(encoder_cache_mib, "max_encoder_cache_size");
  }
}

void MultimodalConfig::validate_vision_parallel(const ModelArgs& model_args,
                                                const std::string& model_impl,
                                                int32_t tp_size,
                                                int32_t cp_size) const {
  if (!ModelConfig::is_python_model_impl(model_impl) ||
      model_args.mm_num_hidden_layers() <= 0 ||
      (tp_size <= 1 && cp_size <= 1)) {
    return;
  }
  std::string mode = mm_encoder_parallel_mode();
  if (mode.empty() && enable_mm_encoder_dp()) {
    mode = "dp";
  }
  const int64_t heads = model_args.mm_num_attention_heads();
  const int64_t inter = model_args.mm_intermediate_size();
  if (mode == "tp" && tp_size > 1) {
    if (heads > 0) {
      CHECK_EQ(heads % tp_size, 0)
          << "mm_encoder_parallel_mode=tp requires mm_num_attention_heads ("
          << heads << ") divisible by tp_size (" << tp_size << ")";
    }
    if (inter > 0) {
      CHECK_EQ(inter % tp_size, 0)
          << "mm_encoder_parallel_mode=tp requires mm_intermediate_size ("
          << inter << ") divisible by tp_size (" << tp_size << ")";
    }
  } else if (mode == "sp" && model_args.model_type() != "kimi_k3") {
    const int32_t sp_world_size = (tp_size > 1) ? tp_size : cp_size;
    if (sp_world_size > 1 && heads > 0) {
      CHECK_EQ(heads % sp_world_size, 0)
          << "mm_encoder_parallel_mode=sp requires mm_num_attention_heads ("
          << heads << ") divisible by encoder sp world_size (" << sp_world_size
          << ")";
    }
  }
}

void MultimodalConfig::validate() const {
#ifndef USE_NPU
  CHECK(media_backend() == "cpu")
      << "media_backend=device requires a supported device backend";
#endif
  if (max_processor_cache_items() < 0) {
    LOG(FATAL) << "max_processor_cache_items must be >= 0.";
  }
  if (fps_min_frames() < 0) {
    LOG(FATAL) << "fps_min_frames must be >= 0.";
  }
  if (fps_max_frames() < 0) {
    LOG(FATAL) << "fps_max_frames must be >= 0.";
  }
  if (fps_max_frames() < fps_min_frames()) {
    LOG(FATAL) << "fps_max_frames must be greater than or equal to "
                  "fps_min_frames.";
  }
  if (video_max_token_num() == 0 || video_max_token_num() < -1) {
    LOG(FATAL) << "video_max_token_num must be -1 or greater than 0.";
  }
  if (audio_max_upload_file_mb() <= 0) {
    LOG(FATAL) << "audio_max_upload_file_mb must be positive.";
  }
  if (audio_max_decode_duration_s() < 0) {
    LOG(FATAL) << "audio_max_decode_duration_s must be >= 0 (0 disables the "
                  "limit).";
  }

  const DisaggPDConfig& disagg_pd_config = DisaggPDConfig::get_instance();
  const bool is_encoder = disagg_pd_config.instance_role() == "ENCODER";
  const bool receives_embeddings = embedding_receive_pool_size() > 0;
  if (!is_encoder && !receives_embeddings) {
    return;
  }
  const int32_t control_port = embedding_control_port();
  CHECK(control_port > 0 && control_port <= 65535)
      << "embedding_control_port must be in [1, 65535]";
  const ServiceConfig& service_config = ServiceConfig::get_instance();
  CHECK_NE(control_port, service_config.port())
      << "embedding_control_port must differ from the API port";
  CHECK_NE(control_port, disagg_pd_config.transfer_listen_port())
      << "embedding_control_port must differ from transfer_listen_port";
  if (receives_embeddings && disagg_pd_config.enable_disagg_pd()) {
    CHECK_NE(control_port, disagg_pd_config.disagg_pd_port())
        << "embedding_control_port must differ from disagg_pd_port";
  }
  if (receives_embeddings ||
      DistributedConfig::get_instance().enable_service_routing()) {
    const std::string& host = service_config.host();
    CHECK(!host.empty() && host != "0.0.0.0" && host != "::" &&
          host != "[::]" && host != "*")
        << "Embedding control requires a dialable host. "
           "Set --host to an address reachable by peer instances.";
  }
}

const nlohmann::json& MultimodalConfig::processor_args(
    const std::string& modality) const {
  static const nlohmann::json kEmptyArgs = nlohmann::json::object();
  const auto found = processor_args_.find(modality);
  return found == processor_args_.end() ? kEmptyArgs : *found;
}

}  // namespace xllm
