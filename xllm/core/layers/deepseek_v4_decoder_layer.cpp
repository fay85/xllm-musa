/* Copyright 2025 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "deepseek_v4_decoder_layer.h"

#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
#include <c10/musa/MUSAGuard.h>
#include <cuda_runtime_api.h>
#include <musa_runtime_api.h>
#endif

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernels/ops_api.h"
namespace xllm {
namespace layer {
namespace {

bool dsv4_musa_trace_enabled() {
  static const bool enabled = []() {
    const char* layer_env = std::getenv("XLLM_DSV4_MUSA_LAYER_TRACE");
    if (layer_env != nullptr && std::string(layer_env) != "0" &&
        std::string(layer_env) != "false" &&
        std::string(layer_env) != "FALSE") {
      return true;
    }
    const char* env = std::getenv("XLLM_DSV4_MUSA_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_value_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_TRACE_VALUES");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_value_trace_layer_selected(int32_t layer_id) {
  if (layer_id != 0) {
    return false;
  }
  const char* env = std::getenv("XLLM_DSV4_MUSA_TRACE_VALUES_LAYERS");
  return env == nullptr || std::string(env).empty() ||
         std::string(env) == "0" || std::string(env) == "all" ||
         std::string(env) == "ALL";
}

void trace_dsv4_musa_value(int32_t layer_id,
                           const char* stage,
                           const torch::Tensor& tensor) {
  if (!dsv4_musa_value_trace_enabled() ||
      !dsv4_musa_value_trace_layer_selected(layer_id) ||
      !tensor.defined() || tensor.numel() == 0 || tensor.device().is_cpu()) {
    return;
  }
  auto value = tensor.detach().to(torch::kFloat32);
  auto finite = torch::isfinite(value);
  const auto finite_count = finite.sum().item<int64_t>();
  const auto total_count = value.numel();
  const auto min_value = value.amin().item<float>();
  const auto max_value = value.amax().item<float>();
  const auto abs_max = value.abs().amax().item<float>();
  const auto mean_value = value.mean().item<float>();
  LOG(INFO) << "[DSV4_MUSA_VALUE] layer=" << layer_id << " stage=" << stage
            << " shape=" << tensor.sizes() << " dtype=" << tensor.scalar_type()
            << " finite=" << finite_count << "/" << total_count
            << " min=" << min_value << " max=" << max_value
            << " abs_max=" << abs_max << " mean=" << mean_value;
}

bool dsv4_musa_hc_prefill_bf16_gemm_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_HC_PREFILL_BF16_GEMM");
    if (env == nullptr || std::string(env).empty()) {
      // FP32 HC prefill was the largest 2.5K prefill stage on MUSA.  Keeping a
      // persistent BF16 copy of the 24x16384 projection weight moves the GEMM
      // to the native BF16 path and has passed the 2.5K + 1.5K ordered-count
      // accuracy gate.  Preserve the existing explicit opt-out for A/B.
      return true;
    }
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
constexpr size_t kDecodeProfileBoundaryCount = 7;

struct DecodeProfileConfig {
  bool enabled = false;
  bool decode_enabled = false;
  bool prefill_enabled = false;
  bool all_layers = true;
  int64_t steps = 1;
  std::vector<int32_t> layers;
};

struct DecodeProfileState {
  DecodeProfileState() {
    for (auto& event : events) {
      const musaError_t status =
          musaEventCreateWithFlags(&event, musaEventDefault);
      CHECK_EQ(status, musaSuccess)
          << "Failed to create DeepSeek-V4 decode profile event: "
          << musaGetErrorString(status);
    }
    for (auto& event : ffn_prep_detail_events) {
      const musaError_t status =
          musaEventCreateWithFlags(&event, musaEventDefault);
      CHECK_EQ(status, musaSuccess)
          << "Failed to create DeepSeek-V4 FFN-prep detail profile event: "
          << musaGetErrorString(status);
    }
  }

  std::array<musaEvent_t, kDecodeProfileBoundaryCount> events{};
  std::array<musaEvent_t, 4> ffn_prep_detail_events{};
  size_t ffn_prep_detail_recorded = 0;
  bool pending = false;
  bool synchronous = false;
  bool is_prefill = false;
  int32_t layer_id = -1;
  int64_t recorded = 0;
  int64_t emitted = 0;
};

bool env_enabled(const char* name) {
  const char* env = std::getenv(name);
  return env != nullptr && std::string(env) != "0" &&
         std::string(env) != "false" && std::string(env) != "FALSE";
}

bool dsv4_musa_replicated_decode_attention_enabled() {
  // XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8 is the established gate for the
  // TP-sharded eight-head MODEL1 kernel. Reusing it for replicated 64-head
  // attention changed the execution topology and caused a long-decode token
  // duplication followed by a subsequent-request hang. Keep replicated h64
  // disabled until it has an independent, fully validated model-level gate.
  return false;
}

const DecodeProfileConfig& dsv4_musa_decode_profile_config() {
  static const DecodeProfileConfig config = []() {
    DecodeProfileConfig cfg;
    cfg.decode_enabled = env_enabled("XLLM_DSV4_MUSA_PROFILE_DECODE");
    cfg.prefill_enabled =
        env_enabled("XLLM_DSV4_MUSA_PROFILE_LAYER_PREFILL");
    cfg.enabled = cfg.decode_enabled || cfg.prefill_enabled;
    if (!cfg.enabled) {
      return cfg;
    }

    if (const char* steps_env =
            std::getenv("XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS")) {
      char* end = nullptr;
      const long parsed = std::strtol(steps_env, &end, 10);
      if (end != steps_env && *end == '\0' && parsed > 0) {
        cfg.steps = parsed;
      }
    }

    const char* layers_env =
        std::getenv("XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS");
    if (layers_env == nullptr || std::string(layers_env).empty() ||
        std::string(layers_env) == "all" ||
        std::string(layers_env) == "ALL") {
      return cfg;
    }

    cfg.all_layers = false;
    const std::string value(layers_env);
    size_t start = 0;
    while (start < value.size()) {
      const size_t end_pos = value.find(',', start);
      const std::string item = value.substr(
          start,
          end_pos == std::string::npos ? std::string::npos : end_pos - start);
      char* parse_end = nullptr;
      const long parsed = std::strtol(item.c_str(), &parse_end, 10);
      if (parse_end != item.c_str() && *parse_end == '\0' && parsed >= 0) {
        cfg.layers.push_back(static_cast<int32_t>(parsed));
      }
      if (end_pos == std::string::npos) {
        break;
      }
      start = end_pos + 1;
    }
    return cfg;
  }();
  return config;
}

bool dsv4_musa_decode_profile_layer_selected(int32_t layer_id) {
  const auto& cfg = dsv4_musa_decode_profile_config();
  return cfg.all_layers ||
         std::find(cfg.layers.begin(), cfg.layers.end(), layer_id) !=
             cfg.layers.end();
}

void emit_decode_profile(int32_t layer_id,
                         int32_t device_id,
                         DecodeProfileState& state) {
  const auto elapsed_ms = [&state](size_t begin, size_t end) {
    float value = 0.0f;
    const musaError_t status =
        musaEventElapsedTime(&value, state.events[begin], state.events[end]);
    CHECK_EQ(status, musaSuccess)
        << "Failed to read DeepSeek-V4 decode profile event: "
        << musaGetErrorString(status);
    return value;
  };
  const float attn_prep_ms = elapsed_ms(0, 1);
  const float attention_ms = elapsed_ms(1, 2);
  const float ffn_prep_ms = elapsed_ms(2, 3);
  const float gate_ms = elapsed_ms(3, 4);
  const float moe_ms = elapsed_ms(4, 5);
  const float ffn_post_ms = elapsed_ms(5, 6);
  const float total_ms = elapsed_ms(0, 6);
  LOG(INFO) << (state.is_prefill ? "[DSV4_MUSA_PREFILL_LAYER_PROFILE]"
                                      : "[DSV4_MUSA_PROFILE]")
            << " device=" << device_id
            << " layer=" << layer_id << " sample=" << state.emitted
            << " total_ms=" << total_ms
            << " attn_prep_ms=" << attn_prep_ms
            << " attention_ms=" << attention_ms
            << " ffn_prep_ms=" << ffn_prep_ms << " gate_ms=" << gate_ms
            << " moe_ms=" << moe_ms << " ffn_post_ms=" << ffn_post_ms;
  if (state.ffn_prep_detail_recorded ==
      state.ffn_prep_detail_events.size()) {
    const auto detail_elapsed_ms = [&state](size_t begin, size_t end) {
      float value = 0.0f;
      const musaError_t status = musaEventElapsedTime(
          &value,
          state.ffn_prep_detail_events[begin],
          state.ffn_prep_detail_events[end]);
      CHECK_EQ(status, musaSuccess)
          << "Failed to read DeepSeek-V4 FFN-prep detail event: "
          << musaGetErrorString(status);
      return value;
    };
    LOG(INFO) << "[DSV4_MUSA_FFN_PREP_DETAIL_PROFILE] mode="
              << (state.is_prefill ? "prefill" : "decode")
              << " device=" << device_id << " layer=" << layer_id
              << " sample=" << state.emitted
              << " total_ms=" << detail_elapsed_ms(0, 3)
              << " attn_hc_post_ms=" << detail_elapsed_ms(0, 1)
              << " ffn_hc_pre_ms=" << detail_elapsed_ms(1, 2)
              << " ffn_norm_ms=" << detail_elapsed_ms(2, 3);
  }
  ++state.emitted;
}

DecodeProfileState* begin_decode_profile(int32_t layer_id,
                                         const torch::Tensor& x,
                                         bool is_prefill) {
  const auto& cfg = dsv4_musa_decode_profile_config();
  if (!cfg.enabled || (is_prefill && !cfg.prefill_enabled) ||
      (!is_prefill && !cfg.decode_enabled) || !x.defined() || x.dim() == 0 ||
      !dsv4_musa_decode_profile_layer_selected(layer_id)) {
    return nullptr;
  }

  thread_local std::unordered_map<int32_t, std::unique_ptr<DecodeProfileState>>
      states;
  auto& state_ptr = states[layer_id];
  if (!state_ptr) {
    state_ptr = std::make_unique<DecodeProfileState>();
  }
  auto& state = *state_ptr;
  // Prefill used to synchronize the final event inside every selected layer.
  // That serialized rank arrival and made the profile request itself much
  // slower than normal inference.  Keep both prefill and decode asynchronous:
  // the next request through this layer queries and emits the completed sample.
  // MAX_CONCURRENT_REQUESTS=1 is the validated DeepSeek serving mode, so the
  // single pending sample cannot be overwritten by another in-flight request.
  state.synchronous = false;
  state.is_prefill = is_prefill;
  state.layer_id = layer_id;
  const int32_t device_id = x.device().index();
  if (state.pending) {
    const musaError_t query_status = musaEventQuery(state.events.back());
    if (query_status == musaSuccess) {
      emit_decode_profile(layer_id, device_id, state);
      state.pending = false;
    } else if (query_status == musaErrorNotReady) {
      (void)musaGetLastError();
    } else {
      CHECK_EQ(query_status, musaSuccess)
          << "Failed to query DeepSeek-V4 decode profile event: "
          << musaGetErrorString(query_status);
    }
  }
  if (state.pending || state.recorded >= cfg.steps) {
    return nullptr;
  }

  // xLLM's MUSA custom kernels are compiled through musamapping and launch on
  // c10::cuda's mapped current stream.  Record diagnostic events on that same
  // stream; c10::musa's native stream registry can select a different stream
  // in the service runtime and then the profile no longer brackets the work it
  // claims to measure.
  ::xllm::kernel::deepseek_v4_record_profile_event(
      reinterpret_cast<uintptr_t>(state.events[0]));
  state.ffn_prep_detail_recorded = 0;
  ++state.recorded;
  return &state;
}

void record_ffn_prep_detail_boundary(DecodeProfileState* state,
                                     size_t boundary) {
  if (state == nullptr || boundary != state->ffn_prep_detail_recorded ||
      boundary >= state->ffn_prep_detail_events.size()) {
    return;
  }
  ::xllm::kernel::deepseek_v4_record_profile_event(
      reinterpret_cast<uintptr_t>(state->ffn_prep_detail_events[boundary]));
  ++state->ffn_prep_detail_recorded;
}

void record_decode_profile_boundary(DecodeProfileState* state,
                                    size_t boundary,
                                    int32_t device_id) {
  if (state == nullptr) {
    return;
  }
  CHECK_LT(boundary, kDecodeProfileBoundaryCount);
  ::xllm::kernel::deepseek_v4_record_profile_event(
      reinterpret_cast<uintptr_t>(state->events[boundary]));
  if (boundary + 1 == kDecodeProfileBoundaryCount) {
    if (state->synchronous) {
      const musaError_t sync_status = musaEventSynchronize(state->events.back());
      CHECK_EQ(sync_status, musaSuccess)
          << "Failed to synchronize DeepSeek-V4 prefill layer profile event: "
          << musaGetErrorString(sync_status);
      emit_decode_profile(state->layer_id, device_id, *state);
      state->pending = false;
    } else {
      state->pending = true;
    }
  }
}

struct LayerStageSyncConfig {
  bool enabled = false;
  bool all = false;
  std::vector<std::string> stages;
};

LayerStageSyncConfig parse_layer_stage_config(const char* env_name) {
  LayerStageSyncConfig cfg;
  const char* env = std::getenv(env_name);
  if (env == nullptr || std::string(env).empty()) {
    return cfg;
  }
  const std::string value(env);
  if (value == "0" || value == "false" || value == "FALSE") {
    return cfg;
  }
  cfg.enabled = true;
  if (value == "1" || value == "true" || value == "TRUE" ||
      value == "all" || value == "ALL") {
    cfg.all = true;
    return cfg;
  }
  size_t start = 0;
  while (start < value.size()) {
    const size_t end = value.find(',', start);
    std::string item = value.substr(
        start, end == std::string::npos ? std::string::npos : end - start);
    const size_t first = item.find_first_not_of(" \t\n\r");
    const size_t last = item.find_last_not_of(" \t\n\r");
    if (first != std::string::npos && last != std::string::npos) {
      cfg.stages.push_back(item.substr(first, last - first + 1));
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return cfg;
}

bool layer_stage_selected(const LayerStageSyncConfig& cfg, const char* stage) {
  if (!cfg.enabled) {
    return false;
  }
  if (cfg.all) {
    return true;
  }
  return std::find(cfg.stages.begin(), cfg.stages.end(), std::string(stage)) !=
         cfg.stages.end();
}

LayerStageSyncConfig dsv4_musa_layer_stage_sync_config() {
  static const LayerStageSyncConfig config = []() {
    return parse_layer_stage_config("XLLM_DSV4_MUSA_SYNC_LAYER_STAGES");
  }();
  return config;
}

LayerStageSyncConfig dsv4_musa_layer_stage_trace_config() {
  static const LayerStageSyncConfig config = []() {
    return parse_layer_stage_config("XLLM_DSV4_MUSA_TRACE_LAYER_STAGES");
  }();
  return config;
}

bool dsv4_musa_sync_layer_stage_selected(const char* stage) {
  const auto& cfg = dsv4_musa_layer_stage_sync_config();
  return layer_stage_selected(cfg, stage);
}

bool dsv4_musa_trace_layer_stage_selected(const char* stage) {
  const auto& cfg = dsv4_musa_layer_stage_trace_config();
  return layer_stage_selected(cfg, stage);
}

bool dsv4_musa_sync_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_SYNC_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

void maybe_sync_layer_stage(int32_t layer_id,
                            const char* stage,
                            const torch::Tensor& tensor) {
  if (dsv4_musa_trace_layer_stage_selected(stage)) {
    LOG(INFO) << "[DSV4_MUSA_TRACE_STAGE] decoder layer=" << layer_id
              << " stage=" << stage
              << (tensor.defined() ? " defined" : " undefined");
  }
  if (!dsv4_musa_sync_layer_stage_selected(stage)) {
    return;
  }
  if (!tensor.defined()) {
    return;
  }
  (void)tensor;
  c10::musa::MUSAGuard device_guard(tensor.device().index());
  if (dsv4_musa_sync_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_SYNC] decoder layer=" << layer_id
              << " stage=" << stage << " begin";
  }
  const musaError_t status = musaDeviceSynchronize();
  CHECK_EQ(status, musaSuccess)
      << "DeepSeek-V4 MUSA layer sync failed after layer " << layer_id
      << " stage " << stage << ": " << musaGetErrorString(status);
  if (dsv4_musa_sync_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_SYNC] decoder layer=" << layer_id
              << " stage=" << stage << " end";
  }
}
#else
void maybe_sync_layer_stage(int32_t, const char*, const torch::Tensor&) {}
#endif

void trace_layer_stage(int32_t layer_id,
                       const std::string& stage,
                       const torch::Tensor& tensor = torch::Tensor()) {
  if (!dsv4_musa_trace_enabled()) {
    return;
  }
  if (tensor.defined()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] layer=" << layer_id
              << " stage=" << stage << " shape=" << tensor.sizes()
              << " dtype=" << tensor.scalar_type()
              << " device=" << tensor.device();
  } else {
    LOG(INFO) << "[DSV4_MUSA_TRACE] layer=" << layer_id
              << " stage=" << stage;
  }
}

}  // namespace

DeepseekV4DecoderLayerImpl::DeepseekV4DecoderLayerImpl(
    const ModelContext& context,
    int32_t layer_id) {
  const auto& args = context.get_model_args();
  const auto& quant_args = context.get_quant_args();
  const auto& parallel_args = context.get_parallel_args();
  const auto& options = context.get_tensor_options();

  int64_t hidden_size = args.hidden_size();

  hc_mult_ = args.hc_mult();
  hc_sinkhorn_iters_ = args.hc_sinkhorn_iters();
  layer_id_ = layer_id;
  hc_eps_ = static_cast<double>(args.hc_eps());
  norm_eps_ = static_cast<double>(args.rms_norm_eps());

  attention_ = register_module("attn", DSAttention(context, layer_id));
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  if (ParallelConfig::get_instance().enable_prefill_sp()) {
    CHECK(parallel_args.single_rank_group_ != nullptr)
        << "DeepSeek-V4 prefill sequence parallel requires a single-rank "
           "process group for replicated attention";
    ParallelArgs prefill_parallel_args = parallel_args;
    prefill_parallel_args.tp_group_ = parallel_args.single_rank_group_;
    prefill_attention_ = register_module(
        "prefill_attn",
        DSAttention(args,
                    quant_args,
                    prefill_parallel_args,
                    options,
                    layer_id));
  }
#endif
  attn_norm_ = register_module(
      "attn_norm", RMSNorm(hidden_size, args.rms_norm_eps(), options));
  ffn_norm_ = register_module(
      "ffn_norm", RMSNorm(hidden_size, args.rms_norm_eps(), options));
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  moe_mlp_ = register_module(
      "ffn",
      DeepseekV4MoE(args, quant_args, parallel_args, options, layer_id));
#else
  FusedMoEArgs moe_args;
  moe_args.is_gated = true;
  // DeepseekV4 drives expert routing through its own DeepseekV4Gate and only
  // calls forward_with_selected_experts().  The FusedMoE internal gate_ is
  // therefore never used; skip loading its weights to avoid redundant memory
  // allocation and a duplicate copy of the router weight matrix.
  moe_args.skip_gate_load = true;
  moe_mlp_ = register_module(
      "ffn", FusedMoE(args, moe_args, quant_args, parallel_args, options));
#endif
  // Register as "gate" to match Python's mlp.gate module path.
  gate_ = register_module("gate", DeepseekV4Gate(context, layer_id));

  const int64_t mix_hc = (2 + hc_mult_) * hc_mult_;
  const int64_t hc_dim = hc_mult_ * hidden_size;
  auto hc_options = options.dtype(torch::kFloat32);
  hc_attn_fn_ = register_parameter("hc_attn_fn",
                                   torch::empty({mix_hc, hc_dim}, hc_options),
                                   /*requires_grad=*/false);
  hc_ffn_fn_ = register_parameter("hc_ffn_fn",
                                  torch::empty({mix_hc, hc_dim}, hc_options),
                                  /*requires_grad=*/false);
  hc_attn_base_ = register_parameter("hc_attn_base",
                                     torch::empty({mix_hc}, hc_options),
                                     /*requires_grad=*/false);
  hc_ffn_base_ = register_parameter("hc_ffn_base",
                                    torch::empty({mix_hc}, hc_options),
                                    /*requires_grad=*/false);
  hc_attn_scale_ = register_parameter("hc_attn_scale",
                                      torch::empty({3}, hc_options),
                                      /*requires_grad=*/false);
  hc_ffn_scale_ = register_parameter("hc_ffn_scale",
                                     torch::empty({3}, hc_options),
                                     /*requires_grad=*/false);
}

void DeepseekV4DecoderLayerImpl::load_state_dict(const StateDict& state_dict) {
  auto attn_state = state_dict.get_dict_with_prefix("attn.");
  if (attn_state.size() == 0) {
    attn_state = state_dict.get_dict_with_prefix("self_attn.");
  }
  if (attn_state.size() > 0) {
    attention_->load_state_dict(attn_state);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
    if (prefill_attention_) {
      prefill_attention_->load_state_dict(attn_state);
    }
#endif
  }

  auto attn_norm_state = state_dict.get_dict_with_prefix("attn_norm.");
  if (attn_norm_state.size() == 0) {
    attn_norm_state = state_dict.get_dict_with_prefix("input_layernorm.");
  }
  if (attn_norm_state.size() > 0) {
    attn_norm_->load_state_dict(attn_norm_state);
  }

  auto ffn_norm_state = state_dict.get_dict_with_prefix("ffn_norm.");
  if (ffn_norm_state.size() == 0) {
    ffn_norm_state =
        state_dict.get_dict_with_prefix("post_attention_layernorm.");
  }
  if (ffn_norm_state.size() > 0) {
    ffn_norm_->load_state_dict(ffn_norm_state);
  }

  auto ffn_state = state_dict.get_dict_with_prefix("ffn.");
  if (ffn_state.size() == 0) {
    ffn_state = state_dict.get_dict_with_prefix("mlp.");
  }
  if (ffn_state.size() > 0) {
    auto gate_state = ffn_state.get_dict_with_prefix("gate.");
    if (gate_state.size() == 0) {
      gate_state = state_dict.get_dict_with_prefix("gate.");
    }
    if (gate_state.size() > 0) {
      gate_->load_state_dict(gate_state);
    }
    moe_mlp_->load_state_dict(ffn_state);
  }

  LOAD_WEIGHT(hc_attn_fn);
  LOAD_WEIGHT(hc_ffn_fn);
  LOAD_WEIGHT(hc_attn_base);
  LOAD_WEIGHT(hc_ffn_base);
  LOAD_WEIGHT(hc_attn_scale);
  LOAD_WEIGHT(hc_ffn_scale);

#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  if (dsv4_musa_hc_prefill_bf16_gemm_enabled()) {
    const auto prefill_dtype = attn_norm_->weight().scalar_type();
    hc_attn_fn_prefill_ = hc_attn_fn_.to(prefill_dtype).contiguous();
    hc_ffn_fn_prefill_ = hc_ffn_fn_.to(prefill_dtype).contiguous();
  }
#endif
}

void DeepseekV4DecoderLayerImpl::verify_loaded_weights() const {}

torch::Tensor DeepseekV4DecoderLayerImpl::forward(
    torch::Tensor& x,
    std::optional<torch::Tensor>& residual,
    torch::Tensor& positions,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    const std::optional<torch::Tensor>& input_ids) {
  (void)positions;

  residual = std::nullopt;

  CHECK(attn_metadata.dsa_metadata)
      << "DeepseekV4DecoderLayer requires DSA metadata for DSAttention path.";

#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  const int32_t profile_device_id = x.device().index();
  auto* decode_profile =
      begin_decode_profile(layer_id_, x, attn_metadata.is_prefill);
#endif
  trace_layer_stage(layer_id_, "enter", x);
  auto residual_attn = x;
  bool attn_hc_output_is_normalized = false;
  const auto& attn_hc_fn =
      attn_metadata.is_prefill && hc_attn_fn_prefill_.defined()
          ? hc_attn_fn_prefill_
          : hc_attn_fn_;
  auto [attn_input, post_attn, comb_attn] =
      hc_pre(x,
             attn_hc_fn,
             attn_metadata.is_prefill ? hc_attn_fn_ : attn_hc_fn,
             hc_attn_scale_,
             hc_attn_base_,
             attn_norm_->weight(),
             &attn_hc_output_is_normalized);
  trace_layer_stage(layer_id_, "after_attn_hc_pre", attn_input);
  trace_dsv4_musa_value(layer_id_, "after_attn_hc_pre", attn_input);
  maybe_sync_layer_stage(layer_id_, "after_attn_hc_pre", attn_input);
  if (!attn_hc_output_is_normalized) {
    attn_input = std::get<0>(attn_norm_->forward(attn_input));
  }
  trace_layer_stage(layer_id_, "after_attn_norm", attn_input);
  trace_dsv4_musa_value(layer_id_, "after_attn_norm", attn_input);
  maybe_sync_layer_stage(layer_id_, "after_attn_norm", attn_input);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_decode_profile_boundary(decode_profile, 1, profile_device_id);
#endif

  auto& dsa = *(attn_metadata.dsa_metadata);
  const auto compress_metadata = std::make_tuple(
      dsa.c1_metadata, dsa.c4_metadata, dsa.c128_metadata, dsa.qli_metadata);
  KVState kv_state{kv_cache.get_swa_cache(),
                   kv_cache.get_compress_kv_state(),
                   kv_cache.get_compress_score_state(),
                   kv_cache.get_compress_index_kv_state(),
                   kv_cache.get_compress_index_score_state()};
  trace_layer_stage(layer_id_, "before_attention", attn_input);
  torch::Tensor attn_output;
  std::optional<torch::Tensor> attn_lse;
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  DSAttention active_attention = attention_;
  if (sequence_parallel_context_ != nullptr) {
    CHECK(prefill_attention_)
        << "DeepSeek-V4 SP context requires replicated prefill attention";
    prefill_attention_->set_sequence_parallel_context(
        sequence_parallel_context_);
    active_attention = prefill_attention_;
  } else if (!attn_metadata.is_prefill && prefill_attention_ &&
             dsv4_musa_replicated_decode_attention_enabled()) {
    // SGLang's MUSA decode replicates all 64 attention heads on each EP rank.
    // Use the same already-loaded module here; its h64 MODEL1 AOT removes the
    // attention TP all-reduce while MoE remains EP8.
    active_attention = prefill_attention_;
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_REPLICATED_DECODE] using full-head h64 MODEL1 attention";
  }
#else
  DSAttention active_attention = attention_;
#endif
  // Keep attention inside the piecewise graph. The normal decode-graph path
  // already captures this exact attention/TP-allreduce sequence correctly;
  // moving the whole module to eager created 43 extra graph boundaries per
  // token. Piecewise isolation is now limited to MegaMoE/EP, whose AOT data
  // plane contains the capture-sensitive rank-arrival waits.
  std::tie(attn_output, attn_lse) =
      active_attention->forward(dsa,
                                attn_input,
                                kv_cache,
                                kv_state,
                                attn_metadata.is_prefill,
                                attn_metadata.is_chunked_prefill,
                                compress_metadata);
  (void)attn_lse;
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  if (sequence_parallel_context_ != nullptr &&
      attn_output.size(0) == sequence_parallel_context_->local_valid_tokens) {
    attn_output = dsv4_musa_sp::pad_local(
        attn_output, *sequence_parallel_context_);
  }
#endif
  trace_layer_stage(layer_id_, "after_attention", attn_output);
  trace_dsv4_musa_value(layer_id_, "after_attention", attn_output);
  maybe_sync_layer_stage(layer_id_, "after_attention", attn_output);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_decode_profile_boundary(decode_profile, 2, profile_device_id);
  record_ffn_prep_detail_boundary(decode_profile, 0);
#endif
  attn_input = attn_output;
  x = hc_post(attn_input, residual_attn, post_attn, comb_attn);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_ffn_prep_detail_boundary(decode_profile, 1);
#endif
  trace_layer_stage(layer_id_, "after_attn_hc_post", x);
  trace_dsv4_musa_value(layer_id_, "after_attn_hc_post", x);
  maybe_sync_layer_stage(layer_id_, "after_attn_hc_post", x);

  auto residual_ffn = x;
  bool ffn_hc_output_is_normalized = false;
  const auto& ffn_hc_fn =
      attn_metadata.is_prefill && hc_ffn_fn_prefill_.defined()
          ? hc_ffn_fn_prefill_
          : hc_ffn_fn_;
  auto [ffn_input, post_ffn, comb_ffn] =
      hc_pre(x,
             ffn_hc_fn,
             attn_metadata.is_prefill ? hc_ffn_fn_ : ffn_hc_fn,
             hc_ffn_scale_,
             hc_ffn_base_,
             ffn_norm_->weight(),
             &ffn_hc_output_is_normalized);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_ffn_prep_detail_boundary(decode_profile, 2);
#endif
  trace_layer_stage(layer_id_, "after_ffn_hc_pre", ffn_input);
  trace_dsv4_musa_value(layer_id_, "after_ffn_hc_pre", ffn_input);
  maybe_sync_layer_stage(layer_id_, "after_ffn_hc_pre", ffn_input);
  if (!ffn_hc_output_is_normalized) {
    ffn_input = std::get<0>(ffn_norm_->forward(ffn_input));
  }
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_ffn_prep_detail_boundary(decode_profile, 3);
#endif
  trace_layer_stage(layer_id_, "after_ffn_norm", ffn_input);
  trace_dsv4_musa_value(layer_id_, "after_ffn_norm", ffn_input);
  maybe_sync_layer_stage(layer_id_, "after_ffn_norm", ffn_input);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_decode_profile_boundary(decode_profile, 3, profile_device_id);
#endif

  auto ffn_input_2d = ffn_input.reshape({-1, ffn_input.size(-1)});
  std::optional<torch::Tensor> gate_input_ids = std::nullopt;
  if (input_ids.has_value() && input_ids.value().defined()) {
    auto flat_input_ids =
        input_ids.value().reshape({-1}).to(ffn_input.device());
    const int64_t token_count = flat_input_ids.size(0);
    const int64_t hidden_rows = ffn_input_2d.size(0);
    if (token_count == hidden_rows) {
      gate_input_ids = flat_input_ids;
    } else if (token_count > 0 && hidden_rows % token_count == 0) {
      const int64_t repeat_factor = hidden_rows / token_count;
      gate_input_ids = flat_input_ids.unsqueeze(1)
                           .repeat({1, repeat_factor})
                           .reshape({hidden_rows});
    }
  }
  if (gate_->is_hash_layer()) {
    CHECK(gate_input_ids.has_value())
        << "DeepseekV4 hash gate requires input_ids for routing";
  }
  trace_layer_stage(layer_id_, "before_gate", ffn_input_2d);
  auto [topk_weights, topk_ids] = gate_->forward(ffn_input_2d, gate_input_ids);
  trace_layer_stage(layer_id_, "after_gate", topk_ids);
  maybe_sync_layer_stage(layer_id_, "after_gate", topk_ids);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_decode_profile_boundary(decode_profile, 4, profile_device_id);
#endif
  trace_layer_stage(layer_id_, "before_moe", ffn_input);
  ffn_input = moe_mlp_->forward_with_selected_experts(
      ffn_input, topk_weights, topk_ids, input_params);
  trace_layer_stage(layer_id_, "after_moe", ffn_input);
  trace_dsv4_musa_value(layer_id_, "after_moe", ffn_input);
  maybe_sync_layer_stage(layer_id_, "after_moe", ffn_input);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_decode_profile_boundary(decode_profile, 5, profile_device_id);
#endif
  x = hc_post(ffn_input, residual_ffn, post_ffn, comb_ffn);
  trace_layer_stage(layer_id_, "after_ffn_hc_post", x);
  trace_dsv4_musa_value(layer_id_, "after_ffn_hc_post", x);
  maybe_sync_layer_stage(layer_id_, "after_ffn_hc_post", x);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  record_decode_profile_boundary(decode_profile, 6, profile_device_id);
#endif

  return x;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
DeepseekV4DecoderLayerImpl::hc_pre(const torch::Tensor& x,
                                   const torch::Tensor& hc_fn,
                                   const torch::Tensor& hc_fn_fp32,
                                   const torch::Tensor& hc_scale,
                                   const torch::Tensor& hc_base,
                                   const torch::Tensor& norm_weight,
                                   bool* output_is_normalized) {
  kernel::HcPreParams params;
  params.x = x;
  params.hc_fn = hc_fn;
  params.hc_fn_fp32 = hc_fn_fp32;
  params.hc_scale = hc_scale;
  params.hc_base = hc_base;
  params.norm_weight = norm_weight;
  params.hc_mult = hc_mult_;
  params.hc_sinkhorn_iters = hc_sinkhorn_iters_;
  params.norm_eps = norm_eps_;
  params.hc_eps = hc_eps_;
  auto output = kernel::hc_pre(params);
  if (output_is_normalized != nullptr) {
    *output_is_normalized = params.output_is_normalized;
  }
  return output;
}

torch::Tensor DeepseekV4DecoderLayerImpl::hc_post(const torch::Tensor& x,
                                                  const torch::Tensor& residual,
                                                  const torch::Tensor& post,
                                                  const torch::Tensor& comb) {
  kernel::HcPostParams params;
  if (x.dim() == 2 && residual.dim() == 3 && post.dim() == 2 &&
      comb.dim() == 3) {
    params.x = x.unsqueeze(0);
    params.residual = residual.unsqueeze(0);
    params.post = post.unsqueeze(0);
    params.comb = comb.unsqueeze(0);
    return kernel::hc_post(params).squeeze(0);
  }

  params.x = x;
  params.residual = residual;
  params.post = post;
  params.comb = comb;
  return kernel::hc_post(params);
}

}  // namespace layer
}  // namespace xllm
