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

#include "kernels/musa/piecewise_capture_hooks.h"
#endif

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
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
      !dsv4_musa_value_trace_layer_selected(layer_id) || !tensor.defined() ||
      tensor.numel() == 0 || tensor.device().is_cpu()) {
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
    const char* env = std::getenv("XLLM_DSV4_MUSA_HC_PREFILL_BF16_GEMM");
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
bool dsv4_musa_piecewise_graph_hc_workspace_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_PIECEWISE_GRAPH_HC_WORKSPACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

int64_t dsv4_musa_piecewise_graph_hc_max_tokens() {
  static const int64_t max_tokens = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_PIECEWISE_GRAPH_HC_MAX_TOKENS");
    if (env == nullptr || env[0] == '\0') {
      return int64_t{4};
    }
    char* end = nullptr;
    const long long parsed = std::strtoll(env, &end, 10);
    return end != env && *end == '\0' && parsed > 0
               ? static_cast<int64_t>(parsed)
               : int64_t{4};
  }();
  return max_tokens;
}

constexpr size_t kDecodeProfileBoundaryCount = 7;

struct DecodeProfileConfig {
  bool enabled = false;
  bool decode_enabled = false;
  bool prefill_enabled = false;
  bool all_layers = true;
  int64_t steps = 1;
  int64_t prefill_min_tokens = 1;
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
    cfg.prefill_enabled = env_enabled("XLLM_DSV4_MUSA_PROFILE_LAYER_PREFILL");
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

    if (const char* min_tokens_env = std::getenv(
            "XLLM_DSV4_MUSA_PROFILE_LAYER_PREFILL_MIN_TOKENS")) {
      char* end = nullptr;
      const long long parsed = std::strtoll(min_tokens_env, &end, 10);
      if (end != min_tokens_env && *end == '\0' && parsed > 0) {
        cfg.prefill_min_tokens = parsed;
      }
    }

    const char* layers_env =
        std::getenv("XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS");
    if (layers_env == nullptr || std::string(layers_env).empty() ||
        std::string(layers_env) == "all" || std::string(layers_env) == "ALL") {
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
            << " device=" << device_id << " layer=" << layer_id
            << " sample=" << state.emitted << " total_ms=" << total_ms
            << " attn_prep_ms=" << attn_prep_ms
            << " attention_ms=" << attention_ms
            << " ffn_prep_ms=" << ffn_prep_ms << " gate_ms=" << gate_ms
            << " moe_ms=" << moe_ms << " ffn_post_ms=" << ffn_post_ms;
  if (state.ffn_prep_detail_recorded == state.ffn_prep_detail_events.size()) {
    const auto detail_elapsed_ms = [&state](size_t begin, size_t end) {
      float value = 0.0f;
      const musaError_t status =
          musaEventElapsedTime(&value,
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
      (is_prefill && x.size(0) < cfg.prefill_min_tokens) ||
      !dsv4_musa_decode_profile_layer_selected(layer_id)) {
    return nullptr;
  }

  // Querying an event while the mapped MUSA stream is under Graph capture is
  // forbidden by the runtime. The diagnostic warmup flushes its pending
  // sample before capture; keep the captured production forward free of host
  // event queries even if a caller requests more than one profile step.
  if (::xllm::kernel::deepseek_v4_profile_stream_is_capturing()) {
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
      const musaError_t sync_status =
          musaEventSynchronize(state->events.back());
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
  if (value == "1" || value == "true" || value == "TRUE" || value == "all" ||
      value == "ALL") {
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
    LOG(INFO) << "[DSV4_MUSA_TRACE] layer=" << layer_id << " stage=" << stage
              << " shape=" << tensor.sizes()
              << " dtype=" << tensor.scalar_type()
              << " device=" << tensor.device();
  } else {
    LOG(INFO) << "[DSV4_MUSA_TRACE] layer=" << layer_id << " stage=" << stage;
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
        DSAttention(
            args, quant_args, prefill_parallel_args, options, layer_id));
  }
#endif
  attn_norm_ = register_module(
      "attn_norm", RMSNorm(hidden_size, args.rms_norm_eps(), options));
  ffn_norm_ = register_module(
      "ffn_norm", RMSNorm(hidden_size, args.rms_norm_eps(), options));
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  moe_mlp_ = register_module(
      "ffn", DeepseekV4MoE(args, quant_args, parallel_args, options, layer_id));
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
  if (dsv4_musa_piecewise_graph_hc_workspace_enabled()) {
    // The bs=1 decode graph is the performance-critical bucket.  Prepare its
    // HC storage while weights are loaded because TorchMUSA cannot allocate a
    // tensor after stream capture has begun.  Larger eager/piecewise buckets
    // retain the existing on-demand path below.
    constexpr int64_t graph_tokens = 1;
    const int64_t hidden_size = attn_norm_->weight().numel();
    auto& workspace = hc_graph_workspaces_[graph_tokens];
    workspace.output = torch::empty({graph_tokens, hidden_size},
                                    attn_norm_->weight().options());
    workspace.post =
        torch::empty({graph_tokens, hc_mult_}, hc_attn_scale_.options());
    workspace.comb = torch::empty({graph_tokens, hc_mult_, hc_mult_},
                                  hc_attn_scale_.options());
    workspace.post_output = torch::empty({graph_tokens, hc_mult_, hidden_size},
                                         attn_norm_->weight().options());
    workspace.norm_output = torch::empty({graph_tokens, hidden_size},
                                         attn_norm_->weight().options());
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
  // A prefix-cache hit resumes as CHUNKED_PREFILL because its query rows are
  // only the uncached suffix.  It is still a prefill-shaped forward: keep the
  // BF16 HC weights and prefill profiling instead of falling through to the
  // FP32 decode HC path.  The latter costs two large FP32 projections per
  // layer and made a 1.4K-token cache hit slower than the 2.5K cold prefill.
  const bool is_prefill_like =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;
  auto* decode_profile =
      begin_decode_profile(layer_id_, x, is_prefill_like);
#else
  const bool is_prefill_like =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;
#endif
  trace_layer_stage(layer_id_, "enter", x);
  auto residual_attn = x;
  bool attn_hc_output_is_normalized = false;
  const auto& attn_hc_fn =
      is_prefill_like && hc_attn_fn_prefill_.defined()
          ? hc_attn_fn_prefill_
          : hc_attn_fn_;
  auto [attn_input, post_attn, comb_attn] =
      hc_pre(x,
             attn_hc_fn,
             is_prefill_like ? hc_attn_fn_ : attn_hc_fn,
             hc_attn_scale_,
             hc_attn_base_,
             attn_norm_->weight(),
             &attn_hc_output_is_normalized);
  trace_layer_stage(layer_id_, "after_attn_hc_pre", attn_input);
  trace_dsv4_musa_value(layer_id_, "after_attn_hc_pre", attn_input);
  maybe_sync_layer_stage(layer_id_, "after_attn_hc_pre", attn_input);
  if (!attn_hc_output_is_normalized) {
    std::optional<torch::Tensor> graph_norm_output = std::nullopt;
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
    if (dsv4_musa_piecewise_graph_hc_workspace_enabled() &&
        attn_input.dim() == 2 && attn_input.size(0) > 0 &&
        attn_input.size(0) <= dsv4_musa_piecewise_graph_hc_max_tokens()) {
      auto workspace_it = hc_graph_workspaces_.find(attn_input.size(0));
      CHECK(workspace_it != hc_graph_workspaces_.end() &&
            workspace_it->second.norm_output.defined())
          << "piecewise Graph attention RMSNorm workspace is missing";
      graph_norm_output = workspace_it->second.norm_output;
    }
#endif
    attn_input = std::get<0>(
        attn_norm_->forward(attn_input, std::nullopt, graph_norm_output));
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
  } else if (!is_prefill_like && prefill_attention_ &&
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
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  if (::xllm::runtime::musa::is_piecewise_capture_active() &&
      !::xllm::runtime::musa::piecewise_moe_only_enabled()) {
    // TorchMUSA 2.7 rejects output allocation by ATen linear/mm while a
    // stream is capturing. DSAttention still contains several such
    // projections even though its custom decode kernels are capture-safe.
    // Run the complete attention+TP collective eagerly and copy its result
    // into the stable tensor consumed by the following graph segment.
    ::xllm::runtime::musa::end_piecewise_capture_segment();
    std::tie(attn_output, attn_lse) =
        active_attention->forward(dsa,
                                  attn_input,
                                  kv_cache,
                                  kv_state,
                                  attn_metadata.is_prefill,
                                  attn_metadata.is_chunked_prefill,
                                  compress_metadata);
    auto stable_attention = active_attention;
    auto* stable_dsa = &dsa;
    auto stable_input = attn_input;
    auto* stable_kv_cache = &kv_cache;
    auto stable_kv_state = kv_state;
    const bool stable_is_prefill = attn_metadata.is_prefill;
    const bool stable_is_chunked_prefill = attn_metadata.is_chunked_prefill;
    auto stable_compress_metadata = compress_metadata;
    auto stable_output = attn_output;
    const std::optional<dsv4_musa_sp::DeepseekV4SPContext> stable_sp_context =
        sequence_parallel_context_ != nullptr
            ? std::make_optional(*sequence_parallel_context_)
            : std::nullopt;
    ::xllm::runtime::musa::register_piecewise_eager_runner(
        [stable_attention,
         stable_dsa,
         stable_input,
         stable_kv_cache,
         stable_kv_state,
         stable_is_prefill,
         stable_is_chunked_prefill,
         stable_compress_metadata,
         stable_output,
         stable_sp_context]() mutable {
          // Model::forward owns the original SP context on its stack and
          // clears the decoder-layer pointer after capture. Keep a value copy
          // in this long-lived runner so replicated prefill attention never
          // observes a dangling context during graph replay.
          stable_attention->set_sequence_parallel_context(
              stable_sp_context.has_value() ? &stable_sp_context.value()
                                            : nullptr);
          auto [replay_output, replay_lse] =
              stable_attention->forward(*stable_dsa,
                                        stable_input,
                                        *stable_kv_cache,
                                        stable_kv_state,
                                        stable_is_prefill,
                                        stable_is_chunked_prefill,
                                        stable_compress_metadata);
          (void)replay_lse;
          CHECK_EQ(replay_output.sizes(), stable_output.sizes())
              << "DSAttention eager graph runner changed output shape";
          stable_output.copy_(replay_output);
        });
    ::xllm::runtime::musa::synchronize_piecewise_capture_eager_work();
    ::xllm::runtime::musa::begin_piecewise_capture_segment();
    LOG_FIRST_N(INFO, 1)
        << "DeepSeek V4 attention piecewise eager runner active";
  } else
#endif
  {
    std::tie(attn_output, attn_lse) =
        active_attention->forward(dsa,
                                  attn_input,
                                  kv_cache,
                                  kv_state,
                                  attn_metadata.is_prefill,
                                  attn_metadata.is_chunked_prefill,
                                  compress_metadata);
  }
  (void)attn_lse;
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  if (sequence_parallel_context_ != nullptr &&
      attn_output.size(0) == sequence_parallel_context_->local_valid_tokens) {
    attn_output =
        dsv4_musa_sp::pad_local(attn_output, *sequence_parallel_context_);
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
      is_prefill_like && hc_ffn_fn_prefill_.defined()
          ? hc_ffn_fn_prefill_
          : hc_ffn_fn_;
  auto [ffn_input, post_ffn, comb_ffn] =
      hc_pre(x,
             ffn_hc_fn,
             is_prefill_like ? hc_ffn_fn_ : ffn_hc_fn,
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
    std::optional<torch::Tensor> graph_norm_output = std::nullopt;
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
    if (dsv4_musa_piecewise_graph_hc_workspace_enabled() &&
        ffn_input.dim() == 2 && ffn_input.size(0) > 0 &&
        ffn_input.size(0) <= dsv4_musa_piecewise_graph_hc_max_tokens()) {
      auto workspace_it = hc_graph_workspaces_.find(ffn_input.size(0));
      CHECK(workspace_it != hc_graph_workspaces_.end() &&
            workspace_it->second.norm_output.defined())
          << "piecewise Graph FFN RMSNorm workspace is missing";
      graph_norm_output = workspace_it->second.norm_output;
    }
#endif
    ffn_input = std::get<0>(
        ffn_norm_->forward(ffn_input, std::nullopt, graph_norm_output));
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

  // EP1 shards every expert's intermediate dimension across the TP group and
  // DeepseekV4MoE finishes with a TP all-reduce.  A token-sharded tensor is
  // not a valid input to that collective: rank r would reduce its local token
  // rows with different token rows from every other rank.  Keep attention and
  // the token-wise HC work sequence-parallel, but restore the global token
  // order around TP-MoE. The opt-in reduce-scatter path reduces the TP partial
  // sums directly back into rank-major local token rows; the control retains
  // the established full all-reduce followed by a local view.
  const bool sp_globalize_tp_moe =
      sequence_parallel_context_ != nullptr &&
      ffn_input.size(0) == sequence_parallel_context_->local_tokens;
  const bool sp_tp_moe_reduce_scatter =
      sp_globalize_tp_moe &&
      env_enabled("XLLM_DSV4_MUSA_SP_TP_MOE_REDUCE_SCATTER") &&
      !::xllm::runtime::musa::is_piecewise_capture_active();
  const bool sp_local_gate_overlap =
      sp_globalize_tp_moe &&
      env_enabled("XLLM_DSV4_MUSA_SP_LOCAL_GATE_OVERLAP") &&
      !::xllm::runtime::musa::is_piecewise_capture_active();
  dsv4_musa_sp::GatherGlobalAsync sp_ffn_gather;
  if (sp_globalize_tp_moe) {
    if (sp_local_gate_overlap) {
      sp_ffn_gather = dsv4_musa_sp::launch_gather_global(
          ffn_input, *sequence_parallel_context_);
    } else {
      ffn_input =
          dsv4_musa_sp::gather_global(ffn_input, *sequence_parallel_context_);
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_SP_TP_MOE] gathered global token rows before "
             "TP-sharded MoE";
    }
  }

  torch::Tensor sp_tp_moe_rs_output_buffer;
  if (sp_tp_moe_reduce_scatter &&
      env_enabled("XLLM_DSV4_MUSA_SP_TP_MOE_RS_DIRECT_OUTPUT")) {
    const int64_t padded_global_tokens =
        sequence_parallel_context_->local_tokens *
        sequence_parallel_context_->world_size;
    auto& workspace = sequence_parallel_context_->tp_moe_rs_output_workspace;
    const std::vector<int64_t> expected_shape = {padded_global_tokens,
                                                 ffn_input.size(-1)};
    if (!workspace.defined() ||
        workspace.sizes() != torch::IntArrayRef(expected_shape) ||
        workspace.device() != ffn_input.device() ||
        workspace.scalar_type() != ffn_input.scalar_type()) {
      workspace = torch::empty(expected_shape, ffn_input.options());
    }
    sp_tp_moe_rs_output_buffer = workspace;
  }

  auto ffn_input_2d = ffn_input.reshape({-1, ffn_input.size(-1)});
  std::optional<torch::Tensor> gate_input_ids = std::nullopt;
  if (input_ids.has_value() && input_ids.value().defined()) {
    auto flat_input_ids =
        input_ids.value().reshape({-1}).to(ffn_input.device());
    if (sp_globalize_tp_moe && !sp_local_gate_overlap &&
        flat_input_ids.size(0) == sequence_parallel_context_->local_tokens) {
      if (env_enabled("XLLM_DSV4_MUSA_SP_REUSE_GLOBAL_INPUT_IDS") &&
          sequence_parallel_context_->global_input_ids.defined() &&
          sequence_parallel_context_->global_input_ids.numel() ==
              sequence_parallel_context_->total_tokens) {
        flat_input_ids =
            sequence_parallel_context_->global_input_ids.reshape({-1});
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MUSA_SP_INPUT_IDS] reused model-owned global ids";
      } else {
        flat_input_ids = dsv4_musa_sp::gather_global(
            flat_input_ids, *sequence_parallel_context_);
      }
    }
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
  bool ran_piecewise_gate_moe = false;
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  if (::xllm::runtime::musa::is_piecewise_capture_active() &&
      !::xllm::runtime::musa::piecewise_moe_only_enabled()) {
    // The decode Gate GEMV and fused TopK both allocate their outputs through
    // ATen, which TorchMUSA 2.7 rejects while a stream is capturing. MegaMoE
    // immediately following the Gate is already an eager-only EP collective.
    // Treat the complete Gate+MoE region as one runner instead of creating an
    // empty graph segment between two eager regions.
    ::xllm::runtime::musa::end_piecewise_capture_segment();
    auto [topk_weights, topk_ids] =
        gate_->forward(ffn_input_2d, gate_input_ids);
    trace_layer_stage(layer_id_, "after_gate", topk_ids);
    maybe_sync_layer_stage(layer_id_, "after_gate", topk_ids);
    record_decode_profile_boundary(decode_profile, 4, profile_device_id);
    trace_layer_stage(layer_id_, "before_moe", ffn_input);
    auto moe_output = moe_mlp_->forward_with_selected_experts(
        ffn_input, topk_weights, topk_ids, input_params);
    trace_layer_stage(layer_id_, "after_moe", moe_output);
    trace_dsv4_musa_value(layer_id_, "after_moe", moe_output);
    maybe_sync_layer_stage(layer_id_, "after_moe", moe_output);
    record_decode_profile_boundary(decode_profile, 5, profile_device_id);

    auto stable_gate = gate_;
    auto stable_moe = moe_mlp_;
    auto stable_ffn_input = ffn_input;
    auto stable_ffn_input_2d = ffn_input_2d;
    auto stable_gate_input_ids = gate_input_ids;
    auto stable_input_params = input_params;
    auto stable_moe_output = moe_output;
    ::xllm::runtime::musa::register_piecewise_eager_runner(
        [stable_gate,
         stable_moe,
         stable_ffn_input,
         stable_ffn_input_2d,
         stable_gate_input_ids,
         stable_input_params,
         stable_moe_output]() mutable {
          auto [replay_topk_weights, replay_topk_ids] =
              stable_gate->forward(stable_ffn_input_2d, stable_gate_input_ids);
          auto replay_output =
              stable_moe->forward_with_selected_experts(stable_ffn_input,
                                                        replay_topk_weights,
                                                        replay_topk_ids,
                                                        stable_input_params);
          CHECK(replay_output.defined())
              << "Gate+MoE eager graph runner returned undefined output";
          CHECK_EQ(replay_output.sizes(), stable_moe_output.sizes())
              << "Gate+MoE eager graph runner changed output shape";
          stable_moe_output.copy_(replay_output);
        });
    ::xllm::runtime::musa::synchronize_piecewise_capture_eager_work();
    ::xllm::runtime::musa::begin_piecewise_capture_segment();
    ffn_input = moe_output;
    ran_piecewise_gate_moe = true;
    LOG_FIRST_N(INFO, 1)
        << "DeepSeek V4 Gate+MoE piecewise eager runner active";
  }
#endif
  if (!ran_piecewise_gate_moe) {
    auto [topk_weights, topk_ids] =
        gate_->forward(ffn_input_2d, gate_input_ids);
    if (sp_local_gate_overlap) {
      ffn_input = dsv4_musa_sp::finish_gather_global(
          std::move(sp_ffn_gather), *sequence_parallel_context_);
      ffn_input_2d = ffn_input.reshape({-1, ffn_input.size(-1)});
      CHECK_EQ(topk_weights.scalar_type(), torch::kFloat32)
          << "packed SP routing expects FP32 weights";
      CHECK_EQ(topk_ids.scalar_type(), torch::kInt32)
          << "packed SP routing expects int32 ids";
      CHECK_EQ(topk_weights.sizes(), topk_ids.sizes());
      const int64_t route_width = topk_weights.size(-1);
      auto packed_local_routes =
          torch::cat({topk_weights.contiguous(),
                      topk_ids.contiguous().view(torch::kFloat32)},
                     /*dim=*/-1);
      auto packed_global_routes = dsv4_musa_sp::gather_global(
          packed_local_routes, *sequence_parallel_context_);
      topk_weights = packed_global_routes
                         .slice(/*dim=*/-1,
                                /*start=*/0,
                                /*end=*/route_width)
                         .contiguous();
      topk_ids = packed_global_routes
                     .slice(/*dim=*/-1,
                            /*start=*/route_width,
                            /*end=*/2 * route_width)
                     .contiguous()
                     .view(torch::kInt32);
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_SP_LOCAL_GATE] overlapped hidden all-gather with "
             "local-token gate and gathered packed routes";
    }
    trace_layer_stage(layer_id_, "after_gate", topk_ids);
    maybe_sync_layer_stage(layer_id_, "after_gate", topk_ids);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
    record_decode_profile_boundary(decode_profile, 4, profile_device_id);
#endif
    trace_layer_stage(layer_id_, "before_moe", ffn_input);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
    if (::xllm::runtime::musa::is_piecewise_capture_active() &&
        ::xllm::runtime::musa::piecewise_whole_moe_runner_enabled()) {
      // Gate/TopK are graph-safe in the narrow EP8 configuration.  End the
      // segment after them and run the complete MoE eagerly so routed and
      // shared experts may overlap entirely inside this runner.  In
      // particular, no event from an uncaptured stream is consumed by a
      // captured graph, which MUSA ThreadLocal capture rejects.
      ::xllm::runtime::musa::end_piecewise_capture_segment();
      auto moe_output = moe_mlp_->forward_with_selected_experts(
          ffn_input, topk_weights, topk_ids, input_params);
      auto stable_moe = moe_mlp_;
      auto stable_ffn_input = ffn_input;
      auto stable_topk_weights = topk_weights;
      auto stable_topk_ids = topk_ids;
      auto stable_input_params = input_params;
      auto stable_moe_output = moe_output;
      ::xllm::runtime::musa::register_piecewise_eager_runner(
          [stable_moe,
           stable_ffn_input,
           stable_topk_weights,
           stable_topk_ids,
           stable_input_params,
           stable_moe_output]() mutable {
            auto replay_output =
                stable_moe->forward_with_selected_experts(stable_ffn_input,
                                                          stable_topk_weights,
                                                          stable_topk_ids,
                                                          stable_input_params);
            CHECK(replay_output.defined())
                << "whole-MoE eager graph runner returned undefined output";
            CHECK_EQ(replay_output.sizes(), stable_moe_output.sizes())
                << "whole-MoE eager graph runner changed output shape";
            stable_moe_output.copy_(replay_output);
          });
      ::xllm::runtime::musa::synchronize_piecewise_capture_eager_work();
      ::xllm::runtime::musa::begin_piecewise_capture_segment();
      ffn_input = moe_output;
      LOG_FIRST_N(INFO, 1)
          << "DeepSeek V4 whole-MoE piecewise eager runner active";
    } else {
      ffn_input =
          moe_mlp_->forward_with_selected_experts(ffn_input,
                                                  topk_weights,
                                                  topk_ids,
                                                  input_params,
                                                  sp_tp_moe_reduce_scatter,
                                                  sp_tp_moe_rs_output_buffer);
    }
#else
    ffn_input = moe_mlp_->forward_with_selected_experts(
        ffn_input, topk_weights, topk_ids, input_params);
#endif
    trace_layer_stage(layer_id_, "after_moe", ffn_input);
    trace_dsv4_musa_value(layer_id_, "after_moe", ffn_input);
    maybe_sync_layer_stage(layer_id_, "after_moe", ffn_input);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
    record_decode_profile_boundary(decode_profile, 5, profile_device_id);
#endif
  }
  if (sp_globalize_tp_moe) {
    if (sp_tp_moe_reduce_scatter) {
      const int64_t padded_global_tokens =
          sequence_parallel_context_->local_tokens *
          sequence_parallel_context_->world_size;
      auto reduce_input =
          sp_tp_moe_rs_output_buffer.defined() &&
                  ffn_input.data_ptr() == sp_tp_moe_rs_output_buffer.data_ptr()
              ? sp_tp_moe_rs_output_buffer
          : ffn_input.size(0) == padded_global_tokens
              ? ffn_input.contiguous()
              : dsv4_musa_sp::pad_local_piecewise_safe(ffn_input,
                                                       padded_global_tokens);
      auto output_shape = reduce_input.sizes().vec();
      output_shape[0] = sequence_parallel_context_->local_tokens;
      auto reduced_local = torch::empty(output_shape, reduce_input.options());
      sequence_parallel_context_->process_group->reduce_scatter(reduce_input,
                                                                reduced_local);
      ffn_input = reduced_local;
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_SP_TP_MOE_RS] reduced TP partial MoE output "
             "directly to the local token shard";
      if (sp_tp_moe_rs_output_buffer.defined()) {
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MUSA_SP_TP_MOE_RS_DIRECT] fused restore wrote the "
               "padded collective input without a full-tensor copy";
      }
    } else {
      ffn_input =
          dsv4_musa_sp::local_shard(ffn_input, *sequence_parallel_context_);
    }
  }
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
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  const int64_t graph_tokens =
      x.dim() == 3 && x.size(1) == hc_mult_ && x.size(2) > 0 ? x.size(0) : 0;
  if (dsv4_musa_piecewise_graph_hc_workspace_enabled() && graph_tokens > 0 &&
      graph_tokens <= dsv4_musa_piecewise_graph_hc_max_tokens()) {
    auto [it, inserted] =
        hc_graph_workspaces_.try_emplace(graph_tokens, HcGraphWorkspace{});
    auto& workspace = it->second;
    if (inserted || !workspace.output.defined()) {
      workspace.output = torch::empty({graph_tokens, x.size(2)}, x.options());
      workspace.post =
          torch::empty({graph_tokens, hc_mult_}, hc_scale.options());
      workspace.comb =
          torch::empty({graph_tokens, hc_mult_, hc_mult_}, hc_scale.options());
      workspace.post_output = torch::empty_like(x);
      workspace.norm_output =
          torch::empty({graph_tokens, x.size(2)}, x.options());
    }
    params.output = workspace.output;
    params.post = workspace.post;
    params.comb = workspace.comb;
  }
#endif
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
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  torch::Tensor graph_post_output;
  const int64_t graph_tokens =
      residual.dim() == 3 && residual.size(1) == hc_mult_ ? residual.size(0)
                                                          : 0;
  if (dsv4_musa_piecewise_graph_hc_workspace_enabled() && graph_tokens > 0 &&
      graph_tokens <= dsv4_musa_piecewise_graph_hc_max_tokens()) {
    auto it = hc_graph_workspaces_.find(graph_tokens);
    CHECK(it != hc_graph_workspaces_.end() && it->second.post_output.defined())
        << "piecewise Graph HC post workspace was not prepared by hc_pre";
    graph_post_output = it->second.post_output;
  }
#endif
  if (x.dim() == 2 && residual.dim() == 3 && post.dim() == 2 &&
      comb.dim() == 3) {
    params.x = x.unsqueeze(0);
    params.residual = residual.unsqueeze(0);
    params.post = post.unsqueeze(0);
    params.comb = comb.unsqueeze(0);
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
    if (graph_post_output.defined()) {
      // kernel::hc_post flattens the wrapper dimension before calling the
      // fused kernel, so its optional output must match the flattened
      // [tokens, hc_mult, hidden] residual rather than the temporary 4-D view.
      params.output = graph_post_output;
    }
#endif
    return kernel::hc_post(params).squeeze(0);
  }

  params.x = x;
  params.residual = residual;
  params.post = post;
  params.comb = comb;
#if defined(XLLM_TORCH_MUSA) || defined(USE_MUSA)
  if (graph_post_output.defined()) {
    params.output = graph_post_output;
  }
#endif
  return kernel::hc_post(params);
}

}  // namespace layer
}  // namespace xllm
