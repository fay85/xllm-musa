/* Copyright 2025-2026 The xLLM Authors.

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

#include "deepseek_v4_attention.h"

#include <c10/musa/MUSAGuard.h>
#include <cuda_runtime_api.h>
#include <glog/logging.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "framework/parallel_state/parallel_state.h"
#include "kernels/cuda/deepseek_v4_fp8_roundtrip.h"
#include "kernels/cuda/deepseek_v4_rope.h"
#include "kernels/ops_api.h"

// The CUDA kernel library is compiled through the MUSA CUDA-compat path, but
// cuda_ops_api.h itself includes native CUDA runtime types and cannot be
// included by this MUSA host translation unit.
#if defined(XLLM_TORCH_MUSA)
namespace xllm::kernel::musa {
#else
namespace xllm::kernel::cuda {
#endif
void rms_norm(torch::Tensor output,
              torch::Tensor input,
              torch::Tensor weight,
              double eps);
}  // namespace xllm::kernel::{musa,cuda}

namespace xllm {
namespace layer {
namespace {

std::vector<int64_t> tensor_to_i64_vector(const torch::Tensor& tensor) {
  std::vector<int64_t> values;
  if (!tensor.defined() || tensor.numel() == 0) {
    return values;
  }
  auto cpu = tensor.to(torch::kCPU).to(torch::kLong).contiguous().view({-1});
  values.reserve(static_cast<size_t>(cpu.numel()));
  for (int64_t i = 0; i < cpu.numel(); ++i) {
    values.push_back(cpu[i].item<int64_t>());
  }
  return values;
}

int64_t effective_compress_ratio(int64_t ratio) {
  return ratio <= 1 ? 1 : ratio;
}

bool dsv4_musa_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_prefill_compressor_overlap_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PREFILL_COMPRESSOR_OVERLAP");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_sp_packed_compressor_gather_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_SP_PACKED_COMPRESSOR_GATHER");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_sp_fused_compressor_projection_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_SP_FUSED_COMPRESSOR_PROJECTION");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_decode_q_kv_overlap_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_DECODE_Q_KV_OVERLAP");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_qkv_a_decode_views_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_QKV_A_DECODE_VIEWS");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_flashmla_fuse_sink_wo_a_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FLASHMLA_FUSE_SINK_WO_A");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

struct DecodeQKvOverlapState {
  explicit DecodeQKvOverlapState(int32_t device_id)
      : q_stream(
            c10::musa::getStreamFromPool(/*isHighPriority=*/false, device_id)) {
    CHECK_EQ(musaEventCreateWithFlags(&input_ready, musaEventDisableTiming),
             musaSuccess);
    CHECK_EQ(musaEventCreateWithFlags(&q_ready, musaEventDisableTiming),
             musaSuccess);
  }

  c10::musa::MUSAStream q_stream;
  musaEvent_t input_ready = nullptr;
  musaEvent_t q_ready = nullptr;
};

DecodeQKvOverlapState* get_decode_q_kv_overlap_state(int32_t device_id) {
  // One worker thread owns each device. Keep process-lifetime events alive so
  // shutdown cannot destroy them after the MUSA context has already exited.
  thread_local auto* states =
      new std::unordered_map<int32_t, std::unique_ptr<DecodeQKvOverlapState>>();
  auto& state = (*states)[device_id];
  if (!state) {
    state = std::make_unique<DecodeQKvOverlapState>(device_id);
  }
  return state.get();
}

struct PrefillCompressorOverlapState {
  explicit PrefillCompressorOverlapState(int32_t device_id)
      : stream(
            c10::musa::getStreamFromPool(/*isHighPriority=*/false, device_id)) {
    CHECK_EQ(musaEventCreateWithFlags(&input_ready, musaEventDisableTiming),
             musaSuccess);
    CHECK_EQ(musaEventCreateWithFlags(&indexer_ready, musaEventDisableTiming),
             musaSuccess);
  }

  c10::musa::MUSAStream stream;
  musaEvent_t input_ready = nullptr;
  musaEvent_t indexer_ready = nullptr;
};

PrefillCompressorOverlapState* get_prefill_compressor_overlap_state(
    int32_t device_id) {
  // The worker owns one execution thread per device. Leak the process-lifetime
  // events intentionally so shutdown never destroys them after the MUSA
  // context has already gone away.
  thread_local auto* states =
      new std::unordered_map<int32_t,
                             std::unique_ptr<PrefillCompressorOverlapState>>();
  auto& state = (*states)[device_id];
  if (!state) {
    state = std::make_unique<PrefillCompressorOverlapState>(device_id);
  }
  return state.get();
}

constexpr size_t kPrefillProfileBoundaryCount = 7;

struct PrefillProfileState {
  PrefillProfileState() {
    for (auto& event : events) {
      const musaError_t status =
          musaEventCreateWithFlags(&event, musaEventDefault);
      CHECK_EQ(status, musaSuccess)
          << "Failed to create DeepSeek-V4 prefill profile event: "
          << musaGetErrorString(status);
    }
    for (auto& event : attention_detail_events) {
      const musaError_t status =
          musaEventCreateWithFlags(&event, musaEventDefault);
      CHECK_EQ(status, musaSuccess)
          << "Failed to create DeepSeek-V4 detailed attention profile event: "
          << musaGetErrorString(status);
    }
    for (auto& event : indexer_detail_events) {
      const musaError_t status =
          musaEventCreateWithFlags(&event, musaEventDefault);
      CHECK_EQ(status, musaSuccess)
          << "Failed to create DeepSeek-V4 detailed indexer profile event: "
          << musaGetErrorString(status);
    }
  }

  std::array<musaEvent_t, kPrefillProfileBoundaryCount> events{};
  std::array<musaEvent_t, 7> attention_detail_events{};
  std::array<musaEvent_t, 7> indexer_detail_events{};
  size_t attention_detail_recorded = 0;
  size_t indexer_detail_recorded = 0;
  bool pending = false;
  int64_t recorded = 0;
  int64_t emitted = 0;
  int64_t decode_steps_seen = 0;
  int64_t pending_tokens = 0;
  int64_t pending_compress_ratio = 0;
};

// The indexer helper is a member function declared in the public header, so
// keep the diagnostic-only profile plumbing local to this translation unit
// rather than exposing PrefillProfileState in the class ABI.  A worker owns
// one execution thread per device and build_indexer_topk is synchronous with
// respect to host submission, making a thread-local active state sufficient.
thread_local PrefillProfileState* g_active_indexer_profile_state = nullptr;

int64_t dsv4_musa_attention_profile_steps() {
  static const int64_t steps = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_DECODE_STEPS");
    if (env == nullptr || *env == '\0') {
      return int64_t{1};
    }
    char* end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    return end != env && *end == '\0' && parsed > 0
               ? static_cast<int64_t>(parsed)
               : int64_t{1};
  }();
  return steps;
}

int64_t dsv4_musa_attention_profile_skip_steps() {
  static const int64_t skip_steps = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_DECODE_SKIP_STEPS");
    if (env == nullptr || *env == '\0') {
      return int64_t{0};
    }
    char* end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    return end != env && *end == '\0' && parsed >= 0
               ? static_cast<int64_t>(parsed)
               : int64_t{0};
  }();
  return skip_steps;
}

bool dsv4_musa_attention_profile_enabled(bool is_prefill) {
  static const bool prefill_enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_PREFILL");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  static const bool decode_enabled = []() {
    // Keep the synchronizing attention breakdown separate from the
    // decoder-layer event profiler.  Reusing PROFILE_DECODE here forced an
    // event synchronize in layer 0 for every token, drained the asynchronous
    // decode pipeline, and inflated a 40-70 ms service TPOT to about 182 ms.
    // PROFILE_DECODE now remains the low-perturbation layer sampler unless an
    // attention layer is explicitly selected.  This reuses the existing
    // selector instead of adding another runtime environment variable.
    const char* profile = std::getenv("XLLM_DSV4_MUSA_PROFILE_DECODE");
    const char* layer = std::getenv("XLLM_DSV4_MUSA_PROFILE_ATTENTION_LAYER");
    return profile != nullptr && std::string(profile) != "0" &&
           std::string(profile) != "false" && std::string(profile) != "FALSE" &&
           layer != nullptr && layer[0] != '\0';
  }();
  return is_prefill ? prefill_enabled : decode_enabled;
}

int64_t dsv4_musa_attention_profile_min_prefill_tokens() {
  static const int64_t min_tokens = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_PROFILE_PREFILL_MIN_TOKENS");
    if (env == nullptr || *env == '\0') {
      return int64_t{1};
    }
    char* end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    return end != env && *end == '\0' && parsed > 0
               ? static_cast<int64_t>(parsed)
               : int64_t{1};
  }();
  return min_tokens;
}

int32_t dsv4_musa_attention_profile_layer() {
  static const int32_t layer = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_ATTENTION_LAYER");
    if (env == nullptr || *env == '\0') {
      return int32_t{0};
    }
    char* end = nullptr;
    const long value = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || value < -1 ||
        value > std::numeric_limits<int32_t>::max()) {
      LOG(WARNING) << "Invalid XLLM_DSV4_MUSA_PROFILE_ATTENTION_LAYER='" << env
                   << "'; profiling layer 0";
      return int32_t{0};
    }
    return static_cast<int32_t>(value);
  }();
  return layer;
}

void emit_attention_profile(PrefillProfileState* state,
                            int32_t layer_id,
                            int32_t device_id,
                            int64_t tokens,
                            int64_t compress_ratio,
                            bool is_prefill) {
  const auto elapsed_ms = [state](size_t begin, size_t end) {
    float value = 0.0f;
    const musaError_t status =
        musaEventElapsedTime(&value, state->events[begin], state->events[end]);
    CHECK_EQ(status, musaSuccess)
        << "Failed to read DeepSeek-V4 attention profile event: "
        << musaGetErrorString(status);
    return value;
  };
  LOG(INFO) << "[DSV4_MUSA_ATTENTION_PROFILE] mode="
            << (is_prefill ? "prefill" : "decode") << " device=" << device_id
            << " layer=" << layer_id << " sample=" << state->emitted
            << " tokens=" << tokens << " ratio=" << compress_ratio
            << " total_ms=" << elapsed_ms(0, 6)
            << " qkv_cache_ms=" << elapsed_ms(0, 1)
            << " compressor_ms=" << elapsed_ms(1, 2)
            << " attention_ms=" << elapsed_ms(2, 3)
            << " o_a_ms=" << elapsed_ms(3, 4)
            << " o_b_local_ms=" << elapsed_ms(4, 5)
            << " o_b_reduce_ms=" << elapsed_ms(5, 6);
  if (state->attention_detail_recorded ==
      state->attention_detail_events.size()) {
    const auto detail_elapsed_ms = [state](size_t begin, size_t end) {
      float value = 0.0f;
      const musaError_t status =
          musaEventElapsedTime(&value,
                               state->attention_detail_events[begin],
                               state->attention_detail_events[end]);
      CHECK_EQ(status, musaSuccess)
          << "Failed to read DeepSeek-V4 detailed attention profile event: "
          << musaGetErrorString(status);
      return value;
    };
    LOG(INFO) << "[DSV4_MUSA_ATTENTION_DETAIL_PROFILE] mode="
              << (is_prefill ? "prefill" : "decode") << " device=" << device_id
              << " layer=" << layer_id << " sample=" << state->emitted
              << " tokens=" << tokens << " ratio=" << compress_ratio
              << " total_ms=" << detail_elapsed_ms(0, 6)
              << " compress_state_ms=" << detail_elapsed_ms(0, 1)
              << " indexer_topk_ms=" << detail_elapsed_ms(1, 2)
              << " cache_commit_ms=" << detail_elapsed_ms(2, 3)
              << " mate_wrapper_ms=" << detail_elapsed_ms(3, 4)
              << " post_attention_ms=" << detail_elapsed_ms(4, 5)
              << " state_persist_ms=" << detail_elapsed_ms(5, 6);
  }
  if (state->indexer_detail_recorded == state->indexer_detail_events.size()) {
    const auto indexer_elapsed_ms = [state](size_t begin, size_t end) {
      float value = 0.0f;
      const musaError_t status =
          musaEventElapsedTime(&value,
                               state->indexer_detail_events[begin],
                               state->indexer_detail_events[end]);
      CHECK_EQ(status, musaSuccess)
          << "Failed to read DeepSeek-V4 detailed indexer profile event: "
          << musaGetErrorString(status);
      return value;
    };
    LOG(INFO) << "[DSV4_MUSA_INDEXER_DETAIL_PROFILE] mode="
              << (is_prefill ? "prefill" : "decode") << " device="
              << device_id << " layer=" << layer_id
              << " sample=" << state->emitted << " tokens=" << tokens
              << " ratio=" << compress_ratio
              << " total_ms=" << indexer_elapsed_ms(0, 6)
              << " query_gemm_ms=" << indexer_elapsed_ms(0, 1)
              << " query_transform_ms=" << indexer_elapsed_ms(1, 2)
              << " head_weights_ms=" << indexer_elapsed_ms(2, 3)
              << " score_reduce_ms=" << indexer_elapsed_ms(3, 4)
              << " causal_mask_ms=" << indexer_elapsed_ms(4, 5)
              << " topk_finalize_ms=" << indexer_elapsed_ms(5, 6);
  }
  ++state->emitted;
}

PrefillProfileState* begin_prefill_profile(int32_t layer_id,
                                           const torch::Tensor& hidden_states,
                                           bool is_prefill) {
  const int32_t profile_layer = dsv4_musa_attention_profile_layer();
  if (!dsv4_musa_attention_profile_enabled(is_prefill) ||
      (profile_layer >= 0 && layer_id != profile_layer) ||
      !hidden_states.defined() || hidden_states.device().is_cpu() ||
      (is_prefill && hidden_states.size(0) <
                         dsv4_musa_attention_profile_min_prefill_tokens())) {
    return nullptr;
  }
  thread_local auto* states =
      new std::unordered_map<int32_t, std::unique_ptr<PrefillProfileState>>();
  auto& state = (*states)[layer_id];
  if (!state) {
    state = std::make_unique<PrefillProfileState>();
  }
  const int32_t device_id = hidden_states.device().index();
  if (!is_prefill && state->pending) {
    const musaError_t query_status = musaEventQuery(state->events.back());
    if (query_status == musaSuccess) {
      emit_attention_profile(state.get(),
                             layer_id,
                             device_id,
                             state->pending_tokens,
                             state->pending_compress_ratio,
                             /*is_prefill=*/false);
      state->pending = false;
    } else if (query_status == musaErrorNotReady) {
      (void)musaGetLastError();
    } else {
      CHECK_EQ(query_status, musaSuccess)
          << "Failed to query DeepSeek-V4 attention profile event: "
          << musaGetErrorString(query_status);
    }
  }
  if (!is_prefill && (state->pending ||
                      state->recorded >= dsv4_musa_attention_profile_steps())) {
    return nullptr;
  }
  if (!is_prefill &&
      state->decode_steps_seen++ < dsv4_musa_attention_profile_skip_steps()) {
    return nullptr;
  }
  // Match the mapped c10::cuda stream used by the MUSA cache/indexer/DSA
  // kernels.  Using the native c10::musa registry here can time an unrelated
  // stream and hide the actual long-KV critical path.
  ::xllm::kernel::deepseek_v4_record_profile_event(
      reinterpret_cast<uintptr_t>(state->events[0]));
  state->attention_detail_recorded = 0;
  state->indexer_detail_recorded = 0;
  ++state->recorded;
  return state.get();
}

void record_attention_detail_boundary(PrefillProfileState* state,
                                      size_t boundary) {
  if (state == nullptr || boundary != state->attention_detail_recorded ||
      boundary >= state->attention_detail_events.size()) {
    return;
  }
  ::xllm::kernel::deepseek_v4_record_profile_event(
      reinterpret_cast<uintptr_t>(state->attention_detail_events[boundary]));
  ++state->attention_detail_recorded;
}

void record_indexer_detail_boundary(size_t boundary) {
  auto* state = g_active_indexer_profile_state;
  if (state == nullptr || boundary != state->indexer_detail_recorded ||
      boundary >= state->indexer_detail_events.size()) {
    return;
  }
  ::xllm::kernel::deepseek_v4_record_profile_event(
      reinterpret_cast<uintptr_t>(state->indexer_detail_events[boundary]));
  ++state->indexer_detail_recorded;
}

void record_prefill_profile_boundary(PrefillProfileState* state,
                                     size_t boundary,
                                     int32_t device_id) {
  if (state == nullptr) {
    return;
  }
  CHECK_LT(boundary, kPrefillProfileBoundaryCount);
  ::xllm::kernel::deepseek_v4_record_profile_event(
      reinterpret_cast<uintptr_t>(state->events[boundary]));
}

void finish_prefill_profile(PrefillProfileState* state,
                            int32_t layer_id,
                            int32_t device_id,
                            int64_t tokens,
                            int64_t compress_ratio,
                            bool is_prefill) {
  if (state == nullptr) {
    return;
  }
  record_prefill_profile_boundary(state, 6, device_id);
  if (!is_prefill) {
    state->pending_tokens = tokens;
    state->pending_compress_ratio = compress_ratio;
    state->pending = true;
    return;
  }
  const musaError_t sync_status = musaEventSynchronize(state->events[6]);
  CHECK_EQ(sync_status, musaSuccess)
      << "Failed to synchronize DeepSeek-V4 prefill profile: "
      << musaGetErrorString(sync_status);
  emit_attention_profile(
      state, layer_id, device_id, tokens, compress_ratio, is_prefill);
}

bool dsv4_musa_compress_fallback_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_COMPRESS_FALLBACK");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_compress_pool_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_COMPRESS_POOL");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_compress_decode_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_COMPRESS_DECODE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_indexer_compress_decode_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_FUSED_INDEXER_COMPRESS_DECODE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_skip_mate_swa_graph_decode_pack_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_SKIP_MATE_SWA_GRAPH_DECODE_PACK");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_c4_weighted_sum_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_C4_WEIGHTED_SUM");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fp8_roundtrip_fused_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FP8_ROUNDTRIP_FUSED");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fp8_act_roundtrip_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FP8_ACT_ROUNDTRIP");
    // FP8 checkpoint weights do not require FP8 activation/KV roundtrip.
    // Keep this opt-in because SGLang's reference path keeps BF16 KV
    // activations, and quantize/dequantize here adds avoidable error.
    if (env == nullptr || std::string(env).empty()) {
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_compress_pool_sync_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_COMPRESS_POOL_SYNC");
    if (env == nullptr || std::string(env).empty()) {
      // The fused pool and its consumer share the caller stream.  A device
      // wide sync here serializes all four EP ranks; opt in only for a
      // hardware/runtime combination that needs the old boundary.
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_indexer_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_INDEXER");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_paged_indexer_cache_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PAGED_INDEX_CACHE");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_persistent_compressor_state_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PERSISTENT_COMPRESSOR_STATE");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_persistent_indexer_state_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PERSISTENT_INDEXER_STATE");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_indexer_query_int8_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_INDEXER_QUERY_INT8");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_indexer_query_int8_decode_only_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_INDEXER_QUERY_INT8_DECODE_ONLY");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_indexer_int8_roundtrip_fused_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_INDEXER_INT8_ROUNDTRIP_FUSED");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_partial_rope_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

int64_t dsv4_musa_fused_partial_rope_max_tokens() {
  static const int64_t max_tokens = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE_MAX_TOKENS");
    if (env == nullptr || std::string(env).empty()) {
      return int64_t{4};
    }
    const int64_t parsed = std::atoll(env);
    return parsed > 0 ? parsed : int64_t{4};
  }();
  return max_tokens;
}

bool dsv4_musa_fused_partial_rope_verify_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_PARTIAL_ROPE_VERIFY");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_cuda_q_rms_norm_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_CUDA_RMS_NORM");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_multi_sequence_indexer_prefill_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_MULTI_SEQUENCE_INDEXER_PREFILL");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_indexer_topk_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_INDEXER_TOPK");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_mate_fused_dsa_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_mate_fused_dsa_verify_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA_VERIFY");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_mate_fused_dsa_multi_sequence_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA_MULTI_SEQUENCE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_compact_mate_graph_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_COMPACT_MATE_GRAPH");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_compact_batched_dsa_enabled() {
  // The batched MODEL1 ABI is kept behind an explicit experimental gate
  // until its model-level output is bitwise/close against the proven scalar
  // compact-verification path.  The standalone kernel test is necessary but
  // not sufficient: KV visibility, per-row indexer results, and stream reuse
  // also have to agree inside the full MTP target model.
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_COMPACT_BATCHED_DSA");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_mate_prefill_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_MATE_PREFILL_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_cache_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_CACHE_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_dense_decode_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_DENSE_DECODE");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_cache_gather_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_CACHE_GATHER");
    if (env == nullptr || std::string(env).empty()) {
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fused_cache_scatter_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_CACHE_SCATTER");
    if (env == nullptr || std::string(env).empty()) {
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_paged_dense_decode_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE");
    if (env == nullptr || std::string(env).empty()) {
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_paged_compressed_decode_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PAGED_COMPRESSED_DECODE");
    if (env == nullptr || std::string(env).empty()) {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

int64_t dsv4_musa_paged_dense_decode_max_total_len() {
  static const int64_t max_total_len = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN");
    if (env == nullptr || std::string(env).empty()) {
      return int64_t{0};
    }
    const int64_t parsed = std::atoll(env);
    return parsed > 0 ? parsed : int64_t{0};
  }();
  return max_total_len;
}

bool dsv4_musa_split_ob_proj_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_SPLIT_OB_PROJ");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_attention_tp_custom_ar_out_of_place_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_ATTENTION_TP_CUSTOM_AR_OUT_OF_PLACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

int64_t dsv4_musa_attention_reduce_delay_us() {
  static const int64_t delay = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_ATTENTION_REDUCE_DELAY_US");
    if (env == nullptr || std::string(env).empty()) {
      return int64_t{20000};
    }
    try {
      return std::max<int64_t>(std::stoll(env), 0);
    } catch (...) {
      return int64_t{20000};
    }
  }();
  return delay;
}

int64_t dsv4_musa_output_proj_chunk_tokens() {
  static const int64_t chunk_tokens = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS");
    if (env == nullptr || std::string(env).empty()) {
      return int64_t{128};
    }
    try {
      return std::max<int64_t>(std::stoll(env), 0);
    } catch (...) {
      LOG(WARNING) << "Invalid XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS=" << env
                   << ", using 128.";
      return int64_t{128};
    }
  }();
  return chunk_tokens;
}

bool dsv4_musa_output_proj_prefill_sync_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_OUTPUT_PROJ_PREFILL_SYNC");
    if (env == nullptr || std::string(env).empty()) {
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_output_proj_host_barrier_enabled() {
  // EP workers are normally separate spawn_worker processes. A C++ barrier is
  // process-local and therefore cannot synchronize those ranks; enabling it
  // in that setup deadlocks before the first output projection collective.
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_OUTPUT_PROJ_HOST_BARRIER");
    if (env == nullptr || std::string(env).empty()) {
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_output_proj_process_group_barrier_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv(
        "XLLM_DSV4_MUSA_OUTPUT_PROJ_PROCESS_GROUP_BARRIER");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

int64_t dsv4_musa_attention_sync_delay_us() {
  static const int64_t delay = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_ATTENTION_SYNC_DELAY_US");
    if (env == nullptr || std::string(env).empty()) {
      return int64_t{0};
    }
    try {
      return std::max<int64_t>(std::stoll(env), 0);
    } catch (...) {
      LOG(WARNING) << "Invalid XLLM_DSV4_MUSA_ATTENTION_SYNC_DELAY_US=" << env
                   << ", using 0.";
      return int64_t{0};
    }
  }();
  return delay;
}

bool dsv4_musa_sync_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_SYNC_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

void maybe_sync_output_proj_prefill(const torch::Tensor& tensor,
                                    int32_t layer_id,
                                    int64_t chunk_tokens,
                                    ProcessGroup* process_group) {
  if (dsv4_musa_sync_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_SYNC] attention layer=" << layer_id
              << " stage=output_proj_prefill_check tokens="
              << (tensor.defined() ? tensor.size(0) : -1)
              << " chunk_tokens=" << chunk_tokens
              << " enabled=" << dsv4_musa_output_proj_prefill_sync_enabled();
  }
  if (!dsv4_musa_output_proj_prefill_sync_enabled() || !tensor.defined() ||
      chunk_tokens <= 0 || tensor.size(0) <= 1) {
    return;
  }
  const bool needs_device_sync = tensor.size(0) > chunk_tokens;
  if (needs_device_sync) {
    const int64_t sync_delay_us = dsv4_musa_attention_sync_delay_us();
    if (sync_delay_us > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(sync_delay_us));
    }
  }
  const int32_t world_size =
      process_group == nullptr ? 1 : process_group->world_size();
  if (world_size > 1 && dsv4_musa_output_proj_host_barrier_enabled()) {
    // xLLM's single-node EP ranks execute as worker threads in one process.
    // Align their host submission points before waiting on device work;
    // device synchronization alone can deadlock if a peer has not submitted
    // the matching MCCL collective yet.
    static std::mutex barrier_mutex;
    static std::shared_ptr<std::barrier<>> host_barrier;
    static int32_t barrier_world_size = 0;
    std::shared_ptr<std::barrier<>> active_barrier;
    {
      std::lock_guard<std::mutex> lock(barrier_mutex);
      if (!host_barrier) {
        barrier_world_size = world_size;
        host_barrier = std::make_shared<std::barrier<>>(world_size);
      }
      CHECK_EQ(barrier_world_size, world_size)
          << "DeepSeek-V4 output projection host barrier world-size changed";
      active_barrier = host_barrier;
    }
    active_barrier->arrive_and_wait();
  }
  if (layer_id == 0 && world_size > 1 &&
      dsv4_musa_output_proj_process_group_barrier_enabled()) {
    // Unlike the process-local host barrier above, the process-group barrier
    // aligns the separate TP worker processes before their first prefill
    // custom all-reduce.  It replaces the conservative fixed host delay with
    // an ordering boundary whose duration is determined by the slowest rank.
    process_group->barrier();
  }
  if (!needs_device_sync) {
    return;
  }
  c10::musa::MUSAGuard device_guard(tensor.device().index());
  if (dsv4_musa_sync_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_SYNC] attention layer=" << layer_id
              << " stage=output_proj_prefill_boundary begin";
  }
  const musaError_t status = musaDeviceSynchronize();
  CHECK_EQ(status, musaSuccess)
      << "DeepSeek-V4 MUSA output projection prefill sync failed after layer "
      << layer_id << ": " << musaGetErrorString(status);
  if (dsv4_musa_sync_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_SYNC] attention layer=" << layer_id
              << " stage=output_proj_prefill_boundary end";
  }
}

struct StageSyncConfig {
  bool enabled = false;
  bool all = false;
  std::vector<std::string> stages;
};

StageSyncConfig parse_stage_config(const char* env_name) {
  StageSyncConfig cfg;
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

bool stage_selected(const StageSyncConfig& cfg, const char* stage) {
  if (!cfg.enabled) {
    return false;
  }
  if (cfg.all) {
    return true;
  }
  return std::find(cfg.stages.begin(), cfg.stages.end(), std::string(stage)) !=
         cfg.stages.end();
}

StageSyncConfig dsv4_musa_attention_stage_sync_config() {
  static const StageSyncConfig config = []() {
    return parse_stage_config("XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES");
  }();
  return config;
}

StageSyncConfig dsv4_musa_attention_stage_trace_config() {
  static const StageSyncConfig config = []() {
    return parse_stage_config("XLLM_DSV4_MUSA_TRACE_ATTENTION_STAGES");
  }();
  return config;
}

bool dsv4_musa_sync_attention_stage_selected(const char* stage) {
  const auto& cfg = dsv4_musa_attention_stage_sync_config();
  return stage_selected(cfg, stage);
}

bool dsv4_musa_trace_attention_stage_selected(const char* stage) {
  const auto& cfg = dsv4_musa_attention_stage_trace_config();
  return stage_selected(cfg, stage);
}

void maybe_sync_attention_stage(int32_t layer_id,
                                const char* stage,
                                const torch::Tensor& tensor) {
  if (dsv4_musa_trace_attention_stage_selected(stage)) {
    LOG(INFO) << "[DSV4_MUSA_TRACE_STAGE] attention layer=" << layer_id
              << " stage=" << stage
              << (tensor.defined() ? " defined" : " undefined");
  }
  // MP31 needs a submission boundary after the main compressor pool and after
  // the complete indexer compressor. Synchronizing inside the pooling op is
  // too early and can leave four EP ranks at different submission boundaries.
  const bool compress_pool_boundary =
      dsv4_musa_fused_compress_pool_enabled() &&
      dsv4_musa_compress_pool_sync_enabled() &&
      (std::string(stage) == "compress_prefill_fused_pool" ||
       std::string(stage) == "prefill_indexer_compress_seq");
  if (!compress_pool_boundary &&
      !dsv4_musa_sync_attention_stage_selected(stage)) {
    return;
  }
  if (!tensor.defined()) {
    return;
  }
  (void)tensor;
  const int64_t sync_delay_us = dsv4_musa_attention_sync_delay_us();
  if (sync_delay_us > 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(sync_delay_us));
  }
  c10::musa::MUSAGuard device_guard(tensor.device().index());
  if (dsv4_musa_sync_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_SYNC] attention layer=" << layer_id
              << " stage=" << stage << " begin";
  }
  const musaError_t status = musaDeviceSynchronize();
  CHECK_EQ(status, musaSuccess)
      << "DeepSeek-V4 MUSA attention stage sync failed after layer " << layer_id
      << " stage " << stage << ": " << musaGetErrorString(status);
  if (dsv4_musa_sync_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_SYNC] attention layer=" << layer_id
              << " stage=" << stage << " end";
  }
}

int64_t dsv4_musa_prefill_full_kv_threshold() {
  static const int64_t threshold = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PREFILL_FULL_KV_THRESHOLD");
    if (env == nullptr || std::string(env).empty()) {
      return int64_t{2048};
    }
    try {
      return std::max<int64_t>(std::stoll(env), 0);
    } catch (...) {
      LOG(WARNING) << "Invalid XLLM_DSV4_MUSA_PREFILL_FULL_KV_THRESHOLD=" << env
                   << ", using 2048.";
      return int64_t{2048};
    }
  }();
  return threshold;
}

int64_t dsv4_musa_prefill_attention_chunk_size() {
  static const int64_t chunk_size = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PREFILL_ATTENTION_CHUNK");
    if (env == nullptr || std::string(env).empty()) {
      return int64_t{32};
    }
    try {
      return std::max<int64_t>(std::stoll(env), 1);
    } catch (...) {
      LOG(WARNING) << "Invalid XLLM_DSV4_MUSA_PREFILL_ATTENTION_CHUNK=" << env
                   << ", using 32.";
      return int64_t{32};
    }
  }();
  return chunk_size;
}

std::string i64_prefix_to_string(const std::vector<int64_t>& values,
                                 size_t limit = 16) {
  std::string out = "[";
  const size_t n = std::min(values.size(), limit);
  for (size_t i = 0; i < n; ++i) {
    if (i > 0) {
      out += ",";
    }
    out += std::to_string(values[i]);
  }
  if (values.size() > limit) {
    out += ",...";
  }
  out += "]";
  return out;
}

std::string tensor_i64_prefix(const torch::Tensor& tensor, size_t limit = 16) {
  return i64_prefix_to_string(tensor_to_i64_vector(tensor), limit);
}

std::string tensor_stat_string(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return "undefined";
  }
  if (tensor.numel() == 0) {
    return "empty";
  }
  auto fp32 = tensor.to(torch::kFloat32);
  const bool finite = torch::isfinite(fp32).all().item<bool>();
  const float absmax = fp32.abs().max().item<float>();
  const float mean = fp32.mean().item<float>();
  return "finite=" + std::string(finite ? "true" : "false") +
         ",absmax=" + std::to_string(absmax) + ",mean=" + std::to_string(mean);
}

std::string tensor_sizes_string(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return "undefined";
  }
  std::ostringstream oss;
  oss << tensor.sizes();
  return oss.str();
}

std::pair<torch::Tensor, torch::Tensor> select_rope_tables(
    const DSAMetadata& attn_metadata,
    int64_t compress_ratio,
    int64_t token_count) {
  if (compress_ratio == 4 && attn_metadata.c4_input_cos.defined() &&
      attn_metadata.c4_input_sin.defined() &&
      attn_metadata.c4_input_cos.size(0) >= token_count &&
      attn_metadata.c4_input_sin.size(0) >= token_count) {
    return {attn_metadata.c4_input_cos, attn_metadata.c4_input_sin};
  }
  if (compress_ratio == 128 && attn_metadata.c128_input_cos.defined() &&
      attn_metadata.c128_input_sin.defined() &&
      attn_metadata.c128_input_cos.size(0) >= token_count &&
      attn_metadata.c128_input_sin.size(0) >= token_count) {
    return {attn_metadata.c128_input_cos, attn_metadata.c128_input_sin};
  }
  return {attn_metadata.cos, attn_metadata.sin};
}

torch::Tensor apply_interleaved_partial_rope(
    torch::Tensor input,
    int64_t rope_start_dim,
    int64_t rope_head_dim,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    bool inverse = false,
    torch::Tensor output_workspace = torch::Tensor(),
    const char* stage = "unknown") {
  if (!input.defined() || !cos.defined() || !sin.defined() ||
      rope_head_dim <= 0 || rope_start_dim < 0 ||
      input.size(-1) < rope_start_dim + rope_head_dim) {
    return input;
  }

  CHECK(input.dim() == 2 || input.dim() == 3)
      << "apply_interleaved_partial_rope supports dim 2/3, got " << input.dim();
  CHECK(cos.dim() == 2 && sin.dim() == 2)
      << "DeepSeek-V4 MUSA RoPE expects cos/sin dim 2.";
  CHECK_EQ(cos.size(0), input.size(0))
      << " stage=" << stage << " input=" << input.sizes()
      << " cos=" << cos.sizes() << " sin=" << sin.sizes();
  CHECK_EQ(sin.size(0), input.size(0))
      << " stage=" << stage << " input=" << input.sizes()
      << " cos=" << cos.sizes() << " sin=" << sin.sizes();

  auto torch_reference = [&]() {
    auto before = input.slice(/*dim=*/-1, /*start=*/0, /*end=*/rope_start_dim);
    auto rope = input.slice(
        /*dim=*/-1,
        /*start=*/rope_start_dim,
        /*end=*/rope_start_dim + rope_head_dim);
    auto after =
        input.slice(/*dim=*/-1, /*start=*/rope_start_dim + rope_head_dim);

    auto cos_view = cos.slice(/*dim=*/-1, /*start=*/0, /*end=*/rope_head_dim);
    auto sin_view = sin.slice(/*dim=*/-1, /*start=*/0, /*end=*/rope_head_dim);
    if (inverse) {
      sin_view = -sin_view;
    }
    if (input.dim() == 3) {
      cos_view = cos_view.unsqueeze(1);
      sin_view = sin_view.unsqueeze(1);
    }

    auto even = rope.slice(/*dim=*/-1,
                           /*start=*/0,
                           /*end=*/rope_head_dim,
                           /*step=*/2);
    auto odd = rope.slice(/*dim=*/-1,
                          /*start=*/1,
                          /*end=*/rope_head_dim,
                          /*step=*/2);
    auto cos_even = cos_view.slice(
        /*dim=*/-1, /*start=*/0, /*end=*/rope_head_dim, /*step=*/2);
    auto sin_even = sin_view.slice(
        /*dim=*/-1, /*start=*/0, /*end=*/rope_head_dim, /*step=*/2);

    auto rot_even = even * cos_even - odd * sin_even;
    auto rot_odd = odd * cos_even + even * sin_even;
    auto rotated = torch::stack({rot_even, rot_odd}, /*dim=*/-1).flatten(-2);
    return torch::cat({before, rotated, after}, /*dim=*/-1).contiguous();
  };

  if (dsv4_musa_fused_partial_rope_enabled() &&
      input.size(0) <= dsv4_musa_fused_partial_rope_max_tokens() &&
      input.is_contiguous() && cos.is_contiguous() && sin.is_contiguous() &&
      input.device() == cos.device() && input.device() == sin.device() &&
      input.scalar_type() == cos.scalar_type() &&
      input.scalar_type() == sin.scalar_type()) {
    torch::Tensor fused_output = output_workspace;
    bool fused = false;
#if defined(XLLM_TORCH_MUSA)
    fused = kernel::musa::deepseek_v4_partial_rope(
        input, cos, sin, rope_start_dim, rope_head_dim, inverse, fused_output);
#else
    fused = kernel::cuda::deepseek_v4_partial_rope(
        input, cos, sin, rope_start_dim, rope_head_dim, inverse, fused_output);
#endif
    if (fused) {
      if (dsv4_musa_fused_partial_rope_verify_enabled()) {
        static std::atomic<int> verified_calls{0};
        const int call = verified_calls.fetch_add(1);
        if (call < 8) {
          auto reference = torch_reference();
          auto diff =
              (fused_output.to(torch::kFloat32) - reference.to(torch::kFloat32))
                  .abs();
          const float max_abs = diff.max().item<float>();
          // The reference path performs several elementwise operations in
          // BF16, while the fused kernel accumulates each pair in FP32 and
          // rounds once on store. A one-ULP BF16 difference can therefore be
          // 0.125 for long-context activations; use a dtype-aware tolerance
          // here and keep the end-to-end fused/fallback smoke as the final
          // behavioral check.
          const bool is_bf16 = input.scalar_type() == torch::kBFloat16;
          const double atol = is_bf16 ? 2.5e-1 : 2.0e-2;
          const double rtol = is_bf16 ? 4.0e-2 : 2.0e-2;
          const bool close =
              torch::allclose(fused_output, reference, rtol, atol);
          LOG(INFO) << "[DSV4_MUSA_ROPE_VERIFY] call=" << call
                    << " shape=" << input.sizes() << " start=" << rope_start_dim
                    << " dim=" << rope_head_dim << " max_abs=" << max_abs
                    << " close=" << close;
          CHECK(close) << "Fused DeepSeek-V4 partial RoPE mismatch.";
        }
      }
      return fused_output;
    }
  }
  return torch_reference();
}

torch::Tensor contiguous_if_needed(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.is_contiguous()) {
    return tensor;
  }
  return tensor.contiguous();
}

torch::Tensor to_float32_contiguous_if_needed(const torch::Tensor& tensor) {
  if (!tensor.defined()) {
    return tensor;
  }
  if (tensor.scalar_type() == torch::kFloat32) {
    return contiguous_if_needed(tensor);
  }
  return contiguous_if_needed(tensor.to(torch::kFloat32));
}

torch::Tensor device_float32_contiguous_if_needed(const torch::Tensor& tensor,
                                                  const at::Device& device) {
  if (!tensor.defined()) {
    return tensor;
  }
  if (tensor.device() == device && tensor.scalar_type() == torch::kFloat32 &&
      tensor.is_contiguous()) {
    return tensor;
  }
  auto value = tensor.device() == device ? tensor : tensor.to(device);
  return to_float32_contiguous_if_needed(value);
}

torch::Tensor rms_norm_last_dim(const torch::Tensor& input,
                                const torch::Tensor& weight,
                                double eps) {
  if (dsv4_musa_cuda_q_rms_norm_enabled() && input.defined() &&
      weight.defined() && input.stride(-1) == 1 && weight.is_contiguous() &&
      input.device() == weight.device() &&
      input.scalar_type() == weight.scalar_type() && !input.device().is_cpu()) {
    // The kernel accepts a row stride, so requiring full contiguity here
    // needlessly routes strided q views through the FP32 Torch fallback.
    auto output = torch::empty(input.sizes(), input.options());
#if defined(XLLM_TORCH_MUSA)
    ::xllm::kernel::musa::rms_norm(output, input, weight, eps);
#else
    ::xllm::kernel::cuda::rms_norm(output, input, weight, eps);
#endif
    return output;
  }
  auto fp32 = input.to(torch::kFloat32);
  auto rsqrt =
      torch::rsqrt(fp32.pow(2).mean(/*dim=*/-1, /*keepdim=*/true) + eps);
  return (fp32 * rsqrt * weight.to(torch::kFloat32)).to(input.dtype());
}

torch::Tensor create_normalized_hadamard(int64_t dim,
                                         const torch::TensorOptions& options) {
  CHECK_GT(dim, 0);
  CHECK_EQ(dim & (dim - 1), 0)
      << "DeepSeek-V4 indexer head dim must be a power of two.";
  auto cpu_options =
      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  auto matrix = torch::ones({1, 1}, cpu_options);
  for (int64_t size = 1; size < dim; size <<= 1) {
    auto top = torch::cat({matrix, matrix}, /*dim=*/1);
    auto bottom = torch::cat({matrix, -matrix}, /*dim=*/1);
    matrix = torch::cat({top, bottom}, /*dim=*/0);
  }
  matrix.mul_(1.0 / std::sqrt(static_cast<double>(dim)));
  return matrix.to(options.device()).contiguous();
}

torch::Tensor apply_indexer_hadamard(const torch::Tensor& input,
                                     const torch::Tensor& hadamard) {
  if (!input.defined() || input.numel() == 0) {
    return input;
  }
  CHECK(hadamard.defined());
  CHECK_EQ(input.size(-1), hadamard.size(0));
  auto output = torch::matmul(to_float32_contiguous_if_needed(input),
                              hadamard.transpose(0, 1));
  auto converted = output.to(input.dtype());
  return contiguous_if_needed(converted);
}

torch::Tensor dynamic_int8_roundtrip_last_dim(const torch::Tensor& input) {
  if (!input.defined() || input.numel() == 0) {
    return input;
  }
  torch::Tensor fused_output;
  if (dsv4_musa_indexer_int8_roundtrip_fused_enabled() &&
#if defined(XLLM_TORCH_MUSA)
      kernel::musa::deepseek_v4_int8_quantize_dequantize(input, fused_output)
#else
      kernel::cuda::deepseek_v4_int8_quantize_dequantize(input, fused_output)
#endif
  ) {
    return fused_output;
  }
  auto fp32 = input.to(torch::kFloat32);
  auto max_abs = fp32.abs().amax(/*dim=*/-1, /*keepdim=*/true);
  auto safe_max =
      torch::where(max_abs.gt(0), max_abs, torch::ones_like(max_abs));
  auto scale = safe_max * (1.0 / 127.0);
  auto quantized = torch::round(fp32 * scale.reciprocal())
                       .clamp(-128.0, 127.0)
                       .to(torch::kInt8);
  auto output = (quantized.to(torch::kFloat32) * scale).to(input.dtype());
  return contiguous_if_needed(output);
}

void fp8_act_quant_roundtrip_inplace(torch::Tensor& tensor,
                                     int64_t quant_dim,
                                     int64_t block_size) {
  if (!dsv4_musa_fp8_act_roundtrip_enabled() || !tensor.defined() ||
      quant_dim <= 0 || block_size <= 0) {
    return;
  }
  CHECK_EQ(quant_dim % block_size, 0)
      << "DeepSeek-V4 MUSA KV act_quant requires quant_dim divisible by "
      << block_size << ", got " << quant_dim;

  if (dsv4_musa_fp8_roundtrip_fused_enabled() &&
#if defined(XLLM_TORCH_MUSA)
      kernel::musa::deepseek_v4_fp8_quantize_dequantize(
#else
      kernel::cuda::deepseek_v4_fp8_quantize_dequantize(
#endif
          tensor, quant_dim, block_size)) {
    return;
  }

  auto target = tensor.slice(/*dim=*/-1, /*start=*/0, /*end=*/quant_dim);
  auto fp32 = target.to(torch::kFloat32)
                  .contiguous()
                  .view({-1, quant_dim / block_size, block_size});
  auto amax = std::get<0>(fp32.abs().max(/*dim=*/-1, /*keepdim=*/true));
  amax = torch::clamp_min(amax, 1e-4);
  auto scale = torch::pow(torch::full_like(amax, 2.0),
                          torch::ceil(torch::log2(amax * (1.0 / 448.0))));
  auto quantized = torch::clamp(fp32 * scale.reciprocal(), -448.0, 448.0)
                       .to(torch::kFloat8_e4m3fn)
                       .to(torch::kFloat32);
  auto dequantized = (quantized * scale).view_as(target).to(target.dtype());
  target.copy_(dequantized);
}

void scatter_by_slot(torch::Tensor& cache,
                     const torch::Tensor& slot_mapping,
                     const torch::Tensor& value) {
  if (!cache.defined() || !slot_mapping.defined() || !value.defined() ||
      slot_mapping.numel() == 0 || value.numel() == 0) {
    return;
  }
  constexpr int64_t kFlashMlaRopeHeadDim = 64;
  const bool has_row_dims = value.dim() > 0 && cache.dim() > 0;
  const int64_t value_width = has_row_dims ? value.size(value.dim() - 1) : 0;
  const int64_t cache_width = has_row_dims ? cache.size(cache.dim() - 1) : 0;
  const bool flashmla_layout =
      has_row_dims && cache_width == value_width + kFlashMlaRopeHeadDim;
  if ((dsv4_musa_fused_cache_scatter_enabled() || flashmla_layout) &&
      has_row_dims && cache.is_contiguous() &&
      cache.scalar_type() == value.scalar_type() &&
      cache.device() == value.device() &&
      (slot_mapping.scalar_type() == torch::kInt32 ||
       slot_mapping.scalar_type() == torch::kInt64) &&
      cache.numel() % cache_width == 0) {
    ::xllm::kernel::DeepseekV4ScatterCacheParams params;
    params.cache = cache;
    params.slot_mapping = slot_mapping;
    params.value = value;
    ::xllm::kernel::deepseek_v4_scatter_cache(params);
    return;
  }
  ::xllm::kernel::ScatterBySlotParams params;
  params.cache = cache;
  params.slot_mapping = slot_mapping;
  params.value = value;
  ::xllm::kernel::scatter_by_slot(params);
}

void pack_mate_model1_cache(torch::Tensor& cache,
                            const torch::Tensor& slot_mapping,
                            const torch::Tensor& value) {
  if (!cache.defined() || !slot_mapping.defined() || !value.defined() ||
      cache.numel() == 0 || slot_mapping.numel() == 0 || value.numel() == 0) {
    return;
  }
  ::xllm::kernel::DeepseekV4PackFp8CacheParams params;
  params.cache = cache;
  params.slot_mapping = slot_mapping;
  params.value = value;
  ::xllm::kernel::deepseek_v4_pack_fp8_cache(params);
}

torch::Tensor dequantize_mate_model1_rows(
    const torch::Tensor& cache,
    const torch::Tensor& physical_indices) {
  constexpr int64_t kPayloadBytes = 576;
  constexpr int64_t kBytesPerToken = 584;
  constexpr int64_t kNopeDim = 448;
  constexpr int64_t kHeadDim = 512;
  constexpr int64_t kQuantGroup = 64;
  if (!cache.defined() || !physical_indices.defined() || cache.dim() != 4 ||
      cache.scalar_type() != torch::kUInt8 || cache.size(2) != 1 ||
      cache.size(3) != kBytesPerToken) {
    return torch::Tensor();
  }

  auto physical = physical_indices.reshape({-1}).to(torch::kLong);
  auto valid =
      physical.ge(0).logical_and(physical.lt(cache.size(0) * cache.size(1)));
  physical = torch::masked_select(physical, valid).contiguous();
  if (physical.numel() == 0) {
    return torch::empty({0, kHeadDim}, cache.options().dtype(torch::kFloat32));
  }

  const int64_t block_size = cache.size(1);
  const int64_t page_stride = cache.stride(0);
  auto pages = torch::floor_divide(physical, block_size);
  auto page_offsets = torch::remainder(physical, block_size);
  auto payload_base = pages * page_stride + page_offsets * kPayloadBytes;
  auto payload_offsets = torch::arange(
      kPayloadBytes,
      torch::TensorOptions().dtype(torch::kLong).device(cache.device()));
  auto payload_indices =
      (payload_base.unsqueeze(1) + payload_offsets.unsqueeze(0)).reshape({-1});
  auto storage = cache.as_strided({cache.size(0) * page_stride}, {1});
  auto payload = storage.index_select(/*dim=*/0, payload_indices)
                     .view({physical.numel(), kPayloadBytes});

  auto scale_base =
      pages * page_stride + block_size * kPayloadBytes + page_offsets * 8;
  auto scale_offsets = torch::arange(
      7, torch::TensorOptions().dtype(torch::kLong).device(cache.device()));
  auto scale_indices =
      (scale_base.unsqueeze(1) + scale_offsets.unsqueeze(0)).reshape({-1});
  auto scale_exponents = storage.index_select(/*dim=*/0, scale_indices)
                             .view({physical.numel(), 7})
                             .to(torch::kFloat32) -
                         127.0;
  auto scales =
      torch::pow(torch::full_like(scale_exponents, 2.0), scale_exponents)
          .repeat_interleave(kQuantGroup, /*dim=*/1);
  auto nope = payload.slice(/*dim=*/1, /*start=*/0, /*end=*/kNopeDim)
                  .view(torch::kFloat8_e4m3fn)
                  .to(torch::kFloat32) *
              scales;
  auto rope = payload
                  .slice(/*dim=*/1,
                         /*start=*/kNopeDim,
                         /*end=*/kPayloadBytes)
                  .view(torch::kBFloat16)
                  .to(torch::kFloat32);
  return torch::cat({nope, rope}, /*dim=*/1).contiguous();
}

torch::Tensor dequantize_mate_model1_logical_rows(
    const torch::Tensor& cache,
    const torch::Tensor& logical_indices,
    const torch::Tensor& block_table,
    int64_t sequence_index) {
  if (!cache.defined() || !logical_indices.defined() ||
      !block_table.defined()) {
    return torch::Tensor();
  }
  ::xllm::kernel::DeepseekV4LogicalToPhysicalTopkParams map;
  map.logical_indices = logical_indices.to(torch::kInt32).contiguous();
  map.block_table = block_table.to(torch::kInt32).contiguous();
  map.sequence_index = sequence_index;
  map.block_size = cache.size(1);
  auto physical = ::xllm::kernel::deepseek_v4_logical_to_physical_topk(map);
  return dequantize_mate_model1_rows(cache, physical);
}

torch::Tensor selected_kv_attention_reference(const torch::Tensor& q,
                                              const torch::Tensor& selected_kv,
                                              const torch::Tensor& attn_sink,
                                              double softmax_scale) {
  if (!q.defined() || !selected_kv.defined() || selected_kv.numel() == 0) {
    return torch::Tensor();
  }
  auto q_fp32 = q.permute({1, 0, 2}).contiguous().to(torch::kFloat32);
  auto kv_fp32 = selected_kv.to(torch::kFloat32);
  auto scores = torch::matmul(q_fp32, kv_fp32.transpose(0, 1).unsqueeze(0)) *
                softmax_scale;
  auto max_scores = std::get<0>(scores.max(/*dim=*/-1, /*keepdim=*/true));
  auto exp_scores = torch::exp(scores - max_scores);
  auto denom = exp_scores.sum(/*dim=*/-1, /*keepdim=*/true);
  if (attn_sink.defined()) {
    auto sink =
        attn_sink.to(q.device()).to(torch::kFloat32).view({q.size(1), 1, 1});
    denom = denom + torch::exp(sink - max_scores);
  }
  auto output =
      torch::matmul(exp_scores * denom.reciprocal(), kv_fp32.unsqueeze(0));
  return output.to(q.dtype()).permute({1, 0, 2}).contiguous();
}

struct Dsv4MateDsaIndexWorkspace {
  c10::DeviceIndex device = -1;
  int64_t row_capacity = 0;
  int64_t topk_capacity = 0;
  torch::Tensor logical_storage;
  torch::Tensor physical_storage;
  torch::Tensor extra_physical_storage;
  torch::Tensor logical_indices;
  torch::Tensor physical_indices;
  torch::Tensor extra_physical_indices;
};

Dsv4MateDsaIndexWorkspace& dsv4_mate_dsa_index_workspace(
    const torch::Tensor& reference,
    int64_t num_query_rows,
    int64_t topk) {
  constexpr int64_t kExtraTopk = 128;
  thread_local Dsv4MateDsaIndexWorkspace workspace;
  // q1 and compact q2 alternate while the two Graph buckets are captured.
  // Reserve both rows on the first eager/q1 initialization and expose only
  // shape-exact views to callers.  Replacing a [1,*] tensor with [2,*]
  // inside q2 capture would otherwise call torch::empty on MUSA.
  const int64_t required_row_capacity =
      std::max<int64_t>(num_query_rows, int64_t{2});
  const std::vector<int64_t> main_sizes = {num_query_rows, topk};
  const std::vector<int64_t> extra_sizes = {num_query_rows, kExtraTopk};
  if (workspace.device != reference.device().index() ||
      !workspace.logical_storage.defined() ||
      workspace.row_capacity < required_row_capacity ||
      workspace.topk_capacity != topk) {
    workspace.device = reference.device().index();
    workspace.row_capacity = required_row_capacity;
    workspace.topk_capacity = topk;
    const auto options = reference.options().dtype(torch::kInt32);
    workspace.logical_storage =
        torch::empty({workspace.row_capacity, topk}, options);
    workspace.physical_storage =
        torch::empty({workspace.row_capacity, topk}, options);
    workspace.extra_physical_storage =
        torch::empty({workspace.row_capacity, kExtraTopk}, options);
  }
  workspace.logical_indices = workspace.logical_storage.narrow(
      /*dim=*/0, /*start=*/0, /*length=*/num_query_rows);
  workspace.physical_indices = workspace.physical_storage.narrow(
      /*dim=*/0, /*start=*/0, /*length=*/num_query_rows);
  workspace.extra_physical_indices = workspace.extra_physical_storage.narrow(
      /*dim=*/0, /*start=*/0, /*length=*/num_query_rows);
  return workspace;
}

torch::Tensor dsv4_mate_all_compressed_indices(const torch::Tensor& reference) {
  constexpr int64_t kMateTopk = 512;
  thread_local c10::DeviceIndex cached_device = -1;
  thread_local torch::Tensor cached_indices;
  if (!reference.defined() || reference.device().is_cpu()) {
    return torch::Tensor();
  }
  if (cached_device != reference.device().index() ||
      !cached_indices.defined()) {
    cached_device = reference.device().index();
    cached_indices = torch::arange(kMateTopk,
                                   torch::TensorOptions()
                                       .device(reference.device())
                                       .dtype(torch::kInt32))
                         .view({1, kMateTopk});
  }
  return cached_indices;
}

void quant_scatter_indexer_cache(torch::Tensor& cache,
                                 torch::Tensor& scale_cache,
                                 const torch::Tensor& slot_mapping,
                                 const torch::Tensor& value) {
  if (!cache.defined() || !scale_cache.defined() || !slot_mapping.defined() ||
      !value.defined() || cache.numel() == 0 || scale_cache.numel() == 0 ||
      slot_mapping.numel() == 0 || value.numel() == 0) {
    return;
  }
  ::xllm::kernel::DeepseekV4IndexerCacheQuantScatterParams params;
  params.cache = cache;
  params.scale_cache = scale_cache;
  params.slot_mapping = slot_mapping;
  params.value = value;
  ::xllm::kernel::deepseek_v4_indexer_cache_quant_scatter(params);
}

torch::Tensor gather_indexer_cache(const torch::Tensor& cache,
                                   const torch::Tensor& scale_cache,
                                   const torch::Tensor& block_table,
                                   int64_t sequence_index,
                                   int64_t index_len,
                                   torch::ScalarType output_dtype) {
  if (!cache.defined() || !scale_cache.defined() || !block_table.defined() ||
      index_len <= 0 || block_table.dim() != 2 || sequence_index < 0 ||
      sequence_index >= block_table.size(0)) {
    return torch::Tensor();
  }
  ::xllm::kernel::DeepseekV4IndexerCacheGatherParams params;
  params.cache = cache;
  params.scale_cache = scale_cache;
  params.block_table = block_table.to(cache.device()).contiguous();
  params.sequence_index = sequence_index;
  params.kv_len = index_len;
  params.output_dtype = output_dtype;
  return ::xllm::kernel::deepseek_v4_indexer_cache_gather(params);
}

int64_t find_swa_cache_index(const DSAMetadata& attn_metadata,
                             int32_t layer_id,
                             size_t ordinal = 0) {
  if (attn_metadata.caches_info == nullptr || layer_id < 0 ||
      layer_id >= static_cast<int32_t>(attn_metadata.caches_info->size())) {
    return -1;
  }
  const auto& layer_caches = (*attn_metadata.caches_info)[layer_id];
  size_t seen = 0;
  for (size_t cache_idx = 0; cache_idx < layer_caches.size(); ++cache_idx) {
    if (layer_caches[cache_idx].type == DSACacheType::SLIDING_WINDOW) {
      if (seen == ordinal) {
        return static_cast<int64_t>(cache_idx);
      }
      ++seen;
    }
  }
  return -1;
}

torch::Tensor persistent_state_slots(const torch::Tensor& state_indices,
                                     int64_t sequence_index,
                                     int64_t state_blocks,
                                     int64_t state_rows,
                                     int64_t block_size,
                                     const torch::Device& device) {
  if (!state_indices.defined() || state_indices.dim() != 1 ||
      sequence_index < 0 || sequence_index >= state_indices.size(0) ||
      state_blocks <= 0 || state_rows <= 0 || block_size < state_rows) {
    return torch::Tensor();
  }
  torch::Tensor block_id = state_indices
                               .slice(/*dim=*/0,
                                      /*start=*/sequence_index,
                                      /*end=*/sequence_index + 1)
                               .to(device, torch::kLong, /*non_blocking=*/true)
                               .clamp(/*min=*/0, /*max=*/state_blocks - 1);
  torch::Tensor offsets = torch::arange(
      state_rows, torch::TensorOptions().device(device).dtype(torch::kLong));
  return block_id * block_size + offsets;
}

int64_t find_token_cache_index(const DSAMetadata& attn_metadata,
                               int32_t layer_id,
                               int64_t ratio,
                               size_t ordinal = 0) {
  if (attn_metadata.caches_info == nullptr || layer_id < 0 ||
      layer_id >= static_cast<int32_t>(attn_metadata.caches_info->size())) {
    return -1;
  }
  const auto& layer_caches = (*attn_metadata.caches_info)[layer_id];
  size_t seen = 0;
  for (size_t cache_idx = 0; cache_idx < layer_caches.size(); ++cache_idx) {
    if (layer_caches[cache_idx].type == DSACacheType::TOKEN &&
        effective_compress_ratio(layer_caches[cache_idx].ratio) == ratio) {
      if (seen == ordinal) {
        return static_cast<int64_t>(cache_idx);
      }
      ++seen;
    }
  }
  return -1;
}

torch::Tensor layer_cache_tensor(
    const std::vector<std::vector<torch::Tensor>>& tensors,
    int32_t layer_id,
    int64_t preferred_cache_idx) {
  if (layer_id < 0 || layer_id >= static_cast<int32_t>(tensors.size())) {
    return torch::Tensor();
  }
  const auto& layer_tensors = tensors[layer_id];
  if (preferred_cache_idx >= 0 &&
      preferred_cache_idx < static_cast<int64_t>(layer_tensors.size()) &&
      layer_tensors[preferred_cache_idx].defined()) {
    return layer_tensors[preferred_cache_idx];
  }
  for (const auto& tensor : layer_tensors) {
    if (tensor.defined()) {
      return tensor;
    }
  }
  return torch::Tensor();
}

std::pair<torch::Tensor, torch::Tensor> project_packed_pair(
    const torch::Tensor& input,
    const torch::Tensor& packed_weight,
    ReplicatedLinear& first,
    ReplicatedLinear& second,
    int64_t output_width) {
  if (!packed_weight.defined()) {
    CHECK(first && second);
    return {first->forward(input), second->forward(input)};
  }
  CHECK(packed_weight.dim() == 2 && packed_weight.size(0) == 2 * output_width &&
        packed_weight.size(1) == input.size(1));
  auto run_matmul = [&](const torch::Tensor& weight) {
    xllm::kernel::MatmulParams params;
    params.a = input;
    params.b = weight;
    params.bias = std::nullopt;
    return xllm::kernel::matmul(params);
  };
  if (input.size(0) == 1) {
    auto output = run_matmul(packed_weight);
    return {output.slice(/*dim=*/1, /*start=*/0, /*end=*/output_width),
            output.slice(
                /*dim=*/1,
                /*start=*/output_width,
                /*end=*/2 * output_width)};
  }
  return {run_matmul(packed_weight.slice(
              /*dim=*/0, /*start=*/0, /*end=*/output_width)),
          run_matmul(packed_weight.slice(
              /*dim=*/0,
              /*start=*/output_width,
              /*end=*/2 * output_width))};
}

}  // namespace

DSAttentionImpl::DSAttentionImpl(const ModelContext& context, int32_t layer_id)
    : DSAttentionImpl(context.get_model_args(),
                      context.get_quant_args(),
                      context.get_parallel_args(),
                      context.get_tensor_options(),
                      layer_id) {}

DSAttentionImpl::DSAttentionImpl(const ModelArgs& args,
                                 const QuantArgs& quant_args,
                                 const ParallelArgs& parallel_args,
                                 const torch::TensorOptions& options,
                                 int32_t layer_id)
    : num_heads_(args.n_heads()),
      hidden_dim_(args.hidden_size()),
      head_dim_(args.head_dim()),
      q_lora_rank_(args.q_lora_rank()),
      o_lora_rank_(args.o_lora_rank()),
      o_groups_(args.o_groups()),
      rope_head_dim_(args.rope_head_dim()),
      window_size_(args.window_size()),
      softmax_scale_(std::pow(static_cast<double>(args.head_dim()), -0.5)),
      eps_(args.rms_norm_eps()),
      layer_id_(std::max<int32_t>(layer_id, 0)) {
  CHECK_GT(num_heads_, 0);
  CHECK_GT(head_dim_, 0);
  CHECK_GT(q_lora_rank_, 0);
  CHECK_GT(o_lora_rank_, 0);
  CHECK_GT(o_groups_, 0);

  const int64_t tp_size = parallel_args.tp_group_->world_size();
  tp_rank_ = parallel_args.tp_group_->rank();
  tp_size_ = std::max<int64_t>(tp_size, 1);
  CHECK_EQ(num_heads_ % tp_size_, 0)
      << "DeepSeek-V4 MUSA attention requires num_heads divisible by TP size.";
  CHECK_EQ(o_groups_ % tp_size_, 0)
      << "DeepSeek-V4 MUSA attention requires o_groups divisible by TP size.";
  n_local_heads_ = num_heads_ / tp_size_;
  n_local_groups_ = o_groups_ / tp_size_;
  // The target model keeps ModelArgs::num_speculative_tokens at zero; the
  // outer speculative worker owns k.  It can nevertheless lazy-capture a
  // compact current+proposal q2 graph.  Reserve two rows unconditionally so
  // that target QKV/projection/attention paths keep using their explicit
  // out-workspaces instead of falling back to allocation-producing mm().
  // Ordinary decode still narrows these buffers to one row.
  decode_workspace_tokens_ =
      std::max<int64_t>(2, args.num_speculative_tokens() + 1);
  nope_head_dim_ = head_dim_ - rope_head_dim_;
  CHECK_GE(nope_head_dim_, 0);
  if (layer_id_ < static_cast<int32_t>(args.compress_ratios().size())) {
    compress_ratio_ =
        effective_compress_ratio(args.compress_ratios()[layer_id_]);
  } else {
    compress_ratio_ = 1;
  }
  compressor_coff_ = compress_ratio_ == 4 ? 2 : 1;
  index_n_heads_ = args.index_n_heads();
  index_head_dim_ = args.index_head_dim();
  index_topk_ = args.index_topk();
  if (const char* env = std::getenv("XLLM_DSV4_MUSA_INDEXER_TOPK_OVERRIDE")) {
    const int64_t override_topk = std::atoll(env);
    if (override_topk > 0) {
      index_topk_ = override_topk;
    }
  }
  if (compress_ratio_ == 4) {
    CHECK_GT(index_n_heads_, 0);
    CHECK_GT(index_head_dim_, 0);
    CHECK_GT(index_topk_, 0);
    CHECK_GE(index_head_dim_, rope_head_dim_);
    indexer_score_scale_ =
        std::pow(static_cast<double>(index_head_dim_), -0.5) *
        std::pow(static_cast<double>(index_n_heads_), -0.5);
  }

  if (quant_args.quant_method() != "" || !quant_args.quant_descs().empty()) {
    LOG(WARNING)
        << "DeepseekV4 MUSA attention fallback only guarantees unquantized "
           "weights. Quantized DeepSeek-V4 checkpoints need dedicated MUSA "
           "attention/projection kernels for production use.";
  }

  const int64_t hidden_size = args.hidden_size();
  // DeepSeek-V4 Pro keeps wo_a dense BF16 while its other projections use
  // block-wise FP8.  W4A8 checkpoints still provide an FP8 wo_a, so retain
  // the quantized path by default and opt into the dense path explicitly.
  q_a_proj_ = register_module("q_a_proj",
                              ReplicatedLinear(hidden_size,
                                               q_lora_rank_,
                                               /*bias=*/false,
                                               quant_args,
                                               options));
  q_layernorm_ =
      register_module("q_a_layernorm", RMSNorm(q_lora_rank_, eps_, options));
  q_b_proj_ = register_module("q_b_proj",
                              ColumnParallelLinear(q_lora_rank_,
                                                   num_heads_ * head_dim_,
                                                   false,
                                                   false,
                                                   quant_args,
                                                   parallel_args.tp_group_,
                                                   options));
  kv_proj_ = register_module("kv_proj",
                             ReplicatedLinear(hidden_size,
                                              head_dim_,
                                              /*bias=*/false,
                                              quant_args,
                                              options));
  kv_layernorm_ =
      register_module("kv_layernorm", RMSNorm(head_dim_, eps_, options));
  const char* dense_wo_a_env =
      std::getenv("XLLM_DSV4_MUSA_WO_A_DENSE");
  const bool use_dense_wo_a =
      dense_wo_a_env != nullptr && std::string(dense_wo_a_env) != "0" &&
      std::string(dense_wo_a_env) != "false" &&
      std::string(dense_wo_a_env) != "off";
  const QuantArgs dense_wo_a_quant_args;
  const QuantArgs& o_a_quant_args =
      use_dense_wo_a ? dense_wo_a_quant_args : quant_args;
  o_a_proj_ =
      register_module("o_a_proj",
                      ColumnParallelLinear(num_heads_ * head_dim_ / o_groups_,
                                           o_groups_ * o_lora_rank_,
                                           false,
                                           true,
                                           o_a_quant_args,
                                           parallel_args.tp_group_,
                                           options));
  o_b_proj_ = register_module("o_b_proj",
                              RowParallelLinear(o_groups_ * o_lora_rank_,
                                                hidden_size,
                                                false,
                                                true,
                                                /*reduce=*/true,
                                                quant_args,
                                                parallel_args.tp_group_,
                                                options));
  attn_sink_ = register_parameter(
      "attn_sink",
      torch::zeros({n_local_heads_}, options.dtype(torch::kFloat32)),
      /*requires_grad=*/false);
  if (compress_ratio_ == 4 || compress_ratio_ == 128) {
    const QuantArgs empty_quant_args;
    const int64_t compressor_out_dim = compressor_coff_ * head_dim_;
    compressor_wkv_ = register_module("compressor_wkv",
                                      ReplicatedLinear(hidden_size,
                                                       compressor_out_dim,
                                                       /*bias=*/false,
                                                       empty_quant_args,
                                                       options));
    compressor_wgate_ = register_module("compressor_wgate",
                                        ReplicatedLinear(hidden_size,
                                                         compressor_out_dim,
                                                         /*bias=*/false,
                                                         empty_quant_args,
                                                         options));
    compressor_norm_ =
        register_module("compressor_norm", RMSNorm(head_dim_, eps_, options));
    compressor_ape_ =
        register_parameter("compressor_ape",
                           torch::empty({compress_ratio_, compressor_out_dim},
                                        options.dtype(torch::kFloat32)),
                           /*requires_grad=*/false);
  }
  if (compress_ratio_ == 4) {
    const QuantArgs empty_quant_args;
    const int64_t indexer_compressor_out_dim = 2 * index_head_dim_;
    indexer_wq_b_ =
        register_module("indexer_wq_b",
                        ReplicatedLinear(q_lora_rank_,
                                         index_n_heads_ * index_head_dim_,
                                         /*bias=*/false,
                                         quant_args,
                                         options));
    indexer_weights_proj_ = register_module("indexer_weights_proj",
                                            ReplicatedLinear(hidden_size,
                                                             index_n_heads_,
                                                             /*bias=*/false,
                                                             empty_quant_args,
                                                             options));
    indexer_compressor_wkv_ =
        register_module("indexer_compressor_wkv",
                        ReplicatedLinear(hidden_size,
                                         indexer_compressor_out_dim,
                                         /*bias=*/false,
                                         empty_quant_args,
                                         options));
    indexer_compressor_wgate_ =
        register_module("indexer_compressor_wgate",
                        ReplicatedLinear(hidden_size,
                                         indexer_compressor_out_dim,
                                         /*bias=*/false,
                                         empty_quant_args,
                                         options));
    indexer_compressor_norm_ = register_module(
        "indexer_compressor_norm", RMSNorm(index_head_dim_, eps_, options));
    indexer_compressor_ape_ =
        register_parameter("indexer_compressor_ape",
                           torch::empty({4, indexer_compressor_out_dim},
                                        options.dtype(torch::kFloat32)),
                           /*requires_grad=*/false);
    indexer_hadamard_ =
        register_buffer("indexer_hadamard",
                        create_normalized_hadamard(
                            index_head_dim_, options.dtype(torch::kFloat32)));
  }
  q_rms_gamma_ = register_buffer("q_rms_gamma",
                                 torch::ones({head_dim_},
                                             torch::TensorOptions()
                                                 .dtype(options.dtype())
                                                 .device(options.device())));
}

std::vector<std::pair<int64_t, int64_t>> DSAttentionImpl::build_query_ranges(
    const DSAMetadata& attn_metadata,
    int64_t total_tokens) const {
  std::vector<std::pair<int64_t, int64_t>> ranges;
  // The model-owned target Graph currently rebuilds the first real q2 capture
  // from a stale cumulative host carrier: [0, 1], even though Q/position and
  // the executor topology contain one sequence with two validation tokens.
  // This exact shape cannot describe an ordinary two-request decode (that is
  // [1, 1]) and its final cumulative boundary is short of total_tokens, so it
  // is safe to recover the one missing proposal row locally.
  const bool stale_compact_q2_graph_metadata =
      attn_metadata.is_acl_graph && total_tokens == 2 &&
      attn_metadata.q_seq_lens_host.size() == 2 &&
      attn_metadata.q_seq_lens_host.front() == 0 &&
      attn_metadata.q_seq_lens_host.back() == 1;
  if (total_tokens > 1 && layer_id_ == 0) {
    LOG_FIRST_N(INFO, 16)
        << "[DSV4_MUSA_QUERY_RANGE_SHAPE] total_tokens=" << total_tokens
        << " max_query_len=" << attn_metadata.max_query_len
        << " num_speculative_tokens="
        << attn_metadata.num_speculative_tokens
        << " is_acl_graph=" << attn_metadata.is_acl_graph
        << " host_q_lens="
        << i64_prefix_to_string(attn_metadata.q_seq_lens_host);
  }
  // Compact MTP validation is one sequence containing current + proposal
  // tokens. Runtime Graph metadata may retain a one-token host q-len from the
  // preceding decode step even though its fixed token/position tensors and
  // q_max_seq_len describe the full (k + 1) validation width. Trust the
  // explicit speculative shape contract here; otherwise attention returns
  // one row for a two-row Q/KV tensor, drops the proposal, and inverse RoPE
  // observes input=1 vs cos=2.
  if (stale_compact_q2_graph_metadata ||
      (total_tokens > 1 && attn_metadata.max_query_len == total_tokens)) {
    ranges.emplace_back(0, total_tokens);
    return ranges;
  }
  if (attn_metadata.num_speculative_tokens > 0 &&
      total_tokens == attn_metadata.num_speculative_tokens + 1) {
    ranges.emplace_back(0, total_tokens);
    return ranges;
  }
  // Keep a shape-only fallback for model-owned MTP graph metadata. During a
  // first lazy capture the host q-len can still describe the preceding
  // one-token decode while the persistent Q/KV/position tensors already have
  // the two-token validation shape. A single metadata row cannot represent an
  // ordinary multi-request decode, so consuming all graph tokens is
  // unambiguous and prevents silently dropping the proposal row.
  if (total_tokens > 1 && attn_metadata.q_seq_lens_host.size() == 1 &&
      attn_metadata.q_seq_lens_host.front() < total_tokens) {
    ranges.emplace_back(0, total_tokens);
    return ranges;
  }
  if (!attn_metadata.q_seq_lens_host.empty()) {
    ranges.reserve(attn_metadata.q_seq_lens_host.size());
    int64_t start = 0;
    for (int64_t len : attn_metadata.q_seq_lens_host) {
      ranges.emplace_back(start, std::min<int64_t>(start + len, total_tokens));
      start += len;
    }
    return ranges;
  }
  auto cu = tensor_to_i64_vector(attn_metadata.actual_seq_lengths_query);
  if (cu.size() > 1 && cu.front() == 0) {
    ranges.reserve(cu.size() - 1);
    for (size_t i = 0; i + 1 < cu.size(); ++i) {
      ranges.emplace_back(cu[i], cu[i + 1]);
    }
    return ranges;
  }

  auto lens = tensor_to_i64_vector(attn_metadata.seq_lens_q);
  if (lens.empty()) {
    lens = tensor_to_i64_vector(attn_metadata.q_seq_lens);
  }
  if (!lens.empty()) {
    int64_t start = 0;
    for (int64_t len : lens) {
      ranges.emplace_back(start, std::min<int64_t>(start + len, total_tokens));
      start += len;
    }
    return ranges;
  }

  ranges.emplace_back(0, total_tokens);
  return ranges;
}

std::vector<int64_t> DSAttentionImpl::build_kv_lens(
    const DSAMetadata& attn_metadata,
    size_t num_sequences,
    const std::vector<std::pair<int64_t, int64_t>>& query_ranges) const {
  std::vector<int64_t> kv_lens = attn_metadata.kv_seq_lens_host;
  if (kv_lens.empty()) {
    kv_lens = tensor_to_i64_vector(attn_metadata.actual_seq_lengths_kv);
  }
  if (kv_lens.empty()) {
    kv_lens = tensor_to_i64_vector(attn_metadata.seq_lens);
  }
  if (kv_lens.size() > num_sequences) {
    kv_lens.resize(num_sequences);
  }
  while (kv_lens.size() < num_sequences) {
    const size_t idx = kv_lens.size();
    kv_lens.push_back(query_ranges[idx].second - query_ranges[idx].first);
  }
  return kv_lens;
}

torch::Tensor DSAttentionImpl::gather_cache(const torch::Tensor& cache,
                                            const torch::Tensor& block_table,
                                            int64_t sequence_index,
                                            int64_t kv_len) const {
  if (!cache.defined() || !block_table.defined() || kv_len <= 0) {
    return torch::Tensor();
  }
  if (block_table.dim() == 0 || sequence_index < 0 ||
      sequence_index >= block_table.size(0)) {
    return torch::Tensor();
  }
  CHECK_GE(cache.dim(), 3) << "DeepSeek-V4 MUSA cache expects block layout.";
  const int64_t block_size = cache.size(1);
  const int64_t num_blocks = cache.size(0);
  if (dsv4_musa_fused_cache_gather_enabled() && block_table.dim() == 2 &&
      (block_table.scalar_type() == torch::kInt32 ||
       block_table.scalar_type() == torch::kInt64) &&
      cache.is_contiguous()) {
    const int64_t gather_len =
        std::min<int64_t>(kv_len, block_table.size(1) * block_size);
    if (gather_len > 0) {
      ::xllm::kernel::DeepseekV4GatherCacheParams params;
      params.cache = cache;
      params.block_table = block_table.to(cache.device()).contiguous();
      params.sequence_index = sequence_index;
      params.kv_len = kv_len;
      auto gathered = ::xllm::kernel::deepseek_v4_gather_cache(params);
      if (gathered.defined() && gathered.size(-1) > head_dim_) {
        gathered = gathered
                       .slice(/*dim=*/-1,
                              /*start=*/0,
                              /*end=*/head_dim_)
                       .contiguous();
      }
      return gathered;
    }
  }
  auto row = block_table.index({sequence_index})
                 .to(torch::kCPU)
                 .to(torch::kLong)
                 .contiguous();
  std::vector<int64_t> flat_indices;
  flat_indices.reserve(static_cast<size_t>(kv_len));
  for (int64_t pos = 0; pos < kv_len; ++pos) {
    const int64_t table_idx = pos / block_size;
    if (table_idx >= row.numel()) {
      break;
    }
    int64_t block_id = row[table_idx].item<int64_t>();
    int64_t flat = block_id * block_size + (pos % block_size);
    if ((flat < 0 || flat >= num_blocks * block_size) && block_id > 0) {
      flat = (block_id - 1) * block_size + (pos % block_size);
    }
    if (flat >= 0 && flat < num_blocks * block_size) {
      flat_indices.push_back(flat);
    }
  }
  if (flat_indices.empty()) {
    return torch::Tensor();
  }
  auto idx = torch::tensor(
      flat_indices,
      torch::TensorOptions().dtype(torch::kLong).device(cache.device()));
  auto flat_cache = cache.view({-1, cache.size(cache.dim() - 1)});
  auto gathered = flat_cache.index_select(/*dim=*/0, idx);
  if (gathered.size(-1) > head_dim_) {
    gathered = gathered
                   .slice(/*dim=*/-1,
                          /*start=*/0,
                          /*end=*/head_dim_)
                   .contiguous();
  }
  return gathered;
}

torch::Tensor DSAttentionImpl::paged_dense_attention(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const torch::Tensor& kv_seq_lens,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& compressed_cache,
    const torch::Tensor& compressed_block_table,
    int64_t compressed_kv_len) const {
  if (!dsv4_musa_paged_dense_decode_enabled() ||
      !dsv4_musa_fused_dense_decode_enabled()) {
    return torch::Tensor();
  }
  if (!q.defined() || !cache.defined() || !block_table.defined() ||
      kv_len <= 0 || q.dim() != 3 || q.size(0) != 1 || block_table.dim() != 2 ||
      sequence_index < 0 || sequence_index >= block_table.size(0) ||
      cache.dim() < 3 || !cache.is_contiguous()) {
    return torch::Tensor();
  }
  constexpr int64_t kFlashMlaRopeHeadDim = 64;
  const int64_t cache_width = cache.size(cache.dim() - 1);
  const bool cache_width_compatible =
      cache_width == q.size(2) ||
      cache_width == q.size(2) + kFlashMlaRopeHeadDim;
  if (!cache_width_compatible || q.scalar_type() != cache.scalar_type()) {
    return torch::Tensor();
  }
  if (block_table.scalar_type() != torch::kInt32 &&
      block_table.scalar_type() != torch::kInt64) {
    return torch::Tensor();
  }

  const bool use_paged_compressed = compressed_kv_len > 0 &&
                                    compressed_cache.defined() &&
                                    compressed_block_table.defined();
  if (use_paged_compressed &&
      (compressed_cache.dim() < 3 || !compressed_cache.is_contiguous() ||
       (compressed_cache.size(compressed_cache.dim() - 1) != q.size(2) &&
        compressed_cache.size(compressed_cache.dim() - 1) !=
            q.size(2) + kFlashMlaRopeHeadDim) ||
       compressed_cache.scalar_type() != q.scalar_type() ||
       compressed_block_table.dim() != 2 || sequence_index < 0 ||
       sequence_index >= compressed_block_table.size(0) ||
       (compressed_block_table.scalar_type() != torch::kInt32 &&
        compressed_block_table.scalar_type() != torch::kInt64))) {
    return torch::Tensor();
  }

  torch::Tensor cmp_2d;
  if (compressed_kv.defined() && compressed_kv.numel() > 0) {
    if (compressed_kv.size(compressed_kv.dim() - 1) != q.size(2)) {
      return torch::Tensor();
    }
    cmp_2d = compressed_kv.reshape(
        {-1, compressed_kv.size(compressed_kv.dim() - 1)});
  }

  const int64_t max_total_len = dsv4_musa_paged_dense_decode_max_total_len();
  if (max_total_len > 0) {
    const int64_t effective_kv_len =
        std::min<int64_t>(kv_len, block_table.size(1) * cache.size(1));
    const int64_t kv_window_len =
        window_size_ > 0 ? std::min<int64_t>(effective_kv_len, window_size_)
                         : effective_kv_len;
    const int64_t compressed_len =
        (cmp_2d.defined() ? cmp_2d.size(0) : 0) +
        (use_paged_compressed ? compressed_kv_len : 0);
    const int64_t total_len = kv_window_len + compressed_len;
    if (total_len > max_total_len) {
      if (dsv4_musa_trace_enabled()) {
        LOG(INFO) << "[DSV4_MUSA_TRACE] paged_dense_attention_fallback "
                  << "total_len=" << total_len
                  << " max_total_len=" << max_total_len
                  << " kv_window_len=" << kv_window_len
                  << " compressed_len=" << compressed_len;
      }
      return torch::Tensor();
    }
  }

  ::xllm::kernel::DeepseekV4PagedAttentionDecodeParams params;
  params.q = q.contiguous();
  params.cache = cache;
  params.block_table = block_table;
  params.sequence_index = sequence_index;
  params.kv_len = kv_len;
  params.kv_seq_lens = kv_seq_lens;
  params.window_size = window_size_;
  params.compressed_kv =
      cmp_2d.defined() ? cmp_2d.to(q.dtype()).contiguous() : torch::Tensor();
  params.compressed_cache =
      use_paged_compressed ? compressed_cache : torch::Tensor();
  params.compressed_block_table =
      use_paged_compressed ? compressed_block_table : torch::Tensor();
  params.compressed_sequence_index = sequence_index;
  params.compressed_kv_len =
      use_paged_compressed ? compressed_kv_len : int64_t{0};
  params.attn_sink = attn_sink_.defined() ? device_float32_contiguous_if_needed(
                                                attn_sink_, q.device())
                                          : torch::Tensor();
  params.softmax_scale = softmax_scale_;
  if (decode_paged_attention_output_.defined() &&
      decode_paged_attention_output_.sizes() == q.sizes() &&
      decode_paged_attention_output_.scalar_type() == q.scalar_type() &&
      decode_paged_attention_output_.device() == q.device()) {
    params.output = decode_paged_attention_output_;
  }
  if (dsv4_musa_flashmla_fuse_sink_wo_a_enabled() &&
      decode_flashmla_retained_mass_.defined()) {
    params.retained_mass_output = decode_flashmla_retained_mass_;
  }
  return ::xllm::kernel::deepseek_v4_paged_attention_decode(params);
}

torch::Tensor DSAttentionImpl::mate_sparse_attention(
    const torch::Tensor& q,
    const torch::Tensor& packed_cache,
    const torch::Tensor& logical_indices,
    const torch::Tensor& compressed_block_table,
    const torch::Tensor& extra_packed_cache,
    const torch::Tensor& swa_block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const std::optional<torch::Tensor>& output_tensor,
    const torch::Tensor& precomputed_physical_indices,
    const torch::Tensor& precomputed_extra_physical_indices) const {
  if (!q.defined() || q.size(0) <= 0 || !packed_cache.defined() ||
      !extra_packed_cache.defined() || !logical_indices.defined() ||
      !compressed_block_table.defined() || !swa_block_table.defined()) {
    return torch::Tensor();
  }
  if (logical_indices.dim() < 2 || logical_indices.size(0) != q.size(0)) {
    return torch::Tensor();
  }
  const int64_t effective_kv_len = std::max<int64_t>(kv_len, 0);
  const int64_t extra_len =
      std::min<int64_t>({window_size_, int64_t{128}, effective_kv_len});
  torch::Tensor physical_indices = precomputed_physical_indices;
  torch::Tensor extra_physical_indices = precomputed_extra_physical_indices;
  const bool use_precomputed_indices =
      physical_indices.defined() && extra_physical_indices.defined() &&
      physical_indices.scalar_type() == torch::kInt32 &&
      extra_physical_indices.scalar_type() == torch::kInt32 &&
      physical_indices.sizes() == logical_indices.sizes() &&
      extra_physical_indices.sizes() ==
          torch::IntArrayRef({logical_indices.size(0), int64_t{128}});
  if (!use_precomputed_indices) {
    auto logical_i32 = logical_indices.scalar_type() == torch::kInt32 &&
                               logical_indices.is_contiguous()
                           ? logical_indices
                           : logical_indices.to(torch::kInt32).contiguous();
    auto& index_workspace = dsv4_mate_dsa_index_workspace(
        logical_i32, logical_i32.size(0), logical_i32.size(-1));
    ::xllm::kernel::DeepseekV4PrepareMateDsaIndicesParams index_params;
    index_params.logical_indices = logical_i32;
    index_params.compressed_block_table = compressed_block_table.contiguous();
    index_params.swa_block_table = swa_block_table.contiguous();
    index_params.sequence_index = sequence_index;
    index_params.kv_len = effective_kv_len;
    index_params.window_size = window_size_;
    index_params.block_size = packed_cache.size(1);
    index_params.physical_indices = index_workspace.physical_indices;
    index_params.extra_physical_indices =
        index_workspace.extra_physical_indices;
    std::tie(physical_indices, extra_physical_indices) =
        ::xllm::kernel::deepseek_v4_prepare_mate_dsa_indices(index_params);
  }

  ::xllm::kernel::DeepseekV4MateSparseAttentionParams params;
  params.q = q;
  params.packed_cache = packed_cache;
  params.physical_indices = physical_indices;
  params.topk_length = std::min<int64_t>(
      {logical_indices.size(-1),
       index_topk_,
       effective_kv_len / std::max<int64_t>(compress_ratio_, 1)});
  params.extra_packed_cache = extra_packed_cache;
  params.extra_physical_indices = extra_physical_indices;
  params.extra_topk_length = extra_len;
  // At long context every compact row is already capped at topk=512 and
  // extra=128.  In that case the scalar lengths are identical, so let
  // MODEL1 use its scalar-length ABI.  Besides avoiding unnecessary work,
  // this removes the capture-unsafe torch::arange from the 2.5K batched q2
  // path.  Short contexts still need exact per-row causal lengths.
  const int64_t first_row_kv_len =
      std::max<int64_t>(effective_kv_len - q.size(0) + 1, 0);
  const bool batched_lengths_are_saturated =
      first_row_kv_len / std::max<int64_t>(compress_ratio_, 1) >=
          std::min<int64_t>(logical_indices.size(-1), index_topk_) &&
      first_row_kv_len >= std::min<int64_t>(window_size_, int64_t{128});
  if (q.size(0) > 1 && !batched_lengths_are_saturated) {
    // Compact MTP verification carries current+proposal positions as one
    // batch. Each query row sees one more KV token than the preceding row.
    // Keep these lengths on device so Mate MODEL1 can execute one batched
    // call instead of q_len scalar calls and host-side workspace copies.
    auto row_kv_lengths = torch::arange(
        effective_kv_len - q.size(0) + 1,
        effective_kv_len + 1,
        torch::TensorOptions().device(q.device()).dtype(torch::kInt32));
    row_kv_lengths.clamp_min_(0);
    params.topk_lengths =
        torch::floor_divide(row_kv_lengths,
                            std::max<int64_t>(compress_ratio_, 1))
            .clamp(/*min=*/0,
                   /*max=*/std::min<int64_t>(logical_indices.size(-1),
                                             index_topk_))
            .contiguous();
    params.extra_topk_lengths =
        row_kv_lengths
            .clamp(/*min=*/0,
                   /*max=*/std::min<int64_t>(window_size_, int64_t{128}))
            .contiguous();
  }
  params.attn_sink = attn_sink_.defined() ? device_float32_contiguous_if_needed(
                                                attn_sink_, q.device())
                                          : torch::Tensor();
  params.softmax_scale = softmax_scale_;
  params.output = output_tensor;
  auto output =
      ::xllm::kernel::deepseek_v4_mate_sparse_attention_decode(params);
  // Full packed-cache verification materializes the selected KV rows on the
  // device.  Restrict the opt-in diagnostic to the first C4 layer so it can
  // be used on long-context speculative requests without turning every one
  // of the 40 compressed-attention layers into a synchronizing reference
  // path.  The production path is unchanged when VERIFY is disabled.
  if (output.defined() && dsv4_musa_mate_fused_dsa_verify_enabled() &&
      layer_id_ == 2) {
    auto main_kv = dequantize_mate_model1_rows(packed_cache, physical_indices);
    auto extra_kv =
        dequantize_mate_model1_rows(extra_packed_cache, extra_physical_indices);
    std::vector<torch::Tensor> selected_parts;
    if (main_kv.defined() && main_kv.numel() > 0) {
      selected_parts.push_back(main_kv);
    }
    if (extra_kv.defined() && extra_kv.numel() > 0) {
      selected_parts.push_back(extra_kv);
    }
    if (!selected_parts.empty()) {
      auto selected_kv = selected_parts.size() == 1
                             ? selected_parts.front()
                             : torch::cat(selected_parts, /*dim=*/0);
      auto packed_reference = selected_kv_attention_reference(
          q, selected_kv, params.attn_sink, softmax_scale_);
      if (packed_reference.defined()) {
        auto diff =
            (output.to(torch::kFloat32) - packed_reference.to(torch::kFloat32))
                .abs();
        LOG(INFO) << "[DSV4_MATE_DSA_PACKED_VERIFY] layer=" << layer_id_
                  << " main_rows=" << main_kv.size(0)
                  << " extra_rows=" << extra_kv.size(0)
                  << " max_abs=" << diff.max().item<float>()
                  << " mean_abs=" << diff.mean().item<float>();
      }
    }
  }
  return output.defined() ? output.contiguous() : torch::Tensor();
}

torch::Tensor DSAttentionImpl::dense_attention(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& compressed_kv,
    const torch::Tensor& compressed_indices,
    bool causal,
    int64_t q_abs_start,
    bool use_full_kv) const {
  if (!kv.defined() || kv.numel() == 0) {
    return torch::zeros_like(q);
  }
  if (dsv4_musa_mate_prefill_trace_enabled() && causal && use_full_kv) {
    LOG(INFO) << "[DSV4_MATE_PREFILL_ROUTE] layer=" << layer_id_
              << " q=" << tensor_sizes_string(q)
              << " kv=" << tensor_sizes_string(kv)
              << " compressed=" << tensor_sizes_string(compressed_kv)
              << " indices_defined=" << compressed_indices.defined();
  }
  // Sequence-parallel prefill projects only this rank's query rows while
  // gathering global KV rows. Mate's local sparse-prefill AOT is compiled for
  // a 64-head ABI. TP8/TP4 owns fewer heads, so pad the local q and sink to
  // that ABI, then crop the result back to the local heads. This avoids the
  // Torch composite C4 fallback without changing the numerical path for
  // unsupported shapes: a missing artifact or rejected ABI still returns an
  // undefined tensor and reaches the established fallback below.
  if (sequence_parallel_context_ != nullptr && causal && use_full_kv &&
      q.dim() == 3 && q.size(1) > 0 && q.size(1) <= 64 && q.size(2) == 512 &&
      kv.dim() == 2 && kv.size(1) == 512 && q_abs_start >= 0 &&
      q_abs_start + q.size(0) <= kv.size(0) &&
      (q.size(0) != kv.size(0) || q_abs_start != 0) &&
      (compress_ratio_ == 1 || compress_ratio_ == 4 ||
       compress_ratio_ == 128)) {
    ::xllm::kernel::DeepseekV4MateLocalSparsePrefillParams params;
    constexpr int64_t kMateLocalHeads = 64;
    auto q_local = q.contiguous();
    if (q_local.size(1) == kMateLocalHeads) {
      params.q = q_local;
    } else {
      params.q =
          torch::zeros({q_local.size(0), kMateLocalHeads, q_local.size(2)},
                       q_local.options());
      params.q.slice(/*dim=*/1, 0, q_local.size(1)).copy_(q_local);
    }
    params.kv = kv.contiguous();
    // Short prefill can legitimately skip compressed-cache materialization
    // (the route still carries the layer's nominal C4/C128 ratio).  The Mate
    // local ABI has a C1 full-KV mode, so use that mode instead of rejecting
    // an otherwise valid full-KV request merely because compressed_kv is
    // undefined.  For long requests keep the actual layer ratio and metadata.
    const bool has_compressed_kv =
        compressed_kv.defined() && compressed_kv.numel() > 0;
    const int64_t local_compress_ratio =
        has_compressed_kv ? compress_ratio_ : 1;
    params.compressed_kv =
        has_compressed_kv ? compressed_kv.contiguous() : torch::Tensor();
    params.compressed_indices =
        local_compress_ratio == 4 && compressed_indices.defined()
            ? (compressed_indices.scalar_type() == torch::kInt32
                   ? compressed_indices.contiguous()
                   : compressed_indices.to(torch::kInt32).contiguous())
            : torch::Tensor();
    params.attn_sink = torch::full({kMateLocalHeads},
                                   -std::numeric_limits<float>::infinity(),
                                   q.options().dtype(torch::kFloat32));
    if (attn_sink_.defined()) {
      params.attn_sink.slice(/*dim=*/0, 0, q_local.size(1))
          .copy_(device_float32_contiguous_if_needed(attn_sink_, q.device()));
    }
    params.q_abs_start = q_abs_start;
    params.compress_ratio = local_compress_ratio;
    params.softmax_scale = softmax_scale_;
    params.output = torch::empty_like(params.q);
    auto local_sparse_prefill =
        ::xllm::kernel::deepseek_v4_mate_local_sparse_attention_prefill(params);
    if (local_sparse_prefill.defined()) {
      if (q_local.size(1) != kMateLocalHeads) {
        local_sparse_prefill =
            local_sparse_prefill.slice(/*dim=*/1, 0, q_local.size(1))
                .contiguous();
      }
      maybe_sync_attention_stage(
          layer_id_, "mate_local_sparse_prefill", local_sparse_prefill);
      LOG_FIRST_N(INFO, 1) << "[DSV4_MATE_LOCAL_PREFILL_PADDED] layer="
                           << layer_id_ << " q_tokens=" << q_local.size(0)
                           << " local_heads=" << q_local.size(1)
                           << " q_abs_start=" << q_abs_start
                           << " ratio=" << compress_ratio_;
      return local_sparse_prefill;
    }
  }
  // C4 uses the per-token compressed TopK plus a contiguous SWA tail. The
  // MUSA bridge merges both index streams and runs one Mate softmax.
  if (causal && use_full_kv && compress_ratio_ == 4 &&
      compressed_indices.defined() && compressed_kv.defined() &&
      compressed_kv.numel() > 0 && q.dim() == 3 && kv.dim() == 2 &&
      compressed_kv.dim() == 2 && compressed_indices.dim() == 2 &&
      q_abs_start == 0 && q.size(0) == kv.size(0)) {
    ::xllm::kernel::DeepseekV4MateC4SparsePrefillParams params;
    params.q = q.contiguous();
    params.kv = kv.contiguous();
    params.compressed_kv = compressed_kv.contiguous();
    params.compressed_indices =
        compressed_indices.to(torch::kInt32).contiguous();
    params.attn_sink =
        attn_sink_.defined()
            ? device_float32_contiguous_if_needed(attn_sink_, q.device())
            : torch::Tensor();
    params.softmax_scale = softmax_scale_;
    // Mate's prefill workspace is reused by consecutive sequences. Return
    // into sequence-owned storage so outputs retained by the caller cannot be
    // overwritten by the next FFI invocation.
    params.output = torch::empty_like(q);
    auto fused_prefill =
        ::xllm::kernel::deepseek_v4_mate_c4_sparse_attention_prefill(params);
    if (fused_prefill.defined()) {
      maybe_sync_attention_stage(layer_id_, "mate_c4_prefill", fused_prefill);
      return fused_prefill;
    }
  }
  // C128 prefill can use Mate's causal sequence-pack kernel directly.
  if (causal && use_full_kv && !compressed_indices.defined() &&
      compressed_kv.defined() && compressed_kv.numel() > 0 && q.dim() == 3 &&
      kv.dim() == 2 && compressed_kv.dim() == 2 && q_abs_start == 0 &&
      q.size(0) == kv.size(0)) {
    ::xllm::kernel::DeepseekV4MateSparsePrefillParams params;
    params.q = q.contiguous();
    params.kv = kv.contiguous();
    params.compressed_kv = compressed_kv.contiguous();
    params.attn_sink =
        attn_sink_.defined()
            ? device_float32_contiguous_if_needed(attn_sink_, q.device())
            : torch::Tensor();
    params.softmax_scale = softmax_scale_;
    params.output = torch::empty_like(q);
    auto fused_prefill =
        ::xllm::kernel::deepseek_v4_mate_sparse_attention_prefill(params);
    if (fused_prefill.defined()) {
      maybe_sync_attention_stage(layer_id_, "mate_c128_prefill", fused_prefill);
      return fused_prefill;
    }
  }
  const int64_t chunk_size = dsv4_musa_prefill_attention_chunk_size();
  if (causal && q.size(0) > chunk_size && chunk_size > 0) {
    std::vector<torch::Tensor> chunks;
    chunks.reserve(
        static_cast<size_t>((q.size(0) + chunk_size - 1) / chunk_size));
    for (int64_t start = 0; start < q.size(0); start += chunk_size) {
      const int64_t end = std::min<int64_t>(start + chunk_size, q.size(0));
      auto q_chunk = q.slice(/*dim=*/0, /*start=*/start, /*end=*/end);
      torch::Tensor index_chunk;
      if (compressed_indices.defined() && compressed_indices.dim() >= 2 &&
          compressed_indices.size(0) >= end) {
        index_chunk =
            compressed_indices.slice(/*dim=*/0, /*start=*/start, /*end=*/end);
      }
      chunks.push_back(dense_attention(q_chunk,
                                       kv,
                                       compressed_kv,
                                       index_chunk,
                                       causal,
                                       q_abs_start + start,
                                       use_full_kv));
    }
    return torch::cat(chunks, /*dim=*/0);
  }

  auto kv_2d = kv.reshape({-1, kv.size(kv.dim() - 1)}).to(q.dtype());
  const int64_t full_kv_len = kv_2d.size(0);
  int64_t kv_start_abs = 0;
  if (!use_full_kv && window_size_ > 0 && kv_2d.size(0) > window_size_) {
    kv_start_abs = kv_2d.size(0) - window_size_;
    kv_2d = kv_2d.slice(/*dim=*/0,
                        /*start=*/kv_2d.size(0) - window_size_,
                        /*end=*/kv_2d.size(0));
  }
  maybe_sync_attention_stage(layer_id_, "dense_kv_prepare", kv_2d);
  torch::Tensor cmp_2d;
  const bool has_compressed = compressed_kv.defined() &&
                              compressed_kv.numel() > 0 &&
                              (compress_ratio_ == 4 || compress_ratio_ == 128);
  if (has_compressed) {
    cmp_2d = compressed_kv.reshape(
        {-1, compressed_kv.size(compressed_kv.dim() - 1)});
    maybe_sync_attention_stage(layer_id_, "dense_compressed_prepare", cmp_2d);
  }

  const bool has_compressed_indices =
      compressed_indices.defined() && compressed_indices.numel() > 0;
  if (dsv4_musa_fused_dense_decode_enabled() && q.size(0) == 1 && !causal &&
      !has_compressed_indices && q.dim() == 3 && kv_2d.dim() == 2 &&
      kv_2d.size(1) == q.size(2) &&
      (!has_compressed || (cmp_2d.dim() == 2 && cmp_2d.size(1) == q.size(2)))) {
    ::xllm::kernel::DeepseekV4DenseAttentionDecodeParams params;
    params.q = q.contiguous();
    params.kv = kv_2d.contiguous();
    params.compressed_kv =
        has_compressed ? cmp_2d.to(q.dtype()).contiguous() : torch::Tensor();
    params.attn_sink =
        attn_sink_.defined()
            ? device_float32_contiguous_if_needed(attn_sink_, q.device())
            : torch::Tensor();
    params.softmax_scale = softmax_scale_;
    return ::xllm::kernel::deepseek_v4_dense_attention_decode(params);
  }

  auto q_h = q.permute({1, 0, 2}).contiguous().to(torch::kFloat32);
  auto kv_fp32 = kv_2d.to(torch::kFloat32);
  auto ori_scores =
      torch::matmul(q_h, kv_fp32.transpose(0, 1).unsqueeze(0)) * softmax_scale_;
  maybe_sync_attention_stage(layer_id_, "dense_ori_scores", ori_scores);
  if (causal) {
    const int64_t q_len = q.size(0);
    const int64_t kv_len = kv_2d.size(0);
    auto q_pos =
        torch::arange(
            q_len,
            torch::TensorOptions().dtype(torch::kLong).device(q.device()))
            .unsqueeze(1);
    auto k_pos =
        torch::arange(
            kv_len,
            torch::TensorOptions().dtype(torch::kLong).device(q.device()))
            .unsqueeze(0);
    auto q_abs = q_pos + q_abs_start;
    auto k_abs = k_pos + kv_start_abs;
    auto mask = k_abs.le(q_abs);
    if (window_size_ > 0) {
      mask = mask.logical_and(k_abs.ge(q_abs - (window_size_ - 1)));
    }
    ori_scores =
        ori_scores.masked_fill(mask.logical_not().unsqueeze(0),
                               -std::numeric_limits<float>::infinity());
    maybe_sync_attention_stage(layer_id_, "dense_causal_mask", ori_scores);
  }
  auto value_fp32 = kv_fp32;
  torch::Tensor cmp_scores;
  torch::Tensor cmp_fp32;
  if (has_compressed) {
    cmp_fp32 = cmp_2d.to(torch::kFloat32);
    cmp_scores = torch::matmul(q_h, cmp_fp32.transpose(0, 1).unsqueeze(0)) *
                 softmax_scale_;
    maybe_sync_attention_stage(layer_id_, "dense_cmp_scores", cmp_scores);
    if (causal) {
      const int64_t q_len = q.size(0);
      auto q_pos =
          torch::arange(
              q_len,
              torch::TensorOptions().dtype(torch::kLong).device(q.device()))
              .unsqueeze(1);
      auto q_abs = q_pos + q_abs_start;
      auto cmp_pos =
          torch::arange(
              cmp_2d.size(0),
              torch::TensorOptions().dtype(torch::kLong).device(q.device()))
              .unsqueeze(0);
      auto valid_cmp = cmp_pos.lt((q_abs + 1) / compress_ratio_);
      cmp_scores =
          cmp_scores.masked_fill(valid_cmp.logical_not().unsqueeze(0),
                                 -std::numeric_limits<float>::infinity());
      maybe_sync_attention_stage(
          layer_id_, "dense_cmp_causal_mask", cmp_scores);
    }
    if (has_compressed_indices && compressed_indices.dim() == 2 &&
        compressed_indices.size(0) == q.size(0)) {
      auto indices =
          compressed_indices.to(torch::kLong).to(q.device()).contiguous();
      auto valid_indices =
          indices.ge(0).logical_and(indices.lt(cmp_2d.size(0)));
      // Map padding to a dedicated sentinel column. Mapping it to row 0 and
      // scattering valid_indices lets trailing false entries overwrite a
      // legitimate TopK hit at compressed row 0.
      auto sentinel_indices = torch::full_like(indices, cmp_2d.size(0));
      auto safe_indices =
          torch::where(valid_indices, indices, sentinel_indices);
      auto topk_mask = torch::zeros(
          {q.size(0), cmp_2d.size(0) + 1},
          torch::TensorOptions().dtype(torch::kBool).device(q.device()));
      topk_mask = topk_mask.scatter(
          /*dim=*/1, safe_indices, torch::ones_like(valid_indices));
      topk_mask = topk_mask.slice(/*dim=*/1, /*start=*/0, cmp_2d.size(0));
      cmp_scores =
          cmp_scores.masked_fill(topk_mask.logical_not().unsqueeze(0),
                                 -std::numeric_limits<float>::infinity());
      maybe_sync_attention_stage(layer_id_, "dense_cmp_topk_mask", cmp_scores);
    }
  }
  auto max_scores = std::get<0>(ori_scores.max(/*dim=*/-1, /*keepdim=*/true));
  if (cmp_scores.defined()) {
    auto cmp_max = std::get<0>(cmp_scores.max(/*dim=*/-1, /*keepdim=*/true));
    max_scores = torch::max(max_scores, cmp_max);
  }
  auto exp_scores = torch::exp(ori_scores - max_scores);
  auto denom = exp_scores.sum(/*dim=*/-1, /*keepdim=*/true);
  torch::Tensor exp_cmp_scores;
  if (cmp_scores.defined()) {
    exp_cmp_scores = torch::exp(cmp_scores - max_scores);
    denom = denom + exp_cmp_scores.sum(/*dim=*/-1, /*keepdim=*/true);
  }
  if (attn_sink_.defined()) {
    auto sink =
        device_float32_contiguous_if_needed(attn_sink_, ori_scores.device())
            .view({n_local_heads_, 1, 1});
    denom = denom + torch::exp(sink - max_scores);
  }
  auto inv_denom = denom.reciprocal();
  auto probs = exp_scores * inv_denom;
  maybe_sync_attention_stage(layer_id_, "dense_probs", probs);
  auto ctx = torch::matmul(probs, value_fp32.unsqueeze(0));
  maybe_sync_attention_stage(layer_id_, "dense_ctx_ori", ctx);
  if (exp_cmp_scores.defined()) {
    auto cmp_probs = exp_cmp_scores * inv_denom;
    std::vector<torch::Tensor> cmp_ctx_heads;
    cmp_ctx_heads.reserve(static_cast<size_t>(cmp_probs.size(0)));
    auto cmp_value = cmp_fp32.contiguous();
    for (int64_t head = 0; head < cmp_probs.size(0); ++head) {
      cmp_ctx_heads.push_back(torch::matmul(
          cmp_probs.select(/*dim=*/0, /*index=*/head).contiguous(), cmp_value));
    }
    auto cmp_ctx = torch::stack(cmp_ctx_heads, /*dim=*/0);
    maybe_sync_attention_stage(layer_id_, "dense_ctx_cmp_matmul", cmp_ctx);
    std::vector<torch::Tensor> merged_ctx_heads;
    merged_ctx_heads.reserve(static_cast<size_t>(ctx.size(0)));
    auto ctx_value = ctx.contiguous();
    auto cmp_ctx_value = cmp_ctx.contiguous();
    for (int64_t head = 0; head < ctx_value.size(0); ++head) {
      merged_ctx_heads.push_back(ctx_value.select(/*dim=*/0, /*index=*/head) +
                                 cmp_ctx_value.select(/*dim=*/0,
                                                      /*index=*/head));
    }
    ctx = torch::stack(merged_ctx_heads, /*dim=*/0);
    maybe_sync_attention_stage(layer_id_, "dense_ctx_cmp_add", ctx);
    maybe_sync_attention_stage(layer_id_, "dense_ctx_cmp", ctx);
  }
  auto ctx_cast = ctx.to(q.dtype());
  maybe_sync_attention_stage(layer_id_, "dense_ctx_cast", ctx_cast);
  auto out = ctx_cast.permute({1, 0, 2}).contiguous();
  maybe_sync_attention_stage(layer_id_, "dense_out", out);
  return out;
}

torch::Tensor DSAttentionImpl::compress_prefill_sequence(
    const torch::Tensor& hidden_states,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    size_t sequence_index,
    int64_t prefix_snapshot_tokens,
    int64_t cached_prefix_tokens,
    const torch::Tensor& projected_kv,
    const torch::Tensor& projected_score) {
  if (!(compress_ratio_ == 4 || compress_ratio_ == 128) ||
      (!compressor_wkv_gate_weight_loaded_ &&
       (!compressor_wkv_ || !compressor_wgate_)) ||
      !compressor_norm_ || !compressor_ape_loaded_ ||
      !hidden_states.defined() || hidden_states.numel() == 0) {
    return torch::Tensor();
  }
  CHECK_EQ(projected_kv.defined(), projected_score.defined());
  torch::Tensor kv_projection;
  torch::Tensor score_projection;
  if (projected_kv.defined()) {
    kv_projection = projected_kv;
    score_projection = projected_score;
  } else {
    std::tie(kv_projection, score_projection) =
        project_packed_pair(hidden_states,
                            compressor_wkv_gate_weight_,
                            compressor_wkv_,
                            compressor_wgate_,
                            compressor_coff_ * head_dim_);
  }
  if (!projected_kv.defined() && sequence_parallel_context_ != nullptr &&
      hidden_states.size(0) == sequence_parallel_context_->local_valid_tokens) {
    CHECK_EQ(kv_projection.scalar_type(), score_projection.scalar_type());
    const int64_t kv_width = kv_projection.size(1);
    auto packed_projection =
        torch::cat({contiguous_if_needed(kv_projection),
                    contiguous_if_needed(score_projection)},
                   /*dim=*/1);
    packed_projection = dsv4_musa_sp::gather_global(
        dsv4_musa_sp::pad_local(packed_projection, *sequence_parallel_context_),
        *sequence_parallel_context_);
    kv_projection = packed_projection.slice(
        /*dim=*/1, /*start=*/0, /*end=*/kv_width);
    score_projection = packed_projection.slice(
        /*dim=*/1, /*start=*/kv_width, /*end=*/packed_projection.size(1));
  }
  // The fused pool kernel accumulates K/V in FP32 internally and accepts
  // BF16/FP16 input. Keep the projection dtype on that path instead of
  // materializing an FP32 tensor only to cast the pooled result back.
  auto kv_full = dsv4_musa_fused_compress_pool_enabled()
                     ? contiguous_if_needed(kv_projection)
                     : to_float32_contiguous_if_needed(kv_projection);
  maybe_sync_attention_stage(layer_id_, "compress_prefill_wkv", kv_full);
  auto score_full = to_float32_contiguous_if_needed(score_projection);
  maybe_sync_attention_stage(layer_id_, "compress_prefill_wgate", score_full);
  auto ape =
      device_float32_contiguous_if_needed(compressor_ape_, score_full.device());

  const int64_t state_rows = compressor_coff_ * compress_ratio_;
  const int64_t state_dim = compressor_coff_ * head_dim_;
  if (sequence_index >= compressor_kv_state_.size()) {
    compressor_kv_state_.resize(sequence_index + 1);
    compressor_score_state_.resize(sequence_index + 1);
  }
  auto state_options = hidden_states.options().dtype(torch::kFloat32);
  if (sequence_index >= prefix_compressor_kv_state_.size()) {
    prefix_compressor_kv_state_.resize(sequence_index + 1);
    prefix_compressor_score_state_.resize(sequence_index + 1);
  }
  prefix_compressor_kv_state_[sequence_index] = torch::Tensor();
  prefix_compressor_score_state_[sequence_index] = torch::Tensor();
  int64_t output_block_offset = 0;
  torch::Tensor effective_cos = cos;
  torch::Tensor effective_sin = sin;
  if (cached_prefix_tokens > 0) {
    CHECK_EQ(cached_prefix_tokens % compress_ratio_, 0)
        << "DeepSeek-V4 cached prefix must end on a compression boundary";
    CHECK_LT(sequence_index, compressor_kv_state_.size());
    CHECK_LT(sequence_index, compressor_score_state_.size());
    const auto& restored_kv_state = compressor_kv_state_[sequence_index];
    const auto& restored_score_state =
        compressor_score_state_[sequence_index];
    CHECK(restored_kv_state.defined() && restored_score_state.defined())
        << "DeepSeek-V4 cached prefix compressor state was not restored";
    CHECK_EQ(restored_kv_state.size(0), state_rows);
    CHECK_EQ(restored_kv_state.size(1), state_dim);
    CHECK_EQ(restored_score_state.size(0), state_rows);
    CHECK_EQ(restored_score_state.size(1), state_dim);
    if (compress_ratio_ == 4) {
      // C4 output N consumes the first coefficient from block N-1 and the
      // second coefficient from block N. Prefix KV pages do not retain the
      // raw projections of block N-1, but the persistent boundary state does.
      // Prepend that one block, batch-compress the suffix, and discard the
      // synthetic first output so the remaining rows exactly continue C4.
      auto previous_kv =
          restored_kv_state
              .slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
              .to(kv_full.scalar_type());
      auto previous_score =
          restored_score_state
              .slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_) -
          ape;
      kv_full = torch::cat({previous_kv, kv_full}, /*dim=*/0);
      score_full = torch::cat({previous_score, score_full}, /*dim=*/0);
      output_block_offset = 1;
      if (cos.defined() && sin.defined() && cos.size(0) > 0 &&
          sin.size(0) > 0) {
        effective_cos = torch::cat(
            {cos.slice(/*dim=*/0, /*start=*/0, /*end=*/1), cos}, /*dim=*/0);
        effective_sin = torch::cat(
            {sin.slice(/*dim=*/0, /*start=*/0, /*end=*/1), sin}, /*dim=*/0);
      }
    }
  }
  const int64_t seq_len = kv_full.size(0);
  const int64_t cutoff = seq_len - (seq_len % compress_ratio_);
  if (prefix_snapshot_tokens > 0 && prefix_snapshot_tokens <= seq_len &&
      prefix_snapshot_tokens % compress_ratio_ == 0) {
    auto snapshot_kv = torch::zeros({state_rows, state_dim}, state_options);
    auto snapshot_score =
        torch::full({state_rows, state_dim},
                    -std::numeric_limits<float>::infinity(),
                    state_options);
    if (compress_ratio_ == 4 && prefix_snapshot_tokens >= compress_ratio_) {
      snapshot_kv.slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
          .copy_(kv_full.slice(/*dim=*/0,
                               /*start=*/prefix_snapshot_tokens -
                                   compress_ratio_,
                               /*end=*/prefix_snapshot_tokens));
      snapshot_score
          .slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
          .copy_(score_full.slice(/*dim=*/0,
                                  /*start=*/prefix_snapshot_tokens -
                                      compress_ratio_,
                                  /*end=*/prefix_snapshot_tokens) +
                 ape);
    }
    prefix_compressor_kv_state_[sequence_index] =
        snapshot_kv.contiguous();
    prefix_compressor_score_state_[sequence_index] =
        snapshot_score.contiguous();
  }
  auto kv_state = torch::zeros({state_rows, state_dim}, state_options);
  auto score_state = torch::full({state_rows, state_dim},
                                 -std::numeric_limits<float>::infinity(),
                                 state_options);
  const int64_t remainder = seq_len - cutoff;
  if (compress_ratio_ == 4) {
    if (cutoff >= compress_ratio_) {
      kv_state.slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
          .copy_(kv_full.slice(/*dim=*/0,
                               /*start=*/cutoff - compress_ratio_,
                               /*end=*/cutoff));
      score_state.slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
          .copy_(score_full.slice(/*dim=*/0,
                                  /*start=*/cutoff - compress_ratio_,
                                  /*end=*/cutoff) +
                 ape);
    }
    if (remainder > 0) {
      kv_state
          .slice(/*dim=*/0,
                 /*start=*/compress_ratio_,
                 /*end=*/compress_ratio_ + remainder)
          .copy_(kv_full.slice(/*dim=*/0, /*start=*/cutoff, /*end=*/seq_len));
      score_state
          .slice(/*dim=*/0,
                 /*start=*/compress_ratio_,
                 /*end=*/compress_ratio_ + remainder)
          .copy_(score_full.slice(/*dim=*/0,
                                  /*start=*/cutoff,
                                  /*end=*/seq_len) +
                 ape.slice(/*dim=*/0, /*start=*/0, /*end=*/remainder));
    }
  } else if (remainder > 0) {
    kv_state.slice(/*dim=*/0, /*start=*/0, /*end=*/remainder)
        .copy_(kv_full.slice(/*dim=*/0, /*start=*/cutoff, /*end=*/seq_len));
    score_state.slice(/*dim=*/0, /*start=*/0, /*end=*/remainder)
        .copy_(score_full.slice(/*dim=*/0, /*start=*/cutoff, /*end=*/seq_len) +
               ape.slice(/*dim=*/0, /*start=*/0, /*end=*/remainder));
  }
  compressor_kv_state_[sequence_index] = kv_state.contiguous();
  compressor_score_state_[sequence_index] = score_state.contiguous();

  if (cutoff <= 0) {
    return torch::Tensor();
  }

  auto kv = kv_full.slice(/*dim=*/0, /*start=*/0, /*end=*/cutoff);
  auto score = score_full.slice(/*dim=*/0, /*start=*/0, /*end=*/cutoff);
  const int64_t blocks = cutoff / compress_ratio_;
  kv = kv.view({blocks, compress_ratio_, compressor_coff_ * head_dim_});
  score = score.view({blocks, compress_ratio_, compressor_coff_ * head_dim_}) +
          ape.unsqueeze(0);

  torch::Tensor compressed;
  if (dsv4_musa_fused_compress_pool_enabled()) {
    ::xllm::kernel::DeepseekV4CompressPoolParams params;
    params.kv = kv_full;
    params.score = score_full;
    params.ape = ape;
    params.compress_ratio = compress_ratio_;
    params.head_dim = head_dim_;
    params.compressor_coeff = compressor_coff_;
    compressed = ::xllm::kernel::deepseek_v4_compress_pool(params);
    maybe_sync_attention_stage(
        layer_id_, "compress_prefill_fused_pool", compressed);
  }
  if (!compressed.defined()) {
    torch::Tensor pooled_kv;
    torch::Tensor pooled_score;
    if (compress_ratio_ == 4) {
      auto kv_options = kv.options();
      auto score_options = score.options();
      pooled_kv =
          torch::zeros({blocks, compress_ratio_ * 2, head_dim_}, kv_options);
      pooled_score = torch::full({blocks, compress_ratio_ * 2, head_dim_},
                                 -std::numeric_limits<float>::infinity(),
                                 score_options);
      pooled_kv.slice(/*dim=*/1, /*start=*/compress_ratio_)
          .copy_(kv.slice(/*dim=*/2, /*start=*/head_dim_));
      pooled_score.slice(/*dim=*/1, /*start=*/compress_ratio_)
          .copy_(score.slice(/*dim=*/2, /*start=*/head_dim_));
      if (blocks > 1) {
        pooled_kv.slice(/*dim=*/0, /*start=*/1)
            .slice(/*dim=*/1, /*start=*/0, /*end=*/compress_ratio_)
            .copy_(kv.slice(/*dim=*/0, /*start=*/0, /*end=*/blocks - 1)
                       .slice(/*dim=*/2, /*start=*/0, /*end=*/head_dim_));
        pooled_score.slice(/*dim=*/0, /*start=*/1)
            .slice(/*dim=*/1, /*start=*/0, /*end=*/compress_ratio_)
            .copy_(score.slice(/*dim=*/0, /*start=*/0, /*end=*/blocks - 1)
                       .slice(/*dim=*/2, /*start=*/0, /*end=*/head_dim_));
      }
    } else {
      pooled_kv = kv;
      pooled_score = score;
    }
    auto weights = torch::softmax(pooled_score, /*dim=*/1);
    maybe_sync_attention_stage(layer_id_, "compress_prefill_softmax", weights);
    compressed = (pooled_kv * weights).sum(/*dim=*/1);
  }
  compressed = compressed.to(hidden_states.dtype());
  compressed = std::get<0>(compressor_norm_->forward(compressed));
  maybe_sync_attention_stage(layer_id_, "compress_prefill_norm", compressed);
  if (effective_cos.defined() && effective_sin.defined() &&
      effective_cos.numel() >= blocks * rope_head_dim_ &&
      effective_sin.numel() >= blocks * rope_head_dim_) {
    auto cos_slice =
        effective_cos.slice(/*dim=*/0, /*start=*/0, /*end=*/blocks);
    auto sin_slice =
        effective_sin.slice(/*dim=*/0, /*start=*/0, /*end=*/blocks);
    compressed = apply_interleaved_partial_rope(compressed,
                                                nope_head_dim_,
                                                rope_head_dim_,
                                                cos_slice,
                                                sin_slice,
                                                /*inverse=*/false,
                                                torch::Tensor(),
                                                "compress_prefill");
    maybe_sync_attention_stage(layer_id_, "compress_prefill_rope", compressed);
  }
  fp8_act_quant_roundtrip_inplace(
      compressed, nope_head_dim_, /*block_size=*/64);
  maybe_sync_attention_stage(
      layer_id_, "compress_prefill_fp8_roundtrip", compressed);
  if (output_block_offset > 0) {
    CHECK_GE(compressed.size(0), output_block_offset);
    compressed = compressed.slice(
        /*dim=*/0, /*start=*/output_block_offset, /*end=*/compressed.size(0));
  }
  return compressed;
}

torch::Tensor DSAttentionImpl::compress_decode_step(
    const torch::Tensor& hidden_step,
    int64_t start_pos,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    size_t sequence_index) {
  if (!(compress_ratio_ == 4 || compress_ratio_ == 128) ||
      (!compressor_wkv_gate_weight_loaded_ &&
       (!compressor_wkv_ || !compressor_wgate_)) ||
      !compressor_norm_ || !compressor_ape_loaded_ || !hidden_step.defined() ||
      hidden_step.numel() == 0 || hidden_step.size(0) != 1 || start_pos < 0) {
    return torch::Tensor();
  }

  const int64_t state_rows = compressor_coff_ * compress_ratio_;
  const int64_t state_dim = compressor_coff_ * head_dim_;
  if (sequence_index >= compressor_kv_state_.size()) {
    compressor_kv_state_.resize(sequence_index + 1);
    compressor_score_state_.resize(sequence_index + 1);
  }
  auto state_options = hidden_step.options().dtype(torch::kFloat32);
  if (!compressor_kv_state_[sequence_index].defined() ||
      compressor_kv_state_[sequence_index].dim() != 2 ||
      compressor_kv_state_[sequence_index].size(0) != state_rows ||
      compressor_kv_state_[sequence_index].size(1) != state_dim) {
    compressor_kv_state_[sequence_index] =
        torch::zeros({state_rows, state_dim}, state_options);
  }
  if (!compressor_score_state_[sequence_index].defined() ||
      compressor_score_state_[sequence_index].dim() != 2 ||
      compressor_score_state_[sequence_index].size(0) != state_rows ||
      compressor_score_state_[sequence_index].size(1) != state_dim) {
    compressor_score_state_[sequence_index] =
        torch::full({state_rows, state_dim},
                    -std::numeric_limits<float>::infinity(),
                    state_options);
  }

  auto& kv_state = compressor_kv_state_[sequence_index];
  auto& score_state = compressor_score_state_[sequence_index];
  auto [kv_projection, score_projection] =
      project_packed_pair(hidden_step,
                          compressor_wkv_gate_weight_,
                          compressor_wkv_,
                          compressor_wgate_,
                          compressor_coff_ * head_dim_);
  auto kv_step = to_float32_contiguous_if_needed(kv_projection);
  maybe_sync_attention_stage(layer_id_, "compress_decode_wkv", kv_step);
  auto score_step = to_float32_contiguous_if_needed(score_projection);
  maybe_sync_attention_stage(layer_id_, "compress_decode_wgate", score_step);
  auto ape =
      device_float32_contiguous_if_needed(compressor_ape_, score_step.device());
  const int64_t ratio_pos = start_pos % compress_ratio_;
  const bool should_compress = (start_pos + 1) % compress_ratio_ == 0;
  torch::Tensor compressed;
  bool fused_state_updated = false;
  bool fused_state_rotated = false;
  torch::Tensor exact_pooled_kv;
  torch::Tensor exact_pooled_score;
  const bool use_fused_decode =
      dsv4_musa_fused_compress_decode_enabled() && kv_state.is_contiguous() &&
      score_state.is_contiguous() && kv_step.is_contiguous() &&
      score_step.is_contiguous() && ape.is_contiguous() &&
      kv_state.scalar_type() == torch::kFloat32 &&
      score_state.scalar_type() == torch::kFloat32 &&
      kv_step.scalar_type() == torch::kFloat32 &&
      score_step.scalar_type() == torch::kFloat32 &&
      ape.scalar_type() == torch::kFloat32;
  if (use_fused_decode && compress_ratio_ == 4) {
    if (should_compress) {
      exact_pooled_kv =
          torch::empty({2 * compress_ratio_, head_dim_}, state_options);
      exact_pooled_score = torch::empty_like(exact_pooled_kv);
    }
    fused_state_updated =
        ::xllm::kernel::musa::deepseek_v4_compress_c4_update_and_prepare(
            kv_state,
            score_state,
            kv_step,
            score_step,
            ape,
            start_pos,
            exact_pooled_kv,
            exact_pooled_score);
    fused_state_rotated = fused_state_updated && should_compress;
    if (fused_state_updated && !should_compress) {
      return torch::Tensor();
    }
  }
  if (use_fused_decode && !fused_state_updated) {
    ::xllm::kernel::DeepseekV4CompressDecodeParams params;
    params.kv_state = kv_state;
    params.score_state = score_state;
    params.kv_step = kv_step;
    params.score_step = score_step;
    params.ape = ape;
    params.compress_ratio = compress_ratio_;
    params.head_dim = head_dim_;
    params.compressor_coeff = compressor_coff_;
    params.absolute_position = start_pos;
    // The fused exp/reduction is numerically close to Torch but changes the
    // long autoregressive trajectory. Keep the exact Torch boundary pool and
    // fuse only the per-token state update.
    params.compute_boundary_output = false;
    compressed = ::xllm::kernel::deepseek_v4_compress_decode(params);
    fused_state_updated = true;
    maybe_sync_attention_stage(
        layer_id_, "compress_decode_fused_pool", kv_state);
    if (!should_compress) {
      return torch::Tensor();
    }
  }

  if (!compressed.defined()) {
    if (!fused_state_updated) {
      auto score_with_ape = score_step + ape.index({ratio_pos}).unsqueeze(0);
      if (compress_ratio_ == 4) {
        kv_state.index_put_({compress_ratio_ + ratio_pos}, kv_step.squeeze(0));
        score_state.index_put_({compress_ratio_ + ratio_pos},
                               score_with_ape.squeeze(0));
      } else {
        kv_state.index_put_({ratio_pos}, kv_step.squeeze(0));
        score_state.index_put_({ratio_pos}, score_with_ape.squeeze(0));
      }
    }
    if (!should_compress) {
      return torch::Tensor();
    }

    torch::Tensor pooled_kv;
    torch::Tensor pooled_score;
    if (compress_ratio_ == 4) {
      if (exact_pooled_kv.defined() && exact_pooled_score.defined()) {
        pooled_kv = exact_pooled_kv;
        pooled_score = exact_pooled_score;
      } else {
        pooled_kv = torch::cat(
            {kv_state.slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
                 .slice(/*dim=*/1, /*start=*/0, /*end=*/head_dim_),
             kv_state.slice(/*dim=*/0, /*start=*/compress_ratio_)
                 .slice(/*dim=*/1, /*start=*/head_dim_)},
            /*dim=*/0);
        pooled_score = torch::cat(
            {score_state.slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
                 .slice(/*dim=*/1, /*start=*/0, /*end=*/head_dim_),
             score_state.slice(/*dim=*/0, /*start=*/compress_ratio_)
                 .slice(/*dim=*/1, /*start=*/head_dim_)},
            /*dim=*/0);
      }
    } else {
      pooled_kv = kv_state;
      pooled_score = score_state;
    }

    auto weights = torch::softmax(pooled_score, /*dim=*/0);
    maybe_sync_attention_stage(layer_id_, "compress_decode_softmax", weights);
    if (dsv4_musa_fused_c4_weighted_sum_enabled()) {
      auto candidate = torch::empty({1, head_dim_}, state_options);
      if (::xllm::kernel::musa::deepseek_v4_compress_c4_weighted_sum(
              pooled_kv, weights, candidate)) {
        compressed = candidate;
      }
    }
    if (!compressed.defined()) {
      compressed = (pooled_kv * weights).sum(/*dim=*/0).unsqueeze(0);
    }
    if (compress_ratio_ == 4 && !fused_state_rotated) {
      kv_state.slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
          .copy_(kv_state.slice(/*dim=*/0, /*start=*/compress_ratio_));
      score_state.slice(/*dim=*/0, /*start=*/0, /*end=*/compress_ratio_)
          .copy_(score_state.slice(/*dim=*/0, /*start=*/compress_ratio_));
    }
  }
  compressed = compressed.to(hidden_step.dtype());
  compressed = std::get<0>(compressor_norm_->forward(compressed));
  maybe_sync_attention_stage(layer_id_, "compress_decode_norm", compressed);
  if (cos.defined() && sin.defined() && cos.size(0) > 0 && sin.size(0) > 0) {
    auto cos_slice = cos.slice(/*dim=*/0, /*start=*/0, /*end=*/1);
    auto sin_slice = sin.slice(/*dim=*/0, /*start=*/0, /*end=*/1);
    compressed = apply_interleaved_partial_rope(compressed,
                                                nope_head_dim_,
                                                rope_head_dim_,
                                                cos_slice,
                                                sin_slice,
                                                /*inverse=*/false,
                                                torch::Tensor(),
                                                "compress_decode");
    maybe_sync_attention_stage(layer_id_, "compress_decode_rope", compressed);
  }
  fp8_act_quant_roundtrip_inplace(
      compressed, nope_head_dim_, /*block_size=*/64);
  maybe_sync_attention_stage(
      layer_id_, "compress_decode_fp8_roundtrip", compressed);
  return compressed;
}

torch::Tensor DSAttentionImpl::compress_indexer_prefill_sequence(
    const torch::Tensor& hidden_states,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    size_t sequence_index,
    int64_t prefix_snapshot_tokens,
    int64_t cached_prefix_tokens,
    const torch::Tensor& projected_kv,
    const torch::Tensor& projected_score) {
  constexpr int64_t kCompressRatio = 4;
  constexpr int64_t kCompressorCoff = 2;
  if (compress_ratio_ != kCompressRatio ||
      (!indexer_compressor_wkv_gate_weight_loaded_ &&
       (!indexer_compressor_wkv_ || !indexer_compressor_wgate_)) ||
      !indexer_compressor_norm_ || !indexer_compressor_ape_loaded_ ||
      !hidden_states.defined() || hidden_states.numel() == 0) {
    return torch::Tensor();
  }

  CHECK_EQ(projected_kv.defined(), projected_score.defined());
  torch::Tensor kv_projection;
  torch::Tensor score_projection;
  if (projected_kv.defined()) {
    kv_projection = projected_kv;
    score_projection = projected_score;
  } else {
    std::tie(kv_projection, score_projection) =
        project_packed_pair(hidden_states,
                            indexer_compressor_wkv_gate_weight_,
                            indexer_compressor_wkv_,
                            indexer_compressor_wgate_,
                            2 * index_head_dim_);
  }
  if (!projected_kv.defined() && sequence_parallel_context_ != nullptr &&
      hidden_states.size(0) == sequence_parallel_context_->local_valid_tokens) {
    CHECK_EQ(kv_projection.scalar_type(), score_projection.scalar_type());
    const int64_t kv_width = kv_projection.size(1);
    auto packed_projection =
        torch::cat({contiguous_if_needed(kv_projection),
                    contiguous_if_needed(score_projection)},
                   /*dim=*/1);
    packed_projection = dsv4_musa_sp::gather_global(
        dsv4_musa_sp::pad_local(packed_projection, *sequence_parallel_context_),
        *sequence_parallel_context_);
    kv_projection = packed_projection.slice(
        /*dim=*/1, /*start=*/0, /*end=*/kv_width);
    score_projection = packed_projection.slice(
        /*dim=*/1, /*start=*/kv_width, /*end=*/packed_projection.size(1));
  }
  auto kv_full = dsv4_musa_fused_compress_pool_enabled()
                     ? contiguous_if_needed(kv_projection)
                     : to_float32_contiguous_if_needed(kv_projection);
  auto score_full = to_float32_contiguous_if_needed(score_projection);
  auto ape = device_float32_contiguous_if_needed(indexer_compressor_ape_,
                                                 score_full.device());

  const int64_t state_rows = kCompressorCoff * kCompressRatio;
  const int64_t state_dim = kCompressorCoff * index_head_dim_;
  if (sequence_index >= indexer_kv_state_.size()) {
    indexer_kv_state_.resize(sequence_index + 1);
    indexer_score_state_.resize(sequence_index + 1);
  }
  auto state_options = hidden_states.options().dtype(torch::kFloat32);
  if (sequence_index >= prefix_indexer_kv_state_.size()) {
    prefix_indexer_kv_state_.resize(sequence_index + 1);
    prefix_indexer_score_state_.resize(sequence_index + 1);
  }
  prefix_indexer_kv_state_[sequence_index] = torch::Tensor();
  prefix_indexer_score_state_[sequence_index] = torch::Tensor();
  int64_t output_block_offset = 0;
  torch::Tensor effective_cos = cos;
  torch::Tensor effective_sin = sin;
  if (cached_prefix_tokens > 0) {
    CHECK_EQ(cached_prefix_tokens % kCompressRatio, 0)
        << "DeepSeek-V4 cached prefix must end on an indexer boundary";
    CHECK_LT(sequence_index, indexer_kv_state_.size());
    CHECK_LT(sequence_index, indexer_score_state_.size());
    const auto& restored_kv_state = indexer_kv_state_[sequence_index];
    const auto& restored_score_state = indexer_score_state_[sequence_index];
    CHECK(restored_kv_state.defined() && restored_score_state.defined())
        << "DeepSeek-V4 cached prefix indexer state was not restored";
    CHECK_EQ(restored_kv_state.size(0), state_rows);
    CHECK_EQ(restored_kv_state.size(1), state_dim);
    CHECK_EQ(restored_score_state.size(0), state_rows);
    CHECK_EQ(restored_score_state.size(1), state_dim);
    auto previous_kv =
        restored_kv_state
            .slice(/*dim=*/0, /*start=*/0, /*end=*/kCompressRatio)
            .to(kv_full.scalar_type());
    auto previous_score =
        restored_score_state
            .slice(/*dim=*/0, /*start=*/0, /*end=*/kCompressRatio) -
        ape;
    kv_full = torch::cat({previous_kv, kv_full}, /*dim=*/0);
    score_full = torch::cat({previous_score, score_full}, /*dim=*/0);
    output_block_offset = 1;
    if (cos.defined() && sin.defined() && cos.size(0) > 0 &&
        sin.size(0) > 0) {
      effective_cos = torch::cat(
          {cos.slice(/*dim=*/0, /*start=*/0, /*end=*/1), cos}, /*dim=*/0);
      effective_sin = torch::cat(
          {sin.slice(/*dim=*/0, /*start=*/0, /*end=*/1), sin}, /*dim=*/0);
    }
  }
  const int64_t seq_len = kv_full.size(0);
  const int64_t cutoff = seq_len - (seq_len % kCompressRatio);
  if (prefix_snapshot_tokens > 0 && prefix_snapshot_tokens <= seq_len &&
      prefix_snapshot_tokens % kCompressRatio == 0) {
    auto snapshot_kv = torch::zeros({state_rows, state_dim}, state_options);
    auto snapshot_score =
        torch::full({state_rows, state_dim},
                    -std::numeric_limits<float>::infinity(),
                    state_options);
    snapshot_kv.slice(/*dim=*/0, /*start=*/0, /*end=*/kCompressRatio)
        .copy_(kv_full.slice(/*dim=*/0,
                             /*start=*/prefix_snapshot_tokens - kCompressRatio,
                             /*end=*/prefix_snapshot_tokens));
    snapshot_score.slice(/*dim=*/0, /*start=*/0, /*end=*/kCompressRatio)
        .copy_(score_full.slice(
                   /*dim=*/0,
                   /*start=*/prefix_snapshot_tokens - kCompressRatio,
                   /*end=*/prefix_snapshot_tokens) +
               ape);
    prefix_indexer_kv_state_[sequence_index] = snapshot_kv.contiguous();
    prefix_indexer_score_state_[sequence_index] =
        snapshot_score.contiguous();
  }
  auto kv_state = torch::zeros({state_rows, state_dim}, state_options);
  auto score_state = torch::full({state_rows, state_dim},
                                 -std::numeric_limits<float>::infinity(),
                                 state_options);
  const int64_t remainder = seq_len - cutoff;
  if (cutoff >= kCompressRatio) {
    kv_state.slice(/*dim=*/0, /*start=*/0, /*end=*/kCompressRatio)
        .copy_(kv_full.slice(/*dim=*/0,
                             /*start=*/cutoff - kCompressRatio,
                             /*end=*/cutoff));
    score_state.slice(/*dim=*/0, /*start=*/0, /*end=*/kCompressRatio)
        .copy_(score_full.slice(/*dim=*/0,
                                /*start=*/cutoff - kCompressRatio,
                                /*end=*/cutoff) +
               ape);
  }
  if (remainder > 0) {
    kv_state
        .slice(/*dim=*/0,
               /*start=*/kCompressRatio,
               /*end=*/kCompressRatio + remainder)
        .copy_(kv_full.slice(/*dim=*/0, /*start=*/cutoff, /*end=*/seq_len));
    score_state
        .slice(/*dim=*/0,
               /*start=*/kCompressRatio,
               /*end=*/kCompressRatio + remainder)
        .copy_(score_full.slice(/*dim=*/0, /*start=*/cutoff, /*end=*/seq_len) +
               ape.slice(/*dim=*/0, /*start=*/0, /*end=*/remainder));
  }
  indexer_kv_state_[sequence_index] = kv_state.contiguous();
  indexer_score_state_[sequence_index] = score_state.contiguous();

  if (cutoff <= 0) {
    return torch::Tensor();
  }

  const int64_t blocks = cutoff / kCompressRatio;
  auto kv = kv_full.slice(/*dim=*/0, /*start=*/0, /*end=*/cutoff)
                .view({blocks, kCompressRatio, state_dim});
  auto score = score_full.slice(/*dim=*/0, /*start=*/0, /*end=*/cutoff)
                   .view({blocks, kCompressRatio, state_dim}) +
               ape.unsqueeze(0);
  torch::Tensor compressed;
  if (dsv4_musa_fused_compress_pool_enabled()) {
    ::xllm::kernel::DeepseekV4CompressPoolParams params;
    params.kv = kv_full;
    params.score = score_full;
    params.ape = ape;
    params.compress_ratio = kCompressRatio;
    params.head_dim = index_head_dim_;
    params.compressor_coeff = kCompressorCoff;
    compressed = ::xllm::kernel::deepseek_v4_compress_pool(params);
  }
  if (!compressed.defined()) {
    auto pooled_kv = torch::zeros(
        {blocks, kCompressRatio * kCompressorCoff, index_head_dim_},
        kv.options());
    auto pooled_score =
        torch::full({blocks, kCompressRatio * kCompressorCoff, index_head_dim_},
                    -std::numeric_limits<float>::infinity(),
                    score.options());
    pooled_kv.slice(/*dim=*/1, /*start=*/kCompressRatio)
        .copy_(kv.slice(/*dim=*/2, /*start=*/index_head_dim_));
    pooled_score.slice(/*dim=*/1, /*start=*/kCompressRatio)
        .copy_(score.slice(/*dim=*/2, /*start=*/index_head_dim_));
    if (blocks > 1) {
      pooled_kv.slice(/*dim=*/0, /*start=*/1)
          .slice(/*dim=*/1, /*start=*/0, /*end=*/kCompressRatio)
          .copy_(kv.slice(/*dim=*/0, /*start=*/0, /*end=*/blocks - 1)
                     .slice(/*dim=*/2, /*start=*/0, /*end=*/index_head_dim_));
      pooled_score.slice(/*dim=*/0, /*start=*/1)
          .slice(/*dim=*/1, /*start=*/0, /*end=*/kCompressRatio)
          .copy_(score.slice(/*dim=*/0, /*start=*/0, /*end=*/blocks - 1)
                     .slice(/*dim=*/2, /*start=*/0, /*end=*/index_head_dim_));
    }
    auto weights = torch::softmax(pooled_score, /*dim=*/1);
    compressed = (pooled_kv * weights).sum(/*dim=*/1);
  }
  compressed = compressed.to(hidden_states.dtype());
  compressed = std::get<0>(indexer_compressor_norm_->forward(compressed));
  if (effective_cos.defined() && effective_sin.defined() &&
      effective_cos.numel() >= blocks * rope_head_dim_ &&
      effective_sin.numel() >= blocks * rope_head_dim_) {
    compressed = apply_interleaved_partial_rope(
        compressed,
        index_head_dim_ - rope_head_dim_,
        rope_head_dim_,
        effective_cos.slice(/*dim=*/0, /*start=*/0, /*end=*/blocks),
        effective_sin.slice(/*dim=*/0, /*start=*/0, /*end=*/blocks),
        /*inverse=*/false,
        torch::Tensor(),
        "indexer_compress_prefill");
  }
  if (output_block_offset > 0) {
    CHECK_GE(compressed.size(0), output_block_offset);
    compressed = compressed.slice(
        /*dim=*/0, /*start=*/output_block_offset, /*end=*/compressed.size(0));
  }
  return apply_indexer_hadamard(compressed, indexer_hadamard_);
}

torch::Tensor DSAttentionImpl::compress_indexer_decode_step(
    const torch::Tensor& hidden_step,
    int64_t start_pos,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    size_t sequence_index) {
  constexpr int64_t kCompressRatio = 4;
  constexpr int64_t kCompressorCoff = 2;
  if (compress_ratio_ != kCompressRatio ||
      (!indexer_compressor_wkv_gate_weight_loaded_ &&
       (!indexer_compressor_wkv_ || !indexer_compressor_wgate_)) ||
      !indexer_compressor_norm_ || !indexer_compressor_ape_loaded_ ||
      !hidden_step.defined() || hidden_step.numel() == 0 ||
      hidden_step.size(0) != 1 || start_pos < 0) {
    return torch::Tensor();
  }

  const int64_t state_rows = kCompressorCoff * kCompressRatio;
  const int64_t state_dim = kCompressorCoff * index_head_dim_;
  if (sequence_index >= indexer_kv_state_.size()) {
    indexer_kv_state_.resize(sequence_index + 1);
    indexer_score_state_.resize(sequence_index + 1);
  }
  auto state_options = hidden_step.options().dtype(torch::kFloat32);
  if (!indexer_kv_state_[sequence_index].defined() ||
      indexer_kv_state_[sequence_index].dim() != 2 ||
      indexer_kv_state_[sequence_index].size(0) != state_rows ||
      indexer_kv_state_[sequence_index].size(1) != state_dim) {
    indexer_kv_state_[sequence_index] =
        torch::zeros({state_rows, state_dim}, state_options);
  }
  if (!indexer_score_state_[sequence_index].defined() ||
      indexer_score_state_[sequence_index].dim() != 2 ||
      indexer_score_state_[sequence_index].size(0) != state_rows ||
      indexer_score_state_[sequence_index].size(1) != state_dim) {
    indexer_score_state_[sequence_index] =
        torch::full({state_rows, state_dim},
                    -std::numeric_limits<float>::infinity(),
                    state_options);
  }

  auto& kv_state = indexer_kv_state_[sequence_index];
  auto& score_state = indexer_score_state_[sequence_index];
  auto [kv_projection, score_projection] =
      project_packed_pair(hidden_step,
                          indexer_compressor_wkv_gate_weight_,
                          indexer_compressor_wkv_,
                          indexer_compressor_wgate_,
                          2 * index_head_dim_);
  auto kv_step = kv_projection.to(torch::kFloat32).contiguous();
  auto score_step = score_projection.to(torch::kFloat32).contiguous();
  auto ape = device_float32_contiguous_if_needed(indexer_compressor_ape_,
                                                 score_step.device());
  const int64_t ratio_pos = start_pos % kCompressRatio;
  const bool should_compress = (start_pos + 1) % kCompressRatio == 0;
  torch::Tensor compressed;
  bool fused_state_updated = false;
  bool fused_state_rotated = false;
  torch::Tensor exact_pooled_kv;
  torch::Tensor exact_pooled_score;
  const bool use_fused_decode =
      dsv4_musa_fused_indexer_compress_decode_enabled() &&
      kv_state.is_contiguous() && score_state.is_contiguous() &&
      kv_step.is_contiguous() && score_step.is_contiguous() &&
      ape.is_contiguous() && kv_state.scalar_type() == torch::kFloat32 &&
      score_state.scalar_type() == torch::kFloat32 &&
      kv_step.scalar_type() == torch::kFloat32 &&
      score_step.scalar_type() == torch::kFloat32 &&
      ape.scalar_type() == torch::kFloat32;
  if (use_fused_decode) {
    if (should_compress) {
      exact_pooled_kv =
          torch::empty({2 * kCompressRatio, index_head_dim_}, state_options);
      exact_pooled_score = torch::empty_like(exact_pooled_kv);
    }
    fused_state_updated =
        ::xllm::kernel::musa::deepseek_v4_compress_c4_update_and_prepare(
            kv_state,
            score_state,
            kv_step,
            score_step,
            ape,
            start_pos,
            exact_pooled_kv,
            exact_pooled_score);
    fused_state_rotated = fused_state_updated && should_compress;
    if (fused_state_updated && !should_compress) {
      return torch::Tensor();
    }
  }
  if (use_fused_decode && !fused_state_updated) {
    ::xllm::kernel::DeepseekV4CompressDecodeParams params;
    params.kv_state = kv_state;
    params.score_state = score_state;
    params.kv_step = kv_step;
    params.score_step = score_step;
    params.ape = ape;
    params.compress_ratio = kCompressRatio;
    params.head_dim = index_head_dim_;
    params.compressor_coeff = kCompressorCoff;
    params.absolute_position = start_pos;
    params.compute_boundary_output = false;
    compressed = ::xllm::kernel::deepseek_v4_compress_decode(params);
    fused_state_updated = true;
    maybe_sync_attention_stage(
        layer_id_, "compress_indexer_decode_fused_pool", kv_state);
    if (!should_compress) {
      return torch::Tensor();
    }
  }

  if (!compressed.defined()) {
    if (!fused_state_updated) {
      auto score_with_ape = score_step + ape.index({ratio_pos}).unsqueeze(0);
      kv_state.index_put_({kCompressRatio + ratio_pos}, kv_step.squeeze(0));
      score_state.index_put_({kCompressRatio + ratio_pos},
                             score_with_ape.squeeze(0));
    }
    if (!should_compress) {
      return torch::Tensor();
    }

    auto pooled_kv = exact_pooled_kv.defined()
                         ? exact_pooled_kv
                         : torch::cat({kv_state
                                           .slice(/*dim=*/0,
                                                  /*start=*/0,
                                                  /*end=*/kCompressRatio)
                                           .slice(/*dim=*/1,
                                                  /*start=*/0,
                                                  /*end=*/index_head_dim_),
                                       kv_state
                                           .slice(/*dim=*/0,
                                                  /*start=*/kCompressRatio)
                                           .slice(/*dim=*/1,
                                                  /*start=*/index_head_dim_)},
                                      /*dim=*/0);
    auto pooled_score =
        exact_pooled_score.defined()
            ? exact_pooled_score
            : torch::cat({score_state
                              .slice(/*dim=*/0,
                                     /*start=*/0,
                                     /*end=*/kCompressRatio)
                              .slice(/*dim=*/1,
                                     /*start=*/0,
                                     /*end=*/index_head_dim_),
                          score_state
                              .slice(/*dim=*/0,
                                     /*start=*/kCompressRatio)
                              .slice(/*dim=*/1,
                                     /*start=*/index_head_dim_)},
                         /*dim=*/0);
    auto weights = torch::softmax(pooled_score, /*dim=*/0);
    if (dsv4_musa_fused_c4_weighted_sum_enabled()) {
      auto candidate = torch::empty({1, index_head_dim_}, state_options);
      if (::xllm::kernel::musa::deepseek_v4_compress_c4_weighted_sum(
              pooled_kv, weights, candidate)) {
        compressed = candidate;
      }
    }
    if (!compressed.defined()) {
      compressed = (pooled_kv * weights).sum(/*dim=*/0).unsqueeze(0);
    }
    if (!fused_state_rotated) {
      kv_state.slice(/*dim=*/0, /*start=*/0, /*end=*/kCompressRatio)
          .copy_(kv_state.slice(/*dim=*/0, /*start=*/kCompressRatio));
      score_state.slice(/*dim=*/0, /*start=*/0, /*end=*/kCompressRatio)
          .copy_(score_state.slice(/*dim=*/0, /*start=*/kCompressRatio));
    }
  }
  compressed = compressed.to(hidden_step.dtype());
  compressed = std::get<0>(indexer_compressor_norm_->forward(compressed));
  if (cos.defined() && sin.defined() && cos.size(0) > 0 && sin.size(0) > 0) {
    compressed = apply_interleaved_partial_rope(
        compressed,
        index_head_dim_ - rope_head_dim_,
        rope_head_dim_,
        cos.slice(/*dim=*/0, /*start=*/0, /*end=*/1),
        sin.slice(/*dim=*/0, /*start=*/0, /*end=*/1),
        /*inverse=*/false,
        torch::Tensor(),
        "indexer_compress_decode");
  }
  compressed = apply_indexer_hadamard(compressed, indexer_hadamard_);
  return compressed;
}

torch::Tensor DSAttentionImpl::build_indexer_topk(
    const torch::Tensor& qr,
    const torch::Tensor& hidden_states,
    const torch::Tensor& precomputed_head_weights,
    const torch::Tensor& precomputed_query,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    const torch::Tensor& index_kv,
    const torch::Tensor& index_cache,
    const torch::Tensor& index_scale_cache,
    const torch::Tensor& index_block_table,
    int64_t sequence_index,
    int64_t index_len,
    int64_t q_abs_start,
    const torch::Tensor& mate_compressed_block_table,
    const torch::Tensor& mate_swa_block_table,
    int64_t mate_kv_len,
    int64_t mate_window_size,
    int64_t mate_block_size,
    torch::Tensor* mate_physical_indices,
    torch::Tensor* mate_extra_physical_indices,
    const torch::Tensor& fused_output) {
  const bool has_precomputed_head_weights =
      precomputed_head_weights.defined() &&
      precomputed_head_weights.numel() > 0;
  const bool has_precomputed_query =
      precomputed_query.defined() && precomputed_query.numel() > 0;
  if (!dsv4_musa_indexer_enabled() ||
      (!indexer_wq_b_ && !q_indexer_b_weight_loaded_ &&
       !has_precomputed_query) ||
      (!indexer_weights_proj_ && !has_precomputed_head_weights) ||
      qr.numel() == 0 || index_len <= 0) {
    return torch::Tensor();
  }
  CHECK_EQ(qr.size(0), hidden_states.size(0));
  record_indexer_detail_boundary(0);

  const int64_t q_tokens = qr.size(0);
  const bool use_fused_topk = dsv4_musa_fused_indexer_topk_enabled() &&
                              q_tokens == 1 && index_cache.defined() &&
                              index_scale_cache.defined() &&
                              index_block_table.defined();
  torch::Tensor active_index_kv = index_kv;
  if (!use_fused_topk) {
    if (!active_index_kv.defined() || active_index_kv.numel() == 0) {
      active_index_kv = gather_indexer_cache(index_cache,
                                             index_scale_cache,
                                             index_block_table,
                                             sequence_index,
                                             index_len,
                                             hidden_states.scalar_type());
    }
    if (!active_index_kv.defined() || active_index_kv.numel() == 0) {
      return torch::Tensor();
    }
    CHECK_EQ(active_index_kv.size(-1), index_head_dim_);
  }
  const int64_t kv_tokens = index_len;
  torch::Tensor query;
  if (has_precomputed_query) {
    CHECK(precomputed_query.dim() == 3 &&
          precomputed_query.size(0) == q_tokens &&
          precomputed_query.size(1) == index_n_heads_ &&
          precomputed_query.size(2) == index_head_dim_)
        << "DeepSeek-V4 packed indexer query shape mismatch, expected ["
        << q_tokens << "," << index_n_heads_ << "," << index_head_dim_
        << "], got " << precomputed_query.sizes();
    query = precomputed_query;
  } else if (q_indexer_b_weight_loaded_) {
    const int64_t main_q_width = n_local_heads_ * head_dim_;
    xllm::kernel::MatmulParams params;
    params.a = qr;
    params.b = q_indexer_b_weight_.slice(
        /*dim=*/0,
        /*start=*/main_q_width,
        /*end=*/main_q_width + index_n_heads_ * index_head_dim_);
    params.bias = std::nullopt;
    query = xllm::kernel::matmul(params).view(
        {q_tokens, index_n_heads_, index_head_dim_});
  } else {
    query = indexer_wq_b_->forward(qr).view(
        {q_tokens, index_n_heads_, index_head_dim_});
  }
  record_indexer_detail_boundary(1);
  bool fused_rope_hadamard = false;
#if defined(XLLM_TORCH_MUSA)
  if (cos.defined() && sin.defined() && cos.size(0) == q_tokens &&
      sin.size(0) == q_tokens && index_head_dim_ == 128 &&
      rope_head_dim_ == 64) {
    fused_rope_hadamard =
        kernel::musa::deepseek_v4_rope_hadamard_inplace(query, cos, sin);
  }
#endif
  if (!fused_rope_hadamard && cos.defined() && sin.defined() &&
      cos.size(0) >= q_tokens && sin.size(0) >= q_tokens) {
    query = apply_interleaved_partial_rope(
        query,
        index_head_dim_ - rope_head_dim_,
        rope_head_dim_,
        cos.slice(/*dim=*/0, /*start=*/0, /*end=*/q_tokens),
        sin.slice(/*dim=*/0, /*start=*/0, /*end=*/q_tokens),
        /*inverse=*/false,
        torch::Tensor(),
        "indexer_query");
  }
  if (!fused_rope_hadamard) {
    query = apply_indexer_hadamard(query, indexer_hadamard_);
  }
  // INT8 query roundtrip is beneficial for the single-token paged-indexer
  // decode path, but its extra full-token transform regresses long prefill.
  // Keep the legacy all-shape switch unchanged and allow an opt-in decode-only
  // split so prefill can stay BF16 while Graph decode retains the INT8 path.
  if (dsv4_musa_indexer_query_int8_enabled() ||
      (q_tokens == 1 &&
       dsv4_musa_indexer_query_int8_decode_only_enabled())) {
    query = dynamic_int8_roundtrip_last_dim(query);
  }
  record_indexer_detail_boundary(2);
  torch::Tensor head_weights;
  if (has_precomputed_head_weights) {
    CHECK(precomputed_head_weights.dim() == 2 &&
          precomputed_head_weights.size(0) == q_tokens &&
          precomputed_head_weights.size(1) == index_n_heads_)
        << "DeepSeek-V4 packed indexer head weights shape mismatch, expected ["
        << q_tokens << "," << index_n_heads_ << "], got "
        << precomputed_head_weights.sizes();
    if (decode_indexer_head_weights_.defined() &&
        decode_indexer_head_weights_.size(0) >= q_tokens &&
        decode_indexer_head_weights_.size(1) == index_n_heads_) {
      auto workspace = decode_indexer_head_weights_.narrow(
          /*dim=*/0, /*start=*/0, /*length=*/q_tokens);
      workspace.copy_(precomputed_head_weights);
      workspace.mul_(indexer_score_scale_);
      head_weights = workspace;
    } else {
      head_weights =
          precomputed_head_weights.to(torch::kFloat32) * indexer_score_scale_;
    }
  } else {
    auto projected_head_weights = indexer_weights_proj_->forward(hidden_states);
    if (decode_indexer_head_weights_.defined() &&
        decode_indexer_head_weights_.size(0) >= q_tokens &&
        decode_indexer_head_weights_.size(1) == index_n_heads_) {
      auto workspace = decode_indexer_head_weights_.narrow(
          /*dim=*/0, /*start=*/0, /*length=*/q_tokens);
      workspace.copy_(projected_head_weights);
      workspace.mul_(indexer_score_scale_);
      head_weights = workspace;
    } else {
      head_weights = projected_head_weights.to(torch::kFloat32) *
                     indexer_score_scale_;
    }
  }
  record_indexer_detail_boundary(3);
  if (use_fused_topk) {
    const bool prepare_mate_indices = mate_physical_indices != nullptr &&
                                      mate_extra_physical_indices != nullptr &&
                                      mate_compressed_block_table.defined() &&
                                      mate_swa_block_table.defined() &&
                                      mate_kv_len > 0 && mate_window_size > 0 &&
                                      mate_block_size > 0;
    ::xllm::kernel::DeepseekV4IndexerTopkParams params;
    params.query = query.contiguous();
    params.weights = head_weights.contiguous();
    params.cache = index_cache;
    params.scale_cache = index_scale_cache;
    params.block_table =
        index_block_table.to(index_cache.device()).contiguous();
    params.sequence_index = sequence_index;
    params.kv_len = index_len;
    params.topk = index_topk_;
    params.query_absolute_start = q_abs_start;
    params.compress_ratio = 4;
    if (fused_output.defined()) {
      params.output = fused_output;
    }
    if (prepare_mate_indices) {
      auto& workspace = dsv4_mate_dsa_index_workspace(
          query, /*num_query_rows=*/1, index_topk_);
      params.output = workspace.logical_indices;
      params.mate_compressed_block_table =
          mate_compressed_block_table.contiguous();
      params.mate_swa_block_table = mate_swa_block_table.contiguous();
      params.mate_kv_len = mate_kv_len;
      params.mate_window_size = mate_window_size;
      params.mate_block_size = mate_block_size;
      params.mate_physical_indices = workspace.physical_indices;
      params.mate_extra_physical_indices = workspace.extra_physical_indices;
      *mate_physical_indices = workspace.physical_indices;
      *mate_extra_physical_indices = workspace.extra_physical_indices;
    }
    auto selected = ::xllm::kernel::deepseek_v4_indexer_topk(params);
    if (dsv4_musa_mate_fused_dsa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_FUSED_INDEXER] layer=" << layer_id_
                << " q_tokens=" << q_tokens << " kv_tokens=" << kv_tokens
                << " topk=" << index_topk_;
    }
    return selected;
  }
  auto scores =
      torch::matmul(query.to(torch::kFloat32),
                    active_index_kv.to(torch::kFloat32).transpose(0, 1));
  scores = torch::relu(scores);
  scores = (scores * head_weights.unsqueeze(-1)).sum(/*dim=*/1);
  record_indexer_detail_boundary(4);

  // Keep causal indexer metadata on the device.  Constructing a host vector
  // and passing it to torch::tensor(..., device=MUSA) performs a pageable
  // host-to-device copy.  In prefill that copy synchronizes the current stream
  // once per indexer layer and serializes the preceding routed-MoE work.  This
  // expression is integer-identical for the non-negative absolute positions
  // used here, while remaining ordered asynchronously on the MUSA stream.
  auto valid =
      torch::arange(
          q_tokens,
          torch::TensorOptions().dtype(torch::kLong).device(scores.device()))
          .add(q_abs_start + 1)
          .div(4, "floor")
          .clamp(0, kv_tokens);
  auto key_positions = torch::arange(
      kv_tokens,
      torch::TensorOptions().dtype(torch::kLong).device(scores.device()));
  scores.masked_fill_(key_positions.unsqueeze(0).ge(valid.unsqueeze(1)),
                      -std::numeric_limits<float>::infinity());
  record_indexer_detail_boundary(5);

  const int64_t selected_count = std::min<int64_t>(index_topk_, kv_tokens);
  auto selected = std::get<1>(scores.topk(selected_count,
                                          /*dim=*/-1,
                                          /*largest=*/true,
                                          /*sorted=*/true))
                      .to(torch::kInt32);
  auto valid_ranks =
      torch::arange(
          selected_count,
          torch::TensorOptions().dtype(torch::kLong).device(scores.device()))
          .unsqueeze(0)
          .lt(valid.clamp_max(selected_count).unsqueeze(1));
  selected =
      torch::where(valid_ranks, selected, torch::full_like(selected, -1));
  if (selected_count < index_topk_) {
    selected = torch::cat(
        {selected,
         torch::full(
             {q_tokens, index_topk_ - selected_count}, -1, selected.options())},
        /*dim=*/1);
  }
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_INDEXER] layer=" << layer_id_
              << " q_tokens=" << q_tokens << " kv_tokens=" << kv_tokens
              << " topk=" << index_topk_;
  }
  record_indexer_detail_boundary(6);
  return selected.contiguous();
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
DSAttentionImpl::forward(const DSAMetadata& attn_metadata,
                         torch::Tensor& hidden_states,
                         KVCache& kv_cache,
                         KVState& kv_state,
                         bool is_prefill,
                         bool is_chunked_prefill,
                         const std::tuple<torch::Tensor,
                                          torch::Tensor,
                                          torch::Tensor,
                                          torch::Tensor>& compress_metadata) {
  (void)compress_metadata;

  const auto* sp_context =
      (is_prefill || is_chunked_prefill) ? sequence_parallel_context_ : nullptr;
  if (sp_context != nullptr) {
    CHECK_EQ(attn_metadata.q_seq_lens_host.size(), 1)
        << "DeepSeek-V4 replicated prefill attention initially supports one "
           "request per SP batch";
    CHECK_EQ(hidden_states.size(0), sp_context->local_tokens)
        << "DeepSeek-V4 replicated prefill attention expects padded local "
           "hidden states";
  }
  torch::Tensor projection_hidden_states =
      sp_context == nullptr
          ? hidden_states
          : hidden_states.narrow(/*dim=*/0,
                                 /*start=*/0,
                                 sp_context->local_valid_tokens);
  // Keep the large hidden projection sequence-parallel.  The compressor and
  // indexer helpers gather their much narrower projected metadata below, so
  // prefill no longer all-gathers [tokens, hidden_size] on every layer.
  torch::Tensor compression_hidden_states = projection_hidden_states;

  const int32_t profile_device_id = hidden_states.device().index();
  const bool is_prefill_like = is_prefill || is_chunked_prefill;
  auto* prefill_profile =
      begin_prefill_profile(layer_id_, hidden_states, is_prefill_like);

  const bool fused_qkv_a_decode =
      qkv_a_weight_loaded_ && projection_hidden_states.size(0) > 0 &&
      projection_hidden_states.size(0) <= decode_workspace_tokens_;
  auto packed_qkv_a_matmul = [&](const torch::Tensor& weight) {
    xllm::kernel::MatmulParams params;
    params.a = projection_hidden_states;
    params.b = weight;
    params.bias = std::nullopt;
    if (decode_qkv_a_output_.defined() &&
        projection_hidden_states.size(0) > 0 &&
        projection_hidden_states.size(0) <= decode_qkv_a_output_.size(0) &&
        weight.size(0) == decode_qkv_a_output_.size(1)) {
      params.c = decode_qkv_a_output_.narrow(
          /*dim=*/0, /*start=*/0, projection_hidden_states.size(0));
    }
    return xllm::kernel::matmul(params);
  };

  torch::Tensor q_down;
  torch::Tensor kv_down;
  torch::Tensor packed_indexer_head_weights;
  if (fused_qkv_a_decode) {
    auto qkv_down = packed_qkv_a_matmul(qkv_a_weight_);
    if (dsv4_musa_qkv_a_decode_views_enabled() &&
        projection_hidden_states.size(0) == 1) {
      // For the single-row decode shape, column slices are contiguous despite
      // retaining the packed row stride. Both branches consume the persistent
      // packed output before the next layer reuses it, so views remove two
      // copy kernels per layer without changing the projection lifetime.
      q_down = qkv_down.slice(
          /*dim=*/1, /*start=*/0, /*end=*/q_lora_rank_);
      kv_down = qkv_down.slice(
          /*dim=*/1,
          /*start=*/q_lora_rank_,
          /*end=*/q_lora_rank_ + head_dim_);
      CHECK(q_down.is_contiguous() && kv_down.is_contiguous())
          << "T=1 packed q/kv slices must remain contiguous";
    } else {
      // RMSNorm reshapes its input.  Materializing both narrow slices here
      // avoids hidden non-contiguous copies later and keeps their lifetime
      // independent from the wider packed output.
      auto q_down_workspace = decode_q_down_.narrow(
          /*dim=*/0, /*start=*/0, projection_hidden_states.size(0));
      q_down_workspace.copy_(qkv_down.slice(
          /*dim=*/1, /*start=*/0, /*end=*/q_lora_rank_));
      q_down = q_down_workspace;
      auto kv_down_workspace = decode_kv_down_.narrow(
          /*dim=*/0, /*start=*/0, projection_hidden_states.size(0));
      kv_down_workspace.copy_(qkv_down.slice(
          /*dim=*/1,
          /*start=*/q_lora_rank_,
          /*end=*/q_lora_rank_ + head_dim_));
      kv_down = kv_down_workspace;
    }
    if (qkv_a_indexer_weight_loaded_) {
      packed_indexer_head_weights = qkv_down.slice(
          /*dim=*/1,
          /*start=*/q_lora_rank_ + head_dim_,
          /*end=*/q_lora_rank_ + head_dim_ + index_n_heads_);
    }
  } else if (qkv_a_weight_loaded_) {
    // One 1536-wide GEMM regresses the 313-token SP prefill shape on MUSA.
    // Keep the original scheduling and dimensions without retaining duplicate
    // q_a/kv module weights.
    q_down = packed_qkv_a_matmul(
        qkv_a_weight_.slice(/*dim=*/0, /*start=*/0, /*end=*/q_lora_rank_));
  } else {
    q_down = q_a_proj_->forward(projection_hidden_states);
  }
  const int64_t rope_token_count = sp_context == nullptr
                                       ? projection_hidden_states.size(0)
                                       : sp_context->total_tokens;
  const auto [global_cos, global_sin] =
      select_rope_tables(attn_metadata, compress_ratio_, rope_token_count);
  torch::Tensor active_cos = global_cos;
  torch::Tensor active_sin = global_sin;
  if (sp_context != nullptr) {
    CHECK_GE(global_cos.size(0),
             sp_context->local_offset + sp_context->local_valid_tokens);
    CHECK_GE(global_sin.size(0),
             sp_context->local_offset + sp_context->local_valid_tokens);
    active_cos = global_cos.slice(
        /*dim=*/0,
        /*start=*/sp_context->local_offset,
        /*end=*/sp_context->local_offset + sp_context->local_valid_tokens);
    active_sin = global_sin.slice(
        /*dim=*/0,
        /*start=*/sp_context->local_offset,
        /*end=*/sp_context->local_offset + sp_context->local_valid_tokens);
  }

  torch::Tensor qr;
  torch::Tensor packed_indexer_query;
  torch::Tensor q_projection;
  torch::Tensor q;
  auto compute_q_branch = [&]() {
    maybe_sync_attention_stage(layer_id_, "q_a_proj", q_down);
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] attention layer=" << layer_id_
                << " after_q_a shape=" << q_down.sizes();
    }
    qr = std::get<0>(
        q_layernorm_->forward(q_down,
                              std::nullopt,
                              q_down.size(0) > 0 && decode_qr_.defined() &&
                                      q_down.size(0) <= decode_qr_.size(0)
                                  ? std::optional<torch::Tensor>(
                                        decode_qr_.narrow(
                                            /*dim=*/0,
                                            /*start=*/0,
                                            q_down.size(0)))
                                  : std::nullopt));
    maybe_sync_attention_stage(layer_id_, "q_layernorm", qr);
    const int64_t main_q_width = n_local_heads_ * head_dim_;
    if (q_indexer_b_weight_loaded_) {
      const bool use_multitoken_packed_q =
          qr.size(0) > 1 && decode_q_indexer_b_output_.defined() &&
          decode_q_main_output_.defined() &&
          qr.size(0) <= decode_q_indexer_b_output_.size(0) &&
          qr.size(0) <= decode_q_main_output_.size(0);
      xllm::kernel::MatmulParams params;
      params.a = qr;
      params.b = (qr.size(0) == 1 || use_multitoken_packed_q)
                     ? q_indexer_b_weight_
                     : q_indexer_b_weight_.slice(
                           /*dim=*/0, /*start=*/0, /*end=*/main_q_width);
      params.bias = std::nullopt;
      if ((qr.size(0) == 1 || use_multitoken_packed_q) &&
          decode_q_indexer_b_output_.defined()) {
        params.c = decode_q_indexer_b_output_.narrow(
            /*dim=*/0, /*start=*/0, /*length=*/qr.size(0));
      } else if (qr.size(0) > 1 && decode_q_main_output_.defined() &&
                 qr.size(0) <= decode_q_main_output_.size(0)) {
        // The multi-token speculative validation path intentionally slices
        // the packed weight to the main-Q rows. Its output must therefore be
        // a separately contiguous [T, main_q_width] tensor; narrowing columns
        // of the wider packed output retains an incompatible row stride for
        // MUDNN mm_out.
        params.c = decode_q_main_output_.narrow(
            /*dim=*/0, /*start=*/0, qr.size(0));
      }
      auto packed_q = xllm::kernel::matmul(params);
      if (use_multitoken_packed_q) {
        // The packed [main Q | indexer Q] result has a wider row stride than
        // the main-Q tensor expected by the in-place RMSNorm/RoPE kernel.
        // Keep indexer Q as row views (the compact loop consumes one row at a
        // time) and copy only main Q into its existing contiguous workspace.
        q_projection = decode_q_main_output_.narrow(
            /*dim=*/0, /*start=*/0, /*length=*/qr.size(0));
        q_projection.copy_(packed_q.slice(
            /*dim=*/1, /*start=*/0, /*end=*/main_q_width));
      } else {
        q_projection = packed_q.slice(
            /*dim=*/1, /*start=*/0, /*end=*/main_q_width);
      }
      if (qr.size(0) == 1 || use_multitoken_packed_q) {
        packed_indexer_query =
            packed_q
                .slice(/*dim=*/1,
                       /*start=*/main_q_width,
                       /*end=*/main_q_width + index_n_heads_ * index_head_dim_)
                .view({qr.size(0), index_n_heads_, index_head_dim_});
      }
    } else {
      if (qr.size(0) > 0 && decode_q_b_output_.defined() &&
          qr.size(0) <= decode_q_b_output_.size(0)) {
        xllm::kernel::MatmulParams params;
        params.a = qr;
        params.b = q_b_proj_->weight();
        params.bias = std::nullopt;
        params.c = decode_q_b_output_.narrow(
            /*dim=*/0, /*start=*/0, qr.size(0));
        q_projection = xllm::kernel::matmul(params);
      } else {
        q_projection = q_b_proj_->forward(qr);
      }
    }
    q = q_projection.view({-1, n_local_heads_, head_dim_});
    maybe_sync_attention_stage(layer_id_, "q_b_proj", q);
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] attention layer=" << layer_id_
                << " after_q_b shape=" << q.sizes();
    }
    bool fused_q_norm_rope = false;
#if defined(XLLM_TORCH_MUSA)
    if (head_dim_ == 512 && nope_head_dim_ == 448 && rope_head_dim_ == 64) {
      fused_q_norm_rope = kernel::musa::deepseek_v4_q_rmsnorm_rope_inplace(
          q, active_cos, active_sin, eps_);
    }
#endif
    if (fused_q_norm_rope) {
      maybe_sync_attention_stage(layer_id_, "q_rms_norm_rope", q);
    } else {
      q = rms_norm_last_dim(q, q_rms_gamma_, eps_);
      maybe_sync_attention_stage(layer_id_, "q_rms_norm", q);
      q = apply_interleaved_partial_rope(
          q,
          nope_head_dim_,
          rope_head_dim_,
          active_cos,
          active_sin,
          /*inverse=*/false,
          torch::Tensor(),
          "main_q");
      maybe_sync_attention_stage(layer_id_, "q_rope", q);
    }
  };

  const bool overlap_decode_q_kv = dsv4_musa_decode_q_kv_overlap_enabled() &&
                                   fused_qkv_a_decode && !is_prefill &&
                                   sp_context == nullptr;
  DecodeQKvOverlapState* q_overlap_state = nullptr;
  c10::musa::MUSAStream current_stream =
      c10::musa::getCurrentMUSAStream(hidden_states.device().index());
  if (overlap_decode_q_kv) {
    q_overlap_state =
        get_decode_q_kv_overlap_state(hidden_states.device().index());
    CHECK_EQ(
        musaEventRecord(q_overlap_state->input_ready, current_stream.stream()),
        musaSuccess);
    CHECK_EQ(musaStreamWaitEvent(q_overlap_state->q_stream.stream(),
                                 q_overlap_state->input_ready,
                                 /*flags=*/0),
             musaSuccess);
    {
      c10::StreamGuard stream_guard(q_overlap_state->q_stream.unwrap());
      compute_q_branch();
      CHECK_EQ(musaEventRecord(q_overlap_state->q_ready,
                               q_overlap_state->q_stream.stream()),
               musaSuccess);
    }
  } else {
    compute_q_branch();
  }

  if (!kv_down.defined()) {
    if (qkv_a_weight_loaded_) {
      kv_down = packed_qkv_a_matmul(qkv_a_weight_.slice(
          /*dim=*/0,
          /*start=*/q_lora_rank_,
          /*end=*/q_lora_rank_ + head_dim_));
    } else {
      kv_down = kv_proj_->forward(projection_hidden_states);
    }
  }
  maybe_sync_attention_stage(layer_id_, "kv_proj", kv_down);
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] attention layer=" << layer_id_
              << " after_kv_proj shape=" << kv_down.sizes();
  }
  auto kv = kv_down.view({-1, 1, head_dim_});

  bool fused_kv_norm_rope = false;
#if defined(XLLM_TORCH_MUSA)
  if (head_dim_ == 512 && nope_head_dim_ == 448 && rope_head_dim_ == 64) {
    fused_kv_norm_rope =
        kernel::musa::deepseek_v4_weighted_rmsnorm_rope_inplace(
            kv, kv_layernorm_->weight(), active_cos, active_sin, eps_);
  }
#endif
  if (fused_kv_norm_rope) {
    maybe_sync_attention_stage(layer_id_, "kv_rms_norm_rope", kv);
  } else {
    kv = std::get<0>(kv_layernorm_->forward(kv_down)).view({-1, 1, head_dim_});
    maybe_sync_attention_stage(layer_id_, "kv_layernorm", kv);
    kv = apply_interleaved_partial_rope(
        kv,
        nope_head_dim_,
        rope_head_dim_,
        active_cos,
        active_sin,
        /*inverse=*/false,
        torch::Tensor(),
        "main_kv");
    maybe_sync_attention_stage(layer_id_, "kv_rope", kv);
  }
  fp8_act_quant_roundtrip_inplace(kv, nope_head_dim_, /*block_size=*/64);
  maybe_sync_attention_stage(layer_id_, "kv_fp8_roundtrip", kv);
  if (sp_context != nullptr) {
    kv = dsv4_musa_sp::gather_global(dsv4_musa_sp::pad_local(kv, *sp_context),
                                     *sp_context);
    maybe_sync_attention_stage(layer_id_, "sp_kv_all_gather", kv);
  }

  auto ori_kv = kv_cache.get_swa_cache();
  auto mate_swa_cache = kv_cache.get_mate_extra_k_cache();
  const int64_t swa_cache_idx = find_swa_cache_index(attn_metadata, layer_id_);
  auto swa_slot_mapping =
      layer_cache_tensor(attn_metadata.slot_mappings, layer_id_, swa_cache_idx);
  auto swa_block_table =
      layer_cache_tensor(attn_metadata.block_tables, layer_id_, swa_cache_idx);
  const bool trace_layer0 =
      (dsv4_musa_trace_enabled() || dsv4_musa_cache_trace_enabled()) &&
      layer_id_ == 0;
  if (trace_layer0) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] layer0 is_prefill=" << is_prefill
              << " is_chunked_prefill=" << is_chunked_prefill
              << " q_tokens=" << q.size(0) << " kv_tokens=" << kv.size(0)
              << " swa_cache_idx=" << swa_cache_idx
              << " swa_cache_shape=" << tensor_sizes_string(ori_kv)
              << " slot_shape=" << tensor_sizes_string(swa_slot_mapping)
              << " slot_prefix=" << tensor_i64_prefix(swa_slot_mapping)
              << " bt_shape=" << tensor_sizes_string(swa_block_table)
              << " bt_prefix=" << tensor_i64_prefix(swa_block_table);
  }
  if (ori_kv.defined()) {
    scatter_by_slot(ori_kv, swa_slot_mapping, kv);
    maybe_sync_attention_stage(layer_id_, "swa_scatter_by_slot", kv);
  }
  const bool skip_mate_swa_graph_decode_pack =
      !is_prefill && attn_metadata.is_acl_graph &&
      dsv4_musa_skip_mate_swa_graph_decode_pack_enabled();
  if (mate_swa_cache.defined() && !skip_mate_swa_graph_decode_pack) {
    pack_mate_model1_cache(mate_swa_cache, swa_slot_mapping, kv);
    maybe_sync_attention_stage(layer_id_, "mate_swa_pack", kv);
  }
  if (skip_mate_swa_graph_decode_pack) {
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_SKIP_MATE_SWA_GRAPH_DECODE_PACK] skipping the Mate "
           "MODEL1 SWA-cache replica for the fixed dense Graph decode route";
  }

  if (overlap_decode_q_kv) {
    CHECK_EQ(musaStreamWaitEvent(current_stream.stream(),
                                 q_overlap_state->q_ready,
                                 /*flags=*/0),
             musaSuccess);
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_DECODE_Q_KV_OVERLAP] q projection/rope overlaps "
           "KV projection/rope/cache";
  }

  const int64_t total_tokens = q.size(0);
  const bool stale_compact_q2_graph_metadata =
      attn_metadata.is_acl_graph && total_tokens == 2 &&
      attn_metadata.q_seq_lens_host.size() == 2 &&
      attn_metadata.q_seq_lens_host.front() == 0 &&
      attn_metadata.q_seq_lens_host.back() == 1;
  const int64_t effective_num_speculative_tokens =
      attn_metadata.num_speculative_tokens > 0
          ? attn_metadata.num_speculative_tokens
          : (stale_compact_q2_graph_metadata ? 1 : 0);
  torch::Tensor compact_spec_dynamic_kv_lens;
  if (attn_metadata.is_acl_graph && effective_num_speculative_tokens > 0 &&
      attn_metadata.input_positions.defined() &&
      attn_metadata.input_positions.dim() == 1 &&
      attn_metadata.input_positions.size(0) >= total_tokens &&
      decode_spec_kv_seq_lens_.defined() &&
      decode_spec_kv_seq_lens_.size(0) >= total_tokens) {
    compact_spec_dynamic_kv_lens = decode_spec_kv_seq_lens_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/total_tokens);
    // The position tensors are graph-persistent and updated before every
    // replay. Keep the conversion on device and write into stable storage so
    // each scalar paged-decode launch can apply its own causal KV boundary.
    compact_spec_dynamic_kv_lens.copy_(attn_metadata.input_positions.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/total_tokens));
    compact_spec_dynamic_kv_lens.add_(1);
  }
  auto query_ranges = build_query_ranges(attn_metadata, total_tokens);
  std::vector<std::pair<int64_t, int64_t>> compression_query_ranges =
      query_ranges;
  if (sp_context != nullptr) {
    compression_query_ranges = {{0, sp_context->total_tokens}};
  }
  auto kv_lens =
      build_kv_lens(attn_metadata, query_ranges.size(), query_ranges);
  if (stale_compact_q2_graph_metadata && kv_lens.size() == 1 &&
      kv_lens.front() <= 0) {
    static const int64_t graph_warmup_context_len = []() {
      const char* env =
          std::getenv("XLLM_MTP_GRAPH_WARMUP_DECODE_SEQ_LEN");
      if (env == nullptr || *env == '\0') {
        return int64_t{1};
      }
      return std::max<int64_t>(std::atoll(env), 1);
    }();
    // Host lengths determine fixed launch capacity only. Replay-time valid
    // rows come from compact_spec_dynamic_kv_lens below.
    kv_lens.front() = std::max<int64_t>(
        {graph_warmup_context_len, attn_metadata.max_seq_len, int64_t{1}});
  }
  const int64_t full_kv_threshold = dsv4_musa_prefill_full_kv_threshold();
  const int64_t max_kv_len =
      kv_lens.empty() ? total_tokens
                      : *std::max_element(kv_lens.begin(), kv_lens.end());
  const bool force_full_kv_attention =
      full_kv_threshold > 0 && max_kv_len <= full_kv_threshold;
  if (trace_layer0) {
    std::vector<int64_t> q_range_flat;
    q_range_flat.reserve(query_ranges.size() * 2);
    for (const auto& range : query_ranges) {
      q_range_flat.push_back(range.first);
      q_range_flat.push_back(range.second);
    }
    LOG(INFO) << "[DSV4_MUSA_TRACE] layer0 query_ranges="
              << i64_prefix_to_string(q_range_flat)
              << " kv_lens=" << i64_prefix_to_string(kv_lens) << " actual_q="
              << tensor_i64_prefix(attn_metadata.actual_seq_lengths_query)
              << " actual_kv="
              << tensor_i64_prefix(attn_metadata.actual_seq_lengths_kv)
              << " seq_lens=" << tensor_i64_prefix(attn_metadata.seq_lens)
              << " seq_lens_q=" << tensor_i64_prefix(attn_metadata.seq_lens_q);
  }
  std::vector<torch::Tensor> outputs;
  outputs.reserve(query_ranges.size());

  const bool use_compressed_attention =
      dsv4_musa_compress_fallback_enabled() && !force_full_kv_attention &&
      (compress_ratio_ == 4 || compress_ratio_ == 128) &&
      (compressor_wkv_gate_weight_loaded_ ||
       (compressor_wkv_ && compressor_wgate_)) &&
      compressor_norm_ && compressor_ape_loaded_;
  const bool use_indexer_attention =
      use_compressed_attention && compress_ratio_ == 4 &&
      dsv4_musa_indexer_enabled() &&
      (indexer_wq_b_ || q_indexer_b_weight_loaded_) && indexer_weights_proj_ &&
      (indexer_compressor_wkv_gate_weight_loaded_ ||
       (indexer_compressor_wkv_ && indexer_compressor_wgate_)) &&
      indexer_compressor_norm_ && indexer_compressor_ape_loaded_;
  const bool apply_sparse_indexer_attention =
      use_indexer_attention &&
      (!is_prefill || query_ranges.size() <= 1 ||
       dsv4_musa_multi_sequence_indexer_prefill_enabled());
  if (compress_ratio_ == 4 && dsv4_musa_mate_fused_dsa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MATE_ROUTE] layer=" << layer_id_
              << " is_prefill=" << is_prefill
              << " is_chunked_prefill=" << is_chunked_prefill
              << " max_kv_len=" << max_kv_len
              << " force_full_kv=" << force_full_kv_attention
              << " compress_enabled=" << dsv4_musa_compress_fallback_enabled()
              << " indexer_enabled=" << dsv4_musa_indexer_enabled()
              << " compressor_ape_loaded=" << compressor_ape_loaded_
              << " indexer_ape_loaded=" << indexer_compressor_ape_loaded_
              << " use_compressed=" << use_compressed_attention
              << " use_indexer=" << use_indexer_attention;
  }
  const int64_t cmp_cache_idx =
      use_compressed_attention
          ? find_token_cache_index(attn_metadata, layer_id_, compress_ratio_)
          : -1;
  auto cmp_cache =
      use_compressed_attention ? kv_cache.get_k_cache() : torch::Tensor();
  auto mate_cmp_cache = use_compressed_attention ? kv_cache.get_mate_key_cache()
                                                 : torch::Tensor();
  auto cmp_slot_mapping =
      use_compressed_attention
          ? layer_cache_tensor(
                attn_metadata.slot_mappings, layer_id_, cmp_cache_idx)
          : torch::Tensor();
  auto cmp_block_table =
      use_compressed_attention
          ? layer_cache_tensor(
                attn_metadata.block_tables, layer_id_, cmp_cache_idx)
          : torch::Tensor();
  auto index_cache =
      use_indexer_attention ? kv_cache.get_index_cache() : torch::Tensor();
  auto index_scale_cache = use_indexer_attention
                               ? kv_cache.get_indexer_cache_scale()
                               : torch::Tensor();
  const int64_t index_cache_idx =
      use_indexer_attention
          ? find_token_cache_index(
                attn_metadata, layer_id_, compress_ratio_, /*ordinal=*/1)
          : -1;
  auto index_slot_mapping =
      use_indexer_attention
          ? layer_cache_tensor(
                attn_metadata.slot_mappings, layer_id_, index_cache_idx)
          : torch::Tensor();
  auto index_block_table =
      use_indexer_attention
          ? layer_cache_tensor(
                attn_metadata.block_tables, layer_id_, index_cache_idx)
          : torch::Tensor();
  const bool use_paged_indexer_cache =
      dsv4_musa_paged_indexer_cache_enabled() && index_cache.defined() &&
      index_scale_cache.defined() && index_slot_mapping.defined() &&
      index_block_table.defined() &&
      index_cache.scalar_type() == torch::kInt8 &&
      index_scale_cache.scalar_type() == torch::kFloat16;
  const bool use_paged_compressed_cache = cmp_cache.defined() &&
                                          cmp_slot_mapping.defined() &&
                                          cmp_block_table.defined();
  const bool retain_compressed_history = !use_paged_compressed_cache;

  auto compressor_kv_cache = std::get<1>(kv_state);
  auto compressor_score_cache = std::get<2>(kv_state);
  auto indexer_kv_state_cache = std::get<3>(kv_state);
  auto indexer_score_state_cache = std::get<4>(kv_state);
  // The compact MTP target graph is replayed across different absolute
  // positions.  The legacy incremental compressor path makes both state-slot
  // selection and the C4/C128 boundary decision on the host, so capturing it
  // at one warmup position bakes the wrong update into every replay.  Until
  // those state updates are moved to a position-driven device kernel, freeze
  // the compressed prefix for compact Graph verification.  SWA KV is still
  // written for every validation row, preserving the recent 128-token tail;
  // ordinary one-token decode and all eager/prefill paths are unchanged.
  const bool freeze_compact_graph_compressor =
      attn_metadata.is_acl_graph && effective_num_speculative_tokens > 0 &&
      hidden_states.size(0) == effective_num_speculative_tokens + 1;
  const int64_t compressor_state_rows = compressor_coff_ * compress_ratio_;
  const int64_t compressor_state_dim = compressor_coff_ * head_dim_;
  const bool use_persistent_compressor_state =
      use_compressed_attention && !freeze_compact_graph_compressor &&
      dsv4_musa_persistent_compressor_state_enabled() &&
      compressor_kv_cache.defined() && compressor_score_cache.defined() &&
      compressor_kv_cache.dim() == 3 && compressor_score_cache.dim() == 3 &&
      compressor_kv_cache.size(1) >= compressor_state_rows &&
      compressor_score_cache.size(1) >= compressor_state_rows &&
      compressor_kv_cache.size(2) == compressor_state_dim &&
      compressor_score_cache.size(2) == compressor_state_dim &&
      attn_metadata.linear_state_indices.defined();

  const int64_t indexer_state_rows = 2 * 4;
  const int64_t indexer_state_dim = 2 * index_head_dim_;
  const bool use_persistent_indexer_state =
      use_indexer_attention && !freeze_compact_graph_compressor &&
      dsv4_musa_persistent_indexer_state_enabled() &&
      indexer_kv_state_cache.defined() && indexer_score_state_cache.defined() &&
      indexer_kv_state_cache.dim() == 3 &&
      indexer_score_state_cache.dim() == 3 &&
      indexer_kv_state_cache.size(1) >= indexer_state_rows &&
      indexer_score_state_cache.size(1) >= indexer_state_rows &&
      indexer_kv_state_cache.size(2) == indexer_state_dim &&
      indexer_score_state_cache.size(2) == indexer_state_dim &&
      attn_metadata.linear_state_indices.defined();

  std::vector<torch::Tensor> compressor_kv_state_slots_by_seq(
      query_ranges.size());
  std::vector<torch::Tensor> compressor_score_state_slots_by_seq(
      query_ranges.size());
  std::vector<torch::Tensor> indexer_kv_state_slots_by_seq(query_ranges.size());
  std::vector<torch::Tensor> indexer_score_state_slots_by_seq(
      query_ranges.size());
  if (use_persistent_compressor_state) {
    compressor_kv_state_.resize(query_ranges.size());
    compressor_score_state_.resize(query_ranges.size());
    auto kv_state_2d = compressor_kv_cache.view({-1, compressor_state_dim});
    auto score_state_2d =
        compressor_score_cache.view({-1, compressor_state_dim});
    const int64_t state_blocks = compressor_kv_cache.size(0);
    const int64_t state_block_size = compressor_kv_cache.size(1);
    for (size_t seq_idx = 0; seq_idx < query_ranges.size(); ++seq_idx) {
      auto kv_slots = persistent_state_slots(attn_metadata.linear_state_indices,
                                             static_cast<int64_t>(seq_idx),
                                             state_blocks,
                                             compressor_state_rows,
                                             state_block_size,
                                             compressor_kv_cache.device());
      auto score_slots =
          persistent_state_slots(attn_metadata.linear_state_indices,
                                 static_cast<int64_t>(seq_idx),
                                 compressor_score_cache.size(0),
                                 compressor_state_rows,
                                 state_block_size,
                                 compressor_score_cache.device());
      compressor_kv_state_slots_by_seq[seq_idx] = kv_slots;
      compressor_score_state_slots_by_seq[seq_idx] = score_slots;
      if ((!is_prefill || is_chunked_prefill) && kv_slots.defined() &&
          score_slots.defined()) {
        compressor_kv_state_[seq_idx] = kv_state_2d.index_select(0, kv_slots);
        compressor_score_state_[seq_idx] =
            score_state_2d.index_select(0, score_slots);
        if (trace_layer0) {
          LOG(INFO) << "[DSV4_MUSA_STATE] phase=load kind=compressor seq="
                    << seq_idx << " kv_slots=" << tensor_i64_prefix(kv_slots)
                    << " score_slots=" << tensor_i64_prefix(score_slots)
                    << " kv="
                    << tensor_stat_string(compressor_kv_state_[seq_idx])
                    << " score="
                    << tensor_stat_string(compressor_score_state_[seq_idx]);
        }
      }
    }
  }
  if (use_persistent_indexer_state) {
    indexer_kv_state_.resize(query_ranges.size());
    indexer_score_state_.resize(query_ranges.size());
    auto kv_state_2d = indexer_kv_state_cache.view({-1, indexer_state_dim});
    auto score_state_2d =
        indexer_score_state_cache.view({-1, indexer_state_dim});
    const int64_t state_blocks = indexer_kv_state_cache.size(0);
    const int64_t state_block_size = indexer_kv_state_cache.size(1);
    for (size_t seq_idx = 0; seq_idx < query_ranges.size(); ++seq_idx) {
      auto kv_slots = persistent_state_slots(attn_metadata.linear_state_indices,
                                             static_cast<int64_t>(seq_idx),
                                             state_blocks,
                                             indexer_state_rows,
                                             state_block_size,
                                             indexer_kv_state_cache.device());
      auto score_slots =
          persistent_state_slots(attn_metadata.linear_state_indices,
                                 static_cast<int64_t>(seq_idx),
                                 indexer_score_state_cache.size(0),
                                 indexer_state_rows,
                                 state_block_size,
                                 indexer_score_state_cache.device());
      indexer_kv_state_slots_by_seq[seq_idx] = kv_slots;
      indexer_score_state_slots_by_seq[seq_idx] = score_slots;
      if ((!is_prefill || is_chunked_prefill) && kv_slots.defined() &&
          score_slots.defined()) {
        indexer_kv_state_[seq_idx] = kv_state_2d.index_select(0, kv_slots);
        indexer_score_state_[seq_idx] =
            score_state_2d.index_select(0, score_slots);
        if (trace_layer0) {
          LOG(INFO) << "[DSV4_MUSA_STATE] phase=load kind=indexer seq="
                    << seq_idx << " kv_slots=" << tensor_i64_prefix(kv_slots)
                    << " score_slots=" << tensor_i64_prefix(score_slots)
                    << " kv=" << tensor_stat_string(indexer_kv_state_[seq_idx])
                    << " score="
                    << tensor_stat_string(indexer_score_state_[seq_idx]);
        }
      }
    }
  }
  if (compress_ratio_ == 4 && dsv4_musa_mate_fused_dsa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_INDEX_CACHE] layer=" << layer_id_
              << " paged_int8=" << use_paged_indexer_cache
              << " cache=" << tensor_sizes_string(index_cache)
              << " scale=" << tensor_sizes_string(index_scale_cache);
  }
  const torch::Tensor& compressed_cos =
      compress_ratio_ == 4 ? attn_metadata.c4_cos : attn_metadata.c128_cos;
  const torch::Tensor& compressed_sin =
      compress_ratio_ == 4 ? attn_metadata.c4_sin : attn_metadata.c128_sin;
  std::vector<torch::Tensor> prefill_compressed_by_seq(query_ranges.size());
  record_prefill_profile_boundary(prefill_profile, 1, profile_device_id);
  torch::Tensor joint_main_kv_projection;
  torch::Tensor joint_main_score_projection;
  torch::Tensor joint_indexer_kv_projection;
  torch::Tensor joint_indexer_score_projection;
  const bool joint_sp_compressor_gather =
      use_compressed_attention && use_indexer_attention &&
      (is_prefill || is_chunked_prefill) && sp_context != nullptr &&
      query_ranges.size() == 1 &&
      dsv4_musa_sp_packed_compressor_gather_enabled();
  if (joint_sp_compressor_gather) {
    const int64_t main_width = compressor_coff_ * head_dim_;
    const int64_t indexer_width = 2 * index_head_dim_;
    torch::Tensor packed_local;
    if (dsv4_musa_sp_fused_compressor_projection_enabled() &&
        sp_joint_compressor_projection_weight_.defined()) {
      xllm::kernel::MatmulParams params;
      params.a = compression_hidden_states;
      params.b = sp_joint_compressor_projection_weight_;
      params.bias = std::nullopt;
      packed_local = xllm::kernel::matmul(params);
      CHECK_EQ(packed_local.size(1), 2 * main_width + 2 * indexer_width);
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_SP_COMPRESSOR_PROJECTION] main and indexer KV/score "
             "share one prefill GEMM";
    } else {
      auto [main_kv_local, main_score_local] =
          project_packed_pair(compression_hidden_states,
                              compressor_wkv_gate_weight_,
                              compressor_wkv_,
                              compressor_wgate_,
                              main_width);
      auto [indexer_kv_local, indexer_score_local] =
          project_packed_pair(compression_hidden_states,
                              indexer_compressor_wkv_gate_weight_,
                              indexer_compressor_wkv_,
                              indexer_compressor_wgate_,
                              indexer_width);
      CHECK_EQ(main_kv_local.scalar_type(), main_score_local.scalar_type());
      CHECK_EQ(main_kv_local.scalar_type(), indexer_kv_local.scalar_type());
      CHECK_EQ(main_kv_local.scalar_type(), indexer_score_local.scalar_type());
      packed_local = torch::cat({contiguous_if_needed(main_kv_local),
                                 contiguous_if_needed(main_score_local),
                                 contiguous_if_needed(indexer_kv_local),
                                 contiguous_if_needed(indexer_score_local)},
                                /*dim=*/1);
    }
    auto packed_global = dsv4_musa_sp::gather_global(
        dsv4_musa_sp::pad_local(packed_local, *sp_context), *sp_context);
    joint_main_kv_projection = packed_global.slice(
        /*dim=*/1, /*start=*/0, /*end=*/main_width);
    joint_main_score_projection = packed_global.slice(
        /*dim=*/1, /*start=*/main_width, /*end=*/2 * main_width);
    joint_indexer_kv_projection = packed_global.slice(
        /*dim=*/1,
        /*start=*/2 * main_width,
        /*end=*/2 * main_width + indexer_width);
    joint_indexer_score_projection = packed_global.slice(
        /*dim=*/1,
        /*start=*/2 * main_width + indexer_width,
        /*end=*/2 * main_width + 2 * indexer_width);
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_SP_COMPRESSOR_GATHER] main and indexer projections "
           "share one sequence-parallel collective";
  }
  if (use_compressed_attention && (is_prefill || is_chunked_prefill)) {
    if (is_prefill) {
      compressor_kv_history_.clear();
      compressor_kv_state_.clear();
      compressor_score_state_.clear();
      indexer_kv_history_.clear();
      indexer_kv_state_.clear();
      indexer_score_state_.clear();
    }
    if (retain_compressed_history) {
      compressor_kv_history_.resize(query_ranges.size());
    }
    compressor_kv_state_.resize(query_ranges.size());
    compressor_score_state_.resize(query_ranges.size());
    if (use_indexer_attention) {
      if (!use_paged_indexer_cache) {
        indexer_kv_history_.resize(query_ranges.size());
      }
      indexer_kv_state_.resize(query_ranges.size());
      indexer_score_state_.resize(query_ranges.size());
    }
    std::vector<torch::Tensor> compressed_to_cache;
    compressed_to_cache.reserve(query_ranges.size());
    std::vector<torch::Tensor> indexer_to_cache;
    indexer_to_cache.reserve(query_ranges.size());
    int64_t rope_offset = 0;
    for (size_t seq_idx = 0; seq_idx < query_ranges.size(); ++seq_idx) {
      const int64_t q_start = compression_query_ranges[seq_idx].first;
      const int64_t q_end = compression_query_ranges[seq_idx].second;
      const int64_t q_len = std::max<int64_t>(q_end - q_start, 0);
      const int64_t compressed_blocks = q_len / compress_ratio_;
      torch::Tensor cos_slice;
      torch::Tensor sin_slice;
      if (compressed_blocks > 0 && compressed_cos.defined() &&
          compressed_sin.defined() &&
          compressed_cos.size(0) >= rope_offset + compressed_blocks &&
          compressed_sin.size(0) >= rope_offset + compressed_blocks) {
        cos_slice = compressed_cos.slice(
            /*dim=*/0,
            /*start=*/rope_offset,
            /*end=*/rope_offset + compressed_blocks);
        sin_slice = compressed_sin.slice(
            /*dim=*/0,
            /*start=*/rope_offset,
            /*end=*/rope_offset + compressed_blocks);
      }
      rope_offset += compressed_blocks;
      if (q_end <= q_start) {
        continue;
      }
      auto hidden_seq = sp_context == nullptr
                            ? compression_hidden_states.slice(
                                  /*dim=*/0, /*start=*/q_start, /*end=*/q_end)
                            : compression_hidden_states;
      int32_t prefix_snapshot_state_id = -1;
      int64_t prefix_snapshot_tokens = 0;
      if (seq_idx < attn_metadata.prefix_state_snapshot_ids.size() &&
          seq_idx < attn_metadata.prefix_state_snapshot_tokens.size()) {
        prefix_snapshot_state_id =
            attn_metadata.prefix_state_snapshot_ids[seq_idx];
        prefix_snapshot_tokens =
            attn_metadata.prefix_state_snapshot_tokens[seq_idx];
      }
      const int64_t cached_prefix_tokens =
          is_chunked_prefill && seq_idx < kv_lens.size()
              ? std::max<int64_t>(kv_lens[seq_idx] - q_len, 0)
              : 0;
      torch::Tensor index_seq;
      const bool overlap_indexer =
          use_indexer_attention && query_ranges.size() == 1 &&
          dsv4_musa_prefill_compressor_overlap_enabled();
      c10::musa::MUSAStream current_stream =
          c10::musa::getCurrentMUSAStream(hidden_states.device().index());
      PrefillCompressorOverlapState* overlap_state = nullptr;
      if (overlap_indexer) {
        overlap_state = get_prefill_compressor_overlap_state(
            hidden_states.device().index());
        CHECK_EQ(musaEventRecord(overlap_state->input_ready,
                                 current_stream.stream()),
                 musaSuccess);
        CHECK_EQ(musaStreamWaitEvent(overlap_state->stream.stream(),
                                     overlap_state->input_ready,
                                     /*flags=*/0),
                 musaSuccess);
        {
          c10::StreamGuard stream_guard(overlap_state->stream.unwrap());
          index_seq =
              compress_indexer_prefill_sequence(hidden_seq,
                                                cos_slice,
                                                sin_slice,
                                                seq_idx,
                                                prefix_snapshot_tokens,
                                                cached_prefix_tokens,
                                                joint_indexer_kv_projection,
                                                joint_indexer_score_projection);
          CHECK_EQ(musaEventRecord(overlap_state->indexer_ready,
                                   overlap_state->stream.stream()),
                   musaSuccess);
        }
      }
      auto cmp_seq = compress_prefill_sequence(hidden_seq,
                                               cos_slice,
                                               sin_slice,
                                               seq_idx,
                                               prefix_snapshot_tokens,
                                               cached_prefix_tokens,
                                               joint_main_kv_projection,
                                               joint_main_score_projection);
      if (overlap_indexer) {
        CHECK_EQ(musaStreamWaitEvent(current_stream.stream(),
                                     overlap_state->indexer_ready,
                                     /*flags=*/0),
                 musaSuccess);
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MUSA_PREFILL_OVERLAP] core/indexer compressors active";
      }
      if (cmp_seq.defined() && cmp_seq.numel() > 0) {
        maybe_sync_attention_stage(layer_id_, "prefill_compress_seq", cmp_seq);
        prefill_compressed_by_seq[seq_idx] = cmp_seq;
        if (retain_compressed_history) {
          compressor_kv_history_[seq_idx] = cmp_seq.contiguous();
        }
        compressed_to_cache.push_back(cmp_seq);
      } else if (retain_compressed_history) {
        compressor_kv_history_[seq_idx] =
            torch::empty({0, head_dim_}, hidden_states.options());
      }
      if (use_indexer_attention) {
        if (!overlap_indexer) {
          index_seq =
              compress_indexer_prefill_sequence(hidden_seq,
                                                cos_slice,
                                                sin_slice,
                                                seq_idx,
                                                prefix_snapshot_tokens,
                                                cached_prefix_tokens,
                                                joint_indexer_kv_projection,
                                                joint_indexer_score_projection);
        }
        if (use_paged_indexer_cache) {
          if (index_seq.defined() && index_seq.numel() > 0) {
            indexer_to_cache.push_back(index_seq);
          }
        } else {
          indexer_kv_history_[seq_idx] =
              index_seq.defined()
                  ? index_seq.contiguous()
                  : torch::empty({0, index_head_dim_}, hidden_states.options());
        }
        maybe_sync_attention_stage(
            layer_id_, "prefill_indexer_compress_seq", index_seq);
      }
      if (prefix_snapshot_state_id >= 0) {
        auto store_snapshot = [prefix_snapshot_state_id](
                                  const torch::Tensor& cache,
                                  const std::vector<torch::Tensor>& states,
                                  size_t sequence_index) {
          if (!cache.defined() || sequence_index >= states.size() ||
              !states[sequence_index].defined() ||
              prefix_snapshot_state_id >= cache.size(0)) {
            return;
          }
          const torch::Tensor& state = states[sequence_index];
          CHECK_LE(state.size(0), cache.size(1));
          cache.index({prefix_snapshot_state_id})
              .slice(/*dim=*/0, /*start=*/0, /*end=*/state.size(0))
              .copy_(state);
        };
        store_snapshot(compressor_kv_cache,
                       prefix_compressor_kv_state_,
                       seq_idx);
        store_snapshot(compressor_score_cache,
                       prefix_compressor_score_state_,
                       seq_idx);
        if (use_indexer_attention) {
          store_snapshot(indexer_kv_state_cache,
                         prefix_indexer_kv_state_,
                         seq_idx);
          store_snapshot(indexer_score_state_cache,
                         prefix_indexer_score_state_,
                         seq_idx);
        }
      }
    }
    if (!compressed_to_cache.empty() && cmp_cache.defined() &&
        cmp_slot_mapping.defined()) {
      auto cmp_all = torch::cat(compressed_to_cache, /*dim=*/0);
      scatter_by_slot(cmp_cache, cmp_slot_mapping, cmp_all);
      maybe_sync_attention_stage(
          layer_id_, "prefill_cmp_scatter_by_slot", cmp_all);
      if (mate_cmp_cache.defined()) {
        pack_mate_model1_cache(mate_cmp_cache, cmp_slot_mapping, cmp_all);
        maybe_sync_attention_stage(layer_id_, "prefill_mate_cmp_pack", cmp_all);
      }
    }
    if (use_paged_indexer_cache && !indexer_to_cache.empty()) {
      auto index_all = torch::cat(indexer_to_cache, /*dim=*/0);
      quant_scatter_indexer_cache(
          index_cache, index_scale_cache, index_slot_mapping, index_all);
      maybe_sync_attention_stage(
          layer_id_, "prefill_indexer_cache_scatter", index_all);
    }
  }
  record_prefill_profile_boundary(prefill_profile, 2, profile_device_id);
  record_attention_detail_boundary(prefill_profile, 0);

  std::vector<torch::Tensor> decode_compressed_to_cache;
  std::vector<torch::Tensor> decode_indexer_to_cache;
  int64_t decode_compressed_rows_scattered = 0;
  auto flush_decode_compressed_cache = [&]() {
    if (decode_compressed_to_cache.empty() || !cmp_cache.defined() ||
        !cmp_slot_mapping.defined()) {
      return;
    }
    auto cmp_all = torch::cat(decode_compressed_to_cache, /*dim=*/0);
    if (decode_compressed_rows_scattered >= cmp_all.size(0)) {
      return;
    }
    auto pending = cmp_all.slice(/*dim=*/0,
                                 /*start=*/decode_compressed_rows_scattered,
                                 /*end=*/cmp_all.size(0));
    auto flat_slots = cmp_slot_mapping.reshape({-1});
    CHECK_GE(flat_slots.numel(), cmp_all.size(0));
    auto pending_slots = flat_slots
                             .slice(/*dim=*/0,
                                    /*start=*/decode_compressed_rows_scattered,
                                    /*end=*/cmp_all.size(0))
                             .contiguous();
    scatter_by_slot(cmp_cache, pending_slots, pending);
    maybe_sync_attention_stage(
        layer_id_, "decode_cmp_scatter_by_slot", pending);
    if (mate_cmp_cache.defined()) {
      pack_mate_model1_cache(mate_cmp_cache, pending_slots, pending);
      maybe_sync_attention_stage(layer_id_, "decode_mate_cmp_pack", pending);
    }
    if (use_paged_indexer_cache && !decode_indexer_to_cache.empty()) {
      auto index_all = torch::cat(decode_indexer_to_cache, /*dim=*/0);
      CHECK_EQ(index_all.size(0), cmp_all.size(0));
      auto pending_index = index_all.slice(
          /*dim=*/0,
          /*start=*/decode_compressed_rows_scattered,
          /*end=*/index_all.size(0));
      auto flat_index_slots = index_slot_mapping.reshape({-1});
      CHECK_GE(flat_index_slots.numel(), index_all.size(0));
      auto pending_index_slots =
          flat_index_slots
              .slice(/*dim=*/0,
                     /*start=*/decode_compressed_rows_scattered,
                     /*end=*/index_all.size(0))
              .contiguous();
      quant_scatter_indexer_cache(
          index_cache, index_scale_cache, pending_index_slots, pending_index);
      maybe_sync_attention_stage(
          layer_id_, "decode_indexer_cache_scatter", pending_index);
    }
    decode_compressed_rows_scattered = cmp_all.size(0);
  };
  int64_t decode_compressed_rope_offset = 0;
  for (size_t seq_idx = 0; seq_idx < query_ranges.size(); ++seq_idx) {
    const int64_t q_start = query_ranges[seq_idx].first;
    const int64_t q_end = query_ranges[seq_idx].second;
    if (q_end <= q_start) {
      continue;
    }
    auto q_seq = q.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end);
    torch::Tensor kv_seq;
    const bool use_current_prefill_kv = is_prefill && !is_chunked_prefill;
    const bool compact_spec_query =
        !use_current_prefill_kv && effective_num_speculative_tokens > 0 &&
        q_end - q_start == effective_num_speculative_tokens + 1;
    const bool use_paged_decode_attention =
        !use_current_prefill_kv &&
        (!use_indexer_attention || compact_spec_query) &&
        dsv4_musa_paged_dense_decode_enabled() &&
        dsv4_musa_fused_dense_decode_enabled();
    // The sparse Mate decode path consumes the packed SWA cache directly.
    // Do not materialize the full [kv_len, head_dim] SWA history eagerly: at
    // long context this copy was the dominant decode cost even though its
    // result was discarded whenever Mate succeeded.  The established dense
    // fallback below still gathers the history on demand if index selection,
    // an AOT artifact, or any other sparse-path prerequisite is unavailable.
    const bool defer_swa_gather_for_mate =
        !use_current_prefill_kv && use_indexer_attention &&
        (query_ranges.size() <= 1 ||
         dsv4_musa_mate_fused_dsa_multi_sequence_enabled()) &&
        mate_cmp_cache.defined() && mate_swa_cache.defined() &&
        cmp_block_table.defined() && swa_block_table.defined();
    if (use_current_prefill_kv) {
      kv_seq =
          sp_context == nullptr
              ? kv.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end).squeeze(1)
              : kv.squeeze(1);
    } else if (!use_paged_decode_attention && !defer_swa_gather_for_mate) {
      kv_seq = gather_cache(ori_kv,
                            swa_block_table,
                            static_cast<int64_t>(seq_idx),
                            kv_lens[seq_idx]);
      maybe_sync_attention_stage(layer_id_, "gather_swa_cache", kv_seq);
      if (!kv_seq.defined()) {
        kv_seq =
            kv.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end).squeeze(1);
      }
    }
    torch::Tensor cmp_seq;
    torch::Tensor paged_cmp_cache;
    torch::Tensor paged_cmp_block_table;
    int64_t paged_cmp_len = 0;
    std::vector<torch::Tensor> current_compressed_rows;
    if (use_compressed_attention) {
      if (use_current_prefill_kv) {
        cmp_seq = prefill_compressed_by_seq[seq_idx];
      } else {
        if (retain_compressed_history &&
            seq_idx >= compressor_kv_history_.size()) {
          compressor_kv_history_.resize(seq_idx + 1);
        }
        if (use_indexer_attention && !use_paged_indexer_cache &&
            seq_idx >= indexer_kv_history_.size()) {
          indexer_kv_history_.resize(seq_idx + 1);
        }
        if (use_indexer_attention && seq_idx >= indexer_kv_state_.size()) {
          indexer_kv_state_.resize(seq_idx + 1);
          indexer_score_state_.resize(seq_idx + 1);
        }
        auto hidden_seq =
            hidden_states.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end);
        if (!freeze_compact_graph_compressor && !is_chunked_prefill &&
            hidden_seq.defined() &&
            hidden_seq.numel() > 0) {
          const int64_t seq_q_len = q_end - q_start;
          const int64_t decode_start_pos =
              std::max<int64_t>(kv_lens[seq_idx] - seq_q_len, 0);
          for (int64_t token_idx = 0; token_idx < seq_q_len; ++token_idx) {
            const int64_t abs_pos = decode_start_pos + token_idx;
            torch::Tensor cos_row;
            torch::Tensor sin_row;
            if ((abs_pos + 1) % compress_ratio_ == 0) {
              if (compressed_cos.defined() && compressed_sin.defined() &&
                  compressed_cos.size(0) > decode_compressed_rope_offset &&
                  compressed_sin.size(0) > decode_compressed_rope_offset) {
                cos_row = compressed_cos.slice(
                    /*dim=*/0,
                    /*start=*/decode_compressed_rope_offset,
                    /*end=*/decode_compressed_rope_offset + 1);
                sin_row = compressed_sin.slice(
                    /*dim=*/0,
                    /*start=*/decode_compressed_rope_offset,
                    /*end=*/decode_compressed_rope_offset + 1);
              }
              ++decode_compressed_rope_offset;
            }
            auto token_hidden = hidden_seq.slice(
                /*dim=*/0, /*start=*/token_idx, /*end=*/token_idx + 1);
            auto new_cmp = compress_decode_step(
                token_hidden, abs_pos, cos_row, sin_row, seq_idx);
            torch::Tensor new_indexer_cmp;
            if (use_indexer_attention) {
              new_indexer_cmp = compress_indexer_decode_step(
                  token_hidden, abs_pos, cos_row, sin_row, seq_idx);
            }
            if (new_cmp.defined() && new_cmp.numel() > 0) {
              if (retain_compressed_history) {
                if (compressor_kv_history_[seq_idx].defined() &&
                    compressor_kv_history_[seq_idx].numel() > 0) {
                  compressor_kv_history_[seq_idx] =
                      torch::cat({compressor_kv_history_[seq_idx], new_cmp},
                                 /*dim=*/0)
                          .contiguous();
                } else {
                  compressor_kv_history_[seq_idx] = new_cmp.contiguous();
                }
              }
              current_compressed_rows.push_back(new_cmp);
              decode_compressed_to_cache.push_back(new_cmp);
            }
            if (new_indexer_cmp.defined() && new_indexer_cmp.numel() > 0) {
              if (use_paged_indexer_cache) {
                decode_indexer_to_cache.push_back(new_indexer_cmp);
              } else {
                if (indexer_kv_history_[seq_idx].defined() &&
                    indexer_kv_history_[seq_idx].numel() > 0) {
                  indexer_kv_history_[seq_idx] =
                      torch::cat(
                          {indexer_kv_history_[seq_idx], new_indexer_cmp},
                          /*dim=*/0)
                          .contiguous();
                } else {
                  indexer_kv_history_[seq_idx] = new_indexer_cmp.contiguous();
                }
              }
            }
          }
        }
        const int64_t cmp_len = kv_lens[seq_idx] / compress_ratio_;
        const int64_t dense_tail_len =
            static_cast<int64_t>(current_compressed_rows.size());
        if (use_paged_decode_attention &&
            dsv4_musa_paged_compressed_decode_enabled() &&
            cmp_len >= dense_tail_len && cmp_cache.defined() &&
            cmp_block_table.defined()) {
          paged_cmp_cache = cmp_cache;
          paged_cmp_block_table = cmp_block_table;
          paged_cmp_len = cmp_len - dense_tail_len;
          if (!current_compressed_rows.empty()) {
            cmp_seq = torch::cat(current_compressed_rows, /*dim=*/0);
          }
        } else {
          if (retain_compressed_history) {
            cmp_seq = compressor_kv_history_[seq_idx];
          }
          if (!cmp_seq.defined() && !use_indexer_attention) {
            cmp_seq = gather_cache(cmp_cache,
                                   cmp_block_table,
                                   static_cast<int64_t>(seq_idx),
                                   cmp_len);
            maybe_sync_attention_stage(layer_id_, "gather_cmp_cache", cmp_seq);
          }
        }
      }
    }
    record_attention_detail_boundary(prefill_profile, 1);
    torch::Tensor cmp_indices;
    torch::Tensor cmp_physical_indices;
    torch::Tensor cmp_extra_physical_indices;
    const int64_t seq_q_len = q_end - q_start;
    const int64_t q_abs_start =
        use_current_prefill_kv
            ? (sp_context == nullptr ? 0 : sp_context->local_offset)
        : is_chunked_prefill && sp_context != nullptr
            ? std::max<int64_t>(kv_lens[seq_idx] -
                                    sp_context->total_tokens +
                                    sp_context->local_offset,
                                0)
            : std::max<int64_t>(kv_lens[seq_idx] - seq_q_len, 0);
    const bool compact_spec_verify = compact_spec_query;
    const bool prepare_mate_indices_with_topk =
        !use_current_prefill_kv && seq_q_len == 1 &&
        compress_ratio_ == 4 && use_indexer_attention &&
        query_ranges.size() <= 1 && mate_cmp_cache.defined() &&
        mate_swa_cache.defined() && cmp_block_table.defined() &&
        swa_block_table.defined() &&
        (!compact_spec_verify || dsv4_musa_compact_mate_graph_enabled());
    torch::Tensor index_kv;
    const int64_t index_len = kv_lens[seq_idx] / 4;
    const bool use_fused_indexer_topk =
        use_paged_indexer_cache && dsv4_musa_fused_indexer_topk_enabled() &&
        (seq_q_len == 1 || compact_spec_verify);
    if (use_paged_indexer_cache && index_len > 0) {
      // A decode step on a C4 boundary produces a row consumed immediately.
      flush_decode_compressed_cache();
      if (!use_fused_indexer_topk) {
        index_kv = gather_indexer_cache(index_cache,
                                        index_scale_cache,
                                        index_block_table,
                                        static_cast<int64_t>(seq_idx),
                                        index_len,
                                        hidden_states.scalar_type());
        maybe_sync_attention_stage(layer_id_, "indexer_cache_gather", index_kv);
      }
    } else if (seq_idx < indexer_kv_history_.size()) {
      index_kv = indexer_kv_history_[seq_idx];
    }
    if (apply_sparse_indexer_attention && index_len > 0 &&
        (use_fused_indexer_topk ||
         (index_kv.defined() && index_kv.size(0) == index_len))) {
      auto qr_seq = qr.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end);
      auto hidden_seq =
          hidden_states.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end);
      auto index_cos =
          active_cos.defined()
              ? active_cos.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end)
              : torch::Tensor();
      auto index_sin =
          active_sin.defined()
              ? active_sin.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end)
              : torch::Tensor();
      if (compact_spec_verify && seq_q_len > 1 && use_paged_indexer_cache) {
        std::vector<torch::Tensor> per_token_indices;
        per_token_indices.reserve(static_cast<size_t>(seq_q_len));
        const bool use_spec_indices_workspace =
            decode_spec_indices_output_.defined() &&
            decode_spec_indices_output_.size(0) >= seq_q_len &&
            decode_spec_indices_output_.size(1) == index_topk_;
        auto spec_indices_workspace =
            use_spec_indices_workspace
                ? decode_spec_indices_output_.narrow(
                      /*dim=*/0, /*start=*/0, /*length=*/seq_q_len)
                : torch::Tensor();
        const bool use_spec_mate_physical_workspace =
            use_spec_indices_workspace &&
            dsv4_musa_compact_mate_graph_enabled() &&
            decode_spec_mate_physical_indices_.defined() &&
            decode_spec_mate_extra_physical_indices_.defined() &&
            decode_spec_mate_physical_indices_.size(0) >= seq_q_len &&
            decode_spec_mate_physical_indices_.size(1) == index_topk_ &&
            decode_spec_mate_extra_physical_indices_.size(0) >= seq_q_len &&
            decode_spec_mate_extra_physical_indices_.size(1) == 128;
        auto spec_mate_physical_workspace =
            use_spec_mate_physical_workspace
                ? decode_spec_mate_physical_indices_.narrow(
                      /*dim=*/0, /*start=*/0, /*length=*/seq_q_len)
                : torch::Tensor();
        auto spec_mate_extra_physical_workspace =
            use_spec_mate_physical_workspace
                ? decode_spec_mate_extra_physical_indices_.narrow(
                      /*dim=*/0, /*start=*/0, /*length=*/seq_q_len)
                : torch::Tensor();
        int64_t completed_token_indices = 0;
        for (int64_t token_idx = 0; token_idx < seq_q_len; ++token_idx) {
          const int64_t token_index_len = std::clamp<int64_t>(
              (q_abs_start + token_idx + 1) / 4, 0, index_len);
          if (token_index_len <= 0) {
            per_token_indices.clear();
            break;
          }
          torch::Tensor token_mate_physical_indices;
          torch::Tensor token_mate_extra_physical_indices;
          auto token_indices = build_indexer_topk(
              qr_seq.slice(/*dim=*/0,
                           /*start=*/token_idx,
                           /*end=*/token_idx + 1),
              hidden_seq.slice(/*dim=*/0,
                               /*start=*/token_idx,
                               /*end=*/token_idx + 1),
              packed_indexer_head_weights.defined()
                  ? packed_indexer_head_weights.slice(
                        /*dim=*/0,
                        /*start=*/q_start + token_idx,
                        /*end=*/q_start + token_idx + 1)
                  : torch::Tensor(),
              packed_indexer_query.defined()
                  ? packed_indexer_query.slice(
                        /*dim=*/0,
                        /*start=*/q_start + token_idx,
                        /*end=*/q_start + token_idx + 1)
                  : torch::Tensor(),
              index_cos.defined() ? index_cos.slice(/*dim=*/0,
                                                    /*start=*/token_idx,
                                                    /*end=*/token_idx + 1)
                                  : torch::Tensor(),
              index_sin.defined() ? index_sin.slice(/*dim=*/0,
                                                    /*start=*/token_idx,
                                                    /*end=*/token_idx + 1)
                                  : torch::Tensor(),
              index_kv,
              index_cache,
              index_scale_cache,
              index_block_table,
              static_cast<int64_t>(seq_idx),
              token_index_len,
              q_abs_start + token_idx,
              use_spec_mate_physical_workspace ? cmp_block_table
                                                : torch::Tensor(),
              use_spec_mate_physical_workspace ? swa_block_table
                                                : torch::Tensor(),
              use_spec_mate_physical_workspace
                  ? q_abs_start + token_idx + 1
                  : int64_t{0},
              use_spec_mate_physical_workspace ? window_size_ : int64_t{0},
              use_spec_mate_physical_workspace ? mate_cmp_cache.size(1)
                                                : int64_t{0},
              use_spec_mate_physical_workspace
                  ? &token_mate_physical_indices
                  : nullptr,
              use_spec_mate_physical_workspace
                  ? &token_mate_extra_physical_indices
                  : nullptr,
              use_spec_indices_workspace
                  ? spec_indices_workspace.narrow(
                        /*dim=*/0, /*start=*/token_idx, /*length=*/1)
                  : torch::Tensor());
          if (!token_indices.defined()) {
            per_token_indices.clear();
            break;
          }
          if (use_spec_mate_physical_workspace) {
            if (!token_mate_physical_indices.defined() ||
                !token_mate_extra_physical_indices.defined()) {
              per_token_indices.clear();
              break;
            }
            spec_mate_physical_workspace
                .narrow(/*dim=*/0, /*start=*/token_idx, /*length=*/1)
                .copy_(token_mate_physical_indices);
            spec_mate_extra_physical_workspace
                .narrow(/*dim=*/0, /*start=*/token_idx, /*length=*/1)
                .copy_(token_mate_extra_physical_indices);
          }
          if (use_spec_indices_workspace) {
            spec_indices_workspace
                .narrow(/*dim=*/0, /*start=*/token_idx, /*length=*/1)
                .copy_(token_indices);
            ++completed_token_indices;
          } else {
            per_token_indices.push_back(token_indices);
          }
        }
        if (use_spec_indices_workspace &&
            completed_token_indices == seq_q_len) {
          cmp_indices = spec_indices_workspace;
          if (use_spec_mate_physical_workspace) {
            cmp_physical_indices = spec_mate_physical_workspace;
            cmp_extra_physical_indices = spec_mate_extra_physical_workspace;
          }
        } else if (per_token_indices.size() ==
                   static_cast<size_t>(seq_q_len)) {
          cmp_indices = torch::cat(per_token_indices, /*dim=*/0);
        }
      }
      if (!cmp_indices.defined()) {
        g_active_indexer_profile_state = prefill_profile;
        cmp_indices = build_indexer_topk(
            qr_seq,
            hidden_seq,
            packed_indexer_head_weights.defined()
                ? packed_indexer_head_weights.slice(
                      /*dim=*/0,
                      /*start=*/q_start,
                      /*end=*/q_end)
                : torch::Tensor(),
            packed_indexer_query.defined() ? packed_indexer_query.slice(
                                                 /*dim=*/0,
                                                 /*start=*/q_start,
                                                 /*end=*/q_end)
                                           : torch::Tensor(),
            index_cos,
            index_sin,
            index_kv,
            index_cache,
            index_scale_cache,
            index_block_table,
            static_cast<int64_t>(seq_idx),
            index_len,
            q_abs_start,
            prepare_mate_indices_with_topk ? cmp_block_table : torch::Tensor(),
            prepare_mate_indices_with_topk ? swa_block_table : torch::Tensor(),
            prepare_mate_indices_with_topk ? kv_lens[seq_idx] : int64_t{0},
            prepare_mate_indices_with_topk ? window_size_ : int64_t{0},
            prepare_mate_indices_with_topk ? mate_cmp_cache.size(1)
                                           : int64_t{0},
            prepare_mate_indices_with_topk ? &cmp_physical_indices : nullptr,
            prepare_mate_indices_with_topk ? &cmp_extra_physical_indices
                                           : nullptr);
        g_active_indexer_profile_state = nullptr;
      }
      maybe_sync_attention_stage(layer_id_, "indexer_topk", cmp_indices);
    }
    record_attention_detail_boundary(prefill_profile, 2);
    torch::Tensor seq_output;
    if (use_indexer_attention && !use_current_prefill_kv &&
        dsv4_musa_mate_fused_dsa_trace_enabled()) {
      const int64_t index_history_rows =
          index_kv.defined() ? index_kv.size(0) : -1;
      LOG(INFO) << "[DSV4_MATE_ROUTE] layer=" << layer_id_ << " seq=" << seq_idx
                << " decode_ready"
                << " cmp_rows="
                << (cmp_seq.defined() ? cmp_seq.size(0) : int64_t{-1})
                << " index_history_rows=" << index_history_rows
                << " indices_defined=" << cmp_indices.defined()
                << " mate_cmp_cache=" << mate_cmp_cache.defined()
                << " mate_swa_cache=" << mate_swa_cache.defined()
                << " cmp_block_table=" << cmp_block_table.defined()
                << " swa_block_table=" << swa_block_table.defined();
    }
    const bool allow_mate_sparse_attention =
        query_ranges.size() <= 1 ||
        dsv4_musa_mate_fused_dsa_multi_sequence_enabled();
    record_attention_detail_boundary(prefill_profile, 3);
    const auto run_mate_sparse_for_query =
        [&](const torch::Tensor& logical_indices) -> torch::Tensor {
      // The compact q2 Graph path is intentionally kept on the persistent
      // paged fallback for now.  MODEL1's FFI launch is not capture-safe for
      // the q2 shape (r70: operation not permitted while stream is
      // capturing), and falling through after the exception poisons the
      // capture stream before the paged kernel can be recorded.  The scalar
      // q1 decode route remains the validated fast path.
      // Keep the experimental path available for isolated capture debugging,
      // but require an explicit opt-in so a failed experiment cannot make
      // the normal MTP Graph service fail during startup.
      const bool compact_mate_graph_optin =
          dsv4_musa_compact_mate_graph_enabled();
      if (!compact_spec_verify || q_seq.size(0) == 1) {
        return mate_sparse_attention(q_seq,
                                     mate_cmp_cache,
                                     logical_indices,
                                     cmp_block_table,
                                     mate_swa_cache,
                                     swa_block_table,
                                     static_cast<int64_t>(seq_idx),
                                     kv_lens[seq_idx],
                                     std::nullopt,
                                     cmp_physical_indices,
                                     cmp_extra_physical_indices);
      }
      if (!compact_mate_graph_optin) {
        if (dsv4_musa_mate_fused_dsa_trace_enabled()) {
          LOG_FIRST_N(INFO, 1)
              << "[DSV4_MUSA_COMPACT_MATE_DISABLED] "
              << "q2 Graph uses dense paged fallback; set "
              << "XLLM_DSV4_MUSA_COMPACT_MATE_GRAPH=1 to opt in";
        }
        return torch::Tensor();
      }
      if (!logical_indices.defined() || logical_indices.dim() != 2 ||
          (logical_indices.size(0) != 1 &&
           logical_indices.size(0) != q_seq.size(0))) {
        return torch::Tensor();
      }

      // Mate returns a view of a thread-local output workspace.  Keeping that
      // view across the next invocation aliases the same storage, so q1
      // overwrites q0 and every row in the final cat becomes the last token's
      // attention output.  This is especially destructive for long-context
      // MTP validation, where q0 must predict the proposal while q1 produces
      // the bonus token.  Copy each invocation into its stable destination
      // before the workspace is reused.
      const bool use_compact_output_workspace =
          attn_metadata.is_acl_graph && decode_spec_attention_output_.defined() &&
          decode_spec_attention_output_.size(0) >= q_seq.size(0) &&
          decode_spec_attention_output_.size(1) == q_seq.size(1) &&
          decode_spec_attention_output_.size(2) == q_seq.size(2) &&
          decode_spec_attention_output_.scalar_type() == q_seq.scalar_type() &&
          decode_spec_attention_output_.device() == q_seq.device();
      auto compact_output =
          use_compact_output_workspace
              ? decode_spec_attention_output_.narrow(
                    /*dim=*/0, /*start=*/0, /*length=*/q_seq.size(0))
              : torch::empty_like(q_seq);
      if (compact_spec_verify && dsv4_musa_compact_batched_dsa_enabled()) {
        auto batched_indices =
            logical_indices.size(0) == q_seq.size(0)
                ? logical_indices
                : logical_indices
                      .expand({q_seq.size(0), logical_indices.size(1)})
                      .contiguous();
        auto batched_output =
            mate_sparse_attention(q_seq,
                                  mate_cmp_cache,
                                  batched_indices,
                                  cmp_block_table,
                                  mate_swa_cache,
                                  swa_block_table,
                                  static_cast<int64_t>(seq_idx),
                                  kv_lens[seq_idx],
                                  compact_output);
        if (batched_output.defined()) {
          LOG_FIRST_N(INFO, 1)
              << "[DSV4_MUSA_COMPACT_SPEC_DSA] batched MODEL1 active"
              << " q_len=" << q_seq.size(0)
              << " final_kv_len=" << kv_lens[seq_idx];
          return batched_output;
        }
      }

      // Preserve the proven correctness fallback for a missing AOT, rejected
      // ABI, or runtime exception. Each scalar result is copied before the
      // thread-local Mate workspace is reused by the next validation row.
      for (int64_t token_idx = 0; token_idx < q_seq.size(0); ++token_idx) {
        auto token_indices = logical_indices.size(0) == 1
                                 ? logical_indices
                                 : logical_indices.slice(/*dim=*/0,
                                                         /*start=*/token_idx,
                                                         /*end=*/token_idx + 1);
        // The persistent q2 workspaces are sized for the whole compact
        // batch.  Mate's scalar ABI requires the physical-index view to have
        // the same [1, topk] shape as this token; passing the full [q2, topk]
        // workspace makes it rebuild indices inside Graph capture.
        auto token_physical_indices =
            cmp_physical_indices.defined() &&
                    cmp_physical_indices.size(0) >= q_seq.size(0)
                ? cmp_physical_indices.slice(/*dim=*/0,
                                             /*start=*/token_idx,
                                             /*end=*/token_idx + 1)
                : torch::Tensor();
        auto token_extra_physical_indices =
            cmp_extra_physical_indices.defined() &&
                    cmp_extra_physical_indices.size(0) >= q_seq.size(0)
                ? cmp_extra_physical_indices.slice(/*dim=*/0,
                                                   /*start=*/token_idx,
                                                   /*end=*/token_idx + 1)
                : torch::Tensor();
        const int64_t token_kv_len =
            kv_lens[seq_idx] - (q_seq.size(0) - 1 - token_idx);
        auto token_output =
            mate_sparse_attention(q_seq.slice(/*dim=*/0,
                                              /*start=*/token_idx,
                                              /*end=*/token_idx + 1),
                                  mate_cmp_cache,
                                  token_indices,
                                  cmp_block_table,
                                  mate_swa_cache,
                                  swa_block_table,
                                  static_cast<int64_t>(seq_idx),
                                  token_kv_len,
                                  compact_output.slice(/*dim=*/0,
                                                       /*start=*/token_idx,
                                                       /*end=*/token_idx + 1),
                                  token_physical_indices,
                                  token_extra_physical_indices);
        if (!token_output.defined()) {
          return torch::Tensor();
        }
      }
      return compact_output;
    };
    if (use_indexer_attention && !use_current_prefill_kv &&
        allow_mate_sparse_attention && cmp_indices.defined() &&
        mate_cmp_cache.defined() && mate_swa_cache.defined() &&
        cmp_block_table.defined() && swa_block_table.defined()) {
      // TopK may select the compressed row produced at this decode step.
      // Commit pending rows before the packed cache is consumed by Mate.
      flush_decode_compressed_cache();
      seq_output = run_mate_sparse_for_query(cmp_indices);
      maybe_sync_attention_stage(
          layer_id_, "mate_sparse_attention", seq_output);
      if (compact_spec_verify && seq_output.defined()) {
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MUSA_COMPACT_SPEC_MATE] C4 MODEL1 active"
            << " q_len=" << q_seq.size(0)
            << " final_kv_len=" << kv_lens[seq_idx];
      }
    }
    // C128 attends every compressed row plus the last 128 SWA rows. Reuse the
    // same MODEL1 decode kernel as C4, but feed it a persistent [0, 512)
    // logical-index tensor and set the dynamic valid length to kv_len / 128.
    // At the 2.5K target this is only about 19 compressed rows. Any missing
    // cache/AOT/shape prerequisite leaves seq_output undefined and preserves
    // the established paged-compressed attention fallback below.
    if (!seq_output.defined() && compress_ratio_ == 128 &&
        !compact_spec_verify && !use_current_prefill_kv &&
        allow_mate_sparse_attention &&
        mate_cmp_cache.defined() && mate_swa_cache.defined() &&
        cmp_block_table.defined() && swa_block_table.defined() &&
        kv_lens[seq_idx] / compress_ratio_ > 0) {
      flush_decode_compressed_cache();
      auto all_compressed_indices = dsv4_mate_all_compressed_indices(q_seq);
      seq_output = run_mate_sparse_for_query(all_compressed_indices);
      if (seq_output.defined()) {
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MATE_C128_DECODE] layer=" << layer_id_
            << " compressed_rows=" << kv_lens[seq_idx] / compress_ratio_;
      }
      maybe_sync_attention_stage(
          layer_id_, "mate_c128_sparse_attention", seq_output);
    }
    record_attention_detail_boundary(prefill_profile, 4);
    const bool verify_mate_dsa = dsv4_musa_mate_fused_dsa_verify_enabled() &&
                                 seq_output.defined() && layer_id_ == 2;
    if (verify_mate_dsa) {
      auto reference_kv = kv_seq;
      if (!reference_kv.defined()) {
        reference_kv = gather_cache(ori_kv,
                                    swa_block_table,
                                    static_cast<int64_t>(seq_idx),
                                    kv_lens[seq_idx]);
      }
      auto reference_cmp = cmp_seq;
      if ((!reference_cmp.defined() || reference_cmp.numel() == 0) &&
          cmp_cache.defined() && cmp_block_table.defined()) {
        const int64_t cmp_len = kv_lens[seq_idx] / compress_ratio_;
        reference_cmp = gather_cache(
            cmp_cache, cmp_block_table, static_cast<int64_t>(seq_idx), cmp_len);
      }
      torch::Tensor selected_reference_output;
      if (layer_id_ == 2 && reference_kv.defined() && reference_cmp.defined()) {
        auto flat_logical = cmp_indices.reshape({-1}).to(torch::kLong);
        auto valid_logical = flat_logical.ge(0).logical_and(
            flat_logical.lt(reference_cmp.size(0)));
        auto selected_logical =
            torch::masked_select(flat_logical, valid_logical).contiguous();
        auto packed_cmp =
            dequantize_mate_model1_logical_rows(mate_cmp_cache,
                                                cmp_indices,
                                                cmp_block_table,
                                                static_cast<int64_t>(seq_idx));
        auto reference_cmp_selected = reference_cmp.index_select(
            /*dim=*/0, selected_logical);

        const int64_t extra_len =
            std::min<int64_t>({window_size_, int64_t{128}, kv_lens[seq_idx]});
        auto extra_logical = torch::arange(kv_lens[seq_idx] - extra_len,
                                           kv_lens[seq_idx],
                                           torch::TensorOptions()
                                               .dtype(torch::kInt32)
                                               .device(q_seq.device()))
                                 .view({1, -1});
        auto packed_extra =
            dequantize_mate_model1_logical_rows(mate_swa_cache,
                                                extra_logical,
                                                swa_block_table,
                                                static_cast<int64_t>(seq_idx));
        auto reference_extra = reference_kv.slice(
            /*dim=*/0,
            /*start=*/reference_kv.size(0) - extra_len,
            /*end=*/reference_kv.size(0));

        if (packed_cmp.defined() &&
            packed_cmp.sizes() == reference_cmp_selected.sizes() &&
            packed_extra.defined() &&
            packed_extra.sizes() == reference_extra.sizes()) {
          auto cmp_diff = (packed_cmp.to(torch::kFloat32) -
                           reference_cmp_selected.to(torch::kFloat32))
                              .abs();
          auto extra_diff = (packed_extra.to(torch::kFloat32) -
                             reference_extra.to(torch::kFloat32))
                                .abs();
          LOG(INFO) << "[DSV4_MATE_DSA_CACHE_VERIFY] layer=" << layer_id_
                    << " cmp_rows=" << packed_cmp.size(0)
                    << " cmp_max_abs=" << cmp_diff.max().item<float>()
                    << " cmp_mean_abs=" << cmp_diff.mean().item<float>()
                    << " extra_rows=" << packed_extra.size(0)
                    << " extra_max_abs=" << extra_diff.max().item<float>()
                    << " extra_mean_abs=" << extra_diff.mean().item<float>();
        }
        auto selected_reference_kv =
            torch::cat({reference_cmp_selected, reference_extra}, /*dim=*/0);
        selected_reference_output = selected_kv_attention_reference(
            q_seq, selected_reference_kv, attn_sink_, softmax_scale_);
        auto all_reference_kv =
            torch::cat({reference_cmp, reference_extra}, /*dim=*/0);
        auto all_reference_output = selected_kv_attention_reference(
            q_seq, all_reference_kv, attn_sink_, softmax_scale_);
        if (selected_reference_output.defined() &&
            all_reference_output.defined()) {
          auto selected_all_diff =
              (selected_reference_output.to(torch::kFloat32) -
               all_reference_output.to(torch::kFloat32))
                  .abs();
          LOG(INFO) << "[DSV4_MATE_DSA_INDEX_VERIFY] layer=" << layer_id_
                    << " indices=" << tensor_i64_prefix(cmp_indices)
                    << " selected_vs_all_max="
                    << selected_all_diff.max().item<float>()
                    << " selected_vs_all_mean="
                    << selected_all_diff.mean().item<float>();
        }
      }
      auto reference_output =
          dense_attention(q_seq,
                          reference_kv,
                          reference_cmp,
                          cmp_indices,
                          /*causal=*/compact_spec_verify,
                          q_abs_start,
                          /*use_full_kv=*/compact_spec_verify);
      if (reference_output.defined()) {
        if (selected_reference_output.defined() && layer_id_ == 2) {
          auto ref_diff = (reference_output.to(torch::kFloat32) -
                           selected_reference_output.to(torch::kFloat32))
                              .abs();
          LOG(INFO) << "[DSV4_MATE_DSA_REFERENCE_VERIFY] layer=" << layer_id_
                    << " max_abs=" << ref_diff.max().item<float>()
                    << " mean_abs=" << ref_diff.mean().item<float>();
        }
        auto diff = (seq_output.to(torch::kFloat32) -
                     reference_output.to(torch::kFloat32))
                        .abs();
        LOG(INFO) << "[DSV4_MATE_DSA_VERIFY] layer=" << layer_id_
                  << " seq=" << seq_idx << " kv_len=" << kv_lens[seq_idx]
                  << " max_abs=" << diff.max().item<float>()
                  << " mean_abs=" << diff.mean().item<float>();
        // Verification is non-invasive: return the established DSA fallback.
        seq_output = reference_output;
      }
    }
    if (use_paged_decode_attention &&
        (!seq_output.defined() || verify_mate_dsa)) {
      torch::Tensor paged_output;
      // The MUSA paged C1 kernel has a single-query ABI.  Compact MTP keeps
      // current+proposal in one q_len=(k+1) range, so passing the whole range
      // makes paged_dense_attention reject the shape and the fallback below
      // can accidentally route decode through the local-prefill AOT.  Replay
      // the proven single-token kernel once per validation position, trimming
      // the visible KV length so an earlier target token cannot see a later
      // proposal already present in the paged cache.
      if (compact_spec_verify && q_seq.size(0) > 1) {
        std::vector<torch::Tensor> token_outputs;
        token_outputs.reserve(static_cast<size_t>(q_seq.size(0)));
        const bool use_spec_attention_workspace =
            decode_spec_attention_output_.defined() &&
            decode_spec_attention_output_.size(0) >= q_seq.size(0) &&
            decode_spec_attention_output_.size(1) == q_seq.size(1) &&
            decode_spec_attention_output_.size(2) == q_seq.size(2);
        auto spec_attention_workspace =
            use_spec_attention_workspace
                ? decode_spec_attention_output_.narrow(
                      /*dim=*/0, /*start=*/0, /*length=*/q_seq.size(0))
                : torch::Tensor();
        int64_t completed_token_outputs = 0;
        for (int64_t token_idx = 0; token_idx < q_seq.size(0); ++token_idx) {
          const int64_t token_kv_len =
              kv_lens[seq_idx] - (q_seq.size(0) - 1 - token_idx);
          const int64_t dense_compressed_rows =
              cmp_seq.defined() ? cmp_seq.size(0) : 0;
          const int64_t token_compressed_len =
              compress_ratio_ > 1 ? token_kv_len / compress_ratio_ : 0;
          const int64_t token_paged_compressed_len = std::min<int64_t>(
              paged_cmp_len,
              std::max<int64_t>(
                  token_compressed_len - dense_compressed_rows, 0));
          auto token_output =
              paged_dense_attention(q_seq.slice(/*dim=*/0,
                                                /*start=*/token_idx,
                                                /*end=*/token_idx + 1),
                                    ori_kv,
                                    swa_block_table,
                                    static_cast<int64_t>(seq_idx),
                                    token_kv_len,
                                    compact_spec_dynamic_kv_lens.defined()
                                        ? compact_spec_dynamic_kv_lens.narrow(
                                              /*dim=*/0,
                                              /*start=*/token_idx,
                                              /*length=*/1)
                                        : torch::Tensor(),
                                    cmp_seq,
                                    paged_cmp_cache,
                                    paged_cmp_block_table,
                                    token_paged_compressed_len);
          if (!token_output.defined()) {
            token_outputs.clear();
            break;
          }
          if (use_spec_attention_workspace) {
            spec_attention_workspace
                .narrow(/*dim=*/0, /*start=*/token_idx, /*length=*/1)
                .copy_(token_output);
            ++completed_token_outputs;
          } else {
            token_outputs.push_back(token_output);
          }
        }
        if (use_spec_attention_workspace &&
            completed_token_outputs == q_seq.size(0)) {
          paged_output = spec_attention_workspace;
        } else if (token_outputs.size() ==
                   static_cast<size_t>(q_seq.size(0))) {
          paged_output = torch::cat(token_outputs, /*dim=*/0);
        }
        if (paged_output.defined()) {
          LOG_FIRST_N(INFO, 1)
              << "[DSV4_MUSA_COMPACT_SPEC_PAGED] per-token decode active"
              << " q_len=" << q_seq.size(0)
              << " final_kv_len=" << kv_lens[seq_idx];
        }
      } else {
        paged_output = paged_dense_attention(
            q_seq,
            ori_kv,
            swa_block_table,
            static_cast<int64_t>(seq_idx),
            kv_lens[seq_idx],
            attn_metadata.is_acl_graph ? attn_metadata.actual_seq_lengths_kv
                                       : torch::Tensor(),
            cmp_seq,
            paged_cmp_cache,
            paged_cmp_block_table,
            paged_cmp_len);
      }
      maybe_sync_attention_stage(
          layer_id_, "paged_dense_attention", paged_output);
      if (!seq_output.defined()) {
        seq_output = paged_output;
      }
    }
    if (!seq_output.defined()) {
      if (compact_spec_verify) {
        LOG_FIRST_N(INFO, 64)
            << "[DSV4_MUSA_COMPACT_SPEC_DENSE_FALLBACK] layer=" << layer_id_
            << " ratio=" << compress_ratio_
            << " use_paged=" << use_paged_decode_attention
            << " indexer=" << use_indexer_attention
            << " q_len=" << q_seq.size(0)
            << " kv_len=" << kv_lens[seq_idx]
            << " cmp_defined=" << cmp_seq.defined()
            << " paged_cmp_len=" << paged_cmp_len;
      }
      if (use_paged_indexer_cache &&
          (!cmp_seq.defined() || cmp_seq.numel() == 0)) {
        const int64_t cmp_len = kv_lens[seq_idx] / compress_ratio_;
        cmp_seq = gather_cache(
            cmp_cache, cmp_block_table, static_cast<int64_t>(seq_idx), cmp_len);
        maybe_sync_attention_stage(
            layer_id_, "gather_cmp_cache_mate_fallback", cmp_seq);
      }
      if (paged_cmp_len > 0) {
        auto gathered_cmp = gather_cache(paged_cmp_cache,
                                         paged_cmp_block_table,
                                         static_cast<int64_t>(seq_idx),
                                         paged_cmp_len);
        cmp_seq = cmp_seq.defined() && cmp_seq.numel() > 0
                      ? torch::cat({gathered_cmp, cmp_seq}, /*dim=*/0)
                      : gathered_cmp;
        maybe_sync_attention_stage(
            layer_id_, "gather_cmp_cache_fallback", cmp_seq);
      }
      if (!kv_seq.defined()) {
        kv_seq = gather_cache(ori_kv,
                              swa_block_table,
                              static_cast<int64_t>(seq_idx),
                              kv_lens[seq_idx]);
        maybe_sync_attention_stage(layer_id_, "gather_swa_cache", kv_seq);
        if (!kv_seq.defined()) {
          kv_seq =
              kv.slice(/*dim=*/0, /*start=*/q_start, /*end=*/q_end).squeeze(1);
        }
      }
      // Chunked prefill and compact speculative verification both contain a
      // multi-token query range whose tokens are already present in the
      // gathered cache.  Treating either range as ordinary decode lets an
      // earlier query row attend to later rows.  Besides being non-causal, the
      // chunked C1/SWA path then falls back to a dense decode-style attention
      // instead of the Mate local-prefill kernel.  Reuse the causal full-KV
      // path for both cases: q_abs_start maps each local query row to its real
      // absolute position, and the compressed-cache mask applies the same
      // boundary to C4/C128 fallback rows.
      const bool causal_full_query =
          use_current_prefill_kv || is_chunked_prefill || compact_spec_verify;
      seq_output = dense_attention(q_seq,
                                   kv_seq,
                                   cmp_seq,
                                   cmp_indices,
                                   causal_full_query,
                                   q_abs_start,
                                   causal_full_query);
    }
    maybe_sync_attention_stage(layer_id_, "seq_dense_attention", seq_output);
    if (trace_layer0) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] layer0 seq=" << seq_idx << " q_range=["
                << q_start << "," << q_end << ")"
                << " kv_seq_shape=" << tensor_sizes_string(kv_seq)
                << " kv_seq_stats=" << tensor_stat_string(kv_seq)
                << " out_stats=" << tensor_stat_string(seq_output);
    }
    outputs.push_back(seq_output);
  }
  record_attention_detail_boundary(prefill_profile, 5);
  flush_decode_compressed_cache();
  auto persist_sequence_state = [&](torch::Tensor cache,
                                    const std::vector<torch::Tensor>& slots,
                                    const std::vector<torch::Tensor>& states,
                                    const char* stage) {
    if (!cache.defined()) {
      return;
    }
    std::vector<torch::Tensor> active_slots;
    std::vector<torch::Tensor> active_states;
    active_slots.reserve(query_ranges.size());
    active_states.reserve(query_ranges.size());
    for (size_t seq_idx = 0; seq_idx < query_ranges.size(); ++seq_idx) {
      if (seq_idx < slots.size() && slots[seq_idx].defined() &&
          seq_idx < states.size() && states[seq_idx].defined()) {
        if (trace_layer0) {
          LOG(INFO) << "[DSV4_MUSA_STATE] phase=persist kind=" << stage
                    << " seq=" << seq_idx
                    << " slots=" << tensor_i64_prefix(slots[seq_idx])
                    << " state=" << tensor_stat_string(states[seq_idx]);
        }
        active_slots.push_back(slots[seq_idx]);
        active_states.push_back(states[seq_idx]);
      }
    }
    if (active_slots.empty()) {
      return;
    }
    auto all_slots = active_slots.size() == 1
                         ? contiguous_if_needed(active_slots.front())
                         : torch::cat(active_slots, /*dim=*/0);
    auto all_states = active_states.size() == 1
                          ? contiguous_if_needed(active_states.front())
                          : torch::cat(active_states, /*dim=*/0);
    scatter_by_slot(cache, all_slots, all_states);
    maybe_sync_attention_stage(layer_id_, stage, all_states);
  };
  if (use_persistent_compressor_state) {
    persist_sequence_state(compressor_kv_cache,
                           compressor_kv_state_slots_by_seq,
                           compressor_kv_state_,
                           "compressor_kv_state_scatter");
    persist_sequence_state(compressor_score_cache,
                           compressor_score_state_slots_by_seq,
                           compressor_score_state_,
                           "compressor_score_state_scatter");
  }
  if (use_persistent_indexer_state) {
    persist_sequence_state(indexer_kv_state_cache,
                           indexer_kv_state_slots_by_seq,
                           indexer_kv_state_,
                           "indexer_kv_state_scatter");
    persist_sequence_state(indexer_score_state_cache,
                           indexer_score_state_slots_by_seq,
                           indexer_score_state_,
                           "indexer_score_state_scatter");
  }
  record_attention_detail_boundary(prefill_profile, 6);
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] attention layer=" << layer_id_
              << " dense_done seqs=" << query_ranges.size();
  }

  torch::Tensor attn_output;
  if (outputs.empty()) {
    if (q.size(0) == 1 && decode_paged_attention_output_.defined() &&
        decode_paged_attention_output_.sizes() == q.sizes() &&
        decode_paged_attention_output_.scalar_type() == q.scalar_type() &&
        decode_paged_attention_output_.device() == q.device()) {
      // A padded/empty DP-rank Graph bucket has zero-length query ranges even
      // though its persistent q tensor has one row.  Reuse the decode output
      // workspace instead of allocating zeros_like() during MUSA capture.
      decode_paged_attention_output_.zero_();
      attn_output = decode_paged_attention_output_;
    } else {
      attn_output = torch::zeros_like(q);
    }
  } else if (outputs.size() == 1) {
    attn_output = contiguous_if_needed(outputs.front());
  } else {
    attn_output = torch::cat(outputs, /*dim=*/0);
  }
  maybe_sync_attention_stage(layer_id_, "outputs_cat", attn_output);
  record_prefill_profile_boundary(prefill_profile, 3, profile_device_id);

  torch::Tensor inverse_rope_workspace;
  if (decode_inverse_rope_output_.defined() &&
      decode_inverse_rope_output_.dim() == attn_output.dim() &&
      decode_inverse_rope_output_.size(0) >= attn_output.size(0) &&
      decode_inverse_rope_output_.size(1) == attn_output.size(1) &&
      decode_inverse_rope_output_.size(2) == attn_output.size(2) &&
      decode_inverse_rope_output_.scalar_type() == attn_output.scalar_type() &&
      decode_inverse_rope_output_.device() == attn_output.device()) {
    inverse_rope_workspace = decode_inverse_rope_output_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/attn_output.size(0));
  }
  auto o = apply_interleaved_partial_rope(attn_output,
                                          nope_head_dim_,
                                          rope_head_dim_,
                                          active_cos,
                                          active_sin,
                                          /*inverse=*/true,
                                          inverse_rope_workspace,
                                          "attention_output");
  maybe_sync_attention_stage(layer_id_, "output_inverse_rope", o);
  const int64_t num_tokens = o.size(0);
  auto o_group = o.view({num_tokens, n_local_groups_, -1});
  auto wo_a = o_a_proj_->weight().view({n_local_groups_, o_lora_rank_, -1});
  torch::Tensor o_low_rank;
  if (n_local_groups_ == 1) {
    // TP8 DeepSeek-V4 owns one output group per rank. Match SGLang's fast
    // path and issue a plain GEMM instead of routing G=1 through einsum,
    // which materializes extra layout/copy work in TorchMUSA.
    if (num_tokens == 1) {
      ::xllm::kernel::DeepseekV4WoAM1Params wo_a_params;
      wo_a_params.input = o_group;
      wo_a_params.weight = wo_a;
      if (dsv4_musa_flashmla_fuse_sink_wo_a_enabled() &&
          decode_flashmla_retained_mass_.defined()) {
        wo_a_params.head_scales = decode_flashmla_retained_mass_;
      }
      if (decode_wo_a_output_.defined()) {
        wo_a_params.output = decode_wo_a_output_.narrow(
            /*dim=*/0, /*start=*/0, /*length=*/1);
      }
      o_low_rank = ::xllm::kernel::deepseek_v4_wo_a_m1(wo_a_params);
    }
    if (!o_low_rank.defined()) {
      if (num_tokens > 0 && decode_wo_a_output_.defined() &&
          decode_wo_a_output_.size(0) >= num_tokens) {
        auto wo_a_output = decode_wo_a_output_
                               .narrow(/*dim=*/0,
                                       /*start=*/0,
                                       /*length=*/num_tokens)
                               .view({num_tokens, o_lora_rank_});
        at::mm_out(wo_a_output,
                   o_group.select(/*dim=*/1, /*index=*/0),
                   wo_a.select(/*dim=*/0, /*index=*/0)
                       .transpose(/*dim0=*/0, /*dim1=*/1));
        o_low_rank = wo_a_output.view({num_tokens, 1, o_lora_rank_});
      } else {
        o_low_rank = torch::mm(o_group.select(/*dim=*/1, /*index=*/0),
                               wo_a.select(/*dim=*/0, /*index=*/0)
                                   .transpose(/*dim0=*/0, /*dim1=*/1))
                         .view({num_tokens, 1, o_lora_rank_});
      }
      LOG_FIRST_N(INFO, 1) << "[DSV4_MUSA_WO_A] G=1 torch::mm fallback active";
    } else {
      LOG_FIRST_N(INFO, 1) << "[DSV4_MUSA_WO_A] TP8 M=1 split-K kernel active";
    }
  } else {
    o_low_rank = torch::einsum("tgd,grd->tgr", {o_group, wo_a});
  }
  maybe_sync_attention_stage(layer_id_, "output_o_a_gemm", o_low_rank);
  record_prefill_profile_boundary(prefill_profile, 4, profile_device_id);
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] attention layer=" << layer_id_
              << " before_o_b shape=" << o_low_rank.sizes();
  }
  torch::Tensor output;
  if (dsv4_musa_split_ob_proj_enabled()) {
    auto o_b_input = o_low_rank.reshape({num_tokens, -1});
    const int64_t reduce_delay_us = dsv4_musa_attention_reduce_delay_us();
    const int64_t output_chunk_tokens = dsv4_musa_output_proj_chunk_tokens();
    // MCCL uses a communication stream. On long C128 prefills a faster rank
    // can otherwise enqueue output-projection collectives while another rank
    // still has dense attention work pending. Fence local prefill work once
    // before the first chunked collective; decode remains asynchronous.
    if (is_prefill_like) {
      maybe_sync_output_proj_prefill(o_low_rank,
                                     layer_id_,
                                     output_chunk_tokens,
                                     o_b_proj_->process_group());
    }
    if (output_chunk_tokens > 0 && num_tokens > output_chunk_tokens) {
      std::vector<torch::Tensor> output_chunks;
      output_chunks.reserve(static_cast<size_t>(
          (num_tokens + output_chunk_tokens - 1) / output_chunk_tokens));
      for (int64_t start = 0; start < num_tokens;
           start += output_chunk_tokens) {
        const int64_t end =
            std::min<int64_t>(start + output_chunk_tokens, num_tokens);
        auto input_chunk =
            o_b_input.slice(/*dim=*/0, /*start=*/start, /*end=*/end);
        auto output_chunk = o_b_proj_->forward_local(input_chunk);
        maybe_sync_attention_stage(
            layer_id_, "output_o_b_local_matmul", output_chunk);
        if (layer_id_ == 0 && output_chunk.size(0) > 1 && reduce_delay_us > 0) {
          std::this_thread::sleep_for(
              std::chrono::microseconds(reduce_delay_us));
        }
        if (dsv4_musa_attention_tp_custom_ar_out_of_place_enabled()) {
          if (!prefill_o_b_reduce_output_.defined() ||
              prefill_o_b_reduce_output_.dim() != 2 ||
              prefill_o_b_reduce_output_.size(0) != num_tokens ||
              prefill_o_b_reduce_output_.size(1) != output_chunk.size(1) ||
              prefill_o_b_reduce_output_.scalar_type() !=
                  output_chunk.scalar_type() ||
              prefill_o_b_reduce_output_.device() != output_chunk.device()) {
            prefill_o_b_reduce_output_ = torch::empty(
                {num_tokens, output_chunk.size(1)}, output_chunk.options());
          }
          torch::Tensor reduce_output = prefill_o_b_reduce_output_.slice(
              /*dim=*/0, /*start=*/start, /*end=*/end);
          output_chunk = xllm::parallel_state::reduce(
              output_chunk, o_b_proj_->process_group(), reduce_output);
        } else {
          output_chunk = xllm::parallel_state::reduce(
              output_chunk, o_b_proj_->process_group());
        }
        maybe_sync_attention_stage(
            layer_id_, "output_o_b_reduce", output_chunk);
        output_chunks.push_back(output_chunk);
      }
      output = torch::cat(output_chunks, /*dim=*/0).contiguous();
      maybe_sync_attention_stage(layer_id_, "output_o_b_chunks_cat", output);
      record_prefill_profile_boundary(prefill_profile, 5, profile_device_id);
    } else {
      if (num_tokens > 0 && decode_o_b_output_.defined() &&
          decode_o_b_output_.size(0) >= num_tokens) {
        output = o_b_proj_->forward_local(
            o_b_input,
            decode_o_b_output_.narrow(
                /*dim=*/0, /*start=*/0, /*length=*/num_tokens));
      } else {
        output = o_b_proj_->forward_local(o_b_input);
      }
      maybe_sync_attention_stage(layer_id_, "output_o_b_local_matmul", output);
      record_prefill_profile_boundary(prefill_profile, 5, profile_device_id);
      if (layer_id_ == 0 && num_tokens > 1 && reduce_delay_us > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(reduce_delay_us));
      }
      if (num_tokens > 0 && decode_o_b_reduce_output_.defined() &&
          decode_o_b_reduce_output_.size(0) >= num_tokens) {
        output = xllm::parallel_state::reduce(
            output,
            o_b_proj_->process_group(),
            decode_o_b_reduce_output_.narrow(
                /*dim=*/0, /*start=*/0, /*length=*/num_tokens));
      } else if (
          num_tokens > 1 &&
          dsv4_musa_attention_tp_custom_ar_out_of_place_enabled()) {
        if (!prefill_o_b_reduce_output_.defined() ||
            prefill_o_b_reduce_output_.sizes() != output.sizes() ||
            prefill_o_b_reduce_output_.scalar_type() != output.scalar_type() ||
            prefill_o_b_reduce_output_.device() != output.device()) {
          prefill_o_b_reduce_output_ = torch::empty_like(output);
        }
        output = xllm::parallel_state::reduce(
            output, o_b_proj_->process_group(), prefill_o_b_reduce_output_);
      } else {
        output =
            xllm::parallel_state::reduce(output, o_b_proj_->process_group());
      }
      maybe_sync_attention_stage(layer_id_, "output_o_b_reduce", output);
    }
  } else {
    output = o_b_proj_->forward(o_low_rank.reshape({num_tokens, -1}));
    record_prefill_profile_boundary(prefill_profile, 5, profile_device_id);
  }
  maybe_sync_attention_stage(layer_id_, "output_o_b_proj", output);
  finish_prefill_profile(prefill_profile,
                         layer_id_,
                         profile_device_id,
                         hidden_states.size(0),
                         compress_ratio_,
                         is_prefill_like);
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] attention layer=" << layer_id_
              << " end shape=" << output.sizes();
  }
  return std::make_tuple(output, std::nullopt);
}

void DSAttentionImpl::load_state_dict(const StateDict& state_dict) {
  q_a_proj_->load_state_dict(state_dict.get_dict_with_prefix("wq_a."));
  q_b_proj_->load_state_dict(state_dict.get_dict_with_prefix("wq_b."));
  q_layernorm_->load_state_dict(state_dict.get_dict_with_prefix("q_norm."));
  kv_proj_->load_state_dict(state_dict.get_dict_with_prefix("wkv."));
  kv_layernorm_->load_state_dict(state_dict.get_dict_with_prefix("kv_norm."));
  o_a_proj_->load_state_dict(state_dict.get_dict_with_prefix("wo_a."));
  // wo_a is consumed through a grouped einsum below instead of the common
  // Linear forward path, so it cannot remain as raw checkpoint FP8.
  o_a_proj_->materialize_fp8_weight_for_musa();
  o_b_proj_->load_state_dict(state_dict.get_dict_with_prefix("wo_b."));

  auto attn_sink = state_dict.get_tensor("attn_sink");
  if (!attn_sink.defined()) {
    attn_sink = state_dict.get_tensor("attn_sink.weight");
  }
  if (attn_sink.defined()) {
    if (attn_sink.dim() == 1 && attn_sink.size(0) == num_heads_ &&
        tp_size_ > 1) {
      CHECK_EQ(num_heads_ % tp_size_, 0)
          << "attn_sink full-head tensor size is not divisible by tp_size.";
      const int64_t shard_size = num_heads_ / tp_size_;
      const int64_t shard_start = tp_rank_ * shard_size;
      attn_sink = attn_sink.slice(/*dim=*/0,
                                  /*start=*/shard_start,
                                  /*end=*/shard_start + shard_size);
    }
    CHECK(attn_sink.dim() == 1 && attn_sink.size(0) == n_local_heads_)
        << "attn_sink shape mismatch, expected [" << n_local_heads_ << "], got "
        << attn_sink.sizes();

    torch::NoGradGuard no_grad;
    attn_sink_.copy_(attn_sink.to(attn_sink_.device()).to(attn_sink_.dtype()));
    attn_sink_loaded_ = true;
  }

  if (compressor_wkv_) {
    compressor_wkv_->load_state_dict(
        state_dict.get_dict_with_prefix("compressor.wkv."));
  }
  if (compressor_wgate_) {
    compressor_wgate_->load_state_dict(
        state_dict.get_dict_with_prefix("compressor.wgate."));
  }
  if (compressor_norm_) {
    compressor_norm_->load_state_dict(
        state_dict.get_dict_with_prefix("compressor.norm."));
  }
  auto compressor_ape = state_dict.get_tensor("compressor.ape");
  if (compressor_ape.defined() && compressor_ape_.defined()) {
    CHECK(compressor_ape.dim() == 2 &&
          compressor_ape.size(0) == compress_ratio_ &&
          compressor_ape.size(1) == compressor_coff_ * head_dim_)
        << "DeepSeek-V4 MUSA compressor.ape shape mismatch, expected ["
        << compress_ratio_ << "," << compressor_coff_ * head_dim_ << "], got "
        << compressor_ape.sizes();
    torch::NoGradGuard no_grad;
    compressor_ape_.copy_(compressor_ape.to(compressor_ape_.device())
                              .to(compressor_ape_.dtype()));
    compressor_ape_loaded_ = true;
  }

  if (indexer_wq_b_) {
    auto indexer_state = state_dict.get_dict_with_prefix("indexer.");
    indexer_wq_b_->load_state_dict(indexer_state.get_dict_with_prefix("wq_b."));
    indexer_weights_proj_->load_state_dict(
        indexer_state.get_dict_with_prefix("weights_proj."));
    indexer_compressor_wkv_->load_state_dict(
        indexer_state.get_dict_with_prefix("compressor.wkv."));
    indexer_compressor_wgate_->load_state_dict(
        indexer_state.get_dict_with_prefix("compressor.wgate."));
    indexer_compressor_norm_->load_state_dict(
        indexer_state.get_dict_with_prefix("compressor.norm."));
    auto indexer_ape = indexer_state.get_tensor("compressor.ape");
    if (indexer_ape.defined()) {
      CHECK(indexer_ape.dim() == 2 && indexer_ape.size(0) == 4 &&
            indexer_ape.size(1) == 2 * index_head_dim_)
          << "DeepSeek-V4 MUSA indexer compressor.ape shape mismatch, expected "
             "[4,"
          << 2 * index_head_dim_ << "], got " << indexer_ape.sizes();
      torch::NoGradGuard no_grad;
      indexer_compressor_ape_.copy_(
          indexer_ape.to(indexer_compressor_ape_.device())
              .to(indexer_compressor_ape_.dtype()));
      indexer_compressor_ape_loaded_ = true;
    }
  }

  if (compressor_wkv_ && compressor_wgate_) {
    const auto kv_weight = compressor_wkv_->weight();
    const auto gate_weight = compressor_wgate_->weight();
    const int64_t output_width = compressor_coff_ * head_dim_;
    const bool compatible =
        kv_weight.defined() && gate_weight.defined() && kv_weight.dim() == 2 &&
        gate_weight.dim() == 2 && kv_weight.size(0) == output_width &&
        gate_weight.size(0) == output_width &&
        kv_weight.size(1) == hidden_dim_ &&
        gate_weight.size(1) == hidden_dim_ &&
        kv_weight.scalar_type() == gate_weight.scalar_type() &&
        (kv_weight.scalar_type() == torch::kBFloat16 ||
         kv_weight.scalar_type() == torch::kFloat16) &&
        kv_weight.device() == gate_weight.device();
    if (compatible) {
      torch::NoGradGuard no_grad;
      compressor_wkv_gate_weight_ = register_parameter(
          "compressor_wkv_gate_weight",
          torch::cat({kv_weight, gate_weight}, /*dim=*/0).contiguous(),
          /*requires_grad=*/false);
      compressor_wkv_gate_weight_loaded_ = true;
      unregister_module("compressor_wkv");
      unregister_module("compressor_wgate");
      compressor_wkv_ = nullptr;
      compressor_wgate_ = nullptr;
      if (layer_id_ == 2) {
        LOG(INFO) << "[DSV4_MUSA_COMPRESS_PROJ] packed main wkv+wgate; M=1 "
                     "uses one GEMM, M>1 uses original row slices";
      }
    } else if (layer_id_ == 2) {
      LOG(INFO) << "[DSV4_MUSA_COMPRESS_PROJ] main fallback to separate "
                   "wkv/wgate modules; incompatible materialized weights";
    }
  }

  if (indexer_compressor_wkv_ && indexer_compressor_wgate_) {
    const auto kv_weight = indexer_compressor_wkv_->weight();
    const auto gate_weight = indexer_compressor_wgate_->weight();
    const int64_t output_width = 2 * index_head_dim_;
    const bool compatible =
        kv_weight.defined() && gate_weight.defined() && kv_weight.dim() == 2 &&
        gate_weight.dim() == 2 && kv_weight.size(0) == output_width &&
        gate_weight.size(0) == output_width &&
        kv_weight.size(1) == hidden_dim_ &&
        gate_weight.size(1) == hidden_dim_ &&
        kv_weight.scalar_type() == gate_weight.scalar_type() &&
        (kv_weight.scalar_type() == torch::kBFloat16 ||
         kv_weight.scalar_type() == torch::kFloat16) &&
        kv_weight.device() == gate_weight.device();
    if (compatible) {
      torch::NoGradGuard no_grad;
      indexer_compressor_wkv_gate_weight_ = register_parameter(
          "indexer_compressor_wkv_gate_weight",
          torch::cat({kv_weight, gate_weight}, /*dim=*/0).contiguous(),
          /*requires_grad=*/false);
      indexer_compressor_wkv_gate_weight_loaded_ = true;
      unregister_module("indexer_compressor_wkv");
      unregister_module("indexer_compressor_wgate");
      indexer_compressor_wkv_ = nullptr;
      indexer_compressor_wgate_ = nullptr;
      if (layer_id_ == 2) {
        LOG(INFO) << "[DSV4_MUSA_COMPRESS_PROJ] packed indexer wkv+wgate; "
                     "M=1 uses one GEMM, M>1 uses original row slices";
      }
    } else if (layer_id_ == 2) {
      LOG(INFO) << "[DSV4_MUSA_COMPRESS_PROJ] indexer fallback to separate "
                   "wkv/wgate modules; incompatible materialized weights";
    }
  }

  if (dsv4_musa_sp_fused_compressor_projection_enabled() &&
      compressor_wkv_gate_weight_loaded_ &&
      indexer_compressor_wkv_gate_weight_loaded_) {
    CHECK_EQ(compressor_wkv_gate_weight_.scalar_type(),
             indexer_compressor_wkv_gate_weight_.scalar_type());
    CHECK_EQ(compressor_wkv_gate_weight_.device(),
             indexer_compressor_wkv_gate_weight_.device());
    CHECK_EQ(compressor_wkv_gate_weight_.size(1),
             indexer_compressor_wkv_gate_weight_.size(1));
    torch::NoGradGuard no_grad;
    sp_joint_compressor_projection_weight_ = register_parameter(
        "sp_joint_compressor_projection_weight",
        torch::cat({compressor_wkv_gate_weight_,
                    indexer_compressor_wkv_gate_weight_},
                   /*dim=*/0)
            .contiguous(),
        /*requires_grad=*/false);
    if (layer_id_ == 2) {
      LOG(INFO) << "[DSV4_MUSA_SP_COMPRESSOR_PROJECTION] packed main and "
                   "indexer compressor projection weights";
    }
  }

  if (indexer_wq_b_) {
    const auto main_q_b_weight = q_b_proj_->weight();
    const auto indexer_q_b_weight = indexer_wq_b_->weight();
    const int64_t main_q_width = n_local_heads_ * head_dim_;
    const int64_t indexer_q_width = index_n_heads_ * index_head_dim_;
    const bool compatible_q_indexer_b_weights =
        main_q_b_weight.defined() && indexer_q_b_weight.defined() &&
        main_q_b_weight.dim() == 2 && indexer_q_b_weight.dim() == 2 &&
        main_q_b_weight.size(0) == main_q_width &&
        indexer_q_b_weight.size(0) == indexer_q_width &&
        main_q_b_weight.size(1) == q_lora_rank_ &&
        indexer_q_b_weight.size(1) == q_lora_rank_ &&
        main_q_b_weight.scalar_type() == indexer_q_b_weight.scalar_type() &&
        (main_q_b_weight.scalar_type() == torch::kBFloat16 ||
         main_q_b_weight.scalar_type() == torch::kFloat16) &&
        main_q_b_weight.device() == indexer_q_b_weight.device();
    if (compatible_q_indexer_b_weights) {
      torch::NoGradGuard no_grad;
      q_indexer_b_weight_ = register_parameter(
          "q_indexer_b_weight",
          torch::cat({main_q_b_weight, indexer_q_b_weight}, /*dim=*/0)
              .contiguous(),
          /*requires_grad=*/false);
      q_indexer_b_weight_loaded_ = true;
      unregister_module("q_b_proj");
      unregister_module("indexer_wq_b");
      q_b_proj_ = nullptr;
      indexer_wq_b_ = nullptr;
      if (layer_id_ == 2) {
        LOG(INFO) << "[DSV4_MUSA_Q_INDEXER_B] packed BF16/FP16 main+indexer "
                     "Q-B weights; M=1 uses one GEMM, M>1 uses original row "
                     "slices";
      }
    } else if (layer_id_ == 2) {
      LOG(INFO) << "[DSV4_MUSA_Q_INDEXER_B] fallback to separate main/indexer "
                   "Q-B modules; loaded weights are not compatible "
                   "materialized BF16/FP16";
    }
  }

  // The default MUSA FP8 fallback materializes these checkpoint weights once
  // to BF16.  Packing wq_a+wkv enables one decode GEMM.  C4 layers append the
  // tiny indexer head-weight projection to the same decode-only GEMM when its
  // materialized contract matches.  The original indexer module remains as
  // the M>1 prefill/speculative fallback, while the much larger q_a/kv modules
  // are released after their rows have been packed.
  const auto q_a_weight = q_a_proj_->weight();
  const auto kv_weight = kv_proj_->weight();
  const bool compatible_qkv_a_weights =
      q_a_weight.defined() && kv_weight.defined() && q_a_weight.dim() == 2 &&
      kv_weight.dim() == 2 && q_a_weight.size(0) == q_lora_rank_ &&
      kv_weight.size(0) == head_dim_ && q_a_weight.size(1) == hidden_dim_ &&
      kv_weight.size(1) == hidden_dim_ &&
      q_a_weight.scalar_type() == kv_weight.scalar_type() &&
      (q_a_weight.scalar_type() == torch::kBFloat16 ||
       q_a_weight.scalar_type() == torch::kFloat16) &&
      q_a_weight.device() == kv_weight.device();
  if (compatible_qkv_a_weights) {
    std::vector<torch::Tensor> packed_weights{q_a_weight, kv_weight};
    if (indexer_weights_proj_) {
      const auto indexer_weight = indexer_weights_proj_->weight();
      qkv_a_indexer_weight_loaded_ =
          indexer_weight.defined() && indexer_weight.dim() == 2 &&
          indexer_weight.size(0) == index_n_heads_ &&
          indexer_weight.size(1) == hidden_dim_ &&
          indexer_weight.scalar_type() == q_a_weight.scalar_type() &&
          indexer_weight.device() == q_a_weight.device();
      if (qkv_a_indexer_weight_loaded_) {
        packed_weights.push_back(indexer_weight);
      }
    }
    torch::NoGradGuard no_grad;
    qkv_a_weight_ =
        register_parameter("qkv_a_weight",
                           torch::cat(packed_weights, /*dim=*/0).contiguous(),
                           /*requires_grad=*/false);
    qkv_a_weight_loaded_ = true;
    unregister_module("q_a_proj");
    unregister_module("kv_proj");
    q_a_proj_ = nullptr;
    kv_proj_ = nullptr;
    if (layer_id_ == 0 || (layer_id_ == 2 && qkv_a_indexer_weight_loaded_)) {
      LOG(INFO) << "[DSV4_MUSA_QKV_A] packed BF16/FP16 wq_a+wkv"
                << (qkv_a_indexer_weight_loaded_ ? "+indexer_weights" : "")
                << "; single-token decode uses one GEMM, prefill uses "
                   "row-sliced original GEMM shapes";
    }
  } else if (layer_id_ == 0) {
    LOG(INFO) << "[DSV4_MUSA_QKV_A] fallback to separate wq_a/wkv modules; "
                 "loaded weights are not compatible materialized BF16/FP16";
  }

  // Allocate decode-only workspaces after packed weights have reached their
  // final shapes.  These tensors are deliberately not parameters: they hold
  // transient activations, but their addresses must remain stable across
  // whole-graph capture and replay.
  if (qkv_a_weight_loaded_) {
    const auto options = qkv_a_weight_.options();
    decode_qkv_a_output_ = torch::empty(
        {decode_workspace_tokens_, qkv_a_weight_.size(0)}, options);
    decode_q_down_ =
        torch::empty({decode_workspace_tokens_, q_lora_rank_}, options);
    decode_kv_down_ =
        torch::empty({decode_workspace_tokens_, head_dim_}, options);
    decode_qr_ =
        torch::empty({decode_workspace_tokens_, q_lora_rank_}, options);
    decode_paged_attention_output_ =
        torch::empty({1, n_local_heads_, head_dim_}, options);
    decode_spec_attention_output_ = torch::empty(
        {decode_workspace_tokens_, n_local_heads_, head_dim_}, options);
    decode_spec_kv_seq_lens_ = torch::empty(
        {decode_workspace_tokens_}, options.dtype(torch::kInt32));
    decode_inverse_rope_output_ =
        torch::empty(
            {decode_workspace_tokens_, n_local_heads_, head_dim_}, options);
    decode_flashmla_retained_mass_ =
        torch::empty({n_local_heads_}, options.dtype(torch::kFloat32));
    if (o_a_proj_ && n_local_groups_ == 1 && o_lora_rank_ > 0) {
      const auto o_a_weight = o_a_proj_->weight();
      if (o_a_weight.defined()) {
        decode_wo_a_output_ =
            torch::empty({decode_workspace_tokens_, 1, o_lora_rank_},
                         o_a_weight.options());
      }
    }
    if (o_b_proj_) {
      decode_o_b_output_ =
          torch::empty({decode_workspace_tokens_, hidden_dim_}, options);
      decode_o_b_reduce_output_ =
          torch::empty({decode_workspace_tokens_, hidden_dim_}, options);
    }
  }
  if (q_indexer_b_weight_loaded_) {
    decode_q_indexer_b_output_ = torch::empty(
        {decode_workspace_tokens_, q_indexer_b_weight_.size(0)},
        q_indexer_b_weight_.options());
    decode_q_main_output_ = torch::empty(
        {decode_workspace_tokens_, n_local_heads_ * head_dim_},
        q_indexer_b_weight_.options());
    decode_spec_indices_output_ = torch::empty(
        {decode_workspace_tokens_, index_topk_},
        q_indexer_b_weight_.options().dtype(torch::kInt32));
    decode_spec_mate_physical_indices_ = torch::empty(
        {decode_workspace_tokens_, index_topk_},
        q_indexer_b_weight_.options().dtype(torch::kInt32));
    decode_spec_mate_extra_physical_indices_ = torch::empty(
        {decode_workspace_tokens_, int64_t{128}},
        q_indexer_b_weight_.options().dtype(torch::kInt32));
    decode_indexer_head_weights_ = torch::empty(
        {decode_workspace_tokens_, index_n_heads_},
        q_indexer_b_weight_.options().dtype(torch::kFloat32));
  }
  if (q_b_proj_) {
    const auto weight = q_b_proj_->weight();
    if (weight.defined() && weight.dim() == 2 &&
        (weight.scalar_type() == torch::kBFloat16 ||
         weight.scalar_type() == torch::kFloat16)) {
      decode_q_b_output_ = torch::empty(
          {decode_workspace_tokens_, weight.size(0)}, weight.options());
    }
  }
}

}  // namespace layer
}  // namespace xllm
