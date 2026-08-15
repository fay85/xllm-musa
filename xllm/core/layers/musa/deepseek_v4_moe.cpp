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

#include "deepseek_v4_moe.h"

#include <c10/musa/MUSAGuard.h>
#include <cuda_runtime_api.h>
#include <glog/logging.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAStream.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/module.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "framework/parallel_state/parallel_state.h"
#if defined(XLLM_MUSA_DEEP_EP)
#include "layers/musa/deepseek_v4_deep_ep.h"
#endif
#include "layers/common/dp_utils.h"
#include "kernels/musa/musa_ops_api.h"
#include "kernels/musa/piecewise_capture_hooks.h"
#include "kernels/ops_api.h"
#include "platform/device.h"

namespace xllm::kernel::musa {
tvm::ffi::Tensor to_ffi_tensor(const torch::Tensor& torch_tensor);
tvm::ffi::Function get_function(const std::string& uri,
                                const std::string& func_name);
void bind_musa_tvmffi_current_stream(const torch::Device& device);
void bind_musa_tvmffi_stream(const torch::Device& device);
void wait_musa_ffi_stream_for_current(const torch::Device& device);
void record_musa_ffi_completion_event(const torch::Device& device);
void wait_current_musa_stream_for_recorded_ffi_event(
    const torch::Device& device);
void wait_current_musa_stream_for_ffi(const torch::Device& device);
bool deepseek_v4_mega_moe_pre_dispatch(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& output,
    const torch::Tensor& output_scale,
    const torch::Tensor& output_topk_ids,
    const torch::Tensor& output_topk_weights);
std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
deepseek_v4_fp8_moe_scatter_prepare(const torch::Tensor& input_fp8,
                                    const torch::Tensor& input_scale,
                                    const torch::Tensor& sorted_assignment,
                                    const torch::Tensor& expert_counts,
                                    int64_t topk,
                                    int64_t alignment_m,
                                    int64_t max_padded_assignments);
}  // namespace xllm::kernel::musa

namespace xllm {
namespace layer {
namespace {

int64_t dsv4_musa_moe_custom_ar_mccl_last_n_layers() {
  static const int64_t last_n = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_MOE_CUSTOM_AR_MCCL_LAST_N_LAYERS");
    if (env == nullptr || *env == '\0') {
      return int64_t{0};
    }
    char* end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || parsed < 0) {
      LOG(WARNING)
          << "Invalid XLLM_DSV4_MUSA_MOE_CUSTOM_AR_MCCL_LAST_N_LAYERS='"
          << env << "'; using 0";
      return int64_t{0};
    }
    return static_cast<int64_t>(parsed);
  }();
  return last_n;
}

bool has_w_style_shared_expert_weights(const StateDict& state_dict) {
  static const std::vector<std::string> kSharedExpertWeightPrefixes = {
      "w1.", "w2.", "w3."};
  for (const auto& item : state_dict) {
    const std::string& name = item.first;
    for (const std::string& prefix : kSharedExpertWeightPrefixes) {
      if (name.rfind(prefix, 0) == 0) {
        return true;
      }
    }
  }
  return false;
}

torch::Tensor contiguous_if_needed(const torch::Tensor& tensor) {
  return tensor.is_contiguous() ? tensor : tensor.contiguous();
}

// The Mate MegaMoE kernel fuses EP dispatch/combine with both FP8 expert
// GEMMs.  Use the small mt32 AOT and matching symmetric-buffer layout for
// decode, where the fixed mt512 launch otherwise carries a large low-M
// scheduling/padding cost.  The common 2.5K/EP8 prefill shape has 313 local
// rows; use a shape-specific mt320 AOT so it takes one collective epoch
// instead of ten mt32 epochs, while retaining mt512 as the large-shape
// fallback.  mt320 keeps the same block-32 native-L1 layout as the validated
// mt256 path, unlike the numerically unstable broad mt512 prefill experiment.
constexpr int64_t kMegaMoeMaxTokens = 512;
constexpr int64_t kMegaMoePrefillMaxTokens = 320;
constexpr int64_t kMegaMoeDecodeMaxTokens = 32;
constexpr int64_t kMegaMoeSingleDecodeMaxTokens = 1;
constexpr int64_t kMegaMoeBlockM = 32;
constexpr int64_t kMegaMoeBufferAlignment = 128;
constexpr int64_t kMegaMoeLogicSlotBytes = 64;
// This reserve is checked after the selected symmetric buffer has already
// been allocated (22.5 MiB for mt32 or 260.4 MiB for mt512).  Weight
// preparation aliases W13 and only materializes the block-scale permutation,
// so reserving another full GiB unnecessarily disables MegaMoE when MTP keeps
// an additional target/draft KV cache resident.
constexpr size_t kMegaMoePostBufferReserveBytes = 128ULL * 1024 * 1024;

const char* kMegaMoeStage1Uri =
    "mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt512_topk6_"
    "h4096_ih2048_mps60_fm1";
const char* kMegaMoeStage2Uri =
    "mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt512_topk6_h4096_"
    "ih2048_mps60_fm1";
const char* kMegaMoePrefillStage1Uri =
    "mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt320_topk6_"
    "h4096_ih2048_mps60_fm1";
const char* kMegaMoePrefillStage2Uri =
    "mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt320_topk6_h4096_"
    "ih2048_mps60_fm1";
const char* kMegaMoeDecodeStage1Uri =
    "mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt32_topk6_"
    "h4096_ih2048_mps60_fm1";
const char* kMegaMoeDecodeStage2Uri =
    "mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt32_topk6_h4096_"
    "ih2048_mps60_fm1";
const char* kMegaMoeSingleDecodeStage1Uri =
    "mate_jit_mega_moe_fp8_fp8_stage1_native_l1_r8_e256_mt1_topk6_"
    "h4096_ih2048_mps60_fm1";
const char* kMegaMoeSingleDecodeStage2Uri =
    "mate_jit_mega_moe_fp8_fp8_stage2_r8_e256_mt1_topk6_h4096_"
    "ih2048_mps60_fm1";

int64_t align_up(int64_t value, int64_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

struct MegaMoeBufferLayout {
  int64_t num_bytes = 0;
  int64_t num_max_pool_tokens = 0;
  int64_t num_padded_sf_pool_tokens = 0;
  int64_t input_token_offset = 0;
  int64_t input_sf_offset = 0;
  int64_t input_topk_idx_offset = 0;
  int64_t input_topk_weights_offset = 0;
  int64_t l1_token_offset = 0;
  int64_t l1_sf_offset = 0;
  int64_t l2_token_offset = 0;
  int64_t l2_sf_offset = 0;
};

int64_t append_mega_moe_buffer(int64_t* cursor,
                               int64_t rows,
                               int64_t bytes_per_row,
                               int64_t num_ranks) {
  *cursor = align_up(*cursor, kMegaMoeBufferAlignment);
  const int64_t offset = *cursor;
  *cursor +=
      align_up(rows * bytes_per_row, kMegaMoeBufferAlignment) * num_ranks;
  return offset;
}

MegaMoeBufferLayout make_mega_moe_buffer_layout(int64_t num_ranks,
                                                int64_t num_experts,
                                                int64_t max_tokens,
                                                int64_t topk,
                                                int64_t hidden,
                                                int64_t intermediate) {
  const int64_t local_experts = num_experts / num_ranks;
  const int64_t max_recv_tokens = num_ranks * max_tokens;
  const int64_t max_pool_tokens =
      align_up(max_recv_tokens * std::min(topk, local_experts) +
                   local_experts * (kMegaMoeBlockM - 1),
               kMegaMoeBlockM);
  const int64_t padded_sf_pool_tokens =
      (max_pool_tokens / kMegaMoeBlockM) *
      align_up(kMegaMoeBlockM, static_cast<int64_t>(128));
  const int64_t max_pool_blocks = max_pool_tokens / kMegaMoeBlockM;

  int64_t cursor = 0;
  cursor += 7 * kMegaMoeLogicSlotBytes;
  cursor += num_experts * kMegaMoeLogicSlotBytes * 2;
  cursor += local_experts * kMegaMoeLogicSlotBytes;
  cursor += align_up(max_pool_blocks, static_cast<int64_t>(2)) *
            kMegaMoeLogicSlotBytes;
  cursor += max_pool_blocks * kMegaMoeLogicSlotBytes;
  cursor +=
      local_experts * num_ranks * max_recv_tokens * kMegaMoeLogicSlotBytes;
  cursor += max_pool_tokens * kMegaMoeLogicSlotBytes;
  cursor = align_up(cursor, kMegaMoeBufferAlignment);

  MegaMoeBufferLayout layout;
  layout.num_max_pool_tokens = max_pool_tokens;
  layout.num_padded_sf_pool_tokens = padded_sf_pool_tokens;
  layout.input_token_offset =
      append_mega_moe_buffer(&cursor, max_tokens, hidden, 1);
  layout.input_sf_offset =
      append_mega_moe_buffer(&cursor, max_tokens, hidden / 32, 1);
  layout.input_topk_idx_offset = append_mega_moe_buffer(
      &cursor, max_tokens, topk * static_cast<int64_t>(sizeof(int64_t)), 1);
  layout.input_topk_weights_offset = append_mega_moe_buffer(
      &cursor, max_tokens, topk * static_cast<int64_t>(sizeof(float)), 1);
  layout.l1_token_offset =
      append_mega_moe_buffer(&cursor, max_pool_tokens, hidden, 1);
  layout.l1_sf_offset =
      append_mega_moe_buffer(&cursor, padded_sf_pool_tokens, hidden / 32, 1);
  append_mega_moe_buffer(
      &cursor, max_pool_tokens, static_cast<int64_t>(sizeof(float)), 1);
  layout.l2_token_offset =
      append_mega_moe_buffer(&cursor, max_pool_tokens, intermediate, 1);
  layout.l2_sf_offset = append_mega_moe_buffer(
      &cursor, padded_sf_pool_tokens, intermediate / 32, 1);
  append_mega_moe_buffer(&cursor, max_tokens, hidden * 2, topk);
  layout.num_bytes = cursor;
  return layout;
}

void check_musa_status(musaError_t status, const char* operation) {
  if (status != musaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             musaGetErrorString(status));
  }
}

torch::Tensor make_mega_moe_view(const torch::Tensor& buffer,
                                 int64_t byte_offset,
                                 const std::vector<int64_t>& sizes,
                                 torch::ScalarType dtype) {
  int64_t numel = 1;
  for (const int64_t size : sizes) {
    numel *= size;
  }
  const int64_t num_bytes = numel * c10::elementSize(dtype);
  CHECK_GE(byte_offset, 0);
  CHECK_LE(byte_offset + num_bytes, buffer.numel());
  auto* pointer = static_cast<uint8_t*>(buffer.data_ptr()) + byte_offset;
  return torch::from_blob(
      pointer, sizes, [](void*) {}, buffer.options().dtype(dtype));
}

bool is_16byte_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % 16 == 0;
}

bool dsv4_musa_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

constexpr size_t kMoePrefillProfileBoundaryCount = 4;
constexpr size_t kMegaMoeProfileBoundaryCount = 6;

struct MoePrefillProfileState {
  MoePrefillProfileState() {
    for (auto& event : events) {
      const musaError_t status =
          musaEventCreateWithFlags(&event, musaEventDefault);
      CHECK_EQ(status, musaSuccess)
          << "Failed to create DeepSeek-V4 MoE prefill profile event: "
          << musaGetErrorString(status);
    }
  }

  std::array<musaEvent_t, kMoePrefillProfileBoundaryCount> events{};
};

struct MegaMoeProfileState {
  MegaMoeProfileState() {
    for (auto& event : events) {
      const musaError_t status =
          musaEventCreateWithFlags(&event, musaEventDefault);
      CHECK_EQ(status, musaSuccess)
          << "Failed to create DeepSeek-V4 MegaMoE profile event: "
          << musaGetErrorString(status);
    }
  }

  std::array<musaEvent_t, kMegaMoeProfileBoundaryCount> events{};
  int64_t decode_samples_emitted = 0;
  int64_t decode_steps_seen = 0;
  int32_t layer_id = -1;
  int64_t rank_ready_us = 0;
  int64_t stage1_done_us = 0;
  bool active_decode_sample = false;
};

bool dsv4_musa_moe_prefill_profile_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

int64_t dsv4_musa_moe_prefill_profile_min_tokens() {
  static const int64_t min_tokens = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL_MIN_TOKENS");
    if (env == nullptr || *env == '\0') {
      env = std::getenv("XLLM_DSV4_MUSA_PROFILE_PREFILL_MIN_TOKENS");
    }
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

bool dsv4_musa_moe_decode_profile_enabled() {
  static const bool enabled = []() {
    // Keep the collective-synchronizing MegaMoE sampler independent from the
    // asynchronous decoder-layer event profiler.  Reusing PROFILE_DECODE here
    // can stop every EP rank before the first decode stage1 launch, leaving the
    // service at 100% utilization without a first token.
    const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_MOE_DECODE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

int64_t dsv4_musa_moe_decode_profile_skip_steps() {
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

bool dsv4_musa_moe_profile_layer_selected(int32_t layer_id) {
  const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS");
  if (env == nullptr || std::string(env).empty() || std::string(env) == "all" ||
      std::string(env) == "ALL") {
    return true;
  }
  const std::string value(env);
  size_t start = 0;
  while (start < value.size()) {
    const size_t end = value.find(',', start);
    const std::string item = value.substr(
        start, end == std::string::npos ? std::string::npos : end - start);
    char* parse_end = nullptr;
    const long parsed = std::strtol(item.c_str(), &parse_end, 10);
    if (parse_end != item.c_str() && *parse_end == '\0' && parsed == layer_id) {
      return true;
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return false;
}

bool dsv4_musa_moe_prefill_profile_layer_selected(int32_t layer_id) {
  const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL_LAYERS");
  if (env == nullptr || std::string(env).empty() || std::string(env) == "all" ||
      std::string(env) == "ALL") {
    return true;
  }
  const std::string value(env);
  size_t start = 0;
  while (start < value.size()) {
    const size_t end = value.find(',', start);
    const std::string item = value.substr(
        start, end == std::string::npos ? std::string::npos : end - start);
    char* parse_end = nullptr;
    const long parsed = std::strtol(item.c_str(), &parse_end, 10);
    if (parse_end != item.c_str() && *parse_end == '\0' && parsed == layer_id) {
      return true;
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return false;
}

int64_t monotonic_time_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

int64_t profile_sync_timestamp_us(bool enabled,
                                  int32_t device_id,
                                  const char* operation) {
  if (!enabled) {
    return 0;
  }
  c10::musa::MUSAGuard device_guard(device_id);
  check_musa_status(musaDeviceSynchronize(), operation);
  return monotonic_time_us();
}

void log_mega_moe_route_profile(const torch::Tensor& topk_ids,
                                const void* module,
                                int32_t device_id) {
  if (!dsv4_musa_moe_prefill_profile_enabled() || !topk_ids.defined() ||
      topk_ids.numel() == 0 ||
      topk_ids.size(0) < dsv4_musa_moe_prefill_profile_min_tokens()) {
    return;
  }

  // This CPU copy is intentionally profile-only.  It must never be placed on
  // the normal MegaMoE path because it synchronizes the current MUSA stream.
  torch::Tensor ids_cpu = topk_ids.to(torch::kLong).cpu().contiguous();
  std::array<int64_t, 8> destination_counts{};
  std::array<int64_t, 256> expert_counts{};
  int64_t invalid_count = 0;
  const int64_t* expert_ids = ids_cpu.data_ptr<int64_t>();
  for (int64_t index = 0; index < ids_cpu.numel(); ++index) {
    const int64_t expert_id = expert_ids[index];
    if (expert_id < 0 || expert_id >= 256) {
      ++invalid_count;
      continue;
    }
    ++expert_counts[expert_id];
    ++destination_counts[expert_id / 32];
  }

  int64_t hot_expert = 0;
  int64_t hot_expert_routes = expert_counts[0];
  int64_t touched_experts = 0;
  for (int64_t expert_id = 0; expert_id < 256; ++expert_id) {
    if (expert_counts[expert_id] > 0) {
      ++touched_experts;
    }
    if (expert_counts[expert_id] > hot_expert_routes) {
      hot_expert = expert_id;
      hot_expert_routes = expert_counts[expert_id];
    }
  }

  std::ostringstream destination_stream;
  for (int64_t rank = 0; rank < 8; ++rank) {
    if (rank > 0) {
      destination_stream << ',';
    }
    destination_stream << destination_counts[rank];
  }
  std::ostringstream expert_stream;
  for (int64_t expert_id = 0; expert_id < 256; ++expert_id) {
    if (expert_id > 0) {
      expert_stream << ',';
    }
    expert_stream << expert_counts[expert_id];
  }
  LOG(INFO) << "[DSV4_MEGA_MOE_ROUTE_PROFILE] module=" << module
            << " device=" << device_id << " tokens=" << topk_ids.size(0)
            << " routes=" << ids_cpu.numel()
            << " destination_counts=" << destination_stream.str()
            << " expert_counts=" << expert_stream.str()
            << " touched_experts=" << touched_experts
            << " hot_expert=" << hot_expert
            << " hot_expert_routes=" << hot_expert_routes
            << " invalid_routes=" << invalid_count;
}

MegaMoeProfileState* begin_mega_moe_profile(const void* module,
                                            int32_t device_id,
                                            int64_t tokens,
                                            int32_t layer_id) {
  const bool prefill_profile = dsv4_musa_moe_prefill_profile_enabled() &&
                               tokens >=
                                   dsv4_musa_moe_prefill_profile_min_tokens();
  // Eager decode verifies exactly one row.  Prefill-SP can
  // legitimately feed 8/16/32-token local chunks through the same mt32 AOT,
  // so a generic <=32 test would consume the one-shot decode sample during
  // prefill and mislabel it as decode.
  const bool decode_profile = dsv4_musa_moe_decode_profile_enabled() &&
                              tokens == 1 &&
                              dsv4_musa_moe_profile_layer_selected(layer_id);
  if (!prefill_profile && !decode_profile) {
    return nullptr;
  }
  thread_local auto* states =
      new std::unordered_map<const void*,
                             std::unique_ptr<MegaMoeProfileState>>();
  auto& state = (*states)[module];
  if (!state) {
    state = std::make_unique<MegaMoeProfileState>();
  }
  if (!prefill_profile && decode_profile &&
      state->decode_steps_seen++ < dsv4_musa_moe_decode_profile_skip_steps()) {
    return nullptr;
  }
  // PROFILE_MOE_DECODE is deliberately low-volume: one device-event sample
  // per MoE module is enough to separate quantize, stage1/EP, stage2 and
  // handoff without synchronizing every decode step.  The dedicated prefill
  // profile keeps its historical repeated-sample behavior.
  if (!prefill_profile && state->decode_samples_emitted >= 1) {
    return nullptr;
  }
  state->active_decode_sample = !prefill_profile && decode_profile;
  state->layer_id = layer_id;
  state->rank_ready_us = 0;
  state->stage1_done_us = 0;
  const auto stream = c10::musa::getCurrentMUSAStream(device_id);
  const musaError_t status = musaEventRecord(state->events[0], stream);
  CHECK_EQ(status, musaSuccess)
      << "Failed to start DeepSeek-V4 MegaMoE profile: "
      << musaGetErrorString(status);
  return state.get();
}

void record_mega_moe_profile_ffi_boundary(MegaMoeProfileState* state,
                                          size_t boundary,
                                          const torch::Device& device);

void prepare_mega_moe_profile_stage1(MegaMoeProfileState* state) {
  if (state == nullptr || !state->active_decode_sample) {
    return;
  }
  // This synchronization is profile-only and is limited by
  // XLLM_DSV4_MUSA_PROFILE_DECODE_LAYERS.  It turns the event immediately
  // before MegaMoE stage1 into a cross-process comparable rank-ready point.
  const musaError_t status = musaEventSynchronize(state->events[2]);
  CHECK_EQ(status, musaSuccess)
      << "Failed to synchronize MegaMoE rank-ready event: "
      << musaGetErrorString(status);
  state->rank_ready_us = monotonic_time_us();
}

void finish_mega_moe_profile_stage1(MegaMoeProfileState* state,
                                    const torch::Device& device) {
  record_mega_moe_profile_ffi_boundary(state, 3, device);
  if (state == nullptr || !state->active_decode_sample) {
    return;
  }
  const musaError_t status = musaEventSynchronize(state->events[3]);
  CHECK_EQ(status, musaSuccess)
      << "Failed to synchronize MegaMoE stage1 completion event: "
      << musaGetErrorString(status);
  state->stage1_done_us = monotonic_time_us();
}

void record_mega_moe_profile_boundary(MegaMoeProfileState* state,
                                      size_t boundary,
                                      int32_t device_id) {
  if (state == nullptr) {
    return;
  }
  CHECK_LT(boundary, kMegaMoeProfileBoundaryCount);
  const auto stream = c10::musa::getCurrentMUSAStream(device_id);
  const musaError_t status = musaEventRecord(state->events[boundary], stream);
  CHECK_EQ(status, musaSuccess)
      << "Failed to record DeepSeek-V4 MegaMoE profile boundary: "
      << musaGetErrorString(status);
}

void record_mega_moe_profile_ffi_boundary(MegaMoeProfileState* state,
                                          size_t boundary,
                                          const torch::Device& device) {
  if (state == nullptr) {
    return;
  }
  CHECK_LT(boundary, kMegaMoeProfileBoundaryCount);
  const c10::musa::MUSAStream stream =
      c10::musa::getCurrentMUSAStream(device.index());
  const musaError_t status = musaEventRecord(state->events[boundary], stream);
  CHECK_EQ(status, musaSuccess)
      << "Failed to record DeepSeek-V4 MegaMoE FFI profile boundary: "
      << musaGetErrorString(status);
}

void finish_mega_moe_profile(MegaMoeProfileState* state,
                             const void* module,
                             int32_t device_id,
                             int64_t tokens) {
  if (state == nullptr) {
    return;
  }
  record_mega_moe_profile_boundary(state, 5, device_id);
  const musaError_t sync_status = musaEventSynchronize(state->events[5]);
  CHECK_EQ(sync_status, musaSuccess)
      << "Failed to synchronize DeepSeek-V4 MegaMoE profile: "
      << musaGetErrorString(sync_status);
  const auto elapsed_ms = [state](size_t begin, size_t end) {
    const musaError_t sync_status = musaEventSynchronize(state->events[end]);
    CHECK_EQ(sync_status, musaSuccess)
        << "Failed to synchronize DeepSeek-V4 MegaMoE profile segment: "
        << musaGetErrorString(sync_status);
    float value = 0.0f;
    const musaError_t status =
        musaEventElapsedTime(&value, state->events[begin], state->events[end]);
    CHECK_EQ(status, musaSuccess)
        << "Failed to read DeepSeek-V4 MegaMoE profile event: "
        << musaGetErrorString(status);
    return value;
  };
  LOG(INFO) << "[DSV4_MEGA_MOE_PROFILE] module=" << module
            << " device=" << device_id << " tokens=" << tokens
            << " layer=" << state->layer_id
            << " quantize_ms=" << elapsed_ms(0, 1)
            << " input_copy_ms=" << elapsed_ms(1, 2)
            << " stage1_and_handoff_ms=" << elapsed_ms(2, 3)
            << " stage2_ms=" << elapsed_ms(3, 4)
            << " handoff_back_ms=" << elapsed_ms(4, 5)
            << " total_ms=" << elapsed_ms(0, 5)
            << " rank_ready_us=" << state->rank_ready_us
            << " stage1_done_us=" << state->stage1_done_us << " stage1_wall_us="
            << (state->stage1_done_us > state->rank_ready_us
                    ? state->stage1_done_us - state->rank_ready_us
                    : 0);
  if (state->active_decode_sample) {
    ++state->decode_samples_emitted;
    state->active_decode_sample = false;
  }
}

MoePrefillProfileState* begin_moe_prefill_profile(
    const void* module,
    const torch::Tensor& hidden_states,
    int32_t layer_id) {
  if (!dsv4_musa_moe_prefill_profile_enabled() || !hidden_states.defined() ||
      hidden_states.device().is_cpu() ||
      hidden_states.size(0) < dsv4_musa_moe_prefill_profile_min_tokens() ||
      !dsv4_musa_moe_prefill_profile_layer_selected(layer_id)) {
    return nullptr;
  }
  thread_local auto* states =
      new std::unordered_map<const void*,
                             std::unique_ptr<MoePrefillProfileState>>();
  auto& state = (*states)[module];
  if (!state) {
    state = std::make_unique<MoePrefillProfileState>();
  }
  const auto stream =
      c10::musa::getCurrentMUSAStream(hidden_states.device().index());
  const musaError_t status = musaEventRecord(state->events[0], stream);
  CHECK_EQ(status, musaSuccess)
      << "Failed to start DeepSeek-V4 MoE prefill profile: "
      << musaGetErrorString(status);
  return state.get();
}

void record_moe_prefill_profile_boundary(MoePrefillProfileState* state,
                                         size_t boundary,
                                         int32_t device_id) {
  if (state == nullptr) {
    return;
  }
  CHECK_LT(boundary, kMoePrefillProfileBoundaryCount);
  const auto stream = c10::musa::getCurrentMUSAStream(device_id);
  const musaError_t status = musaEventRecord(state->events[boundary], stream);
  CHECK_EQ(status, musaSuccess)
      << "Failed to record DeepSeek-V4 MoE prefill profile boundary: "
      << musaGetErrorString(status);
}

void finish_moe_prefill_profile(MoePrefillProfileState* state,
                                const void* module,
                                int32_t device_id,
                                int64_t tokens,
                                bool grouped) {
  if (state == nullptr) {
    return;
  }
  record_moe_prefill_profile_boundary(state, 3, device_id);
  const musaError_t sync_status = musaEventSynchronize(state->events[3]);
  CHECK_EQ(sync_status, musaSuccess)
      << "Failed to synchronize DeepSeek-V4 MoE prefill profile: "
      << musaGetErrorString(sync_status);
  const auto elapsed_ms = [state](size_t begin, size_t end) {
    float value = 0.0f;
    const musaError_t status =
        musaEventElapsedTime(&value, state->events[begin], state->events[end]);
    CHECK_EQ(status, musaSuccess)
        << "Failed to read DeepSeek-V4 MoE prefill profile event: "
        << musaGetErrorString(status);
    return value;
  };
  LOG(INFO) << "[DSV4_MOE_PREFILL_PROFILE] module=" << module
            << " device=" << device_id << " tokens=" << tokens
            << " grouped=" << grouped << " routed_ms=" << elapsed_ms(0, 1)
            << " allreduce_ms=" << elapsed_ms(1, 2)
            << " shared_ms=" << elapsed_ms(2, 3)
            << " total_ms=" << elapsed_ms(0, 3);
}

bool dsv4_musa_fused_route_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_ROUTE");
    return env == nullptr ||
           (std::string(env) != "0" && std::string(env) != "false" &&
            std::string(env) != "FALSE");
  }();
  return enabled;
}

bool dsv4_musa_fused_shared_expert_gate_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_SHARED_EXPERT_GATE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_disable_shared_expert_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_DISABLE_SHARED_EXPERT");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_moe_value_trace_enabled(int32_t layer_id) {
  if (layer_id != 0) {
    return false;
  }
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_TRACE_VALUES");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

void trace_dsv4_musa_moe_value(int32_t layer_id,
                               const char* stage,
                               const torch::Tensor& tensor) {
  if (!dsv4_musa_moe_value_trace_enabled(layer_id) || !tensor.defined() ||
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
  LOG(INFO) << "[DSV4_MUSA_MOE_VALUE] layer=" << layer_id
            << " stage=" << stage << " shape=" << tensor.sizes()
            << " dtype=" << tensor.scalar_type() << " finite=" << finite_count
            << "/" << total_count << " min=" << min_value
            << " max=" << max_value << " abs_max=" << abs_max
            << " mean=" << mean_value;
}

void trace_dsv4_musa_moe_expert_value(int32_t layer_id,
                                      int64_t local_expert_id,
                                      const char* stage,
                                      const torch::Tensor& tensor) {
  if (!dsv4_musa_moe_value_trace_enabled(layer_id) || !tensor.defined() ||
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
  LOG(INFO) << "[DSV4_MUSA_MOE_EXPERT_VALUE] layer=" << layer_id
            << " expert=" << local_expert_id << " stage=" << stage
            << " shape=" << tensor.sizes() << " dtype=" << tensor.scalar_type()
            << " finite=" << finite_count << "/" << total_count
            << " min=" << min_value << " max=" << max_value
            << " abs_max=" << abs_max << " mean=" << mean_value;
}

bool dsv4_musa_fused_fp4_unpack_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FUSED_FP4_UNPACK");
    return env == nullptr ||
           (std::string(env) != "0" && std::string(env) != "false" &&
            std::string(env) != "FALSE");
  }();
  return enabled;
}

bool dsv4_musa_grouped_fp4_gemm_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM");
    return env == nullptr ||
           (std::string(env) != "0" && std::string(env) != "false" &&
            std::string(env) != "FALSE");
  }();
  return enabled;
}

bool dsv4_musa_mate_fp8_moe_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_MATE_FP8_MOE");
    return env == nullptr ||
           (std::string(env) != "0" && std::string(env) != "false" &&
            std::string(env) != "FALSE");
  }();
  return enabled;
}

bool dsv4_musa_mega_moe_mt1_decode_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_MEGA_MOE_MT1_DECODE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_tp_grouped_fp8_decode_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_TP_GROUPED_FP8_DECODE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_tp_masked_fp8_decode_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_TP_MASKED_FP8_DECODE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_tp_fp8_gemv_decode_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_TP_FP8_GEMV_DECODE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fp8_moe_fused_quant_prepare_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FP8_MOE_FUSED_QUANT_PREPARE");
    return env == nullptr ||
           (std::string(env) != "0" && std::string(env) != "false" &&
            std::string(env) != "FALSE");
  }();
  return enabled;
}

bool dsv4_musa_fp8_moe_fused_swiglu_quant_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT");
    return env == nullptr ||
           (std::string(env) != "0" && std::string(env) != "false" &&
            std::string(env) != "FALSE");
  }();
  return enabled;
}

bool dsv4_musa_fp8_moe_fused_restore_combine_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_FP8_MOE_FUSED_RESTORE_COMBINE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

int64_t dsv4_musa_fp8_moe_fused_swiglu_quant_min_rows() {
  static const int64_t min_rows = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_FP8_MOE_FUSED_SWIGLU_QUANT_MIN_ROWS");
    if (env == nullptr || std::string(env).empty()) {
      return static_cast<int64_t>(1024);
    }
    char* end = nullptr;
    const auto value = std::strtoll(env, &end, 10);
    return end == env || value < 1 ? static_cast<int64_t>(1024)
                                   : static_cast<int64_t>(value);
  }();
  return min_rows;
}

double dsv4_musa_fp8_moe_capacity_factor() {
  static const double factor = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FP8_MOE_CAPACITY_FACTOR");
    if (env == nullptr || std::string(env).empty()) {
      return 8.0;
    }
    char* end = nullptr;
    const double value = std::strtod(env, &end);
    return end == env || value < 1.0 ? 8.0 : value;
  }();
  return factor;
}

int64_t dsv4_musa_fp8_moe_padded_rows_override() {
  static const int64_t rows = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_FP8_MOE_PADDED_ROWS_OVERRIDE");
    if (env == nullptr || *env == '\0') {
      return int64_t{0};
    }
    char* end = nullptr;
    const int64_t value = std::strtoll(env, &end, 10);
    if (end == env || *end != '\0' || value <= 0 || value % 128 != 0) {
      LOG(WARNING) << "Invalid XLLM_DSV4_MUSA_FP8_MOE_PADDED_ROWS_OVERRIDE='"
                   << env << "'; using the correctness-safe computed capacity";
      return int64_t{0};
    }
    return value;
  }();
  return rows;
}

bool dsv4_musa_fp8_moe_log_exact_padded_rows_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_FP8_MOE_LOG_EXACT_PADDED_ROWS");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fp8_moe_reference_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FP8_MOE_REFERENCE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_fp8_moe_selected_expert_mate_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_FP8_MOE_SELECTED_EXPERT_MATE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_dp_moe_gather_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_DP_MOE_GATHER");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool mega_moe_memory_budget_available(const torch::Device& device) {
  static std::mutex admission_mutex;
  static std::unordered_map<int32_t, bool> admitted_by_device;

  const int32_t device_index = device.index();
  std::lock_guard<std::mutex> lock(admission_mutex);
  const auto existing = admitted_by_device.find(device_index);
  if (existing != admitted_by_device.end() && existing->second) {
    return true;
  }

  c10::musa::MUSAGuard device_guard(device_index);
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  const musaError_t status = musaMemGetInfo(&free_bytes, &total_bytes);
  const bool admitted =
      status == musaSuccess && free_bytes >= kMegaMoePostBufferReserveBytes;
  // Cache successful admission only.  A transient low-memory observation
  // must not force every later request through the per-expert fallback.
  if (admitted) {
    admitted_by_device[device_index] = true;
  }
  if (status != musaSuccess) {
    LOG(WARNING) << "[DSV4_MUSA_MEGA_MOE] memory admission failed on device="
                 << device_index << ": " << musaGetErrorString(status)
                 << "; using per-expert fallback";
  } else {
    LOG(INFO) << "[DSV4_MUSA_MEGA_MOE] memory admission device=" << device_index
              << " free_gib="
              << static_cast<double>(free_bytes) / (1024.0 * 1024.0 * 1024.0)
              << " required_gib="
              << static_cast<double>(kMegaMoePostBufferReserveBytes) /
                     (1024.0 * 1024.0 * 1024.0)
              << " admitted=" << admitted;
  }
  return admitted;
}

bool dsv4_musa_moe_allreduce_sync_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC");
    if (env == nullptr || std::string(env).empty()) {
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_moe_overlap_allreduce_shared_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_MOE_OVERLAP_ALLREDUCE_SHARED");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_moe_decode_overlap_shared_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_MOE_DECODE_OVERLAP_SHARED");
    if (env == nullptr || std::string(env).empty()) {
      return false;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  return enabled;
}

bool dsv4_musa_tp_prefill_routed_shared_overlap_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_TP_PREFILL_ROUTED_SHARED_OVERLAP");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

struct TpPrefillSharedOverlapState {
  explicit TpPrefillSharedOverlapState(int32_t device_id)
      : stream(
            c10::musa::getStreamFromPool(/*isHighPriority=*/false, device_id)) {
    CHECK_EQ(musaEventCreateWithFlags(&input_ready, musaEventDisableTiming),
             musaSuccess);
    CHECK_EQ(musaEventCreateWithFlags(&shared_ready, musaEventDisableTiming),
             musaSuccess);
  }

  c10::musa::MUSAStream stream;
  musaEvent_t input_ready = nullptr;
  musaEvent_t shared_ready = nullptr;
};

TpPrefillSharedOverlapState* get_tp_prefill_shared_overlap_state(
    int32_t device_id) {
  // One worker thread owns each device.  Keep the process-lifetime events
  // alive so shutdown never destroys them after the MUSA context exits.
  thread_local auto* states =
      new std::unordered_map<
          int32_t,
          std::unique_ptr<TpPrefillSharedOverlapState>>();
  auto& state = (*states)[device_id];
  if (!state) {
    state = std::make_unique<TpPrefillSharedOverlapState>(device_id);
  }
  return state.get();
}

bool dsv4_musa_moe_tp_custom_ar_out_of_place_enabled() {
  static const bool enabled = []() {
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_MOE_TP_CUSTOM_AR_OUT_OF_PLACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

void maybe_sync_musa_tensor(const torch::Tensor& tensor, const char* stage) {
  if (!dsv4_musa_moe_allreduce_sync_enabled() || !tensor.defined() ||
      tensor.device().is_cpu()) {
    return;
  }
  c10::musa::MUSAGuard device_guard(tensor.device().index());
  const musaError_t status = musaDeviceSynchronize();
  CHECK_EQ(status, musaSuccess) << "DeepSeek-V4 MUSA MoE sync failed at "
                                << stage << ": " << musaGetErrorString(status);
}

std::string dsv4_musa_grouped_fp4_gemm_backend() {
  const char* env = std::getenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND");
  if (env == nullptr) {
    return "mate";
  }
  std::string backend(env);
  std::transform(backend.begin(), backend.end(), backend.begin(), ::tolower);
  return backend;
}

bool dsv4_musa_grouped_fp4_gemm_external_backend_enabled() {
  const std::string backend = dsv4_musa_grouped_fp4_gemm_backend();
  return backend == "flashinfer" || backend == "trtllm";
}

bool dsv4_musa_flashinfer_fp4_preformat_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_FLASHINFER_PREFORMAT");
    return env == nullptr ||
           (std::string(env) != "0" && std::string(env) != "false" &&
            std::string(env) != "FALSE");
  }();
  return enabled;
}

int64_t dsv4_musa_grouped_fp4_gemm_max_tokens() {
  static const int64_t max_tokens = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS");
    if (env == nullptr || std::string(env).empty()) {
      return static_cast<int64_t>(0);
    }
    char* end = nullptr;
    const auto value = std::strtoll(env, &end, 10);
    if (end == env) {
      return static_cast<int64_t>(0);
    }
    return static_cast<int64_t>(value);
  }();
  return max_tokens;
}

torch::Tensor swiglu(const torch::Tensor& gate_up,
                     double swiglu_limit,
                     torch::ScalarType output_dtype) {
  CHECK(gate_up.defined()) << "DeepseekV4 swiglu input is undefined.";
  CHECK_EQ(gate_up.dim(), 2) << "DeepseekV4 swiglu expects 2D gate_up input.";
  CHECK_EQ(gate_up.size(1) % 2, 0)
      << "DeepseekV4 swiglu input hidden dimension must be even.";

  auto input = gate_up.contiguous();
  auto output =
      torch::empty({input.size(0), input.size(1) / 2}, input.options());
  kernel::ActivationParams params;
  params.input = input;
  params.output = output;
  params.act_mode = kernel::kActModeSilu;
  params.is_gated = true;
  params.swiglu_limit = swiglu_limit;
  kernel::active(params);
  return params.output.to(output_dtype);
}

bool all_tensors_defined(const std::vector<torch::Tensor>& tensors) {
  return std::all_of(tensors.begin(), tensors.end(), [](const auto& tensor) {
    return tensor.defined();
  });
}

bool is_packed_fp4_weight(const torch::Tensor& tensor,
                          int64_t logical_out_features,
                          int64_t logical_in_features) {
  return tensor.defined() && tensor.dim() == 2 &&
         tensor.scalar_type() == torch::kInt8 &&
         tensor.size(0) == logical_out_features &&
         tensor.size(1) * 2 == logical_in_features;
}

bool is_fp4_scale(const torch::Tensor& tensor,
                  int64_t logical_out_features,
                  int64_t logical_in_features) {
  return tensor.defined() && tensor.dim() == 2 &&
         tensor.size(0) == logical_out_features &&
         tensor.size(1) * 32 == logical_in_features;
}

// DeepSeek-V4 W4A8 checkpoints store one scale for each 128 input features
// (weight_scale_inv: [out, in / 128]).  Keep that compact representation in
// the persistent expert buffers and expand it only for the selected expert at
// dequantization time.
bool is_w4a8_scale(const torch::Tensor& tensor,
                   int64_t logical_out_features,
                   int64_t logical_in_features) {
  return tensor.defined() && tensor.dim() == 2 &&
         (tensor.scalar_type() == torch::kFloat32 ||
          tensor.scalar_type() == torch::kBFloat16 ||
          tensor.scalar_type() == torch::kUInt8) &&
         tensor.size(0) == logical_out_features && logical_in_features % 128 == 0 &&
         tensor.size(1) == logical_in_features / 128;
}

constexpr double kDsv4W4A8ScaleStorageDenom = 896.0;

bool dsv4_musa_fp4_uint8_scale_storage_enabled() {
  const char* value = std::getenv("XLLM_DSV4_MUSA_FP4_SCALE_STORAGE_UINT8");
  if (value == nullptr || value[0] == '\0') {
    return false;
  }
  std::string normalized(value);
  std::transform(normalized.begin(),
                 normalized.end(),
                 normalized.begin(),
                 [](unsigned char ch) {
                   return static_cast<char>(std::tolower(ch));
                 });
  return normalized != "0" && normalized != "false" && normalized != "off";
}

bool dsv4_musa_fp4_expert_cpu_offload_enabled() {
  const char* value =
      std::getenv("XLLM_DSV4_MUSA_FP4_EXPERT_CPU_OFFLOAD");
  if (value == nullptr || value[0] == '\0') {
    return false;
  }
  std::string normalized(value);
  std::transform(normalized.begin(),
                 normalized.end(),
                 normalized.begin(),
                 [](unsigned char ch) {
                   return static_cast<char>(std::tolower(ch));
                 });
  return normalized != "0" && normalized != "false" && normalized != "off";
}

torch::Tensor pack_w4a8_scale_storage(const torch::Tensor& scale,
                                      torch::ScalarType storage_dtype) {
  if (storage_dtype != torch::kUInt8) {
    return scale;
  }
  auto encoded = torch::round(
      scale.to(torch::kFloat32) * kDsv4W4A8ScaleStorageDenom);
  CHECK(encoded.numel() == 0 ||
        (encoded.min().item<double>() >= 0.0 &&
         encoded.max().item<double>() <= 255.0))
      << "DeepSeek-V4 W4A8 scale cannot fit compact uint8 storage; range="
      << encoded.min().item<double>() << ".." << encoded.max().item<double>();
  return encoded.to(torch::kUInt8).contiguous();
}

torch::Tensor expand_fp4_scale_for_dequant(
    const torch::Tensor& scale,
    int64_t logical_out_features,
    int64_t logical_in_features) {
  CHECK(is_fp4_scale(scale, logical_out_features, logical_in_features) ||
        is_w4a8_scale(scale, logical_out_features, logical_in_features))
      << "DeepseekV4 FP4 expert scale must be [out, in/32] or "
         "DeepSeek-V4 W4A8 [out, in/128], got "
      << scale.sizes();
  auto scale_fp32 = scale.to(torch::kFloat32);
  if (is_w4a8_scale(scale, logical_out_features, logical_in_features)) {
    if (scale.scalar_type() == torch::kUInt8) {
      scale_fp32 = scale_fp32.div(kDsv4W4A8ScaleStorageDenom);
    }
    scale_fp32 = scale_fp32.repeat_interleave(/*repeats=*/4, /*dim=*/1);
  }
  return scale_fp32.contiguous();
}

torch::Tensor get_packed_fp4_scale(const StateDict& state_dict,
                                   const std::string& prefix,
                                   int64_t dim,
                                   int64_t rank,
                                   int64_t world_size,
                                   int64_t logical_out_features,
                                   int64_t logical_in_features) {
  auto scale = state_dict.get_sharded_tensor(
      prefix + "scale", dim, rank, world_size);
  if (!scale.defined()) {
    // Hugging Face DeepSeek-V4 W4A8 checkpoints use the canonical
    // `weight_scale_inv` suffix rather than xLLM's historical `scale` name.
    scale = state_dict.get_sharded_tensor(
        prefix + "weight_scale_inv", dim, rank, world_size);
  }
  CHECK(scale.defined())
      << "DeepseekV4 packed FP4 expert scale is missing for "
      << state_dict.prefix() << prefix;
  if (is_fp4_scale(scale, logical_out_features, logical_in_features)) {
    return scale.to(torch::kFloat32).contiguous();
  }
  CHECK(is_w4a8_scale(scale, logical_out_features, logical_in_features))
      << "DeepseekV4 packed FP4 expert scale must be [out, in/32] or "
         "DeepSeek-V4 W4A8 [out, in/128], got "
      << scale.sizes();
  return scale.to(torch::kFloat32).contiguous();
}

bool is_fp8_weight(const torch::Tensor& tensor,
                   int64_t logical_out_features,
                   int64_t logical_in_features) {
  return tensor.defined() && tensor.dim() == 2 &&
         (tensor.scalar_type() == torch::kFloat8_e4m3fn ||
          tensor.scalar_type() == torch::kFloat8_e5m2) &&
         tensor.size(0) == logical_out_features &&
         tensor.size(1) == logical_in_features;
}

bool is_fp8_block_scale(const torch::Tensor& tensor,
                        int64_t logical_out_features,
                        int64_t logical_in_features) {
  const auto ceil_div = [](int64_t value, int64_t divisor) {
    return (value + divisor - 1) / divisor;
  };
  return tensor.defined() && tensor.dim() == 2 &&
         (tensor.scalar_type() == torch::kFloat8_e8m0fnu ||
          tensor.scalar_type() == torch::kFloat32) &&
         tensor.size(0) == ceil_div(logical_out_features, 128) &&
         tensor.size(1) == ceil_div(logical_in_features, 128);
}

torch::Tensor dequantize_fp8_block_weight(const torch::Tensor& weight,
                                          const torch::Tensor& scale,
                                          torch::ScalarType output_dtype) {
  CHECK(is_fp8_weight(weight, weight.size(0), weight.size(1)))
      << "DeepseekV4 FP8 expert weight must be a 2D FP8 tensor.";
  CHECK(is_fp8_block_scale(scale, weight.size(0), weight.size(1)))
      << "DeepseekV4 FP8 expert scale must be a 128x128 block scale tensor.";
  const int64_t block_rows =
      (weight.size(0) + scale.size(0) - 1) / scale.size(0);
  const int64_t block_cols =
      (weight.size(1) + scale.size(1) - 1) / scale.size(1);
  auto expanded_scale =
      scale.to(torch::kFloat32)
          .unsqueeze(1)
          .unsqueeze(3)
          .repeat({1, block_rows, 1, block_cols})
          .reshape({scale.size(0) * block_rows, scale.size(1) * block_cols})
          .slice(/*dim=*/0, /*start=*/0, /*end=*/weight.size(0))
          .slice(/*dim=*/1, /*start=*/0, /*end=*/weight.size(1));
  return (weight.to(torch::kFloat32) * expanded_scale)
      .to(output_dtype)
      .contiguous();
}

torch::Tensor byte_view_if_one_byte_dtype(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.element_size() != 1) {
    return torch::Tensor();
  }
  return tensor.contiguous().view(torch::kUInt8).contiguous();
}

torch::Tensor unpack_fp4_weight_torch(const torch::Tensor& packed,
                                      const torch::Tensor& scale,
                                      bool signed_int4,
                                      torch::ScalarType dtype) {
  CHECK(is_packed_fp4_weight(packed, packed.size(0), packed.size(1) * 2))
      << "DeepseekV4 FP4 expert weight expects packed int8 [out, in/2].";
  CHECK(is_fp4_scale(scale, packed.size(0), packed.size(1) * 2))
      << "DeepseekV4 FP4 expert scale expects [out, in/32].";

  auto byte_values = packed.to(torch::kInt16);
  byte_values = torch::where(byte_values.lt(0), byte_values + 256, byte_values);
  auto byte_values_fp32 = byte_values.to(torch::kFloat32);
  auto high = torch::floor(byte_values_fp32 / 16);
  auto low = byte_values_fp32 - high * 16;

  torch::Tensor low_values;
  torch::Tensor high_values;
  if (signed_int4) {
    low_values = torch::where(low.ge(8), low - 16, low);
    high_values = torch::where(high.ge(8), high - 16, high);
  } else {
    torch::Tensor table = torch::tensor(
        {0.0f,
         0.5f,
         1.0f,
         1.5f,
         2.0f,
         3.0f,
         4.0f,
         6.0f,
         0.0f,
         -0.5f,
         -1.0f,
         -1.5f,
         -2.0f,
         -3.0f,
         -4.0f,
         -6.0f},
        torch::TensorOptions().dtype(torch::kFloat32).device(packed.device()));
    low_values =
        table.index_select(/*dim=*/0, low.to(torch::kLong).view({-1}))
            .view(low.sizes());
    high_values =
        table.index_select(/*dim=*/0, high.to(torch::kLong).view({-1}))
            .view(high.sizes());
  }
  auto values = torch::stack({low_values, high_values}, /*dim=*/-1)
                    .flatten(/*start_dim=*/1);
  auto expanded_scale =
      scale.to(torch::kFloat32).unsqueeze(-1).repeat({1, 1, 32}).flatten(1);
  return (values * expanded_scale).to(dtype).contiguous();
}

torch::Tensor unpack_fp4_weight(const torch::Tensor& packed,
                                const torch::Tensor& scale,
                                bool signed_int4,
                                torch::ScalarType dtype) {
  CHECK(is_packed_fp4_weight(packed, packed.size(0), packed.size(1) * 2))
      << "DeepseekV4 FP4 expert weight expects packed int8 [out, in/2].";
  auto expanded_scale = expand_fp4_scale_for_dequant(
      scale, packed.size(0), packed.size(1) * 2);
  if (!dsv4_musa_fused_fp4_unpack_enabled() || packed.device().is_cpu()) {
    return unpack_fp4_weight_torch(
        packed, expanded_scale, signed_int4, dtype);
  }

  kernel::Fp4DequantizeParams params;
  params.packed = packed;
  params.scale = expanded_scale;
  params.signed_int4 = signed_int4;
  params.output_dtype = dtype;
  return kernel::fp4_dequantize(params).contiguous();
}

}  // namespace

class DeepseekV4MegaMoeBuffer {
 public:
  DeepseekV4MegaMoeBuffer(ProcessGroup* process_group,
                          int64_t num_experts,
                          int64_t topk,
                          int64_t hidden,
                          int64_t intermediate,
                          int64_t max_tokens)
      : process_group_(process_group),
        rank_(process_group->rank()),
        world_size_(process_group->world_size()),
        device_index_(process_group->device().index()),
        max_tokens_(max_tokens),
        layout_(make_mega_moe_buffer_layout(world_size_,
                                            num_experts,
                                            max_tokens_,
                                            topk,
                                            hidden,
                                            intermediate)) {
    CHECK_EQ(world_size_, 8);
    c10::musa::MUSAGuard device_guard(device_index_);
    const auto byte_options = torch::TensorOptions()
                                  .dtype(torch::kInt8)
                                  .device(process_group_->device());
    buffer_ = torch::zeros({layout_.num_bytes}, byte_options);
    input_ = make_mega_moe_view(buffer_,
                                layout_.input_token_offset,
                                {max_tokens_, hidden},
                                torch::kFloat8_e4m3fn);
    input_scale_ = make_mega_moe_view(buffer_,
                                      layout_.input_sf_offset,
                                      {max_tokens_, hidden / 128},
                                      torch::kFloat32);
    topk_ids_ = make_mega_moe_view(buffer_,
                                   layout_.input_topk_idx_offset,
                                   {max_tokens_, topk},
                                   torch::kInt64);
    topk_weights_ = make_mega_moe_view(buffer_,
                                       layout_.input_topk_weights_offset,
                                       {max_tokens_, topk},
                                       torch::kFloat32);
    l1_acts_ = make_mega_moe_view(buffer_,
                                  layout_.l1_token_offset,
                                  {layout_.num_max_pool_tokens, hidden},
                                  torch::kFloat8_e4m3fn);
    l1_acts_scale_ =
        make_mega_moe_view(buffer_,
                           layout_.l1_sf_offset,
                           {layout_.num_padded_sf_pool_tokens, hidden / 128},
                           torch::kFloat32);
    l2_acts_ = make_mega_moe_view(buffer_,
                                  layout_.l2_token_offset,
                                  {layout_.num_max_pool_tokens, intermediate},
                                  torch::kFloat8_e4m3fn);
    l2_acts_scale_ = make_mega_moe_view(
        buffer_,
        layout_.l2_sf_offset,
        {layout_.num_padded_sf_pool_tokens, intermediate / 128},
        torch::kFloat32);

    musaIpcMemHandle_t local_handle{};
    check_musa_status(musaIpcGetMemHandle(&local_handle, buffer_.data_ptr()),
                      "musaIpcGetMemHandle");
    auto local_handle_cpu = torch::empty(
        {static_cast<int64_t>(sizeof(local_handle))},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    std::memcpy(
        local_handle_cpu.data_ptr(), &local_handle, sizeof(local_handle));
    auto local_handle_device = local_handle_cpu.to(process_group_->device());
    auto gathered_handle_device =
        process_group_->allgather_base_sync(local_handle_device);
    auto gathered_handle = gathered_handle_device.to(torch::kCPU).contiguous();
    CHECK_EQ(gathered_handle.size(0), world_size_);
    CHECK_EQ(gathered_handle.size(1), sizeof(local_handle));

    ptrs_ = torch::empty(
        {world_size_},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    auto* ptr_values = ptrs_.data_ptr<int64_t>();
    remote_ptrs_.resize(world_size_, nullptr);
    const auto* handle_bytes = gathered_handle.data_ptr<uint8_t>();
    try {
      for (int64_t peer = 0; peer < world_size_; ++peer) {
        if (peer == rank_) {
          ptr_values[peer] = reinterpret_cast<int64_t>(buffer_.data_ptr());
          continue;
        }
        musaIpcMemHandle_t peer_handle{};
        std::memcpy(&peer_handle,
                    handle_bytes + peer * sizeof(peer_handle),
                    sizeof(peer_handle));
        void* peer_pointer = nullptr;
        check_musa_status(
            musaIpcOpenMemHandle(
                &peer_pointer, peer_handle, musaIpcMemLazyEnablePeerAccess),
            "musaIpcOpenMemHandle");
        remote_ptrs_[peer] = peer_pointer;
        ptr_values[peer] = reinterpret_cast<int64_t>(peer_pointer);
      }
    } catch (...) {
      close_remote_handles();
      throw;
    }

    check_musa_status(musaDeviceSynchronize(),
                      "musaDeviceSynchronize(mega_moe_init)");
    process_group_->barrier();
    check_musa_status(musaDeviceSynchronize(),
                      "musaDeviceSynchronize(mega_moe_ready)");
    LOG(INFO) << "[DSV4_MUSA_MEGA_MOE] symmetric buffer ready rank=" << rank_
              << " bytes=" << layout_.num_bytes;
  }

  ~DeepseekV4MegaMoeBuffer() { close_remote_handles(); }

  DeepseekV4MegaMoeBuffer(const DeepseekV4MegaMoeBuffer&) = delete;
  DeepseekV4MegaMoeBuffer& operator=(const DeepseekV4MegaMoeBuffer&) = delete;

  int64_t rank() const { return rank_; }
  int64_t world_size() const { return world_size_; }
  int64_t max_tokens() const { return max_tokens_; }
  const torch::Tensor& input() const { return input_; }
  const torch::Tensor& input_scale() const { return input_scale_; }
  const torch::Tensor& topk_ids() const { return topk_ids_; }
  const torch::Tensor& topk_weights() const { return topk_weights_; }
  const torch::Tensor& l1_acts() const { return l1_acts_; }
  const torch::Tensor& l1_acts_scale() const { return l1_acts_scale_; }
  const torch::Tensor& l2_acts() const { return l2_acts_; }
  const torch::Tensor& l2_acts_scale() const { return l2_acts_scale_; }
  const torch::Tensor& ptrs() const { return ptrs_; }
  bool is_first_kernel_launch() const { return !kernel_epoch_initialized_; }

  void prepare_first_kernel_launch() {
    if (kernel_epoch_initialized_) {
      return;
    }
    // Mate's standalone benchmark and SGLang's warmup both close outstanding
    // device work and rendezvous all ranks immediately before the first IPC
    // kernel.  A constructor-time barrier is too early: a long grouped-FP8
    // prefill can leave ranks at different stream epochs before decode starts.
    check_musa_status(musaDeviceSynchronize(),
                      "musaDeviceSynchronize(mega_moe_prelaunch)");
    process_group_->barrier();
    check_musa_status(musaDeviceSynchronize(),
                      "musaDeviceSynchronize(mega_moe_prelaunch_barrier)");
  }

  void finish_first_kernel_launch() {
    if (kernel_epoch_initialized_) {
      return;
    }
    // Pay the host-visible completion cost only for the first process-wide
    // launch.  Later layers remain fully asynchronous on the current stream.
    check_musa_status(musaDeviceSynchronize(),
                      "musaDeviceSynchronize(mega_moe_first_launch)");
    process_group_->barrier();
    check_musa_status(musaDeviceSynchronize(),
                      "musaDeviceSynchronize(mega_moe_first_launch_barrier)");
    kernel_epoch_initialized_ = true;
  }

 private:
  void close_remote_handles() noexcept {
    if (remote_ptrs_.empty()) {
      return;
    }
    c10::musa::MUSAGuard device_guard(device_index_);
    for (int64_t peer = 0; peer < world_size_; ++peer) {
      void* peer_pointer = remote_ptrs_[peer];
      if (peer == rank_ || peer_pointer == nullptr) {
        continue;
      }
      const musaError_t status = musaIpcCloseMemHandle(peer_pointer);
      if (status != musaSuccess) {
        LOG(ERROR) << "[DSV4_MUSA_MEGA_MOE] failed to close IPC handle peer="
                   << peer << ": " << musaGetErrorString(status);
      }
      remote_ptrs_[peer] = nullptr;
    }
  }

  ProcessGroup* process_group_ = nullptr;
  int64_t rank_ = 0;
  int64_t world_size_ = 0;
  int32_t device_index_ = 0;
  int64_t max_tokens_ = 0;
  MegaMoeBufferLayout layout_;
  torch::Tensor buffer_;
  torch::Tensor input_;
  torch::Tensor input_scale_;
  torch::Tensor topk_ids_;
  torch::Tensor topk_weights_;
  torch::Tensor l1_acts_;
  torch::Tensor l1_acts_scale_;
  torch::Tensor l2_acts_;
  torch::Tensor l2_acts_scale_;
  torch::Tensor ptrs_;
  std::vector<void*> remote_ptrs_;
  bool kernel_epoch_initialized_ = false;
};

std::shared_ptr<DeepseekV4MegaMoeBuffer> get_mega_moe_buffer(
    ProcessGroup* process_group,
    int64_t num_experts,
    int64_t topk,
    int64_t hidden,
    int64_t intermediate,
    int64_t max_tokens) {
  static std::mutex mutex;
  static std::unordered_map<
      ProcessGroup*,
      std::unordered_map<int64_t, std::weak_ptr<DeepseekV4MegaMoeBuffer>>>
      buffers;
  std::lock_guard<std::mutex> lock(mutex);
  auto& by_max_tokens = buffers[process_group];
  if (auto existing = by_max_tokens[max_tokens].lock()) {
    return existing;
  }
  auto buffer = std::make_shared<DeepseekV4MegaMoeBuffer>(
      process_group, num_experts, topk, hidden, intermediate, max_tokens);
  by_max_tokens[max_tokens] = buffer;
  return buffer;
}

DeepseekV4MoEImpl::DeepseekV4MoEImpl(const ModelArgs& model_args,
                                     const QuantArgs& quant_args,
                                     const ParallelArgs& parallel_args,
                                     const torch::TensorOptions& options,
                                     int32_t layer_id)
    : num_total_experts_(model_args.n_routed_experts()),
      topk_(model_args.n_activated_experts() > 0
                ? model_args.n_activated_experts()
                : model_args.num_experts_per_tok()),
      hidden_size_(model_args.hidden_size()),
      intermediate_size_(model_args.moe_intermediate_size() > 0
                             ? model_args.moe_intermediate_size()
                             : model_args.intermediate_size()),
      n_shared_experts_(model_args.n_shared_experts()),
      n_layers_(model_args.n_layers()),
      layer_id_(layer_id),
      decode_workspace_tokens_(
          // The target MTP model is constructed with a zero speculative-token
          // ModelArgs value, but k=1 verification still captures a q2 bucket.
          // Reserve both rows so its MoE path remains allocation-free.
          std::max<int64_t>(2, model_args.num_speculative_tokens() + 1)),
      swiglu_limit_(static_cast<double>(model_args.swiglu_limit())),
      hidden_act_(model_args.hidden_act()),
      parallel_args_(parallel_args),
      options_(options),
      tp_pg_(parallel_args.moe_tp_group_ != nullptr
                 ? parallel_args.moe_tp_group_
                 : parallel_args.tp_group_),
      ep_pg_(parallel_args.moe_ep_group_) {
  CHECK(tp_pg_ != nullptr) << "DeepseekV4MoE requires a valid TP group.";
  CHECK_GT(num_total_experts_, 0)
      << "DeepseekV4MoE requires n_routed_experts > 0.";
  CHECK_GT(topk_, 0) << "DeepseekV4MoE requires topk > 0.";
  CHECK_GT(hidden_size_, 0) << "DeepseekV4MoE requires hidden_size > 0.";
  CHECK_GT(intermediate_size_, 0)
      << "DeepseekV4MoE requires moe_intermediate_size/intermediate_size > 0.";

  const int64_t ep_size = std::max<int64_t>(parallel_args.ep_size(), 1);
  const int64_t ep_rank = ep_size > 1 && parallel_args.moe_ep_group_ != nullptr
                              ? parallel_args.moe_ep_group_->rank()
                              : 0;
  CHECK_EQ(num_total_experts_ % ep_size, 0)
      << "DeepseekV4MoE expects n_routed_experts divisible by ep_size.";
  num_experts_per_rank_ = num_total_experts_ / ep_size;
  start_expert_id_ = ep_rank * num_experts_per_rank_;

  const int64_t world_size = std::max<int64_t>(tp_pg_->world_size(), 1);
  CHECK_EQ(intermediate_size_ % world_size, 0)
      << "DeepseekV4MoE intermediate size must be divisible by TP world size.";
  local_intermediate_size_ = intermediate_size_ / world_size;
  if (world_size > 1 && dsv4_musa_moe_tp_custom_ar_out_of_place_enabled()) {
    tp_custom_allreduce_output_workspace_ =
        torch::empty({decode_workspace_tokens_, hidden_size_}, options_);
  }
  if (quant_args.quant_method() != "" || !quant_args.quant_descs().empty()) {
    VLOG(1) << "DeepseekV4MoE MUSA keeps FP4 or FP8 expert checkpoint "
               "weights packed when their format is detected. FP8 experts "
               "currently dequantize only the selected experts in the "
               "correctness-first fallback path.";
  }

  if (n_shared_experts_ > 0) {
    shared_experts_ =
        register_module("shared_experts",
                        DenseMLP(hidden_size_,
                                 intermediate_size_ * n_shared_experts_,
                                 /*is_gated=*/true,
                                 /*has_bias=*/false,
                                 hidden_act_,
                                 /*enable_result_reduction=*/false,
                                 quant_args,
                                 tp_pg_,
                                 options,
                                 /*module_prefix=*/"",
                                 swiglu_limit_,
                                 decode_workspace_tokens_));
    shared_expert_gate_ = register_module(
        "shared_expert_gate",
        torch::nn::Linear(
            torch::nn::LinearOptions(hidden_size_, 1).bias(false)));
    shared_expert_gate_->weight.set_data(
        shared_expert_gate_->weight.to(options));
  }

  CHECK_EQ(hidden_size_ % 32, 0)
      << "DeepseekV4 FP4 expert path requires hidden_size divisible by 32.";
  CHECK_EQ(local_intermediate_size_ % 32, 0)
      << "DeepseekV4 FP4 expert path requires local intermediate size "
         "divisible by 32.";
}

void DeepseekV4MoEImpl::ensure_dense_expert_storage() {
  if (!w13_.defined()) {
    w13_ = register_parameter(
        "w13",
        torch::empty(
            {num_experts_per_rank_, local_intermediate_size_ * 2, hidden_size_},
            options_),
        /*requires_grad=*/false);
  }
  if (!w2_.defined()) {
    w2_ = register_parameter(
        "w2",
        torch::empty(
            {num_experts_per_rank_, hidden_size_, local_intermediate_size_},
            options_),
        /*requires_grad=*/false);
  }
}

void DeepseekV4MoEImpl::ensure_fp8_expert_storage() {
  const auto weight_options = options_.dtype(torch::kFloat8_e4m3fn);
  const auto scale_options = options_.dtype(torch::kFloat32);
  if (!w13_fp8_.defined()) {
    w13_fp8_ = register_parameter(
        "w13_fp8",
        torch::empty(
            {num_experts_per_rank_, local_intermediate_size_ * 2, hidden_size_},
            weight_options),
        /*requires_grad=*/false);
  }
  if (!w13_fp8_scale_.defined()) {
    w13_fp8_scale_ = register_parameter(
        "w13_fp8_scale",
        torch::empty({num_experts_per_rank_,
                      (local_intermediate_size_ * 2 + 127) / 128,
                      (hidden_size_ + 127) / 128},
                     scale_options),
        /*requires_grad=*/false);
  }
  if (!w2_fp8_.defined()) {
    w2_fp8_ = register_parameter(
        "w2_fp8",
        torch::empty(
            {num_experts_per_rank_, hidden_size_, local_intermediate_size_},
            weight_options),
        /*requires_grad=*/false);
  }
  if (!w2_fp8_scale_.defined()) {
    w2_fp8_scale_ = register_parameter(
        "w2_fp8_scale",
        torch::empty({num_experts_per_rank_,
                      (hidden_size_ + 127) / 128,
                      (local_intermediate_size_ + 127) / 128},
                     scale_options),
        /*requires_grad=*/false);
  }
}

void DeepseekV4MoEImpl::ensure_packed_fp4_expert_storage() {
  const bool cpu_offload = dsv4_musa_fp4_expert_cpu_offload_enabled();
  const auto packed_options =
      cpu_offload
          ? torch::TensorOptions().dtype(torch::kInt8).device(torch::kCPU)
          : options_.dtype(torch::kInt8);
  CHECK(packed_fp4_scale_group_size_ == 32 ||
        packed_fp4_scale_group_size_ == 128)
      << "DeepseekV4 packed FP4 scale group size is unresolved.";
  // Native DeepSeek-V4 W4A8 checkpoints carry Group128 scales.  They are
  // expanded to FP32 only for the selected-expert dequantization fallback.
  // Group128 may optionally be kept in one-byte model-specific uint8 storage
  // (q=round(scale*896)); the selected-expert fallback decodes q/896 before
  // expanding to Group32. Preserve BF16 as the default and FP32 for the legacy
  // Group32 path, whose grouped kernel requires that dtype.
  const auto scale_dtype =
      packed_fp4_scale_group_size_ == 128
          ? (dsv4_musa_fp4_uint8_scale_storage_enabled()
                 ? torch::kUInt8
                 : torch::kBFloat16)
          : torch::kFloat32;
  const auto scale_options =
      cpu_offload ? torch::TensorOptions().dtype(scale_dtype).device(torch::kCPU)
                  : options_.dtype(scale_dtype);
  const int64_t scale_group_size = packed_fp4_scale_group_size_;
  if (!w13_packed_.defined()) {
    w13_packed_ = register_parameter("w13_packed",
                                     torch::empty({num_experts_per_rank_,
                                                   local_intermediate_size_ * 2,
                                                   hidden_size_ / 2},
                                                  packed_options),
                                     /*requires_grad=*/false);
  }
  if (!w13_scale_.defined()) {
    w13_scale_ = register_parameter("w13_scale",
                                    torch::empty({num_experts_per_rank_,
                                                  local_intermediate_size_ * 2,
                                                  hidden_size_ / scale_group_size},
                                                 scale_options),
                                    /*requires_grad=*/false);
  }
  if (!w2_packed_.defined()) {
    w2_packed_ = register_parameter(
        "w2_packed",
        torch::empty(
            {num_experts_per_rank_, hidden_size_, local_intermediate_size_ / 2},
            packed_options),
        /*requires_grad=*/false);
  }
  if (!w2_scale_.defined()) {
    w2_scale_ = register_parameter("w2_scale",
                                   torch::empty({num_experts_per_rank_,
                                                 hidden_size_,
                                                 local_intermediate_size_ /
                                                     scale_group_size},
                                                scale_options),
                                   /*requires_grad=*/false);
  }
}

void DeepseekV4MoEImpl::maybe_preformat_flashinfer_fp4_experts() {
  if (flashinfer_fp4_preformatted_ || !dsv4_musa_grouped_fp4_gemm_enabled() ||
      !dsv4_musa_grouped_fp4_gemm_external_backend_enabled() ||
      !dsv4_musa_flashinfer_fp4_preformat_enabled() || !fp4_experts_loaded() ||
      !w13_scale_fp8_.defined() || !w2_scale_fp8_.defined()) {
    return;
  }
  if (w13_packed_.device().is_cpu()) {
    return;
  }

  kernel::MoeFp4PreformatParams params;
  params.w13_packed = w13_packed_;
  params.w13_scale_fp8 = w13_scale_fp8_;
  params.w2_packed = w2_packed_;
  params.w2_scale_fp8 = w2_scale_fp8_;
  params.epilogue_tile_m = 128;
  auto preformatted = kernel::moe_fp4_preformat(params);
  w13_flashinfer_packed_ = std::get<0>(preformatted);
  w13_flashinfer_scale_fp8_ = std::get<1>(preformatted);
  w2_flashinfer_packed_ = std::get<2>(preformatted);
  w2_flashinfer_scale_fp8_ = std::get<3>(preformatted);
  flashinfer_fp4_preformatted_ = true;
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_fp4_flashinfer_preformat_ready";
  }
}

bool DeepseekV4MoEImpl::try_load_packed_fp4_experts(
    const StateDict& state_dict,
    const std::vector<std::string>& w13_prefixes,
    const std::string& w2_prefix,
    int64_t rank,
    int64_t world_size) {
  CHECK_EQ(w13_prefixes.size(), 2)
      << "DeepseekV4 packed FP4 fused load expects two prefixes.";

  if (w1_packed_list_.size() < static_cast<size_t>(num_experts_per_rank_)) {
    w1_packed_list_.resize(num_experts_per_rank_);
    w3_packed_list_.resize(num_experts_per_rank_);
    w1_scale_list_.resize(num_experts_per_rank_);
    w3_scale_list_.resize(num_experts_per_rank_);
    w1_scale_fp8_list_.resize(num_experts_per_rank_);
    w3_scale_fp8_list_.resize(num_experts_per_rank_);
    w2_packed_list_.resize(num_experts_per_rank_);
    w2_scale_list_.resize(num_experts_per_rank_);
    w2_scale_fp8_list_.resize(num_experts_per_rank_);
  }

  bool saw_packed_tensor = false;
  const auto record_scale_group_size = [&](const torch::Tensor& scale,
                                           int64_t logical_in_features) {
    CHECK(scale.defined() && scale.dim() == 2)
        << "DeepseekV4 packed FP4 scale must be a 2D tensor.";
    int64_t group_size = 0;
    if (scale.size(1) * 32 == logical_in_features) {
      group_size = 32;
    } else if (scale.size(1) * 128 == logical_in_features) {
      group_size = 128;
    }
    CHECK(group_size == 32 || group_size == 128)
        << "DeepseekV4 packed FP4 scale has unsupported shape "
        << scale.sizes() << " for logical input " << logical_in_features;
    if (packed_fp4_scale_group_size_ == 0) {
      packed_fp4_scale_group_size_ = group_size;
    } else {
      CHECK_EQ(packed_fp4_scale_group_size_, group_size)
          << "DeepseekV4 packed FP4 experts use mixed scale group sizes.";
    }
  };
  for (int64_t idx = 0; idx < num_experts_per_rank_; ++idx) {
    const std::string expert_prefix =
        std::to_string(start_expert_id_ + idx) + ".";
    if (!w1_packed_list_[idx].defined()) {
      auto w1 = state_dict.get_sharded_tensor(
          expert_prefix + w13_prefixes[0] + "weight", 0, rank, world_size);
      if (w1.defined()) {
        if (!is_packed_fp4_weight(w1, local_intermediate_size_, hidden_size_)) {
          return false;
        }
        auto scale = get_packed_fp4_scale(
            state_dict,
            expert_prefix + w13_prefixes[0],
            /*dim=*/0,
            rank,
            world_size,
            local_intermediate_size_,
            hidden_size_);
        record_scale_group_size(scale, hidden_size_);
        w1_packed_list_[idx] = w1.contiguous();
        w1_scale_list_[idx] = scale;
        w1_scale_fp8_list_[idx] = byte_view_if_one_byte_dtype(scale);
        packed_fp4_experts_detected_ = true;
        saw_packed_tensor = true;
      }
    }
    if (!w3_packed_list_[idx].defined()) {
      auto w3 = state_dict.get_sharded_tensor(
          expert_prefix + w13_prefixes[1] + "weight", 0, rank, world_size);
      if (w3.defined()) {
        if (!is_packed_fp4_weight(w3, local_intermediate_size_, hidden_size_)) {
          return false;
        }
        auto scale = get_packed_fp4_scale(
            state_dict,
            expert_prefix + w13_prefixes[1],
            /*dim=*/0,
            rank,
            world_size,
            local_intermediate_size_,
            hidden_size_);
        record_scale_group_size(scale, hidden_size_);
        w3_packed_list_[idx] = w3.contiguous();
        w3_scale_list_[idx] = scale;
        w3_scale_fp8_list_[idx] = byte_view_if_one_byte_dtype(scale);
        packed_fp4_experts_detected_ = true;
        saw_packed_tensor = true;
      }
    }
    if (!w2_packed_list_[idx].defined()) {
      auto w2 = state_dict.get_sharded_tensor(
          expert_prefix + w2_prefix + "weight", 1, rank, world_size);
      if (w2.defined()) {
        if (!is_packed_fp4_weight(w2, hidden_size_, local_intermediate_size_)) {
          return false;
        }
        auto scale = get_packed_fp4_scale(state_dict,
                                          expert_prefix + w2_prefix,
                                          /*dim=*/1,
                                          rank,
                                          world_size,
                                          hidden_size_,
                                          local_intermediate_size_);
        record_scale_group_size(scale, local_intermediate_size_);
        w2_packed_list_[idx] = w2.contiguous();
        w2_scale_list_[idx] = scale;
        w2_scale_fp8_list_[idx] = byte_view_if_one_byte_dtype(scale);
        packed_fp4_experts_detected_ = true;
        saw_packed_tensor = true;
      }
    }
  }

  if (!w13_packed_is_loaded_ && all_tensors_defined(w1_packed_list_) &&
      all_tensors_defined(w3_packed_list_) &&
      all_tensors_defined(w1_scale_list_) &&
      all_tensors_defined(w3_scale_list_)) {
    if (packed_fp4_scale_group_size_ == 128 &&
        options_.device().type() == torch::kMUSA) {
      // Loading each expert layer leaves allocator blocks cached after the
      // preceding dense/attention weights.  Release only unused blocks before
      // the next persistent W4A8 allocation; this avoids a false OOM when a
      // 504 MiB W13 buffer is requested with hundreds of MiB cached.
      Device::empty_cache(options_.device().index());
    }
    ensure_packed_fp4_expert_storage();
    std::vector<torch::Tensor> packed_vec;
    std::vector<torch::Tensor> scale_vec;
    packed_vec.reserve(num_experts_per_rank_);
    scale_vec.reserve(num_experts_per_rank_);
    for (int64_t idx = 0; idx < num_experts_per_rank_; ++idx) {
      packed_vec.push_back(
          torch::cat({w1_packed_list_[idx], w3_packed_list_[idx]}, 0));
      scale_vec.push_back(
          torch::cat({w1_scale_list_[idx], w3_scale_list_[idx]}, 0));
    }
    // Keep the stacked source tensor on CPU.  Calling to(device) here creates
    // a full per-layer MUSA staging allocation (about 504 MiB for W4A8 w13)
    // in addition to the registered destination and can exhaust an 80 GiB
    // device during the last layer.  Tensor::copy_ performs the CPU-to-MUSA
    // transfer without materializing that second full GPU copy.
    w13_packed_.copy_(torch::stack(packed_vec));
    auto stacked_w13_scale = pack_w4a8_scale_storage(
        torch::stack(scale_vec), w13_scale_.scalar_type());
    if (stacked_w13_scale.scalar_type() != w13_scale_.scalar_type()) {
      // Keep this conversion on the CPU; moving a full layer-sized tensor to
      // MUSA before copy_ would recreate the transient allocation this path
      // is designed to avoid.
      stacked_w13_scale = stacked_w13_scale.to(w13_scale_.scalar_type());
    }
    w13_scale_.copy_(stacked_w13_scale);
    if (all_tensors_defined(w1_scale_fp8_list_) &&
        all_tensors_defined(w3_scale_fp8_list_)) {
      std::vector<torch::Tensor> scale_fp8_vec;
      scale_fp8_vec.reserve(num_experts_per_rank_);
      for (int64_t idx = 0; idx < num_experts_per_rank_; ++idx) {
        scale_fp8_vec.push_back(
            torch::cat({w1_scale_fp8_list_[idx], w3_scale_fp8_list_[idx]}, 0));
      }
      w13_scale_fp8_ =
          torch::stack(scale_fp8_vec).to(w13_packed_.device()).contiguous();
    }
    w13_packed_is_loaded_ = true;
    w1_packed_list_.clear();
    w3_packed_list_.clear();
    w1_scale_list_.clear();
    w3_scale_list_.clear();
    w1_scale_fp8_list_.clear();
    w3_scale_fp8_list_.clear();
  }

  if (!w2_packed_is_loaded_ && all_tensors_defined(w2_packed_list_) &&
      all_tensors_defined(w2_scale_list_)) {
    if (packed_fp4_scale_group_size_ == 128 &&
        options_.device().type() == torch::kMUSA) {
      Device::empty_cache(options_.device().index());
    }
    ensure_packed_fp4_expert_storage();
    // See the w13 copy above: avoid a full per-layer GPU staging tensor.
    w2_packed_.copy_(torch::stack(w2_packed_list_));
    auto stacked_w2_scale = pack_w4a8_scale_storage(
        torch::stack(w2_scale_list_), w2_scale_.scalar_type());
    if (stacked_w2_scale.scalar_type() != w2_scale_.scalar_type()) {
      // See the w13 path above; perform dtype conversion before the device
      // copy so no additional full-layer MUSA buffer is allocated.
      stacked_w2_scale = stacked_w2_scale.to(w2_scale_.scalar_type());
    }
    w2_scale_.copy_(stacked_w2_scale);
    if (all_tensors_defined(w2_scale_fp8_list_)) {
      w2_scale_fp8_ =
          torch::stack(w2_scale_fp8_list_).to(w2_packed_.device()).contiguous();
    }
    w2_packed_is_loaded_ = true;
    w2_packed_list_.clear();
    w2_scale_list_.clear();
    w2_scale_fp8_list_.clear();
  }

  return saw_packed_tensor || fp4_experts_loaded();
}

bool DeepseekV4MoEImpl::try_load_fp8_experts(
    const StateDict& state_dict,
    const std::vector<std::string>& w13_prefixes,
    const std::string& w2_prefix,
    int64_t rank,
    int64_t world_size) {
  CHECK_EQ(w13_prefixes.size(), 2)
      << "DeepseekV4 FP8 fused load expects two prefixes.";

  if (w1_fp8_list_.size() < static_cast<size_t>(num_experts_per_rank_)) {
    w1_fp8_list_.resize(num_experts_per_rank_);
    w3_fp8_list_.resize(num_experts_per_rank_);
    w1_fp8_scale_list_.resize(num_experts_per_rank_);
    w3_fp8_scale_list_.resize(num_experts_per_rank_);
    w2_fp8_list_.resize(num_experts_per_rank_);
    w2_fp8_scale_list_.resize(num_experts_per_rank_);
  }

  bool saw_fp8_tensor = false;
  for (int64_t idx = 0; idx < num_experts_per_rank_; ++idx) {
    const std::string expert_prefix =
        std::to_string(start_expert_id_ + idx) + ".";
    if (!w1_fp8_list_[idx].defined()) {
      auto w1 = state_dict.get_sharded_tensor(
          expert_prefix + w13_prefixes[0] + "weight", 0, rank, world_size);
      if (w1.defined()) {
        if (!is_fp8_weight(w1, local_intermediate_size_, hidden_size_)) {
          return false;
        }
        auto scale = state_dict.get_sharded_tensor(
            expert_prefix + w13_prefixes[0] + "scale", 0, rank, world_size);
        CHECK(is_fp8_block_scale(scale, local_intermediate_size_, hidden_size_))
            << "DeepseekV4 FP8 w1 scale size mismatch for "
            << state_dict.prefix() << expert_prefix << w13_prefixes[0];
        w1_fp8_list_[idx] = w1.contiguous();
        // TorchMUSA 2.7 cannot create an E8M0 mudnn tensor during the later
        // batched copy. Decode the checkpoint scale on CPU and keep the
        // runtime scale in the FP32 format consumed by Mate.
        w1_fp8_scale_list_[idx] = scale.to(torch::kFloat32).contiguous();
        fp8_experts_detected_ = true;
        saw_fp8_tensor = true;
      }
    }
    if (!w3_fp8_list_[idx].defined()) {
      auto w3 = state_dict.get_sharded_tensor(
          expert_prefix + w13_prefixes[1] + "weight", 0, rank, world_size);
      if (w3.defined()) {
        if (!is_fp8_weight(w3, local_intermediate_size_, hidden_size_)) {
          return false;
        }
        auto scale = state_dict.get_sharded_tensor(
            expert_prefix + w13_prefixes[1] + "scale", 0, rank, world_size);
        CHECK(is_fp8_block_scale(scale, local_intermediate_size_, hidden_size_))
            << "DeepseekV4 FP8 w3 scale size mismatch for "
            << state_dict.prefix() << expert_prefix << w13_prefixes[1];
        w3_fp8_list_[idx] = w3.contiguous();
        w3_fp8_scale_list_[idx] = scale.to(torch::kFloat32).contiguous();
        fp8_experts_detected_ = true;
        saw_fp8_tensor = true;
      }
    }
    if (!w2_fp8_list_[idx].defined()) {
      auto w2 = state_dict.get_sharded_tensor(
          expert_prefix + w2_prefix + "weight", 1, rank, world_size);
      if (w2.defined()) {
        if (!is_fp8_weight(w2, hidden_size_, local_intermediate_size_)) {
          return false;
        }
        auto scale = state_dict.get_sharded_tensor(
            expert_prefix + w2_prefix + "scale", 1, rank, world_size);
        CHECK(is_fp8_block_scale(scale, hidden_size_, local_intermediate_size_))
            << "DeepseekV4 FP8 w2 scale size mismatch for "
            << state_dict.prefix() << expert_prefix << w2_prefix;
        w2_fp8_list_[idx] = w2.contiguous();
        w2_fp8_scale_list_[idx] = scale.to(torch::kFloat32).contiguous();
        fp8_experts_detected_ = true;
        saw_fp8_tensor = true;
      }
    }
  }

  if (!w13_fp8_is_loaded_ && all_tensors_defined(w1_fp8_list_) &&
      all_tensors_defined(w3_fp8_list_) &&
      all_tensors_defined(w1_fp8_scale_list_) &&
      all_tensors_defined(w3_fp8_scale_list_)) {
    ensure_fp8_expert_storage();
    std::vector<torch::Tensor> weight_vec;
    std::vector<torch::Tensor> scale_vec;
    weight_vec.reserve(num_experts_per_rank_);
    scale_vec.reserve(num_experts_per_rank_);
    for (int64_t idx = 0; idx < num_experts_per_rank_; ++idx) {
      weight_vec.push_back(
          torch::cat({w1_fp8_list_[idx], w3_fp8_list_[idx]}, 0));
      scale_vec.push_back(
          torch::cat({w1_fp8_scale_list_[idx], w3_fp8_scale_list_[idx]}, 0));
    }
    w13_fp8_.copy_(torch::stack(weight_vec).to(w13_fp8_.device()));
    w13_fp8_scale_.copy_(torch::stack(scale_vec).to(w13_fp8_scale_.device()));
    w13_fp8_is_loaded_ = true;
    w1_fp8_list_.clear();
    w3_fp8_list_.clear();
    w1_fp8_scale_list_.clear();
    w3_fp8_scale_list_.clear();
  }

  if (!w2_fp8_is_loaded_ && all_tensors_defined(w2_fp8_list_) &&
      all_tensors_defined(w2_fp8_scale_list_)) {
    ensure_fp8_expert_storage();
    w2_fp8_.copy_(torch::stack(w2_fp8_list_).to(w2_fp8_.device()));
    w2_fp8_scale_.copy_(
        torch::stack(w2_fp8_scale_list_).to(w2_fp8_scale_.device()));
    w2_fp8_is_loaded_ = true;
    w2_fp8_list_.clear();
    w2_fp8_scale_list_.clear();
  }

  return saw_fp8_tensor || fp8_experts_loaded();
}

torch::Tensor DeepseekV4MoEImpl::apply_expert(const torch::Tensor& input,
                                              int64_t local_expert_id) const {
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_apply_expert_begin local_expert="
              << local_expert_id << " tokens=" << input.size(0)
              << " fp4=" << fp4_experts_loaded()
              << " fp8=" << fp8_experts_loaded();
  }
  torch::Tensor w13;
  torch::Tensor w2;
  torch::Tensor gate_up;
  trace_dsv4_musa_moe_expert_value(
      layer_id_, local_expert_id, "input", input);
  if (fp4_experts_loaded()) {
    auto w13_packed = w13_packed_.select(/*dim=*/0, local_expert_id);
    auto w13_scale = w13_scale_.select(/*dim=*/0, local_expert_id);
    if (w13_packed.device().is_cpu()) {
      CHECK(dsv4_musa_fp4_expert_cpu_offload_enabled())
          << "DeepSeek-V4 packed FP4 weights unexpectedly reside on CPU; "
             "enable XLLM_DSV4_MUSA_FP4_EXPERT_CPU_OFFLOAD for the eager "
             "host-offload path.";
      // Keep only the selected expert on the accelerator.  A full W13/W2
      // tensor is roughly 45 GiB per rank for this model, while one selected
      // expert is about 32 MiB packed.  This path is intentionally eager and
      // is not compatible with graph capture; callers disable graph capture
      // for the bring-up configuration.
      w13_packed = w13_packed.to(input.device());
      w13_scale = w13_scale.to(input.device());
    }
    const bool signed_int4 = packed_fp4_scale_group_size_ == 128;
    w13 = unpack_fp4_weight(
        w13_packed, w13_scale, signed_int4, input.scalar_type());
    auto w2_packed = w2_packed_.select(/*dim=*/0, local_expert_id);
    auto w2_scale = w2_scale_.select(/*dim=*/0, local_expert_id);
    if (w2_packed.device().is_cpu()) {
      CHECK(dsv4_musa_fp4_expert_cpu_offload_enabled())
          << "DeepSeek-V4 packed FP4 weights unexpectedly reside on CPU; "
             "enable XLLM_DSV4_MUSA_FP4_EXPERT_CPU_OFFLOAD for the eager "
             "host-offload path.";
      w2_packed = w2_packed.to(input.device());
      w2_scale = w2_scale.to(input.device());
    }
    w2 = unpack_fp4_weight(
        w2_packed, w2_scale, signed_int4, input.scalar_type());
  } else if (fp8_experts_loaded()) {
    const auto w13_fp8 = w13_fp8_.select(/*dim=*/0, local_expert_id);
    const auto w13_scale = w13_fp8_scale_.select(/*dim=*/0, local_expert_id);
    const auto w2_fp8 = w2_fp8_.select(/*dim=*/0, local_expert_id);
    const auto w2_scale = w2_fp8_scale_.select(/*dim=*/0, local_expert_id);

    // The checkpoint is already FP8/E8M0. On MP31, use Mate's dynamic
    // activation quantization plus groupwise GEMM when explicitly enabled;
    // retain the selected-expert dequant path as the correctness fallback.
    if (dsv4_musa_mate_fp8_moe_enabled()) {
      kernel::Fp8BlockwiseLinearParams w13_params;
      w13_params.input = input;
      w13_params.weight = w13_fp8;
      w13_params.weight_scale = w13_scale;
      w13_params.output_dtype = input.scalar_type();
      gate_up = kernel::fp8_blockwise_linear(w13_params);
      if (dsv4_musa_fp8_moe_selected_expert_mate_enabled()) {
        CHECK(gate_up.defined())
            << "Selected-expert Mate FP8 W13 kernel is unavailable.";
      }
      if (gate_up.defined()) {
        auto activated = swiglu(gate_up, swiglu_limit_, input.scalar_type());
        kernel::Fp8BlockwiseLinearParams w2_params;
        w2_params.input = activated;
        w2_params.weight = w2_fp8;
        w2_params.weight_scale = w2_scale;
        w2_params.output_dtype = input.scalar_type();
        auto output = kernel::fp8_blockwise_linear(w2_params);
        if (dsv4_musa_fp8_moe_selected_expert_mate_enabled()) {
          CHECK(output.defined())
              << "Selected-expert Mate FP8 W2 kernel is unavailable.";
        }
        if (output.defined()) {
          if (dsv4_musa_fp8_moe_selected_expert_mate_enabled()) {
            LOG_FIRST_N(INFO, 1)
                << "[DSV4_MUSA_FP8_MOE_SELECTED_EXPERT] Mate blockwise "
                   "kernel active";
          }
          if (dsv4_musa_trace_enabled()) {
            LOG(INFO) << "[DSV4_MUSA_TRACE] moe_mate_fp8_expert_end "
                      << "local_expert=" << local_expert_id;
          }
          return output;
        }
        // W13 succeeded but W2 did not. Reuse the W13 result and only
        // dequantize W2 instead of rerunning the first projection.
        w2 = dequantize_fp8_block_weight(w2_fp8, w2_scale, input.scalar_type());
        return torch::matmul(activated, w2.transpose(0, 1));
      }
    }

    w13 = dequantize_fp8_block_weight(w13_fp8, w13_scale, input.scalar_type());
    w2 = dequantize_fp8_block_weight(w2_fp8, w2_scale, input.scalar_type());
  } else {
    w13 = w13_.select(/*dim=*/0, local_expert_id);
    w2 = w2_.select(/*dim=*/0, local_expert_id);
  }
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_apply_expert_weights_ready "
              << "local_expert=" << local_expert_id;
  }
  gate_up = torch::matmul(input, w13.transpose(0, 1)).to(torch::kFloat32);
  trace_dsv4_musa_moe_expert_value(
      layer_id_, local_expert_id, "gate_up", gate_up);
  auto activated = swiglu(gate_up, swiglu_limit_, input.scalar_type());
  trace_dsv4_musa_moe_expert_value(
      layer_id_, local_expert_id, "activated", activated);
  auto output = torch::matmul(activated, w2.transpose(0, 1));
  trace_dsv4_musa_moe_expert_value(
      layer_id_, local_expert_id, "output", output);
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_apply_expert_end local_expert="
              << local_expert_id << " output=" << output.sizes();
  }
  return output;
}

torch::Tensor DeepseekV4MoEImpl::apply_fp8_expert_reference(
    const torch::Tensor& input,
    const torch::Tensor& expert_weight,
    int64_t local_expert_id) const {
  CHECK(fp8_experts_loaded())
      << "DeepseekV4 FP8 MoE reference requires FP8 expert weights.";
  CHECK_EQ(expert_weight.dim(), 2);
  CHECK_EQ(expert_weight.size(0), input.size(0));
  CHECK_EQ(expert_weight.size(1), 1);

  auto w13 = dequantize_fp8_block_weight(
      w13_fp8_.select(/*dim=*/0, local_expert_id),
      w13_fp8_scale_.select(/*dim=*/0, local_expert_id),
      input.scalar_type());
  auto w2 = dequantize_fp8_block_weight(
      w2_fp8_.select(/*dim=*/0, local_expert_id),
      w2_fp8_scale_.select(/*dim=*/0, local_expert_id),
      input.scalar_type());

  auto gate_up = torch::matmul(input, w13.transpose(0, 1)).to(torch::kFloat32);
  auto gate = gate_up.slice(/*dim=*/1,
                            /*start=*/0,
                            /*end=*/local_intermediate_size_);
  auto up = gate_up.slice(/*dim=*/1,
                          /*start=*/local_intermediate_size_,
                          /*end=*/local_intermediate_size_ * 2);
  if (swiglu_limit_ > 0.0) {
    gate = torch::clamp_max(gate, swiglu_limit_);
    up = torch::clamp(up, -swiglu_limit_, swiglu_limit_);
  }
  auto activated = gate * torch::sigmoid(gate) * up;

  // Match the checkpoint reference: route weights are applied before the
  // BF16 narrowing for W2 and expert outputs are accumulated in FP32.
  activated = activated * expert_weight.to(torch::kFloat32);
  return torch::matmul(activated.to(input.scalar_type()), w2.transpose(0, 1))
      .to(torch::kFloat32);
}

bool DeepseekV4MoEImpl::prepare_mega_moe_weights() {
  if (mega_w13_fp8_.defined() && mega_w13_fp8_scale_.defined()) {
    return true;
  }
  if (mega_moe_failed_ || !fp8_experts_loaded() ||
      w13_fp8_.scalar_type() != torch::kFloat8_e4m3fn ||
      w2_fp8_.scalar_type() != torch::kFloat8_e4m3fn) {
    return false;
  }

  try {
    constexpr int64_t kInterleaveColumns = 64;
    CHECK_EQ(local_intermediate_size_ % kInterleaveColumns, 0);
    if (!w13_fp8_.is_contiguous()) {
      LOG(WARNING) << "[DSV4_MUSA_MEGA_MOE] native W13 is not contiguous; "
                      "using per-expert fallback instead of allocating a "
                      "persistent interleaved copy";
      mega_moe_failed_ = true;
      return false;
    }
    // The native-l1 Mate AOT describes checkpoint W13 as a 5-D TME view
    // [K, 64 columns, gate/up, chunk, expert]. The descriptor interleaves
    // gate/up while loading shared memory, so this tensor aliases the original
    // storage and does not retain a 512 MiB copy per layer.
    mega_w13_fp8_ = w13_fp8_;

    const int64_t half_scale_blocks = w13_fp8_scale_.size(1) / 2;
    std::vector<int64_t> scale_indices;
    scale_indices.reserve(w13_fp8_scale_.size(1) * 2);
    for (int64_t offset = 0; offset < local_intermediate_size_;
         offset += kInterleaveColumns) {
      const int64_t gate_block = offset / 128;
      scale_indices.push_back(gate_block);
      scale_indices.push_back(gate_block + half_scale_blocks);
    }
    auto scale_index =
        torch::tensor(scale_indices, torch::TensorOptions().dtype(torch::kLong))
            .to(w13_fp8_scale_.device());
    mega_w13_fp8_scale_ =
        w13_fp8_scale_.index_select(/*dim=*/1, scale_index).contiguous();
    LOG(INFO) << "[DSV4_MUSA_MEGA_MOE] native FP8 weights ready: w13="
              << mega_w13_fp8_.sizes()
              << " scale=" << mega_w13_fp8_scale_.sizes() << " zero_copy="
              << (mega_w13_fp8_.data_ptr() == w13_fp8_.data_ptr());
    return true;
  } catch (const c10::Error& error) {
    LOG(WARNING) << "[DSV4_MUSA_MEGA_MOE] weight transform failed; fallback: "
                 << error.what_without_backtrace();
  } catch (const std::exception& error) {
    LOG(WARNING) << "[DSV4_MUSA_MEGA_MOE] weight transform failed; fallback: "
                 << error.what();
  }
  mega_moe_failed_ = true;
  return false;
}

torch::Tensor DeepseekV4MoEImpl::forward_mega_moe(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const std::optional<torch::Tensor>& output_buffer,
    bool initialize_only,
    bool allow_async_overlap) {
  CHECK(!mega_moe_async_pending_)
      << "MegaMoE async work from the previous invocation was not joined";
  if (mega_moe_failed_ || ep_pg_ == nullptr || ep_pg_->world_size() != 8 ||
      num_total_experts_ != 256 || topk_ != 6 || hidden_size_ != 4096 ||
      local_intermediate_size_ != 2048 ||
      input.scalar_type() != torch::kBFloat16 || input.size(0) <= 0 ||
      input.size(0) > kMegaMoeMaxTokens) {
    return torch::Tensor();
  }

  const char* stage = "buffer_init";
  try {
    const int32_t device_id = input.device().index();
    log_mega_moe_route_profile(topk_ids, this, device_id);
    auto* mega_moe_profile =
        begin_mega_moe_profile(this, device_id, input.size(0), layer_id_);
    const bool use_single_decode_aot =
        input.size(0) == 1 && dsv4_musa_mega_moe_mt1_decode_enabled();
    const bool use_decode_aot =
        !use_single_decode_aot && input.size(0) <= kMegaMoeDecodeMaxTokens;
    const bool use_prefill_aot =
        !use_decode_aot && input.size(0) <= kMegaMoePrefillMaxTokens;
    auto& selected_buffer =
        use_single_decode_aot
            ? mega_moe_single_decode_buffer_
            : (use_decode_aot ? mega_moe_decode_buffer_
                              : (use_prefill_aot ? mega_moe_prefill_buffer_
                                                 : mega_moe_buffer_));
    if (!selected_buffer) {
      const int64_t max_tokens =
          use_single_decode_aot
              ? kMegaMoeSingleDecodeMaxTokens
              : (use_decode_aot ? kMegaMoeDecodeMaxTokens
                                : (use_prefill_aot ? kMegaMoePrefillMaxTokens
                                                   : kMegaMoeMaxTokens));
      selected_buffer = get_mega_moe_buffer(ep_pg_,
                                            num_total_experts_,
                                            topk_,
                                            hidden_size_,
                                            local_intermediate_size_,
                                            max_tokens);
    }
    if (initialize_only && !selected_buffer->is_first_kernel_launch()) {
      return torch::Tensor();
    }
    if (!mega_moe_memory_budget_available(input.device()) ||
        !prepare_mega_moe_weights()) {
      return torch::Tensor();
    }
    const int64_t num_tokens = input.size(0);
    stage = "pre_dispatch";
    const bool used_fused_pre_dispatch =
        kernel::musa::deepseek_v4_mega_moe_pre_dispatch(
            input,
            topk_ids,
            topk_weights,
            selected_buffer->input(),
            selected_buffer->input_scale(),
            selected_buffer->topk_ids(),
            selected_buffer->topk_weights());
    if (!used_fused_pre_dispatch) {
      stage = "input_quantize";
      auto [input_fp8, input_scale] = kernel::fp8_blockwise_quantize(input);
      record_mega_moe_profile_boundary(mega_moe_profile, 1, device_id);
      selected_buffer->input()
          .narrow(/*dim=*/0, /*start=*/0, /*length=*/num_tokens)
          .copy_(input_fp8);
      selected_buffer->input_scale()
          .narrow(/*dim=*/0, /*start=*/0, /*length=*/num_tokens)
          .copy_(input_scale);
      selected_buffer->topk_ids()
          .narrow(/*dim=*/0, /*start=*/0, /*length=*/num_tokens)
          .copy_(topk_ids.scalar_type() == torch::kInt64
                     ? contiguous_if_needed(topk_ids)
                     : topk_ids.to(torch::kInt64));
      selected_buffer->topk_weights()
          .narrow(/*dim=*/0, /*start=*/0, /*length=*/num_tokens)
          .copy_(topk_weights.scalar_type() == torch::kFloat32
                     ? contiguous_if_needed(topk_weights)
                     : topk_weights.to(torch::kFloat32));
    } else {
      record_mega_moe_profile_boundary(mega_moe_profile, 1, device_id);
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_MEGA_MOE] fused pre-dispatch active tokens="
          << num_tokens;
    }
    record_mega_moe_profile_boundary(mega_moe_profile, 2, device_id);

    auto output =
        output_buffer.has_value()
            ? *output_buffer
            : torch::empty({num_tokens, hidden_size_}, input.options());
    CHECK_EQ(output.sizes(), (torch::IntArrayRef{num_tokens, hidden_size_}));
    CHECK_EQ(output.scalar_type(), input.scalar_type());
    CHECK_EQ(output.device(), input.device());
    CHECK(output.is_contiguous());
    stage = "load_aot";
    // The MegaMoE URI is process-global and the runtime enforces one rank per
    // process/GPU.  Keep the resolved FFI handles for the lifetime of the
    // process instead of taking the global module-cache mutex and resolving
    // both symbols on every layer invocation.
    const tvm::ffi::Function* stage1 = nullptr;
    const tvm::ffi::Function* stage2 = nullptr;
    if (use_single_decode_aot) {
      static const tvm::ffi::Function stage1_1 = kernel::musa::get_function(
          kMegaMoeSingleDecodeStage1Uri, kMegaMoeSingleDecodeStage1Uri);
      static const tvm::ffi::Function stage2_1 = kernel::musa::get_function(
          kMegaMoeSingleDecodeStage2Uri, kMegaMoeSingleDecodeStage2Uri);
      stage1 = &stage1_1;
      stage2 = &stage2_1;
    } else if (use_decode_aot) {
      static const tvm::ffi::Function stage1_32 = kernel::musa::get_function(
          kMegaMoeDecodeStage1Uri, kMegaMoeDecodeStage1Uri);
      static const tvm::ffi::Function stage2_32 = kernel::musa::get_function(
          kMegaMoeDecodeStage2Uri, kMegaMoeDecodeStage2Uri);
      stage1 = &stage1_32;
      stage2 = &stage2_32;
    } else if (use_prefill_aot) {
      static const tvm::ffi::Function stage1_320 = kernel::musa::get_function(
          kMegaMoePrefillStage1Uri, kMegaMoePrefillStage1Uri);
      static const tvm::ffi::Function stage2_320 = kernel::musa::get_function(
          kMegaMoePrefillStage2Uri, kMegaMoePrefillStage2Uri);
      stage1 = &stage1_320;
      stage2 = &stage2_320;
    } else {
      static const tvm::ffi::Function stage1_512 =
          kernel::musa::get_function(kMegaMoeStage1Uri, kMegaMoeStage1Uri);
      static const tvm::ffi::Function stage2_512 =
          kernel::musa::get_function(kMegaMoeStage2Uri, kMegaMoeStage2Uri);
      stage1 = &stage1_512;
      stage2 = &stage2_512;
    }
    // MegaMoE already fuses routed-expert dispatch, both GEMMs and combine.
    // When shared experts are present, launch the routed branch on the
    // process-local FFI stream and let Torch execute the independent shared
    // branch on its current stream.  A device event is inserted before the
    // final add/gate, so the host never waits.  Keep initialization, profile,
    // chunked prefill and piecewise-graph paths serial: they either require
    // host-visible completion or reuse the same symmetric input buffer. Decode
    // overlap remains opt-in: the routed AOT contains a cross-rank collective,
    // and running the independent shared GEMMs on the current stream can
    // starve its first epoch and hang all ranks. The serial current-stream
    // binding is the validated default.
    const bool can_overlap_routed_shared =
        ((use_single_decode_aot || use_decode_aot) &&
         dsv4_musa_moe_decode_overlap_shared_enabled()) ||
        (use_prefill_aot && input.size(0) > 1 &&
         dsv4_musa_moe_overlap_allreduce_shared_enabled());
    const bool overlap_shared =
        allow_async_overlap && !initialize_only && can_overlap_routed_shared &&
        mega_moe_profile == nullptr && shared_experts_ &&
        !::xllm::runtime::musa::is_piecewise_capture_active();
    if (overlap_shared) {
      kernel::musa::wait_musa_ffi_stream_for_current(input.device());
      kernel::musa::bind_musa_tvmffi_stream(input.device());
    } else {
      kernel::musa::bind_musa_tvmffi_current_stream(input.device());
    }

    const bool first_kernel_launch = selected_buffer->is_first_kernel_launch();
    if (first_kernel_launch) {
      selected_buffer->prepare_first_kernel_launch();
    }

    const auto launch_mega_moe = [&](int64_t launch_tokens,
                                     const torch::Tensor& launch_output,
                                     bool profile_actual) {
      stage = "stage1";
      if (profile_actual) {
        prepare_mega_moe_profile_stage1(mega_moe_profile);
      }
      (*stage1)(kernel::musa::to_ffi_tensor(selected_buffer->l1_acts()),
                kernel::musa::to_ffi_tensor(selected_buffer->l1_acts_scale()),
                kernel::musa::to_ffi_tensor(selected_buffer->l2_acts()),
                kernel::musa::to_ffi_tensor(selected_buffer->l2_acts_scale()),
                kernel::musa::to_ffi_tensor(mega_w13_fp8_),
                kernel::musa::to_ffi_tensor(mega_w13_fp8_scale_),
                kernel::musa::to_ffi_tensor(selected_buffer->ptrs()),
                selected_buffer->rank(),
                launch_tokens,
                static_cast<float>(swiglu_limit_));
      if (profile_actual) {
        finish_mega_moe_profile_stage1(mega_moe_profile, input.device());
      }
      stage = "stage2";
      (*stage2)(kernel::musa::to_ffi_tensor(selected_buffer->l2_acts()),
                kernel::musa::to_ffi_tensor(selected_buffer->l2_acts_scale()),
                kernel::musa::to_ffi_tensor(w2_fp8_),
                kernel::musa::to_ffi_tensor(w2_fp8_scale_),
                kernel::musa::to_ffi_tensor(launch_output),
                kernel::musa::to_ffi_tensor(selected_buffer->ptrs()),
                selected_buffer->rank(),
                launch_tokens);
    };

    launch_mega_moe(num_tokens, output, /*profile_actual=*/true);
    if (first_kernel_launch) {
      selected_buffer->finish_first_kernel_launch();
      LOG(INFO) << "[DSV4_MUSA_MEGA_MOE] first kernel epoch complete rank="
                << selected_buffer->rank();
    }
    mega_moe_async_pending_ = overlap_shared && !first_kernel_launch;
    if (mega_moe_async_pending_) {
      // Record after stage2 on the pooled FFI stream.  In piecewise replay the
      // eager runner returns immediately and the next graph segment contains
      // the matching current-stream wait immediately before routed/shared
      // combine, allowing its captured shared-expert GEMMs to overlap.
      kernel::musa::record_musa_ffi_completion_event(input.device());
      if (output_buffer.has_value()) {
        // The graph segment, not a later C++ forward call, consumes the event.
        // Clear only the host-side guard so the next layer's eager runner may
        // launch after that graph has been enqueued.
        mega_moe_async_pending_ = false;
      }
    }
    if (overlap_shared && first_kernel_launch) {
      // finish_first_kernel_launch() synchronized the device, so no event is
      // needed; restore the FFI TLS binding for subsequent current-stream ops.
      kernel::musa::bind_musa_tvmffi_current_stream(input.device());
    }
    if (mega_moe_async_pending_) {
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_MEGA_MOE] routed/shared dual-stream overlap active";
    }
    record_mega_moe_profile_ffi_boundary(mega_moe_profile, 4, input.device());
    finish_mega_moe_profile(mega_moe_profile, this, device_id, num_tokens);
    LOG_FIRST_N(INFO, 1) << "[DSV4_MUSA_MEGA_MOE] fused FP8 EP active tokens="
                         << num_tokens;
    return output;
  } catch (const c10::Error& error) {
    finish_mega_moe_async(input.device());
    LOG(WARNING) << "[DSV4_MUSA_MEGA_MOE] fallback at " << stage << ": "
                 << error.what_without_backtrace();
  } catch (const std::exception& error) {
    finish_mega_moe_async(input.device());
    LOG(WARNING) << "[DSV4_MUSA_MEGA_MOE] fallback at " << stage << ": "
                 << error.what();
  }
  mega_moe_failed_ = true;
  return torch::Tensor();
}

void DeepseekV4MoEImpl::finish_mega_moe_async(const torch::Device& device) {
  if (!mega_moe_async_pending_) {
    return;
  }
  // Record completion on the pooled FFI stream and make only the current
  // Torch stream wait.  This preserves overlap and avoids a device/host sync.
  kernel::musa::wait_current_musa_stream_for_recorded_ffi_event(device);
  kernel::musa::bind_musa_tvmffi_current_stream(device);
  mega_moe_async_pending_ = false;
}

#if defined(XLLM_MUSA_DEEP_EP)
torch::Tensor DeepseekV4MoEImpl::forward_deep_ep(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    torch::Tensor* prefetched_shared_output) {
  if (deep_ep_failed_ || ep_pg_ == nullptr || input.size(0) <= 1 ||
      !fp8_experts_loaded()) {
    return torch::Tensor();
  }
  if (!deep_ep_buffer_) {
    deep_ep_buffer_ = get_deepseek_v4_deep_ep_buffer(ep_pg_, input.device());
    if (!deep_ep_buffer_) {
      deep_ep_failed_ = true;
      return torch::Tensor();
    }
  }

  // This profiler deliberately synchronizes every DeepEP stage.  It is only
  // enabled by the existing prefill-profile switch and must never be used as
  // an end-to-end performance result; its purpose is to separate native
  // dispatch/combine rank waits from grouped expert compute.
  const bool profile = dsv4_musa_moe_prefill_profile_enabled() &&
                       input.size(0) >=
                           dsv4_musa_moe_prefill_profile_min_tokens();
  const int32_t device_id = input.device().index();
  const int64_t profile_start_us = profile_sync_timestamp_us(
      profile, device_id, "DeepEP profile start synchronize");

  torch::Tensor recv_input;
  torch::Tensor recv_input_scale;
  torch::Tensor recv_topk_ids;
  torch::Tensor recv_topk_weights;
  int64_t padded_assignment_rows = 0;
  auto [dispatch_input, dispatch_input_scale] =
      kernel::fp8_blockwise_quantize(input);
  const int64_t quant_done_us = profile_sync_timestamp_us(
      profile, device_id, "DeepEP profile quantize synchronize");
  std::shared_ptr<void> input_ready_event;
  // Disabled after controlled 2.5K experiments: overlapping the shared expert
  // with normal DeepEP before layout completion corrupted dispatch metadata;
  // limiting overlap to the data-transfer tail was correct but no faster than
  // the synchronous path.  Keep the event plumbing for future runtime fixes,
  // while the experimental build remains correctness-first by default.
  constexpr bool kEnableSharedDeepEpOverlap = false;
  if (!profile && kEnableSharedDeepEpOverlap) {
    input_ready_event = deep_ep_buffer_->capture_current_event();
  }
  if (!deep_ep_buffer_->dispatch(dispatch_input,
                                 dispatch_input_scale,
                                 topk_ids,
                                 topk_weights,
                                 input_ready_event,
                                 &recv_input,
                                 &recv_input_scale,
                                 &recv_topk_ids,
                                 &recv_topk_weights,
                                 &padded_assignment_rows)) {
    deep_ep_failed_ = true;
    LOG(WARNING) << "[DSV4_MUSA_DEEPEP] pre-dispatch contract fallback";
    return torch::Tensor();
  }
  if (kEnableSharedDeepEpOverlap && input_ready_event && shared_experts_ &&
      prefetched_shared_output != nullptr) {
    // On the current MUSA runtime, running the shared GEMMs while DeepEP is
    // still executing layout/notify can corrupt the normal-dispatch counters.
    // dispatch() therefore finishes that host/control-plane phase first, but
    // leaves the data-transfer completion event pending.  The shared branch
    // can overlap only that device transfer, then both paths join here.
    *prefetched_shared_output = shared_experts_(input);
  }
  deep_ep_buffer_->wait_dispatch();
  const int64_t dispatch_done_us = profile_sync_timestamp_us(
      profile, device_id, "DeepEP profile dispatch synchronize");
  // DeepEP normal dispatch rewrites received expert ids into the destination
  // rank's local [0, num_experts_per_rank) namespace (and uses -1 for routes
  // owned by another local expert row).  Do not apply xLLM's global-to-local
  // EP remap a second time here: doing so invalidates every route on ranks
  // other than rank 0 and silently corrupts the prefill hidden states.
  torch::Tensor local_ids =
      recv_topk_ids.scalar_type() == torch::kInt32
          ? contiguous_if_needed(recv_topk_ids)
          : contiguous_if_needed(recv_topk_ids.to(torch::kInt32));
  const int64_t metadata_done_us = profile_sync_timestamp_us(
      profile, device_id, "DeepEP profile metadata synchronize");
  torch::Tensor local_output = forward_grouped_fp8(recv_input,
                                                   local_ids,
                                                   recv_topk_weights,
                                                   /*allow_small_tokens=*/true,
                                                   padded_assignment_rows,
                                                   recv_input_scale);
  CHECK(local_output.defined())
      << "DeepEP grouped FP8 compute failed after dispatch; distributed "
         "fallback is unsafe";
  const int64_t grouped_done_us = profile_sync_timestamp_us(
      profile, device_id, "DeepEP profile grouped compute synchronize");
  torch::Tensor output = deep_ep_buffer_->combine(local_output);
  const int64_t combine_done_us = profile_sync_timestamp_us(
      profile, device_id, "DeepEP profile combine synchronize");
  if (profile) {
    LOG(INFO) << "[DSV4_DEEPEP_STAGE_PROFILE] layer=" << layer_id_
              << " device=" << device_id << " local_tokens=" << input.size(0)
              << " recv_tokens=" << recv_input.size(0)
              << " padded_rows=" << padded_assignment_rows
              << " quantize_us=" << quant_done_us - profile_start_us
              << " dispatch_us=" << dispatch_done_us - quant_done_us
              << " metadata_us=" << metadata_done_us - dispatch_done_us
              << " grouped_us=" << grouped_done_us - metadata_done_us
              << " combine_us=" << combine_done_us - grouped_done_us
              << " total_us=" << combine_done_us - profile_start_us;
  }
  LOG_FIRST_N(INFO, 1)
      << "[DSV4_MUSA_DEEPEP] normal/bulk prefill routed MoE active "
      << "local_tokens=" << input.size(0)
      << " recv_tokens=" << recv_input.size(0);
  return output;
}
#endif

torch::Tensor DeepseekV4MoEImpl::forward_masked_fp8_decode(
    const torch::Tensor& input,
    const torch::Tensor& local_ids,
    const torch::Tensor& topk_weights) const {
  if (!fp8_experts_loaded() || !dsv4_musa_mate_fp8_moe_enabled() ||
      !dsv4_musa_tp_masked_fp8_decode_enabled() || input.size(0) != 1 ||
      ep_pg_ != nullptr || tp_pg_ == nullptr || tp_pg_->world_size() <= 1) {
    return torch::Tensor();
  }

  const char* stage = "entry";
  try {
    if (!kernel::musa::deepseek_v4_masked_fp8_moe_available()) {
      return torch::Tensor();
    }

    stage = "quant_scatter";
    torch::Tensor input_fp8;
    torch::Tensor input_scale;
    torch::Tensor masked_tokens;
    std::tie(input_fp8, input_scale, masked_tokens) =
        kernel::musa::deepseek_v4_fp8_moe_masked_decode_prepare(
            contiguous_if_needed(input), local_ids, num_experts_per_rank_);

    stage = "w13_masked";
    auto gate_up =
        kernel::musa::deepseek_v4_masked_fp8_moe_gemm(input_fp8,
                                                      input_scale,
                                                      w13_fp8_,
                                                      w13_fp8_scale_,
                                                      masked_tokens,
                                                      /*expected_tokens=*/1);
    if (!gate_up.defined()) {
      return torch::Tensor();
    }

    stage = "swiglu_quant";
    torch::Tensor activated_fp8;
    torch::Tensor activated_scale;
    std::tie(activated_fp8, activated_scale) =
        kernel::musa::deepseek_v4_masked_swiglu_quantize(
            gate_up, masked_tokens, swiglu_limit_);

    stage = "w2_masked";
    auto expert_output =
        kernel::musa::deepseek_v4_masked_fp8_moe_gemm(activated_fp8,
                                                      activated_scale,
                                                      w2_fp8_,
                                                      w2_fp8_scale_,
                                                      masked_tokens,
                                                      /*expected_tokens=*/1);
    if (!expert_output.defined()) {
      return torch::Tensor();
    }

    stage = "restore_combine";
    auto dense_expert_output =
        expert_output.view({num_experts_per_rank_, expert_output.size(2)});
    auto route_to_dense = local_ids.reshape({-1});
    auto output = kernel::musa::deepseek_v4_fp8_moe_restore_combine(
        dense_expert_output,
        route_to_dense,
        contiguous_if_needed(topk_weights),
        /*output=*/{});
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_TP_MASKED_FP8] single-token masked MoE active "
        << "experts=" << num_experts_per_rank_ << " topk=" << topk_;
    return output;
  } catch (const c10::Error& error) {
    LOG(WARNING) << "[DSV4_MUSA_TP_MASKED_FP8] fallback at " << stage << ": "
                 << error.what_without_backtrace();
  } catch (const std::exception& error) {
    LOG(WARNING) << "[DSV4_MUSA_TP_MASKED_FP8] fallback at " << stage << ": "
                 << error.what();
  }
  return torch::Tensor();
}

torch::Tensor DeepseekV4MoEImpl::forward_grouped_fp8(
    const torch::Tensor& input,
    const torch::Tensor& local_ids,
    const torch::Tensor& topk_weights,
    bool allow_small_tokens,
    int64_t padded_assignment_rows,
    const torch::Tensor& prequantized_scale,
    const torch::Tensor& output_buffer) const {
  if (!fp8_experts_loaded() || !dsv4_musa_mate_fp8_moe_enabled()) {
    return torch::Tensor();
  }

  const char* stage = "entry";
  try {
    // MegaMoE handles low-M requests up to kMegaMoeMaxTokens. Use one grouped
    // FP8 GEMM for every larger request so the default path never dispatches
    // selected experts through a Torch matmul loop.
    constexpr int64_t kGroupedFp8MinTokens = kMegaMoeMaxTokens + 1;
    if (!allow_small_tokens && input.size(0) < kGroupedFp8MinTokens) {
      return torch::Tensor();
    }

    const bool detailed_profile =
        input.size(0) >= dsv4_musa_moe_prefill_profile_min_tokens() &&
        dsv4_musa_moe_prefill_profile_enabled() &&
        dsv4_musa_moe_prefill_profile_layer_selected(layer_id_);
    const int32_t profile_device_id = input.device().index();
    std::array<int64_t, 7> profile_times_us{};
    const auto mark_profile = [&](size_t boundary, const char* operation) {
      profile_times_us[boundary] = profile_sync_timestamp_us(
          detailed_profile, profile_device_id, operation);
    };
    const auto finish_profile = [&](const torch::Tensor& result) {
      mark_profile(6, "DeepEP grouped restore/combine synchronize");
      if (detailed_profile) {
        LOG(INFO) << "[DSV4_DEEPEP_GROUPED_PROFILE] layer=" << layer_id_
                  << " device=" << profile_device_id
                  << " recv_tokens=" << input.size(0)
                  << " padded_rows=" << padded_assignment_rows
                  << " route_us=" << profile_times_us[1] - profile_times_us[0]
                  << " scatter_us=" << profile_times_us[2] - profile_times_us[1]
                  << " w13_us=" << profile_times_us[3] - profile_times_us[2]
                  << " activation_us="
                  << profile_times_us[4] - profile_times_us[3]
                  << " w2_us=" << profile_times_us[5] - profile_times_us[4]
                  << " restore_us=" << profile_times_us[6] - profile_times_us[5]
                  << " total_us=" << profile_times_us[6] - profile_times_us[0];
      }
      return result;
    };
    mark_profile(0, "DeepEP grouped profile start synchronize");

    const int64_t num_assignments = input.size(0) * topk_;
    constexpr int64_t kAlignmentM = 128;
    // Only experts selected by at least one route consume an aligned block.
    // The former bound reserved 127 padding rows for every local expert; for
    // TP8/EP1 single-token decode that inflated six routes to 32,640 rows even
    // though at most six experts can be active.  Bound the padding by the
    // number of assignments instead, retaining a strict worst-case capacity.
    const int64_t max_active_experts =
        std::min<int64_t>(num_experts_per_rank_, num_assignments);
    const int64_t full_padded_assignments =
        ((num_assignments + max_active_experts * (kAlignmentM - 1) +
          kAlignmentM - 1) /
         kAlignmentM) *
        kAlignmentM;
    // EP routes are normally balanced across ranks.  The previous bound used
    // every global route on every rank, so EP8 quantized and launched GEMMs on
    // roughly 8x more padded rows than needed.  Match SGLang's static-cap
    // preprocessing: reserve a configurable overload factor plus the exact
    // per-expert alignment slack, while retaining the full bound for EP1.
    const int64_t ep_world_size =
        ep_pg_ == nullptr ? 1 : std::max<int64_t>(ep_pg_->world_size(), 1);
    const int64_t expected_local_assignments =
        (num_assignments + ep_world_size - 1) / ep_world_size;
    const int64_t compact_route_capacity = static_cast<int64_t>(
        std::ceil(static_cast<double>(expected_local_assignments) *
                  dsv4_musa_fp8_moe_capacity_factor()));
    const int64_t compact_active_experts =
        std::min<int64_t>(num_experts_per_rank_, compact_route_capacity);
    const int64_t compact_padded_assignments =
        ((compact_route_capacity + compact_active_experts * (kAlignmentM - 1) +
          kAlignmentM - 1) /
         kAlignmentM) *
        kAlignmentM;
    const int64_t computed_padded_assignments =
        padded_assignment_rows > 0
            ? padded_assignment_rows
            : std::min(full_padded_assignments, compact_padded_assignments);
    const int64_t padded_rows_override =
        dsv4_musa_fp8_moe_padded_rows_override();
    const bool log_exact_padded_rows =
        input.size(0) == 2500 &&
        dsv4_musa_fp8_moe_log_exact_padded_rows_enabled();
    // Keep the normal static override for warmup/decode graph capture.  The
    // exact-row diagnostic performs a host synchronization and is only used
    // on the eager 2500-token prefill path, where it must also retain every
    // route in order to measure the true capacity requirement.
    // A tuned static override is shape-specific.  In particular, the 36,096
    // row bucket used by the 2.5K prefill path cannot hold the 49,152 raw
    // routes produced by an 8,192-token request.  Treat an undersized override
    // as inapplicable to the current shape instead of terminating every worker
    // and turning one bad request into a service-wide outage.  The computed
    // capacity retains the full EP1 per-expert alignment bound.
    const bool padded_rows_override_fits =
        padded_rows_override >= num_assignments;
    const int64_t max_padded_assignments =
        log_exact_padded_rows
            ? computed_padded_assignments
            : (padded_rows_override > 0 && padded_rows_override_fits
                   ? padded_rows_override
                   : computed_padded_assignments);
    if (padded_rows_override > 0 && !padded_rows_override_fits) {
      LOG_FIRST_N(WARNING, 1)
          << "[DSV4_MUSA_FP8_MOE] ignoring undersized padded-row override "
          << padded_rows_override << " for " << num_assignments
          << " routes; using computed capacity " << max_padded_assignments;
    }
    CHECK_GE(max_padded_assignments, num_assignments)
        << "DeepSeek-V4 FP8 MoE padded-row override cannot hold all routes";
    CHECK_EQ(max_padded_assignments % kAlignmentM, 0)
        << "DeepEP grouped FP8 capacity must be block-M aligned";
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_FP8_MOE] compact EP capacity global_routes="
        << num_assignments << " ep=" << ep_world_size
        << " capacity_factor=" << dsv4_musa_fp8_moe_capacity_factor()
        << " padded_rows=" << max_padded_assignments
        << " computed_rows=" << computed_padded_assignments
        << " full_rows=" << full_padded_assignments;
    stage = "moe_gen_idx";
    kernel::MoeGenIdxParams gen_params;
    gen_params.expert_id = local_ids;
    gen_params.expert_num = num_experts_per_rank_;
    const auto route_info = kernel::moe_gen_idx(gen_params);
    const auto input_contiguous = contiguous_if_needed(input);
    const auto sorted_assignment = contiguous_if_needed(route_info[1]);
    const auto expert_counts = contiguous_if_needed(route_info[2]);
    if (log_exact_padded_rows) {
      // Diagnostic-only host synchronization.  Never enable this for timing:
      // it reports the exact sum of per-expert block-M padding so a static
      // override cannot silently truncate routes in build_padded_metadata.
      const auto counts_cpu =
          expert_counts.to(torch::Device(torch::kCPU)).contiguous();
      CHECK_EQ(counts_cpu.scalar_type(), torch::kInt32);
      CHECK_EQ(counts_cpu.numel(), num_experts_per_rank_);
      const auto* counts = counts_cpu.data_ptr<int32_t>();
      int64_t exact_padded_rows = 0;
      int64_t active_experts = 0;
      int64_t counted_routes = 0;
      for (int64_t expert_id = 0; expert_id < counts_cpu.numel(); ++expert_id) {
        const int64_t count = counts[expert_id];
        CHECK_GE(count, 0);
        counted_routes += count;
        if (count > 0) {
          ++active_experts;
          exact_padded_rows +=
              ((count + kAlignmentM - 1) / kAlignmentM) * kAlignmentM;
        }
      }
      CHECK_EQ(counted_routes, num_assignments);
      LOG(INFO) << "[DSV4_MUSA_FP8_MOE_EXACT_PADDED_ROWS] layer=" << layer_id_
                << " device="
                << static_cast<int32_t>(input.device().index())
                << " tokens=" << input.size(0)
                << " routes=" << counted_routes
                << " active_experts=" << active_experts
                << " exact_padded_rows=" << exact_padded_rows
                << " configured_rows=" << max_padded_assignments;
    }
    mark_profile(1, "DeepEP grouped route synchronize");
    torch::Tensor input_fp8;
    torch::Tensor input_scale;
    torch::Tensor sorted_assignment_padded;
    torch::Tensor padded_expert;
    torch::Tensor route_to_padded;
    if (input_contiguous.scalar_type() == torch::kFloat8_e4m3fn &&
        prequantized_scale.defined()) {
      stage = "prequantized_scatter_prepare";
      std::tie(input_fp8,
               input_scale,
               sorted_assignment_padded,
               padded_expert,
               route_to_padded) =
          kernel::musa::deepseek_v4_fp8_moe_scatter_prepare(
              input_contiguous,
              contiguous_if_needed(prequantized_scale),
              sorted_assignment,
              expert_counts,
              topk_,
              kAlignmentM,
              max_padded_assignments);
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_FP8_MOE] prequantized DeepEP scatter active";
    } else if (dsv4_musa_fp8_moe_fused_quant_prepare_enabled()) {
      stage = "fused_quant_prepare";
      kernel::DeepseekV4Fp8MoeQuantPrepareParams prepare_params;
      prepare_params.input = input_contiguous;
      prepare_params.sorted_assignment = sorted_assignment;
      prepare_params.expert_counts = expert_counts;
      prepare_params.topk = topk_;
      prepare_params.alignment_m = kAlignmentM;
      prepare_params.max_padded_assignments = max_padded_assignments;
      std::tie(input_fp8,
               input_scale,
               sorted_assignment_padded,
               padded_expert,
               route_to_padded) =
          kernel::deepseek_v4_fp8_moe_quant_prepare(prepare_params);
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_FP8_MOE] fused quant-scatter prepare active";
    } else {
      stage = "device_prepare";
      kernel::DeepseekV4Fp8MoePrepareParams prepare_params;
      prepare_params.input = input_contiguous;
      prepare_params.sorted_assignment = sorted_assignment;
      prepare_params.expert_counts = expert_counts;
      prepare_params.topk = topk_;
      prepare_params.alignment_m = kAlignmentM;
      prepare_params.max_padded_assignments = max_padded_assignments;
      torch::Tensor sorted_input;
      std::tie(sorted_input, sorted_assignment_padded, padded_expert) =
          kernel::deepseek_v4_fp8_moe_prepare(prepare_params);
      stage = "input_quantize";
      std::tie(input_fp8, input_scale) =
          kernel::fp8_blockwise_quantize(sorted_input);
    }
    mark_profile(2, "DeepEP grouped scatter synchronize");
    kernel::MoeFp8BlockwiseGroupedGemmParams w13_params;
    w13_params.input = input_fp8;
    w13_params.input_scale = input_scale;
    w13_params.weight = w13_fp8_;
    w13_params.weight_scale = w13_fp8_scale_;
    w13_params.ragged_tokens_info = padded_expert;
    const torch::ScalarType compute_dtype =
        input.scalar_type() == torch::kFloat8_e4m3fn ? torch::kBFloat16
                                                     : input.scalar_type();
    w13_params.output_dtype = compute_dtype;
    w13_params.alignment_m = kAlignmentM;
    stage = "w13_aot";
    auto gate_up = kernel::moe_fp8_blockwise_grouped_gemm(w13_params);
    if (!gate_up.defined()) {
      LOG(WARNING) << "[DSV4_MUSA_FP8_MOE] grouped path fallback: W13 AOT";
      return torch::Tensor();
    }
    mark_profile(3, "DeepEP grouped W13 synchronize");

    torch::Tensor activated_fp8;
    torch::Tensor activated_scale;
    if (dsv4_musa_fp8_moe_fused_swiglu_quant_enabled() &&
        gate_up.size(0) >= dsv4_musa_fp8_moe_fused_swiglu_quant_min_rows()) {
      stage = "fused_swiglu_quant";
      kernel::DeepseekV4Fp8MoeSwigluQuantParams activation_params;
      activation_params.gate_up = contiguous_if_needed(gate_up);
      activation_params.ragged_tokens_info = padded_expert;
      activation_params.swiglu_limit = swiglu_limit_;
      std::tie(activated_fp8, activated_scale) =
          kernel::deepseek_v4_fp8_moe_swiglu_quantize(activation_params);
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_FP8_MOE] fused SwiGLU+FP8 quant active rows="
          << gate_up.size(0);
    } else {
      stage = "activation";
      auto activated = swiglu(gate_up, swiglu_limit_, compute_dtype);
      std::tie(activated_fp8, activated_scale) =
          kernel::fp8_blockwise_quantize(activated);
    }
    mark_profile(4, "DeepEP grouped activation synchronize");
    kernel::MoeFp8BlockwiseGroupedGemmParams w2_params;
    w2_params.input = activated_fp8;
    w2_params.input_scale = activated_scale;
    w2_params.weight = w2_fp8_;
    w2_params.weight_scale = w2_fp8_scale_;
    w2_params.ragged_tokens_info = padded_expert;
    w2_params.output_dtype = compute_dtype;
    w2_params.alignment_m = kAlignmentM;
    stage = "w2_aot";
    auto sorted_output = kernel::moe_fp8_blockwise_grouped_gemm(w2_params);
    if (!sorted_output.defined()) {
      LOG(WARNING) << "[DSV4_MUSA_FP8_MOE] grouped path fallback: W2 AOT";
      return torch::Tensor();
    }
    mark_profile(5, "DeepEP grouped W2 synchronize");
    if (dsv4_musa_fp8_moe_fused_restore_combine_enabled() &&
        route_to_padded.defined()) {
      stage = "fused_restore_combine";
      kernel::DeepseekV4Fp8MoeRestoreCombineParams combine_params;
      combine_params.sorted_output = contiguous_if_needed(sorted_output);
      combine_params.route_to_padded = route_to_padded;
      combine_params.topk_weights = contiguous_if_needed(topk_weights);
      combine_params.output = output_buffer;
      LOG_FIRST_N(INFO, 1)
          << "[DSV4_MUSA_FP8_MOE] fused restore+weighted-combine active";
      return finish_profile(
          kernel::deepseek_v4_fp8_moe_restore_combine(combine_params));
    }

    stage = "output_restore";
    kernel::DeepseekV4Fp8MoeRestoreParams restore_params;
    restore_params.sorted_output = contiguous_if_needed(sorted_output);
    restore_params.padded_assignment = sorted_assignment_padded;
    restore_params.num_assignments = num_assignments;
    auto gemm2_full = kernel::deepseek_v4_fp8_moe_restore(restore_params);
    kernel::MoeCombineResultParams combine_params;
    combine_params.input = gemm2_full;
    combine_params.reduce_weight = topk_weights;
    combine_params.gather_ids = route_info[0];
    combine_params.cusum_token_count = std::nullopt;
    combine_params.start_expert_id = 0;
    combine_params.expert_size = 0;
    combine_params.bias = std::nullopt;
    stage = "combine";
    return finish_profile(kernel::moe_combine_result(combine_params));
  } catch (const c10::Error& error) {
    LOG(WARNING) << "[DSV4_MUSA_FP8_MOE] grouped path fallback at " << stage
                 << ": " << error.what_without_backtrace();
  } catch (const std::exception& error) {
    LOG(WARNING) << "[DSV4_MUSA_FP8_MOE] grouped path fallback at " << stage
                 << ": " << error.what();
  }
  return torch::Tensor();
}

torch::Tensor DeepseekV4MoEImpl::forward_with_selected_experts(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    const ModelInputParams& input_params,
    bool skip_tp_allreduce,
    const torch::Tensor& output_buffer) {
  CHECK((w13_is_loaded_ && w2_is_loaded_) || fp4_experts_loaded() ||
        fp8_experts_loaded())
      << "DeepseekV4MoE expert weights must be loaded before forward.";

  auto input = hidden_states;
  auto routed_weights = topk_weights;
  auto routed_ids = topk_ids;
  const bool dp_moe_gather_requested =
      dsv4_musa_dp_moe_gather_enabled() &&
      dsv4_musa_fp8_moe_selected_expert_mate_enabled();
  if (dp_moe_gather_requested) {
    CHECK(dsv4_musa_mate_fp8_moe_enabled())
        << "DeepSeek-V4 DP MoE gather requires the selected-expert Mate "
           "path.";
    CHECK(parallel_args_.has_value())
        << "DeepSeek-V4 DP MoE gather requires parallel arguments.";
  }
  const bool dp_moe_topology =
      parallel_args_.has_value() && parallel_args_->dp_size() > 1 &&
      parallel_args_->ep_size() > 1;
  if (dp_moe_gather_requested && dp_moe_topology) {
    CHECK(need_dp_moe_gather(*parallel_args_, /*enable_moe_all2all=*/false))
        << "DeepSeek-V4 DP MoE gather does not support MoE all-to-all.";
  }
  const bool has_dp_moe_group =
      dp_moe_topology &&
      parallel_args_->dp_local_process_group_ != nullptr &&
      parallel_args_->dp_local_process_group_->world_size() ==
          parallel_args_->dp_size();
  const bool has_dp_moe_metadata =
      has_dp_moe_group &&
      input_params.parallel.dp_global_token_nums.size() ==
          static_cast<size_t>(
              parallel_args_->dp_local_process_group_->world_size());
  const bool dp_moe_gather =
      dp_moe_gather_requested && fp8_experts_loaded() && has_dp_moe_group &&
      has_dp_moe_metadata &&
      need_dp_moe_gather(*parallel_args_, /*enable_moe_all2all=*/false);
  if (dp_moe_gather_requested && has_dp_moe_group &&
      need_dp_moe_gather(*parallel_args_, /*enable_moe_all2all=*/false)) {
    CHECK(fp8_experts_loaded())
        << "DeepSeek-V4 DP MoE gather requires FP8 expert weights on every "
           "rank.";
    CHECK(has_dp_moe_metadata)
        << "DeepSeek-V4 DP MoE gather requires one token-count entry per DP "
           "rank.";
  }
  if (dp_moe_gather) {
    CHECK(!input_params.enable_graph)
        << "DeepSeek-V4 DP MoE gather is eager-only.";
    CHECK(!::xllm::runtime::musa::is_piecewise_capture_active())
        << "DeepSeek-V4 DP MoE gather is not graph-capture safe.";
    CHECK(!output_buffer.defined())
        << "DeepSeek-V4 DP MoE gather does not support a fixed output buffer.";
    input = gather_dp_tokens(input, input_params, *parallel_args_);
    routed_weights = gather_dp_tokens(
        routed_weights, input_params, *parallel_args_);
    routed_ids = gather_dp_tokens(routed_ids, input_params, *parallel_args_);
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_DP_MOE_GATHER] gathered routed input and metadata "
           "before EP collective";
  }
  auto input_2d = input.reshape({-1, input.size(-1)});
  auto weights_2d = routed_weights.reshape({-1, topk_});
  auto ids_2d = routed_ids.reshape({-1, topk_});
  auto* moe_prefill_profile =
      begin_moe_prefill_profile(this, input_2d, layer_id_);
  const int32_t profile_device_id = input_2d.device().index();
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_forward_begin tokens="
              << input_2d.size(0) << " hidden=" << input_2d.size(1)
              << " topk=" << topk_ << " local_experts=" << num_experts_per_rank_
              << " start_expert=" << start_expert_id_
              << " fp4=" << fp4_experts_loaded()
              << " fp8=" << fp8_experts_loaded();
  }
  CHECK_EQ(weights_2d.size(0), input_2d.size(0))
      << "DeepseekV4MoE topk_weights token count mismatch.";
  CHECK_EQ(ids_2d.size(0), input_2d.size(0))
      << "DeepseekV4MoE topk_ids token count mismatch.";

#if defined(XLLM_MUSA_DEEP_EP)
  // Initialize the process-wide intranode normal/bulk data plane on the first
  // prefill. Decode deliberately remains on the current MegaMoE path so this
  // TTFT experiment cannot regress the validated TPOT baseline.
  if (!input_params.enable_graph && !deep_ep_failed_ && !deep_ep_buffer_ &&
      ep_pg_ != nullptr && fp8_experts_loaded() && input_2d.size(0) > 1 &&
      !input_params.meta.batch_forward_type.is_decode()) {
    deep_ep_buffer_ = get_deepseek_v4_deep_ep_buffer(ep_pg_, input_2d.device());
    if (!deep_ep_buffer_) {
      deep_ep_failed_ = true;
    }
  }
#endif

  torch::Tensor output;
  torch::Tensor prefetched_shared_output;
  TpPrefillSharedOverlapState* tp_prefill_shared_overlap_state = nullptr;
  const bool use_shared_experts =
      shared_experts_ && !dsv4_musa_disable_shared_expert_enabled();
  const bool overlap_tp_prefill_routed_shared =
      dsv4_musa_tp_prefill_routed_shared_overlap_enabled() &&
      use_shared_experts && ep_pg_ == nullptr && tp_pg_ != nullptr &&
      tp_pg_->world_size() > 1 && input_2d.size(0) > 1 &&
      !input_params.meta.batch_forward_type.is_decode() &&
      !::xllm::runtime::musa::is_piecewise_capture_active();
  if (overlap_tp_prefill_routed_shared) {
    const auto current_stream =
        c10::musa::getCurrentMUSAStream(input_2d.device().index());
    tp_prefill_shared_overlap_state =
        get_tp_prefill_shared_overlap_state(input_2d.device().index());
    CHECK_EQ(musaEventRecord(tp_prefill_shared_overlap_state->input_ready,
                             current_stream.stream()),
             musaSuccess);
    CHECK_EQ(musaStreamWaitEvent(tp_prefill_shared_overlap_state->stream.stream(),
                                 tp_prefill_shared_overlap_state->input_ready,
                                 /*flags=*/0),
             musaSuccess);
    {
      c10::StreamGuard stream_guard(
          tp_prefill_shared_overlap_state->stream.unwrap());
      prefetched_shared_output = shared_experts_(input);
      CHECK_EQ(musaEventRecord(tp_prefill_shared_overlap_state->shared_ready,
                               tp_prefill_shared_overlap_state->stream.stream()),
               musaSuccess);
    }
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_TP_PREFILL_MOE_OVERLAP] routed/shared dual-stream "
           "prefill active";
  }
#if defined(XLLM_MUSA_DEEP_EP)
  bool used_deep_ep = false;
#endif
  bool used_mega_moe = false;
  bool used_grouped_fp4 = false;
  bool used_grouped_fp8 = false;
  bool used_fp8_reference = false;
  const bool use_fp8_selected_expert_mate =
      fp8_experts_loaded() && dsv4_musa_mate_fp8_moe_enabled() &&
      dsv4_musa_fp8_moe_selected_expert_mate_enabled();
  const bool fp8_optimized_requested =
      fp8_experts_loaded() && dsv4_musa_mate_fp8_moe_enabled() &&
      !use_fp8_selected_expert_mate;
  if (use_fp8_selected_expert_mate) {
    CHECK(!dsv4_musa_fp8_moe_reference_enabled())
        << "Selected-expert Mate cannot be combined with the FP8 MoE "
           "reference path.";
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_FP8_MOE_SELECTED_EXPERT] Mate blockwise fallback "
           "requested";
  }
  if (fp8_optimized_requested) {
#if defined(XLLM_MUSA_DEEP_EP)
    if (!input_params.enable_graph && input_2d.size(0) > 1 &&
        !input_params.meta.batch_forward_type.is_decode()) {
      output = forward_deep_ep(
          input_2d, ids_2d, weights_2d, &prefetched_shared_output);
      used_deep_ep = output.defined();
    }
#endif
    // MegaMoE performs EP collectives inside every chunk, so every rank must
    // enter the same AOT (mt32 or mt512) for the same collective epoch.  A
    // previous implementation selected the chunk size from rank-local free
    // memory; under MTP one rank could choose mt32 while another chose mt512
    // and all ranks then waited forever.  Derive the prefill choice only from
    // the common token shape and use the validated mt32 data plane on every
    // rank.  DeepSeek prefill sequence parallelism limits a 2.5K prompt to
    // about 313 local rows, while mt512 was both slower and produced an
    // incorrect 512-token short-prompt result in the controlled A/B.
    const int64_t mega_moe_chunk_tokens = kMegaMoePrefillMaxTokens;
    if (!output.defined() && input_2d.size(0) > mega_moe_chunk_tokens &&
        !::xllm::runtime::musa::is_piecewise_capture_active()) {
      output = torch::empty_like(input_2d);
      for (int64_t start = 0; start < input_2d.size(0);
           start += mega_moe_chunk_tokens) {
        const int64_t chunk_tokens =
            std::min<int64_t>(mega_moe_chunk_tokens, input_2d.size(0) - start);
        auto chunk_output = output.narrow(/*dim=*/0, start, chunk_tokens);
        auto result =
            forward_mega_moe(input_2d.narrow(/*dim=*/0, start, chunk_tokens),
                             ids_2d.narrow(/*dim=*/0, start, chunk_tokens),
                             weights_2d.narrow(/*dim=*/0, start, chunk_tokens),
                             chunk_output,
                             /*initialize_only=*/false,
                             /*allow_async_overlap=*/false);
        if (!result.defined()) {
          output = torch::Tensor();
          break;
        }
      }
      if (output.defined()) {
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MUSA_MEGA_MOE] chunked prefill EP active tokens="
            << input_2d.size(0) << " chunk_tokens=" << mega_moe_chunk_tokens;
      }
    } else if (!output.defined() &&
               ::xllm::runtime::musa::is_piecewise_capture_active()) {
      // MegaMoE stage1/stage2 contain EP communication and rank-arrival waits.
      // Keep their tensor addresses stable but execute them eagerly between
      // graph segments, following SGLang's breakable-graph ordering model.
      ::xllm::runtime::musa::end_piecewise_capture_segment();
      output = forward_mega_moe(input_2d,
                                ids_2d,
                                weights_2d,
                                std::nullopt,
                                /*initialize_only=*/false,
                                /*allow_async_overlap=*/
                                dsv4_musa_moe_decode_overlap_shared_enabled());
      if (output.defined()) {
        auto stable_output = output;
        ::xllm::runtime::musa::register_piecewise_eager_runner(
            [this, input_2d, ids_2d, weights_2d, stable_output]() {
              auto replay_output = forward_mega_moe(
                  input_2d,
                  ids_2d,
                  weights_2d,
                  stable_output,
                  /*initialize_only=*/false,
                  /*allow_async_overlap=*/
                  dsv4_musa_moe_decode_overlap_shared_enabled());
              CHECK(replay_output.defined())
                  << "MegaMoE eager graph runner cannot fall back during "
                     "replay";
              CHECK_EQ(replay_output.data_ptr(), stable_output.data_ptr())
                  << "MegaMoE eager graph runner changed its output address";
            });
      }
      ::xllm::runtime::musa::synchronize_piecewise_capture_eager_work();
      ::xllm::runtime::musa::begin_piecewise_capture_segment();
    } else if (!output.defined()) {
      output = forward_mega_moe(input_2d, ids_2d, weights_2d);
    }
#if defined(XLLM_MUSA_DEEP_EP)
    used_mega_moe = output.defined() && !used_deep_ep;
#else
    used_mega_moe = output.defined();
#endif
  }
  // The current grouped kernel consumes persistent Group-32 FP32 scales.
  // DeepSeek-V4 W4A8 keeps compact Group-128 scales and expands them only in
  // the selected-expert fallback below, so never dispatch the grouped kernel
  // for that representation.
  if (fp4_experts_loaded() && dsv4_musa_grouped_fp4_gemm_enabled() &&
      packed_fp4_scale_group_size_ == 32 &&
      w13_scale_.scalar_type() == torch::kFloat32 &&
      !w13_packed_.device().is_cpu()) {
    const int64_t max_grouped_tokens = dsv4_musa_grouped_fp4_gemm_max_tokens();
    if (max_grouped_tokens <= 0 || input_2d.size(0) <= max_grouped_tokens) {
      if (dsv4_musa_trace_enabled()) {
        LOG(INFO) << "[DSV4_MUSA_TRACE] moe_grouped_fp4_gemm_begin tokens="
                  << input_2d.size(0) << " topk=" << topk_;
      }
      maybe_preformat_flashinfer_fp4_experts();
      const bool use_flashinfer_preformatted =
          flashinfer_fp4_preformatted_ &&
          dsv4_musa_grouped_fp4_gemm_external_backend_enabled();
      kernel::MoeFp4GroupedGemmParams grouped_params;
      grouped_params.input = contiguous_if_needed(input_2d);
      grouped_params.topk_weights =
          weights_2d.scalar_type() == torch::kFloat32
              ? contiguous_if_needed(weights_2d)
              : contiguous_if_needed(weights_2d.to(torch::kFloat32));
      grouped_params.global_expert_ids =
          ids_2d.scalar_type() == torch::kInt32
              ? contiguous_if_needed(ids_2d)
              : contiguous_if_needed(ids_2d.to(torch::kInt32));
      // The grouped kernel localizes global ids in one pass. This replaces the
      // ge/lt/logical_and/where chain formerly launched for every decode layer.
      grouped_params.local_expert_ids = torch::Tensor();
      grouped_params.w13_packed =
          use_flashinfer_preformatted ? w13_flashinfer_packed_ : w13_packed_;
      grouped_params.w13_scale = w13_scale_;
      grouped_params.w13_scale_fp8 = use_flashinfer_preformatted
                                         ? w13_flashinfer_scale_fp8_
                                         : w13_scale_fp8_;
      grouped_params.w2_packed =
          use_flashinfer_preformatted ? w2_flashinfer_packed_ : w2_packed_;
      grouped_params.w2_scale = w2_scale_;
      grouped_params.w2_scale_fp8 = use_flashinfer_preformatted
                                        ? w2_flashinfer_scale_fp8_
                                        : w2_scale_fp8_;
      grouped_params.swiglu_limit = swiglu_limit_;
      grouped_params.num_total_experts = num_total_experts_;
      grouped_params.local_expert_offset = start_expert_id_;
      grouped_params.local_num_experts = num_experts_per_rank_;
      grouped_params.flashinfer_tile_tokens_dim = 8;
      grouped_params.flashinfer_routing_method_type = 4;
      grouped_params.flashinfer_tune_max_num_tokens = 8192;
      grouped_params.flashinfer_weights_preformatted =
          use_flashinfer_preformatted;
      const auto activation_shape = std::vector<int64_t>{
          input_2d.size(0) * topk_, local_intermediate_size_};
      if (!fp4_activation_workspace_.defined() ||
          fp4_activation_workspace_.sizes() != activation_shape ||
          fp4_activation_workspace_.device() != input_2d.device()) {
        fp4_activation_workspace_ = torch::empty(
            activation_shape, input_2d.options().dtype(torch::kFloat32));
      }
      const auto output_shape =
          std::vector<int64_t>{input_2d.size(0), input_2d.size(1)};
      if (!fp4_output_workspace_.defined() ||
          fp4_output_workspace_.sizes() != output_shape ||
          fp4_output_workspace_.device() != input_2d.device() ||
          fp4_output_workspace_.scalar_type() != input_2d.scalar_type()) {
        fp4_output_workspace_ = torch::empty(output_shape, input_2d.options());
      }
      grouped_params.activation_workspace = fp4_activation_workspace_;
      grouped_params.output = fp4_output_workspace_;
      output = kernel::moe_fp4_grouped_gemm(grouped_params);
      used_grouped_fp4 = output.defined();
      if (dsv4_musa_trace_enabled()) {
        LOG(INFO) << "[DSV4_MUSA_TRACE] moe_grouped_fp4_gemm_end";
      }
    } else if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_grouped_fp4_gemm_skip tokens="
                << input_2d.size(0) << " max_tokens=" << max_grouped_tokens;
    }
  }

  torch::Tensor ids_long;
  torch::Tensor local_ids;
  if (!output.defined()) {
    // Fused MUSA gate kernels already return int32 expert ids.  Avoid the
    // redundant int32 -> int64 -> int32 copies: besides wasting two launches,
    // TorchMUSA lowers the conversion through copy_, which is illegal while a
    // graph stream is being captured.
    local_ids = ids_2d.scalar_type() == torch::kInt32
                    ? contiguous_if_needed(ids_2d)
                    : contiguous_if_needed(ids_2d.to(torch::kInt32));
    if (start_expert_id_ != 0 || num_experts_per_rank_ != num_total_experts_) {
      auto valid_mask = local_ids.ge(start_expert_id_)
                            .logical_and(local_ids.lt(start_expert_id_ +
                                                      num_experts_per_rank_));
      local_ids = torch::where(valid_mask,
                               local_ids - start_expert_id_,
                               torch::full_like(local_ids, -1));
    }
  }

  if (!output.defined() && fp8_optimized_requested) {
    if (input_params.meta.batch_forward_type.is_decode()) {
      if (dsv4_musa_tp_fp8_gemv_decode_enabled() &&
          input_2d.size(0) > 0 &&
          input_2d.size(0) <= decode_workspace_tokens_ &&
          ep_pg_ == nullptr && tp_pg_ != nullptr && tp_pg_->world_size() > 1) {
        try {
          const int64_t num_tokens = input_2d.size(0);
          const int64_t num_assignments = num_tokens * topk_;
          output = kernel::musa::deepseek_v4_fp8_moe_gemv_decode(
              contiguous_if_needed(input_2d),
              local_ids,
              contiguous_if_needed(weights_2d),
              w13_fp8_,
              w13_fp8_scale_,
              w2_fp8_,
              w2_fp8_scale_,
              fp8_gemv_activation_workspace_.narrow(
                  /*dim=*/0, /*start=*/0, /*length=*/num_assignments),
              fp8_gemv_routed_output_workspace_.narrow(
                  /*dim=*/0, /*start=*/0, /*length=*/num_assignments),
              fp8_gemv_output_workspace_.narrow(
                  /*dim=*/0, /*start=*/0, /*length=*/num_tokens),
              swiglu_limit_);
          LOG_FIRST_N(INFO, 1)
              << "[DSV4_MUSA_TP_FP8_GEMV] low-token fused expert GEMV "
                 "active max_tokens="
              << decode_workspace_tokens_;
        } catch (const c10::Error& error) {
          LOG(WARNING) << "[DSV4_MUSA_TP_FP8_GEMV] fallback: "
                       << error.what_without_backtrace();
          output = torch::Tensor();
        }
      }
    }
    if (!output.defined() && input_params.meta.batch_forward_type.is_decode()) {
      output = forward_masked_fp8_decode(input_2d, local_ids, weights_2d);
      used_grouped_fp8 = output.defined();
    } else if (output.defined()) {
      used_grouped_fp8 = true;
    }
    const bool allow_tp_grouped_decode =
        dsv4_musa_tp_grouped_fp8_decode_enabled() && ep_pg_ == nullptr &&
        tp_pg_->world_size() > 1 &&
        input_params.meta.batch_forward_type.is_decode();
    if (!output.defined()) {
      output = forward_grouped_fp8(input_2d,
                                   local_ids,
                                   weights_2d,
                                   allow_tp_grouped_decode,
                                   /*padded_assignment_rows=*/0,
                                   /*prequantized_scale=*/{},
                                   output_buffer);
      used_grouped_fp8 = output.defined();
    }
    if (output.defined() && dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_grouped_fp8_gemm_active tokens="
                << input_2d.size(0);
    }
  }

  if (!output.defined() && fp8_experts_loaded() &&
      (dsv4_musa_fp8_moe_reference_enabled() || fp8_optimized_requested)) {
    if (!ids_long.defined()) {
      ids_long = ids_2d.scalar_type() == torch::kInt64
                     ? contiguous_if_needed(ids_2d)
                     : ids_2d.to(torch::kLong);
    }
    output = torch::zeros({input_2d.size(0), input_2d.size(1)},
                          input_2d.options().dtype(torch::kFloat32));
    auto ids_cpu = ids_long.to(torch::kCPU).contiguous();
    std::vector<std::vector<int64_t>> token_indices(num_experts_per_rank_);
    std::vector<std::vector<int64_t>> topk_indices(num_experts_per_rank_);
    for (int64_t token = 0; token < ids_cpu.size(0); ++token) {
      for (int64_t k = 0; k < ids_cpu.size(1); ++k) {
        const int64_t global_expert = ids_cpu.index({token, k}).item<int64_t>();
        if (global_expert < start_expert_id_ ||
            global_expert >= start_expert_id_ + num_experts_per_rank_) {
          continue;
        }
        const int64_t local_expert = global_expert - start_expert_id_;
        token_indices[local_expert].push_back(token);
        topk_indices[local_expert].push_back(k);
      }
    }

    for (int64_t local_expert = 0; local_expert < num_experts_per_rank_;
         ++local_expert) {
      if (token_indices[local_expert].empty()) {
        continue;
      }
      auto index_options =
          torch::TensorOptions().dtype(torch::kLong).device(input_2d.device());
      auto token_idx =
          torch::tensor(token_indices[local_expert], index_options);
      auto topk_idx = torch::tensor(topk_indices[local_expert], index_options);
      auto expert_input = input_2d.index_select(/*dim=*/0, token_idx);
      auto expert_weight =
          weights_2d.index({token_idx, topk_idx}).unsqueeze(-1);
      auto expert_output =
          apply_fp8_expert_reference(expert_input, expert_weight, local_expert);
      output.index_add_(/*dim=*/0, token_idx, expert_output);
    }
    used_fp8_reference = true;
    LOG_FIRST_N(INFO, 8)
        << "[DSV4_MUSA_FP8_MOE_REFERENCE] official-order BF16 expert "
           "path active after optimized backend was unavailable, device="
        << input_2d.device() << " tokens=" << input_2d.size(0);
  }

  if (!output.defined() && dsv4_musa_fused_route_enabled()) {
    kernel::MoeGenIdxParams gen_params;
    gen_params.expert_id = local_ids;
    gen_params.expert_num = num_experts_per_rank_;
    auto route_info = kernel::moe_gen_idx(gen_params);
    auto src_dst = route_info[0];
    auto dst_src = route_info[1];
    auto expert_sizes = route_info[2];
    auto expert_sizes_cpu = expert_sizes.to(torch::kCPU).contiguous();

    const int64_t num_assignments = input_2d.size(0) * topk_;
    auto gemm2_full =
        torch::zeros({num_assignments, input_2d.size(1)}, input_2d.options());
    int64_t offset = 0;
    int64_t routed = 0;
    for (int64_t local_expert = 0; local_expert < num_experts_per_rank_;
         ++local_expert) {
      const int64_t count =
          expert_sizes_cpu.index({local_expert}).item<int32_t>();
      if (count <= 0) {
        continue;
      }
      if (dsv4_musa_trace_enabled()) {
        LOG(INFO) << "[DSV4_MUSA_TRACE] moe_expert_dispatch local_expert="
                  << local_expert << " assignments=" << count;
      }
      auto flat_idx =
          dst_src.slice(/*dim=*/0, /*start=*/offset, /*end=*/offset + count)
              .contiguous();
      auto token_idx = flat_idx.div(topk_, "floor").to(torch::kLong);
      auto expert_input = input_2d.index_select(/*dim=*/0, token_idx);
      auto expert_output = apply_expert(expert_input, local_expert);
      gemm2_full.index_copy_(
          /*dim=*/0, flat_idx.to(torch::kLong), expert_output);
      offset += count;
      routed += count;
    }
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_route_done local_routed=" << routed;
    }

    kernel::MoeCombineResultParams combine_params;
    combine_params.input = gemm2_full;
    combine_params.reduce_weight =
        weights_2d.scalar_type() == torch::kFloat32
            ? contiguous_if_needed(weights_2d)
            : contiguous_if_needed(weights_2d.to(torch::kFloat32));
    combine_params.gather_ids = src_dst;
    combine_params.cusum_token_count = std::nullopt;
    combine_params.start_expert_id = 0;
    combine_params.expert_size = 0;
    combine_params.bias = std::nullopt;
    output = kernel::moe_combine_result(combine_params);
  }

  if (!output.defined()) {
    if (!ids_long.defined()) {
      ids_long = ids_2d.scalar_type() == torch::kInt64
                     ? contiguous_if_needed(ids_2d)
                     : ids_2d.to(torch::kLong);
    }
    output = torch::zeros_like(input_2d);
    auto ids_cpu = ids_long.to(torch::kCPU).contiguous();
    std::vector<std::vector<int64_t>> token_indices(num_experts_per_rank_);
    std::vector<std::vector<int64_t>> topk_indices(num_experts_per_rank_);
    for (int64_t token = 0; token < ids_cpu.size(0); ++token) {
      for (int64_t k = 0; k < ids_cpu.size(1); ++k) {
        const int64_t global_expert = ids_cpu.index({token, k}).item<int64_t>();
        if (global_expert < start_expert_id_ ||
            global_expert >= start_expert_id_ + num_experts_per_rank_) {
          continue;
        }
        const int64_t local_expert = global_expert - start_expert_id_;
        token_indices[local_expert].push_back(token);
        topk_indices[local_expert].push_back(k);
      }
    }
    if (dsv4_musa_trace_enabled()) {
      int64_t routed = 0;
      for (const auto& indices : token_indices) {
        routed += static_cast<int64_t>(indices.size());
      }
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_route_done local_routed=" << routed;
    }

    for (int64_t local_expert = 0; local_expert < num_experts_per_rank_;
         ++local_expert) {
      if (token_indices[local_expert].empty()) {
        continue;
      }
      if (dsv4_musa_trace_enabled()) {
        LOG(INFO) << "[DSV4_MUSA_TRACE] moe_expert_dispatch local_expert="
                  << local_expert
                  << " assignments=" << token_indices[local_expert].size();
      }
      auto index_options =
          torch::TensorOptions().dtype(torch::kLong).device(input_2d.device());
      auto token_idx =
          torch::tensor(token_indices[local_expert], index_options);
      auto topk_idx = torch::tensor(topk_indices[local_expert], index_options);
      auto expert_input = input_2d.index_select(/*dim=*/0, token_idx);
      auto expert_output = apply_expert(expert_input, local_expert);
      auto expert_weight = weights_2d.index({token_idx, topk_idx})
                               .unsqueeze(-1)
                               .to(output.dtype());
      output.index_add_(/*dim=*/0, token_idx, expert_output * expert_weight);
    }
  }

  record_moe_prefill_profile_boundary(
      moe_prefill_profile, 1, profile_device_id);

  const bool needs_ep_allreduce = !used_mega_moe
#if defined(XLLM_MUSA_DEEP_EP)
                                  && !used_deep_ep
#endif
                                  && ep_pg_ != nullptr &&
                                  ep_pg_->world_size() > 1;
  const bool overlap_ep_allreduce =
      needs_ep_allreduce && use_shared_experts &&
      dsv4_musa_moe_overlap_allreduce_shared_enabled();
  c10::intrusive_ptr<c10d::Work> ep_allreduce_work;
  if (needs_ep_allreduce) {
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_ep_allreduce_begin overlap_shared="
                << overlap_ep_allreduce;
    }
    maybe_sync_musa_tensor(output, "moe_ep_allreduce_before");
    if (overlap_ep_allreduce) {
      ep_allreduce_work = ep_pg_->allreduce_async(output);
    } else {
      ep_pg_->allreduce(output);
      maybe_sync_musa_tensor(output, "moe_ep_allreduce_after");
      if (dsv4_musa_trace_enabled()) {
        LOG(INFO) << "[DSV4_MUSA_TRACE] moe_ep_allreduce_end";
      }
    }
  }
  if (!overlap_ep_allreduce) {
    record_moe_prefill_profile_boundary(
        moe_prefill_profile, 2, profile_device_id);
  }

  if (use_shared_experts) {
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_shared_begin";
    }
    auto shared_output = prefetched_shared_output.defined()
                             ? prefetched_shared_output
                             : shared_experts_(input);
    if (tp_prefill_shared_overlap_state != nullptr) {
      const auto current_stream =
          c10::musa::getCurrentMUSAStream(input_2d.device().index());
      CHECK_EQ(musaStreamWaitEvent(
                   current_stream.stream(),
                   tp_prefill_shared_overlap_state->shared_ready,
                   /*flags=*/0),
               musaSuccess);
    }
    trace_dsv4_musa_moe_value(layer_id_, "shared_raw", shared_output);
    // The shared branch above is independent of the routed output.  Establish
    // the pooled-FFI -> current-stream dependency only when both are ready to
    // be combined.
    finish_mega_moe_async(input_2d.device());
    if (ep_allreduce_work) {
      ep_allreduce_work->wait();
      maybe_sync_musa_tensor(output, "moe_ep_allreduce_overlap_after");
      record_moe_prefill_profile_boundary(
          moe_prefill_profile, 2, profile_device_id);
      if (dsv4_musa_trace_enabled()) {
        LOG(INFO) << "[DSV4_MUSA_TRACE] moe_ep_allreduce_end overlap_shared=1";
      }
    }
    trace_dsv4_musa_moe_value(layer_id_, "routed", output);
    if (shared_expert_gate_ && shared_expert_gate_is_loaded_) {
      auto shared_2d = shared_output.reshape_as(output);
      const auto gate_weight = shared_expert_gate_->weight;
      const bool can_fuse_shared_gate =
          dsv4_musa_fused_shared_expert_gate_enabled() &&
          !dsv4_musa_moe_value_trace_enabled(layer_id_) &&
          input_2d.is_contiguous() && shared_2d.is_contiguous() &&
          output.is_contiguous() && gate_weight.is_contiguous() &&
          is_16byte_aligned(input_2d) && is_16byte_aligned(shared_2d) &&
          is_16byte_aligned(output) && is_16byte_aligned(gate_weight) &&
          gate_weight.dim() == 2 && gate_weight.size(0) == 1 &&
          input_2d.sizes() == shared_2d.sizes() &&
          input_2d.sizes() == output.sizes() &&
          input_2d.size(1) == gate_weight.size(1) &&
          input_2d.size(1) % 8 == 0 &&
          input_2d.device() == gate_weight.device() &&
          input_2d.device() == shared_2d.device() &&
          input_2d.device() == output.device() &&
          input_2d.scalar_type() == gate_weight.scalar_type() &&
          input_2d.scalar_type() == shared_2d.scalar_type() &&
          input_2d.scalar_type() == output.scalar_type() &&
          (input_2d.scalar_type() == torch::kBFloat16 ||
           input_2d.scalar_type() == torch::kFloat16);
      if (can_fuse_shared_gate) {
        kernel::DeepseekV4SharedExpertGateParams params;
        params.hidden_states = input_2d;
        params.gate_weight = gate_weight;
        params.shared_output = shared_2d;
        params.routed_output = output;
        output = kernel::deepseek_v4_shared_expert_gate(params);
        shared_output = torch::Tensor();
      } else {
        auto gate = torch::sigmoid(shared_expert_gate_->forward(input));
        shared_output = shared_output * gate;
        trace_dsv4_musa_moe_value(layer_id_, "shared_gated", shared_output);
      }
    }
    if (shared_output.defined()) {
      output.add_(shared_output.reshape_as(output));
    }
    trace_dsv4_musa_moe_value(layer_id_, "combined", output);
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_shared_end";
    }
  } else {
    if (dsv4_musa_disable_shared_expert_enabled()) {
      LOG_FIRST_N(WARNING, 1)
          << "[DSV4_MUSA_SHARED_EXPERT] disabled by diagnostic environment";
    }
    finish_mega_moe_async(input_2d.device());
    trace_dsv4_musa_moe_value(layer_id_, "routed", output);
  }

  if (output_buffer.defined()) {
    CHECK(output_buffer.dim() == 2 && output_buffer.is_contiguous());
    CHECK_GE(output_buffer.size(0), output.size(0));
    CHECK_EQ(output_buffer.size(1), output.size(1));
    auto valid_output = output_buffer.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/output.size(0));
    if (valid_output.data_ptr() != output.data_ptr()) {
      valid_output.copy_(output);
      if (output_buffer.size(0) > output.size(0)) {
        output_buffer
            .narrow(/*dim=*/0,
                    /*start=*/output.size(0),
                    /*length=*/output_buffer.size(0) - output.size(0))
            .zero_();
      }
      output = valid_output;
    }
  }

  // EP1 shards every routed and shared expert's intermediate dimension across
  // the MoE TP group. Both branches above therefore hold partial hidden-state
  // sums. Reduce once after combining them, matching the TP fused-MoE contract
  // while avoiding a second collective for the shared expert.
  const bool needs_tp_allreduce =
      tp_pg_ != nullptr && tp_pg_->world_size() > 1 && !skip_tp_allreduce;
  if (skip_tp_allreduce) {
    CHECK(tp_pg_ != nullptr && tp_pg_->world_size() > 1)
        << "TP all-reduce may only be deferred to a valid TP collective";
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_TP_MOE] deferred TP reduction to SP reduce-scatter";
  }
  if (needs_tp_allreduce) {
    maybe_sync_musa_tensor(output, "moe_tp_allreduce_before");
    bool used_out_of_place_custom_ar = false;
    const int64_t mccl_last_n_layers =
        dsv4_musa_moe_custom_ar_mccl_last_n_layers();
    // Keep the numerical tail guard decode-only.  Prefill already uses the
    // regular process-group path, and routing a multi-token tensor through
    // this branch would add an unrelated TTFT cost.
    const bool is_low_token_output =
        output.dim() == 2 && output.size(0) > 0 &&
        output.size(0) <= decode_workspace_tokens_ &&
        output.size(1) == hidden_size_;
    const bool use_mccl_for_numerical_tail =
        is_low_token_output && mccl_last_n_layers > 0 &&
        n_layers_ > 0 && layer_id_ >= 0 &&
        layer_id_ >= std::max<int64_t>(0, n_layers_ - mccl_last_n_layers);
    if (is_low_token_output &&
        tp_custom_allreduce_output_workspace_.defined() &&
        !use_mccl_for_numerical_tail) {
      auto custom_output_buffer = tp_custom_allreduce_output_workspace_.narrow(
          /*dim=*/0, /*start=*/0, /*length=*/output.size(0));
      auto custom_output = tp_pg_->allreduce_custom(
          output, custom_output_buffer.reshape_as(output));
      if (custom_output.has_value()) {
        output = *custom_output;
        used_out_of_place_custom_ar = true;
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MUSA_MOE_TP_CUSTOM_AR] low-token out-of-place "
               "result active max_tokens="
            << decode_workspace_tokens_;
      }
    }
    if (!used_out_of_place_custom_ar) {
      if (use_mccl_for_numerical_tail) {
        // ProcessGroup::allreduce() probes the custom backend again.  Bypass
        // that probe here so this diagnostic/stability tail really uses MCCL
        // and does not allocate a custom-AR output during graph capture.
        tp_pg_->allreduce_async(output)->wait();
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_MUSA_MOE_TP_MCCL_NUMERICAL_TAIL] layer=" << layer_id_
            << "/" << n_layers_ << " last_n=" << mccl_last_n_layers;
      } else {
        tp_pg_->allreduce(output);
      }
    }
    maybe_sync_musa_tensor(output, "moe_tp_allreduce_after");
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_MUSA_TP_MOE] routed+shared TP AllReduce active world_size="
        << tp_pg_->world_size();
  }

  finish_moe_prefill_profile(
      moe_prefill_profile,
      this,
      profile_device_id,
      input_2d.size(0),
      used_mega_moe || used_grouped_fp4 || used_grouped_fp8
#if defined(XLLM_MUSA_DEEP_EP)
          || used_deep_ep
#endif
  );

  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_forward_end";
  }
  auto reshaped = output.reshape(input.sizes());
  if (dp_moe_gather) {
    reshaped = get_dp_local_slice(reshaped, input_params, *parallel_args_);
  }
  if (used_fp8_reference) {
    reshaped = reshaped.to(hidden_states.scalar_type());
  }
  return reshaped;
}

void DeepseekV4MoEImpl::load_experts(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }
  const int64_t rank = tp_pg_->rank();
  const int64_t world_size = tp_pg_->world_size();

  std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
  bool saw_packed_fp4 = try_load_packed_fp4_experts(
      state_dict, prefixes, "down_proj.", rank, world_size);
  if (!saw_packed_fp4) {
    prefixes = {"w1.", "w3."};
    saw_packed_fp4 = try_load_packed_fp4_experts(
        state_dict, prefixes, "w2.", rank, world_size);
  }
  if (saw_packed_fp4 || packed_fp4_experts_detected_) {
    return;
  }

  std::vector<std::string> fp8_prefixes = {"gate_proj.", "up_proj."};
  bool saw_fp8 = try_load_fp8_experts(
      state_dict, fp8_prefixes, "down_proj.", rank, world_size);
  if (!saw_fp8) {
    fp8_prefixes = {"w1.", "w3."};
    saw_fp8 =
        try_load_fp8_experts(state_dict, fp8_prefixes, "w2.", rank, world_size);
  }
  if (saw_fp8 || fp8_experts_detected_) {
    return;
  }

  ensure_dense_expert_storage();
  prefixes = {"gate_proj.", "up_proj."};
  weight::load_moe_fused_weight(state_dict,
                                prefixes,
                                "weight",
                                rank,
                                world_size,
                                start_expert_id_,
                                num_experts_per_rank_,
                                w1_list_,
                                w3_list_,
                                w13_,
                                w1_is_loaded_,
                                w3_is_loaded_,
                                w13_is_loaded_);
  if (!w13_is_loaded_) {
    prefixes = {"w1.", "w3."};
    weight::load_moe_fused_weight(state_dict,
                                  prefixes,
                                  "weight",
                                  rank,
                                  world_size,
                                  start_expert_id_,
                                  num_experts_per_rank_,
                                  w1_list_,
                                  w3_list_,
                                  w13_,
                                  w1_is_loaded_,
                                  w3_is_loaded_,
                                  w13_is_loaded_);
  }

  weight::load_moe_weight(state_dict,
                          "down_proj.",
                          "weight",
                          /*dim=*/1,
                          rank,
                          world_size,
                          start_expert_id_,
                          num_experts_per_rank_,
                          w2_list_,
                          w2_,
                          w2_is_loaded_);
  if (!w2_is_loaded_) {
    weight::load_moe_weight(state_dict,
                            "w2.",
                            "weight",
                            /*dim=*/1,
                            rank,
                            world_size,
                            start_expert_id_,
                            num_experts_per_rank_,
                            w2_list_,
                            w2_,
                            w2_is_loaded_);
  }
}

void DeepseekV4MoEImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }

  if (n_shared_experts_ > 0) {
    StateDict shared_expert_state =
        state_dict.get_dict_with_prefix("shared_expert.");
    if (shared_expert_state.size() == 0) {
      shared_expert_state = state_dict.get_dict_with_prefix("shared_experts.");
    }
    if (shared_expert_state.size() > 0) {
      if (has_w_style_shared_expert_weights(shared_expert_state)) {
        shared_experts_->load_state_dict(
            shared_expert_state, {"w1.", "w3."}, "w2.");
      } else {
        shared_experts_->load_state_dict(shared_expert_state);
      }
    }
    torch::Tensor weight = state_dict.get_tensor("shared_expert_gate.weight");
    if (!weight.defined()) {
      weight = state_dict.get_tensor("shared_experts_gate.weight");
    }
    if (weight.defined()) {
      weight = weight.reshape({weight.size(0), -1});
      CHECK_EQ(shared_expert_gate_->weight.sizes(), weight.sizes())
          << "shared_expert_gate weight size mismatch.";
      shared_expert_gate_->weight.data().copy_(
          weight.to(shared_expert_gate_->weight.device())
              .to(shared_expert_gate_->weight.dtype()));
      shared_expert_gate_is_loaded_ = true;
    }
  }

  load_experts(state_dict.get_dict_with_prefix("experts."));
  if (dsv4_musa_tp_fp8_gemv_decode_enabled() && fp8_experts_loaded()) {
    fp8_gemv_activation_workspace_ =
        torch::empty(
            {decode_workspace_tokens_ * topk_, w2_fp8_.size(2)}, options_);
    fp8_gemv_routed_output_workspace_ =
        torch::empty(
            {decode_workspace_tokens_ * topk_, hidden_size_}, options_);
    fp8_gemv_output_workspace_ =
        torch::empty({decode_workspace_tokens_, hidden_size_}, options_);
  }
}

}  // namespace layer
}  // namespace xllm
