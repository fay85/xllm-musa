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

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cmath>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "framework/parallel_state/parallel_state.h"
#include "kernels/ops_api.h"

namespace xllm {
namespace layer {
namespace {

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

bool dsv4_musa_trace_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_TRACE");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

constexpr size_t kMoePrefillProfileBoundaryCount = 4;

struct MoePrefillProfileState {
  MoePrefillProfileState() {
    for (auto& event : events) {
      const musaError_t status = musaEventCreateWithFlags(&event, musaEventDefault);
      CHECK_EQ(status, musaSuccess)
          << "Failed to create DeepSeek-V4 MoE prefill profile event: "
          << musaGetErrorString(status);
    }
  }

  std::array<musaEvent_t, kMoePrefillProfileBoundaryCount> events{};
};

bool dsv4_musa_moe_prefill_profile_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_DSV4_MUSA_PROFILE_MOE_PREFILL");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
  }();
  return enabled;
}

MoePrefillProfileState* begin_moe_prefill_profile(
    const void* module,
    const torch::Tensor& hidden_states) {
  if (!dsv4_musa_moe_prefill_profile_enabled() ||
      !hidden_states.defined() || hidden_states.device().is_cpu() ||
      hidden_states.size(0) <= 1) {
    return nullptr;
  }
  thread_local auto* states = new std::unordered_map<
      const void*, std::unique_ptr<MoePrefillProfileState>>();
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
            << " grouped=" << grouped
            << " routed_ms=" << elapsed_ms(0, 1)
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

void maybe_sync_musa_tensor(const torch::Tensor& tensor, const char* stage) {
  if (!dsv4_musa_moe_allreduce_sync_enabled() || !tensor.defined() ||
      tensor.device().is_cpu()) {
    return;
  }
  c10::musa::MUSAGuard device_guard(tensor.device().index());
  const musaError_t status = musaDeviceSynchronize();
  CHECK_EQ(status, musaSuccess)
      << "DeepSeek-V4 MUSA MoE sync failed at " << stage << ": "
      << musaGetErrorString(status);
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
    const char* env =
        std::getenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS");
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
  auto output = torch::empty({input.size(0), input.size(1) / 2}, input.options());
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

torch::Tensor byte_view_if_one_byte_dtype(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.element_size() != 1) {
    return torch::Tensor();
  }
  return tensor.contiguous().view(torch::kUInt8).contiguous();
}

torch::Tensor unpack_fp4_weight_torch(const torch::Tensor& packed,
                                      const torch::Tensor& scale,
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

  auto table = torch::tensor({0.0f,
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
                             torch::TensorOptions()
                                 .dtype(torch::kFloat32)
                                 .device(packed.device()));
  auto low_values = table.index_select(/*dim=*/0, low.to(torch::kLong).view({-1}))
                        .view(low.sizes());
  auto high_values =
      table.index_select(/*dim=*/0, high.to(torch::kLong).view({-1}))
          .view(high.sizes());
  auto values =
      torch::stack({low_values, high_values}, /*dim=*/-1).flatten(/*start_dim=*/1);
  auto expanded_scale =
      scale.to(torch::kFloat32).unsqueeze(-1).repeat({1, 1, 32}).flatten(1);
  return (values * expanded_scale).to(dtype).contiguous();
}

torch::Tensor unpack_fp4_weight(const torch::Tensor& packed,
                                const torch::Tensor& scale,
                                torch::ScalarType dtype) {
  CHECK(is_packed_fp4_weight(packed, packed.size(0), packed.size(1) * 2))
      << "DeepseekV4 FP4 expert weight expects packed int8 [out, in/2].";
  CHECK(is_fp4_scale(scale, packed.size(0), packed.size(1) * 2))
      << "DeepseekV4 FP4 expert scale expects [out, in/32].";
  if (!dsv4_musa_fused_fp4_unpack_enabled() || packed.device().is_cpu()) {
    return unpack_fp4_weight_torch(packed, scale, dtype);
  }

  kernel::Fp4DequantizeParams params;
  params.packed = packed;
  params.scale = scale.to(torch::kFloat32);
  params.output_dtype = dtype;
  return kernel::fp4_dequantize(params).contiguous();
}

}  // namespace

DeepseekV4MoEImpl::DeepseekV4MoEImpl(const ModelArgs& model_args,
                                     const QuantArgs& quant_args,
                                     const ParallelArgs& parallel_args,
                                     const torch::TensorOptions& options)
    : num_total_experts_(model_args.n_routed_experts()),
      topk_(model_args.n_activated_experts() > 0
                ? model_args.n_activated_experts()
                : model_args.num_experts_per_tok()),
      hidden_size_(model_args.hidden_size()),
      intermediate_size_(model_args.moe_intermediate_size() > 0
                             ? model_args.moe_intermediate_size()
                             : model_args.intermediate_size()),
      n_shared_experts_(model_args.n_shared_experts()),
      swiglu_limit_(static_cast<double>(model_args.swiglu_limit())),
      hidden_act_(model_args.hidden_act()),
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

  if (quant_args.quant_method() != "" || !quant_args.quant_descs().empty()) {
    VLOG(1) << "DeepseekV4MoE MUSA uses packed FP4/E8M0 expert weights. "
               "Grouped prefill converts active experts and activations to "
               "blockwise FP8 and runs Mate MP31 grouped GEMM; small-token "
               "decode keeps the internal FP4 kernel.";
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
                                 swiglu_limit_));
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

void DeepseekV4MoEImpl::ensure_packed_fp4_expert_storage() {
  const auto packed_options = options_.dtype(torch::kInt8);
  const auto scale_options = options_.dtype(torch::kFloat32);
  if (!w13_packed_.defined()) {
    w13_packed_ = register_parameter(
        "w13_packed",
        torch::empty({num_experts_per_rank_,
                      local_intermediate_size_ * 2,
                      hidden_size_ / 2},
                     packed_options),
        /*requires_grad=*/false);
  }
  if (!w13_scale_.defined()) {
    w13_scale_ = register_parameter(
        "w13_scale",
        torch::empty({num_experts_per_rank_,
                      local_intermediate_size_ * 2,
                      hidden_size_ / 32},
                     scale_options),
        /*requires_grad=*/false);
  }
  if (!w2_packed_.defined()) {
    w2_packed_ = register_parameter(
        "w2_packed",
        torch::empty({num_experts_per_rank_,
                      hidden_size_,
                      local_intermediate_size_ / 2},
                     packed_options),
        /*requires_grad=*/false);
  }
  if (!w2_scale_.defined()) {
    w2_scale_ = register_parameter(
        "w2_scale",
        torch::empty({num_experts_per_rank_,
                      hidden_size_,
                      local_intermediate_size_ / 32},
                     scale_options),
        /*requires_grad=*/false);
  }
}

void DeepseekV4MoEImpl::maybe_preformat_flashinfer_fp4_experts() {
  if (flashinfer_fp4_preformatted_ ||
      !dsv4_musa_grouped_fp4_gemm_enabled() ||
      !dsv4_musa_grouped_fp4_gemm_external_backend_enabled() ||
      !dsv4_musa_flashinfer_fp4_preformat_enabled() ||
      !fp4_experts_loaded() || !w13_scale_fp8_.defined() ||
      !w2_scale_fp8_.defined()) {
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
        auto scale = state_dict.get_sharded_tensor(
            expert_prefix + w13_prefixes[0] + "scale", 0, rank, world_size);
        CHECK(is_fp4_scale(scale, local_intermediate_size_, hidden_size_))
            << "DeepseekV4 packed FP4 w1 scale size mismatch for "
            << state_dict.prefix() << expert_prefix << w13_prefixes[0];
        w1_packed_list_[idx] = w1.contiguous();
        w1_scale_list_[idx] = scale.to(torch::kFloat32).contiguous();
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
        auto scale = state_dict.get_sharded_tensor(
            expert_prefix + w13_prefixes[1] + "scale", 0, rank, world_size);
        CHECK(is_fp4_scale(scale, local_intermediate_size_, hidden_size_))
            << "DeepseekV4 packed FP4 w3 scale size mismatch for "
            << state_dict.prefix() << expert_prefix << w13_prefixes[1];
        w3_packed_list_[idx] = w3.contiguous();
        w3_scale_list_[idx] = scale.to(torch::kFloat32).contiguous();
        w3_scale_fp8_list_[idx] = byte_view_if_one_byte_dtype(scale);
        packed_fp4_experts_detected_ = true;
        saw_packed_tensor = true;
      }
    }
    if (!w2_packed_list_[idx].defined()) {
      auto w2 = state_dict.get_sharded_tensor(
          expert_prefix + w2_prefix + "weight", 1, rank, world_size);
      if (w2.defined()) {
        if (!is_packed_fp4_weight(
                w2, hidden_size_, local_intermediate_size_)) {
          return false;
        }
        auto scale = state_dict.get_sharded_tensor(
            expert_prefix + w2_prefix + "scale", 1, rank, world_size);
        CHECK(is_fp4_scale(scale, hidden_size_, local_intermediate_size_))
            << "DeepseekV4 packed FP4 w2 scale size mismatch for "
            << state_dict.prefix() << expert_prefix << w2_prefix;
        w2_packed_list_[idx] = w2.contiguous();
        w2_scale_list_[idx] = scale.to(torch::kFloat32).contiguous();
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
    w13_packed_.copy_(torch::stack(packed_vec).to(w13_packed_.device()));
    w13_scale_.copy_(torch::stack(scale_vec).to(w13_scale_.device()));
    if (all_tensors_defined(w1_scale_fp8_list_) &&
        all_tensors_defined(w3_scale_fp8_list_)) {
      std::vector<torch::Tensor> scale_fp8_vec;
      scale_fp8_vec.reserve(num_experts_per_rank_);
      for (int64_t idx = 0; idx < num_experts_per_rank_; ++idx) {
        scale_fp8_vec.push_back(torch::cat(
            {w1_scale_fp8_list_[idx], w3_scale_fp8_list_[idx]}, 0));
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
    ensure_packed_fp4_expert_storage();
    w2_packed_.copy_(torch::stack(w2_packed_list_).to(w2_packed_.device()));
    w2_scale_.copy_(torch::stack(w2_scale_list_).to(w2_scale_.device()));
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

torch::Tensor DeepseekV4MoEImpl::apply_expert(const torch::Tensor& input,
                                              int64_t local_expert_id) const {
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_apply_expert_begin local_expert="
              << local_expert_id << " tokens=" << input.size(0)
              << " fp4=" << fp4_experts_loaded();
  }
  torch::Tensor w13;
  torch::Tensor w2;
  if (fp4_experts_loaded()) {
    auto w13_packed = w13_packed_.select(/*dim=*/0, local_expert_id);
    auto w13_scale = w13_scale_.select(/*dim=*/0, local_expert_id);
    w13 = unpack_fp4_weight(w13_packed, w13_scale, input.scalar_type());
    w2 = unpack_fp4_weight(
        w2_packed_.select(/*dim=*/0, local_expert_id),
        w2_scale_.select(/*dim=*/0, local_expert_id),
        input.scalar_type());
  } else {
    w13 = w13_.select(/*dim=*/0, local_expert_id);
    w2 = w2_.select(/*dim=*/0, local_expert_id);
  }
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_apply_expert_weights_ready "
              << "local_expert=" << local_expert_id;
  }
  auto gate_up = torch::matmul(input, w13.transpose(0, 1)).to(torch::kFloat32);
  auto activated = swiglu(gate_up, swiglu_limit_, input.scalar_type());
  auto output = torch::matmul(activated, w2.transpose(0, 1));
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_apply_expert_end local_expert="
              << local_expert_id << " output=" << output.sizes();
  }
  return output;
}

torch::Tensor DeepseekV4MoEImpl::forward_with_selected_experts(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_weights,
    const torch::Tensor& topk_ids,
    const ModelInputParams& input_params) {
  (void)input_params;
  CHECK((w13_is_loaded_ && w2_is_loaded_) || fp4_experts_loaded())
      << "DeepseekV4MoE expert weights must be loaded before forward.";

  auto input = hidden_states;
  auto input_2d = input.reshape({-1, input.size(-1)});
  auto weights_2d = topk_weights.reshape({-1, topk_});
  auto ids_2d = topk_ids.reshape({-1, topk_});
  auto* moe_prefill_profile = begin_moe_prefill_profile(this, input_2d);
  const int32_t profile_device_id = input_2d.device().index();
  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_forward_begin tokens="
              << input_2d.size(0) << " hidden=" << input_2d.size(1)
              << " topk=" << topk_ << " local_experts="
              << num_experts_per_rank_ << " start_expert="
              << start_expert_id_ << " fp4=" << fp4_experts_loaded();
  }
  CHECK_EQ(weights_2d.size(0), input_2d.size(0))
      << "DeepseekV4MoE topk_weights token count mismatch.";
  CHECK_EQ(ids_2d.size(0), input_2d.size(0))
      << "DeepseekV4MoE topk_ids token count mismatch.";

  torch::Tensor output;
  bool used_grouped_fp4 = false;
  if (fp4_experts_loaded() && dsv4_musa_grouped_fp4_gemm_enabled()) {
    const int64_t max_grouped_tokens =
        dsv4_musa_grouped_fp4_gemm_max_tokens();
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
      grouped_params.input = input_2d.contiguous();
      grouped_params.topk_weights =
          weights_2d.scalar_type() == torch::kFloat32
              ? weights_2d.contiguous()
              : weights_2d.to(torch::kFloat32).contiguous();
      grouped_params.global_expert_ids =
          ids_2d.scalar_type() == torch::kInt32
              ? ids_2d.contiguous()
              : ids_2d.to(torch::kInt32).contiguous();
      // The grouped kernel localizes global ids in one pass. This replaces the
      // ge/lt/logical_and/where chain formerly launched for every decode layer.
      grouped_params.local_expert_ids = torch::Tensor();
      grouped_params.w13_packed = use_flashinfer_preformatted
                                       ? w13_flashinfer_packed_
                                       : w13_packed_;
      grouped_params.w13_scale = w13_scale_;
      grouped_params.w13_scale_fp8 = use_flashinfer_preformatted
                                          ? w13_flashinfer_scale_fp8_
                                          : w13_scale_fp8_;
      grouped_params.w2_packed = use_flashinfer_preformatted
                                      ? w2_flashinfer_packed_
                                      : w2_packed_;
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
      if (input_params.enable_graph) {
        CHECK(fp4_local_expert_ids_workspace_.defined());
        CHECK_EQ(fp4_local_expert_ids_workspace_.size(0), input_2d.size(0));
        grouped_params.localized_expert_ids_workspace =
            fp4_local_expert_ids_workspace_;
      }
      const auto activation_shape =
          std::vector<int64_t>{input_2d.size(0) * topk_,
                               local_intermediate_size_};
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
    ids_long = ids_2d.to(torch::kLong);
    local_ids = ids_long.to(torch::kInt32).contiguous();
    auto valid_mask =
        local_ids.ge(start_expert_id_)
            .logical_and(
                local_ids.lt(start_expert_id_ + num_experts_per_rank_));
    local_ids = torch::where(valid_mask,
                             local_ids - start_expert_id_,
                             torch::full_like(local_ids, -1));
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
    combine_params.reduce_weight = weights_2d.to(torch::kFloat32).contiguous();
    combine_params.gather_ids = src_dst;
    combine_params.cusum_token_count = std::nullopt;
    combine_params.start_expert_id = 0;
    combine_params.expert_size = 0;
    combine_params.bias = std::nullopt;
    output = kernel::moe_combine_result(combine_params);
  }

  if (!output.defined()) {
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
      auto token_idx = torch::tensor(token_indices[local_expert], index_options);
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

  if (ep_pg_ != nullptr && ep_pg_->world_size() > 1) {
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_ep_allreduce_begin";
    }
    maybe_sync_musa_tensor(output, "moe_ep_allreduce_before");
    ep_pg_->allreduce(output);
    maybe_sync_musa_tensor(output, "moe_ep_allreduce_after");
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_ep_allreduce_end";
    }
  }
  record_moe_prefill_profile_boundary(
      moe_prefill_profile, 2, profile_device_id);

  if (shared_experts_) {
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_shared_begin";
    }
    auto shared_output = shared_experts_(input);
    if (shared_expert_gate_ && shared_expert_gate_is_loaded_) {
      auto gate = torch::sigmoid(shared_expert_gate_->forward(input));
      shared_output = shared_output * gate;
    }
    output.add_(shared_output.reshape_as(output));
    if (dsv4_musa_trace_enabled()) {
      LOG(INFO) << "[DSV4_MUSA_TRACE] moe_shared_end";
    }
  }

  finish_moe_prefill_profile(moe_prefill_profile,
                             this,
                             profile_device_id,
                             input_2d.size(0),
                             used_grouped_fp4);

  if (dsv4_musa_trace_enabled()) {
    LOG(INFO) << "[DSV4_MUSA_TRACE] moe_forward_end";
  }
  return output.reshape(hidden_states.sizes());
}

void DeepseekV4MoEImpl::prepare_graph_workspace(int64_t max_tokens) {
  CHECK_GT(max_tokens, 0);
  const std::vector<int64_t> activation_shape = {
      max_tokens * topk_, local_intermediate_size_};
  if (!fp4_activation_workspace_.defined() ||
      fp4_activation_workspace_.sizes().vec() != activation_shape ||
      fp4_activation_workspace_.device() != options_.device()) {
    fp4_activation_workspace_ =
        torch::empty(activation_shape, options_.dtype(torch::kFloat32));
  }

  const std::vector<int64_t> output_shape = {max_tokens, hidden_size_};
  if (!fp4_output_workspace_.defined() ||
      fp4_output_workspace_.sizes().vec() != output_shape ||
      fp4_output_workspace_.device() != options_.device() ||
      fp4_output_workspace_.scalar_type() !=
          options_.dtype().toScalarType()) {
    fp4_output_workspace_ = torch::empty(output_shape, options_);
  }

  const std::vector<int64_t> local_ids_shape = {max_tokens, topk_};
  if (!fp4_local_expert_ids_workspace_.defined() ||
      fp4_local_expert_ids_workspace_.sizes().vec() != local_ids_shape ||
      fp4_local_expert_ids_workspace_.device() != options_.device()) {
    fp4_local_expert_ids_workspace_ =
        torch::empty(local_ids_shape, options_.dtype(torch::kInt32));
  }
}

void DeepseekV4MoEImpl::load_experts(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }
  const int64_t rank = tp_pg_->rank();
  const int64_t world_size = tp_pg_->world_size();

  std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
  bool saw_packed_fp4 =
      try_load_packed_fp4_experts(state_dict,
                                  prefixes,
                                  "down_proj.",
                                  rank,
                                  world_size);
  if (!saw_packed_fp4) {
    prefixes = {"w1.", "w3."};
    saw_packed_fp4 =
        try_load_packed_fp4_experts(state_dict, prefixes, "w2.", rank, world_size);
  }
  if (saw_packed_fp4 || packed_fp4_experts_detected_) {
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
}

}  // namespace layer
}  // namespace xllm
