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

#include "layers/musa/qwen3_5_fused_moe.h"
#include "core/framework/parallel_state/parallel_state.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <tuple>

#include "kernels/musa/musa_ops_api.h"

namespace xllm::kernel::musa {
void trace_qwen4_stage(const void*, const torch::Tensor&, int);
void record_qwen4_route(const void*,
                        const torch::Tensor&,
                        const torch::Tensor&,
                        const torch::Tensor&,
                        const torch::Tensor&,
                        const torch::Tensor&,
                        const torch::Tensor&,
                        const torch::Tensor&);
std::pair<torch::Tensor, torch::Tensor> qwen4_moe_router_and_shared_gate_bf16(
    const torch::Tensor& hidden_states,
    const torch::Tensor& router_weight,
    const torch::Tensor& shared_gate_weight);
torch::Tensor qwen4_moe_shared_mlp_add_routed_bf16(
    const torch::Tensor& hidden_states,
    const torch::Tensor& w13_shared,
    const torch::Tensor& w2_shared,
    const torch::Tensor& routed_output,
    const torch::Tensor& sgate_sigmoid);
torch::Tensor qwen4_moe_shared_mlp_route_combine_bf16(
    const torch::Tensor& hidden_states,
    const torch::Tensor& w13_shared,
    const torch::Tensor& w2_shared,
    const torch::Tensor& routed_per_route,
    int64_t topk,
    const torch::Tensor& sgate_sigmoid);
torch::Tensor qwen4_moe_swiglu_from_merged_bf16(
    const torch::Tensor& merged,
    int64_t gate_offset,
    int64_t inter);
torch::Tensor qwen4_moe_combine_gated_shared_and_routed_bf16(
    const torch::Tensor& shared_down,
    const torch::Tensor& merged,
    const torch::Tensor& routed_per_route,
    int64_t sgate_col,
    int64_t topk);
}  // namespace xllm::kernel::musa

#include "util/env_var.h"

namespace xllm {
namespace layer {
namespace {

torch::Tensor get_tensor_with_weight_suffix(const StateDict& state_dict,
                                            const std::string& name) {
  auto tensor = state_dict.get_tensor(name);
  if (!tensor.defined()) {
    tensor = state_dict.get_tensor(name + ".weight");
  }
  return tensor;
}

void check_fp8_weight_dtype(const torch::Tensor& weight,
                            const std::string& name) {
  if (!weight.defined()) {
    return;
  }
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn)
      << "Qwen3.5 MUSA MoE supports only float8_e4m3fn weights; " << name
      << " has dtype " << weight.scalar_type();
}

void check_expert_fp8_weight_dtypes(const StateDict& state_dict,
                                    int64_t start_expert_id,
                                    int64_t num_experts) {
  for (int64_t index = 0; index < num_experts; ++index) {
    const std::string prefix = std::to_string(start_expert_id + index) + ".";
    check_fp8_weight_dtype(state_dict.get_tensor(prefix + "gate_proj.weight"),
                           prefix + "gate_proj.weight");
    check_fp8_weight_dtype(state_dict.get_tensor(prefix + "up_proj.weight"),
                           prefix + "up_proj.weight");
    check_fp8_weight_dtype(state_dict.get_tensor(prefix + "down_proj.weight"),
                           prefix + "down_proj.weight");
  }
}

constexpr int64_t kMaxChunkTokens = 1024;
// Compact FP8 prefill path for large batches. Compact routing does not
// allocate the [experts, max_m, hidden]
// masked-GEMM buffer, so this size is safe for the 20k-token target while
// avoiding one route/quantize/GEMM/synchronize sequence per 1k tokens.
constexpr int64_t kMaxCompactPrefillTokens = 16384;
constexpr int64_t kMaxAlignedRaggedFp8PrefillTokens = 512;
// The BF16 compact path has no activation-quantization buffers and can process
// the complete long-context prefill in one routed batch and avoids
// repeating routing per layer.
constexpr int64_t kMaxCompactBf16PrefillTokens = 65536;
constexpr int64_t kMaxMoeTopkTokens = 2048;
constexpr int64_t kMaskedGemmMAlignment = 256;
constexpr int64_t kCompactBf16MAlignment = 128;
constexpr int64_t kRaggedDecodeAlignment = 128;
// Fused FP8 AOT artifacts are validated for fixed token batches 1 through 8.
constexpr int64_t kMaxFusedMoeAotDecodeTokens = 8;
// Mate Ragged changes the FP8 GEMM accumulation layout. B=1 passes the model
// correctness gate and captures the long-ISL decode win; B>1 remains on the
// established contiguous path until a wider ragged decode path is ready.
constexpr int64_t kMaxRaggedDecodeTokens = 1;
constexpr int64_t kMaxRaggedBf16DecodeTokens = 32;
// Separate large-token MoE reduction from the small-token path.
// The fused combine kernel amortizes launch cost on prefill-sized batches;
// eager Torch reduction is faster for decode-sized batches.
constexpr int64_t kFusedCombineMinTokens = 128;
constexpr int64_t kContiguousBf16PrefillMinTokens = 4096;

int64_t fused_moe_min_tokens() {
  static const int64_t min_tokens =
      std::clamp(util::get_int_env("XLLM_MUSA_FUSED_MOE_MIN_TOKENS",
                                   kFusedCombineMinTokens),
                 int64_t{1},
                 kMaxChunkTokens);
  return min_tokens;
}

bool use_fused_moe_preprocess(int64_t num_tokens) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_FUSED_MOE_PREPROCESS", true);
  return enabled && num_tokens >= fused_moe_min_tokens();
}

bool use_contiguous_bf16_prefill_gemm(int64_t num_tokens) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_CONTIGUOUS_BF16_PREFILL_GEMM", false);
  return enabled && num_tokens >= kContiguousBf16PrefillMinTokens;
}

bool use_contiguous_fp8_moe_prefill() {
  // Low-occupancy prefills use the aligned Ragged path below. Contiguous FP8
  // remains the high-throughput path once each expert receives enough rows.
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_CONTIGUOUS_FP8_MOE_PREFILL", true);
  return enabled;
}

bool use_aligned_ragged_fp8_moe_prefill(int64_t num_tokens) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_ALIGNED_RAGGED_FP8_MOE_PREFILL", true);
  static const int64_t max_tokens = std::clamp(
      util::get_int_env("XLLM_MUSA_ALIGNED_RAGGED_FP8_MOE_PREFILL_MAX_TOKENS",
                        kMaxAlignedRaggedFp8PrefillTokens),
      int64_t{1}, kMaxCompactPrefillTokens);
  return enabled && num_tokens <= max_tokens;
}

bool use_fp8_moe_gemv_decode(int64_t num_tokens,
                             bool is_decode,
                             int64_t topk,
                             int64_t hidden_size,
                             int64_t intermediate_size,
                             bool default_enabled) {
  const bool enabled =
      util::get_bool_env("XLLM_MUSA_FP8_MOE_GEMV_DECODE", default_enabled);
  static const int64_t max_tokens = std::clamp(
      util::get_int_env("XLLM_MUSA_FP8_MOE_GEMV_DECODE_MAX_TOKENS",
                        int64_t{24}),
      int64_t{1}, int64_t{32});
  return enabled && is_decode && num_tokens >= 1 && num_tokens <= max_tokens &&
         topk >= 1 && topk <= 8 && (hidden_size % 128 == 0) &&
         (intermediate_size % 128 == 0);
}

bool use_ragged_moe_decode(int64_t num_tokens, bool is_decode) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_RAGGED_MOE_DECODE", false);
  static const int64_t max_tokens = std::clamp(
      util::get_int_env("XLLM_MUSA_RAGGED_MOE_DECODE_MAX_TOKENS",
                        kMaxFusedMoeAotDecodeTokens),
      int64_t{1}, kMaxCompactPrefillTokens);
  return enabled && is_decode && num_tokens <= max_tokens;
}

bool use_ragged_bf16_moe(int64_t num_tokens, bool is_decode) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_RAGGED_BF16_MOE_DECODE", true);
  return enabled && is_decode && num_tokens <= kMaxRaggedBf16DecodeTokens;
}

bool use_bf16_moe_decode_token_loop(int64_t num_tokens, bool is_decode) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_BF16_MOE_DECODE_TOKEN_LOOP", false);
  return enabled && is_decode && num_tokens > 1;
}

bool use_fused_moe_aot(int64_t num_tokens,
                       bool is_decode,
                       bool default_enabled = true) {
  const bool enabled =
      util::get_bool_env("XLLM_MUSA_FUSED_MOE_AOT", default_enabled);
  if (!enabled || !is_decode) {
    return false;
  }
  if (xllm::kernel::musa::fused_moe_aot_available(num_tokens)) {
    return true;
  }
  LOG_FIRST_N(WARNING, 1)
      << "MUSA fused MoE AOT artifacts are unavailable for decode batch "
      << num_tokens << "; using the contiguous fallback.";
  return false;
}

bool use_chunked_fused_moe_aot(int64_t num_tokens,
                               bool is_decode,
                               bool default_enabled = true) {
  const bool enabled =
      util::get_bool_env("XLLM_MUSA_FUSED_MOE_AOT", default_enabled);
  if (!enabled || !is_decode || num_tokens <= kMaxFusedMoeAotDecodeTokens) {
    return false;
  }
  for (int64_t start = 0; start < num_tokens;
       start += kMaxFusedMoeAotDecodeTokens) {
    const int64_t chunk_tokens =
        std::min(kMaxFusedMoeAotDecodeTokens, num_tokens - start);
    if (!xllm::kernel::musa::fused_moe_aot_available(chunk_tokens)) {
      return false;
    }
  }
  return true;
}

bool use_bf16_fused_moe_aot(int64_t num_tokens, bool is_decode) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_FUSED_MOE_BF16_AOT", true);
  if (!enabled || !is_decode) {
    return false;
  }
  if (xllm::kernel::musa::fused_moe_bf16_aot_available(num_tokens)) {
    return true;
  }
  LOG_FIRST_N(WARNING, 1)
      << "MUSA BF16 fused MoE AOT artifacts are unavailable for decode batch "
      << num_tokens << "; using the Ragged fallback.";
  return false;
}

bool use_moe_topk(int64_t num_tokens,
                  const torch::Tensor& router_logits,
                  int64_t num_experts,
                  int64_t topk,
                  bool qwen4_prefill = false) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_FUSED_MOE_TOPK_SMALL", true);
  // A packed Qwen4 prefill can cross 2048 rows with no change to the
  // individual prompts. Keep the same BF16 tie-break at the eighth expert
  // when writing a prefix that later requests will reuse.
  static const int64_t configured_max = util::get_int_env(
      "XLLM_MUSA_FUSED_MOE_TOPK_MAX_TOKENS", kMaxCompactPrefillTokens);
  const int64_t max_tokens = std::clamp(
      configured_max,
      int64_t{1},
      qwen4_prefill ? kMaxCompactPrefillTokens : kMaxMoeTopkTokens);
  const bool shape_supported =
      num_tokens <= max_tokens && num_experts == 256 && topk == 8 &&
      router_logits.scalar_type() == torch::kBFloat16 &&
      router_logits.is_contiguous();
  if (!enabled || !shape_supported) {
    return false;
  }
  if (xllm::kernel::musa::moe_topk_softmax_available()) {
    return true;
  }
  LOG_FIRST_N(WARNING, 1)
      << "MUSA top-k artifact is unavailable; using Torch top-k.";
  return false;
}

bool is_16byte_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % 16 == 0;
}

bool use_fused_shared_expert_gate(const torch::Tensor& shared_output,
                                  const torch::Tensor& hidden_states,
                                  const torch::Tensor& gate_weight) {
  if (!shared_output.defined() || !hidden_states.defined() ||
      !gate_weight.defined()) {
    return false;
  }

  const torch::ScalarType dtype = shared_output.scalar_type();
  return shared_output.dim() == 2 && hidden_states.dim() == 2 &&
         shared_output.sizes() == hidden_states.sizes() &&
         gate_weight.dim() == 2 && gate_weight.size(0) == 1 &&
         gate_weight.size(1) == hidden_states.size(1) &&
         dtype == hidden_states.scalar_type() &&
         dtype == gate_weight.scalar_type() &&
         (dtype == torch::kFloat16 || dtype == torch::kBFloat16) &&
         shared_output.device() == hidden_states.device() &&
         shared_output.device() == gate_weight.device() &&
         shared_output.is_contiguous() && hidden_states.is_contiguous() &&
         gate_weight.is_contiguous() && hidden_states.size(1) % 8 == 0 &&
         is_16byte_aligned(shared_output) && is_16byte_aligned(hidden_states) &&
         is_16byte_aligned(gate_weight);
}

}  // namespace

Qwen3_5FusedMoEImpl::Qwen3_5FusedMoEImpl(const ModelArgs& model_args,
                                         const FusedMoEArgs& moe_args,
                                         const QuantArgs& quant_args,
                                         const ParallelArgs& parallel_args,
                                         const torch::TensorOptions& options)
    : num_experts_(model_args.n_routed_experts()),
      topk_(model_args.num_experts_per_tok()),
      hidden_size_(model_args.hidden_size()),
      intermediate_size_(model_args.moe_intermediate_size()),
      use_fp8_(quant_args.quant_method() == kQuantMethodFp8),
      is_qwen4_moe_(model_args.model_type() == "qwen4_moe" ||
                    model_args.model_type() == "qwen4_moe_text" ||
                    model_args.model_type() == "qwen4_moe_mtp"),
      use_contiguous_bf16_moe_(
          !use_fp8_ &&
          util::get_bool_env("XLLM_MUSA_CONTIGUOUS_BF16_MOE", true)),
      use_contiguous_fp8_moe_(
          use_fp8_ && util::get_bool_env("XLLM_MUSA_CONTIGUOUS_FP8_MOE", true)),
      options_(options),
      tp_pg_(parallel_args.tp_group_) {
  CHECK(quant_args.quant_method().empty() ||
        quant_args.quant_method() == kQuantMethodFp8)
      << "Qwen3.5 MUSA MoE supports BF16 or blockwise FP8 only; got "
      << quant_args.quant_method();
  CHECK(moe_args.is_gated)
      << "Qwen3.5 MUSA MoE requires gated (SwiGLU) experts.";
  CHECK_GT(num_experts_, 0);
  CHECK_GT(topk_, 0);
  CHECK_LE(topk_, num_experts_);
  CHECK(tp_pg_ != nullptr)
      << "Qwen3.5 MUSA MoE requires a tensor-parallel process group.";
  world_size_ = tp_pg_->world_size();
  rank_ = tp_pg_->rank();
  CHECK_GE(world_size_, 1);
  CHECK_EQ(intermediate_size_ % world_size_, 0)
      << "Qwen3.5 MUSA MoE intermediate size must be divisible by TP world size.";
  intermediate_size_ /= world_size_;
  CHECK_EQ(parallel_args.ep_size(), 1)
      << "Qwen3.5 MUSA MoE currently supports EP1 only.";
  CHECK_EQ(hidden_size_ % 128, 0)
      << "Qwen3.5 MUSA MoE hidden size must be divisible by 128.";
  CHECK_EQ(intermediate_size_ % 128, 0)
      << "Qwen3.5 MUSA MoE sharded intermediate size must be divisible by 128.";

  num_experts_per_rank_ = num_experts_;
  start_expert_id_ = 0;

  gate_ = register_module(
      "gate",
      ReplicatedLinear(
          hidden_size_, num_experts_, /*bias=*/false, quant_args, options));
  shared_experts_ =
      register_module("shared_expert",
                      DenseMLP(hidden_size_,
                               model_args.shared_expert_intermediate_size(),
                               /*is_gated=*/true,
                               /*has_bias=*/false,
                               model_args.hidden_act(),
                               /*enable_result_reduction=*/true,
                               quant_args,
                               parallel_args.tp_group_,
                               options));
  shared_expert_gate_ = register_module(
      "shared_expert_gate",
      torch::nn::Linear(torch::nn::LinearOptions(hidden_size_, 1).bias(false)));
  shared_expert_gate_->weight.set_data(shared_expert_gate_->weight.to(options));
  activation_ = register_module("activation", Activation("silu", true));

  const auto expert_options =
      use_fp8_ ? options_.dtype(torch::kFloat8_e4m3fn) : options_;
  w13_ = register_parameter(
      "w13",
      torch::empty(
          {num_experts_per_rank_, intermediate_size_ * 2, hidden_size_},
          expert_options),
      false);
  w2_ = register_parameter(
      "w2",
      torch::empty({num_experts_per_rank_, hidden_size_, intermediate_size_},
                   expert_options),
      false);
  if (use_fp8_) {
    w13_scale_inv_ =
        register_parameter("w13_scale_inv",
                           torch::empty({num_experts_per_rank_,
                                         intermediate_size_ * 2 / 128,
                                         hidden_size_ / 128},
                                        options_.dtype(torch::kFloat32)),
                           false);
    w2_scale_inv_ =
        register_parameter("w2_scale_inv",
                           torch::empty({num_experts_per_rank_,
                                         hidden_size_ / 128,
                                         intermediate_size_ / 128},
                                        options_.dtype(torch::kFloat32)),
                           false);

    if (util::get_bool_env("XLLM_MUSA_FUSED_MOE_AOT", !is_qwen4_moe_) &&
        xllm::kernel::musa::fused_moe_aot_available(
            /*num_tokens=*/1)) {
      xllm::kernel::musa::prepare_fused_moe_aot(w13_.device());
    }
  } else if (util::get_bool_env("XLLM_MUSA_FUSED_MOE_BF16_AOT", true) &&
             xllm::kernel::musa::fused_moe_bf16_aot_available(
                 /*num_tokens=*/1)) {
    xllm::kernel::musa::prepare_fused_moe_bf16_aot(w13_.device());
  }
}

void Qwen3_5FusedMoEImpl::load_routed_weights(const StateDict& mlp_state_dict) {
  if (mlp_state_dict.size() == 0) {
    return;
  }

  // LOAD_MOE_* macros expect a local state_dict and sharding locals below.
  const auto state_dict = mlp_state_dict.get_dict_with_prefix("experts.");
  const int64_t rank = rank_;
  const int64_t world_size = world_size_;
  const int64_t start_expert_id = start_expert_id_;
  const int64_t num_experts_per_rank = num_experts_per_rank_;
  if (use_fp8_) {
    check_expert_fp8_weight_dtypes(
        state_dict, start_expert_id, num_experts_per_rank);
    // FP8 Qwen3.5 checkpoints store one gate/up/down tensor per expert.  The
    // Mate layout is [gate, up] (SwiGLU convention).
    const std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
    LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
    LOAD_MOE_FUSED_WEIGHT(
        "weight_scale_inv", w1_scale_inv, w3_scale_inv, w13_scale_inv);
    LOAD_MOE_WEIGHT("down_proj.", "weight", w2, 1);
    LOAD_MOE_WEIGHT("down_proj.", "weight_scale_inv", w2_scale_inv, 1);

    // Accept a pre-packed FP8 checkpoint as well.  This is useful for
    // converted checkpoints and does not change the per-expert fast path.
    if (!w13_is_loaded_) {
      auto packed = get_tensor_with_weight_suffix(state_dict, "gate_up_proj");
      auto packed_scale =
          state_dict.get_tensor("gate_up_proj.weight_scale_inv");
      if (!packed_scale.defined()) {
        packed_scale = state_dict.get_tensor("gate_up_proj_scale_inv");
      }
      if (packed.defined() && packed_scale.defined()) {
        check_fp8_weight_dtype(packed, "gate_up_proj.weight");
        CHECK_EQ(packed.sizes(), w13_.sizes());
        CHECK_EQ(packed_scale.sizes(), w13_scale_inv_.sizes());
        w13_.copy_(packed);
        w13_scale_inv_.copy_(packed_scale);
        w13_is_loaded_ = true;
        w13_scale_inv_is_loaded_ = true;
      }
    }
    if (!w2_is_loaded_) {
      auto packed = get_tensor_with_weight_suffix(state_dict, "down_proj");
      auto packed_scale = state_dict.get_tensor("down_proj.weight_scale_inv");
      if (!packed_scale.defined()) {
        packed_scale = state_dict.get_tensor("down_proj_scale_inv");
      }
      if (packed.defined() && packed_scale.defined()) {
        check_fp8_weight_dtype(packed, "down_proj.weight");
        CHECK_EQ(packed.sizes(), w2_.sizes());
        CHECK_EQ(packed_scale.sizes(), w2_scale_inv_.sizes());
        w2_.copy_(packed);
        w2_scale_inv_.copy_(packed_scale);
        w2_is_loaded_ = true;
        w2_scale_inv_is_loaded_ = true;
      }
    }
    return;
  }

  // BF16 Qwen3.5 checkpoints pack gate_up_proj/down_proj; shards may land in
  // different safetensors files, so load flags are independent.
  auto packed_gate_up =
      get_tensor_with_weight_suffix(state_dict, "gate_up_proj");
  if (packed_gate_up.defined()) {
    CHECK_EQ(packed_gate_up.sizes(), w13_.sizes())
        << "Qwen3.5 packed gate_up_proj shape mismatch: "
        << packed_gate_up.sizes() << " vs " << w13_.sizes();
    w13_.copy_(packed_gate_up);
    w13_is_loaded_ = true;
  }
  auto packed_down = get_tensor_with_weight_suffix(state_dict, "down_proj");
  if (packed_down.defined()) {
    CHECK_EQ(packed_down.sizes(), w2_.sizes())
        << "Qwen3.5 packed down_proj shape mismatch: " << packed_down.sizes()
        << " vs " << w2_.sizes();
    w2_.copy_(packed_down);
    w2_is_loaded_ = true;
  }

  // Also accept the unpacked BF16 format used by older converters.
  if (!w13_is_loaded_) {
    const std::vector<std::string> prefixes = {"gate_proj.", "up_proj."};
    LOAD_MOE_FUSED_WEIGHT("weight", w1, w3, w13);
  }
  if (!w2_is_loaded_) {
    LOAD_MOE_WEIGHT("down_proj.", "weight", w2, 1);
  }
}

void Qwen3_5FusedMoEImpl::load_state_dict(const StateDict& state_dict) {
  if (state_dict.size() == 0) {
    return;
  }
  gate_->load_state_dict(state_dict.get_dict_with_prefix("gate."));
  shared_experts_->load_state_dict(
      state_dict.get_dict_with_prefix("shared_expert."));

  auto shared_gate = state_dict.get_tensor("shared_expert_gate.weight");
  if (shared_gate.defined()) {
    shared_gate = shared_gate.reshape({1, hidden_size_});
    CHECK_EQ(shared_expert_gate_->weight.sizes(), shared_gate.sizes())
        << "Qwen3.5 shared_expert_gate shape mismatch.";
    shared_expert_gate_->weight.data().copy_(shared_gate);
    shared_expert_gate_is_loaded_ = true;
  }
  load_routed_weights(state_dict);
}

torch::Tensor Qwen3_5FusedMoEImpl::forward_chunk(
    const torch::Tensor& hidden_states,
    bool is_decode) {
  const int64_t num_tokens = hidden_states.size(0);
  torch::Tensor topk_weights;
  static const bool probe_enabled =
      util::get_bool_env("XLLM_QWEN4_ROUTE_DIAG", false);
  const bool probe = probe_enabled && is_qwen4_moe_ && is_decode &&
                     use_contiguous_fp8_moe_ && num_tokens == 27 &&
                     hidden_size_ == 2048 && num_experts_ == 256 && topk_ == 8;
  torch::Tensor topk_ids;
  {
    auto router_logits = gate_->forward(hidden_states);
    if (use_moe_topk(num_tokens,
                     router_logits,
                     num_experts_,
                     topk_,
                     is_qwen4_moe_ && !is_decode)) {
      std::tie(topk_weights, topk_ids) =
          xllm::kernel::musa::moe_topk_softmax(router_logits, topk_);
    } else {
      auto router_probs = torch::softmax(router_logits.to(torch::kFloat32), -1);
      auto topk_result = torch::topk(router_probs, topk_, -1, true, true);
      topk_weights = std::get<0>(topk_result);
      topk_ids = std::get<1>(topk_result).to(torch::kInt32);
      topk_weights = topk_weights / topk_weights.sum(-1, true);
    }
    static const bool stages =
        util::get_bool_env("XLLM_QWEN4_STAGE_DIAG", false);
    if (stages && is_qwen4_moe_ && is_decode) {
      kernel::musa::trace_qwen4_stage(this, router_logits, 13);
      kernel::musa::trace_qwen4_stage(this, topk_ids, 14);
    }
    if (probe)
      kernel::musa::record_qwen4_route(
          this, hidden_states, router_logits, topk_ids, {}, {}, {}, {});
  }

  const int64_t assignment_count = num_tokens * topk_;
  auto flat_ids = topk_ids.reshape({assignment_count});

  if (!use_fp8_ && use_bf16_fused_moe_aot(num_tokens, is_decode)) {
    return xllm::kernel::musa::fused_moe_aot_bf16(
        hidden_states, w13_, w2_, topk_weights, topk_ids);
  }

  if (use_fp8_ && use_fused_moe_aot(num_tokens, is_decode, !is_qwen4_moe_)) {
    return xllm::kernel::musa::fused_moe_aot_fp8(hidden_states,
                                                 w13_,
                                                 w13_scale_inv_,
                                                 w2_,
                                                 w2_scale_inv_,
                                                 topk_weights,
                                                 topk_ids);
  }

  if (use_fp8_ &&
      use_fp8_moe_gemv_decode(num_tokens,
                              is_decode,
                              topk_,
                              hidden_size_,
                              intermediate_size_,
                              is_qwen4_moe_)) {
    auto input_contig = hidden_states.contiguous();
    auto ids_contig = topk_ids.contiguous();
    auto weights_contig = topk_weights.contiguous();
    auto activated = torch::empty({num_tokens * topk_, intermediate_size_},
                                  input_contig.options());
    auto routed_out = torch::empty({num_tokens * topk_, hidden_size_},
                                   input_contig.options());
    auto output = torch::empty_like(input_contig);
    return xllm::kernel::musa::deepseek_v4_fp8_moe_gemv_decode(
        input_contig,
        ids_contig,
        weights_contig,
        w13_,
        w13_scale_inv_,
        w2_,
        w2_scale_inv_,
        activated,
        routed_out,
        output,
        /*swiglu_limit=*/0.0);
  }

  if (use_fp8_ && use_contiguous_fp8_moe_ &&
      use_ragged_moe_decode(num_tokens, is_decode)) {
    auto preprocess = xllm::kernel::musa::fused_moe_ragged_preprocess_fp8(
        hidden_states.contiguous(),
        topk_ids,
        /*group_size=*/128,
        kRaggedDecodeAlignment);
    torch::Tensor gate_up =
        xllm::kernel::musa::ragged_moe_gemm_fp8(std::get<0>(preprocess),
                                                std::get<1>(preprocess),
                                                w13_,
                                                w13_scale_inv_,
                                                std::get<2>(preprocess),
                                                hidden_states.scalar_type(),
                                                kRaggedDecodeAlignment);
    auto activated = xllm::kernel::musa::fused_moe_ragged_swiglu_quant_fp8(
        gate_up,
        /*group_size=*/128,
        kRaggedDecodeAlignment);
    torch::Tensor down =
        xllm::kernel::musa::ragged_moe_gemm_fp8(std::get<0>(activated),
                                                std::get<1>(activated),
                                                w2_,
                                                w2_scale_inv_,
                                                std::get<2>(preprocess),
                                                hidden_states.scalar_type(),
                                                kRaggedDecodeAlignment);
    return xllm::kernel::musa::fused_moe_ragged_combine(
        down, topk_weights, num_tokens, kRaggedDecodeAlignment);
  }

  if (use_contiguous_bf16_moe_ && use_ragged_bf16_moe(num_tokens, is_decode)) {
    if (use_bf16_moe_decode_token_loop(num_tokens, is_decode)) {
      std::vector<torch::Tensor> token_outputs;
      token_outputs.reserve(num_tokens);
      for (int64_t token_idx = 0; token_idx < num_tokens; ++token_idx) {
        auto token_preprocess =
            xllm::kernel::musa::fused_moe_ragged_preprocess_bf16(
                hidden_states.narrow(0, token_idx, 1).contiguous(),
                topk_ids.narrow(0, token_idx, 1).contiguous(),
                kRaggedDecodeAlignment);
        torch::Tensor token_gate_up = xllm::kernel::musa::ragged_moe_gemm_bf16(
            std::get<0>(token_preprocess),
            w13_,
            std::get<1>(token_preprocess),
            hidden_states.scalar_type(),
            kRaggedDecodeAlignment);
        torch::Tensor token_activated =
            xllm::kernel::musa::fused_moe_ragged_swiglu_bf16(
                token_gate_up, kRaggedDecodeAlignment);
        torch::Tensor token_down = xllm::kernel::musa::ragged_moe_gemm_bf16(
            token_activated,
            w2_,
            std::get<1>(token_preprocess),
            hidden_states.scalar_type(),
            kRaggedDecodeAlignment);
        token_outputs.emplace_back(xllm::kernel::musa::fused_moe_ragged_combine(
            token_down,
            topk_weights.narrow(0, token_idx, 1).contiguous(),
            /*num_tokens=*/1,
            kRaggedDecodeAlignment));
      }
      return torch::cat(token_outputs, /*dim=*/0);
    }

    auto preprocess =
        num_tokens == 1
            ? std::tuple_cat(
                  xllm::kernel::musa::fused_moe_ragged_preprocess_bf16(
                      hidden_states.contiguous(),
                      topk_ids,
                      kRaggedDecodeAlignment),
                  std::make_tuple(torch::Tensor()))
            : xllm::kernel::musa::fused_moe_decode_preprocess_bf16(
                  hidden_states.contiguous(),
                  topk_ids,
                  num_experts_,
                  kRaggedDecodeAlignment);
    torch::Tensor gate_up =
        xllm::kernel::musa::ragged_moe_gemm_bf16(std::get<0>(preprocess),
                                                 w13_,
                                                 std::get<1>(preprocess),
                                                 hidden_states.scalar_type(),
                                                 kRaggedDecodeAlignment);
    torch::Tensor activated =
        num_tokens == 1 ? xllm::kernel::musa::fused_moe_ragged_swiglu_bf16(
                              gate_up, kRaggedDecodeAlignment)
                        : xllm::kernel::musa::fused_moe_indexed_swiglu_bf16(
                              gate_up, std::get<2>(preprocess));
    torch::Tensor down =
        xllm::kernel::musa::ragged_moe_gemm_bf16(activated,
                                                 w2_,
                                                 std::get<1>(preprocess),
                                                 hidden_states.scalar_type(),
                                                 kRaggedDecodeAlignment);
    if (num_tokens == 1) {
      return xllm::kernel::musa::fused_moe_ragged_combine(
          down, topk_weights, num_tokens, kRaggedDecodeAlignment);
    }
    auto valid_rows = std::get<2>(preprocess).to(torch::kLong);
    auto routed_assignments = down.index_select(0, valid_rows)
                                  .view({num_tokens, topk_, hidden_size_});
    return (routed_assignments * topk_weights.unsqueeze(-1))
        .sum(1)
        .to(hidden_states.scalar_type());
  }

  if (use_contiguous_bf16_moe_ && is_decode) {
    auto preprocess = xllm::kernel::musa::fused_moe_preprocess_bf16(
        hidden_states.contiguous(),
        topk_ids,
        num_experts_,
        kCompactBf16MAlignment);
    torch::Tensor gate_up =
        xllm::kernel::musa::ragged_moe_gemm_bf16(std::get<0>(preprocess),
                                                 w13_,
                                                 std::get<1>(preprocess),
                                                 hidden_states.scalar_type(),
                                                 kCompactBf16MAlignment);
    torch::Tensor activated;
    activation_->forward(gate_up, activated);
    torch::Tensor down =
        xllm::kernel::musa::ragged_moe_gemm_bf16(activated,
                                                 w2_,
                                                 std::get<1>(preprocess),
                                                 hidden_states.scalar_type(),
                                                 kCompactBf16MAlignment);

    auto valid_rows = std::get<2>(preprocess).to(torch::kLong);
    auto routed_assignments = down.index_select(0, valid_rows)
                                  .view({num_tokens, topk_, hidden_size_});
    return (routed_assignments * topk_weights.unsqueeze(-1))
        .sum(1)
        .to(hidden_states.scalar_type());
  }

  auto run_contiguous_fp8 =
      [&](const torch::Tensor& sorted_hidden_fp8,
          const torch::Tensor& sorted_hidden_scale,
          const torch::Tensor& src_to_dst,
          const torch::Tensor& token_counts_i32,
          const torch::Tensor& original_indices) -> torch::Tensor {
    auto gate_up = xllm::kernel::musa::contiguous_moe_gemm_fp8(
        sorted_hidden_fp8,
        sorted_hidden_scale,
        w13_,
        w13_scale_inv_,
        token_counts_i32,
        hidden_states.scalar_type());

    torch::Tensor activated;
    activation_->forward(gate_up, activated);
    auto [activated_fp8, activated_scale] =
        xllm::kernel::musa::per_token_group_quant_fp8(activated,
                                                      /*group_size=*/128);
    auto down = xllm::kernel::musa::contiguous_moe_gemm_fp8(
        activated_fp8,
        activated_scale,
        w2_,
        w2_scale_inv_,
        token_counts_i32,
        hidden_states.scalar_type());

    if (num_tokens >= fused_moe_min_tokens()) {
      return xllm::kernel::musa::moe_combine_result_indexed(
          down,
          src_to_dst,
          topk_weights,
          num_tokens,
          static_cast<int32_t>(topk_));
    }

    CHECK(original_indices.defined());
    auto routed_assignments = torch::empty_like(down);
    routed_assignments.index_copy_(0, original_indices, down);
    routed_assignments =
        routed_assignments.view({num_tokens, topk_, hidden_size_});
    return (routed_assignments * topk_weights.unsqueeze(-1))
        .sum(1)
        .to(hidden_states.scalar_type());
  };

  // The aligned Ragged FP8 route avoids the large contiguous expert buffer
  // for short prefills, where most expert rows would otherwise be padding.
  if (use_fp8_ && !is_decode &&
      use_aligned_ragged_fp8_moe_prefill(num_tokens)) {
    auto preprocess = xllm::kernel::musa::fused_moe_preprocess_bf16(
        hidden_states.contiguous(), topk_ids, num_experts_,
        kCompactBf16MAlignment);
    auto [hidden_fp8, hidden_scale] =
        xllm::kernel::musa::per_token_group_quant_fp8(
            std::get<0>(preprocess), /*group_size=*/128);
    auto gate_up = xllm::kernel::musa::ragged_moe_gemm_fp8(
        hidden_fp8, hidden_scale, w13_, w13_scale_inv_, std::get<1>(preprocess),
        hidden_states.scalar_type(), kCompactBf16MAlignment);
    torch::Tensor activated;
    activation_->forward(gate_up, activated);
    auto [activated_fp8, activated_scale] =
        xllm::kernel::musa::per_token_group_quant_fp8(activated,
                                                      /*group_size=*/128);
    auto down = xllm::kernel::musa::ragged_moe_gemm_fp8(
        activated_fp8, activated_scale, w2_, w2_scale_inv_,
        std::get<1>(preprocess), hidden_states.scalar_type(),
        kCompactBf16MAlignment);
    return xllm::kernel::musa::moe_combine_result_indexed(
        down, std::get<2>(preprocess), topk_weights, num_tokens,
        static_cast<int32_t>(topk_));
  }

  if (use_contiguous_fp8_moe_ && use_fused_moe_preprocess(num_tokens)) {
    auto preprocess = xllm::kernel::musa::fused_moe_preprocess_fp8(
        hidden_states.contiguous(), topk_ids, num_experts_, 128);
    return run_contiguous_fp8(std::get<0>(preprocess),
                              std::get<1>(preprocess),
                              std::get<2>(preprocess),
                              std::get<3>(preprocess),
                              torch::Tensor());
  }

  if (use_contiguous_bf16_moe_ && !is_decode) {
    // Fuse histogram, aligned-prefix, hidden-state
    // fan-out, row expert ids, original-to-padded mapping, and contiguous
    // group sizes on device. Mate Ragged remains the small-prefill fallback;
    // large prefills use the contiguous grouped GEMM path.
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
        preprocess;
    {
      preprocess = xllm::kernel::musa::fused_moe_preprocess_bf16(
          hidden_states.contiguous(),
          topk_ids,
          num_experts_,
          kCompactBf16MAlignment);
    }
    torch::Tensor gate_up;
    {
      if (use_contiguous_bf16_prefill_gemm(num_tokens)) {
        gate_up = xllm::kernel::musa::contiguous_moe_gemm_bf16(
            std::get<0>(preprocess),
            w13_,
            std::get<3>(preprocess),
            hidden_states.scalar_type());
      } else {
        gate_up = xllm::kernel::musa::ragged_moe_gemm_bf16(
            std::get<0>(preprocess),
            w13_,
            std::get<1>(preprocess),
            hidden_states.scalar_type(),
            kCompactBf16MAlignment);
      }
    }

    torch::Tensor activated;
    {
      activated = xllm::kernel::musa::fused_moe_indexed_swiglu_bf16(
          gate_up, std::get<2>(preprocess));
    }
    torch::Tensor down;
    {
      if (use_contiguous_bf16_prefill_gemm(num_tokens)) {
        down = xllm::kernel::musa::contiguous_moe_gemm_bf16(
            activated,
            w2_,
            std::get<3>(preprocess),
            hidden_states.scalar_type());
      } else {
        down = xllm::kernel::musa::ragged_moe_gemm_bf16(
            activated,
            w2_,
            std::get<1>(preprocess),
            hidden_states.scalar_type(),
            kCompactBf16MAlignment);
      }
    }
    torch::Tensor combined;
    {
      combined = xllm::kernel::musa::moe_combine_result_indexed(
          down,
          std::get<2>(preprocess),
          topk_weights,
          num_tokens,
          static_cast<int32_t>(topk_));
    }
    return combined;
  }

  auto route_index =
      xllm::kernel::cuda::moe_compute_index(flat_ids, num_experts_);
  auto dst_src_i32 = std::get<1>(route_index);
  auto token_counts_i32 = std::get<2>(route_index);
  auto original_indices = dst_src_i32.to(torch::kLong);

  if (use_contiguous_fp8_moe_) {
    // The contiguous Mate kernel consumes only valid assignment rows, grouped
    // by expert. Gather in BF16 before quantization; Float8 index_copy is not
    // supported by torch_musa and byte-view scatter is not correctness-safe.
    auto sorted_token_indices = torch::floor_divide(original_indices, topk_);
    if (probe)
      kernel::musa::record_qwen4_route(this,
                                       hidden_states,
                                       {},
                                       flat_ids,
                                       std::get<0>(route_index),
                                       dst_src_i32,
                                       token_counts_i32,
                                       sorted_token_indices);
    auto sorted_hidden =
        hidden_states.index_select(0, sorted_token_indices).contiguous();
    auto [sorted_hidden_fp8, sorted_hidden_scale] =
        xllm::kernel::musa::per_token_group_quant_fp8(sorted_hidden,
                                                      /*group_size=*/128);
    return run_contiguous_fp8(sorted_hidden_fp8,
                              sorted_hidden_scale,
                              std::get<0>(route_index),
                              token_counts_i32,
                              original_indices);
  }

  // Mate's masked grouped GEMM dispatches full M tiles. Match its padding
  // contract and leave one complete 256-row tile so the final tile never
  // extends beyond the per-expert allocation.
  const int64_t max_m =
      (num_tokens / kMaskedGemmMAlignment + 1) * kMaskedGemmMAlignment;
  auto sorted_ids = flat_ids.index_select(0, original_indices);
  auto expert_offsets = token_counts_i32.cumsum(0) - token_counts_i32;
  auto sorted_positions = torch::arange(assignment_count,
                                        torch::TensorOptions()
                                            .dtype(torch::kLong)
                                            .device(hidden_states.device())) -
                          expert_offsets.index_select(0, sorted_ids);
  auto sorted_slots = sorted_ids * max_m + sorted_positions;
  auto slots = torch::empty_like(sorted_slots);
  slots.index_copy_(0, original_indices, sorted_slots);
  const int64_t expected_m =
      (assignment_count + num_experts_ - 1) / num_experts_;

  auto repeated_hidden = hidden_states.unsqueeze(1)
                             .expand({num_tokens, topk_, hidden_size_})
                             .reshape({assignment_count, hidden_size_})
                             .contiguous();
  auto expanded = torch::empty({num_experts_, max_m, hidden_size_},
                               hidden_states.options());
  expanded.view({num_experts_ * max_m, hidden_size_})
      .index_copy_(0, slots, repeated_hidden);
  torch::Tensor gate_up;
  if (use_fp8_) {
    auto [expanded_fp8, expanded_scale] =
        xllm::kernel::musa::per_token_group_quant_fp8(expanded,
                                                      /*group_size=*/128);
    gate_up =
        xllm::kernel::musa::masked_moe_gemm_fp8(expanded_fp8,
                                                expanded_scale,
                                                w13_,
                                                w13_scale_inv_,
                                                token_counts_i32,
                                                hidden_states.scalar_type(),
                                                expected_m);
  } else {
    gate_up =
        xllm::kernel::musa::masked_moe_gemm_bf16(expanded,
                                                 w13_,
                                                 token_counts_i32,
                                                 hidden_states.scalar_type(),
                                                 expected_m);
  }

  torch::Tensor activated;
  activation_->forward(gate_up, activated);

  torch::Tensor down;
  if (use_fp8_) {
    auto [activated_fp8, activated_scale] =
        xllm::kernel::musa::per_token_group_quant_fp8(activated,
                                                      /*group_size=*/128);
    down = xllm::kernel::musa::masked_moe_gemm_fp8(activated_fp8,
                                                   activated_scale,
                                                   w2_,
                                                   w2_scale_inv_,
                                                   token_counts_i32,
                                                   hidden_states.scalar_type(),
                                                   expected_m);
  } else {
    down = xllm::kernel::musa::masked_moe_gemm_bf16(activated,
                                                    w2_,
                                                    token_counts_i32,
                                                    hidden_states.scalar_type(),
                                                    expected_m);
  }

  auto routed_assignments = down.view({num_experts_ * max_m, hidden_size_})
                                .index_select(0, slots)
                                .view({num_tokens, topk_, hidden_size_});
  torch::Tensor masked_output =
      (routed_assignments * topk_weights.unsqueeze(-1))
          .sum(1)
          .to(hidden_states.scalar_type());
  return masked_output;
}


namespace {
struct CachedSharedWeights {
  torch::Tensor w_router;
  torch::Tensor w_gate_up;
  torch::Tensor w_down;
  torch::Tensor w_merged;  // [num_experts + 1 + 2*inter, hidden]
  bool checked = false;
  bool ready = false;
};

static std::unordered_map<const void*, CachedSharedWeights> g_shared_cache;

const CachedSharedWeights& get_cached_shared_weights(
    const void* key,
    const xllm::layer::ReplicatedLinear& gate,
    const xllm::layer::DenseMLP& shared_experts,
    const torch::Tensor& sgate_weight) {
  auto& entry = g_shared_cache[key];
  if (entry.checked) return entry;
  entry.checked = true;
  if (!gate || !shared_experts) return entry;
  entry.w_router = gate->weight();
  auto params = shared_experts->named_parameters(/*recurse=*/true);
  if (params.contains("gate_up_proj.weight")) {
    entry.w_gate_up = params["gate_up_proj.weight"];
  }
  if (params.contains("down_proj.weight")) {
    entry.w_down = params["down_proj.weight"];
  }
  if (entry.w_router.defined() && entry.w_gate_up.defined() && entry.w_down.defined() &&
      sgate_weight.defined() &&
      entry.w_router.scalar_type() == torch::kBFloat16 &&
      entry.w_gate_up.scalar_type() == torch::kBFloat16 &&
      entry.w_down.scalar_type() == torch::kBFloat16 &&
      sgate_weight.scalar_type() == torch::kBFloat16 &&
      entry.w_router.is_contiguous() && entry.w_gate_up.is_contiguous() &&
      entry.w_down.is_contiguous() && sgate_weight.is_contiguous() &&
      entry.w_gate_up.dim() == 2 && entry.w_down.dim() == 2 &&
      entry.w_gate_up.size(0) == 2 * entry.w_down.size(1) &&
      sgate_weight.dim() == 2 && sgate_weight.size(0) == 1 &&
      sgate_weight.size(1) == entry.w_router.size(1)) {
    entry.w_merged = torch::cat({entry.w_router, sgate_weight, entry.w_gate_up}, /*dim=*/0).contiguous();
    entry.ready = true;
  }
  return entry;
}

bool use_qwen4_fused_shared_decode() {
  static const bool enabled = []() {
    const char* env = std::getenv("XLLM_QWEN4_FUSED_SHARED_MOE");
    return env == nullptr || env[0] != '0';
  }();
  return enabled;
}
}  // namespace

torch::Tensor Qwen3_5FusedMoEImpl::forward(
    const torch::Tensor& hidden_states,
    const ModelInputParams& input_params) {
  CHECK(hidden_states.dim() == 2)
      << "Qwen3.5 MUSA MoE expects [tokens, hidden] input.";
  CHECK(w13_is_loaded_ && w2_is_loaded_)
      << "Qwen3.5 MUSA MoE expert weights were not fully loaded.";
  if (use_fp8_) {
    CHECK(w13_scale_inv_is_loaded_ && w2_scale_inv_is_loaded_)
        << "Qwen3.5 MUSA MoE FP8 scale tensors were not fully loaded.";
  }

  const int64_t num_tokens = hidden_states.size(0);
  // MIXED contains both prefill and decode rows. It must use the general
  // compact route rather than a decode-only fixed-block specialization.
  // MTP verification is a fixed small token batch even though the outer
  // scheduler labels it as a prefill-like forward.  Route those rows through
  // the same fixed-batch AOT MoE kernels as ordinary decode.
  const bool is_decode = input_params.meta.batch_forward_type.is_decode() ||
                         input_params.is_spec_verify;
  if (is_decode && world_size_ == 1 && use_fp8_ && is_qwen4_moe_ &&
      num_tokens >= 1 && num_tokens <= 32 &&
      hidden_states.scalar_type() == torch::kBFloat16 &&
      (hidden_size_ % 128 == 0) && (intermediate_size_ % 128 == 0) &&
      topk_ >= 1 && topk_ <= 8 &&
      use_qwen4_fused_shared_decode() &&
      use_fp8_moe_gemv_decode(num_tokens, is_decode, topk_, hidden_size_,
                              intermediate_size_, is_qwen4_moe_)) {
    const auto& sw = get_cached_shared_weights(
        this, gate_, shared_experts_, shared_expert_gate_->weight);
    if (sw.ready && (sw.w_down.size(1) % 8 == 0)) {
      auto input_contig = hidden_states.contiguous();
      if (num_tokens <= 8) {
        // M <= 8: fused BF16 warp-GEMV router+sgate and shared_w2+route_combine
        auto [router_logits, sgate_sig] =
            xllm::kernel::musa::qwen4_moe_router_and_shared_gate_bf16(
                input_contig, sw.w_router, shared_expert_gate_->weight);
        torch::Tensor topk_weights;
        torch::Tensor topk_ids;
        if (use_moe_topk(num_tokens, router_logits, num_experts_, topk_)) {
          std::tie(topk_weights, topk_ids) =
              xllm::kernel::musa::moe_topk_softmax(router_logits, topk_);
        } else {
          auto router_probs = torch::softmax(router_logits.to(torch::kFloat32), -1);
          auto topk_result = torch::topk(router_probs, topk_, -1, true, true);
          topk_weights = std::get<0>(topk_result);
          topk_ids = std::get<1>(topk_result).to(torch::kInt32);
          topk_weights = topk_weights / topk_weights.sum(-1, true);
        }
        static const bool stages =
            util::get_bool_env("XLLM_QWEN4_STAGE_DIAG", false);
        if (stages && input_params.is_spec_verify) {
          kernel::musa::trace_qwen4_stage(this, router_logits, 13);
          kernel::musa::trace_qwen4_stage(this, topk_ids, 14);
        }
        auto ids_contig = topk_ids.contiguous();
        auto weights_contig = topk_weights.contiguous();
        auto activated = torch::empty({num_tokens * topk_, intermediate_size_},
                                      input_contig.options());
        auto routed_out = torch::empty({num_tokens * topk_, hidden_size_},
                                       input_contig.options());
        xllm::kernel::musa::deepseek_v4_fp8_moe_gemv_decode(
            input_contig, ids_contig, weights_contig,
            w13_, w13_scale_inv_, w2_, w2_scale_inv_,
            activated, routed_out, torch::Tensor(), /*swiglu_limit=*/0.0);
        return xllm::kernel::musa::qwen4_moe_shared_mlp_route_combine_bf16(
            input_contig, sw.w_gate_up, sw.w_down, routed_out, topk_, sgate_sig);
      } else {
        // 9 <= M <= 32: single merged muBLAS GEMM for [router | sgate | shared_w13]
        auto merged = torch::nn::functional::linear(input_contig, sw.w_merged);
        auto router_logits = merged.narrow(/*dim=*/1, 0, num_experts_).contiguous();
        torch::Tensor topk_weights;
        torch::Tensor topk_ids;
        if (use_moe_topk(num_tokens, router_logits, num_experts_, topk_)) {
          std::tie(topk_weights, topk_ids) =
              xllm::kernel::musa::moe_topk_softmax(router_logits, topk_);
        } else {
          auto router_probs = torch::softmax(router_logits.to(torch::kFloat32), -1);
          auto topk_result = torch::topk(router_probs, topk_, -1, true, true);
          topk_weights = std::get<0>(topk_result);
          topk_ids = std::get<1>(topk_result).to(torch::kInt32);
          topk_weights = topk_weights / topk_weights.sum(-1, true);
        }
        static const bool stages =
            util::get_bool_env("XLLM_QWEN4_STAGE_DIAG", false);
        if (stages && input_params.is_spec_verify) {
          kernel::musa::trace_qwen4_stage(this, router_logits, 13);
          kernel::musa::trace_qwen4_stage(this, topk_ids, 14);
        }
        auto ids_contig = topk_ids.contiguous();
        auto weights_contig = topk_weights.contiguous();
        auto activated = torch::empty({num_tokens * topk_, intermediate_size_},
                                      input_contig.options());
        auto routed_out = torch::empty({num_tokens * topk_, hidden_size_},
                                       input_contig.options());
        xllm::kernel::musa::deepseek_v4_fp8_moe_gemv_decode(
            input_contig, ids_contig, weights_contig,
            w13_, w13_scale_inv_, w2_, w2_scale_inv_,
            activated, routed_out, torch::Tensor(), /*swiglu_limit=*/0.0);
        const int64_t shared_inter = sw.w_down.size(1);
        auto shared_act = xllm::kernel::musa::qwen4_moe_swiglu_from_merged_bf16(
            merged, /*gate_offset=*/num_experts_ + 1, shared_inter);
        auto shared_down = torch::nn::functional::linear(shared_act, sw.w_down);
        return xllm::kernel::musa::qwen4_moe_combine_gated_shared_and_routed_bf16(
            shared_down, merged, routed_out, /*sgate_col=*/num_experts_, topk_);
      }
    }
  }
  const bool is_prefill = !is_decode;
  int64_t chunk_tokens = kMaxChunkTokens;
  if (use_fp8_ && use_chunked_fused_moe_aot(num_tokens, is_decode, !is_qwen4_moe_)) {
    chunk_tokens = kMaxFusedMoeAotDecodeTokens;
  } else if (is_prefill && use_contiguous_bf16_moe_) {
    chunk_tokens = kMaxCompactBf16PrefillTokens;
  } else if (is_prefill && use_fp8_ &&
             use_aligned_ragged_fp8_moe_prefill(num_tokens)) {
    chunk_tokens = kMaxCompactPrefillTokens;
  } else if (is_prefill && use_contiguous_fp8_moe_ &&
             use_contiguous_fp8_moe_prefill()) {
    chunk_tokens = kMaxCompactPrefillTokens;
  }
  std::vector<torch::Tensor> routed_chunks;
  routed_chunks.reserve((num_tokens + chunk_tokens - 1) / chunk_tokens);
  for (int64_t start = 0; start < num_tokens; start += chunk_tokens) {
    const int64_t length = std::min(chunk_tokens, num_tokens - start);
    routed_chunks.emplace_back(forward_chunk(
        hidden_states.narrow(/*dim=*/0, start, length), is_decode));
  }
  auto routed = routed_chunks.size() == 1
                    ? routed_chunks.front()
                    : torch::cat(routed_chunks, /*dim=*/0);
  if (world_size_ > 1) {
    routed = parallel_state::reduce(routed, tp_pg_);
  }

  torch::Tensor shared;
  {
    shared = shared_experts_->forward(hidden_states);
    if (use_fused_shared_expert_gate(
            shared, hidden_states, shared_expert_gate_->weight) &&
        routed.is_contiguous() && routed.sizes() == shared.sizes() &&
        routed.scalar_type() == shared.scalar_type()) {
      xllm::kernel::musa::fused_shared_expert_gate_inplace(
          shared, hidden_states, shared_expert_gate_->weight, routed);
      return shared;
    } else if (use_fused_shared_expert_gate(
                   shared, hidden_states, shared_expert_gate_->weight)) {
      xllm::kernel::musa::fused_shared_expert_gate_inplace(
          shared, hidden_states, shared_expert_gate_->weight);
    } else {
      auto shared_gate =
          torch::sigmoid(shared_expert_gate_->forward(hidden_states));
      shared = shared * shared_gate;
    }
  }
  return routed + shared;
}

void Qwen3_5FusedMoEImpl::verify_loaded_weights() const {
  CHECK(w13_is_loaded_ && w2_is_loaded_)
      << "Qwen3.5 MUSA MoE expert weights are missing.";
  if (use_fp8_) {
    CHECK(w13_scale_inv_is_loaded_ && w2_scale_inv_is_loaded_)
        << "Qwen3.5 MUSA MoE FP8 expert scales are missing.";
  }
  CHECK(shared_expert_gate_is_loaded_)
      << "Qwen3.5 MUSA MoE shared expert gate is missing.";
}

}  // namespace layer
}  // namespace xllm
