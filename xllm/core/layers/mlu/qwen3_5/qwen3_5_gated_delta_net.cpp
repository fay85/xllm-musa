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

#include "layers/mlu/qwen3_5/qwen3_5_gated_delta_net.h"

#include <framework/graphs/MLUGraphUtils.h>
#include <glog/logging.h>

#include <unordered_set>
#include <vector>

#include "core/common/constants.h"
#include "core/kernels/mlu/bangc/include/w8a8_linear.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/state_dict/utils.h"
#include "kernels/ops_api.h"

namespace xllm {
namespace layer {

namespace bangc = xllm::kernel::mlu::bangc;

namespace {

void check_unique_positive_host_slots(
    const std::vector<int32_t>& linear_state_ids,
    int64_t max_logical_slots) {
  std::unordered_set<int32_t> seen;
  seen.reserve(linear_state_ids.size());
  for (int32_t id : linear_state_ids) {
    if (id > kPaddingLinearStateId && id < max_logical_slots) {
      CHECK(seen.insert(id).second)
          << "Qwen3.5 MLU GDN requires unique positive linear_state_ids "
             "(duplicate slot "
          << id << ")";
    }
  }
}

torch::Tensor normalize_logical_state_indices(const torch::Tensor& raw,
                                              int64_t max_valid_exclusive) {
  torch::Tensor raw_i64 = raw.to(torch::kInt64);
  torch::Tensor valid =
      (raw_i64 > kPaddingLinearStateId) & (raw_i64 < max_valid_exclusive);
  torch::Tensor zero = torch::full_like(raw_i64, kPaddingLinearStateId);
  return torch::where(valid, raw_i64, zero).to(torch::kInt32).contiguous();
}

bangc::GdnGateType parse_output_gate_type(const std::string& gate_name) {
  if (gate_name == "sigmoid") {
    return bangc::GdnGateType::SIGMOID;
  }
  if (gate_name.empty() || gate_name == "silu" || gate_name == "swish") {
    return bangc::GdnGateType::SILU;
  }
  LOG(FATAL) << "Unsupported Qwen3.5/Qwen4 MLU GDN linear_output_gate: "
             << gate_name;
  return bangc::GdnGateType::SILU;
}

void rebind_linear_weight_storage(
    const ColumnParallelLinear& linear,
    const torch::Tensor& weight_view,
    const std::optional<torch::Tensor>& weight_scale_view = std::nullopt) {
  CHECK(linear && linear->is_weight_loaded())
      << "rebind_linear_weight_storage requires a loaded linear.";
  CHECK(weight_scale_view.has_value() == linear->uses_w8a8_dynamic_quant())
      << "weight_scale_view presence must match uses_w8a8_dynamic_quant().";
  torch::Tensor weight = linear->weight();
  CHECK(weight.defined());
  CHECK(weight_view.defined() && weight_view.sizes() == weight.sizes() &&
        weight_view.scalar_type() == weight.scalar_type() &&
        weight_view.device() == weight.device() && weight_view.is_contiguous());
  torch::Tensor weight_scale;
  if (weight_scale_view.has_value()) {
    weight_scale = linear->w8a8_dynamic_weight_scale();
    CHECK(weight_scale_view->defined() &&
          weight_scale_view->sizes() == weight_scale.sizes() &&
          weight_scale_view->scalar_type() == weight_scale.scalar_type() &&
          weight_scale_view->device() == weight_scale.device() &&
          weight_scale_view->is_contiguous());
  }
  torch::NoGradGuard no_grad;
  weight.set_(weight_view);
  if (weight_scale_view.has_value()) {
    weight_scale.set_(*weight_scale_view);
  }
}

}  // namespace

torch::Tensor build_linear_state_base_indices(
    const torch::Tensor& logical_state_indices,
    int64_t checkpoint_stride) {
  torch::Tensor state_indices =
      logical_state_indices.contiguous().to(torch::kInt32);
  if (checkpoint_stride == 1) {
    return state_indices;
  }
  return (state_indices * checkpoint_stride).contiguous();
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> split_mixed_qkv(
    const torch::Tensor& mixed_qkv,
    int64_t num_k_heads,
    int64_t num_v_heads,
    int64_t head_k_dim,
    int64_t head_v_dim) {
  const int64_t num_tokens = mixed_qkv.size(0);
  const int64_t q_size = num_k_heads * head_k_dim;
  const int64_t k_size = num_k_heads * head_k_dim;
  const int64_t v_size = num_v_heads * head_v_dim;
  CHECK_EQ(mixed_qkv.size(1), q_size + k_size + v_size)
      << "Qwen3.5 MLU GDN mixed qkv channel mismatch";

  torch::Tensor q = mixed_qkv.slice(/*dim=*/1, /*start=*/0, /*end=*/q_size)
                        .contiguous()
                        .view({1, num_tokens, num_k_heads, head_k_dim});
  torch::Tensor k =
      mixed_qkv.slice(/*dim=*/1, /*start=*/q_size, /*end=*/q_size + k_size)
          .contiguous()
          .view({1, num_tokens, num_k_heads, head_k_dim});
  torch::Tensor v = mixed_qkv
                        .slice(/*dim=*/1,
                               /*start=*/q_size + k_size,
                               /*end=*/q_size + k_size + v_size)
                        .contiguous()
                        .view({1, num_tokens, num_v_heads, head_v_dim});
  return {q, k, v};
}

torch::Tensor build_rebased_ssm_state_indices(
    const torch::Tensor& logical_state_indices,
    int64_t checkpoint_stride,
    int64_t q_max_seq_len) {
  torch::Tensor base_indices =
      build_linear_state_base_indices(logical_state_indices, checkpoint_stride);
  torch::Tensor offsets = torch::arange(q_max_seq_len, base_indices.options());
  return torch::where(base_indices.unsqueeze(/*dim=*/1) > kPaddingLinearStateId,
                      base_indices.unsqueeze(/*dim=*/1) + offsets,
                      kPaddingLinearStateId)
      .contiguous();
}

Qwen3_5GatedDeltaNetImpl::Qwen3_5GatedDeltaNetImpl(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options) {
  tp_group_ = parallel_args.tp_group_;
  tp_size_ = tp_group_->world_size();
  rank_ = tp_group_->rank();
  num_k_heads_ = args.linear_num_key_heads();
  num_v_heads_ = args.linear_num_value_heads();
  head_k_dim_ = args.linear_key_head_dim();
  head_v_dim_ = args.linear_value_head_dim();
  hidden_size_ = args.hidden_size();
  rms_norm_eps_ = args.rms_norm_eps();
  output_gate_type_ = parse_output_gate_type(args.linear_output_gate());

  const int64_t num_k_heads_per_shard = num_k_heads_ / tp_size_;
  const int64_t num_v_heads_per_shard = num_v_heads_ / tp_size_;
  CHECK(bangc::gdn_supports_heads(
      num_k_heads_per_shard, num_v_heads_per_shard, head_k_dim_, head_v_dim_))
      << "Unsupported BangC GDN head config (HK, HV, K, V): "
      << num_k_heads_per_shard << ", " << num_v_heads_per_shard << ", "
      << head_k_dim_ << ", " << head_v_dim_;

  k_size_ = num_k_heads_ * head_k_dim_;
  v_size_ = num_v_heads_ * head_v_dim_;
  conv_kernel_size_ = args.linear_conv_kernel_dim();

  // Compressed-tensors W8A8 checkpoints quantize selected linear projections
  // (resolved per-module during load_state_dict against ignored_modules),
  // whereas legacy SmoothQuant checkpoints keep GDN unquantized.
  const QuantArgs no_quant_args{};
  const QuantArgs& linear_quant_args =
      quant_args.is_compressed_tensors_w8a8_dynamic() ? quant_args
                                                      : no_quant_args;

  conv1d_ = register_module("conv1d",
                            ColumnParallelLinear(args.linear_conv_kernel_dim(),
                                                 k_size_ * 2 + v_size_,
                                                 /*bias=*/false,
                                                 /*gather_output=*/false,
                                                 no_quant_args,
                                                 tp_group_,
                                                 options));

  in_proj_qkv_ = register_module("in_proj_qkv",
                                 ColumnParallelLinear(args.hidden_size(),
                                                      k_size_ * 2 + v_size_,
                                                      /*bias=*/false,
                                                      /*gather_output=*/false,
                                                      linear_quant_args,
                                                      tp_group_,
                                                      options));

  in_proj_z_ = register_module("in_proj_z",
                               ColumnParallelLinear(args.hidden_size(),
                                                    v_size_,
                                                    /*bias=*/false,
                                                    /*gather_output=*/false,
                                                    linear_quant_args,
                                                    tp_group_,
                                                    options));

  in_proj_b_ = register_module("in_proj_b",
                               ColumnParallelLinear(args.hidden_size(),
                                                    num_v_heads_,
                                                    /*bias=*/false,
                                                    /*gather_output=*/false,
                                                    linear_quant_args,
                                                    tp_group_,
                                                    options));

  in_proj_a_ = register_module("in_proj_a",
                               ColumnParallelLinear(args.hidden_size(),
                                                    num_v_heads_,
                                                    /*bias=*/false,
                                                    /*gather_output=*/false,
                                                    linear_quant_args,
                                                    tp_group_,
                                                    options));

  const torch::TensorOptions opts = options.dtype(torch::kBFloat16);
  dt_bias_ = register_parameter("dt_bias",
                                torch::ones({num_v_heads_per_shard}, opts),
                                /*requires_grad=*/false);

  A_log_ = register_parameter("A_log",
                              torch::empty({num_v_heads_per_shard}, opts),
                              /*requires_grad=*/false);

  CHECK(bangc::gdn_is_supported(A_log_.device()))
      << "BangC GDN requires mtp_592 Union8 support";

  o_proj_ = register_module("out_proj",
                            RowParallelLinear(v_size_,
                                              args.hidden_size(),
                                              /*bias=*/false,
                                              /*input_is_parallelized=*/true,
                                              /*enable_result_reduction=*/true,
                                              linear_quant_args,
                                              tp_group_,
                                              options));

  norm_ = register_module(
      "norm", RmsNormGated(head_v_dim_, args.rms_norm_eps(), options));
}

void Qwen3_5GatedDeltaNetImpl::load_state_dict(const StateDict& state_dict) {
  packed_weights_ = bangc::GdnCommWeights{};
  fused_qkvz_w_ = torch::Tensor();
  fused_qkvz_scale_ = torch::Tensor();
  fused_qkvz_smooth_ = torch::Tensor();
  fused_ba_w_ = torch::Tensor();

  const int32_t shard_tensor_count = 3;
  const std::vector<int64_t> shard_sizes = {
      k_size_ / tp_size_, k_size_ / tp_size_, v_size_ / tp_size_};

  if (torch::Tensor w = state_dict.get_tensor("conv1d.weight"); w.defined()) {
    conv1d_->load_state_dict(StateDict({{"weight", w.squeeze(/*dim=*/1)}}),
                             shard_tensor_count,
                             shard_sizes);
  }

  StateDict qkv_state_dict = state_dict.get_dict_with_prefix("in_proj_qkv.");
  if (qkv_state_dict.size() > 0 && !in_proj_qkv_->is_weight_loaded()) {
    in_proj_qkv_->load_state_dict(
        qkv_state_dict, shard_tensor_count, shard_sizes);
  }

  StateDict z_state_dict = state_dict.get_dict_with_prefix("in_proj_z.");
  if (z_state_dict.size() > 0 && !in_proj_z_->is_weight_loaded()) {
    in_proj_z_->load_state_dict(z_state_dict);
  }

  StateDict b_state_dict = state_dict.get_dict_with_prefix("in_proj_b.");
  if (b_state_dict.size() > 0 && !in_proj_b_->is_weight_loaded()) {
    in_proj_b_->load_state_dict(b_state_dict);
  }

  StateDict a_state_dict = state_dict.get_dict_with_prefix("in_proj_a.");
  if (a_state_dict.size() > 0 && !in_proj_a_->is_weight_loaded()) {
    in_proj_a_->load_state_dict(a_state_dict);
  }

  o_proj_->load_state_dict(state_dict.get_dict_with_prefix("out_proj."));
  if (torch::Tensor w = state_dict.get_tensor("norm.weight"); w.defined()) {
    norm_->load_state_dict(StateDict({{"weight", w}}));
  }
  weight::load_sharded_weight(state_dict,
                              "dt_bias",
                              /*dim=*/0,
                              static_cast<int32_t>(rank_),
                              static_cast<int32_t>(tp_size_),
                              dt_bias_,
                              dt_bias_is_loaded_);
  weight::load_sharded_weight(state_dict,
                              "A_log",
                              /*dim=*/0,
                              static_cast<int32_t>(rank_),
                              static_cast<int32_t>(tp_size_),
                              A_log_,
                              A_log_is_loaded_);
}

bool Qwen3_5GatedDeltaNetImpl::is_quantized() const {
  return in_proj_qkv_->uses_w8a8_dynamic_quant() ||
         in_proj_z_->uses_w8a8_dynamic_quant() ||
         in_proj_b_->uses_w8a8_dynamic_quant() ||
         in_proj_a_->uses_w8a8_dynamic_quant() ||
         o_proj_->dynamic_int8_weight_scale().has_value();
}

void Qwen3_5GatedDeltaNetImpl::ensure_packed_weights() const {
  const torch::Tensor qkv_w = in_proj_qkv_->weight();
  if (packed_weights_.conv_w.defined() &&
      packed_weights_.conv_w.device() == qkv_w.device()) {
    return;
  }
  const int64_t num_k_heads_per_shard = num_k_heads_ / tp_size_;
  const int64_t num_v_heads_per_shard = num_v_heads_ / tp_size_;
  // Graph capture can use a different stream from weight loading. Keep
  // read-only decode defaults alive with the layer across graph replays.
  constexpr int64_t kMaxDecodeBatch = 512;
  decode_accepted_ =
      torch::ones({kMaxDecodeBatch}, qkv_w.options().dtype(torch::kInt32));
  decode_initial_ =
      torch::ones({kMaxDecodeBatch}, qkv_w.options().dtype(torch::kBool));
  if (is_quantized()) {
    packed_weights_ = bangc::pack_gdn_recurrence_weights(conv1d_->weight(),
                                                         A_log_,
                                                         dt_bias_,
                                                         norm_->weight(),
                                                         hidden_size_,
                                                         num_k_heads_per_shard,
                                                         num_v_heads_per_shard,
                                                         output_gate_type_);
    if (in_proj_qkv_->uses_w8a8_dynamic_quant() &&
        in_proj_z_->uses_w8a8_dynamic_quant()) {
      const std::optional<torch::Tensor> qkv_smooth = in_proj_qkv_->smooth();
      const std::optional<torch::Tensor> z_smooth = in_proj_z_->smooth();
      const bool same_smooth =
          (!qkv_smooth.has_value() && !z_smooth.has_value()) ||
          (qkv_smooth.has_value() && z_smooth.has_value() &&
           torch::equal(*qkv_smooth, *z_smooth));
      if (same_smooth) {
        const int64_t qkv_rows = in_proj_qkv_->weight().size(0);
        const int64_t z_rows = in_proj_z_->weight().size(0);
        fused_qkvz_w_ =
            torch::cat({in_proj_qkv_->weight(), in_proj_z_->weight()},
                       /*dim=*/0)
                .contiguous();
        fused_qkvz_scale_ = torch::cat({in_proj_qkv_->weight_scale(),
                                        in_proj_z_->weight_scale()},
                                       /*dim=*/0)
                                .contiguous();
        fused_qkvz_smooth_ =
            qkv_smooth.has_value() ? *qkv_smooth : torch::Tensor();
        // Rebind original linear weights onto contiguous slices of the fused
        // storage so independent projection paths (e.g. Prefill/PCP) remain
        // valid without retaining a duplicate copy of QKV+Z weights.
        rebind_linear_weight_storage(
            in_proj_qkv_,
            fused_qkvz_w_.narrow(/*dim=*/0, /*start=*/0, qkv_rows),
            fused_qkvz_scale_.narrow(/*dim=*/0, /*start=*/0, qkv_rows));
        rebind_linear_weight_storage(
            in_proj_z_,
            fused_qkvz_w_.narrow(/*dim=*/0, /*start=*/qkv_rows, z_rows),
            fused_qkvz_scale_.narrow(/*dim=*/0, /*start=*/qkv_rows, z_rows));
      }
    }
    if (!in_proj_b_->uses_w8a8_dynamic_quant() &&
        !in_proj_a_->uses_w8a8_dynamic_quant()) {
      const int64_t b_rows = in_proj_b_->weight().size(0);
      const int64_t a_rows = in_proj_a_->weight().size(0);
      fused_ba_w_ =
          torch::cat({in_proj_b_->weight(), in_proj_a_->weight()}, /*dim=*/0)
              .contiguous();
      rebind_linear_weight_storage(
          in_proj_b_, fused_ba_w_.narrow(/*dim=*/0, /*start=*/0, b_rows));
      rebind_linear_weight_storage(
          in_proj_a_, fused_ba_w_.narrow(/*dim=*/0, /*start=*/b_rows, a_rows));
    }
    return;
  }
  packed_weights_ = bangc::pack_gdn_comm_weights(qkv_w,
                                                 in_proj_z_->weight(),
                                                 in_proj_b_->weight(),
                                                 in_proj_a_->weight(),
                                                 o_proj_->weight(),
                                                 conv1d_->weight(),
                                                 A_log_,
                                                 dt_bias_,
                                                 norm_->weight(),
                                                 num_k_heads_per_shard,
                                                 num_v_heads_per_shard,
                                                 output_gate_type_);
}

void Qwen3_5GatedDeltaNetImpl::verify_loaded_weights(
    const std::string& prefix) const {
  CHECK(conv1d_ && conv1d_->is_weight_loaded())
      << "Missing required weight after all shards loaded: " << prefix
      << "conv1d.weight";
  CHECK(in_proj_qkv_ && in_proj_qkv_->is_weight_loaded())
      << "Missing required weight after all shards loaded: " << prefix
      << "in_proj_qkv.weight";
  CHECK(in_proj_z_ && in_proj_z_->is_weight_loaded())
      << "Missing required weight after all shards loaded: " << prefix
      << "in_proj_z.weight";
  CHECK(in_proj_b_ && in_proj_b_->is_weight_loaded())
      << "Missing required weight after all shards loaded: " << prefix
      << "in_proj_b.weight";
  CHECK(in_proj_a_ && in_proj_a_->is_weight_loaded())
      << "Missing required weight after all shards loaded: " << prefix
      << "in_proj_a.weight";
  CHECK(o_proj_ && o_proj_->is_weight_loaded())
      << "Missing required weight after all shards loaded: " << prefix
      << "out_proj.weight";
  CHECK(dt_bias_is_loaded_)
      << "Missing required weight after all shards loaded: " << prefix
      << "dt_bias";
  CHECK(A_log_is_loaded_) << "Missing required weight after all shards loaded: "
                          << prefix << "A_log";
  ensure_packed_weights();
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::get_linear_state_indices(
    const ModelInputParams& input_params,
    const torch::Device& device) const {
  CHECK(!input_params.embedding.linear_state_ids.empty())
      << "linear_state_ids must be populated for gated delta net";
  if (input_params.embedding.linear_state_indices.defined()) {
    return input_params.embedding.linear_state_indices;
  }
  return torch::tensor(
      input_params.embedding.linear_state_ids,
      torch::TensorOptions().dtype(torch::kInt).device(device));
}

GdnLogicalSlots Qwen3_5GatedDeltaNetImpl::normalized_slots(
    const ModelInputParams& input_params,
    const AttentionMetadata& attn_metadata,
    const torch::Device& device,
    int64_t max_logical_slots,
    bangc::GdnDecodePlan* plan) const {
  GdnLogicalSlots local;
  auto& slots = attn_metadata.gdn_logical_slots;
  auto& cached = slots ? *slots : local;
  if (cached.capacity != max_logical_slots) {
    torch::Tensor raw_state_indices =
        get_linear_state_indices(input_params, device);
    CHECK_EQ(raw_state_indices.dim(), 1)
        << "Qwen3.5 MLU GDN linear_state_indices must be 1D";
    CHECK_EQ(raw_state_indices.device(), device)
        << "Qwen3.5 MLU GDN linear_state_indices must reside on the model "
           "device";
    CHECK(raw_state_indices.scalar_type() == torch::kInt32 ||
          raw_state_indices.scalar_type() == torch::kInt64)
        << "Qwen3.5 MLU GDN linear_state_indices must be int32 or int64";
    check_unique_positive_host_slots(input_params.embedding.linear_state_ids,
                                     max_logical_slots);
    const auto& embedding = input_params.embedding;
    auto reads = embedding.linear_state_read_indices;
    if (!reads.defined() && !embedding.linear_state_read_ids.empty() &&
        embedding.linear_state_read_ids != embedding.linear_state_ids) {
      reads = torch::tensor(embedding.linear_state_read_ids,
                            raw_state_indices.options());
    }
    cached.read_indices = torch::Tensor();
    cached.copy_destinations = torch::Tensor();
    cached.pcp_active_rows = torch::Tensor();
    const bool graph_replayable =
        input_params.enable_graph || torch_mlu::currentStreamCaptureStatus() !=
                                         torch_mlu::CaptureStatus::None;
    const bool host_reads_identical =
        !embedding.linear_state_read_ids.empty() &&
        embedding.linear_state_read_ids == embedding.linear_state_ids;
    const bool separate_reads = reads.defined() &&
                                !reads.is_same(raw_state_indices) &&
                                (graph_replayable || !host_reads_identical);
    if (separate_reads) {
      CHECK(reads.device() == device &&
            reads.sizes() == raw_state_indices.sizes());
      CHECK(reads.scalar_type() == torch::kInt32 ||
            reads.scalar_type() == torch::kInt64);
      if (plan && plan->try_normalize(reads,
                                      raw_state_indices,
                                      max_logical_slots,
                                      cached.read_indices,
                                      cached.copy_destinations)) {
        cached.logical_indices = cached.copy_destinations;
        cached.capacity = max_logical_slots;
        return cached;
      }
    }
    cached.logical_indices =
        normalize_logical_state_indices(raw_state_indices, max_logical_slots);
    if (separate_reads) {
      cached.copy_destinations = cached.logical_indices.to(torch::kLong);
      cached.read_indices =
          torch::where(cached.copy_destinations > 0,
                       normalize_logical_state_indices(reads, max_logical_slots)
                           .to(torch::kLong),
                       cached.copy_destinations);
    }
    cached.capacity = max_logical_slots;
  }
  return cached;
}

void Qwen3_5GatedDeltaNetImpl::prepare_verify_metadata(
    AttentionMetadata& metadata,
    const torch::Tensor& initial_ones) {
  // Host-only IDs must still be sanitized against each layer's cache capacity.
  if (!metadata.linear_state_indices.defined()) {
    return;
  }
  // Each GDN layer checks its physical checkpoint stride against this width.
  const int64_t width = metadata.max_query_len;
  metadata.derived_linear_state_indices = build_rebased_ssm_state_indices(
      metadata.linear_state_indices, /*checkpoint_stride=*/width, width);
  // Verify resumes from the accepted checkpoint. Padding is masked by slot ID.
  const int64_t requests = metadata.linear_state_indices.size(0);
  metadata.has_initial_states =
      requests <= initial_ones.numel()
          ? initial_ones.narrow(/*dim=*/0, /*start=*/0, requests)
          : torch::ones({requests}, initial_ones.options());
}

int64_t Qwen3_5GatedDeltaNetImpl::get_checkpoint_stride(
    const KVCache& kv_cache) const {
  torch::Tensor conv_cache = kv_cache.get_conv_cache();
  torch::Tensor ssm_cache = kv_cache.get_ssm_cache();
  CHECK_GT(conv_cache.size(0), 0)
      << "Qwen3.5 MLU GDN conv cache must have rows";
  CHECK(ssm_cache.size(0) >= conv_cache.size(0) &&
        ssm_cache.size(0) % conv_cache.size(0) == 0)
      << "Qwen3.5 MLU GDN SSM checkpoint layout mismatch";
  return ssm_cache.size(0) / conv_cache.size(0);
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
Qwen3_5GatedDeltaNetImpl::run_fused_gdn(
    const torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& residual,
    const std::optional<torch::Tensor>& input_norm_weight,
    double input_norm_eps,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    bangc::GdnDecodePlan* plan) {
  if (input_params.has_verification_queries()) {
    CHECK(attn_metadata.is_chunked_prefill)
        << "Qwen3.5 MLU GDN Spec Verify requires chunked-prefill Dense "
           "Validate Span";
  }

  const int64_t num_v_heads_per_shard = num_v_heads_ / tp_size_;
  const torch::Device device = hidden_states.device();

  // conv_cache is stored directly in [slots, state_len, channels] layout.
  torch::Tensor conv_cache = kv_cache.get_conv_cache();
  torch::Tensor ssm_cache = kv_cache.get_ssm_cache();
  bangc::check_gdn_cache(ssm_cache, device, num_v_heads_per_shard);
  const int64_t checkpoint_stride = get_checkpoint_stride(kv_cache);
  if (input_params.has_verification_queries()) {
    CHECK_EQ(checkpoint_stride, attn_metadata.max_query_len)
        << "Qwen3.5 MLU GDN Spec Verify checkpoint_stride must equal "
           "q_max_seq_len";
    const int64_t expected_conv_state_len =
        (attn_metadata.max_query_len - 1) + (conv_kernel_size_ - 1);
    CHECK_EQ(conv_cache.size(1), expected_conv_state_len)
        << "Qwen3.5 MLU GDN Spec Verify conv_state_len mismatch";
  }

  const int64_t max_logical_slots = conv_cache.size(0);
  const bool direct_decode =
      !input_params.has_verification_queries() && !attn_metadata.is_prefill &&
      !attn_metadata.is_chunked_prefill && checkpoint_stride == 1 &&
      !input_norm_weight.has_value() && num_v_heads_per_shard <= 64;
  bangc::GdnDecodePlan local;
  if (plan == nullptr) {
    plan = &local;
  }
  const auto io = normalized_slots(input_params,
                                   attn_metadata,
                                   device,
                                   max_logical_slots,
                                   direct_decode ? plan : nullptr);
  const auto& logical_state_indices = io.logical_indices;
  const auto& reads = io.read_indices;

  bangc::GdnPhase phase = bangc::GdnPhase::DECODE;
  int32_t fixed_query = 0;
  torch::Tensor slots;
  std::optional<torch::Tensor> starts = std::nullopt;
  std::optional<torch::Tensor> accepted = std::nullopt;
  std::optional<torch::Tensor> initial = std::nullopt;

  if (input_params.has_verification_queries()) {
    const int64_t q_max_seq_len = attn_metadata.max_query_len;
    const int64_t num_requests = logical_state_indices.size(0);
    torch::Tensor accepted_tokens = input_params.num_accepted_tokens;
    if (!accepted_tokens.defined()) {
      CHECK_EQ(q_max_seq_len, 1)
          << "Multi-token verification requires num_accepted_tokens";
      accepted_tokens = torch::ones(
          {num_requests}, logical_state_indices.options().dtype(torch::kInt32));
    }
    bangc::check_gdn_spec_metadata(hidden_states,
                                   num_requests,
                                   q_max_seq_len,
                                   attn_metadata.q_cu_seq_lens,
                                   accepted_tokens);
    if (attn_metadata.derived_linear_state_indices.defined()) {
      slots = attn_metadata.derived_linear_state_indices;
      initial = attn_metadata.has_initial_states;
    } else {
      slots = build_rebased_ssm_state_indices(
          logical_state_indices, checkpoint_stride, q_max_seq_len);
    }
    starts = attn_metadata.q_cu_seq_lens;
    accepted = accepted_tokens;
    phase = bangc::GdnPhase::VERIFY;
    fixed_query = static_cast<int32_t>(q_max_seq_len);
  } else if (attn_metadata.is_prefill || attn_metadata.is_chunked_prefill) {
    const int64_t num_requests = logical_state_indices.size(0);
    bangc::check_gdn_prefill_metadata(hidden_states,
                                      num_requests,
                                      attn_metadata.has_initial_states,
                                      attn_metadata.q_cu_seq_lens,
                                      attn_metadata.chunk_indices);
    slots = build_linear_state_base_indices(logical_state_indices,
                                            checkpoint_stride);
    starts = attn_metadata.q_cu_seq_lens;
    initial = attn_metadata.has_initial_states;
    phase = attn_metadata.is_mixed ? bangc::GdnPhase::MIXED
                                   : bangc::GdnPhase::PREFILL;
    fixed_query = 0;
  } else {
    CHECK_EQ(logical_state_indices.size(0), hidden_states.size(0))
        << "Qwen3.5 MLU GDN decode requires one state slot per token";
    slots = checkpoint_stride == 1
                ? logical_state_indices
                : build_linear_state_base_indices(logical_state_indices,
                                                  checkpoint_stride);
    phase = bangc::GdnPhase::DECODE;
    fixed_query = 1;
  }

  ensure_packed_weights();
  torch::Tensor decode_reads;
  torch::Tensor conflict_flag;
  const int64_t batch = logical_state_indices.numel();
  const std::optional<torch::Tensor> o_proj_weight_scale =
      o_proj_->dynamic_int8_weight_scale();
  const torch::Tensor o_proj_smooth =
      o_proj_->smooth().value_or(torch::Tensor());
  const bool use_quant_recurrence =
      is_quantized() && o_proj_weight_scale.has_value() &&
      !o_proj_->bias().has_value() && checkpoint_stride == 1 &&
      hidden_states.size(0) == batch &&
      (!input_norm_weight.has_value() || !input_norm_weight->defined()) &&
      slots.dim() == 1 &&
      bangc::supports_gdn_recurrence_quant(
          packed_weights_, batch, phase, fixed_query, o_proj_smooth);
  if (reads.defined() && direct_decode && batch > 0 &&
      batch <= decode_accepted_.numel()) {
    accepted = decode_accepted_.narrow(0, 0, batch);
    initial = decode_initial_.narrow(0, 0, batch);
    if (use_quant_recurrence) {
      std::tie(decode_reads, conflict_flag) =
          plan->prepare_inline(reads, io.copy_destinations);
    } else {
      decode_reads =
          plan->prepare(reads, io.copy_destinations, conv_cache, ssm_cache);
    }
  } else if (reads.defined()) {
    const auto& dst = io.copy_destinations;
    const auto& src = reads;
    conv_cache.index_copy_(0, dst, conv_cache.index_select(0, src));
    auto state = ssm_cache.view({max_logical_slots,
                                 checkpoint_stride,
                                 num_v_heads_per_shard,
                                 head_v_dim_,
                                 head_k_dim_});
    state.index_copy_(0, dst, state.index_select(0, src));
  }

  if (is_quantized()) {
    torch::Tensor proj_input = hidden_states;
    std::optional<torch::Tensor> residual_out = std::nullopt;
    if (input_norm_weight.has_value() && input_norm_weight->defined()) {
      if (hidden_states.size(0) == 0) {
        residual_out = (residual.has_value() && residual->defined())
                           ? *residual
                           : hidden_states;
      } else {
        kernel::GemmaRMSNormParams norm_params;
        norm_params.x = hidden_states;
        norm_params.gamma = *input_norm_weight;
        norm_params.epsilon = input_norm_eps;
        if (residual.has_value() && residual->defined()) {
          norm_params.residual = *residual;
          norm_params.residual_out = torch::empty_like(hidden_states);
        }
        kernel::gemma_rms_norm(norm_params);
        proj_input = std::move(norm_params.norm_out);
        residual_out = norm_params.residual_out.has_value()
                           ? std::move(norm_params.residual_out)
                           : std::optional<torch::Tensor>(hidden_states);
      }
    }

    if (proj_input.size(0) == 0) {
      const torch::TensorOptions bf16_opts =
          proj_input.options().dtype(torch::kBFloat16);
      torch::Tensor empty_qkv =
          torch::empty({0, packed_weights_.conv_channels}, bf16_opts);
      torch::Tensor empty_z =
          torch::empty({0, packed_weights_.value_size}, bf16_opts);
      torch::Tensor empty_ba =
          torch::empty({0, num_v_heads_per_shard}, bf16_opts);
      (void)bangc::gdn_recurrence_forward(empty_qkv,
                                          empty_z,
                                          empty_ba,
                                          empty_ba,
                                          packed_weights_,
                                          conv_cache,
                                          ssm_cache,
                                          logical_state_indices,
                                          slots,
                                          starts,
                                          accepted,
                                          initial,
                                          phase,
                                          fixed_query,
                                          std::nullopt,
                                          decode_reads);
      return {torch::empty({0, hidden_size_}, proj_input.options()),
              residual_out};
    }

    torch::Tensor qkv;
    torch::Tensor z;
    torch::Tensor qkvz_holder;
    torch::Tensor b;
    torch::Tensor a;
    torch::Tensor ba_holder;
    if (fused_qkvz_w_.defined() && fused_ba_w_.defined() &&
        bangc::supports_gdn_w8a8_inproj(proj_input,
                                        fused_qkvz_w_,
                                        fused_qkvz_scale_,
                                        fused_qkvz_smooth_,
                                        fused_ba_w_)) {
      std::tie(qkvz_holder, ba_holder) =
          bangc::gdn_w8a8_inproj_forward(proj_input,
                                         fused_qkvz_w_,
                                         fused_qkvz_scale_,
                                         fused_qkvz_smooth_,
                                         fused_ba_w_);
      qkv = qkvz_holder.narrow(/*dim=*/1,
                               /*start=*/0,
                               packed_weights_.conv_channels);
      z = qkvz_holder.narrow(/*dim=*/1,
                             /*start=*/packed_weights_.conv_channels,
                             packed_weights_.value_size);
      b = ba_holder.narrow(/*dim=*/1, /*start=*/0, num_v_heads_per_shard);
      a = ba_holder.narrow(
          /*dim=*/1, /*start=*/num_v_heads_per_shard, num_v_heads_per_shard);
    } else {
      if (fused_qkvz_w_.defined()) {
        kernel::ScaledQuantizeParams quant_params;
        quant_params.x = proj_input;
        if (fused_qkvz_smooth_.defined()) {
          quant_params.smooth = fused_qkvz_smooth_;
        }
        auto [x_q, x_scale] = kernel::scaled_quantize(quant_params);
        kernel::ScaledMatmulParams mm_params;
        mm_params.a = x_q;
        mm_params.b = fused_qkvz_w_;
        mm_params.a_scale = x_scale;
        mm_params.b_scale = fused_qkvz_scale_;
        mm_params.output_dtype = proj_input.scalar_type();
        mm_params.a_quant_bit_size = 8;
        mm_params.beta = 0.0;
        qkvz_holder = kernel::scaled_matmul(mm_params);
        qkv = qkvz_holder.narrow(/*dim=*/1,
                                 /*start=*/0,
                                 packed_weights_.conv_channels);
        z = qkvz_holder.narrow(/*dim=*/1,
                               /*start=*/packed_weights_.conv_channels,
                               packed_weights_.value_size);
      } else {
        qkv = in_proj_qkv_->forward(proj_input);
        z = in_proj_z_->forward(proj_input);
      }

      if (fused_ba_w_.defined()) {
        ba_holder = torch::linear(proj_input, fused_ba_w_);
        b = ba_holder.narrow(/*dim=*/1, /*start=*/0, num_v_heads_per_shard);
        a = ba_holder.narrow(
            /*dim=*/1, /*start=*/num_v_heads_per_shard, num_v_heads_per_shard);
      } else {
        b = in_proj_b_->forward(proj_input);
        a = in_proj_a_->forward(proj_input);
      }
    }

    if (use_quant_recurrence) {
      auto [y_q, y_scale] =
          bangc::gdn_recurrence_quant_forward(qkv,
                                              z,
                                              b,
                                              a,
                                              packed_weights_,
                                              conv_cache,
                                              ssm_cache,
                                              logical_state_indices,
                                              slots,
                                              accepted,
                                              initial,
                                              o_proj_smooth,
                                              decode_reads,
                                              conflict_flag);
      kernel::ScaledMatmulParams mm_params;
      mm_params.a = y_q;
      mm_params.b = o_proj_->weight();
      mm_params.a_scale = y_scale;
      mm_params.b_scale = *o_proj_weight_scale;
      mm_params.output_dtype = proj_input.scalar_type();
      mm_params.a_quant_bit_size = 8;
      mm_params.beta = 0.0;
      torch::Tensor output = kernel::scaled_matmul(mm_params);
      if (tp_size_ > 1) {
        output = parallel_state::reduce(output, tp_group_);
      }
      return {output, residual_out};
    }

    torch::Tensor y = bangc::gdn_recurrence_forward(qkv,
                                                    z,
                                                    b,
                                                    a,
                                                    packed_weights_,
                                                    conv_cache,
                                                    ssm_cache,
                                                    logical_state_indices,
                                                    slots,
                                                    starts,
                                                    accepted,
                                                    initial,
                                                    phase,
                                                    fixed_query,
                                                    std::nullopt,
                                                    decode_reads);
    torch::Tensor output;
    if (o_proj_weight_scale.has_value() && !o_proj_->bias().has_value() &&
        bangc::supports_w8a8_fused_linear(
            y, o_proj_->weight(), *o_proj_weight_scale, o_proj_smooth)) {
      output = bangc::w8a8_fused_linear_forward(
          y, o_proj_->weight(), *o_proj_weight_scale, o_proj_smooth);
      if (tp_size_ > 1) {
        output = parallel_state::reduce(output, tp_group_);
      }
    } else {
      output = o_proj_->forward(y);
    }
    return {output, residual_out};
  }

  auto [output, residual_out] = bangc::gdn_comm_forward(hidden_states,
                                                        residual,
                                                        input_norm_weight,
                                                        input_norm_eps,
                                                        packed_weights_,
                                                        conv_cache,
                                                        ssm_cache,
                                                        logical_state_indices,
                                                        slots,
                                                        starts,
                                                        accepted,
                                                        initial,
                                                        phase,
                                                        fixed_query,
                                                        std::nullopt,
                                                        decode_reads);
  if (tp_size_ > 1) {
    output = parallel_state::reduce(output, tp_group_);
  }
  return {output, residual_out};
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::forward(
    const torch::Tensor& hidden_states,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    bangc::GdnDecodePlan* plan) {
  auto [output, unused_residual] =
      run_fused_gdn(hidden_states,
                    /*residual=*/std::nullopt,
                    /*input_norm_weight=*/std::nullopt,
                    rms_norm_eps_,
                    attn_metadata,
                    kv_cache,
                    input_params,
                    plan);
  (void)unused_residual;
  return output;
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
Qwen3_5GatedDeltaNetImpl::forward_with_input_norm(
    const torch::Tensor& hidden_states,
    const std::optional<torch::Tensor>& residual,
    const torch::Tensor& input_norm_weight,
    double input_norm_eps,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params) {
  return run_fused_gdn(hidden_states,
                       residual,
                       input_norm_weight,
                       input_norm_eps,
                       attn_metadata,
                       kv_cache,
                       input_params);
}

}  // namespace layer
}  // namespace xllm
