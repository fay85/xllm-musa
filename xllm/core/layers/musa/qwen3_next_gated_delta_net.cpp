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

#include "layers/musa/qwen3_next_gated_delta_net.h"
#include <mutex>
#include <unordered_map>

#include <glog/logging.h>

namespace xllm {
namespace layer {

namespace {

constexpr int64_t kPersistentMergeMaxRows = 256;

}  // namespace

Qwen3NextGatedDeltaNetImpl::Qwen3NextGatedDeltaNetImpl(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options)
    : Qwen3NextGatedDeltaNetImpl(args,
                                 quant_args,
                                 parallel_args,
                                 options,
                                 /*init_projections=*/true) {}

Qwen3NextGatedDeltaNetImpl::Qwen3NextGatedDeltaNetImpl(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options,
    bool init_projections)
    : Qwen3GatedDeltaNetBaseImpl(args, quant_args, parallel_args, options) {
  if (init_projections) {
    init_next_projections(args, quant_args, parallel_args, options);
  }
}

void Qwen3NextGatedDeltaNetImpl::init_next_projections(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options) {
  // QKVZ projection used by Qwen3-Next linear attention.
  qkvz_proj_ = register_module("in_proj_qkvz",
                               ColumnParallelLinear(args.hidden_size(),
                                                    k_size_ * 2 + v_size_ * 2,
                                                    /*bias=*/false,
                                                    /*gather_output=*/false,
                                                    quant_args,
                                                    parallel_args.tp_group_,
                                                    options));
  // BA projection used to derive gating and beta terms.
  ba_proj_ = register_module("in_proj_ba",
                             ColumnParallelLinear(args.hidden_size(),
                                                  num_v_heads_ * 2,
                                                  /*bias=*/false,
                                                  /*gather_output=*/false,
                                                  quant_args,
                                                  parallel_args.tp_group_,
                                                  options));
}

bool Qwen3NextGatedDeltaNetImpl::supports_fp8_input() const {
  return qkvz_proj_->supports_block_fp8_quantized_input() ||
         ba_proj_->supports_block_fp8_quantized_input();
}

namespace {
struct MergedQkvzBaEntry {
  torch::Tensor weight;
  int64_t qkvz_out_dim{0};
};

MergedQkvzBaEntry get_or_build_merged_qkvz_ba(
    const Qwen3NextGatedDeltaNetImpl* self,
    int64_t tp_size,
    const ColumnParallelLinear& qkvz_proj,
    const ColumnParallelLinear& ba_proj) {
  static std::mutex mu;
  static std::unordered_map<const Qwen3NextGatedDeltaNetImpl*, MergedQkvzBaEntry> cache;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(self);
    if (it != cache.end()) {
      return it->second;
    }
  }
  MergedQkvzBaEntry entry;
  const auto qkvz_w = qkvz_proj->weight();
  const auto ba_w = ba_proj->weight();
  const auto qkvz_b = qkvz_proj->bias();
  const auto ba_b = ba_proj->bias();
  if (tp_size == 1 && qkvz_w.defined() && ba_w.defined() &&
      qkvz_w.scalar_type() == torch::kBFloat16 &&
      ba_w.scalar_type() == torch::kBFloat16 &&
      !qkvz_proj->supports_block_fp8_quantized_input() &&
      !ba_proj->supports_block_fp8_quantized_input() &&
      (!qkvz_b.has_value() || !qkvz_b->defined()) &&
      (!ba_b.has_value() || !ba_b->defined())) {
    entry.qkvz_out_dim = qkvz_w.size(0);
    entry.weight = torch::cat({qkvz_w, ba_w}, /*dim=*/0).contiguous();
    LOG_FIRST_N(INFO, 1) << "[GDN_MERGED_QKVZ_BA] enabled merged BF16 qkvz+ba GEMM out_dim="
                         << entry.weight.size(0);
  }
  std::lock_guard<std::mutex> lk(mu);
  cache.emplace(self, entry);
  return entry;
}
}  // namespace

std::pair<torch::Tensor, torch::Tensor>
Qwen3NextGatedDeltaNetImpl::project_decode_inputs(
    const NormalizedHiddenStates& hidden_states) {
  auto entry = get_or_build_merged_qkvz_ba(this, tp_size_, qkvz_proj_, ba_proj_);
  if (entry.weight.defined()) {
    const auto out = torch::nn::functional::linear(hidden_states.values, entry.weight);
    auto qkvz = out.slice(/*dim=*/-1, 0, entry.qkvz_out_dim);
    auto ba = out.slice(/*dim=*/-1, entry.qkvz_out_dim, out.size(-1));
    return {qkvz.view({qkvz.size(0), -1, qkvz.size(-1)}),
            ba.view({ba.size(0), -1, ba.size(-1)})};
  }
  auto qkvz = project_input(qkvz_proj_, hidden_states);
  auto ba = project_input(ba_proj_, hidden_states);
  return {qkvz.view({qkvz.size(0), -1, qkvz.size(-1)}),
          ba.view({ba.size(0), -1, ba.size(-1)})};
}

std::pair<torch::Tensor, torch::Tensor>
Qwen3NextGatedDeltaNetImpl::project_flat_inputs(
    const NormalizedHiddenStates& hidden_states) {
  auto entry = get_or_build_merged_qkvz_ba(this, tp_size_, qkvz_proj_, ba_proj_);
  if (entry.weight.defined()) {
    const auto out = torch::nn::functional::linear(hidden_states.values, entry.weight);
    return {out.slice(/*dim=*/-1, 0, entry.qkvz_out_dim),
            out.slice(/*dim=*/-1, entry.qkvz_out_dim, out.size(-1))};
  }
  return {project_input(qkvz_proj_, hidden_states),
          project_input(ba_proj_, hidden_states)};
}

torch::Tensor Qwen3NextGatedDeltaNetImpl::fusable_ba_weight() const {
  static const bool merge_qkvz_ba_spec = []() {
    const char* env = std::getenv("XLLM_GDN_MERGE_QKVZ_BA_SPEC");
    return env != nullptr && env[0] == '1';
  }();
  if (merge_qkvz_ba_spec) {
    return torch::Tensor();
  }
  const torch::Tensor weight = ba_proj_->weight();
  const std::optional<torch::Tensor> bias = ba_proj_->bias();
  if (tp_size_ != 1 || !weight.defined() ||
      weight.scalar_type() != torch::kBFloat16 ||
      (bias.has_value() && bias->defined())) {
    return torch::Tensor();
  }
  return weight;
}

torch::Tensor Qwen3NextGatedDeltaNetImpl::project_qkvz(
    const NormalizedHiddenStates& hidden_states) {
  return project_input(qkvz_proj_, hidden_states);
}

torch::Tensor Qwen3NextGatedDeltaNetImpl::project_ba(
    const NormalizedHiddenStates& hidden_states) {
  return project_input(ba_proj_, hidden_states);
}

void Qwen3NextGatedDeltaNetImpl::load_state_dict(const StateDict& state_dict) {
  load_projection_state_dict(state_dict);
  load_common_state_dict(state_dict);
}

void Qwen3NextGatedDeltaNetImpl::load_projection_state_dict(
    const StateDict& state_dict) {
  auto qkvz_state_dict = state_dict.get_dict_with_prefix("in_proj_qkvz.");
  if (qkvz_state_dict.size() > 0) {
    qkvz_proj_->load_state_dict(qkvz_state_dict);
  }

  auto ba_state_dict = state_dict.get_dict_with_prefix("in_proj_ba.");
  if (ba_state_dict.size() > 0) {
    ba_proj_->load_state_dict(ba_state_dict);
  }
}

void Qwen3NextGatedDeltaNetImpl::verify_loaded_weights(
    const std::string& prefix) const {
  verify_projection_weights(prefix);
  verify_common_loaded_weights(prefix);
}

void Qwen3NextGatedDeltaNetImpl::verify_projection_weights(
    const std::string& prefix) const {
  CHECK(qkvz_proj_ && qkvz_proj_->is_weight_loaded())
      << "Missing required weight after all shards loaded: " << prefix
      << "in_proj_qkvz.weight";
  CHECK(ba_proj_ && ba_proj_->is_weight_loaded())
      << "Missing required weight after all shards loaded: " << prefix
      << "in_proj_ba.weight";
}

Qwen3_5GatedDeltaNetImpl::Qwen3_5GatedDeltaNetImpl(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options)
    : Qwen3NextGatedDeltaNetImpl(args,
                                 quant_args,
                                 parallel_args,
                                 options,
                                 /*init_projections=*/false) {
  if (tp_size_ == 1) {
    init_next_projections(args, quant_args, parallel_args, options);
    return;
  }
  // TP>1 keeps separate projections because in_proj_qkv shards q, k and v
  // independently.
  in_proj_qkv_ = register_module("in_proj_qkv",
                                 ColumnParallelLinear(args.hidden_size(),
                                                      k_size_ * 2 + v_size_,
                                                      /*bias=*/false,
                                                      /*gather_output=*/false,
                                                      quant_args,
                                                      parallel_args.tp_group_,
                                                      options));
  in_proj_z_ = register_module("in_proj_z",
                               ColumnParallelLinear(args.hidden_size(),
                                                    v_size_,
                                                    /*bias=*/false,
                                                    /*gather_output=*/false,
                                                    quant_args,
                                                    parallel_args.tp_group_,
                                                    options));
  in_proj_b_ = register_module("in_proj_b",
                               ColumnParallelLinear(args.hidden_size(),
                                                    num_v_heads_,
                                                    /*bias=*/false,
                                                    /*gather_output=*/false,
                                                    quant_args,
                                                    parallel_args.tp_group_,
                                                    options));
  in_proj_a_ = register_module("in_proj_a",
                               ColumnParallelLinear(args.hidden_size(),
                                                    num_v_heads_,
                                                    /*bias=*/false,
                                                    /*gather_output=*/false,
                                                    quant_args,
                                                    parallel_args.tp_group_,
                                                    options));
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::merge_qkvz_from_split_activations(
    const torch::Tensor& qkv,
    const torch::Tensor& z) const {
  CHECK_EQ(qkv.dim(), 3) << "Expected qkv activation to be 3D, got "
                         << qkv.sizes();
  CHECK_EQ(z.dim(), 3) << "Expected z activation to be 3D, got " << z.sizes();
  CHECK_EQ(qkv.size(0), z.size(0)) << "qkv/z batch size mismatch.";
  CHECK_EQ(qkv.size(1), z.size(1)) << "qkv/z sequence size mismatch.";
  CHECK_EQ(qkv.size(2), (2 * k_size_ + v_size_) / tp_size_)
      << "Unexpected qkv hidden size for Qwen3.5.";
  CHECK_EQ(z.size(2), v_size_ / tp_size_)
      << "Unexpected z hidden size for Qwen3.5.";
  CHECK_GT(num_k_heads_, 0) << "linear_num_key_heads must be positive.";
  CHECK_EQ(num_v_heads_ % num_k_heads_, 0)
      << "linear_num_value_heads must be divisible by linear_num_key_heads.";

  const int64_t bs = qkv.size(0);
  const int64_t seqlen = qkv.size(1);
  const int64_t local_k_heads = num_k_heads_ / tp_size_;
  const int64_t local_v_heads = num_v_heads_ / tp_size_;
  const int64_t num_v_heads_per_k = num_v_heads_ / num_k_heads_;
  const int64_t head_v_part = num_v_heads_per_k * head_v_dim_;

  auto qkv_split =
      torch::split(qkv,
                   {k_size_ / tp_size_, k_size_ / tp_size_, v_size_ / tp_size_},
                   /*dim=*/2);
  auto q = qkv_split[0].view({bs, seqlen, local_k_heads, head_k_dim_});
  auto k = qkv_split[1].view({bs, seqlen, local_k_heads, head_k_dim_});
  auto v = qkv_split[2].view({bs, seqlen, local_v_heads, head_v_dim_});
  auto z_view = z.view({bs, seqlen, local_v_heads, head_v_dim_});

  v = v.view({bs, seqlen, local_k_heads, head_v_part});
  z_view = z_view.view({bs, seqlen, local_k_heads, head_v_part});

  const int64_t m = bs * seqlen;
  const int64_t total_last_dim = 2 * head_k_dim_ + 2 * head_v_part;
  const int64_t flat_dim = local_k_heads * total_last_dim;
  if (m > kPersistentMergeMaxRows) {
    return torch::cat({q, k, v, z_view}, /*dim=*/-1)
        .view({bs, seqlen, flat_dim})
        .contiguous();
  }
  const bool needs_realloc =
      !qkvz_merge_buf_.defined() ||
      qkvz_merge_buf_.size(0) != kPersistentMergeMaxRows ||
      qkvz_merge_buf_.size(1) != flat_dim ||
      qkvz_merge_buf_.scalar_type() != qkv.scalar_type() ||
      qkvz_merge_buf_.device() != qkv.device();
  if (needs_realloc) {
    qkvz_merge_buf_ =
        torch::empty({kPersistentMergeMaxRows, flat_dim}, qkv.options());
  }
  auto buf_4d = qkvz_merge_buf_.narrow(/*dim=*/0, /*start=*/0, /*length=*/m)
                    .view({m, local_k_heads, total_last_dim});
  buf_4d.narrow(/*dim=*/-1, /*start=*/0, /*length=*/head_k_dim_)
      .copy_(q.reshape({m, local_k_heads, head_k_dim_}));
  buf_4d.narrow(/*dim=*/-1, head_k_dim_, head_k_dim_)
      .copy_(k.reshape({m, local_k_heads, head_k_dim_}));
  buf_4d.narrow(/*dim=*/-1, 2 * head_k_dim_, head_v_part)
      .copy_(v.reshape({m, local_k_heads, head_v_part}));
  buf_4d.narrow(/*dim=*/-1, 2 * head_k_dim_ + head_v_part, head_v_part)
      .copy_(z_view.reshape({m, local_k_heads, head_v_part}));
  return qkvz_merge_buf_.narrow(/*dim=*/0, /*start=*/0, /*length=*/m)
      .view({bs, seqlen, flat_dim});
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::merge_ba_from_split_activations(
    const torch::Tensor& b,
    const torch::Tensor& a) const {
  CHECK_EQ(b.dim(), 3) << "Expected b activation to be 3D, got " << b.sizes();
  CHECK_EQ(a.dim(), 3) << "Expected a activation to be 3D, got " << a.sizes();
  CHECK_EQ(b.size(0), a.size(0)) << "b/a batch size mismatch.";
  CHECK_EQ(b.size(1), a.size(1)) << "b/a sequence size mismatch.";
  CHECK_EQ(b.size(2), num_v_heads_ / tp_size_)
      << "Unexpected b hidden size for Qwen3.5.";
  CHECK_EQ(a.size(2), num_v_heads_ / tp_size_)
      << "Unexpected a hidden size for Qwen3.5.";
  CHECK_GT(num_k_heads_, 0) << "linear_num_key_heads must be positive.";
  CHECK_EQ(num_v_heads_ % num_k_heads_, 0)
      << "linear_num_value_heads must be divisible by linear_num_key_heads.";

  const int64_t bs = b.size(0);
  const int64_t seqlen = b.size(1);
  const int64_t local_k_heads = num_k_heads_ / tp_size_;
  const int64_t num_v_heads_per_k = num_v_heads_ / num_k_heads_;

  auto b_view = b.view({bs, seqlen, local_k_heads, num_v_heads_per_k});
  auto a_view = a.view({bs, seqlen, local_k_heads, num_v_heads_per_k});

  const int64_t rows = bs * seqlen;
  const int64_t total_last_dim = 2 * num_v_heads_per_k;
  const int64_t flat_dim = local_k_heads * total_last_dim;
  if (rows > kPersistentMergeMaxRows) {
    return torch::cat({b_view, a_view}, /*dim=*/-1)
        .view({bs, seqlen, flat_dim})
        .contiguous();
  }
  const bool needs_realloc = !ba_merge_buf_.defined() ||
                             ba_merge_buf_.size(0) != kPersistentMergeMaxRows ||
                             ba_merge_buf_.size(1) != flat_dim ||
                             ba_merge_buf_.scalar_type() != b.scalar_type() ||
                             ba_merge_buf_.device() != b.device();
  if (needs_realloc) {
    ba_merge_buf_ =
        torch::empty({kPersistentMergeMaxRows, flat_dim}, b.options());
  }
  auto buf_4d = ba_merge_buf_.narrow(/*dim=*/0, /*start=*/0, /*length=*/rows)
                    .view({rows, local_k_heads, total_last_dim});
  buf_4d.narrow(/*dim=*/-1, /*start=*/0, /*length=*/num_v_heads_per_k)
      .copy_(b_view.reshape({rows, local_k_heads, num_v_heads_per_k}));
  buf_4d.narrow(/*dim=*/-1, num_v_heads_per_k, num_v_heads_per_k)
      .copy_(a_view.reshape({rows, local_k_heads, num_v_heads_per_k}));
  return ba_merge_buf_.narrow(/*dim=*/0, /*start=*/0, /*length=*/rows)
      .view({bs, seqlen, flat_dim});
}

bool Qwen3_5GatedDeltaNetImpl::supports_fp8_input() const {
  if (use_merged_projections()) {
    return Qwen3NextGatedDeltaNetImpl::supports_fp8_input();
  }
  return in_proj_qkv_->supports_block_fp8_quantized_input() ||
         in_proj_z_->supports_block_fp8_quantized_input() ||
         in_proj_b_->supports_block_fp8_quantized_input() ||
         in_proj_a_->supports_block_fp8_quantized_input();
}

std::pair<torch::Tensor, torch::Tensor>
Qwen3_5GatedDeltaNetImpl::project_decode_inputs(
    const NormalizedHiddenStates& hidden_states) {
  if (use_merged_projections()) {
    return Qwen3NextGatedDeltaNetImpl::project_decode_inputs(hidden_states);
  }
  const auto reshape_projection = [](const torch::Tensor& projection) {
    return projection.view({projection.size(0), -1, projection.size(-1)});
  };
  auto qkv = reshape_projection(project_input(in_proj_qkv_, hidden_states));
  auto z_proj = reshape_projection(project_input(in_proj_z_, hidden_states));
  auto b_proj = reshape_projection(project_input(in_proj_b_, hidden_states));
  auto a_proj = reshape_projection(project_input(in_proj_a_, hidden_states));
  return {merge_qkvz_from_split_activations(qkv, z_proj),
          merge_ba_from_split_activations(b_proj, a_proj)};
}

std::pair<torch::Tensor, torch::Tensor>
Qwen3_5GatedDeltaNetImpl::project_flat_inputs(
    const NormalizedHiddenStates& hidden_states) {
  if (use_merged_projections()) {
    return Qwen3NextGatedDeltaNetImpl::project_flat_inputs(hidden_states);
  }
  auto qkv = project_input(in_proj_qkv_, hidden_states).unsqueeze(0);
  auto z_proj = project_input(in_proj_z_, hidden_states).unsqueeze(0);
  auto b_proj = project_input(in_proj_b_, hidden_states).unsqueeze(0);
  auto a_proj = project_input(in_proj_a_, hidden_states).unsqueeze(0);
  auto qkvz = merge_qkvz_from_split_activations(qkv, z_proj);
  auto ba = merge_ba_from_split_activations(b_proj, a_proj);
  const int64_t num_tokens = hidden_states.values.size(0);
  return {qkvz.view({num_tokens, qkvz.size(-1)}).contiguous(),
          ba.view({num_tokens, ba.size(-1)}).contiguous()};
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::fusable_ba_weight() const {
  if (!use_merged_projections()) {
    return torch::Tensor();
  }
  return Qwen3NextGatedDeltaNetImpl::fusable_ba_weight();
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::project_qkvz(
    const NormalizedHiddenStates& hidden_states) {
  if (use_merged_projections()) {
    return Qwen3NextGatedDeltaNetImpl::project_qkvz(hidden_states);
  }
  auto qkv = project_input(in_proj_qkv_, hidden_states).unsqueeze(0);
  auto z_proj = project_input(in_proj_z_, hidden_states).unsqueeze(0);
  auto qkvz = merge_qkvz_from_split_activations(qkv, z_proj);
  const int64_t num_tokens = hidden_states.values.size(0);
  return qkvz.view({num_tokens, qkvz.size(-1)}).contiguous();
}

torch::Tensor Qwen3_5GatedDeltaNetImpl::project_ba(
    const NormalizedHiddenStates& hidden_states) {
  if (use_merged_projections()) {
    return Qwen3NextGatedDeltaNetImpl::project_ba(hidden_states);
  }
  auto b_proj = project_input(in_proj_b_, hidden_states).unsqueeze(0);
  auto a_proj = project_input(in_proj_a_, hidden_states).unsqueeze(0);
  auto ba = merge_ba_from_split_activations(b_proj, a_proj);
  const int64_t num_tokens = hidden_states.values.size(0);
  return ba.view({num_tokens, ba.size(-1)}).contiguous();
}

void Qwen3_5GatedDeltaNetImpl::load_projection_state_dict(
    const StateDict& state_dict) {
  if (use_merged_projections()) {
    if (!qkvz_proj_->is_weight_loaded()) {
      qkvz_proj_->load_state_dict(state_dict,
                                  /*prefixes=*/{"in_proj_qkv.", "in_proj_z."});
    }
    if (!ba_proj_->is_weight_loaded()) {
      ba_proj_->load_state_dict(state_dict,
                                /*prefixes=*/{"in_proj_b.", "in_proj_a."});
    }
    return;
  }

  auto in_proj_qkv_state_dict = state_dict.get_dict_with_prefix("in_proj_qkv.");
  if (in_proj_qkv_state_dict.size() > 0) {
    in_proj_qkv_->load_state_dict(
        in_proj_qkv_state_dict,
        /*shard_tensor_count=*/3,
        /*shard_sizes=*/
        {k_size_ / tp_size_, k_size_ / tp_size_, v_size_ / tp_size_});
  }

  auto in_proj_z_state_dict = state_dict.get_dict_with_prefix("in_proj_z.");
  if (in_proj_z_state_dict.size() > 0) {
    in_proj_z_->load_state_dict(in_proj_z_state_dict);
  }

  auto in_proj_b_state_dict = state_dict.get_dict_with_prefix("in_proj_b.");
  if (in_proj_b_state_dict.size() > 0) {
    in_proj_b_->load_state_dict(in_proj_b_state_dict);
  }

  auto in_proj_a_state_dict = state_dict.get_dict_with_prefix("in_proj_a.");
  if (in_proj_a_state_dict.size() > 0) {
    in_proj_a_->load_state_dict(in_proj_a_state_dict);
  }
}

void Qwen3_5GatedDeltaNetImpl::verify_projection_weights(
    const std::string& prefix) const {
  if (use_merged_projections()) {
    Qwen3NextGatedDeltaNetImpl::verify_projection_weights(prefix);
    return;
  }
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
}

}  // namespace layer
}  // namespace xllm
