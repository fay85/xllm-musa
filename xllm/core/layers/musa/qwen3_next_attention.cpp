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

#include "layers/musa/qwen3_next_attention.h"

#include <glog/logging.h>

#include <cmath>
#include <tuple>

#include "core/kernels/musa/global_capture_instance.h"
#include "core/kernels/musa/mrope.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/layers/musa/pcp_context.h"
#include "core/util/env_var.h"

namespace xllm {
namespace layer {
namespace {

bool fused_qk_norm_rope_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_FUSED_QK_NORM_ROPE", true);
  return enabled;
}

bool pcp_kv_expect_after_qkv_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_PCP_KV_EXPECT_AFTER_QKV", true);
  return enabled;
}

bool fused_qk_norm_mrope_fp8_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_FUSED_QK_NORM_MROPE_FP8", true);
  return enabled;
}

}  // namespace

Qwen3NextAttentionImpl::Qwen3NextAttentionImpl(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options,
    int32_t layer_id) {
  const int64_t tp_size = parallel_args.tp_group_->world_size();
  const int64_t total_num_heads = args.n_heads();
  const int64_t total_num_kv_heads = args.n_kv_heads().value_or(args.n_heads());
  layer_id_ = layer_id;
  rank_ = parallel_args.tp_group_->rank();
  CHECK(total_num_heads % tp_size == 0);
  num_heads_ = total_num_heads / tp_size;

  if (total_num_kv_heads >= tp_size) {
    CHECK(total_num_kv_heads % tp_size == 0);
    num_kv_heads_ = total_num_kv_heads / tp_size;
    num_kv_head_replicas_ = 1;
  } else {
    CHECK(tp_size % total_num_kv_heads == 0);
    num_kv_heads_ = 1;
    num_kv_head_replicas_ = tp_size / total_num_kv_heads;
  }

  head_dim_ = args.head_dim();
  q_size_ = num_heads_ * head_dim_;
  kv_size_ = num_kv_heads_ * head_dim_;
  scaling_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));
  attn_output_gate_ = args.attn_output_gate();
  // 1. QKV linear
  qkv_proj_ = register_module(
      "qkv_proj",
      QKVParallelLinear(args.hidden_size(),
                        attn_output_gate_ ? num_heads_ * 2 : num_heads_,
                        num_kv_heads_,
                        args.head_dim(),
                        num_kv_head_replicas_,
                        /*bias=*/args.attention_bias(),
                        /*gather_output=*/false,
                        parallel_args,
                        options,
                        quant_args));

  // 2. O proj
  o_proj_ = register_module("o_proj",
                            RowParallelLinear(total_num_heads * head_dim_,
                                              args.hidden_size(),
                                              /*bias=*/false,
                                              /*input_is_parallelized=*/true,
                                              /*if_reduce_results=*/true,
                                              quant_args,
                                              parallel_args.tp_group_,
                                              options));

  // 3. Q norm
  q_norm_ = register_module(
      "q_norm", Qwen3NextRMSNorm(head_dim_, args.rms_norm_eps(), options));

  // 4. K norm
  k_norm_ = register_module(
      "k_norm", Qwen3NextRMSNorm(head_dim_, args.rms_norm_eps(), options));

  // 5. Rotary embedding
  const int64_t rotary_dim =
      static_cast<int64_t>(head_dim_ * args.partial_rotary_factor());
  rotary_emb_ =
      register_module("rotary_emb",
                      PartialRotaryEmbedding(rotary_dim,
                                             args.max_position_embeddings(),
                                             args.rope_theta(),
                                             head_dim_,
                                             /*is_neox_style=*/true,
                                             /*interleaved=*/false,
                                             options));

  // 6. Attention
  sliding_window_ = args.use_sliding_window() ? args.sliding_window() : -1;
  attn_ = register_module(
      "attn",
      Attention(
          num_heads_, head_dim_, scaling_, num_kv_heads_, sliding_window_));

  // 7. Fused split_qkv_rmsnorm_mrope kernel setup
  rotary_dim_ = static_cast<int64_t>(head_dim_ * args.partial_rotary_factor());
  rms_norm_eps_ = args.rms_norm_eps();
  mrope_section_ = args.rope_scaling_mrope_section();
  is_interleaved_ = args.rope_scaling_mrope_interleaved();
  use_fused_qkv_ = false;
  if (attn_output_gate_ && !mrope_section_.empty() &&
      mrope_section_.size() == 3 && rotary_dim_ > 0 &&
      xllm::kernel::has_split_qkv_rmsnorm_mrope_specialization(
          num_heads_, num_kv_heads_, head_dim_)) {
    mrope_gather_pattern_ =
        xllm::kernel::build_split_qkv_rmsnorm_mrope_gather_pattern(
            rotary_dim_, mrope_section_, is_interleaved_, options.device());
    use_fused_qkv_ = true;
    LOG(INFO) << "Qwen3NextAttention layer " << layer_id_
              << ": using fused split_qkv_rmsnorm_mrope kernel";
  }
}

torch::Tensor Qwen3NextAttentionImpl::build_mrope_cos_sin(
    const torch::Tensor& positions) const {
  // The MUSA build does not provide the fused mRoPE specialization. Returning
  // an undefined tensor keeps the caller on the standalone rotary path.
  if (!use_fused_qkv_) {
    return {};
  }
  auto cos_sin_cache = rotary_emb_->get_cos_sin_cache();
  if (positions.dim() == 1) {
    return cos_sin_cache.index_select(0, positions).repeat({1, 3});
  }
  // positions is [3, T] for mRoPE (graph mode or VL)
  // transpose from [3, T] to [T, 3]
  auto positions_t = positions.permute({1, 0}).contiguous();
  auto gathered = cos_sin_cache.index_select(0, positions_t.view({-1}));
  // [T, 3, rope_dim]
  return gathered.view({positions.size(1), -1});
}

bool Qwen3NextAttentionImpl::supports_fp8_input() const {
  return qkv_proj_->supports_block_fp8_quantized_input();
}

torch::Tensor Qwen3NextAttentionImpl::forward(
    const torch::Tensor& positions,
    const NormalizedHiddenStates& hidden_states,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const torch::Tensor& mrope_cos_sin) {
  const bool expect_kv_after_qkv = pcp_kv_expect_after_qkv_enabled();
  const auto post_expect_prefix_kv = [&]() {
    if (attn_metadata.pcp_context == nullptr) {
      return;
    }
    const torch::ScalarType kv_cache_dtype =
        kv_cache.get_k_cache().defined() ? kv_cache.get_k_cache().scalar_type()
                                         : q_norm_->weight().scalar_type();
    musa_pcp::expect_prefix_kv(num_kv_heads_,
                               head_dim_,
                               q_norm_->weight().options(),
                               *attn_metadata.pcp_context,
                               kv_cache_dtype);
  };
  if (!expect_kv_after_qkv) {
    post_expect_prefix_kv();
  }
  torch::Tensor qkv =
      hidden_states.has_fp8() && supports_fp8_input()
          ? qkv_proj_->forward_block_fp8_quantized(hidden_states.fp8_values,
                                                   hidden_states.fp8_scales)
          : qkv_proj_->forward(hidden_states.values);
  if (expect_kv_after_qkv) {
    // Post after persistent full-chip QKV GEMM so the spinning MCCL receive
    // kernel cannot claim SMs ahead of qkv_proj; it overlaps with fused
    // QK-norm/mRoPE and local KV cache writes instead.
    post_expect_prefix_kv();
  }
  if (use_fused_qkv_) {
    torch::Tensor q_flat;
    torch::Tensor k_flat;
    torch::Tensor v_flat;
    torch::Tensor gate;
    const int64_t T = qkv.size(0);
    {
      xllm::kernel::SplitQkvRmsnormMropeParams params;
      params.qkvg = qkv;
      params.q_weight = q_norm_->weight();
      params.k_weight = k_norm_->weight();
      params.cos_sin = mrope_cos_sin;
      params.gather_pattern = mrope_gather_pattern_;
      params.eps = rms_norm_eps_;
      params.num_q_heads = num_heads_;
      params.num_kv_heads = num_kv_heads_;
      params.head_size = head_dim_;

      auto [q, k, v, g] = xllm::kernel::split_qkv_rmsnorm_mrope(params);
      q_flat = q.view({T, q_size_});
      k_flat = k.view({T, kv_size_});
      v_flat = v.view({T, kv_size_});
      gate = g;
    }

    torch::Tensor out;
    if (attn_metadata.pcp_context != nullptr) {
      musa_pcp::exchange_kv(k_flat,
                            v_flat,
                            num_kv_heads_,
                            head_dim_,
                            kv_cache,
                            *attn_metadata.pcp_context);
      AttentionMetadata cached_metadata = attn_metadata;
      cached_metadata.kv_cache_written = true;
      out = std::get<0>(
          attn_->forward(cached_metadata, q_flat, k_flat, v_flat, kv_cache));
    } else {
      out = std::get<0>(
          attn_->forward(attn_metadata, q_flat, k_flat, v_flat, kv_cache));
    }
    {
      out = out * torch::sigmoid(gate.view({T, q_size_}));
      return o_proj_->forward(out);
    }
  }

  // Fallback path: weight-reordered layout [Q | G | K | V]
  torch::Tensor q, k, v;
  torch::Tensor kv_fp8_packed;
  torch::Tensor gate;
  bool kv_cache_written = false;
  bool local_kv_scattered = false;
  {
    if (attn_output_gate_) {
      q = qkv.slice(/*dim=*/-1, /*start=*/0, /*end=*/q_size_);
      gate = qkv.slice(/*dim=*/-1, /*start=*/q_size_, /*end=*/q_size_ * 2);
      k = qkv.slice(/*dim=*/-1,
                    /*start=*/q_size_ * 2,
                    /*end=*/q_size_ * 2 + kv_size_);
      v = qkv.slice(/*dim=*/-1,
                    /*start=*/q_size_ * 2 + kv_size_,
                    /*end=*/q_size_ * 2 + kv_size_ * 2);
    } else {
      q = qkv.slice(/*dim=*/-1, /*start=*/0, /*end=*/q_size_);
      k = qkv.slice(/*dim=*/-1, /*start=*/q_size_, /*end=*/q_size_ + kv_size_);
      v = qkv.slice(/*dim=*/-1,
                    /*start=*/q_size_ + kv_size_,
                    /*end=*/q_size_ + 2 * kv_size_);
    }

    const int64_t T = q.size(0);

    // Fused QK-norm + RoPE: collapse 3 kernel launches into 1 for decode
    // (1D positions). Writes norm+rope results back into qkv in-place.
    if (fused_qk_norm_rope_enabled() && positions.dim() == 1 &&
        (positions.scalar_type() == torch::kInt32 ||
         positions.scalar_type() == torch::kInt64) &&
        (head_dim_ == 64 || head_dim_ == 128 || head_dim_ == 256)) {
      auto cos_sin_cache = rotary_emb_->get_cos_sin_cache();
      int64_t k_head_offset = attn_output_gate_ ? num_heads_ * 2 : num_heads_;
      torch::Tensor k_cache = kv_cache.get_k_cache();
      torch::Tensor v_cache = kv_cache.get_v_cache();
      kv_cache_written = attn_metadata.pcp_context == nullptr &&
                         !attn_metadata.prefill_without_cache &&
                         xllm::kernel::musa::fused_qk_norm_rope_cache_supported(
                             qkv,
                             k_cache,
                             v_cache,
                             attn_metadata.slot_mapping,
                             num_kv_heads_,
                             head_dim_);
      if (kv_cache_written) {
        xllm::kernel::musa::fused_qk_norm_rope_with_cache(
            qkv,
            num_heads_,
            num_kv_heads_,
            head_dim_,
            rms_norm_eps_,
            q_norm_->weight(),
            k_norm_->weight(),
            cos_sin_cache,
            /*interleaved=*/false,
            positions,
            k_head_offset,
            k_cache,
            v_cache,
            attn_metadata.slot_mapping);
      } else {
        xllm::kernel::musa::fused_qk_norm_rope(qkv,
                                               num_heads_,
                                               num_kv_heads_,
                                               num_kv_heads_,
                                               head_dim_,
                                               rms_norm_eps_,
                                               q_norm_->weight(),
                                               k_norm_->weight(),
                                               cos_sin_cache,
                                               /*interleaved=*/false,
                                               positions,
                                               k_head_offset);
      }
      q = qkv.slice(/*dim=*/-1, /*start=*/0, /*end=*/q_size_);
      k = qkv.slice(
          /*dim=*/-1,
          /*start=*/attn_output_gate_ ? q_size_ * 2 : q_size_,
          /*end=*/
          attn_output_gate_ ? q_size_ * 2 + kv_size_ : q_size_ + kv_size_);
    } else if (fused_qk_norm_rope_enabled() && positions.dim() == 2 &&
               positions.size(0) == 3 &&
               (positions.scalar_type() == torch::kInt32 ||
                positions.scalar_type() == torch::kInt64) &&
               (head_dim_ == 64 || head_dim_ == 128 || head_dim_ == 256) &&
               mrope_section_.size() == 3 && rotary_dim_ > 0 &&
               rotary_dim_ <= head_dim_ &&
               (rotary_dim_ / 2) % (head_dim_ / 32) == 0 &&
               qkv.is_contiguous()) {
      const int64_t k_head_offset =
          attn_output_gate_ ? num_heads_ * 2 : num_heads_;
      const torch::Tensor k_cache_t = kv_cache.get_k_cache();
      const torch::Tensor v_cache_t = kv_cache.get_v_cache();
      const bool has_cached_prefix_single_seq =
          attn_metadata.q_seq_lens_vec.size() == 1 &&
          attn_metadata.kv_seq_lens_vec.size() == 1 &&
          attn_metadata.kv_seq_lens_vec[0] > attn_metadata.q_seq_lens_vec[0];
      const bool can_fused_fp8_mrope =
          fused_qk_norm_mrope_fp8_enabled() &&
          qkv.scalar_type() == torch::kBFloat16 &&
          (head_dim_ == 128 || head_dim_ == 256) &&
          (attn_metadata.is_prefill || attn_metadata.is_chunked_prefill) &&
          !attn_metadata.prefill_without_cache &&
          !attn_metadata.attn_mask.defined() && !attn_metadata.is_spec_verify &&
          !attn_metadata.non_causal_window_right.has_value() &&
          has_cached_prefix_single_seq && attn_metadata.block_table.defined() &&
          attn_metadata.kv_seq_lens.defined() &&
          attn_metadata.kv_cu_seq_lens.defined() && k_cache_t.defined() &&
          v_cache_t.defined() &&
          k_cache_t.scalar_type() == torch::kFloat8_e4m3fn &&
          v_cache_t.scalar_type() == torch::kFloat8_e4m3fn &&
          xllm::kernel::musa::fa3_prefill_accepts_fp8_query(
              num_heads_,
              num_kv_heads_,
              /*batch_size=*/1,
              k_cache_t.scalar_type()) &&
          (attn_metadata.pcp_context == nullptr ||
           musa_pcp::uses_fp8_kv_wire(k_cache_t.scalar_type(),
                                      qkv.scalar_type()));
      if (can_fused_fp8_mrope) {
        const torch::Tensor local_slots =
            attn_metadata.pcp_context != nullptr
                ? musa_pcp::local_slot_mapping(*attn_metadata.pcp_context)
                : attn_metadata.slot_mapping;
        const bool can_scatter_local_kv =
            k_cache_t.defined() && v_cache_t.defined() &&
            k_cache_t.is_contiguous() && v_cache_t.is_contiguous() &&
            k_cache_t.dim() == 4 && k_cache_t.sizes() == v_cache_t.sizes() &&
            k_cache_t.size(2) == num_kv_heads_ &&
            k_cache_t.size(3) == head_dim_ && local_slots.defined() &&
            local_slots.dim() == 1 && local_slots.is_contiguous() &&
            local_slots.size(0) >= T &&
            (local_slots.scalar_type() == torch::kInt32 ||
             local_slots.scalar_type() == torch::kInt64);
        std::tie(q, kv_fp8_packed) =
            xllm::kernel::musa::fused_qk_norm_partial_mrope_fp8(
                qkv,
                num_heads_,
                num_kv_heads_,
                head_dim_,
                rotary_dim_,
                rms_norm_eps_,
                q_norm_->weight(),
                k_norm_->weight(),
                rotary_emb_->get_cos_sin_cache(),
                positions,
                k_head_offset,
                mrope_section_,
                is_interleaved_,
                can_scatter_local_kv ? std::optional<torch::Tensor>(k_cache_t)
                                     : std::nullopt,
                can_scatter_local_kv ? std::optional<torch::Tensor>(v_cache_t)
                                     : std::nullopt,
                can_scatter_local_kv ? std::optional<torch::Tensor>(local_slots)
                                     : std::nullopt);
        if (can_scatter_local_kv) {
          local_kv_scattered = true;
          if (attn_metadata.pcp_context == nullptr) {
            kv_cache_written = true;
          }
        }
        k = kv_fp8_packed.narrow(/*dim=*/-1, /*start=*/0, /*length=*/kv_size_);
        v = kv_fp8_packed.narrow(
            /*dim=*/-1, /*start=*/kv_size_, /*length=*/kv_size_);
      } else {
        std::tie(q, k) = xllm::kernel::musa::fused_qk_norm_partial_mrope(
            qkv,
            num_heads_,
            num_kv_heads_,
            head_dim_,
            rotary_dim_,
            rms_norm_eps_,
            q_norm_->weight(),
            k_norm_->weight(),
            rotary_emb_->get_cos_sin_cache(),
            positions,
            k_head_offset,
            mrope_section_,
            is_interleaved_);
      }
    } else {
      auto q_3d = q.view({T, num_heads_, head_dim_});
      q = std::get<0>(q_norm_->forward(q_3d)).view({T, q_size_});
      auto k_3d = k.view({T, num_kv_heads_, head_dim_});
      k = std::get<0>(k_norm_->forward(k_3d)).view({T, kv_size_});

      // Qwen3.8 VLM/text configurations use three-axis mRoPE positions
      // ([temporal, height, width]). The ordinary partial RoPE kernel expects
      // one position per token, so route the [3, T] layout through the MUSA
      // mRoPE kernel and keep the one-dimensional text path unchanged.
      if (positions.dim() == 2 && positions.size(0) == 3) {
        xllm::kernel::musa::partial_mrope_embedding(
            positions,
            q,
            k,
            rotary_emb_->get_cos_sin_cache(),
            head_dim_,
            rotary_dim_,
            mrope_section_,
            is_interleaved_);
      } else {
        rotary_emb_->forward(positions, q, k);
      }
    }
  }
  if (attn_metadata.pcp_context != nullptr) {
    if (kv_fp8_packed.defined()) {
      musa_pcp::exchange_kv_fp8(kv_fp8_packed,
                                num_kv_heads_,
                                head_dim_,
                                kv_cache,
                                *attn_metadata.pcp_context,
                                local_kv_scattered);
    } else {
      musa_pcp::exchange_kv(
          k, v, num_kv_heads_, head_dim_, kv_cache, *attn_metadata.pcp_context);
    }
    kv_cache_written = true;
  }

  // Fused FP8 contiguous-KV Mate FMHA + sigmoid(gate) + block-128 FP8 quant:
  // skips materializing BF16 attention output [T, 6144] and the standalone
  // mul_sigmoid_gate_quant kernel, feeding (quantized, scales) directly into
  // o_proj_->forward_block_fp8_quantized().
  if (kv_cache_written && attn_output_gate_ &&
      o_proj_->supports_block_fp8_quantized_input() &&
      !xllm::runtime::musa::GlobalCaptureInstance::get_instance()
           .is_capturing() &&
      (attn_metadata.is_prefill || attn_metadata.is_chunked_prefill) &&
      !attn_metadata.prefill_without_cache &&
      !attn_metadata.attn_mask.defined() && !attn_metadata.is_spec_verify &&
      !attn_metadata.non_causal_window_right.has_value() &&
      sliding_window_ < 0 && attn_metadata.q_seq_lens_vec.size() == 1 &&
      attn_metadata.kv_seq_lens_vec.size() == 1 &&
      attn_metadata.kv_seq_lens_vec[0] > attn_metadata.q_seq_lens_vec[0] &&
      attn_metadata.block_table.defined() &&
      attn_metadata.block_table.size(0) == 1 &&
      attn_metadata.q_cu_seq_lens.defined() &&
      attn_metadata.kv_seq_lens.defined() && gate.defined() &&
      gate.scalar_type() == torch::kBFloat16 && gate.stride(-1) == 1 &&
      kv_cache.get_k_cache().defined() && kv_cache.get_v_cache().defined() &&
      xllm::kernel::musa::fa3_prefill_fp8_gate_quant_supported(
          num_heads_,
          num_kv_heads_,
          head_dim_,
          /*batch_size=*/1,
          kv_cache.get_k_cache().scalar_type())) {
    const int64_t num_tokens = q.size(0);
    LOG_FIRST_N(INFO, 1) << "[FA3_FP8_GATE_QUANT] active on layer " << layer_id_
                         << " rank=" << rank_ << " T=" << num_tokens
                         << " kv_len=" << attn_metadata.kv_seq_lens_vec[0];
    auto [quantized, scales] =
        xllm::kernel::musa::fa3_prefill_paged_fp8_gate_quant(
            q.view({num_tokens, num_heads_, head_dim_}),
            kv_cache.get_k_cache(),
            kv_cache.get_v_cache(),
            attn_metadata.q_cu_seq_lens,
            attn_metadata.kv_seq_lens,
            attn_metadata.block_table,
            attn_metadata.max_query_len,
            scaling_,
            gate);
    return o_proj_->forward_block_fp8_quantized(quantized, scales);
  }

  torch::Tensor out;
  if (kv_cache_written) {
    AttentionMetadata cached_metadata = attn_metadata;
    cached_metadata.kv_cache_written = true;
    out = std::get<0>(attn_->forward(cached_metadata, q, k, v, kv_cache));
  } else {
    out = std::get<0>(attn_->forward(attn_metadata, q, k, v, kv_cache));
  }
  if (attn_output_gate_) {
    if (o_proj_->supports_block_fp8_quantized_input() &&
        xllm::kernel::musa::mul_sigmoid_gate_quant_supported(out, gate)) {
      auto [quantized, scales] =
          xllm::kernel::musa::fused_mul_sigmoid_gate_quant_fp8(out, gate);
      return o_proj_->forward_block_fp8_quantized(quantized, scales);
    }
    // Capture-safe fused gating: compute sigmoid(gate) and multiply `out`
    // in one launch without a temporary allocation or mutating `gate`.
    xllm::kernel::musa::mul_sigmoid_gate_inplace(out, gate);
  }
  return o_proj_->forward(out);
}

void Qwen3NextAttentionImpl::load_state_dict(const StateDict& state_dict) {
  qkv_proj_->load_state_dict(state_dict, {"q_proj.", "k_proj.", "v_proj."});

  if (attn_output_gate_ && qkv_proj_->is_weight_loaded() &&
      !qkv_weight_reordered_) {
    // Scale storage exists as soon as the FP8 parameter is registered, but
    // its checkpoint values can arrive in a later call. Reordering the rows
    // before that is not idempotent, so wait until the real FP8 weight and
    // its scale are both loaded. Keep loading the other tensors below.
    torch::Tensor scale_inv = qkv_proj_->weight_scale_inv();
    const bool weight_is_fp8 =
        c10::isFloat8Type(qkv_proj_->weight().scalar_type());
    const bool needs_block_fp8_scale =
        weight_is_fp8 && scale_inv.defined() && scale_inv.numel() > 0;
    const bool scale_ready =
        !needs_block_fp8_scale || qkv_proj_->is_weight_scale_inv_loaded();
    if (scale_ready) {
      // Rearrange q_proj rows from per-head interleaved [q0,g0,q1,g1,...]
      // to grouped [q0,q1,...,g0,g1,...] so forward output is [Q|G|K|V].
      auto w = qkv_proj_->weight();
      auto qg_rows = w.slice(0, 0, q_size_ * 2);
      const int64_t hidden = w.size(1);
      auto qg_3d = qg_rows.view({num_heads_, 2 * head_dim_, hidden});
      auto q_part = qg_3d.slice(1, 0, head_dim_);
      auto g_part = qg_3d.slice(1, head_dim_, 2 * head_dim_);
      auto reordered = torch::cat({q_part.reshape({q_size_, hidden}),
                                   g_part.reshape({q_size_, hidden})},
                                  0);
      qg_rows.copy_(reordered);
      // The FP8 scale blocks must follow the same Q/G row permutation as the
      // checkpoint weights, otherwise each row uses another head's scale.
      if (needs_block_fp8_scale) {
        constexpr int64_t kBlock = 128;
        CHECK_EQ(head_dim_ % kBlock, 0)
            << "Q/G scale reorder requires head_dim % 128 == 0";
        const int64_t blocks_per_head = head_dim_ / kBlock;
        const int64_t qg_blocks = q_size_ * 2 / kBlock;
        torch::Tensor scale_rows = scale_inv.slice(/*dim=*/0, 0, qg_blocks);
        torch::Tensor scale_heads = scale_rows.view(
            {num_heads_, 2 * blocks_per_head, scale_inv.size(1)});
        torch::Tensor q_scales =
            scale_heads.slice(/*dim=*/1, 0, blocks_per_head)
                .reshape({num_heads_ * blocks_per_head, scale_inv.size(1)});
        torch::Tensor gate_scales =
            scale_heads.slice(/*dim=*/1, blocks_per_head, 2 * blocks_per_head)
                .reshape({num_heads_ * blocks_per_head, scale_inv.size(1)});
        scale_rows.copy_(torch::cat({q_scales, gate_scales}, /*dim=*/0));
      }
      qkv_weight_reordered_ = true;
    }
  }

  o_proj_->load_state_dict(state_dict.get_dict_with_prefix("o_proj."));
  if (auto w = state_dict.get_tensor("q_norm.weight"); w.defined()) {
    q_norm_->load_state_dict(StateDict({{"weight", w}}));
  }
  if (auto w = state_dict.get_tensor("k_norm.weight"); w.defined()) {
    k_norm_->load_state_dict(StateDict({{"weight", w}}));
  }

  // Gemma RMSNorm uses (1 + w) as the scale factor, but the fused kernel
  // uses standard RMSNorm (w only). Pre-add 1 so the fused kernel produces
  // the same result as Qwen3NextRMSNorm (gemma_rms_norm).
  if (use_fused_qkv_) {
    if (q_norm_->is_weight_loaded() && !q_norm_weight_adjusted_) {
      q_norm_->weight().add_(1.0);
      q_norm_weight_adjusted_ = true;
    }
    if (k_norm_->is_weight_loaded() && !k_norm_weight_adjusted_) {
      k_norm_->weight().add_(1.0);
      k_norm_weight_adjusted_ = true;
    }
  }
}

}  // namespace layer
}  // namespace xllm
