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

#include "core/layers/mlu/joyai/joyai_attention.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "core/framework/config/kv_cache_config.h"
#include "framework/parallel_state/parallel_state.h"
#include "kernels/mlu/bangc/include/joyai_mla.h"
#include "kernels/mlu/mlu_ops_api.h"
#include "kernels/ops_api.h"

namespace xllm {
namespace layer {

namespace {

constexpr int64_t kJoyaiHiddenSize = 2048;
constexpr int64_t kJoyaiNumHeads = 32;
constexpr int64_t kJoyaiQLoraRank = 1536;
constexpr int64_t kJoyaiKvLoraRank = 512;
constexpr int64_t kJoyaiQkNopeDim = 128;
constexpr int64_t kJoyaiQkRopeDim = 64;
constexpr int64_t kJoyaiQkHeadDim = 192;
constexpr int64_t kJoyaiVHeadDim = 128;
constexpr int64_t kJoyaiLatentDim = 576;
constexpr int64_t kJoyaiMaxDecodeU8Tokens = 64;
constexpr int64_t kJoyaiMinUnabsorbedPrefillTokens = 128;
constexpr int64_t kMinUnabsorbedFallbackTokens = 1024;

using RopeCachePair = std::pair<torch::Tensor, torch::Tensor>;

std::shared_ptr<RopeCachePair> get_joyai_contig_rope_cache(
    const std::string& cache_key,
    const torch::Tensor& cos_view,
    const torch::Tensor& sin_view) {
  static std::mutex mu;
  static std::unordered_map<std::string, std::weak_ptr<RopeCachePair>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(cache_key);
  if (it != cache.end()) {
    if (auto existing = it->second.lock()) {
      return existing;
    }
    cache.erase(it);
  }
  auto entry = std::make_shared<RopeCachePair>(cos_view.contiguous(),
                                               sin_view.contiguous());
  cache.emplace(cache_key, entry);
  return entry;
}

bool is_bf16_kv_cache_dtype(const std::string& kv_cache_dtype) {
  return kv_cache_dtype.empty() || kv_cache_dtype == "auto" ||
         kv_cache_dtype == "bfloat16" || kv_cache_dtype == "bf16";
}

std::string build_rope_cache_key(const ModelArgs& args,
                                 const torch::TensorOptions& options,
                                 int64_t qk_rope_head_dim,
                                 bool interleaved) {
  std::ostringstream oss;
  oss << static_cast<int32_t>(options.device().index()) << ':'
      << static_cast<int32_t>(options.dtype().toScalarType()) << ':'
      << args.max_position_embeddings() << ':' << args.rope_theta() << ':'
      << args.rope_scaling_rope_type() << ':' << args.rope_scaling_factor()
      << ':' << args.rope_scaling_mscale() << ':'
      << args.rope_scaling_mscale_all_dim() << ':'
      << args.rope_scaling_beta_fast() << ':' << args.rope_scaling_beta_slow()
      << ':' << args.rope_extrapolation_factor() << ':'
      << args.rope_scaling_attn_factor() << ':'
      << args.rope_scaling_original_max_position_embeddings() << ':'
      << qk_rope_head_dim << ':' << (interleaved ? 1 : 0);
  return oss.str();
}

torch::Tensor ensure_int32_contig(const torch::Tensor& t) {
  if (t.scalar_type() == torch::kInt32 && t.is_contiguous()) {
    return t;
  }
  return t.to(torch::kInt32).contiguous();
}

bool extract_per_seq_lens(const std::vector<int32_t>& raw,
                          std::vector<int32_t>& out) {
  out.clear();
  if (raw.empty()) {
    return false;
  }
  if (raw.size() >= 2 && raw.front() == 0) {
    out.resize(raw.size() - 1);
    for (size_t i = 0; i < out.size(); ++i) {
      const int32_t diff = raw[i + 1] - raw[i];
      if (diff <= 0) {
        return false;
      }
      out[i] = diff;
    }
    return true;
  }
  out.reserve(raw.size());
  for (int32_t v : raw) {
    if (v <= 0) {
      return false;
    }
    out.emplace_back(v);
  }
  return true;
}

bool is_contiguous_range(const std::vector<int64_t>& idx) {
  if (idx.empty()) {
    return true;
  }
  for (size_t i = 1; i < idx.size(); ++i) {
    if (idx[i] != idx[i - 1] + 1) {
      return false;
    }
  }
  return true;
}

}  // namespace

JoyaiAttentionImpl::JoyaiAttentionImpl(const ModelContext& context)
    : DeepseekV32AttentionImpl(context, /*enable_indexer=*/false) {
  init_joyai_config(context.get_model_args(),
                    context.get_quant_args(),
                    context.get_tensor_options());
}

JoyaiAttentionImpl::JoyaiAttentionImpl(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options,
    const OptimizationConfig& optimization_config)
    : DeepseekV32AttentionImpl(args,
                               quant_args,
                               parallel_args,
                               options,
                               optimization_config,
                               /*enable_indexer=*/false) {
  init_joyai_config(args, quant_args, options);
}

void JoyaiAttentionImpl::init_joyai_config(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const torch::TensorOptions& options) {
  const auto& kv_cache_config = ::xllm::KVCacheConfig::get_instance();
  block_size_ = kv_cache_config.block_size();
  sliding_window_ = args.sliding_window() > -1 ? args.sliding_window() - 1
                                               : args.sliding_window();

  float scaling = std::pow(static_cast<float>(qk_head_dim_), -0.5f);
  if (args.rope_scaling_rope_type() == "deepseek_yarn") {
    const float mscale = layer::rotary::yarn_get_mscale(
        args.rope_scaling_factor(), args.rope_scaling_mscale_all_dim());
    scaling *= mscale * mscale;
  }
  scaling_ = scaling;
  rope_cache_key_ =
      build_rope_cache_key(args, options, qk_rope_head_dim_, interleaved_);

  const int64_t tp_size = tp_group_ != nullptr ? tp_group_->world_size() : 1;
  use_bangc_mla_ =
      !enable_lighting_indexer_ && !enable_mla_cache_sharding_ &&
      args.enable_mla() && quant_args.quant_method().empty() &&
      is_bf16_kv_cache_dtype(kv_cache_config.kv_cache_dtype()) &&
      options.dtype().toScalarType() == torch::kBFloat16 &&
      kernel::mlu::bangc::supports_joyai_mla(options.device()) &&
      (tp_size == 1 ||
       ((tp_size == 2 || tp_size == 4 || tp_size == 8) &&
        tp_heads_ * tp_size == kJoyaiNumHeads && tp_group_ != nullptr)) &&
      args.hidden_size() == kJoyaiHiddenSize &&
      args.n_heads() == kJoyaiNumHeads && q_lora_rank_ == kJoyaiQLoraRank &&
      kv_lora_rank_ == kJoyaiKvLoraRank &&
      qk_nope_head_dim_ == kJoyaiQkNopeDim &&
      qk_rope_head_dim_ == kJoyaiQkRopeDim && v_head_dim_ == kJoyaiVHeadDim &&
      args.sliding_window() < 0 && block_size_ > 0 && block_size_ <= 128 &&
      interleaved_ && rotary_emb_ != nullptr;
}

bool JoyaiAttentionImpl::supports_residual_threading(
    const AttentionMetadata& attn_metadata,
    int64_t tokens) const {
  return attn_metadata.is_prefill || attn_metadata.is_chunked_prefill ||
         attn_metadata.is_mixed || tokens > kJoyaiMaxDecodeU8Tokens;
}

bool JoyaiAttentionImpl::can_run_fused_mla(
    const AttentionMetadata& attn_metadata,
    const KVCache& kv_cache) const {
  if (!use_bangc_mla_ || attn_metadata.is_dummy ||
      attn_metadata.prefill_without_cache ||
      !attn_metadata.slot_mapping.defined() ||
      kv_cache.get_k_cache_scale().has_value()) {
    return false;
  }
  const torch::Tensor k_cache = kv_cache.get_k_cache();
  if (!k_cache.defined() || k_cache.dim() < 2 ||
      k_cache.size(-1) != kJoyaiLatentDim ||
      k_cache.scalar_type() != torch::kBFloat16 || !k_cache.is_contiguous()) {
    return false;
  }
  if (attn_metadata.is_mixed) {
    if (attn_metadata.enable_cuda_graph ||
        attn_metadata.non_causal_window_right.has_value() ||
        !attn_metadata.block_table.defined() ||
        attn_metadata.q_seq_lens_vec.empty() ||
        attn_metadata.kv_seq_lens_vec.empty()) {
      return false;
    }
    std::vector<int32_t> q_lens;
    std::vector<int32_t> kv_lens;
    if (!extract_per_seq_lens(attn_metadata.q_seq_lens_vec, q_lens) ||
        !extract_per_seq_lens(attn_metadata.kv_seq_lens_vec, kv_lens) ||
        q_lens.size() != kv_lens.size() ||
        static_cast<int64_t>(q_lens.size()) >
            attn_metadata.block_table.size(0)) {
      return false;
    }
    for (size_t i = 0; i < q_lens.size(); ++i) {
      if (kv_lens[i] < q_lens[i]) {
        return false;
      }
    }
    return true;
  }
  const bool is_prefill_or_chunked =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;
  if (is_prefill_or_chunked) {
    if (attn_metadata.enable_cuda_graph ||
        attn_metadata.max_query_len < kJoyaiMinUnabsorbedPrefillTokens ||
        attn_metadata.total_kv_len <= 0 ||
        !attn_metadata.q_cu_seq_lens.defined() ||
        !attn_metadata.kv_cu_seq_lens.defined()) {
      return false;
    }
    if ((attn_metadata.is_chunked_prefill ||
         attn_metadata.total_kv_len > attn_metadata.max_query_len) &&
        (!attn_metadata.block_table.defined() ||
         !attn_metadata.kv_seq_lens.defined())) {
      return false;
    }
    return true;
  }
  return attn_metadata.max_query_len == 1 &&
         !attn_metadata.non_causal_window_right.has_value() &&
         attn_metadata.block_table.defined() &&
         attn_metadata.kv_seq_lens.defined();
}

void JoyaiAttentionImpl::prepare_bangc_mla_weights() {
  if (!use_bangc_mla_ || bangc_weights_ready_) {
    return;
  }
  if (!q_a_proj_ || !q_a_proj_->is_weight_loaded() ||
      !kv_a_proj_with_mqa_->is_weight_loaded() ||
      !q_b_proj_->is_weight_loaded() || !kv_b_proj_->is_weight_loaded() ||
      !o_proj_->is_weight_loaded() || !has_trans_) {
    return;
  }
  const int64_t heads = tp_heads_;
  joyai_qkv_a_w_ =
      torch::cat({q_a_proj_->weight(), kv_a_proj_with_mqa_->weight()},
                 /*dim=*/0)
          .contiguous();
  joyai_q_b_w_ = q_b_proj_->weight().contiguous();
  joyai_o_proj_w_ = o_proj_->weight().contiguous();
  joyai_w_kc_2d_ =
      w_kc_.contiguous().reshape({heads * kJoyaiQkNopeDim, kJoyaiKvLoraRank});

  torch::Tensor w_kc_t = w_kc_.transpose(1, 2).contiguous();
  torch::Tensor w_vc_t = w_vc_.transpose(1, 2).contiguous();
  joyai_w_vc_2d_ = w_vc_t.reshape({heads * kJoyaiVHeadDim, kJoyaiKvLoraRank});
  joyai_w_qkv_p_ = torch::empty_like(joyai_qkv_a_w_);
  joyai_w_qb_p_ = torch::empty_like(joyai_q_b_w_);
  joyai_w_kc_p_ = torch::empty_like(w_kc_t);
  joyai_w_vc_p_ = torch::empty_like(w_vc_t);
  joyai_w_o_p_ = torch::empty_like(joyai_o_proj_w_);

  xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_kchunk(
      joyai_qkv_a_w_, joyai_w_qkv_p_, /*n=*/2112, /*k=*/2048);
  xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
      joyai_q_b_w_,
      joyai_w_qb_p_,
      static_cast<int32_t>(heads * 3),
      /*n_tile=*/64,
      /*k=*/1536);
  if (heads == kJoyaiNumHeads) {
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
        w_kc_t, joyai_w_kc_p_, /*num_tiles=*/32, /*n_tile=*/512, /*k=*/128);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
        w_vc_t, joyai_w_vc_p_, /*num_tiles=*/32, /*n_tile=*/128, /*k=*/512);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_kchunk(
        joyai_o_proj_w_, joyai_w_o_p_, /*n=*/2048, /*k=*/4096);
  } else if (heads == 16) {
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
        w_kc_t, joyai_w_kc_p_, /*num_tiles=*/32, /*n_tile=*/256, /*k=*/128);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
        w_vc_t, joyai_w_vc_p_, /*num_tiles=*/32, /*n_tile=*/64, /*k=*/512);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_kchunk(
        joyai_o_proj_w_, joyai_w_o_p_, /*n=*/2048, /*k=*/2048);
  } else if (heads == 8) {
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
        w_kc_t, joyai_w_kc_p_, /*num_tiles=*/32, /*n_tile=*/128, /*k=*/128);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
        w_vc_t, joyai_w_vc_p_, /*num_tiles=*/16, /*n_tile=*/64, /*k=*/512);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(joyai_o_proj_w_,
                                                           joyai_w_o_p_,
                                                           /*num_tiles=*/32,
                                                           /*n_tile=*/64,
                                                           /*k=*/1024);
  } else {
    CHECK_EQ(heads, 4);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
        w_kc_t, joyai_w_kc_p_, /*num_tiles=*/32, /*n_tile=*/64, /*k=*/128);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(
        w_vc_t, joyai_w_vc_p_, /*num_tiles=*/8, /*n_tile=*/64, /*k=*/512);
    xllm::kernel::mlu::bangc::joyai_mla_prepack_wram_tiles(joyai_o_proj_w_,
                                                           joyai_w_o_p_,
                                                           /*num_tiles=*/32,
                                                           /*n_tile=*/64,
                                                           /*k=*/512);
  }

  rope_cache_owner_ = get_joyai_contig_rope_cache(rope_cache_key_,
                                                  rotary_emb_->get_cos_cache(),
                                                  rotary_emb_->get_sin_cache());
  joyai_cos_cache_ = rope_cache_owner_->first;
  joyai_sin_cache_ = rope_cache_owner_->second;
  bangc_weights_ready_ = true;
}

std::pair<torch::Tensor, torch::Tensor> JoyaiAttentionImpl::forward_fused_mla(
    const torch::Tensor& positions,
    const torch::Tensor& raw_hidden_states,
    const std::optional<torch::Tensor>& residual,
    const torch::Tensor& input_norm_weight,
    const torch::Tensor& post_norm_weight,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache) {
  if (!bangc_weights_ready_) {
    prepare_bangc_mla_weights();
    CHECK(bangc_weights_ready_)
        << "JoyAI BangC MLA weights were not prepared before forward";
  }

  const torch::Tensor x = raw_hidden_states.is_contiguous()
                              ? raw_hidden_states
                              : raw_hidden_states.contiguous();
  const int64_t tokens = x.size(0);
  const torch::TensorOptions opts = x.options();
  const torch::Tensor pos_i32 = ensure_int32_contig(positions);
  const torch::Tensor slot_i32 =
      ensure_int32_contig(attn_metadata.slot_mapping);
  torch::Tensor k_cache = kv_cache.get_k_cache();
  const float eps_f = static_cast<float>(eps_);
  const int64_t heads = tp_heads_;
  const bool is_tp_sharded = (heads != kJoyaiNumHeads);
  const bool has_residual = residual.has_value() && residual->defined();

  auto run_pre_norm = [&]() -> std::pair<torch::Tensor, torch::Tensor> {
    torch::Tensor x_norm = torch::empty_like(x);
    if (has_residual) {
      const torch::Tensor res_contig =
          residual->is_contiguous() ? residual.value() : residual->contiguous();
      torch::Tensor attn_residual = torch::empty_like(x);
      xllm::kernel::mlu::bangc::joyai_mla_add_rmsnorm_2048(
          x, res_contig, input_norm_weight, attn_residual, x_norm, eps_f);
      return {x_norm, attn_residual};
    }
    xllm::kernel::mlu::bangc::joyai_mla_rmsnorm_2048(
        x, input_norm_weight, x_norm, eps_f);
    return {x_norm, x};
  };

  auto finish_o_proj_and_norm = [&](const torch::Tensor& attn_2d,
                                    const torch::Tensor& attn_residual)
      -> std::pair<torch::Tensor, torch::Tensor> {
    if (!is_tp_sharded) {
      torch::Tensor residual_out = xllm::kernel::mlu::matmul(
          attn_2d, joyai_o_proj_w_, std::nullopt, attn_residual, 1.0, 1.0);
      torch::Tensor ffn_in = torch::empty_like(attn_residual);
      xllm::kernel::mlu::bangc::joyai_mla_rmsnorm_2048(
          residual_out, post_norm_weight, ffn_in, eps_f);
      return {ffn_in, residual_out};
    }
    torch::Tensor o_partial = xllm::kernel::mlu::matmul(
        attn_2d, joyai_o_proj_w_, std::nullopt, std::nullopt, 1.0, 0.0);
    torch::Tensor o_reduced =
        xllm::parallel_state::reduce(o_partial, tp_group_);
    torch::Tensor residual_out = torch::empty_like(attn_residual);
    torch::Tensor ffn_in = torch::empty_like(attn_residual);
    xllm::kernel::mlu::bangc::joyai_mla_add_rmsnorm_2048(o_reduced,
                                                         attn_residual,
                                                         post_norm_weight,
                                                         residual_out,
                                                         ffn_in,
                                                         eps_f);
    return {ffn_in, residual_out};
  };

  if (attn_metadata.is_mixed) {
    std::vector<int32_t> q_lens;
    std::vector<int32_t> kv_lens;
    CHECK(extract_per_seq_lens(attn_metadata.q_seq_lens_vec, q_lens));
    CHECK(extract_per_seq_lens(attn_metadata.kv_seq_lens_vec, kv_lens));
    const int64_t num_seqs = static_cast<int64_t>(q_lens.size());

    // Partition sequences into prefill (unabsorbed 192/128) vs decode (absorbed
    // 576/512) to avoid copying the full paged KV cache or expanding decode KV.
    constexpr int32_t kMixedPrefillSeqMinQ = 128;
    std::vector<int64_t> pf_seq_idx;
    std::vector<int64_t> pf_tok_idx;
    std::vector<int32_t> pf_q_cu;
    std::vector<int32_t> pf_kv_lens;
    std::vector<int32_t> pf_kv_cu;
    pf_seq_idx.reserve(num_seqs);
    pf_tok_idx.reserve(tokens);
    pf_q_cu.reserve(num_seqs + 1);
    pf_q_cu.emplace_back(0);
    pf_kv_lens.reserve(num_seqs);
    pf_kv_cu.reserve(num_seqs + 1);
    pf_kv_cu.emplace_back(0);
    int32_t max_q_pf = 0;
    int32_t max_kv_pf = 0;

    std::vector<int64_t> dec_bt_rows;
    std::vector<int64_t> dec_tok_idx;
    std::vector<int32_t> dec_kv_lens_exp;
    dec_bt_rows.reserve(tokens);
    dec_tok_idx.reserve(tokens);
    dec_kv_lens_exp.reserve(tokens);
    int32_t max_kv_dec = 0;

    int64_t tok_off = 0;
    for (int64_t s_idx = 0; s_idx < num_seqs; ++s_idx) {
      const int32_t ql = q_lens[s_idx];
      const int32_t kvl = kv_lens[s_idx];
      if (ql >= kMixedPrefillSeqMinQ) {
        pf_seq_idx.emplace_back(s_idx);
        for (int32_t j = 0; j < ql; ++j) {
          pf_tok_idx.emplace_back(tok_off + j);
        }
        pf_q_cu.emplace_back(pf_q_cu.back() + ql);
        pf_kv_lens.emplace_back(kvl);
        pf_kv_cu.emplace_back(pf_kv_cu.back() + kvl);
        max_q_pf = std::max(max_q_pf, ql);
        max_kv_pf = std::max(max_kv_pf, kvl);
      } else {
        for (int32_t j = 0; j < ql; ++j) {
          const int32_t tok_kvl = kvl - (ql - 1 - j);
          dec_bt_rows.emplace_back(s_idx);
          dec_tok_idx.emplace_back(tok_off + j);
          dec_kv_lens_exp.emplace_back(tok_kvl);
          max_kv_dec = std::max(max_kv_dec, tok_kvl);
        }
      }
      tok_off += ql;
    }
    CHECK_EQ(tok_off, tokens);

    LOG_FIRST_N(INFO, 3)
        << "JoyAI BangC Split-Attention MIXED batch: total_tokens=" << tokens
        << ", pf_seqs=" << pf_seq_idx.size()
        << " (pf_tokens=" << pf_tok_idx.size() << ", pf_kv=" << pf_kv_cu.back()
        << "), dec_tokens=" << dec_tok_idx.size();

    auto [x_norm, attn_residual] = run_pre_norm();
    torch::Tensor qkv_a = xllm::kernel::mlu::matmul(
        x_norm, joyai_qkv_a_w_, std::nullopt, std::nullopt, 1.0, 0.0);
    torch::Tensor q_norm = torch::empty({tokens, kJoyaiQLoraRank}, opts);
    xllm::kernel::mlu::bangc::joyai_mla_qkv_norm_rope_cache(
        qkv_a,
        q_a_layernorm_->weight(),
        kv_a_layernorm_->weight(),
        joyai_cos_cache_,
        joyai_sin_cache_,
        pos_i32,
        slot_i32,
        q_norm,
        k_cache,
        std::nullopt,
        std::nullopt,
        /*write_k_cache=*/true,
        eps_f);
    torch::Tensor query =
        xllm::kernel::mlu::matmul(
            q_norm, joyai_q_b_w_, std::nullopt, std::nullopt, 1.0, 0.0)
            .view({tokens, heads, kJoyaiQkHeadDim});

    torch::Tensor attn_out =
        torch::empty({tokens, heads, kJoyaiVHeadDim}, opts);
    const torch::Tensor bt_i32 = ensure_int32_contig(attn_metadata.block_table);
    const auto i32_dev_opts =
        torch::TensorOptions().dtype(torch::kInt32).device(x.device());
    const auto i64_dev_opts =
        torch::TensorOptions().dtype(torch::kInt64).device(x.device());

    if (!pf_tok_idx.empty()) {
      const int64_t t_pf = static_cast<int64_t>(pf_tok_idx.size());
      const int64_t total_kv_pf = static_cast<int64_t>(pf_kv_cu.back());
      const bool pf_tok_contig = is_contiguous_range(pf_tok_idx);
      const bool pf_seq_contig = is_contiguous_range(pf_seq_idx);

      torch::Tensor pf_tok_idx_dev;
      torch::Tensor q_pf;
      torch::Tensor pos_pf;
      torch::Tensor attn_out_pf;
      if (pf_tok_contig) {
        const int64_t t0 = pf_tok_idx.front();
        q_pf = query.slice(0, t0, t0 + t_pf);
        pos_pf = pos_i32.slice(0, t0, t0 + t_pf);
        attn_out_pf = attn_out.slice(0, t0, t0 + t_pf);
      } else {
        pf_tok_idx_dev = torch::tensor(pf_tok_idx, torch::kInt64)
                             .to(i64_dev_opts, /*non_blocking=*/false);
        q_pf = query.index_select(0, pf_tok_idx_dev).contiguous();
        pos_pf = pos_i32.index_select(0, pf_tok_idx_dev).contiguous();
        attn_out_pf = torch::empty({t_pf, heads, kJoyaiVHeadDim}, opts);
      }

      torch::Tensor bt_pf;
      if (pf_seq_contig) {
        const int64_t s0 = pf_seq_idx.front();
        bt_pf =
            bt_i32.slice(0, s0, s0 + static_cast<int64_t>(pf_seq_idx.size()))
                .contiguous();
      } else {
        torch::Tensor pf_seq_idx_dev =
            torch::tensor(pf_seq_idx, torch::kInt64)
                .to(i64_dev_opts, /*non_blocking=*/false);
        bt_pf = bt_i32.index_select(0, pf_seq_idx_dev).contiguous();
      }

      torch::Tensor pf_q_cu_dev = torch::tensor(pf_q_cu, torch::kInt32)
                                      .to(i32_dev_opts, /*non_blocking=*/false);
      torch::Tensor pf_kv_lens_dev =
          torch::tensor(pf_kv_lens, torch::kInt32)
              .to(i32_dev_opts, /*non_blocking=*/false);
      torch::Tensor pf_kv_cu_dev =
          torch::tensor(pf_kv_cu, torch::kInt32)
              .to(i32_dev_opts, /*non_blocking=*/false);

      torch::Tensor c_kv_pf =
          torch::empty({total_kv_pf, kJoyaiKvLoraRank}, opts);
      torch::Tensor k_pe_pf =
          torch::empty({total_kv_pf, kJoyaiQkRopeDim}, opts);
      xllm::kernel::mlu::bangc::joyai_mla_gather_latent_split(k_cache,
                                                              bt_pf,
                                                              pf_kv_lens_dev,
                                                              pf_kv_cu_dev,
                                                              c_kv_pf,
                                                              k_pe_pf,
                                                              block_size_);

      xllm::kernel::mlu::bangc::joyai_mla_q_rope_inplace_prefill(
          q_pf, joyai_cos_cache_, joyai_sin_cache_, pos_pf);

      torch::Tensor key_nope_pf = xllm::kernel::mlu::matmul(
          c_kv_pf, joyai_w_kc_2d_, std::nullopt, std::nullopt, 1.0, 0.0);
      torch::Tensor val_pf =
          xllm::kernel::mlu::matmul(
              c_kv_pf, joyai_w_vc_2d_, std::nullopt, std::nullopt, 1.0, 0.0)
              .view({total_kv_pf, heads, kJoyaiVHeadDim});
      torch::Tensor key_pf =
          torch::empty({total_kv_pf, heads, kJoyaiQkHeadDim}, opts);
      xllm::kernel::mlu::bangc::joyai_mla_pack_k_nope_rope(
          key_nope_pf, k_pe_pf, key_pf);

      std::optional<torch::Tensor> lse_none = std::nullopt;
      xllm::kernel::mlu::batch_prefill(q_pf,
                                       key_pf,
                                       val_pf,
                                       attn_out_pf,
                                       lse_none,
                                       pf_q_cu_dev,
                                       pf_kv_cu_dev,
                                       /*alibi_slope=*/std::nullopt,
                                       /*attn_bias=*/std::nullopt,
                                       /*q_quant_scale=*/std::nullopt,
                                       /*k_quant_scale=*/std::nullopt,
                                       /*v_quant_scale=*/std::nullopt,
                                       /*out_quant_scale=*/std::nullopt,
                                       /*block_table=*/std::nullopt,
                                       max_q_pf,
                                       max_kv_pf,
                                       scaling_,
                                       /*is_causal=*/true,
                                       /*window_size_left=*/-1,
                                       /*window_size_right=*/-1,
                                       /*compute_dtype=*/"half",
                                       /*return_lse=*/false);
      if (!pf_tok_contig) {
        attn_out.index_copy_(0, pf_tok_idx_dev, attn_out_pf);
      }
    }

    if (!dec_tok_idx.empty()) {
      const int64_t t_dec = static_cast<int64_t>(dec_tok_idx.size());
      const bool dec_tok_contig = is_contiguous_range(dec_tok_idx);
      const bool dec_bt_contig = is_contiguous_range(dec_bt_rows);

      torch::Tensor dec_tok_idx_dev;
      torch::Tensor q_dec;
      torch::Tensor pos_dec;
      torch::Tensor attn_out_dec;
      if (dec_tok_contig) {
        const int64_t t0 = dec_tok_idx.front();
        q_dec = query.slice(0, t0, t0 + t_dec);
        pos_dec = pos_i32.slice(0, t0, t0 + t_dec);
        attn_out_dec = attn_out.slice(0, t0, t0 + t_dec);
      } else {
        dec_tok_idx_dev = torch::tensor(dec_tok_idx, torch::kInt64)
                              .to(i64_dev_opts, /*non_blocking=*/false);
        q_dec = query.index_select(0, dec_tok_idx_dev).contiguous();
        pos_dec = pos_i32.index_select(0, dec_tok_idx_dev).contiguous();
        attn_out_dec = torch::empty({t_dec, heads, kJoyaiVHeadDim}, opts);
      }

      torch::Tensor bt_dec;
      if (dec_bt_contig) {
        const int64_t s0 = dec_bt_rows.front();
        bt_dec = bt_i32.slice(0, s0, s0 + t_dec).contiguous();
      } else {
        torch::Tensor dec_bt_idx_dev =
            torch::tensor(dec_bt_rows, torch::kInt64)
                .to(i64_dev_opts, /*non_blocking=*/false);
        bt_dec = bt_i32.index_select(0, dec_bt_idx_dev).contiguous();
      }
      torch::Tensor dec_kv_lens_dev =
          torch::tensor(dec_kv_lens_exp, torch::kInt32)
              .to(i32_dev_opts, /*non_blocking=*/false);

      torch::Tensor q_in_dec =
          torch::empty({t_dec, heads, kJoyaiLatentDim}, opts);
      torch::Tensor q_nope_slice =
          q_dec.slice(-1, 0, kJoyaiQkNopeDim).transpose(0, 1);
      torch::Tensor q_in_nope =
          q_in_dec.slice(-1, 0, kJoyaiKvLoraRank).transpose(0, 1);
      torch::bmm_out(q_in_nope, q_nope_slice, w_kc_);
      xllm::kernel::mlu::bangc::joyai_mla_q_rope_pack_decode(
          q_dec, joyai_cos_cache_, joyai_sin_cache_, pos_dec, q_in_dec);

      torch::Tensor attn_latent_dec =
          torch::empty({t_dec, 1, heads, kJoyaiKvLoraRank}, opts);
      torch::Tensor q_view_dec =
          q_in_dec.view({t_dec, 1, heads, kJoyaiLatentDim});
      std::optional<torch::Tensor> lse_none = std::nullopt;
      xllm::kernel::mlu::batch_decode(q_view_dec,
                                      k_cache,
                                      attn_latent_dec,
                                      bt_dec,
                                      dec_kv_lens_dev,
                                      /*v_cache=*/std::nullopt,
                                      lse_none,
                                      /*q_quant_scale=*/std::nullopt,
                                      /*k_cache_quant_scale=*/std::nullopt,
                                      /*v_cache_quant_scale=*/std::nullopt,
                                      /*out_quant_scale=*/std::nullopt,
                                      /*alibi_slope=*/std::nullopt,
                                      /*mask=*/std::nullopt,
                                      /*compute_dtype=*/"half",
                                      max_kv_dec,
                                      /*window_size_left=*/-1,
                                      /*window_size_right=*/-1,
                                      scaling_,
                                      /*return_lse=*/false,
                                      /*kv_cache_quant_bit_size=*/-1);

      torch::Tensor attn_out_dec_t = attn_out_dec.transpose(0, 1);
      torch::bmm_out(attn_out_dec_t,
                     attn_latent_dec.view({t_dec, heads, kJoyaiKvLoraRank})
                         .transpose(0, 1),
                     w_vc_);
      if (!dec_tok_contig) {
        attn_out.index_copy_(0, dec_tok_idx_dev, attn_out_dec);
      }
    }

    return finish_o_proj_and_norm(
        attn_out.view({tokens, heads * kJoyaiVHeadDim}), attn_residual);
  }

  const bool is_prefill_or_chunked =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;

  if (is_prefill_or_chunked) {
    const int64_t total_kv_len = attn_metadata.total_kv_len;
    CHECK_GE(total_kv_len, tokens);

    auto [x_norm, attn_residual] = run_pre_norm();
    torch::Tensor qkv_a = xllm::kernel::mlu::matmul(
        x_norm, joyai_qkv_a_w_, std::nullopt, std::nullopt, 1.0, 0.0);

    torch::Tensor q_norm = torch::empty({tokens, kJoyaiQLoraRank}, opts);
    torch::Tensor c_kv_full =
        torch::empty({total_kv_len, kJoyaiKvLoraRank}, opts);
    torch::Tensor k_pe_full =
        torch::empty({total_kv_len, kJoyaiQkRopeDim}, opts);

    if (total_kv_len > tokens) {
      xllm::kernel::mlu::bangc::joyai_mla_qkv_norm_rope_cache(
          qkv_a,
          q_a_layernorm_->weight(),
          kv_a_layernorm_->weight(),
          joyai_cos_cache_,
          joyai_sin_cache_,
          pos_i32,
          slot_i32,
          q_norm,
          k_cache,
          std::nullopt,
          std::nullopt,
          /*write_k_cache=*/true,
          eps_f);
      const torch::Tensor bt_i32 =
          ensure_int32_contig(attn_metadata.block_table);
      const torch::Tensor kv_lens_i32 =
          ensure_int32_contig(attn_metadata.kv_seq_lens);
      const torch::Tensor kv_cu_i32 =
          ensure_int32_contig(attn_metadata.kv_cu_seq_lens);
      xllm::kernel::mlu::bangc::joyai_mla_gather_latent_split(k_cache,
                                                              bt_i32,
                                                              kv_lens_i32,
                                                              kv_cu_i32,
                                                              c_kv_full,
                                                              k_pe_full,
                                                              block_size_);
    } else {
      xllm::kernel::mlu::bangc::joyai_mla_qkv_norm_rope_cache(
          qkv_a,
          q_a_layernorm_->weight(),
          kv_a_layernorm_->weight(),
          joyai_cos_cache_,
          joyai_sin_cache_,
          pos_i32,
          slot_i32,
          q_norm,
          k_cache,
          c_kv_full,
          k_pe_full,
          /*write_k_cache=*/true,
          eps_f);
    }

    torch::Tensor query =
        xllm::kernel::mlu::matmul(
            q_norm, joyai_q_b_w_, std::nullopt, std::nullopt, 1.0, 0.0)
            .view({tokens, heads, kJoyaiQkHeadDim});
    xllm::kernel::mlu::bangc::joyai_mla_q_rope_inplace_prefill(
        query, joyai_cos_cache_, joyai_sin_cache_, pos_i32);

    torch::Tensor key_nope = xllm::kernel::mlu::matmul(
        c_kv_full, joyai_w_kc_2d_, std::nullopt, std::nullopt, 1.0, 0.0);
    torch::Tensor value =
        xllm::kernel::mlu::matmul(
            c_kv_full, joyai_w_vc_2d_, std::nullopt, std::nullopt, 1.0, 0.0)
            .view({total_kv_len, heads, kJoyaiVHeadDim});
    torch::Tensor key =
        torch::empty({total_kv_len, heads, kJoyaiQkHeadDim}, opts);
    xllm::kernel::mlu::bangc::joyai_mla_pack_k_nope_rope(
        key_nope, k_pe_full, key);

    torch::Tensor attn_out =
        torch::empty({tokens, heads, kJoyaiVHeadDim}, opts);
    std::optional<torch::Tensor> lse_none = std::nullopt;
    xllm::kernel::mlu::batch_prefill(
        query,
        key,
        value,
        attn_out,
        lse_none,
        attn_metadata.q_cu_seq_lens,
        attn_metadata.kv_cu_seq_lens,
        /*alibi_slope=*/std::nullopt,
        /*attn_bias=*/std::nullopt,
        /*q_quant_scale=*/std::nullopt,
        /*k_quant_scale=*/std::nullopt,
        /*v_quant_scale=*/std::nullopt,
        /*out_quant_scale=*/std::nullopt,
        /*block_table=*/std::nullopt,
        attn_metadata.max_query_len,
        attn_metadata.max_seq_len,
        scaling_,
        !attn_metadata.non_causal_window_right.has_value(),
        /*window_size_left=*/-1,
        attn_metadata.non_causal_window_right.value_or(-1),
        /*compute_dtype=*/"half",
        /*return_lse=*/false);

    return finish_o_proj_and_norm(
        attn_out.view({tokens, heads * kJoyaiVHeadDim}), attn_residual);
  }

  // Decode / MTP K=1 Tri-Specialized Union8 Persistent Mega-Fusion (T <= 64).
  // Allocate per-call scratch from the active stream/graph allocator so
  // concurrent streams and distinct MLU Graph mempools never alias.
  if (tokens <= kJoyaiMaxDecodeU8Tokens) {
    const torch::Tensor x_in = has_residual ? (x + residual.value()) : x;
    const auto f32_opts = opts.dtype(torch::kFloat32);
    torch::Tensor qkv_a_scratch =
        torch::empty({tokens, kJoyaiHiddenSize}, opts);
    torch::Tensor kpe_part_scratch =
        torch::empty({2, kJoyaiMaxDecodeU8Tokens, kJoyaiQkRopeDim}, f32_opts);
    torch::Tensor q_norm_scratch =
        torch::empty({tokens, kJoyaiQLoraRank}, opts);
    torch::Tensor q_input =
        torch::empty({tokens, heads, kJoyaiLatentDim}, opts);
    torch::Tensor attn_latent =
        torch::empty({tokens, heads, kJoyaiKvLoraRank}, opts);
    torch::Tensor attn_bmm_scratch =
        torch::empty({tokens, heads, kJoyaiVHeadDim}, opts);
    if (!is_tp_sharded) {
      xllm::kernel::mlu::bangc::joyai_mla_decode_pre_attn_u8(
          x_in,
          input_norm_weight,
          joyai_w_qkv_p_,
          q_a_layernorm_->weight(),
          kv_a_layernorm_->weight(),
          joyai_w_qb_p_,
          joyai_w_kc_p_,
          joyai_cos_cache_,
          joyai_sin_cache_,
          pos_i32,
          slot_i32,
          qkv_a_scratch,
          kpe_part_scratch,
          q_norm_scratch,
          k_cache,
          q_input,
          /*write_k_cache=*/true,
          eps_f);
    } else {
      xllm::kernel::mlu::bangc::joyai_mla_decode_pre_attn_u8_tp(
          x_in,
          input_norm_weight,
          joyai_w_qkv_p_,
          q_a_layernorm_->weight(),
          kv_a_layernorm_->weight(),
          joyai_w_qb_p_,
          joyai_w_kc_p_,
          joyai_cos_cache_,
          joyai_sin_cache_,
          pos_i32,
          slot_i32,
          qkv_a_scratch,
          kpe_part_scratch,
          q_norm_scratch,
          k_cache,
          q_input,
          heads,
          /*write_k_cache=*/true,
          eps_f);
    }

    torch::Tensor q_view = q_input.view({tokens, 1, heads, kJoyaiLatentDim});
    torch::Tensor al_view =
        attn_latent.view({tokens, 1, heads, kJoyaiKvLoraRank});
    std::optional<torch::Tensor> lse_none = std::nullopt;
    xllm::kernel::mlu::batch_decode(q_view,
                                    k_cache,
                                    al_view,
                                    attn_metadata.block_table,
                                    attn_metadata.kv_seq_lens,
                                    /*v_cache=*/std::nullopt,
                                    lse_none,
                                    /*q_quant_scale=*/std::nullopt,
                                    /*k_cache_quant_scale=*/std::nullopt,
                                    /*v_cache_quant_scale=*/std::nullopt,
                                    /*out_quant_scale=*/std::nullopt,
                                    /*alibi_slope=*/std::nullopt,
                                    /*mask=*/std::nullopt,
                                    /*compute_dtype=*/"half",
                                    attn_metadata.max_seq_len,
                                    /*window_size_left=*/-1,
                                    /*window_size_right=*/-1,
                                    scaling_,
                                    /*return_lse=*/false,
                                    /*kv_cache_quant_bit_size=*/-1);

    torch::Tensor residual_out = torch::empty_like(x_in);
    torch::Tensor ffn_in = torch::empty_like(x_in);
    if (!is_tp_sharded) {
      torch::Tensor part_ss_scratch =
          torch::empty({kJoyaiNumHeads, kJoyaiMaxDecodeU8Tokens}, f32_opts);
      xllm::kernel::mlu::bangc::joyai_mla_decode_post_attn_u8(attn_latent,
                                                              joyai_w_vc_p_,
                                                              joyai_w_o_p_,
                                                              x_in,
                                                              post_norm_weight,
                                                              attn_bmm_scratch,
                                                              part_ss_scratch,
                                                              residual_out,
                                                              ffn_in,
                                                              eps_f);
    } else {
      torch::Tensor o_partial = torch::empty_like(x_in);
      xllm::kernel::mlu::bangc::joyai_mla_decode_post_attn_u8_tp(
          attn_latent,
          joyai_w_vc_p_,
          joyai_w_o_p_,
          attn_bmm_scratch,
          o_partial,
          heads);
      torch::Tensor o_reduced =
          xllm::parallel_state::reduce(o_partial, tp_group_);
      xllm::kernel::mlu::bangc::joyai_mla_add_rmsnorm_2048(
          o_reduced, x_in, post_norm_weight, residual_out, ffn_in, eps_f);
    }
    return {ffn_in, residual_out};
  }

  // Decode T > 64 fused BangC fallback (MLU Graph capturable)
  auto [x_norm, attn_residual] = run_pre_norm();
  torch::Tensor qkv_a = xllm::kernel::mlu::matmul(
      x_norm, joyai_qkv_a_w_, std::nullopt, std::nullopt, 1.0, 0.0);
  torch::Tensor q_norm = torch::empty({tokens, kJoyaiQLoraRank}, opts);
  xllm::kernel::mlu::bangc::joyai_mla_qkv_norm_rope_cache(
      qkv_a,
      q_a_layernorm_->weight(),
      kv_a_layernorm_->weight(),
      joyai_cos_cache_,
      joyai_sin_cache_,
      pos_i32,
      slot_i32,
      q_norm,
      k_cache,
      std::nullopt,
      std::nullopt,
      /*write_k_cache=*/true,
      eps_f);

  torch::Tensor q =
      xllm::kernel::mlu::matmul(
          q_norm, joyai_q_b_w_, std::nullopt, std::nullopt, 1.0, 0.0)
          .view({tokens, heads, kJoyaiQkHeadDim});
  torch::Tensor q_input = torch::empty({tokens, heads, kJoyaiLatentDim}, opts);
  torch::Tensor q_nope_slice = q.slice(-1, 0, kJoyaiQkNopeDim).transpose(0, 1);
  torch::Tensor q_in_nope =
      q_input.slice(-1, 0, kJoyaiKvLoraRank).transpose(0, 1);
  torch::bmm_out(q_in_nope, q_nope_slice, w_kc_);
  xllm::kernel::mlu::bangc::joyai_mla_q_rope_pack_decode(
      q, joyai_cos_cache_, joyai_sin_cache_, pos_i32, q_input);

  torch::Tensor attn_latent =
      torch::empty({tokens, 1, heads, kJoyaiKvLoraRank}, opts);
  torch::Tensor q_view = q_input.view({tokens, 1, heads, kJoyaiLatentDim});
  std::optional<torch::Tensor> lse_none = std::nullopt;
  xllm::kernel::mlu::batch_decode(q_view,
                                  k_cache,
                                  attn_latent,
                                  attn_metadata.block_table,
                                  attn_metadata.kv_seq_lens,
                                  /*v_cache=*/std::nullopt,
                                  lse_none,
                                  /*q_quant_scale=*/std::nullopt,
                                  /*k_cache_quant_scale=*/std::nullopt,
                                  /*v_cache_quant_scale=*/std::nullopt,
                                  /*out_quant_scale=*/std::nullopt,
                                  /*alibi_slope=*/std::nullopt,
                                  /*mask=*/std::nullopt,
                                  /*compute_dtype=*/"half",
                                  attn_metadata.max_seq_len,
                                  /*window_size_left=*/-1,
                                  /*window_size_right=*/-1,
                                  scaling_,
                                  /*return_lse=*/false,
                                  /*kv_cache_quant_bit_size=*/-1);

  torch::Tensor attn_bmm = torch::empty({tokens, heads, kJoyaiVHeadDim}, opts);
  torch::Tensor attn_bmm_t = attn_bmm.transpose(0, 1);
  torch::bmm_out(
      attn_bmm_t,
      attn_latent.view({tokens, heads, kJoyaiKvLoraRank}).transpose(0, 1),
      w_vc_);
  return finish_o_proj_and_norm(attn_bmm.view({tokens, heads * kJoyaiVHeadDim}),
                                attn_residual);
}

torch::Tensor JoyaiAttentionImpl::forward_fallback(
    const torch::Tensor& positions,
    const torch::Tensor& hidden_states,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache) {
  std::optional<torch::Tensor> k_cache_scale = kv_cache.get_k_cache_scale();
  const bool has_quant_kv = k_cache_scale.has_value() &&
                            k_cache_scale->defined() &&
                            k_cache_scale->numel() > 0;
  // For non-quantized short chunked prefill (e.g., prefix-cached suffix or
  // tail chunks), avoid copying the entire global k_cache pool into a
  // contiguous V tensor inside generic AttentionImpl::prefill_forward.
  // Keep DCP cache-sharding and lightning-indexer paths on the base class.
  const bool can_use_short_decode =
      !attn_metadata.non_causal_window_right.has_value() &&
      sliding_window_ < 0 && attn_metadata.max_query_len > 0 &&
      attn_metadata.max_query_len * tp_heads_ <= 256 &&
      attn_metadata.q_cu_seq_lens.defined();
  const bool can_use_gathered_prefill = attn_metadata.total_kv_len > 0 &&
                                        attn_metadata.q_cu_seq_lens.defined() &&
                                        attn_metadata.kv_cu_seq_lens.defined();
  if (!enable_mla_cache_sharding_ && !enable_lighting_indexer_ &&
      attn_metadata.is_chunked_prefill && !attn_metadata.is_dummy &&
      !attn_metadata.is_mixed && !attn_metadata.prefill_without_cache &&
      !has_quant_kv &&
      attn_metadata.max_query_len < kMinUnabsorbedFallbackTokens &&
      attn_metadata.kv_seq_lens.defined() &&
      attn_metadata.block_table.defined() &&
      (can_use_short_decode || can_use_gathered_prefill)) {
    const int64_t heads = tp_heads_;
    const int64_t latent_head_size = kv_lora_rank_ + qk_rope_head_dim_;
    torch::Tensor q;
    torch::Tensor q_norm;
    torch::Tensor q_input =
        torch::empty({hidden_states.size(0), heads, latent_head_size},
                     hidden_states.options());
    torch::Tensor latent_cache;
    torch::Tensor k_cache = kv_cache.get_k_cache();
    prepare_mla_inputs(q,
                       q_norm,
                       q_input,
                       latent_cache,
                       hidden_states,
                       k_cache,
                       k_cache_scale,
                       positions,
                       attn_metadata,
                       /*enable_fused_qkv=*/false,
                       /*use_prompt_rope=*/false);
    torch::Tensor k_input = latent_cache.view({latent_cache.size(0), -1});
    update_mla_k_cache(k_input,
                       attn_metadata,
                       kv_cache,
                       k_cache_scale,
                       /*is_prefill_phase=*/true);

    torch::Tensor attn_output = torch::empty(
        {hidden_states.size(0), heads, kv_lora_rank_}, q_input.options());
    std::optional<torch::Tensor> lse_none = std::nullopt;
    if (can_use_short_decode) {
      xllm::kernel::mlu::batch_decode(q_input,
                                      k_cache,
                                      attn_output,
                                      attn_metadata.block_table,
                                      attn_metadata.kv_seq_lens,
                                      /*v_cache=*/std::nullopt,
                                      lse_none,
                                      /*q_quant_scale=*/std::nullopt,
                                      /*k_cache_quant_scale=*/std::nullopt,
                                      /*v_cache_quant_scale=*/std::nullopt,
                                      /*out_quant_scale=*/std::nullopt,
                                      /*alibi_slope=*/std::nullopt,
                                      /*mask=*/std::nullopt,
                                      /*compute_dtype=*/"float",
                                      attn_metadata.max_seq_len,
                                      sliding_window_,
                                      /*window_size_right=*/-1,
                                      scaling_,
                                      /*return_lse=*/false,
                                      /*kv_cache_quant_bit_size=*/-1,
                                      attn_metadata.q_cu_seq_lens,
                                      attn_metadata.max_query_len);
      return project_output(attn_output, heads);
    }
    torch::Tensor gathered_key = torch::empty(
        {attn_metadata.total_kv_len, 1, latent_head_size}, q_input.options());
    xllm::kernel::ReshapeFromCacheParams gather_params;
    gather_params.key = gathered_key;
    gather_params.key_cache = k_cache;
    gather_params.context_lengths = attn_metadata.kv_seq_lens;
    gather_params.max_context_len = attn_metadata.max_seq_len;
    gather_params.block_tables = attn_metadata.block_table;
    xllm::kernel::reshape_from_cache(gather_params);
    torch::Tensor gathered_value =
        gathered_key.slice(-1, 0, kv_lora_rank_).contiguous();
    xllm::kernel::mlu::batch_prefill(
        q_input,
        gathered_key,
        gathered_value,
        attn_output,
        lse_none,
        attn_metadata.q_cu_seq_lens,
        attn_metadata.kv_cu_seq_lens,
        /*alibi_slope=*/std::nullopt,
        /*attn_bias=*/std::nullopt,
        /*q_quant_scale=*/std::nullopt,
        /*k_quant_scale=*/std::nullopt,
        /*v_quant_scale=*/std::nullopt,
        /*out_quant_scale=*/std::nullopt,
        /*block_table=*/std::nullopt,
        attn_metadata.max_query_len,
        attn_metadata.max_seq_len,
        scaling_,
        !attn_metadata.non_causal_window_right.has_value(),
        sliding_window_,
        attn_metadata.non_causal_window_right.value_or(-1),
        /*compute_dtype=*/"half",
        /*return_lse=*/false);
    return project_output(attn_output, heads);
  }

  return DeepseekV32AttentionImpl::forward(
             positions, hidden_states, attn_metadata, kv_cache)
      .output;
}

void JoyaiAttentionImpl::load_state_dict(const StateDict& state_dict) {
  DeepseekV32AttentionImpl::load_state_dict(state_dict);
  if (state_dict.size() > 0) {
    bangc_weights_ready_ = false;
  }
  prepare_bangc_mla_weights();
}

}  // namespace layer
}  // namespace xllm
