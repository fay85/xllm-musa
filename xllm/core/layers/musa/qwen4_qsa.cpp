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

#include "layers/musa/qwen4_qsa.h"

#include <glog/logging.h>

#include <vector>

#include "core/kernels/ops_api.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/musa/pcp_context.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/kernels/musa/mrope.h"
#include "core/kernels/musa/musa_ops_api.h"

namespace xllm {
namespace layer {
namespace {

constexpr int64_t kQueryChunk = 32;

torch::Tensor slots_for_qsa_keys(const AttentionMetadata& attn_metadata,
                                 int64_t rows) {
  if (attn_metadata.pcp_context != nullptr &&
      attn_metadata.pcp_context->global_slot_mapping.defined() &&
      attn_metadata.pcp_context->global_slot_mapping.numel() == rows) {
    return attn_metadata.pcp_context->global_slot_mapping;
  }
  if (attn_metadata.slot_mapping.defined() &&
      attn_metadata.slot_mapping.numel() == rows) {
    return attn_metadata.slot_mapping;
  }
  return torch::Tensor();
}

void store_qsa_kv(const torch::Tensor& key,
                  const torch::Tensor& value,
                  const torch::Tensor& slots,
                  KVCache& kv_cache) {
  if (!slots.defined() || key.size(0) == 0 || slots.numel() != key.size(0)) {
    return;
  }
  const torch::Tensor k_cache = kv_cache.get_k_cache();
  const torch::Tensor v_cache = kv_cache.get_v_cache();
  if (!k_cache.defined() || !v_cache.defined() || k_cache.numel() == 0 ||
      v_cache.numel() == 0) {
    return;
  }
  xllm::kernel::ReshapePagedCacheParams params;
  params.key = key.contiguous();
  params.value = value.contiguous();
  params.k_cache = k_cache;
  params.v_cache = v_cache;
  params.slot_mapping =
      slots.to(torch::TensorOptions().dtype(torch::kInt32).device(key.device()))
          .contiguous();
  params.direction = false;
  xllm::kernel::reshape_paged_cache(params);
}

torch::Tensor history_slots(const AttentionMetadata& attn_metadata,
                            int64_t count,
                            int64_t block_size,
                            const torch::Device& device) {
  if (count <= 0 || block_size <= 0 || !attn_metadata.block_table.defined() ||
      attn_metadata.block_table.numel() == 0) {
    return torch::Tensor();
  }
  const torch::Tensor row = attn_metadata.block_table.dim() == 1
                                ? attn_metadata.block_table
                                : attn_metadata.block_table[0];
  const torch::Tensor cpu = row.to(torch::kCPU).to(torch::kLong);
  if (cpu.numel() * block_size < count) {
    return torch::Tensor();
  }
  std::vector<int64_t> ids;
  ids.reserve(static_cast<size_t>(count));
  for (int64_t token = 0; token < count; ++token) {
    const int64_t block = cpu[token / block_size].item<int64_t>();
    if (block < 0) {
      return torch::Tensor();
    }
    ids.push_back(block * block_size + (token % block_size));
  }
  return torch::tensor(
      ids, torch::TensorOptions().dtype(torch::kLong).device(device));
}

torch::Tensor gather_qsa_rows(const torch::Tensor& cache,
                              const torch::Tensor& slots) {
  return cache.view({-1, cache.size(2), cache.size(3)}).index_select(0, slots);
}


void apply_rope(PartialRotaryEmbedding& rotary,
                const torch::Tensor& positions,
                torch::Tensor& query,
                torch::Tensor& key,
                int64_t head_dim,
                int64_t rotary_dim,
                const std::vector<int64_t>& mrope_section,
                bool interleaved) {
  if (!mrope_section.empty() && positions.dim() == 2) {
    xllm::kernel::musa::partial_mrope_embedding(positions,
                                               query,
                                               key,
                                               rotary->get_cos_sin_cache(),
                                               head_dim,
                                               rotary_dim,
                                               mrope_section,
                                               interleaved);
    return;
  }
  rotary->forward(positions, query, key);
}

torch::Tensor mean_pool_groups(const torch::Tensor& keys,
                               int64_t first_position,
                               int32_t ratio,
                               int64_t* group_base) {
  const int64_t length = keys.size(0);
  const int64_t last = first_position + length;
  const int64_t start_group = (first_position + ratio - 1) / ratio;
  const int64_t end_group = last / ratio;
  *group_base = start_group;
  if (end_group <= start_group) {
    return torch::empty({0, keys.size(1), keys.size(2)}, keys.options());
  }
  const int64_t local_begin = start_group * ratio - first_position;
  const int64_t local_end = end_group * ratio - first_position;
  const int64_t groups = end_group - start_group;
  auto window = keys.slice(0, local_begin, local_end);
  return window.view({groups, ratio, keys.size(1), keys.size(2)}).mean(1);
}

}  // namespace

Qwen4QSAImpl::Qwen4QSAImpl(const ModelArgs& args,
                           const QuantArgs& quant_args,
                           const ParallelArgs& parallel_args,
                           const torch::TensorOptions& options,
                           int32_t layer_id)
    : layer_id_(layer_id) {
  const int64_t tp_size = parallel_args.tp_group_->world_size();
  const int64_t total_heads = args.n_heads();
  const int64_t total_kv_heads = args.n_kv_heads().value_or(args.n_heads());
  CHECK_EQ(total_heads % tp_size, 0);
  num_heads_ = total_heads / tp_size;
  int64_t kv_replicas = 1;
  if (total_kv_heads >= tp_size) {
    CHECK_EQ(total_kv_heads % tp_size, 0);
    num_kv_heads_ = total_kv_heads / tp_size;
  } else {
    CHECK_EQ(tp_size % total_kv_heads, 0);
    num_kv_heads_ = 1;
    kv_replicas = tp_size / total_kv_heads;
  }
  head_dim_ = args.head_dim();
  q_size_ = num_heads_ * head_dim_;
  kv_size_ = num_kv_heads_ * head_dim_;
  scale_ = 1.0 / std::sqrt(static_cast<double>(head_dim_));
  rotary_dim_ = static_cast<int64_t>(head_dim_ * args.partial_rotary_factor());
  index_heads_ = args.indexer_n_heads();
  index_kv_heads_ = args.indexer_kv_heads();
  index_head_dim_ = args.indexer_head_dim();
  compress_ratio_ = args.indexer_compress_ratio();
  token_budget_ = args.indexer_budget();
  mrope_section_ = args.rope_scaling_mrope_section();
  mrope_interleaved_ = args.rope_scaling_mrope_interleaved();
  CHECK_GT(compress_ratio_, 0);
  CHECK_GT(token_budget_, 0);
  CHECK_EQ(index_kv_heads_, 1) << "Qwen4 QSA indexer KV heads are replicated";
  CHECK_LE(rotary_dim_, index_head_dim_);

  qkv_proj_ = register_module(
      "qkv_proj",
      QKVParallelLinear(args.hidden_size(),
                        num_heads_ * 2,
                        num_kv_heads_,
                        head_dim_,
                        kv_replicas,
                        /*bias=*/false,
                        /*gather_output=*/false,
                        parallel_args,
                        options,
                        quant_args));
  is_mtp_draft_ = args.model_type() == "qwen4_moe_mtp";
  graph_decode_attention_ = register_module(
      "graph_decode_attention",
      Attention(
          num_heads_, head_dim_, scale_, num_kv_heads_, /*sliding_window=*/-1));
  o_proj_ = register_module("o_proj",
                            RowParallelLinear(total_heads * head_dim_,
                                              args.hidden_size(),
                                              /*bias=*/false,
                                              /*input_is_parallelized=*/true,
                                              /*if_reduce_results=*/true,
                                              quant_args,
                                              parallel_args.tp_group_,
                                              options));
  q_norm_ = register_module(
      "q_norm", Qwen3NextRMSNorm(head_dim_, args.rms_norm_eps(), options));
  k_norm_ = register_module(
      "k_norm", Qwen3NextRMSNorm(head_dim_, args.rms_norm_eps(), options));
  index_q_norm_ = register_module(
      "indexer_q_layernorm",
      Qwen3NextRMSNorm(index_head_dim_, args.rms_norm_eps(), options));
  index_k_norm_ = register_module(
      "indexer_k_layernorm",
      Qwen3NextRMSNorm(index_head_dim_, args.rms_norm_eps(), options));
  index_qk_proj_ = register_module(
      "indexer_index_qk_proj",
      ReplicatedLinear(args.hidden_size(),
                       (index_heads_ + index_kv_heads_) * index_head_dim_,
                       /*bias=*/false,
                       quant_args,
                       options));
  rotary_emb_ = register_module(
      "rotary_emb",
      PartialRotaryEmbedding(rotary_dim_,
                             args.max_position_embeddings(),
                             static_cast<int64_t>(args.rope_theta()),
                             head_dim_,
                             /*is_neox_style=*/true,
                             /*interleaved=*/false,
                             options));
  index_rotary_emb_ = register_module(
      "indexer_rotary_emb",
      PartialRotaryEmbedding(rotary_dim_,
                             args.max_position_embeddings(),
                             static_cast<int64_t>(args.rope_theta()),
                             index_head_dim_,
                             /*is_neox_style=*/true,
                             /*interleaved=*/false,
                             options));
  (void)layer_id_;
}

torch::Tensor Qwen4QSAImpl::attend_request(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& index_query,
    const torch::Tensor& raw_index_key,
                               const torch::Tensor& positions) {
  const int64_t length = query.size(0);
  auto output = torch::zeros({length, num_heads_, head_dim_}, query.options());
  if (length == 0) {
    return output.view({0, q_size_});
  }
  const int64_t first_position = positions.dim() == 1
                                     ? positions[0].item<int64_t>()
                                     : positions[0][0].item<int64_t>();
  int64_t group_base = 0;
  auto pooled = mean_pool_groups(
      raw_index_key, first_position, compress_ratio_, &group_base);
  const int64_t groups = pooled.size(0);
  torch::Tensor compressed;
  if (groups > 0) {
    auto pooled_norm = pooled.reshape({groups, index_head_dim_});
    auto normed = std::get<0>(index_k_norm_->forward(pooled_norm));
    auto group_positions = torch::arange(
        group_base * compress_ratio_,
        (group_base + groups) * compress_ratio_,
        compress_ratio_,
        positions.options());
    auto dummy_key = torch::empty_like(normed);
    apply_rope(index_rotary_emb_,
               group_positions,
               normed,
               dummy_key,
               index_head_dim_,
               rotary_dim_,
               mrope_section_,
               mrope_interleaved_);
    compressed = normed;
  }

  const int64_t group_width = token_budget_ / compress_ratio_;
  const int64_t tail_width = compress_ratio_ - 1;
  const int64_t width = group_width * compress_ratio_ + tail_width;
  auto indices = torch::zeros({length, width},
                              torch::dtype(torch::kLong).device(query.device()));
  auto valid = torch::zeros({length, width},
                            torch::dtype(torch::kBool).device(query.device()));
  if (groups > 0) {
    auto scores = torch::matmul(index_query.to(torch::kFloat32),
                                compressed.to(torch::kFloat32).transpose(0, 1));
    scores = scores.clamp_min(0).sum(/*dim=*/1);
    auto query_positions =
        positions.dim() == 1 ? positions : positions.select(0, 0);
    auto group_last =
        torch::arange(group_base, group_base + groups, query_positions.options()) *
            compress_ratio_ +
        (compress_ratio_ - 1);
    scores = scores.masked_fill(
        group_last.unsqueeze(0).gt(query_positions.unsqueeze(1)),
        -std::numeric_limits<float>::infinity());
    const int64_t k = std::min(group_width, groups);
    auto selected = std::get<1>(scores.topk(k, /*dim=*/-1));
    auto offsets = torch::arange(compress_ratio_, selected.options());
    auto token_ids =
        (selected + group_base).unsqueeze(-1) * compress_ratio_ + offsets;
    auto selected_last =
        (selected + group_base) * compress_ratio_ + (compress_ratio_ - 1);
    auto group_visible = selected_last.le(query_positions.unsqueeze(1));
    token_ids = token_ids.reshape({length, k * compress_ratio_}) - first_position;
    auto token_valid = token_ids.ge(0) & token_ids.lt(length) &
                       group_visible.repeat_interleave(compress_ratio_, 1);
    indices.slice(1, 0, token_ids.size(1)).copy_(token_ids.clamp(0, length - 1));
    valid.slice(1, 0, token_ids.size(1)).copy_(token_valid);
  }

  auto query_positions = positions.dim() == 1 ? positions : positions.select(0, 0);
  auto local_positions = query_positions - first_position;
  auto open_offset = torch::remainder(query_positions, compress_ratio_);
  auto incomplete = open_offset.ne(compress_ratio_ - 1);
  for (int64_t tap = 0; tap < tail_width; ++tap) {
    auto token = local_positions - open_offset + tap;
    auto keep = incomplete & token.ge(0) & token.le(local_positions) &
                token.lt(length);
    const int64_t column = group_width * compress_ratio_ + tap;
    auto column_ids = indices.select(1, column);
    column_ids.copy_(torch::where(keep, token, column_ids));
    valid.select(1, column).copy_(keep);
  }
  auto covered = valid.any(/*dim=*/1);
  auto current = local_positions.clamp(0, length - 1);
  auto fallback = covered.logical_not();
  auto first_ids = indices.select(1, 0);
  first_ids.copy_(torch::where(fallback, current, first_ids));
  valid.select(1, 0).copy_(torch::logical_or(valid.select(1, 0), fallback));

  const int64_t repeat = num_heads_ / num_kv_heads_;
  auto key_heads = key.repeat_interleave(repeat, /*dim=*/1);
  auto value_heads = value.repeat_interleave(repeat, /*dim=*/1);
  for (int64_t start = 0; start < length; start += kQueryChunk) {
    const int64_t end = std::min(length, start + kQueryChunk);
    auto idx = indices.slice(0, start, end);
    auto mask = valid.slice(0, start, end);
    auto query_chunk = query.slice(0, start, end).to(torch::kFloat32);
    auto key_chunk = key_heads.index({idx}).permute({0, 2, 1, 3}).to(torch::kFloat32);
    auto value_chunk =
        value_heads.index({idx}).permute({0, 2, 1, 3}).to(torch::kFloat32);
    auto scores = torch::matmul(query_chunk.unsqueeze(2),
                                key_chunk.transpose(-1, -2))
                      .squeeze(2) *
                  scale_;
    scores = scores.masked_fill(mask.unsqueeze(1).logical_not(),
                                -std::numeric_limits<float>::infinity());
    auto weights = torch::softmax(scores, /*dim=*/-1);
    weights = torch::where(mask.unsqueeze(1), weights, torch::zeros_like(weights));
    auto mixed = torch::matmul(weights.unsqueeze(2), value_chunk).squeeze(2);
    output.slice(0, start, end).copy_(mixed.to(query.scalar_type()));
  }
  return output.reshape({length, q_size_});
}

torch::Tensor Qwen4QSAImpl::attend_cached(const torch::Tensor& query,
                                         const torch::Tensor& key,
                                         const torch::Tensor& value,
                                         int64_t history) const {
  const int64_t queries = query.size(0);
  const int64_t tokens = key.size(0);
  const int64_t repeat = num_heads_ / num_kv_heads_;
  auto key_heads = key.repeat_interleave(repeat, /*dim=*/1).to(torch::kFloat32);
  auto value_heads =
      value.repeat_interleave(repeat, /*dim=*/1).to(torch::kFloat32);
  auto scores = torch::matmul(query.to(torch::kFloat32).permute({1, 0, 2}),
                              key_heads.permute({1, 2, 0})) *
                scale_;
  const auto index_options =
      torch::TensorOptions().dtype(torch::kLong).device(query.device());
  auto query_pos = torch::arange(queries, index_options) + history;
  auto key_pos = torch::arange(tokens, index_options);
  auto visible = key_pos.view({1, tokens}).le(query_pos.view({queries, 1}));
  scores = scores.masked_fill(visible.unsqueeze(0).logical_not(),
                              -std::numeric_limits<float>::infinity());
  auto weights = torch::softmax(scores, /*dim=*/-1);
  auto mixed = torch::matmul(weights, value_heads.permute({1, 0, 2}));
  return mixed.permute({1, 0, 2})
      .contiguous()
      .to(query.scalar_type())
      .reshape({queries, q_size_});
}

torch::Tensor Qwen4QSAImpl::forward(const torch::Tensor& hidden,
                                    const torch::Tensor& positions,
                                    const std::vector<int32_t>& cu_seqlens,
                                    KVCache& kv_cache,
                                    const AttentionMetadata& attn_metadata) {
  const int64_t tokens = hidden.size(0);
  auto qkv = qkv_proj_->forward(hidden);
  auto query = qkv.slice(-1, 0, q_size_).view({tokens, num_heads_, head_dim_});
  auto gate = qkv.slice(-1, q_size_, q_size_ * 2);
  auto key = qkv.slice(-1, q_size_ * 2, q_size_ * 2 + kv_size_)
                 .view({tokens, num_kv_heads_, head_dim_});
  auto value = qkv.slice(-1, q_size_ * 2 + kv_size_).view(
      {tokens, num_kv_heads_, head_dim_});
  query = std::get<0>(q_norm_->forward(query));
  key = std::get<0>(k_norm_->forward(key));
  auto flat_query = query.reshape({tokens, q_size_});
  auto flat_key = key.reshape({tokens, kv_size_});
  apply_rope(rotary_emb_,
             positions,
             flat_query,
             flat_key,
             head_dim_,
             rotary_dim_,
             mrope_section_,
             mrope_interleaved_);
  query = flat_query.view({tokens, num_heads_, head_dim_});
  key = flat_key.view({tokens, num_kv_heads_, head_dim_});

  const bool decode =
      !attn_metadata.is_prefill && !attn_metadata.is_chunked_prefill;
  // When max_seq_len <= token_budget_ (2048), QSA sparse selection covers every
  // prior token, so prefill is exact dense causal attention. Use FlashAttention
  // directly instead of the O(T^2) chunked FP32 PyTorch fallback.
  const bool dense_prefill_within_budget =
      attn_metadata.is_prefill && !attn_metadata.is_chunked_prefill &&
      attn_metadata.max_seq_len > 0 &&
      attn_metadata.max_seq_len <= token_budget_;
  if (attn_metadata.is_spec_verify || decode || dense_prefill_within_budget) {
    query = query.contiguous();
    key = key.contiguous();
    value = value.contiguous();
    // Match the eager continuation's dense causal attention over live K/V.
    auto [attended, lse] = graph_decode_attention_->forward(
        attn_metadata, query, key, value, kv_cache);
    xllm::kernel::musa::mul_sigmoid_gate_inplace(attended, gate);
    return o_proj_->forward(attended);
  }

  auto index_qk = index_qk_proj_->forward(hidden);
  const int64_t index_q_size = index_heads_ * index_head_dim_;
  auto index_query =
      index_qk.slice(-1, 0, index_q_size).view({tokens, index_heads_, index_head_dim_});
  auto raw_index_key = index_qk.slice(-1, index_q_size)
                           .view({tokens, index_kv_heads_, index_head_dim_});
  index_query = std::get<0>(index_q_norm_->forward(index_query));
  auto flat_index_query = index_query.reshape({tokens, index_q_size});
  auto dummy_index_key =
      torch::empty({tokens, index_head_dim_}, flat_index_query.options());
  apply_rope(index_rotary_emb_,
             positions,
             flat_index_query,
             dummy_index_key,
             index_head_dim_,
             rotary_dim_,
             mrope_section_,
             mrope_interleaved_);
  index_query = flat_index_query.view({tokens, index_heads_, index_head_dim_});

  std::vector<int32_t> bounds = cu_seqlens;
  if (bounds.size() < 2) {
    bounds = {0, static_cast<int32_t>(tokens)};
  }
  auto attended = torch::empty({tokens, q_size_}, hidden.options());
  for (size_t request = 0; request + 1 < bounds.size(); ++request) {
    const int32_t begin = bounds[request];
    const int32_t end = bounds[request + 1];
    if (end <= begin) {
      continue;
    }
    auto request_positions = positions.dim() == 1
                                 ? positions.slice(0, begin, end)
                                 : positions.slice(1, begin, end);
    auto request_query = query.slice(0, begin, end);
    auto request_key = key.slice(0, begin, end);
    auto request_value = value.slice(0, begin, end);
    const bool one_sequence = bounds.size() == 2;
    const int64_t first_position =
        request_positions.numel() == 0
            ? 0
            : request_positions.flatten()[0].item<int64_t>();
    torch::Tensor request_out;
    store_qsa_kv(request_key,
                 request_value,
                 slots_for_qsa_keys(attn_metadata, request_key.size(0)),
                 kv_cache);
    if (one_sequence && first_position == 0) {
      cached_k_ = request_key.contiguous();
      cached_v_ = request_value.contiguous();
      request_out = attend_request(request_query,
                                   request_key,
                                   request_value,
                                   index_query.slice(0, begin, end),
                                   raw_index_key.slice(0, begin, end),
                                   request_positions);
    } else if (one_sequence && cached_k_.defined() &&
               cached_k_.size(0) == first_position) {
      auto all_key = torch::cat({cached_k_, request_key}, /*dim=*/0);
      auto all_value = torch::cat({cached_v_, request_value}, /*dim=*/0);
      request_out =
          attend_cached(request_query, all_key, all_value, first_position);
      cached_k_ = all_key;
      cached_v_ = all_value;
    } else if (one_sequence && first_position > 0) {
      const torch::Tensor k_cache = kv_cache.get_k_cache();
      const torch::Tensor v_cache = kv_cache.get_v_cache();
      torch::Tensor hist_slots;
      if (k_cache.defined() && v_cache.defined() && k_cache.dim() == 4 &&
          k_cache.size(1) > 0) {
        hist_slots = history_slots(attn_metadata,
                                   first_position,
                                   k_cache.size(1),
                                   request_key.device());
      }
      if (hist_slots.defined()) {
        const torch::Tensor hist_k = gather_qsa_rows(k_cache, hist_slots);
        const torch::Tensor hist_v = gather_qsa_rows(v_cache, hist_slots);
        auto all_key = torch::cat({hist_k, request_key}, /*dim=*/0);
        auto all_value = torch::cat({hist_v, request_value}, /*dim=*/0);
        request_out =
            attend_cached(request_query, all_key, all_value, first_position);
        cached_k_ = all_key;
        cached_v_ = all_value;
      } else {
        request_out = attend_request(request_query,
                                     request_key,
                                     request_value,
                                     index_query.slice(0, begin, end),
                                     raw_index_key.slice(0, begin, end),
                                     request_positions);
      }
    } else {
      request_out = attend_request(request_query,
                                   request_key,
                                   request_value,
                                   index_query.slice(0, begin, end),
                                   raw_index_key.slice(0, begin, end),
                                   request_positions);
    }
    attended.slice(0, begin, end).copy_(request_out);
  }
  xllm::kernel::musa::mul_sigmoid_gate_inplace(attended, gate);
  return o_proj_->forward(attended);
}

void Qwen4QSAImpl::load_state_dict(const StateDict& state_dict) {
  qkv_proj_->load_state_dict(state_dict, {"q_proj.", "k_proj.", "v_proj."});
  if (qkv_proj_->is_weight_loaded() && !qkv_reordered_ &&
      !c10::isFloat8Type(qkv_proj_->weight().scalar_type())) {
    auto weight = qkv_proj_->weight();
    auto rows = weight.slice(0, 0, q_size_ * 2);
    const int64_t hidden = weight.size(1);
    auto grouped = rows.view({num_heads_, 2 * head_dim_, hidden});
    auto query = grouped.slice(1, 0, head_dim_).reshape({q_size_, hidden});
    auto gate =
        grouped.slice(1, head_dim_, 2 * head_dim_).reshape({q_size_, hidden});
    rows.copy_(torch::cat({query, gate}, 0));
    qkv_reordered_ = true;
  }
  o_proj_->load_state_dict(state_dict.get_dict_with_prefix("o_proj."));
  if (auto weight = state_dict.get_tensor("q_norm.weight"); weight.defined()) {
    q_norm_->load_state_dict(StateDict({{"weight", weight}}));
  }
  if (auto weight = state_dict.get_tensor("k_norm.weight"); weight.defined()) {
    k_norm_->load_state_dict(StateDict({{"weight", weight}}));
  }
  index_qk_proj_->load_state_dict(
      state_dict.get_dict_with_prefix("indexer.index_qk_proj."));
  if (auto weight = state_dict.get_tensor("indexer.q_layernorm.weight");
      weight.defined()) {
    index_q_norm_->load_state_dict(StateDict({{"weight", weight}}));
  }
  if (auto weight = state_dict.get_tensor("indexer.k_layernorm.weight");
      weight.defined()) {
    index_k_norm_->load_state_dict(StateDict({{"weight", weight}}));
  }
}

void Qwen4QSAImpl::verify_loaded_weights(const std::string& prefix) const {
  CHECK(qkv_proj_->is_weight_loaded()) << "Missing " << prefix << "qkv_proj";
  CHECK(o_proj_->is_weight_loaded()) << "Missing " << prefix << "o_proj";
  CHECK(q_norm_->is_weight_loaded()) << "Missing " << prefix << "q_norm.weight";
  CHECK(k_norm_->is_weight_loaded()) << "Missing " << prefix << "k_norm.weight";
  CHECK(index_qk_proj_->is_weight_loaded())
      << "Missing " << prefix << "indexer.index_qk_proj.weight";
  CHECK(index_q_norm_->is_weight_loaded())
      << "Missing " << prefix << "indexer.q_layernorm.weight";
  CHECK(index_k_norm_->is_weight_loaded())
      << "Missing " << prefix << "indexer.k_layernorm.weight";
}

}  // namespace layer
}  // namespace xllm
