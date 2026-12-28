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

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <vector>

#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/kernels/musa/attention_runner.h"
#include "core/kernels/musa/global_capture_instance.h"
#include "core/kernels/musa/mrope.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/kernels/ops_api.h"
#include "core/layers/common/attention_metadata.h"
#include "core/layers/musa/pcp_context.h"
#include "core/platform/device.h"
#include "framework/kv_cache/cache_layout_builder.h"


namespace xllm::kernel::musa {
void qwen4_qsa_fused_qknorm_mrope_vcopy(
    const torch::Tensor& qkv,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    torch::Tensor& v_out,
    int64_t num_q_heads,
    int64_t num_kv_heads,
    const std::vector<int64_t>& mrope_section,
    bool interleaved,
    double eps);
}  // namespace xllm::kernel::musa

namespace xllm {
namespace layer {
namespace {

constexpr int64_t kQueryChunk = 32;
constexpr char kMateQsaPrefillUri[] = "qwen4_qsa_prefill_h16_hkv2_qinit";

bool use_mate_prefill() {
  static const bool enabled = [] {
    const char* value = std::getenv("XLLM_QWEN4_QSA_MATE_PREFILL");
    return value == nullptr || value[0] != '0';
  }();
  return enabled;
}

bool can_use_mate_prefill(const torch::Tensor& query,
                          const torch::Tensor& key,
                          const torch::Tensor& value,
                          double scale,
                          bool use_mate) {
  namespace musa = xllm::kernel::musa;
  if (!use_mate || query.size(0) <= 32 || query.size(1) != 16 ||
      key.size(1) != 2 || query.size(2) != 256 ||
      query.scalar_type() != torch::kBFloat16 || scale != 0.0625 ||
      !key.is_contiguous() || !value.is_contiguous()) {
    return false;
  }

  static const bool available =
      std::ifstream(musa::path_to_uri_so_lib(kMateQsaPrefillUri)).good();
  if (!available) {
    LOG_FIRST_N(WARNING, 1)
        << "Qwen4 MATE QSA prefill bundle missing: " << kMateQsaPrefillUri;
    return false;
  }
  return true;
}

torch::Tensor run_sparse_prefill_attention(const torch::Tensor& query,
                                           const torch::Tensor& key,
                                           const torch::Tensor& value,
                                           const torch::Tensor& indices,
                                           const torch::Tensor& mask,
                                           double scale,
                                           bool use_mate) {
  namespace musa = xllm::kernel::musa;
  const bool already_packed = indices.scalar_type() == torch::kInt32;
  if (!already_packed &&
      !can_use_mate_prefill(query, key, value, scale, use_mate)) {
    return musa::qwen4_qsa_sparse_attention(
        query, key, value, indices, mask, scale);
  }
  const auto packed = already_packed
                          ? indices
                          : indices.masked_fill(mask.logical_not(), -1)
                                .to(torch::kInt32)
                                .contiguous();
  const auto q = query.contiguous();
  auto output = torch::empty_like(q);
  // The eager default stream may use a separate FFI stream. Order the
  // metadata producer and the attention output consumer around the FFI call.
  musa::TvmffiStreamGuard stream_guard(q.device());
  auto function = musa::get_function(kMateQsaPrefillUri, "main");
  function(musa::to_ffi_tensor_view(q),
           musa::to_ffi_tensor_view(key),
           musa::to_ffi_tensor_view(value),
           musa::to_ffi_tensor_view(packed),
           musa::to_ffi_tensor_view(output));
  LOG_FIRST_N(INFO, 1) << "Qwen4 MATE QSA prefill kernel="
                       << kMateQsaPrefillUri;
  return output;
}

torch::Tensor reduce_prefill_scores(const torch::Tensor& scores,
                                    const torch::Tensor& group_ends,
                                    const torch::Tensor& query_positions,
                                    int32_t group_size) {
  if (scores.size(1) == 4 && scores.is_contiguous()) {
    return xllm::kernel::musa::qwen4_qsa_reduce_prefill_scores(
        scores, query_positions, group_size);
  }
  auto reduced = scores.clamp_min(0).sum(1);
  return reduced.masked_fill_(
      group_ends.unsqueeze(0).gt(query_positions.unsqueeze(1)),
      -std::numeric_limits<float>::infinity());
}

bool use_fused_prefill_indices() {
  static const bool enabled = [] {
    const char* value = std::getenv("XLLM_QWEN4_QSA_FUSED_INDICES");
    return value == nullptr || value[0] != '0';
  }();
  return enabled;
}

bool use_fast_qsa_decode() {
  static const bool enabled = [] {
    const char* value = std::getenv("XLLM_QWEN4_QSA_FAST_DECODE");
    return value == nullptr || value[0] != '0';
  }();
  return enabled;
}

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

torch::Tensor qsa_index_keys(const torch::Tensor& cache, int64_t head_dim) {
  return cache.view({-1, cache.size(3)}).slice(1, 0, head_dim);
}

torch::Tensor qsa_index_positions(const torch::Tensor& cache,
                                  int64_t head_dim,
                                  const torch::Tensor& first_slots,
                                  bool mrope,
                                  const torch::Tensor& valid_mask = {}) {
  auto positions =
      cache.view({-1, cache.size(3)})
          .slice(1, head_dim, head_dim + kQwen4IndexPositionColumns)
          .view(torch::kInt32)
          .index_select(0, first_slots.to(torch::kLong));
  if (valid_mask.defined()) {
    positions.masked_fill_(valid_mask.logical_not().unsqueeze(1), 0);
  }
  return mrope ? positions.transpose(0, 1).contiguous()
               : positions.select(1, 0).contiguous();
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
  use_mate_prefill_ = use_mate_prefill();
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

  qkv_proj_ = register_module("qkv_proj",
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
  graph_decode_attention_ = register_module("graph_decode_attention",
                                            Attention(num_heads_,
                                                      head_dim_,
                                                      scale_,
                                                      num_kv_heads_,
                                                      /*sliding_window=*/-1));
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

torch::Tensor Qwen4QSAImpl::attend_request(const torch::Tensor& query,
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
    auto group_positions =
        torch::arange(group_base * compress_ratio_,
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
  auto indices = torch::zeros(
      {length, width}, torch::dtype(torch::kLong).device(query.device()));
  auto valid = torch::zeros({length, width},
                            torch::dtype(torch::kBool).device(query.device()));
  if (groups > 0) {
    auto scores = torch::matmul(index_query.to(torch::kFloat32),
                                compressed.to(torch::kFloat32).transpose(0, 1));
    scores = scores.clamp_min(0).sum(/*dim=*/1);
    auto query_positions =
        positions.dim() == 1 ? positions : positions.select(0, 0);
    auto group_last =
        torch::arange(
            group_base, group_base + groups, query_positions.options()) *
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
    token_ids =
        token_ids.reshape({length, k * compress_ratio_}) - first_position;
    auto token_valid = token_ids.ge(0) & token_ids.lt(length) &
                       group_visible.repeat_interleave(compress_ratio_, 1);
    indices.slice(1, 0, token_ids.size(1))
        .copy_(token_ids.clamp(0, length - 1));
    valid.slice(1, 0, token_ids.size(1)).copy_(token_valid);
  }

  auto query_positions =
      positions.dim() == 1 ? positions : positions.select(0, 0);
  auto local_positions = query_positions - first_position;
  auto open_offset = torch::remainder(query_positions, compress_ratio_);
  auto incomplete = open_offset.ne(compress_ratio_ - 1);
  for (int64_t tap = 0; tap < tail_width; ++tap) {
    auto token = local_positions - open_offset + tap;
    auto keep =
        incomplete & token.ge(0) & token.le(local_positions) & token.lt(length);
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

  static const bool use_fused = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_FUSED");
    return env != nullptr && env[0] == '1';
  }();
  const auto dtype = query.scalar_type();
  if (use_fused && head_dim_ == 256 && num_kv_heads_ > 0 &&
      num_heads_ % num_kv_heads_ == 0 && num_heads_ / num_kv_heads_ <= 32 &&
      (dtype == torch::kBFloat16 || dtype == torch::kFloat16) &&
      key.scalar_type() == dtype && value.scalar_type() == dtype) {
    return xllm::kernel::musa::qwen4_qsa_sparse_attention(
               query, key, value, indices, valid, scale_)
        .reshape({length, q_size_});
  }

  const auto& pd_config = DisaggPDConfig::get_instance();
  const auto& parallel_config = ParallelConfig::get_instance();
  int64_t reference_tile_rows = kQueryChunk;
  if (first_position == 0 && pd_config.enable_disagg_pd() &&
      pd_config.instance_role() == "PREFILL" &&
      parallel_config.cp_size() == 1 && parallel_config.tp_size() == 1) {
    constexpr int64_t kLargeQueryTileRows = 256;
    constexpr int64_t kSmallQueryTileRows = 64;
    // A block gathers one FP32 K and V row per selected token. Leave as much
    // memory for activations as for the two gathers before widening a block.
    const int64_t scratch_per_query =
        4 * width * head_dim_ * static_cast<int64_t>(sizeof(float));
    const int64_t free_bytes = Device(query.device()).free_memory();
    if (free_bytes >= kLargeQueryTileRows * scratch_per_query) {
      reference_tile_rows = kLargeQueryTileRows;
    } else if (free_bytes >= kSmallQueryTileRows * scratch_per_query) {
      reference_tile_rows = kSmallQueryTileRows;
    }
  }
  if (reference_tile_rows > kQueryChunk) {
    // A larger FP32 block amortizes tensor dispatch while retaining the
    // reference attention arithmetic. Bound the gather scratch per block.
    const int64_t repeat = num_heads_ / num_kv_heads_;
    const auto query_fp32 = query.to(torch::kFloat32);
    const auto key_fp32 = key.transpose(0, 1).contiguous().to(torch::kFloat32);
    const auto value_fp32 =
        value.transpose(0, 1).contiguous().to(torch::kFloat32);
    for (int64_t start = 0; start < length; start += reference_tile_rows) {
      const int64_t rows = std::min(reference_tile_rows, length - start);
      const auto idx = indices.narrow(0, start, rows);
      const auto hidden =
          valid.narrow(0, start, rows).unsqueeze(1).logical_not();
      const auto query_tile = query_fp32.narrow(0, start, rows);
      const auto output_tile = output.narrow(0, start, rows);
      for (int64_t head = 0; head < num_kv_heads_; ++head) {
        const auto q = query_tile.narrow(1, head * repeat, repeat);
        auto gathered = key_fp32[head].index({idx});
        auto scores = torch::bmm(q, gathered.transpose(1, 2));
        scores.mul_(scale_);
        scores.masked_fill_(hidden, -std::numeric_limits<float>::infinity());
        // The index-selection fallback ensures every row has a valid key.
        const auto weights = torch::softmax(scores, /*dim=*/-1);
        const auto values = value_fp32[head].index({idx});
        const auto mixed = torch::bmm(weights, values);
        output_tile.narrow(1, head * repeat, repeat).copy_(mixed);
      }
    }
    return output.view({length, q_size_});
  }

  const int64_t repeat = num_heads_ / num_kv_heads_;
  // Convert K/V to fp32 once per request, one contiguous tensor per KV head, so
  // each per-chunk gather yields a contiguous [rows, width, head_dim] block
  // and the score matmul consumes the transposed view without a copy.
  // Expanding K/V to num_heads_ first copies `repeat` times more data.
  std::vector<torch::Tensor> key_heads;
  std::vector<torch::Tensor> value_heads;
  key_heads.reserve(static_cast<size_t>(num_kv_heads_));
  value_heads.reserve(static_cast<size_t>(num_kv_heads_));
  for (int64_t head = 0; head < num_kv_heads_; ++head) {
    key_heads.push_back(key.select(1, head).to(torch::kFloat32).contiguous());
    value_heads.push_back(
        value.select(1, head).to(torch::kFloat32).contiguous());
  }
  for (int64_t start = 0; start < length; start += kQueryChunk) {
    const int64_t end = std::min(length, start + kQueryChunk);
    auto idx = indices.slice(0, start, end);
    auto mask = valid.slice(0, start, end).unsqueeze(1);
    for (int64_t head = 0; head < num_kv_heads_; ++head) {
      auto query_chunk = query.slice(0, start, end)
                             .slice(1, head * repeat, (head + 1) * repeat)
                             .to(torch::kFloat32);
      auto key_chunk = key_heads[head].index({idx});
      auto value_chunk = value_heads[head].index({idx});
      auto scores =
          torch::matmul(query_chunk, key_chunk.transpose(-1, -2)) * scale_;
      scores = scores.masked_fill(mask.logical_not(),
                                  -std::numeric_limits<float>::infinity());
      auto weights = torch::softmax(scores, /*dim=*/-1);
      weights = torch::where(mask, weights, torch::zeros_like(weights));
      auto mixed = torch::matmul(weights, value_chunk);
      output.slice(0, start, end)
          .slice(1, head * repeat, (head + 1) * repeat)
          .copy_(mixed.to(query.scalar_type()));
    }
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

torch::Tensor Qwen4QSAImpl::attend_paged_graph(
    const torch::Tensor& query,
    const torch::Tensor& index_query,
    const torch::Tensor& index_cache,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& slots,
    const AttentionMetadata& metadata) {
  const int64_t rows = query.size(0);
  const auto& table = metadata.block_table;
  CHECK(table.defined() && table.dim() == 2);
  CHECK_GT(table.size(0), 0);
  CHECK_EQ(rows % table.size(0), 0);
  const int64_t width = rows / table.size(0);
  CHECK_EQ(metadata.kv_seq_lens.numel(), table.size(0));
  const int64_t page_size = index_cache.size(1);
  const int64_t capacity =
      std::min(table.size(1) * page_size,
               qwen4_paged_indexer_decode_graph_tokens(metadata.max_seq_len));
  const int64_t groups = capacity / compress_ratio_;
  const int64_t budget =
      std::min<int64_t>(token_budget_ / compress_ratio_, groups);
  static const bool use_fused_decode_idx = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_FUSED_DECODE_IDX");
    return env == nullptr || env[0] != '0';
  }();
  const auto index_cos_sin = index_rotary_emb_->get_cos_sin_cache();
  const bool can_use_fused_prep =
      use_fast_qsa_decode() && use_fused_decode_idx &&
      index_head_dim_ == 128 && rotary_dim_ == 64 && compress_ratio_ == 4 &&
      index_cache.scalar_type() == torch::kBFloat16 &&
      index_cache.is_contiguous() && index_cache.size(3) == 134 &&
      index_k_norm_->weight().scalar_type() == torch::kBFloat16 &&
      index_cos_sin.scalar_type() == torch::kBFloat16 &&
      index_cos_sin.is_contiguous() && index_cos_sin.size(1) == 64 &&
      (mrope_section_.empty() || mrope_section_.size() == 3);

  const bool use_packed_decode =
      use_fast_qsa_decode() && use_fused_decode_idx &&
      index_head_dim_ == 128 && compress_ratio_ == 4 && budget <= 512 &&
      query.scalar_type() == torch::kBFloat16 &&
      index_query.scalar_type() == torch::kBFloat16 && head_dim_ == 256 &&
      num_kv_heads_ > 0 && num_heads_ / num_kv_heads_ == 8;

  if (can_use_fused_prep && use_packed_decode) {
    auto [query_positions, valid_rows] =
        xllm::kernel::musa::qwen4_qsa_decode_prepare_and_compress_index(
            metadata.kv_seq_lens,
            slots,
            table,
            index_cache,
            index_k_norm_->weight(),
            index_cos_sin,
            width,
            page_size,
            compress_ratio_,
            mrope_section_,
            mrope_interleaved_,
            index_k_norm_->eps());
    auto scores = xllm::kernel::musa::qwen4_qsa_paged_index_score(
        index_query.contiguous(),
        index_cache,
        table.contiguous(),
        query_positions,
        width,
        groups,
        page_size,
        compress_ratio_,
        index_head_dim_,
        /*fill_oob=*/false);
    auto packed_ids = xllm::kernel::musa::qwen4_qsa_topk_expand_decode_packed(
        scores,
        query_positions,
        valid_rows,
        table.contiguous(),
        width,
        static_cast<int32_t>(budget),
        page_size,
        compress_ratio_);
    LOG_FIRST_N(INFO, 8) << "Qwen4 paged QSA graph (fast) q_rows=" << rows
                         << " parallel_q=" << width << " groups=" << groups
                         << " verify=" << metadata.is_spec_verify;
    return xllm::kernel::musa::qwen4_qsa_sparse_attention_packed(
               query,
               k_cache.view({-1, num_kv_heads_, head_dim_}),
               v_cache.view({-1, num_kv_heads_, head_dim_}),
               packed_ids,
               scale_)
        .view({rows, q_size_});
  }

  const auto int_options = slots.options().dtype(torch::kLong);
  const auto ends = metadata.kv_seq_lens.to(torch::kLong);
  const auto query_positions =
      (ends.unsqueeze(1) - width + torch::arange(width, int_options))
          .reshape({rows});
  const auto valid_rows = slots.ge(0) & query_positions.ge(0);
  const auto index = qsa_index_keys(index_cache, index_head_dim_);
  const auto offsets = torch::arange(compress_ratio_, int_options);
  const auto page_ids =
      torch::floor_divide(torch::arange(rows, int_options), width);
  // Read per-query logical positions from persistent metadata so the same
  // captured graph advances when a replay crosses a group or page boundary.
  const auto token_slots = [&](const torch::Tensor& logical_positions) {
    const auto page_columns = torch::floor_divide(logical_positions, page_size)
                                  .clamp(0, table.size(1) - 1);
    const auto physical_pages = table.index_select(0, page_ids)
                                    .gather(1, page_columns)
                                    .to(torch::kLong);
    return (physical_pages * page_size +
            torch::remainder(logical_positions, page_size))
        .clamp_min(0);
  };

  const auto tail_offsets = torch::remainder(query_positions, compress_ratio_);
  const auto group_starts = (query_positions - tail_offsets).clamp_min(0);
  const auto group_rows = group_starts.unsqueeze(1) + offsets;
  const auto group_slots = token_slots(group_rows);
  auto pooled = index.index_select(0, group_slots.reshape({-1}))
                    .view({rows, compress_ratio_, index_head_dim_})
                    .mean(1);
  pooled = std::get<0>(index_k_norm_->forward(pooled));
  const auto write_mask = valid_rows & tail_offsets.eq(compress_ratio_ - 1);
  const auto rope_positions = qsa_index_positions(index_cache,
                                                  index_head_dim_,
                                                  group_slots.select(1, 0),
                                                  !mrope_section_.empty(),
                                                  write_mask);
  auto dummy = torch::empty_like(pooled);
  apply_rope(index_rotary_emb_,
             rope_positions,
             pooled,
             dummy,
             index_head_dim_,
             rotary_dim_,
             mrope_section_,
             mrope_interleaved_);
  xllm::kernel::musa::scatter_qwen4_index_rows(
      pooled, slots.masked_fill(write_mask.logical_not(), -1), index_cache);

  torch::Tensor ids;
  torch::Tensor mask;
  if (use_fused_decode_idx && index_head_dim_ == 128 &&
      (index_query.scalar_type() == torch::kBFloat16 ||
       index_query.scalar_type() == torch::kFloat16)) {
    auto scores = xllm::kernel::musa::qwen4_qsa_paged_index_score(
        index_query.contiguous(),
        index_cache,
        table.contiguous(),
        query_positions.contiguous(),
        width,
        groups,
        page_size,
        compress_ratio_,
        index_head_dim_);
    const auto selected = std::get<1>(scores.topk(budget, /*dim=*/-1));
    std::tie(ids, mask) = xllm::kernel::musa::qwen4_qsa_expand_decode_indices(
        selected.contiguous(),
        query_positions.contiguous(),
        valid_rows.contiguous(),
        table.contiguous(),
        width,
        page_size,
        compress_ratio_);
  } else {
    const auto group_ends =
        (torch::arange(groups, int_options) + 1) * compress_ratio_ - 1;
    const auto logical_pages = torch::floor_divide(group_ends, page_size);
    const auto ended_slots =
        (table.index_select(1, logical_pages).to(torch::kLong) * page_size +
         torch::remainder(group_ends, page_size))
            .clamp_min(0);
    const auto compressed = index.index_select(0, ended_slots.reshape({-1}))
                                .view({table.size(0), groups, index_head_dim_})
                                .to(torch::kFloat32);
    auto scores =
        torch::bmm(
            index_query
                .view({table.size(0), width * index_heads_, index_head_dim_})
                .to(torch::kFloat32),
            compressed.transpose(1, 2))
            .view({rows, index_heads_, groups})
            .clamp_min(0)
            .sum(1);
    scores.masked_fill_(
        group_ends.unsqueeze(0).gt(query_positions.unsqueeze(1)),
        -std::numeric_limits<float>::infinity());
    const auto selected = std::get<1>(scores.topk(budget, /*dim=*/-1));
    const auto logical_ids =
        (selected.unsqueeze(-1) * compress_ratio_ + offsets)
            .view({rows, budget * compress_ratio_});
    const auto visible =
        ((selected + 1) * compress_ratio_ - 1).le(query_positions.unsqueeze(1));
    const auto tail = group_rows.slice(1, 0, compress_ratio_ - 1);
    const auto tail_valid = tail.le(query_positions.unsqueeze(1)) &
                            tail_offsets.ne(compress_ratio_ - 1).unsqueeze(1);
    mask = torch::cat(
               {visible.repeat_interleave(compress_ratio_, 1), tail_valid}, 1) &
           valid_rows.unsqueeze(1);
    ids = token_slots(torch::cat({logical_ids, tail}, 1));
  }
  LOG_FIRST_N(INFO, 8) << "Qwen4 paged QSA graph q_rows=" << rows
                       << " parallel_q=" << width << " groups=" << groups
                       << " verify=" << metadata.is_spec_verify;
  return xllm::kernel::musa::qwen4_qsa_sparse_attention(
             query,
             k_cache.view({-1, num_kv_heads_, head_dim_}),
             v_cache.view({-1, num_kv_heads_, head_dim_}),
             ids,
             mask,
             scale_)
      .view({rows, q_size_});
}

torch::Tensor Qwen4QSAImpl::attend_piecewise_continuation(
    const torch::Tensor& query,
    const torch::Tensor& index_query,
    const torch::Tensor& raw,
    const torch::Tensor& index_cache,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& slots,
    const AttentionMetadata& metadata) {
  CHECK_EQ(metadata.q_seq_lens_vec.size(), 1);
  CHECK_EQ(metadata.kv_seq_lens.numel(), 1);
  const int64_t length = query.size(0);
  const int64_t page_size = index_cache.size(1);
  const auto options = slots.options().dtype(torch::kLong);
  const auto history = metadata.kv_seq_lens.to(torch::kLong) - length;
  const auto table = metadata.block_table.select(0, 0);
  const int64_t capacity =
      std::min(table.numel() * page_size,
               qwen4_paged_indexer_graph_tokens(metadata.max_seq_len));
  const int64_t complete_groups = capacity / compress_ratio_;
  const int64_t updated_groups = length / compress_ratio_;
  const auto offsets = torch::arange(compress_ratio_, options);

  if (updated_groups > 0) {
    auto pooled = raw.narrow(0, 0, updated_groups * compress_ratio_)
                      .view({updated_groups, compress_ratio_, index_head_dim_})
                      .mean(1);
    pooled = std::get<0>(index_k_norm_->forward(pooled));
    const auto group_positions = qsa_index_positions(
        index_cache,
        index_head_dim_,
        slots.slice(0, 0, updated_groups * compress_ratio_, compress_ratio_),
        !mrope_section_.empty());
    auto dummy = torch::empty_like(pooled);
    apply_rope(index_rotary_emb_,
               group_positions,
               pooled,
               dummy,
               index_head_dim_,
               rotary_dim_,
               mrope_section_,
               mrope_interleaved_);
    const auto group_slots = slots
                                 .slice(0,
                                        compress_ratio_ - 1,
                                        updated_groups * compress_ratio_,
                                        compress_ratio_)
                                 .contiguous();
    xllm::kernel::musa::scatter_qwen4_index_rows(
        pooled, group_slots, index_cache);
  }
  const auto physical_slots = [&table,
                               page_size](const torch::Tensor& logical) {
    const auto pages = torch::floor_divide(logical, page_size);
    const auto page_ids = table.index_select(0, pages.flatten())
                              .view_as(logical)
                              .to(torch::kLong);
    return (page_ids * page_size + torch::remainder(logical, page_size))
        .clamp_min(0);
  };
  const auto group_ends =
      (torch::arange(complete_groups, options) + 1) * compress_ratio_ - 1;
  const auto compressed = qsa_index_keys(index_cache, index_head_dim_)
                              .index_select(0, physical_slots(group_ends))
                              .to(torch::kFloat32);
  const auto flat_k = k_cache.view({-1, num_kv_heads_, head_dim_});
  const auto flat_v = v_cache.view({-1, num_kv_heads_, head_dim_});
  const int64_t budget =
      std::min<int64_t>(token_budget_ / compress_ratio_, complete_groups);
  constexpr int64_t kQueryTileRows = 1024;
  auto output = torch::empty({length, q_size_}, query.options());
  for (int64_t begin = 0; begin < length; begin += kQueryTileRows) {
    const int64_t rows = std::min(kQueryTileRows, length - begin);
    const auto row_pos = history + torch::arange(begin, begin + rows, options);
    auto scores = reduce_prefill_scores(
        torch::matmul(index_query.narrow(0, begin, rows).to(torch::kFloat32),
                      compressed.transpose(0, 1)),
        group_ends,
        row_pos,
        compress_ratio_);
    if (use_fused_prefill_indices()) {
      const auto query_tile = query.narrow(0, begin, rows);
      const bool pack_for_mate = can_use_mate_prefill(
          query_tile, flat_k, flat_v, scale_, use_mate_prefill_);
      torch::Tensor ids;
      torch::Tensor mask;
      if (use_fast_qsa_decode() && pack_for_mate && budget <= 512 &&
          compress_ratio_ == 4 && scores.scalar_type() == torch::kFloat32) {
        ids = xllm::kernel::musa::qwen4_qsa_topk_expand_prefill_packed(
            scores.contiguous(),
            row_pos.contiguous(),
            table.contiguous(),
            static_cast<int32_t>(budget),
            page_size,
            compress_ratio_);
      } else {
        const auto selected = std::get<1>(scores.topk(budget, /*dim=*/-1));
        std::tie(ids, mask) =
            xllm::kernel::musa::qwen4_qsa_expand_prefill_indices(
                selected,
                row_pos,
                table,
                page_size,
                compress_ratio_,
                pack_for_mate);
      }
      const auto result = run_sparse_prefill_attention(
          query_tile, flat_k, flat_v, ids, mask, scale_, use_mate_prefill_);
      output.narrow(0, begin, rows).copy_(result.view({rows, q_size_}));
      continue;
    }
    const auto selected = std::get<1>(scores.topk(budget, /*dim=*/-1));
    const auto ids = (selected.unsqueeze(-1) * compress_ratio_ + offsets)
                         .view({rows, budget * compress_ratio_});
    const auto valid = ((selected + 1) * compress_ratio_ - 1)
                           .le(row_pos.unsqueeze(1))
                           .repeat_interleave(compress_ratio_, 1);
    const auto offset = torch::remainder(row_pos, compress_ratio_);
    const auto tail = (row_pos - offset).unsqueeze(1) +
                      offsets.slice(0, 0, compress_ratio_ - 1);
    const auto tail_valid = tail.le(row_pos.unsqueeze(1)) &
                            offset.ne(compress_ratio_ - 1).unsqueeze(1);
    const auto mask = torch::cat({valid, tail_valid}, 1);
    const auto logical =
        torch::cat({ids, tail}, 1).masked_fill(mask.logical_not(), 0);
    const auto result =
        run_sparse_prefill_attention(query.narrow(0, begin, rows),
                                     flat_k,
                                     flat_v,
                                     physical_slots(logical),
                                     mask,
                                     scale_,
                                     use_mate_prefill_);
    output.narrow(0, begin, rows).copy_(result.view({rows, q_size_}));
  }
  return output;
}

torch::Tensor Qwen4QSAImpl::attend_paged_eager(
    const torch::Tensor& query,
    const torch::Tensor& index_query,
    const torch::Tensor& raw_index_key,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& index_cache,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& slots,
    const AttentionMetadata& metadata) {
  auto output = torch::empty({query.size(0), q_size_}, query.options());
  const auto flat_index = qsa_index_keys(index_cache, index_head_dim_);
  const auto flat_k = k_cache.view({-1, num_kv_heads_, head_dim_});
  const auto flat_v = v_cache.view({-1, num_kv_heads_, head_dim_});
  const int64_t page_size = index_cache.size(1);
  const auto integer_options = slots.options().dtype(torch::kLong);
  const auto& q_lengths = metadata.q_seq_lens_vec;
  const auto& kv_lengths = metadata.kv_seq_lens_vec;
  CHECK_EQ(q_lengths.size(), kv_lengths.size());
  CHECK(!q_lengths.empty());
  int64_t begin = 0;
  for (size_t seq = 0; seq < q_lengths.size(); ++seq) {
    const int64_t length = q_lengths[seq];
    const int64_t kv_length = kv_lengths[seq];
    if (length == 0) {
      continue;
    }
    CHECK_GE(kv_length, length);
    CHECK_LE(begin + length, query.size(0));
    const int64_t history = kv_length - length;
    LOG_FIRST_N(INFO, 30) << "Qwen4 paged QSA eager q_rows=" << length
                          << " kv_length=" << kv_length
                          << " verify=" << metadata.is_spec_verify;
    const auto sequence_index = raw_index_key.narrow(0, begin, length);
    const auto sequence_slots = slots.narrow(0, begin, length);
    const auto group_offsets = torch::arange(compress_ratio_, integer_options);
    const int64_t complete_groups = kv_length / compress_ratio_;
    const int64_t old_groups = history / compress_ratio_;
    const int64_t updated_groups = complete_groups - old_groups;
    const auto physical_slots = [&]() {
      if (history == 0) {
        return sequence_slots.to(torch::kLong);
      }
      CHECK(metadata.block_table.defined());
      CHECK_LT(seq, static_cast<size_t>(metadata.block_table.size(0)));
      const auto table = metadata.block_table.select(0, seq);
      CHECK_GE(table.numel() * page_size, kv_length);
      const auto positions = torch::arange(kv_length, integer_options);
      return table.index_select(0, torch::floor_divide(positions, page_size))
                     .to(torch::kLong) *
                 page_size +
             torch::remainder(positions, page_size);
    }();

    torch::Tensor current_compressed;
    if (updated_groups > 0) {
      const int64_t first_token = old_groups * compress_ratio_;
      const int64_t updated_tokens = updated_groups * compress_ratio_;
      // Store the compressed key in the last logical token's index slot.
      // Earlier rows of a group stay raw for an incomplete chunk or verify.
      auto raw =
          first_token < history
              ? flat_index.index_select(
                    0, physical_slots.narrow(0, first_token, updated_tokens))
              : sequence_index.narrow(0, first_token - history, updated_tokens);
      auto compressed =
          raw.view({updated_groups, compress_ratio_, index_head_dim_}).mean(1);
      compressed = std::get<0>(index_k_norm_->forward(compressed));
      const auto group_positions = qsa_index_positions(
          index_cache,
          index_head_dim_,
          physical_slots.slice(
              0, first_token, first_token + updated_tokens, compress_ratio_),
          !mrope_section_.empty());
      auto dummy = torch::empty_like(compressed);
      apply_rope(index_rotary_emb_,
                 group_positions,
                 compressed,
                 dummy,
                 index_head_dim_,
                 rotary_dim_,
                 mrope_section_,
                 mrope_interleaved_);
      auto group_slots = physical_slots
                             .slice(0,
                                    first_token + compress_ratio_ - 1,
                                    first_token + updated_tokens,
                                    compress_ratio_)
                             .to(torch::kInt32);
      xllm::kernel::musa::scatter_qwen4_index_rows(
          compressed, group_slots.contiguous(), index_cache);
      if (history == 0) {
        current_compressed = compressed;
      }
    }
    const auto all_groups = torch::arange(complete_groups, integer_options);
    const auto group_ends = (all_groups + 1) * compress_ratio_ - 1;
    static const bool bf16_indexer = [] {
      const char* env = std::getenv("XLLM_QWEN4_QSA_BF16_INDEXER");
      return env != nullptr && env[0] == '1';
    }();
    const auto compressed_raw =
        current_compressed.defined()
            ? current_compressed
            : flat_index.index_select(
                  0, physical_slots.index_select(0, group_ends));
    const auto compressed =
        bf16_indexer ? compressed_raw : compressed_raw.to(torch::kFloat32);
    const auto sequence_query = query.narrow(0, begin, length);
    const auto sequence_index_query = index_query.narrow(0, begin, length);
    const bool is_prefill =
        !metadata.is_spec_verify &&
        (metadata.is_prefill || metadata.is_chunked_prefill);
    auto sequence_key = history == 0 ? key.narrow(0, begin, length) : flat_k;
    auto sequence_value =
        history == 0 ? value.narrow(0, begin, length) : flat_v;
    if (history == 0 && is_prefill && use_mate_prefill_) {
      // The fused projection leaves V strided across rows. Pack once per
      // sequence for the physical MATE kernel instead of once per query tile.
      sequence_key = sequence_key.contiguous();
      sequence_value = sequence_value.contiguous();
      LOG_FIRST_N(INFO, 1)
          << "Qwen4 MATE QSA prepared contiguous first-chunk K/V";
    }
    const int64_t top_groups =
        std::min<int64_t>(token_budget_ / compress_ratio_, complete_groups);
    constexpr int64_t kQueryTileRows = 1024;
    for (int64_t offset = 0; offset < length; offset += kQueryTileRows) {
      const int64_t rows = std::min(kQueryTileRows, length - offset);
      const auto query_pos = torch::arange(
          history + offset, history + offset + rows, integer_options);
      const auto tile_index = sequence_index_query.narrow(0, offset, rows);
      auto raw_scores =
          bf16_indexer
              ? torch::matmul(tile_index, compressed.transpose(0, 1))
                    .to(torch::kFloat32)
              : torch::matmul(tile_index.to(torch::kFloat32),
                              compressed.transpose(0, 1));
      auto scores = reduce_prefill_scores(
          raw_scores, group_ends, query_pos, compress_ratio_);
      torch::Tensor cache_ids;
      torch::Tensor mask;
      if (use_fused_prefill_indices() && !metadata.is_spec_verify &&
          (metadata.is_prefill || metadata.is_chunked_prefill)) {
        const auto table = history == 0 ? torch::Tensor()
                                        : metadata.block_table.select(0, seq);
        const bool pack_for_mate =
            can_use_mate_prefill(sequence_query.narrow(0, offset, rows),
                                 sequence_key,
                                 sequence_value,
                                 scale_,
                                 use_mate_prefill_);
        if (use_fast_qsa_decode() && pack_for_mate && top_groups <= 512 &&
            compress_ratio_ == 4 && scores.scalar_type() == torch::kFloat32) {
          cache_ids = xllm::kernel::musa::qwen4_qsa_topk_expand_prefill_packed(
              scores.contiguous(),
              query_pos.contiguous(),
              table.defined() ? table.contiguous() : table,
              static_cast<int32_t>(top_groups),
              page_size,
              compress_ratio_);
        } else {
          const auto selected =
              std::get<1>(scores.topk(top_groups, /*dim=*/-1));
          std::tie(cache_ids, mask) =
              xllm::kernel::musa::qwen4_qsa_expand_prefill_indices(
                  selected,
                  query_pos,
                  table,
                  page_size,
                  compress_ratio_,
                  pack_for_mate);
        }
      } else {
        const auto selected = std::get<1>(scores.topk(top_groups, /*dim=*/-1));
        auto logical_ids =
            (selected.unsqueeze(-1) * compress_ratio_ + group_offsets)
                .view({rows, top_groups * compress_ratio_});
        mask = logical_ids.le(query_pos.unsqueeze(1));
        // A full group must be visible in its entirety.
        const auto visible =
            ((selected + 1) * compress_ratio_ - 1).le(query_pos.unsqueeze(1));
        mask = mask & visible.repeat_interleave(compress_ratio_, 1);

        const auto tail_offset = torch::remainder(query_pos, compress_ratio_);
        const auto tail = (query_pos - tail_offset).unsqueeze(1) +
                          group_offsets.slice(0, 0, compress_ratio_ - 1);
        const auto tail_valid =
            tail.le(query_pos.unsqueeze(1)) &
            tail_offset.ne(compress_ratio_ - 1).unsqueeze(1);
        logical_ids = torch::cat({logical_ids, tail}, 1);
        mask = torch::cat({mask, tail_valid}, 1);
        // A masked tail can extend beyond the last real token.
        logical_ids.masked_fill_(mask.logical_not(), 0);
        cache_ids =
            history == 0
                ? logical_ids
                : physical_slots.index_select(0, logical_ids.reshape({-1}))
                      .view_as(logical_ids);
      }
      const auto tile = sequence_query.narrow(0, offset, rows);
      const auto result =
          is_prefill
              ? run_sparse_prefill_attention(tile,
                                             sequence_key,
                                             sequence_value,
                                             cache_ids,
                                             mask,
                                             scale_,
                                             use_mate_prefill_)
              : xllm::kernel::musa::qwen4_qsa_sparse_attention(tile,
                                                               sequence_key,
                                                               sequence_value,
                                                               cache_ids,
                                                               mask,
                                                               scale_);
      output.narrow(0, begin + offset, rows)
          .copy_(result.view({rows, q_size_}));
    }
    begin += length;
  }
  CHECK_EQ(begin, query.size(0));
  return output;
}

torch::Tensor Qwen4QSAImpl::forward(const torch::Tensor& hidden,
                                    const torch::Tensor& positions,
                                    const std::vector<int32_t>& cu_seqlens,
                                    KVCache& kv_cache,
                                    const AttentionMetadata& attn_metadata) {
  const int64_t tokens = hidden.size(0);
  auto qkv = qkv_proj_->forward(hidden);
  auto gate = qkv.slice(-1, q_size_, q_size_ * 2);
  static const bool use_fused_qknorm_rope = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_FUSED_QKNORM_ROPE");
    return env != nullptr && env[0] == '1';
  }();
  torch::Tensor query;
  torch::Tensor key;
  torch::Tensor value;
  const auto cos_sin_cache = rotary_emb_->get_cos_sin_cache();
  if (use_fused_qknorm_rope && head_dim_ == 256 && rotary_dim_ == 64 &&
      qkv.scalar_type() == torch::kBFloat16 && qkv.stride(-1) == 1 &&
      q_norm_->weight().scalar_type() == torch::kBFloat16 &&
      k_norm_->weight().scalar_type() == torch::kBFloat16 &&
      cos_sin_cache.scalar_type() == torch::kBFloat16 &&
      cos_sin_cache.is_contiguous() &&
      (positions.scalar_type() == torch::kInt32 ||
       positions.scalar_type() == torch::kInt64) &&
      (mrope_section_.empty() ||
       (positions.dim() == 2 && positions.size(0) == 3 &&
        mrope_section_.size() == 3))) {
    query = torch::empty({tokens, num_heads_, head_dim_}, qkv.options());
    key = torch::empty({tokens, num_kv_heads_, head_dim_}, qkv.options());
    value = torch::empty({tokens, num_kv_heads_, head_dim_}, qkv.options());
    xllm::kernel::musa::qwen4_qsa_fused_qknorm_mrope_vcopy(
        qkv,
        q_norm_->weight(),
        k_norm_->weight(),
        positions,
        cos_sin_cache,
        query,
        key,
        value,
        num_heads_,
        num_kv_heads_,
        mrope_section_,
        mrope_interleaved_,
        q_norm_->eps());
  } else {
    query = qkv.slice(-1, 0, q_size_).view({tokens, num_heads_, head_dim_});
    key = qkv.slice(-1, q_size_ * 2, q_size_ * 2 + kv_size_)
              .view({tokens, num_kv_heads_, head_dim_});
    value = qkv.slice(-1, q_size_ * 2 + kv_size_)
                .view({tokens, num_kv_heads_, head_dim_});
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
  }

  const auto index_cache = kv_cache.get_index_cache();
  const bool paged_qsa = index_cache.defined() && !attn_metadata.is_dummy;
  const bool decode =
      !attn_metadata.is_prefill && !attn_metadata.is_chunked_prefill;
  // When max_seq_len <= token_budget_ (2048), QSA sparse selection covers every
  // prior token, so prefill is exact dense causal attention. Use FlashAttention
  // directly instead of the O(T^2) chunked FP32 PyTorch fallback.
  const bool dense_prefill_within_budget =
      attn_metadata.is_prefill && !attn_metadata.is_chunked_prefill &&
      attn_metadata.max_seq_len > 0 &&
      attn_metadata.max_seq_len <= token_budget_;
  // Continuation chunks (is_chunked_prefill) previously fell into
  // attend_cached, which computes dense causal attention over paged KV history
  // in FP32 PyTorch. Route them directly through FlashInferAttentionImpl (paged
  // FlashAttention) for exact dense causal attention at full GPU speed and
  // multi-sequence support. First-chunk prefill keeps the sparse indexer path
  // unless it is opted in: dense attention over a chunk longer than
  // indexer_budget is not equivalent to QSA's budgeted group selection.
  static const bool fast_dense_prefill = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_DENSE_PREFILL");
    return env != nullptr && env[0] == '1';
  }();
  const bool fast_chunked_prefill =
      attn_metadata.is_chunked_prefill ||
      (fast_dense_prefill && attn_metadata.is_prefill);
  static const bool paged_dense_fast = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_PAGED_DENSE_FAST");
    return env == nullptr || env[0] != '0';
  }();
  const bool is_capturing_graph =
      xllm::runtime::musa::GlobalCaptureInstance::get_instance()
          .is_capturing();
  // Decode/spec-verify CUDA graphs bucket kv_max_seq_len in 8192-token steps,
  // so a graph captured at <= 2048 tokens would replay dense attention for
  // 2049..8192 tokens. Keep captured decode/verify on attend_paged_graph.
  const bool paged_graph_decode_or_verify =
      (decode || attn_metadata.is_spec_verify) &&
      (attn_metadata.enable_cuda_graph || is_capturing_graph);
  const bool dense_capture_single_prefill =
      !is_capturing_graph ||
      (dense_prefill_within_budget &&
       attn_metadata.q_seq_lens_vec.size() == 1 &&
       attn_metadata.kv_seq_lens_vec.size() == 1 &&
       attn_metadata.kv_seq_lens_vec.front() ==
           attn_metadata.q_seq_lens_vec.front());
  const bool has_valid_seq_lens =
      !attn_metadata.q_seq_lens_vec.empty() &&
      attn_metadata.q_seq_lens_vec.size() ==
          attn_metadata.kv_seq_lens_vec.size();
  const bool dense_within_budget_paged =
      paged_qsa && paged_dense_fast && !paged_graph_decode_or_verify &&
      dense_capture_single_prefill && has_valid_seq_lens &&
      (attn_metadata.is_spec_verify || decode || dense_prefill_within_budget) &&
      attn_metadata.max_seq_len > 0 &&
      attn_metadata.max_seq_len <= token_budget_;
  if (dense_within_budget_paged) {
    // Keep index_cache updated with BOTH raw index keys AND compressed
    // group-end keys so continuation chunks (>2048) and decode read exact
    // pooled/normed/RoPE'd index keys for groups 0..511 while this step uses
    // fast exact dense FlashAttention.
    static const bool skip_index_write = [] {
      const char* env = std::getenv("XLLM_QWEN4_QSA_SKIP_INDEXER_WRITE");
      return env != nullptr && env[0] == '1';
    }();
    if (!skip_index_write) {
      const auto slots = slots_for_qsa_keys(attn_metadata, tokens);
      if (slots.defined()) {
        const auto int_slots = slots.to(torch::kInt32).contiguous();
        const int64_t index_q_size = index_heads_ * index_head_dim_;
        const auto w_full = index_qk_proj_->weight();
        torch::Tensor raw;
        if (w_full.defined() && w_full.dim() == 2 &&
            w_full.size(0) == index_q_size + index_head_dim_ &&
            w_full.scalar_type() == hidden.scalar_type()) {
          auto w_k = w_full.narrow(0, index_q_size, index_head_dim_);
          raw = torch::nn::functional::linear(hidden, w_k);
        } else {
          auto index_qk = index_qk_proj_->forward(hidden);
          raw = index_qk.slice(-1, index_q_size).view({tokens, index_head_dim_});
        }
        xllm::kernel::musa::scatter_qwen4_index_rows(
            raw,
            int_slots,
            index_cache,
            positions.to(torch::kInt32).contiguous());
        if (is_capturing_graph) {
          // Single-sequence history==0 piecewise prefill capture (padded rows
          // carry slot == -1 and are skipped by scatter_qwen4_index_rows).
          const int64_t updated_groups = tokens / compress_ratio_;
          if (updated_groups > 0) {
            auto pooled =
                raw.narrow(0, 0, updated_groups * compress_ratio_)
                    .view({updated_groups, compress_ratio_, index_head_dim_})
                    .mean(1);
            pooled = std::get<0>(index_k_norm_->forward(pooled));
            auto group_slots =
                int_slots
                    .slice(0,
                           compress_ratio_ - 1,
                           updated_groups * compress_ratio_,
                           compress_ratio_)
                    .contiguous();
            auto first_slots =
                int_slots
                    .slice(0,
                           0,
                           updated_groups * compress_ratio_,
                           compress_ratio_)
                    .to(torch::kLong)
                    .clamp_min(0);
            const auto group_positions = qsa_index_positions(
                index_cache,
                index_head_dim_,
                first_slots,
                !mrope_section_.empty(),
                group_slots.ge(0));
            auto dummy = torch::empty_like(pooled);
            apply_rope(index_rotary_emb_,
                       group_positions,
                       pooled,
                       dummy,
                       index_head_dim_,
                       rotary_dim_,
                       mrope_section_,
                       mrope_interleaved_);
            xllm::kernel::musa::scatter_qwen4_index_rows(
                pooled, group_slots, index_cache);
          }
        } else {
          // Eager prefill/decode/verify: compress every newly completed group
          // across all sequences in the batch (matching attend_paged_eager).
          const auto flat_index = qsa_index_keys(index_cache, index_head_dim_);
          const int64_t page_size = index_cache.size(1);
          const auto integer_options = int_slots.options().dtype(torch::kLong);
          const auto& q_lengths = attn_metadata.q_seq_lens_vec;
          const auto& kv_lengths = attn_metadata.kv_seq_lens_vec;
          int64_t begin = 0;
          for (size_t seq = 0; seq < q_lengths.size(); ++seq) {
            const int64_t length = q_lengths[seq];
            const int64_t kv_length = kv_lengths[seq];
            if (length == 0) {
              continue;
            }
            CHECK_GE(kv_length, length);
            CHECK_LE(begin + length, tokens);
            const int64_t history = kv_length - length;
            const int64_t complete_groups = kv_length / compress_ratio_;
            const int64_t old_groups = history / compress_ratio_;
            const int64_t updated_groups = complete_groups - old_groups;
            if (updated_groups > 0) {
              const auto sequence_slots = int_slots.narrow(0, begin, length);
              const auto physical_slots = [&]() {
                if (history == 0) {
                  return sequence_slots.to(torch::kLong);
                }
                CHECK(attn_metadata.block_table.defined());
                CHECK_LT(seq,
                         static_cast<size_t>(attn_metadata.block_table.size(0)));
                const auto table = attn_metadata.block_table.select(0, seq);
                CHECK_GE(table.numel() * page_size, kv_length);
                const auto pos_range = torch::arange(kv_length, integer_options);
                return table
                           .index_select(0,
                                         torch::floor_divide(pos_range, page_size))
                           .to(torch::kLong) *
                       page_size +
                       torch::remainder(pos_range, page_size);
              }();
              const int64_t first_token = old_groups * compress_ratio_;
              const int64_t updated_tokens = updated_groups * compress_ratio_;
              auto group_raw =
                  first_token < history
                      ? flat_index.index_select(
                            0,
                            physical_slots.narrow(0, first_token, updated_tokens))
                      : raw.narrow(0, begin + first_token - history, updated_tokens);
              auto compressed =
                  group_raw
                      .view({updated_groups, compress_ratio_, index_head_dim_})
                      .mean(1);
              compressed = std::get<0>(index_k_norm_->forward(compressed));
              const auto group_positions = qsa_index_positions(
                  index_cache,
                  index_head_dim_,
                  physical_slots.slice(0,
                                       first_token,
                                       first_token + updated_tokens,
                                       compress_ratio_),
                  !mrope_section_.empty());
              auto dummy = torch::empty_like(compressed);
              apply_rope(index_rotary_emb_,
                         group_positions,
                         compressed,
                         dummy,
                         index_head_dim_,
                         rotary_dim_,
                         mrope_section_,
                         mrope_interleaved_);
              auto group_slots =
                  physical_slots
                      .slice(0,
                             first_token + compress_ratio_ - 1,
                             first_token + updated_tokens,
                             compress_ratio_)
                      .to(torch::kInt32)
                      .contiguous();
              xllm::kernel::musa::scatter_qwen4_index_rows(
                  compressed, group_slots, index_cache);
            }
            begin += length;
          }
        }
      }
    }
  }
  if ((!paged_qsa && (attn_metadata.is_spec_verify || decode ||
                      dense_prefill_within_budget || fast_chunked_prefill)) ||
      dense_within_budget_paged) {
    query = query.contiguous();
    key = key.contiguous();
    value = value.contiguous();
    // Under CP2 (PCP), qwen4_decoder_layer gathers full sequence tokens before
    // calling QSA, so swap in global_slot_mapping when slot_mapping is sharded.
    const AttentionMetadata* fa_meta = &attn_metadata;
    AttentionMetadata pcp_meta;
    if (attn_metadata.pcp_context != nullptr &&
        attn_metadata.pcp_context->global_slot_mapping.defined() &&
        attn_metadata.pcp_context->global_slot_mapping.numel() == key.size(0)) {
      pcp_meta = attn_metadata;
      pcp_meta.slot_mapping = attn_metadata.pcp_context->global_slot_mapping;
      pcp_meta.pcp_context = nullptr;
      fa_meta = &pcp_meta;
    }
    // Match the eager continuation's dense causal attention over live K/V.
    auto [attended, lse] =
        graph_decode_attention_->forward(*fa_meta, query, key, value, kv_cache);
    xllm::kernel::musa::mul_sigmoid_gate_inplace(attended, gate);
    return o_proj_->forward(attended);
  }

  auto index_qk = index_qk_proj_->forward(hidden);
  const int64_t index_q_size = index_heads_ * index_head_dim_;
  auto raw_index_key = index_qk.slice(-1, index_q_size)
                           .view({tokens, index_kv_heads_, index_head_dim_});
  const bool capturing =
      paged_qsa && xllm::runtime::musa::GlobalCaptureInstance::get_instance()
                       .is_capturing();
  const bool has_history =
      paged_qsa &&
      (attn_metadata.q_seq_lens_vec != attn_metadata.kv_seq_lens_vec);
  static const bool dynamic_piecewise_continuation = [] {
    const char* env = std::getenv("XLLM_QWEN4_UNPAGED_PREFILL_GRAPH");
    return env != nullptr && env[0] == '1';
  }();
  const bool fixed_groups =
      paged_qsa && !dynamic_piecewise_continuation && capturing && has_history &&
      attn_metadata.kv_seq_lens_vec.size() == 1 &&
      (attn_metadata.kv_seq_lens_vec.front() - tokens) % compress_ratio_ == 0;
  const bool will_scatter_directly =
      paged_qsa && (fixed_groups || !(capturing && has_history));
  torch::Tensor paged_slots;
  if (paged_qsa) {
    paged_slots = slots_for_qsa_keys(attn_metadata, tokens);
    CHECK(paged_slots.defined());
  }

  torch::Tensor index_query;
  bool raw_scattered = false;
  const auto index_cos_sin = index_rotary_emb_->get_cos_sin_cache();
  const bool can_use_fused_index_qk =
      use_fast_qsa_decode() && index_heads_ == 4 && index_kv_heads_ == 1 &&
      index_head_dim_ == 128 && rotary_dim_ == 64 &&
      index_qk.scalar_type() == torch::kBFloat16 && index_qk.stride(-1) == 1 &&
      index_q_norm_->weight().scalar_type() == torch::kBFloat16 &&
      index_cos_sin.scalar_type() == torch::kBFloat16 &&
      index_cos_sin.is_contiguous() && index_cos_sin.size(1) == 64 &&
      (positions.scalar_type() == torch::kInt32 ||
       positions.scalar_type() == torch::kInt64) &&
      (mrope_section_.empty() ||
       (positions.dim() == 2 && positions.size(0) == 3 &&
        mrope_section_.size() == 3));
  if (can_use_fused_index_qk) {
    const bool fuse_scatter =
        will_scatter_directly &&
        index_cache.scalar_type() == torch::kBFloat16 &&
        index_cache.is_contiguous() && index_cache.size(3) == 134 &&
        (paged_slots.scalar_type() == torch::kInt32 ||
         paged_slots.scalar_type() == torch::kInt64);
    index_query = torch::empty({tokens, index_heads_, index_head_dim_},
                               index_qk.options());
    xllm::kernel::musa::qwen4_qsa_fused_index_qnorm_mrope_kscatter(
        index_qk,
        index_q_norm_->weight(),
        positions,
        index_cos_sin,
        fuse_scatter ? paged_slots : torch::Tensor(),
        index_query,
        fuse_scatter ? index_cache : torch::Tensor(),
        mrope_section_,
        mrope_interleaved_,
        index_q_norm_->eps());
    raw_scattered = fuse_scatter;
  } else {
    index_query = index_qk.slice(-1, 0, index_q_size)
                      .view({tokens, index_heads_, index_head_dim_});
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
    index_query =
        flat_index_query.view({tokens, index_heads_, index_head_dim_});
  }

  if (paged_qsa) {
    const auto int_slots = paged_slots.scalar_type() == torch::kInt32
                               ? paged_slots.contiguous()
                               : paged_slots.to(torch::kInt32).contiguous();
    const auto raw = raw_index_key.view({tokens, index_head_dim_});
    torch::Tensor attended;
    if (fixed_groups) {
      store_qsa_kv(key, value, int_slots, kv_cache);
      if (!raw_scattered) {
        xllm::kernel::musa::scatter_qwen4_index_rows(
            raw,
            int_slots,
            index_cache,
            positions.to(torch::kInt32).contiguous());
      }
      attended = attend_piecewise_continuation(query,
                                               index_query,
                                               raw,
                                               index_cache,
                                               kv_cache.get_k_cache(),
                                               kv_cache.get_v_cache(),
                                               int_slots,
                                               attn_metadata);
    } else if (capturing && has_history) {
      using xllm::kernel::musa::piecewise_runner_tensor;
      attended = torch::empty({tokens, q_size_}, hidden.options());
      auto out = piecewise_runner_tensor(attended);
      auto q = piecewise_runner_tensor(query);
      auto q_index = piecewise_runner_tensor(index_query);
      auto k_index = piecewise_runner_tensor(raw);
      auto rope_positions =
          piecewise_runner_tensor(positions.to(torch::kInt32).contiguous());
      auto k = piecewise_runner_tensor(key);
      auto v = piecewise_runner_tensor(value);
      const auto k_cache = kv_cache.get_k_cache();
      const auto v_cache = kv_cache.get_v_cache();
      xllm::kernel::musa::prefill_with_optional_piecewise_capture(
          [this,
           q,
           q_index,
           k_index,
           rope_positions,
           k,
           v,
           index_cache,
           k_cache,
           v_cache,
           out,
           &kv_cache](const xllm::kernel::musa::AttentionReplayParams& replay) {
            CHECK(replay.attn_metadata != nullptr);
            const int64_t live_rows = replay.actual_num_tokens;
            CHECK_GT(live_rows, 0);
            CHECK_GE(q.size(0), live_rows);
            auto live_q = q.narrow(0, 0, live_rows);
            auto live_q_index = q_index.narrow(0, 0, live_rows);
            auto live_k_index = k_index.narrow(0, 0, live_rows);
            auto live_k = k.narrow(0, 0, live_rows);
            auto live_v = v.narrow(0, 0, live_rows);
            auto live_out = out.narrow(0, 0, live_rows);
            auto live_rope = rope_positions;
            if (live_rope.defined()) {
              if (live_rope.dim() == 1 && live_rope.size(0) > live_rows) {
                live_rope = live_rope.narrow(0, 0, live_rows);
              } else if (live_rope.dim() >= 2 &&
                         live_rope.size(-1) > live_rows) {
                live_rope = live_rope.narrow(-1, 0, live_rows);
              }
            }
            const auto live =
                slots_for_qsa_keys(*replay.attn_metadata, live_rows)
                    .to(torch::kInt32)
                    .contiguous();
            store_qsa_kv(live_k, live_v, live, kv_cache);
            xllm::kernel::musa::scatter_qwen4_index_rows(
                live_k_index, live, index_cache, live_rope);
            live_out.copy_(attend_paged_eager(live_q,
                                              live_q_index,
                                              live_k_index,
                                              live_k,
                                              live_v,
                                              index_cache,
                                              k_cache,
                                              v_cache,
                                              live,
                                              *replay.attn_metadata));
            return std::make_tuple(out, std::nullopt);
          },
          attended);
    } else {
      store_qsa_kv(key, value, int_slots, kv_cache);
      if (!raw_scattered) {
        xllm::kernel::musa::scatter_qwen4_index_rows(
            raw,
            int_slots,
            index_cache,
            positions.to(torch::kInt32).contiguous());
      }
      attended = attn_metadata.enable_cuda_graph &&
                         !xllm::kernel::musa::has_padded_piecewise_rows()
                     ? attend_paged_graph(query,
                                          index_query,
                                          index_cache,
                                          kv_cache.get_k_cache(),
                                          kv_cache.get_v_cache(),
                                          int_slots,
                                          attn_metadata)
                     : attend_paged_eager(query,
                                          index_query,
                                          raw,
                                          key,
                                          value,
                                          index_cache,
                                          kv_cache.get_k_cache(),
                                          kv_cache.get_v_cache(),
                                          int_slots,
                                          attn_metadata);
    }
    xllm::kernel::musa::mul_sigmoid_gate_inplace(attended, gate);
    return o_proj_->forward(attended);
  }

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
