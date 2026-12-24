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
#include "core/layers/mlu/qwen4_exp/qwen4_exp_indexer.h"

#include <algorithm>
#include <cmath>

#include "core/kernels/mlu/bangc/include/qwen_qsa_pool_score.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_projection.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_score.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_topk.h"
#include "core/kernels/ops_api.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"
namespace xllm::layer::qwen4_exp {
bool supports_qsa_pooled_cache(const torch::Tensor& cache,
                               const ModelArgs& args) {
  return args.index_kpool() > 1 && cache.size(2) % args.index_kpool() == 0 &&
         cache.size(-1) == 2 * args.qsa_head_dim();
}
void update_qsa_pooled_cache(torch::Tensor cache,
                             const torch::Tensor& slots,
                             const GroupedNorm& norm,
                             const ModelArgs& args) {
  const int64_t ratio = args.index_kpool();
  const int64_t dim = args.qsa_head_dim();
  const int64_t rotary_dim = (cache.size(-1) - dim) / 2;
  // Pools never cross pages in this layout. Gather one contiguous pool row
  // directly, avoiding token-wise page/offset tensors on every decode step.
  auto groups = torch::floor_divide(slots.to(torch::kLong).clamp_min(0), ratio);
  auto packed =
      cache.reshape({-1, ratio, cache.size(-1)}).index_select(0, groups);
  auto pooled = norm.forward(packed.slice(-1, 0, dim)
                                 .to(torch::kFloat32)
                                 .mean(1)
                                 .to(cache.scalar_type()));
  auto first = packed.select(1, 0);
  pooled = apply_rope(pooled.unsqueeze(1),
                      first.slice(-1, dim, dim + rotary_dim),
                      first.slice(-1, dim + rotary_dim))
               .squeeze(1);
  // Only closing tokens commit summaries. Rewriting a rejected MTP suffix
  // recomputes its closing pool; incomplete pools are never selected.
  kernel::ReshapePagedCacheParams write;
  write.key =
      torch::cat({packed.select(1, ratio - 1).slice(-1, 0, dim), pooled}, -1)
          .unsqueeze(1)
          .contiguous();
  write.k_cache = cache;
  write.slot_mapping =
      torch::where(slots.remainder(ratio) == ratio - 1, slots, -1);
  write.direction = false;
  kernel::reshape_paged_cache(write);
}

namespace {
torch::Tensor select_qsa_scores(const torch::Tensor& scores,
                                const torch::Tensor& visible,
                                int64_t count,
                                int64_t pool_size) {
  // BF16 scores use the new stable selector. The existing FP32 selector
  // already avoids Torch TopK and is faster than this adapter in most cases.
  if (scores.scalar_type() == torch::kBFloat16 &&
      kernel::mlu::bangc::supports_qwen_qsa_topk(
          scores, visible, count, pool_size)) {
    return kernel::mlu::bangc::qwen_qsa_topk(scores, visible);
  }
  return kernel::mlu::select_kpool(scores, count).to(torch::kInt32);
}

torch::Tensor select_sparse_qsa_pools(const torch::Tensor& index_query,
                                      const torch::Tensor& index_cache,
                                      const torch::Tensor& table,
                                      const torch::Tensor& visible,
                                      const torch::Tensor& norm_weight,
                                      const ModelArgs& args,
                                      int64_t groups,
                                      bool pooled_cache,
                                      const torch::Tensor& query_offsets,
                                      const torch::Tensor& commit_bounds) {
  const int64_t ratio = args.index_kpool();
  if (query_offsets.defined()) {
    CHECK(pooled_cache);
    CHECK(commit_bounds.defined());
    // MTP verify expands an original request into several attention rows.
    // They share a page table and must share summary preparation as well.
    const int64_t requests = query_offsets.numel() - 1;
    CHECK_GT(requests, 0);
    CHECK_EQ(table.size(0) % requests, 0);
    auto score_table =
        table.slice(0, 0, table.size(0), table.size(0) / requests);
    auto scores = kernel::mlu::bangc::qwen_qsa_pool_score(
        index_query,
        index_cache,
        score_table,
        query_offsets,
        visible,
        norm_weight,
        commit_bounds,
        index_query.size(0) / requests,
        groups,
        ratio,
        (index_cache.size(-1) - index_query.size(-1)) / 2,
        args.rms_norm_eps(),
        /*historical_summaries=*/true);
    return select_qsa_scores(scores, visible, args.index_topk() / ratio, ratio);
  }
  const auto positive_strides = [](const torch::Tensor& tensor) {
    return std::all_of(tensor.strides().begin(),
                       tensor.strides().end(),
                       [](int64_t stride) { return stride > 0; });
  };
  if (pooled_cache && index_query.scalar_type() == torch::kBFloat16 &&
      index_cache.scalar_type() == torch::kBFloat16 &&
      positive_strides(index_query) && positive_strides(index_cache) &&
      positive_strides(table) && positive_strides(visible)) {
    auto scores = kernel::mlu::bangc::score_qwen_qsa(index_query,
                                                     index_cache,
                                                     table,
                                                     visible,
                                                     groups,
                                                     ratio,
                                                     torch::kBFloat16);
    return select_qsa_scores(scores, visible, args.index_topk() / ratio, ratio);
  }
  const auto complete = torch::floor_divide(visible, ratio).unsqueeze(1);
  const int64_t dim = index_query.size(-1);
  const int64_t rotary_dim = (index_cache.size(-1) - dim) / 2;
  const int64_t block_size = index_cache.size(2);
  const int64_t batch = table.size(0);
  const int64_t count = index_query.size(0);
  const auto longs = table.options().dtype(torch::kLong);
  torch::Tensor pooled;
  if (pooled_cache) {
    auto logical = torch::arange(groups, longs) * ratio + ratio - 1;
    auto pages = table.to(torch::kLong)
                     .index_select(1, torch::floor_divide(logical, block_size));
    pooled = index_cache
                 .index({pages.clamp_min(0), 0, logical.remainder(block_size)})
                 .slice(-1, dim);
  } else {
    auto logical = torch::arange(groups * ratio, longs);
    auto pages = table.to(torch::kLong)
                     .index_select(1, torch::floor_divide(logical, block_size));
    auto packed = index_cache.index(
        {pages.clamp_min(0), 0, logical.remainder(block_size)});
    pooled = packed.slice(-1, 0, dim)
                 .to(torch::kFloat32)
                 .reshape({batch, groups, ratio, dim})
                 .mean(2)
                 .to(index_query.scalar_type());
    pooled = grouped_norm(pooled, norm_weight, dim, args.rms_norm_eps());
    auto starts = packed.slice(1, 0, groups * ratio, ratio);
    pooled = apply_rope(pooled.unsqueeze(2),
                        starts.slice(-1, dim, dim + rotary_dim),
                        starts.slice(-1, dim + rotary_dim))
                 .squeeze(2);
  }
  auto scores =
      torch::relu(torch::matmul(
                      index_query.to(torch::kFloat32).reshape({batch, -1, dim}),
                      pooled.to(torch::kFloat32).transpose(1, 2)))
          .reshape({count, index_query.size(1), groups})
          .sum(1) /
      std::sqrt(static_cast<double>(dim));
  auto group_ids = torch::arange(groups, longs).unsqueeze(0);
  scores.masked_fill_(group_ids >= complete, -INFINITY);
  return select_qsa_scores(scores, visible, args.index_topk() / ratio, ratio);
}
}  // namespace
torch::Tensor select_qsa_ids(const torch::Tensor& index_query,
                             const torch::Tensor& index_cache,
                             const torch::Tensor& table,
                             const torch::Tensor& visible,
                             const torch::Tensor& norm_weight,
                             const ModelArgs& args,
                             int64_t history,
                             bool pooled_cache,
                             const torch::Tensor& query_offsets,
                             const torch::Tensor& commit_bounds) {
  const int64_t groups = history / args.index_kpool();
  const int64_t candidates = args.index_topk() / args.index_kpool();
  if (groups <= candidates) {
    return torch::full({index_query.size(0), candidates},
                       -1,
                       table.options().dtype(torch::kInt32));
  }
  return select_sparse_qsa_pools(index_query,
                                 index_cache,
                                 table,
                                 visible,
                                 norm_weight,
                                 args,
                                 groups,
                                 pooled_cache,
                                 query_offsets,
                                 commit_bounds);
}
}  // namespace xllm::layer::qwen4_exp
namespace xllm::layer {
Qwen4ExpIndexerImpl::Qwen4ExpIndexerImpl(const ModelContext& context)
    : args_(context.get_model_args()), options_(context.get_tensor_options()) {}
void Qwen4ExpIndexerImpl::load_state_dict(const StateDict& dict) {
  for (const auto& [name, unused] : dict) {
    CHECK(!name.ends_with(".weight_scale") && !name.ends_with(".qweight"))
        << "Qwen4ExpIndexer does not support quantized weight " << name;
  }
  for (auto [name, weight] : {std::pair{"index_qk_proj.weight", &qk_weight_},
                              {"q_layernorm.weight", &q_norm_weight_},
                              {"k_layernorm.weight", &k_norm_weight_}}) {
    auto value = dict.get_tensor(name);
    if (value.defined()) {
      CHECK(value.is_floating_point())
          << "Qwen4ExpIndexer does not support quantized weight " << name
          << " with dtype " << value.scalar_type();
      *weight = value.to(options_).clone();
      if (weight == &q_norm_weight_) {
        q_norm_.load_weight(
            *weight, args_.qsa_head_dim(), args_.rms_norm_eps());
      } else if (weight == &k_norm_weight_) {
        k_norm_weight_ = k_norm_weight_.to(torch::kFloat32);
        k_norm_.load_weight(
            *weight, args_.qsa_head_dim(), args_.rms_norm_eps());
      }
    }
  }
}
void Qwen4ExpIndexerImpl::verify_loaded_weights(
    const std::string& prefix) const {
  CHECK(qk_weight_.defined()) << prefix << "index_qk_proj.weight";
  CHECK(q_norm_weight_.defined()) << prefix << "q_layernorm.weight";
  CHECK(k_norm_weight_.defined()) << prefix << "k_layernorm.weight";
}
std::tuple<torch::Tensor, torch::Tensor> Qwen4ExpIndexerImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    bool compute_query) {
  const int64_t query_width = args_.index_n_heads() * args_.qsa_head_dim();
  auto qk = torch::linear(x, qk_weight_);
  auto query =
      qk.slice(-1, 0, query_width)
          .reshape({x.size(0), args_.index_n_heads(), args_.qsa_head_dim()});
  if (compute_query) {
    query = prepare_query(query, cos, sin);
  }
  // Dense selection uses only the query shape; retain raw K for future pools.
  // Keep raw keys and actual MRoPE values: pooling precedes norm and RoPE.
  return {query,
          torch::cat({qk.slice(-1, query_width), cos, sin}, -1).unsqueeze(1)};
}
torch::Tensor Qwen4ExpIndexerImpl::prepare_query(
    const torch::Tensor& query,
    const torch::Tensor& cos,
    const torch::Tensor& sin) const {
  auto prepared = kernel::mlu::bangc::try_qsa_index_query(
      query, q_norm_.scale(), cos, sin, args_.rms_norm_eps());
  if (prepared.defined()) {
    return prepared;
  }
  return qwen4_exp::apply_rope(q_norm_.forward(query), cos, sin);
}
}  // namespace xllm::layer
