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
#include "core/layers/mlu/qwen4_exp/qwen4_exp_qsa.h"

#include <framework/core/MLUStream.h>

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/framework/model/graph_eager_context.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_pool_attention.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_pool_score.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_projection.h"
#include "core/kernels/mlu/bangc/include/w8a8_linear.h"
#include "core/kernels/ops_api.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"

namespace xllm::layer::qwen4_exp {

struct PreparedQsaPoolSelection {
  torch::Tensor table;
  torch::Tensor ids;
  int64_t batch = 0;
  int64_t block_size = 0;
};

PreparedQsaPoolSelection prepare_qsa_pool_selection(
    const torch::Tensor& query,
    const torch::Tensor& index_query,
    const KVCache& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& visible,
    const torch::Tensor& norm_weight,
    const ModelArgs& args,
    int64_t eager_visible,
    bool pooled_cache,
    GraphEagerContext* eager_context,
    std::function<torch::Tensor()> prepare_index_query,
    const torch::Tensor& query_offsets,
    const torch::Tensor& commit_bounds,
    std::function<void()> maintain_dense_cache) {
  CHECK_EQ(visible.scalar_type(), torch::kInt32);
  CHECK_EQ(block_table.scalar_type(), torch::kInt32);
  const auto& key_cache = cache.get_k_cache();
  const auto& index_cache = cache.get_index_cache();
  const int64_t block_size = key_cache.size(2);
  const int64_t batch = block_table.dim() == 1 ? 1 : block_table.size(0);
  CHECK_GT(batch, 0);
  CHECK_EQ(query.size(0) % batch, 0);
  torch::Tensor table = block_table.reshape({batch, -1});
  if (eager_visible >= 0) {
    const int64_t columns = (eager_visible + block_size - 1) / block_size;
    table = table.slice(/*dim=*/-1, /*start=*/0, /*end=*/columns);
  }
  torch::Tensor ids;
  if (eager_context != nullptr) {
    ids = torch::empty({query.size(0), args.index_topk() / args.index_kpool()},
                       table.options().dtype(torch::kInt32));
    eager_context->run_eager(
        [index_query,
         index_cache,
         table,
         visible,
         norm_weight,
         args,
         pooled_cache,
         ids,
         block_size,
         query_offsets,
         commit_bounds,
         maintain_dense_cache = std::move(maintain_dense_cache),
         prepare_index_query =
             std::move(prepare_index_query)](int64_t history) mutable {
          const int64_t columns = (history + block_size - 1) / block_size;
          const bool sparse = history / args.index_kpool() >
                              args.index_topk() / args.index_kpool();
          if (!sparse && maintain_dense_cache) {
            maintain_dense_cache();
          }
          const torch::Tensor prepared_query = sparse && prepare_index_query
                                                   ? prepare_index_query()
                                                   : index_query;
          ids.copy_(select_qsa_ids(
              prepared_query,
              index_cache,
              table.slice(/*dim=*/-1, /*start=*/0, /*end=*/columns),
              visible,
              norm_weight,
              args,
              history,
              pooled_cache,
              query_offsets,
              commit_bounds));
        });
  } else {
    const int64_t history =
        eager_visible < 0 ? table.size(1) * block_size : eager_visible;
    ids = select_qsa_ids(index_query,
                         index_cache,
                         table,
                         visible,
                         norm_weight,
                         args,
                         history,
                         pooled_cache,
                         query_offsets,
                         commit_bounds);
  }
  return {std::move(table), std::move(ids), batch, block_size};
}

torch::Tensor qsa_attention(const torch::Tensor& query,
                            const torch::Tensor& index_query,
                            const KVCache& cache,
                            const torch::Tensor& block_table,
                            const torch::Tensor& visible,
                            const torch::Tensor& norm_weight,
                            const ModelArgs& args,
                            int64_t eager_visible,
                            bool pooled_cache,
                            GraphEagerContext* eager_context,
                            std::function<torch::Tensor()> prepare_index_query,
                            const torch::Tensor& query_offsets,
                            const torch::Tensor& commit_bounds,
                            std::function<void()> maintain_dense_cache,
                            const torch::Tensor& output_gate) {
  PreparedQsaPoolSelection selection =
      prepare_qsa_pool_selection(query,
                                 index_query,
                                 cache,
                                 block_table,
                                 visible,
                                 norm_weight,
                                 args,
                                 eager_visible,
                                 pooled_cache,
                                 eager_context,
                                 std::move(prepare_index_query),
                                 query_offsets,
                                 commit_bounds,
                                 std::move(maintain_dense_cache));
  return kernel::mlu::bangc::qwen_qsa_pool_attention(
      query,
      cache.get_k_cache(),
      cache.get_v_cache(),
      selection.ids,
      visible,
      selection.table,
      query.size(0) / selection.batch,
      selection.block_size,
      args.index_topk(),
      args.index_kpool(),
      output_gate);
}
}  // namespace xllm::layer::qwen4_exp
namespace xllm::layer {
Qwen4ExpQSAImpl::Qwen4ExpQSAImpl(const ModelContext& context)
    : args_(context.get_model_args()),
      options_(context.get_tensor_options()),
      tp_group_(context.get_parallel_args().tp_group_) {
  const int64_t kv_heads = args_.n_kv_heads().value_or(args_.n_heads());
  const int64_t replicas =
      std::max<int64_t>(1, tp_group_->world_size() / kv_heads);
  qkv_proj_ = register_module(
      "qkv_proj",
      QKVParallelLinear(
          args_.hidden_size(),
          2 * args_.n_heads() / tp_group_->world_size(),
          std::max<int64_t>(1, kv_heads / tp_group_->world_size()),
          args_.head_dim(),
          replicas,
          /*bias=*/false,
          /*gather_output=*/false,
          context.get_parallel_args(),
          options_,
          context.get_quant_args()));
  o_proj_ =
      register_module("o_proj",
                      RowParallelLinear(args_.n_heads() * args_.head_dim(),
                                        args_.hidden_size(),
                                        /*bias=*/false,
                                        /*input_is_parallelized=*/true,
                                        /*if_reduce_results=*/true,
                                        context.get_quant_args(),
                                        tp_group_,
                                        options_));
  indexer_ = register_module("indexer", Qwen4ExpIndexer(context));
}
void Qwen4ExpQSAImpl::load_state_dict(const StateDict& dict) {
  qkv_proj_->load_state_dict(dict, {"q_proj.", "k_proj.", "v_proj."});
  o_proj_->load_state_dict(dict.get_dict_with_prefix("o_proj."));
  indexer_->load_state_dict(dict.get_dict_with_prefix("indexer."));
  for (auto [name, weight] : {std::pair{"q_norm.weight", &q_norm_weight_},
                              {"k_norm.weight", &k_norm_weight_}}) {
    auto value = dict.get_tensor(name);
    if (value.defined()) {
      CHECK(value.is_floating_point())
          << "Qwen4ExpQSA does not support quantized weight " << name
          << " with dtype " << value.scalar_type();
      *weight = value.to(options_).clone();
      if (weight == &q_norm_weight_) {
        q_norm_.load_weight(*weight, args_.head_dim(), args_.rms_norm_eps());
      } else if (weight == &k_norm_weight_) {
        k_norm_.load_weight(*weight, args_.head_dim(), args_.rms_norm_eps());
      }
    }
  }
}
void Qwen4ExpQSAImpl::verify_loaded_weights(const std::string& prefix) const {
  CHECK(qkv_proj_->is_weight_loaded()) << prefix << "q/k/v_proj.weight";
  CHECK(o_proj_->is_weight_loaded()) << prefix << "o_proj.weight";
  CHECK(q_norm_weight_.defined()) << prefix << "q_norm.weight";
  CHECK(k_norm_weight_.defined()) << prefix << "k_norm.weight";
  indexer_->verify_loaded_weights(prefix + "indexer.");
}
namespace {

bool supports_cp_projection(
    const prefill_cp::Context& cp,
    const kernel::mlu::bangc::QsaProjectionInput& input) {
  // All ranks must choose the same gather layout, even for ragged requests.
  const auto& lengths = cp.geometry.lengths_by_rank;
  return lengths.size() == 2 && lengths[0] == lengths[1] &&
         std::all_of(lengths[0].begin(),
                     lengths[0].end(),
                     [](int32_t length) { return length == 1024; }) &&
         kernel::mlu::bangc::supports_qwen_qsa_cp_projection(input);
}

kernel::mlu::bangc::QsaProjectionOutput project_cp(
    const prefill_cp::Context& cp,
    const kernel::mlu::bangc::QsaProjectionInput& input) {
  auto rows = kernel::mlu::bangc::qwen_qsa_cp_cache_projection(input);
  auto pending = parallel_state::launch_gather(
      rows, cp.cp_group, cp.geometry.tokens_per_rank);
  auto local = kernel::mlu::bangc::qwen_qsa_cp_local_projection(input);
  auto gathered = parallel_state::finish_gather(std::move(pending));
  kernel::mlu::bangc::qwen_qsa_cp_restore_cache(
      gathered, cp.restore_indices, input);
  return local;
}

struct SingleTokenSelection {
  torch::Tensor table;
  torch::Tensor visible;
  torch::Tensor ids;
  int64_t page_size = 0;
};

SingleTokenSelection select_single_token_pool_ids(
    const kernel::mlu::bangc::QsaProjectionOutput& prepared,
    const KVCache& cache,
    const ModelInputParams& params,
    const Qwen4ExpIndexer& indexer,
    const ModelArgs& args) {
  const auto& device = params.attention.device;
  const int64_t batch = prepared.query.size(0);
  const int64_t page_size = cache.get_k_cache().size(2);
  const torch::Tensor table = device.block_tables.reshape({batch, -1});
  torch::Tensor visible =
      torch::empty({batch}, table.options().dtype(torch::kInt32));
  torch::Tensor ids = torch::empty(
      {batch, args.index_topk() / args.index_kpool()}, visible.options());
  // Keep the graph outputs at fixed addresses. Select the scoring path from
  // the live history at replay, including the first step across the dense
  // limit.
  params.graph.eager_context->run_eager(
      [query = prepared.index_query,
       index_cache = cache.get_index_cache(),
       kv_lens = device.kv_seq_lens.to(torch::kInt32).contiguous(),
       valid = params.graph.num_valid_token_rows,
       slots = device.new_cache_slots,
       indexer,
       args,
       table,
       page_size,
       visible,
       ids](int64_t history) {
        const torch::Tensor live_table = table.slice(
            /*dim=*/-1,
            /*start=*/0,
            /*end=*/(history + page_size - 1) / page_size);
        const auto& weight = indexer->key_norm_weight();
        const int64_t groups = history / args.index_kpool();
        if (kernel::mlu::bangc::try_qwen_qsa_decode_indexer_out(
                query,
                index_cache,
                live_table,
                kv_lens,
                valid,
                weight,
                groups,
                visible,
                ids,
                args.rms_norm_eps())) {
          return;
        }
        kernel::mlu::bangc::QsaRequestMetadata metadata =
            kernel::mlu::bangc::qsa_uniform_metadata(kv_lens,
                                                     valid,
                                                     /*span=*/1,
                                                     /*score_span=*/1,
                                                     args.index_kpool(),
                                                     /*with_bounds=*/true);
        visible.copy_(metadata.visible);
        if (groups <= ids.size(1)) {
          qwen4_exp::update_qsa_pooled_cache(
              index_cache, slots, indexer->key_norm(), args);
          ids.fill_(-1);
          return;
        }
        ids.copy_(qwen4_exp::select_qsa_ids(query,
                                            index_cache,
                                            live_table,
                                            visible,
                                            weight,
                                            args,
                                            history,
                                            /*pooled_cache=*/true,
                                            metadata.score_offsets,
                                            metadata.commit_bounds));
      });
  return {table, visible, ids, page_size};
}

torch::Tensor single_token_attention(
    const kernel::mlu::bangc::QsaProjectionOutput& prepared,
    const KVCache& cache,
    const ModelInputParams& params,
    const Qwen4ExpIndexer& indexer,
    const ModelArgs& args) {
  SingleTokenSelection selection =
      select_single_token_pool_ids(prepared, cache, params, indexer, args);
  return kernel::mlu::bangc::qwen_qsa_pool_attention(prepared.query,
                                                     cache.get_k_cache(),
                                                     cache.get_v_cache(),
                                                     selection.ids,
                                                     selection.visible,
                                                     selection.table,
                                                     /*span=*/1,
                                                     selection.page_size,
                                                     args.index_topk(),
                                                     args.index_kpool(),
                                                     prepared.gate);
}

}  // namespace

torch::Tensor Qwen4ExpQSAImpl::forward(const torch::Tensor& x,
                                       const torch::Tensor& cos,
                                       const torch::Tensor& sin,
                                       KVCache& cache,
                                       const ModelInputParams& params,
                                       const prefill_cp::Context* cp) {
  const int64_t count = x.size(0);
  const int64_t dim = args_.head_dim();
  const bool graph_decode =
      params.enable_graph && params.graph.num_valid_token_rows.defined();
  auto kv_lens = graph_decode ? std::vector<int32_t>{}
                              : qwen4_exp::request_lengths(params, false);
  // The graph decision uses bucket capacity, never replay-dependent lengths.
  const int64_t history_bound =
      graph_decode ? params.attention.device.block_tables.size(-1) *
                         cache.get_k_cache().size(2)
                   : *std::max_element(kv_lens.begin(), kv_lens.end());
  const bool piecewise = params.graph.eager_context != nullptr;
  const auto& slots = params.attention.device.new_cache_slots;
  const auto longs = slots.options().dtype(torch::kLong);
  const auto ints = slots.options().dtype(torch::kInt32);
  auto key_cache = cache.get_k_cache();
  auto value_cache = cache.get_v_cache();
  auto index_cache = cache.get_index_cache();
  const bool qkv_quantized = qkv_proj_->is_weight_scale_loaded() &&
                             qkv_proj_->weight().scalar_type() == torch::kInt8;
  const std::optional<torch::Tensor> o_weight_scale =
      o_proj_->dynamic_int8_weight_scale();
  const bool o_quantized = o_weight_scale.has_value();
  kernel::mlu::bangc::QsaProjectionInput projection_input;
  projection_input.input = x;
  projection_input.qkv_weight = qkv_proj_->weight();
  if (qkv_quantized) {
    projection_input.qkv_weight_scale = qkv_proj_->weight_scale();
    if (std::optional<torch::Tensor> smooth = qkv_proj_->smooth();
        smooth.has_value()) {
      projection_input.qkv_input_smooth = *smooth;
    }
  }
  projection_input.index_weight = indexer_->projection_weight();
  projection_input.q_gamma = q_norm_.scale();
  projection_input.k_gamma = k_norm_.scale();
  projection_input.index_gamma = indexer_->query_norm().scale();
  projection_input.cosine = cos;
  projection_input.sine = sin;
  projection_input.slots = slots;
  projection_input.key_cache = key_cache;
  projection_input.value_cache = value_cache;
  projection_input.index_cache = index_cache;
  projection_input.query_heads = args_.n_heads() / tp_group_->world_size();
  projection_input.index_heads = args_.index_n_heads();
  projection_input.eps = args_.rms_norm_eps();
  projection_input.prepare_index_query =
      !piecewise && history_bound > args_.index_topk();
  projection_input.cache_mode =
      cp == nullptr ? kernel::mlu::bangc::QsaProjectionCacheMode::PAGED
                    : kernel::mlu::bangc::QsaProjectionCacheMode::DENSE;
  auto project_output = [&](const torch::Tensor& output) {
    // The attention kernel has already applied the output gate.
    torch::Tensor flat = output.flatten(1);
    if (o_quantized) {
      if (!o_proj_->bias().has_value() &&
          kernel::mlu::bangc::supports_w8a8_fused_linear(
              flat,
              o_proj_->weight(),
              *o_weight_scale,
              o_proj_->smooth().value_or(torch::Tensor()))) {
        torch::Tensor projected = kernel::mlu::bangc::w8a8_fused_linear_forward(
            flat,
            o_proj_->weight(),
            *o_weight_scale,
            o_proj_->smooth().value_or(torch::Tensor()));
        return tp_group_->world_size() > 1
                   ? parallel_state::reduce(projected, tp_group_)
                   : projected;
      }
      return o_proj_->forward(flat);
    }
    torch::Tensor projected = torch::linear(flat, o_proj_->weight());
    return tp_group_->world_size() > 1
               ? parallel_state::reduce(projected, tp_group_)
               : projected;
  };
  auto project_quantized_output = [&](const torch::Tensor& y_q,
                                      const torch::Tensor& y_scale) {
    kernel::ScaledMatmulParams mm_params;
    mm_params.a = y_q;
    mm_params.b = o_proj_->weight();
    mm_params.a_scale = y_scale;
    mm_params.b_scale = *o_weight_scale;
    mm_params.output_dtype = x.scalar_type();
    mm_params.a_quant_bit_size = 8;
    mm_params.beta = 0.0;
    torch::Tensor projected = kernel::scaled_matmul(mm_params);
    return tp_group_->world_size() > 1
               ? parallel_state::reduce(projected, tp_group_)
               : projected;
  };
  const torch::Tensor o_smooth =
      o_quantized ? o_proj_->smooth().value_or(torch::Tensor())
                  : torch::Tensor();
  // For small decode batches (<= 16) with in_features == 2048, the fused
  // single-kernel W8A8 linear outperforms quantizing attention output into a
  // separate scaled_matmul launch.
  const bool prefer_quant_prefuse =
      o_quantized && !o_proj_->bias().has_value() &&
      !(count <= 16 && o_proj_->weight().size(1) == 2048);
  const bool pooled_cache =
      qwen4_exp::supports_qsa_pooled_cache(index_cache, args_);
  const auto& spans = params.attention.host.kpool_query_lens;
  auto project_pool_attention_quant = [&](const torch::Tensor& query_t,
                                          const torch::Tensor& gate_t,
                                          const torch::Tensor& ids_t,
                                          const torch::Tensor& visible_t,
                                          const torch::Tensor& table_t,
                                          int64_t span_val,
                                          int64_t block_size_val) {
    if (kernel::mlu::bangc::supports_qwen_qsa_pool_attention_quant(
            query_t,
            key_cache,
            value_cache,
            ids_t,
            visible_t,
            table_t,
            span_val,
            block_size_val,
            args_.index_topk(),
            args_.index_kpool(),
            gate_t,
            o_smooth)) {
      auto [y_q, y_scale] =
          kernel::mlu::bangc::qwen_qsa_pool_attention_quant(query_t,
                                                            key_cache,
                                                            value_cache,
                                                            ids_t,
                                                            visible_t,
                                                            table_t,
                                                            span_val,
                                                            block_size_val,
                                                            args_.index_topk(),
                                                            args_.index_kpool(),
                                                            gate_t,
                                                            o_smooth);
      return project_quantized_output(y_q, y_scale);
    }
    return project_output(
        kernel::mlu::bangc::qwen_qsa_pool_attention(query_t,
                                                    key_cache,
                                                    value_cache,
                                                    ids_t,
                                                    visible_t,
                                                    table_t,
                                                    span_val,
                                                    block_size_val,
                                                    args_.index_topk(),
                                                    args_.index_kpool(),
                                                    gate_t));
  };
  if (graph_decode && piecewise && cp == nullptr &&
      !params.has_verification_queries() &&
      count == params.meta.num_sequences && pooled_cache &&
      args_.index_kpool() == 4 && args_.index_topk() == 2048 &&
      std::all_of(
          spans.begin(), spans.end(), [](int32_t span) { return span == 1; }) &&
      kernel::mlu::bangc::supports_qwen_qsa_decode_projection(
          projection_input)) {
    auto prepared =
        kernel::mlu::bangc::qwen_qsa_decode_projection(projection_input);
    if (prefer_quant_prefuse) {
      SingleTokenSelection selection = select_single_token_pool_ids(
          prepared, cache, params, indexer_, args_);
      return project_pool_attention_quant(prepared.query,
                                          prepared.gate,
                                          selection.ids,
                                          selection.visible,
                                          selection.table,
                                          /*span_val=*/1,
                                          selection.page_size);
    }
    return project_output(
        single_token_attention(prepared, cache, params, indexer_, args_));
  }
  const bool fused_cp = !qkv_quantized && cp != nullptr &&
                        supports_cp_projection(*cp, projection_input);
  const bool fused_projection =
      !qkv_quantized &&
      kernel::mlu::bangc::supports_qwen_qsa_projection(projection_input);
  const bool cache_written = fused_cp || (fused_projection && cp == nullptr);
  torch::Tensor q, gate, index_q, k, v, packed;
  if (fused_cp || fused_projection) {
    auto prepared =
        fused_cp ? project_cp(*cp, projection_input)
                 : kernel::mlu::bangc::qwen_qsa_projection(projection_input);
    q = std::move(prepared.query);
    gate = std::move(prepared.gate);
    index_q = std::move(prepared.index_query);
    k = std::move(prepared.key);
    v = std::move(prepared.value);
    packed = std::move(prepared.packed_index);
  } else {
    const int64_t q_width = 2 * args_.n_heads() * dim / tp_group_->world_size();
    torch::Tensor projected =
        (qkv_quantized || qkv_proj_->weight().scalar_type() != x.scalar_type())
            ? qkv_proj_->forward(x)
            : torch::linear(x, qkv_proj_->weight());
    const int64_t kv_width = (projected.size(1) - q_width) / 2;
    auto qg = projected.slice(1, 0, q_width)
                  .reshape({count, -1, 2 * dim})
                  .chunk(2, -1);
    auto norm_rope = [&](const torch::Tensor& input,
                         const qwen4_exp::GroupedNorm& norm) {
      return qwen4_exp::apply_rope(norm.forward(input), cos, sin);
    };
    q = norm_rope(qg[0], q_norm_);
    gate = qg[1];
    k = norm_rope(projected.slice(1, q_width, q_width + kv_width)
                      .reshape({count, -1, dim}),
                  k_norm_);
    v = projected.slice(1, q_width + kv_width).reshape_as(k);
    std::tie(index_q, packed) =
        indexer_->forward(x, cos, sin, projection_input.prepare_index_query);
  }
  const bool fused_pool_score =
      pooled_cache && index_q.scalar_type() == torch::kBFloat16 &&
      index_cache.scalar_type() == torch::kBFloat16 &&
      index_cache.size(1) == 1 && index_q.size(1) > 0 &&
      index_q.size(1) <= 64 && index_q.size(2) > 0 && index_q.size(2) <= 256 &&
      index_q.size(2) % 4 == 0;
  if (cp != nullptr && !cache_written) {
    // A single gather carries all newly projected cache rows. Queries and
    // their output gates remain local; existing prefixes are already
    // replicated.
    const int64_t key_width = k.size(1) * k.size(2);
    const int64_t index_width = packed.size(1) * packed.size(2);
    auto cache_rows = prefill_cp::gather_restore(
        torch::cat({k.flatten(1), v.flatten(1), packed.flatten(1)}, -1), *cp);
    auto parts =
        cache_rows.split_with_sizes({key_width, key_width, index_width}, -1);
    k = parts[0].reshape({cp->geometry.total_tokens, k.size(1), k.size(2)});
    v = parts[1].reshape_as(k);
    packed = parts[2].reshape(
        {cp->geometry.total_tokens, packed.size(1), packed.size(2)});
  }
  if (!cache_written) {
    kernel::ReshapePagedCacheParams write;
    write.key = k.contiguous();
    write.value = v.contiguous();
    write.k_cache = key_cache;
    write.v_cache = value_cache;
    write.slot_mapping = slots;
    write.direction = false;
    kernel::reshape_paged_cache(write);
    write.key = packed.contiguous();
    write.value = std::nullopt;
    write.k_cache = index_cache;
    write.v_cache = std::nullopt;
    kernel::reshape_paged_cache(write);
  }
  if (graph_decode) {
    const bool fused_graph_pool_score =
        fused_pool_score && count > 0 &&
        (piecewise || history_bound / args_.index_kpool() >
                          args_.index_topk() / args_.index_kpool());
    if (pooled_cache && !fused_graph_pool_score) {
      qwen4_exp::update_qsa_pooled_cache(
          index_cache, slots, indexer_->key_norm(), args_);
    }
    const int64_t span = count / params.meta.num_sequences;
    const auto& request_spans = params.attention.host.kpool_query_lens;
    const int64_t score_span = fused_graph_pool_score && !request_spans.empty()
                                   ? request_spans.front()
                                   : span;
    // The graph planner buckets equal-width slots and original requests. MTP
    // can place multiple attention slots in one score/summary request.
    CHECK(!fused_graph_pool_score || std::all_of(request_spans.begin(),
                                                 request_spans.end(),
                                                 [score_span](int32_t length) {
                                                   return length == score_span;
                                                 }));
    auto metadata = kernel::mlu::bangc::qsa_uniform_metadata(
        params.attention.device.kv_seq_lens.to(torch::kInt32).contiguous(),
        params.graph.num_valid_token_rows,
        span,
        score_span,
        args_.index_kpool(),
        fused_graph_pool_score);
    CHECK_EQ(metadata.visible.numel(), count);
    std::function<void()> maintain_dense_cache;
    if (fused_graph_pool_score) {
      if (piecewise) {
        maintain_dense_cache =
            [indexer = indexer_, index_cache, slots, args = args_]() {
              qwen4_exp::update_qsa_pooled_cache(
                  index_cache, slots, indexer->key_norm(), args);
            };
      }
    }
    std::function<torch::Tensor()> prepare_index_query;
    if (piecewise) {
      prepare_index_query = [indexer = indexer_, index_q, cos, sin]() {
        return indexer->prepare_query(index_q, cos, sin);
      };
    }
    if (prefer_quant_prefuse && !params.has_verification_queries() &&
        span == 1) {
      qwen4_exp::PreparedQsaPoolSelection selection =
          qwen4_exp::prepare_qsa_pool_selection(
              q,
              index_q,
              cache,
              params.attention.device.block_tables,
              metadata.visible,
              indexer_->key_norm_weight(),
              args_,
              /*eager_visible=*/-1,
              pooled_cache,
              params.graph.eager_context,
              std::move(prepare_index_query),
              metadata.score_offsets,
              metadata.commit_bounds,
              std::move(maintain_dense_cache));
      return project_pool_attention_quant(q,
                                          gate,
                                          selection.ids,
                                          metadata.visible,
                                          selection.table,
                                          span,
                                          selection.block_size);
    }
    auto output = qwen4_exp::qsa_attention(q,
                                           index_q,
                                           cache,
                                           params.attention.device.block_tables,
                                           metadata.visible,
                                           indexer_->key_norm_weight(),
                                           args_,
                                           /*eager_visible=*/-1,
                                           pooled_cache,
                                           params.graph.eager_context,
                                           std::move(prepare_index_query),
                                           metadata.score_offsets,
                                           metadata.commit_bounds,
                                           std::move(maintain_dense_cache),
                                           gate);
    return project_output(output);
  }
  auto q_lens = qwen4_exp::request_lengths(params, true);
  auto block_tables = params.attention.device.block_tables.to(torch::kInt32);
  const auto& request_spans = params.attention.host.kpool_query_lens;
  torch::Tensor grouped_slots;
  const auto& attention = params.attention.device;
  const bool ragged =
      cp == nullptr && q_lens.size() > 1 &&
      std::adjacent_find(q_lens.begin(), q_lens.end(), std::not_equal_to<>()) !=
          q_lens.end() &&
      attention.q_seq_lens.defined() && attention.kv_seq_lens.defined() &&
      attention.q_seq_lens.numel() == static_cast<int64_t>(q_lens.size() + 1) &&
      attention.kv_seq_lens.numel() == attention.q_seq_lens.numel();
  if (fused_pool_score && !request_spans.empty()) {
    CHECK(cp == nullptr) << "MTP verify does not use prefill CP";
    // Keep the flat token order but restore original request boundaries. In
    // particular, a dense closing row must not be deferred past a sparse row
    // of the same request that reads its newly closed summary.
    std::vector<int64_t> first_rows;
    std::vector<int32_t> request_kv_lens;
    first_rows.reserve(request_spans.size());
    request_kv_lens.reserve(request_spans.size());
    size_t attention_row = 0;
    for (int32_t request_span : request_spans) {
      CHECK_GT(request_span, 0);
      first_rows.emplace_back(attention_row);
      int64_t tokens = 0;
      while (tokens < request_span) {
        CHECK_LT(attention_row, q_lens.size());
        CHECK_GT(q_lens[attention_row], 0);
        tokens += q_lens[attention_row++];
      }
      CHECK_EQ(tokens, request_span);
      request_kv_lens.emplace_back(kv_lens[attention_row - 1]);
    }
    CHECK_EQ(attention_row, q_lens.size());
    if (ragged) {
      auto boundaries = first_rows;
      boundaries.emplace_back(attention_row);
      grouped_slots = torch::tensor(boundaries, ints);
    }
    q_lens = request_spans;
    kv_lens = std::move(request_kv_lens);
    block_tables =
        block_tables.index_select(0, torch::tensor(first_rows, longs));
  }
  kernel::mlu::bangc::QsaRequestMetadata ragged_metadata;
  if (ragged) {
    if (!grouped_slots.defined()) {
      grouped_slots = torch::arange(attention.q_seq_lens.numel(), ints);
    }
    ragged_metadata = kernel::mlu::bangc::qsa_ragged_metadata(
        attention.kv_seq_lens.to(torch::kInt32).contiguous(),
        torch::full({1}, count, ints),
        attention.q_seq_lens.to(torch::kInt32).contiguous(),
        grouped_slots,
        count,
        args_.index_kpool(),
        fused_pool_score);
  }
  if (pooled_cache && !fused_pool_score) {
    const int64_t ratio = args_.index_kpool();
    std::vector<int64_t> closing_rows;
    closing_rows.reserve(count / ratio + q_lens.size());
    int64_t begin = 0;
    for (size_t seq = 0; seq < q_lens.size(); ++seq) {
      const int64_t context = kv_lens[seq] - q_lens[seq];
      const int64_t first = ratio - 1 - context % ratio;
      for (int64_t step = first; step < q_lens[seq]; step += ratio) {
        closing_rows.push_back(begin + step);
      }
      begin += q_lens[seq];
    }
    // Host lengths already describe the eager batch. No device readback or
    // incomplete-pool recomputation is needed between closing tokens.
    if (!closing_rows.empty()) {
      auto closing_slots =
          slots.index_select(0, torch::tensor(closing_rows, longs));
      qwen4_exp::update_qsa_pooled_cache(
          index_cache, closing_slots, indexer_->key_norm(), args_);
    }
  }
  auto out = torch::empty_like(q);
  std::vector<int64_t> tail_closing_rows;
  if (fused_pool_score) {
    tail_closing_rows.reserve(slots.numel() / args_.index_kpool() +
                              q_lens.size());
  }
  int64_t begin = 0;
  int64_t global_begin = 0;
  for (size_t seq = 0; seq < q_lens.size(); ++seq) {
    const int64_t total = kv_lens[seq];
    const int64_t context = total - q_lens[seq];
    int64_t prepared_end = context / args_.index_kpool();
    // Pool attention reads paged K/V directly. Batch queries to share
    // summary work, and retain small calls for the unpooled indexer path.
    constexpr int64_t kNativeQueryChunk = 2048;
    constexpr int64_t kScoreBudgetElements = 64 * 1024 * 1024 / sizeof(float);
    constexpr int64_t kUnpooledQueryChunk = 16;
    const int64_t max_groups =
        std::max<int64_t>(1, total / args_.index_kpool());
    const int64_t score_rows =
        std::max<int64_t>(1, kScoreBudgetElements / max_groups);
    const int64_t query_chunk = pooled_cache
                                    ? std::min(kNativeQueryChunk, score_rows)
                                    : kUnpooledQueryChunk;
    const int64_t local_length =
        cp == nullptr ? q_lens[seq] : cp->local_query_lengths[seq];
    int64_t prefix_rows = 0;
    if (cp != nullptr) {
      for (int32_t rank = 0; rank < cp->cp_rank; ++rank) {
        prefix_rows += cp->geometry.lengths_by_rank[rank][seq];
      }
    }
    for (int64_t step = 0; step < local_length; step += query_chunk) {
      const int64_t length =
          std::min<int64_t>(query_chunk, local_length - step);
      const int64_t row = begin + step;
      const int64_t first_visible =
          total - q_lens[seq] + prefix_rows + step + 1;
      auto visible =
          ragged ? ragged_metadata.visible.narrow(0, row, length)
                 : torch::arange(first_visible, first_visible + length, ints);
      const int64_t history = first_visible + length - 1;
      torch::Tensor score_offsets;
      torch::Tensor commit_bounds;
      if (fused_pool_score && history / args_.index_kpool() >
                                  args_.index_topk() / args_.index_kpool()) {
        score_offsets = torch::tensor({int64_t{0}, length}, ints);
        commit_bounds =
            ragged && length == q_lens[seq]
                ? ragged_metadata.commit_bounds.narrow(0, seq, 1)
                : torch::tensor({{prepared_end, history / args_.index_kpool()}},
                                ints);
      }
      out.slice(/*dim=*/0, row, row + length)
          .copy_(qwen4_exp::qsa_attention(
              q.slice(/*dim=*/0, row, row + length),
              index_q.slice(/*dim=*/0, row, row + length),
              cache,
              block_tables[seq],
              visible,
              indexer_->key_norm_weight(),
              args_,
              history,
              pooled_cache,
              /*eager_context=*/nullptr,
              /*prepare_index_query=*/{},
              score_offsets,
              commit_bounds,
              /*maintain_dense_cache=*/{},
              gate.slice(/*dim=*/0, row, row + length)));
      if (score_offsets.defined()) {
        prepared_end = history / args_.index_kpool();
      }
    }
    if (fused_pool_score) {
      // Dense chunks consume only K/V. The first sparse chunk prepares their
      // summaries too. CP ranks and fully dense requests may leave a global
      // tail, including ranks with no local query rows; maintain it once.
      for (int64_t group = prepared_end; group < total / args_.index_kpool();
           ++group) {
        tail_closing_rows.emplace_back(
            global_begin + (group + 1) * args_.index_kpool() - context - 1);
      }
    }
    begin += local_length;
    global_begin += q_lens[seq];
  }
  if (!tail_closing_rows.empty()) {
    auto closing_slots =
        slots.index_select(0, torch::tensor(tail_closing_rows, longs));
    qwen4_exp::update_qsa_pooled_cache(
        index_cache, closing_slots, indexer_->key_norm(), args_);
  }
  return project_output(out);
}
}  // namespace xllm::layer
