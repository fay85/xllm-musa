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
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

#include "core/common/constants.h"
#include "core/framework/model/graph_eager_context.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_pool_attention.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_pool_score.h"
#include "core/kernels/mlu/bangc/include/qwen_qsa_projection.h"
#include "core/kernels/ops_api.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"
#include "kernels/mlu/bangc/include/qwen_flash_next.h"

namespace xllm::layer::qwen4_exp {

namespace {

std::vector<int32_t> decode_host_lengths(const std::vector<int32_t>& lengths,
                                         int32_t num_sequences) {
  if (lengths.size() == static_cast<size_t>(num_sequences + 1)) {
    CHECK_EQ(lengths.front(), 0);
    std::vector<int32_t> counts;
    counts.reserve(static_cast<size_t>(num_sequences));
    for (size_t i = 1; i < lengths.size(); ++i) {
      counts.emplace_back(lengths[i] - lengths[i - 1]);
    }
    return counts;
  }
  CHECK_EQ(lengths.size(), static_cast<size_t>(num_sequences));
  return lengths;
}

}  // namespace

void reset_qsa_m34_step_state(QsaM34StepState& state,
                              const torch::Tensor& pos,
                              const torch::Tensor& freqs,
                              const ModelInputParams& params,
                              int64_t total_rows) {
  state.q_seq_lens = params.attention.host.q_seq_lens;
  state.kv_seq_lens = params.attention.host.kv_seq_lens;
  state.kpool_query_lens = params.attention.host.kpool_query_lens;
  state.host_new_cache_slots = params.attention.host.new_cache_slots;
  state.linear_state_ids = params.embedding.linear_state_ids;
  state.positions = pos;
  state.block_tables = params.attention.device.block_tables;
  state.device_kv_seq_lens = params.attention.device.kv_seq_lens;
  state.device_new_cache_slots = params.attention.device.new_cache_slots;
  state.frequencies = freqs;
  state.num_sequences = params.meta.num_sequences;
  state.actual_num_sequences = params.meta.actual_num_sequences;
  state.rows = static_cast<int32_t>(total_rows);
  state.built = false;
}

bool is_qsa_m34_cache(const KVCache& cache, const ModelArgs& args) {
  const torch::Tensor key_cache = cache.get_k_cache();
  const torch::Tensor value_cache = cache.get_v_cache();
  const torch::Tensor index_cache = cache.get_index_cache();
  const auto& mrope_section = args.rope_scaling_mrope_section();
  const bool mrope_ok = mrope_section.empty() ||
                        (mrope_section.size() >= 3 && mrope_section[0] == 11 &&
                         mrope_section[1] == 11 && mrope_section[2] == 10);
  return mrope_ok && args.rope_scaling_factor() == 0.0f &&
         key_cache.defined() && value_cache.defined() &&
         index_cache.defined() && key_cache.device().is_privateuseone() &&
         kernel::mlu::bangc::supports_qwen_qsa_m34(key_cache.get_device()) &&
         key_cache.dim() == 4 && key_cache.size(1) == 2 &&
         key_cache.size(3) == 256 && key_cache.size(2) >= 16 &&
         key_cache.size(2) % 4 == 0 &&
         value_cache.sizes() == key_cache.sizes() && index_cache.dim() == 4 &&
         index_cache.size(1) == 1 && index_cache.size(2) == key_cache.size(2) &&
         index_cache.size(3) == 256 &&
         key_cache.scalar_type() == torch::kBFloat16 &&
         value_cache.scalar_type() == torch::kBFloat16 &&
         index_cache.scalar_type() == torch::kBFloat16 &&
         (args.n_heads() == 16 || args.n_heads() == 24) &&
         std::abs(args.partial_rotary_factor() - 0.25f) < 1e-6f &&
         args.head_dim() == 256 && args.qsa_head_dim() == 128 &&
         args.index_n_heads() == 4 && args.index_topk() == 2048 &&
         args.index_kpool() == 4;
}

void ensure_qsa_m34_metadata(QsaM34StepState& state,
                             const torch::Tensor& key_cache) {
  if (state.built) {
    return;
  }
  state.built = true;
  state.metadata = QsaM34StepMetadata{};
  state.metadata.rows = state.rows;
  if (state.num_sequences <= 0 || state.rows <= 0) {
    return;
  }

  const int64_t page_size = key_cache.size(2);
  const torch::Device device = key_cache.device();

  std::vector<int32_t> attn_q_lens =
      decode_host_lengths(state.q_seq_lens, state.num_sequences);
  std::vector<int32_t> host_kv_lens = state.kv_seq_lens;
  if (host_kv_lens.empty() && state.device_kv_seq_lens.defined()) {
    torch::Tensor kv_cpu =
        state.device_kv_seq_lens.to(torch::kCPU, torch::kInt32).contiguous();
    const int32_t* kv_ptr = kv_cpu.data_ptr<int32_t>();
    host_kv_lens.assign(kv_ptr, kv_ptr + kv_cpu.numel());
  }
  std::vector<int32_t> attn_kv_lens =
      decode_host_lengths(host_kv_lens, state.num_sequences);

  std::vector<int32_t> logical_q_lens;
  std::vector<int32_t> logical_kv_lens;
  std::vector<int64_t> first_attn_rows;
  if (!state.kpool_query_lens.empty()) {
    logical_q_lens.reserve(state.kpool_query_lens.size());
    logical_kv_lens.reserve(state.kpool_query_lens.size());
    first_attn_rows.reserve(state.kpool_query_lens.size());
    size_t attn_row = 0;
    for (int32_t span : state.kpool_query_lens) {
      CHECK_GT(span, 0);
      first_attn_rows.emplace_back(static_cast<int64_t>(attn_row));
      int32_t tokens = 0;
      while (tokens < span) {
        CHECK_LT(attn_row, attn_q_lens.size());
        CHECK_GT(attn_q_lens[attn_row], 0);
        tokens += attn_q_lens[attn_row++];
      }
      CHECK_EQ(tokens, span);
      logical_q_lens.emplace_back(span);
      logical_kv_lens.emplace_back(attn_kv_lens[attn_row - 1]);
    }
    CHECK_EQ(attn_row, attn_q_lens.size());
  } else {
    logical_q_lens = std::move(attn_q_lens);
    logical_kv_lens = std::move(attn_kv_lens);
    first_attn_rows.reserve(logical_q_lens.size());
    for (size_t i = 0; i < logical_q_lens.size(); ++i) {
      first_attn_rows.emplace_back(static_cast<int64_t>(i));
    }
  }

  size_t live_reqs = 0;
  if (state.linear_state_ids.empty()) {
    // Full-attention MTP drafts have no recurrent slots. Graph padding is
    // measured in attention rows, including expanded replay spans.
    const int32_t live_rows = state.actual_num_sequences > 0
                                  ? state.actual_num_sequences
                                  : state.num_sequences;
    CHECK_LE(live_rows, state.num_sequences);
    while (live_reqs < first_attn_rows.size() &&
           first_attn_rows[live_reqs] < live_rows) {
      ++live_reqs;
    }
    if (live_reqs < first_attn_rows.size()) {
      CHECK_EQ(first_attn_rows[live_reqs], live_rows)
          << "QSA padding splits a logical request";
    }
  } else {
    CHECK_EQ(state.linear_state_ids.size(), logical_q_lens.size());
    while (live_reqs < state.linear_state_ids.size() &&
           state.linear_state_ids[live_reqs] > kPaddingLinearStateId) {
      ++live_reqs;
    }
    for (size_t r = live_reqs; r < state.linear_state_ids.size(); ++r) {
      CHECK_LE(state.linear_state_ids[r], kPaddingLinearStateId)
          << "Non-contiguous padding in linear_state_ids";
    }
  }
  if (live_reqs == 0) {
    return;
  }

  int64_t valid = 0;
  for (size_t r = 0; r < live_reqs; ++r) {
    valid += logical_q_lens[r];
  }
  CHECK_GT(valid, 0);
  CHECK_LE(valid, state.rows);

  std::vector<int32_t> host_slots;
  const int32_t* slots_ptr = nullptr;
  if (state.host_new_cache_slots.size() >= static_cast<size_t>(valid)) {
    slots_ptr = state.host_new_cache_slots.data();
  } else {
    CHECK(state.device_new_cache_slots.defined());
    torch::Tensor slots_cpu = state.device_new_cache_slots.narrow(0, 0, valid)
                                  .to(torch::kCPU, torch::kInt32)
                                  .contiguous();
    const int32_t* p = slots_cpu.data_ptr<int32_t>();
    host_slots.assign(p, p + valid);
    slots_ptr = host_slots.data();
  }
  const bool use_mrope_3d = state.positions.defined() &&
                            state.positions.dim() == 2 &&
                            state.positions.size(0) == 3;
  const bool use_device_1d_positions = !use_mrope_3d &&
                                       state.positions.defined() &&
                                       state.positions.numel() >= valid;

  std::vector<int32_t> i32_pack;
  i32_pack.reserve(static_cast<size_t>(
      (use_mrope_3d || use_device_1d_positions) ? valid : valid * 4));
  std::vector<int64_t> req_h;
  req_h.reserve(static_cast<size_t>(valid));
  std::vector<int64_t> main_slot_h;
  main_slot_h.reserve(static_cast<size_t>(valid));
  int64_t max_kv_len = 0;
  int32_t max_visible = 0;
  int32_t num_runs = 0;
  int64_t origin = 0;
  bool has_any_placeholder = false;
  auto is_placeholder = [&](int64_t tok) -> bool {
    return slots_ptr[tok] <= 0;
  };

  for (size_t r = 0; r < live_reqs; ++r) {
    const int64_t q = logical_q_lens[r];
    const int64_t total = logical_kv_lens[r];
    const int64_t base_pos = total - q;
    max_kv_len = std::max(max_kv_len, total);
    max_visible =
        std::max<int32_t>(max_visible, static_cast<int32_t>(total / 4));
    num_runs += static_cast<int32_t>((q + 15) / 16);

    for (int64_t k = 0; k < q; ++k) {
      const int64_t tok = origin + k;
      const bool ph = is_placeholder(tok);
      if (ph) {
        has_any_placeholder = true;
        i32_pack.emplace_back(0);
        req_h.emplace_back(static_cast<int64_t>(r));
        main_slot_h.emplace_back(-1);
        continue;
      }
      const int64_t pos_k = base_pos + k;
      CHECK_GE(pos_k, 0);
      i32_pack.emplace_back(static_cast<int32_t>(pos_k));
      req_h.emplace_back(static_cast<int64_t>(r));
      main_slot_h.emplace_back(static_cast<int64_t>(slots_ptr[tok]));
    }
    origin += q;
  }

  if (!use_mrope_3d && !use_device_1d_positions) {
    for (int64_t i = 0; i < valid; ++i) {
      const int32_t p = i32_pack[static_cast<size_t>(i)];
      i32_pack.emplace_back(p);
      i32_pack.emplace_back(p);
      i32_pack.emplace_back(p);
    }
  }

  auto upload_async = [&](const void* src,
                          int64_t count,
                          size_t elem_bytes,
                          torch::ScalarType dtype,
                          std::array<torch::Tensor, 4>& host_ring,
                          std::array<torch_mlu::MLUEvent, 4>& host_events,
                          std::array<bool, 4>& event_recorded,
                          torch::Tensor& dev_stage,
                          uint32_t slot_idx) -> torch::Tensor {
    constexpr int64_t kMaxCachedElems = 65536;
    if (count > kMaxCachedElems) {
      torch::Tensor h = torch::empty({count},
                                     torch::TensorOptions()
                                         .dtype(dtype)
                                         .device(torch::kCPU)
                                         .pinned_memory(true));
      std::memcpy(h.data_ptr(), src, static_cast<size_t>(count) * elem_bytes);
      torch::Tensor d = torch::empty(
          {count}, torch::TensorOptions().dtype(dtype).device(device));
      d.copy_(h, /*non_blocking=*/true);
      return d;
    }
    if (event_recorded[slot_idx]) {
      host_events[slot_idx].synchronize();
    }
    torch::Tensor& h = host_ring[slot_idx];
    if (!h.defined() || h.numel() < count) {
      const int64_t cap = std::min<int64_t>(kMaxCachedElems,
                                            std::max<int64_t>(count * 2, 1024));
      h = torch::empty({cap},
                       torch::TensorOptions()
                           .dtype(dtype)
                           .device(torch::kCPU)
                           .pinned_memory(true));
    }
    if (!dev_stage.defined() || dev_stage.numel() < count ||
        dev_stage.device() != device) {
      const int64_t cap = std::min<int64_t>(kMaxCachedElems,
                                            std::max<int64_t>(count * 2, 1024));
      dev_stage = torch::empty(
          {cap}, torch::TensorOptions().dtype(dtype).device(device));
    }
    std::memcpy(h.data_ptr(), src, static_cast<size_t>(count) * elem_bytes);
    torch::Tensor d_view = dev_stage.narrow(0, 0, count);
    d_view.copy_(h.narrow(0, 0, count), /*non_blocking=*/true);
    host_events[slot_idx].place(torch_mlu::getCurrentMLUStream(device.index()));
    event_recorded[slot_idx] = true;
    return d_view;
  };
  const uint32_t slot_idx = state.stage_slot;
  state.stage_slot = (state.stage_slot + 1u) & 3u;

  const int64_t i32_elems = static_cast<int64_t>(i32_pack.size());
  const int64_t i32_i64_slots = (i32_elems + 1) / 2;
  std::vector<int64_t> i64_pack;
  i64_pack.reserve(static_cast<size_t>(i32_i64_slots + valid * 2));
  i64_pack.resize(static_cast<size_t>(i32_i64_slots), 0);
  if (i32_elems > 0) {
    std::memcpy(i64_pack.data(),
                i32_pack.data(),
                static_cast<size_t>(i32_elems) * sizeof(int32_t));
  }
  const int64_t off_req = static_cast<int64_t>(i64_pack.size());
  i64_pack.insert(i64_pack.end(), req_h.begin(), req_h.end());
  const int64_t off_main_slot = static_cast<int64_t>(i64_pack.size());
  i64_pack.insert(i64_pack.end(), main_slot_h.begin(), main_slot_h.end());
  torch::Tensor i64_dev = upload_async(i64_pack.data(),
                                       static_cast<int64_t>(i64_pack.size()),
                                       sizeof(int64_t),
                                       torch::kInt64,
                                       state.host_i64_ring,
                                       state.host_i64_events,
                                       state.host_i64_event_recorded,
                                       state.dev_i64_stage,
                                       slot_idx);
  torch::Tensor i32_dev =
      i64_dev.narrow(0, 0, i32_i64_slots).view(torch::kInt32);
  QsaM34StepMetadata& meta = state.metadata;
  meta.position = i32_dev.narrow(0, 0, valid);
  meta.request = i64_dev.narrow(0, off_req, valid);
  meta.main_slot = i64_dev.narrow(0, off_main_slot, valid);
  if (use_mrope_3d) {
    meta.rope_pos = state.positions.narrow(1, 0, valid)
                        .transpose(0, 1)
                        .to(torch::kInt32)
                        .contiguous();
  } else if (use_device_1d_positions) {
    meta.rope_pos = state.positions.reshape({-1})
                        .narrow(0, 0, valid)
                        .to(device, torch::kInt32)
                        .unsqueeze(1)
                        .expand({valid, 3})
                        .contiguous();
  } else {
    meta.rope_pos = i32_dev.narrow(0, valid, valid * 3).view({valid, 3});
  }

  const int64_t live_cols = std::clamp<int64_t>(
      (max_kv_len + page_size - 1) / page_size, 1, state.block_tables.size(1));
  bool uniform_stride = true;
  int64_t stride = 1;
  if (live_reqs > 1) {
    stride = first_attn_rows[1] - first_attn_rows[0];
    if (stride <= 0 || first_attn_rows[0] != 0) {
      uniform_stride = false;
    } else {
      for (size_t r = 1; r < live_reqs; ++r) {
        if (first_attn_rows[r] != static_cast<int64_t>(r) * stride) {
          uniform_stride = false;
          break;
        }
      }
    }
  } else if (first_attn_rows[0] != 0) {
    uniform_stride = false;
  }

  if (uniform_stride) {
    meta.table =
        state.block_tables
            .slice(0, 0, static_cast<int64_t>(live_reqs) * stride, stride)
            .narrow(1, 0, live_cols)
            .to(torch::kInt64)
            .contiguous();
  } else {
    torch::Tensor rows_dev =
        torch::tensor(std::vector<int64_t>(first_attn_rows.begin(),
                                           first_attn_rows.begin() + live_reqs),
                      torch::TensorOptions().dtype(torch::kInt64))
            .to(device);
    meta.table = state.block_tables.index_select(0, rows_dev)
                     .narrow(1, 0, live_cols)
                     .to(torch::kInt64)
                     .contiguous();
  }

  meta.valid = static_cast<int32_t>(valid);
  meta.max_visible = max_visible;
  meta.single_h0 = !has_any_placeholder && live_reqs == 1 &&
                   (logical_kv_lens[0] - logical_q_lens[0]) == 0;
  meta.num_runs = num_runs;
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
  CHECK_EQ(visible.scalar_type(), torch::kInt32);
  CHECK_EQ(block_table.scalar_type(), torch::kInt32);
  const auto& key_cache = cache.get_k_cache();
  const auto& value_cache = cache.get_v_cache();
  const auto& index_cache = cache.get_index_cache();
  const int64_t block_size = key_cache.size(2);
  const int64_t batch = block_table.dim() == 1 ? 1 : block_table.size(0);
  CHECK_GT(batch, 0);
  CHECK_EQ(query.size(0) % batch, 0);
  auto table = block_table.reshape({batch, -1});
  if (eager_visible >= 0) {
    const int64_t columns = (eager_visible + block_size - 1) / block_size;
    table = table.slice(-1, 0, columns);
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
          ids.copy_(select_qsa_ids(prepared_query,
                                   index_cache,
                                   table.slice(-1, 0, columns),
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
  return kernel::mlu::bangc::qwen_qsa_pool_attention(query,
                                                     key_cache,
                                                     value_cache,
                                                     ids,
                                                     visible,
                                                     table,
                                                     query.size(0) / batch,
                                                     block_size,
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
torch::Tensor Qwen4ExpQSAImpl::forward_m34(
    const torch::Tensor& x,
    KVCache& cache,
    const ModelInputParams& params,
    qwen4_exp::QsaM34StepState* qsa_m34_state) {
  CHECK(qsa_m34_state != nullptr)
      << "QSA m34 cache requires QsaM34StepState from Qwen4ExpModelImpl";
  const torch::Tensor key_cache = cache.get_k_cache();
  const torch::Tensor index_cache = cache.get_index_cache();
  const torch::Tensor value_cache = cache.get_v_cache();
  const int32_t local_q_heads =
      static_cast<int32_t>(args_.n_heads() / tp_group_->world_size());
  const int32_t local_kv_heads = static_cast<int32_t>(key_cache.size(1));
  const int64_t z_cols = static_cast<int64_t>(local_q_heads) * 512 +
                         static_cast<int64_t>(local_kv_heads) * 512;
  const int64_t o_cols = static_cast<int64_t>(local_q_heads) * 256;
  const int64_t hidden_size = x.size(1);
  // Capture static S1a/S1b/S6 GEMMs inside MLU Graph whenever the small-M fused
  // dual-projection kernel would not trigger (e.g. TP1 35B with z_cols=9216,
  // o_cols=4096), avoiding eager CNNL launches per QSA layer.
  const bool graph_capture_projs =
      params.graph.eager_context != nullptr &&
      (o_cols > 2048 || (z_cols + 640) * hidden_size > 12582912);

  if (graph_capture_projs) {
    torch::Tensor x_in = x.contiguous();
    const int64_t rows = x_in.size(0);
    const int64_t proj_cols = indexer_->projection_weight().size(0);
    const bool use_shared_graph_buf =
        qsa_m34_state->graph_z_buf.defined() &&
        qsa_m34_state->graph_proj_buf.defined() &&
        qsa_m34_state->graph_attn_buf.defined() &&
        rows <= qsa_m34_state->graph_z_buf.size(0) &&
        qsa_m34_state->graph_z_buf.size(1) == z_cols &&
        qsa_m34_state->graph_proj_buf.size(1) == proj_cols &&
        qsa_m34_state->graph_attn_buf.size(1) == o_cols;
    torch::Tensor z_buf;
    torch::Tensor proj_buf;
    torch::Tensor attn_out;
    if (use_shared_graph_buf) {
      z_buf = qsa_m34_state->graph_z_buf.narrow(0, 0, rows);
      proj_buf = qsa_m34_state->graph_proj_buf.narrow(0, 0, rows);
      attn_out = qsa_m34_state->graph_attn_buf.narrow(0, 0, rows);
      if (!kernel::mlu::bangc::try_qwen_qsa_m34_dual_proj_out(
              x_in,
              qkv_proj_->weight(),
              indexer_->projection_weight(),
              z_buf,
              proj_buf)) {
        torch::mm_out(z_buf, x_in, qkv_proj_->weight().t());
        torch::mm_out(proj_buf, x_in, indexer_->projection_weight().t());
      }
    } else {
      z_buf = torch::empty({rows, z_cols}, x_in.options());
      proj_buf = torch::empty({rows, proj_cols}, x_in.options());
      if (!kernel::mlu::bangc::try_qwen_qsa_m34_dual_proj_out(
              x_in,
              qkv_proj_->weight(),
              indexer_->projection_weight(),
              z_buf,
              proj_buf)) {
        torch::mm_out(z_buf, x_in, qkv_proj_->weight().t());
        torch::mm_out(proj_buf, x_in, indexer_->projection_weight().t());
      }
      attn_out = torch::empty({rows, o_cols}, x_in.options());
    }
    auto run_core = [this,
                     z_buf,
                     proj_buf,
                     attn_out,
                     key_cache,
                     index_cache,
                     value_cache,
                     local_q_heads,
                     hidden_size,
                     qsa_m34_state](int64_t /*unused*/) mutable {
      qwen4_exp::ensure_qsa_m34_metadata(*qsa_m34_state, key_cache);
      const qwen4_exp::QsaM34StepMetadata& meta = qsa_m34_state->metadata;
      kernel::mlu::bangc::QsaM34Inputs inputs;
      inputs.hidden_size = static_cast<int32_t>(hidden_size);
      inputs.precomputed_z = z_buf;
      inputs.precomputed_proj = proj_buf;
      inputs.attn_output = attn_out;
      inputs.wq = q_norm_weight_;
      inputs.wk = k_norm_weight_;
      inputs.wiq = indexer_->query_norm_weight();
      inputs.wik = indexer_->key_norm_bf16_weight();
      inputs.position = meta.position;
      inputs.rope_pos = meta.rope_pos;
      inputs.frequencies = qsa_m34_state->frequencies;
      inputs.request = meta.request;
      inputs.table = meta.table;
      inputs.ctable = meta.table;
      inputs.main_slot = meta.main_slot;
      inputs.cache = key_cache;
      inputs.comp = index_cache;
      inputs.value_cache = value_cache;
      inputs.valid = meta.valid;
      inputs.num_q_heads = local_q_heads;
      inputs.max_visible = meta.max_visible;
      inputs.is_reuse = false;
      inputs.single_h0 = meta.single_h0;
      inputs.num_runs = meta.num_runs;
      inputs.eps = static_cast<float>(args_.rms_norm_eps());
      kernel::mlu::bangc::qwen_qsa_m34_forward(inputs);
    };
    params.graph.eager_context->run_eager(std::move(run_core));
    torch::Tensor out = torch::linear(attn_out, o_proj_->weight());
    if (tp_group_->world_size() > 1) {
      return parallel_state::reduce(out, tp_group_);
    }
    return out;
  }

  auto run_m34 = [this,
                  x_in = x.contiguous(),
                  key_cache,
                  index_cache,
                  value_cache,
                  local_q_heads,
                  qsa_m34_state](const torch::Tensor& out_buf) {
    qwen4_exp::ensure_qsa_m34_metadata(*qsa_m34_state, key_cache);
    const qwen4_exp::QsaM34StepMetadata& meta = qsa_m34_state->metadata;
    kernel::mlu::bangc::QsaM34Inputs inputs;
    inputs.x = x_in;
    inputs.wqkv = qkv_proj_->weight();
    inputs.wo = o_proj_->weight();
    inputs.wi = indexer_->projection_weight();
    inputs.wq = q_norm_weight_;
    inputs.wk = k_norm_weight_;
    inputs.wiq = indexer_->query_norm_weight();
    inputs.wik = indexer_->key_norm_bf16_weight();
    inputs.position = meta.position;
    inputs.rope_pos = meta.rope_pos;
    inputs.frequencies = qsa_m34_state->frequencies;
    inputs.request = meta.request;
    inputs.table = meta.table;
    inputs.ctable = meta.table;
    inputs.main_slot = meta.main_slot;
    inputs.cache = key_cache;
    inputs.comp = index_cache;
    inputs.value_cache = value_cache;
    inputs.output = out_buf;
    inputs.valid = meta.valid;
    inputs.num_q_heads = local_q_heads;
    inputs.max_visible = meta.max_visible;
    inputs.is_reuse = false;
    inputs.single_h0 = meta.single_h0;
    inputs.num_runs = meta.num_runs;
    inputs.eps = static_cast<float>(args_.rms_norm_eps());
    torch::Tensor result = kernel::mlu::bangc::qwen_qsa_m34_forward(inputs);
    if (tp_group_->world_size() > 1) {
      torch::Tensor reduced = parallel_state::reduce(result, tp_group_);
      if (out_buf.defined() && !reduced.is_same(out_buf)) {
        out_buf.copy_(reduced);
        return out_buf;
      }
      return reduced;
    }
    return result;
  };

  if (params.graph.eager_context != nullptr) {
    torch::Tensor out = torch::empty(x.sizes(), x.options());
    params.graph.eager_context->run_eager(
        [run_m34 = std::move(run_m34), out](int64_t) mutable { run_m34(out); });
    return out;
  }
  return run_m34(torch::Tensor());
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

torch::Tensor single_token_attention(
    const kernel::mlu::bangc::QsaProjectionOutput& prepared,
    const KVCache& cache,
    const ModelInputParams& params,
    const Qwen4ExpIndexer& indexer,
    const ModelArgs& args) {
  const auto& device = params.attention.device;
  const int64_t batch = prepared.query.size(0);
  const int64_t page_size = cache.get_k_cache().size(2);
  const auto table = device.block_tables.reshape({batch, -1});
  auto visible = torch::empty({batch}, table.options().dtype(torch::kInt32));
  auto ids = torch::empty({batch, args.index_topk() / args.index_kpool()},
                          visible.options());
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
        const auto live_table =
            table.slice(-1, 0, (history + page_size - 1) / page_size);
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
        auto metadata = kernel::mlu::bangc::qsa_uniform_metadata(
            kv_lens, valid, 1, 1, args.index_kpool(), true);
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
  return kernel::mlu::bangc::qwen_qsa_pool_attention(prepared.query,
                                                     cache.get_k_cache(),
                                                     cache.get_v_cache(),
                                                     ids,
                                                     visible,
                                                     table,
                                                     /*span=*/1,
                                                     page_size,
                                                     args.index_topk(),
                                                     args.index_kpool(),
                                                     prepared.gate);
}

}  // namespace

torch::Tensor Qwen4ExpQSAImpl::forward(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    KVCache& cache,
    const ModelInputParams& params,
    const prefill_cp::Context* cp,
    qwen4_exp::QsaM34StepState* qsa_m34_state) {
  if (cp == nullptr && qsa_m34_state != nullptr &&
      qwen4_exp::is_qsa_m34_cache(cache, args_)) {
    return forward_m34(x, cache, params, qsa_m34_state);
  }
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
  kernel::mlu::bangc::QsaProjectionInput projection_input;
  projection_input.input = x;
  projection_input.qkv_weight = qkv_proj_->weight();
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
    auto projected = torch::linear(output.flatten(1), o_proj_->weight());
    return tp_group_->world_size() > 1
               ? parallel_state::reduce(projected, tp_group_)
               : projected;
  };
  const bool pooled_cache =
      qwen4_exp::supports_qsa_pooled_cache(index_cache, args_);
  const auto& spans = params.attention.host.kpool_query_lens;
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
    return project_output(
        single_token_attention(prepared, cache, params, indexer_, args_));
  }
  const bool fused_cp =
      cp != nullptr && supports_cp_projection(*cp, projection_input);
  const bool fused_projection =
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
    auto projected = torch::linear(x, qkv_proj_->weight());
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
