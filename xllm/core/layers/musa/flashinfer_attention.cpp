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

#include "layers/musa/flashinfer_attention.h"

#include <ATen/ops/scaled_dot_product_attention.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "core/layers/musa/pcp_context.h"
#include "core/util/env_var.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_input_params.h"
#include "kernels/musa/attention_runner.h"
#include "kernels/musa/musa_ops_api.h"
#include "kernels/ops_api.h"
#include "layers/common/attention_metadata.h"
#include "layers/cuda/flashinfer_workspace.h"
#include "layers/musa/flashinfer_planinfo.h"

namespace xllm {
namespace layer {

namespace {

int64_t fa3_scheduler_metadata_numel(int32_t batch_size) {
  const int64_t rounded_batch =
      ((static_cast<int64_t>(batch_size) + 3) / 4) * 4;
  return rounded_batch * 4;
}

bool is_fa3_shape_supported(int64_t head_size,
                            int64_t num_heads,
                            int64_t num_kv_heads) {
  if (num_kv_heads <= 0 || num_heads % num_kv_heads != 0) {
    return false;
  }
  const int64_t gqa_ratio = num_heads / num_kv_heads;
  return head_size == 256 && (gqa_ratio == 6 || gqa_ratio == 8);
}

// XLLM_USE_FA3 overrides the default of FA3 prefill for supported BF16 shapes.
bool use_fa3_prefill(const torch::Tensor& query,
                     int64_t head_size,
                     int64_t num_heads,
                     int64_t num_kv_heads) {
  static const int32_t fa3_setting = [] {
    const char* env = std::getenv("XLLM_USE_FA3");
    if (env == nullptr) {
      return int32_t{-1};
    }
    return std::string(env) == "1" ? int32_t{1} : int32_t{0};
  }();
  const bool fa3_shape_supported =
      query.scalar_type() == torch::kBFloat16 &&
      is_fa3_shape_supported(head_size, num_heads, num_kv_heads);
  return fa3_setting < 0 ? fa3_shape_supported : fa3_setting == 1;
}

// Keep a short cached query on its own FA3 layout when another request
// would change the batch maximum. Q and output remain in their real row
// order. Both calls use the original KV storage and one page-table row.
bool split_short_qwen4_prefill(const AttentionMetadata& m,
                               const torch::Tensor& query,
                               const torch::Tensor& k_cache,
                               const torch::Tensor& v_cache,
                               int64_t window,
                               double scale,
                               torch::Tensor& output) {
  static const bool enabled =
      util::get_bool_env("XLLM_QWEN4_UNPAGED_PREFILL_GRAPH", false) &&
      !util::get_bool_env("XLLM_QWEN4_QSA_PAGED", false);
  const auto& q = m.q_seq_lens_vec;
  const auto& kv = m.kv_seq_lens_vec;
  if (!enabled || m.is_spec_verify || m.is_mixed || m.pcp_context ||
      m.expanded_decode.enabled || m.attn_mask.defined() ||
      xllm::kernel::musa::has_padded_piecewise_rows() || window != -1 ||
      query.scalar_type() != torch::kBFloat16 || query.size(1) != 16 ||
      query.size(2) != 256 || k_cache.scalar_type() != torch::kBFloat16 ||
      k_cache.size(-2) != 2 || k_cache.size(-1) != 256 || q.size() != 2 ||
      kv.size() != 2 || q[0] <= 0 || q[1] <= 0 ||
      q[0] + q[1] != query.size(0) || std::min(q[0], q[1]) >= 64 ||
      std::max(q[0], q[1]) < 64 || kv[0] < q[0] || kv[1] < q[1] ||
      m.block_table.size(0) != 2 || m.kv_seq_lens.numel() != 2 ||
      m.q_cu_seq_lens.numel() != 3 || m.kv_cu_seq_lens.numel() != 3) {
    return false;
  }
  LOG_FIRST_N(INFO, 1) << "[QWEN4_PD_FA3] split queries " << q[0] << "+"
                       << q[1];
  for (int i = 0; i < 2; ++i) {
    const int64_t offset = i ? q[0] : 0;
    auto qi = query.narrow(0, offset, q[i]).contiguous();
    auto oi = output.narrow(0, offset, q[i]);
    auto used = m.kv_seq_lens.narrow(0, i, 1).to(torch::kInt32).contiguous();
    auto page = m.block_table.narrow(0, i, 1).contiguous();
    auto local_cu = [i](const torch::Tensor& cu) {
      auto view = cu.narrow(0, i, 2);
      return i == 0 ? view.contiguous() : view - view.narrow(0, 0, 1);
    };
    auto cq = local_cu(m.q_cu_seq_lens);
    auto ck = local_cu(m.kv_cu_seq_lens);
    auto plan = xllm::kernel::musa::fa3_prefill_scheduler_metadata(
        query.device(),
        1,
        16,
        2,
        256,
        256,
        q[i],
        kv[i],
        window,
        0,
        cq,
        ck,
        used,
        k_cache.scalar_type());
    auto lse = torch::empty({16, q[i]}, query.options().dtype(torch::kFloat32));
    xllm::kernel::musa::fa3_prefill_paged(qi,
                                          k_cache,
                                          v_cache,
                                          cq,
                                          ck,
                                          used,
                                          page,
                                          plan,
                                          q[i],
                                          window,
                                          0,
                                          scale,
                                          oi,
                                          lse);
  }
  return true;
}

// The Qwen4 CP1 graph key admits one full, unpadded target chunk and
// separates cold chunks from continuation. update_prefill refreshes its
// persistent slots, cumulative lengths and full-width page table per replay.
// Keep all other requests on their existing dispatch paths.
bool use_qwen4_continuation_capture(const AttentionMetadata& m,
                                    const torch::Tensor& query,
                                    const torch::Tensor& k_cache,
                                    const torch::Tensor& v_cache,
                                    int64_t heads,
                                    int64_t kv_heads,
                                    int64_t head_size,
                                    int64_t sliding_window) {
  static const bool enabled =
      util::get_bool_env("XLLM_QWEN4_UNPAGED_PREFILL_GRAPH", false) &&
      !util::get_bool_env("XLLM_QWEN4_QSA_PAGED", false);
  return enabled && m.is_chunked_prefill && !m.is_prefill && !m.is_mixed &&
         !m.is_spec_verify && !m.expanded_decode.enabled &&
         m.pcp_context == nullptr && !m.attn_mask.defined() &&
         xllm::kernel::musa::has_padded_piecewise_rows() && heads == 16 &&
         kv_heads == 2 && head_size == 256 && sliding_window == -1 &&
         m.max_query_len == 2048 && query.size(0) == 2048 &&
         query.scalar_type() == torch::kBFloat16 &&
         m.q_seq_lens_vec.size() == 1 && m.q_seq_lens_vec[0] == 2048 &&
         m.kv_seq_lens_vec.size() == 1 && m.kv_seq_lens_vec[0] > 2048 &&
         m.kv_seq_lens_vec[0] == m.max_seq_len && m.block_table.defined() &&
         m.block_table.dim() == 2 && m.block_table.size(0) == 1 &&
         m.block_table.is_contiguous() &&
         m.block_table.size(1) <= std::numeric_limits<int32_t>::max() / 64 &&
         m.block_table.size(1) * 64 >= m.max_seq_len &&
         m.kv_seq_lens.defined() && m.kv_seq_lens.numel() == 1 &&
         m.q_cu_seq_lens.defined() && m.q_cu_seq_lens.numel() == 2 &&
         m.kv_cu_seq_lens.defined() && m.kv_cu_seq_lens.numel() == 2 &&
         m.fa3_metadata.share_fa3_scheduler_metadata && k_cache.defined() &&
         v_cache.defined() && k_cache.dim() == 4 && k_cache.size(1) == 64 &&
         k_cache.scalar_type() == torch::kBFloat16 &&
         v_cache.scalar_type() == torch::kBFloat16 &&
         use_fa3_prefill(query, head_size, heads, kv_heads);
}

// Dense FA3 for one sequence without a cached prefix launches with fixed
// arguments for each captured shape.
bool use_in_graph_fa3_prefill(const AttentionMetadata& attn_metadata,
                              const torch::Tensor& query,
                              int64_t head_size,
                              int64_t num_heads,
                              int64_t num_kv_heads) {
  return attn_metadata.is_prefill && !attn_metadata.attn_mask.defined() &&
         attn_metadata.q_seq_lens_vec.size() == 1 &&
         attn_metadata.kv_seq_lens_vec.size() == 1 &&
         attn_metadata.kv_seq_lens_vec[0] == attn_metadata.q_seq_lens_vec[0] &&
         use_fa3_prefill(query, head_size, num_heads, num_kv_heads);
}

bool use_expanded_spec_decode_attention(
    const AttentionMetadata& attn_metadata) {
  const ExpandedDecodeMetadata& expanded = attn_metadata.expanded_decode;
  return expanded.enabled && expanded.paged_kv_indptr.defined() &&
         expanded.paged_kv_indptr.numel() >= 2;
}

AttentionMetadata build_expanded_decode_metadata(
    const AttentionMetadata& attn_metadata) {
  AttentionMetadata decode_meta = attn_metadata;
  const ExpandedDecodeMetadata& expanded = attn_metadata.expanded_decode;
  const int64_t expanded_batch = expanded.paged_kv_indptr.size(0) - 1;
  const torch::Device expanded_device = expanded.paged_kv_indptr.device();
  const torch::TensorOptions expanded_int_options =
      torch::TensorOptions().dtype(torch::kInt32).device(expanded_device);
  decode_meta.paged_kv_indptr = expanded.paged_kv_indptr;
  decode_meta.paged_kv_indices = expanded.paged_kv_indices;
  decode_meta.paged_kv_last_page_len = expanded.paged_kv_last_page_len;
  decode_meta.block_table = expanded.block_table;
  decode_meta.kv_seq_lens = expanded.kv_seq_lens;
  decode_meta.qo_indptr =
      torch::arange(0, expanded_batch + 1, expanded_int_options);
  decode_meta.max_query_len = 1;
  // Host mirrors live under fa3_metadata after the common metadata move.
  decode_meta.fa3_metadata.paged_kv_indptr_host = torch::Tensor();
  decode_meta.fa3_metadata.paged_kv_indices_host = torch::Tensor();
  decode_meta.fa3_metadata.paged_kv_last_page_len_host = torch::Tensor();
  return decode_meta;
}

// Eager causal + padding attention fallback when custom mask is used (e.g.
// LongCat text encoder). FlashInfer's custom mask path gives wrong token-0
// output; this path matches diffusers.
std::tuple<torch::Tensor, std::optional<torch::Tensor>>
run_eager_causal_padded_attention(const torch::Tensor& query,
                                  const torch::Tensor& key,
                                  const torch::Tensor& value,
                                  const torch::Tensor& attn_mask_1d,
                                  float scale,
                                  int64_t num_heads,
                                  int64_t num_kv_heads,
                                  int64_t head_size) {
  torch::Tensor m = attn_mask_1d;
  if (m.device() != query.device()) {
    m = m.to(query.device());
  }
  if (!m.is_floating_point()) {
    m = m.to(torch::kFloat32);
  }
  int64_t T = query.size(0);
  CHECK_EQ(m.size(0), T) << "[eager attention] mask length " << m.size(0)
                         << " != query seq len " << T;
  auto device = query.device();
  auto causal = torch::tril(torch::ones(
      {T, T}, torch::TensorOptions().dtype(torch::kFloat32).device(device)));
  auto pad2d = m.unsqueeze(0).expand({T, T});
  auto combined = (causal * pad2d).to(torch::kFloat32);
  const float mask_val = -std::numeric_limits<float>::infinity();
  auto add_mask = torch::where(combined > 0.5f,
                               torch::zeros_like(combined),
                               torch::full_like(combined, mask_val));
  int64_t g = num_heads / num_kv_heads;
  // [T,K,D] -> [T,K,D,1] -> [T,K,D,g] -> permute to [T,K,g,D] -> [T,K*g,D].
  // Head h = kv_head k, replicate r: h = k*g + r; each head gets full D
  // dims.
  auto Kg = key.unsqueeze(3).expand({-1, -1, -1, g});
  auto Vg = value.unsqueeze(3).expand({-1, -1, -1, g});
  torch::Tensor Kr =
      Kg.permute({0, 1, 3, 2}).reshape({-1, num_heads, head_size});
  torch::Tensor Vr =
      Vg.permute({0, 1, 3, 2}).reshape({-1, num_heads, head_size});
  auto Qf = query.to(torch::kFloat32);
  auto Kf = Kr.to(torch::kFloat32);
  // Optimized: use bmm to compute Q @ K^T directly, avoiding O(T^2 * H * D)
  // intermediate tensor. Memory: O(T^2 * H) instead of O(T^2 * H * D).
  // Q: [T, H, D] -> [H, T, D], K: [T, H, D] -> [H, D, T]
  // scores = Q @ K^T = [H, T, T] -> permute to [T, H, T]
  auto Qf_HTD = Qf.permute({1, 0, 2});               // [H, T, D]
  auto Kf_HDT = Kf.permute({1, 2, 0});               // [H, D, T]
  auto scores = torch::bmm(Qf_HTD, Kf_HDT) * scale;  // [H, T, T]
  scores = scores.permute({1, 0, 2});                // [T, H, T]
  scores = scores + add_mask.unsqueeze(1);
  // Match diffusers: softmax in float32, cast attn to query dtype; attn @ V
  // in bf16.
  auto attn =
      torch::softmax(scores.to(torch::kFloat32), -1).to(query.scalar_type());
  auto out = torch::einsum("thj,jhd->thd", {attn, Vr}).contiguous();
  auto result = out.view({-1, num_heads * head_size});
  return {result, std::nullopt};
}

bool same_block_row(const int32_t* rows,
                    int64_t stride,
                    int64_t left,
                    int64_t right) {
  return std::memcmp(rows + left * stride,
                     rows + right * stride,
                     static_cast<size_t>(stride) * sizeof(int32_t)) == 0;
}

std::vector<int32_t> per_row_kv_lengths(const std::vector<int32_t>& kv_lengths,
                                        int64_t num_rows) {
  if (num_rows <= 0) {
    return {};
  }
  if (static_cast<int64_t>(kv_lengths.size()) == num_rows) {
    return kv_lengths;
  }
  if (kv_lengths.size() != static_cast<size_t>(num_rows) + 1 ||
      kv_lengths.front() != 0) {
    return {};
  }
  std::vector<int32_t> per_row;
  per_row.reserve(static_cast<size_t>(num_rows));
  for (int64_t row = 0; row < num_rows; ++row) {
    per_row.push_back(kv_lengths[static_cast<size_t>(row + 1)] -
                      kv_lengths[static_cast<size_t>(row)]);
  }
  return per_row;
}

struct VerifyRowGroups {
  std::vector<int32_t> widths;
  std::vector<int32_t> kv_lengths;
  std::vector<int64_t> source_rows;
  int32_t max_width = 1;
};

bool group_verify_rows(const std::vector<int32_t>& kv_lengths,
                       const int32_t* block_rows,
                       int64_t num_rows,
                       int64_t stride,
                       VerifyRowGroups& groups) {
  groups.widths.clear();
  groups.kv_lengths.clear();
  groups.source_rows.clear();
  groups.max_width = 1;
  if (block_rows == nullptr || num_rows <= 1 || stride <= 0 ||
      static_cast<int64_t>(kv_lengths.size()) != num_rows) {
    return false;
  }
  int64_t group_begin = 0;
  for (int64_t row = 1; row <= num_rows; ++row) {
    const bool extend =
        row < num_rows &&
        kv_lengths[static_cast<size_t>(row)] ==
            kv_lengths[static_cast<size_t>(row - 1)] + 1 &&
        same_block_row(block_rows, stride, row - 1, row);
    if (extend) {
      continue;
    }
    const int64_t width = row - group_begin;
    groups.widths.push_back(static_cast<int32_t>(width));
    groups.kv_lengths.push_back(kv_lengths[static_cast<size_t>(row - 1)]);
    groups.source_rows.push_back(group_begin);
    if (width > groups.max_width) {
      groups.max_width = static_cast<int32_t>(width);
    }
    group_begin = row;
  }
  return groups.max_width > 1;
}

// The graph executor groups the host block table once. The first attention
// layer consumes that result instead of comparing the same rows again.
struct PreparedVerifyGroups {
  bool ready = false;
  int64_t num_rows = 0;
  std::vector<int32_t> per_row_kv;
  VerifyRowGroups groups;
};

thread_local PreparedVerifyGroups prepared_verify_groups;

void clear_prepared_verify_groups() {
  prepared_verify_groups.ready = false;
  prepared_verify_groups.num_rows = 0;
  prepared_verify_groups.per_row_kv.clear();
  prepared_verify_groups.groups = VerifyRowGroups{};
}

void store_prepared_verify_groups(int64_t num_rows,
                                  std::vector<int32_t> per_row_kv,
                                  VerifyRowGroups groups) {
  prepared_verify_groups.ready = true;
  prepared_verify_groups.num_rows = num_rows;
  prepared_verify_groups.per_row_kv = std::move(per_row_kv);
  prepared_verify_groups.groups = std::move(groups);
}

bool take_prepared_verify_groups(int64_t num_rows,
                                 const std::vector<int32_t>& per_row_kv,
                                 VerifyRowGroups& groups) {
  if (!prepared_verify_groups.ready ||
      prepared_verify_groups.num_rows != num_rows ||
      prepared_verify_groups.per_row_kv != per_row_kv) {
    return false;
  }
  groups = std::move(prepared_verify_groups.groups);
  clear_prepared_verify_groups();
  return groups.max_width > 1;
}

torch::Tensor contiguous_int_block_table(torch::Tensor table) {
  if (!table.defined()) {
    return table;
  }
  if (table.scalar_type() != torch::kInt32) {
    table = table.to(torch::kInt32);
  }
  return table.contiguous();
}

}  // namespace

bool musa_decode_batch_needs_packed_verify(const ModelInputParams& params) {
  clear_prepared_verify_groups();
  if (!params.meta.batch_forward_type.is_decode() || params.is_spec_verify) {
    return false;
  }
  torch::Tensor table = params.attention.host.block_tables;
  if (!table.defined()) {
    table = params.attention.device.block_tables;
  }
  if (!table.defined() || table.dim() != 2 || table.size(0) <= 1 ||
      table.size(1) <= 0) {
    return false;
  }
  if (!table.device().is_cpu()) {
    table = table.to(torch::kCPU);
  }
  table = contiguous_int_block_table(std::move(table));
  const int64_t num_rows = table.size(0);
  std::vector<int32_t> kv_lengths =
      per_row_kv_lengths(params.attention.host.kv_seq_lens, num_rows);
  VerifyRowGroups groups;
  if (!group_verify_rows(kv_lengths,
                         table.data_ptr<int32_t>(),
                         num_rows,
                         table.size(1),
                         groups)) {
    return false;
  }
  store_prepared_verify_groups(
      num_rows, std::move(kv_lengths), std::move(groups));
  return true;
}

FlashInferAttentionImpl::FlashInferAttentionImpl(int64_t num_heads,
                                                 int64_t head_size,
                                                 float scale,
                                                 int64_t num_kv_heads,
                                                 int64_t sliding_window)
    : BaseAttentionImpl(num_heads,
                        head_size,
                        scale,
                        num_kv_heads,
                        sliding_window > 0 ? sliding_window - 1 : -1) {
  float_workspace_buffer_ = flashinfer::FlashinferWorkspace::get_instance()
                                .get_float_workspace_buffer();
  int_workspace_buffer_ = flashinfer::FlashinferWorkspace::get_instance()
                              .get_int_workspace_buffer();
  page_locked_int_workspace_buffer_ =
      flashinfer::FlashinferWorkspace::get_instance()
          .get_page_locked_int_workspace_buffer();
}


// DFlash2 drafts use head_dim 128, which is outside the FA3 shape set, and
// they jointly denoise a proposal block. FlashInfer's prefill plan is causal,
// so this path attends with an explicit left/right window over each sequence's
// live tail window [max(0, kv_len - gather_len), kv_len). The gathered width
// depends only on the static sliding window and block-table width so a MUSA
// graph replay keeps fixed tensor shapes while per-sequence gather origins
// update on device, and GQA broadcasts without expanding K/V across groups.
void run_dflash2_band_attention(const AttentionMetadata& attn_metadata,
                                const torch::Tensor& query,
                                torch::Tensor& output,
                                const torch::Tensor& k_cache,
                                const torch::Tensor& v_cache,
                                int64_t num_heads,
                                int64_t num_kv_heads,
                                int64_t head_size,
                                int64_t window_left,
                                float scale) {
  CHECK(attn_metadata.non_causal_window_right.has_value());
  CHECK(attn_metadata.block_table.defined())
      << "DFlash2 band attention requires a block table";
  CHECK(attn_metadata.kv_seq_lens.defined())
      << "DFlash2 band attention requires kv_seq_lens";
  CHECK(k_cache.defined() && v_cache.defined());
  CHECK_EQ(k_cache.dim(), 4);
  CHECK_EQ(v_cache.sizes(), k_cache.sizes());
  const int64_t batch = attn_metadata.kv_seq_lens.size(0);
  CHECK_GT(batch, 0);
  CHECK_EQ(query.size(0) % batch, 0)
      << "DFlash2 query rows are not divisible by the KV batch";
  const int64_t query_len = query.size(0) / batch;
  const int64_t block_size = k_cache.size(1);
  CHECK_GT(block_size, 0);
  CHECK_EQ(num_heads % num_kv_heads, 0);
  const int64_t groups = num_heads / num_kv_heads;
  const int64_t table_blocks = attn_metadata.block_table.size(1);
  const int64_t table_capacity = table_blocks * block_size;
  CHECK_GT(table_capacity, 0);
  const int64_t max_window_tokens =
      window_left >= 0 ? (window_left + query_len) : 4096;
  const int64_t gather_len =
      std::min<int64_t>(table_capacity, max_window_tokens);
  CHECK_GT(gather_len, 0);
  const int64_t window_right = *attn_metadata.non_causal_window_right;

  const auto index_options =
      torch::TensorOptions().dtype(torch::kLong).device(query.device());
  const torch::Tensor kv_lens_1d = attn_metadata.kv_seq_lens.to(torch::kLong);
  const torch::Tensor start_pos =
      (kv_lens_1d - gather_len).clamp(0, table_capacity - gather_len);
  const torch::Tensor rel_pos = torch::arange(gather_len, index_options);
  const torch::Tensor k_pos_2d =
      start_pos.unsqueeze(1) + rel_pos.unsqueeze(0);
  const torch::Tensor block_index = torch::floor_divide(k_pos_2d, block_size);
  const torch::Tensor offsets = torch::remainder(k_pos_2d, block_size);
  const torch::Tensor table = attn_metadata.block_table.to(torch::kLong);
  const torch::Tensor blocks = torch::gather(table, /*dim=*/1, block_index);
  const torch::Tensor safe_blocks = blocks.clamp_min(0);
  const torch::Tensor flat_slots =
      (safe_blocks * block_size + offsets).reshape({-1});
  const torch::Tensor valid_kv =
      (k_pos_2d < kv_lens_1d.unsqueeze(1)) & blocks.ge(0);
  const torch::Tensor invalid_kv = ~valid_kv.view({batch, gather_len, 1, 1});
  const auto q_dtype = query.scalar_type();
  auto gather_kv_to_qdtype = [&](const torch::Tensor& cache) {
    torch::Tensor gathered;
    if (cache.element_size() == 1) {
      gathered = cache.view(torch::kByte)
                     .reshape({-1, num_kv_heads, head_size})
                     .index_select(/*dim=*/0, flat_slots)
                     .view(cache.scalar_type())
                     .to(q_dtype);
    } else {
      gathered = cache.reshape({-1, num_kv_heads, head_size})
                     .index_select(/*dim=*/0, flat_slots)
                     .to(q_dtype);
    }
    torch::Tensor shaped =
        gathered.view({batch, gather_len, num_kv_heads, head_size});
    shaped.masked_fill_(invalid_kv, 0.0f);
    return shaped.permute({0, 2, 1, 3});
  };
  torch::Tensor keys = gather_kv_to_qdtype(k_cache);
  torch::Tensor values = gather_kv_to_qdtype(v_cache);

  // Group-broadcast GQA without repeat_interleave on K/V:
  // q_grouped: [batch, num_kv_heads, groups * query_len, head_size]
  // keys:      [batch, num_kv_heads, gather_len, head_size]
  const torch::Tensor q_grouped =
      query.view({batch, query_len, num_kv_heads, groups, head_size})
          .permute({0, 2, 3, 1, 4})
          .reshape({batch, num_kv_heads, groups * query_len, head_size});
  torch::Tensor scores =
      (torch::matmul(q_grouped, keys.transpose(-1, -2)).to(torch::kFloat32) *
       scale)
          .view({batch, num_kv_heads, groups, query_len, gather_len});
  const torch::Tensor kv_lens = kv_lens_1d.view({batch, 1, 1, 1, 1});
  const torch::Tensor q_pos =
      kv_lens - query_len +
      torch::arange(query_len, index_options).view({1, 1, 1, query_len, 1});
  const torch::Tensor k_pos = k_pos_2d.view({batch, 1, 1, 1, gather_len});
  torch::Tensor visible = valid_kv.view({batch, 1, 1, 1, gather_len});
  if (window_left >= 0) {
    visible = visible & (k_pos >= q_pos - window_left);
  }
  visible = visible & (k_pos <= q_pos + window_right);
  // Keep softmax inputs finite even for padded/zero-length rows in a graph
  // bucket, then zero out rows with no visible keys.
  const torch::Tensor any_visible = visible.any(/*dim=*/-1, /*keepdim=*/true);
  const torch::Tensor safe_visible = visible | ~any_visible;
  scores.masked_fill_(~safe_visible, -std::numeric_limits<float>::infinity());
  const torch::Tensor probs =
      torch::softmax(scores, /*dim=*/-1)
          .masked_fill(~any_visible, 0.0f)
          .to(query.scalar_type())
          .view({batch, num_kv_heads, groups * query_len, gather_len});
  torch::Tensor out = torch::matmul(probs, values);
  out = out.view({batch, num_kv_heads, groups, query_len, head_size})
            .permute({0, 3, 1, 2, 4})
            .contiguous()
            .view({query.size(0), num_heads, head_size});
  output.copy_(out);
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>>
FlashInferAttentionImpl::forward(const AttentionMetadata& attn_metadata,
                                 torch::Tensor& query,
                                 torch::Tensor& key,
                                 torch::Tensor& value,
                                 torch::Tensor& output,
                                 KVCache& kv_cache) {
  std::optional<torch::Tensor> output_lse = std::nullopt;
  if (attn_metadata.is_dummy || attn_metadata.max_seq_len == 0) {
    output = output.view({-1, num_heads_ * head_size_});
    return std::make_tuple(output, output_lse);
  }

  query = query.view({-1, num_heads_, head_size_});
  key = key.view({-1, num_kv_heads_, head_size_});
  value = value.view({-1, num_kv_heads_, head_size_});
  output = output.view({-1, num_heads_, head_size_});

  if (attn_metadata.prefill_without_cache && attn_metadata.is_prefill &&
      attn_metadata.q_seq_lens_vec.size() == 1 &&
      !attn_metadata.attn_mask.defined() &&
      (sliding_window_ <= 0 || query.size(0) <= sliding_window_)) {
    // The rank-local DiT text encoder processes one complete causal sequence
    // without paged K/V or a FlashInfer plan.
    CHECK_EQ(query.size(0), key.size(0));
    CHECK_EQ(key.sizes(), value.sizes());
    CHECK_GT(num_kv_heads_, 0);
    CHECK_EQ(num_heads_ % num_kv_heads_, 0);
    const int64_t groups = num_heads_ / num_kv_heads_;
    auto q = query.transpose(0, 1).unsqueeze(0);
    auto k = key.transpose(0, 1).unsqueeze(0);
    auto v = value.transpose(0, 1).unsqueeze(0);
    if (groups > 1) {
      k = k.repeat_interleave(groups, /*dim=*/1);
      v = v.repeat_interleave(groups, /*dim=*/1);
    }
    auto attended =
        torch::scaled_dot_product_attention(q,
                                            k,
                                            v,
                                            /*attn_mask=*/std::nullopt,
                                            /*dropout_p=*/0.0,
                                            /*is_causal=*/true,
                                            /*scale=*/scale_);
    output.copy_(attended.squeeze(0).transpose(0, 1));
    return {output.view({-1, num_heads_ * head_size_}), std::nullopt};
  }

  torch::Tensor k_cache = kv_cache.get_k_cache();
  torch::Tensor v_cache = kv_cache.get_v_cache();

  // Only reshape and store to cache if k_cache is properly initialized
  // For prefill without KV cache (e.g., LongCat text encoding), skip this step
  if (k_cache.defined() && k_cache.dim() >= 2 &&
      !attn_metadata.kv_cache_written) {
    CHECK(attn_metadata.slot_mapping.defined())
        << "FlashInferAttention requires slot_mapping when KV cache is defined";
    CHECK_EQ(attn_metadata.slot_mapping.numel(), key.size(0))
        << "slot_mapping token count mismatch: slot_mapping="
        << attn_metadata.slot_mapping.sizes() << ", key=" << key.sizes()
        << ", value=" << value.sizes() << ", k_cache=" << k_cache.sizes()
        << ", v_cache=" << v_cache.sizes()
        << ", is_prefill=" << attn_metadata.is_prefill
        << ", is_chunked_prefill=" << attn_metadata.is_chunked_prefill;
    xllm::kernel::ReshapePagedCacheParams reshape_paged_cache_params;
    reshape_paged_cache_params.key = key;
    reshape_paged_cache_params.value = value;
    reshape_paged_cache_params.k_cache = k_cache;
    reshape_paged_cache_params.v_cache = v_cache;
    reshape_paged_cache_params.slot_mapping = attn_metadata.slot_mapping;
    xllm::kernel::reshape_paged_cache(reshape_paged_cache_params);
  }

  if (attn_metadata.non_causal_window_right.has_value()) {
    run_dflash2_band_attention(attn_metadata,
                               query,
                               output,
                               k_cache,
                               v_cache,
                               num_heads_,
                               num_kv_heads_,
                               head_size_,
                               sliding_window_,
                               scale_);
    output = output.view({-1, num_heads_ * head_size_});
    return {output, output_lse};
  }

  const bool spec_verify_expanded_decode =
      attn_metadata.is_chunked_prefill &&
      (attn_metadata.expanded_decode.enabled ||
       use_expanded_spec_decode_attention(attn_metadata) ||
       attn_metadata.is_spec_verify);
  if (xllm::kernel::musa::has_padded_piecewise_rows() &&
      (attn_metadata.is_prefill || attn_metadata.is_chunked_prefill)) {
    // Attention writes only the live rows of a bucketed graph, so padded rows
    // start from zero rather than stale memory.
    output.zero_();
  }
  if (use_in_graph_fa3_prefill(
          attn_metadata, query, head_size_, num_heads_, num_kv_heads_)) {
    // The shared LSE buffer may grow after capture, so the captured launch
    // writes LSE into its own tensor.
    std::optional<torch::Tensor> dense_lse = torch::empty(
        {num_heads_, query.size(0)}, query.options().dtype(torch::kFloat32));
    prefill_forward(
        attn_metadata, query, key, value, output, dense_lse, k_cache, v_cache);
  } else if (!spec_verify_expanded_decode &&
             use_qwen4_continuation_capture(attn_metadata,
                                            query,
                                            k_cache,
                                            v_cache,
                                            num_heads_,
                                            num_kv_heads_,
                                            head_size_,
                                            sliding_window_)) {
    // Match the existing PCP capture lifetime. The shared eager LSE
    // buffer can be reallocated between replays.
    std::optional<torch::Tensor> chunk_lse = torch::empty(
        {num_heads_, query.size(0)}, query.options().dtype(torch::kFloat32));
    chunked_prefill_forward(
        attn_metadata, query, key, output, chunk_lse, k_cache, v_cache);
  } else if (attn_metadata.pcp_context != nullptr &&
             attn_metadata.is_chunked_prefill) {
    // Context-parallel continuation rows launch from device lengths, so they
    // stay inside a captured graph and own their LSE tensor like dense FA3.
    std::optional<torch::Tensor> chunk_lse = torch::empty(
        {num_heads_, query.size(0)}, query.options().dtype(torch::kFloat32));
    chunked_prefill_forward(
        attn_metadata, query, key, output, chunk_lse, k_cache, v_cache);
  } else if (attn_metadata.is_prefill || (attn_metadata.is_chunked_prefill &&
                                          !spec_verify_expanded_decode)) {
    const bool use_pcp_metadata = attn_metadata.pcp_context != nullptr;
    AttentionMetadata attn_metadata_copy = attn_metadata;
    if (use_pcp_metadata) {
      musa_pcp::join_pending_sends(*attn_metadata.pcp_context);
      attn_metadata_copy.pcp_context = nullptr;
    }
    torch::Tensor query_saved =
        xllm::kernel::musa::piecewise_runner_tensor(query);
    torch::Tensor key_saved = xllm::kernel::musa::piecewise_runner_tensor(key);
    torch::Tensor value_saved =
        xllm::kernel::musa::piecewise_runner_tensor(value);
    torch::Tensor output_saved =
        xllm::kernel::musa::piecewise_runner_tensor(output);
    std::tie(std::ignore, output_lse) =
        xllm::kernel::musa::prefill_with_optional_piecewise_capture(
            [this,
             use_pcp_metadata,
             attn_metadata_copy,
             query_saved,
             key_saved,
             value_saved,
             output_saved,
             k_cache,
             v_cache](const xllm::kernel::musa::AttentionReplayParams&
                          params) mutable {
              const AttentionMetadata& replay_metadata =
                  !use_pcp_metadata && params.attn_metadata
                      ? *params.attn_metadata
                      : attn_metadata_copy;
              std::optional<torch::Tensor> replay_lse = std::nullopt;
              if (replay_metadata.is_prefill) {
                prefill_forward(replay_metadata,
                                query_saved,
                                key_saved,
                                value_saved,
                                output_saved,
                                replay_lse,
                                k_cache,
                                v_cache);
              } else {
                chunked_prefill_forward(replay_metadata,
                                        query_saved,
                                        key_saved,
                                        output_saved,
                                        replay_lse,
                                        k_cache,
                                        v_cache);
              }
              return std::make_tuple(output_saved, replay_lse);
            },
            output);
  } else {
    decoder_forward(
        attn_metadata, query, key, output, output_lse, k_cache, v_cache);
  }

  output = output.view({-1, num_heads_ * head_size_});
  return {output, output_lse};
}

void FlashInferAttentionImpl::prefill_forward(
    const AttentionMetadata& attn_metadata,
    torch::Tensor& query,
    torch::Tensor& key,
    torch::Tensor& value,
    torch::Tensor& output,
    std::optional<torch::Tensor>& output_lse,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache) {
  const Fa3AttentionMetadata& fa3_metadata = attn_metadata.fa3_metadata;
  bool use_custom_mask = attn_metadata.attn_mask.defined();

  const int64_t gqa_ratio = num_kv_heads_ > 0 ? num_heads_ / num_kv_heads_ : 0;
  const bool use_fa3 =
      use_fa3_prefill(query, head_size_, num_heads_, num_kv_heads_);

  // Supported BF16 shapes use FA3 by default.
  if (use_fa3) {
    CHECK(!use_custom_mask)
        << "XLLM_USE_FA3=1 does not support custom attention masks";
    CHECK_EQ(head_size_, 256)
        << "XLLM_USE_FA3=1 requires head_dim=256, got " << head_size_;
    CHECK_GT(num_kv_heads_, 0)
        << "XLLM_USE_FA3=1 requires at least one KV head";
    CHECK(num_heads_ == num_kv_heads_ * 6 || num_heads_ == num_kv_heads_ * 8)
        << "XLLM_USE_FA3=1 requires GQA ratio 6 or 8 (nq=" << num_heads_
        << ", nkv=" << num_kv_heads_ << ", ratio=" << gqa_ratio << ")";
    CHECK_EQ(query.scalar_type(), torch::kBFloat16)
        << "XLLM_USE_FA3=1 requires bf16 query";
    CHECK(attn_metadata.q_cu_seq_lens.defined())
        << "XLLM_USE_FA3=1 requires q_cu_seq_lens";
    CHECK(attn_metadata.kv_cu_seq_lens.defined())
        << "XLLM_USE_FA3=1 requires kv_cu_seq_lens";
    CHECK_GT(attn_metadata.max_query_len, 0)
        << "XLLM_USE_FA3=1 requires max_query_len > 0";
    CHECK_GT(attn_metadata.max_seq_len, 0)
        << "XLLM_USE_FA3=1 requires max_seq_len > 0";

    // MUSA FA3 path uses Mate's paged flash_attn_with_kvcache for
    // extend/prefill. xLLM has already written the projected K/V into the
    // same [block, page, kv_head, head_dim] cache before entering this
    // function, so use that path for regular paged prefill instead of
    // rereading dense K/V. Default on when metadata is available;
    // set XLLM_FA3_PREFILL_PAGED=0 to force the dense path.
    static const bool use_paged_fa3_prefill = [] {
      const char* env = std::getenv("XLLM_FA3_PREFILL_PAGED");
      return env == nullptr || std::string(env) != "0";
    }();
    // Ordinary-prefill dispatch: a fresh request has no
    // existing prefix and uses the dense ragged FA3 kernel; paged
    // flash_attn_with_kvcache is reserved for an actual cached prefix (or a
    // later chunk). Merely having a block table is not evidence of a prefix --
    // xLLM allocates one for every request before the first forward.
    bool has_cached_prefix = true;
    if (attn_metadata.q_seq_lens_vec.size() ==
            attn_metadata.kv_seq_lens_vec.size() &&
        !attn_metadata.q_seq_lens_vec.empty()) {
      has_cached_prefix = false;
      for (size_t i = 0; i < attn_metadata.q_seq_lens_vec.size(); ++i) {
        if (attn_metadata.kv_seq_lens_vec[i] >
            attn_metadata.q_seq_lens_vec[i]) {
          has_cached_prefix = true;
          break;
        }
      }
    }
    const bool paged_prefill_supported =
        use_paged_fa3_prefill && k_cache.defined() && v_cache.defined() &&
        attn_metadata.block_table.defined() &&
        attn_metadata.kv_seq_lens.defined() &&
        attn_metadata.kv_cu_seq_lens.defined() && has_cached_prefix;
    if (paged_prefill_supported) {
      CHECK_EQ(k_cache.dim(), 4) << "FA3 paged prefill requires a 4D key cache";
      CHECK_EQ(v_cache.dim(), 4)
          << "FA3 paged prefill requires a 4D value cache";
      CHECK_EQ(attn_metadata.block_table.scalar_type(), torch::kInt32)
          << "FA3 paged prefill requires int32 block_table";
      CHECK(attn_metadata.block_table.is_contiguous())
          << "FA3 paged prefill requires contiguous block_table";
      CHECK_EQ(attn_metadata.block_table.size(0),
               attn_metadata.kv_seq_lens.numel())
          << "FA3 paged prefill batch metadata mismatch";

      if (!output_lse.has_value() && split_short_qwen4_prefill(attn_metadata,
                                                               query,
                                                               k_cache,
                                                               v_cache,
                                                               sliding_window_,
                                                               scale_,
                                                               output)) {
        return;
      }
      torch::Tensor seqused_k = attn_metadata.kv_seq_lens;
      if (seqused_k.scalar_type() != torch::kInt32) {
        seqused_k = seqused_k.to(torch::kInt32);
      }
      seqused_k = seqused_k.contiguous();
      const torch::Tensor cu_seqlens_q =
          attn_metadata.q_cu_seq_lens.contiguous();
      const torch::Tensor cu_seqlens_k_new =
          attn_metadata.kv_cu_seq_lens.contiguous();
      const int32_t batch_size =
          static_cast<int32_t>(attn_metadata.block_table.size(0));
      torch::Tensor scheduler_metadata;
      if (fa3_metadata.share_fa3_scheduler_metadata &&
          fa3_metadata.fa3_scheduler_metadata.defined()) {
        CHECK_EQ(fa3_metadata.fa3_scheduler_metadata.numel(),
                 fa3_scheduler_metadata_numel(batch_size))
            << "FA3 prefill scheduler metadata shape changed within one "
               "forward";
        scheduler_metadata = fa3_metadata.fa3_scheduler_metadata;
      }
      if (!scheduler_metadata.defined()) {
        scheduler_metadata = xllm::kernel::musa::fa3_prefill_scheduler_metadata(
            query.device(),
            batch_size,
            static_cast<int32_t>(num_heads_),
            static_cast<int32_t>(num_kv_heads_),
            static_cast<int32_t>(head_size_),
            static_cast<int32_t>(head_size_),
            static_cast<int32_t>(attn_metadata.max_query_len),
            static_cast<int32_t>(attn_metadata.max_seq_len),
            static_cast<int32_t>(sliding_window_),
            /*window_size_right=*/0,
            cu_seqlens_q,
            cu_seqlens_k_new,
            seqused_k,
            k_cache.scalar_type());
        if (fa3_metadata.share_fa3_scheduler_metadata) {
          fa3_metadata.fa3_scheduler_metadata = scheduler_metadata;
        }
      }

      torch::Tensor lse_tensor;
      if (output_lse.has_value() && output_lse->defined()) {
        lse_tensor = *output_lse;
      } else {
        const int64_t required = num_heads_ * query.size(0);
        const auto lse_options = torch::TensorOptions()
                                     .dtype(torch::kFloat32)
                                     .device(query.device());
        const bool need_realloc =
            !prefill_lse_buf_.defined() ||
            prefill_lse_buf_.dtype() != lse_options.dtype() ||
            prefill_lse_buf_.device() != lse_options.device() ||
            prefill_lse_buf_.numel() < required;
        if (need_realloc) {
          prefill_lse_buf_ = torch::empty({required}, lse_options);
        }
        lse_tensor = prefill_lse_buf_.narrow(0, 0, required)
                         .view({num_heads_, query.size(0)});
      }

      // FP8 conversion handles the original projection strides in one pass.
      torch::Tensor query_for_fa3 =
          k_cache.scalar_type() == torch::kFloat8_e4m3fn ? query
                                                         : query.contiguous();
      xllm::kernel::musa::fa3_prefill_paged(
          query_for_fa3,
          k_cache,
          v_cache,
          cu_seqlens_q,
          cu_seqlens_k_new,
          seqused_k,
          attn_metadata.block_table,
          scheduler_metadata,
          /*max_seqlen_q=*/attn_metadata.max_query_len,
          /*window_left=*/sliding_window_,
          /*window_right=*/0,
          scale_,
          output,
          lse_tensor);
      if (output_lse.has_value()) {
        *output_lse = lse_tensor;
      }
      return;
    }

    const int64_t total_q = query.size(0);
    torch::Tensor lse_tensor;
    if (output_lse.has_value() && output_lse->defined()) {
      lse_tensor = *output_lse;
    } else {
      const int64_t required = num_heads_ * total_q;
      const auto lse_options =
          torch::TensorOptions().dtype(torch::kFloat32).device(query.device());
      const bool need_realloc =
          !prefill_lse_buf_.defined() ||
          prefill_lse_buf_.dtype() != lse_options.dtype() ||
          prefill_lse_buf_.device() != lse_options.device() ||
          prefill_lse_buf_.numel() < required;
      if (need_realloc) {
        prefill_lse_buf_ = torch::empty({required}, lse_options);
      }
      lse_tensor =
          prefill_lse_buf_.narrow(0, 0, required).view({num_heads_, total_q});
    }

    torch::Tensor query_contiguous = query.contiguous();
    torch::Tensor key_contiguous = key.contiguous();
    torch::Tensor value_contiguous = value.contiguous();
    torch::Tensor q_cu_seq_lens = attn_metadata.q_cu_seq_lens.contiguous();
    torch::Tensor kv_cu_seq_lens = attn_metadata.kv_cu_seq_lens.contiguous();
    xllm::kernel::musa::fa3_prefill(
        query_contiguous,
        key_contiguous,
        value_contiguous,
        q_cu_seq_lens,
        kv_cu_seq_lens,
        /*max_seqlen_q=*/attn_metadata.max_query_len,
        /*max_seqlen_k=*/attn_metadata.max_seq_len,
        /*window_left=*/-1,
        /*window_right=*/-1,
        scale_,
        output,
        lse_tensor);
    if (output_lse.has_value()) {
      *output_lse = lse_tensor;
    }
    return;
  }

  if (use_custom_mask) {
    auto [result, _] =
        run_eager_causal_padded_attention(query,
                                          key,
                                          value,
                                          attn_metadata.attn_mask,
                                          scale_,
                                          num_heads_,
                                          num_kv_heads_,
                                          head_size_);
    output = result;
    return;
  }

  std::string backend = xllm::kernel::musa::determine_attention_backend(
      /*pos_encoding_mode=*/0,
      /*use_fp16_qk_reduction=*/false,
      use_custom_mask);

  if (attn_metadata.enable_cuda_graph) {
    CHECK(attn_metadata.plan_info->plan_info.defined())
        << "plan_info plan_info should not be null when enable_cuda_graph is "
           "true";
    VLOG(kGraphExecutorLogVerboseLevel)
        << "no need to update plan_info for CUDA graph";
  } else {
    musa::flashinfer::update_prefill_plan_info(attn_metadata.plan_info,
                                               backend,
                                               attn_metadata,
                                               query.scalar_type(),
                                               key.scalar_type(),
                                               output.scalar_type(),
                                               head_size_,
                                               head_size_,
                                               num_heads_,
                                               num_kv_heads_,
                                               attn_metadata.enable_cuda_graph);
  }

  xllm::kernel::musa::batch_prefill(attn_metadata.plan_info->uri,
                                    attn_metadata.plan_info->plan_info,
                                    float_workspace_buffer_,
                                    int_workspace_buffer_,
                                    page_locked_int_workspace_buffer_,
                                    query,
                                    key,
                                    value,
                                    attn_metadata.q_cu_seq_lens,
                                    attn_metadata.kv_cu_seq_lens,
                                    sliding_window_,
                                    scale_,
                                    output,
                                    output_lse);
}

void FlashInferAttentionImpl::chunked_prefill_forward(
    const AttentionMetadata& attn_metadata,
    torch::Tensor& query,
    const torch::Tensor& key,
    torch::Tensor& output,
    std::optional<torch::Tensor>& output_lse,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache) {
  // Graph capture plans expanded spec-verify as batch_decode (exports "run").
  // batch_chunked_prefill looks up "paged_run" on the same URI and fatals.
  if (attn_metadata.plan_info &&
      (attn_metadata.plan_info->uri.find("batch_decode") != std::string::npos ||
       attn_metadata.is_spec_verify)) {
    decoder_forward(
        attn_metadata, query, key, output, output_lse, k_cache, v_cache);
    return;
  }
  CHECK_EQ(query.scalar_type(), torch::kBFloat16)
      << "MUSA FA3 chunked prefill requires bf16 query";
  CHECK(k_cache.defined() && v_cache.defined())
      << "MUSA FA3 chunked prefill requires paged KV cache";
  CHECK(attn_metadata.block_table.defined())
      << "MUSA FA3 chunked prefill requires block_table";
  CHECK(attn_metadata.kv_seq_lens.defined())
      << "MUSA FA3 chunked prefill requires kv_seq_lens";
  CHECK(attn_metadata.q_cu_seq_lens.defined() &&
        attn_metadata.kv_cu_seq_lens.defined())
      << "MUSA FA3 chunked prefill requires cumulative sequence lengths";

  if (!output_lse.has_value() && split_short_qwen4_prefill(attn_metadata,
                                                           query,
                                                           k_cache,
                                                           v_cache,
                                                           sliding_window_,
                                                           scale_,
                                                           output)) {
    return;
  }
  torch::Tensor seqused_k = attn_metadata.kv_seq_lens;
  if (seqused_k.scalar_type() != torch::kInt32) {
    seqused_k = seqused_k.to(torch::kInt32);
  }
  seqused_k = seqused_k.contiguous();
  const torch::Tensor cu_seqlens_q = attn_metadata.q_cu_seq_lens.contiguous();
  const torch::Tensor cu_seqlens_k_new =
      attn_metadata.kv_cu_seq_lens.contiguous();
  const int32_t batch_size =
      static_cast<int32_t>(attn_metadata.block_table.size(0));
  const Fa3AttentionMetadata& fa3_metadata = attn_metadata.fa3_metadata;
  torch::Tensor scheduler_metadata;
  if (fa3_metadata.share_fa3_scheduler_metadata &&
      fa3_metadata.fa3_scheduler_metadata.defined() &&
      fa3_metadata.fa3_scheduler_metadata.device() == query.device() &&
      fa3_metadata.fa3_scheduler_metadata.numel() ==
          fa3_scheduler_metadata_numel(batch_size)) {
    scheduler_metadata = fa3_metadata.fa3_scheduler_metadata;
  }
  if (!scheduler_metadata.defined()) {
    // For an in-graph continuation, use the same static K capacity as
    // paged FA3 forward for its host split heuristic. Device seqused_k,
    // built inside each replay, remains the sole live history length.
    int32_t scheduler_k = static_cast<int32_t>(attn_metadata.max_seq_len);
    if (use_qwen4_continuation_capture(attn_metadata,
                                       query,
                                       k_cache,
                                       v_cache,
                                       num_heads_,
                                       num_kv_heads_,
                                       head_size_,
                                       sliding_window_)) {
      scheduler_k =
          static_cast<int32_t>(attn_metadata.block_table.size(1) * 64);
      LOG_FIRST_N(INFO, 2) << "[QWEN4_CAPTURE_PAGED_FA3] q=2048 capacity="
                           << scheduler_k
                           << " initial_kv=" << attn_metadata.max_seq_len;
    }
    scheduler_metadata = xllm::kernel::musa::fa3_prefill_scheduler_metadata(
        query.device(),
        batch_size,
        static_cast<int32_t>(num_heads_),
        static_cast<int32_t>(num_kv_heads_),
        static_cast<int32_t>(head_size_),
        static_cast<int32_t>(head_size_),
        static_cast<int32_t>(attn_metadata.max_query_len),
        scheduler_k,
        static_cast<int32_t>(sliding_window_),
        /*window_size_right=*/0,
        cu_seqlens_q,
        cu_seqlens_k_new,
        seqused_k,
        k_cache.scalar_type());
    if (fa3_metadata.share_fa3_scheduler_metadata) {
      fa3_metadata.fa3_scheduler_metadata = scheduler_metadata;
    }
  }

  torch::Tensor lse_tensor;
  if (output_lse.has_value() && output_lse->defined()) {
    lse_tensor = *output_lse;
  } else {
    const int64_t required = num_heads_ * query.size(0);
    const auto lse_options =
        torch::TensorOptions().dtype(torch::kFloat32).device(query.device());
    if (!prefill_lse_buf_.defined() || prefill_lse_buf_.numel() < required ||
        prefill_lse_buf_.device() != query.device()) {
      prefill_lse_buf_ = torch::empty({required}, lse_options);
    }
    lse_tensor = prefill_lse_buf_.narrow(0, 0, required)
                     .view({num_heads_, query.size(0)});
  }
  torch::Tensor query_for_fa3 = k_cache.scalar_type() == torch::kFloat8_e4m3fn
                                    ? query
                                    : query.contiguous();
  xllm::kernel::musa::fa3_prefill_paged(query_for_fa3,
                                        k_cache,
                                        v_cache,
                                        cu_seqlens_q,
                                        cu_seqlens_k_new,
                                        seqused_k,
                                        attn_metadata.block_table,
                                        scheduler_metadata,
                                        attn_metadata.max_query_len,
                                        sliding_window_,
                                        /*window_right=*/0,
                                        scale_,
                                        output,
                                        lse_tensor);
  if (output_lse.has_value()) {
    *output_lse = lse_tensor;
  }
}

struct PackedVerifyLaunch {
  // AttentionMetadata is freed after each forward and the next make_shared
  // can reuse that address. Key the block-table tensor actually packed.
  const void* block_table_impl = nullptr;
  const void* block_table_data = nullptr;
  int64_t block_rows = 0;
  int64_t block_stride = 0;
  std::vector<int32_t> kv_seq_lens_vec;
  bool active = false;
  int64_t batch_size = 0;
  int32_t max_seqlen_q = 1;
  torch::Tensor seqused_k;
  torch::Tensor cu_seqlens_q;
  torch::Tensor page_table;
};

thread_local PackedVerifyLaunch packed_verify_launch;

bool packed_verify_launch_matches(const torch::Tensor& page_table,
                                  const std::vector<int32_t>& kv_seq_lens_vec) {
  return page_table.defined() && page_table.dim() == 2 &&
         packed_verify_launch.block_table_impl ==
             static_cast<const void*>(page_table.getIntrusivePtr().get()) &&
         packed_verify_launch.block_table_data == page_table.data_ptr() &&
         packed_verify_launch.block_rows == page_table.size(0) &&
         packed_verify_launch.block_stride == page_table.size(1) &&
         packed_verify_launch.kv_seq_lens_vec == kv_seq_lens_vec;
}

void remember_packed_verify_launch(const torch::Tensor& page_table,
                                   const std::vector<int32_t>& kv_seq_lens_vec,
                                   bool active) {
  packed_verify_launch.block_table_impl =
      static_cast<const void*>(page_table.getIntrusivePtr().get());
  packed_verify_launch.block_table_data = page_table.data_ptr();
  packed_verify_launch.block_rows = page_table.size(0);
  packed_verify_launch.block_stride =
      page_table.dim() == 2 ? page_table.size(1) : 0;
  packed_verify_launch.kv_seq_lens_vec = kv_seq_lens_vec;
  packed_verify_launch.active = active;
}

void pack_expanded_verify_rows(const AttentionMetadata& metadata,
                               int64_t& batch_size,
                               torch::Tensor& seqused_k,
                               torch::Tensor& page_table,
                               torch::Tensor& cu_seqlens_q,
                               int32_t& max_seqlen_q) {
  const std::vector<int32_t>& kv_seq_lens_vec = metadata.kv_seq_lens_vec;
  if (packed_verify_launch_matches(page_table, kv_seq_lens_vec)) {
    if (!packed_verify_launch.active) {
      return;
    }
    batch_size = packed_verify_launch.batch_size;
    seqused_k = packed_verify_launch.seqused_k;
    page_table = packed_verify_launch.page_table;
    cu_seqlens_q = packed_verify_launch.cu_seqlens_q;
    max_seqlen_q = packed_verify_launch.max_seqlen_q;
    return;
  }

  std::vector<int32_t> kv_lengths =
      per_row_kv_lengths(kv_seq_lens_vec, batch_size);
  if (static_cast<int64_t>(kv_lengths.size()) != batch_size) {
    const torch::Tensor kv_cpu = seqused_k.to(torch::kCPU).contiguous();
    const int32_t* kv_data = kv_cpu.data_ptr<int32_t>();
    kv_lengths.assign(kv_data, kv_data + kv_cpu.numel());
  }
  VerifyRowGroups groups;
  if (!take_prepared_verify_groups(batch_size, kv_lengths, groups)) {
    torch::Tensor table_cpu =
        contiguous_int_block_table(page_table.to(torch::kCPU));
    if (!table_cpu.defined() || table_cpu.dim() != 2 ||
        table_cpu.size(0) != batch_size || table_cpu.size(1) <= 0 ||
        !group_verify_rows(kv_lengths,
                           table_cpu.data_ptr<int32_t>(),
                           batch_size,
                           table_cpu.size(1),
                           groups)) {
      remember_packed_verify_launch(page_table, kv_seq_lens_vec, false);
      return;
    }
  }

  const torch::Device device = seqused_k.device();
  const torch::TensorOptions host_int =
      torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
  torch::Tensor host_kv = torch::empty(
      {static_cast<int64_t>(groups.kv_lengths.size())}, host_int);
  std::memcpy(host_kv.data_ptr<int32_t>(),
              groups.kv_lengths.data(),
              groups.kv_lengths.size() * sizeof(int32_t));
  packed_verify_launch.seqused_k = host_kv.to(device);
  std::vector<int32_t> cu_seqlens;
  cu_seqlens.reserve(groups.widths.size() + 1);
  cu_seqlens.push_back(0);
  for (int32_t width : groups.widths) {
    cu_seqlens.push_back(cu_seqlens.back() + width);
  }
  torch::Tensor host_cu = torch::empty(
      {static_cast<int64_t>(cu_seqlens.size())}, host_int);
  std::memcpy(host_cu.data_ptr<int32_t>(),
              cu_seqlens.data(),
              cu_seqlens.size() * sizeof(int32_t));
  packed_verify_launch.cu_seqlens_q = host_cu.to(device);
  torch::Tensor host_rows = torch::empty(
      {static_cast<int64_t>(groups.source_rows.size())},
      torch::TensorOptions().dtype(torch::kLong).device(torch::kCPU));
  std::memcpy(host_rows.data_ptr<int64_t>(),
              groups.source_rows.data(),
              groups.source_rows.size() * sizeof(int64_t));
  const torch::Tensor source_rows = host_rows.to(device);
  packed_verify_launch.page_table =
      page_table.index_select(/*dim=*/0, source_rows);
  packed_verify_launch.max_seqlen_q = groups.max_width;
  packed_verify_launch.batch_size = packed_verify_launch.seqused_k.size(0);
  remember_packed_verify_launch(page_table, kv_seq_lens_vec, true);

  batch_size = packed_verify_launch.batch_size;
  seqused_k = packed_verify_launch.seqused_k;
  page_table = packed_verify_launch.page_table;
  cu_seqlens_q = packed_verify_launch.cu_seqlens_q;
  max_seqlen_q = packed_verify_launch.max_seqlen_q;
}

void FlashInferAttentionImpl::decoder_forward(
    const AttentionMetadata& attn_metadata,
    torch::Tensor& query,
    const torch::Tensor& key,
    torch::Tensor& output,
    std::optional<torch::Tensor>& output_lse,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache) {
  std::optional<AttentionMetadata> expanded_decode_meta;
  if (use_expanded_spec_decode_attention(attn_metadata)) {
    expanded_decode_meta = build_expanded_decode_metadata(attn_metadata);
  }
  const AttentionMetadata& decode_attn =
      expanded_decode_meta.has_value() ? *expanded_decode_meta : attn_metadata;
  // Keep FA3 scheduler sharing on the original metadata so layer-to-layer
  // reuse still works when decode_attn is an expanded copy.
  const Fa3AttentionMetadata& fa3_metadata = attn_metadata.fa3_metadata;
  // Match the graph executor default while allowing an explicit FA3 override.
  {
    static const int32_t fa3_setting = [] {
      const char* decode_env = std::getenv("XLLM_USE_FA3_DECODE");
      if (decode_env != nullptr) {
        return std::string(decode_env) == "1" ? int32_t{1} : int32_t{0};
      }
      const char* env = std::getenv("XLLM_USE_FA3");
      if (env == nullptr) {
        return int32_t{-1};
      }
      return std::string(env) == "1" ? int32_t{1} : int32_t{0};
    }();
    const int64_t gqa_ratio =
        num_kv_heads_ > 0 ? num_heads_ / num_kv_heads_ : 0;
    const bool fa3_shape_supported =
        query.scalar_type() == torch::kBFloat16 &&
        is_fa3_shape_supported(head_size_, num_heads_, num_kv_heads_);
    // Match prefill: default FA3 decode for supported shapes (GQA 6/8 + hd256 +
    // bf16).
    const bool default_to_fa3 = fa3_shape_supported;
    const bool use_fa3 = fa3_setting < 0 ? default_to_fa3 : fa3_setting == 1;
    if (use_fa3 && fa3_shape_supported) {
      CHECK(decode_attn.block_table.defined())
          << "FA3 decode requires block_table (rectangular page_table)";
      int64_t batch_size = decode_attn.block_table.size(0);

      // seqused_k = per-seq kv length (NOT cumulative). attn_metadata
      // already keeps it under `kv_seq_lens`; if undefined fall back to
      // torch::diff of the cumulative form.
      torch::Tensor seqused_k = decode_attn.kv_seq_lens;
      if (!seqused_k.defined() || seqused_k.numel() == 0) {
        CHECK(decode_attn.kv_cu_seq_lens.defined())
            << "FA3 decode requires kv_seq_lens or kv_cu_seq_lens";
        seqused_k = torch::diff(decode_attn.kv_cu_seq_lens).to(torch::kInt32);
      } else if (seqused_k.scalar_type() != torch::kInt32) {
        seqused_k = seqused_k.to(torch::kInt32);
      }
      seqused_k = seqused_k.contiguous();

      // page_table: native rectangular block_table built by the input builder
      // from allocated KV blocks. Unused slots are
      // -1; graph mode reuses persistent_block_tables_ updated each step.
      torch::Tensor page_table = decode_attn.block_table;

      // Use the exact host-side KV length for scheduler partitioning.
      const int32_t max_seqlen_k =
          static_cast<int32_t>(decode_attn.max_seq_len);
      int32_t max_seqlen_q =
          static_cast<int32_t>(std::max<int64_t>(decode_attn.max_query_len, 1));
      CHECK_GT(max_seqlen_k, 0)
          << "FA3 decode requires attn_metadata.max_seq_len > 0";
      torch::Tensor cu_seqlens_q =
          decode_attn.qo_indptr.has_value() && decode_attn.qo_indptr->defined()
              ? *decode_attn.qo_indptr
              : decode_attn.q_cu_seq_lens;
      if (!attn_metadata.enable_cuda_graph && max_seqlen_q == 1 &&
          batch_size > 1) {
        pack_expanded_verify_rows(attn_metadata,
                                  batch_size,
                                  seqused_k,
                                  page_table,
                                  cu_seqlens_q,
                                  max_seqlen_q);
      }

      // Qwen hybrid explicitly scopes this cache to one model forward. Other
      // models retain per-layer generation so shared graph-capture metadata
      // cannot accidentally keep scheduler values from a previous step.
      torch::Tensor scheduler_metadata;
      if (fa3_metadata.share_fa3_scheduler_metadata &&
          fa3_metadata.fa3_scheduler_metadata.defined() &&
          fa3_metadata.fa3_scheduler_metadata.numel() ==
              fa3_scheduler_metadata_numel(static_cast<int32_t>(batch_size))) {
        scheduler_metadata = fa3_metadata.fa3_scheduler_metadata;
      }
      if (!scheduler_metadata.defined()) {
        scheduler_metadata = xllm::kernel::musa::fa3_decode_scheduler_metadata(
            query.device(),
            /*batch_size=*/static_cast<int32_t>(batch_size),
            /*num_heads_q=*/static_cast<int32_t>(num_heads_),
            /*num_heads_kv=*/static_cast<int32_t>(num_kv_heads_),
            /*head_dim_qk=*/static_cast<int32_t>(head_size_),
            /*head_dim_vo=*/static_cast<int32_t>(head_size_),
            /*max_seqlen_q=*/max_seqlen_q,
            /*max_seqlen_k=*/max_seqlen_k,
            /*window_size_left=*/static_cast<int32_t>(sliding_window_),
            /*window_size_right=*/0,
            /*cu_seqlens_q=*/cu_seqlens_q,
            /*seqused_k=*/seqused_k,
            /*kv_dtype=*/k_cache.scalar_type());
        if (fa3_metadata.share_fa3_scheduler_metadata) {
          fa3_metadata.fa3_scheduler_metadata = scheduler_metadata;
        }
      }

      // Keep the FA3 LSE address stable across graph capture and replay.
      const int64_t total_q = query.size(0);
      torch::Tensor lse_tensor;
      if (output_lse.has_value() && output_lse->defined()) {
        lse_tensor = *output_lse;
      } else {
        const int64_t required = num_heads_ * total_q;
        const auto lse_options = torch::TensorOptions()
                                     .dtype(torch::kFloat32)
                                     .device(query.device());
        const bool need_realloc =
            !decode_lse_buf_.defined() ||
            decode_lse_buf_.dtype() != lse_options.dtype() ||
            decode_lse_buf_.device() != lse_options.device() ||
            decode_lse_buf_.numel() < required;
        if (need_realloc) {
          constexpr int64_t kDefaultMaxGraphBatchSize = 256;
          decode_lse_buf_ = torch::empty(
              {std::max(required, kDefaultMaxGraphBatchSize * num_heads_)},
              lse_options);
        }
        lse_tensor =
            decode_lse_buf_.narrow(0, 0, required).view({num_heads_, total_q});
      }

      xllm::kernel::musa::fa3_decode(
          query,
          k_cache,
          v_cache,
          cu_seqlens_q,
          seqused_k,
          page_table,
          scheduler_metadata,
          /*max_seqlen_q=*/max_seqlen_q,
          /*window_left=*/static_cast<int64_t>(sliding_window_),
          /*window_right=*/0,
          scale_,
          output,
          lse_tensor);
      if (output_lse.has_value()) {
        *output_lse = lse_tensor;
      }
      return;
    }
  }

  // Get block_size from k_cache if defined and has proper dimensions,
  // otherwise use a default value (for prefill without KV cache, e.g., LongCat)
  int64_t block_size = 1;
  if (k_cache.defined() && k_cache.dim() >= 2) {
    block_size = k_cache.size(1);
  }

  // NOTE: we only support "fa2" backend for BatchPrefillWithPagedKvcacheKernel
  // for flashinfer v0.6.2, because it would cause performance degradation if
  // using "fa3" backend.
  std::string backend = "fa2";

  if (decode_attn.enable_cuda_graph) {
    CHECK(decode_attn.plan_info->plan_info.defined())
        << "plan_info plan_info should not be null when enable_cuda_graph is "
           "true";
    VLOG(kGraphExecutorLogVerboseLevel)
        << "no need to update plan_info for CUDA graph";
  } else {
    musa::flashinfer::update_decode_plan_info(decode_attn.plan_info,
                                              backend,
                                              decode_attn,
                                              query.scalar_type(),
                                              key.scalar_type(),
                                              output.scalar_type(),
                                              head_size_,
                                              head_size_,
                                              num_heads_,
                                              num_kv_heads_,
                                              block_size,
                                              sliding_window_,
                                              decode_attn.enable_cuda_graph,
                                              decode_use_tensor_core_);
  }

  xllm::kernel::musa::batch_decode(
      decode_attn.plan_info->uri,
      decode_attn.plan_info->plan_info,
      float_workspace_buffer_,
      int_workspace_buffer_,
      page_locked_int_workspace_buffer_,
      query,
      k_cache,
      v_cache,
      decode_attn.paged_kv_indptr,
      decode_attn.paged_kv_indices,
      decode_attn.paged_kv_last_page_len,
      sliding_window_,
      scale_,
      output,
      output_lse,
      decode_use_tensor_core_,
      decode_attn.qo_indptr,
      decode_attn.fa3_metadata.paged_kv_indptr_host,
      decode_attn.fa3_metadata.paged_kv_indices_host,
      decode_attn.fa3_metadata.paged_kv_last_page_len_host);
}

}  // namespace layer
}  // namespace xllm
