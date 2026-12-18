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

#include "dsa_metadata_builder.h"

#include <algorithm>
#include <cstring>

#include "attention_metadata.h"
#include "attention_metadata_builder.h"
#include "dsa_metadata.h"
#include "framework/model/model_input_params.h"

namespace xllm::layer {

namespace {

torch::Device infer_metadata_device(const ModelInputParams& params,
                                    const torch::Tensor& positions) {
  if (positions.defined()) {
    return positions.device();
  }
  if (params.attention.device.kv_seq_lens.defined()) {
    return params.attention.device.kv_seq_lens.device();
  }
  if (params.attention.device.q_seq_lens.defined()) {
    return params.attention.device.q_seq_lens.device();
  }
  if (params.attention.device.new_cache_slots.defined()) {
    return params.attention.device.new_cache_slots.device();
  }
  if (params.attention.device.block_tables.defined()) {
    return params.attention.device.block_tables.device();
  }
  return torch::Device(torch::kCPU);
}

int64_t vector_max_or_zero(const std::vector<int32_t>& values) {
  if (values.empty()) {
    return 0;
  }
  return *std::max_element(values.begin(), values.end());
}

torch::Tensor pad_block_table(const torch::Tensor& block_table,
                              int32_t target_rows,
                              int32_t target_cols,
                              int32_t pad_value) {
  if (!block_table.defined() || block_table.dim() != 2 ||
      (block_table.size(0) >= target_rows &&
       block_table.size(1) >= target_cols)) {
    return block_table;
  }

  const int64_t rows = std::max<int64_t>(target_rows, block_table.size(0));
  const int64_t cols = std::max<int64_t>(target_cols, block_table.size(1));
  auto padded = torch::full({rows, cols}, pad_value, block_table.options());
  padded.slice(/*dim=*/0, /*start=*/0, /*end=*/block_table.size(0))
      .slice(/*dim=*/1, /*start=*/0, /*end=*/block_table.size(1))
      .copy_(block_table);
  return padded;
}

}  // namespace

AttentionMetadata DSAMetadataBuilder::build(
    const ModelInputParams& params,
    const torch::Tensor& positions,
    const torch::Tensor& dsa_cos_sin,
    const std::vector<std::vector<DSACacheInfo>>& caches_info,
    const std::vector<DSAGroupInfo>& group_infos) {
  // 1. Build base AttentionMetadata (q_cu_seq_lens, block_table, etc.)
  AttentionMetadata attn_metadata =
      AttentionMetadataBuilder::build(params,
                                      /*enable_mla=*/false,
                                      /*attn_mask=*/{},
                                      infer_metadata_device(params, positions));

  // 2. Build DSA-specific fields
  auto dsa_metadata = std::make_shared<DSAMetadata>();
  build_dsa_fields(
      params, positions, dsa_cos_sin, caches_info, group_infos, *dsa_metadata);

  if (attn_metadata.mrope_cos.defined() && !dsa_metadata->cos_table.defined()) {
    dsa_metadata->cos_table = attn_metadata.mrope_cos;
  }
  if (attn_metadata.mrope_sin.defined() && !dsa_metadata->sin_table.defined()) {
    dsa_metadata->sin_table = attn_metadata.mrope_sin;
  }

  attn_metadata.dsa_metadata = std::move(dsa_metadata);

  return attn_metadata;
}

void DSAMetadataBuilder::build_dsa_fields(
    const ModelInputParams& params,
    const torch::Tensor& positions,
    const torch::Tensor& dsa_cos_sin,
    const std::vector<std::vector<DSACacheInfo>>& caches_info,
    const std::vector<DSAGroupInfo>& group_infos,
    DSAMetadata& dsa) {
  const int32_t batch_size =
      static_cast<int32_t>(params.attention.host.kv_seq_lens.size());
  std::vector<int32_t> q_lens_vec;
  q_lens_vec.reserve(batch_size);

  dsa.input_positions = positions;
  const bool is_acl_graph = params.enable_graph;
  dsa.is_acl_graph = is_acl_graph;
  if (static_cast<int32_t>(params.attention.host.q_seq_lens.size()) ==
      batch_size) {
    q_lens_vec.assign(params.attention.host.q_seq_lens.begin(),
                      params.attention.host.q_seq_lens.end());
  } else if (params.meta.batch_forward_type.no_decode()) {
    q_lens_vec.assign(params.attention.host.kv_seq_lens.begin(),
                      params.attention.host.kv_seq_lens.end());
  } else {
    q_lens_vec.assign(batch_size, 1);
  }

  build_seq_lengths(params, q_lens_vec, dsa);

  // Keep base RoPE tables in metadata. Per-forward cos/sin slices are
  // calculated in DeepseekV4ModelImpl::forward to align with MindIE timing.
  if (dsa_cos_sin.defined()) {
    auto cos_sin_chunks = dsa_cos_sin.chunk(/*chunks=*/2, /*dim=*/-1);
    dsa.cos_table = cos_sin_chunks[0].contiguous();
    dsa.sin_table = cos_sin_chunks[1].contiguous();
  }

  if (positions.defined()) {
    build_positions(params.attention.host.kv_seq_lens, q_lens_vec, dsa);
  }

  // --- Block tables / slots expansion ---
  if (params.host_block_tables.contains(BlockType::SWA) &&
      !caches_info.empty()) {
    const int64_t required_rows =
        is_acl_graph ? params.meta.actual_num_sequences : batch_size;
    for (const DSAGroupInfo& group_info : group_infos) {
      const BlockType block_type = dsa_cache_block_type(group_info.type);
      const torch::Tensor* table = params.host_block_tables.find(block_type);
      CHECK(table != nullptr && table->defined() && table->dim() == 2)
          << "DSA logical block table missing or not 2D for BlockType="
          << static_cast<int32_t>(block_type);
      CHECK_GE(table->size(0), required_rows)
          << "DSA logical block table has fewer rows than the request batch";
      for (int64_t row = table->size(0); row < batch_size; ++row) {
        CHECK_EQ(params.attention.host.kv_seq_lens[row], 0)
            << "Missing DSA block table rows must be graph padding";
        CHECK_EQ(q_lens_vec[row], 0)
            << "Missing DSA block table rows must not produce cache writes";
      }
    }
    CHECK_EQ(batch_size,
             static_cast<int32_t>(params.attention.host.kv_seq_lens.size()))
        << "DSAMetadataBuilder: batch_size mismatch with kv_seq_lens_vec size.";
    const int32_t group_count = static_cast<int32_t>(group_infos.size());
    int32_t graph_block_table_capacity_cols = 0;
    if (is_acl_graph && params.attention.device.block_tables.defined() &&
        params.attention.device.block_tables.dim() == 2) {
      graph_block_table_capacity_cols =
          static_cast<int32_t>(params.attention.device.block_tables.size(1));
    }
    if (is_acl_graph && graph_block_table_capacity_cols > 0) {
      for (const DSAGroupInfo& group_info : group_infos) {
        const BlockType block_type = dsa_cache_block_type(group_info.type);
        const torch::Tensor& block_table =
            params.host_block_tables.at(block_type);
        CHECK_LE(block_table.size(1), graph_block_table_capacity_cols)
            << "DSAMetadataBuilder: ACL graph typed block table exceeds "
            << "bucket column capacity: block_type="
            << static_cast<int32_t>(block_type)
            << ", required_cols=" << block_table.size(1)
            << ", capacity_cols=" << graph_block_table_capacity_cols;
      }
    }
    const int32_t n_layers = static_cast<int32_t>(caches_info.size());
    const auto& ctx_lens = params.attention.host.kv_seq_lens;
    const int64_t graph_slot_capacity =
        is_acl_graph && positions.defined() ? positions.numel() : 0;
    std::vector<torch::Tensor> proc_slots(group_count);
    std::vector<torch::Tensor> proc_bt(group_count);
    for (int32_t m = 0; m < group_count; ++m) {
      const auto& group = group_infos[m];
      const auto& raw_table =
          params.host_block_tables.at(dsa_cache_block_type(group.type));
      switch (group.type) {
        case DSACacheType::TOKEN:
          process_token_group(raw_table,
                              group.ratio,
                              group.physical_dim,
                              ctx_lens,
                              q_lens_vec,
                              batch_size,
                              graph_slot_capacity,
                              graph_block_table_capacity_cols,
                              proc_bt[m],
                              proc_slots[m]);
          break;
        case DSACacheType::SLIDING_WINDOW:
          process_swa_group(raw_table,
                            group.physical_dim,
                            ctx_lens,
                            q_lens_vec,
                            params.attention.host.new_cache_slots,
                            batch_size,
                            graph_slot_capacity,
                            graph_block_table_capacity_cols,
                            proc_bt[m],
                            proc_slots[m]);
          break;
      }
    }

    // Keep expanded metadata on host. DeepSeek V4 packs these small tensors
    // into one contiguous transfer for both graph and non-graph NPU forwards.

    // Step 3: expand by layer using group_id
    dsa.block_tables.resize(n_layers);
    dsa.slot_mappings.resize(n_layers);
    for (int32_t lid = 0; lid < n_layers; ++lid) {
      const auto& lci = caches_info[lid];
      dsa.block_tables[lid].resize(lci.size());
      dsa.slot_mappings[lid].resize(lci.size());
      for (size_t ci = 0; ci < lci.size(); ++ci) {
        int32_t gid = lci[ci].group_id;
        if (gid < group_count) {
          dsa.block_tables[lid][ci] = proc_bt[gid];
          dsa.slot_mappings[lid][ci] = proc_slots[gid];
        }
      }
    }
  }

  // Attach cache spec pointer
  dsa.caches_info = &caches_info;
}

void DSAMetadataBuilder::process_token_group(
    const torch::Tensor& raw_bt,
    int32_t ratio,
    int32_t physical_dim,
    const std::vector<int32_t>& ctx_lens,
    const std::vector<int32_t>& q_lens,
    int32_t batch_size,
    int64_t graph_slot_capacity,
    int32_t block_table_capacity_cols,
    torch::Tensor& out_bt,
    torch::Tensor& out_slots) {
  CHECK_EQ(static_cast<int32_t>(ctx_lens.size()), batch_size)
      << "process_token_group requires ctx_lens.size == batch_size, got "
      << ctx_lens.size() << " vs " << batch_size;
  CHECK_EQ(static_cast<int32_t>(q_lens.size()), batch_size)
      << "process_token_group requires q_lens.size == batch_size, got "
      << q_lens.size() << " vs " << batch_size;
  CHECK_GT(ratio, 0) << "process_token_group requires ratio > 0, got " << ratio;
  CHECK_GT(physical_dim, 0)
      << "process_token_group requires physical_dim > 0, got " << physical_dim;
  CHECK_EQ(raw_bt.dim(), 2)
      << "process_token_group requires raw_bt dim == 2, got " << raw_bt.dim();

  // Token caches commit one row only when a sequence crosses a compression
  // boundary. Count rows per sequence so multi-batch padding/dummy rows do not
  // become cache writes.
  int64_t committed_rows = 0;
  for (int32_t seq = 0; seq < batch_size; ++seq) {
    const int64_t ctx_len = static_cast<int64_t>(ctx_lens[seq]);
    const int64_t q_len =
        std::clamp<int64_t>(static_cast<int64_t>(q_lens[seq]), 0, ctx_len);
    const int64_t prev_ctx_len = ctx_len - q_len;
    committed_rows += ctx_len / ratio - prev_ctx_len / ratio;
  }

  // Token caches write only the compressed rows produced by the current
  // forward step. Padded RoPE/compressor rows must not become cache writes.
  const int64_t out_slot_rows =
      graph_slot_capacity > 0
          ? std::max<int64_t>(graph_slot_capacity, committed_rows)
          : committed_rows;
  auto out_slots_tensor = torch::full({out_slot_rows}, -1, raw_bt.options());
  auto out_slots_acc = out_slots_tensor.accessor<int32_t, 1>();
  auto raw_bt_acc = raw_bt.accessor<int32_t, 2>();
  const int64_t semantic_cols = raw_bt.size(1);
  const int64_t physical_dim_i64 = static_cast<int64_t>(physical_dim);

  auto slot_for_compressed_index = [&](int32_t seq,
                                       int64_t compressed_idx) -> int32_t {
    if (seq >= raw_bt.size(0) || semantic_cols <= 0) {
      return -1;
    }
    const int64_t block_idx = compressed_idx / physical_dim_i64;
    if (block_idx >= semantic_cols) {
      return -1;
    }
    const int32_t block_id = raw_bt_acc[seq][block_idx];
    if (block_id < 0) {
      return -1;
    }
    const int64_t block_offset = compressed_idx % physical_dim_i64;
    return static_cast<int32_t>(
        static_cast<int64_t>(block_id) * physical_dim_i64 + block_offset);
  };

  int64_t write_idx = 0;
  for (int32_t seq = 0; seq < batch_size; ++seq) {
    const int64_t ctx_len = static_cast<int64_t>(ctx_lens[seq]);
    const int64_t q_len =
        std::clamp<int64_t>(static_cast<int64_t>(q_lens[seq]), 0, ctx_len);
    const int64_t prev_ctx_len = ctx_len - q_len;
    const int64_t prev_committed = prev_ctx_len / ratio;
    const int64_t committed = ctx_len / ratio;
    const int64_t new_committed = committed - prev_committed;
    for (int64_t i = 0; i < new_committed; ++i) {
      out_slots_acc[write_idx++] =
          slot_for_compressed_index(seq, prev_committed + i);
    }
  }

  CHECK_EQ(write_idx, committed_rows);
  out_slots = out_slots_tensor;
  out_bt = graph_slot_capacity > 0
               ? pad_block_table(
                     raw_bt,
                     batch_size,
                     std::max<int32_t>(block_table_capacity_cols,
                                       static_cast<int32_t>(raw_bt.size(1))),
                     /*pad_value=*/-1)
               : raw_bt;
}

void DSAMetadataBuilder::process_swa_group(
    const torch::Tensor& raw_bt,
    int32_t block_size,
    const std::vector<int32_t>& ctx_lens,
    const std::vector<int32_t>& q_lens,
    const std::vector<int32_t>& new_cache_slots,
    int32_t batch_size,
    int64_t graph_slot_capacity,
    int32_t block_table_capacity_cols,
    torch::Tensor& out_bt,
    torch::Tensor& out_slots) {
  CHECK_EQ(static_cast<int32_t>(ctx_lens.size()), batch_size)
      << "process_swa_group requires ctx_lens.size == batch_size, got "
      << ctx_lens.size() << " vs " << batch_size;
  CHECK_EQ(static_cast<int32_t>(q_lens.size()), batch_size)
      << "process_swa_group requires q_lens.size == batch_size, got "
      << q_lens.size() << " vs " << batch_size;
  CHECK_GT(block_size, 0) << "process_swa_group requires block_size > 0, got "
                          << block_size;
  CHECK_EQ(raw_bt.dim(), 2)
      << "process_swa_group requires raw_bt dim == 2, got " << raw_bt.dim();

  int64_t query_total_tokens = 0;
  for (int32_t seq = 0; seq < batch_size; ++seq) {
    query_total_tokens += std::clamp<int64_t>(
        static_cast<int64_t>(q_lens[seq]), 0, ctx_lens[seq]);
  }

  // SWA cache writes only the tokens produced by the current forward step.
  // Do not reuse the full-context raw_slots prefix here: decode has one kv row,
  // and prefix slot 0 would incorrectly overwrite cache row 0.
  const int64_t out_slot_rows =
      graph_slot_capacity > 0
          ? std::max<int64_t>(graph_slot_capacity, query_total_tokens)
          : query_total_tokens;
  auto out_slots_tensor = torch::full({out_slot_rows}, -1, raw_bt.options());
  auto out_slots_acc = out_slots_tensor.accessor<int32_t, 1>();
  auto raw_bt_acc = raw_bt.accessor<int32_t, 2>();
  const int64_t semantic_cols = raw_bt.size(1);
  const int64_t storage_cols =
      graph_slot_capacity > 0 && block_table_capacity_cols > 0
          ? std::max<int64_t>(block_table_capacity_cols, raw_bt.size(1))
          : raw_bt.size(1);
  const int64_t block_size_i64 = static_cast<int64_t>(block_size);

  auto slot_for_position = [&](int32_t seq, int64_t pos) -> int32_t {
    if (semantic_cols <= 0) {
      return -1;
    }
    const int64_t block_idx = (pos / block_size_i64) % semantic_cols;
    const int32_t block_id = raw_bt_acc[seq][block_idx];
    if (block_id < 0) {
      return -1;
    }
    const int64_t block_offset = pos % block_size_i64;
    return static_cast<int32_t>(
        static_cast<int64_t>(block_id) * block_size_i64 + block_offset);
  };

  int64_t write_idx = 0;
  if (static_cast<int64_t>(new_cache_slots.size()) == query_total_tokens) {
    // Expanded block-parallel rows all report q_len=1 and the same kv_len, so
    // q_start cannot recover their distinct positions. The row builder already
    // resolved those positions through the SWA ring; preserve those slots.
    std::memcpy(out_slots_acc.data(),
                new_cache_slots.data(),
                query_total_tokens * sizeof(int32_t));
    write_idx = query_total_tokens;
  } else {
    for (int32_t seq = 0; seq < batch_size; ++seq) {
      const int64_t ctx_len = static_cast<int64_t>(ctx_lens[seq]);
      const int64_t q_len =
          std::clamp<int64_t>(static_cast<int64_t>(q_lens[seq]), 0, ctx_len);
      if (seq >= raw_bt.size(0)) {
        write_idx += q_len;
        continue;
      }
      const int64_t q_start = ctx_len - q_len;
      for (int64_t i = 0; i < q_len; ++i) {
        out_slots_acc[write_idx++] = slot_for_position(seq, q_start + i);
      }
    }
  }
  CHECK_EQ(write_idx, query_total_tokens)
      << "process_swa_group slot count mismatch";

  out_slots = out_slots_tensor;

  const int32_t current_cols = static_cast<int32_t>(semantic_cols);
  int32_t max_dst_len = 0;
  std::vector<int32_t> dst_lens(batch_size);
  for (int32_t s = 0; s < batch_size; ++s) {
    const int64_t ctx_len = std::max<int64_t>(ctx_lens[s], 0);
    dst_lens[s] = static_cast<int32_t>((ctx_len + block_size - 1) / block_size);
    max_dst_len = std::max(max_dst_len, dst_lens[s]);
  }
  max_dst_len = std::max(max_dst_len, current_cols);
  if (graph_slot_capacity > 0) {
    max_dst_len =
        std::max<int32_t>(max_dst_len, static_cast<int32_t>(storage_cols));
  }

  auto new_bt = torch::full({batch_size, max_dst_len}, -1, raw_bt.options());
  auto new_acc = new_bt.accessor<int32_t, 2>();
  auto old_acc = raw_bt.accessor<int32_t, 2>();

  for (int32_t s = 0; s < batch_size; ++s) {
    if (s >= raw_bt.size(0)) {
      continue;
    }
    const int32_t retained_cols = std::min(current_cols, dst_lens[s]);
    const int32_t start_col = dst_lens[s] - retained_cols;
    for (int32_t j = 0; j < retained_cols; ++j) {
      const int32_t logical_col = start_col + j;
      // Keep the read-side block table aligned with slot_for_position().
      const int32_t physical_col = logical_col % current_cols;
      new_acc[s][logical_col] = old_acc[s][physical_col];
    }
  }
  out_bt = new_bt;
}

void DSAMetadataBuilder::build_seq_lengths(
    const ModelInputParams& params,
    const std::vector<int32_t>& q_lens_vec,
    DSAMetadata& dsa_metadata) {
  const auto int_options = torch::TensorOptions()
                               .dtype(/*dtype=*/torch::kInt32)
                               .device(/*device=*/torch::kCPU);
  const auto kv_lens =
      torch::tensor(params.attention.host.kv_seq_lens, int_options);
  const auto q_lens = torch::tensor(q_lens_vec, int_options);
  dsa_metadata.seq_lens = kv_lens;
  dsa_metadata.actual_seq_lengths_kv = kv_lens;

  // cumsum with leading 0: shape (batch_size+1,)
  auto cumsum = torch::cumsum(q_lens, /*dim=*/0, /*dtype=*/torch::kInt32);
  dsa_metadata.actual_seq_lengths_query =
      torch::cat({torch::zeros({1}, int_options), cumsum});
  dsa_metadata.seq_lens_q = q_lens;

  if (kv_lens.numel() > 0) {
    auto kv_cumsum = torch::cumsum(kv_lens, /*dim=*/0, /*dtype=*/torch::kInt32);
    dsa_metadata.kv_cu_seq_lens =
        torch::cat({torch::zeros({1}, int_options), kv_cumsum});
  }

  dsa_metadata.max_query_len =
      std::max<int64_t>(params.meta.q_max_seq_len,
                        vector_max_or_zero(params.attention.host.q_seq_lens));
  dsa_metadata.max_seq_len =
      std::max<int64_t>(params.meta.kv_max_seq_len,
                        vector_max_or_zero(params.attention.host.kv_seq_lens));
}

void DSAMetadataBuilder::build_positions(const std::vector<int32_t>& kv_lens,
                                         const std::vector<int32_t>& q_lens,
                                         DSAMetadata& dsa_metadata) {
  const auto& input_positions = dsa_metadata.input_positions;
  const int64_t num_tokens = input_positions.size(/*dim=*/0);
  const int64_t batch_size = static_cast<int64_t>(kv_lens.size());
  const auto options = input_positions.options().device(/*device=*/torch::kCPU);

  auto compressed_positions = [&](int64_t ratio) {
    const int64_t capacity =
        std::min(num_tokens, num_tokens / ratio + batch_size);
    std::vector<int64_t> positions;
    positions.reserve(static_cast<size_t>(capacity));
    for (int64_t seq = 0; seq < batch_size; ++seq) {
      const int64_t kv_len = kv_lens[seq];
      const int64_t start_pos =
          kv_len - std::clamp<int64_t>(q_lens[seq], /*lo=*/0, kv_len);
      const int64_t committed_before = start_pos / ratio;
      const int64_t committed_after = kv_len / ratio;
      for (int64_t block = committed_before; block < committed_after; ++block) {
        positions.push_back(block * ratio);
      }
    }
    if (dsa_metadata.is_acl_graph) {
      CHECK_LE(positions.size(), static_cast<size_t>(capacity))
          << "DSA compressed RoPE positions exceed the graph token capacity";
    }
    positions.resize(static_cast<size_t>(capacity), /*value=*/0);
    return torch::tensor(positions, options);
  };
  dsa_metadata.c4_pad_positions = compressed_positions(/*ratio=*/4);
  dsa_metadata.c128_pad_positions = compressed_positions(/*ratio=*/128);
}

}  // namespace xllm::layer
