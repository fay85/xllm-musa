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

#include "core/framework/batch/decode_input_builder.h"

#include <absl/container/flat_hash_set.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#include "core/framework/model/model_input_params.h"
#include "core/framework/model/musa_pinned_staging.h"
#include "core/runtime/forward_params.h"
#include "core/util/seq_lens.h"
#include "core/util/tensor_helper.h"

namespace xllm {

namespace {

Slice<int32_t> get_block_table_slice(const DecodeBatchContext& ctx,
                                     int32_t seq_id) {
  CHECK_GE(seq_id, 0) << "invalid seq_id=" << seq_id;
  CHECK_LT(seq_id, ctx.num_requests)
      << "seq_id out of range for block tables, seq_id=" << seq_id
      << ", num_sequences=" << ctx.num_requests;
  CHECK_GT(ctx.block_table_stride, 0)
      << "invalid block table row stride=" << ctx.block_table_stride;

  const size_t row_offset =
      static_cast<size_t>(seq_id) * static_cast<size_t>(ctx.block_table_stride);
  CHECK_LE(row_offset + static_cast<size_t>(ctx.block_table_stride),
           ctx.block_tables.size())
      << "block table row out of range, seq_id=" << seq_id
      << ", row_offset=" << row_offset
      << ", row_stride=" << ctx.block_table_stride
      << ", block_tables_size=" << ctx.block_tables.size();
  return {ctx.block_tables.data() + row_offset,
          static_cast<size_t>(ctx.block_table_stride)};
}

template <typename T>
void pad_2d_vector(std::vector<std::vector<T>>& vec, T pad_value) {
  size_t max_col_size = 0;
  for (const std::vector<T>& row : vec) {
    max_col_size = std::max(max_col_size, row.size());
  }

  for (std::vector<T>& row : vec) {
    row.resize(max_col_size, pad_value);
  }
}

torch::Tensor create_flat_2d_tensor(const std::vector<int32_t>& values,
                                    int32_t rows,
                                    int32_t stride) {
  if (rows == 0) {
    return torch::Tensor();
  }
  CHECK_GT(rows, 0) << "invalid rows=" << rows;
  CHECK_GT(stride, 0) << "invalid stride=" << stride;
  CHECK_EQ(values.size(), static_cast<size_t>(rows) * stride)
      << "flat 2D tensor size mismatch, rows=" << rows << ", stride=" << stride
      << ", values_size=" << values.size();
  auto tensor = torch::empty({rows, stride},
                             torch::TensorOptions()
                                 .dtype(torch::kInt)
                                 .device(torch::kCPU)
                                 .pinned_memory(true));
  std::copy(values.begin(), values.end(), tensor.data_ptr<int32_t>());
  return tensor;
}

void fill_typed_block_table_slices(DecodeBatchContext& ctx) {
  ctx.typed_block_tables.clear();
  for (const auto& [block_type, manager_table] : ctx.typed_block_tables_owner) {
    CHECK(manager_table.defined())
        << "typed_block_tables[" << static_cast<int32_t>(block_type)
        << "] is undefined";
    CHECK_EQ(manager_table.dim(), 2)
        << "typed_block_tables[" << static_cast<int32_t>(block_type)
        << "] must be 2D, got " << manager_table.sizes();
    CHECK_LE(ctx.num_requests, manager_table.size(/*dim=*/0))
        << "num_sequences exceeds typed_block_tables["
        << static_cast<int32_t>(block_type)
        << "] rows, num_sequences=" << ctx.num_requests
        << ", rows=" << manager_table.size(/*dim=*/0);
    auto& slices = ctx.typed_block_tables[block_type];
    slices.reserve(static_cast<size_t>(ctx.num_requests));
    for (int32_t seq_id = 0; seq_id < ctx.num_requests; ++seq_id) {
      torch::Tensor row = manager_table[seq_id];
      slices.emplace_back(row.data_ptr<int32_t>(),
                          static_cast<size_t>(row.numel()));
    }
  }
}

void append_paged_kv_row(const Slice<int32_t>& block_table,
                         int32_t kv_seq_len,
                         int32_t block_size,
                         DecodeBuildBuffers& buf,
                         bool ring_layout = false) {
  CHECK_GT(block_size, 0) << "invalid block_size=" << block_size;
  const int32_t page_count = util::kv_page_count(kv_seq_len, block_size);
  if (!ring_layout) {
    CHECK_LE(static_cast<size_t>(page_count), block_table.size())
        << "row KV length exceeds block-table capacity, kv_seq_len="
        << kv_seq_len << ", page_count=" << page_count
        << ", block_table_size=" << block_table.size();
  }
  if (buf.out_paged_kv_indptr.empty()) {
    buf.out_paged_kv_indptr.emplace_back(0);
  }
  if (ring_layout) {
    for (int32_t page = 0; page < page_count; ++page) {
      buf.out_paged_kv_indices.emplace_back(
          block_table[page % block_table.size()]);
    }
  } else {
    buf.out_paged_kv_indices.insert(buf.out_paged_kv_indices.end(),
                                    block_table.begin(),
                                    block_table.begin() + page_count);
  }
  buf.out_paged_kv_indptr.emplace_back(buf.out_paged_kv_indptr.back() +
                                       page_count);
  buf.out_paged_kv_last_page_len.emplace_back(
      util::kv_last_page_len(kv_seq_len, block_size));
}

}  // namespace

bool has_decode_lookahead_capacity(const DecodeBatchContext& ctx,
                                   int32_t num_tokens,
                                   int32_t block_size,
                                   int64_t max_position_embeddings) {
  CHECK_GT(num_tokens, 0);
  CHECK_GT(block_size, 0);
  for (int32_t seq = 0; seq < ctx.num_requests; ++seq) {
    const int64_t first_position = ctx.positions[seq];
    const int64_t last_position = first_position + num_tokens - 1;
    const int64_t last_block = last_position / block_size;
    if (first_position < 0 || last_position >= max_position_embeddings ||
        last_block >= ctx.block_table_stride) {
      return false;
    }
    for (int64_t block = first_position / block_size; block <= last_block;
         ++block) {
      if (ctx.block_tables[seq * ctx.block_table_stride + block] < 0) {
        return false;
      }
    }
  }
  return true;
}

torch::Tensor map_positions_to_cache_slots(const torch::Tensor& block_tables,
                                           const torch::Tensor& positions,
                                           int64_t block_size) {
  CHECK_GT(block_size, 0);
  const auto offsets = positions.to(/*dtype=*/torch::kLong);
  const auto blocks =
      block_tables.gather(/*dim=*/1, torch::floor_divide(offsets, block_size));
  return (blocks.to(/*dtype=*/torch::kLong) * block_size +
          offsets.remainder(block_size))
      .to(/*dtype=*/torch::kInt)
      .flatten();
}

int32_t calc_slot_id(int32_t position,
                     const Slice<int32_t>& block_table_slice,
                     int32_t block_size) {
  CHECK_GT(block_size, 0) << "invalid block_size=" << block_size;
  CHECK_GE(position, 0) << "invalid position=" << position;
  const int32_t block_idx = position / block_size;
  CHECK_LT(static_cast<size_t>(block_idx), block_table_slice.size())
      << "block table index out of range, block_idx=" << block_idx
      << ", block_table_size=" << block_table_slice.size()
      << ", position=" << position << ", block_size=" << block_size;
  const int32_t block_id = block_table_slice[block_idx];
  CHECK_GE(block_id, 0) << "invalid block_id=" << block_id;
  const int32_t block_offset = position % block_size;
  return block_id * block_size + block_offset;
}

void validate_decode_host_kv_writes(const ModelInputParams& params,
                                    int32_t block_size,
                                    int64_t num_blocks) {
  const auto& host = params.attention.host;
  const auto& widths = params.execution_batch.num_scheduled_tokens;
  const auto& slots = host.new_cache_slots;
  const auto& lengths = host.kv_seq_lens;
  const auto& tables = host.block_tables;
  const bool tokenwise = lengths.size() == slots.size();
  CHECK(!widths.empty() && !slots.empty() &&
        (tokenwise || lengths.size() == widths.size()) && tables.defined() &&
        tables.device().is_cpu() && tables.scalar_type() == torch::kInt32 &&
        tables.dim() == 2 &&
        tables.size(0) == static_cast<int64_t>(lengths.size()))
      << "Invalid Decode Host KV write metadata: block tables, KV lengths, "
         "and write slots must describe the same batch, batch="
      << params.meta.batch_id;

  const auto page_ids = tables.accessor<int32_t, 2>();
  absl::flat_hash_set<int32_t> written_slots;
  written_slots.reserve(slots.size());
  size_t row = 0;
  for (size_t request = 0; request < widths.size(); ++request) {
    const int32_t width = widths[request];
    CHECK(width > 0 && static_cast<size_t>(width) <= slots.size() - row)
        << "Invalid Decode Host KV write span, batch=" << params.meta.batch_id
        << ", request=" << request << ", width=" << width;
    for (int32_t offset = 0; offset < width; ++offset, ++row) {
      const int64_t table_row = static_cast<int64_t>(tokenwise ? row : request);
      const int64_t position = static_cast<int64_t>(lengths[table_row]) -
                               (tokenwise ? 1 : width - offset);
      const int64_t column = position / block_size;
      CHECK(position >= 0 && column < tables.size(1))
          << "Decode Host KV write exceeds block table, batch="
          << params.meta.batch_id << ", row=" << row
          << ", position=" << position;
      const int32_t block_id = page_ids[table_row][column];
      CHECK(block_id > 0 && block_id < num_blocks)
          << "Invalid Decode Host KV write page, batch=" << params.meta.batch_id
          << ", row=" << row << ", block_id=" << block_id;
      const int32_t slot = slots[row];
      CHECK_EQ(slot, int64_t{block_id} * block_size + position % block_size)
          << "Decode Host KV append slot disagrees with causal position, batch="
          << params.meta.batch_id << ", row=" << row;
      CHECK(written_slots.emplace(slot).second)
          << "Duplicate Decode Host KV write, batch=" << params.meta.batch_id
          << ", slot=" << slot;
    }
  }
  CHECK_EQ(row, slots.size()) << "Unassigned Decode Host KV append slots";
}

namespace {

int32_t lookup_ring_slot_id(int32_t position,
                            const Slice<int32_t>& block_table_slice,
                            int32_t block_size) {
  CHECK_GT(block_size, 0) << "invalid block_size=" << block_size;
  CHECK_GE(position, 0) << "invalid position=" << position;
  CHECK(!block_table_slice.empty()) << "circular block table must not be empty";
  const int32_t block_idx =
      (position / block_size) % static_cast<int32_t>(block_table_slice.size());
  const int32_t block_id = block_table_slice[block_idx];
  if (block_id < 0) {
    return block_id;
  }
  const int32_t block_offset = position % block_size;
  return block_id * block_size + block_offset;
}

}  // namespace

int32_t calc_ring_slot_id(int32_t position,
                          const Slice<int32_t>& block_table_slice,
                          int32_t block_size) {
  const int32_t slot_id =
      lookup_ring_slot_id(position, block_table_slice, block_size);
  CHECK_GE(slot_id, 0) << "invalid circular block_id=" << slot_id;
  return slot_id;
}

std::vector<int32_t> build_grouped_prefill_swa_slots(const ForwardInput& input,
                                                     int32_t block_size,
                                                     bool logical_swa) {
  DecodeBatchContext ctx = make_decode_batch_context(input, logical_swa);
  CHECK(ctx.model_managed_multiblock)
      << "Prefill requires an explicit SWA table selection";
  const auto swa_it = ctx.typed_block_tables.find(BlockType::SWA);
  CHECK(swa_it != ctx.typed_block_tables.end())
      << "grouped prefill SWA slots require BlockType::SWA";
  CHECK_EQ(swa_it->second.size(), static_cast<size_t>(ctx.num_requests))
      << "grouped prefill SWA row count mismatch";

  std::vector<int32_t> slots;
  slots.reserve(ctx.positions.size());
  for (int32_t seq_id = 0; seq_id < ctx.num_requests; ++seq_id) {
    const int32_t kv_len = calc_kv_len(ctx.kv_seq_lens, seq_id, /*offset=*/0);
    const int32_t q_len = input.input_params.get_q_seq_len(seq_id);
    CHECK_GE(q_len, 0) << "grouped prefill q length must be non-negative";
    CHECK_GE(kv_len, q_len) << "grouped prefill kv length must cover the query";
    const int32_t query_start = kv_len - q_len;
    const Slice<int32_t>& swa_block_table =
        swa_it->second[static_cast<size_t>(seq_id)];
    if (logical_swa) {
      CHECK_GT(block_size, 0);
      CHECK_LE(static_cast<size_t>(kv_len), swa_block_table.size() * block_size)
          << "Logical SWA table does not cover the prefill positions";
    }
    for (int32_t query_idx = 0; query_idx < q_len; ++query_idx) {
      slots.emplace_back(lookup_ring_slot_id(
          query_start + query_idx, swa_block_table, block_size));
    }
  }
  CHECK_EQ(slots.size(), ctx.positions.size())
      << "grouped prefill SWA slot/position count mismatch";
  return slots;
}

int32_t calc_kv_len(const Slice<int32_t>& kv_seq_lens_slice,
                    int32_t seq_id,
                    int32_t offset) {
  CHECK_GE(seq_id, 0) << "invalid seq_id=" << seq_id;
#if defined(USE_NPU)
  CHECK_LT(static_cast<size_t>(seq_id), kv_seq_lens_slice.size())
      << "seq_id out of range, seq_id=" << seq_id
      << ", kv_seq_lens_size=" << kv_seq_lens_slice.size();
  return kv_seq_lens_slice[seq_id] + offset;
#else
  CHECK_LT(static_cast<size_t>(seq_id + 1), kv_seq_lens_slice.size())
      << "seq_id out of range for cumulative layout, seq_id=" << seq_id
      << ", kv_seq_lens_size=" << kv_seq_lens_slice.size();
  return kv_seq_lens_slice[seq_id + 1] - kv_seq_lens_slice[seq_id] + offset;
#endif
}

void append_seq_len_by_layout(std::vector<int32_t>& vec, int32_t len) {
#if defined(USE_NPU)
  vec.emplace_back(len);
#else
  if (vec.empty()) {
    vec.emplace_back();
  }
  vec.emplace_back(vec.back() + len);
#endif
}

static void append_q_seq_len(DecodeBuildBuffers& buf, int32_t len) {
  append_seq_len_by_layout(buf.out_q_seq_lens, len);
  auto& offsets = buf.out_q_cu_seq_lens;
  if (offsets.empty()) {
    offsets.emplace_back();
  }
  offsets.emplace_back(offsets.back() + len);
}

void update_kv_seq_lens_and_max(std::vector<int32_t>& kv_seq_lens_vec,
                                int32_t kv_len,
                                int32_t& kv_max_seq_len) {
  if (kv_len > kv_max_seq_len) {
    kv_max_seq_len = kv_len;
  }
  append_seq_len_by_layout(kv_seq_lens_vec, kv_len);
}

DecodeBatchContext make_decode_batch_context(const ForwardInput& input,
                                             bool logical_swa) {
  DecodeBatchContext ctx;
  ctx.num_requests = input.input_params.meta.num_sequences;
  CHECK_GE(ctx.num_requests, 0) << "invalid num_sequences";

  if (input.token_ids_host.defined()) {
    ctx.token_ids = tensor_slice(input.token_ids_host);
  }
  CHECK(input.positions_host.defined())
      << "positions_host must be defined for decode row build";
  CHECK(input.positions_host.is_contiguous());
  ctx.num_rope_axes = input.positions_host.dim() == 2
                          ? input.positions_host.sizes().front()
                          : 1;
  CHECK(ctx.num_rope_axes == 1 || ctx.num_rope_axes == 3);
  ctx.positions = tensor_slice(input.positions_host);
  CHECK_GE(static_cast<int32_t>(ctx.positions.size()), ctx.num_requests)
      << "positions size is smaller than num_sequences, positions_size="
      << ctx.positions.size() << ", num_sequences=" << ctx.num_requests;

  ctx.kv_seq_lens = input.input_params.attention.host.kv_seq_lens;
  CHECK(!logical_swa ||
        input.input_params.host_block_tables.contains(BlockType::SWA))
      << "Logical SWA requires its own page table";
  if (input.input_params.host_block_tables.contains(BlockType::SWA)) {
    ctx.logical_swa = logical_swa;
    ctx.model_managed_multiblock =
        logical_swa ||
        !input.input_params.attention.host.block_tables.defined();
    for (const BlockType block_type : {BlockType::SWA, BlockType::KV}) {
      if (logical_swa && block_type == BlockType::KV) {
        continue;
      }
      const torch::Tensor* block_table =
          input.input_params.host_block_tables.find(block_type);
      if (block_table == nullptr) {
        continue;
      }
      CHECK(block_table->defined())
          << "host_block_tables[" << static_cast<int32_t>(block_type)
          << "] is undefined";
      torch::Tensor cpu_block_table = block_table->device().is_cpu()
                                          ? *block_table
                                          : block_table->to(torch::kCPU);
      ctx.typed_block_tables_owner.emplace(block_type,
                                           cpu_block_table.contiguous());
    }
    fill_typed_block_table_slices(ctx);
    if (ctx.model_managed_multiblock) {
      return ctx;
    }
  }

  const torch::Tensor kv_host_table =
      input.input_params.attention.host.block_tables.defined()
          ? input.input_params.attention.host.block_tables
          : input.input_params.host_block_tables.get_or_empty(
                /*type=*/BlockType::KV);
  CHECK(kv_host_table.defined())
      << "host block_tables must be defined for decode row build";
  ctx.block_tables_owner = kv_host_table.contiguous();
  CHECK_EQ(ctx.block_tables_owner.dim(), 2)
      << "block_tables must be 2D, got " << ctx.block_tables_owner.sizes();
  CHECK_LE(ctx.num_requests, ctx.block_tables_owner.size(/*dim=*/0))
      << "num_sequences exceeds block table rows, num_sequences="
      << ctx.num_requests
      << ", block_table_rows=" << ctx.block_tables_owner.size(/*dim=*/0);
  ctx.block_table_stride = static_cast<int32_t>(ctx.block_tables_owner.size(1));
  CHECK_GT(ctx.block_table_stride, 0)
      << "invalid block table row stride=" << ctx.block_table_stride;
  ctx.block_tables = tensor_slice(ctx.block_tables_owner);
  return ctx;
}

void append_decode_token(const DecodeBatchContext& ctx,
                         const DecodeTokenInput& row,
                         int32_t block_size,
                         DecodeBuildBuffers& buf) {
  CHECK_GE(row.req_id, 0);
  CHECK_LT(row.req_id, ctx.num_requests);
  CHECK_LT(static_cast<size_t>(row.req_id), ctx.positions.size());
  const int32_t model_position =
      ctx.positions[row.req_id] + row.position_offset;
  const int32_t cache_position =
      calc_kv_len(ctx.kv_seq_lens, row.req_id, row.position_offset) - 1;
  CHECK_GE(model_position, 0) << "invalid decode model position";
  if (!row.cache_slot_override) {
    CHECK_GE(cache_position, 0) << "invalid decode cache position";
  }

  if (row.append_token) {
    buf.out_token_ids.emplace_back(row.token_id);
  }
  buf.out_positions.emplace_back(model_position);

  std::optional<int32_t> row_kv_seq_len;
  if (row.append_kv_len) {
    const int32_t kv_len_offset =
        row.kv_len_offset.value_or(row.position_offset);
    row_kv_seq_len = calc_kv_len(ctx.kv_seq_lens, row.req_id, kv_len_offset);
    update_kv_seq_lens_and_max(
        buf.out_kv_seq_lens, *row_kv_seq_len, buf.kv_max_seq_len);
  }

  if (ctx.model_managed_multiblock) {
    const auto swa_it = ctx.typed_block_tables.find(BlockType::SWA);
    CHECK(swa_it != ctx.typed_block_tables.end())
        << "model-managed multiblock input requires BlockType::SWA";
    CHECK_LT(static_cast<size_t>(row.req_id), swa_it->second.size());
    const auto& table = swa_it->second[static_cast<size_t>(row.req_id)];
    buf.out_new_cache_slots.emplace_back(
        row.cache_slot_override ? *row.cache_slot_override
        : ctx.logical_swa
            ? calc_slot_id(cache_position, table, block_size)
            : calc_ring_slot_id(cache_position, table, block_size));
    if (row.append_block_table) {
      if (row_kv_seq_len.has_value()) {
        append_paged_kv_row(
            table, *row_kv_seq_len, block_size, buf, !ctx.logical_swa);
      }
    }
  } else {
    const Slice<int32_t> block_table_slice =
        get_block_table_slice(ctx, row.req_id);
    buf.out_new_cache_slots.emplace_back(
        row.cache_slot_override
            ? *row.cache_slot_override
            : calc_slot_id(cache_position, block_table_slice, block_size));
    if (row.append_block_table) {
      if (buf.out_block_table_stride == 0) {
        buf.out_block_table_stride =
            static_cast<int32_t>(block_table_slice.size());
      }
      CHECK_EQ(buf.out_block_table_stride,
               static_cast<int32_t>(block_table_slice.size()))
          << "block table stride mismatch";
      buf.out_block_tables.insert(buf.out_block_tables.end(),
                                  block_table_slice.begin(),
                                  block_table_slice.end());
      ++buf.out_block_table_rows;
      if (row_kv_seq_len.has_value()) {
        append_paged_kv_row(
            block_table_slice, *row_kv_seq_len, block_size, buf);
      }
    }
  }

  if (row.append_block_table) {
    for (const auto& [block_type, slices] : ctx.typed_block_tables) {
      CHECK_LT(static_cast<size_t>(row.req_id), slices.size());
      const Slice<int32_t>& block_table_slice = slices[row.req_id];
      buf.out_typed_block_tables[block_type].emplace_back(
          block_table_slice.begin(), block_table_slice.end());
    }
  }

  if (row.append_q_len_one) {
    append_q_seq_len(buf, /*len=*/1);
  }
}

std::pair<int32_t, int32_t> resolve_token_with_position_offset(
    int32_t input_token_id,
    const Slice<int64_t>& last_step_tokens,
    int32_t last_step_decode_num) {
  CHECK_GT(last_step_decode_num, 0);
  if (input_token_id >= 0) {
    return {input_token_id, 0};
  }

  const int64_t placeholder_idx = -static_cast<int64_t>(input_token_id) - 1;
  const int64_t base_idx = placeholder_idx * last_step_decode_num;
  CHECK_LE(base_idx + last_step_decode_num,
           static_cast<int64_t>(last_step_tokens.size()))
      << "last-step output missing for placeholder " << input_token_id;

  int32_t token_id = 0;
  int32_t position_offset = -1;
  for (int32_t i = 0; i < last_step_decode_num; ++i) {
    const int64_t candidate = last_step_tokens[base_idx + i];
    if (candidate >= 0) {
      CHECK_LE(candidate, std::numeric_limits<int32_t>::max());
      token_id = static_cast<int32_t>(candidate);
      ++position_offset;
    }
  }
  return {token_id, position_offset};
}

void update_draft_token_counts(ParallelInput& parallel,
                               int32_t num_rows,
                               int32_t uniform_width) {
  if (parallel.dp_global_token_nums.size() > 1) {
    scale_parallel_token_counts(parallel, uniform_width);
    return;
  }
  if (!parallel.dp_global_token_nums.empty()) {
    parallel.dp_global_token_nums.front() = num_rows;
  }
  auto& raw_counts = parallel.raw_dp_global_token_nums;
  if (raw_counts.size() == 1 && raw_counts.front() > 0) {
    raw_counts.front() = num_rows;
  }
}

void update_decode_kv_metadata(ModelInputParams& input_params,
                               DecodeBuildBuffers& buf) {
  input_params.meta.kv_max_seq_len = buf.kv_max_seq_len;
  input_params.attention.host.kv_seq_lens = std::move(buf.out_kv_seq_lens);
  input_params.attention.host.new_cache_slots =
      std::move(buf.out_new_cache_slots);
}

void update_decode_attention_metadata(ModelInputParams& input_params,
                                      DecodeBuildBuffers& buf) {
  const auto& offsets = buf.out_q_cu_seq_lens;
  const size_t attention_batch_size = offsets.empty() ? 0 : offsets.size() - 1;
  if (buf.out_block_table_stride > 0) {
    CHECK_EQ(buf.out_block_tables.size(),
             attention_batch_size * buf.out_block_table_stride);
  }
  if (!buf.out_paged_kv_indptr.empty()) {
    CHECK_EQ(buf.out_paged_kv_indptr.size(), attention_batch_size + 1);
    CHECK_EQ(buf.out_paged_kv_last_page_len.size(), attention_batch_size);
    CHECK_EQ(buf.out_paged_kv_indptr.back(), buf.out_paged_kv_indices.size());
  }
  input_params.meta.num_sequences = static_cast<int32_t>(attention_batch_size);
  input_params.meta.q_max_seq_len = offsets.empty() ? 1 : offsets[1];
  input_params.attention.host.q_seq_lens = std::move(buf.out_q_seq_lens);
  input_params.attention.host.q_cu_seq_lens = std::move(buf.out_q_cu_seq_lens);
  update_decode_kv_metadata(input_params, buf);
  if (!buf.out_typed_block_tables.empty()) {
    input_params.host_block_tables.erase(/*type=*/BlockType::KV);
    input_params.host_block_tables.erase(/*type=*/BlockType::SWA);
    for (auto& [block_type, block_tables] : buf.out_typed_block_tables) {
      pad_2d_vector(block_tables, /*pad_value=*/-1);
      input_params.host_block_tables.set(block_type,
                                         create_2d_tensor(block_tables));
    }
    input_params.attention.host.block_tables =
        buf.out_block_tables.empty()
            ? torch::Tensor()
            : input_params.host_block_tables.get_or_empty(
                  /*type=*/BlockType::KV);
  } else if (buf.out_block_table_rows > 0) {
    auto kv_table = create_flat_2d_tensor(buf.out_block_tables,
                                          buf.out_block_table_rows,
                                          buf.out_block_table_stride);
    input_params.attention.host.block_tables = kv_table;
    input_params.host_block_tables.erase(/*type=*/BlockType::SWA);
    input_params.host_block_tables.set(/*type=*/BlockType::KV, kv_table);
  } else {
    return;
  }
  input_params.device_block_tables.erase(/*type=*/BlockType::KV);
  input_params.device_block_tables.erase(/*type=*/BlockType::SWA);
  auto& device = input_params.attention.device;
  if (buf.out_paged_kv_indptr.empty()) {
    device.paged_kv_indptr = torch::Tensor();
    device.paged_kv_indices = torch::Tensor();
    device.paged_kv_last_page_len = torch::Tensor();
    return;
  }
  device.paged_kv_indptr = make_pinned_cpu_tensor(buf.out_paged_kv_indptr);
  device.paged_kv_indices = make_pinned_cpu_tensor(buf.out_paged_kv_indices);
  device.paged_kv_last_page_len =
      make_pinned_cpu_tensor(buf.out_paged_kv_last_page_len);
}

void prepare_decode_buffers(DecodeBuildBuffers& buf,
                            const DecodeBatchContext& ctx,
                            size_t num_tokens,
                            bool emit_block_tables) {
  buf.out_token_ids.reserve(num_tokens);
  buf.out_positions.reserve(num_tokens);
  buf.out_new_cache_slots.reserve(num_tokens);
  const size_t metadata_rows =
      emit_block_tables ? num_tokens : ctx.num_requests;
  buf.out_kv_seq_lens.reserve(metadata_rows + 1);
  buf.out_q_seq_lens.reserve(metadata_rows + 1);
  buf.out_q_cu_seq_lens.reserve(metadata_rows + 1);
  if (emit_block_tables) {
    buf.out_block_tables.reserve(num_tokens * ctx.block_table_stride);
  }
}

DecodeBuildBuffers expand_decode_inputs(const DecodeBatchContext& ctx,
                                        int32_t decode_width,
                                        int32_t block_size,
                                        bool retain_query_blocks,
                                        std::optional<int32_t> mask_token_id) {
  CHECK_GT(decode_width, 0);
  CHECK_LE(ctx.num_requests,
           std::numeric_limits<int32_t>::max() / decode_width);
  CHECK_GE(ctx.token_ids.size(), static_cast<size_t>(ctx.num_requests));

  DecodeBuildBuffers buf;
  const bool emit_per_token_metadata = !retain_query_blocks;
  prepare_decode_buffers(buf,
                         ctx,
                         static_cast<size_t>(ctx.num_requests) * decode_width,
                         emit_per_token_metadata);
  DecodeTokenInput row;
  row.append_kv_len = emit_per_token_metadata;
  row.append_q_len_one = emit_per_token_metadata;
  row.append_block_table = emit_per_token_metadata;
  if (mask_token_id.has_value()) {
    row.kv_len_offset = decode_width - 1;
  }
  for (int32_t req_id = 0; req_id < ctx.num_requests; ++req_id) {
    row.req_id = req_id;
    for (int32_t pos = 0; pos < decode_width; ++pos) {
      row.position_offset = pos;
      row.token_id =
          pos == 0 ? ctx.token_ids[req_id] : mask_token_id.value_or(-pos);
      append_decode_token(ctx, row, block_size, buf);
    }
    if (retain_query_blocks) {
      const int32_t kv_len =
          calc_kv_len(ctx.kv_seq_lens, req_id, decode_width - 1);
      update_kv_seq_lens_and_max(
          buf.out_kv_seq_lens, kv_len, buf.kv_max_seq_len);
      append_q_seq_len(buf, decode_width);
    }
  }
  return buf;
}

void build_decode_input(ForwardInput& input,
                        DecodeBuildBuffers& buf,
                        bool materialize_tokens) {
  auto& params = input.input_params;
  const int32_t num_requests = params.meta.num_sequences;
  const size_t query_token_count = buf.out_positions.size();
  CHECK_EQ(buf.out_new_cache_slots.size(), query_token_count);
  CHECK_EQ(buf.out_token_ids.size(), query_token_count);
  std::vector<int32_t> scheduled_tokens;
  if (num_requests > 0) {
    CHECK_EQ(query_token_count % num_requests, 0)
        << "decode rows must divide evenly across requests";
    scheduled_tokens.assign(num_requests, query_token_count / num_requests);
  }
  params.execution_batch.set_scheduled_tokens(std::move(scheduled_tokens));
  if (materialize_tokens) {
    set_token_position_tensors(input, buf.out_token_ids, buf.out_positions);
  }
  params.meta.batch_forward_type = BatchForwardType::DECODE;
  update_decode_attention_metadata(params, buf);
}

void set_token_position_tensors(ForwardInput& input,
                                const std::vector<int32_t>& token_ids,
                                const std::vector<int32_t>& positions) {
  input.runtime_.input_host_buffer_has_layout = false;
  input.runtime_.device_tensors_ready = false;
  if (musa_pinned_staging::try_stage_packed_int32_pair(token_ids,
                                                       positions,
                                                       input.token_ids_host,
                                                       input.positions_host,
                                                       input.token_ids,
                                                       input.positions)) {
    input.runtime_.device_tensors_ready = true;
    return;
  }
  input.token_ids_host = make_pinned_cpu_tensor(token_ids);
  input.positions_host = make_pinned_cpu_tensor(positions);
  input.token_ids =
      input.token_ids_host.to(input.token_ids.options(), /*non_blocking=*/true);
  input.positions =
      input.positions_host.to(input.positions.options(), /*non_blocking=*/true);
  input.runtime_.device_tensors_ready = true;
}

}  // namespace xllm
