/* Copyright 2026 The xLLM Authors.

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

#include "layers/mlu/deepseek_v41/deepseek_v41_metadata.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>

#include "kernels/mlu/bangc/include/deepseek_v41_constants.h"

namespace xllm::layer::deepseek_v41 {
namespace {
using kernel::mlu::bangc::kDeepseekV41MluKVBlockSize;

void prepare_buffer(torch::Tensor& target,
                    const std::vector<int64_t>& shape,
                    const torch::TensorOptions& options) {
  if (!target.defined()) {
    target = torch::empty(shape, options);
  }
  CHECK(target.sizes().vec() == shape);
  CHECK(target.options().device() == options.device());
  CHECK(target.scalar_type() == options.dtype().toScalarType());
}

int32_t pooled_rows(int32_t begin, int32_t end, int32_t ratio) {
  return end / ratio - begin / ratio;
}

void prepare_compress_metadata(Csa2Context& shared,
                               const ModelInputParams& input,
                               const torch::Tensor& positions,
                               int32_t num_sequences) {
  const int32_t batch = input.meta.num_sequences;
  CHECK_GE(num_sequences, 0);
  CHECK_LE(num_sequences, batch);
  shared.num_sequences = num_sequences;
  const auto& cpu_positions = input.attention.host.positions;
  if (cpu_positions.defined()) {
    CHECK(cpu_positions.device().is_cpu());
    CHECK_EQ(cpu_positions.dim(), 1);
    CHECK(cpu_positions.scalar_type() == torch::kInt32 ||
          cpu_positions.scalar_type() == torch::kInt64);
    CHECK_LE(cpu_positions.numel(), positions.numel());
    shared.host_positions = cpu_positions.to(torch::kInt64).contiguous();
  } else {
    shared.host_positions =
        positions.to(torch::kCPU, torch::kInt64).contiguous();
  }
  const auto ints = positions.options().dtype(torch::kInt32);
  auto& prefix = shared.host_query_prefix;
  auto& begins = shared.host_chunk_begins;
  prefix.assign(batch + 1, 0);
  begins.assign(batch, 0);
  std::array<std::vector<int32_t>, 2> compressed;
  for (auto& values : compressed) {
    values.resize(batch + 1, 0);
  }
  const int64_t* host_positions =
      shared.host_positions.const_data_ptr<int64_t>();
  for (int32_t seq = 0; seq < batch; ++seq) {
    const int32_t count = seq < num_sequences ? input.get_q_seq_len(seq) : 0;
    CHECK_GE(count, 0);
    CHECK_LE(count, positions.numel() - prefix[seq]);
    prefix[seq + 1] = prefix[seq] + count;
    CHECK_LE(prefix[seq + 1], positions.numel());
    CHECK_LE(prefix[seq + 1], shared.host_positions.numel());
    if (count > 0) {
      const int64_t begin = host_positions[prefix[seq]];
      CHECK_GE(begin, 0);
      CHECK_LE(begin + count, std::numeric_limits<int32_t>::max());
      begins[seq] = static_cast<int32_t>(begin);
      // Compression consumes contiguous logical chunks. CP passes the global
      // position pack, before its local query rows are selected.
      for (int32_t row = 0; row < count; ++row) {
        CHECK_EQ(host_positions[prefix[seq] + row], begin + row);
      }
    }
    for (int32_t ratio : {1, 2}) {
      auto& values = compressed[ratio - 1];
      values[seq + 1] =
          values[seq] + pooled_rows(begins[seq], begins[seq] + count, ratio);
    }
  }
  const int64_t metadata_size =
      4 * (static_cast<int64_t>(batch) + 1) + positions.numel() + 2 * batch + 1;
  prepare_buffer(shared.compression_metadata, {metadata_size}, ints);
  // Do not overwrite host storage from a previous asynchronous upload.
  // The pinned allocator retains each staging allocation until its copy ends.
  auto staging = torch::empty({metadata_size},
                              ints.device(torch::kCPU).pinned_memory(true));
  int32_t* staging_data = staging.data_ptr<int32_t>();
  int64_t offset = 0;
  const auto pack = [&](torch::Tensor& target,
                        const std::vector<int32_t>& values) {
    const int64_t size = static_cast<int64_t>(values.size());
    target = shared.compression_metadata.narrow(/*dim=*/0, offset, size);
    std::copy(values.begin(), values.end(), staging_data + offset);
    offset += size;
  };
  pack(shared.query_prefix, prefix);
  pack(shared.chunk_begins, begins);
  const torch::Tensor* swa_table = input.host_block_tables.find(BlockType::SWA);
  const int64_t swa_columns = swa_table == nullptr ? 0 : swa_table->size(1);
  CHECK_LE(swa_columns, kernel::mlu::bangc::kDeepseekV41MaxSwaColumns);
  pack(shared.swa_columns,
       {static_cast<int32_t>(std::max<int64_t>(1, swa_columns))});
  pack(shared.num_valid_input_rows, {prefix.back()});
  for (int32_t ratio : {1, 2}) {
    auto& out = shared.compressed[ratio - 1];
    pack(out.prefix, compressed[ratio - 1]);
    const int64_t capacity =
        ratio == 1 ? positions.numel() : (positions.numel() + batch) / 2;
    prepare_buffer(out.outputs.latent,
                   {capacity, 512},
                   positions.options().dtype(torch::kBFloat16));
    prepare_buffer(out.outputs.positions, {capacity}, ints);
    prepare_buffer(out.outputs.slots, {capacity}, ints);
    prepare_buffer(out.outputs.num_valid_rows, {1}, ints);
  }
  std::vector<int32_t> requests(positions.numel(), 0);
  std::array<std::vector<int32_t>, 2> history;
  for (auto& lengths : history) {
    lengths.resize(batch);
  }
  for (int32_t seq = 0; seq < batch; ++seq) {
    std::fill(requests.begin() + prefix[seq],
              requests.begin() + prefix[seq + 1],
              seq);
    const int32_t end = begins[seq] + (prefix[seq + 1] - prefix[seq]);
    history[0][seq] = end;
    history[1][seq] = end / 2;
  }
  pack(shared.query_requests, requests);
  pack(shared.index_history[0], history[0]);
  pack(shared.index_history[1], history[1]);
  CHECK_EQ(offset, metadata_size);
  shared.compression_metadata.copy_(staging, /*non_blocking=*/true);
}

void prepare_block_tables(Csa2Context& shared,
                          const ModelInputParams& input,
                          const torch::Device& device,
                          int64_t kv_seq_len_capacity) {
  const int64_t batch = input.meta.num_sequences;
  CHECK_GE(kv_seq_len_capacity, 0);
  std::vector<torch::Tensor> logical_tables;
  if (const torch::Tensor* swa = input.host_block_tables.find(BlockType::SWA);
      swa != nullptr) {
    logical_tables.push_back(*swa);
    if (const torch::Tensor* kv = input.host_block_tables.find(BlockType::KV);
        kv != nullptr) {
      logical_tables.push_back(*kv);
    }
  }
  // Window-only drafts export SWA alone; history-bearing models share one KV
  // table across all compression ratios.
  CHECK((batch == 0 || !logical_tables.empty()) && logical_tables.size() <= 2)
      << "V4.1 expects logical [SWA, KV] block tables (SWA only for drafts); "
         "only an empty batch may omit them.";
  for (const auto& table : logical_tables) {
    CHECK_EQ(table.dim(), 2);
    CHECK_GE(table.size(0), shared.num_sequences);
    CHECK_LE(table.size(0), batch);
    CHECK(shared.num_sequences == 0 || table.size(1) > 0);
  }
  auto& tables = shared.block_tables;
  if (kv_seq_len_capacity == 0) {
    tables.clear();
    tables.reserve(logical_tables.size());
    for (size_t group = 0; group < logical_tables.size(); ++group) {
      auto rows = logical_tables[group].to(device, torch::kInt32);
      if (rows.size(0) < batch) {
        auto padded = torch::zeros({batch, rows.size(1)}, rows.options());
        padded.narrow(0, 0, rows.size(0)).copy_(rows);
        rows = std::move(padded);
      } else if (group == 1) {
        // Score selection addresses KV pages with the logical table width.
        rows = rows.contiguous();
      }
      tables.emplace_back(std::move(rows));
    }
    shared.swa_block_table = tables.empty() ? torch::Tensor() : tables[0];
    return;
  }
  if (tables.empty()) {
    tables.reserve(logical_tables.size());
    for (size_t group = 0; group < logical_tables.size(); ++group) {
      const int64_t columns = std::max<int64_t>(
          logical_tables[group].size(1),
          (kv_seq_len_capacity + kDeepseekV41MluKVBlockSize - 1) /
              kDeepseekV41MluKVBlockSize);
      tables.emplace_back(torch::zeros(
          {batch, columns},
          torch::TensorOptions().device(device).dtype(torch::kInt32)));
    }
  }
  CHECK_EQ(tables.size(), logical_tables.size());
  for (size_t group = 0; group < tables.size(); ++group) {
    const auto source = logical_tables[group].to(torch::kInt32);
    auto& target = tables[group];
    CHECK(target.device() == device);
    CHECK_EQ(target.size(0), batch);
    CHECK_LE(source.size(0), batch);
    target.zero_();
    CHECK_LE(source.size(1), target.size(1));
    if (group == 0 && source.size(1) > 0) {
      auto columns =
          torch::arange(target.size(1), source.options().dtype(torch::kInt64))
              .remainder(source.size(1));
      target.slice(0, 0, source.size(0)).copy_(source.index_select(1, columns));
    } else {
      target.slice(0, 0, source.size(0))
          .slice(1, 0, source.size(1))
          .copy_(source);
    }
  }
  if (!tables.empty()) {
    shared.swa_block_table =
        tables[0].slice(1, 0, std::max<int64_t>(1, logical_tables[0].size(1)));
    // Captured compression uses the expanded table without a logical wrap.
    // All pages it can access must lie in that absolute-page extent.
    for (int32_t seq = 0; seq < shared.num_sequences; ++seq) {
      const int32_t count =
          shared.host_query_prefix[seq + 1] - shared.host_query_prefix[seq];
      CHECK_LE(static_cast<int64_t>(shared.host_chunk_begins[seq]) + count,
               tables[0].size(1) * kDeepseekV41MluKVBlockSize);
    }
  }
}

SwaReplaySuffix build_replay_suffix(const ModelInputParams& input,
                                    int32_t window) {
  SwaReplaySuffix suffix;
  const int32_t batch = input.meta.num_sequences;
  suffix.lengths.reserve(batch);
  suffix.dropped.reserve(batch);
  for (int32_t seq = 0; seq < batch; ++seq) {
    const int32_t length = input.get_q_seq_len(seq);
    const int32_t keep = std::min(length, window);
    suffix.lengths.emplace_back(keep);
    suffix.dropped.emplace_back(length - keep);
  }
  suffix.rows.reserve(
      std::accumulate(suffix.lengths.begin(), suffix.lengths.end(), 0));
  for (int32_t seq = 0; seq < batch; ++seq) {
    const int32_t end = input.attention.host.q_seq_lens[seq + 1];
    for (int32_t row = end - suffix.lengths[seq]; row < end; ++row) {
      suffix.rows.emplace_back(row);
    }
  }
  return suffix;
}

}  // namespace

std::optional<SwaReplayPlan> plan_swa_replay(const ModelInputParams& input,
                                             int32_t window,
                                             ProcessGroup* dp_group) {
  if (input.enable_graph) {
    return std::nullopt;
  }
  const bool prefill = input.meta.batch_forward_type.no_decode() &&
                       !input.is_spec_verify &&
                       !input.use_dflash_proposal_attention &&
                       input.meta.num_speculative_tokens == 0;
  const auto& parallel = input.parallel;
  const auto& raw = parallel.raw_dp_global_token_nums.empty()
                        ? parallel.dp_global_token_nums
                        : parallel.raw_dp_global_token_nums;
  const bool distributed = dp_group && dp_group->world_size() > 1;
  if (distributed) {
    CHECK_EQ(raw.size(), static_cast<size_t>(dp_group->world_size()));
    // Only replicated metadata can rule out the collective for every rank.
    if (*std::max_element(raw.begin(), raw.end()) <= window) {
      return std::nullopt;
    }
    if (!parallel.dp_is_decode.empty()) {
      CHECK_EQ(parallel.dp_is_decode.size(), raw.size());
      for (size_t rank = 0; rank < raw.size(); ++rank) {
        if (raw[rank] > 0 && parallel.dp_is_decode[rank]) {
          return std::nullopt;
        }
      }
    }
  } else if (!prefill || input.meta.q_max_seq_len <= window) {
    return std::nullopt;
  }

  // One vote also supplies MoE's retained row count. Idle shards vote zero;
  // an active mixed, decode or verify shard vetoes compaction for everyone.
  constexpr int32_t kSkipReplay = -1;
  SwaReplayPlan plan;
  int32_t retained = distributed ? raw.at(dp_group->rank()) : 0;
  if (prefill && input.meta.q_max_seq_len > window && has_request_rows(input) &&
      (!distributed || retained > 0)) {
    plan.suffix = build_replay_suffix(input, window);
    retained = static_cast<int32_t>(plan.suffix.rows.size());
  } else if (!prefill && retained > 0) {
    retained = kSkipReplay;
  }
  if (!distributed) {
    if (plan.suffix.rows.empty()) {
      return std::nullopt;
    }
    if (!raw.empty()) {
      plan.dp_counts.emplace_back(retained);
    }
    return plan;
  }

  const auto local = torch::tensor(
      {retained},
      torch::TensorOptions().device(dp_group->device()).dtype(torch::kInt32));
  const auto counts = dp_group->allgather_base_sync(local).cpu().contiguous();
  const auto* data = counts.data_ptr<int32_t>();
  plan.dp_counts.assign(data, data + raw.size());
  if (plan.dp_counts == raw ||
      std::find(plan.dp_counts.begin(), plan.dp_counts.end(), kSkipReplay) !=
          plan.dp_counts.end()) {
    return std::nullopt;
  }
  return plan;
}

SwaReplayRows::SwaReplayRows(const SwaReplaySuffix& suffix,
                             const torch::Device& device,
                             const mlu_v4_cp::DeepseekV4CpContext* source,
                             const mlu_v4_cp::DeepseekV4CpContext* target) {
  const auto options =
      torch::TensorOptions().device(device).dtype(torch::kInt64);
  if (!source) {
    local_indices_ = torch::tensor(suffix.rows, options);
    if (target) {
      local_indices_ =
          local_indices_.index_select(0, target->local_row_indices);
    }
    return;
  }
  group_ = source->cp_group;
  const auto& geometry = source->geometry;
  std::vector<int32_t> ends;
  std::partial_sum(geometry.tokens_per_rank.begin(),
                   geometry.tokens_per_rank.end(),
                   std::back_inserter(ends));
  counts_.resize(ends.size(), 0);
  std::vector<int64_t> local, restore;
  local.reserve(suffix.rows.size());
  restore.reserve(suffix.rows.size());
  std::vector<int32_t> owners;
  owners.reserve(suffix.rows.size());
  for (int64_t row : suffix.rows) {
    const int64_t packed = geometry.restore_indices.at(row);
    const int32_t owner = static_cast<int32_t>(
        std::upper_bound(ends.begin(), ends.end(), packed) - ends.begin());
    owners.emplace_back(owner);
    restore.emplace_back(counts_.at(owner)++);
    if (owner == source->cp_rank) {
      local.emplace_back(packed - (owner ? ends[owner - 1] : 0));
    }
  }
  std::partial_sum(counts_.begin(), counts_.end(), ends.begin());
  for (size_t i = 0; i < restore.size(); ++i) {
    restore[i] += owners[i] ? ends[owners[i] - 1] : 0;
  }
  local_indices_ = torch::tensor(local, options);
  restore_indices_ = torch::tensor(restore, options);
  if (target) {
    restore_indices_ =
        restore_indices_.index_select(0, target->local_row_indices);
  }
}

torch::Tensor SwaReplayRows::select(const torch::Tensor& tensor) const {
  auto retained = tensor.index_select(0, local_indices_);
  if (!group_) {
    return retained;
  }
  return parallel_state::gather(retained, group_, counts_)
      .index_select(0, restore_indices_);
}

void prepare_prefix_replay(Csa2Context& shared,
                           const ModelInputParams& input,
                           int32_t window,
                           const mlu_v4_cp::DeepseekV4CpContext* cp) {
  if (uses_decode_attention(input) || !has_request_rows(input)) {
    return;
  }
  const auto& table = input.host_block_tables.at(BlockType::SWA);
  CHECK(table.device().is_cpu());
  const auto pages = table.accessor<int32_t, 2>();
  const auto& prefix = shared.host_query_prefix;
  const auto& begins = shared.host_chunk_begins;
  const int32_t batch = shared.num_sequences;
  std::vector<int32_t> floors(batch, 0);
  bool active = false;
  for (int32_t seq = 0; seq < batch; ++seq) {
    if (begins[seq] == 0 || prefix[seq] == prefix[seq + 1]) {
      continue;
    }
    // Normal eviction never removes a block intersecting the previous
    // window. During replay the first private block starts after that bound.
    int32_t col = 0;
    while (col < table.size(1) && pages[seq][col] < 0) {
      ++col;
    }
    CHECK_LT(col, table.size(1));
    const int32_t start = col * kDeepseekV41MluKVBlockSize;
    if (start > std::max(begins[seq] - window, 0)) {
      CHECK_LE(start, begins[seq]);
      floors[seq] = start;
      active = true;
    }
  }
  if (!active) {
    return;
  }

  // Attention still sees all rows. Remap the compressor's input once for
  // all source layers, including chunks entirely inside the shared prefix.
  std::vector<int32_t> starts(batch);
  std::vector<int32_t> rows;
  rows.reserve(prefix.back());
  std::array<std::vector<int32_t>, 2> offsets;
  for (auto& values : offsets) {
    values.resize(batch + 1, 0);
  }
  for (int32_t seq = 0; seq < batch; ++seq) {
    const int32_t end = begins[seq] + prefix[seq + 1] - prefix[seq];
    starts[seq] =
        floors[seq] ? std::min(end, floors[seq] + window) : begins[seq];
    for (int32_t ratio : {1, 2}) {
      auto& values = offsets[ratio - 1];
      values[seq + 1] = values[seq] + pooled_rows(starts[seq], end, ratio);
    }
    for (int32_t row = prefix[seq + 1] - (end - starts[seq]);
         row < prefix[seq + 1];
         ++row) {
      rows.emplace_back(
          cp ? static_cast<int32_t>(cp->geometry.restore_indices.at(row))
             : row);
    }
  }
  const auto options = shared.query_prefix.options();
  shared.swa_replay_floors = torch::tensor(floors, options);
  shared.compress_begins = torch::tensor(starts, options);
  shared.compress_rows = torch::tensor(rows, options);
  for (size_t i = 0; i < offsets.size(); ++i) {
    shared.compressed[i].prefix = torch::tensor(offsets[i], options);
  }
}

void compact_consumer_metadata(Csa2Context& shared,
                               const SwaReplaySuffix& suffix,
                               const SwaReplayRows& rows,
                               const torch::Tensor& global_rows,
                               const mlu_v4_cp::DeepseekV4CpContext* target) {
  // Top-K values are absolute global KV positions on MLU. Only the query axis
  // moves.
  const int64_t source_rows = shared.packed_topk.size(0);
  shared.packed_topk = rows.select(shared.packed_topk);
  shared.packed_candidates = rows.select(shared.packed_candidates);
  if (shared.packed_topk.size(0) > source_rows) {
    // Ragged CP redistribution can increase one rank's local row count.
    namespace bangc = kernel::mlu::bangc;
    const int64_t bytes =
        bangc::score_select_workspace(shared.packed_topk.size(0),
                                      shared.num_sequences,
                                      bangc::ScoreSelectMode::FILTER,
                                      bangc::ScoreSelectPhase::PREFILL);
    if (bytes > shared.select_workspace.numel()) {
      shared.select_workspace =
          torch::empty({bytes}, shared.select_workspace.options());
    }
  }
  auto& prefix = shared.host_query_prefix;
  std::vector<int32_t> floors(suffix.lengths.size(), 0);
  std::vector<int32_t> requests;
  requests.reserve(suffix.rows.size());
  for (size_t seq = 0; seq < suffix.lengths.size(); ++seq) {
    prefix[seq + 1] = prefix[seq] + suffix.lengths[seq];
    shared.host_chunk_begins[seq] += suffix.dropped[seq];
    if (suffix.dropped[seq] > 0) {
      floors[seq] = shared.host_chunk_begins[seq];
    }
    requests.insert(
        requests.end(), suffix.lengths[seq], static_cast<int32_t>(seq));
  }
  const auto ints = global_rows.options().dtype(torch::kInt32);
  auto retained_floors = torch::tensor(floors, ints);
  shared.swa_replay_floors =
      shared.swa_replay_floors.defined()
          ? torch::maximum(shared.swa_replay_floors, retained_floors)
          : retained_floors;
  shared.query_prefix = torch::tensor(prefix, ints);
  shared.chunk_begins = torch::tensor(shared.host_chunk_begins, ints);
  shared.query_requests = torch::tensor(requests, ints);
  if (target) {
    shared.query_requests =
        shared.query_requests.index_select(0, target->local_row_indices);
  }
  shared.num_valid_input_rows.fill_(shared.query_requests.numel());
}

bool uses_decode_attention(const ModelInputParams& input) {
  return input.meta.batch_forward_type.is_decode() || input.is_spec_verify ||
         input.use_dflash_proposal_attention;
}

void prepare_selection(Csa2Context& shared,
                       int64_t rows,
                       int64_t batch,
                       bool has_candidates,
                       kernel::mlu::bangc::ScoreSelectPhase phase,
                       const torch::TensorOptions& options) {
  if (shared.packed_topk.defined()) {
    CHECK_EQ(shared.packed_topk.size(0), rows);
    return;
  }
  namespace bangc = kernel::mlu::bangc;
  using Mode = bangc::ScoreSelectMode;
  const torch::DeviceGuard guard(options.device());
  const auto ints = options.dtype(torch::kInt32);
  shared.packed_topk = torch::empty({rows, 512}, ints);
  int64_t bytes = bangc::score_select_workspace(rows, batch, Mode::NONE, phase);
  if (has_candidates) {
    shared.packed_candidates = torch::empty({rows, 2048}, ints);
    for (Mode mode : {Mode::SOURCE, Mode::FILTER}) {
      bytes = std::max(bytes,
                       bangc::score_select_workspace(rows, batch, mode, phase));
    }
  }
  shared.select_workspace = torch::empty({bytes}, options.dtype(torch::kUInt8));
}

void prepare_workspace(Csa2Context& shared,
                       const ModelInputParams& input,
                       const ModelArgs& args,
                       int64_t query_capacity,
                       const torch::TensorOptions& options) {
  if (!uses_decode_attention(input)) {
    return;
  }
  if (input.enable_graph && !args.index_source_layer_ids().empty()) {
    prepare_selection(shared,
                      query_capacity,
                      input.meta.num_sequences,
                      args.candidate_source_layer_id() >= 0,
                      kernel::mlu::bangc::ScoreSelectPhase::DECODE,
                      options);
  }
}

void prepare_metadata(Csa2Context& shared,
                      const ModelInputParams& input,
                      const torch::Tensor& positions,
                      int32_t num_sequences,
                      int64_t kv_seq_len_capacity) {
  prepare_compress_metadata(shared, input, positions, num_sequences);
  prepare_block_tables(shared, input, positions.device(), kv_seq_len_capacity);
}
}  // namespace xllm::layer::deepseek_v41
