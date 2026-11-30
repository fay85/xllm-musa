/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "core/layers/musa/deepseek_v4/deepseek_v4_pcp_context.h"

#include <glog/logging.h>
#include <musa_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>

#include "core/framework/parallel_state/musa_process_group.h"
#include "core/layers/musa/deepseek_v4/deepseek_v4_pd_reduce_scatter_policy.h"

namespace xllm::layer::dsv4_musa_pcp {
namespace {

constexpr int32_t kSupportedCpSize = 2;
// Minimum rows per group; shorter prompts stay on the plain TP+SP path.
constexpr int64_t kMinRowsPerGroup = 1024;
// Row alignment for the split point (matches the SP row quantisation the
// attention kernels expect).
constexpr int64_t kRowAlignment = 128;

void broadcast_rows(torch::Tensor& rows,
                    const Context& context,
                    int32_t root_rank) {
  auto* musa_group = dynamic_cast<ProcessGroupImpl*>(context.cross_group);
  CHECK(musa_group != nullptr);
  CHECK_EQ(musa_group->world_size(), kSupportedCpSize);
  musa_group->broadcast_on_compute_stream(rows, root_rank);
}

void synchronize_peer_groups(const Context& context) {
  CHECK(context.global_group != nullptr);
  const char* setting = std::getenv("XLLM_DSV4_PCP_EVENT_GATHER");
  const bool event_gather_enabled =
      setting != nullptr && std::string(setting) == "1";
  if (!event_gather_enabled) {
    CHECK_EQ(musaDeviceSynchronize(), musaSuccess);
    return;
  }

  // The CP collectives are enqueued on the caller's compute stream by
  // broadcast_on_compute_stream().  In this mode the collective work handle
  // is still waited on by that wrapper, so the extra device-wide fence here
  // is not needed.  Keep this switch opt-in: the legacy fence remains the
  // default for producers that use an auxiliary stream.
  LOG_FIRST_N(INFO, 4)
      << "[DSV4_PCP_EVENT_GATHER] skip device-wide rendezvous fence";
}

bool pcp_env_enabled() {
  const char* setting = std::getenv("XLLM_DSV4_PCP");
  return setting != nullptr && std::string(setting) == "1";
}

// Causal prefill cost model, mirroring musa_pcp::rank_cost: rows plus
// attention pairs over the causal history.  The later group additionally
// writes the earlier group's K/V rows into its cache.
double group_cost(int64_t begin, int64_t end) {
  const double rows = static_cast<double>(end - begin);
  const double first_keys = static_cast<double>(begin);
  const double last_keys = static_cast<double>(end);
  const double pairs = 0.5 * (last_keys * last_keys - first_keys * first_keys);
  return rows + 9.4e-6 * pairs;
}

int64_t balanced_front_rows(int64_t total_rows) {
  int64_t best_rows = 0;
  double best_gap = std::numeric_limits<double>::max();
  for (int64_t rows = kMinRowsPerGroup; rows + kMinRowsPerGroup <= total_rows;
       rows += kRowAlignment) {
    const double gap =
        std::abs(group_cost(0, rows) - group_cost(rows, total_rows));
    if (gap < best_gap) {
      best_gap = gap;
      best_rows = rows;
    }
  }
  return best_rows;
}

torch::Tensor indices_to_device(const std::vector<int64_t>& indices,
                                const torch::Device& device) {
  return torch::tensor(indices,
                       torch::TensorOptions().dtype(torch::kInt64))
      .to(device);
}

// Preserve arbitrary trailing dimensions: KV can be [rows, 1, head_dim],
// hidden can be [rows, hc, hidden], and token IDs have only one dimension.
torch::Tensor exchange_partitioned_rows(
    const torch::Tensor& rows,
    const std::vector<std::array<int64_t, 2>>& counts,
    const Context& context) {
  CHECK(rows.defined());
  CHECK_GT(rows.dim(), 0);
  CHECK(!counts.empty());
  CHECK_GE(context.cp_rank, 0);
  CHECK_LT(context.cp_rank, kSupportedCpSize);
  std::array<int64_t, 2> totals{0, 0};
  for (const auto& count : counts) {
    CHECK_GE(count[0], 0);
    CHECK_GE(count[1], 0);
    totals[0] += count[0];
    totals[1] += count[1];
  }
  CHECK_EQ(rows.size(0), totals[static_cast<size_t>(context.cp_rank)]);
  const torch::Tensor send_buffer = rows.contiguous();
  auto front_shape = rows.sizes().vec();
  auto back_shape = front_shape;
  front_shape[0] = totals[0];
  back_shape[0] = totals[1];
  torch::Tensor front = context.cp_rank == 0
                            ? send_buffer
                            : torch::empty(front_shape, rows.options());
  torch::Tensor back = context.cp_rank == 1
                           ? send_buffer
                           : torch::empty(back_shape, rows.options());
  // Counts are derived from the same immutable layout on both CP groups.
  // Zero-sized collectives are skipped identically by every participating rank.
  if (totals[0] > 0) {
    broadcast_rows(front, context, /*root_rank=*/0);
  }
  if (totals[1] > 0) {
    broadcast_rows(back, context, /*root_rank=*/1);
  }
  std::vector<torch::Tensor> sequence_parts;
  sequence_parts.reserve(2 * counts.size());
  std::array<int64_t, 2> offsets{0, 0};
  for (const auto& count : counts) {
    sequence_parts.emplace_back(front.narrow(/*dim=*/0, offsets[0], count[0]));
    sequence_parts.emplace_back(back.narrow(/*dim=*/0, offsets[1], count[1]));
    offsets[0] += count[0];
    offsets[1] += count[1];
  }
  return torch::cat(sequence_parts, /*dim=*/0);
}

}  // namespace

bool enabled() { return pcp_env_enabled(); }

void build_context(int64_t total_rows,
                   const ParallelArgs& parallel_args,
                   const torch::Tensor& global_tokens,
                   std::optional<Context>* context) {
  context->reset();
  // Graph capture replays a synthetic prefill with internal buffers; a p2p
  // collective on the capturing stream is rejected by MCCL outright.
  if (::xllm::kernel::musa::is_stream_capturing()) {
    return;
  }
  ProcessGroup* cross_group = parallel_args.cp_group_;
  const int32_t cp_size = parallel_args.cp_size();
  if (!pcp_env_enabled() || cross_group == nullptr ||
      cp_size != kSupportedCpSize) {
    return;
  }
  CHECK_EQ(cross_group->world_size(), cp_size)
      << "DeepSeek-V4 PCP requires a cross-group communicator sized cp_size.";
  // Empty batches, graph probes, and DSpark draft forwards (a handful of
  // tokens through the same model layer) never enter PCP: they publish no KV
  // to the decode side, and their shapes do not fit the two-group exchange.
  // Real prefill prompts below the split threshold also stay out; their KV
  // handoff is covered by the front group's full-prompt cache write below.
  if (total_rows < kMinRowsPerGroup) {
    return;
  }
  // Prompts too short to balance still split at the midpoint: every rank
  // keeps at least one valid row (empty groups break zero-work kernels down
  // the MoE/attention stack), and the bidirectional KV exchange below makes
  // both caches complete either way.
  ProcessGroup* moe_group = parallel_args.moe_tp_group_;
  const int64_t global_tp_size =
      parallel_args.tp_group_->world_size() * cp_size;
  const bool uniform_moe_rows = parallel_args.ep_size() == 1 &&
                                moe_group != nullptr &&
                                moe_group->world_size() == global_tp_size &&
                                total_rows % global_tp_size == 0;
  // Equal global rank ranges let MoE return only each rank's rows with the
  // same native reduce-scatter already used by TP8 prefill. The compressor
  // continuation contract carries partial C128 blocks across the midpoint.
  const int64_t front_rows =
      uniform_moe_rows || total_rows < 2 * kMinRowsPerGroup
          ? total_rows / 2
          : balanced_front_rows(total_rows);
  if (front_rows < 0 || front_rows >= total_rows) {
    return;
  }
  Context value;
  value.cross_group = cross_group;
  value.global_group = parallel_args.process_group_;
  value.moe_group = moe_group;
  value.global_input_ids = global_tokens;
  CHECK(value.global_group != nullptr);
  CHECK_EQ(value.global_group->world_size(), global_tp_size);
  value.cp_rank = cross_group->rank();
  value.cp_size = cp_size;
  value.front_rows = front_rows;
  value.total_rows = total_rows;

  // Group-local SP: every rank of the group runs the group's token range
  // through the existing TP sequence-parallel split inside the group-local
  // tp_group (width world/cp under CP).
  dsv4_musa_sp::DeepseekV4SPContext group_sp;
  group_sp.process_group = parallel_args.tp_group_;
  group_sp.rank =
      parallel_args.tp_group_ != nullptr ? parallel_args.tp_group_->rank() : 0;
  group_sp.world_size = parallel_args.tp_group_ != nullptr
                            ? parallel_args.tp_group_->world_size()
                            : 1;
  const int64_t group_rows_count = group_rows(value);
  CHECK_GT(group_rows_count, 0) << "DeepSeek-V4 PCP group has negative rows.";
  group_sp.total_tokens = group_rows_count;
  group_sp.local_tokens = std::max<int64_t>(
      (group_rows_count + group_sp.world_size - 1) / group_sp.world_size, 1);
  group_sp.global_row_start = value.cp_rank == 0 ? 0 : front_rows;
  // local_offset stays GROUP-RELATIVE (local_shard/pad_local assume it lies
  // inside [0, total_tokens)); attention adds global_row_start wherever an
  // absolute prompt position is needed (RoPE slices, causal query starts).
  group_sp.local_offset = std::min<int64_t>(
      static_cast<int64_t>(group_sp.rank) * group_sp.local_tokens,
      group_rows_count);
  group_sp.local_valid_tokens = std::max<int64_t>(
      0,
      std::min<int64_t>(group_sp.local_tokens,
                        group_rows_count - group_sp.local_offset));
  if (global_tokens.defined() && global_tokens.numel() == total_rows) {
    group_sp.global_input_ids = shard_rows(global_tokens, value).contiguous();
  }
  if (uniform_moe_rows) {
    auto global_sp = group_sp;
    global_sp.process_group = value.global_group;
    global_sp.rank = value.global_group->rank();
    global_sp.world_size = value.global_group->world_size();
    global_sp.total_tokens = total_rows;
    global_sp.global_row_start = 0;
    global_sp.local_offset = global_sp.rank * global_sp.local_tokens;
    global_sp.global_input_ids = global_tokens;
    CHECK_EQ(global_sp.local_tokens * global_sp.world_size, total_rows);
    CHECK_EQ(global_sp.local_offset,
             group_sp.global_row_start + group_sp.local_offset);
    value.global_sp = std::move(global_sp);
  }
  value.group_sp = std::move(group_sp);
  *context = std::move(value);
  LOG_FIRST_N(INFO, 1) << "[DSV4_PCP] cp_rank=" << context->value().cp_rank
                       << " front_rows=" << front_rows
                       << " total_rows=" << total_rows
                       << " group_rows=" << group_rows_count << " sp_local="
                       << context->value().group_sp->local_valid_tokens << "/"
                       << context->value().group_sp->local_tokens;
}

void build_batch_context(const SequenceLayout& layout,
                         const ParallelArgs& parallel_args,
                         const torch::Tensor& global_tokens,
                         std::optional<Context>* context) {
  CHECK(context != nullptr);
  context->reset();
  const char* setting = std::getenv("XLLM_DSV4_PCP_PER_SEQUENCE");
  constexpr int32_t kSupportedTpSize = 4;
  constexpr int32_t kWorldSize = kSupportedCpSize * kSupportedTpSize;
  if (setting == nullptr || std::string(setting) != "1" ||
      !pcp_env_enabled() || ::xllm::kernel::musa::is_stream_capturing() ||
      layout.spans().size() != 2 || !global_tokens.defined() ||
      global_tokens.dim() != 1 ||
      global_tokens.numel() != layout.total_rows() ||
      parallel_args.cp_size() != kSupportedCpSize ||
      parallel_args.ep_size() != 1 || parallel_args.cp_group_ == nullptr ||
      parallel_args.tp_group_ == nullptr ||
      parallel_args.process_group_ == nullptr ||
      parallel_args.moe_tp_group_ == nullptr) {
    return;
  }
  ProcessGroup* cross_group = parallel_args.cp_group_;
  ProcessGroup* tp_group = parallel_args.tp_group_;
  ProcessGroup* global_group = parallel_args.process_group_;
  ProcessGroup* moe_group = parallel_args.moe_tp_group_;
  if (cross_group->world_size() != kSupportedCpSize ||
      tp_group->world_size() != kSupportedTpSize ||
      global_group->world_size() != kWorldSize ||
      moe_group->world_size() != kWorldSize) {
    return;
  }
  const int32_t cp_rank = cross_group->rank();
  const int32_t tp_rank = tp_group->rank();
  if (cp_rank < 0 || cp_rank >= kSupportedCpSize || tp_rank < 0 ||
      tp_rank >= kSupportedTpSize ||
      global_group->rank() != cp_rank * kSupportedTpSize + tp_rank ||
      moe_group->rank() != global_group->rank()) {
    return;
  }
  const auto front_count = layout.group_rows(/*cp_rank=*/0);
  const auto own_count = layout.group_rows(cp_rank);
  const auto restore = layout.restore_indices(/*max_rows=*/layout.total_rows());
  if (!front_count.has_value() || !own_count.has_value() ||
      !restore.has_value()) {
    return;
  }

  Context value;
  value.cross_group = cross_group;
  value.global_group = global_group;
  value.moe_group = moe_group;
  value.cp_rank = cp_rank;
  value.cp_size = kSupportedCpSize;
  value.front_rows = *front_count;
  value.total_rows = layout.total_rows();
  value.global_input_ids = global_tokens;
  value.batch_layout = layout;

  std::vector<int64_t> group_indices;
  group_indices.reserve(static_cast<size_t>(*own_count));
  for (const auto& span : layout.spans()) {
    const int64_t start = span.packed_start +
                          (cp_rank == 0 ? 0 : span.front_rows);
    const int64_t count = cp_rank == 0 ? span.front_rows
                                      : span.length - span.front_rows;
    for (int64_t row = 0; row < count; ++row) {
      group_indices.emplace_back(start + row);
    }
  }
  CHECK_EQ(static_cast<int64_t>(group_indices.size()), *own_count);
  value.batch_group_indices =
      indices_to_device(group_indices, global_tokens.device());
  value.batch_restore_indices =
      indices_to_device(*restore, global_tokens.device());

  dsv4_musa_sp::DeepseekV4SPContext group_sp;
  group_sp.process_group = tp_group;
  group_sp.rank = tp_rank;
  group_sp.world_size = kSupportedTpSize;
  group_sp.total_tokens = *own_count;
  group_sp.local_tokens = layout.rank_capacity();
  group_sp.local_offset = std::min<int64_t>(
      static_cast<int64_t>(tp_rank) * group_sp.local_tokens, *own_count);
  group_sp.local_valid_tokens = std::max<int64_t>(
      0, std::min<int64_t>(group_sp.local_tokens,
                           *own_count - group_sp.local_offset));
  // This field is no longer a valid global position for a batch. Consumers
  // must use batch_layout.rank_spans()/local_rows_from_global() instead.
  group_sp.global_row_start = 0;
  group_sp.global_input_ids =
      global_tokens.index_select(/*dim=*/0, value.batch_group_indices);
  value.batch_local_indices = value.batch_group_indices.narrow(
      /*dim=*/0, group_sp.local_offset, group_sp.local_valid_tokens);
  value.group_sp = std::move(group_sp);
  // Uniform single-sequence ReduceScatter relies on contiguous rank ranges.
  // This batch has a different permutation; never populate the old fast-path
  // marker, even when front/back counts happen to be equal.
  value.global_sp = std::nullopt;
  const char* moe_setting =
      std::getenv("XLLM_DSV4_PCP_BATCH_MOE_REDUCE_SCATTER");
  if (moe_setting != nullptr && std::string(moe_setting) == "1" &&
      dsv4_pd_reduce_scatter_enabled() &&
      dsv4_pd_reduce_scatter_eligible(layout.padded_rows(),
                                      layout.rank_capacity(),
                                      kWorldSize,
                                      /*prefill=*/true,
                                      /*bf16=*/true,
                                      /*skip_gather=*/false)) {
    dsv4_musa_sp::DeepseekV4SPContext moe_sp;
    moe_sp.process_group = moe_group;
    moe_sp.rank = moe_group->rank();
    moe_sp.world_size = kWorldSize;
    moe_sp.total_tokens = layout.padded_rows();
    moe_sp.local_tokens = layout.rank_capacity();
    // Here valid means transported MoE rows, not real query rows. Padding
    // never enters Attention/cache metadata and is discarded by its owner.
    moe_sp.local_valid_tokens = moe_sp.local_tokens;
    moe_sp.local_offset = moe_sp.rank * moe_sp.local_tokens;
    if (dsv4_musa_sp::long_prefill_rendezvous_enabled(moe_sp)) {
      moe_sp.global_input_ids =
          torch::zeros({layout.padded_rows()}, global_tokens.options());
      moe_sp.global_input_ids.index_copy_(
          /*dim=*/0, value.batch_restore_indices, global_tokens);
      value.batch_moe_rank_sp = std::move(moe_sp);
    }
  }
  *context = std::move(value);
  LOG_FIRST_N(INFO, 8)
      << "[DSV4_PCP_BATCH_LAYOUT] cp_rank=" << cp_rank
      << " tp_rank=" << tp_rank << " sequences=" << layout.spans().size()
      << " rows=" << layout.total_rows()
      << " rank_capacity=" << layout.rank_capacity()
      << " local_valid=" << context->value().group_sp->local_valid_tokens;
}

torch::Tensor local_rows_from_global(const torch::Tensor& global,
                                     const Context& context,
                                     bool pad_to_capacity) {
  CHECK(is_batch(context));
  CHECK(context.group_sp.has_value());
  CHECK(global.defined());
  CHECK_GT(global.dim(), 0);
  CHECK_EQ(global.size(0), context.total_rows);
  CHECK_EQ(global.device(), context.batch_local_indices.device());
  torch::Tensor local =
      global.index_select(/*dim=*/0, context.batch_local_indices);
  if (!pad_to_capacity) {
    return local;
  }
  return dsv4_musa_sp::pad_local(local, context.group_sp.value());
}

torch::Tensor gather_batch_rank_major(const torch::Tensor& local_rows,
                                     const Context& context) {
  CHECK(is_batch(context));
  CHECK(context.group_sp.has_value());
  CHECK(local_rows.defined());
  CHECK_GT(local_rows.dim(), 0);
  const auto& group_sp = context.group_sp.value();
  CHECK(local_rows.size(0) == group_sp.local_tokens ||
        local_rows.size(0) == group_sp.local_valid_tokens);
  torch::Tensor padded = local_rows;
  if (local_rows.size(0) != group_sp.local_tokens) {
    padded = dsv4_musa_sp::pad_local(local_rows, group_sp);
  }
  // Match the validated r6 dependent gather route: prepare receive storage
  // before enqueue and keep the collective/consumer on the compute stream.
  // Every rank sees the same transport order, including any trailing padding
  // within a rank. Only the sequence-major wrapper removes that padding.
  auto* musa_group = dynamic_cast<ProcessGroupImpl*>(context.global_group);
  CHECK(musa_group != nullptr);
  torch::Tensor input = padded.contiguous();
  auto gathered_shape = input.sizes().vec();
  gathered_shape.insert(gathered_shape.begin(), context.global_group->world_size());
  torch::Tensor gathered = torch::empty(gathered_shape, input.options());
  musa_group->allgather_on_compute_stream(input, gathered);
  const torch::Tensor rank_major =
      gathered.flatten(/*start_dim=*/0, /*end_dim=*/1);
  CHECK_EQ(rank_major.size(0), context.batch_layout->padded_rows());
  return rank_major;
}

torch::Tensor gather_batch_group(const torch::Tensor& local_rows,
                                const Context& context) {
  CHECK(is_batch(context));
  CHECK(context.group_sp.has_value());
  const auto& sp = context.group_sp.value();
  static const bool compute_stream_enabled = []() {
    const char* setting =
        std::getenv("XLLM_DSV4_PCP_BATCH_GROUP_GATHER_COMPUTE");
    return setting != nullptr && std::string(setting) == "1";
  }();
  if (!compute_stream_enabled || ::xllm::kernel::musa::is_stream_capturing()) {
    return dsv4_musa_sp::gather_global(local_rows, sp);
  }
  CHECK(local_rows.defined());
  CHECK_GT(local_rows.dim(), 0);
  CHECK_EQ(sp.world_size, 4);
  CHECK_EQ(local_rows.size(0), sp.local_tokens);
  CHECK_GT(sp.total_tokens, 0);
  CHECK_LE(sp.total_tokens, sp.local_tokens * sp.world_size);
  auto* musa_group = dynamic_cast<ProcessGroupImpl*>(sp.process_group);
  CHECK(musa_group != nullptr);
  CHECK_EQ(musa_group->world_size(), sp.world_size);
  // Do not reuse the legacy >=4096 host-rendezvous policy: a packed batch
  // can place 3840 rows in CP0 and 4160 in CP1. Both groups use the same
  // stream contract; allocate receives before enqueue and crop only padding.
  torch::Tensor input = local_rows.contiguous();
  auto shape = input.sizes().vec();
  shape.insert(shape.begin(), sp.world_size);
  torch::Tensor gathered = torch::empty(shape, input.options());
  musa_group->allgather_on_compute_stream(input, gathered);
  LOG_FIRST_N(INFO, 4)
      << "[DSV4_PCP_BATCH_GROUP_GATHER_COMPUTE] cp_rank=" << context.cp_rank
      << " tp_rank=" << sp.rank << " group_rows=" << sp.total_tokens
      << " local_rows=" << sp.local_tokens;
  return gathered.flatten(/*start_dim=*/0, /*end_dim=*/1)
      .narrow(/*dim=*/0, /*start=*/0, sp.total_tokens);
}

torch::Tensor gather_batch_global(const torch::Tensor& local_rows,
                                 const Context& context) {
  const torch::Tensor rank_major = gather_batch_rank_major(local_rows, context);
  CHECK_EQ(rank_major.device(), context.batch_restore_indices.device());
  return rank_major.index_select(/*dim=*/0, context.batch_restore_indices);
}

torch::Tensor shard_rows(const torch::Tensor& global, const Context& context) {
  if (!global.defined()) {
    return global;
  }
  if (is_batch(context)) {
    CHECK_GT(global.dim(), 0);
    CHECK_EQ(global.size(0), context.total_rows);
    CHECK_EQ(global.device(), context.batch_group_indices.device());
    return global.index_select(/*dim=*/0, context.batch_group_indices);
  }
  const int64_t start = context.cp_rank == 0 ? 0 : context.front_rows;
  return global.narrow(/*dim=*/0, start, group_rows(context)).contiguous();
}

torch::Tensor exchange_rows_global_slots(const torch::Tensor& local_rows,
                                         const torch::Tensor& global_slots,
                                         Context& context) {
  CHECK(!is_batch(context))
      << "Batched PCP compression must preserve per-sequence block ranges";
  CHECK(local_rows.defined() && global_slots.defined());
  const int64_t total_rows = global_slots.numel();
  const int64_t local_row_count = local_rows.size(0);
  CHECK_GT(total_rows, local_row_count);
  // The causal split is deliberately unequal. Each group derives the same
  // front/back compressed row counts from its own output and the global map.
  Context compressed_context;
  compressed_context.cross_group = context.cross_group;
  compressed_context.global_group = context.global_group;
  compressed_context.cp_rank = context.cp_rank;
  compressed_context.cp_size = context.cp_size;
  compressed_context.total_rows = total_rows;
  compressed_context.front_rows =
      context.cp_rank == 0 ? local_row_count : total_rows - local_row_count;
  LOG_FIRST_N(INFO, 8) << "[DSV4_PCP_COMP_ROWS] cp_rank=" << context.cp_rank
                       << " front=" << compressed_context.front_rows
                       << " back=" << total_rows - compressed_context.front_rows
                       << " total=" << total_rows;
  // Both groups need complete history before the next chunk. Returning the
  // assembled rows also keeps every cache write aligned with its global slots.
  return relay_kv(local_rows, compressed_context);
}

torch::Tensor exchange_batch_compressed_rows(
    const torch::Tensor& local_rows,
    const torch::Tensor& global_slots,
    int64_t ratio,
    Context& context) {
  CHECK(is_batch(context));
  CHECK(local_rows.defined() && global_slots.defined());
  const auto spans = context.batch_layout->compressed_spans(ratio);
  CHECK(spans.has_value());
  std::vector<std::array<int64_t, 2>> counts;
  counts.reserve(spans->size());
  int64_t expected_rows = 0;
  for (const auto& span : *spans) {
    counts.emplace_back(std::array<int64_t, 2>{
        span.split_block - span.first_block, span.end_block - span.split_block});
    expected_rows += span.end_block - span.first_block;
  }
  CHECK_EQ(global_slots.numel(), expected_rows)
      << "Compressed slots must remain in sequence-major completed-row order";
  return exchange_partitioned_rows(local_rows, counts, context);
}

torch::Tensor relay_kv(torch::Tensor rows, Context& context) {
  if (is_batch(context)) {
    std::vector<std::array<int64_t, 2>> counts;
    counts.reserve(context.batch_layout->spans().size());
    for (const auto& span : context.batch_layout->spans()) {
      counts.emplace_back(std::array<int64_t, 2>{span.front_rows,
                                                span.length - span.front_rows});
    }
    return exchange_partitioned_rows(rows, counts, context);
  }
  // Bidirectional half exchange via two broadcasts.  Raw p2p on the 2-rank
  // group aborts inside MCCL 2.28.9 (unhandled error at ProcessGroupMCCL
  // 3321) on the first real-data exchange inside the attention forward,
  // while broadcast on the same group runs reliably (the TP groups use it
  // constantly).  Each rank broadcasts its own half; both then concatenate
  // in global row order.  The root's own rows are its contribution.
  const bool is_front = context.cp_rank == 0;
  const int64_t front = context.front_rows;
  const int64_t back = context.total_rows - front;
  const int64_t own_rows = rows.size(0);
  CHECK_EQ(own_rows, is_front ? front : back)
      << "PCP relay received unexpected group row count";
  // CP broadcasts and their consumers remain on the compute stream.
  // Tensor storage is reused only after same-stream consumers complete;
  // do not retain a full FFN buffer per layer.
  torch::Tensor send_buffer = rows.contiguous();

  auto front_shape = rows.sizes().vec();
  front_shape[0] = front;
  torch::Tensor front_half =
      is_front ? send_buffer : torch::empty(front_shape, rows.options());
  auto back_shape = rows.sizes().vec();
  back_shape[0] = back;
  torch::Tensor back_half =
      is_front ? torch::empty(back_shape, rows.options()) : send_buffer;

  // Producer writes, CP broadcasts, and the consumer are ordered on the
  // same compute stream. Keep receive storage allocated before enqueue.
  broadcast_rows(front_half, context, /*root_rank=*/0);
  broadcast_rows(back_half, context, /*root_rank=*/1);
  // Both broadcasts and the concatenation use the caller's compute stream.
  // Completion for these local buffers follows compute-stream order.
  return torch::cat({front_half, back_half}, 0);
}
torch::Tensor relay_state(torch::Tensor state, Context& context) {
  // Recurrent compressor/indexer state flows forward inside a chunk (front
  // group's end-of-half state seeds the later group) and back at the chunk
  // boundary (the later group's end-of-chunk state seeds the front group's
  // next chunk).  One call performs the forward leg on the front group and
  // both legs bookkeeping-free on the later group; the chunk-boundary
  // backward leg is relay_state_back.
  if (context.cp_rank == 0) {
    broadcast_rows(state, context, /*root_rank=*/0);
    return state;
  }
  if (!state.defined()) {
    return state;
  }
  torch::Tensor received = torch::empty_like(state);
  broadcast_rows(received, context, /*root_rank=*/0);
  return received;
}

void relay_state_back(torch::Tensor& state_slot, Context& context) {
  // Chunk boundary: the later group just finished the chunk; hand its final
  // recurrent state back so the front group continues the next chunk from
  // the true end-of-chunk state.
  if (context.cp_rank == 1) {
    broadcast_rows(state_slot, context, /*root_rank=*/1);
    return;
  }
  if (!state_slot.defined()) {
    return;
  }
  torch::Tensor received = torch::empty_like(state_slot);
  broadcast_rows(received, context, /*root_rank=*/1);
  state_slot = received;
}

void finish(torch::Tensor& local_hidden_states, Context& context) {
  if (is_batch(context)) {
    // The model has already gathered within TP4. Reconstruct sequence-major
    // order across CP groups before HC head, auxiliary capture, or PULL handoff.
    CHECK_EQ(local_hidden_states.size(0), group_rows(context));
    local_hidden_states = relay_kv(local_hidden_states, context);
    CHECK_EQ(local_hidden_states.size(0), context.total_rows);
    LOG_FIRST_N(INFO, 8) << "[DSV4_PCP_BATCH_FINISH] cp_rank=" << context.cp_rank
                         << " rows=" << local_hidden_states.size(0)
                         << " sequences=" << context.batch_layout->spans().size();
    return;
  }
  if (context.global_sp.has_value()) {
    CHECK_EQ(local_hidden_states.size(0), context.global_sp->local_tokens);
    local_hidden_states = dsv4_musa_sp::gather_global(
        local_hidden_states, context.global_sp.value());
    LOG(INFO) << "[DSV4_PCP_FINISH] exit cp_rank=" << context.cp_rank
              << " local_rows=" << local_hidden_states.size(0)
              << " global_gather=1";
    return;
  }
  // The cross-group communicator pairs corresponding TP ranks in each CP group.
  // Both ranks must enter the same broadcast collective; returning early on
  // the back-group master leaves the front-group broadcast unmatched.
  // Broadcast exchange (p2p on this 2-rank group costs a fixed ~218s inside
  // MCCL 2.28.9 regardless of size; broadcast on the same group is fast).
  // The back rank broadcasts its rows to the front rank; the front rank
  // already has its own.
  LOG(INFO) << "[DSV4_PCP_FINISH] enter cp_rank=" << context.cp_rank
            << " local_rows=" << local_hidden_states.size(0)
            << " front_rows=" << context.front_rows
            << " total_rows=" << context.total_rows;
  synchronize_peer_groups(context);
  if (context.cp_rank == 1) {
    broadcast_rows(local_hidden_states, context, /*root_rank=*/1);
  } else {
    auto back_shape = local_hidden_states.sizes().vec();
    back_shape[0] = context.total_rows - context.front_rows;
    torch::Tensor back =
        torch::empty(back_shape, local_hidden_states.options());
    broadcast_rows(back, context, /*root_rank=*/1);
    local_hidden_states = torch::cat({local_hidden_states, back}, 0);
  }
  // Keep both CP groups on the same full hidden state before the next chunk.
  // Without this second broadcast, CP1 retains only its local rows while CP0
  // advances with the assembled prompt, which deadlocks the next chunk's
  // collective path for long prompts with uneven group sizes.
  if (context.cp_rank == 0) {
    broadcast_rows(local_hidden_states, context, /*root_rank=*/0);
  } else {
    auto full_shape = local_hidden_states.sizes().vec();
    full_shape[0] = context.total_rows;
    torch::Tensor full =
        torch::empty(full_shape, local_hidden_states.options());
    broadcast_rows(full, context, /*root_rank=*/0);
    local_hidden_states = std::move(full);
  }
  synchronize_peer_groups(context);
  LOG(INFO) << "[DSV4_PCP_FINISH] exit cp_rank=" << context.cp_rank
            << " local_rows=" << local_hidden_states.size(0);
}

}  // namespace xllm::layer::dsv4_musa_pcp
