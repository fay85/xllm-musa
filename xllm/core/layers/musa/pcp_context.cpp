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

#include "core/layers/musa/pcp_context.h"

#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <utility>

#include "core/common/types.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/kernels/musa/global_capture_instance.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/ops_api.h"
#include "core/util/env_var.h"

namespace xllm::layer::musa_pcp {
namespace {

thread_local BucketInputs* active_bucket_inputs = nullptr;
thread_local const std::vector<int32_t>* active_single_checkpoint_slots =
    nullptr;
struct PendingDeferredWork {
  c10::intrusive_ptr<c10d::Work> work;
  std::vector<torch::Tensor> keep_alive;
  std::function<void()> post_wait;
};
thread_local std::vector<PendingDeferredWork> active_pending_deferred_works;
std::atomic<bool> active_single_checkpoint_warmup{false};

// Splits land on the 256-row tile of the FP8 prefill GEMMs, where a partial
// tile costs a full one. That also keeps the 64-row Mate GDN chunk partition
// of the unsplit prompt.
constexpr int32_t kRowAlignment = 256;
// Multi-sequence PCP splits each sequence on a 64-token Mate GDN chunk boundary
// so the chunked recurrence across rank 0 and rank 1 matches an unsplit prompt.
constexpr int32_t kBatchRowAlignment = 64;
constexpr int32_t kMinBatchSeqRows = 128;
constexpr int32_t kMinBatchTailRows = 32;
constexpr int32_t kDefaultConvStateLen = 3;
// Handoffs pair the first rank with the second as broadcasts.
constexpr int32_t kSupportedCpSize = 2;
// Prefill cost of a rank relative to its per-row projection and MLP cost:
// causal attention over (query, key) pairs, whose keys include the rows
// already in the cache, and writing the K/V rows of the other rank into its
// cache. Measured for Qwen3.8 FP8 on MTT S5000.
constexpr double kDefaultAttentionCostPerPair = 8.5e-6;
constexpr double kOtherRankKvCostPerRow = 0.04;

double attention_cost_per_pair() {
  static const double cost = []() {
    const char* env = std::getenv("XLLM_MUSA_PCP_ATTN_COST_PER_PAIR");
    if (env != nullptr && env[0] != '\0') {
      char* end = nullptr;
      const double parsed = std::strtod(env, &end);
      if (end != env && parsed > 0.0) {
        return parsed;
      }
    }
    return kDefaultAttentionCostPerPair;
  }();
  return cost;
}

bool pcp_enabled() {
  static const bool enabled = util::get_bool_env("XLLM_MUSA_PCP", true);
  return enabled;
}

bool pcp_multibatch_enabled() {
  return util::get_bool_env("XLLM_MUSA_PCP_MULTIBATCH", true);
}

int32_t num_ranks(const Context& context) {
  return static_cast<int32_t>(context.row_offsets.size()) - 1;
}

int32_t last_rank(const Context& context) { return num_ranks(context) - 1; }

int32_t rows_of(const Context& context, int32_t rank) {
  return context.row_offsets[rank + 1] - context.row_offsets[rank];
}

double rank_cost(int32_t begin,
                 int32_t end,
                 int32_t history_rows,
                 int32_t other_rank_kv_rows) {
  const double rows = static_cast<double>(end - begin);
  const double first_keys = static_cast<double>(history_rows) + begin;
  const double last_keys = static_cast<double>(history_rows) + end;
  const double pairs = 0.5 * (last_keys * last_keys - first_keys * first_keys);
  return rows + attention_cost_per_pair() * pairs +
         kOtherRankKvCostPerRow * other_rank_kv_rows;
}

// Returns the aligned row count of the first rank that best balances both
// ranks, or 0 when the prompt cannot give each rank a chunk. The second rank
// writes the K/V rows of the first inside the layers; the first writes those
// of the second after the layers only when the final state is replicated.
int32_t balanced_first_rows(int32_t num_rows,
                            int32_t history_rows,
                            bool replicate_final_state,
                            int32_t alignment = kRowAlignment,
                            int32_t min_second_rows = 1) {
  int32_t best_rows = 0;
  double best_gap = std::numeric_limits<double>::max();
  for (int32_t rows = alignment; rows + min_second_rows <= num_rows;
       rows += alignment) {
    const int32_t second_rows = num_rows - rows;
    const double first_cost = rank_cost(
        /*begin=*/0,
        rows,
        history_rows,
        /*other_rank_kv_rows=*/replicate_final_state ? second_rows : 0);
    const double second_cost =
        rank_cost(rows, num_rows, history_rows, /*other_rank_kv_rows=*/rows);
    const double gap = std::abs(first_cost - second_cost);
    if (gap < best_gap) {
      best_gap = gap;
      best_rows = rows;
    }
  }
  return best_rows;
}

torch::Tensor slots_of(const Context& context, int32_t rank) {
  if (context.is_batch) {
    return rank == 0 ? context.rank0_slot_mapping : context.rank1_slot_mapping;
  }
  return context.global_slot_mapping.narrow(
      /*dim=*/0,
      /*start=*/context.row_offsets[rank],
      /*length=*/rows_of(context, rank));
}

// The root never consumes what it sends, so only receivers make their stream
// wait for the transfer.

bool pcp_custom_dtype(const torch::Tensor& tensor) {
  if (!tensor.defined() || tensor.numel() == 0 || !tensor.is_musa()) {
    return false;
  }
  const auto dtype = tensor.scalar_type();
  return dtype == torch::kFloat32 || dtype == torch::kFloat16 ||
         dtype == torch::kBFloat16;
}

bool pcp_custom_ar_requested() {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_PCP_CUSTOM_AR", false);
  return enabled;
}

bool pcp_async_deferred_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_PCP_ASYNC_DEFERRED", false);
  return enabled;
}

bool pcp_coalesce_deferred_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_PCP_COALESCE_DEFERRED", true);
  return enabled;
}

bool pcp_use_fp8_kv_wire(torch::ScalarType cache_dtype,
                         torch::ScalarType compute_dtype) {
  static const bool enabled =
      util::get_bool_env("XLLM_MUSA_PCP_FP8_KV_WIRE", true);
  return enabled && !pcp_custom_ar_requested() &&
         cache_dtype == torch::kFloat8_e4m3fn &&
         compute_dtype == torch::kBFloat16;
}

// CP=2 broadcast and allgather, expressed as a sum all-reduce. Chunks stay
// inside the 8MiB custom-allreduce buffer. Both ranks must call together.
std::optional<torch::Tensor> custom_sum(torch::Tensor input,
                                        ProcessGroup* group) {
  if (group == nullptr || !pcp_custom_ar_requested() ||
      !musa_custom_allreduce_enabled(group) || !pcp_custom_dtype(input)) {
    return std::nullopt;
  }
  input = input.contiguous();
  const int64_t elem = static_cast<int64_t>(input.element_size());
  constexpr int64_t kMaxBytes = 8 * 1024 * 1024;
  int64_t align_elems = 1;
  while (align_elems < 16 && (align_elems * elem) % 16 != 0) {
    ++align_elems;
  }
  const int64_t max_elems = (kMaxBytes / elem) / align_elems * align_elems;
  if (max_elems <= 0) {
    return std::nullopt;
  }
  torch::Tensor flat = input.reshape({-1});
  const int64_t bytes = flat.numel() * elem;
  const int64_t padded_bytes = (bytes + 15) & ~static_cast<int64_t>(15);
  if (padded_bytes != bytes) {
    const int64_t padded_elems = padded_bytes / elem;
    torch::Tensor padded = torch::zeros({padded_elems}, flat.options());
    padded.narrow(/*dim=*/0, /*start=*/0, /*length=*/flat.numel()).copy_(flat);
    flat = padded;
  }
  torch::Tensor output = torch::empty_like(flat);
  for (int64_t offset = 0; offset < flat.numel(); offset += max_elems) {
    const int64_t count = std::min(max_elems, flat.numel() - offset);
    torch::Tensor in_slice = flat.narrow(/*dim=*/0, offset, count);
    torch::Tensor out_slice = output.narrow(/*dim=*/0, offset, count);
    const std::optional<torch::Tensor> reduced =
        musa_allreduce_custom(group, in_slice, out_slice);
    if (!reduced.has_value()) {
      CHECK_EQ(offset, 0) << "PCP custom all-reduce failed after a chunk";
      return std::nullopt;
    }
  }
  if (output.numel() != input.numel()) {
    output = output.narrow(/*dim=*/0, /*start=*/0, /*length=*/input.numel());
  }
  return output.view(input.sizes());
}

bool custom_broadcast(torch::Tensor& rows,
                      int32_t root_rank,
                      Context& context) {
  if (!pcp_custom_ar_requested() || !pcp_custom_dtype(rows) ||
      !musa_custom_allreduce_enabled(context.cp_group)) {
    return false;
  }
  const bool root = context.cp_rank == root_rank;
  torch::Tensor input =
      root ? rows.contiguous() : torch::zeros(rows.sizes(), rows.options());
  const std::optional<torch::Tensor> reduced =
      custom_sum(input, context.cp_group);
  CHECK(reduced.has_value())
      << "PCP custom all-reduce failed after the CP group enabled it";
  if (!root) {
    rows.copy_(*reduced);
  }
  context.in_flight_sends.push_back(input);
  context.in_flight_sends.push_back(*reduced);
  LOG_FIRST_N(INFO, 1) << "[PCP_CUSTOM_AR] broadcast"
                       << " root=" << root_rank << " bytes=" << rows.nbytes();
  return true;
}

void broadcast_rows(torch::Tensor& rows, int32_t root_rank, Context& context) {
  if (custom_broadcast(rows, root_rank, context)) {
    return;
  }
  if (context.cp_rank == root_rank) {
    c10::intrusive_ptr<c10d::Work> work =
        context.cp_group->broadcast_async(rows, root_rank);
    context.in_flight_sends.emplace_back(rows);
    if (work.defined()) {
      context.in_flight_send_works.emplace_back(std::move(work));
    }
    return;
  }
  context.cp_group->broadcast(rows, root_rank);
}

void broadcast_cache_rows(torch::Tensor& cache,
                          const torch::Tensor& indices,
                          int32_t root_rank,
                          Context& context,
                          int64_t single_slot_id = -1) {
  if (single_slot_id >= 0 && single_slot_id < cache.size(0) &&
      indices.numel() == 1 && cache.is_contiguous()) {
    // Eager single-sequence path: operate directly on the contiguous cache slot
    // view, eliminating index_select on both ranks and index_put_ on receiver.
    torch::Tensor slot_view = cache.narrow(/*dim=*/0, single_slot_id, 1);
    broadcast_rows(slot_view, root_rank, context);
    return;
  }
  torch::Tensor rows;
  if (context.cp_rank == root_rank) {
    rows = cache.index_select(/*dim=*/0, indices);
  } else {
    std::vector<int64_t> recv_shape = cache.sizes().vec();
    recv_shape[0] = indices.numel();
    rows = torch::empty(recv_shape, cache.options());
  }
  broadcast_rows(rows, root_rank, context);
  if (context.cp_rank != root_rank) {
    cache.index_put_({indices}, rows);
  }
}

void write_kv_rows(const torch::Tensor& kv_rows,
                   const torch::Tensor& slot_mapping,
                   const torch::Tensor& k_cache,
                   const torch::Tensor& v_cache,
                   int64_t num_kv_heads,
                   int64_t head_dim) {
  const int64_t kv_size = num_kv_heads * head_dim;
  xllm::kernel::ReshapePagedCacheParams params;
  params.key = kv_rows.narrow(/*dim=*/-1, /*start=*/0, /*length=*/kv_size)
                   .view({-1, num_kv_heads, head_dim});
  params.value =
      kv_rows.narrow(/*dim=*/-1, /*start=*/kv_size, /*length=*/kv_size)
          .view({-1, num_kv_heads, head_dim});
  params.k_cache = k_cache;
  params.v_cache = v_cache;
  params.slot_mapping = slot_mapping;
  xllm::kernel::reshape_paged_cache(params);
}

}  // namespace

std::vector<int32_t> multibatch_front_lens(
    const std::vector<int32_t>& q_seq_lens,
    const std::vector<int32_t>& kv_seq_lens,
    bool is_prefill,
    bool lengths_are_cumulative) {
  if (lengths_are_cumulative) {
    if (q_seq_lens.size() < 3 || q_seq_lens.size() != kv_seq_lens.size() ||
        q_seq_lens.front() != 0 || kv_seq_lens.front() != 0) {
      return {};
    }
    std::vector<int32_t> queries;
    std::vector<int32_t> keys;
    queries.reserve(q_seq_lens.size() - 1);
    keys.reserve(kv_seq_lens.size() - 1);
    for (size_t b = 1; b < q_seq_lens.size(); ++b) {
      queries.emplace_back(q_seq_lens[b] - q_seq_lens[b - 1]);
      keys.emplace_back(kv_seq_lens[b] - kv_seq_lens[b - 1]);
    }
    return multibatch_front_lens(queries, keys, is_prefill);
  }
  if (!pcp_multibatch_enabled() || q_seq_lens.size() < 2 ||
      q_seq_lens.size() != kv_seq_lens.size()) {
    return {};
  }
  const int32_t max_chunk =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  bool all_single_chunk = is_prefill;
  for (size_t b = 0; b < q_seq_lens.size(); ++b) {
    if (q_seq_lens[b] < kMinBatchSeqRows || kv_seq_lens[b] < q_seq_lens[b]) {
      return {};
    }
    all_single_chunk = all_single_chunk && kv_seq_lens[b] == q_seq_lens[b] &&
                       (max_chunk <= 0 || q_seq_lens[b] < max_chunk);
  }
  const bool replicate_final_state =
      InstanceRole(::xllm::DisaggPDConfig::get_instance().instance_role()) !=
          InstanceRole::PREFILL ||
      KVCacheConfig::get_instance().enable_prefix_cache() || !all_single_chunk;
  std::vector<int32_t> front_lens;
  front_lens.reserve(q_seq_lens.size());
  for (size_t b = 0; b < q_seq_lens.size(); ++b) {
    const int32_t front = balanced_first_rows(q_seq_lens[b],
                                              kv_seq_lens[b] - q_seq_lens[b],
                                              replicate_final_state,
                                              kBatchRowAlignment,
                                              kMinBatchTailRows);
    if (front < kDefaultConvStateLen ||
        q_seq_lens[b] - front < kDefaultConvStateLen) {
      return {};
    }
    front_lens.emplace_back(front);
  }
  if (util::get_bool_env("XLLM_MUSA_PCP_LOCAL_TOKEN_BUCKET", false)) {
    const int32_t stride = static_cast<int32_t>(
        util::get_int_env("XLLM_MUSA_PCP_LOCAL_TOKEN_STRIDE", 1024));
    if (stride > 0 && stride % kBatchRowAlignment == 0) {
      const int64_t total =
          std::accumulate(q_seq_lens.begin(), q_seq_lens.end(), int64_t{0});
      int64_t first =
          std::accumulate(front_lens.begin(), front_lens.end(), int64_t{0});
      const int64_t min_local_cap =
          ((total + 2 * static_cast<int64_t>(stride) - 1) /
           (2 * static_cast<int64_t>(stride))) *
          static_cast<int64_t>(stride);
      const int32_t min_front =
          std::max(kBatchRowAlignment, kDefaultConvStateLen);
      const int32_t min_back =
          std::max(kMinBatchTailRows, kDefaultConvStateLen);
      while (first > min_local_cap) {
        size_t best_idx = front_lens.size();
        int32_t best_slack = 0;
        for (size_t b = 0; b < front_lens.size(); ++b) {
          const int32_t slack = front_lens[b] - min_front;
          if (slack >= kBatchRowAlignment && slack > best_slack) {
            best_slack = slack;
            best_idx = b;
          }
        }
        if (best_idx == front_lens.size()) {
          break;
        }
        front_lens[best_idx] -= kBatchRowAlignment;
        first -= kBatchRowAlignment;
      }
      while (total - first > min_local_cap) {
        size_t best_idx = front_lens.size();
        int32_t best_slack = 0;
        for (size_t b = 0; b < front_lens.size(); ++b) {
          const int32_t back = q_seq_lens[b] - front_lens[b];
          const int32_t slack = back - min_back;
          if (slack >= kBatchRowAlignment && slack > best_slack) {
            best_slack = slack;
            best_idx = b;
          }
        }
        if (best_idx == front_lens.size()) {
          break;
        }
        front_lens[best_idx] += kBatchRowAlignment;
        first += kBatchRowAlignment;
      }
    }
  }
  return front_lens;
}

std::vector<int32_t> multibatch_bucket_capacities(
    const std::vector<int32_t>& q_seq_lens,
    const std::vector<int32_t>& kv_seq_lens,
    bool is_prefill,
    int32_t stride,
    int64_t max_tokens,
    bool lengths_are_cumulative) {
  if (stride <= 0 || stride % kBatchRowAlignment != 0) {
    return {};
  }
  const std::vector<int32_t> front = multibatch_front_lens(
      q_seq_lens, kv_seq_lens, is_prefill, lengths_are_cumulative);
  if (front.empty()) {
    return {};
  }
  const int64_t total =
      lengths_are_cumulative
          ? q_seq_lens.back()
          : std::accumulate(q_seq_lens.begin(), q_seq_lens.end(), int64_t{0});
  const int64_t first = std::accumulate(front.begin(), front.end(), int64_t{0});
  const int64_t first_capacity = (first + stride - 1) / stride * stride;
  const int64_t second_capacity =
      (total - first + stride - 1) / stride * stride;
  const int64_t local_capacity = std::max(first_capacity, second_capacity);
  if (2 * local_capacity > max_tokens ||
      2 * local_capacity > std::numeric_limits<int32_t>::max()) {
    return {};
  }
  return {static_cast<int32_t>(local_capacity),
          static_cast<int32_t>(local_capacity)};
}

void update_bucket_inputs(BucketInputs& inputs,
                          const std::vector<int32_t>& queries,
                          const std::vector<int32_t>& keys,
                          bool is_prefill) {
  CHECK_EQ(queries.size(), static_cast<size_t>(inputs.batch_size));
  const std::vector<int32_t> front =
      multibatch_front_lens(queries, keys, is_prefill);
  CHECK_EQ(front.size(), queries.size());
  inputs.front_lens = front;
  inputs.back_lens.resize(queries.size());
  inputs.kv_lens = keys;
  inputs.any_history = false;
  const int64_t capacity = inputs.rank0_capacity + inputs.rank1_capacity;
  const int64_t total =
      std::accumulate(queries.begin(), queries.end(), int64_t{0});
  const int64_t count = inputs.batch_size;
  std::vector<int64_t> indices(static_cast<size_t>(2 * capacity + 3 * count),
                               0);
  int64_t* rank0 = indices.data();
  int64_t* rank1 = rank0 + inputs.rank0_capacity;
  int64_t* unpermute = rank1 + inputs.rank1_capacity;
  int64_t* conv = unpermute + capacity;
  std::fill(rank0, rank0 + capacity, total < capacity ? total : 0);
  const int64_t metadata_width = 4 * count + 2;
  std::vector<int32_t> metadata(static_cast<size_t>(2 * metadata_width), 0);
  int32_t global_offset = 0;
  int32_t first_offset = 0;
  int32_t second_offset = 0;
  for (int32_t b = 0; b < inputs.batch_size; ++b) {
    const int32_t first = front[b];
    const int32_t second = queries[b] - first;
    inputs.back_lens[b] = second;
    inputs.any_history = inputs.any_history || keys[b] > queries[b];
    CHECK_LE(first_offset + first, inputs.rank0_capacity);
    CHECK_LE(second_offset + second, inputs.rank1_capacity);
    for (int32_t t = 0; t < first; ++t) {
      rank0[first_offset + t] = global_offset + t;
      unpermute[global_offset + t] = first_offset + t;
    }
    for (int32_t t = 0; t < second; ++t) {
      rank1[second_offset + t] = global_offset + first + t;
      unpermute[global_offset + first + t] =
          inputs.rank0_capacity + second_offset + t;
    }
    first_offset += first;
    second_offset += second;
    for (int32_t c = 0; c < kDefaultConvStateLen; ++c) {
      conv[b * kDefaultConvStateLen + c] =
          first_offset - kDefaultConvStateLen + c;
    }
    for (int32_t rank = 0; rank < kSupportedCpSize; ++rank) {
      int32_t* data = metadata.data() + rank * metadata_width;
      const int32_t query = rank == 0 ? first : second;
      const int32_t key = rank == 0 ? keys[b] - queries[b] + first : keys[b];
      data[b + 1] = data[b] + query;
      data[count + 1 + b + 1] = data[count + 1 + b] + key;
      data[2 * (count + 1) + b] = query;
      data[2 * (count + 1) + count + b] = key;
    }
    global_offset += queries[b];
  }
  inputs.indices.copy_(torch::tensor(indices, torch::kLong));
  inputs.metadata.copy_(torch::tensor(metadata, torch::kInt32));
}

std::shared_ptr<BucketInputs> make_bucket_inputs(
    const std::vector<int32_t>& queries,
    const std::vector<int32_t>& keys,
    bool is_prefill,
    const std::vector<int32_t>& capacities,
    const torch::Device& device) {
  CHECK_EQ(capacities.size(), 2u);
  auto inputs = std::make_shared<BucketInputs>();
  inputs->batch_size = static_cast<int32_t>(queries.size());
  inputs->rank0_capacity = capacities[0];
  inputs->rank1_capacity = capacities[1];
  const int64_t capacity = capacities[0] + capacities[1];
  const auto options =
      torch::TensorOptions().dtype(torch::kLong).device(device);
  inputs->indices =
      torch::empty({2 * capacity + 3 * inputs->batch_size}, options);
  inputs->metadata = torch::empty({2 * (4 * inputs->batch_size + 2)},
                                  options.dtype(torch::kInt32));
  update_bucket_inputs(*inputs, queries, keys, is_prefill);
  return inputs;
}

BucketInputsScope::BucketInputsScope(BucketInputs* inputs)
    : previous_(active_bucket_inputs) {
  active_bucket_inputs = inputs;
}

BucketInputsScope::~BucketInputsScope() { active_bucket_inputs = previous_; }

bool has_bucket_inputs() { return active_bucket_inputs != nullptr; }

const BucketInputs* get_bucket_inputs() { return active_bucket_inputs; }

namespace {

void build_bucket_context(const AttentionMetadata& global,
                          ProcessGroup* group,
                          const BucketInputs& inputs,
                          std::optional<Context>* context) {
  Context& result = context->emplace();
  result.cp_group = group;
  result.cp_rank = group->rank();
  result.batch_size = inputs.batch_size;
  result.is_batch = true;
  result.row_offsets = {
      0, inputs.rank0_capacity, inputs.rank0_capacity + inputs.rank1_capacity};
  result.max_rows = std::max(inputs.rank0_capacity, inputs.rank1_capacity);
  result.replicate_final_state = true;
  result.global_slot_mapping = global.slot_mapping;
  const int64_t capacity = result.row_offsets.back();
  result.rank0_row_indices = inputs.indices.narrow(0, 0, inputs.rank0_capacity);
  result.rank1_row_indices =
      inputs.indices.narrow(0, inputs.rank0_capacity, inputs.rank1_capacity);
  result.unpermute_indices = inputs.indices.narrow(0, capacity, capacity);
  result.conv_prefix_row_indices =
      inputs.indices.narrow(0, 2 * capacity, 3 * inputs.batch_size);
  int32_t end = 0;
  result.rank0_seq_ends.reserve(inputs.front_lens.size());
  for (const int32_t length : inputs.front_lens) {
    end += length;
    result.rank0_seq_ends.emplace_back(end);
  }
  result.rank0_slot_mapping =
      global.slot_mapping.index_select(0, result.rank0_row_indices);
  result.rank1_slot_mapping =
      global.slot_mapping.index_select(0, result.rank1_row_indices);
  AttentionMetadata& local = result.local_metadata;
  local = global;
  const int64_t count = inputs.batch_size;
  const int64_t offset = result.cp_rank * (4 * count + 2);
  local.q_cu_seq_lens = inputs.metadata.narrow(0, offset, count + 1);
  local.kv_cu_seq_lens =
      inputs.metadata.narrow(0, offset + count + 1, count + 1);
  local.q_seq_lens = inputs.metadata.narrow(0, offset + 2 * (count + 1), count);
  local.kv_seq_lens =
      inputs.metadata.narrow(0, offset + 2 * (count + 1) + count, count);
  local.q_seq_lens_vec =
      result.cp_rank == 0 ? inputs.front_lens : inputs.back_lens;
  local.kv_seq_lens_vec = inputs.kv_lens;
  if (result.cp_rank == 0) {
    for (int32_t b = 0; b < inputs.batch_size; ++b) {
      local.kv_seq_lens_vec[b] -= inputs.back_lens[b];
    }
  }
  local.slot_mapping = slots_of(result, result.cp_rank);
  if (global.mrope_cos.defined()) {
    local.mrope_cos = shard_rows(global.mrope_cos, result, 0);
    local.mrope_sin = shard_rows(global.mrope_sin, result, 0);
  }
  local.max_query_len =
      result.cp_rank == 0 ? inputs.rank0_capacity : inputs.rank1_capacity;
  local.max_seq_len = global.block_table.defined()
                          ? global.block_table.size(1) *
                                KVCacheConfig::get_instance().block_size()
                          : global.max_seq_len;
  local.total_kv_len = std::accumulate(
      local.kv_seq_lens_vec.begin(), local.kv_seq_lens_vec.end(), int64_t{0});
  const bool continues =
      result.cp_rank != 0 || inputs.any_history || global.is_chunked_prefill;
  local.is_prefill = !continues;
  local.is_chunked_prefill = continues;
  local.has_initial_states =
      result.cp_rank == 0
          ? global.has_initial_states
          : torch::ones({count},
                        global.q_cu_seq_lens.options().dtype(torch::kBool));
  local.fa3_metadata.fa3_scheduler_metadata = torch::Tensor();
  local.pcp_context = &result;
}

}  // namespace

int32_t single_prefill_front_rows(int32_t query_rows, int32_t history_rows) {
  // Full chunks may hand these rank-local rows directly to the MTP draft.
  // Its partition uses the live history. Smaller checkpoint buckets gather
  // their output and can share one split across positive history lengths.
  const int32_t max_chunk =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const int32_t split_history =
      query_rows == max_chunk ? history_rows : (history_rows > 0 ? 64 : 0);
  return balanced_first_rows(query_rows,
                             split_history,
                             /*replicate_final_state=*/true);
}

SingleCheckpointSlotsScope::SingleCheckpointSlotsScope(
    const std::vector<int32_t>* slots)
    : previous_(active_single_checkpoint_slots) {
  active_single_checkpoint_slots = slots;
}

SingleCheckpointSlotsScope::~SingleCheckpointSlotsScope() {
  active_single_checkpoint_slots = previous_;
}

const std::vector<int32_t>* single_checkpoint_slots() {
  return active_single_checkpoint_slots;
}

SingleCheckpointWarmupScope::SingleCheckpointWarmupScope()
    : previous_(active_single_checkpoint_warmup.exchange(
          true,
          std::memory_order_acq_rel)) {}

SingleCheckpointWarmupScope::~SingleCheckpointWarmupScope() {
  active_single_checkpoint_warmup.store(previous_, std::memory_order_release);
}

bool in_single_checkpoint_warmup() {
  return active_single_checkpoint_warmup.load(std::memory_order_acquire);
}

void build_context(const AttentionMetadata& global_metadata,
                   const ParallelArgs& parallel_args,
                   int32_t num_rows,
                   std::optional<Context>* context) {
  context->reset();
  ProcessGroup* cp_group = parallel_args.cp_group_;
  if (!pcp_enabled() || cp_group == nullptr ||
      cp_group->world_size() != kSupportedCpSize) {
    return;
  }
  if (global_metadata.is_spec_verify || global_metadata.prefill_without_cache ||
      (!global_metadata.is_prefill && !global_metadata.is_chunked_prefill) ||
      global_metadata.q_seq_lens_vec.empty() ||
      global_metadata.q_seq_lens_vec.size() !=
          global_metadata.kv_seq_lens_vec.size()) {
    return;
  }
  if (active_bucket_inputs != nullptr) {
    CHECK_EQ(num_rows,
             active_bucket_inputs->rank0_capacity +
                 active_bucket_inputs->rank1_capacity);
    build_bucket_context(
        global_metadata, cp_group, *active_bucket_inputs, context);
    return;
  }
  const size_t num_seqs = global_metadata.q_seq_lens_vec.size();
  if (num_seqs > 1) {
    if (!pcp_multibatch_enabled()) {
      return;
    }
    int64_t total_q_rows = 0;
    std::vector<int32_t> history_vec(num_seqs, 0);
    bool any_history = false;
    for (size_t b = 0; b < num_seqs; ++b) {
      const int32_t q_b = global_metadata.q_seq_lens_vec[b];
      const int32_t kv_b = global_metadata.kv_seq_lens_vec[b];
      const int32_t h_b = kv_b - q_b;
      if (q_b < kMinBatchSeqRows || h_b < 0) {
        return;
      }
      history_vec[b] = h_b;
      any_history = any_history || (h_b > 0);
      total_q_rows += q_b;
    }
    if (total_q_rows != static_cast<int64_t>(num_rows)) {
      return;
    }
    const int32_t max_chunk =
        SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
    bool all_single_chunk = global_metadata.is_prefill && !any_history;
    if (all_single_chunk && max_chunk > 0) {
      for (size_t b = 0; b < num_seqs; ++b) {
        if (global_metadata.q_seq_lens_vec[b] >= max_chunk) {
          all_single_chunk = false;
          break;
        }
      }
    }
    const bool is_pd_prefill =
        InstanceRole(::xllm::DisaggPDConfig::get_instance().instance_role()) ==
        InstanceRole::PREFILL;
    const bool replicate_final_state =
        !is_pd_prefill || KVCacheConfig::get_instance().enable_prefix_cache() ||
        !all_single_chunk;
    const bool replicate_live_gdn_state = !is_pd_prefill || !all_single_chunk;

    const std::vector<int32_t> front_lens =
        multibatch_front_lens(global_metadata.q_seq_lens_vec,
                              global_metadata.kv_seq_lens_vec,
                              global_metadata.is_prefill);
    if (front_lens.empty()) {
      return;
    }
    std::vector<int32_t> back_lens(num_seqs, 0);
    int32_t total_front_rows = 0;
    int32_t total_back_rows = 0;
    for (size_t b = 0; b < num_seqs; ++b) {
      const int32_t q_b = global_metadata.q_seq_lens_vec[b];
      const int32_t f_b = front_lens[b];
      back_lens[b] = q_b - f_b;
      total_front_rows += f_b;
      total_back_rows += (q_b - f_b);
    }

    Context& pcp_context = context->emplace();
    pcp_context.cp_group = cp_group;
    pcp_context.cp_rank = cp_group->rank();
    pcp_context.batch_size = static_cast<int32_t>(num_seqs);
    pcp_context.is_batch = true;
    pcp_context.row_offsets = {
        0, total_front_rows, total_front_rows + total_back_rows};
    pcp_context.max_rows = std::max(total_front_rows, total_back_rows);
    pcp_context.replicate_final_state = replicate_final_state;
    pcp_context.replicate_live_gdn_state = replicate_live_gdn_state;
    pcp_context.global_slot_mapping = global_metadata.slot_mapping;
    pcp_context.rank0_seq_ends.reserve(num_seqs);

    // Pack all int64 permutation/index vectors into a single H2D copy.
    const int64_t total_rows_i64 =
        static_cast<int64_t>(total_front_rows + total_back_rows);
    const int64_t conv_idx_count =
        static_cast<int64_t>(num_seqs) * kDefaultConvStateLen;
    std::vector<int64_t> idx_bundle;
    idx_bundle.resize(static_cast<size_t>(2 * total_rows_i64 + conv_idx_count));
    int64_t* r0_ptr = idx_bundle.data();
    int64_t* r1_ptr = r0_ptr + total_front_rows;
    int64_t* unperm_ptr = r1_ptr + total_back_rows;
    int64_t* conv_ptr = unperm_ptr + total_rows_i64;

    int32_t global_off = 0;
    int32_t r0_off = 0;
    int32_t r1_off = 0;
    for (size_t b = 0; b < num_seqs; ++b) {
      const int32_t q_b = global_metadata.q_seq_lens_vec[b];
      const int32_t f_b = front_lens[b];
      const int32_t r_b = back_lens[b];
      for (int32_t t = 0; t < f_b; ++t) {
        r0_ptr[r0_off + t] = global_off + t;
        unperm_ptr[global_off + t] = r0_off + t;
      }
      r0_off += f_b;
      pcp_context.rank0_seq_ends.push_back(r0_off);
      for (int32_t c = 0; c < kDefaultConvStateLen; ++c) {
        conv_ptr[b * kDefaultConvStateLen + c] =
            r0_off - kDefaultConvStateLen + c;
      }
      for (int32_t t = 0; t < r_b; ++t) {
        r1_ptr[r1_off + t] = global_off + f_b + t;
        unperm_ptr[global_off + f_b + t] = total_front_rows + r1_off + t;
      }
      r1_off += r_b;
      global_off += q_b;
    }

    const torch::Device device = global_metadata.q_cu_seq_lens.device();
    torch::Tensor idx_device =
        runtime::musa::GlobalCaptureInstance::get_instance().upload_constant(
            torch::tensor(idx_bundle,
                          torch::TensorOptions().dtype(torch::kLong)),
            device);
    pcp_context.rank0_row_indices =
        idx_device.narrow(/*dim=*/0, /*start=*/0, /*length=*/total_front_rows);
    pcp_context.rank1_row_indices = idx_device.narrow(
        /*dim=*/0, /*start=*/total_front_rows, /*length=*/total_back_rows);
    pcp_context.unpermute_indices = idx_device.narrow(
        /*dim=*/0, /*start=*/total_rows_i64, /*length=*/total_rows_i64);
    pcp_context.conv_prefix_row_indices =
        idx_device.narrow(/*dim=*/0,
                          /*start=*/2 * total_rows_i64,
                          /*length=*/conv_idx_count);

    if (global_metadata.slot_mapping.defined()) {
      const torch::Device slot_dev = global_metadata.slot_mapping.device();
      const torch::Tensor r0_slot_idx =
          slot_dev == device ? pcp_context.rank0_row_indices
                             : pcp_context.rank0_row_indices.to(slot_dev);
      const torch::Tensor r1_slot_idx =
          slot_dev == device ? pcp_context.rank1_row_indices
                             : pcp_context.rank1_row_indices.to(slot_dev);
      pcp_context.rank0_slot_mapping =
          global_metadata.slot_mapping.index_select(/*dim=*/0, r0_slot_idx);
      pcp_context.rank1_slot_mapping =
          global_metadata.slot_mapping.index_select(/*dim=*/0, r1_slot_idx);
    }

    const bool is_rank0 = (pcp_context.cp_rank == 0);
    const std::vector<int32_t>& local_q_vec = is_rank0 ? front_lens : back_lens;
    std::vector<int32_t> local_kv_vec(num_seqs, 0);
    int32_t max_q_len = 0;
    int32_t max_kv_len = 0;
    int64_t total_kv_len = 0;

    // Pack [q_cu (B+1) | kv_cu (B+1) | q_lens (B) | kv_lens (B)] into one H2D.
    const int64_t b_i64 = static_cast<int64_t>(num_seqs);
    std::vector<int32_t> meta_i32(static_cast<size_t>(4 * b_i64 + 2), 0);
    int32_t* q_cu_ptr = meta_i32.data();
    int32_t* kv_cu_ptr = q_cu_ptr + (b_i64 + 1);
    int32_t* q_len_ptr = kv_cu_ptr + (b_i64 + 1);
    int32_t* kv_len_ptr = q_len_ptr + b_i64;
    for (size_t b = 0; b < num_seqs; ++b) {
      const int32_t q_b = local_q_vec[b];
      const int32_t kv_b = is_rank0 ? (history_vec[b] + front_lens[b])
                                    : global_metadata.kv_seq_lens_vec[b];
      local_kv_vec[b] = kv_b;
      q_cu_ptr[b + 1] = q_cu_ptr[b] + q_b;
      kv_cu_ptr[b + 1] = kv_cu_ptr[b] + kv_b;
      q_len_ptr[b] = q_b;
      kv_len_ptr[b] = kv_b;
      max_q_len = std::max(max_q_len, q_b);
      max_kv_len = std::max(max_kv_len, kv_b);
      total_kv_len += kv_b;
    }
    torch::Tensor meta_device =
        runtime::musa::GlobalCaptureInstance::get_instance().upload_constant(
            torch::tensor(meta_i32,
                          torch::TensorOptions().dtype(torch::kInt32)),
            device);

    AttentionMetadata& local = pcp_context.local_metadata;
    local = global_metadata;
    local.q_cu_seq_lens =
        meta_device.narrow(/*dim=*/0, /*start=*/0, /*length=*/b_i64 + 1);
    local.kv_cu_seq_lens = meta_device.narrow(
        /*dim=*/0, /*start=*/b_i64 + 1, /*length=*/b_i64 + 1);
    if (global_metadata.q_seq_lens.defined()) {
      local.q_seq_lens = meta_device.narrow(
          /*dim=*/0, /*start=*/2 * (b_i64 + 1), /*length=*/b_i64);
    }
    if (global_metadata.kv_seq_lens.defined()) {
      local.kv_seq_lens = meta_device.narrow(
          /*dim=*/0, /*start=*/2 * (b_i64 + 1) + b_i64, /*length=*/b_i64);
    }
    const bool capturing =
        xllm::runtime::musa::GlobalCaptureInstance::get_instance()
            .is_capturing();
    if (capturing) {
      if (is_rank0) {
        local.kv_cu_seq_lens = global_metadata.kv_cu_seq_lens -
                               global_metadata.q_cu_seq_lens +
                               local.q_cu_seq_lens;
        if (global_metadata.kv_seq_lens.defined() &&
            global_metadata.q_seq_lens.defined()) {
          local.kv_seq_lens = global_metadata.kv_seq_lens -
                              global_metadata.q_seq_lens + local.q_seq_lens;
        }
      } else {
        local.kv_cu_seq_lens = global_metadata.kv_cu_seq_lens;
        local.kv_seq_lens = global_metadata.kv_seq_lens;
      }
    }
    local.q_seq_lens_vec = local_q_vec;
    local.kv_seq_lens_vec = std::move(local_kv_vec);
    if (global_metadata.slot_mapping.defined()) {
      local.slot_mapping = slots_of(pcp_context, pcp_context.cp_rank);
    }
    if (global_metadata.mrope_cos.defined()) {
      local.mrope_cos =
          shard_rows(global_metadata.mrope_cos, pcp_context, /*dim=*/0);
      local.mrope_sin =
          shard_rows(global_metadata.mrope_sin, pcp_context, /*dim=*/0);
    }
    local.max_query_len = max_q_len;
    local.max_seq_len =
        capturing && global_metadata.block_table.defined()
            ? global_metadata.block_table.size(/*dim=*/1) *
                  static_cast<int64_t>(
                      KVCacheConfig::get_instance().block_size())
            : max_kv_len;
    local.total_kv_len = total_kv_len;
    const bool continues_rows =
        !is_rank0 || any_history || global_metadata.is_chunked_prefill;
    local.is_prefill = !continues_rows;
    local.is_chunked_prefill = continues_rows;
    local.has_initial_states =
        !is_rank0
            ? torch::full(
                  {pcp_context.batch_size},
                  /*fill_value=*/true,
                  torch::TensorOptions().dtype(torch::kBool).device(device))
            : global_metadata.has_initial_states;
    local.fa3_metadata.fa3_scheduler_metadata = torch::Tensor();
    local.pcp_context = &pcp_context;
    return;
  }
  // Rows already in the cache: a prefix-cache hit or earlier prompt chunks.
  const int32_t history_rows =
      global_metadata.kv_seq_lens_vec[0] - global_metadata.q_seq_lens_vec[0];
  if (history_rows < 0) {
    return;
  }
  // Later prompt chunks and prefix-cache hits read every rank's cache. Only a
  // prefill instance whose prompt fits one chunk, with prefix caching off,
  // hands its cache to decode from the last rank alone.
  const int32_t max_chunk =
      SchedulerConfig::get_instance().max_tokens_per_chunk_for_prefill();
  const bool single_chunk_prompt =
      global_metadata.is_prefill && (max_chunk <= 0 || num_rows < max_chunk);
  const bool is_pd_prefill =
      InstanceRole(::xllm::DisaggPDConfig::get_instance().instance_role()) ==
      InstanceRole::PREFILL;
  const bool replicate_final_state =
      !is_pd_prefill || KVCacheConfig::get_instance().enable_prefix_cache() ||
      !single_chunk_prompt;
  // In PD-disaggregated prefill, Mooncake pulls KV + live GDN states from the
  // last CP rank alone, and prefix-cache hits restore GDN from INT8
  // checkpoints rather than live slots. Only multi-chunk prompts or non-PD
  // prefill instances need Rank 0 to receive live Conv/SSM states.
  const bool replicate_live_gdn_state = !is_pd_prefill || !single_chunk_prompt;
  const int32_t first_rows =
      active_single_checkpoint_slots != nullptr
          ? single_prefill_front_rows(num_rows, history_rows)
          : balanced_first_rows(num_rows, history_rows, replicate_final_state);
  if (first_rows == 0) {
    return;
  }

  Context& pcp_context = context->emplace();
  pcp_context.cp_group = cp_group;
  pcp_context.cp_rank = cp_group->rank();
  pcp_context.row_offsets = {0, first_rows, num_rows};
  pcp_context.max_rows = std::max(first_rows, num_rows - first_rows);
  pcp_context.replicate_final_state = replicate_final_state;
  pcp_context.replicate_live_gdn_state = replicate_live_gdn_state;
  pcp_context.global_slot_mapping = global_metadata.slot_mapping;

  // `num_rows` may include graph padding past the prompt, and a captured graph
  // replays any history length. Device lengths are derived from the global
  // ones on the stream; host lengths stay at the bounds used for launches.
  const int32_t begin = pcp_context.row_offsets[pcp_context.cp_rank];
  const int32_t end = pcp_context.row_offsets[pcp_context.cp_rank + 1];
  const int32_t q_len = end - begin;
  const bool continues_rows = begin > 0 || global_metadata.is_chunked_prefill;
  const torch::Device device = global_metadata.q_cu_seq_lens.device();

  AttentionMetadata& local = pcp_context.local_metadata;
  local = global_metadata;
  const int32_t local_kv_len = history_rows + end;
  const bool can_use_eager_packed_lengths =
      !runtime::musa::GlobalCaptureInstance::get_instance().is_capturing() &&
      !global_metadata.enable_cuda_graph &&
      global_metadata.q_cu_seq_lens.scalar_type() == torch::kInt32 &&
      global_metadata.kv_cu_seq_lens.scalar_type() == torch::kInt32 &&
      global_metadata.q_cu_seq_lens.numel() == 2 &&
      global_metadata.kv_cu_seq_lens.numel() == 2;
  if (can_use_eager_packed_lengths) {
    // Replace 10 tiny SubOp/ClipOp GPU kernels (~500us launch overhead) with a
    // single 16-byte async pinned H2D copy of [0, q_len, 0, local_kv_len].
    constexpr int32_t kRingSlots = 8;
    thread_local torch::Tensor pinned_ring;
    thread_local int32_t ring_idx = 0;
    if (!pinned_ring.defined()) {
      pinned_ring = torch::empty({kRingSlots, 4},
                                 torch::TensorOptions()
                                     .dtype(torch::kInt32)
                                     .device(torch::kCPU)
                                     .pinned_memory(true));
    }
    torch::Tensor host_row = pinned_ring[ring_idx];
    ring_idx = (ring_idx + 1) % kRingSlots;
    int32_t* p = host_row.data_ptr<int32_t>();
    p[0] = 0;
    p[1] = q_len;
    p[2] = 0;
    p[3] = local_kv_len;
    torch::Tensor dev_row =
        host_row.to(torch::TensorOptions().dtype(torch::kInt32).device(device),
                    /*non_blocking=*/true);
    local.q_cu_seq_lens = dev_row.narrow(0, 0, 2);
    local.kv_cu_seq_lens = dev_row.narrow(0, 2, 2);
    if (global_metadata.q_seq_lens.defined()) {
      local.q_seq_lens = dev_row.narrow(0, 1, 1);
    }
    if (global_metadata.kv_seq_lens.defined()) {
      local.kv_seq_lens = dev_row.narrow(0, 3, 1);
    }
  } else {
    // A rank's keys cover the history and every row up to its own end.
    local.q_cu_seq_lens =
        (global_metadata.q_cu_seq_lens - begin).clamp(/*min=*/0, /*max=*/q_len);
    local.kv_cu_seq_lens =
        global_metadata.kv_cu_seq_lens -
        (global_metadata.q_cu_seq_lens - end).clamp_min(/*min=*/0);
    const torch::Tensor rows_after_end =
        (global_metadata.q_cu_seq_lens.narrow(
             /*dim=*/0, /*start=*/1, /*length=*/1) -
         end)
            .clamp_min(/*min=*/0);
    if (global_metadata.q_seq_lens.defined()) {
      local.q_seq_lens =
          (global_metadata.q_seq_lens - begin).clamp(/*min=*/0, /*max=*/q_len);
    }
    if (global_metadata.kv_seq_lens.defined()) {
      local.kv_seq_lens = global_metadata.kv_seq_lens - rows_after_end;
    }
  }
  local.q_seq_lens_vec = {q_len};
  local.kv_seq_lens_vec = {local_kv_len};
  local.slot_mapping = global_metadata.slot_mapping.narrow(
      /*dim=*/0, /*start=*/begin, /*length=*/q_len);
  if (global_metadata.mrope_cos.defined()) {
    local.mrope_cos = global_metadata.mrope_cos.narrow(
        /*dim=*/0, /*start=*/begin, /*length=*/q_len);
    local.mrope_sin = global_metadata.mrope_sin.narrow(
        /*dim=*/0, /*start=*/begin, /*length=*/q_len);
  }
  local.max_query_len = q_len;
  // A chunked graph replays any history, so its key length bound is the
  // block-table capacity.
  local.max_seq_len =
      global_metadata.is_chunked_prefill
          ? global_metadata.block_table.size(/*dim=*/1) *
                static_cast<int64_t>(KVCacheConfig::get_instance().block_size())
          : end;
  local.total_kv_len = local_kv_len;
  local.is_prefill = !continues_rows;
  local.is_chunked_prefill = continues_rows;
  if (begin > 0) {
    thread_local torch::Tensor cached_true_bool;
    if (!cached_true_bool.defined() || cached_true_bool.device() != device) {
      cached_true_bool = torch::full(
          {1},
          /*fill_value=*/true,
          torch::TensorOptions().dtype(torch::kBool).device(device));
    }
    local.has_initial_states = cached_true_bool;
  } else {
    local.has_initial_states = global_metadata.has_initial_states;
  }
  local.fa3_metadata.fa3_scheduler_metadata = torch::Tensor();
  local.pcp_context = &pcp_context;
}

void join_pending_sends(Context& context) {
  for (auto& work : context.in_flight_send_works) {
    if (work.defined()) {
      work->wait();
    }
  }
  context.in_flight_send_works.clear();
}

bool receives_prefix_state(const Context& context) {
  return context.cp_rank > 0;
}

torch::Tensor shard_rows(const torch::Tensor& global,
                         const Context& context,
                         int64_t dim) {
  if (context.is_batch) {
    const int64_t norm_dim = dim < 0 ? global.dim() + dim : dim;
    const torch::Tensor& raw_idx = context.cp_rank == 0
                                       ? context.rank0_row_indices
                                       : context.rank1_row_indices;
    const torch::Tensor idx = raw_idx.device() == global.device()
                                  ? raw_idx
                                  : raw_idx.to(global.device());
    return global.index_select(norm_dim, idx).contiguous();
  }
  return global
      .narrow(dim,
              context.row_offsets[context.cp_rank],
              rows_of(context, context.cp_rank))
      .contiguous();
}

torch::Tensor gather_rows(const torch::Tensor& local, const Context& context) {
  const int32_t local_rows = static_cast<int32_t>(local.size(0));
  torch::Tensor send = local.contiguous();
  if (local_rows < context.max_rows) {
    std::vector<int64_t> pad_shape = send.sizes().vec();
    pad_shape[0] = context.max_rows - local_rows;
    send = torch::cat({send, torch::empty(pad_shape, send.options())},
                      /*dim=*/0);
  }
  // [cp_size, max_rows, ...]
  torch::Tensor gathered;
  if (pcp_custom_ar_requested() && pcp_custom_dtype(send) &&
      musa_custom_allreduce_enabled(context.cp_group)) {
    std::vector<int64_t> stacked_shape = send.sizes().vec();
    stacked_shape.insert(stacked_shape.begin(), num_ranks(context));
    torch::Tensor stacked = torch::zeros(stacked_shape, send.options());
    stacked[context.cp_rank].copy_(send);
    const std::optional<torch::Tensor> reduced =
        custom_sum(stacked, context.cp_group);
    CHECK(reduced.has_value()) << "PCP custom allgather failed";
    gathered = *reduced;
    LOG_FIRST_N(INFO, 1) << "[PCP_CUSTOM_AR] allgather bytes="
                         << stacked.nbytes();
  } else {
    gathered = context.cp_group->allgather_base_sync(send);
  }
  const int32_t cp_size = num_ranks(context);
  torch::Tensor packed;
  if (context.row_offsets.back() == cp_size * context.max_rows) {
    packed = gathered.flatten(/*start_dim=*/0, /*end_dim=*/1);
  } else {
    std::vector<torch::Tensor> parts;
    parts.reserve(cp_size);
    for (int32_t rank = 0; rank < cp_size; ++rank) {
      parts.emplace_back(gathered[rank].narrow(
          /*dim=*/0, /*start=*/0, /*length=*/rows_of(context, rank)));
    }
    packed = torch::cat(parts, /*dim=*/0);
  }
  if (!context.is_batch) {
    return packed;
  }
  const torch::Tensor idx =
      context.unpermute_indices.device() == packed.device()
          ? context.unpermute_indices
          : context.unpermute_indices.to(packed.device());
  return packed.index_select(/*dim=*/0, idx);
}

torch::Tensor gather_selected_rows(const torch::Tensor& local,
                                   const std::vector<int64_t>& selected_idxes,
                                   const Context& context) {
  CHECK(!selected_idxes.empty());
  if (context.is_batch || context.row_offsets.size() != 3) {
    torch::Tensor full = gather_rows(local, context);
    torch::Tensor idx_t =
        torch::tensor(selected_idxes,
                      torch::TensorOptions().dtype(torch::kLong))
            .to(full.device());
    return full.index_select(/*dim=*/0, idx_t);
  }
  const int64_t split = static_cast<int64_t>(context.row_offsets[1]);
  const int64_t total = static_cast<int64_t>(context.row_offsets[2]);
  std::vector<int64_t> r0_local_idxes;
  std::vector<int64_t> r0_out_pos;
  std::vector<int64_t> r1_local_idxes;
  std::vector<int64_t> r1_out_pos;
  for (size_t i = 0; i < selected_idxes.size(); ++i) {
    const int64_t g = selected_idxes[i];
    CHECK_GE(g, 0);
    CHECK_LT(g, total);
    if (g < split) {
      r0_local_idxes.push_back(g);
      r0_out_pos.push_back(static_cast<int64_t>(i));
    } else {
      r1_local_idxes.push_back(g - split);
      r1_out_pos.push_back(static_cast<int64_t>(i));
    }
  }
  auto gather_from_owner = [&](int32_t owner_rank,
                               const std::vector<int64_t>& local_idxes) {
    const int64_t count = static_cast<int64_t>(local_idxes.size());
    std::vector<int64_t> shape = local.sizes().vec();
    shape[0] = count;
    torch::Tensor buf;
    if (context.cp_rank == owner_rank) {
      if (count == 1) {
        buf = local.narrow(/*dim=*/0, local_idxes[0], 1).contiguous();
      } else {
        torch::Tensor idx_t =
            torch::tensor(local_idxes,
                          torch::TensorOptions().dtype(torch::kLong))
                .to(local.device());
        buf = local.index_select(/*dim=*/0, idx_t).contiguous();
      }
    } else {
      buf = torch::empty(shape, local.options());
    }
    context.cp_group->broadcast(buf, owner_rank);
    return buf;
  };
  if (r0_local_idxes.empty()) {
    return gather_from_owner(/*owner_rank=*/1, r1_local_idxes);
  }
  if (r1_local_idxes.empty()) {
    return gather_from_owner(/*owner_rank=*/0, r0_local_idxes);
  }
  torch::Tensor r0_rows = gather_from_owner(/*owner_rank=*/0, r0_local_idxes);
  torch::Tensor r1_rows = gather_from_owner(/*owner_rank=*/1, r1_local_idxes);
  std::vector<int64_t> out_shape = local.sizes().vec();
  out_shape[0] = static_cast<int64_t>(selected_idxes.size());
  torch::Tensor out = torch::empty(out_shape, local.options());
  for (size_t i = 0; i < r0_out_pos.size(); ++i) {
    out.select(/*dim=*/0, r0_out_pos[i])
        .copy_(r0_rows.select(/*dim=*/0, static_cast<int64_t>(i)));
  }
  for (size_t i = 0; i < r1_out_pos.size(); ++i) {
    out.select(/*dim=*/0, r1_out_pos[i])
        .copy_(r1_rows.select(/*dim=*/0, static_cast<int64_t>(i)));
  }
  return out;
}

void enqueue_pending_deferred_work(c10::intrusive_ptr<c10d::Work> work,
                                   std::vector<torch::Tensor> keep_alive,
                                   std::function<void()> post_wait) {
  PendingDeferredWork item;
  item.work = std::move(work);
  item.keep_alive = std::move(keep_alive);
  item.post_wait = std::move(post_wait);
  active_pending_deferred_works.push_back(std::move(item));
}

void drain_pending_deferred_sync() {
  if (active_pending_deferred_works.empty()) {
    return;
  }
  auto works = std::move(active_pending_deferred_works);
  active_pending_deferred_works.clear();
  for (auto& item : works) {
    if (item.work.defined()) {
      item.work->wait();
    }
    if (item.post_wait) {
      item.post_wait();
    }
  }
}

void mark_final_prefill_chunk(Context& context) {
  if (InstanceRole(::xllm::DisaggPDConfig::get_instance().instance_role()) ==
      InstanceRole::PREFILL) {
    context.replicate_live_gdn_state = false;
  }
}

void expect_prefix_rows(torch::IntArrayRef shape,
                        const torch::TensorOptions& options,
                        Context& context) {
  if (context.cp_rank == 0) {
    return;
  }
  PendingReceive receive;
  receive.rows = torch::empty(shape, options);
  // Custom all-reduce is a joint call with the sender, so the receiver only
  // reserves storage here and enters the collective in take_prefix_rows.
  if (!pcp_custom_ar_requested() || !pcp_custom_dtype(receive.rows) ||
      !musa_custom_allreduce_enabled(context.cp_group)) {
    receive.work = context.cp_group->broadcast_async(
        receive.rows, /*root_rank=*/context.cp_rank - 1);
  }
  context.pending_receives.emplace_back(std::move(receive));
}

void expect_prefix_cache_row(const torch::Tensor& cache, Context& context) {
  std::vector<int64_t> shape = cache.sizes().vec();
  shape[0] = context.batch_size;
  expect_prefix_rows(shape, cache.options(), context);
}

void expect_conv_prefix(int64_t conv_state_len,
                        int64_t qkv_dim,
                        const torch::TensorOptions& options,
                        Context& context) {
  if (context.is_batch) {
    expect_prefix_rows(
        {context.batch_size, conv_state_len, qkv_dim}, options, context);
  } else {
    expect_prefix_rows({conv_state_len, qkv_dim}, options, context);
  }
}

torch::Tensor extract_conv_prefix(const torch::Tensor& local_rows,
                                  int64_t conv_state_len,
                                  int64_t qkv_dim,
                                  const Context& context) {
  torch::Tensor cols =
      local_rows.size(-1) == qkv_dim
          ? local_rows
          : local_rows.narrow(/*dim=*/-1, /*start=*/0, /*length=*/qkv_dim);
  if (!context.is_batch) {
    CHECK_GE(cols.size(0), conv_state_len);
    return cols
        .narrow(/*dim=*/0,
                /*start=*/cols.size(0) - conv_state_len,
                /*length=*/conv_state_len)
        .contiguous();
  }
  torch::Tensor row_indices;
  if (conv_state_len == kDefaultConvStateLen &&
      context.conv_prefix_row_indices.defined()) {
    row_indices = context.conv_prefix_row_indices.device() == cols.device()
                      ? context.conv_prefix_row_indices
                      : context.conv_prefix_row_indices.to(cols.device());
  } else {
    CHECK_EQ(static_cast<int32_t>(context.rank0_seq_ends.size()),
             context.batch_size);
    std::vector<int64_t> cpu_idx;
    cpu_idx.reserve(static_cast<size_t>(context.batch_size * conv_state_len));
    for (int32_t seq_end : context.rank0_seq_ends) {
      CHECK_GE(seq_end, conv_state_len);
      for (int64_t c = 0; c < conv_state_len; ++c) {
        cpu_idx.push_back(seq_end - conv_state_len + c);
      }
    }
    row_indices =
        torch::tensor(cpu_idx, torch::TensorOptions().dtype(torch::kLong))
            .to(cols.device());
  }
  return cols.index_select(/*dim=*/0, row_indices)
      .view({context.batch_size, conv_state_len, qkv_dim})
      .contiguous();
}

torch::Tensor take_prefix_rows(Context& context) {
  CHECK(!context.pending_receives.empty())
      << "context-parallel prefill took rows that were never posted";
  PendingReceive receive = std::move(context.pending_receives.front());
  context.pending_receives.pop_front();
  if (receive.work.defined()) {
    receive.work->wait();
  } else if (!custom_broadcast(receive.rows, context.cp_rank - 1, context)) {
    LOG(FATAL) << "PCP custom all-reduce was selected but did not run";
  }
  return receive.rows;
}

void receive_prefix_cache_row(torch::Tensor& cache,
                              const torch::Tensor& indices,
                              Context& context) {
  if (context.cp_rank == 0) {
    return;
  }
  cache.index_put_({indices}, take_prefix_rows(context));
}

void send_prefix_rows(const torch::Tensor& rows, Context& context) {
  if (context.cp_rank + 1 >= num_ranks(context)) {
    return;
  }
  torch::Tensor send = rows.contiguous();
  broadcast_rows(send, /*root_rank=*/context.cp_rank, context);
}

void send_prefix_cache_row(const torch::Tensor& cache,
                           const torch::Tensor& indices,
                           Context& context) {
  if (context.cp_rank + 1 >= num_ranks(context)) {
    return;
  }
  send_prefix_rows(cache.index_select(/*dim=*/0, indices), context);
}

void expect_prefix_kv(int64_t num_kv_heads,
                      int64_t head_dim,
                      const torch::TensorOptions& projected_options,
                      Context& context,
                      torch::ScalarType kv_cache_dtype) {
  const torch::ScalarType compute_dtype =
      projected_options.dtype().toScalarType();
  CHECK(compute_dtype == torch::kBFloat16 || compute_dtype == torch::kFloat16 ||
        compute_dtype == torch::kFloat32)
      << "PCP KV receive requires the projection compute dtype, not the cache "
         "storage dtype";
  const int64_t first_rows = rows_of(context, /*rank=*/0);
  const torch::TensorOptions wire_options =
      pcp_use_fp8_kv_wire(kv_cache_dtype, compute_dtype)
          ? projected_options.dtype(torch::kUInt8)
          : projected_options;
  expect_prefix_rows(
      {first_rows, 2 * num_kv_heads * head_dim}, wire_options, context);
}

bool uses_fp8_kv_wire(torch::ScalarType cache_dtype,
                      torch::ScalarType compute_dtype) {
  return pcp_use_fp8_kv_wire(cache_dtype, compute_dtype);
}

torch::Tensor local_slot_mapping(const Context& context) {
  return slots_of(context, context.cp_rank);
}

void exchange_kv_fp8(const torch::Tensor& local_kv_fp8,
                     int64_t num_kv_heads,
                     int64_t head_dim,
                     KVCache& kv_cache,
                     Context& context,
                     bool local_kv_written) {
  CHECK_EQ(local_kv_fp8.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK(local_kv_fp8.is_contiguous());
  const int64_t kv_size = num_kv_heads * head_dim;
  CHECK_EQ(local_kv_fp8.size(/*dim=*/-1), 2 * kv_size);
  const torch::Tensor k_cache = kv_cache.get_k_cache();
  const torch::Tensor v_cache = kv_cache.get_v_cache();
  CHECK_EQ(k_cache.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(v_cache.scalar_type(), torch::kFloat8_e4m3fn);
  if (!local_kv_written) {
    write_kv_rows(local_kv_fp8,
                  slots_of(context, context.cp_rank),
                  k_cache,
                  v_cache,
                  num_kv_heads,
                  head_dim);
  }
  torch::Tensor wire_kv = local_kv_fp8.view(torch::kUInt8);
  if (context.cp_rank == 0) {
    send_prefix_rows(wire_kv, context);
  } else {
    const torch::Tensor prefix_kv = take_prefix_rows(context);
    CHECK_EQ(prefix_kv.scalar_type(), wire_kv.scalar_type());
    CHECK_EQ(prefix_kv.device(), wire_kv.device());
    CHECK_EQ(prefix_kv.size(/*dim=*/-1), 2 * kv_size);
    write_kv_rows(prefix_kv.view(torch::kFloat8_e4m3fn),
                  slots_of(context, /*rank=*/0),
                  k_cache,
                  v_cache,
                  num_kv_heads,
                  head_dim);
  }
  if (!context.replicate_final_state) {
    return;
  }
  const int32_t root_rank = last_rank(context);
  DeferredKv deferred;
  deferred.rows = context.cp_rank == root_rank
                      ? wire_kv
                      : torch::empty({rows_of(context, root_rank), 2 * kv_size},
                                     wire_kv.options());
  deferred.k_cache = k_cache;
  deferred.v_cache = v_cache;
  deferred.num_kv_heads = num_kv_heads;
  deferred.head_dim = head_dim;
  deferred.is_fp8_wire = true;
  if (pcp_async_deferred_enabled() &&
      !(pcp_custom_ar_requested() && pcp_custom_dtype(deferred.rows) &&
        musa_custom_allreduce_enabled(context.cp_group))) {
    deferred.work = context.cp_group->broadcast_async(deferred.rows, root_rank);
  }
  context.deferred_kv.emplace_back(std::move(deferred));
}

void exchange_kv(const torch::Tensor& key,
                 const torch::Tensor& value,
                 int64_t num_kv_heads,
                 int64_t head_dim,
                 KVCache& kv_cache,
                 Context& context) {
  CHECK_EQ(key.scalar_type(), value.scalar_type());
  CHECK_EQ(key.device(), value.device());
  CHECK(key.scalar_type() == torch::kBFloat16 ||
        key.scalar_type() == torch::kFloat16 ||
        key.scalar_type() == torch::kFloat32)
      << "PCP KV sends projected rows before cache-storage conversion";
  const int64_t kv_size = num_kv_heads * head_dim;
  torch::Tensor local_kv = torch::cat(
      {key.reshape({-1, kv_size}), value.reshape({-1, kv_size})}, /*dim=*/-1);
  const torch::Tensor k_cache = kv_cache.get_k_cache();
  const torch::Tensor v_cache = kv_cache.get_v_cache();
  const bool fp8_wire =
      pcp_use_fp8_kv_wire(k_cache.scalar_type(), key.scalar_type());
  torch::Tensor wire_kv;
  if (fp8_wire) {
    const int64_t num_tokens = local_kv.size(0);
    torch::Tensor local_kv_fp8 =
        xllm::kernel::musa::query_cast_fp8_e4m3(
            local_kv.view({num_tokens, 2 * num_kv_heads, head_dim}))
            .view({num_tokens, 2 * kv_size});
    write_kv_rows(local_kv_fp8,
                  slots_of(context, context.cp_rank),
                  k_cache,
                  v_cache,
                  num_kv_heads,
                  head_dim);
    wire_kv = local_kv_fp8.view(torch::kUInt8);
  } else {
    write_kv_rows(local_kv,
                  slots_of(context, context.cp_rank),
                  k_cache,
                  v_cache,
                  num_kv_heads,
                  head_dim);
    wire_kv = local_kv;
  }
  if (context.cp_rank == 0) {
    send_prefix_rows(wire_kv, context);
  } else {
    const torch::Tensor prefix_kv = take_prefix_rows(context);
    CHECK_EQ(prefix_kv.scalar_type(), wire_kv.scalar_type());
    CHECK_EQ(prefix_kv.device(), wire_kv.device());
    CHECK_EQ(prefix_kv.size(/*dim=*/-1), 2 * kv_size);
    const torch::Tensor prefix_kv_write =
        fp8_wire ? prefix_kv.view(torch::kFloat8_e4m3fn) : prefix_kv;
    write_kv_rows(prefix_kv_write,
                  slots_of(context, /*rank=*/0),
                  k_cache,
                  v_cache,
                  num_kv_heads,
                  head_dim);
  }
  if (!context.replicate_final_state) {
    return;
  }
  const int32_t root_rank = last_rank(context);
  DeferredKv deferred;
  deferred.rows = context.cp_rank == root_rank
                      ? wire_kv
                      : torch::empty({rows_of(context, root_rank), 2 * kv_size},
                                     wire_kv.options());
  deferred.k_cache = k_cache;
  deferred.v_cache = v_cache;
  deferred.num_kv_heads = num_kv_heads;
  deferred.head_dim = head_dim;
  deferred.is_fp8_wire = fp8_wire;
  if (pcp_async_deferred_enabled() &&
      !(pcp_custom_ar_requested() && pcp_custom_dtype(deferred.rows) &&
        musa_custom_allreduce_enabled(context.cp_group))) {
    deferred.work = context.cp_group->broadcast_async(deferred.rows, root_rank);
  }
  context.deferred_kv.emplace_back(std::move(deferred));
}

void defer_final_state(const torch::Tensor& cache,
                       const torch::Tensor& indices,
                       Context& context,
                       int64_t single_slot_id) {
  if (!context.replicate_live_gdn_state) {
    return;
  }
  DeferredState deferred;
  deferred.cache = cache;
  deferred.indices = indices;
  deferred.single_slot_id = single_slot_id;
  const int32_t root_rank = last_rank(context);
  if (pcp_async_deferred_enabled() &&
      !(pcp_custom_ar_requested() && pcp_custom_dtype(cache) &&
        musa_custom_allreduce_enabled(context.cp_group))) {
    if (single_slot_id >= 0 && single_slot_id < cache.size(0) &&
        indices.numel() == 1 && cache.is_contiguous()) {
      deferred.rows = cache.narrow(/*dim=*/0, single_slot_id, 1);
      deferred.in_place = true;
    } else if (context.cp_rank == root_rank) {
      deferred.rows = cache.index_select(/*dim=*/0, indices);
    } else {
      std::vector<int64_t> recv_shape = cache.sizes().vec();
      recv_shape[0] = indices.numel();
      deferred.rows = torch::empty(recv_shape, cache.options());
    }
    deferred.work = context.cp_group->broadcast_async(deferred.rows, root_rank);
  }
  context.deferred_states.emplace_back(std::move(deferred));
}

void complete_deferred_transfers(Context& context, bool defer_sync = false) {
  const int32_t root_rank = last_rank(context);
  const bool use_coalesce =
      pcp_coalesce_deferred_enabled() && !pcp_async_deferred_enabled() &&
      !xllm::runtime::musa::GlobalCaptureInstance::get_instance()
           .is_capturing() &&
      !(pcp_custom_ar_requested() &&
        musa_custom_allreduce_enabled(context.cp_group));

  if (use_coalesce) {
    // Coalesce deferred KV and deferred state slots into at most 3 large
    // pipelined MCCL broadcasts (1x KV + 1x Conv + 1x SSM) instead of 112
    // serial small broadcasts, overlapping Rank 0 KV writes with state comms.
    const bool is_root = (context.cp_rank == root_rank);

    // Group 1: Coalesced deferred_kv (if >= 2 uniform entries)
    bool kv_coalesced = false;
    torch::Tensor packed_kv;
    c10::intrusive_ptr<c10d::Work> kv_work;
    int64_t kv_bytes_per = 0;
    if (context.deferred_kv.size() >= 2 && context.deferred_kv.size() <= 128) {
      kv_bytes_per = static_cast<int64_t>(context.deferred_kv[0].rows.nbytes());
      bool uniform = (kv_bytes_per > 0 && (kv_bytes_per % 16) == 0);
      for (const auto& d : context.deferred_kv) {
        if (!d.rows.defined() || !d.rows.is_contiguous() ||
            static_cast<int64_t>(d.rows.nbytes()) != kv_bytes_per ||
            (reinterpret_cast<uintptr_t>(d.rows.data_ptr()) % 16) != 0) {
          uniform = false;
          break;
        }
      }
      if (uniform) {
        const auto u8_opts =
            context.deferred_kv[0].rows.options().dtype(torch::kUInt8);
        packed_kv = torch::empty(
            {static_cast<int64_t>(context.deferred_kv.size()), kv_bytes_per},
            u8_opts);
        if (is_root) {
          std::vector<torch::Tensor> kv_srcs;
          kv_srcs.reserve(context.deferred_kv.size());
          for (const auto& d : context.deferred_kv) {
            kv_srcs.push_back(d.rows);
          }
          kv_coalesced =
              xllm::kernel::musa::multi_tensor_pack_bytes(kv_srcs, packed_kv);
        } else {
          kv_coalesced = true;
        }
        if (kv_coalesced) {
          kv_work = context.cp_group->broadcast_async(packed_kv, root_rank);
        }
      }
    }

    // Group 2+: Partition direct-slot deferred_states by bytes_per_item (e.g.
    // 48x conv_cache 60KB and 48x ssm_cache 3MB) and issue 1 async broadcast
    // per size group back-to-back onto the MCCL stream.
    struct StateGroup {
      int64_t bytes_per = 0;
      std::vector<torch::Tensor> slot_views;
      torch::Tensor packed;
      c10::intrusive_ptr<c10d::Work> work;
    };
    std::vector<StateGroup> state_groups;
    std::vector<size_t> uncoalesced_state_idx;
    for (size_t i = 0; i < context.deferred_states.size(); ++i) {
      DeferredState& d = context.deferred_states[i];
      if (d.single_slot_id >= 0 && d.single_slot_id < d.cache.size(0) &&
          d.indices.numel() == 1 && d.cache.is_contiguous()) {
        torch::Tensor view = d.cache.narrow(/*dim=*/0, d.single_slot_id, 1);
        const int64_t b = static_cast<int64_t>(view.nbytes());
        if (b > 0 && (b % 16) == 0 &&
            (reinterpret_cast<uintptr_t>(view.data_ptr()) % 16) == 0) {
          StateGroup* target = nullptr;
          for (auto& g : state_groups) {
            if (g.bytes_per == b && g.slot_views.size() < 128) {
              target = &g;
              break;
            }
          }
          if (target == nullptr) {
            state_groups.emplace_back();
            target = &state_groups.back();
            target->bytes_per = b;
          }
          target->slot_views.push_back(std::move(view));
          continue;
        }
      }
      uncoalesced_state_idx.push_back(i);
    }

    for (auto& g : state_groups) {
      const auto u8_opts = g.slot_views[0].options().dtype(torch::kUInt8);
      g.packed = torch::empty(
          {static_cast<int64_t>(g.slot_views.size()), g.bytes_per}, u8_opts);
      if (is_root) {
        CHECK(xllm::kernel::musa::multi_tensor_pack_bytes(g.slot_views,
                                                          g.packed));
      }
      g.work = context.cp_group->broadcast_async(g.packed, root_rank);
    }

    const bool can_defer_kv =
        defer_sync && state_groups.empty() && uncoalesced_state_idx.empty();
    // Now drain KV first so Rank 0 runs write_kv_rows on compute stream while
    // state_groups finish transferring on MCCL stream!
    if (kv_coalesced) {
      if (can_defer_kv && kv_work.defined()) {
        std::function<void()> post_wait;
        if (!is_root) {
          const torch::Tensor root_slots = slots_of(context, root_rank);
          auto deferred_kv_copy = std::move(context.deferred_kv);
          post_wait = [packed_kv,
                       root_slots,
                       deferred_kv = std::move(deferred_kv_copy)]() {
            for (size_t i = 0; i < deferred_kv.size(); ++i) {
              const DeferredKv& deferred = deferred_kv[i];
              const torch::Tensor slice =
                  packed_kv.select(/*dim=*/0, static_cast<int64_t>(i))
                      .view(deferred.rows.scalar_type())
                      .view(deferred.rows.sizes());
              const torch::Tensor kv_to_write =
                  deferred.is_fp8_wire ? slice.view(torch::kFloat8_e4m3fn)
                                       : slice;
              write_kv_rows(kv_to_write,
                            root_slots,
                            deferred.k_cache,
                            deferred.v_cache,
                            deferred.num_kv_heads,
                            deferred.head_dim);
            }
          };
        }
        enqueue_pending_deferred_work(
            std::move(kv_work), {packed_kv}, std::move(post_wait));
        context.deferred_kv.clear();
        context.deferred_states.clear();
        return;
      }
      if (kv_work.defined()) {
        kv_work->wait();
      }
      if (!is_root) {
        const torch::Tensor root_slots = slots_of(context, root_rank);
        for (size_t i = 0; i < context.deferred_kv.size(); ++i) {
          DeferredKv& deferred = context.deferred_kv[i];
          const torch::Tensor slice =
              packed_kv.select(/*dim=*/0, static_cast<int64_t>(i))
                  .view(deferred.rows.scalar_type())
                  .view(deferred.rows.sizes());
          const torch::Tensor kv_to_write =
              deferred.is_fp8_wire ? slice.view(torch::kFloat8_e4m3fn) : slice;
          write_kv_rows(kv_to_write,
                        root_slots,
                        deferred.k_cache,
                        deferred.v_cache,
                        deferred.num_kv_heads,
                        deferred.head_dim);
        }
      }
    } else if (can_defer_kv && !context.deferred_kv.empty()) {
      const torch::Tensor root_slots = slots_of(context, root_rank);
      for (DeferredKv& deferred : context.deferred_kv) {
        torch::Tensor rows = deferred.rows.contiguous();
        auto work = context.cp_group->broadcast_async(rows, root_rank);
        std::function<void()> post_wait;
        if (!is_root) {
          post_wait = [rows,
                       root_slots,
                       k_cache = deferred.k_cache,
                       v_cache = deferred.v_cache,
                       num_kv_heads = deferred.num_kv_heads,
                       head_dim = deferred.head_dim,
                       is_fp8_wire = deferred.is_fp8_wire]() {
            const torch::Tensor kv_to_write =
                is_fp8_wire ? rows.view(torch::kFloat8_e4m3fn) : rows;
            write_kv_rows(kv_to_write,
                          root_slots,
                          k_cache,
                          v_cache,
                          num_kv_heads,
                          head_dim);
          };
        }
        enqueue_pending_deferred_work(
            std::move(work), {rows}, std::move(post_wait));
      }
      context.deferred_kv.clear();
      context.deferred_states.clear();
      return;
    } else {
      for (DeferredKv& deferred : context.deferred_kv) {
        broadcast_rows(deferred.rows, root_rank, context);
        if (!is_root) {
          const torch::Tensor kv_to_write =
              deferred.is_fp8_wire ? deferred.rows.view(torch::kFloat8_e4m3fn)
                                   : deferred.rows;
          write_kv_rows(kv_to_write,
                        slots_of(context, root_rank),
                        deferred.k_cache,
                        deferred.v_cache,
                        deferred.num_kv_heads,
                        deferred.head_dim);
        }
      }
    }

    for (auto& g : state_groups) {
      if (g.work.defined()) {
        g.work->wait();
      }
      if (!is_root) {
        CHECK(xllm::kernel::musa::multi_tensor_unpack_bytes(g.packed,
                                                            g.slot_views));
      }
    }
    for (size_t idx : uncoalesced_state_idx) {
      DeferredState& deferred = context.deferred_states[idx];
      broadcast_cache_rows(deferred.cache,
                           deferred.indices,
                           root_rank,
                           context,
                           deferred.single_slot_id);
    }

    context.deferred_kv.clear();
    context.deferred_states.clear();
    return;
  }

  for (DeferredKv& deferred : context.deferred_kv) {
    if (deferred.work.defined()) {
      deferred.work->wait();
    } else {
      broadcast_rows(deferred.rows, root_rank, context);
    }
    if (context.cp_rank != root_rank) {
      const torch::Tensor kv_to_write =
          deferred.is_fp8_wire ? deferred.rows.view(torch::kFloat8_e4m3fn)
                               : deferred.rows;
      write_kv_rows(kv_to_write,
                    slots_of(context, root_rank),
                    deferred.k_cache,
                    deferred.v_cache,
                    deferred.num_kv_heads,
                    deferred.head_dim);
    }
  }
  for (DeferredState& deferred : context.deferred_states) {
    if (deferred.work.defined()) {
      deferred.work->wait();
      if (context.cp_rank != root_rank && !deferred.in_place) {
        deferred.cache.index_put_({deferred.indices}, deferred.rows);
      }
    } else {
      broadcast_cache_rows(deferred.cache,
                           deferred.indices,
                           root_rank,
                           context,
                           deferred.single_slot_id);
    }
  }
  context.deferred_kv.clear();
  context.deferred_states.clear();
}

torch::Tensor finish_state_only(const torch::Tensor& local_hidden_states,
                                Context& context,
                                bool defer_sync) {
  complete_deferred_transfers(context, defer_sync);
  // Join async MCCL sends onto the active compute/capture stream before
  // exiting the forward pass, since gather_rows is skipped here.
  join_pending_sends(context);
  context.in_flight_sends.clear();
  return local_hidden_states;
}

torch::Tensor finish(const torch::Tensor& local_hidden_states,
                     Context& context) {
  complete_deferred_transfers(context);
  join_pending_sends(context);
  torch::Tensor hidden_states = gather_rows(local_hidden_states, context);
  context.in_flight_sends.clear();
  return hidden_states;
}

}  // namespace xllm::layer::musa_pcp
