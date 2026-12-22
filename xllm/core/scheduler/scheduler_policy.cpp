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

#include "scheduler/scheduler_policy.h"

#include <absl/time/clock.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "async_response_processor.h"
#include "common/metrics.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/kv_cache_store_config.h"
#include "core/framework/config/parallel_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/config/speculative_config.h"
#if defined(USE_MUSA)
#include "core/framework/kv_cache/cache_layout_builder.h"
#endif
#include "framework/batch/batch_factory.h"
#include "framework/block/block_manager_pool.h"
#include "framework/model/model_args.h"
#include "framework/request/priority_comparator.h"
#include "core/util/env_var.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

// Align chunk down to kv_split_size*block_size.
// TODO: refactor kv-split block mapping to remove this limitation.
inline size_t maybe_align_cp_chunk_tokens(size_t num_tokens,
                                          int32_t kv_split_size,
                                          int32_t block_size,
                                          size_t remaining_in_seq) {
  if (kv_split_size <= 1) {
    return num_tokens;
  }
  if (block_size <= 0 || num_tokens == 0) {
    return num_tokens;
  }
  if (num_tokens >= remaining_in_seq) {
    return num_tokens;
  }
  const size_t kv_term =
      static_cast<size_t>(kv_split_size) * static_cast<size_t>(block_size);
  if (num_tokens < kv_term) {
    return num_tokens;
  }
  return (num_tokens / kv_term) * kv_term;
}

// Estimate extra blocks needed for a decode step with speculative tokens.
size_t estimate_decode_extra_blocks(Sequence* sequence,
                                    size_t updated_num_tokens,
                                    size_t block_size) {
  const size_t num_blocks = sequence->kv_state().num_blocks(BlockType::KV);
  const size_t num_blocks_needed =
      (updated_num_tokens + block_size - 1) / block_size;
  if (num_blocks_needed > num_blocks) {
    return num_blocks_needed - num_blocks;
  }
  if (sequence->check_beam_search() &&
      !sequence->kv_state().src_blocks().empty() &&
      sequence->kv_state().need_swap()) {
    return 1;
  }
  return 0;
}

size_t get_sequence_free_blocks_for_rank(KVCacheManager* kv_cache_manager,
                                         int32_t dp_rank) {
  const auto free_blocks = kv_cache_manager->num_free_blocks();
  if (free_blocks.empty()) {
    return 0;
  }
  if (dp_rank >= 0 && static_cast<size_t>(dp_rank) < free_blocks.size()) {
    return free_blocks[dp_rank];
  }
  return util::max(free_blocks);
}

void restore_skipped_requests(
    RequestPriorityQueue* queue,
    const std::vector<std::shared_ptr<Request>>& skipped) {
  for (auto it = skipped.rbegin(); it != skipped.rend(); ++it) {
    queue->push(*it);
  }
}

#if defined(USE_MUSA)
// Qwen4 DP uses an engine-wide sequence budget and a per-rank token budget.
// Admit at most two requests per rank. The executor still checks the actual
// per-rank singleton shape before selecting the unpaged graph.
bool qwen4_dp_b2(const SchedulerState& state) {
  static const bool enabled = util::get_bool_env("XLLM_QWEN4_DP_B2", false);
  if (!enabled || state.options.dp_size() <= 1) {
    return false;
  }
  static const bool unpaged =
      util::get_bool_env("XLLM_QWEN4_UNPAGED_PREFILL_GRAPH", false);
  const auto& cfg = ExecutionConfig::get_instance();
  return unpaged && cfg.enable_graph() &&
         cfg.enable_prefill_piecewise_graph() &&
         state.options.enable_disagg_pd() &&
         state.options.instance_role() == InstanceRole::PREFILL &&
         state.options.cp_size() == 1 &&
         state.options.enable_chunked_prefill() &&
         state.options.max_seqs_per_batch() == 2LL * state.options.dp_size() &&
         state.options.max_tokens_per_chunk_for_prefill() == 2048 &&
         state.options.max_tokens_per_batch() >= 4096 &&
         has_linear_attention_layers(state.model_args) &&
         is_qwen4_moe_model_type(state.model_args.model_type()) &&
         !use_qwen4_paged_indexer(state.model_args);
}

struct DpAssignment {
  int64_t age_ms = 0;
  int64_t limit_ms = 0;
  size_t available = 0;
  size_t blocked = 0;
  int32_t blocked_rank = -1;
  int32_t free_count = 0;
};

// Updated only on admission, never on speculative placement or retry.
// A scheduler owns one admission thread. Separate engines use separate threads.
struct Qwen4Recent {
  static constexpr size_t kRanks = 5;
  static constexpr size_t kWindow = 24;
  int32_t history[kWindow]{};
  size_t count[kRanks]{};
  size_t seen[kRanks]{};
  size_t n = 0;

  void admit(int32_t rank) {
    if (rank < 0 || static_cast<size_t>(rank) >= kRanks) return;
    const size_t slot = n % kWindow;
    if (n >= kWindow) --count[history[slot]];
    history[slot] = rank;
    ++count[rank];
    seen[rank] = ++n;
  }
};
thread_local Qwen4Recent qwen4_recent;

bool qwen4_short_match(size_t size, size_t hit) {
  return size >= 16384 && hit <= 8192 && hit * 5 <= size * 2;
}

// Restrict choices to completely idle workers with enough available KV.
// Once a turn has a substantial prefix, allow only equally good cache hits.
int32_t qwen4_target(const Qwen4Recent& recent,
                     const std::vector<size_t>& counts,
                     const std::vector<size_t>& used,
                     const size_t* hits,
                     size_t capacity,
                     size_t needed,
                     size_t tokens,
                     size_t best) {
  if (counts.size() != Qwen4Recent::kRanks || used.size() != counts.size() ||
      needed == 0 || needed > capacity || tokens < 16384 ||
      std::count(counts.begin(), counts.end(), size_t{0}) < 3)
    return -1;
  const bool cold = qwen4_short_match(tokens, best);
  int32_t choice = -1;
  for (int32_t i = 0; i < static_cast<int32_t>(counts.size()); ++i) {
    if (counts[i] || used[i] > capacity - needed || (!cold && hits[i] != best))
      continue;
    if (choice < 0 || recent.count[i] < recent.count[choice] ||
        (recent.count[i] == recent.count[choice] &&
         (recent.seen[i] < recent.seen[choice] ||
          (recent.seen[i] == recent.seen[choice] && hits[i] > hits[choice]))))
      choice = i;
  }
  return choice;
}

// Queue age is measured from arrival. Preserve the original policy for
// small gains. For large gains, budget roughly one more B2 step per
// full chunk, bounded even if the preferred rank stays occupied.
int64_t qwen4_large_prefix_limit(size_t gain, int64_t normal, int64_t ceiling) {
  if (gain < 2048 || normal <= 0 || ceiling <= normal) {
    return normal;
  }
  const int64_t chunks = static_cast<int64_t>(std::min<size_t>(gain / 2048, 8));
  return std::max(normal, std::min<int64_t>(ceiling, 700 + 275 * chunks));
}

// Keep a *new* request in the waiting queue if the currently eligible
// rank would lose a large prefix. Never wait on an assigned continuation,
// never dispatch to a busy rank, and bound total wait by request age.
bool qwen4_dp_wait_for_prefix(const SchedulerState& state,
                              Sequence* seq,
                              const BlockManagerPool* pool,
                              const int32_t selected,
                              const int64_t age_ms,
                              DpAssignment* assignment = nullptr) {
  static const int64_t wait_ms = std::clamp<int64_t>(
      util::get_int_env("XLLM_QWEN4_DP_PREFIX_WAIT_MS", 0), 0, 1500);
  static const bool protect_large =
      util::get_bool_env("XLLM_QWEN4_DP_KEEP_CHUNK", false) &&
      util::get_bool_env("XLLM_QWEN4_ASYNC_PREFILL_DP", false);
  const int64_t ceiling =
      protect_large ? std::max<int64_t>(wait_ms, 2400) : wait_ms;
  const bool expired = wait_ms == 0 || age_ms < 0 || age_ms >= ceiling;
  if ((expired && assignment == nullptr) || pool == nullptr || seq == nullptr ||
      seq->dp_rank() >= 0 || selected < 0 || !state.enable_prefix_cache ||
      !qwen4_dp_b2(state) || seq->kv_state().has_any_blocks()) {
    return false;
  }
  const auto& busy = state.busy_dp_ranks;
  const int32_t dp = state.options.dp_size();
  if (selected >= dp) {
    return false;
  }
  // A pair already admitted to this step also makes that rank ineligible.
  std::vector<int32_t> count(dp, 0);
  for (const auto* running : state.running_sequences) {
    if (running && running->is_prefill_stage() && running->dp_rank() >= 0 &&
        running->dp_rank() < dp) {
      ++count[running->dp_rank()];
    }
  }
  size_t best = 0;
  if (assignment != nullptr) {
    assignment->age_ms = age_ms;
    assignment->free_count = static_cast<int32_t>(std::count_if(
        count.begin(), count.end(), [](int32_t n) { return n < 2; }));
  }
  for (int32_t i = 0; i < dp; ++i) {
    if (assignment != nullptr && count[i] < 2 &&
        static_cast<size_t>(i) < busy.size() && busy[i]) {
      --assignment->free_count;
    }
    if (i == selected ||
        (count[i] < 2 && (static_cast<size_t>(i) >= busy.size() || !busy[i]))) {
      continue;
    }
    const size_t hit = pool->probe_prefix_hit_tokens(seq, i);
    if (assignment != nullptr && hit > best) {
      assignment->blocked_rank = i;
    }
    best = std::max(best, hit);
  }
  // One lost Qwen4 GDN checkpoint is frequently 1,536 to 2,048 tokens.
  // Opt in independently of the general wait cap and the ranking experiment.
  static const bool one_chunk =
      util::get_bool_env("XLLM_QWEN4_DP_KEEP_ONE", false);
  static const size_t threshold = static_cast<size_t>(std::clamp<int64_t>(
      util::get_int_env("XLLM_QWEN4_DP_KEEP_MIN", 1536), 512, 4096));
  const size_t min_gain = one_chunk ? threshold : 4096;
  if (best < min_gain && assignment == nullptr) {
    return false;
  }
  const size_t available = pool->probe_prefix_hit_tokens(seq, selected);
  if (assignment != nullptr) {
    assignment->available = available;
    assignment->blocked = best;
  }
  if (best <= available || best - available < min_gain) {
    return false;
  }
  // A bounded total-age allowance includes all preceding queue time.
  // The one-checkpoint case can wait for up to one two-sequence step.
  const int64_t chunks = static_cast<int64_t>((best - available) / 2048);
  static const int64_t min_ms = std::clamp<int64_t>(
      util::get_int_env("XLLM_QWEN4_DP_KEEP_MS", 250), 0, 1000);
  const int64_t allowance =
      one_chunk ? std::max<int64_t>(min_ms, chunks * 175) : chunks * 115;
  const int64_t normal = std::min(wait_ms, allowance);
  const int64_t limit = protect_large ? qwen4_large_prefix_limit(
                                            best - available, normal, ceiling)
                                      : normal;
  if (limit > normal && age_ms >= normal && age_ms < limit) {
    LOG_FIRST_N(INFO, 32) << "[QWEN4_DP_CHUNK] gain=" << best - available
                          << " age_ms=" << age_ms << " limit_ms=" << limit;
  }
  if (assignment != nullptr) {
    assignment->limit_ms = limit;
  }
  if (expired || age_ms >= limit) {
    return false;
  }
  LOG_FIRST_N(INFO, 12) << "[QWEN4_DP_WAIT] eligible_hit=" << available
                        << " busy_hit=" << best << " age_ms=" << age_ms
                        << " limit_ms=" << limit;
  return true;
}

// Prefer an already warm turn on its only best rank over one long
// continuation. Preserve the first slot and never take a second turn from
// the same rank before prior long work can advance.
bool qwen4_dp_shorter(size_t total,
                      size_t hit,
                      size_t remaining,
                      size_t threshold) {
  if (hit == 0 || total <= hit || threshold == 0) {
    return false;
  }
  const size_t fresh = total - hit;
  return fresh <= threshold && remaining > 4096 && fresh <= remaining / 2;
}

std::shared_ptr<Request> qwen4_dp_local_turn(const SchedulerState& state,
                                             const BlockManagerPool* pool,
                                             Sequence* candidate,
                                             size_t threshold) {
  if (!pool || !candidate || !candidate->is_prefill_stage() ||
      !candidate->kv_state().has_any_blocks()) {
    return nullptr;
  }
  const int32_t rank = candidate->dp_rank();
  const int32_t dp = state.options.dp_size();
  if (rank < 0 || rank >= dp ||
      (static_cast<size_t>(rank) < state.busy_dp_ranks.size() &&
       state.busy_dp_ranks[rank])) {
    return nullptr;
  }
  const size_t cached = candidate->kv_cache_tokens_num();
  const size_t total = candidate->num_tokens();
  if (total <= cached || total - cached <= 4096) {
    return nullptr;
  }
  size_t active = 0;
  for (const auto* seq : state.running_sequences) {
    if (seq && seq->dp_rank() == rank) {
      if (!seq->is_chunked_prefill_stage()) {
        return nullptr;
      }
      ++active;
    }
  }
  if (active != 1) {
    return nullptr;
  }

  // A bypass can temporarily raise the number of residents to three.
  // Drain any such backlog before considering another one.
  for (const auto& req : state.chunk_queue) {
    if (!req || req->sequences().size() != 1 || !req->sequences()[0]) {
      return nullptr;
    }
    const Sequence* seq = req->sequences()[0].get();
    if (seq != candidate && seq->dp_rank() == rank) {
      return nullptr;
    }
  }
  std::shared_ptr<Request> best;
  size_t shortest = threshold;
  for (const auto& req : state.prefill_queue) {
    if (!req || req->cancelled() || req->finished() ||
        req->sequences().size() != 1 || !req->sequences()[0] ||
        req->check_beam_search()) {
      continue;
    }
    auto* seq = req->sequences()[0].get();
    if (seq->dp_rank() >= 0 || seq->kv_state().has_any_blocks() ||
        seq->kv_cache_tokens_num() != 0 || !seq->is_prefill_stage()) {
      continue;
    }
    const size_t hit = pool->probe_prefix_hit_tokens(seq, rank);
    if (!qwen4_dp_shorter(seq->num_tokens(), hit, total - cached, shortest)) {
      continue;
    }
    bool local = true;
    for (int32_t i = 0; i < dp; ++i) {
      if (i != rank && pool->probe_prefix_hit_tokens(seq, i) >= hit) {
        local = false;
        break;
      }
    }
    if (local) {
      best = req;
      shortest = seq->num_tokens() - hit - 1;
    }
  }
  return best;
}

// Accept a smaller history boundary only if the rest of the prompt
// fits in as few full chunks as the old plan. A history split cannot
// trigger a second warm prompt-end split on its continuation.
bool qwen4_dp_history_cut(size_t remaining,
                          size_t chunk,
                          size_t step,
                          size_t advance,
                          size_t minimum) {
  if (chunk != 2048 || step != chunk || advance < minimum || advance >= step ||
      advance == 0 || remaining <= step) {
    return false;
  }
  return (remaining - advance - 1) / chunk == (remaining - step - 1) / chunk;
}

// Extend only an existing B2 continuation after its history checkpoint.
// Keep the split selected by the normal policy, the 2K singleton graph
// and the scheduler's actual rank budget intact.
bool qwen4_dp_can_finish_tail(size_t remaining,
                              size_t step,
                              size_t limit,
                              size_t budget,
                              size_t initial_hit,
                              size_t cached,
                              size_t history) {
  return step == 2048 && remaining > step && remaining <= limit &&
         remaining <= budget && initial_hit > 0 && cached > initial_hit &&
         history > 0 && history <= cached;
}

// MUSA piecewise prefill graphs cover one sequence of a model with linear
// attention; when CP=2 PCP multi-batching is enabled, multiple medium/warm
// prefill sequences can be packed into one eager PCP batch while full-chunk
// single requests continue to replay piecewise graphs.
bool limit_prefill_to_one_sequence(const SchedulerState& state) {
  const ExecutionConfig& execution_config = ExecutionConfig::get_instance();
  return execution_config.enable_graph() &&
         execution_config.enable_prefill_piecewise_graph() &&
         has_linear_attention_layers(state.model_args);
}

bool musa_pcp_multibatch_enabled(const SchedulerState& state) {
  if (state.options.cp_size() != 2 ||
      !util::get_bool_env("XLLM_MUSA_PCP", true) ||
      !util::get_bool_env("XLLM_MUSA_PCP_MULTIBATCH", true)) {
    return false;
  }
  return util::get_int_env("XLLM_MUSA_PCP_MAX_BATCH_SEQS", 4) > 1;
}

size_t musa_prefill_seq_cap_per_dp(const SchedulerState& state) {
  if (musa_pcp_multibatch_enabled(state)) {
    return static_cast<size_t>(
        std::max<int64_t>(1, util::get_int_env("XLLM_MUSA_PCP_MAX_BATCH_SEQS", 4)));
  }
  if (qwen4_dp_b2(state)) {
    LOG_FIRST_N(INFO, 1) << "[QWEN4_DP_B2] max two sequences per rank, dp="
                         << state.options.dp_size();
    return 2;
  }
  if (limit_prefill_to_one_sequence(state)) {
    return 1;
  }
  return 0;
}

size_t musa_pcp_min_seq_tokens() {
  return static_cast<size_t>(
      std::max<int64_t>(128, util::get_int_env("XLLM_MUSA_PCP_MIN_SEQ_TOKENS", 768)));
}

size_t musa_pcp_max_batch_tokens(const ContinuousScheduler::Options& options) {
  const int64_t env_cap = util::get_int_env("XLLM_MUSA_PCP_MAX_BATCH_TOKENS", 0);
  if (env_cap > 0) {
    return std::min<size_t>(
        static_cast<size_t>(env_cap),
        static_cast<size_t>(options.max_tokens_per_batch()));
  }
  return std::min<size_t>(
      static_cast<size_t>(options.max_tokens_per_chunk_for_prefill()),
      static_cast<size_t>(options.max_tokens_per_batch()));
}

size_t sum_prefill_sequence_budgets(const std::vector<Sequence*>& sequences,
                                    const std::vector<size_t>& budgets) {
  size_t total = 0;
  const size_t n = std::min(sequences.size(), budgets.size());
  for (size_t i = 0; i < n; ++i) {
    if (sequences[i] != nullptr && sequences[i]->is_prefill_stage()) {
      total += budgets[i];
    }
  }
  return total;
}

bool all_scheduled_prefills_meet_min_tokens(
    const std::vector<Sequence*>& sequences,
    const std::vector<size_t>& budgets,
    size_t min_tokens) {
  const size_t n = std::min(sequences.size(), budgets.size());
  for (size_t i = 0; i < n; ++i) {
    if (sequences[i] != nullptr && sequences[i]->is_prefill_stage() &&
        budgets[i] < min_tokens) {
      return false;
    }
  }
  return true;
}

size_t count_prefill_sequences(const std::vector<Sequence*>& sequences) {
  return static_cast<size_t>(std::count_if(
      sequences.begin(), sequences.end(), [](const Sequence* sequence) {
        return sequence != nullptr && sequence->is_prefill_stage();
      }));
}
#endif

}  // namespace

// =============================================================================
// Construction
// =============================================================================

SchedulerPolicy::SchedulerPolicy(const BatchMode& mode,
                                 const ContinuousScheduler::Options& options)
    : batch_mode_(mode), options_(options) {}

bool SchedulerPolicy::should_limit_prefill_requests(
    const SchedulerState& state) const {
#if defined(USE_MUSA)
  if (musa_prefill_seq_cap_per_dp(state) > 0) {
    return true;
  }
#endif
  return state.model_args.max_concurrent_prefills_per_dp() > 0;
}

int32_t SchedulerPolicy::select_prefill_dp_rank(
    const Sequence* sequence,
    const SchedulerState& state) const {
  size_t cap =
      static_cast<size_t>(state.model_args.max_concurrent_prefills_per_dp());
#if defined(USE_MUSA)
  const size_t musa_cap = musa_prefill_seq_cap_per_dp(state);
  if (musa_cap > 0) {
    cap = cap > 0 ? std::min<size_t>(cap, musa_cap) : musa_cap;
  }
#endif
  const int32_t dp_size = state.options.dp_size();
  std::vector<size_t> per_dp_counts(dp_size, 0);
  for (int32_t r = 0;
       r < dp_size && static_cast<size_t>(r) < state.busy_dp_ranks.size();
       ++r) {
    if (state.busy_dp_ranks[r]) {
      per_dp_counts[r] = cap;
    }
  }
  for (const auto& request : state.running_requests) {
    if (request == nullptr) {
      continue;
    }
    std::vector<bool> counted_dp_ranks(dp_size, false);
    for (const auto& running_sequence : request->sequences()) {
      if (!running_sequence || !running_sequence->is_prefill_stage()) {
        continue;
      }
      const int32_t dp_rank = running_sequence->dp_rank();
      if (dp_rank >= 0 && dp_rank < dp_size && !counted_dp_ranks[dp_rank]) {
        ++per_dp_counts[dp_rank];
        counted_dp_ranks[dp_rank] = true;
      }
    }
  }

  const int32_t current_dp_rank = sequence->dp_rank();
  if (current_dp_rank >= 0 && current_dp_rank < dp_size) {
    return per_dp_counts[current_dp_rank] < cap ? current_dp_rank : -1;
  }

  const size_t total_blocks =
      static_cast<size_t>(state.kv_cache_manager->num_blocks());
  const std::vector<size_t> used_blocks =
      state.kv_cache_manager->num_used_blocks();
  const auto* pool =
      state.enable_prefix_cache && dp_size > 1
          ? dynamic_cast<const BlockManagerPool*>(state.kv_cache_manager)
          : nullptr;
  // Prefer a free rank on equal cache matches, then break ties by
  // available KV blocks and the original rotating cursor.
#if defined(USE_MUSA)
  size_t rank_hits[Qwen4Recent::kRanks]{};
#endif
  bool spread_ties = false;
#if defined(USE_MUSA)
  spread_ties = qwen4_dp_b2(state);
#endif
  size_t min_count = std::numeric_limits<size_t>::max();
  size_t max_hit_tokens = 0;
  size_t max_available = 0;
  std::vector<int32_t> candidates;
  candidates.reserve(dp_size);
  for (int32_t dp_rank = 0; dp_rank < dp_size; ++dp_rank) {
    if (static_cast<size_t>(dp_rank) >= used_blocks.size() ||
        per_dp_counts[dp_rank] >= cap) {
      continue;
    }
    const size_t hit = pool != nullptr
                           ? pool->probe_prefix_hit_tokens(
                                 const_cast<Sequence*>(sequence), dp_rank)
                           : 0;
    const size_t avail = total_blocks >= used_blocks[dp_rank]
                             ? total_blocks - used_blocks[dp_rank]
                             : 0;
#if defined(USE_MUSA)
    if (spread_ties && dp_size == 5) rank_hits[dp_rank] = hit;
#endif
    const size_t count = spread_ties ? per_dp_counts[dp_rank] : 0;
    if (candidates.empty() || hit > max_hit_tokens ||
        (hit == max_hit_tokens &&
         (count < min_count ||
          (count == min_count && avail > max_available)))) {
      min_count = count;
      max_hit_tokens = hit;
      max_available = avail;
      candidates.clear();
      candidates.push_back(dp_rank);
    } else if (hit == max_hit_tokens && count == min_count &&
               avail == max_available) {
      candidates.push_back(dp_rank);
    }
  }
  if (candidates.empty()) {
    return -1;
  }
#if defined(USE_MUSA)
  static const bool async_dp =
      util::get_bool_env("XLLM_QWEN4_ASYNC_PREFILL_DP", false);
  static const bool balance_idle =
      util::get_bool_env("XLLM_QWEN4_DP_BALANCE_IDLE", false);
  if (balance_idle && async_dp && spread_ties && dp_size == 5 && pool &&
      sequence->mm_data().valid() &&
      !const_cast<Sequence*>(sequence)->check_beam_search() &&
      sequence->kv_cache_tokens_num() == 0 && sequence->num_tokens() >= 16384 &&
      (qwen4_short_match(sequence->num_tokens(), max_hit_tokens) ||
       std::count(rank_hits, rank_hits + 5, max_hit_tokens) > 1) &&
      std::count(per_dp_counts.begin(), per_dp_counts.end(), size_t{0}) >= 3) {
    auto best = max_hit_tokens;
    for (int32_t r = 0; r < dp_size; ++r) {
      if (per_dp_counts[r] >= cap) {
        best = std::max(
            best,
            pool->probe_prefix_hit_tokens(const_cast<Sequence*>(sequence), r));
      }
    }
    const auto block = state.kv_cache_manager->block_size();
    const auto needed =
        block > 0 ? (sequence->num_tokens() - 1) / block + 1 : 0;
    const int32_t dest = qwen4_target(qwen4_recent,
                                      per_dp_counts,
                                      used_blocks,
                                      rank_hits,
                                      total_blocks,
                                      needed,
                                      sequence->num_tokens(),
                                      best);
    if (dest >= 0) {
      if (qwen4_short_match(sequence->num_tokens(), best)) {
        LOG_FIRST_N(INFO, 64)
            << "[QWEN4_DP_SPREAD] id=" << sequence->request_id()
            << " rank=" << dest << " best=" << best
            << " prompt=" << sequence->num_tokens();
      } else {
        LOG_FIRST_N(INFO, 64)
            << "[QWEN4_DP_LOCAL] id=" << sequence->request_id()
            << " rank=" << dest << " best=" << best
            << " recent=" << qwen4_recent.count[dest];
      }
      return dest;
    }
  }
#endif
  static std::atomic<size_t> rr_cursor{0};
  const size_t idx =
      rr_cursor.fetch_add(1, std::memory_order_relaxed) % candidates.size();
  return candidates[idx];
}

void SchedulerPolicy::adjust_latency_budget_and_reorder(
    RequestPriorityQueue* /*first_queue*/,
    RequestPriorityQueue* /*second_queue*/,
    double& /*latency_budget*/,
    bool /*for_prefill*/,
    const SchedulerState& /*state*/) {}

// =============================================================================
// Common phases
// =============================================================================

void SchedulerPolicy::drain_request_queue(
    SchedulerState& state,
    folly::MPMCQueue<std::shared_ptr<Request>>& request_queue) {
  std::vector<std::shared_ptr<Request>> incoming;
  std::shared_ptr<Request> request;
  while (request_queue.read(request)) {
    CHECK(request);
    incoming.emplace_back(std::move(request));
  }
  if (incoming.empty()) {
    return;
  }
  // MPMC drain order is not arrival order across producer threads. Restore
  // FCFS before the waiting queues see the batch.
  if (batch_mode_.priority_strategy == "fcfs") {
    std::stable_sort(incoming.begin(),
                     incoming.end(),
                     create_comparator("fcfs", /*is_reversed=*/true));
  }

  for (std::shared_ptr<Request>& queued : incoming) {
    if (!state.enable_prefix_cache &&
        !(state.options.enable_disagg_pd() &&
          state.options.instance_role().has_value() &&
          state.options.instance_role().value() != InstanceRole::DECODE)) {
      queued->expand_sequences(/*force=*/false);
    }

    const bool has_kv =
        queued->sequences()[0]->kv_state().kv_cache_tokens_num() > 0;
    const bool is_chunked_continuation =
        has_kv && batch_mode_.enable_chunked_prefill &&
        queued->sequences()[0]->is_chunked_prefill_stage();
    if (has_kv) {
      // Tail admissions bypass the running requeue path. Preserve its
      // connection, expansion and cache lifecycle before they wait for a slot.
      queued->update_connection_status();
      if (queued->finished() || queued->cancelled()) {
        // collect_finished owns terminal cleanup before active requeueing.
        state.running_requests.emplace_back(queued);
        continue;
      }
      handle_running_requests(queued, state);
    }

    if (!has_kv) {
      // New request goes to waiting queue (back = FIFO from MPMC).
      state.prefill_queue.push(queued, /*if_back=*/true);
    } else if (is_chunked_continuation) {
      // Partial prefill continuation. Keep it on the chunk tail so a newer
      // full prompt cannot be requeued ahead of it.
      if (batch_mode_.priority_strategy == "fcfs") {
        state.chunk_queue.push(queued, /*if_back=*/true);
      } else {
        state.chunk_queue.push(queued);
      }
    } else if (batch_mode_.priority_strategy == "fcfs") {
      // PD decode handoff already has KV. Continuing runners are requeued at
      // the front of decode_queue. Putting this admission into
      // running_requests splices it into that front group, so it takes the
      // next free slot ahead of requests that already started and are waiting.
      // Under a full max_seqs batch those waiters never run again. Park the
      // new admission at the tail and let schedule_decode_from_queue admit it
      // after the current runners.
      state.decode_queue.push(queued, /*if_back=*/true);
    } else {
      state.decode_queue.push(queued);
    }
  }
}

bool SchedulerState::decode_inflight(
    const std::shared_ptr<Request>& request) const {
  return inflight_decode != nullptr &&
         std::find(inflight_decode->begin(), inflight_decode->end(), request) !=
             inflight_decode->end();
}

std::vector<std::shared_ptr<Request>> SchedulerPolicy::collect_finished(
    SchedulerState& state) {
  std::vector<std::shared_ptr<Request>> finished_requests;
  for (auto it = state.running_requests.rbegin();
       it != state.running_requests.rend();
       ++it) {
    if (*it == nullptr) {
      continue;
    }
    std::shared_ptr<Request> request = *it;
    request->update_connection_status();
    if (request->finished() || request->cancelled()) {
      if (state.decode_inflight(request)) {
        // Remove from scheduling now, but keep the entire request (including
        // KV, LINEAR and bootstrap state) until the last forward is collected.
        state.retiring_decode->push_back(request);
      } else {
        clear_mtp_bootstrap(request.get(), state);
        state.kv_cache_manager->deallocate(request.get());
        finished_requests.emplace_back(request);
      }
      *it = nullptr;
    }
  }
  return finished_requests;
}

void SchedulerPolicy::reset_batch_state(SchedulerState& state) {
  state.last_step_prefill = false;
  state.running_requests.clear();
  state.running_sequences.clear();
  state.running_sequences_budgets.clear();
}

// =============================================================================
// Requeue helper
// =============================================================================
// Prefill scheduling
// =============================================================================

void SchedulerPolicy::schedule_prefill_from_queue(
    RequestPriorityQueue* queue,
    SchedulerState& state,
    ScheduleBudget& budget,
    std::vector<std::shared_ptr<Request>>& finished,
    std::vector<size_t>& reserved_full_footprint) {
  if (queue == nullptr || queue->empty()) {
    return;
  }

  bool budget_exhausted = false;
  bool blocks_exhausted = false;
  std::vector<std::shared_ptr<Request>> skipped;
  const char* single_prefill_env =
      std::getenv("XLLM_DSV4_SINGLE_SEQUENCE_PREFILL");
  const bool single_sequence_prefill = !batch_mode_.enable_mix_batch &&
                                       single_prefill_env != nullptr &&
                                       std::string(single_prefill_env) == "1";
  if (single_sequence_prefill) {
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_SINGLE_SEQUENCE_PREFILL] one prefill sequence per step; "
           "decode sequence budget and KV admission checks remain unchanged";
  }

#if defined(USE_MUSA)
  const bool pcp_multibatch = musa_pcp_multibatch_enabled(state);
  const size_t pcp_min_tokens = musa_pcp_min_seq_tokens();
  const size_t pcp_max_tokens = musa_pcp_max_batch_tokens(options_);
  const bool pcp_allow_partial_join =
      util::get_bool_env("XLLM_MUSA_PCP_ALLOW_PARTIAL_JOIN", false);
  const auto* pcp_probe_pool =
      state.enable_prefix_cache
          ? dynamic_cast<const BlockManagerPool*>(state.kv_cache_manager)
          : nullptr;
  constexpr size_t kMaxPcpJoinScan = 8;
  size_t pcp_join_skipped = 0;
#endif
  while (!queue->empty() && budget.remaining_seq_budget > 0 &&
         budget.remaining_token_budget > 0 &&
         budget.latency_budget > budget.estimate_latency) {
#if defined(USE_MUSA)
    const size_t musa_cap_per_dp = musa_prefill_seq_cap_per_dp(state);
    const size_t scheduled_prefills =
        count_prefill_sequences(state.running_sequences);
    if (musa_cap_per_dp > 0 &&
        scheduled_prefills >=
            musa_cap_per_dp *
                static_cast<size_t>(
                    std::max<int32_t>(state.options.dp_size(), 1))) {
      break;
    }
    size_t pcp_remaining_tokens = pcp_max_tokens;
    if (pcp_multibatch && scheduled_prefills > 0) {
      if (!all_scheduled_prefills_meet_min_tokens(
              state.running_sequences,
              state.running_sequences_budgets,
              pcp_min_tokens)) {
        break;
      }
      const size_t used_pcp_tokens = sum_prefill_sequence_budgets(
          state.running_sequences, state.running_sequences_budgets);
      if (used_pcp_tokens + pcp_min_tokens > pcp_max_tokens) {
        break;
      }
      pcp_remaining_tokens = pcp_max_tokens - used_pcp_tokens;
    }
#endif
    // Keep the validated single-sequence SP prefill route while diagnosing
    // packed-prefill collectives. Do not serialize decode or reject pending
    // requests; they remain in this queue for subsequent prefill steps.
    if (single_sequence_prefill && !state.running_sequences.empty()) {
      break;
    }
    // Memory-utilization short-circuit.
    if (!options_.enable_disagg_pd() &&
        state.kv_cache_manager->kv_cache_utilization() >=
            SchedulerConfig::get_instance()
                .prefill_scheduling_memory_usage_threshold()) {
      blocks_exhausted = true;
      break;
    }

    std::shared_ptr<Request> request(queue->top());
    if (request->finished() || request->cancelled()) {
      clear_mtp_bootstrap(request.get(), state);
      state.kv_cache_manager->deallocate(request.get());
      finished.emplace_back(request);
      queue->pop_top();
      continue;
    }

    const size_t num_sequences = request->sequences().size();
    if (!request->preempted()) {
      CHECK(num_sequences == 1 || num_sequences == request->best_of())
          << "Waiting request should have either 1 or best_of("
          << request->best_of() << ") sequences, got " << num_sequences;
    }
#if defined(USE_MUSA)
    if (pcp_multibatch && scheduled_prefills > 0) {
      if (num_sequences != 1 || request->check_beam_search()) {
        break;
      }
      Sequence* cand_seq = request->sequences()[0].get();
      int32_t probe_dp = cand_seq->dp_rank();
      if (probe_dp < 0) {
        probe_dp = should_limit_prefill_requests(state)
                       ? select_prefill_dp_rank(cand_seq, state)
                       : 0;
      }
      if (probe_dp < 0) {
        break;
      }
      size_t cached = cand_seq->kv_state().kv_cache_tokens_num();
      if (cached == 0 && pcp_probe_pool != nullptr &&
          state.enable_prefix_cache) {
        cached = pcp_probe_pool->probe_prefix_hit_tokens(cand_seq, probe_dp);
      }
      const size_t total_toks = cand_seq->num_tokens();
      const size_t rem_toks = total_toks > cached ? total_toks - cached : 0;
      const int32_t kv_split =
          ::xllm::ParallelConfig::get_instance().kv_split_size_effective();
      size_t natural_chunk =
          batch_mode_.enable_chunked_prefill
              ? maybe_align_cp_chunk_tokens(
                    std::min<size_t>(rem_toks,
                                     options_.max_tokens_per_chunk_for_prefill()),
                    kv_split,
                    state.kv_cache_manager->block_size(),
                    rem_toks)
              : rem_toks;
      auto select_linear_ckpt_cut = [](const Sequence* s,
                                       size_t cur_cached,
                                       size_t cur_chunk,
                                       size_t align_stride,
                                       size_t max_chunk) -> size_t {
        if (s == nullptr || align_stride == 0 || cur_chunk == 0) {
          return cur_chunk;
        }
        const size_t total = s->num_tokens();
        if (total <= align_stride || cur_cached >= total) {
          return cur_chunk;
        }
        const Slice<int32_t> toks = s->tokens();
        const size_t scan_limit = std::min<size_t>(total, 8192);
        const size_t min_idx = total - scan_limit;
        constexpr size_t kNpos = std::numeric_limits<size_t>::max();
        auto is_im_start = [](int32_t t) { return t == 248045 || t == 151644; };
        auto is_im_end = [](int32_t t) { return t == 248046 || t == 151645; };

        size_t last_im_end = kNpos;
        for (size_t i = total; i > min_idx; --i) {
          if (is_im_end(toks[i - 1])) {
            last_im_end = i - 1;
            break;
          }
        }
        const size_t fine_stride =
            std::max<size_t>(align_stride, std::min<size_t>(max_chunk, 2048));
        if (last_im_end == kNpos) {
          const size_t target_ckpt = ((total - 1) / fine_stride) * fine_stride;
          if (cur_cached < target_ckpt && cur_cached + cur_chunk > target_ckpt) {
            return target_ckpt - cur_cached;
          }
          return cur_chunk;
        }

        const size_t safe_end_limit =
            std::min<size_t>(total - 1, last_im_end + 3);
        const size_t end_ckpt =
            safe_end_limit >= align_stride
                ? (safe_end_limit / align_stride) * align_stride
                : 0;
        size_t hist_ckpt = 0;
        for (size_t i = last_im_end; i > min_idx; --i) {
          const size_t idx = i - 1;
          if (!is_im_start(toks[idx])) {
            continue;
          }
          bool preceded_by_im_end = false;
          const size_t lookback = std::min<size_t>(idx, 4);
          for (size_t d = 1; d <= lookback; ++d) {
            if (is_im_end(toks[idx - d])) {
              preceded_by_im_end = true;
              break;
            }
          }
          if (preceded_by_im_end) {
            if (idx >= align_stride) {
              hist_ckpt = (idx / align_stride) * align_stride;
            }
            break;
          }
        }

        const size_t initial_hit = s->num_prefix_cache_tokens();
        const bool started_cold = (initial_hit == 0);
        const size_t min_hist_advance =
            started_cold ? std::max<size_t>(align_stride * 8, 512)
                         : std::max<size_t>(align_stride * 24, 1536);
        const size_t min_end_advance =
            started_cold ? std::max<size_t>(align_stride * 16, 1024)
                         : std::max<size_t>(align_stride * 24, 1536);

        // 1. Prioritize message-history boundary (messages[:-1]) whenever
        //    advancing to hist_ckpt amortizes the extra chunk launch cost.
        if (hist_ckpt >= cur_cached + min_hist_advance &&
            cur_cached + cur_chunk > hist_ckpt) {
          return hist_ckpt - cur_cached;
        }

        // 2. Publish prompt-end boundary (messages[:]) on cold start (when
        //    final message adds >= 1024 tokens) or on confirmed append-only
        //    warm turns (once >= 1536 uncached tokens accumulate).
        if (end_ckpt >= cur_cached + min_end_advance && end_ckpt < total &&
            cur_cached + cur_chunk > end_ckpt) {
          const bool already_split_this_warm_turn =
              !started_cold && cur_cached > initial_hit;
          const bool confirmed_append_only =
              !started_cold && (hist_ckpt <= initial_hit + 192);
          if (started_cold ||
              (!already_split_this_warm_turn && confirmed_append_only)) {
            return end_ckpt - cur_cached;
          }
        }
        return cur_chunk;
      };
      const bool singlepass_gdn_ckpt = [] {
        const char* env = std::getenv("XLLM_GDN_SINGLEPASS_CKPT");
        if (env == nullptr || env[0] == '\0') {
          return true;
        }
        return std::string(env) != "0" && std::string(env) != "false" &&
               std::string(env) != "FALSE";
      }();
      if (!singlepass_gdn_ckpt && batch_mode_.enable_chunked_prefill &&
          has_linear_attention_layers(state.model_args) &&
          state.enable_prefix_cache && rem_toks > 0 && total_toks > 0) {
        const size_t block_size = static_cast<size_t>(
            std::max<int32_t>(1, state.kv_cache_manager->block_size()));
        const size_t cp_align =
            static_cast<size_t>(std::max<int32_t>(1, kv_split)) * block_size;
        natural_chunk = select_linear_ckpt_cut(
            cand_seq,
            cached,
            natural_chunk,
            cp_align,
            options_.max_tokens_per_chunk_for_prefill());
      }
      const size_t effective_budget =
          std::min(budget.remaining_token_budget, pcp_remaining_tokens);
      const size_t planned_toks = std::min(natural_chunk, effective_budget);
      const bool fits_pcp_batch =
          planned_toks >= pcp_min_tokens &&
          (planned_toks == natural_chunk ||
           (pcp_allow_partial_join &&
            planned_toks >= std::max<size_t>(512, pcp_min_tokens)));
      if (!fits_pcp_batch) {
        if (pcp_join_skipped < kMaxPcpJoinScan) {
          ++pcp_join_skipped;
          skipped.emplace_back(request);
          queue->pop_top();
          continue;
        }
        break;
      }
    }
#endif

#if defined(USE_MUSA)
    static const size_t local_threshold =
        static_cast<size_t>(std::clamp<int64_t>(
            util::get_int_env("XLLM_QWEN4_DP_FAST", 0), 0, 4096));
    if (local_threshold > 0 && queue == &state.chunk_queue &&
        !state.prefill_queue.empty() && state.prefill_queue.supports_sort() &&
        !state.running_sequences.empty() && state.enable_prefix_cache &&
        batch_mode_.priority_strategy == "fcfs" && qwen4_dp_b2(state) &&
        state.model_args.max_concurrent_prefills_per_dp() != 1 &&
        num_sequences == 1 && !request->check_beam_search()) {
      Sequence* candidate = request->sequences()[0].get();
      const auto fast = qwen4_dp_local_turn(
          state, pcp_probe_pool, candidate, local_threshold);
      if (fast) {
        const auto r = static_cast<size_t>(candidate->dp_rank());
        // The rank can skip a continuation at most once per 700 ms.
        static thread_local std::vector<absl::Time> next_allowed;
        static thread_local std::vector<std::weak_ptr<Request>> yielding;
        yielding.resize(reserved_full_footprint.size());
        next_allowed.resize(reserved_full_footprint.size(),
                            absl::InfinitePast());
        const auto now = absl::Now();
        const auto blocks =
            static_cast<size_t>(state.kv_cache_manager->num_blocks());
        const auto block =
            static_cast<size_t>(state.kv_cache_manager->block_size());
        const auto needed = (candidate->num_tokens() + block - 1) / block;
        const auto fresh =
            (fast->sequences()[0]->num_tokens() + block - 1) / block;
        if (r < next_allowed.size() && now >= next_allowed[r] &&
            yielding[r].expired() &&
            reserved_full_footprint[r] + needed + fresh <= blocks) {
          // Run the regular admission path, including budget, cache,
          // cancellation and allocation checks. A private queue cannot
          // recurse because only state.chunk_queue can enter this branch.
          state.prefill_queue.sort([&](const auto& a, const auto& b) {
            return a == fast && b != fast;
          });
          CHECK(state.prefill_queue.top() == fast);
          state.prefill_queue.pop_top();
          DequeQueue one;
          one.push(fast);
          reserved_full_footprint[r] += needed;
          const auto before = state.running_sequences.size();
          schedule_prefill_from_queue(
              &one, state, budget, finished, reserved_full_footprint);
          if (!one.empty()) {
            state.prefill_queue.push(one.top());
          }
          if (state.running_sequences.size() == before + 1 &&
              state.running_sequences.back()->dp_rank() ==
                  candidate->dp_rank()) {
            yielding[r] = request;
            next_allowed[r] = now + absl::Milliseconds(700);
            LOG_FIRST_N(INFO, 32)
                << "[QWEN4_DP_FAST] rank=" << r << " queued="
                << fast->sequences()[0]->num_tokens() -
                       fast->sequences()[0]->kv_cache_tokens_num()
                << " deferred="
                << candidate->num_tokens() - candidate->kv_cache_tokens_num();
            skipped.emplace_back(request);
            queue->pop_top();
            continue;
          }
          reserved_full_footprint[r] -= needed;
        }
      }
    }
#endif

#if defined(USE_MUSA)
    const bool track_admission =
        qwen4_dp_b2(state) && state.options.dp_size() == 5 &&
        num_sequences == 1 &&
        request->sequences().front()->kv_cache_tokens_num() == 0;
#endif
    // Full-footprint admission (fresh requests only): check that the system
    // has enough capacity for this request's full KV plus all already-reserved
    // blocks. In-flight chunked requests are always allowed to continue.
    if (batch_mode_.enable_chunked_prefill &&
        request->sequences()[0]->kv_state().kv_cache_tokens_num() == 0) {
      const size_t block_size =
          static_cast<size_t>(state.kv_cache_manager->block_size());
      const size_t total_blocks =
          static_cast<size_t>(state.kv_cache_manager->num_blocks());
      size_t admission_tokens = request->sequences()[0]->num_tokens();
      uint32_t sliding_window_size = 0;
      if (const auto* pool =
              dynamic_cast<const BlockManagerPool*>(state.kv_cache_manager);
          pool != nullptr) {
        sliding_window_size = pool->options().sliding_window_size();
      }
      if (sliding_window_size > 0) {
        // Composite SWA is a bounded ring; C4/C128 leaves independently
        // enforce their full-history growth in allocate_sequence(). Using the
        // entire prompt here incorrectly reserves 64 SWA blocks for an
        // 8192-token request whose SWA tail is only one or two blocks.
        admission_tokens = std::min<size_t>(
            admission_tokens,
            static_cast<size_t>(sliding_window_size) +
                static_cast<size_t>(state.min_speculative_tokens_required) +
                block_size - 1);
      }
      const size_t full_footprint =
          (admission_tokens + block_size - 1) / block_size;
      // Predict and pre-assign the target DP rank so that the subsequent
      // allocation reuses the same rank. This keeps the admission check
      // consistent with the allocation path (same available-blocks metric
      // and round-robin tie-break, see KVCacheManager::select_dp_rank).
      const int32_t dp_rank =
          should_limit_prefill_requests(state)
              ? select_prefill_dp_rank(request->sequences()[0].get(), state)
              : state.kv_cache_manager->select_dp_rank();
      if (dp_rank < 0) {
        if (request->sequences()[0]->dp_rank() >= 0) {
          skipped.emplace_back(request);
          queue->pop_top();
          continue;
        }
        break;
      }
#if defined(USE_MUSA)
      static const bool probe_flag =
          util::get_bool_env("XLLM_QWEN4_DP_PROBE", false);
      DpAssignment assignment;
      const bool probe = probe_flag && qwen4_dp_b2(state) &&
                         num_sequences == 1 && !request->check_beam_search() &&
                         request->sequences()[0]->dp_rank() < 0 &&
                         pcp_probe_pool;
      if (num_sequences == 1 && !request->check_beam_search() &&
          qwen4_dp_b2(state) &&
          qwen4_dp_wait_for_prefix(
              state,
              request->sequences()[0].get(),
              pcp_probe_pool,
              dp_rank,
              absl::ToInt64Milliseconds(absl::Now() - request->created_time()),
              probe ? &assignment : nullptr)) {
        skipped.emplace_back(request);
        queue->pop_top();
        continue;
      }
      if (probe) {
        LOG(INFO) << "[QWEN4_DP_PROBE] id=" << request->request_id()
                  << " rank=" << dp_rank << " free=" << assignment.free_count
                  << " hit=" << assignment.available
                  << " busy=" << assignment.blocked
                  << " busy_rank=" << assignment.blocked_rank
                  << " age_ms=" << assignment.age_ms
                  << " limit_ms=" << assignment.limit_ms;
      }
#endif
      request->sequences()[0]->set_dp_rank(dp_rank);
      if (reserved_full_footprint[dp_rank] + full_footprint > total_blocks) {
        blocks_exhausted = true;
        break;
      }
    }

    size_t allocated_tokens = 0;
    size_t allocated_seqs = 0;
    double allocated_estimate_latency = 0;
    bool can_schedule = true;
    std::vector<Sequence*> prefill_sequences;
    std::vector<size_t> prefill_sequences_budget;
    prefill_sequences.reserve(request->sequences().size());
    prefill_sequences_budget.reserve(request->sequences().size());

    for (auto& prefill_sequence : request->sequences()) {
      if (prefill_sequence->finished()) {
        continue;
      }

      if (should_limit_prefill_requests(state)) {
        const int32_t dp_rank =
            select_prefill_dp_rank(prefill_sequence.get(), state);
        if (dp_rank < 0) {
          if (prefill_sequence->kv_state().has_any_blocks() ||
              prefill_sequence->dp_rank() >= 0) {
            // Assigned DP rank is currently busy; skip this request so idle
            // DP ranks can schedule other waiting requests.
            break;
          }
          can_schedule = false;
          break;
        }
        prefill_sequence->set_dp_rank(dp_rank);
      }

      if (!prefill_sequence->kv_state().has_any_blocks()) {
        allocate_shared_blocks_for(prefill_sequence.get(), state);
      }
      size_t token_cap = budget.remaining_token_budget - allocated_tokens;
#if defined(USE_MUSA)
      if (pcp_multibatch && scheduled_prefills > 0) {
        token_cap = std::min(token_cap, pcp_remaining_tokens);
      }
#endif
      size_t num_tokens =
          compute_prefill_tokens(prefill_sequence.get(), token_cap, state);
      if (!budget.dp_group_token_caps.empty()) {
        const int32_t dp_rank = prefill_sequence->dp_rank();
        CHECK(dp_rank >= 0 &&
              dp_rank < static_cast<int32_t>(budget.dp_group_token_caps.size()))
            << "seq dp_rank=" << dp_rank << " out of range [0,"
            << budget.dp_group_token_caps.size() << ")";
        const size_t group_remaining = budget.dp_group_token_caps[dp_rank] -
                                       budget.dp_group_token_used[dp_rank];
        num_tokens = std::min(num_tokens, group_remaining);
      }
      if (num_tokens == 0) {
        continue;
      }

      if (budget.remaining_token_budget < allocated_tokens + num_tokens ||
          budget.remaining_seq_budget < allocated_seqs + 1) {
        can_schedule = false;
        budget_exhausted = true;
        break;
      }

      // Latency check.
      double seq_estimate_latency = 0;
      if (options_.enable_latency_aware_schedule()) {
        size_t kv_cache_tokens_num = prefill_sequence->kv_cache_tokens_num();
        seq_estimate_latency = state.profile_manager->predict_step_time(
            num_tokens + kv_cache_tokens_num, kv_cache_tokens_num, false);
        if (budget.estimate_latency + allocated_estimate_latency +
                seq_estimate_latency >
            budget.latency_budget) {
          can_schedule = false;
          budget_exhausted = true;
          break;
        }
      }

      size_t actual_tokens = 0;
      // allocate_for_prefill internally handles cleanup on failure:
      // - Fresh requests (no prior blocks): prefix cache blocks are released
      //   and sequence is reset inside kv_cache_manager->allocate().
      // - In-flight chunked requests: existing blocks are preserved.
      // No external deallocate needed here.
      if (!allocate_for_prefill(
              prefill_sequence.get(), num_tokens, &actual_tokens, state)) {
        const char* barrier_diagnostic =
            std::getenv("XLLM_DSV4_DECODE_BATCH_BARRIER");
        if (barrier_diagnostic != nullptr) {
          LOG(INFO) << "[DSV4_DECODE_BATCH_BARRIER] prefill_allocate_failed "
                    << "request=" << request->request_id()
                    << " prompt_tokens=" << prefill_sequence->num_tokens()
                    << " cached_tokens="
                    << prefill_sequence->kv_cache_tokens_num()
                    << " requested_tokens=" << num_tokens << " free_blocks="
                    << state.kv_cache_manager->num_free_blocks().front()
                    << " used_blocks="
                    << state.kv_cache_manager->num_used_blocks().front();
        }
        can_schedule = false;
        blocks_exhausted = true;
        break;
      }

      prefill_sequences_budget.emplace_back(actual_tokens);
      prefill_sequences.emplace_back(prefill_sequence.get());
      allocated_tokens += actual_tokens;
      allocated_seqs += 1;
      allocated_estimate_latency += seq_estimate_latency;
      if (!budget.dp_group_token_used.empty()) {
        budget.dp_group_token_used[prefill_sequence->dp_rank()] +=
            actual_tokens;
      }
    }

    if (!can_schedule) {
      break;
    }
    // Keep requests whose sequences received no tokens in the prefill queue.
    // Otherwise a DP-group quota exhaustion can admit an empty request and
    // incorrectly move it into the decode path.
    if (prefill_sequences.empty()) {
      skipped.emplace_back(request);
      queue->pop_top();
      continue;
    }

    budget.remaining_token_budget -= allocated_tokens;
    budget.remaining_seq_budget -= allocated_seqs;
    budget.estimate_latency += allocated_estimate_latency;
#if defined(USE_MUSA)
    if (track_admission && !prefill_sequences.empty()) {
      qwen4_recent.admit(prefill_sequences.front()->dp_rank());
    }
    if (qwen4_dp_b2(state) && !prefill_sequences.empty()) {
      LOG_FIRST_N(INFO, 20)
          << "[QWEN4_DP_ADMIT] rank=" << prefill_sequences.front()->dp_rank()
          << " chunk_tokens=" << allocated_tokens
          << " cached=" << prefill_sequences.front()->kv_cache_tokens_num();
    }
#endif
    queue->pop_top();
    state.running_requests.emplace_back(request);
    request->record_num_prefix_cache_tokens();
    state.running_sequences.insert(state.running_sequences.end(),
                                   prefill_sequences.begin(),
                                   prefill_sequences.end());
    state.running_sequences_budgets.insert(
        state.running_sequences_budgets.end(),
        prefill_sequences_budget.begin(),
        prefill_sequences_budget.end());
    cache_in_batch_prefix(prefill_sequences, prefill_sequences_budget, state);

    // Update reserved footprint for the admission gate.
    if (batch_mode_.enable_chunked_prefill) {
      const size_t block_size =
          static_cast<size_t>(state.kv_cache_manager->block_size());
      for (auto* seq : prefill_sequences) {
        const int32_t dp_rank = seq->dp_rank();
        CHECK(dp_rank >= 0 &&
              dp_rank < static_cast<int32_t>(reserved_full_footprint.size()))
            << "seq dp_rank=" << dp_rank << " out of range [0,"
            << reserved_full_footprint.size() << ")";
        reserved_full_footprint[dp_rank] +=
            (seq->num_tokens() + block_size - 1) / block_size;
      }
    }
  }

  // Handle unschedulable head request.
  handle_unschedulable_head(
      queue, state, finished, budget_exhausted, blocks_exhausted);
  restore_skipped_requests(queue, skipped);
}

size_t SchedulerPolicy::compute_prefill_tokens(Sequence* seq,
                                               size_t remaining_budget,
                                               const SchedulerState& state) {
  if (!batch_mode_.enable_chunked_prefill) {
    // Full prefill: compute all remaining tokens.
    return seq->num_need_compute_tokens();
  }

  // Chunked prefill: compute min(remaining, max_chunk, budget).
  const size_t max_tokens_per_chunk =
      options_.max_tokens_per_chunk_for_prefill();
  const size_t kv_cache_tokens_num = seq->kv_cache_tokens_num();
  const size_t remaining_in_seq = seq->num_tokens() > kv_cache_tokens_num
                                      ? seq->num_tokens() - kv_cache_tokens_num
                                      : 0;
  size_t assume_max = std::min(max_tokens_per_chunk, remaining_budget);
  size_t num_tokens = std::min(assume_max, remaining_in_seq);

  // CP-aware chunk alignment.
  const int32_t kv_split_for_align =
      ::xllm::ParallelConfig::get_instance().kv_split_size_effective();
  num_tokens = maybe_align_cp_chunk_tokens(num_tokens,
                                           kv_split_for_align,
                                           state.kv_cache_manager->block_size(),
                                           remaining_in_seq);

  const bool singlepass_gdn_ckpt = [] {
    const char* env = std::getenv("XLLM_GDN_SINGLEPASS_CKPT");
    if (env == nullptr || env[0] == '\0') {
      return true;
    }
    return std::string(env) != "0" && std::string(env) != "false" &&
           std::string(env) != "FALSE";
  }();
  // Land on 64-aligned ChatML message boundaries (<|im_end|>) only when
  // single-pass GDN checkpointing is disabled; otherwise single-pass forward
  // exports intermediate and end-of-step GDN checkpoints without chunk cuts.
  if (!singlepass_gdn_ckpt && has_linear_attention_layers(state.model_args) &&
      state.enable_prefix_cache && remaining_in_seq > 0) {
    const size_t block_size = static_cast<size_t>(
        std::max<int32_t>(1, state.kv_cache_manager->block_size()));
    const size_t cp_align =
        static_cast<size_t>(std::max<int32_t>(1, kv_split_for_align)) *
        block_size;
    const size_t total = seq->num_tokens();
    if (total > cp_align && kv_cache_tokens_num < total) {
      const Slice<int32_t> toks = seq->tokens();
      const size_t scan_limit = std::min<size_t>(total, 8192);
      const size_t min_idx = total - scan_limit;
      constexpr size_t kNpos = std::numeric_limits<size_t>::max();
      auto is_im_start = [](int32_t t) { return t == 248045 || t == 151644; };
      auto is_im_end = [](int32_t t) { return t == 248046 || t == 151645; };

      size_t last_im_end = kNpos;
      for (size_t i = total; i > min_idx; --i) {
        if (is_im_end(toks[i - 1])) {
          last_im_end = i - 1;
          break;
        }
      }
      const size_t fine_stride =
          std::max<size_t>(cp_align, std::min<size_t>(max_tokens_per_chunk, 2048));
      if (last_im_end == kNpos) {
        const size_t target_ckpt = ((total - 1) / fine_stride) * fine_stride;
        if (kv_cache_tokens_num < target_ckpt &&
            kv_cache_tokens_num + num_tokens > target_ckpt) {
          num_tokens = target_ckpt - kv_cache_tokens_num;
        }
      } else {
        const size_t safe_end_limit =
            std::min<size_t>(total - 1, last_im_end + 3);
        const size_t end_ckpt =
            safe_end_limit >= cp_align
                ? (safe_end_limit / cp_align) * cp_align
                : 0;
        size_t hist_ckpt = 0;
        for (size_t i = last_im_end; i > min_idx; --i) {
          const size_t idx = i - 1;
          if (!is_im_start(toks[idx])) {
            continue;
          }
          bool preceded_by_im_end = false;
          const size_t lookback = std::min<size_t>(idx, 4);
          for (size_t d = 1; d <= lookback; ++d) {
            if (is_im_end(toks[idx - d])) {
              preceded_by_im_end = true;
              break;
            }
          }
          if (preceded_by_im_end) {
            if (idx >= cp_align) {
              hist_ckpt = (idx / cp_align) * cp_align;
            }
            break;
          }
        }

        const size_t initial_hit = seq->num_prefix_cache_tokens();
        const bool started_cold = (initial_hit == 0);
        const size_t min_hist_advance =
            started_cold ? std::max<size_t>(cp_align * 8, 512)
                         : std::max<size_t>(cp_align * 24, 1536);
        const size_t min_end_advance =
            started_cold ? std::max<size_t>(cp_align * 16, 1024)
                         : std::max<size_t>(cp_align * 24, 1536);

        bool earlier_history = false;
#if defined(USE_MUSA)
        static const size_t history_min =
            static_cast<size_t>(std::clamp<int64_t>(
                util::get_int_env("XLLM_QWEN4_DP_HIST_MIN", 1536), 512, 1536));
        if (!started_cold && history_min < min_hist_advance && cp_align == 64 &&
            hist_ckpt > kv_cache_tokens_num && qwen4_dp_b2(state)) {
          const size_t advance = hist_ckpt - kv_cache_tokens_num;
          earlier_history = advance < min_hist_advance &&
                            qwen4_dp_history_cut(remaining_in_seq,
                                                 max_tokens_per_chunk,
                                                 num_tokens,
                                                 advance,
                                                 history_min);
          if (earlier_history) {
            LOG_FIRST_N(INFO, 32)
                << "[QWEN4_DP_HIST] remaining=" << remaining_in_seq
                << " advance=" << advance;
          }
        }
#endif
        if (earlier_history ||
            (hist_ckpt >= kv_cache_tokens_num + min_hist_advance &&
             kv_cache_tokens_num + num_tokens > hist_ckpt)) {
          num_tokens = hist_ckpt - kv_cache_tokens_num;
        } else if (end_ckpt >= kv_cache_tokens_num + min_end_advance &&
                   end_ckpt < total &&
                   kv_cache_tokens_num + num_tokens > end_ckpt) {
          const bool already_split_this_warm_turn =
              !started_cold && kv_cache_tokens_num > initial_hit;
          const bool confirmed_append_only =
              !started_cold && (hist_ckpt <= initial_hit + 192);
          if (started_cold ||
              (!already_split_this_warm_turn && confirmed_append_only)) {
            num_tokens = end_ckpt - kv_cache_tokens_num;
          }
        }
#if defined(USE_MUSA)
        static const size_t tail_cap = static_cast<size_t>(std::clamp<int64_t>(
            util::get_int_env("XLLM_QWEN4_DP_TAIL_MAX", 2048), 2048, 2304));
        if (tail_cap > 2048 && cp_align == 64 && qwen4_dp_b2(state) &&
            seq->dp_rank() >= 0 && seq->is_chunked_prefill_stage() &&
            qwen4_dp_can_finish_tail(remaining_in_seq,
                                     num_tokens,
                                     tail_cap,
                                     remaining_budget,
                                     initial_hit,
                                     kv_cache_tokens_num,
                                     hist_ckpt)) {
          for (const auto* previous : state.running_sequences) {
            if (previous && previous->is_prefill_stage() &&
                previous->dp_rank() == seq->dp_rank()) {
              LOG_FIRST_N(INFO, 32)
                  << "[QWEN4_DP_TAIL] remaining=" << remaining_in_seq
                  << " cached=" << kv_cache_tokens_num
                  << " history=" << hist_ckpt;
              num_tokens = remaining_in_seq;
              break;
            }
          }
        }
#endif
      }
    }
  }

  return num_tokens;
}

bool SchedulerPolicy::allocate_for_prefill(Sequence* seq,
                                           size_t token_budget,
                                           size_t* actual_tokens,
                                           SchedulerState& state,
                                           bool skip_shared) {
  if (!batch_mode_.enable_chunked_prefill) {
    // Full prefill: match prefix cache first.
    if (!skip_shared) {
      allocate_shared_blocks_for(seq, state);
    }
    // Full prefill: allocate for full prompt.
    *actual_tokens = seq->num_need_compute_tokens();
    const size_t target = seq->kv_cache_tokens_num() + *actual_tokens;
    return state.kv_cache_manager->allocate(seq, target);
  }

  // Chunked prefill: allocate shared blocks first (skip during redistribution
  // to avoid matching a sequence's own in-batch-published blocks).
  if (!skip_shared) {
    allocate_shared_blocks_for(seq, state);
  }

  const size_t kv_cache_tokens_num = seq->kv_cache_tokens_num();
  const size_t max_handle_num_tokens =
      std::min(kv_cache_tokens_num + token_budget, seq->num_tokens());

  CHECK_GT(max_handle_num_tokens, kv_cache_tokens_num);
  *actual_tokens = max_handle_num_tokens - kv_cache_tokens_num;
  return state.kv_cache_manager->allocate(seq, max_handle_num_tokens);
}

void SchedulerPolicy::allocate_shared_blocks_for(Sequence* seq,
                                                 SchedulerState& state) {
  if (!seq->kv_state().has_any_blocks()) {
    state.kv_cache_manager->allocate_shared(seq);
    return;
  }
  // Refresh the shared match before sizing the next chunk when required by
  // the cache manager.
  if (state.kv_cache_manager->needs_shared_reprobe(seq)) {
    state.kv_cache_manager->allocate_shared(seq);
    return;
  }
  if (seq->is_chunked_prefill_stage()) {
    if (has_linear_attention_layers(state.model_args) &&
        state.enable_prefix_cache) {
      // Linear-state prefix cache can only resume at saved state checkpoints.
      // Re-match at every chunk boundary.
      state.kv_cache_manager->allocate_shared(seq);
      return;
    }
    const size_t max_tokens_per_chunk =
        std::max(options_.max_tokens_per_chunk_for_prefill(), 64);
    size_t total_chunked_size =
        (seq->num_tokens() + max_tokens_per_chunk - 1) / max_tokens_per_chunk;
    if (total_chunked_size <
        ::xllm::SchedulerConfig::get_instance().chunked_match_frequency()) {
      state.kv_cache_manager->allocate_shared(seq);
      return;
    }
    size_t prefix_cache_interval =
        (total_chunked_size +
         ::xllm::SchedulerConfig::get_instance().chunked_match_frequency() -
         1) /
        ::xllm::SchedulerConfig::get_instance().chunked_match_frequency();
    size_t cur_chunked_index =
        seq->kv_state().kv_cache_tokens_num() / max_tokens_per_chunk;
    if (cur_chunked_index % prefix_cache_interval == 0) {
      state.kv_cache_manager->allocate_shared(seq);
    }
  }
}

void SchedulerPolicy::schedule_decode_restore(SchedulerState& state,
                                              ScheduleBudget& budget) {
  if (state.decode_restore_waiting.empty() ||
      state.kv_cache_manager->has_pending_async_block_release() ||
      budget_exhausted(budget)) {
    return;
  }

  DecodeRestoreEntry& entry = state.decode_restore_waiting.front();
  const std::shared_ptr<Request>& request = entry.request;
  CHECK(request != nullptr);
  CHECK_EQ(request->sequences().size(), 1u);
  Sequence* sequence = request->sequences().front().get();
  CHECK(sequence != nullptr);

  const size_t num_tokens =
      compute_prefill_tokens(sequence, budget.remaining_token_budget, state);
  if (num_tokens == 0 || num_tokens > budget.remaining_token_budget ||
      budget.remaining_seq_budget == 0) {
    return;
  }

  size_t actual_tokens = 0;
  if (!allocate_for_prefill(sequence, num_tokens, &actual_tokens, state)) {
    return;
  }

  CHECK_LE(actual_tokens, budget.remaining_token_budget);
  state.running_requests.emplace_back(request);
  state.running_sequences.emplace_back(sequence);
  state.running_sequences_budgets.emplace_back(actual_tokens);
  budget.remaining_token_budget -= actual_tokens;
  --budget.remaining_seq_budget;
  cache_in_batch_prefix({sequence}, {actual_tokens}, state);
  state.decode_restore_waiting.pop_front();
}

// =============================================================================
// Decode scheduling
// =============================================================================

void SchedulerPolicy::schedule_decode_from_queue(RequestPriorityQueue* queue,
                                                 SchedulerState& state,
                                                 ScheduleBudget& budget) {
  if (queue == nullptr || queue->empty()) {
    return;
  }

  // DeepSeek-V4 Graph+DSpark needs the first target verify graph to be
  // captured with the intended physical cohort. Starting decode as soon as
  // the first long prefill finishes creates a sequence-count ladder (2, 3,
  // ... 16), repeatedly captures Graphs, and may leave later rows in a
  // different persistent state epoch. This is an opt-in admission barrier:
  // normal scheduling and B1 remain unchanged, while a controlled B16 run can
  // let the prefill queue fill the requested cohort before decode starts.
  const char* barrier_env = std::getenv("XLLM_DSV4_DECODE_BATCH_BARRIER");
  char* barrier_limit_end = nullptr;
  const long barrier_limit =
      barrier_env == nullptr ? 0
                             : std::strtol(barrier_env, &barrier_limit_end, 10);
  const bool valid_barrier =
      barrier_env != nullptr && barrier_limit > 1 &&
      barrier_limit <= std::numeric_limits<int32_t>::max() &&
      (barrier_limit_end == nullptr || *barrier_limit_end == '\0');
  if (valid_barrier && state.running_sequences.empty() &&
      queue->size() < static_cast<size_t>(barrier_limit) &&
      !state.prefill_queue.empty()) {
    bool allow_decode_fallback = false;
    if (auto* pool = dynamic_cast<BlockManagerPool*>(state.kv_cache_manager);
        pool != nullptr) {
      size_t reclaimed_total = 0;
      auto reclaim_request = [&](const std::shared_ptr<Request>& request) {
        if (request == nullptr || request->sequences().empty()) {
          return;
        }
        reclaimed_total += pool->reclaim_completed_prefill_swa(
            request->sequences().front().get());
      };
      if (queue->supports_sort()) {
        for (auto it = queue->begin(); it != queue->end(); ++it) {
          reclaim_request(*it);
        }
      } else {
        reclaim_request(queue->top());
      }
      if (reclaimed_total > 0) {
        LOG_FIRST_N(INFO, 1)
            << "[DSV4_DECODE_BATCH_BARRIER] reclaimed_swa_blocks="
            << reclaimed_total;
      }
      auto queued = queue->top();
      if (queued != nullptr && !queued->sequences().empty()) {
        if (!state.prefill_queue.empty() &&
            !state.prefill_queue.top()->sequences().empty()) {
          const size_t block_size =
              static_cast<size_t>(state.kv_cache_manager->block_size());
          Sequence* prefill_sequence =
              state.prefill_queue.top()->sequences().front().get();
          const size_t prompt_end = prefill_sequence->num_tokens();
          const size_t computed_tokens =
              prefill_sequence->kv_state().kv_cache_tokens_num();
          const size_t remaining_tokens =
              prompt_end > computed_tokens ? prompt_end - computed_tokens : 0;
          const size_t chunk_limit = std::max<size_t>(
              options_.max_tokens_per_chunk_for_prefill(), block_size);
          const size_t next_chunk_tokens =
              std::min(remaining_tokens, chunk_limit);
          const size_t required =
              (next_chunk_tokens + block_size - 1) / block_size;
          const char* evict_swa_env =
              std::getenv("XLLM_DSV4_BARRIER_EVICT_SWA_CACHE");
          if (evict_swa_env != nullptr && std::string(evict_swa_env) == "1" &&
              pool->swa_free_blocks() < required) {
            pool->reset_swa_prefix_cache();
            if (queue->supports_sort()) {
              for (auto it = queue->begin(); it != queue->end(); ++it) {
                pool->reclaim_completed_prefill_swa(
                    (*it)->sequences().front().get());
              }
            } else {
              pool->reclaim_completed_prefill_swa(
                  queue->top()->sequences().front().get());
            }
          }
          allow_decode_fallback = pool->swa_free_blocks() < required;
          if (allow_decode_fallback) {
            LOG_FIRST_N(INFO, 1)
                << "[DSV4_DECODE_BATCH_BARRIER] SWA remains full; "
                   "allowing decode progress before cohort barrier, free="
                << pool->swa_free_blocks() << " required=" << required;
          }
        }
      }
    }
    if (!allow_decode_fallback) {
      // The first long prefill can consume the entire token budget. Returning
      // with a zero budget would produce an empty scheduler batch and prevent
      // the next waiting prefill from ever reaching decode_queue. Re-open this
      // scheduling turn so the cohort can continue to fill.
      budget.remaining_token_budget = options_.max_tokens_per_batch();
      budget.latency_budget = std::numeric_limits<int32_t>::max();
      budget.estimate_latency = 0.0;
      LOG_FIRST_N(INFO, 1) << "[DSV4_DECODE_BATCH_BARRIER] waiting for "
                           << barrier_limit
                           << " decode requests; currently queued="
                           << queue->size()
                           << " prefill_queue=" << state.prefill_queue.size()
                           << " chunk_queue=" << state.chunk_queue.size()
                           << " token_budget=" << budget.remaining_token_budget
                           << " seq_budget=" << budget.remaining_seq_budget
                           << " latency=" << budget.latency_budget;
      return;
    }
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_DECODE_BATCH_BARRIER] bypassing barrier for decode progress";
  }

  while (!queue->empty() &&
         budget.remaining_token_budget >
             static_cast<size_t>(state.min_speculative_tokens_required) &&
         budget.latency_budget > budget.estimate_latency &&
         budget.remaining_seq_budget > 0) {
    std::shared_ptr<Request> request = queue->top();

    const size_t num_sequences = request->sequences().size();
    std::vector<Sequence*> candidate_sequences;
    std::vector<size_t> candidate_token_budgets;
    candidate_sequences.reserve(num_sequences);
    candidate_token_budgets.reserve(num_sequences);

    bool has_enough_budget = true;
    bool has_enough_blocks = true;
    size_t allocated_tokens = 0;
    size_t allocated_seqs = 0;
    double allocated_estimate_latency = 0;

    if (request->check_beam_search()) {
      // Beam search path.
      std::vector<Sequence*> active_sequences;
      active_sequences.reserve(num_sequences);
      for (auto& seq : request->sequences()) {
        if (!seq->finished()) {
          active_sequences.emplace_back(seq.get());
        }
      }
      if (active_sequences.empty()) {
        queue->pop_top();
        continue;
      }

      const size_t decode_step_tokens =
          state.min_speculative_tokens_required + 1;
      if (decode_step_tokens * active_sequences.size() >
              budget.remaining_token_budget ||
          active_sequences.size() > budget.remaining_seq_budget) {
        has_enough_budget = false;
      }

      if (has_enough_budget && options_.enable_latency_aware_schedule() &&
          !(options_.instance_role().has_value() &&
            options_.instance_role().value() == InstanceRole::PREFILL)) {
        for (auto* sequence : active_sequences) {
          const double seq_latency =
              state.profile_manager->predict_step_time(sequence, false);
          if (budget.estimate_latency + allocated_estimate_latency +
                  seq_latency >
              budget.latency_budget) {
            has_enough_budget = false;
            break;
          }
          allocated_estimate_latency += seq_latency;
        }
      }
      allocated_estimate_latency = 0.0;

      if (has_enough_budget) {
        const size_t block_size = state.kv_cache_manager->block_size();
        size_t needed_blocks = 0;
        for (auto* sequence : active_sequences) {
          const size_t updated_num_tokens =
              sequence->num_tokens() + state.min_speculative_tokens_required;
          needed_blocks += estimate_decode_extra_blocks(
              sequence, updated_num_tokens, block_size);
        }
        const int32_t dp_rank = active_sequences.front()->dp_rank();
        const size_t free_blocks =
            get_sequence_free_blocks_for_rank(state.kv_cache_manager, dp_rank);
        if (needed_blocks > free_blocks) {
          has_enough_blocks = false;
        }
      }

      if (has_enough_budget && has_enough_blocks) {
        bool allocate_failed = false;
        for (auto* sequence : active_sequences) {
          const size_t updated_num_tokens =
              sequence->num_tokens() + state.min_speculative_tokens_required;
          if (!state.kv_cache_manager->allocate(sequence, updated_num_tokens)) {
            allocate_failed = true;
            break;
          }
          if (sequence->if_cache_block_for_prefill()) {
            state.kv_cache_manager->cache(sequence);
          }
          candidate_sequences.emplace_back(sequence);
          candidate_token_budgets.emplace_back(decode_step_tokens);
          allocated_tokens += decode_step_tokens;
          allocated_seqs += 1;
        }

        if (allocate_failed) {
          if (state.decode_inflight(request)) {
            return;
          }
          LOG(ERROR) << "Beam strict scheduling allocation failed. "
                     << "request_id=" << request->request_id()
                     << ", beam=" << request->check_beam_search();
          state.kv_cache_manager->deallocate(request.get());
          queue->pop_top();
          request->set_preempted();
          state.prefill_queue.push(request);
          continue;
        }

        if (options_.enable_latency_aware_schedule() &&
            !(options_.instance_role().has_value() &&
              options_.instance_role().value() == InstanceRole::PREFILL)) {
          for (auto* sequence : candidate_sequences) {
            allocated_estimate_latency +=
                state.profile_manager->predict_step_time(sequence, false);
          }
        }
      }
    } else {
      // Non-beam-search decode path.
      for (auto& sequence : request->sequences()) {
        if (sequence->finished()) {
          continue;
        }
        const bool is_prefill = sequence->is_prefill_stage();
        const size_t remaining_tokens =
            budget.remaining_token_budget - allocated_tokens;
        size_t num_tokens = state.min_speculative_tokens_required + 1;
        if (is_prefill) {
          allocate_shared_blocks_for(sequence.get(), state);
          num_tokens = std::min(
              compute_prefill_tokens(sequence.get(), remaining_tokens, state),
              sequence->num_need_compute_tokens());
        }
        if (num_tokens == 0 || num_tokens > remaining_tokens ||
            allocated_seqs >= budget.remaining_seq_budget) {
          has_enough_budget = false;
          break;
        }
        double seq_estimate_latency = 0;
        if (options_.enable_latency_aware_schedule() &&
            !(options_.instance_role().has_value() &&
              options_.instance_role().value() == InstanceRole::PREFILL)) {
          seq_estimate_latency =
              is_prefill ? state.profile_manager->predict_step_time(
                               sequence->kv_cache_tokens_num() + num_tokens,
                               sequence->kv_cache_tokens_num(),
                               false)
                         : state.profile_manager->predict_step_time(
                               sequence.get(), false);
          if (budget.estimate_latency + allocated_estimate_latency +
                  seq_estimate_latency >
              budget.latency_budget) {
            has_enough_budget = false;
            break;
          }
        }
        const bool allocated =
            is_prefill ? allocate_for_prefill(sequence.get(),
                                              num_tokens,
                                              &num_tokens,
                                              state,
                                              /*skip_shared=*/true)
                       : state.kv_cache_manager->allocate(
                             sequence.get(),
                             sequence->num_tokens() +
                                 state.min_speculative_tokens_required);
        if (!allocated) {
          has_enough_blocks = false;
          break;
        }
        if (sequence->if_cache_block_for_prefill()) {
          state.kv_cache_manager->cache(sequence.get());
        }
        allocated_tokens += num_tokens;
        allocated_seqs += 1;
        allocated_estimate_latency += seq_estimate_latency;
        candidate_sequences.emplace_back(sequence.get());
        candidate_token_budgets.emplace_back(num_tokens);
      }
    }

    if (has_enough_budget && has_enough_blocks) {
      queue->pop_top();
      state.running_requests.emplace_back(request);
      state.running_sequences.insert(state.running_sequences.end(),
                                     candidate_sequences.begin(),
                                     candidate_sequences.end());
      state.running_sequences_budgets.insert(
          state.running_sequences_budgets.end(),
          candidate_token_budgets.begin(),
          candidate_token_budgets.end());
      budget.remaining_token_budget -= allocated_tokens;
      budget.remaining_seq_budget -= allocated_seqs;
      budget.estimate_latency += allocated_estimate_latency;
      continue;
    }

    // Budget exhausted: partial schedule or fail.
    if (!has_enough_budget) {
      handle_abnormal_decode_request(queue,
                                     state,
                                     budget,
                                     request,
                                     candidate_sequences,
                                     candidate_token_budgets,
                                     allocated_tokens,
                                     allocated_seqs,
                                     allocated_estimate_latency,
                                     /*budget_exhausted=*/true);
      break;
    }

    // Do not preempt a still-running PULL destination. An empty next
    // batch returns control to the overlap loop to drain the previous one.
    if (state.inflight_decode != nullptr) {
      return;
    }

    // Blocks exhausted: wait for an in-flight async release before selecting
    // another victim. The released blocks remain unavailable until the
    // transfer completes.
    if (state.kv_cache_manager->has_pending_async_block_release()) {
      return;
    }

    // First try preempting from chunk_queue (has KV blocks to free), then
    // from the decode queue's lowest priority.
    if (!has_enough_blocks && !state.chunk_queue.empty()) {
      std::shared_ptr<Request> request_to_preempt = state.chunk_queue.back();
      ++budget.num_preempted_requests;
      state.kv_cache_manager->deallocate(request_to_preempt.get());
      state.chunk_queue.pop_back();
      request_to_preempt->set_preempted();
      state.prefill_queue.push(request_to_preempt);
      if (state.kv_cache_manager->has_pending_async_block_release()) {
        return;
      }
      continue;
    }
    if (!has_enough_blocks && queue->size() > 1) {
      std::shared_ptr<Request> request_to_preempt = queue->back();
      if (request_to_preempt.get() != request.get()) {
        ++budget.num_preempted_requests;
        enqueue_decode_restore(request_to_preempt, state);
        queue->pop_back();
        if (state.kv_cache_manager->has_pending_async_block_release()) {
          return;
        }
        continue;
      }
    }

    // Cannot preempt or single request left.
    handle_abnormal_decode_request(queue,
                                   state,
                                   budget,
                                   request,
                                   candidate_sequences,
                                   candidate_token_budgets,
                                   allocated_tokens,
                                   allocated_seqs,
                                   allocated_estimate_latency,
                                   /*budget_exhausted=*/false);
    break;
  }
}

bool SchedulerPolicy::should_wait_for_decode_restore(
    const std::shared_ptr<Request>& request,
    const SchedulerState& state) const {
  if (!state.options.enable_disagg_pd() || state.options.enable_pd_ooc() ||
      !state.options.instance_role().has_value() ||
      state.options.instance_role().value() != InstanceRole::DECODE ||
      !state.enable_prefix_cache || state.options.enable_schedule_overlap() ||
      !state.kv_cache_manager->supports_host_cache_restore() ||
      ::xllm::KVCacheStoreConfig::get_instance().host_blocks_factor() <= 1.0 ||
      request == nullptr || request->sequences().size() != 1 ||
      request->check_beam_search()) {
    return false;
  }

  return state.options.num_speculative_tokens() == 0 ||
         ::xllm::SpeculativeConfig::get_instance().speculative_algorithm() ==
             "MTP";
}

void SchedulerPolicy::enqueue_decode_restore(
    const std::shared_ptr<Request>& request,
    SchedulerState& state) {
  const bool should_wait = should_wait_for_decode_restore(request, state);
  if (should_wait) {
    clear_mtp_bootstrap(request.get(), state);
  }
  state.kv_cache_manager->deallocate(request.get());
  request->set_preempted();
  if (should_wait) {
    state.decode_restore_waiting.emplace_back(
        DecodeRestoreEntry{request, absl::Now()});
    return;
  }
  state.prefill_queue.push(request);
}

// =============================================================================
// Preemption and error handling
// =============================================================================

void SchedulerPolicy::handle_abnormal_decode_request(
    RequestPriorityQueue* queue,
    SchedulerState& state,
    ScheduleBudget& budget,
    std::shared_ptr<Request>& request,
    const std::vector<Sequence*>& candidate_sequences,
    const std::vector<size_t>& candidate_token_budgets,
    size_t allocated_tokens,
    size_t allocated_seqs,
    double allocated_estimate_latency,
    bool budget_exhausted) {
  if (!candidate_sequences.empty() && !request->check_beam_search()) {
    // Partial schedule: commit the sequences we already allocated.
    queue->pop_top();
    state.running_requests.emplace_back(request);
    state.running_sequences.insert(state.running_sequences.end(),
                                   candidate_sequences.begin(),
                                   candidate_sequences.end());
    state.running_sequences_budgets.insert(
        state.running_sequences_budgets.end(),
        candidate_token_budgets.begin(),
        candidate_token_budgets.end());
    budget.remaining_token_budget -= allocated_tokens;
    budget.remaining_seq_budget -= allocated_seqs;
    budget.estimate_latency += allocated_estimate_latency;
  } else if (candidate_sequences.empty() && state.running_sequences.empty()) {
    // Leave the head queued until its outstanding result is collected.
    if (state.decode_inflight(request)) {
      return;
    }
    // Nothing scheduled at all -- request is unschedulable.
    queue->pop_top();
    clear_mtp_bootstrap(request.get(), state);
    state.kv_cache_manager->deallocate(request.get());
    if (budget_exhausted) {
      state.response_processor->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           "No enough budget to schedule a single sequence."});
    } else {
      state.response_processor->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           "No enough memory to schedule a single sequence."});
    }
  }
}

void SchedulerPolicy::handle_unschedulable_head(
    RequestPriorityQueue* queue,
    SchedulerState& state,
    std::vector<std::shared_ptr<Request>>& finished,
    bool budget_exhausted,
    bool blocks_exhausted) {
  if (blocks_exhausted &&
      state.kv_cache_manager->has_pending_async_block_release()) {
    return;
  }
  const bool any_dp_busy = std::any_of(state.busy_dp_ranks.begin(),
                                       state.busy_dp_ranks.end(),
                                       [](bool b) { return b; });
  if (any_dp_busy) {
    return;
  }
  if (state.running_sequences.empty() && !queue->empty() &&
      state.decode_queue.empty()) {
    std::shared_ptr<Request> request(queue->top());
    queue->pop_top();
    if (state.release_failed_request) {
      state.release_failed_request(request);
    }
    clear_mtp_bootstrap(request.get(), state);
    state.kv_cache_manager->deallocate(request.get());
    if (blocks_exhausted) {
      LOG(ERROR) << "Request prompt is too long, no enough memory to schedule "
                    "a single sequence.";
      state.response_processor->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           "No enough memory to schedule single sequence"});
    } else if (budget_exhausted) {
      LOG(ERROR) << "Request prompt is too long, no enough budget to schedule "
                    "a single sequence. Please set a larger budget.";
      state.response_processor->process_failed_request(
          request,
          {StatusCode::RESOURCE_EXHAUSTED,
           "No enough budget to schedule single sequence."});
    } else {
      LOG(FATAL) << "Unexpected error: blocks and budget are enough but can "
                    "not schedule.";
    }
  }
}

// =============================================================================
// Metrics reporting
// =============================================================================

void SchedulerPolicy::report_metrics(const SchedulerState& state,
                                     double elapsed_seconds,
                                     size_t num_preempted_requests) {
  GAUGE_SET(num_running_requests, state.running_requests.size());
  GAUGE_SET(num_waiting_requests,
            state.prefill_queue.size() + state.decode_restore_waiting.size());
  GAUGE_SET(num_preempted_requests, num_preempted_requests);
  GAUGE_SET(num_running_sequences, state.running_sequences.size());
  GAUGE_SET(kv_cache_utilization_perc,
            state.kv_cache_manager->kv_cache_utilization());
  GAUGE_SET(num_blocks_in_prefix_cache,
            util::min(state.kv_cache_manager->num_blocks_in_prefix_cache()));
  GAUGE_SET(num_free_blocks,
            util::max(state.kv_cache_manager->num_free_blocks()));
  GAUGE_SET(num_used_blocks,
            util::min(state.kv_cache_manager->num_used_blocks()));
}

// =============================================================================
// Helpers
// =============================================================================

void SchedulerPolicy::handle_running_requests(std::shared_ptr<Request> request,
                                              SchedulerState& state) {
  if (request->finished() || request->cancelled()) {
    LOG(FATAL) << "Unknown error, finished/cancelled request should have been "
                  "handled before. request_id is "
               << request->request_id();
  }

  if (request->expand_sequences()) {
    state.kv_cache_manager->cache(request->sequences()[0].get());
  }

  for (auto& sequence : request->sequences()) {
    if (sequence->finished() && !state.decode_inflight(request)) {
      state.kv_cache_manager->deallocate(sequence.get());
    }
  }
}

void SchedulerPolicy::cache_in_batch_prefix(
    const std::vector<Sequence*>& sequences,
    const std::vector<size_t>& token_budgets,
    SchedulerState& state) {
  if (!state.enable_prefix_cache || sequences.empty()) {
    return;
  }
  bool enable_in_batch =
      ::xllm::KVCacheConfig::get_instance().enable_in_batch_prefix_cache();
  if (!enable_in_batch || has_linear_attention_layers(state.model_args)) {
    return;
  }
  CHECK_EQ(sequences.size(), token_budgets.size());
  for (size_t i = 0; i < sequences.size(); ++i) {
    Sequence* sequence = sequences[i];
    if (sequence == nullptr || !sequence->is_prefill_stage()) {
      continue;
    }
    const size_t max_handle_num_tokens =
        sequence->kv_state().kv_cache_tokens_num() + token_budgets[i];
    state.kv_cache_manager->cache(sequence, max_handle_num_tokens);
  }
}

void SchedulerPolicy::clear_mtp_bootstrap(Request* request,
                                          const SchedulerState& state) {
  if (!state.options.enable_disagg_pd() ||
      state.options.num_speculative_tokens() <= 0 || request == nullptr ||
      request->sequences().empty()) {
    return;
  }
  Sequence* sequence = request->sequences()[0].get();
  if (sequence == nullptr) {
    return;
  }
  sequence->clear_mtp_bootstrap_embedding();
}

// =============================================================================
// Factory
// =============================================================================

std::unique_ptr<SchedulerPolicy> create_scheduler_policy(
    const BatchMode& mode,
    const ContinuousScheduler::Options& options) {
  if (mode.enable_mix_batch && mode.priority_strategy == "multi_slo_and_prio") {
    return std::make_unique<UnifiedPolicy>(mode, options);
  } else if (mode.enable_mix_batch) {
    return std::make_unique<DecodeFirstPolicy>(mode, options);
  } else {
    return std::make_unique<PrefillFirstPolicy>(mode, options);
  }
}

}  // namespace xllm
