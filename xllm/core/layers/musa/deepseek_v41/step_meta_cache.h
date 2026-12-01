/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#pragma once

#include <glog/logging.h>

#include <cstdint>
#include <vector>

#include "core/framework/model/model_input_params.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// Off switch for the per-step DP control-plane AllGather caches in the native
// V4.1 decode path. XLLM_DSV41_STEP_META_CACHE=0 restores a fresh AllGather +
// blocking device-to-host copy before every MUSA graph replay.
inline bool dsv41_step_meta_cache_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_DSV41_STEP_META_CACHE", true);
  return enabled;
}

// The engine (LLMEngine::prepare_inputs) stamps a host-side global view of the
// DP step into every rank's ModelInputParams.parallel: per-rank anchor token
// counts, per-rank kv max lens, per-rank composition "generation" counters
// that increment whenever that rank's request set changes, and per-rank
// is-decode flags. All ranks receive identical vectors without any extra
// synchronization, so a cache keyed on them makes the same hit/miss decision
// on every rank and a skipped collective is skipped everywhere (DP lockstep is
// preserved). This gate additionally requires the step to be decode-shaped on
// every rank (engine is-decode flag, or an idle rank with no tokens): prefill
// or mixed steps keep the fresh AllGather, because their per-request split is
// not derivable from the stamps.
inline bool dsv41_dp_step_stamps_usable(const ModelInputParams& params,
                                        int64_t dp_size) {
  const auto& parallel = params.parallel;
  if (dp_size <= 1 ||
      parallel.dp_global_token_nums.size() != static_cast<size_t>(dp_size) ||
      parallel.dp_global_batch_generations.size() !=
          static_cast<size_t>(dp_size) ||
      parallel.dp_global_kv_max_seq_lens.size() != static_cast<size_t>(dp_size) ||
      parallel.dp_is_decode.size() != static_cast<size_t>(dp_size)) {
    LOG_FIRST_N(WARNING, 2)
        << "DSV41 step-meta cache: engage gate failed, stamp sizes t/g/k/d="
        << parallel.dp_global_token_nums.size() << "/"
        << parallel.dp_global_batch_generations.size() << "/"
        << parallel.dp_global_kv_max_seq_lens.size() << "/"
        << parallel.dp_is_decode.size() << " dp_size=" << dp_size;
    return false;
  }
  for (int64_t rank = 0; rank < dp_size; ++rank) {
    if (parallel.dp_is_decode[rank] != 1 &&
        parallel.dp_global_token_nums[rank] != 0) {
      LOG_FIRST_N(WARNING, 2)
          << "DSV41 step-meta cache: engage gate failed, rank " << rank
          << " not decode-shaped (is_decode="
          << parallel.dp_is_decode[rank] << " tokens="
          << parallel.dp_global_token_nums[rank] << ")";
      return false;
    }
  }
  return true;
}

// Cache for the tiny per-step DP control-plane AllGathers of the native V4.1
// target (deepseek_v41_native.h) and DSpark draft
// (deepseek_v41_dspark_native.h) decode paths: the {requests, per_req_q,
// actual_tokens, is_idle[, ctx_len]} metadata tuple and the {eligible,
// captured} graph vote, each followed by a blocking D2H that idles every GPU
// before the MUSA graph replay.
//
// The gathered content is deterministic in the stamped signature while the
// step stays decode-shaped, EXCEPT the raw context length, which grows every
// step and is never cached: only its bucketed consequences (the decode
// capacity bucket / draft table-column bucket) are, pinned by requiring each
// rank's stamped kv to sit at least kKvSlack away from every boundary of the
// caller-supplied bucket function. The model-side context lies within [stamp,
// stamp + kKvSlack] of the scheduler-side stamp (the in-flight speculative
// width), so a pinned hit returns exactly the bucketed decisions a fresh
// gather would; near boundaries the cache simply misses and re-gathers.
//
// The vote aggregate is cached only while the metadata key is unchanged and no
// lockstep capture ran: graph entries only gain graphs inside the collective
// run_dp_lockstep capture, and the callers invalidate the vote after any
// capture step. Vote-cache hits re-derive the local vote bits (cheap host-side
// state) and CHECK them against the cached aggregate, so a stale entry fails
// loudly instead of desynchronizing the collective.
struct Dsv41DpStepCache {
  static constexpr int64_t kKvSlack = 16;
  static constexpr int64_t kUnpinnedBucket = INT64_MIN;

  bool meta_valid = false;
  // Flat gathered content from the last prime (5 ints per rank for the
  // target, 4 for the draft).
  std::vector<int32_t> meta;
  std::vector<int32_t> key_token_nums;    // parallel.dp_global_token_nums
  std::vector<uint64_t> key_generations;  // parallel.dp_global_batch_generations
  // Per-rank bucket(stamp) == bucket(stamp +/- kKvSlack) pin; kUnpinnedBucket
  // when the primed stamp sits too close to a bucket boundary.
  std::vector<int64_t> key_kv_pinned;

  bool vote_valid = false;
  bool vote_all_can_graph = false;
  bool vote_any_needs_capture = false;
  // This rank's own vote bits at prime time. Vote bits are deterministic in
  // the metadata key plus the graph capture state (graph entries only gain
  // graphs inside the collective run_dp_lockstep capture, which invalidates
  // the vote), so on a key-stable hit they must reproduce exactly; a
  // mismatch means an unforeseen divergence and fails loudly. The AND/OR
  // aggregate itself is NOT checked against local bits — bits may differ
  // legitimately across ranks (e.g. per-rank request-count caps).
  bool vote_local_eligible = false;
  bool vote_local_captured = false;

  uint64_t meta_hits = 0;
  uint64_t meta_misses = 0;
  uint64_t vote_hits = 0;
  uint64_t vote_misses = 0;

  void invalidate_vote() { vote_valid = false; }

  template <typename BucketFn>
  bool meta_matches(const ModelInputParams& params, BucketFn bucket) const {
    if (!meta_valid || key_kv_pinned.empty()) {
      return false;
    }
    const auto& parallel = params.parallel;
    if (parallel.dp_global_token_nums != key_token_nums ||
        parallel.dp_global_batch_generations != key_generations ||
        parallel.dp_global_kv_max_seq_lens.size() != key_kv_pinned.size()) {
      LOG_FIRST_N(WARNING, 2)
          << "DSV41 step-meta cache: key changed (tokens="
          << (parallel.dp_global_token_nums != key_token_nums)
          << " generations="
          << (parallel.dp_global_batch_generations != key_generations) << ")";
      return false;
    }
    for (size_t rank = 0; rank < key_kv_pinned.size(); ++rank) {
      const int64_t stamp = parallel.dp_global_kv_max_seq_lens[rank];
      const int64_t low = bucket(stamp - kKvSlack);
      const int64_t mid = bucket(stamp);
      const int64_t high = bucket(stamp + kKvSlack);
      if (low != mid || mid != high || mid != key_kv_pinned[rank]) {
        LOG_FIRST_N(WARNING, 2)
            << "DSV41 step-meta cache: kv bucket moved/unpinned (rank "
            << rank << " stamp=" << stamp << " lo/mid/hi=" << low << "/"
            << mid << "/" << high << " pinned=" << key_kv_pinned[rank] << ")";
        return false;
      }
    }
    return true;
  }

  template <typename BucketFn>
  void meta_prime(const std::vector<int32_t>& gathered,
                  const ModelInputParams& params,
                  BucketFn bucket) {
    meta = gathered;
    key_token_nums = params.parallel.dp_global_token_nums;
    key_generations = params.parallel.dp_global_batch_generations;
    key_kv_pinned.assign(params.parallel.dp_global_kv_max_seq_lens.size(),
                         kUnpinnedBucket);
    for (size_t rank = 0; rank < key_kv_pinned.size(); ++rank) {
      const int64_t stamp = params.parallel.dp_global_kv_max_seq_lens[rank];
      const int64_t mid = bucket(stamp);
      if (mid == bucket(stamp - kKvSlack) && mid == bucket(stamp + kKvSlack)) {
        key_kv_pinned[rank] = mid;
      }
    }
    meta_valid = true;
    vote_valid = false;
  }
};

// Engagement markers: one line at the first hit and the first miss, then once
// every 4096 accesses.
inline void dsv41_dp_step_cache_log(const Dsv41DpStepCache& cache,
                                    bool hit,
                                    const char* site) {
  const uint64_t accesses = cache.meta_hits + cache.meta_misses;
  if ((hit && cache.meta_hits == 1) || (!hit && cache.meta_misses == 1) ||
      (accesses > 0 && accesses % 4096 == 0)) {
    LOG(INFO) << "DSV41 step-meta cache (" << site << "): hit=" << hit
              << ", hits=" << cache.meta_hits
              << ", misses=" << cache.meta_misses;
  }
}

inline void dsv41_dp_vote_cache_log(const Dsv41DpStepCache& cache,
                                    bool hit,
                                    const char* site) {
  const uint64_t accesses = cache.vote_hits + cache.vote_misses;
  if ((hit && cache.vote_hits == 1) || (!hit && cache.vote_misses == 1) ||
      (accesses > 0 && accesses % 4096 == 0)) {
    LOG(INFO) << "DSV41 DP vote cache (" << site << "): hit=" << hit
              << ", hits=" << cache.vote_hits
              << ", misses=" << cache.vote_misses;
  }
}

}  // namespace xllm::layer
