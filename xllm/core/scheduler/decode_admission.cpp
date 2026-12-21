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

#include "scheduler/decode_admission.h"

#include <absl/time/clock.h>
#include <glog/logging.h>

#include <algorithm>
#include <string>
#include <utility>

#include "core/util/log_field.h"
#include "framework/block/block_manager_pool.h"
#include "util/utils.h"

namespace xllm {

namespace {

// Block 0 is reserved as padding and never holds a sequence.
constexpr size_t kNumPaddingBlocks = 1;

// Log per-attempt retries at L2 and above. An absent attempt differs from zero.
void observe_decode_retry(const Request& request, const char* reason) {
  const auto& context = request.observation_context();
  if (!context || context->trace_level() < 2) {
    return;
  }
  const auto& ids = context->correlation();
  const auto& uid = ids.request_uid().empty() ? request.service_request_id()
                                              : ids.request_uid();
  LOG(INFO) << "event=pd_decode_retry reason=" << reason
            << " request_id=" << encode_log_field(request.request_id())
            << " request_uid=" << encode_log_field(uid) << " attempt_seq="
            << (ids.has_attempt_seq() ? std::to_string(ids.attempt_seq())
                                      : "unknown");
}

}  // namespace

size_t decode_headroom_blocks(const KVCacheManager& kv_cache_manager,
                              int32_t dp_rank) {
  const std::vector<size_t> used_blocks = kv_cache_manager.num_used_blocks();
  if (dp_rank < 0 || static_cast<size_t>(dp_rank) >= used_blocks.size()) {
    return 0;
  }
  const size_t num_blocks = kv_cache_manager.num_blocks();
  const size_t usable_blocks =
      num_blocks > kNumPaddingBlocks ? num_blocks - kNumPaddingBlocks : 0;
  return usable_blocks - std::min(used_blocks[dp_rank], usable_blocks);
}

size_t decode_reserve_blocks(const Sequence& sequence,
                             int32_t reserved_tokens,
                             size_t block_size) {
  if (reserved_tokens <= 0 || block_size == 0) {
    return 0;
  }
  size_t tokens = static_cast<size_t>(reserved_tokens);
  const StoppingChecker* stopping_checker = sequence.stopping_checker();
  if (stopping_checker != nullptr) {
    const size_t max_generated = stopping_checker->get_max_generated_tokens();
    const size_t generated = sequence.num_generated_tokens();
    tokens = std::min(
        tokens,
        max_generated > generated ? max_generated - generated : size_t{0});
  }
  return util::ceil_div(tokens, block_size);
}

DecodeAdmission::DecodeAdmission(BlockManagerPool* block_manager_pool,
                                 Options options)
    : block_manager_pool_(block_manager_pool),
      options_(std::move(options)),
      reserved_blocks_(static_cast<size_t>(std::max(options_.dp_size, 1)), 0),
      num_requests_(static_cast<size_t>(std::max(options_.dp_size, 1)), 0) {
  CHECK(block_manager_pool_ != nullptr);
}

size_t DecodeAdmission::own_reserve_blocks(const Sequence& sequence,
                                           bool idle_rank) const {
  // The next decode step writes the sampled token plus the speculative ones.
  const int32_t reserved_tokens = idle_rank
                                      ? options_.num_speculative_tokens + 1
                                      : options_.reserved_tokens_per_request;
  return decode_reserve_blocks(
      sequence,
      reserved_tokens,
      static_cast<size_t>(block_manager_pool_->block_size()));
}

bool DecodeAdmission::paused() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return paused_;
}

DecodeAdmissionResult DecodeAdmission::admit(
    const std::shared_ptr<Request>& request) {
  CHECK(request != nullptr);
  CHECK(!request->sequences().empty());
  Sequence* sequence = request->sequences()[0].get();
  std::lock_guard<std::mutex> lock(mutex_);
  if (paused_) {
    LOG_EVERY_N(INFO, 100)
        << "event=pd_decode_admission result=retry reason=paused"
        << " request_id=" << encode_log_field(request->request_id())
        << " service_request_id="
        << encode_log_field(request->service_request_id());
    observe_decode_retry(*request, "paused");
    return DecodeAdmissionResult::RETRY_LATER;
  }
  // When the KV Cache usage reaches the threshold, prefill requests will no
  // longer be scheduled to avoid frequent preemption.
  const double utilization = block_manager_pool_->kv_cache_utilization();
  if (utilization >= options_.max_kv_cache_utilization) {
    LOG_EVERY_N(INFO, 100)
        << "event=pd_decode_admission result=retry reason=kv_watermark"
        << " request_id=" << encode_log_field(request->request_id())
        << " service_request_id="
        << encode_log_field(request->service_request_id())
        << " utilization=" << utilization
        << " threshold=" << options_.max_kv_cache_utilization;
    observe_decode_retry(*request, "kv_watermark");
    return DecodeAdmissionResult::RETRY_LATER;
  }
  if (!block_manager_pool_->try_allocate(sequence)) {
    LOG_EVERY_N(INFO, 100)
        << "event=pd_decode_admission result=retry reason=kv_allocation_failed"
        << " request_id=" << encode_log_field(request->request_id())
        << " service_request_id="
        << encode_log_field(request->service_request_id())
        << " prompt_tokens=" << sequence->num_prompt_tokens()
        << " utilization_before_allocation=" << utilization;
    observe_decode_retry(*request, "kv_allocation_failed");
    return DecodeAdmissionResult::RETRY_LATER;
  }
  if (options_.reserved_tokens_per_request <= 0) {
    return DecodeAdmissionResult::ADMITTED;
  }

  // Keep room for admitted decodes to grow, so new arrivals do not force
  // them into preemption. Drop any stale entry at the same address first.
  if (auto existing = pending_.find(request.get()); existing != pending_.end()) {
    if (existing->second.request.expired()) {
      reserved_blocks_[existing->second.dp_rank] -= std::min(
          reserved_blocks_[existing->second.dp_rank],
          existing->second.reserve_blocks);
      if (num_requests_[existing->second.dp_rank] > 0) {
        --num_requests_[existing->second.dp_rank];
      }
      pending_.erase(existing);
    }
  }
  const int32_t dp_rank = sequence->dp_rank();
  CHECK(dp_rank >= 0 && static_cast<size_t>(dp_rank) < reserved_blocks_.size())
      << "admitted dp_rank=" << dp_rank << " out of range";
  size_t reserve_blocks =
      own_reserve_blocks(*sequence,
                         /*idle_rank=*/num_requests_[dp_rank] == 0);
  const size_t headroom = decode_headroom_blocks(*block_manager_pool_, dp_rank);
  if (headroom < reserved_blocks_[dp_rank] + reserve_blocks) {
    // Only scan pending admissions on the tight-headroom slow path to recover
    // reserve from any entry that expired before reaching publish().
    prune_expired_pending_locked();
    reserve_blocks =
        own_reserve_blocks(*sequence,
                           /*idle_rank=*/num_requests_[dp_rank] == 0);
    if (headroom < reserved_blocks_[dp_rank] + reserve_blocks) {
      // The blocks hold no KV yet, so they must not enter the prefix cache.
      sequence->reset();
      LOG_EVERY_N(INFO, 100)
          << "event=pd_decode_admission result=retry reason=reserved_headroom"
          << " request_id=" << encode_log_field(request->request_id())
          << " service_request_id="
          << encode_log_field(request->service_request_id());
      observe_decode_retry(*request, "reserved_headroom");
      return DecodeAdmissionResult::RETRY_LATER;
    }
  }
  reserved_blocks_[dp_rank] += reserve_blocks;
  ++num_requests_[dp_rank];
  pending_.insert_or_assign(
      request.get(),
      PendingAdmission{.request = request,
                       .dp_rank = dp_rank,
                       .reserve_blocks = reserve_blocks});
  return DecodeAdmissionResult::ADMITTED;
}

void DecodeAdmission::release_one_locked(const Request* request) {
  if (request == nullptr) {
    return;
  }
  const auto it = pending_.find(request);
  if (it == pending_.end()) {
    return;
  }
  reserved_blocks_[it->second.dp_rank] -=
      std::min(reserved_blocks_[it->second.dp_rank], it->second.reserve_blocks);
  if (num_requests_[it->second.dp_rank] > 0) {
    --num_requests_[it->second.dp_rank];
  }
  pending_.erase(it);
}

void DecodeAdmission::release(const Request* request) {
  if (request == nullptr || options_.reserved_tokens_per_request <= 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  release_one_locked(request);
}

void DecodeAdmission::release(
    std::span<const std::shared_ptr<Request>> requests) {
  if (requests.empty() || options_.reserved_tokens_per_request <= 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& request : requests) {
    if (request != nullptr) {
      release_one_locked(request.get());
    }
  }
}

void DecodeAdmission::prune_expired_pending_locked() {
  for (auto it = pending_.begin(); it != pending_.end();) {
    if (it->second.request.expired()) {
      reserved_blocks_[it->second.dp_rank] -= std::min(
          reserved_blocks_[it->second.dp_rank], it->second.reserve_blocks);
      if (num_requests_[it->second.dp_rank] > 0) {
        --num_requests_[it->second.dp_rank];
      }
      it = pending_.erase(it);
    } else {
      ++it;
    }
  }
}

void DecodeAdmission::pause() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (paused_) {
    return;
  }
  paused_ = true;
  paused_at_ = absl::Now();
  LOG(INFO) << "Decode admission paused";
}

void DecodeAdmission::reopen() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!paused_) {
    return;
  }
  paused_ = false;
  LOG(INFO) << "Decode admission reopened, paused_seconds="
            << absl::ToDoubleSeconds(absl::Now() - paused_at_);
}

std::vector<size_t> DecodeAdmission::unscheduled_reserve_blocks(
    const DecodeRankLoad& load) {
  std::lock_guard<std::mutex> lock(mutex_);
  prune_pending_locked(load);
  std::vector<size_t> reserve(reserved_blocks_.size(), 0);
  for (const auto& [req_ptr, pending] : pending_) {
    reserve[pending.dp_rank] += pending.reserve_blocks;
  }
  return reserve;
}

void DecodeAdmission::publish(const DecodeRankLoad& load) {
  CHECK_EQ(load.reserved_blocks.size(), reserved_blocks_.size());
  CHECK_EQ(load.num_requests.size(), num_requests_.size());
  std::lock_guard<std::mutex> lock(mutex_);
  prune_pending_locked(load);
  reserved_blocks_ = load.reserved_blocks;
  num_requests_ = load.num_requests;
  for (const auto& [req_ptr, pending] : pending_) {
    reserved_blocks_[pending.dp_rank] += pending.reserve_blocks;
    ++num_requests_[pending.dp_rank];
  }
}

void DecodeAdmission::prune_pending_locked(const DecodeRankLoad& load) {
  // A request dropped before reaching the scheduler (released reservation,
  // failed transfer) expires here; one the scheduler owns is in `load`.
  for (auto it = pending_.begin(); it != pending_.end();) {
    const std::shared_ptr<Request> request = it->second.request.lock();
    if (request == nullptr || load.requests.count(request.get()) > 0) {
      it = pending_.erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace xllm
