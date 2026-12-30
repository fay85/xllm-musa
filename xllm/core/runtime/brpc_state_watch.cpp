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

#include "core/runtime/brpc_state_watch.h"

#include <google/protobuf/util/message_differencer.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <mutex>
#include <utility>

#include "common/metrics.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

int64_t watch_time_us() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The publisher captured these fields under one lock. Copy only snapshot
// fields. Transport-owned scope and status remain untouched.
void move_watch_sample(PublishedEngineState& sample,
                       proto::EngineStateWatchResponse* response) {
  response->mutable_state()->Swap(&sample.state);
  if (sample.load_observation) {
    response->mutable_load_observation()->Swap(&*sample.load_observation);
  }
}

// Charge only local residence. Invalid timing withdraws diagnostics, never
// an otherwise valid reply. Empty baseline windows age 0.
void charge_load_observation_residence(
    proto::EngineStateWatchResponse* response,
    uint64_t residence_ms) {
  if (!response->has_load_observation() ||
      response->load_observation().first_sequence() == 0) {
    return;
  }
  auto* observation = response->mutable_load_observation();
  const uint64_t age = observation->first_change_age_ms();
  if (age > std::numeric_limits<uint64_t>::max() - residence_ms) {
    response->clear_load_observation();
    return;
  }
  observation->set_first_change_age_ms(age + residence_ms);
}

}  // namespace

void BrpcStateWatch::open() {
  std::lock_guard<bthread::Mutex> lock(state_watch_mutex_);
  state_watches_closed_ = false;
}

void BrpcStateWatch::stop() {
  std::unique_lock<bthread::Mutex> lock(state_watch_mutex_);
  state_watches_closed_ = true;
  state_watch_cv_.notify_all();
  // Drain readers before the runtime releases the publication source.
  while (active_state_watches_ != 0) {
    state_watch_cv_.wait(lock);
  }
  state_watch_sessions_.clear();
}

bool BrpcStateWatch::has_live_watch(const proto::EngineStateSubscription& scope,
                                    bool renewal) {
  std::lock_guard<bthread::Mutex> lock(state_watch_mutex_);
  auto it = state_watch_sessions_.find(scope.router_incarnation());
  if (state_watches_closed_ || !context_.enabled() ||
      scope.contract_version() != 2 || it == state_watch_sessions_.end()) {
    return false;
  }
  const auto& session = *it->second;
  const auto& current = session.scope;
  if ((!session.active && session.idle_deadline_ms <= engine_state_now_ms()) ||
      !context_.valid(current)) {
    return false;
  }
  if (renewal && scope.membership_generation() > 0 &&
      current.membership_generation() > scope.membership_generation()) {
    auto renewed = scope;
    renewed.set_membership_generation(current.membership_generation());
    return google::protobuf::util::MessageDifferencer::Equals(renewed, current);
  }
  return google::protobuf::util::MessageDifferencer::Equals(scope, current);
}

size_t BrpcStateWatch::readers_behind(uint64_t sequence) {
  std::lock_guard<bthread::Mutex> lock(state_watch_mutex_);
  const auto now = engine_state_now_ms();
  size_t pending = 0;
  for (const auto& [_, session] : state_watch_sessions_) {
    if ((session->active || session->idle_deadline_ms > now) &&
        session->after_sequence < sequence) {
      ++pending;
    }
  }
  return pending;
}

void BrpcStateWatch::notify_sample() {
  std::lock_guard<bthread::Mutex> lock(state_watch_mutex_);
  ++sample_generation_;
  state_watch_cv_.notify_all();
}

std::shared_ptr<BrpcStateWatch::StateWatchSession>
BrpcStateWatch::acquire_state_watch(
    const proto::EngineStateWatchRequest& request,
    proto::EngineStateWatchStatus* failure) {
  const auto& scope = request.subscription();
  *failure = proto::ENGINE_STATE_WATCH_STATUS_BUSY;
  const auto& router_incarnation = scope.router_incarnation();
  std::lock_guard<bthread::Mutex> lock(state_watch_mutex_);
  if (state_watches_closed_ || !context_.enabled()) {
    return nullptr;
  }
  auto found = state_watch_sessions_.find(router_incarnation);
  if (found == state_watch_sessions_.end()) {
    // Reclaim disconnected Routers only when a new reader needs a slot.
    if (state_watch_sessions_.size() >= state_watch_max_subscribers_) {
      const auto now = engine_state_now_ms();
      for (auto it = state_watch_sessions_.begin();
           it != state_watch_sessions_.end();) {
        const auto& session = *it->second;
        if (!session.active && session.idle_deadline_ms <= now) {
          it = state_watch_sessions_.erase(it);
        } else {
          ++it;
        }
      }
    }
    if (state_watch_sessions_.size() >= state_watch_max_subscribers_) {
      return nullptr;
    }
    auto session = std::make_shared<StateWatchSession>();
    found =
        state_watch_sessions_.emplace(router_incarnation, std::move(session))
            .first;
  }
  // A delayed poll must not roll back the scope used by live KV streams.
  const auto& previous = found->second->scope;
  if (!previous.router_id().empty() &&
      (previous.router_id() != scope.router_id() ||
       scope.router_registration_revision() <
           previous.router_registration_revision() ||
       scope.coordinator_epoch() < previous.coordinator_epoch() ||
       (scope.coordinator_epoch() == previous.coordinator_epoch() &&
        scope.membership_generation() < previous.membership_generation()))) {
    *failure = proto::ENGINE_STATE_WATCH_STATUS_DENIED;
    return nullptr;
  }
  if (found->second->active) {
    return nullptr;
  }
  found->second->scope = scope;
  found->second->after_sequence = request.after_sequence();
  found->second->active = true;
  ++active_state_watches_;
  return found->second;
}

void BrpcStateWatch::release_state_watch(
    const std::shared_ptr<StateWatchSession>& session) {
  std::lock_guard<bthread::Mutex> lock(state_watch_mutex_);
  session->active = false;
  --active_state_watches_;
  // Bridge consecutive long polls. A KV stream cannot keep a Watch alive.
  constexpr uint64_t kWatchIdleMs = 1000;
  session->idle_deadline_ms = engine_state_now_ms() + kWatchIdleMs;
  // Only shutdown waits for the final reader. A completed request does not
  // change the sample observed by other Routers.
  if (state_watches_closed_ && active_state_watches_ == 0) {
    state_watch_cv_.notify_all();
  }
}

proto::EngineStateWatchStatus BrpcStateWatch::wait_engine_state(
    const proto::EngineStateWatchRequest& request,
    uint64_t deadline_ms,
    uint64_t* state_read_started_ms,
    proto::EngineStateWatchResponse* response,
    const std::function<bool()>& cancelled) {
  const auto lock_started = watch_time_us();
  std::unique_lock<bthread::Mutex> lock(state_watch_mutex_);
  int64_t lock_wait_us = watch_time_us() - lock_started;
  ScopeGuard observe_wait([&] {
    if (lock.owns_lock()) {
      lock.unlock();
    }
    HISTOGRAM_OBSERVE(engine_state_watch_lock_wait_us, lock_wait_us);
  });
  while (true) {
    if (state_watches_closed_ || !context_.enabled()) {
      return proto::ENGINE_STATE_WATCH_STATUS_UNAVAILABLE;
    }
    if (cancelled && cancelled()) {
      return proto::ENGINE_STATE_WATCH_STATUS_CANCELLED;
    }
    if (!context_.valid(request.subscription())) {
      return !context_.enabled() ? proto::ENGINE_STATE_WATCH_STATUS_UNAVAILABLE
                                 : proto::ENGINE_STATE_WATCH_STATUS_DENIED;
    }
    // The session holds the shutdown barrier until release_state_watch().
    // Keep publication and response copies outside the shared watch lock.
    const auto generation = sample_generation_;
    lock.unlock();
    const uint64_t read_started_ms = engine_state_now_ms();
    const auto started_us = watch_time_us();
    auto sample = context_.read(request.after_sequence());
    const bool updated = sample && sample->state.production_sequence() >
                                       request.after_sequence();
    if (updated) {
      move_watch_sample(*sample, response);
      HISTOGRAM_OBSERVE(engine_state_watch_snapshot_us,
                        watch_time_us() - started_us);
    }
    const auto relock_started = watch_time_us();
    lock.lock();
    lock_wait_us += watch_time_us() - relock_started;
    if (state_watches_closed_ || !context_.enabled()) {
      return proto::ENGINE_STATE_WATCH_STATUS_UNAVAILABLE;
    }
    if (cancelled && cancelled()) {
      return proto::ENGINE_STATE_WATCH_STATUS_CANCELLED;
    }
    const uint64_t now_ms = engine_state_now_ms();

    // The producer and transport share identity but not liveness authority.
    // An old retained sample is never made new by an otherwise healthy RPC.
    if (updated) {
      if (!context_.valid(request.subscription())) {
        return proto::ENGINE_STATE_WATCH_STATUS_DENIED;
      }
      lock.unlock();
      *state_read_started_ms = read_started_ms;
      if (response->ByteSizeLong() + 2 > request.max_bytes()) {
        response->clear_state();
        return proto::ENGINE_STATE_WATCH_STATUS_INVALID;
      }
      return proto::ENGINE_STATE_WATCH_STATUS_OK;
    }
    if (now_ms >= deadline_ms) {
      return proto::ENGINE_STATE_WATCH_STATUS_UNCHANGED;
    }
    if (generation != sample_generation_) {
      continue;
    }
    const uint64_t wait_ms = std::min<uint64_t>(10, deadline_ms - now_ms);
    state_watch_cv_.wait_for(
        lock, static_cast<long>(std::max<uint64_t>(1, wait_ms) * 1000));
  }
}

void BrpcStateWatch::watch(const proto::EngineStateWatchRequest& request,
                           proto::EngineStateWatchResponse* response,
                           const std::function<bool()>& cancelled) {
  if (response == nullptr) {
    return;
  }
  response->Clear();
  const uint64_t started_ms = engine_state_now_ms();
  uint64_t state_read_started_ms = 0;
  COUNTER_INC(engine_state_watch_requests_total);
  ScopeGuard observe_result([&] {
    const uint64_t completed_ms = engine_state_now_ms();
    response->set_server_elapsed_ms(completed_ms - started_ms);
    if (response->status() == proto::ENGINE_STATE_WATCH_STATUS_OK) {
      auto* state = response->mutable_state();
      const uint64_t local_residence_ms = completed_ms - state_read_started_ms;
      state->set_state_age_ms_at_publish(state->state_age_ms_at_publish() +
                                         local_residence_ms);
      state->set_heartbeat_age_ms_at_publish(
          state->heartbeat_age_ms_at_publish() + local_residence_ms);
      charge_load_observation_residence(response, local_residence_ms);

      if (response->ByteSizeLong() > request.max_bytes()) {
        response->set_status(proto::ENGINE_STATE_WATCH_STATUS_INVALID);
      }
    }
    if (response->status() == proto::ENGINE_STATE_WATCH_STATUS_OK) {
      COUNTER_INC(engine_state_watch_snapshots_total);
    } else if (response->status() !=
               proto::ENGINE_STATE_WATCH_STATUS_UNCHANGED) {
      COUNTER_INC(engine_state_watch_rejections_total);
      response->clear_state();
      response->clear_load_observation();
    }
  });
  if (request.ByteSizeLong() > 4096 || request.subscription_generation() == 0 ||
      request.max_wait_ms() == 0 || request.max_wait_ms() > 1000 ||
      request.max_bytes() < 4096 || request.max_bytes() > 65536 ||
      request.subscription().router_incarnation().empty()) {
    response->set_status(proto::ENGINE_STATE_WATCH_STATUS_INVALID);
    return;
  }
  *response->mutable_subscription() = request.subscription();
  response->set_subscription_generation(request.subscription_generation());
  if (cancelled && cancelled()) {
    response->set_status(proto::ENGINE_STATE_WATCH_STATUS_CANCELLED);
    return;
  }
  if (!context_.enabled()) {
    response->set_status(proto::ENGINE_STATE_WATCH_STATUS_UNAVAILABLE);
    return;
  }
  const uint64_t deadline_ms = started_ms + request.max_wait_ms();
  if (!context_.valid(request.subscription())) {
    response->set_status(proto::ENGINE_STATE_WATCH_STATUS_DENIED);
    return;
  }
  proto::EngineStateWatchStatus failure;
  const auto session = acquire_state_watch(request, &failure);
  if (!session) {
    response->set_status(!context_.enabled()
                             ? proto::ENGINE_STATE_WATCH_STATUS_UNAVAILABLE
                             : failure);
    return;
  }
  ScopeGuard release([&] { release_state_watch(session); });
  response->set_status(wait_engine_state(
      request, deadline_ms, &state_read_started_ms, response, cancelled));
}

}  // namespace xllm
