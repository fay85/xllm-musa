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

#include "core/framework/weight_streaming/weight_stream_runtime.h"

#include <ATen/record_function.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

#include "core/framework/weight_streaming/weight_stream_backend.h"
#include "core/util/scope_guard.h"
#include "core/util/threadpool.h"

namespace xllm {
namespace {
// One generation of a slot's ownership. A cancelled forward that never
// touched the slot leaves its predecessor's release in effect.
struct SlotRelease final {
  std::shared_ptr<SlotRelease> previous;
  std::shared_ptr<WeightStreamEvent> consumed;
  bool skipped = false;
  bool copy_started = false;
};

struct Group final {
  int32_t end = 0;
  size_t slot = 0;
  std::shared_ptr<WeightStreamEvent> ready;
  std::shared_ptr<WeightStreamEvent> consumed;
  // A queued wait retains the dependency even after the old forward retires.
  std::shared_ptr<WeightStreamEvent> previous_consumer;
};

size_t group_slot(size_t first_slot, size_t group, size_t slots) {
  return (first_slot + group) % slots;
}

}  // namespace

class WeightStreamRuntime::Impl final {
 public:
  torch::Device device_;
  int32_t total_;
  int32_t resident_;
  int32_t buffer_layers_;
  size_t next_first_slot_ = 0;
  // Indexed by streamed layer and physical slot. Both views alias the
  // original buffers; no weights are copied when creating or selecting them.
  std::vector<std::vector<std::vector<torch::Tensor>>> layer_views_;
  std::unique_ptr<WeightStreamBackend> backend_;
  int32_t registered_layers_ = 0;
  std::vector<std::shared_ptr<SlotRelease>> slot_releases_;
  bool sealed_ = false;
  bool closed_ = false;
  std::mutex mutex_;
  std::condition_variable progress_;
  // Keeps event references alive until each forward's compute/copy work
  // retires.
  std::deque<std::shared_ptr<WeightForwardContext::Impl>> pending_;
  // Reuse the implementation, not the PD sender's task queue.
  std::unique_ptr<ThreadPool> load_pool_;

  Impl(torch::Device target, int32_t count, int32_t prefix, int32_t limit)
      : device_(target),
        total_(count),
        resident_(prefix),
        buffer_layers_(limit) {
    if (prefix < 0 || prefix >= count || limit < 1) {
      throw std::invalid_argument(
          "invalid weight streaming prefix/buffer configuration");
    }
    backend_ = make_weight_stream_backend(device_);
    const size_t slots = backend_->slot_count();
    if (slots == 0) {
      throw std::logic_error("weight streaming backend has no slots");
    }
    slot_releases_.resize(slots);
    load_pool_ = std::make_unique<ThreadPool>(
        /*num_threads=*/1, /*cpu_binding=*/false, "WeightStreamRuntime.loader");
  }
  ~Impl();
  void _stop_loader();
};

class WeightForwardContext::Impl final {
 public:
  std::shared_ptr<WeightStreamRuntime::Impl> runtime_;
  std::vector<Group> groups_;
  std::vector<size_t> layer_slots_;
  std::vector<std::shared_ptr<SlotRelease>> slot_releases_;
  std::shared_ptr<WeightStreamEvent> load_retired_;
  std::shared_ptr<WeightStreamEvent> retired_;
  int32_t group_layers_;
  const size_t first_slot_;
  std::optional<c10::Stream> compute_stream_;
  std::mutex finish_mutex_;
  std::exception_ptr load_failure_;
  bool queued_ = false;
  bool load_started_ = false;
  bool cancelled_ = false;
  bool load_done_ = false;
  bool finished_ = false;

  Impl(std::shared_ptr<WeightStreamRuntime::Impl> owner, size_t first_slot)
      : runtime_(std::move(owner)),
        group_layers_(runtime_->buffer_layers_),
        first_slot_(first_slot) {
    const int32_t streamed = runtime_->total_ - runtime_->resident_;
    groups_.reserve((streamed - 1) / group_layers_ + 1);
    const size_t slots = runtime_->slot_releases_.size();
    for (int32_t begin = runtime_->resident_; begin < runtime_->total_;) {
      Group group;
      group.end = begin + std::min(group_layers_, runtime_->total_ - begin);
      group.slot = group_slot(first_slot_, groups_.size(), slots);
      begin = group.end;
      groups_.emplace_back(std::move(group));
    }
    layer_slots_.resize(static_cast<size_t>(streamed));
    for (int32_t local = 0; local < streamed; ++local) {
      layer_slots_[static_cast<size_t>(local)] =
          groups_[static_cast<size_t>(local / group_layers_)].slot;
    }
    const size_t used_slots = std::min(slots, groups_.size());
    slot_releases_.resize(slots);
    for (size_t index = 0; index < used_slots; ++index) {
      const size_t slot = groups_[index].slot;
      auto release = std::make_shared<SlotRelease>();
      release->previous = runtime_->slot_releases_[slot];
      while (release->previous && release->previous->skipped) {
        release->previous = release->previous->previous;
      }
      slot_releases_[slot] = std::move(release);
    }
  }

  void submit_groups(bool& has_copy_work) {
    auto& backend = *runtime_->backend_;
    const size_t slots = runtime_->slot_releases_.size();
    for (size_t index = 0; index < groups_.size(); ++index) {
      auto& group = groups_[index];
      std::unique_lock<std::mutex> lock(runtime_->mutex_);
      // Submit in compute order. The plan maps G0 to the slot the previous
      // forward no longer needs first, so a later group cannot delay G0.
      runtime_->progress_.wait(lock, [&] {
        if (cancelled_) {
          return true;
        }
        if (index >= slots) {
          group.previous_consumer = groups_[index - slots].consumed;
          return group.previous_consumer != nullptr;
        }
        auto previous = slot_releases_[group.slot]->previous;
        while (previous && previous->skipped) {
          previous = previous->previous;
        }
        if (!previous) {
          return true;
        }
        group.previous_consumer = previous->consumed;
        return group.previous_consumer != nullptr;
      });
      if (cancelled_) {
        return;
      }
      // Even a submitted stream wait must keep its predecessor event alive.
      has_copy_work = true;
      lock.unlock();
      if (group.previous_consumer) {
        backend.wait_on_copy(*group.previous_consumer);
      }
      // finish() observes this flag only after the loader publishes load_done_.
      // A failed dependency wait did not write the slot and must not release
      // it.
      slot_releases_[group.slot]->copy_started = true;
      RECORD_FUNCTION("xllm::weight_streaming_load",
                      std::vector<c10::IValue>());
      auto ready = backend.copy_group_async(index, group.slot);
      lock.lock();
      group.ready = std::move(ready);
      lock.unlock();
      runtime_->progress_.notify_all();
    }
  }

  void submit_copies() {
    {
      std::lock_guard<std::mutex> lock(runtime_->mutex_);
      if (load_done_) {
        return;
      }
      load_started_ = true;
    }
    std::exception_ptr failure;
    std::shared_ptr<WeightStreamEvent> load_retired;
    bool has_copy_work = false;
    try {
      c10::DeviceGuard guard(runtime_->device_);
      auto& backend = *runtime_->backend_;
      backend.enter_copy_context();
      try {
        submit_groups(has_copy_work);
      } catch (...) {
        failure = std::current_exception();
      }
      if (has_copy_work) {
        // Fence this forward before the loader moves to the next one. Do
        // not record a shared-stream tail from the compute thread at finish.
        load_retired = backend.record_copy_event();
      }
    } catch (...) {
      CHECK(!has_copy_work) << "Cannot fence submitted weight copy work";
      failure = std::current_exception();
    }
    {
      std::lock_guard<std::mutex> lock(runtime_->mutex_);
      load_retired_ = std::move(load_retired);
      load_failure_ = failure;
      load_done_ = true;
    }
    runtime_->progress_.notify_all();
  }

  void cancel() {
    {
      std::lock_guard<std::mutex> lock(runtime_->mutex_);
      if (finished_) {
        return;
      }
      cancelled_ = true;
    }
    runtime_->progress_.notify_all();
  }

  void finish(bool success) {
    std::lock_guard<std::mutex> finish_lock(finish_mutex_);
    std::unique_lock<std::mutex> lock(runtime_->mutex_);
    if (finished_) {
      return;
    }
    if (!queued_) {
      finished_ = true;
      return;
    }
    const bool complete =
        std::all_of(groups_.begin(), groups_.end(), [](const Group& group) {
          return group.consumed != nullptr;
        });
    if (!success || !complete) {
      cancelled_ = true;
      if (!load_started_) {
        // This context can be dropped while an older forward owns the loader.
        load_done_ = true;
      }
      runtime_->progress_.notify_all();
    }
    runtime_->progress_.wait(lock, [&] { return load_done_; });
    const auto failure = load_failure_;
    auto& backend = *runtime_->backend_;
    if (compute_stream_) {
      if (load_retired_) {
        backend.wait_on_compute(*compute_stream_, *load_retired_);
      }
      retired_ = backend.record_compute_event(*compute_stream_);
    } else {
      retired_ = load_retired_;
    }
    for (const auto& release : slot_releases_) {
      if (!release || release->consumed) {
        continue;  // Its last consumer already released the slot.
      }
      if (release->copy_started) {
        // No final consumer was recorded, but a copy may have been submitted.
        release->consumed = retired_;
        release->previous.reset();
      } else {
        release->skipped = true;
      }
    }
    finished_ = true;
    lock.unlock();
    runtime_->progress_.notify_all();
    if (success && failure) {
      std::rethrow_exception(failure);
    }
  }
};

void WeightStreamRuntime::Impl::_stop_loader() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& context : pending_) {
      if (!context->finished_) {
        context->cancelled_ = true;
      }
    }
  }
  progress_.notify_all();
  // Queued plans must be cancelled before the pool drains and joins.
  // Destroy the pool before retiring GPU work or releasing backing storage.
  load_pool_.reset();
}

WeightStreamRuntime::Impl::~Impl() { _stop_loader(); }

WeightStreamRuntime::WeightStreamRuntime(torch::Device device,
                                         int32_t total_layers,
                                         int32_t resident_layers,
                                         int32_t buffer_layers)
    : impl_(std::make_shared<Impl>(std::move(device),
                                   total_layers,
                                   resident_layers,
                                   buffer_layers)) {}
WeightStreamRuntime::~WeightStreamRuntime() {
  try {
    close();
  } catch (const std::exception& error) {
    LOG(ERROR) << "Weight streaming teardown failed: " << error.what();
  }
}

void WeightStreamRuntime::append_layer(
    int32_t layer_id,
    const std::vector<torch::Tensor>& weights) {
  auto& owner = *impl_;
  if (owner.sealed_ || owner.closed_) {
    throw std::invalid_argument(
        "weight storage has already been sealed or closed");
  }
  if (layer_id != owner.registered_layers_ || layer_id >= owner.total_) {
    throw std::invalid_argument(
        "weights must be registered once in layer order");
  }
  if (layer_id < owner.resident_) {
    owner.backend_->register_resident_layer(weights);
  } else {
    const int32_t streamed = layer_id - owner.resident_ + 1;
    const bool group_complete =
        streamed % owner.buffer_layers_ == 0 || layer_id + 1 == owner.total_;
    owner.backend_->stage_layer(weights, group_complete);
  }
  ++owner.registered_layers_;
}

void WeightStreamRuntime::seal_and_allocate_buffers() {
  auto& owner = *impl_;
  if (owner.sealed_ || owner.closed_ ||
      owner.registered_layers_ != owner.total_) {
    throw std::invalid_argument("incomplete decoder weight staging");
  }
  const WeightStreamMemoryUsage memory = owner.backend_->allocate_slots();
  const size_t slots = owner.slot_releases_.size();
  const size_t streamed = static_cast<size_t>(owner.total_ - owner.resident_);
  owner.layer_views_.reserve(streamed);
  for (size_t local = 0; local < streamed; ++local) {
    std::vector<std::vector<torch::Tensor>> views;
    views.reserve(slots);
    for (size_t slot = 0; slot < slots; ++slot) {
      views.emplace_back(owner.backend_->bind_layer(local, slot));
    }
    owner.layer_views_.emplace_back(std::move(views));
  }
  owner.sealed_ = true;
  LOG(INFO) << "Weight streaming ready: resident_layers=" << owner.resident_
            << ", buffer_layers="
            << std::min(owner.buffer_layers_, owner.total_ - owner.resident_)
            << ", resident_weight_bytes=" << memory.resident_bytes
            << ", pinned_bytes=" << memory.pinned_bytes
            << ", device_slot_bytes=" << memory.slot_bytes;
}

size_t WeightStreamRuntime::slot_count() const {
  return impl_->backend_->slot_count();
}

int32_t WeightStreamRuntime::first_streamed_layer() const {
  return impl_->resident_;
}

std::vector<torch::Tensor> WeightStreamRuntime::layer_slot_weights(
    int32_t layer_id,
    size_t slot) const {
  std::lock_guard<std::mutex> lock(impl_->mutex_);
  const size_t slots = impl_->slot_releases_.size();
  if (!impl_->sealed_ || impl_->closed_ || layer_id < impl_->resident_ ||
      layer_id >= impl_->total_ || slot >= slots) {
    throw std::invalid_argument("invalid streamed layer binding");
  }
  const size_t local = static_cast<size_t>(layer_id - impl_->resident_);
  return impl_->layer_views_[local][slot];
}

std::shared_ptr<WeightForwardContext> WeightStreamRuntime::submit() {
  std::unique_lock<std::mutex> lock(impl_->mutex_);
  if (!impl_->sealed_ || impl_->closed_) {
    throw std::invalid_argument(
        "uninitialized/closed weight streaming forward");
  }
  c10::DeviceGuard guard(impl_->device_);
  while (!impl_->pending_.empty()) {
    const auto& previous = impl_->pending_.front();
    if (!previous->finished_ ||
        (previous->retired_ && !previous->retired_->query())) {
      break;
    }
    impl_->pending_.pop_front();
  }
  auto context = std::make_shared<WeightForwardContext::Impl>(
      impl_, impl_->next_first_slot_);
  auto forward =
      std::shared_ptr<WeightForwardContext>(new WeightForwardContext(context));
  VLOG(1) << "Weight streaming group_layers=" << context->group_layers_
          << ", first_slot=" << context->first_slot_;
  ScopeGuard rollback([&] {
    if (!impl_->pending_.empty() && impl_->pending_.back() == context) {
      impl_->pending_.pop_back();
    }
    lock.unlock();  // The forward destructor may acquire the runtime lock.
  });
  impl_->pending_.push_back(context);
  impl_->load_pool_->schedule([context] { context->submit_copies(); });
  rollback.dismiss();
  context->queued_ = true;
  for (size_t slot = 0; slot < context->slot_releases_.size(); ++slot) {
    if (context->slot_releases_[slot]) {
      impl_->slot_releases_[slot] = context->slot_releases_[slot];
    }
  }
  // Continue the slot cycle so the next G0 does not wait on the old tail
  // when another slot is available. Slot release events still guard writes.
  impl_->next_first_slot_ =
      (context->groups_.back().slot + 1) % impl_->slot_releases_.size();
  return forward;
}

const std::vector<size_t>& WeightForwardContext::layer_slots() const {
  return impl_->layer_slots_;
}

std::vector<torch::Tensor> WeightForwardContext::layer_weights(
    int32_t layer_id) const {
  const auto& runtime = *impl_->runtime_;
  std::lock_guard<std::mutex> lock(impl_->runtime_->mutex_);
  if (runtime.closed_ || layer_id < runtime.resident_ ||
      layer_id >= runtime.total_) {
    throw std::invalid_argument("invalid streamed layer binding");
  }
  const size_t local = static_cast<size_t>(layer_id - runtime.resident_);
  const size_t group = local / impl_->group_layers_;
  return runtime.layer_views_[local][impl_->groups_[group].slot];
}

void WeightForwardContext::wait_layer(int32_t layer_id) {
  auto& context = *impl_;
  c10::DeviceGuard guard(context.runtime_->device_);
  if (layer_id < 0 || layer_id >= context.runtime_->total_) {
    throw std::out_of_range("invalid layer readiness boundary");
  }
  if (layer_id < context.runtime_->resident_ ||
      (layer_id - context.runtime_->resident_) % context.group_layers_ != 0) {
    return;
  }
  const int32_t index =
      (layer_id - context.runtime_->resident_) / context.group_layers_;
  auto& group = context.groups_[index];
  auto& backend = *context.runtime_->backend_;
  const c10::Stream stream = backend.current_compute_stream();
  std::unique_lock<std::mutex> lock(context.runtime_->mutex_);
  context.compute_stream_ = stream;
  // The event must have been recorded before a stream wait is submitted.
  // This Host wait only waits for publication, not for DMA completion.
  context.runtime_->progress_.wait(lock, [&] {
    return group.ready || context.load_failure_ || context.cancelled_;
  });
  if (context.load_failure_) {
    std::rethrow_exception(context.load_failure_);
  }
  if (context.cancelled_ || context.finished_) {
    throw std::logic_error("layer readiness was cancelled");
  }
  const auto ready = group.ready;
  lock.unlock();
  backend.wait_on_compute(stream, *ready);
}

void WeightForwardContext::record_layer(int32_t layer_id) {
  auto& context = *impl_;
  c10::DeviceGuard guard(context.runtime_->device_);
  if (layer_id < 0 || layer_id >= context.runtime_->total_) {
    throw std::out_of_range("invalid layer progress boundary");
  }
  if (layer_id < context.runtime_->resident_) {
    return;
  }
  const size_t index = static_cast<size_t>(
      (layer_id - context.runtime_->resident_) / context.group_layers_);
  auto& group = context.groups_[index];
  if (layer_id + 1 != group.end) {
    return;
  }
  auto& backend = *context.runtime_->backend_;
  const c10::Stream stream = backend.current_compute_stream();
  {
    std::lock_guard<std::mutex> lock(context.runtime_->mutex_);
    if (context.cancelled_ || context.finished_ || !group.ready ||
        group.consumed) {
      throw std::logic_error("invalid layer progress publication");
    }
    context.compute_stream_ = stream;
    group.consumed = backend.record_compute_event(stream);
    if (index + context.runtime_->slot_releases_.size() >=
        context.groups_.size()) {
      auto& release = *context.slot_releases_[group.slot];
      release.consumed = group.consumed;
      release.previous.reset();
    }
  }
  context.runtime_->progress_.notify_all();
}

void WeightForwardContext::cancel_pending_copies() { impl_->cancel(); }

void WeightForwardContext::finish(bool success) {
  c10::DeviceGuard guard(impl_->runtime_->device_);
  impl_->finish(success);
}
WeightForwardContext::WeightForwardContext(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
WeightForwardContext::~WeightForwardContext() {
  try {
    finish(false);
  } catch (const std::exception& error) {
    LOG(ERROR) << "Failed to retire decoder weight context: " << error.what();
  }
}

void WeightStreamRuntime::close() {
  {
    std::lock_guard<std::mutex> lock(impl_->mutex_);
    if (impl_->closed_) {
      return;
    }
    impl_->closed_ = true;
  }
  c10::DeviceGuard guard(impl_->device_);
  impl_->_stop_loader();
  for (const auto& context : impl_->pending_) {
    context->finish(false);
    if (context->retired_) {
      context->retired_->synchronize();
    }
  }
  impl_->backend_->synchronize_copy();
  std::lock_guard<std::mutex> lock(impl_->mutex_);
  impl_->pending_.clear();
  impl_->slot_releases_.clear();
  impl_->layer_views_.clear();
  impl_->backend_->release_storage();
}
}  // namespace xllm
