/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#pragma once

#include <torch_musa/csrc/core/MUSAGuard.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

#include "core/platform/shared_vmm_allocator.h"
#include "core/platform/vmm_torch_allocator.h"

namespace xllm {

#ifdef TORCH_MUSA_HAS_REGISTERED_MEMPOOL
using MusaMemPool = c10::musa::RegisteredMemPool;
#else
using MusaMemPool = c10::musa::MemPool;
#endif

// Different logical pools share this physical arena across captures.
// Graph cache hits do not create a pool; every new capture calls create_pool().
class MusaVmmCapturePool final {
 public:
  struct Snapshot {
    size_t mapped_size = 0;
    size_t num_virtual_spaces = 0;
    size_t captures_created = 0;
  };

  explicit MusaVmmCapturePool(int32_t device_index, size_t reserve_size = 0)
      : device_index_(device_index),
        storage_(new PoolStorage, [device_index](PoolStorage* storage) {
          c10::musa::MUSAGuard guard(device_index);
          delete storage;
        }) {
    c10::musa::MUSAGuard guard(device_index_);
    storage_->physical.init(device_index_, reserve_size);
  }

  MusaVmmCapturePool(const MusaVmmCapturePool&) = delete;
  MusaVmmCapturePool& operator=(const MusaVmmCapturePool&) = delete;

  Snapshot snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return Snapshot{storage_->physical.mapped_size(),
                    storage_->physical.num_virtual_spaces(),
                    captures_created_};
  }

  void rollback(const Snapshot& snap) {
    std::lock_guard<std::mutex> lock(mutex_);
    c10::musa::MUSAGuard guard(device_index_);
    storage_->physical.rollback_capture(snap.mapped_size,
                                        snap.num_virtual_spaces);
    captures_created_ = snap.captures_created;
  }

  std::unique_ptr<MusaMemPool> create_pool() {
    std::lock_guard<std::mutex> lock(mutex_);
    c10::musa::MUSAGuard guard(device_index_);
    if (captures_created_ > 0) {
      storage_->physical.switch_to_new_virtual_space();
    }
#ifdef TORCH_MUSA_HAS_REGISTERED_MEMPOOL
    // Cached blocks and tensors may outlive both their graph and this executor.
    auto owner =
        std::shared_ptr<VMMTorchAllocator>(storage_, &storage_->adapter);
    auto pool = std::make_unique<MusaMemPool>(device_index_, std::move(owner));
#else
    auto pool = std::make_unique<MusaMemPool>(&storage_->adapter,
                                              /*is_user_created=*/true);
#endif
    ++captures_created_;
    return pool;
  }

  size_t mapped_size() const { return storage_->physical.mapped_size(); }
  size_t current_offset() const { return storage_->physical.current_offset(); }
  size_t high_water_mark() const {
    return storage_->physical.high_water_mark();
  }

 private:
  struct PoolStorage {
    SharedVMMAllocator physical;
    VMMTorchAllocator adapter{&physical};
  };

  const int32_t device_index_;
  std::shared_ptr<PoolStorage> storage_;
  size_t captures_created_ = 0;
  mutable std::mutex mutex_;
};

}  // namespace xllm
