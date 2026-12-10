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

#pragma once

#if defined(USE_MUSA)

#include <glog/logging.h>
#include <musa_runtime_api.h>
#include <torch/version.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "core/platform/shared_vmm_allocator.h"

#if defined(TORCH_VERSION_MAJOR) && defined(TORCH_VERSION_MINOR) && \
    defined(TORCH_VERSION_PATCH)
#define XLLM_TORCH_MUSA_VER_NUM                                     \
  (TORCH_VERSION_MAJOR * 10000 + TORCH_VERSION_MINOR * 100 +        \
   TORCH_VERSION_PATCH)
#else
#define XLLM_TORCH_MUSA_VER_NUM 20901
#endif

namespace xllm {

// Adapts to TorchMUSA MUSAAllocator vtable across 2.9.0 (MUSA 4.3.10),
// 2.9.1 (MUSA 5.1/5.3), and >= 2.10 (Torch 2.13 / MUSA 5.2).
// Capture allocation uses raw_alloc and raw_delete; raw_alloc_with_stream is
// part of the vtable and is not called by capture.
class VMMTorchAllocator final
    : public c10::musa::MUSACachingAllocator::MUSAAllocator {
 public:
  explicit VMMTorchAllocator(SharedVMMAllocator* vmm_allocator)
      : vmm_allocator_(vmm_allocator) {}

  ~VMMTorchAllocator() override = default;

  VMMTorchAllocator(const VMMTorchAllocator&) = delete;
  VMMTorchAllocator& operator=(const VMMTorchAllocator&) = delete;

  void* raw_alloc(size_t nbytes) override {
    void* ptr = vmm_allocator_->allocate(nbytes);
    total_allocated_ += nbytes;
    alloc_count_++;
    VLOG(10) << "VMMTorchAllocator::raw_alloc(" << nbytes << " bytes) -> "
             << ptr << ", total_allocated: " << total_allocated_
             << ", alloc_count: " << alloc_count_
             << ", current_offset: " << vmm_allocator_->current_offset()
             << ", high_water_mark: " << vmm_allocator_->high_water_mark();
    return ptr;
  }

  void* raw_alloc_with_stream(size_t nbytes, musaStream_t /*stream*/) override {
    void* ptr = vmm_allocator_->allocate(nbytes);
    total_allocated_ += nbytes;
    alloc_count_++;
    VLOG(10) << "VMMTorchAllocator::raw_alloc_with_stream(" << nbytes
             << " bytes) -> " << ptr
             << ", total_allocated: " << total_allocated_
             << ", alloc_count: " << alloc_count_
             << ", current_offset: " << vmm_allocator_->current_offset()
             << ", high_water_mark: " << vmm_allocator_->high_water_mark();
    return ptr;
  }

  void raw_delete(void* ptr) override {
    VLOG(10) << "VMMTorchAllocator::raw_delete(" << ptr << ")";
    vmm_allocator_->deallocate(ptr);
  }

  c10::DataPtr allocate(size_t /*n*/) override {
    LOG(FATAL) << "VMMTorchAllocator::allocate() called unexpectedly!";
  }

  void copy_data(void* /*dest*/,
                 const void* /*src*/,
                 std::size_t /*count*/) const override {
    LOG(FATAL) << "VMMTorchAllocator::copy_data() called unexpectedly!";
  }

  void init(int /*device_count*/) override {
    LOG(FATAL) << "VMMTorchAllocator::init() called unexpectedly!";
  }

  bool initialized() override {
    LOG(FATAL) << "VMMTorchAllocator::initialized() called unexpectedly!";
  }

  std::string name() override { return "VMMTorchAllocator"; }

  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
      c10::DeviceIndex /*device*/) override {
    LOG(FATAL) << "VMMTorchAllocator::getDeviceStats() called unexpectedly!";
  }

  void resetAccumulatedStats(c10::DeviceIndex /*device*/) override {
    LOG(FATAL)
        << "VMMTorchAllocator::resetAccumulatedStats() called unexpectedly!";
  }

  void resetPeakStats(c10::DeviceIndex /*device*/) override {
    LOG(FATAL) << "VMMTorchAllocator::resetPeakStats() called unexpectedly!";
  }

#if XLLM_TORCH_MUSA_VER_NUM >= 20901
  double getMemoryFraction(c10::DeviceIndex /*device*/) override {
    LOG(FATAL) << "VMMTorchAllocator::getMemoryFraction() called unexpectedly!";
  }
#endif

  void setMemoryFraction(double /*fraction*/,
                         c10::DeviceIndex /*device*/) override {
    LOG(FATAL) << "VMMTorchAllocator::setMemoryFraction() called unexpectedly!";
  }

#if XLLM_TORCH_MUSA_VER_NUM >= 20901
  void enable(bool /*value*/) override {
    LOG(FATAL) << "VMMTorchAllocator::enable() called unexpectedly!";
  }

  bool isEnabled() const override {
    LOG(FATAL) << "VMMTorchAllocator::isEnabled() called unexpectedly!";
  }
#endif

  void cacheInfo(c10::DeviceIndex /*device*/, size_t* /*largestBlock*/) override {
    LOG(FATAL) << "VMMTorchAllocator::cacheInfo() called unexpectedly!";
  }

  void* getBaseAllocation(void* /*ptr*/, size_t* /*size*/) override {
    LOG(FATAL) << "VMMTorchAllocator::getBaseAllocation() called unexpectedly!";
  }

  void recordStream(const c10::DataPtr& /*ptr*/,
                    c10::musa::MUSAStream /*stream*/) override {
    LOG(FATAL) << "VMMTorchAllocator::recordStream() called unexpectedly!";
  }

  c10::musa::MUSACachingAllocator::ShareableHandle shareIpcHandle(
      void* /*ptr*/) override {
    LOG(FATAL) << "VMMTorchAllocator::shareIpcHandle() is not supported";
    return {};
  }

  std::shared_ptr<void> getIpcDevPtr(std::string /*handle*/) override {
    LOG(FATAL) << "VMMTorchAllocator::getIpcDevPtr() is not supported";
    return nullptr;
  }

  void attachOutOfMemoryObserver(
      c10::musa::MUSACachingAllocator::OutOfMemoryObserver /*observer*/)
      override {
    LOG(FATAL) << "VMMTorchAllocator::attachOutOfMemoryObserver() called "
                  "unexpectedly!";
  }

  void attachAllocatorTraceTracker(
      c10::musa::MUSACachingAllocator::AllocatorTraceTracker /*tracker*/)
      override {
    LOG(FATAL) << "VMMTorchAllocator::attachAllocatorTraceTracker() called "
                  "unexpectedly!";
  }

  void enablePeerAccess(c10::DeviceIndex /*dev*/,
                        c10::DeviceIndex /*dev_to_access*/) override {
    LOG(FATAL) << "VMMTorchAllocator::enablePeerAccess() called unexpectedly!";
  }

  musaError_t memcpyAsync(void* /*dst*/,
                          int /*dstDevice*/,
                          const void* /*src*/,
                          int /*srcDevice*/,
                          size_t /*count*/,
                          musaStream_t /*stream*/,
                          bool /*p2p_enabled*/) override {
    LOG(FATAL) << "VMMTorchAllocator::memcpyAsync() called unexpectedly!";
  }

  c10::musa::MUSACachingAllocator::CheckpointDelta setCheckpointPoolState(
      c10::DeviceIndex /*device*/,
      std::shared_ptr<c10::musa::MUSACachingAllocator::AllocatorState> /*pps*/)
      override {
    LOG(FATAL)
        << "VMMTorchAllocator::setCheckpointPoolState() is not supported";
  }

  void beginAllocateToPool(
      c10::DeviceIndex /*device*/,
      c10::MempoolId_t /*mempool_id*/,
      std::function<bool(musaStream_t)> /*filter*/) override {
    LOG(FATAL)
        << "VMMTorchAllocator::beginAllocateToPool() called unexpectedly!";
  }

  void endAllocateToPool(c10::DeviceIndex /*device*/,
                         c10::MempoolId_t /*mempool_id*/) override {
    LOG(FATAL) << "VMMTorchAllocator::endAllocateToPool() called unexpectedly!";
  }

  void releasePool(c10::DeviceIndex /*device*/,
                   c10::MempoolId_t /*mempool_id*/) override {
    LOG(FATAL) << "VMMTorchAllocator::releasePool() called unexpectedly!";
  }

  std::shared_ptr<c10::musa::MUSACachingAllocator::AllocatorState>
  getCheckpointState(c10::DeviceIndex /*device*/,
                     c10::MempoolId_t /*id*/) override {
    LOG(FATAL)
        << "VMMTorchAllocator::getCheckpointState() called unexpectedly!";
  }

#if XLLM_TORCH_MUSA_VER_NUM >= 21000
  void emptyCache(c10::MempoolId_t /*mempool_id*/ = {0, 0}) override {
    LOG(FATAL) << "VMMTorchAllocator::emptyCache() called unexpectedly!";
  }

  std::vector<c10::musa::MUSACachingAllocator::StreamSegmentSize>
  getExpandableSegmentSizes(c10::DeviceIndex /*device*/) override {
    LOG(FATAL)
        << "VMMTorchAllocator::getExpandableSegmentSizes() called unexpectedly!";
    return {};
  }

  c10::musa::MUSACachingAllocator::SnapshotInfo snapshot(
      c10::MempoolId_t /*mempool_id*/ = {0, 0},
      bool /*include_traces*/ = true) override {
    LOG(FATAL) << "VMMTorchAllocator::snapshot() called unexpectedly!";
    return {};
  }

  void recordHistory(
      bool /*enabled*/,
      c10::musa::MUSACachingAllocator::CreateContextFn /*context_recorder*/,
      size_t /*alloc_trace_max_entries*/,
      c10::musa::MUSACachingAllocator::RecordContext /*when*/,
      bool /*clearHistory*/,
      const std::vector<std::string>& /*skip_actions*/) override {
    LOG(FATAL) << "VMMTorchAllocator::recordHistory() called unexpectedly!";
  }
#elif XLLM_TORCH_MUSA_VER_NUM >= 20901
  void emptyCache(c10::MempoolId_t /*mempool_id*/ = {0, 0}) override {
    LOG(FATAL) << "VMMTorchAllocator::emptyCache() called unexpectedly!";
  }

  c10::musa::MUSACachingAllocator::SnapshotInfo snapshot(
      c10::MempoolId_t /*mempool_id*/ = {0, 0}) override {
    LOG(FATAL) << "VMMTorchAllocator::snapshot() called unexpectedly!";
  }

  void recordHistory(
      bool /*enabled*/,
      c10::musa::MUSACachingAllocator::CreateContextFn /*context_recorder*/,
      size_t /*alloc_trace_max_entries*/,
      c10::musa::MUSACachingAllocator::RecordContext /*when*/,
      bool /*clearHistory*/) override {
    LOG(FATAL) << "VMMTorchAllocator::recordHistory() called unexpectedly!";
  }
#else
  void emptyCache() override {
    LOG(FATAL) << "VMMTorchAllocator::emptyCache() called unexpectedly!";
  }

  c10::musa::MUSACachingAllocator::SnapshotInfo snapshot() override {
    LOG(FATAL) << "VMMTorchAllocator::snapshot() called unexpectedly!";
  }

  void recordHistory(
      bool /*enabled*/,
      c10::musa::MUSACachingAllocator::CreateContextFn /*context_recorder*/,
      size_t /*alloc_trace_max_entries*/,
      c10::musa::MUSACachingAllocator::RecordContext /*when*/) override {
    LOG(FATAL) << "VMMTorchAllocator::recordHistory() called unexpectedly!";
  }
#endif

 private:
  SharedVMMAllocator* vmm_allocator_;
  size_t total_allocated_ = 0;
  size_t alloc_count_ = 0;
};

// Construct c10::musa::MemPool across TorchMUSA < 2.10 (raw MUSAAllocator*)
// and >= 2.10 (std::shared_ptr<MUSAAllocator>) without build-time patches.
inline std::unique_ptr<c10::musa::MemPool> make_musa_mempool(
    c10::musa::MUSACachingAllocator::MUSAAllocator* allocator,
    bool is_user_created = true) {
  if constexpr (std::is_constructible_v<
                    c10::musa::MemPool,
                    c10::musa::MUSACachingAllocator::MUSAAllocator*,
                    bool>) {
    return std::make_unique<c10::musa::MemPool>(allocator, is_user_created);
  } else {
    auto alloc_ptr =
        std::shared_ptr<c10::musa::MUSACachingAllocator::MUSAAllocator>(
            allocator, [](c10::musa::MUSACachingAllocator::MUSAAllocator*) {});
    return std::make_unique<c10::musa::MemPool>(std::move(alloc_ptr),
                                                is_user_created);
  }
}

#undef XLLM_TORCH_MUSA_VER_NUM

}  // namespace xllm

#endif  // USE_MUSA
