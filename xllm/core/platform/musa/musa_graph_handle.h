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

#include <c10/core/InferenceMode.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>
#include <torch_musa/csrc/core/MUSAStream.h>

// The installed native MUSAGraph header expects this stream alias.
namespace at::musa {
using c10::musa::MUSAStream;
}  // namespace at::musa

#include <torch_musa/csrc/aten/musa/MUSAGraph.h>

#ifdef __noinline__
#undef __noinline__
#endif

#include "core/platform/graph_pool_ref.h"
#include "core/platform/musa/musa_graph_profile_registry.h"
#include "core/platform/musa/musa_watchdog_capture_guard.h"

namespace xllm {

// All instances are owned through this exact type, never through a native
// MUSAGraph pointer (its destructor is not virtual).
class MusaGraphHandle final : public at::musa::MUSAGraph {
 public:
  MusaGraphHandle() = default;
  ~MusaGraphHandle() {
    MusaGraphProfileRegistry::get_instance().unregister_graph(this);
    abort_capture();
  }

  MusaGraphHandle(const MusaGraphHandle&) = delete;
  MusaGraphHandle& operator=(const MusaGraphHandle&) = delete;

  void capture_begin(c10::musa::MempoolId_t pool = {0, 0},
                     musaStreamCaptureMode mode = musaStreamCaptureModeGlobal,
                     bool owns_user_pool_ref = false) {
    c10::InferenceMode im_guard(/*enabled=*/true);
    if (!capture_guard_active_) {
      musa_capture_guard::enter_graph_capture();
      capture_guard_active_ = true;
    }
    try {
      at::musa::MUSAGraph::capture_begin(pool, mode);
    } catch (...) {
      release_capture_guard_noexcept();
      clear_generator_states_noexcept();
      (void)musaGetLastError();
      throw;
    }
    capture_started_ = true;
    if (owns_user_pool_ref) {
      pool_ref_.mark_captured();
    }
  }

  void capture_end() {
    c10::InferenceMode im_guard(/*enabled=*/true);
    class GuardReleaser final {
     public:
      explicit GuardReleaser(MusaGraphHandle* self) : self_(self) {}
      ~GuardReleaser() { self_->release_capture_guard_noexcept(); }

     private:
      MusaGraphHandle* self_;
    };
    GuardReleaser releaser(this);
    at::musa::MUSAGraph::capture_end();
    capture_started_ = false;
    MusaGraphProfileRegistry::get_instance().register_graph(
        this, [this]() { at::musa::MUSAGraph::reinstantiate_graph(); });
  }

  void replay() {
    c10::InferenceMode im_guard(/*enabled=*/true);
    at::musa::MUSAGraph::replay();
  }

  void abort_capture() noexcept {
    try {
      c10::InferenceMode im_guard(/*enabled=*/true);
      if (capture_started_) {
        musaStreamCaptureStatus status = musaStreamCaptureStatusNone;
        if (musaStreamIsCapturing(capture_stream_.stream(), &status) ==
                musaSuccess &&
            status != musaStreamCaptureStatusNone) {
          musaGraph_t aborted_graph = nullptr;
          (void)musaStreamEndCapture(capture_stream_.stream(), &aborted_graph);
          if (aborted_graph != nullptr) {
            (void)musaGraphDestroy(aborted_graph);
          }
          (void)musaGetLastError();
          c10::musa::MUSACachingAllocator::endAllocateToPool(capture_dev_,
                                                             mempool_id_);
          for (auto& kv : captured_generator_states_) {
            if (kv.first != nullptr) {
              try {
                kv.first->capture_epilogue();
              } catch (...) {
              }
            }
          }
        } else if (has_graph_ && !has_graph_exec_) {
          (void)musaGetLastError();
          for (auto& kv : captured_generator_states_) {
            if (kv.first != nullptr) {
              try {
                kv.first->capture_epilogue();
              } catch (...) {
              }
            }
          }
        }
        clear_generator_states_noexcept();
        capture_started_ = false;
      }
      release_capture_guard_noexcept();
      reset();
    } catch (...) {
      release_capture_guard_noexcept();
      clear_generator_states_noexcept();
      capture_started_ = false;
      (void)musaGetLastError();
    }
  }

  void reset() { reset_impl(); }

 private:
  template <typename AllocT = c10::musa::MUSACachingAllocator::MUSAAllocator>
  void reset_impl() {
    MusaGraphProfileRegistry::get_instance().unregister_graph(this);
    if constexpr (requires(AllocT* alloc,
                           c10::DeviceIndex dev,
                           c10::MempoolId_t id) {
                    alloc->getPoolUseCount(dev, id);
                  }) {
      pool_ref_.reset([this]() { at::musa::MUSAGraph::reset(); },
                      [this]() -> int64_t {
                        AllocT* alloc = c10::musa::MUSACachingAllocator::get();
                        return static_cast<int64_t>(
                            alloc->getPoolUseCount(capture_dev_, mempool_id_));
                      },
                      [this]() {
                        c10::musa::MUSACachingAllocator::releasePool(
                            capture_dev_, mempool_id_);
                      });
    } else {
      int64_t synthetic_count = 2;
      pool_ref_.reset(
          [this]() { at::musa::MUSAGraph::reset(); },
          [&synthetic_count]() -> int64_t { return synthetic_count; },
          [this, &synthetic_count]() {
            c10::musa::MUSACachingAllocator::releasePool(capture_dev_,
                                                         mempool_id_);
            --synthetic_count;
          });
    }
  }

  void clear_generator_states_noexcept() noexcept {
    for (auto& kv : captured_generator_states_) {
      if (kv.first != nullptr) {
        try {
          kv.first->unregister_graph(this);
        } catch (...) {
        }
      }
    }
    captured_generator_states_.clear();
  }

  void release_capture_guard_noexcept() noexcept {
    if (capture_guard_active_) {
      capture_guard_active_ = false;
      musa_capture_guard::exit_graph_capture();
    }
  }

  GraphPoolRef pool_ref_;
  bool capture_started_ = false;
  bool capture_guard_active_ = false;
};

}  // namespace xllm
