/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace xllm {

// One coherent scheduler-ledger observation. Sequence counts actual externally
// visible ledger mutations, including changes which later cancel out. A zero
// first_sequence means no changes since the caller's cursor; all timestamps
// belong to the producer's steady clock and must never be sent as wall time.
struct LoadChangeObservation {
  uint64_t first_sequence = 0;
  uint64_t last_sequence = 0;
  uint64_t first_change_ms = 0;
};

// Bounded timing provenance, not a second load/resource ledger. The owning
// scheduler ledger serializes record() and snapshot_since() with its mutex.
// Overflow drops old timing records but retains their sequence gap, so a slow
// observer cannot silently report only fast delivered changes as its
// denominator.
class LoadChangeHistory final {
 public:
  static constexpr size_t kCapacity = 256;

  // Called once after an actual public ledger mutation, before releasing the
  // ledger lock. A broken clock/sequence disables observation only; scheduling
  // and physical admission must never fail because instrumentation is unusable.
  void record(uint64_t now_ms) {
    if (!valid_ || now_ms == 0 || now_ms < last_change_ms_ ||
        sequence_ == std::numeric_limits<uint64_t>::max()) {
      valid_ = false;
      return;
    }
    timestamps_[sequence_ % kCapacity] = now_ms;
    ++sequence_;
    last_change_ms_ = now_ms;
  }

  // Non-destructive: separate readers cannot consume each other's evidence.
  // first_sequence above after_sequence+1 exposes overwritten history. A
  // cursor from another sequence domain is invalid, never an empty window.
  std::optional<LoadChangeObservation> snapshot_since(
      uint64_t after_sequence) const {
    if (!valid_ || after_sequence > sequence_) {
      return std::nullopt;
    }
    if (after_sequence == sequence_) {
      return LoadChangeObservation{0, sequence_, 0};
    }
    const uint64_t retained_begin =
        sequence_ > kCapacity ? sequence_ - kCapacity + 1 : 1;
    const uint64_t first = std::max(after_sequence + 1, retained_begin);
    return LoadChangeObservation{
        first, sequence_, timestamps_[(first - 1) % kCapacity]};
  }

 private:
  std::array<uint64_t, kCapacity> timestamps_{};
  uint64_t sequence_ = 0;
  uint64_t last_change_ms_ = 0;
  bool valid_ = true;
};

}  // namespace xllm
