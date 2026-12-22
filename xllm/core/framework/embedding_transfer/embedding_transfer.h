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

#pragma once

#include <torch/torch.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/common/types.h"
#include "core/framework/multimodal/embedding_span.h"
#include "core/util/hash_util.h"

namespace xllm {

// EPD push protocol: Prepare -> Accept -> Write -> Report -> Free.
// Prefill Master tracks readiness by `request_uid`, binds each receive session
// via `attach_id`, and sends `Free(attach_id, immediate)` once consumer release
// and in-flight Prepare/Accept calls finish.

inline constexpr int32_t kEmbeddingRpcTimeoutMs = 8'000;
// Must not be smaller than Mooncake AscendDirectTransport
// ASCEND_TRANSFER_TIMEOUT.
inline constexpr auto kEmbeddingTransportWriteTimeout =
    std::chrono::seconds(60);
inline constexpr auto kEmbeddingAcceptControlBound =
    std::chrono::milliseconds(2 * kEmbeddingRpcTimeoutMs);
inline constexpr auto kEmbeddingWriteSubmitMargin = std::chrono::seconds(14);
// Extra quarantine past `receive_timeout` when remote writes are unconfirmed.
inline constexpr auto kEmbeddingWriteQuarantineGuard =
    kEmbeddingAcceptControlBound + kEmbeddingTransportWriteTimeout +
    kEmbeddingWriteSubmitMargin;
inline constexpr auto kEmbeddingShutdownTimeout = std::chrono::seconds(30);
inline constexpr int32_t kEmbeddingShutdownRpcTimeoutMs = static_cast<int32_t>(
    std::chrono::duration_cast<std::chrono::milliseconds>(
        kEmbeddingShutdownTimeout + std::chrono::seconds(5))
        .count());

struct EmbeddingReceiveItem {
  uint32_t mm_item_index = 0;
  XXH3Key mm_hash;
  int64_t rows = 0;
};

struct EmbeddingReceiveSource {
  std::string endpoint;
  EmbeddingReceiveItem item;
};

class EncoderTrace;

struct EmbeddingReceiveRequest {
  // Null when all multimodal inputs are local; never empty when non-null.
  std::shared_ptr<const std::vector<EmbeddingReceiveSource>> sources;
  // Sorted, nonoverlapping prompt spans; absent when prefill waits for all
  // items.
  std::optional<std::vector<EmbeddingSpan>> spans;
  std::shared_ptr<EncoderTrace> trace;
};

inline bool has_remote_embeddings(const EmbeddingReceiveRequest& request) {
  return request.sources != nullptr;
}

std::optional<int64_t> embedding_nbytes(torch::IntArrayRef shape,
                                        torch::ScalarType dtype);

struct EmbeddingDeliveryIdentity {
  std::string request_uid;
  uint32_t mm_item_index = 0;
  XXH3Key mm_hash;
};

inline bool operator==(const EmbeddingDeliveryIdentity& left,
                       const EmbeddingDeliveryIdentity& right) {
  return left.request_uid == right.request_uid &&
         left.mm_item_index == right.mm_item_index &&
         left.mm_hash == right.mm_hash;
}

struct EmbeddingWriteTarget {
  uint32_t rank = 0;
  uint64_t address = 0;
  uint64_t length = 0;
  std::string endpoint;
  uint64_t source_offset = 0;
};

struct EmbeddingDeliveryPlan {
  EmbeddingDeliveryIdentity identity;
  std::string attach_id;
  std::string report_endpoint;
  // Ascending rank order; slices tile [0, source_nbytes) exactly once.
  std::vector<EmbeddingWriteTarget> targets;
  std::chrono::milliseconds remaining_budget{0};
};

// Values match proto::EmbeddingAcceptCode.
enum class EmbeddingAcceptCode : int32_t {
  ACCEPTED = 1,
  REJECTED = 2,  // Source never wrote the targets.
  UNKNOWN = 3    // Reply lost; writes may still occur.
};

struct EmbeddingDeliveryAcceptance {
  EmbeddingAcceptCode code = EmbeddingAcceptCode::REJECTED;
  std::string detail;
};

struct EmbeddingReceivePreparation {
  Status status;
  std::vector<EmbeddingWriteTarget> targets;
  // False when Prepare rejected before allocating, so Free can skip this rank.
  bool may_hold_allocation = true;
};

namespace proto {
class EncoderDeliveryTrace;
}

struct EmbeddingItemDelivery {
  EmbeddingDeliveryIdentity identity;
  std::string attach_id;
  bool ok = false;
  std::shared_ptr<proto::EncoderDeliveryTrace> trace;
};

// Caller keeps `source` alive until write completion.
struct EmbeddingWrite {
  const torch::Tensor* source = nullptr;
  EmbeddingWriteTarget target;
  std::chrono::steady_clock::time_point deadline{};
  std::shared_ptr<const std::atomic<bool>> cancelled;
};

// Completes each write once on the calling thread after releasing transport
// resources.
class EmbeddingTransfer {
 public:
  using WriteCompletion = std::function<void(size_t, bool)>;

  virtual ~EmbeddingTransfer() = default;
  virtual void write_batch(std::span<const EmbeddingWrite> writes,
                           const WriteCompletion& complete) = 0;
};

bool is_valid_embedding_receive_target(const EmbeddingWriteTarget& target,
                                       uint32_t rank);

bool is_valid_source_target(const EmbeddingWriteTarget& target,
                            uint64_t nbytes);

}  // namespace xllm
