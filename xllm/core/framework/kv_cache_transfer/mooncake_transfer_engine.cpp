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

#include "framework/kv_cache_transfer/mooncake_transfer_engine.h"

#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>

#include "absl/strings/str_join.h"
#include "common/metrics.h"
#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "framework/kv_cache_transfer/staged_read_plan.h"
#include "platform/platform.h"
#include "util/net.h"
#include "util/timer.h"

namespace xllm {

namespace {

bool refresh_remote_segment(TransferEngine& engine,
                            const std::string& remote_addr) {
#if defined(USE_NPU)
  // closeSegment() leaves cached metadata behind, and a restarted peer can
  // reuse its data address with a different ADXL endpoint.
  const auto metadata = engine.getMetadata();
  if (!metadata ||
      !metadata->getSegmentDescByName(remote_addr, /*force_update=*/true)) {
    LOG(ERROR) << "Failed to refresh Mooncake PD segment for " << remote_addr;
    return false;
  }
#endif
  return true;
}

std::vector<const mooncake::TransferMetadata::BufferDesc*> kv_memory_buffers(
    const std::vector<mooncake::TransferMetadata::BufferDesc>& registered) {
  std::vector<const mooncake::TransferMetadata::BufferDesc*> buffers;
  buffers.reserve(registered.size());
  for (const auto& buffer : registered) {
    if (buffer.name != kNonKvNpuLocation) {
      buffers.emplace_back(&buffer);
    }
  }
  return buffers;
}

}  // namespace

namespace mooncake_transfer_internal {

Status build_kv_transfer_requests(
    const std::vector<mooncake::TransferMetadata::BufferDesc>& local_registered,
    const std::vector<mooncake::TransferMetadata::BufferDesc>&
        remote_registered,
    const std::vector<ByteRegion>& regions,
    mooncake::TransferRequest::OpCode opcode,
    mooncake::SegmentHandle remote_handle,
    std::vector<mooncake::TransferRequest>* requests,
    uint64_t* total_bytes,
    mooncake_detail::ByteRegionBatches& batches) {
  // Manifest IDs count KV registrations in registration order. Some
  // transports resolve the KV wildcard before publishing the metadata.
  const auto local_buffers = kv_memory_buffers(local_registered);
  const auto remote_buffers = kv_memory_buffers(remote_registered);
  std::vector<TransferRequest> entries;
  entries.reserve(regions.size());
  uint64_t bytes = 0;
  for (const ByteRegion& region : regions) {
    if (region.local_buffer_id >= local_buffers.size() ||
        region.remote_buffer_id >= remote_buffers.size()) {
      return Status(
          StatusCode::INVALID_ARGUMENT,
          "MoonCake KV region buffer id out of range, local_id=" +
              std::to_string(region.local_buffer_id) +
              ", remote_id=" + std::to_string(region.remote_buffer_id) +
              ", local_count=" + std::to_string(local_buffers.size()) +
              ", remote_count=" + std::to_string(remote_buffers.size()));
    }
    if (region.length == 0) {
      return Status(StatusCode::INVALID_ARGUMENT,
                    "MoonCake region length must be positive");
    }

    const auto& local_buffer = *local_buffers[region.local_buffer_id];
    const auto& remote_buffer = *remote_buffers[region.remote_buffer_id];
    const uint64_t repeats = byte_region_repeats(region);
    for (uint64_t piece = 0; piece < repeats; ++piece) {
      if ((piece > 0 &&
           (piece > std::numeric_limits<uint64_t>::max() /
                        std::max<uint64_t>(region.local_stride, 1) ||
            piece > std::numeric_limits<uint64_t>::max() /
                        std::max<uint64_t>(region.remote_stride, 1))) ||
          piece * region.local_stride >
              std::numeric_limits<uint64_t>::max() - region.local_offset ||
          piece * region.remote_stride >
              std::numeric_limits<uint64_t>::max() - region.remote_offset) {
        return Status(StatusCode::INVALID_ARGUMENT,
                      "MoonCake strided byte region offset overflow");
      }
      const uint64_t local_off =
          region.local_offset + piece * region.local_stride;
      const uint64_t remote_off =
          region.remote_offset + piece * region.remote_stride;
      if (local_off > local_buffer.length ||
          region.length > local_buffer.length - local_off ||
          remote_off > remote_buffer.length ||
          region.length > remote_buffer.length - remote_off) {
        return Status(
            StatusCode::INVALID_ARGUMENT,
            "MoonCake byte region is outside registered KV memory, local_buf=" +
                std::to_string(region.local_buffer_id) +
                ", local_offset=" + std::to_string(local_off) +
                ", remote_buf=" + std::to_string(region.remote_buffer_id) +
                ", remote_offset=" + std::to_string(remote_off) +
                ", length=" + std::to_string(region.length));
      }
      if (region.length > std::numeric_limits<uint64_t>::max() - bytes) {
        return Status(StatusCode::INVALID_ARGUMENT,
                      "MoonCake transfer byte count overflow");
      }
      bytes += region.length;
      batches.add_region(local_buffer.name, remote_buffer.name);

      TransferRequest entry;
      entry.opcode = opcode;
      entry.length = region.length;
      entry.source = reinterpret_cast<void*>(
          reinterpret_cast<char*>(local_buffer.addr) + local_off);
      entry.target_id = remote_handle;
      entry.target_offset = remote_buffer.addr + remote_off;
      entry.advise_retry_cnt = 0;
      entries.emplace_back(std::move(entry));
    }
  }

  *requests = std::move(entries);
  *total_bytes = bytes;
  return Status();
}

}  // namespace mooncake_transfer_internal

namespace {

Status check_active_plan_requirement(
    const std::optional<ReshardPlanTemplate>& plan,
    CachePeerMode mode,
    bool require_outgoing_plan) {
  if (mode == CachePeerMode::ACTIVE && require_outgoing_plan &&
      (!plan.has_value() || plan->regions.empty())) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "active cache peer requires a non-empty plan");
  }
  return Status();
}

// Whether `local` links `peer` as a pure KV receiver: the local worker is
// cp1 while the peer runs context parallelism. link_sessions runs on the
// decode side and its peers are prefill workers, so this shape is a decode
// worker whose prefill runs CP -- KV bytes only flow peer->local and the
// reverse outgoing plan is empty by construction.
bool links_cp_peer_as_receiver(const ParallelCoordinates& local,
                               const ParallelCoordinates& peer) {
  return local.cp_size == 1 && peer.cp_size > 1;
}

bool close_remote_session(MooncakeTransferEngineCore* core,
                          uint64_t cluster_id) {
  proto::MooncakeTransferEngineService_Stub* stub =
      core->get_or_create_stub(cluster_id);
  if (stub == nullptr) {
    LOG(ERROR) << "create_rpc_channel failed for cluster_id=" << cluster_id;
    return false;
  }

  proto::SessionInfo session_info;
  session_info.set_addr(core->addr());
  proto::Status response;
  brpc::Controller cntl;
  stub->CloseSession(&cntl, &session_info, &response, nullptr);
  if (cntl.Failed() || !response.ok()) {
    LOG(ERROR) << "CloseSession failed, " << cntl.ErrorText();
    return false;
  }
  return true;
}

bool set_remote_cache_peer(MooncakeTransferEngineCore* core,
                           uint64_t cluster_id,
                           const WorkerCacheLayoutManifest& manifest,
                           proto::CachePeerMode mode,
                           const std::string& endpoint) {
  proto::MooncakeTransferEngineService_Stub* stub =
      core->get_or_create_stub(cluster_id);
  if (stub == nullptr) {
    LOG(ERROR) << "Create cache peer RPC channel failed for " << endpoint;
    return false;
  }

  proto::CachePeerRequest request;
  cache_layout_to_proto(manifest, request.mutable_destination_manifest());
  request.set_mode(mode);
  proto::Status response;
  brpc::Controller controller;
  stub->SetCachePeer(&controller, &request, &response, nullptr);
  if (controller.Failed() || !response.ok()) {
    LOG(ERROR) << "SetCachePeer failed for " << endpoint
               << ", rpc_error=" << controller.ErrorText()
               << ", peer_ok=" << response.ok();
    return false;
  }
  return true;
}

bool multiply_overflows(uint64_t lhs, uint64_t rhs) {
  return lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs;
}

enum class BatchRetirement {
  RETIRED,
  FAILED_RETIRED,
  UNSAFE,
};

constexpr std::chrono::seconds kBatchRetirementDeadline{30};
// Poll status before releasing the handle: with the paired SDK, freeBatchID
// on a busy batch transfers cleanup ownership and closes I/O admission. It is
// no longer a non-destructive way to check whether the batch is still busy.
constexpr std::chrono::microseconds kBatchRetirementPollMin{100};
constexpr std::chrono::microseconds kBatchRetirementPollMax{10000};

BatchRetirement wait_batch_and_free(TransferEngine* engine,
                                    BatchID batch_id,
                                    size_t task_count) {
  const auto started_at = std::chrono::steady_clock::now();
  std::chrono::microseconds poll_interval = kBatchRetirementPollMin;
  bool failed = false;
  bool unsafe = false;
  bool deadline_exceeded = false;
  while (true) {
    bool pending = false;
    for (size_t task_id = 0; task_id < task_count; ++task_id) {
      TransferStatus status{};
      const auto queried = engine->getTransferStatus(batch_id, task_id, status);
      if (!queried.ok() || status.s == TransferStatusEnum::TIMEOUT ||
          status.s == TransferStatusEnum::INVALID ||
          status.s == TransferStatusEnum::CANCELED) {
        unsafe = true;
      } else if (status.s == TransferStatusEnum::FAILED) {
        failed = true;
      } else if (status.s != TransferStatusEnum::COMPLETED) {
        pending = true;
      }
    }
    if (unsafe || !pending) break;
    deadline_exceeded = std::chrono::steady_clock::now() - started_at >=
                        kBatchRetirementDeadline;
    if (failed || deadline_exceeded) {
      unsafe = true;
      break;
    }
    std::this_thread::sleep_for(poll_interval);
    poll_interval = std::min(poll_interval * 2, kBatchRetirementPollMax);
  }

  const auto freed = engine->freeBatchID(batch_id);
  if (!freed.ok() && !freed.IsBatchCleanupDeferred()) {
    LOG(ERROR) << "Mooncake batch cleanup failed, batch=" << batch_id
               << ", cleanup=" << freed.ToString();
    return BatchRetirement::UNSAFE;
  }
  if (unsafe) {
    if (deadline_exceeded) {
      LOG(ERROR) << "Mooncake batch retirement deadline exceeded, batch="
                 << batch_id << ", cleanup=" << freed.ToString();
    } else {
      LOG(WARNING) << "Mooncake batch retirement unconfirmed, batch="
                   << batch_id << ", cleanup=" << freed.ToString();
    }
    // Freeing the batch handle is not evidence that a timed-out task stopped
    // touching its buffers. The caller's reservation covers the whole batch.
    return BatchRetirement::UNSAFE;
  }
  // All tasks reported COMPLETED on the success path. The SDK can still defer
  // descriptor reclamation while a completion callback holds a metadata pin.
  // On failure, require synchronous cleanup as well as terminal statuses.
  if (failed) {
    return freed.ok() ? BatchRetirement::FAILED_RETIRED
                      : BatchRetirement::UNSAFE;
  }
  return BatchRetirement::RETIRED;
}

}  // namespace

void mooncake_detail::ByteRegionBatches::add_region(
    std::string_view local_location,
    std::string_view remote_location) {
  if (separate_placements_) {
    const std::pair<bool, bool> placement{local_location == kHostLocation,
                                          remote_location == kHostLocation};
    if (size_ > 0 && placement != previous_placement_) {
      boundaries_.emplace_back(size_);
    }
    previous_placement_ = placement;
  }
  ++size_;
}

std::optional<std::pair<size_t, size_t>>
mooncake_detail::ByteRegionBatches::next() {
  if (begin_ == size_) {
    return std::nullopt;
  }
  constexpr size_t kMaxRegionsPerBatch = 4096;
  size_t end = begin_ + std::min(kMaxRegionsPerBatch, size_ - begin_);
  if (boundary_ < boundaries_.size() && boundaries_[boundary_] <= end) {
    end = boundaries_[boundary_++];
  }
  return std::pair{std::exchange(begin_, end), end};
}

// ============================================================================
// MooncakeTransferEngineCore (Singleton)
// ============================================================================

MooncakeTransferEngineCore::~MooncakeTransferEngineCore() { shutdown(); }

void MooncakeTransferEngineCore::shutdown() {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  bool stop_server = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_server = initialized_;
  }
  if (stop_server) {
    // Session RPC handlers acquire mutex_. Let them finish before taking it
    // to clear shared state; holding it across Join would deadlock.
    server_.Stop(0);
    server_.Join();
  }
  std::lock_guard<std::mutex> lock(mutex_);
  server_.ClearServices();
  service_.reset();
  for (auto& pair : stub_map_) {
    if (pair.second != nullptr) {
      delete pair.second->channel();
      delete pair.second;
    }
  }
  stub_map_.clear();
  handles_.clear();
  cache_peer_links_.clear();
  local_cache_layout_.reset();
  engine_.reset();
  registered_host_caches_.clear();
  registered_embedding_storage_.clear();
  initialized_ = false;
}

void MooncakeTransferEngineCore::retain_registered_host_cache(
    torch::Tensor tensor) {
  std::lock_guard<std::mutex> lock(mutex_);
  registered_host_caches_.emplace_back(std::move(tensor));
}

void MooncakeTransferEngineCore::retain_registered_embedding_storage(
    torch::Tensor tensor) {
  std::lock_guard<std::mutex> lock(mutex_);
  registered_embedding_storage_.emplace_back(std::move(tensor));
}

bool MooncakeTransferEngineCore::initialize(uint16_t listen_port,
                                            const torch::Device& device) {
  std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
  std::lock_guard<std::mutex> lock(mutex_);

  if (initialized_) {
    LOG(INFO) << "MooncakeTransferEngineCore already initialized, reusing";
    return true;
  }

  listen_port_ = listen_port;
  host_ip_ = net::get_local_ip_addr();

  const char* tcp_protocol = std::getenv("MC_TCP_PROTO");
  if (tcp_protocol != nullptr && std::string(tcp_protocol) == "1") {
    LOG(ERROR) << "MC_TCP_PROTO=1 does not provide the remote visibility "
                  "semantics required by KV cache transfer.";
    return false;
  }

  engine_ = std::make_unique<TransferEngine>(true);

  Device dev(device);
  dev.set_device();
  dev.init_device_context();

  std::string hostname = host_ip_ + ":" + std::to_string(listen_port_);

  if (engine_->init("P2PHANDSHAKE", hostname, "", 0)) {
    LOG(ERROR) << "engine init failed, hostname=" << hostname;
    return false;
  }

  LOG(INFO) << "[Mooncake][PDTransferEngine] transfer engine init success, "
            << "handshake_endpoint=" << hostname;

  service_ = std::make_shared<MooncakeTransferEngineService>();
  if (server_.AddService(service_.get(), brpc::SERVER_DOESNT_OWN_SERVICE) !=
      0) {
    LOG(ERROR) << "Failed to add service to server";
    return false;
  }

  brpc::ServerOptions options;
  if (Platform::supports_hetero_pd_pull()) {
    options.num_threads = 8;
  }
  if (server_.Start(listen_port_, &options) != 0) {
    LOG(ERROR) << "Fail to start Brpc rpc server on port " << listen_port_;
    return false;
  }

  rpc_port_ = engine_->getRpcPort();
  addr_ = host_ip_ + ":" + std::to_string(rpc_port_);

  initialized_ = true;
  LOG(INFO) << "[Mooncake][PDTransferEngine] ready, handshake_endpoint="
            << hostname << ", data_endpoint=" << addr_;

  return true;
}

bool MooncakeTransferEngineCore::open_session(const uint64_t cluster_id,
                                              const std::string& remote_addr,
                                              bool increment_existing) {
  std::lock_guard<std::mutex> lock(mutex_);

  if (engine_ == nullptr) {
    LOG(ERROR) << "Mooncake engine is not initialized.";
    return false;
  }
  LOG(INFO) << "open_session, cluster_id=" << cluster_id
            << ", remote_addr=" << remote_addr;

  auto it = handles_.find(remote_addr);
  if (it != handles_.end()) {
    if (!increment_existing) {
      LOG(INFO) << "Session already exists for " << remote_addr;
      return true;
    }
    // Reuse the existing session until the last caller releases it.
    it->second.ref_count++;
    LOG(INFO) << "Reusing existing session for " << remote_addr
              << ", ref_count=" << it->second.ref_count;
    return true;
  }

  if (cluster_id != 0) {
    proto::MooncakeTransferEngineService_Stub* stub =
        get_or_create_stub_locked(cluster_id);
    if (stub == nullptr) {
      LOG(ERROR) << "create_rpc_channel failed";
      return false;
    }

    proto::SessionInfo request;
    request.set_addr(addr_);
    proto::Status response;
    brpc::Controller cntl;
    stub->OpenSession(&cntl, &request, &response, nullptr);
    if (cntl.Failed() || !response.ok()) {
      LOG(ERROR) << "OpenSession failed, rpc_error=" << cntl.ErrorText()
                 << ", peer_ok=" << response.ok();
      return false;
    }

    LOG(INFO) << "OpenSession RPC to " << remote_addr
              << ", local_addr=" << addr_;
  }

  return acquire_session_locked(remote_addr);
}

bool MooncakeTransferEngineCore::acquire_session_locked(
    const std::string& remote_addr) {
  if (engine_ == nullptr) {
    LOG(ERROR) << "Mooncake engine is not initialized.";
    return false;
  }
  if (!refresh_remote_segment(*engine_, remote_addr)) {
    return false;
  }
  auto it = handles_.find(remote_addr);
  if (it != handles_.end()) {
    ++it->second.ref_count;
    return true;
  }
  const Transport::SegmentHandle handle = engine_->openSegment(remote_addr);
  if (handle == static_cast<Transport::SegmentHandle>(-1)) {
    LOG(ERROR) << "Fail to connect to " << remote_addr;
    return false;
  }
  handles_[remote_addr] = SessionInfo{handle, 1};
  return true;
}

void MooncakeTransferEngineCore::release_session_locked(
    const std::string& remote_addr) {
  auto it = handles_.find(remote_addr);
  if (it == handles_.end()) {
    return;
  }
  --it->second.ref_count;
  if (it->second.ref_count > 0) {
    return;
  }
  if (engine_ != nullptr &&
      it->second.handle != static_cast<SegmentHandle>(-1)) {
    engine_->closeSegment(it->second.handle);
  }
  handles_.erase(it);
}

bool MooncakeTransferEngineCore::close_session(const uint64_t cluster_id,
                                               const std::string& remote_addr) {
  std::unique_lock<std::mutex> lock(mutex_);

  if (engine_ == nullptr) {
    return true;
  }
  LOG(INFO) << "close_session, cluster_id=" << cluster_id
            << ", remote_addr=" << remote_addr;

  auto it = handles_.find(remote_addr);
  if (cluster_id != 0) {
    if (it != handles_.end()) {
      it->second.ref_count--;
      LOG(INFO) << "Decremented ref_count for " << remote_addr
                << ", ref_count=" << it->second.ref_count;
      if (it->second.ref_count > 0) {
        return true;
      }
      Transport::SegmentHandle handle = it->second.handle;
      if (handle != static_cast<Transport::SegmentHandle>(-1)) {
        engine_->closeSegment(handle);
      }
      handles_.erase(it);
    }
    // close_remote_session() obtains the core mutex through
    // get_or_create_stub(). Release it after updating local state to avoid
    // recursively locking the same non-recursive mutex.
    lock.unlock();
    return close_remote_session(this, cluster_id);
  }

  if (it == handles_.end()) {
    return true;
  }

  it->second.ref_count--;
  LOG(INFO) << "Decremented ref_count for " << remote_addr
            << ", ref_count=" << it->second.ref_count;

  if (it->second.ref_count > 0) {
    return true;
  }

  SegmentHandle handle = it->second.handle;
  if (handle != static_cast<SegmentHandle>(-1)) {
    engine_->closeSegment(handle);
  }
  handles_.erase(it);

  LOG(INFO) << "Closed session for " << remote_addr;

  return true;
}

SegmentHandle MooncakeTransferEngineCore::get_handle(
    const std::string& remote_addr) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = handles_.find(remote_addr);
  if (it == handles_.end()) {
    return static_cast<SegmentHandle>(-1);
  }
  return it->second.handle;
}

Status MooncakeTransferEngineCore::set_local_cache_layout(
    const WorkerCacheLayoutManifest& manifest) {
  const Status status = validate_worker_cache_layout(manifest);
  if (!status.ok()) {
    return status;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!cache_peer_links_.empty()) {
    return Status(StatusCode::UNAVAILABLE,
                  "cache layout cannot change while cache peers are linked");
  }
  if (local_cache_layout_.has_value() &&
      local_cache_layout_->incarnation_id == manifest.incarnation_id &&
      manifest.layout_generation <= local_cache_layout_->layout_generation) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "cache layout generation must increase monotonically");
  }
  local_cache_layout_ = manifest;
  return Status();
}

std::optional<WorkerCacheLayoutManifest>
MooncakeTransferEngineCore::local_cache_layout() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return local_cache_layout_;
}

Status MooncakeTransferEngineCore::set_cache_peer(
    const WorkerCacheLayoutManifest& peer_manifest,
    CachePeerMode mode,
    bool require_outgoing_plan) {
  const Status manifest_status = validate_worker_cache_layout(peer_manifest);
  if (!manifest_status.ok()) {
    return manifest_status;
  }

  std::optional<WorkerCacheLayoutManifest> local_manifest;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto existing = cache_peer_links_.find(peer_manifest.addr);
    const bool identity_matches =
        existing != cache_peer_links_.end() &&
        existing->second.destination_incarnation ==
            peer_manifest.incarnation_id &&
        existing->second.destination_layout_generation ==
            peer_manifest.layout_generation;
    if (mode == CachePeerMode::ABSENT) {
      if (!identity_matches) {
        return Status();
      }
      if (existing->second.holds_session) {
        release_session_locked(peer_manifest.addr);
      }
      cache_peer_links_.erase(existing);
      return Status();
    }
    if (identity_matches) {
      if (existing->second.mode == mode) {
        return check_active_plan_requirement(
            existing->second.plan, mode, require_outgoing_plan);
      }
      return Status(StatusCode::INVALID_ARGUMENT,
                    "cache peer mode change requires unlink");
    }
    if (existing != cache_peer_links_.end() &&
        existing->second.destination_incarnation ==
            peer_manifest.incarnation_id &&
        peer_manifest.layout_generation <
            existing->second.destination_layout_generation) {
      return Status(StatusCode::INVALID_ARGUMENT,
                    "peer cache layout generation is stale");
    }
    local_manifest = local_cache_layout_;
  }
  if (!local_manifest.has_value()) {
    return Status(StatusCode::UNAVAILABLE,
                  "local cache layout is not registered");
  }

  std::optional<ReshardPlanTemplate> plan;
  if (mode == CachePeerMode::ACTIVE) {
    ReshardPlanTemplate active_plan;
    if (links_cp_peer_as_receiver(local_manifest->coordinates,
                                  peer_manifest.coordinates)) {
      // This branch bypasses build_outgoing_plan, so the instance-identity
      // half of validate_compatibility must run here: a cp1 decode worker
      // may only receive from a CP prefill peer of the same instance
      // layout. Only the partition-pair direction rule stays relaxed.
      std::vector<std::string> mismatched_fields;
      if (!same_instance_layout(
              *local_manifest, peer_manifest, &mismatched_fields)) {
        return Status(StatusCode::INVALID_ARGUMENT,
                      "cp1 receiver cache peer is layout-incompatible: "
                      "mismatched " +
                          absl::StrJoin(mismatched_fields, ", "));
      }
      // The reverse direction never carries bytes, so keep an empty plan
      // instead of extending the planner: supports_partition_layout only
      // collapses a CP source into a cp1 destination, and fabricating
      // reverse regions would aim real bytes at a prefill. Endpoint
      // identity lives in the CachePeerLink fields, not in this plan.
    } else {
      const Status plan_status =
          ReshardPlanner().build_outgoing_plan(*local_manifest,
                                               peer_manifest,
                                               &active_plan,
                                               /*include_replicas=*/true,
                                               declared_cp_index_write_mode());
      if (!plan_status.ok()) {
        return plan_status;
      }
    }
    plan = std::move(active_plan);
  }
  const Status requirement_status =
      check_active_plan_requirement(plan, mode, require_outgoing_plan);
  if (!requirement_status.ok()) {
    return requirement_status;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  if (!local_cache_layout_.has_value() ||
      local_cache_layout_->incarnation_id != local_manifest->incarnation_id ||
      local_cache_layout_->layout_generation !=
          local_manifest->layout_generation) {
    return Status(StatusCode::UNAVAILABLE,
                  "local cache layout changed during plan construction");
  }

  const auto existing = cache_peer_links_.find(peer_manifest.addr);
  if (existing != cache_peer_links_.end() &&
      existing->second.destination_incarnation ==
          peer_manifest.incarnation_id &&
      existing->second.destination_layout_generation ==
          peer_manifest.layout_generation) {
    if (existing->second.mode == mode) {
      return check_active_plan_requirement(
          existing->second.plan, mode, require_outgoing_plan);
    }
    return Status(StatusCode::INVALID_ARGUMENT,
                  "cache peer mode change requires unlink");
  }
  if (existing != cache_peer_links_.end() &&
      existing->second.destination_incarnation ==
          peer_manifest.incarnation_id &&
      peer_manifest.layout_generation <
          existing->second.destination_layout_generation) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "peer cache layout generation is stale");
  }

  const bool holds_session = mode == CachePeerMode::ACTIVE;
  if (holds_session && !acquire_session_locked(peer_manifest.addr)) {
    return Status(StatusCode::UNAVAILABLE,
                  "failed to open cache peer data session");
  }

  CachePeerLink link;
  link.destination_incarnation = peer_manifest.incarnation_id;
  link.destination_layout_generation = peer_manifest.layout_generation;
  link.mode = mode;
  link.plan = std::move(plan);
  link.holds_session = holds_session;
  if (existing != cache_peer_links_.end() && existing->second.holds_session) {
    release_session_locked(peer_manifest.addr);
  }
  cache_peer_links_[peer_manifest.addr] = std::move(link);
  return Status();
}

bool MooncakeTransferEngineCore::has_outgoing_plan(
    const std::string& remote_addr,
    CacheNamespace cache_namespace) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto link_it = cache_peer_links_.find(remote_addr);
  if (link_it == cache_peer_links_.end() || !link_it->second.plan.has_value()) {
    return false;
  }
  return std::any_of(link_it->second.plan->regions.begin(),
                     link_it->second.plan->regions.end(),
                     [cache_namespace](const StridedRegionTemplate& region) {
                       return region.cache_namespace == cache_namespace;
                     });
}

bool MooncakeTransferEngineCore::has_reshard_plan(
    const std::string& remote_addr) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return cache_peer_links_.find(remote_addr) != cache_peer_links_.end();
}

Status MooncakeTransferEngineCore::bind_outgoing_regions(
    const std::string& remote_addr,
    const std::vector<KVTransferMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) const {
  std::optional<ReshardPlanTemplate> plan;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto link_it = cache_peer_links_.find(remote_addr);
    if (link_it == cache_peer_links_.end()) {
      return Status(StatusCode::UNAVAILABLE,
                    "cache peer not negotiated: " + remote_addr);
    }
    if (link_it->second.mode == CachePeerMode::PLAN_ONLY) {
      regions->clear();
      return Status();
    }
    plan = link_it->second.plan;
  }
  if (!plan.has_value()) {
    return Status(StatusCode::UNAVAILABLE,
                  "active cache peer has no reshard plan");
  }
  RequestRegionBinder binder;
  return binder.bind(*plan, mappings, cache_namespace, layer_id, regions);
}

Status MooncakeTransferEngineCore::bind_outgoing_regions_explicit(
    const std::string& remote_addr,
    const std::vector<ExplicitResourceMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) const {
  std::optional<ReshardPlanTemplate> plan;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto link_it = cache_peer_links_.find(remote_addr);
    if (link_it == cache_peer_links_.end()) {
      return Status(StatusCode::UNAVAILABLE,
                    "cache peer not negotiated: " + remote_addr);
    }
    if (link_it->second.mode == CachePeerMode::PLAN_ONLY) {
      regions->clear();
      return Status();
    }
    plan = link_it->second.plan;
  }
  if (!plan.has_value()) {
    return Status(StatusCode::UNAVAILABLE,
                  "active cache peer has no reshard plan");
  }
  RequestRegionBinder binder;
  return binder.bind_explicit(
      *plan, mappings, cache_namespace, layer_id, regions);
}

proto::MooncakeTransferEngineService_Stub*
MooncakeTransferEngineCore::get_or_create_stub(uint64_t cluster_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  return get_or_create_stub_locked(cluster_id);
}

proto::MooncakeTransferEngineService_Stub*
MooncakeTransferEngineCore::get_or_create_stub_locked(uint64_t cluster_id) {
  auto it = stub_map_.find(cluster_id);
  if (it == stub_map_.end()) {
    auto [remote_ip, remote_port] = net::convert_uint64_to_ip_port(cluster_id);
    std::string remote_addr = remote_ip + ":" + std::to_string(remote_port);

    brpc::Channel* channel = new brpc::Channel();
    brpc::ChannelOptions options;
    options.timeout_ms = -1;
    std::string load_balancer = "";
    if (channel->Init(remote_addr.c_str(), load_balancer.c_str(), &options) !=
        0) {
      LOG(ERROR) << "Fail to initialize channel for " << remote_addr;
      delete channel;
      return nullptr;
    }

    proto::MooncakeTransferEngineService_Stub* stub =
        new proto::MooncakeTransferEngineService_Stub(channel);
    stub_map_[cluster_id] = stub;
    return stub;
  }

  return it->second;
}

// ============================================================================
// MooncakeTransferEngine
// ============================================================================

MooncakeTransferEngine::MooncakeTransferEngine(const uint16_t listen_port,
                                               const torch::Device& device)
    : listen_port_(listen_port),
      device_(device),
      core_(MooncakeTransferEngineCore::get_instance()) {}

std::string MooncakeTransferEngine::initialize() {
  if (!core_.initialize(listen_port_, device_)) {
    LOG(ERROR) << "Failed to initialize MooncakeTransferEngineCore";
    return "";
  }
  return core_.addr();
}

bool MooncakeTransferEngine::register_memory(
    std::vector<void*> addrs,
    std::vector<size_t> lens,
    std::vector<uint64_t> buf_bytes,
    std::unordered_map<void*, torch::Tensor> host_caches) {
  if (addrs.size() != lens.size() || addrs.size() != buf_bytes.size()) {
    LOG(ERROR) << "register_memory input size mismatch, addrs=" << addrs.size()
               << ", lens=" << lens.size()
               << ", buf_bytes=" << buf_bytes.size();
    return false;
  }

  TransferEngine* engine = core_.engine();
  if (engine == nullptr) {
    LOG(ERROR) << "Cannot register memory without a Mooncake engine.";
    return false;
  }
  for (size_t i = 0; i < addrs.size(); ++i) {
    const auto host = host_caches.find(addrs[i]);
    int32_t ret = engine->registerLocalMemory(
        addrs[i],
        lens[i],
        host == host_caches.end()
            ? kWildcardLocation
            : mooncake_detail::ByteRegionBatches::kHostLocation,
        true,
        true);
    if (ret != 0) {
      LOG(ERROR) << "registerLocalMemory failed, buf_id=" << i
                 << ", addr=" << addrs[i] << ", len=" << lens[i]
                 << ", ret=" << ret;
      return false;
    }
    if (host != host_caches.end()) {
      core_.retain_registered_host_cache(std::move(host->second));
    }
  }

  buf_bytes_.insert(buf_bytes_.end(), buf_bytes.begin(), buf_bytes.end());
  LOG(INFO) << "register_memory success, total_buf_num=" << buf_bytes_.size();

  return true;
}

proto::MooncakeTransferEngineService_Stub*
MooncakeTransferEngine::create_rpc_channel(uint64_t cluster_id) {
  return core_.get_or_create_stub(cluster_id);
}

bool MooncakeTransferEngine::fetch_cache_layout(
    uint64_t cluster_id,
    const std::string& remote_addr,
    WorkerCacheLayoutManifest* manifest) {
  proto::MooncakeTransferEngineService_Stub* stub =
      create_rpc_channel(cluster_id);
  if (stub == nullptr) {
    LOG(ERROR) << "Failed to create cache layout RPC channel, cluster_id="
               << cluster_id;
    return false;
  }
  proto::Empty request;
  proto::WorkerCacheLayoutManifest response;
  brpc::Controller controller;
  stub->GetCacheLayoutManifest(&controller, &request, &response, nullptr);
  if (controller.Failed()) {
    LOG(ERROR) << "GetCacheLayoutManifest failed: " << controller.ErrorText();
    return false;
  }
  const Status status = cache_layout_from_proto(response, manifest);
  if (!status.ok()) {
    LOG(ERROR) << "Invalid remote cache layout from " << remote_addr << ": "
               << status.message();
    return false;
  }
  if (manifest->addr != remote_addr || manifest->cluster_id != cluster_id) {
    LOG(ERROR) << "Remote cache layout endpoint mismatch, expected="
               << cluster_id << "/" << remote_addr
               << ", manifest=" << manifest->cluster_id << "/"
               << manifest->addr;
    return false;
  }
  return true;
}

bool MooncakeTransferEngine::set_remote_peer(
    uint64_t cluster_id,
    const std::string& remote_addr,
    const WorkerCacheLayoutManifest& manifest,
    CachePeerMode mode) {
  proto::CachePeerMode proto_mode = proto::CACHE_PEER_MODE_ABSENT;
  if (mode == CachePeerMode::ACTIVE) {
    proto_mode = proto::CACHE_PEER_MODE_ACTIVE;
  } else if (mode == CachePeerMode::PLAN_ONLY) {
    proto_mode = proto::CACHE_PEER_MODE_PLAN_ONLY;
  }
  return set_remote_cache_peer(
      &core_, cluster_id, manifest, proto_mode, remote_addr);
}

bool MooncakeTransferEngine::set_local_peer(
    const WorkerCacheLayoutManifest& manifest,
    CachePeerMode mode) {
  // ACTIVE is selected by the incoming plan. A replicated KV receiver may
  // have no outgoing regions, but still needs a data session for reads.
  const Status status =
      core_.set_cache_peer(manifest, mode, /*require_outgoing_plan=*/false);
  if (!status.ok()) {
    // link_sessions only sees this bool and its rollback loop is silent,
    // so the rejection reason must be logged here to be diagnosable.
    LOG(ERROR) << "Set local cache peer failed for " << manifest.addr << ": "
               << status.message();
    return false;
  }
  return true;
}

bool MooncakeTransferEngine::open_session(const uint64_t cluster_id,
                                          const std::string& remote_addr) {
  if (!core_.open_session(cluster_id, remote_addr)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(session_mutex_);
  ++session_ref_counts_[remote_addr];
  return true;
}

bool MooncakeTransferEngine::close_session(const uint64_t cluster_id,
                                           const std::string& remote_addr) {
  std::optional<LocalCachePeer> cache_peer;
  {
    std::lock_guard<std::mutex> lock(session_mutex_);
    const auto peer_it = cache_peers_.find(remote_addr);
    if (peer_it != cache_peers_.end()) {
      cache_peer = peer_it->second;
    }
  }
  if (cache_peer.has_value()) {
    const bool remote_closed = set_remote_peer(cluster_id,
                                               remote_addr,
                                               cache_peer->local_manifest,
                                               CachePeerMode::ABSENT);
    if (!set_local_peer(cache_peer->remote_manifest, CachePeerMode::ABSENT)) {
      LOG(ERROR) << "Local cache peer cleanup failed for " << remote_addr;
      return false;
    }
    std::lock_guard<std::mutex> lock(session_mutex_);
    cache_peers_.erase(remote_addr);
    return remote_closed;
  }

  {
    std::lock_guard<std::mutex> lock(session_mutex_);
    const auto it = session_ref_counts_.find(remote_addr);
    if (it == session_ref_counts_.end()) {
      return true;
    }
    if (--it->second == 0) {
      session_ref_counts_.erase(it);
    }
  }
  if (core_.close_session(cluster_id, remote_addr)) {
    return true;
  }
  std::lock_guard<std::mutex> lock(session_mutex_);
  ++session_ref_counts_[remote_addr];
  return false;
}

bool MooncakeTransferEngine::link_sessions(
    const std::vector<uint64_t>& cluster_ids,
    const std::vector<std::string>& remote_addrs) {
  if (cluster_ids.size() != remote_addrs.size() || cluster_ids.empty()) {
    LOG(ERROR) << "MoonCake link session endpoint sizes are invalid.";
    return false;
  }

  const std::optional<WorkerCacheLayoutManifest> local_manifest =
      core_.local_cache_layout();
  if (!local_manifest.has_value()) {
    LOG(ERROR) << "Local cache layout must be registered before linking.";
    return false;
  }

  std::vector<WorkerCacheLayoutManifest> remote_manifests;
  remote_manifests.reserve(cluster_ids.size());
  for (size_t index = 0; index < cluster_ids.size(); ++index) {
    WorkerCacheLayoutManifest remote_manifest;
    if (!fetch_cache_layout(
            cluster_ids[index], remote_addrs[index], &remote_manifest)) {
      return false;
    }
    remote_manifests.emplace_back(std::move(remote_manifest));
  }

  ReshardPlanner planner;
  std::vector<size_t> selected_indices;
  const Status selection = planner.select_sources(
      remote_manifests, *local_manifest, &selected_indices);
  if (!selection.ok()) {
    LOG(ERROR) << "Remote cache layouts cannot cover local destination: "
               << selection.message();
    return false;
  }

  const std::unordered_set<size_t> selected_set(selected_indices.begin(),
                                                selected_indices.end());
  std::vector<std::shared_ptr<const ReshardPlanTemplate>> incoming_plans(
      remote_manifests.size());
  if (Platform::supports_hetero_pd_pull()) {
    for (size_t index : selected_indices) {
      ReshardPlanTemplate incoming_plan;
      const Status plan_status =
          planner.build_outgoing_plan(remote_manifests[index],
                                      *local_manifest,
                                      &incoming_plan,
                                      /*include_replicas=*/true);
      if (!plan_status.ok()) {
        LOG(ERROR) << "Failed to build incoming cache transfer plan from "
                   << remote_addrs[index] << ": " << plan_status.message();
        return false;
      }
      incoming_plans[index] =
          std::make_shared<ReshardPlanTemplate>(std::move(incoming_plan));
    }
  }
  bool linked = true;
  for (size_t index = 0; index < remote_manifests.size(); ++index) {
    const bool active = selected_set.find(index) != selected_set.end();
    const CachePeerMode mode =
        active ? CachePeerMode::ACTIVE : CachePeerMode::PLAN_ONLY;
    if (!set_remote_peer(
            cluster_ids[index], remote_addrs[index], *local_manifest, mode)) {
      linked = false;
      break;
    }
    if (!set_local_peer(remote_manifests[index], mode)) {
      linked = false;
      break;
    }
  }

  if (!linked) {
    // A failed RPC response may still have published state on the source.
    for (size_t index = 0; index < remote_manifests.size(); ++index) {
      if (!set_remote_peer(cluster_ids[index],
                           remote_addrs[index],
                           *local_manifest,
                           CachePeerMode::ABSENT)) {
        LOG(ERROR) << "Cache peer rollback failed for " << remote_addrs[index];
      }
      if (!set_local_peer(remote_manifests[index], CachePeerMode::ABSENT)) {
        LOG(ERROR) << "Local cache peer rollback failed for "
                   << remote_addrs[index];
      }
    }
    return false;
  }

  std::lock_guard<std::mutex> lock(session_mutex_);
  for (size_t index = 0; index < remote_manifests.size(); ++index) {
    LocalCachePeer cache_peer;
    cache_peer.local_manifest = *local_manifest;
    cache_peer.remote_manifest = remote_manifests[index];
    if (Platform::supports_hetero_pd_pull()) {
      cache_peer.mode = selected_set.find(index) != selected_set.end()
                            ? CachePeerMode::ACTIVE
                            : CachePeerMode::PLAN_ONLY;
      cache_peer.incoming_plan = std::move(incoming_plans[index]);
    }
    cache_peers_[remote_addrs[index]] = std::move(cache_peer);
  }
  return true;
}

Status MooncakeTransferEngine::set_local_cache_layout(
    const WorkerCacheLayoutManifest& manifest) {
  return core_.set_local_cache_layout(manifest);
}

bool MooncakeTransferEngine::has_outgoing_plan(
    const std::string& remote_addr,
    CacheNamespace cache_namespace) const {
  return core_.has_outgoing_plan(remote_addr, cache_namespace);
}

bool MooncakeTransferEngine::has_reshard_plan(
    const std::string& remote_addr) const {
  return core_.has_reshard_plan(remote_addr);
}

Status MooncakeTransferEngine::bind_outgoing_regions(
    const std::string& remote_addr,
    const std::vector<KVTransferMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) const {
  return core_.bind_outgoing_regions(
      remote_addr, mappings, cache_namespace, layer_id, regions);
}

Status MooncakeTransferEngine::bind_outgoing_regions_explicit(
    const std::string& remote_addr,
    const std::vector<ExplicitResourceMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) const {
  return core_.bind_outgoing_regions_explicit(
      remote_addr, mappings, cache_namespace, layer_id, regions);
}

Status MooncakeTransferEngine::bind_incoming_regions(
    const std::string& remote_addr,
    const std::vector<KVTransferMapping>& mappings,
    CacheNamespace cache_namespace,
    int64_t layer_id,
    std::vector<ByteRegion>* regions) {
  if (regions == nullptr) {
    return Status(StatusCode::INVALID_ARGUMENT,
                  "incoming KV region output must not be null");
  }
  std::shared_ptr<const ReshardPlanTemplate> plan;
  {
    std::lock_guard<std::mutex> lock(session_mutex_);
    const auto peer = cache_peers_.find(remote_addr);
    if (peer == cache_peers_.end()) {
      return Status(StatusCode::UNAVAILABLE,
                    "incoming KV peer is not currently linked");
    }
    if (peer->second.mode == CachePeerMode::PLAN_ONLY) {
      regions->clear();
      return Status();
    }
    if (peer->second.mode != CachePeerMode::ACTIVE ||
        !peer->second.incoming_plan) {
      return Status(StatusCode::UNAVAILABLE,
                    "active incoming KV peer has no transfer plan");
    }
    plan = peer->second.incoming_plan;
  }
  std::vector<KVTransferMapping> source_mappings;
  source_mappings.reserve(mappings.size());
  for (const KVTransferMapping& mapping : mappings) {
    KVTransferMapping source_mapping;
    source_mapping.group_id = mapping.group_id;
    source_mapping.local_ids = mapping.remote_ids;
    source_mapping.remote_ids = mapping.local_ids;
    source_mappings.emplace_back(std::move(source_mapping));
  }
  std::vector<ByteRegion> source_regions;
  const Status status =
      RequestRegionBinder().bind(*plan,
                                 source_mappings,
                                 cache_namespace,
                                 layer_id,
                                 &source_regions,
                                 /*compact_strided_repeats=*/true);
  if (!status.ok()) {
    return status;
  }
  for (ByteRegion& region : source_regions) {
    std::swap(region.local_buffer_id, region.remote_buffer_id);
    std::swap(region.local_offset, region.remote_offset);
    std::swap(region.local_stride, region.remote_stride);
  }
  *regions = std::move(source_regions);
  return Status();
}

// Merge the source and destination block ids into a single block when both are
// consecutive.
void merge_block_ids(const std::vector<uint64_t>& src_blocks,
                     const std::vector<uint64_t>& dst_blocks,
                     std::vector<uint64_t>& merged_src_blocks,
                     std::vector<uint64_t>& merged_dst_blocks,
                     std::vector<uint64_t>& block_lengths) {
  size_t block_num = src_blocks.size();
  if (block_num == 0) {
    return;
  }

  std::vector<uint64_t> indices(block_num);
  std::iota(indices.begin(), indices.end(), 0);
  std::sort(
      indices.begin(), indices.end(), [&src_blocks](uint64_t i, uint64_t j) {
        return src_blocks[i] < src_blocks[j];
      });

  std::vector<uint64_t> sorted_src_blocks;
  std::vector<uint64_t> sorted_dst_blocks;
  sorted_src_blocks.reserve(block_num);
  sorted_dst_blocks.reserve(block_num);
  for (uint64_t id : indices) {
    sorted_src_blocks.emplace_back(src_blocks[id]);
    sorted_dst_blocks.emplace_back(dst_blocks[id]);
  }

  uint64_t current_src_id = sorted_src_blocks[0];
  uint64_t current_dst_id = sorted_dst_blocks[0];
  uint64_t current_length = 1;
  merged_src_blocks.reserve(block_num);
  merged_dst_blocks.reserve(block_num);
  block_lengths.reserve(block_num);
  for (size_t i = 1; i < sorted_src_blocks.size(); ++i) {
    if (sorted_src_blocks[i] == sorted_src_blocks[i - 1] + 1 &&
        sorted_dst_blocks[i] == sorted_dst_blocks[i - 1] + 1) {
      current_length++;
    } else {
      merged_src_blocks.emplace_back(current_src_id);
      merged_dst_blocks.emplace_back(current_dst_id);
      block_lengths.emplace_back(current_length);
      current_src_id = sorted_src_blocks[i];
      current_dst_id = sorted_dst_blocks[i];
      current_length = 1;
    }
  }
  merged_src_blocks.emplace_back(current_src_id);
  merged_dst_blocks.emplace_back(current_dst_id);
  block_lengths.emplace_back(current_length);
}

bool MooncakeTransferEngine::move_memory_blocks(
    const std::string& remote_addr,
    const std::vector<uint64_t>& src_blocks,
    const std::vector<uint64_t>& dst_blocks,
    const std::vector<int64_t>& buf_ids,
    MoveOpcode move_opcode) {
  if (src_blocks.size() != dst_blocks.size()) {
    LOG(ERROR) << "src_blocks size must equal dst_blocks size, src="
               << src_blocks.size() << ", dst=" << dst_blocks.size();
    return false;
  }

  std::vector<int64_t> active_buf_ids = buf_ids;
  if (active_buf_ids.empty()) {
    active_buf_ids.resize(buf_bytes_.size());
    std::iota(active_buf_ids.begin(), active_buf_ids.end(), 0);
  }

  std::vector<BufferTransferMapping> mappings;
  mappings.reserve(active_buf_ids.size());
  for (int64_t buf_id : active_buf_ids) {
    BufferTransferMapping mapping;
    mapping.buf_id = buf_id;
    if (move_opcode == MoveOpcode::WRITE) {
      mapping.local_ids = src_blocks;
      mapping.remote_ids = dst_blocks;
    } else {
      mapping.local_ids = dst_blocks;
      mapping.remote_ids = src_blocks;
    }
    mappings.emplace_back(std::move(mapping));
  }
  return move_memory_groups(remote_addr, mappings, move_opcode);
}

bool MooncakeTransferEngine::move_memory_groups(
    const std::string& remote_addr,
    const std::vector<BufferTransferMapping>& mappings,
    MoveOpcode move_opcode,
    MoveObservation* observation) {
  if (observation) {
    observation->failure_stage = "mapping";
  }
  std::vector<ByteRegion> regions;
  for (const BufferTransferMapping& mapping : mappings) {
    if (mapping.local_ids.size() != mapping.remote_ids.size()) {
      LOG(ERROR) << "local_ids size must equal remote_ids size, buf_id="
                 << mapping.buf_id << ", local=" << mapping.local_ids.size()
                 << ", remote=" << mapping.remote_ids.size();
      return false;
    }
    const int64_t buf_id = mapping.buf_id;
    if (buf_id < 0 || static_cast<size_t>(buf_id) >= buf_bytes_.size()) {
      LOG(ERROR) << "buf_id out of range, buf_id=" << buf_id
                 << ", buf_cnt=" << buf_bytes_.size();
      return false;
    }

    const uint64_t block_bytes = buf_bytes_[static_cast<size_t>(buf_id)];
    std::vector<uint64_t> merged_local_ids;
    std::vector<uint64_t> merged_remote_ids;
    std::vector<uint64_t> block_lengths;
    merge_block_ids(mapping.local_ids,
                    mapping.remote_ids,
                    merged_local_ids,
                    merged_remote_ids,
                    block_lengths);
    for (size_t i = 0; i < merged_local_ids.size(); ++i) {
      uint64_t local_block_id = merged_local_ids[i];
      uint64_t remote_block_id = merged_remote_ids[i];
      uint64_t block_length = block_lengths[i];
      if (multiply_overflows(local_block_id, block_bytes) ||
          multiply_overflows(remote_block_id, block_bytes) ||
          multiply_overflows(block_length, block_bytes)) {
        LOG(ERROR) << "MoonCake block wrapper offset overflow, buf_id="
                   << buf_id;
        return false;
      }
      ByteRegion region;
      region.local_buffer_id = static_cast<uint64_t>(buf_id);
      region.local_offset = local_block_id * block_bytes;
      region.remote_buffer_id = static_cast<uint64_t>(buf_id);
      region.remote_offset = remote_block_id * block_bytes;
      region.length = block_length * block_bytes;
      regions.emplace_back(std::move(region));
    }
  }

  return move_memory_regions(
      remote_addr, regions, move_opcode, nullptr, observation);
}

MooncakeTransferEngine::~MooncakeTransferEngine() {
  std::lock_guard<std::mutex> lock(staging_mutex_);
  if (staging_.defined()) {
    if (TransferEngine* engine = core_.engine()) {
      engine->unregisterLocalMemory(staging_.data_ptr());
    }
    staging_.reset();
  }
}

bool MooncakeTransferEngine::move_memory_regions_staged(
    const std::string& remote_addr,
    const std::vector<ByteRegion>& regions,
    bool* unsafe,
    MoveObservation* observation,
    double* read_ms,
    double* scatter_ms) {
  if (read_ms != nullptr) {
    *read_ms = 0.0;
  }
  if (scatter_ms != nullptr) {
    *scatter_ms = 0.0;
  }
  if (unsafe != nullptr) {
    *unsafe = false;
  }
  if (regions.empty()) {
    return true;
  }

  constexpr uint64_t kStagingBytes = 128ULL << 20;

  std::lock_guard<std::mutex> lock(staging_mutex_);
  TransferEngine* engine = core_.engine();
  if (engine == nullptr) {
    LOG(ERROR) << "Cannot transfer memory without a Mooncake engine.";
    return false;
  }
  device_.set_device();
  const torch::Device torch_device = device_.unwrap();
  if (!staging_.defined()) {
    torch::Tensor staging = torch::empty(
        {static_cast<int64_t>(kStagingBytes)},
        torch::TensorOptions().dtype(torch::kUInt8).device(torch_device));
    const int32_t ret = engine->registerLocalMemory(
        staging.data_ptr(), kStagingBytes, kWildcardLocation, true, true);
    if (ret != 0) {
      LOG(ERROR) << "registerLocalMemory for PULL staging failed, ret=" << ret;
      return false;
    }
    auto desc = engine->getMetadata()->getSegmentDescByID(LOCAL_SEGMENT_ID);
    bool found = false;
    for (size_t i = 0; desc && i < desc->buffers.size(); ++i) {
      if (desc->buffers[i].addr ==
          reinterpret_cast<uint64_t>(staging.data_ptr())) {
        staging_buf_id_ = i;
        found = true;
        break;
      }
    }
    if (!found) {
      engine->unregisterLocalMemory(staging.data_ptr());
      LOG(ERROR) << "PULL staging buffer not found in local segment";
      return false;
    }
    staging_ = std::move(staging);
    LOG(INFO) << "PULL staging buffer registered, bytes=" << kStagingBytes
              << ", buf_id=" << staging_buf_id_;
  }

  auto local_desc = engine->getMetadata()->getSegmentDescByID(LOCAL_SEGMENT_ID);
  if (!local_desc) {
    LOG(ERROR) << "local_segment_desc is null";
    return false;
  }

  auto append_fitting_pull_regions = [](auto& self,
                                        std::vector<ByteRegion>* output,
                                        const ByteRegion& region,
                                        uint64_t staging_bytes) -> void {
    const uint64_t repeats = byte_region_repeats(region);
    if (region.length == 0 || repeats == 0) {
      return;
    }
    const uint64_t span = byte_region_remote_span(region);
    if (span <= staging_bytes) {
      output->emplace_back(region);
      return;
    }
    if (repeats <= 1) {
      for (uint64_t off = 0; off < region.length; off += staging_bytes) {
        ByteRegion piece = region;
        piece.local_offset += off;
        piece.remote_offset += off;
        piece.length = std::min(staging_bytes, region.length - off);
        output->emplace_back(piece);
      }
      return;
    }
    ByteRegion left = region;
    ByteRegion right = region;
    left.repeat_count = repeats / 2;
    right.repeat_count = repeats - left.repeat_count;
    right.local_offset += left.repeat_count * region.local_stride;
    right.remote_offset += left.repeat_count * region.remote_stride;
    self(self, output, left, staging_bytes);
    self(self, output, right, staging_bytes);
  };

  std::vector<ByteRegion> fitting;
  fitting.reserve(regions.size());
  for (const ByteRegion& region : regions) {
    append_fitting_pull_regions(
        append_fitting_pull_regions, &fitting, region, kStagingBytes);
  }
  if (fitting.empty()) {
    return true;
  }

  std::vector<size_t> order(fitting.size());
  std::iota(order.begin(), order.end(), static_cast<size_t>(0));
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    const ByteRegion& x = fitting[a];
    const ByteRegion& y = fitting[b];
    return x.remote_buffer_id != y.remote_buffer_id
               ? x.remote_buffer_id < y.remote_buffer_id
               : x.remote_offset < y.remote_offset;
  });

  std::vector<StagedReadRun> runs;
  runs.reserve(order.size());
  for (size_t i = 0; i < order.size(); ++i) {
    const ByteRegion& cur = fitting[order[i]];
    const bool extended = !runs.empty() && try_extend_staged_read_run(
                                               runs.back(),
                                               cur.remote_buffer_id,
                                               cur.remote_offset,
                                               byte_region_remote_span(cur),
                                               byte_region_payload_bytes(cur),
                                               cur.length,
                                               i + 1,
                                               kStagingBytes);
    if (!extended) {
      runs.emplace_back(StagedReadRun{cur.remote_buffer_id,
                                      cur.remote_offset,
                                      byte_region_remote_span(cur),
                                      byte_region_payload_bytes(cur),
                                      i,
                                      i + 1});
    }
  }

  const auto uint8_options =
      torch::TensorOptions().dtype(torch::kUInt8).device(torch_device);
  const auto index_options = torch::TensorOptions().dtype(torch::kLong);
  double total_read_ms = 0.0;
  double total_scatter_ms = 0.0;
  size_t next = 0;
  while (next < runs.size()) {
    std::vector<ByteRegion> reads;
    std::vector<uint64_t> run_stage_offset;
    const size_t chunk_begin = next;
    uint64_t used = 0;
    while (next < runs.size() && used + runs[next].length <= kStagingBytes) {
      ByteRegion read;
      read.local_buffer_id = staging_buf_id_;
      read.local_offset = used;
      read.remote_buffer_id = runs[next].remote_buffer_id;
      read.remote_offset = runs[next].remote_offset;
      read.length = runs[next].length;
      reads.emplace_back(read);
      run_stage_offset.emplace_back(used);
      used += runs[next].length;
      ++next;
    }
    if (next == chunk_begin) {
      LOG(ERROR) << "PULL run of " << runs[next].length
                 << " bytes exceeds staging capacity " << kStagingBytes;
      return false;
    }

    Timer read_timer;
    if (!move_memory_regions(
            remote_addr, reads, MoveOpcode::READ, unsafe, observation)) {
      return false;
    }
    total_read_ms += read_timer.elapsed_seconds() * 1000.0;

    Timer scatter_timer;
    struct StridedScatter {
      uint64_t local_buffer_id = 0;
      int64_t length = 0;
      int64_t stage_row = 0;
      int64_t local_row = 0;
      int64_t count = 0;
      int64_t remote_stride_rows = 0;
      int64_t local_stride_rows = 0;
    };
    std::map<std::pair<uint64_t, uint64_t>,
             std::pair<std::vector<int64_t>, std::vector<int64_t>>>
        groups;
    std::vector<StridedScatter> strided_scatters;
    for (size_t r = chunk_begin; r < next; ++r) {
      const StagedReadRun& run = runs[r];
      const uint64_t stage_base = run_stage_offset[r - chunk_begin];
      for (size_t k = run.begin; k < run.end; ++k) {
        const ByteRegion& region = fitting[order[k]];
        const uint64_t repeats = byte_region_repeats(region);
        const int64_t length = static_cast<int64_t>(region.length);
        if (repeats > 1 && length > 0 &&
            region.local_stride % region.length == 0 &&
            region.remote_stride % region.length == 0 &&
            region.local_offset % region.length == 0 &&
            (stage_base + region.remote_offset - run.remote_offset) %
                    region.length ==
                0) {
          strided_scatters.push_back(StridedScatter{
              region.local_buffer_id,
              length,
              static_cast<int64_t>(
                  (stage_base + region.remote_offset - run.remote_offset) /
                  region.length),
              static_cast<int64_t>(region.local_offset / region.length),
              static_cast<int64_t>(repeats),
              static_cast<int64_t>(region.remote_stride / region.length),
              static_cast<int64_t>(region.local_stride / region.length)});
          continue;
        }
        auto& group = groups[{region.local_buffer_id, region.length}];
        for (uint64_t piece = 0; piece < repeats; ++piece) {
          group.first.emplace_back(static_cast<int64_t>(
              stage_base + region.remote_offset + piece * region.remote_stride -
              run.remote_offset));
          group.second.emplace_back(static_cast<int64_t>(
              region.local_offset + piece * region.local_stride));
        }
      }
    }

    std::vector<int64_t> all_rows;
    std::vector<std::tuple<uint64_t, int64_t, size_t, size_t>> aligned_groups;
    std::vector<const std::pair<std::vector<int64_t>, std::vector<int64_t>>*>
        unaligned_offsets;
    std::vector<std::pair<uint64_t, int64_t>> unaligned_keys;
    for (auto& [key, offsets] : groups) {
      const uint64_t local_buffer_id = key.first;
      const int64_t length = static_cast<int64_t>(key.second);
      if (local_buffer_id >= local_desc->buffers.size()) {
        LOG(ERROR) << "PULL staging scatter local buffer id out of range";
        return false;
      }
      const auto& buffer = local_desc->buffers[local_buffer_id];
      bool aligned = static_cast<int64_t>(buffer.length) % length == 0 &&
                     static_cast<int64_t>(kStagingBytes) % length == 0;
      for (size_t i = 0; aligned && i < offsets.first.size(); ++i) {
        aligned =
            offsets.first[i] % length == 0 && offsets.second[i] % length == 0;
      }
      if (!aligned) {
        unaligned_offsets.emplace_back(&offsets);
        unaligned_keys.emplace_back(local_buffer_id, length);
        continue;
      }
      const size_t base = all_rows.size();
      const size_t n = offsets.first.size();
      all_rows.resize(base + 2 * n);
      for (size_t i = 0; i < n; ++i) {
        all_rows[base + i] = offsets.first[i] / length;
        all_rows[base + n + i] = offsets.second[i] / length;
      }
      aligned_groups.emplace_back(local_buffer_id, length, base, n);
    }

    std::map<std::pair<uint64_t, int64_t>, std::vector<const StridedScatter*>>
        strided_by_key;
    for (const StridedScatter& scatter : strided_scatters) {
      if (scatter.local_buffer_id >= local_desc->buffers.size() ||
          scatter.count <= 0 || scatter.length <= 0 ||
          scatter.remote_stride_rows < 1 || scatter.local_stride_rows < 1) {
        LOG(ERROR) << "PULL strided scatter is out of range";
        return false;
      }
      strided_by_key[{scatter.local_buffer_id, scatter.length}].push_back(
          &scatter);
    }
    for (auto& [key, scatters] : strided_by_key) {
      const auto& buffer = local_desc->buffers[key.first];
      if (static_cast<int64_t>(buffer.length) % key.second != 0 ||
          static_cast<int64_t>(kStagingBytes) % key.second != 0) {
        LOG(ERROR) << "PULL strided scatter buffer alignment mismatch";
        return false;
      }
      size_t n = 0;
      for (const StridedScatter* scatter : scatters) {
        n += static_cast<size_t>(scatter->count);
      }
      const size_t base = all_rows.size();
      all_rows.resize(base + 2 * n);
      size_t cursor = 0;
      for (const StridedScatter* scatter : scatters) {
        for (int64_t piece = 0; piece < scatter->count; ++piece) {
          all_rows[base + cursor] =
              scatter->stage_row + piece * scatter->remote_stride_rows;
          all_rows[base + n + cursor] =
              scatter->local_row + piece * scatter->local_stride_rows;
          ++cursor;
        }
      }
      aligned_groups.emplace_back(key.first, key.second, base, n);
    }

    if (!scatter_stream_) {
      scatter_stream_ = device_.get_stream_from_pool();
    }
    {
      auto scatter_guard = scatter_stream_->set_stream_guard();
      torch::Tensor device_rows;
      if (!all_rows.empty()) {
        const int64_t total_rows = static_cast<int64_t>(all_rows.size());
        if (!scatter_rows_pinned_cpu_.defined() ||
            scatter_rows_pinned_cpu_.numel() < total_rows) {
          scatter_rows_pinned_cpu_ =
              torch::empty({total_rows}, index_options.pinned_memory(true));
        }
        std::memcpy(scatter_rows_pinned_cpu_.data_ptr<int64_t>(),
                    all_rows.data(),
                    all_rows.size() * sizeof(int64_t));
        device_rows = scatter_rows_pinned_cpu_.narrow(0, 0, total_rows)
                          .to(torch_device, /*non_blocking=*/true);
      }
      for (const auto& [local_buffer_id, length, base, n] : aligned_groups) {
        const auto& buffer = local_desc->buffers[local_buffer_id];
        torch::Tensor dst = torch::from_blob(
            reinterpret_cast<void*>(buffer.addr),
            {static_cast<int64_t>(buffer.length) / length, length},
            uint8_options);
        torch::Tensor src_index = device_rows.narrow(
            0, static_cast<int64_t>(base), static_cast<int64_t>(n));
        torch::Tensor dst_index = device_rows.narrow(
            0, static_cast<int64_t>(base + n), static_cast<int64_t>(n));
        dst.index_copy_(0,
                        dst_index,
                        staging_.view({-1, length}).index_select(0, src_index));
      }
      for (size_t g = 0; g < unaligned_offsets.size(); ++g) {
        const auto& buffer = local_desc->buffers[unaligned_keys[g].first];
        const int64_t length = unaligned_keys[g].second;
        torch::Tensor dst_flat =
            torch::from_blob(reinterpret_cast<void*>(buffer.addr),
                             {static_cast<int64_t>(buffer.length)},
                             uint8_options);
        const auto& offsets = *unaligned_offsets[g];
        for (size_t i = 0; i < offsets.first.size(); ++i) {
          dst_flat.narrow(0, offsets.second[i], length)
              .copy_(staging_.narrow(0, offsets.first[i], length));
        }
      }
      scatter_stream_->synchronize();
    }
    total_scatter_ms += scatter_timer.elapsed_seconds() * 1000.0;
  }

  if (read_ms != nullptr) {
    *read_ms = total_read_ms;
  }
  if (scatter_ms != nullptr) {
    *scatter_ms = total_scatter_ms;
  }
  return true;
}

bool MooncakeTransferEngine::move_memory_regions(
    const std::string& remote_addr,
    const std::vector<ByteRegion>& regions,
    MoveOpcode move_opcode,
    bool* unsafe,
    MoveObservation* observation) {
  if (observation) {
    observation->failure_stage = "prepare";
  }
  if (unsafe != nullptr) {
    *unsafe = false;
  }
  if (regions.empty()) {
    return true;
  }

  SegmentHandle remote_handle = core_.get_handle(remote_addr);
  if (remote_handle == static_cast<SegmentHandle>(-1)) {
    LOG(ERROR) << "remote addr does not exist: " << remote_addr;
    return false;
  }

  TransferEngine* engine = core_.engine();
  if (engine == nullptr) {
    LOG(ERROR) << "Cannot transfer memory without a Mooncake engine.";
    return false;
  }
  std::shared_ptr<TransferMetadata::SegmentDesc> remote_segment_desc =
      engine->getMetadata()->getSegmentDescByID(remote_handle);
  if (!remote_segment_desc) {
    LOG(ERROR) << "remote_segment_desc is null";
    return false;
  }
  std::shared_ptr<TransferMetadata::SegmentDesc> local_segment_desc =
      engine->getMetadata()->getSegmentDescByID(LOCAL_SEGMENT_ID);
  if (!local_segment_desc) {
    LOG(ERROR) << "local_segment_desc is null";
    return false;
  }

  TransferRequest::OpCode opcode = TransferRequest::READ;
  if (move_opcode == MoveOpcode::WRITE) {
    opcode = TransferRequest::WRITE;
  }

  std::vector<TransferRequest> entries;
  mooncake_detail::ByteRegionBatches batches(local_segment_desc->protocol ==
                                             "ascend");
  uint64_t total_bytes = 0;
  const Status status = mooncake_transfer_internal::build_kv_transfer_requests(
      local_segment_desc->buffers,
      remote_segment_desc->buffers,
      regions,
      opcode,
      remote_handle,
      &entries,
      &total_bytes,
      batches);
  if (!status.ok()) {
    LOG(ERROR) << status.message();
    return false;
  }

  Timer transfer_timer;
  while (const auto batch = batches.next()) {
    const auto [begin, end] = *batch;
    std::vector<TransferRequest> batch_entries(entries.begin() + begin,
                                               entries.begin() + end);
    const size_t task_count = batch_entries.size();
    const BatchID batch_id = engine->allocateBatchID(task_count);
    if (batch_id == mooncake::INVALID_BATCH_ID ||
        batch_id == static_cast<BatchID>(ERR_MEMORY)) {
      LOG(ERROR) << "Cannot allocate Mooncake byte-region batch";
      COUNTER_INC(mooncake_transfer_failed_total);
      return false;
    }
    const auto submission_started = MoveObservation::Clock::now();
    bool submitted = false;
    try {
      const auto submit_status =
          engine->submitTransfer(batch_id, batch_entries);
      submitted = submit_status.ok();
      if (!submitted) {
        LOG(ERROR) << "submit byte regions failed, batch=" << batch_id
                   << ", regions=[" << begin << "," << end << ")"
                   << ", status=" << submit_status.ToString();
      }
    } catch (const std::exception& error) {
      LOG(ERROR) << "submit byte regions threw, batch=" << batch_id
                 << ", regions=[" << begin << "," << end << ")"
                 << ", error=" << error.what();
    } catch (...) {
      LOG(ERROR) << "submit byte regions threw an unknown exception, batch="
                 << batch_id << ", regions=[" << begin << "," << end << ")";
    }
    if (!submitted) {
      if (observation) {
        observation->finish_batch(submission_started,
                                  MoveObservation::Clock::now(),
                                  batch_entries,
                                  "submit");
      }
      // A failed submit can leave unsubmitted tasks with zero slices, which
      // status queries report as COMPLETED; no retirement can be proven for
      // entries whose submission was rejected. Match the pre-existing failure
      // contract: one cleanup attempt, then fail without waiting.
      const mooncake::Status free_status = engine->freeBatchID(batch_id);
      if (!free_status.ok()) {
        LOG(ERROR) << "submit-failed batch cleanup deferred, batch=" << batch_id
                   << ", status=" << free_status.ToString();
      }
      if (unsafe != nullptr) {
        *unsafe = true;
      }
      COUNTER_INC(mooncake_transfer_failed_total);
      return false;
    }
    const BatchRetirement retirement =
        wait_batch_and_free(engine, batch_id, task_count);
    if (observation) {
      observation->finish_batch(
          submission_started,
          MoveObservation::Clock::now(),
          batch_entries,
          retirement == BatchRetirement::RETIRED ? nullptr : "completion");
    }
    if (retirement != BatchRetirement::RETIRED) {
      if (unsafe != nullptr && retirement == BatchRetirement::UNSAFE) {
        *unsafe = true;
      }
      LOG(ERROR) << "PREFILL_DIAG event=pd_transfer_batch_failed"
                 << ", operation="
                 << (move_opcode == MoveOpcode::READ ? "read" : "write")
                 << ", tasks=" << task_count << ", elapsed_us="
                 << static_cast<int64_t>(transfer_timer.elapsed_seconds() *
                                         1000000.0)
                 << ", batch=" << batch_id << ", regions=[" << begin << ","
                 << end << ")"
                 << ", retired="
                 << (retirement == BatchRetirement::FAILED_RETIRED);
      COUNTER_INC(mooncake_transfer_failed_total);
      return false;
    }
  }

  const int64_t latency_microseconds =
      static_cast<int64_t>(transfer_timer.elapsed_microseconds());
  if (move_opcode == MoveOpcode::READ) {
    COUNTER_INC(mooncake_transfer_completed_total_read);
    COUNTER_ADD(mooncake_transfer_bytes_total_read, total_bytes);
    HISTOGRAM_OBSERVE(mooncake_transfer_latency_microseconds_read,
                      latency_microseconds);
  } else {
    COUNTER_INC(mooncake_transfer_completed_total_write);
    COUNTER_ADD(mooncake_transfer_bytes_total_write, total_bytes);
    HISTOGRAM_OBSERVE(mooncake_transfer_latency_microseconds_write,
                      latency_microseconds);
  }
  return true;
}

bool MooncakeTransferEngine::move_memory_by_global_offsets(
    const std::string& remote_addr,
    const std::vector<uint64_t>& src_offsets,
    const std::vector<uint64_t>& dst_offsets,
    size_t transfer_size,
    MoveOpcode move_opcode) {
  if (src_offsets.size() != dst_offsets.size() || transfer_size == 0) {
    LOG(ERROR) << "Invalid byte-region mapping, source=" << src_offsets.size()
               << ", destination=" << dst_offsets.size()
               << ", length=" << transfer_size;
    return false;
  }
  std::vector<ByteRegion> regions;
  regions.reserve(src_offsets.size());
  for (size_t index = 0; index < src_offsets.size(); ++index) {
    ByteRegion region;
    region.local_buffer_id = 0;
    region.remote_buffer_id = 0;
    region.length = static_cast<uint64_t>(transfer_size);
    if (move_opcode == MoveOpcode::WRITE) {
      region.local_offset = src_offsets[index];
      region.remote_offset = dst_offsets[index];
    } else {
      region.local_offset = dst_offsets[index];
      region.remote_offset = src_offsets[index];
    }
    regions.emplace_back(std::move(region));
  }
  return move_memory_regions(remote_addr, regions, move_opcode);
}

bool MooncakeTransferEngine::pull_memory_blocks(
    const std::string& remote_addr,
    const std::vector<uint64_t>& src_blocks,
    const std::vector<uint64_t>& dst_blocks,
    const std::vector<int64_t>& buf_ids) {
  bool ret = move_memory_blocks(
      remote_addr, src_blocks, dst_blocks, buf_ids, MoveOpcode::READ);
  if (!ret) {
    LOG(ERROR) << "Pull memory blocks failed, ret = " << ret;
    return false;
  }

  return true;
}

bool MooncakeTransferEngine::push_memory_blocks(
    const std::string& remote_addr,
    const std::vector<uint64_t>& src_blocks,
    const std::vector<uint64_t>& dst_blocks,
    const std::vector<int64_t>& buf_ids) {
  bool ret = move_memory_blocks(
      remote_addr, src_blocks, dst_blocks, buf_ids, MoveOpcode::WRITE);
  if (!ret) {
    LOG(ERROR) << "Push memory blocks failed, ret = " << ret;
    return false;
  }

  return true;
}

// ============================================================================
// MooncakeTransferEngineService
// ============================================================================

void MooncakeTransferEngineService::OpenSession(
    ::google::protobuf::RpcController* controller,
    const proto::SessionInfo* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (request == nullptr || response == nullptr || controller == nullptr) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  if (request->addr().empty()) {
    LOG(ERROR) << "OpenSession request missing addr";
    response->set_ok(false);
    return;
  }

  std::string remote_addr(request->addr());
  MooncakeTransferEngineCore& core = MooncakeTransferEngineCore::get_instance();
  const bool result = core.open_session(
      /*cluster_id=*/0, remote_addr, /*increment_existing=*/true);

  response->set_ok(result);
}

void MooncakeTransferEngineService::SetCachePeer(
    ::google::protobuf::RpcController* controller,
    const proto::CachePeerRequest* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (request == nullptr || response == nullptr || controller == nullptr) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  if (!request->has_destination_manifest() ||
      request->mode() == proto::CACHE_PEER_MODE_UNSPECIFIED) {
    LOG(ERROR) << "SetCachePeer request is incomplete.";
    response->set_ok(false);
    return;
  }

  WorkerCacheLayoutManifest peer_manifest;
  const Status decode_status =
      cache_layout_from_proto(request->destination_manifest(), &peer_manifest);
  if (!decode_status.ok()) {
    LOG(ERROR) << "SetCachePeer received an invalid cache layout: "
               << decode_status.message();
    response->set_ok(false);
    return;
  }

  CachePeerMode mode = CachePeerMode::ABSENT;
  if (request->mode() == proto::CACHE_PEER_MODE_ACTIVE) {
    mode = CachePeerMode::ACTIVE;
  } else if (request->mode() == proto::CACHE_PEER_MODE_PLAN_ONLY) {
    mode = CachePeerMode::PLAN_ONLY;
  } else if (request->mode() != proto::CACHE_PEER_MODE_ABSENT) {
    LOG(ERROR) << "SetCachePeer received an invalid mode.";
    response->set_ok(false);
    return;
  }

  const Status status =
      MooncakeTransferEngineCore::get_instance().set_cache_peer(peer_manifest,
                                                                mode);
  if (!status.ok()) {
    LOG(ERROR) << "SetCachePeer failed: " << status.message();
  }
  response->set_ok(status.ok());
}

void MooncakeTransferEngineService::GetCacheLayoutManifest(
    ::google::protobuf::RpcController* controller,
    const proto::Empty* request,
    proto::WorkerCacheLayoutManifest* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (request == nullptr || response == nullptr || controller == nullptr) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }
  const std::optional<WorkerCacheLayoutManifest> manifest =
      MooncakeTransferEngineCore::get_instance().local_cache_layout();
  if (!manifest.has_value()) {
    LOG(ERROR) << "GetCacheLayoutManifest called before cache registration.";
    response->Clear();
    return;
  }
  cache_layout_to_proto(*manifest, response);
}

void MooncakeTransferEngineService::CloseSession(
    ::google::protobuf::RpcController* controller,
    const proto::SessionInfo* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  if (request == nullptr || response == nullptr || controller == nullptr) {
    LOG(ERROR) << "brpc request | response | controller is null";
    return;
  }

  if (request->addr().empty()) {
    LOG(ERROR) << "CloseSession request missing addr";
    response->set_ok(false);
    return;
  }

  std::string remote_addr(request->addr());
  bool result =
      MooncakeTransferEngineCore::get_instance().close_session(0, remote_addr);

  response->set_ok(result);
}

}  // namespace xllm
