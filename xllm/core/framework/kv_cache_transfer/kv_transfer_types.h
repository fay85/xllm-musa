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

#include <glog/logging.h>

#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace xllm {

enum class KVTransferErrorCode : uint8_t {
  NONE = 0,
  FAILED = 1,
  // The transfer did not prove that the target buffers stopped being accessed
  // (timeout/give-up, or a failure with siblings still in flight). Callers
  // must lease the affected request's blocks instead of releasing them.
  UNSAFE = 2,
};

struct KVTransferTaskResult {
  std::vector<std::string> request_ids;
  KVTransferErrorCode error_code = KVTransferErrorCode::NONE;
};

// Successful reads grouped by the selected replica.
struct StoreGetStats final {
  uint64_t read_bytes = 0;
  uint64_t memory_objects = 0;
  uint64_t memory_bytes = 0;
  uint64_t disk_objects = 0;
  uint64_t disk_bytes = 0;
  uint64_t local_objects = 0;
  uint64_t local_bytes = 0;
  uint64_t remote_objects = 0;
  uint64_t remote_bytes = 0;
  uint64_t location_unknown_objects = 0;
  // Metadata query inside Mooncake GET.
  uint64_t mooncake_query_us = 0;
  // Queue wait inside StoreIoScheduler before the request first dispatches.
  uint64_t store_queue_wait_us = 0;

  void record_read(bool from_memory, uint8_t source_location, uint64_t bytes) {
    read_bytes += bytes;
    if (source_location == 0) {
      ++local_objects;
      local_bytes += bytes;
    } else if (source_location == 1) {
      ++remote_objects;
      remote_bytes += bytes;
    } else {
      ++location_unknown_objects;
    }
    if (from_memory) {
      ++memory_objects;
      memory_bytes += bytes;
    } else {
      ++disk_objects;
      disk_bytes += bytes;
    }
  }
};

enum class PrefetchStopReason : uint8_t {
  COMPLETE = 0,
  // A block missed in at least one worker or during storage probe.
  MISS = 1,
  // The owning request finished or was cancelled.
  CANCELLED = 3,
  WORKER_FAILED = 4,
  // Host block allocation failed after storage probe succeeded.
  ALLOC_FAILED = 5,
};

inline const char* prefetch_stop_reason_name(PrefetchStopReason reason) {
  switch (reason) {
    case PrefetchStopReason::COMPLETE:
      return "complete";
    case PrefetchStopReason::MISS:
      return "miss";
    case PrefetchStopReason::CANCELLED:
      return "cancelled";
    case PrefetchStopReason::WORKER_FAILED:
      return "worker_failed";
    case PrefetchStopReason::ALLOC_FAILED:
      return "alloc_failed";
  }
  return "unknown";
}

struct PrefetchWorkerStats final {
  uint64_t requested_blocks = 0;
  uint64_t hit_blocks = 0;
  uint64_t prefetch_queue_wait_us = 0;
  uint64_t mooncake_get_us = 0;
  uint64_t total_us = 0;
  StoreGetStats get;
};

struct StorePrefetchLogInfo final {
  std::string request_id;
  int32_t dp_rank = 0;
  size_t prompt_tokens = 0;
  size_t target_tokens = 0;
  size_t host_hit_tokens = 0;
  size_t store_hit_tokens = 0;

  // Probe stage (scheduler-side RPC round-trip + per-type hit counts).
  std::string probe_status = "skipped";
  size_t probe_kv_hit = 0;
  size_t probe_kv_total = 0;
  bool has_linear = false;
  size_t probe_linear_hit = 0;
  size_t probe_linear_total = 0;
  bool has_swa = false;
  size_t probe_swa_hit = 0;
  size_t probe_swa_total = 0;
  size_t probe_selected_blocks = 0;
  double probe_rpc_ms = 0.0;

  // BatchGet stage (scheduler-side RPC round-trip + worker-aggregated stats).
  size_t get_expected_blocks = 0;
  size_t get_prefix_blocks = 0;
  double prefetch_ms = 0.0;
  double total_ms = 0.0;
  PrefetchStopReason stop_reason = PrefetchStopReason::COMPLETE;
  PrefetchWorkerStats worker_stats;
  size_t worker_count = 0;
  std::vector<uint32_t> worker_ranks;
};

inline double prefetch_bytes_to_mib(uint64_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

inline double prefetch_compute_bw_gibs(uint64_t bytes, double duration_ms) {
  if (bytes == 0 || duration_ms <= 0.0) {
    return 0.0;
  }
  return prefetch_bytes_to_mib(bytes) / 1024.0 / (duration_ms / 1000.0);
}

inline std::string format_store_prefetch_log(const StorePrefetchLogInfo& info,
                                             size_t hbm_hit_tokens) {
  const PrefetchWorkerStats& ws = info.worker_stats;
  const double read_mib = prefetch_bytes_to_mib(ws.get.read_bytes);
  const double mooncake_get_ms = static_cast<double>(ws.mooncake_get_us) / 1e3;
  const double mooncake_get_bw =
      prefetch_compute_bw_gibs(ws.get.read_bytes, mooncake_get_ms);
  std::ostringstream out;
  out << std::fixed << std::setprecision(2)
      << "[StorePrefetch] request_id: " << info.request_id
      << ", dp_rank: " << info.dp_rank << ", io_ranks: ";
  if (info.worker_ranks.empty()) {
    out << "none";
  } else {
    for (size_t i = 0; i < info.worker_ranks.size(); ++i) {
      if (i > 0) {
        out << ',';
      }
      out << info.worker_ranks[i];
    }
  }
  out << ", prompt_tokens: " << info.prompt_tokens
      << ", target_tokens: " << info.target_tokens
      << ", hbm_hit_tokens: " << hbm_hit_tokens
      << ", host_hit_tokens: " << info.host_hit_tokens
      << ", store_hit_tokens: " << info.store_hit_tokens
      << ", probe_status: " << info.probe_status
      << ", probe_kv: " << info.probe_kv_hit << "/" << info.probe_kv_total
      << ", probe_linear: ";
  if (info.has_linear) {
    out << info.probe_linear_hit << "/" << info.probe_linear_total;
  } else {
    out << "na";
  }
  out << ", probe_swa: ";
  if (info.has_swa) {
    out << info.probe_swa_hit << "/" << info.probe_swa_total;
  } else {
    out << "na";
  }
  out << ", probe_selected_blocks: " << info.probe_selected_blocks
      << ", probe_rpc_time: " << info.probe_rpc_ms << "ms"
      << ", get_blocks: " << info.get_prefix_blocks << "/"
      << info.get_expected_blocks
      << ", stop_reason: " << prefetch_stop_reason_name(info.stop_reason)
      << ", read_bytes: " << read_mib << "MiB"
      << ", memory_objects: " << ws.get.memory_objects
      << ", memory_bytes: " << prefetch_bytes_to_mib(ws.get.memory_bytes)
      << "MiB"
      << ", disk_objects: " << ws.get.disk_objects
      << ", disk_bytes: " << prefetch_bytes_to_mib(ws.get.disk_bytes) << "MiB"
      << ", prefetch_queue_wait: "
      << static_cast<double>(ws.prefetch_queue_wait_us) / 1e3 << "ms"
      << ", store_queue_wait: "
      << static_cast<double>(ws.get.store_queue_wait_us) / 1e3 << "ms"
      << ", mooncake_get_time: " << mooncake_get_ms << "ms"
      << ", mooncake_query_time: "
      << static_cast<double>(ws.get.mooncake_query_us) / 1e3 << "ms"
      << ", prefetch_time: " << info.prefetch_ms << "ms"
      << ", total: " << info.total_ms << "ms"
      << ", mooncake_get_bw: " << mooncake_get_bw << "GiB/s";
  return out.str();
}

inline void log_store_prefetch_summary(const StorePrefetchLogInfo& info,
                                       size_t hbm_hit_tokens) {
  LOG(INFO) << format_store_prefetch_log(info, hbm_hit_tokens);
}

}  // namespace xllm
