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

#include "framework/kv_cache_transfer/musa/musa_mooncake_staged_pull.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <shared_mutex>
#include <tuple>
#include <utility>
#include <vector>

#include "framework/kv_cache_transfer/musa/staged_read_plan.h"
#include "platform/cuda/device_capture_lock.h"
#include "util/timer.h"

namespace xllm {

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

namespace musa {

bool pull_kv_blocks_musa(MooncakeTransferEngine* mooncake_te,
                         int32_t device_id,
                         bool main_registered,
                         bool has_main_layers,
                         bool has_spec_layout,
                         uint64_t src_cluster_id,
                         const std::string& src_addr,
                         const std::vector<KVTransferMapping>& mappings,
                         MooncakeTransferEngine::MoveObservation* observation,
                         bool* success) {
  std::shared_lock<std::shared_mutex> capture_lock(
      ::xllm::cuda::DeviceCaptureLock::get_instance().get_read_lock(device_id));
  CHECK(main_registered) << "Main KV cache is not registered.";
  Timer bind_timer;
  std::vector<ByteRegion> all_regions;
  const std::pair<CacheNamespace, bool> namespaces[] = {
      {CacheNamespace::MAIN, main_registered && has_main_layers},
      {CacheNamespace::SPEC_DRAFT, has_spec_layout},
  };
  for (const auto& [cache_namespace, active] : namespaces) {
    if (!active) {
      continue;
    }
    std::vector<ByteRegion> ns_regions;
    const Status bind_status = mooncake_te->bind_incoming_regions(
        src_addr, mappings, cache_namespace, /*layer_id=*/-1, &ns_regions);
    if (!bind_status.ok()) {
      observation->failure_stage = "bind";
      LOG(ERROR) << "Bind incoming KV byte regions failed, remote=" << src_addr
                 << ", namespace=" << static_cast<int>(cache_namespace) << ": "
                 << bind_status.message();
      return false;
    }
    all_regions.insert(all_regions.end(),
                       std::make_move_iterator(ns_regions.begin()),
                       std::make_move_iterator(ns_regions.end()));
  }
  const double bind_ms = bind_timer.elapsed_seconds() * 1000.0;
  if (all_regions.empty()) {
    observation->failure_stage = nullptr;
    *success = true;
    return true;
  }
  uint64_t logical_regions = 0;
  uint64_t total_bytes = 0;
  for (const ByteRegion& region : all_regions) {
    logical_regions += byte_region_repeats(region);
    total_bytes += byte_region_payload_bytes(region);
  }
  const bool staged =
      logical_regions >= 4096 &&
      total_bytes / std::max<uint64_t>(logical_regions, 1) < 16384;
  if (staged) {
    bool unsafe = false;
    double staged_read_ms = 0.0;
    double staged_scatter_ms = 0.0;
    if (!mooncake_te->move_memory_regions_staged(src_addr,
                                                 all_regions,
                                                 &unsafe,
                                                 observation,
                                                 &staged_read_ms,
                                                 &staged_scatter_ms)) {
      LOG(ERROR) << "Staged pull KV byte regions failed, remote=" << src_addr
                 << ", regions=" << logical_regions << ", unsafe=" << unsafe;
      return false;
    }
    LOG_FIRST_N(INFO, 8)
        << "[Mooncake][PDTransfer] staged pull, logical_regions="
        << logical_regions << ", bound_regions=" << all_regions.size()
        << ", bytes=" << total_bytes << ", bind_ms=" << bind_ms
        << ", read_ms=" << staged_read_ms
        << ", scatter_ms=" << staged_scatter_ms;
  } else {
    constexpr size_t kMaxRegionsPerBatch = 4096;
    for (size_t begin = 0; begin < all_regions.size();
         begin += kMaxRegionsPerBatch) {
      const size_t end =
          std::min(begin + kMaxRegionsPerBatch, all_regions.size());
      std::vector<ByteRegion> batch(all_regions.begin() + begin,
                                    all_regions.begin() + end);
      bool unsafe = false;
      if (!mooncake_te->move_memory_regions(
              src_addr,
              batch,
              MooncakeTransferEngine::MoveOpcode::READ,
              &unsafe,
              observation)) {
        LOG(ERROR) << "Pull KV byte regions failed, remote=" << src_addr
                   << ", regions=[" << begin << "," << end << ")/"
                   << all_regions.size() << ", unsafe=" << unsafe;
        return false;
      }
    }
  }
  *success = true;
  VLOG(1) << "[Mooncake][PDTransfer] direction=pull, cluster_id="
          << src_cluster_id << ", remote=" << src_addr
          << ", mapping_groups=" << mappings.size()
          << ", regions=" << all_regions.size() << ", staged=" << staged
          << ", success=true";
  return true;
}

}  // namespace musa
}  // namespace xllm
