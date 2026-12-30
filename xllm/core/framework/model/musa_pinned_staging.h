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

#include <c10/core/DeviceGuard.h>
#include <c10/core/Event.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <unordered_map>
#include <vector>

#include "util/tensor_helper.h"

// Generic MUSA hardware optimization for small H2D transfers (applies to all
// MUSA models, including Qwen and DeepSeek-V4.1).
//
// Each helper uses per-device, thread-local 8-slot pinned host rings guarded
// by per-slot completion events. A slot is reused only after its recorded DMA
// completion event reports complete (safe across streams on the same thread).
// Any event whose device differs from the target device is reset before new H2D
// submission. If all 8 slots are still in flight, staging falls back to a
// standalone pinned buffer so active H2D transfers are never overwritten.
namespace xllm::musa_pinned_staging {

inline c10::DeviceIndex resolve_musa_device_index(const c10::Device& device) {
  if (device.has_index()) {
    return device.index();
  }
  const auto* impl =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1);
  return impl->getDevice().index();
}

template <size_t kSlots>
struct PinSlot final {
  torch::Tensor buf;
  std::optional<c10::Event> dma_done;
  c10::DeviceIndex device_index = -1;
  bool in_flight = false;
};

template <size_t kSlots>
struct PinRing final {
  std::array<PinSlot<kSlots>, kSlots> slots;
  size_t next = 0;
};

template <size_t kSlots>
struct DevicePinRings final {
  std::unordered_map<c10::DeviceIndex, PinRing<kSlots>> by_device;

  PinRing<kSlots>& for_device(const c10::Device& device) {
    return by_device[resolve_musa_device_index(device)];
  }

  void clear() { by_device.clear(); }
};

inline DevicePinRings<8>& packed_int32_pair_rings() {
  static thread_local DevicePinRings<8> rings;
  return rings;
}

inline DevicePinRings<8>& int64_vector_rings() {
  static thread_local DevicePinRings<8> rings;
  return rings;
}

inline DevicePinRings<8>& int32_vector_rings() {
  static thread_local DevicePinRings<8> rings;
  return rings;
}

inline DevicePinRings<8>& attention_entries_rings() {
  static thread_local DevicePinRings<8> rings;
  return rings;
}

inline void clear_thread_local_pin_rings() {
  packed_int32_pair_rings().clear();
  int64_vector_rings().clear();
  int32_vector_rings().clear();
  attention_entries_rings().clear();
}

template <size_t kSlots>
inline void acquire_pin_slot(PinRing<kSlots>& ring,
                             const c10::Device& target_device,
                             int64_t slot_capacity_bytes,
                             int64_t needed_bytes,
                             torch::Tensor& pin_out,
                             int& slot_idx_out) {
  const c10::DeviceIndex target_idx = resolve_musa_device_index(target_device);
  for (size_t attempt = 0; attempt < kSlots; ++attempt) {
    const size_t idx = (ring.next + attempt) % kSlots;
    auto& slot = ring.slots[idx];
    bool ready = !slot.in_flight || !slot.dma_done.has_value();
    if (!ready) {
      std::optional<c10::OptionalDeviceGuard> query_guard;
      if (slot.device_index >= 0) {
        query_guard.emplace(
            c10::Device(c10::DeviceType::PrivateUse1, slot.device_index));
      }
      ready = slot.dma_done->query();
    }
    if (ready) {
      slot.in_flight = false;
      if (slot.dma_done.has_value() && slot.device_index != target_idx) {
        slot.dma_done.reset();
        slot.device_index = -1;
      }
      ring.next = (idx + 1) % kSlots;
      if (!slot.buf.defined() || slot.buf.numel() < slot_capacity_bytes) {
        slot.buf = torch::empty({slot_capacity_bytes},
                                torch::TensorOptions()
                                    .dtype(torch::kUInt8)
                                    .device(torch::kCPU)
                                    .pinned_memory(true));
      }
      pin_out = slot.buf;
      slot_idx_out = static_cast<int>(idx);
      return;
    }
  }
  // All ring slots still have in-flight DMA; allocate a standalone pinned
  // buffer whose lifetime is managed by CachingHostAllocator.
  pin_out = torch::empty({needed_bytes},
                         torch::TensorOptions()
                             .dtype(torch::kUInt8)
                             .device(torch::kCPU)
                             .pinned_memory(true));
  slot_idx_out = -1;
}

template <size_t kSlots>
inline void mark_pin_slot_in_flight(PinRing<kSlots>& ring,
                                    int slot_idx,
                                    const c10::Device& device) {
  if (slot_idx < 0) {
    return;
  }
  const c10::DeviceIndex target_idx = resolve_musa_device_index(device);
  const c10::Device guarded_dev(c10::DeviceType::PrivateUse1, target_idx);
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  auto& slot = ring.slots[static_cast<size_t>(slot_idx)];
  if (!slot.dma_done.has_value() || slot.device_index != target_idx) {
    slot.dma_done.emplace(c10::DeviceType::PrivateUse1);
    slot.device_index = target_idx;
  }
  const auto* impl =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1);
  slot.dma_done->record(impl->getStream(guarded_dev));
  slot.in_flight = true;
}

inline bool try_stage_packed_int32_pair(const std::vector<int32_t>& first,
                                        const std::vector<int32_t>& second,
                                        torch::Tensor& first_host_out,
                                        torch::Tensor& second_host_out,
                                        torch::Tensor& first_device_inout,
                                        torch::Tensor& second_device_inout) {
  constexpr size_t kMaxPackedBytes = 16384;
  if (first.empty() || second.empty() ||
      first_device_inout.device().type() != c10::DeviceType::PrivateUse1 ||
      first_device_inout.device() != second_device_inout.device() ||
      first_device_inout.scalar_type() != torch::kInt) {
    return false;
  }
  const torch::ScalarType second_dtype = second_device_inout.scalar_type();
  const bool second_is_i64 = second_dtype == torch::kLong;
  if (!second_is_i64 && second_dtype != torch::kInt) {
    return false;
  }
  const size_t first_bytes = first.size() * sizeof(int32_t);
  const size_t second_offset = (first_bytes + 7u) & ~size_t{7u};
  const size_t second_bytes =
      second.size() * (second_is_i64 ? sizeof(int64_t) : sizeof(int32_t));
  const size_t total_bytes = second_offset + second_bytes;
  if (total_bytes > kMaxPackedBytes) {
    return false;
  }
  const torch::Device target_device = first_device_inout.device();
  const c10::Device guarded_dev(c10::DeviceType::PrivateUse1,
                                resolve_musa_device_index(target_device));
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  auto& ring = packed_int32_pair_rings().for_device(guarded_dev);
  torch::Tensor pin;
  int slot_idx = -1;
  acquire_pin_slot(ring,
                   target_device,
                   static_cast<int64_t>(kMaxPackedBytes),
                   static_cast<int64_t>(total_bytes),
                   pin,
                   slot_idx);
  uint8_t* host_base = pin.data_ptr<uint8_t>();
  std::memcpy(host_base, first.data(), first_bytes);
  if (second_offset > first_bytes) {
    std::memset(host_base + first_bytes, 0, second_offset - first_bytes);
  }
  if (second_is_i64) {
    int64_t* dst = reinterpret_cast<int64_t*>(host_base + second_offset);
    for (size_t i = 0; i < second.size(); ++i) {
      dst[i] = static_cast<int64_t>(second[i]);
    }
  } else {
    std::memcpy(host_base + second_offset, second.data(), second_bytes);
  }
  first_host_out = make_cpu_tensor(first);
  second_host_out = make_cpu_tensor(second);
  const torch::TensorOptions byte_opts =
      first_device_inout.options().dtype(torch::kUInt8);
  torch::Tensor packed =
      pin.narrow(/*dim=*/0,
                 /*start=*/0,
                 /*length=*/static_cast<int64_t>(total_bytes))
          .to(byte_opts, /*non_blocking=*/true);
  mark_pin_slot_in_flight(ring, slot_idx, target_device);
  const uint8_t* dev_base = packed.data_ptr<uint8_t>();
  first_device_inout = get_tensor_from_blob(
      {static_cast<int64_t>(first.size())}, torch::kInt, dev_base, packed);
  second_device_inout =
      get_tensor_from_blob({static_cast<int64_t>(second.size())},
                           second_dtype,
                           dev_base + second_offset,
                           packed);
  return true;
}

inline bool try_stage_int64_vector(const std::vector<int64_t>& values,
                                   const torch::TensorOptions& options,
                                   torch::Tensor& device_out) {
  constexpr size_t kMaxElements = 1024;
  if (values.empty() || values.size() > kMaxElements ||
      options.device().type() != c10::DeviceType::PrivateUse1) {
    return false;
  }
  const torch::ScalarType dtype = c10::typeMetaToScalarType(options.dtype());
  if (dtype != torch::kLong) {
    return false;
  }
  const int64_t max_bytes =
      static_cast<int64_t>(kMaxElements * sizeof(int64_t));
  const int64_t count = static_cast<int64_t>(values.size());
  const int64_t bytes = count * static_cast<int64_t>(sizeof(int64_t));
  const c10::Device guarded_dev(c10::DeviceType::PrivateUse1,
                                resolve_musa_device_index(options.device()));
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  auto& ring = int64_vector_rings().for_device(guarded_dev);
  torch::Tensor pin;
  int slot_idx = -1;
  acquire_pin_slot(ring, guarded_dev, max_bytes, bytes, pin, slot_idx);
  std::memcpy(
      pin.data_ptr<uint8_t>(), values.data(), static_cast<size_t>(bytes));
  torch::Tensor dev_bytes =
      pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/bytes)
          .to(options.device(guarded_dev).dtype(torch::kUInt8),
              /*non_blocking=*/true);
  mark_pin_slot_in_flight(ring, slot_idx, guarded_dev);
  device_out = get_tensor_from_blob(
      {count}, torch::kLong, dev_bytes.data_ptr<uint8_t>(), dev_bytes);
  return true;
}

inline bool try_stage_int32_vector(const std::vector<int32_t>& values,
                                   const torch::TensorOptions& options,
                                   torch::Tensor& device_out) {
  constexpr size_t kMaxElements = 1024;
  if (values.empty() || values.size() > kMaxElements ||
      options.device().type() != c10::DeviceType::PrivateUse1) {
    return false;
  }
  const torch::ScalarType dtype = c10::typeMetaToScalarType(options.dtype());
  const bool is_i64 = dtype == torch::kLong;
  if (!is_i64 && dtype != torch::kInt) {
    return false;
  }
  const int64_t max_bytes =
      static_cast<int64_t>(kMaxElements * sizeof(int64_t));
  const int64_t count = static_cast<int64_t>(values.size());
  const int64_t bytes =
      count * static_cast<int64_t>(is_i64 ? sizeof(int64_t) : sizeof(int32_t));
  const c10::Device guarded_dev(c10::DeviceType::PrivateUse1,
                                resolve_musa_device_index(options.device()));
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  auto& ring = int32_vector_rings().for_device(guarded_dev);
  torch::Tensor pin;
  int slot_idx = -1;
  acquire_pin_slot(ring, guarded_dev, max_bytes, bytes, pin, slot_idx);
  uint8_t* host_base = pin.data_ptr<uint8_t>();
  if (is_i64) {
    int64_t* dst = reinterpret_cast<int64_t*>(host_base);
    for (size_t i = 0; i < values.size(); ++i) {
      dst[i] = static_cast<int64_t>(values[i]);
    }
    torch::Tensor dev_bytes =
        pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/bytes)
            .to(options.device(guarded_dev).dtype(torch::kUInt8),
                /*non_blocking=*/true);
    mark_pin_slot_in_flight(ring, slot_idx, guarded_dev);
    device_out = get_tensor_from_blob(
        {count}, torch::kLong, dev_bytes.data_ptr<uint8_t>(), dev_bytes);
  } else {
    std::memcpy(host_base, values.data(), static_cast<size_t>(bytes));
    torch::Tensor dev_bytes =
        pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/bytes)
            .to(options.device(guarded_dev).dtype(torch::kUInt8),
                /*non_blocking=*/true);
    mark_pin_slot_in_flight(ring, slot_idx, guarded_dev);
    device_out = get_tensor_from_blob(
        {count}, torch::kInt, dev_bytes.data_ptr<uint8_t>(), dev_bytes);
  }
  return true;
}

template <typename EntryVec, typename DetachFn>
inline bool try_stage_attention_entries(const EntryVec& entries,
                                        uint64_t total_bytes,
                                        bool fixed_capacity,
                                        const torch::Device& target_device,
                                        torch::Tensor& attention_host_buffer,
                                        torch::Tensor& attention_device_buffer,
                                        uint64_t& attention_buffer_capacity,
                                        uint64_t& attention_buffer_bytes,
                                        DetachFn&& detach_if_shared) {
  if (fixed_capacity || target_device.type() != c10::DeviceType::PrivateUse1 ||
      total_bytes > 65536) {
    return false;
  }
  for (const auto& entry : entries) {
    if (entry.host_target != nullptr) {
      return false;
    }
  }
  detach_if_shared();
  const c10::Device guarded_dev(c10::DeviceType::PrivateUse1,
                                resolve_musa_device_index(target_device));
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  auto& pin_ring = attention_entries_rings().for_device(guarded_dev);
  torch::Tensor pin;
  int slot_idx = -1;
  acquire_pin_slot(pin_ring,
                   target_device,
                   65536,
                   static_cast<int64_t>(total_bytes),
                   pin,
                   slot_idx);
  if (!attention_device_buffer.defined() ||
      attention_device_buffer.device() != target_device ||
      attention_buffer_capacity < total_bytes) {
    const uint64_t new_capacity = std::max(
        total_bytes, std::max<uint64_t>(attention_buffer_capacity * 2, 1024));
    attention_device_buffer = torch::empty(
        {static_cast<int64_t>(new_capacity)},
        torch::TensorOptions().dtype(torch::kUInt8).device(target_device));
    attention_buffer_capacity = new_capacity;
  }
  // Do not store the shared 64KiB ring slot in attention_host_buffer, or
  // a subsequent larger rebuild can reuse and overflow it.
  attention_host_buffer = torch::Tensor();
  attention_buffer_bytes = total_bytes;
  char* host_base = static_cast<char*>(pin.data_ptr());
  for (const auto& entry : entries) {
    if (entry.bytes == 0) {
      continue;
    }
    std::memcpy(host_base + entry.offset, entry.source, entry.bytes);
    if (entry.aligned_bytes > entry.bytes) {
      std::memset(host_base + entry.offset + entry.bytes,
                  0,
                  static_cast<size_t>(entry.aligned_bytes - entry.bytes));
    }
  }
  attention_device_buffer
      .narrow(
          /*dim=*/0, /*start=*/0, /*length=*/static_cast<int64_t>(total_bytes))
      .copy_(pin.narrow(/*dim=*/0,
                        /*start=*/0,
                        /*length=*/static_cast<int64_t>(total_bytes)),
             /*non_blocking=*/true);
  mark_pin_slot_in_flight(pin_ring, slot_idx, target_device);
  const char* device_base =
      static_cast<const char*>(attention_device_buffer.data_ptr());
  for (const auto& entry : entries) {
    if (entry.target == nullptr) {
      continue;
    }
    const void* ptr = device_base + entry.offset;
    if (target_device.type() == torch::kPrivateUse1) {
      *entry.target = get_tensor_from_blob(
          entry.sizes, entry.dtype, ptr, attention_device_buffer);
    }
  }
  return true;
}

inline torch::Tensor try_compact_target_embeddings(
    const torch::Tensor& accepted_embeddings,
    const std::vector<int32_t>& accepted_lens,
    bool retain_replay_span) {
  const int32_t num_ids = static_cast<int32_t>(accepted_lens.size());
  if (num_ids <= 1 || accepted_embeddings.dim() != 3 ||
      accepted_embeddings.device().type() != torch::kPrivateUse1) {
    return {};
  }
  const int32_t token_width =
      static_cast<int32_t>(accepted_embeddings.size(/*dim=*/1));
  std::vector<int64_t> keep_rows;
  keep_rows.reserve(static_cast<size_t>(num_ids) *
                    (retain_replay_span ? token_width : 1));
  for (int32_t i = 0; i < num_ids; ++i) {
    const int64_t row_offset = static_cast<int64_t>(i) * token_width;
    const int32_t accepted_len = accepted_lens[static_cast<size_t>(i)];
    if (retain_replay_span) {
      for (int32_t j = 0; j < accepted_len; ++j) {
        keep_rows.push_back(row_offset + j);
      }
    } else {
      keep_rows.push_back(row_offset + (accepted_len - 1));
    }
  }
  if (keep_rows.empty()) {
    return {};
  }
  const auto idx_opts =
      torch::dtype(torch::kInt64).device(accepted_embeddings.device());
  torch::Tensor keep_idx_dev;
  if (!try_stage_int64_vector(keep_rows, idx_opts, keep_idx_dev)) {
    keep_idx_dev =
        make_pinned_cpu_tensor(keep_rows).to(idx_opts, /*non_blocking=*/true);
  }
  const torch::Tensor flat_emb = accepted_embeddings.contiguous().view(
      {static_cast<int64_t>(num_ids) * token_width,
       accepted_embeddings.size(2)});
  return flat_emb.index_select(/*dim=*/0, keep_idx_dev);
}

class ForwardInputPinRing final {
 public:
  torch::Tensor try_acquire(uint64_t payload_size) {
    if (payload_size > (32ULL << 20)) {
      return {};
    }
    torch::Tensor& backing = slots_[next_++ % slots_.size()];
    if (backing.defined() && backing.storage().use_count() != 1) {
      return {};
    }
    if (!backing.defined() ||
        static_cast<uint64_t>(backing.numel()) < payload_size) {
      uint64_t capacity = 256ULL << 10;
      while (capacity < payload_size) {
        capacity <<= 1;
      }
      backing = torch::empty({static_cast<int64_t>(capacity)},
                             torch::TensorOptions()
                                 .dtype(torch::kUInt8)
                                 .device(torch::kCPU)
                                 .pinned_memory(true));
    }
    return backing.narrow(0, 0, static_cast<int64_t>(payload_size));
  }

 private:
  std::array<torch::Tensor, 4> slots_;
  uint32_t next_ = 0;
};

}  // namespace xllm::musa_pinned_staging
